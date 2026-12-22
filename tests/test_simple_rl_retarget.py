"""simple_rl retarget: the no-rescale target rebuilt offline on the SAME games.

At move temperature 0 the played move does not depend on the stored target,
so a collection searched with ``--no-target-q-rescale`` plays the same games
as one with the rescale on. That pair is the ground truth: retargeting the
rescaled collection must reproduce the searched no-rescale collection's
``policy_target`` row for row. The retargeted collect is a new sealed run dir
(gen_0000 + the collect) with lineage to its source, a distinct digest, every
other array byte-identical, and an arm can train on it with --collect-from.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.simple_rl.collect import load_generation_rows, policy_stats
from chess_anti_engine.simple_rl.common import sha256_tree
from chess_anti_engine.simple_rl.evaluate import check_tripwires, tripwire_table
from chess_anti_engine.simple_rl.retarget import rebuild_rows, retarget_collect
from scripts import simple_rl_loop
from tests.test_simple_rl_resume import _setup
from tests.test_simple_rl_snapshots_arms import _argv, _stage

# float16 storage of both targets: one f16 ulp near 1 is 4.9e-4, so two
# independently rounded copies may differ by up to that (measured: see the test).
TOL = 1e-3
TEMP0 = ("--temp-start", "0", "--temp-floor", "0")


def _collect(tmp_path: Path, name: str, openings: Path, model_config: Path, *extra: str) -> Path:
    """At the old Q scale, like the collects this was written for: at a new run's fixed 2.0 the rescale divides by a
    constant, so turning it off hardly moves the target and the comparisons below would be vacuous."""
    run = tmp_path / name
    assert simple_rl_loop.main(_stage(_argv(run, openings, model_config, *TEMP0, "--q-spread-floor", "1e-8", *extra),
                                      "collect")) == 0
    return run


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, Path, Path]:
    tmp_path = tmp_path_factory.mktemp("rt")
    mp = pytest.MonkeyPatch()
    try:
        openings, model_config = _setup(tmp_path, mp)
        rescaled = _collect(tmp_path, "rescaled", openings, model_config)
        searched = _collect(tmp_path, "searched_norescale", openings, model_config, "--no-target-q-rescale")
        out = tmp_path / "retargeted"
        retarget_collect(source_run_dir=rescaled, generation=1, out_run_dir=out)
    finally:
        mp.undo()
    return openings, model_config, rescaled, searched, out


def _games(run: Path) -> list[str]:
    return [json.dumps(json.loads(ln).get("moves")) for ln in
            (run / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines()]


def test_the_retarget_reproduces_a_searched_no_rescale_target_on_the_same_games(
        pair: tuple[Path, Path, Path, Path, Path]) -> None:
    _, _, rescaled, searched, out = pair
    assert _games(rescaled) == _games(searched)  # temperature 0: same games, so rows pair one to one
    a, ma = load_generation_rows(rescaled / "gen_0001" / "collect")
    s, ms = load_generation_rows(searched / "gen_0001" / "collect")
    r, mr = load_generation_rows(out / "gen_0001" / "collect")
    assert np.array_equal(ma["x_hash"], ms["x_hash"])
    assert np.array_equal(mr["x_hash"], ma["x_hash"])
    pol = a["has_policy"].astype(bool)
    diff = np.abs(r["policy_target"].astype(np.float64) - s["policy_target"].astype(np.float64))[pol].max(axis=1)
    print(f"retarget vs searched no-rescale: max {diff.max():.3g}, p99 {np.quantile(diff, 0.99):.3g}, "
          f"rows {int(pol.sum())}")
    assert diff.max() <= TOL
    # Non-vacuous: the two targets really differ on these games.
    moved = np.abs(a["policy_target"].astype(np.float64) - s["policy_target"].astype(np.float64))[pol].max(axis=1)
    assert float(moved.max()) > 0.05


def test_the_retargeted_collect_is_a_new_sealed_artifact_with_lineage(
        pair: tuple[Path, Path, Path, Path, Path]) -> None:
    _, _, rescaled, _, out = pair
    src_c, out_c = rescaled / "gen_0001" / "collect", out / "gen_0001" / "collect"
    sm = json.loads((src_c / "manifest.json").read_text())
    om = json.loads((out_c / "manifest.json").read_text())
    rec = om["retarget"]
    assert rec["source_run_dir"] == str(rescaled.resolve())
    assert rec["source_manifest_sha256"] == hashlib.sha256((src_c / "manifest.json").read_bytes()).hexdigest()
    assert rec["target_q_rescale"] is False
    assert rec["rows"]["rebuilt"] > 20
    assert rec["rows"]["rebuilt"] + rec["rows"]["kept_solved_root"] + rec["rows"]["kept_tablebase_override"] \
        == rec["rows"]["policy_rows"]
    assert om["outputs"]["shards"]["sha256"] != sm["outputs"]["shards"]["sha256"]  # a distinct digest
    assert om["outputs"]["shards"]["sha256"] == sha256_tree(out_c / "shards")
    assert om["outputs"]["games"]["sha256"] == sm["outputs"]["games"]["sha256"]
    # The settings state the rebuilt target; everything else is the source's (the games' play config).
    assert om["config"]["settings"]["target_q_rescale"] is False
    assert sm["config"]["settings"]["target_q_rescale"] is True
    assert {k: v for k, v in om["config"]["settings"].items() if k != "target_q_rescale"} == \
        {k: v for k, v in sm["config"]["settings"].items() if k != "target_q_rescale"}
    assert om["config"]["dataclasses"] == sm["config"]["dataclasses"]
    assert rec["games_played_with_target_q_rescale"] is True
    assert om["inputs"]["checkpoint"]["sha256"] == sm["inputs"]["checkpoint"]["sha256"]
    assert (out / "gen_0000" / "manifest.json").is_file()
    # Every array except the target is byte-identical to the source's.
    a, _ = load_generation_rows(src_c)
    r, _ = load_generation_rows(out_c)
    assert set(a) == set(r)
    for k in a:
        if k != "policy_target":
            assert np.array_equal(a[k], r[k]), k
            assert a[k].dtype == r[k].dtype, k
    assert r["policy_target"].dtype == a["policy_target"].dtype


def test_retarget_stats_describe_the_rebuilt_rows(pair: tuple[Path, Path, Path, Path, Path]) -> None:
    _, _, source, _, out = pair
    collect = out / "gen_0001" / "collect"
    arrays, _ = load_generation_rows(collect)
    expected = policy_stats(arrays)
    old = tripwire_table(source)[0]
    assert abs(old["target_entropy"] - expected["target_entropy"]) > 1e-3
    assert abs(old["kl_target_prior"] - expected["kl_target_prior"]) > 1e-3
    manifest = json.loads((collect / "manifest.json").read_text())
    for stats in (manifest["stats"], json.loads((collect / "stats.json").read_text())):
        for key in ("target_entropy", "kl_target_prior", "top1_agreement"):
            assert stats[key] == pytest.approx(expected[key]), key
    # Choose a threshold where the source and retarget give opposite decisions.
    limit = (old["target_entropy"] + expected["target_entropy"]) / 2
    breaches = check_tripwires(tripwire_table(out), {"min_target_entropy": limit})
    assert bool(breaches) == (expected["target_entropy"] < limit)


def test_an_arm_trains_on_the_retargeted_collect_and_the_source_never_moves(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pair: tuple[Path, Path, Path, Path, Path]) -> None:
    openings, model_config, rescaled, _, out = pair
    monkeypatch.setattr("chess_anti_engine.simple_rl.collect._open_stockfish",
                        lambda _s: __import__("tests.simple_rl_helpers", fromlist=["QuietStockfish"])
                        .QuietStockfish([0.0, 1.0, 0.0]))
    before = sha256_tree(rescaled)
    # The rescale-ON flags (the source's) are refused: they would pin a target the arm does not train on.
    wrong = _argv(tmp_path / "arm_wrong", openings, model_config, *TEMP0, "--collect-from", str(out),
                  init=out / "gen_0000" / "model.pt")
    with pytest.raises(SystemExit, match="target_q_rescale"):
        simple_rl_loop.main(wrong)
    arm = _argv(tmp_path / "arm", openings, model_config, *TEMP0, "--no-target-q-rescale", "--collect-from",
                str(out), init=out / "gen_0000" / "model.pt")
    assert simple_rl_loop.main(arm) == 0
    pinned = json.loads((tmp_path / "arm" / "run_config.json").read_text())["settings"]
    assert pinned["no_target_q_rescale"] is True
    ref = json.loads((tmp_path / "arm" / "gen_0001" / "collect" / "manifest.json").read_text())
    assert ref["collect_reference"]["source_run_dir"] == str(out.resolve())
    assert (tmp_path / "arm" / "gen_0001" / "train" / "manifest.json").is_file()
    assert sha256_tree(rescaled) == before


def test_retarget_refusals(pair: tuple[Path, Path, Path, Path, Path], tmp_path: Path) -> None:
    _, _, rescaled, searched, out = pair
    with pytest.raises(ValueError, match="exists"):
        retarget_collect(source_run_dir=rescaled, generation=1, out_run_dir=out)
    with pytest.raises(ValueError, match="already has target_q_rescale"):
        retarget_collect(source_run_dir=searched, generation=1, out_run_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()
    with pytest.raises(ValueError, match="is itself a retarget"):
        retarget_collect(source_run_dir=out, generation=1, out_run_dir=tmp_path / "y")


def test_a_kill_before_publishing_leaves_nothing_a_rerun_refuses(
        pair: tuple[Path, Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, rescaled, _, _ = pair
    out = tmp_path / "killed"
    real_rename = Path.rename

    def killed(_self: Path, _target: Path) -> Path:
        raise KeyboardInterrupt("killed between seal and publish")

    monkeypatch.setattr(Path, "rename", killed)
    with pytest.raises(KeyboardInterrupt):
        retarget_collect(source_run_dir=rescaled, generation=1, out_run_dir=out)
    monkeypatch.setattr(Path, "rename", real_rename)
    assert not out.exists()
    assert not (tmp_path / ".killed.partial").exists()
    retarget_collect(source_run_dir=rescaled, generation=1, out_run_dir=out)  # the rerun is accepted
    assert (out / "gen_0001" / "collect" / "manifest.json").is_file()


def _arrays(n: int = 3) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    width = 8
    target = np.zeros((n, width), dtype=np.float16)
    target[:, :2] = 0.5
    arrays = {"policy_target": target, "has_policy": np.ones(n, dtype=np.uint8),
              "has_root_log_prior": np.zeros(n, dtype=np.uint8)}
    return arrays, {"tb_policy_override": np.zeros(n, dtype=bool)}


def test_a_policy_row_without_root_stats_is_refused_unless_solved_or_tablebase() -> None:
    arrays, meta = _arrays()
    with pytest.raises(ValueError, match="3 policy rows have no root statistics"):
        rebuild_rows(arrays, meta, cfg=None)
    arrays["policy_target"][0] = 0
    arrays["policy_target"][0, 3] = 1.0  # a solved root: one-hot, kept
    meta["tb_policy_override"][1] = True  # a tablebase override, kept
    arrays["has_policy"][2] = 0  # no policy target: untouched
    out, counts = rebuild_rows(arrays, meta, cfg=None)
    assert np.array_equal(out, arrays["policy_target"])
    assert counts["kept_solved_root"] == 1
    assert counts["kept_tablebase_override"] == 1
    assert counts["no_policy_untouched"] == 1
    assert counts["rebuilt"] == 0


def test_a_hard_kill_at_publish_leaves_a_partial_that_the_first_rerun_clears(
        pair: tuple[Path, Path, Path, Path, Path], tmp_path: Path) -> None:
    """A real kill (no exception cleanup) at the PUBLISHING rename -- only the rename of
    the .partial dir is patched, so every shard write inside it completes and both
    manifests are sealed there (asserted in the child) -- leaves .<name>.partial on
    disk; the next attempt removes it and succeeds."""
    import subprocess
    import sys

    _, _, rescaled, _, _ = pair
    out = tmp_path / "hard"
    code = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from chess_anti_engine.simple_rl.retarget import retarget_collect\n"
        "_real = Path.rename\n"
        "def _rename(self, target):\n"
        "    if self.name.endswith('.partial'):\n"
        "        assert (self / 'gen_0001' / 'collect' / 'manifest.json').is_file()\n"
        "        assert (self / 'gen_0000' / 'manifest.json').is_file()\n"
        "        os._exit(9)\n"
        "    return _real(self, target)\n"
        "Path.rename = _rename\n"
        "retarget_collect(source_run_dir=Path(sys.argv[1]), generation=1, out_run_dir=Path(sys.argv[2]))\n"
    )
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-c", code, str(rescaled), str(out)], cwd=repo,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=False)
    assert proc.returncode == 9
    partial = tmp_path / ".hard.partial"
    assert partial.is_dir()  # the kill skipped the cleanup
    assert not out.exists()
    retarget_collect(source_run_dir=rescaled, generation=1, out_run_dir=out)
    assert (out / "gen_0001" / "collect" / "manifest.json").is_file()
    assert not partial.exists()
