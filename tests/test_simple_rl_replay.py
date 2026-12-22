"""``simple_rl_loop.py replay``: an off-policy bring-up over another run's sealed collects (simple_rl/replay.py).

Pinned here, on a tiny net and tiny synthetic source stores: the replay trains exactly what the loop's own train
stages would over the same rows (byte-identical weights, window by window: each window restores the previous
window's RAW model.pt and optimizer, the average plays); the presentation schedule and its two-presentation ceiling;
held-out games are never presented; an unsealed, short or edited source is refused, as is a partial output dir;
sources are trained in the listed order; every accepted flag is recorded with its realised value and a flag that
reaches no setting is refused; the output starts the loop through --init-checkpoint --init-optimizer-state
checkpoint; and the normal loop's doors still refuse off-policy rows (the replay's own run dir included).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import replay as rp
from chess_anti_engine.simple_rl.common import sha256_tree
from tests.simple_rl_helpers import TINY_ARCH

HOLDOUT = 0.25
ROWS = 40


def _held(game_id: int) -> bool:
    """The learner's hold-out rule, restated here (not imported) so a broken rule cannot also blind the test."""
    h = hashlib.sha256(f"holdout:{int(game_id)}".encode()).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64) < HOLDOUT


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _arch() -> dict[str, Any]:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig

    return {"_schema_version": ARCH_SCHEMA_VERSION, **asdict(ModelConfig()), **TINY_ARCH}


def _source_run(root: Path, gens: int, *, rows: int = ROWS) -> Path:
    """A sealed source run: generations 1..gens of synthetic rows (x[0,0,0] = generation), game ids 1000 g + i // 4."""
    from tests.test_simple_rl_learn import _write_generation

    run = root / "source_run"
    for g in range(1, gens + 1):
        _write_generation(run, g, rows)
        collect = run / f"gen_{g:04d}" / "collect"
        (collect / "games.jsonl").write_text("".join(json.dumps({"game_id": 1000 * g + i}) + "\n"
                                                     for i in range(math.ceil(rows / 4))))
        manifest = {"schema": "SIMPLE_RL_STAGE_V1", "stage": "collect", "generation": g,
                    "config": {"arch": _arch(), "settings": {"device": "cpu"}},
                    "inputs": {"checkpoint": {"path": "actor.pt", "sha256": f"{g:064x}"}},
                    "outputs": {"shards": {"path": str(collect / "shards"), "sha256": sha256_tree(collect / "shards")},
                                "games": {"path": str(collect / "games.jsonl"),
                                          "sha256": sha256_tree(collect / "games.jsonl")}},
                    "counts": {"rows": rows, "shards": 1, "games": math.ceil(rows / 4)}, "stats": {}}
        (collect / "manifest.json").write_text(json.dumps(manifest))
    (run / "run_config.json").write_text(json.dumps({"settings": {"holdout_frac": HOLDOUT}}))
    return run


def _sources_file(root: Path, run: Path, gens: list[int], name: str = "sources.txt") -> Path:
    path = root / name
    path.write_text("# ordered\n" + "".join(f"{run / f'gen_{g:04d}' / 'collect'}\n" for g in gens))
    return path


def _model_config(root: Path) -> Path:
    path = root / "tiny.json"
    path.write_text(json.dumps(TINY_ARCH))
    return path


# Arm VA's train flags (launch_scratch_VA.sh), at a tiny batch.
VA_TRAIN = ["--presentations", "2", "--batch-size", "8", "--optimizer", "nadamw", "--lr", "1e-3",
            "--lr-schedule", "flat", "--warmup-steps", "6", "--warmup-start", "0", "--optimizer-state", "continue",
            "--init-optimizer-state", "fresh", "--grad-clip", "zclip", "--mirror-prob", "0.5",
            "--mirror-rule", "no_castling_rights", "--w-policy", "1", "--w-wdl", "0.25", "--value-outcome-weight", "1",
            "--value-search-weight", "0", "--train-target-temp", "1.0", "--kl-policy", "0", "--kl-wdl", "0",
            "--sl-mix-frac", "0", "--holdout-frac", str(HOLDOUT), "--snapshot-updates", "2",
            "--value-head-lr-mult", "0.25", "--weight-average", "tail", "--weight-average-tail-start", "0"]


def _argv(out: Path, sources: Path, model_config: Path, *extra: str) -> list[str]:
    return ["replay", "--out-dir", str(out), "--sources-file", str(sources), "--model-config", str(model_config),
            "--seed", "5", "--device", "cpu", *VA_TRAIN, *extra]


@pytest.fixture(scope="module")
def replayed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from scripts import simple_rl_loop

    root = tmp_path_factory.mktemp("replay")
    src = _source_run(root, 3)
    sources = _sources_file(root, src, [1, 2, 3])
    out = root / "out"
    argv = _argv(out, sources, _model_config(root))
    assert simple_rl_loop.main(argv) == 0
    return {"root": root, "src": src, "out": out, "argv": argv,
            "manifest": json.loads((out / rp.REPLAY_MANIFEST).read_text())}


def _train_manifest(run: Path, k: int) -> dict[str, Any]:
    return json.loads((run / f"gen_{k:04d}" / "train" / "manifest.json").read_text())


def _trainable(g: int) -> int:
    return sum(1 for i in range(ROWS) if not _held(1000 * g + i // 4))


def test_the_schedule_is_the_loops_two_generation_window_and_each_row_is_presented_at_most_twice(
        replayed: dict[str, Any]) -> None:
    m = replayed["manifest"]
    assert m["off_policy_replay"] is True
    assert [w["source_indices"] for w in m["windows"]] == [[1], [1, 2], [2, 3]]
    for w in m["windows"]:
        rows = sum(_trainable(g) for g in w["source_indices"])
        assert w["rows_presented"] == rows
        assert w["updates"] == w["planned_updates"] == math.ceil(rows / 8)
    trainable = [_trainable(g) for g in (1, 2, 3)]
    assert [s["planned_presentations"] for s in m["sources"]] == [2, 2, 1]
    assert [s["presentations_histogram"] for s in m["sources"]] == [
        {"2": trainable[0]}, {"2": trainable[1]}, {"1": trainable[2]}]
    assert all(s["holdout_presented"] == 0 for s in m["sources"])
    assert m["totals"]["updates"] == sum(w["updates"] for w in m["windows"])
    assert m["totals"]["peak_rss_bytes"] > 0
    assert all(w["peak_rss_bytes"] > 0 for w in m["windows"])


def test_each_window_trains_from_the_previous_raw_weights_and_optimizer_and_plays_the_tail_average(
        replayed: dict[str, Any]) -> None:
    run = replayed["out"] / rp.REPLAY_RUN
    for k in (2, 3):
        t, prev = _train_manifest(run, k), _train_manifest(run, k - 1)
        raw = prev["outputs"]["model"]["sha256"]
        assert t["inputs"]["init_checkpoint"]["sha256"] == raw
        assert t["inputs"]["prev_trainer_checkpoint"]["sha256"] == raw
        assert raw != prev["outputs"]["model_avg"]["sha256"]
        assert t["summary"]["optimizer_continued"] is True
        assert t["summary"]["start_step"] == prev["summary"]["end_step"]
        # tail average restarts each window: it averages exactly this window's updates
        wa = t["summary"]["weight_average"]
        assert (wa["mode"], wa["first_update"], wa["last_update"]) == ("tail", 1, t["summary"]["updates"])
    assert _train_manifest(run, 1)["summary"]["optimizer_continued"] is False
    out = replayed["out"]
    assert _sha(out / "model.pt") == _train_manifest(run, 3)["outputs"]["model"]["sha256"]
    assert _sha(out / "model_avg.pt") == _train_manifest(run, 3)["outputs"]["model_avg"]["sha256"]
    m = replayed["manifest"]
    assert m["weights"]["plays"] == "model_avg.pt"
    assert m["weights"]["average"] == "tail"
    for w in m["windows"]:
        r = w["realised"]
        assert r["value_head_lr"]["mult"] == 0.25
        assert r["value_head_lr"]["applied"] is True
        assert r["value_head_step_ratio"] == pytest.approx(0.25, rel=1e-3)
        assert (r["w_wdl"], r["amp"], r["mirror_rule"], r["grad_clip"]["mode"]) == (0.25, False, "no_castling_rights",
                                                                                     "zclip")
        assert r["rows_per_optimizer_step"]["max"] == 8
        assert r["weight_decay"]
        assert all(lr > 0 for lr in r["lr_after_window"])
        # the mechanism reading: held-out and trained rows, raw and averaged weights
        assert w["heldout_newest_raw"]["rows"] > 0
        assert w["heldout_newest_average"]["rows"] > 0
        for g in map(str, w["source_indices"]):
            reading = w["trained_rows"][g]
            assert reading["rows"] > 0
            assert {"raw", "average"} <= set(reading)
            assert reading["game_ids"]
            assert not any(_held(gid) for gid in reading["game_ids"]), "a held-out game in the trained-row sample"
            assert math.isfinite(reading["raw"]["value_nll"])
            assert math.isfinite(reading["average"]["policy_ce"])
    assert [w["trained_rows"][str(g)]["presentations_so_far"] for w in m["windows"][1:]
            for g in w["source_indices"]] == [2, 1, 2, 1]


def test_each_windows_first_and_last_update_lr_is_measured_and_warmup_runs_once(replayed: dict[str, Any]) -> None:
    """--warmup-steps 6 over windows of ~4 / ~8 / ~8 updates: window 1 ends below the peak, window 2 starts below it
    and ends at it, window 3 trains at it throughout (warmup is not re-applied per window). Read at each update off
    the optimizer, so an lr echoed from --lr would fail."""
    peak = 1e-3
    lrs = [w["realised"]["lr_per_update"] for w in replayed["manifest"]["windows"]]
    assert all(set(x) == {"NAdam"} for x in lrs), lrs
    w1, w2, w3 = (x["NAdam"] for x in lrs)
    assert [w["steps"] for w in (w1, w2, w3)] == [w["updates"] for w in replayed["manifest"]["windows"]]
    assert all(lr < peak for lr in w1["lr_first_update"] + w1["lr_last_update"])
    assert all(lr < peak for lr in w2["lr_first_update"])
    assert w2["lr_last_update"] == pytest.approx([peak] * len(w2["lr_last_update"]))
    assert w3["lr_first_update"] == pytest.approx([peak] * len(w3["lr_first_update"]))
    assert w3["lr_last_update"] == pytest.approx([peak] * len(w3["lr_last_update"]))
    assert w1["lr_first_update"][0] < w1["lr_last_update"][0] < w2["lr_first_update"][0]


@pytest.mark.parametrize("change", ["rows", "sidecar", "games", "split", "manifest"])
def test_replay_cannot_reseal_a_source_changed_after_planning(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 2)
    store = src / "gen_0001" / "collect"
    real_plan = simple_rl_loop.replay_plan

    def plan_then_change(*args: Any, **kwargs: Any) -> dict[str, Any]:
        plan = real_plan(*args, **kwargs)
        if change == "rows":
            # An intact Zarr shard of the same size, different training data.
            shard = store / "shards" / "shard_00000.zarr"
            shutil.rmtree(shard)
            shutil.copytree(src / "gen_0002" / "collect" / "shards" / shard.name, shard)
        elif change == "sidecar":
            meta = store / "shards" / "shard_00000.meta.npz"
            with np.load(meta) as z:
                arrays = dict(z)
            arrays["game_id"] = arrays["game_id"][::-1]
            np.savez(meta, **arrays)
        elif change == "games":
            (store / "games.jsonl").write_text("{}\n")
        elif change == "split":
            (src / "run_config.json").write_text(json.dumps({"settings": {"holdout_frac": 0.5}}))
        else:
            (store / "manifest.json").unlink()
        return plan

    monkeypatch.setattr(simple_rl_loop, "replay_plan", plan_then_change)
    monkeypatch.setattr(simple_rl_loop, "do_train", lambda *_: pytest.fail("reached training"))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"replay: .*gen_0001"):
        simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [1, 2]), _model_config(tmp_path)))
    assert not (out / rp.REPLAY_RUN / "gen_0001" / "collect" / "manifest.json").exists()
    assert not (out / rp.REPLAY_MANIFEST).exists()


def test_a_source_changed_between_windows_is_refused_before_the_next_window_trains(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each window re-hashes its sources' shards (lineage.verify_stage on the reference): a shard file of source 3
    edited after window 2 sealed stops window 3 before it trains."""
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 3)
    real = simple_rl_loop.do_train

    def tamper_before_window_3(a: Any, run_dir: Path, g: int) -> None:
        if g == 3:
            chunk = next(p for p in sorted((src / "gen_0003" / "collect" / "shards" / "shard_00000.zarr").rglob("*"))
                         if p.is_file() and p.stat().st_size > 0)
            chunk.write_bytes(chunk.read_bytes() + b"\0")
        real(a, run_dir, g)

    monkeypatch.setattr(simple_rl_loop, "do_train", tamper_before_window_3)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="changed after the reference was sealed"):
        simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [1, 2, 3]), _model_config(tmp_path)))
    run = out / rp.REPLAY_RUN
    assert (run / "gen_0002" / "train" / "manifest.json").is_file()
    assert not (run / "gen_0003" / "train" / "manifest.json").exists()
    assert not (out / rp.REPLAY_MANIFEST).exists()


def test_replay_is_byte_identical_to_the_loops_own_train_stages_over_the_same_rows(
        replayed: dict[str, Any], tmp_path: Path) -> None:
    """Control: an ordinary loop run dir whose generations 1..3 ARE the source collects (copied in, as if played
    on-policy) and whose generation 0 is the replay's init, trained by the loop's do_train. Same weights at every
    window: replay adds nothing to the train step."""
    from scripts import simple_rl_loop

    run = replayed["out"] / rp.REPLAY_RUN
    ctrl = tmp_path / "control"
    shutil.copytree(run / "gen_0000", ctrl / "gen_0000")
    for g in (1, 2, 3):
        shutil.copytree(replayed["src"] / f"gen_{g:04d}" / "collect", ctrl / f"gen_{g:04d}" / "collect")
    a = simple_rl_loop.parser().parse_args(replayed["argv"])
    a.command = "train"  # the control must exercise the ordinary training path
    for g in (1, 2, 3):
        assert simple_rl_loop.do_train(a, ctrl, g) is None
        for name in ("model.pt", "model_avg.pt", "presented.npz"):
            assert _sha(ctrl / f"gen_{g:04d}" / "train" / name) == _sha(run / f"gen_{g:04d}" / "train" / name), \
                (g, name)


def test_held_out_games_are_never_presented(replayed: dict[str, Any]) -> None:
    run, src = replayed["out"] / rp.REPLAY_RUN, replayed["src"]
    held_total = 0
    for k in (1, 2, 3):
        with np.load(run / f"gen_{k:04d}" / "train" / "presented.npz") as z:
            gens, rows = z["gen"], z["row"]
        for g in np.unique(gens):
            with np.load(src / f"gen_{int(g):04d}" / "collect" / "shards" / "shard_00000.meta.npz") as meta:
                games = meta["game_id"][rows[gens == g]]
            assert not any(_held(int(x)) for x in games)
    for g in (1, 2, 3):
        held_total += sum(1 for i in range(ROWS) if _held(1000 * g + i // 4))
    assert held_total > 0, "the fixture must hold some games out"


def test_sources_are_trained_in_the_listed_order(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 3)
    out = tmp_path / "out"
    assert simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [3, 1, 2]), _model_config(tmp_path))) == 0
    m = json.loads((out / rp.REPLAY_MANIFEST).read_text())
    want = [f"source_run/gen_{g:04d}/collect" for g in (3, 1, 2)]
    assert [s["label"] for s in m["sources"]] == want
    assert [w["sources"] for w in m["windows"]] == [want[:1], want[:2], want[1:]]
    run = out / rp.REPLAY_RUN
    # window 1 presented source gen 3's rows (x[0,0,0] == 3) through the reference
    ref = json.loads((run / "gen_0001" / "collect" / "manifest.json").read_text())
    assert ref["collect_reference"]["source_collect_dir"] == str(src / "gen_0003" / "collect")
    assert ref[rp.OFF_POLICY_REPLAY]["source_index"] == 1
    with np.load(run / "gen_0001" / "train" / "presented.npz") as z:
        assert set(z["gen"].tolist()) == {1}
        assert z["row"].size == _trainable(3)


def test_a_row_past_two_presentations_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 2)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"presented 4 times \(> 2\)"):
        simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [1, 1, 2]), _model_config(tmp_path)))
    assert not out.exists()
    # a copy of a source at another path holds the same games
    shutil.copytree(src / "gen_0001" / "collect", tmp_path / "copy" / "gen_0001" / "collect")
    (tmp_path / "copy" / "run_config.json").write_text(json.dumps({"settings": {"holdout_frac": HOLDOUT}}))
    listing = tmp_path / "copied.txt"
    listing.write_text(f"{src / 'gen_0001' / 'collect'}\n{tmp_path / 'copy' / 'gen_0001' / 'collect'}\n")
    with pytest.raises(SystemExit, match=r"presented 3 times \(> 2\).*copy/gen_0001/collect"):
        simple_rl_loop.main(_argv(out, listing, _model_config(tmp_path)))
    # within the ceiling (one presentation each) a game in two sources is still refused
    with pytest.raises(SystemExit, match="held by more than one source"):
        simple_rl_loop.main([*_argv(out, _sources_file(tmp_path, src, [1, 1]), _model_config(tmp_path)),
                             "--presentations", "1"])
    assert not out.exists()


def _hold_out(src: Path, g: int) -> None:
    """Give every row of source generation ``g`` to games of the hold-out, and seal it again."""
    collect = src / f"gen_{g:04d}" / "collect"
    ids = [i for i in range(1000 * g, 1000 * g + 500) if _held(i)][:math.ceil(ROWS / 4)]
    meta = collect / "shards" / "shard_00000.meta.npz"
    with np.load(meta) as z:
        fields: dict[str, Any] = dict(z)
    fields["game_id"] = np.repeat(np.asarray(ids, dtype=np.int64), 4)
    np.savez(meta, **fields)
    (collect / "games.jsonl").write_text("".join(json.dumps({"game_id": i}) + "\n" for i in ids))
    manifest = json.loads((collect / "manifest.json").read_text())
    for ref in manifest["outputs"].values():
        ref["sha256"] = sha256_tree(Path(ref["path"]))
    (collect / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(("held", "presentations", "window", "sources"), [
    ((1,), "2", 1, (1,)),      # window 2 would have rows
    ((2, 3), "2", 3, (2, 3)),  # windows 1 and 2 would train first
    ((2,), "1", 2, (2,)),
])
def test_a_window_without_a_trainable_row_is_refused_before_anything_is_written(
        tmp_path: Path, held: tuple[int, ...], presentations: str, window: int, sources: tuple[int, ...]) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 3)
    for g in held:
        _hold_out(src, g)
    names = ", ".join(f"source_run/gen_{g:04d}/collect" for g in sources)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=rf"replay: window {window} has nothing to train on: holdout_frac 0\.25 holds out "
                                         rf"every game of its source\(s\) {names}\. "):
        simple_rl_loop.main([*_argv(out, _sources_file(tmp_path, src, [1, 2, 3]), _model_config(tmp_path)),
                             "--presentations", presentations])
    assert not out.exists()


def test_a_wholly_held_out_source_beside_others_is_replayed_without_its_rows(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 3)
    _hold_out(src, 2)
    out = tmp_path / "out"
    assert simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [1, 2, 3]), _model_config(tmp_path))) == 0
    m = json.loads((out / rp.REPLAY_MANIFEST).read_text())
    assert [w["source_rows_presented"] for w in m["windows"]] == [_trainable(1), _trainable(1), _trainable(3)]
    assert [s["presentations_histogram"] for s in m["sources"]] == [{"2": _trainable(1)}, {}, {"1": _trainable(3)}]


@pytest.mark.parametrize("damage", ["unsealed", "short", "edited", "holdout", "encoding", "reference", "shard_count",
                                    "union", "link"])
def test_an_unsealed_short_or_mismatched_source_is_refused(tmp_path: Path, damage: str) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 2)
    collect = src / "gen_0002" / "collect"
    manifest = json.loads((collect / "manifest.json").read_text())
    match = {"unsealed": "is not sealed", "short": "manifest recorded", "edited": "no longer matches",
             "holdout": "holdout_frac 0.1", "encoding": "encoded for another", "reference": "reference collect",
             "shard_count": "1 shards on disk, its manifest recorded 2", "union": "is a union of other collects",
             "link": "directory link"}[damage]
    if damage == "unsealed":
        (collect / "manifest.json").unlink()
    elif damage == "link":
        (collect / "shards" / "extra").symlink_to(collect / "shards" / "shard_00000.zarr", target_is_directory=True)
    elif damage == "short":
        manifest["counts"]["rows"] = ROWS + 1
    elif damage == "edited":
        (collect / "games.jsonl").write_text("{}\n")
    elif damage == "holdout":
        (src / "run_config.json").write_text(json.dumps({"settings": {"holdout_frac": 0.1}}))
    elif damage == "encoding":
        manifest["config"]["arch"]["input_extra_features"] = "none"
    elif damage == "reference":
        manifest["collect_reference"] = {"source_collect_dir": "elsewhere"}
    elif damage == "shard_count":
        manifest["counts"]["shards"] = 2
    else:
        manifest["union"] = {"sources": [], "accepted_rule_sets": ["any_twofold+claimable"]}
    if damage in ("short", "encoding", "reference", "shard_count", "union"):
        (collect / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=match):
        simple_rl_loop.main(_argv(out, _sources_file(tmp_path, src, [1, 2]), _model_config(tmp_path)))
    assert not out.exists()


def test_a_partial_or_used_output_dir_is_refused_not_appended_to(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 2)
    argv = _argv(tmp_path / "out", _sources_file(tmp_path, src, [1, 2]), _model_config(tmp_path))
    real = simple_rl_loop.do_train

    def die_at_window_2(a: Any, run_dir: Path, g: int) -> None:
        if g == 2:
            raise KeyboardInterrupt
        real(a, run_dir, g)

    monkeypatch.setattr(simple_rl_loop, "do_train", die_at_window_2)
    with pytest.raises(KeyboardInterrupt):
        simple_rl_loop.main(argv)
    monkeypatch.setattr(simple_rl_loop, "do_train", real)
    assert not (tmp_path / "out" / rp.REPLAY_MANIFEST).exists()
    before = sorted(str(p) for p in (tmp_path / "out").rglob("*"))
    with pytest.raises(SystemExit, match="never resumes or appends"):
        simple_rl_loop.main(argv)
    assert sorted(str(p) for p in (tmp_path / "out").rglob("*")) == before
    # an empty pre-made dir is fine
    (tmp_path / "empty").mkdir()
    assert simple_rl_loop.main(_argv(tmp_path / "empty", _sources_file(tmp_path, src, [1, 2]),
                                     _model_config(tmp_path), "--presentations", "1")) == 0


@pytest.mark.parametrize(("flags", "match"), [
    (["--sample-with-replacement", "--window", "2", "--updates", "3", "--snapshot-updates", ""],
     "sample-with-replacement has no per-row"),
    (["--sample-with-replacement"], "snapshot_updates applies to the exact-once schedule only"),
    (["--optimizer-state", "fresh"], "--optimizer-state continue"),
    (["--init-optimizer-state", "checkpoint"], "random weights"),
])
def test_settings_replay_cannot_honour_are_refused(tmp_path: Path, flags: list[str], match: str) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 1)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=match):
        simple_rl_loop.main([*_argv(out, _sources_file(tmp_path, src, [1]), _model_config(tmp_path)), *flags])
    assert not out.exists()


def _replay_dests() -> set[str]:
    """Every dest the replay parser sets (argparse sets each one, given or defaulted)."""
    from scripts import simple_rl_loop

    a = simple_rl_loop.parser().parse_args(["replay", "--out-dir", "o", "--sources-file", "s", "--model-config", "m",
                                            "--seed", "1"])
    return set(vars(a)) - {"command"}


def test_every_flag_is_recorded_with_its_realised_value(replayed: dict[str, Any]) -> None:
    m = replayed["manifest"]
    flags = m["flags"]
    assert set(flags) == _replay_dests()
    given = {"presentations": 2, "batch_size": 8, "lr": 1e-3, "warmup_steps": 6, "optimizer_state": "continue",
             "grad_clip": "zclip", "mirror_rule": "no_castling_rights", "w_wdl": 0.25, "holdout_frac": HOLDOUT,
             "snapshot_updates": [2], "value_head_lr_mult": 0.25, "weight_average": "tail", "seed": 5,
             "device": "cpu", "train_target_temp": 1.0}
    for k, v in given.items():
        assert flags[k]["requested"] == v, k
    # read off the trainer / optimizer / sampler / ledger, not the settings
    realised = {"presentations": 2, "batch_size": 8, "warmup_steps": 6, "optimizer_state": "continue",
                "grad_clip": "zclip", "mirror_rule": "no_castling_rights", "mirror_prob": 0.5, "w_wdl": 0.25,
                "snapshot_updates": [2], "value_head_lr_mult": 0.25, "weight_average": "tail",
                "weight_average_tail_start": 0.0, "seed": 5, "device": "cpu", "train_target_temp": 1.0,
                "accum_steps": 1}
    for k, v in realised.items():
        assert flags[k]["realised"] == v, k
    assert all(lr == pytest.approx(1e-3) for lrs in flags["lr"]["realised"].values() for lr in lrs)
    assert m["realised_differs"] == []
    assert flags["model_config"]["realised"]["embed_dim"] == TINY_ARCH["embed_dim"]
    assert flags["sources_file"]["realised"] == [str(replayed["src"] / f"gen_{g:04d}" / "collect") for g in (1, 2, 3)]
    assert flags["allow_busy_gpu"]["realised"] == "OK cpu-only"
    assert flags["threads"]["realised"] >= 1


def test_a_flag_that_reaches_no_setting_or_is_realised_differently_is_refused(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    a = simple_rl_loop.parser().parse_args(_argv(tmp_path / "o", tmp_path / "s", tmp_path / "m"))
    settings = simple_rl_loop.train_settings(a, tmp_path / "o" / "run")
    own = {"out_dir": "o", "sources_file": [], "model_config": {}, "init_checkpoint": None, "threads": 1,
           "allow_busy_gpu": "OK"}
    assert set(simple_rl_loop.replay_flag_record(a, settings, own)) == _replay_dests()
    # a value the settings dropped (here: the value-head multiplier back at its default)
    with pytest.raises(SystemExit, match=r"--value-head-lr-mult 0\.25 reached the train settings as 1\.0"):
        simple_rl_loop.replay_flag_record(a, replace(settings, value_head_lr_mult=1.0), own)
    # a parsed flag with no setting behind it
    bogus = argparse.Namespace(**vars(a), bogus_knob=3)
    with pytest.raises(SystemExit, match="--bogus-knob reaches no train setting"):
        simple_rl_loop.replay_flag_record(bogus, settings, own)
    with pytest.raises(SystemExit, match="--threads has no realised value"):
        simple_rl_loop.replay_flag_record(a, settings, {k: v for k, v in own.items() if k != "threads"})


def test_the_output_starts_the_loop_with_its_optimizer_state(replayed: dict[str, Any], tmp_path: Path) -> None:
    """The continuation path: `train --init-checkpoint <out>/model.pt --init-optimizer-state checkpoint`. Its loader
    (init_run, preflight_init_optimizer, init_optimizer_from_checkpoint: unchanged since the arm VA pin 5bc99931f)
    accepts the replay's model.pt and restores its moments."""
    from scripts import simple_rl_loop

    new = tmp_path / "next"
    simple_rl_loop.init_run(new, init_checkpoint=str(replayed["out"] / "model.pt"), random_init=False,
                            model_config=None, arch_from=None, seed=1)
    shutil.copytree(replayed["src"] / "gen_0001" / "collect", new / "gen_0001" / "collect")
    # as if the new run's generation 0 (the replay's model.pt) had played these rows: the lineage check reads the actor
    collect_manifest = new / "gen_0001" / "collect" / "manifest.json"
    m = json.loads(collect_manifest.read_text())
    m["inputs"]["checkpoint"] = {"path": str(new / "gen_0000" / "model.pt"), "sha256": _sha(new / "gen_0000" / "model.pt")}
    collect_manifest.write_text(json.dumps(m))
    va = list(VA_TRAIN)
    va[va.index("--init-optimizer-state") + 1] = "checkpoint"
    assert simple_rl_loop.main(["train", "--run-dir", str(new), "--openings-dir", str(tmp_path), "--generation", "1",
                                "--init-checkpoint", str(replayed["out"] / "model.pt"), "--seed", "9", "--no-eval",
                                *va]) == 0
    t = _train_manifest(new, 1)["summary"]
    got = t["optimizer_from_init_checkpoint"]
    assert got["state_entries"] > 0
    end = replayed["manifest"]["windows"][-1]["end_step"]
    assert got["state_step_min"] == got["state_step_max"] == end
    payload = torch.load(replayed["out"] / "model.pt", map_location="cpu", weights_only=False)
    assert {"model", "arch", "opt", "scheduler", "step", "opt_param_names", "zclip"} <= set(payload)


def test_the_normal_loop_still_refuses_off_policy_rows_and_the_replay_run_dir(
        replayed: dict[str, Any], tmp_path: Path) -> None:
    from scripts import simple_rl_loop
    from chess_anti_engine.simple_rl.reference import precheck_source
    from chess_anti_engine.simple_rl.union import union_collects

    run = replayed["out"] / rp.REPLAY_RUN
    a = simple_rl_loop.parser().parse_args(["collect", "--run-dir", str(tmp_path / "arm"), "--openings-dir",
                                            str(tmp_path), "--generation", "1", "--collect-from", str(run)])
    with pytest.raises(ValueError, match="is itself a reference collect"):
        precheck_source(run, 1, simple_rl_loop.collect_settings(a))
    with pytest.raises(ValueError, match="is a reference collect"):
        union_collects(source_run_dirs=[run, replayed["src"]], generation=1, out_run_dir=tmp_path / "u",
                       accept_rules="any_twofold+claimable")
    for command in (["run", "--generations", "4"], ["train", "--generation", "4"], ["collect", "--generation", "4"]):
        with pytest.raises(SystemExit, match="OFF_POLICY_REPLAY"):
            simple_rl_loop.main([command[0], "--run-dir", str(run), "--openings-dir", str(tmp_path), *command[1:],
                                 "--device", "cpu"])
    # replay's flags are not the loop's, abbreviated or not, and its subcommand is not abbreviable
    for argv in (["run", "--run-dir", "x", "--openings-dir", "x", "--generations", "1", "--sources-file", "s"],
                 ["collect", "--run-dir", "x", "--openings-dir", "x", "--generation", "1", "--sources", "s"],
                 ["repla", "--out-dir", "x"]):
        with pytest.raises(SystemExit) as exc:
            simple_rl_loop.parser().parse_args(argv)
        assert exc.value.code == 2


@pytest.mark.parametrize(("fraction", "sl", "steps", "smallest"), [(0.5, 28, 7, 8), (0.25, 9, 5, 5)])
def test_mixed_replay_counts_supervised_rows_in_optimizer_batches(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], fraction: float, sl: int, steps: int, smallest: int) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_sl_cursor import _shard

    src = _source_run(tmp_path, 1)
    corpus = tmp_path / "sl"
    _shard(corpus / "a.zarr", 0)
    _shard(corpus / "b.zarr", 1)
    out = tmp_path / "out"
    argv = _argv(out, _sources_file(tmp_path, src, [1]), _model_config(tmp_path),
                 "--sl-mix-dir", str(corpus), "--sl-mix-frac", str(fraction), "--presentations", "1")
    assert simple_rl_loop.main(argv) == 0
    plan = next(json.loads(line) for line in capsys.readouterr().out.splitlines() if '"stage": "replay_plan"' in line)
    m = json.loads((out / rp.REPLAY_MANIFEST).read_text())
    window = m["windows"][0]
    own = _trainable(1)
    assert own == 28
    assert window["realised"]["rows_per_optimizer_step"] == {
        "steps": steps, "min": smallest, "max": 8, "rows": own + sl}
    assert plan["train_rows_presented"] == own + sl
    for record in (plan, window, m["totals"]):
        assert record["source_rows_presented"] == own
        assert record["sl_rows_presented"] == sl
    assert window["rows_presented"] == m["totals"]["rows_presented"] == own + sl
    assert m["flags"]["batch_size"]["realised"] == 8
    assert m["realised_differs"] == []


def test_replay_distinguishes_inactive_controls_from_real_differences(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    src = _source_run(tmp_path, 2)
    out = tmp_path / "out"
    argv = _argv(out, _sources_file(tmp_path, src, [1, 2]), _model_config(tmp_path),
                 "--weight-average", "ema", "--weight-average-decay", "0.95", "--value-head-lr-mult", "1")
    assert simple_rl_loop.main(argv) == 0
    m = json.loads((out / rp.REPLAY_MANIFEST).read_text())
    assert m["realised_differs"] == []
    assert m["flags"]["weight_average_decay"]["realised"] == 0.95
    assert m["flags"]["weight_average_tail_start"]["realised"] is None
    assert m["flags"]["value_head_lr_mult"]["realised"] == 1.0
    for w in m["windows"]:
        assert w["realised"]["weight_average"]["decay"] == 0.95
        assert w["realised"]["value_head_step_ratio"] is None
    flags = m["flags"]
    flags["weight_average_decay"]["realised"] = 0.9501
    flags["value_head_lr_mult"]["requested"] = 0.25
    assert {d["flag"] for d in simple_rl_loop._realised_differs(flags)} == {
        "value_head_lr_mult", "weight_average_decay"}


def test_replay_checks_each_windows_step_ratio_within_tolerance(replayed: dict[str, Any]) -> None:
    from scripts import simple_rl_loop

    flags = dict(replayed["manifest"]["flags"])
    for last, differs in ((0.250001, False), (0.3, True), (None, True)):
        flags["value_head_lr_mult"] = {"requested": 0.25, "realised": [0.249999, last]}
        assert bool(simple_rl_loop._realised_differs(flags)) == differs


def test_replay_gathers_diagnostic_rows_once_and_rechecks_the_seals(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import collect, learn
    from tests.simple_rl_helpers import tiny_model

    src = _source_run(tmp_path, 2)
    run = tmp_path / "run"
    for g in (1, 2):
        store = src / f"gen_{g:04d}/collect"
        record, _ = rp.check_source(store, arch=_arch(), holdout_frac=HOLDOUT)
        rp.write_replay_reference(run_dir=run, index=g, store=store, record=record)

    settings = learn.TrainSettings(holdout_frac=HOLDOUT, seed=17, presentations=2)
    model = tiny_model()

    def diagnostic(samples: rp.TrainedRows | None) -> dict:
        return rp.trained_row_metrics(run_dir=run, generation=2, gens=[1, 2], holdout_frac=HOLDOUT,
                                      models={"raw": model}, device="cpu", seed=17, samples=samples)

    expected = diagnostic(None)
    loaded = []
    original = collect.read_shard_fields   # gather_rows' one shard read; it always content-validates what it reads

    def counted(path: Path, keys: tuple[str, ...] | None, *rest: Any) -> Any:
        assert keys is not None   # the window's fields, not the whole shard
        loaded.append(path)
        return original(path, keys, *rest)

    monkeypatch.setattr(collect, "read_shard_fields", counted)
    samples: rp.TrainedRows = {}
    train, _, _, ids = learn.load_window(run, 2, settings, replay_samples=samples)
    assert len(loaded) == 2
    for g in (1, 2):
        indices, sample = samples[g]
        np.testing.assert_array_equal(indices, ids[ids[:, 0] == g, 1])
        for key in ("x", "policy_target", "wdl_target", "legal_mask"):
            assert not np.shares_memory(train[key], sample[key])
    train["policy_target"][:] = 0  # the diagnostic must use original targets
    assert diagnostic(samples) == expected
    assert len(loaded) == 2
    samples[1][0][0] += 1
    with pytest.raises(ValueError, match="sample changed"):
        diagnostic(samples)
    samples[1][0][0] -= 1
    sidecar = src / "gen_0002/collect/shards/shard_00000.meta.npz"
    sidecar.write_bytes(sidecar.read_bytes() + b"changed")
    with pytest.raises(SystemExit, match="after the reference was sealed"):
        diagnostic(samples)


def test_replay_sample_preserves_the_original_draw_across_shards() -> None:
    from chess_anti_engine.simple_rl.common import seed_for

    held = [np.arange(4000) % 13 == 0, np.arange(3000) % 7 == 0, np.ones(20, dtype=bool)]
    paths = [Path(str(i)) for i in range(3)]
    group, actual = rp.trained_group(paths, held, generation=2, source=1, seed=17)
    rng = np.random.default_rng(seed_for(17, "replay-trained-rows", 2, 1))
    expected = np.sort(rng.choice(np.flatnonzero(~np.concatenate(held)), size=4096, replace=False))
    assert [s for s, _ in group] == paths
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.flatnonzero(np.concatenate([mask for _, mask in group])), expected)


@pytest.mark.parametrize("packed", [False, True])
def test_replay_forwards_the_sample_only_for_unpacked_windows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packed: bool) -> None:
    from scripts import simple_rl_loop

    from tests.test_simple_rl_packed_rows_e2e import _argv as loop_args, _production

    openings, config = _production(tmp_path, monkeypatch)
    src = tmp_path / "source"
    assert simple_rl_loop.main(loop_args(src, openings, config, 2)) == 0
    sources = _sources_file(tmp_path, src, [1, 2])
    original = rp.trained_row_metrics
    observed = []

    def inspect_sample(**kwargs: Any) -> dict:
        sample = kwargs.pop("samples")
        assert (sample is None) == packed
        if sample is not None:
            assert list(sample) == kwargs["gens"]
        observed.append(kwargs["generation"])
        result = original(**kwargs, samples=sample)
        if not packed:
            assert result == original(**kwargs)
        return result

    monkeypatch.setattr(rp, "trained_row_metrics", inspect_sample)
    options = ["--pack-window-rows"] if packed else []
    args = _argv(tmp_path / "out", sources, config, "--allow-capped-collect-rows", *options)
    assert simple_rl_loop.main(args) == 0
    assert observed == [1, 2]
