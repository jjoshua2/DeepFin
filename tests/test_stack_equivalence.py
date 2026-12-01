"""scripts/stack_equivalence.py: the cross-stack readouts of docs/operations.md (CPU only)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import rl_audit_score as ras
from scripts import simple_rl_loop
from scripts import stack_equivalence as se
from tests.test_simple_rl_resume import _setup
from tests.test_simple_rl_snapshots_arms import _argv, _stage

N_MOVES = 1858


@pytest.fixture
def collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real tiny sealed CPU collect (the same one tests/test_simple_rl_collect_gates.py reads)."""
    openings, model_config = _setup(tmp_path, monkeypatch)
    src = tmp_path / "src"
    assert simple_rl_loop.main(_stage(_argv(src, openings, model_config), "collect")) == 0
    return src / "gen_0001" / "collect"


def _rows(tmp_path: Path, n: int = 12) -> Path:
    rng = np.random.default_rng(0)
    legal = np.zeros((n, N_MOVES), dtype=bool)
    legal[:, :6] = True
    path = tmp_path / "rows.npz"
    np.savez(path, x=rng.standard_normal((n, 4)).astype(np.float32), legal=legal,
             game_id=np.arange(n) // 3)
    np.savez(tmp_path / "mask.npz", leak=np.arange(n) == 0)  # row 0 is "leaked"
    return path


def _priors(path: Path, rows: Path, pol: np.ndarray, wdl: np.ndarray) -> Path:
    sha = ras.load_rows(rows)["_record"]["rows_sha256"]
    np.savez(path, rows_sha256=np.array(sha), pol_base=pol, wdl_base=wdl, sha_base=np.array("x"))
    return path


def _forward(tmp_path: Path, rows: Path, a: Path, b: Path, *mask: str) -> dict[str, Any]:
    out = tmp_path / f"pair_{len(mask)}.json"
    assert se.main(["forward", str(a), str(b), "--rows", str(rows), *mask, "--out", str(out)]) == 0
    return json.loads(out.read_text())


def test_forward_identical_inputs_agree_exactly_and_a_flip_is_counted_on_kept_rows(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    rng = np.random.default_rng(1)
    pol = rng.standard_normal((12, N_MOVES)).astype(np.float32)
    wdl = rng.standard_normal((12, 3)).astype(np.float32)
    a = _priors(tmp_path / "a.npz", rows, pol, wdl)
    same = _forward(tmp_path, rows, a, _priors(tmp_path / "b.npz", rows, pol.copy(), wdl.copy()))
    assert same["bitwise_equal"]
    assert same["rows"] == 12
    assert all(v == 0.0 for v in same["disagreement"].values())

    pol[0, :6] = np.arange(6)[::-1]  # row 0: the reference's legal argmax is move 0 ...
    flipped = pol.copy()
    flipped[0, :6] = np.arange(6)  # ... and the other forward's is move 5
    a = _priors(tmp_path / "a.npz", rows, pol, wdl)
    b = _priors(tmp_path / "b.npz", rows, flipped, wdl)
    both = _forward(tmp_path, rows, a, b)
    assert both["disagreement"]["argmax_disagreement"] == pytest.approx(1 / 12)
    assert both["disagreement"]["wdl_max_abs"] == 0.0
    kept = _forward(tmp_path, rows, a, b, "--mask", f"{tmp_path / 'mask.npz'}:leak", "--mask-invert")
    assert kept["rows"] == 11
    assert kept["disagreement"]["argmax_disagreement"] == 0.0
    # Same rows file, another mask: a repeat read on all rows cannot judge a candidate read on fewer.
    with pytest.raises(se.Refused, match="different row selections"):
        se.judge(both, kept, 3.0)


def test_forward_refuses_priors_of_other_rows(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    pol, wdl = np.zeros((12, N_MOVES), np.float32), np.zeros((12, 3), np.float32)
    a = _priors(tmp_path / "a.npz", rows, pol, wdl)
    np.savez(tmp_path / "b.npz", rows_sha256=np.array("other"), pol_base=pol, wdl_base=wdl)
    with pytest.raises(SystemExit, match="re-run forward"):
        se.main(["forward", str(a), str(tmp_path / "b.npz"), "--rows", str(rows)])


def test_search_on_the_same_collect_agrees_exactly_and_sees_changed_visits(collect: Path, tmp_path: Path) -> None:
    from chess_anti_engine.replay.shard import (
        ShardMeta,
        load_shard_arrays,
        save_local_shard_arrays,
    )

    out = tmp_path / "same.json"
    assert se.main(["search", str(collect), str(collect), "--out", str(out)]) == 0
    same = json.loads(out.read_text())
    assert same["rows"] > 0
    assert same["visits_bitwise_equal"]
    assert all(v == 0.0 for v in same["disagreement"].values())

    copy = tmp_path / "copy" / "gen_0001" / "collect"
    shutil.copytree(collect, copy)
    for shard in sorted((copy / "shards").glob("shard_*.zarr")):
        arrays, meta = load_shard_arrays(shard, lazy=False, validate=True)
        visits = np.asarray(arrays["root_child_visits"]).copy()
        top = visits.argmax(1)
        visits[np.arange(len(visits)), top] = -1  # every root's most-visited child loses its lead
        arrays["root_child_visits"] = visits
        fields = {k: v for k, v in meta.items() if k in ShardMeta.__dataclass_fields__}
        shutil.rmtree(shard)
        save_local_shard_arrays(shard, arrs=arrays, meta=ShardMeta(**fields))
    out2 = tmp_path / "changed.json"
    assert se.main(["search", str(collect), str(copy), "--out", str(out2)]) == 0
    changed = json.loads(out2.read_text())
    assert changed["rows"] == same["rows"]
    assert changed["disagreement"]["top_visit_disagreement"] > 0.0
    assert changed["disagreement"]["log_prior_max_abs"] == 0.0  # the net outputs did not move


def _pair(kind: str, **d: float) -> dict[str, Any]:
    return {"kind": kind, "rows_sha256": "r", "selection_sha256": "s", "disagreement": d}


def test_judge_scales_the_repeat_and_flags_an_unscalable_zero(tmp_path: Path) -> None:
    rep = _pair("forward", argmax_disagreement=0.001, wdl_max_abs=0.002)
    assert se.judge(rep, _pair("forward", argmax_disagreement=0.003, wdl_max_abs=0.006), 3.0)["verdict"] == "PASS"
    assert se.judge(rep, _pair("forward", argmax_disagreement=0.0031, wdl_max_abs=0.0), 3.0)["verdict"] == "FAIL"
    zero = _pair("forward", argmax_disagreement=0.0, wdl_max_abs=0.002)
    assert se.judge(zero, _pair("forward", argmax_disagreement=0.0, wdl_max_abs=0.001), 3.0)["verdict"] == "PASS"
    assert se.judge(zero, _pair("forward", argmax_disagreement=1e-4, wdl_max_abs=0.001), 3.0)["verdict"] \
        == "DEGENERATE_REPEAT"
    other = dict(rep, rows_sha256="q")
    with pytest.raises(se.Refused, match="different rows"):
        se.judge(other, rep, 3.0)
    with pytest.raises(se.Refused, match="different row selections"):
        se.judge(dict(rep, selection_sha256="t"), rep, 3.0)
    for name, obj in (("r.json", rep), ("c.json", _pair("forward", argmax_disagreement=1.0, wdl_max_abs=0.0))):
        (tmp_path / name).write_text(json.dumps(obj))
    assert se.main(["judge", "--repeat", str(tmp_path / "r.json"), "--candidate", str(tmp_path / "c.json")]) == 1


def test_judge_refuses_what_it_cannot_compare_and_a_failure_outranks_a_degenerate_zero(tmp_path: Path) -> None:
    rep = dict(_pair("forward", argmax_disagreement=0.001, wdl_max_abs=0.0), inputs={"a": "old1", "b": "old2"})
    cand = dict(_pair("forward", argmax_disagreement=0.01, wdl_max_abs=0.002), inputs={"a": "old1", "b": "new"})
    # One figure fails (0.01 > 3 x 0.001) while another is degenerate (repeat 0): the verdict is FAIL.
    assert se.judge(rep, cand, 3.0)["verdict"] == "FAIL"
    with pytest.raises(se.Refused, match="same readout"):
        se.judge(rep, dict(rep), 3.0)
    with pytest.raises(se.Refused, match="no disagreement figures"):
        se.judge(dict(rep, disagreement={}), dict(cand, disagreement={}), 3.0)
    with pytest.raises(se.Refused, match="figure sets differ"):
        se.judge(rep, dict(cand, disagreement={**cand["disagreement"], "extra": 9.0}), 3.0)
    with pytest.raises(se.Refused, match="unknown or empty"):
        se.judge(rep, cand, 3.0, ["argmax_disagreement", "nope"])
    with pytest.raises(se.Refused, match="unknown or empty"):
        se.judge(rep, cand, 3.0, [])
    # --figures judges only the named subset: the degenerate wdl figure is left out, the argmax one fails.
    only = se.judge(rep, cand, 3.0, ["wdl_max_abs"])
    assert only["figures_judged"] == ["wdl_max_abs"]
    assert only["verdict"] == "DEGENERATE_REPEAT"
    passing = dict(cand, disagreement={"argmax_disagreement": 0.002, "wdl_max_abs": 0.002})
    assert se.judge(rep, passing, 3.0, ["argmax_disagreement"])["verdict"] == "PASS"

    r, c = tmp_path / "r.json", tmp_path / "c.json"
    r.write_text(json.dumps(rep))
    c.write_text(json.dumps(passing))
    assert se.main(["judge", "--repeat", str(r), "--candidate", str(r)]) == 2  # the same file twice
    bare = tmp_path / "bare.json"  # no recorded inputs: only the path check can see the slip
    bare.write_text(json.dumps({k: v for k, v in rep.items() if k != "inputs"}))
    assert se.main(["judge", "--repeat", str(bare), "--candidate", str(bare)]) == 2
    assert se.main(["judge", "--repeat", str(r), "--candidate", str(c)]) == 3  # wdl: degenerate
    assert se.main(["judge", "--repeat", str(r), "--candidate", str(c), "--figures", "argmax_disagreement"]) == 0
    assert se.main(["judge", "--repeat", str(r), "--candidate", str(c), "--figures", "bogus"]) == 2


def test_rl_audit_forward_batch_takes_effect_and_is_never_reused_across_sizes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(tmp_path)
    ckpt = tmp_path / "net.pt"
    ckpt.write_bytes(b"weights")
    seen: list[int] = []

    def fake_forward(_ck: Path, x: np.ndarray, *, batch: int = 64, **_kw: Any) -> tuple[Any, Any]:
        seen.append(batch)
        return np.zeros((len(x), N_MOVES), np.float32), np.zeros((len(x), 3), np.float32)

    monkeypatch.setattr(ras, "forward_logits", fake_forward)
    out = tmp_path / "pri.npz"
    argv = ["forward", "--rows", str(rows), "--model", f"base={ckpt}", "--out", str(out)]
    assert ras.main([*argv, "--batch", "48"]) == 0
    assert ras.main([*argv, "--batch", "48"]) == 0  # same readout: reused
    assert ras.main(argv) == 0  # default 64: another readout, recomputed
    assert seen == [48, 64]
    with np.load(out) as z:
        assert int(z["batch_base"]) == 64


def test_fresh_roots_need_every_presence_flag() -> None:
    cols = {"root_start_visits": np.array([0, 0, 3, 0]), "root_child_visits": np.zeros((4, 2)),
            "root_log_prior": np.zeros((4, 2)), "root_net_wdl": np.zeros((4, 3))}
    flags: dict[str, np.ndarray | None] = {k: np.array([1, 1, 1, 1], np.uint8) for k in cols}
    flags["root_child_visits"] = np.array([1, 0, 1, 1], np.uint8)  # row 1: zero-filled, never searched
    assert se.fresh_root_rows(cols, flags).tolist() == [0, 3]
    flags["root_net_wdl"] = None
    with pytest.raises(SystemExit, match="no has_\\* flag"):
        se.fresh_root_rows(cols, flags)


def test_support_comes_from_the_visit_sentinel_not_the_zero_filled_prior() -> None:
    def root(visits: list[int], log_prior: list[float]) -> dict[str, np.ndarray]:
        return {"root_child_visits": np.array(visits), "root_log_prior": np.array(log_prior),
                "root_net_wdl": np.zeros(3), "root_start_visits": np.array(0)}

    key = ("o", 0, 1)
    # a searched moves 0-1; b searched moves 0-2. Move 2 is zero-filled (0.0, finite) in a.
    a = {key: root([5, 3, -1], [-0.5, -1.0, 0.0])}
    b = {key: root([5, 3, 0], [-0.5, -1.0, -27.6])}
    d = se.search_pair(a, b)["disagreement"]
    assert d["prior_support_mismatch_rows"] == 1.0
    assert d["log_prior_max_abs"] == 0.0  # compared on the shared support only


def test_an_opening_played_by_two_games_is_excluded_from_the_join() -> None:
    keyed = [(("o1", 8, 11), 1), (("o1", 10, 12), 1),   # o1: one game
             (("o2", 8, 21), 2), (("o2", 8, 21), 3),    # o2: two games share the first root
             (("o3", 8, 31), 4), (("o3", 9, 32), 5)]    # o3: two games, distinct keys
    keep, repeated = se.single_occurrence(keyed)
    assert keep == [True, True, False, False, False, False]
    assert repeated == 2

