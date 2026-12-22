"""The BT4 node-odds contrast readout and the match driver's pure helpers (CPU, synthetic chunks)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import numpy as np
import pytest

from scripts import bt4_node_odds_match as match
from scripts import bt4_node_odds_readout as ro


def _write_chunk(d: Path, leg: str, k: int, pair_scores: dict[int, tuple[float | None, float | None]],
                 *, summary: bool = True) -> None:
    """One chunk: per pair, our points in the two colour halves (None = unresolved)."""
    with open(d / f"games_{leg}_c{k:02d}.jsonl", "w", encoding="utf-8") as fh:
        for pid, halves in pair_scores.items():
            for half, s in enumerate(halves):
                fh.write(json.dumps({"pair_id": pid, "half": half, "our_score": s,
                                     "result": "*" if s is None else "x"}) + "\n")
    if summary:
        (d / f"summary_{leg}_c{k:02d}.json").write_text("{}", encoding="utf-8")


def _leg(rng: np.random.Generator, pairs: range, p_win: float, opening_bias: dict[int, float] | None = None):
    out = {}
    for pid in pairs:
        p = min(0.95, max(0.05, p_win + (opening_bias or {}).get(pid, 0.0)))
        out[pid] = tuple(float(rng.random() < p) for _ in range(2))
    return out


def test_elo_is_the_logistic_map() -> None:
    assert ro.elo(0.5) == 0.0
    assert ro.elo(0.75) == pytest.approx(400 * math.log10(3))
    assert ro.elo(0.25) == pytest.approx(-ro.elo(0.75))
    assert ro.elo(0.0) == -math.inf
    assert ro.elo(1.0) == math.inf


@pytest.mark.parametrize(("arm_p", "expected"), [
    (0.62, "gain holds vs an independent reference"),
    (0.38, "inverts: the self-play gain is ruler-specific"),
])
def test_a_clear_contrast_is_decided_by_the_registered_rule(tmp_path: Path, arm_p: float, expected: str) -> None:
    rng = np.random.default_rng(1)
    for k in range(2):
        pairs = range(k * 500, (k + 1) * 500)
        _write_chunk(tmp_path, "SL", k, _leg(rng, pairs, 0.5))
        _write_chunk(tmp_path, "G1", k, _leg(rng, pairs, arm_p))
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=2)
    assert out["complete"]
    assert out["verdict"] == expected
    assert out["pairs"] == 1000


def test_an_equal_contrast_is_not_resolved_and_states_its_half_width(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    _write_chunk(tmp_path, "SL", 0, _leg(rng, range(300), 0.5))
    _write_chunk(tmp_path, "G1", 0, _leg(rng, range(300), 0.5))
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=1)
    lo, hi = out["contrast_ci95"]
    assert lo < 0 < hi
    assert out["verdict"] == f"NOT RESOLVED (half-width {(hi - lo) / 2:.1f} Elo)"


def test_only_chunks_complete_in_both_legs_are_read_and_the_verdict_waits(tmp_path: Path) -> None:
    """SL has chunks 0 and 1; G1 has 0 and a PARTIAL 1 (no summary): only chunk 0 is read."""
    rng = np.random.default_rng(3)
    _write_chunk(tmp_path, "SL", 0, _leg(rng, range(100), 0.5))
    _write_chunk(tmp_path, "SL", 1, _leg(rng, range(100, 200), 0.5))
    _write_chunk(tmp_path, "G1", 0, _leg(rng, range(100), 0.9))
    _write_chunk(tmp_path, "G1", 1, _leg(rng, range(100, 200), 0.0), summary=False)
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=2)
    assert out["chunks_read"] == [0]
    assert out["pairs"] == 100
    assert not out["complete"]
    assert out["verdict"] == "INCOMPLETE"
    assert out["legs"]["G1"]["games"] == 200   # the partial chunk's games never enter


def test_unresolved_games_are_not_scored_and_are_counted(tmp_path: Path) -> None:
    _write_chunk(tmp_path, "SL", 0, {0: (1.0, None), 1: (0.0, 0.5)})
    _write_chunk(tmp_path, "G1", 0, {0: (1.0, 1.0), 1: (None, None)})
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=1)
    sl, g1 = out["legs"]["SL"], out["legs"]["G1"]
    assert (sl["finished"], sl["unresolved"], sl["score"]) == (3, 1, pytest.approx(0.5))
    assert (g1["finished"], g1["unresolved"], g1["score"]) == (2, 2, 1.0)
    assert sl["unresolved_flag"]
    assert g1["unresolved_flag"]


def test_the_bootstrap_resamples_pairs_jointly_so_a_shared_opening_effect_cancels(tmp_path: Path) -> None:
    """Both legs carry the same strong per-opening bias and play identical games: the contrast is exactly 0
    with a zero-width interval. Resampling the legs independently would give a wide interval."""
    rng = np.random.default_rng(4)
    bias = {pid: float(rng.choice([-0.4, 0.4])) for pid in range(400)}
    games = _leg(rng, range(400), 0.5, bias)
    _write_chunk(tmp_path, "SL", 0, games)
    _write_chunk(tmp_path, "G1", 0, games)
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=1)
    assert out["contrast"] == 0.0
    assert out["contrast_ci95"] == [0.0, 0.0]
    lo, hi = out["control_elo_ci95"]
    assert hi - lo > 40          # each leg alone is uncertain; only the paired contrast is not


def test_driver_scores_from_our_side_and_keeps_unresolved_unscored() -> None:
    assert match.our_score("1-0", True) == 1.0
    assert match.our_score("1-0", False) == 0.0
    assert match.our_score("1/2-1/2", False) == 0.5
    assert match.our_score("*", True) is None


def test_driver_rng_is_shared_by_legs_at_the_same_chunk_and_differs_across_chunks() -> None:
    a, b, c = match.chunk_rng(2026113051, 200), match.chunk_rng(2026113051, 200), match.chunk_rng(2026113051, 400)
    x, y, z = a.random(8), b.random(8), c.random(8)
    assert np.array_equal(x, y)
    assert not np.array_equal(x, z)


def test_driver_openings_are_file_rows_keyed_by_row_index(tmp_path: Path) -> None:
    p = tmp_path / "eval.jsonl"
    rows = [{"id": f"o{i}", "line": f"{chess.STARTING_FEN} | e2e4 {m}"} for i, m in enumerate(["e7e5", "c7c5", "e7e6"])]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = match.load_openings(p, 1, 2)
    assert [(pid, oid) for pid, oid, _ in got] == [(1, "o1"), (2, "o2")]
    assert [b.move_stack[-1].uci() for _, _, b in got] == ["c7c5", "e7e6"]
    assert got[0][2].root().fen() == chess.STARTING_FEN   # history kept: lc0 gets root + moves
    with pytest.raises(SystemExit, match="not all there"):
        match.load_openings(p, 2, 2)


def test_a_leg_with_no_finished_game_is_unread_and_the_file_is_strict_json(tmp_path: Path) -> None:
    _write_chunk(tmp_path, "SL", 0, {0: (None, None)})
    _write_chunk(tmp_path, "G1", 0, {0: (None, None)})
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=1)
    assert out["verdict"].startswith("UNREAD")
    text = json.dumps(ro.json_safe(out), allow_nan=False)
    assert json.loads(text)["contrast"] is None


def test_a_run_stopped_before_any_balanced_chunk_still_reads_incomplete(tmp_path: Path) -> None:
    _write_chunk(tmp_path, "SL", 0, {0: (1.0, 0.0)})                       # G1's first chunk never finished
    _write_chunk(tmp_path, "G1", 0, {0: (1.0, 0.0)}, summary=False)
    out = ro.readout(tmp_path, "SL", "G1", planned_chunks=20)
    assert (out["verdict"], out["pairs"], out["chunks_read"]) == ("INCOMPLETE", 0, [])
    assert json.loads(json.dumps(ro.json_safe(out), allow_nan=False))["contrast"] is None


@pytest.mark.parametrize(("device", "backend", "gated"), [
    ("cuda", "cuda-auto", "cuda"), ("cpu", "cuda-auto", "cuda"), ("cpu", "eigen", "cpu"), ("cuda", "eigen", "cuda"),
])
def test_driver_gpu_gate_covers_lc0_on_a_gpu_backend_even_when_our_side_is_cpu(
    monkeypatch: pytest.MonkeyPatch, device: str, backend: str, gated: str,
) -> None:
    from chess_anti_engine.utils import gpu_gate

    seen: list[str] = []

    def fake_gate(_tool: str, *, allow_reason: str | None = None, device: str = "cuda", shared_need_mib: int | None = None) -> None:
        assert shared_need_mib is None  # not told to share the card
        del allow_reason
        seen.append(device)
        raise SystemExit(0)

    monkeypatch.setattr(gpu_gate, "require_gpu_idle", fake_gate)
    with pytest.raises(SystemExit):
        match.main(["--checkpoint", "x", "--checkpoint-sha256", "0", "--openings", "x", "--openings-sha256", "0",
                    "--pair-offset", "0", "--pairs", "1", "--seed", "1", "--device", device, "--lc0-cmd", "lc0",
                    "--lc0-backend", backend, "--lc0-weights", "w", "--syzygy", "s", "--out-dir", "o", "--label", "L"])
    assert seen == [gated]


def test_a_dead_lc0_wakes_a_waiting_search_at_once() -> None:
    """lc0 exits mid-search without a bestmove: the search raises immediately instead of blocking 600 s."""
    import sys
    import time

    eng = match.Lc0.__new__(match.Lc0)
    script = ("import sys\n"
              "for line in sys.stdin:\n"
              "    if line.startswith('isready'): print('readyok', flush=True)\n"
              "    if line.startswith('go'): sys.exit(3)\n")
    eng.proc = match.subprocess.Popen([sys.executable, "-c", script], stdin=match.subprocess.PIPE,
                                      stdout=match.subprocess.PIPE, text=True, bufsize=1)
    eng.lines = []
    eng._q = match.queue.Queue()
    match.threading.Thread(target=eng._read, daemon=True).start()
    caught: list[BaseException] = []

    def run() -> None:
        try:
            eng.search("position startpos", 1)
        except BaseException as exc:  # the test inspects whatever the search raised
            caught.append(exc)

    t0 = time.time()
    worker = match.threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(30)
    assert not worker.is_alive(), "the search is still blocked 30 s after lc0 exited"
    assert time.time() - t0 < 30
    assert len(caught) == 1
    assert isinstance(caught[0], RuntimeError)
    assert "lc0 exited" in str(caught[0])
    eng.proc.wait(5)
