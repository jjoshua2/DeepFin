"""``VLStopAtPending`` through the UCI engine: what a match seat can prove.

Every option of the near-sequential PUCT seat is set with ``setoption`` and read
back from the line the engine prints before ``bestmove``, which is filled from
the batches the search ran. The search itself is tested in
``test_puct_stop_at_pending.py``.
"""
from __future__ import annotations

import re
import threading
from collections.abc import Iterator

import pytest

from chess_anti_engine.mcts.puct_vl import PucvChunker
from chess_anti_engine.uci.engine import Engine, EngineOptions, emit_handshake
from chess_anti_engine.uci.protocol import parse_command
from tests.test_uci_search_options import FEN, _DetAsyncEval, _make_engine

SEAT = {
    "UseVL": "true",
    "VLGather": "32",
    "VLStopAtPending": "true",
    "PUCVPendingMode": "virtual-mean",
    "VLossWeight": "1",
}
# Each option's field in the printed line: what the seat shows, and what the
# line shows when that one option is left at this engine's default.
SHOWN = {
    "VLGather": ("gather", "32", "512"),
    "VLStopAtPending": ("stop_at_pending", "true", "false"),
    "PUCVPendingMode": ("pending", "virtual-mean", "legacy"),
    "VLossWeight": ("vloss", "1", "3"),
}


class _CountingEval(_DetAsyncEval):
    def __init__(self) -> None:
        super().__init__(175, max_batch=1024)
        self.batches: list[int] = []
        self.fail_after: int | None = None
        self.ran_five = threading.Event()

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0):
        if self.fail_after is not None and len(self.batches) >= self.fail_after:
            raise RuntimeError("device lost")
        self.batches.append(bsz)
        if len(self.batches) >= 5:
            self.ran_five.set()
        return super().evaluate_inplace_async(bsz, slot=slot)


@pytest.fixture
def rig() -> Iterator[tuple[Engine, _CountingEval]]:
    evaluator = _CountingEval()
    engine = _make_engine(evaluator=evaluator)
    try:
        yield engine, evaluator
    finally:
        engine.dispatch(parse_command("debug off"))
        engine.close()


def _send(engine: Engine, *lines: str) -> None:
    for line in lines:
        engine.dispatch(parse_command(line))


def _configure(engine: Engine, options: dict[str, str]) -> None:
    _send(engine, *(f"setoption name {k} value {v}" for k, v in options.items()), "isready")


def _finish(engine: Engine) -> None:
    """Let the search reach its own limit; `_wait_for_search` alone would stop it
    after the chunk in flight."""
    thread = engine._search_thread
    if thread is not None:
        thread.join(120)
        assert not thread.is_alive()
    engine._wait_for_search()


def _go(engine: Engine, capsys, *, nodes: int = 256, fen: str = FEN) -> list[str]:
    capsys.readouterr()
    _send(engine, "ucinewgame", f"position fen {fen}", f"go nodes {nodes}")
    _finish(engine)
    assert engine.bestmove_fallback_used == 0
    return capsys.readouterr().out.splitlines()


def _counts(lines: list[str]) -> dict[str, str] | None:
    """The fields of the counts line; it must be the last line before bestmove."""
    at = [i for i, line in enumerate(lines) if line.startswith("info string pucv search ")]
    if not at:
        return None
    assert len(at) == 1
    assert lines[at[0] + 1].startswith("bestmove ")
    return dict(re.findall(r"(\w+)=(\S+)", lines[at[0]]))


@pytest.mark.parametrize("nodes", [1, 100, 256, 400])
def test_the_seat_reports_one_evaluation_per_node(rig, capsys, nodes: int) -> None:
    engine, evaluator = rig
    _configure(engine, SEAT)
    out = capsys.readouterr().out
    for name, value in SEAT.items():
        if name not in ("UseVL", "VLGather"):
            assert f"info string {name} set to {value}\n" in out
    assert "NO EFFECT" not in out
    evaluator.batches.clear()
    lines = _go(engine, capsys, nodes=nodes)
    counts = _counts(lines)
    assert counts is not None
    assert counts["nodes"] == str(nodes)
    assert counts["repeat"] == counts["cached"] == "0"
    assert int(counts["evals"]) + int(counts["terminal"]) == nodes
    assert int(counts["forwards"]) == len(evaluator.batches)
    assert max(evaluator.batches) <= 32
    assert float(counts["mean_batch"]) == pytest.approx(nodes / int(counts["batches"]), abs=0.005)
    assert {field: counts[field] for field, _, _ in SHOWN.values()} == {
        field: seat for field, seat, _ in SHOWN.values()}
    reported = [line.split() for line in lines if line.startswith("info ") and " nodes " in line]
    assert reported[-1][reported[-1].index("nodes") + 1] == str(nodes)
    if nodes >= 100:
        assert int(counts["collisions"]) > 0


@pytest.mark.parametrize("left_out", sorted(SHOWN))
def test_each_option_is_what_changes_its_own_field(rig, capsys, left_out: str) -> None:
    """Leave one option at its default: its field, and only its field, differs."""
    engine, _ = rig
    _configure(engine, {k: v for k, v in SEAT.items() if k != left_out})
    _send(engine, "debug on")   # without VLStopAtPending the line needs it
    counts = _counts(_go(engine, capsys))
    assert counts is not None
    for name, (field, seat, default) in SHOWN.items():
        assert counts[field] == (default if name == left_out else seat), name


def test_the_default_search_prints_nothing_new_and_debug_shows_its_repeats(rig, capsys) -> None:
    engine, evaluator = rig
    _configure(engine, {"UseVL": "true", "VLGather": "32"})
    evaluator.batches.clear()
    quiet = _go(engine, capsys)
    assert _counts(quiet) is None
    assert evaluator.batches == [32] * 8
    _send(engine, "debug on")
    counts = _counts(_go(engine, capsys))
    assert evaluator.batches == [32] * 16   # counting changes no batch
    assert counts is not None
    assert (counts["nodes"], counts["batches"], counts["collisions"]) == ("256", "8", "0")
    assert int(counts["repeat"]) > 0


def test_on_another_path_it_says_it_has_no_effect_until_usevl_is_on(rig, capsys) -> None:
    engine, _ = rig
    _send(engine, "setoption name VLStopAtPending value true",
          "setoption name PUCVPendingMode value virtual-mean")
    out = capsys.readouterr().out
    for said in ("VLStopAtPending set to true", "PUCVPendingMode set to virtual-mean"):
        assert re.search(rf"info string {said} . NO EFFECT on the live search \(path=gumbel\)", out), out
    assert _counts(_go(engine, capsys)) is None
    _configure(engine, {"UseVL": "true"})
    counts = _counts(_go(engine, capsys))
    assert counts is not None
    assert (counts["stop_at_pending"], counts["pending"]) == ("true", "virtual-mean")
    _send(engine, "setoption name VLStopAtPending value false")
    assert engine._worker._pucv is not None
    assert engine._worker._pucv.stop_at_pending is False


def test_a_move_answered_without_a_search_repeats_no_old_counts(rig, capsys) -> None:
    engine, _ = rig
    _configure(engine, SEAT)
    assert _counts(_go(engine, capsys)) is not None
    lines = _go(engine, capsys, fen="6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    assert lines[-1].startswith("bestmove e1e8")
    assert _counts(lines) is None


def test_a_search_that_failed_prints_its_fault_and_no_counts(rig, capsys) -> None:
    engine, evaluator = rig
    _configure(engine, SEAT)
    evaluator.batches.clear()
    evaluator.fail_after = 3
    capsys.readouterr()
    _send(engine, "ucinewgame", f"position fen {FEN}", "go nodes 256")
    _finish(engine)
    lines = capsys.readouterr().out.splitlines()
    assert engine.bestmove_fallback_used == 1
    assert lines[-1].startswith("bestmove ")
    assert any(line.startswith("info string ") for line in lines)
    assert _counts(lines) is None


def test_a_stop_leaves_no_visit_pending_and_counts_what_ran(rig, capsys) -> None:
    engine, evaluator = rig
    _configure(engine, {**SEAT, "ChunkSims": "64"})
    evaluator.batches.clear()
    evaluator.ran_five.clear()
    capsys.readouterr()
    _send(engine, "ucinewgame", f"position fen {FEN}", "go infinite")
    assert evaluator.ran_five.wait(60)
    _send(engine, "stop")
    engine._wait_for_search()
    counts = _counts(capsys.readouterr().out.splitlines())
    assert counts is not None
    assert engine.bestmove_fallback_used == 0
    nodes = int(counts["nodes"])
    assert nodes > 0
    assert nodes == int(counts["evals"]) + int(counts["terminal"])
    tree = engine._worker._tree
    assert tree is not None
    assert not any(tree.get_virtual_loss(i) for i in range(tree.node_count()))


def test_a_resend_and_a_bad_value_rebuild_nothing(rig, capsys) -> None:
    engine, _ = rig
    _configure(engine, SEAT)
    chunker = engine._worker._pucv
    capsys.readouterr()
    _send(engine, "setoption name VLStopAtPending value true",
          "setoption name VLStopAtPending value perhaps")
    out = capsys.readouterr().out
    assert "info string VLStopAtPending already true; nothing rebuilt" in out
    assert "info string VLStopAtPending: expected true/false, got 'perhaps'; keeping true" in out
    assert engine._worker._pucv is chunker


def test_a_failed_rebuild_keeps_the_running_search_and_its_setting(rig, monkeypatch) -> None:
    engine, _ = rig
    _configure(engine, {"UseVL": "true"})
    worker = engine._worker
    chunker = worker._pucv

    def fail() -> PucvChunker:
        raise RuntimeError("no memory")

    monkeypatch.setattr(worker, "_build_pucv", fail)
    with pytest.raises(RuntimeError, match="no memory"):
        worker.set_pucv_stop_at_pending(True)
    assert worker._pucv is chunker
    assert worker._pucv_stop_at_pending is False


def test_a_switch_drops_the_tree_and_is_warmed_at_the_next_isready(rig, capsys) -> None:
    engine, evaluator = rig
    _configure(engine, {"UseVL": "true", "VLGather": "32"})
    for value in ("true", "false"):
        _go(engine, capsys)
        assert engine._worker._tree is not None
        assert engine._warmup_dirty is False
        _send(engine, f"setoption name VLStopAtPending value {value}")
        assert engine._worker._tree is None   # its visits were made under the other rule
        assert engine._warmup_dirty is True
        evaluator.batches.clear()
        _send(engine, "isready")
        assert evaluator.batches
        assert engine._warmup_dirty is False
        _send(engine, f"setoption name VLStopAtPending value {value}")
        assert engine._warmup_dirty is False   # nothing was rebuilt


def test_a_switch_that_fails_after_the_rebuild_is_rolled_back(rig, monkeypatch, capsys) -> None:
    """The worker's own revert covers a failed build; here a later step fails."""
    engine, _ = rig
    _configure(engine, {"UseVL": "true", "VLGather": "32"})

    def fail(*_args: object) -> str:
        raise RuntimeError("injected after the rebuild")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_path_note", fail)
        _send(engine, "setoption name VLStopAtPending value true")
    assert "previous configuration kept: path=pucv" in capsys.readouterr().out
    assert engine._options.vl_stop_at_pending is False
    assert engine._worker._pucv_stop_at_pending is False
    assert engine._worker._pucv is not None
    assert engine._worker._pucv.stop_at_pending is False   # the live one, not just the field


def test_a_move_left_unsearched_after_a_ponder_prints_no_counts(rig, monkeypatch, capsys) -> None:
    """A stop right after ponderhit: the ponder ran batches, the move ran none,
    and the fallback counter does not move. The answer's own line must stay last."""
    engine, evaluator = rig
    _configure(engine, {**SEAT, "ChunkSims": "64"})
    run_phase = engine._run_one_phase
    take_counts = engine._worker.take_pucv_counts_line
    taken: list[str | None] = []

    def stopped_before_the_move(limits, *, is_ponder: bool, **kwargs):
        if not is_ponder:
            engine._stop_event.set()
        return run_phase(limits, is_ponder=is_ponder, **kwargs)

    def recorded() -> str | None:
        taken.append(take_counts())
        return taken[-1]

    monkeypatch.setattr(engine, "_run_one_phase", stopped_before_the_move)
    monkeypatch.setattr(engine._worker, "take_pucv_counts_line", recorded)
    evaluator.batches.clear()
    evaluator.ran_five.clear()
    capsys.readouterr()
    _send(engine, "ucinewgame", f"position fen {FEN}", "go ponder movetime 60000")
    assert evaluator.ran_five.wait(60)
    _send(engine, "ponderhit")
    _finish(engine)
    lines = capsys.readouterr().out.splitlines()
    assert engine.bestmove_fallback_used == 0
    assert len(taken) == 1
    assert taken[0] is not None
    assert taken[0].startswith("info string pucv search ")   # there were counts to withhold
    assert _counts(lines) is None
    strings = [line for line in lines if line.startswith("info string ")]
    assert strings[-1].startswith("info string search incomplete reason=ponder_transition_cancelled")
    assert lines[-1].startswith("bestmove ")


def test_the_handshake_offers_it_off(capsys) -> None:
    emit_handshake(EngineOptions())
    assert "option name VLStopAtPending type check default false\n" in capsys.readouterr().out
