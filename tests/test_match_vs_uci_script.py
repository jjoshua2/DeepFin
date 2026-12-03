from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, ClassVar, cast

import chess
import chess.engine
import chess.syzygy
import pytest

from tests.script_loading import load_script_module


def _load_match_vs_uci_module():
    return load_script_module("match_vs_uci.py", "match_vs_uci_test_module")


def test_side_limit_prefers_nodes_over_time() -> None:
    module = _load_match_vs_uci_module()

    limit = module._side_limit(time_ms=200, nodes=640_000)

    assert limit.nodes == 640_000
    assert limit.time is None


def test_side_limit_uses_time_without_nodes() -> None:
    module = _load_match_vs_uci_module()

    limit = module._side_limit(time_ms=250, nodes=None)

    assert limit.nodes is None
    assert limit.time == 0.25


def test_clock_limit_sets_both_clocks_and_increments() -> None:
    module = _load_match_vs_uci_module()

    limit = module._clock_limit(
        white_clock_s=30.0,
        black_clock_s=29.5,
        white_inc_s=0.5,
        black_inc_s=0.25,
    )

    assert limit.white_clock == 30.0
    assert limit.black_clock == 29.5
    assert limit.white_inc == 0.5
    assert limit.black_inc == 0.25


def test_play_label_prefers_clock_over_fallback_time() -> None:
    module = _load_match_vs_uci_module()

    assert module._play_label(
        time_ms=200,
        nodes=None,
        clock_base_ms=30_000,
        clock_inc_ms=500,
    ) == "30+0.5s"


def test_score_for_a_maps_results_by_color() -> None:
    module = _load_match_vs_uci_module()

    assert module._score_for_a("1-0", a_is_white=True) == 1.0
    assert module._score_for_a("0-1", a_is_white=True) == 0.0
    assert module._score_for_a("0-1", a_is_white=False) == 1.0
    assert module._score_for_a("1-0", a_is_white=False) == 0.0
    assert module._score_for_a("1/2-1/2", a_is_white=False) == 0.5


def test_play_one_pairing_preserves_side_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_match_vs_uci_module()
    calls = {}
    white_engine: Any = object()
    black_engine: Any = object()

    def fake_play_one_game(eng_w: object, eng_b: object, **kwargs):
        calls["eng_w"] = eng_w
        calls["eng_b"] = eng_b
        calls["kwargs"] = kwargs
        return module.GameRecord("1/2-1/2", 0, chess.Board(), (), ())

    monkeypatch.setattr(module, "play_one_game", fake_play_one_game)
    white = module.EngineSide(
        label="A",
        engine=white_engine,
        time_ms=100,
        nodes=11,
        clock_base_ms=30_000,
        clock_inc_ms=500,
        enforce_nodes=True,
    )
    black = module.EngineSide(
        label="B",
        engine=black_engine,
        time_ms=250,
        nodes=None,
        clock_base_ms=15_000,
        clock_inc_ms=250,
        enforce_nodes=False,
    )

    record = module._play_one_pairing(
        white=white,
        black=black,
        max_plies=3,
        start_board=chess.Board(),
        move_callback=None,
        syzygy_adjudicator=None,
        syzygy_adjudicate_max_pieces=6,
    )

    assert record.result == "1/2-1/2"
    assert calls["eng_w"] is white_engine
    assert calls["eng_b"] is black_engine
    assert calls["kwargs"]["limit_w"].nodes == 11
    assert calls["kwargs"]["limit_b"].time == 0.25
    assert calls["kwargs"]["enforce_nodes_w"] is True
    assert calls["kwargs"]["enforce_nodes_b"] is False
    assert calls["kwargs"]["clock_base_w_ms"] == 30_000
    assert calls["kwargs"]["clock_base_b_ms"] == 15_000
    assert calls["kwargs"]["clock_inc_w_ms"] == 500
    assert calls["kwargs"]["clock_inc_b_ms"] == 250
    assert calls["kwargs"]["syzygy_adjudicate_max_pieces"] == 6
    assert calls["kwargs"]["preserve_opening_history"] is True


def test_parse_opening_line_accepts_six_field_fen() -> None:
    module = _load_match_vs_uci_module()

    board = module._parse_opening_line("rn1q1rk1/p1ppbppp/b3pn2/1B6/2PP4/2N2N2/PP3PPP/R1BQR1K1 w - - 3 9")

    assert board is not None
    assert board.turn is True
    assert board.fullmove_number == 9


def test_parse_opening_line_accepts_four_field_epd() -> None:
    module = _load_match_vs_uci_module()

    board = module._parse_opening_line("8/8/8/8/8/8/K7/6k1 w - - bm Ka2;")

    assert board is not None
    assert board.fullmove_number == 1


def test_score_ci_and_elo_helpers() -> None:
    module = _load_match_vs_uci_module()

    assert module._score_ci([1.0, 0.0, 1.0, 0.0]) is None
    ci = module._score_ci([1.0, 0.5, 0.0, 0.5])

    assert ci is not None
    assert ci[0] < 0.5 < ci[1]
    assert module._elo_from_score(0.5) == 0.0
    assert module._elo_from_score(0.0) is None


def test_tb_adjudicate_result_maps_wdl_from_side_to_move() -> None:
    module = _load_match_vs_uci_module()

    class FakeTablebase:
        def probe_wdl(self, board: chess.Board) -> int:
            del board
            return 2

        def probe_dtz(self, board: chess.Board) -> int:
            del board
            return 9

    white_to_move = chess.Board("6k1/8/8/8/8/8/8/KQ6 w - - 0 1")
    black_to_move = chess.Board("6k1/8/8/8/8/8/8/KQ6 b - - 0 1")

    assert module._tb_adjudicate_result(white_to_move, FakeTablebase(), max_pieces=4, draw_rule="threefold") == "1-0"
    assert module._tb_adjudicate_result(black_to_move, FakeTablebase(), max_pieces=4, draw_rule="threefold") == "0-1"


class _FixedTablebase:
    def __init__(self, wdl: int, dtz: int | None = None) -> None:
        self.wdl, self.dtz = wdl, dtz

    def probe_wdl(self, board: chess.Board) -> int:
        del board
        return self.wdl

    def probe_dtz(self, board: chess.Board) -> int:
        del board
        if self.dtz is None:
            raise chess.syzygy.MissingTableError("no dtz")
        return self.dtz


@pytest.mark.parametrize(("wdl", "dtz", "clock", "want"), [
    (1, 105, 0, "1/2-1/2"),     # cursed win: a 50-move draw, never "1-0"
    (-1, -105, 0, "1/2-1/2"),   # blessed loss
    (1, 105, 40, "1/2-1/2"),    # ... at any clock
    (0, 0, 70, "1/2-1/2"),
    (2, 9, 0, "1-0"),           # reset clock: decisive
    (-2, -9, 0, "0-1"),
    (2, 40, 59, None),          # positive clock: the strict rule plays on
    (-2, -3, 1, None),
    (2, -9, 0, None),           # WDL/DTZ sign mismatch: strict refuses -> play on
    (2, 150, 0, None),          # WDL/DTZ magnitude mismatch
    (2, None, 0, None),         # no DTZ table: strict refuses -> play on
])
def test_tb_adjudicate_result_is_the_strict_rule50_status(
    wdl: int, dtz: int | None, clock: int, want: str | None,
) -> None:
    module = _load_match_vs_uci_module()
    board = chess.Board(f"6k1/8/8/8/8/8/8/KQ6 w - - {clock} 80")
    assert module._tb_adjudicate_result(board, _FixedTablebase(wdl, dtz), max_pieces=4, draw_rule="threefold") == want
    # The same answer as the strict primitive arena_standard uses (not a copy).
    from chess_anti_engine.tablebase import MatchTablebaseError, rule50_match_result
    try:
        strict = rule50_match_result(board, cast(Any, _FixedTablebase(wdl, dtz)), max_pieces=4)
    except MatchTablebaseError:
        strict = None
    assert strict == want


def test_tb_adjudicate_result_maps_black_to_move() -> None:
    module = _load_match_vs_uci_module()
    board = chess.Board("6k1/8/8/8/8/8/8/KQ6 b - - 0 80")
    assert module._tb_adjudicate_result(board, _FixedTablebase(2, 9), max_pieces=4, draw_rule="threefold") == "0-1"
    assert module._tb_adjudicate_result(board, _FixedTablebase(-2, -9), max_pieces=4, draw_rule="threefold") == "1-0"


def test_tb_adjudicate_result_without_tables_loads_no_tablebase_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With adjudication off the helper runs every ply; it must not import the
    tablebase module (native extensions) -- a match without Syzygy runs in a
    checkout without built extensions."""
    module = _load_match_vs_uci_module()
    monkeypatch.setitem(sys.modules, "chess_anti_engine.tablebase", None)  # import raises
    board = chess.Board("6k1/8/8/8/8/8/8/KQ6 b - - 0 80")
    assert module._tb_adjudicate_result(board, None, max_pieces=6, draw_rule="threefold") is None
    assert module._tb_adjudicate_result(chess.Board(), _FixedTablebase(2, 9), max_pieces=6, draw_rule="threefold") is None


def test_validate_syzygy_adjudicator_requires_wdl_tables() -> None:
    module = _load_match_vs_uci_module()

    class DtzOnlyTablebase:
        wdl: ClassVar[dict[str, object]] = {}
        dtz: ClassVar[dict[str, object]] = {"KQvK": object()}

    with pytest.raises(SystemExit, match="0 WDL"):
        module._validate_syzygy_adjudicator("/tb", DtzOnlyTablebase(), max_pieces=6)


def test_validate_syzygy_adjudicator_requires_requested_wdl_coverage() -> None:
    module = _load_match_vs_uci_module()

    class FiveManOnlyTablebase:
        wdl: ClassVar[dict[str, object]] = {"KQvKRR": object()}
        dtz: ClassVar[dict[str, object]] = {}

    with pytest.raises(SystemExit, match="only has WDL up to 5 pieces"):
        module._validate_syzygy_adjudicator("/tb", FiveManOnlyTablebase(), max_pieces=6)


def test_validate_syzygy_adjudicator_reports_table_coverage() -> None:
    module = _load_match_vs_uci_module()

    class CoveredTablebase:
        wdl: ClassVar[dict[str, object]] = {"KQvKR": object(), "KQBNvKP": object()}
        dtz: ClassVar[dict[str, object]] = {"KQvKRR": object()}

    assert module._validate_syzygy_adjudicator(
        "/tb",
        CoveredTablebase(),
        max_pieces=6,
    ) == (2, 1, 6, 5)


def test_warmup_engine_uses_external_node_limit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_match_vs_uci_module()
    calls: list[int] = []

    def fake_play_node_limited(
        eng: object, board: chess.Board, *, nodes: int, timeout_s: float | None = None,
    ):
        del eng, timeout_s
        assert board == chess.Board()
        calls.append(nodes)
        return module.MoveResult(chess.Move.from_uci("e2e4"), {"nodes": nodes})

    monkeypatch.setattr(module, "_play_node_limited", fake_play_node_limited)
    module._warmup_engine(object(), nodes=7, label="fake")

    assert calls == [7]
    assert "nodes=7" in capsys.readouterr().out


def test_play_node_limited_preserves_latest_analysis_info() -> None:
    module = _load_match_vs_uci_module()
    move = chess.Move.from_uci("e2e4")

    class FakeAnalysis:
        def __init__(self) -> None:
            self.stop_calls = 0

        def would_block(self) -> bool:
            return False

        def get(self) -> dict[str, Any]:
            return {
                "nodes": 7,
                "time": 0.125,
                "score": chess.engine.PovScore(chess.engine.Cp(23), chess.WHITE),
                "pv": [move],
            }

        def stop(self) -> None:
            self.stop_calls += 1

        def wait(self) -> chess.engine.BestMove:
            return chess.engine.BestMove(None, None)

    class FakeEngine:
        def __init__(self) -> None:
            self.analysis_obj = FakeAnalysis()

        def analysis(
            self,
            board: chess.Board,
            limit: chess.engine.Limit,
            *,
            game: object = None,
            info: chess.engine.Info = chess.engine.INFO_NONE,
        ) -> FakeAnalysis:
            del game
            assert board == chess.Board()
            assert limit == chess.engine.Limit()
            assert info == chess.engine.INFO_ALL
            return self.analysis_obj

    result = module._play_node_limited(FakeEngine(), chess.Board(), nodes=7)

    # ``bestmove (none)`` is the engine's answer: no PV move is substituted for
    # it (it forfeits in play_one_game, as under native ``go``).
    assert result.move is None
    assert result.info["nodes"] == 7
    assert result.info["time"] == 0.125
    assert module._score_cp(result.info["score"]) == 23


def test_play_node_limited_handles_analysis_complete() -> None:
    module = _load_match_vs_uci_module()
    move = chess.Move.from_uci("e2e4")

    class FakeAnalysis:
        def __init__(self) -> None:
            self.stop_calls = 0

        def would_block(self) -> bool:
            return False

        def get(self) -> dict[str, object]:
            raise chess.engine.AnalysisComplete

        def stop(self) -> None:
            self.stop_calls += 1

        def wait(self) -> chess.engine.BestMove:
            return chess.engine.BestMove(move, None)

    class FakeEngine:
        def __init__(self) -> None:
            self.analysis_obj = FakeAnalysis()

        def analysis(
            self,
            board: chess.Board,
            limit: chess.engine.Limit,
            *,
            game: object = None,
            info: chess.engine.Info = chess.engine.INFO_NONE,
        ) -> FakeAnalysis:
            del board, limit, info, game
            return self.analysis_obj

    engine = FakeEngine()
    result = module._play_node_limited(engine, chess.Board(), nodes=10)

    assert result.move == move
    assert result.info == {}
    assert engine.analysis_obj.stop_calls == 1


def test_play_one_game_logs_null_move_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_match_vs_uci_module()
    callbacks = []

    def fake_play_move(*args: object, **kwargs: object):
        del args, kwargs
        return module.MoveResult(None, {"nodes": 3, "time": 0.01})

    monkeypatch.setattr(module, "_play_move", fake_play_move)

    record = module.play_one_game(
        object(),
        object(),
        limit_w=chess.engine.Limit(nodes=1),
        limit_b=chess.engine.Limit(nodes=1),
        enforce_nodes_w=False,
        enforce_nodes_b=False,
        max_plies=1,
        move_callback=callbacks.append,
    )

    assert record.result == "0-1"
    assert record.termination == "illegal_or_null"
    assert record.plies == 0
    assert record.moves == ()
    assert len(record.move_records) == 1
    assert record.move_records[0].move == "0000"
    assert record.move_records[0].nodes == 3
    assert callbacks == [record.move_records[0]]


def test_play_one_game_logs_time_loss_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_match_vs_uci_module()
    move = chess.Move.from_uci("e2e4")

    def fake_play_move(*args: object, **kwargs: object):
        del args, kwargs
        return module.MoveResult(move, {"nodes": 5, "time": 0.2})

    times = iter([10.0, 10.5])
    monkeypatch.setattr(module, "_play_move", fake_play_move)
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))

    record = module.play_one_game(
        object(),
        object(),
        limit_w=chess.engine.Limit(time=1),
        limit_b=chess.engine.Limit(time=1),
        enforce_nodes_w=False,
        enforce_nodes_b=False,
        clock_base_w_ms=100,
        clock_base_b_ms=100,
        max_plies=1,
    )

    assert record.result == "0-1"
    assert record.termination == "time"
    assert record.plies == 0
    assert record.moves == ()
    assert len(record.move_records) == 1
    assert record.move_records[0].move == "e2e4"
    assert record.move_records[0].nodes == 5
    assert record.move_records[0].white_clock_before_s == 0.1
    assert record.move_records[0].white_clock_after_s == pytest.approx(-0.4)


@pytest.mark.parametrize("flip_colors", [False, True], ids=["white-flags", "black-flags"])
@pytest.mark.parametrize(
    ("fen", "draw"),
    [
        ("7k/8/8/8/8/8/8/KQ6 w - - 0 1", True),  # Bare king cannot mate.
        ("6nk/8/8/8/8/8/8/KQ6 w - - 0 1", True),  # Knight vs king/queen.
        ("6bk/8/8/8/8/8/8/KQ6 w - - 0 1", True),  # Bishop vs king/queen.
        ("5nnk/8/8/8/8/8/8/KQ6 w - - 0 1", False),  # Two knights can mate.
        ("6nk/8/8/8/8/8/8/KR6 w - - 0 1", False),  # Enemy rook can enable selfmate.
        ("6bk/8/8/8/8/8/8/KQN5 w - - 0 1", False),  # Enemy knight can enable selfmate.
        ("6rk/8/8/8/8/8/8/KQ6 w - - 0 1", False),
    ],
    ids=["bare-king", "knight-vs-queen", "bishop-vs-queen", "two-knights", "knight-vs-rook", "bishop-vs-knight", "rook"],
)
def test_clock_forfeit_respects_opponents_mating_material(
    monkeypatch: pytest.MonkeyPatch, fen: str, draw: bool, flip_colors: bool,
) -> None:
    module = _load_match_vs_uci_module()
    board = chess.Board(fen)
    if flip_colors:
        board = board.mirror()
    assert board.is_valid()
    assert not board.is_game_over(claim_draw=True)
    move = next(iter(board.legal_moves))
    callbacks = []
    times = iter([10.0, 10.5])
    monkeypatch.setattr(module, "_play_move", lambda *_args, **_kwargs: module.MoveResult(move, {"nodes": 5, "time": 0.5}))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))

    record = module.play_one_game(
        object(), object(),
        limit_w=chess.engine.Limit(time=1), limit_b=chess.engine.Limit(time=1),
        enforce_nodes_w=False, enforce_nodes_b=False,
        clock_base_w_ms=100, clock_base_b_ms=100, max_plies=1,
        start_board=board, move_callback=callbacks.append,
    )

    loss = "0-1" if board.turn else "1-0"
    assert record.result == ("1/2-1/2" if draw else loss)
    assert record.termination == "time"
    assert record.plies == 0
    assert record.moves == ()
    assert record.start_board.fen() == board.fen()
    assert len(record.move_records) == 1
    assert callbacks == [record.move_records[0]]
    attempt = record.move_records[0]
    assert attempt.move == move.uci()
    assert attempt.nodes == 5
    assert attempt.elapsed_s == pytest.approx(0.5)
    assert attempt.white_clock_before_s == attempt.black_clock_before_s == 0.1
    loser_clock = attempt.white_clock_after_s if board.turn else attempt.black_clock_after_s
    opponent_clock = attempt.black_clock_after_s if board.turn else attempt.white_clock_after_s
    assert loser_clock == pytest.approx(-0.4)
    assert opponent_clock == 0.1


@pytest.mark.parametrize("flip_colors", [False, True])
def test_clock_forfeit_uses_material_before_the_unplayed_capture(
    monkeypatch: pytest.MonkeyPatch, flip_colors: bool,
) -> None:
    module = _load_match_vs_uci_module()
    board = chess.Board("1r5k/8/8/8/8/8/8/KQ6 w - - 0 1")
    move = chess.Move.from_uci("b1b8")
    if flip_colors:
        board = board.mirror()
        move = chess.Move.from_uci("b8b1")
    assert move in board.legal_moves
    assert board.is_capture(move)
    after = board.copy(stack=True)
    after.push(move)
    assert after.has_insufficient_material(not board.turn)
    times = iter([10.0, 10.5])
    monkeypatch.setattr(module, "_play_move", lambda *_args, **_kwargs: module.MoveResult(move, {}))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    record = module.play_one_game(
        object(), object(),
        limit_w=chess.engine.Limit(time=1), limit_b=chess.engine.Limit(time=1),
        enforce_nodes_w=False, enforce_nodes_b=False,
        clock_base_w_ms=100, clock_base_b_ms=100, max_plies=1, start_board=board,
    )
    assert record.result == ("0-1" if board.turn else "1-0")
    assert record.termination == "time"
    assert record.moves == ()
    assert record.plies == 0


@pytest.mark.parametrize("nodes", [None, 1], ids=["fixed-time", "fixed-nodes"])
def test_nonclock_move_is_played_even_with_insufficient_opponent_material(
    monkeypatch: pytest.MonkeyPatch, nodes: int | None,
) -> None:
    module = _load_match_vs_uci_module()
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    move = chess.Move.from_uci("b1b2")
    times = iter([10.0, 10.5])
    monkeypatch.setattr(module, "_play_move", lambda *_args, **_kwargs: module.MoveResult(move, {}))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    limit = chess.engine.Limit(nodes=nodes) if nodes else chess.engine.Limit(time=0.1)
    record = module.play_one_game(
        object(), object(), limit_w=limit, limit_b=limit,
        enforce_nodes_w=nodes is not None, enforce_nodes_b=nodes is not None,
        max_plies=1, start_board=board,
    )
    assert record.result == "1/2-1/2"
    assert record.termination == "max_plies"
    assert record.plies == 1
    assert record.moves == (move,)
    assert record.move_records[0].white_clock_after_s is None
    assert record.move_records[0].black_clock_after_s is None


def test_main_quits_engine_a_if_engine_b_open_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_match_vs_uci_module()
    opened = []

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}

        def __init__(self) -> None:
            self.quit_called = False

        def quit(self) -> None:
            self.quit_called = True

        def close(self) -> None:
            return None

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del cwd, timeout_s
        if spec == "engine-b":
            raise RuntimeError("engine B failed")
        engine = FakeEngine()
        opened.append(engine)
        return engine

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(sys, "argv", ["match_vs_uci.py", "--engine-a", "engine-a", "--engine-b", "engine-b"])

    with pytest.raises(RuntimeError, match="engine B failed"):
        module.main()

    assert len(opened) == 1
    assert opened[0].quit_called is True


@pytest.mark.parametrize("spec_kind", ["multi_token", "single_binary"])
def test_open_engine_forwards_timeout_to_popen_uci(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spec_kind: str,
) -> None:
    """The leg that proves the value reaches python-chess, not just our own signature.

    ⚑ Parametrized because ``_open_engine`` has TWO popen_uci call sites, and the
    single-binary branch is the one every real engine-B invocation takes (Cheese and
    rofChade are bare paths). A version of this test that only exercised the multi-token
    branch left a mutation of the single-binary branch completely undetected.
    """
    module = _load_match_vs_uci_module()
    seen: dict[str, object] = {}

    def fake_popen_uci(command: object, cwd: object = None, timeout: float | None = None):
        del command, cwd
        seen["timeout"] = timeout
        return object()

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", staticmethod(fake_popen_uci))

    if spec_kind == "single_binary":
        binary = tmp_path / "engine_binary"
        binary.write_text("#!/bin/sh\n")
        spec = str(binary)
    else:
        spec = "some-engine --flag"

    module._open_engine(spec, timeout_s=1800.0)

    assert seen["timeout"] == 1800.0


def test_relaxed_timeout_is_restored_after_the_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """⚑ The relaxation must NOT outlive the warmup it was granted for.

    ``SimpleEngine.timeout`` is set once at popen and re-read by every later command, so
    a timeout left raised would give the whole match -- each per-game ``analysis()``, each
    ``configure()``, and the ``quit()`` calls in teardown -- a multi-minute deadline
    instead of the finite backstop that catches a wedged engine. Failure scenario: an
    engine wedges mid-match and the driver hangs for ``--warmup-timeout-s`` instead of
    300s, then hangs that long AGAIN inside quit(), holding the GPU.
    """
    module = _load_match_vs_uci_module()
    during: dict[str, float] = {}

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}

        def __init__(self) -> None:
            self.timeout = 0.0

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del spec, cwd
        eng = FakeEngine()
        eng.timeout = timeout_s
        return eng

    def fake_warmup(eng: object, *, nodes: int | None, label: str, timeout_s: float = -1.0):
        del nodes, timeout_s
        during[label] = eng.timeout  # pyright: ignore[reportAttributeAccessIssue]

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(module, "_warmup_engine", fake_warmup)

    eng = module._open_warm_engine(
        "engine-a", {}, nodes=3000, label="A", warmup_timeout_s=2400.0,
    )

    assert during["A"] == 2400.0, "the warmup must actually run under the relaxed deadline"
    assert eng.timeout == 300.0, "and the backstop must be back in force once it returns"


def test_relaxed_timeout_is_restored_even_when_the_warmup_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A half-open engine still gets quit()ed, so the restore must be in a finally."""
    module = _load_match_vs_uci_module()

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}

        def __init__(self) -> None:
            self.timeout = 0.0

    captured: list[FakeEngine] = []

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del spec, cwd
        eng = FakeEngine()
        eng.timeout = timeout_s
        captured.append(eng)
        return eng

    def fake_warmup(eng: object, *, nodes: int | None, label: str, timeout_s: float = -1.0):
        del eng, nodes, label, timeout_s
        raise RuntimeError("warmup blew up")

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(module, "_warmup_engine", fake_warmup)

    with pytest.raises(RuntimeError, match="warmup blew up"):
        module._open_warm_engine("engine-a", {}, nodes=3000, label="A", warmup_timeout_s=2400.0)

    assert captured[0].timeout == 300.0


def test_warmup_timeout_raises_the_deadline_that_actually_binds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """⚑ REGRESSION: --warmup-timeout-s used to reach ONLY the post-``analysis()`` node
    loop, while a cold torch.compile stalls INSIDE ``analysis()``, which python-chess
    bounds with the popen_uci timeout. So the flag could not extend a compile window and
    a 60-game Cheese block died at exactly 300s under ``--warmup-timeout-s 1800``.

    Asserted on BOTH engines: B's warmup never received the flag at all.
    """
    module = _load_match_vs_uci_module()
    timeouts: dict[str, float] = {}
    warmups: dict[str, float] = {}
    binding: dict[str, float] = {}

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}

        def quit(self) -> None:
            return None

        def close(self) -> None:
            return None

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del cwd
        timeouts[spec] = timeout_s
        return FakeEngine()

    def fake_warmup(eng: object, *, nodes: int | None, label: str, timeout_s: float = -1.0):
        del nodes
        warmups[label] = timeout_s
        binding[label] = eng.timeout  # pyright: ignore[reportAttributeAccessIssue]
        if label == "B":  # both engines opened and both warmups reached by now
            raise RuntimeError("stop after warmup")

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(module, "_warmup_engine", fake_warmup)
    monkeypatch.setattr(sys, "argv", [
        "match_vs_uci.py",
        "--engine-a", "engine-a", "--engine-b", "engine-b",
        "--warmup-nodes", "3000", "--warmup-timeout-s", "1800",
    ])

    with pytest.raises(RuntimeError, match="stop after warmup"):
        module.main()

    # The deadline that aborts the compile (SimpleEngine.timeout, re-read by
    # every command, so by the warmup's analysis()) is raised for the warmup,
    # not left at the 300s default.
    assert binding == {"A": 1800.0, "B": 1800.0}
    # The handshake + isready ping run under the START bound, not the warmup's.
    assert timeouts == {"engine-a": 600.0, "engine-b": 600.0}
    # And the flag reaches BOTH warmups; B's call site used to omit it entirely.
    assert warmups["A"] == 1800.0
    assert warmups["B"] == 1800.0


def test_engine_command_timeout_stays_at_the_backstop_without_a_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control: without warmup nodes the open runs under the start bound only.

    Catches the open taking the 1800 s warmup bound (or the 300 s backstop) instead
    of ``--engine-start-timeout-s``. The warmup relaxation itself cannot outlive
    the warmup: it is restored in a ``finally`` (tested above), so a no-op warmup
    that relaxes it is harmless.

    The final assertion pins the backstop's VALUE as a literal 300.0, not the
    constant compared with itself.
    """
    module = _load_match_vs_uci_module()
    timeouts: dict[str, float] = {}

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}

        def quit(self) -> None:
            return None

        def close(self) -> None:
            return None

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del cwd
        timeouts[spec] = timeout_s
        if spec == "engine-b":
            raise RuntimeError("stop before playing")
        return FakeEngine()

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(sys, "argv", [
        "match_vs_uci.py",
        "--engine-a", "engine-a", "--engine-b", "engine-b",
        "--warmup-timeout-s", "1800",
        # The START bound (handshake + isready) is separate: without warmup
        # nodes the open runs under exactly it -- never the 1800 s warmup bound,
        # and not floored at the backstop either (Codex on #1637).
        "--engine-start-timeout-s", "120",
    ])

    with pytest.raises(RuntimeError, match="stop before playing"):
        module.main()

    assert timeouts["engine-a"] == 120.0
    assert timeouts["engine-b"] == 120.0
    assert module._ENGINE_COMMAND_TIMEOUT_S == 300.0


@pytest.mark.parametrize(("draw_rule", "plies"), [("threefold", 8), ("claimable", 7)])
def test_play_one_game_ends_a_knight_shuffle_by_the_draw_rule(
    monkeypatch: pytest.MonkeyPatch, draw_rule: str, plies: int,
) -> None:
    # #1604: the claimable rule ends the shuffle when the third occurrence
    # becomes reachable (ply 7); the genuine-threefold rule at the third
    # occurrence itself (ply 8).
    module = _load_match_vs_uci_module()
    cycle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 3

    def fake_play_move(_engine: object, board: chess.Board, *args: object, **kwargs: object):
        del args, kwargs
        return module.MoveResult(chess.Move.from_uci(cycle[len(board.move_stack)]), {"nodes": 1, "time": 0.0})

    monkeypatch.setattr(module, "_play_move", fake_play_move)
    record = module.play_one_game(
        object(), object(), limit_w=chess.engine.Limit(nodes=1), limit_b=chess.engine.Limit(nodes=1),
        enforce_nodes_w=False, enforce_nodes_b=False, max_plies=50, draw_rule=draw_rule,
    )
    assert (record.result, record.plies, record.termination) == ("1/2-1/2", plies, "rules")


def test_match_draw_rule_is_in_the_resume_identity_only_when_new() -> None:
    import argparse
    import inspect
    module = _load_match_vs_uci_module()

    def settings(rule: str) -> dict[str, object]:
        a = argparse.Namespace(engine_a="a", engine_b="b", label_a="A", label_b="B", games=2,
                               clock_grace_ms=0, max_plies=300, openings=None, openings_limit=None,
                               openings_offset=0, syzygy_adjudicate_path=None, syzygy_adjudicate_max_pieces=7,
                               draw_rule=rule)
        return module.match_game_log_settings(
            a, time_ms_a=1, time_ms_b=1, nodes_a=None, nodes_b=None, clock_base_a=None, clock_base_b=None,
            clock_inc_a=0, clock_inc_b=0, enforce_nodes_a=False, enforce_nodes_b=False, warmup_nodes_a=None,
            warmup_nodes_b=None, opts_a={}, opts_b={}, openings=[chess.Board()])

    assert "draw_rule" not in settings("claimable")      # a pre-#1604 log keeps its identity
    assert settings("threefold")["draw_rule"] == "threefold"
    # The CLI defines --draw-rule, and main() hands the pairing every game-rule
    # option the CLI defines (#1637's pass-through), so the parsed rule is the
    # one played; test_game_rule_options_pass_through_only_when_the_cli_defines_them
    # pins the forwarding itself.
    source = inspect.getsource(module.main)
    assert 'p.add_argument("--draw-rule"' in source
    assert "**_game_rule_kwargs(args)" in source
    assert module._game_rule_kwargs(argparse.Namespace(draw_rule="claimable")) == {"draw_rule": "claimable"}


@pytest.mark.parametrize(("draw_rule", "tag"), [("threefold", "threefold"), ("claimable", None)])
def test_the_pgn_carries_the_draw_rule_its_game_was_played_under(draw_rule: str, tag: str | None) -> None:
    # Codex on #1622: an untagged PGN reads as claimable in ordo_pooled_fit, so
    # a threefold match must be tagged (as arena_standard's PGNs are) and a
    # claimable one left as every banked PGN is.
    import io

    import chess.pgn

    from chess_anti_engine.utils.claimable_outcome import pgn_draw_rule

    module = _load_match_vs_uci_module()
    record = module.GameRecord("1/2-1/2", 0, chess.Board(), (), ())
    text = io.StringIO()
    module._write_pgn_game(text, record=record, event="e", white_name="A", black_name="B", round_name="1",
                           draw_rule=draw_rule)
    game = chess.pgn.read_game(io.StringIO(text.getvalue()))
    assert game is not None
    assert game.headers.get("DrawRule") == tag
    assert pgn_draw_rule(game.headers) == draw_rule
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        module._write_pgn_game(io.StringIO(), record=record, event="e", white_name="A", black_name="B",
                               round_name="1", draw_rule="twofold")


_KING_SHUFFLE = ("a1a2", "g8h8", "a2a1", "h8g8")


def test_tb_adjudication_follows_the_draw_rule() -> None:
    # A covered position where a third occurrence is only claimable: under
    # claimable the adjudicator calls it a draw; under threefold the game's
    # natural outcome is "play on" and the positive-clock decisive TB root stays
    # unresolved (#1604).
    module = _load_match_vs_uci_module()
    board = chess.Board("6k1/8/8/8/8/8/8/KQ6 w - - 1 80")
    for u in _KING_SHUFFLE + _KING_SHUFFLE[:3]:
        board.push_uci(u)
    assert board.can_claim_threefold_repetition()
    assert not board.is_repetition(3)
    assert module._tb_adjudicate_result(board, _FixedTablebase(2, 9), max_pieces=4, draw_rule="claimable") == "1/2-1/2"
    assert module._tb_adjudicate_result(board, _FixedTablebase(2, 9), max_pieces=4, draw_rule="threefold") is None


@pytest.mark.parametrize(("draw_rule", "plies"), [("threefold", 8), ("claimable", 7)])
def test_play_one_game_adjudicates_under_its_draw_rule(
    monkeypatch: pytest.MonkeyPatch, draw_rule: str, plies: int,
) -> None:
    module = _load_match_vs_uci_module()

    def fake_play_move(_engine: object, board: chess.Board, *args: object, **kwargs: object):
        del args, kwargs
        return module.MoveResult(chess.Move.from_uci(_KING_SHUFFLE[len(board.move_stack) % 4]), {"nodes": 1})

    monkeypatch.setattr(module, "_play_move", fake_play_move)
    record = module.play_one_game(
        object(), object(), limit_w=chess.engine.Limit(nodes=1), limit_b=chess.engine.Limit(nodes=1),
        enforce_nodes_w=False, enforce_nodes_b=False, max_plies=50,
        start_board=chess.Board("6k1/8/8/8/8/8/8/KQ6 w - - 1 80"),
        syzygy_adjudicator=_FixedTablebase(2, 9), syzygy_adjudicate_max_pieces=4, draw_rule=draw_rule,
    )
    assert (record.result, record.plies, record.termination) == ("1/2-1/2", plies, "rules")


def test_the_engine_start_bound_reaches_the_handshake_and_is_then_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--engine-start-timeout-s`` bounds the uci handshake and the isready ping;
    every later command is back on the 300 s backstop."""
    module = _load_match_vs_uci_module()
    seen: dict[str, float] = {}
    pinged: list[float] = []
    warmed: list[float] = []

    class FakeEngine:
        id: ClassVar[dict[str, str]] = {"name": "fake"}
        options: ClassVar[dict[str, object]] = {}
        timeout = 0.0

        def ping(self) -> None:
            pinged.append(self.timeout)

        def quit(self) -> None:
            return None

        def close(self) -> None:
            return None

    def fake_open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        del cwd
        seen[spec] = timeout_s
        eng = FakeEngine()
        eng.timeout = timeout_s
        return eng

    def fake_warmup(eng: object, *, nodes: int | None, label: str, timeout_s: float = -1.0):
        del nodes, label, timeout_s
        warmed.append(eng.timeout)  # pyright: ignore[reportAttributeAccessIssue]

    monkeypatch.setattr(module, "_open_engine", fake_open_engine)
    monkeypatch.setattr(module, "_warmup_engine", fake_warmup)
    eng = module._open_warm_engine(
        "engine-a", {}, nodes=3000, label="A", warmup_timeout_s=1800.0, start_timeout_s=60.0,
    )
    assert seen["engine-a"] == 60.0   # a start bound BELOW the backstop is honoured
    # The ping ran under what is LEFT of the 60 s start budget, not the warmup's.
    assert len(pinged) == 1
    assert 59.0 < pinged[0] <= 60.0
    assert warmed == [1800.0]         # the warmup under its own
    assert eng.timeout == 300.0       # and the backstop is restored after both
