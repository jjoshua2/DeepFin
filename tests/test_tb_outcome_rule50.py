"""The default selfplay tablebase outcome rule (``syzygy_outcome_mode: rule50_v1``).

One 50-move rule for in-play adjudication, label rescoring and the in-search
probe: a cursed win / blessed loss is a draw, a win/loss is decisive only at a
reset halfmove clock. ``theoretical_wdl`` stays the exact legacy behaviour.
Fake tablebases pin the mapping; the smoke tables and (locally) the production
pair pin it on real files.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import chess
import chess.syzygy
import numpy as np
import pytest

from chess_anti_engine import tablebase as tbmod
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.tune.trial_config import TrialConfig
from chess_anti_engine.utils.syzygy import default_syzygy_path, missing_tablebase_dirs
from chess_anti_engine.utils.syzygy_config import syzygy_outcome_mode

# The checked-in 3-man fixture (runs in CI) and the production pair (local only).
SMOKE = Path(__file__).resolve().parent / "fixtures" / "syzygy_3man"
PRODUCTION = default_syzygy_path()
# The cursed-win test needs the KBBvKN WDL and DTZ tables.
HAVE_PRODUCTION = not missing_tablebase_dirs(PRODUCTION) and all(
    any((Path(d) / f"KBBvKN.{ext}").is_file() for d in PRODUCTION.split(os.pathsep))
    for ext in ("rtbw", "rtbz")
)

KQK = "7k/8/8/8/8/8/8/KQ6 {stm} - - {clock} 1"
# KBBvKN, white to move: a cursed win (WDL +1, DTZ 105) in the production pair.
CURSED_5 = "2K5/8/8/8/8/4n3/1k6/1B4B1 w - - 0 1"


class FakeTB:
    """Duck-typed python-chess handle answering one WDL / DTZ for every board."""

    def __init__(self, wdl: int, dtz: int | None) -> None:
        self.wdl_value, self.dtz_value = wdl, dtz
        self.wdl = {"KQvK": object()}
        self.dtz = {"KQvK": object()} if dtz is not None else {}

    def probe_wdl(self, _board: chess.Board) -> int:
        return self.wdl_value

    def probe_dtz(self, _board: chess.Board) -> int:
        if self.dtz_value is None:
            raise chess.syzygy.MissingTableError("no dtz")
        return self.dtz_value


def _board(clock: int = 0, stm: str = "w") -> chess.Board:
    return chess.Board(KQK.format(stm=stm, clock=clock))


@pytest.mark.parametrize(
    ("wdl", "clock", "status"),
    [(2, 0, 1), (-2, 0, -1), (2, 1, None), (-2, 99, None),
     (1, 0, 2), (-1, 0, 2), (1, 60, 2), (0, 0, 2), (0, 80, 2)],
)
def test_rule50_status_from_wdl(wdl: int, clock: int, status: int | None) -> None:
    assert tbmod.rule50_status_from_wdl(wdl, clock) == status


def test_rule50_status_rejects_a_non_wdl() -> None:
    with pytest.raises(ValueError, match="invalid Syzygy WDL"):
        tbmod.rule50_status_from_wdl(3, 0)


@pytest.mark.parametrize(
    ("wdl", "dtz", "clock", "status"),
    [(2, 9, 90, 1), (2, 10, 90, None), (2, 11, 90, 2),   # 99 / 100 edge / 101
     (-2, -9, 90, -1), (-2, -11, 90, 2),
     (2, None, 5, None),          # no DTZ table: the clock-0 rule
     (2, -5, 5, None),            # DTZ contradicts WDL: no answer
     (2, 50, 0, 1)],              # clock 0 never needs the DTZ
)
def test_rule50_leaf_status_dtz_bound(
    wdl: int, dtz: int | None, clock: int, status: int | None,
) -> None:
    calls: list[int] = []

    def thunk() -> int | None:
        calls.append(1)
        return dtz

    assert tbmod.rule50_leaf_status(wdl, clock, thunk) == status
    assert tbmod.rule50_leaf_status(wdl, clock) == tbmod.rule50_status_from_wdl(wdl, clock)
    assert calls == ([] if clock == 0 else [1])


@pytest.mark.parametrize(
    ("wdl", "dtz", "clock", "stm", "rule50", "theoretical"),
    [
        (1, 101, 0, "w", "1/2-1/2", "1-0"),     # cursed win: draw vs decisive
        (-1, -101, 0, "w", "1/2-1/2", "0-1"),   # blessed loss
        (1, 101, 0, "b", "1/2-1/2", "0-1"),
        (2, 5, 0, "w", "1-0", "1-0"),
        (2, 5, 0, "b", "0-1", "0-1"),
        (2, 5, 7, "w", None, "1-0"),            # positive clock: unresolved
        (0, 0, 40, "w", "1/2-1/2", "1/2-1/2"),
        (2, None, 0, "w", None, "1-0"),         # strict refuses without DTZ
        (2, -5, 0, "w", None, "1-0"),           # WDL/DTZ sign mismatch
    ],
)
def test_outcome_result_modes(
    monkeypatch: pytest.MonkeyPatch, wdl: int, dtz: int | None, clock: int, stm: str,
    rule50: str | None, theoretical: str | None,
) -> None:
    probe = FakeTB(wdl, dtz)
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: probe)
    board = _board(clock, stm)
    assert tbmod.outcome_result(board, "fake") == rule50   # the default is rule50_v1
    assert tbmod.outcome_result(board, "fake", "rule50_v1") == rule50
    assert tbmod.outcome_result(board, "fake", "theoretical_wdl") == theoretical
    assert tbmod.rule50_result(board, cast(Any, probe)) == rule50


def test_outcome_result_refuses_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unsupported syzygy_outcome_mode"):
        tbmod.outcome_result(_board(), "fake", "rule50")


def test_rescore_uses_the_last_resolved_position(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rule50 rescoring skips positive-clock wins: the last position the rule
    decides labels the game, and a cursed win labels it a draw."""
    answers = {0: (2, 9), 1: (2, 8), 2: (1, 101), 3: (2, 7)}

    class History:
        wdl: ClassVar[dict[str, object]] = {"KQvK": object()}
        dtz: ClassVar[dict[str, object]] = {"KQvK": object()}

        def probe_wdl(self, board: chess.Board) -> int:
            return answers[board.fullmove_number][0]

        def probe_dtz(self, board: chess.Board) -> int:
            return answers[board.fullmove_number][1]

    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: History())
    boards = [chess.Board(f"7k/8/8/8/8/8/8/KQ6 w - - {c} {n}")
              for n, c in ((0, 0), (1, 3), (2, 0), (3, 4))]
    boards[0].fullmove_number = 0  # FEN parsing clamps 0 to 1
    assert tbmod.rescore_game_samples(boards, "fake", "rule50_v1") == "1/2-1/2"
    assert tbmod.rescore_game_samples(boards, "fake", "theoretical_wdl") == "1-0"
    assert tbmod.rescore_game_samples(boards[3:], "fake", "rule50_v1") is None
    assert tbmod.earliest_rule50_decision(boards, cast(Any, History())) == (0, "1-0")
    assert tbmod.earliest_rule50_decision(boards[3:], cast(Any, History())) is None


def _cb(fen: str) -> CBoard:
    return CBoard.from_board(chess.Board(fen))


@pytest.mark.parametrize(
    ("wdl", "clock", "row"),
    [(2, 0, "win"), (2, 30, None), (1, 0, "draw"), (1, 30, "draw"),
     (-2, 0, "loss"), (-2, 30, None), (0, 30, "draw")],
)
def test_in_search_probe_applies_the_clock_rule(
    monkeypatch: pytest.MonkeyPatch, wdl: int, clock: int, row: str | None,
) -> None:
    probe = FakeTB(wdl, 9)
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: probe)
    expected = {"win": tbmod._WIN_LOGITS, "loss": tbmod._LOSS_LOGITS, "draw": tbmod._DRAW_LOGITS}
    for rule50_clock, want in ((True, row), (False, None)):
        sp = tbmod.SyzygyProbe("fake", rule50_clock=rule50_clock)
        wdl_rows = np.full((1, 3), 7.0, dtype=np.float32)
        solved = np.zeros(1, dtype=np.int8)
        sp.apply([_cb(KQK.format(stm="w", clock=clock))], wdl_rows, solved_out=solved)
        if not rule50_clock:
            # Legacy clock-blind probe: cursed = draw, every +-2 decisive.
            want = "win" if wdl == 2 else "loss" if wdl == -2 else "draw"
        if want is None:
            assert (wdl_rows == 7.0).all()
            assert solved[0] == 0
        else:
            np.testing.assert_array_equal(wdl_rows[0], expected[want])
            assert solved[0] == {"win": 1, "loss": -1, "draw": 2}[want]


def test_default_mode_is_rule50_and_validated() -> None:
    assert GameConfig().syzygy_outcome_mode == "rule50_v1"
    assert TrialConfig.syzygy_outcome_mode == "rule50_v1"
    for mode in ("rule50_v1", "theoretical_wdl", "rule50_match_v1"):
        assert syzygy_outcome_mode(mode) == mode
    for bad in ("rule50", "", None, 1):
        with pytest.raises(ValueError, match="syzygy_outcome_mode must be one of"):
            syzygy_outcome_mode(bad)


def test_selfplay_probe_follows_the_outcome_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.selfplay import state as state_mod

    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: FakeTB(2, 9))
    rng = np.random.default_rng(0)
    for mode, clock_rule in (("rule50_v1", True), ("theoretical_wdl", False)):
        game = GameConfig(syzygy_path="fake", syzygy_in_search=True, syzygy_outcome_mode=mode)
        probe, _, _ = state_mod._init_tb_state(1, rng=rng, game=game)
        assert probe is not None
        assert probe._rule50_clock is clock_rule


@pytest.mark.parametrize(("mode", "label"), [("rule50_v1", "1/2-1/2"), ("theoretical_wdl", "0-1")])
def test_finalize_rescore_uses_the_game_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str, label: str,
) -> None:
    """The production label path (finalize) relabels a game that reached a
    cursed win (black to move) as a draw under rule50_v1, a black win under
    theoretical_wdl."""
    from chess_anti_engine.selfplay import finalize

    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: FakeTB(1, 101))
    start = _board()
    b = start.copy()
    b.push(chess.Move.from_uci("b1b2"))
    state = SimpleNamespace(
        game=SimpleNamespace(syzygy_path="fake", syzygy_outcome_mode=mode,
                             syzygy_rescore_policy=False),
        starting_boards=[start], has_c_ply=False,
    )
    result, overrides = finalize._rescore_with_syzygy(cast(Any, state), 0, b, [], "*")
    assert (result, overrides) == (label, {})


def _adjudication_state(fen: str, path: str, mode: str) -> Any:
    from chess_anti_engine.selfplay.state import SelfplayState

    board = chess.Board(fen)
    st = cast(Any, object.__new__(SelfplayState))
    st.batch_size = 1
    st.done_arr = np.zeros(1, dtype=np.int8)
    st.finalized_arr = np.zeros(1, dtype=np.int8)
    st.tb_result_arr = [None]
    st.tb_adj_roll_arr = np.ones(1, dtype=np.int8)
    st.pending_sf_moves = {}
    st.cboards = [_cb(fen)]
    st.opening_source_arr = ["book1"]
    st.starting_boards = [board.copy()]
    st.starting_ply_arr = np.full(1, board.ply(), dtype=np.int32)
    st.tb_probe = SimpleNamespace(max_pieces=6)
    st.game = SimpleNamespace(syzygy_path=path, syzygy_outcome_mode=mode)
    return st


@pytest.mark.parametrize(("mode", "result"), [("rule50_v1", "1/2-1/2"), ("theoretical_wdl", "1-0")])
def test_in_play_adjudication_follows_the_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str, result: str,
) -> None:
    """The in-play adjudication site passes the game's mode: a cursed win ends
    the game as a draw under rule50_v1 and as a win under the legacy rule."""
    from chess_anti_engine.selfplay import manager

    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: FakeTB(1, 101))
    st = _adjudication_state(KQK.format(stm="w", clock=0), "fake", mode)
    assert manager._tb_adjudicate_active_games(st) == 1
    assert st.tb_result_arr == [result]
    assert st.done_arr[0] == 1


@pytest.mark.skipif(not HAVE_PRODUCTION, reason="the production 6-man pair is absent")
@pytest.mark.parametrize(("mode", "result"), [("rule50_v1", "1/2-1/2"), ("theoretical_wdl", "1-0")])
def test_in_play_adjudication_of_a_real_cursed_win(mode: str, result: str) -> None:
    from chess_anti_engine.selfplay import manager

    st = _adjudication_state(CURSED_5, PRODUCTION, mode)
    assert manager._tb_adjudicate_active_games(st) == 1
    assert st.tb_result_arr == [result]


def test_completed_game_records_the_rule_and_buffers_flush_on_change() -> None:
    from chess_anti_engine.selfplay.finalize import _outcome_rule
    from chess_anti_engine.worker_buffer import _buffer_add_completed_game, _BufferedUpload

    on = SimpleNamespace(game=SimpleNamespace(syzygy_path="p", syzygy_outcome_mode="rule50_v1"))
    off = SimpleNamespace(game=SimpleNamespace(syzygy_path=None, syzygy_outcome_mode="rule50_v1"))
    assert _outcome_rule(cast(Any, on)) == "rule50_v1"
    assert _outcome_rule(cast(Any, off)) == "none"

    buf = _BufferedUpload()

    def add(mode: str) -> None:
        batch = SimpleNamespace(samples=[object()], positions=1, games=1, syzygy_outcome_mode=mode)
        _buffer_add_completed_game(
            buf=buf, game_batch=batch, now_s=0.0, model_sha="abc", model_step=1,
            opponent_wdl_regret_limit=None, sf_nodes=None, max_positions=0,
        )

    add("rule50_v1")
    assert buf.syzygy_outcome_mode == "rule50_v1"
    with pytest.raises(ValueError, match="metadata mismatch"):
        add("theoretical_wdl")


# ── Real tables ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("clock", "stm", "rule50", "theoretical"),
    [(0, "w", "1-0", "1-0"), (12, "w", None, "1-0"), (0, "b", "1-0", "1-0")],
)
def test_smoke_tables_kqk(clock: int, stm: str, rule50: str | None, theoretical: str) -> None:
    board = chess.Board(KQK.format(stm=stm, clock=clock).replace("7k/", "6k1/"))
    assert tbmod.outcome_result(board, str(SMOKE), "rule50_v1") == rule50
    assert tbmod.outcome_result(board, str(SMOKE), "theoretical_wdl") == theoretical


@pytest.mark.skipif(not HAVE_PRODUCTION, reason="the production 6-man pair is absent")
def test_production_pair_cursed_win_is_a_draw() -> None:
    board = chess.Board(CURSED_5)
    tb = tbmod.get_tablebase(PRODUCTION)
    assert tb is not None
    assert tb.probe_wdl(board) == 1
    assert tbmod.outcome_result(board, PRODUCTION) == "1/2-1/2"
    assert tbmod.outcome_result(board, PRODUCTION, "theoretical_wdl") == "1-0"
    wdl_rows = np.zeros((1, 3), dtype=np.float32)
    tbmod.SyzygyProbe(PRODUCTION).apply([_cb(CURSED_5)], wdl_rows)
    np.testing.assert_array_equal(wdl_rows[0], tbmod._DRAW_LOGITS)
