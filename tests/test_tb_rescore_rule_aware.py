"""Opt-in rule-aware tablebase rescoring (#1596).

The default rescore (`rescore_game_samples`) takes the LAST position the game's
`syzygy_outcome_mode` decides; under the legacy `theoretical_wdl` a game that
ENDED by threefold or the fifty-move rule in a won tablebase ending is
relabelled a win. `rescore_game_rule_aware` keeps a result the board ended by
rule, and otherwise lets the EARLIEST position the shared 50-move rule
(`rule50_match_status_given`) decides set it, on a table set that is a
parameter. Smoke tables only (the committed 3-man fixture).

The finalize / config tests import the torch-backed modules inside each test,
so the tablebase and offline-script tests also run without torch.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import chess
import chess.syzygy
import pytest

from chess_anti_engine import tablebase as tablebase_module
from chess_anti_engine.tablebase import (
    OUTCOME_THEORETICAL,
    RESCORE_MODES,
    earliest_rule50_decision,
    get_tablebase,
    require_rule_aware_tables,
    rescore_game_rule_aware,
    rescore_game_samples,
    rule_aware_rescore_path,
)
from chess_anti_engine.utils import syzygy_config
from chess_anti_engine.utils.syzygy import (
    TABLEBASE_SUFFIXES,
    require_complete_table_set,
    tables_missing_a_half,
    tables_missing_dependencies,
)
from chess_anti_engine.utils.syzygy_config import (
    SYZYGY_RESCORE_MODES,
    effective_rescore_path,
    refuse_unread_rescore_path,
    validate_selfplay_syzygy,
)

# The committed 3-man fixture set (KQvK, KPvK etc.), so CI runs these; the table
# set is a parameter of the function, and 3-4-man / 6-man sets behave the same way.
TB = str(Path(__file__).parent / "fixtures" / "syzygy_3man")


def _play(fen: str, ucis: list[str]) -> tuple[chess.Board, list[chess.Move], list[chess.Board]]:
    start = chess.Board(fen)
    b = start.copy()
    moves, boards = [], []
    for u in ucis:
        mv = chess.Move.from_uci(u)
        b.push(mv)
        moves.append(mv)
        boards.append(b.copy())
    return start, moves, boards


# KQ v K, white to move, trivially won; the queen shuffles d1-e1.
_KQK = "7k/8/8/8/8/8/8/K2Q4 w - - 0 1"
_SHUFFLE = ["d1e1", "h8g8", "e1d1", "g8h8"] * 2
# KP v K at clock 0, black to move: a TB draw (Kxc5 next). Black then blunders
# with d6e7 and white pushes the pawn (clock 0 again): a TB win.
_KPK_DRAW = "8/1K6/3k4/2P5/8/8/8/8 b - - 0 1"
_KPK_BLUNDER = ["d6e7", "c5c6", "e7d6", "c6c7"]
# KP v K at clock 4, the kings shuffle h1-g1 / h8-g8 so that after 7 plies black
# COULD claim a threefold (g8h8), plays g8f7 instead, and white promotes.
_KPK_CLAIM = "7k/P7/8/8/8/8/8/7K w - - 4 40"
_CLAIM_THEN_PROMOTE = ["h1g1", "h8g8", "g1h1", "g8h8", "h1g1", "h8g8", "g1h1", "g8f7", "a7a8q"]


def test_threefold_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play(_KQK, _SHUFFLE)
    assert boards[-1].is_repetition(3)
    assert rescore_game_samples(boards, TB, OUTCOME_THEORETICAL) == "1-0"  # legacy last_wdl: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason, got.rescored) == ("1/2-1/2", "rule_ended", False)


def test_fifty_move_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play("7k/8/8/8/8/8/1Q6/K7 w - - 99 80", ["b2c2"])
    assert boards[-1].is_fifty_moves()
    assert rescore_game_samples(boards, TB, OUTCOME_THEORETICAL) == "1-0"  # legacy last_wdl: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason) == ("1/2-1/2", "rule_ended")


def test_mate_keeps_its_result() -> None:
    start, moves, _ = _play("7k/8/6K1/8/8/8/8/Q7 w - - 0 1", ["a1a8"])
    got = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (got.result, got.reason, got.rescored) == ("1-0", "rule_ended", False)


def test_earliest_decided_position_sets_the_result_not_the_last() -> None:
    # A max-ply style ending (no on-board rule end). The start is a TB draw at
    # clock 0; after black's blunder each pawn push is a clock-0 TB win. The
    # last-decided rescore says 1-0; this mode takes the earliest, the start.
    start, moves, boards = _play(_KPK_DRAW, _KPK_BLUNDER)
    assert rescore_game_samples([start, *boards], TB) == "1-0"
    got = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (got.reason, got.result, got.rescored) == ("tb_position", "1/2-1/2", True)
    assert (got.ply, got.fen, got.halfmove_clock) == (start.ply(), start.fen(), 0)
    assert (got.wdl, got.dtz) == (0, 0)


def test_the_decision_names_the_deciding_position() -> None:
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.reason, got.result, got.rescored) == ("tb_position", "1-0", True)
    assert (got.ply, got.fen, got.wdl, got.halfmove_clock) == (start.ply(), start.fen(), 2, 0)
    assert got.dtz is not None
    assert got.dtz > 0


def test_a_positive_clock_win_is_unresolved_and_never_decides() -> None:
    # The shared rule: a win/loss decides only at a reset clock. No zeroing move
    # follows, so nothing decides and the recorded result stands.
    start, moves, _ = _play("7k/8/8/8/8/8/8/K2Q4 w - - 5 30", _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.reason, got.result) == ("no_deciding_position", "1/2-1/2")
    assert got.unresolved_positions == got.probed_positions == 4


def test_a_claimable_repetition_the_game_played_through_does_not_decide() -> None:
    # Under the native "threefold" game rule a merely CLAIMABLE repetition is
    # not a game end, so it must not decide; the promotion at clock 0 does.
    # Read as a "claimable" game, the claim position is the natural draw. The
    # merged earliest_rule50_decision always reads claims, so it says draw.
    start, moves, boards = _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE)
    assert boards[6].can_claim_threefold_repetition()
    assert not any(b.is_repetition(3) for b in boards)
    tb = get_tablebase(TB)
    assert tb is not None
    assert earliest_rule50_decision([start, *boards], tb) == (7, "1/2-1/2")
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="threefold")
    assert (got.result, got.reason, got.ply, got.halfmove_clock) == ("1-0", "tb_position", start.ply() + 9, 0)
    assert got.unresolved_positions == 9
    assert rescore_game_rule_aware(start, moves, "1/2-1/2", TB) == got  # default: the native rule
    claim =rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="claimable")
    assert (claim.result, claim.ply) == ("1/2-1/2", start.ply() + 7)


def test_a_claim_ending_is_rule_ended_only_under_the_claimable_rule() -> None:
    # The game stops at the claim position (strict collect, claimable rule).
    start, moves, _ = _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE[:7])
    assert rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="claimable").reason == "rule_ended"
    threefold = rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="threefold")
    assert (threefold.reason, threefold.result) == ("no_deciding_position", "1/2-1/2")
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="fivefold")


def test_a_table_set_that_cannot_open_keeps_the_recorded_result(tmp_path: Path) -> None:
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", str(tmp_path / "nope"))
    assert (got.result, got.reason) == ("1/2-1/2", "no_tablebase")


def test_an_uncovered_material_is_skipped(tmp_path: Path) -> None:
    # Only KQvK present: the KPvK positions are not covered, so they are
    # skipped, and nothing decides.
    (tmp_path / "KQvK.rtbw").write_bytes((Path(TB) / "KQvK.rtbw").read_bytes())
    (tmp_path / "KQvK.rtbz").write_bytes((Path(TB) / "KQvK.rtbz").read_bytes())
    start, moves, _ = _play(_KPK_DRAW, _KPK_BLUNDER)
    got = rescore_game_rule_aware(start, moves, "1-0", str(tmp_path))
    assert (got.reason, got.result, got.probed_positions) == ("no_deciding_position", "1-0", 0)


def test_seven_man_positions_are_consulted(monkeypatch: pytest.MonkeyPatch) -> None:
    # The rescore walk must reach a 7-man table set (its documented use): a
    # max_pieces below 7, or the primitive's default of 6, skips a 7-man
    # position as unresolved. A stand-in table set calls every position a draw.
    class _AllDraws:
        def probe_wdl(self, _board: chess.Board) -> int:
            return 0

        def probe_dtz(self, _board: chess.Board) -> int:
            return 0

    start = chess.Board("4k3/8/8/8/8/8/1PPP4/R3K2N w - - 0 1")  # 7 men, no castling rights
    assert chess.popcount(start.occupied) == 7
    assert not start.castling_rights
    tables = _AllDraws()
    monkeypatch.setattr(tablebase_module, "get_tablebase", lambda _path: tables)
    got = rescore_game_rule_aware(start, [], "1-0", "/stand-in")
    assert (got.reason, got.result, got.ply, got.unresolved_positions) == ("tb_position", "1/2-1/2", 0, 0)


def test_a_rule_aware_table_set_must_hold_wdl_and_dtz_for_every_table(tmp_path: Path) -> None:
    # #1616 round-2 review m1: the shared 50-move rule probes DTZ, so a table
    # with WDL alone is skipped on every position -- the game reads
    # no_deciding_position, as if the set had been consulted.
    def table_dir(name: str, files: list[str]) -> str:
        d = tmp_path / name
        d.mkdir()
        for f in files:
            (d / f).write_bytes((Path(TB) / f).read_bytes())
        return str(d)

    wdl_only = table_dir("wdl", [f.name for f in Path(TB).glob("*.rtbw")])
    mixed = table_dir("mixed", [f.name for f in Path(TB).glob("*.rtbw")] + ["KPvK.rtbz"])
    dtz_half = table_dir("dtz", [f.name for f in Path(TB).glob("*.rtbz")])
    empty = table_dir("empty", [])
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    assert rescore_game_rule_aware(start, moves, "1/2-1/2", TB).reason == "tb_position"
    silent = rescore_game_rule_aware(start, moves, "1/2-1/2", wdl_only)
    assert (silent.reason, silent.probed_positions) == ("no_deciding_position", 0)

    def game(**paths: str) -> SimpleNamespace:
        return SimpleNamespace(syzygy_rescore_mode="rule_aware", **{
            "syzygy_rescore_path": None, "syzygy_path": None, **paths})

    for path in (wdl_only, mixed, dtz_half):  # the last one: DTZ without WDL
        with pytest.raises(ValueError, match="WDL file but no DTZ file"):
            require_rule_aware_tables(game(syzygy_rescore_path=path))
    with pytest.raises(ValueError, match="tablebase-BLIND"):
        require_rule_aware_tables(game(syzygy_rescore_path=f"{mixed}:{empty}"))
    with pytest.raises(ValueError, match="4 table"):  # every table but KPvK, named
        require_rule_aware_tables(game(syzygy_rescore_path=mixed))
    # The rescore path is the set checked, even when the play tables are fine
    # (a worker missing the larger set); and syzygy_path when it is the set.
    for blind in (wdl_only, empty):
        assert rule_aware_rescore_path(game(syzygy_path=TB, syzygy_rescore_path=blind)) == blind
        with pytest.raises(ValueError, match="syzygy_rescore_path"):
            require_rule_aware_tables(game(syzygy_path=TB, syzygy_rescore_path=blind))
    with pytest.raises(ValueError, match="WDL file but no DTZ file"):
        require_rule_aware_tables(game(syzygy_path=wdl_only))
    # Halves in separate directories (production keeps the 6-man DTZ apart)
    # are one complete set; the check is off outside rule_aware.
    require_rule_aware_tables(game(syzygy_rescore_path=f"{wdl_only}:{dtz_half}"))
    require_rule_aware_tables(game(syzygy_path=TB))
    require_rule_aware_tables(SimpleNamespace(syzygy_rescore_mode="last_wdl", syzygy_rescore_path=None,
                                              syzygy_path=wdl_only))
    assert rule_aware_rescore_path(SimpleNamespace(syzygy_rescore_mode="last_wdl", syzygy_path=TB)) is None


def test_a_rule_aware_table_set_must_hold_every_table_its_tables_reach(tmp_path: Path) -> None:
    # #1616 round-3 review m1: a probe resolves captures and the rule's DTZ
    # probe follows promotions, so a set with both files for KPvK but none of
    # the tables a promotion reaches passes the round-2 check and decides
    # nothing. syzygy_rescore_path replaces syzygy_path, so 7-man directories
    # listed alone are the realistic way to get here.
    def table_dir(name: str, tables: list[str]) -> str:
        d = tmp_path / name
        d.mkdir()
        for table in tables:
            for suffix in TABLEBASE_SUFFIXES:
                (d / f"{table}{suffix}").write_bytes((Path(TB) / f"{table}{suffix}").read_bytes())
        return str(d)

    kpk_only = table_dir("kpk", ["KPvK"])
    start = chess.Board("8/4P3/8/8/8/2K5/8/k7 w - - 0 1")
    assert rescore_game_rule_aware(start, [], "1/2-1/2", TB).result == "1-0"
    silent = rescore_game_rule_aware(start, [], "1/2-1/2", kpk_only)
    assert (silent.reason, silent.probed_positions) == ("no_deciding_position", 0)

    assert tables_missing_a_half(kpk_only) == []  # both files: the round-2 check alone passes it
    assert tables_missing_dependencies(kpk_only) == ["KBvK", "KNvK", "KQvK", "KRvK"]

    def game(path: str, mode: str = "rule_aware") -> SimpleNamespace:
        return SimpleNamespace(syzygy_rescore_mode=mode, syzygy_rescore_path=path, syzygy_path=TB)

    # All four are 3-man like KPvK: a promotion keeps the count (round-4 n1).
    with pytest.raises(ValueError, match=r"lacks 4 other table\(s\).*\(KBvK, KNvK, KQvK, KRvK\)"):
        require_rule_aware_tables(game(kpk_only))  # the full play tables do not help
    # The full fixture is closed (its tables reach only KvK), and so is KPvK
    # listed with the tables it reaches from another directory. Files that
    # are not table names (python-chess does not load them) are ignored.
    rest = table_dir("rest", ["KBvK", "KNvK", "KQvK", "KRvK"])
    (Path(rest) / "notes.rtbw").write_text("")
    (Path(rest) / "notes.rtbz").write_text("")
    for closed in (TB, f"{kpk_only}:{rest}"):
        assert tables_missing_dependencies(closed) == []
        require_rule_aware_tables(game(closed))
    assert rescore_game_rule_aware(start, [], "1/2-1/2", f"{kpk_only}:{rest}").result == "1-0"
    require_rule_aware_tables(game(kpk_only, mode="last_wdl"))  # off outside rule_aware


def test_the_table_set_check_refuses_what_the_list_helpers_cannot_see(tmp_path: Path) -> None:
    # #1616 round-4 review m1: the two list helpers skip a directory they
    # cannot read, so a host with missing or mistyped table paths gets []
    # from both. require_complete_table_set is the pre-flight the docs give.
    missing = f"{tmp_path / 'nope' / 'syzygy_3-4-5'}:{tmp_path / 'nope' / 'syzygy_6'}"
    assert tables_missing_a_half(missing) == tables_missing_dependencies(missing) == []
    for bad in (missing, f"{TB}:{TB}_typo", "", None):
        with pytest.raises(ValueError, match="tablebase-BLIND"):
            require_complete_table_set(bad, what="syzygy_path")
    require_complete_table_set(TB, what="syzygy_path")

    # Round-4 n2: every check counts only the names python-chess loads
    # (normalized table names). A non-normalized name or a stray file is
    # ignored, not taken for a table with one half or with missing
    # dependencies; a directory holding nothing loadable is refused.
    import shutil

    ignored = ("KPvKQ.rtbw", "notes.rtbw", "notes.rtbz")  # KPvKQ: not normalized (KQvKP is)
    junk = tmp_path / "junk"
    junk.mkdir()
    for name in ignored:
        (junk / name).write_bytes(b"")
    assert chess.syzygy.Tablebase().add_directory(str(junk)) == 0  # python-chess loads none of them
    with pytest.raises(ValueError, match="no table python-chess loads"):
        require_complete_table_set(str(junk), what="syzygy_path")
    with pytest.raises(ValueError, match="no table python-chess loads"):
        require_complete_table_set(f"{TB}:{junk}", what="syzygy_path")
    beside = tmp_path / "beside"
    shutil.copytree(TB, beside)
    for name in ignored:
        (beside / name).write_bytes(b"")
    assert tables_missing_a_half(str(beside)) == tables_missing_dependencies(str(beside)) == []
    require_complete_table_set(str(beside), what="syzygy_path")


def test_the_documented_production_pair_passes_both_table_checks(tmp_path: Path) -> None:
    # The checks read names only, so empty files named from the standard
    # 3-4-5-6-man manifest stand in for the production pair (the real tables
    # are not in CI). docs/development.md#tablebases: syzygy_3-4-5 holds the
    # 3-6-man WDL and 3-5-man DTZ, syzygy_6 the 6-man DTZ; the 2026-08-07
    # ledger inventory has both 6-man halves in syzygy_6. Either layout is a
    # complete, closed set; syzygy_3-4-5 alone is not, nor a 7-man directory
    # listed without the pair.
    import re

    manifest = Path(__file__).resolve().parents[1] / "chess_anti_engine" / "tb" / "syzygy_standard_3-4-5-6.md5"
    names = re.findall(r"^[0-9a-fA-F]{32} [ *]?(\S+\.rtb[wz])$", manifest.read_text(), flags=re.MULTILINE)
    assert len(names) == 1020

    def men(name: str) -> int:
        return len(name.split(".")[0]) - 1  # "KQvK" -> 3

    def layout(root: str, six_man_wdl_in_syzygy_6: bool) -> str:
        small, six = tmp_path / root / "syzygy_3-4-5", tmp_path / root / "syzygy_6"
        small.mkdir(parents=True)
        six.mkdir()
        for name in names:
            in_six = men(name) == 6 and (name.endswith(".rtbz") or six_man_wdl_in_syzygy_6)
            (six if in_six else small).joinpath(name).write_bytes(b"")
            if six_man_wdl_in_syzygy_6 and men(name) == 6 and name.endswith(".rtbw"):
                small.joinpath(name).write_bytes(b"")  # the ledger layout keeps it in both
        return f"{small}:{six}"

    for root, ledger in (("docs", False), ("ledger", True)):
        pair = layout(root, ledger)
        assert tables_missing_a_half(pair) == [], root
        assert tables_missing_dependencies(pair) == [], root
        require_complete_table_set(pair, what="syzygy_path")
        small = pair.split(":")[0]
        with pytest.raises(ValueError, match="365 table"):
            require_complete_table_set(small, what="syzygy_path")
    files = sum(len(list((tmp_path / root).rglob("*.rtb?"))) for root in ("docs", "ledger"))
    assert files == 1020 + 1385  # docs layout, ledger layout: over a thousand either way

    seven = tmp_path / "seven"
    seven.mkdir()
    for suffix in TABLEBASE_SUFFIXES:  # no pawns: captures reach only 6-man tables
        (seven / f"KQRBvKQR{suffix}").write_bytes(b"")
    with pytest.raises(ValueError, match="other table"):
        require_complete_table_set(str(seven), what="syzygy_rescore_path")
    require_complete_table_set(f"{layout('with7', False)}:{seven}", what="syzygy_rescore_path")


# ── config validation (torch-free) ───────────────────────────────────────────


def test_mode_lists_agree_and_bad_settings_are_refused() -> None:
    assert tuple(SYZYGY_RESCORE_MODES) == tuple(RESCORE_MODES)
    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "latest"})
    with pytest.raises(ValueError, match="needs syzygy_rescore_path or syzygy_path"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware"})
    with pytest.raises(ValueError, match="non-empty string"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": ""})
    with pytest.raises(ValueError, match="does not rescore results"):  # strict would accept and ignore it
        validate_selfplay_syzygy({
            "syzygy_outcome_mode": "rule50_match_v1", "syzygy_path": TB,
            "syzygy_adjudicate": True, "syzygy_in_search": True,
            "syzygy_rescore_mode": "rule_aware",
        })
    for outcome_mode in ("rule50_v1", "theoretical_wdl"):
        validate_selfplay_syzygy({"syzygy_outcome_mode": outcome_mode, "syzygy_rescore_mode": "rule_aware",
                                  "syzygy_rescore_path": TB})
    validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware", "syzygy_path": TB})
    validate_selfplay_syzygy({})


def test_a_stale_rescore_path_is_refused_as_written_but_inert_in_a_trial_config(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    # #1616 review M1. The yaml TEXT that writes a path without rule_aware is
    # refused (class (a)) with the revert recipe. A trial's accumulated config
    # holds one legitimately after that recipe (a deleted line keeps its old
    # value), so there it is inert: validated, dropped, warned once.
    from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults

    monkeypatch.setattr(syzygy_config, "_WARNED_INERT_RESCORE_PATHS", set())
    stale = {"syzygy_path": TB, "syzygy_rescore_mode": "last_wdl", "syzygy_rescore_path": "/tables/stale"}
    with pytest.raises(ValueError, match="delete the syzygy_rescore_path line"):
        flatten_run_config_defaults({"selfplay": {"syzygy_rescore_path": "/tables/stale"}})
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        flatten_run_config_defaults({"selfplay": {k: v for k, v in stale.items() if k != "syzygy_path"}})
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        refuse_unread_rescore_path(stale)
    validate_selfplay_syzygy(stale)
    with caplog.at_level(logging.WARNING, logger=syzygy_config.__name__):
        assert effective_rescore_path(stale) is None
        assert effective_rescore_path(stale) is None
    assert sum("is inert" in r.getMessage() for r in caplog.records) == 1  # once per value
    assert effective_rescore_path({**stale, "syzygy_rescore_mode": "rule_aware"}) == "/tables/stale"
    assert effective_rescore_path({"syzygy_rescore_mode": "rule_aware", "syzygy_path": TB}) is None
    assert effective_rescore_path({}) is None
    with pytest.raises(ValueError, match="non-empty string"):
        effective_rescore_path({"syzygy_rescore_path": " "})


# ── finalize integration + config plumbing (torch) ───────────────────────────


def _finalize_state(game: Any, start: chess.Board) -> SimpleNamespace:
    return SimpleNamespace(strict_tb=None, game=game, starting_boards=[start], has_c_ply=True)


def _rescore(game: Any, fen: str, ucis: list[str], recorded: str):
    from chess_anti_engine.selfplay.finalize import _rescore_with_syzygy

    start, moves, _ = _play(fen, ucis)
    b = start.copy(stack=False)
    for mv in moves:
        b.push(mv)
    decisions: list = []
    results: list[str] = []
    out, _ = _rescore_with_syzygy(
        cast(Any, _finalize_state(game, start)), 0, b, [], recorded,
        on_result=results.append, on_decision=decisions.append,
    )
    return out, decisions, results


@pytest.mark.parametrize(("outcome_mode", "expected"), [("theoretical_wdl", "1-0"), ("rule50_v1", "1/2-1/2")])
def test_finalize_default_mode_is_the_outcome_modes_own_rescore(outcome_mode: str, expected: str) -> None:
    # last_wdl (the default) is main's path untouched: rescore_game_samples
    # under syzygy_outcome_mode. The legacy rule still relabels the threefold
    # (#1596); rule50_v1 already keeps it. No rule-aware decision is reported.
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_outcome_mode=outcome_mode)
    assert game.syzygy_rescore_mode == "last_wdl"
    out, decisions, _ = _rescore(game, _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, decisions) == (expected, [])


def test_finalize_rule_aware_keeps_the_threefold_and_reports_why() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl", syzygy_rescore_mode="rule_aware")
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, results) == ("1/2-1/2", [])
    assert [d.reason for d in decisions] == ["rule_ended"]


def test_finalize_rule_aware_takes_the_earliest_decision() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    out, decisions, results = _rescore(game, _KPK_DRAW, _KPK_BLUNDER, "1-0")
    assert (out, results) == ("1/2-1/2", ["1/2-1/2"])
    assert decisions[0].ply == chess.Board(_KPK_DRAW).ply()
    last, _, _ = _rescore(GameConfig(syzygy_path=TB), _KPK_DRAW, _KPK_BLUNDER, "1-0")
    assert last == "1-0"  # the default rule50_v1 rescore takes the last


def test_finalize_rule_aware_reads_the_game_under_the_native_threefold_rule() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    out, decisions, _ = _rescore(game, _KPK_CLAIM, _CLAIM_THEN_PROMOTE, "1/2-1/2")
    assert (out, decisions[0].halfmove_clock) == ("1-0", 0)


def test_finalize_rule_aware_probes_the_rescore_table_set(tmp_path: Path) -> None:
    # Play tables absent (a 'smaller' worker), rescore tables present: the
    # rescore path is the one probed, and the deciding position is reported.
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(
        syzygy_path=str(tmp_path / "play_tables"), syzygy_rescore_mode="rule_aware",
        syzygy_rescore_path=TB,
    )
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE[:3], "1/2-1/2")
    assert (out, results) == ("1-0", ["1-0"])
    assert (decisions[0].reason, decisions[0].fen) == ("tb_position", chess.Board(_KQK).fen())
    # ...and with no play tables at all.
    game = GameConfig(syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB)
    out, decisions, _ = _rescore(game, _KQK, _SHUFFLE[:3], "1/2-1/2")
    assert (out, decisions[0].reason) == ("1-0", "tb_position")


def test_the_shard_stamp_names_the_rule_aware_labels() -> None:
    # The stamp is buffer and compaction identity: rule_aware labels must not
    # share a name with the outcome mode's own rescore. Default unchanged.
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.selfplay.finalize import _outcome_rule

    def stamp(**kw: Any) -> str:
        return _outcome_rule(cast(Any, SimpleNamespace(game=GameConfig(**kw))))

    assert stamp(syzygy_path=TB) == "rule50_v1"
    assert stamp(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl") == "theoretical_wdl"
    assert stamp() == "none"
    assert stamp(syzygy_path=TB, syzygy_rescore_mode="rule_aware") == "rule50_v1+rule_aware"
    assert stamp(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl",
                 syzygy_rescore_mode="rule_aware") == "theoretical_wdl+rule_aware"
    assert stamp(syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB) == "none+rule_aware"


def test_game_config_refuses_settings_it_would_ignore() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        GameConfig(syzygy_rescore_mode="rule-aware")
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        GameConfig(syzygy_path=TB, syzygy_rescore_path=TB)
    with pytest.raises(ValueError, match="needs syzygy_rescore_path or syzygy_path"):
        GameConfig(syzygy_rescore_mode="rule_aware")
    with pytest.raises(ValueError, match="does not rescore results"):
        GameConfig(syzygy_outcome_mode="rule50_match_v1", syzygy_path=TB, syzygy_rescore_mode="rule_aware")


def _worker_game_config(reco: dict[str, Any]) -> Any:
    """The GameConfig a worker session builds from a published reco."""
    import threading

    from chess_anti_engine.worker import WorkerSession

    session = object.__new__(WorkerSession)
    session.log = logging.getLogger("test.tb_rescore_rule_aware")
    session.args = cast(Any, SimpleNamespace())
    session.opening_book_path = None
    session.opening_book_path_2 = None
    session.opening_fen_list_path = None
    session._dole_lock = threading.Lock()
    cfgs, _sf = WorkerSession._build_selfplay_configs(session, reco)
    return cfgs["game"]


def _reco(config: dict[str, Any]) -> dict[str, Any]:
    from chess_anti_engine.model import ModelConfig
    from chess_anti_engine.tune.distributed_runtime import build_recommended_worker

    return dict(build_recommended_worker(config=config, model_cfg=ModelConfig(), sf_nodes=5000, mcts_simulations=32))


def test_yaml_keys_reach_the_trainer_game_config_and_the_worker() -> None:
    # yaml -> loader -> TrialConfig -> _play_batch_kwargs GameConfig, and
    # yaml -> published reco -> the worker's own GameConfig, all from the
    # loader's own output. Each hop fails this test if it drops a key (the
    # rule_aware value is not the default).
    from chess_anti_engine.tune.trainable_config_ops import _play_batch_kwargs
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults

    flat = flatten_run_config_defaults(
        {"selfplay": {"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": "/tables/7"}},
    )
    assert (flat["syzygy_rescore_mode"], flat["syzygy_rescore_path"]) == ("rule_aware", "/tables/7")
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        flatten_run_config_defaults({"selfplay": {"syzygy_rescore_path": "/tables/7"}})  # class (a)

    tc = TrialConfig.from_dict(flat)
    assert (tc.syzygy_rescore_mode, tc.syzygy_rescore_path) == ("rule_aware", "/tables/7")
    game = _play_batch_kwargs(tc)["game"]
    assert (game.syzygy_rescore_mode, game.syzygy_rescore_path) == ("rule_aware", "/tables/7")

    reco = _reco(flat)
    assert (reco["syzygy_rescore_mode"], reco["syzygy_rescore_path"]) == ("rule_aware", "/tables/7")
    worker_game = _worker_game_config(reco)
    assert (worker_game.syzygy_rescore_mode, worker_game.syzygy_rescore_path) == ("rule_aware", "/tables/7")

    default = _reco(flatten_run_config_defaults({}))
    assert (default["syzygy_rescore_mode"], default["syzygy_rescore_path"]) == ("last_wdl", None)
    assert _worker_game_config(default).syzygy_rescore_mode == "last_wdl"
    assert TrialConfig.from_dict({}).syzygy_rescore_mode == "last_wdl"


def test_turning_rule_aware_off_survives_the_real_reloader_and_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    # #1616 review M1, through the real reloader. Launch with rule_aware and a
    # rescore path, then revert by writing last_wdl and deleting the path line.
    # The overlay is add/update-only, so the trial config keeps the old path:
    # every consumer must treat it as inert, not die on it (class (b)).
    import yaml

    from chess_anti_engine.tune.trainable_config_ops import _play_batch_kwargs, _reload_yaml_into_config
    from chess_anti_engine.tune.trial_config import TrialConfig

    monkeypatch.setattr(syzygy_config, "_WARNED_INERT_RESCORE_PATHS", set())
    path = tmp_path / "run.yaml"

    def write(**selfplay: object) -> None:
        path.write_text(yaml.safe_dump({"selfplay": {"syzygy_path": TB, **selfplay}}))

    write(syzygy_rescore_mode="rule_aware", syzygy_rescore_path="/tables/big")
    config: dict[str, Any] = {}
    _reload_yaml_into_config(config, str(path), live_reload=False)  # launch
    assert (config["syzygy_rescore_mode"], config["syzygy_rescore_path"]) == ("rule_aware", "/tables/big")
    assert TrialConfig.from_dict(config).syzygy_rescore_path == "/tables/big"

    # Keeping the path line while writing last_wdl: the yaml contradicts
    # itself, the whole reload is rejected, nothing moves.
    write(syzygy_rescore_mode="last_wdl", syzygy_rescore_path="/tables/big")
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, str(path), live_reload=True)
    assert "YAML reload failed" in caplog.text
    assert config["syzygy_rescore_mode"] == "rule_aware"

    # The documented revert. Live: restart-only, like syzygy_outcome_mode --
    # skipped and announced, and the next iteration's TrialConfig still builds.
    write(syzygy_rescore_mode="last_wdl")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config["syzygy_rescore_mode"] == "rule_aware"
    assert any("syzygy_rescore_mode" in r.getMessage() and "requires restart" in r.getMessage()
               for r in caplog.records), caplog.text
    TrialConfig.from_dict(config)

    # Restart / --resume: the startup overlay applies last_wdl; the deleted
    # path line leaves its value behind, and it is inert everywhere.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, str(path), live_reload=False)
        assert (config["syzygy_rescore_mode"], config["syzygy_rescore_path"]) == ("last_wdl", "/tables/big")
        tc = TrialConfig.from_dict(config)
        assert (tc.syzygy_rescore_mode, tc.syzygy_rescore_path) == ("last_wdl", None)
        game = _play_batch_kwargs(tc)["game"]
        assert (game.syzygy_rescore_mode, game.syzygy_rescore_path) == ("last_wdl", None)
        reco = _reco(config)
        assert (reco["syzygy_rescore_mode"], reco["syzygy_rescore_path"]) == ("last_wdl", None)
        assert _worker_game_config(reco).syzygy_rescore_path is None
        # A manifest that still carries the path (hand edit) is inert at the worker too.
        assert _worker_game_config({**reco, "syzygy_rescore_path": "/tables/big"}).syzygy_rescore_path is None
    assert any("is inert" in r.getMessage() for r in caplog.records), caplog.text


def test_a_live_save_cannot_take_the_table_set_from_a_rule_aware_trial(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    # #1616 round-2 review m2, through the real reloader. With rule_aware and
    # no syzygy_rescore_path, syzygy_path IS the rescore table set. The rescore
    # keys are restart-only and syzygy_path is not, so a coherent save of
    # last_wdl + `syzygy_path: ""` used to leave rule_aware with no table path
    # and kill the trial at its next TrialConfig (class (b)); any other path
    # change would swap the table set under an unchanged stamp. syzygy_path
    # now waits for the restart too, while the rest of the save applies.
    import copy

    import yaml

    from chess_anti_engine.tune.trainable_config_ops import _play_batch_kwargs, _reload_yaml_into_config
    from chess_anti_engine.tune.trial_config import TrialConfig

    path = tmp_path / "run.yaml"

    def write(**selfplay: object) -> None:
        path.write_text(yaml.safe_dump({"selfplay": selfplay}))

    write(syzygy_path=TB, syzygy_rescore_mode="rule_aware", temperature=1.0)
    config: dict[str, Any] = {}
    _reload_yaml_into_config(config, str(path), live_reload=False)  # launch
    other = str(tmp_path / "other_tables")
    saves = {
        "revert": {"syzygy_rescore_mode": "last_wdl", "syzygy_path": ""},
        "mode_line_deleted": {"syzygy_path": ""},
        "table_set_swapped": {"syzygy_rescore_mode": "rule_aware", "syzygy_path": other},
    }
    for name, save in saves.items():
        live = copy.deepcopy(config)
        write(**save, temperature=0.5)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _reload_yaml_into_config(live, str(path), live_reload=True)
        assert (live["syzygy_rescore_mode"], live["syzygy_path"]) == ("rule_aware", TB), name
        assert live["temperature"] == 0.5, name  # the rest of the save applied
        assert any("syzygy_path changed" in r.getMessage() and "requires restart" in r.getMessage()
                   for r in caplog.records), (name, caplog.text)
        game = _play_batch_kwargs(TrialConfig.from_dict(live))["game"]
        assert rule_aware_rescore_path(game) == TB, name

        # Restart / --resume: the startup overlay applies the save whole.
        restarted = copy.deepcopy(live)
        if name == "mode_line_deleted":  # rule_aware stays; refused at start, with the recipe
            _reload_yaml_into_config(restarted, str(path), live_reload=False)
            with pytest.raises(ValueError, match="write syzygy_rescore_mode: last_wdl"):
                TrialConfig.from_dict(restarted)
            continue
        _reload_yaml_into_config(restarted, str(path), live_reload=False)
        assert restarted["syzygy_path"] == save["syzygy_path"], name
        tc = TrialConfig.from_dict(restarted)
        assert tc.syzygy_rescore_mode == save["syzygy_rescore_mode"], name

    # A save that leaves syzygy_path as it was (a freshly parsed, equal
    # string) is not an edit: no warning, and the rest of the save applies.
    live = copy.deepcopy(config)
    write(syzygy_path=TB, syzygy_rescore_mode="rule_aware", temperature=0.25)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(live, str(path), live_reload=True)
    assert (live["syzygy_path"], live["temperature"]) == (TB, 0.25)
    assert not any("syzygy_path changed" in r.getMessage() for r in caplog.records), caplog.text

    # With its own syzygy_rescore_path, rule_aware does not read syzygy_path,
    # which then stays live-reloadable.
    write(syzygy_path=TB, syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB)
    pinned: dict[str, Any] = {}
    _reload_yaml_into_config(pinned, str(path), live_reload=False)
    write(syzygy_path="", syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB)
    _reload_yaml_into_config(pinned, str(path), live_reload=True)
    assert pinned["syzygy_path"] == ""
    assert rule_aware_rescore_path(_play_batch_kwargs(TrialConfig.from_dict(pinned))["game"]) == TB


def test_the_rescore_keys_are_restart_only_like_the_outcome_mode(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    # A label-changing arm does not switch inside a running trial: a live add
    # is skipped with a "requires restart" warning, and the startup/resume
    # overlay applies it (#1616 review m3).
    import yaml

    from chess_anti_engine.tune.trainable_config_ops import _reload_yaml_into_config, restart_required_config_keys

    keys = ("syzygy_rescore_mode", "syzygy_rescore_path")
    assert set(keys) <= restart_required_config_keys()
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"selfplay": {
        "syzygy_path": TB, "syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": TB,
    }}))
    config: dict[str, Any] = {"syzygy_path": TB}
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, str(path), live_reload=True)
    for key in keys:
        assert key not in config
        assert any(key in r.getMessage() and "requires restart" in r.getMessage() for r in caplog.records), key
    _reload_yaml_into_config(config, str(path), live_reload=False)
    assert (config["syzygy_rescore_mode"], config["syzygy_rescore_path"]) == ("rule_aware", TB)


# ── play_batch: session refusal and the proof-of-effect observations (torch) ──


def _play_one(**overrides: Any):
    import numpy as np

    from chess_anti_engine.selfplay import play_batch
    from chess_anti_engine.selfplay.config import DiffFocusConfig, GameConfig, SearchConfig
    from chess_anti_engine.selfplay.opening import OpeningConfig
    from tests.selfplay_helpers import FakeStockfish, UniformPolicyValueModel

    args: dict[str, Any] = {
        "model": UniformPolicyValueModel().eval(), "device": "cpu",
        "rng": np.random.default_rng(7), "stockfish": FakeStockfish([0.0, 1.0, 0.0]),
        "games": 1, "target_games": 1,
        "search": SearchConfig(simulations=1, playout_cap_fraction=1.0, fast_simulations=1),
        "opening": OpeningConfig(random_start_plies=0),
        "diff_focus": DiffFocusConfig(enabled=False),
        "game": GameConfig(max_plies=2, selfplay_fraction=1.0),
    }
    args.update(overrides)
    return play_batch(**args)


def test_a_tablebase_blind_rule_aware_session_is_refused(tmp_path: Path) -> None:
    # #1616 review m2: an empty directory opens fine (every game would read
    # no_deciding_position) and a missing one fails only per game, while the
    # shard would be stamped "+rule_aware". Refused before any game.
    from chess_anti_engine.selfplay.config import GameConfig

    empty = tmp_path / "empty"
    empty.mkdir()
    for blind in (str(empty), str(tmp_path / "missing"), f"{TB}:{empty}"):
        game = GameConfig(max_plies=2, selfplay_fraction=1.0, syzygy_rescore_mode="rule_aware",
                          syzygy_rescore_path=blind)
        with pytest.raises(ValueError, match="tablebase-BLIND"):
            _play_one(game=game)
    with pytest.raises(ValueError, match="tablebase-BLIND"):  # falls back to syzygy_path
        _play_one(game=GameConfig(max_plies=2, selfplay_fraction=1.0, syzygy_path=str(empty),
                                  syzygy_rescore_mode="rule_aware"))
    # Real play tables, the larger rescore set missing or WDL-only on this
    # worker: the rescore set is the one checked (round-2 m1, n2).
    wdl_only = tmp_path / "wdl"
    wdl_only.mkdir()
    for f in Path(TB).glob("*.rtbw"):
        (wdl_only / f.name).write_bytes(f.read_bytes())
    for blind, why in ((str(empty), "tablebase-BLIND"), (str(wdl_only), "WDL file but no DTZ file")):
        with pytest.raises(ValueError, match=why):
            _play_one(game=GameConfig(max_plies=2, selfplay_fraction=1.0, syzygy_path=TB,
                                      syzygy_rescore_mode="rule_aware", syzygy_rescore_path=blind))


def test_a_rule_aware_decision_reaches_outcome_stats_provenance_and_the_stamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # #1616 review m1: the outcome keys and provenance fields are the arm's
    # proof of effect. The rescore itself is faked; the plumbing is real.
    from dataclasses import replace

    from chess_anti_engine.selfplay import finalize as finalize_module
    from chess_anti_engine.tablebase import RuleAwareRescore

    calls: list[tuple[str, str]] = []

    def fake(_start: chess.Board, _moves: list[chess.Move], recorded: str, path: str, *, draw_rule: str):
        calls.append((path, draw_rule))
        return RuleAwareRescore(result="0-1", recorded_result=recorded, reason="tb_position", ply=7, fen=_KQK)

    monkeypatch.setattr(finalize_module, "rescore_game_rule_aware", fake)

    def enable(state: Any) -> None:
        state.game = replace(state.game, syzygy_path=TB, syzygy_rescore_mode="rule_aware")

    observed: list[Any] = []
    completed: list[Any] = []
    _, stats = _play_one(on_state_ready=enable, on_game_provenance=observed.append,
                         on_game_complete=completed.append)
    assert calls == [(TB, "threefold")]
    audit = observed[0]
    assert (audit.result, audit.tablebase_rescore_result) == ("0-1", "0-1")
    assert (audit.tablebase_rescore_reason, audit.tablebase_rescore_ply, audit.tablebase_rescore_fen) == (
        "tb_position", 7, _KQK)
    assert audit.tablebase_rescore_tables == TB  # which table set rescored
    assert audit.syzygy_outcome_mode == completed[0].syzygy_outcome_mode == "rule50_v1+rule_aware"
    for got in (completed[0].outcome_stats, stats.outcome_stats):
        assert got.get("tb_rescore_rule_aware_tb_position") == 1
        assert got.get("tb_rescore_rule_aware_changed") == 1

    # With its own syzygy_rescore_path, that set is the one probed and
    # recorded, not syzygy_path (round-3 n1).
    larger = str(tmp_path / "larger_tables")

    def enable_larger(state: Any) -> None:
        state.game = replace(state.game, syzygy_path=TB, syzygy_rescore_mode="rule_aware",
                             syzygy_rescore_path=larger)

    calls.clear()
    observed.clear()
    _play_one(on_state_ready=enable_larger, on_game_provenance=observed.append)
    assert calls == [(larger, "threefold")]
    assert observed[0].tablebase_rescore_tables == larger != TB
    calls.clear()

    # The default mode emits none of it.
    observed.clear()
    completed.clear()
    _, stats = _play_one(on_state_ready=lambda state: setattr(state, "game", replace(state.game, syzygy_path=TB)),
                         on_game_provenance=observed.append, on_game_complete=completed.append)
    assert calls == []
    assert (observed[0].tablebase_rescore_reason, observed[0].tablebase_rescore_ply) == (None, None)
    assert observed[0].tablebase_rescore_tables is None
    assert observed[0].syzygy_outcome_mode == "rule50_v1"
    assert not any(k.startswith("tb_rescore_rule_aware") for k in stats.outcome_stats)


# ── offline twin over banked game logs (torch-free) ──────────────────────────


def test_offline_script_matches_the_function_and_relabels_rows(tmp_path: Path) -> None:
    from scripts.tb_rescore_games import main, row_wdl_target

    games = tmp_path / "games.jsonl"
    games.write_text("\n".join(json.dumps(g) for g in (
        {"game_id": 1, "start_fen": _KQK, "uci": _SHUFFLE, "result": "1/2-1/2"},
        # root + opening replay: the start carries its stack.
        {"game_id": 2, "root_fen": _KPK_DRAW, "opening_moves": _KPK_BLUNDER[:1],
         "uci": _KPK_BLUNDER[1:], "result": "1-0"},
    )) + "\n")
    out = tmp_path / "decisions.jsonl"
    assert main(["--games", str(games), "--tables", TB, "--draw-rule", "threefold", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["game_id"], r["reason"], r["result"], r["rescored"]) for r in rows] == [
        (1, "rule_ended", "1/2-1/2", False), (2, "tb_position", "1-0", False),
    ]
    # The opening ply is not probed: the first decided position is after c5c6.
    assert (rows[1]["ply"], rows[1]["halfmove_clock"]) == (chess.Board(_KPK_DRAW).ply() + 2, 0)
    # Row POV: white to move at even absolute plies.
    assert [row_wdl_target("1-0", p) for p in (0, 1)] == [0, 2]
    assert [row_wdl_target("0-1", p) for p in (0, 1)] == [2, 0]
    assert row_wdl_target("1/2-1/2", 7) == 1


def test_offline_script_reads_simple_rl_rows_through_the_openings_file(tmp_path: Path) -> None:
    # simple_rl games.jsonl rows carry opening_id + uci + final_fen, no FEN.
    from scripts.tb_rescore_games import main

    openings = tmp_path / "train.jsonl"
    openings.write_text(json.dumps({"id": "o1", "book": 1, "line": f"{_KPK_CLAIM} | {' '.join(_CLAIM_THEN_PROMOTE[:3])}"}) + "\n")
    games = tmp_path / "games.jsonl"
    games.write_text(json.dumps({
        "game_id": 7, "opening_id": "o1", "uci": _CLAIM_THEN_PROMOTE[3:7], "result": "1/2-1/2",
        "final_fen": _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE[:7])[2][-1].fen(),
    }) + "\n")
    out = tmp_path / "decisions.jsonl"
    base = ["--games", str(games), "--tables", TB, "--openings", str(openings), "--out", str(out)]
    # The claim ending spans the opening: only the replayed stack sees it.
    assert main([*base, "--draw-rule", "claimable"]) == 0
    assert json.loads(out.read_text())["reason"] == "rule_ended"
    assert main([*base, "--draw-rule", "threefold"]) == 0
    assert json.loads(out.read_text())["reason"] == "no_deciding_position"


def test_offline_script_refuses_rows_it_cannot_read_faithfully(tmp_path: Path) -> None:
    from scripts.tb_rescore_games import main, rescore_game_record

    row: dict[str, Any] = {"start_fen": _KQK, "uci": _SHUFFLE[:3], "result": "1/2-1/2"}
    rescore_game_record(row, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="played under draw_rule='claimable'"):
        rescore_game_record({**row, "draw_rule": "claimable"}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="not final_fen"):
        rescore_game_record({**row, "final_fen": _KQK}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="unknown result"):
        rescore_game_record({**row, "result": "1-0 "}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="not in --openings"):
        rescore_game_record({"opening_id": "x", "uci": [], "result": "*"}, TB, draw_rule="threefold", openings={})
    with pytest.raises(ValueError, match="illegal move"):
        rescore_game_record({**row, "uci": ["a1a3"]}, TB, draw_rule="threefold")
    # A start_fen next to an opening replay must be where the replay arrives.
    replayed = {"root_fen": _KQK, "opening_moves": _SHUFFLE[:1], "uci": _SHUFFLE[1:3], "result": "1/2-1/2"}
    after_opening = _play(_KQK, _SHUFFLE[:1])[2][-1].fen()
    rescore_game_record({**replayed, "start_fen": after_opening}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="does not reach start_fen"):
        rescore_game_record({**replayed, "start_fen": _KQK}, TB, draw_rule="threefold")
    with pytest.raises(SystemExit):  # --draw-rule is required
        main(["--games", "g", "--tables", TB, "--out", str(tmp_path / "o")])


def test_offline_script_refuses_a_tablebase_blind_table_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # #1616 review m2: an empty directory opens fine and would report
    # no_deciding_position for a game the real tables rescore.
    from scripts.tb_rescore_games import main

    games = tmp_path / "games.jsonl"
    games.write_text(json.dumps({"start_fen": _KQK, "uci": _SHUFFLE[:3], "result": "1/2-1/2"}) + "\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "decisions.jsonl"
    for blind in (str(empty), str(tmp_path / "missing"), f"{TB}:{empty}"):
        assert main(["--games", str(games), "--tables", blind, "--draw-rule", "threefold", "--out", str(out)]) == 2
        assert "tablebase-BLIND" in capsys.readouterr().err
    # Round-2 m1: WDL without DTZ would decide nothing on those tables.
    wdl_only = tmp_path / "wdl"
    wdl_only.mkdir()
    for f in Path(TB).glob("*.rtbw"):
        (wdl_only / f.name).write_bytes(f.read_bytes())
    assert main(["--games", str(games), "--tables", str(wdl_only), "--draw-rule", "threefold", "--out", str(out)]) == 2
    assert "WDL file but no DTZ file" in capsys.readouterr().err
    # Round-3 m1: both files for KPvK alone, whose promotions reach tables
    # the set lacks.
    kpk_only = tmp_path / "kpk"
    kpk_only.mkdir()
    for f in ("KPvK.rtbw", "KPvK.rtbz"):
        (kpk_only / f).write_bytes((Path(TB) / f).read_bytes())
    assert main(["--games", str(games), "--tables", str(kpk_only), "--draw-rule", "threefold", "--out", str(out)]) == 2
    assert "lacks 4 other table(s)" in capsys.readouterr().err
    assert not out.exists()
    assert main(["--games", str(games), "--tables", TB, "--draw-rule", "threefold", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["result"] == "1-0"


def test_offline_script_checks_the_draw_rule_against_the_collect_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # #1616 review n4: simple_rl games.jsonl rows carry no draw_rule, so the
    # per-row check never fires on them; the collect's manifest says the rule.
    from scripts.tb_rescore_games import main

    games = tmp_path / "games.jsonl"
    games.write_text(json.dumps({"start_fen": _KQK, "uci": _SHUFFLE[:3], "result": "1/2-1/2"}) + "\n")
    out = tmp_path / "decisions.jsonl"

    def run(settings: dict[str, Any] | None, rule: str) -> int:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"stage": "collect", "config": {} if settings is None else {"settings": settings}}))
        return main(["--games", str(games), "--tables", TB, "--draw-rule", rule,
                     "--collect-manifest", str(manifest), "--out", str(out)])

    # A collect sealed before #1604 played claimable on the strict route and
    # the genuine threefold on the native one; a newer one records its rule.
    assert run({"syzygy": TB}, "threefold") == 2
    assert "played under draw_rule='claimable'" in capsys.readouterr().err
    assert not out.exists()
    assert run({"syzygy": None}, "claimable") == 2
    assert "played under draw_rule='threefold'" in capsys.readouterr().err
    assert run({"syzygy": TB, "draw_rule": "threefold"}, "claimable") == 2
    assert run(None, "threefold") == 2
    assert "no config.settings" in capsys.readouterr().err
    assert main(["--games", str(games), "--tables", TB, "--draw-rule", "threefold",
                 "--collect-manifest", str(tmp_path / "absent.json"), "--out", str(out)]) == 2
    assert not out.exists()
    assert run({"syzygy": TB}, "claimable") == 0
    assert run({"syzygy": None}, "threefold") == 0
    assert run({"syzygy": TB, "draw_rule": "threefold"}, "threefold") == 0
    assert json.loads(out.read_text())["result"] == "1-0"
