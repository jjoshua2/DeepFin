"""Selfplay tablebase labels read the C prober (``tb/label_tables.py``).

The label and adjudication functions of ``chess_anti_engine.tablebase`` must
give python-chess's answers exactly, now that they read Fathom. These tests run
in CI on the checked-in 3-man tables: in-table 3-man positions are answered by
the C prober, and every 4- to 7-man position is above the tables, so its label
is the port of python-chess's capture search. The full proof (3-4-man tables,
games, every label function) is
``docs/experiments/2026-12-16-tb-labels-native-fathom.md``
(``scripts/tb_label_equivalence.py``).
"""
from __future__ import annotations

import random
import shutil
from collections.abc import Iterator
from pathlib import Path

import chess
import chess.syzygy
import pytest

from chess_anti_engine import ext_check
from chess_anti_engine import tablebase as tbmod
from chess_anti_engine.tb import _tb_ext, label_tables
from scripts.tb_label_equivalence import game_labels, play_game, position_labels
from scripts.tb_prober_equivalence import gen_edge_king, gen_ep, gen_random

SMOKE = str(Path(__file__).resolve().parent / "fixtures" / "syzygy_3man")
SMOKE_CLASSES = ("KQvK", "KRvK", "KBvK", "KNvK", "KPvK")
# Above the 3-man tables: every label here comes from the capture search.
ABOVE_CLASSES = ("KQvKR", "KRvKP", "KPvKP", "KQvKQ", "KRBvKN", "KQPvKRP", "KPPvKPP", "KQRvKRBN")


@pytest.fixture(autouse=True)
def _fresh_label_tables() -> Iterator[None]:
    label_tables.reset_for_tests()
    # A C set an earlier engine test left loaded would make every handle here
    # fall back ("held by another loader"); start each test with none.
    if _tb_ext.path() is not None:
        _tb_ext.free()
    yield
    label_tables.reset_for_tests()


def _sample(classes, n_per: int, seed: int) -> list[chess.Board]:
    rng = random.Random(seed)
    out: list[chess.Board] = []
    for cls in classes:
        for gen in (gen_random, gen_edge_king, gen_ep):
            got = 0
            for _ in range(n_per * 50):
                if got >= n_per:
                    break
                board = gen(rng, cls)
                if board is not None and board.is_valid():
                    out.append(board)
                    got += 1
    return out


def _probe(fn, board):
    try:
        return fn(board)
    except KeyError:  # MissingTableError and LabelTableMiss are KeyErrors
        return "miss"


def test_the_label_handle_is_on_fathom_for_a_complete_set() -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    assert handle.backend == "fathom", handle.fallback_reason
    assert _tb_ext.path() is not None


def test_raw_probes_equal_python_chess_in_and_above_the_tables() -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    assert handle.backend == "fathom"
    reference = chess.syzygy.open_tablebase(SMOKE)
    boards = _sample(SMOKE_CLASSES, 40, 1) + _sample(ABOVE_CLASSES, 25, 2)
    answered_above = 0
    for board in boards:
        for name in ("probe_wdl", "probe_dtz"):
            want = _probe(getattr(reference, name), board)
            got = _probe(getattr(handle, name), board)
            assert got == want, (name, board.fen())
            if want != "miss" and chess.popcount(board.occupied) > 3:
                answered_above += 1
    # The capture search must actually have been exercised.
    assert answered_above > 20


def test_kvk_castling_and_piece_count_match_python_chess() -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    reference = chess.syzygy.open_tablebase(SMOKE)
    kvk = chess.Board("8/8/8/4k3/8/8/8/K7 w - - 0 1")
    assert handle.probe_wdl(kvk) == reference.probe_wdl(kvk) == 0
    assert handle.probe_dtz(kvk) == reference.probe_dtz(kvk) == 0
    # A stale castling right (no rook on h1): python-chess refuses the RAW rights.
    stale = chess.Board("4k3/8/8/8/8/8/8/4K2Q w - - 0 1")
    stale.castling_rights = chess.BB_H1
    for name in ("probe_wdl", "probe_dtz"):
        assert _probe(getattr(handle, name), stale) == _probe(getattr(reference, name), stale) == "miss"
    nine = chess.Board("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1")
    assert _probe(handle.probe_wdl, nine) == _probe(reference.probe_wdl, nine) == "miss"
    # The trap the port exists for: python-chess answers a 4-man position
    # through a winning capture that Fathom cannot see above its 3-man tables.
    krvkr = chess.Board("8/8/8/4k3/8/8/1r6/K6R w - - 0 1")
    assert _tb_ext.probe_wdl_fen(krvkr.fen()) is None
    assert handle.probe_wdl(krvkr) == reference.probe_wdl(krvkr) == 2
    assert handle.probe_dtz(krvkr) == reference.probe_dtz(krvkr) == 1


def _labels_both_ways(monkeypatch, fn):
    """``fn()`` on the label handle, then on python-chess's reader."""
    label_tables.reset_for_tests()
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    assert handle.backend == "fathom"
    on_c = fn(handle)
    with monkeypatch.context() as m:
        m.setattr(tbmod, "get_label_tablebase", tbmod.get_tablebase)
        on_python = fn(tbmod.get_tablebase(SMOKE))
    return on_c, on_python


def test_every_label_function_equals_python_chess(monkeypatch) -> None:
    boards = _sample(SMOKE_CLASSES, 12, 3) + _sample(ABOVE_CLASSES, 8, 4)
    fens = [b.fen() for b in boards]
    on_c, on_python = _labels_both_ways(
        monkeypatch, lambda h: [position_labels(f, SMOKE, h) for f in fens])
    for fen, a, b in zip(fens, on_c, on_python):
        assert a == b, fen
    rng = random.Random(5)
    games = [(b.fen(), [m.uci() for m in play_game(b, rng, 60)]) for b in boards[::3]]
    on_c, on_python = _labels_both_ways(
        monkeypatch, lambda _h: [game_labels(f, mv, SMOKE) for f, mv in games])
    assert on_c == on_python


def test_labels_do_not_read_python_chess_tables_on_fathom(monkeypatch) -> None:
    kqk = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    with monkeypatch.context() as m:
        m.setattr(tbmod, "get_label_tablebase", tbmod.get_tablebase)
        best = tbmod.probe_best_move(kqk, SMOKE)
    assert best is not None
    label_tables.reset_for_tests()

    def refuse(*_args, **_kwargs):
        raise AssertionError("a selfplay label read python-chess's Syzygy reader")

    monkeypatch.setattr(chess.syzygy.Tablebase, "probe_wdl", refuse)
    monkeypatch.setattr(chess.syzygy.Tablebase, "probe_dtz", refuse)
    board = chess.Board("8/8/8/4k3/8/8/1r6/K6R w - - 0 1")
    assert tbmod.probe_wdl(board, SMOKE) == 2
    assert tbmod.rule50_adjudicate_result(board, SMOKE) == "1-0"
    assert tbmod.probe_best_move(kqk, SMOKE) == best
    assert tbmod.outcome_result(kqk, SMOKE, tbmod.OUTCOME_RULE50) == "1-0"
    assert tbmod.rescore_game_samples([kqk], SMOKE) == "1-0"
    decision = tbmod.rescore_game_rule_aware(kqk, [], "*", SMOKE)
    assert (decision.reason, decision.result) == ("tb_position", "1-0")


def test_an_incomplete_set_keeps_python_chess(tmp_path: Path) -> None:
    # KPvK without the tables its promotions reach: not closed.
    for ext in ("rtbw", "rtbz"):
        shutil.copy(Path(SMOKE, f"KPvK.{ext}"), tmp_path)
    handle = tbmod.get_label_tablebase(str(tmp_path))
    assert handle is not None
    assert handle.backend == "python-chess"
    assert "complete" in (handle.fallback_reason or "")
    assert _tb_ext.path() is None  # the C prober was not loaded for it
    board = chess.Board("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1")
    assert handle.probe_wdl(board) == chess.syzygy.open_tablebase(str(tmp_path)).probe_wdl(board)


def test_a_closed_set_missing_a_material_keeps_python_chess(tmp_path: Path) -> None:
    # KNvK is reached by no other 3-man table, so the set stays closed, but a
    # set that lacks a material Fathom can still answer around (a root
    # en-passant capture into a present table) is not one the port is exact on.
    for stem in ("KBvK", "KPvK", "KQvK", "KRvK"):
        for ext in ("rtbw", "rtbz"):
            shutil.copy(Path(SMOKE, f"{stem}.{ext}"), tmp_path)
    handle = tbmod.get_label_tablebase(str(tmp_path))
    assert handle is not None
    assert handle.backend == "python-chess"
    assert "KNvK" in (handle.fallback_reason or "")
    assert _tb_ext.path() is None


def test_the_material_check_matches_the_standard_set() -> None:
    md5 = Path(label_tables.__file__).with_name("syzygy_standard_3-4-5-6.md5")
    stems = {line.split()[-1].split(".")[0] for line in md5.read_text().splitlines()
             if line.strip() and not line.startswith("#")}
    assert len(stems) == 510
    assert label_tables._missing_materials(stems, 6) == []
    assert len(label_tables._missing_materials(set(), 6)) == 510
    assert label_tables._missing_materials(stems - {"KRPvKP"}, 5) == ["KRPvKP"]


def test_a_c_answer_that_cannot_be_exact_drops_to_python_chess(monkeypatch) -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    assert handle.backend == "fathom"

    def refuse(*_args):
        raise label_tables._CNotExact("stand-in")

    monkeypatch.setattr(label_tables.FathomLabelTablebase, "probe_dtz", refuse)
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    assert handle.probe_dtz(board) == chess.syzygy.open_tablebase(SMOKE).probe_dtz(board)
    assert handle.backend == "python-chess"
    assert handle.fallback_reason == "stand-in"


def test_a_table_in_two_directories_keeps_python_chess(tmp_path: Path) -> None:
    # Fathom reads a table's first copy along the path, python-chess its last.
    first, second = tmp_path / "a", tmp_path / "b"
    shutil.copytree(SMOKE, first)
    second.mkdir()
    for ext in ("rtbw", "rtbz"):
        shutil.copy(Path(SMOKE, f"KQvK.{ext}"), second)
    handle = tbmod.get_label_tablebase(f"{first}:{second}")
    assert handle is not None
    assert handle.backend == "python-chess"
    assert "KQvK.rtbw" in (handle.fallback_reason or "")


def test_a_position_fathom_refuses_is_answered_by_python_chess() -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    # A pawn on the first rank: Fathom refuses it, python-chess reads the table.
    board = chess.Board("k7/8/1K6/8/8/8/8/6P1 b - - 0 1")
    reference = chess.syzygy.open_tablebase(SMOKE)
    for name in ("probe_wdl", "probe_dtz"):
        assert _probe(getattr(handle, name), board) == _probe(getattr(reference, name), board)
    assert handle.backend == "fathom"  # one refused position does not demote


def test_no_tables_means_no_handle(tmp_path: Path) -> None:
    assert tbmod.get_label_tablebase("") is None
    assert tbmod.get_label_tablebase(str(tmp_path / "missing")) is None
    assert tbmod.probe_wdl(chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1"), str(tmp_path / "missing")) is None


def test_a_second_label_path_keeps_python_chess(tmp_path: Path) -> None:
    first = tbmod.get_label_tablebase(SMOKE)
    assert first is not None
    assert first.backend == "fathom"
    other = tmp_path / "copy"
    shutil.copytree(SMOKE, other)
    second = tbmod.get_label_tablebase(str(other))
    assert second is not None
    assert second.backend == "python-chess"
    assert "one per process" in (second.fallback_reason or "")
    loaded = _tb_ext.path()
    assert loaded is not None
    assert str(other) not in loaded
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
    assert first.probe_wdl(board) == second.probe_wdl(board) == 2


def test_a_c_set_held_by_another_loader_is_left_alone(tmp_path: Path) -> None:
    other = tmp_path / "engine"
    shutil.copytree(SMOKE, other)
    _tb_ext.init(str(other))  # say, a UCI engine in this process
    try:
        generation = _tb_ext.generation()
        handle = tbmod.get_label_tablebase(SMOKE)
        assert handle is not None
        assert handle.backend == "python-chess"
        assert _tb_ext.generation() == generation  # not replaced
        assert handle.probe_wdl(chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 0 1")) == 2
    finally:
        _tb_ext.free()


def test_a_reinitialised_c_set_switches_the_handle_to_python_chess(tmp_path: Path) -> None:
    handle = tbmod.get_label_tablebase(SMOKE)
    assert handle is not None
    assert handle.backend == "fathom"
    board = chess.Board("8/8/8/4k3/8/8/1r6/K6R w - - 0 1")
    assert handle.probe_wdl(board) == 2
    other = tmp_path / "engine"
    shutil.copytree(SMOKE, other)
    _tb_ext.init(str(other))  # another loader takes the process-global set
    try:
        assert handle.probe_wdl(board) == 2  # answered, by python-chess now
        assert handle.backend == "python-chess"
        assert handle.probe_dtz(board) == 1
        # The cached handle stays on python-chess; the other loader's set stays.
        assert tbmod.get_label_tablebase(SMOKE) is handle
        assert str(other) in (_tb_ext.path() or "")
    finally:
        _tb_ext.free()


def test_the_c_prober_is_a_required_extension() -> None:
    assert ext_check.TB_EXT in ext_check.REQUIRED_EXTENSIONS
    for symbol in ("init", "free", "path", "generation", "table_counts", "table_names",
                   "validate_table", "probe_wdl_fen", "probe_dtz_fen"):
        assert symbol in ext_check.REQUIRED_SYMBOLS[ext_check.TB_EXT]
        assert hasattr(_tb_ext, symbol)
