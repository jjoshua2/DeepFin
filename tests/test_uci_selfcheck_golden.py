"""`deepfin --selfcheck` compares the C code with outputs recorded from the
Python reference implementations (`selfcheck.GOLDEN_FILE`, written by
scripts/make_selfcheck_golden.py), so it runs without python-chess (#1831).

These tests keep that file honest: it must equal what the Python reference
and python-chess produce NOW, the self-check's own positions must be the
boards the file was recorded on, and the checks that use it must pass with
every python-chess import refused.
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.encoding.cboard_encode import encode_cboard
from chess_anti_engine.uci import selfcheck as sc
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]


def _maker():
    spec = importlib.util.spec_from_file_location(
        "make_selfcheck_golden", REPO / "scripts" / "make_selfcheck_golden.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_recorded_outputs_are_what_the_python_reference_gives_now() -> None:
    """If this fails, an encoder or the move generator's reference changed:
    run scripts/make_selfcheck_golden.py and review the diff."""
    want = _maker().golden_arrays()
    got = sc._golden()
    assert sorted(got) == sorted(want)
    for key, value in want.items():
        assert got[key].dtype.kind == value.dtype.kind, key
        assert np.array_equal(got[key], value), key


def test_the_selfcheck_positions_are_the_recorded_boards() -> None:
    """`selfcheck._encoder_positions` (the engine's `Position`) builds the
    boards the file was recorded on: same FEN, same C board, same planes --
    history planes included."""
    boards = _maker().reference_boards()
    positions = sc._encoder_positions()
    assert len(positions) == len(boards)
    for position, board in zip(positions, boards, strict=True):
        assert position.fen() == board.fen()
        for version in sc.FEATURE_VERSIONS:
            assert np.array_equal(
                encode_cboard(position.cboard(), input_extra_features=version),
                encode_cboard(CBoard.from_board(board), input_extra_features=version),
            ), (board.fen(), version)


def test_the_encoder_and_movegen_checks_pass_with_python_chess_refused(tmp_path: Path) -> None:
    code = textwrap.dedent('''
        import importlib.abc, sys
        class _Refuse(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "chess" or name.startswith("chess."):
                    raise ImportError("python-chess refused by the test: " + name)
                return None
        sys.meta_path.insert(0, _Refuse())
        from chess_anti_engine.uci import selfcheck as sc
        print(sc.check_encoder())
        print(sc.check_movegen())
        print(sc.check_search())
        print("chess" in sys.modules)
    ''')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=gpu_free_env(env), cwd=str(tmp_path), timeout=300, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.strip().splitlines()
    assert lines[-1] == "False", done.stdout
    assert "match the recorded Python reference" in lines[-4], done.stdout
    assert "perft d3=8902" in lines[-3], done.stdout
    assert "chose legal" in lines[-2], done.stdout


def test_a_wrong_recorded_move_list_fails_the_movegen_check(monkeypatch) -> None:
    real = sc._golden()
    fake = dict(real)
    fake["legal_0"] = np.array(sorted([*real["legal_0"][1:], "e2e5"]))
    monkeypatch.setattr(sc, "_golden", lambda: fake)
    with pytest.raises(sc.CheckFailed, match=r"differ from the recorded reference.*e2e5"):
        sc.check_movegen()
    assert chess.Board().legal_moves.count() == len(real["legal_0"])


def test_a_file_recorded_on_other_positions_fails_the_encoder_check(monkeypatch) -> None:
    real = sc._golden()
    fake = dict(real)
    fake["fens"] = real["fens"][::-1].copy()
    monkeypatch.setattr(sc, "_golden", lambda: fake)
    with pytest.raises(sc.CheckFailed, match="recorded reference outputs are for other positions"):
        sc.check_encoder()


@pytest.mark.parametrize("pair", list(itertools.combinations(range(96, 100), 2)))
def test_a_c_encoder_with_two_castling_planes_swapped_fails(pair: tuple[int, int]) -> None:
    """#1901 review: with only ``KQkq`` and ``-`` among the positions, any
    swapped pair of castling planes (96-99) passed. The asymmetric-rights
    position (``Kq``, black to move) makes each plane distinct."""
    a, b = pair

    def swapped(cb, **kw):
        out = np.array(encode_cboard(cb, **kw), copy=True)
        out[[a, b]] = out[[b, a]]
        return out

    with pytest.raises(sc.CheckFailed, match="C encoder differs from the recorded Python reference"):
        sc.check_encoder(c_encode=swapped)


def test_a_c_encoder_without_the_repetition_plane_fails() -> None:
    """The repetition history (back to the start position) sets the current
    position's repetition plane (103); no earlier position did."""
    def no_repetition(cb, **kw):
        out = np.array(encode_cboard(cb, **kw), copy=True)
        out[103] = 0.0
        return out

    with pytest.raises(sc.CheckFailed, match="C encoder differs from the recorded Python reference"):
        sc.check_encoder(c_encode=no_repetition)


def test_the_positions_cover_promotions_asymmetric_rights_and_a_late_clock() -> None:
    """What the review found missing stays present."""
    golden = sc._golden()
    legal = {str(m) for i in range(len(golden["fens"])) for m in golden[f"legal_{i}"]}
    assert {"d7c8q", "d7c8n", "d7c8b", "d7c8r"} <= legal  # capture- and underpromotions
    fens = [str(f) for f in golden["fens"]]
    assert any(f.split()[1] == "b" and f.split()[2] not in ("-", "KQkq") for f in fens)
    assert any(int(f.split()[4]) >= 98 for f in fens)
    assert any(d == 2 and n == 1486 for _, d, n in sc.PERFT_CASES)
