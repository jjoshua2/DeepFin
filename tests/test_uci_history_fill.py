"""UCI `HistoryFill`: what the network is shown before the oldest known position.

A bare FEN has no earlier positions, and the encoder used to leave their seven
frames empty: an input the nets have hardly ever seen, read as a lost position.
With the option on (the default) the oldest known position stands in the
missing frames, as in lc0. Checked here from both ends: the planes the C
encoders write, and the rows a real search hands the network, on every search
path. What must NOT change: the repetition and 50-move rules, and every board
that nobody asked to fill (self-play, training, offline tools).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding.cboard_encode import encode_cboard
from chess_anti_engine.mcts import _mcts_tree
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_compliance_p2 import _go, _Out

_ROOT = "lc0_root_legacy_meta"
_FEN = "r1bqkb1r/pp3ppp/2n1pn2/2pp4/3P4/2N1PN2/PPP1BPPP/R1BQ1RK1 b kq - 3 6"
_MOVES = ("f8e7", "b2b3", "e8g8", "c1b2", "b7b6", "d1d2", "c8b7", "a1d1")


def _position(known: int, fen: str = _FEN) -> Position:
    """A position with ``known`` earlier positions."""
    position = from_fen(fen)
    for move in _MOVES[:known]:
        position.push(move)
    return position


def _frames(planes: np.ndarray) -> np.ndarray:
    """The (rows, 8 frames, 12 piece planes, 8, 8) of lc0-root rows."""
    return planes[:, :104].reshape(len(planes), 8, 13, 8, 8)[:, :, :12]


def _empty_frames(planes: np.ndarray) -> np.ndarray:
    return np.asarray(~_frames(planes).any((2, 3, 4)))


def _filled_by_hand(planes: np.ndarray) -> np.ndarray:
    out = planes.copy()
    for row in range(len(out)):
        for frame in range(1, 8):
            if not out[row, 13 * frame:13 * frame + 12].any():
                out[row, 13 * frame:13 * frame + 12] = out[row, 13 * frame - 13:13 * frame - 1]
    return out


# ── the encoders ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("encoding", ["lc0_root", _ROOT])
@pytest.mark.parametrize("known", range(9))
def test_the_oldest_known_position_stands_in_every_missing_frame(known: int, encoding: str) -> None:
    board = _position(known).cboard()
    assert board.history_fill is False
    kwargs = {"input_history_encoding": encoding, "input_extra_features": "v2_threats"}
    plain = encode_cboard(board, **kwargs)
    assert _empty_frames(plain[None]).sum() == max(0, 7 - known)

    board.set_history_fill(True)
    assert board.history_fill is True
    filled = encode_cboard(board, **kwargs)
    # Everything but the missing frames' piece planes is as before.
    np.testing.assert_array_equal(filled, _filled_by_hand(plain[None])[0])
    oldest = min(known, 7)
    for frame in range(oldest, 8):
        np.testing.assert_array_equal(_frames(filled[None])[0, frame], _frames(plain[None])[0, oldest])

    # The search tree's own copy of the encoder, full and half size.
    name = f"batch_encode_146_{encoding}"
    out = np.full((1, 175, 8, 8), np.nan, dtype=np.float32)
    getattr(_mcts_tree, name)([board], out)
    np.testing.assert_array_equal(out[0], filled)
    half = np.full((1, 175, 8, 8), 0xFFFF, dtype=np.uint16)
    getattr(_mcts_tree, f"{name}_bf16")([board], half)
    as_float = (half.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_array_equal(_frames(as_float), _frames(filled[None]))

    board.set_history_fill(False)
    np.testing.assert_array_equal(encode_cboard(board, **kwargs), plain)


def test_the_fill_follows_the_board_into_copies_and_pushes() -> None:
    """The leaves of a search are copies of its root with moves pushed."""
    leaf = _position(0).cboard()
    leaf.set_history_fill(True)
    leaf = leaf.copy()
    position = _position(0)
    for known, move in enumerate(_MOVES, start=1):
        leaf.push_index(position.parse_uci(move))
        position.push(move)
        planes = encode_cboard(leaf, input_history_encoding=_ROOT, input_extra_features="v2_threats")[None]
        plain = encode_cboard(position.cboard(), input_history_encoding=_ROOT, input_extra_features="v2_threats")[None]
        assert not _empty_frames(planes).any()
        np.testing.assert_array_equal(planes, _filled_by_hand(plain))
        assert np.array_equal(planes, plain) == (known >= 7)


def test_the_legacy_encoding_is_not_filled() -> None:
    board = _position(2).cboard()
    plain = encode_cboard(board, input_extra_features="v2_threats")
    board.set_history_fill(True)
    np.testing.assert_array_equal(encode_cboard(board, input_extra_features="v2_threats"), plain)


# ── the rules never see an invented position ───────────────────────────────


def _rule_state(board: Any) -> tuple[object, ...]:
    return (
        board.is_repetition(), board.is_threefold_repetition(), board.repetition_free_since_zeroing(),
        board.halfmove_clock, board.is_game_over(), board.terminal_value(), board.result(),
        board.hist_len, board.hash_stack_len, board.zobrist_hash, board.transposition_key, board.ply, board.fen(),
        tuple(board.legal_move_indices().tolist()),
    )


@pytest.mark.parametrize("clock", [0, 94])
def test_repetitions_and_the_50_move_clock_count_the_real_moves(clock: int) -> None:
    """A knight shuffle from a bare FEN: the root comes back after 4 plies (a
    twofold) and 8 (a threefold). Had the filled frames counted as positions,
    the root would be a repetition of itself at once."""
    fen = f"4k1n1/pppppppp/8/8/8/8/PPPPPPPP/4K1N1 w - - {clock} 60"
    position = from_fen(fen)
    filled = position.cboard()
    filled.set_history_fill(True)
    twofold, threefold, over = [], [], []
    for ply, move in enumerate(("", "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8")):
        if move:
            filled.push_index(position.parse_uci(move))
            position.push(move)
        plain = position.cboard()
        assert _rule_state(filled) == _rule_state(plain)
        # The repetition planes say the same as without the fill.
        planes, bare = (encode_cboard(b, input_history_encoding=_ROOT, input_extra_features="v2_threats")
                        for b in (filled, plain))
        np.testing.assert_array_equal(planes[12:104:13], bare[12:104:13])
        np.testing.assert_array_equal(planes[104:], bare[104:])
        twofold += [ply] * filled.is_repetition()
        threefold += [ply] * filled.is_threefold_repetition()
        over += [ply] * filled.is_game_over()
        if filled.halfmove_clock >= 100:
            break
    if clock:
        assert (twofold, threefold, over) == ([4, 5, 6], [], [6])  # 100 half-moves after six
    else:
        assert (twofold, threefold) == ([4, 5, 6, 7, 8], [8])


# ── a real search, on every path ───────────────────────────────────────────


def _model(encoding: str = _ROOT) -> torch.nn.Module:
    from chess_anti_engine.model import ModelConfig, build_model

    torch.manual_seed(0)
    return build_model(ModelConfig(
        input_extra_features="v2_threats", input_history_encoding=encoding,
        embed_dim=16, num_layers=1, num_heads=2, ffn_mult=2.0,
    )).eval()


def _evaluator(model: torch.nn.Module) -> Any:
    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher

    return ThreadSafeGPUDispatcher(DirectGPUEvaluator(model, device="cpu", max_batch=64, use_amp=False, n_slots=2))


class _Rig:
    """An engine on a tiny net that keeps every row the net was given."""

    def __init__(self, path: str, monkeypatch: pytest.MonkeyPatch, encoding: str = _ROOT) -> None:
        from chess_anti_engine.mcts.gumbel import GumbelConfig

        model = _model(encoding)
        self._rows: list[np.ndarray] = []
        model.register_forward_pre_hook(
            lambda _module, args: self._rows.append(args[0].detach().float().cpu().numpy().copy()))
        worker = SearchWorker(
            _evaluator(model), device="cpu", chunk_sims=64,
            gumbel_cfg=GumbelConfig(input_extra_features="v2_threats", input_history_encoding=encoding,
                                    simulations=64, add_noise=False),
        )
        if path == "pucv":
            worker.set_use_pucv(True)
        elif path == "pucv_pool":
            worker.install_multi_gpu_pucv([_evaluator(model)], gather=8, as_factories=False)
        elif path == "rpg":
            worker.install_root_parallel_gumbel([_evaluator(model)], gather=8, as_factories=False)
        assert worker.realized_search_path() == path
        self.out = _Out()
        monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=self.out, stderr=self.out))
        self.engine = Engine(worker)

    def send(self, line: str) -> list[str]:
        before = len(self.out.lines)
        self.engine.dispatch(parse_command(line))
        return self.out.lines[before:]

    def search(self, position: str, nodes: int = 48) -> np.ndarray:
        self.send(position)
        self._rows.clear()
        _go(self.engine, f"go nodes {nodes}")
        assert self.engine.bestmove_fallback_used == 0, self.out.text()
        rows = np.concatenate(self._rows)
        return rows[_frames(rows)[:, 0].any((1, 2, 3))]  # without padding


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Any:
    made = _Rig(getattr(request, "param", "gumbel"), monkeypatch)
    yield made
    made.engine.close()


@pytest.mark.parametrize("rig", ["gumbel", "pucv", "pucv_pool", "rpg"], indirect=True)
@pytest.mark.parametrize("position", [f"position fen {_FEN}", "position startpos",
                                      f"position fen {_FEN} moves f8e7 b2b3"])
def test_no_row_of_a_search_has_an_empty_frame(rig: _Rig, position: str) -> None:
    rows = rig.search(position)
    assert len(rows) > 16  # leaves, not the root alone
    assert not _empty_frames(rows).any()
    # Off, the same go shows the net the empty frames of every earlier build.
    # (On the worker: this rig installs its path there, and the engine would
    # answer a setoption by going back to the path its options name.)
    rig.engine._worker.set_history_fill(False)
    bare = rig.search(position)
    known = 2 if "moves" in position else 0
    assert _empty_frames(bare[:1]).sum() == 7 - known
    assert _empty_frames(bare).any(1).sum() > 1
    np.testing.assert_array_equal(rows[0], _filled_by_hand(bare[:1])[0])


def test_the_whole_game_is_searched_as_before(rig: _Rig) -> None:
    """Seven earlier positions known, as in a match that sends its moves from
    the start: the option changes no row and no answer."""
    position = f"position fen {_FEN} moves {' '.join(_MOVES)}"
    on = rig.search(position)
    rig.send("setoption name HistoryFill value false")
    rig.send("ucinewgame")
    off = rig.search(position)
    np.testing.assert_array_equal(on, off)
    first, second = rig.out.bestmoves()
    assert first == second


def test_a_change_of_the_option_drops_the_tree(rig: _Rig) -> None:
    """Same position again without `ucinewgame`: neither the root evaluation
    nor the tree of the other planes may be carried over."""
    position = f"position fen {_FEN}"
    rig.search(position)
    assert rig.send("setoption name HistoryFill value false") == ["info string HistoryFill set to False"]
    assert rig.engine._worker._tree is None
    assert _empty_frames(rig.search(position)[:1]).sum() == 7
    rig.send("setoption name HistoryFill value false")  # no change: the tree stays
    assert rig.engine._worker._tree is not None


def test_a_carried_tree_belongs_to_the_next_root(rig: _Rig) -> None:
    """The planes a leaf had are the ones it has as the next root (the oldest
    known position is the same one), so the tree may be reused."""
    worker = rig.engine._worker
    rig.search(f"position fen {_FEN}", nodes=64)
    tree = worker._tree
    move = rig.out.bestmoves()[-1]
    after = from_fen(_FEN)
    after.push(move)
    assert tree is not None
    assert worker._root_id is not None
    child = tree.find_child(worker._root_id, from_fen(_FEN).parse_uci(move))
    root = worker._root_cboard(after)
    assert root.hist_len == 1
    assert tree.root_context_matches(child, root)
    root.set_history_fill(False)
    assert not tree.root_context_matches(child, root)


def test_with_all_frames_known_the_flag_is_no_difference_of_context() -> None:
    filled, plain = _position(7).cboard(), _position(7).cboard()
    filled.set_history_fill(True)
    tree = _mcts_tree.MCTSTree()
    root = tree.add_root(1, 0.0, plain)
    assert tree.root_context_matches(root, filled)


# ── what the operator is told ──────────────────────────────────────────────


def test_the_readback_and_the_command_line(rig: _Rig) -> None:
    from chess_anti_engine.uci.__main__ import _build_parser, _engine_search_kwargs, _startup_engine_options

    assert "info string searchconfig HistoryFill = true [LIVE]" in rig.send("searchconfig")
    rig.send("setoption name HistoryFill value false")
    assert "info string searchconfig HistoryFill = false [LIVE]" in rig.send("searchconfig")
    assert any("expected true/false" in line for line in rig.send("setoption name HistoryFill value fen_only"))
    for flags, want in (([], True), (["--no-history-fill"], False), (["--history-fill"], True)):
        args = _build_parser().parse_args(["--checkpoint", "x.pt", *flags])
        options = _startup_engine_options(args, search_parallel="off", restore_multi_gpu_pucv=False)
        assert (options.history_fill, _engine_search_kwargs(args)["history_fill"]) == (want, want)


def _built(flags: list[str], monkeypatch: pytest.MonkeyPatch, encoding: str = _ROOT) -> tuple[Engine, _Out]:
    """The engine as `main()` builds it from a command line, on a tiny net."""
    from chess_anti_engine.uci.__main__ import (
        _build_engine,
        _build_parser,
        _engine_search_kwargs,
        _startup_engine_options,
    )

    args = _build_parser().parse_args(["--checkpoint", "x.pt", *flags])
    options = _startup_engine_options(args, search_parallel="off", restore_multi_gpu_pucv=False)
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=out))
    return _build_engine(
        evaluator=_evaluator(_model(encoding)), primary_device="cpu", **_engine_search_kwargs(args),
        pucv_vloss_mode=0, max_batch=64, vl_gather=64, eval_cache_entries=0, use_multi_gpu_pucv=False,
        input_history_encoding=encoding, input_extra_features="v2_threats", options=options,
    ), out


@pytest.mark.parametrize(("flags", "want"), [([], True), (["--no-history-fill"], False)])
def test_the_built_engine_searches_with_the_flag_of_the_command_line(
    flags: list[str], want: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not the parsed value but the search's own: `--no-history-fill` is how an
    older match is repeated, and a flag dropped on the way would spoil it."""
    engine, out = _built(flags, monkeypatch)
    try:
        assert engine._worker.realized_search_values()["history_fill"] is want
        root = engine._worker._root_cboard(startpos())
        assert root.history_fill is want
        planes = encode_cboard(root, input_history_encoding=_ROOT, input_extra_features="v2_threats")
        assert _empty_frames(planes[None]).sum() == (0 if want else 7)
        engine.dispatch(parse_command("searchconfig"))
        assert f"info string searchconfig HistoryFill = {str(want).lower()} [LIVE]" in out.lines
    finally:
        engine.close()


def test_the_flag_at_startup_on_a_legacy_net_says_no_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, out = _built(["--no-history-fill"], monkeypatch, encoding="legacy")
    try:
        (line,) = [x for x in out.lines if "HistoryFill" in x]
        assert "at startup" in line
        assert "NO EFFECT" in line
    finally:
        engine.close()


def test_a_failed_setoption_takes_the_fill_back(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = rig.engine._worker
    change = worker.set_history_fill

    def then_fail(enabled: bool) -> None:
        change(enabled)
        raise RuntimeError("after the change")

    monkeypatch.setattr(worker, "set_history_fill", then_fail)
    said = rig.send("setoption name HistoryFill value false")
    assert any("previous configuration kept" in line for line in said), said
    assert worker._root_cboard(startpos()).history_fill is True
    assert "info string searchconfig HistoryFill = true [LIVE]" in rig.send("searchconfig")


def test_the_engine_refuses_a_tree_extension_that_cannot_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    """An older `_mcts_tree` would leave the leaves' frames empty under a filled
    root; the size of the board struct does not tell it."""
    from chess_anti_engine.uci import selfcheck

    assert selfcheck.extension_problems() == []
    monkeypatch.delattr(_mcts_tree, "CBOARD_HISTORY_FILL")
    (problem,) = selfcheck.extension_problems()
    assert problem.startswith(f"{_mcts_tree.__name__} lacks CBOARD_HISTORY_FILL")


def test_a_net_with_the_legacy_encoding_says_no_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = _Rig("gumbel", monkeypatch, encoding="legacy")
    try:
        (line,) = rig.send("setoption name HistoryFill value false")
        assert "NO EFFECT" in line
        assert "legacy history encoding" in line
        rig.engine._worker.set_history_fill(True)
        assert rig.engine._worker._root_cboard(startpos()).history_fill is False
    finally:
        rig.engine.close()


def test_only_the_engine_asks_for_the_fill() -> None:
    """Self-play, training and the offline tools build their boards with
    `from_board`, `from_raw` or `Position.cboard` and get the planes they
    always had."""
    import chess

    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.encoding.cboard_encode import cboard_from_board_fast

    board = chess.Board()
    for made in (CBoard.from_board(board), cboard_from_board_fast(board), startpos().cboard()):
        assert made.history_fill is False
        planes = encode_cboard(made, input_history_encoding=_ROOT, input_extra_features="v2_threats")
        assert _empty_frames(planes[None]).sum() == 7
