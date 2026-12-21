"""`GumbelConfig.interior_raw_value`: the descent completes the Q of unvisited
moves from the node's raw network value (mctx, the Gumbel MuZero paper) instead
of its running mean W/N.

The expected numbers are frozen: one tree worked out by hand and one made by
mctx 0.0.71 (`gumbel_muzero_policy`, `qtransform_completed_by_mix_value`,
value_scale 0.5, maxvisit_init 50, rescale_values False). Neither mctx nor jax
is needed here. Both trees change when the option is ignored.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.ext_check import MCTS_TREE_EXT, REQUIRED_SYMBOLS
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.mcts._mcts_tree import MCTSTree, tt_stats
from chess_anti_engine.mcts.gumbel import GumbelConfig, validate_gumbel_config
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.moves import index_to_move, move_to_index

# rescale_values=False with value_scale c is a spread floor of 2 with c_scale 2c.
_BASE = GumbelConfig(
    temperature=0.0, add_noise=False, q_spread_floor=2.0, repetition_draw="in_tree_twofold",
    input_history_encoding="lc0_root_legacy_meta", input_extra_features="v2_threats",
)


def _wdl(q: float) -> list[float]:
    return [math.log((1 + q) / 2), -60.0, math.log((1 - q) / 2)]


def _key(row: np.ndarray) -> bytes:
    """The current position's piece planes."""
    return np.packbits(np.asarray(row[:12]) > 0).tobytes()


def _planes(cb: CBoard) -> np.ndarray:
    out = np.empty((1, 175, 8, 8), np.float32)
    gumbel_c._batch_encoders(_BASE.input_history_encoding)[0]([cb], out)
    return out[0]


class _Table:
    """(value, {move: prior}) per line of play from one root; 0 and flat elsewhere."""

    def __init__(self, root: chess.Board, table: dict[str, tuple[float, dict[str, float]]]) -> None:
        self.rows: dict[bytes, tuple[np.ndarray, list[float]]] = {}
        for line, (value, priors) in table.items():
            b = root.copy()
            for uci in line.split():
                b.push_uci(uci)
            logits = np.full(4672, -60.0 if priors else 0.0, np.float32)
            for uci, p in priors.items():
                logits[int(move_to_index(chess.Move.from_uci(uci), b))] = math.log(p)
            self.rows[_key(_planes(CBoard.from_board(b)))] = logits, _wdl(value)

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        flat = (np.zeros(4672, np.float32), _wdl(0.0))
        hits = [self.rows.get(_key(row), flat) for row in np.asarray(x)]
        return np.stack([h[0] for h in hits]), np.array([h[1] for h in hits], np.float32)


class _Hashed:
    """Logits and value from integer arithmetic on a hash of the piece planes."""

    def __init__(self) -> None:
        self.value: dict[bytes, float] = {}

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        x = np.asarray(x)
        pol, wdl = np.empty((len(x), 4672), np.float32), np.empty((len(x), 3), np.float32)
        a = np.arange(4672, dtype=np.uint64)
        for i, row in enumerate(x):
            h = hashlib.sha256(_key(row)).digest()
            v = (int.from_bytes(h[4:8], "little") % 1801 - 900) / 1000
            m = np.uint64(int.from_bytes(h[:4], "little") >> 2)
            pol[i] = ((m * (a * np.uint64(2654435) + np.uint64(12345))) % np.uint64(1000003)).astype(float) / 1000003 * 4
            wdl[i] = _wdl(v)
        for row, q in zip(x, MCTSTree().batch_wdl_to_q(wdl)):
            self.value[_key(row)] = float(q)
        return pol, wdl


class _HashedCompact(_Hashed):
    """The same answers through the compact path: bf16 logits of the legal moves only."""

    def __init__(self) -> None:
        super().__init__()
        self.compact_rows = 0

    def evaluate_legal_bf16(
        self, x: Any, legal_flat: np.ndarray, legal_counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pol, wdl = self.evaluate_encoded(x)
        self.compact_rows += len(wdl)
        legal = pol[np.repeat(np.arange(len(wdl)), legal_counts), legal_flat]
        return (legal.view(np.uint32) >> 16).astype(np.uint16), wdl


@dataclasses.dataclass
class _Result:
    visits: dict[str, int]      # per line of play below the root
    target: dict[str, float]
    move: str
    tree: MCTSTree
    root: int


def _search(board: chess.Board, ev: Any, cfg: GumbelConfig, *, target_batch: int = 1, vloss_weight: int = 1,
            tree: MCTSTree | None = None, root: int = -1) -> _Result:
    """One leaf at a time unless ``target_batch`` says otherwise."""
    out = run_gumbel_root_many_c(
        None, None, cboards=[CBoard.from_board(board)], device="cpu", rng=np.random.default_rng(0), cfg=cfg,
        evaluator=ev, target_batch=target_batch, vloss_weight=vloss_weight, tree=tree,
        root_node_ids=None if tree is None else [root],
    )
    got, rid = out[4], int(out[5][0])
    visits: dict[str, int] = {}

    def walk(node: int, b: chess.Board, line: str) -> None:
        for a, n in zip(*(x.tolist() for x in got.get_children_visits(node))):
            if n:
                move = index_to_move(a, b)
                name = f"{line} {move.uci()}".strip()
                visits[name] = n
                b.push(move)
                walk(got.find_child(node, a), b, name)
                b.pop()

    walk(rid, board.copy(), "")
    target = {m.uci(): float(out[0][0][int(move_to_index(m, board))]) for m in board.legal_moves}
    return _Result(visits, target, index_to_move(int(out[1][0]), board).uci(), got, rid)


def _on(cfg: GumbelConfig) -> GumbelConfig:
    return dataclasses.replace(cfg, interior_raw_value=True)


def test_the_hand_worked_tree() -> None:
    """Six searches, three under each of a1b2 and a1b1; c_scale 0.2, so one unit
    of Q is worth 0.1 * (50 + max visits) logits.

    After a1b2 (value 0.2) the replies c4d4 and c4d5 have priors .9 and .1. The
    first takes the second visit and returns Q -0.4. The third visit chooses.
    The unvisited reply gets Q (0.2 - 0.4) / 2 = -0.1 from the network value, so
    the lead of c4d4 is ln 9 - 5.1 * 0.3 = 0.667 logits, its share .661 is less
    than .339 + 1/2, and c4d5 is chosen. From the running mean -0.1 it gets
    (-0.1 - 0.4) / 2 = -0.25: the lead is ln 9 - 5.1 * 0.15 = 1.432, the share
    .807 exceeds .193 + 1/2, and c4d4 is chosen again. After a1b1 (value 0.3, Q
    -0.3 for c4d4) the same differences give the same choices.

    c4d5 returns Q 0.5 and 0, so the root sees Q(a1b2) = -(0.2 - 0.4 + 0.5) / 3
    = -0.1 and Q(a1b1) = -(0.3 - 0.3 + 0) / 3 = 0, and completes a1a2 with
    (0.1 + 6 * (.5 * -0.1 + .3 * 0) / .8) / 7."""
    root = chess.Board("8/8/8/8/2k5/8/7p/K7 w - - 0 1")
    replies = {"c4d4": 0.9, "c4d5": 0.1}
    ev = _Table(root, {
        "": (0.1, {"a1b2": 0.5, "a1b1": 0.3, "a1a2": 0.2}),
        "a1b2": (0.2, replies), "a1b2 c4d4": (0.4, {}), "a1b2 c4d5": (-0.5, {}),
        "a1b1": (0.3, replies), "a1b1 c4d4": (0.3, {}), "a1b1 c4d5": (0.0, {}),
    })
    cfg = dataclasses.replace(_BASE, simulations=6, topk=2, c_scale=0.2)
    raw = _search(root, ev, _on(cfg))
    assert raw.visits == {
        "a1b2": 3, "a1b2 c4d4": 1, "a1b2 c4d5": 1, "a1b1": 3, "a1b1 c4d4": 1, "a1b1 c4d5": 1,
    }
    want = np.array([0.5, 0.3, 0.2]) * np.exp(5.3 * np.array([-0.1, 0.0, (0.1 - 0.375) / 7]))
    assert [raw.target[m] for m in ("a1b2", "a1b1", "a1a2")] == pytest.approx((want / want.sum()).tolist(), abs=1e-6)
    assert raw.move == "a1b1"

    running = _search(root, ev, cfg).visits
    assert running["a1b2 c4d4"] == running["a1b1 c4d4"] == 2
    assert "a1b2 c4d5" not in running


_MCTX_FEN = "r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 b - - 0 9"
_MCTX_TREE = {
    "e7e5": 4, "e7e5 a2a3": 1, "e7e5 a2a4": 2, "e7e5 a2a4 h7h5": 1,
    "f6h5": 4, "f6h5 h2h3": 1, "f6h5 c3b5": 2, "f6h5 c3b5 d8c7": 1,
    "c6b4": 12, "c6b4 e2d3": 2, "c6b4 e2d3 f6d7": 1, "c6b4 c3a4": 1, "c6b4 g2g4": 8,
    "c6b4 g2g4 f6g4": 1, "c6b4 g2g4 b4c2": 1, "c6b4 g2g4 b4c6": 1, "c6b4 g2g4 g7h8": 4,
    "c6b4 g2g4 g7h8 d1a4": 3, "c6b4 g2g4 g7h8 d1a4 h7h6": 1, "c6b4 g2g4 g7h8 d1a4 f6d5": 1,
    "f6d5": 12, "f6d5 b2b3": 1, "f6d5 h2h3": 10, "f6d5 h2h3 g7d4": 3, "f6d5 h2h3 g7d4 b2b3": 1,
    "f6d5 h2h3 g7d4 c3d5": 1, "f6d5 h2h3 c8d7": 6, "f6d5 h2h3 c8d7 g1h2": 5,
    "f6d5 h2h3 c8d7 g1h2 d5f4": 1, "f6d5 h2h3 c8d7 g1h2 h7h5": 3,
    "f6d5 h2h3 c8d7 g1h2 h7h5 a2a3": 2, "f6d5 h2h3 c8d7 g1h2 h7h5 a2a3 d8c7": 1,
}
_MCTX_TARGET = {
    "f6d5": 0.9915632888134209, "f6h5": 0.0053345890274066774,
    "c6b4": 4.080729596294245e-05, "e7e5": 8.396803140098539e-08,
}


def test_the_mctx_tree() -> None:
    cfg = dataclasses.replace(_BASE, simulations=32, topk=4, c_scale=1.0)
    board = chess.Board(_MCTX_FEN)
    raw = _search(board, _Hashed(), _on(cfg))
    assert raw.visits == _MCTX_TREE
    assert {m: raw.target[m] for m in _MCTX_TARGET} == pytest.approx(_MCTX_TARGET, abs=1e-6)
    assert raw.move == "f6d5"
    assert _search(board, _Hashed(), cfg).visits != _MCTX_TREE


def _nodes_holding_their_network_value(tree: MCTSTree, root: int, board: chess.Board, ev: _Hashed) -> int:
    """Compare `node_raw_value` with what the network said, for every evaluated
    node below ``root``; returns how many there were."""
    checked = 0

    def walk(node: int, cb: CBoard) -> None:
        nonlocal checked
        for a, n in zip(*(x.tolist() for x in tree.get_children_visits(node))):
            child, cid = cb.copy(), tree.find_child(node, a)
            child.push_index(a)
            if not n or child.is_game_over() or tree.get_solved_status(cid) or len(child.legal_move_indices()) == 1:
                continue
            assert tree.node_raw_value(cid) == ev.value[_key(_planes(child))]
            checked += 1
            walk(cid, child)

    walk(root, CBoard.from_board(board))
    return checked


@pytest.mark.parametrize("evaluator", [_Hashed, _HashedCompact])
def test_the_value_survives_batching_compaction_and_a_carried_tree(evaluator: type[_Hashed]) -> None:
    """It is recorded with the option off too, so a carried tree has it when the
    option is switched on. The dense and the compact leaf paths each record it."""
    board, ev = chess.Board(_MCTX_FEN), evaluator()
    cfg = dataclasses.replace(_BASE, simulations=256, topk=8)
    first = _search(board, ev, cfg, target_batch=0, vloss_weight=3)
    assert _nodes_holding_their_network_value(first.tree, first.root, board, ev) > 150
    kept = first.tree.find_child(first.root, int(move_to_index(chess.Move.from_uci(first.move), board)))
    board.push_uci(first.move)
    assert first.tree.compact_to_subtree(kept) == 0
    assert _nodes_holding_their_network_value(first.tree, 0, board, ev) > 20
    second = _search(board, ev, _on(cfg), tree=first.tree, root=0)
    assert second.root == 0
    assert _nodes_holding_their_network_value(first.tree, 0, board, ev) > 150
    if isinstance(ev, _HashedCompact):
        assert ev.compact_rows > 300   # the leaves really came in that way


def test_a_transposition_gets_the_donors_network_value() -> None:
    """Its own visit backs up the donor's search average, so the network value
    cannot be recovered from its visits."""
    board, ev = chess.Board(_MCTX_FEN), _Hashed()
    cfg = _on(dataclasses.replace(_BASE, simulations=128, topk=8, repetition_draw="any_twofold"))
    first = _search(board, ev, cfg)
    tt_stats(True)
    second = _search(board, ev, cfg, tree=first.tree)   # a fresh root beside the searched one
    assert second.root != first.root
    assert tt_stats()["reuse"] > 50
    assert _nodes_holding_their_network_value(second.tree, second.root, board, ev) > 80


def test_a_node_expanded_by_puct_still_has_its_network_value() -> None:
    """PUCT keeps no board and so no stored value; the visits give it."""
    tree = MCTSTree()
    root = tree.add_root(1, 0.0)
    tree.expand(root, np.array([1, 2], np.int32), np.array([0.5, 0.5]))
    node = tree.find_child(root, 1)
    legal, pol = np.array([3, 4], np.int32), np.zeros(4672, np.float32)

    def visit(path: list[int], q: float) -> None:
        tree.walker_integrate_leaf(np.array(path, np.int32), legal, pol, np.array(_wdl(q), np.float32), 0)

    visit([root, node], 0.25)
    for q in (0.5, -0.75):
        visit([root, node, tree.find_child(node, 3)], q)
    assert tree.node_q(node) != pytest.approx(0.25, abs=1e-3)
    assert tree.node_raw_value(node) == pytest.approx(0.25, abs=1e-6)


# --- config surfaces ---------------------------------------------------------------


def test_the_trailing_arg_and_the_build_marker() -> None:
    kw: dict[str, Any] = {"vloss_weight": 1, "target_batch": 0, "vloss_mode": 0, "rel_buf": None,
                          "per_board_rounds": False}
    off = gumbel_c._start_gumbel_trailing_args(cfg=GumbelConfig(), **kw)
    on = gumbel_c._start_gumbel_trailing_args(cfg=GumbelConfig(interior_raw_value=True), **kw)
    # interior_raw_value is followed by per_board_rounds and the leaf cache's three trailing args
    assert off[-5] is False
    assert on == (*off[:-5], True, *off[-4:])
    assert "GSS_INTERIOR_RAW_VALUE_ARG" in REQUIRED_SYMBOLS[MCTS_TREE_EXT]


def test_a_value_that_is_not_a_bool_is_refused() -> None:
    bad: Any = 0.5
    with pytest.raises(ValueError, match="interior_raw_value"):
        validate_gumbel_config(dataclasses.replace(GumbelConfig(), interior_raw_value=bad), where="t")


def test_a_puct_descent_refuses_it() -> None:
    """The descent of a false full_tree never reads the option."""
    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    base = resolve_search_shape("play")
    apply_search_overrides(base, spec="interior_raw_value=0", interior_puct="1.75,0.33")
    with pytest.raises(SystemExit, match="interior_raw_value"):
        apply_search_overrides(base, spec="interior_raw_value=1", interior_puct="1.75,0.33")
    puct = dataclasses.replace(_BASE, simulations=8, full_tree=False)
    _search(chess.Board(), _Hashed(), puct)
    with pytest.raises(ValueError, match="interior_raw_value"):
        _search(chess.Board(), _Hashed(), _on(puct))


def test_one_seat_can_set_it_and_it_reaches_the_played_move() -> None:
    from chess_anti_engine.selfplay.match import pick_moves_for_boards
    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    other = resolve_search_shape("training")
    side = apply_search_overrides(other, spec="interior_raw_value=1")
    assert side.realized_gumbel()["interior_raw_value"] is True
    assert other.realized_gumbel()["interior_raw_value"] is False
    boards = [chess.Board(_MCTX_FEN)]
    for uci in ("h7h6", "a7a6", "c6d4", "d8a5", "f8e8", "c8d7", "a7a5"):
        boards.append(boards[0].copy())
        boards[-1].push_uci(uci)
    played = [
        [int(a) for a in pick_moves_for_boards(
            None, boards, device="cpu", rng=np.random.default_rng(0), mcts_type="gumbel",  # pyright: ignore[reportArgumentType]
            mcts_simulations=128, temperature=0.0, gumbel_add_noise=False, evaluator=_Hashed(),
            gumbel_overrides={**s.gumbel, "c_scale": 1.0, "topk": 16}, gumbel_vloss_weight=1,
        )]
        for s in (side, other)
    ]
    assert played[0] != played[1]


def test_the_uci_engine_says_when_a_path_does_not_read_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.test_uci_search_options import _make_engine, _setoption

    engine = _make_engine()
    try:
        monkeypatch.setattr(engine._worker, "realized_search_path", lambda: "pucv")
        _setoption(engine, "setoption name InteriorRawValue value true")
        assert "NO EFFECT" in capsys.readouterr().out
        engine.announce_inert_startup_options(("interior_raw_value",))
        assert "InteriorRawValue is True at startup \u2014 NO EFFECT" in capsys.readouterr().out
    finally:
        engine._worker.close()


def test_the_uci_option_reaches_the_live_search(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import chess_anti_engine.uci.search as uci_search
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_search_options import _make_engine, _setoption

    seen: list[bool] = []
    real = uci_search.run_gumbel_root_many_c

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["cfg"].interior_raw_value)
        return real(*args, **kwargs)

    monkeypatch.setattr(uci_search, "run_gumbel_root_many_c", spy)
    engine = _make_engine()
    try:
        assert engine._worker.realized_search_values()["interior_raw_value"] is False
        _setoption(engine, "setoption name InteriorRawValue value maybe")
        assert engine._worker._cfg.interior_raw_value is False
        capsys.readouterr()
        _setoption(engine, "setoption name InteriorRawValue value true")
        assert "NO EFFECT" not in capsys.readouterr().out
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 64"))
        engine._wait_for_search()
        assert seen
        assert set(seen) == {True}
    finally:
        engine._worker.close()
