"""The forest of serial trees plays what the written rule says, tree by tree, whatever else is in the batch."""
from __future__ import annotations

import math
from collections.abc import Sequence

import chess
import numpy as np
import pytest

from chess_anti_engine.eval.foreign_nets import Legal, PlayNet, Position
from chess_anti_engine.eval.serial_puct import Forest, Rules
from chess_anti_engine.moves import index_to_move

FENS = {
    "opening": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "tactics": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "mate in one": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    "stalemate near": "7k/5Q2/8/8/8/8/8/K7 w - - 0 1",
    "wide": "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",  # 218 moves: wider than a tree starts
    "clock": "8/8/4k3/8/8/4K3/4R3/8 b - - 96 90",
}


class Noise(PlayNet):
    """Scores and a value drawn from the position alone."""

    def __init__(self) -> None:
        super().__init__("noise", "cpu")
        self.asked = 0

    def one(self, p: Position, moves: int) -> tuple[np.ndarray, float]:
        r = np.random.default_rng([p.board.zobrist_hash, p.board.halfmove_clock])
        return r.normal(0, 2, moves), float(np.tanh(r.normal(0, 0.7)))

    def __call__(self, positions: Sequence[Position], legals: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        self.asked += len(positions)
        rows = [self.one(p, len(x)) for p, x in zip(positions, legals, strict=True)]
        return Legal(legals).pad(np.concatenate([r[0] for r in rows])), np.array([r[1] for r in rows])


def written_rule(root: Position, rules: Rules, exact=lambda _p: math.nan) -> tuple[dict[int, int], int, float]:
    """One tree, one visit after the other, as the module's first paragraph says it: (visits by move, move, mean result)."""
    net = Noise()

    def new(p: Position, is_root: bool = False) -> dict:
        known = p.result()
        if known is None and not is_root and not math.isnan(x := exact(p)):
            known = x
        return {"p": p, "known": known, "kids": {}, "N": 0, "W": 0.0}

    def visit(node: dict) -> float:
        if node["known"] is not None:
            value = node["known"]
        elif not node["N"]:
            legal = node["p"].board.legal_move_indices()
            scores, value = net.one(node["p"], len(legal))
            weight = np.exp(scores / rules.prior_temp - (scores / rules.prior_temp).max())
            node["moves"] = [{"i": int(i), "P": float(x), "n": 0, "w": 0.0} for i, x in zip(legal, weight / weight.sum(), strict=True)]
        else:
            mean = node["W"] / node["N"]
            best = max(node["moves"], key=lambda m: (m["w"] / m["n"] if m["n"] else mean - rules.fpu)
                       + rules.c * m["P"] * math.sqrt(node["N"]) / (1 + m["n"]))
            if best["i"] not in node["kids"]:
                node["kids"][best["i"]] = new(node["p"].push(best["i"]))
            value = -visit(node["kids"][best["i"]])
            best["n"] += 1
            best["w"] += value
        node["N"] += 1
        node["W"] += value
        return value

    top = new(root, True)
    for _ in range(rules.searches):
        visit(top)
    choice = max(top["moves"], key=lambda m: (m["n"], m["w"], m["P"]))
    return {m["i"]: m["n"] for m in top["moves"] if m["n"]}, choice["i"], top["W"] / top["N"]


def visits(forest: Forest, g: int) -> dict[int, int]:
    return {int(i): int(n) for i, n in zip(forest.legal[g][0], forest.n[g, 0], strict=False) if n}


@pytest.mark.parametrize("rules", [Rules(1), Rules(2), Rules(64), Rules(150, c=2.0, fpu=0.0, prior_temp=1.65)], ids=str)
def test_every_tree_is_the_written_rules(rules):
    roots = [Position.from_board(chess.Board(f)) for f in FENS.values()]
    forest = Forest(roots, Noise(), rules)
    moves, means = forest.moves()
    for g, root in enumerate(roots):
        seen, move, mean = written_rule(root, rules)
        assert (visits(forest, g), moves[g], means[g]) == (seen, move, pytest.approx(mean, abs=1e-12)), list(FENS)[g]


def test_a_known_result_is_worth_a_visit_and_no_evaluation():
    def exact(p: Position) -> float:
        return 1.0 if p.board.zobrist_hash % 3 == 0 else math.nan

    roots, rules, net = [Position.from_board(chess.Board(f)) for f in FENS.values()], Rules(64), Noise()
    forest = Forest(roots, net, rules, lambda ps: np.array([exact(p) for p in ps]))
    moves, means = forest.moves()
    for g, root in enumerate(roots):
        assert (visits(forest, g), moves[g], pytest.approx(means[g], abs=1e-12)) == written_rule(root, rules, exact)
    assert forest.evaluations == net.asked < 64 * len(roots)
    assert (forest.visits[:, 0] == 64).all()


def test_mate_is_found_and_seen_from_the_right_side():
    class Blank(Noise):
        def one(self, p: Position, moves: int) -> tuple[np.ndarray, float]:
            return 0 * super().one(p, moves)[0], 0.0

    board = chess.Board(FENS["mate in one"])
    moves, means = Forest([Position.from_board(board)], Blank(), Rules(64)).moves()
    assert index_to_move(moves[0], board).uci() == "a1a8"
    assert means[0] > 0.5


def test_the_games_own_history_ends_a_line():
    """Knights out and back twice: the move that makes the third occurrence is a draw inside the search as well."""
    board = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        board.push_uci(u)
    p = Position.from_board(board)
    again = p.push(next(int(i) for i in p.board.legal_move_indices() if index_to_move(int(i), board).uci() == "f6g8"))
    assert p.result() is None
    assert again.result() == 0.0
    assert board.root() == chess.Board()


def test_a_finished_game_and_a_broken_net_are_refused():
    with pytest.raises(ValueError, match="finished"):
        Forest([Position.from_board(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"))], Noise(), Rules(4))

    class Broken(Noise):
        def one(self, p: Position, moves: int) -> tuple[np.ndarray, float]:
            return super().one(p, moves)[0], math.nan

    with pytest.raises(FloatingPointError, match="noise"):
        Forest([Position.from_board(chess.Board())], Broken(), Rules(4))
