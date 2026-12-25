"""PUCT with one leaf at a time in each tree, for many games at once: the same plain search for any two nets.

A move is chosen in a cold tree of ``searches`` evaluations, the root's own included; a finished position or a tablebase hit counts
as one. At a node with ``N`` visits (its own evaluation included) the search follows the move with the largest

    Q + c * P * sqrt(N) / (1 + n),

where ``Q`` is the move's mean result in [-1, 1] and, for a move without a visit, the node's own mean minus ``fpu``. ``P`` is the
net's prior at temperature ``prior_temp``. The most visited move is played; of equals the one with the larger sum of results,
then the larger prior. No noise, no temperature on the move, no batching inside a tree: each evaluation knows all earlier ones.

Trees grow in step, so the batches are across games and change nothing inside a tree.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from chess_anti_engine.eval.foreign_nets import PlayNet, Position

# Exact results of positions (nan where unknown) for the side to move, in [-1, 1].
Oracle = Callable[[Sequence[Position]], np.ndarray]


@dataclass(frozen=True)
class Rules:
    searches: int
    c: float = 1.2533
    fpu: float = 0.2
    prior_temp: float = 1.0


class Forest:
    """One tree a game. Arrays: [game, node] and [game, node, move]."""

    def __init__(self, roots: Sequence[Position], net: PlayNet, rules: Rules, oracle: Oracle | None = None) -> None:
        g, k = len(roots), rules.searches
        self.net, self.rules, self.oracle = net, rules, oracle
        self.width = 64
        self.prior = np.full((g, k, self.width), -np.inf)
        self.n, self.w = np.zeros((g, k, self.width)), np.zeros((g, k, self.width))
        self.child = np.full((g, k, self.width), -1, np.int32)
        self.visits, self.total = np.zeros((g, k)), np.zeros((g, k))
        self.known = np.full((g, k), np.nan)  # the value of a node that is never searched further
        self.position: list[list[Position]] = [[r] for r in roots]
        self.legal: list[list[np.ndarray]] = [[] for _ in roots]
        self.evaluations = 0
        for r in roots:
            if r.result() is not None:
                raise ValueError("a finished game has no move to search")
        self._expand(np.zeros(g, np.int64), (), root=True)
        for _ in range(k - 1):
            self._expand(*self._descend())

    def _widen(self, width: int) -> None:
        if width <= self.width:
            return
        new = max(width, 2 * self.width)

        def grow(a: np.ndarray, fill: float) -> np.ndarray:
            out = np.full((*a.shape[:2], new), fill, a.dtype)
            out[:, :, : self.width] = a
            return out

        self.prior, self.n, self.w, self.child = grow(self.prior, -np.inf), grow(self.n, 0), grow(self.w, 0), grow(self.child, -1)
        self.width = new

    def _descend(self) -> tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]]:
        """The node that each tree reaches, and the way there: for each depth (games, nodes, moves chosen)."""
        c, fpu = self.rules.c, self.rules.fpu
        at = np.zeros(len(self.position), np.int64)
        live, path = np.arange(len(at)), []
        while live.size:
            node = at[live]
            n, w, visits = self.n[live, node], self.w[live, node], self.visits[live, node]
            q = np.where(n > 0, w / np.maximum(n, 1), (self.total[live, node] / visits - fpu)[:, None])
            move = np.argmax(q + c * self.prior[live, node] * np.sqrt(visits)[:, None] / (1 + n), axis=1)
            path.append((live, node, move))
            kid = self.child[live, node, move]
            for j in np.flatnonzero(kid < 0):
                g, here = int(live[j]), int(node[j])
                kid[j] = self.child[g, here, move[j]] = len(self.position[g])
                self.position[g].append(self.position[g][here].push(int(self.legal[g][here][move[j]])))
            at[live] = kid
            live = live[(self.visits[live, kid] > 0) & np.isnan(self.known[live, kid])]
        return at, tuple(path)

    def _expand(self, at: np.ndarray, path: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]], root: bool = False) -> None:
        """Give every reached node its value (rules, tablebase or net) and carry the value up the path."""
        games = np.arange(len(at))
        value = self.known[games, at].copy()
        fresh = np.flatnonzero(self.visits[games, at] == 0).tolist()
        for g in fresh:
            result = self.position[g][at[g]].result()
            if result is not None:
                value[g] = self.known[g, at[g]] = result
            if len(self.legal[g]) != at[g]:
                raise AssertionError("nodes are numbered in the order of their first visit")
            self.legal[g].append(np.empty(0, np.int64))
        ask = [g for g in fresh if np.isnan(value[g])]
        if self.oracle is not None and ask and not root:  # a root must keep its moves
            exact = self.oracle([self.position[g][at[g]] for g in ask])
            for g, x in zip(ask, exact, strict=True):
                value[g] = self.known[g, at[g]] = x
            ask = [g for g, x in zip(ask, exact, strict=True) if np.isnan(x)]
        if ask:
            where = [self.position[g][at[g]] for g in ask]
            legals = [p.board.legal_move_indices() for p in where]
            scores, values = self.net(where, legals)
            if not (np.isfinite(values).all() and np.isfinite(scores.max(1)).all()):
                raise FloatingPointError(f"{self.net.name} gave a number that is not finite")
            scores = scores / self.rules.prior_temp
            prior = np.exp(scores - scores.max(1, keepdims=True))
            prior /= prior.sum(1, keepdims=True)
            prior[np.isneginf(scores)] = -np.inf  # a place without a move is never chosen
            self._widen(prior.shape[1])
            self.prior[ask, at[ask], : prior.shape[1]] = prior
            value[ask] = values
            for g, legal in zip(ask, legals, strict=True):
                self.legal[g][at[g]] = legal
            self.evaluations += len(ask)
        self.visits[games, at] += 1
        self.total[games, at] += value
        depth = np.zeros(len(at), np.int64)
        for live, _, _ in path:
            depth[live] += 1
        for level, (live, node, move) in enumerate(path):
            v = np.where((depth[live] - level) % 2 == 1, -value[live], value[live])
            self.n[live, node, move] += 1
            self.w[live, node, move] += v
            self.visits[live, node] += 1
            self.total[live, node] += v

    def moves(self) -> tuple[list[int], np.ndarray]:
        """For each game the move to play, and the search's mean result for the side to move."""
        best = []
        for g, legal in enumerate(self.legal):
            m = len(legal[0])
            n, w, p = self.n[g, 0, :m], self.w[g, 0, :m], self.prior[g, 0, :m]
            best.append(int(legal[0][max(range(m), key=lambda j: (n[j], w[j], p[j]))]))
        return best, self.total[:, 0] / self.visits[:, 0]
