"""A reviewer's check for #2263: main's search and the branch's, same positions, same stand-in net.

Each position is searched with a wide chunk and a small tail. The moves that the tail ranks are worked out here,
from the priors, and not from the visits. Then: the branch plays the wide chunk's move exactly when the tail did
not rank it and nothing is proven; in every other case it plays what main plays.
Usage: compare.py <main's search.py> <positions> <seed>
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import chess  # noqa: E402
import numpy as np  # noqa: E402

from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS, GumbelConfig  # noqa: E402
from chess_anti_engine.moves import COMPACT_TO_FULL_POLICY  # noqa: E402
from chess_anti_engine.position import from_fen  # noqa: E402
from chess_anti_engine.uci import search as new  # noqa: E402
from chess_anti_engine.uci.time_manager import Deadline  # noqa: E402

loader = importlib.machinery.SourceFileLoader("chess_anti_engine.uci.search_of_main", sys.argv[1])
spec = importlib.util.spec_from_loader(loader.name, loader)
assert spec is not None
old = importlib.util.module_from_spec(spec)
sys.modules[loader.name] = old
loader.exec_module(old)
assert not hasattr(old.SearchWorker, "_survivor_to_hold")

VAL = np.array([1.0, 3.0, 3.0, 5.0, 9.0, 0.0], dtype=np.float32)


class Net:
    """Material plus a little of everything as the value; a policy that depends on the position."""

    def __init__(self) -> None:
        r = np.random.default_rng(1)
        self.a = r.normal(0.0, 1.0, (12 * 64, 16)).astype(np.float32)
        self.b = r.normal(0.0, 0.35, (16, len(COMPACT_TO_FULL_POLICY))).astype(np.float32)
        self.v = r.normal(0.0, 0.05, 12 * 64).astype(np.float32)

    def evaluate_encoded(self, x, relations=None):
        rows = np.asarray(x, dtype=np.float32)[:, :12].reshape(len(x), -1)
        men = rows.reshape(len(x), 12, 64).sum(2)
        bal = (men[:, :6] * VAL).sum(1) - (men[:, 6:12] * VAL).sum(1)
        edge = np.clip(bal / 6.0 + rows @ self.v, -4.0, 4.0)
        return np.tanh(rows @ self.a) @ self.b, np.stack([edge, 0 * edge, -edge], axis=1).astype(np.float32)


def worker(module, chunk_sims):
    cfg = GumbelConfig(simulations=chunk_sims, add_noise=False, temperature=0.0, input_history_encoding="lc0_root",
                       input_extra_features="v2_threats", policy_encoding="lc0_1858", **PLAY_SEARCH_DEFAULTS)
    w = module.SearchWorker(Net(), device="cpu", gumbel_cfg=cfg, chunk_sims=chunk_sims)
    w._net_history_can_be_filled = lambda: False
    return w


def spy(w):
    seen = []
    real = w._run_one_chunk

    def run(chunk, *a, **k):
        out = real(chunk, *a, **k)
        solved = 0 if w._root_id is None else int(w._tree.get_solved_status(w._root_id))
        seen.append((int(chunk), w._last_gumbel_action_idx, solved, float(out[0])))
        return out

    w._run_one_chunk = run
    return seen


def go(w, fen, **k):
    published = []
    r = w.run(from_fen(fen), stop_event=threading.Event(), deadline=Deadline(None), max_nodes=k.pop("nodes", None),
              on_best_move=published.append, **k)
    return r, published


def ranked(w, root, sims, allowed):
    """The top moves by prior that a halving of ``sims`` ranks."""
    legal = np.array(sorted(allowed if allowed is not None else root.legal_actions()))
    full = np.full(4672, -1e9)
    pol = np.asarray(w._root_pol_logits)[0]
    if pol.size == 4672:
        full[:] = pol
    else:
        full[np.asarray(COMPACT_TO_FULL_POLICY)] = pol
    width = 1 if sims <= 1 else max(2, min(32, len(legal), max(2, (sims + 1) // 2)))
    return {int(a) for a in legal[np.argsort(-full[legal], kind="stable")[:width]]}


def positions(rng, n):
    ends = ["8/8/8/8/4k3/8/3QK3/8 w - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "7k/8/5K2/6Q1/8/8/8/8 w - - 0 1",
            "8/5pk1/3r2p1/7p/2R4P/5PP1/5K2/8 w - - 0 40", "k7/2Q5/8/8/8/8/8/K7 b - - 0 1", "8/8/8/8/8/2k5/1q6/K7 w - - 0 1",
            "r5k1/5ppp/8/8/8/8/q4PPP/1R4K1 w - - 0 1", "8/P6k/8/8/8/8/6K1/8 w - - 0 1"]
    out = list(ends)
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(4, 110))):
            if b.is_game_over():
                break
            b.push(list(b.legal_moves)[int(rng.integers(b.legal_moves.count()))])
        if not b.is_game_over() and b.legal_moves.count() > 1:
            out.append(b.fen())
        elif b.is_checkmate():  # a proof is near: two to four plies before the mate
            for _ in range(int(rng.integers(2, 5))):
                b.pop()
            if b.legal_moves.count() > 1:
                out.append(b.fen())
    return out


def main():
    t0 = time.process_time()
    rng = np.random.default_rng(int(sys.argv[3]))
    count = dict.fromkeys(("searches", "held", "tail ranked it", "proven", "tail kept it anyway", "main dropped it"), 0)
    bad = []
    for i, fen in enumerate(positions(rng, int(sys.argv[2]))):
        root = from_fen(fen)
        wide = (64, 256, 512)[i % 3]
        a, b = worker(old, wide), worker(new, wide)
        sa, sb = spy(a), spy(b)
        tail = int(rng.choice([1, 2, 3, 7, 8, 15, 16, 31, 40, 62, 63, 100]))
        moves = ()
        if i % 5 == 4:
            legal = list(root.legal_moves())
            moves = tuple(str(m) for m in rng.permutation(legal)[: int(rng.integers(2, 13))])
        allowed = None if not moves else {root.parse_uci(m) for m in moves}
        nodes = wide * int(rng.integers(1, 3)) + tail
        ra, _ = go(a, fen, nodes=nodes, root_moves=moves)
        rb, published = go(b, fen, nodes=nodes, root_moves=moves)
        count["searches"] += 1
        if [c[:1] for c in sa] != [c[:1] for c in sb]:
            bad.append(("other chunks", fen, sa, sb))
            continue
        # The chunks themselves are the same search in both: same survivor, same value, same proof.
        if sa != sb or ra.nodes != rb.nodes:
            bad.append(("a chunk differs", fen, sa, sb))
        tail = sb[-1][0] if sb else tail  # a tail wider than the chunk ends on its own rest
        if len(sb) < 2:
            if (ra.bestmove_uci, ra.score_cp, ra.pv) != (rb.bestmove_uci, rb.score_cp, rb.pv):
                bad.append(("no tail, other answer", fen, ra, rb))
            continue
        before, last = sb[-2], sb[-1]
        if last[2] != 0:
            count["proven"] += 1
            same = True
        else:
            in_tail = ranked(b, root, tail, allowed)
            same = before[1] in in_tail or tail >= 63
            count["tail ranked it" if same else "held"] += 1
        if same:
            if (ra.bestmove_uci, ra.score_cp, ra.pv) != (rb.bestmove_uci, rb.score_cp, rb.pv):
                bad.append(("should be as main", fen, tail, moves, sb, ra, rb))
        else:
            legal = dict(zip(root.legal_actions(), root.legal_moves(), strict=True))
            if rb.bestmove_uci != str(legal[before[1]]):
                bad.append(("should be the wide chunk's move", fen, tail, moves, sb, ra, rb))
            count["tail kept it anyway"] += ra.bestmove_uci == rb.bestmove_uci
            count["main dropped it"] += ra.bestmove_uci != rb.bestmove_uci
        if published and published[-1] != rb.bestmove_uci:
            bad.append(("the published move is another", fen, published[-1], rb.bestmove_uci))
        # Limits whose chunks never get narrower: nothing may change.
        if i % 4 == 0:
            for k in ({"nodes": wide}, {"nodes": min(100, wide)}, {"nodes": 3 * wide}, {"max_depth": 6}):
                x, y = go(worker(old, wide), fen, **dict(k))[0], go(worker(new, wide), fen, **dict(k))[0]
                if (x.bestmove_uci, x.score_cp, x.pv, x.nodes) != (y.bestmove_uci, y.score_cp, y.pv, y.nodes):
                    bad.append(("a plain limit changed", fen, k, x, y))
    print(count, "faults", len(bad), "cpu s", round(time.process_time() - t0, 1), flush=True)
    for x in bad[:12]:
        print(x)
    sys.exit(bool(bad))


main()
