"""Timed moves of the real engine search on a virtual clock that only the stand-in evaluator moves.
Usage: N2_TREE=<worktree> MOVES=<n> engine_sim.py"""
import os, sys, threading
from types import SimpleNamespace
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["N2_TREE"])
import numpy as np
from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS, GumbelConfig
from chess_anti_engine.position import from_fen
from chess_anti_engine.uci import search as S, time_manager as T
VAL = np.array([1., 3., 3., 5., 9., 0.], dtype=np.float32)

class Clock:
    now = 1000.0
    def __call__(self): return self.now

class Slow:
    def __init__(self, clock, call_ms, row_ms, sd, rng):
        self.c, self.call_ms, self.row_ms, self.sd, self.rng = clock, call_ms, row_ms, sd, rng
        self.pol = np.random.default_rng(1).normal(0., .3, 1858).astype(np.float32)
        self.slow = 1.0
        self.stall = 0.0
    def evaluate_encoded(self, x, relations=None):
        x = np.asarray(x, dtype=np.float32)
        ms = (self.call_ms + self.row_ms * len(x)) * float(np.exp(self.rng.normal(0, self.sd))) * self.slow
        if self.rng.random() < self.stall: ms += 50.
        self.c.now += ms / 1000.
        men = x[:, :12].sum(axis=(2, 3))
        e = np.clip(((men[:, :6] * VAL).sum(1) - (men[:, 6:12] * VAL).sum(1)) / 6., -4, 4)
        return np.repeat(self.pol[None], len(e), axis=0), np.stack([e, 0 * e, -e], axis=1).astype(np.float32)

FENS = ["rnb1kbnr/ppp1pppp/8/3q4/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 3",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 0 8",
        "8/5pk1/3r2p1/7p/2R4P/5PP1/5K2/8 w - - 0 40"]
clock = Clock()
S.time = SimpleNamespace(monotonic=clock, perf_counter=clock)
T.time = SimpleNamespace(monotonic=clock)
cfg = GumbelConfig(simulations=512, add_noise=False, temperature=0., input_history_encoding="lc0_root",
                   input_extra_features="v2_threats", policy_encoding="lc0_1858", **PLAY_SEARCH_DEFAULTS)
print("device | budget | sims | unused ms | late share, max ms | <63 last | chunks", flush=True)
for name, call, row, sd, slow, stall in (("steady", 1., .2, .05, 1., 0.), ("noisy", 1., .2, .2, 1., 0.),
                                         ("twice as slow since", 1., .2, .1, 2., 0.), ("stalls", 1., .2, .1, 1., .002)):
    for budget in (300, 1000, 2000):
        ev = Slow(clock, call, row, sd, np.random.default_rng(3))
        w = S.SearchWorker(ev, device="cpu", gumbel_cfg=cfg, chunk_sims=512)
        w._net_history_can_be_filled = lambda: False
        w.calibrate_chunk_model()
        ev.slow, ev.stall = slow, stall
        end, sims, last, n = [], [], [], []
        real = w._run_one_chunk
        def spy(chunk, *a, **k):
            seq.append(int(chunk)); return real(chunk, *a, **k)
        w._run_one_chunk = spy
        for i in range(int(os.environ.get("MOVES", "8"))):
            seq = []
            w.reset_tree()
            t0 = clock.now
            r = w.run(from_fen(FENS[i % 4]), stop_event=threading.Event(), deadline=T.Deadline(budget, now=t0),
                      max_nodes=None, optimum_ms=None, fixed_time_margin=True)
            end.append((clock.now - t0) * 1000. - budget); sims.append(r.nodes); last.append(seq[-1]); n.append(len(seq))
        e = np.array(end)
        print(f"{name:20s} | {budget:5d} | {np.mean(sims):6.0f} | {np.mean(np.maximum(-e, 0)):6.1f} | {np.mean(e > 0):4.0%} {max(e.max(), 0):5.1f} | {np.mean(np.array(last) < 63):4.0%} | {np.mean(n):4.1f} | {seq}", flush=True)
import time
print("cpu s", round(time.process_time(), 1))
