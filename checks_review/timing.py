"""A reviewer's check for #2263: how much time a move leaves over and how late it ends, main against the branch.

The engine's own sizing functions on a made-up device; harsher devices than the author's. Both arms get the same
sequence of random numbers. Usage: timing.py <main's search.py> <moves a cell>
"""
from __future__ import annotations

import collections
import importlib.util
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

from chess_anti_engine.uci import search as new  # noqa: E402

loader = importlib.machinery.SourceFileLoader("chess_anti_engine.uci.search_of_main", sys.argv[1])
spec = importlib.util.spec_from_loader(loader.name, loader)
assert spec is not None
old = importlib.util.module_from_spec(spec)
sys.modules[loader.name] = old
loader.exec_module(old)


class Clock:
    def __init__(self, ms):
        self.ms, self.t = float(ms), 0.0

    def elapsed_ms(self):
        return int(self.t)

    def remaining_ms(self):
        return max(0, int(self.ms - self.t))


def bare(module):
    w = object.__new__(module.SearchWorker)
    w._chunk_sims, w._rpg_pool, w._batch_margin_sigmas = 2048, None, 2.0
    w._recent_min_chunks = collections.deque(maxlen=3)
    w._reset_batch_timing()
    return w


def steady(r, n, k):
    return (8 + n / 17) * np.exp(r.normal(0, 0.05))


def cheap(r, n, k):
    return (3 + n / 17) * np.exp(r.normal(0, 0.1))


def small_stalls(r, n, k):
    return (8 + n / 17) * np.exp(r.normal(0, 0.05)) + (20 if r.random() < 0.05 else 0)


def big_stalls(r, n, k):
    return (8 + n / 17) * np.exp(r.normal(0, 0.05)) + (150 if r.random() < 0.003 else 0)


def bursts(r, n, k):  # every 40 moves ten moves on a machine three times as slow
    f = 3.0 if k % 50 >= 40 else 1.0
    return f * (8 + n / 17) * np.exp(r.normal(0, 0.05))


def dear_calls(r, n, k):  # the fixed cost jumps to 40 ms after 30 moves, the rate stays
    return ((40 if k >= 30 else 8) + n / 17) * np.exp(r.normal(0, 0.05))


def heavy(r, n, k):
    return (8 + n / 17) * (1 + 0.05 * abs(r.standard_t(2)))


DEVICES = [steady, cheap, small_stalls, big_stalls, bursts, dear_calls, heavy]
BUDGETS = (150, 300, 500, 1000, 3000)


def play(module, device, budget, moves):
    r = np.random.default_rng(5)
    w = bare(module)

    def feed(n, ms):
        w._record_batch_ms(ms)
        w._note_chunk_overrun(n, ms)
        w._note_chunk_time(n, ms)

    for n in (2048, 128, 32, 64, 16):
        feed(n, device(r, n, 0))
    ends, last = [], []
    for k in range(moves):
        w._reset_batch_timing()
        c, total = Clock(budget), 0
        while True:
            n = w._time_capped_chunk(2048, c, total)
            ms = float(device(r, n, k))
            c.t += ms
            feed(n, ms)
            total += n
            if c.t >= budget or c.remaining_ms() < w._timed_stop_margin_ms(int(0.7 * budget), budget, c, total,
                                                                           fixed_time=False):
                break
        ends.append(c.t - budget)
        last.append(n)
    e = np.array(ends)
    return np.mean(np.maximum(-e, 0)), np.mean(e > 25), max(0.0, e.max()), np.mean(np.array(last) < 63)


t0 = time.process_time()
moves = int(sys.argv[2])
print("device | budget | unused ms main -> branch | over 25 ms late main -> branch | latest ms main -> branch | last chunk < 63")
for d in DEVICES:
    for b in BUDGETS:
        o, n = play(old, d, b, moves), play(new, d, b, moves)
        print(f"{d.__name__:13s} | {b:4d} | {o[0]:5.0f} -> {n[0]:4.0f} | {o[1]:6.2%} -> {n[1]:6.2%} | {o[2]:4.0f} -> {n[2]:4.0f} | "
              f"{o[3]:4.0%} -> {n[3]:4.0%}", flush=True)
print("cpu s", round(time.process_time() - t0, 1))
