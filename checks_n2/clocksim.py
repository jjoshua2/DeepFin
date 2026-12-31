"""Unused and exceeded time of a timed move: the engine's own sizing functions on a made-up clock.

A chunk of n simulations costs (fixed + n / rate) * noise, with rare stalls and with a fixed cost and a speed that may
have changed since the start-up calibration. Prints one row a cell. No net, no card.
Usage: N2_TREE=<worktree> clocksim.py
"""
import collections
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["N2_TREE"])
import numpy as np  # noqa: E402

from chess_anti_engine.uci.search import SearchWorker  # noqa: E402

MOVES = int(os.environ.get("MOVES", "100"))


class Clock:
    def __init__(self, ms):
        self.ms, self.t = float(ms), 0.0

    def elapsed_ms(self):
        return int(self.t)

    def remaining_ms(self):
        return max(0, int(self.ms - self.t))

    def expired(self):
        return self.t >= self.ms


def worker():
    w = object.__new__(SearchWorker)
    w._chunk_sims, w._rpg_pool, w._pucv, w._pucv_pool, w._evaluator = 2048, None, None, None, None
    w._batch_margin_sigmas = 2.0
    w._chunk_rate_topology = lambda: ("x",)
    w._recent_min_chunks = collections.deque(maxlen=3)
    w._reset_batch_timing()
    return w


CELLS = [  # name, fixed, rate, noise, stall share, stall ms, fixed cost and slowness after calibration
    ("card", 3, 17.0, .05, 0, 0, 1, 1), ("card", 3, 17.0, .15, 0, 0, 1, 1), ("card", 8, 17.0, .05, 0, 0, 1, 1),
    ("card", 8, 17.0, .15, 0, 0, 1, 1), ("card", 20, 17.0, .10, 0, 0, 1, 1), ("slow card", 8, 6.0, .10, 0, 0, 1, 1),
    ("stalls 1 % of 50 ms", 8, 17.0, .10, .01, 50, 1, 1), ("fixed cost doubled since", 8, 17.0, .10, 0, 0, 2, 1),
    ("fixed cost x3 since", 8, 17.0, .10, 0, 0, 3, 1), ("all twice as slow since", 8, 17.0, .10, 0, 0, 2, 2),
]


def main():
    rng = np.random.default_rng(0)
    print("cell | fixed rate noise | budget | sims a move | unused ms mean | ends after the deadline: share, p99 ms, max ms"
          " | last chunk < 63 | chunks a move", flush=True)
    for name, fixed, rate, sd, p_stall, stall, fx, sx in CELLS:
        for budget in (150, 300, 500, 1000, 2000):
            w = worker()

            def cost(n, late=True, fixed=fixed, rate=rate, sd=sd, p_stall=p_stall, stall=stall, fx=fx, sx=sx):
                f, r = (fixed * fx, rate / sx) if late else (fixed, rate)
                return (f + n / r) * float(np.exp(rng.normal(0, sd))) + (stall if rng.random() < p_stall else 0.0)

            for n in (2048, 128, 32, 64, 16):
                dt = cost(n, late=False)
                w._note_chunk_overrun(n, dt)
                w._note_chunk_time(n, dt)
            last, nch, end, sims = [], [], [], []
            for _ in range(MOVES):
                w._reset_batch_timing()
                c, total, chunks = Clock(budget), 0, []
                while True:
                    n = w._time_capped_chunk(2048, c, total)
                    dt = cost(n)
                    c.t += dt
                    w._record_batch_ms(dt)
                    w._note_chunk_overrun(n, dt)
                    w._note_chunk_time(n, dt)
                    total += n
                    chunks.append(n)
                    m = w._timed_stop_margin_ms(int(budget * .7), budget, c, total, fixed_time=False)
                    if c.expired() or c.remaining_ms() < m:
                        break
                last.append(chunks[-1])
                nch.append(len(chunks))
                end.append(c.t - budget)
                sims.append(total)
            e, a = np.array(end), np.array(last)
            late = np.maximum(e, 0)
            print(f"{name:26s} | {fixed:2d} {rate:4.1f} {sd:.2f} | {budget:5d} | {np.mean(sims):8.0f} | {np.mean(np.maximum(-e, 0)):6.1f}"
                  f" | {np.mean(e > 0):6.1%} {np.percentile(late, 99):6.1f} {late.max():6.1f}; over 25 ms {np.mean(late > 25):6.2%} | {np.mean(a < 63):5.0%} | {np.mean(nch):5.1f}",
                  flush=True)


main()
