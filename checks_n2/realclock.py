"""A real engine in real time with a slow stand-in net: when does each answer come? One arm (this tree's search.py)."""
import os, sys, threading, time
from types import SimpleNamespace
import chess
import numpy as np
from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS, GumbelConfig
from chess_anti_engine.uci import engine as E
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_narrow_last_chunk import SlowMaterialEvaluator, VirtualClock


class Real(SlowMaterialEvaluator):
    """Sleeps the device time; one call in 400 stalls for another 40 ms."""
    def evaluate_encoded(self, x, relations=None):
        before = self.clock.now
        out = super().evaluate_encoded(x, relations)
        time.sleep(self.clock.now - before + (0.04 if self.rng.random() < 0.0025 else 0.0))
        return out


class Out:
    def __init__(self):
        self.lines, self.cond = [], threading.Condition()
    def write(self, s):
        now = time.monotonic()
        with self.cond:
            self.lines.extend((now, x) for x in s.splitlines() if x)
            self.cond.notify_all()
        return len(s)
    def flush(self): pass
    def best(self, n):
        with self.cond:
            assert self.cond.wait_for(lambda: sum(x.startswith("bestmove ") for _, x in self.lines) >= n, 30)
            return [(t, x.split()[1]) for t, x in self.lines if x.startswith("bestmove ")][n - 1]


out = Out()
E.sys = SimpleNamespace(stdout=out, stderr=sys.stderr)
ev = Real(VirtualClock(), call_ms=1.0, row_ms=0.2, noise=0.1)
cfg = GumbelConfig(simulations=512, add_noise=False, temperature=0.0, input_history_encoding="lc0_root",
                   input_extra_features="v2_threats", policy_encoding="lc0_1858", **PLAY_SEARCH_DEFAULTS)
w = SearchWorker(ev, device="cpu", gumbel_cfg=cfg, chunk_sims=512)
w._net_history_can_be_filled = lambda: False
eng = E.Engine(w, options=E.EngineOptions())
eng.warmup_search()
n = 0
nodes = []
real_run = w.run
def run(*a, **k):
    r = real_run(*a, **k); nodes.append(r.nodes); return r
w.run = run


def go(moves, cmd):
    global n
    n += 1
    t0 = time.monotonic()
    eng.dispatch(parse_command("position startpos" + (" moves " + " ".join(moves) if moves else "")))
    eng.dispatch(parse_command(cmd))
    t, mv = out.best(n)
    eng._wait_for_search()
    return (t - t0) * 1000.0, mv


rng = np.random.default_rng(0)
def reply(b):
    mv = list(b.legal_moves)[int(rng.integers(b.legal_moves.count()))]
    b.push(mv)

for ms, games in ((500, 40), (1000, 25), (2000, 12)):
    took = []; b = chess.Board(); nodes.clear()
    for _ in range(games):
        if b.is_game_over() or b.fullmove_number > 12: b = chess.Board()
        dt, mv = go([m.uci() for m in b.move_stack], f"go movetime {ms}")
        took.append(dt); b.push_uci(mv)
        if not b.is_game_over(): reply(b)
    a = np.array(took)
    print(f"movetime {ms}: {games} answers, mean {a.mean():.0f} ms, latest {a.max():.0f} ms, after the limit {int((a > ms).sum())}, "
          f"simulations a move {np.mean(nodes):.0f}, watchdog answers so far {eng._watchdog_fires}", flush=True)
for base, inc in ((6000, 0), (4000, 100)):
    clock, low, moves, longest, b = float(base), float(base), 0, 0.0, chess.Board(); nodes.clear()
    while moves < 70:
        if b.is_game_over(): b = chess.Board()
        dt, mv = go([m.uci() for m in b.move_stack], f"go wtime {int(clock)} btime {int(clock)} winc {inc} binc {inc}")
        clock -= dt; low = min(low, clock); moves += 1; longest = max(longest, dt)
        if clock <= 0: break
        clock += inc
        b.push_uci(mv)
        if not b.is_game_over(): reply(b)
        if b.fullmove_number > 60: b = chess.Board()
    print(f"clock {base}+{inc}: {moves} moves, lowest clock {low:.0f} ms, {'LOST ON TIME' if low <= 0 else 'never out of time'}, "
          f"longest move {longest:.0f} ms, simulations {sum(nodes)}, watchdog answers so far {eng._watchdog_fires}", flush=True)
eng.close(); w.close()
