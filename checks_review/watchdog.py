"""A reviewer's check for #2263: the small chunk at the end of a move hangs for 300 ms. Does the answer still come in time,
and is it the wide chunk's move? The whole engine in real time; the net sleeps its device time."""
import re, sys, threading, time
from types import SimpleNamespace
src = open(sys.argv[0].replace("watchdog.py", "modes.py")).read().split("def wait(out, n):")[0]
exec(compile(src, "modes.py", "exec"))

class Real(SlowMaterialEvaluator):
    hang = False
    def evaluate_encoded(self, x, relations=None):
        t = self.clock.now
        out = super().evaluate_encoded(x, relations)
        time.sleep(self.clock.now - t + (0.3 if self.hang else 0.0)); self.hang = False
        return out

class Out:
    def __init__(self): self.t, self.move, self.text, self.ev = None, None, "", threading.Event()
    def write(self, s):
        self.text += s
        m = re.search(r"^bestmove (\S+)", s, re.M)
        if m: self.t, self.move = time.monotonic(), m[1]; self.ev.set()
        return len(s)
    def flush(self): pass

for name, module in (("main", old), ("branch", new)):
    net = Real(VirtualClock(), call_ms=1.0, row_ms=0.2, noise=0.05)
    w = worker(module, 512, net); seen = []
    real = w._run_one_chunk
    def run(c, *a, **k):
        if armed and c < 63 and seen: net.hang = True
        out = real(c, *a, **k); seen.append((int(c), w._last_gumbel_action_idx)); return out
    armed = False
    w._run_one_chunk = run
    eng = E.Engine(w, options=E.EngineOptions()); E.sys = SimpleNamespace(stdout=Out(), stderr=sys.stderr); eng.warmup_search()
    armed = True
    for cmd, limit in [(f"go movetime {ms}", ms) for ms in (400, 550, 700, 850, 1000, 1500)] + [("go wtime 9000 btime 9000", 9000)]:
        o = Out(); E.sys = SimpleNamespace(stdout=o, stderr=sys.stderr); seen.clear()
        eng.dispatch(parse_command("ucinewgame")); eng.dispatch(parse_command("position fen " + FREE_QUEEN))
        t0 = time.monotonic(); eng.dispatch(parse_command(cmd)); o.ev.wait(20); time.sleep(0.4); eng._wait_for_search()
        print(f"{name:6s} {cmd:26s} answer {o.move} after {1000 * (o.t - t0):5.0f} ms of {limit}", "LATE" if 1000 * (o.t - t0) > limit else "in time",
              "| chunks", [c for c, _ in seen], "| hung" if any(c < 63 for c, _ in seen[1:]) else "", "| watchdog answers", eng._watchdog_fires, flush=True)
    eng.close(); w.close()
