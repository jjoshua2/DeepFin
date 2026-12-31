"""How long the second repair stays switched off after one stalled minimal chunk."""
import re, sys
src = open(sys.argv[0].replace("latch.py", "timing.py")).read().split("\nt0 = time.process_time()")[0]
exec(compile(src, "timing.py", "exec"))
def run(budget, stall, moves=60):
    r = np.random.default_rng(3); w = bare(new); out = []
    def feed(n, ms): w._record_batch_ms(ms); w._note_chunk_overrun(n, ms); w._note_chunk_time(n, ms)
    dev = lambda n: float((8 + n / 17) * np.exp(r.normal(0, .05)))
    for n in (2048, 128, 32, 64, 16): feed(n, dev(n))
    done = False
    for k in range(moves):
        w._reset_batch_timing(); c, total = Clock(budget), 0
        while True:
            n = w._time_capped_chunk(2048, c, total); ms = dev(n)
            if stall and k >= 5 and n < 63 and not done: ms += stall; done = True; hit = k
            c.t += ms; feed(n, ms); total += n
            if c.t >= budget or c.remaining_ms() < w._timed_stop_margin_ms(int(.7 * budget), budget, c, total, fixed_time=False): break
        out.append(round(budget - c.t))
    return (hit if done else None), out
for budget in (1000, 2000, 3000, 7000):
    for stall in (0, 40, 60, 100):
        hit, u = run(budget, stall); h = hit or 5
        print(budget, "ms move, one small chunk stalls", stall, "ms at move", hit, "| unused before", round(np.mean(u[:h])), "after", round(np.mean(u[h + 1:])), "| last moves", u[-8:])
