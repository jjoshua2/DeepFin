"""A reviewer's check for #2263: the same tail in the engine's other modes, main against the branch."""
import importlib.util, io, os, sys, threading, time
from types import SimpleNamespace
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS, GumbelConfig
from chess_anti_engine.position import from_fen
from chess_anti_engine.uci import engine as E, search as new
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_narrow_last_chunk import FREE_QUEEN, SlowMaterialEvaluator, VirtualClock
loader = importlib.machinery.SourceFileLoader("chess_anti_engine.uci.search_of_main", sys.argv[1])
old = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
sys.modules[loader.name] = old
loader.exec_module(old)

import numpy as np
from chess_anti_engine.moves import COMPACT_TO_FULL_POLICY

class Pool(SlowMaterialEvaluator):
    """The same net behind the interface of the pools."""
    n_slots = 2
    def __init__(self):
        super().__init__(VirtualClock())
        self.bufs = [np.zeros((512, 175, 8, 8), dtype=np.float32) for _ in range(2)]
    def get_input_buffer(self, bsz, slot=0):
        return self.bufs[slot][:bsz]
    def evaluate_encoded(self, x, relations=None):
        small, wdl = super().evaluate_encoded(x)
        full = np.full((len(small), 4672), -1e9, dtype=np.float32)
        full[:, np.asarray(COMPACT_TO_FULL_POLICY)] = small
        return full, wdl
    def evaluate_inplace_async(self, bsz, *, slot=0, relations=None):
        return (*self.evaluate_encoded(self.bufs[slot][:bsz].copy()), None)

def worker(module, chunk=512, net=None):
    cfg = GumbelConfig(simulations=chunk, add_noise=False, temperature=0.0, input_history_encoding="lc0_root",
                       input_extra_features="v2_threats", policy_encoding="lc0_1858", **PLAY_SEARCH_DEFAULTS)
    w = module.SearchWorker(net or SlowMaterialEvaluator(VirtualClock()), device="cpu", gumbel_cfg=cfg, chunk_sims=chunk)
    w._net_history_can_be_filled = lambda: False
    return w

def rows(w):
    seen, real = [], w._run_one_chunk
    def run(c, *a, **k):
        out = real(c, *a, **k); seen.append((int(c), w._last_gumbel_action_idx)); return out
    w._run_one_chunk = run
    return seen

def wait(out, n):
    t = time.monotonic()
    while out.getvalue().count("bestmove") < n and time.monotonic() < t + 60:
        time.sleep(0.01)

for name, module in (("main", old), ("branch", new)):
    # root-parallel mode, two groups
    for tail in (0, 1, 16):
        w = worker(module, 64, Pool())
        w.install_root_parallel_gumbel([Pool(), Pool()], gather=8, as_factories=False)
        seen = rows(w)
        r = w.run(from_fen(FREE_QUEEN), stop_event=threading.Event(), deadline=Deadline(None), max_nodes=6400 + tail)
        print(name, "root-parallel, nodes", 6400 + tail, r.bestmove_uci, r.score_cp, r.nodes, seen, flush=True)
        w.close()
    # one-card PUCT
    w = worker(module, 512, Pool())
    try:
        w.set_use_pucv(True, gather=32)
        seen = rows(w)
        r = w.run(from_fen(FREE_QUEEN), stop_event=threading.Event(), deadline=Deadline(None), max_nodes=1025)
        print(name, "one-card PUCT, nodes 1025", r.bestmove_uci, r.score_cp, r.nodes, seen, flush=True)
    except Exception as exc:
        print(name, "PUCT not run:", type(exc).__name__, exc)
    # the whole engine, by its commands
    out = io.StringIO()
    E.sys = SimpleNamespace(stdout=out, stderr=sys.stderr)
    w = worker(module, 2048)
    eng = E.Engine(w, options=E.EngineOptions())
    for cmd in ("go nodes 2048", "go nodes 2049", "go nodes 2064", "go nodes 2049 searchmoves f1b5 c3d5 e2e4 d2d4 g1f3 a2a3",
                "go nodes 2049 searchmoves f1b5 c3d5 e2e3 d2d4 g1f3 a2a3 b2b3", "go infinite", "go ponder nodes 2049"):
        out.truncate(0); out.seek(0)
        eng.dispatch(parse_command("ucinewgame")); eng._wait_for_search()
        eng.dispatch(parse_command("position fen " + FREE_QUEEN))
        eng.dispatch(parse_command(cmd))
        if "infinite" in cmd or "ponder" in cmd:
            time.sleep(1.0); eng.dispatch(parse_command("stop"))
        wait(out, 1); eng._wait_for_search()
        lines = [x for x in out.getvalue().splitlines() if x.startswith(("info depth", "bestmove"))]
        print(name, cmd, "->", lines[-1], "|", lines[-2][:110] if len(lines) > 1 else "", flush=True)
    eng.close(); w.close()
