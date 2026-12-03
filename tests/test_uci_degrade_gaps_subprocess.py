"""End-to-end: the real ``deepfin`` entry point under injected device faults.

A driver script runs ``chess_anti_engine.uci.__main__.main()`` on a tiny
random-weight checkpoint with CPU "devices" (``--devices cpu,cpu``,
``--no-compile``). It swaps ``DirectGPUEvaluator`` for a subclass that turns
one device bad, chosen by the thread that builds it (pool workers are
``pucv-gpu-<k>`` / ``rpg-group-<k>``; routing-chain devices are numbered in
build order). Faults:

- ``raise``: every device call raises (CUDA error) once armed;
- ``stall``: the call never returns -- ``STALL_KIND=spin`` spins in torch
  (the shape that used to abort interpreter finalization at ``quit``, rc 134),
  ``STALL_KIND=block`` blocks without the GIL (the closer model of a CUDA
  hang);
- ``startup``: the device's first call (its warm-up) never returns. The
  devices NOT under fault are then exempt from the startup clock (see
  ``_install_startup_exemption``): only the hung device can trip the
  short ``--device-startup-timeout``, so a healthy device whose warm-up is
  slow on a loaded host is not dropped with it.

A mid-search fault is ARMED by the first ``go`` (so the warm-up is clean).
Every ``go`` must get exactly one legal ``bestmove`` (inside ``searchmoves``
when given), and ``quit`` must exit 0 -- never 134 / -11.
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import chess
import pytest
import torch

from chess_anti_engine.model import ModelConfig, build_model
from tests._child_env import gpu_free_env

def _fault_target(mode: str, where: str, role: str, chain_role: str) -> bool:
    """Whether the driver turns this evaluator bad (its source is pasted into
    ``_DRIVER``). ``FAULT_MODE=none`` injects nothing, and an empty
    ``FAULT_WHERE`` names no target: pool/RPG evaluators have an empty chain
    role, which an unfiltered ``"".split(",") == [""]`` used to match."""
    if mode == "none":
        return False
    targets = {t for t in where.split(",") if t}
    return (role in targets or chain_role in targets
            or ("all-pool" in targets and role.startswith(("pool:", "rpg:"))))


def _install_startup_exemption(module, pool_class_name, kind, base_context, mode, where, fault_target):
    """Exempt every HEALTHY worker's StartupContext from the startup clock, identified
    by the worker's INDEX, never by its label (its source is pasted into ``_DRIVER``).

    A pool creates one context per worker, in index order, inside its __init__ and
    before any worker runs, and the clock starts at creation. So the index is the
    creation order within one pool construction: a counter reset by each
    ``pool_class.__init__``. (#1649 review LOW: parsing ``name#k`` out of the label
    worked only while device names repeat, e.g. cpu,cpu; unique labels like
    cuda:0,cuda:1 carry no ``#k`` and exempted nothing.)"""
    import threading

    state = threading.local()

    class ExemptingStartupContext(base_context):  # pyright: ignore[reportUntypedBaseClass] - the module's own class, passed in
        def __init__(self, label):
            super().__init__(label)
            index = getattr(state, "next", None)
            if index is None:
                return  # not created by a pool construction
            state.next = index + 1
            if mode == "startup" and not fault_target(mode, where, f"{kind}:{index}", ""):
                self.idle_for = lambda now=None: 0.0

    pool_class = getattr(module, pool_class_name)
    real_init = pool_class.__init__

    def counting_init(self, *args, **kwargs):
        state.next = 0
        try:
            real_init(self, *args, **kwargs)
        finally:
            state.next = None

    pool_class.__init__ = counting_init
    module.StartupContext = ExemptingStartupContext


_DRIVER = inspect.getsource(_fault_target) + inspect.getsource(_install_startup_exemption) + r'''
import os, sys, threading
import torch
from chess_anti_engine.uci import __main__ as uci_main
from chess_anti_engine.uci import engine as engine_mod
from chess_anti_engine.uci import device_guard, multi_gpu_pucv_pool, root_parallel_gumbel, startup_progress
from chess_anti_engine.uci.protocol import CmdGo

torch.set_num_threads(1)
MODE = os.environ["FAULT_MODE"]          # raise | stall | startup | none
WHERE = os.environ.get("FAULT_WHERE", "")  # comma list: pool:1, rpg:1, chain:1, primary, all-pool
AFTER = int(os.environ.get("FAULT_AFTER", "2"))
STALL_KIND = os.environ.get("STALL_KIND", "spin")  # spin (holds the GIL in torch) | block (GIL-free)
if os.environ.get("BUILDER_GRACE"):
    startup_progress.BUILDER_TIMEOUT_GRACE_S = float(os.environ["BUILDER_GRACE"])
ARMED = threading.Event()
if MODE == "startup":
    ARMED.set()
_orig_dispatch = engine_mod.Engine.dispatch
def dispatch(self, cmd):
    if isinstance(cmd, CmdGo):
        ARMED.set()
    return _orig_dispatch(self, cmd)
engine_mod.Engine.dispatch = dispatch

_chain_count = [0]
_lock = threading.Lock()
Real = uci_main.DirectGPUEvaluator

def _role():
    name = threading.current_thread().name
    for prefix in ("pucv-gpu-", "rpg-group-"):
        if name.startswith(prefix):
            return f"{'pool' if prefix == 'pucv-gpu-' else 'rpg'}:{name[len(prefix):]}"
    return "build"

class Faulty(Real):
    def __init__(self, *a, **k):
        role = _role()
        if role == "build":
            with _lock:
                idx = _chain_count[0]
                _chain_count[0] += 1
            role = "primary" if idx == 0 else "build"
            chain_role = f"chain:{idx}"
        else:
            chain_role = ""
        bad = _fault_target(MODE, WHERE, role, chain_role)
        if MODE == "startup" and not bad:
            _exempt_from_the_startup_clock(self)
        super().__init__(*a, **k)
        self._chain_role = chain_role
        self._bad = bad
        self._calls = 0
        if self._bad:
            for name in dir(Real):
                if name.startswith("evaluate"):
                    setattr(self, name, self._gate(getattr(self, name)))

    def _gate(self, fn):
        def gated(*a, **k):
            if ARMED.is_set():
                self._calls += 1
                if self._calls > (0 if MODE == "startup" else AFTER):
                    if MODE == "raise":
                        raise RuntimeError("CUDA error: device lost (injected)")
                    if STALL_KIND == "block":
                        threading.Event().wait()  # GIL-free: the closer model of a CUDA hang
                    t = torch.ones(64, 64)
                    while True:
                        t = torch.mm(t, t).clamp_(-1.0, 1.0)
            return fn(*a, **k)
        return gated

# Regression hook (#1649 review): a healthy pool/RPG worker that spends longer than
# the startup timeout after its clock started and BEFORE its evaluator exists (the
# factory's own work on a loaded host). An exemption installed at construction, or
# after it, is too late for this; one attached when the context is created is not.
_SLOW_HEALTHY_INIT_S = float(os.environ.get("SLOW_HEALTHY_INIT", "0"))
if _SLOW_HEALTHY_INIT_S:
    import contextlib
    def _slow_before_construction(module):
        real = module.startup_context
        @contextlib.contextmanager
        def slow(ctx):
            with real(ctx) as entered:
                role = _role()
                if role != "build" and not _fault_target(MODE, WHERE, role, ""):
                    import time as _time
                    _time.sleep(_SLOW_HEALTHY_INIT_S)
                yield entered
        module.startup_context = slow
    _slow_before_construction(multi_gpu_pucv_pool)
    _slow_before_construction(root_parallel_gumbel)

# A startup-fault test is about the HUNG device: its timeout must fire and the
# engine must go on without it. A healthy device on a loaded CI host can also go
# 3 s without progress, which dropped it too and failed the test with nothing
# hung. Healthy devices therefore leave the wall clock; the hung device keeps the
# production path untouched.
#
# Pool / RPG: each worker's StartupContext starts its clock when the pool CREATES
# it, before the worker thread runs or its factory builds the evaluator (#1649
# review: exempting at construction was seconds too late). So the exemption is
# attached at creation, by worker index (see _install_startup_exemption).
_install_startup_exemption(multi_gpu_pucv_pool, "MultiGpuPucvPool", "pool", startup_progress.StartupContext,
                           MODE, WHERE, _fault_target)
_install_startup_exemption(root_parallel_gumbel, "RootParallelGumbelPool", "rpg", startup_progress.StartupContext,
                           MODE, WHERE, _fault_target)

def _exempt_from_the_startup_clock(evaluator):
    """Routing chain: no per-call startup limit for a healthy device (its calls
    come after construction, so registering it here is in time)."""
    _EXEMPT.add(id(evaluator))

_EXEMPT = set()
_orig_limit_s = device_guard.DegradingMultiGPUDispatcher._limit_s
def _limit_s(self, idx):
    if not self._armed and id(self._evals[idx]) in _EXEMPT:
        return None  # no startup wall clock for a healthy chain device
    return _orig_limit_s(self, idx)
device_guard.DegradingMultiGPUDispatcher._limit_s = _limit_s

uci_main.DirectGPUEvaluator = Faulty
sys.argv = ["deepfin", *sys.argv[1:]]
sys.exit(uci_main.main())
'''


def _tiny_checkpoint(tmp_path: Path) -> Path:
    ckpt_dir = tmp_path / "checkpoint_000001"
    ckpt_dir.mkdir()
    torch.manual_seed(0)
    model = build_model(ModelConfig(kind="tiny"))
    torch.save({"model": model.state_dict(), "step": 0}, ckpt_dir / "trainer.pt")
    (tmp_path / "params.json").write_text(
        json.dumps({"model": "tiny", "input_extra_features": "v2_threats"}), encoding="utf-8",
    )
    return ckpt_dir


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory) -> Path:
    return _tiny_checkpoint(tmp_path_factory.mktemp("degrade_ckpt"))


class _Session:
    def __init__(self, ckpt: Path, tmp_path: Path, args: list[str], env: dict[str, str]) -> None:
        driver = tmp_path / "driver.py"
        driver.write_text(_DRIVER)
        full_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1",
                        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", **env)
        repo = str(Path(__file__).resolve().parents[1])
        full_env["PYTHONPATH"] = repo + os.pathsep + full_env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(driver), "--checkpoint", str(ckpt), "--no-compile",
             "--chunk-sims", "64", *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=gpu_free_env(full_env), cwd=str(tmp_path), bufsize=1,
        )
        self.lines: list[str] = []
        import queue
        import threading
        self._q: queue.Queue[str | None] = queue.Queue()

        def pump() -> None:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self._q.put(line.rstrip("\n"))
            self._q.put(None)

        threading.Thread(target=pump, daemon=True).start()

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, pred, timeout: float) -> list[str]:
        import queue
        got: list[str] = []
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise AssertionError("timed out; transcript:\n" + "\n".join(self.lines[-60:]))
            try:
                line = self._q.get(timeout=min(left, 0.5))
            except queue.Empty:
                continue
            if line is None:
                raise AssertionError("engine exited; transcript:\n" + "\n".join(self.lines[-60:]))
            self.lines.append(line)
            got.append(line)
            if pred(line):
                return got

    def ready(self, timeout: float = 120.0) -> list[str]:
        self.send("uci")
        self.read_until(lambda ln: ln == "uciok", timeout)
        self.send("isready")
        return self.read_until(lambda ln: ln == "readyok", timeout)

    def go(self, position: str, go: str, *, stop_after: float | None = None,
           timeout: float = 60.0) -> tuple[str, list[str]]:
        self.send(position)
        self.send(go)
        if stop_after is not None:
            time.sleep(stop_after)
            self.send("stop")
        got = self.read_until(lambda ln: ln.startswith("bestmove"), timeout)
        return got[-1].split()[1], got

    def quit(self, timeout: float = 60.0) -> tuple[int, str, str]:
        self.send("quit")
        rest = ""
        try:
            # ``communicate`` also reads stdout, racing the pump thread: keep
            # whatever it wins, or the quit line can vanish from the transcript.
            rest, err = self.proc.communicate(timeout=timeout)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.communicate()
        self.drain()
        self.lines.extend(ln for ln in (rest or "").splitlines() if ln)
        return int(self.proc.returncode), "\n".join(self.lines), err or ""

    def drain(self) -> None:
        """Move what the pump thread queued into ``lines`` (it owns stdout,
        so ``communicate`` never sees it). Call after the process exited."""
        import queue
        while True:
            try:
                line = self._q.get(timeout=2.0)
            except queue.Empty:
                break
            if line is None:
                break
            self.lines.append(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.communicate()


def _legal(position_moves: str, move: str, searchmoves: tuple[str, ...] = ()) -> None:
    board = chess.Board()
    for mv in position_moves.split():
        board.push_uci(mv)
    assert chess.Move.from_uci(move) in board.legal_moves, (position_moves, move)
    if searchmoves:
        assert move in searchmoves, (move, searchmoves)


# Each go variant: (go command, stop_after, searchmoves restriction).
_GOS = {
    "nodes": ("go nodes 600", None, ()),
    "movetime": ("go movetime 2500", None, ()),
    "lowclock": ("go wtime 2000 btime 2000", None, ()),
    "infinite": ("go infinite", 2.5, ()),
    "searchmoves": ("go movetime 2500 searchmoves a7a6 h7h6 g8f6", None, ("a7a6", "h7h6", "g8f6")),
}
# ``--vl-gather 32``: small batches, so both devices get work even on short
# searches (at the default 512 one worker can drain a whole low-clock budget).
_PATHS = {
    "pool": ["--devices", "cpu,cpu", "--vl-gather", "32"],
    "chain": ["--devices", "cpu,cpu", "--no-multi-gpu-pucv"],
    "rpg": ["--devices", "cpu,cpu", "--search-parallel", "gumbel", "--vl-gather", "32"],
}
_WHERE = {"pool": "pool:1", "chain": "chain:1", "rpg": "rpg:1"}


def _fault_env(mode: str, where: str) -> dict[str, str]:
    """``mode``: raise | stall (spinning in torch) | block (GIL-free stall)."""
    env = {"FAULT_MODE": "stall" if mode == "block" else mode, "FAULT_WHERE": where}
    if mode == "block":
        env["STALL_KIND"] = "block"
    return env


def _run_fault_session(ckpt: Path, tmp_path: Path, path: str, mode: str, go_kind: str,
                       where: str | None = None, after: int | None = None) -> None:
    env = _fault_env(mode, where or _WHERE[path])
    if after is not None:
        env["FAULT_AFTER"] = str(after)
    sess = _Session(ckpt, tmp_path, _PATHS[path], env)
    try:
        sess.ready()
        go, stop_after, restrict = _GOS[go_kind]
        move, _got = sess.go("position startpos moves e2e4", go, stop_after=stop_after)
        _legal("e2e4", move, restrict)
        # A second, clean go: searched on the survivors (never parked).
        move2, got2 = sess.go("position startpos moves e2e4 e7e5", "go nodes 300")
        _legal("e2e4 e7e5", move2)
        assert not any("parked" in ln or "search not started" in ln for ln in got2), got2
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert text.count("\nbestmove ") + text.startswith("bestmove ") == 2, text
    assert "WARNING multi-GPU DEGRADED" in text, text
    # After a device fault quit leaves without closing the evaluators or
    # finalizing the interpreter (``uci.wedge``), and says so.
    assert ("info string quit: a device failed this session" in text
            or "info string quit: a multi-GPU worker is still stuck" in text), text[-3000:]
    if mode == "raise":
        # Nothing is stuck after a raise: the workers parked, so quit names the
        # fault, never a stuck call (a parked worker is not a wedged one).
        assert "info string quit: a device failed this session" in text, text[-3000:]
        assert "still stuck" not in text, text[-3000:]
    assert "terminate called" not in err, err
    assert rc == 0, (rc, text[-3000:], err[-3000:])


@pytest.mark.parametrize("mode", ["raise", "stall"])
@pytest.mark.parametrize("go_kind", sorted(_GOS))
def test_pool_device_fault_under_every_go_kind(ckpt, tmp_path, mode, go_kind) -> None:
    _run_fault_session(ckpt, tmp_path, "pool", mode, go_kind)


@pytest.mark.parametrize("mode", ["raise", "stall", "block"])
@pytest.mark.parametrize("go_kind", ["nodes", "movetime", "infinite", "searchmoves"])
@pytest.mark.parametrize("path", ["chain", "rpg"])
def test_chain_and_rpg_device_fault(ckpt, tmp_path, path, mode, go_kind) -> None:
    _run_fault_session(ckpt, tmp_path, path, mode, go_kind)


@pytest.mark.parametrize("mode", ["raise", "stall", "block"])
@pytest.mark.parametrize("where", ["primary", "rpg:0,primary"])
def test_rpg_survives_losing_the_primary_or_gpu0(ckpt, tmp_path, where, mode) -> None:
    """Root-parallel Gumbel losing the primary evaluator, or devices[0] (its
    group AND the primary that shares it): searched moves continue on the
    surviving group, announced, and quit exits 0."""
    # after=0: the first armed call fails (the primary makes about one root
    # evaluation per go; its install-time warm call runs before arming).
    _run_fault_session(ckpt, tmp_path, "rpg", mode, "movetime", where=where, after=0)


@pytest.mark.parametrize("path", ["pool", "chain", "rpg"])
def test_rebuild_after_a_wedge_leaves_the_device_out(ckpt, tmp_path, path) -> None:
    """A device wedges mid-search, then ``setoption MaxBatch`` rebuilds the
    evaluators and pool: the wedged device is left out at once (no startup-
    timeout wait before readyok), the engine keeps searching, quit exits 0."""
    sess = _Session(ckpt, tmp_path, _PATHS[path], _fault_env("block", _WHERE[path]))
    try:
        sess.ready()
        move, _ = sess.go("position startpos moves e2e4", "go movetime 2500")
        _legal("e2e4", move)
        started = time.monotonic()
        sess.send("setoption name MaxBatch value 512")
        sess.send("isready")
        sess.read_until(lambda ln: ln == "readyok", 120)
        assert time.monotonic() - started < 60
        move2, got2 = sess.go("position startpos moves e2e4 e7e5", "go nodes 300")
        _legal("e2e4 e7e5", move2)
        assert not any("parked" in ln or "search not started" in ln for ln in got2), got2
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert "WARNING multi-GPU DEGRADED" in text, text
    assert "terminate called" not in err, err
    assert rc == 0, (rc, text[-3000:], err[-3000:])


@pytest.mark.parametrize("stall_kind", ["spin", "block"])
def test_rpg_device_hung_at_startup_exits_1(ckpt, tmp_path, stall_kind) -> None:
    """Root-parallel Gumbel needs every group: a group whose build hangs fails
    the start with exit 1 (documented), never an abort or a crash (-6/-11)."""
    sess = _Session(ckpt, tmp_path, [*_PATHS["rpg"], "--device-startup-timeout", "3"],
                    {"FAULT_MODE": "startup", "FAULT_WHERE": "rpg:1", "BUILDER_GRACE": "1",
                     "STALL_KIND": stall_kind})
    try:
        sess.send("uci")
        sess.send("isready")
        rc = sess.proc.wait(timeout=90)
        _out, err = sess.proc.communicate(timeout=10)
        sess.drain()
    finally:
        sess.close()
    text = "\n".join(sess.lines)
    assert rc == 1, (rc, text[-2000:], (err or "")[-3000:])
    assert "readyok" not in text
    assert "engine startup failed" in text, text[-2000:]
    assert "terminate called" not in (err or ""), err


@pytest.mark.parametrize("stall_kind", ["spin", "block"])
@pytest.mark.parametrize("path", ["pool", "chain"])
def test_a_device_hung_at_startup_is_dropped_and_the_engine_plays(ckpt, tmp_path, path,
                                                                  stall_kind) -> None:
    _hung_device_is_dropped_and_the_engine_plays(ckpt, tmp_path, path, stall_kind, {})


@pytest.mark.parametrize("stall_kind", ["spin", "block"])
def test_a_healthy_device_slow_to_construct_is_not_dropped_with_the_hung_one(ckpt, tmp_path,
                                                                            stall_kind) -> None:
    """#1649 review: the healthy device's exemption from the startup clock was
    installed at its construction, but the clock starts when the pool creates the
    worker's context, so a slow start before construction (a loaded host) still
    dropped it. Here the worker spends 5 s there, deterministically."""
    _hung_device_is_dropped_and_the_engine_plays(ckpt, tmp_path, "pool", stall_kind, {"SLOW_HEALTHY_INIT": "5"})


def _hung_device_is_dropped_and_the_engine_plays(ckpt, tmp_path, path, stall_kind, extra_env) -> None:
    sess = _Session(ckpt, tmp_path, [*_PATHS[path], "--device-startup-timeout", "3"],
                    {"FAULT_MODE": "startup", "FAULT_WHERE": _WHERE[path], "STALL_KIND": stall_kind, **extra_env})
    try:
        started = time.monotonic()
        before = sess.ready(timeout=90)
        assert time.monotonic() - started < 60
        assert any("DEGRADED" in ln and "at startup" in ln for ln in sess.lines), sess.lines
        assert any(ln.startswith("info string multi-GPU degraded: 1 of 2") for ln in before), before
        move, _ = sess.go("position startpos", "go nodes 300")
        _legal("", move)
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert "terminate called" not in err, err
    assert rc == 0, (rc, text[-2000:], err[-2000:])


@pytest.mark.parametrize(("args", "where"), [
    (["--devices", "cpu,cpu"], "all-pool"),     # every pool device hangs
    (["--device", "cpu"], "primary"),           # the only device hangs (builder watchdog)
])
def test_no_device_coming_up_fails_loudly_not_a_hang(ckpt, tmp_path, args, where) -> None:
    sess = _Session(ckpt, tmp_path, [*args, "--device-startup-timeout", "2"],
                    {"FAULT_MODE": "startup", "FAULT_WHERE": where, "BUILDER_GRACE": "1"})
    try:
        started = time.monotonic()
        sess.send("uci")
        sess.send("isready")
        rc = sess.proc.wait(timeout=90)
        took = time.monotonic() - started
        _out, err = sess.proc.communicate(timeout=10)
        sess.drain()
    finally:
        sess.close()
    text = "\n".join(sess.lines)
    assert rc == 1, (rc, text[-2000:], (err or "")[-2000:])
    assert took < 60
    assert "readyok" not in text
    assert "engine startup failed" in text, text[-2000:]
    assert "made no progress" in text, text[-2000:]
    assert "terminate called" not in (err or "")


def test_every_device_failing_mid_search_still_answers_each_go(ckpt, tmp_path) -> None:
    sess = _Session(ckpt, tmp_path, _PATHS["pool"],
                    {"FAULT_MODE": "raise", "FAULT_WHERE": "all-pool,primary", "FAULT_AFTER": "0"})
    try:
        sess.ready()
        for moves, go in ([("e2e4", "go movetime 800"), ("e2e4 e7e5", "go nodes 200"),
                                         ("e2e4 e7e5 g1f3", "go wtime 2000 btime 2000")]):
            move, _ = sess.go(f"position startpos moves {moves}", go)
            _legal(moves, move)
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert text.count("bestmove ") == 3
    assert "bestmove_fallback_used" in text
    assert "terminate called" not in err
    assert rc == 0, (rc, text[-2000:], err[-2000:])


@pytest.mark.parametrize("mode", ["stall", "block"])
@pytest.mark.parametrize("path", ["pool", "chain", "rpg"])
def test_quit_during_a_stall_exits_zero(ckpt, tmp_path, path, mode) -> None:
    """`quit` while a dropped device's thread is still stuck (spinning in
    torch, or blocked GIL-free): exit 0 with the reason line, never the
    finalization abort (134) or a crash (-11)."""
    sess = _Session(ckpt, tmp_path, _PATHS[path], _fault_env(mode, _WHERE[path]))
    try:
        sess.ready()
        move, _ = sess.go("position startpos moves d2d4", "go movetime 2000")
        _legal("d2d4", move)
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert "terminate called" not in err, err
    assert rc == 0, (rc, text[-2000:], err[-2000:])
    assert "info string quit:" in text, text[-2000:]
    assert "exiting with status 0" in text, text[-2000:]


@pytest.mark.parametrize("path", ["pool", "chain", "rpg"])
def test_every_device_stalling_answers_from_the_fallback_and_quit_exits_1(ckpt, tmp_path, path) -> None:
    """Every device (and the primary) stops answering: the deadline watchdog
    answers the move from the fallback, and ``quit`` -- after the device
    fault it exits without closing the evaluators -- still reports the search
    that never ended with status 1, as ``close`` would."""
    sess = _Session(ckpt, tmp_path, _PATHS[path],
                    {**_fault_env("block", "all-pool,primary" if path != "chain" else "chain:0,chain:1"),
                     "FAULT_AFTER": "0"})
    try:
        sess.ready()
        move, _ = sess.go("position startpos moves e2e4", "go movetime 1500", timeout=90)
        _legal("e2e4", move)
        rc, text, err = sess.quit(timeout=120)
    finally:
        sess.close()
    assert "terminate called" not in err, err
    assert "info string quit:" in text, text[-2000:]
    assert rc == 1, (rc, text[-2000:], err[-2000:])


def test_quit_after_a_raise_and_a_pool_rebuild_names_the_fault_not_a_stuck_call(ckpt, tmp_path) -> None:
    """Round 3 item 3: a pool closed after a raise leaves its workers parked,
    not stuck. ``quit`` must say a device failed (status 0), never that a
    worker is still stuck inside a dropped device's call."""
    sess = _Session(ckpt, tmp_path, _PATHS["pool"], _fault_env("raise", _WHERE["pool"]))
    try:
        sess.ready()
        move, _ = sess.go("position startpos moves e2e4", "go nodes 300")
        _legal("e2e4", move)
        sess.send("setoption name VLGather value 64")  # rebuilds: the old pool's workers park
        sess.send("isready")
        sess.read_until(lambda ln: ln == "readyok", 120)
        move2, _ = sess.go("position startpos moves e2e4 e7e5", "go nodes 300")
        _legal("e2e4 e7e5", move2)
        rc, text, err = sess.quit()
    finally:
        sess.close()
    assert "WARNING multi-GPU DEGRADED" in text, text
    assert "info string quit: a device failed this session" in text, text[-3000:]
    assert "still stuck" not in text, text[-3000:]
    assert "terminate called" not in err, err
    assert rc == 0, (rc, text[-3000:], err[-3000:])


@pytest.mark.parametrize(("mode", "where", "role", "chain_role", "bad"), [
    ("none", "pool:1", "pool:1", "", False),       # ``none`` injects no fault, even when targeted
    ("none", "", "pool:0", "", False),
    ("raise", "", "pool:1", "", False),            # empty FAULT_WHERE: no target at all
    ("stall", "", "rpg:0", "", False),
    ("raise", "", "primary", "chain:0", False),
    ("raise", "pool:1", "pool:1", "", True),
    ("raise", "pool:1", "pool:0", "", False),
    ("stall", "chain:1", "build", "chain:1", True),
    ("raise", "all-pool", "rpg:1", "", True),
    ("raise", "all-pool", "primary", "chain:0", False),
])
def test_driver_fault_targeting(mode, where, role, chain_role, bad) -> None:
    assert _fault_target(mode, where, role, chain_role) is bad
    # The driver runs this very function (pasted source), not a copy.
    compile(_DRIVER, "driver.py", "exec")
    assert "bad = _fault_target(MODE, WHERE, role, chain_role)" in _DRIVER


@pytest.mark.parametrize("labels", [("cuda:0", "cuda:1", "cuda:2"), ("cpu#0", "cpu#1", "cpu#2"), ("a", "a", "b")])
@pytest.mark.parametrize("hung", [0, 1, 2])
def test_the_startup_exemption_follows_the_worker_index_not_its_label(labels, hung) -> None:
    """#1649 review LOW: with unique labels (no ``name#k``) the hung worker must still be
    the only one left on the clock, and every healthy one exempt."""
    import types

    from chess_anti_engine.uci import startup_progress

    module = types.SimpleNamespace(StartupContext=startup_progress.StartupContext)

    class FakePool:
        def __init__(self, names):
            self.contexts = [module.StartupContext(name) for name in names]

    module.FakePool = FakePool
    _install_startup_exemption(module, "FakePool", "pool", startup_progress.StartupContext,
                               "startup", f"pool:{hung}", _fault_target)
    for _ in range(2):  # a second pool construction restarts the count
        pool = FakePool(labels)
        exempt = ["idle_for" in vars(ctx) for ctx in pool.contexts]
        assert exempt == [k != hung for k in range(len(labels))], (labels, hung, exempt)
    assert "idle_for" not in vars(module.StartupContext("outside a pool"))
