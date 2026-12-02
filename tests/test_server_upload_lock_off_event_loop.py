"""A4: the upload critical section must not run on the event-loop thread.

``_upload_shard_impl`` is an ``async def``. It acquires ``upload_lock``, a
``threading.Lock``, and does real work under it: ``arrays_to_samples``,
``acc.add_upload``, and — on the flush path — ``_try_flush_and_pop``, which
writes a compacted shard to disk. Every one of those is a BLOCKING call, and a
blocking call in a coroutine does not yield: it holds the single event-loop
thread for its whole duration. While one worker's upload compacts, every other
route on the server — lease, health, manifest, publish, arena upload — is not
slow, it is *not running at all*. The server presents as wedged.

The other two ``upload_lock`` acquisitions (the stale-flush sweep and the
queued-games count) are in ``def``s, not ``async def``s, so Starlette already
runs them in its threadpool. They were always correct; only the coroutine was
wrong, which is why this is easy to miss by reading the lock rather than the
functions that take it.

⚑ WHAT THIS MODULE DOES **NOT** CLAIM. "An upload no longer stalls the loop"
would be false. #335 moved only the locked block; the ~20 blocking FS sites
between the drain and the response stayed on the loop and cost a measured
**0.2870s -> 0.1097s** on a real 1500-position upload. Audit A5 moved those
too, and `test_a_real_upload_does_not_stall_the_loop_beyond_the_a5_bound`
below is the standing gate on the residual with the number in it. Whoever
moves that number again must move the bound in that test, in the same commit.
What stays on the loop by necessity is the `UploadFile` drain, which must be
awaited -- and it is the one blocking stretch that already yields, per chunk.

⚑ WHAT THESE TESTS MEASURE: THREAD IDENTITY AND LIVENESS, NOT THE CLOCK. The
gates are deterministic. Each blocking helper is wrapped to record the thread
that called it, and the test asserts none of them ran on the event-loop
thread. The injected-work test also proves the loop kept SERVING while the
critical section was held: from inside the section the probe schedules a
callback on the loop (``call_soon_threadsafe``) and waits for the loop to run
it. A section on the loop thread, or one the loop thread waits for
synchronously, can never see that callback run, so the gate fails on either
shape whatever the machine load; the passing path waits on an event, not on a
timer.

⚑ WHY THE WATCHDOG IS NO LONGER THE GATE. The first version asserted on the
largest wakeup gap of a 5 ms watchdog coroutine (< 0.25 s here, < 0.02 s on
the real-upload yardstick). The claim that load could only cause "flaky
passes" was wrong: load adds jitter to the WATCHDOG itself, which is the
measured quantity. CI run 46745275712 (shard 9, attempt 1) failed at 0.276 s
on the fixed code and passed on re-run with no change; a 5 ms watchdog with
no upload at all reads 0.033-0.061 s at nice 19 on a busy host. The gaps are
still measured and printed.

⚑ THE CATCH-ALL IS AN AUDIT HOOK. The wrapped helpers are named; a blocking
call nobody wrapped would pass the witness. ``_LoopFsAudit`` records every
blocking filesystem audit event (PEP 578: open, listdir, mkdir, remove,
rename, rmtree, ...) raised ON THE LOOP THREAD during the real-upload and
hot-poll tests, minus import machinery and the drain's temp file, and the test
asserts there are none. ``os.stat`` raises no audit event, so a stat moved onto
the loop is the one blind spot. The yardstick and hot poll also keep a coarse
0.06 s wall-clock bound (best of 3).

The blocking work is injected by wrapping ``arrays_to_samples`` — the first
call inside the critical section — rather than by relying on a real disk flush
being slow enough to see. That keeps the test deterministic while measuring the
real property: the critical section is entered on some thread, and the question
is only which one.
"""
from __future__ import annotations

import asyncio
import fnmatch
import functools
import hashlib
import importlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.replay.shard import (
    UPLOAD_TAR_SUFFIX,
    ShardMeta,
    pack_shard_for_upload,
    samples_to_arrays,
    save_local_shard_arrays,
)

# How long the injected work holds the critical section. Big enough that a
# blocked loop is unambiguous, small enough that the suite does not drag.
BLOCK_S = 0.75
# The watchdog's tick. Ten ticks inside one BLOCK_S, so a blocked loop is
# measured many times over rather than inferred from a single missed wakeup.
TICK_S = 0.005
# Upper bound on how long the probe waits, from inside the critical section,
# for the loop to run one callback. The PASSING path returns as soon as the
# loop runs it (microseconds to milliseconds); only a section that blocks the
# loop ever reaches this, and then it is a failure, never a pass.
LOOP_LIVENESS_TIMEOUT_S = 20.0


class _ThreadWitness:
    """Records which thread called each wrapped helper.

    ``bind_loop`` is called from the test coroutine, i.e. on the event-loop
    thread, so a recorded call with that ident ran on the loop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loop_ident: int | None = None
        self.calls: list[tuple[str, int, str]] = []

    def bind_loop(self) -> None:
        self.loop_ident = threading.get_ident()

    def wrap(self, name: str, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with self._lock:
                self.calls.append((name, threading.get_ident(), threading.current_thread().name))
            return fn(*args, **kwargs)

        return wrapper

    def seen(self) -> set[str]:
        return {name for name, _, _ in self.calls}

    def on_loop(self) -> list[str]:
        assert self.loop_ident is not None, "bind_loop() was never called"
        return [name for name, ident, _ in self.calls if ident == self.loop_ident]

    def assert_off_loop(self, required: set[str]) -> None:
        missing = required - self.seen()
        # Not vacuous: a helper that is never reached proves nothing about
        # which thread it would run on, so the gate fails instead.
        assert not missing, (
            f"wrapped helpers {sorted(missing)} were never called, so this gate "
            f"no longer observes the path it guards (calls: {self.calls})"
        )
        assert self.on_loop() == [], (
            f"{self.on_loop()} ran on the event-loop thread; blocking work there "
            f"stalls every other route (calls: {self.calls})"
        )


def _sample(i: int = 0) -> ReplaySample:
    pol = np.zeros(4672, dtype=np.float32)
    pol[i % 4672] = 1.0
    return ReplaySample(
        x=np.zeros((146, 8, 8), dtype=np.float32),
        policy_target=pol,
        wdl_target=1,
    )


def _seed_user(server_root: Path, username: str = "u", password: str = "p") -> None:
    from chess_anti_engine.server.auth import UserRecord, hash_password, save_users

    salt, hsh, iters = hash_password(password)
    users = {username: UserRecord(username=username, salt_b64=salt, hash_b64=hsh, iterations=iters)}
    save_users(server_root / "users.json", users)


def _build_zarr_tar(tmp_path: Path, *, samples: list[ReplaySample], model_sha256: str) -> bytes:
    tmp_path.mkdir(parents=True, exist_ok=True)
    zp = tmp_path / "valid.zarr"
    meta = ShardMeta(
        username="u",
        games=1,
        positions=len(samples),
        model_sha256=model_sha256,
        model_step=0,
    )
    save_local_shard_arrays(zp, arrs=samples_to_arrays(samples), meta=meta)
    _, buf = pack_shard_for_upload(zp)
    return buf.getvalue()


def _headers() -> dict[str, str]:
    return {
        "X-CAE-Worker-Version": "0.0.0",
        "X-CAE-Protocol-Version": "1",
        "Authorization": "Basic dTpw",  # u:p
    }


# Filesystem audit events (PEP 578) that reach the disk. ``os.stat`` and
# friends raise no audit event, so a stat on the loop is NOT seen here; the
# read/write/create/delete/list operations that are the blocking FS work are.
_BLOCKING_FS_EVENTS = frozenset({
    "open", "os.listdir", "os.scandir", "os.mkdir", "os.rmdir", "os.remove",
    "os.rename", "os.replace", "os.truncate", "os.chmod", "os.chown", "os.utime",
    "os.link", "os.symlink", "shutil.rmtree", "shutil.move", "shutil.copyfile",
    "shutil.copytree", "shutil.unpack_archive", "tarfile.extractall",
})
# Import machinery: a lazy import on the loop thread opens source/bytecode and
# lists package directories. That is not request work and depends on import
# order. Opens are excluded by what they touch (source and bytecode suffixes).
# Directory listings are excluded by WHO lists: only when the caller is the
# import system itself (FileFinder in <frozen importlib._bootstrap_external>,
# or zipimport). Excluding every listing under a sys.path root, as before, also
# hid a route that lists a directory inside the checkout or site-packages.
_IMPORT_SUFFIXES = (".py", ".pyc", ".pyi", ".so", ".pth", ".typed")
_IMPORT_MACHINERY_FILES = ("<frozen importlib.", "<frozen zipimport>")
_ACTIVE_FS_AUDIT: list[_LoopFsAudit] = []
_FS_AUDIT_HOOK_INSTALLED = False


class _LoopFsAudit:
    """Records blocking filesystem audit events raised ON THE LOOP THREAD.

    The deterministic catch-all next to ``_ThreadWitness``: the witness names
    the helpers it wraps; this sees any blocking FS call moved onto the loop,
    wrapped or not. Audit hooks cannot be removed, so one process-wide hook is
    installed once and is inert unless a recorder is armed (``with``).
    ``allow`` holds the loop-side FS work that is there by design (fnmatch
    patterns on the path).
    """

    def __init__(self, allow: tuple[str, ...] = ()) -> None:
        self.allow = allow
        self.loop_ident: int | None = None
        self.events: list[tuple[str, str]] = []
        # Resolved here, never inside the hook: gettempdir() takes a lock and
        # does FS work of its own, which re-enters the hook and deadlocks.
        self._tmpdir = os.path.realpath(tempfile.gettempdir())

    def __enter__(self) -> _LoopFsAudit:
        """Arm around the request only, so the test's own setup is not recorded."""
        global _FS_AUDIT_HOOK_INSTALLED
        if not _FS_AUDIT_HOOK_INSTALLED:
            sys.addaudithook(_dispatch_fs_audit)
            _FS_AUDIT_HOOK_INSTALLED = True
        self.loop_ident = threading.get_ident()
        _ACTIVE_FS_AUDIT.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _ACTIVE_FS_AUDIT.remove(self)

    def record(self, event: str, args: tuple) -> None:
        if event not in _BLOCKING_FS_EVENTS or threading.get_ident() != self.loop_ident:
            return
        target = args[0] if args else None
        if isinstance(target, int) or target is None:
            return  # an already-open descriptor or an anonymous object: no path lookup
        path = os.fsdecode(target) if isinstance(target, (str, bytes, os.PathLike)) else repr(target)
        real = os.path.realpath(path)
        if real.endswith(_IMPORT_SUFFIXES) or "__pycache__" in real:
            return
        if event in ("os.listdir", "os.scandir") and _listed_by_the_import_system():
            return
        # Starlette spools a large multipart body through tempfile, in the
        # framework, before the route runs: the temp dir itself (O_TMPFILE) or
        # a tmp* name directly in it.
        tmpdir = self._tmpdir
        if real == tmpdir or (os.path.dirname(real) == tmpdir and os.path.basename(real).startswith("tmp")):
            return
        if any(fnmatch.fnmatch(path, pattern) for pattern in self.allow):
            return
        self.events.append((event, path))

    def assert_none(self) -> None:
        assert self.events == [], (
            f"blocking filesystem calls ran on the event-loop thread: {self.events}"
        )


_FS_AUDIT_REENTRY = threading.local()


def _listed_by_the_import_system() -> bool:
    """Whether the Python frame that called the audited listdir/scandir is the import system.

    The audited call is C code, so the first frame above the hook's own frames is its caller."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_code in _HOOK_CODES:
        frame = frame.f_back
    return frame is not None and frame.f_code.co_filename.startswith(_IMPORT_MACHINERY_FILES)


def _dispatch_fs_audit(event: str, args: tuple) -> None:
    # os.path.realpath and friends inside `record` raise audit events of their
    # own; never record (or recurse into) those.
    if not _ACTIVE_FS_AUDIT or getattr(_FS_AUDIT_REENTRY, "active", False):
        return
    _FS_AUDIT_REENTRY.active = True
    try:
        for audit in tuple(_ACTIVE_FS_AUDIT):
            audit.record(event, args)
    finally:
        _FS_AUDIT_REENTRY.active = False


_HOOK_CODES = frozenset({_LoopFsAudit.record.__code__, _dispatch_fs_audit.__code__,
                         _listed_by_the_import_system.__code__})


def test_the_fs_audit_ignores_the_import_system_but_records_a_route_listing_an_import_root(
    tmp_path, monkeypatch,
) -> None:
    """#1623 review (LOW): listings under any sys.path root were ignored, so a route
    listing a directory in the checkout or site-packages went unseen. Only the import
    system's own listings are ignored now; a direct listing of the same root is recorded."""
    # A route listing a real import root (site-packages, on sys.path since startup).
    root = os.path.realpath(os.path.dirname(os.path.dirname(pytest.__file__)))
    assert root in {os.path.realpath(p) for p in sys.path if p}
    with _LoopFsAudit() as audit:
        os.listdir(root)
        with os.scandir(root):
            pass
    assert audit.events == [("os.listdir", root), ("os.scandir", root)], audit.events
    # #1655 review: the caller test is the import system's own files, not "<frozen":
    # on 3.11+ `os` is frozen too (os.walk's frame is "<frozen os>"), so a broader
    # prefix would hide a route's os.walk. A walk is recorded, and so is a listing
    # from any other frozen-named frame (the same check on a 3.10 stack, where os.py
    # is a plain file).
    walked = tmp_path / "walked"
    (walked / "sub").mkdir(parents=True)
    with _LoopFsAudit() as audit:
        list(os.walk(walked))
    assert audit.events == [("os.scandir", str(walked)), ("os.scandir", str(walked / "sub"))], audit.events
    frozen_caller = compile("os.listdir(path)", "<frozen fs_audit_probe>", "exec")
    with _LoopFsAudit() as audit:
        exec(frozen_caller, {"os": os, "path": str(walked)})  # a fixed literal
    assert audit.events == [("os.listdir", str(walked))], audit.events
    # The import system listing a directory and opening a module in it.
    package = tmp_path / "fs_audit_probe_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 7\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        with _LoopFsAudit() as audit:
            module = importlib.import_module("fs_audit_probe_pkg")  # FileFinder lists tmp_path
        assert module.VALUE == 7
        assert audit.events == [], audit.events
    finally:
        sys.modules.pop("fs_audit_probe_pkg", None)


class _CriticalSectionProbe:
    """Instruments the critical section: how long it holds, and on which thread.

    Wraps ``arrays_to_samples``, which the upload path calls as its first
    statement inside ``with upload_lock``. Records the calling thread, blocks
    for ``BLOCK_S``, and tracks how many callers are inside at once so a fix
    that moved the work off the loop by DROPPING the lock would be caught.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self._state = threading.Lock()
        self.threads: list[str] = []
        self.concurrent = 0
        self.max_concurrent = 0
        self.calls = 0
        # Set by a test that checks liveness (see `bind_loop`).
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_ident: int | None = None
        self.ran_on_loop: list[bool] = []
        self.loop_served: list[bool] = []

    def bind_loop(self) -> None:
        """Call from the test coroutine: remembers the loop and its thread."""
        self.loop = asyncio.get_running_loop()
        self.loop_ident = threading.get_ident()

    def _loop_serves_while_held(self) -> bool:
        """True once the loop has run a callback scheduled from inside the section.

        Called on the section's own thread, never on the loop thread (that
        would wait on itself). A loop thread that is blocked -- running the
        section, or waiting synchronously for it -- never runs the callback.
        """
        assert self.loop is not None
        served = threading.Event()
        self.loop.call_soon_threadsafe(served.set)
        return served.wait(LOOP_LIVENESS_TIMEOUT_S)

    def __call__(self, *args, **kwargs):
        on_loop = self.loop_ident is not None and threading.get_ident() == self.loop_ident
        with self._state:
            self.calls += 1
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
            self.threads.append(threading.current_thread().name)
            self.ran_on_loop.append(on_loop)
        try:
            if self.loop is not None:
                served = (not on_loop) and self._loop_serves_while_held()
                with self._state:
                    self.loop_served.append(served)
            time.sleep(BLOCK_S)
            return self._inner(*args, **kwargs)
        finally:
            with self._state:
                self.concurrent -= 1


@pytest.fixture
def upload_env(tmp_path, monkeypatch):
    """An app, two distinct uploads, and a probe wired into the critical section."""
    from chess_anti_engine.server import app as app_mod

    server_root = tmp_path / "server"
    server_root.mkdir()
    _seed_user(server_root)

    probe = _CriticalSectionProbe(app_mod.arrays_to_samples)
    monkeypatch.setattr(app_mod, "arrays_to_samples", probe)

    # Threshold of 2 positions: each upload carries 2 samples, so the FIRST
    # upload already trips `_buffered_upload_ready` and the flush path — the
    # expensive half of the critical section — runs for real.
    app = app_mod.create_app(
        server_root=str(server_root),
        users_db="users.json",
        upload_compact_shard_size=2,
    )
    tars = [
        _build_zarr_tar(
            tmp_path / f"u{i}",
            samples=[_sample(2 * i), _sample(2 * i + 1)],
            model_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
        )
        for i in range(2)
    ]
    return app, tars, probe, server_root


def _post(client, tar: bytes, name: str):
    return client.post(
        "/v1/upload_shard",
        files={"file": (f"{name}.zarr.tar", tar, "application/octet-stream")},
        headers=_headers(),
    )


@pytest.mark.anyio
async def test_an_upload_flush_does_not_stall_the_event_loop(upload_env) -> None:
    """THE REPRO. The loop must keep serving while the critical section is held.

    Fails on the pre-fix code deterministically: the section runs on the loop
    thread (``ran_on_loop``), so no callback can run until it returns
    (``loop_served``). The watchdog gap is reported, not asserted -- see the
    module docstring for why it cannot be a gate.
    """
    import httpx

    app, tars, probe, _ = upload_env
    probe.bind_loop()
    stop = asyncio.Event()
    gaps: list[float] = []

    async def watchdog() -> None:
        last = time.monotonic()
        while not stop.is_set():
            await asyncio.sleep(TICK_S)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    wd = asyncio.create_task(watchdog())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        await asyncio.sleep(5 * TICK_S)  # let the watchdog establish a baseline
        r = await client.post(
            "/v1/upload_shard",
            files={"file": ("a.zarr.tar", tars[0], "application/octet-stream")},
            headers=_headers(),
        )
    stop.set()
    await wd

    assert r.status_code == 200, r.text
    assert r.json().get("stored") is True, r.json()
    assert probe.calls == 1, "the critical section must have been entered exactly once"

    worst = max(gaps) if gaps else 0.0
    print(f"injected-section worst watchdog gap = {worst:.4f}s (reported only)")
    assert probe.ran_on_loop == [False], (
        f"the upload critical section ran on the event-loop thread "
        f"(thread(s): {probe.threads}); every other route is unserved while it "
        f"holds the lock. Worst watchdog gap {worst:.3f}s, injected work {BLOCK_S}s."
    )
    assert probe.loop_served == [True], (
        f"the loop did not run a callback scheduled from inside the critical "
        f"section within {LOOP_LIVENESS_TIMEOUT_S}s: the section runs off the "
        f"loop thread but the loop is blocked waiting for it (thread(s): "
        f"{probe.threads}, worst watchdog gap {worst:.3f}s)"
    )


# ⚑ A THIRD TEST WAS WRITTEN HERE AND DELETED, WHICH IS WORTH RECORDING.
# It drove a real GET through the ASGI stack while an upload compacted and
# asserted the response came back promptly. In two formulations -- per-request
# latency, then inter-completion gap -- it PASSED on the unfixed code, so it
# was a gate that could not fail. The reason is the bug measuring itself: the
# poller runs on the very loop the upload blocks, so it is descheduled for the
# whole stall and its timers only resume once the stall is over. Nothing
# scheduled on a blocked loop can time that loop being blocked. The watchdog
# above works only because its gap is computed across a sleep that SPANS the
# stall. A passing test that cannot fail is worse than no test, so it is gone
# rather than kept as reassurance.

@pytest.mark.anyio
async def test_moving_the_lock_off_the_loop_keeps_uploads_mutually_exclusive(upload_env) -> None:
    """NEGATIVE CONTROL for the fix: exclusion must survive the move.

    The cheapest way to make the two tests above pass is to stop taking the
    lock, or to take it only around a part of the block. Then two concurrent
    uploads would be inside the critical section at once and could interleave
    their accumulator mutations. This asserts the AXIS STATE — max observed
    concurrency inside the section is exactly 1 — rather than the absence of a
    symptom, and it is why the fix must keep the ``threading.Lock`` (the two
    sync acquisition sites cannot await an ``asyncio.Lock``).
    """
    import httpx

    app, tars, probe, server_root = upload_env
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        t0 = time.monotonic()
        results = await asyncio.gather(*[
            client.post(
                "/v1/upload_shard",
                files={"file": (f"{i}.zarr.tar", tar, "application/octet-stream")},
                headers=_headers(),
            )
            for i, tar in enumerate(tars)
        ])
        elapsed = time.monotonic() - t0

    for r in results:
        assert r.status_code == 200, r.text
        assert r.json().get("stored") is True, r.json()
    assert probe.calls == 2
    assert probe.max_concurrent == 1, (
        f"two uploads were inside the critical section at once "
        f"(max_concurrent={probe.max_concurrent}); mutual exclusion was lost"
    )
    # Serialised, so two 0.75s sections cannot finish in less than 1.5s. This
    # is the same fact as max_concurrent, read off the clock instead of the
    # counter, so a probe that mis-counts cannot hide it.
    assert elapsed >= 2 * BLOCK_S * 0.9, (
        f"both uploads completed in {elapsed:.3f}s, faster than two "
        f"serialised {BLOCK_S}s critical sections could"
    )
    # And the work still happened: both distinct model_sha keys compacted.
    compacted = sorted((server_root / "inbox" / "_compacted").glob("*"))
    assert len(compacted) == 2, [p.name for p in compacted]


def test_the_sync_lock_holders_are_still_plain_defs() -> None:
    """The other two acquisition sites must NOT become coroutines.

    They run in Starlette's threadpool precisely because they are ``def``s. If
    a later change makes one an ``async def``, it inherits exactly the bug this
    module exists to prevent — and no runtime test would notice, because the
    lock would still be correct and the loop stall would only show under load.
    """
    import ast
    import inspect

    from chess_anti_engine.server import app as app_mod

    tree = ast.parse(inspect.getsource(app_mod))
    holders_async: list[str] = []
    holders_sync: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Attribute the acquisition to its INNERMOST enclosing function. A
        # nested `def` that takes the lock belongs to that def, not to the
        # coroutine it happens to be declared in -- which is exactly the shape
        # the fix uses, and a walker that ignored the distinction would flag
        # the fixed code forever and could never be satisfied.
        def _own_withs(fn):
            for child in ast.iter_child_nodes(fn):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                for sub in ast.walk(child):
                    if isinstance(sub, ast.With):
                        yield sub
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        break

        takes_lock = any(
            isinstance(w.context_expr, ast.Name) and w.context_expr.id == "upload_lock"
            for stmt in _own_withs(node)
            for w in stmt.items
        )
        if not takes_lock:
            continue
        (holders_async if isinstance(node, ast.AsyncFunctionDef) else holders_sync).append(node.name)

    assert holders_async == [], (
        f"{holders_async} take `upload_lock` directly inside an async def; a "
        f"threading.Lock in a coroutine blocks the event loop. Run the locked "
        f"block through run_in_threadpool instead."
    )
    assert len(holders_sync) >= 2, (
        f"expected the sync lock holders to still exist, found {holders_sync}"
    )


# The pre-registered A5 yardstick. No injected work at all: real extract,
# validate, promote and delete, one upload, one client, flush enabled.
YARDSTICK_POSITIONS = 1500
# Reviewer's measured baselines on this probe: 0.2870s pre-#335, 0.1097s
# post-#335; A5 brought the residual to a ~0.011s median.
# ⚑ THIS IS NO LONGER THE GATE, ONLY A CATCH-ALL. The A5 property -- no blocking
# FS helper runs on the loop thread -- is asserted by thread identity
# (`_ThreadWitness`), which does not depend on load. The old 0.02s bound sat
# inside the 5 ms watchdog's own idle jitter on a busy host (watchdog alone,
# no upload: 0.033-0.061s at nice 19; the yardstick read 0.033/0.024/0.029s on
# the fixed code at load 36), so it failed on correct code. 0.06s still sits
# below half the post-#335 reading, so moving most of the residual back onto
# the loop still fails here. Sites no wrapper covers are caught
# deterministically by `_LoopFsAudit`.
MAX_UNINJECTED_STALL_S = 0.06
# The blocking helpers of the upload tail that must run off the loop. Every
# one is reached by a stored, flushed upload, so the gate cannot go vacuous.
UPLOAD_TAIL_HELPERS = frozenset({
    "extract_uploaded_shard_tar", "load_shard_arrays", "arrays_to_samples", "delete_shard_path",
})


def _witness_upload_tail(monkeypatch, app_mod) -> _ThreadWitness:
    """Wrap the upload tail's blocking helpers. Call BEFORE ``create_app``.

    ``load_shard_arrays`` is imported inside ``create_app`` from the shard
    module, so it is patched there; the others are module globals of the app.
    """
    from chess_anti_engine.replay import shard as shard_mod

    witness = _ThreadWitness()
    for name in ("extract_uploaded_shard_tar", "arrays_to_samples", "delete_shard_path"):
        monkeypatch.setattr(app_mod, name, witness.wrap(name, getattr(app_mod, name)))
    monkeypatch.setattr(
        shard_mod, "load_shard_arrays", witness.wrap("load_shard_arrays", shard_mod.load_shard_arrays)
    )
    return witness

# Injected read delay for the RMW gate. Wide enough that 8 concurrent uploads
# are provably all inside `load_users` at once, so the lost update is
# deterministic rather than scheduler-dependent. Serialised, the same 8 pay
# 8 x this and still record 8.
RMW_READ_DELAY_S = 0.05


@pytest.mark.anyio
async def test_a_real_upload_does_not_stall_the_loop_beyond_the_a5_bound(tmp_path, monkeypatch) -> None:
    """THE A5 YARDSTICK, pre-registered in the #335 review before this was written.

    The tests above inject a sleep into the critical section, so they measure
    *which thread* the section runs on and nothing else. This one injects
    nothing: the stall it reports is real FS work — untar, validate, load,
    ``replace``, recursive deletes — on a 1500-position shard, which is the
    quantity an operator actually experiences per upload.

    History, so the bound is not a bare number: **0.2870s on main before #335,
    0.1097s after it.** #335 moved the locked block off the loop and took ~62%
    of the stall with it; the ~20 remaining blocking FS sites in
    ``_upload_shard_impl`` are the residual, and this bound is the commitment
    to remove them.

    The gate is thread identity: every blocking helper of the upload tail must
    run off the loop thread. The worst watchdog gap is the coarse catch-all
    described at ``MAX_UNINJECTED_STALL_S``.
    """
    import httpx

    from chess_anti_engine.server import app as app_mod

    witness = _witness_upload_tail(monkeypatch, app_mod)
    witness.bind_loop()
    # The drain is the one loop-side FS work by design: it must `await
    # file.read()`, so it streams into the inbox temp file on the loop.
    fs_audit = _LoopFsAudit(allow=(f"*{os.sep}inbox{os.sep}tmp_*{UPLOAD_TAR_SUFFIX}",))

    async def _one_attempt(attempt: int) -> float:
        """One full measurement. Returns the worst uninjected loop gap.

        Fresh server root per attempt so the upload is genuinely stored rather
        than deduped, which would measure a different (much shorter) path.
        """
        server_root = tmp_path / f"server{attempt}"
        server_root.mkdir()
        _seed_user(server_root)
        app = app_mod.create_app(
            server_root=str(server_root),
            users_db="users.json",
            upload_compact_shard_size=1,  # flush on this very upload
        )
        tar = _build_zarr_tar(
            tmp_path / f"big{attempt}",
            samples=[_sample(i) for i in range(YARDSTICK_POSITIONS)],
            model_sha256="c0ffee00",
        )

        stop = asyncio.Event()
        gaps: list[float] = []

        async def watchdog() -> None:
            last = time.monotonic()
            while not stop.is_set():
                await asyncio.sleep(TICK_S)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        wd = asyncio.create_task(watchdog())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=60.0) as client:
            await asyncio.sleep(5 * TICK_S)
            with fs_audit:
                r = await client.post(
                    "/v1/upload_shard",
                    files={"file": ("big.zarr.tar", tar, "application/octet-stream")},
                    headers=_headers(),
                )
        stop.set()
        await wd

        assert r.status_code == 200, r.text
        assert r.json().get("stored") is True, r.json()
        return max(gaps) if gaps else 0.0

    # BEST OF 3, and deliberately not a change of statistic. The reading stays
    # "worst uninjected loop gap in one run", so it remains comparable with the
    # 0.2870s / 0.1097s readings taken in #335 and #336 -- switching to a median
    # or a mean would silently invalidate those records, and raising the bound
    # would weaken the thing A5 is measured against.
    #
    # A max over a noisy sample is inherently unstable, so an unrelated process
    # on the box can move it. Three attempts and take the smallest: one tail
    # event no longer fails the catch-all, while a real regression -- which
    # moves every attempt -- still does.
    worsts: list[float] = []
    for attempt in range(3):
        worsts.append(await _one_attempt(attempt))
        if worsts[-1] < MAX_UNINJECTED_STALL_S:
            break

    witness.assert_off_loop(set(UPLOAD_TAIL_HELPERS))
    fs_audit.assert_none()

    best = min(worsts)
    print(f"A5 YARDSTICK worst uninjected loop gap = {best:.4f}s "
          f"(best of {len(worsts)}: {[f'{w:.4f}' for w in worsts]})")
    assert best < MAX_UNINJECTED_STALL_S, (
        f"a single real {YARDSTICK_POSITIONS}-position upload stalled the loop "
        f"for {best:.4f}s in ALL {len(worsts)} attempts ({worsts}) "
        f"(bound {MAX_UNINJECTED_STALL_S}s; 0.2870s pre-#335, "
        f"0.1097s post-#335). Blocking FS work is still running on the event "
        f"loop thread between the drain and the response."
    )


@pytest.mark.anyio
async def test_the_hot_poll_routes_do_not_read_the_disk_on_the_loop(tmp_path, monkeypatch) -> None:
    """A16 + A9: the two routes every worker polls must not stall the loop.

    ``/v1/manifest`` is the most frequently hit route on the server and
    ``_get_manifest_impl`` reads the manifest off disk; ``/v1/lease_trial``
    runs ``_SeedDoleGate.claim``, which does rename + read_text + unlink +
    write_text + replace. Both were ``async def``s doing that work inline.

    Instrumented the same way as the yardstick, but the injected block is put
    on the *filesystem helper* rather than the critical section, so this fails
    if either route regresses to reading on the loop -- and it is indifferent
    to how the fix is spelled (``run_in_threadpool``, a sync ``def``, or a
    thread of its own).

    The gate is thread identity: every read of ``manifest.json`` must happen
    off the loop thread. The watchdog gap is a coarse catch-all, as on the
    yardstick above.
    """
    import pathlib

    import httpx

    from chess_anti_engine.server import app as app_mod

    witness = _ThreadWitness()
    witness.bind_loop()
    real_read_text = pathlib.Path.read_text

    def _read_text(self, *args, **kwargs):
        if self.name == "manifest.json":
            return witness.wrap("manifest.json read", real_read_text)(self, *args, **kwargs)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", _read_text)

    server_root = tmp_path / "server"
    (server_root / "publish").mkdir(parents=True)
    _seed_user(server_root)
    # ⚑ A REALISTIC MANIFEST, NOT `{}`. With an empty file this gate passed on
    # unfixed code 2 runs in 3 (review #336): the read was too small to stall
    # anything, so the test could not discriminate. A production manifest
    # carries the full realized worker config -- ~200 keys plus the dole FEN
    # seed list -- and reading and json-parsing that is the work the loop was
    # doing on every poll. Sized to the live manifest, not padded arbitrarily.
    manifest = {
        "model_sha256": "0" * 64,
        "model_step": 123456,
        "trial_id": "trial_0f888",
        **{f"search_knob_{i}": (i * 1.5) for i in range(200)},
        "dole_fen_seeds": [
            f"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {i}" for i in range(500)
        ],
    }
    (server_root / "publish" / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    app = app_mod.create_app(server_root=str(server_root), users_db="users.json")
    fs_audit = _LoopFsAudit()

    async def _one_attempt() -> float:
        """Twenty polls under the watchdog; returns the worst loop gap."""
        stop = asyncio.Event()
        gaps: list[float] = []

        async def watchdog() -> None:
            last = time.monotonic()
            while not stop.is_set():
                await asyncio.sleep(TICK_S)
                now = time.monotonic()
                gaps.append(now - last)
                last = now

        wd = asyncio.create_task(watchdog())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30.0) as client:
            await asyncio.sleep(5 * TICK_S)
            with fs_audit:
                for _ in range(20):
                    resp = await client.get("/v1/manifest", headers=_headers())
                    assert resp.status_code in (200, 404, 503), resp.status_code
        stop.set()
        await wd
        return max(gaps) if gaps else 0.0

    # Best of 3, as on the yardstick: the catch-all bound is a max over a
    # noisy sample (an idle 5 ms watchdog alone has read 0.061s at nice 19).
    worsts: list[float] = []
    for _attempt in range(3):
        worsts.append(await _one_attempt())
        if worsts[-1] < MAX_UNINJECTED_STALL_S:
            break

    best = min(worsts)
    print(f"A16 hot-poll worst loop gap over 20 polls = {best:.4f}s "
          f"(best of {len(worsts)}: {[f'{w:.4f}' for w in worsts]})")
    witness.assert_off_loop({"manifest.json read"})
    fs_audit.assert_none()
    assert best < MAX_UNINJECTED_STALL_S, (
        f"the manifest poll route stalled the loop for {best:.4f}s over 20 "
        f"requests in ALL {len(worsts)} attempts ({worsts}) (catch-all bound "
        f"{MAX_UNINJECTED_STALL_S}s); something on the poll path blocks the "
        f"event-loop thread"
    )


@pytest.mark.anyio
async def test_concurrent_uploads_do_not_lose_stat_updates(tmp_path, monkeypatch) -> None:
    """NEGATIVE CONTROL for A5: the loop was serialising three RMW cycles.

    Banked from the #336 review, which found this and measured it. Three
    unlocked read-modify-write cycles run on the upload path — the two
    throughput stats files and ``load_user_stats`` -> ``record_upload`` ->
    ``save_users``. While the tail of ``_upload_shard_impl`` ran on the event
    loop they could not interleave: one thread, no ``await`` between the read
    and the write. Moving the tail into the threadpool removed that implicit
    serialisation, and concurrent uploads began overwriting each other's
    counts. ``atomic_write_text`` makes each WRITE atomic, so nothing ever
    tears — the file just quietly ends up with fewer increments than there were
    uploads, which is this codebase's signature defect wearing a new hat.

    ⚑ THE FIRST FORMULATION OF THIS GATE WAS PROBABILISTIC and is not what
    ships here. Racing 8 uploads bare caught the defect in ~11 of 13 runs:
    whether two threads overlap between the read and the write is up to the
    scheduler, so a green run proved nothing and the gate could pass on a
    broken tree. The deterministic formulation, verified by the #336 reviewer
    at 5/5 red on the defect and 5/5 green on the fix, WIDENS the window
    instead of hoping for it -- ``auth.load_user_stats`` sleeps 50 ms, so
    every request is still inside its read when the others take theirs. The
    lock closes the window whatever its width; the sleep only removes the coin
    flip. It is injected before ``create_app`` because ``create_app`` binds the
    loader into its closure.

    The cycle now runs on the COUNTER file rather than on ``users.json`` (the
    credential/counter split), which is why the injection target moved. The
    race it guards against is unchanged: same lock, same read-modify-write.

    Reviewer's measurement of the original bare-race form, 5 runs a side, 8
    concurrent uploads: base ``[8, 8, 8, 8, 8]``, unlocked head
    ``[5, 4, 8, 7, 6]``.

    ⚑ EVERY OTHER TEST IN THE SUITE UPLOADS SEQUENTIALLY, which is why none of
    them caught it. The assertion is an exact count, not a bound: 8 uploads
    must record 8.

    ⚑ A18's precondition is single EXECUTION CONTEXT, not single process. This
    change kept the process count at one and still broke it.
    """
    import httpx

    from chess_anti_engine.server import app as app_mod
    from chess_anti_engine.server import auth as auth_mod
    from chess_anti_engine.server.auth import load_user_stats, user_stats_path_for

    n_uploads = 8
    server_root = tmp_path / "server"
    server_root.mkdir()
    _seed_user(server_root)

    real_load_stats = auth_mod.load_user_stats

    def _slow_load_stats(*args, **kwargs):
        # Holds every caller inside the READ so the writes provably overlap.
        # Serialised access sleeps 8 x 50ms and still records 8; unserialised
        # access sleeps once and records 1.
        result = real_load_stats(*args, **kwargs)
        time.sleep(RMW_READ_DELAY_S)
        return result

    monkeypatch.setattr(auth_mod, "load_user_stats", _slow_load_stats)
    app = app_mod.create_app(
        server_root=str(server_root),
        users_db="users.json",
        upload_compact_shard_size=2000,  # stay in the buffer; the stats tail is the subject
    )
    tars = [
        _build_zarr_tar(
            tmp_path / f"c{i}",
            samples=[_sample(i)],
            model_sha256=hashlib.sha256(f"m{i}".encode()).hexdigest(),
        )
        for i in range(n_uploads)
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=60.0) as client:
        results = await asyncio.gather(*[
            client.post(
                "/v1/upload_shard",
                files={"file": (f"{i}.zarr.tar", tar, "application/octet-stream")},
                headers=_headers(),
            )
            for i, tar in enumerate(tars)
        ])

    for r in results:
        assert r.status_code == 200, r.text
        assert r.json().get("stored") is True, r.json()

    stats = load_user_stats(user_stats_path_for(server_root / "users.json"))
    # Direct attribute access, not `getattr(..., 0)`: the default silently
    # reported 0-of-8 when the field moved files, which reads as a lost-update
    # failure rather than as a test pointed at the wrong place.
    recorded = int(stats["u"].uploads)
    print(f"RMW PROBE uploads recorded = {recorded} of {n_uploads}")
    assert recorded == n_uploads, (
        f"{n_uploads} concurrent uploads all returned stored=true but only "
        f"{recorded} were recorded; the read-modify-write cycle on the user "
        f"stats file is unserialised now that the upload tail runs in the "
        f"threadpool"
    )
