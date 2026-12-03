"""Measure what the UCI stuck-device watches see on THIS host, on the real engine.

Runs the real ``deepfin`` entry point (``chess_anti_engine.uci.__main__.main``)
with every device-call bracket the stall watches time instrumented:

- multi-GPU PUCV pool calls (``MultiGpuPucvPool._device_call_end``),
- root-parallel Gumbel device steps (``RootParallelGumbelPool._device_step_end``),
- guarded-primary / routing-chain calls (``DeviceCallRunner.call``),

recording each call's wall time and the host-frozen time inside it
(``uci.stall_clock``). UCI commands come from stdin as usual. At ``quit`` (and
every ``--every`` seconds) it writes the distribution as JSON: per kind, count,
p50 / p99 / p99.9 / max wall time, how many calls exceeded 0.25 / 1 s of wall
time, and how many still exceed them once host-frozen time is subtracted -- the
quantity the short (stop / idle-survivor) limits now compare (#1706).

Does a real GPU device ever cross the 1 s short limit on this host? Run, in a
pause window (nothing else on the GPU), e.g.::

    mkfifo uci_in
    PYTHONPATH=. python scripts/uci_device_call_gaps.py --out gaps.json -- \\
        --checkpoint <ckpt dir> --devices cuda:0,cuda:0 < uci_in > uci_out.log &
    exec 3>uci_in
    printf 'uci\\nisready\\nposition startpos\\ngo movetime 60000\\n' >&3
    until grep -q '^bestmove' uci_out.log; do sleep 5; done
    printf 'quit\\n' >&3; exec 3>&-; wait

``quit`` must come after the ``bestmove``: a ``quit`` (or ``stop``) sent while
the search runs ends it at once, so piping every command up front measures only
the warm-up (which can take minutes on a cold compile, so no fixed sleep).

Everything after ``--`` is passed to the engine unchanged.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import threading
import time
from typing import Any

import numpy as np

_lock = threading.Lock()
# Per kind: [start, end, frozen seconds or None]. The frozen time is read only
# once the watchers have had time to report a freeze the call sat in (a worker
# can resume before the watcher that will note the freeze), then kept.
_calls: dict[str, list[list[Any]]] = {"pool": [], "rpg": [], "runner": []}
_SETTLE_S = 1.0


def _record(kind: str, since: float | None) -> None:
    if since is None:
        return
    with _lock:
        _calls[kind].append([since, time.monotonic(), None])


def _settled_rows(kind: str) -> list[tuple[float, float]]:
    """(wall s, frozen s) per call; calls that ended over ``_SETTLE_S`` ago get
    their frozen time fixed now, newer ones are read provisionally."""
    from chess_anti_engine.uci import stall_clock

    now = time.monotonic()
    rows: list[tuple[float, float]] = []
    with _lock:
        for row in _calls[kind]:
            since, end, frozen = row
            if frozen is None:
                frozen = stall_clock.frozen_between(since, end)
                if now - end > _SETTLE_S:
                    row[2] = frozen
            rows.append((end - since, frozen))
    return rows


def instrument() -> None:
    """Wrap the three call brackets (results unchanged; timing only)."""
    from chess_anti_engine.uci import device_guard, multi_gpu_pucv_pool, root_parallel_gumbel

    pool_end = multi_gpu_pucv_pool.MultiGpuPucvPool._device_call_end

    def device_call_end(self: Any, idx: int, *, failed: bool) -> None:
        _record("pool", self._busy_since[idx])
        return pool_end(self, idx, failed=failed)

    multi_gpu_pucv_pool.MultiGpuPucvPool._device_call_end = device_call_end

    rpg_end = root_parallel_gumbel.RootParallelGumbelPool._device_step_end

    def device_step_end(self: Any, k: int) -> None:
        _record("rpg", self._busy_since[k])
        return rpg_end(self, k)

    root_parallel_gumbel.RootParallelGumbelPool._device_step_end = device_step_end

    runner_call = device_guard.DeviceCallRunner.call

    def call(self: Any, fn: Any, *, limit_s: float | None, short: bool = False) -> Any:
        started = time.monotonic()
        try:
            return runner_call(self, fn, limit_s=limit_s, short=short)
        finally:
            _record("runner", started)

    device_guard.DeviceCallRunner.call = call


def summary() -> dict[str, Any]:
    from chess_anti_engine.uci import stall_clock

    out: dict[str, Any] = {}
    for kind in list(_calls):
        rows = _settled_rows(kind)
        if not rows:
            out[kind] = {"n": 0}
            continue
        wall = np.asarray([r[0] for r in rows]) * 1000.0
        device = np.asarray([r[0] - min(r[1], stall_clock._MAX_FORGIVEN_S) for r in rows]) * 1000.0
        frozen = np.asarray([r[1] for r in rows]) * 1000.0
        out[kind] = {
            "n": int(wall.size),
            "wall_ms": {q: round(float(np.percentile(wall, p)), 2)
                        for q, p in (("p50", 50), ("p99", 99), ("p999", 99.9))} | {"max": round(float(wall.max()), 2)},
            "wall_over_250ms": int((wall > 250).sum()), "wall_over_1s": int((wall > 1000).sum()),
            "unfrozen_over_250ms": int((device > 250).sum()), "unfrozen_over_1s": int((device > 1000).sum()),
            "frozen_ms_max": round(float(frozen.max()), 2),
        }
    return out


_write_lock = threading.Lock()


def write_summary(path: str) -> None:
    """Publish one complete snapshot: written to a private temp file, then
    renamed over ``path`` under a lock, so the periodic writer and the quit /
    hard-exit write never interleave and a reader never sees half a file."""
    with _write_lock:
        text = json.dumps(summary(), indent=1)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    engine_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="JSON summary path (rewritten at quit and every --every s)")
    ap.add_argument("--every", type=float, default=10.0)
    args = ap.parse_args(own)

    def write() -> None:
        write_summary(args.out)

    def periodic() -> None:
        while True:
            time.sleep(args.every)
            write()

    instrument()
    atexit.register(write)
    threading.Thread(target=periodic, daemon=True, name="gap-probe-writer").start()
    from chess_anti_engine.uci import __main__ as uci_main

    real_hard_exit = uci_main._hard_exit

    def hard_exit(rc: int) -> None:  # a quit after a device fault skips atexit
        write()
        real_hard_exit(rc)

    uci_main._hard_exit = hard_exit
    sys.argv = ["deepfin", *engine_args]
    rc = uci_main.main()
    write()
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
