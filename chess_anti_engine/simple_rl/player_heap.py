"""Keep a self-play process's large buffers on its heap, so that they are reused instead of given back and faulted in anew.

A player allocates and frees arrays of 5 to 30 MB on every ply. glibc maps such a block for itself (or trims the top of the
heap when it is freed), so each one costs its page faults again, and up to half of the process's time goes to the kernel
on a loaded machine (2026-12-24, short collects: 0.39 million faults without this, 0.19 million with it). No value changes.

``keep_large_buffers`` is called first thing in every spawned player. ``facts`` says what was set and whether it acted, for
the process's ``done.json`` (and so stats.json's ``procs``), beside the page faults of its play.
"""
from __future__ import annotations

import ctypes
import resource
from typing import Any

# <malloc.h>
_M_TRIM_THRESHOLD, _M_TOP_PAD, _M_MMAP_THRESHOLD = -1, -2, -3
SETTINGS = {
    "mmap_threshold": 32 << 20,       # the most that every glibc takes: blocks up to this size come from the heap
    "trim_threshold": (1 << 31) - 1,  # mallopt takes an int: the heap's free top stays up to this size
    "top_pad": 64 << 20,              # the heap grows by this much more than was asked for
}
_PROBE_BYTES = 24 << 20  # a block that glibc by itself would map apart, below mmap_threshold

_facts: dict[str, Any] = {"set": False}


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
                                               "uordblks", "fordblks", "keepcost")]


def _acted(libc: Any) -> bool | None:
    """Whether a large block now comes from the heap and stays there when it is freed. None: this C library cannot say."""
    try:
        info = libc.mallinfo2
    except AttributeError:  # glibc before 2.33
        return None
    info.restype = _Mallinfo2
    libc.malloc.restype, libc.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
    libc.free.restype, libc.free.argtypes = None, [ctypes.c_void_p]
    mapped = info().hblks
    block = libc.malloc(_PROBE_BYTES)
    if not block:
        return False
    from_heap = info().hblks == mapped
    libc.free(block)
    return bool(from_heap and info().fordblks >= _PROBE_BYTES)


def keep_large_buffers() -> None:
    """Set this process's allocator. Never fails a player: what could not be set is in ``facts``."""
    global _facts
    try:
        libc = ctypes.CDLL(None)
        mallopt = libc.mallopt
    except (AttributeError, OSError, TypeError):
        _facts = {"set": False, "why": "this C library has no mallopt"}
        return
    taken = {name: mallopt(which, SETTINGS[name]) == 1 for name, which in
             (("mmap_threshold", _M_MMAP_THRESHOLD), ("trim_threshold", _M_TRIM_THRESHOLD), ("top_pad", _M_TOP_PAD))}
    _facts = {"set": all(taken.values()), **SETTINGS, "acted": _acted(libc)}
    if not all(taken.values()):
        _facts["refused"] = sorted(name for name, ok in taken.items() if not ok)


def page_faults() -> int:
    """The page faults of this process so far that needed no disk."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_minflt)


def facts(faults_before: int) -> dict[str, Any]:
    """What ``keep_large_buffers`` did in this process (``set`` False: it was not called), and the page faults since."""
    return {**_facts, "page_faults": page_faults() - faults_before}
