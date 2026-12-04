"""#1755: ``torch._inductor.cudagraph_trees`` is never imported by an owner thread.

At import that module stores the importing thread's ``threading.local`` dicts
in the thread's C++ thread-local store (``torch._C._stash_obj_in_tls``). On
torch 2.10 that store holds no reference of its own, so when the importing
thread ends, the dicts are freed and torch's thread-local destructor later
drops a reference to the freed memory (see
``inference_dispatcher.import_cudagraph_trees_on_lasting_thread``). The UCI
engine's first ``CUDAOwnerDispatcher`` owner thread used to be that importer,
and an evaluator rebuild or ``quit`` ends it mid-process.

Each case runs in a fresh interpreter: the module is imported once per
process, and the pytest process has usually imported it already. The
observable is the thread-local key itself, which is version independent: an
owner thread whose C++ store holds the stashed objects has
``torch._C._is_key_in_tls("tree_manager_containers")`` true.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

_SCRIPT = r"""
import json, sys, threading, time
import torch
from chess_anti_engine import inference_dispatcher as idp

KEY = "tree_manager_containers"


class Inner:
    def evaluate_encoded(self, x, **kw):
        # Runs on the owner thread.
        import torch._inductor.cudagraph_trees as ct
        return (torch._C._is_key_in_tls(KEY), hasattr(ct.local, KEY))


built_on = sys.argv[1]
box = {}


def build():
    box["d"] = idp.CUDAOwnerDispatcher(Inner())


assert "torch._inductor.cudagraph_trees" not in sys.modules, "imported before the test"
worker = {}
if built_on == "worker":
    # Multi-GPU pool workers, root-parallel groups and device-call runners
    # call the bootstrap on their own (ending) thread before any dispatcher.
    def run_worker():
        idp.bootstrap_cudagraph_tls()
        import torch._inductor.cudagraph_trees as ct
        worker["key"] = torch._C._is_key_in_tls(KEY)
        worker["local"] = hasattr(ct.local, KEY)
    w = threading.Thread(target=run_worker, name="rpg-group-0")
    w.start()
    w.join()
if built_on == "concurrent":
    # Two pool workers bootstrap at once (root-parallel group startup); the
    # anchor is slow to begin its import, so the second worker arrives after
    # the anchor exists but before the module is in ``sys.modules``.
    real_anchor_main = idp._cudagraph_import_anchor_main

    def slow_anchor_main(*args):
        time.sleep(0.5)
        real_anchor_main(*args)

    idp._cudagraph_import_anchor_main = slow_anchor_main

    def run_named(name):
        idp.bootstrap_cudagraph_tls()
        worker[name] = torch._C._is_key_in_tls(KEY)

    first = threading.Thread(target=run_named, args=("first",), name="rpg-group-0")
    first.start()
    while getattr(idp, "_cudagraph_import_anchor", None) is None and first.is_alive():
        time.sleep(0.001)
    second = threading.Thread(target=run_named, args=("second",), name="rpg-group-1")
    second.start()
    first.join()
    second.join()
if built_on == "slow-import":
    # The anchor is slow INSIDE its import (review A on #1769): a caller must
    # not proceed until the import has really finished, not merely started
    # or been marked done.
    import importlib as _real_importlib

    class SlowImportlib:
        @staticmethod
        def import_module(name, *a, **kw):
            if threading.current_thread().name == "cudagraph-import-anchor":
                time.sleep(0.5)
            return _real_importlib.import_module(name, *a, **kw)

    idp.importlib = SlowImportlib

    def run_named(name):
        idp.bootstrap_cudagraph_tls()
        worker[name] = torch._C._is_key_in_tls(KEY)

    first = threading.Thread(target=run_named, args=("first",), name="rpg-group-0")
    first.start()
    while getattr(idp, "_cudagraph_import_anchor", None) is None and first.is_alive():
        time.sleep(0.001)
    second = threading.Thread(target=run_named, args=("second",), name="rpg-group-1")
    second.start()
    first.join()
    second.join()
if built_on == "builder":
    # The UCI engine builds its startup evaluator on the ``deepfin-build``
    # thread, which ends once the build is done.
    b = threading.Thread(target=build, name="deepfin-build")
    b.start()
    b.join()
else:
    build()
d = box["d"]
owner_key, owner_local = d.evaluate_encoded(None)
owner = d._owner
# An evaluator rebuild: the new dispatcher is built, then the old one closed.
replacement = idp.CUDAOwnerDispatcher(Inner())
d.close()
replacement_key, _ = replacement.evaluate_encoded(None)
replacement.close()
anchor = getattr(idp, "_cudagraph_import_anchor", None)
time.sleep(0.05)
print(json.dumps({
    "owner_key": owner_key,
    "owner_local": owner_local,
    "owner_alive_after_close": owner.is_alive(),
    "replacement_key": replacement_key,
    "main_key": torch._C._is_key_in_tls(KEY),
    "anchor": None if anchor is None else anchor.name,
    "anchor_alive": anchor is not None and anchor.is_alive(),
    "anchor_daemon": anchor is not None and anchor.daemon,
    "worker": worker,
}))
"""


def _run(built_on: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _SCRIPT, built_on],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("built_on", ["builder", "main", "worker", "concurrent", "slow-import"])
def test_owner_threads_never_hold_the_cudagraph_tls_objects(built_on: str) -> None:
    got = _run(built_on)
    if built_on == "worker":
        assert got["worker"] == {"key": False, "local": True}, got
    if built_on in ("concurrent", "slow-import"):
        # Neither worker imported the module itself (Codex P2 and review A on #1769).
        assert got["worker"] == {"first": False, "second": False}, got
    # The owner still has its own cudagraph dicts (bootstrap), as Python
    # objects its thread state owns, but nothing in its C++ thread-local store.
    assert got["owner_local"] is True
    assert got["owner_key"] is False, got
    assert got["replacement_key"] is False, got
    # Closing still ends the owner (close semantics unchanged).
    assert got["owner_alive_after_close"] is False, got
    if built_on in ("builder", "worker", "concurrent", "slow-import"):
        # Built off the main thread: one parked daemon imported the module and
        # outlives every dispatcher.
        assert got["anchor"] == "cudagraph-import-anchor", got
        assert got["anchor_alive"] is True, got
        assert got["anchor_daemon"] is True, got
        assert got["main_key"] is False, got
    else:
        # Built on the main thread: imported there, no extra thread.
        assert got["anchor"] is None, got
        assert got["main_key"] is True, got
