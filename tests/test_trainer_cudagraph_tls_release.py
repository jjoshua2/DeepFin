"""#1771: the trial's training thread releases its cudagraph TLS stash before it ends.

``train_trial`` runs on Ray's function-trainable runner thread. With a cudagraph
compile mode that thread imports ``torch._inductor.cudagraph_trees``, so the
module stashes the thread's ``threading.local`` dicts in its C++ thread-local
store (``torch._C._stash_obj_in_tls``). On torch < 2.12 that store holds no
reference (#1755): when the thread ends, its thread-local destructor drops a
reference to dicts its thread state already freed. A training thread needs the
stash (autograd copies it to the backward's device threads), so instead of
never stashing, it releases the stash at trial cleanup:
``release_cudagraph_tls_stash`` points the keys at process-lifetime sentinels,
paying the reference the overwrite drops on a torch whose stash takes none.

CI runs torch 2.14, whose stash takes a reference, so the paying branch would
never run there. The ``steal-shim`` mode wraps ``torch._C._stash_obj_in_tls`` so
that 2.14 behaves like 2.10 (the store keeps an unowned reference). That puts
the paying branch, and the mutants that would turn it into a new
use-after-free, under CI. The mutants are: the probe misreading "steals", the
overwrite's reference not paid, and the sentinel's reference not given (review
A on #1773).

Each case runs in a fresh interpreter: the module is imported once per process.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from chess_anti_engine import inference_dispatcher
from chess_anti_engine.tune import trainable

_REPO = Path(__file__).resolve().parents[1]

_SCRIPT = r"""
import ctypes, json, sys, threading, time, weakref
import torch

KEY = "tree_manager_containers"
via, stash_mode = sys.argv[1], sys.argv[2]

if stash_mode == "steal-shim":
    # Make a torch whose stash takes a reference behave like torch < 2.12,
    # whose stash keeps an unowned one. Installed before anything stashes.
    real_stash = torch._C._stash_obj_in_tls

    def stealing_stash(key, obj):
        before = sys.getrefcount(obj)
        real_stash(key, obj)
        if sys.getrefcount(obj) > before:
            ctypes.pythonapi.Py_DecRef(ctypes.py_object(obj))

    torch._C._stash_obj_in_tls = stealing_stash


class Canary:
    pass


out = {}


def trial_thread():
    # The trial thread compiled and trained: it imported the module, so the
    # module stashed this thread's dicts in its C++ store.
    import torch._inductor.cudagraph_trees as ct
    d = ct.local.tree_manager_containers
    canary = Canary()
    d[0] = canary
    out["weak"] = weakref.ref(canary)
    out["key_before"] = torch._C._is_key_in_tls(KEY)
    before = sys.getrefcount(d)
    if via == "cleanup":
        from chess_anti_engine.tune.trainable import _cleanup_trial_resources
        _cleanup_trial_resources(
            shard_prefetcher=None, async_test_eval=None, distributed_worker_procs=[],
            distributed_inference_broker_proc=None, sf=None, eval_sf=None,
        )
    else:
        from chess_anti_engine.inference_dispatcher import release_cudagraph_tls_stash
        release_cudagraph_tls_stash()
        release_cudagraph_tls_stash()  # idempotent
    out["dropped"] = before - sys.getrefcount(d)
    from chess_anti_engine import inference_dispatcher as idp
    out["steals"] = idp._stash_takes_no_reference
    out["stash_is_sentinel"] = (
        torch._C._get_obj_in_tls(KEY) is idp._stash_sentinels.get(KEY, object())
    )
    out["alive_after_release"] = out["weak"]() is not None


t = threading.Thread(target=trial_thread, name="RunnerThread")
t.start()
t.join()
time.sleep(0.2)  # the OS thread's exit (its TLS destructor) is after join
from chess_anti_engine import inference_dispatcher as idp
print(json.dumps({
    "key_before": out["key_before"],
    "steals": out["steals"],
    "dropped": out["dropped"],
    "stash_is_sentinel": out["stash_is_sentinel"],
    "alive_after_release": out["alive_after_release"],
    "freed_with_thread": out["weak"]() is None,
    # Held only by the module's registries (+1 for getrefcount's argument):
    # the TLS destructor consumed exactly the reference it was given.
    "sentinel_refs_after_exit": sys.getrefcount(idp._stash_sentinels[KEY]),
    "probe_refs_after_exit": sys.getrefcount(idp._stash_lasting[0]),
}))
"""


def _run(*args: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _SCRIPT, *args],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=600, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("stash_mode", ["native", "steal-shim"])
@pytest.mark.parametrize("via", ["release", "cleanup"])
def test_trial_thread_releases_its_stash_with_exact_references(via: str, stash_mode: str) -> None:
    got = _run(via, stash_mode)
    assert got["key_before"] is True, got
    if stash_mode == "steal-shim":
        # The shim must really make the store steal, or this case tests nothing.
        assert got["steals"] is True, got
    assert got["stash_is_sentinel"] is True, got
    # The overwrite dropped exactly the store's own reference: none when the
    # stash takes none (< 2.12, or the shim), one otherwise.
    assert got["dropped"] == (0 if got["steals"] else 1), got
    # The thread's dicts outlive the release (its thread state owns them) and
    # are freed with the thread, not inside its TLS destructor.
    assert got["alive_after_release"] is True, got
    assert got["freed_with_thread"] is True, got
    assert got["sentinel_refs_after_exit"] == 2, got
    assert got["probe_refs_after_exit"] == 2, got


_NO_STASH = r"""
import json, sys, threading
from chess_anti_engine.tune.trainable import _cleanup_trial_resources

def run():
    _cleanup_trial_resources(
        shard_prefetcher=None, async_test_eval=None, distributed_worker_procs=[],
        distributed_inference_broker_proc=None, sf=None, eval_sf=None,
    )

t = threading.Thread(target=run)
t.start()
t.join()
from chess_anti_engine import inference_dispatcher as idp
print(json.dumps({
    "inductor_imported": "torch._inductor.cudagraph_trees" in sys.modules,
    "probed": idp._stash_takes_no_reference is not None,
    "sentinels": len(idp._stash_sentinels),
}))
"""


def test_cleanup_on_a_trial_that_never_compiled_is_a_no_op() -> None:
    """No compile (or no cudagraphs): nothing is stashed, so the release returns
    at once. It imports no Inductor, runs no probe and creates no sentinel."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _NO_STASH], cwd=_REPO, env=env,
        capture_output=True, text=True, timeout=600, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert got == {"inductor_imported": False, "probed": False, "sentinels": 0}, got


def _cleanup() -> None:
    trainable._cleanup_trial_resources(
        shard_prefetcher=None, async_test_eval=None, distributed_worker_procs=[],
        distributed_inference_broker_proc=None, sf=None, eval_sf=None,
    )


def test_a_raising_release_does_not_mask_the_trial_exception(monkeypatch, caplog) -> None:
    """The cleanup runs in ``train_trial``'s ``finally``: a release that raised
    there would replace the exception already unwinding. It is logged instead."""
    def boom() -> None:
        raise RuntimeError("release boom")

    monkeypatch.setattr(inference_dispatcher, "release_cudagraph_tls_stash", boom)
    def trial_that_fails() -> None:
        try:
            raise ValueError("the trial's own failure")
        finally:
            _cleanup()  # as in ``train_trial``'s ``finally``

    with caplog.at_level("ERROR"), pytest.raises(ValueError, match="the trial's own failure"):
        trial_that_fails()
    assert any("cudagraph TLS stash" in r.getMessage() for r in caplog.records)
    _cleanup()  # and on a clean exit it does not raise either


def test_release_does_not_touch_any_rng_stream() -> None:
    """It runs at trial cleanup only and uses no randomness: the Python, NumPy
    and torch generator states are unchanged across it, on a thread that holds
    the stash."""
    states: dict[str, object] = {}

    def run() -> None:
        torch._C._stash_obj_in_tls("tree_manager_containers", {})  # a stash to release
        before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone())
        inference_dispatcher.release_cudagraph_tls_stash()
        after = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone())
        states["same"] = (
            before[0] == after[0] and before[1] == after[1] and bool(torch.equal(before[2], after[2]))
        )

    holder: list[object] = []
    # Keep the stashed dict alive for the process whatever this torch's stash
    # semantics: this is an RNG test, not a reference test.
    real = torch._C._stash_obj_in_tls

    def keep(key: str, obj: object) -> None:
        holder.append(obj)
        real(key, obj)

    torch._C._stash_obj_in_tls = keep
    try:
        t = threading.Thread(target=run)
        t.start()
        t.join()
    finally:
        torch._C._stash_obj_in_tls = real
    assert states["same"] is True
