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
``train_trial`` is wrapped so that the release runs on every exit from it,
including a raise before its own ``try``.

CI runs torch 2.14, whose stash takes a reference, so the paying branch would
never run there. The ``steal-shim`` mode wraps ``torch._C._stash_obj_in_tls`` so
that 2.14 behaves like 2.10 (the store keeps an unowned reference). That puts
the paying branch, and the mutants that would turn it into a new
use-after-free, under CI. The mutants are: the probe misreading "steals", the
overwrite's reference not paid, and the sentinel's reference not given (review
A on #1773).

The reference-accounting cases run in a fresh interpreter: the module is
imported once per process.
"""
from __future__ import annotations

import inspect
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


class TrialDied(Exception):
    pass


class ExplodingConfig(dict):
    # ``train_trial``'s first use of its config, before its own ``try``.
    def get(self, *args, **kwargs):
        raise TrialDied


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
    if via == "train_trial":
        # The production entry point, ending by a raise before its own ``try``.
        from chess_anti_engine.tune.trainable import train_trial
        try:
            train_trial(ExplodingConfig())
        except TrialDied:
            pass
        else:
            raise AssertionError("train_trial did not raise")
    else:
        from chess_anti_engine.inference_dispatcher import release_cudagraph_tls_stash
        release_cudagraph_tls_stash()
        release_cudagraph_tls_stash()  # idempotent
    out["dropped"] = before - sys.getrefcount(d)
    from chess_anti_engine import inference_dispatcher as idp
    out["steals"] = idp._stash_steals_by_fn[torch._C._stash_obj_in_tls]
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


def _run(script: str, *args: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script, *args],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=600, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("stash_mode", ["native", "steal-shim"])
@pytest.mark.parametrize("via", ["release", "train_trial"])
def test_trial_thread_releases_its_stash_with_exact_references(via: str, stash_mode: str) -> None:
    got = _run(_SCRIPT, via, stash_mode)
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


_WRAPPED_PROBE_THEN_REAL = r"""
import ctypes, json, os, sys, threading, time, weakref
import torch

stash_mode = sys.argv[1]
if stash_mode == "steal-shim":
    real_stash = torch._C._stash_obj_in_tls

    def stealing_stash(key, obj):
        before = sys.getrefcount(obj)
        real_stash(key, obj)
        if sys.getrefcount(obj) > before:
            ctypes.pythonapi.Py_DecRef(ctypes.py_object(obj))

    torch._C._stash_obj_in_tls = stealing_stash

from chess_anti_engine import inference_dispatcher as idp

# Phase 1, the shape of the RNG test before #1778's fix: the first release in
# the process runs while a wrapper that keeps its own reference is bound over
# the stash, so the probe runs through that wrapper.
native = torch._C._stash_obj_in_tls
holder = []


def keep(key, obj):
    holder.append(obj)
    native(key, obj)


def wrapped_thread():
    d = {}
    # Leaked: phase 1 is the broken shape, and its damage must not free
    # anything phase 2 or the collector could touch.
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(d))
    torch._C._stash_obj_in_tls("tree_manager_containers", d)
    idp.release_cudagraph_tls_stash()


torch._C._stash_obj_in_tls = keep
try:
    t = threading.Thread(target=wrapped_thread)
    t.start()
    t.join()
finally:
    torch._C._stash_obj_in_tls = native
time.sleep(0.2)


class Canary:
    pass


out = {}


def trial_thread():
    # Phase 2: a real trial thread, the wrapper long gone.
    import torch._inductor.cudagraph_trees as ct
    d = ct.local.tree_manager_containers
    canary = Canary()
    d[0] = canary
    out["weak"] = weakref.ref(canary)
    before = sys.getrefcount(d)
    idp.release_cudagraph_tls_stash()
    out["dropped"] = before - sys.getrefcount(d)
    out["alive_after_release"] = out["weak"]() is not None


t = threading.Thread(target=trial_thread, name="RunnerThread")
t.start()
t.join()
time.sleep(0.2)
print(json.dumps({
    "steals_through_wrapper": idp._stash_steals_by_fn[keep],
    "steals": idp._stash_steals_by_fn[torch._C._stash_obj_in_tls],
    "dropped": out["dropped"],
    "alive_after_release": out["alive_after_release"],
    "freed_with_thread": out["weak"]() is None,
}), flush=True)
os._exit(0)  # phase 1's objects are deliberately damaged: skip teardown
"""


@pytest.mark.parametrize("stash_mode", ["native", "steal-shim"])
def test_a_probe_through_a_wrapper_does_not_decide_a_later_real_release(stash_mode: str) -> None:
    """Codex P2 / review A on #1778. A probe that ran through a wrapper keeping
    its own reference reads "takes a reference". If that answer were cached for
    the process, a later release through the native stash of torch < 2.12 would
    skip paying the overwrite's reference and drop one the store never owned:
    a use-after-free. The answer belongs to the binding it measured."""
    got = _run(_WRAPPED_PROBE_THEN_REAL, stash_mode)
    assert got["steals_through_wrapper"] is False, got  # the wrapper's own answer
    if stash_mode == "steal-shim":
        assert got["steals"] is True, got
    assert got["dropped"] == (0 if got["steals"] else 1), got
    assert got["alive_after_release"] is True, got
    assert got["freed_with_thread"] is True, got


_NO_STASH = r"""
import json, sys, threading
from chess_anti_engine.tune.trainable import train_trial


class TrialDied(Exception):
    pass


class ExplodingConfig(dict):
    def get(self, *args, **kwargs):
        raise TrialDied


def run():
    try:
        train_trial(ExplodingConfig())
    except TrialDied:
        pass

t = threading.Thread(target=run)
t.start()
t.join()
from chess_anti_engine import inference_dispatcher as idp
print(json.dumps({
    "inductor_imported": "torch._inductor.cudagraph_trees" in sys.modules,
    "probed": bool(idp._stash_steals_by_fn),
    "sentinels": len(idp._stash_sentinels),
}))
"""


def test_a_trial_that_never_compiled_releases_nothing() -> None:
    """No compile (or no cudagraphs): nothing is stashed, so the release returns
    at once. It imports no Inductor, runs no probe and creates no sentinel."""
    got = _run(_NO_STASH)
    assert got == {"inductor_imported": False, "probed": False, "sentinels": 0}, got


class _TrialDied(Exception):
    pass


class _ExplodingConfig(dict):
    def get(self, *_args, **_kwargs):  # train_trial's first use of its config
        raise _TrialDied("the trial's own failure")


def test_train_trial_keeps_the_name_and_signature_ray_reads() -> None:
    """Ray names trial dirs ``train_trial_*`` after the function and reads its
    signature; the wrapper must keep both, and the source-inspection tests read
    the wrapped function's source."""
    assert trainable.train_trial.__name__ == "train_trial"
    assert list(inspect.signature(trainable.train_trial).parameters) == ["config"]
    assert "def train_trial(config: dict):" in inspect.getsource(trainable.train_trial)


def test_a_raising_release_does_not_mask_the_trial_exception(monkeypatch, caplog) -> None:
    """The release runs while ``train_trial``'s own exception may be unwinding:
    a release that raised there would replace it. It is logged instead."""
    def boom() -> None:
        raise RuntimeError("release boom")

    monkeypatch.setattr(inference_dispatcher, "release_cudagraph_tls_stash", boom)
    with caplog.at_level("ERROR"), pytest.raises(_TrialDied, match="the trial's own failure"):
        trainable.train_trial(_ExplodingConfig())
    assert any("cudagraph TLS stash" in r.getMessage() for r in caplog.records)

    # And on a clean exit it neither raises nor changes the return value.
    @trainable._releases_cudagraph_tls_stash_on_exit
    def finishes() -> str:
        return "done"

    assert finishes() == "done"


def test_release_does_not_touch_any_rng_stream() -> None:
    """It runs at trial end only and uses no randomness: the Python, NumPy and
    torch generator states are unchanged across it, on a thread that holds the
    stash. Nothing is bound over the stash here (an earlier form did that, and
    its probe answer then decided later releases in the same process)."""
    states: dict[str, object] = {}
    keep_alive: list[object] = []

    def run() -> None:
        stashed: dict[object, object] = {}
        keep_alive.append(stashed)  # the release pays for the store's entry either way
        torch._C._stash_obj_in_tls("tree_manager_containers", stashed)
        before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone())
        inference_dispatcher.release_cudagraph_tls_stash()
        after = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state().clone())
        states["same"] = (
            before[0] == after[0] and before[1] == after[1] and bool(torch.equal(before[2], after[2]))
        )

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert states["same"] is True
