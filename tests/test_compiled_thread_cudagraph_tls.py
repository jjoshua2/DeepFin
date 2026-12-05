"""#1771: every thread that can run compiled code follows one rule.

The rule (#1755): ``torch._inductor.cudagraph_trees`` is imported on a lasting
thread before such a thread exists, and the thread bootstraps its own cudagraph
containers. #1769 applied it to the ``CUDAOwnerDispatcher`` owner and to the
threads that call ``bootstrap_cudagraph_tls``. These cases cover the
dispatcher threads that run compiled code:

* the ``CUDAOwnerDispatcher`` owner, as built by the UCI evaluator factory for a
  compiled engine (this case covered ``BatchCoalescingDispatcher``'s submitter
  until the coalescer was deleted with the walker pool, #1786);
* ``inference_threaded.ThreadedDispatcher``'s dispatcher thread (selfplay
  ``--threaded-selfplay --compile-inference``).

Each case runs in a fresh interpreter, because the module is imported once per
process. ``torch.compile`` is replaced by the identity: what is under test is
the thread wiring, not Inductor. On the thread, the probe runs Inductor's real
CUDA-graph record path (``cudagraphify_impl`` -> ``get_container`` ->
``get_obj``). On CPU that path reaches CUDA only after the thread-local lookup,
so the lookup's own outcome is observable:

* ``lookup-assert``: ``get_obj``'s assertion failed (torch 2.10, a thread that
  neither imported the module nor bootstrapped);
* ``after-lookup``: the lookup passed and the CUDA step failed.

``key`` is ``torch._C._is_key_in_tls("tree_manager_containers")`` on the thread
after the attempt: true when the thread's C++ store holds Python objects, which
its exit then drops (unowned on torch 2.10, #1755).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys, threading, time
import numpy as np
import torch

KEY = "tree_manager_containers"
MODULE = "torch._inductor.cudagraph_trees"
probe = {}


def record_probe():
    probe["imported_before_probe"] = MODULE in sys.modules
    import torch._inductor.cudagraph_trees as ct
    probe["local"] = hasattr(ct.local, KEY)
    fn = ct.cudagraphify_impl(
        lambda inputs: [inputs[0] * 2], [torch.ones(2)], (),
        device_index=0, is_backward=False, is_inference=True,
    )
    try:
        fn([torch.ones(2)])
        probe["record"] = "ok"
    except AssertionError:
        probe["record"] = "lookup-assert"
    except Exception:
        probe["record"] = "after-lookup"
    probe["key"] = torch._C._is_key_in_tls(KEY)
    probe["thread"] = threading.current_thread().name


def anchor_state():
    from chess_anti_engine import inference_dispatcher as idp
    anchor = getattr(idp, "_cudagraph_import_anchor", None)
    return None if anchor is None else [anchor.name, anchor.is_alive()]


compiled = sys.argv[2] == "compiled"
on_main = sys.argv[3] == "fresh-main"
if sys.argv[3] == "preimported":
    import torch._inductor.cudagraph_trees  # noqa: F401  (main imported it first)
torch.compile = lambda model, **kw: model
"""

_UCI_FACTORY = _PROBE + r"""
import chess_anti_engine.uci.__main__ as uci_main
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model import ModelConfig, build_model


def probe_eval(self, x, relations=None, **kw):
    name = threading.current_thread().name
    if "thread" not in probe and (name == "cuda-owner-dispatcher" or not compiled):
        if compiled:
            record_probe()
        else:
            probe["thread"] = name
    n = int(x.shape[0])
    return np.zeros((n, 1858), np.float32), np.zeros((n, 3), np.float32)


DirectGPUEvaluator.evaluate_encoded = probe_eval
uci_main._warmup_evaluator = lambda target, **kw: target.evaluate_encoded(
    np.zeros((1, 4), np.float32))
model = build_model(ModelConfig(
    input_extra_features="v1", embed_dim=16, num_layers=1, num_heads=2, ffn_mult=2.0,
))
model.eval()
build = uci_main._make_evaluator_factory(
    [model], ["cpu"], compile_mode="reduce-overhead" if compiled else None,
)
box = {}
if on_main:
    box["ev"] = build(64)
else:
    # The UCI engine builds on its ``deepfin-build`` thread.
    b = threading.Thread(target=lambda: box.__setitem__("ev", build(64)), name="deepfin-build")
    b.start()
    b.join()
ev = box["ev"]
tier = type(ev).__name__
getattr(ev, "close", lambda: None)()
print(json.dumps({"tier": tier, "probe": probe, "anchor": anchor_state(),
                  "imported_at_end": MODULE in sys.modules}))
"""

_THREADED = _PROBE + r"""
from chess_anti_engine.inference_threaded import ThreadedDispatcher
from chess_anti_engine.model import ModelConfig, build_model


def probe_compile(model, **kw):
    record_probe()
    return model


if compiled:
    torch.compile = probe_compile
model = build_model(ModelConfig(
    input_extra_features="v1", embed_dim=16, num_layers=1, num_heads=2, ffn_mult=2.0,
))
disp = ThreadedDispatcher(
    model, device="cpu", max_batch=8, compile_mode="reduce-overhead" if compiled else None,
)
deadline = time.monotonic() + 60
while compiled and "key" not in probe and time.monotonic() < deadline:
    time.sleep(0.01)
disp.shutdown()
print(json.dumps({"probe": probe, "anchor": anchor_state(),
                  "imported_at_end": MODULE in sys.modules}))
"""


def _run(script: str, *args: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script, "x", *args],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=600, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


_THREAD_OK = {"local": True, "record": "after-lookup", "key": False}


@pytest.mark.parametrize("preimported", ["fresh", "preimported", "fresh-main"])
def test_uci_compiled_owner_thread_bootstraps(preimported: str) -> None:
    got = _run(_UCI_FACTORY, "compiled", preimported)
    assert got["tier"] == "CUDAOwnerDispatcher", got
    probe = got["probe"]
    assert probe["thread"] == "cuda-owner-dispatcher", got
    # The module was imported before the owner ran anything.
    assert probe["imported_before_probe"] is True, got
    assert {k: probe[k] for k in _THREAD_OK} == _THREAD_OK, got
    if preimported == "fresh":
        # Built on the builder thread: the parked anchor did the import.
        assert got["anchor"] == ["cudagraph-import-anchor", True], got
    if preimported == "fresh-main":
        # Built on the main thread: the dispatcher imported there, before its
        # owner existed, so no anchor thread was needed.
        assert got["anchor"] is None, got


@pytest.mark.parametrize("preimported", ["fresh", "preimported"])
def test_selfplay_compiled_threaded_dispatcher_bootstraps(preimported: str) -> None:
    got = _run(_THREADED, "compiled", preimported)
    probe = got["probe"]
    assert probe["thread"] == "ThreadedDispatcher", got
    assert probe["imported_before_probe"] is True, got
    assert {k: probe[k] for k in _THREAD_OK} == _THREAD_OK, got
    # Built on the main thread (as the selfplay worker does): no anchor thread.
    assert got["anchor"] is None, got


def test_eager_dispatchers_do_not_import_inductor() -> None:
    """The rule costs nothing without compile: the Inductor import (about a
    second) stays out of the eager UCI factory and eager threaded selfplay."""
    got = _run(_UCI_FACTORY, "eager", "fresh")
    assert got["tier"] == "ThreadSafeGPUDispatcher", got
    assert got["probe"]["thread"] == "deepfin-build", got  # no owner thread when eager
    assert got["imported_at_end"] is False, got
    got = _run(_THREADED, "eager", "fresh")
    assert got["imported_at_end"] is False, got
