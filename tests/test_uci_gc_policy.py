"""The engine process's garbage collector (`uci/gc_policy.py`; #1892 and
#1897 reviews): the start-up heap frozen, `isready` collecting with the worker
free, and automatic collection kept, behind a raised generation-0 threshold.

A real engine process -- started AS the engine, ``python -m
chess_anti_engine.uci``, the only kind that installs the policy -- with a
`sitecustomize` that records, to a log, every collection (gc.callbacks:
phase, generation, objects collected) and the span of every `go` and
`isready` handler. Each `go` handler first makes ``GC_JUNK`` garbage cycles.

- Below the threshold (40 gos x 300 cycles = 12,000, against 20,000), no
  collection runs on any go -- CPython's own 2,000 would have run several --
  and the game-boundary `isready` reclaims it all.
- Above it, with no `isready` at all (an analysis GUI that never sends one),
  the garbage is still collected, automatically, each collection bounded.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from chess_anti_engine.uci import gc_policy
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]

_OBSERVER = textwrap.dedent('''
    import gc, json, os, threading, time
    _LOG = open(os.environ["GC_LOG"], "a", buffering=1)

    def _note(**kw):
        kw["t"] = time.monotonic()
        kw["thread"] = threading.current_thread().name
        _LOG.write(json.dumps(kw) + "\\n")

    def _on_gc(phase, info):
        _note(ev="gc_" + phase, gen=info["generation"], collected=info.get("collected"))

    gc.callbacks.append(_on_gc)

    from chess_anti_engine.uci import engine as _engine
    _go, _isready = _engine.Engine._handle_go, _engine.Engine._handle_isready

    _JUNK = int(os.environ["GC_JUNK"])

    def _handle_go(self, cmd):
        _note(ev="go_enter", enabled=gc.isenabled(), frozen=gc.get_freeze_count(),
              threshold=list(gc.get_threshold()))
        junk = []
        for _ in range(_JUNK):
            cell = []
            cell.append(cell)  # a cycle: only a collection frees it
            junk.append(cell)
        del junk, cell
        try:
            return _go(self, cmd)
        finally:
            _note(ev="go_exit")

    def _handle_isready(self):
        _note(ev="isready_enter")
        try:
            return _isready(self)
        finally:
            _note(ev="isready_exit")

    _engine.Engine._handle_go = _handle_go
    _engine.Engine._handle_isready = _handle_isready
''')

_GOS = 40
_JUNK_BELOW = 300  # x 40 gos = 12,000 cycles: under the 20,000 threshold
_JUNK_ABOVE = 5000  # x 20 gos = 100,000 cycles: five thresholds' worth


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from chess_anti_engine.model import ModelConfig, build_model

    root = tmp_path_factory.mktemp("gc_ckpt")
    ck = root / "checkpoint_000001"
    ck.mkdir()
    arch = {"embed_dim": 16, "num_layers": 1, "num_heads": 2, "ffn_mult": 2.0,
            "input_extra_features": "v2_threats"}
    torch.manual_seed(0)
    model = build_model(ModelConfig(kind="transformer", embed_dim=16, num_layers=1, num_heads=2,
                                    ffn_mult=2.0, input_extra_features="v2_threats"))
    torch.save({"model": model.state_dict(), "step": 0}, ck / "trainer.pt")
    (root / "params.json").write_text(json.dumps({"model": "transformer", **arch}))
    return ck


def _engine(ckpt: Path, tmp_path: Path, junk: int) -> tuple[subprocess.Popen[str], Path]:
    log = tmp_path / "gc.log"
    observer = tmp_path / "observer"
    observer.mkdir()
    (observer / "sitecustomize.py").write_text(_OBSERVER)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", GC_LOG=str(log),
               GC_JUNK=str(junk))
    env["PYTHONPATH"] = os.pathsep.join([str(observer), str(REPO), env.get("PYTHONPATH", "")])
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", str(ckpt),
         "--no-compile", "--chunk-sims", "64"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=str(tmp_path), env=gpu_free_env(env), bufsize=1,
    )
    return proc, log


def _outside_isready(session: list[dict]) -> list[dict]:
    """The collection events (start and stop) outside every isready span."""
    inside = False
    out = []
    for e in session:
        if e["ev"] == "isready_enter":
            inside = True
        elif e["ev"] == "isready_exit":
            inside = False
        elif e["ev"].startswith("gc_") and not inside:
            out.append(e)
    return out


def _collections(events: list[dict], first: int, last: int) -> list[tuple[dict, dict]]:
    """(start, stop) of every collection that starts in ``events[first:last + 1]``
    outside an isready. The stop may come after ``last``: a collection runs on
    whichever thread reaches the threshold, so one on the search thread can
    outlast the `go` handler. The interpreter runs one collection at a time, so
    the next collection event after a start is its stop, or it never stopped."""
    pairs = []
    for start in _outside_isready(events[first:last + 1]):
        if start["ev"] == "gc_start":
            after = events[events.index(start) + 1:]
            stop = next((e for e in after if e["ev"].startswith("gc_")), None)
            if stop is None or stop["ev"] != "gc_stop":
                pytest.fail(f"a collection never stopped: {start}")
            pairs.append((start, stop))
    return pairs


def test_a_collection_that_outlasts_the_last_go_is_timed_and_one_that_never_stops_fails() -> None:
    events = [{"ev": "go_enter"}, {"ev": "gc_start", "t": 1.0}, {"ev": "go_exit"}, {"ev": "gc_stop", "t": 1.25}]
    assert _collections(events, 0, 2) == [(events[1], events[3])]
    for never in (events[:3], [*events[:3], *events[1:]]):  # nothing after it; the next collection's start after it
        with pytest.raises(pytest.fail.Exception, match="never stopped"):
            _collections(never, 0, 2)


def test_no_collection_runs_on_a_go_below_the_threshold_and_isready_reclaims_it(
    ckpt: Path, tmp_path: Path,
) -> None:
    proc, log = _engine(ckpt, tmp_path, _JUNK_BELOW)
    reader = LineReader(proc)
    transcript: list[str] = []
    try:
        for line in ["uci", "debug on", "isready"]:
            send_line(proc, line)
        transcript += reader.read_until("readyok", timeout_s=300)
        for i in range(_GOS):
            send_line(proc, "position startpos" + (" moves e2e4" if i % 2 else ""))
            send_line(proc, "go nodes 8" if i % 2 else "go movetime 30")
            transcript += reader.read_until("bestmove", timeout_s=60)
        # A game boundary, as a GUI sends it: `ucinewgame` waits for the last
        # search's thread, so the `isready` after it finds the worker free and
        # collects. (An isready that arrives while that thread is still winding
        # down after its bestmove skips the collection; the next free one does it.)
        send_line(proc, "ucinewgame")
        send_line(proc, "isready")
        last = reader.read_until("readyok", timeout_s=60)
        transcript += last
        send_line(proc, "quit")
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    text = "\n".join(transcript)
    events = [json.loads(ln) for ln in log.read_text().splitlines()]
    first_go = next(i for i, e in enumerate(events) if e["ev"] == "go_enter")
    last_exit = max(i for i, e in enumerate(events) if e["ev"] == "isready_exit")
    session = events[first_go:last_exit + 1]  # (quit's teardown is not a go's clock)
    goes = [e for e in session if e["ev"] == "go_enter"]
    assert len(goes) == _GOS, text
    # No collection of any generation outside an isready, from the first go on.
    on_the_clock = _outside_isready(session)
    assert on_the_clock == [], on_the_clock[:4]
    # Settled before the first go: start-up heap frozen, automatic collection
    # kept behind the raised threshold.
    assert all(e["enabled"] for e in goes), goes[:2]
    assert all(e["frozen"] > 0 for e in goes), goes[:2]
    assert all(tuple(e["threshold"]) == gc_policy.THRESHOLDS for e in goes), goes[:2]
    # The game-boundary isready ran one full collection, which reclaimed the
    # garbage every go made, before readyok.
    stops = [e for e in session if e["ev"] == "gc_stop"]
    assert stops, session[-6:]
    assert [e["gen"] for e in stops] == [2], stops
    assert sum(e["collected"] for e in stops) >= _JUNK_BELOW * _GOS, stops
    assert any("info string gc: isready collected" in ln for ln in last), text
    # The production proof, printed at start-up from the collector's state.
    status = [ln for ln in transcript if ln.startswith(gc_policy.STATUS_PREFIX)]
    assert len(status) == 1, text
    assert "automatic collection on, thresholds 20000/10/10" in status[0], status
    assert gc_policy.status_problem(status[0]) is None, status


def test_garbage_without_any_isready_is_collected_automatically_and_boundedly(
    ckpt: Path, tmp_path: Path,
) -> None:
    """#1897 review: with `gc.disable()` nothing bounded a source of cycles
    that never meets a free `isready`. Twenty gos of 5,000 cycles each and no
    `isready` after start-up: the threshold collects them as they come, each
    collection a young-generation walk (measured 1-2 ms; bounded here at
    100 ms against the 82-264 ms full walk the freeze removed)."""
    gos = 20
    proc, log = _engine(ckpt, tmp_path, _JUNK_ABOVE)
    reader = LineReader(proc)
    transcript: list[str] = []
    try:
        for line in ["uci", "isready"]:
            send_line(proc, line)
        transcript += reader.read_until("readyok", timeout_s=300)
        for i in range(gos):
            send_line(proc, "position startpos" + (" moves e2e4" if i % 2 else ""))
            send_line(proc, "go nodes 8" if i % 2 else "go movetime 30")
            transcript += reader.read_until("bestmove", timeout_s=60)
        send_line(proc, "quit")
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    text = "\n".join(transcript)
    events = [json.loads(ln) for ln in log.read_text().splitlines()]
    first_go = next(i for i, e in enumerate(events) if e["ev"] == "go_enter")
    last_go = max(i for i, e in enumerate(events) if e["ev"] == "go_exit")
    assert sum(e["ev"] == "go_enter" for e in events[first_go:last_go + 1]) == gos, text
    # The last go brings the 100,000th cycle, so its search thread collects just
    # as the handler returns: before, across or after the last `go_exit`.
    automatic = _collections(events, first_go, last_go)
    stops = [stop for _, stop in automatic]
    # 100,000 cycles against a 20,000 threshold: at least four collections.
    assert len(stops) >= 4, automatic[:6]
    assert sum(e["collected"] for e in stops) >= 0.6 * _JUNK_ABOVE * gos, stops
    durations_ms = [1000.0 * (stop["t"] - start["t"]) for start, stop in automatic]
    assert max(durations_ms) < 100.0, durations_ms


_INSTALLED = ("info string gc policy: start-up heap frozen (179000 objects, collected in "
              "40 ms); automatic collection on, thresholds 20000/10/10; isready collects "
              "with the worker free")


def test_the_status_line_of_an_installed_policy_has_no_problem() -> None:
    assert gc_policy.status_problem(_INSTALLED) is None


@pytest.mark.parametrize(("old", "new", "problem"), [
    ("(179000 objects", "(0 objects", "not frozen"),
    ("collection on,", "collection OFF,", "automatic collection is OFF"),
    ("20000/10/10", "2000/10/10", "thresholds 2000/10/10, not 20000/10/10"),
    ("thresholds 20000/10/10", "thresholds unknown", "unreadable"),
])
def test_the_status_line_of_a_policy_not_in_force_says_what_is_missing(
    old: str, new: str, problem: str,
) -> None:
    """#1903 review: a no-op `settle_after_startup` still printed a line
    ("frozen (0 objects ...) thresholds 2000/10/10")."""
    line = _INSTALLED.replace(old, new)
    assert line != _INSTALLED
    got = gc_policy.status_problem(line)
    assert got is not None
    assert problem in got
