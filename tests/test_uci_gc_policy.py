"""The engine process never runs a cyclic collection on a move's clock
(`uci/gc_policy.py`, #1892 review).

A real engine process (`uci/cli.py`) with a driver that records, to a log,
every collection (gc.callbacks: phase, generation, objects collected) and the
span of every `go` and `isready` handler. Each `go` handler first makes 3000
garbage cycles -- four times the generation-0 threshold -- so a collector left
on its own WOULD collect inside the go.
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

from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]

_DRIVER = textwrap.dedent('''
    import gc, json, os, sys, threading, time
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

    def _handle_go(self, cmd):
        _note(ev="go_enter", enabled=gc.isenabled(), frozen=gc.get_freeze_count())
        junk = []
        for _ in range(3000):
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

    from chess_anti_engine.uci.cli import main
    sys.argv = ["deepfin", *sys.argv[1:]]
    raise SystemExit(main())
''')

_GOS = 40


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


def test_no_collection_runs_on_a_go_and_isready_reclaims_the_garbage(ckpt: Path, tmp_path: Path) -> None:
    log = tmp_path / "gc.log"
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", GC_LOG=str(log))
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(driver), "--checkpoint", str(ckpt), "--no-compile",
         "--chunk-sims", "64"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=str(tmp_path), env=gpu_free_env(env), bufsize=1,
    )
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
    session = events[first_go:]
    goes = [e for e in session if e["ev"] == "go_enter"]
    assert len(goes) == _GOS, text
    # No collection of any generation from the first go to the last isready.
    final_isready = max(i for i, e in enumerate(session) if e["ev"] == "isready_enter")
    on_the_clock = [e for e in session[:final_isready] if e["ev"].startswith("gc_")]
    assert on_the_clock == [], on_the_clock[:4]
    # Settled before the first go: automatic collection off, start-up heap frozen.
    assert all(not e["enabled"] for e in goes), goes[:2]
    assert all(e["frozen"] > 0 for e in goes), goes[:2]
    # That isready collected the garbage every go made, before readyok.
    window = session[final_isready:]
    end = next(i for i, e in enumerate(window) if e["ev"] == "isready_exit")
    stops = [e for e in window[:end] if e["ev"] == "gc_stop"]
    assert [e["gen"] for e in stops] == [2], window[:end + 1]
    assert stops[0]["collected"] >= 3000 * _GOS, stops
    assert any("info string gc: isready collected" in ln for ln in last), text
