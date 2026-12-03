"""``scripts/uci_device_call_gaps.py`` (the #1706 GPU measurement) runs the real
entry point and reports every instrumented call kind; checked here on CPU devices."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests._child_env import gpu_free_env
from tests.test_uci_degrade_gaps_subprocess import _tiny_checkpoint

_REPO = Path(__file__).resolve().parents[1]


def test_the_gap_probe_reports_pool_and_primary_calls(tmp_path: Path) -> None:
    ckpt = _tiny_checkpoint(tmp_path)
    out = tmp_path / "gaps.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(_REPO))
    proc = subprocess.Popen(
        [sys.executable, str(_REPO / "scripts" / "uci_device_call_gaps.py"), "--out", str(out), "--",
         "--checkpoint", str(ckpt), "--no-compile", "--chunk-sims", "64", "--devices", "cpu,cpu"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        env=gpu_free_env(env), cwd=str(tmp_path),
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    try:
        proc.stdin.write("uci\nisready\nposition startpos\ngo nodes 300\n")
        proc.stdin.flush()
        seen = []
        for line in proc.stdout:  # bounded by the communicate timeout below if the engine hangs
            seen.append(line)
            if line.startswith("bestmove "):
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        _rest, err = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert any(ln.startswith("bestmove ") for ln in seen), "".join(seen)[-3000:]
    assert proc.returncode == 0, err[-3000:]
    got = json.loads(out.read_text())
    assert got["pool"]["n"] > 0, got
    assert got["runner"]["n"] > 0, got  # the guarded primary's root evaluation
    assert got["pool"]["wall_over_1s"] >= got["pool"]["unfrozen_over_1s"]


def test_a_freeze_noted_after_the_call_ended_is_still_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex on 7a44f308c: a worker can finish a call before the watcher that
    will note the freeze it sat in wakes; the probe must not fix the call's
    frozen time at its end."""
    from chess_anti_engine.uci import stall_clock
    from scripts import uci_device_call_gaps as probe

    monkeypatch.setattr(probe, "_calls", {"pool": [], "rpg": [], "runner": []})
    now = time.monotonic()
    probe._record("pool", now - 1.5)                      # the call ends first ...
    stall_clock.note_late_wake(now - 1.5, 0.0, now)       # ... then the watcher reports the freeze
    got = probe.summary()["pool"]
    assert got["wall_over_1s"] == 1
    assert got["unfrozen_over_1s"] == 0


def test_a_slow_snapshot_never_corrupts_a_newer_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex on a2bb66f7f: the periodic writer and the quit write raced on one
    file; a short snapshot finishing after a long one left the long one's tail
    behind (invalid JSON). The first snapshot here is short and slow, the
    second long and fast."""
    from scripts import uci_device_call_gaps as probe

    calls = [0]

    def summary() -> dict[str, object]:
        calls[0] += 1
        if calls[0] == 1:
            time.sleep(0.4)
            return {"n": 1}
        return {"n": 2, "pad": "x" * 4096}

    monkeypatch.setattr(probe, "summary", summary)
    out = tmp_path / "gaps.json"
    first = threading.Thread(target=probe.write_summary, args=(str(out),))
    first.start()
    time.sleep(0.1)
    probe.write_summary(str(out))
    first.join(5)
    json.loads(out.read_text())  # a complete snapshot, whichever won
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gaps.json"]
