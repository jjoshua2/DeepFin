"""Side branch only: a reviewer's questions to the trainer that holds its memory and to its test on the card."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import held_memory
from chess_anti_engine.simple_rl.held_memory import MIB, HeldMemory
from tests.held_stand_in import LearnsOnACard
from tests.test_trainer_holds import _learns
from tests.test_trainer_holds_rehearsal import REPO, TOOL, _until, made, starts, tool  # noqa: F401

_FIXTURES = (made, starts, tool)


# ── A request that the driver refuses ──────────────────────────────────────


@pytest.mark.parametrize("what", ["pinned", "small", "large"])
def test_a_refused_request_ends_the_learn_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    """Not a second update on the same rows, no stamp that lets others begin, nothing sealed, and nothing of the memory is kept."""
    from chess_anti_engine.simple_rl import learn

    cards: list[Any] = []
    did: list[str] = []

    class Refuses(LearnsOnACard):
        def __init__(self, device: str = "cpu") -> None:
            super().__init__(device)
            self.n = {"pinned": 0, "small": 0, "large": 0}
            cards.append(self)

        def _one(self, kind: str) -> None:
            self.n[kind] += 1
            if kind == what and self.n[kind] == 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate")

        def pinned(self, size: int) -> Any:
            self._one("pinned")
            return super().pinned(size)

        def block(self, size: int) -> Any:
            self._one("small" if size <= MIB else "large")
            return super().block(size)

    build = learn.build_trainer

    def built(*a: Any, **kw: Any) -> Any:
        trainer = build(*a, **kw)
        trainer.opt.register_step_post_hook(lambda *_: did.append("update"))
        return trainer

    monkeypatch.setattr(held_memory, "Card", Refuses)
    monkeypatch.setattr(learn, "build_trainer", built)
    monkeypatch.setattr(learn, "stamp", lambda phase, **_: did.append(phase))
    held = HeldMemory()
    with pytest.raises(RuntimeError, match="out of memory") as e:
        _learns(tmp_path, held)
    print(type(e.value).__name__, e.value)
    assert did.count("update") == 1
    assert "first_update" not in did
    assert held.taken is None
    assert not (tmp_path / "run/gen_0001/train/manifest.json").exists()
    del e
    import gc

    gc.collect()
    pieces = [piece for pool in cards[0]._pools.values() for segment in pool.segments for piece in segment]
    assert all(piece[2] for piece in pieces)
    assert what == "pinned" or pieces


def test_a_request_between_two_updates_is_in_the_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a whole learn step, at its third update."""
    from chess_anti_engine.simple_rl import learn

    cards: list[Any] = []
    kept: list[Any] = []
    n = 0
    build = learn.build_trainer

    def card(device: str) -> LearnsOnACard:
        cards.append(LearnsOnACard(device))
        return cards[-1]

    def after(*_: Any) -> None:
        nonlocal n
        n += 1
        if n == 3:
            kept.append(cards[0].block(3 << 30))

    def built(*a: Any, **kw: Any) -> Any:
        trainer = build(*a, **kw)
        trainer.opt.register_step_post_hook(after)
        return trainer

    monkeypatch.setattr(held_memory, "Card", card)
    monkeypatch.setattr(learn, "build_trainer", built)
    said = _learns(tmp_path, HeldMemory())[1]
    assert said["updates"] >= 4
    assert said["trainer_holds"]["asked_since"] == {"card": 1, "pinned": 0}


# ── The test on the card ───────────────────────────────────────────────────


def _rows(out: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]


def _trainer(out: Path) -> int:
    return next(r["pid"] for r in _rows(out) if r["what"] == "starts" and r["role"] == "trainer")


def _stops(pid: int, sid: int, sig: int) -> None:
    assert os.getsid(pid) == sid
    os.kill(pid, sig)


def test_a_trainer_that_stands_is_seen_and_the_play_breaks_off_for_it(starts: Any, tool: Any, tmp_path: Path) -> None:  # noqa: F811
    """It is stopped from outside, so its first thread does not run, as in the driver. The players rest, it goes on, they play on, and the test comes to its end."""
    out = tmp_path / "run"
    p = starts(out)
    _until(p, (out / "go").exists)
    _stops(_trainer(out), p.pid, signal.SIGSTOP)
    _until(p, lambda: any(r["what"] == "break" and r["at"] == "all rest" for r in _rows(out)))
    _stops(_trainer(out), p.pid, signal.SIGCONT)
    said = p.communicate(timeout=400)[0].decode()
    print(said)
    d = json.loads((out / "decision.json").read_text())
    assert d["breaks"] == 1
    assert len(d["at_rest"]) >= 1
    assert d["left"] == []
    assert d["word"] == "GO ON", d["notes"]
    ends = next(r for r in _rows(out) if r["what"] == "ends")
    assert any(5.5 < b - a < 13 for a, b, _ in ends["stands"]), ends["stands"]
    assert [s["done"] for s in d["steps"]] == [True] * 8


def test_a_trainer_that_never_goes_on_ends_the_test(starts: Any, tool: Any, tmp_path: Path) -> None:  # noqa: F811
    out = tmp_path / "run"
    p = starts(out)
    _until(p, (out / "go").exists)
    _stops(_trainer(out), p.pid, signal.SIGSTOP)
    said = p.communicate(timeout=120)[0].decode()
    print(said)
    assert "a request was not answered beside players at rest either" in said
    assert "nobody of the test is left, and the card is free" in said
    assert tool.of_session(p.pid) == []
    assert p.returncode == 1


def test_a_conductor_that_is_stopped_does_not_keep_the_others(starts: Any, tool: Any, tmp_path: Path) -> None:  # noqa: F811
    """Their own timers end them."""
    out = tmp_path / "run"
    p = starts(out, "--minutes", "0.5")
    _until(p, (out / "go").exists)
    others = tool.of_session(p.pid)
    assert len(others) >= 3
    begun = time.monotonic()
    os.kill(p.pid, signal.SIGSTOP)
    try:
        while tool.of_session(p.pid) and time.monotonic() - begun < 60:
            time.sleep(0.2)
        left, after = tool.of_session(p.pid), time.monotonic() - begun
        print("left", left, "after", after)
        assert left == []
        assert after < 40
    finally:
        os.kill(p.pid, signal.SIGCONT)
    said = p.communicate(timeout=60)[0].decode()
    print(said)
    assert "nobody of the test is left" in said


@pytest.mark.parametrize("how", ["taken away", "laid"])
def test_the_owners_marker_when_it_goes_and_when_it_comes(starts: Any, tool: Any, tmp_path: Path, how: str) -> None:  # noqa: F811
    out, marker = tmp_path / "run", tmp_path / "MARKER"
    if how == "taken away":
        marker.touch()
    p = starts(out, "--marker", str(marker), "--was", tool.mark_of(str(marker)))
    _until(p, (out / "go").exists)
    begun = time.monotonic()
    if how == "laid":
        marker.touch()
    else:
        marker.unlink()
    said = p.communicate(timeout=60)[0].decode()
    assert time.monotonic() - begun < 10
    assert "the owner's marker has changed" in said
    assert tool.of_session(p.pid) == []


def test_without_a_card_the_real_way_in_ends_without_anybody_left(made: Path, tool: Any, tmp_path: Path) -> None:  # noqa: F811
    """The path through the GPU gate, which no rehearsal takes. This machine has no card, so the gate lets it through and the trainer finds none."""
    out = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    p = subprocess.run(["setsid", "--wait", sys.executable, "-B", str(TOOL), "run", "--inputs", str(made), "--out", str(out), "--code", str(REPO), "--least-gib", "1"],
                       env=env, capture_output=True, text=True, timeout=300, check=False)
    print(p.stdout, p.stderr[-2000:], (out / "logs/trainer.log").read_text()[-1500:] if (out / "logs/trainer.log").exists() else "no trainer", sep="\n")
    assert "gpu_gate: trainer_holds: OK no-gpu" in p.stderr
    assert "the trainer ended with 1" in p.stdout
    assert "nobody of the test is left" in p.stdout
    assert p.returncode == 1


def test_two_long_waits_at_two_places(tool: Any) -> None:  # noqa: F811
    from tests.test_trainer_holds_record import _run

    out = _run(tool, {"short-110": {"rebuild": (0, 0, 80.0)}, "whole": {"readings": (0, 0, 80.0)}}).word()
    print(out["word"], out["long"], out["notes"])
    assert out["word"] != "GO ON"
