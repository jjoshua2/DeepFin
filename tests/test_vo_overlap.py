"""CPU checks of overlapped validation in VN's supervisor (scripts/vn_control.py, run here through VO's): a generation's
validation runs while the next job starts, and a generation child consumes and writes nothing before the job
dispatched before it has passed. The walk is VO's small synthetic schedule with the supervisor's own launch, its
polling, stops and records; each child is a thread in this process that does what a child does at the supervisor's
boundaries (its admission line, the real child's wait for the marker, its completion file). No process is started
and nothing is signalled: the supervisor's ``child_running`` and ``stop_child_group`` are replaced.
"""

from __future__ import annotations

import collections
import itertools
import json
import os
import re
import signal
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts import rl_vn_phase, vm_control, vn_control, vo_control
from scripts.tied_prepare import sha, write
from tests import test_vn as vnt
from tests import test_vo as vot

host = vot.host  # VO's synthetic host and small table (autouse fixtures of tests/test_vo.py)
l_off = vot.l_off
f_on = vot.f_on
l_on = vot.l_on
WALK = vot.WALK  # M and H: M-5 then M-6 is one line twice, M-6 then H-4 two lines
WALK_F = ["I", *(f"{x}-{g}" for g in range(5, 11) for x in ("M", "F"))]  # VO's own roster: M and F alternate
REFUSED_LOG = ("gpu_gate: rl_vo_phase: REFUSED: busy\ngpu_gate: rl_vo_phase: refused to start GPU work\n"
               "VO_GATE_REFUSED\n")
_SLEEP = time.sleep  # the real one: a hook's pause is not a poll


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Every poll here is a hundredth of a second: the supervisor's, the waiting child's."""
    real = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: real(min(s, 0.01)))


@pytest.fixture
def overlap(monkeypatch):
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)  # a hang in a broken build ends the test


class _Halted(Exception):
    """The supervisor stopped this child (its stop_child_group)."""


class _Proc:
    """A child, on a thread: its admission, then in an overlapped run the real child's wait for the marker
    (rl_vn_phase.validated_before_use), then its outputs and the completion file a finished child writes."""

    def __init__(self, walk: _Run, request: dict, out: Any) -> None:
        self.walk, self.request, self.fd = walk, request, out.fileno()
        self.returncode: int | None = None
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.main, name=f"child {request['label']}", daemon=True)

    def check(self) -> None:
        if self.halt.is_set():
            raise _Halted

    def main(self) -> None:
        w, label, code = self.walk, self.request["label"], 1
        try:
            if label in w.dies:
                w.dies.discard(label)
                w.started[label].set()
                return
            if label in w.refuses:
                w.refuses.discard(label)
                os.write(self.fd, REFUSED_LOG.encode())
                w.started[label].set()
                code = 8
                return
            os.write(self.fd, vot.OK_LOG.encode())
            w.mark("start", label)
            w.started[label].set()
            spec = next(j for j in vo_control.Run.planned(w.si) if j["label"] == label)
            if spec["kind"] == "generation" and w.si.get("overlap_validation"):
                os.write(self.fd, (rl_vn_phase.validated_before_use(w.run, label, "VO") + "\n").encode())
            self.check()
            w.mark("work", label)
            dest = vm_control.job_dest(w.run, spec)
            target = dest / vm_control.completion_file(spec)
            target.parent.mkdir(parents=True, exist_ok=True)
            if label in w.rejects:
                (dest / vn_control.INVALID).write_text("{}")
                code = vn_control.EXIT_INVALID
                return
            if spec["kind"] == "generation":
                (dest / "collect").mkdir()
                (dest / "collect/games.jsonl").write_text(json.dumps({"of": w.si["source"][spec["line"]]}) + "\n")
            self.check()
            target.write_text("{}")
            w.mark("sealed", label)
            code = 0
        except _Halted:
            code = -15
        finally:
            self.returncode = code


class _Run(vot._Walk):
    """VO's walk (tests/test_vo.py) with the supervisor's own launch in place of the simulated one, and a
    validation that records when it ran and runs a test's one-shot ``hooks[label]`` (to block, fail or crash).
    ``dies``: jobs whose child ends once by itself before its admission (exit 1); ``refuses``: jobs whose child's gate
    refuses once (exit 8); ``rejects``: jobs whose child's own check rejects its output; ``lose``: jobs in which the
    supervisor is lost once, when their child has ended."""

    def __init__(self, tmp_path: Path, wrong: dict[str, int] | None = None) -> None:
        super().__init__(tmp_path)
        self.wrong = wrong or {}
        if self.si.get("overlap_validation"):
            (self.run / vn_control.VALIDATED).mkdir()
        self.events: list[tuple[str, str, int]] = []
        self.started: collections.defaultdict[str, threading.Event] = collections.defaultdict(threading.Event)
        self.procs: dict[str, _Proc] = {}
        self.hooks: dict[str, Any] = {}
        self.dies: set[str] = set()
        self.refuses: set[str] = set()
        self.rejects: set[str] = set()
        self.lose: set[str] = set()
        self.patches = [p for p in self.patches if p.attribute not in ("launch", "check_generation")] + [
            patch.object(vo_control.vo_checks, "check_generation", self.audit),
            patch.object(vn_control.subprocess, "Popen", self.popen),
            patch.object(vn_control, "child_running", lambda child: child.thread.is_alive()),
            patch.object(vn_control, "stop_child_group", self.stop),
            patch.object(rl_vn_phase, "_controls", lambda run, label: self.procs[label].check()),
        ]

    def mark(self, kind: str, label: str) -> None:
        self.events.append((kind, label, time.monotonic_ns()))

    def at(self, kind: str, label: str) -> int:
        """The first such event: a recount validates every generation again."""
        return next(t for k, x, t in self.events if (k, x) == (kind, label))

    def audit(self, _run: Path, line: str, g: int) -> dict:
        label = f"{line}-{g}"
        self.mark("validate", label)
        hook = self.hooks.pop(label, None)
        if hook is not None:
            hook()
        self.mark("validated", label)
        return vnt._row(line, g, wrong=self.wrong.get(line, 0))

    def popen(self, argv: list[str], **kw: Any) -> _Proc:
        request = json.loads((self.run / "active.json").read_text())
        assert request["argv"] == argv
        child = _Proc(self, request, kw["stdout"])
        self.procs[request["label"]] = child
        self.launched.append(request["label"])
        child.thread.start()
        return child

    def stop(self, child: _Proc) -> None:
        child.halt.set()
        child.thread.join(30)
        assert not child.thread.is_alive()
        if child.request["label"] in self.lose:
            self.lose.discard(child.request["label"])
            raise vot.HostLoss

    def reason(self) -> str | None:
        at = self.run / "stopped.json"
        return json.loads(at.read_text())["reason"] if at.exists() else None

    def rows(self) -> dict:
        """What the end seal says of the generations, without the jobs' times."""
        end = json.loads((self.run / "end.json").read_text())
        return {"stopped": end["stopped"], "generations": {
            k: [{x: v for x, v in r.items() if x != "ns"} for r in rows] for k, rows in end["generations"].items()}}

    def record(self, label: str, k: int = 0) -> dict:
        return json.loads((self.run / f"jobs/{label}_a{k:02d}_0.json").read_text())

    def said(self, label: str, k: int = 0) -> list[dict]:
        log = (self.run / f"jobs/{label}_a{k:02d}_0.log").read_text().splitlines()
        return [json.loads(x.partition(" ")[2]) for x in log if x.startswith("VO_VALIDATED ")]

    def sealed(self) -> set[str]:
        return {f"{p.parent.parent.parent.name}-{int(p.parent.name[4:])}" for p in self.run.glob("*/loop/gen_*/phase.json")}


def _after_start(w: _Run, label: str, then=None):
    """A validation that ends only once ``label``'s child has started: a serial supervisor never gets there.
    Reports whether that child had written anything a moment later, then runs ``then``."""
    seen: dict[str, bool] = {}

    def hook() -> None:
        assert w.started[label].wait(10), f"{label} did not start while the last generation was validated"
        _SLEEP(0.3)  # time for a child that does not wait to write
        seen["wrote"] = os.path.lexists(vm_control.job_dest(w.run, _spec(w, label)))
        if then is not None:
            then()

    return hook, seen


def _spec(w: _Run, label: str) -> dict:
    return next(j for j in vo_control.Run.planned(w.si) if j["label"] == label)


def _waits(capsys: pytest.CaptureFixture[str]) -> list[tuple[str, str]]:
    """The supervisor's lines saying that a stop waits for a validation: (why, whose); each names a limit in time."""
    found = [re.fullmatch(r"stopping \((.*)\): waiting for the validation of (\S+), at most (\d+) s", x)
             for x in capsys.readouterr().out.splitlines() if x.startswith("stopping")]
    assert all(m is not None and int(m[3]) <= vn_control.VALIDATION_TIMEOUT_S for m in found)
    return [(m[1], m[2]) for m in found if m is not None]


def _marker(w: _Run, label: str, k: int = 0) -> dict:
    return json.loads(vn_control.marker_path(w.run, label, k).read_text())


# ── It overlaps, and the child waits ───────────────────────────────────────


@pytest.mark.usefixtures("overlap")
@pytest.mark.parametrize(("roster", "validated", "after"), [
    ("f_on", "M-5", "F-5"),  # VO's alternation: the next job is the other line's
    ("l_off", "M-6", "H-4"),
    ("l_off", "M-5", "M-6"),  # one line twice: the next job's parent is the generation being validated
], ids=["alternating", "other line", "one line"])
def test_the_next_job_starts_while_the_last_is_validated_and_does_no_work_before_it_passes(
        tmp_path, request, roster, validated, after, capsys):
    request.getfixturevalue(roster)
    with _Run(tmp_path) as w:
        w.hooks[validated], seen = _after_start(w, after)
        assert w.execute() == 0
        assert w.launched == (WALK_F if roster == "f_on" else WALK)
        out = w.recount()
    assert _waits(capsys) == []  # nothing stops
    assert w.at("start", after) < w.at("validated", validated)  # launched while the validation ran
    assert seen == {"wrote": False}  # and wrote nothing meanwhile
    mark = _marker(w, validated)
    assert mark["end"] < w.at("work", after)  # its work came after the marker
    assert (mark["label"], mark["attempt"], mark["seal"]) == (validated, 0, sha(vm_control.job_dest(
        w.run, _spec(w, validated)) / "phase.json"))
    assert w.record(after)["request"]["after"] == validated
    assert w.said(after) == [{"after": validated, "marker": sha(vn_control.marker_path(w.run, validated, 0))}]
    end = json.loads((w.run / "end.json").read_text())
    assert end["validated"] == {f"{x}_a00.json": sha(vn_control.marker_path(w.run, x, 0)) for x in w.launched[1:]}
    assert w.said(w.launched[1]) == [{"after": None, "marker": None}]  # the first generation follows the identity
    assert out["host_losses"] == []
    assert out["replays"] == 0
    assert json.loads((w.run / "start.json").read_text())["overlap_validation"] is True


@pytest.mark.usefixtures("overlap")
def test_a_line_other_than_the_control_waits_for_its_own_last_generation_before_launch(tmp_path, capsys):
    """Its validation can end the line (the false-resignation stop) and so skip the next job: that job is not
    launched until the validation is over. The registered schedules never run such a line twice in a row."""
    order = ["I", "H-4", "H-5", "M-5", "H-6", "M-6", "H-7", "M-7", "M-8", "M-9", "M-10"]
    planned = staticmethod(lambda si: sorted(vo_control.plan_of(si), key=lambda j: order.index(j["label"])))
    with patch.object(vo_control.Run, "planned", planned), _Run(tmp_path) as w:
        seen: dict[str, bool] = {}

        def hook() -> None:
            _SLEEP(0.3)
            seen["H-5 started"] = w.started["H-5"].is_set()

        w.hooks["H-4"] = hook
        assert w.execute() == 0
        assert w.launched == order
        w.recount()
    assert _waits(capsys) == []  # a wait, and no stop: nothing says that the run is stopping
    assert seen == {"H-5 started": False}
    assert w.at("validated", "H-4") < w.at("start", "H-5")


@pytest.mark.usefixtures("l_on")
def test_a_line_ended_by_its_false_resignation_stop_ends_as_it_does_off(tmp_path, monkeypatch):
    """L's stop at L-5 is a pass that ends L: its marker is written, the jobs after it are as they are off, and so are
    every row, the stop record and the end seal's other fields."""
    with _Run(tmp_path / "serial", wrong={"L": 60}) as serial:
        assert serial.execute() == 0
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
    with _Run(tmp_path / "overlap", wrong={"L": 60}) as w:
        assert w.execute() == 0
        out = w.recount()
    assert w.launched == serial.launched == ["I", "M-5", "L-5", *WALK[2:]]
    assert out["stopped_lines"] == {"L": 5}
    assert json.loads((w.run / "lines_stopped/L.json").read_text()) == {"generation": 5}
    assert _marker(w, "L-5")["label"] == "L-5"
    assert w.said("M-6") == [{"after": "L-5", "marker": sha(vn_control.marker_path(w.run, "L-5", 0))}]
    assert w.record("H-4")["request"]["after"] == "M-6"  # the skipped L-6 is not the job before H-4
    assert w.rows() == serial.rows()
    assert {p.name for p in (w.run / "jobs").iterdir()} == {p.name for p in (serial.run / "jobs").iterdir()}


# ── A failed validation, a crash, a timeout ────────────────────────────────


def _failing(w: _Run, validated: str, after: str, error: BaseException) -> None:
    def fail() -> None:
        raise error

    w.hooks[validated], _ = _after_start(w, after, fail)


@pytest.mark.parametrize(("validated", "after"), [("M-6", "H-4"), ("M-5", "M-6")], ids=["other line", "one line"])
def test_a_failed_validation_stops_the_run_as_before_and_the_job_it_overlapped_seals_nothing(
        tmp_path, monkeypatch, validated, after):
    error = ValueError("the generation's audit refuses it")
    with _Run(tmp_path / "serial") as serial:
        serial.hooks[validated] = lambda: (_ for _ in ()).throw(error)
        assert serial.execute() == vm_control.EXIT_STOPPED
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
    with _Run(tmp_path / "overlap") as w:
        _failing(w, validated, after, error)
        assert w.execute() == vm_control.EXIT_STOPPED
    stopped = json.loads((w.run / "stopped.json").read_text())
    assert stopped["reason"] == json.loads((serial.run / "stopped.json").read_text())["reason"] == f"{validated}: {error}"
    assert serial.launched == WALK[:WALK.index(validated) + 1]  # serial: nothing after the failure was launched
    assert w.launched == WALK[:WALK.index(after) + 1]  # overlapped: the next job was, and was stopped
    assert w.sealed() == serial.sealed() == set(WALK[1:WALK.index(validated) + 1])
    assert not os.path.lexists(vm_control.job_dest(w.run, _spec(w, after)))  # it wrote nothing at all
    assert [x for x in w.events if x[1] == after and x[0] in ("work", "sealed")] == []
    rec = w.record(after)
    assert (rec["interrupted"], rec["code"], rec.get("complete")) == ("validation", -15, None)
    assert not vn_control.marker_path(w.run, validated, 0).exists()
    assert sorted(p.name for p in (w.run / "validated").iterdir()) == [
        f"{x}_a00.json" for x in sorted(WALK[1:WALK.index(validated)])]
    assert {p.name for p in (w.run / "jobs").iterdir()} == {f"{x}_a00_0.{e}" for x in w.launched for e in ("json", "log")}
    assert not (w.run / "end.json").exists()
    assert not (w.run / "active.json").exists()


@pytest.mark.usefixtures("overlap")
def test_a_crash_of_the_validation_stops_the_run_and_the_resume_validates_again(tmp_path):
    with _Run(tmp_path) as w:
        _failing(w, "M-6", "H-4", RuntimeError("the validation thread crashed"))
        with pytest.raises(RuntimeError, match="the validation thread crashed"):
            w.execute()
        assert w.launched == WALK[:4]
        assert not any((w.run / x).exists() for x in ("stopped.json", "end.json", "active.json"))
        assert not os.path.lexists(vm_control.job_dest(w.run, _spec(w, "H-4")))
        assert w.record("H-4")["interrupted"] == "validation"
        assert not vn_control.marker_path(w.run, "M-6", 0).exists()
        assert w.resume() == 0  # the stopped job is replayed after M-6 is validated again
        assert w.launched == WALK[:4] + WALK[3:]
        out = w.recount()
    assert w.said("H-4", 1) == [{"after": "M-6", "marker": sha(vn_control.marker_path(w.run, "M-6", 1))}]
    assert out["interrupted_ns"] == w.record("H-4")["end"] - w.record("H-4")["begin"]
    assert out["host_losses"] == []
    names = set(json.loads((w.run / "end.json").read_text())["validated"])
    assert names == {"M-5_a00.json", *(f"{x}_a01.json" for x in WALK[1:])}


@pytest.mark.usefixtures("overlap")
def test_a_validation_past_its_deadline_is_a_resumable_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 1)
    release = threading.Event()
    with _Run(tmp_path) as w:
        w.hooks["M-6"], _ = _after_start(w, "H-4", lambda: release.wait(30))
        try:
            assert w.execute() == vm_control.EXIT_PAUSED
        finally:
            release.set()
        assert w.record("H-4")["interrupted"] == "validation"
        assert not vn_control.marker_path(w.run, "M-6", 0).exists()
        assert not os.path.lexists(vm_control.job_dest(w.run, _spec(w, "H-4")))
        assert w.resume() == 0
        w.recount()


@pytest.mark.parametrize("fault", ["crash", "timeout"])
def test_a_child_that_ended_by_itself_before_its_admission_leaves_a_run_that_resumes_after_the_validations_fault(
        tmp_path, monkeypatch, fault):
    """One transient fault takes both: H-4's child ends before its admission, and M-6's validation then crashes or
    hangs. Serially H-4 is not launched, and the resume completes; so must the overlapped run's."""
    def crash() -> None:
        raise RuntimeError("the validation thread crashed")

    with _Run(tmp_path / "serial") as serial:
        serial.hooks["M-6"] = crash
        with pytest.raises(RuntimeError, match="the validation thread crashed"):
            serial.execute()
        assert serial.resume() == 0
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20 if fault == "crash" else 1)
    release = threading.Event()
    with _Run(tmp_path / "overlap") as w:
        w.dies = {"H-4"}

        def after_the_child() -> None:
            w.procs["H-4"].thread.join(10)
            _SLEEP(0.3)  # the supervisor has seen its exit
            crash() if fault == "crash" else release.wait(30)

        w.hooks["M-6"], _ = _after_start(w, "H-4", after_the_child)
        try:
            if fault == "crash":
                with pytest.raises(RuntimeError, match="the validation thread crashed"):
                    w.execute()
            else:
                assert w.execute() == vm_control.EXIT_PAUSED
        finally:
            release.set()
        rec = w.record("H-4")
        assert (rec["code"], rec["interrupted"]) == (1, "validation")
        assert w.reason() is None
        monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
        assert w.resume() == 0
        out = w.recount()
    assert w.launched == WALK[:4] + WALK[3:]
    assert w.rows() == serial.rows()
    assert w.sealed() == serial.sealed()
    assert out["host_losses"] == []


def test_a_child_that_ended_by_itself_before_its_admission_is_a_failed_child_when_the_validation_passes(
        tmp_path, monkeypatch, capsys):
    with _Run(tmp_path / "serial") as serial:
        serial.dies = {"H-4"}
        assert serial.execute() == vm_control.EXIT_STOPPED
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
    with _Run(tmp_path / "overlap") as w:
        w.dies = {"H-4"}
        w.hooks["M-6"], _ = _after_start(w, "H-4")
        assert w.execute() == vm_control.EXIT_STOPPED
    assert _waits(capsys) == [("H-4 ended by itself, exit 1", "M-6")]
    assert w.reason() == serial.reason() == "H-4: VTP fork: failed child or no fresh admission"
    assert w.record("H-4")["interrupted"] is serial.record("H-4")["interrupted"] is None
    assert _marker(w, "M-6")["label"] == "M-6"


@pytest.mark.usefixtures("overlap")
def test_a_job_refused_by_the_gate_is_not_launched_again_before_the_validation_has_decided(tmp_path):
    """The refusal's record is written, then the validation of M-6 fails: H-4 has no second launch."""
    with _Run(tmp_path) as w:
        w.refuses = {"H-4"}
        _failing(w, "M-6", "H-4", ValueError("the audit refuses it"))
        assert w.execute() == vm_control.EXIT_STOPPED
    assert w.reason() == "M-6: the audit refuses it"
    assert w.launched == WALK[:4]
    assert (w.record("H-4")["code"], w.record("H-4")["interrupted"]) == (8, None)


def test_the_controls_false_resignation_stop_leaves_no_marker_and_ends_as_off(tmp_path, monkeypatch):
    with _Run(tmp_path / "serial", wrong={"M": 60}) as serial:
        assert serial.execute() == vm_control.EXIT_STOPPED
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
    with _Run(tmp_path / "overlap", wrong={"M": 60}) as w:
        w.hooks["M-5"], seen = _after_start(w, "M-6")
        assert w.execute() == vm_control.EXIT_STOPPED
    reason = w.reason()
    assert reason is not None
    assert reason.startswith("M-5: ")
    assert reason == serial.reason()
    assert seen == {"wrote": False}
    assert not os.path.lexists(vm_control.job_dest(w.run, _spec(w, "M-6")))
    assert list((w.run / "validated").iterdir()) == []  # the audit passed, the stop rule did not: no pass on the disk


# ── A stop that comes while a validation runs ──────────────────────────────


@pytest.mark.parametrize("fails", [True, False], ids=["fails", "passes"])
@pytest.mark.parametrize("why", ["marker", "source", "signal", "signal with the next job running"])
def test_a_stop_that_comes_during_a_validation_ends_the_run_as_it_does_off(tmp_path, monkeypatch, capsys, why, fails):
    """The validation of M-6 decides first, whether the stop meets the next dispatch (a PAUSE file, a refused source,
    a signal) or the next job's child. The supervisor's log says once that the stop waits, and for how long at most."""
    at_dispatch = why != "signal with the next job running"

    def walk(root: Path, on: bool) -> tuple[_Run, int | str]:
        monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", on)
        monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
        monkeypatch.setattr(vn_control, "_signals", [])
        came = threading.Event()
        with _Run(root) as w:
            def stop() -> None:
                if on and not at_dispatch:
                    assert w.started["H-4"].wait(10)
                if why == "marker":
                    (w.run / "PAUSE").touch()
                elif why != "source":
                    vn_control._signals.append(signal.SIGTERM)
                came.set()
                _SLEEP(0.3)  # the supervisor meets the stop while this validation still runs
                if fails:
                    raise ValueError("the audit refuses it")

            def source(_si: dict) -> None:
                if w.launched[-1:] == ["M-6"] and at_dispatch:
                    assert came.wait(10)
                    if why == "source":
                        raise ValueError("changed source")

            w.hooks["M-6"] = stop
            with patch.object(vn_control.tc, "source", source):
                try:
                    code: int | str = w.execute()
                except ValueError as exc:
                    code = str(exc)
            if code == vm_control.EXIT_PAUSED:
                (w.run / "PAUSE").unlink(missing_ok=True)
                vn_control._signals.clear()
                assert w.resume() == 0
                w.recount()
        return w, code

    serial, off = walk(tmp_path / "serial", False)
    assert _waits(capsys) == []
    w, on = walk(tmp_path / "overlap", True)
    assert _waits(capsys) == [({"marker": "marker", "source": "changed source"}.get(why, "signal"), "M-6")]
    if fails:
        assert (off, serial.reason()) == (vm_control.EXIT_STOPPED, "M-6: the audit refuses it")
    else:
        assert (off, serial.reason()) == ("changed source" if why == "source" else vm_control.EXIT_PAUSED, None)
    assert (on, w.reason()) == (off, serial.reason())
    assert w.sealed() == serial.sealed()
    assert vn_control.marker_path(w.run, "M-6", 0).exists() is not fails
    assert (w.procs.get("H-4") is None) is (at_dispatch and (fails or why == "source"))


# ── A resume after a loss, with a validation pending ───────────────────────


@pytest.mark.parametrize("left", ["finished", "rejected"])
def test_what_a_lost_attempt_left_is_judged_after_the_validation_of_the_job_before(tmp_path, monkeypatch, left):
    """H-4's child ended and the supervisor was lost before its record. The resume validates M-6 again, and that
    fails: nothing is sealed on it, and the reason is M-6's, as off."""
    def refuse() -> None:
        _SLEEP(0.3)
        raise ValueError("the audit refuses it")

    done = []
    for on in (False, True):
        monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", on)
        monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", 20)
        with _Run(tmp_path / ("overlap" if on else "serial")) as w:
            w.lose = {"H-4"}
            if left == "rejected":
                w.rejects = {"H-4"}
            with pytest.raises(vot.HostLoss):
                w.execute()
            w.hooks["M-6"] = refuse
            assert w.resume() == vm_control.EXIT_STOPPED
        assert not (w.run / "jobs/H-4_a00_0.json").exists()
        assert (w.run / "jobs/H-4_a00_0.log").exists()
        done.append(w)
    serial, w = done
    assert w.reason() == serial.reason() == "M-6: the audit refuses it"
    assert vn_control.marker_path(w.run, "M-6", 0).exists()  # the lost attempt's pass: H-4 waited for it
    assert not vn_control.marker_path(w.run, "M-6", 1).exists()


@pytest.mark.usefixtures("overlap")
def test_a_finished_job_of_a_lost_attempt_is_sealed_once_the_job_before_has_passed_again(tmp_path):
    with _Run(tmp_path) as w:
        w.lose = {"H-4"}
        with pytest.raises(vot.HostLoss):
            w.execute()
        w.hooks["M-6"] = lambda: _SLEEP(0.3)
        assert w.resume() == 0
        w.recount()
    assert w.launched == WALK  # H-4 was not played again
    sealed_at = (w.run / "jobs/H-4_a00_0.json").stat().st_mtime_ns
    assert vn_control.marker_path(w.run, "M-6", 1).stat().st_mtime_ns <= sealed_at


@pytest.mark.usefixtures("overlap")
def test_a_pending_validation_is_never_replaced_by_the_next(tmp_path):
    """Were a wait for the last validation missing before the next generation is sealed, its outcome would be lost."""
    with _Run(tmp_path) as w:
        w.lose = {"H-4"}
        with pytest.raises(vot.HostLoss):
            w.execute()
        w.hooks["M-5"] = lambda: _SLEEP(0.3)
        with patch.object(vn_control.Run, "settle", lambda self: None), \
                pytest.raises(ValueError, match="the validation of the job before is still pending"):
            w.resume()


@pytest.mark.usefixtures("overlap")
def test_a_marker_cut_short_by_a_loss_is_moved_aside_and_never_read(tmp_path):
    real = os.rename

    def rename(src, dst) -> None:
        if Path(dst).name == "M-6_a00.json":
            raise vot.HostLoss
        real(src, dst)

    with _Run(tmp_path) as w:
        with patch.object(vn_control.os, "rename", rename), pytest.raises(vot.HostLoss):
            w.execute()
        assert (w.run / "validated/M-6_a00.json.pending").exists()
        assert w.resume() == 0
        out = w.recount()
    assert (w.run / "aside/01/validated/M-6_a00.json.pending").exists()
    assert [x["label"] for x in out["host_losses"]] == ["H-4"]


@pytest.mark.usefixtures("overlap")
def test_the_recount_reads_every_marker_and_what_each_child_said_of_it(tmp_path):
    with _Run(tmp_path) as w:
        assert w.execute() == 0
        w.recount()
        at = vn_control.marker_path(w.run, "M-5", 0)
        kept = at.read_bytes()
        at.write_text(json.dumps(json.loads(kept)))  # the same record in other bytes: not the one M-6 named
        with pytest.raises(ValueError, match="validated before use"):
            w.recount()
        at.write_bytes(kept)
        extra = vn_control.marker_path(w.run, "M-11", 0)
        extra.write_bytes(kept)
        with pytest.raises(ValueError, match=r"validation marker M-11_a00\.json"):
            w.recount()
        extra.unlink()
        last = vn_control.marker_path(w.run, "H-7", 0)  # no child waited for it: only the roster sees it
        held = last.read_bytes()
        last.unlink()
        with pytest.raises(ValueError, match="validation markers of the last attempt"):
            w.recount()
        for field in ("seal", "row"):  # nor does any child name it: the walk's own seal and row do
            last.write_text(json.dumps({**json.loads(held), field: "0" * 64}))
            with pytest.raises(ValueError, match=r"validation marker H-7_a00\.json"):
                w.recount()
        last.write_bytes(held)
        w.recount()


# ── The child ──────────────────────────────────────────────────────────────


def _waiting_child(tmp_path: Path, after: str | None, k: int = 0) -> tuple[Path, list]:
    run = tmp_path.resolve()
    calls: list = []
    put = vot.put
    put(run / "active.json", {"label": "H-5", "attempt": k, "after": after})
    put(run / "M/loop/gen_0006/phase.json", {"sealed": "M-6"})
    (run / vn_control.VALIDATED).mkdir()
    return run, calls


def test_the_childs_wait_names_the_marker_it_waited_for(tmp_path, monkeypatch):
    run, calls = _waiting_child(tmp_path, "M-6")
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda r, label: calls.append(label))
    seal = sha(run / "M/loop/gen_0006/phase.json")
    later = threading.Timer(0.2, vn_control.publish, (vn_control.marker_path(run, "M-6", 0), {
        "label": "M-6", "attempt": 0, "seal": seal, "row": "r", "begin": 1, "end": 2}))
    later.start()
    line = rl_vn_phase.validated_before_use(run, "H-5", "VO")
    later.join()
    assert calls  # it kept checking its supervisor while it waited
    assert set(calls) == {"H-5"}
    assert line == "VO_VALIDATED " + json.dumps({"after": "M-6", "marker": sha(run / "validated/M-6_a00.json")},
                                                sort_keys=True)


@pytest.mark.parametrize("edit", [
    lambda m: m.update(seal="0" * 64), lambda m: m.update(label="M-5"), lambda m: m.update(attempt=1)],
    ids=["seal", "label", "attempt"])
def test_the_child_refuses_a_marker_of_anything_else(tmp_path, monkeypatch, edit):
    run, _ = _waiting_child(tmp_path, "M-6")
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda r, label: None)
    m = {"label": "M-6", "attempt": 0, "seal": sha(run / "M/loop/gen_0006/phase.json"), "row": "r", "begin": 1, "end": 2}
    edit(m)
    write(vn_control.marker_path(run, "M-6", 0), m)
    with pytest.raises(ValueError, match="validation marker of M-6"):
        rl_vn_phase.validated_before_use(run, "H-5", "VO")


def test_the_child_does_not_take_another_attempts_marker_and_stops_waiting_at_its_deadline(tmp_path, monkeypatch):
    run, calls = _waiting_child(tmp_path, "M-6", k=1)
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda r, label: calls.append(label))
    write(vn_control.marker_path(run, "M-6", 0), {"label": "M-6", "attempt": 0})
    monkeypatch.setattr(vn_control, "VALIDATION_TIMEOUT_S", -59.7)  # a deadline 0.3 s away
    with pytest.raises(ValueError, match="no validation of M-6"):
        rl_vn_phase.validated_before_use(run, "H-5", "VO")
    assert calls


def test_the_childs_entry_says_what_it_waited_for_before_its_work(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vn_control, "OVERLAP_VALIDATION", True)
    child = vot._Child(tmp_path, monkeypatch)
    real = rl_vn_phase.validated_before_use
    monkeypatch.setattr(rl_vn_phase, "validated_before_use", lambda *a: child.seen.append(("wait",)) or real(*a))
    monkeypatch.setattr(rl_vn_phase, "stamp", lambda phase, **_kw: child.seen.append((phase,)))
    vot.put(child.run / "active.json", {"label": "M-5", "attempt": 0, "after": None})
    assert child("M", 5) == 0
    assert [x[0] for x in child.seen][-7:] == [
        "gate", "gate_passed", "supervisor", "wait", "validation_passed", "work", "exit_after_durable_outputs"]
    assert capsys.readouterr().out == 'VO_ADMITTED\nVO_VALIDATED {"after": null, "marker": null}\n{"ok": 1}\n'


# ── Off: today's walk ──────────────────────────────────────────────────────


def test_off_the_walk_validates_each_generation_before_the_next_launch_and_writes_what_it_did(tmp_path):
    """The switch is off as registered: no thread, no marker, no new field in any request, record or seal, and
    every validation ends before the next job is launched. (tests/test_vo.py's walk runs the rest of the off path.)"""
    assert vn_control.OVERLAP_VALIDATION is False

    def no_thread(*_a, **_kw):
        raise AssertionError("a validation thread in a run without overlapped validation")

    with patch.object(vn_control, "Validation", no_thread), _Run(tmp_path) as w:
        assert w.execute() == 0
        assert w.launched == WALK
        out = w.recount()
    assert "overlap_validation" not in json.loads((w.run / "start.json").read_text())
    assert not (w.run / "validated").exists()
    for p in sorted((w.run / "jobs").glob("*.json")):
        assert set(json.loads(p.read_text())["request"]) == {"label", "argv", "start", "attempt", "prepared"}
    for x in WALK[1:]:
        assert w.said(x) == []
    end = json.loads((w.run / "end.json").read_text())
    assert set(end) == {"start", "prepared", "attempts", "jobs", "identity", "generations", "stopped", "host_losses",
                        "wall", "mono"}
    for before, nxt in itertools.pairwise(WALK[1:]):
        assert w.at("validated", before) < w.at("start", nxt)
    assert out["host_losses"] == []
