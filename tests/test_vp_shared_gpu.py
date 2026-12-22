"""A job of VP on a card it shares with a foreign process (the launch gate's ``OK shared``): what its child accepts and says, what
the supervisor banks of it, and what the time reports show; and that a run whose jobs all had the card to themselves, as
VP-20261221's, reads as before. The logs are the real gate's and the real child's own lines over a made-up decision; the
generations are synthetic. No GPU, no child process, nothing is signalled."""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.utils import gpu_gate
from scripts import rl_vp_phase, tied_control, vm_control, vn_control, vo_checks, vo_control, vp_checks, vp_control, vp_panel
from scripts.tied_prepare import read, sha
from tests import vp_tiny
from tests.test_vp import Synthetic
from tests.test_vp_panel import BA, HA, _end, _started

FOREIGN = "pid 700 holds the GPU device via fd 3: /venvs/physics/bin/python -u chain.py"
READ = {"memory_used_mib": 3085, "utilisation_pct": 2, "foreign": []}
BESIDE = {**READ, "foreign": [FOREIGN], "memory_free_mib": 29106, "need_mib": 26025, "card_idle": True}


def child_log(capfd: pytest.CaptureFixture[str], status: str, readings: dict) -> str:
    """What VP's child prints up to its admission when the gate decides so, as its launch log holds it."""
    capfd.readouterr()
    decision = gpu_gate.GateDecision(0, status, notes=[f"shared with: {x}" for x in readings["foreign"]], readings=readings)
    with patch.object(gpu_gate, "check", lambda *a, **kw: decision), patch.dict("sys.modules"), patch.dict("os.environ"):
        import os
        import sys

        sys.modules.pop("torch", None)
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            os.environ.pop(name, None)
        rl_vp_phase.gate()
    out, err = capfd.readouterr()
    return err + out


@pytest.mark.parametrize(("status", "starts"), [
    ("OK", True), ("OK shared", True), ("OK allowed", False), ("OK inherited", False), ("OK cpu-only", False), ("OK no-gpu", False)])
def test_the_child_starts_on_ok_and_on_a_shared_card_only(capfd, status, starts):
    if not starts:
        with pytest.raises(ValueError, match="fresh GPU admission required"):
            child_log(capfd, status, READ)
        assert "VP_ADMITTED" not in capfd.readouterr().out
        return
    log = child_log(capfd, status, BESIDE if status == "OK shared" else READ)
    assert vp_checks.gpu_state(log) == {"status": status, **(BESIDE if status == "OK shared" else READ)}
    assert log.splitlines()[-1] == "VP_ADMITTED"
    run = vp_control.Run
    assert vn_control.admitted(log, run.TOOL, run.TAG, run.GATE_PASSES)


def test_the_child_asks_for_the_card_alone_when_it_is_told_to(monkeypatch):
    """``--own-gpu`` goes from the child's command line to the gate's question; a gate that never shares does not know the word."""
    import sys

    from scripts import rl_vn_phase

    asked: list = []
    monkeypatch.setattr(rl_vn_phase.sys, "implementation", SimpleNamespace(cache_tag="cpython-310"))
    monkeypatch.setattr("chess_anti_engine.simple_rl.common.git_identity", lambda: {"sha": "r", "dirty": False})
    monkeypatch.setattr(rl_vn_phase, "sha", lambda _p: "s")
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda *a: None)
    monkeypatch.setattr(rl_vn_phase, "identity", lambda _run, admit: admit() or 0)
    monkeypatch.setattr(rl_vp_phase, "require_gpu_idle", lambda _tool, **kw: asked.append(kw["shared_need_mib"])
                        or gpu_gate.GateDecision(0, "OK", readings=READ))
    for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
        monkeypatch.delenv(name, raising=False)

    def child(run: Path, *extra: str, admit: Any = rl_vp_phase.gate) -> None:
        run.mkdir(exist_ok=True)
        (run / "start.json").write_text(json.dumps({"revision": "r"}))
        monkeypatch.setattr(sys, "argv", ["child", "identity", "--run", str(run), "--start-sha", "s", *extra])
        with patch.dict("sys.modules"):
            sys.modules.pop("torch", None)
            assert rl_vn_phase.main(vp_checks, vp_checks.VpPhase, admit) == 0

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        child(Path(tmp))
        child(Path(tmp), "--own-gpu")
        assert asked == [vp_checks.SHARED_NEED_MIB, None]
        with pytest.raises(TypeError, match="share"):
            child(Path(tmp), "--own-gpu", admit=rl_vn_phase.gate)


def test_every_other_supervisor_refuses_a_shared_card(capfd):
    log = child_log(capfd, "OK shared", BESIDE)
    assert vp_control.Run.GATE_PASSES == ("OK", "OK shared")
    for other in (vn_control.Run, vo_control.Run):
        assert other.GATE_PASSES == ("OK",)
        assert not vn_control.admitted(log.replace("rl_vp_phase", other.TOOL).replace("VP_ADMITTED", f"{other.TAG}_ADMITTED"),
                                       other.TOOL, other.TAG, other.GATE_PASSES)
    with pytest.raises(ValueError, match="no fresh admission"):
        tied_control.admission(log, True, 0, "rl_vp_phase", "VP")


class Beside(Synthetic):
    """The synthetic run whose jobs' logs start as ``logs`` says; ``dies``: the supervisor is lost when this job has ended,
    before it wrote the job's record."""

    def __init__(self, tmp: Path, logs: dict[str, str], dies: str = "") -> None:
        super().__init__(tmp)
        self.logs, self.dies = logs, dies

    def launch(self, si: dict, request: dict, log: Path, _reserve: int, _need: int) -> dict:
        rec = super().launch(si, request, log, _reserve, _need)
        label, dies = request["label"], request["label"] == self.dies
        if dies:
            (self.run / "active.json").write_text(json.dumps(request))  # before the log, whose time is the job's end
        if label in self.logs:
            log.write_text(self.logs[label])
            rec["log"] = sha(log)
        if dies:
            self.dies = ""
            raise vp_tiny.SupervisorLost
        return rec


def test_the_record_the_end_seal_and_the_report_name_a_shared_generation(tmp_path, capfd):
    shared, own = child_log(capfd, "OK shared", BESIDE), child_log(capfd, "OK", READ)
    with vp_tiny.replaced({"A": 3, "B": 3, "H": 1}), Beside(tmp_path, {"I": shared, "B-4": shared, "A-5": own, "B-5": shared}, "B-5") as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        assert w.resume() == 0
        assert f"B-4 started on a shared GPU {json.dumps({'status': 'OK shared', **BESIDE}, sort_keys=True)}" in capfd.readouterr().out
        assert read(w.run / "jobs/B-4_a00_0.json")["gpu"] == {"status": "OK shared", **BESIDE}
        assert read(w.run / "jobs/A-5_a00_0.json")["gpu"] == {"status": "OK", **READ}
        jobs = {j["name"]: j.get("gpu", {}).get("status") for j in read(w.run / "end.json")["jobs"]}
        assert jobs == {"I_a00_0": "OK shared", "A-3_a00_0": None, "B-3_a00_0": None, "A-4_a00_0": None, "B-4_a00_0": "OK shared",
                        "A-5_a00_0": "OK", "B-5_a00_0": "OK shared", "H-3_a01_0": None}  # B-5's from its log: it has no record of its own
        out = w.recount()
        assert {x: t["shared_generations"] for x, t in out["elapsed"]["lines"].items()} == {"A": [], "B": [4, 5], "H": []}
        path = w.run / "jobs/B-4_a00_0.json"
        path.chmod(0o644)
        path.write_text(json.dumps({**read(path), "gpu": {"status": "OK", **READ}}))
        with pytest.raises(ValueError, match="what the gate saw at the job's start"):
            w.recount()


def test_a_shared_job_that_does_not_say_what_it_shared_with_stops_the_run(tmp_path, capfd):
    log = child_log(capfd, "OK shared", BESIDE)
    silent = "".join(x + "\n" for x in log.splitlines() if not x.startswith("VP_GPU "))
    for name, said in (("silent", silent), ("twice", log.replace("VP_GPU ", "VP_GPU {}\nVP_GPU "))):
        with vp_tiny.replaced(), Beside(tmp_path / name, {"B-3": said}) as w:
            assert w.start() == vm_control.EXIT_STOPPED
        assert "B-3: VTP fork: what the gate saw at the job's start" in read(w.run / "stopped.json")["reason"]


def test_a_run_that_never_shared_reads_as_before(tmp_path):
    """VP-20261221's logs hold no reading: its job list, its report and its time matches must keep their exact form, because a
    later run recounts them against files that were written before this change."""
    with vp_tiny.replaced(), Synthetic(tmp_path) as w:
        assert w.start() == 0
        end, out = read(w.run / "end.json"), w.recount()
        assert not any("gpu" in j for j in end["jobs"])
        assert not any("gpu" in read(p) for p in (w.run / "jobs").glob("*.json"))
        assert out["elapsed"]["lines"] == vo_checks.elapsed(read(w.run / "start.json"), end["jobs"], [])


# ── Memory that a foreign job took after the gate ──────────────────────────


def _said(exc: BaseException) -> str:
    return "Traceback (most recent call last):\n" + "".join(traceback.format_exception_only(exc))


def _no_memory(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """What a child prints when the card has too little memory: torch's exceptions, and the collect's own check as it words it."""
    import torch

    from chess_anti_engine.simple_rl import collect

    monkeypatch.setattr(collect, "_gpu_memory", lambda *a, **kw: (9 * 2**30, 32 * 2**30, "made up"))
    with pytest.raises(ValueError, match="GPU memory") as exc:
        collect.check_vram(collect.CollectSettings(device="cuda", sims=200, collect_procs=4, concurrency=128, games=3840))
    api = getattr(torch, "AcceleratorError", RuntimeError)
    return {"torch": _said(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 31.84 GiB")),
            "driver": _said(RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported")),
            "api": _said(api("CUDA error: out of memory")) if api is RuntimeError else "torch.AcceleratorError: CUDA error: out of memory\n",
            "collect": _said(exc.value)}


@pytest.mark.parametrize("which", ["torch", "driver", "api", "collect"])
def test_the_ways_a_child_says_that_the_card_was_full(monkeypatch, capfd, which):
    said = _no_memory(monkeypatch)[which]
    shared, own = child_log(capfd, "OK shared", BESIDE), child_log(capfd, "OK", READ)
    assert vp_checks.memory_taken(shared + said)
    assert not vp_checks.memory_taken(own + said)  # it had the card to itself: its own fault
    assert not vp_checks.memory_taken(shared)
    assert not vp_checks.memory_taken(said + shared)  # a foreign command line stands in the gate's lines, before the admission


@pytest.mark.parametrize("said", ["MemoryError\n", "RuntimeError: out of memory\n", "ValueError: made up\n", "Killed\n", "note: OutOfMemoryError\n"])
def test_what_is_no_evidence_of_a_full_card(capfd, said):
    assert not vp_checks.memory_taken(child_log(capfd, "OK shared", BESIDE) + said)


class Short(Beside):
    """The child of B-3 starts as ``start`` says and dies with ``said``, ``times`` times; then the job goes well. Told to have
    the card to itself, it starts as ``alone`` says. ``asked``: B-3's requests."""

    def __init__(self, tmp: Path, start: str, said: str, times: int, leaves: str = "", alone: str = "") -> None:
        super().__init__(tmp, {})
        self.begins, self.said, self.times, self.leaves, self.alone = start, said, times, leaves, alone or start
        self.asked: list[list[str]] = []

    def launch(self, si: dict, request: dict, log: Path, _reserve: int, _need: int) -> dict:
        if request["label"] == "B-3":
            self.asked.append(request["argv"])
        return super().launch(si, request, log, _reserve, _need)

    def generation(self, run: Path, line: str, g: int) -> tuple[int, str]:
        code, said = super().generation(run, line, g)
        self.logs.clear()
        if (line, g) == ("B", 3) and self.times:
            self.times -= 1
            if not self.leaves:
                (run / "B/loop/gen_0003/phase.json").unlink()
            self.logs["B-3"] = (self.alone if "--own-gpu" in self.asked[-1] else self.begins) + self.said
            return 1, said
        return code, said


def _until(w: Short, most: int = 9) -> list[int]:
    codes = [w.start()]
    while codes[-1] == vm_control.EXIT_PAUSED and len(codes) < most:
        codes.append(w.resume())
    return codes


def test_a_shared_child_that_runs_out_of_memory_pauses_the_run_each_time(tmp_path, capfd, monkeypatch):
    """More often than a job may fail (twice), and the run still ends with its seal. The run counts the pauses; after the third
    the child is told to have the card to itself, and no other job is."""
    said = _no_memory(monkeypatch)["torch"]
    with vp_tiny.replaced(), Short(tmp_path, child_log(capfd, "OK shared", BESIDE), said, 3) as w:
        assert _until(w) == [vm_control.EXIT_PAUSED] * 3 + [0]
        printed = capfd.readouterr().out
        assert "paused: gpu memory; resume with the registered resume command" in printed
        count = [x.partition("foreign job, ")[2] for x in printed.splitlines() if x.startswith("B-3: too little GPU memory beside")]
        assert count == ["pause 1 of this job for that cause", "pause 2 of this job for that cause",
                         "pause 3 of this job for that cause; its next start asks for the card alone"]
        assert ["--own-gpu" in x for x in w.asked] == [False, False, False, True]
        assert w.asked[3] == [*w.asked[0], "--own-gpu"]
        told = {p.stem for p in (w.run / "jobs").glob("*.json") if "--own-gpu" in read(p)["request"]["argv"]}
        assert told == {"B-3_a03_0"}
        end, out = read(w.run / "end.json"), w.recount()
        tried = [(j["code"], j["interrupted"]) for j in end["jobs"] if j["name"].startswith("B-3_")]
        assert tried == [(1, "gpu memory")] * 3 + [(0, None)]
        assert (out["replays"], out["failed_ns"], out["interrupted_ns"] > 0) == (0, 0, True)  # none is a failure
        assert set(vo_checks.lost_ns(end["jobs"], "B")) == {3}  # and none is charged to the line's sealed time
        assert not (w.run / "stopped.json").exists()


def test_only_this_jobs_own_pauses_for_lack_of_memory_count():
    """Not its failures, its stops by a signal or another job's pauses."""
    said = [("B-3", "gpu memory"), ("B-3", "failed"), ("B-3", "signal"), ("B-3", None), ("B-33", "gpu memory"), ("A-3", "gpu memory"), ("B-3", "gpu memory")]
    walked: Any = SimpleNamespace(trace=[{"name": f"{x}_a{i:02d}_0", "interrupted": why} for i, (x, why) in enumerate(said)])
    assert [vp_control.Run.memory_pauses(walked, x) for x in ("B-3", "B-33", "A-3", "H-3")] == [2, 1, 1, 0]


def test_a_child_that_lacks_memory_on_a_card_of_its_own_fails(tmp_path, capfd, monkeypatch):
    """A real fault that a foreign job hid three times: the job then fails as any job does, and its second failure ends the run."""
    shared, own = child_log(capfd, "OK shared", BESIDE), child_log(capfd, "OK", READ)
    with vp_tiny.replaced(), Short(tmp_path, shared, _no_memory(monkeypatch)["torch"], 9, alone=own) as w:
        codes = _until(w)
        assert codes == [vm_control.EXIT_PAUSED] * (len(codes) - 1) + [vm_control.EXIT_STOPPED]
        ended = [read(p)["interrupted"] for p in sorted((w.run / "jobs").glob("B-3_*.json"))]
        assert ended[:3] == ["gpu memory"] * 3
        assert ended[3:] == ["failed", "failed"]
        assert ["--own-gpu" in x for x in w.asked] == [False] * 3 + [True] * 2


def test_the_record_cannot_claim_a_full_card_that_the_log_does_not_show(tmp_path, capfd):
    with vp_tiny.replaced(), Short(tmp_path, child_log(capfd, "OK shared", BESIDE), "ValueError: made up\n", 1) as w:
        assert w.start() == vm_control.EXIT_PAUSED  # a counted failure
        path = w.run / "jobs/B-3_a00_0.json"
        assert read(path)["interrupted"] == "failed"
        path.chmod(0o644)
        path.write_text(json.dumps({**read(path), "interrupted": "gpu memory"}))
        with pytest.raises(ValueError, match="memory a foreign job took"):
            w.resume()


@pytest.mark.parametrize("case", ["the card to itself", "shared, another error", "shared, with a receipt"])
def test_every_other_dead_child_is_a_failure_as_before(tmp_path, capfd, monkeypatch, case):
    said = _no_memory(monkeypatch)["torch"]
    start = child_log(capfd, *(("OK", READ) if case == "the card to itself" else ("OK shared", BESIDE)))
    receipt = case.endswith("receipt")
    with vp_tiny.replaced(), Short(tmp_path, start, "ValueError: made up\n" if "another" in case else said, 9, "receipt" if receipt else "") as w:
        assert _until(w) == ([vm_control.EXIT_STOPPED] if receipt else [vm_control.EXIT_PAUSED, vm_control.EXIT_STOPPED])
        why = read(w.run / "stopped.json")["reason"]
        assert ("left a complete output" if receipt else "failure cap (2 for the job, 2 in the run)") in why


def test_the_need_covers_what_the_collect_itself_demands_of_every_line():
    """With less free the child would pass the gate and be refused by the collect's own check."""
    from chess_anti_engine.simple_rl import collect

    need = {}
    for sims, procs in ((100, 6), (200, 4)):  # A's and B's shape, and H's (vp_values.RUN_COLLECT, TABLE)
        settings = collect.CollectSettings(device="cuda", sims=sims, collect_procs=procs, concurrency=128, games=3840)
        need[sims] = collect.vram_settings_detail(settings)["need_gib"] * 1024
    assert (round(need[100]), round(need[200])) == (21_732, 21_929)
    assert round(max(need.values())) + 4096 == vp_checks.SHARED_NEED_MIB


# ── The reports ────────────────────────────────────────────────────────────


def test_only_sealed_generations_count_as_shared():
    beside, alone = {"gpu": {"status": "OK shared"}}, {"gpu": {"status": "OK"}}
    jobs: list[dict[str, Any]] = [
        {"name": "I_a00_0", "code": 0, "recovered": None, **beside}, {"name": "A-3_a00_0", "code": -15, "recovered": None, **beside},
        {"name": "A-3_a01_0", "code": 0, "recovered": None, **alone}, {"name": "B-3_a00_0", "code": 0, "recovered": None, **beside},
        {"name": "A-4_a01_0", "code": None, "recovered": "times", **beside}, {"name": "B-4_a01_0", "code": 12, "recovered": None, **beside},
        {"name": "B-5_a01_0", "code": 0, "recovered": None}]
    assert vp_checks.shared(jobs, ["A", "B", "H"]) == {"A": [4], "B": [3], "H": []}


def test_the_time_match_lists_the_shared_generations_of_both_sides(tmp_path):
    end = _end()
    plain = _started(tmp_path / "a", end)["matched"]
    assert not any("shared_generations" in m for m in plain.values())
    for j in end["jobs"]:
        if j["name"].startswith(("A-460_", "H-449_", "H-450_")):
            j["gpu"] = {"status": "OK shared", **BESIDE}
    start = _started(tmp_path / "b", end)
    assert start["matched"][HA]["shared_generations"] == {"H": [449, 450], "A": [460]}
    assert start["matched"][BA]["shared_generations"] == {"B": [], "A": [460]}
    assert vp_panel.times(start)["H-A"]["shared_generations"]["H"] == [449, 450]
    # it is shown, and moves nothing
    assert {k: {x: y for x, y in m.items() if x != "shared_generations"} for k, m in start["matched"].items()} == plain


def test_the_gate_itself_gives_the_child_these_readings(tmp_path):
    """From the real decision over a fake card: the fields the record holds."""
    from tests.test_gpu_gate_sharing import Smi

    home = tmp_path / "home"
    proc = tmp_path / "proc/500"
    (proc / "fd").mkdir(parents=True)
    (proc / "status").write_text("Uid:\t1\nPPid:\t0\n")
    (proc / "cmdline").write_bytes(b"python\0")
    seams = gpu_gate.Seams(proc_root=tmp_path / "proc", home=home, uid=1, pid=500, nvidia_smi=Smi(), sleep=lambda s: None,
                           gpu_rdevs=lambda: {1}, fd_stat=lambda p: SimpleNamespace(st_mode=0, st_rdev=0))
    assert set(gpu_gate.check("rl_vp_phase", env={}, seams=seams).readings) == set(READ)
