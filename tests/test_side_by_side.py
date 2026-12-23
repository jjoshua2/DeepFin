"""``scripts/side_by_side.py``: several trainers at the same time, as one run.

Everything here runs on the CPU. Pinned: nets that train beside each other end on the same bytes as alone; a trainer that dies takes no
other along, and no trainer outlives the program that owns it; the run starts only with a plain pass of the GPU gate of its own and
with room on the card for all limits; and a trainer runs its tool only after the gate and torch's memory limit.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate
from chess_anti_engine.utils.gpu_gate import GateDecision
from scripts import side_by_side as sbs
from tests._child_env import GPU_FREE, gpu_free_env
from tests.test_gpu_gate import GPU_RDEV, SELF, UID, FakeSmi, Proc
from tests.test_simple_rl_replay import _argv, _model_config, _source_run, _sources_file

REPO = Path(__file__).resolve().parents[1]
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("CAE_")}, "OMP_NUM_THREADS": "1"}

TOOL = '''
import os, signal, sys, time
from pathlib import Path
net, here = sys.argv[1], Path(sys.argv[2])
assert __name__ == "__main__" and Path(sys.argv[0]).name == "tool.py"
assert "chess_anti_engine" not in sys.modules      # it may bring the package of another checkout
assert Path(sys.path[0]) == Path(sys.argv[0]).parent, sys.path
if net.startswith("deaf"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
(here / f"{net}.pid").write_text(str(os.getpid()))
(here / f"{net}.pid").rename(here / f"{net}.here")
def wait_for(name):
    end = time.time() + 60
    while not (here / name).exists():
        assert time.time() < end, name
        time.sleep(0.02)
for other in sys.argv[3].split(","):
    wait_for(f"{other}.here")           # all of them live at the same time
print("all here", flush=True)
if net.startswith("dies"):
    os.kill(os.getpid(), signal.SIGKILL)
if net.startswith("stops"):
    sys.exit(9)
if net.startswith(("waits", "deaf")):
    time.sleep(120)
while net.startswith("noisy"):
    print("x" * 200, flush=True)
wait_for("go")
print("trained", flush=True)
(here / f"{net}.trained").write_text("")
'''


def _command(tmp_path: Path, *nets: str) -> list[str]:
    tool = tmp_path / "tool.py"
    tool.write_text(TOOL)
    return [*(x for n in nets for x in ("--net", f"{n}=1000")), "--device", "cpu", "--", str(tool), "{net}", str(tmp_path), ",".join(nets)]


def _start(tmp_path: Path, *nets: str, stop_seconds: float = 45) -> subprocess.Popen[str]:
    owner = tmp_path / "owner.py"
    owner.write_text(f"import sys\nsys.path.insert(0, {str(REPO)!r})\nfrom scripts import side_by_side as s\n"
                     f"s.STOP_SECONDS = {stop_seconds}\nraise SystemExit(s.main(sys.argv[1:]))\n")
    return subprocess.Popen([sys.executable, str(owner), *_command(tmp_path, *nets)], env=gpu_free_env(ENV), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def _wait(what: Any, seconds: float = 60) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end
        time.sleep(0.02)


def _alive(tmp_path: Path, net: str) -> bool:
    try:
        stat = Path("/proc", (tmp_path / f"{net}.here").read_text(), "stat").read_text()
    except (FileNotFoundError, ProcessLookupError):      # the second when it ends between the opening of the file and its reading
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


def _events(out: str) -> dict[str, Any]:
    said = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    assert said[-1]["side_by_side"] == "done"
    return said[-1]


def test_all_train_at_the_same_time_and_every_line_carries_its_net(tmp_path: Path) -> None:
    p = _start(tmp_path, "a", "b", "c", "d")
    _wait(lambda: all((tmp_path / f"{n}.here").exists() for n in "abcd"))
    (tmp_path / "go").write_text("")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0, out
    assert _events(out)["nets"] == dict.fromkeys("abcd", 0)
    assert sorted(x for x in out.splitlines() if not x.startswith("{")) == sorted(f"{n}| {x}" for n in "abcd" for x in ("all here", "trained"))


def test_a_trainer_that_dies_does_not_stop_the_others(tmp_path: Path) -> None:
    p = _start(tmp_path, "dies", "a", "b")
    _wait(lambda: (tmp_path / "dies.here").exists() and not _alive(tmp_path, "dies"))
    time.sleep(1.0)     # an owner that stops the others has the time to do it
    assert _alive(tmp_path, "a")
    assert _alive(tmp_path, "b")
    (tmp_path / "go").write_text("")
    out = p.communicate(timeout=60)[0]
    assert (tmp_path / "a.trained").exists()
    assert (tmp_path / "b.trained").exists()
    assert (p.returncode, _events(out)["nets"]) == (1, {"dies": -signal.SIGKILL, "a": 0, "b": 0})


def test_a_trainer_stopped_by_hold_or_stop_is_no_failure(tmp_path: Path) -> None:
    p = _start(tmp_path, "stops", "a")
    (tmp_path / "go").write_text("")
    out = p.communicate(timeout=60)[0]
    assert (p.returncode, _events(out)["nets"]) == (9, {"stops": 9, "a": 0})


def test_term_ends_every_trainer_also_one_that_does_not_listen(tmp_path: Path) -> None:
    p = _start(tmp_path, "waits", "deaf", stop_seconds=1)
    _wait(lambda: (tmp_path / "waits.here").exists() and (tmp_path / "deaf.here").exists())
    p.terminate()
    out = p.communicate(timeout=60)[0]
    assert (p.returncode, _events(out)["nets"]) == (1, {"waits": -signal.SIGTERM, "deaf": -signal.SIGKILL})


def test_no_trainer_outlives_its_owner(tmp_path: Path) -> None:
    p = _start(tmp_path, "waits1", "waits2")
    _wait(lambda: all((tmp_path / f"waits{i}.here").exists() for i in (1, 2)))
    p.kill()
    p.wait(timeout=10)
    _wait(lambda: not _alive(tmp_path, "waits1") and not _alive(tmp_path, "waits2"), seconds=10)
    assert p.stdout is not None
    p.stdout.close()


def test_a_log_that_nobody_can_write_any_more_ends_the_run(tmp_path: Path) -> None:
    p = _start(tmp_path, "noisy", "waits")
    assert p.stdout is not None
    for _ in range(200):
        p.stdout.readline()
    p.stdout.close()            # as `| head` does
    assert p.wait(timeout=30) == 1
    assert not _alive(tmp_path, "noisy")
    assert not _alive(tmp_path, "waits")


def test_a_line_of_the_log_is_one_write_of_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[str] = []

    def write(text: str) -> None:
        assert sbs.ONE_LINE.locked()
        written.append(text)

    monkeypatch.setattr(sbs.sys, "stdout", SimpleNamespace(write=write, flush=lambda: None))
    sbs.say(event="started", net="a")
    trainer = sbs.Trainer.__new__(sbs.Trainer)
    trainer.net, trainer.process = "a", SimpleNamespace(stdout=[b"one\n", b"two \xff"])      # pyright: ignore[reportAttributeAccessIssue]
    trainer._pass_on()
    assert json.loads(written[0])["net"] == "a"
    assert written[0].endswith("}\n")
    assert written[1:] == ["a| one\n", "a| two \ufffd\n"]


def test_under_the_documented_flags_a_tool_finds_no_path_of_this_program(tmp_path: Path) -> None:
    """``-I`` puts no folder of the script on the path, so this program adds its checkout, and has to take it away again."""
    tool = tmp_path / "tool.py"
    tool.write_text("import sys\nprint(sys.argv[1], sys.flags.isolated, sys.path, flush=True)\n")
    program = REPO / "scripts" / "side_by_side.py"
    done = subprocess.run([sys.executable, "-IBu", str(program), "--net", "a=1000", "--device", "cpu", "--", str(tool), "{net}"],
                          env=gpu_free_env(ENV), capture_output=True, text=True, timeout=60, check=True)
    (line,) = [x for x in done.stdout.splitlines() if x.startswith("a| ")]
    assert line.startswith("a| a 1 ")
    assert repr(str(REPO)) not in line


def _content(checkpoint: Path) -> str:
    """sha256 over all that torch.save wrote but the folder's name inside the archive, which holds the writer's pid."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(checkpoint) as z:
        for name in z.namelist():
            digest.update(name.partition("/")[2].encode() + b"\0" + z.read(name))
    return digest.hexdigest()


def test_nets_trained_beside_each_other_end_on_the_bytes_of_a_run_alone(tmp_path: Path) -> None:
    """The loop's own replay, with a net's seed as its name."""
    sources = _sources_file(tmp_path, _source_run(tmp_path, 1), [1])
    tool = [str(REPO / "scripts" / "simple_rl_loop.py"), *_argv(tmp_path / "@where@" / "{net}", sources, _model_config(tmp_path), "--seed", "{net}")]

    def command(where: str, net: str) -> list[str]:
        return [x.replace("@where@", where).replace("{net}", net) for x in tool]

    for net in ("5", "6"):
        subprocess.run([sys.executable, *command("alone", net)], env=gpu_free_env(ENV), check=True, capture_output=True, timeout=300)
    subprocess.run([sys.executable, str(REPO / "scripts" / "side_by_side.py"), "--net", "5=1000", "--net", "6=1000", "--device", "cpu", "--",
                    *command("beside", "{net}")], env=gpu_free_env(ENV), check=True, capture_output=True, timeout=300)
    sha = {(where, net, name): _content(tmp_path / where / net / name)
           for where in ("alone", "beside") for net in ("5", "6") for name in ("model.pt", "model_avg.pt")}
    for net in ("5", "6"):
        for name in ("model.pt", "model_avg.pt"):     # model.pt holds the optimizer's state too
            assert sha["beside", net, name] == sha["alone", net, name], (net, name)
    assert len(set(sha.values())) == 4     # two nets, not one net twice


# ---------------------------------------------------------------- the gate and the card's memory (no GPU is touched)


def _owner_on_a_card(monkeypatch: pytest.MonkeyPatch, status: str, free: int) -> list[str]:
    """The owner with a gate and a card of the test's; returns the nets it starts."""
    started: list[str] = []

    class Done:
        def __init__(self, net: str, *_: Any) -> None:
            started.append(net)
            self.net, self.ended, self.process = net, 0, SimpleNamespace(pid=0)

        def finished(self) -> bool:
            return True

    monkeypatch.setattr(sbs, "require_gpu_idle", lambda *_a, **_k: GateDecision(0, status))
    monkeypatch.setattr(sbs, "card_mib", lambda field: {"memory.free": free}[field])
    monkeypatch.setattr(sbs, "Trainer", Done)
    monkeypatch.setattr(sbs.signal, "signal", lambda *_: None)
    return started


LIMITS = {"a": 7000, "b": 9000}
NEED = 7000 + 9000 + 2 * sbs.CONTEXT_MIB


def test_the_run_starts_on_a_plain_pass_with_room_for_all_limits(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    started = _owner_on_a_card(monkeypatch, "OK", NEED + 500)
    assert sbs.own(LIMITS, 500, "cuda", ["tool"]) == 0
    assert started == ["a", "b"]
    assert _events(capsys.readouterr().out)["allowed_mib"] == NEED


def test_a_run_that_could_overfill_the_card_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _owner_on_a_card(monkeypatch, "OK", NEED + 499)
    with pytest.raises(SystemExit, match="not started"):
        sbs.own(LIMITS, 500, "cuda", ["tool"])
    assert not started


@pytest.mark.parametrize(("flags", "reserve"), [([], sbs.RESERVE_MIB), (["--reserve-mib", "3000"], 3000), (["--reserve-mib", "0"], 0)])
def test_the_command_lines_reserve_stays_free(monkeypatch: pytest.MonkeyPatch, flags: list[str], reserve: int) -> None:
    argv = [*(x for n, mib in LIMITS.items() for x in ("--net", f"{n}={mib}")), *flags, "--", __file__, "{net}"]
    started = _owner_on_a_card(monkeypatch, "OK", NEED + reserve)
    assert sbs.main(argv) == 0
    assert started == ["a", "b"]
    started = _owner_on_a_card(monkeypatch, "OK", NEED + reserve - 1)
    with pytest.raises(SystemExit, match=f"{reserve} MiB must stay free"):
        sbs.main(argv)
    assert not started


class _Replaced(BaseException):
    """execve does not come back."""


@pytest.mark.parametrize(("device", "before", "again"), [("cpu", None, True), ("cpu", "0", True), ("cpu", "", False), ("cuda", None, False)])
def test_an_owner_on_the_cpu_is_no_gpu_work_to_the_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, device: str, before: str | None, again: bool) -> None:
    """The gate reads the environment that a process was started with, so the owner starts itself once more with the card hidden."""
    said: list[tuple[str, list[str], dict[str, str]]] = []

    def replace(path: str, argv: list[str], env: dict[str, str]) -> None:
        said.append((path, argv, env))
        raise _Replaced

    started = _owner_on_a_card(monkeypatch, "OK", 32000)
    monkeypatch.setattr(sbs.os, "execve", replace)
    line = ["python3", "-IBu", "/x/scripts/side_by_side.py", "--device", device, "--net", "a=7000", "--", __file__, "{net}"]
    monkeypatch.setattr(sys, "orig_argv", line)
    monkeypatch.delenv("PYTORCH_NVML_BASED_CUDA_CHECK", raising=False)      # the suite sets it too
    if before is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", before)
    if not again:
        assert sbs.main(line[3:]) == 0
        assert (started, said) == (["a"], [])
        return
    with pytest.raises(_Replaced):
        sbs.main(line[3:])
    ((path, argv, env),) = said
    assert not started
    assert (path, argv) == (sys.executable, [sys.executable, *line[1:]])
    assert env == {**os.environ, **GPU_FREE}
    # And that is what the gate of another launch leaves out, while the same command line on the card refuses it.
    proc = Proc(tmp_path / "proc")
    seams = gpu_gate.Seams(proc_root=proc.root, home=tmp_path, uid=UID, pid=SELF, nvidia_smi=FakeSmi(), sleep=lambda _: None, gpu_rdevs=lambda: {GPU_RDEV},
                           fd_stat=proc.fd_stat)
    proc.add(900, 1, argv, environ=[f"{k}={v}" for k, v in env.items() if k.startswith("CUDA")])
    assert gpu_gate.check("another", env={}, seams=seams).status == "OK"
    proc.add(900, 1, argv)
    assert gpu_gate.check("another", env={}, seams=seams).status == "REFUSED"


@pytest.mark.parametrize("status", ["OK allowed", "OK shared", "OK inherited", "OK no-gpu"])
def test_a_forced_shared_or_inherited_pass_starts_nothing(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    started = _owner_on_a_card(monkeypatch, status, 32000)
    assert sbs.own(LIMITS, 500, "cuda", ["tool"]) == 8
    assert not started


@pytest.mark.parametrize(("device", "hidden"), [("cpu", True), ("cuda", False)])
def test_without_gate_and_limit_a_trainer_sees_no_card(monkeypatch: pytest.MonkeyPatch, device: str, hidden: bool) -> None:
    given: list[dict[str, str] | None] = []
    argv: list[str] = []

    def start(command: list[str], env: dict[str, str] | None, **_k: Any) -> SimpleNamespace:
        given.append(env)
        argv.extend(command)
        return SimpleNamespace(stdout=[])

    monkeypatch.setattr(sbs.subprocess, "Popen", start)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("PYTORCH_NVML_BASED_CUDA_CHECK", raising=False)      # the suite sets it too
    sbs.Trainer("a", 7000, device, ["tool"])
    (env,) = given
    assert argv[argv.index("--child"):] == ["--child", str(os.getpid()), "--net", "a=7000", "--device", device, "--", "tool"]
    if hidden:
        assert env is not None
        assert env.items() >= GPU_FREE.items()
    else:
        assert env is None      # it needs the owner's mark in the environment to pass the gate


def _trainer_on_a_card(monkeypatch: pytest.MonkeyPatch, status: str, keeps: bool = True) -> list[Any]:
    """A trainer's own process with a gate and a torch of the test's; returns what it did, in order."""
    did: list[Any] = []
    share = [1.0]

    def limit(fraction: float, _device: int) -> None:
        did.append(round(fraction * 32768))
        share[0] = fraction if keeps else 1.0

    cuda = SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=32768 * 2**20),
                           set_per_process_memory_fraction=limit, get_per_process_memory_fraction=lambda _: share[0],
                           max_memory_reserved=lambda _: 5000 * 2**20)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(sbs, "require_gpu_idle", lambda *_a, **_k: did.append("gate") or GateDecision(0, status))
    monkeypatch.setattr(sbs, "die_with", did.append)
    monkeypatch.setattr(sbs.runpy, "run_path", lambda path, run_name: did.append((path, run_name, list(sys.argv))))
    monkeypatch.setattr(sbs, "as_started_by_itself", lambda command: setattr(sys, "argv", command))
    monkeypatch.setattr(sys, "argv", [])
    return did


def test_a_trainer_passes_the_gate_and_takes_its_limit_before_the_tool_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    did = _trainer_on_a_card(monkeypatch, "OK inherited")
    sbs.main(["--child", "77", "--net", "a=7000", "--", __file__, "train", "--arm", "a"])
    assert did == [77, "gate", 7000, (__file__, "__main__", [__file__, "train", "--arm", "a"])]


def test_a_trainer_says_its_memory_also_when_the_tool_ends_the_process(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _trainer_on_a_card(monkeypatch, "OK inherited")

    def stopped(*_a: Any, **_k: Any) -> None:
        raise SystemExit(9)

    monkeypatch.setattr(sbs.runpy, "run_path", stopped)
    with pytest.raises(SystemExit) as stop:
        sbs.child(77, 7000, "cuda", ["tool"])
    assert stop.value.code == 9
    said = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (said["side_by_side"], said["reserved_mib"], said["limit_mib"]) == ("peak", 5000, 7000)


def test_a_trainer_without_an_owner_or_without_its_limit_does_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    did = _trainer_on_a_card(monkeypatch, "OK")
    with pytest.raises(SystemExit, match="not started by the owner"):
        sbs.child(77, 7000, "cuda", ["tool"])
    assert did == [77, "gate"]
    did = _trainer_on_a_card(monkeypatch, "OK inherited", keeps=False)
    with pytest.raises(SystemExit, match="memory share"):
        sbs.child(77, 7000, "cuda", ["tool"])
    assert did == [77, "gate", 7000]


def test_a_trainer_whose_owner_is_gone_already_does_not_run() -> None:
    code = f"import sys; sys.path.insert(0, {str(REPO)!r}); from scripts import side_by_side as s; s.die_with(s.os.getpid()); print('ran')"
    done = subprocess.run([sys.executable, "-c", code], env=gpu_free_env(ENV), capture_output=True, text=True, timeout=60, check=False)
    assert (done.returncode, done.stdout) == (1, "")
    assert "is gone" in done.stderr


@pytest.mark.parametrize("argv", [
    ["--net", "a=7000", "--", __file__, "train"],                              # every trainer the same net
    ["--net", "a=7000", "--net", "a=8000", "--", __file__, "{net}"],
    [*(x for n in "abcde" for x in ("--net", f"{n}=1000")), "--", __file__, "{net}"],
    ["--net", "a", "--", __file__, "{net}"],
    ["--net", "a=7000", "{net}"],
])
def test_usage(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        sbs.main(argv)
    assert stop.value.code == 2
