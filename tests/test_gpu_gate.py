"""GPU launch gate (chess_anti_engine/utils/gpu_gate.py): every clause fires, without the real device.

Every probe is replaced: nvidia-smi by a callable (or a fake binary on PATH for the CLI), /proc by a
fake tree, the GPU device set and fd stats by seams, HOME by a temp dir. No test imports torch.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate as g
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]
UID = 4242
SELF = 500
GPU_RDEV = 0xBEEF


class FakeSmi:
    def __init__(self, memory=(2000,), util=(0,), fail: str | None = None, raw: dict | None = None):
        self.memory, self.util, self.fail, self.raw = memory, util, fail, raw or {}
        self.calls = 0

    def __call__(self, args):
        self.calls += 1
        kind = "memory" if "memory.used" in args[0] else "util"
        if self.fail == kind or self.fail == "all":
            raise RuntimeError(f"nvidia-smi {kind} exited 9")
        if kind in self.raw:
            return self.raw[kind]
        return "\n".join(str(v) for v in (self.memory if kind == "memory" else self.util)) + "\n"


class Proc:
    """A fake /proc tree; fd entries are files whose stat is given by `fd_stats`."""

    def __init__(self, root: Path):
        self.root = root
        self.fd_stats: dict[Path, object] = {}
        self.add(1, 0, ["init"], uid=0)
        self.add(400, 1, ["bash"])
        self.add(SELF, 400, ["python3", "scripts/arena_standard.py"])

    def add(self, pid, ppid, argv, *, uid=UID, environ=(), gpu_fd=False, unreadable=False):
        d = self.root / str(pid)
        (d / "fd").mkdir(parents=True, exist_ok=True)
        (d / "status").write_text(f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nPPid:\t{ppid}\n")
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "environ").write_bytes(b"\0".join(e.encode() for e in environ) + (b"\0" if environ else b""))
        fd0 = d / "fd" / "0"
        fd0.write_text("")
        if gpu_fd:
            fd3 = d / "fd" / "3"
            fd3.write_text("")
            self.fd_stats[fd3] = SimpleNamespace(st_mode=stat.S_IFCHR | 0o600, st_rdev=GPU_RDEV)
        if unreadable:
            self.fd_stats[fd0] = PermissionError("denied")
        return d

    def fd_stat(self, path):
        v = self.fd_stats.get(path)
        if isinstance(v, BaseException):
            raise v
        if v is not None:
            return v
        return os.stat(path)


@pytest.fixture
def world(tmp_path):
    proc = Proc(tmp_path / "proc")
    home = tmp_path / "home"
    home.mkdir()
    smi = FakeSmi()

    def seams(**kw):
        base: dict[str, Any] = {"proc_root": proc.root, "home": home, "uid": UID, "pid": SELF, "nvidia_smi": smi,
                    "sleep": lambda s: None, "gpu_rdevs": lambda: {GPU_RDEV}, "fd_stat": proc.fd_stat, "dev_root": tmp_path / "dev"}
        base.update(kw)
        return g.Seams(**base)

    return SimpleNamespace(proc=proc, home=home, smi=smi, seams=seams)


ENV: dict[str, str] = {}  # GPU visible, no override, no marker


def decide(world, env=None, **kw):
    seams = kw.pop("seams", None) or world.seams()
    return g.check("arena_standard", env=ENV if env is None else env, seams=seams, **kw)


def test_idle_gpu_passes_and_names_the_marker(world):
    d = decide(world)
    assert d.status == "OK"
    assert d.code == 0
    assert d.marker == f"{SELF}:arena_standard"


def test_memory_above_default_ceiling_refuses_and_prints_value_and_ceiling(world):
    world.smi.memory = (g.DEFAULT_MEMORY_CEILING_MIB + 1,)
    d = decide(world)
    assert d.code == g.EXIT_REFUSED
    assert str(g.DEFAULT_MEMORY_CEILING_MIB + 1) in d.reasons[0]
    assert str(g.DEFAULT_MEMORY_CEILING_MIB) in d.reasons[0]
    world.smi.memory = (g.DEFAULT_MEMORY_CEILING_MIB,)
    assert decide(world).code == 0


def test_default_ceiling_is_the_banked_idle_maximum_plus_margin():
    assert g.DEFAULT_MEMORY_CEILING_MIB == 3382 + 512


def test_baseline_file_sets_the_ceiling(world):
    f = world.home / "chess-artifacts/operations/GPU_IDLE_BASELINE"
    f.parent.mkdir(parents=True)
    f.write_text("idle_mib=2181 measured 2026-11-22\n")
    world.smi.memory = (2181 + 513,)
    d = decide(world)
    assert d.code == 8
    assert "idle_mib=2181" in d.reasons[0]
    world.smi.memory = (2181 + 512,)
    assert decide(world).code == 0


@pytest.mark.parametrize("text", ["idle_mib=abc", "no token", "idle_mib=5000"])
def test_malformed_baseline_refuses(world, text):
    f = world.home / "chess-artifacts/operations/GPU_IDLE_BASELINE"
    f.parent.mkdir(parents=True)
    f.write_text(text)
    assert decide(world).code == 8


def test_utilisation_at_ten_percent_refuses_nine_passes(world):
    world.smi.util = (9,)
    assert decide(world).code == 0
    world.smi.util = (10,)
    d = decide(world)
    assert d.code == 8
    assert "utilisation reached 10" in d.reasons[0]


def _full_sampling_reference(smi, sleep):
    """``probe_utilisation`` before the early refusal (main at 4a5b75e6a), verbatim but for names:
    the oracle the early-exit version must agree with on every decision."""
    peak = 0
    try:
        for i in range(g.UTIL_SAMPLES):
            peak = max(peak, *g._int_lines(smi(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]),
                                           "utilisation"))
            if i < g.UTIL_SAMPLES - 1:
                sleep(1.0)
    except Exception as exc:
        return f"utilisation probe failed: {exc}", "utilisation: unreadable"
    seen = f"utilisation max {peak} % over {g.UTIL_SAMPLES} samples"
    if peak >= g.UTIL_LIMIT_PCT:
        return f"GPU utilisation reached {peak} % ({g.UTIL_SAMPLES} samples; needs < {g.UTIL_LIMIT_PCT} %)", seen
    return None, seen


class _RaiseError:
    pass


class _RaiseTimeout:
    pass


# Readings around the 10 % limit, a two-GPU reading on each side, and every unreadable shape:
# a raising probe (nonzero exit), a timed-out probe, no line, "N/A", and a None return.
_READINGS = ["0", "9", "10", "11", "97", "3\n9", "9\n10", _RaiseError, _RaiseTimeout, "", "N/A", None]


def _limit_reached(reading) -> bool:
    return isinstance(reading, str) and reading.strip() != "" and all(v.isdigit() for v in reading.split()) \
        and max(int(v) for v in reading.split()) >= g.UTIL_LIMIT_PCT


def _readable(reading) -> bool:
    return isinstance(reading, str) and reading.strip() != "" and all(v.isdigit() for v in reading.split())


class _Sequence:
    def __init__(self, readings):
        self.readings, self.calls, self.sleeps = readings, 0, []

    def smi(self, _args):
        reading = self.readings[self.calls]
        self.calls += 1
        if reading is _RaiseError:
            raise RuntimeError("nvidia-smi --query-gpu=utilization.gpu exited 9")
        if reading is _RaiseTimeout:
            raise subprocess.TimeoutExpired("nvidia-smi", 20)
        return reading

    def sleep(self, seconds):
        self.sleeps.append(seconds)


def test_early_refusal_decides_exactly_what_full_sampling_decides_on_every_sequence():
    """Every 5-sample sequence over _READINGS (12**5 = 248,832). A pass stays a pass with the same
    five samples and spacing; every refusal stays a refusal. The one stated difference: a sample at
    or above the limit followed later by an unreadable sample was refused as "probe failed" and is
    now refused as "utilisation reached" (same decision, same exit code; the unreadable sample is
    never taken). An unreadable sample before any refusing one is still "probe failed"."""
    import itertools

    assert g.UTIL_SAMPLES == 5
    for readings in itertools.product(_READINGS, repeat=g.UTIL_SAMPLES):
        old, new = _Sequence(readings), _Sequence(readings)
        old_reason, old_seen = _full_sampling_reference(old.smi, old.sleep)
        new_reason, new_seen = g.probe_utilisation(new.smi, new.sleep)
        decisive = next(i for i, r in enumerate([*readings, "0"]) if i == len(readings) or not _readable(r)
                        or _limit_reached(r))
        if old_reason is None:
            assert new_reason is None, readings
            assert (new_seen, new.calls, new.sleeps) == (old_seen, 5, [1.0] * 4), readings
            continue
        assert new_reason is not None, readings  # a refusal never turns into a pass
        assert new.calls == decisive + 1, readings
        assert new.sleeps == [1.0] * decisive, readings
        if _limit_reached(readings[decisive]):
            taken = [r for r in readings[:decisive + 1] if isinstance(r, str)]  # all readable up to here
            assert len(taken) == decisive + 1, readings
            peak = max(int(v) for r in taken for v in r.split())
            assert new_reason == (f"GPU utilisation reached {peak} % at sample {decisive + 1}/5 "
                                  f"(needs < {g.UTIL_LIMIT_PCT} %)"), readings
        else:
            assert new_reason == old_reason, readings  # the same probe error, never swallowed
            assert new_reason.startswith("utilisation probe failed: "), readings


def test_an_idle_gpu_still_takes_every_utilisation_sample_one_second_apart(world):
    sleeps: list[float] = []
    d = decide(world, seams=world.seams(sleep=sleeps.append))
    assert d.code == 0
    assert sleeps == [1.0] * (g.UTIL_SAMPLES - 1)
    assert world.smi.calls == 1 + g.UTIL_SAMPLES  # one memory query, every utilisation sample


@pytest.mark.parametrize(("util", "fail_after"), [((97,), None), ((10,), None), ((97,), "util")])
def test_a_busy_first_sample_refuses_through_check_with_exit_8(world, util, fail_after):
    class FirstBusyThenFails(FakeSmi):
        def __call__(self, args):
            if fail_after and "utilization" in args[0] and self.calls >= 2:
                raise RuntimeError("nvidia-smi utilization exited 9")
            return super().__call__(args)

    smi = FirstBusyThenFails(util=util)
    sleeps: list[float] = []
    d = decide(world, seams=world.seams(nvidia_smi=smi, sleep=sleeps.append))
    assert d.code == g.EXIT_REFUSED
    assert f"GPU utilisation reached {util[0]} % at sample 1/{g.UTIL_SAMPLES}" in d.reasons[0]
    assert sleeps == []
    assert smi.calls == 2  # memory, then one utilisation sample


@pytest.mark.parametrize("smi", [FakeSmi(fail="memory"), FakeSmi(fail="util"),
                                 FakeSmi(raw={"memory": "N/A\n"}), FakeSmi(raw={"util": ""})])
def test_every_nvidia_smi_failure_refuses(world, smi):
    d = decide(world, seams=world.seams(nvidia_smi=smi))
    assert d.code == 8
    assert any("probe failed" in r for r in d.reasons)


def test_listed_sibling_argv_refuses(world):
    world.proc.add(600, 400, ["python3", "-u", "scripts/match_vs_uci.py", "--engine-a", "x"])
    d = decide(world)
    assert d.code == 8
    assert "pid 600 (match_vs_uci.py)" in d.reasons[0]


def test_live_run_module_refuses(world):
    world.proc.add(601, 1, ["python3", "-m", "chess_anti_engine.run", "--mode", "tune"])
    d = decide(world)
    assert d.code == 8
    assert "-m chess_anti_engine.run" in d.reasons[0]


def test_cpu_only_environ_exempts_the_argv_clause_only(world):
    world.proc.add(602, 400, ["python3", "scripts/arena_standard.py"], environ=["CUDA_VISIBLE_DEVICES="])
    d = decide(world)
    assert d.code == 0
    assert any("exempt" in n for n in d.notes)
    world.proc.add(603, 400, ["python3", "scripts/arena_standard.py"], environ=["CUDA_VISIBLE_DEVICES="], gpu_fd=True)
    d = decide(world)
    assert d.code == 8
    assert "holds the GPU device: pid 603" in d.reasons[0]


def test_duplicate_cuda_visible_entry_is_not_exempt(world):
    world.proc.add(604, 400, ["python3", "scripts/arena_standard.py"],
                   environ=["CUDA_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=0"])
    assert decide(world).code == 8


def test_unnamed_gpu_device_holder_refuses(world):
    world.proc.add(605, 1, ["some_unlisted_binary"], gpu_fd=True)
    d = decide(world)
    assert d.code == 8
    assert "pid 605" in d.reasons[0]


def test_other_users_are_not_scanned(world):
    world.proc.add(606, 1, ["python3", "-m", "chess_anti_engine.run"], uid=7, gpu_fd=True)
    assert decide(world).code == 0


def test_unreadable_fds_refuse_except_allowlisted_agents(world):
    world.proc.add(607, 1, ["/usr/bin/ssh-agent"], unreadable=True)
    assert decide(world).code == 0
    world.proc.add(608, 1, ["/usr/bin/other"], unreadable=True)
    d = decide(world)
    assert d.code == 8
    assert "cannot read fd" in d.reasons[0]


def test_ancestors_and_descendants_are_excluded(world):
    world.proc.add(400, 1, ["bash", "scripts/tcec_autotune.sh"], gpu_fd=True)  # the caller's parent
    world.proc.add(700, SELF, ["python3", "scripts/bench_uci_engine.py"], gpu_fd=True)  # own child
    assert decide(world).code == 0


def test_sibling_copy_of_the_same_launcher_refuses(world):
    world.proc.add(701, 400, ["python3", "scripts/arena_standard.py"])
    assert decide(world).code == 8


def test_no_gpu_device_with_nvidia_smi_present_refuses(world):
    d = decide(world, seams=world.seams(gpu_rdevs=set))
    assert d.code == 8
    assert "cannot identify the GPU device" in d.reasons[0]


def test_no_gpu_host_passes_without_probing(world, monkeypatch):
    monkeypatch.setattr(g.shutil, "which", lambda name: None)
    d = decide(world, seams=world.seams(nvidia_smi=None, gpu_rdevs=set))
    assert d.status == "OK no-gpu"


def test_nvidia_smi_absent_but_device_present_refuses(world, monkeypatch):
    monkeypatch.setattr(g.shutil, "which", lambda name: None)
    monkeypatch.setattr(g, "_run_smi", lambda args: (_ for _ in ()).throw(FileNotFoundError("nvidia-smi")))
    d = decide(world, seams=world.seams(nvidia_smi=None))
    assert d.code == 8


def test_cpu_only_caller_passes_without_probing(world):
    smi = FakeSmi(fail="all")
    d = decide(world, env={"CUDA_VISIBLE_DEVICES": ""}, seams=world.seams(nvidia_smi=smi))
    assert d.status == "OK cpu-only"
    assert smi.calls == 0
    assert d.marker is None
    d = decide(world, device="cpu", seams=world.seams(nvidia_smi=smi))
    assert d.status == "OK cpu-only"
    assert smi.calls == 0


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "auto", None])
def test_gpu_devices_are_probed(world, device):
    world.smi.memory = (30000,)
    assert decide(world, device=device).code == 8


def test_override_passes_a_busy_gpu_and_records_what_it_saw(world):
    world.smi.memory = (30000,)
    d = decide(world, allow_reason="owner engine check")
    assert d.status == "OK allowed"
    assert d.code == 0
    assert any("owner engine check" in n and "30000" in n for n in d.notes)
    assert d.marker == f"{SELF}:arena_standard:allowed"  # the override travels to the children


def test_override_passes_even_when_probes_fail(world):
    d = decide(world, allow_reason="pause window", seams=world.seams(nvidia_smi=FakeSmi(fail="all")))
    assert d.status == "OK allowed"


def test_env_twin_override(world):
    world.smi.memory = (30000,)
    assert decide(world, env={g.ENV_ALLOW: "wrapper reason"}).status == "OK allowed"


@pytest.mark.parametrize(("kw", "env"), [({"allow_reason": ""}, {}), ({"allow_reason": "   "}, {}), ({}, {g.ENV_ALLOW: ""})])
def test_empty_override_reason_is_a_usage_error(world, kw, env):
    with pytest.raises(g.GateUsageError):
        decide(world, env=env, **kw)


def test_children_of_a_gated_parent_pass_inherited_and_forgery_does_not(world):
    # parent P gated; sibling 1 runs on the GPU; sibling 2 (us) passes as inherited
    world.proc.add(800, 400, ["python3", "scripts/bench_multi_worker.py"])
    world.proc.add(801, 800, ["python3", "-m", "chess_anti_engine.worker"], gpu_fd=True)
    world.proc.add(802, 800, ["python3", "-m", "chess_anti_engine.worker"])
    env = {g.ENV_PASSED: "800:bench_multi_worker"}
    d = decide(world, env=env, seams=world.seams(pid=802))
    assert d.status == "OK inherited"
    # an unrelated process carrying the same (forged) variable gets the full check and refuses
    world.proc.add(900, 1, ["python3", "scripts/match_checkpoints.py"])
    d = decide(world, env=env, seams=world.seams(pid=900))
    assert d.code == 8
    assert any("does not name a strict non-init ancestor" in n for n in d.notes)


def test_a_launch_looks_at_the_card_again_between_its_children(world):
    """still_alone: the memory and the holders of the device, not the utilisation. A foreign job counts whatever the owner's leave to share."""
    slept: list[float] = []

    def looks(*memory: int, own_mib: int = 0, asks: bool = True, **kw: Any) -> tuple[str | None, int | None]:
        slept.clear()
        world.smi.calls, left = 0, list(memory)

        def smi(args):
            world.smi.memory = (left.pop(0) if len(left) > 1 else left[0],)
            return world.smi(args)

        return g.still_alone(world.seams(nvidia_smi=smi, sleep=slept.append, **kw), own_mib, asks)

    ceiling = g.DEFAULT_MEMORY_CEILING_MIB
    world.smi.util = (99,)
    assert (looks(ceiling), world.smi.calls, slept) == ((None, ceiling), 1, [])
    assert (looks(20_000, 9_000, 3_000), slept) == ((None, 3_000), [1.0, 1.0])  # the memory of the child before comes back
    why, seen = looks(ceiling + 1)
    assert why is not None
    assert why.startswith(f"GPU memory.used {ceiling + 1} MiB > ceiling")
    assert (seen, world.smi.calls, slept) == (ceiling + 1, g.SETTLE_READINGS, [1.0] * (g.SETTLE_READINGS - 1))
    assert looks(ceiling + 6_384, own_mib=6_384) == (None, ceiling + 6_384)  # a child that loads ahead of its turn holds so much
    why, _ = looks(ceiling + 6_385, own_mib=6_384)
    assert why is not None
    assert why.startswith(f"GPU memory.used {ceiling + 6_385} MiB > ceiling")
    assert "6384 of this launch's own" in why
    world.smi.fail = "memory"
    assert str(looks(0)[0]).startswith("memory probe failed")
    assert (looks(0, asks=False), world.smi.calls) == ((None, None), 0)  # its children compute, and a card at work may not answer
    world.smi.fail = None
    world.proc.add(501, SELF, ["python3", "child.py"], gpu_fd=True)  # its own
    assert looks(3_000)[0] is None
    world.proc.add(900, 1, ["python3", "a\ngpu_gate: x: OK"], gpu_fd=True)
    policy = world.home / g.SHARING_FILE.removeprefix("~/")
    policy.parent.mkdir(parents=True)
    policy.write_text("2026-12-21\nforeign=/\n")
    assert looks(3_000)[0] == "a process holds the GPU device: pid 900 via fd 3: python3 a gpu_gate: x: OK"
    assert looks(3_000, asks=False) == ("a process holds the GPU device: pid 900 via fd 3: python3 a gpu_gate: x: OK", None)
    world.proc.add(900, 1, ["python3", "scripts/match_checkpoints.py"])
    (world.proc.root / "900/fd/3").unlink()
    assert "GPU work is running: pid 900" in str(looks(3_000)[0])


SMI = "/usr/lib/wsl/lib/nvidia-smi"
ASKS = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"]


def _runs(world, argv: list[str], file: str | None = SMI, *, uid: int = 0, mode: int = stat.S_IFREG | 0o555) -> None:
    """Process 900 holds the device and runs ``file``, whose owner and mode these are; None: nobody can read which file."""
    d = world.proc.add(900, 400, argv, gpu_fd=True)
    if file is not None:
        (d / "exe").symlink_to(file)
        world.proc.fd_stats[d / "exe"] = SimpleNamespace(st_uid=uid, st_mode=mode)


@pytest.mark.parametrize("argv", [ASKS, ["nvidia-smi"], [SMI, "-q"], ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv", "--id=0"], ["nvidia-smi", "-L"]])
def test_the_look_between_two_children_lets_a_query_be_and_the_full_check_does_not(world, argv):
    """It holds the device until the driver answers, beside a card at work for minutes, and computes nothing."""
    _runs(world, argv)
    for asks in (True, False):
        queries: list[str] = []
        assert g.still_alone(world.seams(), asks=asks, queries=queries)[0] is None
        assert queries == [f"pid 900: {' '.join(argv)}"]
        assert g.still_alone(world.seams(), asks=asks)[0] is None
    d = decide(world)
    assert (d.code, d.reasons) == (g.EXIT_REFUSED, [f"a process holds the GPU device: pid 900 via fd 3: {' '.join(argv)}"])


@pytest.mark.parametrize("beside", ["holds the device", "is a listed job", "cannot be read"])
def test_a_query_hides_no_job(world, beside):
    _runs(world, ASKS)
    world.proc.add(901, 1, ["python3", "scripts/match_checkpoints.py" if beside == "is a listed job" else "own.py"], gpu_fd=beside == "holds the device", unreadable=beside == "cannot be read")
    assert "pid 901" in str(g.still_alone(world.seams(), asks=False)[0])


@pytest.mark.parametrize(("argv", "how"), [
    ([*ASKS, "-l", "5"], {}), ([*ASKS, "--loop=5"], {}), (["nvidia-smi", "dmon"], {}), (["nvidia-smi", "-pl", "300"], {}), (["nvidia-smi", "--gpu-reset"], {}),
    (ASKS, {"file": "/usr/bin/python3.12"}), (ASKS, {"file": "/usr/bin/bash"}), (ASKS, {"file": f"{SMI} (deleted)"}), (ASKS, {"file": None}),
    (ASKS, {"uid": UID}), (ASKS, {"mode": stat.S_IFREG | 0o775}), (ASKS, {"mode": stat.S_IFREG | 0o757}),
], ids=["loop", "long loop", "monitor", "setting", "reset", "python by that name", "script by that name", "replaced file", "unreadable", "the user's own file", "group may write", "all may write"])
def test_what_only_calls_itself_a_query_is_a_holder_like_any_other(world, argv, how):
    _runs(world, argv, **how)
    queries: list[str] = []
    assert str(g.still_alone(world.seams(), asks=False, queries=queries)[0]).startswith("a process holds the GPU device: pid 900 via fd 3: nvidia-smi")
    assert queries == []


def test_for_pid_must_be_an_ancestor(world):
    with pytest.raises(g.GateUsageError):
        decide(world, for_pid=999)
    assert decide(world, for_pid=400).marker == "400:arena_standard"


@pytest.mark.parametrize(("argv", "hit"), [
    (["python3", "-m", "chess_anti_engine.run"], "-m chess_anti_engine.run"),
    (["python3", "-mchess_anti_engine.worker"], "-m chess_anti_engine.worker"),
    (["python3", "-m", "chess_anti_engine.utils.gpu_gate", "--tool", "x"], None),
    (["python3", "-c", "open('scripts/arena_standard.py')"], None),
    (["/usr/bin/python3.12", "-X", "dev", "scripts/arena_standard.py"], "arena_standard.py"),
    (["bash", "scripts/train.sh", "start"], "train.sh"),
    (["bash", "-c", "sha256sum scripts/arena_standard.py"], None),
    (["/opt/lc0/lc0", "--backend=cuda"], "lc0"),
    (["dotnet", "Ceres.dll"], "Ceres.dll"),
    (["vim", "scripts/arena_standard.py"], None),
])
def test_argv_entry_point(argv, hit):
    assert g.argv_entry_point(argv) == hit


# ---------------------------------------------------------------- CLI and wrapper (fake nvidia-smi on PATH)


def fake_bin(tmp_path: Path, memory: int, util: int = 0) -> Path:
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    smi = b / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\ncase \"$1\" in --query-gpu=memory.used) echo {memory};; *) echo {util};; esac\n")
    smi.chmod(0o755)
    return b


def cli_env(tmp_path: Path, memory: int, **extra) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CAE_")}
    env.update(PATH=f"{fake_bin(tmp_path, memory)}:{env.get('PATH', '')}", HOME=str(tmp_path),
               CUDA_VISIBLE_DEVICES="", PYTORCH_NVML_BASED_CUDA_CHECK="1", PYTHONPATH=str(REPO))
    env[g.ENV_TEST] = "1"  # probe despite CUDA_VISIBLE_DEVICES= (empty); exit 97 after a pass
    env.update(extra)
    return env


@pytest.mark.parametrize("cmd", [[sys.executable, "-m", "chess_anti_engine.utils.gpu_gate"],
                                 ["bash", str(REPO / "scripts/gpu_gate.sh")]])
def test_cli_and_wrapper_exit_codes(tmp_path, cmd):
    busy = cli_env(tmp_path, 30000)
    r = subprocess.run([*cmd, "--tool", "t"], env=busy, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 8, r.stderr
    assert "REFUSED: GPU memory.used 30000 MiB" in r.stderr, r.stderr
    r = subprocess.run([*cmd, "--tool", "t", "--allow-busy-gpu", "cli test"], env=busy,
                       capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == g.EXIT_TEST_PASSED, r.stderr
    assert "BUSY-GPU OVERRIDE" in r.stderr
    assert "cli test" in r.stderr
    assert r.stdout.startswith(f"{g.ENV_PASSED}=")
    r = subprocess.run([*cmd, "--tool", "t", "--allow-busy-gpu", ""], env=busy, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 2
    r = subprocess.run([*cmd, "--tool", "t", "--for-pid", "999999999"], env=busy, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 2
    assert "not a strict non-init ancestor" in r.stderr


def test_cli_without_test_seam_short_circuits_cpu_only(tmp_path):
    # cli_env already sets both GPU-free variables; the wrap and the literal key let the
    # child-env guard resolve this env statically (tests/test_child_env_guard.py)
    env = gpu_free_env(cli_env(tmp_path, 30000))
    assert g.ENV_TEST == "CAE_GPU_GATE_TEST"
    env.pop("CAE_GPU_GATE_TEST")
    r = subprocess.run([sys.executable, "-m", "chess_anti_engine.utils.gpu_gate", "--tool", "t"],
                       env=env, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 0
    assert "OK cpu-only" in r.stderr
    assert r.stdout == ""


def test_gate_module_is_import_light():
    r = subprocess.run([sys.executable, "-c", "import sys, chess_anti_engine.utils.gpu_gate as m; "
                        "print('torch' in sys.modules, 'numpy' in sys.modules)"],
                       env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, check=False, timeout=60)
    assert r.stdout.strip() == "False False", r.stderr


# ── A launch that has passed is seen from then on ──────────────────────────


# A program that nobody has put on a list. Its /proc holds only the processes of the test, its GPU device is /dev/full.
LAUNCH = """
import os, subprocess, sys, time
from pathlib import Path
from chess_anti_engine.utils import gpu_gate as g
root = Path(sys.argv[1])
(root / "proc" / str(os.getpid())).symlink_to(f"/proc/{os.getpid()}")
seams = g.Seams(proc_root=root / "proc", dev_root=root / "dev", home=root, nvidia_smi=lambda _: "0", sleep=lambda _: None)
real, mark = g.check, {k: v for k, v in os.environ.items() if k == g.ENV_PASSED}
def check(tool, **kw):
    decision = real(tool, **kw, env=mark, seams=seams)
    if sys.argv[2:] == ["together"]:          # both have looked before either holds
        (root / f"looked-{os.getpid()}").touch()
        while len(list(root.glob("looked-*"))) < 2:
            time.sleep(0.01)
    return decision
g.check = check
print(g.require_gpu_idle("tool_of_tomorrow").status, flush=True)
if sys.argv[2:] == ["fork"]:
    pid = os.fork()
    if pid == 0:
        os._exit(sum(os.readlink(x) == "/dev/full" for x in Path("/proc/self/fd").iterdir() if x.exists()))
    print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), flush=True)
for command in sys.stdin:       # until the test closes the pipe
    print(subprocess.run(command.split(), stdin=subprocess.DEVNULL, capture_output=True, text=True).stdout.split(), flush=True)
"""


def _launch(root: Path, *more: str) -> subprocess.Popen[str]:
    return subprocess.Popen([sys.executable, str(root / "launch.py"), str(root), *more], cwd=REPO, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=gpu_free_env({"PATH": os.environ["PATH"], "PYTHONPATH": str(REPO)}))


def _machine(root: Path) -> None:
    for name in ("proc", "dev"):
        (root / name).mkdir()
    (root / "dev/dxg").symlink_to("/dev/full")
    (root / "launch.py").write_text(LAUNCH)


def test_two_launches_that_look_at_the_same_moment_do_not_both_pass(tmp_path):
    """Real processes. The first look of each is over before either holds the device. One or both must be refused, and say why."""
    _machine(tmp_path)
    both = [_launch(tmp_path, "together") for _ in range(2)]
    said = [p.stdout.readline() for p in both if p.stdout is not None]          # each holds or has ended; the one that passed waits for its pipe
    ends = [(p.returncode, err) for p in both for _, err in [p.communicate(timeout=60)]]
    refused = [err for code, err in ends if code == g.EXIT_REFUSED]
    assert len(refused) == said.count("") >= 1
    assert said.count("OK\n") == 2 - len(refused)
    for err in refused:
        assert "REFUSED: another launch began at the same moment: a process holds the GPU device: pid " in err
        assert "start one of them again" in err
        assert ": OK" not in err
    again = _launch(tmp_path)
    assert again.communicate(timeout=60)[0] == "OK\n"


def test_a_launch_that_passed_is_refused_company_until_it_ends_whatever_its_name(tmp_path):
    """Real processes. A tool reads its rows for seconds before torch opens the card: nothing but the gate can say so to the next one."""
    _machine(tmp_path)
    first = _launch(tmp_path, "fork")
    assert first.stdin is not None
    assert first.stdout is not None
    try:
        assert first.stdout.readline() == "OK\n"
        assert first.stdout.readline() == "0\n"          # a forked helper that outlives it must not hold up others
        second = _launch(tmp_path)
        out, err = second.communicate(timeout=60)
        assert (second.returncode, out) == (g.EXIT_REFUSED, "")
        assert f"a process holds the GPU device: pid {first.pid}" in err
        # Its own child passes, and holds the device itself; a program that it starts and that asks no gate has not got it.
        first.stdin.write(f"{sys.executable} {tmp_path}/launch.py {tmp_path}\nls -l /proc/self/fd\n")
        first.stdin.flush()
        assert first.stdout.readline() == "['OK', 'inherited']\n"
        helper = first.stdout.readline()
        assert "/proc/" in helper
        assert "/dev/full" not in helper
    finally:
        first.communicate(timeout=60)
    third = _launch(tmp_path)
    assert third.communicate(timeout=60)[0] == "OK\n"


@pytest.fixture
def held(monkeypatch):
    """What this process holds because of a gate; let go of at the end."""
    fds: list[int] = []
    monkeypatch.setattr(g, "_HELD", fds)
    monkeypatch.setenv(g.ENV_PASSED, "")
    monkeypatch.setenv(g.ENV_TEST, "0")
    yield fds
    for fd in fds:
        os.close(fd)


def _gate_with(monkeypatch, world, tmp_path, *, env=ENV, **seams):
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "dxg").symlink_to("/dev/full")
    real: Any = g.check
    monkeypatch.setattr(g, "check", lambda tool, **kw: real(tool, **kw, env=env, seams=world.seams(**{"dev_root": dev, **seams})))
    return dev


@pytest.mark.parametrize(("env", "device", "status", "holds"), [
    ({}, "cuda", "OK", 1),
    ({g.ENV_PASSED: "400:a_shell"}, "cuda", "OK inherited", 1),        # a shell's gate has ended: only the child can hold it
    ({g.ENV_ALLOW: "engine check"}, "cuda", "OK allowed", 1),
    ({"CUDA_VISIBLE_DEVICES": ""}, "cuda", "OK cpu-only", 0),
    ({}, "cpu", "OK cpu-only", 0),
])
def test_only_a_pass_to_the_card_holds_the_device(world, monkeypatch, tmp_path, held, env, device, status, holds):
    _gate_with(monkeypatch, world, tmp_path, env=env)
    world.smi.util = (0 if status == "OK" else 50,)
    assert g.require_gpu_idle("simple_rl_loop", device=device).status == status
    assert [os.readlink(f"/proc/self/fd/{fd}") for fd in held] == ["/dev/full"] * holds
    assert [os.get_inheritable(fd) for fd in held] == [False] * holds
    g.require_gpu_idle("simple_rl_loop", device=device)
    assert len(held) == holds                       # once is enough


def test_a_refused_launch_has_not_touched_the_device(world, monkeypatch, tmp_path, held):
    """It must not make the running job's next gate refuse."""
    _gate_with(monkeypatch, world, tmp_path)
    world.smi.util = (50,)
    with pytest.raises(SystemExit) as stop:
        g.require_gpu_idle("simple_rl_loop", device="cuda")
    assert (stop.value.code, held) == (g.EXIT_REFUSED, [])


@pytest.mark.parametrize(("env", "status"), [({}, "REFUSED"), ({g.ENV_ALLOW: "engine check"}, "OK allowed"), ({g.ENV_PASSED: "400:a_shell"}, "OK inherited")])
def test_the_gate_looks_again_once_it_holds(world, monkeypatch, tmp_path, held, capsys, env, status):
    """Another launch passes between the look and the hold. A forced launch and the child of one that passed go on, as they do beside anybody."""
    _gate_with(monkeypatch, world, tmp_path, env=env)
    world.smi.util = (50 if "allowed" in status else 0,)
    hold = g.hold_gpu_device

    def meanwhile(path: str) -> None:
        hold(path)
        world.proc.add(900, 1, ["python3", "tool_of_tomorrow.py"], gpu_fd=True)

    monkeypatch.setattr(g, "hold_gpu_device", meanwhile)
    if status != "REFUSED":
        assert g.require_gpu_idle("simple_rl_loop", device="cuda").status == status
        assert len(held) == 1
        return
    with pytest.raises(SystemExit) as stop:
        g.require_gpu_idle("simple_rl_loop", device="cuda")
    assert (stop.value.code, held, os.environ[g.ENV_PASSED]) == (g.EXIT_REFUSED, [], "")       # it lets go, so that the other one is not refused for it
    said = capsys.readouterr().err
    assert "REFUSED: another launch began at the same moment: a process holds the GPU device: pid 900 " in said
    assert "simple_rl_loop: OK" not in said


def test_a_launch_that_cannot_open_the_device_does_not_start(world, monkeypatch, tmp_path, held, capsys):
    """Nobody would see it, and CUDA could not open it either."""
    _gate_with(monkeypatch, world, tmp_path)

    def closed(*_a: Any) -> int:
        raise PermissionError("closed")

    with monkeypatch.context() as mp:
        mp.setattr(g.os, "open", closed)
        with pytest.raises(SystemExit) as stop:
            g.require_gpu_idle("simple_rl_loop", device="cuda")
    assert (stop.value.code, held, os.environ[g.ENV_PASSED]) == (g.EXIT_REFUSED, [], "")
    said = capsys.readouterr().err
    assert "REFUSED: cannot hold the GPU device" in said
    assert "simple_rl_loop: OK" not in said


@pytest.mark.parametrize("tool", ["bn_tool.py", "bts_tool.py", "gr_tool.py", "hs_tool.py", "hs_extra.py", "wf_tool.py", "fwdtest.py"])
def test_the_banks_tools_that_run_from_older_checkouts_are_known_by_name(world, tool):
    argv = ["/x/.venv/bin/python", "-IBu", f"/x/bank/scripts/{tool}", "train", "--device", "cuda", "--arm", "b7_1"]
    world.proc.add(900, 1, argv)
    assert f"({tool})" in decide(world).reasons[0]
    world.proc.add(900, 1, argv, environ=["CUDA_VISIBLE_DEVICES="])
    assert decide(world).status == "OK"


def test_no_test_can_hold_a_real_device(held):
    """The guard in ``conftest.py``. The path names nothing, so that a missing guard opens nothing either."""
    with pytest.raises(AssertionError, match="give its Seams a dev_root"):
        g.hold_gpu_device("/dev/no-such-gpu")
    assert held == []
