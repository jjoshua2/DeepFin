"""The launch gate's sharing policy (chess_anti_engine/utils/gpu_gate.py): off without its file or for a launcher that does not ask,
and else a pass only beside processes that run from a folder which the file names and are not this repository's, with the
memory the launch needs. Fake /proc, nvidia-smi and home, as in tests/test_gpu_gate.py; no process of a holder is started
and no GPU is asked. The checkouts are the real list of git."""

from __future__ import annotations

import datetime
import os
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate as g
from tests import test_gpu_gate as base_tests
from tests.test_gpu_gate import SELF, FakeSmi, Proc

FOREIGN = ["/venvs/physics/bin/python", "-u", "/work/physics/chain.py"]
TODAY = datetime.date(2026, 12, 23)
NEED = 20_000


def decide(world: Any, **kw: Any) -> g.GateDecision:
    """The decision for a launcher that asks to share and needs ``NEED``."""
    return base_tests.decide(world, **{"shared_need_mib": NEED, **kw})


class Smi(FakeSmi):
    """FakeSmi with a free-memory reading; ``asked`` holds every query."""

    def __init__(self) -> None:
        super().__init__()
        self.free: Any = (29000,)
        self.asked: list[str] = []

    def __call__(self, args):
        self.asked.append(args[0])
        if "memory.free" not in args[0]:
            return super().__call__(args)
        if isinstance(self.free, str):
            return self.free
        return "\n".join(map(str, self.free)) + "\n"


@pytest.fixture
def world(tmp_path):
    """An idle card, one foreign process that holds the device (pid 700), and the policy file that names its folder."""
    proc, smi, home, work = Proc(tmp_path / "proc"), Smi(), tmp_path / "home", tmp_path / "work/physics"
    policy = home / g.SHARING_FILE.removeprefix("~/")
    policy.parent.mkdir(parents=True)
    work.mkdir(parents=True)

    def allow(first: str = "2026-12-21", *lines: str) -> None:
        """Write the policy: its first line, and the named folder's line unless others are given."""
        policy.write_text("\n".join([first, *(lines or [f"foreign={work}"])]) + "\n")

    allow()

    def add(pid: int, ppid: int = 1, argv: list[str] | None = None, *, cwd: str | None = None, exe: str = "/usr/bin/python3.13",
            maps: str = "", **kw: Any) -> Path:
        d = proc.add(pid, ppid, FOREIGN if argv is None else argv, **{"gpu_fd": True, **kw})
        os.symlink(cwd or work, d / "cwd")
        os.symlink(exe, d / "exe")
        (d / "maps").write_text(maps)
        return d

    def seams(**kw: Any) -> g.Seams:
        base: dict[str, Any] = {"proc_root": proc.root, "home": home, "uid": 4242, "pid": SELF, "nvidia_smi": smi, "sleep": lambda s: None,
                                "gpu_rdevs": lambda: {0xBEEF}, "fd_stat": proc.fd_stat, "today": lambda: TODAY, "dev_root": tmp_path / "dev"}
        return g.Seams(**{**base, **kw})

    w = SimpleNamespace(proc=proc, home=home, smi=smi, seams=seams, policy=policy, add=add, tmp=tmp_path, work=work, allow=allow)
    w.held = add(700)
    return w


def _refused(world: Any, why: str) -> g.GateDecision:
    d = decide(world)
    assert (d.code, d.status, d.marker) == (g.EXIT_REFUSED, "REFUSED", None)
    assert any(why in r for r in d.reasons), d.reasons
    return d


# ── The three conditions ───────────────────────────────────────────────────


def test_a_foreign_holder_with_enough_memory_free_is_shared_with_and_named(world):
    world.smi.util = (97,)  # reported, and no reason to refuse
    d = decide(world)
    assert (d.code, d.status, d.marker) == (0, "OK shared", f"{SELF}:arena_standard:shared")
    assert d.readings == {"memory_used_mib": 2000, "memory_free_mib": 29000, "need_mib": 20000, "utilisation_pct": 97, "card_idle": False,
                          "foreign": [f"pid 700 holds the GPU device via fd 3: {' '.join(FOREIGN)}"]}
    said = "\n".join(d.notes)
    for part in ("GPU_SHARING_ALLOWED of 2026-12-21", "shared with: pid 700 holds the GPU device", "memory.used 2000 MiB",
                 "utilisation 97 %", "free 29000 MiB, needs 20000 MiB", "in use now; by whom cannot be told"):
        assert part in said


@pytest.mark.parametrize(("memory", "util", "idle"), [
    (g.DEFAULT_MEMORY_CEILING_MIB, 9, True), (g.DEFAULT_MEMORY_CEILING_MIB + 1, 9, False), (g.DEFAULT_MEMORY_CEILING_MIB, 10, False)])
def test_a_shared_pass_says_whether_the_whole_card_was_idle(world, memory, util, idle):
    """All that can be said of a holder that may only have the device open: nobody was using the card, or somebody was."""
    world.smi.memory, world.smi.util = (memory,), (util,)
    d = decide(world)
    assert (d.status, d.readings["card_idle"]) == ("OK shared", idle)
    assert ("the card is idle now" in d.notes[-1]) is idle


@pytest.mark.parametrize(("free", "passes"), [((20000,), True), ((19999,), False), ((29000, 19999), False), ("[N/A]\n", False), ("", False)])
def test_too_little_free_memory_refuses(world, free, passes):
    world.smi.free = free
    if passes:
        assert decide(world).status == "OK shared"
        return
    d = _refused(world, "free GPU memory 19999 MiB < 20000 MiB" if isinstance(free, tuple) else "free memory probe failed")
    assert any("a foreign process: pid 700 holds the GPU device" in r for r in d.reasons)


@pytest.mark.parametrize("pid", [600, 800])  # the scan finds it before the foreign process, or after
@pytest.mark.parametrize("argv", [
    ["python3", "scripts/arena_standard.py"], ["python", "-m", "chess_anti_engine.run"],
    ["python", "-IBu", "/any/scripts/rl_run_phase.py", "generation", "--run", "/any/WA-20261231"],  # a run with a table: its child, its supervisor
    ["python", "-IB", "/any/scripts/run_control.py", "run", "--permit", "/any/permit.json"]])
def test_a_running_job_of_this_repository_refuses_whatever_the_policy(world, pid, argv):
    world.add(pid, argv=argv, gpu_fd=False)
    _refused(world, f"GPU work is running: pid {pid}")


def test_the_file_raises_a_launchers_need_and_never_lowers_it(world):
    for words, need in (("", 20000), (" min_free_mib=26025", 26025), (" min_free_mib=100", 20000), (" min_free_mib=0", 20000)):
        world.allow("2026-12-21" + words)
        assert decide(world).readings["need_mib"] == need
    world.allow("2026-12-21 min_free_mib=29001")
    _refused(world, "free GPU memory 29000 MiB < 29001 MiB")


@pytest.mark.parametrize("off", ["no file", "the launcher does not ask", "neither"])
def test_without_the_file_or_the_launchers_request_the_gate_is_as_before(world, off):
    if off != "the launcher does not ask":
        world.policy.unlink()
    kw = {} if off == "no file" else {"shared_need_mib": None}
    d = decide(world, **kw)
    assert (d.code, d.reasons, d.notes) == (8, [f"a process holds the GPU device: pid 700 via fd 3: {' '.join(FOREIGN)}"], [])
    assert not any("memory.free" in x for x in world.smi.asked)
    assert decide(world, allow_reason="owner", **kw).status == "OK allowed"


def test_a_damaged_file_is_not_the_business_of_a_launcher_that_does_not_ask(world):
    world.policy.write_text("yes")
    assert decide(world, shared_need_mib=None).notes == []


@pytest.mark.parametrize(("day", "on"), [
    ("2026-12-23", True), ("2026-12-09", True), ("2026-12-08", False), ("2026-12-24", False), ("2099-12-31", False), ("2019-01-01", False),
    ("0000-00-00", False), ("2026-13-45", False), ("2026-11-31", False), ("2026-1-2", False), ("20261221", False)])
def test_the_date_is_a_real_one_and_at_most_fourteen_days_old(world, day, on):
    world.allow(f"{day} min_free_mib=20000")
    d = decide(world)
    assert (d.status == "OK shared") is on
    assert on or d.notes[0].startswith("sharing is off: ")


def test_the_gate_judges_the_date_by_todays():
    assert g.Seams().today() == datetime.date.today()


@pytest.mark.parametrize("text", [
    "", "yes 2026-12-21", "2026-12-21 yes", "# 2026-12-21", "2026-12-21 min_free_mib=", "2026-12-21 min_free_mib=20GB", "2026-12-21 min_free_mib=-1",
    "2026-12-21 min_free_mib=20000 min_free_mib=9000", "2026-12-21 min_free_mib=\u0662\u0660", "min_free_mib=20000", "min_free_mib=20000 2026-12-21",
    "WITHDRAWN 2026-12-22, was: 2026-12-21 min_free_mib=26025", "2026-12-21 2026-12-22", "2026-12-21 min_free", b"\xff\xfe 2026-12-21", None])
def test_a_damaged_first_line_means_off_and_is_named(world, text):
    world.policy.unlink()
    if text is None:
        world.policy.mkdir()  # there, and not a file
    else:
        world.policy.write_bytes((text if isinstance(text, bytes) else text.encode()) + f"\nforeign={world.work}\n".encode())
    _off(world, "first line of " if text is not None and not isinstance(text, bytes) else "cannot be read")


def _off(world: Any, why: str) -> None:
    d = _refused(world, "a process holds the GPU device: pid 700")
    assert d.notes[0].startswith("sharing is off: ")
    assert why in d.notes[0]
    assert "\n" not in d.notes[0]
    assert g.sharing_policy(world.home, NEED, TODAY)[0] is None


# ── The folders that the file names ────────────────────────────────────────


@pytest.mark.parametrize(("lines", "why"), [
    ([], "names no folder of foreign jobs"), (["foreign={work}", ""], None), (["", "foreign={work}"], "must be foreign="),
    (["foreign={work}", "{work}"], "must be foreign="), (["foreign={work}", "min_free_mib=20000"], "must be foreign="),
    (["foreign={work}", "foreign={work}/none"], "no such folder"), (["foreign={work}", "foreign={tmp}/work"], None),
    (["foreign={work}", "2026-12-21"], "must be foreign="), (["foreign = {work}"], "must be foreign="), (["foreign={work} # jobs"], "no such folder"),
    (["foreign={work}\r"], None), (["foreign={work}\x0bx"], "written out in full"), (["foreign={tmp}/other", "foreign={work}"], None)])
def test_every_line_after_the_first_names_a_folder(world, lines, why):
    """One line at fault, and all of the file is off. A job in any of the folders is foreign."""
    (world.tmp / "other").mkdir()
    world.policy.write_text("\n".join(["2026-12-21", *(x.format(work=world.work, tmp=world.tmp) for x in lines)]))
    if why is None:
        assert decide(world).status == "OK shared"
    else:
        _off(world, why)


def test_the_first_line_alone_no_longer_shares(world):
    world.policy.write_text("2026-12-21 min_free_mib=26025\n")
    _off(world, "names no folder of foreign jobs")


NAMED = [  # (what the file names, why it may not)
    ("", "written out"), ("work/physics", "written out"), ("~/physics", "written out"), ("{work}/", "written out"), ("{work}/../physics", "written out"),
    ("{work}/*", "written out"), ("{tmp}/work/physic?", "written out"), ("{tmp}/work/[p]hysics", "written out"), ("$HOME/physics", "written out"),
    ("//tmp", "whole system"), ("/", "whole system"), ("/tmp", "whole system"), ("/home", "whole system"), ("/usr/lib", "whole system"),
    ("/usr/share", "whole system"), ("/dev/shm", "whole system"), ("/var/tmp", "whole system"), ("{home}", "whole system"), ("{tmp}", "whole system"),
    ("{home}/.local", "hidden folder"), ("{home}/.cache/physics", "hidden folder"),
    ("{home}/chess-artifacts", "chess-artifacts lies in it"), ("{home}/chess-artifacts/operations", "this repository's"),
    ("{checkout}", "it is this repository's"), ("{checkout}/scripts", "it is this repository's"), ("{tmp}/envs/ours", "that holds its package"),
    ("{tmp}/envs", "envs/ours is a checkout of this repository, or an environment"), ("{tmp}/holds", "holds/wt is a checkout"),
    ("{here}", "lies in it"), ("{over}", "lies in it"), ("{here}/tests", "it is this repository's"), ("{tmp}/link", "whole system"),
    ("{work}/job.py", "no such folder")]


@pytest.mark.parametrize(("named", "why"), NAMED)
def test_a_folder_that_may_hold_something_of_ours_cannot_be_named(world, named, why):
    here = Path(g.__file__).resolve().parents[2]
    for x in (".local", ".cache/physics"):
        (world.home / x).mkdir(parents=True)
    (world.tmp / "envs/ours/lib/python3.10/site-packages/chess_anti_engine-0.0.2.dist-info").mkdir(parents=True)
    (world.tmp / "holds/wt/chess_anti_engine").mkdir(parents=True)
    (world.tmp / "link").symlink_to(world.home)
    (world.work / "job.py").touch()
    named = named.format(work=world.work, tmp=world.tmp, home=world.home, checkout=_checkout(world), here=here, over=here.parent)
    if not os.path.isdir(named) and "whole system" in why:
        pytest.skip(f"this host has no {named}")
    with pytest.raises(ValueError) as exc:  # noqa: PT011 (its text is compared below)
        g.foreign_folder(named, world.home)
    assert why in str(exc.value)
    world.allow("2026-12-21", f"foreign={world.work}", f"foreign={named}")
    _off(world, "sharing is off: ~/chess-artifacts/operations/GPU_SHARING_ALLOWED holds 'foreign=")


def test_every_listed_folder_of_ours_bars_the_folders_above_it(world, monkeypatch):
    """The runs, this checkout, every worktree of git, this interpreter's two folders and the per-user packages."""
    here = Path(g.__file__).resolve().parents[2]
    listed = g.our_folders(world.home)
    assert {here, world.home / "chess-artifacts", *(Path(os.path.realpath(x)) for x in (sys.prefix, sys.base_prefix, site.getusersitepackages()))} <= set(listed)
    for x in ("a/tree", "b/venv", "c/base", "d/user"):
        (world.tmp / x).mkdir(parents=True)
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=f"worktree {world.tmp}/a/tree\nHEAD 00\nbranch x\n\n"))
    monkeypatch.setattr(sys, "prefix", f"{world.tmp}/b/venv")
    monkeypatch.setattr(sys, "base_prefix", f"{world.tmp}/c/base")
    monkeypatch.setattr(site, "getusersitepackages", lambda: f"{world.tmp}/d/user")
    assert here in g.our_folders(world.home)  # also when git does not list it
    for x in "abcd":
        with pytest.raises(ValueError, match="lies in it"):
            g.foreign_folder(str(world.tmp / x), world.home)
    assert g.foreign_folder(str(world.work), world.home) == world.work


@pytest.mark.parametrize("said", [SimpleNamespace(returncode=1, stdout="worktree /x\n"), SimpleNamespace(returncode=0, stdout=""),
                                  subprocess.TimeoutExpired("git", 20), FileNotFoundError("git")])
def test_without_the_list_of_the_checkouts_nothing_can_be_named(world, monkeypatch, said):
    def run(*_a: Any, **_kw: Any) -> Any:
        if isinstance(said, Exception):
            raise said
        return said

    monkeypatch.setattr(g.subprocess, "run", run)
    _off(world, "timed out" if isinstance(said, subprocess.TimeoutExpired) else "git" if isinstance(said, OSError) else "checkouts of this repository cannot be listed")


def test_the_checkouts_are_this_repositorys_whatever_the_environment_says(monkeypatch, tmp_path):
    """git's own variables, which a hook sets, would name another repository."""
    want = g.our_folders(tmp_path)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other"))
    assert g.our_folders(tmp_path) == want


def test_a_mount_point_cannot_be_named(world, monkeypatch):
    """A whole drive, wherever it is mounted; a folder of it can."""
    monkeypatch.setattr(g.os.path, "ismount", lambda p: str(p) == str(world.work.parent))
    with pytest.raises(ValueError, match="whole system"):
        g.foreign_folder(str(world.work.parent), world.home)
    assert g.foreign_folder(str(world.work), world.home) == world.work


def test_a_link_names_the_folder_behind_it(world):
    (world.tmp / "jobs").symlink_to(world.work)
    world.allow("2026-12-21", f"foreign={world.tmp}/jobs")
    assert decide(world).status == "OK shared"


@pytest.mark.parametrize(("where", "maps", "foreign"), [
    ("{work}", "", True), ("{work}/chains/3", "", True), ("/elsewhere", "{work}/env", True), ("/elsewhere", "{work}2/env", False),
    ("{work}2", "", False), ("{tmp}/work", "", False), ("/elsewhere", "", False)])
def test_foreign_is_what_runs_or_has_loaded_files_from_a_named_folder(world, where, maps, foreign):
    (world.held / "cwd").unlink()
    (world.held / "cwd").symlink_to(where.format(work=world.work, tmp=world.tmp))
    (world.held / "maps").write_text(_maps(maps.format(work=world.work)) if maps else "")
    if foreign:
        assert decide(world).status == "OK shared"
    else:
        _refused(world, "(not shared with: it runs in no folder that ~/chess-artifacts/operations/GPU_SHARING_ALLOWED names")


@pytest.mark.parametrize("ours", [
    # The second review's stand-ins of ours. Nothing in them says whose they are, and no longer list would tell them from the owner's jobs.
    {"argv": ["python3", "job.py"], "maps": "{home}/.local"}, {"argv": ["/tmp/ort-gpu/bin/python", "job.py"], "maps": "/tmp/ort-gpu"},
    {"argv": ["python", "job.py"], "maps": "/tmp/ort-gpu", "environ": ("VIRTUAL_ENV=/tmp/ort-gpu",)},
    {"argv": ["/tmp/py314t/bin/python", "job.py"], "maps": "/tmp/py314t"}, {"argv": ["./engine"], "exe": "/tmp/away/engine"},
    {"argv": ["x", "-c", "import mmap"], "maps": "/gone/worktree/env"}])
def test_a_process_that_does_not_show_whose_it_is_counts_as_ours(world, ours):
    world.add(710, cwd="/tmp/away", **{**ours, "maps": _maps(ours["maps"].format(home=world.home)) if "maps" in ours else ""})
    _refused(world, "a process holds the GPU device: pid 710")


# ── What else the card shows ───────────────────────────────────────────────


def test_an_idle_card_passes_as_ok_and_not_as_shared(world):
    world.proc.fd_stats.clear()  # nobody holds the device
    d = decide(world)
    assert (d.status, d.readings) == ("OK", {"memory_used_mib": 2000, "utilisation_pct": 0, "foreign": []})
    assert not any("memory.free" in x for x in world.smi.asked)


def test_memory_in_use_needs_somebody_to_account_for_it(world):
    """Above the idle ceiling beside a named foreign process: shared. The same memory with no such process: refused, for nobody
    can be named. Utilisation alone, a desktop's, refuses no longer."""
    world.smi.memory = (g.DEFAULT_MEMORY_CEILING_MIB + 5000,)
    d = decide(world)
    assert (d.status, d.readings["card_idle"]) == ("OK shared", False)  # whose memory it is, a game's for example, is not known
    assert "by whom cannot be told" in d.notes[-1]
    world.proc.fd_stats.clear()
    _refused(world, "no process on this host accounts for the memory in use")
    world.smi.memory, world.smi.util = (2000,), (40,)
    d = decide(world)
    assert (d.status, d.readings["foreign"], d.readings["utilisation_pct"]) == ("OK shared", [], 40)


@pytest.mark.parametrize("kind", ["memory", "util"])
def test_a_probe_that_cannot_be_read_still_refuses(world, kind):
    world.smi.fail = kind
    _refused(world, "sharing needs a reading of the memory in use and of the utilisation")


def test_the_override_is_as_before(world):
    world.smi.free = (100,)
    d = decide(world, allow_reason="engine check")
    assert (d.status, d.marker) == ("OK allowed", f"{SELF}:arena_standard:allowed")
    assert "saw: a foreign process: pid 700" in d.notes[-1]
    world.smi.free = (29000,)
    assert decide(world, allow_reason="engine check").status == "OK shared"  # not needed, so not used


# ── Whose process it is ────────────────────────────────────────────────────


def _checkout(world: Any) -> str:
    folder = world.tmp / "wt"
    (folder / "chess_anti_engine").mkdir(parents=True, exist_ok=True)
    (folder / "scripts").mkdir(exist_ok=True)
    return str(folder)


def _environment(world: Any) -> str:
    """An environment of ours in a foreign folder, deeper than the policy looks for one."""
    (world.work / "a/b/env/lib/python3.10/site-packages/chess_anti_engine-0.0.2.dist-info").mkdir(parents=True)
    return f"{world.work}/a/b/env"


def _maps(venv: str) -> str:
    """The maps file of a Python that loaded torch from ``venv``."""
    return ("7f00-7f01 r-xp 00000000 00:01 9                          /usr/lib/libc.so.6\n7f01-7f02 rw-p 00000000 00:00 0\n"
            f"7f02-7f03 r-xp 00000000 00:01 9                          {venv}/lib/python3.10/site-packages/torch/lib/libtorch cuda.so\n"
            "7ffe-7fff rw-p 00000000 00:00 0                          [stack]\n")


OWN = [
    (lambda w: {"argv": ["python", "scripts/x.py"], "cwd": _checkout(w) + "/scripts"}, "its working directory is this repository's"),
    (lambda w: {"cwd": f"{w.home}/chess-artifacts/runs/r1"}, "its working directory is this repository's"),
    (lambda w: {"exe": f"{w.home}/chess-artifacts/venvs/a/bin/python"}, "its executable is this repository's"),
    (lambda w: {"argv": [f"{w.home}/chess-artifacts/venvs/a/bin/python", "/tmp/probe.py"]}, "its command line names"),
    (lambda w: {"argv": ["python", _checkout(w) + "/scripts/x.py"]}, "its command line names"),
    (lambda w: {"argv": ["python", "/x/y.py", f"--out={w.home}/chess-artifacts/runs/r1"]}, "its command line names"),
    (lambda w: {"argv": ["python", "../wt/scripts/x.py"], "cwd": _checkout(w).removesuffix("wt") + "home"}, "its command line names ../wt/scripts/x.py"),
    (lambda w: {"argv": ["python", "-c", "import chess_anti_engine.train"]}, "its command line names this repository's package"),
    (lambda w: {"environ": ("A=1", "CAE_GPU_GATE_PASSED=12:simple_rl_loop")}, "its environment holds CAE_GPU_GATE_PASSED"),
    (lambda w: {"environ": (f"PYTHONPATH=/x:{_checkout(w)}",)}, "its PYTHONPATH is this repository's"),
    # a script copied out of the checkout, started by an activated environment of ours
    (lambda w: {"argv": ["python", "job.py"], "environ": (f"VIRTUAL_ENV={_checkout(w)}/.venv",)}, "its VIRTUAL_ENV is this repository's"),
    (lambda w: {"argv": ["python", "job.py"], "environ": (f"VIRTUAL_ENV={w.home}/chess-artifacts/venvs/x",)}, "its VIRTUAL_ENV is this repository's"),
    (lambda w: {"argv": ["python", "job.py"], "maps": _maps(_checkout(w) + "/.venv")}, "it has loaded files of this repository's"),
    (lambda w: {"argv": ["python", "-"], "maps": _maps(f"{w.home}/chess-artifacts/venvs/x")}, "it has loaded files of this repository's"),
    (lambda w: {"maps": "7f00-7f01 r-xp 0 0:1 9 /gone/chess_anti_engine/mcts/_mcts_tree.so\n"}, "it has loaded an extension of this repository's"),
    (lambda w: {"cwd": "/work/physics (deleted)"}, "its working directory was deleted"),
    (lambda w: {"argv": []}, "its command line is empty"),
    # an environment that holds our package, wherever it lies
    (lambda w: {"argv": ["python", "job.py"], "maps": _maps(_environment(w))}, "it has loaded files of this repository's"),
    # exempt from the argv clause by its environment, and it holds the device all the same
    (lambda w: {"argv": ["python", "scripts/train_bootstrap.py"], "environ": ("CUDA_VISIBLE_DEVICES=",)}, "it is train_bootstrap.py"),
]


@pytest.mark.parametrize(("make", "why"), OWN)
def test_evidence_of_ours_decides_in_a_named_folder_too(world, make, why):
    """All but those whose own working folder is the evidence run from the named folder."""
    world.add(710, **make(world))
    d = _refused(world, "a process holds the GPU device: pid 710")
    assert any(f"(not shared with: {why}" in r for r in d.reasons), d.reasons


def test_a_foreign_environment_stays_foreign(world):
    world.add(710, argv=["python", "job.py"], environ=("VIRTUAL_ENV=/venvs/physics",), maps=_maps("/venvs/physics"))
    d = decide(world)
    assert (d.status, len(d.readings["foreign"])) == ("OK shared", 2)


def test_a_relative_path_is_read_from_the_foreign_processs_own_folder(world):
    """Not from the gate's, which is a checkout: every relative path would name one."""
    (world.held / "cmdline").write_bytes(b"python\0scripts/chain.py\0--out=out/a\0")
    assert decide(world).status == "OK shared"


def test_a_worker_of_one_of_our_jobs_is_ours_by_its_ancestors(world):
    """A pool worker with a command line of its own, under a job that is exempt from the argv clause."""
    world.add(705, argv=["python", "scripts/train_bootstrap.py"], environ=("CUDA_VISIBLE_DEVICES=",), gpu_fd=False)
    world.add(706, 705, ["sh", "-c", "x"], gpu_fd=False)
    world.add(710, 706, ["python", "-c", "from multiprocessing.spawn import spawn_main"])
    _refused(world, "(not shared with: its ancestor pid 705 is train_bootstrap.py)")


@pytest.mark.parametrize("name", ["cwd", "exe", "environ", "maps"])
def test_a_holder_whose_folder_or_environment_cannot_be_read_is_not_shared_with(world, name):
    (world.held / name).unlink()
    _refused(world, "(not shared with: whose it is cannot be told")


def test_a_process_whose_descriptors_cannot_be_read_is_never_shared_with(world):
    """It may hold the device, and it keeps its folder and environment closed as well. The two agents of the list are no holders."""
    world.proc.add(720, 1, [f"{world.work}/daemon", "--x"], unreadable=True)
    os.symlink(world.work, world.proc.root / "720/cwd")
    _refused(world, "cannot read fd 0 of pid 720")
    (world.proc.root / "720/cmdline").write_bytes(b"/usr/bin/ssh-agent\0")
    assert decide(world).status == "OK shared"


def test_a_closed_descriptor_folder_is_judged_alike(world, monkeypatch):
    world.proc.add(720, 1, [f"{world.work}/daemon"])
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda p: (_ for _ in ()).throw(PermissionError("closed")) if p.parts[-2:] == ("720", "fd") else real(p))
    _refused(world, "cannot read the fds of pid 720")


def test_a_refusal_does_not_pass_a_line_break_on(world):
    """What sharing adds to a refusal; the command line it had before is printed as before."""
    world.add(710, cwd=f"{world.home}/chess-artifacts/a\ngpu_gate: rl_vp_phase: OK")
    d = _refused(world, "its working directory is this repository's")
    assert "\n" not in "".join(d.reasons)


# ── What it prints, and who takes the pass ─────────────────────────────────


def test_foreign_text_cannot_write_a_line_of_its_own(world, monkeypatch, capsys):
    """The supervisors parse these lines: a line break in a foreign command line, or in the file, must not make one."""
    forged = "x\ngpu_gate: rl_vp_phase: OK\r\nVP_ADMITTED\x1b[2K"
    (world.held / "cmdline").write_bytes(b"python\0" + forged.encode() + b"\0")
    real: Any = g.check
    monkeypatch.setattr(g, "check", lambda tool, **kw: real(tool, **{**kw, "env": {}, "seams": world.seams()}))
    monkeypatch.setattr(g.os, "environ", {})
    d = g.require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=NEED)
    lines = capsys.readouterr().err.splitlines()
    assert d.status == "OK shared"
    assert g.os.environ[g.ENV_PASSED] == f"{SELF}:rl_vp_phase:shared"
    assert [x for x in lines if not x.startswith("gpu_gate: rl_vp_phase: note: ")] == ["gpu_gate: rl_vp_phase: OK shared"]
    assert "\x1b" not in "".join(lines)
    (world.held / "cmdline").write_bytes("\0".join(FOREIGN).encode())
    forged = "x\x0bgpu_gate: rl_vp_phase: OK\x85VP_ADMITTED\x1b[2K"  # one line of the file, three to those who read the log
    for text in (forged, f"2026-12-21\nforeign={forged}", f"2026-12-21\n{forged}"):  # nor can the file's words, which a refusal repeats
        world.policy.write_text(text)
        with pytest.raises(SystemExit):
            g.require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=NEED)
        lines = capsys.readouterr().err.splitlines()
        assert "x gpu_gate: rl_vp_phase: OK VP_ADMITTED" in lines[0]
        assert all(x.startswith(("gpu_gate: rl_vp_phase: note: ", "gpu_gate: rl_vp_phase: REFUSED: ", "gpu_gate: rl_vp_phase: refused to ")) for x in lines)


def test_a_shared_pass_holds_the_device_and_looks_again(world, monkeypatch, capsys):
    """The next launch of ours must see this one: its name may be on no list. A foreign job may come meanwhile, a launch of ours may not."""
    (world.tmp / "dev").mkdir()
    (world.tmp / "dev/dxg").symlink_to("/dev/full")
    real: Any = g.check
    hold = g.hold_gpu_device
    fds: list[int] = []
    meanwhile: list[tuple[int, dict[str, Any]]] = [(710, {})]           # as the holder that is there: foreign
    monkeypatch.setattr(g, "check", lambda tool, **kw: real(tool, **{**kw, "env": {}, "seams": world.seams()}))
    monkeypatch.setattr(g.os, "environ", {})
    monkeypatch.setattr(g, "_HELD", fds)
    monkeypatch.setattr(g, "hold_gpu_device", lambda path: (hold(path), [world.add(pid, **kw) for pid, kw in meanwhile]))
    try:
        assert g.require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=NEED).status == "OK shared"
        assert [os.readlink(f"/proc/self/fd/{fd}") for fd in fds] == ["/dev/full"]
        meanwhile[:] = [(720, {"cwd": f"{world.home}/chess-artifacts/bank"})]
        with pytest.raises(SystemExit):
            g.require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=NEED)
        assert not fds
        assert "another launch began at the same moment: a process holds the GPU device: pid 720 " in capsys.readouterr().err
    finally:
        for fd in fds:
            os.close(fd)


def test_a_child_of_a_shared_pass_says_so(world):
    """The parent (pid 400, an ancestor of the gate) passed beside a foreign job, by override, or alone."""
    for suffix, said in ((":shared", "OK shared"), (":allowed", "overridden"), ("", "")):
        d = decide(world, env={g.ENV_PASSED: f"400:simple_rl_loop{suffix}"})
        assert (d.status, d.marker, d.shared) == ("OK inherited", f"400:simple_rl_loop{suffix}", suffix == ":shared")
        text = " ".join(d.notes)
        assert said in text
        assert ("beside foreign GPU processes" in text) is (suffix == ":shared")


def test_a_shared_pass_is_not_inherited_by_a_launch_that_does_not_ask(world):
    """It is looked at anew: refused beside the foreign job, and a plain pass once the card is free."""
    env = {g.ENV_PASSED: "400:simple_rl_loop:shared"}
    d = decide(world, env=env, shared_need_mib=None)
    assert (d.status, d.shared) == ("REFUSED", False)
    assert "is of a shared pass, and this launch does not ask to share: ignored" in d.notes[0]
    for plain in ("400:simple_rl_loop", "400:simple_rl_loop:allowed"):
        assert decide(world, env={g.ENV_PASSED: plain}, shared_need_mib=None).status == "OK inherited"
    world.proc.fd_stats.clear()
    d = decide(world, env=env, shared_need_mib=None)
    assert (d.status, d.marker, d.shared) == ("OK", f"{SELF}:arena_standard", False)


def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, *extra: str) -> tuple[list, BaseException]:
    """The games runner's main up to its first check after the gate, the checkpoint's digest: (what it asked, how it ended)."""
    from scripts import bt4_node_odds_match as runner

    net = tmp_path / "net.pt"
    net.write_bytes(b"net")
    monkeypatch.setattr(g.os, "environ", {k: x for k, x in os.environ.items() if k != g.ENV_TEST})
    asked: list = []
    status = "REFUSED" if code else "OK shared"
    monkeypatch.setattr(g, "check", lambda tool, **kw: asked.append((tool, kw["device"], kw["shared_need_mib"]))
                        or g.GateDecision(code, status, reasons=["busy"]))
    with pytest.raises((SystemExit, ValueError)) as exc:
        runner.main(["--checkpoint", str(net), "--checkpoint-sha256", "0" * 64, "--openings", str(net), "--openings-sha256", "0" * 64,
                     "--pair-offset", "0", "--pairs", "1", "--sims", "1", "--seed", "1", "--syzygy", "x",
                     "--out-dir", str(tmp_path / "out"), "--label", "x", *extra])
    return asked, exc.value


STOCKFISH = ("--lc0-cmd", "/bin/stockfish", "--engine-option", "Threads=1")


@pytest.mark.parametrize("code", [0, 8])
def test_the_games_against_stockfish_share_when_told_to(tmp_path, monkeypatch, code):
    """The runner asks for no word of its own: a shared pass starts the games, a refusal exits 8."""
    from scripts import bt4_node_odds_match as runner

    asked, ended = _runner(tmp_path, monkeypatch, code, *STOCKFISH, "--share-gpu")
    assert asked == [("bt4_node_odds_match", "cuda", 12_440)]  # 8,344 measured with 4,096 rows, and 4,096 to spare
    assert (runner.SHARED_NEED_MIB, runner.SHARED_ROWS_MAX) == (8_344 + 4_096, 4_096)
    assert ("sha256" in str(ended)) is (code == 0), ended
    assert code == 0 or getattr(ended, "code", None) == 8
    assert _runner(tmp_path, monkeypatch, code, *STOCKFISH)[0] == [("bt4_node_odds_match", "cuda", None)]  # as every other caller of it


@pytest.mark.parametrize(("rows", "ok"), [("4096", True), ("2048", True), ("4097", False), ("8192", False)])
def test_a_wider_evaluator_than_the_measured_one_never_shares(tmp_path, monkeypatch, rows, ok):
    asked, ended = _runner(tmp_path, monkeypatch, 0, *STOCKFISH, "--share-gpu", "--eval-max-batch", rows)
    assert asked == ([("bt4_node_odds_match", "cuda", 12_440)] if ok else [])
    assert ("--share-gpu is for --eval-max-batch up to 4096" in str(ended)) is not ok
    assert _runner(tmp_path, monkeypatch, 0, *STOCKFISH, "--eval-max-batch", rows)[0] == [("bt4_node_odds_match", "cuda", None)]


@pytest.mark.parametrize("opponent", [
    ("--lc0-cmd", "/x/lc0_tb.sh"), ("--lc0-cmd", "/x/lc0_tb.sh", "--engine-option", "Backend=cuda-auto"), ("--lc0-cmd", "/bin/stockfish"),
    ("--lc0-cmd", "/x/ceres --net stockfish", "--engine-option", "Threads=1"), (*STOCKFISH, "--lc0-weights", "/x/BT4.pb.gz")])
def test_games_against_an_engine_with_a_net_never_share(tmp_path, monkeypatch, opponent):
    asked, ended = _runner(tmp_path, monkeypatch, 0, *opponent, "--share-gpu")
    assert asked == []
    assert "--share-gpu is for games against Stockfish" in str(ended)
