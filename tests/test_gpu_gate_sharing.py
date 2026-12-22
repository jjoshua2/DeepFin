"""The launch gate's sharing policy (chess_anti_engine/utils/gpu_gate.py): off without its file or for a launcher that does not ask,
and else a pass only beside processes that are not this repository's, with the memory the launch needs. Fake /proc,
nvidia-smi and home, as in tests/test_gpu_gate.py; no process is started and no GPU is asked."""

from __future__ import annotations

import datetime
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate as g
from tests import test_gpu_gate as base_tests
from tests.test_gpu_gate import SELF, FakeSmi, Proc

FOREIGN = ["/venvs/physics/bin/python", "-u", "/work/physics/chain.py"]
FILE = "2026-12-21\n"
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
    """An idle card, one foreign process that holds the device (pid 700), and the policy file."""
    proc, smi, home = Proc(tmp_path / "proc"), Smi(), tmp_path / "home"
    policy = home / g.SHARING_FILE.removeprefix("~/")
    policy.parent.mkdir(parents=True)
    policy.write_text(FILE)

    def add(pid: int, ppid: int = 1, argv: list[str] | None = None, *, cwd: str = "/work/physics", exe: str = "/usr/bin/python3.13",
            maps: str = "", **kw: Any) -> Path:
        d = proc.add(pid, ppid, FOREIGN if argv is None else argv, **{"gpu_fd": True, **kw})
        os.symlink(cwd, d / "cwd")
        os.symlink(exe, d / "exe")
        (d / "maps").write_text(maps)
        return d

    def seams(**kw: Any) -> g.Seams:
        base: dict[str, Any] = {"proc_root": proc.root, "home": home, "uid": 4242, "pid": SELF, "nvidia_smi": smi, "sleep": lambda s: None,
                                "gpu_rdevs": lambda: {0xBEEF}, "fd_stat": proc.fd_stat, "today": lambda: TODAY}
        return g.Seams(**{**base, **kw})

    w = SimpleNamespace(proc=proc, home=home, smi=smi, seams=seams, policy=policy, add=add, tmp=tmp_path)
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
@pytest.mark.parametrize("argv", [["python3", "scripts/arena_standard.py"], ["python", "-m", "chess_anti_engine.run"]])
def test_a_running_job_of_this_repository_refuses_whatever_the_policy(world, pid, argv):
    world.add(pid, argv=argv, gpu_fd=False)
    _refused(world, f"GPU work is running: pid {pid}")


def test_the_file_raises_a_launchers_need_and_never_lowers_it(world):
    for words, need in (("", 20000), (" min_free_mib=26025", 26025), (" min_free_mib=100", 20000), (" min_free_mib=0", 20000)):
        world.policy.write_text("2026-12-21" + words)
        assert decide(world).readings["need_mib"] == need
    world.policy.write_text("2026-12-21 min_free_mib=29001")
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
    world.policy.write_text(f"{day} min_free_mib=20000\n")
    d = decide(world)
    assert (d.status == "OK shared") is on
    assert on or d.notes[0].startswith("sharing is off: ")


def test_the_gate_judges_the_date_by_todays():
    assert g.Seams().today() == datetime.date.today()


@pytest.mark.parametrize("text", [
    "", "yes 2026-12-21", "2026-12-21 yes", "# 2026-12-21", "2026-12-21 min_free_mib=", "2026-12-21 min_free_mib=20GB", "2026-12-21 min_free_mib=-1",
    "2026-12-21 min_free_mib=20000 min_free_mib=9000", "2026-12-21 min_free_mib=\u0662\u0660", "min_free_mib=20000", "min_free_mib=20000 2026-12-21",
    "WITHDRAWN 2026-12-22, was: 2026-12-21 min_free_mib=26025", "2026-12-21 2026-12-22", "2026-12-21 min_free", b"\xff\xfe 2026-12-21", None])
def test_a_damaged_file_means_off_and_is_named(world, text):
    world.policy.unlink()
    if text is None:
        world.policy.mkdir()  # there, and not a file
    else:
        world.policy.write_bytes(text if isinstance(text, bytes) else text.encode())
    d = _refused(world, "a process holds the GPU device: pid 700")
    assert d.notes[0].startswith("sharing is off: ~/chess-artifacts/operations/GPU_SHARING_ALLOWED")
    assert g.sharing_policy(world.home, NEED, TODAY)[0] is None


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
    # exempt from the argv clause by its environment, and it holds the device all the same
    (lambda w: {"argv": ["python", "scripts/train_bootstrap.py"], "environ": ("CUDA_VISIBLE_DEVICES=",)}, "it is train_bootstrap.py"),
]


@pytest.mark.parametrize(("make", "why"), OWN)
def test_a_holder_that_may_be_this_repositorys_is_not_shared_with(world, make, why):
    world.add(710, **make(world))
    d = _refused(world, "a process holds the GPU device: pid 710")
    assert any(f"(not shared with: {why}" in r for r in d.reasons), d.reasons


def test_a_foreign_environment_stays_foreign(world):
    world.add(710, argv=["python", "job.py"], environ=("VIRTUAL_ENV=/venvs/physics",), maps=_maps("/venvs/physics"))
    d = decide(world)
    assert (d.status, len(d.readings["foreign"])) == ("OK shared", 2)


def test_a_relative_path_is_read_from_the_foreign_processs_own_folder(world):
    """Not from the gate's, which is a checkout: every relative path would name one."""
    (world.held / "cmdline").write_bytes(b"python\0jobs/chain.py\0--out=out/a\0")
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


def test_a_process_whose_descriptors_cannot_be_read_is_told_by_its_command_line(world):
    """Its folder and environment are closed as well. A foreign command line is named; ours, or an empty one, refuses."""
    for pid, argv, ok in ((720, ["/opt/thing/daemon", "--x"], True), (721, ["python", _checkout(world) + "/scripts/x.py"], False),
                          (721, [], False)):
        world.proc.add(pid, 1, argv, unreadable=True)
        d = decide(world)
        if ok:
            assert d.status == "OK shared"
            assert "pid 720 cannot be checked for its GPU use: /opt/thing/daemon --x" in d.readings["foreign"]
        else:
            assert d.status == "REFUSED"
            assert "its GPU use cannot be checked (not shared with: its command line" in d.reasons[-1]


def test_a_closed_descriptor_folder_is_judged_alike(world, monkeypatch):
    world.proc.add(720, 1, ["/opt/thing/daemon"])
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda p: (_ for _ in ()).throw(PermissionError("closed")) if p.parts[-2:] == ("720", "fd") else real(p))
    assert "pid 720 cannot be checked for its GPU use: /opt/thing/daemon" in decide(world).readings["foreign"]
    (world.proc.root / "720/cmdline").write_bytes(b"python\0-m\0scripts.chess_anti_engine_probe\0")
    assert decide(world).status == "REFUSED"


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
    world.policy.write_text(forged)  # nor can the file's own words, which a refusal repeats
    with pytest.raises(SystemExit):
        g.require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=NEED)
    lines = capsys.readouterr().err.splitlines()
    assert "it holds 'x gpu_gate: rl_vp_phase: OK" in lines[0]
    assert all(x.startswith(("gpu_gate: rl_vp_phase: note: ", "gpu_gate: rl_vp_phase: REFUSED: ", "gpu_gate: rl_vp_phase: refused to ")) for x in lines)


def test_a_child_of_a_shared_pass_says_so(world):
    """The parent (pid 400, an ancestor of the gate) passed beside a foreign job, by override, or alone."""
    for suffix, said in ((":shared", "OK shared"), (":allowed", "overridden"), ("", "")):
        d = decide(world, env={g.ENV_PASSED: f"400:simple_rl_loop{suffix}"})
        assert (d.status, d.marker) == ("OK inherited", f"400:simple_rl_loop{suffix}")
        text = " ".join(d.notes)
        assert said in text
        assert ("beside foreign GPU processes" in text) is (suffix == ":shared")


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
    assert asked == [("bt4_node_odds_match", "cuda", runner.SHARED_NEED_MIB)]
    assert ("sha256" in str(ended)) is (code == 0), ended
    assert code == 0 or getattr(ended, "code", None) == 8
    assert _runner(tmp_path, monkeypatch, code, *STOCKFISH)[0] == [("bt4_node_odds_match", "cuda", None)]  # as every other caller of it


@pytest.mark.parametrize("opponent", [
    ("--lc0-cmd", "/x/lc0_tb.sh"), ("--lc0-cmd", "/x/lc0_tb.sh", "--engine-option", "Backend=cuda-auto"), ("--lc0-cmd", "/bin/stockfish"),
    ("--lc0-cmd", "/x/ceres --net stockfish", "--engine-option", "Threads=1"), (*STOCKFISH, "--lc0-weights", "/x/BT4.pb.gz")])
def test_games_against_an_engine_with_a_net_never_share(tmp_path, monkeypatch, opponent):
    asked, ended = _runner(tmp_path, monkeypatch, 0, *opponent, "--share-gpu")
    assert asked == []
    assert "--share-gpu is for games against Stockfish" in str(ended)
