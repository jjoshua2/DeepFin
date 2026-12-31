"""The launch gate looks at the processes before it asks the card (chess_anti_engine/utils/gpu_gate.py).

Beside a card at work a query by nvidia-smi may be answered only after minutes, and the job there may wait behind it. So a launch that the
processes refuse must not ask. Every other answer stays what it was: the gate's test seam still asks first and looks last, and is the
measure here. Fake /proc, nvidia-smi and home, as in tests/test_gpu_gate.py; no process is started and no GPU is asked.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate as g
from tests.test_gpu_gate import GPU_RDEV, SELF, UID, FakeSmi, Proc

WAIT = 4.0  # as long as the five samples of the utilisation take
CARD = ["asks memory.used", *["asks utilization.gpu", "waits 1.0"] * 4, "asks utilization.gpu"]
BEFORE = {g.ENV_TEST: "1"}  # the order until 2026-12-30: the card, then the processes


class World:
    """A made-up machine with an idle card and nobody on it. ``did``: what the gate did, in order. ``then``: what happens when it does so for the first time."""

    def __init__(self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.proc, self.smi, self.home, self.work = Proc(tmp_path / "proc"), FakeSmi(), tmp_path / "home", tmp_path / "work/physics"
        self.did: list[str] = []
        self.then: dict[str, Callable[[], object]] = {}
        self.home.mkdir()
        self.work.mkdir(parents=True)
        scan = g.probe_processes

        def looks(*a: Any, **kw: Any) -> Any:
            self.does("looks")
            return scan(*a, **kw)

        monkeypatch.setattr(g, "probe_processes", looks)
        monkeypatch.setattr(g, "our_folders", lambda home: [home / g.OWN_FOLDER])  # else git lists every checkout, for each decision

    def does(self, what: str) -> None:
        self.did.append(what)
        self.then.pop(what, lambda: None)()

    def asks(self, args: Any) -> str:
        what = args[0].removeprefix("--query-gpu=")
        self.does(f"asks {what}")
        return "29000\n" if what == "memory.free" else self.smi(args)

    def seams(self, **kw: Any) -> g.Seams:
        base: dict[str, Any] = {"proc_root": self.proc.root, "dev_root": self.home / "dev", "home": self.home, "uid": UID, "pid": SELF, "nvidia_smi": self.asks,
                                "sleep": lambda s: self.does(f"waits {s}"), "gpu_rdevs": lambda: {GPU_RDEV}, "fd_stat": self.proc.fd_stat}
        return g.Seams(**{**base, **kw})

    def decide(self, env: dict[str, str] | None = None, *, seams: g.Seams | None = None, **kw: Any) -> g.GateDecision:
        self.did.clear()
        return g.check("arena_standard", env=env or {}, seams=seams or self.seams(), **kw)

    def add(self, who: str) -> None:
        """Process 900."""
        if who == "a listed job":
            self.proc.add(900, 1, ["python3", "scripts/match_checkpoints.py"])
        elif who == "a holder":
            self.proc.add(900, 1, ["python3", "own.py"], gpu_fd=True)
        elif who == "one that cannot be read":
            self.proc.add(900, 1, ["/usr/bin/other"], unreadable=True)
        elif who == "a foreign holder":
            d = self.proc.add(900, 1, ["/venvs/physics/bin/python", "chain.py"], gpu_fd=True)
            (d / "cwd").symlink_to(self.work)
            (d / "exe").symlink_to("/usr/bin/python3.13")
            (d / "maps").write_text("")
        else:
            assert who == "nobody"

    def goes(self) -> None:
        """Process 900 ends."""
        (self.proc.root / "900").rename(self.home / "gone")

    def shares(self) -> None:
        """The owner's leave to share the card with what runs in ``work``."""
        policy = self.home / g.SHARING_FILE.removeprefix("~/")
        policy.parent.mkdir(parents=True, exist_ok=True)
        policy.write_text(f"{g.Seams().today()}\nforeign={self.work}\n")


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


REFUSES = [
    ("a listed job", "GPU work is running: pid 900 (match_checkpoints.py): python3 scripts/match_checkpoints.py"),
    ("a holder", "a process holds the GPU device: pid 900 via fd 3: python3 own.py"),
    ("one that cannot be read", "cannot read fd 0 of pid 900 (/usr/bin/other): denied; its GPU use cannot be checked"),
]


@pytest.mark.parametrize(("who", "why"), REFUSES)
def test_a_launch_that_a_process_refuses_does_not_ask_the_card(world, who, why):
    world.proc.add(800, 1, ["python3", "scripts/match_checkpoints.py"], environ=["CUDA_VISIBLE_DEVICES="])  # refuses nobody, and is noted
    world.add(who)
    d = world.decide()
    assert not [x for x in world.did if x.startswith("asks")]
    assert [x for x in world.did if x in ("looks", f"waits {WAIT}")] == ["looks", f"waits {WAIT}", "looks"]
    assert (d.code, d.status, d.reasons, d.marker, d.readings) == (g.EXIT_REFUSED, "REFUSED", [why], None, {})
    assert [n.partition(" runs")[0] for n in d.notes] == ["pid 800 (match_checkpoints.py)"]
    before = world.decide(BEFORE)
    assert [x for x in world.did if x.startswith("asks")]  # until 2026-12-30: the card first
    assert (d.code, d.status, d.reasons, d.notes) == (before.code, before.status, before.reasons, before.notes)


def test_nor_does_one_that_may_share_when_a_job_of_ours_runs(world):
    """And it is told what is wrong with the owner's file, as before."""
    world.shares()
    world.add("a listed job")
    assert world.decide(shared_need_mib=20_000).status == "REFUSED"
    assert world.did == ["looks", f"waits {WAIT}", "looks"]
    (world.home / g.SHARING_FILE.removeprefix("~/")).write_text("yes")
    d = world.decide(shared_need_mib=20_000)
    assert (d.status, [n.partition(":")[0] for n in d.notes]) == ("REFUSED", ["sharing is off"])
    assert world.did == ["looks", f"waits {WAIT}", "looks"]


def test_a_free_card_is_asked_as_before_between_two_looks(world):
    d = world.decide()
    assert (d.status, d.marker) == ("OK", f"{SELF}:arena_standard")
    assert world.did == ["looks", *CARD, "looks"]


def test_a_foreign_job_that_may_be_shared_with_does_not_keep_the_card_from_being_asked(world):
    world.shares()
    world.add("a foreign holder")
    d = world.decide(shared_need_mib=20_000)
    assert (d.status, d.readings["foreign"]) == ("OK shared", ["pid 900 holds the GPU device via fd 3: /venvs/physics/bin/python chain.py"])
    assert world.did == ["looks", *CARD, "looks", "asks memory.free"]


@pytest.mark.parametrize(("who", "why"), REFUSES)
def test_a_process_that_comes_while_the_card_answers_still_refuses(world, who, why):
    """The answers take four seconds and more. A shell launcher has no other look after them."""
    world.then["asks utilization.gpu"] = lambda: world.add(who)
    d = world.decide()
    assert (d.status, d.reasons) == ("REFUSED", [why])
    assert world.did[:len(CARD) + 2] == ["looks", *CARD, "looks"]


@pytest.mark.parametrize(("who", "_why"), REFUSES)
def test_a_process_on_its_way_out_refuses_nobody_as_before(world, who, _why):
    """A query of somebody else's, or a player of the block before. The one look of the old order came after the samples, and it was gone by then."""
    world.add(who)
    world.then[f"waits {WAIT}"] = world.goes
    d = world.decide()
    assert (d.status, d.marker, d.notes) == ("OK", f"{SELF}:arena_standard", world.decide(BEFORE).notes)


def test_the_override_still_says_all_that_the_gate_saw(world):
    world.smi.memory, world.smi.util = (30_000,), (97,)
    world.add("a holder")
    for how in ({"allow_reason": "engine check"}, {"env": {g.ENV_ALLOW: "engine check"}}):
        d = world.decide(**how)
        assert world.did == ["asks memory.used", "asks utilization.gpu", "looks"]
        assert (d.status, d.marker, len(d.reasons)) == ("OK allowed", f"{SELF}:arena_standard:allowed", 3)
        for part in ("reason='engine check'", "GPU memory.used 30000 MiB", "GPU utilisation reached 97 %", REFUSES[1][1]):
            assert part in d.notes[-1]


def test_a_machine_whose_device_cannot_be_found_is_asked_as_before(world):
    """Nobody can hold what is not there, so no process speaks against the question; the refusal names both."""
    world.smi.memory = (30_000,)
    d = world.decide(seams=world.seams(gpu_rdevs=set))
    assert world.did[0] == "asks memory.used"
    assert [r.partition(" (")[0] for r in d.reasons] == [f"GPU memory.used 30000 MiB > ceiling {g.DEFAULT_MEMORY_CEILING_MIB} MiB", "cannot identify the GPU device"]


@pytest.mark.parametrize(("env", "device", "status"), [
    ({"CUDA_VISIBLE_DEVICES": ""}, None, "OK cpu-only"), ({}, "cpu", "OK cpu-only"), ({g.ENV_PASSED: "400:a_shell"}, "cuda", "OK inherited")])
def test_who_was_never_looked_at_is_not_looked_at_now(world, env, device, status):
    world.add("a holder")
    assert world.decide(env, device=device).status == status
    assert world.did == []


@pytest.mark.parametrize("who", ["nobody", *(x for x, _ in REFUSES), "a foreign holder"])
def test_every_answer_is_the_one_of_the_old_order(world, who):
    """Over every state of the card, with and without the leave to share and the override. Only a refusal by a process is shorter: it names the process alone."""
    world.add(who)
    world.shares()
    for memory, util, fail, need, allow in itertools.product((2_000, 30_000), (0, 97), (None, "memory", "util"), (None, 20_000, 40_000), (None, "engine check")):
        world.smi.memory, world.smi.util, world.smi.fail = (memory,), (util,), fail
        new, asked = world.decide(shared_need_mib=need, allow_reason=allow), [x for x in world.did if x.startswith("asks")]
        old = world.decide(BEFORE, shared_need_mib=need, allow_reason=allow)
        case = (memory, util, fail, need, allow, old.reasons)
        assert (new.code, new.status, new.marker, new.readings, new.device) == (old.code, old.status, old.marker, old.readings, old.device), case
        assert new.notes == old.notes, case
        if asked:
            assert new.reasons == old.reasons, case
            assert asked == [x for x in world.did if x.startswith("asks")], case
        else:
            assert (new.status, new.reasons) == ("REFUSED", old.reasons[-1:]), case
        refused_by_a_process = who not in ("nobody", "a foreign holder") or (who == "a foreign holder" and need is None)
        assert bool(asked) is not (refused_by_a_process and allow is None), case


def test_the_words_of_a_refusal_are_those_that_the_supervisors_read(world, monkeypatch, capsys):
    """One line with the reason and one that says what to do, exit 8, and the device is not touched."""
    world.add("a holder")
    real: Any = g.check
    monkeypatch.setattr(g, "check", lambda tool, **kw: real(tool, **kw, env={}, seams=world.seams()))
    monkeypatch.setattr(g.os, "environ", {k: v for k, v in os.environ.items() if not k.startswith("CAE_")})
    monkeypatch.setattr(g, "hold_gpu_device", lambda path: pytest.fail(f"it held {path}"))
    with pytest.raises(SystemExit) as stop:
        g.require_gpu_idle("rl_run_block", device="cuda")
    assert stop.value.code == g.EXIT_REFUSED
    said = capsys.readouterr().err.splitlines()
    assert said[0] == f"gpu_gate: rl_run_block: REFUSED: {REFUSES[1][1]}"
    assert said[1].startswith("gpu_gate: rl_run_block: refused to start GPU work beside a running GPU job.")
    assert len(said) == 2


def test_the_look_between_two_generations_is_the_one_it_was(world):
    """``still_alone``: the memory first, when it may ask, then the processes, once. It waits for nobody but the memory."""
    assert g.still_alone(world.seams()) == (None, 2_000)
    assert world.did == ["asks memory.used", "looks"]
    world.add("a holder")
    for asks, did in ((True, ["asks memory.used", "looks"]), (False, ["looks"])):
        world.did.clear()
        assert g.still_alone(world.seams(), asks=asks) == (REFUSES[1][1], 2_000 if asks else None)
        assert world.did == did


def test_the_wait_is_as_long_as_the_samples_take(world):
    """The number above, from the gate's own samples."""
    world.decide()
    assert sum(float(x.removeprefix("waits ")) for x in world.did if x.startswith("waits")) == WAIT
