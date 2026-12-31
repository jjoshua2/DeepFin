"""Review of the gate that looks first: main's gate against the new one on made-up machines whose processes come and go. argv: main's file, scratch folder.

A clock runs: a sleep and a question to the card take time, a process lives from one second to another, and the card is busy while a heavy one lives.
Held for every case: (1) without override and with a device, no question begins unless the look just before it found nobody who refuses;
(2) a pass comes only after a last look that found nobody and after answers that allow it; (3) a machine that does not change gets main's answer.
Every case in which the two answers differ is counted by its kind."""

from __future__ import annotations

import collections
import importlib.util
import random
import shutil
import sys
from pathlib import Path

from chess_anti_engine.utils import gpu_gate as new
from tests.test_gpu_gate import GPU_RDEV, SELF, UID, Proc

spec = importlib.util.spec_from_file_location("gate_of_main", sys.argv[1])
assert spec is not None and spec.loader is not None
old = importlib.util.module_from_spec(spec)
sys.modules["gate_of_main"] = old
spec.loader.exec_module(old)
assert Path(old.__file__).read_text() != Path(new.__file__).read_text()
for m in (old, new):
    m.our_folders = lambda home: [home / new.OWN_FOLDER]

KINDS = {"listed": dict(argv=["python3", "scripts/match_checkpoints.py"]), "holder": dict(argv=["python3", "own.py"], gpu_fd=True),
         "unreadable": dict(argv=["/usr/bin/other"], unreadable=True), "foreign": dict(argv=["/venvs/physics/bin/python", "chain.py"], gpu_fd=True),
         "harmless": dict(argv=["python3", "scripts/match_checkpoints.py"], environ=["CUDA_VISIBLE_DEVICES="])}


class World:
    def __init__(self, at: Path, jobs: list, ask_s: float, m) -> None:
        self.now, self.jobs, self.ask_s, self.m, self.at = 0.0, jobs, ask_s, m, at
        self.log: list[str] = []
        shutil.rmtree(at, ignore_errors=True)
        self.home, self.work = at / "home", at / "work/physics"
        policy = self.home / new.SHARING_FILE.removeprefix("~/")
        policy.parent.mkdir(parents=True)
        self.work.mkdir(parents=True)
        policy.write_text(f"{new.Seams().today()}\nforeign={self.work}\n")
        self.proc = Proc(at / "proc")
        self.there: set[int] = set()
        self.moves(0.0)

    def moves(self, seconds: float) -> None:
        self.now += seconds
        for i, (kind, begin, end, _) in enumerate(self.jobs):
            pid, lives = 900 + i, begin <= self.now < end
            d = self.proc.root / str(pid)
            if lives and pid not in self.there:
                how = dict(KINDS[kind])
                self.proc.add(pid, 1, how.pop("argv"), **how)
                (d / "cwd").symlink_to(self.work)
                (d / "exe").symlink_to("/usr/bin/python3.13")
                (d / "maps").write_text("")
                self.there.add(pid)
            elif not lives and pid in self.there:
                shutil.rmtree(d)
                self.there.discard(pid)

    def busy(self) -> bool:
        return any(heavy and begin <= self.now < end for _, begin, end, heavy in self.jobs)

    def asks(self, args) -> str:
        self.log.append("asks")
        self.moves(self.ask_s)
        if "memory.free" in args[0]:
            return "3000\n" if self.busy() else "29000\n"
        if "memory.used" in args[0]:
            return "30000\n" if self.busy() else "2000\n"
        return "97\n" if self.busy() else "0\n"

    def decide(self, need: int | None, allow: str | None):
        scan = self.m.probe_processes

        def looks(*a, **kw):
            got = scan(*a, **kw)
            self.log.append("refuses" if got[0] else "nobody")
            return got

        self.m.probe_processes = looks
        try:
            seams = self.m.Seams(proc_root=self.proc.root, dev_root=self.at / "dev", home=self.home, uid=UID, pid=SELF, nvidia_smi=self.asks, sleep=self.moves,
                                 gpu_rdevs=lambda: {GPU_RDEV}, fd_stat=self.proc.fd_stat)
            return self.m.check("tool", env={}, seams=seams, shared_need_mib=need, allow_reason=allow)
        finally:
            self.m.probe_processes = scan


rng, tally, root = random.Random(2258), collections.Counter(), Path(sys.argv[2])
asked_beside = collections.Counter()
examples: dict = {}
for n in range(int(sys.argv[3])):
    still = n % 3 == 0
    jobs = []
    for _ in range(rng.choice((0, 1, 1, 1, 2, 2, 3))):
        kind = rng.choice(sorted(KINDS))
        begin = 0.0 if still or rng.random() < 0.6 else rng.uniform(0, 12)
        jobs.append((kind, begin, 1e9 if still or rng.random() < 0.2 else begin + rng.uniform(0.1, 12), kind != "harmless" and rng.random() < 0.6))
    need, allow, ask_s = rng.choice((None, None, 20_000)), rng.choice((None, None, None, "a check")), rng.choice((0.03, 0.3, 1.0, 60.0))
    said = {}
    for name, m in (("old", old), ("new", new)):
        w = World(root / "w", jobs, ask_s, m)
        said[name] = (w.decide(need, allow), w.log)
    (a, log_a), (b, log_b) = said["old"], said["new"]
    case = (n, jobs, need, allow, ask_s, a, log_a, b, log_b)
    if allow is None:
        looks_and_asks = [x for i, x in enumerate(log_b) if x != "asks" or i == 0 or log_b[i - 1] != "asks"]
        for before, now in zip([None, *looks_and_asks], looks_and_asks, strict=False):
            assert now != "asks" or before == "nobody", case                                    # (1)
        assert not b.passed or ("asks" in log_b and [x for x in log_b if x != "asks"][-1] == "nobody"), case   # (2)
        asked_beside["old: asked, then refused by a process"] += log_a[-1] == "refuses" and "asks" in log_a
        asked_beside["new: asked, then refused by a process"] += log_b[-1] == "refuses" and "asks" in log_b
        asked_beside["new: refused by a process, not asked"] += "asks" not in log_b
    else:
        assert log_a == log_b, case
    if still:                                                                                   # (3)
        assert (a.code, a.status, a.marker, a.notes, a.readings, a.device) == (b.code, b.status, b.marker, b.notes, b.readings, b.device), case
        assert b.reasons == (a.reasons if "asks" in log_b else a.reasons[-1:]), case
        tally["does not change: equal"] += 1
    elif (a.status, a.marker) == (b.status, b.marker):
        tally["changes: the same status"] += 1
    else:
        kind = f"changes: {a.status} -> {b.status}, first look {log_b[0]}"
        if b.status == "REFUSED":   # by whom: one who was there from the start and needed longer to go, or one who came later
            i = next((int(r.split("pid ")[1].split()[0]) - 900 for r in b.reasons if "pid 9" in r), None)
            kind += ": by the card" if i is None else ": by one who was there at the first look" if jobs[i][1] <= 0 else ": by one who came later"
        tally[kind] += 1
        examples.setdefault(kind, (jobs, ask_s, need, log_a, log_b))
for k, v in sorted([*tally.items(), *asked_beside.items()]):
    print(f"{v:6d}  {k}")
for k, v in sorted(examples.items()):
    print(k, v)
