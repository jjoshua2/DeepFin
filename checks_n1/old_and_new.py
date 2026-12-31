"""The gate of main against the gate of this change, on one made-up machine after another. argv: main's file, a folder for scratch files.
Every answer must be equal, field by field; a refusal by a process may name the process alone, and then the card was not asked."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

from chess_anti_engine.utils import gpu_gate as new
from tests.test_gpu_gate import GPU_RDEV, SELF, UID, FakeSmi, Proc

spec = importlib.util.spec_from_file_location("gate_of_main", sys.argv[1])
assert spec is not None and spec.loader is not None
old = importlib.util.module_from_spec(spec)
sys.modules["gate_of_main"] = old
spec.loader.exec_module(old)
assert Path(old.__file__).read_text() != Path(new.__file__).read_text()
for m in (old, new):
    m.our_folders = lambda home: [home / new.OWN_FOLDER]

PEOPLE = {
    "nobody": None, "listed": dict(argv=["python3", "scripts/match_checkpoints.py"]), "holder": dict(argv=["python3", "own.py"], gpu_fd=True),
    "unreadable": dict(argv=["/usr/bin/other"], unreadable=True), "agent": dict(argv=["/usr/bin/ssh-agent"], unreadable=True),
    "hidden from the card": dict(argv=["python3", "scripts/match_checkpoints.py"], environ=["CUDA_VISIBLE_DEVICES="]),
    "query": dict(argv=["nvidia-smi", "--query-gpu=memory.used"], gpu_fd=True), "foreign": dict(argv=["/venvs/physics/bin/python", "chain.py"], gpu_fd=True),
    "another user": dict(argv=["python3", "-m", "chess_anti_engine.run"], uid=7, gpu_fd=True)}
ENVS = [{}, {new.ENV_ALLOW: "engine check"}, {new.ENV_PASSED: "400:a_shell"}, {new.ENV_PASSED: "400:a_shell:shared"}, {new.ENV_PASSED: "1:forged"}, {"CUDA_VISIBLE_DEVICES": ""}]
n = not_asked = 0
root = Path(sys.argv[2])
for i, (who, how) in enumerate(PEOPLE.items()):
    at = root / f"m{i}"
    home, work = at / "home", at / "work/physics"
    policy = home / new.SHARING_FILE.removeprefix("~/")
    policy.parent.mkdir(parents=True)
    work.mkdir(parents=True)
    policy.write_text(f"{new.Seams().today()}\nforeign={work}\n")
    proc = Proc(at / "proc")
    if how is not None:
        d = proc.add(900, 1, how.pop("argv"), **how)
        (d / "cwd").symlink_to(work)
        (d / "exe").symlink_to("/usr/bin/python3.13")
        (d / "maps").write_text("")
    for memory, util, fail, env, need, device, rdevs in itertools.product((2_000, 30_000), (0, 97), (None, "memory", "util", "all"), ENVS, (None, 20_000, 40_000),
                                                                         (None, "cpu", "cuda"), ({GPU_RDEV}, set())):
        got = []
        for m in (old, new):
            smi = FakeSmi(memory=(memory,), util=(util,), fail=fail)
            asked: list[str] = []

            def asks(args, smi=smi, asked=asked):
                asked.append(args[0])
                return "29000\n" if "memory.free" in args[0] else smi(args)

            seams = m.Seams(proc_root=proc.root, dev_root=at / "dev", home=home, uid=UID, pid=SELF, nvidia_smi=asks, sleep=lambda _: None,
                            gpu_rdevs=lambda rdevs=rdevs: rdevs, fd_stat=proc.fd_stat)
            x = m.check("tool", env=env, seams=seams, shared_need_mib=need, device=device)
            got.append(((x.code, x.status, x.marker, x.readings, x.device, x.notes, x.shared), x.reasons, asked))
        (a, why_a, asked_a), (b, why_b, asked_b) = got
        case = (who, memory, util, fail, env, need, device, rdevs, got)
        assert a == b, case
        if asked_b or not asked_a:
            assert (why_a, asked_a) == (why_b, asked_b), case
        else:
            assert b[1] == "REFUSED" and why_b == why_a[-1:] and "pid 900" in why_b[0] and rdevs and new.ENV_ALLOW not in env, case
            not_asked += 1
        assert not (b[1] == "REFUSED" and "pid 900" in why_b[-1] and asked_b), case
        n += 1
print(f"{n} cases equal; in {not_asked} of them, all refusals by a process, the card was asked before and is not asked now")
