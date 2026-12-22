"""One-shot CPU coordinator and deterministic VTP recount. No resume after a partial."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.child_group import child_running, stop_child_group
from scripts import tied_matches, tied_phase_checks, tied_prepare
from scripts.tied_prepare import check, read, regular, sha, write

ROOT = Path(__file__).resolve().parents[1]
END = 1797476400  # Wednesday 22:00 EST
NS = 10**9
LINES = ("M", "T")
CONTROL = ROOT / "scripts/tied_control.py"
ROSTER = {"run", "bank", "revision", "native", "gpu_python", "prior", "audit_sha256"}


def horizon(remaining_ns: int) -> int:
    check(remaining_ns >= 23400 * NS, "less than 6.5 hours")
    return 12 if remaining_ns >= 27000 * NS else 8


def next_line(n: int, spans: dict) -> str | None:
    m, t = spans["M"], spans["T"]
    if len(m) == n:
        return "T" if sum(t) < sum(m) and len(t) < 5 * n // 4 else None
    return "M" if len(t) == 5 * n // 4 or sum(m) <= sum(t) else "T"


def select(n: int, spans: dict, gates: list[float]) -> dict:
    target = sum(spans["M"])
    t = spans["T"]
    check(
        len(spans["M"]) == n and len(gates) == len(t) > 0 and not next_line(n, spans),
        "incomplete lines",
    )
    k = min(range(1, len(t) + 1), key=lambda i: abs(sum(t[:i]) - target))
    spent = sum(t[:k])
    reasons = []
    if sum(t) < target or k < 4 or k < len(t) - 1 or abs(spent - target) * 20 > target:
        reasons.append("time")
    if any(abs(g) < 1e-4 or not math.isfinite(g) for g in gates[k - 4 : k]):
        reasons.append("gate")
    return {
        "N": n,
        "K": k,
        "actual_t": len(t),
        "target_ns": target,
        "k_ns": spent,
        "state": "UNREAD" if reasons else "READ",
        "reasons": reasons,
    }


def safety(results: list[dict]) -> float:
    n = sum(row["played_out"] for row in results)
    w = sum(row["wrong"] for row in results)
    check(0 <= w <= n and n > 0, "invalid played-out counts")
    z = 1.96
    p = w / n
    lower = (
        p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    ) / (1 + z * z / n)
    check(lower <= 0.025, "false resignation stop")
    return lower


def digest(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def native_inventory(root: Path) -> dict[str, str]:
    """Verify both interpreter builds, including the one not loadable by this process."""
    from chess_anti_engine.ext_build_record import check_record, record_path
    from scripts.check_c_extensions_fresh import EXTENSION_SPECS, build_flag_problem

    expected = {
        root / (spec.module.replace(".", "/") + f".cpython-{abi}-x86_64-linux-gnu.so"): spec
        for spec in EXTENSION_SPECS for abi in ("310", "313")
    }
    check(len(expected) == 12 and set((root / "chess_anti_engine").rglob("*.so")) == set(expected),
          "native module roster")
    inventory = {}
    for binary, spec in expected.items():
        record = record_path(binary)
        digest = sha(binary)
        info = read(record)
        check(info["module"] == spec.module and info["artifact_sha256"] == digest
              and not build_flag_problem(info["build_env"])
              and check_record(binary, root=root, inputs=spec.dependencies).verdict == "ok", "native build")
        inventory[str(binary.relative_to(root))] = digest
        inventory[str(record.relative_to(root))] = sha(record)
    return inventory


def source(a: dict) -> None:
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=ROOT, text=True, timeout=30
        ).strip()

    check(
        not any(
            k in os.environ
            for k in (
                "GIT_DIR",
                "GIT_WORK_TREE",
                "GIT_INDEX_FILE",
                "CAE_GPU_GATE_PASSED",
                "CAE_GPU_GATE_TEST",
                "CAE_ALLOW_BUSY_GPU",
                "CUDA_VISIBLE_DEVICES",
            )
        ),
        "unsafe environment",
    )
    check(
        git("rev-parse", "--show-toplevel") == str(ROOT)
        and re.fullmatch("[a-f0-9]{40}", a["revision"]) is not None
        and git("rev-parse", "HEAD") == a["revision"]
        and not git("status", "--porcelain", "-uall"),
        "source pin",
    )
    check(sys.implementation.cache_tag == "cpython-313", "CPU interpreter")
    check(native_inventory(ROOT) == a["native"], "native modules")
    check(
        Path(a["gpu_python"]).is_absolute() and os.access(a["gpu_python"], os.X_OK),
        "producer interpreter",
    )


def authorization(permit: Path, pin: str) -> dict:
    check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
    a = read(permit)
    check(set(a) == ROSTER, "permit fields")
    source(a)
    bank, run = Path(a["bank"]), Path(a["run"])
    check(
        bank.resolve(strict=True) == bank
        and run.parent.resolve(strict=True) == run.parent
        and not run.is_relative_to(bank)
        and not run.is_relative_to(ROOT)
        and run.name == "VTP-20261216",
        "private run path",
    )
    # The coordinator attests prior chain exit and actual product status. Bind those independent records.
    check(set(a["prior"]) == {"VHD1", "VCP", "width"}, "missing handoff")
    for name, item in a["prior"].items():
        states = ("verified",) if name == "VHD1" else ("verified", "ineligible")
        check(
            item["state"] in states and sha(Path(item["file"])) == item["sha256"],
            "prior evidence",
        )
    audit = bank / "analysis_vhd_verdict_20261216"
    check(sha(audit / "SHA256SUMS") == a["audit_sha256"], "VHD audit identity")
    rows = (audit / "SHA256SUMS").read_text().splitlines()
    for name in ("Result.json", "Inputs.json"):
        check(
            [r.split() for r in rows if r.split()[-1] == name]
            == [[sha(audit / name), name]],
            "VHD audit sum",
        )
    key = "run_VHDnext/rule.json"
    check(read(audit / "Inputs.json")[key] == sha(bank / key), "VHD decision changed")
    result = read(audit / "Result.json")
    d = read(bank / "run_VHDnext/rule.json")
    check(
        result["mode"] == "vhd"
        and result["status"] == "VERIFIED"
        and result["decision"]["main_line_next"] == d["main_line_next"]
        and d["arms"]["T"]["word"] in ("HELPS", "HARM", "NOT RESOLVED"),
        "require conclusive audit of a readable VHD panel",
    )
    rungs = read(bank / "run_VHDnext/rungs.json")
    check(
        sha(bank / "run_VHDnext/rungs.json") == d["evidence"]["rungs.json"],
        "VHD pilot seal",
    )
    c = read(
        bank
        / d["next_run"]
        / "loop"
        / f"gen_{d['next_generation']:04d}/collect/manifest.json"
    )
    opening = c["inputs"]["train_openings"]
    return dict(
        **a,
        permit=str(permit),
        pin=pin,
        base=d["next_generation"],
        source=d["next_run"],
        lr=d["lr"],
        mult=d["next_mult"],
        deadline=END,
        stop_all=str(bank / "STOP_ALL"),
        pause=str(bank / d["next_run"] / "loop/PAUSE"),
        train_jsonl=opening["path"],
        train_sha256=opening["sha256"],
        syzygy=c["config"]["settings"]["syzygy"],
        rungs={s: rungs[s]["rung"] for s in ("100", "256")},
    )


def start(a: dict, pid: int, wall: int, mono: int) -> dict:
    return dict(**a, pid=pid, wall=wall, mono=mono, N=horizon(END * NS - wall))


def boundary(si: dict, wall: int, mono: int, reserve: int = 0) -> None:
    elapsed = mono - si["mono"]
    check(
        elapsed >= 0 and abs(wall - si["wall"] - elapsed) <= 3 * NS,
        "discontinuous clock",
    )
    check(max(si["wall"] + elapsed, wall) + reserve * NS < END * NS, "deadline")


_interruptions: list[int] = []


def interrupted(signum: int, _frame: object) -> None:
    # Let the child monitor reach its own finally block even if interrupted
    # between creating the process group and receiving its process handle.
    _interruptions.append(signum)


def ready(si: dict, reserve: int = 0) -> None:
    check(not _interruptions, "supervisor interrupted")
    boundary(si, time.time_ns(), time.monotonic_ns(), reserve)
    run = Path(si["run"])
    loops = [Path(si["pause"]).parent, *(run / arm / "loop" for arm in LINES)]
    check(
        not any(
            os.path.lexists(p)
            for p in (
                Path(si["stop_all"]),
                run / "STOP",
                *(folder / name for folder in loops for name in ("STOP", "PAUSE")),
            )
        ),
        "stop marker",
    )
    check(shutil.disk_usage(run).free > (12 if reserve else 10) * 2**30, "disk floor")
    if reserve:
        mem = next(
            x
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        )
        check(int(mem.split()[1]) >= 20 * 2**20, "memory floor")


def require_parent(run: Path, line: str, generation: int) -> None:
    si = read(run / "start.json")
    parent = os.getppid()
    check(si["pid"] == parent > 1 and run == Path(si["run"]), "wrong supervisor")
    args = (
        Path(f"/proc/{parent}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    )
    check(
        args[1:]
        == ["-IB", str(CONTROL), "run", "--permit", si["permit"], "--sha256", si["pin"]]
        and sha(Path(si["permit"])) == si["pin"],
        "unapproved supervisor",
    )
    request = read(run / "active.json")
    check(
        request["argv"] == sys.orig_argv
        and request["label"] == f"{line}{generation}"
        and request["start"] == sha(run / "start.json")
        and request["prepared"] == sha(run / "prepared.json")
        and not os.path.lexists(run / "end.json"),
        "not active phase",
    )
    ready(si)


def admission(log: str, phase: bool, code: int, tool: str = "rl_tied_phase", tag: str = "VTP",
              passes: tuple[str, ...] = ("OK",)) -> None:
    """``passes``: the gate's words the job may have started on (a shared card only for a run that says so).
    ``tool`` and ``tag`` name a generation child's gate and markers; matches always use bt4_node_odds_match."""
    tool = tool if phase else "bt4_node_odds_match"
    prefix = f"gpu_gate: {tool}: "
    lines = log.splitlines()
    status = [
        r[len(prefix) :]
        for r in lines
        if r.startswith(prefix) and not r.startswith(prefix + "note:")
    ]
    check("BUSY-GPU OVERRIDE" not in log, "override")
    if code == 8:
        check(
            len(status) >= 2
            and all(s.startswith("REFUSED: ") for s in status[:-1])
            and status[-1].startswith("refused to start GPU work")
            and (not phase or f"{tag}_GATE_REFUSED" in lines)
            and f"{tag}_ADMITTED" not in lines,
            "not a clean gate refusal",
        )
    else:
        check(
            code == 0
            and status in [[x] for x in passes]
            and (not phase or lines.count(f"{tag}_ADMITTED") == 1),
            "failed child or no fresh admission",
        )


def verify_actor(dest: Path, generation: int, gate: float | None, base: Path) -> None:
    import torch

    from scripts.tied_phase_checks import _weights

    check(
        torch.version.cuda is None and torch.version.hip is None,
        "recount requires CPU build",
    )
    m = read(dest / "train/manifest.json")
    check(
        _weights(dest / "train", m["config"]["arch"], generation, m["summary"], base) == gate,
        "gate changed",
    )


class Schedule:
    """Record and replay the same finite schedule. Only live mode starts children."""

    def __init__(self, si: dict, live: bool) -> None:
        self.si = si
        self.run, self.bank = Path(si["run"]), Path(si["bank"])
        self.live = live
        self.start_hash = sha(self.run / "start.json")
        self.forks = sha(self.run / "prepared.json")
        self.jobs = self.run / "jobs"
        self.clock = si["mono"]
        self.trace: list[dict] = []

    def launch(self, request: dict, log: Path, phase: bool, reserve: int) -> dict:
        active = self.run / "active.json"
        write(active, request)
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        ready(self.si, reserve)
        with log.open("xb") as f:
            wall, begin = time.time_ns(), time.monotonic_ns()
            child = subprocess.Popen(
                request["argv"],
                start_new_session=True,
                env=env,
                cwd=self.run if phase else ROOT,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            try:
                while child_running(child):
                    ready(self.si, 0)
                    boundary(self.si, time.time_ns(), time.monotonic_ns(), 20)
                    time.sleep(0.25)
                end, done = time.monotonic_ns(), time.time_ns()
            finally:
                stop_child_group(child)  # returns once nothing can still write to the log; reaps the child
            code = child.returncode
        check(read(active) == request, "active request changed")
        active.unlink()
        return {
            "request": request,
            "wall": wall,
            "begin": begin,
            "end": end,
            "done": done,
            "code": code,
            "log": sha(log),
        }

    def job(self, label: str, argv: list[str], dest: Path, phase: bool) -> int:
        reserve = 1200 if phase else 600
        request = {
            "label": label,
            "argv": argv,
            "start": self.start_hash,
            "prepared": self.forks,
        }
        for attempt in range(4):
            name = f"{label}_{attempt}"
            path, log = self.jobs / (name + ".json"), self.jobs / (name + ".log")
            if self.live:
                check(not os.path.lexists(dest), "occupied output")
                source(self.si)
                check(
                    sha(self.run / "start.json") == self.start_hash
                    and sha(self.run / "prepared.json") == self.forks,
                    "changed claim",
                )
                write(path, self.launch(request, log, phase, reserve))
            row = read(regular(path))
            check(
                row["request"] == request and row["log"] == sha(log),
                "unexpected launch",
            )
            check(
                self.clock + (20 * NS if attempt else 0) <= row["begin"] < row["end"],
                "job order",
            )
            self.clock = row["end"]
            boundary(self.si, row["wall"], row["begin"], reserve)
            boundary(self.si, row["done"], row["end"])
            admission(log.read_text(), phase, row["code"])
            self.trace.append(
                {
                    "name": name,
                    "sha": sha(path),
                    "code": row["code"],
                    "ns": row["end"] - row["begin"],
                }
            )
            if row["code"] == 0:
                return row["end"] - row["begin"]
            if self.live and attempt < 3:
                check(not os.path.lexists(dest), "refusal with output")
                time.sleep(20)
        raise ValueError("exhausted gate retries")

    def generations(self) -> tuple[dict, dict]:
        n = self.si["N"]
        spans: dict[str, list[int]] = {"M": [], "T": []}
        results: dict[str, list[dict]] = {"M": [], "T": []}
        while (line := next_line(n, spans)) is not None:
            g = self.si["base"] + 1 + len(spans[line])
            dest = self.run / line / "loop" / f"gen_{g:04d}"
            argv = [
                self.si["gpu_python"],
                "-IBu",
                str(ROOT / "scripts/rl_tied_phase.py"),
                "--run",
                str(self.run),
                "--bank",
                str(self.bank),
                "--line",
                line,
                "--generation",
                str(g),
                "--start-sha",
                self.start_hash,
            ]
            elapsed = self.job(f"{line}{g}", argv, dest, True)
            row = tied_phase_checks.check(self.run, self.bank, line, g)
            if not self.live:
                verify_actor(dest, g, row["gate"], dest.parent / f"gen_{self.si['base']:04d}")
            row.update(generation=g, ns=elapsed, seal=sha(dest / "phase.json"))
            results[line].append(row)
            row["wilson_lower"] = safety(results[line])
            spans[line].append(elapsed)
            if self.live:
                print(f"validated {line}{g} after {elapsed / NS:.2f}s", flush=True)
        for line in LINES:
            root = self.run / line / "loop"
            expected = {
                f"gen_{g:04d}" for g in range(self.si["base"] + 1 + len(spans[line]))
            }
            check({p.name for p in root.glob("gen_*")} == expected, "generation roster")
        k = select(n, spans, [r["gate"] for r in results["T"]])
        path = self.run / "k.json"
        if self.live:
            write(path, k)
        check(read(regular(path)) == k, "time selection changed")
        return k, results

    def finish(self) -> dict:
        k, results = self.generations()
        cells = []
        if k["state"] == "READ":
            cells = tied_matches.plan(self.run, self.bank)
            check(len(cells) == 64, "cell roster")
            for row in cells:
                label = row["label"]
                dest = self.run / "cells" / label
                argv = [
                    self.si["gpu_python"],
                    "-Bsu",
                    str(ROOT / "scripts/bt4_node_odds_match.py"),
                    *tied_matches.argv(self.run, self.bank, row),
                ]
                elapsed = self.job(label, argv, dest, False)
                if self.live:
                    tied_matches.check(self.run, self.bank, row)
                    print("validated " + label, flush=True)
                row.update(ns=elapsed, seal=sha(dest / "DONE"))
        check(
            {p.name for p in (self.run / "cells").iterdir()}
            == {c["label"] for c in cells},
            "cell roster",
        )
        check(
            {p.name for p in self.jobs.iterdir()}
            == {r["name"] + ext for r in self.trace for ext in (".log", ".json")},
            "job roster",
        )
        check(not os.path.lexists(self.run / "active.json"), "open request")
        return {
            "start": self.start_hash,
            "prepared": self.forks,
            "jobs": self.trace,
            "k": k,
            "generations": results,
            "cells": cells,
            "k_sha": sha(self.run / "k.json"),
        }


def run_panel(a: dict) -> None:
    run, bank = Path(a["run"]), Path(a["bank"])
    si = start(a, os.getpid(), time.time_ns(), time.monotonic_ns())
    check(shutil.disk_usage(run.parent).free >= 40 * 2**30, "require 40 GiB")
    with (
        (Path(a["permit"]).with_suffix(".used")).open("x"),
        (run.parent / "VTP-20261216.lock").open("x") as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.mkdir(mode=0o700)
        ready(si, 1800)
        write(run / "start.json", si)
        (run / "jobs").mkdir()
        (run / "cells").mkdir()
        tied_prepare.prepare(run, bank)
        tied_prepare.verify(run, bank)
        check(read(run / "start.json") == si, "changed start")
        schedule = Schedule(si, True)
        data = schedule.finish()
        ready(si)
        write(
            run / "end.json",
            dict(**data, wall=time.time_ns(), mono=time.monotonic_ns()),
        )
        print("end seal", sha(run / "end.json"), flush=True)


def recount(a: dict, seal: str) -> dict:
    run, bank = Path(a["run"]), Path(a["bank"])
    check(sha(run / "end.json") == seal, "external end seal")
    end = read(run / "end.json")
    si = read(run / "start.json")
    check(si == start(a, si["pid"], si["wall"], si["mono"]), "start record")
    boundary(si, end["wall"], end["mono"])
    tied_prepare.verify(run, bank)
    schedule = Schedule(si, False)
    data = schedule.finish()
    check(
        schedule.clock <= end["mono"]
        and digest(dict(**data, wall=end["wall"], mono=end["mono"])) == digest(end),
        "inconsistent execution",
    )
    result = tied_matches.decide(run, bank) if data["cells"] else {"word": "UNREAD"}
    check(sha(run / "end.json") == seal, "seal changed")
    return dict(
        **result,
        k=end["k"],
        seal=seal,
        job_ns=sum(r["ns"] for r in end["jobs"] if r["code"] == 0),
        refusal_ns=sum(r["ns"] for r in end["jobs"] if r["code"] == 8),
        wall_ns=end["mono"] - si["mono"],
    )


def main() -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("run", "verify"))
    p.add_argument("--permit", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--end-sha256")
    args = p.parse_args()
    a = authorization(args.permit, args.sha256)
    if args.action == "run":
        check(
            sys.orig_argv[1:]
            == [
                "-IB",
                str(CONTROL),
                "run",
                "--permit",
                str(args.permit),
                "--sha256",
                args.sha256,
            ],
            "noncanonical invocation",
        )
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, interrupted)
        run_panel(a)
    else:
        check(bool(args.end_sha256), "missing end seal")
        print(json.dumps(recount(a, args.end_sha256), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
