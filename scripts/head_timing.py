"""One bounded, private comparison of the two existing search forwards. No retraining."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path


if __name__ in {"__main__", "__mp_main__"}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tied_prepare import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/head_timing.py"
END = 1797476400
NS = 10**9
WINDOW = 6000
_STOP: list[int] = []


def need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def collection_only(run: Path) -> bool:
    need(run.name in {"VSC-20261216", "VSH-20261216"}, "run name")
    return run.name == "VSC-20261216"


def roster(fresh: bool = False) -> list[dict]:
    if fresh:
        # Two counterbalanced sets of four, using only new collection seeds.
        return [
            {"index": i, "sims": 0, "trimmed": t, "label": f"0_{i}_{'T' if t else 'M'}"}
            for i, first in enumerate((False, True, True, False, True, False, False, True), start=2)
            for t in (first, not first)
        ]
    result = []
    for index in range(4):
        depths = [100, 256] if index % 2 == 0 else [256, 100]
        if index in (0, 3):
            depths.insert(0, 0)
        for sims in depths:
            cell = index // 3 if not sims else index
            first = (cell in (1, 2)) != (sims == 256)
            result.extend(
                {"index": cell, "sims": sims, "trimmed": trim, "label": f"{sims}_{cell}_{'T' if trim else 'M'}"}
                for trim in (first, not first)
            )
    return result


def clock() -> list[int]:
    return [time.time_ns(), time.monotonic_ns()]


def interval(start: list[int], end: list[int]) -> int:
    need(
        type(start) is list
        and type(end) is list
        and len(start) == len(end) == 2
        and all(type(v) is int for v in start + end),
        "clock fields",
    )
    wall, elapsed = end[0] - start[0], end[1] - start[1]
    need(min(wall, elapsed) > 0 and abs(wall - elapsed) < 2 * NS, "clock disagreement")
    return elapsed


def clear(a: dict, reserve: int) -> None:
    run, bank = Path(a["run"]), Path(a["bank"])
    now = clock()
    elapsed = interval(a["begin"], now)
    need(
        not _STOP and max(now[0], a["begin"][0] + elapsed) + reserve * NS < END * NS,
        "stop or deadline",
    )
    loop = bank / "run_VLRQ/loop"
    need(
        not any(
            os.path.lexists(p)
            for p in (
                bank / "STOP_ALL",
                loop / "STOP",
                loop / "PAUSE",
                run / "STOP",
                run / "PAUSE",
            )
        ),
        "operator stop",
    )
    dispatch = reserve >= 300
    need(shutil.disk_usage(run).free > (12 if dispatch else 10) * 2**30, "storage floor")
    if dispatch:
        mem = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
        need(int(mem.split()[1]) >= 20 * 2**20, "memory floor")


def unmarked() -> None:
    need(
        not {
            "CAE_ALLOW_BUSY_GPU",
            "CAE_GPU_GATE_PASSED",
            "CAE_GPU_GATE_TEST",
            "CUDA_VISIBLE_DEVICES",
            "CAE_BATCH_TRACE",
            "CAE_BUCKET_HIST",
            "CAE_ARRIVAL_TRACE",
            "CAE_NEURAL_WORK",
            "CUDA_LAUNCH_BLOCKING",
        }.intersection(os.environ),
        "unsafe runtime",
    )


def authorization(path: Path, pin: str) -> dict:
    from scripts import tied_control

    unmarked()
    need(path.is_absolute() and sha(path) == pin, "permit")
    a = read(path)
    need(
        set(a) == {"run", "bank", "native", "revision", "gpu_python", "prior", "prior_sha256"},
        "permit fields",
    )
    tied_control.source(a)
    run, bank = Path(a["run"]), Path(a["bank"])
    need(
        run.parent.resolve(strict=True) == run.parent
        and bank.resolve(strict=True) == bank
        and not any(run.is_relative_to(p) for p in (ROOT, bank)),
        "roots",
    )
    need(run.resolve() == run and not bank.is_relative_to(run), "run path")
    previous = Path(a["prior"])
    need(previous.is_absolute() and sha(previous) == a["prior_sha256"], "prior evidence")
    prior = read(previous)
    need(
        prior["supervisor_exited"] is True
        and prior["gpu_released"] is True
        and prior["experiment"] == ("V1P" if collection_only(run) else "VTP")
        and prior["reviewed"] == a["revision"],
        "prior still active",
    )
    if collection_only(run):
        need(prior["vsh_verified"] is True and prior["vsh_seal"]
             == "82128a48c4e889525e5e270bfe2c00d208957291661af3489ef2c653b6894546", "VSH evidence")
    return dict(**a, permit=str(path), pin=pin)


def child(run: Path, number: int) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    unmarked()
    a = read(run / "start.json")
    pid = os.getppid()
    need(
        pid == a["pid"] > 1 and Path(a["run"]) == run and sys.implementation.cache_tag == "cpython-310",
        "collect supervisor",
    )
    parent = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    need(
        parent[1:] == ["-IB", str(SCRIPT), "run", "--permit", a["permit"], "--sha256", a["pin"]]
        and sha(Path(a["permit"])) == a["pin"],
        "supervisor or pin",
    )
    request = read(run / "active.json")
    jobs = roster(collection_only(run))
    need(0 <= number < len(jobs), "job number")
    entry = jobs[number]
    need(
        not entry["sims"]
        and request["label"] == entry["label"]
        and request["argv"] == sys.orig_argv
        and request["start"] == sha(run / "start.json"),
        "unapproved collect",
    )
    clear(a, 15)
    need("torch" not in sys.modules, "early torch import")
    gate = require_gpu_idle("head_timing", device="cuda")
    need(gate.status == "OK", "fresh GPU gate")
    from scripts import head_timing_collect, simple_rl_loop

    dest = run / entry["label"]
    args = head_timing_collect.argv(Path(a["bank"]), dest, entry["index"], entry["trimmed"])
    need(
        request["collect"] == args and args[0] == "collect" and not os.path.lexists(dest),
        "collect request",
    )
    clear(a, 15)
    return simple_rl_loop.main(args)


def request_for(a: dict, number: int, row: dict) -> dict:
    from scripts import head_timing_collect as collect, head_timing_games as games

    run, bank = Path(a["run"]), Path(a["bank"])
    dest = run / row["label"]
    i, trim, sims = row["index"], row["trimmed"], row["sims"]
    if sims:
        flags = games.argv(bank, dest, i, trim, sims)
        argv = [
            a["gpu_python"],
            "-B",
            str(ROOT / "scripts/bt4_node_odds_match.py"),
            *flags,
        ]
    else:
        flags = collect.argv(bank, dest, i, trim)
        argv = [a["gpu_python"], "-IB", str(SCRIPT), "collect", str(run), str(number)]
    need(
        "--allow-busy-gpu" not in flags
        and flags.count("--search-heads-only") == int(trim)
        and flags[flags.index("--device") + 1] == "cuda",
        "mode or device",
    )
    return {
        "label": row["label"],
        "argv": argv,
        "collect": [] if sims else flags,
        "start": sha(run / "start.json"),
    }


def interrupted(signum: int, _frame: object) -> None:
    _STOP.append(signum)


def launch(a: dict, req: dict, log: Path) -> dict:
    run = Path(a["run"])
    active = run / "active.json"
    write(active, req)
    clear(a, 300 if not req["collect"] else 600)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with log.open("xb") as stream:
        start = clock()
        proc = subprocess.Popen(
            req["argv"],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            while proc.poll() is None:
                clear(a, 25)
                time.sleep(0.1)
            end = clock()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
    need(req == read(active), "changed active job")
    active.unlink()
    return {"request": req, "begin": start, "end": end, "code": proc.returncode, "log": sha(log)}


def same(a: object, b: object) -> bool:
    """Match JSON types too, including bool vs int and integral floats."""
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def check_gate(text: str, sims: int, code: int) -> None:
    name = "bt4_node_odds_match" if sims else "head_timing"
    prefix = f"gpu_gate: {name}: "
    status = [
        s[len(prefix) :] for s in text.splitlines() if s.startswith(prefix) and not s.startswith(prefix + "note:")
    ]
    need("BUSY-GPU OVERRIDE" not in text and type(code) is int, "gate or exit")
    if code == 8:
        need(
            len(status) >= 2
            and all(s.startswith("REFUSED: ") for s in status[:-1])
            and status[-1].startswith("refused to start GPU work"),
            "unverified refusal",
        )
    else:
        need(code == 0 and status == ["OK"], "unsuccessful or inherited admission")


def measure(a: dict, live: bool) -> tuple[list[dict], list[dict]]:
    from scripts import head_timing_collect as collect, head_timing_games as games
    from scripts.tied_control import source

    run = Path(a["run"])
    trace, results = [], []
    last = a["begin"]
    inventory = {"start.json", "end.json"}
    for number, row in enumerate(roster(collection_only(run))):
        dest = run / row["label"]
        req = request_for(a, number, row)
        elapsed = 0
        for attempt in range(3):
            name = f"{row['label']}_{attempt}"
            log, record = run / (name + ".log"), run / (name + ".json")
            inventory.update({log.name, record.name})
            if live:
                source(a)
                need(
                    not os.path.lexists(dest) and not os.path.lexists(record),
                    "occupied destination",
                )
                write(record, launch(a, req, log))
            job = read(record)
            need(same(job["request"], req) and sha(log) == job["log"], "job identity")
            check_gate(log.read_text(), row["sims"], job["code"])
            gap = interval(last, job["begin"])
            elapsed = interval(job["begin"], job["end"])
            offset = interval(a["begin"], job["begin"])
            reserve = 300 if row["sims"] else 600
            need(
                max(job["begin"][0], a["begin"][0] + offset) + reserve * NS < END * NS,
                "reserve",
            )
            interval(a["begin"], job["end"])
            need(not attempt or gap >= 20 * NS, "retry delay")
            trace.append(
                {
                    "name": name,
                    "sha256": sha(record),
                    "elapsed_ns": elapsed,
                    "gap_ns": gap,
                    "code": job["code"],
                }
            )
            last = job["end"]
            if job["code"] == 0:
                break
            need(attempt < 2, "refusal limit")
            if live:
                need(not os.path.lexists(dest), "refusal after writes")
                time.sleep(20)
        args = (Path(a["bank"]), dest, row["index"], row["trimmed"], a["revision"])
        if row["sims"]:
            proof = games.check(*args, row["sims"])
        elif live:
            proof = collect.quick_check(*args)
        else:
            proof = collect.check(*args)
        inventory.add(dest.name)
        need(0 < proof["wall_s"] <= elapsed / NS + 0.1, "producer duration")
        results.append(dict(**row, elapsed_ns=elapsed, proof=proof))
    if not live:
        need({f.name for f in run.iterdir()} == inventory, "run inventory")
    return trace, results


def score(results: list[dict], fresh: bool = False) -> dict:
    jobs = roster(fresh)
    need(len(results) == len(jobs), "incomplete roster")
    panels: dict[str, list] = {"0": []} if fresh else {"0": [], "100": [], "256": []}
    for expected, r in zip(jobs, results, strict=True):
        need(
            all(type(r[k]) is type(v) and r[k] == v for k, v in expected.items()),
            "order or role",
        )
        need(
            type(r["elapsed_ns"]) is int
            and r["elapsed_ns"] > 0
            and r["proof"]["games"] == (200 if r["sims"] else 3840),
            "workload",
        )
    for j in range(0, len(results), 2):
        m, t = sorted(results[j : j + 2], key=lambda x: x["trimmed"])
        ratio = Fraction(t["elapsed_ns"], m["elapsed_ns"])
        ident = m["proof"]["identity"]
        for record in m, t:
            key = record["proof"]["identity"]
            need(
                isinstance(key, str) and len(key) == 64 and bytes.fromhex(key).hex() == key,
                "missing identity",
            )
        panels[str(m["sims"])].append(
            {
                "index": m["index"],
                "same": ident == t["proof"]["identity"],
                "ratio": str(ratio),
                "fast": 100 * ratio <= 99,
            }
        )
    different = any(not j["same"] for p in panels.values() for j in p)
    if fresh:
        ordered = sorted(Fraction(p["ratio"]) for p in panels["0"])
        passed = sum(j["fast"] for j in panels["0"]) >= 7 and 50 * (ordered[3] + ordered[4]) <= 97
    else:
        passed = all(sum(j["fast"] for j in p) >= (2 if k == "0" else 3) for k, p in panels.items())
    return {
        "word": "DIFFERENT" if different else "FAST" if passed else "NO SCREEN PASS",
        "pairs": panels,
    }


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "collect":
        return child(Path(sys.argv[2]), int(sys.argv[3]))
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--permit", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--end-sha256")
    args = parser.parse_args()
    plan = authorization(args.permit, args.sha256)
    run = Path(plan["run"])
    if args.action == "run":
        need(
            sys.orig_argv[1:]
            == [
                "-IB",
                str(SCRIPT),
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
        start: dict = dict(**plan, pid=os.getpid(), begin=clock())
        need(
            END * NS - start["begin"][0] >= WINDOW * NS and shutil.disk_usage(run.parent).free >= (20 if collection_only(run) else 14) * 2**30,
            "insufficient time or disk",
        )
        run.mkdir(mode=0o700)
        write(run / "start.json", start)
        trace, results = measure(start, True)
        clear(start, 5)
        write(
            run / "end.json",
            {"start": sha(run / "start.json"), "trace": trace, "results": results, "end": clock()},
        )
        print(sha(run / "end.json"), flush=True)
        return 0
    need(args.end_sha256 and sha(run / "end.json") == args.end_sha256, "external seal")
    start, seal = read(run / "start.json"), read(run / "end.json")
    need(
        seal["start"] == sha(run / "start.json")
        and not os.path.lexists(run / "active.json")
        and type(start["pid"]) is int
        and start["pid"] > 1
        and same(start, dict(**plan, begin=start["begin"], pid=start["pid"])),
        "run identity",
    )
    total = interval(start["begin"], seal["end"])
    need(
        start["begin"][0] + WINDOW * NS <= END * NS and max(seal["end"][0], start["begin"][0] + total) < END * NS,
        "time budget",
    )
    trace, results = measure(start, False)
    need(same(seal["trace"], trace), "trace")
    last = read(run / (trace[-1]["name"] + ".json"))
    interval(last["end"], seal["end"])
    for r, old in zip(results, seal["results"], strict=True):
        proof = r["proof"].copy()
        if not r["sims"]:
            # These two fields require full shard decoding and are computed offline.
            proof.pop("identity")
            proof.pop("content_sha256")
        need(same(dict(r, proof=proof), old), "output changed")
    print(
        json.dumps(
            dict(**score(results, collection_only(run)), trace=trace, results=results, total_ns=total),
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
