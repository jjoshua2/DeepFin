"""V1P. Replay VTP's T matches on one visit to the tied segment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import head_timing as ht, one_pass_games as games, tied_control, tied_matches
from scripts.head_timing import END, NS, clock, interval, need, same
from scripts.tied_prepare import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 5700
PREVIOUS = "4ad7be5d11173524b835e45d04126fb2bbb8be34"
Q247 = "run_VLRQ/loop/gen_0247/train/model_avg.pt"


def prior(a: dict) -> None:
    """The coordinator separately verifies clean exits, release and the original readouts."""
    vtp, bank = Path(a["vtp"]), Path(a["bank"])
    end = vtp / "end.json"
    need(sha(end) == a["vtp_end"], "VTP seal")
    proof = read(end)
    start = read(vtp / "start.json")
    need(
        proof["start"] == sha(vtp / "start.json")
        and start["revision"] == PREVIOUS
        and start["base"] == 247
        and start["bank"] == str(bank)
        and start["run"] == str(vtp)
        and start["gpu_python"] == a["gpu_python"],
        "VTP start",
    )
    need(
        proof["k_sha"] == sha(vtp / "k.json")
        and proof["k"]["state"] == "READ"
        and same(proof["k"], read(vtp / "k.json")),
        "VTP selection",
    )
    rows = tied_matches.plan(vtp, bank)
    need(len(proof["cells"]) == len(rows) == 64, "prior panel")
    for row, old in zip(rows, proof["cells"], strict=True):
        need(same(dict(**row, ns=old["ns"], seal=sha(vtp / "cells" / row["label"] / "DONE")), old), "old cell")
    result = tied_matches.decide(vtp, bank)
    need(result["word"] in {"HELPS", "HARM", "NOT RESOLVED"}, "unreadable predecessor")
    ready = Path(a["prior"])
    need(ready.is_absolute() and sha(ready) == a["prior_sha256"], "prior receipt")
    info = read(ready)
    need(
        info["vtp_seal"] == a["vtp_end"]
        and info["vtp_word"] == result["word"]
        and info["vtp_verified"] is True
        and info["vsh_verified"] is True
        and info["released"] is True
        and info["reviewed"] == a["revision"],
        "admission",
    )


def authorize(permit: Path, pin: str) -> dict:
    ht.unmarked()
    need(permit.is_absolute() and sha(permit) == pin, "permit")
    a = read(permit)
    need(
        set(a) == {"bank", "run", "vtp", "vtp_end", "native", "revision", "prior", "prior_sha256", "gpu_python"},
        "fields",
    )
    tied_control.source(a)
    run, bank, vtp = (Path(a[k]) for k in ("run", "bank", "vtp"))
    need(
        run.name == "V1P-20261216"
        and run.parent.resolve(strict=True) == run.parent
        and run.resolve() == run
        and vtp.name == "VTP-20261216"
        and all(
            p.resolve(strict=True) == p and not run.is_relative_to(p) and not p.is_relative_to(run)
            for p in (ROOT, bank, vtp)
        ),
        "private area",
    )
    prior(a)
    return dict(**a, permit=str(permit), pin=pin)


def actors(a: dict, rows: list[dict], live: bool) -> dict:
    from scripts.one_pass_export import export

    run, vtp, bank = (Path(a[k]) for k in ("run", "vtp", "bank"))
    out = run / "actors"
    exports = {}
    for row in rows:
        g = str(row["generation"])
        if g in exports:
            continue
        src, digest, _, _ = tied_matches._source(vtp, read(vtp / "start.json"), row)
        dest = out / f"{g}.pt"
        e = export(src, digest, bank / Q247, dest, create=live)
        need(e["sha256"] == sha(dest) and e["source_sha256"] == digest, "export")
        exports[g] = e
    need(len(exports) == 4 and {p.name for p in out.iterdir()} == {g + ".pt" for g in exports}, "actors")
    return exports


def panel(a: dict, live: bool) -> dict:
    run, vtp, bank = (Path(a[k]) for k in ("run", "vtp", "bank"))
    rows = games.schedule(vtp, bank)
    need(len(rows) == 32 and all(r["line"] == "T" for r in rows), "schedule")
    exports = actors(a, rows, live)
    start = sha(run / "start.json")
    trace, checks = [], []
    inventory = {"start.json", "actors", "cells", "end.json"}
    last = a["begin"]
    for row in rows:
        label = row["label"]
        entry = exports[str(row["generation"])]
        flags = games.argv(vtp, bank, run, row)
        need(
            flags[flags.index("--checkpoint-sha256") + 1] == entry["sha256"]
            and flags[flags.index("--device") + 1] == "cuda"
            and "--allow-busy-gpu" not in flags,
            "actor request",
        )
        argv = [a["gpu_python"], "-Bsu", str(ROOT / "scripts/bt4_node_odds_match.py"), *flags]
        req = {"label": label, "argv": argv, "collect": [], "start": start}
        dest = run / "cells" / label
        for attempt in range(3):
            name = f"{label}_{attempt}"
            record, log = run / (name + ".json"), run / (name + ".log")
            inventory.update({record.name, log.name})
            if live:
                tied_control.source(a)
                need(not os.path.lexists(dest) and not os.path.lexists(record), "occupied cell")
                write(record, ht.launch(a, req, log))
            job = read(record)
            need(same(job["request"], req) and job["log"] == sha(log), "request or log")
            ht.check_gate(log.read_text(), row["sims"], job["code"])
            gap = interval(last, job["begin"])
            ns = interval(job["begin"], job["end"])
            offset = interval(a["begin"], job["begin"])
            need(
                (not attempt or gap >= 20 * NS) and max(job["begin"][0], a["begin"][0] + offset) + 300 * NS < END * NS,
                "reserve or wait",
            )
            last = job["end"]
            interval(a["begin"], last)
            trace.append({"name": name, "sha256": sha(record), "ns": ns, "gap": gap, "code": job["code"]})
            if job["code"] == 0:
                break
            need(attempt < 2, "refusal limit")
            if live:
                need(not os.path.lexists(dest), "partial output")
                time.sleep(20)
        item = games.check(vtp, bank, run, row, a["revision"])
        need(
            item["one"]["checkpoint_sha256"] == entry["sha256"]
            and item["two"]["checkpoint_sha256"] == entry["source_sha256"]
            and item["one"]["wall_s"] <= trace[-1]["ns"] / NS + 0.1,
            "actor or time",
        )
        checks.append(item)
        if live:
            print("validated", label, flush=True)
    if live:
        inventory.remove("end.json")
    need(
        {p.name for p in run.iterdir()} == inventory
        and {p.name for p in (run / "cells").iterdir()} == {r["label"] for r in rows},
        "inventory",
    )
    need(sha(run / "start.json") == start and same(read(run / "start.json"), a), "start changed")
    return {"start": start, "exports": exports, "trace": trace, "checks": checks, "last": last}


def verify(a: dict, digest: str) -> dict:
    path = Path(a["run"])
    need(bool(digest) and sha(path / "end.json") == digest, "end seal")
    end, start = read(path / "end.json"), read(path / "start.json")
    need(
        type(start["pid"]) is int
        and start["pid"] > 1
        and same(start, dict(**a, pid=start["pid"], begin=start["begin"])),
        "start identity",
    )
    total = interval(start["begin"], end["finish"])
    need(
        start["begin"][0] + WINDOW * NS <= END * NS and max(start["begin"][0] + total, end["finish"][0]) < END * NS,
        "budget",
    )
    data = panel(start, False)
    interval(data["last"], end["finish"])
    need(same(dict(**data, finish=end["finish"]), end) and sha(path / "end.json") == digest, "panel changed")
    return dict(
        **games.score(data["checks"]), trace=data["trace"], exports=data["exports"], seal=digest, total_ns=total
    )


def main() -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("run", "verify"))
    p.add_argument("--permit", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--end-sha256")
    args = p.parse_args()
    a = authorize(args.permit, args.sha256)
    if args.action == "verify":
        print(json.dumps(verify(a, args.end_sha256), sort_keys=True, allow_nan=False))
        return
    need(
        sys.orig_argv[1:]
        == ["-IB", str(ROOT / "scripts/one_pass.py"), "run", "--permit", str(args.permit), "--sha256", args.sha256],
        "noncanonical invocation",
    )
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, ht.interrupted)
    path = Path(a["run"])
    begin = clock()
    need(begin[0] + WINDOW * NS <= END * NS and shutil.disk_usage(path.parent).free >= 14 * 2**30, "entry")
    a.update(begin=begin, pid=os.getpid())
    path.mkdir(mode=0o700)
    ht.clear(a, 300)
    write(path / "start.json", a)
    for name in ("actors", "cells"):
        (path / name).mkdir()
    data = panel(a, True)
    ht.clear(a, 5)
    write(path / "end.json", dict(**data, finish=clock()))
    print("end seal", sha(path / "end.json"), flush=True)


if __name__ == "__main__":
    main()
