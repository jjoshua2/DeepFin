"""Seal a link that stopped for good at its last sound generation, so that the line can go on (``run_control.py close``).

A person's command, never a driver's. It takes a permit of its own, once, and only for these causes:

  - ``failures``: a job failed too often. ``stopped.json`` names the cap.
  - ``budget``: the link's hours are over. It stopped on that, or a resume would.
  - ``rejection``: the child's own check rejected a generation, and another pin explains it: the permit names that pin.

Anything else stays final: a stop for false resignations or value drift, a differing identity collect, a sealed generation that no
longer passes its audit. The close cannot be a way round such a stop:

  - Nobody chooses the generation. It is the last one before the first that has no sealed job; there must be one at least.
  - What was made after it moves to ``closed/`` and is named in the end record, a complete generation without a record too: playing
    it again would be a second draw. Nothing is deleted.
  - Then every job and generation up to there is checked as ``verify`` does, and only a run that passes gets its end seal.
  - The next link's start record names the close, and it counts this link's false resignations on (scripts/run_chain.py).
  - A second close of the line for the same cause needs an ``amendment``: where the line's record says why it may go on.

The permit: {"run", "cause", "stopped_sha256" (null when no stopped.json was written), "revision" (the pin of the next link),
"amendment" (null for a first close of its cause)}. The command can be given again after a crash and goes on where it was.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from scripts import vn_control
from scripts.run_chain import CLOSED
from scripts.tied_prepare import check, read, regular, sha
from scripts.vlc_checks import INVALID
from scripts.vm_control import NS, RECORD, completion_file, job_dest, survivors
from scripts.vn_checks import job_label
from scripts.vn_control import RESERVE_S, first_unsealed, write
from scripts.vp_control import DRIFT

PERMIT = {"run", "cause", "stopped_sha256", "revision", "amendment"}
ASIDE = "closed"  # the folder in the run that takes what came after the last sound generation
STOPS = {"failures": r"\S+: failure cap \(\d+ for the job, \d+ in the run\)", "budget": "budget",
         "rejection": r"\S+: the child's own check rejected the generation \(.+\)"}
NEVER = re.compile("resign|drift", re.IGNORECASE)  # in a child's reason: a stop of the run's own, and no matter of the pin


def held(run: Path, rel: str) -> Path:
    """Where a file of the stopped run is now: in its place, or in ``closed/`` when an earlier try moved it."""
    aside = run / ASIDE / rel
    return aside if os.path.lexists(aside) else run / rel


def beyond(root: Path, line: str, last: int) -> list[str]:
    """What the line has under ``root`` after its generation ``last``, and what a stop leaves open."""
    loop = root / line / "loop"
    found = [q for q in [*loop.glob("gen_*"), *loop.glob("*/through_gen_*")] if (m := re.search(r"gen_(\d+)", q.name)) and int(m[1]) > last]
    for q in (root / "jobs").glob("*"):
        m = RECORD.match(q.name)
        if m and (int(m["label"].partition("-")[2] or 0) > last or not os.path.lexists(q.with_suffix(".json"))):
            found.append(q)
    found += [q for q in (root / DRIFT).glob(f"{line}-*.json") if int(q.stem.partition("-")[2]) > last]
    found += [root / x for x in ("stopped.json", "active.json") if os.path.lexists(root / x)]
    return sorted(str(q.relative_to(root)) for q in found)


def entry(run: Path) -> dict:
    """What the end record says of the close: its record, and what lies aside."""
    c = read(run / CLOSED)
    check(not beyond(run, c["line"], c["last"]), "a closed link holds files after its last generation")
    return {**c, "aside": beyond(run / ASIDE, c["line"], -1)}


def cause_shown(si: dict, run: Path, p: dict, failed: dict) -> dict | None:
    """The stop's record when the permit's cause is what the run shows, None when it ended without one. ``failed``: the first
    job without a sealed record. Everything that is not one of the three causes is refused."""
    path = held(run, "stopped.json")
    if not os.path.lexists(path):
        check(p["cause"] == "budget" and p["stopped_sha256"] is None, "no stopped.json: only the end of the hours closes such a link")
        check(time.time_ns() + RESERVE_S["generation"] * NS >= si["deadline"], "the link has hours left: resume it")
        return None
    stop = {**read(path), "sha256": sha(path)}
    check(stop["sha256"] == p["stopped_sha256"], "the permit is for another stop")
    check(p["cause"] in STOPS and re.fullmatch(STOPS[p["cause"]], stop["reason"]) is not None,
          f"a close for {p['cause']!r} is refused: the link stopped with {stop['reason']!r}")
    if p["cause"] != "budget":
        check(stop["reason"].startswith(f"{failed['label']}: "), f"the stop is not that of {failed['label']}, the first job without a seal")
    if p["cause"] == "rejection":
        why = read(regular(held(run, str((job_dest(run, failed) / INVALID).relative_to(run)))))
        check(NEVER.search(str(why["reason"])) is None, f"a close is refused after {why['reason']!r}")
        check(p["revision"] != si["revision"], "a rejection is closed for a new pin only")
    return stop


def record(si: dict, run: Path, p: dict, permit: dict, kind: Any) -> dict:
    """The close as the permit, the stop and the sealed jobs make it. The same after a crash as before it."""
    check(set(p) == PERMIT and p["run"] == str(run) and re.fullmatch("[0-9a-f]{40}", str(p["revision"])) is not None, "close permit fields")
    line, chain = kind.CHECKS.CONTROL, si["parent"].get("chain")
    check(chain is not None, "only a link of a chain is closed")
    failed: dict[str, Any] | None = first_unsealed(run, kind) if not os.path.lexists(run / CLOSED) else None
    if failed is None:
        check(os.path.lexists(run / CLOSED), "every planned generation has a sealed job")
        c = read(run / CLOSED)
        failed = {"kind": "generation", "line": line, "generation": c["last"] + 1, "label": job_label(line, c["last"] + 1)}
    check(failed["kind"] == "generation" and failed["generation"] > si["bases"][line] + 1,
          "the link has no sealed generation: it is skipped, and the next one continues the same parent")
    stop = cause_shown(si, run, p, failed)
    before = [x["closed"]["cause"] for x in chain["links"] if x["closed"] is not None]
    check(p["cause"] not in before or (isinstance(p["amendment"], str) and p["amendment"].strip() != ""),
          f"the line was closed for {p['cause']} before: the permit must name the amendment of its record")
    whole = held(run, str((job_dest(run, failed) / completion_file(failed)).relative_to(run)))
    return {"line": line, "last": failed["generation"] - 1, "planned": si["n"][line], "cause": p["cause"], "revision": p["revision"],
            "amendment": p["amendment"], "stopped": stop, "permit": permit, "dropped_whole": failed["label"] if os.path.lexists(whole) else None}


def close(a: dict, start_sha: str, permit: Path, pin: str, kind: Any) -> int:
    run = Path(a["run"])
    check(permit.is_absolute() and sha(permit) == pin, "close permit digest")
    check(sha(run / "start.json") == start_sha, "external start seal")
    si = read(run / "start.json")
    check(si == vn_control.start(a, si["pid"], si["wall"], si["mono"], si["boot"]), "start record")
    check(not os.path.lexists(run / "end.json"), "the link is sealed")
    with (run / "supervisor.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("a supervisor holds the link") from exc
        check(not (left := survivors(run)), f"processes {left} name the link")
        c = record(si, run, read(permit), {"file": str(permit), "sha256": pin}, kind)
        if os.path.lexists(run / CLOSED):
            check(read(run / CLOSED) == c, "the link is closed by another permit")
        else:
            with permit.with_suffix(".used").open("x"):
                pass
            write(run / CLOSED, c)  # from here on no resume: the link ends here
        for rel in beyond(run, c["line"], c["last"]):
            target = run / ASIDE / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            check(not os.path.lexists(target), f"{rel} lies aside already")
            os.rename(run / rel, target)
        print(f"closed at {c['line']}-{c['last']}, {c['planned']} generations were planned; now every one is checked", flush=True)
        data = kind(si, False).finish()
        write(run / "end.json", dict(**data, wall=time.time_ns(), mono=time.monotonic_ns()))
        print("end seal", sha(run / "end.json"), flush=True)
    return 0


def command(this: Any) -> int:
    """``this``: run_control.Command."""
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("close",))
    for name in ("permit", "close-permit"):
        p.add_argument(f"--{name}", required=True, type=Path)
    for name in ("sha256", "start-sha256", "close-sha256"):
        p.add_argument(f"--{name}", required=True)
    args = p.parse_args(sys.argv[1:])
    a = this.authorization(args.permit, args.sha256)
    return close(json.loads(json.dumps(a)), args.start_sha256, args.close_permit, args.close_sha256, this.Run)
