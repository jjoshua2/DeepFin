"""Seal a link that stopped for good at its last sound generation, so that the line can go on (``run_control.py close``).

A link that made no generation gets no end seal. Its close is the word that it may be skipped (scripts/run_chain.py): for the same
causes and with the same permit, and from then on no resume takes it up.

A person's command, never a driver's. It takes a permit of its own, once, and only for these causes:

  - ``failures``: a job failed too often. ``stopped.json`` names the cap.
  - ``budget``: the link's hours are over. It stopped on that, or a resume would.
  - ``rejection``: the child's own check rejected a generation, and another pin explains it: the permit names that pin.

Anything else stays final: a stop for false resignations or value drift, a differing identity collect, a sealed generation that no
longer passes its audit. The close cannot be a way round such a stop:

  - Nobody chooses the generation. It is the last one before the first that has no sealed job.
  - What was made after it moves to ``closed/`` and is named in the end record, a complete generation without a record too: playing
    it again would be a second draw. Nothing is deleted.
  - Then every job and generation up to there is checked as ``verify`` does, and only a run that passes gets its end seal.
  - The next link's start record names the close, and it counts this link's false resignations on (scripts/run_chain.py).
  - A second close of the line for the same cause needs an ``amendment``: where the line's record says why it may go on. Also when the
    line has gone on under another table since, or in a chain that began anew.

The permit: {"run", "cause", "stopped_sha256" (null when no stopped.json was written), "revision" (the pin of the next link, whose claim
asks for it),
"amendment" (null for a first close of its cause)}. The command can be given again after a crash at any point and goes on where it was.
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
from scripts.run_chain import CLOSED, named, tables
from scripts.tied_prepare import check, read, regular, sha
from scripts.vlc_checks import INVALID
from scripts.vm_control import NS, RECORD, completion_file, job_dest, survivors
from scripts.vn_checks import job_label
from scripts.vn_control import MARKER, RESERVE_S, VALIDATED, first_unsealed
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
    found += [q for q in (root / DRIFT).glob(f"{line}-*") if int(q.name.partition("-")[2].partition(".")[0]) > last]
    found += [q for q in (root / VALIDATED).glob("*") if last < 0 or MARKER.match(q.name) is None]  # below 0: all that lies aside
    found += [root / x for x in ("stopped.json", "active.json") if os.path.lexists(root / x)]
    return sorted(str(q.relative_to(root)) for q in found)


def entry(run: Path) -> dict:
    """What the end record says of the close: its record, and what lies aside."""
    c = read(run / CLOSED)
    check(not beyond(run, c["line"], c["last"]), "a closed link holds files after its last generation")
    return {**c, "aside": beyond(run / ASIDE, c["line"], -1)}


def put(path: Path, data: dict) -> None:
    """``vn_control.publish``, given again after a crash: what the last try had half written was never read, and is written anew."""
    path.with_name(path.name + ".pending").unlink(missing_ok=True)
    vn_control.publish(path, data)


def empty(run: Path) -> bool:
    """A closed link that made no generation."""
    c = read(run / CLOSED)
    return c["last"] == read(run / "start.json")["bases"][c["line"]]


def may_skip(run: Path) -> None:
    """Whether a claim may take the place of ``run``, which the line's permit names as skipped: it made no generation, nothing of it runs,
    and no resume can take it up. ``run_chain.may_claim`` has looked at the generations."""
    lock = run / "supervisor.lock"
    if os.path.lexists(lock):
        with lock.open("r") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"a supervisor holds {run.name}") from exc
    check(not (left := survivors(run)), f"processes {left} name {run.name}")
    check(not os.path.lexists(run / "attempts/00.json") or (os.path.lexists(run / CLOSED) and empty(run)),
          f"{run.name} got further than its claim: it is closed first, for a cause that lets the line go on")


def rejection(run: Path, failed: dict) -> Path:
    """Where the child's word lies that it rejected this generation."""
    return held(run, str((job_dest(run, failed) / INVALID).relative_to(run)))


def cause_shown(si: dict, run: Path, p: dict, failed: dict) -> dict | None:
    """The stop's record when the permit's cause is what the run shows, None when it ended without one. ``failed``: the first
    job without a sealed record. Everything that is not one of the three causes is refused."""
    path, stop = held(run, "stopped.json"), None
    if not os.path.lexists(path):
        check(p["cause"] == "budget" and p["stopped_sha256"] is None, "no stopped.json: only the end of the hours closes such a link")
        check(time.time_ns() + RESERVE_S["generation"] * NS >= si["deadline"], "the link has hours left: resume it")
    else:
        stop = {**read(path), "sha256": sha(path)}
        check(stop["sha256"] == p["stopped_sha256"], "the permit is for another stop")
        check(p["cause"] in STOPS and re.fullmatch(STOPS[p["cause"]], stop["reason"]) is not None,
              f"a close for {p['cause']!r} is refused: the link stopped with {stop['reason']!r}")
        if p["cause"] != "budget":
            check(stop["reason"].startswith(f"{failed['label']}: "), f"the stop is not that of {failed['label']}, the first job without a seal")
    invalid = rejection(run, failed)
    if p["cause"] == "rejection" or os.path.lexists(invalid):  # also one that no supervisor lived to judge, whatever the link ended with
        why = read(regular(invalid))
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
    last = si["bases"][line] if failed["kind"] == "identity" else failed["generation"] - 1
    stop = cause_shown(si, run, p, failed)
    before = [x["closed"]["cause"] for x in chain["links"] if x["closed"] is not None]
    before += [read(d / CLOSED)["cause"] for d in run.parent.iterdir()  # a skipped link is in no chain, nor one before it began anew
               if named(d.name)[0] in (*tables(chain), named(run.name)[0]) and d != run and os.path.lexists(d / CLOSED)]
    check(p["cause"] not in before or (isinstance(p["amendment"], str) and p["amendment"].strip() != ""),
          f"the line was closed for {p['cause']} before: the permit must name the amendment of its record")
    whole = held(run, str((job_dest(run, failed) / completion_file(failed)).relative_to(run)))
    return {"line": line, "last": last, "planned": si["n"][line], "cause": p["cause"], "revision": p["revision"],
            "amendment": p["amendment"], "stopped": stop, "permit": permit,
            "rejected": os.path.lexists(rejection(run, failed)), "dropped_whole": failed["label"] if os.path.lexists(whole) else None}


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
        check(not os.path.lexists(run / CLOSED) or not empty(run) or beyond(run, kind.CHECKS.CONTROL, read(run / CLOSED)["last"]) != [],
              "the link made no generation and is closed: the line's permit names it as skipped")
        c = record(si, run, read(permit), {"file": str(permit), "sha256": pin}, kind)
        if os.path.lexists(run / CLOSED):
            check(read(run / CLOSED) == c, "the link is closed by another permit")
        else:
            permit.with_suffix(".used").touch()  # there without a close: this command's own, broken off here. The permit names one link
            put(run / CLOSED, c)  # from here on no resume: the link ends here
        torn = [str(q.relative_to(run)) for q in kind.unfinished(run)]  # as a resume does: what the last attempt was still writing
        for rel in sorted({*beyond(run, c["line"], c["last"]), *torn}):
            target = run / ASIDE / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            check(not os.path.lexists(target), f"{rel} lies aside already")
            os.rename(run / rel, target)
        if empty(run):
            print("closed without a generation, and without an end seal: the line's permit may name it as skipped", flush=True)
            return 0
        print(f"closed at {c['line']}-{c['last']}, {c['planned']} generations were planned; now every one is checked", flush=True)
        walk = kind(si, False)
        walk.closing = True
        data = walk.finish()
        put(run / "end.json", dict(**data, wall=time.time_ns(), mono=time.monotonic_ns()))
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
