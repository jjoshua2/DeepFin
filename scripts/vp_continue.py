"""VP continued: the run's second part, after the first one stopped in a generation that was no line's fault.

The first part (``vp_values.CONTINUES``) ended with a failed job: a check in the learn step refused a window of games that
was in order (the record's amendment says why). Its collects are deterministic, so a resume at its own pin fails again, and
the failure cap then ends the run for good. This module is what lets a second run directory take over at the first job that
the first part did not seal, as one run of the registered table, limits and reading:

  - The start record holds the registered table over the same parent, and ``predecessor``: which run is continued, at which
    generation of each line, and one digest over every record of it (``records``). All of that and the second part's own
    directory are registered values, so nobody chooses them at the claim, and the first part is continued once.
  - The first part is read and never written. Its generations stay in its own directory; the second part's lines start from
    copies of its last sealed ones (vn_checks.prepare, as at a fork), and its deadline goes on.
  - The supervisor (scripts/vp_control.py, ``Before``) first walks the first part with the code that ran it: every job record,
    log and generation, against its own start record. Its rows, job times, drift readings and failure count then go on into the
    second part, so every stop, cap and time total is that of one run.
  - The generation whose job failed is played again, from the same net, openings and seeds. Its games must be the ones the
    first part had already played, or nothing is trained on them (``same_games``).

CPU only; no torch.
"""

from __future__ import annotations

import os
from pathlib import Path

from scripts import vp_values as v
from scripts.tied_prepare import COLLECT, check, files, read, sha, tree
from scripts.vn_checks import fork, job_label, lineage_bytes

PERMIT_FIELDS = {"run", "start_sha256", "records_sha256"}
ENDED = ("end.json", "stopped.json", "active.json", "lines_stopped")  # a run that has one of these is not continued
# The start fields that are a run's own. Every other one must be the first part's.
OWN = {"run", "permit", "pin", "revision", "native", "lineage_bytes", "pid", "wall", "mono", "boot", "deadline", "predecessor"}


def seam(si: dict, line: str) -> int:
    """The last generation of ``line`` that this run's own jobs did not make."""
    return si["predecessor"]["lines"][line]["base"] if "predecessor" in si else fork(si, line)


def remaining(p: dict, jobs: list[dict]) -> list[dict]:
    """What is left of the registered plan: the identity collect again, at the new pin, then every generation after the seam.
    The first part's are the plan's beginning, and the job that failed comes next, or the seam is not the registered order's."""
    left = [j for j in jobs if j["kind"] == "identity" or j["generation"] > p["lines"][j["line"]]["base"]]
    check(left[0] == jobs[0] and left[1:] == jobs[len(jobs) - len(left) + 1:] and left[1]["label"] == p["failed"]["label"],
          "the first part is not the beginning of the plan")
    return left


def registered(si: dict) -> bool:
    """The start record continues nothing, or the registered run at the registered generations."""
    if "predecessor" not in si:
        return True
    p, c = si["predecessor"], v.CONTINUES
    return (Path(p["run"]).name == c["run"] and Path(si["run"]) == _second(Path(p["run"])) and p["failed"]["label"] == c["failed"]
            and all(p[k] == c[k] for k in ("start_sha256", "records_sha256"))
            and {k: x["base"] for k, x in p["lines"].items()} == c["sealed"] and set(c["sealed"]) == set(si["lines"]))


def _second(first: Path) -> Path:
    """The one directory in which ``first`` goes on: when that run has ended for good, no other one can take its place."""
    return first.with_name(v.CONTINUES["as"])


def _failed() -> tuple[str, int]:
    line, _, g = v.CONTINUES["failed"].partition("-")
    return line, int(g)


def records(run: Path) -> dict[str, str]:
    """Every record of the first part, by digest: its start, attempts, job records and logs, preparation, identity collect and
    drift readings, the receipt of every generation it made, and all of the generation whose job failed. The receipts bind the
    manifests, and those the nets, games and rows, which the walk reads."""
    si = read(run / "start.json")
    held = [run / "start.json", run / "prepared.json"]
    for name in ("attempts", "jobs", "identity", "value_drift", "aside"):
        held += files(run / name)
    for line, last in v.CONTINUES["sealed"].items():
        held += [run / line / f"loop/gen_{g:04d}/phase.json" for g in range(fork(si, line) + 1, last + 1)]
    line, g = _failed()
    held += files(run / line / f"loop/gen_{g:04d}")
    return {str(q.relative_to(run)): sha(q) for q in held}


def permit_entry(run: Path) -> dict:
    """The permit's ``predecessor``, read off the stopped run (scripts/vp_operator.py)."""
    return {"run": str(run), "start_sha256": sha(run / "start.json"), "records_sha256": tree(records(run))}


def boundary(run: Path, line: str, g: int) -> dict:
    """A line's last sealed generation in the first part, as vn_checks.prepare copies it."""
    loop = run / line / "loop"
    gen = loop / f"gen_{g:04d}"
    o = read(gen / "train/manifest.json")["outputs"]
    return {"base": g, "loop": str(loop), "seal": sha(gen / "phase.json"),
            "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
            "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"], "carry": o["weight_average_state"]["sha256"]}


def bind(p: dict) -> dict:
    """The start record's ``predecessor`` of the permit's: the registered run as it stands, with every record unchanged."""
    check(set(p) == PERMIT_FIELDS, "predecessor fields")
    run, c = Path(str(p["run"])), v.CONTINUES
    check(run.is_absolute() and run.resolve(strict=True) == run and run.name == c["run"], "not the run that is continued")
    check(p["start_sha256"] == c["start_sha256"] == sha(run / "start.json"), "the first part's start record")
    for name in ENDED:
        check(not os.path.lexists(run / name), f"the first part has {name}")
    si, held = read(run / "start.json"), records(run)
    check(si["run"] == str(run), "the first part was made in another directory")  # its walk reads si["run"], the copies run
    check(tree(held) == p["records_sha256"] == c["records_sha256"], "the first part's records changed")
    line, g = _failed()
    gen = f"{line}/loop/gen_{g:04d}/"
    return {"run": str(run), "start_sha256": p["start_sha256"], "records_sha256": p["records_sha256"],
            "revision": si["revision"], "supervisor": read(run / "attempts/00.json")["argv"][1],
            "wall": si["wall"], "deadline": si["deadline"],
            "lines": {x: boundary(run, x, last) for x, last in c["sealed"].items()},
            "failed": {"label": c["failed"], "games_sha256": held[f"{gen}collect/{COLLECT['games']}"],
                       "files_sha256": tree({k: x for k, x in held.items() if k.startswith(gen)})}}


def continued(start: dict, p: dict) -> dict:
    """The start fields of a run that continues the permit's ``predecessor``: the first part's own, but for what is ``OWN``."""
    bound = bind(p)
    old = Path(bound["run"])
    first = read(old / "start.json")
    check(Path(start["run"]) == _second(old), "not the registered second part's directory")
    out = {**start, "predecessor": bound, "lineage_bytes": lineage_bytes({"lines": bound["lines"]})}
    changed = sorted(k for k in {*first, *out} - OWN if k not in first or k not in out or first[k] != out[k])
    check(not changed, f"differs from the first part in {', '.join(changed)}")
    return out


def same_games(gen: Path, si: dict, line: str, g: int) -> dict | None:
    """The replayed generation's games are, byte for byte, those the first part had played when its job failed: nobody drew
    twice. None for every other generation."""
    failed = si["predecessor"]["failed"] if "predecessor" in si else None
    if failed is None or job_label(line, g) != failed["label"]:
        return None
    digest = sha(gen / "collect" / COLLECT["games"])
    check(digest == failed["games_sha256"], f"{failed['label']} played other games than the first part's")
    return {"games_sha256": digest, "same_as": Path(si["predecessor"]["run"]).name}
