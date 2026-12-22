"""VP's Stockfish panel after the end seal: B and H against A at the same elapsed job time from the fork.

VO's deciding panel (scripts/vo_panel.py) for this run's lines: the same estimator, bound, words, time rule and player
search (``fixed``: F's Q scale). It differs in its openings (scripts/vp_openings.py, a file no earlier run played), its
opponent (Stockfish at a fixed node count at both depths) and its consequences. No execution; the cells are played by the
command block in docs/experiments/2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md with
``scripts/bt4_node_odds_match.py`` (each cell gates itself). CPU only. The name of ``--out`` must be ``fixed``.

    python scripts/vp_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vp_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vp_panel.py times  --run R --bank B --out O --end-sha256 E  # the time match, before any game
    python scripts/vp_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vp_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D
    python scripts/vp_panel.py check  --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VP run's end seal (``E``, the digest ``vp_control.py verify`` was given). ``--run`` of a continued
run is its second part (scripts/vp_continue.py); a net that its first part made is read from there. The games are played by the
runner of a worktree at the revision in ``--run``'s start record, whatever revision this module has: the audit refuses a cell
whose settings name another one, and the decision says it (``played_at``). They have the GPU to themselves.

Deciding contrasts, at 256 simulations, arm minus A at equal elapsed job time (VN's rule), with standard error SE (Elo) and
bound = 1.96 * sqrt(SE^2 + 50): CLEAR GAIN (point - bound > 0), HARM (point + bound < 0), NO CLEAR GAIN otherwise; UNREAD
when a cell of either side is missing, a validity band is violated, or on time.

An arm that ended early (a rejected generation, its false-resignation stop or B's drift stop) is read at the last four sealed
generations before the one that ended it, against A cut back to the same elapsed time, when it has at least
vp_values.MIN_SEALED such generations; otherwise it is UNREAD, which is not a loss. Its reading is shown like any other, but
it is never the next main line. The generation that ended it is never read, whether it was rejected or sealed.

``next_main_line``: an arm qualifies with a CLEAR GAIN at 256, and an arm of vp_values.ON_POINT (B) also with NO CLEAR GAIN
and a point above 0, unless it reads HARM at 100 simulations (UNREAD at 100 is not HARM). A CLEAR GAIN goes before a better
point: H by CLEAR GAIN leads a B that is only ahead, and B is then tested on top of it (``test_on_top``). With two CLEAR
GAINs vp_values.BOTH_CLEAR (B) leads. With none, A. ``owner_decides`` names H, whose generations cost more than its reading
charges, when it is ahead by its point only, and when it has its CLEAR GAIN beside B's. Of an arm that is ahead by its point
only, ``decide`` and ``check`` also say so on stderr, beside ``basis``. The file's own words stay as they are: a run that
continues from this one recounts the decision that was written at this run's pinned revision.

Reported, deciding nothing: the 100-simulation words; A's last four against its fork's (VO's F 444-447, whose nets are read
from the VO run and played here at the same rungs and openings); and H pooled with VN's own H (``pooled_h``): the
inverse-variance mean of the two 256-simulation points, each with the variance SE^2 + 50.

Beside each time match: the choice had the lost attempts been charged (``if_losses_charged``, VO's), and had every
generation taken its line's median time (``if_undisturbed``), and the generations of either side whose job started beside a
foreign GPU process (``shared_generations``).

Pilot (never in the panel): the last generation read of A and of each arm that is not already UNREAD, on chunks 16 and 17 (openings 1600-1799), VK's rule.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Collection
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts import vk_panel, vn_panel, vo_checks, vo_panel, vp_checks
from scripts import vp_values as v
from scripts.vm_panel import cells_dir
from scripts.vn_checks import fork, seam
from scripts.vn_panel import lines
from scripts.vp_checks import CONTROL, PARENT_LINE

LADDER: dict[str, list[str]] = {s: list(v.LADDER) for s in ("100", "256")}
START_RUNG = dict(v.START_RUNG)
EVENT = "scratch-vp"
DECIDES = "fixed"
SEARCH = {"q_spread_floor": v.RUN_COLLECT["q_spread_floor"]}  # the player's change of the stock search, in every cell
CONTRASTS = [(x, CONTROL) for x in vp_checks.LINES if x != CONTROL]


def search_of(out: Path) -> str:
    tm._need(out.name == DECIDES, f"the panel's output directory must be named {DECIDES}")
    return out.name


last = vo_panel.last
times = vo_panel.times


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the job times and the time matches. ``n``
    becomes each line's count of the generations that are read, which in a line that ended early are those before the one
    that ended it (rejected, or sealed and the cause of a stop); ``ended`` holds every such line, and ``stopped`` those of
    them that have too few to be read."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2 and vp_checks.registered(start), "tablebases or lines")
    end = tm._json(run / "end.json")
    ended = end["stopped"]
    tm._need(CONTROL not in ended and set(ended) <= set(start["lines"]), "stopped lines")
    sealed = {x: len(end["generations"][x]) for x in start["lines"]}
    tm._need(all(sealed[x] == start["n"][x] for x in start["lines"] if x not in ended)
             and all(sealed[x] == g - fork(start, x) - int(x in end["rejected"]) for x, g in ended.items()),
             "sealed generations")
    readable = {x: ended[x] - fork(start, x) - 1 if x in ended else sealed[x] for x in start["lines"]}
    few = {x: g for x, g in ended.items() if readable[x] < v.MIN_SEALED[x]}
    out = vo_panel.with_matches(
        dict(start, rungs=rungs, n=readable, stopped=few, ended=ended, rejected=end["rejected"], host_losses=end["host_losses"],
             elapsed=vp_checks.elapsed(start, end["jobs"], end["host_losses"]),
             generation_ns=vo_checks.job_times(start, end["jobs"]),
             lost_ns={x: vo_checks.lost_ns(end["jobs"], x) for x in start["lines"]}), CONTRASTS)
    for (arm, control), m in out["matched"].items():
        m["if_undisturbed"] = undisturbed(out, arm, control)
        if "shared_generations" in out["elapsed"][arm]:
            m["shared_generations"] = {x: out["elapsed"][x]["shared_generations"] for x in (arm, control)}
    return out


def undisturbed(start: dict, arm: str, control: str) -> dict:
    """What the same time rule would have chosen had every generation of a line taken that line's median job time in this
    run (shown beside the match, deciding nothing)."""
    even = {}
    for x in (arm, control):
        ns = start["generation_ns"][x]
        known = [n for n in ns.values() if n is not None]
        even[x] = dict.fromkeys(ns, round(statistics.median(known)) if known else None)
    return {k: x for k, x in vo_panel.match_time(start, arm, control, even).items()
            if k in ("arm_g", "control_g", "gap", "arm_total_ns", "control_total_ns")}


def needed(start: dict) -> list[tuple[str, int]]:
    """Every four generations a reading needs, as (line, the last of the four), each once: the contrasts', then the
    progress reading's (A's last four and its fork's)."""
    out = [x for (arm, control), m in start["matched"].items() if m["cause"] is None
           for x in ((control, m["control_g"]), (arm, m["arm_g"]))]
    return list(dict.fromkeys([*out, (CONTROL, last(start, CONTROL)), (PARENT_LINE, fork(start, CONTROL))]))


def plan(start: dict, rungs: dict[str, str], search: str = DECIDES) -> list[dict]:
    """The panel cells in VN's fixed order: block, depth, chunk, then every needed four's generation of that block."""
    tm._need(search == DECIDES, "one panel")
    fours = needed(start)
    return [vn_panel._row(rungs[str(s)], line, g - 3 + j, s, chunk)
            for j, block in enumerate(tm.BLOCKS) for s in tm.DEPTHS for chunk in block for line, g in fours]


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last generation read of A and of every arm that is not already UNREAD, at ``rung`` on the pilot
    chunks."""
    read = [x for x in lines(start) if x == CONTROL or start["matched"][x, CONTROL]["cause"] is None]
    return [{"label": f"pilot_{rung}_{line}-{last(start, line)}_s{s}_c{chunk}", "line": line,
             "generation": last(start, line), "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in v.PILOT_CHUNKS for line in read]


def _made_by(run: Path, start: dict, line: str, g: int) -> tuple[Path, dict]:
    """(the directory whose own jobs made the net, the start record as VK's cell audit reads it: the producer's revision, and
    the generation before its first). In a continued run a net up to the seam is the first part's: its receipt must be the
    one that the whole run's end record seals."""
    last = seam(start, line)
    if g > last:
        return run, {**start, "base": last}
    p = start["predecessor"]
    first = Path(p["run"])
    gen = first / line / f"loop/gen_{g:04d}"
    seals = {r["generation"]: r["seal"] for r in tm._json(run / "end.json")["generations"][line]}
    tm._need(tm._sha(first / "start.json") == p["start_sha256"] and tm._sha(gen / "phase.json") == seals.get(g)
             and tm._json(gen / "phase.json")["train_sha"] == tm._sha(gen / "train/manifest.json"), "first part's generation seal")
    return first, {**start, "base": fork(start, line), "revision": p["revision"]}


def _inputs(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    """(net, its digest, its manifest, the PyTorch build of the match) of a cell. A net of the fork's four is VO's: its
    producer is VO's revision and its files are the sealed VO run's, bound by the end seal in this run's start record."""
    if row["line"] != PARENT_LINE:
        home, view = _made_by(run, start, row["line"], row["generation"])
        return vk_panel._inputs(home, bank, view, row)
    p, g = start["parent"], row["generation"]
    parent = Path(p["run"])
    tm._need(tm._sha(parent / "end.json") == p["end_sha256"], "parent end seal")
    seals = {r["generation"]: r["seal"] for r in tm._json(parent / "end.json")["generations"][PARENT_LINE]}
    receipt = parent / PARENT_LINE / f"loop/gen_{g:04d}/phase.json"
    base = tm._json(parent / "start.json")["bases"][PARENT_LINE]
    model, digest, manifest, _ = vk_panel._inputs(parent, bank, {"revision": p["revision"], "base": base}, row)
    tm._need(tm._sha(receipt) == seals[g] and tm._json(receipt)["train_sha"] == tm._sha(manifest), "parent generation seal")
    own = run / CONTROL / f"loop/gen_{fork(start, CONTROL) + 1:04d}/train/manifest.json"
    return model, digest, manifest, tm._json(own)["runtime"]["torch"]


def _cell(row: dict) -> dict:
    return {**row, "gumbel": SEARCH, "book": v.BOOK}


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = _inputs(run, bank, start, _cell(row))
    return tm.match_argv(bank, cells_dir(out, row), _cell(row), model, digest, start["syzygy"], f"{EVENT}-{search_of(out)}")


def _audit(run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool) -> tuple[dict, dict]:
    """VK's audit of one cell, which here also requires this panel's search, openings and, for the fork's nets, VO's seals."""
    search_of(out)
    return vk_panel._audit(run, bank, out, start, _cell(row), commit=commit, inputs=_inputs)


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    start = _start(run, dict(START_RUNG), end_sha)
    return vn_panel.pilot_walk(start, out, pilot_rows, lambda r: _audit(run, bank, out, start, r, commit=False)[0],
                               LADDER, START_RUNG)


# ── The verdict ────────────────────────────────────────────────────────────


def clear(arm: dict) -> bool:
    return arm["verdict"] == "CLEAR GAIN"


def on_point(arm: dict) -> bool:
    """Ahead at 256 by its point estimate alone."""
    return arm["verdict"] == "NO CLEAR GAIN" and arm["256"]["point"] > 0


def next_main_line(arms: dict[str, dict], ended: Collection[str] = ()) -> tuple[str, str, list[str]]:
    """(the next main line by the module text's rule, what it rests on, the arms to test on top of it)."""
    ahead = [x for x in arms if clear(arms[x]) or (x in v.ON_POINT and on_point(arms[x]))]
    safe = [x for x in ahead if arms[x]["reported_100"] != "HARM"]
    ok = [x for x in safe if x not in ended]
    gains = [x for x in ok if clear(arms[x])]
    if len(gains) > 1:
        return v.BOTH_CLEAR, "clear gain", []  # the other one is the owner's question (owner_decides)
    if ok:
        line = (gains or ok)[0]
        return line, "clear gain" if gains else "point estimate", [x for x in ok if x != line]
    return CONTROL, ("the arm ahead ended early" if safe else "harm at 100 simulations" if ahead else "no arm ahead"), []


def owner_decides(arms: dict[str, dict], ended: Collection[str] = ()) -> list[str]:
    """The arms whose adoption is the owner's question: one that needs a CLEAR GAIN and is ahead by its point only, or has
    its CLEAR GAIN beside another arm's that leads."""
    line = next_main_line(arms, ended)[0]
    return [x for x in arms if x not in v.ON_POINT and x not in ended and x != line and arms[x]["reported_100"] != "HARM"
            and (clear(arms[x]) or on_point(arms[x]))]


def pooled_h(h: dict) -> dict | None:
    """VP's H - A and VN's own H - M at 256 simulations as one estimate; None when H - A is unread."""
    if h["verdict"] == "UNREAD":
        return None
    here, there = h["256"], v.VN_H
    w = [1 / (x["se"] ** 2 + vk_panel.SNAPSHOT_VARIANCE) for x in (here, there)]
    point, half = (w[0] * here["point"] + w[1] * there["point"]) / sum(w), 1.96 / math.sqrt(sum(w))
    return {"point": point, "interval": [point - half, point + half], "decides": "nothing",
            "of": {"VP H-A": [here["point"], here["se"]], "VN H-M": [there["point"], there["se"]]},
            "vn_decision_sha256": there["decision_sha256"]}


def decision(arms: dict[str, dict], progress: dict, chosen: dict, start: dict) -> dict:
    line, basis, on_top = next_main_line(arms, start["ended"])
    return {"arms": arms, "search": {"name": DECIDES, "overrides": SEARCH}, "openings": list(v.BOOK), "played_at": start["revision"],
            "next_main_line": line, "basis": basis, "test_on_top": on_top, "owner_decides": owner_decides(arms, start["ended"]),
            "clear_gains": [x for x in arms if clear(arms[x])],
            "unread_arms": [x for x in arms if arms[x]["verdict"] == "UNREAD"],
            "ended_arms": {x: {"generation": g, "sealed_before": start["n"][x], "rejected": start["rejected"].get(x)}
                           for x, g in start["ended"].items()},
            "reported": {"progress": progress, "pooled_h": pooled_h(arms["H"])},
            "pilot": chosen, "elapsed": start["elapsed"], "host_losses": start["host_losses"],
            "rule": {"decides": "256 simulations, arm minus A, time-matched from the fork (see each arm's matched)",
                     "origin": start["origin"], "bound": "1.96 * sqrt(SE^2 + 50)",
                     "snapshot_variance": vk_panel.SNAPSHOT_VARIANCE, "match_tolerance": vn_panel.MATCH_TOLERANCE,
                     "min_sealed": v.MIN_SEALED, "on_point": list(v.ON_POINT)}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not the
    pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    read = vn_panel.reader(out, plan(start, rungs), rungs, lambda r: _audit(run, bank, out, start, r, commit=False)[0])
    arms: dict[str, dict] = {}
    for arm, control in CONTRASTS:
        m = start["matched"].get((arm, control))
        if m is None:
            arms[arm] = vn_panel.unread(control, f"line {arm} ended at generation {start['ended'][arm]} with "
                                        f"{start['n'][arm]} sealed generations before it, fewer than {v.MIN_SEALED[arm]}: not a loss", [])
        elif m["cause"] is not None:
            arms[arm] = {**vn_panel.unread(control, m["cause"], []), "matched": m}
        else:
            arms[arm] = {**read(arm, control, m["arm_g"], m["control_g"]), "matched": m}
    progress = read(CONTROL, PARENT_LINE, last(start, CONTROL), fork(start, CONTROL))
    data = decision(arms, progress, chosen, start)
    for x in data["owner_decides"]:
        if on_point(arms[x]):
            print(f"next main line {data['next_main_line']}, basis {data['basis']!r}; {x} is ahead by its point only, "
                  "which the owner decides", file=sys.stderr, flush=True)
    return data


def main() -> int:
    return vn_panel.command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
