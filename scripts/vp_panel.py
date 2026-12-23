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

A later run (scripts/run_panel.py) shares this code. Its functions take ``this``, the run's own names in place of this module's.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts import vk_panel, vn_panel, vo_checks, vo_panel, vp_checks
from scripts import vp_values as v
from scripts.vm_panel import cells_dir
from scripts.vn_checks import fork, seam
from scripts.vn_panel import lines
from scripts.vp_checks import CONTROL

LADDER: dict[str, list[str]] = {s: list(v.LADDER) for s in ("100", "256")}
START_RUNG = dict(v.START_RUNG)
EVENT = "scratch-vp"
DECIDES = "fixed"
PARENT_LINE = vp_checks.PARENT_LINE
SEARCH = {"q_spread_floor": v.RUN_COLLECT["q_spread_floor"]}  # the player's change of the stock search, in every cell
CONTRASTS = [(x, CONTROL) for x in vp_checks.LINES if x != CONTROL]
BOOK, PILOT_CHUNKS, MIN_SEALED, ON_POINT = v.BOOK, v.PILOT_CHUNKS, v.MIN_SEALED, v.ON_POINT
ORDER = (v.BOTH_CLEAR, *(x for x, _ in CONTRASTS if x != v.BOTH_CLEAR))  # which of two CLEAR GAINs leads
CHECKS = vp_checks
SHARES_GPU = False  # VP's cells have the card to themselves; the runner at its pin does not know the flag for a shared one
VP: Any = sys.modules[__name__]  # the names that a function of this module reads, unless it is given another run's


def search_of(out: Path) -> str:
    tm._need(out.name == DECIDES, f"the panel's output directory must be named {DECIDES}")
    return out.name


last = vo_panel.last
times = vo_panel.times


def _start(run: Path, rungs: dict[str, str], end_sha: str, this: Any = VP) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the job times and the time matches. ``n``
    becomes each line's count of the generations that are read, which in a line that ended early are those before the one
    that ended it (rejected, or sealed and the cause of a stop); ``ended`` holds every such line, and ``stopped`` those of
    them that have too few to be read."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in this.LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2 and this.CHECKS.registered(start), "tablebases or lines")
    end = tm._json(run / "end.json")
    ended = end["stopped"]
    tm._need(this.CONTROL not in ended and set(ended) <= set(start["lines"]), "stopped lines")
    sealed = {x: len(end["generations"][x]) for x in start["lines"]}
    tm._need(all(sealed[x] == start["n"][x] for x in start["lines"] if x not in ended)
             and all(sealed[x] == g - fork(start, x) - int(x in end["rejected"]) for x, g in ended.items()),
             "sealed generations")
    readable = {x: ended[x] - fork(start, x) - 1 if x in ended else sealed[x] for x in start["lines"]}
    few = {x: g for x, g in ended.items() if readable[x] < this.MIN_SEALED[x]}
    out = vo_panel.with_matches(
        dict(start, rungs=rungs, n=readable, stopped=few, ended=ended, rejected=end["rejected"], host_losses=end["host_losses"],
             elapsed=vp_checks.elapsed(start, end["jobs"], end["host_losses"]),
             generation_ns=vo_checks.job_times(start, end["jobs"]),
             lost_ns={x: vo_checks.lost_ns(end["jobs"], x) for x in start["lines"]}), this.CONTRASTS)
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


def needed(start: dict, this: Any = VP) -> list[tuple[str, int]]:
    """Every four generations a reading needs, as (line, the last of the four), each once: the contrasts', then the
    progress reading's (A's last four and its fork's)."""
    out = [x for (arm, control), m in start["matched"].items() if m["cause"] is None
           for x in ((control, m["control_g"]), (arm, m["arm_g"]))]
    return list(dict.fromkeys([*out, (this.CONTROL, last(start, this.CONTROL)), (this.PARENT_LINE, fork(start, this.CONTROL))]))


def plan(start: dict, rungs: dict[str, str], search: str = DECIDES, this: Any = VP) -> list[dict]:
    """The panel cells in VN's fixed order: block, depth, chunk, then every needed four's generation of that block."""
    tm._need(search == DECIDES, "one panel")
    fours = needed(start, this)
    return [vn_panel._row(rungs[str(s)], line, g - 3 + j, s, chunk)
            for j, block in enumerate(tm.BLOCKS) for s in tm.DEPTHS for chunk in block for line, g in fours]


def pilot_rows(start: dict, s: str, rung: str, this: Any = VP) -> list[dict]:
    """One pilot step: the last generation read of A and of every arm that is not already UNREAD, at ``rung`` on the pilot
    chunks."""
    read = [x for x in lines(start) if x == this.CONTROL or start["matched"][x, this.CONTROL]["cause"] is None]
    return [{"label": f"pilot_{rung}_{line}-{last(start, line)}_s{s}_c{chunk}", "line": line,
             "generation": last(start, line), "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in this.PILOT_CHUNKS for line in read]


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


def _inputs(run: Path, bank: Path, start: dict, row: dict, this: Any = VP) -> tuple[Path, str, Path, str]:
    """(net, its digest, its manifest, the PyTorch build of the match) of a cell. A net of the fork's four is the parent run's
    (VO's): its producer is that run's revision and its files are the sealed run's, bound by the end seal in this run's start
    record."""
    line = this.PARENT_LINE
    if row["line"] != line:
        home, view = _made_by(run, start, row["line"], row["generation"])
        return vk_panel._inputs(home, bank, view, row)
    p, g = start["parent"], row["generation"]
    parent = Path(p["run"])
    tm._need(tm._sha(parent / "end.json") == p["end_sha256"], "parent end seal")
    seals = {r["generation"]: r["seal"] for r in tm._json(parent / "end.json")["generations"][line]}
    home, view = _made_by(parent, {**tm._json(parent / "start.json"), "revision": p["revision"]}, line, g)  # VP lies in two directories
    receipt = home / line / f"loop/gen_{g:04d}/phase.json"
    model, digest, manifest, _ = vk_panel._inputs(home, bank, {k: view[k] for k in ("revision", "base")}, row)
    tm._need(tm._sha(receipt) == seals[g] and tm._json(receipt)["train_sha"] == tm._sha(manifest), "parent generation seal")
    own = run / this.CONTROL / f"loop/gen_{fork(start, this.CONTROL) + 1:04d}/train/manifest.json"
    return model, digest, manifest, tm._json(own)["runtime"]["torch"]


def _cell(row: dict, this: Any = VP) -> dict:
    return {**row, "gumbel": this.SEARCH, "book": this.BOOK}


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict, this: Any = VP) -> list[str]:
    cell = this._cell(row)
    model, digest, _, _ = this._inputs(run, bank, start, cell)
    args = tm.match_argv(bank, cells_dir(out, row), cell, model, digest, start["syzygy"], f"{this.EVENT}-{search_of(out)}")
    return [*args, "--share-gpu"] if this.SHARES_GPU else args


def _audit(run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool, this: Any = VP) -> tuple[dict, dict]:
    """VK's audit of one cell, which here also requires this panel's search, openings and, for the fork's nets, the parent run's seals."""
    search_of(out)
    return vk_panel._audit(run, bank, out, start, this._cell(row), commit=commit, inputs=this._inputs)


def find(start: dict, label: str, this: Any = VP) -> dict:
    rows = this.plan(start, start["rungs"]) + [r for s in this.LADDER for rung in this.LADDER[s] for r in this.pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str, this: Any = VP) -> dict:
    start = this._start(run, dict(this.START_RUNG), end_sha)
    return vn_panel.pilot_walk(start, out, this.pilot_rows, lambda r: this._audit(run, bank, out, start, r, commit=False)[0],
                               this.LADDER, this.START_RUNG)


# ── The verdict ────────────────────────────────────────────────────────────


def clear(arm: dict) -> bool:
    return arm["verdict"] == "CLEAR GAIN"


def on_point(arm: dict) -> bool:
    """Ahead at 256 by its point estimate alone."""
    return arm["verdict"] == "NO CLEAR GAIN" and arm["256"]["point"] > 0


def next_main_line(arms: dict[str, dict], ended: Collection[str] = (), this: Any = VP) -> tuple[str, str, list[str]]:
    """(the next main line by the module text's rule, what it rests on, the arms to test on top of it)."""
    ahead = [x for x in this.ORDER if x in arms and (clear(arms[x]) or (x in this.ON_POINT and on_point(arms[x])))]
    safe = [x for x in ahead if arms[x]["reported_100"] != "HARM"]
    ok = [x for x in safe if x not in ended]
    gains = [x for x in ok if clear(arms[x])]
    if ok:  # a second CLEAR GAIN of an arm that needs one is the owner's question (owner_decides)
        line = (gains or ok)[0]
        return line, "clear gain" if gains else "point estimate", [x for x in ok if x != line and x in this.ON_POINT]
    return this.CONTROL, ("the arm ahead ended early" if safe else "harm at 100 simulations" if ahead else "no arm ahead"), []


def owner_decides(arms: dict[str, dict], ended: Collection[str] = (), this: Any = VP) -> list[str]:
    """The arms whose adoption is the owner's question: one that needs a CLEAR GAIN and is ahead by its point only, or has
    its CLEAR GAIN beside another arm's that leads."""
    line = next_main_line(arms, ended, this)[0]
    return [x for x in arms if x not in this.ON_POINT and x not in ended and x != line and arms[x]["reported_100"] != "HARM"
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


def also_reported(arms: dict[str, dict]) -> dict:
    """What VP's decision reports beside the progress reading."""
    return {"pooled_h": pooled_h(arms["H"])}


def decision(arms: dict[str, dict], progress: dict, chosen: dict, start: dict, this: Any = VP) -> dict:
    line, basis, on_top = next_main_line(arms, start["ended"], this)
    return {"arms": arms, "search": {"name": DECIDES, "overrides": this.SEARCH}, "openings": list(this.BOOK), "played_at": start["revision"],
            "next_main_line": line, "basis": basis, "test_on_top": on_top, "owner_decides": owner_decides(arms, start["ended"], this),
            "clear_gains": [x for x in arms if clear(arms[x])],
            "unread_arms": [x for x in arms if arms[x]["verdict"] == "UNREAD"],
            "ended_arms": {x: {"generation": g, "sealed_before": start["n"][x], "rejected": start["rejected"].get(x)}
                           for x, g in start["ended"].items()},
            "reported": {"progress": progress, **this.also_reported(arms)},
            "pilot": chosen, "elapsed": start["elapsed"], "host_losses": start["host_losses"],
            "rule": {"decides": f"256 simulations, arm minus {this.CONTROL}, time-matched from the fork (see each arm's matched)",
                     "origin": start["origin"], "bound": "1.96 * sqrt(SE^2 + 50)",
                     "snapshot_variance": vk_panel.SNAPSHOT_VARIANCE, "match_tolerance": vn_panel.MATCH_TOLERANCE,
                     "min_sealed": this.MIN_SEALED, "on_point": list(this.ON_POINT)}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str, this: Any = VP) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not the
    pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = this._start(run, rungs, end_sha)
    chosen = this.pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    read = vn_panel.reader(out, this.plan(start, rungs), rungs, lambda r: this._audit(run, bank, out, start, r, commit=False)[0])
    arms: dict[str, dict] = {}
    for arm, control in this.CONTRASTS:
        m = start["matched"].get((arm, control))
        if m is None:
            arms[arm] = vn_panel.unread(control, f"line {arm} ended at generation {start['ended'][arm]} with "
                                        f"{start['n'][arm]} sealed generations before it, fewer than {this.MIN_SEALED[arm]}: not a loss", [])
        elif m["cause"] is not None:
            arms[arm] = {**vn_panel.unread(control, m["cause"], []), "matched": m}
        else:
            arms[arm] = {**read(arm, control, m["arm_g"], m["control_g"]), "matched": m}
    progress = read(this.CONTROL, this.PARENT_LINE, last(start, this.CONTROL), fork(start, this.CONTROL))
    data = this.decision(arms, progress, chosen, start)
    for x in data["owner_decides"]:
        if on_point(arms[x]):
            print(f"next main line {data['next_main_line']}, basis {data['basis']!r}; {x} is ahead by its point only, "
                  "which the owner decides", file=sys.stderr, flush=True)
    return data


def main() -> int:
    return vn_panel.command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
