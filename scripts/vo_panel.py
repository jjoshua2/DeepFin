"""VO's Stockfish panel after the end seal: F (and any other arm that ran) against M at the same elapsed job time.

VN's panel (scripts/vn_panel.py) for lines that fork at different generations. Same estimator, bound, words, pilot
rule and time rule. It is played twice, each time by both lines with one search, into an ``--out`` directory whose own
name says which (``SEARCHES``): ``fixed``, F's Q scale, decides; ``stock``, the search of every earlier panel, is reported
and decides nothing. Each has its own pilot, rungs, cells and decision file. No execution; the cells are played by the command block in
docs/experiments/2026-12-20-rl-scratch-vo-deeper-collection-second-look.md with ``scripts/bt4_node_odds_match.py`` (each cell
gates itself). CPU only.

    python scripts/vo_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vo_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vo_panel.py times  --run R --bank B --out O --end-sha256 E  # the time match, before any game
    python scripts/vo_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vo_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D
    python scripts/vo_panel.py check  --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VO run's end seal (``E``, the digest ``vo_control.py verify`` was given).

Time match: VN's rule (vn_panel.match_time) on job time counted from generation 375, where the lines first
differed: VN's sealed job times from this run's start record, then this run's. t* is the smaller of the two totals;
on each side the generation whose cumulative time is nearest t* is the last of the four that are read. Those four
must be this run's own generations, else the contrast is unread on time. Lost attempts are in no total, as
registered. What a host loss took without leaving a job record is bounded from the files (vo_checks.unrecorded_losses)
and shown beside every match as ``if_losses_charged``: the generations the same rule would name, and the gap, with
every lost attempt counted as elapsed time (null at the upper bound when a loss names no job). That is reported and
decides nothing.

Deciding contrasts, at 256 simulations, arm minus M pooled over the four blocks with standard error SE (Elo),
bound = 1.96 * sqrt(SE^2 + 50): CLEAR GAIN (point - bound > 0), HARM (point + bound < 0), NO CLEAR GAIN
otherwise; UNREAD when a cell of either side is missing, a validity band is violated, either line ended on its
false-resignation stop, or on time. The 100-simulation words and the plain intervals are reported. The verdict rests
on this run's games alone: no VN score is read.

Also reported, in the deciding panel only: an arm's last four against M's nets of the same numbers (equal generations).

``next_main_line`` is the CLEAR GAIN arm with the largest 256-simulation point. With none, F is taken on its point
estimate: when it reads NO CLEAR GAIN with a point above 0 at 256. An arm that reads HARM at 100 is taken by neither
(UNREAD at 100 is not HARM). Otherwise M. ``basis`` says which.

Pilot (never in the panel): the last generation of each line on chunks 18 and 19 (openings 1800-1999), by VK's rule.
No line of VM, VK or VN played them; earlier runs' pilots and one earlier panel did (the record's Pilot section).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts import vk_panel, vn_panel, vo_checks, vo_search
from scripts.vm_panel import LADDER, START_RUNG, cells_dir
from scripts.vn_checks import fork
from scripts.vn_panel import lines
from scripts.vo_checks import CONTROL

PILOT_CHUNKS = (18, 19)
EVENT = "scratch-vo"


def searches(floor: float, topk: int) -> dict[str, dict]:
    """The two panels, by the name of their output directory: what each changes of the stock player's search, for F at
    ``floor`` and ``topk``. The ``fixed`` one plays F's floor, and F's topk only if F changes it."""
    return {"fixed": {"q_spread_floor": floor, **({"topk": topk} if topk != vo_search.M_TOPK else {})}, "stock": {}}


def deciding(floor: float, topk: int) -> str:
    """The panel that decides: ``fixed``, unless F's floor and topk are both M's, when the two are one search."""
    return "fixed" if floor != vo_search.LEGACY_FLOOR or topk != vo_search.M_TOPK else "stock"


SEARCHES: dict[str, dict] = searches(vo_checks.F_FLOOR, vo_checks.F_TOPK)
DECIDES = deciding(vo_checks.F_FLOOR, vo_checks.F_TOPK)
# A run with carried games (vo_checks.CARRY_GAMES) sets them for every line: each pays its first generation's extra
# plies inside its job time, and that generation's shorter games are trained on by every line alike.
CARRY_RULE = "every line from its first generation in this run; the first generation's extra plies are in its job time"
ON_POINT = ("F",)  # taken on the better point estimate too (the record's consequences); H and L need a CLEAR GAIN


def search_of(out: Path) -> str:
    tm._need(out.name in SEARCHES, f"the panel's output directory must be named one of {sorted(SEARCHES)}")
    return out.name


def last(start: dict, line: str) -> int:
    return fork(start, line) + start["n"][line]


def contrasts(start: dict) -> list[tuple[str, str]]:
    return [(x, CONTROL) for x in start["lines"] if x != CONTROL]


def match_time(start: dict, arm: str, control: str, generation_ns: dict[str, dict]) -> dict:
    """VN's time match on ``generation_ns`` (per line, generation -> job time from the origin)."""
    view = {"base": start["origin"], "n": {x: last(start, x) - start["origin"] for x in (arm, control)},
            "generation_ns": generation_ns}
    out = vn_panel.match_time(view, arm, control)
    early = [f"{x}-{g}" for x, g in ((arm, out["arm_g"]), (control, out["control_g"]))
             if g is not None and g < fork(start, x) + 4]
    if early:
        out["cause"] = (f"the matched four ending at {' and '.join(early)} is not all of this run's generations: needs "
                        "its own registered amendment before it is read")
    return out


def charged(start: dict, bound: str) -> dict[str, dict] | None:
    """The job times with every lost attempt added to its generation: recorded ones at their own time, unrecorded
    ones at ``bound`` (at_least_ns or at_most_ns). None at the upper bound when a loss names no job: any line may have
    lost it, at any generation, so there is no one choice to show (at the lower bound it took nothing from a line)."""
    losses = [x for p in start["parent"]["lines"].values() for x in p["history_unrecorded"]] + start["host_losses"]
    if bound == "at_most_ns" and any(x["label"] == vo_checks.UNKNOWN for x in losses):
        return None
    out = {line: dict(ns) for line, ns in start["generation_ns"].items()}
    for line, ns in out.items():
        p = start["parent"]["lines"][line]
        unrecorded = [(x["generation"], x[bound]) for x in (*p["history_unrecorded"], *start["host_losses"])
                      if x["line"] == line]
        for g, lost in (*unrecorded, *p["history_lost_ns"], *start["lost_ns"][line].items()):
            if ns.get(g) is not None:
                ns[g] += lost
    return out


def with_matches(start: dict, pairs: list[tuple[str, str]] | None = None) -> dict:
    """``start`` with the time match of every contrast between two lines the run did not stop (``matched``), each
    with the same rule's choice if every lost attempt had been charged. ``pairs``: a later run's contrasts."""
    live = lines(start)
    matched = {}
    for a, c in pairs or contrasts(start):
        if a in live and c in live:
            m = match_time(start, a, c, start["generation_ns"])
            m["if_losses_charged"] = {
                b: None if (ns := charged(start, b)) is None else {
                    k: v for k, v in match_time(start, a, c, ns).items()
                    if k in ("arm_g", "control_g", "gap", "arm_total_ns", "control_total_ns")}
                for b in ("at_least_ns", "at_most_ns")}
            matched[a, c] = m
    return dict(start, matched=matched)


times = vn_panel.times


def needed(start: dict, search: str) -> list[tuple[str, int]]:
    """Every four generations a contrast reads, as (line, the last of the four), each once. A contrast unread on
    time needs no cells. The deciding panel also holds the equal-generation reading of an arm that shares M's fork."""
    read = {k: m for k, m in start["matched"].items() if m["cause"] is None}
    out = [x for (arm, control), m in read.items() for x in ((control, m["control_g"]), (arm, m["arm_g"]))]
    out += [(x, g) for arm, control in read if (g := equal(start, arm, search)) for x in (control, arm)]
    return list(dict.fromkeys(out))


def equal(start: dict, arm: str, search: str) -> int | None:
    """The last of the four generations ``arm`` is read at for equal generations: None when M has no such nets."""
    return last(start, arm) if search == DECIDES and fork(start, arm) == fork(start, CONTROL) else None


def plan(start: dict, rungs: dict[str, str], search: str = DECIDES) -> list[dict]:
    """The panel cells in VN's fixed order: block, depth, chunk, then every needed four's generation of that block."""
    fours = needed(start, search)
    return [vn_panel._row(rungs[str(s)], line, g - 3 + j, s, chunk)
            for j, block in enumerate(tm.BLOCKS) for s in tm.DEPTHS for chunk in block for line, g in fours]


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last generation of every line at ``rung`` on the pilot chunks."""
    return [{"label": f"pilot_{rung}_{line}-{last(start, line)}_s{s}_c{chunk}", "line": line,
             "generation": last(start, line), "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in PILOT_CHUNKS for line in lines(start)]


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the stopped lines, the host losses,
    each line's job times from the origin and the time matches."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2 and vo_checks.registered(start), "tablebases or lines")
    end = tm._json(run / "end.json")
    tm._need(CONTROL not in end["stopped"] and set(end["stopped"]) <= set(start["lines"]), "stopped lines")
    return with_matches(dict(start, rungs=rungs, stopped=end["stopped"], host_losses=end["host_losses"],
                             elapsed=vo_checks.elapsed(start, end["jobs"], end["host_losses"]),
                             generation_ns=vo_checks.job_times(start, end["jobs"]),
                             lost_ns={x: vo_checks.lost_ns(end["jobs"], x) for x in start["lines"]}))


def _of_line(start: dict, row: dict) -> dict:
    """``start`` as VK's cell audit reads it: the producer's first generation is the row's own line's."""
    return {**start, "base": fork(start, row["line"])}


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = vk_panel._inputs(run, bank, _of_line(start, row), row)
    search = search_of(out)
    return tm.match_argv(bank, cells_dir(out, row), {**row, "gumbel": SEARCHES[search]}, model, digest, start["syzygy"],
                         f"{EVENT}-{search}")


def _audit(run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool) -> tuple[dict, dict]:
    """VK's audit of one cell, which here also requires the search of the panel the cell lies in."""
    return vk_panel._audit(run, bank, out, _of_line(start, row), {**row, "gumbel": SEARCHES[search_of(out)]}, commit=commit)


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    start = _start(run, dict(START_RUNG), end_sha)
    return vn_panel.pilot_walk(start, out, pilot_rows, lambda r: _audit(run, bank, out, start, r, commit=False)[0])


# ── The verdict ────────────────────────────────────────────────────────────


def next_main_line(arms: dict[str, dict]) -> tuple[str, str]:
    """The next main line by the registered rule (the module's text), and what it rests on."""
    harmed = False
    for basis, ahead in (("clear gain", [x for x in arms if arms[x]["verdict"] == "CLEAR GAIN"]),
                         ("point estimate", [x for x in arms if x in ON_POINT and arms[x]["verdict"] == "NO CLEAR GAIN"
                                             and arms[x]["256"]["point"] > 0])):
        ok = [x for x in ahead if arms[x]["reported_100"] != "HARM"]
        if ok:
            return max(ok, key=lambda x: arms[x]["256"]["point"]), basis
        harmed = harmed or bool(ahead)
    return CONTROL, "harm at 100 simulations" if harmed else "no arm ahead"


def decision(arms: dict[str, dict], equal_generations: dict[str, dict], chosen: dict, start: dict, search: str) -> dict:
    gains = [x for x in arms if arms[x]["verdict"] == "CLEAR GAIN"]
    line, basis = next_main_line(arms) if search == DECIDES else (None, f"reported: the {DECIDES} panel decides")
    return {"arms": arms, "search": {"name": search, "overrides": SEARCHES[search]}, "next_main_line": line, "basis": basis,
            "equal_generations": equal_generations, "clear_gains": gains,
            "combine": gains if len(gains) > 1 else [],  # a line with both changes is a later registration
            "unread_arms": [x for x in arms if arms[x]["verdict"] == "UNREAD"],
            "pilot": chosen, "elapsed": start["elapsed"], "host_losses": start["host_losses"],
            "rule": {"decides": "256 simulations, arm minus M, time-matched from the origin (see each arm's matched)",
                     "origin": start["origin"], "bound": "1.96 * sqrt(SE^2 + 50)",
                     "snapshot_variance": vk_panel.SNAPSHOT_VARIANCE, "match_tolerance": vn_panel.MATCH_TOLERANCE,
                     **({"carry_games": CARRY_RULE} if start.get("carry_games") else {})}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not
    the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    search = search_of(out)
    read = vn_panel.reader(out, plan(start, rungs, search), rungs, lambda r: _audit(run, bank, out, start, r, commit=False)[0])
    arms: dict[str, dict] = {}
    equal_generations: dict[str, dict] = {}
    for arm, control in contrasts(start):
        m = start["matched"].get((arm, control))
        if m is None:  # M's stop ends the run, so the stopped line is the arm
            arms[arm] = vn_panel.unread(control, f"line {arm} ended by its false-resignation stop", [])
        elif m["cause"] is not None:
            arms[arm] = {**vn_panel.unread(control, m["cause"], []), "matched": m}
        else:
            arms[arm] = {**read(arm, control, m["arm_g"], m["control_g"]), "matched": m}
            if g := equal(start, arm, search):
                equal_generations[arm] = read(arm, control, g, g)
    return decision(arms, equal_generations, chosen, start, search)


def main() -> int:
    return vn_panel.command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
