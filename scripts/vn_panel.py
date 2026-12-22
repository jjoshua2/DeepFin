"""VN's Stockfish panel after the end seal: every arm read against its control at the same elapsed job time.

VK's panel (scripts/vk_panel.py) for VN's lines and contrasts. Builds match arguments, picks the rungs from a
held-out pilot, audits the producer's files and writes the decision. No execution; the cells are played by the
command block in docs/experiments/2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md with
``scripts/bt4_node_odds_match.py`` (each cell gates itself). CPU only.

    python scripts/vn_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vn_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vn_panel.py times  --run R --bank B --out O --end-sha256 E  # the time match, before any game
    python scripts/vn_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vn_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D
    python scripts/vn_panel.py check  --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VN run's end seal (``E``, the digest ``vn_control.py verify`` was given).

Time match (every deciding contrast, the same rule for every arm): t* is the smaller of the two lines' total
elapsed job times over their sealed generations. On each side g is the generation, among base + 4 .. the line's
last, whose cumulative elapsed job time is nearest t* (a tie goes to the later generation). The line whose total
is t* is read at its last four generations; the slower line is cut back to the same elapsed time. The arm's
generations g - 3 .. g are read against the control's g - 3 .. g, block for block. The choice is a function of the
sealed end record only; both totals, both g and the remaining gap are in the decision. UNREAD on time only when a
sealed job's time is unknown, or when the two cumulative times still differ by more than MATCH_TOLERANCE of t*.
``times`` prints it and exits 1 when a contrast is unread on time: that is known from the end seal, and an amendment
for it must be registered before the pilot, while no score exists.

Panel: a reading is four generations of a line, block j (0-3) holding generation g - 3 + j on VM's block-j chunks,
100 book openings (200 games) per cell, chunks 0-15, at 100 and 256 simulations: 32 cells. The plan is the union
of the cells every reading needs, each listed once: each contrast's two time-matched fours, and the
equal-generation readings' (an arm's last four against its control's nets at the same generation numbers). A line
ended by its false-resignation stop has no cells.

Deciding contrasts, at 256 simulations, arm minus control pooled over the four blocks with standard error SE
(Elo), bound = 1.96 * sqrt(SE^2 + 50): W - M (the repeat), T - C, H - C, P - W, where C is W when it runs and M
otherwise. CLEAR GAIN (point - bound > 0), HARM (point + bound < 0), NO CLEAR GAIN otherwise; UNREAD when a cell
of either side is missing, a validity band is violated, either line ended on its stop, or on time (above).
Reported, deciding nothing: the 100-simulation words, the plain intervals, every arm against its control at equal
generations, and T, H, P against M when W runs (time-matched too).

``next_main_line``: the gain of VK's line W is established when W - M reads CLEAR GAIN again (or no W runs). A
candidate is T, H or P reading CLEAR GAIN against its control; when W is not established it must also read CLEAR
GAIN against M. The candidate with the largest 256-simulation point (all are against C) is the next main line;
with none it is C when established and M otherwise. Two gaining levers are listed in ``combine``: a line that
carries both is a later registration.

Pilot (held out, never in the panel): the last generation of each line on chunks 22 and 23 (openings 2200-2399),
by VK's rule over every line's score.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts import vk_panel, vn_checks
from scripts.vk_panel import _numbers, next_rung, word
from scripts.vm_checks import same_decision
from scripts.vm_panel import LADDER, START_RUNG, cells_dir, missing_cells, write_decision
from scripts.vn_checks import CONTROL, elapsed_by_line, generation_ns

PILOT_CHUNKS = (22, 23)  # the last pair no pilot has used: 0-15 panel, 16-17 VM, 18-19 VM2, 20-21 VK
EVENT = "scratch-vn"
CANDIDATES = ("T", "H", "P")  # the lines that can become the next main line, in tie order
# The largest remaining time gap between the two sides of a contrast, as a share of t*. The gap that arises
# normally is at most half of the slower line's generation at t*: about 4% for a 13-generation H, 2% for the others.
MATCH_TOLERANCE = 0.10


def lines(start: dict) -> tuple[str, ...]:
    """The lines with a full set of generations: every line the run did not stop."""
    return tuple(x for x in start["lines"] if x not in start.get("stopped", {}))


def control_line(start: dict) -> str:
    """C: the line T and H fork from and are read against."""
    return "W" if "W" in start["lines"] else CONTROL


def last(start: dict, line: str) -> int:
    return start["base"] + start["n"][line]


def _row(rung: str, line: str, g: int, s: int, chunk: int) -> dict:
    return {"label": f"{rung}_{line}-{g}_s{s}_c{chunk}", "line": line, "generation": g, "sims": s, "rung": rung,
            "chunk": chunk}


def contrasts(start: dict) -> list[tuple[str, str]]:
    """Every (arm, control) this roster reads: each arm against its own control, then, when W runs, the candidates
    against M (reported; deciding only when W's gain did not repeat)."""
    roster = list(start["lines"])
    own = [(x, vn_checks.control_of(x, roster)) for x in roster if x != CONTROL]
    return own + ([(x, CONTROL) for x in roster if x in CANDIDATES] if "W" in roster else [])


def match_time(start: dict, arm: str, control: str) -> dict:
    """The two generations at which ``arm`` and ``control`` had used the same elapsed job time (see the module
    text), from ``start["generation_ns"]``. ``cause`` says why the contrast is unread on time, or is None."""
    base = start["base"]
    per = {x: [start["generation_ns"][x].get(g) for g in range(base + 1, last(start, x) + 1)] for x in (arm, control)}
    total = {x: None if None in ns else sum(ns) for x, ns in per.items()}
    out: dict = {"arm_total_ns": total[arm], "control_total_ns": total[control], "t_ns": None, "arm_g": None,
                 "control_g": None, "arm_ns": None, "control_ns": None, "gap": None, "cause": None}
    unknown = [x for x in (arm, control) if total[x] is None]
    if unknown:
        return {**out, "cause": f"elapsed job time of line {' and '.join(unknown)} unknown (a recovered job without a "
                                "start time)"}
    t = min(x for x in total.values() if x is not None)
    for side, line in (("arm", arm), ("control", control)):
        cum = dict(enumerate(itertools.accumulate(per[line]), base + 1))
        g = min(range(base + 4, last(start, line) + 1), key=lambda x, cum=cum: (abs(cum[x] - t), -x))
        out.update({f"{side}_g": g, f"{side}_ns": cum[g]})
    difference = out["arm_ns"] - out["control_ns"]
    out.update(t_ns=t, gap=difference / t)
    if abs(difference) > MATCH_TOLERANCE * t:
        out["cause"] = (f"no generations of {arm} and {control} end within {MATCH_TOLERANCE:.0%} of the same elapsed "
                        f"job time (nearest: {out['gap']:+.1%}): needs its own registered amendment before it is read")
    return out


def with_matches(start: dict) -> dict:
    """``start`` with the time match of every contrast between two lines the run did not stop (``matched``)."""
    live = lines(start)
    return dict(start, matched={(a, c): match_time(start, a, c) for a, c in contrasts(start) if a in live and c in live})


def times(start: dict) -> dict:
    """The ``times`` action's output: every contrast's time match."""
    return {f"{arm}-{control}": m for (arm, control), m in start["matched"].items()}


def needed(start: dict) -> list[tuple[str, int]]:
    """Every four generations any reading needs, as (line, the last of the four), each once and in a fixed order:
    the equal-generation readings (an arm's last four, and its control's nets at the same numbers), then the
    time-matched ones. A contrast unread on time needs no time-matched cells."""
    live, roster = lines(start), list(start["lines"])
    if "H" in live:
        tm._need(vn_checks.valid_n_h(start["n"]["H"]), "H's generation count")
    out: list[tuple[str, int]] = []
    for arm in (x for x in roster if x != CONTROL):
        control = vn_checks.control_of(arm, roster)
        if arm in live and control in live:
            out += [(control, last(start, arm)), (arm, last(start, arm))]
    for (arm, control), m in start["matched"].items():
        if m["cause"] is None:
            out += [(control, m["control_g"]), (arm, m["arm_g"])]
    return list(dict.fromkeys(out))


def plan(start: dict, rungs: dict[str, str]) -> list[dict]:
    """The panel cells in their fixed order: block, depth, chunk, then every needed four's generation of that
    block. Two different fours of one line never share a cell: they hold different generations in each block."""
    fours = needed(start)
    return [_row(rungs[str(s)], line, g - 3 + j, s, chunk)
            for j, block in enumerate(tm.BLOCKS) for s in tm.DEPTHS for chunk in block for line, g in fours]


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last generation of every line at ``rung`` on the held-out chunks."""
    return [{"label": f"pilot_{rung}_{line}-{last(start, line)}_s{s}_c{chunk}", "line": line,
             "generation": last(start, line), "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in PILOT_CHUNKS for line in lines(start)]


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the stopped lines, each line's
    elapsed job time and the time matches."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2 and vn_checks.registered(start), "tablebases or lines")
    end = tm._json(run / "end.json")
    tm._need(CONTROL not in end["stopped"] and set(end["stopped"]) <= set(start["lines"]), "stopped lines")
    return with_matches(dict(start, rungs=rungs, stopped=end["stopped"],
                             elapsed=elapsed_by_line(end["jobs"], start["lines"]),
                             generation_ns={x: generation_ns(end["jobs"], x) for x in start["lines"]}))


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = vk_panel._inputs(run, bank, start, row)
    return tm.match_argv(bank, cells_dir(out, row), {**row, "gumbel": tm.STOCK}, model, digest, start["syzygy"], EVENT)


_audit = vk_panel._audit  # the cell audit and seal are VK's, unchanged (they read the row's own line and generation)


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    """VK's pilot walk over this run's lines: read every sealed pilot cell, then apply the pilot rule per depth."""
    start = _start(run, dict(START_RUNG), end_sha)
    return pilot_walk(start, out, pilot_rows, lambda r: _audit(run, bank, out, start, r, commit=False)[0])


def pilot_walk(start: dict, out: Path, rows_of: Callable[[dict, str, str], list[dict]],
               scores_of: Callable[[dict], dict], ladder: dict[str, list[str]] | None = None,
               first: dict[str, str] | None = None) -> dict:
    """The pilot rule over ``start``'s lines: ``rows_of(start, depth, rung)`` names one step's cells and
    ``scores_of(row)`` reads one sealed cell. ``ladder``, ``first``: a later run's own rungs and start rungs."""
    ladder, first = ladder or LADDER, first or START_RUNG
    result = {}
    for s in ("100", "256"):
        tried: dict[str, dict[str, float]] = {}
        partial: set[str] = set()
        for rung in ladder[s]:
            rows = rows_of(start, s, rung)
            sealed = [(cells_dir(out, r) / r["label"] / "DONE").exists() for r in rows]
            if not any(sealed):
                continue
            if not all(sealed):
                partial.add(rung)
                continue
            per: dict[str, list[float]] = {x: [] for x in lines(start)}
            for r in rows:
                per[r["line"]].extend(scores_of(r).values())
            tried[rung] = {x: statistics.mean(v) for x, v in per.items()}
        order: dict[str, dict[str, float]] = {}
        step: dict = {"next": first[s]}
        while "next" in step and step["next"] in tried:
            order[step["next"]] = tried[step["next"]]
            step = next_rung(s, order, ladder[s], first[s])
        tm._need(set(order) == set(tried) and partial <= {step.get("next")}, "pilot rungs off the registered walk")
        result[s] = {**step, "scores": order}
    return result


# ── The verdict ────────────────────────────────────────────────────────────


def contrast(arm: str, control: str, panel: dict, rungs: dict[str, str]) -> dict:
    """One arm against one control over sealed panel scores (``panel[sims, line]``: opening id -> pair score)."""
    read = tm._readout({k: v for k, v in panel.items() if k[1] in (arm, control)}, rungs, (arm, control))
    del read["word"]  # VTP's two-depth word; the verdict here is the 256-simulation word below
    d256, d100 = read["depths"]["256"], read["depths"]["100"]
    causes = [] if d256["readable"] else ["validity band at 256 simulations"]
    return {"control": control, "verdict": "UNREAD" if causes else word(d256), "unread": causes,
            "reported_100": word(d100), "256": _numbers(d256), "100": _numbers(d100), "readout": read}


def unread(control: str, cause: str, missing: list[str]) -> dict:
    return {"control": control, "verdict": "UNREAD", "unread": [cause], "reported_100": "UNREAD", "missing": missing}


def _gain(a: dict | None) -> bool:
    return a is not None and a["verdict"] == "CLEAR GAIN"


def established(arms: dict[str, dict], roster: list[str]) -> bool | None:
    """Whether the gain of VK's line W repeated: W - M reads CLEAR GAIN again. None when no W runs."""
    return None if "W" not in roster else _gain(arms.get("W"))


def candidates(arms: dict[str, dict], roster: list[str]) -> list[str]:
    """T, H, P reading CLEAR GAIN against their control; on a W that did not repeat, also against M."""
    ok = [x for x in CANDIDATES if x in roster and _gain(arms.get(x))]
    if established(arms, roster) is False:
        ok = [x for x in ok if _gain(arms[x].get("vs_m"))]
    return ok


def next_main_line(arms: dict[str, dict], roster: list[str]) -> str:
    """The candidate with the largest 256-simulation point against C (ties in the order T, H, P); with no
    candidate, C when W's gain is established (or no W runs) and M when it is not."""
    ok = candidates(arms, roster)
    if ok:
        return max(ok, key=lambda x: arms[x]["256"]["point"])
    return CONTROL if established(arms, roster) is not True else "W"


def decision(arms: dict[str, dict], reported: dict, roster: list[str], chosen: dict, elapsed: dict[str, dict]) -> dict:
    ok = candidates(arms, roster)
    return {"arms": arms, "reported": reported, "next_main_line": next_main_line(arms, roster),
            "w_established": established(arms, roster),
            "clear_gains": [x for x in roster if x != CONTROL and _gain(arms.get(x))],
            # More than one lever gained: a line that carries them together is a later registration.
            "combine": ok if len(ok) > 1 else [],
            "unread_arms": [x for x in roster if x != CONTROL and arms[x]["verdict"] == "UNREAD"],
            "pilot": chosen, "elapsed": elapsed,
            "rule": {"decides": "256 simulations, arm minus its control, time-matched (see each arm's matched)",
                     "bound": "1.96 * sqrt(SE^2 + 50)", "snapshot_variance": vk_panel.SNAPSHOT_VARIANCE,
                     "match_tolerance": MATCH_TOLERANCE}}


def reader(out: Path, rows: list[dict], rungs: dict[str, str],
           scores_of: Callable[[dict], dict]) -> Callable[[str, str, int, int], dict]:
    """Read every sealed cell of the plan ``rows`` and return the reading of one contrast over them."""
    missing = set(missing_cells(out, rows))
    scores = {r["label"]: scores_of(r) for r in rows if r["label"] not in missing}

    def side(line: str, g: int) -> tuple[dict, list[str]]:
        """Panel scores of ``line``'s generations g - 3 .. g, generation g - 3 + j on block j's chunks (one net can
        sit in two readings on different blocks); and the labels of their missing cells."""
        mine = [r for r in rows if r["line"] == line
                and any(r["generation"] == g - 3 + j and r["chunk"] in block for j, block in enumerate(tm.BLOCKS))]
        part: dict = {(s, line): {} for s in tm.DEPTHS}
        for r in mine:
            part[r["sims"], line].update(scores.get(r["label"], {}))
        return part, [r["label"] for r in mine if r["label"] in missing]

    def read(arm: str, control: str, arm_g: int, control_g: int) -> dict:
        """``arm``'s four generations ending at ``arm_g`` against ``control``'s four ending at ``control_g``."""
        a, lost_a = side(arm, arm_g)
        b, lost_b = side(control, control_g)
        out_ = (unread(control, "missing cells (never played, refused, or dead)", lost_a + lost_b) if lost_a or lost_b
                else contrast(arm, control, {**a, **b}, rungs))
        return {**out_, "generations": {x: [g - 3 + j for j in range(4)] for x, g in ((arm, arm_g), (control, control_g))}}

    return read


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not
    the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    roster, stopped = list(start["lines"]), start["stopped"]
    read = reader(out, plan(start, rungs), rungs, lambda r: _audit(run, bank, out, start, r, commit=False)[0])

    def stop_of(arm: str, control: str) -> dict | None:
        for line in (arm, control):
            if line in stopped:
                return unread(control, f"line {line} ended by its false-resignation stop", [])
        return None

    def read_matched(arm: str, control: str) -> dict:
        """The contrast at equal elapsed job time: the rule of every deciding reading."""
        dead = stop_of(arm, control)
        if dead is not None:
            return dead
        m = start["matched"][arm, control]
        if m["cause"] is not None:
            return {**unread(control, m["cause"], []), "matched": m}
        return {**read(arm, control, m["arm_g"], m["control_g"]), "matched": m}

    def read_equal(arm: str, control: str) -> dict:
        """The contrast at equal generations: the arm's last four against the control's nets of the same numbers."""
        return stop_of(arm, control) or read(arm, control, last(start, arm), last(start, arm))

    arms: dict[str, dict] = {}
    equal: dict[str, dict] = {}
    for arm in (x for x in roster if x != CONTROL):
        control = vn_checks.control_of(arm, roster)
        arms[arm], equal[arm] = read_matched(arm, control), read_equal(arm, control)
        if arm in CANDIDATES and "W" in roster:
            # Reported; deciding only when W's gain did not repeat (see next_main_line).
            arms[arm]["vs_m"] = read_matched(arm, CONTROL)
    return decision(arms, {"equal_generations": equal}, roster, chosen, start["elapsed"])


def command(this: Any) -> int:
    """Every action of this module's text, for the panel module ``this`` (VN's own, or scripts/vo_panel.py)."""
    p = argparse.ArgumentParser(description=this.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("times", "argv", "seal", "pilot", "decide", "check"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--end-sha256", required=True)
    p.add_argument("--label")
    p.add_argument("--rungs", type=json.loads, default=dict(this.START_RUNG))
    p.add_argument("--decision-out", type=Path, help="decide: write the decision here (exit 1 when an arm is UNREAD)")
    a = p.parse_args()
    if a.action == "times":
        start = this._start(a.run, a.rungs, a.end_sha256)
        print(json.dumps(this.times(start), indent=1, sort_keys=True))
        return 1 if any(m["cause"] is not None for m in start["matched"].values()) else 0
    if a.action == "pilot":
        print(json.dumps(this.pilot(a.run, a.bank, a.out, a.end_sha256), sort_keys=True))
        return 0
    if a.action in ("decide", "check"):
        tm._need(a.decision_out is not None, f"{a.action} needs --decision-out")
        # Through the same JSON round trip as the stored file, so both sides hold JSON types only.
        data = json.loads(json.dumps(this.decide(a.run, a.bank, a.out, a.rungs, a.end_sha256)))
        if a.action == "check":
            tm._need(same_decision(data, json.loads(a.decision_out.read_text())), "decision does not recount")
            print("decision recounts")
            return 0
        write_decision(a.decision_out, data)
        print(json.dumps(data, indent=1, sort_keys=True))
        return 1 if data["unread_arms"] else 0
    start = this._start(a.run, a.rungs, a.end_sha256)
    row = this.find(start, a.label)
    if a.action == "argv":
        print("\n".join(this.argv(a.run, a.bank, a.out, start, row)))
        return 0
    this._audit(a.run, a.bank, a.out, start, row, commit=True)
    return 0


def main() -> int:
    return command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
