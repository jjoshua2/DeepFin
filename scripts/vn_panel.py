"""VN's Stockfish panel after the end seal: the last four averages of every line, each arm read against its control.

VK's panel (scripts/vk_panel.py) for VN's lines and contrasts. Builds match arguments, picks the rungs from a
held-out pilot, audits the producer's files and writes the decision. No execution; the cells are played by the
command block in docs/experiments/2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md with
``scripts/bt4_node_odds_match.py`` (each cell gates itself). CPU only.

    python scripts/vn_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vn_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vn_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vn_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D
    python scripts/vn_panel.py check  --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VN run's end seal (``E``, the digest ``vn_control.py verify`` was given).

Panel: blocks x depths (100, 256) x chunks x lines; block j holds each line's generation ``last - 3 + j`` (its
own last four: H ends at B + N_H, the others at B + 24) on VM's block-j chunks, 100 book openings (200 games) per
cell, chunks 0-15: 32 cells a line. Beside them, cells of C (and of M when W runs) for H's two readings, each
listed once: at the **time-matched** generations g* - 3 .. g* and at H's own generation numbers B + N_H - 3 ..
B + N_H. A line ended by its false-resignation stop has no cells.

Time match (H's deciding contrast): after the end seal, H's total elapsed job time over its sealed generations
is compared with the control's cumulative elapsed job time after each of its generations B + 4 .. B + 24; g* is
the generation whose cumulative time is nearest H's total (a tie goes to the later generation). H's last four
are read against the control's generations g* - 3 .. g*, block for block. H is UNREAD on time only when its
total exceeds the control's whole 24-generation total by more than 5% (no generation matches it) or a time is
unknown. g*, both totals and the remaining gap are in the decision.

Deciding contrasts, at 256 simulations, arm minus control pooled over the four blocks with standard error SE
(Elo), bound = 1.96 * sqrt(SE^2 + 50): W - M (the repeat), T - C, H - C time-matched, P - W, where C is W when it
runs and M otherwise. CLEAR GAIN (point - bound > 0), HARM (point + bound < 0), NO CLEAR GAIN otherwise; UNREAD
when a cell of the arm or of its control is missing, a validity band is violated, either line ended on its stop,
or (W, T, P) the arm's cumulative elapsed job time differs from its control's by more than 5%. Reported, deciding
nothing: the 100-simulation words, the plain intervals, H against C at equal generations, and T, H, P against M
when W runs (H time-matched against M).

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
import json
import statistics
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts import vk_panel, vn_checks
from scripts.vk_panel import TIME_TOLERANCE, _numbers, next_rung, word
from scripts.vm_checks import same_decision
from scripts.vm_panel import LADDER, START_RUNG, cells_dir, missing_cells, write_decision
from scripts.vn_checks import CONTROL, elapsed_by_line, generation_ns

PILOT_CHUNKS = (22, 23)  # the last pair no pilot has used: 0-15 panel, 16-17 VM, 18-19 VM2, 20-21 VK
EVENT = "scratch-vn"
EQUAL = "C@equal-generations"  # the panel key of C's nets at H's generation numbers
MATCHED = "@time-matched"  # appended to a control's name: the panel key of its nets at the time-matched generations
CANDIDATES = ("T", "H", "P")  # the lines that can become the next main line, in tie order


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


def match_time(start: dict, control: str) -> dict:
    """The generation g* of ``control`` whose cumulative elapsed job time is nearest H's total (see the module
    text), from ``start["generation_ns"]``. ``g`` is None, with the cause, when no generation can be named."""
    base, per = start["base"], start["generation_ns"]
    h = [per["H"].get(g) for g in range(base + 1, last(start, "H") + 1)]
    c = [per[control].get(g) for g in range(base + 1, last(start, control) + 1)]
    if None in h or None in c:
        return {"g": None, "cause": "elapsed job time unknown (a recovered job without a start time)"}
    total = sum(h)
    cum, running = {}, 0
    for g, ns in zip(range(base + 1, last(start, control) + 1), c, strict=True):
        running += ns
        cum[g] = running
    out = {"h_ns": total, "control_total_ns": running}
    if total > running * (1 + TIME_TOLERANCE):
        return {**out, "g": None, "gap_to_total": (total - running) / running,
                "cause": f"H's elapsed job time exceeds {control}'s whole total by more than 5%: no generation of "
                         f"{control} matches it; needs its own registered amendment before it is read"}
    g = min(range(base + 4, last(start, control) + 1), key=lambda x: (abs(cum[x] - total), -x))
    return {**out, "g": g, "control_ns": cum[g], "gap": (total - cum[g]) / cum[g]}


def with_matches(start: dict) -> dict:
    """``start`` with H's time match against C, and against M when W runs (``matched``: control -> match)."""
    live = lines(start)
    controls = [x for x in dict.fromkeys((control_line(start), CONTROL)) if x in live] if "H" in live else []
    return dict(start, matched={x: match_time(start, x) for x in controls})


def plan(start: dict, rungs: dict[str, str]) -> list[dict]:
    """The panel cells in their fixed order: block, depth, chunk, then every line's own last-four generation,
    then C's generation at H's number (the equal-generation reading of H), then each time-matched control's
    generation g* - 3 + j. A cell named more than once is listed once."""
    rows, seen = [], set()
    c = control_line(start)
    live = lines(start)
    if "H" in live:
        tm._need(vn_checks.valid_n_h(start["n"]["H"]), "H's generation count")
    for j, block in enumerate(tm.BLOCKS):
        for s in tm.DEPTHS:
            rung = rungs[str(s)]
            for chunk in block:
                wanted = [(line, last(start, line) - 3 + j) for line in live]
                if "H" in live and c in live:
                    wanted.append((c, last(start, "H") - 3 + j))
                wanted.extend((x, m["g"] - 3 + j) for x, m in start["matched"].items() if m["g"] is not None)
                for line, g in wanted:
                    row = _row(rung, line, g, s, chunk)
                    if row["label"] not in seen:
                        seen.add(row["label"])
                        rows.append(row)
    return rows


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last generation of every line at ``rung`` on the held-out chunks."""
    return [{"label": f"pilot_{rung}_{line}-{last(start, line)}_s{s}_c{chunk}", "line": line,
             "generation": last(start, line), "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in PILOT_CHUNKS for line in lines(start)]


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the stopped lines and each line's
    elapsed job time."""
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
    return tm.match_argv(bank, cells_dir(out, row), row, model, digest, start["syzygy"], EVENT)


_audit = vk_panel._audit  # the cell audit and seal are VK's, unchanged (they read the row's own line and generation)


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    """VK's pilot walk over this run's lines: read every sealed pilot cell, then apply the pilot rule per depth."""
    start = _start(run, dict(START_RUNG), end_sha)
    result = {}
    for s in ("100", "256"):
        tried: dict[str, dict[str, float]] = {}
        partial: set[str] = set()
        for rung in LADDER[s]:
            rows = pilot_rows(start, s, rung)
            sealed = [(cells_dir(out, r) / r["label"] / "DONE").exists() for r in rows]
            if not any(sealed):
                continue
            if not all(sealed):
                partial.add(rung)
                continue
            per: dict[str, list[float]] = {x: [] for x in lines(start)}
            for r in rows:
                scores, _ = _audit(run, bank, out, start, r, commit=False)
                per[r["line"]].extend(scores.values())
            tried[rung] = {x: statistics.mean(v) for x, v in per.items()}
        order: dict[str, dict[str, float]] = {}
        step: dict = {"next": START_RUNG[s]}
        while "next" in step and step["next"] in tried:
            order[step["next"]] = tried[step["next"]]
            step = next_rung(s, order)
        tm._need(set(order) == set(tried) and partial <= {step.get("next")}, "pilot rungs off the registered walk")
        result[s] = {**step, "scores": order}
    return result


# ── The verdict ────────────────────────────────────────────────────────────


def time_gap(elapsed: dict[str, dict], arm: str, control: str) -> float | None:
    """The arm's cumulative elapsed job time over its control's, minus one; None when either is unknown."""
    a, m = elapsed[arm]["job_ns"], elapsed[control]["job_ns"]
    return None if a is None or m is None or m <= 0 else (a - m) / m


def contrast(arm: str, control: str, panel: dict, rungs: dict[str, str], gap: float | None | bool) -> dict:
    """One arm against one control over sealed panel scores (``panel[sims, key]``: opening id -> pair score).
    ``gap``: the elapsed-time gap the 5% rule reads, or False for a reading the rule does not apply to."""
    read = tm._readout({k: v for k, v in panel.items() if k[1] in (arm, control)}, rungs, (arm, control))
    del read["word"]  # VTP's two-depth word; the verdict here is the 256-simulation word below
    d256, d100 = read["depths"]["256"], read["depths"]["100"]
    causes = []
    if not d256["readable"]:
        causes.append("validity band at 256 simulations")
    if gap is None:
        causes.append("elapsed job time unknown (a recovered job without a start time)")
    elif gap is not False and abs(gap) > TIME_TOLERANCE:
        causes.append(f"elapsed job time differs from the control's by {gap:+.1%} (more than 5%): needs its own "
                      "registered amendment before it is read")
    return {"control": control, "verdict": "UNREAD" if causes else word(d256), "unread": causes,
            "reported_100": word(d100), "256": _numbers(d256), "100": _numbers(d100),
            "time_gap": None if gap is False else gap, "readout": read}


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
            "rule": {"decides": "256 simulations, arm minus its control", "bound": "1.96 * sqrt(SE^2 + 50)",
                     "h": "time-matched: against the control's generations g* - 3 .. g* (see arms.H.matched)",
                     "snapshot_variance": vk_panel.SNAPSHOT_VARIANCE, "time_tolerance": TIME_TOLERANCE}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not
    the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    rows = plan(start, rungs)
    missing = set(missing_cells(out, rows))
    roster, c, stopped = list(start["lines"]), control_line(start), start["stopped"]
    scores: dict[str, dict] = {}
    for row in rows:
        if row["label"] not in missing:
            scores[row["label"]], _ = _audit(run, bank, out, start, row, commit=False)

    def side(line: str, generations: list[int], key: str) -> tuple[dict, list[str]]:
        """Panel scores of ``line`` under ``key``: generation ``generations[j]`` on block j's chunks (one net
        can sit in two readings on different blocks); and the labels of its missing cells."""
        mine = [r for r in rows if r["line"] == line
                and any(r["generation"] == g and r["chunk"] in tm.BLOCKS[j] for j, g in enumerate(generations))]
        part: dict = {(s, key): {} for s in tm.DEPTHS}
        for r in mine:
            part[r["sims"], key].update(scores.get(r["label"], {}))
        return part, [r["label"] for r in mine if r["label"] in missing]

    def four(line: str) -> list[int]:
        return [last(start, line) - 3 + j for j in range(4)]

    def read(arm: str, control: str, control_generations: list[int], key: str, gap: float | None | bool) -> dict:
        for line in (arm, control):
            if line in stopped:
                return unread(control, f"line {line} ended by its false-resignation stop", [])
        a, lost_a = side(arm, four(arm), arm)
        b, lost_b = side(control, control_generations, key)
        if lost_a or lost_b:
            return unread(control, "missing cells (never played, refused, or dead)", lost_a + lost_b)
        out_ = contrast(arm, key, {**a, **b}, rungs, gap)
        out_["control"] = control
        return out_

    def read_matched(control: str) -> dict:
        """H's last four against ``control``'s time-matched generations g* - 3 .. g*."""
        for line in ("H", control):
            if line in stopped:
                return unread(control, f"line {line} ended by its false-resignation stop", [])
        m = start["matched"][control]
        if m["g"] is None:
            return {**unread(control, m["cause"], []), "matched": m}
        out_ = read("H", control, [m["g"] - 3 + j for j in range(4)], control + MATCHED, False)
        out_["matched"] = m
        return out_

    arms, reported = {}, {}
    for arm in roster:
        if arm == CONTROL:
            continue
        control = vn_checks.control_of(arm, roster)
        if arm == "H":
            arms[arm] = read_matched(control)
        else:
            arms[arm] = read(arm, control, four(control), control, time_gap(start["elapsed"], arm, control))
        if arm in CANDIDATES and "W" in roster:
            # Reported; deciding only when W's gain did not repeat (see next_main_line).
            arms[arm]["vs_m"] = read_matched(CONTROL) if arm == "H" else read(
                arm, CONTROL, four(CONTROL), CONTROL, time_gap(start["elapsed"], arm, CONTROL))
    if "H" in roster:
        reported["H_equal_generations"] = read("H", c, four("H"), EQUAL, False)
    return decision(arms, reported, roster, chosen, start["elapsed"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("argv", "seal", "pilot", "decide", "check"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--end-sha256", required=True)
    p.add_argument("--label")
    p.add_argument("--rungs", type=json.loads, default=dict(START_RUNG))
    p.add_argument("--decision-out", type=Path, help="decide: write the decision here (exit 1 when an arm is UNREAD)")
    a = p.parse_args()
    if a.action == "pilot":
        print(json.dumps(pilot(a.run, a.bank, a.out, a.end_sha256), sort_keys=True))
        return 0
    if a.action in ("decide", "check"):
        tm._need(a.decision_out is not None, f"{a.action} needs --decision-out")
        # Through the same JSON round trip as the stored file, so both sides hold JSON types only.
        data = json.loads(json.dumps(decide(a.run, a.bank, a.out, a.rungs, a.end_sha256)))
        if a.action == "check":
            tm._need(same_decision(data, json.loads(a.decision_out.read_text())), "decision does not recount")
            print("decision recounts")
            return 0
        write_decision(a.decision_out, data)
        print(json.dumps(data, indent=1, sort_keys=True))
        return 1 if data["unread_arms"] else 0
    start = _start(a.run, a.rungs, a.end_sha256)
    row = find(start, a.label)
    if a.action == "argv":
        print("\n".join(argv(a.run, a.bank, a.out, start, row)))
        return 0
    _audit(a.run, a.bank, a.out, start, row, commit=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
