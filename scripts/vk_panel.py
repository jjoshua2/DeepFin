"""VK's Stockfish panel after the end seal: the last four averages of M, A, U and S, each arm read against M.

VM's panel (scripts/vm_panel.py) for four lines of one run. Builds match arguments, picks the rungs from a
held-out pilot, audits the producer's files and writes the decision. No execution; the cells are played by the
command block in docs/experiments/2026-12-18-rl-scratch-vk-katago-arms.md with
``scripts/bt4_node_odds_match.py`` (each cell gates itself). CPU only.

    python scripts/vk_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vk_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vk_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vk_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D
    python scripts/vk_panel.py check  --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VK run's end seal (``E``, the digest ``vk_control.py verify`` was given).

Panel (128 cells): blocks x depths (100, 256) x chunks x lines (M, A, U, S); block j holds generation
B+N-3+j of every line on VM's block-j chunks, 100 book openings (200 games) per cell, chunks 0-15. A line ended
by its false-resignation stop has no cells and reads UNREAD.

Verdict per arm at 256 simulations, arm minus M pooled over the four blocks with standard error SE (Elo), bound
= 1.96 * sqrt(SE^2 + 50): CLEAR GAIN (point - bound > 0), HARM (point + bound < 0), NO CLEAR GAIN otherwise;
UNREAD when a cell of the arm or of M is missing, a validity band is violated (a line's mean outside 0.25-0.75, a
block outside 0.10-0.90), or the arm's cumulative elapsed job time differs from M's by more than 5%. The
100-simulation word and the plain 1.96 * SE intervals are reported and decide nothing. ``next_main_line`` is the
CLEAR GAIN arm with the largest 256-simulation point, else M.

Pilot (held out, never in the panel): the last generation of each line on chunks 20 and 21 (openings
2000-2199), at each depth starting from VM's start rung. A rung is chosen when all four pilot scores lie in
0.30-0.70; otherwise step one rung: a stronger Stockfish when a score is above 0.70 and none is below 0.30, a
weaker one when a score is below 0.30 and none is above 0.70. When both happen, a rung repeats, the ladder ends
or MAX_PILOT_STEPS rungs were tried, the tried rung whose mean is nearest 0.5 is chosen, and the panel's own
bands then decide readability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts.vk_checks import CONTROL, LINES, N, elapsed_by_line
from scripts.vm_checks import same_decision
from scripts.vm_panel import (
    LADDER,
    MAX_PILOT_STEPS,
    PILOT_BAND,
    START_RUNG,
    cells_dir,
    missing_cells,
    write_decision,
)

ARMS = tuple(x for x in LINES if x != CONTROL)
PAIR = ("A", "U")  # the two auxiliary policy targets, one lever a line
PILOT_CHUNKS = (20, 21)
EVENT = "scratch-vk"
SNAPSHOT_VARIANCE = 50.0  # Elo^2 on a difference of two lines' snapshots (the plan; VLR's estimate)
TIME_TOLERANCE = 0.05


def lines(start: dict) -> tuple[str, ...]:
    """The lines with a full set of generations: every line the run did not stop."""
    return tuple(x for x in LINES if x not in start.get("stopped", {}))


def plan(start: dict, rungs: dict[str, str]) -> list[dict]:
    """The panel cells in their fixed order: block, depth, chunk, then M, A, U, S (128 when no line stopped)."""
    rows = []
    for j, block in enumerate(tm.BLOCKS):
        g = start["base"] + N - 3 + j
        for s in tm.DEPTHS:
            rung = rungs[str(s)]
            for chunk in block:
                rows.extend({"label": f"{rung}_{line}-{g}_s{s}_c{chunk}", "line": line, "generation": g,
                             "sims": s, "rung": rung, "chunk": chunk} for line in lines(start))
    return rows


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last generation of every line at ``rung`` on the held-out chunks."""
    g = start["base"] + N
    return [{"label": f"pilot_{rung}_{line}-{g}_s{s}_c{chunk}", "line": line, "generation": g, "sims": int(s),
             "rung": rung, "chunk": chunk} for chunk in PILOT_CHUNKS for line in lines(start)]


def next_rung(s: str, tried: dict[str, dict[str, float]], ladder: list[str] | None = None,
              first: str | None = None) -> dict:
    """VM's pilot rule over every line's score. ``tried``: rung -> {line: pilot score}, in the order played.
    Returns the chosen rung or the next one to play. ``ladder``, ``first``: a later run's own rungs and start."""
    ladder, first = ladder or LADDER[s], first or START_RUNG[s]
    order = list(tried)
    tm._need(bool(order) and order[0] == first and all(r in ladder for r in order), "pilot order")
    for rung in order:
        if all(PILOT_BAND[0] <= v <= PILOT_BAND[1] for v in tried[rung].values()):
            return {"chosen": rung, "status": "in band"}
    cur = order[-1]
    high, low = max(tried[cur].values()) > PILOT_BAND[1], min(tried[cur].values()) < PILOT_BAND[0]
    # A score above the band asks for a stronger Stockfish, one below for a weaker; both at once no rung fixes.
    i = ladder.index(cur) + (int(high) - int(low))
    if len(order) < MAX_PILOT_STEPS and 0 <= i < len(ladder) and ladder[i] not in tried:
        return {"next": ladder[i]}
    best = min(order, key=lambda r: abs(statistics.mean(tried[r].values()) - 0.5))
    return {"chosen": best, "status": "nearest 0.5 after the pilot limit"}


def _source(run: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    g, loop = row["generation"], run / row["line"] / "loop"
    train = loop / f"gen_{g:04d}/train"
    model, manifest = train / "model_avg.pt", train / "manifest.json"
    m = tm._json(manifest)
    pin = {"sha": start["revision"], "dirty": False}
    tm._need(m["schema"] == "SIMPLE_RL_STAGE_V1" and m["stage"] == "train" and m["generation"] == g
             and m["git"] == pin, "train producer")
    arch = m["config"]["arch"]
    tm._need(not any(k.startswith("loop_") for k in arch) and arch["_schema_version"] == 20
             and arch["num_layers"] == 8 and arch["embed_dim"] == 256 and arch["qkv_projection"] == "split",
             "checkpoint architecture")
    realised = m["config"]["realised"]
    tm._need(realised["device"] in ("cuda", "cuda:0"), "train device")
    digest = tm._sha(model)
    tm._need(m["outputs"]["model_avg"] == {"path": str(model), "sha256": digest}
             and m["summary"]["weight_average"]["sha256"] == digest
             and realised["weight_average"]["sha256"] == digest, "playing EMA seal")
    producer = tm._json(loop / f"gen_{start['base'] + 1:04d}/train/manifest.json")
    tm._need(producer["git"] == pin, "producer manifest")
    torch = producer["runtime"]["torch"]
    tm._need(m["runtime"]["torch"] == torch, "torch stack")
    return model, digest, manifest, torch


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The run's start record with the rungs and, from its sealed end record, the stopped lines and each line's
    elapsed job time."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2 and start["lines"] == list(LINES) and start["N"] == N,
             "tablebases or lines")
    end = tm._json(run / "end.json")
    tm._need(CONTROL not in end["stopped"] and set(end["stopped"]) <= set(ARMS), "stopped lines")
    return dict(start, rungs=rungs, stopped=end["stopped"], elapsed=elapsed_by_line(end["jobs"]))


def _inputs(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    book, book_sha = tm.book_of(row)
    tm._need(tm._sha(bank / tm.SF) == tm.SF_SHA and tm._sha(bank / book) == book_sha
             and tm._sha(bank / tm.REF) == tm.REF_SHA, "opponent, book or reference digest")
    return _source(run, start, row)


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = _inputs(run, bank, start, row)
    return tm.match_argv(bank, cells_dir(out, row), {**row, "gumbel": tm.STOCK}, model, digest, start["syzygy"], EVENT)


def _audit(run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool,
           inputs: Any = None) -> tuple[dict, dict]:
    """``inputs``: in place of ``_inputs``, for a row whose net another run sealed (scripts/vp_panel.py)."""
    source = (inputs or _inputs)(run, bank, start, row)
    label = row["label"]
    directory = cells_dir(out, row) / label
    lo = 100 * row["chunk"]
    book = [json.loads(x) for x in tm._read(bank / tm.book_of(row)[0]).splitlines()[lo: lo + 100]]
    names = [f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json"]
    data = {name: tm._read(directory / name) for name in names}
    settings, games, summary = data.values()
    nodes = tm._settings(bank, row, start, source, json.loads(settings, object_pairs_hook=tm._pairs), book)
    sm = json.loads(summary, object_pairs_hook=tm._pairs)
    scores = tm._games(games, row, book, nodes, source[1], sm)
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()}
    hashes["start.json"] = tm._sha(run / "start.json")
    hashes["end.json"] = tm._sha(run / "end.json")
    hashes["source_manifest"] = tm._sha(source[2])
    marker = directory / "DONE"
    if commit and not marker.exists():
        tm._seal(marker, hashes)
    tm._need(tm._json(marker) == hashes, f"{label}: evidence changed")
    return scores, sm


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    """Read every sealed pilot cell, then apply the pilot rule per depth. A partly sealed rung is only allowed as the
    walk's next rung (an interrupted pilot step): it is named "next" again and its sealed cells are skipped."""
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
        # Played order is the walk from the start rung; rebuild it from the rule itself.
        order: dict[str, dict[str, float]] = {}
        step: dict = {"next": START_RUNG[s]}
        while "next" in step and step["next"] in tried:
            order[step["next"]] = tried[step["next"]]
            step = next_rung(s, order)
        tm._need(set(order) == set(tried) and partial <= {step.get("next")}, "pilot rungs off the registered walk")
        result[s] = {**step, "scores": order}
    return result


# ── The verdict ────────────────────────────────────────────────────────────


def bound(se: float) -> float:
    """The registered bound on an arm-minus-M difference: the panel's standard error plus the snapshot term."""
    return 1.96 * math.sqrt(se * se + SNAPSHOT_VARIANCE)


def word(depth: dict) -> str:
    """Arm minus M at one depth, by the registered bound."""
    if not depth["readable"]:
        return "UNREAD"
    b = bound(depth["se"])
    if depth["diff"] - b > 0:
        return "CLEAR GAIN"
    if depth["diff"] + b < 0:
        return "HARM"
    return "NO CLEAR GAIN"


def time_gap(elapsed: dict[str, dict], arm: str) -> float | None:
    """The arm's cumulative elapsed job time over M's, minus one; None when either is unknown."""
    a, m = elapsed[arm]["job_ns"], elapsed[CONTROL]["job_ns"]
    return None if a is None or m is None or m <= 0 else (a - m) / m


def _numbers(depth: dict) -> dict:
    if not depth["readable"]:
        return {"readable": False}
    b = bound(depth["se"])
    return {"readable": True, "point": depth["diff"], "se": depth["se"], "bound": b,
            "interval": [depth["diff"] - b, depth["diff"] + b], "plain_interval": [depth["lo"], depth["hi"]]}


def arm_verdict(arm: str, panel: dict, rungs: dict[str, str], elapsed: dict[str, dict]) -> dict:
    """One arm against M over the sealed panel scores (``panel[sims, line]``: opening id -> pair score)."""
    read = tm._readout({k: v for k, v in panel.items() if k[1] in (arm, CONTROL)}, rungs, (arm, CONTROL))
    del read["word"]  # VTP's two-depth word; VK's verdict is the 256-simulation word below
    d256, d100 = read["depths"]["256"], read["depths"]["100"]
    gap = time_gap(elapsed, arm)
    causes = []
    if not d256["readable"]:
        causes.append("validity band at 256 simulations")
    if gap is None:
        causes.append("elapsed job time unknown (a recovered job without a start time)")
    elif abs(gap) > TIME_TOLERANCE:
        causes.append(f"elapsed job time differs from M's by {gap:+.1%} (more than 5%): the equal-time rule of the "
                      "VHD record applies and needs its own registered amendment")
    return {"verdict": "UNREAD" if causes else word(d256), "unread": causes, "reported_100": word(d100),
            "256": _numbers(d256), "100": _numbers(d100), "time_gap": gap, "readout": read}


def unread(cause: str, missing: list[str]) -> dict:
    return {"verdict": "UNREAD", "unread": [cause], "reported_100": "UNREAD", "missing": missing}


def next_main_line(arms: dict[str, dict]) -> str:
    """The CLEAR GAIN arm with the largest 256-simulation point estimate; M when no arm reads CLEAR GAIN."""
    gains = [x for x in ARMS if arms[x]["verdict"] == "CLEAR GAIN"]
    return max(gains, key=lambda x: arms[x]["256"]["point"]) if gains else CONTROL


def decision(arms: dict[str, dict], chosen: dict, elapsed: dict[str, dict]) -> dict:
    gains = [x for x in ARMS if arms[x]["verdict"] == "CLEAR GAIN"]
    return {"arms": arms, "next_main_line": next_main_line(arms), "clear_gains": gains,
            # Both auxiliary targets gained on their own: wave 2 adds a line with the pair (its own registration).
            "wave_2_adds_pair": set(PAIR) <= set(gains),
            "unread_arms": [x for x in ARMS if arms[x]["verdict"] == "UNREAD"], "pilot": chosen,
            "elapsed": elapsed,
            "rule": {"decides": "256 simulations, arm minus M", "bound": "1.96 * sqrt(SE^2 + 50)",
                     "snapshot_variance": SNAPSHOT_VARIANCE, "time_tolerance": TIME_TOLERANCE}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """Every arm's verdict. Integrity failures raise and nothing is written: a wrong end seal, rungs that are not
    the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    rows = plan(start, rungs)
    missing = set(missing_cells(out, rows))
    panel: dict = {(s, line): {} for s in tm.DEPTHS for line in lines(start)}
    for row in rows:
        if row["label"] not in missing:
            scores, _ = _audit(run, bank, out, start, row, commit=False)
            panel[row["sims"], row["line"]].update(scores)
    arms = {}
    for arm in ARMS:
        lost = [r["label"] for r in rows if r["line"] in (arm, CONTROL) and r["label"] in missing]
        if arm in start["stopped"]:
            arms[arm] = unread("line ended by its false-resignation stop", [])
        elif lost:
            arms[arm] = unread("missing cells (never played, refused, or dead)", lost)
        else:
            arms[arm] = arm_verdict(arm, panel, rungs, start["elapsed"])
    return decision(arms, chosen, start["elapsed"])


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
            # Whichever interpreter wrote the file: floats within 1e-9 relative, everything else identical.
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
