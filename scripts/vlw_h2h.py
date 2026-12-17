"""VLW's deciding reader: W against M head to head, recounted from each arena's game log and PGN. CPU only.

The arenas are run by the command block in docs/experiments/2026-12-17-rl-scratch-vlw-value-loss-weight.md, one
directory per cell ``<out>/g<generation>_<sims>``: candidate W<g>, reference M<g>, g = 252..255, 250 opening pairs
per generation at 256 simulations (deciding) and 100 pairs at 100 (reported). This reader checks every registered
validity condition, recounts the pentanomial counts from the game log, checks them against the banked row and the
PGN (player names compared exactly), and pools the four generations: the equal mean of the per-generation Elo
values, with each generation's pair-level standard error carried through the Elo transform (delta method).

WINNER (owner's rule): W if the pooled 256-simulation estimate is above 0, otherwise M. "chosen, not resolved" when
the 95% interval includes zero. A W false-resignation stop (the sealed run's end.json or lines_stopped/W.json): M.
With any 256 cell missing, refused or invalid the reader names no winner: status UNREAD, winner null, exit 1. What
the operator then does is in the record (refusals alone are never a decision).

    python scripts/vlw_h2h.py --out <dir> --run <VLW run dir> --openings-sha256 <sha>
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

GENERATIONS = (252, 253, 254, 255)
PAIRS = {256: 250, 100: 100}
SEED = {256: 2026121800, 100: 2026121810}  # + (g - 252): each generation its own registered opening seed
GUMBEL = {"c_scale": 1.0, "c_visit": 50.0, "topk": 16, "policy_temp": 1.0, "repetition_draw": "in_tree_twofold"}
POINTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
Z = 1.96
ELO_PER_LOGIT = 400 / math.log(10)


def seed(sims: int, g: int) -> int:
    return SEED[sims] + g - GENERATIONS[0]


def names(g: int) -> tuple[str, str]:
    """The registered PGN names (--pgn-candidate-name / --pgn-reference-name), compared exactly."""
    return f"W{g}", f"M{g}"


def elo(p: float) -> float:
    return -400 * math.log10(1 / p - 1)


def cell_dir(out: Path, g: int, sims: int) -> Path:
    """The cell's directory: the original, or its single whole rerun if the original produced no result row."""
    first = out / f"g{g}_{sims}"
    if (first / "match.jsonl").is_file() and (first / "match.jsonl").stat().st_size > 0:
        return first
    return out / "rerun" / f"g{g}_{sims}"


def read_cell(d: Path, g: int, sims: int, seats: tuple[str, str], openings: str) -> dict[str, Any]:
    """One arena cell: validity, the recounted pair scores, and the banked row it must agree with. A malformed row,
    game log or PGN makes the cell invalid; it never raises."""
    try:
        return _read_cell(d, g, sims, seats, openings)
    # JSONDecodeError is a ValueError; OSError covers a missing or unreadable games.jsonl, match.pgn or match.rc.
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError) as exc:
        return {"valid": False, "problems": [f"malformed: {type(exc).__name__}: {exc}"], "dir": str(d)}


def _read_cell(d: Path, g: int, sims: int, seats: tuple[str, str], openings: str) -> dict[str, Any]:
    bad: list[str] = []

    def need(name: str, ok: bool) -> None:
        if not ok:
            bad.append(name)

    n_pairs = PAIRS[sims]
    if not (d / "match.jsonl").is_file():
        return {"valid": False, "problems": ["missing result row"], "dir": str(d),
                "gate_refusals": len(list(d.glob("match.refused.*.log")))}
    rows = [json.loads(x) for x in (d / "match.jsonl").read_text().splitlines() if x.strip()]
    r = rows[-1]
    need("rc", (d / "match.rc").is_file() and (d / "match.rc").read_text().strip() == "0")
    need("one row", len(rows) == 1)
    need("seats", (r["candidate_sha256"], r["reference_sha256"]) == seats)
    need("openings", r["openings_sha256"] == openings)
    need("run", r["truncated"] is False and r["resumed_pairs"] == 0 and r["game_log_agrees"] is True)
    need("size", r["games"] == 2 * n_pairs and r["pairs"] == n_pairs)
    need("sims", r["sims_candidate"] == r["sims_reference"] == sims)
    need("seed", r["seed"] == seed(sims, g))
    need("draw rule", r["draw_rule"] == "threefold" and r["temperature"] == 0.1 and r["gumbel_add_noise"] is False)
    for side in ("search_candidate", "search_reference"):
        gumbel = r[side]["gumbel"]
        need(side, {k: gumbel[k] for k in GUMBEL} == GUMBEL)
    need("ply cap", r["max_plies"] == 600 and r["max_plies_unresolved"] <= (2 * n_pairs) // 100)
    games = [json.loads(x) for x in (d / "games.jsonl").read_text().splitlines() if x.strip()]
    pairs: dict[int, dict[bool, tuple[float, tuple[str, ...]]]] = {}
    tally: Counter = Counter()
    for e in games:
        if e.get("kind") != "game":
            continue
        white = POINTS[e["result"]]
        c = white if e["a_is_white"] else 1 - white
        need("score field", c == e["score_candidate"])
        slot = pairs.setdefault(int(e["pair_id"]), {})
        need("duplicate game", e["a_is_white"] not in slot)
        slot[e["a_is_white"]] = (c, tuple(e["opening_uci"]))
        tally[c] += 1
    need("pairs", len(pairs) == n_pairs and all(len(p) == 2 and p[True][1] == p[False][1] for p in pairs.values()))
    x = [(p[True][0] + p[False][0]) / 2 for p in pairs.values() if len(p) == 2]
    penta = Counter(x)
    banked = r["pentanomial"]
    need("pentanomial", [penta[1.0], penta[0.75], penta[0.5], penta[0.25], penta[0.0]]
         == [banked["WW"], banked["WD_DW"], banked["DD_WL"], banked["LD_DL"], banked["LL"]])
    m = sum(x) / len(x) if x else 0.5
    need("score", abs(m - r["score"]) < 1e-4)
    need("elo", 0 < m < 1 and r["elo"] is not None and abs(elo(m) - r["elo"]) < 0.01)
    cand, ref = names(g)
    pgn: Counter = Counter()
    tags: dict[str, str] = {}
    for line in (d / "match.pgn").read_text().splitlines():
        t = re.match(r'\[(White|Black|Result) "(.*)"\]', line)
        if not t:
            continue
        tags[t[1]] = t[2]
        if t[1] == "Result":
            players = (tags["White"], tags["Black"])
            need("pgn names", players in ((cand, ref), (ref, cand)))
            white = POINTS[t[2]]
            pgn[white if tags["White"] == cand else 1 - white] += 1
    need("pgn counts", pgn == tally)
    out: dict[str, Any] = {"valid": not bad, "problems": sorted(set(bad)), "dir": str(d), "pairs": len(x),
                           "wdl": [tally[1.0], tally[0.5], tally[0.0]],
                           "pentanomial": dict(banked), "unresolved": r["max_plies_unresolved"]}
    if len(x) > 1 and 0 < m < 1:
        se = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))
        out.update(score=m, score_se=se, elo=elo(m), elo_se=ELO_PER_LOGIT * se / (m * (1 - m)))
    return out


def pool(cells: list[dict]) -> dict[str, Any]:
    """Equal mean of the per-generation Elo values; SE from the per-generation delta-method SEs."""
    if not cells or not all(c["valid"] and "elo" in c for c in cells):
        return {"readable": False}
    k = len(cells)
    est = sum(c["elo"] for c in cells) / k
    se = math.sqrt(sum(c["elo_se"] ** 2 for c in cells)) / k
    return {"readable": True, "elo": est, "se": se, "ci95": [est - Z * se, est + Z * se]}


def winner(p256: dict) -> dict[str, Any]:
    if not p256["readable"]:
        return {"winner": None, "status": "UNREAD"}
    lo, hi = p256["ci95"]
    return {"winner": "W" if p256["elo"] > 0 else "M", "elo": p256["elo"], "ci95": [lo, hi],
            "status": "chosen, not resolved" if lo <= 0 <= hi else "resolved"}


def seats_from_run(run: Path, g: int) -> tuple[str, str]:
    """W<g>'s and M<g>'s playing averages, as their own sealed train manifests record them."""
    out = []
    for line in ("W", "M"):
        m = json.loads((run / line / f"loop/gen_{g:04d}/train/manifest.json").read_text())
        out.append(m["outputs"]["model_avg"]["sha256"])
    return out[0], out[1]


def w_stopped(run: Path) -> bool:
    """The sealed run's own record of a W false-resignation stop (the supervisor's eligible list is then M alone)."""
    end = json.loads((run / "end.json").read_text())
    return "W" in end["stopped"] or (run / "lines_stopped/W.json").exists()


def read_all(out: Path, run: Path, openings: str) -> dict[str, Any]:
    if w_stopped(run):
        return {"cells": {}, "decision": {"winner": "M", "status": "W stopped"}}
    report: dict[str, Any] = {"cells": {}}
    pooled = {}
    for sims in (256, 100):
        cells = []
        for g in GENERATIONS:
            c = read_cell(cell_dir(out, g, sims), g, sims, seats_from_run(run, g), openings)
            report["cells"][f"g{g}_{sims}"] = c
            cells.append(c)
        pooled[str(sims)] = pool(cells)
    report.update(pooled=pooled, decision=winner(pooled["256"]), reported_only="100 sims and calibration")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--openings-sha256", required=True)
    a = p.parse_args()
    report = read_all(a.out, a.run, a.openings_sha256)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["decision"]["winner"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
