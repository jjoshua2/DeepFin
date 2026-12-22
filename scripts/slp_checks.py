"""SLP: the scratch loop's recipe started from the SL base -- flags, bench choice, stop rules, readout.

Record: docs/experiments/2026-12-17-rl-slp-sl-base-scratch-recipe.md. CPU only, no torch import at module load:
``scripts/slp_launch.sh`` calls these subcommands between GPU jobs. ``loop_flags`` is the ONE list of the
loop's settings; the launcher and the CPU rehearsal (``scripts/slp_rehearsal.py``) both take it from here.

Subcommands (each prints one JSON object):
  flags      the simple_rl_loop flags after ``run``/``collect`` (NUL-separated on stdout, for ``mapfile -d ''``)
  openings   the seeded opening files for the matches (from the EVAL split, never its first rows)
  shape      pick (collect processes, concurrency) from the bench results
  early      the generation-3 stop rules: exit 0 continue, EXIT_STOP stop
  final      the registered verdict from the final match results
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXIT_STOP = 3
W_WDL_CHOICES = ("0.25", "0.1")
SEED = 2026121701
GAMES = 3840
LR = 9e-6
EMA_DECAY = 0.996
VALUE_HEAD_LR_MULT = 0.5
# Bench candidates (collect processes, games in flight per process), and the fallback when none fits.
BENCH_SHAPES = ((3, 128), (4, 96), (4, 128))
BENCH_FALLBACK = (2, 128)
CEIL_MIB = 29000  # peak card memory.used during a bench, desktop included (card 32,607 MiB)
TIE_SHARE = 0.03  # games/h within 3 % of the best: the shape with fewer processes wins
# Opening files: a seeded permutation of the EVAL split's lines.
OPENINGS_SEED = 2026121702
FINAL_PAIRS, EARLY_PAIRS, REPORT64_PAIRS = 1000, 400, 400
# Stop rules after generation 3 (record, "Early stop").
EARLY_GENERATIONS = (1, 2, 3)
FALSE_RESIGN_LB_MAX = 0.025
VALUE_RISE_ONE = 0.05  # nats: any one generation's held-out value NLL rise (raw after - raw before)
VALUE_RISE_TWO = 0.02  # nats: in at least two of generations 1-3
# Final rule (Elo of generation 8's EMA net vs the SL base, 256 sims).
WORKS_POINT, DROP_UPPER = 20.0, 20.0
MAX_PLIES_UNRESOLVED_SHARE = 0.01  # games at the 600-ply cap (scored draws) a match may hold, as the scratch records


def loop_flags(*, sl_base: str, openings_dir: str, syzygy: str, sf_path: str, w_wdl: str, procs: int,
               concurrency: int, device: str = "cuda", games: int = GAMES, max_plies: int = 450,
               batch_size: int = 512, holdout_frac: float = 0.05) -> list[str]:
    """simple_rl_loop flags after ``run --run-dir D --generations G`` (or ``collect --run-dir D --generation G``).

    The scratch line's collect (run_VLRQ's pinned settings, plus the heads-only forward) and SLP's training.
    Only games, max plies, batch size, held-out share, device and the collect shape may differ, and only the CPU
    rehearsal changes the first five."""
    if w_wdl not in W_WDL_CHOICES:
        raise ValueError(f"w_wdl must be one of {W_WDL_CHOICES} (the record's rule), got {w_wdl!r}")
    return [
        "--init-checkpoint", sl_base, "--openings-dir", openings_dir, "--seed", str(SEED), "--no-eval",
        # collect
        "--games", str(games), "--collect-procs", str(procs), "--concurrency", str(concurrency),
        "--max-plies", str(max_plies), "--device", device, "--sims", "100", "--fast-sims", "16",
        "--full-prob", "0.25", "--topk", "16", "--c-visit", "50", "--c-scale", "1.0", "--policy-temp", "1.0",
        "--repetition-draw", "in_tree_twofold", "--q-spread-floor", "1e-08", "--draw-rule", "threefold",
        "--root-noise", "1.0", "--root-noise-after", "1.0", "--temp-start", "0", "--temp-floor", "0", "--no-tree-reuse",
        "--syzygy", syzygy, "--sf-path", sf_path, "--sf-nodes", "1", "--eval-chunk-rows", "512",
        "--search-heads-only", "--resign-threshold", "-0.9", "--resign-consecutive", "1", "--resign-min-ply", "0",
        "--resign-playthrough", "0.1", "--resign-false-max", "0.05",
        # train
        "--presentations", "2", "--batch-size", str(batch_size), "--optimizer", "aurora",
        "--optimizer-hparams-source", "init-checkpoint", "--lr", repr(LR), "--lr-schedule", "flat",
        "--warmup-steps", "0", "--optimizer-state", "continue", "--init-optimizer-state", "fresh",
        "--grad-clip", "zclip", "--mirror-prob", "0.5", "--mirror-rule", "no_castling_rights", "--w-policy", "1",
        "--w-wdl", w_wdl, "--value-outcome-weight", "1", "--value-search-weight", "0", "--train-target-temp", "1.0",
        "--kl-policy", "0", "--kl-wdl", "0", "--sl-mix-frac", "0", "--holdout-frac", repr(holdout_frac),
        "--value-head-lr-mult", repr(VALUE_HEAD_LR_MULT), "--value-game-weighting", "sqrt",
        "--weight-average", "ema", "--weight-average-decay", repr(EMA_DECAY),
    ]


# ---------------------------------------------------------------------------
# openings
# ---------------------------------------------------------------------------

def write_openings(eval_jsonl: Path, out_dir: Path) -> dict[str, Any]:
    """Seeded permutation of the EVAL lines (the file is grouped by first move, so never its first rows).

    final.txt: the first FINAL_PAIRS lines; report64.txt: the first REPORT64_PAIRS of those; early.txt: the next
    EARLY_PAIRS (disjoint from final). Each line is one opening, played as a colour-swapped pair."""
    lines = [json.loads(r)["line"] for r in eval_jsonl.read_text().splitlines() if r.strip()]
    if len(set(lines)) != len(lines) or len(lines) < FINAL_PAIRS + EARLY_PAIRS:
        raise ValueError(f"{eval_jsonl}: need {FINAL_PAIRS + EARLY_PAIRS} distinct lines, got {len(set(lines))}")
    order = list(range(len(lines)))
    random.Random(OPENINGS_SEED).shuffle(order)
    picked = [lines[i] for i in order]
    files = {"final.txt": picked[:FINAL_PAIRS], "report64.txt": picked[:REPORT64_PAIRS],
             "early.txt": picked[FINAL_PAIRS:FINAL_PAIRS + EARLY_PAIRS]}
    out_dir.mkdir(parents=True, exist_ok=True)
    first_moves: dict[str, dict[str, int]] = {}
    for name, rows in files.items():
        path = out_dir / name
        text = "".join(f"{r}\n" for r in rows)
        if path.exists() and path.read_text() != text:
            raise ValueError(f"{path} exists with other content")
        path.write_text(text)
        counts: dict[str, int] = {}
        for r in rows:
            moves = r.split("|", 1)[1].split() if "|" in r else []
            key = moves[0] if moves else "-"
            counts[key] = counts.get(key, 0) + 1
        first_moves[name] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:6])
    return {"seed": OPENINGS_SEED, "source_lines": len(lines), "files": {k: len(v) for k, v in files.items()},
            "top_first_moves": first_moves}


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------

def choose_shape(results: list[dict[str, Any]], *, ceil_mib: int = CEIL_MIB) -> dict[str, Any]:
    """Pick the collect shape: among benches that finished (rc 0) with a measured peak <= ceil_mib, the highest
    games/h; within TIE_SHARE of it, the fewest processes (then the lower concurrency). None fits -> ``shape`` None.

    Each result: {"procs", "concurrency", "rc", "peak_mib" (int or None), "games_per_hour" (float or None)}."""
    fits = [r for r in results if r.get("rc") == 0 and isinstance(r.get("peak_mib"), int)
            and r["peak_mib"] <= ceil_mib and isinstance(r.get("games_per_hour"), (int, float))
            and r["games_per_hour"] > 0]
    if not fits:
        return {"shape": None, "ceil_mib": ceil_mib, "results": results}
    best = max(r["games_per_hour"] for r in fits)
    near = [r for r in fits if r["games_per_hour"] >= (1.0 - TIE_SHARE) * best]
    pick = min(near, key=lambda r: (r["procs"], r["concurrency"]))
    return {"shape": [pick["procs"], pick["concurrency"]], "games_per_hour": pick["games_per_hour"],
            "peak_mib": pick["peak_mib"], "ceil_mib": ceil_mib, "results": results}


def collect_games_per_hour(collect_dir: Path) -> float | None:
    manifest = collect_dir / "manifest.json"
    if not manifest.is_file():
        return None
    value = json.loads(manifest.read_text()).get("stats", {}).get("games_per_hour")
    return float(value) if isinstance(value, (int, float)) else None


# ---------------------------------------------------------------------------
# match results
# ---------------------------------------------------------------------------

def match_result(results_jsonl: Path, *, games: int, candidate_sha: str, reference_sha: str, sims: int,
                 openings_sha: str) -> dict[str, Any]:
    """The arena's own pair-based Elo and 95 % interval, after checking the row is the registered match."""
    rows = [json.loads(r) for r in results_jsonl.read_text().splitlines() if r.strip()]
    if len(rows) != 1:
        raise ValueError(f"{results_jsonl}: expected exactly one results row, found {len(rows)}")
    r = rows[0]
    checks = {
        "games": r.get("games") == games and r.get("pairs") == games // 2,
        "not_truncated": r.get("truncated") is False,
        "candidate": r.get("candidate_sha256") == candidate_sha,
        "reference": r.get("reference_sha256") == reference_sha,
        "openings": r.get("openings_sha256") == openings_sha,
        "sims": r.get("sims_candidate") == sims and r.get("sims_reference") == sims,
        "draw_rule": r.get("draw_rule") == "threefold",
        "max_plies": r.get("max_plies") == 600 and r.get("on_max_plies") == "draw",
        # A game reaching 600 plies is scored a draw by the registered rule; more than 1 % of them is not this match.
        "max_plies_unresolved": isinstance(r.get("max_plies_unresolved"), int)
                                and 0 <= r["max_plies_unresolved"] <= MAX_PLIES_UNRESOLVED_SHARE * games,
        "c_scale": all((r.get(f"search_{s}") or {}).get("gumbel", {}).get("c_scale") == 0.1
                       for s in ("candidate", "reference")),
        "syzygy": bool(r.get("syzygy_path")),
        "interval": isinstance(r.get("elo"), (int, float)) and isinstance(r.get("elo_ci95"), list)
                    and len(r["elo_ci95"]) == 2 and all(isinstance(x, (int, float)) for x in r["elo_ci95"]),
    }
    bad = sorted(k for k, ok in checks.items() if not ok)
    if bad:
        raise ValueError(f"{results_jsonl}: not the registered match ({', '.join(bad)})")
    lo, hi = (float(x) for x in r["elo_ci95"])
    return {"elo": float(r["elo"]), "lo": lo, "hi": hi, "games": int(r["games"]), "score": r.get("score"),
            "pentanomial": r.get("pentanomial")}


def final_verdict(elo: float, lo: float, hi: float) -> str:
    """WORKS: point >= +20 and lower bound > 0. DROP: upper bound < +20. Otherwise UNCLEAR."""
    if elo >= WORKS_POINT and lo > 0:
        return "WORKS"
    if hi < DROP_UPPER:
        return "DROP"
    return "UNCLEAR"


# ---------------------------------------------------------------------------
# run manifests (CPU)
# ---------------------------------------------------------------------------

def _manifest(run_dir: Path, g: int, stage: str) -> dict[str, Any]:
    path = run_dir / f"gen_{g:04d}" / stage / "manifest.json"
    if not path.is_file():
        raise ValueError(f"{path}: generation {g} {stage} is not sealed")
    return json.loads(path.read_text())


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95 % interval, as chess_anti_engine.selfplay.resign's (restated: importing that module loads torch,
    and these checks run between GPU jobs without it; tests/test_slp_checks.py compares the two)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def false_resign(run_dir: Path, generations: tuple[int, ...]) -> dict[str, Any]:
    """Cumulative played-out false resignations (games the resigning side did not lose) with a Wilson interval."""
    wrong = played = 0
    for g in generations:
        stats = _manifest(run_dir, g, "collect").get("stats", {}).get("resign")
        if not isinstance(stats, dict):
            raise ValueError(f"generation {g}: the collect records no resign statistics")
        wrong += int(stats["played_out_wrong"])
        played += int(stats["played_out"])
    lo, hi = wilson_interval(wrong, played)
    return {"played_out": played, "wrong": wrong, "wilson95": [lo, hi]}


def value_rise(run_dir: Path, generations: tuple[int, ...]) -> list[dict[str, Any]]:
    """Per generation: held-out WDL NLL of the raw net after the phase minus before it (the previous raw net,
    the SL base at generation 1), on the same held-out games of that phase; also the EMA net's NLL."""
    out = []
    for g in generations:
        s = _manifest(run_dir, g, "train")["summary"]
        before, after = float(s["heldout_before"]["value_nll"]), float(s["heldout_after"]["value_nll"])
        avg = (s.get("weight_average") or {}).get("heldout_average") or {}
        out.append({"generation": g, "rows": int(s["heldout_after"]["rows"]), "before": before, "after": after,
                    "rise": after - before,
                    "ema": float(avg["value_nll"]) if "value_nll" in avg else None})
    return out


def early_decision(match: dict[str, Any], resign: dict[str, Any], rises: list[dict[str, Any]]) -> dict[str, Any]:
    """Stop if any registered rule fires; otherwise continue."""
    n_two = sum(r["rise"] > VALUE_RISE_TWO for r in rises)
    reasons = []
    if match["hi"] < 0:
        reasons.append(f"Elo upper bound {match['hi']:+.1f} < 0")
    if resign["wilson95"][0] > FALSE_RESIGN_LB_MAX:
        reasons.append(f"false-resign Wilson lower bound {resign['wilson95'][0]:.4f} > {FALSE_RESIGN_LB_MAX}")
    if any(r["rise"] > VALUE_RISE_ONE for r in rises):
        reasons.append(f"a held-out value NLL rise > {VALUE_RISE_ONE}")
    if n_two >= 2:
        reasons.append(f"held-out value NLL rise > {VALUE_RISE_TWO} in {n_two} generations")
    return {"decision": "STOP" if reasons else "CONTINUE", "reasons": reasons, "match": match,
            "false_resign": resign, "value_rise": rises}


def ema_sha(run_dir: Path, g: int) -> str:
    """The sha256 of generation g's EMA net, as the train manifest sealed it."""
    return str(_manifest(run_dir, g, "train")["summary"]["weight_average"]["sha256"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flags")
    for k in ("sl-base", "openings-dir", "syzygy", "sf-path", "w-wdl"):
        f.add_argument(f"--{k}", required=True)
    f.add_argument("--procs", type=int, required=True)
    f.add_argument("--concurrency", type=int, required=True)
    f.add_argument("--games", type=int, default=GAMES)
    o = sub.add_parser("openings")
    o.add_argument("--eval-jsonl", type=Path, required=True)
    o.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("shape")
    s.add_argument("--results", type=Path, required=True, help="JSON list of bench results")
    for name in ("early", "final"):
        q = sub.add_parser(name)
        q.add_argument("--run-dir", type=Path, required=True)
        q.add_argument("--sl-base-sha", required=True)
        q.add_argument("--openings-dir", type=Path, required=True)
        q.add_argument("--matches", type=Path, required=True, help="the launcher's matches/ directory")
    a = p.parse_args(argv)
    if a.cmd == "flags":
        flags = loop_flags(sl_base=a.sl_base, openings_dir=a.openings_dir, syzygy=a.syzygy, sf_path=a.sf_path,
                           w_wdl=a.w_wdl, procs=a.procs, concurrency=a.concurrency, games=a.games)
        sys.stdout.write("".join(f"{x}\0" for x in flags))
        return 0
    if a.cmd == "openings":
        out = write_openings(a.eval_jsonl, a.out_dir)
    elif a.cmd == "shape":
        out = choose_shape(json.loads(a.results.read_text()))
    elif a.cmd == "early":
        match = match_result(a.matches / "early64" / "results.jsonl", games=2 * EARLY_PAIRS,
                             candidate_sha=ema_sha(a.run_dir, 3), reference_sha=a.sl_base_sha, sims=64,
                             openings_sha=_sha256(a.openings_dir / "early.txt"))
        out = early_decision(match, false_resign(a.run_dir, EARLY_GENERATIONS),
                             value_rise(a.run_dir, EARLY_GENERATIONS))
    else:
        cand = ema_sha(a.run_dir, 8)
        m256 = match_result(a.matches / "final256" / "results.jsonl", games=2 * FINAL_PAIRS, candidate_sha=cand,
                            reference_sha=a.sl_base_sha, sims=256, openings_sha=_sha256(a.openings_dir / "final.txt"))
        m64 = match_result(a.matches / "report64" / "results.jsonl", games=2 * REPORT64_PAIRS, candidate_sha=cand,
                           reference_sha=a.sl_base_sha, sims=64, openings_sha=_sha256(a.openings_dir / "report64.txt"))
        gens = tuple(range(1, 9))
        out = {"verdict": final_verdict(m256["elo"], m256["lo"], m256["hi"]), "final256": m256, "report64": m64,
               "false_resign": false_resign(a.run_dir, gens), "value_rise": value_rise(a.run_dir, gens)}
    print(json.dumps(out, sort_keys=True, default=str), flush=True)
    if a.cmd == "early" and out["decision"] == "STOP":
        return EXIT_STOP
    if a.cmd == "shape" and out["shape"] is None:
        return EXIT_STOP
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
