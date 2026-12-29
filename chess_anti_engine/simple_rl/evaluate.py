"""Arena matches on held-out EVAL openings, and the per-generation tripwires.

Matches run ``scripts/arena_standard.py`` in a subprocess (``matched_sims``,
``--search-shape training``, fixed seed, fixed N, no SPRT) and only the FINAL
record each arena appends is read and copied to the run ledger. A partial
arena (no manifest) is deleted and replayed whole.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chess_anti_engine.simple_rl.common import (
    NEW_RUN_Q_SPREAD_FLOOR,
    REPO_ROOT,
    append_jsonl,
    fsync_path,
    input_ref,
    read_manifest,
    write_manifest,
)
from chess_anti_engine.utils.claimable_outcome import DEFAULT_DRAW_RULE

LEDGER = "ledger.jsonl"
SEARCH_DRAW_RULES = ("any_twofold", "in_tree_twofold")


# arena_standard accepts repeated options (last one wins), per-seat budget
# overrides and abbreviated long options. Keep the loop's match and artifact
# settings authoritative while still allowing search tuning via --arena-arg.
_LOOP_ARENA_OPTIONS = (
    "--candidate", "--reference", "--mode", "--search-shape", "--sims", "--sims-candidate",
    "--sims-reference", "--games", "--sprt", "--openings", "--openings-fen", "--opening-plies",
    "--max-plies", "--seed", "--draw-rule", "--device", "--compile", "--max-concurrent-games",
    "--label", "--out", "--pgn-out", "--games-out", "--pgn-candidate-name", "--pgn-reference-name",
    "--no-gumbel-noise", "--syzygy", "--resume", "--max-seconds", "--sprt-lookahead-pairs",
    "--candidate-value-from", "--reference-value-from", "--candidate-value-recal", "--reference-value-recal",
    "--durable-seal", "--durable-seal-sha256", "--pair-receipts-dir",
)


def validate_arena_options(games: int, extra_args: tuple[str, ...], *, sims: int, seed: int,
                           max_plies: int, max_concurrent_games: int, opening_plies: int | None,
                           q_spread_floor: float, repetition_draw: str) -> None:
    if repetition_draw not in SEARCH_DRAW_RULES:
        raise ValueError(f"--eval-repetition-draw must be one of {SEARCH_DRAW_RULES}, got {repetition_draw!r}")
    if type(games) is not int or games <= 0 or games % 2:
        raise ValueError("--eval-games must be a positive even number (paired openings)")
    if not 0.0 < float(q_spread_floor) <= 2.0:
        raise ValueError(f"--eval-q-spread-floor must be in (0, 2], got {q_spread_floor!r}")
    for flag, count in (("sims", sims), ("max-plies", max_plies), ("concurrency", max_concurrent_games),
                        ("opening-plies", opening_plies)):
        if count is None and flag == "opening-plies":  # inferred from the split once available
            continue
        if type(count) is not int or count < 1:
            raise ValueError(f"--eval-{flag} must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("--eval-seed must be a nonnegative integer")
    for i, arg in enumerate(extra_args):
        option, sep, value = arg.partition("=")
        if not option.startswith("--"):
            continue
        if any(name.startswith(option) for name in _LOOP_ARENA_OPTIONS):
            raise ValueError(f"--arena-arg cannot override loop-controlled arena option {option}")
        if "--cand-gumbel".startswith(option) or "--ref-gumbel".startswith(option):
            # Import only after the driver's GPU gate. Importing the eval
            # package also imports torch through its puzzle evaluators.
            from chess_anti_engine.eval.arena_options import RESERVED_GUMBEL_FIELDS

            if not sep and i + 1 < len(extra_args):
                value = extra_args[i + 1]
            keys = {part.partition("=")[0].strip() for part in value.split(",")}
            conflicts = RESERVED_GUMBEL_FIELDS.intersection(keys)
            if conflicts:
                raise ValueError(f"--arena-arg cannot override arena or checkpoint fields {sorted(conflicts)}")


@dataclass(frozen=True)
class EvalSettings:
    games: int = 200
    sims: int = 64
    seed: int = 20261119
    device: str = "cuda"
    syzygy: str | None = None
    max_plies: int = 300
    opening_plies: int = 16
    max_concurrent_games: int = 64
    root_noise: bool = False
    # Game-end draw rule handed to the arena (--draw-rule; #1604). The loop
    # passes --eval-draw-rule, else the run's collect rule (--draw-rule); both
    # are pinned in run_config.json, as the rule the arena plays.
    draw_rule: str = DEFAULT_DRAW_RULE
    # The Q scale of BOTH seats (GumbelConfig.q_spread_floor), always named to the arena: its training shape takes the
    # scale from the production yaml, which is the old one. The loop passes --eval-q-spread-floor, else the run's
    # collect scale; pinned in run_config.json.
    q_spread_floor: float = NEW_RUN_Q_SPREAD_FLOOR
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    # Search-time shortcut, independent of draw_rule (which ends the game).
    repetition_draw: str = "any_twofold"

    def __post_init__(self) -> None:
        validate_arena_options(self.games, self.extra_args, sims=self.sims, seed=self.seed,
                               max_plies=self.max_plies, max_concurrent_games=self.max_concurrent_games,
                               opening_plies=self.opening_plies, q_spread_floor=self.q_spread_floor,
                               repetition_draw=self.repetition_draw)


def _engine_name(checkpoint: Path) -> str:
    """``gen_0003`` for a loop checkpoint, else the file stem (PGN player names)."""
    p = Path(checkpoint)
    for part in (p.parent.name, p.parent.parent.name):
        if part.startswith("gen_"):
            return part
    return p.stem


_SEAT_SEARCH_OPTIONS = ("--cand-gumbel", "--ref-gumbel")


def seat_repetition_rules(extra_args: tuple[str, ...], default: str) -> tuple[str, str]:
    """Recover both effective search rules from a standalone evaluation.
    The arena accepts abbreviated options, the last spec per seat and the last value per key."""
    parser = argparse.ArgumentParser(add_help=False)
    for flag in _SEAT_SEARCH_OPTIONS:
        parser.add_argument(flag)
    args, _ = parser.parse_known_args(extra_args)

    def rule(spec: str | None) -> str:
        result = default
        for part in (spec or "").split(","):
            k, _, v = part.partition("=")
            if k.strip() == "repetition_draw":
                result = v.strip()
        return result

    return rule(args.cand_gumbel), rule(args.ref_gumbel)


def _with_search_defaults(extra_args: tuple[str, ...], floor: float, rule: str) -> list[str]:
    """Prepend both defaults to every seat spec. The arena takes the last spec
    per seat and the last value per key, preserving explicit per-seat tuning."""
    named = f"q_spread_floor={float(floor)!r},repetition_draw={rule}"
    out: list[str] = []
    seen: set[str] = set()
    is_spec = False  # this argument is the value of the seat option before it
    for arg in extra_args:
        if is_spec:
            out.append(f"{named},{arg}")
            is_spec = False
            continue
        option, sep, value = arg.partition("=")
        # The arena accepts a prefix; validate_arena_options refused every one short enough to mean another option.
        seat = next((s for s in _SEAT_SEARCH_OPTIONS if option.startswith("--") and s.startswith(option)), None)
        if seat is None:
            out.append(arg)
            continue
        seen.add(seat)
        is_spec = not sep
        out.append(f"{option}={named},{value}" if sep else arg)
    return [*(f"{s}={named}" for s in _SEAT_SEARCH_OPTIONS if s not in seen), *out]


def arena_command(*, candidate: Path, reference: Path, openings_pgn: Path, out: Path, label: str,
                  settings: EvalSettings) -> list[str]:
    cmd = [sys.executable, "-u", str(REPO_ROOT / "scripts" / "arena_standard.py"),
           "--candidate", str(candidate), "--reference", str(reference),
           "--mode", "matched_sims", "--search-shape", "training",
           "--sims", str(settings.sims), "--games", str(settings.games),
           "--openings", str(openings_pgn), "--opening-plies", str(settings.opening_plies),
           "--max-plies", str(settings.max_plies), "--seed", str(settings.seed),
           "--draw-rule", str(settings.draw_rule),
           "--device", settings.device, "--compile", "off",
           "--max-concurrent-games", str(settings.max_concurrent_games),
           "--label", label, "--out", str(out), "--pgn-out", str(out.with_suffix(".pgn")),
           "--games-out", str(out.with_suffix(".games.jsonl")),
           "--pgn-candidate-name", f"candidate_{_engine_name(candidate)}",
           "--pgn-reference-name", f"reference_{_engine_name(reference)}"]
    if not settings.root_noise:
        # The RL-takeover yardstick's setting: the arena cannot express the
        # per-ply self-play noise schedule, so it plays without root noise.
        cmd.append("--no-gumbel-noise")
    if settings.syzygy:
        cmd += ["--syzygy", settings.syzygy]
    return cmd + _with_search_defaults(settings.extra_args, settings.q_spread_floor, settings.repetition_draw)


def run_arena(cmd: list[str], *, out: Path, log: Path) -> dict[str, Any]:
    out.unlink(missing_ok=True)
    with log.open("w") as fh:
        # The script and PYTHONPATH are absolute. Inherit the driver's cwd so
        # relative checkpoints, books, pause markers and outputs agree.
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False,
                              env=_child_env())
    if proc.returncode != 0:
        tail = log.read_text().strip().splitlines()[-1:] or [""]
        hint = (" (strict Syzygy arena: raise --eval-max-plies or pass --eval-no-syzygy)"
                if "unresolved game" in tail[0] else "")
        raise RuntimeError(f"arena exited {proc.returncode}: {tail[0]}{hint}; see {log}")
    rows = [json.loads(r) for r in out.read_text().splitlines() if r.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one final arena record in {out}, found {len(rows)}")
    return rows[0]


def check_complete(record: dict[str, Any], out: Path, *, expected_games: int) -> None:
    """A fixed-N yardstick: a truncated or short arena is not this generation's result."""
    games, requested = record.get("games"), record.get("games_requested")
    if (record.get("truncated") or type(games) is not int or type(requested) is not int
            or games != expected_games or requested != expected_games):
        raise RuntimeError(f"arena record in {out} is incomplete (games={games}, games_requested={requested}, "
                           f"truncated={record.get('truncated')}); expected {expected_games} games")


def _child_env() -> dict[str, str]:
    import os

    env = dict(os.environ)  # carries CAE_GPU_GATE_PASSED from the driver's gate (scripts/simple_rl_loop.py run)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def evaluate_generation(*, run_dir: Path, generation: int, candidate: Path, previous: Path,
                        reference: Path | None, openings_pgn: Path, settings: EvalSettings,
                        pause_markers: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Run the generation's matches. ``<run>/PAUSE`` and ``pause_markers`` pause
    each arena cooperatively (``--pause-marker``): it holds its in-flight games and
    continues when they are removed; paused time is excluded from its timings."""
    from chess_anti_engine.simple_rl.common import PAUSE_FILE

    run_dir = Path(run_dir)
    pause_args = [x for m in (run_dir / PAUSE_FILE, *pause_markers) for x in ("--pause-marker", str(m))]
    out_dir = run_dir / f"gen_{generation:04d}" / "eval"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    matches = [("vs_previous", previous)]
    if reference is not None and Path(reference).resolve() != Path(previous).resolve():
        matches.append(("vs_reference", reference))
    results: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    for name, opponent in matches:
        label = f"simple_rl_gen{generation:04d}_{name}"
        out = out_dir / f"arena_{name}.jsonl"
        cmd = arena_command(candidate=candidate, reference=opponent, openings_pgn=openings_pgn,
                            out=out, label=label, settings=settings) + pause_args
        record = run_arena(cmd, out=out, log=out_dir / f"arena_{name}.log")
        check_complete(record, out, expected_games=settings.games)
        results[name] = {"opponent": str(opponent), "score": record.get("score"), "elo": record.get("elo"),
                         "elo_ci95": record.get("elo_ci95"), "games": record["games"],
                         "pentanomial": record.get("pentanomial"),
                         # games scored as draws at the ply cap (arena --on-max-plies); None from an older arena
                         "max_plies_unresolved": record.get("max_plies_unresolved")}
        ledger_rows.append({"generation": generation, "match": name, "candidate": str(candidate),
                            "opponent": str(opponent), "record": record})
    # Idempotent: this generation's rows replace any an interrupted attempt
    # left, written together after both matches finished.
    replace_ledger_rows(run_dir / LEDGER, generation, ledger_rows)
    write_manifest(out_dir, stage="evaluate", config={"settings": asdict(settings)},
                   inputs={"candidate": input_ref(candidate), "previous": input_ref(previous),
                           "openings": input_ref(openings_pgn),
                           **({"reference": input_ref(reference)} if reference is not None else {})},
                   outputs={f"arena_{n}": input_ref(out_dir / f"arena_{n}.jsonl") for n, _ in matches},
                   counts={"matches": len(matches)}, seeds={"arena": settings.seed},
                   extra={"generation": generation, "results": results})
    return results


def replace_ledger_rows(path: Path, generation: int, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    kept = []
    if path.exists():
        kept = [r for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())
                if int(r.get("generation", -1)) != int(generation)]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.unlink(missing_ok=True)
    for r in [*kept, *rows]:
        append_jsonl(tmp, r)
    if not kept and not rows:
        tmp.write_text("")
    fsync_path(tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# tripwires
# ---------------------------------------------------------------------------

TRIPWIRE_FIELDS: dict[str, tuple[str, str]] = {
    # flag name -> (table column, "min" | "max")
    "min_policy_entropy": ("policy_entropy", "min"),
    "min_target_entropy": ("target_entropy", "min"),
    "max_draw_rate": ("draw_rate", "max"),
    "min_decisive_rate": ("decisive_rate", "min"),
    "max_repeat_rate": ("repeat_rate_within", "max"),
    "max_repeat_rate_vs_previous": ("repeat_rate_vs_previous", "max"),
    "max_kl_target_prior": ("kl_target_prior", "max"),
}


def tripwire_table(run_dir: Path, *, through: int | None = None) -> list[dict[str, Any]]:
    """One row per generation with a finished collect (and train, if done)."""
    rows = []
    for gen_dir in sorted(Path(run_dir).glob("gen_[0-9][0-9][0-9][0-9]")):
        g = int(gen_dir.name.split("_")[1])
        if g == 0 or (through is not None and g > through):
            continue
        collect = read_manifest(gen_dir / "collect")
        if collect is None:
            continue
        s = collect["stats"]
        row: dict[str, Any] = {"generation": g, "target_entropy": s.get("target_entropy"),
                               "prior_entropy": s.get("prior_entropy"), "kl_target_prior": s.get("kl_target_prior"),
                               "draw_rate": s.get("draw_rate"), "decisive_rate": s.get("decisive_rate"),
                               "repeat_rate_within": s.get("repeat_rate_within"),
                               "repeat_rate_vs_previous": s.get("repeat_rate_vs_previous"),
                               "policy_entropy": None}
        train = read_manifest(gen_dir / "train")
        if train is not None:
            row["policy_entropy"] = train["summary"]["heldout_after"].get("policy_entropy")
        rows.append(row)
    return rows


def validate_tripwires(thresholds: dict[str, float | None]) -> dict[str, float]:
    """Validate the limits before the first stage and return the armed ones."""
    armed = {k: v for k, v in thresholds.items() if v is not None}
    unknown = set(armed) - set(TRIPWIRE_FIELDS)
    if unknown:
        raise ValueError(f"unknown tripwire thresholds {sorted(unknown)}")
    if not armed:
        raise ValueError("--tripwire needs at least one threshold flag; refusing a check that cannot fail")
    bad = {k: v for k, v in armed.items() if not math.isfinite(float(v))}
    if bad:
        raise ValueError(f"tripwire thresholds must be finite (a NaN/inf limit can never trip): {bad}")
    return armed


def check_tripwires(rows: list[dict[str, Any]], thresholds: dict[str, float | None]) -> list[str]:
    """Breaches in the NEWEST generation's row. Raises when nothing is armed."""
    armed = validate_tripwires(thresholds)
    if not rows:
        raise ValueError("no finished generation to check")
    row = rows[-1]
    breaches = []
    for name, limit in armed.items():
        column, kind = TRIPWIRE_FIELDS[name]
        value = row.get(column)
        if value is None or not math.isfinite(value):
            breaches.append(f"gen {row['generation']}: {column} unavailable for --{name.replace('_', '-')}")
            continue
        if (kind == "min" and value < limit) or (kind == "max" and value > limit):
            breaches.append(f"gen {row['generation']}: {column}={value:.4f} crosses --{name.replace('_', '-')} {limit}")
    return breaches


def format_table(rows: list[dict[str, Any]]) -> str:
    cols = ["generation", "policy_entropy", "target_entropy", "prior_entropy", "kl_target_prior",
            "draw_rate", "decisive_rate", "repeat_rate_within", "repeat_rate_vs_previous"]

    def cell(v: Any) -> str:
        if v is None:
            return "-"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = ["  ".join(cols)]
    lines += ["  ".join(cell(r.get(c)) for c in cols) for r in rows]
    return "\n".join(lines)
