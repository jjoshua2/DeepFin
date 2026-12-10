"""Receipt summaries and score inputs for the finite Stockfish curriculum."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from chess_anti_engine.simple_rl.common import (
    COLLECT_SETTINGS_ADDED_SINCE,
    UNION,
    input_ref,
    read_manifest,
    resolve_collect_dir,
)
from chess_anti_engine.stockfish.pid import DifficultyPID

SUMMARY = "stockfish_opponent.json"
DEFAULT_BLOCK_GAMES = int(COLLECT_SETTINGS_ADDED_SINCE["sf_opponent_block_games"])


def restore_controller(
    pid: DifficultyPID, gen_dir: Path, generation: int, *, enable_nodes: bool,
) -> dict[str, Any] | None:
    if generation < 2:
        return None
    previous = resolve_collect_dir(gen_dir.parent.parent / f"gen_{generation - 1:04d}" / "collect")
    manifest = read_manifest(previous)
    if not manifest or not manifest["config"]["settings"].get("sf_opponent_pid", False):
        # First adaptive generation, including a fork from the fixed arm.
        return None
    outputs = manifest.get("outputs", {})
    if UNION in manifest or "stockfish_opponent" not in outputs:
        reason = (
            "is a union and has no single controller state" if UNION in manifest
            else "has sf_opponent_pid enabled and is missing the sealed stockfish_opponent output"
        )
        raise ValueError(
            f"Cannot restore the Stockfish controller. The previous generation's collect at {previous} {reason}. "
            "Continue from a single collect with sealed controller state or start a new fork without a previous "
            "collect manifest."
        )
    ref = outputs["stockfish_opponent"]
    path = previous / SUMMARY
    parent = input_ref(path)
    if parent["sha256"] != ref["sha256"]:
        raise ValueError(f"sealed Stockfish controller summary digest mismatch: {path}")
    saved = json.loads(path.read_text())["controller"]
    state = saved["state"]
    if saved["node_lever"] != enable_nodes:
        # A disabled gate records complete internally. On entering the node
        # experiment, the stage begins only when regret has reached its floor.
        state["regret_stage_complete"] = not enable_nodes or state["wdl_regret"] <= pid.wdl_regret_stage_end
    pid.load_state_dict(state)
    if pid.restore_fallbacks or pid.state_dict() != state:
        raise ValueError(f"inexact Stockfish controller restore from {path}")
    return parent


def score_block(
    games: list[dict[str, Any]], block_games: int, pid: DifficultyPID | None, *, one_in: int = 2,
) -> dict[str, Any]:
    eligible = [g for g in games if g["pid_eligible"]]
    counts = stockfish_wdl(eligible)
    w, d, loss = counts["wins"], counts["draws"], counts["losses"]
    scored = w + d + loss
    # Never substitute games from a future block for a missing observation.
    # The production PID holds under its sample floor and pools across calls.
    update = pid.observe(wins=w, draws=d, losses=loss) if pid is not None and len(games) == one_in * block_games else None
    return {"eligible": len(eligible), **counts, "score": (w + 0.5 * d) / scored if scored else None,
            "ema_score": pid.ema_winrate if pid is not None else None,
            "adjusted": bool(update and update.adjusted)}


def stockfish_wdl(games: list[dict[str, Any]]) -> dict[str, int]:
    """DeepFin's score, leaving unfinished-by-rule results unscored."""
    counts = {"wins": 0, "draws": 0, "losses": 0, "unresolved": 0}
    for game in games:
        result = game["result"]
        if result == "1/2-1/2":
            counts["draws"] += 1
        elif result in ("1-0", "0-1"):
            net_won = (result == "1-0") == (game["deepfin_color"] == "white")
            counts["wins" if net_won else "losses"] += 1
        else:
            counts["unresolved"] += 1
    return counts


def _distribution(values: list[float] | list[int], *, width: float | None = None) -> dict[str, Any]:
    histogram = Counter(str(v) if width is None else str(round(math.ceil(v / width) * width, 8)) for v in values)
    return {"mean": math.fsum(values) / len(values) if values else None, "count": len(values),
            "histogram": dict(histogram), **({"bin_upper_bound_width": width} if width is not None else {})}


def stockfish_summary(games: list[dict[str, Any]], *, assigned: int, extended: bool = False) -> dict[str, Any]:
    sf_games = [g for g in games if g["stockfish_opponent"]]
    moves = [move for g in sf_games for move in g["stockfish_moves"]]
    n = len(moves)
    single = sum(m["eligible_moves"] == 1 for m in moves)
    fallback = sum(m["bestmove_fallback"] for m in moves)
    summary = {
        "schema_version": 1, "games_assigned": assigned, "games_finished": len(sf_games),
        "deepfin_wdl_by_color": {color: stockfish_wdl([g for g in sf_games if g["deepfin_color"] == color])
                                 for color in ("white", "black")},
        "moves": n, "usable_pvs": _distribution([m["usable_pvs"] for m in moves]),
        "bestmove_fallback_rate": fallback / n if n else None,
        "single_eligible_move_rate": single / n if n else None,
        "played_rank": _distribution([m["rank"] for m in moves if m["rank"] is not None]),
        "played_regret": _distribution([m["regret"] for m in moves if m["regret"] is not None], width=0.005),
        "requested_nodes": _distribution([m["requested_nodes"] for m in moves]),
        "searched_nodes": _distribution([m["searched_nodes"] for m in moves if m["searched_nodes"] is not None]),
    }
    if extended:
        counts = stockfish_wdl(sf_games)
        w, d, loss = counts["wins"], counts["draws"], counts["losses"]
        scored = w + d + loss
        score = (w + 0.5 * d) / scored if scored else None
        se = None
        if score is not None and scored > 1:
            # Game-level sample standard deviation divided by sqrt(scored).
            ss = w * (1.0 - score)**2 + d * (0.5 - score)**2 + loss * score**2
            se = math.sqrt(ss / (scored * (scored - 1)))
        summary.update(schema_version=2, games_unresolved=counts["unresolved"], games_scored=scored,
                       score=score, score_se=se)
    return summary
