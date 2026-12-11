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
# Schema of ``stockfish_summary`` (the generation summary and each block's
# ``meter``). 3 renamed ``searched_nodes`` to ``last_info_nodes`` (same values:
# the ``nodes`` of the last info line printed, a lower bound on the nodes
# searched) and added the bestmove, legal-move, depth, score-kind and signed
# root-score fields.
# A sealed schema-2 summary keeps ``searched_nodes`` and lacks the new fields;
# ``restore_controller`` reads only ``controller``, which is unchanged.
SUMMARY_SCHEMA_VERSION = 3
# A reply's root is losing for Stockfish at a mate against it or a cp score at
# or below this (a tablebase loss, cp <= -19754, is inside it). Stockfish
# withholds its final info line after an aborted search with a losing best
# score, so only these replies may stop short of the requested nodes.
LOSING_ROOT_CP = -500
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
    games: list[dict[str, Any]], block_games: int, pid: DifficultyPID | None, *, one_in: int,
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


def _rate(hits: int, n: int) -> float | None:
    return hits / n if n else None


def losing_root(move: dict[str, Any]) -> bool:
    """The reply's last printed root score is a loss for Stockfish (``LOSING_ROOT_CP``)."""
    mate, cp = move["root_mate"], move["root_cp"]
    return (mate is not None and mate < 0) or (cp is not None and cp <= LOSING_ROOT_CP)


def stockfish_summary(games: list[dict[str, Any]], *, assigned: int) -> dict[str, Any]:
    """Meter over the Stockfish replies of ``games`` (schema ``SUMMARY_SCHEMA_VERSION``).

    Every ``*_rate`` is over all replies unless named otherwise.
    ``bestmove_forced_played_is_bestmove_rate`` is 1.0 by construction (a
    regret-0 reply plays the bestmove) and None without such replies: a
    validity check can require it. ``played_rank`` cannot serve: its rows can
    mix depths, so the bestmove is not always rank 1. ``last_info_nodes_multi_legal``
    leaves out replies with a single legal move; ``..._non_losing`` also leaves
    out losing roots (``losing_root``), the only replies whose final info line
    Stockfish withholds, so its values should all be close to the requested nodes.
    """
    sf_games = [g for g in games if g["stockfish_opponent"]]
    moves = [move for g in sf_games for move in g["stockfish_moves"]]
    n = len(moves)
    forced = [m for m in moves if m["bestmove_forced"]]
    kinds = Counter(str(m["root_score_kind"]) for m in moves)
    single = sum(m["eligible_moves"] == 1 for m in moves)
    fallback = sum(m["bestmove_fallback"] for m in moves)
    counts = stockfish_wdl(sf_games)
    w, d, loss = counts["wins"], counts["draws"], counts["losses"]
    scored = w + d + loss
    score = (w + 0.5 * d) / scored if scored else None
    se = None
    if score is not None and scored > 1:
        # Game-level sample standard deviation divided by sqrt(scored).
        ss = w * (1.0 - score)**2 + d * (0.5 - score)**2 + loss * score**2
        se = math.sqrt(ss / (scored * (scored - 1)))
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION, "games_assigned": assigned, "games_finished": len(sf_games),
        "games_unresolved": counts["unresolved"], "games_scored": scored, "score": score, "score_se": se,
        "deepfin_wdl_by_color": {color: stockfish_wdl([g for g in sf_games if g["deepfin_color"] == color])
                                 for color in ("white", "black")},
        "moves": n, "usable_pvs": _distribution([m["usable_pvs"] for m in moves]),
        "bestmove_fallback_rate": fallback / n if n else None,
        "single_eligible_move_rate": single / n if n else None,
        "played_rank": _distribution([m["rank"] for m in moves if m["rank"] is not None]),
        "played_regret": _distribution([m["regret"] for m in moves if m["regret"] is not None], width=0.005),
        "requested_nodes": _distribution([m["requested_nodes"] for m in moves]),
        "last_info_nodes": _distribution([m["last_info_nodes"] for m in moves if m["last_info_nodes"] is not None]),
        "last_info_nodes_multi_legal": _distribution(
            [m["last_info_nodes"] for m in moves if m["last_info_nodes"] is not None and m["legal_moves"] > 1]),
        "played_is_bestmove_rate": _rate(sum(m["played_is_bestmove"] for m in moves), n),
        "bestmove_forced_moves": len(forced),
        "bestmove_forced_played_is_bestmove_rate": _rate(sum(m["played_is_bestmove"] for m in forced), len(forced)),
        "single_legal_move_rate": _rate(sum(m["legal_moves"] == 1 for m in moves), n),
        "mixed_depth_rate": _rate(sum(m["mixed_depth"] for m in moves), n),
        "root_score_kind": dict(kinds),
        "mate_or_tablebase_rate": _rate(kinds["mate"] + kinds["tablebase"], n),
        "losing_root_rate": _rate(sum(losing_root(m) for m in moves), n),
        "last_info_nodes_multi_legal_non_losing": _distribution(
            [m["last_info_nodes"] for m in moves
             if m["last_info_nodes"] is not None and m["legal_moves"] > 1 and not losing_root(m)]),
    }
