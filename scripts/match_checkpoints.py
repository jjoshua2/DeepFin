#!/usr/bin/env python3
"""Head-to-head match between two checkpoints."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from chess_anti_engine.selfplay.match import play_match_batch
from chess_anti_engine.selfplay.opening import OpeningConfig
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
from chess_anti_engine.utils.claimable_outcome import DEFAULT_DRAW_RULE, DRAW_RULES
from chess_anti_engine.utils.search_type import gumbel_search_cli_arg

_LOG_DIR = Path("runs/matches")


def _safe_log_label(label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label.strip())
    return safe.strip("._") or "model"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="model A checkpoint path")
    p.add_argument("--b", required=True, help="model B checkpoint path")
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--sims-a", type=int, default=None,
                   help="MCTS sims/move for model A; defaults to --sims")
    p.add_argument("--sims-b", type=int, default=None,
                   help="MCTS sims/move for model B; defaults to --sims")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--draw-rule", choices=DRAW_RULES, default=DEFAULT_DRAW_RULE,
                   help="game-end draw rule (#1604): threefold (default) or claimable (legacy, every match "
                        "before the flag). Printed and written into the result log")
    p.add_argument("--mcts", type=gumbel_search_cli_arg, default="gumbel")
    p.add_argument("--no-gumbel-noise", action="store_true",
                   help="Disable root Gumbel noise for deterministic strength matches")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--input-history-a", default=None,
                   help="Override model A input_history_encoding for compatibility tests")
    p.add_argument("--input-history-b", default=None,
                   help="Override model B input_history_encoding for compatibility tests")
    p.add_argument("--log-dir", default=str(_LOG_DIR),
                   help="Directory for match result logs (default: runs/matches)")
    p.add_argument("--no-log", action="store_true", help="Skip writing log file")
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle
    add_allow_busy_gpu_argument(p)
    args = p.parse_args()
    # GPU launch gate (docs/operations.md): refuse beside a running GPU job unless --allow-busy-gpu.
    require_gpu_idle("match_checkpoints", allow_reason=args.allow_busy_gpu, device=args.device)

    if args.games <= 0:
        raise SystemExit("--games must be > 0")
    sims_a = int(args.sims if args.sims_a is None else args.sims_a)
    sims_b = int(args.sims if args.sims_b is None else args.sims_b)
    if args.sims <= 0:
        raise SystemExit("--sims must be > 0")
    if sims_a <= 0:
        raise SystemExit("--sims-a must be > 0")
    if sims_b <= 0:
        raise SystemExit("--sims-b must be > 0")
    if args.max_plies <= 0:
        raise SystemExit("--max-plies must be > 0")
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")

    t0 = time.time()
    print(f"[match] loading A: {args.a}")
    model_a = load_model_from_checkpoint(args.a, device=args.device)
    if args.input_history_a is not None:
        setattr(model_a, "input_history_encoding", str(args.input_history_a))
    print(f"[match] loading B: {args.b}")
    model_b = load_model_from_checkpoint(args.b, device=args.device)
    if args.input_history_b is not None:
        setattr(model_b, "input_history_encoding", str(args.input_history_b))
    print(f"[match] loaded both in {time.time()-t0:.1f}s")
    print(
        "[match] input encodings: "
        f"A={getattr(model_a, 'input_history_encoding', 'legacy')} "
        f"B={getattr(model_b, 'input_history_encoding', 'legacy')}"
    )

    rng = np.random.default_rng(args.seed)
    a_plays_white = [i % 2 == 0 for i in range(args.games)]
    opening_cfg = OpeningConfig(random_start_plies=4)

    print(
        f"[match] playing {args.games} games, A={sims_a} sims/move, "
        f"B={sims_b} sims/move, temp={args.temperature}, {args.mcts} MCTS"
    )
    t0 = time.time()
    stats = play_match_batch(
        model_a, model_b,
        device=args.device, rng=rng,
        games=args.games, max_plies=args.max_plies,
        a_plays_white=a_plays_white,
        mcts_type=args.mcts,
        mcts_simulations=args.sims,
        mcts_simulations_a=sims_a,
        mcts_simulations_b=sims_b,
        temperature=args.temperature,
        gumbel_add_noise=not bool(args.no_gumbel_noise),
        opening_cfg=opening_cfg,
        draw_rule=args.draw_rule,
    )
    dt = time.time() - t0

    total = stats.a_win + stats.a_draw + stats.a_loss
    wr_a = (stats.a_win + 0.5 * stats.a_draw) / max(1, total)
    elo = -400.0 * math.log10(1.0 / wr_a - 1.0) if 0.01 < wr_a < 0.99 else None

    lines = [
        f"[match] {total} games in {dt:.0f}s ({dt/max(1,total):.1f}s/game)",
        f"[match] {args.label_a} (A) vs {args.label_b} (B):",
        f"  A wins: {stats.a_win}  draws: {stats.a_draw}  A losses: {stats.a_loss}",
        f"  A winrate (incl half for draws): {wr_a:.3f}",
        f"  A plays white: {stats.a_as_white}  black: {stats.a_as_black}",
        f"  draw rule: {stats.draw_rule}",
    ]
    if elo is not None:
        lines.append(f"  Elo (A - B) ≈ {elo:+.0f} (from winrate only)")

    print()
    for line in lines:
        print(line)

    if not args.no_log:
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        label_a = _safe_log_label(str(args.label_a))
        label_b = _safe_log_label(str(args.label_b))
        log_path = log_dir / f"{ts}_{label_a}_vs_{label_b}.json"
        record = {
            "timestamp": ts,
            "label_a": args.label_a,
            "label_b": args.label_b,
            "checkpoint_a": args.a,
            "checkpoint_b": args.b,
            "input_history_a": getattr(model_a, "input_history_encoding", "legacy"),
            "input_history_b": getattr(model_b, "input_history_encoding", "legacy"),
            "games": total,
            "sims": args.sims,
            "sims_a": sims_a,
            "sims_b": sims_b,
            "temperature": args.temperature,
            "mcts": args.mcts,
            "gumbel_add_noise": not bool(args.no_gumbel_noise),
            "seed": args.seed,
            "draw_rule": stats.draw_rule,  # absent in a log from before #1604 = claimable
            "a_wins": stats.a_win,
            "draws": stats.a_draw,
            "b_wins": stats.a_loss,
            "wr_a": round(wr_a, 4),
            "elo_diff": round(elo, 1) if elo is not None else None,
            "duration_s": round(dt, 1),
            "argv": sys.argv,
        }
        log_path.write_text(json.dumps(record, indent=2))
        print(f"\n[match] result logged to {log_path}")


if __name__ == "__main__":
    main()
