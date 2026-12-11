"""Ten-generation synthetic comparison of the finite Stockfish PID cadence.

Run with ``python -m scripts.simulate_stockfish_block_pid``. CSV contains one
row per setting and scenario, averaged over seeds 0 through 199.
"""
from __future__ import annotations

import csv
import sys
from itertools import product

import numpy as np

from chess_anti_engine.stockfish.pid import DifficultyPID

GENERATIONS = 10
GAMES = 384
SEEDS = 200
START_BALANCE = 0.4


def simulate(
    uniforms: np.ndarray, *, blocks: int, max_step: float, alpha: float,
    emergency_step: float, growth: int, elo_per_tenth: int, offset: float,
) -> tuple[float, float, int, int]:
    games_per_block = GAMES // blocks
    sample_floor = games_per_block // 2
    slope = 10 * elo_per_tenth
    score_error = regret_error = 0.0
    wrong = moves = 0
    for seed_games in uniforms:
        # Same regret-only construction as the finite collector. Nodes are fixed.
        pid = DifficultyPID(
            initial_nodes=5000, target_winrate=0.5, initial_wdl_regret=START_BALANCE + offset,
            wdl_regret_min=0.0, min_nodes=1000, max_nodes=50000, regret_safety_floor=0.5,
            min_games_between_adjust=sample_floor, min_games_for_adjust=sample_floor,
            regret_max_step=max_step, ema_alpha=alpha, regret_emergency_ease_step=emergency_step,
        )
        for generation, generation_games in enumerate(seed_games):
            strength = -slope * START_BALANCE + growth * generation
            balance = -strength / slope
            points = 0.0
            for games in generation_games.reshape(blocks, games_per_block):
                regret = pid.wdl_regret
                p = 1.0 / (1.0 + 10.0 ** (-(strength + slope * regret) / 400.0))
                # 30% draws at balance, tapering toward 0 at extreme strengths
                # to preserve E[score] = p with valid W/D/L probabilities.
                draw_prob = 0.6 * min(p, 1.0 - p)
                wins = int(np.count_nonzero(games < p - 0.5 * draw_prob))
                draws = int(np.count_nonzero(games < p + 0.5 * draw_prob)) - wins
                points += wins + 0.5 * draws
                regret_error += abs(regret - balance) / blocks
                pid.observe(wins=wins, draws=draws, losses=games_per_block - wins - draws)
                delta = pid.wdl_regret - regret
                if abs(delta) > 1e-12 and abs(regret - balance) > 1e-12:
                    moves += 1
                    wrong += int(delta * (regret - balance) > 0)
            score_error += abs(points / GAMES - 0.5)
    return score_error / (SEEDS * GENERATIONS), regret_error / (SEEDS * GENERATIONS), wrong, moves


def main() -> None:
    # Use the same uniform per seed/generation/game across all settings, so
    # the one- and four-block variants see the same sampling noise at equal p.
    uniforms = np.stack([np.random.default_rng(seed).random((GENERATIONS, GAMES)) for seed in range(SEEDS)])
    settings = [(4, 0.01, 0.03, 0.01), (1, 0.01, 0.03, 0.01)]
    settings.extend((1, step, alpha, 0.01) for step, alpha in product((0.02, 0.04, 0.08), (0.3, 0.5, 1.0)))
    # Re-run the best grid setting with a larger emergency easing increment.
    settings.append((1, 0.08, 1.0, 0.02))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["blocks", "max_step", "alpha", "emergency_step", "growth", "elo_per_tenth", "start_offset",
                     "score_mae", "regret_mae", "wrong_moves", "directed_moves"])
    for blocks, step, alpha, airbag in settings:
        for growth, elo_per_tenth, offset in product((0, 5, 10), (50, 150, 400), (0.0, -0.1, 0.1)):
            score, regret, wrong, moves = simulate(
                uniforms, blocks=blocks, max_step=step, alpha=alpha, emergency_step=airbag,
                growth=growth, elo_per_tenth=elo_per_tenth, offset=offset,
            )
            writer.writerow([blocks, step, alpha, airbag, growth, elo_per_tenth, offset, score, regret, wrong, moves])


if __name__ == "__main__":
    main()
