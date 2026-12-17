# 2026-12-17 · VGM · Does the square-root-weighted net play at least as well as the per-position net?

**Registration, before any game.** One direct match between two saved nets. No training. It does not reopen the gated
Stage 2 of the [weighting record](2026-12-15-rl-scratch-value-game-length-weighting.md), whose verdict (sqrt NEUTRAL,
no match earned) stands. The owner asked for this match separately, with the adoption rule below.

## Question and arms

The weighting screen trained three copies of VA50 on the same ten sources with the same seed and update count. They
differ only in the per-row weight of the WDL loss. This match plays two of the resulting averages.

| Seat | Net | SHA256 |
|---|---|---|
| candidate | `arm_sqrt/model_avg.pt` (weight 1/√n per row of a game with n value rows) | `2da2d2c0bacaae3ba4e879d3dbcd9d34ef14d07f3dbdb04437cd3989de345249` |
| reference (control) | `arm_position/model_avg.pt` (weight 1, today's loss) | `c125d7b7a482aa61718aa98b1ec2e015a43d19c12aab1f7b4da16347f8fc0cd5` |

Hypothesis: the screen found sqrt slightly better per game (−0.000326 nat) and slightly worse per position (+0.001336
nat), both small, so the expected strength difference is near zero and its sign is unknown.

## Deciding rule (owner's, fixed before the match)

The yardstick is the match at **256 simulations**: 800 opening pairs, 1,600 games, pentanomial Elo, candidate minus
reference. Openings are book lines of up to 16 plies; about 7% of the sampled lines have only 4.

- **ADOPT** sqrt weighting in the next registered scratch recipe if the point estimate is **≥ 0 Elo**, whether or not
  its interval crosses zero.
- **KEEP** per-position weighting if it is below 0.
- **UNREAD** if the match is missing or invalid (below). UNREAD is not zero and adopts nothing.

The match at 100 simulations (400 pairs, 800 games) is reported and decides nothing.

This is a choice rule, not a strength claim. If the two nets were equal it would adopt slightly more than half the time. An ADOPT
whose interval crosses zero must be reported as "adopted, not resolved". It covers one replay of ten generations from
VA50 at WDL rate multiplier 0.25; training-seed variance is outside the interval. Adoption changes no production
setting and no running line.

## Search settings

`--search-shape training` alone takes its search from the production config, which has `c_scale` 0.1. The scratch loop
collects at `c_scale` 1.0, so the Stage 2 command in the weighting record would have measured a search these nets never
train with. Both seats here get the loop's own values, the same overrides, cap, temperature and concurrency as every
earlier scratch direct match (for example VG against VA).

## Command

`W` is a clean detached worktree at `35cdeb620dfd9ec7160644845a917ddfb4a116f2` (the revision that trained both nets)
with both native builds already verified, `PY` the CPython 3.10 training interpreter, `S` the saved screen directory,
`OPEN` the openings directory of `run_VS3`, `TB` its recorded Syzygy pair, `O` a new directory outside the bank.

```bash
set -euo pipefail
[[ ! -v CAE_ALLOW_BUSY_GPU && ! -v CAE_GPU_GATE_PASSED && ! -v CAE_GPU_GATE_TEST && ! -v CHESS_ANTI_ENGINE_LIVE_CONFIG ]]
: "${W:?}" "${PY:?}" "${S:?}" "${OPEN:?}" "${TB:?}" "${O:?}"
cd "$W"
[[ "$(git rev-parse HEAD)" == 35cdeb620dfd9ec7160644845a917ddfb4a116f2 && -z "$(git status --porcelain)" ]]
mkdir "$O"
cp "$S/arm_sqrt/model_avg.pt" "$O/sqrt.pt"
cp "$S/arm_position/model_avg.pt" "$O/position.pt"
sha256sum --strict -c <<EOF
2da2d2c0bacaae3ba4e879d3dbcd9d34ef14d07f3dbdb04437cd3989de345249  $O/sqrt.pt
c125d7b7a482aa61718aa98b1ec2e015a43d19c12aab1f7b4da16347f8fc0cd5  $O/position.pt
067675c264fb6b88251a2afdcdb298a720646a19b26aa1a90e7ca779eaf2a4de  $OPEN/eval.pgn
EOF
G=c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold
for cell in 256:1600 100:800; do
  sims=${cell%:*} games=${cell#*:} rc=0
  PYTHONPATH="$W" "$PY" -u scripts/arena_standard.py --mode matched_sims --search-shape training \
    --sims "$sims" --games "$games" --openings "$OPEN/eval.pgn" --opening-plies 16 \
    --max-plies 600 --on-max-plies draw --draw-rule threefold --temperature 0.1 \
    --cand-gumbel "$G" --ref-gumbel "$G" --no-gumbel-noise --compile off --syzygy "$TB" \
    --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed 2026121502 \
    --candidate "$O/sqrt.pt" --reference "$O/position.pt" --label "vgm-sqrt-vs-position-$sims" \
    --out "$O/match_$sims.jsonl" --games-out "$O/match_${sims}_games.jsonl" --pgn-out "$O/match_$sims.pgn" \
    > "$O/match_$sims.log" 2>&1 || rc=$?
  echo "$rc" > "$O/match_$sims.rc"
  [[ $rc == 0 ]]
done
```

## Validity

Each match is valid only if `match_<sims>.rc` contains 0 (the arena process's own exit code) and its one result row shows: the two SHA256 values above on the right
seats, the openings SHA256, `truncated` false, `resumed_pairs` 0, `game_log_agrees` true, the registered number of games
and pairs, the simulations on both seats, seed 2026121502, `draw_rule` threefold, and for both seats `c_scale` 1.0,
`c_visit` 50, `topk` 16, `policy_temp` 1.0 and `in_tree_twofold`. Games scored as draws at the 600-ply cap
(`max_plies_unresolved`) are reported; more than 16 at 256 simulations, or more than 8 at 100, makes that match invalid.

The rule reads the `elo` field of the 256-simulation row. Before the verdict, a separate reader recomputes the
pentanomial counts, score and Elo from the game log. Any disagreement makes the match invalid.

## Budget and recovery

About 0.7 GPU-hours (an earlier 400-game match at 256 simulations took 453 s), under 1 GiB of disk. The arena's own
GPU gate must pass; no bypass. A gate refusal before the first game may be retried. A match that dies after its first
game is kept and rerun whole in a new directory, never resumed or pooled. The result is read once, after both matches end.
