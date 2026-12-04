# RL: does the claimable-vs-threefold game-end rule difference explain G1's lost gain at 256 sims? Claimable-rule counterfactual on the banked threefold games (EXPLORATORY, 2026-12-04)

**EXPLORATORY.** This was not pre-registered and has no rule. It is a CPU analysis of games already banked. Nothing ran
on the GPU. It was commissioned after an owner question, quoted verbatim:

> "it seems like it could just be because we changed the draw rule and our nets were trained to think draws will happen
> so more search probably hurts them since they find ways to turn losses into draws that actually were fake and are
> losses now instead of draws?"

**Short answer, scoped to EVAL rows 0–999:**
- The claimable rule would have changed about 1 % of these games' results.
- Re-scoring those games leaves the depth effect where it was. D = Elo(64) − Elo(256), paired by opening, is
  **+17.33 [+8.43, +26.32]** under the claimable accounting, against the registered **+16.63 [+7.38, +25.62]**.
- G1 vs the SL base at 256 sims moves from +1.48 to +0.96.
- **What this cannot see.** The accounting sees only games in which a claimable position actually arose on the board.
  The search's own belief that a repetition is a draw is the same under both game rules, and it can steer play
  without any claimable position arising. That is the untested part of the owner's hypothesis; see part 3 below.

The two draw rules (code: `chess_anti_engine/utils/claimable_outcome.py:83-96`):
- **claimable:** the side to move claims automatically, even when winning, as soon as a claim exists. That is
  python-chess `outcome(claim_draw=True)`: the position occurred a third time, or a legal move would make a third
  occurrence, or the fifty-move claim is available.
- **threefold:** the position has actually occurred three times, or the clock is 100.

## Inputs (all banked, read only)

| Read | Bank | Games | Draw rule | Sims | Seed |
|---|---|---:|---|---|---|
| 256 sims | `D2/run/arenas/d256_c0*_{A,B}` | 4,000 | threefold | 256 v 256 | 2026113051 |
| 64 sims, replicate 1 | `DL/run/arenas/d64_c0*_{A,B}` | 4,000 | threefold | 64 v 64 | 2026113051 |
| 64 sims, replicate 2 | `DL/run/arenas/d64r2_c0*_{A,B}` | 4,000 | threefold | 64 v 64 | 2026120402 |

- All three reads are G1_baked vs the SL base on the same 1,000 opening units: EVAL rows 0–999, both seats and both
  colours.
- Pin `6591d9780`. Both seats search with `repetition_draw=any_twofold`, per the PGN `WhiteSearch` / `BlackSearch`
  tags.
- Registered verdicts: `D2/` [`c3111919`] (256-sim read) and `DL/run/readout.json` [`3a221181`] (ladder).

## Method

Script: `DC/claimable_counterfactual.py` [`aa885ca0`]. It is CPU only, uses 6 processes and takes about 2 min.

1. **Replay from the arena's own start.** Each game starts from the JSONL row's `opening_root_fen` and pushes
   `opening_uci`, the opening history the arena also holds. The script asserts that this reaches `start_fen`. It
   then pushes the PGN's played moves.
2. **Binding.** The PGN game (by `PairId` / `PairHalf`) is bound to the last JSONL game row of the same pair by the
   arena's own `played_uci_sha256` (`scripts/arena_standard.py:193-198`). The script also asserts that the result,
   the plies and the `DrawRule` tag (threefold) agree. All 12,000 games bound.
3. **First claimable position.** The arena checks the game-end rule before every move. All 12,000 games ran the
   rolling loop (`loop: "rolling"` in every game row), which checks it at `scripts/arena_standard.py:2788`. So the
   script checks `outcome_claim_draw` at every position before the game's last, and stops at the first one that is a
   draw. It cross-checks that position against python-chess's own
   `board.outcome(claim_draw=True)`; the two always agreed.
4. **Counterfactual score.** A game with such a position is scored as a draw; every other game keeps its result. Play
   after that position would not have happened. **This is an accounting of results, not a replay.**
5. **Estimate.** E per read is the seat-balanced per-opening excess from G1's side, as in the registered reads, times
   1600 / ln 10. D = E(64, two replicates averaged by opening) − E(256), paired by opening. The bootstrap is over
   1,000 openings, B = 20,000, seeds 20261206 (E) and 20261207 (D). The registered D is re-bootstrapped here with
   the same seed for a like-for-like comparison: [+7.64, +25.67] (the registered bootstrap reads [+7.38, +25.62]).

Outputs:
- `DC/out/summary.json` [`a18f7038`];
- `DC/out/per_game.jsonl` [`b5873f1b`]: one row per game, with the claim position's FEN, kind, claimer, the move
  into it, the next move and the plies after it;
- `DC/SHA256SUMS` [`60a1eb76`].

## Results

### (a) Decisive games the claimable rule would have drawn

| Read | Decisive games | Would be drawn | G1 lost (seat A / B) | SL lost (seat A / B) |
|---|---:|---:|---|---|
| 64 sims, replicate 1 | 2,256 | 49 (2.2 %) | 26 (13 / 13) | 23 (15 / 8) |
| 64 sims, replicate 2 | 2,311 | 41 (1.8 %) | 21 (10 / 11) | 20 (9 / 11) |
| 256 sims | 1,829 | 44 (2.4 %) | 19 (6 / 13) | 25 (16 / 9) |

- Every one is a claim by move: a legal move would have made a third occurrence. None is a fifty-move claim.
- None had six or fewer pieces at the claim position. No game in any read ever searched a root with six or fewer
  pieces (fact 2).

### (b) Drawn games that the claimable rule would have ended earlier

| Read | Drawn games | Claimable earlier | Median plies earlier | Fifty-move claims | Side to move then repeated |
|---|---:|---:|---:|---:|---:|
| 64 sims, replicate 1 | 1,744 | 669 | 1 | 6 | 460 |
| 64 sims, replicate 2 | 1,689 | 625 | 1 | 10 | 428 |
| 256 sims | 2,171 | 800 | 1 | 10 | 562 |

These are almost all the claim one move before the actual threefold. The result is the same either way.

### (c) Counterfactual claimable score (an accounting of results, not a replay)

| Read | G1 W / D / L actual | Counterfactual | E actual (registered) | E counterfactual [95 % bootstrap] |
|---|---|---|---|---|
| 64 sims, replicate 1 | 1,244 / 1,744 / 1,012 | 1,221 / 1,793 / 986 | +20.15 | +20.41 [+12.33, +28.58] |
| 64 sims, replicate 2 | 1,248 / 1,689 / 1,063 | 1,228 / 1,730 / 1,042 | +16.07 | +16.16 [+8.16, +24.15] |
| 64 sims, pooled | 2,492 / 3,433 / 2,075 | 2,449 / 3,523 / 2,028 | +18.11 | +18.28 [+12.20, +24.32] |
| 256 sims | 923 / 2,171 / 906 | 898 / 2,215 / 887 | +1.48 | +0.96 [−5.99, +7.90] |

- **Depth difference D = E_64 − E_256, paired by opening:**
  - claimable accounting: **+17.33 [+8.43, +26.32]** (normal [+8.23, +26.43]);
  - registered (threefold): **+16.63 [+7.38, +25.62]**.
- So under this accounting the rule × depth interaction is about −0.7 Elo.
- Draw rates under the claimable accounting are 0.448 / 0.433 / 0.554, against 0.436 / 0.422 / 0.543 actual.

### (d) The flipped decisive games

| Read | Plies from claim to end: median (q25–q75; min–max) | Within 20 plies | Claimer (side to move) was the eventual winner, so the loser made the move into the claim position | That move made a twofold: loser / winner |
|---|---|---:|---:|---|
| 64 sims, replicate 1 | 44 (33–70; 7–156) | 12 % | 29 / 49 | 15 / 14 |
| 64 sims, replicate 2 | 50 (28–63; 9–116) | 10 % | 25 / 41 | 18 / 12 |
| 256 sims | 55.5 (41–84; 9–206) | 9 % | 27 / 44 | 17 / 14 |

The claimer column and "the move into the claim position was the loser's" are one fact: the claimer is the side to
move, so the last mover is the other side.

- In a flipped decisive game the side to move at the claim position never played the repeating move. If it had, the
  threefold game would have ended there. This holds by construction.
- The eventual winner was the side to move, and so declined the repetition, in about 60 % of these games. In the
  rest the eventual loser declined it.
- The loss came a median 44–55.5 plies after the claim position. Few losses came soon after.
- These columns describe only the 134 flipped games. They do not bear on play steered by the search's repetition
  belief when no claimable position arose (part 3).
- **Root values are not logged.** Neither the PGN nor the JSONL carries per-move values, so the losing side's value at
  the claim position cannot be read.

## Facts from code and manifests

On main (`95b23067e`), each file cited here is identical to the pin `6591d9780` (`git diff` empty for these paths).

1. **The search's repetition rule ignores the draw rule.**
   - `GumbelConfig.repetition_draw` defaults to `any_twofold` (`chess_anti_engine/mcts/gumbel.py:53-61`, `:530`).
   - In the C search a position that occurred *anywhere* earlier, game history included, is terminal with Q 0 and
     `SOLVED_DRAW` (`chess_anti_engine/mcts/_search_terminal.h:59-72`).
   - All 12,000 games here searched with `any_twofold` on both seats. At G1's collect pin `d08b03adb` the same rule
     held, before the option existed (`chess_anti_engine/mcts/_search_terminal.h:66` at that pin).
2. **What `--draw-rule` reaches:**
   - the arena's game-end check, in the rolling loop these games ran (`scripts/arena_standard.py:2788`);
   - Syzygy adjudication there (`:2791-2795`);
   - the rule50-aware Syzygy probe inside search (`scripts/arena_standard.py:4396`;
     `chess_anti_engine/tablebase.py:1049`, `:1137`, `:1147-1148`). That probe acts at tree nodes, root or leaf, with
     six or fewer pieces.

   It does not reach the MCTS repetition rule or the network.
   - **No game ever searched a root with six or fewer pieces:** 0 of 12,000 (`DC/check/six_man_roots.json` [`5d398ad4`],
     script `DC/check/six_man_roots.py` [`97978a20`]; bank checksums `DC/SHA256SUMS.v2` [`78fc8c34`], v1
     unchanged). Entering six or fewer pieces takes a capture, so the clock is 0, and the arena adjudicates such a
     position at once.
   - **What remains, not checked:** a leaf with six or fewer pieces below a larger root, at a positive clock. There
     the DTZ draw bound applies under threefold only (`tablebase.py:1147-1148`). Its clock is at most the depth since
     the in-tree capture, so it needs |dtz| + clock ≥ 101: long-DTZ endings deep in the tree. That is rare and was
     not checked.
   - So up to the first claim position, a game played under claimable is the same game in distribution as one played
     under threefold, apart from the RNG stream and that leaf residual.
   - **The winning-root prune is rule-blind too.** At a root the search values as winning, it drops any move after
     which the opponent *could claim* a draw (`chess_anti_engine/mcts/gumbel_c.py:1686-1700`;
     `chess_anti_engine/encoding/_lc0_ext.c:794-795`). That is the claimable semantics, applied the same way under
     both game rules.
3. **G1's collect ended games on a claimable draw, and its value target is outcome only.**
   - The collect's manifest (`FV/run/pool_G1/gen_0001/collect/manifest.json`) records git `d08b03adb`, which predates
     #1604. It has no `draw_rule` field. Syzygy is set, with `syzygy_outcome_mode rule50_match_v1`.
   - On that strict route the per-step scan ends a game on `outcome_claim_draw`
     (`chess_anti_engine/selfplay/strict_tb.py:229` via `chess_anti_engine/selfplay/manager.py:84`, both at
     `d08b03adb`).
   - main reads such a record the same way: no field plus Syzygy means claimable
     (`chess_anti_engine/utils/claimable_outcome.py:162-170`).
   - G1 trains its value on game outcomes only (`2026-11-29-rl-fast-volume-proof.md`, its "The recipe" and
     "Training" bullets).
     So **G1's value labels are claimable-rule outcomes.** The collect's manifest stats read `draw_rate` 0.337 and
     `tb_adjudicated_share` 0.480.
4. **The SL base's value target is teacher search WDL**, not game outcomes (`search_wdl_frac` 1.0; evidence log
   Table 4 I25). No game-end draw rule enters it directly. The records I read do not state the draw rule of its
   corpus games.
5. **What the network sees.** The input carries one repetition plane per history slot, eight slots
   (`chess_anti_engine/encoding/lc0.py:61`). Each plane is a binary "occurred before" flag, not a count (Python twin
   `:239`). There is no draw-rule input.

## The owner's hypothesis, part by part

1. **"The rule change removed the gain": not supported.**
   - Under threefold on this slice, G1 − SL is +18.11 [+12.01, +24.21] at 64 sims (the registered ladder) and +1.48
     at 256.
   - The gain is present under threefold at 64 sims and absent at 256. The rule alone does not remove it.
2. **"Trained to think draws will happen": the labels are claimable, but the mismatch is small.**
   - G1's value labels are claimable-rule outcomes (fact 3).
   - On these games the two rules disagree on 1.8–2.4 % of decisive results and about 1 % of all results.
     Otherwise they end draws a median one ply apart. The label mismatch the rule change could create is that small.
   - **Not measured:** whether G1's value differs from the SL base's specifically on positions that have occurred once
     before. Root values are not logged, and no ruler restricted to such positions has been run.
3. **"Deeper search turns losses into fake draws": fake draws the claimable rule would have granted are few and
   evenly split. The search's own twofold-as-draw belief is NOT measured here.**
   - **What this accounting sees:** games in which a claimable position actually arose on the board.
     - At 256 sims only 44 of 4,000 results would flip, and the loser splits evenly: G1 19, SL 25.
     - In those games, 27 / 44 claimers were the eventual winner. The losses came a median 55.5 plies after the claim
       position.
     - Rescoring them moves G1 at 256 sims from +1.48 to +0.96, and D from +16.63 to +17.33.
   - **What it cannot see at all.** The owner's mechanism can act without any claimable position arising:
     - The search scores any twofold, game history before the root included, as a proven draw (fact 1).
     - The winning-root prune treats a position where the opponent could claim as a draw (fact 2).
     - A side can steer toward a line its search values as a draw; the opponent deviates, and the game is lost much
       later with no claimable position ever on the board.
     - Both beliefs are identical under the two game rules. They ran the same in the claimable 64-sim read and in both
       threefold reads, so this counterfactual cannot measure them at 64 or at 256 sims.
     - Table (d) covers only the 134 flipped games and does not bear on this pathway.
   - **So the any-twofold question is the untested part of the owner's hypothesis** (see "Not run").

## Limits

- **Accounting, not replay.** Play after the claim position would not have happened under claimable.
- **Why pre-claim play is the same in distribution.** That holds only because the search does not read the draw rule
  (fact 2). No game ever searched a root with six or fewer pieces. The ≤ 6-man leaf residual at a positive clock
  (|dtz| + clock ≥ 101) was not checked, and the RNG stream would differ.
- **Only the rule difference is measured.** The search's own repetition-as-draw belief (any-twofold, and the
  reply-claim prune) is the same under both rules. This analysis cannot see it.
- **Scope.** EVAL rows 0–999 only: d4 519, c4 348 and 133 other first moves, no 1.e4 or 1.Nf3. One pin.
- **Size.** The 256-sim read is 4,000 games, and the intervals above are its intervals.
- No rule was registered, so nothing here is a verdict.

## Not run (named, not registered)

- **G1 vs the SL base under `--draw-rule claimable`, at 256 and at 64 sims, on the same openings and pin.**
  - Cost: about 4.3 GPU-h (about 3.3 + 0.95).
  - Predicted from this accounting: E_256 ≈ +1, interaction ≈ −0.7.
  - It would confirm this directly and is available if the owner wants that. The coordinator ranked it below the L3
    depth ladder (#1768).
- **The untested part of the owner's hypothesis: the search's any-twofold rule.**
  - The search scores ANY twofold, game history included, as a proven draw, while games end only on a genuine
    threefold (owner decision 12-01: TCEC-style rules).
  - Whether that mismatch costs strength at depth is a search-rule question. The rule applies to both nets' searches,
    but whether it costs them equally is not measured. Each net's cost depends on its own values near repetitions, and
    G1's values were trained on claimable outcomes from games played with that search.
  - The draw rate rose from 0.429 to 0.543 between 64 and 256 sims on this slice.
  - What exists:
    - the 2026-11-19 investigation ([twofold record](2026-11-19-twofold-repetition-as-proven-draw.md); evidence log
      Table 2, "Twofold repetition footprint");
    - the 64-sim strength check of lc0's in-tree rule (`repetition_draw = in_tree_twofold`, #1581;
      [record](2026-12-01-repetition-draw-in-tree-strength-check.md)), registered and not launched.
  - No reading at 256 sims exists. The #1581 check's launch and add-on 256-sim legs are being prepared now (separate
    PRs).

## Reproduce

```bash
cd <a checkout of main at 95b23067e or later>
CUDA_VISIBLE_DEVICES= PYTHONPATH=. CF_PROCS=6 python3 ~/chess-artifacts/operations/rl-g1-drawrule-counterfactual-20261204/claimable_counterfactual.py <new out dir>
```

Refs: the G1 depth ladder (#1762) and the 256-sim read (#1751).
