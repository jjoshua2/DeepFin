# Search: in-tree twofold repetition rule (`repetition_draw = in_tree_twofold`, #1581) vs the current rule, 64-sim strength check (registered, not launched)

Date: 2026-12-01. Status: registered. Nothing trains. The live run and its yaml are untouched.

**Code pin (to be pinned at launch).** The pin is the first main commit containing both #1593 (the search option) and
#1622 (the `--draw-rule` game rule), with extensions rebuilt from it. Before launch, a pre-launch amendment line here
records:
- that commit's sha;
- the sha256 and GNU build-id of the rebuilt `chess_anti_engine/mcts/_mcts_tree*.so`.

**Launch gate.** No leg is launched until the pre-launch amendment line (commit sha, `_mcts_tree*.so` sha256 and GNU
build-id) and the search-level reach amendment are both committed to this record on main. The operator runs both legs
from that exact sha with that exact `.so`.

Independently of this rule, the arena itself rejects the commands on a checkout missing #1593 or #1622:
- without #1593, `--cand-gumbel/--ref-gumbel repetition_draw=…` is an unknown override;
- without #1622, `--draw-rule threefold` is an unknown flag.

## Why

The current search rule (`any_twofold`) scores any position that occurred earlier in the game as an exact draw, the
first time the search reaches it. That includes game history from before the search root. Over the board, a position
that has occurred once before is not a draw: it needs a third occurrence. lc0's rule (`in_tree_twofold`) applies the
twofold shortcut only when the earlier occurrence is inside the search tree (at or after the root). A position that
only repeats pre-root history is searched normally, and is a draw only on a genuine threefold.

The owner ranked this the top fix: "anything that causes weird optimism or drawishness cannot be fixed with more
training". A search rule that misprices repetitions biases every stored target and every played move it touches, and
training cannot correct it.

The mechanism, per side:
- **Losing side.** The rule shows a repetition escape that does not exist on the board yet. That is optimism.
- **Winning side.** It sees the opponent's single repeat as a forced draw and steers away from lines that allow one.
  That is drawishness.

Option B1 of [the twofold-as-proven-draw record](2026-11-19-twofold-repetition-as-proven-draw.md) is the same rule.
That record makes a frozen target-side audit its decider and the arena a guard. This record is the arena reading the
owner asked for; it does not replace that audit.

## Reach (banked, CPU, read-only)

**Stored-row census, pool_G3 (962,267 rows, 48 shards).**
- 3.56 % of rows have at least one root move into a pre-root twofold.
- In 29.7 % of those rows, that move is the target's top move.
- The share of rows rises with game phase: 0.22 % before ply 40, 12.31 % from ply 120.
- **How the draws end** (full replay; bank `~/chess-artifacts/draw-audit-20261201/`, `termination_mix.json`):
  - 27,955 games; 14,117 draws = 8,233 tablebase-adjudicated + 5,884 natural.
  - The natural draws are 5,698 repetition claims (96.8 %), 150 fifty-move claims (clock 99) and 36 stalemates.
- **The repetition draws are mostly genuine.** The judge used Syzygy ≤ 6 men with the 50-move rule, else Stockfish at 100k nodes.
  - 94–95 % of final positions are within ±50 cp.
  - The side to move was clearly winning (≥ +300 cp or a TB win) in only 0.4–0.5 % (3/785, 4/776, 4/764).
  - So the labels are nearly clean, and the rule is not shown to cost won games there.
- **Play evidence that does fit #1581:**
  - a side at ≤ −150 cp with a twofold available played it 8 of 8 times (only 8 such chances in 1,800 sampled games);
  - a side at ≥ +150 cp played it 3 of 736.

Details are in the #1593 PR body.

**Search-level counterfactual** (`reach_search_1581.py`, below). **Amendment (2026-12-01): complete, 400 + 400 roots.** This is the pre-registered expectation for the arena. It does not change the deciding rule.
- **Sample:** 400 uniformly sampled stored roots each from pool_G3 and from fast-volume pool_G1 (a fixed sealed prefix of
  that live collect).
- **Method:** each root is re-searched with its collect's own gen_0000 net in the collect's search shape, under both
  rules, with the same rng, noise off and a cold tree.
- **Per root:**
  - whether the old rule left a pre-root twofold DRAW leaf in the tree;
  - the target TV between the two rules (share above 0.01);
  - whether the chosen move changed.

| Sample (400 roots each) | Rule fires (old rule leaves a pre-root twofold DRAW in the tree) | Target TV > 0.01 | Chosen move changed |
|---|---|---|---|
| pool_G3 | 37 = 9.2 % [6.8, 12.5] | 10 = 2.5 % [1.4, 4.5] | 0 = 0.0 % [0.0, 1.0] |
| fast-volume pool_G1 | 45 = 11.2 % [8.5, 14.7] | 27 = 6.8 % [4.7, 9.6] | 8 = 2.0 % [1.0, 3.9] |

Intervals are Wilson 95 % over roots.
- **Where it acts:**
  - At ply ≥ 80 the rule fires at 26/150 roots (pool_G3) and 35/143 (fast volume).
  - Before ply 40 it fires at 2/101 and 2/97.
  - The move changes at 0/150 and 4/143 of the ply ≥ 80 roots.
- **Depth.** The pre-root twofold sits directly at the root (a root move) in 10/400 and 11/400 roots. Elsewhere it is deeper in the tree.
- **Every TV > 0.01 and every move change occurs at a root where the rule fires.** Two roots, one per sample, show a TV of 0.003–0.004 with no recorded fire. That is below the threshold and unexplained here; it changes no count in the table.
- **Value shift.** Among roots where the rule fires, the mean root value shift (new minus old) is +0.0001 (pool_G3) and −0.031 (fast volume).
- **Limits of this sample:**
  - The roots are self-play positions from each collect's own net and search shape, not the arena's `sl_base` at 64 sims from `eval.pgn`.
  - The chosen move is the target's argmax on a cold tree.
  - So this bounds how often the rule can change a move. It is not a measured arena rate.

**Expected Elo effect: small.** The rule changes the chosen move at 0 of 400 pool_G3 roots (at most 1.0 %) and at 2.0 % of fast-volume roots. Those changes are concentrated in long endgames. Among the positions it touches, the draw audit finds clearly-won repetition draws in only 0.4–0.5 %. A true effect of 1–2 Elo is the plausible size.

**What 12,800 games can and cannot detect.**
- The interval half-width is about ±4.6 Elo (about ±5), so SE ≈ 2.35 Elo.
- **Can:** an effect of roughly ±6.6 Elo or more is detected about 80 % of the time (2.8 SE). An effect of ±4.6 Elo or more is detected about 50 % of the time.
- **Cannot:** an effect of 1–2 Elo will almost always read **not resolved**. That outcome means "smaller than about ±5 Elo, sign unknown", not "no effect". Distinguishing it would take roughly 10–40× the games.
- The rule in the next section is unchanged by this amendment.

## Arms, control, settings

- **Arm:** `sl_base.pt` searching with `repetition_draw=in_tree_twofold`.
- **Control:** the same file searching with the default `any_twofold`. The two seats differ only in that one search
  option (`--cand-gumbel` / `--ref-gumbel`).
- **Net:** `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt`, sha256 `a39f900c944477c4…`. It is the same file on
  both seats, so there is no net confound.
- **Settings:**
  - 64 sims, `matched_sims`, search shape `training`, no Gumbel noise, compile off;
  - the pilot's `eval.pgn` (4,000 openings), 16 opening plies, max plies 600 scored as a draw on reaching them
    (`--on-max-plies draw`; the count is reported in reading 2);
  - the production Syzygy pair.
- **Games:** 12,800 in two seat legs of 6,400 games (3,200 colour-swapped pairs) each, at seed 2026120181. Both legs use
  the same seed, so pair id p is the same opening in both legs.
  - Leg A: arm = candidate.
  - Leg B: arm = reference.
- **What the arena cannot see:** it searches cold trees, so the #1593 reuse invalidation is not exercised. The rule
  itself acts at every root that has game history.
- **Game rule: fixed, and the same in both arms.** Both legs pass `--draw-rule threefold`, the owner's choice in
  #1622: a game is drawn by a genuine threefold or at clock 100. It is not the old auto-claim of a threefold-making
  move (#1604). Only the **search** rule varies (`any_twofold` vs `in_tree_twofold`), so the readout has one variable.
  The rule is pinned explicitly rather than taken from #1622's default, so a later default change cannot move it, and
  the arena's resume fingerprint refuses a log written under a different `--draw-rule`.
- **Registered expectation: modest.** The rule changes play at about 3.6 % of stored positions, concentrated at ply
  ≥ 80, and the labels it touches are nearly clean. Clearly-winning repetition draws are 0.4–0.5 % of repetition
  draws, and repetition draws are 5,698 of 27,955 games (20 %). So the label damage is about **0.1 % of games**,
  against 3.6 % of stored rows touched. A point estimate near 0 is the likely outcome; the rule below does not change
  because of that.

## The ONE deciding yardstick

```bash
SL=$HOME/chess-artifacts/operations/rl-run1-pilot/sl_base.pt
OUT=$HOME/chess-artifacts/arena-repetition-draw-1581; mkdir -p "$OUT"
TB="$HOME/projects/chess/data/syzygy_3-4-5:$HOME/projects/chess/data/syzygy_6"
COMMON="--candidate $SL --reference $SL --sims 64 --games 6400 --mode matched_sims --search-shape training \
  --no-gumbel-noise --openings $HOME/chess-artifacts/operations/rl-run1-pilot/openings/eval.pgn --opening-plies 16 \
  --max-plies 600 --on-max-plies draw --draw-rule threefold --syzygy $TB --compile off --seed 2026120181 \
  --out $OUT/results.jsonl"
# Leg A: arm = candidate. Same file on both seats, so the PGN names must be given (else SystemExit).
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --cand-gumbel repetition_draw=in_tree_twofold \
  --pgn-candidate-name sl_base+in_tree_twofold --pgn-reference-name sl_base+any_twofold \
  --label rd1581_A --games-out $OUT/A.games.jsonl --pgn-out $OUT/A.pgn
# Leg B: arm = reference (same seed => same openings, seats swapped; the names follow the arm).
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --ref-gumbel repetition_draw=in_tree_twofold \
  --pgn-candidate-name sl_base+any_twofold --pgn-reference-name sl_base+in_tree_twofold \
  --label rd1581_B --games-out $OUT/B.games.jsonl --pgn-out $OUT/B.pgn
PYTHONPATH=. python scripts/arena_seat_balanced_pool.py --arm $SL \
  --a-games $OUT/A.games.jsonl --a-result $OUT/results.jsonl --a-label rd1581_A \
  --b-games $OUT/B.games.jsonl --b-result $OUT/results.jsonl --b-label rd1581_B --out $OUT/pool.json
```

Read `pool.json` → `result.pooled.elo_ci95`; the arm is the `in_tree_twofold` seat.

**Runnable as written (CPU proof, 2026-12-01).** The commands above were run with these substitutions only:
- `$SL` = a tiny 1-layer net;
- `--games 4` and `--device cpu`;
- a scratch `$OUT`.

They ran from a local merge of #1593's head `54465fb9d` with #1622's head `fcfb12a2c`, with extensions rebuilt.

Results:
- Both legs played to completion (exit 0), and the PGN headers carry the arm's `repetition_draw` per seat.
- `read_endings_1581.py` ran on the two PGNs.
- The pool refuses a CPU row only for `eval_max_batch_realised is null`. That field is set only by the CUDA evaluator
  hoist, so the GPU run has it. With that one field filled in a scratch copy, the pool passed every other check and
  produced `elo_ci95`.
- A relaunch without `--resume` refused the existing log. With `--resume` it reported `RESUMED 2 complete pairs …
  nothing left to play` and re-scored.

**Pre-committed rule** (12,800 games, final, no interim look):

| Reading | Verdict |
|---|---|
| LB95 > 0 | **adopt**: `in_tree_twofold` is stronger at 64 sims. |
| UB95 < 0 | **reject**: `in_tree_twofold` is weaker at 64 sims. |
| Otherwise | **not resolved at 12,800 games**: quote the interval (about ±4.6 Elo at the measured match-scale SE). |

"Adopt" licenses a separate production change: flip the default, or set the option in the RL collect. That change gets
its own record. A one-data-affecting-change window applies to it, because the rule moves the stored targets of the
3.6 % of rows above.

## Second pre-registered reading: how games end, per arm (reported, not deciding)

```bash
python3 ~/chess-artifacts/repetition-draw-1581/read_endings_1581.py \
  --a-pgn $OUT/A.pgn --b-pgn $OUT/B.pgn --out $OUT/endings.json
```

The script replays each game from its PGN start (the post-book FEN). It classifies each ending with the draw audit's
own classifier, `replay_games.py` `classify`, loaded from the audit bank with its sha256 `52bcc1e8…` pinned and
refused if changed. The arena's `syzygy` and `max_plies` terminations map to the audit's `tb_adjudication` and
`unresolved_cap`. The arm's side comes from the `WhiteSearch`/`BlackSearch` header that
carries `repetition_draw=in_tree_twofold`; the script refuses a game where that is ambiguous, and refuses a leg whose
pair ids do not each have two games. It reports:
- **R2a:** draw rate, repetition-ending rate (any `threefold*` class; under `--draw-rule threefold` only
  `threefold_genuine` occurs, and fifty-move endings are `fifty_genuine` at clock 100) and max-plies rate, over all
  12,800 games and per leg, plus the arm's and the base's win rates. In a head-to-head match these are properties of
  **the match**, not of an arm. The per-arm readings are R2b and R2c; per-arm rates would need arm-vs-arm and
  base-vs-base legs, which are not registered.
- **R2b:** repetition endings **entered** by the arm vs by the base, where "entered" means the side whose move
  produced the final position. The claimant (the side to move at the end) and the full ending-class table are
  reported too.
- **R2c:** draw rate and repetition rate **when ahead**: among games whose final material favours side X by ≥ 3
  (P1 N3 B3 R5 Q9), for X = arm and X = base.
- 95 % intervals for the arm-minus-base differences of R2b and R2c, by a bootstrap over `PairId`. A key holds the
  same opening's four games.

**Expected direction under the hypothesis.** It is stated before the run, and a contrary sign is reported as such.
- The arm should enter fewer repetitions than the base when it is the side that is worse: it no longer sees a
  pre-root repeat as a free draw.
- When ahead, the arm should draw less often than the base (R2c).
- The match draw rate (R2a), a property of the match, has no expected sign. The base escapes into repetitions the arm would allow, and the arm
  may now find real threefold escapes the base misjudges.

None of these readings can override the Elo verdict. A draw-rate shift with an unresolved Elo is reported as
"behaviour changed, strength not resolved".

## Next step if the match is not negative (registered here, not launched)

If the verdict is not "reject" (that is, UB95 ≥ 0), the next experiment is one generation collected with the option on
vs the same generation with it off:
- the same recipe: SL base, the fast-volume G1 collect and trainer settings, rows once, the same recal;
- the only difference is `simple_rl_loop.py collect --repetition-draw in_tree_twofold`;
- each baked net is judged at 64 sims, 12,800 games, against the other. The same rule applies: LB95 > 0 better,
  UB95 < 0 worse, else not resolved;
- with the mechanism readings: the census above on each arm's collect, the draw-ending mix, and the endings reading on
  the match.

It needs its own record with the exact commands before any collect compute.

## Cost and recovery

- **Cost:** about 2.5 GPU-h. Basis: phase B's 64-sim seats took 4,534–4,587 s per 6,400 games. The reading script is
  CPU only.
- **Recovery:** nothing trains, and no live state, banked file or yaml changes. To stop, kill the arena process.
  Relaunch the same leg's command **with `--resume` appended**. It checks the log's recorded settings (a mismatch,
  including another `--draw-rule`, is refused), keeps the finished pairs and plays only the rest. Without `--resume`
  an existing log is refused.
  Production is unaffected whatever the verdict, because the default stays `any_twofold` until a separate change.

## Bank

`~/chess-artifacts/repetition-draw-1581/`:
- `read_endings_1581.py` (sha256 `faa85b830d93dcad…`). Fixture-checked on a constructed pair of legs: entry and claimant
  attribution, material sign, the classifier pin and leg refusal.
- `reach_search_1581.py` (sha256 `6647a33c3d7cbef1…`; resumable, one thread) and its outputs: per-row observations keyed by shard, row, game id and
  ply, with FEN.
  - `reach_search_pool_G3.rows.jsonl` (sha256 `5cf35442c573bcc9…`) and `reach_search_fast_volume_G1.rows.jsonl` (`ccd2e5ff1f8163d6…`), 400 rows each.
  - The fixed samples are in `*.sample.json` and the summaries in `*.summary.json`.
  - pool_G3 was resumed once from its banked rows, at 220 of 400; no row was redone or skipped.

## Readout

Not launched.
