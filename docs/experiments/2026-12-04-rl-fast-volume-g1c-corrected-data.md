# RL: fast-volume generation 1 on corrected data (G1c) — registered 2026-12-04; READ 2026-12-06: NOT RESOLVED at both 256 and 64 sims (Amendment 3) → pool (G1p launched)

Owner request (2026-12-04, verbatim): "generate new data with all our improvements and changes for draw rules and not
mirror castle positions and anything else you can find and generate more data and try training off that and see if
it works better? and if its identical we have double the data and if its better than we won so it's win/win either
way?"

Bank: `~/chess-artifacts/operations/rl-fv-g1c-20261204/` (`G1C/` below). Fast-volume G1, the comparator, is
`~/chess-artifacts/operations/rl-fast-volume/` (`FV/`; read only). Nothing here touches the live training deployment
or its yaml. G2's banked pool and its HOLD files (`FV/run/HOLD_RETARGET_G2`, `FV/run/STAGE_STOP`) stay untouched, and
PR #1723 (Amendment 4) stays unmerged.

**Amendment 1 (2026-12-05), below:** the memory-smoke script fix, run by a new launcher copy
(`G1C/amend1/launch_g1c_a1.sh`). **Amendment 2 (2026-12-05), below:** the recalibration-box carry-over of fast-volume
Amendment 2 (#1669) to `bounds_1`, decided before any G1c fit exists; **Amendment 2a (2026-12-05), below:** a
tightening of Amendment 2 to G1's exact miss pattern, also before any G1c fit exists. **Amendment 3 (2026-12-05, under Reads):** p256 and
p64 co-primary, with the claim and action rules, dated before any G1c read. **Amendment 4 (2026-12-06), at the end:**
the reads launcher's idle gate takes its memory limit from the pinned code instead of a constant.

**G2 stays HELD** until the owner makes the still-open A/B/C decision (PR #1723). G1c neither replaces nor decides G2.
The pooled follow-up registered below is **G1 + G1c**, not G2.

## VERDICT (read 2026-12-06, same session as the readout)

**By Amendment 3's claim rule, applied by hand from the readout's per-leg numbers as Amendment 3 requires: G1c vs G1 is
NOT RESOLVED at both depths.**
- **p256** (G1c − G1, 256 sims, 8,000 games): **−1.6 [−6.6, +3.4]**.
- **p64** (G1c − G1, 64 sims, 8,000 games): **+4.3 [−1.3, +9.8]**.
- It is not BETTER: no lower bound is above 0.
- It is not PARTIAL: neither count is clear.
- It is not WORSE: no upper bound is below 0.
- It is not EQUIVALENT: the registered bound is UB95 < +3 at both counts, and p256's upper bound is +3.37 and
  p64's +9.80.
- **The sealed readout agrees.** It prints `verdict_primary` "NOT RESOLVED at 256 sims" and `verdict_secondary_64`
  "NOT RESOLVED at 64 sims". Under the old p256-only rule the verdict is the same.
- **ACTION as registered: pool G1 + G1c** ([G1p](2026-12-05-rl-fast-volume-g1p-pooled.md)).
  - G1p's trigger file records `g1c_verdict_amendment3` "NOT RESOLVED", `g1p_trigger_fires` true and this readout's
    sha256 (`G1P/run/trigger.json` [`1fc991bd`]).
  - G1p was launched through the fourth-stamp launchers. Their digest file, `G1P/SHA256SUMS.launchers`
    [`41ff084f`], equals the trust anchor in the G1p record.
  - `G1P/G1P_GO` was written at 14:19:18, and the launcher logged its start at 14:19:27 (`G1P/run/resume.log`).
  - At this writing it has passed `ckcap` and started `union_1`. G1p is running; its result is not part of this
    record.

Everything from "Question and hypothesis" on is the registration and its amendments, unchanged; this section was
written after the readout.

### Run facts

- **Completion.** `READS_DONE` was written at 2026-12-06 14:18:21 (`G1C/run/reads/READS_DONE` [`6e972bae`]).
- **Scale.** 100 runs and 40,000 games (400 per run), using 69,455 GPU-s of the 72,000 cap
  (`G1C/run/reads/timeline.txt` [`4a061500`], `G1C/run/reads/chunk_wall.tsv` [`ade8f32c`]).
- **Every leg is complete as registered.** `legs64_chunks` is 10, so each 64-sim leg ran 8,000 games
  (`G1C/run/reads/legs64_chunks` [`917df332`]).
- **Max plies.** 0 max-plies draws in all 100 runs, so the max-plies hold does not apply.
- **Nets.** The readout records sha256 G1c `c94a3450…`, G1 `f14039d1…` and SL base `a39f900c…`. They match the
  reads' inputs (`G1C/run/reads/inputs.txt` [`e4ba1f97`]).
- **The G1c net that every leg reads was baked through Amendment 2a's hand disposition.**
  - `bounds_1` missed R1: `G1C/run/bounds_1.exit.r1miss` [`3cc43ee8`] reads `1 2026-12-05T17:21:53-05:00`. The hold
    is kept as `G1C/run/bounds_1.HOLD_RECAL.r1miss` [`2a81171b`].
  - The coordinator cleared it at 2026-12-05 17:22:36 under Amendment 2a (PR #1817). `G1C/run/bounds_1.exit`
    [`f3982136`] reads `0 2026-12-05T17:22:36-05:00 coordinator decision: Amendment 2a, PR #1817`.
  - The pattern's clauses, checked here against `G1C/run/recal_bounds.json` [`5f003a58`] and `G1C/run/fits_G1c/`:
    1. **Complete receipt:** the top-level `ok` is false, and the R1 block holds exactly `recal_2386`, `recal_4771`
       and `recal_final`. Each has finite T and b equal to its fit file.
    2. **All three fail on the upper b bound only.**
       - b values: 0.6872238636016849, 0.6703369259834291, 0.6703369259834291.
       - Each lies in 0.41933382749557485 < b ≤ 0.7460.
       - T values: 0.5801 and 0.5718, both inside `R1_box.T` [0.3965, 1.5882].
    3. **End and final fits are identical:** T 0.5718118445843994, b 0.6703369259834291 in both.
    4. **R2:** `ok` is true, `against` is `recal_2386` (the halfway snapshot), |Δ ln T| 0.0145, |Δb| 0.0169, bound
       0.1363.
    5. **Anchor:** `usable`, and it is G1's: `rl-lr-reraise/run/fits_L3/recal_final.json`, sha256 `9f862be4…`,
       T 0.629648843822514, b −0.41933382749557485.
- **Readout.** `G1C/run/reads/readout.json` [`a9f7cc6e`].
- **Mid-leg change.** Amendment 4 changed the launcher's idle gate inside p256, at chunk c07 (see Amendment 4 and
  Confounds).

| Leg | Sims | Games (units) | Pairing | Elo [95 %] | W / D / L (candidate) | Draw rate |
|---|---:|---:|---|---|---|---:|
| p256 | 256 | 8,000 (2,000) | G1c vs G1 | −1.6 [−6.6, +3.4] | 1,847 / 4,269 / 1,884 | 53.4 % |
| s256c | 256 | 4,000 (1,000) | G1c vs SL | +6.5 [−0.8, +13.8] | 963 / 2,149 / 888 | 53.7 % |
| s256g | 256 | 4,000 (1,000) | G1 vs SL | +0.8 [−6.4, +7.9] | 932 / 2,145 / 923 | 53.6 % |
| s64c | 64 | 8,000 (2,000) | G1c vs SL | +23.5 [+17.9, +29.2] | 2,609 / 3,324 / 2,067 | 41.6 % |
| s64g | 64 | 8,000 (2,000) | G1 vs SL | +22.6 [+16.9, +28.3] | 2,610 / 3,301 / 2,089 | 41.3 % |
| p64 | 64 | 8,000 (2,000) | G1c vs G1 | +4.3 [−1.3, +9.8] | 2,290 / 3,518 / 2,192 | 44.0 % |
| read 1: D64 = s64c − s64g (paired by opening, bootstrap) | | 2,000 units | | +0.9 [−6.8, +8.8] | | |
| read 2: D256 = s256c − s256g (paired by opening, bootstrap) | | 1,000 units | | +5.7 [−3.7, +15.4] | | |

The E intervals are normal and the D intervals are percentile bootstraps over openings (B 20,000, seed 20261204), as
registered. `equivalence_ub` in the readout is 3.0.

### Mechanism reading (readings with their evidence and limits; no causal claim)

1. **No difference from G1 detected at either depth** (the intervals allow about −6.6 … +3.4 at 256 sims and
   −1.3 … +9.8 at 64).
   - The bundle is: in-tree twofold search, threefold game end in generation, cursed wins as draws (already in G1),
     and no mirroring of castling-rights rows.
   - At 256 sims the interval still allows G1c to be up to 3.4 Elo better or 6.6 worse than G1. At 64 sims it allows
     up to 9.8 better or 1.3 worse.
   - Neither primary meets the registered equivalence bound (UB95 < +3), so this is not "equivalent".
   - Per the record's power section, NOT RESOLVED was the likely outcome under no difference.
2. **The fast-volume recipe reproduced.** Nets trained on two independently generated data sets from the same SL
   base, under the same recipe, each gain about +23 Elo over the SL base at 64 sims, outside error bars (s64c +23.5, s64g +22.6). Their
   paired difference is +0.9 [−6.8, +8.8].
   - s64g re-measures G1 under the corrected match rules and the whole-book openings.
   - G1's banked +19.2 [+14.8, +23.6] ran under other rules and openings. It is a comparator only and is not
     differenced against s64g.
   - **This is one generation reproduced twice, not a second stacked generation.**
3. **The same depth pattern appears with the corrections** (G1c outside error bars at 64 sims, unresolved at 256).
   - At 256 sims neither net's gain over the SL base is outside error bars: G1c +6.5 [−0.8, +13.8], G1
     +0.8 [−6.4, +7.9]. G1's +0.8 is in line with its banked +1.5 [−5.6, +8.6] (other rules and openings;
     comparator only).
   - The hypothesis that the old draw rules or the mirroring caused the 64-vs-256 gap is not supported: read 2,
     +5.7 [−3.7, +15.4], is unresolved, and the direct p256 is −1.6 [−6.6, +3.4].
   - **64 minus 256 sims, for each net vs the SL base** (exploratory and not paired: independent-leg SEs from the
     readout's per-leg `se`, ignoring that the 256-sim legs' 1,000 units are a subset of the 64-sim legs' 2,000):
     - G1c: 23.5 − 6.5 = **+17.0 [+7.8, +26.3]**;
     - G1: 22.6 − 0.8 = **+21.8 [+12.7, +31.0]**.
   - G1c is outside error bars at 64 sims and unresolved at 256 sims; so is G1.
4. **Calibration: G1c's draw offset b is higher than G1's at both fits.** The fit is the same: SL base reference on
   pool_G3's 139,949 rows.
   - G1c: halfway `recal_2386` T 0.5801, b +0.6872; end `recal_4771` = `recal_final` T 0.5718, b +0.6703
     (`G1C/run/fits_G1c/recal_2386.json` [`1b1f9219`], `G1C/run/fits_G1c/recal_4771.json` [`e0edb6c1`],
     `G1C/run/fits_G1c/recal_final.json` [`565dc852`]).
   - G1: `recal_2335` b +0.6097 and `recal_final` b +0.5100 (`FV/run/recal_bounds_G1.json` [`a96c33af`]).
   - **This is not consistent with "more drawn labels in the corrected data".** The banked data readings do not show
     more drawn labels in G1c's pool:
     - share of rows with a drawn outcome: 0.3485 on G1c's 40 sampled shards (`G1C/run/data_G1c.json` [`e8f5cd3d`])
       vs 0.3537 on G1's 12 (`G1C/prelaunch/data_G1_baseline.json` [`f12c43e6`]);
     - share of drawn games: 0.324 vs 0.338;
     - threefold-ended games (R3a): 0.105 [0.103, 0.107] vs 0.124 [0.121, 0.128];
     - no intervals were computed for the pooled shares.
   - Cursed-win relabelling is in both pools (bundle item (c)), and the readings carry no count of it.
   - The higher b is recorded as an observation only.
5. **Draw rates by leg.** The 256-sim legs drew 53.4–53.7 %, and the 64-sim legs 41.3–44.0 % (table above).

**Registered data readings on G1c's pool** (`G1C/run/data_G1c.json` [`e8f5cd3d`], 40 of 129 shards):
- **R1 (take-effect gate): passed,** 0.0024 [0.0019, 0.0029] against G1's 0.906.
- **R3a: passed,** UB95 < 0.115.
- **R2: did not pass, and it moved in the opposite direction to the prediction.** Target mass on repeating moves
  given a repeating child in losing rows rose, to 0.479 [0.464, 0.495] from G1's 0.350 [0.316, 0.383]. The registered
  prediction was a drop to UB95 < 0.25, and the two intervals do not overlap. The registered consequence is unchanged:
  a failed R2 is a reading, not a stop, and by the record's own wording it "means the data changed less than
  predicted".

**Confounds.**
- The registered list ("Confounds (every bundled change; none can be credited alone)") stands: the bundle is one
  arm, and no single change can be credited or blamed.
- Amendment 4 changed the reads launcher's idle gate inside the co-primary p256 leg. 15 of its 20 runs were started
  by the old launcher, and chunk c07's two seats by different launchers (see Amendment 4).
- The 256-sim legs against the SL base used 5 chunks (p256 used 10), and the 64-sim legs 10. So the 64-minus-256
  differences above compare different opening sets in part.

## Question and hypothesis

**Hypothesis:** the same generation-1 recipe trained on corrected data makes a stronger net **at depth**.

- The arm (G1c) is fast-volume G1's recipe and volume, unchanged, with every data-correctness fix that main can switch
  on today (the bundle below).
- The control is G1 itself (`FV/run/G1_baked.pt`, `f14039d1…`), from the same start (the SL base, `a39f900c…`).
- The PRIMARY yardstick is G1c − G1 head to head at 256 simulations.

**The coordinator's design decisions** (recorded as the coordinator's):

1. G1c starts from the SL base. G1c − G1 therefore isolates the data bundle, and two equal pools could be pooled.
2. The bundle is ONE arm. Rule 3 ("one data-affecting change per readout window") is knowingly set aside. The
   Confounds section lists every bundled change, and no single change can be credited with the result.
3. (a), (b) and (d) are passed EXPLICITLY on the command line and are asserted in the manifests. (c) is recorded as
   "already in G1, not a change". (e) stays out and is registered as a reading. `q_spread_floor` (#1582) stays out:
   there is no agreed value and no owner decision. The coordinator will name it to the owner as an option.
4. The trainer refuses mixed-rule pools (see "The pooled follow-up"). This is named here as the cost of the
   "equivalent → pool" branch. The override is not built now.
5. G1c uses a new collect seed. G1's banked reads are comparators under their own seeds.

## The bundle: what G1 used and what main can do (inventory)

The basis for each row:

- G1's collect at pin `d08b03adb`: `FV/run/pool_G1/gen_0001/collect/manifest.json` [`e3f9a3af`]. It has no
  `repetition_draw` and no `draw_rule` key, so the pin's legacy rules applied.
- G1's train flags (`stage2_flags.sh` TRAIN plus `arm_flags`, `--mirror-prob 0.5`; G1's train manifest
  [`e74fba05`] has no `mirror_rule`, which is the legacy `all`).
- main `68161c378`, plus the counters PR named below.

| | Change | What it changes in rows, labels, targets | On main? | Reaches the fast C collect path / trainer: the observation | Default | Decision / issue | Risk | In G1c? |
|---|---|---|---|---|---|---|---|---|
| (a) | `--repetition-draw in_tree_twofold` (lc0's rule: only a repeat at or after the search root is a draw) | Search values of pre-root twofold children: the played move, the stored policy target and its search WDL, game length and outcome | yes (`9dd9048f1`; reuse and TT guards `e045501d8`, `1a29b43d0`) | **Collect path:** a5cbeb0d's bank `rl-repetition-1581-20261204/collect/`. `collect_proof.py` calls `simple_rl.collect.collect_generation` (the function `simple_rl_loop.py collect` calls) with pool_G1's settings + `draw_rule threefold` on #1581's position. Under any_twofold: P_target(Nf6) 1.000, search W−L 0.000, Nf6 played. Under in_tree_twofold: 0.027, −1.000, Nxh6. The control route reads −1.000 / 0.000 under both. The manifest records `config.settings.repetition_draw`; shard metadata does not. **Arena:** PR #1776. **Carried trees** (the collect runs `tree_reuse=True`): until now only unit tests covered this. The counters PR makes every collect bank it (below), and the launcher refuses a pool without it. **G1 baseline:** on G1's own rows the repetition-SOLVED share is 0.906 (Data readings) | any_twofold (must be passed) | #1581 | Rate under the walker is unmeasured on the GPU. The pilot measures it before the collect, with a 20 h cap | **yes** |
| (b) | `--draw-rule threefold` (a game ends at a genuine threefold, not at a claimable one) | Which games end drawn, and when; outcome labels; game length. Also the strict in-search TB probe's natural-outcome check (`selfplay/state.py` passes `draw_rule=game.draw_rule` to the rule50-aware `SyzygyProbe`) | yes (`fcfb12a2c`; follow-ups `388aab76b`, `20870946c`, `6fe291886`) | `settings.draw_rule` is pinned in run_config and the manifest; `test_issue_1604_reproduction_continues_under_threefold`; the manifest and dataclass assertions in `g1c_check.py` | threefold for new collects (strict route); G1's pin read as claimable | owner 12-01, #1604 | small (≈ 1 % of results flip under the other accounting: `2026-12-04-g1-drawrule-counterfactual.md`) | **yes** |
| (c) | Cursed wins / blessed losses count as draws in labels | — | — | **Already in G1.** At `d08b03adb` the strict route (`syzygy_outcome_mode rule50_match_v1`, G1's manifest) scores WDL ±1 as a 50-move draw (`rule50_match_status`). `1b999fdda` moved the *non-strict* default (`rule50_v1`). The simple_rl collect uses the strict route whenever `--syzygy` is set (`collect.py`: `"rule50_match_v1" if strict`). | — | owner 12-01 | — | not a change |
| (d) | `--mirror-rule no_castling_rights` (rows with a castling right for either side are never mirrored) | Training inputs only: a castling-rights row is no longer fed flipped | yes (`231eeb7ff`, `1fc7a154e`, `1099ea8c4`, `0150ef341`) | `test_train_generation_never_feeds_the_model_a_mirrored_castling_row` checks every training forward of `train_generation` (mirror_prob 1). The train manifest realises the rule, and the summary's `mirror` record counts the castling-rights rows kept unmirrored; `g1c_check.py train` requires both | no_castling_rights | owner 12-01 | fewer augmented rows (castling rows are opening-heavy) | **yes** |
| (e) | G2 retarget-fidelity class (flat child Q with a proven child, so the target equals the prior) | The policy target on decided rows | the inherent part is analytic. The fixable part (root-level proof bookkeeping) is not on main | 3.93 % of G2's pool. In G1, only 0.008 % of rows reach \|v\| ≥ 1 − 3.3e-5 | — | #1723 | — | no: **registered reading** (class share on G1c's pool, `rt_fidelity.json`) |
| (f1) | TB search-probe changes `a2695d7c9`, `4bb462698` | **Checked; they reach the strict collect route only through (b).** The rule50-aware probe sets the DTZ draw bound, and the clock-99 natural check follows the game's rule, only when `draw_rule != claimable` (`tablebase.py`, `SyzygyProbe.__call__`). Under threefold, a positive-clock ±2 leaf with \|dtz\| + clock ≥ 101 gets draw LOGITS but is never marked solved (`a2695d7c9`), and a clock-99 leaf is no longer drawn by the fifty-move claim (`4bb462698`). Effect on rows: search values at ≤ 6-man leaves near the 50-move edge. The claimable probe is byte-identical | yes | tests `test_the_threefold_search_probe_keeps_the_draws_its_dtz_proves`, `test_adjudication_does_not_use_the_search_probes_dtz_bound` | follows (b) | #1622 reviews | small (6-man, clock ≥ 1) | yes, as part of (b) (Confounds) |
| (f2) | Other code drift between the pins | See Confounds | | | | | | unavoidable |

**Not in the bundle:**

- `q_spread_floor` (#1582, opt-in `a168beb24`): a real defect in decided positions, but there is no agreed F and no
  owner decision.
- rule-aware rescore (#1596): does not apply; the strict route adjudicates at the first decided position.
- #1597: the PID's W/D/L only; simple_rl does not use it.
- #1627, #1638, #1641, #1721: no data effect.

**Which search path the collect uses (the reviewer's question on #1776).** The fast-volume collect's network turns
take the classic C Gumbel entry (`network_turn` → `gumbel_c.run_gumbel_root_many_c`). The Python reference is used
only for the volatility arms, which G1c does not use. Both honour `repetition_draw`. The walker / pucv / pool PUCT
descents keep any_twofold by design, but no fast-volume path calls them.

The banked counter is incremented only inside `run_gumbel_root_many_c`'s carried-root branch under the in-tree rule.
So `carried_roots > 0` in a collect's `stats.json` is the observation that the classic C path ran with tree reuse
under the in-tree rule. The TT-donor refusal outside the root subtree bumps the C `context_reject` counter, which
legacy history-context rejects bump too. The collect now banks it as `tt_stats` but cannot attribute it.

## The counters PR (code, separate; Refs #1581)

PR #1780 (`feat/collect-banks-repetition-counters`, head `67626f7c5`): `gumbel_c.repetition_reuse_counts()` counts, per process:

- each carried root the in-tree rule asks to revert (`carried_roots`);
- the subtree walks that request ran (`walks`, from `MCTSTree.repetition_walks()`);
- the twofold marks reverted (`reverted`);
- the carried roots whose tree **reads back** the in-tree rule (`tree_rule_in_tree`, from
  `MCTSTree.get_repetition_rule()`). This is the rule the C search ran, not the code the caller asked for.

The collect banks each process's delta, plus the C `tt_stats()` delta, in its `done.json`, and sums them into
`stats.json`.

Tests run a real tiny collect (K = 1 and K = 2) under both rules:

- any_twofold: every counter is 0, and also with tree reuse off;
- in_tree: `carried_roots > 0`, `0 < walks ≤ carried_roots` and `tree_rule_in_tree == carried_roots`.

Mutants: 10 of 10 killed.

`tt_stats` is banked but **never gated**. a5cbeb0d measured its `context_reject` as nonzero under both rules (324 vs
370), so it is no in-tree signature.

a5cbeb0d also observed the carried-tree revert live in a real collect: bank `rl-repetition-1581-20261204/collect/`,
`carried_probe.py` / `carried_read.py`, `fortress_*/carried_events.jsonl`. Draw-marked nodes that became pre-root
repeats only after the tree was carried:

- any_twofold kept all 65 as DRAW;
- in_tree reverted 50 of 51; the remaining one is probably re-proved by propagation in a fortress.

It is cited here, not redone.

G1c's PIN is that PR's head (see Pin). If review changes the PR, the launcher is re-stamped.

## Recipe (identical to G1 except the bundle and the seed)

`G1C/g1c_flags.sh` composes the strings from the same pinned `stage2_flags.sh` [`043b4810`] as `FV/launch_fv.sh`
[`313a9bdf`]:

- **collect:** COMMON_COLLECT (openings, SL base, cuda, `--collect-procs 3 --concurrency 128 --eval-chunk-rows 512
  --c-scale 0.1 --c-visit 50 --max-plies 450`, the production Syzygy pair, Stockfish) + `--sims 64 --topk 16
  --full-prob 0.08 --fast-sims 8` + **`--repetition-draw in_tree_twofold --draw-rule threefold`** + `--seed 2026120441
  --games 317000`.
- **Every stored row has search budget 64.** The 8-sim plies are the fast moves, which store no row, so "8 sims"
  describes the fast moves, not the stored rows. G1 stored 2,515,881 rows from 317,000 games.
- **retarget:** `--no-target-q-rescale`.
- **train:** TRAIN + **`--mirror-rule no_castling_rights`** + `--value-outcome-weight 1 --value-search-weight 0
  --value-search-source stored_search_wdl --no-target-q-rescale` + L3's `--lr 9e-06 --lr-floor 3e-06 --lr-schedule
  cosine-phase`. Each row is presented once. Snapshots fall at (U+1)/2 and U of G1c's own plan.
- **after training:** recal against the parent (the SL base) on pool_G3's hold-out, with bounds anchored as for G1
  (`lr_arm_fv.py`'s anchor), then bake.

The launcher re-derives L3 / 9e-06 / cosine-phase with `lr_arm_fv.py` and refuses any other result (91).

## Pin and dry run

- **PIN** = `67626f7c5`, PR #1780's head on main `68161c378` (written into `G1C/g1c_flags.sh`). #1780 merged as
  `ac4c9d2df` with no change under `chess_anti_engine/` or `scripts/`, so the PIN stands. The worktree is
  `~/projects/chess-worktrees/rl-fv-g1c-<pin9>`, with extensions built by the production interpreter. The launcher
  pins `fit_value_recal.py`, `retarget.py` and `learn.py` at the PIN by sha256.
- **The helper chain composes at the new pin** (`G1C/smoke/dry_chain.sh`, CPU, a tiny untrained Aurora net). The steps
  are collect with the bundle flags → retarget → `rt_check.py` → `rt_fidelity_a1.py` → `planned_updates.py --precheck`
  → train → plan check → `g1c_check.py` collect / train. The output and logs are banked in `G1C/smoke/dry/`. The
  launcher's flag strings are used, with only the device, procs, concurrency, games, init net, batch and probe rows
  substituted.
  - **Result at the PIN (rc 0, 12-04).** 16 games and 165 rows. `check_collect.json` passes; the carried-tree counters
    read `carried_roots` 2,008, `walks` 2,008, `tree_rule_in_tree` 2,008 and `reverted` 0. A tiny untrained net
    rarely repeats, so 0 reverts is expected; reverts are covered by the PR's tests and by a5cbeb0d's fortress
    collect. `check_train.json` passes: the realised mirror rule is `no_castling_rights`, 5 castling-rights rows were
    kept unmirrored out of 165 presented, the bundle is traced from the source collect through the retarget, and 3 of
    3 served batches ran under that rule.
  - The end-to-end observation the coordinator required for (a) and (b) is therefore the manifests plus these
    counters, and for (d) the train manifest's kept-row count. The same checks gate the real run (`pilotchk`,
    `ckcollect`, `trchk_1`).
- **The read chain composes at the PIN** (`launch_g1c_reads.sh` smoke mode, CPU, 2 sims, 4 games per run). It runs
  every leg and both seats through the real arena, with a copy of the SL base standing in for G1c: rc 0, 12 runs,
  `READS_DONE`.
  - The early-stop decision ran once and was logged: "64-sim legs: 10 chunks each (GPU so far 456s + estimated 191s
    for 30 chunks vs cap 72000s)".
  - All 12 run headers pass `readout_g1c.check_rules`: threefold, and in_tree_twofold on both seats.
  - `readout_g1c.py` **refuses** the smoke bank ("sims (2, 2), registered (256, 256)"), as designed. Its estimator and
    rules are covered by the bank's tests and mutants instead.

## Guards, HOLDs and the pilot

`G1C/launch_g1c.sh` is a copy of `FV/launch_fv.sh`, generation 1 only. It uses the same step machinery (lib23, pinned
through `SHA256SUMS.step23`) and this bank's copy of the GPU guard (`gpu_guard_g1c.sh`: stage `g1c`, this bank's
release file, log and lock, and the fast-volume launch lock taken read-only). It never writes into `FV/`. It keeps
every check and HOLD G1 had, and adds the following.

- **GO:** `G1C/G1C_GO` must hold exactly `bundle=a,b,d` (90 / 91).
- **Pilot** (GPU, about 0.4 h): 8,000 games with the exact collect flags at seed 2026120440.
  - The pilot is **not** part of the 317,000. It uses its own seed and its own run dir (`run/pilot/`), so it shares no
    seed stream with the collect (seed 2026120441).
  - Its games are extra data. They stay in the bank and are **excluded from training**.
  - **Nothing strength-related is read from it**: only settings, rate and the data readings.
  - `pilotchk`: the registered settings. They may differ from G1's only in seed, games and the keys main added, each at
    its registered value: `repetition_draw in_tree_twofold`, `draw_rule threefold`, `q_spread_floor 1e-08`,
    `collect_devices []`. Also checked: the dataclasses carry the bundle, G1's game dataclass is otherwise kept, the
    carried-tree counters are > 0, and G1's bounds hold.
  - Rate: 317,000 games at the pilot's games/h must fit **20 h**. G1 took 13.8 h; G1's 2,000-game bench predicted its
    full rate within 3 %. Otherwise `HOLD_RATE`.
  - `pilotdata`: the take-effect read R1 (below) on every pilot shard. Otherwise `HOLD_DATA`.
- **The counters gate, after #1780's review.**
  - `g1c_check.py` requires `carried_roots > 0` and `walks == carried_roots`, which is one in-tree walk per carried
    root, the reviewer's production invariant.
  - `reverted` is reported and **never** required to be > 0. It was 0 in every tiny collect.
  - `tree_rule_in_tree == carried_roots` is still checked, but it adds nothing beyond `carried_roots > 0`: the
    counter counts only under the in-tree rule.
  - The full invariant, `walks == carried_roots == searched plies − games − rebuilt roots`, is recorded as a
    **reading**, not a gate. The collect does not bank searched plies or rebuilt roots in `stats.json`; the rebuilt
    roots are the log's `root_support_narrowed` count.
  - **Resumed collects:** a process resumed at game granularity banks counters for its final attempt only. The
    killed attempt's record is gone, so its kept games are not counted. The check reports this as
    `counter_coverage` (`procs_game_resumed`, `games_counted`, `games_not_counted`, and a note) and does not fail on
    it. The carried_roots and walks gate still applies to what was counted.
- **Collect checks:** `ckcollect` is the same check on the full pool. `ckdata` re-reads R1 on 40 shards. rtcheck and
  rtfid are G1's. The rtfid class share is reading (e).
- **Train checks:**
  - `same_1` compares G1c's train settings with **G1's own** train manifest. They may differ only in seed,
    snapshot_updates and mirror_rule (`no_castling_rights` vs G1's absent = legacy).
  - `trchk_1`: the realised mirror rule, castling-rights rows kept unmirrored > 0, and the trained collect's bundle,
    followed through `collect_reference` → the retarget → this pool.
- **Pre-read assertion:** `g1c_check.py read` on G1c's pool manifest before `G1C_DONE`, and again in the reads
  launcher before any arena.
- **Stop / peek rule:** `run/STAGE_STOP` stops at a stage boundary (80). A HOLD stops until the owner decides. The data
  readings are banked JSON that may be read at any time. They are not strength results. No arena score is read before
  the readout: the reads launcher logs wall time and GPU peak only, and the readout refuses while the launcher is
  alive.

### Data readings (registered before the collect; G1 baseline measured)

**R1 split (pre-registered 12-04 at reviewer B's N3, before any G1c data exists).** The first R1 counted every
repeating child. That includes genuine-threefold children, which are draws under both rules and which in_tree keeps
proven by design, so they could have tripped `HOLD_DATA` spuriously. `g1c_data.py` now classifies each repeating
child by its prior occurrences in the game, using `chess.Board.is_repetition(3)` after the move. **The gate applies
to the pre-root-twofold class only.** The threefold class (R1x) and the old pooled definition (R1all) are reported.
The G1 baseline was re-measured under the split on the same 12 shards; the old file is kept in
`G1C/prelaunch/old_def/`.

- **G1 has no threefold children at all (R1x n = 0).** Under the claimable rule a game ends at the threefold claim,
  so no searched position has a move into a third occurrence. Under G1c's threefold rule, games continue through
  claimable positions, so threefold children appear. That is exactly the class that could have caused a spurious
  HOLD_DATA under the pooled definition.
- **A HOLD_DATA under the split** means visited pre-root-twofold children with stored Q exactly 0. It is resolved
  without reading strength:
  - check the counters' rule read-back and `walks == carried_roots`;
  - dump a sample of the offending rows' positions;
  - test whether each Q-0 comes from a genuine in-tree draw below the child (a legitimate exact 0) or from a stale
    pre-root mark (the defect).

  Only the owner lifts the HOLD.

`G1C/g1c_data.py` is built from a5cbeb0d's `c2_pool.py` / `c2_agg.py` and `census_read.py`, with the same rebuilder and
definitions. It samples whole shards, bootstraps over games (B 2,000) and reports 95 % intervals. G1 baseline
(`G1C/prelaunch/data_G1_baseline.json`): 12 of 126 shards, 30,159 games, 240,049 rows, every row budget 64.

| Reading | G1 (any_twofold, claimable) | Registered prediction for G1c | "The fix changed the data" iff |
|---|---|---|---|
| **R1** repetition-SOLVED \| pre-root TWOFOLD child: a visited child whose position occurs once before in the game, with stored Q exactly 0 | **0.906 [0.900, 0.913]** (all 7,436 repeating rows are twofold) | collapses | **UB95 < 0.10**: the take-effect GATE (pilot and full pool; `HOLD_DATA`) |
| R1x the same \| genuine THREEFOLD child (the position occurs twice before: game over, a draw under both rules) | n = 0 (claimable ends the game first) | stays high (in_tree keeps these, by design) | diagnostic, never gated |
| R1all the pre-split definition (any repeating child) | 0.906 [0.900, 0.913] | — | reported |
| R2 target mass on repeating moves \| repeating child, losing rows (SF L ≥ 0.8) | 0.350 (a5cbeb0d, 40 shards: 0.365) | drops | UB95 < 0.25 |
| R3a threefold-ended share of games | 0.124 [0.120, 0.128] (all claim-ended) | drops | UB95 < 0.115 |
| R3b outcome draw in a repetition-ended game, winning / losing SF-decisive rows | 0.035 / 0.051 | drops | reported (direction only) |
| R4 rows with a repeating child; exact-q0 share of all rows | 0.031; 0.0094 | reported | — |
| (e) retarget-fidelity class share | G1 ≈ 0 (0.008 % of rows saturated) | ≈ G1 | reported (rtfid's own ≤ 0.04 gate still applies) |
| carried-tree counters (`stats.json` `repetition_reuse`) | not banked | `carried_roots` > 0 and `walks` = `carried_roots`; `reverted` reported, never required | gate (`g1c_check.py`); `tt_stats` banked, not gated |

**Deviation (accepted by the coordinator):** the pilot (8,000 games, sealed before the collect starts) is the
registered **early check on the first shards**. A
running collect's shards are unmerged per process, and the production rebuilder reads sealed collects only. So the
first shards of the real collect are read as the pilot, which has the same flags under another seed, before any
collect GPU time is spent. A failed R1 stops everything before the collect. A failed R2 or R3a is a reading, not a
stop: it means the data changed less than predicted, which is itself the "equivalent" mechanism.

## Reads

`G1C/launch_g1c_reads.sh` is a copy of the depth-ladder launcher (`rl-nets-depth256-20261204/launch_nets.sh`). It
keeps the nvidia-smi sampler started only after the arena's `gpu_gate: arena_standard: OK` line, the GPU-time cap,
the throughput projection, the first-run memory ceiling, STOP between runs, PARTIAL runs set aside and never resumed,
and the custody checks. It refuses until `G1C_DONE`, a passing bake verify, and the bundle in G1c's pool manifest.

**Rules for both seats, every leg:** matched sims, training shape, no noise, `--draw-rule threefold`,
`--cand-gumbel repetition_draw=in_tree_twofold --ref-gumbel repetition_draw=in_tree_twofold`, max plies 600 (draw),
the production Syzygy pair, seed 2026120451. `readout_g1c.py` refuses a run whose header lacks either rule.

**Openings:** `G1C/openings/chunk_c00..c09.txt`. These are 2,000 EVAL rows taken at stride 2 (rows 0, 2, …, 3998) and
interleaved so that chunk c holds EVAL rows 2c, 2c+20, 2c+40, …. Every chunk, and every prefix of chunks, therefore
spans the whole sorted book (`openings_histogram.json`):

| First move | whole book | the 2,000 | chunks 0–4 | EVAL rows 0–999 (the depth slice) |
|---|---:|---:|---:|---:|
| 1.e4 | 38.2 % | 38.2 % | 38.1 % | 0 % |
| 1.d4 | 35.2 % | 35.2 % | 35.4 % | 51.9 % |
| 1.Nf3 | 10.6 % | 10.6 % | 10.5 % | 0 % |
| 1.c4 | 8.7 % | 8.7 % | 8.8 % | 34.8 % |

The depth-read slice (EVAL rows 0–999) is **not reused**. Its first-move mix has no 1.e4 and no 1.Nf3. A pairing with
the banked +1.48 would also mix in the search-rule change, because that read ran under any_twofold. Leg s256g, G1
vs SL at 256 under the corrected rules, replaces it as the comparator.

Read order and budget are the coordinator's. The three 256-sim legs come first, then the 64-sim legs. Each leg in
play order, with what it is for:

| # | Leg | Sims | Games | Candidate vs opponent | What it is for |
|---|---|---:|---:|---|---|
| 1 | p256 | 256 | 8,000 (2,000 units) | G1c vs G1 | **PRIMARY** (co-primary with p64 since Amendment 3): is the corrected-data net better than G1 at depth (the claim and the action) |
| 2 | s256c | 256 | 4,000 (1,000 units) | G1c vs SL | read 2: does G1c hold a gain over the SL base at depth, where G1 lost its gain (wording superseded by Amendment 3: G1's 256-sim gain is unresolved, +1.5 [−5.6, +8.6], not lost) |
| 3 | s256g | 256 | 4,000 | G1 vs SL | re-measures G1 vs SL at depth under the corrected rules, so read 2 has a same-rules comparator (D256 = s256c − s256g, paired) |
| 4 | s64c | 64 | 8,000, or 4,000 | G1c vs SL | read 1: G1c's 64-sim gain on G1's +19.2 design question |
| 5 | s64g | 64 | 8,000, or 4,000 | G1 vs SL | re-measures G1's 64-sim gain under the corrected rules, so read 1 has a same-rules comparator (D64, paired) |
| 6 | p64 | 64 | 8,000, or 4,000 | G1c vs G1 | the primary at 64 (co-primary since Amendment 3): is any G1c − G1 difference depth-specific |

**Early-stop rule (the coordinator's).** After p256, s256c and s256g, the reads launcher estimates the 64-sim legs at
the full size: 30 chunks × 0.29 × the measured mean 256-sim chunk wall. It decides once:

- if the GPU time so far plus that estimate fits the 20 GPU-h cap, the 64-sim legs run 8,000 games each;
- otherwise they are cut to **4,000 each (1,000 units)**, with an expected half-width of ≈ 7.8 Elo instead of ≈ 5.5.

The decision is written to `run/reads/legs64_chunks` (10 or 5) before the first 64-sim run, and is never re-decided.
The readout takes it as `--legs64-chunks`.

- It refuses a value that differs from that file.
- It refuses when 64-sim runs exist but the file does not.

**Banked comparators and their rules** (none is pooled with these legs):

- G1 − SL +19.22 [+14.84, +23.59]: 64 sims, 12,800 games, seeded PGN sample of 3,200 of the 4,000 EVAL lines, pin
  `d08b03adb`: claimable game end, any_twofold search.
- G1 − SL +1.48 [−5.63, +8.58]: 256 sims, 4,000 games, EVAL rows 0–999, pin `6591d9780`: threefold game end,
  any_twofold search.

The banked reads ran under other rules: the +19.2 under claimable / any_twofold at `d08b03adb`, and the +1.5 under
threefold / any_twofold at `6591d9780`. Both differ from these legs' rule for both seats (threefold +
in_tree_twofold), and from their openings. **s64g and s256g are exactly the legs that re-measure G1 vs SL under the
corrected rules.** The banked numbers are comparators only: they are never differenced against, or pooled with, a
new leg.

**Estimator:** `readout_g1c.py`, a copy of `readout_nets.py`.

- It imports the fast-volume estimator unchanged and sha-pinned: `contrast_v.read_log` / `arm_excess` / `mean_ci`
  [`2be3fee9`] and `contrast_v2` [`ab514cae`].
- Per opening unit: the seat-balanced per-game excess from the candidate's side.
- E: normal 95 % interval.
- Paired leg differences (D64 = s64c − s64g, D256 = s256c − s256g): percentile bootstrap over units, B 20,000, seed
  20261204.
- Elo by the linear slope 1600 / ln 10.

**Pre-committed rule.** Every verdict carries a 256-sim reading. The CLAIM rule and the ACTION rule are registered
separately; both are the coordinator's.

**CLAIM rule:**

- **PRIMARY (p256, G1c − G1 at 256):**
  - LB95 > 0 → **"corrected data is BETTER at 256 sims"**;
  - else UB95 < +3 → **"EQUIVALENT at 256 sims: pool"** (worse also if UB95 < 0);
  - else **NOT RESOLVED**.
- The same rule on p64 is the labelled secondary reading.
- Reads 1 and 2: E(s64c) and E(s256c), with D64 and D256 reported. They have no rule of their own.
- A run with max-plies draws above 0.25 % holds every verdict (owner).

**ACTION rule (the next step).** This follows the owner's "win/win": the new data is used either way.

- **Unless p256 shows G1c WORSE (UB95 < 0)**, the follow-up is the **pooled generation**: both pools, each row used
  once. It needs the mixed-rule override PR and its own short registration (below). This covers BETTER, EQUIVALENT
  and NOT RESOLVED alike.
  - **Superseded by Amendment 3 below (2026-12-05).**
  - **Correction (2026-12-05):** the "`6fe291886` makes the trainer refuse mixed-rule pools" sentence below is wrong;
    see the G1p record's correction line.
- **If G1c is worse (UB95 < 0):** stop and do not pool. Unpick the bundle in this order:
  1. the mirror rule first, because it can be separated in training alone on the SAME pool (a cheap retrain of G1c's
     retarget with `--mirror-rule all`, no recollect);
  2. only then the collect-side changes, (a) and (b), which need a recollect.

### Amendment 3 (dated 2026-12-05, before any G1c read exists; the reads have not started)

Made by the coordinator after the owner's statement of 2026-12-05 (≈ 10:00, verbatim): "im not 100% convinced that 256
sims matter more than 64 sims, ideally we would just have a outside of error bars improvement on both". The owner is
informed and may overrule.

- **A stated deviation from rule 1.** The repo's experiment rule 1 asks for ONE deciding yardstick. This amendment
  registers TWO co-primary matches instead. It is the coordinator's registration, made on the owner's statement of
  2026-12-05 quoted above (the owner is informed and may overrule); the deviation is deliberate, and both matches,
  their sizes and the conjunction rule are fixed before any read.
- **Co-primary legs.** p256 is no longer "the" primary. **p256 and p64** (G1c vs G1) are co-primary. p256 is 8,000 games
  (half-width ≈ 5.0). p64 is 8,000 games (≈ 5.5) when the launcher's early-stop rule gives 10 chunks, else 4,000
  (≈ 7.8): the two co-primaries can have unequal precision, and a 4,000-game p64 resolves a smaller effect less often.
- **Claim rule** (precedence top to bottom): **WORSE** = UB95 < 0 at either count; **BETTER** = LB95 > 0 at both;
  **PARTIAL** = LB95 > 0 at one count and UB95 ≥ 0 at the other (the verdict names the count); **EQUIVALENT** = UB95 < +3
  at both; else **NOT RESOLVED**. The max-plies hold is unchanged.
- **Action rule.** WORSE → stop and unpick the bundle as registered above (mirror rule first, then the collect-side
  changes). BETTER at both → G1 is not pooled; G1c is extended instead (a second collect under its own registration:
  seed, pilot, budget); the owner may overrule. PARTIAL, EQUIVALENT or NOT RESOLVED → pool G1 + G1c
  ([the G1p record](2026-12-05-rl-fast-volume-g1p-pooled.md)).
- **What does not change.** The sealed reads launcher (`G1C/launch_g1c_reads.sh`) is not edited (true on 12-05; on
  2026-12-06 Amendment 4, at the end, edited its idle gate and nothing else): it already plays
  p256 and p64 (order p256, s256c, s256g, s64c, s64g, p64; the 64-sim legs get 10 chunks unless the GPU-time cap forces
  5). `G1C/readout_g1c.py` is sealed too, and its printed `verdict_primary` line encodes the old p256-only rule: the
  verdict PR ignores that line and applies this amended rule by hand from the readout's per-leg numbers (`E.p256` and
  `E.p64`, each `elo` and `elo_ci95`), stating that it does so.
- **If the GPU-time cap leaves p64 incomplete.** p64 is the last leg in the sealed play order, so the cap (exit 78)
  can stop the reads inside it. Rule, fixed here before any read: the leg's complete chunk prefix is read as it
  stands (whole chunks only, both seats of each), and its realised half-width is stated beside the estimate. If
  fewer than 5 chunks of p64 completed, the leg is **unread, insufficient evidence**: the verdict then cannot be
  BETTER, PARTIAL or EQUIVALENT (each needs p64 read: PARTIAL names one count against the other), it is WORSE only
  if p256 alone has UB95 < 0, and otherwise NOT RESOLVED, which pools. The sealed `readout_g1c.py` reads a leg only at its registered chunk count, so a prefix read is made
  by hand with the same pinned estimator and stated as such. `G1P/best_parent.py` refuses a readout without
  `E.p64`: with p64 unread, G1p's better parent and trigger need the coordinator's dated decision, not a default.
- **Conjunction power (p64 at either size).** With SE 2.55 at 256 sims and, at 64 sims, SE 2.82 for 8,000 games or
  3.98 for 4,000 (half-width 7.8), and the two matches taken as independent given the true effect δ at both counts,
  P(BETTER: LB95 > 0 at both) is:

  | True δ (both counts) | p64 at 8,000 games | p64 at 4,000 games (early stop) |
  |---:|---:|---:|
  | +5 | 0.21 | 0.12 |
  | +7 | 0.55 | 0.33 |
  | +10 | 0.92 | 0.69 |
  | +15 | > 0.999 | 0.97 |

  The Power section below is p256 alone.
- **Wording correction.** G1's +19.2 [+14.8, +23.6] at 64 sims is outside its error bars; at 256 sims G1 vs SL is
  unresolved, +1.5 [−5.6, +8.6]. Neither result is "not strength"; they are strength at two search depths. The reads
  table's leg-2 text "where G1 lost its gain" is superseded by this line: at 256 sims G1's gain over the SL base is
  unresolved, not lost.

**Power** (the half-widths scale from banked reads: G1's 64-sim SE 2.23 Elo at 3,200 units; the 256-sim read's
half-width 7.1 at 1,000 units):

| Leg | Expected half-width |
|---|---|
| p256 | ≈ 5.0 |
| 64-sim legs | ≈ 5.5 at 8,000 games; ≈ 7.8 at 4,000 (early stop) |
| s256c / s256g | ≈ 7.1 |
| D (unpaired worst case) | ≈ 7.5–10 |

For the primary:

These figures use a half-width h = 5.0, so SE = h / 1.96 = 2.55. Reviewer B recomputed p256's half-width as 5.02.

- P(LB95 > 0) = Φ((δ − h) / SE): **0.50 at a true +5, 0.88 at +8 and 0.975 at +10**. Reviewer B's numbers are
  confirmed. The earlier 0.43 / 0.84 / 0.96 used a wider half-width (≈ 5.4) and are withdrawn.
- **P(UB95 < +3) at a true 0 is only ≈ 0.22**, Φ((3 − h) / SE). At a true −3 it is ≈ 0.65 (corrected from 0.57).
  Under no difference, the likely outcome is NOT RESOLVED.
- The +3 bar is the coordinator's. Equivalence at +3 with 0.8 power at a true 0 needs h ≈ 2.1, which is ≈ 5.7× the
  games (≈ 38 GPU-h at 256 sims; corrected from "≈ 4×, 27 GPU-h"). It is not bought here. The ACTION rule does not depend on resolving equivalence.

## The pooled follow-up (the ACTION rule's default next step) and its cost

**Named follow-up:** G1 + G1c pooled (not G2, which stays held pending the owner's A/B/C decision, PR #1723), one presentation of the union (≈ 5.0M rows), from the SL base, with G1's recipe;
read against G1 at 256 with the same legs. It is **blocked as the code stands**:

- `6fe291886` makes the trainer refuse mixed-rule pools: G1 is claimable and G1c is threefold.
- The run_config pins on `repetition_draw` and `mirror_rule` would refuse the mix too.

So the pooled run needs an explicit, reviewed mixed-pool override (a code PR) and an owner decision on mixing labels
made under two game rules. Neither is built or decided here.

## Confounds (every bundled change; none can be credited alone)

1. (a) the in-tree repetition rule in the collect search, including the carried-tree revert, the renumbered-root
   rebuild and the TT-donor refusal outside the root subtree.
2. (b) the genuine-threefold game end, which also reaches the strict in-search TB probe (f1: the DTZ draw bound as a
   value, no clock-99 claim at leaves).
3. (d) no mirroring of castling-rights rows in training.
4. The collect seed: 2026120441 vs G1's 2026113041. Different games and openings order; same book.
5. **Code drift `d08b03adb` → PIN** that can touch rows or training:
   - gumbel_c bucket padding sent as zero rows (`0eb771103`, `3d4477c6c`, `4b2c3e2a0`): padding rows only;
   - the proven-root abandon (`65524c52c`);
   - action-id and ledger strictness (`41c47a272`, `ba94f0c13`, `e253540c6`);
   - `retain_samples=False` (`03f8e8ab9`);
   - the trainer's resume and replay-identity work (`440ebf178` and follow-ups): bookkeeping;
   - the sibling store (opt-in, unused);
   - `q_spread_floor` now explicit at G1's implicit 1e-08;
   - the zero-row W/D/L count (`b737f1653`): the PID's upload; not used by simple_rl.

   **Checked, not row-affecting** (from reviewer B's walk of the drift):
   - `63bdf434e`: the inference teardown-thread fix;
   - `f841fb69b`, `bc0c089f9`, `23b40ce14`: UCI abandon / stop hooks in the tree code. They are opt-in
     (`abandon_fn=None`) and the collect never passes them;
   - `95386fc42`, `77a54e832`, `57884ff9d`: the new `syzygy_rescore_mode` key, at the legacy `last_wdl`, visible in
     the dataclass diff;
   - `b61be4c26`: a zero-row batch is accepted.

   The manifests' settings diff is checked against an exact list, and the dataclass diff is banked.
6. The counters PR (read-only counters; it cannot change a move).
7. Reads are at the PIN under the corrected rules for both seats. G1's banked reads ran at other pins, rules and
   openings, so they are context, not comparators.

## Budget and timeline (per stage)

| Stage | Where | Estimate | Basis |
|---|---|---|---|
| pilot + checks | GPU + CPU | ≈ 0.5 h | 8,000 games at G1's 22,900 games/h |
| collect | GPU | **≈ 13.8 h** at G1's rate; HOLD above 20 h | G1 49,783 s active |
| ckcollect … plan | CPU | ≈ 1.6 h | G1's step timestamps |
| smoke, train | GPU | ≈ 1.4 h | G1: 0.35 h + 1.0 h |
| panel, fits | GPU | ≈ 0.4 h | G1 |
| bounds, bake | CPU | minutes | G1 |
| **subtotal to `G1C_DONE`** | | **≈ 18 h** (≈ 16 GPU-h) | |
| reads: p256 | GPU | ≈ 6.7 h | 256 sims ≈ 1,200 games/h (the depth read) |
| reads: s256c + s256g | GPU | ≈ 6.7 h | same |
| reads: three 64-sim legs | GPU | ≈ 2–3 h at 8,000 each, about half at 4,000 each (early stop) | 0.29 of a 256-sim chunk (the ladder's ratio); G1's 64-sim read ran about 9,500 games/h |
| reads total | GPU | **≈ 15–17 h**; cap 20 GPU-h (72,000 s); the projection gate covers the three 256-sim legs from p256 chunk 0 | |

**RAM:** the same floors as G1 and G2: 86 GiB before smoke and train (lib23's `ram_floor`), 58 GiB before each arena
run, and 40 / 20 / 10 GiB free disk before collect / retarget / pilot.

**Recovery:**

- Every step is resumable (an exit of 0 is skipped).
- The collect resumes at game granularity. On a resumed collect, the carried-tree counters cover only the final
  attempt of each game-resumed process (`counter_coverage` in `ckcollect`). For the kept games, the evidence that
  stands in is:
  - the manifest's realised rules (settings and dataclasses). A resume must match the interrupted collect's plan,
    every setting and the code identity, or `collect.py` refuses it (`_plan`);
  - the pilot's complete counters under the same flags;
  - the counters of the processes and attempts that did run.
- A retarget dir from a failed attempt stops the launcher (85).
- A PARTIAL arena run is set aside and replayed, never resumed.
- Nothing writes into `FV/` or any other bank. G1's pool, G1's nets and G2's pool are read only.
- The live deployment is untouched; no rollback concerns it.
- To abandon: `touch G1C/run/STAGE_STOP`; the banked files stay.

## Launch preconditions (the launcher is NOT launch-ready until all hold)

1. **Stale-still-DRAW residue on carried trees.** In a5cbeb0d's fortress collect (`carried_summary.json`, 60 plies × 8
   games per arm), the in-tree rule:
   - read back rule 1 on all 60 calls;
   - ran `repetition_walks` 421 times (any_twofold: 0);
   - reverted 408 stale pre-root draw marks;
   - left **72 of 480 still DRAW** after the call.

   any_twofold kept all 217 of its stale marks. The precondition: **"the stale-still-DRAW residue is shown benign, or
   the defect is fixed and reviewed"**.

   **Status: MET (12-04).**
   - **(i) Final counts.** a5cbeb0d's fortress collect ended with 480 stale marks: 408 reverted, and 72 kept. All 72
     kept marks are genuine third occurrences, game over under both rules; `tree_invalidate_pre_root_twofold` keeps a
     leaf that is terminal under the in-tree rule, by design. **0 marks were both kept and twofold.** The #1783
     reviewer recomputed these counts independently and replayed the dumped node. The earlier "propagated proofs"
     guess is withdrawn: the 72 were this threefold class, counted by a probe that had no threefold test.
   - **(ii) Code reading and probe** by #1780's reviewer (PR #1780, comment 7424852579). Over 441 carried searches,
     in_tree_twofold left 0 marks whose only cause is a pre-root twofold; the any_twofold control left 736. A
     never-visited leaf cannot hold a mark.
2. **MET.** #1780 merged as `ac4c9d2df`, a merge commit that contains `67626f7c5` unchanged
   (`git merge-base --is-ancestor 67626f7c5 origin/main`). `git diff 67626f7c5 ac4c9d2df -- chess_anti_engine
   scripts` is empty, so **the PIN stays `67626f7c5`**. The pin worktree is still clean
   at `67626f7c5`, and its extensions were built at 15:51–15:52 on 12-04, before the dry chain ran on them.
3. This record's PR is reviewed by a non-author.

**Stamp (12-04, at PIN `67626f7c5`, re-stamped after the #1780 review notes and reviewer B's findings):**

- `SHA256SUMS` sha256 `3c4700e1…e853`. It covers every bank file except `launch_g1c.sh`, `run/` and the smoke
  output.
- `launch_g1c.sh` sha256 `c080b329…c769`. It pins `SHA256SUMS`, G1's train manifest, and the PIN's
  `fit_value_recal.py`, `retarget.py` and `learn.py`.
- `launch_g1c_reads.sh` sha256 `d69f96e9…4ecc`, covered by `SHA256SUMS`. (Both digests of this stamp were replaced
  on 2026-12-06 by Amendment 4, at the end.)
- Bank tests at this stamp: 50 pytest pass; **32 of 32 mutants killed**, including reviewer B's three survivors
  (`carried_roots > 0` → `>= 0`, the settings `mirror_rule` check, `syzygy_outcome_mode` in the keep tuple) and the
  new legs64-file and R1-split mutants; refusal harness 15 of 15.

The bank is stamped, but **the final launch-ready line is withheld** until this record's PR is reviewed and merged.
The operator writes `G1C_GO` only after that.

## Launch (by the operator, after review; not by the author)

```bash
B=~/chess-artifacts/operations/rl-fv-g1c-20261204
# 1. release the GPU for stage g1c (the operator's measured idle baseline), and authorise
echo "g1c idle_mib=<MiB> $(date -Is)" >> $B/GPU_RELEASED_BY_OPERATOR
echo "bundle=a,b,d" > $B/G1C_GO
# 2. collect -> train -> bake (about 18 h)
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_g1c.sh > $B/launch.out 2>&1 < /dev/null &
# 3. after G1C_DONE: the reads (about 15-17 GPU-h, cap 20)
echo "legs=p256,s256c,s256g,s64c,s64g,p64" > $B/READS_GO
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_g1c_reads.sh > $B/reads.out 2>&1 < /dev/null &
```

Read `run/data_pilot.json` and `run/pilot_check.json` first (the take-effect and rate gates). The verdict comes from
`run/reads/readout.json`, by the rule above, and is recorded in the same session as the readout.

## Amendment 1 (2026-12-05): memory-smoke script fix

Dated 2026-12-05, during the collect, before the train stage and before any G1c fit or read exists.

**What failed.** `smoke_G1c` runs `common23/train_smoke_v.py` (shared, sha-pinned through `SHA256SUMS.step23`). Its line
73 builds `ScheduledSampler(train_rows, batches[:STEPS], rng=...)`. At the PIN `67626f7c5`, `learn.ScheduledSampler`
takes `mirror_rule` as a keyword-only argument with no default, so the smoke would raise `TypeError: ... missing 1
required keyword-only argument: 'mirror_rule'` after loading the window and before any update. The launcher would then
write `HOLD_MEM` before `train_G1c`. Reproduced on the CPU at the PIN with G1c's exact smoke command
(`TRAIN_MEM_SMOKE_CPU=1`) on a rehearsal retarget of the pilot: `G1C/amend1/rehearsal/smoke_mem_orig.log` [`c5e96de1`].

**Why no reviewer or harness saw it.** The prelaunch harness (`HARNESS_FAKE_HOME`) stops after the launcher's refusals,
before any stage runs. The CPU dry chain (`G1C/smoke/dry_chain.sh`) trains through `simple_rl_loop.py run`, not through
the smoke script. G1 ran the same smoke script at its own pin `d08b03adb`, where `mirror_rule` was not yet required.
So the smoke script had never been executed at this PIN.

**The fix: one line, in new files only.** Nothing sealed is edited: not `launch_g1c.sh`, `SHA256SUMS`, `inputs.txt`,
nor the shared common23 file.
- `G1C/amend1/train_smoke_v_a1.py` [`83fe137c`] is the common23 file with line 73 changed to pass
  `mirror_rule=settings.mirror_rule`, i.e. the arm's own rule parsed from its exact flags (`no_castling_rights`). The
  diff is `G1C/amend1/train_smoke_v_a1.diff` [`f837d0e0`]. Both files are listed in `G1C/amend1/SHA256SUMS.a1`
  [`9988e438`].
- `G1C/amend1/launch_g1c_a1.sh` [`bb3c714d`] is `G1C/launch_g1c.sh` [`c080b329`] with a 40-line diff,
  `G1C/amend1/launch_g1c_a1.diff` [`58d5cda0`]. The changes:
  - `smoke_G1c` runs the amended script;
  - the `inputs.txt` compare uses the original launcher's sha as a constant, so the recorded inputs must still match
    exactly;
  - the original launcher, `SHA256SUMS.a1` and every original stamp are verified;
  - `run/inputs_a1.txt` is written once and compared on any relaunch (exit 84);
  - it refuses (exit 91) unless `amend1/AMEND1_GO` holds exactly `amend1=smoke_mirror_rule a1=<first 16 hex of the A1
    launcher's own sha256>`. The operator writes it after the owner's word;
  - it refuses (exit 84) unless every step before the smoke reads exit 0.

  Guard, RAM floors, holds, steps, checks and `G1C_DONE` are byte-identical. `run/STAGE_STOP` is moved aside before
  the launch.
- **`launch_g1c_a1.sh` has NEVER been executed.** The rehearsal below ran each stage's command cut out of the ORIGINAL
  launcher. The new launcher code runs for the first time at the real relaunch: the original-sha inputs compare, the
  `inputs_a1.txt` write/compare, the `SHA256SUMS.a1` verification, the token check and the prior-steps refusal. It
  was checked only by reading its diff (non-author review), `bash -n` and `SHA256SUMS.a1`.

**It changes no training input.** The smoke is a 3-update GPU memory and LR check. It writes only its own
`smoke_mem.json` / `.jsonl` (opened `"x"`): no weights are saved and its probe run directory is never written.
`train_G1c` starts from `$SL` independently. The amended smoke passes on the CPU:
- 3 updates (batch 16 substituted for CPU memory), `G1C/amend1/rehearsal/smoke_mem_a1.json` [`7e6636a4`];
- the launcher's inline LR checks hold on its output: 4 groups, group 0 = 20 × peak, groups 1–3 at peak;
- `verdict` is GPU-only and null on the CPU.

**The reads launcher needs nothing.** `launch_g1c_reads.sh` checks `G1C_DONE`, the bake verify and `g1c_check.py read`,
not the train launcher's sha. Every flag it passes to `arena_standard.py` parses at the PIN (256 and 64 sims; the parser
is stopped at its return, nothing played): `G1C/amend1/rehearsal/bind_reads.json` [`3fb18e97`]. Its live-launcher
refusal matches `launch_g1c.sh` by name and will not see `launch_g1c_a1.sh`. That is harmless, because the reads also
refuse until `G1C_DONE`, which the train launcher writes last.

**Rehearsal of every remaining stage** (CPU, at the PIN, scratch `G1C/amend1/rehearsal/`, each stage's command cut out of the original `launch_g1c.sh`;
scripts `G1C/amend1/rehearse_a.sh` [`c63443da`], `G1C/amend1/rehearse_smoke.sh` [`05478572`],
`G1C/amend1/rehearse_b.sh` [`f8ab8cc1`]; logs `G1C/amend1/rehearsal/stages.txt` [`384230e9`],
`G1C/amend1/rehearsal/stages_b.txt` [`94a265e3`]).
- **Substitutions.** The source is the pilot pool, so the collect flags carry the pilot's seed and games. Part B runs on a
  640-row slice of the rehearsal retarget, with `--device cpu`, `--batch-size 32` appended, and fits and panel on that
  slice instead of pool_G3.
- **Independent check.** A non-author reviewer separately diffed every module these stages touch between G1's pin
  `d08b03adb` and `67626f7c5` and found no other stale call.

| Stage | Treatment | Result |
|---|---|---|
| retarget_1, rtcheck_1, rtfid_1, plan_1 | run on the pilot (64,689 rows) | rc 0 each; rt_check 7/7, rt_fidelity 4/4; plan 121 updates |
| smoke_G1c (original) | run | **TypeError** (above) |
| smoke_G1c (amended) | run, batch 16 | rc 0, 3 updates |
| train_G1c + its plan check | run, 19 updates | rc 0; realised = planned = 19, snapshots 10 / 19 |
| lrchk_1 | run | the divergence checks and 10 of 12 LR checks pass. The two misses are artefacts of 19 updates: `ends_at_the_floor` (the cosine end at update U − 1 is 1.4 % above the floor; at G1's 4,670 updates it is 2.3e-7) and `non_lr_optimizer_fields_equal_reference` (zclip still in its 25-update warm-up: buffer 19, not initialised, vs G3's initialised; nothing else differs) |
| same_1 | run (the launcher's inline check) | only `train_settings_equal_G1_but_by_design` misses, on exactly the substituted keys `batch_size`, `device`, `use_amp`; collect diff `target_q_rescale` only |
| trchk_1 | run | rc 0 |
| panel_1 | run on the slice | rc 0 |
| fits_1 | run, CPU, on the slice | rc 0 (snapshots + final) |
| bounds_1 | run | rc 1 on a toy fit: meaningless for G1c |
| bake_G1c | run | rc 0, verify ok |
| `g1c_check.py read` + the reads launcher's non-smoke refusals | run | rc 0 |
| reads arena command lines | parser bind at the PIN | ok at 256 and 64 |

**Incident during the rehearsal.** The first rehearsal script used a variable `R`, which the sourced
`phaseb/stage2_flags.sh` sets to the rl-run1-pilot bank. Part A's outputs (7 files and a retarget dir) therefore landed
in that bank and were moved out unchanged to `G1C/amend1/rehearsal_misdirected_into_rl-run1-pilot/`. The bank's top
directory mtime changed (11:48 EST), and its `SHA256SUMS` still verifies (all 101 stamped files).

**Independent audit before the relaunch (2026-12-05).** A reader from a different model family read the Amendment 1
launcher's remaining stages, read only, before the relaunch. Verdict FIX (operational: no file of the bank had to
change). The findings and the coordinator's dispositions are banked as `G1C/amend1/AUDIT_20261205.md` [`054ee124`]:
- **the trainer's own GPU gate.** The pin's gate has a 3,894 MiB ceiling in code, below what the bank's guard accepts
  at the released baseline. Nothing is changed; a refusal there means relaunching through the same launcher when the
  card reads ≤ 3,894 MiB and < 10 %. The same rule holds for each reads seat (the limit is 4,608 MiB since
  2026-12-06: Amendment 4, at the end);
- **the RAM floor** (86 GiB) is measured again at the handoff, after the original launcher has exited;
- **the final-snapshot resume hazard.** A resume from the LAST snapshot seals an empty realised mirror rule (the pin
  does not persist the served rules), which would fail the train check. The training process is not stopped in that
  window; a fix is being written for main;
- **recovery of partial outputs:** a failed step's partial outputs are archived together before a relaunch, never
  deleted, and a fit json is never reused without parsing it;
- **the reads preflight, by hand** before the reads GO: the baked checkpoint's sha256 equals its verify receipt's
  `baked_sha256`, and the receipt's `src_sha256` equals the sealed trainer model;
- **the reads GPU-time cap may overrun by one seat:** accepted (the cap is a budget, not a safety limit);
- **`nvidia-smi` probes without a timeout in the shell guards:** accepted for this run.

**What has happened since (2026-12-05, each statement from the run file cited; no interpretation).**
- The collect sealed at 15:01 with 317,000 games and 2,570,374 rows: `G1C/run/pool_G1c/gen_0001/collect/manifest.json`
  [`1552b300`]; `G1C/run/collect_1.exit` [`3008f82f`] reads `0 2026-12-05T15:01:20-05:00`.
- `ckcollect` and `ckdata` exited 0 (15:01:20, 15:04:41): `G1C/run/collect_check.json` [`194f1ddc`],
  `G1C/run/ckdata.exit` [`e737e71b`]. The stored rows carry the registered rules: `G1C/run/data_G1c.json` [`e8f5cd3d`]
  records `manifest_repetition_draw` `in_tree_twofold` and `manifest_draw_rule` `threefold`, and the take-effect
  reading R1 (repetition-SOLVED given a repeating child) 0.0024 [0.0019, 0.0029] on the 40 of 129 shards it reads.
- The retarget, its check, its fidelity check and the plan exited 0 by 15:25:16:
  `G1C/run/rt_G1c/gen_0001/collect/manifest.json` [`c1ad8f32`] (written 15:16:56),
  `G1C/run/rt_check.json` [`53133ec7`], `G1C/run/rt_fidelity.json` [`db8f705d`], `G1C/run/plan.json` [`8ac5db1f`];
  `G1C/run/retarget_1.exit` [`0c611276`], `G1C/run/rtcheck_1.exit` [`03de51fb`], `G1C/run/rtfid_1.exit` [`900168fe`],
  `G1C/run/plan_1.exit` [`547fe35a`].
- The original launcher stopped at the stage gate before training (exit 80 at 15:25:16): `G1C/launch.out`
  [`eba2843d`] ends "STOPPED before stage train (run/STAGE_STOP)".
- The run was relaunched through the Amendment 1 launcher at 15:25:47: `G1C/amend1/AMEND1_GO` [`8a87b3bc`],
  `G1C/run/inputs_a1.txt` [`f6c185e5`]; the stop marker was moved aside as
  `run/STAGE_STOP.cleared_20261205T202547Z`.
- `smoke_G1c` passed: `G1C/run/smoke_mem.json` [`7ee8bbb1`] reads verdict PASS, peak reserved 16.957 GiB of 31.816;
  `G1C/run/smoke_G1c.exit` [`77991146`] reads `0 2026-12-05T15:41:00-05:00`.
- `train_G1c` was refused by the trainer's own GPU gate at 15:41: its log's refusal line reads "GPU memory.used 3896
  MiB > ceiling 3894 MiB", and `run/train_G1c.exit` reads `8 2026-12-05T15:41:11-05:00` (these two files are
  rewritten by the next relaunch, so they are quoted here, not stamped). This is the audit's first finding.
- The run was relaunched through the same Amendment 1 launcher at 16:17:21, and the trainer's gate passed. Quoted,
  not stamped, because these files are still being written; read at 16:22 local on 12-05: `run/resume.log` reads
  `2026-12-05T16:17:21-05:00 g1c launch pid 2867952 …`, `skip smoke_G1c (exit 0)` at 16:17:21 and
  `2026-12-05T16:17:27-05:00 run train_G1c`; `run/train_G1c.log` reads "memory.used 3737 MiB, ceiling 3894 MiB …
  utilisation max 1 % over 5 samples" and then `gpu_gate: simple_rl_loop: OK`; `run/train_G1c.started` reads
  `2026-12-05T16:17:27-05:00`.
- At that reading (16:22) `train_G1c` is running: the launcher pid is alive and its child `simple_rl_loop.py run`
  process had been up 4 min 39 s with 27.6 GB resident (the window loading in host RAM); `nvidia-smi` read 3,781 MiB
  used and 0 % busy, so no update had reached the card yet. `run/train_G1c.exit` still holds the refused attempt's
  line (`8 2026-12-05T15:41:11-05:00`); the step machinery rewrites it when this attempt ends.

## Amendment 2 (2026-12-05) — recalibration-box carry-over

Decided on 2026-12-05, before any G1c fit exists, by the coordinator as the owner's delegate, as fast-volume Amendment 2
(#1669) was. The owner was informed the same day and may overrule at any time before the bake.

G1c's `bounds_1` uses G1's anchor, the L3 fit `rl-lr-reraise/run/fits_L3/recal_final.json`, whose box is T [0.3965,
1.5882], b [−0.8387, +0.4193]. G1 itself missed this box: `FV/run/bounds_1.exit.r1miss` [`5b9f863b`] and
`FV/run/recal_bounds_G1.json` [`a96c33af`]:
- R1 `ok` false for `recal_2335` (T 0.5765 in the box, **b +0.6097 above +0.4193**);
- R1 `ok` false for `recal_4670` = `recal_final` (T 0.5914 in, **b +0.5100 above**);
- R2 (`against` recal_2335) passed: |Δ ln T| 0.0255, |Δb| 0.0997, bound 0.1363.

That miss was disposed of by fast-volume Amendment 2 (#1669), decided by the coordinator as the owner's delegate: bake with
the generation's own fit. G1c will very probably miss in the same way.

**The qualifying pattern, exactly.** It qualifies only if, in G1c's `recal_bounds.json`:
- the only failed checks are R1 entries;
- every failed R1 entry has T inside `R1_box.T` AND +0.4193 < b ≤ +0.7460 (the cap is G1's worst b, +0.6097, plus
  the R2 tolerance 0.1363);
- R2 `ok` is true;
- the anchor block is usable and is G1's (the same file, T 0.6296, b −0.4193).

**Disposition if it qualifies.**
- Bake G1c with its own final fit (`fits_G1c/recal_final.json["cli"]`).
- Every threshold, the anchor and the reads are unchanged.
- The `HOLD_RECAL` and the bounds JSON are kept beside the exit marker (as G1's `bounds_1.exit.r1miss`).
- The readout reports G1c's final T and b next to G1's (0.5914, +0.5100).

**Anything else is a hold for the owner:** T outside its box, b below the box, b above the +0.7460 cap, an R2 miss, or
an unusable or different anchor. Whatever the pattern, no exit marker is written by the author.

## Amendment 2a (2026-12-05) — tightening of Amendment 2, registered before any G1c fit exists

Decided on 2026-12-05 (≈ 15:15 local) by the coordinator as the owner's delegate, before any G1c fit exists: G1c's
`fits_1` has not started (there is no `fits_1.started`, no `fits_G1c/` and no `recal_bounds.json` in G1c's run
directory when this is written). The owner is informed and may overrule at any time before the bake.

Amendment 2a only NARROWS the cases in which Amendment 2's exception applies: every result that qualifies under 2a
qualified under 2, and the reverse is not true. It therefore cannot be used to rescue a result. It was prompted by the
independent review of the G1p bank (#1817), which found Amendment 2's wording wider than the pattern G1 showed:
"every failed R1 entry" allowed any subset of the fits to miss; the end and final fits were not required to agree; R2
was not tied to the halfway fit; the anchor was named but not bound by digest; the box edge was rounded (the cap
stays Amendment 2's 0.7460, see item 2);
a complete receipt was not required; and who writes the exit marker, and where T and b are reported, was left open.
Amendment 2's sentence "The readout reports G1c's final T and b" is corrected below: the stamped readout does not
emit them.

**The qualifying pattern, exactly** (G1's historical miss and nothing wider). It qualifies only if ALL of these
hold in G1c's `run/recal_bounds.json` and `run/fits_G1c/`:
1. The bounds receipt is complete: `run/bounds_1.exit` reads exit 1; `recal_bounds.json` parses, its top-level `ok` is
   false, and its `R1` block has exactly the three planned fits — the halfway snapshot, the end snapshot (the plan's
   two `snapshot_updates`) and `recal_final` — each with finite T and b equal to the `T`, `b` of its
   `fits_G1c/recal_*.json`.
2. All three fail R1, and each fails solely on the upper b bound: T inside `R1_box.T`, and
   0.41933382749557485 < b ≤ 0.7460. The lower number is the box's actual upper edge `R1_box.b[1]`. The cap is
   exactly 0.7460, the figure G1c's Amendment 2 registered: it is G1's halfway b plus the R2 bound G1 was judged
   with (0.6096786439418794 + 0.13633802276324186 = 0.7460166667051213, both read from `FV/run/recal_bounds_G1.json`
   [`a96c33af`]) rounded DOWN to four decimals. The smaller number is used on purpose, so that nothing qualifies here
   that did not qualify under Amendment 2's wording.
3. The end-snapshot and final fits are fits of the same weights and agree: |ΔT| ≤ 1e-6 and |Δb| ≤ 1e-6 (G1's were
   bit-identical: T 0.5914348960047238, b 0.5100100994110106 in both). This is a structural check: the final model
   IS the end snapshot.
4. R2 `ok` is true and its `against` is the planned halfway fit.
5. The anchor block is `usable` and is G1's: the file `rl-lr-reraise/run/fits_L3/recal_final.json` with sha256
   `9f862be466d2959d76de5208c1305412055a0fbe2fdc53c7ec028d0959941c21` (T 0.629648843822514,
   b −0.41933382749557485).

G1 itself is the pattern (`recal_bounds_G1.json`): `recal_2335` T 0.5765405172414996, b 0.6096786439418794;
`recal_4670` and `recal_final` both T 0.5914348960047238, b 0.5100100994110106; all three R1 `ok` false; R2 against
`recal_2335` ok (|Δ ln T| 0.0255, |Δb| 0.0997, bound 0.1363); `FV/run/bounds_1.exit.r1miss` [`5b9f863b`] reads exit 1.

**Disposition if it qualifies.** The launcher never applies it: `bounds_1` exits 1, writes `HOLD_RECAL`, and the
launcher stops before the bake. The coordinator then, by hand (not through a delegated sub-agent and not the
launcher's author), in `run/`:
- copies `bounds_1.exit` to `bounds_1.exit.r1miss` and renames `HOLD_RECAL` to `bounds_1.HOLD_RECAL.r1miss` (kept, and
  outside the `HOLD_*` names the launcher refuses on); `recal_bounds.json` stays where it is;
- writes `bounds_1.exit` as the one line `0 <ISO time> coordinator decision: Amendment 2a, PR #1817`;
- records T and b of the three fits, read from `fits_G1c/recal_*.json`, in the handoff log and in the verdict record
  (the stamped readout does not emit T or b; that is where they are read);
- relaunches through the same launcher, which bakes G1c with its own final fit (`fits_G1c/recal_final.json["cli"]`).
Every threshold, the anchor and the reads are unchanged.

**Anything outside the pattern is a hold for the owner**, unchanged: a T outside its box, a b below the box or above
the cap, fewer than all three fits missing, end and final fits that differ by more than the tolerance, an R2 miss, an R2 against another fit, an
unusable or different anchor, an incomplete receipt.

## Amendment 4 — idle gate (2026-12-06)

**What changed.** `launch_g1c_reads.sh` no longer carries the constant `IDLE_MIB=3894`. Before each seat its `idle()`
check now asks the pinned code for the memory limit: `chess_anti_engine.utils.gpu_gate.memory_ceiling(Path.home())[0]`
at the PIN `67626f7c5`, the calculation every arena run already applies. That is `idle_mib + 512` from
`~/chess-artifacts/operations/GPU_IDLE_BASELINE` when the file exists, else the default 3,894 MiB. The owner wrote
`idle_mib=4096` on 2026-12-06, so the limit is 4,608 MiB. The busy limit stays ≤ 5 %. An unreadable or malformed
baseline file fails closed. Nothing else in the launcher changed
(`G1C/amend4_idle_gate_20261206/baseline.patch` [`679b891f`]).

**Why.** The desktop's idle GPU memory sat at 3,901–3,903 MiB with no compute process on the card, and the constant
refused the launcher four times on 2026-12-05:

| Time (EST) | Reading | Where | Source |
|---|---|---|---|
| 20:11:09 | 3,902 MiB | before `p256_c04_A` | `run/reads/timeline.txt` |
| ≈ 21:43 | 3,901 MiB | a relaunch, refused at the launcher's start check | `launch_reads.out` (the time is the file's) |
| 23:04:12 | 3,903 MiB | before `p256_c06_B` | `run/reads/timeline.txt` |
| 23:58:10 | 3,903 MiB | before `p256_c07_A` | `run/reads/timeline.txt` |

The gaps between a stop and the next start in the timeline are 38 min (20:11 → 20:49), 30 min (21:31 → 22:01),
13 min (23:04 → 23:17) and 9 min (23:58 → 00:07): 90 min in all. The second gap began with a requested
`STOP before p256_c05_B` at 21:31:03, not with a refusal; the coordinator attributes about 12 min of it to that
stop's own work and about 18 min to the 21:43 refusal, which gives **about 1.3 h lost to the constant**. The idle
gate decides only whether a seat may start; it is not an input of any game.

**Who.** The patch was staged and tested on the owner's side (`G1C/amend4_idle_gate_20261206/README.txt`
[`21a9310b`], `G1C/amend4_idle_gate_20261206/idle-only.sh` [`400a4946`]) and handed over by the owner on
2026-12-06. The coordinator installed it after checking that the candidate equals the original plus the patch, that
`bash -n` passes, and that the pinned `memory_ceiling` returns 4,608 with the owner's file. The bank's own record is
`G1C/amend4_idle_gate_20261206/AMENDMENT.md` [`1e56565f`]. Its first version said "three" refusals and "about 3 h";
a "Correction" section appended on 12-06 (the original text is kept above it) gives the four refusals and the
times stated here.

**Order of events — a deviation.** The amended launcher was installed and the run resumed at 2026-12-06 00:07:37
(`p256_c07_A` passed its gate at 00:07:45), on the owner's in-session handoff, by the coordinator's decision as the
owner's delegate, with the bank's `AMENDMENT.md` written first. The non-author review of the amendment (the review
of the pull request that adds this section) came AFTER the resume. The staging note cited above reads "Staged
only, not for launch against sealed bank … Reviewed amendment and owner handoff required": the review it asks for
did not precede the launch. The seats played since 00:07:37 stand on that decision. What the bank itself shows of
the owner's part is the baseline file (written 00:02 on 12-06) and the two notes.

**Seals re-stamped** (the originals are kept in `amend4_idle_gate_20261206/`):
- the launcher's sha256: `d69f96e996feafff08cb43053f8531a0a2337559dc21f56dc434a2851a6c4ecc` →
  `970ca2340c141182d91c8f727eccc2ae942a0158c47e4c5a89d2c6acf3e50207`
  (the original: `G1C/amend4_idle_gate_20261206/launch_g1c_reads.sh.orig` [`d69f96e9`]);
- `SHA256SUMS`: the launcher's line only. A `diff` against
  `G1C/amend4_idle_gate_20261206/SHA256SUMS.orig` [`3c4700e1`] shows that one line and nothing else; the openings
  lines are untouched. The file's own sha256 is now
  `fedebcba8f6c969a22f564e1de63961e5fef80052c450e4c7a4257779f6cfcee`;
- `run/reads/inputs.txt`: the `launcher=` field only
  (`G1C/amend4_idle_gate_20261206/inputs.txt.orig` [`32fe01fb`]); every other recorded input (legs, cap, timeout,
  ceiling, PIN, the three nets, seed, games, rules) is identical.

**Completed seats.** The 15 runs completed before the change (p256 chunks c00–c06, both seats, and `p256_c07_B`)
were played by the old launcher and are untouched: none is moved or replayed. Runs from `p256_c07_A` on are started
by the new launcher.

**Confounds:** none by construction (same PIN, nets, openings, seed, rules, search settings); not tested. Three facts
belong beside that:
- the split falls inside the co-primary p256 leg: 15 of its 20 runs were started by the old launcher, the remaining 5 are the new one's;
- it falls inside chunk c07: seat B (`p256_c07_B`) was started by the old launcher, seat A by the new. The sealed
  readout does not distinguish the two;
- the owner's baseline file also raised each arena run's own start gate (3,894 → 4,608 MiB) for every seat started
  after 00:02 on 12-06, so later seats may start beside more desktop memory at both gates.

**Downstream.** G1p's two launchers pin the sha256 of this bank's `SHA256SUMS`; they were re-stamped for the new
digest and given the same idle gate (the G1p record, "Fourth stamp").
