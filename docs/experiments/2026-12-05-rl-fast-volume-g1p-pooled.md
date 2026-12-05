# 2026-12-05: RL — pooled fast-volume generation (G1p): one net from the SL base on G1's pool + G1c's pool, each row once (registered, not launched)

Bank: `~/chess-artifacts/operations/rl-fv-g1p-20261205/` (`G1P/` below). Read only: fast-volume G1's bank
`~/chess-artifacts/operations/rl-fast-volume/` (`FV/`) and G1c's bank `~/chess-artifacts/operations/rl-fv-g1c-20261204/`
(`G1C/`, sealed). Nothing here touches the live training deployment or its yaml. **G2 stays held** pending the owner's
A/B/C decision (PR #1723, untouched). Bank prefixes (`G1P/`, `G1C/`, `FV/`) are in the evidence log's prefix table;
citations are checked with `scripts/verify_evidence_stamps.py --prefix-source docs/experiments/2026-11-21-rl-loop-evidence-log.md`.

Code this run needs, both on main before launch:
- PR #1802: the bit-packed in-RAM training window (`--pack-window-rows`);
- PR #1804: the multi-source union collect (`simple_rl_loop.py union --accept-collect-rules ...`).

**Correction to the G1c record (2026-12-04), stated, not rewritten there:** its "pooled follow-up" section says
"`6fe291886` makes the trainer refuse mixed-rule pools". That is wrong. `6fe291886` refuses mixed draw rules in the
Ordo and arena result pools (`claimable_outcome.require_single_draw_rule`, `ordo_pooled_fit --allow-mixed-draw-rules`);
it does not touch simple_rl's trainer. What blocks a pooled simple_rl phase is the arm structure: one generation
references exactly one source collect (`reference.py`), `settings_diff` refuses a source whose collect settings differ
from the arm's, and the trainer holds the whole window in host RAM (below). PR #1804 and PR #1802 remove those
blocks.

## Question and hypothesis

**Owner request (2026-12-04, G1c):** "if its identical we have double the data and if its better than we won so it's
win/win either way". **Owner, 2026-12-05 ≈ 10:00 (verbatim):** "im not 100% convinced that 256 sims matter more than
64 sims, ideally we would just have a outside of error bars improvement on both". G1c's action rule, as amended on
2026-12-05 before any G1c read (G1c record, Amendment 3), pools G1 + G1c unless G1c is WORSE at either sim count, and
extends G1c instead if G1c is BETTER at both.

**Hypothesis (a PACKAGE, not one variable).** One shuffled pass from the SL base over ≈ 4.8M distinct fast-volume rows
(G1's ≈ 2.4M + G1c's ≈ 2.4M train rows), which at batch 512 is also ≈ 2× the updates on a 2×-stretched schedule, makes
a stronger net, at 256 AND at 64 sims, than either parent (one pass over one pool). A verdict is credited to the package
(2× distinct rows + 2× updates on a stretched schedule), never to "the net is data-limited".
- **Why the separating control is not run.** G1 retrained on its own pool for ≈ 9,340 updates (two presentations per
  row, the same stretched `cosine-phase`) would separate more rows from more updates and stays within "≤ 2 views per
  row", but it breaks the owner's "each stored row used exactly once". It is excluded for that reason.

What each banked result predicts:
- **Fit probe (2026-12-01, read 12-02: "(A) data-limited"):** the SL base keeps lowering held-out loss on fresh 64-sim
  targets well past one epoch on a fixed set → more distinct rows should help. Predicts G1p > both parents.
- **More data used once (RL run 1, kC vs parent +5.08 [+0.48, +9.67]; data volume 3.47× rows once improved):** rows
  used once scale. Predicts G1p > both parents at 64 sims; says nothing at 256.
- **Wide window W (2026-11-29, W vs G3 +0.52 [−4.84, +5.89], not resolved):** one off-policy pass over four banked pools
  matched, did not beat, the four-generation chain. Predicts a small or no gain from pooling off-policy rows.
- **G1's gain shrinks with depth (+19.2 at 64 sims, +1.5 [−5.6, +8.6] at 256):** whatever fast-volume training learns
  is mostly a 64-sim gain. Predicts G1p's 256-sim gain over its parents is small even if its 64-sim gain is real.
- **G1c pilot mechanism readings (12-05):** the in-tree rule takes effect in search (R1 0.0019 [0.0004, 0.0037] vs G1
  0.906) but the data's repetition footprint moves little (R2 0.462 vs 0.350; threefold-ended 10.7 % vs 12.4 %). Predicts
  G1 ≈ G1c, which is the case in which pooling is the action.

## The pooled data

| Pool | Collected at | Rule set (search + game end) | Train mirror rule in its own run | Rows | Train rows (holdout 0.05) |
|---|---|---|---|---:|---:|
| G1 (`FV/run/rt_G1`, the no-rescale retarget of `pool_G1`) | `d08b03adb` | any_twofold + claimable | all (legacy) | 2,515,881 | 2,390,870 |
| G1c (`G1C/run/rt_G1c`, its retarget) | `67626f7c5` | in_tree_twofold + threefold | no_castling_rights | ≈ 2.5M (filled at launch) | ≈ 2.4M |
| **union** (`G1P/run/union`) | | both, named exactly | **no_castling_rights for every row** | ≈ 5.0M | ≈ 4.8M |

- Built by PR #1804's `union`: both retargets' shards copied byte for byte and renumbered (G1c first, the primary,
  then G1), games and starts concatenated, nothing rebuilt. The union refuses unless both sources were played by the SL
  base (`a39f900c…`, both manifests' `checkpoint` and both `gen_0000` models), use the same TRAIN openings, are
  uncapped, and differ only in seed, games, repetition_draw, draw_rule and execution-only fields (G1's manifest
  has no q_spread_floor key: a collect sealed before #1582 ran the fixed legacy 1e-8, the pilot's value; the union
  normalises an absent key to 1e-8 explicitly and refuses any real difference)
  (every difference is recorded per source). `--accept-collect-rules
  in_tree_twofold+threefold,any_twofold+claimable` names exactly the two rule sets; any other set is refused.
- **Game ids are not remapped.** A game id is the content hash of the game (opening, moves, result, length). An id
  shared by both pools is the identical game: the held-out split, the probe and `value_row_choice` treat it
  identically, so each pool's held-out games are exactly those it held out in its own run and an identical game can
  never be trained from one pool and held out from the other. Measured on G1 vs the G1c pilot: 3 shared ids among
  316,003 + 7,983 (the wide-window precedent: 13 repeated ids in 91,750 games, kept and counted). The union records
  the count. (Spec deviation, stated: the coordinator's brief asked for remapped unique ids; remapping would break the
  same-games held-out property it also asked for, and would let a shared game leak across the split.)
- **Each row is presented exactly once**: one exact-once phase, `--presentations 1`. The mirror is an augmentation of
  that presentation (a coin per presented row, restricted by the rule), not a second view, so no row has more than one
  view.
- **Mirror rule: `no_castling_rights` for both pools' rows** (owner, 2026-12-01). Verified in code: the rule is a
  trainer-side batch tag (`learn.with_mirror_rule` → `augment.maybe_mirror_batch_arrays`), applied per served batch to
  whatever rows the batch holds; nothing about it is stored in a shard. G1's rows were mirrored under `all` in G1's own
  run; here they are not mirrored when they carry castling rights. The train check requires the realised rule and a
  castling-rights row count > 0 from BOTH sources.

## Training (G1's recipe, twice the rows)

- From the SL base, G1's flags (`FV`'s `TRAIN` + G1's arm flags): Aurora, hparams from the init checkpoint, fresh
  optimizer state, batch 512, holdout 0.05, outcome-only value (`--value-outcome-weight 1 --value-search-weight 0`),
  `--no-target-q-rescale`, L3 `cosine-phase` 9e-06 → 3e-06, plus `--mirror-rule no_castling_rights` and
  `--pack-window-rows`.
- **Steps.** The plan doubles: ≈ 9,340 updates (G1 4,670) at the same batch, so the per-row coefficient (1 / 512) and
  rows per step are unchanged. `cosine-phase` sets the cosine period to the phase's planned updates, so the schedule has
  G1's shape (9e-06 → 3e-06) stretched over twice the steps: each LR value is applied to twice the rows. The SL base's
  LR ended at the RL rates (2026-11-27), so no step is above a rate the base has already trained at. Snapshots at the
  half and the end, as G1.
- Recalibration vs the SL base, bounds and the bake are G1's steps unchanged.

## RAM (measured)

The trainer loads the whole window into host RAM (`learn.load_window` → `collect.gather_rows`; it does not stream).
Measured on G1's own retarget shards (`window_bench.py`, `G1P/prelaunch/bench_*.json`):

| Window | Bytes per train row | Peak RSS |
|---|---:|---:|
| unpacked, 152k / 305k rows (`G1P/prelaunch/bench_dense_8.json` [`e14f2d62`], `G1P/prelaunch/bench_dense_16.json` [`4c2ec0f8`]) | 27,992 | 5.76 / 9.94 GiB (slope 27.5 KB/row → ≈ 64 GiB at G1's 2.39M) |
| packed, 152k / 305k rows (`G1P/prelaunch/bench_packed_8.json` [`36dbbca6`], `G1P/prelaunch/bench_packed_16.json` [`3910affd`]) | 6,807 | 3.60 / 4.77 GiB |
| **packed, all of G1 (2,390,870 train + 125,011 held out; `G1P/prelaunch/bench_packed_fullG1.json` [`cb978262`])** | **6,807** | **20.7 GiB** |

G1p ≈ 4.8M train + 0.25M held-out rows: packed ≈ 4.8M × 6.8 KB + 0.25M × 28 KB ≈ 39.6 GB + the process ≈ **42 GiB**
(unpacked it would be ≈ 140 GB; the host has 98 GiB). **G1P's RAM floor before smoke and train: 56 GiB available**
(42 GiB + 14 GiB margin for the load temporaries, ≈ 1–1.5 GB per shard, and the process; G1's own floor of 86 GiB
covered an unpacked window measured at 27.5 KB/row, ≈ 64 GiB). A packed 317k-game run would
need ≈ 21 GiB + margin: floor 35 GiB (the template's 86 GiB stays in the sealed G1c bank, unchanged).

## Reads

**The owner's bar, plainly.** The owner's bar (≈ +15 Elo, twice, then scale) is read against the SL base **at both 256
and 64 sims** (legs `l256` and `l64`, 4,000 games each, expected half-width ≈ 7.1 and ≈ 7.8), reported side by side
with the parent contrasts. G1's +19.2 [+14.8, +23.6] at 64 sims is outside its error bars; at 256 sims G1 vs SL is
unresolved, +1.5 [−5.6, +8.6].

**Better parent (BEST), fixed from G1c's reads before G1p exists.** From G1c's banked readout
`G1C/run/reads/readout.json` (G1c − G1; fields `E.p256` and `E.p64`, each `elo` and `elo_ci95`), by
`G1P/best_parent.py`:
1. G1c if G1c − G1 has LB95 > 0 at both counts (in that case G1p is not run: Amendment 3 extends G1c instead);
2. G1 if G1c − G1 has UB95 < 0 at both counts (in that case G1p is not run either: G1c is WORSE);
3. otherwise G1c if `E.p256.elo + E.p64.elo ≥ 0`, else G1 (the sign of the SUM of the two point estimates).
OTHER is the remaining parent. The reads launcher writes `G1P/run/reads/best.json` (the rule applied, the sum, both
shas) before the first arena and refuses if it would change. `G1C/readout_g1c.py` prints a p256-only verdict line; the
rule above reads only the per-leg numbers.

**Deciding yardstick: TWO co-primary matches, G1p vs BEST, at 256 sims (`q256`) and at 64 sims (`q64`), 8,000 games
each** (10 chunks × 2 seats × 400 games; 2,000 opening units). Openings `G1C/openings/chunk_c0*.txt` (`chunk_c00` …
`chunk_c09`; G1c's design: 2,000 EVAL rows at stride 2, interleaved). Every run, from the G1p pin worktree with the
production interpreter, for chunk `KK` in 00..09 (even chunks seat A then B, odd B then A), with
`SYZ=~/projects/chess/data/syzygy_3-4-5:~/projects/chess/data/syzygy_6`, and `S` = 256 with `L` = `q256`, then
`S` = 64 with `L` = `q64`:

```bash
# seat A: G1p is the arena's candidate
PYTHONPATH=. python -u scripts/arena_standard.py --mode matched_sims --sims $S --search-shape training \
  --no-gumbel-noise --compile off --openings-fen G1C/openings/chunk_cKK.txt --max-plies 600 --on-max-plies draw \
  --draw-rule threefold --cand-gumbel repetition_draw=in_tree_twofold --ref-gumbel repetition_draw=in_tree_twofold \
  --syzygy "$SYZ" --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed 2026120551 --games 400 \
  --candidate G1P/run/G1p_baked.pt --reference "$BEST" --label ${L}_cKK_A \
  --games-out G1P/run/reads/arenas/${L}_cKK_A/${L}_cKK_A.games.jsonl \
  --pgn-out G1P/run/reads/arenas/${L}_cKK_A/${L}_cKK_A.pgn --out G1P/run/reads/arenas/${L}_cKK_A/results.jsonl
# seat B: the same with the nets swapped
PYTHONPATH=. python -u scripts/arena_standard.py --mode matched_sims --sims $S --search-shape training \
  --no-gumbel-noise --compile off --openings-fen G1C/openings/chunk_cKK.txt --max-plies 600 --on-max-plies draw \
  --draw-rule threefold --cand-gumbel repetition_draw=in_tree_twofold --ref-gumbel repetition_draw=in_tree_twofold \
  --syzygy "$SYZ" --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed 2026120551 --games 400 \
  --candidate "$BEST" --reference G1P/run/G1p_baked.pt --label ${L}_cKK_B \
  --games-out G1P/run/reads/arenas/${L}_cKK_B/${L}_cKK_B.games.jsonl \
  --pgn-out G1P/run/reads/arenas/${L}_cKK_B/${L}_cKK_B.pgn --out G1P/run/reads/arenas/${L}_cKK_B/results.jsonl
```

These are G1c's read commands (`G1C/launch_g1c_reads.sh`) with the nets, labels and seed changed; `G1P/launch_g1p_reads.sh`
runs exactly these. `--games-out` banks every game with its pair id and opening (rule 4); the readout re-analyses those
files, never re-plays.

**Readout:**
`python G1P/readout_g1p.py G1P/run/reads/arenas --g1p G1P/run/G1p_baked.pt --best "$BEST" --other "$OTHER" --sl
~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt --out G1P/run/reads/readout.json` — G1c's `readout_g1c.py` with
the legs renamed and the co-primary rule below: the same estimator imports, pinned `contrast_v.py` sha256
`2be3fee98c14…` and `contrast_v2.py` sha256 `ab514cae5450…` (both in `~/chess-artifacts/operations/rl-value-followup/`),
the same per-opening seat-balanced excess, normal 95 % interval and refusals.

**Claim rule on (`q256`, `q64`)** (precedence top to bottom) **and pre-committed action per verdict** (the coordinator's
decisions, 2026-12-05):
- **WORSE: UB95 < 0 at either count — the kill branch.** G1p is discarded as a parent; the mixed-label pool is the named
  suspect; the follow-up is the mechanism comparison of G1p against both parents and the SL base, not another pooled
  run.
- **BETTER: LB95 > 0 at both counts.** G1p becomes the candidate parent. The next generation needs its own registration
  and the owner's decision on the held G2 (PR #1723 stays untouched); nothing launches automatically.
- **PARTIAL: LB95 > 0 at one count and UB95 ≥ 0 at the other** (the verdict names which). Reported as partial; G1p may be
  carried as a candidate parent only with the owner's word.
- **EQUIVALENT: UB95 < +3 at both counts, or NOT RESOLVED (anything else).** Doubling the rows at this recipe does not
  buy strength at these depths: no further volume at this recipe; the next lever is chosen from the mechanism readings
  and registered separately; the better parent stays the reference net.
- A max-plies draw share above 0.25 % in any read run holds the verdict.
- In every case the verdict PR is written in the same session as the readout, with the mechanism readings.

**Power** (half-widths from the banked reads, as in the G1c record: ≈ 5.0 at 256 sims and ≈ 5.5 at 64 sims for 8,000
games; SE 2.55 / 2.82). Assuming the two matches are independent given the true effects, at the same true effect δ at
both counts:

| True δ (both counts) | P(LB95 > 0) at 256 | P(LB95 > 0) at 64 | P(BETTER: both) |
|---:|---:|---:|---:|
| +5 | 0.50 | 0.43 | 0.21 |
| +7 | 0.78 | 0.70 | 0.55 |
| +10 | 0.975 | 0.94 | 0.92 |
| +15 | > 0.999 | > 0.999 | > 0.999 |

The conjunction is detected with 80 % power at δ ≈ +8.7 (a single 256-sim match: ≈ +7.1). P(EQUIVALENT: UB95 < +3 at
both) at a true 0 is ≈ 0.04: equivalence is almost never resolved at this size, so a null result will mostly read NOT
RESOLVED, whose action is the same as EQUIVALENT's.

**Further legs, in this order after `q256` and `q64`, the same commands with the leg's nets, sims and label:** `l256`
G1p vs the SL base at 256 (5 chunks, 4,000 games); `l64` G1p vs the SL base at 64 (5 chunks, 4,000 games); `o256` G1p
vs OTHER at 256 (5 chunks; the first leg dropped if the 20 GPU-h cap would be passed; the launcher's projection is
q256 chunk 0 × 10 × 2.44).
- **`l256` / `l64` against the owner's bar:** each point estimate and its 95 % interval is reported against +15, side by
  side with `q256` / `q64`. One look at 4,000 games per count: an interval containing +15 neither meets nor misses the
  bar, and meeting it ("twice") needs its own registered confirmation.

**Mechanism readings (accompany the verdict; no rule):** the lineage-mechanism instruments
(`~/chess-artifacts/operations/rl-lineage-mechanism-20261201/scripts/`), each on the child vs **both parents and the SL
base**: raw-policy deep-SF regret (readings 1 / 3, `roots_children.py` + `analyze.py`), stored-input 1-ply value regret
on the frozen audit set (reading 2c's `run_r2c_g1.sh` with the net swapped), policy KL child vs each of the three
(reading 5, `r5_roots.py` + `r5_analyze.py`), and sibling ordering (reading 4b, `reading4b.py`). CPU, after the
co-primary legs.

## Trigger and branches (pre-committed)

G1c's reads decide, under the G1c record's Amendment 3 (dated 2026-12-05, before any G1c read; the coordinator's
decision after the owner's statement above; the owner is informed and may overrule):
- **G1c PARTIAL, EQUIVALENT or NOT RESOLVED → G1p runs** as registered here.
- **G1c BETTER at both counts → G1 is NOT pooled** (it would add rows of the convention the reads found weaker at both
  depths); G1c is **extended** instead: a second 317k-game collect with G1c's flags, then the union of G1c + G1c-ext
  (one rule set, `--accept-collect-rules in_tree_twofold+threefold`), trained as above. The extension needs its own
  registration (its seed, pilot, budget, ≈ 13.6 h collect); this record does not launch it.
- **G1c WORSE at either count → no G1p** (stop and unpick the bundle as G1c's record registers).

## Confounds

1. **Two draw conventions in one label set.** G1's rows: search any_twofold, games end at a claimable threefold;
   G1c's: in-tree twofold, genuine threefold. From G1c's pilot vs G1: repetition-solved twofold children 0.0019 vs
   0.906 of rows with one (the policy target's repeat-move values differ on ≈ 3 % of rows, G1's R4); losing-side target
   mass on an available repeat 0.462 vs 0.350; threefold-ended games 10.7 % vs 12.4 %; losing-side rows labelled draw
   from a repetition-ended game 4.3 % vs 5.1 %. The pooled net sees both on the ≈ 3 % of rows with a repeating child.
2. **Two mirror histories.** G1's rows were mirrored under `all` in G1's run; here `no_castling_rights` applies to all
   rows. G1p vs G1 therefore also changes G1's rows' augmentation.
3. **Steps double** (≈ 9,340 vs 4,670) on a stretched LR schedule: G1p differs from each parent in total updates as
   well as rows. Separable only by a two-presentation control, which is excluded because it breaks "each row used
   once" (Hypothesis); any verdict is the package's.
4. **The in-RAM representation changed** (`--pack-window-rows`, PR #1802). Proven bit-identical: every served batch
   tensor of a fixed-seed epoch, mirrored under both rules, plus the held-out rows, byte for byte against the unpacked
   loader, on a real collect in CI and on two real G1 and two real G1c-pilot shards by hand (reproduced by the
   reviewer on three other banked shards); every one of G1's 2,390,870 train rows passed the load-time binary-plane
   check; and whole two-generation `simple_rl_loop` runs with and without the flag give equal weights, summaries and
   presented rows and seal (CI, `tests/test_simple_rl_packed_rows_e2e.py`). The flag is memory-only: not in the run
   config or the snapshot resume key, so it can be switched on mid-phase.
5. **Code since G1c's pin `67626f7c5`.** The G1p pin is main's merge of PRs #1802 and #1804. The training path changed
   by **#1797** (proven-draw rows keep search WDL (0, 1, 0)): a **proven no-op at value-search-weight 0** — the changed
   branch runs only when `uses_survivor_value()` (search weight > 0 and source survivor_q); G1/G1c/G1p use
   outcome-only value with `stored_search_wdl`. Checked: `prepare_targets` output on 40,014 G1 retarget rows and
   21,389 G1c-pilot rows, under G1's own train settings, is byte-identical at `67626f7c5` and at `96cfc9b20`
   (#1802's head, which contains main `23987c167`'s #1797; `G1P/prelaunch/targets_67626f7c5.json` [`e0277268`], `G1P/prelaunch/targets_96cfc9b20.json` [`df817409`]; each JSON
   records the commit it ran at and an empty dirty-file list). Every
   other change on main since `67626f7c5` is in UCI, search (`mcts/`, `_mcts_tree.c`, `gumbel_c.py`), selfplay's
   `network_turn.py`, TB probing, inference and tests, outside the training path
   (`G1P/prelaunch/diffstat_since_67626f7c5.txt` [`b112dfe8`]). The search changes do touch the READS: G1p's matches run
   at the G1p pin with both seats on the same code, so each contrast is internally consistent, but G1p's reads are
   never pooled or differenced with G1c's (played at `67626f7c5`).
6. Each parent's own seed; G1p's train seed is G1c's (2026120441), recorded.
7. **Shared game ids: a stated exception to "exactly once".** A game id is a content hash, so an id in both pools is the
   identical game, and its positions are presented once from each pool, with targets searched under different rules
   (two views of the same input). Measured: 3 ids shared by G1 and the G1c pilot's 7,983 games (3 pilot rows; 10 G1
   rows, including G1's own repeats); projected at G1c's 317,000 games ≈ 119 games (≈ 0.005 % of rows). The union
   records the realised count (`union.game_ids_shared_across_sources`), filled in at the readout. Kept, not dropped:
   the union copies shards byte for byte, and dropping a duplicate deterministically would need either a shard
   rewriter or a per-row exclusion mask in the trainer's loader, which no bank has used (the wide-window precedent:
   13 repeated ids, kept and counted). Held-out consistency holds either way: both copies fall on the same side of
   the split.

## Budget and timeline

| Stage | Where | Estimate |
|---|---|---|
| union (copy ≈ 14 GB) + checks | CPU | ≈ 0.3 h |
| plan + smoke (a packed load of ≈ 5M rows: ≈ 20–35 min) | CPU + GPU | ≈ 1.0 h |
| train (≈ 9,340 updates at G1's ≈ 0.77 s) | GPU | ≈ 2.0 h |
| panel, fits, bounds, bake | GPU + CPU | ≈ 0.5 h |
| **subtotal to `G1P_DONE`** | | **≈ 4.3 h** (the train step adds its own ≈ 20–35 min load; ≈ 3.5 GPU-h) |
| co-primary legs: q256 (8,000 at 256) + q64 (8,000 at 64) | GPU | ≈ 6.7 h + ≈ 1.9 h |
| further legs: l256 + l64 + o256 | GPU | ≈ 3.4 h + ≈ 1.0 h + ≈ 3.4 h; cap 20 GPU-h total (o256 dropped first) |
| mechanism readings | CPU | ≈ 4 h, after the deciding leg |

## Recovery

Every step resumable (exit 0 skipped); the union is a new artifact built in a `.partial` dir and renamed (a kill leaves
nothing a rerun refuses); nothing writes into `FV/` or `G1C/`; `touch G1P/run/STAGE_STOP` stops at a stage boundary;
HOLD files stop until the owner decides. The live deployment is untouched.

## Launch preconditions

1. PRs #1802 and #1804 reviewed by a non-author and merged: both are now merged, #1802 as `a982f8f53` and #1804 as
   `a7c6210a8`. The pin is main at `a7c6210a8`, or at the later merge of the small #1804 follow-up (a union's cap check
   relies on its per-source records) if that lands first. Extensions are built by the production interpreter; the
   `simple_rl` diff since G1c's pin is banked as `G1P/prelaunch/diffstat_simple_rl_67626f7c5_a7c6210a8.txt`.
2. G1c's verdict read (p256 and p64, G1c Amendment 3) and the trigger above fires.
3. G1c's retarget sealed (`G1C/run/rt_G1c`); the launcher stamped at the pin; the CPU dry chain
   (`G1P/smoke/dry_chain_g1p.sh`: a complete tiny generation from the SL base through sealing and the bake, packed, on
   real shards of both pools, on a few hundred real rows per pool at a small `DRY_BATCH`; a CPU trainer of this net has a
   ≈ 2.6 GB floor before its first update and Aurora costs ≈ 11 s per update on the CPU) re-run at the pin. The full-size
   memory check is the launcher's own first train stage, `smoke_G1p`: 3 updates on the GPU with the exact train flags,
   which loads the whole packed window (the floor check precedes it). It runs `G1P/smoke/train_smoke_g1p.py`, the shared
   smoke script with `mirror_rule=settings.mirror_rule` added (the same one-line fix as G1c's Amendment 1: at this pin
   `ScheduledSampler` requires it).
   **Measured so far (12-05, before the pin; at `5014194a2`, the #1804 head merged over main with #1802).**
   `G1P/smoke/dry5.out` [`c005a86d`] records a dry run that sealed end to end:
   - mini sources;
   - G1c-pilot retarget;
   - union;
   - `g1p_check.py union`, ok: `G1P/smoke/dry5/check_union.json` [`b2145ded`];
   - plan;
   - CPU smoke through `train_smoke_g1p.py`, 3 updates on the packed window: `G1P/smoke/dry5/smoke_mem.json` [`38c80124`];
   - packed train, 28 updates;
   - plan check;
   - `g1p_check.py train`, ok, including `window_packed` true and the union record carried into the arm's manifest:
     `G1P/smoke/dry5/check_train.json` [`7f33a14c`];
   - fits, bounds, bake and verify, ok: `G1P/smoke/dry5/G1p_dry_baked.pt.verify.json` [`1657f506`].

   The run used 960 real rows: 320 from each of the two pilot shards and 320 from G1's shard 00125. It ran at batch 32,
   peak RSS 4.2 GB, 19 min wall. It is re-run at the pin as `G1P/smoke/dry6`.
4. G1c's sealed pool and retarget realise `eval_max_batch_realised` 4096 = `leaf_rows_required` 4096, as G1's retarget
   and the G1c pilot do (read from their manifests' `stats`). The union keeps the smallest realised cap and the largest
   leaf request (#1804), so a G1c pool at a lower realised cap would make the trainer refuse the union as capped.
5. This record reviewed by a non-author.
