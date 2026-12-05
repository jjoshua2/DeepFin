# 2026-12-05: RL — pooled fast-volume generation (G1p): one net from the SL base on G1's pool + G1c's pool, each row once (registered, not launched)

Bank: `~/chess-artifacts/operations/rl-fv-g1p-20261205/` (`G1P/` below). Read only: fast-volume G1's bank
`~/chess-artifacts/operations/rl-fast-volume/` (`FV/`) and G1c's bank `~/chess-artifacts/operations/rl-fv-g1c-20261204/`
(`G1C/`, sealed). Nothing here touches the live training deployment or its yaml. **G2 stays held** pending the owner's
A/B/C decision (PR #1723, untouched). Bank prefixes (`G1P/`, `G1C/`, `FV/`) are in the evidence log's prefix table;
citations are checked with `scripts/verify_evidence_stamps.py --prefix-source docs/experiments/2026-11-21-rl-loop-evidence-log.md`.

**Amendment 1 (2026-12-05), below:** the recalibration disposition, registered before any G1p fit exists. **Independent
review (2026-12-05), below:** 19 findings on the bank; the bank was re-stamped; this text describes the re-stamped bank.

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
  run; here they are not mirrored when they carry castling rights. The train check (`g1p_check.py train`) requires
  the realised rule, a castling-rights row count > 0 over the presented rows, and castling-rights rows presented from
  EACH source: counted with the repo's own reader (`castling_rights_rows`, on the planes the shard's declared input
  encoding names) over the presented rows of each source's first shard that has presented rows, a per-source lower
  bound that must be > 0 and must not exceed the trainer's own total.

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

G1p ≈ 4.8M train + 0.25M held-out rows: packed ≈ 4.8M × 6.8 KB + 0.25M × 28 KB ≈ 39.6 GB ≈ 36.95 GiB for the loaded
window and hold-out (unpacked it would be ≈ 140 GB; the host has 98 GiB).

**G1P's RAM floor before smoke and train: 72 GiB available. This is a derivation, not a measurement.** The first
registration set 56 GiB from the loaded window alone. The independent review (below, finding 3) pointed out that the
trainer's first held-out evaluation (`learn.heldout_metrics` at the pin) runs on all ≈ 0.25M held-out rows at once, and
in G1 every held-out row is a policy row (125,011 of 125,011 in G1's train metrics). It then holds five float64
matrices of 250k × 1858 (log-probabilities, probabilities, target, masked log-probabilities and the cross-entropy
product: 5 × 3.46 = 17.30 GiB), the float32 logits and their policy-row copy (2 × 1.73 GiB) and two masks (2 × 0.43
GiB): ≈ 21.6 GiB on top of the 36.95 GiB. With ≈ 4 GiB of process the estimated peak is ≈ 62.6 GiB; the floor adds ≈ 9
GiB for load temporaries and the allocator. The 3-update smoke loads the window but does NOT run that evaluation, and
the CPU rehearsals ran 960 rows, so nothing has measured this peak. (G1's own floor of 86 GiB covered an unpacked
window measured at 27.5 KB/row, ≈ 64 GiB; the template's 86 GiB stays in the sealed G1c bank, unchanged.)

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
OTHER is the remaining parent. BEST is decided ONCE: `best_parent.py best` writes `G1P/run/reads/best.json` (the rule
applied, the sum, the per-leg numbers, and the sha256 of the readout and of both nets) before the first arena, by
exclusive create. A relaunch never re-decides: it reads the file and refuses (exit 84) if the readout or either net no
longer has the recorded sha256. A readout without `E.p256` / `E.p64`, or with a non-finite or inconsistent `elo` /
`elo_ci95`, is refused (no default). `G1C/readout_g1c.py` prints a p256-only verdict line; the rule above reads only
the per-leg numbers.

**A stated deviation from rule 1.** The repo's experiment rule 1 asks for ONE deciding yardstick. This record
registers TWO co-primary matches instead. It is the coordinator's registration, made on the owner's statement of
2026-12-05 quoted above (the owner is informed and may overrule); the deviation is deliberate, and both matches, their
sizes and the conjunction rule are fixed before G1p exists.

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
~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt --openings-sums G1C/SHA256SUMS --out
G1P/run/reads/readout.json` — G1c's `readout_g1c.py` with
the legs renamed and the co-primary rule below: the same estimator imports, pinned `contrast_v.py` sha256
`2be3fee98c14…` and `contrast_v2.py` sha256 `ab514cae5450…` (`contrast_v.py` in
`~/chess-artifacts/operations/rl-value-followup/`, `contrast_v2.py` in its `common23/` directory),
the same per-opening seat-balanced excess, normal 95 % interval and refusals. It prints one line per leg (games, Elo,
95 % interval; `l256` / `l64` with their position against +15), one line per sim count with G1p vs BEST, vs OTHER and
vs the SL base side by side, and writes `verdict_word` (WORSE / BETTER / PARTIAL / EQUIVALENT / NOT RESOLVED / HOLD /
INCOMPLETE) as a field of its own beside the sentence. The readout and `best_parent.py` are tested on synthetic
inputs (`G1P/tests/test_readout_g1p.py`; mutants in `G1P/tests/mutants_g1p.out`).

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
vs OTHER at 256 (5 chunks, 4,000 games), played last and the first leg the 20 GPU-h cap drops.
- **The cap, exactly as the reads launcher applies it.**
  - *Projection, after `q256` chunk 0 (exit 75, the whole run halts for a decision):* `q256` chunk 0's wall × 10 ×
    1.94 must fit the cap. 1.94 is the FOUR legs without `o256` in units of the `q256` leg: (10 + 5 chunks at 256 +
    15 chunks at 64 × 0.29) / 10 = 1.935. A miss means the four registered legs do not fit; nothing is cut silently.
  - *`o256`, one recorded decision:* when the four legs before it are complete, the launcher writes `play` or `drop`
    to its `run/reads/o256_decision` file, once: `play` iff the GPU time so far plus 10 × the mean completed
    256-sim run wall fits the cap. A relaunch reads the file and never re-decides. On `drop` the readout reads four
    legs, says so in its label, and reports `o256` as not read.
  - *Per-seat budget (exit 78):* every seat's timeout is min(5,400 s, the GPU time left − a 30 s kill grace), so no
    seat can pass the cap. A registered leg that cannot start (less than 60 s + the grace left) or that hits its
    budget-bounded timeout stops the run with exit 78.
  - *The optional leg never costs the four registered legs their readout:* if the budget runs out before or inside
    an `o256` seat, the launcher records `run/reads/o256_capstop` once and goes on to the readout, which reads the four
    registered legs and says so in its label. `o256_decision` is never rewritten.
  - *The timing ledger:* one line per attempt (label + start epoch). A seat the arena finished and banked whose
    receipt is missing (a kill between the two) is reconciled from its 400 banked games, not replayed; an attempt
    moved aside without a ledger line is charged from its start stamp to its last write; a malformed ledger line, or
    fewer than 30 completed 256-sim runs when `o256` is decided, is a refusal (86), never a zero.
- **What the readout accepts.** A leg is read only at its registered size: its chunk count (10 / 10 / 5 / 5 / 5), 400
  games per seat in the header and the results row, the results row's `openings_sha256` equal to the digest G1c's
  `SHA256SUMS` lists for that chunk, `game_log_agrees` true, and in every game row the colour its half implies and
  the score its result gives. The readout has no size option. It exits 4 on a HOLD verdict (the launcher then writes
  `HOLD_VERDICT` and does not stamp `READS_DONE`) and 5 on INCOMPLETE.
- **The reads stand on the evidence training stood on** (`best_parent.py bind`, refusal 88): the same G1c readout
  bytes the training trigger recorded (`run/trigger.json`); G1c, G1 and the SL base are the nets that readout's
  `net_sha256` names; `G1p_baked.pt` is the net its bake receipt verified (`baked_sha256`) from the sealed trainer
  model (`src_sha256`). `best.json` is published whole (a complete temporary file, then an exclusive link).
- **`l256` / `l64` against the owner's bar:** each point estimate and its 95 % interval is reported against +15, side by
  side with `q256` / `q64`. One look at 4,000 games per count: an interval containing +15 neither meets nor misses the
  bar (the readout: meets iff LB95 > +15, misses iff UB95 < +15), and meeting it ("twice") needs its own registered
  confirmation.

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
- **The launcher enforces this** (`launch_g1p.sh`, a refusal before anything is written): it needs G1c's banked
  readout, classifies G1c − G1 under Amendment 3 itself from the per-leg numbers `E.p256` / `E.p64`
  (`best_parent.py trigger`; never from the sealed readout's printed verdict, which encodes the superseded p256-only
  rule), and refuses when the readout is absent or unusable, when G1c is BETTER at both counts, or WORSE at either.
  It also refuses when G1c's readout carries a max-plies HOLD in its structured `max_plies` records (any run over
  its bound: Amendment 3 keeps that hold), or lacks those records for either co-primary leg; a held G1c readout is
  disposed of by a dated amendment, not by a variable.
  There is no override variable: an owner overrule is a dated amendment and a re-stamped launcher. The classification
  and the readout's sha256 are recorded in the run's `inputs.txt` (compared on every relaunch) and `trigger.json`.
  `inputs.txt` also records, at the first launch: G1c's retarget manifest (`src_a`) and the pool manifest it names
  as its source (`pool_a`; the two must agree), the sha256 of the pin's `configs/pbt2_small.yaml` (`yaml`), one digest
  over the built native extensions in the pin worktree (`ext`) and the RAM floor.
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
   rows, including G1's own repeats); projected at G1c's 317,000 games ≈ 119 games (3 × 317,000 / 7,983): ≈ 119
   G1c-side rows, ≈ 0.005 % of G1c's ≈ 2.5M rows; counting G1's copies as well (10 rows for the 3 ids measured,
   ≈ 400 projected) it is ≈ 0.01 % of the union's ≈ 5.0M rows. The union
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
| further legs: l256 + l64 + o256 | GPU | ≈ 3.4 h + ≈ 1.0 h + ≈ 3.4 h; all five legs ≈ 16.4 GPU-h, the four without o256 ≈ 13.0; cap 20 GPU-h total (o256 dropped first, by one recorded decision) |
| mechanism readings | CPU | ≈ 4 h, after the two co-primary legs |

## Recovery

Every step resumable (exit 0 skipped); nothing writes into `FV/` or `G1C/`; HOLD files stop until the owner decides.
The live deployment is untouched.

Step order, with a stop gate at every "|" (`touch G1P/run/STAGE_STOP`, or the trainer's pause marker `STOP`; exit 80):
`| ckcap, union_1, ckunion, plan_1 | smoke_G1p, train_G1p | lrchk_1, same_1, trchk_1 | panel_1 | fits_1, bounds_1 |
bake_G1p`. A stop requested during training therefore stops before the panel and the fits.

What a relaunch does with the leftovers of a kill (never by replaying finished work, never by deleting):
- a sealed union without its step receipt is ADOPTED if it verifies (`g1p_check.py adopt`: the union checks again,
  and every sealed output re-hashed); otherwise `HOLD_UNION`, exit 85, the directory preserved;
- smoke outputs of an unfinished smoke, a fit json that does not parse or is not a fit of that net against the SL
  base, and a baked net that does not match its receipt are moved into `run/aborted_<ts>_<step>/`, and only that
  piece is redone; a baked net with a matching receipt and no verification is verified, not baked again.

**The packed window is a launch rule, not only a flag.** `--pack-window-rows` is in neither the run config nor the
snapshot resume key (Confound 4), so a smoke, train or resume invocation without it would be accepted and would load
the window unpacked (≈ 140 GB against a 98 GiB host). Rule: every smoke, train and resume invocation carries the flag
(the launcher's one flag string, `G1P_TRAIN`), and each phase HOLDS unless it reports `window_packed` true, read off
the loaded arrays: the smoke (`train_smoke_g1p.py` records it; `HOLD_LR` otherwise), the train step's own check and
`g1p_check.py train` (`HOLD_TRAIN_CHECK`). A resume by hand outside the launcher is not allowed.

**Custody.** Both G1p launchers take ONE bank lock (`flock` on the bank's `.custody.lock`) before reading or writing
any state; their children inherit it. Then `launch_g1p.sh` refuses (83) while a G1c collect / train launcher
(`launch_g1c.sh`, `launch_g1c_a1.sh`), G1c's reads launcher, a G1p reads launcher or the fast-volume launcher is alive
(pid files, including the fast-volume bank's, and argv); the G1p reads launcher refuses the same set plus
`launch_g1p.sh`.

**Operator notes.**
- The pin's own gate (`utils/gpu_gate.py`, no `GPU_IDLE_BASELINE` file today) is ≤ 3,894 MiB used and < 10 % busy;
  the train step and every arena call it when they start, whatever baseline was released to the bank's guard. The
  panel and fit steps do not call it: they start under the bank's guard only. The reads launcher additionally
  requires ≤ 5 % busy before each seat. The operator's rule is the stricter one throughout: start any GPU step only
  with the card below 3,894 MiB and idle. A refusal there loses nothing; relaunch when the card reads below both.
- GO files are compared byte for byte (the text, at most one final newline). Before writing one, run
  `sha256sum -c SHA256SUMS.launchers` in the bank; each launcher also refuses unless its own sha256 is listed there.
- `CHESS_ANTI_ENGINE_LIVE_CONFIG` set in the environment is refused (it would replace the pin's in-tree config).

## Launch preconditions

1. PRs #1802 and #1804 reviewed by a non-author and merged: both are now merged, #1802 as `a982f8f53` and #1804 as
   `a7c6210a8`. The pin is set: main at `a7c6210a8`. The small #1804 follow-up (a union's cap check judges each source on
   its own recorded cap and request; PR #1814, open when this text was written) is not a reason to move it: it only
   changes the answer for sources whose game counts differ enough to change the leaf request. G1's retarget manifest
   records 317,000 games at concurrency 128 and topk 16, with `leaf_rows_required` 4096 = `eval_max_batch_realised`
   4096 (the request equals the realised cap, as precondition 4 states); G1c's collect runs with the same three
   values (its manifest is not sealed yet), and `ckcap` requires 4096 = 4096 on each source before anything is
   pooled. Moving the pin would need the bank re-stamped and the dry chain re-run,
   and is the coordinator's decision. Extensions are built by the production interpreter; the
   `simple_rl` diff since G1c's pin is banked as `G1P/prelaunch/diffstat_simple_rl_67626f7c5_a7c6210a8.txt`.
2. G1c's verdict read (p256 and p64, G1c Amendment 3) and the trigger above fires: checked by the launcher itself
   (Trigger and branches), as well as attested by the operator's GO file.
3. G1c's retarget sealed (`G1C/run/rt_G1c`); the bank stamped at the pin; the CPU dry chain
   (`G1P/smoke/dry_chain_g1p.sh`: a complete tiny generation from the SL base through sealing and the bake, packed, on
   real shards of both pools, on a few hundred real rows per pool at a small `DRY_BATCH`; a CPU trainer of this net has a
   ≈ 2.6 GB floor before its first update and Aurora costs ≈ 11 s per update on the CPU) re-run at the pin. The full-size
   memory check is the launcher's own first train stage, `smoke_G1p`: 3 updates on the GPU with the exact train flags,
   which loads the whole packed window (the floor check precedes it). It runs `G1P/smoke/train_smoke_g1p.py`, the shared
   smoke script with `mirror_rule=settings.mirror_rule` added (the same one-line fix as G1c's Amendment 1: at this pin
   `ScheduledSampler` requires it) and with `window_packed` recorded.
   **State of the bank (12-05, as this text is written, after the re-stamp).** The pin is set (`a7c6210a8`, in
   `g1p_flags.sh`). The bank was stamped, read by an independent reviewer (below), changed, and stamped again:
   `G1P/SHA256SUMS` [`4db1a08b`] lists every bank file but the two launchers, the bulky run outputs and
   the post-stamp checks; each launcher pins that file's sha256; the launchers' own sha256s
   (`G1P/launch_g1p.sh` [`50ad52d3`], `G1P/launch_g1p_reads.sh` [`2e78b3c5`]) are in
   `G1P/SHA256SUMS.launchers` [`df2d3c64`] and in each run's `inputs.txt`. The files as first
   stamped are kept in the bank's `reviews/prefix_20261205/`. G1c's retarget manifest does not exist yet, so its
   sha256 is not a stamped pin: `launch_g1p.sh` takes it at the first launch, records it in `inputs.txt` and
   compares it on every relaunch. **Neither launcher has been executed**, not even a refusal path (the host is
   running G1c); what has run is:
   - dry6, the dry chain at the pin, sealed end to end (before the review; the dry chain script did not change):
     `G1P/smoke/dry6.out` [`4c753c00`],
     `G1P/smoke/dry6/check_union.json` [`b2145ded`],
     `G1P/smoke/dry6/smoke_mem.json` [`291ba22f`],
     `G1P/smoke/dry6/check_train.json` [`7f33a14c`],
     `G1P/smoke/dry6/G1p_dry_baked.pt.verify.json` [`0ab7a65b`];
   - the first rehearsal
     `G1P/rehearsal/rehearse_g1p.sh` [`75a7c97a`],
     `G1P/rehearsal/stages.tsv` [`43ef0515`]:
     every stage of `launch_g1p.sh` as it then was, each as the launcher's own function text cut out of it and run
     on the CPU at the pin on dry6's mini sources, through the shared step machinery (skip of an exit-0 step, rerun
     of a failed step, `STAGE_STOP`); its substitutions (CPU, batch 32, mini sources and panel, injected smoke
     verdict, RAM floor) are listed in the script, and the stages that fail on mini data fail only in the checks
     those substitutions touch;
   - the delta rehearsal after the review
     `G1P/rehearsal/rehearse_delta.sh` [`b772d800`],
     `G1P/rehearsal/delta.tsv` [`d1f68f16`],
     `G1P/rehearsal/delta_union.tsv` [`cc960e3d`],
     `G1P/rehearsal/REHEARSAL.md` [`833d4422`]:
     the 16 stage functions the review did not change are byte-identical to the ones first run; the changed and
     added ones ran the same way on a copy of the first run (a sealed union adopted, a tampered one held, a torn
     smoke output / fit / baked net set aside and redone, a baked net with its receipt verified and not baked
     again, the stop gates);
   - the reads launcher's arena command, cut out of it and bound for every leg and both seats against the pin's
     `scripts/arena_standard.py` parser and search-side resolver, and compared flag for flag with the commands above
     (unchanged by the review: the cut is byte-identical):
     `G1P/rehearsal/bind_argv.jsonl` [`f4c7bb2b`],
     `G1P/rehearsal/bind_reads.json` [`96759702`];
   - `readout_g1p.py` and `best_parent.py` on synthetic readouts and arena logs (55 tests on both interpreters; 52
     mutants, all killed):
     `G1P/tests/test_readout_g1p.py` [`9f06af36`],
     `G1P/tests/pytest_g1p.out` [`7d58ed0e`],
     `G1P/tests/mutants_g1p.out` [`dd2be52e`];
   - the launchers' shell glue around `best_parent.py` (the trigger refusal including a held G1c readout, BEST
     decided once, the evidence binding), the reads launcher's run-section blocks (the ledger, one receipt per
     attempt, reconcile, the budget-bounded timeout and the cap stop, the per-seat peak, the `o256` decision, the
     projection, the finalization on each readout exit code, the exact GO bytes), each cut out and evaluated on
     synthetic files, and negative controls for the checks added (`cap`, per-source castling rows, `window_packed`):
     `G1P/rehearsal/glue.tsv` [`9cae7bde`],
     `G1P/rehearsal/glue_reads_run.tsv` [`cd97806b`],
     `G1P/rehearsal/check_negatives.tsv` [`9e9f1492`].
   - **Where `window_packed` was observed.** dry6's `smoke_mem.json` has NO `window_packed` field: the smoke script
     gained the field after dry6's smoke ran. The smoke's `window_packed` true was observed in the stage rehearsals
     (their smoke stage, run with the stamped smoke script), and the launcher's smoke check passing on that record
     and failing on `window_packed` false or absent is in `check_negatives.tsv` (cited above).

   **Never run in place** (only as text cut out, or not at all): both launchers' preambles as a whole (the GO, sums
   and pin refusals, the bank lock, the custody loops, the pool → retarget link, the config and extension digests,
   the inputs compare), the GPU guard, the pid / trap handling, `run_all_g1p`'s loop with its stop gates, the reads
   launcher's run loop as a whole (the arena launch in its own process group was exercised with `sleep` in the
   arena's place, not as the cut line; its sampler and its real readout call never ran) and its CPU smoke mode.
   Nothing has run on the GPU: the cuda / AMP / batch-512 forms of smoke, train, panel and fits, and the full packed
   window, are first exercised by the launch itself. The 72 GiB floor is a host condition and a derivation.
   **Measured before the pin (12-05; at `5014194a2`, the #1804 head merged over main with #1802).**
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
   peak RSS 4.2 GB, 19 min wall. It was re-run at the pin as dry6 (above): same rows, exit 0, peak RSS 4.1 GB,
   11 min wall.
4. G1c's sealed pool and retarget realise `eval_max_batch_realised` 4096 = `leaf_rows_required` 4096, as G1's retarget
   and the G1c pilot do (read from their manifests' `stats`). The union keeps the smallest realised cap and the largest
   leaf request (#1804), so a G1c pool at a lower realised cap would make the trainer refuse the union as capped.
   Checked by the launcher's first step, `ckcap` (`g1p_check.py cap` on G1c's pool, G1c's retarget and G1's retarget;
   `HOLD_UNION` before anything is copied), and again on the union's own record by `g1p_check.py union`.
5. This record reviewed by a non-author.

## Amendment 1 (2026-12-05) — recalibration disposition, registered before any fit

Decided on 2026-12-05 by the coordinator as the owner's delegate, before `fits_1` exists (no G1p fit, bound or bake
has been made; G1p has not launched). The owner is informed and may overrule at any time before the bake.

G1p's `bounds_1` uses G1's anchor, the L3 fit `rl-lr-reraise/run/fits_L3/recal_final.json`, whose box is T [0.3965,
1.5882], b [−0.8387, +0.4193]. G1 itself missed this box on b only, at all three fits (`recal_2335` b +0.6097,
`recal_4670` = `recal_final` b +0.5100; T inside; R2 passed), and that miss was disposed of by fast-volume Amendment 2
(#1669). G1c's record registers the same disposition for G1c (its Amendment 2, tightened by its Amendment 2a).

**Why G1p is expected to miss the same way: a prediction, not evidence.** The miss is a draw offset: a generation
trained with outcome-only value on these pools fits a larger draw bias against the SL base than the L3 anchor's box
allows. G1 showed it; G1c is expected to (same recipe, same volume); G1p trains the same recipe on the union of the
two pools. No G1p or G1c fit exists when this is written, so this is an expectation about a number not yet seen.

**The qualifying pattern, exactly** (G1's historical miss and nothing wider). It qualifies only if ALL of these
hold in G1p's `run/recal_bounds.json` and `run/fits_G1p/`:
1. The bounds receipt is complete: `run/bounds_1.exit` reads exit 1; `recal_bounds.json` parses, its top-level `ok` is
   false, and its `R1` block has exactly the three planned fits — the halfway snapshot, the end snapshot (the plan's
   two `snapshot_updates`) and `recal_final` — each with finite T and b equal to the `T`, `b` of its
   `fits_G1p/recal_*.json`.
2. All three fail R1, and each fails solely on the upper b bound: T inside `R1_box.T`, and
   0.41933382749557485 < b ≤ 0.7460166667051213. The lower number is the box's actual upper edge `R1_box.b[1]`. The
   cap is G1's halfway b plus the R2 bound G1 was judged with, 0.6096786439418794 + 0.13633802276324186, both read
   from `FV/run/recal_bounds_G1.json` [`a96c33af`].
3. The end-snapshot and final fits have equal parameters (the same T and the same b), as G1's did.
4. R2 `ok` is true and its `against` is the planned halfway fit.
5. The anchor block is `usable` and is G1's: the file `rl-lr-reraise/run/fits_L3/recal_final.json` with sha256
   `9f862be466d2959d76de5208c1305412055a0fbe2fdc53c7ec028d0959941c21` (T 0.629648843822514,
   b −0.41933382749557485).

G1 itself is the pattern (`recal_bounds_G1.json`): `recal_2335` T 0.5765405172414996, b 0.6096786439418794;
`recal_4670` and `recal_final` both T 0.5914348960047238, b 0.5100100994110106; all three R1 `ok` false; R2 against
`recal_2335` ok (|Δ ln T| 0.0255, |Δb| 0.0997, bound 0.1363); `FV/run/bounds_1.exit.r1miss` [`5b9f863b`] reads exit 1.

**Disposition if it qualifies.** The launcher never applies it: `bounds_1` exits 1, writes `HOLD_RECAL`, and the
launcher stops before the bake. The coordinator — not the author of the launcher, not an agent — then, by hand, in
`run/`:
- copies `bounds_1.exit` to `bounds_1.exit.r1miss` and renames `HOLD_RECAL` to `bounds_1.HOLD_RECAL.r1miss` (kept, and
  outside the `HOLD_*` names the launcher refuses on); `recal_bounds.json` stays where it is;
- writes `bounds_1.exit` as the one line `0 <ISO time> coordinator decision: Amendment 1, PR #1817`;
- records T and b of the three fits, read from `fits_G1p/recal_*.json`, in the handoff log and in the verdict record
  (the stamped readout does not emit T or b; that is where they are read);
- relaunches through the same launcher, which bakes G1p with its own final fit (`fits_G1p/recal_final.json["cli"]`).
Every threshold, the anchor and the reads are unchanged.

**Anything outside the pattern is a hold for the owner**, unchanged: a T outside its box, a b below the box or above
the cap, fewer than all three fits missing, end and final fits that differ, an R2 miss, an R2 against another fit, an
unusable or different anchor, an incomplete receipt.

This text replaces the first wording of this amendment (which allowed any subset of R1 entries to miss, a rounded cap
and an anchor named but not bound by digest) before any G1p fit exists. It is the same text as G1c's Amendment 2a.

## Independent review of the bank (2026-12-05) and the re-stamp

A reader from a different model family read both launchers against the pin, read only, after the first stamp. Verdict
FIX, 19 findings: `G1P/reviews/REVIEW_sol_20261205.md` [`0e1fe29b`]. Each was checked against the code before it was acted
on; none was a false positive. The bank was changed and stamped again (stamps under Launch preconditions). The same
table, with more detail, is in the bank's README.

| # | Finding | Disposition |
|---:|---|---|
| 1 | a G1c readout carrying a max-plies HOLD could start G1p | fixed |
| 2 | training and reads could stand on different parent evidence | fixed (evidence binding) |
| 3 | the 56 GiB floor missed the first held-out evaluation | fixed: 72 GiB, derived (RAM section) |
| 4 | a sealed union without its step receipt stranded the launcher | fixed (adopt) |
| 5 | smoke, bake and `best.json` could not recover an interrupted publication | fixed in the bank; the shared scripts are not edited |
| 6 | a torn fit json was treated as a fit | fixed in the bank |
| 7 | no atomic custody claim | fixed (one lock); process start-time validation not done |
| 8 | a finished arena could be replayed and its time charged twice | fixed |
| 9 | a slow optional leg could suppress the four registered results | fixed |
| 10 | the readout could call an undersized or mis-scored match complete | fixed |
| 11 | digests checked after the files were sourced | fixed |
| 12 | runtime and input identity gaps | partly: config and extension digests recorded, pool → retarget link, contrast code imported by path, ambient config refused; the interpreter environment is accepted as unpinned |
| 13 | status checks that pass when a subprocess fails | fixed where the launcher owns the text; the shared step library's own lines are documented |
| 14 | STOP / HOLD coverage differed by stage | fixed |
| 15 | the bank guard and the pin's own GPU gate disagree on idle | accepted, documented (Operator notes); each seat's own peak is now checked |
| 16 | path overrides and GO exactness | fixed (exact bytes, clean absolute bank path); the copied stage functions keep unquoted paths |
| 17 | record and launcher projections differed | no change: this record (since PR #1815) and the launcher both say × 1.94 |
| 18 | G1's recalibration miss pattern would hold G1p | Amendment 1 above |
| 19 | the +15 bar's endpoint | fixed: meets iff LB95 > +15 |

One defect the fixes themselves would have introduced was caught before the re-stamp: the arena records a max-plies
draw with result `*`, which a strict result check would have refused on real logs; the readout accepts `*` only with
termination `max_plies`.
