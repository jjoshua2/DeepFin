# RL: why does fast-volume G1's gain over the SL base vanish at 256 sims? Root probe on fixed positions (EXPLORATORY diagnostic, registered 2026-12-05, not run) + the banked CPU re-analysis (read 2026-12-05)

**EXPLORATORY mechanism diagnostic. Not a strength claim. It changes no training data and trains nothing.** This
record does two things:

1. It banks a CPU re-analysis that already exists (written by another model's research process on 2026-12-05, read
   and checked here against the bank's json files).
2. It registers, **before it runs**, a short GPU probe with pre-committed readings that rank the candidate causes.

Bank: `~/chess-artifacts/operations/research-depth-gap-20261205/` (`DG/` below; prefix row added to the
[evidence log](2026-11-21-rl-loop-evidence-log.md)). This adds no repo code.

**Review state.** A non-author reviewed the probe script `DG/root_probe.py` [`0079ea3b`] on 2026-12-05, before the
run. **Verdict: GO.** The script is unchanged since the review (same stamp). The review verified:
- **Search settings.** The configuration equals the banked matches' realised settings: top-k 16, `c_scale` 0.1,
  `c_visit` 50, `any_twofold`, cold tree, noise off, the same Syzygy construction, CUDA graphs on.
- **Hybrid evaluator.** It replaces the WDL output on every forward, at the root and at the leaves.
- **Roots** are replayed with their full move history.
- **`in_tree_twofold`** exists at the pin and reaches the tree (the rule reads back as 1 on CPU). The behavioural
  take-effect check is the run's own (correction (d)).
- **Readout guards.** The readout refuses an incomplete or duplicated bank. A synthetic bank with known effects is
  recovered with the right signs, and a swapped-contrast mutant is caught.
- **Checkpoints.** The sha256 of the three nets match the arena provenance: SL base `a39f900c…`, G1 baked `f14039d1…`
  (both in `D2/run/readout.json` [`c3111919`]), raw G1 model `1139fc1d…` (`FV/run/fits_G1/recal_final.json`
  [`3c97807a`]).
- **Bake.** It changes only the value head's last layer, so raw vs baked G1 is a clean bake-only contrast.
- **Memory.** Expected GPU memory is 4–8 GB; it could reach about 10 GB in the worst case.

**Limits of the review.** It did not verify what the audit set's leak mask is measured against.

The review also found readout defects. Their corrections are registered below, before the run, in "Estimator
corrections registered before the run".

## Question and why now

On the same 1,000 openings (EVAL rows 0–999, both seats, both colours, pin `6591d9780`):

| Read | G1_baked − SL base, Elo [95 %] | Source |
|---|---|---|
| 64 sims, two replicates pooled (8,000 games) | +18.11 [+12.01, +24.21] | `DL/run/readout.json` [`3a221181`] |
| 256 sims (4,000 games) | +1.48 [−5.63, +8.58] | `D2/run/readout.json` [`c3111919`] |
| Paired drop 64 − 256 (1,000 opening units; registered) | **+16.63 [+7.38, +25.62]** | `DL/run/readout.json` [`3a221181`] |

Since 2026-12-05 the owner's rule is that a generation counts as better only when it is outside error bars at **both**
64 and 256 sims. G1 passes at 64 and is unresolved at 256. So the cause of the depth gap decides what the next recipe
change should be: a sharper prior that deep search overrides, a value head that adds little at depth, the bake's
interaction with search, or the repetition rule. This probe ranks those causes on fixed positions. It does not measure
playing strength (repo rule 6).

## CPU re-analysis already banked (read 2026-12-05)

**Exploratory.** The splits were not pre-registered and the intervals are unadjusted, as the report itself states.
"Measured" means read from a bank file; "inference" is the report's interpretation, kept separate. Unless a row says
otherwise, the 95 % intervals are a joint bootstrap over the 1,000 opening units.

Report: `DG/REPORT.md` [`4547cc75`]. Scripts: `DG/game_analysis.py` [`53f634c7`], `DG/position_analysis.py`
[`9624c479`]. Per-game join: `DG/game_rows.jsonl` [`d93dc87d`]. Seal check of all 60 arena PGN/JSONL files:
`DG/arena_seal_check.txt` [`30eb093f`]. Input checksums: `DG/source_sha256.txt` [`4e29f697`]. Its 46 file lines
re-verify against the banks on 12-05. Its last line is a stray hash of stdin (`-`) and reads FAILED; it names no file.

| # | Measured fact | Value [95 %] | Bank file |
|---|---|---|---|
| 1 | Draw rate, 64 sims pooled → 256 sims | 42.91 % (3,433 / 8,000) → 54.28 % (2,171 / 4,000) | `DL/run/readout.json` [`3a221181`] |
| 2 | Part of the gap priced by the draw-rate rise alone (64-sim decisive win share held fixed) | 3.60 [2.29, 5.04] Elo; remainder 13.03 [4.40, 21.45] | `DG/game_analysis_extended.json` [`0803c378`] |
| 3 | Score per game by end reason: Syzygy-adjudicated games | 0.02113 [0.01150, 0.03063] of the 0.02394 [0.01056, 0.03700] per-game gap; derived: ≈ 88 % of it, ≈ 14.7 Elo | same |
| 3b | same: checkmates | 0.00281 [−0.00694, +0.01219] | same |
| 4 | Gap with G1 as Black / as White | 29.18 [15.55, 42.21] / 4.08 [−9.56, 17.72] Elo; Black − White 25.10 [5.12, 44.82] | same |
| 4b | Black-G1 Syzygy-adjudicated W/D/L, 64 (4,000 games) → 256 (2,000 games) | 583 / 1,201 / 515 → 185 / 764 / 316 | same |
| 4c | White's pooled score across both nets, 64 → 256 | 55.98 % → 57.79 % (derived from the colour W/D/L counts) | same |
| 5 | Score per game from games of 61–100 played plies | 0.01169 [0.00206, 0.02106] (about half the gap) | same |
| 6 | Share of near-saturated values \|W−L\| ≥ 0.99999 on stock hold-out rows (pool_G3, 2,545 rows, 1,350 games), G1 raw → G1 baked | 0.28 % → 4.20 %; baked − raw +3.93 [3.21, 4.67] pp; SL base 0 rows | `DG/bake_shape.json` [`5d878c3c`] |
| 6b | Mean \|Q\| on the same rows: G1 baked / SL | 0.360 / 0.417. Bake T = 0.5914, b = +0.5100 (fit to the SL base's WDL) | same; `FV/run/fits_G1/recal_final.json` [`3c97807a`] |
| 7 | Policy KL(target ‖ raw policy), SL / G1, ΔKL = G1 − SL, 2,433 leak-free positions in 190 games: 64-sim noisy target | 0.3189 / 0.2787, ΔKL −0.0402 [−0.0487, −0.0324] | `~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/out/reading5.json` [`3afecf0e`] |
| 7b | same: 256-sim noisy target | 0.4962 / 0.4560, ΔKL −0.0403 [−0.0523, −0.0297] | same |
| 7c | same: 800-sim noise-free target | 0.8022 / 0.7783, ΔKL −0.0239 [−0.0351, −0.0128] | same |
| 7d | Depth interaction ΔKL(256 noisy) − ΔKL(mean of two 64 noisy seeds), paired | +0.0011 [−0.0072, +0.0084] | `DG/position_analysis.json` [`9d635ddb`] |
| 7e | Depth interaction ΔKL(800) − ΔKL(64): with noise (vs the 64 seed mean) / without | +0.0176 [0.0091, 0.0259] / +0.0161 [0.0067, 0.0255] | same |
| 7f | Rows where the 256 target's top move beats the 64 target's by ≥ 25 cp: G1 − SL log-odds shift toward the deep move | −0.028 [−0.124, +0.072] | same |
| 8 | Joint power (normal approximation, opening-cluster covariance) | SE 3.62 Elo at 256, 4.68 for the contrast (two-sided p ≈ 0.00038 for zero drop); "+8 at 256" p ≈ 0.072, likelihood ratio 0.20 of the maximum; "+8 at both depths" Wald p ≈ 0.0008; power to resolve +8 at 256 with 4,000 games ≈ 0.60; 80 % / 90 % power needs 6,444 / 8,624 games (design estimates) | `DG/game_analysis_extended.json` [`0803c378`] |

**Reading of row 7 (measured, then inference).** G1 is closer than the SL base to every search target by about the
same amount at 64 and 256 sims (7d is null). **The "shallow imitation" hypothesis — G1 learned 64-sim targets and fails
to learn what 256 sims sees — is contradicted in that form** on this panel. The 800-sim interaction (7e) is positive:
there is room to learn deeper corrections. *Inference (report):* the aggregate 64-versus-256 KL comparison gives little
support to shallow imitation as the cause of the match gap.

**Reading of rows 2–5 (inference, the report's).** The extra draws at 256 explain only 3.6 Elo of the gap. Most of the
score is booked in Syzygy-adjudicated games and in games where G1 is Black. That locates where the score lands, not
the ply at which the advantage changed: the game logs carry no evaluation trace (0 PGN eval comments). White's score
rose across both nets, so the opening advantage can contribute to the colour split.

**Two interval sets for the same quantity.** `DG/position_analysis.json` re-bootstraps the KL rows 7–7c. Its points
match `reading5.json`, but its intervals differ in the fourth decimal (64 noisy: [−0.0489, −0.0323]). The table cites
the banked `reading5.json` intervals, which are what the report quotes. `DG/game_analysis_extended.json` likewise
re-bootstraps the registered reads (64 pooled [12.07, 24.10], drop [7.34, 25.71]); the registered intervals above are
the ones of record.

**Unverified (not cited above).** These report numbers were not verified against a bank file:
- the "1.11M nominal leaf-forward equivalents" (derived inside the script);
- the "≈ 16 %" extra simulation cost of 256-sim relabels;
- the 7.2 GPU-hour cost of an 8,625-game 256-sim read;
- the older 80/16 deep-fast recipe's "−3.34 [−7.68, +1.00] Elo at 64 vs kC". The report cites it to
  the deep-fast bank's `stage2/arenas/D_vs_kC/pool.json` with sha256 prefix fb869143. That file's sha256 prefix is
  7dba9c00 today, and it does not contain −3.34.

The report rounds the power design games to 6,450 / 8,625; the json says 6,444 / 8,624.

## Hypotheses, as the report ranks them

1. **H4 — the shallow edge is concentrated in favourable conversions. *Supported for outcomes*; the phase that
   creates it is untested.** Syzygy and Black-G1 splits (rows 3–5). An earlier difference that changes which
   six-piece position each side reaches fits; a collapse confined to very long endings is unlikely.
2. **H7 — fast outcome targets carry too little new value information for deeper search. *Supported for label shift
   and weak measured transfer*; causation untested.** G1 raw predicts 0.419 draws on stock rows against 0.499
   realised (−0.080 [−0.102, −0.058]). G1 − L3 refit value NLL is +0.0064 [+0.0009, +0.0121] on stock rows and
   −0.0076 [−0.0138, −0.0020] on fast rows (`~/chess-artifacts/operations/rl-fast-volume-g1-mechanism-20261203/out/draw_rates.json`
   [`10704b20`], `.../reading4.json` [`bd27a911`]). G1 and L3 also differ in training dose.
3. **H1 — a sharper prior helps at 64 and the SL base catches up at 256. *Untested as a cause*.** G1's stock-hold-out
   policy entropy is 0.156 nats lower than SL's (`.../reading4.json` [`bd27a911`]).
4. **H2 — the bake interacts with deep search. *Untested and plausible*.** The three-logit bake changes P(W) − P(L)
   nonlinearly (row 6), which can change ranks under the search's min-max-normalised Q. The 1-ply value regret of
   baked minus raw G1 is +0.03 [−0.49, +0.56] cp (`DG/position_analysis.json` [`9d635ddb`]). Older raw nets lost
   22.56 [19.52, 25.59] Elo to their baked twins at 64 (`~/chess-artifacts/operations/rl-bake-play/run/verdict_step1.json`
   [`060996f0`]).
5. **H3 — repetition costs G1 more at depth. *Game-end explanation contradicted*; search-rule interaction untested.**
   The claimable counterfactual leaves the drop at +17.33 [+8.43, +26.32] (`DC/out/summary.json` [`a18f7038`]).
   Realised twofold conversions at 256: 7.29 vs 7.18 per 1,000 moves, G1 vs SL
   (`~/chess-artifacts/operations/rl-repetition-at-256-20261204/mechanism/twofold_entries.json` [`f4b4fa7a`]).
6. **H6 — G1 learns 8-sim policy targets and fails to learn deeper moves. *Contradicted in that form*.** Its stored
   policy rows come from 64-sim plies; rows 7–7f.
7. **H5 — the whole drop is sampling error. *Contradicted*; a residual +8 at 256 is still compatible** (row 8).

## The two registered probes

Both probes use the pinned C search and arena evaluator at pin `6591d9780` (extension sha256 `812f36f1…`, checked by
the command block), T = 0.1, no Gumbel noise, cold trees, the training search shape, the production Syzygy pair and the
ladder's genuine-threefold game end. Nets are the SL base, G1_baked, and (audit panel only) G1 raw, the same files
the ladder played. **Fixed by stamp:** the script `DG/root_probe.py` [`0079ea3b`] and both position panels,
`DG/audit_roots.jsonl` [`1ffa71ac`] and `DG/repetition_roots.jsonl` [`1f36764b`] (prepare logs
`DG/audit_roots_prepare.log` [`9ac61687`]: 384 roots, 155 clusters; `DG/repetition_roots_prepare.log`
[`ea2a5953`]: 144 roots, 144 clusters). The CPU panel replay and synthetic sign controls passed
(`DG/root_probe_check.log` [`5522ee1d`]); GPU execution had not been tried when this record was written.

### Probe 1 — policy/value swap, bake and root scale on the same roots

- **Panel.** 384 leak-free deep-SF audit roots in 155 game clusters, 128 per phase (opening / middlegame / endgame),
  each with its game history.
- **Arms**, each at 64 and 256 sims:
  - the four policy × baked-value combinations: SS, GS, SG, GG, where the first letter is the policy net and the
    second the value net (S = SL base, G = G1_baked); the hybrid arms evaluate two nets per leaf;
  - GR = raw (unbaked) G1;
  - a common half-root-scale control for both native nets (`c_scale_root` 0.05): SS_half_root, GG_half_root.
- **Deciding score.** Capped deep-SF regret (cp) of the sequential-halving survivor. A sensitivity uses only the rows
  where every selected move is scored. Intervals are game-clustered. The fill value for an unscored move is corrected
  in correction (b) below.
- **Cost.** Estimate 4–12 GPU-minutes, hard cap 18 minutes (`timeout`).
- **PRE-COMMITTED READINGS.**
  - **Favour H1** if the G1 policy effect at 64 has a positive lower bound **and** its attenuation at 256 is
    **≥ 2 cp with a positive lower bound**, averaging the two fixed-value contrasts.
  - A 256-sim value-effect upper bound **< 2 cp** bounds any benefit from G1's value on this panel.
  - **Favour H2** if raw G1 improves on baked G1 by **≥ 2 cp at 256** and the raw-minus-baked improvement grows by
    **≥ 2 cp from 64 to 256 with a positive lower bound**. The common half-scale interaction is secondary.
  - For H6, a G1 KL improvement **≥ 0.01 nats** greater at 64, with a positive lower bound on the depth interaction,
    would revive the 64-specific explanation under the actual noise-free search shape.
  - Require **at least 90 % selected-move SF coverage per cell** for the regret verdicts.
  - **A wide interval is unresolved.**

### Probe 2 — same-position in-tree repetition test

- **Panel.** 144 actual ladder positions: 96 SF-winning roots that have a pre-root twofold move and 48 pre-repeat or
  control roots.
- **Arms.** Both nets × both budgets (64, 256) × both tree rules (`any_twofold`, `in_tree_twofold`). Game-end,
  Syzygy and root reply-claim settings match the ladder.
- **Cost.** Estimate 2–6 GPU-minutes, hard cap 9 minutes.
- **PRE-COMMITTED READING.**
  - **Favour a depth-specific H3 mechanism** if the rule changes **at least 10 pp more twofold-related survivors for
    G1 relative to SL at 256 than at 64**, with a positive bootstrap lower bound and a drop in pre-root-twofold
    draw visits. Corrections (c) and (d) below set the bootstrap unit (openings) and turn the draw-visit clause into
    a take-effect check only.
  - A change counts when either survivor enters the pre-root twofold, so the rule can reveal a viable repeat or remove
    a false draw. The direction and the search-value change are reported separately.
  - If the rule takes effect and the upper bound is **below 10 pp**, deprioritize H3 on this enriched sample.
  - The counters classify positions where the tree marked a draw. Establishing the sign of the strength effect
    requires the corrected-rule playing read (G1c).

### Command (from the report; scratch path replaced by the bank)

`<pin>` is a detached worktree at `6591d9780`, `<python>` is the repository venv's interpreter, and `DG` is the bank
directory above. Outputs go into the bank, `DG/root_read_01/`, never a scratch directory. The output directory
must not exist yet (`mkdir` fails otherwise).

The script's own metadata line records checkpoint paths, not hashes. So the coordinator also banks the following
beside the output:
- the sha256 of the three checkpoints and of the search extension;
- the pin commit;
- a GPU-memory trace of the run.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GIT_OPTIONAL_LOCKS=0
D=<DG bank directory>
PIN=<pin worktree at 6591d9780>
PY=<python>
P="$D/root_read_01"
export PYTHONPATH="$PIN"
test "$(nice -n 19 taskset -c 20-23 git --no-optional-locks -C "$PIN" rev-parse HEAD)" = 6591d9780d15a7623bb34d638eec989760bf5919
printf '%s  %s\n' 812f36f1067ffab67b6354d9e4e4f14f447cc3dc9c5d2c490b50c37ddd00ca84 \
  "$PIN/chess_anti_engine/mcts/_mcts_tree.cpython-310-x86_64-linux-gnu.so" |
  nice -n 19 taskset -c 20-23 sha256sum -c --quiet
mkdir "$P"
cd "$D"

CUDA_VISIBLE_DEVICES=0 nice -n 19 taskset -c 20-23 timeout --kill-after=10s 18m "$PY" -B -u root_probe.py search \
  --panel audit --positions audit_roots.jsonl --device cuda:0 --batch 32 --out "$P/audit.jsonl" > "$P/audit.log" 2>&1
nice -n 19 taskset -c 20-23 "$PY" -B root_probe.py summarize --panel audit \
  --positions audit_roots.jsonl --bank "$P/audit.jsonl" --out "$P/audit_summary.json"

CUDA_VISIBLE_DEVICES=0 nice -n 19 taskset -c 20-23 timeout --kill-after=10s 9m "$PY" -B -u root_probe.py search \
  --panel repetition --positions repetition_roots.jsonl --device cuda:0 --batch 32 --out "$P/repetition.jsonl" > "$P/repetition.log" 2>&1
nice -n 19 taskset -c 20-23 "$PY" -B root_probe.py summarize --panel repetition \
  --positions repetition_roots.jsonl --bank "$P/repetition.jsonl" --out "$P/repetition_summary.json"
```

Outputs (written by the run; not yet present): `DG/root_read_01/audit.jsonl`, `DG/root_read_01/audit_summary.json`,
`DG/root_read_01/repetition.jsonl`, `DG/root_read_01/repetition_summary.json`. The `.jsonl` banks hold the
lowest-level observations: per-root priors, child visits, child Q, survivor and root Q, and leaf repetition classes.
They are keyed by position id and game cluster (repo rule 4), so a corrected estimator re-reads them, never a rerun.

### Estimator corrections registered before the run (from the script's review)

The `search` step freezes the observations. The readout is corrected on CPU afterwards, in a separate, versioned
script, and the pre-committed thresholds above stay unchanged. Where a correction changes a number, the shipped
`summarize` output is reported beside the corrected one, and **the corrected one decides**.

- **(a) `verdict_eligible` flag.** A regret contrast is read against its rule only if every cell it uses has at least
  90 % selected-move SF coverage. The shipped readout prints contrasts regardless of coverage.
- **(b) Fill value for an unscored selected move.**
  - *Shipped rule.* The readout charges the worst scored move's value. That is not always a lower bound on regret,
    because a label can carry extra moves beyond the multipv top 10.
  - *How often.* 82 audit roots have 11–14 scored moves (`DG/audit_roots.jsonl`: 66 with 11, 11 with 12, 3 with 13,
    2 with 14).
  - *Corrected rule.* The fill is the 10th-best scored value (the multipv floor). Roots with 10 or fewer scored moves
    keep the worst scored value, because there it is the floor.
  - Both versions are reported; the corrected one decides.
- **(c) Bootstrap unit for the repetition panel.** It is resampled by OPENING, the ladder's registered resampling
  unit, not by game. The opening key is `chunk:pair_id`. Here `chunk` is the arena chunk (`c00`–`c04`), and `pair_id`
  is the row index in that chunk's openings file; the A and B halves use the same 200 rows. With that key the 144
  game clusters collapse to 132 opening clusters.
- **(d) The H3 draw-visit clause cannot fail.** Under `in_tree_twofold`, "a drop in pre-root-twofold draw visits"
  always holds: the counter counts tree-solved draws, and the rule removes those by construction. The clause is kept
  only as a take-effect check. The evidence for H3 is the 256-minus-64 interaction in twofold-related survivor
  changes alone, with the ≥ 10 pp threshold unchanged.
- **(e) Secondary reading, no rule.** Expected regret under the arena's actual move choice, a T = 0.1 sample from the
  improved policy. It is computed from the banked improved-policy vector and reported beside the survivor's regret.
- **(f) Stated limit.** Batch composition: 32 roots per call. Every arm sees the same composition, so paired
  contrasts are unaffected.

## What the result will and will not license

- **Will:** rank H1, H2, H3, H6 and H7 on these two panels, at these search settings.
- **Will not:** establish playing strength or a strength difference (repo rule 6). A probe reading never replaces the
  both-depths match bar.
- **Follow-up recipe candidates the report names** (each needs its own registration, matched control and both-depths
  read):
  1. sibling value supervision added to the fast-volume recipe. The natural first arm is the already-registered
     [sibling-ordering term on G1's rows](2026-12-01-rl-sibling-compact-on-g1.md) (registered 12-01, not launched).
     Its registered rule reads only 64 sims, so a 256-sim leg would need an amendment before launch;
  2. deepening a fixed 10 % subset of the retained 64-sim policy labels to 256 sims, keeping game volume (only if
     probe 1 favours H1);
  3. reading G1c ([record](2026-12-04-rl-fast-volume-g1c-corrected-data.md)) at both depths before pooling G1 and
     G1c ([G1p](2026-12-05-rl-fast-volume-g1p-pooled.md)).

## Run window and custody

- **When.** Only in a window when the GPU is otherwise idle: during a CPU-only stage of the running G1c pipeline, or
  after it. **Never concurrently with training, a collect's GPU stage or a match.** Total cap 27 GPU-minutes.
- **Where.** Its own output directory in the bank, `DG/root_read_01/`. The bank's existing files are read-only.
- **Recovery.** Delete nothing. A failed, timed-out or partial run is kept as it is and the probe is re-run into a new
  directory (`root_read_02`, then `_03`). The record names which directory is read.
- **Readout.** The verdict is written here, in the same session as the readout, by the readings above.

## Confounds and limits

- **Batching.** The probe searches at batch 32 so that tree records are returned. The matches used rolling batching.
  All arms see the same batch composition, so paired contrasts are unaffected (correction (f)).
- **Panels.** These are deep-SF audit and ladder positions, not a random sample of game positions. The repetition
  panel is enriched for SF-winning roots with a twofold available.
- **Hybrid arms.** GS and SG intervene on the evaluator (one net's policy with another's value). They are not
  trained nets.
- **Opening coverage.** The ladder's opening slice (EVAL rows 0–999) has no 1.e4 or 1.Nf3 lines (d4 519, c4 348,
  others 133). The repetition panel inherits that.
- **Provenance.** The report's author process ended before it confirmed its final text. Every number cited above was
  checked here against a bank file (list of exceptions under "Unverified"). The report's in-text links point at a
  scratch copy of the bank; the bank directory named here is the custody copy.
- **Exploratory.** All of section 2 is post-hoc. The probe's thresholds are fixed here before any GPU result exists.
