# RL: why does fast-volume G1's gain over the SL base vanish at 256 sims? Root probe on fixed positions (EXPLORATORY diagnostic, registered 2026-12-05; READ 2026-12-05: no registered hypothesis favoured; two bounded — G1's value at 256 sims < 2 cp, H3 deprioritized) + the banked CPU re-analysis (read 2026-12-05)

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

## VERDICT (read 2026-12-05, same session as the readout)

**Result: no registered hypothesis is favoured; two are bounded.** This is a read result, not "unread". By the
pre-committed readings:
- H1, H2, H3 and H6 are not favoured (or not revived);
- G1's value effect at 256 sims is bounded below 2 cp on this panel;
- H3 is deprioritized on this enriched sample.

The probe is still **EXPLORATORY** and a mechanism diagnostic. It makes no strength claim (repo rule 6).
Everything from "Question and why now" on is the registration and the CPU re-analysis, unchanged, except one dated
addendum at the end of the CPU re-analysis section (12-05, from the shelved follow-up's CPU mining). This section was
written after the readout.

### Run facts

- **When.** 2026-12-05 15:02:10 → 15:06:02 EST. Both searches exited rc 0.
  - Audit search: 2 min 54 s, cap 18 min. Repetition search: 48 s, cap 9 min.
  - Source: `DG/root_read_01/inputs.txt` [`c6469b09`]. Per-arm wall times: `DG/root_read_01/audit.log` [`4e6a2d07`],
    `DG/root_read_01/repetition.log` [`9d115a6b`].
- **GPU.** Idle at start: 3,830 MiB, 1 % utilisation. Peak 7,784 MiB total, including the desktop baseline
  (`DG/root_read_01/gpu_trace.csv` [`ced97074`], 5-second samples). The wrapper started the probe only after G1c's
  collect had finished and the GPU read idle.
- **Inputs.** `DG/root_probe.py` was unmodified [`0079ea3b`]. `inputs.txt` banks hashes that equal the registered
  ones:
  - pin `6591d9780d15a7623bb34d638eec989760bf5919`;
  - extension `812f36f1…`;
  - SL base `a39f900c…`, G1 baked `f14039d1…`, raw G1 `1139fc1d…`;
  - both panels, `1ffa71ac…` and `1f36764b…`.
- **Wrapper.** The coordinator's wrapper `DG/run_root_read.sh` [`54b73d40`] ran the registered command block with
  `D` = the bank. Differences from the registered command block:
  - it runs at `nice -n 10`, not 19;
  - it adds the provenance lines and the GPU trace.
  - Its time limits (refuse after 16:00, skip the repetition panel after 16:25) were moved one hour later at about
    14:20, because G1c's collect ran late (the script's own comment; file mtime 14:18). Nothing else changed.
- **Outputs.**
  - Observation banks: `DG/root_read_01/audit.jsonl` [`a5037eb7`], `DG/root_read_01/repetition.jsonl` [`20a26cd6`].
  - Shipped readouts: `DG/root_read_01/audit_summary.json` [`41f351a9`],
    `DG/root_read_01/repetition_summary.json` [`254314e3`].
  - Corrected readouts: `DG/root_read_01/audit_summary_v2.json` [`9e2792f9`],
    `DG/root_read_01/repetition_summary_v2.json` [`5ee423ff`].
  - Each v2 file embeds the shipped readout verbatim; this was checked by dict equality.

### Corrected readout (registered corrections (a)–(e))

- **Script.** `DG/summarize_v2.py` [`9410b148`], with `DG/summarize_v2_validate.py` [`35886882`] and
  `DG/summarize_v2.README.md` [`8a4008de`]. The script's reviewer wrote them before reading the real output (mtimes
  14:04–14:06, against observation banks written at 15:05).
- **Validation.** Synthetic recovery passed 26/26 checks. Two mutants were caught: the corrected fill falling back to
  the worst value, and the opening key falling back to the game cluster. Under the shipped fill, v2 reproduces the
  shipped contrasts exactly; the script asserts this at run time.
- **Bootstrap.** 6,000 draws, seed 20261205.
- **Non-author check of `summarize_v2.py`: CONFIRMED** (`DG/probe2_shelved/V2_CHECK.md` [`035b2004`]). The file
  does not name its author; the shelved-probe notes attribute the check to an independent model, Sol 6.2. Per the
  file:
  - "The two CPU reruns are byte-identical to the banked v2 summaries."
  - "All 26 checks in the author's synthetic suite passed."
  - The checker "independently rebuilt the repetition interaction from the survivors and reproduced its
    opening-resampled percentiles from integer cluster sums".
  - Judgment calls 1 and 3 are rated "defensible" (3: "for this bank"). Call 2 is rated "Defensible and
    consequential to the estimand".
  - "For all deciding contrasts I found paired rows on the real bank."
  - **Future-bank fixes only.** At `summarize_v2.py:302–310` the two take-effect means are filtered independently.
    The file says to "intersect their finite masks before comparing and report the common support". Here "all four
    comparisons had 96/96 joint rows", so this run is unaffected. A second item asks to validate the exact
    cell-metadata grid and to suppress the T = 0.1 numeric readout when `computable` is false. The file notes
    that "the real bank's full cell grid and configs pass".
- **The three judgment calls v2 makes,** where the registration left room:
  1. "≥ 2 cp" is read on the point estimate. Where the registered text adds "with a positive lower bound", that LB
     must also exceed 0.
  2. H3 is decided on the REP_CHILD class: the 96 roots that have a pre-root twofold move. PRE and CONTROL roots
     contribute 0 by construction. The pooled value over all 144 roots is reported too.
  3. "Takes effect" means the any-twofold mean pre-root-twofold draw visits exceed the in-tree ones in every
     net × depth cell.
- **Fill.** The corrected fill (b) decides. On this run it equals the shipped fill on every contrast.
- **Coverage.** Every reading is `verdict_eligible`. Selected-move SF coverage is ≥ 99.74 % in every cell: 100 %
  except GG and GG_half_root at 64 sims, which reach 99.74 %, i.e. one unscored move in 384.

### Probe 1 — audit panel (384 roots, 155 game clusters), cp of deep-SF regret

Sign convention: a positive policy or value effect means G1's component lowers regret. A positive raw − baked value
means raw G1 has lower regret than baked G1. Attenuation is gain(64) − gain(256).

| Contrast (corrected fill) | Point [95 %] |
|---|---|
| G1 policy effect at 64 | −0.01 [−4.51, +4.31] |
| G1 policy effect at 256 | +1.69 [−2.49, +7.95] |
| Policy attenuation 64 → 256 | −1.71 [−7.12, +2.79] |
| G1 value effect at 64 | −1.52 [−6.44, +3.12] |
| G1 value effect at 256 | +0.02 [−0.98, +1.18] |
| Raw − baked G1 at 64 | +2.19 [−1.68, +8.06] |
| Raw − baked G1 at 256 | −0.53 [−3.07, +1.46] |
| Raw − baked growth 64 → 256 | −2.72 [−8.64, +1.73] |
| Half-root-scale interaction (secondary) | −3.35 [−11.10, +3.01] |
| Native advantage (SS − GG) 64 − 256 (reported, no rule) | −3.24 [−12.27, +3.83] |
| H6: ΔKL(256) − ΔKL(64), noise-free search targets, nats (371 roots, 154 clusters) | +0.0027 [−0.0072, +0.0128] |

- Survivor regret is 16.9–24.2 cp in every arm × depth cell (`regret_by_arm_depth_cp`).
- The all-moves-scored sensitivity (383 roots) changes no point by more than 0.05 cp.
- **Secondary (no rule):** expected regret under the arena's own move choice, a T = 0.1 sample from the banked
  improved policy:
  - attenuation −3.91 [−9.88, +0.86];
  - value effect at 256 +0.44 [−0.73, +1.75];
  - raw − baked growth −3.11 [−8.92, +1.07].

**Phase slices (banked, unregistered, exploratory).** The readout banks 30 slice contrasts (10 contrasts × 3 phases)
with no multiplicity adjustment. They change no verdict word.
- Phase is set by piece count, as in `position_analysis.phase_from_board`: endgame ≤ 13 pieces, middlegame 14–22,
  opening > 22.
- Each slice has 128 roots.
- The corrected-fill slices equal the shipped ones (`phase_slices_corrected` in `DG/root_read_01/audit_summary_v2.json`
  [`9e2792f9`], `phase_slices` in `DG/root_read_01/audit_summary.json` [`41f351a9`]).

| Slice (pieces; clusters) | G1 policy effect at 64 | at 256 | Policy attenuation 64 → 256 | Native advantage (SS − GG) 64 − 256 |
|---|---|---|---|---|
| Opening (23–32; 82) | +2.09 [−0.32, +4.78] | −2.06 [−5.09, +0.52] | **+4.14 [+0.56, +8.33]** | **+4.77 [+1.01, +9.73]** |
| Middlegame (14–22; 97) | −2.51 [−11.14, +3.94] | −2.59 [−6.98, +1.00] | +0.08 [−8.67, +7.03] | −2.15 [−19.03, +10.47] |
| Endgame (7–13; 77) | +0.38 [−10.73, +11.60] | +9.72 [−1.12, +28.47] | −9.34 [−22.59, +1.07] | −12.34 [−34.19, +1.48] |

Only the opening slice has an attenuation interval that excludes zero, and its sign and depth pattern match the
games. The policy *point* estimates are positive at 64 and negative at 256: +2.09 [−0.32, +4.78] and
−2.06 [−5.09, +0.52]. Neither interval excludes zero. It is one of 30 unadjusted slice contrasts; a registered
measurement must confirm it.

### Probe 2 — repetition panel (144 roots; REP_CHILD 96 roots in 93 of the panel's 132 opening clusters)

| Quantity (REP_CHILD, opening-clustered) | Point [95 %] |
|---|---|
| G1 − SL twofold-related survivor change, 64 sims | −2.08 pp [−5.43, 0.00] |
| same, 256 sims | −3.13 pp [−7.07, 0.00] |
| **Interaction 256 − 64 (deciding)** | **−1.04 pp [−4.90, +2.20]** (game-clustered [−4.95, +2.22]; all 144 roots −0.69 [−3.36, +1.43]) |

**Take-effect check.** Mean pre-root-twofold draw visits per simulation, `any_twofold` → `in_tree_twofold`:

| Cell | Draw visits per simulation | Survivor changed by the rule |
|---|---|---|
| SL, 64 sims | 0.0785 → 0.0023 | 10.4 % |
| SL, 256 sims | 0.0856 → 0.0017 | 14.6 % |
| G1, 64 sims | 0.0674 → 0.0015 | 3.1 % |
| G1, 256 sims | 0.0739 → 0.0009 | 8.3 % |

The rule takes effect in all four cells.

### What each pre-committed reading says follows

| Reading | Word | What the registered rule says follows |
|---|---|---|
| Favour H1 (policy gain at 64 with LB > 0 **and** attenuation ≥ 2 cp with LB > 0) | **FAIL** | H1 is not favoured. |
| Value bound (G1 value effect at 256, UB < 2 cp) | **PASS** (UB +1.18) | Any benefit from G1's value is bounded on this panel. |
| Favour H2 (raw − baked ≥ 2 cp at 256 **and** growth ≥ 2 cp with LB > 0) | **FAIL** | H2 is not favoured. |
| H6 revived (depth interaction ≥ 0.01 nats with LB > 0) | **FAIL** | The 64-specific explanation is not revived. |
| Favour a depth-specific H3 (interaction ≥ 10 pp, LB > 0) | **FAIL** | H3 is not favoured. |
| Deprioritize H3 (take-effect in every cell **and** UB < 10 pp) | **PASS** (UB +2.20 pp) | H3 is deprioritized on this enriched sample. |

- The registered rules say nothing more.
- H4, H5 and H7 have no reading in this probe. The value bound is the only reading that touches H7.
- Sources for every number in this section: `DG/root_read_01/audit_summary_v2.json` [`9e2792f9`] and
  `DG/root_read_01/repetition_summary_v2.json` [`5ee423ff`].

### Mechanism reading (coordinator; interpretation, not a registered result)

1. **The two tight bounds are at 256 sims only.**
   - At 256 sims, on these roots, swapping G1's value head for the SL base's changes root-move regret by
     +0.02 [−0.98, +1.18] cp. Undoing the bake (raw − baked) changes it by −0.53 [−3.07, +1.46] cp: raw G1 is at
     most 1.46 cp better than baked G1, and at most 3.07 cp worse. So the bake-versus-deep-search explanation gets
     no support.
   - At 64 sims neither contrast is resolved: value −1.52 [−6.44, +3.12] cp, raw − baked +2.19 [−1.68, +8.06] cp.
     Both are as wide as the policy null in point 3.
2. **The in-tree repetition rule takes effect but does not separate the nets.** Pre-root-twofold draw visits fall
   from 0.067–0.086 per simulation to 0.0009–0.0023. Yet the rule moves the G1-minus-SL difference in
   twofold-related choices by at most 2.2 points (UB of the interaction). The repetition explanation is
   deprioritized, as registered.
3. **The policy reading is a null of a different kind.**
   - The pooled panel does not reproduce G1's 64-sim advantage: the policy effect at 64 is ≈ 0 ± 4.4 cp, and native
     G1 (GG) is no better than the SL base (SS) at 64 on these roots (21.2 vs 19.6 cp). The games show +18 Elo. So
     the pooled panel cannot say whether that advantage attenuates.
   - The same holds for the middlegame and endgame slices. It does **not** hold for the opening slice (23–32
     pieces). There the sign and the depth pattern match the games: policy effect +2.09 at 64 and −2.06 at 256,
     attenuation +4.14 [+0.56, +8.33] cp, native advantage 64 − 256 +4.77 [+1.01, +9.73] cp. This is exploratory,
     one of 30 unadjusted slices, and needs a registered confirmation.
   - The CPU re-analysis's raw-policy regret points the same way: in the opening bucket G1 is −6.50 [−14.86, +0.12]
     cp vs the SL base, against +0.20 in endgames (section 2).
   - Elsewhere, either root-move regret against a deep-Stockfish label on general positions is too blunt for an
     effect of this size, **or** the advantage is not a general move-quality gain.
   - The games locate where the score is *booked*: ≈ 88 % of the gap in tablebase-adjudicated games, mostly with G1
     as Black (29.18 vs 4.08 Elo; section 2, rows 3–4). The opening-slice result is compatible with an early policy
     difference that changes which endings each side reaches, the reading the report already offered under H4. It
     does not establish one.
4. **What this licenses.** Nothing about strength. It removes two candidate recipe changes from the front of the
   queue: skipping the bake, and another repetition-rule variant. It leaves "where does the 64-sim gain live" open.
5. **Next measurements** (not registered here; each is registered before it runs).
   - **The same swap design on roots sampled from the ladder games themselves, balanced by G1's colour.**
     - It should cover the opening phase (> 22 pieces), where the only depth-pattern slice signal appeared.
     - It should also cover the late phase (few-piece positions before tablebase adjudication), where the
       re-analysis says the score is booked.
     - The exploratory endgame slice here does not show the pattern (attenuation −9.34 [−22.59, +1.07]). So a
       late-phase-only panel would not test the one slice that does.
     - *Sizing.* This run's paired policy contrast at 64 had a 95 % half-width of ≈ 4.4 cp (SE ≈ 2.25 cp) on 384
       roots in 155 clusters.
     - A ±1.5 cp half-width needs ≈ (4.4 / 1.5)² ≈ 8.6× the information: ≈ 3,300 roots at the same
       roots-per-cluster ratio (≈ 1,340 game clusters).
     - That assumes the per-root variance carries over to the new roots, which must be checked on a pilot.
     - The value contrast at 256 was already tight (half-width ≈ 1.1 cp at N = 384).
   - **G1c's own two-depth read** (running 12-05/12-06). It tests whether the corrected draw and mirror rules change
     the 64-versus-256 pattern at the level that matters, in games.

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

**Addendum (12-05): CPU mining from the shelved follow-up probe.** Exploratory facts, unadjusted.
- They were mined on CPU by one model (Sol 6.2) from the banked games.
- Here they were transcription-checked against its json. They were not re-derived by a second party, and none is a
  registered measurement. Score points are per 100 games, and positive means the 64-sim read scores
higher for G1 than the 256-sim read.
- **The Syzygy component (+2.113 of +2.394) is fixed at tablebase entry.**
  - Every Syzygy-ended game was adjudicated on its first six-piece board: `entry.adjudicated_on_first_covered_position`
    = `entry.syzygy_ends` = 4,538 / 2,433, 6,971 in all, with 0 in every other piece band.
  - So the component is the WDL class of the six-piece position each read reached.
  - The arena plays no moves inside the tables. The zero later-adjudication and entry-to-adjudication terms follow
    from that protocol; they are not a finding.
  - How the reads got there, including search-time Syzygy probes above six pieces, is not separated.
  - The non-Syzygy remainder (≈ +0.28 per 100 games) never entered the tables.
  - Source: `DG/probe2_shelved/mining/mining.json` [`5b6d60ae`] (`entry`, `endpoint.*.syzygy/*`).
- **Score split.** The gap is +2.394 [+1.038, +3.700] score points per 100 games; Syzygy endings account for
  +2.113 [+1.144, +3.075] of it. With G1 as Black, Syzygy endings contribute +4.125 [+2.737, +5.463] per 100
  Black-G1 games, of a Black-G1 total of +4.200 [+2.288, +6.138]. Source: `DG/probe2_shelved/mining/mining.json` [`5b6d60ae`]
  (`endpoint.all.total`, `endpoint.all.syzygy`, `endpoint.black.*`).
- **Fork timing.** Same-colour 64-vs-256 pairs fork 8.45 plies earlier [7.91, 9.00] than two 64-sim replicates do:
  6.96 shared plies against 15.41. Source: `DG/probe2_shelved/power.json` [`98cef12d`]
  (`matches.same_budget_divergence_control`).
- **Static evaluation after the fork.** Static Stockfish NNUE evaluation 24 plies after the fork, G1's 64-sim
  branch minus its 256-sim branch:
  - +9.22 [+2.76, +15.71] cp when G1 is Black;
  - pooled +3.07 [−1.25, +7.41] cp, unresolved;
  - −3.26 [−10.26, +3.73] cp when G1 is White, unresolved.
  - The Black +24 cell is one of six unadjusted cells (colour × offset 8 / 24).
  - Source: `DG/probe2_shelved/trace_static/summary.json` [`9757a436`].
- **No per-move search values.** The ladder logs carry none: 0 PGN comments or eval annotations over 1,204,950
  mainline plies, and no per-move value field in the game JSON. Source: `DG/probe2_shelved/mining/mining.json` [`5b6d60ae`]
  (`field_occurrences`).
- **Power.**
  - At 256 opening clusters, native attenuation projects a 6.23 cp half-width (on this run's expected-regret
    variance), and a 2 cp half-width would need 2,483 opening clusters.
  - A full-opening match powered (80 %) for an 18-Elo-sized depth interaction projects to about 3.17 GPU-hours:
    738 openings at the observed 0.851 s/game at 64 sims and 3.011 s/game at 256.
  - **On these variances** (a planning judgment from the power file), a match resolves an 18-Elo depth interaction
    in about 3.17 GPU-hours, while a root panel needs 2,483 opening clusters for a 2 cp half-width. At this effect
    size a root probe of affordable size cannot resolve it; a match can.
  - Source: `DG/probe2_shelved/power.json` [`98cef12d`] (`audit.expected_regret_cp.native_advantage64_minus256_cp`,
    `matches.full_match_gpu_hours_for_18elo_delta_at_80pct`); the per-game rates are in
    `DG/probe2_shelved/DESIGN.md` [`ef0a6e9f`].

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

## Follow-up measurement — designed, shelved

A second probe was designed and built on CPU by an independent model (Sol 6.2). **It is NOT registered and NOT
run.**
- **Design.** 800 roots from 587 openings. The policy/value swap is applied at the opening fork, 24 plies later, and
  at ten- and seven-piece positions, with search-time Syzygy toggled near tablebase entry.
- **Why it is shelved.** The owner's direction of 2026-12-05, paraphrased: stop spending effort on explaining the
  64-versus-256 difference, and put it into the next data set. This paraphrase is not approval of anything else.
- **Coordinator's rule.** The probe is registered and run only if G1c's own two-depth read shows the same pattern:
  outside error bars at 64 sims, unresolved at 256.
- **Bank.** `DG/probe2_shelved/` holds `DG/probe2_shelved/SHELVED.md` [`44deb838`], `DG/probe2_shelved/DESIGN.md`
  [`ef0a6e9f`] and `DG/probe2_shelved/SHA256SUMS` [`8b6521be`]. The checksum file lists 60 files and verifies in
  this copy.
- **Banked results.** Its CPU mining is banked as the dated addendum at the end of the CPU re-analysis section.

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
