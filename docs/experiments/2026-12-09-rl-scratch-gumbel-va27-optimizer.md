# 2026-12-09 RL — fresh optimizer recipes on VA27's frozen games: HOLD VA

> **Verdict (2026-12-09): `HOLD VA`.** The registered rule did not advance any recipe. The split
> finalist was Aurora at base rate 1e-4. All four of its deciding lower bounds are below zero:
> against the fresh NAdamW finalist, +5.3 [−26.5, +37.1] at 100 sims and +2.3 [−33.7, +38.2] at
> 256; against the VA27 average, +5.8 [−26.4, +38.0] and +2.7 [−30.7, +36.2].
>
> The result rules out a one-phase advantage of about +38 Elo or more for the Aurora finalist over
> either control (upper bounds +36.2 to +38.2). It does not show the optimizers are equal. The loop
> recipe stays VA. See [Readout](#readout-2026-12-09) at the end. The registration text between this
> note and the readout is unchanged apart from the first line of the status note below.

> **Registered 2026-12-09; launched the same day; read the same day.** Drafted by Codex on 2026-12-09 beside the apparatus in the bank
> (`va27_optimizer_apparatus/registration-draft.md`) and published for review unchanged except:
> local paths replaced by placeholders, the passed takeover deadline replaced by a launch-time
> `--deadline`, and this note. The pin `5bc99931f` is published as branch
> `exp/scratch-gumbel-pin-5bc99931f`.

Bank `rl-scratch-gumbel-20261206`. Output `run_VA27_optimizer/`. This is a one-phase test after the
[Ladder 2 transfer readout](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md).
The older Arm O proposal in #1848 stays on hold. It used K's earlier recipe and an unmatched rate
grid. The matched K15 shadow cells motivate the lower rates here.

## Hypothesis and controls

A fresh Muon or Aurora recipe can produce a stronger playing average on VA27's exact training
phase than the best fresh NAdamW recipe and VA27's existing continuation. The fresh NAdamW
control shares the reset and rate search. The existing VA27 average controls against replacing
the current loop recipe, including its carried optimizer state. An advance qualifies a recipe
for a separate on-policy test.

The observation motivating this grid is the 200-pair comparison through K15's update-125
snapshot. At a matched base rate of 3e-4, fresh NAdamW led Muon by +35.7 Elo [−10.0, +81.3] and
Aurora by +32.1 [−12.8, +76.9]. The 1e-3 split recipes performed substantially worse in those
cells. Sources are the sealed games under `run_K_stab/{nfresh03,muon03,aurora03}/match_vs_g15snap125/`.

## Freeze the phase

Every recipe starts from VA26's raw checkpoint and trains on the already banked VA26 and VA27
collects at pin `5bc99931fbc702118717370b4ff37294cd7db05e`. Each candidate gets 321 updates, 164,304
ordered training rows, batch 512, two scheduled presentations, the original seed `2026120601`,
the same probe, mirror rule and 5% holdout, value WDL weight 0.25, value-head LR multiplier 0.25,
and an average from all 321 updates. The GPU driver never calls collect. Before matching a
candidate, the reader checks its realised optimizer and rates, original input digests, exact
ordered `(gen,row)` arrays and output digest.

| VA27 receipt or input | SHA-256 |
|---|---|
| Original train manifest | `b08ffe9793247f082ac17ccea892e475544ed8715675cb07ccba0d092e44da28` |
| VA26 raw checkpoint | `71ef14b1471ea22d8d91b7b8c96e0b6bddbf20a2051148355e8b27d04647a2ee` |
| VA26 collect manifest | `44b5c9dfc424b062df2e8e808c959612a901aba63790342f4ccf020a584eaeae` |
| VA27 collect manifest | `421f24c9317d196e3ced8697502cd9ddccc5bc279f523f623917c84e9bdae788` |
| Probe | `8a151e6cb216003d784a0804fdf233c41c4e07b21f08dab21570a8840be1cfae` |
| VA27 playing average | `92d1b61e63eb85979ce83f2d4fbe690db94f268bc75bd2b8d33f620cbbc3517e` |
| VA27 presented rows | `da64feb24b73b5f444a089cf94f978d486f13db3685f105c56ab072b24e57c7a` |

| Recipe | Base LR | Matrix LR | Matrix scope |
|---|---|---|---|
| NAdamW | 1e-4 and 3e-4 | — | Whole model under NAdamW |
| Muon | 1e-4 and 3e-4 | 2e-3 and 6e-3 | `block_all` |
| Aurora | 1e-4 and 3e-4 | 2e-3 and 6e-3 | `block_all` |

All six start with fresh optimizer state, warm the base and matrix groups from zero for 25
steps, and use the flat schedule thereafter. Keep the original zclip flag. Muon and Aurora use
AdamW for their remaining groups. The CPU preflight built the actual 48 named matrix tensors
for each split at both rates. The explicit scope keeps the matrices matched across both splits.

## Screen on the first 200 opening pairs

Play 400 games per candidate per depth directly against the original VA27 average. Use both
colors on rows [0, 200) of `run_ladder2/ladder2_800.jsonl` with their full histories. The
`--openings-fen` loader consumed these exact 200 histories in order on CPU. Pin the output
sample file at SHA-256 `8237dd8ee029864f9e571531042ccf48c3f4ca6c18209e32b51929c77cd64d70`.

Use the pinned VA arena, 100 and 256 simulations, seed `2026120911`, the loop's matches
(`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`), temperature
0.1, no root noise, both Syzygy directories and threefold. The 600-ply cap after the opening
scores unresolved games as draws. Rank each recipe by the smaller of its two Elo point estimates
against the common control. Select one of the four split recipes and one of the two NAdamW rates.
A tie goes to the lower rate, then Muon before Aurora. An invalid, missing or saturated set
holds the screen unread until the registered observations can be recovered.

## Decide on rows [400, 800) through Stockfish

Play only the split finalist, the fresh NAdamW finalist and the existing VA27 average through
the same rung at each depth. Use 100 sims versus e1600 and 256 sims versus e1900 with the frozen
Ladder 2 binary and match pin `e1ee5c606cdf0953c6f98df6bacffb73f88f768f`. Eight Stockfish
processes, 4,096 nodes per move, Threads 1, Hash 16, the same Syzygy paths, both colors, same
search, and seed `2026120912`. The file `run_ladder2/ladder2_800.jsonl` remains pinned at
SHA-256 `c557de6fe4e514101672d39feeb6eae2cddecf81affe12b6d8640710185759af`. The four
100-pair chunks from [400, 800) are disjoint from the screen.

**Deciding yardstick** is the pair of 95% lower bounds through each common opponent against each
control. Estimate each difference by opening pair with the Ladder 2 delta method. Advance only
if **all four lower bounds exceed zero**. Otherwise hold VA. A missing or saturated deciding
comparison is `UNREAD`. The two Stockfish settings are nominal calibration labels. Assess only
differences within each rung.

Run this command from the VA pin after all sets seal.

```bash
bank=<the scratch Gumbel bank rl-scratch-gumbel-20261206>
CUDA_VISIBLE_DEVICES= PYTHONPATH=. <the shared venv python> -B \
  "$bank/va27_optimizer_apparatus/va27_optimizer_rule.py" confirm "$bank/run_VA27_optimizer"
```

**Power, stated before the run (added in review; no rule or file changed).** A paired difference
on 400 opening pairs through one rung has a standard error of about 17 Elo (ladder 2). All four
lower bounds above zero therefore needs a true advantage of roughly +50 Elo at both depths over
both controls. For scale, VA30 − VA26, four further generations, read +52.8 and +38.8 through
the same rungs. `HOLD VA` is the expected word; it shows that no recipe cleared that bar on one
phase, not that the recipes are equal.

**Reported only (pre-stated; decides nothing).** The fresh NAdamW finalist minus the existing
VA27 average through each rung, from the same deciding cells: it measures what resetting the
optimizer state at a lower rate does to this phase on its own.

## Apparatus and recovery

| File | SHA-256 |
|---|---|
| `prepare_va27_optimizer.py` | `06e359e9ebf6ed5b0b08da5cbe6c19f0f03596cba6f68e5b7f8543cab4799b5d` |
| `va27_optimizer_rule.py` | `bf1a1c61167c3d2b72abd8b50ef1f8076ca92e731d87070e0f90611ae05bfc05` |
| `va27_optimizer_driver.py` | `e7f3e01dfd314749d076279b7bb058f9c9e91a67281cd824020d7b4621e2ec6e` |
| `audit_ladder2.py` | `48cf254815822620a3ff7c3d91abcc00d092a7eead8c01cb2d2306b87fe46367` |

The above files live in the bank's `va27_optimizer_apparatus/`. The driver looks up the merged
registration commit, verifies the file hashes against it, verifies both clean pins, checks
Ladder 2's official and independent completion receipts and takes the bank's takeover lock.
Within each stage, the production GPU gate still applies after three clean samples spaced 20
seconds apart.

After the registration PR is merged, launch from the VA pin using its PR number and exact
merge SHA. The draft's takeover deadline (2026-12-09 19:00 EST) passed before this registration
was published; the launch passes a fresh `--deadline` (an epoch time chosen at launch and written
in the launch note). A running stage can
finish and seal. A new stage cannot start past that cutoff.

```bash
cd <the VA pin worktree at 5bc99931f>
bank=<the scratch Gumbel bank rl-scratch-gumbel-20261206>
CUDA_VISIBLE_DEVICES= PYTHONPATH=. <the shared venv python> -B -u \
  "$bank/va27_optimizer_apparatus/va27_optimizer_driver.py" \
  --registration-pr "$DEEPFIN_VA27_PR" --merge "$DEEPFIN_VA27_MERGE" --deadline "$DEEPFIN_VA27_DEADLINE"
```

The schedule is six frozen training phases, 12 direct sets and 24 Stockfish sets. Recent
timings put it near 2 h 20 min under clear idle checks. Allow up to three hours for start gates
and phase verification when scheduling. Resume using the same command. A validated training
manifest or match receipt is verified and reused. An unfinished match is moved aside before
replaying that cell. A rejected validity check stops progression and preserves the observations.
The driver respects the bank-wide and VA stop/pause markers between stages.

CPU preflight checked the original receipts, training inputs and six sets of trainer flags.
It verified each 321-update plan, same 48-matrix binding for split arms, the 200 full-history
openings, and CLI dispatch at both depths. A fixture exercised all 42 planned stages, finalist
selection, the deciding threshold, and re-entry with sealed, partial and altered plans. A two-game
CPU arena used the planned command builder to verify that the PGN distinguishes the two sides and
that game rows preserve opening history and ply-cap draw scores. Candidate strength remains unmeasured.

## Confounds

One frozen training seed and one phase. The rate grid compares complete recipes, including
the split optimizers' AdamW auxiliaries, weight decay and gradient clipping scope. The K15
screen reported an 82 Elo swing under a shuffle change. This design holds the shuffle fixed.
A result on the frozen phase still requires on-policy replication.

Added in review: (1) the incumbent trained at base rate 1e-3 with optimizer state carried from
generation 26, while every candidate restarts from a reset at 1e-4 or 3e-4, so a candidate
differs from the incumbent in rate and state as well as in optimizer; the fresh NAdamW control
shares the reset. (2) Each candidate's average includes its 25 warm-up updates. (3) The split
finalist is the best of four recipes and the NAdamW finalist the best of two, so the screen
favours the split side; the deciding cells are on disjoint openings.

## Readout (2026-12-09)

The driver started at 20:02:02 EST on 2026-12-09 and finished at 22:25:40. Launch note, from the bank's queue log:
registration PR #1880, merge `d3382dc74e84c1f7b87d2ea76acbd4248762b0a1`, `--deadline 1796904000`
(2026-12-10 07:00 EST); driver exit code 0. The apparatus was authored by Codex. Every number below was recomputed
from the per-game rows and the sealed manifests by new standard-library code; it does not import the apparatus
(`va27_optimizer_rule.py` was not run). The driver's own `report.json` and `finalists.json` agree with it to the
printed precision. The code, its output and logs are in the bank's `analysis_va27opt_20261209/`, sealed by
`SHA256SUMS` (digest `4871e9be1fbdc66c31b4f7acf483182dc0d463b9ed0a74657c6d7cf68f6aabfe`).

### Verdict: `HOLD VA`

Pairs [400, 800) through Stockfish, 100 opening pairs × 4 chunks per net per depth, delta method by opening pair:

| Contrast | 100 sims vs e1600 | 256 sims vs e1900 |
|---|---|---|
| **aurora_1e-4 − nadamw_3e-4** (deciding) | +5.3 [−26.5, +37.1] | +2.3 [−33.7, +38.2] |
| **aurora_1e-4 − VA27 average** (deciding) | +5.8 [−26.4, +38.0] | +2.7 [−30.7, +36.2] |
| nadamw_3e-4 − VA27 average (reported only, pre-stated) | +0.4 [−32.3, +33.2] | +0.5 [−35.7, +36.6] |

The rule advances only if all four deciding lower bounds exceed zero. All four are below zero, so the word is
`HOLD VA`. The deciding comparisons are present and unsaturated, so the result is not `UNREAD`.

The reported-only reading is the fresh NAdamW finalist minus the VA27 average. It is within half an Elo of zero at
both depths, with intervals of about ±35. On this phase, resetting the optimizer state and dropping the base rate
from 1e-3 to 3e-4 changed playing strength by an amount this design cannot see.

**Absolute scores against each rung** (800 games each, pairs [400, 800), Elo vs the rung at the mean pair score
± 1.96 SE; the rung Elo labels are nominal, so read only differences within a rung):

| Net | 100 sims vs e1600 | 256 sims vs e1900 |
|---|---|---|
| aurora_1e-4 average | 0.5769, +53.8 [+31.2, +76.9] | 0.6156, +81.8 [+57.9, +106.6] |
| nadamw_3e-4 average | 0.5694, +48.5 [+25.2, +72.3] | 0.6125, +79.5 [+55.2, +104.7] |
| VA27 average | 0.5687, +48.1 [+25.4, +71.2] | 0.6119, +79.1 [+55.0, +103.9] |

**Power, applied.** The registration expected `HOLD VA`, and that is the word. The realised standard errors of the
four deciding differences are 16.2 to 18.3 Elo, against the registered ≈ 17. The upper bounds rule out, one contrast
at a time, an advantage for the Aurora finalist above these values on one phase:

- over the fresh NAdamW finalist: +37.1 at 100 sims and +38.2 at 256;
- over the VA27 average: +38.0 at 100 sims and +36.2 at 256.

The result does **not** show the optimizers are equal. All six recipes' direct screen point estimates against the
incumbent lie between −28.7 and +19.1 at both depths, and every screen interval contains zero. That is all the
design shows after one phase of 321 updates from a reset.

### Screen (pairs [0, 200), direct against the VA27 average)

400 games per candidate per depth, seed `2026120911`. Elo of the candidate's mean pair score ± 1.96 SE. Ranking key
is the smaller of the two point estimates.

| Recipe | 100 sims | 256 sims | Ranking key |
|---|---|---|---|
| nadamw_1e-4 | −28.7 [−62.9, +4.9] | −3.5 [−35.1, +28.1] | −28.7 |
| nadamw_3e-4 | +4.3 [−27.8, +36.5] | −26.1 [−58.5, +5.8] | −26.1 → **NAdamW finalist** |
| muon_1e-4 | −27.0 [−58.0, +3.6] | +1.7 [−29.1, +32.6] | −27.0 |
| muon_3e-4 | +3.5 [−28.1, +35.1] | −8.7 [−43.3, +25.7] | −8.7 |
| aurora_1e-4 | −0.9 [−33.7, +31.9] | −4.3 [−36.2, +27.4] | −4.3 → **split finalist** |
| aurora_3e-4 | +19.1 [−10.7, +49.3] | −6.1 [−37.5, +25.2] | −6.1 |

The selection applied the registered rule correctly, and no tie-break was needed. It turned on screen noise. Aurora
1e-4 beat Aurora 3e-4 by 1.7 Elo of ranking key (−4.3 against −6.1). Aurora 3e-4 had the best single screen reading
(+19.1 at 100). The NAdamW pick turned on 2.6 Elo (−26.1 against −28.7). All twelve screen intervals overlap.

**Screen against deciding, for the finalists** (different openings and different opponents, so only the sign and
size are comparable):

| Finalist | Screen vs VA27 at 100 / 256 | Deciding vs VA27 through the rungs at 100 / 256 |
|---|---|---|
| aurora_1e-4 | −0.9 / −4.3 | +5.8 / +2.7 |
| nadamw_3e-4 | +4.3 / −26.1 | +0.4 / +0.5 |

The NAdamW finalist's −26.1 at 256 in the screen did not reappear on the disjoint deciding openings. It was the
weaker of its two screen readings, each about ±32 wide.

### Validity, from the sealed manifests

| Recipe | Realised optimizer | Groups (class, tensors, final LR) | Train wall |
|---|---|---|---|
| nadamw_1e-4 | `NAdam` | NAdam 110 @ 1e-4; NAdam 161 @ 1e-4 | 53.7 s |
| nadamw_3e-4 | `NAdam` | NAdam 110 @ 3e-4; NAdam 161 @ 3e-4 | 45.6 s |
| muon_1e-4 | `MuonWithAuxAdam` | muon 48 @ 2e-3; muon 0 (empty) @ 2e-3; adamw 62 @ 1e-4; adamw 161 @ 1e-4 | 79.1 s |
| muon_3e-4 | `MuonWithAuxAdam` | muon 48 @ 6e-3; muon 0 (empty) @ 6e-3; adamw 62 @ 3e-4; adamw 161 @ 3e-4 | 75.9 s |
| aurora_1e-4 | `AuroraWithAuxAdam` | aurora 48 @ 2e-3; adamw 0 (empty) @ 1e-4; adamw 62 @ 1e-4; adamw 161 @ 1e-4 | 105.5 s |
| aurora_3e-4 | `AuroraWithAuxAdam` | aurora 48 @ 6e-3; adamw 0 (empty) @ 3e-4; adamw 62 @ 3e-4; adamw 161 @ 3e-4 | 111.9 s |

Each candidate's manifest records the following.

- **Matrix tensors.** Both split recipes put exactly 48 matrix tensors in the Muon or Aurora group. Every recipe
  covers the same 271 tensors.
- **Schedule.** A 25-step warm-up, then flat.
- **Fresh optimizer state.** `optimizer_continued: false`, and no optimizer state was taken from the init checkpoint.
- **Init checkpoint.** VA26 raw, `71ef14b1…`.
- **Updates and rows.** 321 updates over steps 0 to 321, and 164,304 rows drawn.
- **Identical ordered rows.** The `presented.npz` digest is `da64feb2…` for all six, the same as VA27's presented
  rows. The file on disk was re-hashed for each.
- **Value settings.** Value WDL weight 0.25 and value-head step ratio 0.25.
- **Pin.** Clean at `5bc99931f`.
- **Holdout.** The same before-training held-out reading as VA27 (4,537 rows), which means the same holdout rows and
  the same starting net.
- **Average.** Each `model_avg.pt` re-hashes to the digest that its screen and deciding receipts name.

The incumbent VA27 trained with `NAdam` at base 1e-3 and carried its optimizer state from generation 26.

All 36 match sets are sealed: 12 screen sets and 24 deciding cells, each with `DONE` and full pairs. The screen sets
carry seed `2026120911` and 200 pairs in [0, 200). Each deciding cell carries:

- seed `2026120912`;
- its 100-pair chunk in [400, 800);
- Stockfish binary `2764e7ef…` with `UCI_LimitStrength` at the rung Elo, Threads 1, Hash 16, `go nodes 4096`;
- match pin `e1ee5c606…`;
- 510 WDL and 510 DTZ tablebase files found;
- threefold, the 600-ply cap, and colours alternating by half.

There were 4,800 screen games and 4,800 deciding games. Each of the 42 stages passed the GPU gate on its first
check: 6 train, 12 `arena_standard` and 24 `bt4_node_odds_match` OK lines, and no refusals or retries. Nothing was
moved aside as partial.

**GPU time.** 2.39 h wall (2 h 23 min 38 s) against the registered ≈ 2 h 20 min. The 42 stages themselves took
1.92 h. The remaining 0.47 h is the idle checks between stages, about 40 s each. Mean stage times:

| Stage | Mean time |
|---|---|
| Train | 2.36 min |
| Screen, 100 sims | 2.86 min |
| Screen, 256 sims | 6.85 min |
| Deciding cell, 100 sims | 1.34 min |
| Deciding cell, 256 sims | 2.24 min |

### Mechanism (CPU only; reported, not ruled on)

Sources:

- each train manifest and its `metrics.json` (held-out policy cross-entropy and value NLL on the phase's own 5 %
  holdout, the same 4,537 rows for every net; training losses and gradient norms for updates 1–125 and 126–321; the
  probe drift of the raw end-of-phase net against VA26 raw);
- weight distances over the 271 unique floating-point tensors, computed with CPU torch from the checkpoints. The norm
  of VA26 raw is 334.4.

Before training, VA26 raw reads CE 1.6939 and NLL 0.6533.

The trainer logs gradient norms per optimizer group (means over updates 126–321). The AdamW-group norm covers the
whole model under NAdamW, but only the 223 non-matrix tensors under Muon or Aurora. The two are therefore comparable
only within a family. No update norm is logged, so the weight distances stand in for it.

| Net | Avg CE | Avg NLL | Raw CE | Raw NLL | Train policy loss 1–125 / 126–321 | Grad norm 126–321: AdamW group / matrix group | Probe KL vs VA26 | Avg distance from VA26 raw (× VA27 avg's) | cos with VA27 avg's step |
|---|---|---|---|---|---|---|---|---|---|
| nadamw_1e-4 | 1.6252 | 0.6465 | 1.6193 | 0.6455 | 1.493 / 1.453 | 1.09 / — | 0.072 | 3.8 (0.12) | 0.66 |
| nadamw_3e-4 | 1.6082 | 0.6444 | 1.6131 | 0.6490 | 1.490 / 1.459 | 1.16 / — | 0.101 | 10.1 (0.31) | 0.78 |
| muon_1e-4 | 1.6128 | 0.6456 | 1.6165 | 0.6439 | 1.494 / 1.462 | 0.90 / 0.71 | 0.099 | 7.2 (0.22) | 0.45 |
| muon_3e-4 | 1.6022 | 0.6473 | 1.6478 | 0.6617 | 1.520 / 1.519 | 0.94 / 0.74 | 0.132 | 19.8 (0.61) | 0.50 |
| aurora_1e-4 | 1.6121 | 0.6455 | 1.6152 | 0.6434 | 1.493 / 1.462 | 0.90 / 0.71 | 0.102 | 9.0 (0.28) | 0.38 |
| aurora_3e-4 | 1.6004 | 0.6480 | 1.6486 | 0.6618 | 1.521 / 1.522 | 0.94 / 0.75 | 0.131 | 24.9 (0.77) | 0.42 |
| VA27 (incumbent) | 1.5932 | 0.6457 | 1.6410 | 0.6638 | 1.530 / 1.533 | 1.24 / — | 0.146 | 32.3 (1.00) | 1.00 |

**What this explains.**

- **The fresh recipes moved less far.** Every fresh recipe's average sits between 0.12 and 0.77 of the VA27
  average's distance from VA26 raw. The two finalists sit at 0.28 (Aurora 1e-4) and 0.31 (NAdamW 3e-4).
- **Held-out policy fit follows distance.** Ordered by that distance, the averages' held-out policy CE falls
  strictly: 1.6252, 1.6128, 1.6121, 1.6082, 1.6022, 1.6004, and 1.5932 for VA27.
- **Training loss runs the other way.** The recipes that moved least fit their training rows more closely. Over
  updates 126–321, which include the second presentation, the policy loss is 1.453 to 1.462 for the NAdamW recipes
  and the 1e-4 split recipes, against 1.519 to 1.533 for the 3e-4 split recipes and VA27.
- **The big movers' raw nets need the average.** For the 3e-4 split recipes and VA27, the raw end-of-phase net is
  worse on held-out data than its average, by 0.04 to 0.05 nats of CE and by 0.014 to 0.018 nats of value NLL. Their
  raw value NLL is worse than VA26's. For the NAdamW recipes and the 1e-4 split recipes, raw and average are within
  0.006.
- **Within NAdamW, gradient norm rises with rate.** The AdamW-group norm is 1.09 at 1e-4, 1.16 at 3e-4 and 1.24 for
  VA27 at 1e-3. That matches their training losses.
- **Direction.** The NAdamW recipes' steps point more along VA27's own step than the split recipes' do (cosine 0.66
  to 0.78 against 0.38 to 0.50). VA27 is itself NAdamW.
- **Value fit does not separate the nets.** The averages' held-out value NLL spans 0.6444 to 0.6480, with VA27 at
  0.6457.

**What it does not explain.** The finalists sit 0.015 to 0.019 nats of held-out policy CE behind VA27, after moving
under a third as far, yet play within the ±35-Elo resolution through both rungs. The CE gap is a fit measure on
self-play rows; it does not establish a strength difference, and here none was resolved. VA26 was not in the
deciding cells, so this run cannot say how much of VA26 → VA27's playing gain any recipe captured. Optimizer and rate
are not separated: at the same base rate the split recipes ran their matrices at a 20-times-higher rate (2e-3 or 6e-3).
Muon 1e-4 and Aurora 1e-4 are nearly indistinguishable on every fit number, although they ended 7.2 and 9.0 from VA26.

### What next — the coordinator's reading for the owner (not a finding; nothing is registered here)

- **Why this design cannot separate optimizers.** It is one phase on frozen rows. Each deciding contrast has an SE
  of about 17 Elo, so it resolves only differences of roughly +35 to +50. All six recipes' screen readings, and both finalists' deciding readings, landed inside that.
- **What a real optimizer test is.** An on-policy, multi-generation fork decided through the Stockfish rungs, like
  arm V: a candidate recipe forked from VA30 for five generations, against VA's own unchanged continuation over the
  same five.
- **Its cost, from banked timings.** VA generations 27–30 took 7.6 to 8.3 min of collect and train each. A full
  loop generation including its two loop matches took 14.3 to 15.0 min (generations 29 and 30). One deciding net
  through both rungs on 400 pairs costs about 14 min of matches plus about 5 min of idle checks (this run's cell
  times). Two five-generation arms plus their deciding cells therefore come to about 3.1 GPU-h with the per-generation
  loop matches, or about 2.1 GPU-h without them.
- **Why not now.** The owner's direction on record is to keep the 100-sim recipe and try deeper self-play first when
  the loop plateaus. VA26 → VA30 was still gaining through the rungs (+52.8 / +38.8), so there is no plateau yet.

### Addendum (2026-12-10): no-search readings (reported only; no rule, no change to the verdict)

A Claude diagnostic agent read the seven averaged nets, and their raw nets, without search. Its code, per-observation
files and report are in the bank's `analysis_va27opt_nosearch_20261209/`, sealed by `SHA256SUMS` (69 files, digest
`25ed4760f6064a60978925a10d0a65a3f17ecb6b98e8d3daec6ff998c17360f5`). Each number below was checked against its
`report.json`. The held-out intervals were also recomputed by the sweep-2 bootstrap, which agrees within 0.0003.

**Held-out rows.** The phase's held-out rows are split BY GAME: 4,537 rows from 190 games, with a game held out when
sha256 of its `game_id` falls below 0.05. So the value NLL has no outcome leak. Its recomputed CE and NLL match the
train manifests' numbers to 4 decimals for all 14 nets. Intervals are 95 % bootstrap over games (10,000 resamples).

| Recipe | Distance moved (× VA27 avg's) | Averaged-net held-out policy CE, candidate − VA27 |
|---|---|---|
| nadamw_1e-4 | 0.118 | +0.0320 [+0.0238, +0.0411] |
| muon_1e-4 | 0.223 | +0.0196 [+0.0128, +0.0269] |
| aurora_1e-4 | 0.278 | +0.0189 [+0.0122, +0.0261] |
| nadamw_3e-4 | 0.314 | +0.0150 [+0.0091, +0.0215] |
| muon_3e-4 | 0.614 | +0.0090 [+0.0043, +0.0138] |
| aurora_3e-4 | 0.773 | +0.0072 [+0.0025, +0.0118] |

- **Policy fit follows distance, not family.** All six averages are worse than VA27 on held-out policy CE, and every
  difference is resolved. Across the seven nets, the Spearman correlation between distance moved and held-out CE is
  exactly 1.00. The ordering "NAdamW > Muon > Aurora at each base rate" is the distance ordering. Aurora 1e-4 (0.28)
  sits between Muon 1e-4 (0.22) and NAdamW 3e-4 (0.31) in CE, as it does in distance.
- **Value fit resolves nothing.** Every |Δ| in averaged-net held-out value NLL is at most 0.0022.
- **The raw nets run the other way.** VA27's raw net (CE 1.6410, NLL 0.6638) is worse than the four low-step raw nets
  (nadamw_1e-4, nadamw_3e-4, muon_1e-4 and aurora_1e-4), by −0.022 to −0.028 in CE and −0.015 to −0.020 in NLL, all
  resolved. The 3e-4 split raw nets are not resolved from it. VA27 is best only after averaging.
- **No-search strength rulers resolve no candidate.** The rulers:
  - policy-only top-1 deep-SF regret, on the frozen 4,000-position audit set with the stored full-history encoding;
  - value 1-ply regret;
  - a 1,600-game policy-argmax match against VA27 (−5.0 to −11.3 Elo, no interval excludes zero);
  - a 400-game value match.

  One regret cell, nadamw_3e-4 +2.26 cp [+0.19, +4.40], is at the edge of chance among six comparisons.
- **The rulers do not agree in rank** (n = 7; |ρ| ≥ 0.79 is needed at 5 %). Held-out CE against policy regret gives
  +0.64, and against value regret +0.71.
- **Cautions.**
  - The audit set comes from June production games of a far stronger net.
  - 16–17 % of each net's top-1 moves fall outside the 10-move deep list and get a floor regret.
  - The regret means are tail-driven: about 70 cp against a median of about 22 cp.
- **Tool note.** `arena_standard.py --sims 1` with the loop's settings at temperature 0.1 is not a policy-only player:
  it plays the policy argmax on only 41–52 % of positions. The argmax match used a separate script.

This addendum changes nothing above. The step-size confound it shows (every candidate moved 0.12 to 0.77 of VA27's
distance) is what [VA27 optimizer sweep 2](2026-12-10-rl-scratch-gumbel-va27-optimizer-sweep2.md) is designed to
remove.
