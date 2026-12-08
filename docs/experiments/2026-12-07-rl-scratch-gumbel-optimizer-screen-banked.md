# 2026-12-07: RL — arms O: an optimizer screen on arm K's banked games (NAdamW / Muon / Aurora, generations 12–18 from K11) (registered; **not launched**)

Parent: [arm K, the playout-cap loop](2026-12-07-rl-scratch-gumbel-playout-cap.md) and its
[extension](2026-12-07-rl-scratch-gumbel-k-extension.md), which collapsed at step 15. Sibling fork:
[arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md). Owner direction 2026-12-07: Muon / Aurora as the base
optimizer is a candidate for the RL loop.

This is a **reported-only screen**. It has no SUCCESS rule and makes no strength claim. It picks the optimizer for
the next on-policy arm, by the selection rule fixed below before any arm runs. Each arm re-trains generations 12–18
of arm K on K's own sealed games, so no games are generated. The cost is training plus matches only.

## What is known when this is written (one phase, reported only)

All matches: 400 games at 100 sims, with the loop's EVAL openings, seed and search. Sources (bank
`rl-scratch-gumbel-20261206`): `run_K/readout.json`, `run_K_stab.log` and `run_K_stab/*/match_vs_g15snap125`.

- **K's steps 12–18** (N − (N−1)): +77.7, −36.6, +88.7, **−257.6** [−304.5, −217.6], +187.4, −26.1 [−61.5, +8.7],
  −1.7 [−35.7, +32.1]. K14 is K's strongest measured net before the collapse.
- **The single-phase optimizer screen** (`stability_screen3.sh`) re-trains K's generation 15 from K14's weights on
  the same rows. Each cell is matched against K15's own update-125 snapshot:

  | Generation-15 re-train | − K15 snapshot 125 |
  |---|---|
  | K's recipe (NAdamW 1e-3, optimizer state continued from K14) = K15's final | −256.2 [−303.8, −215.5] |
  | K's recipe with shuffle seed 777 (`--seed 777`) | −338.0 [−392.9, −293.7] |
  | NAdamW 1e-3, fresh state, warm-up 25 | −118.1 [−155.9, −82.9] |
  | Muon `--lr 1e-3` (matrix group 2e-2), fresh state, warm-up 25 | −200.2 [−245.1, −160.7] |
  | Aurora `--lr 1e-3` (matrix group 2e-2), fresh state, warm-up 25 | −299.6 [−348.9, −258.5] |
  | **Muon `--lr 3e-4`** (matrix group 6e-3), fresh state, warm-up 25 | **+60.5 [+27.2, +95.0]** |
  | **Aurora `--lr 3e-4`** (matrix group 6e-3), fresh state, warm-up 25 | **+64.1 [+32.4, +97.0]** |
  | NAdamW 3e-4 fresh (`nfresh03`), NAdamW 1e-4 fresh (`nfresh01`), NAdamW 3e-4 continued (`lr03`) | queued, not landed when this was written |

  Held-out policy CE after the phase: Muon 1e-3 2.113 and Aurora 1e-3 2.095, against 2.016 for NAdamW 1e-3 fresh.
  The cells separate by **rate** more than by optimizer: both 3e-4 cells are positive and every 1e-3 cell is
  negative. In the 3e-4 cells, the AdamW groups (heads, embeddings, every non-matrix parameter) also run at 3e-4, and
  there is no NAdamW 3e-4 cell yet. A plain rate drop may therefore explain all of the 3e-4 gain, which is why the
  arm set below matches the rate. One phase from one start is noisy evidence about a seven-phase trajectory, and the
  shuffle seed alone moved K's recipe by 82 Elo (−256.2 vs −338.0). Arms O read the same yardstick at their own
  generation 15 (`f15_vs_K15s125`), after four phases from K11.

## Question

Starting from K11 and training on the same banked rows, does Muon or Aurora reach a stronger generation-18 net than
NAdamW **at a matched base rate**? Which NAdamW rate is better, 1e-3 or 3e-4? Each arm starts from fresh optimizer
state, and the rows are identical across arms.

## Design

### Arms

| Arm | `--optimizer` | `--lr` | Matrix-group lr (20 × lr) | AdamW-group lr |
|---|---|---|---|---|
| O_N | nadamw | 1e-3 | — | 1e-3 (both groups) |
| O_N3 | nadamw | 3e-4 | — | 3e-4 (both groups) |
| O_M3 | muon | 3e-4 | 6e-3 | 3e-4 |
| O_A3 | aurora | 3e-4 | 6e-3 | 3e-4 |
| O_M01 | muon | 1e-4 | 2e-3 | 1e-4 |
| O_A01 | aurora | 1e-4 | 2e-3 | 1e-4 |

The first registration had Muon and Aurora at 1e-3 (matrix group 2e-2) instead of NAdamW 3e-4 and the two 1e-4
arms. Review changed this before launch. Matrix lr 2e-2 already loses 200–300 Elo in one phase from a good start
(table above), so two arms would have spent ≈ 1.1 GPU-h confirming it, and the grid had no point below the only rate
that works. O_N3 matches the 3e-4 arms' rate, so an optimizer difference is not read off a rate difference. The
1e-4 arms bracket the rate from below. The matrix multiplier stays 20: lowering it would need a new flag path and a
new validity check, and the rate grid needs neither.

Every other setting is arm K's: seed `2026120601`, flat schedule, zclip, each row presented
twice, 5 % of games held out, mirror rule, loss weights. The driver gets them by sourcing arm K's launcher settings
(the launcher's sha256 is pinned). Each arm then appends only its optimizer flags plus the phase flags below, with
`--allow-config-change`. Each arm's `run_config.json` therefore records, after K's one change (`snapshot_updates`):
optimizer, lr, `optimizer_state` and `warmup_steps` at generation 12; `optimizer_state` back to `continue` at 13; and
`snapshot_updates` at 18.

### Optimizers (Trainer defaults; nothing tuned)

Read from the code pin (`chess_anti_engine/train/trainer.py`, `muon.py`, `aurora.py`). For comparison, the SL base's
settings are taken from evidence row I2 of the
[RL evidence log](2026-11-21-rl-loop-evidence-log.md).

| Knob | These arms (Trainer default) | SL base |
|---|---|---|
| Matrix scope | `default`: every 2-D `blocks.*` matrix (Muon also takes `embed.weight` if the net has one) | `mlp_out` (48 matrices) |
| `matrix_lr_multiplier` | 20 (matrix lr above) | 20 (Aurora 6e-5 = 20 × 3e-6 at the end of its decay from a 3e-5 peak) |
| Matrix / aux weight decay | 1e-4 / 1e-4 | — |
| Matrix momentum | 0.95, Nesterov (Muon and Aurora) | 0.95, Nesterov |
| Muon Newton–Schulz steps | 5 | — |
| Aux AdamW betas / eps | (0.9, 0.95) / 1e-8 | (0.9, 0.95) |
| Aurora `pp_iterations` / `pp_beta` | 2 / 0.5 | 3 / 0.25 |
| Aurora polar steps / method / dtype | 12 / `simple` / `auto` | 8 / `polar_express` / fp16 |
| Grad clip | zclip (K's) | zclip |

O_N's NAdamW (realised in K's manifests): betas (0.9, 0.98), eps 1e-7, momentum decay 0.004, weight decay 1e-4 on
the decay group.

The matrix-group lr is 20 × `--lr`: 6e-3 at 3e-4 (10 × the SL base's Aurora peak of 6e-4) and 2e-3 at 1e-4. The
usual Muon reference value, 2e-2 (`--lr 1e-3`), lost 200–300 Elo in one phase here and is not in the grid. Nothing
was tuned beyond this grid.

### Optimizer state and warm-up

- **Generation 12: fresh optimizer state (`--optimizer-state fresh`) and `--warmup-steps 25`.** The loop's warm-up
  is keyed on the Trainer's global step (`trainer.py`: `if self.step < self._warmup_steps`). A fresh optimizer starts
  a new Trainer at step 0, so the warm-up runs again from 0. K's pinned 500 would then keep the whole 304-update phase
  below peak lr (61 % of peak at its last update). The single-phase screen used 25, and so do these arms.
- **Generations 13–18: `--optimizer-state continue`.** `trainer.load(exact_resume=True)` restores the optimizer
  moments, the scheduler and the Trainer step (304 at the start of 13). Because `step ≥ 25`, the warm-up never runs
  again. `--warmup-steps 25` is passed in every phase only so that there is no second settings change. zclip's
  state restarts at 12 and is restored from 13 on, as the optimizer is. O_N therefore differs from K only by the
  restart at 12 and its 25-step warm-up.
- **Phase 18 only: `--snapshot-updates 25,50,…,300`.** These are weights-only snapshots; the phase has 324 updates,
  and the loop refuses a snapshot past the phase. Phases 12–17 keep K's pinned 125. `average_phases.py` (bank,
  CPU-only torch, sha256 pinned) writes the 13-point uniform average (12 snapshots + final), `last_uniform_n13.pt`.

### Fork: copied collects, not `--collect-from`

The arms cannot use `--collect-from`. The loop's reference collect (`simple_rl/reference.py`, `reference_collect`)
requires the source collect to have been played by **the arm's own generation g−1 model**:

> `--collect-from: the source collect was played by …, not this arm's generation 12 model (…): its rows would be
> off-policy for this arm`

For generation 12 the requirement holds, because the arm's gen-11 model is a byte copy of K11. From generation 13 on,
the arm's previous model is its own and not K12, so the reference is refused by design. A reference from generation 1
with K11's train outputs restored fails at 13 for the same reason. The smallest working alternative is the one
already used by arms V and S, extended to seven collects:

- `prepare_run_O.sh <ARM>` builds `run_O_<ARM>` and only reads `run_K`. It copies:
  - K's sealed generations 0–11 whole (init, collects, trains with optimizer state and `presented.npz`);
  - K's sealed **collects 12–18**;
  - the probe set and K's `run_config.json`.

  It then re-hashes every copied output against its sealed sha256 (91 outputs of 30 stages) and checks:
  - that collect g was played by K's sealed generation g−1 model, at K's pin, with the pinned seed and game count;
  - that `run_config.json` holds exactly K's one change;
  - that the three reference nets (K14, K18, and K15's update-125 snapshot) match their sealed sha256.

  It refuses otherwise. It does not copy K's trains 12–18, K's partial generation-19 collect (left unsealed by the
  reboot, and never used), the collect-only diagnostics, the presentation ledger or the sha cache.
- The loop then finds every collect sealed and only trains. The driver also refuses to start the loop unless the
  generation's collect manifest is byte-identical to K's, so no games can be played by accident.
- **What the copy gives up and how it is replaced.** The loop's lineage check skips the copied stages: their recorded
  paths are under `run_K`, outside the arm's run dir. That check would not catch the off-policy actor anyway. The
  copied collect manifests still name K's actor (path and sha256), so the rows truthfully say they were played by
  K11…K17. `prepared_from_K.json` records the off-policy fact and every collect manifest's sha256. Each phase's own
  train manifest records the sha256 of the two collect manifests it trained on, and the per-phase check requires
  these to equal K's files.

### Validity (INVALID stops the driver, exit 12)

The check reads each phase's own train manifest (the consumer's record, not the driver's argv):

- the settings record (optimizer, lr, `optimizer_state` and `warmup_steps`) is fresh at 12 and continue after;
- the realised optimizer class is `NAdam`, `MuonWithAuxAdam` or `AuroraWithAuxAdam`, with at least one matrix
  group;
- every param group's realised and base lr is 20 × lr when the group has `use_muon` / `use_aurora`, and lr
  otherwise;
- the realised warm-up is 25;
- `optimizer_continued` and `prev_trainer_checkpoint` are absent at 12 and present after;
- the start step is 0 at 12 and equals the previous phase's end step after;
- the init (and previous-trainer) checkpoint is the arm's own sealed generation g−1 model;
- the two trained-on collect manifests are K's;
- the update count equals K's for that generation;
- the snapshot list is [125] for 12–17 and 25…300 for 18.

Each match must record 400 of 400 games, 100 sims on both seats, the eval seed, and candidate / reference sha256
equal to the intended files.

## Yardsticks (all reported; the first decides the selection)

Each is one 400-game match at 100 sims, run with the launcher's arena command at K's pin (`7617972af`). From the
bank, for arm `<A>`:

```
PYTHONPATH=. python -u scripts/arena_standard.py --mode matched_sims --search-shape training --sims 100 --games 400 \
  --openings <openings>/eval.pgn --opening-plies 16 --max-plies 600 --on-max-plies draw --draw-rule threefold \
  --temperature 0.1 --cand-gumbel c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --ref-gumbel c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold --no-gumbel-noise \
  --compile off --syzygy <the production Syzygy pair> --max-concurrent-games 128 --eval-max-batch 4096 --device cuda \
  --seed 2026120602 --candidate run_O_<A>/loop/gen_0018/train/model.pt --reference run_K/loop/gen_0014/train/model.pt \
  --out run_O_<A>/matches/f18_vs_K14/results.jsonl ...
```

| Match | Candidate | Reference |
|---|---|---|
| **`f18_vs_K14`** (decides the selection) | arm's generation-18 final | K14 |
| `avg18_vs_K14` | arm's phase-18 13-point uniform average | K14 |
| `f18_vs_K18` | arm's generation-18 final | K18 |
| `f15_vs_K15s125` | arm's generation-15 final | K15's update-125 snapshot |

## Pre-committed selection rule

The rule is read only when every arm in the launch's `ARMS` has finished its `f18_vs_K14`. `ARMS` must contain both
NAdamW arms, and the launch note records the list. `run_O.sh` applies the rule mechanically.

- **Threshold:** the point estimate of the **better NAdamW arm**, O_N or O_N3, on `f18_vs_K14`.
- **Eligible:** a Muon or Aurora arm whose `f18_vs_K14` LB95 is strictly above the threshold.
- **Selected:** the eligible arm with the highest `f18_vs_K14` point estimate. An exact tie goes to the higher
  `avg18_vs_K14`; if that also ties, no arm is selected and NAdamW stays.
- **Winner or candidate:** the selected arm is a **winner** only if its point estimate beats the threshold by at least
  100 Elo. Below that it is a **candidate**: with one seed per arm and an 82-Elo shuffle-only swing (Confounds), a
  smaller margin is not called "better". It must be confirmed before it is adopted, for example by a second seed, or
  by a direct 400-game match against the matched-rate NAdamW arm (reported only).
- **No optimizer is better:** no arm is eligible. The next arm then keeps NAdamW, at the better NAdamW arm's rate.
- A saturated match (bound or point written as `null`) counts as ±∞ on that side, so it never blocks the rule.
- An arm that went INVALID is excluded only by a note added to this record with the reason. The rule is then read
  over the remaining arms by narrowing `ARMS`, and the note states the list.

**If the NAdamW 3e-4 single-phase cell lands level with Muon / Aurora 3e-4**, the screen is mostly a rate screen. It
can still decide:
- whether the one-phase 3e-4 advantage survives seven phases on banked games;
- which NAdamW rate the next arm should use;
- whether Muon or Aurora still beats the better NAdamW arm by more than its interval at a matched rate.

It cannot attribute a gain to the optimizer when the matched-rate NAdamW arm is within the interval.

The selected optimizer is a choice for the next on-policy arm, which has its own record. It is not a strength claim,
which would need 64 and 256 sims and on-policy games.

## Secondary (reported only)

Per arm:
- `avg18_vs_K14` − `f18_vs_K14` (what averaging buys under each optimizer);
- `f18_vs_K18` (O_N's reading isolates the fresh-state restart; O_N3's adds the rate drop);
- `f15_vs_K15s125` next to the single-phase cells above;
- held-out value NLL / policy CE per phase (logged by the per-phase check). Held-out losses do not judge: K's
  collapse did not show in them.

## Recovery

- The arms write only `run_O_<ARM>/` and bank-level logs (`run_O.log`, `run_O.out`, `arms_O.pid`). They only read
  `run_K/`, which does not change.
- `touch <bank>/STOP_O` (or `STOP_ALL`) stops the driver before the next prepare, phase, average or match. To
  resume, run `run_O.sh` again. A prepared arm, a sealed phase (re-checked), a finished average and a finished match
  are skipped. An interrupted match or average is moved aside as `*.partial_<UTC>` and redone.
- Rollback = delete the `run_O_*` directories (owner).

## Cost and run order

Measured on 2026-12-07 at these settings:
- one re-trained phase takes ≈ 115 s from launch to seal (the `muon1` cell; the loop's train alone takes 47–63 s);
- a 400-game 100-sim match takes 162 s on an otherwise idle GPU, and 288 s beside a live loop;
- preparing an arm takes ≈ 2 min of read-only verification plus a 5.7 GB copy.

Per arm: ≈ 3 min to prepare, 7 × 2 min of training, 1 min to average on the CPU, and 4 matches of 2.7–4.8 min, for
≈ 30–37 min. **All six arms take ≈ 3.0–3.7 GPU-h.** Disk: ≈ 8 GB per arm, ≈ 49 GB in all.

`run_O.sh` runs one arm at a time and finishes all of an arm before starting the next. The default order,
`ARMS="N3 N M3 A3 M01 A01"`, gives the earliest useful reads first:
- the two NAdamW arms first, which set the threshold. After ≈ 1.2 h they answer two questions: does a 3e-4 rate beat
  1e-3 over seven phases, and does a fresh restart at 12 alone change K's trajectory (`f18_vs_K18`)?
- then the matched-rate Muon and Aurora arms;
- then the 1e-4 arms.

The arms are independent and have identical inputs, so the order changes no reading.

## Confounds

- **Off-policy by construction.** The rows of generations 13–18 were played by K12–K17, not by the arm's own nets.
  An optimizer that does well here has done well at fitting K's games. Whether it also does well when its own nets
  generate the data is what the next on-policy arm tests.
- **K16–K18's games come from K's collapsed or recovering nets.** Collect 16 was played by the collapsed K15, and 17
  and 18 by K16 and K17. Every arm trains on them.
- **The rows are identical across arms.** The batch plan is seeded by `--seed` and the generation, which all arms
  share, so every arm sees the same rows in the same order. The arms differ only in the optimizer, which pairs the
  comparison but leaves one data draw.
- **Fresh-state restart at 12.** Every arm restarts its optimizer, O_N included. O_N, not K, is the optimizer
  control. K18 is a reference for what continued state reached.
- **One seed per arm.** The shuffle seed alone moved K's generation-15 recipe by **82 Elo** (−256.2 with K's seed,
  −338.0 with seed 777, same rows, start and state). That is the noise floor of a single-phase read, and differences
  between arms of that size cannot be resolved by one seed. The threshold (LB95 above the better NAdamW arm's point)
  ignores that arm's own interval, and a margin under 100 Elo is therefore only a candidate.
- **Rate, not optimizer.** In the single-phase cells the rate was the large effect (above). O_N3 is the matched-rate
  control for the 3e-4 arms. The 1e-4 arms have no NAdamW twin, so a 1e-4 result is read against the better NAdamW
  arm only.
- **Muon and Aurora run at untuned Trainer defaults.** Their scope, polar settings and multiplier are not the SL
  base's. A loss here can be the setting rather than the method, and the two rates (3e-4, 1e-4) give only a coarse
  bracket.
- **Code pin.** Training runs at `c39ae7857`, arm V's pin, which is arm K's `7617972af` plus #1842's
  `--value-head-lr-mult`. That flag is installed only below 1 and is unused here. The matches run at K's pin.
  `scripts/simple_rl_loop.py` and `chess_anti_engine/simple_rl` differ from K's only by that patch; the trainer,
  optimizers, search and arena are byte-identical.

## Dry run (CPU, before registration)

The dry-run files are in the bank under `dryrun_O_prep/`. Torch was never imported, and nothing opened the GPU.

- **The `--collect-from` refusal, demonstrated.** `reference_collect` from the code pin ran on a synthetic source
  run and a forked arm, with the arm's gen-11 model a byte copy of K11 and its gen-12 model its own:
  - generation 12: the reference is sealed, and every output's sha256 equals the source's;
  - generation 13: refused with the off-policy message above.
- **`prepare_run_O.sh` on a stub of run_K.** The stub has K's real manifests, outputs repointed to tiny files, K's
  real `run_config.json` and a partial generation-19 collect. The prepare built `run_O_M1` (a first-registration arm name; the copy is the same for every arm) and checked 91 outputs of
  30 stages and the three reference nets: OK. A second run refused because the directory existed. Three mutants
  each refused and left only the `.partial`:
  - a sealed collect file changed (`games.jsonl` sha mismatch);
  - an extra settings change in `run_config.json`;
  - generation 14's collect naming another actor.

  `CHECK_SOURCE_ONLY=1` against the real `run_K` (read-only) passed the same 91 outputs of 30 stages and the
  three reference nets.
- **The per-phase check, on real manifests.** Each case below gave the expected result:

  | Manifest | Expected | Result |
  |---|---|---|
  | `nfresh` (generation 15, fresh NAdamW, warm-up 25) | ok | ok |
  | K's own generation 15, read as fresh | INVALID: settings, warm-up, fresh/continued, start step | as expected |
  | `nfresh` read as O_M1 (first registration) and as O_M01 | INVALID: settings, optimizer class | as expected |
  | `nfresh` read as O_N3 | INVALID: settings, per-group lr | as expected |
  | K's generation 16 (the continue path; warm-up overridden to K's 500 for the test) | ok | ok |
  | K's generation 16 with a wrong snapshot list | INVALID | as expected |
  | `snaps16` (snapshots every 25) | ok | ok |
- **The selection rule, on synthetic results** (re-run after the review fix: arms N N3 M3 A3 M01 A01,
  `rule_cases_fix1.sh`). Each case gave the expected result:

  | Case | Result |
  |---|---|
  | best Muon / Aurora LB95 below the better NAdamW arm's point (O_N3 +40) | NO OPTIMIZER IS BETTER |
  | margin +110 | WINNER |
  | margin +50 | CANDIDATE |
  | LB95 exactly equal to the threshold | not eligible: NO OPTIMIZER IS BETTER |
  | exact point tie | broken by `avg18_vs_K14` |
  | tie on both | NAdamW |
  | `null` bounds (`-700 [null, -520]`; `null [851.02, null]` at score 1.0) | read as ±∞, no crash |
  | an unfinished arm, or `ARMS` without N3 | UNREAD |

  Two mutants of the rule each changed a case's answer (the tests bite): `>=` in place of `>` at the boundary, and a
  candidate margin of 0 in place of 100.
- **`DRYRUN=1 run_O.sh`** printed every loop and arena argv (re-checked for the 1e-4 arms). In those argvs, the arm's flags follow K's (argparse
  takes the last value), the phase-18 snapshot list replaces 125, and every arena command matches the single-phase
  screen's.

## Launch note

Not launched. The coordinator runs `run_O.sh` from the bank once this record is merged, with the default
`ARMS="N3 N M3 A3 M01 A01"` unless a note here says otherwise. The driver refuses while:
- the record PR is not merged;
- either pin worktree is not at its commit with a clean tree;
- the launcher's or `average_phases.py`'s sha256 has changed;
- any other run's `launcher.pid` or `arms_*.pid` is live.

The driver also retries the GPU gate's exit 8 every 15 s.
