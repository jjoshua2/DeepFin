# RL: pre-cooldown start, generations 2–6: does G_D's +20 repeat? (registered 11-29, not launched)

Bank: `~/chess-artifacts/operations/rl-precooldown-gen2/` (new, prefix `PG/`). Read only: the pre-cooldown bank
(`D_baked.pt`, arm D's train dir, D's fit, the Stage 1 reads), the value follow-up's `common23/`, deep/fast phase A's
`collect_C` manifest and phase B's `stage2_flags.sh`, `sl_base.pt`. Pin `d08b03adb`, interpreter
`~/projects/chess/.venv/bin/python`.

## Why

The owner (2026-11-29 evening): "you shouldnt expect it to catch up just with one generation. if we can gain 20 elo a gen
that is already plenty. if we can do that 10x we gain 200 elo". And later: "i think maybe soon you should try a 2nd
generation of the one that gained +20 and see if you can repeat gains and if so just keep doibng it?"

**What gained +20.** The [pre-cooldown record](2026-11-27-rl-precooldown-start.md#stage-1-verdict-read-2026-11-28)
trained the mid-cooldown SL checkpoint M (step 475,738; −44.6 [−60.2, −28.9] vs the SL base at 64 sims) for one
generation on deep/fast phase B's banked `pool_C` rows:
- G_D (the floor rate) read **+23.34 [+14.02, +32.67]** over M at 64 sims, 3,200 games per arm
  (`PC/stage1/banked/contrast_rateP_looks1.json` [`7765cf99`]);
- G_C (M's own rate) read +18.78 [+9.52, +28.05].

The registered gate compared the two rates (C − D) and failed, so the record stopped. That gate asked which rate was
better. It did not ask whether the gain **repeats**, which is what the owner's arithmetic needs. Nothing in the bank
tests it.

**Two explanations predict different second generations.**
1. *The gain is learning from RL games at this rate.* Then generation 2 gains about as much again.
2. *The gain is the net finishing its cooldown.* M was saved at 1.4844e-4 / 7.422e-6 (group 0 / groups 1–3). G_D
   trained at 6e-5 / 3e-6, the rate the SL run itself ended at. The rest of the SL run (more SL rows plus the rest of
   the cooldown) took M to the SL base, about +45 at 64 sims. A drop in learning rate can buy strength once. Every
   generation after G_D runs at the same rate as its parent, so this explanation predicts a much smaller generation 2.

**The lineage has one precedent, and it is not encouraging.** From the SL base at the same floor recipe, kC gained
+5.08 [+0.48, +9.67] in one generation, and the next stock generation (phase B's C) lost −5.81 [−10.07, −1.55] to kC
([deep/fast record](2026-11-26-rl-deep-fast-root-allocation.md)). That chain started from a fully cooled net.

## Hypothesis and what would falsify it

**H.** The +20 is learning from RL games at G_D's rate. If so, a second generation from G_D, with the same recipe on
fresh self-play, gains about +20 over G_D, and the gain keeps repeating.
- **Falsified at generation 2** if G2 vs G_D has a 95 % upper bound below +10 ("does not repeat").
- **Supported** if two consecutive generations pass the bar below ("repeats").

The owner's follow-up turns this into a bounded chain: if a generation passes, run the next one, up to five new
generations (k = 2 … 6).

## Design

### The parent, and why the chain starts from a re-bake of G_D

**G1 means G_D throughout** (generation 1 of this chain). Its baked file `PC/stage1/banked/D_baked.pt` [`8a6e578a`]
cannot be the trainer's init as it stands:
- it was baked from the step-5,174 snapshot, which carries `model` and `arch` only (read without torch);
- every generation's flags include `--optimizer-hparams-source init-checkpoint`, and the pin's
  `resolve_optimizer_hparams` refuses an init without the trainer's 4-group Aurora optimizer
  (`chess_anti_engine/simple_rl/learn.py`, "optimizer param groups are not the Trainer's Aurora layout").

**The fix: `parent0`, a CPU re-bake.** It bakes arm D's train `model.pt` (which keeps the optimizer) with D's own fit
(`PC/stage1/banked/fits/recal_D.json` [`0d360f18`]: T 0.7131, b −0.2414) into `run/G1_baked.pt`. It then holds
(`HOLD_PARENT`) unless:
- its net is **bit-identical** to `D_baked.pt` (`same_weights_pg.py`: same keys, dtype, shape, stride and bytes for every
  model tensor, and the same `arch`);
- its saved optimizer is the 4-group layout with group 2 at 3e-6 and group 0 / group 2 within 1e-6 of 20.

**Checked on the real files today (stdlib, no torch):**
- arm D's step-5,174 snapshot and its train `model.pt` are bit-identical nets (494 keys);
- `D_baked.pt` differs from that `model.pt` in exactly the two baked tensors (`value_wdl.net.2.weight` and `.bias`);
- as a control, `C_baked.pt` differs from `D_baked.pt` in 453 keys.

So a bake of `model.pt` with D's T and b must give D_baked's net; `parent0` checks this at run time.

**The init's other optimizer fields equal M's.** G_D took its hyperparameters from M; generation 2 takes them from
G1_baked (arm D's saved optimizer). Read from both checkpoints without torch: every non-lr field of the four groups is
equal (Aurora knobs, betas, eps, weight decay 1e-4, nesterov, polar settings), both carry 479 parameter names, and the
clip mode resolves to `zclip` for both (M stores no `grad_clip_mode` and has a `zclip` dict; arm D stores `zclip`).

### One generation k (k = 2 … 6)

1. **Collect** (`collect_<k>`, GPU). Fresh self-play from generation k−1's baked net, with deep/fast phase A's
   `collect_C` flags: stock 64 sims, topk 16, full-prob 1.0, 27,955 games, `--max-plies 450`. Only the seed changes:
   2026120100 + k. These are G3's collect settings. A relaunch resumes at game granularity without survivorship bias
   (#1444's journal and forced-prefix replay; evidence log I31).
2. **Collect check** (`ckcollect_<k>`). It holds unless all of these hold:
   - every setting value equals `collect_C`'s except the seed (values only; no run-dir path is a setting);
   - the actor is the parent (sha256);
   - 27,955 games, the stock rescaled target, no buffer-full flush;
   - unresolved or capped games ≤ 0.25 %;
   - rows ≤ 3.0M. That is about 5 % above the largest pool trained at this pin (G3's 2,846,291); G_D's pool had
     2,785,627.
3. **Plan** (`plan_<k>`). The pin's planner with `--precheck` on the collect gives U and the snapshots (U + 1)/2 and U,
   phase B's rule (G_D's were 2,587 and 5,174).
4. **Smoke, train, take-effect checks, fits, gate, bake** (detailed below).
5. **Reads** (detailed below), then `decide_<k>`.

### The training recipe is G_D's, and "the same rate" means flat at the floor

G_D's realised record (`PC/stage1/banked/arm_D/gen_0001/train/metrics.json` [`b58bcca9`] and its manifest
[`a05cd1b4`]):
- `--lr 3e-6 --lr-floor 3e-6 --lr-schedule flat --matrix-lr-multiplier 20` (explicit), so base lrs
  [6e-5, 3e-6, 3e-6, 3e-6];
- the pin's flat schedule is `CosineAnnealingWarmRestarts` with T_0 = 1e9. Over 5,174 updates group 0 moved from 6e-5
  to 5.99999999962e-5, and groups 1–3 stayed at 3e-6 exactly;
- fresh Aurora moments (`--optimizer-state fresh --init-optimizer-state fresh`), hyperparameters from the init
  checkpoint;
- value: the ZQ blend, outcome 0.5 and stored search WDL 0.5;
- policy: the stock rescaled target (no `--no-target-q-rescale`), target temperature 1.0;
- each row once (presentations 1), mirror 0.5, batch 512, phase B's `TRAIN` flags.

Every generation runs exactly these flags (`stage2_flags.sh`'s `TRAIN` and `ZQ`, then `--lr 3e-06 --lr-floor 3e-06
--matrix-lr-multiplier 20`). **Only the generation index changes,** together with the rows that come with it.

**Restart or continue?** For a flat schedule the two are the same thing. Each generation starts from fresh moments at
the same constant rate. This **is** the "restart from the same peak, each generation identical in rate" version. The
chain does not drift toward a lower rate, because nothing decays inside a generation.

**What G_D's generation consumed.** It was not a decay inside the generation. It was the one step from M's saved rate
(1.4844e-4 / 7.422e-6) down to 6e-5 / 3e-6, between M and generation 1.
- That step cannot be repeated at the floor: there is no lower registered rate.
- Running every generation at M's rate instead would repeat arm C's recipe (G_C, +18.78), not G_D's.
- So the rate drop is the one ingredient that does not recur. That is what lets this chain tell the two explanations
  apart.

**U per generation** is the pin's own plan on that generation's collect: each row once, as for G_D. G_D's U was phase
B's 5,174 on pool_C's 2,648,696 trainable rows; a 27,955-game collect gives about 5.2–5.4k.

### Take-effect and same-recipe checks

**`lrchk_<k>`: `lr_check_pg.py`** [`0360fc61`]. This is the fast-volume bank's `lr_check_fv.py`, flat branch, with two
changes forced by G_D's recipe: base lrs = [lr × 20, lr, lr, lr] from the explicit multiplier, and the reference run
is G_D's own train dir. A miss writes `HOLD_LR_G<k>`. It checks:
- the settings: flat, lr = floor = 3e-6, multiplier 20, both optimizer states fresh, hyperparameters from the init, and
  the init file is the parent (sha256);
- realised updates = the plan;
- the scheduler record: `CosineAnnealingWarmRestarts`, T_0 1e9, eta_min 3e-6;
- the realised lrs against the closed form at update U − 1, in three places: the summary, the half-way snapshot, and the
  saved optimizer in `model.pt` (relative 1e-12);
- non-lr optimizer fields and the realised value mix equal G_D's.

**The divergence kill rule** (`HOLD_DIVERGE_G<k>`) fires if a loss or held-out metric is non-finite, or if held-out
policy CE or value NLL ends more than 0.0100 above its start. That is the LR re-raise record's margin. G_D itself went
from 1.0487 to 0.8882 (policy CE) and from 0.7744 to 0.7120 (value NLL).

**Verified on real trainer output (CPU, stdlib):**
- G_D's own train dir passes every check (`PG/prelaunch/lrchk_pg_on_D.json` [`ddda9146`]);
- with phase B's arm_C as the reference instead, it passes too, so the non-lr fields of the two runs are equal;
- the real mutant: **arm C's train dir** (M's rate, recorded honestly) **fails six checks**: settings, base lrs,
  scheduler, end, saved optimizer and mid snapshot (`PG/prelaunch/lrchk_pg_on_C_mutant.json` [`7e97ced6`]).

**`same_<k>`** (inline, `HOLD_TRAIN_CHECK`). The generation's train settings equal G_D's in every key except the seed
and the snapshot plan. The hyperparameter record's source path and the init's saved group-0 / group-2 ratio are
dropped, because the explicit multiplier overrides the ratio. It also checks:
- the arm read **this** collect (reference sha256), with identical collect settings;
- the actor, generation 0 and the init are all the parent;
- the stock target, the ZQ blend and the explicit multiplier;
- presented rows = the plan's trainable rows, each exactly once.

### Recalibration and its gate

- **The fit** (`fits_<k>`, lib23's `fits`): `fit_value_recal.py` with **reference = the parent**, on this generation's
  own collect hold-out (5 %). It fits both snapshots and the final model. This is the procedure every on-policy
  generation of the lineage used. G_D itself was fitted against M on pool_C's hold-out.
- **The gate** (`bounds_<k>`, `PG/recal_bounds_fv.py` [`8ce97864`], an unchanged copy of the fast-volume bank's file) is
  anchored on **the parent's own fit**: D's `recal_D.json` for k = 2, and `run/fits_G<k−1>/recal_final.json` after.
  - R1: every fit inside ln T ∈ [min(2a, −a), max(2a, −a)] and b ∈ [min(2c, −c), max(2c, −c)], where a = ln T and c = b
    of the anchor. For k = 2 that box is T ∈ [0.5085, 1.4023] and b ∈ [−0.4827, +0.2414].
  - R2: final vs half-way within 0.10 in ln T and in b (flat, scale 1).
  - A miss writes `HOLD_RECAL_G<k>` with all fits banked; the generation is not baked or played.
- **Bake** (`bake_G<k>`, lib23's `bake_arm`, the train `model.pt` with the final fit).

### Reads and the continue rule

Every read is at 64 sims, played seat-balanced by lib23's `run_v3_match.sh` on `eval.pgn` (16 opening plies, max
plies 600, `--on-max-plies draw`; a seat whose max-plies draws exceed 0.25 % holds). Each read is paired by opening,
with opening-clustered 95 % intervals (`PG/contrast_pg.py` [`caa81226`]: the gen-3 bank's `contrast_g3.py` with `--arm`
and this rule; the estimator helpers are the pinned `contrast_v2.py`, unchanged).

| Read | Games | Seeds |
|---|---:|---|
| **G\<k\> vs its parent** (decides) | 9,600: look 1 (1,600 per seat) + look 2 (3,200 per seat); one extension, look 3 (+3,200 per seat), to 16,000 | 2026120000 + 10k + 1 / 2 / 3 |
| **G\<k\> vs the SL base** (reported; the cumulative curve) | 4,800 (2,400 per seat) | 2026120001 for every generation, G1 included |

**Per-generation rule** (THR = +10; E is G\<k\>'s seat-balanced excess over its parent):
- at 9,600 games:
  - E ≥ +10 and LB > 0: **passes**;
  - UB < +10: **does not repeat**, and the chain stops;
  - otherwise: extend once, to 16,000 games;
- at 16,000 games:
  - passes as above;
  - UB < +10: does not repeat;
  - otherwise: **ambiguous; quote the interval**, and the chain stops.

**The chain continues** to generation k + 1 only if generation k passes and k < 6. It stops at the first generation that
does not pass, or after generation 6 (the cap: five new generations).

**The verdict** (`rule_pg.py final` [`19479715`]):
- the per-generation table: E vs the parent with its interval, games and label, and E vs the SL base with its interval;
- the cumulative gain vs the SL base at the last completed generation;
- the label:
  - **"repeats"** needs at least two consecutive passing generations. The chain stops at the first non-pass, so this
    means generations 2 and 3 both passed;
  - one pass gives "repeated once, not twice";
  - none gives generation 2's own label ("does not repeat" or "ambiguous").

G_D's 3,200-game read is the reason for the chain; it is not counted as a pass.

**Operating characteristics** (`PG/oc_pg.py` [`ad563969`], `PG/prelaunch/oc_pg.txt` [`7c46061b`]). They are computed, not
simulated, from G_D's own banked standard error (4.757 Elo at 3,200 games), scaled by √(games). That gives SE 2.75 at
9,600 games, 2.13 at 16,000 and 3.88 for the 4,800-game SL read. G3's real 9,600-game read had SE 2.63, so the model is
slightly conservative. LB > 0 never binds, since at 9,600 games it needs only E > 5.4.

| True gain per generation | P(pass, continue) | P(does not repeat) | P(ambiguous) | P(extension played) |
|---:|---:|---:|---:|---:|
| 0 | 0.00014 | 0.9974 | 0.0025 | 0.046 |
| +5 | 0.038 | 0.685 | 0.278 | 0.52 |
| +8 | 0.283 | 0.190 | 0.527 | 0.66 |
| +10 | 0.609 | 0.040 | 0.351 | 0.48 |
| +12 | 0.876 | 0.005 | 0.119 | 0.23 |
| +15 | 0.994 | 0.0001 | 0.006 | 0.03 |
| **+20** | **0.999999** | 0 | 0 | 0.0001 |

- **On noise alone** (true 0 every generation):
  - P(generation 3 is played) = 1.4e-4;
  - P(a false "repeats") = 1.9e-8;
  - P(all five generations played) = 3.5e-16.
- **True +20 every generation:** "repeats" and all five generations, each with probability ≈ 1.
- **True +10 every generation:** P("repeats") = 0.37, and all five played 0.14.

**Why 9,600 and not 4,800.** At 4,800 games (SE 3.88), P(pass | 0) would be 0.005 and P(pass | +15) 0.90. At 9,600 they
are 1.4e-4 and 0.994. That costs 1 GPU-h more per generation, about 10 % of a generation. The extension adds 1.3 GPU-h
and only plays in the band where it is needed.

**Not played:** no 1-, 16- or 256-sim reads, and no read against M (the owner's "no other reads").

## Guards

- **Authorisation:** the bank's `PG_GO` (90); the `pg` release line in the bank's `GPU_RELEASED_BY_OPERATOR`.
- **The guard** (`PG/gpu_guard_pg.sh` [`e17b8bd9`]): `gpu_guard_fv.sh` with stage `pg` and this bank. Before the launcher
  starts it checks GPU memory against the operator's idle baseline, utilisation < 10 % and the process scan. It takes
  this bank's lock and the read-only locks of the deep/fast, value follow-up, no-rescale, pre-cooldown, gen-3,
  wide-window and LR re-raise banks. It also takes the fast-volume bank's lock read-only when that file exists (that
  bank has never launched; this guard never creates a file in another bank).
  - It re-guards before every collect, smoke, train, fits, bake and seat.
- **Pins** (92 / 93): `SHA256SUMS` and every file it lists, the guard, `SHA256SUMS.step23` and its files,
  `stage2_flags.sh`, collect_C's manifest, `sl_base.pt`, `D_baked.pt`, arm D's `model.pt` / `manifest.json` /
  `metrics.json`, `recal_D.json`, and `fit_value_recal.py` at the pin. The pin worktree must be at the pin and clean
  (97 / 96).
- **CUDA, test variables and recorded inputs:** `CUDA_VISIBLE_DEVICES` empty refuses (94); `VF_PY` and
  `VF_TEST_MEMINFO` outside the harness refuse (82); `run/inputs.txt` is written once and any change refuses (84).
- **Stops:** `HOLD_*`, `run/STOP` or a drained collect's `STOP` refuses (81).
  - **`run/STAGE_STOP`** stops the launcher cleanly at the next stage boundary (exit 80). There are three boundaries per
    generation (collect, train, read), plus one before the parent and one before G1's read, so the owner can stop
    between any two generations.
  - **A relaunch never restarts a finished step or generation**: a step whose exit reads 0 is skipped, and a DONE seat
    is never replayed.
- **Host and disk:** the host RAM floor is 86 GiB before every smoke and train (89); at least 40 GiB must be free before
  every collect (88).
- **HOLDs** (81 on the next launch; the owner decides): `HOLD_PARENT`, `HOLD_COLLECT_G<k>`, `HOLD_PLAN`, `HOLD_MEM`,
  `HOLD_LR_G<k>`, `HOLD_DIVERGE_G<k>`, `HOLD_TRAIN_CHECK`, `HOLD_RECAL_G<k>`, `HOLD_MAXPLIES`, stale or partial seats
  (86 / 87).

## Confounds (named)

1. **Off-policy G_D vs on-policy generations.** G_D trained on kC's banked rows: kC is a stronger actor (+8.52 vs the SL
   base, while G_D sits at roughly −21 by addition). Generations 2 and later train on their own games. So "does not
   repeat" has two readings, "the cooldown finished" and "own games teach less than kC's games", and this chain cannot
   separate them. A repeat would show that on-policy games from this line teach at least as well.
2. **Selection.** The chain exists because G_D read high (+23.34, interval [+14.0, +32.7]), so G_D's true gain may be
   lower. Each generation's read is fresh and does not share that selection. The pass bar is +10, not +20, partly for
   this reason.
3. **Recalibration reference and rows.** G_D was fitted against M on pool_C's hold-out; generations 2 and later against
   their parent on their own collect's hold-out.
4. **Seeds.** There is one training seed and one collect seed per generation, and one match seed per look. The
   extension's α inflation is included in the operating characteristics above.
5. **The SL reads share openings across generations, by design.** The cumulative curve's points are therefore
   correlated. A difference between two SL reads is not a substitute for the vs-parent read.
6. **The search config is frozen** (collect and arena), so no regret or PID mechanism is involved.

## Recovery and stop

- **Stop:** `kill -TERM $(cat run/pg.pid)` stops now. `touch run/STAGE_STOP` stops at the next stage boundary. Every HOLD
  stops, and the owner decides.
- **Reading a partial chain:** after any stop, `rule_pg.py final run/verdict.json run` reads the completed generations.
  It adds "stopped by a HOLD after generation L" when a HOLD file is present.
- **Nothing is deployed.** The launcher writes only under this bank. It reads every other bank read-only and never
  touches the live checkout or its GPU lock.
- **A relaunch** resumes at the failed step. A collect resumes at game granularity, and finished generations are never
  re-run.

## Budget and timeline

Measured bases, from G3's markers at the same pin:
- stock-64 collect of 27,955 games: 5 h 23 min (18,786 active seconds, 5,357 games/h);
- smoke 6.7 min, train 35.8 min (2.85M rows, 5,286 updates), three fits 16.7 min, bake 2.9 min;
- matches 4,718 and 4,855 games/h at 64 sims; the 4,800-game SL read took 57.5 min.

| Item | GPU-h | Cap |
|---|---:|---:|
| `parent0` (CPU bake) and G1 vs SL (4,800) | 1.05 | 1.1 |
| **One generation:** collect | 5.4 | 6.0 |
| smoke, train, fits, bake (CPU checks ≈ 0.05 with the GPU idle) | 1.05 | 1.2 |
| vs parent, 9,600 | 2.0 | 2.1 |
| vs SL, 4,800 | 1.0 | 1.05 |
| **One generation, total** | **9.5** | **10.4** |
| Extension (+6,400), only in the band | +1.3 | +1.4 |

| Branch | GPU-h | Worst case with extensions |
|---|---:|---:|
| **Stops at G2** ("does not repeat") | **10.6** | 11.9 |
| Stops at G3 (repeated once) | 20.1 | 22.7 |
| **Cap: five generations pass** | **48.6** | 55.3 |

Expected cost on noise alone (true 0): about 10.7 GPU-h. With a true +20 every generation: 48.6 GPU-h, about two days.

**Disk.** About 9.2 GB per generation (the collect about 7.4 GB and the arm dir about 1.8 GB, from G3), so about 46 GB
at the cap. 93 GB is free on the shared disk today, and the 40 GiB floor before each collect fails closed.

**Timeline from launch L** (after the LR re-raise run ends, about 08:30 EST 11-30, and the operator releases the GPU):

| Time | Event |
|---|---|
| L + 1 h | G1 vs SL read: the cumulative curve's first point |
| L + 6.5 h | G2 collected |
| L + 7.6 h | G2 baked |
| **L + 10.6 h** | **G2's reads and the first answer: does it repeat?** |
| L + 20 h | G3 decided (a "repeats" verdict is possible from here) |
| L + 48.6 h | G6 decided (the cap) |

## Bank and launcher

`~/chess-artifacts/operations/rl-precooldown-gen2/`, launcher `launch_pg.sh`, sha256
`4a70a655f3c9e42dcdbd2ac73d4d459fafa532628e386558079fc999b7b9038b`:

| File | sha256 | Role |
|---|---|---|
| `PG/launch_pg.sh` | `4a70a655` | the launcher (adapted from `launch_g3.sh` and `launch_fv.sh`: collect, train, recal, reads; a generation loop) |
| `PG/SHA256SUMS` | `3f79ae69` | lists the nine files below; pinned in the launcher |
| `PG/same_weights_pg.py` | `330bd0ad` | bit-identity of two checkpoints' nets, without torch (`parent0`) |
| `PG/lr_check_pg.py` | `0360fc61` | the take-effect check (flat, explicit multiplier, reference G_D) and the divergence rule |
| `PG/recal_bounds_fv.py` | `8ce97864` | the recal gate anchored on the parent's fit (an unchanged copy) |
| `PG/contrast_pg.py` | `caa81226` | `contrast_g3.py` with `--arm` and the chain's rule |
| `PG/rule_pg.py` | `19479715` | the continue decision and the verdict |
| `PG/oc_pg.py` | `ad563969` | the operating characteristics |
| `PG/saved_lr.py` | `87995aef` | an unchanged copy |
| `PG/gpu_guard_pg.sh` | `e17b8bd9` | `gpu_guard_fv.sh` with stage `pg`, this bank, and the fast-volume lock read only |
| `PG/gpu_scan.sh` | `d1aee351` | an unchanged copy |

**Pinned read-only inputs:**
- `D_baked.pt` `8a6e578a…`, arm D's `model.pt` `dbaa852a…`, `manifest.json` `a05cd1b4…`, `metrics.json` `b58bcca9…`,
  `recal_D.json` `0d360f18…`;
- `sl_base.pt` `a39f900c…`, `SHA256SUMS.step23` `9f7cc7b2…`, `stage2_flags.sh` `043b4810…`, collect_C's manifest
  `6b602719…`, and `fit_value_recal.py` `37e27420…` at the pin.

**Checked against the real banks:** a scratch copy of this bank with `PG_GO` and no release file passes every real pin,
then stops at the guard (exit 8, no release line), with nothing run (`PG/prelaunch/real_pin_probe.txt` [`92ffb7f2`]).

**Launch** (after the LR re-raise run has ended):
1. `echo go > ~/chess-artifacts/operations/rl-precooldown-gen2/PG_GO`.
2. Add `pg idle_mib=<MiB> <ISO time>` to that bank's `GPU_RELEASED_BY_OPERATOR`.
3. `cd ~/chess-artifacts/operations/rl-precooldown-gen2 && mkdir -p run && setsid nohup ./launch_pg.sh > run/pg.log 2>&1 &`.

### Harness (fake HOME, no torch, no GPU)

`PG/test/harness_pg.sh` [`03a5e3d1`] with `PG/test/fake_pg.py` [`a5f9cc66`]: **PASS=30 WRONG=0**
(`PG/test/harness_pg.out` [`af1cfd57`]).
- **What runs for real:** every stdlib tool of this bank, `contrast_v2.py`, `seat_state_v.py`, and every inline check
  (`parent0`, `ckcollect`, `same`, the smoke check).
- **What the fakes stand in for:** the collect, trainer, planner, smoke, fits, bake and arena. They are built on the
  gen-3 harness's fakes. The fake trainer uses **G_D's real train manifest and metrics as templates**. It models the
  pin's flat schedule with the position rule and the explicit multiplier.
- **Stated differences in the copy:** a stub guard; re-stamped `SUMS_SHA` / `GUARD_SHA`; and `DB_SHA` / `DM_SHA`
  re-stamped to fake G_D files (plain-python zips; the real files' bit-identity was checked above).

Covered:
- **refusals:** 90, 94, 93 (a tampered tool), 92 (a `D_baked.pt` that is not the pinned file), and 81 (a HOLD; a drained
  collect's `STOP`);
- **`STAGE_STOP`:** before launch, exit 80 with nothing baked;
- **`HOLD_PARENT`:** a re-bake that is not D_baked's net;
- **the clean `parent0`:** bit-identical, with saved lrs at ratio 20;
- **G1 vs SL:** read first, on seed 2026120001 at 2,400 per seat;
- **resume:** an interrupted G2 collect resumes with the identical command, and `parent0` and the G1 read are not rerun;
- **`ckcollect`:** the actor is G1_baked, with collect_C's settings except the seed;
- **the take-effect mutant:** a trainer that records 3e-6 but runs G_C's 7.422e-6 gives `HOLD_LR_G2`;
- **rows bound:** a 3.1M-row collect gives `HOLD_COLLECT_G2`;
- **divergence:** `HOLD_DIVERGE_G2`;
- **"does not repeat" at G2:** the chain stops; checked G_D's flags, `same`, and the recal box anchored on D's fit;
- **the extension:** look 2 says extend, look 3 is played, 16,000 games read ambiguous, and the chain stops;
- **parent-anchored recal:** G3's b −0.60 holds on G2's box;
- **the full chain** (every generation +27.8 nominal over its parent):
  - a `STAGE_STOP` arriving during G2's last seat lets G2 finish, then exits 80 before G3's collect;
  - the relaunch does not restart G2, then runs G3 … G6 and stops at the cap;
  - verdict "repeats" with 5 passes, cumulative = G6 vs SL;
  - each generation's actor, init, recal reference and opponent is the previous baked net;
  - the fits use the parent on that generation's own collect, and each gate is anchored on the parent's fit;
  - read seeds and sizes as registered, every seat drawn at max plies, 64 sims only;
- **relaunch after `PG_DONE`:** it does nothing.

### Not verified without the GPU (stated plainly)

- **The pin's trainer accepting G1_baked.pt as init** with `--optimizer-hparams-source init-checkpoint`. Its optimizer
  fields were read equal to M's, but `resolve_optimizer_hparams` and `check_built_split` import torch. The smoke
  (`smoke_G2`) runs them first, so a refusal holds within minutes.
- **The re-bake's bit-identity** is checked at run time (`HOLD_PARENT`). It was shown only by reading: snapshot equals
  `model.pt`, and the bake is deterministic.
- **The real trainer's settings equalling G_D's** (`same_<k>`). The fakes use G_D's settings as templates, so the
  harness cannot show that a real fresh run's settings dict matches key for key. A mismatch holds (`HOLD_TRAIN_CHECK`)
  and costs the training step.
- **A fresh collect from G_D:** throughput, rows, decisive share and unresolved games. These are projected from G3's
  collect; a breach holds.
- **GPU memory** (the smoke measures it) and host RAM at about 2.8M rows (under the 86 GiB floor, as for G_D and G3).
- **Whether each generation passes its recal gate.** A hold stops the chain, and the owner decides.

## Also in this PR: the fast-volume record's revision 1

The non-author review of #1570 ([comment](https://github.com/jjoshua2/DeepFin/pull/1570#issuecomment-7265953909))
approved it with four notes; three of them were owed. They are folded into
[the fast-volume record](2026-11-29-rl-fast-volume-proof.md) as revision 1:
- **Note 1:** the LR rule now also needs E > 0. `FV/lr_arm_fv.py` [`d8f1d08a`] changed, so `FV/SHA256SUMS` is
  `44354787` and the launcher `FV/launch_fv.sh` [`f2d534c9`] is
  `f2d534c918ea846ac2bcf59803bac23da93d69bdff0c90072344056a3f39dbd9` (was `8fd772a6…`; only its `SUMS_SHA` line
  changed).
  - Its harness gains the case, at **PASS=35 WRONG=0** (`FV/test/harness_fv.out` [`2d433084`]).
  - The mutant was run: the registration's rule refuses `arm=floor` on that input, so the check fails.
  - A scratch copy of the revised fast-volume launcher still passes every real pin and stops at 91, because the LR run
    is unfinished.
- **Note 2:** the A3 branch spends about 21 GPU-h when SUCCESS is impossible, and the record says why it still runs
  (it measures stacking).
- **Note 4:** the shared-seed near-miss figure, about 0.6 %.
- **The start point:** one sentence states that the fast-volume start point (the SL base with the LR arm, or the
  pre-cooldown line) will be fixed by an amendment after this chain and the LR verdict are read.
