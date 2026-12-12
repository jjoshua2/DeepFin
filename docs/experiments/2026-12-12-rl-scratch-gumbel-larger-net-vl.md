# 2026-12-12: RL — run VL: a larger net (s384x10) brought up by off-policy replay, and a learning-rate arm (VH), at equal registered cost beside the main line M, generations 80–115 (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and queues the
driver behind run VI ([record](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)); the driver refuses to start
until VI has finished with a sealed decision, and while any other bank stage or driver is running.

**What this decides.**

1. **VL − M:** whether the main line continues as a larger net. VL is `s384x10` (28,059,661 parameters, 1.75× the
   main line's `s256x8`), brought up from random init by replaying arm VA's own generations 48–79 off-policy
   (`simple_rl_loop.py replay`, PR #1943), then trained in the loop with the main line's recipe for as many
   generations as fit the main line's 36-generation registered cost.
2. **VH − M:** whether the main line's learning rate halves (`--lr 5e-4`, the value head staying at ×0.25 of it), from
   M's generation 79, 36 generations.
3. **The main line M** itself advances 36 generations (80–115) whatever the arms read, with resign adopted.

**Why this run exists.** Three recipe arms in a row read NOT RESOLVED (arm VF, depth at equal cost, arm VFE), while
the main line kept improving (VA67 − VA60 +16.6 / +39.0 through Stockfish). Two directions that could plausibly move
the line by more than a recipe tweak are still untested in the scratch loop: capacity (the line has been `s256x8`
since arm K) and the learning rate (flat 1e-3 since VA; the owner's 2026-12-07 direction was "no permanent LR drop
yet", so here it is an arm, not a change to the main line). Replay is what makes a capacity arm affordable: without
it a new net restarts the from-scratch curve.

## Departures from, and disagreements with, the coordinator's brief

Each is also in the hand-back. None changes a registered decision silently.

1. **Stage 0's measurement design.** The brief's benchmark is "collect throughput and train speed … plus peak GPU
   memory". At the loop pin a capped collect drops capped games' rows and a `run` phase then has nothing to train on (a
   CPU stub failed exactly so), so:
   - **collect** is the `collect` subcommand (1,536 games, the loop's 6 × 128 shape, 100 / 16 sims, share 0.25,
     `--max-plies 64`, no resign). Simulations are counted as `games × mean_plies_after_book × 37` (37 = the expected
     simulations of a searched ply, 0.25 × 100 + 0.75 × 16), because `mean_plies_after_book` includes capped games
     while `policy_rows` does not (CPU stub at the pin: 12 of 16 capped games, `mean_plies_after_book` 35.6);
   - **train** is a one-source `replay` of VA79's collect (one window, ≈ 160 updates at batch 512, arm VA's flags, AMP)
     at the replay pin — the code path that trains the bring-up, and the same trainer the loop uses.
   - Expected about 8–12 GPU-minutes; the brief's "≤ 10" may be exceeded by two minutes of process start-up.
2. **The absolute control band** [32,000, 40,000] simulations / s applies to a 1,536-game capped collect, not to a
   3,840-game uncapped one; a capped collect keeps every slot busy (no tail), so its rate may sit above VA's realised
   35,065 median. If M79's benchmark rate lands above 40,000 the stage retries forever (exit 1 each time); the
   coordinator should then widen the band by amendment. The ratio ρ = rate_L / rate_M, which is all the cost model
   uses, is unaffected by the shape.
3. **The cost model uses each generation's realised updates** (`sims / R / 60 + 1.19 + updates × m / 60`), not a fixed
   329 updates. The brief's `c0_L = 1.19 + 329 / u_L` assumes VW's 329 updates; an exact-once line runs ≈ 250–330
   updates a generation. Basis (re-derived by `va_vl_rule.py basis` from VA 51–60's sealed timeline and manifests):
   c0 1.951 min, train wall 455.9 s / 3,209 updates = 0.1421 s / update, fixed 1.191 min. For `s384x10`
   `m_L = 0.1421 × u_M / u_L` (stage 0's two train rates). The constants are #1919's (R = 35,500).
4. **VL's bring-up charge** = the replay's own measured wall (`replay_manifest.json` `totals.wall_seconds`) in minutes,
   charged once to VL before its first loop generation. The brief said "measured wall time × the same basis"; the wall
   is already in minutes of the same GPU, so no further factor is applied. The count-model alternative
   (`updates × m_L`) is reported beside it.
5. **VL's K walk.** M and VH stop at 36 generations. VL keeps being scheduled by least cumulative cost; once M has
   finished, VL trains generation n+1 only while `|cum_n + cost_n − T| < |cum_n − T|` (T = M's 36-generation cost,
   cost_n = VL's last generation's cost as the predictor). K = the trained VL generation whose cumulative cost is
   nearest T (ties to the earlier), sealed in `k.json`, re-derived before the rule. K < 4 → VL UNREAD. Cap 60.
6. **The resigned-share validity band is [0.15, 0.90]**, wider than VG's realised 0.590–0.628, because a much stronger or
   weaker `s384x10` changes how often −0.9 is reached; the check is "resign took effect", not "resign behaves like VG".
   The played-out share of triggered games must lie in [0.06, 0.14] (registered 0.1).
7. **M's false-resign stop is exit 13** (the run stops): the main line cannot stop alone while the arms read against it.
   VH's or VL's stop ends that line only; its word is STOPPED (false resign).
8. **Disk: the start check will probably refuse today.** The rest of the run needs about 99.5 GiB at the first start
   (table under Cost; the replay's per-window checkpoints dominate: 32 × 0.75–0.9 GiB for `s384x10` by the replay's own
   documentation, 32 × 0.33 GiB for `s256x8`). The bank filesystem shows about 112 GiB free now and VI will use about
   19 GiB. The coordinator decides (free space, or an amendment that deletes each replay's per-window checkpoints after
   its validation — not done here: irreversible, not registered).
9. **Gate reference.** The brief's gate is VL0 − VA79. If VI's decision names VE79 or VW79 the gate still reads against
   VA79 (VI's sealed VA79 cells on generation 79's block), as written. FL0 − VA79 is the like-for-like replay control.

## Lines and settings

| Line | Run dir | Net | Generations | Recipe |
|---|---|---|---|---|
| M | the run VI's decision names: `run_VA`, `run_VE` or `run_VW` | `s256x8` | 80–115 | that line's VI recipe byte for byte (the VI launcher's strings) + resign |
| VH | `run_VH` (lean copy of M's run at 79, `prepare_run_VL.sh`) | `s256x8` | 80–115 | M's + `--lr 5e-4 --reapply-optimizer-hparams` |
| VL | `run_VL` (generation 0 = the replay's raw `model.pt` + optimizer) | `s384x10` | 1…K (≤ 60) | M's + `--init-checkpoint <replay>/model.pt --init-optimizer-state checkpoint --warmup-steps 0` |
| FL | `run_VLnext/bringup/FL` | `s256x8` | — | the replay only (gate cells) |

**VI's decision, read mechanically.** At its first start the driver requires, in order: the line `VI: finished: …` in
`arms.log`; `run_VInext/rule.json` parses; `main_line_next` ∈ {VA79, VE79, VW79}; it follows from VI's own words by VI's
registered consequence (no arm HELPS / ADOPT → VA79; else the larger mean-of-depths estimate); and
`va_vi_rule.decide` re-derives the same `rule.json` from VI's sealed cells. Any failure → **exit 9** (not retryable).
`start.json` pins the decision, M79's and VA79's seals and `rule.json`'s sha256 across restarts.

**Resign** (every line, every generation): `--resign-threshold -0.9 --resign-consecutive 1 --resign-min-ply 0
--resign-playthrough 0.1 --resign-false-max 0.05`, arm VG's string. The fifteen Stockfish-opponent keys the loop pin
added stay at their off values (the values every VI collect ran at). Resign enters M's `run_config.json` as one recorded
change at generation 80; VH's one change is `{lr 0.001 → 0.0005, reapply_optimizer_hparams False → True,
resign_threshold None → −0.9}`; `run_VL` is pinned at its first launch with no change.

**The replay** (`replay` subcommand, pin `fbf5a64db`): sources = `run_VA/loop/gen_0048 … gen_0079/collect` in that
order (window k = sources k−1 and k), arm VA's train flags exactly (`--presentations 2 --batch-size 512 --optimizer
nadamw --lr 1e-3 --lr-schedule flat --warmup-steps 500 --warmup-start 0 … --snapshot-updates 125 --value-head-lr-mult
0.25 --weight-average tail --weight-average-tail-start 0`), `--seed 2026120601`, `--model-config models/s384x10.json`
(VL) or `models/s256x8.json` (FL). The trainer step carries across windows, so the warmup happens once. The held-out
split is a hash of `game_id`, so windows 2–32 train exactly VA 49–79's realised updates. The out dir is refused if it
exists; a partial one (no `replay_manifest.json`) is moved aside by the launcher before a rerun.

### Pins (the loop pin is ONE pin for every loop generation)

| Role | sha | Worktree | Evidence |
|---|---|---|---|
| Loop (M, VH, VL; stage 0's collects) | `4acb64300` (main after #1908; arm VG's and VS10's pin) | `rl-scratch-gumbel-pin-vs10` (exists, clean, extensions built) | resign (A1 there with switches off; VG's 12 generations); VE's carried EMA and VW's window / with-replacement sampler (CPU stubs below); `--init-checkpoint` + `--init-optimizer-state checkpoint` accepting a checkpoint written by `fbf5a64db` (CPU stub below); VA67 (`5bc99931f`) vs VG62 (`4acb64300`) train settings identical, collect settings differ in exactly the 20 keys new at the pin |
| Replay (VL0, FL0; stage 0's trains) | `fbf5a64db` (main after #1943) | `rl-scratch-gumbel-pin-replay-fbf5a64` — **the coordinator creates it** (`git worktree add --detach … fbf5a64db`, then `scripts/build_production_extensions.py` with the production venv) | the subcommand's PR; CPU stub of the replay below (`realised_differs` empty) |
| Ladder (every cell) | `e1ee5c606` | `scratch-anchor-pin-e1ee5c606` | unchanged from VI; a CPU load test at the pin loaded the toy replay's `s384x10`-shaped average and VL's loop average |

VA, VG and VI's pins: VA and VI ran at `5bc99931f`; VG at `4acb64300`. **The readiness check verifies every pin
worktree before every stage**: HEAD at the pin, no tracked edits, at least one built `chess_anti_engine/**/*.so`.

**Cross-check of M's first generation (registered):** every generation of every line is compared with M79 (the VI
pin's record): train settings identical for M; differing only in `lr`, `reapply_optimizer_hparams` for VH and only in
`init_optimizer_state`, `warmup_steps` for VL; collect settings differing only in the keys new at the loop pin, each
present at its registered value (resign) or off value (Stockfish).

### The flags take effect on the production path (CPU stub at the pins)

Toy scale (`simple_rl_loop.py` at the pins on CPU: a 1-layer and a 2-layer toy net, 16 games, batch 32), each check
below run by the registered validity functions on the real manifests (`toy_validity.py`, `toy_validity.out`):

- **M-type continuation** (resign adopted at the first launch): collect diff against the previous generation = only
  `resign_threshold`; train settings identical; realised lr [1e-3, 1e-3], value-head final lr [2.5e-4, 2.5e-4].
- **VH:** realised `param_group_lr` [5e-4, 5e-4], value head [1.25e-4] × 2; at its first phase the restored optimizer's
  lr was **reapplied** (`optimizer_continue_check.reapplied` True, `peak_lr` / `lr_floor` 0.001 → 0.0005); without
  `--reapply-optimizer-hparams` the pin refuses after the collect (found on CPU; the launcher passes both).
- **VL:** the replay's raw checkpoint accepted; generation 0's output sha = the replay's `model.pt`; VL1's collect played
  that raw model; `optimizer_from_init_checkpoint.state_step_max` = the replay's total updates, lr set [1e-3, 1e-3],
  zclip state restored; `start_step` 0, warmup 0.
- **The replay:** `realised_differs` empty; window updates = the sources' own phases; first and last lr of every
  window = `1e-3 × min(1, step / warmup)`.
- **VE- and VW-kind continuations** (M = VE / VW) and VL under each recipe: all registered checks pass on the real
  manifests.
- **Negative controls on the real files:** the wrong architecture, sources out of order, a registered warmup of 50
  against a realised 60, VH registered at 1e-3 and another loop pin — each caught.

## Stage 0: the cost model (sealed before anything else)

Four parts, in order, each behind the PIN's GPU gate, with `nvidia-smi memory.used` polled every 0.5 s for the peak:
`M_collect` (M79's average), `L_collect` (random-init `s384x10`), `M_train` (`s256x8`), `L_train` (`s384x10`).
`va_vl_rule.py bench-seal` derives:

- `rate_X = games × mean_plies_after_book × 37 / active_seconds` (stats.json of each benchmark collect);
- `u_X = updates / trainer_wall_seconds` (the one replay window);
- `ρ = rate_L / rate_M`; `R_M = R_VH = 35,500`; `R_VL = 35,500 × ρ`; `m_M = m_VH = 0.1421`;
  `m_VL = 0.1421 × u_M / u_L` s / update.

M79's rate outside **[32,000, 40,000]** → every part moved aside (`*.outofband_<UTC>`), **exit 1** (retryable: the waiter
reruns stage 0). `s384x10` peak (collect or train) above **30,500 MiB** → **exit 13** (the net does not fit beside the
desktop; the coordinator decides). Otherwise `bench.json` is sealed; every later start re-derives and compares it
(disagreement → 12).

## The bring-ups and the gate

VL (`s384x10`) then FL (`s256x8`). After each, `replay-valid` (any failure → **exit 13**):

- the manifest present, schema `SIMPLE_RL_REPLAY_V1`, `off_policy_replay` true, run at `fbf5a64db`, clean;
- sources = run_VA generations 48–79 **in order**, each `manifest_sha256` equal to the file's sha256 now;
- presentations planned 2 (the last source 1), realised ≤ planned, held-out rows presented 0;
- every window's updates = planned; windows 2–32 = run_VA's own realised updates of generations 49–79;
- trainer steps contiguous from 0; the measured lr at every window's first and last update = `1e-3 × min(1, step / 500)`;
- value-head ratio 0.25, tail average over every update, snapshot [125] in every window;
- `realised_differs` empty; requested settings = VA79's train settings (seed 2026120601);
- architecture = `models/s384x10.json` (VL) / `models/s256x8.json` (FL);
- `model.pt` and `model_avg.pt` hash to their seals; totals = the sum over windows.

**The gate.** VL0 (the replay's `model_avg.pt`) and FL0 play VI's generation-79 block (chunks 6, 7, 14, 15 = ladder3
pairs 600–799 and 1400–1599) at VI's chosen rungs at both depths. VA79's cells are VI's sealed ones, re-checked, never
replayed. Point estimates of VL0 − VA79 (VI's paired estimator on 400 pairs):

- **BRING-UP SHORT** if VL0 − VA79 < −25 at **both** depths (a saturated-low VL0 counts as below): VL trains nothing;
  M and VH continue; VL's word is BRING-UP SHORT; the consequence reads VH alone.
- Otherwise PASS. Sealed in `gate.json`; re-derived and compared before the rule.
- Reported only: VL0 − FL0 (capacity at equal data) and FL0 − VA79 (what replay loses against the on-policy line).

## The equal-cost schedule

Before every training phase `va_vl_rule.py next` computes each line's cumulative registered cost from its sealed
generations: `sims / R_X / 60 + 1.19 + updates × m_X / 60` minutes, with
`sims = 100 × policy_rows + 16 × (games × mean_plies_after_book − policy_rows)` (#1919's count). VL's cumulative cost
starts at its bring-up charge. The line with the **least cumulative cost** among the open ones trains next; **ties M, VH,
VL**. M and VH close at 36 generations; VH closes early on its false-resign stop; VL is open only after a PASS gate and
closes at its false-resign stop, at 60, or at K (walk above). The bring-up of FL and every cell are charged to no line.

## Yardstick and the deciding cells

- **Cells:** each read line's **last four generations** (M and VH: 112–115; VL: K−3 … K) on VI's four stratified
  400-pair blocks — offset j = 0…3 plays VI's block of generation 76 + j (chunks (0, 1, 8, 9), (2, 3, 10, 11),
  (4, 5, 12, 13), (6, 7, 14, 15)) — at both depths. M79 plays all 16 chunks (reported reading; VI's cells reused where
  the rung is VI's).
- **Rung:** one per depth for every line, fixed by a never-reused **pilot**: each read line's final net plays chunks
  18–19 (pairs 1,800–1,999, never read by VI) starting at VI's chosen rung; the walk moves one rung stronger while the
  mean pilot score is above 0.5 and weaker while below, ending at a bracket or the ladder's end
  (e1600 … e2500, 4,096 nodes each). The chosen rung is the played one whose mean is nearest 0.5 (ties: the stronger).
  Sealed in `rungs.json` before any deciding cell; re-derived and compared before the rule. Band [0.25, 0.75] as VI.
- **Estimator:** VI's — mean over the four blocks of the per-block paired difference, SE = √(Σ SE²) / 4; the mean of
  depths paired across depths (`anchor_rule.lincomb` of the four cells per block), pooled the same way.

### Rule (pre-committed, mechanical)

The exact command (the driver runs it after the last deciding cell, the re-checks and the K / rung / gate re-derivations):

```
python -I va_vl_rule.py rule run_VLnext <bank>
```

**VL − M**, the first word that holds:

| Word | Condition |
|---|---|
| BRING-UP SHORT | the gate said so (VL trained nothing) |
| STOPPED (false resign) | VL's false-resign stop fired |
| UNREAD | K < 4, a block's cells missing, or a line outside [0.25, 0.75] at the chosen rung |
| HELPS | LB95 > 0 at both depths |
| ADOPT | mean-of-depths point > **+10** and neither depth's UB95 < 0 |
| HARM (at this horizon) | UB95 < 0 at either depth |
| NOT RESOLVED | otherwise |

**VH − M:** VI's arm words unchanged (`va_vi_rule.arm_word`): HELPS / ADOPT (mean-of-depths point > **+5**, neither
UB95 < 0) / HARM / NOT RESOLVED; STOPPED (false resign) if its stop fired.

**Consequence:** VL HELPS or ADOPT → the main line continues as the `s384x10` line from VL<K>. Otherwise VH HELPS or
ADOPT → from VH115 (lr 5e-4). Otherwise from M115 unchanged. Both qualify → VL; VH's setting is then re-tested on the
larger net (not assumed additive).

**Reported only:** M112–115 − M79 with VI's main-line words, **confounded by resign entering at generation 80**; every
contrast split by ladder3 half; VL − VH; the gate's two reported contrasts; stage 0's numbers; each line's registered
cost and pooled false-resign rate; the bring-up charge by both measures; GPU hours by stage from `arms.log`; every
generation's validity line.

The words at their boundaries (`va_vl_rule.py table`; VL's and VH's words from the same bounds):

__TABLE__

## Power (simulated with the rule as computed: `power_sim.py`)

Pair-only SE per depth: VI's 8.55 / 8.83 (four 400-pair blocks). Snapshot noise: τ_M = τ_VH = 10 (VI's TAU_REG),
τ_VL = 15 (registered: a larger net early in its loop life); a four-block contrast carries (τ_X² + τ_M²) / 4. κ = the
snapshot noise's correlation across depths (1 shared, 0 independent). 200,000 draws per row.

__POWER__

The ADOPT bar for VL (+10) is twice VH's (+5) because adopting VL changes the net, the cost of every later
generation and every later comparison: P(VL HELPS or ADOPT | true 0) = 0.13–0.18 against VH's 0.26–0.30.

## Validity: every generation of every line (consumer-side)

After every training phase `va_vl_rule.py valid LINE G` re-checks the line from its first generation; any failure
**stops the run, exit 13**, naming the line, the generation and the failed checks.

- **As VI / VG:** value head applied (mult 0.25, realised ratio 0.25 on every update), `realised_w_wdl` 0.25, the average
  sealed, pin clean (train and collect), collect shape (100 / 16 / 0.25 / 6 processes / 3,840 games / no fast value
  rows), SearchConfig, 3,840 games, every stored row a 100-sim policy row, full-ply share in [0.235, 0.265], the window
  generations and `window_rows`, the train restored g−1's raw model and the collect played g−1's average; M's recipe's
  sampling, average and snapshot (VA exact-once / tail; VE ema 0.996 carried with sealed-state shas and total updates;
  VW window 4 with replacement, 329 updates, no snapshot).
- **Resign took effect** (from the collect's own records): every resign key at its registered value; the stats.json
  resign record carries them with every game counted; `games.jsonl`'s resigned / triggered / played-out counts equal the
  record's; every resigned game is a loss for the side that triggered at value ≤ −0.9; resigned share in [0.15, 0.90];
  played-out share of triggered games in [0.06, 0.14].
- **lr:** realised `param_group_lr` [1e-3, 1e-3] (M, VL) / [5e-4, 5e-4] (VH), value head ¼ of it; no warmup ramp inside
  a phase (M, VH: start step ≥ warmup steps). **VH80:** the restored optimizer's lr was reapplied (0.001 → 0.0005).
  **VL1:** trained from the replay's raw `model.pt` (generation 0 = its copy) with its optimizer state (step = the
  replay's updates, zclip restored), collect played the raw model, warmup 0 and step 0.
- **Architecture** = `models/s256x8.json` (M, VH) / `models/s384x10.json` (VL).
- **`run_config.json` changes:** M = VI's for its line + the resign change; VH = VI's + its one change; VL = none.
- **Cross-check with M79** (above).

**The false-resign stop:** after every phase, per line, the played-out wrong / played-out counts pooled over the line's
sealed generations; Wilson 95 % LB > 2.5 % → that line stops (M: the run stops, exit 13).

**The guard:** the only nets any cell may read are VA79, the main line's 79–115, VH80–115, VL0–VL60 and FL0 (ASCII
digits, no leading zeros); ladder3 rows 800–2399 are VS10's Stockfish-share openings and must never read a VS10-line
net.

## Stages

| Stage | What | Seal |
|---|---|---|
| −1 | VI's decision (exit 9 if none), M79 sealed and last, disk need | `start.json` |
| 0 | the four benchmark parts | `bench.json` |
| 1 | `run_VH` from M's 0–79 (lean; refuses if M holds generation 80) | `run_VH/prepared_from_M79.json` |
| 2 | bring-ups VL, FL, each validated | `bringup/<NET>/replay_manifest.json` |
| 3 | gate cells, re-check, gate | `gate.json` |
| 4 | the equal-cost loop | `k.json` |
| 5 | pilot (walks), re-check, rung | `rungs.json` |
| 6 | deciding cells, re-checks, rung / gate / K re-derived, rule | `rule.json` |
| 7 | reported readings | `arms.log` |

## Readiness, exit codes, waiter, recovery

**Readiness** (`check_VL_ready.sh`, before every stage part, phase and cell; its sha256 is checked by the driver at
start): the launcher, prepare and rule files are the registered ones, and so are `va_vi_rule.py`, `va_next_rule.py`,
`deq_rule.py`, `ladder2_rule.py`, `anchor_rule.py`, the ladder3 file and both model specs; the three pin worktrees at
their pins, clean, extensions built; VI's `rule.json` parses; this PR merged; no STOP_ALL; no other bank stage running
(no live `run_*/launcher.pid` except `run_VH`'s and `run_VL`'s — the main line's run dir is not exempt; no live
`arms_*.pid` except `arms_VL.pid`; no other process running a bank script).

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a stage failed — retryable (including stage 0's control rate out of band; parts moved aside) |
| 3 | not ready, or memory short (< 20 GiB available before a stage part, phase or bring-up) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**: VI has no sealed decision; M's run beyond 79, or `run_VH` / `run_VL` / a bring-up / stage 0 existing, at the first start; a prepare refusal or a leftover `run_VH.partial`; a launcher refusal (its 2 or 9); free disk below the run's need at the start or below 10 GiB before a part; the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | PAUSED, not retryable: a per-run `STOP` / `PAUSE` marker left a generation unsealed (remove it, rerun) |
| 12 | INVALID: a cell fails its check, or `bench.json` / `gate.json` / `k.json` / `rungs.json` disagrees with its re-derivation |
| 13 | STOPPED, not retryable: a generation or a bring-up failed validity; M's false-resign stop; `s384x10` over the memory ceiling |

**For the coordinator's waiter:** unchanged from VI. Start `run_VL.sh` by its absolute path once no `arms_*.pid` and no
`run_*/launcher.pid` names a live process; retry on 1, 3 or 8 (bounded); stop on 0, 9, 10, 12, 13. Lines start `VL:`
in `arms.log`; the terminal line is `VL: finished: …` or one of `VL: STOPPED …`, `VL: INVALID …`, `VL: REFUSED …`,
`VL: PAUSED …`. Pid file `arms_VL.pid`; output `launch_VL.out`.

**Recovery.** No live-deployment change. A rerun after 1 / 3 / 8 resumes: sealed stage-0 parts, bring-ups, generations
and cells are skipped and re-validated; a partial stage-0 part or bring-up is moved aside and rerun (the replay has no
resume); only an unfinished cell replays. **The main line is not rolled back by anything here**; on a stop inside M's
own run the coordinator decides about M's generations.

## Cost

GPU-hours by stage (`va_vl_rule.py cost`; cells at VI's realised 1.94 / 2.80 min per chunk for `s256x8`, 1.5–2.8× for
`s384x10`):

__COST__

**Disk** (GiB; `va_vl_rule.py need-gib` at the first start; the driver refuses below it, and below 10 GiB free before
every stage part, bring-up and phase):

| Item | Estimate |
|---|---|
| M 80–115 | 36 × 0.47 (VG's realised 466 MB) = 16.9 |
| VH 80–115 | 16.9 |
| VL loop (14 generations budgeted) | 14 × 0.80 = 11.2 |
| VL bring-up (32 windows × 0.75–0.9 GiB, the replay's documented `s384x10` figure; a CPU-toy ratio suggests ≈ 0.55) | 29.0 |
| FL bring-up (32 × 0.33) | 10.5 |
| stage 0 / `run_VH` lean copy | 3.0 / 2.0 |
| floor | 10.0 |
| **Total at the first start** | **≈ 99.5** (see Departures 8) |

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

Banked in this PR under [`source/2026-12-12-rl-scratch-gumbel-larger-net-vl/`](source/2026-12-12-rl-scratch-gumbel-larger-net-vl/)
with a `.txt` suffix. Install each without the suffix; the sha256 is the same.

| New file (bank name) | Derived from | sha256 |
|---|---|---|
| `run_VL.sh` | `run_VI.sh` (`0ee534ae…`): gate, retry, cell runner, cell check, re-check, resume units | __RUN_SHA__ |
| `check_VL_ready.sh` (`REC_PR` = this PR) | `check_VI_ready.sh` (`284c71d8…`) | __CHECK_SHA__ |
| `va_vl_rule.py` | new; imports `va_vi_rule.py` (and through it the four pinned rule files), all unchanged | __RULE_SHA__ |
| `launch_scratch_VL.sh` | `launch_scratch_VI.sh` (`9341b22a…`) loop strings + `launch_scratch_VG.sh`'s resign string; replay and bench stages new | __LAUNCH_SHA__ |
| `prepare_run_VL.sh` | `prepare_run_VI.sh` (`508dfeea…`): source = M's run, fork 79, `run_VH`, VW's 77–78 collects whole, refuses a source holding 80 | __PREPARE_SHA__ |

The readiness check also pins: `va_vi_rule.py` `d2c70d11…`, `va_next_rule.py` `d9f4ac07…`, `deq_rule.py` `901268c3…`,
`ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`,
`models/s256x8.json` `7027c360…`, `models/s384x10.json` `97024e7d…`.

## Dry runs (CPU only, 2 cores, nice 19; scratch stub banks; the real driver, rule, launcher, prepare and check)

Harnesses and outputs in the source directory (local paths replaced by placeholders): `scenarios.sh` / `.out`,
`mutants.py` / `.out`, `power_sim.py` / `.out`, `prepare_dry.sh` / `.out`, `synth_run_m.py`, `launcher_test.sh` /
`.out`, `ready_dry.sh` / `.out`, `toy_validity.py` / `.out`, `toy.sh`, `build_stub_bank.sh`, `dry.sh`,
`fake_launcher.py`, `fake_match.py`, `stub_*.sh`, `rule_outputs.txt`, `happy_driver.out`.

**What was real and what was stubbed.**

- **Real:** `run_VL.sh`, `va_vl_rule.py` and every file it imports (byte-identical to the bank's); **VI's own registered
  driver and rule**, run on VI's stub bank with VI's fake launcher / match, produced the three VI outcomes the VL dry runs
  start from (`main_line_next` VA79 / VE79 / VW79), so the mechanical read and the re-derivation of VI's decision run on
  a real VI output; VI's 124 cells per outcome; the depth run's and extension 3's real cells; run_VA 48–67's real
  manifests and stats; arm VG's real generation-62 collect / train manifests, stats.json and `games.jsonl` (3,840 games
  with resign records) as the templates of every faked loop generation.
- **Stubbed:** the launcher (fake sealed generations, replays and benchmark parts with fault injection), the prepare in
  driver runs (the real one is dry-run separately), readiness, the match (seeded games from a strength table).

__SCENARIOS__

**Mutants** (`mutants.py`, on the final rule file): __MUTANTS__

**The real prepare script** (synthetic main-line runs 0–79 sealing `sha256_tree` digests, with VI's fork-layout path
prefixes): __PREPARE__

**The real launcher** (stub home: the real loop and replay pin worktrees, a fake `nvidia-smi`, a stub python that logs
`simple_rl_loop.py`'s argv): __LAUNCHER__

**The final readiness check:** __READY__

## What is unverifiable without the GPU

- Stage 0's real rates, ρ and memory peaks (the cost model's inputs) and whether M79's benchmark rate lands in the band.
- The real replay at `s384x10` scale: its wall (the bring-up charge), its disk per window, its memory, and whether VL0
  is anywhere near VA79 (the gate's premise). The CPU toy proves the flags and records, not the outcome.
- The real loop with an `s384x10` net under resign (the resign share band is a guess at a stronger / weaker net).
- `bt4_node_odds_match.py` playing an `s384x10` checkpoint on the GPU (the CPU load test at the ladder pin passed).
- Whether everything fits on disk (Departures 8).

## Confounds and limits

- **VL's replay rows are VA's** (non-resign, `s256x8`-generated); its first collect plays the RAW replay weights, not the
  average (the documented hand-off); VL's loop rows are its own from VL1 on.
- **VL is read at K ≈ 8–14 generations** against M's 36: an equal-cost reading, not equal data or equal generations.
  HARM is "at this horizon".
- **VH's learning rate is halved for both the trunk and the value head** (the value head stays at ×0.25 of the lr);
  a VH word cannot separate the two.
- **The main line's own reading (M112–115 − M79) is confounded with resign**, which enters every line at generation 80.
- One trajectory and one seed per line; the four generations average snapshot noise, not seed variation.
- The rung is chosen from the final nets' pilots; all lines are read on the same rung, so the choice cannot favour a line.
