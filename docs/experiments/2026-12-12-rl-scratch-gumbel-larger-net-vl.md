# 2026-12-12: RL — run VL: a larger net (s384x10) brought up by off-policy replay, and a learning-rate arm (VH), at equal registered cost beside the main line M, generations 80–115 (registered; not launched)

> **Amendment 1 (2026-12-12, [below](#amendment-1-2026-12-12-the-stage-0-stop-and-the-re-launch-as-vl2)).** The first
> launch (driver `run_VL.sh`, output `run_VLnext/`) stopped with exit 13 at its stage-0 seal. The settings check that
> stage 0 applies to its two train replays wrongly required `realised_differs == []`, and a one-source replay
> necessarily realises `presentations` 1 against the requested 2. Nothing else ran. The run is re-launched as **VL2**
> (`run_VL2.sh`, output `run_VL2next/`) with that check corrected and the stage-0 rate floor at 24,000 (was 32,000).
> Everything else is unchanged.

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
2. **The control rate: a floor, and an upper bound that is reported only** (amended at the coordinator's decision,
   2026-12-12). A rate band exists to catch the starved collect regime (≈ 12,000 simulations / s), which is a lower
   bound. M79's benchmark rate **below 32,000** → the parts are moved aside and stage 0 retries (exit 1). **Above
   40,000** → a log line only, `rate_above_report` in `bench.json`, and the run continues. A capped 1,536-game collect has
   no tail, so it may run faster than VA's realised 35,065 median. An upper bound that failed the stage could then exit
   1 on every attempt with nothing behind it. ρ's definition is unchanged.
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
8. **Disk** (the coordinator's decision, 2026-12-12: nothing is deleted and no write is avoided; the registered start
   requirement stays as it is). The start check asks for about 99.5 GiB (`va_vl_rule.py need-gib`), and the coordinator
   expects about 112 GiB free when VI ends. The measured sizes behind it (table under Disk) put the real need at about
   75–93 GiB, depending on M's line, so the registered figure is conservative. A shortage mid-run stops cleanly
   and never retries into a full disk:
   - at every start, the remaining need is checked (exit 9);
   - before every stage-0 part, bring-up and phase, the 10 GiB floor is checked (exit 9);
   - **after any failed stage part, bring-up, phase or cell** with free space below the floor, the driver exits 9, not
     the retryable 1 (the failure may be the disk running out).
   An opt-in replay flag that keeps only the last window's weight files would bring the measured need to about
   51–68 GiB. It was drafted and then withdrawn at the coordinator's decision; it is not part of this run.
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

Four parts, in order, each behind the launcher's shell gate (`gate`: the PIN's `memory_ceiling`, utilisation, three
idle samples): `M_collect` (M79's average), `L_collect` (random-init `s384x10`), `M_train` (`s256x8`), `L_train`
(`s384x10`). Only the two train parts also gate inside the process: `replay` at `fbf5a64db` calls `require_gpu_idle`,
while `collect` at `4acb64300` does not (in both pins only `cmd_run` and, at `fbf5a64db`, `cmd_replay` call it).

**The peak-memory sampler never exists while a gate runs.** The pins' `gpu_gate` refuses a gated python while any
same-user process that is not its ancestor or descendant holds the GPU device, and `nvidia-smi` holds `/dev/dxg` while
it queries. The sampler is the installed VA launcher's `mem_sampler` form: one-shot `nvidia-smi
--query-gpu=memory.used` queries 2 s apart. The launcher starts the python first, then the sampler, with a per-part
trigger:

- **Train parts** (`replay`, gated in-process): the sampler starts only after the python's own gate line
  (`gpu_gate: simple_rl_loop: OK …`, printed after the gate's last device check) is in the part's log.
- **Collect parts** (`collect`, no in-process gate): the sampler starts as soon as the python is running. The
  launcher's shell gate has already run, before the python and while no sampler existed.

The sampler stops when the python exits, before any retry's next gate. It loops only while the python's pid is alive,
so it dies within 2 s of the python even if the launcher is SIGKILLed. A part that passes with no sample → exit 1
(retryable).

**Not yet observed on the real GPU.** The first real observation is stage 0's `M_collect`: `bench/M_collect.poll` is
non-empty. That tests the shell gate only. The in-process gate is first tested by `M_train`: its gate line in
`bench/M_train.log`, no `REFUSED`, and a non-empty `bench/M_train.poll`.
`va_vl_rule.py bench-seal` derives:

- `rate_X = games × mean_plies_after_book × 37 / active_seconds` (stats.json of each benchmark collect);
- `u_X = updates / trainer_wall_seconds` (the one replay window);
- `ρ = rate_L / rate_M`; `R_M = R_VH = 35,500`; `R_VL = 35,500 × ρ`; `m_M = m_VH = 0.1421`;
  `m_VL = 0.1421 × u_M / u_L` s / update.

M79's rate **below 32,000** (the starved regime) → every part moved aside (`*.belowfloor_<UTC>`), **exit 1** (retryable:
the waiter reruns stage 0, at most 8 times). **Above 40,000** → reported only: a `VL:` log line, `rate_above_report` true
in `bench.json`, and the run continues. `s384x10` peak (collect or train) above **30,500 MiB** → **exit 13** (the net does not fit beside the
desktop; the coordinator decides). Otherwise `bench.json` is sealed; every later start re-derives and compares it
(disagreement → 12).

**The bring-ups' settings-level checks run here first.** `M_train` and `L_train` run the replay pin with the bring-ups'
seed and flags, so `bench-seal` applies to them the part of `replay-valid` that does not depend on the 32 sources: pin
and clean tree, the measured lr at the window's first and last update, value-head ratio 0.25, tail average, snapshot
[125], `realised_differs` empty, requested settings = VA79's, and the architecture (`s256x8` / `s384x10`). Any failure
→ **exit 13** before any bring-up starts, so a pin or settings drift costs minutes, not a bring-up.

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
- VL0 is the replay's averaged output; VL1's first collect plays the raw `model.pt` (the documented hand-off). The gap
  between the two at `s384x10` is unmeasured, so a PASS does not say that VL's first actor is near VA79.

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

**Reported only:** M112–115 − M79 with VI's main-line words, **confounded at generation 80 by resign entering and by
the loop pin moving from `5bc99931f` to `4acb64300`**; every
contrast split by ladder3 half; VL − VH; the gate's two reported contrasts; stage 0's numbers; each line's registered
cost and pooled false-resign rate; the bring-up charge by both measures; GPU hours by stage from `arms.log`; every
generation's validity line.

The words at their boundaries (`va_vl_rule.py table`; VL's and VH's words from the same bounds):

| VL − M at 100 [LB95, UB95] | at 256 [LB95, UB95] | mean of depths (point) | VL word | VH word (VI's, same bounds) |
|---|---|---|---|---|
| [+3, +37] | [+2, +36] | +19.50 | HELPS | HELPS |
| [-5, +29] | [+1, +35] | +15.00 | ADOPT | ADOPT |
| [-0.5, +33] | [-0.5, +34] | +16.50 | ADOPT | ADOPT |
| [-6, +28] | [-4, +30] | +12.00 | ADOPT | ADOPT |
| [-8, +26] | [-6, +28] | +10.00 | NOT RESOLVED | ADOPT |
| [-12, +22] | [-10, +24] | +6.00 | NOT RESOLVED | ADOPT |
| [-14, +20] | [-17, +18] | +1.75 | NOT RESOLVED | NOT RESOLVED |
| [-20, +14] | [+3, +37] | +8.50 | NOT RESOLVED | ADOPT |
| [-30, +4] | [-12, +22] | -4.00 | NOT RESOLVED | NOT RESOLVED |
| [-40, -6] | [-5, +29] | -5.50 | HARM | HARM |
| [+5, +39] | [-20, +14] | +9.50 | NOT RESOLVED | ADOPT |
| [+20, +54] | [-36, -2] | +9.00 | HARM | HARM |

## Power (simulated with the rule as computed: `power_sim.py`)

Pair-only SE per depth: VI's 8.55 / 8.83 (four 400-pair blocks). Snapshot noise: τ_M = τ_VH = 10 (VI's TAU_REG),
τ_VL = 15 (registered: a larger net early in its loop life); a four-block contrast carries (τ_X² + τ_M²) / 4. κ = the
snapshot noise's correlation across depths (1 shared, 0 independent). 200,000 draws per row.

**VL - M (vl_word): true difference equal at both depths; snapshot spread sqrt(tau_X^2 + tau_M^2) / 2 = 9.0 per depth**

| true | kappa | P(HELPS) | P(ADOPT) | P(HELPS or ADOPT) | P(HARM) | P(NOT RESOLVED) |
|---|---|---|---|---|---|---|
| -20 | 1 | 0.000 | 0.003 | 0.003 | 0.754 | 0.243 |
| -20 | 0 | 0.000 | 0.000 | 0.000 | 0.834 | 0.166 |
| -10 | 1 | 0.002 | 0.031 | 0.033 | 0.425 | 0.542 |
| -10 | 0 | 0.000 | 0.012 | 0.012 | 0.493 | 0.495 |
| +0 | 1 | 0.028 | 0.152 | 0.180 | 0.145 | 0.675 |
| +0 | 0 | 0.007 | 0.121 | 0.129 | 0.166 | 0.705 |
| +10 | 1 | 0.150 | 0.351 | 0.501 | 0.029 | 0.470 |
| +10 | 0 | 0.082 | 0.418 | 0.500 | 0.030 | 0.470 |
| +20 | 1 | 0.433 | 0.387 | 0.821 | 0.003 | 0.176 |
| +20 | 0 | 0.353 | 0.518 | 0.871 | 0.003 | 0.126 |
| +30 | 1 | 0.757 | 0.209 | 0.966 | 0.000 | 0.034 |
| +30 | 0 | 0.722 | 0.265 | 0.988 | 0.000 | 0.012 |

**VH - M (VI's arm_word): true difference equal at both depths; snapshot spread sqrt(tau_X^2 + tau_M^2) / 2 = 7.1 per depth**

| true | kappa | P(HELPS) | P(ADOPT) | P(HELPS or ADOPT) | P(HARM) | P(NOT RESOLVED) |
|---|---|---|---|---|---|---|
| -20 | 1 | 0.000 | 0.004 | 0.004 | 0.783 | 0.213 |
| -20 | 0 | 0.000 | 0.001 | 0.001 | 0.843 | 0.156 |
| -10 | 1 | 0.001 | 0.053 | 0.054 | 0.415 | 0.532 |
| -10 | 0 | 0.000 | 0.029 | 0.029 | 0.459 | 0.512 |
| +0 | 1 | 0.013 | 0.283 | 0.296 | 0.116 | 0.589 |
| +0 | 0 | 0.004 | 0.261 | 0.264 | 0.123 | 0.612 |
| +10 | 1 | 0.117 | 0.586 | 0.702 | 0.015 | 0.283 |
| +10 | 0 | 0.070 | 0.665 | 0.735 | 0.016 | 0.249 |
| +20 | 1 | 0.425 | 0.519 | 0.945 | 0.001 | 0.054 |
| +20 | 0 | 0.365 | 0.606 | 0.971 | 0.001 | 0.028 |
| +30 | 1 | 0.791 | 0.206 | 0.996 | 0.000 | 0.004 |
| +30 | 0 | 0.768 | 0.231 | 0.999 | 0.000 | 0.001 |

**The gate: P(BRING-UP SHORT) by the true VL0 - VA79 (equal at both depths), one 400-pair block per depth**

| true VL0 - VA79 | pair only | tau_VL 15, kappa 1 | tau_VL 15, kappa 0 |
|---|---|---|---|
| +25 | 0.000 | 0.002 | 0.000 |
| +0 | 0.006 | 0.045 | 0.019 |
| -10 | 0.037 | 0.116 | 0.067 |
| -25 | 0.249 | 0.320 | 0.251 |
| -40 | 0.651 | 0.602 | 0.555 |
| -50 | 0.856 | 0.771 | 0.743 |
| -75 | 0.996 | 0.972 | 0.971 |

The ADOPT bar for VL (+10) is twice VH's (+5) because adopting VL changes the net, the cost of every later
generation and every later comparison: P(VL HELPS or ADOPT | true 0) = 0.13–0.18 against VH's 0.26–0.30.

## Validity: every generation of every line (consumer-side)

After every training phase `va_vl_rule.py valid LINE G` re-checks the line from its first generation; any failure
**stops the run, exit 13**, naming the line, the generation and the failed checks. **After the schedule** (before the
pilot), `revalidate` re-checks every line through its last sealed generation, whether or not this invocation trained it.
This covers a rerun after an exit-13 stop at a line's last generation, and a driver killed between a phase's seal and
its validity call. Any failure → exit 13 before any cell is played. **The rule itself refuses** (exit 13, no
`rule.json`) when a line it reads is not valid through its last sealed generation.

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
| 1 | a stage failed — retryable (including stage 0's control rate below the floor; parts moved aside), unless free disk is then below the floor (→ 9) |
| 3 | not ready, or memory short (< 20 GiB available before a stage part, phase or bring-up) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**: VI has no sealed decision; M's run beyond 79, or `run_VH` / `run_VL` / a bring-up / stage 0 existing, at the first start; a prepare refusal or a leftover `run_VH.partial`; a launcher refusal (its 2 or 9); free disk below the run's need at the start, below 10 GiB before a stage part / bring-up / phase, or below 10 GiB after any failed part / bring-up / phase / cell; the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | PAUSED, not retryable: a per-run `STOP` / `PAUSE` marker left a generation unsealed (remove it, rerun) |
| 12 | INVALID: a cell fails its check, or `bench.json` / `gate.json` / `k.json` / `rungs.json` disagrees with its re-derivation; the pilot cannot converge (a DONE pilot cell that does not cover its pairs, or more than 15 pilot steps) |
| 13 | STOPPED, not retryable: a generation or a bring-up failed validity (after its phase, at the schedule's end for every line through its last sealed generation, or at the rule); stage 0's train replays not at the registered settings; M's false-resign stop; `s384x10` over the memory ceiling |

**For the coordinator's waiter:** unchanged from VI. Start `run_VL.sh` by its absolute path once no `arms_*.pid` and no
`run_*/launcher.pid` names a live process; retry on 1, 3 or 8 (bounded); stop on 0, 9, 10, 12, 13. Lines start `VL:`
in `arms.log`; the terminal line is `VL: finished: …` or one of `VL: STOPPED …`, `VL: INVALID …`, `VL: REFUSED …`,
`VL: PAUSED …`. Pid file `arms_VL.pid`; output `launch_VL.out`.

**The waiter cannot loop on a registered stop.** The waiter retries exit 1, 3 or 8, at most 8 times, 10 minutes apart.

- **Every registered stop exits with a code the waiter does not retry:**
  - 9: VI with no decision; any refusal; a launcher refusal; disk short at the start, before a part, bring-up or phase,
    or after any failure;
  - 10: PAUSE or STOP;
  - 12: a cell or a seal disagreeing; a pilot that cannot converge;
  - 13: validity (re-checked for every line through its last sealed generation after the schedule, and by the rule);
    stage 0's replay settings; M's false-resign stop; memory over the ceiling;
  - 0: done, or STOP_ALL.
  A rerun of any of these re-derives the same condition and exits the same way. The independent review found one case
  where this was false: an exit 13 at a line's LAST generation, after which a rerun skipped that generation's validity
  and finished with a verdict. The after-schedule re-validation and the rule's refusal close it; the rerun now exits 13
  again (`scenarios2.sh`, `lastgen_invalid`).
- **Exit 1, 3 and 8 come only from conditions that may clear on their own:**
  - 1: a failed stage-0 part, bring-up, loop phase or cell with free disk at or above the floor; stage 0's rate below
    the floor; a rule, report, schedule, or gate / pilot / deciding-cell plan step that cannot be computed;
  - 3: not ready; a second driver running; available memory below 20 GiB;
  - 8: the GPU not idle through the gate's retries.
- **The worst case is bounded.** If a condition persists, the waiter gives up after 8 attempts. The costliest case is a
  stage-0 rate stuck below the floor: 8 × (≈ 12 GPU-minutes + 10 minutes) ≈ 3 hours of wall time and 1.6 GPU-hours.
- **Checked against the final `run_VL.sh`:** every `exit` in the file was listed and matched to its code (`exit 1` at 10
  sites, one of them inside `failed`, which is called from 4 places; `exit 3` at 3; `exit 8` at 3). The scenarios exercise exits 0, 1, 3, 9, 10, 12 and 13. Exit 8 (the GPU gate) is skipped in a
  dry run and is not exercised.

**Recovery.** No live-deployment change. A rerun after 1 / 3 / 8 resumes: sealed stage-0 parts, bring-ups, generations
and cells are skipped and re-validated; a partial stage-0 part or bring-up is moved aside and rerun (the replay has no
resume); only an unfinished cell replays. **The main line is not rolled back by anything here**; on a stop inside M's
own run the coordinator decides about M's generations.

## Cost

GPU hours and wall hours by stage (`va_vl_rule.py cost`; cells at VI's realised 1.94 / 2.80 min per chunk for `s256x8`,
1.5–2.8× for `s384x10`). GPU hours = the time a stage holds the GPU. Wall hours add the driver's work between GPU
stages. The run is sequential, so the wall total is its duration from the first start, excluding the waiter's
10-minute pauses after a retryable exit:

| stage | GPU hours (low) | GPU hours (high) | wall hours (low) | wall hours (high) |
|---|---|---|---|---|
| stage 0 (four parts, startup included) | 0.13 | 0.20 | 0.15 | 0.25 |
| prepare run_VH (CPU and disk only) | 0.00 | 0.00 | 0.10 | 0.50 |
| bring-up VL (s384x10, about 10,100 updates at 0.31-0.45 s / update + 32 window loads / saves) | 1.10 | 1.65 | 1.10 | 1.65 |
| bring-up FL (s256x8, the same updates) | 0.55 | 0.80 | 0.55 | 0.80 |
| gate (VL0 and FL0, 4 chunks x 2 depths each) | 0.79 | 1.20 | 0.79 | 1.20 |
| M, 36 generations (registered 6.6-6.8 min each; 7-8 min of wall with checks and gate waits) | 3.96 | 4.08 | 4.20 | 4.80 |
| VH, 36 generations | 3.96 | 4.08 | 4.20 | 4.80 |
| VL, loop generations within M's registered cost less the bring-up (about 145-185 registered min) | 2.40 | 3.10 | 2.50 | 3.40 |
| pilot (3 nets x 2 chunks x 2 depths, 2-3 rungs) | 1.11 | 2.28 | 1.11 | 2.28 |
| deciding cells: M and VH 16 chunks each, VL 16 at 1.5-2.8x | 4.42 | 6.07 | 4.42 | 6.07 |
| main line's 79 on all 16 chunks (reported; VI's 4 reused if the rung is VI's) | 0.95 | 1.26 | 0.95 | 1.26 |
| re-checks of every read cell (twice), K / rung / gate re-derivations, rule, report (CPU) | 0.00 | 0.00 | 0.10 | 0.30 |
| total, sequential | 19.4 | 24.7 | 20.2 | 27.3 |

**Disk.** The registered start check is unchanged (`va_vl_rule.py need-gib`). At the first start the driver refuses below
it (exit 9), and below 10 GiB free before every stage part, bring-up and phase, or after any failure (exit 9).

| Item (registered, GiB) | Estimate |
|---|---|
| M 80–115 | 36 × 0.47 = 16.9 |
| VH 80–115 | 16.9 |
| VL loop (14 generations budgeted) | 14 × 0.80 = 11.2 |
| VL bring-up | 29.0 |
| FL bring-up | 10.5 |
| stage 0 / `run_VH` lean copy | 3.0 / 2.0 |
| floor | 10.0 |
| **Total at the first start** | **≈ 99.5** |

**What the run actually writes** (measured on the bank's sealed generations: VG62 for a VA-recipe generation with
resign, VA67, VE69 and VW69; `s384x10` weight files are 1.751× `s256x8`'s, 112.2 MB of fp32 weights against 64.1 MB):

Per loop line-generation, with resign (MiB):

| Part | VA recipe (M or VH) | VE recipe | VW recipe | each ×1.751 for a VL generation |
|---|---|---|---|---|
| `train/model.pt` (weights + optimizer state) | 173 | 173 | 173 | yes |
| `train/model_avg.pt` | 61 | 61 | 61 | yes |
| `train/snapshots/step_125/model.pt` | 62 | 62 | — (VW has no snapshot) | yes |
| `train/weight_average_state.pt` (the carried EMA) | — | 122 | — | yes |
| `train/presented.npz`, metrics, manifest | 1 | 1 | < 1 | |
| `collect/shards` (rows; 164 with resign, 198 without) | 164 | 164 | 164 | |
| `collect/games.jsonl`, `starts.txt`, stats, manifest | 5 | 6 | 5 | |
| **a generation** | **466** | **589** | **404** | **VL: 689 / 904 / 580** |

The bring-ups (one replay window = one VA-recipe train stage; there are no collects, since the sources are references):

| Replay | Per window | 32 windows | Final `model.pt` + `model_avg.pt` | init | Total |
|---|---|---|---|---|---|
| FL (`s256x8`) | 297 MiB (model 173, average 61, snapshot 62, presented 1) | 9.3 GiB | 0.23 GiB | 0.06 GiB | **≈ 9.6 GiB** |
| VL (`s384x10`) | 520 MiB | 16.3 GiB | 0.40 GiB | 0.10 GiB | **≈ 16.8 GiB** |

Per-window checkpoints are 97 % of each replay. Of a loop generation, the weight files are 64 % (VA recipe) and the row
shards 35 %.

| Measured need at the first start (GiB) | M = VA | M = VE | M = VW |
|---|---|---|---|
| M 80–115 + VH 80–115 (36 + 36 generations) | 32.8 | 41.4 | 28.4 |
| VL loop (14 generations) | 9.4 | 12.3 | 8.0 |
| bring-ups VL + FL | 26.4 | 26.4 | 26.4 |
| stage 0 (two capped collects, two one-window replays) | 1.8 | 1.8 | 1.8 |
| `run_VH` lean copy (generation 79 whole; VW also 77–78's collects) | 0.5 | 0.6 | 0.8 |
| floor | 10.0 | 10.0 | 10.0 |
| **total** | **≈ 81** | **≈ 93** | **≈ 75** |

The registered 99.5 GiB is conservative against all three; the replays' sizes were overestimated (the docs' 2.5–3× for
`s384x10`, against the measured 1.75×) while VE's per-generation size is underestimated (0.47 against 0.58). No
existing loop flag avoids a per-generation write without changing a registered recipe (the snapshot, the EMA state and
the row shards are each part of a recipe). The withdrawn replay flag (Departures 8) would remove about 24.7 of the bring-ups'
26.4 GiB (31 of 32 windows' weight files each).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

Banked in this PR under [`source/2026-12-12-rl-scratch-gumbel-larger-net-vl/`](source/2026-12-12-rl-scratch-gumbel-larger-net-vl/)
with a `.txt` suffix. Install each without the suffix; the sha256 is the same.

| New file (bank name) | Derived from | sha256 |
|---|---|---|
| `run_VL.sh` | `run_VI.sh` (`0ee534ae…`): gate, retry, cell runner, cell check, re-check, resume units | `58c4201531f1c2cf2cb2c1ed6343b5b8eb46dab552ce820c12cf40d30a37cf5b` |
| `check_VL_ready.sh` (`REC_PR` = this PR) | `check_VI_ready.sh` (`284c71d8…`) | `62ef1a17583ce476b02e32ab3a26d7b26d1c06e32e7b7314a46b77e3f75a5fc4` |
| `va_vl_rule.py` | new; imports `va_vi_rule.py` (and through it the four pinned rule files), all unchanged | `9f9db932a545c251d7478df367fbf817655d0ab0ccf7d4c56bfdb331fb885b71` |
| `launch_scratch_VL.sh` | `launch_scratch_VI.sh` (`9341b22a…`) loop strings + `launch_scratch_VG.sh`'s resign string; replay and bench stages new | `a4cf794fba1391dfb570b226c7d315716b0dd01b745b2840e49f4216ccb6e8d7` |
| `prepare_run_VL.sh` | `prepare_run_VI.sh` (`508dfeea…`): source = M's run, fork 79, `run_VH`, VW's 77–78 collects whole, refuses a source holding 80 | `2f070b4bf38acc3fc1d42a9cfb981ebb9cb39d4f4434c3371e09b2241cd89835` |

The readiness check also pins: `va_vi_rule.py` `d2c70d11…`, `va_next_rule.py` `d9f4ac07…`, `deq_rule.py` `901268c3…`,
`ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`,
`models/s256x8.json` `7027c360…`, `models/s384x10.json` `97024e7d…`.

## Dry runs (CPU only, 2 cores, nice 19; scratch stub banks; the real driver, rule, launcher, prepare and check)

Harnesses and outputs in the source directory (local paths replaced by placeholders): `scenarios.sh` / `.out`,
`scenarios2.sh` / `.out`, `mutants.py` / `.out`, `power_sim.py` / `.out`, `prepare_dry.sh` / `.out`, `synth_run_m.py`, `launcher_test.sh` /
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

**Driver scenarios** (`scenarios.sh`, `scenarios.out.txt`; `happy_va` comes from the same session's run, its log is
`happy_driver.out.txt`): **72 / 72 checks pass** (each line compares the driver's exit code with the expected one).

Every scenario bank installed the five registered files byte for byte. This was checked after the runs (79 banks,
counting the hard-linked twins). The two exceptions are `disk_midrun_mutant` and `lastgen_mut_a`, which run deliberately
mutated drivers. That check was against the previous round's files. After the second review, the banks re-run on the
final files were checked again (see the scoped re-run below).

- **VI's three outcomes, end to end** (exit 0; K = 12 in all three; gate PASS):
  - VI → VA79: VL HARM (at this horizon), VH NOT RESOLVED, next VA115.
  - VI → VE79: VL HELPS, VH ADOPT, next **VL12** (both qualify → VL).
  - VI → VW79: VL HARM, VH ADOPT, next VH115.
- **The schedule:** 84 phase starts in each of the three runs, re-checked against the cumulative costs the driver
  printed (to 0.001 min). None was not the least-cost line under the M, VH, VL tie order. After M's 36th generation, VL's
  walk decides. Walk probes: TRAIN; K 2; K 2; K 1 (tie to the earlier); K 0.
- **BRING-UP SHORT** (exit 0): VL trains nothing; M and VH seal 36 / 36. **UNREAD** (a bring-up costing most of M's
  budget): K = 1 → VL UNREAD.
- **VI has no usable decision** (exit 9 each): not finished; no `rule.json`; `main_line_next` edited; a word edited; a
  VI cell edited (re-derivation differs).
- **Stage 0:** control rate below the floor → exit 1 with all 8 part outputs moved aside and nothing sealed; the rerun
  runs the 4 parts again and finishes. `s384x10` peak over the ceiling → exit 13.
- **Validity faults** (exit 13 each, naming the line, generation and check):
  - M: resign off; resign counts ≠ `games.jsonl`; another pin; train from the average; collect from the raw model; a
    settings leak; an extra `run_config` change; a wrong game count; the full-search share setting; the window; `window_rows`; lr; a warmup ramp.
  - VH: no reapply; lr; settings leak.
  - VL: VL1 not from the replay's raw model; wrong architecture; collect from the raw model.
  - The main line's false-resign stop. VE without the carried EMA; VW's window.
  - Bring-up VL: sources out of order; presentations 3; held-out rows presented; window updates; lr ramp;
    `realised_differs`; requested settings; architecture; pin. Bring-up FL: architecture.
- **A line's own false-resign stop** (VH at 84): VH stops at 5 generations; the run finishes with VH STOPPED (false
  resign).
- **Resume at every stage** (first run exits 1 or 12, rerun exits 0):
  - A loop failure at M85: the rerun starts no stage-0 part, bring-up, prepare or gate cell, and starts at M85.
  - A failed bring-up: the partial is moved aside; stage 0 is not rerun.
  - An invalid gate cell: the rerun plays 7 gate cells, namely the invalid one plus the 6 never played. The 9 sealed
    cells are skipped (read from the rerun's own log).
  - An invalid pilot cell: 5 started → rerun 20 (the invalid one + 19 unplayed; 24 in all, as in `happy_va`); no
    generation restarted.
  - An invalid deciding cell: 115 + 54 starts = `happy_va`'s 168 + the one replayed.
  - A rerun after completion starts nothing.
- **Sealed files tampered** (exit 12 each): `gate.json`, `rungs.json`, `k.json`, `bench.json`.
- **Refusals and stops:**
  - The launcher's 9 and 2 → exit 9.
  - PAUSE → exit 10; after the marker is removed the rerun starts at M82.
  - A failed prepare → exit 9, and its rerun names the leftover `run_VH.partial`.
  - Not ready → 3; memory 10 GiB → 3; disk 60 GiB → 9; M's run already holding generation 80 → 9.
  - A bad deciding cell → 12; a reused VI cell with altered settings → 12.
- **Net guard:** refuses VS12, VE80 (main line VA), VA079, a full-width-digit VA79, va79, VH79, VH116, VL61 and FL1.
  Allows VA79, VA115, VH80, VL0, VL12 and FL0.

**Added scenarios** (`scenarios2.sh`, `scenarios2.out.txt`): **15 / 15 exit-code checks pass, and every detail line
shows the wanted value.** The first three cases were added after the first mutation pass showed three checks never
exercised. The next five came with the coordinator's amendments, and the rest with the independent review.

- **A line out of band:** VL is about +550 over M. The pilot settles on e2050 / e2500, where VL scores 0.888 / 0.855
  and M 0.293 / 0.269. The result is **VL UNREAD**, exit 0.
- **K = 3** (a bring-up of 11,718 s): K = 3 → **VL UNREAD**.
- **An exact pilot tie:** a copy of `happy_va` with the 100-sim pilot games rewritten so the means are 0.600 at e1750
  and 0.400 at e1900. `rung-select` picks **e1900**, the stronger rung.
- **Stage 0 above 40,000** (M79 at 45,000): the report line is logged once, `bench.json` is sealed with
  `rate_above_report` true, and the run goes on to the bring-up. A bring-up fault then stops it with exit 13, which ends
  the scenario early.
- **The disk runs out mid-phase:** M82 fails after the free-space reading drops to 5 GiB. The driver exits **9**
  ("5 GiB free after M82 failed (below the 10.0 GiB floor …)"), not 1. The rerun refuses at its start with exit 9, and
  generations 80–81 stay sealed.
- **Mutant of the driver:** the same failure with the after-failure disk check removed exits **1**, which the waiter would
  retry. The check is caught.
- **A line's last generation invalid, then a rerun** (review blocker 2): M115 sealed with realised lr 2e-3. The first
  run exits 13 at M115's own validity call. The rerun exits **13 again**, at the after-schedule re-validation
  (`VA validity through generation 115: INVALID`), with no cell played and no `rule.json`.
- **Driver mutant (a):** the same two runs with the after-schedule re-validation removed. The rerun plays 152 pilot and
  deciding cells and is stopped only by the rule's own refusal (13, no `rule.json`). The mutant is caught by the cells
  played; the rule's refusal (b) is shown working on its own. Removing (b) as well is the reviewer's reproduction (exit
  0 with a verdict); mutant (b) alone is in `mutants.py`.
- **VL0 saturated low** (VL0 scores 0.000 at both depths, so it has no Elo): **BRING-UP SHORT**; VL trains nothing.
- **VL reads ADOPT** (clear at 100 sims, not at 256, mean of depths above +10): `main_line_next` **VL12**.
- **Stage 0's train replays at a wrong setting:** `L_train` requesting a setting VA79 did not → exit 13 at `bench-seal`,
  no bring-up started, no `bench.json`. `M_train` run from a dirty tree → exit 13 the same way.
- **A DONE pilot cell missing a whole pair:** the rerun stops with **12**. The re-check before the gate reaches the
  damaged cell first, so the 12 comes from there, and no pilot cell is started. `plan-pilot` itself refuses with 12 on
  the same bank (its backstop role: damage between that re-check and the pilot loop). The loop is also capped at 15
  steps (exit 12).
- **Probe-only banks** for the mutation check: VL's walk at its last trained generation with `k.json` removed (`next`
  → K 12); VL trained two generations past K + 1 (`k-check` → DISAGREES, 2).

**Mutants** (`mutants.py`, on the final rule file): **85 / 85 caught** (`mutants.out.txt`; 142 read-only probes).

- Each mutant is one textual change to a copy of the final `va_vl_rule.py`. It counts as caught if any probe's exit code
  or output differs from the original's.
- The mutants cover:
  - every VL / VH word boundary, the ADOPT bars, the both-qualify consequence and the band;
  - the blocks, the deciding nets and K ≥ 4;
  - the gate threshold, its depth rule and its reference;
  - the pilot's tie, nearest-to-0.5 and start rung;
  - the schedule's tie order and least-cost choice, the bring-up charge, ρ, the train rate, the fixed part, the walk's
    tie and overshoot, and 36 generations;
  - the control rate's floor, the upper bound staying report-only (made fatal again; not reported) and the memory
    ceiling;
  - the false-resign stop's level and its Wilson LB;
  - every replay check;
  - every resign check, the resigned-share band, the VH80 reapply and the VL1 hand-off;
  - the lr, cross-check, architecture, collect-played, train-restored, `run_config`, pin, warmup, VE-carry, window,
    games, collect-shape and `window_rows` checks;
  - VI's decision (re-derivation, consequence, finished line);
  - the net guard (leading zeros, VL61, FL1);
  - added after the independent review: its surviving mutants R4 (the walk trains on an exact tie; a `walk` probe at an
    exact tie), R6 (the gate's saturated-VL0 branch inverted; bank `gate_sat`), R12 (VL ADOPT not adopted; bank
    `vl_adopt`), R15 (`k-check` without the `len(vl) <= K + 1` clause; bank `k_overrun`) and R17 (the schedule's VL
    cumulative list one generation late; bank `vl_kopen`), plus R9, R10 and R13 with the reviewer's own seven probes;
  - the review's fixes: the rule's refusal of an invalid line (b); the after-schedule re-validation covering M only,
    stopping one generation short, or exiting 0 on a failure (a); `plan-pilot`'s DONE-only refusal; stage 0's replay
    settings unchecked, or checked against the wrong architecture.
- **First pass: 63 / 68.** It was run on the rule as first registered, before `scenarios2.sh` existed. Five survived:
  - **Band dropped, K ≥ 3, pilot tie to the weaker rung:** no bank exercised these cases. `scenarios2.sh` adds the
    three banks (above), with their probes.
  - **Train-restored check dropped:** the mutant removed one of the check's two clauses. The fault sets both the init
    and the previous-trainer checkpoint, so the other clause still failed. The mutant now drops both clauses.
  - **Replay sources order not checked:** an equivalent mutant. The manifest-sha clause is zipped with the expected
    path order, so any reordering already fails it. The mutant now drops the whole sources check.

**Scoped re-run after the second review** (`stage0_rerun.sh`, `stage0_rerun.out.txt`, `mutants_stage0.out.txt`). Only
`launch_scratch_VL.sh` changed (the sampler's trigger and lifetime). Through its sha256 the readiness check's `LVL_SHA`
and the driver's `CHECK_SHA` changed too; the driver's logic and the rule (`9f9db932…`) are byte-unchanged. The fake
launcher stands in for the real one in every driver scenario, so the launcher change cannot alter them.

- Re-run on the final files: the happy path and every stage-0 scenario, from both scenario files (rate below the floor
  and its rerun, memory over the ceiling, a tampered `bench.json`, rate above 40,000, wrong replay settings, a dirty
  replay pin). **9 / 9 pass**, and all 7 banks hold the five final files byte for byte.
- The 9 mutants that touch stage 0: **9 / 9 caught** with all 142 probes.
- The launcher harness (above) and the readiness check, both re-run in full.
- `scenarios.out`, `scenarios2.out` and `mutants.out` are from the previous round's files, which differ from the final
  ones only in these three places.

**The real prepare script** (synthetic main-line runs 0–79 sealing `sha256_tree` digests, with VI's fork-layout path
prefixes): **17 / 17 pass** (`prepare_dry.out.txt`).

- For each main line (VA, VE, VW): the source-only check passes; `run_VH` builds; generation 79 is copied whole;
  collect row stores are kept only for 79 (VA, VE) or 77–79 (VW); no weight file is kept below 79;
  `prepared_from_M79.json` names VH and the main line; rebuilding over an existing `run_VH` is refused.
- A main line that VI itself built lean (`run_VE` generations 0–66 without weights or row stores, with
  `omitted_outputs.json`): the source-only check passes and `run_VH` builds.
- Refusals (exit 1): the source already holds generation 80; a fifth `run_config` change in `run_VE`; generation 77's
  row store altered after sealing (VW copies it whole; the copy is left as `.partial`); a VI train (generation 72)
  recorded dirty; `start.json` naming a line whose run is absent; `start.json` naming no line.

**The real launcher** (stub home: the real loop and replay pin worktrees, a fake `nvidia-smi`, a stub python that logs
`simple_rl_loop.py`'s argv): **29 / 29 pass** (`launcher_test.out.txt`).

- M80 (with `--allow-config-change`, the one recorded change) then M81 (without). VH80 is refused before
  `prepared_from_M79.json` exists (exit 9), then runs with `--lr 5e-4 --reapply-optimizer-hparams
  --allow-config-change`; VH81 without the allow. VL is refused before the bring-up's `replay_manifest.json` exists
  (exit 9), then VL1–2 run from `--init-checkpoint run_VLnext/bringup/VL/model.pt --init-optimizer-state checkpoint
  --warmup-steps 0`, never with the allow.
- The replays: VL with `models/s384x10.json`, FL with `models/s256x8.json`, a 32-line sources file (run_VA 48 …
  79 in order); a complete bring-up is not rerun; a partial FL is moved aside first.
- The benchmark parts: the collects at 1,536 games, `--max-plies 64` (M79's average; random-init `s384x10`), the
  trains as one-source replays of VA79; four peak-memory files; an earlier attempt moved aside, its poll file too.
- **The sampler and the gate** (review blocker 1 and the follow-up's blocker A / minor B): the stub python gates
  in-process, and prints the gate line, only for `run` and `replay`, as the pins do. Its gate refuses whenever a sampler
  process exists. Each benchmark part works for 6 s.
  - All four parts pass: 4 / 4 / 3 / 3 samples (collect parts sample from the start, train parts from their gate
    line). There are 0 refusals in the part logs and no sampler is left running.
  - Mutant: the sampler started before the python. It is refused on the first attempt and all 20 retries (21
    refusals, exit 8).
  - Mutant: the collect parts on the gate-line trigger. No sample is taken and `M_collect` exits 1 (the final
    launcher's gives 0).
  - The launcher SIGKILLed mid-part: one sampler before, none 9 s after (it dies with the python). Mutant with the
    pre-fix `while :` loop: the sampler is still running 9 s after (caught).
- Refused (exit 2): MAX_GEN 79 or 116 for M, 61 for VL, ARM VX, an empty MAX_GEN, an unknown stage, NET XL, PART X.
  Refused (exit 9): a `run_config.json` with two changes beyond VI's; `start.json` naming VS.
- With `start.json` naming VE or VW, M80 runs that line's VI recipe in `run_VE` / `run_VW`.
- **Argument for argument against VI's launcher** (`simple_rl_loop.py` argv as logged by both stub pythons):
  - M80 vs VI's VA68, VE80 vs VE68, VW80 vs VW69: identical except the generation, the ten resign tokens and (VA, VW)
    `--allow-config-change`;
  - VH80 vs VA68: additionally the run dir, `--lr 1e-3 → 5e-4` and `--reapply-optimizer-hparams`;
  - VL1 vs VA68: the run dir, `--random-init --model-config models/s256x8.json → --init-checkpoint <replay>/model.pt`,
    `--warmup-steps 500 → 0` and `--init-optimizer-state fresh → checkpoint`.

**The final readiness check** (unmodified; a stub bank holding the final apparatus and the real pinned files; a
faked merge test; `XF_PINW` points all three pin worktrees at the loop pin's real worktree, and under it the HEAD test
accepts any clean checkout, so **the production comparison of HEAD with each pin sha is not exercised**; the check
refuses both overrides on the registered bank): **19 / 19 pass** (`ready_dry.out.txt`).

- READY: everything in place; live `run_VH` / `run_VL` launcher pids and `arms_VL.pid`; a stale `arms_VI.pid`.
- NOT READY: a live `run_VA/launcher.pid` (the main line's run is not exempt); a live `arms_VI.pid`; a process
  running a bank script; an edited `va_vl_rule.py`, `va_vi_rule.py`, `launch_scratch_VL.sh`, `prepare_run_VL.sh`,
  `models/s384x10.json` or ladder3 file; no VI `rule.json`; STOP_ALL; the PR not merged; an unfilled PR number; a
  missing pin worktree; a clean checkout with no built extension.

## What is unverifiable without the GPU

- Stage 0's real rates, ρ and memory peaks (the cost model's inputs) and whether M79's benchmark rate is above the floor.
- Whether the peak-memory sampler and the pins' GPU gate coexist on the real GPU (Stage 0). The dry run proves the
  order (no sampler at any in-process gate), not the gate's real device scan. `M_collect` leaving a non-empty
  `bench/M_collect.poll` tests the shell gate; `M_train` passing its in-process gate with a non-empty
  `bench/M_train.poll` settles the rest. Also unobserved: whether a one-shot `nvidia-smi` beside a running replay
  disturbs it, and whether 2-s sampling catches the true peak of a ≈ 160-update window.
- The real replay at `s384x10` scale: its wall (the bring-up charge), its disk per window, its memory, and whether VL0
  is anywhere near VA79 (the gate's premise). The CPU toy proves the flags and records, not the outcome.
- The real loop with an `s384x10` net under resign (the resign share band is a guess at a stronger / weaker net).
- `bt4_node_odds_match.py` playing an `s384x10` checkpoint on the GPU (the CPU load test at the ladder pin passed).
- Whether everything fits on disk (Departures 8), and how the real loop and replay fail when the disk runs out
  mid-write. The dry run simulates it with a failed phase and a dropped free-space reading; the driver's exit 9
  depends only on the free space it reads after the failure.
- The readiness check's HEAD-equals-pin comparison and its `gh` merge test on the real bank (dry runs override both).

## Confounds and limits

- **VL's replay rows are VA's** (non-resign, `s256x8`-generated); its first collect plays the RAW replay weights, not the
  average (the documented hand-off); VL's loop rows are its own from VL1 on.
- **VL is read at K ≈ 8–14 generations** against M's 36: an equal-cost reading, not equal data or equal generations.
  HARM is "at this horizon".
- **VH's learning rate is halved for both the trunk and the value head** (the value head stays at ×0.25 of the lr);
  a VH word cannot separate the two.
- **The main line's own reading (M112–115 − M79) is confounded** with resign, which enters every line at generation 80,
  and with the loop-pin change at the same generation (`5bc99931f` → `4acb64300`; 20 collect settings differ, the 15
  Stockfish keys off). The cross-check proves the realised values, not code identity.
- **VL's train cost may be under-charged.** `m_L` comes from stage 0's one-window replays of about 160 updates.
  `trainer_wall_seconds` includes fixed start-up (graph warm-up, window load), which is a larger share of a short window
  and pulls `u_M / u_L` toward 1. VL may therefore get slightly more than equal cost. Train is about 12–20 % of a
  generation's cost, so the bias is small, but it favours the arm. The cost model is not changed; the report prints the
  bring-up's own count-model charge (`updates × m_L`) beside its measured wall.
- One trajectory and one seed per line; the four generations average snapshot noise, not seed variation.
- The rung is chosen from the final nets' pilots; all lines are read on the same rung, so the choice cannot favour a line.

## Amendment 1 (2026-12-12): the stage-0 stop, and the re-launch as VL2

Registered in PR #1962. Nothing here was launched; the coordinator installs and starts it.

### What stopped

The registered apparatus (PR #1945) was installed and launched at 22:03. It ran stage 0's four parts on the GPU:

- **The sampler and the pins' gate coexisted.** Every part returned rc 0, every poll file is non-empty, and
  `M_train`'s in-process gate line is in its log.
- **Then the driver stopped with exit 13** at 22:13:38:
  `replay settings M_train FAILS: realised_differs empty; L_train FAILS: realised_differs empty -> REPLAY SETTINGS INVALID`.
- Nothing else ran. `run_VH` and `run_VL` were never created, and the waiter exited.
- The stopped output directory `run_VLnext/` stays in the bank untouched, as evidence.

### Why

- **The check could not pass.** The stage-0 settings check (added for the first review's MINOR 1) required
  `realised_differs == []`. A one-source replay cannot meet that:
  - At the replay pin, the realised `presentations` reading is the largest count in the sources' presentation
    histograms.
  - With one window, no row is presented twice. Both real manifests show one source, planned 1, histogram `{"1": 84837}`.
  - So both real manifests carry exactly `[{"flag": "presentations", "realised": 1, "requested": 2}]` and nothing
    else.
- **The 32-source bring-up check is unaffected.** Its realised maximum is 2.
- **The dry runs hid it.** The stub manifests were not shaped like real one-source output: they carried `[]`.

### What changed (and nothing else)

1. **Stage 0's settings check** accepts `realised_differs` equal to exactly that one entry (requested 2, realised 1),
   and nothing else: an empty list, a second entry or a different entry all fail. The bring-up check keeps `== []`.
   Every other clause is unchanged.
2. **M79's benchmark rate floor is 24,000 simulations / s** (was 32,000; see the evidence below). Below it, stage 0
   still moves its parts aside and exits 1 (retryable).
3. **Names:**
   - The driver's log prefix is `VL2:`, its pid file `arms_VL2.pid`, its output directory `run_VL2next/` and its launcher
     log `launch_VL2.out`.
   - The bank's installed files are never overwritten, so every changed file gets a new name, following the
     VS → VS2 → VS3 precedent.
   - Stage 0 is re-run from scratch by the amended driver (≈ 12 GPU-minutes). The stopped attempt's readings are not
     reused.

| Bank file | Status | Why | sha256 |
|---|---|---|---|
| `run_VL2.sh` | new (from `run_VL.sh`) | output dir, log prefix, pid file, launcher log; the file names below; `CHECK_SHA`; passes `START=$OUT/start.json` to the unchanged prepare; the floor's log text | `820104494fbb48ed2a3c6ee4240d813cc6d415341d9648184a83425ad85ae6a1` |
| `check_VL2_ready.sh` | new (from `check_VL_ready.sh`) | the changed file names and their sha256s, `arms_VL2.pid` exempt, `REC_PR=1962` | `68588da27fbff5b9ba6a0eaff8c0dbc85983a11a839729ffb2a3c1a95cec1da4` |
| `va_vl2_rule.py` | new (from `va_vl_rule.py`) | the stage-0 check (1), the floor (2), `OUT = run_VL2next`, the `VL2:` prefix in the GPU-hours reading | `4f8109186d78ca3b89469c60534b140acf2a0e1520d03db4f0c120c73163a62f` |
| `launch_scratch_VL2.sh` | new (from `launch_scratch_VL.sh`) | `OUT=$BANK/run_VL2next` (hard-coded; the bring-ups and VL's init checkpoint live there) and comments | `f0060099a980332e8811d0c83d60d29a9b1e16a0ce174d487af23e228d0e9c4c` |
| `prepare_run_VL.sh` | **unchanged, byte-identical** (`2f070b4b…`) | its `START` default names `run_VLnext/start.json`; the amended driver passes `START=$OUT/start.json` | `2f070b4bf38acc3fc1d42a9cfb981ebb9cb39d4f4434c3371e09b2241cd89835` |

**One departure, stated.** The prepare's own comment calls `START=` a dry-run override. Nothing in the file enforces
that, and the amended driver passes it on the registered bank so the prepare stays byte-identical and reads this run's
own `start.json`, not the stopped attempt's. That use is not exercised by a driver dry run, whose prepare is a stub;
the earlier prepare dry run (17 / 17) exercised `START`.

The imported rule files, the ladder3 file and both model specs are unchanged. The readiness check pins the same
sha256s. The run directories `run_VH` and `run_VL` keep their names; neither exists.

**For the waiter:** the arm is **VL2**.
- Start `./run_VL2.sh` by its absolute path.
- Its lines in `arms.log` start `VL2:`. The terminal line is `VL2: finished: …` or one of `VL2: STOPPED …`,
  `VL2: INVALID …`, `VL2: REFUSED …`, `VL2: PAUSED …`.
- Exit codes and the retry policy are unchanged.

### The stopped attempt's real stage-0 readings (reported; NOT reused)

| Reading | Value |
|---|---|
| collect rate, M (VE79) / L (random-init `s384x10`) | 33,292 / 20,911 simulations / s (ρ 0.628) |
| train rate, M / L | 5.70 / 4.98 updates / s |
| derived R_L, m_L | 22,298 / s, 0.1628 s / update |
| peak GPU memory, M_collect / L_collect / M_train / L_train | 9,296 / 11,538 / 6,375 / 10,034 MiB (ceiling 30,500) |

These are from the attempt that stopped. VL2 measures stage 0 again and seals its own `bench.json`.

ρ (0.628) is above the cost table's range (0.33–0.50), and u_L / u_M (0.873) is far above its range (0.31–0.45). If
VL2 reads the same, the arm's per-generation cost is below the registered estimate. That changes how many
generations VL gets (K is measured), not the rule.

### The floor (evidence)

- **The benchmark runs systematically slower than a loop generation.** It is a 1,536-game collect capped at 64 plies,
  and its 105 active seconds include the process and CUDA-graph start-up. The poll file shows about 8 s of ramp to
  full memory.
  - The real benchmark read **33,292** for VE79.
  - The 36 loop generations 68–79 of VI's three lines read **35,555 ± 510** (sd; range 34,536–36,425), by the same
    formula from their own `stats.json`.
  - The benchmark is therefore **0.936 ×** the loop.
- **32,000 is only 4 % below the one real reading.** At the loop's relative spread (1.44 %), 32,000 is 2.7 sd below
  33,292. A rerun would trip it now and then, and each trip costs a retry of about 12 GPU-minutes.
- **The floor exists to catch the starved regime (≈ 12,000 / s).**
  - 24,000 is 2× the starved rate and 28 % below the real benchmark reading (about 18 sd).
  - A benchmark at 24,000 would be 30 % below anything VI's lines produced in the loop. That is no longer the parallel
    regime.
- The upper report-only bound (40,000) is unchanged.

### Proved on real data (CPU only; the bank read-only, nothing run from a bank path)

`real_artifacts_check.sh` / `.out` (under `source/…/amendment1/`) runs every check that reads a real artefact, against
the real artefacts that exist now. It uses a scratch directory of symlinks to the bank's entries (the stopped
`run_VLnext` excluded) plus a scratch copy of the stopped attempt's stage-0 outputs as `run_VL2next/bench` (manifests,
stats, logs, polls, peaks; no weights, shards or games).

- **The amended `bench-seal` on the real outputs:**
  - It passes, sealing `bench.json` with exactly the readings above: M 33,292 and L 20,911 simulations / s, ρ 0.628,
    M 5.70 and L 4.98 updates / s, R_L 22,298, m_L 0.1628, the four peaks, `rate_above_report` false, verdict OK.
  - A second call re-derives and agrees.
- **On both real manifests:**
  - The bring-up form of the check (`== []`, kept) fails on exactly `realised_differs`; the stage-0 form passes.
  - The one source is VA79's collect, its `manifest_sha256` equal to the file's sha256 now.
  - `model.pt` and `model_avg.pt` (the stopped attempt's files, hashed read-only) match their seals.
- **The gate's inputs:**
  - `net VA79` and `net VE79` hash to their seals. The guard refuses VW79, VA48 and VA78, as it should.
  - `plan-gate` lists the 16 VL0 / FL0 cells.
  - `reads` lists VI's 8 sealed VA79 gate cells; all 8 pass `anchor_rule.check` with the driver's exact arguments.
- **The bring-ups' 32 sources:** run_VA 48–79's collect manifests are all present. Generations 49–79's train summaries
  carry the updates the windows must equal (318–338 each, 10,144 in all), and VA79's train settings are present.
- **`need-gib`** gives 99.5 (main line VE).
- **Found and NOT a defect of the run: `vi-decision` and `start` fail under this CPU interpreter.**
  - Under the lint python, VI's `rule.json` differs from its re-derivation in the last floating-point digits, and the
    check compares exactly.
  - The live driver ran the same check under the production venv at 22:03:46 and passed (its first-start line in
    `arms.log`), and VL2 runs it under the same venv.
  - For the checks above that need `start.json`, the stopped attempt's own `start.json` (same VI decision, same VE79
    and VA79 seals) was copied in.
  - The fragility (an exact float comparison across interpreters) is recorded here and not changed by this amendment.
- **Not runnable yet:** any check of a loop generation (none exists), the bring-ups' full `replay-valid` (no bring-up
  exists), and the cells. Their inputs that exist were checked above.

### Re-run on the final VL2 files (stubs now shaped like real one-source output)

The stub's one-source replays now carry the real `realised_differs` entry and an all-ones histogram, so the old check
fails on them as it did on the GPU.

- **`stage0_rerun.sh` / `.out`:** **13 / 13 pass.** The happy path; the stage-0 scenarios of both scenario files (rate below the floor (now 20,000) and its rerun, memory over the ceiling, a tampered `bench.json`, rate above 40,000, wrong replay settings, a dirty pin). New cases: a stage-0 replay with a second `realised_differs` entry (13), one with none (13), a 32-source bring-up carrying the one-source entry (13: the bring-up check keeps `[]`), a rate of 25,000 (sealed; the run goes on) and 23,000 (exit 1, 8 parts moved aside).
- **The launcher harness, all cases:** **29 / 29 pass** (unchanged cases; the bench and bring-up paths now under `run_VL2next/`).
- **Readiness:** **19 / 19 pass.**
- **Mutants of `va_vl2_rule.py` that touch stage 0 or this amendment:** **15 / 15 caught** with the 17 stage-0 probes. They are: accept any `realised_differs`; accept nothing (the old `== []`); accept a superset of the entry; stage 0 run with the bring-up form; the bring-ups accepting the entry too; the floor back at 32,000; the floor at 22,000; and the 8 earlier stage-0 mutants.
- **Byte check:** every bank the re-run ran holds the five final VL2 files byte for byte.
- **Not re-run:** the full scenario and mutation passes. Nothing outside stage 0, the names and the floor changed:
  `diff` against the VL files shows only the lines listed above.
