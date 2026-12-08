# 2026-12-08: RL — arm K's generation-15 collapse: the one-generation shadow-retrain screens (**reported only**; no rule)

Parents: [arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md) and its
[extension](2026-12-07-rl-scratch-gumbel-k-extension.md). K's step 15 was −257.6 [−304.5, −217.6]. This note collects,
in one table, every shadow-retrain screen of that phase run on 2026-12-07/08. It is a retrospective note of screens
already run: nothing here was registered, no cell has a rule, and none is a verdict. The screens informed the
designs of [arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md) and
[arm S](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md); those records quote some of these cells, and their
own verdicts stand on their own deciding matches.

## Method

- **Shadow retrain**: each cell copies arm K's sealed stages into its own run directory
  (`run_K_stab/<cell>/loop`) and re-trains generation 15. It starts from K14's final weights and optimizer state, on
  the same generation-15 games and the same window, with **one** change from the live recipe. Live recipe: NAdamW,
  rate 1e-3, value loss weight 1, value-head rate × 1, gradient clipping `--grad-clip zclip` (adaptive, no fixed
  maximum norm), seed 2026120601.
- **Reference**: K15's update-125 snapshot (sha256 `50dd3b06…`). It is the last point of the live phase known to be
  healthy: the live final lost to it by 256.2.
- **Match**: 400 games at 100 sims, the loop's paired openings and seed 2026120602, the cell's final net (or average)
  as candidate. Read from `run_K_stab/<cell>/match_vs_*/results.jsonl`; the printed lines are in `run_K_stab.log`.
  Values are quoted as the arena printed them, rounded from the unrounded estimate. `results.jsonl` stores two
  decimals, so a stored x.x5 can print either way (e.g. `lr03`'s upper bound is stored 94.25 and printed 94.3).
- **Pins**: most cells ran at `c39ae7857` (arm V's pin, which has the optimizer, optimizer-state, value-head-rate and
  clip flags). The in-loop averaging cells ran at `e3a60b112` (`wavg_tail`, `wavg_ema996`) and `5bc99931f`
  (`wavg_tail2`). All records show `dirty: false`.
- **Reproduction check**: the two control retrains (`snaps`, `ctl220`) reproduce the live final's held-out value NLL
  (0.6345) exactly, as do the three in-loop averaging cells for their raw weights.
- Cells run in the gaps between the stages of K's extension and of arms V and S. They write only under `run_K_stab/`.

## Results (each cell against K15's update-125 snapshot unless stated)

"held-out v" is the cell's raw final on K15's own held-out games (the loop's 5 % split). The live final reads 0.6345.

| Group | Cell | One change from the live recipe | Elo [95 %] | held-out v |
|---|---|---|---|---|
| reference | live K15 final | none (from `run_K_mid/match_g0015_mid_vs_final`, sign flipped) | **−256.2 [−303.8, −215.5]** | 0.6345 |
| reference | `ctl220` | none; the snapshot at update 220 of an identical retrain (match dir has no `DONE` marker; 400 games played) | −22.6 [−56.4, +10.7] | (0.6345 final) |
| seed / state | `seed2` | `--seed 777` | **−338.0 [−392.9, −293.7]** | 0.6436 |
| seed / state | `nfresh` | fresh NAdamW state, 25 warm-up steps (rate 1e-3) | −118.1 [−155.9, −82.9] | 0.6100 |
| rate | `lr03` | rate 3e-4, optimizer state kept (`--reapply-optimizer-hparams`) | +60.5 [+27.9, +94.3] | 0.5938 |
| rate | `nfresh03` | fresh NAdamW, rate 3e-4 | **+96.2 [+63.5, +130.6]** | 0.5927 |
| rate | `nfresh01` | fresh NAdamW, rate 1e-4 | +82.3 [+50.2, +115.8] | 0.5917 |
| optimizer | `muon1` | Muon, fresh state, `--lr 1e-3` at the default matrix multiplier (× 20): matrices 2e-2, everything else 1e-3 | −200.2 [−245.1, −160.7] | 0.6068 |
| optimizer | `aurora1` | Aurora, fresh state, `--lr 1e-3`, default multiplier: matrices 2e-2, everything else 1e-3 | −299.6 [−348.9, −258.5] | 0.6316 |
| optimizer | `muon03` | Muon, fresh state, `--lr 3e-4`, default multiplier: matrices 6e-3, everything else 3e-4 | +60.5 [+27.2, +95.0] | 0.5906 |
| optimizer | `aurora03` | Aurora, fresh state, `--lr 3e-4`, default multiplier: matrices 6e-3, everything else 3e-4 | +64.1 [+32.4, +97.0] | 0.5877 |
| rate split | `muon_m20e3_a3e4` | Muon, fresh state: matrices 2e-2 (× 66.667), everything else 3e-4 | −180.6 [−221.2, −144.0] | 0.6047 |
| rate split | `muon_m6e3_a1e3` | Muon, fresh state: matrices 6e-3 (× 6), everything else 1e-3 | −46.3 [−82.0, −11.5] | 0.6044 |
| rate split | `aurora_m20e3_a3e4` | Aurora, fresh state: matrices 2e-2 (× 66.667), everything else 3e-4 | −78.6 [−111.8, −46.8] | 0.5906 |
| rate split | `aurora_m6e3_a1e3` | Aurora, fresh state: matrices 6e-3 (× 6), everything else 1e-3 | −31.4 [−63.8, +0.5] | 0.6073 |
| clip | `clip15` | adds a fixed maximum norm 1.5 to the live zclip (`--zclip-max-norm 1.5`) | −156.6 [−194.9, −121.6] | 0.6235 |
| value | `vhead005` | value-head rate × 0.05 | +9.6 [−22.0, +41.2] | 0.6005 |
| value | `vhead010` | value-head rate × 0.10 | +5.2 [−27.3, +37.8] | 0.6004 |
| value | `vhead025` | value-head rate × 0.25 | +18.3 [−14.2, +51.0] | 0.5986 |
| value | `wdl010` | value loss weight 0.10 | +20.9 [−12.2, +54.3] | 0.5947 |
| value | `wdl025` | value loss weight 0.25 | +65.9 [+32.2, +100.9] | 0.5919 |
| value | `vboth010` | both at 0.10 | +46.3 [+12.0, +81.5] | 0.5996 |
| value | `vboth` | both at 0.25 (arm V's settings) | +63.2 [+29.2, +98.5] | 0.5919 |
| average (snapshots) | `snaps_swa_from25_n13` | uniform mean of the live phase's 13 points (updates 25, 50, …, 300 and the final) | +78.6 [+44.8, +113.9] | — |
| average (snapshots) | `snaps_swa_from150_n8` | uniform mean of the 8 points from update 150 | +22.6 [−8.5, +54.1] | — |
| average (snapshots) | `snaps_ema07` | exponential mean of the 13 points, decay 0.7 per point | +9.6 [−23.9, +43.1] | — |
| average (in loop) | `wavg_tail` | `--weight-average tail` (uniform mean of every update), pin `e3a60b112` | +83.2 [+48.9, +119.2] | (raw 0.6345) |
| average (in loop) | `wavg_ema996` | `--weight-average ema --weight-average-decay 0.996`, pin `e3a60b112` | +81.4 [+47.8, +116.5] | (raw 0.6345) |
| average (in loop) | `wavg_tail2` | tail at the merged pin `5bc99931f` (arm S's launch gate; same `model_avg.pt` sha256 `0222c485…` as `wavg_tail`) | +83.2 [+48.9, +119.2] | (raw 0.6345) |

Generation 16, retrained from K15's (collapsed) final on K's generation-16 games with 12 snapshots
(`run_K_stab/snaps16`). Against **K16's final** (sha256 `d6bf89ff…`), unless stated:

| Cell | Candidate | Elo [95 %] |
|---|---|---|
| `avg15` | generation 15's 13-point uniform average (`snaps_swa_from25_n13`) | **+213.6 [+177.1, +254.9]** |
| `snaps16_last_uniform_n13` ("g16uniform") | uniform mean of generation 16's 13 points | +157.7 [+121.6, +197.2] |
| `snaps16_all_uniform_n26` | uniform mean of both phases' 26 points | +176.1 [+140.7, +215.3] |
| `snaps16_ema09_carried` | exponential mean over both phases' points, decay 0.9 per point, carried across the phase boundary | +199.1 [+162.3, +240.4] |
| `snaps16_all_uniform_n26` vs g16uniform | — | −25.2 [−58.8, +7.9] |
| `snaps16_ema09_carried` vs g16uniform | — (arm S's averaging-mode decision: LB95 not > 0 → tail) | +20.9 [−10.5, +52.6] |

Prepared but never run: `lr05`, `cos`.

## What the table shows, and what it does not

- **The collapse is not specific to the live seed.** A second seed collapsed harder (−338.0). An identical retrain was
  still near the snapshot at update 220 (−22.6), so the live damage came in updates 220–319.
- **A lower rate removed it in every form tried**: NAdamW with its state kept (+60.5) or fresh (+96.2 at 3e-4, +82.3
  at 1e-4), and Muon and Aurora at `--lr 3e-4` (matrices 6e-3, the rest 3e-4: +60.5, +64.1).
- **At `--lr 1e-3`, every optimizer collapsed at the default matrix multiplier (matrices at 2e-2)**: NAdamW fresh
  −118.1 (NAdamW has no matrix split), Muon −200.2, Aurora −299.6.
  - For Muon and Aurora the matrix rate tracks the damage. With matrices at 2e-2 and the rest at only 3e-4, both were
    still resolved worse than the snapshot (Muon −180.6, Aurora −78.6).
  - With matrices at 6e-3 and the rest at 1e-3 they did not collapse: Aurora −31.4 [−63.8, +0.5], Muon −46.3
    [−82.0, −11.5]. Both are below the snapshot, Muon resolved so, but neither is a collapse.
- Adding a fixed maximum norm of 1.5 to the live zclip did not prevent it (−156.6).
- **Gentler value training also removed it.** No value cell was resolved worse than the snapshot. The three with
  LB95 > 0 all lower the loss weight: 0.25 alone, both at 0.25, both at 0.10. The loss weight at 0.10 alone read
  +20.9, not resolved.
  - The head-rate-only cells read +5.2 to +18.3, none resolved from the snapshot.
  - The cells are paired by opening, so they can be compared head to head. In the [arm V verdict](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md) the
    head-to-head differences computed between value cells reached z 1.98 at most (`wdl025` − `vhead025` z 1.95,
    `vboth` − `vhead025` z 1.98). This screen does not
    rank loss weight above head rate.
- **Averaging the live phase's weights removed it without changing the training.** The in-loop uniform or
  exponential average of every update scored +81 to +83 over the snapshot. The 13-point snapshot average scored +78.6,
  and late-only or fast-decaying averages less (+22.6, +9.6). On generation 16, every average beat K16's raw final by
  +158 to +214.
- **Held-out value NLL ranks the extremes but not the middle.** The worst cells have the highest NLL (seed2 0.644,
  live 0.6345, aurora1 0.632). Among cells within 0.59–0.61, Elo ranges from −200 (`muon1`, 0.607) to +96 (`nfresh03`,
  0.593).
- **Limits**:
  - one generation, one seed per cell, one 400-game match each (about ±35 Elo);
  - cells were added as results came in, so the set is selective; with about 30 intervals, one or two would miss
    their true value by chance alone;
  - each reference is a snapshot of the same phase, not a fixed external opponent;
  - a cell that prevents one collapse in one phase does not show that it improves a multi-generation loop. Arms V and
    S test two of these changes over several generations under their own registered rules.
