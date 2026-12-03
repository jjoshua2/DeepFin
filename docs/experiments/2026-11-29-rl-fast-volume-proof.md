# RL: fast-game volume proof, two generations from the SL base (launched 12-01; `HOLD_RECAL_G1` disposed 12-02 by Amendment 2; G1 read 12-03: step-1 bar met; `HOLD_COLLECT_G2` disposed 12-03 by Amendment 3: proceed on the full pool, rule unchanged)

**Generation 1 read 2026-12-03: step-1 bar MET.** G1 vs the SL base reads +19.22 [+14.84, +23.59] at 64 sims over
12,800 games, so the run continues to G2. See the [G1 verdict](2026-12-03-rl-fast-volume-g1-verdict.md). G2 is unread.

Bank: `~/chess-artifacts/operations/rl-fast-volume/` (new, prefix `FV/`). Read only: the LR re-raise bank (its verdict,
gates, deciding reads and the chosen arm's fit), the wide-window bank (`W_baked.pt`, `fits_W`, W's raw phase-4 model),
the gen-3 bank (`pool_G3`, G3's train record, `rt_fidelity_a1.py`), the no-rescale bank (`rt_check.py`, `RO_baked.pt`),
the value follow-up's `common23/`, deep/fast phase A's `collect_C` manifest and phase B's `stage2_flags.sh`, the pilot's
collect, `sl_base.pt`. Pin `d08b03adb`.

**Revision 1 (11-29, after the non-author review of #1570).** It folds in that review's three notes: the LR rule now
also requires E > 0 (note 1; new launcher and `SHA256SUMS` hashes below, harness rerun); the A3 branch's cost and the
reason it still runs (note 2); the shared-seed near-miss figure (note 4). **The start point will be fixed by an
amendment:** this record starts from the SL base with the LR verdict's arm. Whether it should instead start from the
pre-cooldown line ([pre-cooldown generations 2–6](2026-11-29-rl-precooldown-gen2.md)) is decided by an amendment after
that chain and the LR verdict are read. Until then the start point is the SL base, as written.

**Revision 2 (11-29, the idle rule for a desktop in use).** The LR run stopped at 22:33 EST on 4.2 GB of ordinary
desktop GPU memory (browser, chat, launchers; no game), and the guard's 4096 MiB cap on `idle_mib` blocked an honest new
release line. `gpu_guard_fv.sh` takes the same rule as the LR bank's amendment (made separately, by another author).
Three numbers change and nothing else:
- the `idle_mib` sanity cap goes from 4096 to 6144;
- the accepted memory band goes from [idle − 512, idle + 512] to [idle − 512, idle + 1536];
- utilisation over the same 5 samples must be < 20 %, not < 10 %.

The baseline is still the operator's release line; a re-guard never re-measures it. The guard, `SHA256SUMS` and the
launcher's `SUMS_SHA` / `GUARD_SHA` lines change (hashes below). The margin left against the measured peaks is stated
under GPU below.

## Amendment 1 (12-01): the start point

Revision 1 deferred the start point to an amendment, to be written after two things were read: the LR verdict (#1573,
merged `e5e8048b7`) and the pre-cooldown chains (arm C in #1574, merged `2e6bdcf1a`; arm D in the PR adding this
amendment).

**Decision: the start point stays the SL base, as written.**
- **Why:** neither pre-drop arm passed its generation 2, and both sit below the SL base after two generations:
  - C2 vs C1: −3.66 [−9.11, +1.78]; D2 vs D1: −6.43 [−11.70, −1.16];
  - vs the SL base: C2 −12.45, D2 −15.71.

  See [the chain record](2026-11-29-rl-precooldown-gen2.md#overall-verdict-both-arms-read-2026-12-01).
- **Nothing else changes:** no launcher, pin, seed, dose or threshold changes. The launcher is still
  `313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300` and `SHA256SUMS` is still
  `01c0e8a8195aa9fb22bbd3f8c40994951a5fc7009d9840fc0e81324ac5eb17c5`; both were re-hashed against the bank on 12-01, and
  every listed file verifies.

**The LR arm is L3** (`LR_ARM` = `arm=L3 pr=1573`), by the registered rule:
- L3 read +5.74 [+0.82, +10.66] vs W (success), and L10 read −8.97 [−14.26, −3.69] (damage).
- `FV/lr_arm_fv.py` was run read-only on a scratch `LR_ARM` file (CPU, stdlib only) against the LR bank's run and W's
  fit. It printed `"arm": "L3", "pr": 1573, "peak": "9e-06", "floor": "3e-06", "schedule": "cosine-phase"`, with both
  gates passing and `qualifies` L3 true / L10 false. The anchor fit is the LR bank's `fits_L3/recal_final.json`
  (sha256 `9f862be4…`, T 0.6296, b −0.4193).
- The same script given `arm=L10` refuses with exit 2.
- Nothing was written to this bank. The operator writes `LR_ARM`, `FV_GO` and the release line after this amendment
  merges.

**Operational note (facts; no rule change).**
- **Two different gates apply.**
  - At the pin, `simple_rl_loop.py run` (training) and `arena_standard.py` (seats) run
    `chess_anti_engine/utils/gpu_gate.py` before GPU work. That gate allows at most 3,894 MiB (the largest banked idle
    reading, 3,382, plus 512, because `GPU_IDLE_BASELINE` does not exist) and requires utilisation < 10 %.
  - `simple_rl_loop.py collect` does not run that gate. Its only `require_gpu_idle` call is in the `run` subcommand
    (`scripts/simple_rl_loop.py:541-542`). In arm D's run, `collect_G2.log` has no `gpu_gate` line, while `train_G2.log`
    and the arena seat logs have them.
  - So bench and collect steps are held only by `gpu_guard_fv.sh` (idle_mib + 1,536 MiB, < 20 %).
- **What that means for a launch.** A launch above the gate but inside the guard proceeds through Stage 0 and G1's
  collect (about 16 h). It is then refused at G1's training or at its first arena seat, with launcher exit 8; a refused
  seat is left PARTIAL with zero games and must be moved aside as the launcher's message says. Arm D of the chain record
  hit the seat case once. Launching inside the gate avoids this.
- At 06:45 EST 12-01 the GPU read 3,832 MiB at 0 %, inside both, so the planned launch is unaffected.

**Disk.** The record states no total disk need. Its launcher's floors are 10 GiB free before each bench, 40 GiB before
each collect and 20 GiB before each retarget (exit 88). An estimate from the measured stock collects at this pin:
- a stock 27,955-game collect used 7.85 GB (7.31 GiB, allocated blocks) for 2.82M rows (`pool_G2` of the chain's arm C);
- G3's retargeted pool used 7.90 GB (7.36 GiB) for 2.85M rows;
- an arm dir uses about 1.9 GB.

At the registered dose of about 1.78M stored rows per generation that comes to **about 12.6 GB per generation and about
25 GB for both**, with Stage 0 and the reads under 1 GB. The components are about 5.0 GB for the collect, 4.9 GB for the
retarget, 0.4 GB for the game log and 1.9 GB for the arm dir; scaling the whole earlier estimate gives the slightly larger
12.6, which is kept as the bound. At the row cap of 2.5M per generation it is **about 33 GB**.

About 60 GiB (63.4 GB) was free on 12-01. **That covers the registered dose.** Even at the row cap, about 47 GB (44 GiB)
would remain before G2's collect, above its 40 GiB floor, provided nothing else writes to the disk meanwhile.

## Amendment 2 (12-02): `HOLD_RECAL_G1` is disposed — PROCEED, with nothing changed

**State.** The proof launched on 12-01. Stage 0 chose fast sims 8 and 317,000 games per generation (`run/choice.json`).
G1's collect finished at 21:58 EST: 317,000 games and 2,515,881 rows, with every `collect_check_G1.json` check passing.
Retarget, rt_check, rt_fidelity and plan passed. G1 trained 4,670 updates (`train_G1.exit` 0), and the take-effect and
settings checks passed. The panel gate passed: raw outcome NLL 0.7302 vs the SL base's 0.7780 on the frozen stock panel.
Then `bounds_1` exited 1 at 11:05:52 EST 12-02 and wrote `run/HOLD_RECAL_G1`:

| fit (vs the SL base, on pool_G3's hold-out, 139,949 rows) | T | b | R1 |
|---|---:|---:|---|
| anchor: the LR bank's `fits_L3/recal_final.json` (`9f862be4…`) | 0.6296 | −0.4193 | box T [0.3965, 1.5882], b [−0.8387, +0.4193] |
| G1 mid snapshot, step 2,335 | 0.5765 | **+0.6097** | T in, **b out** |
| G1 step 4,670 = final (`fits_G1/recal_final.json`) | 0.5914 | **+0.5100** | T in, **b out** |

R2 (stability, final vs mid) passes: |Δ ln T| 0.0255 and |Δb| 0.0997, both ≤ 0.1363 (= 0.10 × 1.3634, L3). The miss is
on b alone, at both snapshots.

**What R1 was for.** It is a sanity box around the fit of a net trained by the same recipe at the same rate from the
same start (Guards, "Recal gate"). Confound 4 names the weakness: G1's anchor is a different run's fit. A miss is
registered as "the owner decides" (`HOLD_RECAL`: "this generation is not baked or played until the owner decides; no
threshold changes in flight"). It is not a failure verdict.

**The decision is made with no match result in hand.** On 12-02, after the bake-play run finished, `run/` held none of:
- `contrast_G1_SL.json`;
- `decision_1.json`;
- `G1_baked.pt`;
- the `arenas/` seat directories;
- `FV_DONE`.

Codex's completion check at 16:30 EST and its 17:36 check (`~/chess-artifacts/operations/codex-gpu-20261202.md`) record
the same absences.

**Decision (12-02, the coordinator as the owner's delegate: experiment decisions were delegated on 11-27 and again on
12-02): PROCEED.**
- Bake G1 with its own final fit, exactly as the launcher already would: T `0.5914348960047238`, b `0.5100100994110106`.
  This is `fits_G1/recal_final.json["cli"]`, which `bake_arm` reads.
- Then play the registered reads.
- The strength rule (`rule_fv.py`), every threshold, seed, size and the G2 gate stay UNCHANGED. No bound is widened and
  no fit is replaced.

Reasons:
- T is inside the box, and both snapshots agree (R2), so the fit is stable rather than broken.
- The mechanism reading below points to a different value-target distribution, a named and testable cause, not to a
  launch error.
- Today's bake-play step 1 verdict ([record](2026-12-01-rl-value-bake-play-and-raw-init.md)) found the bake to the SL
  scale worth about 20–25 Elo in play on outcome-only nets. The registered recipe (bake with the generation's own fit)
  is therefore the best-supported way to play G1.

**Mechanism reading for the miss (a HYPOTHESIS, not established).** The bake applies
`softmax(logits / T + [0, b, 0])`.
(`scripts/fit_value_recal.py`: b is added to the draw logit after the temperature).
- After sharpening by T, the same-recipe stock net L3 needs b = −0.42. That correction REMOVES draw mass to match the
  SL base.
- G1, at nearly the same T (0.591 vs L3's 0.630), needs b = +0.51. That correction ADDS draw mass.
- So, **relative to the same-recipe stock net at nearly the same temperature**, G1's tempered value head puts less draw
  mass on stock positions than the SL reference wants. Because T itself moves the draw mass, the sign of b alone does
  not show that G1's RAW head predicts fewer draws than the SL base in absolute terms. Neither net's raw draw
  probabilities on the panel are banked; they were not measured for this amendment.

Candidate cause: G1's outcome-only value target comes from 8-sim fast games, which draw far less often than the 64-sim
games of the panel and of every earlier pool. All of the numbers below were computed on CPU from banked files only.

| pool | played by, search | games | draw rate (games) | draw share (stored rows) | collect manifest |
|---|---|---:|---:|---:|---|
| pool_C (deep/fast phase B) | `kC_baked.pt`, stock 64 sims | 27,955 | 0.501 | 0.517 | `f5ba4cb3…` |
| pool_G3 (the panel's source) | `RO_baked.pt`, stock 64 sims | 27,955 | 0.505 | 0.514 | `d4b72b87…` |
| **fast-volume pool_G1** | `sl_base.pt`, 8-sim fast plies, 64-sim full plies at p = 0.08 | 317,000 | **0.337** | **0.355** | `e3f9a3af…` |

- Draw rates come from each collect's `games.jsonl` (`result` field; the row share weights each game by its `rows`).
  The 0.337 matches `collect_check_G1.json`'s `decisive_rate` of 0.6628.
- **The SL base's draw prior is wrong for these games.** The 12-01 draw audit scored each pool's collecting net's
  stored root WDL against the realised outcomes:
  - fast-volume rows (SL base; 230,435 rows, 29,402 games): predicted draw mass 0.449 vs realised 0.363, **+8.6
    points**;
  - pool_G3 (RO): 0.524 vs 0.522;
  - pool_C (kC): 0.528 vs 0.521.

  Sources: `~/chess-artifacts/draw-audit-20261201/out/calib_FV.json` [`0763e69c`], `calib_G3.json` [`e697d1ff`],
  `calib_C.json` [`6a346bce`]. An outcome-only head trained on these rows should therefore move its draw mass down
  relative to a stock-trained one. That is the direction of the G1 − L3 difference in b.
- **The fits:** mid b +0.610 → final +0.510, with T 0.577 → 0.591. b moved back toward the anchor over the cosine's
  second half and stays positive. The fitter's own objective is cross-entropy against the SL base's WDL, not outcome
  NLL. It fell 0.6272 → 0.5742 at the final.
- **The panel:** G1's RAW outcome NLL on the stock panel is 0.7302, against the SL base's 0.7780 (Δ −0.0478; 139,949
  rows, 1,367 games; `panel_G1.check.json`). For scale, G3 moved the same panel 0.7487 → 0.7071 from RO. Whatever
  its draw mass, G1 fits stock outcomes better than its start. The baked G1's outcome NLL on the panel was
  not computed.
- **Not excluded:**
  - the L3 rate acting on a different row distribution;
  - fewer TB-adjudicated games (0.48 of games vs pool_G3's 0.55);
  - a different position mix (7.9 stored rows per game, all at full-search plies, vs about 100 per stock game).

  Nothing here is an intervention, so the cause stays a hypothesis.

**Confound 6 (new, for the verdict): G1's value labels come from weaker, 8-sim play.** Its value target has a different
draw rate (0.355 of rows) from the 64-sim panel and reads (about 0.42–0.51). The bake maps G1 back to the SL base's scale
on stock rows, by construction. If G1 fails the strength rule, this is a named candidate cause beside "fast games do not
give enough signal". The two are to be separated by the mechanism rule: read G1's **raw-policy regret** (the lineage
bank's deep-SF raw-policy reading) and its **value regret** (`scripts/value_regret.py`) beside Elo. A failure with
raw-policy regret no worse than the SL base's and value regret worse would point at the value target. Neither reading
is part of `rule_fv.py`, and neither changes any verdict label.

**G2's gate stays as registered: anchored on G1's own final fit** (`launch_fv.sh:352`, `fits_G1/recal_final.json`). With
a = ln 0.5914349 = −0.52524 and c = +0.51001, the min/max form gives:
- **T ∈ [0.3498, 1.6908]** (ln T ∈ [2a, −a]);
- **b ∈ [−0.5100, +1.0200]** ([−c, 2c]; the anchor is on the positive side, so the min/max keep the box non-empty);
- R2 bound 0.1363.

G2's fit is against `G1_baked.pt` as the reference, so its b measures G2 relative to baked G1. Both anchor components
are far from the identity (|a| 0.525, |c| 0.510 ≥ 0.01), so the anchor is usable.

**Operator mechanics: no launcher or bank change.** What reads the gate's result, checked by reading the bank on 12-02:
- `launch_fv.sh:92` refuses (81) on any top-level `$D/HOLD_*`. The glob does not descend, so a hold moved into
  `run/aborted_<UTC>/` no longer matches.
- lib23's `step` (`common23/lib23.sh:147-154`) skips a step iff the first field of `$D/<name>.exit` is `0`. It is the
  only reader of `bounds_1.exit`. Each `step` call names its own exit file exactly, so `bounds_1.exit.r1miss` is never
  read.
- `bounds_g` (`launch_fv.sh:351-354`) writes `recal_bounds_G<g>.json` and returns the script's exit code; nothing else
  in it reads the gate result. **Nothing reads `recal_bounds_G1.json`**:
  - grep for `recal_bounds_G`, `bounds_1` and `HOLD_RECAL` over `launch_fv.sh`, `rule_fv.py`, `contrast_fv.py`,
    `recal_bounds_fv.py`, the other bank scripts, `common23/` and `rl-sibling-compact/launch_sc.sh` finds only the
    writer;
  - the sibling bank runs `recal_bounds_fv.py` on its own arm S, anchored on L3's fit.

  The file stays as written (`"ok": false`), as the record of the miss.
- `bake_G1` = lib23's `bake_arm G1` (`lib23.sh:92-96`). It reads `fits_G1/recal_final.json["cli"]`, i.e.
  `0.5914348960047238,0.5100100994110106`, the decided (T, b). It runs with `CUDA_VISIBLE_DEVICES=` empty, after the
  `step` re-guard.
- G2's bounds read `fits_G1/recal_final.json` (`launch_fv.sh:352`), not the gate JSON.
- `rule_fv.py` reads only the contrast files passed to it, `continue_g2` reads only `decision_1.json`, and `run/exit` /
  `exit.history` are written by the exit trap and never read.
- `run/inputs.txt` is unchanged, so the 84 check passes.

The procedure, run only after this amendment merges, with no fv, bake-play or sibling launcher running. The guard
takes fv's `.gpu_launch.lock`, so a held lock refuses with 9.

```bash
FV=$HOME/chess-artifacts/operations/rl-fast-volume
U=$(date -u +%Y%m%dT%H%M%SZ)
# 0. preconditions: the only hold is HOLD_RECAL_G1; the last exit is bounds_1's; the launcher is the registered file
ls $FV/run/HOLD_* $FV/run/STOP $FV/run/STAGE_STOP $FV/run/pool_G*/STOP $FV/run/bench*/STOP 2>/dev/null   # expect only run/HOLD_RECAL_G1
cat $FV/run/exit $FV/run/bounds_1.exit                              # expect "1 2026-12-02T11:05:52-05:00" twice
echo "313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300  $FV/launch_fv.sh" | sha256sum -c
# 1 + 2. move the hold aside; keep the original bounds_1 exit (never overwritten); write the owner's 0.
# Idempotent: a second run moves nothing, keeps the first .r1miss, checks it still reads 1, rewrites the 0 line.
# Each line runs only if the one before succeeded (an explicit && chain: `set -e` is inert inside a tested subshell).
{ if [ -e $FV/run/HOLD_RECAL_G1 ]; then mkdir $FV/run/aborted_$U && mv $FV/run/HOLD_RECAL_G1 $FV/run/aborted_$U/; fi; } &&
  [ ! -e $FV/run/HOLD_RECAL_G1 ] &&
  { [ -e $FV/run/bounds_1.exit.r1miss ] || cp -p $FV/run/bounds_1.exit $FV/run/bounds_1.exit.r1miss; } &&
  [ "$(cut -d' ' -f1 $FV/run/bounds_1.exit.r1miss)" = 1 ] &&
  echo "0 $(date -Is) owner decision: Amendment 2, PR #1669" > $FV/run/bounds_1.exit &&
  echo STEP12_OK || echo "STEP12 FAILED: stop; do not go on to step 3"
# 3. the fv release line, FIRST in the file (the guard reads the first fv line); older fv lines removed, a copy kept.
#    Pre-check: five samples each <= 3,884 MiB and < 7 % (inside the arena gate's 3,894 MiB / 10 % and the band below).
for i in 1 2 3 4 5; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 1; done
cp -p $FV/GPU_RELEASED_BY_OPERATOR $FV/GPU_RELEASED_BY_OPERATOR.$U
{ echo "fv idle_mib=3450 $(date -Is)"; grep -v '^fv ' $FV/GPU_RELEASED_BY_OPERATOR.$U; } > $FV/GPU_RELEASED_BY_OPERATOR
# 4. relaunch the registered launcher unchanged (mode 0744 since 12-02 11:09 EST; content unchanged), with the GPU
#    visible (launch_fv.sh refuses an EMPTY CUDA_VISIBLE_DEVICES, exit 94), no harness overrides, and all 32 CPUs
#    (the agents' tree is pinned to CPUs 0-15)
unset VF_PY VF_TEST_MEMINFO
env -u CUDA_VISIBLE_DEVICES taskset -c 0-31 setsid nohup $FV/launch_fv.sh >> $FV/run/fv.log 2>&1 < /dev/null &
# 5. verify after about a minute
grep -E 'skip bounds_1 \(exit 0\)|run bake_G1' $FV/run/resume.log | tail -2   # expect "skip bounds_1 (exit 0)" then "run bake_G1"
P=$(cat $FV/run/fv.pid); kill -0 $P && taskset -pc $P                            # alive; "current affinity list: 0-31"
grep -E '^(REFUSED|NOT AUTHORISED)' $FV/run/fv.log | tail -1                       # expect nothing new
```

- **Why `idle_mib=3450`.** It is the chosen baseline every launch of this bank has used, not a fresh reading. The
  guard's band is then [2,938, 4,986] MiB, which covers both the quiet and the busy desktop readings.

- **Expected resume.** Every step up to and including `bounds_1` is skipped (exit 0). `bake_G1` runs on CPU, a few
  minutes. Then `stage_gate read_G1`, the 4-game `msmoke_1`, `r1SL` (12,800 games), `read_1` and `decide_1`.
- **Launch inside the arena's own gate.** Each seat runs `utils/gpu_gate.py` at the pin: at most 3,894 MiB used and
  utilisation < 10 % (no `GPU_IDLE_BASELINE`). Otherwise the first seat is refused (exit 8) and left PARTIAL; move its
  files aside as the launcher says.

**GPU budget of what remains.** Rates measured on 12-01/02: 64-sim seats about 4,810 games/h (bake-play's 25,600 games
in 5 h 19 min). G1's collect took 14.4 h wall (`collect_1` 07:33 → 21:58 EST). G1's CPU stages took 1.6 h,
smoke + train 1.4 h, and panel + fits 0.4 h.

| remaining stage | runs | hours |
|---|---|---:|
| `bake_G1` (CPU, GPU held idle) | always | 0.1 |
| `msmoke_1` + `r1SL` G1 vs SL, 12,800 | always | 2.7 |
| G2 collect, 317,000 games | only if `decide_1` continues (UB(G1 vs SL) ≥ +8.5) | 14.4 |
| G2 CPU stages (ckcollect, retarget, rt_check, rt_fidelity, plan) | same | 1.6 |
| G2 smoke, train, panel, fits, bounds, bake | same | 1.9 |
| `r2G1` + `r2SL`, 2 × 12,800 | same | 5.3 |
| reported: `r1W` G1 vs W, 4,800 | always | 1.0 |
| **total if G1 stops the run** | | **≈ 3.8** |
| **total if G2 runs** | | **≈ 27** |

Without the CPU stages (about 1.7 h with the GPU held idle), the GPU work if G2 runs is about 25.3 h. That is inside
the registered caps' remaining lines: 2.8 + 16 + 1.0 + 5.5 + 1.0 = 26.3 h. The CPU stages take longer than the
registered "about 0.4 h per generation" because Stage 0 chose 317,000 games rather than about 230,000.

## Amendment 3 (12-03): `HOLD_COLLECT_G2` is disposed — PROCEED on the full sealed pool, with nothing else changed

**State.** G1 was read on 12-03: step-1 bar met, continue ([G1 verdict](2026-12-03-rl-fast-volume-g1-verdict.md)).
- `collect_2` ran 00:26:39 → 15:07:03 EST on 12-03 and exited 0 (`run/collect_2.exit`).
- `ckcollect_2` then exited 1 at 15:07:05 and wrote `run/HOLD_COLLECT_G2` [`87c968ba`]: "the collect is not the
  registered one (collect_check_G2.json); the owner decides". The launcher exited 1 (`run/exit`).

`run/collect_check_G2.json` [`fa03bf77`]:

| | G2 (actor `G1_baked.pt`) | G1 (actor the SL base) | Registered check |
|---|---:|---:|---|
| games | **317,000** | 317,000 | `games_registered`: = N (Stage 0) — **pass** |
| stored rows | **2,643,181** | 2,515,881 | `rows_le_2.6M_host_ram_bound` — **FAIL** (+43,181 rows, 1.66 % over) |
| rows / game | 8.338 | 7.937 | — |
| mean plies after the book | 105.25 | 100.26 | — |
| tablebase-adjudicated share | 0.534 | 0.480 | — |
| decisive share | 0.641 | 0.663 | — |
| unresolved or capped | 1.9e-5 | 2.2e-5 | ≤ 0.25 % — pass |
| repeated rows within | 0.38 % | 0.39 % | ≤ 5 % — pass |
| replayed starts | 0.515 | 0.515 | reported |
| G2 rows whose input also occurs in G1 | 0.86 % | — | reported |

Every other check is true: sealed collect, actor is the parent, settings equal collect_C's but for the registered knobs,
stock `target_q_rescale`, no buffer-full flush.

**The miss is the row bound alone, and its cause is game length.** The registered knob is the game count, and it is
met exactly. The rows/game rose by 5.06 % because G1 plays longer games than the SL base did:
- 105.25 against 100.26 plies after the book;
- more tablebase finishes (0.534 against 0.480);
- slightly fewer decisive games (0.641 against 0.663).

A fixed p = 0.08 stores a fixed share of plies, so longer games store more rows. Stage 0 sized N from the SL base's
benched rows/game: B8 had 7.8655 rows/game, projecting 2,493,363 rows (`run/choice.json` [`7f93c9cd`]). The formula
N = 1000 · floor(min(16 · G, 2,500,000 / r) / 1000) assumed the actor's game length would not change between
generations.

**The decision is made with no G2 result in hand.** At 15:11:54 EST on 12-03 `ls run | grep -i g2` listed only these:
- `HOLD_COLLECT_G2`;
- `ckcollect_2.exit`, `ckcollect_2.started`;
- `collect_2.exit`, `collect_2.started`;
- `collect_G2.log`, `collect_check_G2.json`;
- `pool_G2`.

`ls run/arenas` listed only `r1SL`. No `rt_G2`, `arm_G2`, `smoke_mem_G2*`, `fits_G2`, `G2_baked.pt` or `contrast_G2_*`
exists: no G2 net has been trained, baked or played.

**Decision (12-03, the coordinator as the owner's delegate, the same standing as Amendment 2): PROCEED on the full
sealed pool.**
- G2 uses all 317,000 games and all 2,643,181 rows, each exactly once.
- Every strength threshold and every other check is unchanged:
  - LB(G2 vs G1) > 0;
  - E(G2 vs SL) ≥ +25;
  - `r1W` is reported only.

Reasons:
- The registered knob is the game count, and it is met exactly.
- Rows per game is an outcome of the parent's play, not a setting.
- Dropping games to fit 2.6M would add a selection step that was never registered. Its natural form, a seeded uniform
  drop of whole games, would be a different amendment.
- The row bound exists to protect host RAM, and the projection below shows the unchanged 86 GiB floor still covers
  the full pool.

**The condition: G2's host-RAM projection stays inside what the 86 GiB floor already assumes.**
- **Where 86 GiB comes from.** lib23's `ram_floor 86` is "phase B's floor rule". Its measured basis is the
  [data-volume record's](2026-11-26-rl-run1-banked-data-volume.md) load of the 2,767,035-row kC pool (2,636,964 train
  + 130,071 hold-out rows). It used the pin's own `learn.load_window` + `prepare_targets`, CPU only, and recorded:
  - **72.14 GiB of loaded arrays**, taken as the conservative footprint;
  - **60.46 GiB peak RSS** (`ru_maxrss` = `VmHWM`).

  Source: `~/chess-artifacts/operations/rl-run1-volume.staging/rss/rss_kC.json` [`7655061d`]. The floor is
  72.14 + 12 GiB margin + ≈ 2 GiB for the trainer process.
- **Where 2.6M comes from.** It is a round cap set below that measured basis (kC, 2.77M rows). It was first the wide-window
  launcher's per-chunk cap (P7) and was reused here as "the 2.6M host-RAM bound of a training phase" (`bench_fv.py`). No
  separate measurement stands behind 2.6M itself.
- **The rows are the same size.** In each pool's first shard, the zarr metadata gives 99 arrays with identical shapes
  and dtypes, 62,166 stored bytes per row, in:
  - the kC pool (`rl-run1-volume.staging/rss/pool_kC`);
  - G1's retarget (`run/rt_G1`);
  - G3's retarget (`rl-gen3-from-ro/run/rt_pool`);
  - G2's collect (`run/pool_G2`).

  So kC's loaded bytes per row apply: 72.14 GiB / 2,767,035 = 27,992 bytes per row. The wide-window record's
  independent estimate was "about 28 KB per row".
- **The projection, linear in rows (the loader preallocates per row):**
  - G2 loads all 2,643,181 rows (0.955 × kC). Projected loaded arrays are **68.91 GiB**, against the 72.14 GiB the
    floor assumes, which is **3.23 GiB of headroom**. Projected peak RSS is 57.76 GiB.
  - The same split as G1's (2,390,870 train of 2,515,881) gives G2 about 2,511,845 train rows and 131,336 hold-out.
    Scaling by train rows instead gives 68.71 GiB, or 3.42 GiB of headroom.
  - At exactly 86 GiB available when training starts, about 15.1 GiB would remain after the load and the trainer
    process, above the floor's 12 GiB margin.
- **Larger pools already trained at this pin, with this trainer and these flags, on this host:**
  - G3's 2,846,291-row retarget (2,706,342 train + 139,949 hold-out) exited 0 on 11-29
    (`rl-gen3-from-ro/run/train_G3.exit`);
  - G2 is 0.929× that.

**Decision stands: the projection is inside the floor's assumed footprint, with 3.2 GiB to spare.** The floor itself
is unchanged and still checked before `smoke_G2` and `train_G2`.

**Not changed.**
- The launcher: still `313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300`, re-hashed 12-03, and relaunched
  unchanged.
- `SHA256SUMS` (`01c0e8a8…`), `run/inputs.txt`, every pin, seed and threshold.
- G2's recal box: T ∈ [0.3498, 1.6908], b ∈ [−0.5100, +1.0200], R2 ≤ 0.1363 (Amendment 2).
- The recipe: G3's trainer flags, outcome-only value, no-rescale retarget, rows once, the L3 cosine. Only the pool is
  bigger.
- `collect_check_G2.json` stays as written (`"ok": false`), as the record of the miss.

**Guards that remain in force:**
- `ram_floor 86` before `smoke_G2` and again before `train_G2`. A miss writes `HOLD_HOST_RAM` (exit 89, checked before
  the step's `.started`), which is wait-and-retry.
- `HOLD_MEM` if the 3-update smoke fails.
- The GPU re-guard before every GPU step and seat.
- The retarget, rt_check, rt_fidelity and plan holds.
- The panel, divergence, LR take-effect and recal gates.
- The 0.25 % max-plies bound on every seat.

**Confound 7 (new, for the G2 verdict): G2 is a larger and different dose than G1.**
- G2 has **+5.06 % stored rows** (2,643,181 vs 2,515,881). Its plan therefore has about 5 % more updates: about 4,906
  against G1's 4,670 at batch 512, each row once. `plan_2` computes the realised U from the pin, and `lrchk_2` checks
  it.
- **The LR schedule scales with U exactly.** The flags are `--lr 9e-06 --lr-floor 3e-06 --lr-schedule cosine-phase`,
  one cosine with T_0 = U (`lr_check_fv.py` checks `GroupFloorCosine` with T_0 = U). It is the same curve from the
  same peak to the same floor, over about 236 more steps. The decay per step is about 5 % slower, and the summed LR is
  about 5 % larger. Snapshots stay at (U+1)/2 and U.
- G2's games are longer (+5.0 plies after the book) and end in tablebase adjudication more often (+5.4 points).
  Positions and outcomes therefore differ in mix from G1's, beyond the change of actor.
- 0.86 % of G2's stored rows repeat an input already in G1 (`rows_seen_in_G1_share` 0.0086).

**Operator mechanics: no launcher or bank change** (checked by reading the bank on 12-03).
- `launch_fv.sh:92` refuses (81) on any top-level `$D/HOLD_*`. A hold moved into `run/aborted_<UTC>/` no longer matches.
- lib23's `step` (`common23/lib23.sh:147-154`) skips a step iff the first field of `$D/<name>.exit` is `0`.
  `generation 2` calls `step ckcollect_2 "ckcollect_g 2"` and then `step retarget_2 …` (`launch_fv.sh:375-376`). So a
  `0` in `ckcollect_2.exit` skips the check and continues at `retarget_2`. Nothing reads `ckcollect_2.exit.rowsmiss`.
- **Nothing later re-evaluates the row bound.** Grepping for `2_600_000`, `2.6M`, `rows_le_` and `collect_check_G` over:
  - `launch_fv.sh` and every bank script;
  - `common23/`;
  - the pinned `rt_check.py` and `rt_fidelity_a1.py`;
  - the pin's `simple_rl/*.py` and `simple_rl_loop.py`

  finds only `ckcollect_g` itself (line 193, the check, and line 164, its writer) and comments in `launch_fv.sh:21` and
  `bench_fv.py:27`. Nothing reads `collect_check_G2.json`.
- `retarget_2` refuses (85) only if `run/rt_G2` already exists, and it does not. Its disk floor is 20 GiB (697 GiB were
  free at 15:11).
- **Host RAM at relaunch.** About 75 GiB was available at 15:10 with agents running. `smoke_G2` comes after about 1.6 h
  of CPU stages (retarget, rt_check, rt_fidelity, plan). If the host is not quiet by then, the floor holds with exit 89;
  quiet it, move `HOLD_HOST_RAM` aside and relaunch the same way.

The procedure, run only after this amendment merges, with no fv launcher running. It is modelled on Amendment 2's:

```bash
FV=$HOME/chess-artifacts/operations/rl-fast-volume
L=$FV/launch_fv.sh
U=$(date -u +%Y%m%dT%H%M%SZ)
# 0. preconditions: the launcher is not running; the only hold is HOLD_COLLECT_G2; ckcollect_2 is the last exit;
#    no G2 retarget or arm exists; the launcher is the registered file
P=$(cat $FV/run/fv.pid); kill -0 "$P" 2>/dev/null && echo "pid $P is alive: STOP, do not continue"
ls $FV/run/HOLD_* $FV/run/STOP $FV/run/STAGE_STOP $FV/run/pool_G*/STOP $FV/run/bench*/STOP 2>/dev/null   # expect only run/HOLD_COLLECT_G2
cat $FV/run/exit $FV/run/ckcollect_2.exit                   # expect "1 2026-12-03T15:07:05-05:00" twice
cat $FV/run/collect_2.exit                                  # expect "0 2026-12-03T15:07:03-05:00"
ls -d $FV/run/rt_G2 $FV/run/arm_G2 2>/dev/null              # expect nothing
echo "313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300  $L" | sha256sum -c
# 1 + 2. move the hold aside; keep the failing exit (never overwritten); write the owner's 0.
# Idempotent: a second run moves nothing, keeps the first .rowsmiss, checks it still reads 1, rewrites the 0 line.
# Each line runs only if the one before succeeded (an explicit && chain).
{ if [ -e $FV/run/HOLD_COLLECT_G2 ]; then mkdir $FV/run/aborted_$U && mv $FV/run/HOLD_COLLECT_G2 $FV/run/aborted_$U/; fi; } &&
  [ ! -e $FV/run/HOLD_COLLECT_G2 ] &&
  { [ -e $FV/run/ckcollect_2.exit.rowsmiss ] || cp -p $FV/run/ckcollect_2.exit $FV/run/ckcollect_2.exit.rowsmiss; } &&
  [ "$(cut -d' ' -f1 $FV/run/ckcollect_2.exit.rowsmiss)" = 1 ] &&
  echo "0 $(date -Is) owner decision: Amendment 3, PR #1718" > $FV/run/ckcollect_2.exit &&
  echo STEP12_OK || echo "STEP12 FAILED: stop; do not go on to step 3"
# 3. the GPU: the fv release line is UNCHANGED (still the first fv line); five samples inside its band
head -1 $FV/GPU_RELEASED_BY_OPERATOR                        # expect "fv idle_mib=3450 2026-12-02T20:16:08-05:00"
for i in 1 2 3 4 5; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 1; done   # each <= 3,884 MiB and < 7 %
# 4. relaunch the registered launcher UNCHANGED, GPU visible, no harness overrides, all 32 CPUs
unset VF_PY VF_TEST_MEMINFO
cd /tmp && env -u CUDA_VISIBLE_DEVICES taskset -c 0-31 setsid nohup $L >> $FV/run/fv.log 2>&1 < /dev/null &
# 5. verify after about a minute
grep -E 'skip ckcollect_2 \(exit 0\)|run retarget_2' $FV/run/resume.log | tail -2   # expect "skip ckcollect_2 (exit 0)" then "run retarget_2"
P=$(cat $FV/run/fv.pid); kill -0 $P && taskset -pc $P                              # alive; "current affinity list: 0-31"
grep -E '^(REFUSED|NOT AUTHORISED)' $FV/run/fv.log | tail -1                         # expect nothing new
```

**Expected `resume.log` after the relaunch:**
1. `fv launch pid <P> launcher_sha256 313a9bdf…`;
2. `skip bench16 … skip panel_ref (exit 0)`;
3. the `choice:` line;
4. `skip` for every G1 step through `decide_1` (`collect_1` … `bake_G1`, `msmoke_1`, `r1SL`, `read_1`, `decide_1`);
5. `skip collect_2 (exit 0)`, `skip ckcollect_2 (exit 0)`;
6. **`run retarget_2`**.

Then rtcheck_2, rtfid_2 and plan_2 follow, and `smoke_G2` behind the 86 GiB floor.

**Dry run (12-03, on a scratch COPY, nothing in the bank touched).**
- **Setup:**
  - the run's small state files were copied into a scratch `fv/run/`: `HOLD_COLLECT_G2`, every `*.exit`, `exit`,
    `fv.pid`, `resume.log`, `inputs.txt`; also `GPU_RELEASED_BY_OPERATOR` and `launch_fv.sh` (the latter for the sha
    check only);
  - the pool was not copied;
  - a stub launcher held `launch_fv.sh:92`'s hold check and lib23's `step` verbatim, then G2's first steps with fake
    bodies.
- **What was substituted:** the block ran with three substitutions: the `FV=` and `L=` lines pointed at the scratch
  copy and the stub, and the `nvidia-smi` sample line was removed.
- **First run:**
  - preconditions printed as expected (only `HOLD_COLLECT_G2`, `1 2026-12-03T15:07:05-05:00` twice, the collect's 0);
  - sha `OK`, `STEP12_OK`, the release line unchanged;
  - `resume.log` then gained `skip collect_2 (exit 0)`, `skip ckcollect_2 (exit 0)`, `run retarget_2`;
  - the stub's affinity was `0-31`.
- **Second run** (idempotency): no second `aborted_` directory; `.rowsmiss` kept as `1 2026-12-03T15:07:05-05:00`;
  `STEP12_OK`.
- **Negative checks:**
  - with a top-level `HOLD_COLLECT_G2` present, the stub refused with exit 81;
  - with a non-zero `ckcollect_2.exit`, it re-ran `ckcollect_2`. The real check would fail again and re-hold.

## Amendment 4 (12-03, PROPOSED — awaiting the owner's decision)

> **Not to be merged or operated until the owner decides.** G2 stays held. Nothing below has been run on the bank.

Evidence bank (read-only on `run/`, CPU only): `~/chess-artifacts/operations/rl-fast-volume-g2-retarget-fidelity-20261203/`.
`README.md` holds every reading, `COMMANDS.txt` the commands, `out/*.npz` the per-row observations, and `SHA256SUMS`
[`28159292`] the hashes. That manifest is v2: it adds the review's `scripts/stored_vs_prior.py`,
`out/stored_vs_prior_g2_group.json` and `COMMANDS_addendum_20261203.txt`. The earlier manifest is kept unchanged
beside it as `SHA256SUMS.v1` [`13899e64`], and it still verifies.

**Still blind.** At 16:29:05 EST on 12-03 `run/` held `HOLD_RETARGET_G2` and `STAGE_STOP`, and no `arm_G2`,
`G2_baked.pt`, `smoke_mem_G2*`, `plan_2*`, `fits_G2` or `contrast_G2_*`. `run/arenas/` held only `r1SL`.

### 1. The miss

After Amendment 3 was operated, `retarget_2` (exit 0, 15:47) and `rtcheck_2` (exit 0, 15:57) passed. `rtfid_2` then
exited 1 at 15:57:53 and wrote `run/HOLD_RETARGET_G2` [`434aee2b`]. The launcher exited 1.

`run/rt_fidelity_G2.json` [`fd5b9f74`] is unchanged and still reads `"ok": false`. The pinned
`rl-gen3-from-ro/rt_fidelity_a1.py` (`5131a488`) samples by a fixed rule, not a seed: the first 300 rebuildable rows of
every 10th shard, 4,200 rows. Its counts:
- 149 rows are in the saturated class (3.55 %, bound 4 %).
- Of the 4,051 rows outside the class, 4,046 reproduce the stored rescale-ON target within 1e-3. That is 0.99877
  against the required 0.999, **one row short** (4,047 needed).
- Every other check passes: b is exact on 4,200 rows; c passes 149 of 149.

G1's file passed with 21 of 3,900 class rows and 3,879 of 3,879 outside.

**The sample miss and the flat-Q group (§3) are separate findings.**
- The registered 4,200-row sample contains **0 group rows**.
- All 5 of its failures are spread-edge rows: they meet the class's side and |root_q| clauses, with spread just above
  3.3e-5 and deviation ≤ 0.003.
- No class amendment could make the registered file pass. Even a class of side and spread ≤ 3.3e-5, without the
  root_q clause, leaves 4,046 of 4,051 (0.99877) on the sample.
- On the full pool, that amended class would be 3.9275 % of rows, with an outside-class pass rate of 0.999664 and a
  worst deviation of 0.0030. That is context only, from a post-hoc class change, and not a pass.

### 2. Two coordinator decision rules failed

**Rule 1** (12-03, quoted): "PROCEED with nothing else changed IFF all hold —
- (i) every failing outside-class row is a numerical edge of the saturated class by an objective criterion you state
  (near the cut-offs and/or reproduced in float64), not a different stored-statistics defect;
- (ii) on the full pool the saturated-class share is ≤ 4 % and check (b) holds on every row;
- (iii) the full-pool outside-class failure rate is of the same order (≤ 0.3 %) with max deviation ≤ 0.005;
- (iv) no other check changes."

How each clause read:
- **(ii) was met:** the class is 3.874 % and b is exact on every row.
- **(iii) failed:** the failure rate was 0.057 %, but the maximum deviation was 0.955.
- **(i) failed** for 595 failing rows that meet the side and spread clauses but have |root_q| < 0.999, with a median
  of 0.985. They are not near the root_q cut-off.

**Rule 2** (12-03, R1–R5), in summary:
- R1: the registered check, pinned script unchanged, passes all four clauses on the full pool.
- R2: the flat-Q group (meets side and spread ≤ 3.3e-5 but |root_q| < 0.999) is the saturated class shifted by the
  actor's value ceiling, shown by a pile-up of |root_q| below 0.999 and by the bake's ceiling.
- R3: the group's trained target is within 1e-3 of the prior, and class ∪ group ≤ 4 %.
- R4: every other failing row has deviation ≤ 0.005.
- R5: a sensitivity bound holds for the trained target.

R1 and R3–R5 were met (§3). **R2 failed:**
- G1_baked has no value ceiling below 0.999. Its |root_net_value| reaches 1.0000000, and 5.065 % of G2 rows have
  |nv| ≥ 0.99999, against 0 % for the SL base (whose maximum is 0.9999876).
- There is no pile-up below 0.999. |root_q| falls in [0.98, 0.999) on 4.10 % of G2 rows and 6.79 % of G1 rows.

**The mechanism investigation then ended "NOT established to 'predicts every row'".**
- Stored `root_node_q` is W/N of the root (below), which keeps the backups made before a child was proven.
- A proven child's stored Q is its proven value, and its pre-proof W is not stored.
- So root_q cannot be reproduced exactly from the stored arrays on such rows.

### 3. What IS established

- **The registered check, pinned script unchanged, passes all four clauses on the FULL pool.** A wrapper only sets
  STRIDE = 1 and SAMPLE_PER_SHARD = 10^9 (`out/pinned_full_G2.json`). On 2,606,768 rows:

  | Clause | Result |
  |---|---|
  | saturated class | 100,996 = 3.874 % (bound 4 %) |
  | outside the class within 1e-3 | 2,504,336 / 2,505,772 = 0.999427 (needs 0.999) |
  | b (no-rescale target reproduced) | exact on all rows, worst 0.0 |
  | c (class rows' target within 1e-3 of the prior) | 100,996 / 100,996, worst 7.7e-5 |

  G1's full pool (`out/pinned_full_G1.json`) also passes: class 0.623 %, outside-class rate 0.999910, worst 0.0026.
  The full-pool run is evidence. It does not replace the registered file.
- **The search code** (`chess_anti_engine/mcts/_mcts_tree.c` at `d08b03adb`):
  - `node_q(root)` returns the proven value if the root is solved, otherwise W[root]/N[root] (l. 3807);
  - `tree_backprop` adds each simulation's leaf value to every node on its path, flipping sign per ply (l. 1250);
  - the stored child Q is `tree_child_q` (l. 354): −1 under a proven-LOSS parent, the child's proven value if the child
    is proven, otherwise −W/N. Unvisited children carry `root_net_value`.
  - So, without proofs, root_q = (nv + Σ Q_c·N_c) / (1 + Σ N_c).
- **G2's 1,436 outside-class failures** (0.055 % of rows):
  - 838 sit at the spread edge: they meet side and |root_q|, with spread 3.30e-5 to 1.12e-4 and deviation ≤ 0.0030;
  - 3 are group-like, just past the spread cut, with deviation ≤ 0.0017;
  - 595 belong to the flat-Q group.

  On the 5 failing rows of the registered sample, ±1 float32 ulp noise moves the rescaled target by a median 1.8e-3 to
  2.4e-3; on ordinary rows it moves it by ≤ 1.2e-7. On 10 tested group rows the median is 0.02 to 0.56. Min-max
  rescaling of a spread ≤ 3.3e-5 makes the rescale-ON target ill-conditioned there.
- **The group's structure** (1,385 rows in G2, 0 in G1):
  - all are 64-sim full plies; 1,265 have tree reuse; 1,002 are in tablebase-adjudicated games; median ply 121;
  - 1,383 have at least one visited child whose stored Q is exactly ±1 or 0 (a proven value). On all 1,383,
    |root_q − formula|·(N+1) ≤ 2 × that child's visits, and the residual points away from saturation on 1,378;
  - the other 2 have no proven child. The root's own unsaturated net value (0.696, −0.789), backed up once, explains
    them: the formula is within 1.4e-4.
- **Why G1 has none.**
  - Every G1 row whose completed child Q all lie within 3.3e-5 of ±1 (15,427 rows) has |root_q| ≥ 0.999 (minimum
    0.999014).
  - The SL base's root value reaches |nv| ≥ 1 − 3.3e-5 on 0.008 % of rows, against 6.41 % for G1_baked.
- **The trained (no-rescale) target equals the prior on flat child Q.**
  - With `target_q_rescale` off, the target is softmax(log prior + s · (completed − min completed)).
  - s is the root sigma scale (`mcts/gumbel.py:1008`). At this collect `c_scale_root` and `c_visit_root` are −1 and fall
    back to `c_scale` 0.1 and `c_visit` 50, and `q_visit_exp_root` 99 resolves to exponent 1. So
    **s = 0.1 · (50 + max child visits)**. It depends on visits, not on Q, and is ≤ 11.6 on the group.
  - If every completed Q lies within δ of the others, each logit shifts by a value in [0, s·δ]. So the target is
    softmax(log prior + const) = prior up to a factor in [e^(−sδ), e^(sδ)], and |p_i − prior_i| ≤ e^(sδ) − 1.
    At δ = 3.3e-5 and s ≤ 11.6 that is **≤ 3.8e-4**.
  - Measured on the float64 rebuild: within 6.06e-5 of the prior on all 1,385 group rows, and within 1.21e-4 on all
    1,436 failing rows.
  - Measured on the **stored float16 `policy_target` the trainer reads**: within 2.65e-4 of the prior on the group. The
    difference is float16 quantization (`out/stored_vs_prior_g2_group.json`).
  - Under ±3.3e-4 uniform noise (10 × the spread cut) on every child Q and the net value, 50 draws per row on all
    1,385 group rows, the worst distance is 8.0e-4 (p99 6.7e-4) (`out/r5_sweep_g2_group.json`).
- **Class ∪ group** = 102,381 / 2,606,768 = **3.9275 %**.
- **root_q enters neither the trained target nor the value label.**
  - `_completed_q_transform` (`mcts/gumbel.py:1094-1172`) takes the prior, visits, child Q and net value only.
  - The value label is outcome-only.
  - The one quantity that cannot be reproduced (root_q) enters only the class definition of check (a).
- **Lost signal, not wrong signal.**
  - The group has **0 rows with a proven-win child**; all 1,383 proven children are proven losses.
  - 1,384 of the 1,385 rows are on the losing side, so the prior-shaped target there spreads mass over moves that are
    all lost.
  - In the registered class (25,737 won-side and 75,259 lost-side rows), the reviewer's random 3,000-row sample of
    won-side rows found 169 (5.6 %) with a proven-win child beside unproven siblings ≥ 0.999. That is about 0.06 % of
    the pool.
  - On those rows the trained (no-rescale) target keeps the prior's mass on the proven win (median 0.285), where the
    stock target put 0.621. This is the registered recipe's behaviour on the registered class; G1 trained the same
    way, so it is not new here.

### 4. What is NOT established, or not checkable

- **Exact consistency of the stored statistics on rows with a proven child.** A proven child's pre-proof W is not
  stored, so on those rows root_q cannot be recomputed. Only the bound above can be checked, and it holds on all
  1,383.
- **A small residual on clean rows, not identified.** On rows without tree reuse, without a proven child and with an
  unproven root, the formula holds within 1e-5 on 95.0 %, with a maximum of 5.6e-4.
- **More generally, stored `root_q` is not a function of the stored child arrays** under tree reuse and proofs.
  Within 1e-5: 56,292 of a random 100,000 G2 rows and 53,857 of 100,000 G1 rows.
- Whether the rescale-ON stored targets on flat rows carry any information. They are numerically arbitrary by the
  conditioning argument; this run never trains on them.

### 5. Options for the owner

- **(A) PROCEED on the full retarget, nothing else changed.**
  - Worst-case exposure: the 1,436 rows (0.055 %) that fail (a) have a trained target within 1.21e-4 of the prior on
    the float64 rebuild (about 2.7e-4 as stored in float16).
  - Across class ∪ group, 3.9275 % of rows carry a target ≈ the prior (§6, Confound 8).
- **(B) Hold until root-level proof bookkeeping is stored** (per-child pre-proof W, or a root-q decomposition), then
  make a new collect. Cost: a code change and a new collect of about 14.7 h (G2's took 00:26:39 → 15:07:03).
  Storing the missing bookkeeping would change **no trained target and no value label** in this run. It only makes
  root_q, and so check (a)'s class, reproducible from the stored arrays.
- **(C) Stop the fast-volume proof at G1.** G1's verdict (step-1 bar met) stands, and G2's reads are never made.

Options considered and dismissed:
- **Mask the policy loss on class ∪ group, or on the 1,436 failing rows.** This is an unregistered recipe change, and
  it removes only targets ≈ the prior, which carry nothing measurable.
- **Drop the 1,436 rows.** This is a selection change: it breaks rt_check's identity and the registered row count, and
  it buys nothing measurable for the same reason.

**Coordinator's recommendation (labelled, not a fact): (A), as the owner OVERRIDING two failed coordinator rules.**
It is not a rule being met, and it must never be cited later as "the check passed". Reasons:
- The trained target is reproduced exactly on every row.
- On the flat rows the trained target is the prior, analytically and in measurement.
- The failing quantity is a reconstruction this run never trains on.

### 6. If (A): what is not changed, the guards, Confound 8 and the operator block

**Not changed:**
- the launcher `313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300`, `SHA256SUMS`, `run/inputs.txt`;
- every seed and threshold: LB(G2 vs G1) > 0, E(G2 vs SL) ≥ +25, `r1W` reported only;
- the recipe, and G2's recal box T ∈ [0.3498, 1.6908], b ∈ [−0.5100, +1.0200], R2 ≤ 0.1363;
- `run/rt_fidelity_G2.json` stays as written (`"ok": false`).

**Guards in force:**
- `ram_floor 86` before `smoke_G2` and `train_G2` (Amendment 3's projection: 68.91 GiB loaded);
- `HOLD_MEM`;
- the GPU re-guard, and the pin's `gpu_gate` before `train_G2`;
- `STAGE_STOP` handling (below);
- the panel, divergence, LR take-effect and recal gates.

**Confound 8 (new, for the G2 verdict):**
- **About 3.9 % of G2's rows carry a policy target ≈ the prior** (class ∪ group 3.9275 %), against 0.62 % in G1.
  That is 3.31 percentage points more prior-shaped rows, which partly offsets the +5.06 % rows of Confound 7.
- **G1_baked saturates its value at |v| = 1.** 5.07 % of G2 rows have |root net value| ≥ 0.99999 (6.41 % ≥ 1 − 3.3e-5),
  against 0 % for the SL base. This is a finding about the bake's sharpening (T 0.5914). Flat-Q rows are 6.6× as many in G2 as in G1 (102,381
  against 15,427). That the saturation causes this is consistent with the data but not established by an intervention.
- **The prior-shaped rows include about 0.06 % of the pool where the stock target preferred a proven win** and the
  trained target does not. That comes from the reviewer's sample of won-side class rows, and it is the registered
  recipe's behaviour, also in G1.
- **The stock rescale-ON target is numerically arbitrary on flat rows.** That matters to any consumer of the stored
  rescaled target, not to this run.

**Operator block — run ONLY after this amendment merges on the owner's (A).**
- `run/STAGE_STOP` is present: the coordinator placed it because the card idled above the block's 3,884 MiB bound.
  `stage_gate collect_G2` would exit 80 at launch, so the block moves it aside before the relaunch.
- The five GPU samples decide what happens next:
  - **bound not met:** STAGE_STOP is restored as soon as `run plan_2` appears. A fresh one is created if none
    existed at the start. `plan_2` (CPU, about 30 s at G1) then
    finishes with exit 0, and the launcher stops with exit 80 at `stage_gate train_G2`. Later, once five samples are
    ≤ 3,884 MiB and < 7 %, move STAGE_STOP aside and relaunch the same way: it skips through `plan_2` and runs
    `smoke_G2`;
  - **bound met:** STAGE_STOP stays aside and the launcher continues to `smoke_G2`.
- If the restore window is missed, `smoke_G2` runs under the fv guard, and the pin's `gpu_gate` refuses `train_G2`
  before any update (as on 12-02 00:02). That is wait-and-relaunch.

```bash
FV=$HOME/chess-artifacts/operations/rl-fast-volume
L=$FV/launch_fv.sh
U=$(date -u +%Y%m%dT%H%M%SZ)
# 0. preconditions: no live launcher; the holds are exactly HOLD_RETARGET_G2 (+ the coordinator's STAGE_STOP);
#    rtfid_2 is the last exit; no G2 plan, smoke or arm exists; the launcher is the registered file
P=$(cat $FV/run/fv.pid); kill -0 "$P" 2>/dev/null && echo "pid $P is alive: STOP, do not continue"
ls $FV/run/HOLD_* $FV/run/STOP $FV/run/STAGE_STOP $FV/run/pool_G*/STOP $FV/run/bench*/STOP 2>/dev/null   # expect run/HOLD_RETARGET_G2 and run/STAGE_STOP only
cat $FV/run/exit $FV/run/rtfid_2.exit                       # expect "1 2026-12-03T15:57:53-05:00" twice
cat $FV/run/rtcheck_2.exit $FV/run/retarget_2.exit          # expect two lines starting "0"
ls -d $FV/run/plan_2.exit $FV/run/arm_G2 $FV/run/smoke_mem_G2.json 2>/dev/null   # expect nothing
echo "313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300  $L" | sha256sum -c
# 1 + 2. move the hold aside; keep the failing exit (never overwritten); write the owner's 0.
# Idempotent: a second run moves nothing, keeps the first .amiss, checks it still reads 1, rewrites the 0 line.
{ if [ -e $FV/run/HOLD_RETARGET_G2 ]; then mkdir $FV/run/aborted_$U && mv $FV/run/HOLD_RETARGET_G2 $FV/run/aborted_$U/; fi; } &&
  [ ! -e $FV/run/HOLD_RETARGET_G2 ] &&
  { [ -e $FV/run/rtfid_2.exit.amiss ] || cp -p $FV/run/rtfid_2.exit $FV/run/rtfid_2.exit.amiss; } &&
  [ "$(cut -d' ' -f1 $FV/run/rtfid_2.exit.amiss)" = 1 ] &&
  echo "0 $(date -Is) owner decision: Amendment 4, PR #1723" > $FV/run/rtfid_2.exit &&
  echo STEP12_OK || echo "STEP12 FAILED: stop; do not go on to step 3"
# 3. the GPU bound decides what happens to STAGE_STOP after plan_2 (CPU, about 30 s)
head -1 $FV/GPU_RELEASED_BY_OPERATOR                        # expect "fv idle_mib=3450 2026-12-02T20:16:08-05:00"
for i in 1 2 3 4 5; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 1; done   # GPU_OK iff each <= 3,884 MiB and < 7 %
GPU_OK=no      # set to yes ONLY if all five samples above met the bound
# 4. STAGE_STOP must be out of the way at launch (stage_gate collect_G2 would exit 80 before plan_2); keep a copy
[ -e $FV/run/STAGE_STOP ] && mv $FV/run/STAGE_STOP $FV/run/STAGE_STOP.am4_$U
# 5. relaunch the registered launcher UNCHANGED, GPU visible, no harness overrides, all 32 CPUs
unset VF_PY VF_TEST_MEMINFO
cd /tmp && env -u CUDA_VISIBLE_DEVICES taskset -c 0-31 setsid nohup $L >> $FV/run/fv.log 2>&1 < /dev/null &
# 6. if the GPU bound was NOT met: re-create STAGE_STOP as soon as "run plan_2" appears (bounded wait, 120 s), so the
#    launcher stops with exit 80 at stage_gate train_G2 once plan_2 is done (plan_2.exit 0 kept)
if [ "$GPU_OK" != yes ]; then
  for i in $(seq 120); do grep -q 'run plan_2' $FV/run/resume.log && break; sleep 1; done
  if grep -q 'run plan_2' $FV/run/resume.log; then
    { cp -p $FV/run/STAGE_STOP.am4_$U $FV/run/STAGE_STOP 2>/dev/null ||
      echo "fv STAGE_STOP am4 $(date -Is): GPU bound not met at relaunch" > $FV/run/STAGE_STOP; } && echo STAGE_STOP_RESTORED
  else echo "NO 'run plan_2' within 120 s: read resume.log and fv.log before doing anything else"; fi
fi
# STAGE_STOP_RESTORED does not prove the restore came in time: step 7's expected lines are the check.
# 7. verify after about a minute
grep -E 'skip rtfid_2 \(exit 0\)|run plan_2|STAGE_STOP present|run smoke_G2' $FV/run/resume.log | tail -3
#    GPU_OK=no : expect "skip rtfid_2 (exit 0)", "run plan_2", then "STAGE_STOP present: stopped before stage train_G2";
#                cat $FV/run/exit -> "80 ..."; cat $FV/run/plan_2.exit -> "0 ..."
#    GPU_OK=yes: expect "skip rtfid_2 (exit 0)", "run plan_2", then "run smoke_G2" (behind the 86 GiB floor)
grep -E '^(REFUSED|NOT AUTHORISED|STOPPED)' $FV/run/fv.log | tail -1
```

**Dry run (12-03, scratch COPIES only).**
- **Setup:**
  - the small state files went into a scratch `fv/run/`: `HOLD_RETARGET_G2`, `STAGE_STOP`, every `*.exit`, `exit`,
    `fv.pid`, `resume.log`; also `GPU_RELEASED_BY_OPERATOR` and `launch_fv.sh` (the latter for the sha check only);
  - a stub launcher held `launch_fv.sh:92`'s hold check, its `stage_gate` (l. 130–133) and lib23's `step`
    (l. 147–154) verbatim, then G2's steps with fake bodies (`plan_2` = 6 s);
  - the `FV=` and `L=` lines pointed at the scratch copy, and the `nvidia-smi` line was removed.
- **Branch "bound not met"** (STAGE_STOP present at the start): `STEP12_OK`, `STAGE_STOP_RESTORED`; `resume.log` gained `skip rtfid_2 (exit 0)`,
  `run plan_2` and `STAGE_STOP present: stopped before stage train_G2`; `exit` read 80 and `plan_2.exit` 0.
  - Continuation (STAGE_STOP moved aside, stub relaunched): `skip plan_2 (exit 0)`, `run smoke_G2`.
- **Second run of steps 0–2:** idempotent. No second `aborted_` directory; `.amiss` kept as
  `1 2026-12-03T15:57:53-05:00`.
- **Branch "bound met"** (fresh copy, `GPU_OK=yes`): `run plan_2` then `run smoke_G2`. STAGE_STOP stayed aside (a copy
  was kept).
- **Branch "bound not met", STAGE_STOP ABSENT at the start** (added after review): step 6 creates a fresh STAGE_STOP
  (`fv STAGE_STOP am4 <time>: GPU bound not met at relaunch`), and the launcher stops with exit 80 before `train_G2`.
- **Re-run on 12-03 at 16:51** with the block extracted verbatim from this record (identical to the reviewed text plus the
  step-6 fallback): all three branches, the idempotent rerun and the continuation path read as above.
- **Reviewer's mutant:** a wrong wait pattern still printed `STAGE_STOP_RESTORED`, after `smoke_G2` had run. Step 7's
  expected lines are the real check, as the block now says.

## Why

The owner's direction (2026-11-29): use the SL base at a higher learning rate, with fast games and only a few saved
evaluations per game, to produce millions of games. Before spending weeks on that he wants to see the idea work: "gain
like 15 elo twice or something reasonable in a day or two".

**The bar is about +8.5 over the SL base.** Every recipe the lineage has read lands there:
- one stock generation (kC) reads +8.52;
- three generations (G3) read +8.69;
- one off-policy pass over the whole banked union (W, 9.16M rows, the floor rate) reads **+8.47 [+1.22, +15.72]**
  (`~/chess-artifacts/operations/rl-wide-window/run/contrast_SL64.json` [`49958af1`],
  [wide-window verdict](2026-11-29-rl-wide-window-from-sl-base.md#verdict-read-2026-11-29)).

A fast generation therefore has to beat what any recipe so far has reached, and a second one has to add to it.

**What a fast game buys, and what it costs.**
- *Fast/full selfplay already exists at the pin.* Every net turn is a fast ply at F sims, except that a random fraction
  p gets the stock 64-sim search, and only those plies are stored (`--sims 64 --topk 16 --full-prob p --fast-sims F`;
  fast plies carry no root noise, use the same move temperature and are not stored).
- *The 11-21 bench, from the SL base at 3×128* (`RC/collect-throughput/playout-cap/logs/bench.txt` [`88dbc362`];
  evidence log Table 3):

  | p | Whole-run games/h | Steady games/h | Stored rows/game | Decisive share |
  |---:|---:|---:|---:|---:|
  | 0.25 | 10,745 | 12,208 | 23.99 | 0.606 |
  | 0.125 | 13,197 | 15,077 | 12.18 | 0.620 |
  | stock (pilot) | 5,204 | — | 95.25 | 0.510 |

- *Projected for this design (p = 0.08, F = 16).* Extrapolating per-game time linearly in p through the two bench points
  gives **14,378 games/h whole-run** (16,471 steady) and about **7.7 stored rows per game** (0.08 × ~97 plies). These are
  projections; Stage 0 measures them.
- *Measured against stock-64 (pool_G3: 5,357 games/h, 545k rows/h).* The projection is **2.7× more games per GPU-hour**
  but **4.9× fewer stored rows**.
- *Effective rows.* The playout-cap rule of #1464 discounts correlated rows within a game as rows / (1 + (m − 1) · 0.03),
  where m is rows per game. On that model the fast collect yields about **0.68× stock's effective rows per GPU-hour**
  (92k against 135k).
- *What is being tested.* The owner's idea is a bet that independent games and outcomes are worth more than the row
  count says. This record tests that bet. The bet is not free: rows per GPU-hour fall.

**Fast games are more decisive from the same actor.** The decisive share was 0.606 and 0.620 against stock's 0.510.
Value training here is outcome only, so this is the main risk. It is guarded by a frozen stock-position panel (see
"Guards").

**Precedent.** The deep/fast arm D stored only 25 % of its plies. It read −3.34 [−7.68, +1.00] vs its parent: adoptable,
and not a gain ([deep/fast record](2026-11-26-rl-deep-fast-root-allocation.md)). D's full plies were 80-wide (topk 40),
which this design does not use.

**Hypothesis.** Two fresh fast generations from the SL base each add measurable strength: G1 beats the SL base by
≥ +15, clearing W's one-pass gain, and G2 beats G1, reaching ≥ +25 over the SL base. The schedule is the LR verdict's
choice, applied within each generation.

## Design

### Stage 0 (≤ 1 GPU-h): the fast budget and the generation size, measured

- **The bench.** Two collects of 2,000 games each from the SL base: B16 (`--fast-sims 16`) and B8 (`--fast-sims 8`).
  Both use phase A's collect_C flags with `--sims 64 --topk 16 --full-prob 0.08` and seed **2026112100**, so B16 and B8
  play the same starts. That is also the pilot's seed: if the pilot's older pin doled openings the same way, the bench
  replays the pilot's first 2,000 starts. `bench_fv.py` matches the three by `opening_id` and reports the count.
- **What is measured, per arm, from the collect's own manifest and `games.jsonl`:**
  - games/h: the pin's whole-run `games_per_hour`, which includes start-up and the tail of a 2,000-game run, so it
    under-states a 230k-game collect;
  - stored rows/game and the zero-row-game share;
  - decisive, tablebase-adjudicated and unresolved-or-capped shares;
  - plies after the book: mean and p10 / p50 / p90;
  - the same quantities on the pilot-matched starts (reported).

  The registered checks: the bench collects are the registered ones (settings equal collect_C's except seed, games,
  full_prob and fast_sims; actor the SL base; no buffer-full flush). Otherwise `HOLD_BENCH`.
- **Choice rule (registered).** Use **8 iff** both of these hold; otherwise use 16:
  - B8's games/h ≥ **1.3×** B16's;
  - **comparable coverage**, meaning every one of:
    - rows/game ≥ 0.95× B16's;
    - zero-row share ≤ B16's + 1 pp;
    - |decisive − B16's| ≤ 5 pp (about 3 SE at 2,000 games);
    - |plies after the book / B16's − 1| ≤ 10 %;
    - |tablebase share − B16's| ≤ 5 pp;
    - unresolved-or-capped share ≤ 0.25 %.
- **Generation size (registered).** With G the chosen arm's games/h and r its rows/game:
  **N = 1000 · floor(min(16 · G, 2,500,000 / r) / 1000)**.
  - The two terms give a collect of ≤ 16 GPU-h at the bench rate and ≤ 2.5M rows, which stays under the 2.6M host-RAM
    bound of a training phase.
  - `HOLD_SIZE` if N · r < 1.5M rows (the dose would fall below ~80 % of the registered ~1.9M) or if the chosen arm's
    unresolved share exceeds 0.25 %.
  - At the projection (G 14,378, r 7.7): N = 230,000 games, about 1.78M rows, and about 14 h at the steady rate.
- **Not recorded:** the share of 16-sim root children with ≥ 2 visits. It is not free from existing statistics, because
  root statistics are written for full plies only.
- **The panel tool is proven in Stage 0, before any generation is collected.** `panel_ref` runs `panel_nll_fv.py` on
  RO_baked, which must reproduce the gen-3 trainer's own held-out value NLL on the same rows (see "Guards").

### Two generations

| | G1 | G2 |
|---|---|---|
| Actor, init and recal reference | `sl_base.pt` | `G1_baked.pt` |
| Collect seed | 2026113041 | 2026113042 |
| Games | N (Stage 0) | N |
| Flags | collect_C's + `--sims 64 --topk 16 --full-prob 0.08 --fast-sims F` | same |

Each generation follows the lineage's recipe, as in G3 and W:
- **Target.** The stored target is rebuilt without the rescale: the pin's `retarget --no-target-q-rescale` on CPU, then
  the no-rescale bank's `rt_check.py` and the gen-3 bank's amended `rt_fidelity_a1.py`, both pinned. A failure writes
  `HOLD_RETARGET_G<g>`.
- **Training.** G3's trainer flags (phase B's `TRAIN`), outcome-only value, `--no-target-q-rescale`, fresh optimizer
  state, hparams and saved lrs from the parent, each row once, updates from the pin's own plan, snapshots (U+1)/2 and
  U.
- **Recalibration and bake.** Recalibrated with the parent as the reference, then baked.

**Recal rows (a deliberate change from G3's practice).** Every fit uses `pool_G3`'s hold-out rows (stock positions; the
rows W and the LR arms were fit on), not the generation's own fast-game collect. The fit matches the reference net's WDL,
not outcomes. Fitting on stock rows keeps fast-game positions out of the bake, and it makes generation 1's anchor
comparable (the same rows and the same reference as the LR / W fits).

**Opening starts (audited, `FV/prelaunch/start_audit.txt` [`4ada4301`]).**
- There are 153,842 TRAIN lines (143,274 in book 1, 10,568 in book 2; book mix 0.95 / 0.05). The pin's
  `cycle_openings` walks each book once before reusing a line.
- At 230,000 games (seed 2026113041), **33.1 %** of a generation's games replay a start already played in that
  generation (75,114 + 1,044). At 240,000 games the share is 35.9 %.
- Every TRAIN line is played in G1, so every G2 start was also a G1 start, played by a different actor.
- **Whether a replayed start duplicates a trajectory is measured, not assumed.** The collect's exact
  `repeat_rate_within` (the share of stored rows whose input planes, history included, repeat within the collect;
  pool_G3: 0.16 %) must be ≤ **5 %** (`HOLD_COLLECT_G<g>`). Duplicated trajectories would push it toward the
  replayed-start share. Fast plies are sampled at the same move temperature as full plies, so replays should diverge.
- Reported only: the replayed-start share (from the manifest's cursor), and G2's stored rows whose input hash also
  occurs in G1 (`rows_seen_in_G1_share`).
- Hold-out is by game id, as before. A held-out game can share its start with a trained game in the same generation;
  the frozen panel is a different collect.

### The learning-rate schedule: a parameter fixed by the LR verdict, under a rule registered now

The LR re-raise ([record](2026-11-29-rl-lr-reraise-banked-union.md)) is live and unread.
- **Rule.** An arm A ∈ {L3, L10} **qualifies** iff its recal gate passed, the 95 % **upper bound of its final
  deciding read vs W is ≥ 0**, and **its point estimate is > 0** (revision 1, #1570 review note 1).
  - Without the last clause, an arm reading E = −4 [−9.5, +1.5] vs W would be chosen over the floor. The owner's
    direction is a higher rate, so "not shown worse" is enough, but a raised rate should not be chosen on a negative
    point estimate. Both clauses are needed; the harness checks the case (two arms with UB ≥ 0 and E ≤ 0 give floor).
  - The chosen arm is the qualifying arm with the **higher point estimate** (L3 on an exact tie).
  - If no arm qualifies, the choice is **floor** (W's flat 3e-6).
- **Within each generation:**
  - L3 runs one cosine from 9e-6 to 3e-6 over the generation's planned updates (`--lr P --lr-floor 3e-06
    --lr-schedule cosine-phase`, the matrix group at 20× throughout);
  - L10 runs the same from 3e-5;
  - floor runs flat at 3e-6.
- **The launcher refuses (exit 91) unless the bank's `LR_ARM` file holds exactly `arm=<L3|L10|floor> pr=<N>`.** N is the merged PR
  of the LR verdict. `lr_arm_fv.py` recomputes the rule from the LR bank's own banked gates and deciding reads, and the
  launcher also refuses if the file names a different arm.
  - It refuses while the LR run is unfinished. This was checked against the real banks: with a copy of this bank,
    every real pin passes and the launcher stops at 91 because the LR run is still running.
  - The arm, the PR and generation 1's recal anchor are written into `run/inputs.txt`, so a later change refuses (84).
- **Take-effect check per generation** (`lr_check_fv.py`). This is the LR bank's `lr_check.py` for one phase, in both of
  the pin's schedules. A miss writes `HOLD_LR_G<g>`. It checks:
  - the settings, and base_lrs = [lr × LR0/LR2 of the parent, lr, lr, lr] with group 0 at 20 × lr;
  - the scheduler record: `GroupFloorCosine` with T_0 = U and per-group floors, or flat's T_0 1e9 scalar floor;
  - the realised lrs against the closed form, at three observations: the end-of-phase records, the half-way snapshot
    and the saved optimizer in `model.pt`;
  - that the cosine reached the floor;
  - non-LR optimizer fields and the value mix equal G3's.

  The smoke runs at the peak, flat (the pinned smoke cannot build a cosine-phase trainer). It requires group 0 at
  20 × peak after update 1.
- **Verified on the real trainer's output, no GPU:**
  - the flat branch passes every check on G3's real train dir (`FV/prelaunch/lrchk_fv_on_G3.json` [`6508fb6a`]);
  - the cosine branch passes every check, at relative 1e-12, on the LR run's real phase L3p1 (cosine 9e-6 →
    8.1102e-6 over 4,284 updates, init the SL base): `FV/prelaunch/lrchk_fv_on_L3p1.json` [`dea21712`], from
    `~/chess-artifacts/operations/rl-lr-reraise/run/arm_L3p1/gen_0001/train/metrics.json` [`a5fb2be0`];
  - the harness runs the mutant, a trainer that records `--lr 9e-06 cosine-phase` but runs the flat 3e-6, and gets
    `HOLD_LR_G1`.

## Yardstick and rule

**Reads.** Every deciding read is at 64 sims, played seat-balanced by lib23's `run_v3_match.sh` (`--on-max-plies draw`;
a seat over the 0.25 % max-plies bound holds) on `eval.pgn`, paired by opening, with opening-clustered 95 % intervals.
The estimator is `contrast_fv.py`: the gen-3 bank's `contrast_g3.py` with the arm's name as an argument, using the
pinned `contrast_v2.py` helpers. Each read is one look of **12,800 games (6,400 per seat)**:

| Read | Seed |
|---|---|
| **G1 vs the SL base** | 2026113051 |
| **G2 vs G1_baked** | 2026113052 |
| **G2 vs the SL base** | 2026113051 (the same openings as G1's read) |

At this size the expected 95 % half-width is about ±4.5 Elo (G3's 9,600-game read: ±5.15).

**Rule** (`rule_fv.py`, pre-committed):
- **After G1.**
  - If the **UB of G1 vs SL is < +8.5**: **stop**. There is no second collect, and the verdict is "FAIL at G1".
  - Otherwise continue to G2, whether or not the step-1 bar below is met.
- **After G2, SUCCESS iff all of:**
  - E(G1 vs SL) ≥ **+15** and LB(G1 vs SL) > **+8.5**;
  - LB(G2 vs G1) > **0**;
  - E(G2 vs SL) ≥ **+25**.
- **FAIL (no stacking)** iff UB(G2 vs G1) < 0.
- **Otherwise AMBIGUOUS.** Exactly one of these applies, checked in order:
  - **A1:** the step-1 bar is met and G2 vs G1 is not resolved: "one fast generation shown; stacking not shown".
  - **A2:** the step-1 bar is met and LB(G2 vs G1) > 0, but E(G2 vs SL) < +25: "two positive steps; the two-step total is
    below the bar".
  - **A3:** the step-1 bar is missed (E < +15 or LB ≤ +8.5, with UB ≥ +8.5): "step 1 below the bar; the G2 reads are
    reported".

  An ambiguous label triggers nothing. Nothing is extended, re-read or collected; the owner decides.
- **The A3 branch spends about 21 GPU-h after SUCCESS has become impossible** (revision 1, #1570 review note 2). If
  G1 reads in [about +4, +15), the stop rule does not fire, but the step-1 bar is missed, so SUCCESS is out of reach.
  G2 still runs: its collect, training and two reads cost about 20.2 GPU-h projected (22.5 capped; see the budget). It
  runs on purpose: G2 vs G1 is the only reading of whether a second fast generation **stacks** on the first, which
  the owner's plan for millions of games depends on whatever G1's size. A weak but positive G1 that stacks is a
  different result from one that does not.
- **Operating characteristics** (SD of E ≈ 2.3 Elo at 12,800 games):
  - The step-1 bar is effectively E ≥ +15. A true +15 meets it half the time, a true +18 about 90 % of the time.
  - The stop rule fires when E < about +4.
  - LB(G2 vs G1) > 0 needs E(G2 vs G1) above about +4.5.
  - **G2 vs SL reuses G1 vs SL's openings (seed 2026113051).** This raises the near-miss false-success rate (true G1
    +12, true G2 +20). With independent reads it is about 0.097 × 0.94 × 0.015 ≈ 0.14 %. With the shared seed, at an
    assumed opening correlation ρ = 0.5 between the two reads, it is **about 0.6 %** (revision 1, #1570 review note 4,
    from the review's own computation). At a true G1 of +8.5 it is about 2e-5. The shared seed raises this error about
    4×, but it stays below 1 %; the binding clause is E(G1 vs SL) ≥ +15.
- **Reported only:** G1 vs `W_baked.pt` (seed 2026113053, 2,400 per seat, 4,800 games), at the end, or at the stop. W's
  union cost about 17–18.5 GPU-h of stock collection at 496–546k rows/h; a fast generation's collect is ≤ 16 GPU-h. This
  is the closest compute-matched comparison available, though W's rows are off-policy from four actors.
- **Not played** (owner: no nice-to-have tests): no 1-, 16- or 256-sim reads.

## Guards

- **Fast-game outcome bias: a frozen stock-position panel.**
  - *The panel.* `pool_G3`'s 1,367 hold-out games (139,949 rows, stock 64 sims from RO; manifest `d4b72b87`). No net of
    this record trains on them.
  - *The tool.* `panel_nll_fv.py` computes each net's value NLL to the outcome using only the pin's own pieces: the
    loader and split that `fit_value_recal.py` uses, the arena's model loader, and the trainer's held-out forward and
    NLL expression.
  - *Validation first (`panel_ref`, Stage 0).* RO_baked must reproduce the gen-3 trainer's own `heldout_before`
    value_nll on these rows, 0.7487183, within 0.002, with the same 139,949 rows. Otherwise `HOLD_PANEL_TOOL`, and
    nothing is collected. The SL base and W's raw phase-4 model are reported beside it.
  - *Per generation.* `HOLD_PANEL_G<g>` if value NLL(raw trained net) > NLL(its init) + **0.0100**. The margin is the LR
    record's value margin, derived from W: W1 cut its hold-out value NLL by 0.0749, and later phases moved theirs by at
    most 0.0023. A healthy stock generation lowered this very panel: G3 moved it 0.7487 → 0.7071.
- **Divergence on the generation's own hold-out** (`lr_check_fv.py`): `HOLD_DIVERGE_G<g>` on a non-finite loss or
  metric, or on held-out policy CE or value NLL above its start + 0.0100.
- **Recal gate per generation, anchored on the parent's fit** (`recal_bounds_fv.py`, the LR bank's
  `recal_bounds_lr.py` rule with the anchor read from a file):
  - *The box.* With a = ln T_anchor and c = b_anchor: ln T ∈ [min(2a, −a), max(2a, −a)] and b ∈ [min(2c, −c),
    max(2c, −c)], at both snapshots and at the final.
  - *R2.* Final vs the half-way snapshot, |Δ ln T| and |Δb| each ≤ 0.10 × s. Here s is the generation's second-half
    mean LR over 3e-6: L3 1.3634, L10 2.6352, floor 1.
  - *Generation 1's anchor.* The SL base's own fit is the identity, so the anchor is the final fit of the run the LR
    rule chose: the same recipe at the same rate, from the SL base, on the same rows, against the same reference. That
    is `fits_<A>/recal_final.json`, or W's fit for floor.
  - *Generation 2's anchor.* G1's own final fit.
  - *Anchors close to the identity.* An anchor within 0.01 of the identity holds.
  - *A miss* writes `HOLD_RECAL_G<g>`.
  - *Checked on W.* Applied to W's own fits with W's anchor, it reproduces the LR bank's box [0.3734, 1.6365] ×
    [−0.8979, +0.4489] and passes (`FV/prelaunch/recal_bounds_fv_on_W.json` [`4db6624b`]).
- **Host RAM:** a collect above **2.6M rows** holds before the retarget. lib23's 86 GiB floor applies before every
  smoke and train.
- **Max plies.** Seats use the draw rule with the 0.25 % bound. Collects must have ≤ 0.25 % unresolved or capped games;
  under strict Syzygy those rows are dropped, so outcomes would be biased toward short games.
- **Settings compared by value.** ckcollect (collect_C's settings but the four registered knobs) and `same_<g>` (G3's
  train settings but seed, snapshots, matrix multiplier and the LR keys, each against its expected value) compare
  values, never a run-dir path.
- **GPU.**
  - `FV_GO` and the operator release line `fv idle_mib=<MiB> <ISO time>`.
  - `gpu_guard_fv.sh` is the LR guard with stage `fv`. It also takes the LR re-raise bank's lock read-only, so it
    refuses while that run holds it, and it re-guards before every GPU step and seat.
  - **Idle rule (revision 2):** `idle_mib` ≤ 6144, memory within [idle − 512, idle + 1536] MiB, utilisation < 20 % over
    5 samples. The worst case it admits is 7,680 MiB of desktop memory (idle 6,144 + 1,536) on the card's 32,607 MiB
    (nvidia-smi total). Against the measured peaks at this pin, that leaves:
    - training: about 7.1 GiB (32,607 − 7,680 − 17,364 MiB peak reserved in G3's and both pre-cooldown arms' smokes −
      about 495 MiB CUDA context = 7,068 MiB);
    - collect: about 16.5 GiB (3 × 2,684 MiB measured per process at 3 × 128 and 64 sims = 8,052 MiB; the collect's own
      check needs 8.65 GiB, G3's `gpu_memory_check`, and still passes).

    At the 4.3 GB baseline of the case that prompted this, both margins are about 3.2 GiB larger. The guard checks only
    between steps, so desktop memory that grows **during** a step is not caught. A training OOM would end that step,
    and the relaunch resumes at the failed step.
  - `CUDA_VISIBLE_DEVICES` empty is refused (94), and so are the test-only variables.
- **Resume.** A step whose exit reads 0 is skipped. A collect resumes at game granularity (#1444). A DONE seat is never
  replayed.
- **Stopping.** `$FV/run/STAGE_STOP` (with `FV=$HOME/chess-artifacts/operations/rl-fast-volume`, see Launch) stops the
  launcher cleanly at the next stage boundary (exit 80; move it aside to continue). The boundaries are bench,
  collect_G1, train_G1, read_G1, collect_G2, train_G2, read_G2 and reported. `kill -TERM $(cat $FV/run/fv.pid)` stops
  at once.

## Confounds (named)

1. **The LR schedule is chosen by a verdict read on off-policy banked rows.** A schedule that helps W's union may act
   differently on fresh fast-game rows. The arm is a parameter, not a variable of this record.
2. **Rows per GPU-hour fall 4.9× against stock** (0.68× on #1464's effective-row model). A failure here does not show
   that more games cannot help. It shows that this trade, at p = 0.08, does not beat the floor recipe's one pass.
3. **33 % replayed starts per generation,** and every G2 start was a G1 start. The within-collect repeat bound bounds
   duplicate rows, not opening diversity.
4. **The recal anchor of G1 is a different run's fit** (the LR-chosen arm or W), on the same rows and reference.
5. **One seed per generation,** and no stock-collect control arm at equal GPU-hours. G1 vs W is the nearest
   comparison, and it is reported only.
6. **(Amendment 2) G1's value labels come from 8-sim play** (0.355 draw share of rows vs about 0.51 in the stock
   pools). The bake maps G1 back to the SL scale on stock rows. If G1 fails, separate this from "fast games carry too
   little signal" by raw-policy regret and value regret beside Elo; see Amendment 2.

## Recovery

Nothing live changes. Every other bank is read only, and outputs go under `rl-fast-volume/run/` only. A HOLD stops the
launcher with nothing past the failing step. A failed step reruns from its start; earlier exit-0 steps are kept, and a
collect resumes.

## Budget and timeline

Measured bases:
- matches: 4,718 and 4,855 games/h at 64 sims (G3's two looks, from the step markers);
- training: G3's step took 35.8 min for 5,286 updates (25.5 min of updates at 3.45 / s); smoke 6.7 min, three fits
  16.7 min, bake 2.9 min;
- the CPU stages take about 0.4 h per generation with the GPU idle (G3: retarget 12.9 min and rt_check 8.3 min for
  2.85M rows).

| Stage | Projected GPU-h | Cap GPU-h |
|---|---:|---:|
| Stage 0: 2 × 2,000-game bench, panel_ref | 0.4 | 0.6 |
| G1 collect (N ≈ 230k at ~16.5k/h steady) | 14.0 | 16.0 |
| G1 smoke, train (~3,300 updates), panel, 3 fits, bake | 0.9 | 1.0 |
| G1 read: G1 vs SL, 12,800 (+ 4-game smoke) | 2.7 | 2.8 |
| G2 collect | 14.0 | 16.0 |
| G2 smoke, train, panel, fits, bake | 0.9 | 1.0 |
| G2 reads: vs G1 and vs SL, 2 × 12,800 | 5.3 | 5.5 |
| Reported: G1 vs W, 4,800 | 1.0 | 1.0 |
| **Total** | **39.2** | **43.9** |
| Stop at G1 (Stage 0, G1, G1 read, reported) | 19.0 | 21.4 |

The total is within the 48 GPU-h target. **Timeline from launch L**, after the LR verdict merges and the GPU is released:

| Time | Event |
|---|---|
| L + 0.5 h | Stage 0 read |
| L + 15 h | G1 collected |
| L + 16 h | G1 baked |
| **L + 18.5 h** | **G1's read: the first "+15" answer, inside a day** |
| L + 33 h | G2 collected |
| L + 34.5 h | G2 baked |
| **L + 40 h** | **G2's reads and the verdict, inside two days** |

## Bank and launcher

`~/chess-artifacts/operations/rl-fast-volume/` (launcher `launch_fv.sh`, sha256
`313a9bdf2a83491a783516769c47404c09ea3e571bf8780f1956dea2cf24e300` at revision 2; it was `f2d534c9…` at revision 1 and
`8fd772a60b64e6ce159e20697ccd3f3f754662df3fbf3e1fc40af2c025e6129d` at registration. Each revision changed only its
`SUMS_SHA` line (revision 1: `lr_arm_fv.py` changed) and, at revision 2, its `GUARD_SHA` line too (the guard changed)):

| File | sha256 | Role |
|---|---|---|
| `FV/launch_fv.sh` | `313a9bdf` | the launcher (adapted from `launch_g3.sh`: collect / retarget / train; and `launch_lr.sh`: LR checks) |
| `FV/SHA256SUMS` | `01c0e8a8` | lists the eleven files below; pinned in the launcher (`44354787` at revision 1, `027f1074` at registration) |
| `FV/bench_fv.py` | `e09a0c7c` | Stage 0 read, the choice rule, the generation size |
| `FV/lr_arm_fv.py` | `d8f1d08a` | the LR rule recomputed from the LR bank; `LR_ARM` must match (revision 1: E > 0 added; `3576f4d5` at registration) |
| `FV/lr_check_fv.py` | `55088365` | the take-effect check (flat or cosine-phase) and the divergence rule |
| `FV/panel_nll_fv.py` | `3266a2dd` | frozen-panel value NLL (torch; the only new GPU code) |
| `FV/panel_gate_fv.py` | `3ae67420` | the panel tool's validation and the per-generation panel gate |
| `FV/recal_bounds_fv.py` | `8ce97864` | the recal gate anchored on the parent's fit |
| `FV/contrast_fv.py` | `fed4ba45` | `contrast_g3.py` with `--arm`, one look, no rule |
| `FV/rule_fv.py` | `421a18be` | the pre-committed rule (after G1; final) |
| `FV/saved_lr.py` | `87995aef` | unchanged copy |
| `FV/gpu_guard_fv.sh` | `417ff6c1` | `gpu_guard_lr.sh` with stage `fv`, this bank, the LR lock read only; revision 2's idle rule (`8326d22a` before) |
| `FV/gpu_scan.sh` | `d1aee351` | unchanged copy |

Pinned read-only inputs beyond those:
- `SHA256SUMS.step23` `9f7cc7b2…`, `rt_check.py` `0121fcc9…`, `rt_fidelity_a1.py` `5131a488…`, `stage2_flags.sh`
  `043b4810…`, collect_C's manifest `6b602719…`;
- at the pin: `fit_value_recal.py` `37e27420…`, `retarget.py` `2147719a…`, `learn.py` `bfb34c92…`;
- nets: `sl_base.pt` `a39f900c…`, `W_baked.pt` `17743cbe…`, W's raw phase-4 model `4c21b74a…`, `fits_W` `c0daa0c5…`,
  `RO_baked.pt` `40b5117d…`;
- G3's train manifest `1609636b…` and metrics `20c3d439…`, pool_G3's manifest `d4b72b87…`, and the pilot's collect
  manifest `61fc049f…` and `games.jsonl` `0ac540bf…`.

Also banked: the Codex scoping answer (`FV/scoping-20261129/codex_proof_scoping.out` [`e0af1c44`]; its numbers were
leads, and every one relied on above was re-read from the files cited) and the start audit (`FV/prelaunch/start_audit.py`
[`e771cf01`]).

**Launch.** Every path is absolute, with no `cd`. Before this fix the log path was relative, so where it landed
depended on the shell's directory. Set the bank once, on its own line:

```bash
FV=$HOME/chess-artifacts/operations/rl-fast-volume
```

1. Once the LR verdict is merged, `echo "arm=<A> pr=<N>" > $FV/LR_ARM` and `echo go > $FV/FV_GO`.
2. Add the `fv` release line to `$FV/GPU_RELEASED_BY_OPERATOR`, replacing any older `fv` line. Like the pre-cooldown
   bank's, it is a chosen baseline that covers both quiet and busy desktop readings (band [idle − 512, idle + 1536]).
3. Launch:

   ```bash
   mkdir -p $FV/run
   setsid nohup $FV/launch_fv.sh > $FV/run/fv.log 2>&1 &
   ```

### Harness (fake HOME, no torch, no GPU)

`FV/test/harness_fv.sh` [`23646337`] with `FV/test/fake_fv.py` [`89e9da1f`]: **PASS=35 WRONG=0**, rerun at revision 2
(`FV/test/harness_fv.out` [`263eae23`]; 35 of 35 at revision 1, 34 of 34 at registration). Its guard is a stub, so
revision 2's idle rule is tested on the real guard by `FV/test/harness_guard_idle.sh` [`211009e5`]: **PASS=10 WRONG=0**
(`FV/test/harness_guard_idle.out` [`299c8c75`]). It covers 4.6 GB at 8 % accepted on a 4.3 GB baseline, 14.8 GB
refused, 25 % refused, `idle_mib` 7000 refused, and the band, cap and utilisation edges. Revision 1's added check is
note 1's case. Its mutant was run:
the registration's `lr_arm_fv.py` refuses `arm=floor` on that input (exit 2), so the check fails; the revised file
accepts it (exit 0).
- **What runs for real:** every stdlib tool of this bank, `contrast_v2.py`, `seat_state_v.py`, `rt_check.py`,
  `rt_fidelity_a1.py` (with the gen-3 stub pin), and every inline check.
- **What the fakes stand in for:** the collect, retarget, trainer, planner, smoke, fits, bake, panel and arena. They
  are built on the gen-3 harness's fakes. The fake trainer models both of the pin's schedules with the position rule.
- **Inputs:** the real SL base's saved lrs, G3's real train records as templates, and the real pilot `games.jsonl`.

Covered:
- **refusals:** 90, 94, 93, 81, and 91 (no `LR_ARM`, the wrong arm, no PR);
- **the LR rule's E > 0 clause** (revision 1): L3 −4.0 [−9.5, +1.5] and L10 −3.0 [−8.5, +2.5] give floor;
- **`STAGE_STOP`:** before Stage 0, and arriving during it (Stage 0 finishes, then exit 80 before collect_G1);
- **Stage 0:** both branches of the choice rule (B8 faster but 8 pp more decisive → 16; B8 faster and comparable → 8,
  N capped by the row term), the size formula, and pilot matching;
- **`HOLD_PANEL_TOOL`:** a panel tool off by 0.01 holds before any collect;
- **resume:** an interrupted G1 collect resumes with the identical command;
- **take-effect mutant:** `HOLD_LR_G1`;
- **host RAM:** a 2.7M-row collect gives `HOLD_COLLECT_G1`;
- **divergence:** `HOLD_DIVERGE_G1`;
- **panel rise:** `HOLD_PANEL_G1`;
- **floor arm with the stop rule:** flat flags, the flat check, the anchor on W, no G2 collect, G1 vs W read, verdict
  `fail_g1`;
- **parent-anchored recal:** G2's final b −0.60 holds on G1's box (b ≥ −0.46) though G1's own box would pass it;
- **the clean L3 pass:**
  - Stage 0's choice used by both collects, and G2's actor is G1_baked;
  - cosine flags with every take-effect check passing;
  - `same_<g>` with by-design keys only;
  - fit references SL then G1_baked, on pool_G3;
  - panels before and after;
  - every seat drawn at max plies;
  - read seeds and sizes as registered;
  - verdict `success`;
- **relaunch:** a relaunch does nothing.

### Not verified without the GPU (stated plainly)

- `panel_nll_fv.py` has never run (it imports torch). `panel_ref` checks it against the trainer's own number on the GPU
  before any generation is collected. A mismatch holds and costs minutes.
- The realised fast/full throughput, rows/game and decisive share at p = 0.08. These are extrapolated from the 11-21
  bench (same actor, older pin); Stage 0 measures them and sizes the generation from the measurement.
- `rt_fidelity_a1.py` on fast-game collects. Its saturated-root class must stay ≤ 4 % of the sample. The SL base's
  saturated share in fast games is unknown, so a breach holds (`HOLD_RETARGET_G<g>`).
- GPU memory (the smoke measures it) and host RAM at ~1.8M rows (bounded at 2.6M).
- Whether a re-raised generation passes its recal gate (Confound 4); a hold stops the run and the owner decides.
- Whether `LR_ARM`'s PR is merged. The launcher checks the arm against the banked reads; the PR number is the owner's
  statement.
