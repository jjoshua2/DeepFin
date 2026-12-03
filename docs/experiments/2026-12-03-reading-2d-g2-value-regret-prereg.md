# 2026-12-03: Reading 2d — fast-volume G2 on the stored-input value-regret ruler (pre-registration)

**Status: PRE-REGISTERED before the G2 net exists.** G2's collection ends at about 15:00 EST on 2026-12-03, and
training starts after about 16:30. No G2 checkpoint was looked for or read when this was written.

**This is a diagnostic. It is not strength and not a go/no-go gate.**
- The ruler measures depth-1 value ordering on a frozen audit set of stock positions.
- G1's mechanism readings under-predicted its +19.2 [+14.8, +23.6] over the SL base at 64 sims. G2's match decides,
  and this reading only sits beside it.

## Question

Reading 2c (in the [lineage record](2026-12-01-rl-lineage-mechanism-readings.md)) left two explanations open:
- **"Lineage depth costs 1-ply value regret."** The stock lineage nets kC (2 generations from SL) and G3 (4) are about
  +4 cp worse than SL. G1 (1 generation) is about equal to SL. On this explanation, G2 moves toward +4.
- **"The fast-volume recipe avoids it."** On this explanation, G2 stays about equal to SL.

2c's post-hoc G1 − kC/G3 gap (about −4.3 cp) has confounds: game count, 8-sim fast plies, lineage depth, and label
shift with recalibration. G2 holds the recipe fixed and adds one generation of depth, which separates part of that.

## Instrument (identical to 2b and 2c)

- `scripts/value_regret.py --input-encoding stored --matched-rows <bank>/inputs/audit_set_v1.matched_rows.npz
  --device cpu --min-pieces 8 --dump-per-position`, at the default batch size 256.
- Pin worktree `d08b03adb`.
- Matched-rows index sha256 `f6041720345583f026f1ef7c5584acab707ae9f107625de7b1e7c345b6dc4a04`.
- Frozen audit set `audit_set_v1`: the same 3,723 positions (≥ 8 pieces) in 774 game clusters, with the same deep-SF
  labels.
- Paired by position. Bootstrap over `game_cluster_id` clusters, 2,000 draws, seed 20261203.
- Reused, not re-run: SL's `out/vr_stored_SL.jsonl` (2b), and G1's `out/vr_stored_G1b.jsonl` / `vr_stored_G1raw.jsonl`
  (2c).
- Scripts, in the lineage bank `~/chess-artifacts/operations/rl-lineage-mechanism-20261201/scripts/`:
  - `run_r2d_g2.sh` (sha256 `921732e0b2ba2d46f28afce547a274c421c224c80c3db166ef60a7bed33401b0`): `run_r2d_g2.sh OUTDIR
    G2_BAKED_PT G2_RAW_PT`. It refuses a missing checkpoint or a non-empty OUTDIR, runs CPU only with CUDA hidden, nice
    19, CPUs 0-15 and 4 threads, and logs both checkpoints' sha256.
  - `r2d_analyze.py` (sha256 `3ea07a5567e04db8b0983d423f2042fea86ed674b9d2f70c7172e1e6bb19b9da`): `r2d_analyze.py OUTDIR
    OUT.json`. It uses `r2b_analyze.py`'s estimator (sha256 `4953ddaa…`).
  - Interpreter: the main venv's Python, inference only. The `lint-ci-pin` venv is Python 3.13 and cannot import the
    pin's cpython-310 C extensions (checked).
- **Nets.** G2 baked is the pre-committed net, because play uses the baked net. G2 raw is post-hoc. Each is identified
  by path AND sha256, which `run.log` records when it is read. Neither path is known yet.

## Pre-committed contrasts, in this order

**(a) G2 baked − G1 baked**
- If the interval excludes 0, it is **resolved**:
  - above 0 means G2's value regret is worse than G1's, so depth costs value regret within the fast recipe;
  - below 0 means G2 is better than G1.
- If the interval includes 0, the result is **NOT RESOLVED**; the half-width is stated.

**(b) G2 baked − SL**
- If the interval excludes 0, it is **resolved**:
  - above 0 means worse than SL, in the direction of kC/G3's ≈ +4 cp;
  - below 0 means better than SL.
- If the interval includes 0, the result is **NOT RESOLVED**; the half-width is stated.

**Joint reading for the 2c question.** It is stated only for the combinations below.
- **(a) resolved above 0 and (b) resolved above 0:** "lineage depth costs 1-ply value regret" holds within the fast
  recipe too.
- **(a) not resolved or below 0, and (b) not resolved or below 0:** consistent with "the fast-volume recipe avoids it"
  for one more generation. This does not prove it.
- **Any other combination** is reported as it reads, with no joint claim.

Post-hoc and labelled as such: G2 raw − SL and G2 raw − G1 raw.

## Confounds (stated in advance)

- **Label shift.** G2's value is fitted to fast-game outcomes (fewer draws), and its recalibration is fitted on its
  own; the audit set is stock positions.
- **Generation size.** G2's dose (games, rows, updates) is whatever the fast-volume run produces. It is not matched
  to G1's or to the stock lineage's.
- **Parent.** G2's parent is G1. G2 − G1 measures one fast generation on top of G1, not depth in the stock lineage.
- **Ruler limits.** The ruler measures 1-ply value ordering on stock positions, not ranking alone, and not strength.
  The FEN-encoding questions were settled in 2b: history effects there were under 1 cp, and the encoder drift is
  common to all nets.

## Companion readings for the G2 verdict (beside Elo, not deciding)

These are the same scripts and estimators as the G1 mechanism bank, `rl-fast-volume-g1-mechanism-20261203`, run in a
new bank `~/chess-artifacts/operations/rl-fast-volume-g2-mechanism-<date>/`.
- That bank's `scripts/` are copied from the G1 bank, and its `nets.tsv` lists SL, G1 and G2 raw (path and sha256).
- `out/rc_SL.npz` and `out/rc_G1.npz` are reused from the G1 bank, with their sha256 verified.

All commands run with cwd = the pin worktree, `PYTHONPATH=.`, `CUDA_VISIBLE_DEVICES=`, nice 19 and CPUs 0-15.

- **Raw-policy deep-SF regret and sibling ordering** (readings 1 and 3) for G2 − G1 and G2 − SL, on the 2,433 audit
  rows and 38,705 clear+ pairs, with a game bootstrap:
  `python $N/scripts/roots_children.py G2 <G2_raw.pt> $N/out/rc_G2.npz`, then
  `python $N/scripts/analyze.py $N/out/readings_r13.json`.
- **G2 raw P(draw), predicted against realised, on stock rows (the pool_G3 hold-out) and fast rows (the pool_G1
  hold-out)**, plus value NLL and policy KL:
  - `python $N/scripts/reading4_rows.py <pool_G3 collect> 2500 $N/out/r4_G3.npz SL=<sl_base.pt> G1=<G1 raw> G2=<G2 raw>`
  - `python $N/scripts/reading4_rows.py <pool_G1 collect> 2500 $N/out/r4_FV.npz SL=<sl_base.pt> G1=<G1 raw> G2=<G2 raw>`
  - `python $N/scripts/draw_rates.py $N/out/draw_rates.json G3 FV --recal G2:<T>:<b>`
  - `python $N/scripts/reading4_analyze.py $N/out/reading4.json G3:G2:G1 G3:G2:SL FV:G2:G1 FV:G2:SL`
  - The rows are the same game-level hold-out and stride as the G1 bank, so the SL and G1 values reproduce the G1
    bank's numbers. That is the control.

## Dry check of the 2d pipeline (before G2 exists)

`run_r2d_g2.sh` was run end-to-end on G1 (baked `f14039d1…`, raw `1139fc1d…`) into a scratch directory, not `out/`,
and then `r2d_analyze.py` was run. With G2 := G1, contrast (a) must read exactly 0. Contrast (b) must reproduce 2c's
G1 baked − SL of −0.25 [−2.63, +2.23].

Result (11:31–14:07 EST, CPU only, no `/dev/dxg` holder):
- The dry-run per-position files are byte-identical to 2c's `vr_stored_G1b.jsonl` and `vr_stored_G1raw.jsonl`.
- (a) reads **+0.0000 [+0.0000, +0.0000]**.
- (b) reads **−0.25 [−2.63, +2.23]** (−0.2525 [−2.6270, +2.2297]), the same as 2c.
- Post-hoc G2 raw − SL reads −0.29 [−2.71, +2.22], also the same as 2c.
- The refusal path was checked: a missing checkpoint exits 3 before anything runs.
