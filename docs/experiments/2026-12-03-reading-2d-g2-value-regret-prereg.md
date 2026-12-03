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
shift (the raw value is trained on fast-game outcomes) with a different bake reference. G2 holds the recipe fixed and adds one generation of depth, which separates part of that.

## Instrument (identical to 2b and 2c)

- `scripts/value_regret.py --input-encoding stored --matched-rows <bank>/inputs/audit_set_v1.matched_rows.npz
  --device cpu --min-pieces 8 --dump-per-position`, at the default batch size 256.
- Pin worktree `d08b03adb`.
- Matched-rows index sha256 `f6041720345583f026f1ef7c5584acab707ae9f107625de7b1e7c345b6dc4a04`.
- Frozen audit set `audit_set_v1`: the same 3,723 positions (≥ 8 pieces) in 774 game clusters, with the same deep-SF
  labels.
- Paired by position. Bootstrap over `game_cluster_id` clusters, 2,000 draws, seed 20261203.
- Reused, not re-run, cited by sha256 as listed in bank manifest `5ab6bb7b`:
  - SL's `out/vr_stored_SL.jsonl` (2b), `68156d952f9e2131a4fd32694dcad27d75a4254ee9709429f19d263adcde0b2c`;
  - G1's `out/vr_stored_G1b.jsonl` (2c), `29f3fadcb079fa38f3becf22ef936adff7917bfcdbbbfa3c4266036d0c0e5fe3`;
  - G1's `out/vr_stored_G1raw.jsonl` (2c), `a779eb997660459703832248ecba4e35c6e09565f91ee1d826e871d0980f8bda`.
- Scripts, in the lineage bank `~/chess-artifacts/operations/rl-lineage-mechanism-20261201/scripts/`:
  - `run_r2d_g2.sh` (sha256 `8c2125119fa36c3738d0c11315b35eefe344641b4672ea8b4da82ba00189f286`).
    - The real run is `run_r2d_g2.sh real G2_BAKED_PT G2_RAW_PT`. It writes ONLY `<bank>/out/r2d/` and refuses if that
      exists.
    - A dry run is `run_r2d_g2.sh dry OUTDIR …`. OUTDIR must not exist and must not lie under `<bank>/out/`.
    - It refuses a missing or empty checkpoint (exit 3) and an existing or forbidden OUTDIR (exit 4).
    - It refuses (exit 5) unless the baked file's bake manifest `<BAKED>.json` has `src_sha256` equal to the raw file's
      sha256 and `out_sha256` equal to the baked file's sha256.
    - It runs CPU only with CUDA hidden, nice 19, CPUs 0-15 and 4 threads, and logs both checkpoints' sha256.
  - `r2d_analyze.py` (sha256 `c544f62429a972dc42291d33fda13a211af7d35de8c33d94802b7cae28b78931`).
    - The real analysis is `r2d_analyze.py real`. It reads `out/r2d/` and writes ONLY `out/reading2d.json`, refusing
      if that exists.
    - A dry analysis is `r2d_analyze.py dry OUTDIR OUT.json`, and OUT.json may not lie under `out/`.
    - It uses `r2b_analyze.py`'s estimator (sha256 `4953ddaa…`).
    - **It refuses unless every arm (SL, G1 baked, G1 raw, G2 baked, G2 raw) covers exactly the same 3,723 positions in
      774 clusters.** No position can be dropped silently.
  - After the readout, the bank's `SHA256SUMS` is re-stamped, with the earlier manifest kept. Until then, these scripts
    are pinned only by the sha256s above.
  - Interpreter: the main venv's Python, inference only. The `lint-ci-pin` venv is Python 3.13 and cannot import the
    pin's cpython-310 C extensions (checked).
- **Nets, pinned by path pattern.** These are the paths the fast-volume launcher writes, by analogy with G1. They are
  read-only.
  - **G2 baked** = `rl-fast-volume/run/G2_baked.pt`, the file G2's match plays (`read_2`, `--arm G2`). It is the
    pre-committed net, because play uses the baked net.
  - **G2 raw** = `rl-fast-volume/run/arm_G2/gen_0001/train/model.pt`. It is post-hoc.
  - The bake manifest `G2_baked.pt.json` must tie the two together (`src_sha256` = raw, `out_sha256` = baked), or the
    run refuses. `run.log` records both sha256s.
  - **A re-bake, or a second G2 checkpoint, voids this reading and needs a new pre-registration.**

## Pre-committed contrasts, in this order

**(a) G2 baked − G1 baked**
- If the interval excludes 0, it is **resolved**:
  - above 0: G2's value regret is worse than G1's, which is **consistent with** depth costing value regret within the
    fast recipe. It does not show it, because G2 − G1 also changes generation size, dose, the fast-game outcome labels the raw value
    is trained on, and the bake's reference net (SL for G1, G1 baked for G2);
  - below 0: G2 is better than G1.
- If the interval includes 0, the result is **NOT RESOLVED**; the half-width is stated.

**(b) G2 baked − SL**
- If the interval excludes 0, it is **resolved**:
  - above 0 means worse than SL, in the direction of kC/G3's ≈ +4 cp;
  - below 0 means better than SL.
- If the interval includes 0, the result is **NOT RESOLVED**; the half-width is stated.

**Joint reading for the 2c question.** It is stated only for the combinations below.
- **(a) resolved above 0 and (b) resolved above 0:** G2's value regret is worse than both G1's and SL's. That is
  **consistent with** "lineage depth costs 1-ply value regret" within the fast recipe. It is not shown, because dose,
  labels and the bake reference also change between G1 and G2, and the SL comparison does not control them.
- **(a) not resolved or below 0, and (b) not resolved or below 0:** consistent with "the fast-volume recipe avoids it"
  for one more generation. This does not prove it.
  - The depth explanation predicts about +4 cp for (b). An unresolved (b) contradicts it only if (b)'s **upper bound
    is below about +4 cp**. For example, +2 [−0.4, +4.4] is unresolved and still compatible with depth.
- **Any other combination** is reported as it reads, with no joint claim.

Post-hoc and labelled as such: G2 raw − SL and G2 raw − G1 raw.

## Confounds (stated in advance)

- **Label shift in the raw net.** G2's raw value head is trained on fast-game outcomes (outcome-only value, with
  fewer draws than stock games). The audit set is stock positions.
- **The bake is fitted differently.** As registered in `2026-11-29-rl-fast-volume-proof.md`, "Recal rows", and as
  G1's fit file `fits_G1/recal_final.json` shows, the bake is a temperature-and-draw-bias (T, b) fit by cross-entropy
  to the **reference net's WDL** (the parent: SL for G1, `G1_baked.pt` for G2). It is fitted on **`pool_G3`'s stock
  hold-out rows** (for G1: 139,949 rows, 1,367 games), not on the generation's own fast games or their outcomes.
  - The baked value is therefore the fast-trained raw head, rescaled by one global (T, b) to agree with the parent's
    WDL on stock positions.
  - Contrast (a) compares two nets whose bakes use different references, so a difference can come from the
    reference, not only from the raw head.
  - G1's bake changed this ruler by only 0.04 cp (2c: raw −0.29 vs baked −0.25).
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
and then `r2d_analyze.py` was run. That first run used the pre-review script versions (`921732e0…` / `3ea07a55…`). With G2 := G1, contrast (a) must read exactly 0. Contrast (b) must reproduce 2c's
G1 baked − SL of −0.25 [−2.63, +2.23].

Result (11:31–14:07 EST, CPU only, no `/dev/dxg` holder):
- The dry-run per-position files are byte-identical to 2c's `vr_stored_G1b.jsonl` and `vr_stored_G1raw.jsonl`.
- (a) reads **+0.0000 [+0.0000, +0.0000]**.
- (b) reads **−0.25 [−2.63, +2.23]** (−0.2525 [−2.6270, +2.2297]), the same as 2c.
- Post-hoc G2 raw − SL reads −0.29 [−2.71, +2.22], also the same as 2c.
- The refusal path was checked: a missing checkpoint exits 3 before anything runs.

**Re-check after the review's pinning changes** (scripts `8c212511…` / `c544f624…`):
- The per-position files are unchanged and were not re-scored. The value_regret invocation is identical; only the
  argument handling and checks changed.
- `r2d_analyze.py dry` on the same files reproduces (a) +0.0000 and (b) −0.2525 [−2.6270, +2.2297] exactly.
- A copy with one G2 position removed is REFUSED ("arm G2b covers 3722 positions / 774 clusters"), and no JSON is
  written.
- A dry analysis JSON under `out/` is refused.
- The run script refuses as designed:
  - a missing checkpoint exits 3;
  - an existing OUTDIR exits 4;
  - a dry OUTDIR under `out/` exits 4;
  - a baked/raw pair the bake manifest does not tie together (G1 baked with the SL base as "raw") exits 5.
- With the matching G1 pair, the manifest check passes. The run reached `start G2b`, and I stopped that test run
  myself.
