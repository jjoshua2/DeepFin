# RL: does the value bake still help play, and does training from the raw parent help? (step 1 read 12-02: keep the bake for play; step 2 not launched)

Registered as a record only (12-01). Step 1 was launched on 12-02 and read the same day (verdict below). Step 2 has no
launcher and is not launched; the section "What the launcher needs" says what one must do. Both steps run at the deep/fast pin `d08b03adb`
(`~/projects/chess-worktrees/rl-deep-fast-d08b03adb`, read only), where every lineage net was trained, baked and
played. No `TrainerConfig` / `TrainSettings` field is added, and the live fast-volume proof is not touched.

## Step 1 verdict (read 2026-12-02): baked better, keep the bake for play

**Verdict by the pre-committed rule: "baked better", so the bake stays for play.** The rule is applied to the banked
finals only, by `BP/bp_check.py verdict`. Both pairs resolve with the same sign, so the sign-conflict clause (checked
first) does not fire. The pooled UB95 is −19.52 < 0, so the pooled rule reads "baked better".

E = Elo(raw − baked), at 64 sims, seat-balanced, 6,400 games per seat, paired by opening:

| pair | look seed | games | E [95 % CI] | SE |
|---|---|---:|---|---:|
| G3 (raw `7ba1e971…` vs `G3_baked.pt` `f2b8022f…`) | 2026120201 | 12,800 | **−20.22 [−24.51, −15.93]** | 2.19 |
| O (raw `94ce9216…` vs `O_baked.pt` `b17c290e…`) | 2026120202 | 12,800 | **−24.89 [−29.19, −20.59]** | 2.19 |
| **pooled** (mean of the two E; SE = ½√(SE₁² + SE₂²)) | | 25,600 | **−22.56 [−25.59, −19.52]** | 1.55 |

The pooled interval treats the two pairs as independent, as registered. A robustness check that is not part of the rule
uses the largest possible positive covariance between the pairs, SE = ½(SE₁ + SE₂) = 2.19. Even then the UB is −18.26,
still below 0. No seat had a max-plies draw (0 of 25,600 games), so `HOLD_MAXPLIES` did not fire.

**Answer to the owner's question of 12-01** ("not convinced we need to rescale to be like SL … might be outdated"): **for
PLAY at 64 sims, the recalibration is worth about 20–25 Elo on these two outcome-only nets.** Playing them raw costs that
much.

**Banked finals** (sha256 read from disk on 12-02; paths relative to `BP/run/`):

| file | sha256 |
|---|---|
| `arenas/rawG3/rawG3_1_A.games.jsonl` (seat A: raw is the candidate) | `d00b47f03c8aadcbeca42ed04ab74afe2028c5744006096a6c126c8fee81c8c5` |
| `arenas/rawG3/rawG3_1_B.games.jsonl` (seat B: baked is the candidate) | `1fcba248381cc963dd10e29cac8f1ae2186abd65b781bb1049d54ffd91ef60ee` |
| `arenas/rawO/rawO_1_A.games.jsonl` | `2fb6f2953af40fff4f7621afe7e0148a1b957437ffb2e61f261bdd8860f9c336` |
| `arenas/rawO/rawO_1_B.games.jsonl` | `9c5ea14de03fcb0f498d78f09fb02d4d61d8874e7b546184d3559177bf22cf90` |
| `arenas/rawG3/rawG3_1_A.pergame.jsonl` | `4f70b659f1b6cf8685c4b786a970a35ace104f6429203c9b01348bb3e88aa55a` |
| `arenas/rawG3/rawG3_1_B.pergame.jsonl` | `fd5de692da8c643861191252d5ecceb666cce623da0c669b7d38d1309929efa1` |
| `arenas/rawO/rawO_1_A.pergame.jsonl` | `69e643a3211dca4e9951ba10acc3ea8f93b2237add05632e62a0631f0e3d6d19` |
| `arenas/rawO/rawO_1_B.pergame.jsonl` | `a269bc649581469854ef208c8000deb66d3f322e041c68be0d088962216c7f74` |
| `contrast_rawG3.json` | `f1ed300f069acfed405a010a214db0851aabce5cf8b77bf5a0aa9ce0fe84d72b` |
| `contrast_rawO.json` | `3fdd2c5d9f89bfc7ea38b34bba5440848bb7cc89a10091ed92c0c880009aa456` |
| `verdict_step1.json` | `060996f06eed07a0100e9dda153726b507762c8421cc75d49a421c9fb0294e02` |

Every seat's `.exit` reads 0. `verdict_step1.json` records the four seat-file sha256s above as its inputs. `run/inputs.txt`
pins launcher `dfd10394…`, `SHA256SUMS` `eb41f47b…`, pin `d08b03adb`, the four checkpoints, `eval.pgn` `067675c2…`,
n = 6400 and sims = 64. The bank's `SHA256SUMS` still verifies.

**`SHA256SUMS.outputs`**: `BP/SHA256SUMS.outputs` (sha256
`99e783e23a46a871360fbcbbe30c026b9eb8c4885645596f18aec2fbadb590f0`) lists all 48 files under `BP/run/` (game logs, PGNs,
per-game files, step markers, contrasts, verdict, logs). It was written on 12-02 after `BP_DONE`, beside `run/` and
outside it, so the launcher's own files are untouched.

**Second readings: reported, not deciding.** These come from `verdict_step1.json`, with W/D/L from the raw net's point
of view.

| pair | draw rate | mean plies | max-plies draws | raw as White W / D / L (score) | raw as Black W / D / L (score) |
|---|---:|---:|---:|---|---|
| G3 | 0.414 | 101.7 | 0 | 2,188 / 2,691 / 1,521 (0.552) | 1,187 / 2,614 / 2,599 (0.390) |
| O | 0.427 | 101.3 | 0 | 2,047 / 2,830 / 1,523 (0.541) | 1,160 / 2,639 / 2,601 (0.387) |
| pooled | 0.421 | 101.5 | 0 | 4,235 / 5,521 / 3,044 (0.547) | 2,347 / 5,253 / 5,200 (0.389) |

- The seat halves agree. G3's raw score is 0.465 in seat A and 0.476 in seat B; O's is 0.464 and 0.465. Draw rates range
  0.407–0.429 across the four seats, and mean length 100.5–102.1 plies.
- Both nets score more as White: raw scores above 0.5 as White and below as Black. The deficit shows when each colour
  is compared like for like. With the same colour, raw scores below the baked net:
  - G3: as White 0.552 vs baked's 0.610; as Black 0.390 vs baked's 0.448;
  - O: as White 0.541 vs 0.613; as Black 0.387 vs 0.459.

  The baked net's score with a colour is 1 − raw's score with the other colour. The shared White advantage is
  consistent with the opening book's White bias that the 12-01 draw audit found. This breakdown does not test that
  cause, and the seat-balanced verdict does not depend on it.

**What step 1 establishes, and what it does not.**
- **It establishes:** for PLAY at 64 sims, under this pin's search constants and game-end rule, the two outcome-only nets
  G3 and O are about 20–25 Elo stronger baked than raw. The effect has the same sign and a similar size on two nets
  from different lineages.
- **It does not establish:**
  - **anything about training initialisation.** Whether the next generation should train from the raw or the baked
    parent is step 2, which is not launched.
  - **anything about a retuned search.** `gumbel_c_scale`, `c_visit` and the completed-Q transform were tuned at the SL
    value scale. A raw net with retuned constants is untested (see "What step 1 does not test").
  - **other sim counts or other nets.** Only 64 sims was read. A net trained from a raw init (step 2's U) was not
    covered.
  - **the TCEC-style game-end rule** decided on 12-01. Step 1 ran under the pin's repetition handling, on purpose, for
    comparability with the lineage.

**Who operated.** Codex operated the GPU on 12-02 under the owner's approval. Its receipts are in
`~/chess-artifacts/operations/codex-gpu-20261202.md` (sha256 at 105 lines, read 12-02:
`58cbf385a5be8015551ed322f45df95357da3ffced886ff2600ad25672789ff5`; sections "11:11 park and bake-play launch",
"Bake-play Step 1 complete (16:30:17 ET)"). That receipt records the verdict sha256 `060996f0…`, which matches the
file. The steps:
- Codex parked fast-volume, which was stopped on `HOLD_RECAL_G1` with no fv process alive (`BP/FV_PARKED`).
- It wrote `BP/BP_GO` and the release line `bp idle_mib=3741 2026-12-02T11:11:00-05:00`.
- It verified every registered hash.
- It launched the pinned `launch_bp.sh` with full CPU affinity at 11:11 ET. The run reached `BP_DONE`, exit 0, at
  16:30:17 ET.

The 25,600 games took 5 h 19 min, about 4,810 games/h, which matches amendment 1's estimate of about 5.3 GPU-h.

**Step 2 (raw-init) is NOT launched. It needs its own reviewed bank.** The bake stays for play, so the rule keeps step 2
registered and meaningful. Its two branches stand:
- **Primary branch:** needs fast-volume's `FV_DONE` and a trained G2. Neither exists; fast-volume is on `HOLD_RECAL_G1`.
- **Fallback branch:** arm O′ on banked pool_C.

On 12-02 Codex audited the fallback's inputs read-only on one CPU core (receipts, 17:36 and 17:51 ET). The audit found:
- the kC raw (`6d679b16…`), kC baked (`c48a7b2c…`) and `O_baked.pt` checksums match this record;
- pool_C's collect manifest is `f5ba4cb33d4851c87372125003bbb47f80b579e0b28b97feafa6d197e3edc3e6`, the original launch
  pin;
- O's presentation receipt is present (`bece818d86879e9d032e26c533b97795faca1cd69dfcee41ce89a154befac71e`). It records
  seed 2026112703, one presentation, a 100 % game-outcome value target, and snapshots at 2,587 and 5,174 updates;
- among the 494 model tensors of kC raw and kC baked, only `value_wdl.net.2.weight` and `.bias` differ, and nothing
  outside the model differs, the optimizer block included.

A launch of the fallback before 19:00 ET was approved at 17:51 and did not happen: no step 2 bank or `BU_GO` route
existed. Neither `launch_bp.sh` nor the historical value follow-up launcher may stand in for one. A step 2 bank must:
- reuse the control's flags (sourced);
- check the presented row order against O's;
- pin both evaluation checkpoints;
- carry the take-effect checks below;
- be reviewed before launch.

This PR does not build it.

## Amendment 2 (12-02): the step 2 bank (pool_C fallback) is built, not launched

- **Bank** `~/chess-artifacts/operations/rl-bake-play-step2/` (`BU/`), separate from step 1's.
  - Launcher `launch_bu.sh` `f491404a20f2f103cf67520d36d261e232e9323cf579e734a623eedcbec4200b`.
  - `SHA256SUMS` `acd729da40abc198ed44124e3122a9c76aa25f302d09c089d6e785e74c0c3347`, pinned in the launcher.
  - Guard `gpu_guard_bu.sh` `8b1b15194bb56b22ff6ada2b39b90f36dc09cfcdaa9a116afcf72544a7611edc`.
  - Checker `bu_check.py` `e58dd27b2beb4eff97562e0e7219bce8cb996bda784c2aed6b839a1dc6f521bf`.
  - `presame_bu.py` `e0b9a7d0f60b3d4413dc2b2cb4080593452a03d05337d27e28b21157f94b6621`.
  - Seat runner `run_bu_match.sh` `0d4ad579acb0fdb8e6c116770af05571894a3e85d58131f78ca7514afcd49fe6`. It is step 1's
    runner with the interpreter override renamed.
  - Verbatim copies, each sha256 equal to its source: `ref_banked_pc.py` `4c79fb3c…` (pre-cooldown), and from the
    value follow-up's `SHA256SUMS.step23`: `planned_updates.py` `208995af…`, `train_smoke_v.py` `212e0a4a…`,
    `opt_check_v.py` `1c75c174…`, `recal_bounds.py` `1a50be12…`, `bake_recal.py` `786bb537…`.
  - Nothing was launched. No `BU_GO`, release line or `run/` exists.
- **Pin.** `d08b03adbd34ffc42b679ec5f3fa7e878da3eab6`, in step 1's own clean worktree
  `~/projects/chess-worktrees/rl-bake-play-d08b03adb`. It is checked to be at the pin, clean, importing its own
  extensions, with `fit_value_recal.py` `37e27420…`. It is used read only.
- **What it runs: the fallback above, as registered.**
  - The arm `Op` (O′) is arm O's recipe from kC raw (`6d679b16…`).
    - Phase B's `stage2_flags.sh` (`043b4810…`) is sourced with `KC` set to kC raw, so `--init-checkpoint` is the one
      flag that changes.
    - O's `arm_flags` and lib23's `collect_flags` are extracted and evaluated from the pinned `launch_step2.sh`
      (`2ba394c6…`) and `lib23.sh`, never retyped.
    - Seed 2026112703, 27,955 games, 5,174 updates, snapshots 2587 and 5174 (`plan_C.json` `4530e556…`).
  - The fits are against `kC_baked.pt`, on pool_C's hold-out. Then the control bank's `recal_bounds.py` gate and the
    bake.
  - The read is `Op_baked` vs `O_baked.pt` (`b17c290e…`) at 64 sims, 6,400 games per seat, look seed 2026120204, the
    pilot's `eval.pgn`, with `contrast_fv.py`.
  - Rule: better iff LB95 > 0, worse iff UB95 < 0. At SE ≈ 2.19 Elo, a true +6 Elo is detected about 80 % of the time
    (Φ(6 / 2.19 − 1.96) ≈ 0.78).
- **The take-effect checks are the record's, read from the consumer's own records** (`HOLD_VOID` on a miss):
  - the train manifest's `inputs.init_checkpoint.sha256` = kC raw;
  - its `config.settings` = O's, except the `optimizer_hparams_resolved.source` path;
  - `presented.npz` = O's receipt `bece818d…`;
  - `heldout_before.policy_ce` identical to O's, and `value_nll` different. Phase B's arm_C and the value follow-up's
    O and S reproduce `heldout_before` bit for bit from kC_baked, so "identical" is exact.

  Before any GPU step, a **presame** check (`HOLD_PRESAME`) compares the settings the pin's own `parser` /
  `check_run_config` expression would pin with O's `run_config.json` (`68729608…`). They must differ in exactly
  `init_checkpoint` and `collect_from`. O's optimizer / value-mix take-effect check also runs: `opt_check_v.py` vs phase
  B's arm_C, fraction 0.0.
- **Custody (one GPU job at a time).** The launcher refuses (91) in two cases:
  - while `rl-fast-volume/run/fv.pid` names a live `launch_fv.sh`;
  - unless fast-volume is done (`FV_DONE`) or parked by the operator (`BU/FV_PARKED`).

  Its guard holds EXCLUSIVE flocks for the launcher's whole lifetime, CPU steps included, on these launch locks:
  fast-volume, fit probe, bake-play step 1, sibling-compact (only if its lock file exists when bu starts) and every
  older bank. It exits 9 if any of them
  is already held. The fit probe writes no pid file, so its lock is how it is detected.

  No other bank's guard takes bu's own lock. The fast-volume and fit-probe guards each take `flock -n` on their OWN
  bank's lock, and that fails (9) while bu holds it. Sibling-compact's guard does the same if its lock file was present
  when bu started. Today that file does not exist, and sibling-compact's GPU mode is still blocked through the
  fast-volume lock. This was tested on the real lock section
  in `BU/test/harness_bu_extra.sh`: each own-lock acquisition is refused while bu holds it, and succeeds after.
  - **Operator rule anyway (owner's delegate, 12-02):** start no fast-volume, fit-probe or sibling-compact launcher
    while `BU/run/bu.pid` is alive.
  - **When Step 2 runs: after fast-volume ENDS (`FV_DONE`).** `BU/FV_PARKED` is only for a fast-volume the coordinator
    has decided to stop and has stopped cleanly (`STAGE_STOP`, exit 80 at a stage boundary, or a HOLD), with no
    fast-volume process alive. `BU/README.md` has the steps.

  Launch: `env -u CUDA_VISIBLE_DEVICES taskset -c 0-31 setsid nohup …` (the launcher refuses a narrower CPU mask, 79).
  The operator steps and exit codes are in `BU/README.md`.
- **Harness** (`BU/test/harness_bu.sh`, fake HOME, CUDA hidden, no torch): **PASS=52 WRONG=0** (`test/harness_bu.out`
  `14290f69…`).
  - Key mutant: dropping the init swap is refused (93), and with that check also removed, presame holds before any GPU
    step.
  - One input mutant per HOLD.
  - The clean pass runs presame, take-effect and the opt check on O's real records.
  - The real guard's lock section is exercised against fake lock files.
  - Code mutants, each killed: the rule at `>=`, the presented check dropped, seats swapped, the seat-B flip dropped.
  - A read-only excerpt of the launcher's pin section passes against every real file.
  - **Not exercised:** `presame_bu.py` itself (it imports the pin's torch modules; its comparison runs for real), the
    real guard's GPU probes, and the trainer, fits, bake and arena (fakes). The reviewer ran `presame_bu.py` on CPU
    against the real files; its diff vs O's `run_config.json` was exactly `init_checkpoint` and `collect_from`.
- **Supplementary harness** (`BU/test/harness_bu_extra.sh` `bcf43d6a…`; **PASS=23 WRONG=0**,
  `test/harness_bu_extra.out` `caac5755…`). It is a separate file, NOT in `SHA256SUMS`, so `SHA256SUMS` (`acd729da…`)
  and the launcher (`f491404a…`) are **unchanged**. It covers:
  - the 86 GiB host-RAM floor (the review's surviving mutant): 50 GiB available holds before the smoke (89,
    `HOLD_HOST_RAM` naming `smoke_Op`), 10 GiB refuses at launch, and with the smoke already done 50 GiB holds before
    training (naming `train_Op`);
  - the custody lock test above;
  - the R1-only disposition block below, run verbatim from `BU/README.md` on a scratch run.

  Mutants, each killed: both 86 GiB floors removed, the train floor alone removed, the block's R2 assertion removed,
  and its no-clobber copy replaced by a plain `cp`.
- **Stated limits.**
  - The presented-order equality is checked only after training: a mismatch is `HOLD_VOID` before the fits, at the cost
    of the training time.
  - Mirror draws (`--mirror-prob 0.5`) stay unproven until the real run.

**Decisions pre-committed BLIND (owner's delegate, 12-02; no Op result exists).**
- **(a) The pool_C read is THE deciding read of Step 2.**
  - The path deviation does not force this choice. The primary branch would need the same ref-sealing path, since G1
    raw is not the actor of `rt_G2`.
  - A later raw-init G2 in the volume chain would be a separately registered replication, never a second look at this
    verdict.
- **(b) The recal gate and its disposition.** The box is `recal_bounds.py`'s, the volume bank's fixed generation-2 box
  from the banked gen-1 Zq fit (T1 0.7036, b1 −0.2271). It is not derived from anything about kC raw.
  - R1, at snapshot 2587, snapshot 5174 and the final: T ∈ [0.4951, 1.4212] and b ∈ [−0.4542, +0.2271].
  - R2, final vs 2587: |Δ ln T| ≤ 0.10 and |Δb| ≤ 0.10.
  - O passed it at T 0.6221, b −0.3559 (R2 0.025 / 0.062).

  Disposition:
  - **An R1-only miss with R2 passing PROCEEDS on Op's own fit**, using the fast-volume Amendment 2 mechanics, and is
    recorded as a confound of the read.
  - **Any R2 miss: the arm is "unread, insufficient evidence"**, with no bake and no games.

  The operator block, run only after `HOLD_RECAL_Op` with exit 1:

  ```bash
  BU=$HOME/chess-artifacts/operations/rl-bake-play-step2
  U=$(date -u +%Y%m%dT%H%M%SZ)
  python3 -c "import json, sys; r = json.load(open(sys.argv[1])); sys.exit(0 if r['R2']['ok'] is True and r['ok'] is False else 1)" $BU/run/recal_bounds_Op.json &&
    { if [ -e $BU/run/HOLD_RECAL_Op ]; then mkdir $BU/run/aborted_$U && mv $BU/run/HOLD_RECAL_Op $BU/run/aborted_$U/; fi; } &&
    [ ! -e $BU/run/HOLD_RECAL_Op ] &&
    { [ -e $BU/run/bounds.exit.r1miss ] || cp -p $BU/run/bounds.exit $BU/run/bounds.exit.r1miss; } &&
    [ "$(cut -d' ' -f1 $BU/run/bounds.exit.r1miss)" = 1 ] &&
    echo "0 $(date -Is) owner decision: bake-play Amendment 2 (b), an R1-only miss proceeds on Op's own fit, PR #1677" > $BU/run/bounds.exit &&
    echo R1_DISPOSITION_OK || echo "R1 DISPOSITION FAILED: stop; do not relaunch (an R2 miss is 'unread, insufficient evidence')"
  ```

  Then relaunch unchanged. Nothing downstream reads the gate's result: `bake_Op` reads
  `fits_Op/recal_final.json["cli"]`, and `step` reads only `bounds.exit`'s first field. The block is the README's text
  verbatim, which `test/harness_bu_extra.sh` extracts and runs. The scratch-run results:
  - R2 miss: refused, nothing changed;
  - R1-only: the hold is moved, `.r1miss` = the original "1 …", the owner's 0 is written;
  - a second run is idempotent;
  - the relaunch skips bounds, bakes with Op's own b and plays to `BU_DONE`.
- **(c) Mechanism readings** are the registered Step 2 list above: the trainer's hold-out (policy CE, entropy, raw
  value NLL at mid and end), outcome NLL after each net's own refit, `probe_vs_previous`, and readings 1–4 of the
  lineage bank. They run on CPU AFTER the verdict, Op vs O on pool_C's hold-out (value NLL raw and refit, policy CE /
  KL). They are not launcher steps. Their inputs are banked: train metrics, fits, Op raw and both baked nets.
- **(d) Cost:** about 4.6 GPU-h (train about 1.5, fits and bake about 0.35, the match 12,800 ÷ 4,810/h ≈ 2.7), against
  "about 4" registered.

**Forced by the code (stated for the review): not lib23's `train_arm`.** `simple_rl_loop.py run --collect-from pool_C`
is refused by the pin's `reference_collect` for any init that is not the pool's own generation-0 model
(`chess_anti_engine/simple_rl/reference.py:103-109` at the pin). The bank uses the pre-cooldown banked Stage 1's path
for M on the same pool instead:
- `ref_banked_pc.py` seals a reference with the pool's real actor;
- `run` runs without `--collect-from`.

Presame and the presented-receipt check make the change visible and bound it. Pre-cooldown's arms C and D, trained from
M on this path, banked `presented.npz` = `bece818d…`.

## Amendment 1 (12-01): the step 1 bank is built and reviewed (not launched)

- **Bank** `~/chess-artifacts/operations/rl-bake-play/` (`BP/`; the step 1 sketch below calls it `rl-value-bake-play`).
  `SHA256SUMS` `eb41f47b36102ddfd88c74ba48cf51494fe683a71391cccf3a86163557c69ded` (pinned in the launcher; it lists
  `gpu_guard_bp.sh`, `gpu_scan.sh`, `run_bp_match.sh`, `bp_check.py`, `README.md`, `test/harness_bp.sh`,
  `test/fake_bp.py`), `launch_bp.sh` `dfd1039432e89cecd7880c7891baf0cadde84b14de2abfa5e9b6e196f6c87d22`.
- **Pinned worktree** `~/projects/chess-worktrees/rl-bake-play-d08b03adb`: the bank's own detached worktree at
  `d08b03adb` (not the deep/fast one the live proof uses), extensions built there on one core. `run_bp_match.sh` is
  `~/chess-artifacts/operations/rl-value-followup/common23/run_v3_match.sh` [`68856fbc`] with only its worktree path and interpreter-override name changed, so the
  arena command is the one stated below.
- **Seat order** is interleaved (rawG3 A, rawO A, rawG3 B, rawO B): a stop part-way leaves both pairs partly read.
- **Verdict** `BP/bp_check.py verdict` applies the rule below (sign-conflict clause first) to banked finals only and
  writes `BP/run/verdict_step1.json` with the second readings. Per-game results are banked with their opening ids
  (`pair_id`, `half`, `opening_index`) as `<label>.pergame.jsonl` beside each seat's log.
- **Cost** about **5.3 GPU-h**, not about 4: banked 64-sim plain-net seats at this pin ran 4,790–5,033 games/h,
  and 25,600 games ÷ about 4,900/h ≈ 5.2 h plus model loads. Fast-volume's next stage waits for all of it.
- **Harness** `BP/test/harness_bp.sh` (fake HOME, `CUDA_VISIBLE_DEVICES=` empty): PASS=34 WRONG=0. Mutants killed:
  arm order swapped (E as baked − raw), the sign-conflict clause dropped, and the per-game raw-side flip dropped.
- **Review**: LAUNCH-READY, https://github.com/jjoshua2/DeepFin/pull/1614#issuecomment-7329965941 (its three minor
  items are addressed in the bank: replace-not-append for the release line, the per-game orientation assertion, the
  `nproc --all` note).

## Launch (step 1)

Every path is absolute. Set the bank once: `BP=$HOME/chess-artifacts/operations/rl-bake-play`.

1. Only after `~/chess-artifacts/operations/rl-fast-volume/run/FV_DONE` exists, or with the proof parked and no fv
   process alive (`echo "parked <ISO time> <why>" > $BP/FV_PARKED`). The guard locks fv's `.gpu_launch.lock`
   exclusively, so bp refuses while fv runs and an fv relaunch refuses while bp runs.
2. `echo go > $BP/BP_GO`
3. Release line, REPLACING any older `bp` line (the guard reads only the first):
   `sed -i '/^bp /d' $BP/GPU_RELEASED_BY_OPERATOR; echo "bp idle_mib=<MiB> $(date -Is)" >> $BP/GPU_RELEASED_BY_OPERATOR`.
   **The arena's own strict gate** (`utils/gpu_gate.py` at the pin) also runs inside every seat: it needs at most
   **3,894 MiB used** (and utilisation < 10 %) unless the owner creates `~/chess-artifacts/operations/GPU_IDLE_BASELINE`.
4. Launch with full CPU affinity (the launcher refuses a narrower mask; it compares against `nproc --all`):

   ```bash
   mkdir -p $BP/run
   T0=$(date +%s); taskset -c 0-$(($(nproc --all)-1)) setsid nohup $BP/launch_bp.sh > $BP/run/bp.log 2>&1 < /dev/null &
   ```
5. Waiter (polls files, never a process name). `run/exit` is written by the launcher's exit trap; a refusal before
   the trap is armed (90, 79, 82, 81, 9x, the guard) writes only its `REFUSED` / `NOT AUTHORISED` line to the log:

   ```bash
   until [ "$(stat -c %Y $BP/run/exit 2>/dev/null || echo 0)" -ge "$T0" ] || grep -qE '^(REFUSED|NOT AUTHORISED)' $BP/run/bp.log; do
     sleep 60; done; tail -3 $BP/run/bp.log; cat $BP/run/exit 2>/dev/null
   ```
   Exit 0 with `BP/run/BP_DONE`: read `BP/run/verdict_step1.json` and record the verdict by the rule.

Exit codes:

| code | meaning | action |
|---|---|---|
| 0 | done (`BP_DONE`, `verdict_step1.json`) | record the verdict |
| 1 | a seat failed | relaunch reads it PARTIAL (87) |
| 3 | `HOLD_MAXPLIES`: a seat's max-plies draws exceed 0.25 % | owner decides |
| 8 | the launcher guard refused, or the arena's own gate refused a seat before any game (its `.log` / `.exit` moved to `aborted_<UTC>_gate8/`) | relaunch when the GPU is idle |
| 9 | a lock is held (this bank's or fast-volume's) | wait |
| 79 | CPU affinity narrower than all CPUs | relaunch with the `taskset` line |
| 80 | `run/STAGE_STOP` | remove it, relaunch |
| 81 | a `run/HOLD_*` or `run/STOP` exists | read it; owner decides |
| 82 | a test-only variable set outside the harness | unset it |
| 84 | launcher, checkpoints, `eval.pgn`, N or sims differ from `run/inputs.txt` | owner decides |
| 86 | STALE seat (`HOLD_STALE_<label>`) | owner decides |
| 87 | PARTIAL seat | move its `.games.jsonl` / `.pgn` / `.log` / `.exit` into `arenas/<match>/aborted_<UTC>/`, relaunch: it replays whole |
| 88 / 89 | disk (5 GiB) / host RAM (16 GiB, `HOLD_HOST_RAM`) floor | free space / quiet the host |
| 90 | no `BP_GO` | step 2 |
| 91 | fast-volume neither done nor parked | step 1 |
| 92 / 93 | a pinned checkpoint / bank or tool file changed | owner decides |
| 94 | `CUDA_VISIBLE_DEVICES` set to empty | unset it |
| 96 / 97 / 98 | worktree dirty / not at the pin / extensions not importing from it | rebuild the worktree |

## Background

**What the bake is.** `rl-value-followup/common23/bake_recal.py:53-54` replaces the WDL logit layer
`value_wdl.net.2` by `W' = W / T` and `c' = c / T + [0, b, 0]`. No other tensor changes, and the policy output is
verified bit-identical (`:95`). `(T, b)` comes from `scripts/fit_value_recal.py`, called by `lib23.sh:80-86` (fits)
and `:92-96` (`bake_arm`). It is the minimiser of `CE(p_reference ‖ softmax(l / T + [0, b, 0]))` on the hold-out games
of the fit collect. The reference is the parent, or for a first generation the SL base. Every lineage net has T < 1:
kC (0.701, −0.199), O (0.622, −0.356), G3 (0.658, −0.226), W 0.611. So the bake sharpens the trained net's WDL logits
by ×1.4–1.6, back to the reference's scale, which is the SL base's cp-logistic scale. The lineage then trains the next
generation FROM the baked net with an outcome-only value target.

**What that costs (trainer review, 2026-12-01, CPU).** These are banked train manifests and snapshot held-out
metrics, the trainer's own hold-out. The trainer logs only per-chunk and per-snapshot values, so the earliest reading
is the first snapshot.

| run | init | value target | held-out value NLL: before → first snapshot → end | held-out policy CE: before → end |
|---|---|---|---|---|
| kC | `gen1_baked.pt` (baked) | 0.5 outcome + 0.5 search | 0.7408 → 0.7014 @1478 → 0.7007 | 0.9297 → 0.9153 (−0.0145) |
| C | `kC_baked.pt` | 0.5 / 0.5 | 0.7460 → 0.7103 @2587 → 0.7111 | 0.8670 → 0.8623 (−0.0047) |
| O | `kC_baked.pt` | outcome | 0.7460 → 0.7026 @2587 → 0.7036 | 0.8670 → 0.8633 (−0.0037) |
| S | `kC_baked.pt` | search | 0.7460 → 0.7468 (end) | 0.8670 → 0.8618 (−0.0052) |
| G3 | `RO_baked.pt` | outcome | 0.7487 → 0.7069 @2643 → 0.7071 | 0.8366 → 0.8371 (+0.0005) |
| W4 | W3's raw `model.pt` (unbaked) | outcome | 0.6809 → 0.6775 @2100 → 0.6787 | 0.8851 → 0.8842 (−0.0008) |

- Every baked-init run whose value target contains the outcome re-learns about 0.04 nats of value NLL by its first
  snapshot and is then flat. The search-only S does not. W4 does not either, but W4 is a weak contrast: it is phase 4
  of one continuing wide-window run (init = the same run's W3 phase, not a separate generation with its own
  collect), so "unbaked init" is confounded with "continues the same run".
- On G3's trained net the bake alone, with the trunk identical, creates a coherent value gradient on the trunk:
  full-batch norm 0.94 on the Aurora group (39 % of E‖g‖² at batch 512) and 1.09 on the AdamW decay group (14 %).
  Unbaked, neither is detectable. Without the bake that gradient was not detectable, and with it it is about 8× the
  policy's measured signal (0.116 at G3's parent). Estimator: 12 batches × 64 real G3 rows, unbiased pairwise.
  Scripts and outputs: `~/chess-artifacts/review-trainer-20261201/` (`README.md`; `out/e5_parent.json`,
  `out/e6_baked.json`, `out/e6_unbaked.json`, produced by `scripts/e5_snr_v1_used_for_e5_e6.py`; `SHA256SUMS`).
  The same estimator at `kC_baked.pt` on pool_C rows (`out/e8_kCbaked.json`) reads value 1.02 / 1.17 (39 % / 16 %)
  and policy 0.244 / 0.753 (10 % / 25 %): policy signal at the parent falls with lineage depth.
- **This does not explain the policy plateau, and the record does not claim it does.** kC started from a BAKED net
  and learned the most policy of any generation (−0.0145). W4 started unbaked and learned almost none (−0.0008), with
  the confound above.
  Policy gains shrink with lineage depth whatever the init.
- What the bake does cost is about 0.04 nats of value re-learn per generation and the trunk movement that goes with
  it. That is the variable step 2 removes.

**Is the bake needed for play at all?** Its play benefit was measured only on nets whose value target included the
search value:
- 11-20, R1–R4 diagnostics at 800 games;
- 11-21, match 7: Zq (0.5 outcome + 0.5 search), recal vs raw, +21.4 [+15.1, +27.6] at 6,400 games.

The recipe has been outcome-only since 11-28. Every net since has been played baked, and raw vs baked of an
outcome-only net has never been played. The owner's question: "im not convinced that we really need to rescale to be
like SL for good search strength … it might be outdated". Step 1 answers it with no training.

## Step 1 (no training; first in the queue): raw vs baked of the same net, for play

**Pairs.** These are two outcome-only nets, so the answer does not rest on one net's `(T, b)`. sha256 values are read
from disk on 12-01 and equal the `src_sha256` / `out_sha256` in each `*_baked.pt.json`.

| pair | raw | baked | (T, b) |
|---|---|---|---|
| G3 | `rl-gen3-from-ro/run/arm_G3/gen_0001/train/model.pt` `7ba1e971c2e88bad5352ddc6e672c9d2c98a81752be2c249967f04f3c9c375c2` | `rl-gen3-from-ro/run/G3_baked.pt` `f2b8022f4d4359ef44a9f2a7ff12dc727f12abe095cd7aaf926f19e88e4096b0` | 0.6581, −0.2258 |
| O | `rl-value-followup/step2/arm_O/gen_0001/train/model.pt` `94ce92163f9f143baef5031b643729d096c2ddd432f32a7380cabb42cb8da3f9` | `rl-value-followup/step2/O_baked.pt` `b17c290ed1129f5b51dce539c0811dfaec87ce8374b11b000e3920e035eaa2df` | 0.6221, −0.3559 |

**Arena.** The lineage's seat runner at the pin, `rl-value-followup/common23/run_v3_match.sh`. It runs
`arena_standard.py --mode matched_sims --sims 64 --search-shape training --no-gumbel-noise --compile off`, the pilot's
`eval.pgn` with 16 opening plies, `--max-plies 600 --on-max-plies draw`, the production Syzygy pair, and 128
concurrent games. Game-end rule: the owner decided on 12-01 that NEW launches score game ends TCEC-style (genuine
threefold). Step 1 deliberately runs at the pin under the rule the banked lineage was played with
(`--max-plies 600 --on-max-plies draw`, the pin's repetition handling), so its numbers stay comparable with every
lineage match. Seat-balanced as lib23's `match` with kind `f`:
- seat A is `--candidate RAW --reference BAKED`;
- seat B is the reverse;
- 6,400 games per seat, so 12,800 per pair.

Look seeds, new and never used: 2026120201 (G3 pair) and 2026120202 (O pair). In the bank's conventions:

```bash
# in a new bank B=~/chess-artifacts/operations/rl-value-bake-play, D=$B/run, KC set per pair by lib23's `vs`
vs $G3B $D rawG3 1 2026120201 6400 64 f $G3R     # G3 raw (candidate) vs G3 baked
vs $OB  $D rawO  1 2026120202 6400 64 f $OR      # O raw  (candidate) vs O baked
cfv 64 --arm rawG3 --out $D/contrast_rawG3.json --base $G3B --look 2026120201 $(seats rawG3 2026120201 rawG3)
cfv 64 --arm rawO  --out $D/contrast_rawO.json  --base $OB  --look 2026120202 $(seats rawO 2026120202 rawO)
```

`cfv` is `launch_fv.sh:356`, `rl-fast-volume/contrast_fv.py`: the paired-opening normal interval, with exit 3 →
`HOLD_MAXPLIES`.

**Deciding yardstick.** E = Elo(raw − baked), pooled over the two pairs: the mean of the two pairs' E, with
SE = ½·√(SE₁² + SE₂²), and 95 % interval E ± 1.96·SE. Each pair's own interval is reported too.

**Rule (pre-committed).**
- **Baked better** iff UB95(pooled) < 0. Keep the bake for play.
- **Raw better** iff LB95(pooled) > 0. Drop the bake for play.
- **Not resolved** otherwise. Then a **simplicity default, not evidence**, applies: run step 2. If step 2 also does
  not favour the baked-init control (step 2 not resolved, or U better), drop the bake: play raw and train raw, the
  simpler pipeline. If step 2 favours the control, keep the bake. Step 2's arm is itself played baked, so step 2 says
  nothing about raw PLAY. A raw-play choice made under this default rests only on step 1 not resolving, and is
  recorded as a default.
- **Sign conflict.** If both pairs are individually resolved with opposite signs, report it as net-dependent and keep
  the bake until a third pair is read.
- **Precedence.** The sign-conflict clause overrides the pooled verdict. If both pairs are resolved with opposite
  signs, the result is "net-dependent, keep the bake" whatever the pooled interval says. The pooled rule applies only
  when that clause does not fire.

**Second readings, reported and not deciding:** per arm the draw rate, mean game length in plies, the count of
max-plies draws, and wins/losses by colour.

**What step 1 does not test.**
- The search constants were tuned with nets at the SL value scale: `gumbel_c_scale` (0.1 in the training shape),
  `c_visit` (50), and the completed-Q value transform built from them. A raw net might do better still with retuned
  constants. That is a separate experiment and is not proposed here; production `c_scale` is chosen for target
  quality, not the play optimum.
- FPU is not a live knob on this path. `fpu_reduction` is in `INERT_GUMBEL_KNOBS` (`mcts/gumbel.py`), since the
  full-tree Gumbel search never reaches the PUCT descent.
- Step 1 reads 64 sims only.
- A raw-vs-baked effect on a net trained from a raw init (step 2's U) can differ from these two nets, which were
  trained from baked inits.

**Cost.** 25,600 games at 64 sims, about 5.3 GPU-h (amendment 1, from banked arena rates; registered as about 4 GPU-h
from the sibling record's rougher estimate of about 2 h per 12,800 games). No CPU training.

## Step 2 (one training run; meaningful only if the bake stays for play)

If step 1 reads **raw better**, step 2 collapses: the lineage becomes raw throughout (no bake before the next
generation or for play), and there is no separate arm. Otherwise:

**Question (one variable).** Does training a generation from the parent's RAW weights, baking only afterwards for
play, beat the same generation trained from the parent's BAKED weights?

**Primary, on the fast-volume proof's own artifacts once `FV/run/FV_DONE` exists and only if the proof trained G2**
(its rule skips G2 when G1's UB < +8.5).
- **Arm U**: G2's exact recipe: `launch_fv.sh`'s `train_g 2` flags, the same `rt_G2` rows each once in the same
  order, the seed `SEED_C2`, the same snapshots. The only change is the init: `FV/run/arm_G1/gen_0001/train/model.pt`
  (G1 raw) instead of `FV/run/G1_baked.pt`.
- The two inits differ ONLY in `value_wdl.net.2`. The checkpoint's saved optimizer block, which supplies
  `matrix_lr_multiplier` under `--optimizer-hparams-source init-checkpoint`, is copied unchanged by the bake.
- Then the standard recal for play: fit vs `G1_baked.pt` (the control's reference) on `pool_G3`'s hold-out,
  `recal_bounds_fv.py` anchored on G1's fit, and bake.
- **Control**: the proof's G2 (`FV/run/G2_baked.pt`, by sha256), not retrained.

**Fallback, which needs no fast-volume artifact: banked pool_C.**
- **Arm O′**: arm O's exact recipe (outcome-only value, pool_C rows once, O's seed and 5,174 updates, lib23's
  `train_arm`) from `rl-run1-volume/arm_kC/gen_0001/train/model.pt` (kC raw, sha256 `6d679b16a24cf57030d5146460d78f36c1fac91540f29e2825fffefc5f66871e`).
  O's own init was `kC_baked.pt` `c48a7b2c1cc734a75b9673e2bfbe20233bc5cfb9fe7c622a1290259a5b2b6cc5`, and again only
  `value_wdl.net.2` differs.
- Recal as O's: fit vs `kC_baked.pt` on pool_C's hold-out, then bake.
- **Control**: banked `O_baked.pt` (sha above).
- Raw checkpoints that exist: kC raw, O raw and G3 raw are on disk. RO raw was archived, not deleted:
  `/mnt/e/DeepFin-Archive-20261201/chess-artifacts__operations__rl-policy-norescale__run__arm_RO.tar`, member
  `arm_RO/gen_0001/train/model.pt`, sha256 `338b8c02a6fd548a784eeb863a9e6f52d7cbee343558b104a9b6dd4703c54782` per its
  `.src.sha256`. It must be restored before any RO-based arm.

**Deciding yardstick.** U_baked vs control at 64 sims, seat-balanced, 12,800 games, on the proof's openings with
look seed 2026120203 (fallback: the pilot's `eval.pgn`, 2026120204), read with `contrast_fv.py`.

**Rule.** **Better** iff LB95 > 0, **worse** iff UB95 < 0, otherwise **not resolved**.

**Mechanism readings, beside the verdict and not deciding:**
- the trainer's own hold-out (`heldout_before` / snapshots / `heldout_after`): policy CE, policy entropy, raw value
  NLL, at mid and end;
- outcome NLL after recalibration: U's and the control's WDL logits passed through each net's own fitted
  `softmax(l / T + [0, b, 0])`, scored against the held-out game outcomes, computed separately. The fitter's own
  objective, `cross_entropy_fitted` (`scripts/fit_value_recal.py:281-295`), is cross-entropy against the REFERENCE
  net's WDL, not against outcomes. It is reported under that name as reference-net CE and is never read as outcome
  NLL;
- `probe_vs_previous`: KL and Δq on the run's probe;
- readings 1–4 of `rl-lineage-mechanism-20261201/scripts/analyze.py`, with that bank's commands and the audit sets
  read only: raw-policy deep-SF regret, value 1-ply regret, sibling-ordering accuracy, and reading 4 (raw vs
  recalibrated value NLL on that bank's definition).

The expected signature if the bake-undo was costing anything: no ~0.04 raw value-NLL drop by U's first snapshot, a
smaller trunk displacement, and policy CE at least as good as the control's.

**Take-effect, from the consumer** (VOID on a miss):
- U's train manifest `inputs.init_checkpoint.sha256` equals the raw file's sha;
- its settings equal the control's except the init path;
- `presented.npz` equals the control's presented rows, in order;
- U's `heldout_before.value_nll` differs from the control's while `heldout_before.policy_ce` is identical, which
  proves the init differs only in the value head.

**Cost.** Train about 1.2 GPU-h (fallback about 1.5), fits and bake about 0.35, match about 2. About 4 GPU-h in total.

## What the launcher needs (step 1 written: amendment 1)

Follow `rl-sibling-compact`'s conventions:
- a bank dir with `GO` (`BP_GO` for step 1, `BU_GO` for step 2), a `README.md` with the operator steps, and
  `SHA256SUMS` pinned by the launcher;
- `gpu_guard` = `FV/gpu_guard_fv.sh` [`417ff6c1`] with its own stage name, taking fv's launch lock EXCLUSIVELY, so it runs
  only after `FV_DONE` or with the proof parked;
- `GPU_RELEASED_BY_OPERATOR`, pid / exit / `resume.log`, and `HOLD_*` files (`HOLD_MAXPLIES`, `HOLD_TRAIN_CHECK`,
  `HOLD_RECAL`), with disk and RAM floors as `launch_fv.sh`.

Step 1 needs only lib23's `vs`/`match` and `cfv` at the pin, plus a `rule.py` that applies the pooled rule above and
writes `verdict_step1.json`. Step 2 needs:
- a `train` step that reuses the control's flag definitions verbatim (sourced, not retyped), with `--init-checkpoint`
  swapped;
- a `presame` check (settings diff vs the control's manifest = the init path only);
- the take-effect checks above;
- the fits / bounds / bake sequence of the control's bank;
- the match and `rule.py`.

Harness tests use a fake HOME and `CUDA_VISIBLE_DEVICES=` set to empty.

## Confounds

1. **Step 1.** Two nets, one seed per look. Both nets were trained from baked inits; a raw-trained net (U) is not
   covered.
2. **Step 2.** The control was trained separately, so GPU run-to-run nondeterminism sits on top of the init change.
   U's recal is fit against the control's reference, so U and the control end up at the same play scale by
   construction.
3. **Step 2 fallback.** It is a generation on banked off-policy rows (pool_C was played by kC), as O was.
4. **Neither step bears on the policy plateau.** The background shows the bake does not explain it.

## Recovery

Step 1 writes only game logs in its own bank. Step 2's arm is a separate run directory; nothing deployed reads it.
