# 2026-12-13: RL — run VGR: function-preserving depth growth s256x8 → s256x12 against the main line at equal registered cost after VFE2 (G and main line NOT RESOLVED, continue from VH187)

**[Read the verdict](#verdict-on-2026-12-15)**

## Original registration

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and queues the
driver behind run VFE2 ([record](2026-12-13-rl-scratch-gumbel-vfe2-fast-moves-equal-cost.md)), which is itself queued
behind VL2. The driver refuses to start until VFE2 has finished with a sealed decision, and while any other bank stage
or driver is running.

**Disk: the run fits. The bank's filesystem had ≈ 373 GiB free on 2026-12-13 (22:37), against a need of 64.4 / 65.9 GiB (Departures 1).**

**What this decides.**

1. **G − M:** whether the main line becomes the grown net. G is the start net grown from 8 to 12 blocks by the shipped
   function-preserving tool (#1963), then trained with the main line's recipe unchanged. The only change is the net.
   G trains as many generations as fit M's 36-generation registered cost (expected K ≈ 31–34 at ρ 0.85–0.90).
2. **The main line M** advances 36 generations from the start net whatever G reads.

**Why this run exists.** Run VL2's from-scratch bring-up of a larger net fell short (BRING-UP SHORT,
[record](2026-12-12-rl-scratch-gumbel-larger-net-vl.md)): replay from scratch over 32 generations landed −51 / −84
(s384x10) and −59 / −69 (a same-size control) against VA79. Its next route was function-preserving growth, which starts
the larger net at the main line's strength instead of from scratch. #1963 shipped the tool. This run tests depth growth
at the main line's own recipe and cost.

**Hypothesis.** At equal registered cost, G's last four generations are stronger than M's last four at both depths: the
grown net starts at M's strength and has 1.38× the parameters (22,106,869 against 16,001,237).
**Control.** M: the same start net and recipe, interleaved by least cumulative cost on the same GPU.
**Yardstick.** G(K−3 … K) − M(B+33 … B+36), pooled over VI's four 400-pair blocks, at 100 and 256 sims against the
Stockfish ladder rung chosen by the registered pilot. VFE2's words and thresholds (below).

## Departures from, and decisions left to, the coordinator

Each is also in the hand-back. None changes a registered decision silently. Round 2 (the independent review of #1967
at `bd8e483b`, CHANGES REQUESTED) changed items 1, 3, 4 and added 13–17; every finding's disposition is under
"Review round 2" at the end.

1. **Disk: VGR fits (round 3, review NIT-6).**
   - Need: the registered start check (`va_vgr_rule.py need-gib`) asks at the first start for **64.4 GiB** (VFE2's M
     continues) or **65.9 GiB** (F adopted):
     - M 36 × 0.58 = 20.9 (F-shaped M: 36 × 0.60 = 21.6);
     - G **40** × 0.76 = 30.4 (on F's collect setting 40 × 0.78 = 31.2): budgeted to `G_CAP` = 40, since K = 32–34 is
       plausible at ρ 0.85–0.90 (round 1 budgeted 32, review NIT-3);
     - the grown net 0.4, and the loop's generation-0 copy of it 0.2;
     - stage 0 2.5;
     - the 10 GiB floor.
   - Free: the bank's filesystem had **≈ 373 GiB** free at 22:37 on 2026-12-13 (`df`). Two cold directories were archived
     to the external drive that day. VFE2 needs ≈ 47 GiB (M 20.9 + F 18.0 + its lean copy 8.0), which leaves ≈ 320 GiB
     when VFE2 ends, about 5 times VGR's need. Round 2's warning (short by ≈ 35–37 GiB, from 76.5 GiB free at 15:32)
     no longer holds, and nothing needs to be freed.
   - The driver's own check still guards the first start: `need-gib` against the free space, exit 9 if short
     (scenario `disk_start`), and again before every phase (`disk_midrun`). `second_pass.sh` prints both needs against
     the free space.
2. **The tool's worktree, and the python it needs.**
   - The worktree is `chess-worktrees/vgr-grow-tool-b89d4007`, detached at **b89d4007** (main with #1963 merged). It
     was created and built for this record: C extensions for the production python (3.10) and the CPU venv (3.13).
   - **The grow tool refuses to run unless `_lc0_ext` and `_mcts_tree` import** (`rep_fix`: `RepFixUnavailableError`).
     The first prepare dry run failed exactly so, with extensions built for another python.
   - `check_VGR_ready.sh` therefore checks, in all four pinned worktrees, that `_lc0_ext` and `_mcts_tree` exist for
     the production python's extension suffix. It reads the suffix through `sysconfig`, a stdlib read, so it imports
     nothing of the project. `check_VFE2_ready.sh` accepted any `*.so`.
   - If the coordinator rebuilds this worktree, it must use `scripts/build_production_extensions.py` with the
     production python.
3. **Stage 0 measures memory without a sampler.**
   - Each benchmark part takes **one** `nvidia-smi --query-gpu=memory.used` read:
     - collects: 30 s after the python starts;
     - trains: **35 s** after the trainer prints its own `gpu_gate: simple_rl_loop: OK` line.
   - **Corrected in round 2 (review MAJOR-1).** VL2's launcher starts each train poll at that gate line, so a poll's
     first sample *is* the gate line. On VL2's real polls the gate line comes at timeline start + 6–7 s, CUDA init
     20–25 s **after** it, the plateau by gate + 24–27 s, and the python ends at gate + 68–72 s. Round 1 anchored these
     times at the timeline start and registered gate + 15 s: that read lands before CUDA init and reads the idle GPU
     (1,360 MiB on both real polls). Gate + 35 s reads 6,365 / 9,839 MiB (0.994 / 0.982 of the peaks) and leaves
     ≥ 33 s before the python ends.
   - **A read below 4,608 MiB measured nothing** (`MEM_IDLE_MAX_MIB`, = the GPU gate's own idle pass level, 4,096 + 512;
     the gate's banked desktop idle is 3,382; round 2's 3,000 sat below it, review NIT-5; VL2's polls: idle 1,360, the
     smallest plateau 6,365). The launcher does not write it (part rc 1, retryable), and `derive_stage0` would not seal one either
     (`MEMORY READ AT IDLE`, parts moved aside, exit 1). The launcher test's stub now models the CUDA-init delay, and
     its negative control shows round 1's 15 s refused there.
   - The read lands in `<part>.mem_mib`. With no read, the part fails (exit 1, retryable).
   - On VL2's real polls, a one-shot read at these times reads ≥ 88 % of each part's peak (table under Stage 0). The
     ceiling for G's parts is therefore **26,500 MiB**, which is VL2's hard ceiling 30,500 ÷ 1.15. Memory over the
     ceiling is checked **before** any retryable rate verdict (round 2, review MINOR-3).
   - There is no persistent sampler, no polling loop and no bypass flag. Every GPU stage passes the shared idle gate
     (`memory_ceiling(Path.home())`), as in `launch_scratch_VFE2.sh`.
4. **Cost is VL2's count model with stage-0 rates for G.**
   - `cost = sims / R / 60 + 1.19 + updates × m / 60` minutes, with
     `sims = 100 × policy_rows + 16 × (games × mean_plies_after_book − policy_rows)`.
   - M: R = 35,500 and m = 0.1421, as VL2 and VFE2.
   - G: R_G = 35,500 · ρ and m_G = 0.1421 / u, where ρ = G's benchmark collect rate ÷ M's and u = G's benchmark
     train updates/s ÷ M's, both measured in stage 0. They are sealed once in `stage0.json` and re-derived and
     compared on every later start (exit 12).
5. **The play check plays raw nets.** The grown raw `model.pt` plays the start net's raw `model.pt` because the tool
   sets the grown raw net to compute the start net's raw function. Both average files are grown too; the average is
   checked by the tool's gates, not played. On CPU, the arena's loader at the pin loads the grown raw trainer
   checkpoint completely (`require_complete`, embedded arch: 22,106,869 parameters, 12 blocks).
6. **G's first generation is the documented hand-off, read from a real CPU run.** Every G1 clause below was derived
   from the loop's own records at the pin. I ran the real loop on CPU from the grown VE96 and VH96, with production
   flags at toy scale. Toy scale means 4 games, 8 sims, batch 16 and snapshot 1. See "G's first generation".
7. **VFE2 NIT 8 folded in.** On every later start, `start.json`'s pinned sha256 of VFE2's `rule.json` is compared;
   VFE2's rule is not re-derived float-exactly. The start net's two seals and M's `run_config.json` changes are
   compared too. Any difference → exit 12. This matters here: once M has trained in `run_VFE2` (F adopted), VFE2's own
   rule can no longer re-derive, because its F line has grown past its K. The first start still re-derives VFE2's
   rule exactly, as VFE2 did VL2's.
8. **An adopted F whose run already holds F(116+K)** is refused at the first start (exit 9). This happens only when
   VFE2's walk trained one F generation past K (estimated ≈ 0.4 %). This run continues the main line from the start
   net only; the coordinator decides.
9. **A rerun re-validates every line before any phase** (new against VFE2). A run stopped by one line's invalid
   generation would otherwise train the other line first on the rerun. Scenario `midgen_invalid` shows the difference.
10. **Held-out losses are each line's own held-out rows** (VI's and VFE2's precedent), not a common set. Reported only.
11. **The main-line word decides nothing mechanical**, as in VI and VFE2.
12. **The start net's deciding cells are VFE2's where the rung is VFE2's.** The same net, settings and ladder pin apply,
    so they are read from `run_VFE2next/cells`. Pilot cells are never reused.
13. **The grow has run under the production interpreter and torch** (round 2, review MAJOR-2). The prepare runs the
    tool with the shared production venv (python 3.10.12, torch 2.10.0); round 1's dry run and #1963's CI used torch
    2.14. A scratch venv outside the shared one (`uv venv --python /usr/bin/python3`, the interpreter the production
    venv is built on; torch **2.10.0+cpu** from the PyTorch CPU index; numpy 2.2.6, zarr 2.18.3, numcodecs 0.13.1,
    chess 1.11.2, pyyaml 6.0.3, zclip 1.0.0 at the production venv's versions, only what the tool imports) ran the
    **real `prepare_run_VGR.sh` and the real tool in its pinned worktree** on the real VE115 (the newest main-line
    net) and on VE96: every gate passed and `grown-verify` agrees (`torch210_grow.sh`, `.out`; numbers under "The grown
    net"). The pinned worktree was not modified: its existing 3.10 extension builds imported, and
    `PYTHONDONTWRITEBYTECODE=1` kept it free of new files (tracked edits 0, untracked 0 after).
14. **G1's snapshot plan is a clean stop, not a retry loop** (round 2, review MINOR-1). G1 trains one collect
    (window `[1]`) against the recipe's mid-phase snapshot at update 125, which needs ≥ 63,489 trainable rows. The
    real one-collect plans over VE / VH 81–115 read 127–135 updates. `--snapshot-updates` is a launcher flag, but it
    is pinned in `run_config.json`, so a G1-only value would be a recorded configuration change on G's run (G must
    hold none), and giving every G generation another value would be a second difference from M's recipe. So the
    value stays 125, and the driver turns the loop's own refusal at G1 (`snapshot_updates [125] reach past the
    phase's N planned updates`, read from this phase's new `loop.log` lines) into **exit 13** with that message. Every
    retry would read the same sealed collect.
15. **ρ band [0.60, 1.00], G collect floor 20,000** (round 2, review MINOR-4; round 1: [0.40, 1.00] and 16,000).
    s256x12 is expected at ρ ≈ 0.85 (VL2's s384x10, ≈ 2.8× the trunk FLOPs, read 0.601). A partly starved G read at
    ρ 0.49–0.58 passed round 1's band and would have been sealed, overcharging every G generation 1.45–1.7× and
    biasing K low. The G floor applies M's margin (24,000 = 0.69 of the measured 34,759) to G's expected rate:
    24,000 × 0.85 ≈ 20,000. Out of band stays exit 1 (re-measured), bounded by the waiter's 8 attempts; when they run
    out the waiter stops with the driver's last exit 1, nothing is sealed, and the coordinator decides (a later rerun
    re-measures from scratch).
16. **The cost and disk budget cover both branches of VFE2's decision** (round 2, review MINOR-2 = Codex thread
    `4905541470`). An F-shaped M costs 8.7–8.9 registered minutes a generation (the F-shaped stub run sealed 317.3 min
    over 36 against 240.5 for VE / VH), so the F branch is ≈ 15.0–16.4 GPU-h against 12.6–13.8. `cost_lines()` prints
    both; `need-gib` charges an F-shaped M at 0.60 and G on F's collect setting at 0.78 GiB a generation.
17. **The second pass is a script the coordinator runs before installing** (round 2, review MINOR-5), and **VGR must be
    chained on VFE2's waiter, never on VFE2's driver pid** (review NIT-4). See "Before install".

## Lines and settings

| Line | Run dir | Net | Generations | Recipe |
|---|---|---|---|---|
| M | the run VFE2's decision names: `run_VE` (VE151), `run_VH` (VH151) or `run_VFE2` (F(115+K)) | `s256x8` | B+1 … B+36 | exactly the flags VFE2 gave that line (VI's VE recipe + resign; VH `--lr 5e-4 --reapply-optimizer-hparams`; F `--full-prob 0.125 --games 7680`) |
| G | `run_VGR` (the grown net in `run_VGR/grown`, `prepare_run_VGR.sh`) | `s256x12` | 1 … K (≤ 40) | M's flags; the net by `--init-checkpoint run_VGR/grown/model.pt --init-optimizer-state checkpoint --warmup-steps 0` instead of `--random-init --model-config models/s256x8.json` |

**VFE2's decision, read mechanically** (`va_vfe2_rule.py`'s outputs via `va_vgr_rule.py vfe2-decision`). At its
first start the driver requires, in order:

1. the line `VFE2: finished: …` in `arms.log`;
2. `run_VFE2next/rule.json` and `start.json` parse;
3. VFE2's M was VE or VH;
4. `main_line_next` follows from F's word by VFE2's registered consequence (HELPS / ADOPT → F(115+K) with K_F in
   [4, 36]; else <M>151);
5. that net is sealed;
6. `va_vfe2_rule.decide` re-derives the identical `rule.json` from VFE2's sealed cells and generations.

Any failure → **exit 9** (not retryable). `start.json` pins:

- the line, recipe, run and base;
- the start net's `model.pt` and `model_avg.pt` sha256;
- VFE2's `rule.json` sha256.

The first start also refuses (exit 9) if:

- M's run holds anything beyond B;
- `run_VGR` or `run_VGR.partial` exists;
- M's `run_config.json` does not hold exactly the changes VFE2 left: five for VE / VH, six for F.

**Every VFE2 outcome:**

| VFE2's decision | Start net (B) | M's run | Recipe on both lines |
|---|---|---|---|
| F NOT RESOLVED / HARM / UNREAD / STOPPED, M = VE | VE151 | `run_VE` | VE (lr 1e-3) |
| the same, M = VH | VH151 | `run_VH` | VH (lr 5e-4, reapply) |
| F HELPS / ADOPT (M = VE or VH) | F(115+K) | `run_VFE2` | F's setting on VE's or VH's recipe |
| unfinished, stopped, no `rule.json`, edited, words inconsistent, re-derivation differing, F's run beyond K | — | — | **exit 9** |

**Pins.**

- Loop `4acb64300` (`rl-scratch-gumbel-pin-vs10`), for both lines and the benchmark collects.
- Replay `fbf5a64db` (`rl-scratch-gumbel-pin-replay-fbf5a64`), for stage 0's train parts, as VL2's.
- Ladder `e1ee5c606` (`scratch-anchor-pin-e1ee5c606`).
- **Grow tool `b89d4007`** (`vgr-grow-tool-b89d4007`).

The readiness check verifies all four worktrees before every phase and cell: HEAD at the pin, no tracked edits, and
the extensions built for the production python.

## The grown net (`prepare_run_VGR.sh`, before stage 0; CPU only)

```
cd <tool worktree> && CUDA_VISIBLE_DEVICES= PYTHONPATH=. nice -n 10 <production python> -u scripts/grow_checkpoint.py \
  --source-checkpoint <M's run>/loop/gen_<B>/train/model.pt --source-average <…>/model_avg.pt \
  --source-spec models/s256x8.json --target-spec models/s256x12.json --insert-after 1,3,5,7 --seed 20261213 \
  --rows <M's run>/loop/gen_<B>/collect/shards/shard_00000.zarr --out-dir run_VGR.partial/grown
```

Before the tool runs, the prepare checks:

- the start net's two files against their train-manifest seals;
- the tool worktree at b89d4007 and clean.

The tool's own gates run on the start net's first collect shard (4,096 rows); on any failure it removes its output and
exits 2. The prepare then re-reads the output with `va_vgr_rule.py grown-check`, which requires:

- the tool's name;
- the tool pin and clean worktree;
- source = the start net's raw and average files by their seals, `models/s256x8.json`, 16,001,237 parameters, 8 blocks;
- target = `models/s256x12.json` (sha256 `c4da0e94…`), 22,106,869 parameters, 12 blocks, insertions after 1, 3, 5, 7,
  seed 20261213;
- both written files hash to the manifest's target and read-back records;
- every head within fp32 5e-4 and fp64 (eps 0) 1e-9, and tensors within rtol 1e-6, for the raw net and the average;
- the written optimizer moments at the start net's trainer step (min = max = its `end_step`);
- zclip carried and restored;
- nothing dropped.

The result is sealed in `run_VGR/prepared_from_<net>.json`, built under `run_VGR.partial`, and renamed only after
every check passes. Every later start re-runs `grown-check` and compares it with the seal (exit 12).

**On the real nets** (the shipped tool at b89d4007, CPU):

| Source | interpreter / torch | fp32 max (raw / avg) | fp64 eps0 max | tensor rtol | moments at step | written optimizer |
|---|---|---|---|---|---|---|
| VE96 | 3.13 / 2.14.0+cpu (round 1) | 1.13e-4 / 9.7e-5 | 3.2e-14 | 8.1e-8 | 29,518 (= VE96's end_step) | 230 entries |
| VH96 | 3.13 / 2.14.0+cpu (round 1) | 7.1e-5 / 7.2e-5 | 5.0e-14 | 8.1e-8 | 29,511 (= VH96's end_step) | 230 entries |
| **VE115** | **3.10.12 / 2.10.0+cpu** (round 2: the production pair) | 8.6e-5 / 1.21e-4 | 3.4e-14 | 8.1e-8 | 34,520 (= VE115's end_step) | 230 entries |
| VE96 | 3.10.12 / 2.10.0+cpu (round 2) | 1.13e-4 / 9.7e-5 | 3.2e-14 | 8.1e-8 | 29,518 | 230 entries |

**Under the production interpreter and torch** (round 2, Departures 13; `torch210_grow.sh`, `.out`): the real
`prepare_run_VGR.sh` and the real tool in its pinned worktree, python 3.10.12 + torch 2.10.0+cpu, grew **VE115** in
277 s and VE96 in 288 s on 2 cores, every gate passing, sealed, and `grown-verify` agreeing (VE115: raw `c4bf2ea0…`,
average `9a8186ad…`). Its VE96 output against round 1's torch-2.14 VE96 output, tensor by tensor: the average is
byte-identical (`080ab6a9…`), and the raw checkpoint's 1,306 weight / optimizer tensors are bit-identical; the one that
differs is the saved CPU RNG state, as between any two grows (below).

`grown-check` passes every clause on both. With another tool commit it fails exactly the pin clause; with another seed
recorded it fails exactly the target clause.

**The grown raw file is not byte-reproducible.** The prepare dry run grew VE96 a second time through the real prepare.
The average (`080ab6a9…`), the manifest's gates and the written optimizer moments are identical to the first grow. The
raw `model.pt` differs (`6f4b4cea…` against `b336f548…`) in one entry only: the trainer checkpoint's saved CPU RNG
state, `torch_rng/torch_cpu`. Every weight and moment tensor is equal. The seal covers the file actually built, so
nothing in this run depends on reproducing it. It does mean a rebuilt `run_VGR/grown` would not match its seal (exit 12
on every later start): never rebuild it once sealed.

`models/s256x12.json` is `s256x8.json` with `"num_layers": 12`, sha256
`c4da0e94b2407e8599ebd6c63e5da27a0b698bec14f0e6ed9e904f5b259305c4`. That equals the real grow manifest's
`target.spec_sha256`. It ships in the source directory for the coordinator to install as a **new** bank file
(`models/s256x12.json`; nothing is overwritten).

## Stage 0 (before any generation; sealed in `stage0.json`)

Order: the play check, then four benchmark parts, then the seal. Each part runs behind the idle gate and the readiness
check. A sealed stage 0 is re-derived on every later start and compared (exit 12).

**1. Play check (one cheap gross-failure check).**

- G0 (the grown raw net) plays the start net's raw net: VG's arena command at the loop pin (`arena_standard.py --mode
  matched_sims --search-shape training`), **400 games / 200 pairs at 100 sims**, training search shape, no Gumbel
  noise, temperature 0.1.
- Stop: **score < 0.375 → exit 13.**
- The threshold comes from the pair SE. Real loop-pin arenas between near-equal nets at 200 pairs show score SE
  0.0215–0.0248 (VG's per-generation arenas). 0.375 = 0.5 − 5 × 0.025 (≈ −89 Elo).
- A function-preserving grow agrees with its source to 1.1e-4 on every head in fp32. Its true score is ≈ 0.5, so a
  healthy grown net trips the stop with probability ≈ 3e-7. A broken GPU path (a mis-loaded block, an AMP / kernel
  failure on 12 blocks, a dropped key) scores near 0.
- The score is reported either way. A sealed play record that is not the registered match (candidate / reference
  sha256, games, pairs, sims, pin, truncation) → exit 12.

**2. Benchmark (VL2's stage 0 for this net).**

- Collect parts:
  - `M_collect` plays the start net's average;
  - `G_collect` plays the grown raw net;
  - both: 1,536 games capped at 64 plies, full-search share 0.25 whatever the recipe (VL2's basis), the loop pin.
  - Rate = games × mean plies after book × 37 / active seconds.
- Train parts:
  - `M_train` (s256x8) and `G_train` (s256x12) each replay one window of `run_VA/loop/gen_0079/collect` at the replay
    pin with arm VA's train flags (VL2's parts unchanged; only the spec differs);
  - updates/s from the replay manifest.
- Each part's replay settings and collect settings are checked (input sha, pin clean, architecture spec, VL2's replay
  checks).

| Quantity | Registered | Derivation |
|---|---|---|
| M collect rate floor | **24,000** sims/s | VL2's: measured 34,759 for s256x8; the starved regime is ≈ 12k |
| G collect rate floor | **20,000** sims/s | M's margin on G's expected rate: 24,000 × ρ 0.85 (round 1: 16,000) |
| ρ = rate_G / rate_M band | **[0.60, 1.00]** | G cannot be faster than M; s256x12 is expected at ρ ≈ 0.85 (VL2's s384x10, ≈ 2.8× the trunk FLOPs, read 0.601); below 0.60 is a partly starved or inconsistent pair of reads (round 1: 0.40) |
| u = upd/s_G / upd/s_M band | **[0.45, 1.10]** | on VL2's real bench **s384x10 read u = 0.975** (training at batch 512 is not compute-bound), so s256x12 is expected at u ≈ 0.95–1.00; 1.10 leaves room for one replay window's noise |
| M rate report line | > 40,000 | reported only (VL2's) |
| memory ceiling (one read, G parts) | **26,500 MiB** | 30,500 / 1.15: a one-shot read sits ≤ 13 % below a part's peak on VL2's polls (table below) |
| idle level (one read, every part) | **< 4,608 MiB** (round 3; round 2: 3,000) | the GPU gate's idle pass level (4,096 + 512), above its banked desktop idle 3,382; VL2's polls: the idle GPU 1,360; the smallest part plateau 6,365 (M_train). A read below it measured nothing: never sealed, retried |

- Verdict order: a part's settings, the play check, **memory over the ceiling (13), then a read at the idle level,
  then the rates** (round 2: memory first, so a memory stop is never hidden behind a rate retry).
- A read at the idle level, a rate below its floor, or a ratio outside its band moves the four parts aside
  (`.outofband_<ts>`) and exits 1: retryable, the waiter's retry re-measures. After the waiter's 8th attempt the
  waiter stops on the driver's exit 1 with nothing sealed; the coordinator decides.
- Memory over the ceiling, a part's settings failing, or the play check failing → exit 13.
- The sealed values are rates M / G, updates/s M / G, ρ, u, R_G, m_G, the four memory reads and the play record.

**One-shot reads on VL2's real stage-0 polls** (2-s `nvidia-smi` samples; the read time this run uses; the train
anchor is the poll's first sample, which VL2's launcher took at the trainer's gate line):

| Part (VL2) | one read at the registered time | the poll's peak | read / peak | round 1's gate + 15 s |
|---|---|---|---|---|
| M_collect (s256x8) | 9,307 MiB (start + 30 s) | 9,455 | 0.984 | — |
| M_train (s256x8) | 6,365 MiB (gate + 35 s; the gate at start + 7 s) | 6,401 | 0.994 | **1,360 (idle)** |
| L_collect (s384x10) | 11,003 MiB (start + 30 s) | 12,469 | 0.882 | — |
| L_train (s384x10) | 9,839 MiB (gate + 35 s; the gate at start + 6 s) | 10,023 | 0.982 | **1,360 (idle)** |

Round 1's table read the train parts at timeline start + 35 s (gate + 28–29 s), not at its registered gate + 15 s; that
is how the idle read went unseen (`real_artifacts_check.py` now anchors at the gate line and checks both).

s384x10 is larger than s256x12 in every activation term, so G's parts are expected below L's ≈ 12.5k / 10.0k peaks.
The 26,500 MiB ceiling stops only a gross excess.

## G's first generation (the hand-off, from the real CPU run)

`--init-checkpoint run_VGR/grown/model.pt --init-optimizer-state checkpoint --warmup-steps 0`, at the loop pin.

**How it was proven.** I ran the real loop at the pin on CPU (`handoff.sh`):

- from the real grown VE96 (lr 1e-3): generations 1–2 in one invocation, then 3 in a second invocation, as the
  launcher does;
- from the real grown VH96 (lr 5e-4 with `--reapply-optimizer-hparams`).

The loop's own records give:

| Clause (G1) | Real record (G_ve) |
|---|---|
| `gen_0000` is the grown raw `model.pt`; train input `init_checkpoint` = its sha256; no `prev_trainer_checkpoint` | `b336f548…` = the grown VE96 raw |
| collect played the grown raw net | `b336f548…` |
| `summary.optimizer_from_init_checkpoint`: `state_step_min` = `state_step_max` = the grown seal's source step; `zclip_state_restored` true | 29,518 / 29,518, true; 230 entries; `not_adopted` = scheduler, per-group lr, trainer step |
| warmup 0, `start_step` 0 | 0, 0 (`end_step` = updates) |
| `summary.optimizer_continued` false (G ≥ 2: true, and `optimizer_from_init_checkpoint` null) — round 2, review NIT-1 | false at G1; true / null at the real G2, G3 (VE) and G2 (VH) |
| average `initialised_from` `zero_bias_corrected`, `carried_from` null, no `weight_average_carried` input, `total_updates` = updates | as stated |
| window [1] | [1] |
| `weight_average.averaged_numel` = 22,106,869 | 22,106,869 (real s256x8 generations: 16,001,237) |
| train settings differ from the start net's in exactly `init_optimizer_state` (checkpoint) and `warmup_steps` (0) | real G1 vs the real VE96: those two plus the four toy keys (`batch_size`, `device`, `snapshot_updates`, `use_amp`) |
| `run_config.json` changes: none; `init_checkpoint` pinned | `[]` |

G2 onward is the ordinary carry: raw g−1 restored, the collect plays g−1's average, and the average is carried from
g−1's sealed state. All of it was read on the real G2 / G3.

## The equal-cost schedule

As VFE2's, with G for F:

- Before every training phase, `va_vgr_rule.py next` computes each line's cumulative registered cost from its own
  sealed generations (M from B+1, G from 1). G is charged at R_G / m_G.
- The line with the **least cumulative cost** among the open ones trains next; **ties M, G**. M closes at 36
  generations.
- After that, G trains generation n+1 only while `|cum_n + cost_n − T| < |cum_n − T|`.
- **K** = the G count whose cumulative cost is nearest T (ties to the earlier). It is sealed in `k.json` and
  re-derived before the rule (exit 12).
- **K < 4 → G UNREAD.** G also closes at its false-resign stop or at 40.

**Expected K.** A G generation costs 4.87 / ρ + 1.19 + 0.62 / u registered minutes: ≈ 7.2–7.5 at ρ 0.85–0.90 and
u ≈ 1, so K ≈ 32–34 against M's 240.5 min. The dry run's stub rates (ρ 0.82, u 0.85) give K = 31. Stage 0 fixes the
real rates.

## Yardstick and the deciding cells

As VFE2's, with G for F:

- **Cells:** each read line's last four generations on VI's four stratified 400-pair blocks, at both depths. Offset
  j = 0…3 plays VI's block of generation 76 + j.
- **The start net** plays all 16 chunks for the main-line word; VFE2's cells of it are reused where the rung is VFE2's.
- **Each cell** is `bt4_node_odds_match.py` at the ladder pin with `--pgn-event scratch-vgr`. Everything else equals
  VFE2's `run_cell`, followed by `anchor_rule.check`. Every cell read is re-checked twice more.
- **Rung:** one per depth, fixed by a never-reused pilot. Each read line's final net (M(B+36), G(K)) plays chunks
  18–19 starting at **VFE2's chosen rung**, and walks toward a mean of 0.5. The rung is sealed in `rungs.json` and
  re-derived twice. Band [0.25, 0.75].
- **Estimator:** VI's — the paired per-block difference pooled over the four blocks, and the mean of depths paired
  across depths.

### Rule (pre-committed, mechanical)

```
python -I va_vgr_rule.py rule run_VGRnext <bank>
```

**G − M:** VI's arm words unchanged (`va_vi_rule.arm_word`), preceded by two states, exactly as VFE2:

| Word | Condition |
|---|---|
| STOPPED (false resign) | G's false-resign stop fired (G's pooled played-out-wrong Wilson LB > 0.025) |
| UNREAD | K < 4, a block's cells missing, or a line outside [0.25, 0.75] at the chosen rung |
| HELPS | LB95 > 0 at both depths |
| ADOPT | mean-of-depths point > **+5** and neither depth's UB95 < 0 (an operating choice; **no strength claim**) |
| HARM (at this horizon) | UB95 < 0 at either depth |
| NOT RESOLVED | otherwise |

**The main line:** M(B+33 … B+36) − B with VI's main-line words (CONTINUED IMPROVEMENT / PLATEAU (UB95 < +20 at both
depths) / NOT RESOLVED). Decides nothing mechanical.

**Consequence (registered, every outcome):**

| G word | Consequence |
|---|---|
| HELPS or ADOPT | the main line becomes **G(K)** (`s256x12`, `run_VGR`), same recipe |
| NOT RESOLVED, HARM, UNREAD, STOPPED | the main line continues from **M(B+36)** (`s256x8`, its own run) unchanged |

`rule.json` records:

- the words and diffs;
- `K_G` and the rungs;
- the start net, M and the recipe;
- `main_line_next` and the consequence.

The driver's last line is `VGR: finished: VGR rule (mechanical): G <word>; main line <word>; next main-line net <net>`.
The words table at its boundaries (`words_table.out`) equals VFE2's.

**Reported only:**

- every contrast split by ladder3 half;
- each line's registered cost, realised collect + train wall hours and pooled false-resign rate;
- **Elo per GPU-hour** for each line at each depth: (last four − start net) over that line's realised collect + train
  hours;
- wall hours by stage from `arms.log`;
- the stage-0 line (ρ, u, R_G, m_G, memory reads, the play score);
- the mechanism readings;
- every generation's validity line.

**Mechanism readings (registered, reported only).** Per line, mean [min, max] over its generations:

- games and stored rows;
- rows per game;
- mean plies after book;
- resigned share and played-out share;
- updates and window rows;
- own held-out policy CE and value NLL;
- collect + train minutes;
- registered cost.

Also:

- **G's first three generations beside M's first three** (losses, updates, window rows);
- **per-generation held-out policy / value loss and minutes** for both lines;
- resign rates and each line's false-resign pool;
- the stage-0 play check.

## Power (simulated with the rule as computed: `power_sim.py`)

The deciding contrast is four blocks against four blocks whatever K is (K ≥ 4), so VFE2's table applies unchanged.
Pair-only SE per depth is VI's 8.55 / 8.83; snapshot noise τ = 10 per net (VI's TAU_REG) on both lines; 200,000 draws
per row. Reproduced with `va_vgr_rule.py` (`power_sim.out`), identical to VFE2's:

**G − M (VI's arm_word): true difference equal at both depths; snapshot spread sqrt(tau^2 + tau^2) / 2 = 7.1 per depth**

| true | kappa | P(HELPS) | P(ADOPT) | P(HELPS or ADOPT) | P(HARM) | P(NOT RESOLVED) |
|---|---|---|---|---|---|---|
| -20 | 1 | 0.000 | 0.004 | 0.004 | 0.782 | 0.214 |
| -20 | 0 | 0.000 | 0.001 | 0.001 | 0.844 | 0.155 |
| -10 | 1 | 0.001 | 0.054 | 0.055 | 0.414 | 0.531 |
| -10 | 0 | 0.000 | 0.030 | 0.030 | 0.460 | 0.510 |
| -5 | 1 | 0.003 | 0.139 | 0.143 | 0.237 | 0.620 |
| -5 | 0 | 0.001 | 0.104 | 0.104 | 0.264 | 0.632 |
| +0 | 1 | 0.014 | 0.283 | 0.297 | 0.114 | 0.589 |
| +0 | 0 | 0.004 | 0.259 | 0.263 | 0.124 | 0.612 |
| +5 | 1 | 0.045 | 0.455 | 0.500 | 0.046 | 0.454 |
| +5 | 0 | 0.020 | 0.477 | 0.497 | 0.049 | 0.454 |
| +10 | 1 | 0.118 | 0.586 | 0.705 | 0.015 | 0.280 |
| +10 | 0 | 0.070 | 0.666 | 0.736 | 0.016 | 0.248 |
| +20 | 1 | 0.427 | 0.520 | 0.946 | 0.001 | 0.053 |
| +20 | 0 | 0.365 | 0.605 | 0.971 | 0.001 | 0.028 |
| +30 | 1 | 0.791 | 0.205 | 0.996 | 0.000 | 0.004 |
| +30 | 0 | 0.767 | 0.232 | 0.999 | 0.000 | 0.001 |

**The main line M(B+33..B+36) − B (VI's main_word): one start net, snapshot spread 11.2 per depth**

| true gain | kappa | P(CONTINUED IMPROVEMENT) | P(PLATEAU) | P(NOT RESOLVED) |
|---|---|---|---|---|
| +0 | 1 | 0.049 | 0.443 | 0.509 |
| +0 | 0 | 0.013 | 0.338 | 0.649 |
| +10 | 1 | 0.184 | 0.184 | 0.632 |
| +10 | 0 | 0.097 | 0.097 | 0.806 |
| +20 | 1 | 0.444 | 0.048 | 0.508 |
| +20 | 0 | 0.342 | 0.013 | 0.645 |
| +30 | 1 | 0.729 | 0.008 | 0.264 |
| +30 | 0 | 0.673 | 0.001 | 0.326 |
| +45 | 1 | 0.957 | 0.000 | 0.042 |
| +45 | 0 | 0.953 | 0.000 | 0.047 |
| +60 | 1 | 0.998 | 0.000 | 0.002 |
| +60 | 0 | 0.998 | 0.000 | 0.002 |

A grown net's snapshot noise may exceed τ = 10. It is a new architecture at the same lr; τ for G is not measured. The
power is then lower than tabled.

## Validity: every generation of every line (consumer-side)

After every phase the driver runs `va_vgr_rule.py valid <line> <g>` (exit 13 on any failure). Before the schedule (a
rerun), after it, and inside the rule, every line is re-validated through its last sealed generation.

**Both lines** carry every M clause of VFE2:

- value head ×0.25 with realised ratio 0.25;
- `realised_w_wdl` 0.25;
- the average seal;
- the pin;
- collect settings and `SearchConfig` (share and games by the recipe's shape);
- `stats.json` games;
- 100-sim rows with policy targets;
- the realised share band;
- window and window rows;
- architecture;
- realised lr [lr, lr] and value-head lr [lr/4, lr/4];
- exact-once settings and realisation;
- EMA settings;
- the six resign clauses;
- the cross-check against the start net's own records.

Each line has its own expectations:

| Clause | M | G |
|---|---|---|
| architecture | `models/s256x8.json`, 8 blocks | `models/s256x12.json`, 12 blocks |
| `weight_average.averaged_numel` (**new**) | 16,001,237 | 22,106,869 |
| `run_config.json` changes | exactly VFE2's (5; 6 if F) | none |
| train settings vs the start net's | identical | differ in exactly `init_optimizer_state` (checkpoint) and `warmup_steps` (0) |
| collect settings vs the start net's | identical; the resign / Stockfish keys new at the pin present | the same |
| generation B+1 / 1 | the carry from B's sealed state | **the hand-off clauses** (above) |
| generation ≥ 2 | the carry | the carry (raw g−1 restored, collect played g−1's average, average carried, `total_updates` = g−1's + updates, no warmup ramp: start step ≥ 0, **the optimizer continued from g−1's trainer state, not re-adopted** (round 2)) |

**G1's snapshot plan (round 2, review MINOR-1).** G1 trains one collect, and the recipe snapshots at update 125, which
needs ≥ 63,489 trainable rows (125 updates at batch 512). At the loop pin, `check_snapshot_plan` refuses a shorter
phase before any write, and on every rerun of the same sealed collect. Real one-collect plans over VE / VH 81–115
(`presentation_histograms`, each generation's newest collect) read **127–135 updates (n 70), mean 131.4, sd 1.73**;
the minimum (VH94, 64,757 rows) leaves 2 updates, the mean 3.7 sd. A G1 collect planning fewer is a clean **exit 13** with the loop's own message, never a
retry (scenario `g1_snapshot_short`). G ≥ 2 and every M generation read two collects (≈ 260 updates).

**False-resign stop** (each line, VFE2's): pooled played-out-wrong over its generations, Wilson LB95 > 0.025.

- **M:** exit 13.
- **G:** G stops, its word is STOPPED (false resign), M continues and the main-line word is still read.

## Stages

| Stage | What | Seal |
|---|---|---|
| −1 | VFE2's decision (exit 9 if none usable), the start net sealed and last, nothing called `run_VGR`, disk need | `start.json` |
| 1 | the grown net (`prepare_run_VGR.sh`, CPU) | `run_VGR/prepared_from_<net>.json` |
| 0 | the play check, four benchmark parts | `stage0.json` |
| 4 | the equal-cost loop | `k.json` |
| 5 | pilot (walks), re-check, rung | `rungs.json` |
| 6 | deciding cells, re-checks, rung / K re-derived, rule | `rule.json` |
| 7 | reported readings | `arms.log` |

## Readiness, exit codes, waiter, recovery

**Readiness** (`check_VGR_ready.sh`, before every phase, stage-0 part and cell; its sha256 is checked by the driver at
start). It requires:

- the launcher, prepare and rule files are the registered ones, and so are `va_vfe2_rule.py`, `va_vl2_rule.py`,
  `va_vi_rule.py`, `va_next_rule.py`, `deq_rule.py`, `ladder2_rule.py`, `anchor_rule.py`, the ladder3 file,
  `models/s256x8.json` and `models/s256x12.json`;
- all four pin worktrees at their pins, clean, with `_lc0_ext` / `_mcts_tree` built for the production python;
- VFE2's `rule.json` parses;
- this PR merged;
- no STOP_ALL;
- no other bank stage running:
  - no live `run_*/launcher.pid` except `run_VGR`'s — **the main line's run dir is not exempt**;
  - no live `arms_*.pid` except `arms_VGR.pid`;
  - no other process running a bank script;
- no dry-run override set on the registered bank.

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a phase, stage-0 part, play check or cell failed with free disk at or above the floor (a stage-0 part whose one memory read was at the idle level fails so); stage 0's rates outside their floors / bands or a read at the idle level (parts moved aside); a schedule, plan, rule or report step that cannot be computed — retryable |
| 3 | not ready; a second driver running; memory short (< 20 GiB available before a phase) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**: VFE2 has no usable sealed decision; M's run beyond B, `run_VGR` / `run_VGR.partial` existing, or M's changes not VFE2's, at the first start; a prepare refusal (the tool's gates, a seal, the tool pin) or a leftover `run_VGR.partial`; a launcher refusal (its 2 or 9); free disk below the run's need at the start, below 10 GiB before a phase, or below 10 GiB after any failure; the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | PAUSED, not retryable: a per-run STOP / PAUSE marker left a generation unsealed (remove it, rerun) |
| 12 | INVALID: `start.json`'s pins differ on resume; the grown net differs from its seal; the sealed play record is not the registered match; `stage0.json`, `k.json` or `rungs.json` disagrees with its re-derivation; a cell fails its check; the pilot cannot converge |
| 13 | STOPPED, not retryable: the play check's gross failure (score < 0.375); stage 0's memory over the ceiling or a benchmark's settings; G1's collect planning fewer than 125 updates (the loop's snapshot refusal); a generation failed validity (after its phase, before / after the schedule, or at the rule); M's false-resign stop |

**For the coordinator's waiter:** arm name **`VGR`**.

- The waiter runs `./run_VGR.sh` from the bank. It retries exit 1, 3 or 8 at most 8 times, 10 minutes apart, and stops
  on 0, 9, 10, 12 and 13.
- **Chain VGR on VFE2's waiter, never on VFE2's driver pid** (review NIT-4). VFE2's waiter exits only when VFE2 is
  finished, stopped terminally or out of retries. So "no `VFE2: finished:` line" at VGR's first start means VFE2 will
  not finish without the coordinator, and exit 9 (not retryable; the coordinator decides) is the right answer. Chained
  on VFE2's driver pid instead, a retryable VFE2 exit 1 would make VGR refuse permanently while VFE2's waiter was about
  to retry.
- Lines start `VGR:` in `arms.log`. The terminal line is `VGR: finished: …` or one of `VGR: STOPPED …`,
  `VGR: INVALID …`, `VGR: REFUSED …`, `VGR: PAUSED …`.
- Pid file `arms_VGR.pid`; output `launch_VGR.out`; output dir `run_VGRnext`.

**No registered stop uses 1, 3 or 8.** Every `exit` in the final `run_VGR.sh` was listed and matched to its code:

| Code | `exit` statements | Sites |
|---|---|---|
| 0 | 1 | `stop_all`; the normal end also exits 0 |
| 1 | 11 | one inside `failed` (called from 5 places; it exits 9 instead when free disk is below the floor); stage 0's out-of-band read (the four parts moved aside, re-measured on the retry); nine steps that cannot be computed: start.json, disk need, play record, stage-0 derivation, schedule, pilot plan, plan, rule, report — CPU only, no GPU spent on a retry |
| 3 | 3 | — |
| 8 | 3 | — |
| 9 | 18 | — |
| 10 | 1 | — |
| 12 | 13 | — |
| 13 | 9 | one new in round 2: G1's snapshot plan |

- A rerun after any registered stop re-derives the same condition and exits the same way. Scenarios:
  `lastgen_invalid`, `midgen_invalid`, `play_gross`, `grow_fail`, `disk_midrun`, the `vfe2_*` cases.
- Exit 8 (the GPU gate) is skipped in a dry run and is not exercised.
- **Worst case:** a stage-0 out-of-band read that persists costs 8 retries of the benchmark (≈ 10 GPU-min each). A
  failed phase costs at most one phase each (≈ 8 GPU-min).

**Recovery.** No live-deployment change.

- A rerun after 1 / 3 / 8 resumes: sealed generations, stage-0 parts and cells are skipped and re-validated; only an
  unfinished phase, part or cell replays.
- **The main line is not rolled back by anything here.** On a stop inside M's own run, the coordinator decides about
  M's generations B+1 onward. `run_VGR` is this run's alone.
- If the coordinator abandons the run, M's generations are still a valid continuation of the main line (validated
  per generation).

## Cost

GPU hours and wall hours by stage (`va_vgr_rule.py cost`; cells at VI's realised 1.94 / 2.80 min per chunk; a G cell
×1.15–1.35):

| stage | GPU hours (low) | GPU hours (high) | wall hours (low) | wall hours (high) |
|---|---|---|---|---|
| start (VFE2's decision re-derived), the grow (CPU only: the tool on 4,096 rows) | 0.00 | 0.00 | 0.15 | 0.50 |
| stage 0: play check (400 games at 100 sims) + 4 benchmark parts | 0.20 | 0.30 | 0.25 | 0.40 |
| pilot (2 nets x 2 chunks x 2 depths, 2-3 rungs) | 0.70 | 1.14 | 0.70 | 1.14 |
| deciding cells: M and G, 16 chunks each at both depths | 2.72 | 2.97 | 2.72 | 2.97 |
| the start net on all 16 chunks (12 if VFE2's rung is chosen: its 4 cells reused) | 0.95 | 1.26 | 0.95 | 1.26 |
| re-checks of every read cell (twice), K / rung re-derivations, rule, report (CPU) | 0.00 | 0.00 | 0.10 | 0.30 |
| [VE / VH] M, 36 generations (registered 6.7-6.8 min each; 7.4-8.0 min of wall with checks) | 4.02 | 4.08 | 4.44 | 4.80 |
| [VE / VH] G, within M's registered cost | 4.02 | 4.08 | 4.44 | 4.80 |
| [F adopted] M F-shaped, 36 generations (registered 8.7-8.9 min each; 9.4-10.1 min of wall) | 5.22 | 5.34 | 5.64 | 6.06 |
| [F adopted] G on F's collect setting, within M's registered cost | 5.22 | 5.34 | 5.64 | 6.06 |
| **total, sequential, VE / VH** | 12.6 | 13.8 | 13.7 | 16.2 |
| **total, sequential, F adopted** | 15.0 | 16.4 | 16.1 | 18.7 |

**VFE2's M continues (VE / VH): ≈ 12.6–13.8 GPU-h, 13.7–16.2 wall hours. F adopted: ≈ 15.0–16.4 GPU-h, 16.1–18.7
wall hours** (round 2, review MINOR-2: an F-shaped M is 8.7–8.9 registered minutes a generation; the F-shaped stub run
sealed 317.3 min over 36 against 240.5). G's generations cost ≈ 7.2–7.5 registered minutes at ρ 0.85–0.90 and u ≈ 1
(stage 0 fixes them); the G phase costs what M's does in each branch, whatever K is, because it is cut at M's
registered cost.

**Disk:** Departures 1.

| Item (registered, GiB) | Estimate | Basis |
|---|---|---|
| M B+1 … B+36 | 36 × 0.58 = 20.9 (F: 36 × 0.60) | VE97: 593 MiB (weights 417: model 173, EMA state 122, snapshot 61, average 61; collect 175) |
| G (40 = `G_CAP` generations budgeted; round 1: 32) | 40 × 0.76 = 30.4 (on F's collect setting: 40 × 0.78 = 31.2) | weights × 22.1 / 16.0 = 577 MiB + the same collect |
| `run_VGR/grown` | 0.4 | real grown VE96: `model.pt` 205.7 MB, `model_avg.pt` 88.6 MB |
| `run_VGR/loop/gen_0000` (the loop's copy of the grown raw net; round 2) | 0.2 | the grown raw `model.pt` |
| stage 0 | 2.5 | VL2's four parts ≈ 1.9 GiB, plus the play check |
| floor | 10.0 | |
| **Total at the first start** | **64.4** (F adopted: **65.9**) | |

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

Banked in this PR under
[`source/2026-12-13-rl-scratch-gumbel-vgr-depth-growth/`](source/2026-12-13-rl-scratch-gumbel-vgr-depth-growth/) with a
`.txt` suffix (`s256x12.json` as `s256x12.json.txt`). Install each without the suffix; the sha256 is the same.

| File | sha256 | What it is |
|---|---|---|
| `run_VGR.sh` | `0c89193cfd820cdc4971627cd892bb4c97bfa547751c6585d5d1acd699001987` | the driver: start, grow, stage 0, the equal-cost interleave, pilot, cells, rule, report; it pins `check_VGR_ready.sh` by sha256 |
| `check_VGR_ready.sh` | `a8e633edc46ad7ba4b7dcd6a58db24b5e9f9c3961f4a30a80f2953118aa0a620` | readiness: 13 pinned files, four pinned worktrees and their extensions for the production python, VFE2's `rule.json`, live pids, STOP_ALL, PR 1967 merged |
| `va_vgr_rule.py` | `555f906f090b4a6322b67d5664f441ca78038e84faeee667e79d95513d98e2b2` | the rule: VFE2's decision, the start, the grow seal, stage 0, validity, the schedule and K, the pilot, words, consequence, report |
| `launch_scratch_VGR.sh` | `4cb321b1330f448595d04814e7a1761e3380af1d8d805b0c5b09bbc9650c0e69` | the launcher: M and G generations, the four benchmark parts (one memory read each), the play check |
| `prepare_run_VGR.sh` | `903c5a7ccb7e13995990d1060e2c0e9359ff928a67acaa6a73722d4498f0f7a8` | the grow: the tool from its pinned worktree into `run_VGR.partial`, its gates, the seal, then the rename |
| `models/s256x12.json` | `c4da0e94b2407e8599ebd6c63e5da27a0b698bec14f0e6ed9e904f5b259305c4` | the target spec: `models/s256x8.json` with `num_layers` 12 |

The two filled files' sha256 values come from `fill.sh 1967`, which fills `REC_PR`, `LVL_SHA`, `P_SHA` and `R_SHA` in
`check_VGR_ready.sh` and then `CHECK_SHA` in `run_VGR.sh`. The source directory holds exactly these bytes
(`cmp` in `ship.sh`).

The readiness check also pins these unchanged bank files:

| File | sha256 (prefix) |
|---|---|
| `va_vfe2_rule.py` | `4f4b1814…` |
| `va_vl2_rule.py` | `4f810918…` |
| `va_vi_rule.py` | `d2c70d11…` |
| `va_next_rule.py` | `d9f4ac07…` |
| `deq_rule.py` | `901268c3…` |
| `ladder2_rule.py` | `50f62394…` |
| `anchor_rule.py` | `e0eb86a7…` |
| `openings_ladder3/ladder3_2400.jsonl` | `88f57a51…` |
| `models/s256x8.json` | `7027c360…` |

**Byte-identical units.**

- `launch_scratch_VGR.sh`: `gate`, `retry8`, `pincheck`, `lockrun` and `jget` are byte-identical to
  `launch_scratch_VFE2.sh`'s.
- `run_VGR.sh`: `gate`, `retry8`, `net_sha`, `check_cell`, `recheck` and `failed` are identical to `run_VFE2.sh`'s with
  `VFE2` / `VGR` names normalised; `run_cell` differs only in `--pgn-event scratch-vgr`.

`units_check.py` (`units.out`) compares each function body with VFE2's installed one: every unit above as stated, and
also `preflight`, `cells`, `stop_all`, `free_gib`, `mem_gib` and `lt` byte-identical, `launcher_rc` and `ready`
identical with names normalised. The first version of the checker ended a function at its first indented line ending
`; }`, so it compared only the head of `run_cell` (which holds a nested one-line `match()`); fixed and re-run, and
every function's length was checked against the file.

## Every check that reads an artefact: proven on a real artefact, or not

`real_artifacts_check.py` runs the registered rule functions on scratch copies of real bank artefacts and on the real
CPU hand-off. The bank is read only; nothing is run from it. It runs under the production interpreter version
(python 3.10, stdlib only). Output: `real_artifacts.out`: **40 PROVEN, 0 FAILED** (re-run on the round-2 rule).

| Check (rule function) | Real artefact | Result |
|---|---|---|
| `valid_gen` M, every clause (VFE2's M clauses + the new `averaged_numel`; the cross-check against the start net) | VE81–115 against base VE80 (lr 1e-3); VH81–121 against VH80 (lr 5e-4): every generation trained so far | **proven**: 35 / 35 (VE) and 41 / 41 (VH) ok |
| `want_changes` (M's `run_config.json`: the start clause and every M generation) | the real `run_VE` / `run_VH` `run_config.json` | **proven**: exactly VFE2's five each |
| negative control: G's clauses on an s256x8 generation | VE82, VH82 | **proven**: fail on exactly architecture, `averaged_numel`, `run_config` none, train-settings diff |
| `grown_check` (every clause) and the seal | the shipped tool's real outputs on VE96 and VH96 (at b89d4007, CPU) | **proven** on both; negative controls: another tool commit fails only the pin clause, another seed only the target clause |
| **the grow under the production interpreter and torch** (round 2) | the real prepare + tool at b89d4007 under python 3.10.12 / torch 2.10.0+cpu on the real VE115 and VE96 (`torch210_grow.out`) | **proven**: every gate, the seal, `grown-verify`; VE96's output bit-identical to round 1's torch-2.14 output except the saved RNG state |
| `valid_gen` G1, the hand-off clauses (init sha = `gen_0000` = grown raw; collect played it; optimizer moments at the source step, zclip restored, `optimizer_continued` false; warmup 0, start step 0; average zero-started, no carry; window [1]; `averaged_numel` 22,106,869; lr; value head; `run_config` none; pin) | the **real loop at the pin on CPU** from the real grown VE96 (lr 1e-3) and VH96 (lr 5e-4 + reapply) | **proven** on both; only the toy-scale clauses fail (games, sims, share, batch → updates, snapshot, resign bands, the four toy train keys) |
| `G_TRAIN_DIFF` = [`init_optimizer_state`, `warmup_steps`] | real G1–G3 train settings against the real VE96 / VH96 train settings | **proven**: the diff is exactly those two plus the four toy keys |
| `valid_gen` G ≥ 2, the carry (round 2: `optimizer_continued` true, `optimizer_from_init_checkpoint` null) | real G2, G3 (VE; G3 by a second invocation, the launcher's pattern) and G2 (VH) | **proven**; `run_config.json` unchanged across re-invocations with `--init-checkpoint` |
| G1's snapshot plan (round 2) | every real one-collect window of VE / VH 81–115 (`presentation_histograms`) | **proven**: 127–135 planned updates ≥ 125; a shorter one is the driver's exit 13 (scenario `g1_snapshot_short`) |
| `gen_cost` | VE80, VE81 at R 35,500 / m 0.1421 | **proven**: 6.778 / 13.454 = VL2's printed schedule (G uses the same formula at R_G, m_G) |
| `gen_minutes`, `resign_pool` / `resign_stopped` | `run_VE` / `run_VH` timelines and VE / VH 81–115 | **proven** |
| `derive_stage0` (rates, updates/s, collect / replay checks, memory files, play record) | VL2's real stage-0 outputs (M = VE79's average; "G" = VL's grown s384x10, `ARCH['G']` moved; memory from VL2's polls at this run's read times) | **proven**: every clause passes; M 34,759 sims/s and 5.415 upd/s = VL2's seal; s384x10 ρ 0.601, u 0.975 (inside the round-2 bands, just) |
| the one memory read per part (round 2: train anchored at the gate line, the poll's first sample) | VL2's real 2-s polls of all four parts | **proven**: collect at start + 30 s, train at gate + 35 s: ≥ 0.88 of each peak and above the idle level; **negative control**: round 1's gate + 15 s reads the idle 1,360 MiB on both train polls, which the launcher and `derive_stage0` now refuse to seal |
| `play_result` / `play_check` (fields, pin, games, pairs, sims) | VG's real loop-pin arena record (g0054 vs g0053) | **proven**: every field read |
| the arena's loader on the grown raw `model.pt` | `chess_anti_engine.uci.model_loader` at the loop pin, CPU | **proven**: complete load, 22,106,869 parameters, 12 blocks; a 4-game CPU arena with the play check's argv (CPU, 8 sims) ran and wrote every field `play_result` reads (candidate = the grown raw `b336f548…`, reference = VE96 raw, git_sha = the loop pin; `play_cpu.out`) |
| `vfe2_decision` | the real bank now | **proven** for the unfinished case (refuses); the finished case is checked by the run's own first start (exit 9; "Before install" (b)), proven on VFE2's own driver's output in stub banks |
| VL2's finished decision; VGR's M and F-shaped M clauses on VFE2's real M116+ / F117+ and their `run_config.json` | do not exist yet | **pending**: `second_pass.sh` before install ("Before install" (a)); dry-run PROVEN end to end on VFE2's stub bank |
| VFE2's real `rule.json` / `rungs.json` / reused cells | do not exist until VFE2 finishes | checked by the run itself ("Before install" (b)): 9 / 12 / 1 |
| G's full-scale G1 (batch 512, AMP, snapshot 125) and GPU memory / rates | none exists | **unproven** — stage 0 and G1's own validity check prove them on the GPU; a starved or idle stage-0 read is re-measured, never sealed |
| `prepare_run_VGR.sh` | the real tool at its pin on the real VE96 in a stub bank | **proven** (below) |
| launcher argv | VFE2's and VL2's installed launchers under the same stub home | **proven** (below) |

## Dry runs (CPU only, 2 cores, nice 19; scratch stub banks; the real driver, rule, launcher, prepare and check)

Harnesses and outputs are in the source directory, with local paths replaced by placeholders (`<SCRATCH>`, `<CPU_PY>`,
`<VL_SCRATCH>`, `<HOME>`, `<LIVE_CHECKOUT>`).

**Stub banks.** The stub banks of VFE2's outcomes were made by **VFE2's own registered driver and rule** (byte-identical
to the installed files) on VL2's outcome banks, which VL2's own driver made (`make_outcomes.sh`):

| Bank | VFE2 outcome | Decision |
|---|---|---|
| `out_ve151` | F HARM | VE151 |
| `out_vh151` | F HARM | VH151 |
| `out_f_ve` | F ADOPT (M VE) | F142 |
| `out_f_vh` | F ADOPT (M VH) | F142 |

**The stub tools.**

- **Match** (`fake_match.py`): scores each net at `XF_ELO[line@sims] + slope × generations` against the rung's Elo,
  with real binomial noise per game, and writes VI-format cells that pass `anchor_rule.check`. Its cell template is the bank's
  real `run_DEQ/cells/e1750_VA67_s100_c0/settings_*.json`, copied read-only (round 3: the scratch copy rounds 1–2 read
  is gone).
- **Launcher** (`fake_launcher.py`):
  - writes M's generations from the real VE81 records (or VFE2's hybrid F records for an F-shaped M);
  - writes G's from the same records with the hand-off fields the real CPU run wrote, and `models/s256x12.json`;
  - writes the stage-0 parts from VL2's real stage-0 outputs, and the play record from a real loop-pin arena row;
  - injects one fault per scenario.
- **Grow tool:** a stub (`faketool/scripts/grow_checkpoint.py`) writes the real grown manifest's shape. The **real
  `prepare_run_VGR.sh`** drives it in every scenario.
- **Every stub is argv-neutral to the shared GPU gate.** The gate treats a same-uid process as GPU work by its argv:
  the first script argument after the interpreter's options, matched by basename against `gpu_entry_points`. In round
  2's first launcher test, the stub python ran its sleeping part as `python -I - -u scripts/simple_rl_loop.py collect …`.
  For as long as that stub slept, it caused the live run's gate to refuse a real VL2 cell (2026-12-13, 15:39; the cell
  retried and survived).
  - Now the wrapper logs the real argv for the argv comparison, writes the argv to a file, and execs
    `python -I stub_body.py <file>`. No dry-run process names an entry point: `stub_body.py`, `fake_launcher.py`,
    `fake_match.py`, `run_VGR.sh` and `bash -c` are not on the list.
  - `gate_neutral_check.sh` (`.out`) runs the wrapper, extracted from `launcher_test.sh`, as a 74 s stub part. At 5,
    30 and 60 s it applies the gate's own two process clauses at the loop pin to the stub and to every process naming
    the scratch dir: `argv_entry_point` on `/proc/<pid>/cmdline`, and an fd on `gpu_device_rdevs`. Result: **none
    classified** at all three times. Negative control: round 1's argv is classified as `simple_rl_loop.py`.

**Scenarios** (`scenarios.sh`, `scenarios.out`): **125 / 125 PASS**, no traceback. Each scenario runs the real
`run_VGR.sh` end to end (or to its registered stop) on a hard-linked copy of a VFE2 outcome bank, and checks the exit
code and the log line. The two full driver logs are banked (`happy_ve_driver.out`, `happy_f_vh_driver.out`).

| Group | Scenarios (wanted exit) | Result |
|---|---|---|
| VFE2's outcomes, end to end | `happy_ve`, `happy_vh`, `happy_f_ve`, `happy_f_vh` (0); `f_overshoot` (9) | start VE151 / VH151 / F142 / F142 read from VFE2's own sealed rule; K 31, 31, 30, 30; G ADOPT → next G31 (`happy_ve`), otherwise NOT RESOLVED → VH187 / F178; an F walk one generation past K refused |
| the equal-cost schedule | every phase start of the four happy runs re-checked against the costs the driver printed | 67 / 67 / 66 / 66 phase starts, **0 not the least-cost choice**; the first tie goes to M; K re-derived from the sealed costs agrees each time (240.5 min M target; 317.3 for an F-shaped M) |
| G UNREAD, out of band, G's false-resign stop | `g_unread` (K 3), `band` (G ≈ +600), `g_falsestop` (0) | G UNREAD; G UNREAD with the main line UNREAD; G STOPPED with M continuing to VE187 |
| VFE2 has no usable decision | unfinished, stopped, no rule, an edited decision, edited words, ADOPT with no K, an edited cell, an edited generation (9 each) | refused, naming the reason |
| first-start refusals | M beyond its start, `run_VGR` exists, `run_VGR.partial`, M's `run_config.json` changed, disk short of 64.4 GiB (9 each) | refused |
| resume against `start.json`'s pins (NIT 8) | VFE2's `rule.json`, the grow seal, M's `run_config.json` changed after the first start (1, then 12 each) | INVALID, compared by sha256 |
| stage 0 | the tool fails (and a rerun with `.partial` left), wrong step / spec / seed / average (9); the grown net tampered (12); play: gross failure (13, twice), at the edge (passes), the wrong match (12), a retry (1, then 0); bench: each rate under its floor and ρ outside [0.60, 1.00] (1), updates/s low, memory over the ceiling (13), memory over the ceiling with a rate under its floor (13: the stop, not a retry), a read at the idle level (1: retried, not sealed), the wrong architecture or played net (13), no memory read, at the edge (M 24,001, G 20,001, ρ 0.833, a read of 4,608: sealed) | each as wanted (27) |
| G1's snapshot at update 125 | `g1_snapshot_short`: the loop refuses G1's plan (13, and 13 again on a rerun) | STOPPED naming the snapshot, never a retry |
| validity faults | 18 on M (generations 152–160) and 29 on G (generations 1–6, and the VH- and F-shaped G), including round 2's G1 previous checkpoint, total updates + 1 at G1 and G2, and `optimizer_continued` flipped at G1 and G2 (13 each) | each STOPPED, naming the line, generation and failed clause |
| resume at every stage | the loop, a pause, the pilot, the cells (first run 1 / 10 / 12; rerun 0) | each rerun finishes (exit 0) without redoing sealed work: no prepare or stage-0 part after the loop stop; no generation after a pilot / cell INVALID; a rerun of the finished `happy_ve` starts nothing |
| sealed files tampered | `k.json`, `rungs.json`, `stage0.json` (12 each) | INVALID |
| refusals and stops | the launcher refuses (exit 9 / 2 → 9), not ready (3), memory (3), STOP_ALL (0), the disk mid-run (9, twice) | as wanted |
| a line's last / a middle generation invalid, then a rerun | `lastgen_invalid`, `midgen_invalid` (13 both times) | no cell, no `rule.json`; the rerun re-validates every line before the schedule |
| the net guard | `va_vgr_rule.py net` on `happy_ve` | allows VE151–VE187 and G1–G40; refuses VE150, VE188, G0, G41, F160, VH160, zero-padded, lower-case, full-width digits, VA79, VL12 |

**Launcher** (`launcher_test.sh`, `.out`). The real `launch_scratch_VGR.sh` and, for reference, the installed
`launch_scratch_VFE2.sh` and `launch_scratch_VL2.sh` ran under a stub home: an argv-neutral stub python (it logs the
argv, then runs `stub_body.py`) and a fake `nvidia-smi`. The fake prints the idle GPU (1,360 MiB) until a stub part
"allocates" on VL2's real timing: a collect at start + 14 s; a train's gate line at start + 6 s, CUDA init at gate + 20 s
and the end at gate + 68 s. The gate code runs unchanged. Argv compared token by token, with the generation,
run dir and start generation masked:

| Comparison | Token diff |
|---|---|
| VGR M152 (VE151) vs VFE2 M117 (VE) | none |
| VGR M152 (VH151) vs VFE2 M117 (VH) | none |
| VGR M141 (F140) vs VFE2 F117 | none |
| M153 vs M152 | none |
| G2 vs G1 | none |
| **G1 vs M (each start)** | `--init-checkpoint run_VGR/grown/model.pt` for `--random-init --model-config models/s256x8.json`; `--warmup-steps 0` for 500; `--init-optimizer-state checkpoint` for fresh |
| `M_collect` vs VL2's | none |
| `G_collect` vs `M_collect` | the played file: the grown raw net for the start net's average |
| `M_train` vs VL2's | the sources file's directory only |
| `G_train` vs VL2's `L_train` | the same, and `models/s256x12.json` for `models/s384x10.json` |

- One memory read per part, each after the part allocated: 9,300 / 9,300 / 6,365 / 6,365 MiB. The play check's argv
  is listed in the output.
- Negative control: the same launcher with round 1's `MEM_TRAIN_AFTER_GATE_S=15` reads 1,360 MiB on `M_train` and
  exits 1 ("measured nothing", not sealed).
- `run_config.json` change counts: M stays at 5 (6 for F); G has none.
- Refusals, exit 2: generation B or B+37, G0 or G41, an unknown arm or part, no generation.
- Refusals, exit 9:
  - M with 6 changes, G with any;
  - the start net missing;
  - G's seal missing;
  - start.json naming another line, an unknown recipe, F in another run, a stale base, or nothing.

**33 / 33 PASS**; 19 invocations logged; every token diff as tabled.

**Prepare** (`prepare_dry.sh`, `.out`): the real `prepare_run_VGR.sh` and **the real tool in its pinned worktree** (no
override) on a stub bank holding the real VE96 (raw with optimizer state, average, train manifest, first collect
shard), with the CPU venv:

**4 / 4 as wanted.**

- **Built and sealed.** The real tool ran at b89d4007 on 2 CPU cores in 25 min under contention; in production it runs
  nice 10 on every core. Its gates passed and the output was renamed from `run_VGR.partial`. The seal
  `prepared_from_VE96.json` records the tool pin, clean, source step 29,518 and spec `c4da0e94…`. `grown-verify` agrees
  with the seal.
- **A second prepare** is refused (`run_VGR` exists).
- **A start net whose `model_avg.pt` differs from its seal** is refused before the tool runs (no `run_VGR`, no
  `.partial`).
- **The `XF_TOOLW` override on the registered bank path** is refused.
- The first attempt of this dry run, with extensions built only for the production python, failed in the tool
  (`RepFixUnavailableError`), as Departures 2 records. The prepare left `run_VGR.partial`, and the driver maps that to
  exit 9.

**Readiness** (`ready_dry.sh`, `.out`): **30 / 30 as wanted.** The FINAL `check_VGR_ready.sh` (placeholders filled,
byte-identical to the registered file; the merge test faked) ran on a stub bank holding the final apparatus and the
real pinned files (round 2: the ladder openings file is copied from the bank, read only, since the
scratch copy round 1 used is gone).

- READY:
  - with everything in place;
  - with this run's own live pid files;
  - with a stale `arms_VFE2.pid`;
  - with the loop pin's worktree checked against the production python.
- NOT READY:
  - a live `run_VE` / `run_VH` / `run_VFE2` launcher;
  - a live `arms_VFE2.pid`;
  - another process running a bank script;
  - each of the 13 pinned files edited;
  - no VFE2 `rule.json`;
  - STOP_ALL;
  - the PR not merged;
  - an unfilled PR number;
  - a missing pin worktree;
  - a clean checkout without built extensions;
  - the loop pin's worktree (3.10 build only) checked against the 3.13 venv.

**Mutants, round 3** (NIT-7): `mutants.py` now holds 151 mutants: round 2's 147 plus the reviewer's N7, N8, N9 and N12,
each with a new FRESH probe. In the pass on the round-3 rule, each of the four was caught by its own probe:

| Reviewer's mutant | Caught by (first differing probe) |
|---|---|
| N7: G ≥ 2 `optimizer_continued is not False` (a missing key passes) | `validg g2 continued absent` (`valid G 2`) |
| N8: G1 `optimizer_continued is not True` (a missing key passes) | `validg g1 continued absent` (`valid G 1`) |
| N9: the continuation clause skipped for line M | `validm m160 not continued` (`valid M 160`) |
| N12: a resume with VFE2's `rule.json` missing takes the old sha | `resume no vfe2 rule` (`start`) |

The full pass on the rebuilt round-3 banks (`mutants.out`): **151 / 151 caught by 358 probes**, the unmutated rule
run twice first (identical). The idle-floor mutants (1,000 and 5,000 in place of 4,608) are caught. An earlier pass
on banks broken by a harness defect (the fake match's template was gone) is not a reading.

**Mutants, round 2** (`mutants.py`, `mutants.out`): **147 / 147 caught** (review round 2's rule). Each mutant is one edit of
`va_vgr_rule.py`. It is caught when any of 354 probes changes its exit code or output against the unmutated rule, which
is run twice first (identical). The probes are the rule's CLI on the scenario banks, FRESH probes on hard-linked copies
of `happy_ve` with one edit each, and PYI probes.

- **Groups** (by the mutant's tag in `mutants.out`):
  - the grow seal and `grown-verify` (23);
  - stage 0 (25) and the play check (7);
  - validity (24);
  - VFE2's decision (12) and the start (7);
  - the net guard (5) and the disk (7);
  - the schedule, the walk, K, the cost, the window and the reading (the rest, 37).
- **Review round 2 added 15 mutants**, each caught:
  - idle-read floors, an idle read sealed, and an idle read made a stop;
  - memory checked after the rates (MINOR-3);
  - `optimizer_continued` at G1, at G ≥ 2, and re-adoption at G ≥ 2 (NIT-1);
  - the G-side disk on F's setting, the generation-0 copy, and 32 G generations in place of 40;
  - the reviewer's five survivors:

| Reviewer's mutant | Caught by (first differing probe) |
|---|---|
| R9: G ≥ 2 `total_updates == prev + updates` dropped | `valid G 2` on the fault bank `v_G_2_tot` (checked: the only validity bank whose output changes) |
| R10: G1 `prev_trainer_checkpoint` allowed | `valid G 1` on `v_G_1_prevckpt` (the only one) |
| R11: an F-shaped M charged at 0.58 GiB | PYI `need-gib, F-shaped, nothing trained` |
| R14: G1 average `total_updates == updates` dropped | `valid G 1` on `v_G_1_tot` (the only one) |
| R15: VFE2 `STOPPED (false resign)` taken as adopted | PYI `vfe2 STOPPED (false resign)` |

- **Round 1's history:** the first round-1 run caught 117 / 132. The 15 survivors edited clauses the probes could not
  reach (no defect in the rule), and 15 probes were added: three G1 / G2 validity faults, `seal-k` on a finished bank,
  two G generations past K + 1, and 10 PYI probes.
- **PYI probes.** A PYI probe imports the (mutated) rule and calls one function. They are used only where the CLI
  cannot reach a clause on a stub bank:
  - VFE2's F word HELPS or NOT RESOLVED. VFE2's re-derivation pins `rule.json` to its own outcome banks, which hold
    only HARM and ADOPT.
  - Clauses behind VFE2's re-derivation, called with `rederive=False`: an unsealed start net, a main line `VX`, and
    the first start's own `run_config.json` clause. VFE2's re-derivation refuses the same edit first.
  - The first start of an F-shaped M (`shape` F).
  - Exact ties, with costs and pilot scores stubbed: K ties to the earlier generation, and the pilot ties to the
    stronger rung.
  - A line's false-resign stop where no stub bank has one: M stopped → `MSTOP`; G stopped at K 31 → G not read.
- The first round-1 run crashed in the harness itself: its first-start `run_config` probe read the `start.json` the
  probe had just removed. Fixed (`first_rc_edit`) and re-run.

**What ran on which files.** The scenarios, mutants and the launcher / prepare tests ran on the apparatus with its
placeholders (`__REC_PR__`, `__CHECK_SHA__`, …). The registered files differ from those only in the five filled lines
(`fill.sh`): `CHECK_SHA` in `run_VGR.sh`, and `REC_PR` / `LVL_SHA` / `P_SHA` / `R_SHA` in `check_VGR_ready.sh`. Dry
runs skip the `CHECK_SHA` test (it applies to the registered bank only), so the behaviour tested is the registered
behaviour.

## Before install (round 2, review MINOR-5)

The planned chain starts `./run_VGR.sh` 90 s after VFE2's waiter exits, so no human step fits between VFE2 and VGR. The
checks that read VL2's finished files and VFE2's real generations are therefore split in two.

**(a) The coordinator runs, before installing** (once VL2 has finished and VFE2 has sealed its first generations of
both lines), from this PR's source directory or a copy of it, never from the bank:

```
bash second_pass.sh.txt <an empty scratch directory outside the bank>     # exit 0 = every check PROVEN
```

`second_pass.sh` copies VGR's registered rule and `s256x12.json` out of the source directory and the seven bank rule
files out of the bank, each checked against the sha256 `check_VGR_ready.sh` pins, then runs `second_pass_check.py`
under the production interpreter (`-I`, stdlib only). The bank is only read; VGR's checks run on copies of the records
in the scratch directory. It checks:

1. VL2's finished decision: before VFE2 starts, re-derived by VFE2's own reader (`va_vfe2_rule.vl2_decision`); once
   VFE2 has started, VFE2's `start.json` is the sealed reading. It must equal VL2's `main_line_next` and pin VL2's
   `rule.json` by sha256 (a re-derivation then would read VFE2's own new generations; VFE2 never re-derives on resume).
2. VGR's M clauses (VFE2's + `averaged_numel`) on every sealed real VFE2 M generation 116+, against M115, and on
   M's real `run_config.json` (five changes).
3. VGR's **F-shaped** M clauses on every sealed real F generation 117+, against F116, and on `run_VFE2`'s
   `run_config.json` (six changes): what an adopted F's M will be checked against.
4. Reported: the bank's free space against VGR's two first-start needs (64.4 / 65.9 GiB).

At least one generation of each line is required; anything missing is UNPROVEN and the exit is 1. Dry runs
(`second_pass_dry.sh`, `.out`): on VFE2's F-ADOPT stub bank with the field the real loop writes (`averaged_numel`,
which VFE2's stub launcher predates) added: **every check PROVEN, exit 0** (36 M and 26 F generations). The same bank as
made: FAILED on exactly `averaged_numel`, exit 1. The real bank now: VL2 unfinished, VFE2 not started, exit 1.

**(b) What only the run checks, at its own start:**

| Check | When | Exit |
|---|---|---|
| VFE2 finished (`VFE2: finished:` in `arms.log`) and its `rule.json` re-derived exactly by `va_vfe2_rule.decide` from VFE2's sealed cells and generations; `main_line_next` follows from F's word; the start net sealed; an adopted F's run holds nothing past F(115+K) | first start | 9 (not retryable; the coordinator decides) |
| `start.json`'s pins: VFE2's `rule.json`, the start net's two seals, M's `run_config.json` changes (NIT 8) | every later start | 12 |
| VFE2's reused cells of the start net (`anchor_rule.check` twice more) | before the rule | 12 |
| VFE2's `rungs.json` readable (the pilot's starting rung) | after the loop | 1 (retryable; every generation stays sealed) |
| the grown net against its seal, `stage0.json`, `k.json`, `rungs.json` against their re-derivations | every later start / before the rule | 12 |

## What is unverifiable without the GPU

- **The grown net on the GPU.** The play check (stage 0) proves the grown net loads and plays on CUDA through the
  arena's evaluator, which runs with `--compile off` (round 2, review NIT-2: round 1 claimed it proved the compiled
  evaluator; it does not). The loop's own collect path on 12 blocks (CUDA graphs, batched) is first exercised by
  stage 0's `G_collect`, whose settings and played net are checked (exit 13). A gross play failure stops the run
  (exit 13) before any generation.
- G's benchmark rates and memory (stage 0 measures them; floors / bands / ceiling as above).
- G1 at full scale: the optimizer state from the checkpoint at batch 512, AMP and the snapshot at update 125. G1's own
  validity check is the proof (exit 13); a G1 collect planning fewer than 125 updates is a clean exit 13 (Departures 14).
- The realised K (from G's realised costs).
- The GPU gate (exit 8) and the cells' wall time.

## Confounds and limits

- **One seed, one opening book, one horizon** (G ≈ 30 generations against M's 36 from one start net).
- **Equal registered cost is a count model** fixed by a one-time benchmark, not measured GPU time; the realised wall
  per line is reported.
- **The same lr for a 1.5×-deeper net.** The recipe is unchanged by design (ONE change: the net). A depth-dependent
  optimum is not tested.
- **The optimizer moments of the 4 new blocks start at zero while the old blocks carry 29k steps of moments**, the
  tool's documented hand-off. G1 is the only generation where this differs.
- **ADOPT is an operating choice, not a strength claim** (P(ADOPT or HELPS | true 0) ≈ 0.26–0.30).
- **The main-line word reads M(B+33…B+36) against one start net** on every block; its snapshot noise does not average.
- **Snapshot noise of G is assumed equal to M's** (τ = 10) in the power table.

## Review round 2 (independent review of #1967 at `bd8e483b`: CHANGES REQUESTED) — dispositions

| Finding | Disposition |
|---|---|
| MAJOR-1 the train memory read lands on the idle GPU | **fixed**: `MEM_TRAIN_AFTER_GATE_S` 15 → 35; a read below 3,000 MiB (4,608 since round 3) is never sealed (launcher rc 1; `derive_stage0` `MEMORY READ AT IDLE`, retried); the launcher test's stub models the CUDA-init delay and its negative control refuses round 1's 15 s; `real_artifacts_check.py` anchors train reads at the gate line; Departures 3 and the one-shot table corrected |
| MAJOR-2 the grow never ran on python 3.10 / torch 2.10 | **proven**: the real prepare + tool at its pin, scratch venv (3.10.12, torch 2.10.0+cpu), real VE115 and VE96, every gate passing, `grown-verify` agreeing; VE96 bit-identical to torch 2.14's except the RNG state (Departures 13). The pinned worktree was not modified |
| MINOR-1 G1's snapshot at 125 on one collect | **documented + a clean stop**: margin from real records (127–135 planned updates); the loop's refusal at G1 is the driver's exit 13, never a retry (Departures 14; scenario `g1_snapshot_short`). A G1-only value was not used: `--snapshot-updates` is pinned in `run_config.json` |
| MINOR-2 (Codex `4905541470`) no budget for the F branch | **fixed**: `cost_lines()` and the record carry both branches (F: 15.0–16.4 GPU-h); `need-gib` is branch-aware for G too (0.78 GiB on F's collect setting) |
| MINOR-3 (Codex `4905541473`) memory masked by a rate retry | **fixed**: memory over the ceiling is checked before the idle read and every rate verdict (scenario `bench_mem_rate`, mutant "MINOR-3 memory checked after the rates") |
| MINOR-4 ρ's lower edge 0.40 | **fixed**: ρ band [0.60, 1.00], G floor 20,000 (M's margin on ρ 0.85); out of band stays exit 1, bounded by the waiter's 8 attempts, then the coordinator (Departures 15) |
| MINOR-5 the second pass cannot run inside the chain | **fixed**: `second_pass.sh` (exit 0 = all PROVEN) for the coordinator before install, and a table of what only the run checks at its start with its exit codes ("Before install") |
| NIT-1 `optimizer_continued` not asserted | **fixed**: G1 false; G ≥ 2 true with `optimizer_from_init_checkpoint` null; proven on the real CPU G1–G3 |
| NIT-2 the play check does not prove the compiled evaluator | **fixed** in "What is unverifiable" (the arena runs `--compile off`; `G_collect` exercises the loop's path) |
| NIT-3 disk for K up to 34 | **fixed**: `G_DISK_GENS` 32 → 40 (= `G_CAP`), and the generation-0 copy (0.2 GiB) charged: need 64.4 / 65.9 GiB |
| NIT-4 chain on VFE2's waiter | **stated** under the waiter: exit 9 on an unfinished VFE2 is right because the chain waits for VFE2's waiter |
| R9, R10, R11, R14, R15 (the reviewer's surviving mutants) | **killed** (147 / 147 caught); first differing probe: R9 `valid G 2` on bank `v_G_2_tot`, R10 `valid G 1` on `v_G_1_prevckpt`, R14 `valid G 1` on `v_G_1_tot`, R11 PYI `need-gib, F-shaped, nothing trained`, R15 PYI `vfe2 STOPPED (false resign)`; the FRESH probes `validg g2 total+1` / `g1 prev ckpt` / `g1 total+1` back them up (table under Mutants) |
| (coordinator, during round 2) a dry-run stub refused the live run's GPU gate | **fixed**: the launcher test's stub is argv-neutral (`stub_body.py`); `gate_neutral_check.sh` proves it with the gate's own clauses (see "The stub tools") |
| Codex `4905511850` the apparatus absent | already fixed in `bd8e483b`: the apparatus and evidence are in `docs/experiments/source/2026-12-13-rl-scratch-gumbel-vgr-depth-growth/` (`.txt` suffix) and the table's sha256 values are filled |

## Review round 3 (the review of `4bafb7b8`: MERGE, three NITs) — dispositions

| Finding | Disposition |
|---|---|
| NIT-5 the idle floor 3,000 MiB sits below the gate's banked desktop idle (3,382) | **fixed**: `MEM_IDLE_MAX_MIB` 4,608 (the gate's idle pass level) in the launcher and the rule; every real part plateau is ≥ 6,365 |
| NIT-6 the disk warning is stale | **fixed**: Departures 1 and the title line now state ≈ 373 GiB free against 64.4 / 65.9 GiB; the need figures and the driver's check are unchanged |
| NIT-7 mutants N7, N8, N9, N12 survive | **killed**, each by a new FRESH probe on a hard-linked `happy_ve` copy: N9 `validm m160 not continued` (M160's `optimizer_continued` false → INVALID); N7 `validg g2 continued absent` (the key deleted at G2); N8 `validg g1 continued absent` (deleted at G1); N12 `resume no vfe2 rule` (`run_VFE2next/rule.json` removed → `start` exit 1, INVALID) |

## Record of the session

- Author: this record's agent. The PR is reviewed by a separate, non-author agent. Nothing was merged, installed or
  launched.
- CPU only: the lint-pin venv (CPU torch); `nice -n 19 taskset -c 28,29`. No `nvidia-smi`, no GPU, no process signalled
  that this session did not start. The bank was read and copied from, never written; no script ran from it.
- One harness defect touched the live run. Round 2's first launcher test ran a stub whose argv named
  `scripts/simple_rl_loop.py`, and the live gate refused a real VL2 cell at 15:39 (the cell retried and survived). I
  stopped that job (my own PIDs), made the stub argv-neutral and proved it with the gate's own clauses before any rerun.
- Created outside scratch: the worktree `chess-worktrees/vgr-grow-tool-b89d4007` (detached at b89d4007, extensions
  built), and `chess-worktrees/vgr-cpu-pin-4acb643` (a CPU copy of the loop pin for the hand-off run).

## Verdict on 2026-12-15

**G NOT RESOLVED. Main line NOT RESOLVED. Continue from VH187 at eight blocks.**
At matched registered cost, growing VH151 to twelve blocks gained an estimated 0.30 Elo averaged over depths.
The point estimates differed in sign. Neither depth ruled out zero, and the mean fell short of the strict +5
operating threshold. The experiment leaves smaller benefits and harms open.

The eight-block line gained about 16 Elo at each depth relative to VH151. Each lower limit falls just below zero
and each upper limit exceeds +20. A positive interval for the combined mean cannot establish CONTINUED IMPROVEMENT
under the two co-primary tests. PLATEAU also fails.

### Outside matches

M pools VH184–187, G pools G28–31 and B is VH151. Pilot means over VH187 and G31 on chunks 18–19 were
0.441875 at e2200 and 0.613750 at e2050 for 100 simulations. At 256 they were 0.568750 at e2500, the top
of this ladder. The pilot picked e2200 and e2500 respectively. All deciding scores cleared the registered band.
The 108 validated cells include 12 pilots, 64 late cells and 32 baseline cells. Eight baseline cells came from
VFE2 on chunks 6, 7, 14 and 15 at both depths. All 21,600 games resolved.

The following are raw wins, draws, losses and pooled score over 3,200 games per entry.

| Sims | B | M | G |
| --- | --- | --- | --- |
| 100 | 1202 / 227 / 1771 (0.41109) | 1286 / 203 / 1711 (0.43359) | 1261 / 230 / 1709 (0.43000) |
| 256 | 1552 / 338 / 1310 (0.53781) | 1633 / 316 / 1251 (0.55969) | 1659 / 292 / 1249 (0.56406) |

Each opening contributes both colors. Transform the mean scores to Elo within each of four 400-pair blocks,
difference within the block and average the four differences. The 95% intervals use paired opening effects,
including the covariance across depths in the mean. The halves each keep 200 pairs per block. G − B and
all halves are descriptive.

| Contrast | Sims | Elo [95%] | First half | Second half |
| --- | --- | --- | --- | --- |
| G − M | 100 | -2.49 [-19.54, +14.56] | +2.49 [-21.75, +26.73] | -7.58 [-31.64, +16.49] |
| G − M | 256 | +3.10 [-13.19, +19.38] | +6.76 [-16.41, +29.92] | -0.40 [-23.33, +22.52] |
| G − M | mean | +0.30 [-11.71, +12.31] | +4.62 [-12.29, +21.54] | -3.99 [-21.09, +13.11] |
| M − B | 100 | +16.03 [-0.46, +32.52] | +26.10 [+2.89, +49.30] | +6.02 [-17.45, +29.49] |
| M − B | 256 | +15.38 [-0.59, +31.35] | +9.92 [-13.11, +32.95] | +20.93 [-1.25, +43.11] |
| M − B | mean | +15.71 [+4.03, +27.38] | +18.01 [+1.45, +34.56] | +13.47 [-3.02, +29.97] |
| G − B | 100 | +13.54 [-2.86, +29.94] | +28.59 [+5.52, +51.66] | -1.55 [-24.90, +21.79] |
| G − B | 256 | +18.48 [+1.99, +34.96] | +16.67 [-6.75, +40.09] | +20.52 [-2.78, +43.82] |
| G − B | mean | +16.01 [+4.35, +27.67] | +22.63 [+6.14, +39.12] | +9.48 [-7.06, +26.02] |

The G − M estimates in generation order were −20.68, +9.39, −9.28, +10.61 at 100 and +6.68, −6.65, +26.37,
−14.02 at 256. No block supplies an independent repeat of training. The intervals condition on one seed, one
start, these snapshots and the chosen opponents. They omit snapshot and training-run variability.

### What growth changed

The stage 0 raw-net check scored 189/400, or 0.4725, for G0 against VH151. Pair counts from zero through two
points were 44, 16, 93, 12, 35. The estimate was −19.13 Elo [−51.02, +12.44]. This cleared the gross-failure
floor of 0.375. It gives little precision on initial strength.

| Stage 0 measurement | M | G |
| --- | --- | --- |
| Collection simulations/s | 32,555 | 26,871 |
| Updates/s | 6.128 | 4.909 |
| Collection / training memory, MiB, single readings | 10,217 / 7,326 | 10,301 / 9,182 |
| Registered simulations/s | 35,500 | 29,302 |
| Registered seconds/update | 0.1421 | 0.1774 |

The ratios ρ = 0.8254 and u = 0.8010 set G's cost. The schedule always trained the open line with the least
cumulative registered cost, breaking ties toward M. M used 241.24 registered minutes for 36 generations.
G used 244.47 for 31. G30 was farther away, and another generation at G31's cost would increase the distance.
Thus K = 31. G made 7,970 updates against M's 9,402.

G1 restored 230 optimizer entries at step 43,888 and the zclip state. The trainer step started at zero.
G1 played the grown raw network, restarted the bias-corrected EMA and trained on a single collect. M played
the carried average and used two collects. G2 onward used the usual carried average and two-collect window.
The comparison therefore includes the cost of the growth transition. It cannot isolate an effect of architecture
with all training history held fixed.

### Training and safeguards

All 67 generations passed the registered checks. Both parameter groups ran at 0.0005 with a realized head
multiplier of 0.25 and EMA decay 0.996. The following entries give the generation mean [minimum, maximum].
Played out is the share of triggers. The losses use each generation's own held-out rows.

| Measure | M | G |
| --- | --- | --- |
| Games | 3840 [3840, 3840] | 3840 [3840, 3840] |
| Stored rows | 70187.0 [68347.0, 72371.0] | 70301.4 [69096.0, 72462.0] |
| Rows/game | 18.28 [17.80, 18.85] | 18.31 [17.99, 18.87] |
| Plies after book | 73.66 [71.84, 75.73] | 73.75 [72.33, 75.89] |
| Full-ply share | 0.2482 [0.2463, 0.2496] | 0.2482 [0.2463, 0.2498] |
| Resigned share | 0.6248 [0.6076, 0.6396] | 0.6295 [0.6096, 0.6464] |
| Played out | 0.0999 [0.0872, 0.1100] | 0.1004 [0.0884, 0.1098] |
| Updates | 261.2 [255.0, 267.0] | 257.1 [129.0, 268.0] |
| Window rows | 133464.5 [130173.0, 136561.0] | 131338.8 [65791.0, 136725.0] |
| Policy CE | 1.3951 [1.3329, 1.4555] | 1.4056 [1.3575, 1.4795] |
| Value NLL | 0.7755 [0.7063, 0.9040] | 0.7736 [0.6885, 0.8623] |
| Collect + train minutes | 7.40 [6.92, 8.32] | 8.42 [7.62, 9.25] |
| Registered minutes | 6.70 [6.58, 6.86] | 7.89 [7.41, 8.09] |

False resignations in the played-out sample were 94/9,585 for M (0.98%, Wilson 95% [0.80%, 1.20%])
and 92/8,361 for G (1.10% [0.90%, 1.35%]). Neither cumulative lower bound crossed 2.5%.

The first three rows show G's shorter first window and its recovery to ordinary update counts. The small
difference in mean value loss comes from different positions and gives no independent strength evidence.

| M | CE / NLL | Updates / window rows | Minutes | G | CE / NLL | Updates / window rows | Minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VH152 | 1.4190 / 0.9040 | 262 / 133849 | 7.38 | G1 | 1.4412 / 0.8077 | 129 / 65791 | 7.62 |
| VH153 | 1.4091 / 0.7803 | 261 / 133150 | 7.23 | G2 | 1.3964 / 0.7831 | 260 / 132734 | 8.53 |
| VH154 | 1.4157 / 0.7871 | 260 / 132739 | 7.15 | G3 | 1.3887 / 0.7950 | 263 / 134242 | 8.83 |
| VH155 | 1.4555 / 0.7508 | 263 / 134568 | 7.80 | G4 | 1.4514 / 0.7975 | 265 / 135621 | 8.92 |
| VH156 | 1.4236 / 0.7587 | 267 / 136561 | 8.25 | G5 | 1.4795 / 0.7341 | 268 / 136725 | 8.72 |
| VH157 | 1.3846 / 0.7441 | 264 / 134758 | 8.32 | G6 | 1.3920 / 0.8623 | 263 / 134284 | 9.25 |
| VH158 | 1.4022 / 0.7492 | 259 / 132432 | 7.63 | G7 | 1.3967 / 0.7608 | 258 / 131945 | 8.33 |
| VH159 | 1.4075 / 0.7595 | 264 / 134933 | 7.43 | G8 | 1.3703 / 0.8039 | 259 / 132463 | 8.55 |
| VH160 | 1.4174 / 0.7572 | 265 / 135379 | 7.83 | G9 | 1.4330 / 0.7744 | 260 / 132891 | 8.52 |
| VH161 | 1.3890 / 0.8049 | 266 / 135757 | 7.80 | G10 | 1.4102 / 0.7764 | 260 / 132770 | 8.48 |
| VH162 | 1.3824 / 0.7679 | 266 / 136039 | 7.35 | G11 | 1.4143 / 0.7759 | 259 / 132286 | 8.42 |
| VH163 | 1.4053 / 0.7342 | 258 / 132031 | 7.20 | G12 | 1.3812 / 0.7187 | 261 / 133198 | 8.97 |
| VH164 | 1.4176 / 0.7341 | 255 / 130527 | 7.40 | G13 | 1.4109 / 0.7856 | 263 / 134209 | 8.67 |
| VH165 | 1.3967 / 0.7882 | 257 / 131374 | 7.88 | G14 | 1.4346 / 0.7604 | 263 / 134198 | 8.52 |
| VH166 | 1.3424 / 0.7424 | 256 / 130724 | 7.63 | G15 | 1.4110 / 0.7994 | 262 / 134011 | 8.38 |
| VH167 | 1.4043 / 0.8325 | 255 / 130173 | 7.48 | G16 | 1.3632 / 0.8560 | 261 / 133230 | 8.05 |
| VH168 | 1.3727 / 0.7485 | 257 / 131508 | 7.53 | G17 | 1.4114 / 0.7511 | 260 / 132858 | 8.00 |
| VH169 | 1.4088 / 0.7893 | 259 / 132568 | 7.32 | G18 | 1.4066 / 0.8101 | 259 / 132271 | 8.10 |
| VH170 | 1.3793 / 0.7680 | 258 / 131917 | 6.92 | G19 | 1.3630 / 0.7327 | 259 / 132538 | 8.05 |
| VH171 | 1.3866 / 0.7750 | 260 / 132739 | 7.07 | G20 | 1.4042 / 0.7587 | 261 / 133489 | 8.10 |
| VH172 | 1.4075 / 0.7587 | 260 / 132908 | 7.13 | G21 | 1.3575 / 0.7264 | 261 / 133418 | 8.08 |
| VH173 | 1.3549 / 0.8619 | 258 / 131632 | 7.02 | G22 | 1.3987 / 0.8322 | 261 / 133203 | 8.25 |
| VH174 | 1.4138 / 0.7580 | 261 / 133586 | 7.28 | G23 | 1.3892 / 0.7709 | 264 / 135035 | 8.42 |
| VH175 | 1.3577 / 0.7964 | 265 / 135245 | 7.22 | G24 | 1.4232 / 0.7791 | 267 / 136568 | 8.48 |
| VH176 | 1.3728 / 0.7764 | 263 / 134633 | 7.05 | G25 | 1.3804 / 0.7591 | 265 / 135393 | 9.17 |
| VH177 | 1.3618 / 0.7829 | 263 / 134350 | 7.30 | G26 | 1.3868 / 0.7830 | 262 / 133697 | 8.23 |
| VH178 | 1.4362 / 0.7572 | 265 / 135634 | 7.40 | G27 | 1.3660 / 0.6885 | 259 / 132356 | 8.28 |
| VH179 | 1.3941 / 0.8064 | 267 / 136344 | 7.45 | G28 | 1.4255 / 0.8016 | 258 / 131883 | 8.38 |
| VH180 | 1.3900 / 0.8264 | 265 / 135347 | 7.45 | G29 | 1.4364 / 0.7320 | 259 / 132240 | 8.22 |
| VH181 | 1.3695 / 0.7861 | 265 / 135396 | 7.58 | G30 | 1.4038 / 0.6961 | 260 / 132811 | 8.38 |
| VH182 | 1.3966 / 0.7063 | 265 / 135566 | 7.33 | G31 | 1.4469 / 0.7691 | 261 / 133146 | 8.15 |
| VH183 | 1.3610 / 0.7858 | 262 / 133773 | 7.12 | — | — | — | — |
| VH184 | 1.3329 / 0.7878 | 257 / 131303 | 7.13 | — | — | — | — |
| VH185 | 1.3968 / 0.7404 | 256 / 130675 | 7.03 | — | — | — | — |
| VH186 | 1.4241 / 0.7392 | 259 / 132317 | 7.13 | — | — | — | — |
| VH187 | 1.4347 / 0.7719 | 259 / 132287 | 7.05 | — | — | — | — |

### Time and cost

The driver ran from 08:03:14 EST on December 14 to 01:24:51 on December 15. Wall spans run through the start
of the next stage and include checks and interruptions. The GPU-hour column follows the registered log convention
from the last start of each successful job to its exit or cell completion. It includes internal gate waits.
No counter measured active GPU cycles.

| Stage | Wall hours | GPU-hours by job span |
| --- | ---: | ---: |
| Readiness and CPU growth | 0.066 | 0 |
| Stage 0 play and benchmarks | 0.226 | 0.224 |
| Interleaved schedule through first pilot | 9.624 | 4.843 M + 4.698 G |
| Pilot and rung selection | 0.514 | 0.374 |
| Decisions, baseline and final checks | 6.930 | 3.097 late + 1.029 baseline |
| **Total** | **17.360** | **14.266** |

Five driver attempts returned 8 at the GPU gate. The sixth finished successfully. The two starts of
e2200 VH185 at 100 simulations on chunk 11 were 6,311 seconds apart. That gap includes stopped time.
The earlier partial had only a log. The successful attempt included 17 gate retries for that cell.
The admitted games use only complete cells. No baseline replay time was charged for the eight reused cells.

The line timelines give 266.30 minutes for M and 261.05 for G. Per hour on this registered denominator,
M − B was +3.61 and +3.47 Elo at 100 and 256, G − B was +3.11 and +4.25. Those ratios summarize endpoint
gains over the run and cannot predict the next hour.

Active collection plus trainer wall gives 210.26 minutes for M and 227.06 for G. On this narrower measure
G received 8.0% more compute time. Collection took about 88% of both totals. The mean 200-game late cell took
97.4 seconds for M and 105.2 for G at 100 simulations, 179.2 and 195.1 seconds at 256. Game lengths and host
load also affect those timings. Any further depth experiment should price both data generation and match play.

### Audit trail

The bank holds `analysis_vgr_verdict_20261215`. Its standalone recount reads the game results by color, pairs
openings, checks checkpoint digests and opponent settings, reconstructs the schedule, counts the played-out
errors and recomputes the contrasts and both decisions. It checks the registered seal after computation.
The directory includes per-generation statistics, all 67 validation lines, timing extracts, input hashes
and a SHA256SUMS manifest. The rule digest begins `22ca9b9c4157`. A separate covariance calculation from
the game rows reproduced all full and half estimates and their block standard errors to within 1e-10.
The analysis manifest SHA256 is `555209e18e375e2317b200db77abaea1d9b696648085f175adf2e4fa4de0dd53`.
