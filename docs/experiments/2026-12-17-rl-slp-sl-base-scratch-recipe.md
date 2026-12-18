# 2026-12-17 · SLP · Does the scratch loop's recipe improve the SL base?

**[Verdict on 2026-12-18](#verdict-on-2026-12-18): DROP.** Generation 8 against the SL base at 256 simulations:
−30.30 [−40.86, −19.81] over 2,000 games. The registration follows unchanged.

**Registration, before any GPU work.** Nothing is launched by this record. A coordinator who did not write it reviews,
merges and launches it.

## Question

Every earlier RL run from the SL base collected at `c_scale` 0.1 and gained little that survives depth: fast-volume
G1 was +19.2 over the SL base at 64 simulations but +1.5 [−5.6, +8.6] at 256
([G1 at 256](2026-12-04-g1-depth-256.md)), and later generations did not stack. The scratch loop found a recipe that
keeps improving a small net from random weights over hundreds of generations (`c_scale` 1.0, 100/16 simulations,
outcome value target, EMA play, half-rate value head; [VLW](2026-12-17-rl-scratch-vlw-value-loss-weight.md) for its
current form). **Does that recipe, started from the SL base and run for 8 generations, make the SL base stronger at
256 simulations?** It tests whether the recipe transfers, not which part of it matters.

- **Control:** the SL base itself (`sl_base.pt`, sha256 `a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0`,
  embed 512, 16 layers, 61,444,448 unique parameters; read from the file).
- **Treatment:** generation 8's EMA net of one line (SLP), 8 generations of 3,840 games.

## Deciding yardstick and rule

Generation 8's EMA net (`loop/gen_0008/train/model_avg.pt`) against the SL base, run by the launcher as:

```sh
python scripts/arena_standard.py --mode matched_sims --sims 256 --search-shape training --no-gumbel-noise \
  --compile off --openings-fen <run>/openings/final.txt --games 2000 --max-plies 600 --on-max-plies draw \
  --draw-rule threefold --syzygy <production pair> --max-concurrent-games 128 --eval-max-batch 4096 --device cuda \
  --seed 2026121703 --candidate <run>/loop/gen_0008/train/model_avg.pt --reference <sl_base.pt> \
  --games-out ... --pgn-out ... --out <run>/matches/final256/results.jsonl
```

2,000 games: 1,000 openings, each played with both colours. Both seats search with the training shape, which on main
resolves to `c_scale` 0.1, topk 16, `c_visit` 50, linear root, temperature 0.1, no root noise: the settings of the
G1 depth-256 read, so its +1.5 is comparable (checked in-process on main: the resolved shape equals that read's
recorded `search_candidate`; four PUCT knobs are now also printed and are inert under `full_tree`). The openings are
a seeded random sample of the EVAL split (`eval.jsonl`, 4,000 lines grouped by first move), never its first rows:
`scripts/slp_checks.py openings` permutes the lines with seed 2026121702 and writes `final.txt` (first 1,000),
`report64.txt` (the first 400 of those) and `early.txt` (the next 400, disjoint). The interval is the arena's own
pair-based (pentanomial) normal interval, `elo_ci95` in `results.jsonl`; `slp_checks.py final` checks that the row is
this match (games, both digests, openings digest, sims, rule, cap, `c_scale` 0.1, Syzygy, not truncated, and at
most 1 % of games at the 600-ply cap, which the rule scores as draws, as the scratch records allow) before reading it.

- **WORKS:** point estimate ≥ +20 and lower 95 % bound > 0.
- **DROP:** upper 95 % bound < +20.
- **UNCLEAR:** otherwise. The registered next step is 8 more generations of the same line (a new record).

Reported, deciding nothing: the same match at 64 simulations on `report64.txt` (800 games), per-generation held-out
WDL NLL (raw and EMA, from the train manifests), and the cumulative false-resign rate. A binned calibration is not
computed (no cheap path for this net; the scratch line's calibration job is s256x8-specific).

## Recipe

One line, generations 1–8, run by `scripts/simple_rl_loop.py run` itself (its own GPU gate, `STOP`/`PAUSE`
markers and resume; no supervisor), **one generation per call** (`--generations 1`, then 2, …, 8). The loop trains
in its driver process and keeps that process's CUDA memory afterwards, so in a single call the collects of
generations 2–8 would start beside the training reserve of a 61M-parameter net, which the bench cannot see. One
call per generation starts every collect in a fresh driver, as the bench did. Nothing else changes: `generations` is
exempt from the pinned `run_config.json`, and the optimizer (`model.pt`), the EMA state
(`weight_average_state.pt`), the replay window and the opening cursor are all read from the previous generation's
sealed files, never from the driver's memory (checked in the rehearsal below). The flags are `scripts/slp_checks.py loop_flags` — the single list the launcher
and the CPU rehearsal both use.

**Collect: the scratch line's** (`run_VLRQ/loop/run_config.json` settings plus the heads-only forward):
`--sims 100 --fast-sims 16 --full-prob 0.25 --topk 16 --c-visit 50 --c-scale 1.0 --policy-temp 1.0
--no-tree-reuse --temp-start 0 --temp-floor 0 --root-noise 1.0 --root-noise-after 1.0 --repetition-draw
in_tree_twofold --draw-rule threefold --max-plies 450 --resign-threshold -0.9 --resign-playthrough 0.1
--search-heads-only --eval-chunk-rows 512 --sf-nodes 1`, 3,840 games per generation, the same openings split
(`rl-run1-pilot/openings`) and the production Syzygy pair. Seed 2026121701. The collect shape is benched (below).

**Training**, every value realised on this net in the CPU rehearsal (below):

| Flag | What it does on this net (from the code) |
|---|---|
| `--optimizer aurora --optimizer-hparams-source init-checkpoint` | Builds the Trainer's Aurora split (group 0: the Aurora matrix group, the checkpoint's own `mlp_out` scope: each block's attention output projection and both FFN weight matrices, 48 tensors; groups 1–3: AdamW, which hold everything else — the q/k/v projections, Smolgen, embeddings, biases, norms and all heads) and fills every unset Aurora knob from the SL base's saved groups: pp iterations 3, pp beta 0.25, polar steps 8, polar_express, fp16, matrix/aux weight decay 1e-4, and the matrix-LR multiplier as the ratio of the saved matrix and aux rates, 20. |
| `--lr 9e-6 --lr-schedule flat --warmup-steps 0` | AdamW groups at 9e-6; Aurora matrix group at 9e-6 × 20 = 1.8e-4. Flat (floor = peak). The SL base ended at 3e-6 / 6e-5, so this is its rate × 3. The [LR re-raise](2026-11-29-rl-lr-reraise-banked-union.md) read +5.7 with a cosine from this peak down to 3e-6 and −9 from 3e-5; G1 also ran 9e-6 → 3e-6. No earlier run held 9e-6 flat, so SLP trains at a higher average rate than either. |
| `--optimizer-state continue --init-optimizer-state fresh` | Generation 1 starts fresh moments (as G1 did on this net); later generations continue the previous phase's optimizer, so the warm restart happens once. |
| `--grad-clip zclip` | The Trainer's adaptive z-score clip, fresh at generation 1 (25-step warmup), carried after. |
| `--value-head-lr-mult 0.5` | A step hook scales every applied update of the `value_wdl` parameters (token projection and MLP, 6 tensors) to 0.5 × what the optimizer computed, whichever group holds them. On this net all six head tensors sit in the AdamW groups 2–3 (none in the Aurora group), so the head trains at 0.5 × 9e-6 = 4.5e-6. |
| `--w-wdl` 0.25 or 0.1 | Scales the value loss. Under both branches it mostly changes the trunk's mix of value and policy gradient, not the head's step: AdamW normalises each parameter's step by its own gradient scale, and the Aurora update is orthogonalised (scale-invariant). The head's step is set by the multiplier above. |
| `--value-game-weighting sqrt` | Weights each game's value rows by n^−½, normalised to mean 1 over the phase's value rows; the policy term, sampling and optimizer are untouched. |
| `--weight-average ema --weight-average-decay 0.996` | Per-update EMA (horizon ≈ 250 updates, about one generation), carried across generations, bias-corrected from zero. The EMA (`model_avg.pt`) plays the next collect and every match; the raw `model.pt` trains. |
| `--presentations 2 --batch-size 512` | Each generation's rows are presented once in its own phase and once in the next (window g−1, g); about 250–300 updates per phase. |
| outcome value target | `--value-outcome-weight 1 --value-search-weight 0`; policy target = the stored search target (`--train-target-temp 1.0`, no prior mix, no KL, no SL mix); mirror `no_castling_rights`; 5 % of games held out. |

**`w_wdl` is one variable, decided before launch by [VLW](2026-12-17-rl-scratch-vlw-value-loss-weight.md)** (`w_wdl`
0.1 against 0.25 on the scratch main line; VLC, which this record first cited, was stopped without a verdict). SLP
uses **0.1 only if VLW's decision, as `scripts/vlw_h2h.py` prints it, is winner `W` with status `resolved`**. In every
other case — winner `M`, status `chosen, not resolved`, `UNREAD`, `W stopped`, or VLW not read yet at launch — SLP uses
0.25. The launcher requires `SLP_W_WDL` (0.25 or 0.1), records it
at the first launch and refuses a resume with the other value; `run_config.json` pins it as well.

**Collect shape.** VRAM for this net at 100 simulations is unmeasured (20.2 GiB at 64 simulations with 3 × 128; about
26 GiB usable beside the desktop). Before generation 1 the launcher runs one short collect per shape — 3 × 128,
4 × 96, 4 × 128, each 2 × processes × concurrency games, after a fresh GPU gate — sampling card memory every 2 s.
A shape that runs out of memory (torch's out-of-memory error, or the collect's own memory check refusing it) is a
result and is not run again; a shape that fails for any other reason (a kill, a crash) stops the launcher with that
code, and the next launch moves it aside and runs it again.
**Rule (`slp_checks.choose_shape`):** among shapes that finished with a measured peak ≤ 29,000 MiB of card memory
(desktop included; the card has 32,607), take the highest games/h; within 3 % of it, the fewest processes. If none
fits, 2 × 128 is benched and taken if it fits; otherwise the launcher stops with **exit 78**. Bench rows are not trained on.

## Early stop after generation 3

Generation 3's EMA net against the SL base, 800 games (`early.txt`, 400 openings), 64 simulations, otherwise the
final match's settings. `slp_checks.py early` **stops the run** if any of these holds, else it continues unattended:

1. the match's upper 95 % bound < 0;
2. the cumulative played-out false-resign rate over generations 1–3 (games played out after a resign trigger that the
   resigning side did not lose; collect manifests) has a Wilson 95 % lower bound > 2.5 %;
3. **held-out value loss rose clearly**: in a generation's own phase, the raw net's held-out WDL NLL after training
   minus before it (the previous raw net — the SL base at generation 1 — on the same held-out games) exceeds
   **+0.05 nats in any one** of generations 1–3, or **+0.02 nats in at least two**. (The scratch line's steady state
   is about +0.005.)

## CPU rehearsal (what was proved, and how)

`CUDA_VISIBLE_DEVICES= PYTHONPATH=. python scripts/slp_rehearsal.py --out <new dir> --sl-base ... --openings-dir ...
--syzygy ... --sf-path ...` (CPU only; it refuses a visible GPU; about 70 minutes on six cores) calls `scripts.simple_rl_loop.main` in its own
process with `slp_checks.loop_flags` and the real SL base, for **two generations of 8 games**. Only device (cpu),
games (8), collect shape (1 × 8), batch size (16) and held-out share (0.3, so held-out metrics run) differ from the
launch; every other flag is the launch's, including 100/16 simulations and the 450-ply cap. It then reads each
setting from its consumer — the train manifests (written from the live trainer, optimizer and hooks), the collect
manifests (each collect process reports whether the model it evaluated is heads-only, read off the model), and the
`GumbelConfig` the collect builds from the pinned settings. Result (`{"loop_rc": 0, "failed": []}`), per generation:

| Setting | Realised (generation 1; generation 2 the same unless noted) |
|---|---|
| optimizer | `AuroraWithAuxAdam`; built split equals the SL base's (group sizes 48 / 0 / 142 / 289, names equal) |
| rates | group lr [1.8e-4, 9e-6, 9e-6, 9e-6]; matrix/aux ratio 20.0; flat (floor = peak = 9e-6, warmup 0) |
| Aurora knobs | pp iterations 3, pp beta 0.25, polar steps 8, polar_express, fp16 (from the SL base) |
| value-head multiplier | 6 `value_wdl` tensors (1,114,755 values) in groups [2, 3]; effective lr 4.5e-6; realised step ratio 0.50000 (7 and 9 steps) |
| `w_wdl` | `realised_w_wdl` 0.25 (read from the trainer's loss arguments) |
| sqrt weighting | scheme sqrt, exponent 0.5, mean weight 1.0000, range [0.74, 1.52] (generation 2: [0.71, 1.69]) |
| EMA | decay 0.996; generation 1 `zero_bias_corrected`, generation 2 `carried_state` (16 updates in all); generation 2's collect played generation 1's `model_avg.pt` (digest equal) |
| optimizer state | generation 1 fresh, generation 2 continued |
| zclip | mode zclip (warming up at these step counts) |
| heads-only collect | `search_heads_only_realised` true in both collects |
| collect search | `GumbelConfig`: c_scale 1.0, c_visit 50, topk 16, 100 / 16 simulations, full share 0.25, tree reuse off, in_tree_twofold, root noise 1.0 / 1.0, temperature 0; resign −0.9, playthrough 0.1 |

**One generation per call loses nothing.** The rehearsal was repeated with `--one-generation-per-call` (two loop
calls, `--generations 1` then `--generations 2`, as the launcher drives it). Both generations' EMA nets are
byte-identical to the one-call run's (sha256 `8bda46f6…` and `9a9fb971…`; generation 2 `carried_state`, 16 updates in
all), so the collect, the optimizer continuation, the EMA carry and the replay window all come from the sealed files.
The two calls ran in one process; the launcher's separate driver processes have even less shared state.

The check was mutated against the rehearsal's own manifests: expecting `w_wdl` 0.1 flags both generations;
setting the matrix rate to the aux rate, the realised head ratio to 1.0, the EMA decay to 0.99 and a collect's
heads-only record to false flags exactly those four checks.

**Nothing registered failed to take effect.** Two things the rehearsal does not cover: CUDA (bf16 autocast, CUDA
graphs, the collect shape — the bench covers memory and speed) and the arena (a separate CPU smoke played the EMA
file against the SL base through `scripts/arena_standard.py` with this record's match flags at 2 simulations;
4 games, 2 openings, all drawn: the results row recorded `c_scale` 0.1 and topk 16 in both seats, threefold, 600 plies scored as a draw, Syzygy, and the EMA file's digest as the candidate, and `slp_checks.match_result` accepted every field except the interval, which a zero-variance 4-game run does not have — the smoke found that an unavailable interval crashed the reader instead of refusing it, now fixed and tested).

A first look at the data, 16 games only: at c_scale 1.0 the SL base's search targets had entropy 0.30 against a
prior entropy of 1.22 (KL target‖prior 1.06 nats, top-1 agreement 0.59). The scratch line at Q247 reads 0.18 / 1.27
(KL 1.14, top-1 0.56), so the SL base enters about where the scratch net now sits; G1c's pilot collect (c_scale 0.1,
64 simulations) read 0.77 / 1.19 (KL 0.32).

## Launch

ROOT is a clean detached worktree at this PR's merge commit, with the native modules built for the GPU interpreter
(CPython 3.10, the scratch line's) and for the CPU interpreter (3.13, the rehearsal's):
`"$PY" setup.py build_ext --inplace` with each. Then, with nothing else on the GPU:

```sh
cd "$ROOT"
SLP_ROOT="$ROOT" SLP_PIN=<merge commit> SLP_RUN=~/chess-artifacts/operations/SLP-<date> SLP_GPU_PY=<cuda python> \
SLP_W_WDL=<0.25 or 0.1, by the rule above> SLP_SL_BASE=~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt \
SLP_OPENINGS=~/chess-artifacts/operations/rl-run1-pilot/openings SLP_SYZYGY=<production pair> SLP_SF=<stockfish> \
setsid nohup bash scripts/slp_launch.sh > <run>.launch.log 2>&1 &
```

The launcher refuses before writing anything if ROOT is not clean at the pin, the SL base digest differs, the native
modules do not import, `SLP_RUN` is not absolute, or `SLP_W_WDL` is not one of the two values. Every step is
skipped when its output is complete, so **resume = run the same command again.** Every GPU step (each bench
collect, each generation, each match) first passes a fresh GPU gate with the card visible
(`scripts/gpu_gate.sh --tool slp_launch`), and its child inherits that pass; a refusal exits 8 before any GPU work
(relaunch when the card is free). `slp_launch.sh` is a listed GPU entry point, so other gates see it while it runs.
Card memory is sampled every 2 s into `<run>/mem/gen_NNNN.txt` during each generation.

- **Stop:** `touch <run>/loop/STOP` (the loop stops at its next stage boundary; the launcher before its next step,
  exit 75). Remove it and relaunch to continue.
- **Pause:** `touch <run>/loop/PAUSE`. A collect or match in progress holds in place with its memory held. Training
  is not paused: at the next stage boundary the loop exits (code 4) and frees the card, and the launcher waits,
  polling every 30 s, and continues by itself once the file is removed — no relaunch. STOP still stops while paused.
- A match that did not finish is moved to `matches/aborted_<time>_<label>` and replayed from its first game.
- Exit 3: the registered early stop (`early.json`). Exit 78: no bench shape fits. Exit 4: the loop stopped on STOP.
  Exit 0: `verdict.json` holds the verdict (written only when the readout succeeds).

## Budget, disk and recovery

- **GPU time (estimate):** collect about 8,000 games/h (from G1's 23,000 games/h on this net at about 12 network
  evaluations per ply with tree reuse, against about 37 here without reuse, on games shortened by resign), so about
  30 min per generation plus about 3 min of training (3.4 updates/s in G1c): **about 4.5 h** for 8 generations; bench
  about 25 min; early match about 12 min; final 256-simulation match about 1.7 h (G1's read ran 1,200 games/h at 256);
  64-simulation report about 12 min. **About 7 GPU hours, 10 h of wall time.** The bench's measured games/h replaces
  the collect estimate; at half the estimate the run takes about 12 GPU hours.
- **Disk:** about 1.6 GB per generation (raw trainer checkpoint with Aurora state about 0.66 GB, EMA 0.25 GB, EMA
  state 0.49 GB in float64, rows about 0.2 GB), so about 14 GB in all with generation 0's copy and the matches. At 17:20 on 2026-12-17 the file system had
  117 GB free; VLW projects 14.4 GiB of its own, so both fit with room to spare. The launcher refuses any step with less than **30 GiB** free on the run's file system. Bench copies of the SL base are
  removed after their digest is checked.
- **Recovery:** nothing here touches the live run, the scratch bank or the SL base (read only). Every output is in
  `SLP_RUN`; deleting it undoes the run. Generation 0 is a copy of the SL base, sealed by its digest.

## Confounds (stated plainly)

- **Many settings change at once, on purpose.** Search (`c_scale` 1.0 vs 0.1, 100/16 simulations, no tree reuse,
  temperature 0), value target (outcome only), resign, EMA play, the value-head multiplier, sqrt weighting, the rate
  and the heads-only forward all differ from every earlier SL-base run. A WORKS says the recipe transfers; it does
  not say which part did it, and a DROP does not say which part failed.
- **Outcome-only value training has not helped this net before.** In the
  [RL run 1 pilot](2026-11-21-rl-run1-pilot-results.md) training the value head on selfplay targets read −20.0
  [−36.8, −3.3] (S) and −10.0 [−23.2, +3.2] (Zq) against the base, and in
  [value follow-up step 2](2026-11-27-rl-value-followup-after-deep-fast.md) the outcome-only value target read
  +0.74 [−3.78, +5.26] against its control at 64 simulations (not resolved). The scratch arms' "value head memorises
  games" was found on a far smaller net. SLP's half-rate head, sqrt weighting and EMA were not part of those runs;
  the early stop's held-out value rule is the guard.
- **Near one-hot targets could erode a strong policy.** At 100 simulations and `c_scale` 1.0 the completed-Q target
  is much sharper than the SL base's prior; on a random-init net that is the point, on a strong net it may push the
  policy toward its own short-search choices. The 64-simulation report and the held-out NLL table bear on this; the
  deciding match does not separate it.
- **Warm optimizer restart.** Generation 1 starts fresh Aurora/AdamW moments and a fresh clip on a trained net at
  three times the rate the SL base ended at. G1 did the same and gained at 64 simulations; this is still a jump.
- The matches use the SL base's usual search (`c_scale` 0.1), not the one the net was trained with; the collect search
  and the match search differ by design, as in every SL-base read.
- One line, one seed: training-seed variance is outside the interval.

## Verdict on 2026-12-18

**DROP.** Generation 8's EMA net against the SL base at 256 simulations read **−30.30 Elo [−40.86, −19.81]** over
2,000 games. The rule is "DROP: upper 95 % bound < +20"; the upper bound is −19.81. The whole interval is also below
zero: at 256 simulations the trained net is weaker than the SL base it started from. This is the pre-committed
rule's verdict on this recipe, run and horizon, and nothing more.

| Match (candidate vs SL base) | Sims | Games | W / D / L | Pentanomial LL / LD / DD+WL / WD / WW | Score | Elo [95 %] |
|---|---:|---:|---|---|---:|---:|
| Early check, generation 3 EMA (`early.txt`) | 64 | 800 | 246 / 302 / 252 | 29 / 94 / 165 / 78 / 34 | 0.4963 | −2.61 [−20.18, +14.95] |
| **Final, generation 8 EMA (`final.txt`), deciding** | **256** | **2,000** | **410 / 1,006 / 584** | **78 / 294 / 396 / 188 / 44** | **0.4565** | **−30.30 [−40.86, −19.81]** |
| Report, generation 8 EMA (`report64.txt`), decides nothing | 64 | 800 | 239 / 331 / 230 | 21 / 105 / 151 / 90 / 33 | 0.5056 | +3.91 [−13.37, +21.21] |

- **Early check: CONTINUE**, no stop reason. Match upper bound +14.95 (stop below 0); played-out false resignations
  over generations 1–3 were 14 of 796, Wilson 95 % 1.05 %–2.93 % (stop if the lower bound is above 2.5 %); the raw
  net's held-out value NLL fell in each of generations 1–3 (stop on a clear rise).
- **False resignations over the run:** 21 of 2,075 played-out games, Wilson 95 % 0.66 %–1.54 %.
- **Recount.** Written for this verdict without the launcher's reader: every pair was rebuilt from the per-game rows
  and again from the PGN tags (the candidate identified by player name), for all three matches. Games, pairs,
  W/D/L, pentanomial, score, Elo and interval agree with `results.jsonl`, `early.json` and `verdict.json` in every
  digit. Resignation counts were recounted from each generation's `games.jsonl` and agree with the collect
  manifests.

### Match settings, as the result rows and PGN tags record them

Both seats in all three matches: training shape with `c_scale` **0.1**, topk 16, `c_visit` 50, cold tree,
`repetition_draw` `any_twofold`, temperature 0.1, no root noise; threefold draw rule; 600-ply cap scored as a draw
(no game reached it; the longest ran 367 plies); the production Syzygy pair, 6 pieces; seed 2026121703; pin
`87f3593fe`. Every PGN game carries `c_scale=0.1` for White and for Black. Candidate digests equal the train
manifests' `model_avg` digests (generation 3 `318d7506…`, generation 8 `9f29a6ba…`); the reference is the SL base
(`a39f900c…`); each openings file's digest equals the row's. Not truncated, no resumed pair, game log agrees.
`report64.txt` is the first 400 openings of `final.txt`, as registered, so the two generation-8 matches share
openings; `early.txt` is disjoint.

### Per-generation health

Each generation: 3,840 games, no game at the 450-ply cap, launcher exit 0. Held-out sets are 5 % of that
generation's own games (3,414–4,201 rows), so NLL levels are not comparable across generations; only before → after
within a row is. "Before" is the previous raw net (the SL base at generation 1) on the same held-out rows.

| Gen | Rows | Draw rate | Resigned | Played out / wrong | Updates | Held-out value NLL before → after (EMA) | Train policy loss | Held-out policy CE before → after | Wall min |
|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| 1 | 71,628 | 21.6 % | 2,286 | 281 / 4 | 133 | 0.866 → 0.678 (0.686) | 1.209 | 1.361 → 1.232 | 20.7 |
| 2 | 72,762 | 19.7 % | 2,407 | 257 / 4 | 268 | 0.805 → 0.802 (0.802) | 1.111 | 1.115 → 1.092 | 21.6 |
| 3 | 73,484 | 20.8 % | 2,343 | 258 / 6 | 272 | 0.693 → 0.691 (0.685) | 1.081 | 1.151 → 1.142 | 21.7 |
| 4 | 74,440 | 20.1 % | 2,354 | 250 / 2 | 275 | 0.765 → 0.760 (0.759) | 1.090 | 1.144 → 1.140 | 21.9 |
| 5 | 74,323 | 20.8 % | 2,337 | 249 / 2 | 276 | 0.736 → 0.738 (0.737) | 1.097 | 1.110 → 1.104 | 22.1 |
| 6 | 73,475 | 19.6 % | 2,367 | 246 / 3 | 275 | 0.728 → 0.727 (0.725) | 1.093 | 1.136 → 1.130 | 21.6 |
| 7 | 74,536 | 20.1 % | 2,346 | 276 / 0 | 275 | 0.714 → 0.715 (0.713) | 1.089 | 1.165 → 1.162 | 21.8 |
| 8 | 74,204 | 21.6 % | 2,314 | 258 / 0 | 276 | 0.778 → 0.775 (0.774) | 1.088 | 1.121 → 1.115 | 22.1 |
| All | 588,852 | | 18,754 | 2,075 / 21 | 2,050 | | | | 21.7 mean |

Wall time is the launcher's gate pass to the generation's exit (collect 1,146–1,194 s, training 53–83 s). The
collect's search statistics barely moved after generation 1: KL(target‖prior) 1.02, then 0.91–0.93; target entropy
0.28, then 0.23–0.24; top-1 agreement of prior and target 0.59, then 0.61. These are fit measures and do not
establish strength.

### Realised settings (read from the collect and train manifests of all 8 generations)

- **Collect:** `c_scale` 1.0, `c_visit` 50, topk 16, 100 / 16 simulations with full share 0.25 (only 100-simulation
  rows are stored), no tree reuse, `in_tree_twofold`, root noise 1.0 / 1.0, temperature 0, resign −0.9 with
  play-through 0.1, heads-only forward realised in all three processes of every generation, 3 × 128. Generation 1
  played the SL base copy; generation g > 1 played generation g − 1's `model_avg.pt`.
- **Training:** `AuroraWithAuxAdam`, split equal to the SL base's (48 / 0 / 142 / 289); group rates 1.8e-4 / 9e-6 /
  9e-6 / 9e-6, flat; zclip; fresh optimizer state at generation 1, continued after. `realised_w_wdl` 0.25. Value-head
  multiplier 0.5 on 6 tensors, realised step ratio 0.50000, effective head rate 4.5e-6. Sqrt game weighting, mean
  weight 1.0000. Outcome-only value target (search share 0), policy target temperature 1.0, mirror rule
  `no_castling_rights`. EMA 0.996, bias-corrected from zero at generation 1 and carried after. Window g − 1, g.
- **`w_wdl` 0.25** by the record's rule: at launch the VLW decision read winner `M`, status `chosen, not resolved`.

### Validity and deviations from the plan

- Pin `87f3593fe` (clean in every manifest). Launched 2026-12-17 19:38; launcher exit 0 at 2026-12-18 00:39, one
  launch, no resume. 14 GPU-gate passes (3 bench, 8 generations, 3 matches), no refusal; no `STOP` or `PAUSE`; no paused second in any collect or match.
- **Bench:** all three shapes finished without running out of memory: 3 × 128 at 11,821 games/h (peak 9,782 MiB),
  4 × 96 at 12,183 (11,701 MiB), 4 × 128 at 11,884 (12,400 MiB). The rule took 3 × 128: within 3 % of the fastest,
  fewest processes.
- **Faster than budgeted, not a change of plan:** collects ran at about 11,600–12,100 games/h against the 8,000
  estimated, and the whole run took 5.0 h of wall time against about 10 h.
- **Generation 1 trained 133 updates**, not the "about 250–300 per phase" of the recipe table: its window holds
  only its own rows. Generations 2–8 trained 268–276. This is the registered two-presentation schedule, stated here
  because the table's figure does not cover generation 1.
- **Card memory peaked at 21,891–22,192 MiB in every generation** (desktop included), in the last samples, at the
  training stage; the collect stage stayed at or below 9,563 MiB, as benched. The bench measured collects only, as
  the record says; the peak stayed under the 29,000 MiB ceiling.
- The match lines in `timeline.txt` quote early rolling lines of the match logs (for example "Elo: -116.6"), not
  results. The results are the rows above.
- Nothing else in the logs departs from the record.

### Reading (interpretation, not part of the verdict)

The generation-8 net is not resolved from the SL base at 64 simulations (+3.91 [−13.37, +21.21]; the interval
holds both zero and the rule's +20) and resolved weaker at
256 (−30.30 [−40.86, −19.81]); the two intervals do not overlap, on shared openings, though this difference is not
a registered contrast. Lower at 256 than at 64 is also what the one-generation fast-volume run from the SL base
showed: G1 read +19.22 [+14.84, +23.59] at 64 simulations
([G1 verdict](2026-12-03-rl-fast-volume-g1-verdict.md), 12,800 games) and +1.48 [−5.63, +8.58] at 256
([G1 at 256](2026-12-04-g1-depth-256.md), 4,000 games; that record notes its two reads also differ in draw rule and
opening slice). The levels differ: G1 gained at 64 and was
not resolved at 256; SLP is not resolved at 64 and loses at 256.

No cause is established. Candidate explanations, all **untested**:

- 100-simulation self-play targets may be a weaker teacher than the deep-Stockfish labels the SL base was trained
  on.
- The value head may be moving toward the outcomes of its own games: generation 1's held-out value NLL fell 0.189
  in one generation (0.866 → 0.678), and later generations moved it by at most 0.0053.
- Collection and evaluation search differ. Every match here used `c_scale` 0.1 in both seats, for both nets, as
  registered; self-play used `c_scale` 1.0 (and `in_tree_twofold` against the matches' `any_twofold`). The net was
  not evaluated under the search it was trained with.

### Next step

The record registers a next step only for UNCLEAR ("8 more generations of the same line (a new record)"). **It
registers none for DROP**, and this verdict adds none. By the record's own Confounds, "a DROP does not say which
part failed".

### Limits

- One line, one seed: training-seed variance is outside the interval.
- 8 generations, 30,720 games, 2,050 updates. The verdict is conditional on this horizon and on the flat 9e-6 rate.
- Evaluated only against the SL base, its own starting point, under the SL base's usual search. No outside engine.
- Many settings changed at once by design; the result does not separate them.
- Held-out sets are about 190 games each; held-out NLL and policy CE are fit measures.

Evidence: `operations/SLP-20261217/` (`timeline.txt`, `early.json`, `verdict.json`, `shape.json`, `bench/`, `mem/`,
`loop/gen_0001`…`gen_0008` collect and train manifests, `matches/early64`, `matches/final256`, `matches/report64`
with per-game rows and PGNs) and `operations/SLP-20261217-job/` (pin, launch command and log, exit code).
