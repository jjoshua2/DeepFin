# RL: does fast-volume G1's gain over the SL base hold against an independent reference (BT4 at node odds)? (registered 2026-12-03, not launched)

Registration only. Nothing has run on the GPU; the coordinator holds GPU custody and launches after review.
Bank: `~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/` (`BK/` below): `README.md`, `launch_bt4.sh`,
`SHA256SUMS`. Code: `scripts/bt4_node_odds_match.py` (one chunk of games) and `scripts/bt4_node_odds_readout.py`
(the deciding readout), added by the PR that adds this record; the launcher runs them from a detached worktree at
the commit named by its `PIN`.

## Why

Fast-volume G1 beat the SL base by **+19.22 [+14.84, +23.59]** Elo at 64 sims over 12,800 games
([G1 verdict](2026-12-03-rl-fast-volume-g1-verdict.md)). That is a self-play ruler: both seats are our nets, searching
with our search. On this project a self-search ruler has inverted against independent references before (the 11-20
ruler work: BT4 / Ceres / SF columns that ordered nets one way while 64-sim play ordered them the other). The owner's
stated yardstick for that question is strength against BT4 at node odds, "an independent benchmark to make sure we
gain elo against it and not only in selfplay", measured once at milestones. G1 is the first generation past +15: a
milestone.

## Question and hypothesis

**Question:** does G1's gain over the SL base hold when both play an independent opponent?

**Hypothesis (H1):** G1 scores better against BT4 than the SL base does, at the same node-odds point, the same
openings and seeds, both colours. **Null:** the +19.2 is specific to the self-play ruler.

Prior expectation, stated before any game: if the gain transferred one for one, the contrast would be about
+19 Elo. Transfer to a different opponent is usually partial, so a true contrast of roughly +5 to +15 is the
expectation; a negative point estimate would be a surprise.

## Prior work checked (do not re-run)

- Evidence log Table 1, rows dated 11-21 "BT4 node odds, 64 sims" and "256 sims": the only banked BT4 match ladder.
  Bank `RC/bt4-node-odds/` (`RC` = `~/chess-artifacts/operations/rl-claude-20261119`), sealed PREREG, readout
  `readout.json` [`1a5baf1b`].
  - Tool: the bank script `node_odds_match.py` (our side through the arena's matched-sims search; lc0 at `go nodes N`
    with `ucinewgame` before every move, Threads 1, NNCacheSize 0), run from main `6c72b821b` with the live `.venv`
    (py3.10, torch 2.10.0+cu128). lc0 v0.32.1 CUDA build (binary sha256 `d3230262…`), backend `cuda-auto` (GPU),
    weights BT4-it332 (sha256 `e6ada9d6…`), production Syzygy pair (510 WDL / 510 DTZ), 8 lc0 processes.
  - Openings: EVAL split rows 0–199 (`eval.jsonl` sha256 `1d3d13ed…`), each pair twice with colours reversed; seed
    20261121; claimable draw rule; 600-ply cap.
  - SL base results: **64 sims vs N = 1: 0.494 [0.454, 0.531], −4.3 [−32.2, +21.7] Elo, W/D/L 121 / 153 / 126,
    400 games, 308 s wall**. 256 sims vs N = 1 / 4 / 16: 0.776 / 0.578 / 0.399 (N50 = 7.3 nodes [5.9, 8.8]); 772 /
    1,043 / 1,246 s per 400 games.
  - Cost: GPU 60.3 min for the pre-flight plus four 400-game rungs. GPU memory during a rung 28–31.6 GB of 32 GB (our
    evaluator, eval max batch 4096 with CUDA graphs, plus 8 lc0 processes); host RSS 13.5–13.8 GB. No orphaned
    process after any rung.
- No banked Ceres or lc0 **match** exists besides this ladder (the 11-21 Ceres and lc0 work is offline rulers, Table 2).
  No BT4 match of any RL generation exists.
- **The banked SL leg is not reused.** It differs from this design in code (main `6c72b821b` vs this pin; the search,
  tablebase and draw-rule code moved since), in the game-end draw rule (claimable vs the owner's TCEC-style genuine
  threefold, standing for new launches since 12-01), in the seed, and in size (200 pairs). Both legs are therefore
  played fresh, interleaved, in one session. The banked rows 0–199 are reported beside the fresh SL leg's rows
  0–199 as a replication line (report only; it differs in seed, rule and code, so a difference is not a defect).

## Design

- **Point: our side at 64 sims vs BT4 at 1 fresh node.** Of the banked points, 64 v 1 is the one closest to 50 %
  (0.494; the others are 0.776, 0.578 and 0.399), so a score difference there maps to the most Elo per game. It is
  also the fast-volume read regime (64 sims).
- **Arm:** `G1_baked.pt` (sha256 `f14039d1fc…`), the net the fast-volume read played (the value head baked with
  T 0.5914, b +0.5100). **Control:** the SL base `sl_base.pt` (sha256 `a39f900c94…`).
- **Our side**, both legs: the arena's matched-sims side exactly as the fast-volume reads play it (training search
  shape, `c_scale` 0.1, `topk` 16, temperature 0.1, no Gumbel noise, cold tree per move), one long-lived evaluator
  with CUDA graphs (eval max batch 4096, as the bank), the strict rule50-aware Syzygy probe with the production pair.
- **BT4:** lc0 v0.32.1 CUDA (`d3230262…`), BT4-it332 (`e6ada9d6…`), `lc0_tb.sh` (production Syzygy pair), backend
  `cuda-auto`, Threads 1, NNCacheSize 0, `ucinewgame` before every move, `go nodes 1`, 8 processes: the bank's
  settings unchanged.
- **Openings:** the EVAL split the fast-volume reads use (`rl-run1-pilot/openings/eval.jsonl`, sha256
  `1d3d13ed11d6…`; the same 4,000 openings as the reads' `eval.pgn`), in file order; pair id = row index; each pair
  played twice with colours reversed. All 4,000 rows are used, so no opening repeats.
- **Seed:** 2026113051, the fast-volume G1 read's seed. Our move-sampling RNG per chunk is
  `default_rng([2026113051, pair_offset])`, the same stream for both legs at a chunk.
- **Game end:** genuine threefold and the 50-move rule at clock 100 (`--draw-rule threefold`), then the arena's
  rule50-aware Syzygy adjudication (≤ 6 men, cursed wins are draws), both sides, every ply. 600-ply cap; an
  unresolved game is `*`, not scored, counted. Above 1 % per leg it is flagged in the readout; the flag is
  report-only and does not void the verdict.
- **Size:** 20 chunks of 200 pairs per leg (rows 0–3,999), **8,000 games per leg, 16,000 in all.** Chunks are
  interleaved SL c00, G1 c00, G1 c01, SL c01, SL c02, G1 c02, … (the leg order alternates), so a stop at any point
  leaves the legs balanced and clock drift falls on both.
- **Half-width, expected:** from the banked 64 v 1 leg (per-pair score SD 0.286 at score 0.494), 4,000 pairs give a
  per-leg half-width of about 6.2 Elo, and the contrast **about 8.7 Elo if the legs were independent**; the paired
  estimator keeps any positive correlation through the opening, which narrows it. ≤ 8 Elo is therefore likely but
  not guaranteed. It is the openings, not the GPU, that bind: 8 Elo with independent legs needs about 4,750 pairs,
  and the EVAL split has 4,000. Repeating openings would replay near-identical games (lc0 is deterministic at one
  node), so it is not done.
- **Wall time, expected:** the bank's 64 v 1 rung took 350 s from start to summary for 400 games (308 s of play), so
  40 chunks are about **3.9 GPU-hours**.
- **GPU-time cap, registered: 6 h (21,600 s), enforced by the launcher.** Every chunk attempt's wall time (complete,
  failed, timed out or stopped) is appended to `run/chunk_wall.tsv`. The sum is GPU time, accumulated across launches.
  Before every chunk the launcher stops with exit 78 and a `CAP` line in `run/timeline.txt` once the sum reaches the
  cap; a relaunch then refuses the same way. Because the check is before a chunk, the overrun is at most one chunk
  (≤ the chunk timeout). Reaching the cap before chunk 20 makes the result "unread, insufficient evidence".
- **Chunk timeout, registered: 1,200 s** (3.4× the expected 350 s). A chunk still running then gets TERM, and KILL
  30 s later. It is treated as killed: the launcher moves its files into `run/aborted_<ts>_<chunk>/`, logs a
  `TIMEOUT` line and exits 76. A relaunch replays the chunk from its first game. Nothing from a timed-out chunk is
  kept. Two timeouts of the same chunk mean stop and report, not a third try.
- **GPU memory, registered ceiling: 31,000 MiB total card memory** (desktop baseline included), on a 32,607 MiB card.
  That leaves 1,607 MiB (4.9 %), about one more lc0 process's worth.
  - During every chunk the launcher samples `nvidia-smi` every 3 s into `run/gpu_mem/<chunk>.csv` and writes the
    chunk's peak to `run/chunk_wall.tsv` and the timeline.
  - If the **first completed chunk** peaked above 31,000 MiB, or was not measured at all (fails closed), the launcher
    stops with exit 77 and a `GPU-MEM` line before the next chunk. Every relaunch then refuses the same way until an
    amendment changes the settings.
  - Later chunks' peaks are recorded, not gated.
  - The 11-21 bank's "28–31.6 GB" has no recorded unit. 31.6 GB is 30,136 MiB if decimal and 32,358 MiB if binary,
    so that measurement sits either under or over this ceiling. If the run stops after c00, that is why. The obvious
    remedy (eval max batch 4096 → 1024, which buys only CUDA-graph memory at ≤ 400 boards per call) would be an
    amendment, applied to both legs.
  - Samples 3 s apart can miss a shorter spike.
- **What an OOM looks like:** a loud crash, never a silent fallback. Torch raises out-of-memory, or a dead lc0 makes
  the next search raise `lc0 exited`. The driver exits ≠ 0 without a summary, the launcher logs the code and exits
  with it, and the chunk is PARTIAL. The next launch refuses (87) until its files are moved into a new
  `run/aborted_<ts>/`, and then replays it. One chunk (about 6 min) is lost.
- **Nothing else may run on the card beside it**: no arena, no collect, no training, no game. The OOM victim can be a
  co-tenant that starts mid-chunk, not this job. The idle gate (≤ 3,894 MiB and ≤ 5 % utilisation) is checked at
  launch and before every chunk (with a 30 s grace for the previous chunk's release). A refusal prints the measured
  value and the WSL processes holding `/dev/dxg`; Windows-side users are not visible from WSL. The Windows idle
  baseline is about 3,700–3,830 MiB. The 4,975 MiB the review read was another agent's engine, not idle.
- **Host gate:** MemAvailable ≥ 58 GiB at launch and before every chunk.

## The deciding yardstick (one command)

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=. python scripts/bt4_node_odds_readout.py \
  ~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/run/games --control SL --arm G1 --chunks 20 \
  --out ~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/run/readout.json
```

run from the PIN worktree (the launcher runs it after the last chunk). Contrast = Elo(G1 vs BT4) − Elo(SL vs BT4),
each leg's Elo the logistic map of its mean score over finished games; 95 % interval = percentile bootstrap,
10,000 resamples, seed 20261203, over opening pairs drawn jointly for both legs.

## Pre-committed rule

Applied only when all 20 chunks are complete in both legs (otherwise the readout's verdict is `INCOMPLETE`):

- **contrast LB95 > 0 → "gain holds vs an independent reference";**
- **contrast UB95 < 0 → "inverts: the +19.2 is ruler-specific"** (the readout prints "inverts: the self-play gain is
  ruler-specific");
- **else NOT RESOLVED, with the half-width.**

If the run stops at the 6 h cap or by a yield before chunk 20, the record reports the balanced chunks read and their
interval and says "unread, insufficient evidence" unless the remaining chunks are played later on the same PIN.

## Reported, not deciding

- Each leg's score and Elo against BT4 at 1 node with its interval: the node-odds distance to BT4, a by-product.
- W/D/L, draw rate, terminations and unresolved games per leg.
- The fresh SL leg's rows 0–199 beside the banked 0.494 (different seed, rule and code).

## Not claimed

- Nothing about G2 or any later generation.
- Nothing about other node-odds points or sim counts (256 sims, N > 1).
- A pass says the self-play gain carries over to one independent opponent at one point; it does not convert the
  +19.2 into Elo against BT4, and a contrast smaller than +19.2 is not by itself a contradiction.

## Confounds

- **BT4 strength is a node count, not time.** One fresh node is BT4's raw policy (the bank's pre-flight: the
  bestmove equals the max-prior move on 100/100 positions). The contrast measures our nets against BT4's policy
  network, not against lc0 as it plays with tree reuse and a cache.
- **lc0 version and backend:** v0.32.1, `cuda-auto` (fp16 or fp32 chosen by the backend), the same in both legs and
  as banked.
- **Draw rate:** the banked leg drew 38 %. Draw-heavy games compress Elo per game; both legs share the opening set
  and the rule.
- **Opening set:** one book (the EVAL split, white-biased by about +64 cp, accepted by the owner); one seed.
- **The bake:** G1 plays with its value head recalibrated against fast-game outcomes (the read's net); the SL base
  is unbaked. That is the pair the +19.2 measured, so it is the pair tested here.
- **Draw rule:** this design uses the TCEC-style threefold rule; the +19.2 read used the claimable rule (pin
  `d08b03adb`). Both legs here share one rule, so the contrast is internally consistent, but it is not the same
  game as the self-play read.
- **Code:** both legs run on the one PIN; the self-play read ran on `d08b03adb`.

## Recovery and yield

- **Yield between chunks:** `touch ~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/run/STOP`. The launcher checks
  it before every chunk and exits 80; nothing is lost. A chunk cannot outlast the 1,200 s timeout, so the yield comes
  within one chunk by construction (about 6 min expected, 20.5 min at most).
- **Custody, before every chunk:** a live fast-volume launcher (`fv.pid`, or any process whose argv[0] or argv[1] is
  `launch_fv.sh`) stops the run with exit 83 and a `CUSTODY` line. So do the GPU-time cap (78), the memory ceiling
  (77), the idle gate (8) and host RAM (89). Each check is logged.
- **Yield now:** `kill -TERM $(cat …/run/bt4.pid)`. The launcher stops the chunk's driver, the driver reaps its lc0
  processes, the attempt's wall time and peak are accounted, a `TERM` line is logged, and the exit file records 143. The in-flight chunk has no summary, so it is PARTIAL: the next
  launch refuses (exit 87) until its files are moved into a new `run/aborted_<ts>/`, then replays that chunk from its
  first game. A partial chunk's finished games are never kept (no survivorship).
- **Resume:** relaunch the same launcher; complete chunks are skipped. The recorded `run/inputs.txt` (PIN, every
  sha256, seed, size, rule) must match, else exit 84.
- **Data:** every chunk file is write-once; nothing is deleted. The GPU returns to G2 as soon as the launcher exits.

## Launch

Authorisation is the file `BK/BT4_GO` (non-empty), written by the coordinator. Then, from any directory:

```bash
setsid ~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/launch_bt4.sh \
  > ~/chess-artifacts/operations/rl-g1-vs-bt4-20261203/run/launch.log 2>&1 &
```

The launcher's sha256, its `PIN`, the dry run of its refusals and the CPU smoke are recorded in `BK/README.md` and
the pre-launch line below.

## Pre-launch record

- **PIN** `6289bfcc1d1483ca06c05400bea7ef794a0010a1` (this PR's code after the Codex fixes; later commits touch only
  docs). A
  detached worktree at the PIN has extensions built with the live `.venv` python (the launcher's) and the CPU python.
  If review changes code, the PIN, the worktree and the launcher's sha256 change together, and this line with them.
- **Launcher** `BK/launch_bt4.sh` sha256 `e0fa31eeb8c15a4b4d3249672aab1b1e5715a90d66ca18ff12c925bd7e916cf3`
  (after the review's FIX-THEN-MERGE: GPU-time cap, memory ceiling, per-chunk custody, chunk timeout, idle-refusal
  detail). `BK/SHA256SUMS` lists it, `BK/README.md` and the two test scripts in `BK/tests/`; the launcher refuses if
  any differs.
- **Run-loop tests** (`BK/tests/loop_tests_bt4.sh`: a scratch copy of the launcher pointed at a stub driver, stub
  `nvidia-smi` and stub PIN repo; no GPU): 26/26 checks pass.
  - the cap reached across two launches (78);
  - a first-chunk peak over the ceiling (77, a clean stop before chunk 2);
  - a fast-volume launcher appearing mid-chunk (83 before the next chunk);
  - a chunk timeout (76, files moved to `aborted_`, relaunch replays it);
  - TERM mid-chunk (143, attempt accounted, relaunch 87);
  - a full stub run.

  Five mutants, one per fix, each killed. The TERM-handler mutant guards a bug the real-driver yield test found in
  the first version of these fixes: the attempt was not accounted under `set -e`.
- **Refusal dry run** (`BK/tests/dryrun_bt4.sh`, a copy of the bank, fake `nvidia-smi` / meminfo through test seams honoured only with a
  harness marker): 14 cases, each the expected exit (90 no GO, 82 seam outside the harness, 94 empty
  `CUDA_VISIBLE_DEVICES`, 93 bank file changed, 8 card busy, 89 host RAM, 81 STOP, 85 another bt4 launcher, 83 a
  fast-volume launcher, 86 outputs without inputs, 84 inputs differ, 87 a partial chunk; 0 when all pass, and 0 on a
  resume with a complete chunk). Table in `BK/README.md`.
- **CPU smoke** (no GPU): the launcher in smoke mode played 1 pair per leg (4 games) on CPU torch against the eigen
  CPU lc0 with the same weights, through both legs, the readout and the done marker, exit 0. Two driver smokes covered
  the lc0 handshake (510 WDL / 510 DTZ, 1 node per move) and game end (a Syzygy win and a rule draw, scored by
  colour). The first PIN's smoke exposed the readout writing `NaN` when no game finished; fixed before this PIN.
- **Yield now:** in smoke mode with the final launcher, `kill -TERM` 6 s into a chunk gave exit 143 within 0.8 s.
  No lc0, driver or timeout process was left, the attempt was accounted in `chunk_wall.tsv`, and the chunk was PARTIAL
  (refused on relaunch, exit 87, until moved aside). The full smoke with the final launcher completed both legs (173 s
  and 168 s, GPU total 341 s), the readout and `BT4_DONE`.
  **Not proved:** GPU memory, speed, CUDA lc0 determinism, the CUDA-graph evaluator, a natural game end in real play.
