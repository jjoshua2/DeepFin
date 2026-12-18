# 2026-12-17 · VLW · Which value-loss weight should the scratch main line continue with, 0.25 or 0.1?

**[Verdict on 2026-12-17](#verdict-on-2026-12-17): WINNER M (w_wdl 0.25), chosen, not resolved.** The registration
follows.

**Registration, before any GPU work.** One private continuation of Q247 in two lines, then one head-to-head match.
The owner wants one winner to continue, not a proof. Nothing is launched by this record. A coordinator who did not
write it reviews, merges and starts it. It replaces [VLC](2026-12-17-rl-scratch-vlc-learning-rate-cut.md), which
the owner stopped before any match; shared mechanics (fork, supervisor, identity check, recovery) are described
there and are unchanged unless stated here.

## Lines

Both fork Q247 (`run_VLRQ/loop/gen_0247`, playing average `591c7a75…f4a5`) into a new private directory
`VLW-<YYYYMMDD>` outside the bank, N = **8** generations each, strictly alternating M248, W248, … M255, W255.

| | M | W |
|---|---|---|
| value-loss weight `w_wdl` | 0.25 | **0.1** |

Common to both: lr 2.5e-4 (Q247's; nothing is re-applied at the fork), value-head multiplier 0.5, sqrt value game
weighting (VGM ADOPT, #2029), heads-only collection, and Q247's sealed recipe otherwise. The line set, N and the
run-name prefix are constants in `scripts/vlc_checks.py` (`LINES`, `N`, `RUN_PREFIX`) that drive the supervisor and
calibration. Under NAdamW a loss weight mostly changes the value/policy gradient mix in the shared trunk, not the
value head's own step (`simple_rl/learn.py`, the `value_head_lr_mult` comment); every generation checks
`realised_w_wdl` from the trainer's own loss arguments (0.25 for M, 0.1 for W).

**Earlier evidence on 0.1 against 0.25** (checked at source; details in the VLC record): for 0.1, held-out value
NLL 0.656 against 0.663 in one generation-8 arm-K shadow phase, no games; against 0.1, one generation-15 phase of a
collapsing line, 0.1 alone +20.9 [−12.2, +54.3] against 0.25 alone +65.9 [+32.2, +100.9] (paired z 1.85), before
averaging. 0.1 was never tested on VA and never over generations.

## Deciding rule (owner's): one winner

The yardstick is a **direct match of W against M at 256 simulations**, paired by generation: candidate W<g>,
reference M<g>, g = 252…255 (the last four averages of each line), **250 opening pairs (500 games) per generation**,
2,000 games, each generation with its own registered opening seed. The estimate is the equal mean of the four
per-generation pentanomial Elo values; its standard error carries each generation's pair-level standard error
through the Elo transform (delta method). Expected precision about ±14 Elo (95%); the owner treats a difference of
about 8 Elo as not mattering.

- **WINNER = W** (w_wdl 0.1) if the pooled estimate is **above 0**; otherwise **M** (0.25).
- The output states the interval, and **"chosen, not resolved"** when it includes zero.
- A W false-resignation stop (in the sealed run's `end.json` or `lines_stopped/W.json`): **M**, as the reader
  prints.
- With any 256 cell missing, refused or invalid, the reader names **no winner** (status UNREAD, winner null,
  exit 1). GPU gate refusals alone are never a decision: they are retried (below), and the block stops if the gate
  keeps refusing.
- **Operator rule:** if the reader reads UNREAD after every 256 cell was attempted and any cell that died before its
  result row has had its one completed whole rerun, M continues.
- The match at 100 simulations (100 pairs per generation, run once after the 256 cells) and the value calibration
  are reported only.

The winner's generation 255, in this run's own root (`<run>/<winner>/loop/gen_0255` with its loop), is the boundary
the next run continues from with all its state: raw net and optimizer (`train/model.pt`), EMA
(`train/weight_average_state.pt`), RNG, the replay window, presentation history, opening cursor and dup sketch.
`verify` prints these paths for each eligible line (`continue_from`).

**Limits.** Nets 252–255 are four to eight generations after the change. The learning-rate run
([VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md)) showed its gap by generations 9–12 after its fork
and nothing earlier was measured, so a slowly building effect could be missed. Direct matches between our own nets
can differ from results against an outside opponent ([arm VF](2026-12-10-rl-scratch-gumbel-arm-vf-more-fast-moves.md));
the winner's continuation is therefore measured against Stockfish. One training seed; the interval conditions on
these snapshots.

## Supervised run

Exactly VLC's supervisor and permit (fields as in the VLC record; `run` must be named `VLW-<YYYYMMDD>`, `weighting`
must be `sqrt`), with no Stockfish cells: identity collect (as in VLC: VSC's first heads-only collect repeated at the
new pin, any difference terminal), 16 generations, calibration, end seal.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vlc_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Validity, stops and recovery are VLC's (per-generation checks with these values, resumable gate refusals, the child's
own rejection terminal, finished-but-unrecorded jobs sealed from evidence). A W false-resignation stop ends W only;
M's ends the run. **Calibration** (reported, decides nothing; calibration does not judge strength): the four final
averages of M and W and Q247 on the pooled held-out games of both lines' generations 252–255; WDL NLL, Brier, bias
and ten-bin ECE per position and per game, with a whole-game bootstrap interval for W − M.

## Deciding match (after the end seal)

`W` is a clean detached worktree at the run's revision with both native builds verified, `PY` the CPython 3.10
producer interpreter, `RUN` the sealed run directory, `OPEN` the openings directory of VGM (`eval.pgn`, SHA256
`067675c2…a4de`), `TB` the run's recorded Syzygy pair, `O` a new directory outside the bank and the run. Settings
are exactly [VGM](2026-12-17-rl-scratch-sqrt-weighting-match.md)'s: training search shape with `c_scale` 1.0 and the
same overrides on both seats, 600-ply cap scored as a draw, threefold, temperature 0.1, no noise, rc files, PGN.

```bash
set -euo pipefail
[[ ! -v CAE_ALLOW_BUSY_GPU && ! -v CAE_GPU_GATE_PASSED && ! -v CAE_GPU_GATE_TEST && ! -v CHESS_ANTI_ENGINE_LIVE_CONFIG ]]
: "${W:?}" "${PY:?}" "${RUN:?}" "${OPEN:?}" "${TB:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" && -s "$RUN/end.json" ]]
[[ "$(git rev-parse HEAD)" == "$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["revision"])' "$RUN/start.json")" ]]
mkdir "$O"
echo "067675c264fb6b88251a2afdcdb298a720646a19b26aa1a90e7ca779eaf2a4de  $OPEN/eval.pgn" | sha256sum --strict -c
G=c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold
cell() {  # cell <g> <sims> <pairs> <seed> <dir>; a gate refusal (rc 8, no game log) is retried, not an attempt
  local g=$1 sims=$2 pairs=$3 seed=$4 d=$5 rc i
  mkdir -p "$d"
  for L in W M; do
    sha=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['outputs']['model_avg']['sha256'])" \
      "$RUN/$L/loop/gen_$(printf %04d "$g")/train/manifest.json")
    cp "$RUN/$L/loop/gen_$(printf %04d "$g")/train/model_avg.pt" "$d/$L$g.pt"
    echo "$sha  $d/$L$g.pt" | sha256sum --strict -c
  done
  for i in $(seq 1 30); do
  rc=0
  PYTHONPATH="$W" "$PY" -u scripts/arena_standard.py --mode matched_sims --search-shape training \
    --sims "$sims" --games $((2 * pairs)) --openings "$OPEN/eval.pgn" --opening-plies 16 \
    --max-plies 600 --on-max-plies draw --draw-rule threefold --temperature 0.1 \
    --cand-gumbel "$G" --ref-gumbel "$G" --no-gumbel-noise --compile off --syzygy "$TB" \
    --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed "$seed" \
    --candidate "$d/W$g.pt" --reference "$d/M$g.pt" --pgn-candidate-name "W$g" --pgn-reference-name "M$g" \
    --label "vlw-W$g-vs-M$g-$sims" --out "$d/match.jsonl" --games-out "$d/games.jsonl" --pgn-out "$d/match.pgn" \
    > "$d/match.log" 2>&1 || rc=$?
  echo "$rc" > "$d/match.rc"
  if [[ $rc == 8 && ! -s "$d/match.jsonl" && ! -e "$d/games.jsonl" ]]; then
    mv "$d/match.log" "$d/match.refused.$i.log"; sleep 20; continue   # refused before any game
  fi
  return 0
  done
  return 8   # the gate refused 30 times: stop the block, decide nothing
}
for sims in 256 100; do
  pairs=$([[ $sims == 256 ]] && echo 250 || echo 100); base=$([[ $sims == 256 ]] && echo 2026121800 || echo 2026121810)
  for g in 252 253 254 255; do
    cell "$g" "$sims" "$pairs" $((base + g - 252)) "$O/g${g}_$sims" || exit 8
    if [[ ! -s "$O/g${g}_$sims/match.jsonl" ]]; then   # died before its result row: one whole rerun, never resumed
      cell "$g" "$sims" "$pairs" $((base + g - 252)) "$O/rerun/g${g}_$sims" || exit 8
    fi
  done
done
PYTHONPATH="$W" "$PY" scripts/vlw_h2h.py --out "$O" --run "$RUN" \
  --openings-sha256 067675c264fb6b88251a2afdcdb298a720646a19b26aa1a90e7ca779eaf2a4de > "$O/decision.json"
```

Seeds: 256 sims 2026121800 + (g − 252), 100 sims 2026121810 + (g − 252). `scripts/vlw_h2h.py` (tested in
`tests/test_vlw_h2h.py`) is the reader: a cell is valid only if its rc is 0 and its single result row shows the two
seat digests from the run's own train manifests on the right seats, the openings digest, `truncated` false,
`resumed_pairs` 0, `game_log_agrees` true, the registered games, pairs, simulations and seed, threefold, temperature
0.1, no noise, the five search values on both seats, a 600-ply cap with at most 1% of games unresolved; and its
recount from the game log (pairs, pentanomial, score, Elo) and from the PGN (player names compared exactly with
`W<g>` / `M<g>`) agrees with the row; a malformed row, game log or PGN makes the cell invalid. A GPU gate refusal
(exit 8 before any game) is not an attempt: the block waits 20 s and retries the same cell, up to 30 times, keeping
each refused log as `match.refused.<i>.log`, and stops with exit 8 if the gate still refuses. A cell that dies before
its result row is rerun whole once in `rerun/`. The reader requires the sealed run (`end.json`) and exits 1 with no
winner whenever a 256 cell is missing or invalid; the operator rule above then applies.

## Budget

Supervised GPU time from VTP/VSC actuals: 16 generations × about 400 s (1.8 h), identity 300 s, calibration up to
15 min: **about 2.1 h**; wall budget **5 h** from the claim. Disk: 16 × 640 MiB plus the 3.8 GiB lineage copy (W
hard-links M's) and small jobs, **14.4 GiB projected; the claim needs 24.4 GiB free** (10 GiB floor). Matches, from
VGM's rates (1,600 games at 256 in 1,495 s; 800 at 100 in 274 s): about 0.5 h at 256 and 0.1 h at 100, under 1 GiB.
Eight generations use far fewer openings from Q247's cursor than VLR's 36 did, so the opening supply is not a limit.

## Confounds

- M and W share the multiplier 0.5, sqrt weighting and heads-only collection; only `w_wdl` differs between them.
- The producer pin moved from Q247's; the identity check bounds this on one collect.

## Verdict on 2026-12-17

**WINNER M: w_wdl stays 0.25. Chosen, not resolved.** At 256 simulations W − M was **−8.52 Elo [−22.55, +5.50]**
over 2,000 games. The estimate is below 0, so the owner's rule picks M. The interval includes zero, so this does not
show that 0.1 is worse. At 100 simulations (reported only) W − M was −19.15 [−42.29, +3.98] over 800 games.

| Generation | 256 sims: W/D/L (W) | 256 sims: W − M | 100 sims: W/D/L (W) | 100 sims: W − M |
|---|---|---:|---|---:|
| 252 | 206/70/224 | −12.51 | 77/26/97 | −34.86 |
| 253 | 219/76/205 | +9.73 | 89/22/89 | 0.00 |
| 254 | 205/56/239 | −23.66 | 81/22/97 | −27.85 |
| 255 | 208/73/219 | −7.64 | 89/14/97 | −13.90 |
| **Pooled** | **838/275/887** | **−8.52 [−22.55, +5.50]** | **336/84/380** | **−19.15 [−42.29, +3.98]** |

**Value calibration** (reported, decides nothing; calibration does not judge strength). Held-out set: 1,575 games,
28,203 rows. W − M, row-weighted: NLL +0.0011 [−0.0019, +0.0041], Brier +0.0007 [−0.0011, +0.0026], ECE +0.0027
[−0.0061, +0.0085]. Expected-score bias −0.0030 [−0.0043, −0.0019], meaning W's predictions sit slightly closer to the
outcome on average. That is the only interval that excludes zero.

**Validity.**
- Run `VLW-20261217` at pin `5702e032a` started at 17:15 and sealed at 18:57. End seal `ea6ec662…7d11`, one attempt.
- `verify` exited 0. It shows no pause, no retry, no gate refusal, no replay, no recovered job, no stopped line and no
  false-resignation stop.
- Supervised GPU time was 1.67 h: 16 generations, the identity check (passed) and calibration.
- The match block ran once, at 18:59–19:38, exactly as registered (the operator's copy is byte-identical to the block
  above). It exited 0, with no gate refusal and no rerun.
- All eight cells met every registered condition. No game reached the 600-ply cap.
- `scripts/vlw_h2h.py` produced the decision.
- Two steps beyond the record, both disclosed here:
  - Before the block, the operator checked all eight playing averages against their train manifests. This was the
    review's remaining minor point.
  - A separate recount, written for this verdict without calling the reader, rebuilt every 256-sim pair from the game
    logs. It took W's points from the PGN tags by exact player name and recomputed the pooled estimate and interval.
    Points, W/D/L and the pooled −8.52 [−22.55, +5.50] all agree.

**Consequence.**
- The main line keeps w_wdl 0.25.
- [SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md) launched at 19:38 with 0.25 by its own rule.
- The continuation [VM](2026-12-17-rl-scratch-vm-main-line.md) forks line M at generation 255 of this run.

**Limits.**
- Nets 252–255 are four to eight generations after the change. A slowly building effect of the lower weight could be
  missed.
- Direct matches between our own nets can differ from results against an outside opponent. The continuation is
  therefore measured against Stockfish.
- One training seed. The interval conditions on these snapshots.
