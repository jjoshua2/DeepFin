# 2026-12-21 · VP · Does a blended value target, or a deeper search, clearly help the corrected main line?

**[Verdict on 2026-12-22](#verdict-on-2026-12-22): neither change is adopted, and the main line stays A.**

- **At 256 simulations and equal elapsed time** (deciding, with the registered bound of about ±21 Elo per contrast): B − A −6.00 [−27.09, +15.09] Elo, NO CLEAR GAIN. H − A −11.47 [−32.33, +9.40] Elo, NO CLEAR GAIN.
- **At 100 simulations** (reported): B − A +0.13 [−20.77, +21.03] Elo, NO CLEAR GAIN. H − A −13.39 [−34.28, +7.50] Elo, NO CLEAR GAIN.
- **A generation of H costs 1.70 times one of A.** A reading at equal time charges only a small part of what that costs in the long run.

**Launched 2026-12-21 19:45 as run `VP-20261221`, continued from 2026-12-22 06:15 as `VP-20261222`; training ended 2026-12-22 14:55, 125 generations; panel read 2026-12-22 21:00.** The registration below is
unchanged apart from its "Not launched" status and [the amendment of 2026-12-22](#amendment-of-2026-12-22-the-run-goes-on-as-vp-20261222). Where it says that nothing is launched, it speaks of the time
before the launch.

**Registration.** This record must be merged before the run starts. The code is a separate pull request and
follows this record; [its conditions](#before-the-launch) are below. A coordinator who did not write this record reviews,
merges and starts the run.

**Amended on 2026-12-22, after generation 471:** [the run goes on as `VP-20261222`](#amendment-of-2026-12-22-the-run-goes-on-as-vp-20261222).
No registered value, limit or rule changes.

**What this is about.** The scratch loop trains a chess net from nothing but its own games: it plays a generation of games with
a search on the current net, trains on them, and repeats. Its last run,
[VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#verdict-on-2026-12-21), found that a corrected search in
those games gives a stronger net: line F ended +29.5 Elo [+8.7, +50.4] ahead at 256 simulations. F is now the main line.
VP continues F and tests two changes beside it:

- **B, a blended value target.** The value head learns half from the game's result and half from what the search found.
- **H, a deeper search.** Twice the searches in every self-play move, in the same elapsed time, so about 60% of the generations.

## Hypotheses

- **B.** Training the value head on half the game result and half the search's own value gives a clearly stronger net than the
  result alone, at equal elapsed time. The game result is unbiased but noisy, and all rows of a game share it. The
  search value is one number for each position.
- **H.** Collecting at 200 searches on full moves and 32 on fast moves, instead of 100 and 16, gives a clearly stronger net at equal
  elapsed time, although it buys only 29 generations against 48.

**What speaks for B.** On 768 positions scored by deep Stockfish, the corrected search's value was closer to
Stockfish's than the net's own value was (correlation 0.82 against 0.66, mean error 0.112 against 0.155), and nearly unbiased
(+0.007). In F's stored games it lies 0.005 to 0.011 above the result. Under the old search that was +0.06.
**What speaks against it.** Four earlier readings of search values as a target lost Elo (−5 to −20). They used another net and the old,
optimistic search. A half blend with a recalibration step gained 9.6 there. The rates of the value head were tuned for the result alone.

**What speaks for H.** Run [VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20) read H at
+15.9 Elo [−5.1, +36.9] at equal time, under the old search. With the corrected search, policy targets of 200
searches lose about 8% less against Stockfish than those of 100. The
[CPU check](2026-12-21-net-size-and-search-budget-cpu-checks.md) calls this **unresolved**: −0.0015 [−0.0031, +0.0000] in
expected loss, against eight seeds of the targets of 100. **What speaks against it.** VN's point was followed up because it was positive, so it is on average too high. And
[a win here would not show a long-run win](#what-this-run-cannot-show).

## Lines

All three fork from VO's F-447, the last generation of F, each into its own private copy with its full state. The net that
plays is F-447's playing average, sha256 `d0d769c6af1b0755ab83a631113fdc0b26f8b5b4e717c7edf6fb67a0d3143970`.

| Line | Change against A | Searches, full / fast | Processes × boards | Generations |
|---|---|---|---|---|
| **A** | none: the control and the main line | 100 / 16 | 6 × 128 | 448–495 (48) |
| **B** | value target ½ result + ½ search value | 100 / 16 | 6 × 128 | 448–495 (48) |
| **H** | 200 / 32 searches | 200 / 32 | 4 × 128 | 448–476 (29) |

**The same in every line**, set at the fork:

- **F's search:** `q_spread_floor` 2.0, `gumbel_target_batch` 64, `topk` 16, `c_scale` 1.0, `c_visit` 50. The code's defaults
  are still the old search, so the run's table states the first three itself.
- **F's recipe:** 3,840 games a generation, a quarter of the moves searched in full, two-generation replay, learning rate 2.5e-4 with
  ×0.5 on the value head, value weight 0.25, square-root game weighting, playing average 0.996.
- **Resignation at −0.93**, not F's −0.9 ([why](#the-resignation-threshold)).
- **No Stockfish labels** on the rows (`--no-sf-labels` with `--sf-nodes 1`). Nothing in this loop trains on them.
- **No resume snapshot** in a training phase (`SKIP_RESUME_FILES`). These supervisors never read it.
- **Off:** games carried from one generation to the next, overlapped validation, the shared GPU owner, and the two speed
  levers [below](#two-speed-levers-off).

### Registered values

<!-- REGISTERED VALUES (checked against the code by tests/test_vp_record.py) -->

| Quantity | Value |
|---|---|
| `N` | `48` |
| `N_H` | `29` |
| `H_COLLECT` | `{"sims": 200, "fast_sims": 32, "collect_procs": 4}` |
| `B_TRAIN` | `{"value_search_weight": 1.0, "value_search_source": "survivor_q", "value_draw_source": "net"}` |
| `B_MIX` | `0.5` |
| `RUN_COLLECT` | `{"q_spread_floor": 2.0, "gumbel_target_batch": 64, "topk": 16, "sf_labels": False, "sf_nodes": 1, "resign_threshold": -0.93, "gumbel_leaf_cache_entries": 0, "gumbel_per_board_rounds": False}` |
| `SKIP_RESUME_FILES` | `True` |
| `CARRY_GAMES` | `False` |
| `SMOKE_WAIVED` | `True` |
| `CLAIM_MIN_GIB` | `120` |
| `DISK_FLOOR_GIB` | `40` |
| `SURVIVOR_MIN` | `0.98` |
| `FALLBACK_MAX` | `0.02` |
| `TARGET_APART` | `0.05` |
| `TARGET_APART_MIN` | `0.5` |
| `SEARCH_SEEN_MIN` | `0.98` |
| `LOSS_APART` | `0.00001` |
| `FULL_VISITS_MIN` | `0.95` |
| `CALLS_SAME` | `(0.8, 1.25)` |
| `CALLS_MORE` | `1.25` |
| `DRIFT_MAX` | `0.3` |
| `DRIFT_POSITIONS` | `256` |
| `DRIFT_PROBE` | `"8a151e6cb216003d784a0804fdf233c41c4e07b21f08dab21570a8840be1cfae"` |
| `MIN_SEALED` | `{"B": 24, "H": 15}` |
| `LADDER` | `("n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096")` |
| `START_RUNG` | `{"100": "n768", "256": "n1024"}` |
| `PILOT_CHUNKS` | `(16, 17)` |
| `ON_POINT` | `("B",)` |
| `BOTH_CLEAR` | `"B"` |
| `BOOK` | `("openings_vp/vp_2400.jsonl", "e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c")` |
| `VN_H` | `{"point": 15.893482340443281, "se": 8.03300734291144, "decision_sha256": "35f7a3fdf839a3616ee1a2920196d8da5bdec0b5aa3add7662b720864a284988"}` |
| `CONTINUES` | `{"run": "VP-20261221", "start_sha256": "b7251780b038a7612bd5007e54219a1ee331b73d4c18605387af218a360c2e11", "records_sha256": "95c99f730561cb27ecf6b79abaa445dd7f597c17bb5a3766f700e51c59e281e4", "sealed": {"A": 471, "B": 471, "H": 461}, "failed": "A-472", "as": "VP-20261222"}` |

<!-- END OF THE REGISTERED VALUES -->

This record owns these numbers and the code copies them (`scripts/vp_values.py`, in the code pull
request). A test in that pull request compares the two row by row.

### Line B: the value target

- **The mix.** `value_search_weight` 1.0 stands beside the unchanged `value_outcome_weight` 1.0. The share of the search is
  1.0 / (1.0 + 1.0) = **0.5**. (A weight of 0.5 would give one third.)
- **The search value** is the value of the move that the search kept at the root (`survivor_q`), in [−1, 1].
- **Draws.** One number does not say how likely a draw is. The draw share comes from the net's own output at the root, cut to at
  most 1 − |value|. Win and loss follow from the two.
- **Proven draws** keep their stored value of a certain draw.
- **Rows without a kept move's value** (the root has no survivor statistics) use the search value stored in the row.

Rebuilt with the learn step's own code on F's sealed rows of generations 440, 443, 446 and 447:

| Share of rows | Measured | Registered bound |
|---|---:|---|
| Value from the kept move | 98.96–99.06% | at least 98% |
| Proven draws, kept as stored | 0.16–0.19% | counted |
| Fallback to the stored search value | 0.77–0.91% | at most 2% |
| No search value at all | 0 | exactly 0 |

**B's first training step is already blended on all its rows.** Half of them are F-447's, and those carry the same stored fields.

### Line H: generations and processes

- **29 generations, about equal time.** In VN a deeper collect took 1.92 to 1.93 times as long as M's. F's undisturbed generation is
  380.7 s, 282.5 s of it collecting. So a generation of H should take about 641 s, 1.69 times F's. 29 of them end at 1.02 of
  A's total and 28 at 0.98. This is an estimate, and little rests on it: the reading is matched on the measured time.
- **Four processes.** At 200 searches the collector's own memory check refuses six processes of 128 boards and accepts four, as in
  VN. So H differs from A in the process count too, and in how the openings are split over the processes.
- **Its first training step is half old.** Half of its rows are F-447's, searched at 100.

### The resignation threshold

A game is resigned when the side to move values its own position at or below the threshold after a full search. A tenth of such games are
played on, to count how often resigning would have been wrong. If the lower 95% limit of that rate rises above 2.5%, the line stops.
**For A that ends the whole run.**

F's wrong resignations were 1.63% over VO and 2.06% in its last eight generations. The rule was replayed on F's 12,456
played-on games from VO's sealed rows. At −0.9 the replay gives back every recorded trigger and all 203 wrong resignations. At a
tighter threshold it shows what would have happened:

| Threshold | Wrong, 48 generations | Wrong, last eight | Chance that A's stop ends the run | More plies a game |
|---:|---:|---:|---:|---:|
| −0.90 | 1.63% | 2.06% | 1–13% | – |
| **−0.93** | **1.07%** | **1.40%** | **below 1%, or 1.7% if the trend continues** | **+2.3%** |
| −0.95 | 0.75% | 0.99% | about 0% | +4.1% |

- **Where the range at −0.90 comes from.** The chance depends on how the rate goes on: 1% if F keeps its mean rate, 2% at that of its last sixteen
  generations, 10% at that of its last eight, 13% if its slight upward trend continues. Each simulation includes the uncertainty of the
  rate and the scatter between generations. The trend itself is not significant (0.17 ± 0.24 in log-odds over VO).
- **At −0.93** the first three cases stay below 1%. The 1.7% for the trend was computed in the review.
- **The price** is about 6 s a generation, 0.2 GPU hours in all. A stop would cost the run.
- **It applies to all three lines**, so it does not favour one. It is one more change between F and A.
- **B and H may resign at other rates.** Their stop ends only their own line. In VN the deeper line was wrong less often than
  M (28 of 3,564 games, against 89 of 6,612).

The stop itself is unchanged: 2.5%, counted from the fork on each line's own played-on games.

### Schedule

After the identity collect, round r = 1 … 48 runs A's and then B's next generation. H's k-th generation follows round ⌈48·k / 29⌉: rounds 2,
4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24, 25, 27, 29, 30, 32, 34, 35, 37, 39, 40, 42, 44, 45, 47 and 48. That is 125 generation
jobs, and all three lines end with the last round. A and B draw the same openings with the same seeds; H draws the openings of its
own generation number with its own four-process seeds. The interleaving spreads slow hours of the machine over all lines.

### Two speed levers: off

`gumbel_leaf_cache_entries` (a cache of evaluated positions across moves) and `gumbel_per_board_rounds` are **off in VP**. The launch does not
wait for their [qualification](2026-12-21-speed-lever-gpu-qualification.md).

- That qualification measures at a target batch of 1, and VP collects at 64. Even an ADOPT there is no measurement of VP's collect.
  Turning the cache on would need a dated amendment here, before the claim, that says so.
- Per-board rounds work only at a target batch of 1. They would be a second change and would move the live proof's bounds. The claim
  refuses them.

## Deciding yardstick

After the end seal, one Stockfish panel (`scripts/vp_panel.py`, in the code pull request), with VO's
estimator, bound and words. Both sides of every contrast play with F's search (`q_spread_floor` 2.0, `topk` 16, the default batch).
All three lines were trained on games of that search, so it is no line's home more than another's.

**Two deciding readings: B − A and H − A, each at 256 simulations and equal elapsed time.** No other number decides.

- **A reading** is four consecutive nets of one line against four of A, on 1,600 openings, each played with both colours, at each
  depth.
- **Equal time** is VN's rule. Time is counted from the fork, so from generation 448. t\* is the smaller of the two totals. On each side g
  is the generation whose cumulative time is nearest t\*, and g−3 … g are read. If the gap that is left exceeds 10% of t\*, or a
  job's time is unknown, the reading is UNREAD. Lost attempts are in no total; the panel prints what charging them would change.
- **The undisturbed pace, reported beside it.** The panel also prints which nets the same rule would name if every generation of a line had
  taken that line's median time in this run. This shows what slow hours of the machine changed. **The real times decide.**
- **Bound:** 1.96 · √(SE² + 50), about ±21 Elo. The 50 allows for the difference between two nets of the same line.
- **Words:** CLEAR GAIN (point − bound above 0), HARM (point + bound below 0), NO CLEAR GAIN (otherwise), UNREAD (a cell is missing, a line's score is
  outside 0.25 to 0.75, a block's score is outside 0.10 to 0.90, or the time could not be matched).
- **100 simulations** are reported. They have one power: HARM at 100 stops an arm from being taken.

### What each outcome leads to

Fixed now (`next_main_line`, `basis` and `owner_decides` in the decision file). **The two arms have different rules, because H costs more.**
The first row that fits counts:

| Arm − A at 256 | At 100 | B | H |
|---|---|---|---|
| None, because **the whole run ended early** | – | UNREAD: no panel is played | the same |
| Any word, but **the arm [ended early](#stops)** | any | **does not qualify.** The word is reported | the same |
| **CLEAR GAIN** | not HARM | qualifies, as a finding | qualifies, as a finding |
| **NO CLEAR GAIN**, point above 0 | not HARM | qualifies, **as a preference and not as a finding**. The verdict says "not resolved" | **does not qualify. It goes to the owner**, with the pooled reading and the long-run cost of about 84 Elo. Until the owner decides, the rule below holds without H |
| CLEAR GAIN, or NO CLEAR GAIN with a point above 0 | HARM | does not qualify. After a CLEAR GAIN the two depths contradict each other, and that is looked into first | the same |
| NO CLEAR GAIN, point at or below 0 | any | does not qualify | the same |
| **HARM** | any | does not qualify. This change is not tried again at these settings | the same |
| **UNREAD** | any | does not qualify. No reading was taken | the same |

UNREAD at 100 counts as not HARM.

| What qualifies | Next main line | The other arm |
|---|---|---|
| Neither arm | **A**, from A-495 | – |
| B only | **B**, from B-495 | – |
| H only | **H**, from H-476 | – |
| H by CLEAR GAIN and B as a preference | **H**, from H-476, also if B's point is higher | B is the first candidate for a test on top of H |
| Both by CLEAR GAIN | **B**, from B-495, also if H's point is higher | H goes to the owner with its numbers, for a test on top of B |
| Nothing, because the whole run ended early | **A**, from its last sealed generation | – |

- **A finding ranks above a preference.** The higher point does not decide between two arms.
- **Why H needs a clear gain, and why B leads when both have one.** H makes every later generation about 1.7 times as expensive. That is worth
  about −84 Elo in the long run, and this reading charges only about 6 of them ([the numbers](#what-this-run-cannot-show)). B costs nothing
  extra, so it keeps VO's preference rule (`ON_POINT` and `BOTH_CLEAR` in the values above).

### Power

The four blocks of VO's deciding reading lay far apart (+35.0, +4.4, +56.3, +22.5). Their spread gives a standard deviation of 10.9 Elo
for the mean. The rule already assumes 10.6 (SE 7.95 and the allowance of 50). Over the six arm readings at 256 of VK, VN and VO the
blocks spread less: 6.8 for the mean. So VO's spread is no reason for a wider bound. With the rule's 10.6, for B and for H alike:

| True lead of the arm at the end | CLEAR GAIN | Point above 0 (enough for B, unless 100 says HARM) |
|---:|---:|---:|
| −20 | 0% | 3% |
| −10 | 0% | 17% |
| 0 | 2.5% | 50% |
| +10 | 15% | 83% |
| +15 | 29% | 92% |
| +20 | 47% | 97% |
| +30 | 80% | 100% |
| +40 | 96% | 100% |

- **Only a true lead of about +30 is found reliably.** If VN's +15.9 were H's true lead, CLEAR GAIN, and with it adoption, would come about one time in three.
  For B the design note guesses +8, with one chance in ten for +30 or more. **So NO CLEAR GAIN is the likely word for both.**
- **Two readings, two chances.** With no true effect in either arm, at least one says CLEAR GAIN at most 5% of the time.
- **The preference rule often takes a change that does nothing.** With no true effect, B is taken half the time. A wrong choice is likely only between
  nearly equal lines, where little is lost. H has no such rule: with no true effect it is adopted 2.5% of the time.
- If the real standard deviation were 14, a false CLEAR GAIN would come 7% of the time for each arm, and +30 would be found 74% of the time.

### The opponent, and the pilot

- **At 100 simulations the opponent changes.** F scored 0.66 to 0.68 there against `UCI_Elo` 2500, the top of that ladder, and a
  score above 0.75 makes a depth unread. VP uses the same ladder at both depths: full-strength Stockfish limited to 512, 768, 1,024,
  1,536, 2,048, 3,072 or 4,096 nodes.
- **Start.** 768 nodes at 100 simulations, and 1,024 at 256, VO's choice there. The
  [measured spacing of the ladder](2026-12-14-stockfish-ladder-spacing-above-e2500.md) suggests 0.43 to 0.54 for F at 100. No net has
  played that opponent at 100, so the pilot has to show it.
- **Who plays.** The last net of A, and the last readable net of each arm that is not already UNREAD. An arm with too few generations, or whose time
  could not be matched, stays out, so that a broken net cannot pull the opponent away from the healthy lines.
- **Rule.** These nets play 200 openings each (chunks 16 and 17). If every one scores 0.30 to 0.70, the rung is taken. Otherwise one
  step: stronger when a score is above the band, weaker when one is below. After four rungs, or when no step helps, the tried rung with the
  mean nearest 0.5 is taken. No pilot game enters the panel.
- **How this compares with VO.** VP's scores cannot be set beside VO's: at 100 the opponent is another one, and the openings are new. So F's
  nets 444–447 play in VP's own panel, on the same openings and against the same opponents as A, B and H.

### Openings: a new book

**None are left.** All 4,000 held-out openings of the loop's book have been played by the panels (2,400 of them, `openings_ladder3`) or by
the search matches, or stand in a list made for those. So VP gets a new book.

- **Source.** `RawData_8mvs_-199_+199.pgn` in `RawData.zip` of the UHO 2024 collection: 523,840 human openings of 8 moves, each with an
  engine evaluation. Archive sha256 `862e0bad8c30b29f37a5cc12c2064c36294917937e085a08a008ab62fb8e64e7`. The training book took from it only
  the lines evaluated at +60 to +109.
- **Taken here:** lines evaluated at 0 to +59 centipawns.
- **Left out:** a line that meets any of the 153,842 training openings or the 4,000 held-out ones. It meets one when its last position lies on
  the other's path, or the other's last position lies on its own path, mirrored positions included. The 4,000 contain every
  opening that VM, VK, VN, VO and the search matches played. Two chosen lines never end in the same position either.
- **Order.** The lines are ranked by the sha256 of the salt `scratch-vp-openings-v1` and the line. The first 2,400 that pass are the book.
- **Use.** Lines 0–1599 (chunks 0–15) are the panel, 1600–1799 (chunks 16 and 17) the pilot. 1800–2399 are kept for later pilots.

**The result**, drawn on 2026-12-21: 257,250 lines lie in the range, all different. The first 2,681 of the ranking were looked at. 280 met an opening of the
loop's book and 1 was unusable. The other 2,400 are the book, sha256 `e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c`. A second check with its own code and a
coarser comparison (pieces and side to move only) found no held-out opening in it. Four lines pass through the start of a training game that differs only
in an en passant right. The review rebuilt the same 2,400 lines, in the same order, from the raw file with separate code.

The builder is `scripts/vp_openings.py`, in the code pull request. It refuses any other input file, and the same inputs give the same
bytes. The coordinator installs the file in the scratch bank as `openings_vp/vp_2400.jsonl` before the panel, and the panel refuses any
other hash.

### Commands

`W` is a clean worktree at the run's revision, `PY` the producer interpreter, `RUN` the sealed run, `END` its end seal, `BANK` the scratch
bank, `O` a directory outside both whose name ends in `/fixed`. The last line of the block is the deciding command.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vp_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
cell() {  # cell <label> [rungs-json]: skip if sealed; retry a clean gate refusal; stop on any other failure
  local label=$1 rungs=${2:-} d args n k log rc
  if [[ $label == pilot_* ]]; then d="$O/pilot/$label"; else d="$O/cells/$label"; fi
  [[ -e "$d/DONE" ]] && return 0
  args=$(P argv --label "$label" ${rungs:+--rungs "$rungs"})  # a plain assignment: set -e stops on failure
  mapfile -t A <<< "$args"
  for n in $(seq 1 30); do
    k=0; while [[ -e "$O/$label.$k.log" ]]; do k=$((k + 1)); done  # never overwrite an earlier run's log
    log="$O/$label.$k.log"; rc=0
    PYTHONPATH="$W" "$PY" -Bsu scripts/bt4_node_odds_match.py "${A[@]}" > "$log" 2>&1 || rc=$?
    if (( rc == 0 )); then P seal --label "$label" ${rungs:+--rungs "$rungs"}; return 0; fi
    if (( rc == 8 )) && ! compgen -G "$d/games_*" > /dev/null && ! compgen -G "$d/settings_*" > /dev/null; then
      sleep 20; continue  # refused at the gate before any work: not an attempt
    fi
    echo "cell $label: exit $rc (log $log); left unsealed, stopping" >&2; exit 1
  done
  echo "cell $label: GPU gate refused 30 times; rerun the block later" >&2; exit 1
}
next() { P pilot | "$PY" -c "import json,sys;print(json.load(sys.stdin)['$1'].get('next',''))"; }
plan() {  # plan pilot <depth> <rung> | plan panel <rungs-json>: the registered labels, in order
  PYTHONPATH="$W" "$PY" -c "import json,sys;from pathlib import Path;from scripts import vp_panel as v
s=v._start(Path(sys.argv[1]), dict(v.START_RUNG), sys.argv[2])
rows=v.pilot_rows(s, sys.argv[4], sys.argv[5]) if sys.argv[3]=='pilot' else v.plan(s, json.loads(sys.argv[4]), v.search_of(Path(sys.argv[5])))
print(' '.join(r['label'] for r in rows))" "$RUN" "$END" "$@" "$O"
}
# Before any game: the time match from the end seal. A contrast unread on time stops the block here (exit 1); rerun
# with TIMES_READ=1 once its amendment, or the decision to leave it unread, is registered.
[[ -n "${TIMES_READ:-}" ]] || P times
# Pilot: play the cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    labels=$(plan pilot "$s" "$rung")
    for label in $labels; do cell "$label"; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: every registered cell, then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`P check --rungs "$RUNGS" --decision-out "$O/decision.json"` recounts the decision.

An arm with too few generations is UNREAD by [the rule for arms that ended early](#stops). That needs no amendment, and the block goes on without it.
Only a failed time match stops the block at `P times`.

### Reported, deciding nothing

- **The main line's progress:** A's last four nets minus F 444–447, in the same panel (32 cells). If gains keep following the
  logarithm of the generation count, 48 generations are worth about +16 Elo. This is read by generation and not by time, so a faster or slower
  machine does not enter it.
- **H pooled with VN's H**, at 256 simulations. x₁ is VN's H − M, +15.89 with SE 8.03, and x₂ is VP's H − A. With v = SE² + 50 for each:

  x = (x₁/v₁ + x₂/v₂) / (1/v₁ + 1/v₂), with the interval x ± 1.96 / √(1/v₁ + 1/v₂), about ±14.8 Elo.

  **Read it with care.** VN's reading was followed up because it was positive, so the pooled number is on average too high. The two runs also
  differ in the search that collected and played, in the openings and possibly in the opponent. It is computed whenever H − A is read. It
  changes no word and no line. When H reads NO CLEAR GAIN with a point above 0, it goes to the owner with the long-run cost.
- The plain ±1.96·SE intervals, both words at 100 simulations, and each line's losses, target entropy, resignations and time.

**There is no equal-generation reading.** For B it would be nearly the same games. For H it would cost 1.2 GPU hours and decide nothing.

## Live proofs

A setting in a file proves nothing about what ran. So each generation is checked on what only the setting can have left behind, first by the
job that made it and then again by the supervisor (`scripts/vp_proofs.py`, in the code pull request). A failure
rejects the generation.

| What must be shown | A | B | H |
|---|---|---|---|
| **The corrected search.** Stored policy targets, rebuilt from the stored roots at floor 2.0, equal the stored ones on at least 99% of the rows read, and differ from the old search's on at least 10% (VO's proof, with its check of the kept move) | yes | yes | yes |
| **The searches.** Full rows whose root visits add up to exactly the line's count: at least 95%, and none above it | 100 | 100 | 200 |
| **Evaluator calls a move**, against F-447 | 0.8 to 1.25 | 0.8 to 1.25 | above 1.25 |
| **The value mix** that the training step applied | 0.0 | exactly 0.5 | 0.0 |
| **The value target's sources.** The four counts of the training step equal a recount from the sealed rows of both generations in its window, inside [the bounds above](#line-b-the-value-target) | absent | yes | absent |
| **The target moved.** On at least half of the rows, one of the three probabilities (win, draw, loss) of the blended target differs from the bare result by more than 0.05 | – | yes | – |
| **The loss saw the search value.** The loss's own count of rows with a search value (`search_wdl_effective_frac`), as a share of all rows it trained on | – | at least 98% | – |
| **The value loss moved.** The training step's value loss of B-448 differs from that of A-448 by more than 0.00001 | – | B-448 only | – |
| **Resignation.** Every recorded trigger lies at or below −0.93, and the statistics name that threshold | yes | yes | yes |
| **Learning rates** read from the optimizer: 2.5e-4, and 1.25e-4 for the value head | yes | yes | yes |

- **Why the loss is asked too.** The mix is only the setting that the loss was given, and the two rows after it recount the prepared rows. A search value that
  got lost between the two would pass all three: the loss would silently use the game's result instead. In a test that dropped it, the recorded mix
  stayed at 0.5 and the loss saw a search value on 0% of the rows. Nothing is lost today, so 100% is expected.
- **B-448 and A-448 train on the same rows from the same net**, so only the target can separate their value losses. The limit is tiny on
  purpose. On eleven of F's generations the two losses, computed from the stored outputs of the net, differ by only −0.0075 to +0.0091,
  so a limit of 0.01 could reject a sound B-448. A tiny one is enough: in this loop, repeating a training phase on the same rows has
  given exactly the same weights ([arm S](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md)), so a lost search value would give
  exactly A-448's loss. If the two collects did not write the same games, this check is skipped and the reading says so.
- **The 32 fast searches of H are set, not proven.** A collect stores only the rows of full moves. For the fast moves there is the recorded
  configuration, and the number of evaluator calls. About 1.7 to 2.1 times F-447's calls are expected (an estimate; VN's H made 1.25 to 1.31 times
  its fork's, at the old batch).
- **H's lower bound of 1.25 has not been measured at a batch of 64.** If H misses this bound alone and its visit totals are right, that is a fault of the
  bound and not evidence against deeper searches. It is then a reason to restart under [the restart rule](#the-restart-rule). The operator looks at this
  value of H-448 first.
- **About 1% of full rows do not add up to the line's count**, because a tablebase or a mate solved the root. So 95% and not 100%.
- **A's and B's calls must stay near F-447's**, because F-447 already ran the batch of 64. F's 48 generations lie at 0.975 to 1.006 of it.

## Stops

| Cause | What ends |
|---|---|
| A generation of **A** is rejected | the whole run |
| A's false-resignation stop (lower 95% limit above 2.5%) | the whole run |
| The identity collect differs; the failure caps; 96 hours after the claim | the whole run |
| An integrity fault in any line: the supervisor's recheck fails on a generation that the job itself had passed, or a rejection left no job record because the host went down | the whole run |
| A generation of **B** or **H** is rejected by its own job | **that line only** |
| The false-resignation stop of B or H | that line only |
| **B's drift stop:** over 256 fixed positions, the mean of \|v(new) − v(previous)\| exceeds 0.3, where v = P(win) − P(loss) of B's playing average | B only |
| Pause marker, signal, 30 minutes of refusals at the GPU gate, too little memory, **less than 40 GiB of free disk** | nothing: the run pauses, and `resume` continues it |

- **The drift stop's positions** are the first 256 rows of the probe file in F's lineage (`DRIFT_PROBE` is its sha256). B-448 is compared with F-447, and
  every later net with the one before it.
- **It catches a broken value head.** With every sign flipped, F-447's head would read 1.63, and a head that always says "draw" 0.82. F's own nets
  436–447 moved by 0.010 to 0.014 from one generation to the next. M-447 and F-447 lie 0.05 apart after 48 generations under
  different searches. So a sound B should stay far below the limit.
- **It does not catch a loss of strength.** In the loop's one real collapse, arm K lost
  [258 Elo in generation 15](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md), and this number would have read only 0.14 (raw nets, computed in
  the review). No alarm in this run would see such a collapse of B. The panel would, if it lasts to the nets that are read.
- **When an arm ends early**, A and the other arm go on unchanged, and its later jobs are skipped. A rejected generation stays on disk, unsealed, with the
  reason, and its time counts as lost.
- **The generation that ended an arm is not among the nets read.** A rejected generation is never sealed. A stop is judged after its generation
  is sealed, and that generation is left out all the same, from the nets, from the count below and from the arm's time. So the reading is about
  the arm before its fault.
- **An arm that ended early is read only with enough generations: at least 24 for B and 15 for H**, half of what is registered. It is read at the last
  four of them, at equal time against A. With fewer it is UNREAD, which is not a loss. The word may be any of the four, but the arm does
  not become the main line. Continuing it needs its own registration.

### Other work while the run is live

Time decides which nets are read, and other work slows generations. In VO, other GPU jobs cost F 3,957 s and M 2,840 s, about three
generations of F in the deciding reading. In VP they would not hit the lines equally either: collecting is about 85% of H's generation and 74% of A's.
So from the claim to the end seal:

- **No other process uses the GPU.** No strength match, no test, no measurement.
- **Other CPU work runs only at nice 15 or more, and on at most 6 cores in all.**
- **No large files are moved** on the run's disk.
- **A breach is written down** with its times and with the generations that ran beside it. It does not change the rule: the real times decide, and the
  match at [the undisturbed pace](#deciding-yardstick) stands beside them.

### Written down on the way

After rounds 2, 12, 24 and 36 the operator writes down each line's elapsed time, its rate of wrong resignations, and for A and B the drift
stop's number and the plain mean of v. No number there calls for a change.

## Before the launch

1. This record is merged.
2. The code pull request is merged after its own review. It must contain:
   - every value of the block above, tied to this record by `tests/test_vp_record.py`;
   - a walk of **all three lines through the real phase code on the CPU with a tiny net**, with B's blended target and H's searches
     (`tests/test_vp.py`, `test_every_line_walks_the_real_phase_code_on_a_tiny_net`);
   - tests that each cause that ends an arm ends only that arm, **also after a resume**: a rejection, the false-resignation stop and the drift stop;
   - a test that B's proof fails when the search value is dropped on its way to the loss;
   - VO, VN and VM still checked at their own resignation threshold of −0.9.
3. No other job holds the GPU.
4. The claim's own CPU checks pass at the pinned revision (`before-permit`, below).
5. **Free disk: what the claim computes, about 138 GiB, and never less than 120.** That is three copies of F's lineage (6.24 GiB each), 640 MiB for each of
   125 generations, 1.3 GiB for the rest, and the 40 GiB below which the run pauses. The operator looks at it right before the claim, because other work
   uses the same disk.

### The smoke is waived

**No pre-launch smoke is run, and none has passed.** The coordinator waived it on 2026-12-21, on the condition of the CPU walk above. The reason: the
first generation of each line is the smoke. They are the first, second and fifth jobs, and they show the same faults within about 40
minutes.

What a failure there costs:

- **In A:** the run ends. Lost are the permit, the run's name, about 19 GiB of copies and up to 40 minutes. VO's results are not touched.
- **In B or H:** that line ends, and A and the other line go on, unless the restart rule is used.

### The restart rule

The coordinator may start the run again from F-447, under a new name, without a new registration. All of this must hold:

1. **A live proof rejected a generation of round 1 or 2.** A stop is no reason, and no loss or other number is one either.
2. **It is decided before round 3.** The operator sets the pause marker as soon as the rejection is seen, so that no generation of round 3 is sealed before the
   decision. If one is, the run goes on without the arm.
3. **At most once.**
4. **Every registered value stays as it is.** There is one exception. If H missed only the bound of 1.25 on evaluator calls, with the right visit totals,
   then the fault is that bound (`CALLS_MORE`), and only this value may be set anew. It checks a setting and enters no reading.
5. **The reason and the fix are written down first**, in a dated note in this record, before the new claim.

No strength result exists by then, so no score can influence the choice.

### Commands of the run

`ROOT` is a clean worktree at the pinned revision, `CPU_PY` a CPython 3.13 with CPU-only PyTorch, `VO` the sealed run `VO-20261220`, `VO_END` its
end seal `f1b62813e7df1665fe39de9d664bccffefb8f96f886d8e782ca53c34dccdb9f4`, `VO_PANEL` its `fixed` panel, and `VO_DECISION` the hash of that
decision, `d2d0c544338218ee35dfb513083002ee80c2ff7449e018f3e07dfdd12ed79bec`. The run is named `VP-<YYYYMMDD>`.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vp_operator.py" before-permit --run "$NEW_RUN" --bank "$BANK" --gpu-python "$PY" --vsc "$VSC" \
  --parent "$VO" --end-sha256 "$VO_END" --decision "$VO_PANEL/decision.json" --decision-sha256 "$VO_DECISION" > "$CHECKED"
```

```sh
"$CPU_PY" -IB "$ROOT/scripts/vp_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vp_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vp_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

`before-permit` starts nothing and writes nothing but its output, whose `permit` is the content of the permit. The run checks its parent again at
every `run`, `resume` and `verify`: VO's seals, its lines as registered, its decision recounted from the sealed games, and that the decision names F.

### First generations

Read A-448, B-448 and H-448 as soon as each is sealed. The command prints what the live proofs showed for each line's first two generations. The job and
the supervisor have checked the same values, so this confirms and does not gate.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vp_operator.py" first --run "$RUN"
```

| | A-448 | B-448 | H-448 |
|---|---|---|---|
| Processes | 6 | 6 | 4 |
| Searches, full / fast | 100 / 16 | 100 / 16 | 200 / 32 |
| Floor, target batch, topk | 2.0, 64, 16 | the same | the same |
| Resignation threshold | −0.93 | −0.93 | −0.93 |
| Value mix | 0.0 | 0.5 | 0.0 |
| Rows on which the loss saw a search value | – | 100% expected, at least 98% | – |
| Value loss against A-448's | – | more than 0.00001 apart | – |
| Evaluator calls against F-447 | about 1 | about 1 | 1.7 to 2.1 expected |
| Elapsed seconds, undisturbed (from VO's and VN's code, so probably too high) | about 387 | about 387 | about 650 |

A-448 and B-448 start from the same net, openings and seeds, and B changes only the training. So their games should be the same. A difference is
written down and explained before any arm is read.

## What must stay on disk

Until this run has ended, been verified and been read, unchanged and at their paths:

| What | Read by |
|---|---|
| The VO run directory, whole | the parent check, the copies of F's lineage, the panel (F 444–447) |
| VO's `fixed` panel directory, whole, pilot included | the recount of VO's decision |
| In the scratch bank: the `openings_ladder3` book, the Stockfish binary, the stored reference results | the recount, and this run's panel |
| In the scratch bank: the new book `openings_vp/vp_2400.jsonl` | this run's panel only |
| In the scratch bank: `run_VLRQ` generation 247; and `VSC-20261216` | the identity collect |
| The training openings file that the manifests name | every generation |
| The permit and its `.used` file, the pinned worktree, both interpreters, the Syzygy tables | every command |

VO's `stock` panel, VN's run and panel, VK and VM are not read by VP. (VO's own `verify` may still need its parent.)

## Recovery

- **A pause or a crash:** `resume` continues at the first unsealed job, whichever line it belongs to.
- **A terminal stop:** VO's files are never written to. Under [the restart rule](#the-restart-rule) a corrected run forks F-447 again into a new
  `VP-<date>` directory under a new permit. Any other new run needs its own registration. The main line is then A from its last sealed generation. Such a
  run has no end seal, and VP's own parent check accepts only a sealed parent, so the next run's code has to bind that generation by its receipt.
- **After the run**, `verify` prints for every line the generation from which it can be continued.
- **If an adopted change turns out wrong later**, A-495 stays on disk as the unchanged main line. It is kept until the next run has been read.

## Confounds

- **A is not exactly F continued.** Its resignation threshold is tighter, its rows carry no Stockfish labels, and the code is newer. All three hold
  for every line, so they do not touch B − A or H − A. They do touch A's progress over F.
- **What is newer in the code since VO's revision.** Bookkeeping during play (#2062, #2083), faster reading of the shards (#2081), a leaf's input planes
  written once (#2085), tablebase probes in C (#2086), and the scan for decided games and the resignation check on the native board (#2092). Each was
  merged with a check that games and rows stay the same. Besides these: no Stockfish labels (#2088) and no resume files (#2091). This list is
  as of 2026-12-21, and the launch note adds what is merged later. So VP's seconds a generation cannot be compared with VO's.
- **H's cost ratio of 1.69 comes from VN's and VO's code.** If the part of a generation that does not depend on the searches shrinks, the ratio rises, and H's 29
  generations take longer than A's 48. The time match absorbs that by reading H at an earlier generation.
- **B changes two things at once:** what the value target says, and how noisy it is. The head's rate and the value weight were tuned for the
  noisier target. The run does not separate these.
- **B's games change too.** After its first generation, B's own net plays them. Its rates of resignation, its game length and its draws may move.
- **H differs from A in searches, in process count and in the sharpness of its policy targets.** At a fixed `c_scale` more visits make a sharper
  target. No line isolates one of these.
- **Equal time holds at the last of the four nets.** H's nets lie further apart in time, so averaged over the four H has had a little less time than A.
- **Elapsed time is this machine's.** In VO, other jobs slowed some generations to twice their time and more. They are
  [ruled out here](#other-work-while-the-run-is-live), and the interleaving spreads what is left over the lines, but not perfectly.
- **The new openings are of one kind:** 8 human moves, evaluated at 0 to +59. The old book also had 2-move lines and more one-sided ones. All lines
  play the same openings.
- **VO's second panel is not read here.** It plays M and F with the old search, and it was still running when this was written. By VO's rule it does not
  change the main line.

## What this run cannot show

- **That H wins in the long run.** A generation of H costs 1.69 times one of A. If gains go on with the logarithm of the generation count, about 160 Elo for
  each factor of e, that cost is worth about −84 Elo in the end. This reading charges only about 6 of them. That is why H is
  adopted only on a CLEAR GAIN. **Every verdict on H must say this beside the result**, and a run that continues H must plan for it.
- **That B is better**, when it is taken on NO CLEAR GAIN. That is a preference.
- **Which part of a change helped**, or whether another mix (a quarter, three quarters) or another number of searches would do better.
- **Whether B and H add up.** No line has both.
- **Strength at other depths or against other engines.** Stockfish at two node counts is the only opponent. A strength claim needs both 100 and 256 outside
  their error bars.
- **Repeatability.** One run, one seed, one fork a line.

## Budget

| | GPU hours |
|---|---:|
| Lines: 96 generations at 381–400 s and 29 at 641–680 s | 15.3–16.1 |
| The same at VO's average pace, with other jobs beside it | 19 |
| Identity collect | about 0.1 |
| Pilot, 12 to 24 cells | 0.3–0.7 |
| Panel, 128 cells at least (A, B, H and F 444–447) | 4.7 |
| Panel, if A is read at up to two more fours of nets because of the time match (192 cells) | 7.0 |
| **Total, undisturbed** | **20.4–23.9** |

Wall limit: 96 hours from the claim. The design note estimated 14.5 hours for the lines and 5.5 for the panel.

## Where the numbers come from

- **F's times, rates, calls and scores:** the sealed files of `VO-20261220` and its `fixed` panel. The `stock` panel was not opened.
- **H's cost:** the end seal of `VN-20261219`.
- **The resignation table:** the stored roots and game records of F's generations 400–447. The value of each full move is stored, so the rule can be replayed at
  any tighter threshold on the games that were played on. The extra length assumes that resigned games would have gone on like those.
- **B's shares of rows:** the training step's own `prepare_targets` on F's sealed rows.
- **The Stockfish comparison of values:** the design note of 2026-12-21, exploratory and not registered.
- **The targets of 200 searches:** the [CPU check](2026-12-21-net-size-and-search-budget-cpu-checks.md) of 2026-12-21, 797 positions, exploratory. Its
  word is unresolved.

## Amendment of 2026-12-22: the run goes on as `VP-20261222`

**What happened.** `VP-20261221` paused at 04:20, 8.6 hours after its claim. Its job A-472 had played all 3,840 games of its generation. The
learn step then refused to train: one game id stood in the collects of 471 and of 472. A and B were sealed through 471 (24 of 48
generations each), H through 461 (14 of 29).

**The check was wrong, not the data.** It is there to catch a collect that is a copy of another. But a game id is a hash of the opening, the moves
and the result, so the same game played twice has the same id. The corrected check takes one id for two games when their records name two
different places in the deal, whether in two collects or within one.

- **Generation 472 is where the large training book starts over.** It has 143,274 openings, and a generation uses about 3,650 of them. Each
  pass has its own order, so openings from the end of one pass can return at the start of the next.
- **Two neighbouring generations share a few openings there, in every line.** 71 of the 3,840 openings of generation 472 were also in 471, and
  25 come twice within 472 itself. B-472 and H-472 draw the same openings as A-472. Earlier passes did the same: VO's lines shared 94 at
  generation 433.
- **From one shared opening, two nets played the same game:** ten half-moves, with 2 training rows in 471 and 3 in 472, at other places in the two
  deals. Over the 472 generations of this lineage it is the only game that two neighbours have in common.

**Why this run cannot simply resume.** A collect is deterministic, so the replay fails again, and the second failure of one job ends the
run for good. The [restart rule](#the-restart-rule) covers rejections of rounds 1 and 2 only. So this is its own registration.

**It is blind to results.** No panel game of any VP net has been played. Known so far are only the health lines of the jobs, such as losses, resignations,
drift readings and times. None of them led to this decision: the cause is the false alarm alone.

### What goes on, unchanged

The same three lines, from their last sealed generations to the registered ends: A-495, B-495 and H-476. The [registered
values](#registered-values), the schedule, the stops, the caps, the reading and the outcome table stay as they are. **It is read as one run** of
48, 48 and 29 generations that lies in two directories.

| | |
|---|---|
| **The code** | The old revision `2a10aef1f` with two additions: the corrected check, and the code that continues the run. Everything that main has gained since then stays out, so that the pace does not change in the middle of a reading at equal time |
| **Nets and data** | Each line starts from a copy of its last sealed generation with its whole lineage, checked file by file, as VP itself started from F-447 |
| **Time** | Counted from generation 448. The job times of the first part count as they were recorded. The failed A-472 (317 s) is a lost attempt, in no total. The hours between the parts are not job time |
| **The 96 hours** | Run on from the first claim, 2026-12-21 19:45. There is no new budget |
| **Failures** | A-472 has failed once. A second failure of it ends the run, and so does the fourth failure in both parts together |
| **False resignations, drift** | Counted and compared across the seam: from the fork, and against the last net of the first part |
| **Identity collect** | Runs once more. It shows that the new revision plays as the old one did |

### What is bound, so that nobody can choose anything at the seam

- **Which run, and where.** `CONTINUES` above names the run, the digest of its start record and of all its records, the last generation of each line
  and the failed job. The claim accepts nothing else, and no copy of that run in another place. It also compares every field of the start
  record with the first part's, apart from the run's own ones (paths, times, revision and builds).
- **One continuation.** `CONTINUES` also names the second part, `VP-20261222`, beside the first. When that run has ended for good, no
  third directory can go on from the first part with a new failure count.
- **Every record of the first part**, in the one registered digest: its start record, attempt, job records and logs, identity collect and drift readings, the receipts of all 62
  generations, and every file of the failed one. `run`, `resume` and `verify` each compute it again.
- **Every generation of the first part** is audited again by the code that audited it before, against the first part's own start record.
- **The discarded collect.** A-472's games stay where they are and are never trained on. The new A-472 plays from the same net, openings and
  seeds, and **its games must be the same, byte for byte**. If they are not, it is rejected before any training, and the run ends.

`VP-20261221` and its worktree stay as they are, as evidence. They are only read, and its supervisor's lock is held, so it cannot be
resumed while the second part runs. `verify` needs both directories, so both must stay on disk.

### What else the seam changes

- **The two parts are two processes of work with hours between them.** Other jobs used the GPU in that time. That touches no job time.
- **The new check can let a real copy pass** only if the copy gives its games other places in the deal and shares at most eight of them. Nothing in this
  loop makes such a copy.

### Command

`FIRST` is the directory of `VP-20261221`. The rest is as [above](#commands-of-the-run), at the new revision; `run`, `resume` and `verify` are the same
commands.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vp_operator.py" --continues "$FIRST" before-permit --run "$NEW_RUN" --bank "$BANK" --gpu-python "$PY" --vsc "$VSC" \
  --parent "$VO" --end-sha256 "$VO_END" --decision "$VO_PANEL/decision.json" --decision-sha256 "$VO_DECISION" > "$CHECKED"
```

### The panel, with two worktrees

The panel is the registered one: the same cells, openings, opponent, pilot, rule and words. `RUN` is the directory of `VP-20261222`. A net up to the
seam is read from the first part, by the receipt that the end seal holds.

**The games are played by the run's own pin.** `W` is a clean worktree at the revision of `VP-20261222`, as the [registered block](#commands) says.
So the player, its search and its compiled modules are those that the second part's collects used. Against the first part's pin only the corrected check and
the continuation differ, and the runner uses neither. Main's later changes to the evaluator and the search code stay out. The audit refuses every cell whose settings
name another revision, and the decision file says which one it was (`played_at`).

**The panel's code comes from another worktree, `T`.** The pin's own panel code reads one directory only and refuses the second part's nets. `T` is a clean
worktree at a revision of main that holds the change for two directories. It names the cells, checks them and writes the decision, and plays
nothing.

**The games have the GPU to themselves.** The runner at the pin knows no sharing: its gate refuses to start while any other process holds the card. The panel
code on main does not ask for sharing either, for this run.

The block is the registered one with `T` added in four places. The added third line stops it before any game when `W` is not at the run's revision.

```bash
set -euo pipefail
: "${W:?}" "${T:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" && -z "$(git -C "$T" status --porcelain)" ]]; mkdir -p "$O"
[[ "$(git rev-parse HEAD)" == "$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['revision'])" "$RUN/start.json")" ]]
P() { PYTHONPATH="$T" "$PY" "$T/scripts/vp_panel.py" "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
cell() {  # cell <label> [rungs-json]: skip if sealed; retry a clean gate refusal; stop on any other failure
  local label=$1 rungs=${2:-} d args n k log rc
  if [[ $label == pilot_* ]]; then d="$O/pilot/$label"; else d="$O/cells/$label"; fi
  [[ -e "$d/DONE" ]] && return 0
  args=$(P argv --label "$label" ${rungs:+--rungs "$rungs"})  # a plain assignment: set -e stops on failure
  mapfile -t A <<< "$args"
  for n in $(seq 1 30); do
    k=0; while [[ -e "$O/$label.$k.log" ]]; do k=$((k + 1)); done  # never overwrite an earlier run's log
    log="$O/$label.$k.log"; rc=0
    PYTHONPATH="$W" "$PY" -Bsu scripts/bt4_node_odds_match.py "${A[@]}" > "$log" 2>&1 || rc=$?
    if (( rc == 0 )); then P seal --label "$label" ${rungs:+--rungs "$rungs"}; return 0; fi
    if (( rc == 8 )) && ! compgen -G "$d/games_*" > /dev/null && ! compgen -G "$d/settings_*" > /dev/null; then
      sleep 20; continue  # refused at the gate before any work: not an attempt
    fi
    echo "cell $label: exit $rc (log $log); left unsealed, stopping" >&2; exit 1
  done
  echo "cell $label: GPU gate refused 30 times; rerun the block later" >&2; exit 1
}
next() { P pilot | "$PY" -c "import json,sys;print(json.load(sys.stdin)['$1'].get('next',''))"; }
plan() {  # plan pilot <depth> <rung> | plan panel <rungs-json>: the registered labels, in order
  cd "$T"; PYTHONPATH="$T" "$PY" -c "import json,sys;from pathlib import Path;from scripts import vp_panel as v
s=v._start(Path(sys.argv[1]), dict(v.START_RUNG), sys.argv[2])
rows=v.pilot_rows(s, sys.argv[4], sys.argv[5]) if sys.argv[3]=='pilot' else v.plan(s, json.loads(sys.argv[4]), v.search_of(Path(sys.argv[5])))
print(' '.join(r['label'] for r in rows))" "$RUN" "$END" "$@" "$O"
}
# Before any game: the time match from the end seal. A contrast unread on time stops the block here (exit 1); rerun
# with TIMES_READ=1 once its amendment, or the decision to leave it unread, is registered.
[[ -n "${TIMES_READ:-}" ]] || P times
# Pilot: play the cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    labels=$(plan pilot "$s" "$rung")
    for label in $labels; do cell "$label"; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: every registered cell, then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

## Verdict on 2026-12-22

**The main line stays A. Neither change qualifies.**

No question about H goes to the owner ([why](#the-owners-question-on-h)).

**What has to stand beside every result of H.** A generation of H took 1.70 times as long as one of A. If gains keep following the logarithm of
the generation count, that costs H about 85 Elo in the long run. This reading at equal time charges only about 7 of them. So no word on H
below is a word about the long run.

**What the [registered table](#what-each-outcome-leads-to) gave**, from the decision file: `next_main_line` A, `basis` "no arm ahead", `test_on_top` nothing,
`owner_decides` nothing.

| Contrast | Generations | 256 simulations, against 1,024 nodes | Word | 100 simulations, against 768 nodes | Word |
|---|---|---:|---|---:|---|
| **B − A at equal elapsed time (256 decides)** | 490–493 / 492–495 | **−6.00 [−27.09, +15.09]** | **NO CLEAR GAIN** | +0.13 [−20.77, +21.03] | NO CLEAR GAIN |
| **H − A at equal elapsed time (256 decides)** | 472–475 / 492–495 | **−11.47 [−32.33, +9.40]** | **NO CLEAR GAIN** | −13.39 [−34.28, +7.50] | NO CLEAR GAIN |
| A − F, the main line's progress (reported) | 492–495 / 444–447 | +37.97 [+17.16, +58.78] | CLEAR GAIN | +33.28 [+12.13, +54.42] | CLEAR GAIN |
| H pooled with VN's H (reported) | – | +2.1 [−12.7, +16.9] | none | – | – |

The intervals are the registered bound, 1.96 · √(SE² + 50), about ±21 Elo per contrast. Every reading has 1,600 opening pairs a side. The four blocks each compare one net with one net:

| Contrast | Differences of the four blocks | SD of the blocks | SE | Plain ±1.96·SE | First half of the openings | Second half |
|---|---|---:|---:|---|---:|---:|
| B − A, 256 | −14.4 / +18.1 / −10.5 / −17.3 | 16.3 | 8.11 | [−21.90, +9.90] | −18.1 | +6.3 |
| B − A, 100 | −17.2 / +14.1 / −10.1 / +13.7 | 16.2 | 7.98 | [−15.51, +15.78] | −3.9 | +4.3 |
| H − A, 256 | −22.6 / +2.2 / −5.0 / −20.5 | 12.0 | 7.96 | [−27.07, +4.14] | −21.0 | −1.9 |
| H − A, 100 | −26.5 / −11.2 / −22.5 / +6.6 | 14.8 | 7.98 | [−29.03, +2.25] | −10.7 | −16.3 |
| A − F, 256 | +55.6 / +29.2 / +23.9 / +43.1 | 14.3 | 7.92 | [+22.45, +53.49] | +50.6 | +25.3 |
| A − F, 100 | +42.8 / +27.5 / +36.4 / +26.5 | 7.7 | 8.15 | [+17.31, +49.24] | +27.6 | +38.9 |

| Line, generations | Scores of the four at 256 | Score at 256 | Scores of the four at 100 | Score at 100 |
|---|---|---:|---|---:|
| A, 492–495 | 0.6356 / 0.5875 / 0.6131 / 0.6431 | 0.6198 | 0.4525 / 0.4244 / 0.4556 / 0.4294 | 0.4405 |
| B, 490–493 | 0.6162 / 0.6125 / 0.5988 / 0.6200 | 0.6119 | 0.4281 / 0.4444 / 0.4412 / 0.4487 | 0.4406 |
| H, 472–475 | 0.6050 / 0.5906 / 0.6062 / 0.6156 | 0.6044 | 0.4150 / 0.4088 / 0.4238 / 0.4387 | 0.4216 |
| F, 444–447 | 0.5587 / 0.5463 / 0.5800 / 0.5844 | 0.5673 | 0.3925 / 0.3862 / 0.4044 / 0.3925 | 0.3939 |

### The time match

- **B − A is matched.** The smaller total, t\*, is 4.85 hours of job time from the fork. B is read at B-493 (4.79 h) and A at A-495
  (4.85 h). The gap is −1.06% of t\*, and the limit is 10%.
- **H − A is matched.** t\* is 4.85 hours. H is read at H-475 (4.80 h) and A at A-495 (4.85 h). The gap is −1.01% of t\*.
- **What a generation cost:** 355 s for A, 365 s for B and 604 s for H (medians). So B took 1.03 times and H 1.70 times A's time. The
  registration planned 1 and 1.69.
- **At the undisturbed pace** (every generation at its line's median time) the rule would name B's 491–494 and A's 492–495 for B − A. The real times
  decide.
- **At the undisturbed pace** the rule would name the same nets for H − A.
- **With every lost attempt charged** to its line, the rule would name B's 491–494 and A's 492–495 for B − A and H's 473–476 and A's 492–495 for H − A. The lost attempts are 317 s on A. By the registration such time is in no total.

### The opponent and the validity bands

- **Pilot at 100 simulations** (openings 1600–1799, 400 games a net): against 768 nodes A / B / H scored 0.445 / 0.475 / 0.394. Every net scored inside 0.30 to 0.70 at 768 nodes, so
  that opponent was taken.
- **Pilot at 256 simulations:** against 1,024 nodes A / B / H scored 0.574 / 0.626 / 0.578. Every net scored inside the band at 1,024 nodes, so that opponent was taken.
- **Every planned cell of the panel is sealed.**
- **Every score that was read lies inside the bands:** each line's between 0.25 and 0.75, each block's between 0.10 and 0.90.

### B, the blended value target

**256 simulations, deciding: NO CLEAR GAIN, with a point at or below 0.** B − A is −6.00 [−27.09, +15.09] Elo. B is not shown to be weaker, and there is no
sign that it is stronger.

**100 simulations, reported: NO CLEAR GAIN**, +0.13 [−20.77, +21.03] Elo. It changes nothing.

**B does not qualify**, because its point is not above 0.

### H, the deeper search

**256 simulations, deciding: NO CLEAR GAIN, with a point at or below 0.** H − A is −11.47 [−32.33, +9.40] Elo. H is not shown to be weaker, and there is no
sign that it is stronger.

**100 simulations, reported: NO CLEAR GAIN**, −13.39 [−34.28, +7.50] Elo. It changes nothing.

**H does not qualify**, because its point is not above 0.

**Pooled with VN's H** (reported): +2.1 [−12.7, +16.9] Elo, an interval that includes 0. It changes no word. VN's reading was followed up because it was positive, so the
pooled number is on average too high.

### Which line goes on

**The main line stays A, continued from A-495.** Neither arm is ahead in a way that counts by its rule (`basis` "no arm ahead").

### The owner's question on H

There is none: H's point is not above 0.

### Line A against F

A's last four nets against F 444–447, the nets it started from. This decides nothing. By the logarithm of the generation count, 48 generations are worth about +16 Elo, and this
bound would call a true +16 a CLEAR GAIN only about one time in three.

**256 simulations: CLEAR GAIN**, +37.97 [+17.16, +58.78] Elo. A's last four nets are clearly stronger than the nets it started from. That compares the end with the start and says nothing about the way between.

**Compared with the forecast.** Fitted to the main line's earlier readings from generation 79 on, the logarithm forecasts +15.6 ± 3.5 Elo for these 48 generations. The reading is +37.97 [+17.16, +58.78]. That is
+22.4 ± 21.1 more, just at the edge of what chance gives. The ±3.5 covers only the slope of the logarithm. With the shape of the curve left free as well, the same readings forecast about +17 [+10, +25]. This does not show that growth has sped up:
it is one reading over one stretch, and single stretches scatter widely. **Nobody should plan on faster growth because of it.** Line M, with the old search,
read −0.4 [−21.2, +20.3] over the 48 generations before ([VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md)). A also differs from F in the resignation at −0.93, the missing Stockfish labels and newer code.

**100 simulations: CLEAR GAIN**, +33.28 [+12.13, +54.42] Elo.

### Dated notes: pauses, refusals and slow generations

**What the time match counts.** It adds up the job times of the sealed generations, whatever slowed them. Waiting at the GPU gate, pauses, the audit after a resume and failed
attempts are in no total. A second on A gives both arms more time and leans towards them. A second on an arm leans against it.

| When | What happened | Job time it cost | Leans | In the match? |
|---|---|---|---|---|
| 12-21, 19:46–20:09 | **A foreign job held the GPU** when the run started (work of the owner's, not of this project). About 23 min lost, with 23 refusals before the identity collect | none: no generation had begun | – | no |
| 12-21, 20:15 to about 22:50 | **The first eight rounds ran slow, A above all.** All eight of A's generations (374 to 430 s) took longer than its slowest later one of the first part (371 s). B was slow mainly in B-448 and B-449 (179 s of its excess), H in its first three (708, 712 and 676 s). Other CPU work of this project ran beside them, with tens of GB of passing test data on the same disk. It was noted that evening: A made 6.8% fewer rows a second than VO's undisturbed F. The files do not prove the cause | A 448–455 +398 s (14%), B 448–455 +244 s (8%), H 448–451 +280 s (12%), against the median of the line's later generations in the first part | towards the arms: A was slowed most | **yes** |
| 12-21, 20:48–20:50 | Refusals before H-448, by the owner's job: 5 | none | – | no |
| 12-21, 23:41 | The owner's job was seen with 26.5 GB of the card's memory, before H-453. Refusals before H-453: 5 | none that can be seen: H-453 took 592 s, and the line's later median in the first part is 606 s | not known | **yes**, whatever it cost |
| 12-22, 02:51–02:55 | Refusals before H-459, by the owner's job: 6 | none | – | no |
| 12-21 to 12-22, overnight | Single slow generations: B-457 (407 s), B-467 (416 s), H-456 (655 s), H-459 (656 s). Cause unknown | 36, 45, 49 and 50 s above the line's later median | against the arms | **yes** |
| 12-22, 04:20 | **A-472 failed after its collect** ([a false alarm](#amendment-of-2026-12-22-the-run-goes-on-as-vp-20261222)). The run paused | 317 s of a lost attempt, on A | charged, it would lean towards the arms | no; the panel prints what charging it would change |
| 12-22, 04:20–06:41 | **The seam.** The correction, its review, the claim of the second part and its audit. A training job of this project used the GPU meanwhile. It ended at 06:33, 18 min after the second part's claim, while only the audit ran | none | – | no |
| 12-22, 06:41–07:20 | The first generations after the seam ran slow. An archive check of this project (until 07:29) and its tests ran beside them. The files do not prove that they were the cause | A 472 and 473 +88 s, B 472 and 473 +28 s, H-462 +33 s, against the median of the later ones | towards the arms, a little | **yes** |
| 12-22, about 07:20–07:28 | **A-474 was slowed by our own disk work** (audits timed on files that were not in memory) | 452 s, against 384–392 s before it and a median of 344 s after it: 59 to 107 s too long | towards the arms | **yes** |
| 12-22, about 07:28–07:37 | **B-474 was slowed by our own disk work** (the same, and tens of GB of small test files written and deleted) | 544 s, against 367–379 s before it and a median of 359 s after it: 165 to 185 s too long, nearly all of it in the collect (459 s instead of about 287) | against B | **yes** |
| 12-22, from about 07:08 | **A CPU job of the owner's on about seven cores.** With our own work that is more than the registered six | none that can be seen: from 475 on A took 344 s (median), and 346 s in its last eight before the seam | not known. The registration expects other work to hit the lines unequally: collecting is about 85% of H's generation and 74% of A's | **yes**, whatever it cost |
| 12-22, about 09:57–10:45 | **Refusals before H-468**, by the owner's job: 30. Pause at 10:28. The automatic resume at 10:29 was refused as well, because a monitoring command of the coordinator's named the run's folder. The cause was removed with the owner's consent. Resumed at 10:31, then 14 min of audit | none | – | no |
| 12-22, 12:36–12:43 | **A-489** ran beside a text search of this project over many files (about 2 min, around 12:41) | 356 s, 10 s above the median of A's second part | towards the arms | **yes** |
| 12-22, 13:11–13:34 | **A-491, B-491 and H-473** ran beside CPU work of this project (five jobs of one core each) and the owner's CPU job. The files do not prove that this was the cause | A-491 375 s (+28), B-491 369 s (+10), H-473 620 s (+24), each against the median of its line's second part | A-491 towards the arms, the other two against them | **yes** |
| 12-22, 14:02–14:22 | **B-493, A-494 and B-494** ran beside CPU work of this project (five cores). Not proven as the cause either | B-493 367 s (+8), A-494 369 s (+22), B-494 387 s (+28) | A-494 towards the arms, the other two against them | **yes** |
| 12-22, 14:21–14:55 | **H-475 and H-476** ran beside CPU work and test runs of this project. Not proven as the cause either | H-475 655 s (+58), H-476 616 s (+20) | against H | **yes** |

- **Refusals in all:** 88 starts were refused, 77 minutes with the waits after them. By job: the identity collect of part 1 23, H-448 5, B-450 2, A-452 6, B-454 2, A-456 4, H-453 5, H-459 6, the identity collect of part 2 5, H-468 30. No generation was played twice for one, and none is in a total.
- **Breaches of [the rule for other work](#other-work-while-the-run-is-live):** the disk work beside A-474 and B-474 and on the first evening, the archive check, the CPU work beyond six cores,
  the foreign GPU jobs, and the 18 min in which our own training job still held the GPU after the second claim. By the registration a breach is written down and changes no rule.

**The pace across the seam.** Median job times of the generations next to it:

| Seconds | A | B | H |
|---|---:|---:|---:|
| Last eight of the first part | 346 | 367 | 609 |
| All of the second part | 347 | 359 | 597 |
| Change | +0.2% | −2.1% | −2.1% |

The new revision differs from the old one only in the corrected check and the continuation, so a change of pace should come from the machine. The match counts it.

**What the slow generations changed.** The same rule was applied again with other job times (computed for this verdict, deciding nothing):

| Job times | B − A would read | H − A would read |
|---|---|---|
| As they were | B 490–493 against A 492–495 | H 472–475 against A 492–495 |
| A-474 and B-474 at their lines' medians | B 491–494 against A 492–495 | H 472–475 against A 492–495 |
| The first eight rounds and the first generations after the seam at their lines' medians too | B 490–493 against A 492–495 | H 472–475 against A 492–495 |
| Those from A-489 on (A-489, 491, 494, B-491, 493, 494, H-473, 475, 476) at their lines' medians too | B 490–493 against A 492–495 | H 472–475 against A 492–495 |

**Only B's four nets depend on this.** With A-474 and B-474 at their medians, B 491–494 would have been read. With the earlier slow generations at their medians too, the rule names the real nets again, and the last ones change nothing. A's and
H's nets are the same in every row. [The undisturbed pace](#the-time-match) takes every generation at its median. The expected effect is small: by the logarithm of the generation count, one generation of any line is worth about a third of an Elo point here. The number
itself can still differ by several Elo, because other nets give another number. The 50 in the bound is there for that.

### Written down after rounds 2, 12, 24 and 36

| After round | Job time A / B / H, s | Wrong resignations A / B / H | Drift of A / B | Mean of v, A / B |
|---:|---|---|---|---|
| 2 | 815 / 921 / 708 | 1.88% / 1.22% / 0.76% | 0.013 / 0.011 | 0.109 / 0.111 |
| 12 | 4,674 / 4,732 / 4,509 | 0.94% / 0.55% / 1.12% | 0.010 / 0.010 | 0.112 / 0.108 |
| 24 | 8,908 / 9,196 / 8,846 | 0.99% / 0.58% / 1.14% | 0.010 / 0.009 | 0.122 / 0.113 |
| 36 | 13,214 / 13,650 / 13,017 | 0.96% / 0.53% / 1.03% | 0.011 / 0.010 | 0.112 / 0.117 |
| 48, the end | 17,442 / 18,007 / 17,882 | 1.04% / 0.52% / 1.07% | 0.010 / 0.009 | 0.114 / 0.112 |

No number here called for a change, and none was made.

The largest drift was 0.015 (A-448) for A and 0.012 (B-460) for B; the stop is at 0.3. The largest lower 95% limit of the wrong resignations was
0.99% (after A-449); the stop is above 2.5%.

### The live proofs

Every sealed generation passed all of its [live proofs](#live-proofs), in its own job and again in the supervisor. Over all generations of each line:

| | Required | A | B | H |
|---|---|---:|---:|---:|
| Stored targets equal at the floor of 2.0 | at least 99% | 100.0% | 100.0% | 100.0% |
| Rows that tell the two searches apart | at least 10% | 47–54% | 50–55% | 43–50% |
| Full rows with exactly the line's count of visits | at least 95% | 99.85–99.92% | 99.85–99.90% | 99.80–99.86% |
| Evaluator calls a move, over F-447's | A, B 0.8 to 1.25; H above 1.25 | 0.98–1.01 | 0.98–1.01 | 1.69–1.72 |
| Value mix | 0 / 0.5 / 0 | 0 | 0.5 | 0 |
| Rows with the kept move's value | at least 98% | – | 98.90–99.01% | – |
| Rows on the stored search value instead | at most 2% | – | 0.81–0.95% | – |
| Rows whose target moved by more than 0.05 | at least 50% | – | 85.1–86.0% | – |
| Rows on which the loss saw a search value | at least 98% | – | 100.0% | – |

- **A-448 and B-448 played the same games**, as expected (sha256 `fa3f70d6…4aa33` for both). Their value losses were 0.7702 and 0.7822, so the blend reached the loss.
- **The seam holds.** The second part's A-472 played the same games as the discarded one, byte for byte (sha256 `d7690121…3f893f0`).
- **H's 32 fast searches are set, not proven**, as registered. It made 1.69–1.72 times F-447's evaluator calls, at the lower end of the expected 1.7 to 2.1.

### Losses, targets and resignation (deciding nothing)

| Mean over the line's generations | A | B | H |
|---|---:|---:|---:|
| Entropy of the policy target | 0.484 | 0.493 | 0.450 |
| Held-out policy loss, averaged weights | 1.236 | 1.196 | 1.365 |
| Held-out value loss against the result, averaged weights | 0.798 | 0.789 | 0.795 |
| Training value loss, against the line's own target | 0.762 | 0.780 | 0.763 |
| Rows a generation | 73,436 | 75,286 | 73,149 |
| Drawn games | 13.7% | 14.2% | 14.5% |
| Games resigned | 57.9% | 55.8% | 58.8% |
| Resigning would have been wrong | 124 of 11,922, 1.04% | 59 of 11,451, 0.52% | 79 of 7,366, 1.07% |

**The losses do not compare the nets.** Each is measured on the line's own new games and against its own targets.

### Validity

- **Run.** `VP-20261221` from 2026-12-21 19:45 (62 generations, main commit `2a10aef1f28848d73898d1c4953716d6c1fed13a`), continued from 2026-12-22 06:15 as `VP-20261222` (63 generations,
  `1f181c72b7689e9b968dbaf4420ddde9c9f69447`). 125 generations of 3,840 games. The supervisor ended 2026-12-22 14:55 with exit 0. Job time 14.8 h (planned 15.3 to 16.1). Failed jobs: A-472 of the first
  part. Start seals sha256 `b7251780b038a7612bd5007e54219a1ee331b73d4c18605387af218a360c2e11` and `7837cf6015aa4d54145487b5b319e512bc5a589d6581c8933e0f7c684ca48a97`, end seal `90e8082224b43733f97620c4e59635bd9dbffcc550e1f386eece6d57fb5b76f1`.
- **`verify`** over both parts exited 0 (output sha256 `eaaf4e93604ef9f039d8d05dc6406e80baaa03e5b5f9a3b8cc8373ae1d9cea26`), before the panel started. Both identity collects show no difference.
- **Panel.** The operator's block is byte-identical to the [amended one](#the-panel-with-two-worktrees). It ran from 15:32 to 21:00 on 2026-12-22, 5.5 h. The GPU gate refused five cell starts, which were made again. The games were played at the run's own revision (`played_at`
  `1f181c72b7689e9b968dbaf4420ddde9c9f69447`), and the panel's code was main's `b613c4074e63d96bed16ff16e704b67394e076fb`. Decision sha256 `95f3c12be7869676cd80d4a79a056bbdfbba0f75af1f5e210597e8b647aa6606`. 128 panel cells and 12 pilot cells are sealed, 200 games each.
- **Recount.** `check` recounts the decision file. The author of this verdict also recounted it from the 25,600 game lines, with a separate script that imports no code of the project: the same points, errors, words and matched nets.
- **How the text was made.** The wording for every possible outcome was drafted and reviewed before any game of the panel was played. A script then picked the words that belong to the sealed decision and filled in the numbers. Written after the result was
  known: the comparison with the forecast, the last row of the table on the slow generations and the paragraph below it, the line on the next run and what it needs, the last four rows of dated notes, and the refused cell starts of the panel. Three waits after the restart were recomputed with the final medians.
- **Free disk** after each generation was between 145 and 203 GiB. The run pauses below 40.

### What this does not show

- **That H wins or loses in the long run.** See the cost above.
- **Which part of a change helped or hurt**, or whether another mix or another number of searches would do better. In B the target changes in what it says and in how noisy it is. In H the searches,
  the process count and the sharpness of the targets change together.
- **Whether the two changes add up.** No line has both.
- **How this compares with VO's scores.** The openings are new and the opponent at 100 simulations is another one. Only F 444–447, played again here, links the two.
- **That another run would give the same.** One run, one seed, one fork a line.
- **Strength against other engines.** Stockfish at two node counts is the only opponent.

### What it means for the next run

| What VP says | Next main line, and the next run's control | What this changes for every line of it | What can be asked on top |
|---|---|---|---|
| **Neither arm qualifies** | A's recipe, from A-495 | nothing | hard starts, if [HS](2026-12-22-hard-starts-replay.md) says CARRIES OVER |

- **The next run is planned as one long line from A-495**, with A's recipe unchanged and without an arm. It gets its own record before it starts.
- **[HS](2026-12-22-hard-starts-replay.md) asks** whether self-play from Stockfish's better move at our own mistakes teaches a correction that carries over to other games. It is a test of its own, and VP's words do not depend
  on it. CARRIES OVER leads to a live arm, but only when making the start lists slows a running collector by at most 10%. After HARM or DOES NOT there is no such arm. UNRESOLVED goes to the owner. After INVALID the
  fault is repaired and HS runs again. Such an arm needs its own limits for evaluator calls and for false resignations, because games from a list are shorter and reach more endgames.
- **What the next run needs in any case:** its own registration, and a supervisor that accepts this run, with its two directories, as the parent. That code is on main since #2114. Before its
  merge it reproduced this run's start record, end seal and decision. The settings file that each line carries still names the old search, so the next run has to state the floor of 2.0 and the target batch of 64 itself. The openings
  of its panel exist already: `panel_2400.jsonl`, 2,400 lines that no earlier panel used (sha256 `6b2e1c6921f4988fbc523626cf14ca913efeaaf7f8667341c0895907e015f5c4`).

Evidence: `operations/VP-20261221/` and `operations/VP-20261222/` (`start.json`, `end.json`, `jobs/`, each generation's manifests, statistics and games), `operations/VP-20261222-panel/fixed/`
(`decision.json`, `cells/`, `pilot/`, the cell logs), `operations/VP-job/` and `operations/VP-CONT-20261222/` (the drivers' logs, `first.json`, `verified.json`, `panel_block.sh`),
`operations/VP-VERDICT-20261222/` (the script that filled in this verdict, and `own_recount.py`).
