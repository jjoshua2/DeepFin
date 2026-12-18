# 2026-12-18 · GP · Does our PUCT play as well as our Gumbel at 256 and 400 nodes, with one net?

**Registration, before any GPU work. Not launched.** A coordinator who did not write this record reviews it, merges
it and starts it. This is step 3a of the
[plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md#step-3--gumbel-vs-puct-at-256-and-400-searches)
(KataGo arms on the scratch net, then deeper collection, then Gumbel against PUCT). It trains nothing and changes no
setting of any run.

**No code change is needed to run it. One gap in the instrument is recorded.** `scripts/match_vs_uci.py` banks
nothing that names the search an engine ran, and the engine accepts `UseVL` without promising PUCT. This record
therefore proves the search in two parts. At engine start it reads each engine's own replies to its options, which
reach the match log through python-chess. Inside a game it accounts for every move that ran fewer than N nodes,
from the banked games. It stops at the smoke if either part fails. The harness change that would give a direct
per-move proof is listed [below](#the-gap-and-the-change-that-would-close-it) and is not made here.

## Question

With one net on both sides, does the UCI engine's PUCT search score as well as its Gumbel search when both get the
same number of nodes per move, at 256 and at 400?

- **It answers**: the playing strength of our two search implementations, as the UCI engine runs them, at these two
  node counts, for the two nets below.
- **It does not answer** whether PUCT self-play would train a net as well as Gumbel self-play (the Gumbel paper's
  claim, and step 3b of the plan). The PUCT side here has no root noise, no move temperature and no policy target; it
  only chooses moves. It also says nothing about a PUCT with tuned constants, about search without tree reuse, or
  about strength against an outside engine.

## What this run tells the plan's gate

The plan starts step 3b (building a PUCT collector) only if step 2 adopts the deeper collection, step 3a "does not
show PUCT clearly weaker", and the owner confirms the build. This record fixes how that phrase is read, before any
game:

- It is read on the two scratch-net cells only, S256 and S400. Those are the cells with the net and the Gumbel
  shape a collector would replace.
- PUCT is **clearly weaker** if the upper bound of PUCT − Gumbel is below −25 Elo at both 256 and 400 nodes.
- In every other outcome, including an UNREAD cell, this run does not close the gate.
- The SL-base cells and SC are reported and gate nothing.

This record alone never starts step 3b; the plan's other two conditions stand. The launcher writes the reading to
`$O/gate.json` as `PUCT CLEARLY WEAKER` or `NOT CLEARLY WEAKER`.

## What the code does

Read at `1cc654cb8`; main at `acfa27629` has the same `scripts/match_vs_uci.py`, `chess_anti_engine/uci/`,
`chess_anti_engine/mcts/` and gate. If the launch pin differs in those, the launch note lists the changed files and
the smoke decides.

| Point | Fact | Where |
|---|---|---|
| Search choice | `UseVL` false (default): classic Gumbel, path `gumbel`. `UseVL` true: batched virtual-loss PUCT, path `pucv`, **only if** the evaluator has the two-slot asynchronous interface; otherwise the option is accepted and classic Gumbel runs | `uci/search.py` `_build_pucv`, `realized_search_path`; `uci/engine.py` `_paths_named_by` |
| Node limit | `go nodes N` sets only a node bound, no clock. Each move asks for one chunk of `min(ChunkSims 2048, N)` simulations. The reported node count is the simulations completed for that move, not the size of the tree. A move reports fewer than N only in the cases listed under [Moves below N nodes](#moves-below-n-nodes) | `uci/time_manager.py` `limits_from_go`; `uci/search.py` `run`, `_run_one_chunk` |
| PUCT batches | `N` simulations in batches of `VLGather` (default 512, range 32–4096). The default makes 256 or 400 nodes **one batch**: every descent is chosen before any value returns. At 32 a move is 8 batches at 256 nodes and 13 at 400. Two batches are in flight at a time, so a batch is chosen without the previous batch's values | `mcts/puct_vl.py` `_run_pipelined` |
| Gumbel batches | One sequential-halving schedule of `N` simulations. With `MinibatchSize` 0 (default) a batch holds up to a whole halving round, so about four or five batches a move at these counts, plus early flushes when two descents meet | `uci/search.py` `_run_gumbel_chunk_inner`; `mcts/_mcts_tree.c` `gss_step` |
| PUCT constants | lc0 defaults: `CPuct` 1.75, `CPuctFactor` 3.89, `CPuctBase` 38739, `FpuReduction` 0.33, root first-play value 0, `VLossWeight` 3; plays the visit leader | `mcts/gumbel.py` `PLAY_PUCT_DEFAULTS`; `uci/search.py` `_build_pucv` |
| Gumbel play shape | `c_scale` 0.025, `c_visit` 50, log root (`c_scale_root` 7, `q_visit_exp_root` −1, `c_visit_root` 900), 32 candidates, `VLossWeight` 3, no root noise, temperature 0; plays the halving survivor. Tuned on SL-era nets at about 8,000 nodes | `mcts/gumbel.py` `PLAY_SEARCH_DEFAULTS`; `mcts/search_options.py` |
| Tree reuse | Both searches keep the subtree across moves of a game and drop it at `ucinewgame`. No option switches it off | `uci/engine.py` `_sync_tree_root`; `uci/search.py` `advance_root` |
| The harness | One game at a time, two engine processes, no random numbers. Game `i` gives seat A White when `i` is even and uses opening `i // 2`. It sets options in command-line order, refuses an option the engine does not advertise, then waits for `readyok`. It sends `ucinewgame` before each game and `go nodes N` for each move. It has its own GPU gate; the engines are not gated | `scripts/match_vs_uci.py` `_game_schedule`, `_set_options`, `_open_warm_engine`, `main` |
| What it banks | One row per finished game (opening index and position, colours, result, per-move node counts), a per-move CSV (move, nodes, time, score), a PGN. No `info string`, no search path | `scripts/match_vs_uci.py` `MoveRecord`, `main` |
| Loading a net | A file or a directory; the architecture comes from the file's embedded `arch`, and the load must then be complete. A scratch generation's `train/model_avg.pt` is `{"model", "arch"}`, the format the loop reads back with the same function | `uci/model_loader.py`; `simple_rl/weight_average.py` `write_average`; `simple_rl/learn.py` `load_arch_config` |

The two engine processes share the GPU by taking turns: each loads its own copy of the net, the harness asks one
engine at a time, and pondering is off.

## Nets

| Role | File | SHA256 |
|---|---|---|
| scratch | the playing average (`train/model_avg.pt`) of the newest sealed generation of the scratch main line when the smoke starts: VM's generation 351 if VM reached its end seal | read from that generation's `train/manifest.json`; written in the launch note before the smoke |
| SL base | `sl_base.pt` (embed 512, 16 layers, 61,444,448 parameters) | `a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0` |

The UCI engine has run the SL base before ([GPU-window measurements](2026-12-03-uci-gpu-window-measurements.md)). No
record on main shows the UCI engine starting with a scratch net (256 wide, 8 blocks). The loader accepts the file
by the code above; the engine start is first observed in the smoke. A net whose smoke fails is not run: its cells
are UNREAD and the other net's cells still run.

## Cells

Seat A is listed first; the estimate is always A minus B.

| Cell | Net | Nodes | Seat A | Seat B | Opening pairs | Role |
|---|---|---:|---|---|---:|---|
| S256 | scratch | 256 | PUCT | Gumbel, the scratch loop's shape | 500 | verdict, gate |
| S400 | scratch | 400 | PUCT | Gumbel, the scratch loop's shape | 500 | verdict, gate |
| B256 | SL base | 256 | PUCT | Gumbel, the engine's default play shape | 300 | verdict |
| B400 | SL base | 400 | PUCT | Gumbel, the engine's default play shape | 300 | verdict |
| SC | scratch | 256 | Gumbel, the scratch loop's shape | Gumbel, the engine's default play shape | 250 | reported only |

**Options per seat.** Everything not listed is the engine's default and equal on both seats.

| Seat | Options, in this order |
|---|---|
| PUCT | `UseVL=true`, `VLGather=32`, `SyzygyPath`, `Threads=2` |
| Gumbel, default play shape | `SyzygyPath`, `Threads=3` (`Threads=4` as seat B of SC) |
| Gumbel, scratch loop's shape | `Topk=16`, `CScale=1.0`, `CScaleRoot=-1`, `CVisitRoot=-1`, `QVisitExpRoot=99`, `VLossWeight=1`, `RepetitionDraw=in_tree_twofold`, `SyzygyPath`, `Threads=3` |

- **`VLGather` 32** is the smallest value the option takes and the only PUCT setting registered. No gather value has
  a strength measurement on record: the path is marked experimental
  ([search paths](../search_and_encode_paths.md)), and its recorded numbers are speed readings near the default. Tests
  already run small gathers, so the default is not the only value exercised, and no second PUCT setting is added. The
  default 512 is not registered because at these node counts it is a single batch.
- **The scratch net's Gumbel seat uses the scratch loop's shape**, not the engine's default: 16 candidates,
  `c_scale` 1.0, `c_visit` 50 (already the default), one linear value transform at root and below, virtual-loss
  weight 1 and the in-tree twofold rule. These are the values the loop collects with and every scratch match plays
  with. **This departs from the plan's wording**, which says the UCI Gumbel "uses the play shape". The default play
  shape was tuned for the SL base at about 8,000 nodes and has never searched a scratch net, and `mcts/gumbel.py`
  records that lowering `c_scale` at 256 simulations hurt. A PUCT collector would replace the loop's search, so that
  is the reference. Cell SC shows how much the choice matters.
- **`Threads` is a label.** The engine stores and echoes it and no search reads it (`uci/engine.py` `_set_threads`).
  Its reply names the search path the engine will run, and the distinct values tie each reply to its seat.
- **Equal on both seats**: the engine command line (same net file, `--device cuda`, `--no-compile`), node count,
  `SyzygyPath`, `Hash`, `MaxBatch`, `ChunkSims`, pondering off, `MultiPV` 1.
- **`--no-compile`**: at fixed nodes, compilation changes speed, not moves. An empty compile cache cost 103–131 s
  per batch shape for about 15 shapes in the 12-03 measurements, more than the harness's start limit, and scratch
  matches already run uncompiled.

## Proof of search

### At engine start

The harness records no search path, so the proof is the engine's reply to each option. python-chess sends the options
and at once sends `isready`. The engine answers `uci` at once and holds every later command until the net is built
(`uci/__main__.py`, the command loop), so every reply arrives while python-chess waits for `readyok`, and
python-chess writes each one to the match log as
`<UciProtocol (pid=…)>: Unexpected engine output: 'info string …'`.

Three things this depends on are pinned:

- **python-chess 1.11.2 exactly.** That version sends the options in the order given and logs a line it does not
  expect at warning level. It also sends no option whose value equals the engine's advertised default; every
  registered value differs from its default. The launcher refuses any other version.
- **UTF-8.** The replies contain a dash. The launcher sets `PYTHONUTF8=1`, and the reader's patterns do not name
  the dash, so an escaped or replaced dash does not fail a cell.
- **Standard error in the log.** The lines exist only because the harness's standard error is redirected into
  `match.log`.

Checked on a stub engine with python-chess 1.11.2, not yet on the real one: the ledger entry of 2026-08-03 found no
engine `info string` in 74 older match logs. The smoke is the first real observation, and a net whose smoke lacks
the lines is not run.

A cell counts only if its log holds, once per seat that sets the option:

- `info string Threads set to 2 … the search path is path=pucv ` for the PUCT seat and
  `info string Threads set to 3 … the search path is path=gumbel ` for the Gumbel seat (`4` for seat B of SC), and
  exactly two lines naming a search path. The path is read from the installed search objects, not from the option.
  `Threads` is sent last, after every option that can rebuild the search.
- `info string UseVL on (gather=512; requires a 2-slot async evaluator)` and a bare `info string VLGather set to 32`
  (off the PUCT path the engine appends `NO EFFECT on the live search (path=…)`).
- A bare `set to` line for every other registered option (`QVisitExpRoot` adds that it reaches the live search).
- `info string SyzygyPath loaded from …` from both engines.
- No engine line that refuses a value, calls an option inert, or reports a fault or a fallback (the pattern is in the
  reader).

### Moves below N nodes

The start-time proof says nothing about a search that fails inside a game. What follows is from reading the code,
not from an observed fault. A search that raises inside `go` answers with a fallback move, prints `info string`
lines, and logs `search failed; playing the fallback move` with its traceback at error level on its stderr
(`uci/engine.py`, the search-error branch of the search phase). python-chess parses the `info string` lines as
search output and does not log them, and the harness does not bank them. What the harness banks for the move
depends on when the search raised:

- **Before any `info … nodes` line of that `go`.** No line with a count follows: the line `_publish_bestmove` adds
  for a replaced answer carries neither a score nor a node count. The harness banks an empty node field, and the
  node rule below fails the cell.
- **After such a line.** python-chess keeps the last node count and the last score it parsed in that `go`, and the
  harness banks them beside the fallback move (a test of the engine shows the sequence: a line with `nodes 64` and
  a score, a raise, then a line naming only the fallback move). The search prints its closing line, which carries
  the full N, before it returns, and an in-search line at most once a second. So a raise after the closing line
  banks **exactly N**, and a raise in a later batch of a `go` longer than a second banks **a partial count with
  that line's score**. The node rule passes the first on both seats. It fails the second on the PUCT seat, and on
  the Gumbel seat unless that score is exactly 0 or a proven one.

So the node rule does not catch every fault, and the reader has a second check: **an error line on an engine's
stderr fails the cell.** python-chess 1.11.2 copies every line an engine writes to stderr into the harness log as
`stderr >> …`, and the reader fails a cell whose log has such a line at error or critical level, or a traceback.
It reports the number of copied stderr lines and the first ten.

After three fallback moves in a row the engine marks itself unhealthy and rebuilds at the next game boundary
(`_UNHEALTHY_FALLBACK_STREAK`); what that writes to the log has not been observed.

Every move of every game is also replayed by the reader (python-chess, no torch) from the PGN and the per-move CSV,
and every move below N nodes must be one of these. The two seats differ:

| Kind | Nodes | Seats | The code | The reader accepts it when |
|---|---:|---|---|---|
| Mate in one | 1 | both | a mating move is played before any search (`uci/search.py` `_try_immediate_checkmate`) | the move played is checkmate |
| Tablebase root | 1 | both | the tables answer a root of at most six men (`_try_tb_root_bestmove`) | the position has at most six men and no castling rights |
| Forced move | 0 | Gumbel | a sole legal move is returned without simulating (`mcts/gumbel_c.py`), and the node-bounded search stops with `no_progress` | the position has exactly one legal move |
| Proven root | 0 to N − 1 | Gumbel | sequential halving stops as soon as the root is proven won, drawn or lost (`mcts/_mcts_tree.c` `gss_begin_round`); the kept tree can carry the proof into the next move | the banked score is a mate score or ±41890 (the engine's score for a proven win or loss); or it is exactly 0 with at least one node (a draw proven in this search); or it is exactly 0 with zero nodes and the same seat's previous move in the game carried a proof (a carried proof). The previous move carried a proof if it was itself below N and a proven root of any of these forms or an unverified zero, or if its score was a mate score or ±41890. A full-N move that merely scored 0 does not start a carried chain |

- **PUCT seat.** PUCT simulates forced and proven roots to the full N. It has no legitimate zero-node move, and its
  only moves below N are the two 1-node kinds. Anything else on the PUCT seat fails the cell.
- **Gumbel seat.** All four kinds. One case cannot be confirmed from the banked output: zero nodes, score exactly 0,
  two or more legal moves, no proof on the seat's previous move. By the code it is a draw proof reached through
  the kept tree from an unproven root; a fault banks this only by raising after the closing line of such a search.
  It has never been observed, so the reader does not accept it freely. It counts it as **unverified zero**, lists
  each one with
  its position, and fails the cell above **one per 100 games** (10 in a 1,000-game cell, 6 in 600, 5 in 500, none
  in a smoke). Every carried chain that does not start from a proof costs one unverified zero, so the cap also
  bounds chains. Each such move can change at most one game.
- **Any other move below N, any move above N, and any move without a node count fails the cell (UNREAD).**
- **At least half of each seat's moves must have run exactly N.**

Two corrections to the first registration, both from the code: a tablebase root answer reports 1 node, not 0, and
the Gumbel seat stops early at a proven root, which the earlier "95% at exactly N" rule did not name. The
classes follow from reading the code and have not been observed; the smoke prints each seat's count and share of
every kind, and is their first reading.

The share of opening pairs whose two games are move-for-move identical is a further check: two engines running the
same deterministic search with the same net would repeat each pair exactly.

**What this does not prove.** The path line is taken at start; inside a game the proof is the node rule above, not
a statement of the path. The realised gather is inferred from the bare `VLGather` line; no output states it.

The fault check rests on two things read from the code and never observed: that a search that raises logs at
error level on stderr, and that python-chess copies stderr into the log. The engine also logs warnings on
stderr, so a run without a fault may show stderr lines. Only a line at ERROR or CRITICAL level, or a traceback,
fails a cell; warnings are reported and decide nothing. The smoke's stderr line count is the first observation of
the copy: a count above zero shows it works, and a count of zero shows nothing either way. The engine's stderr
handler drops a line when the pipe is full. If the copy failed, what remains is the node rule, and it passes the
two cases named above: a raise after the closing line (exactly N, fallback move), and on the Gumbel seat a raise
after an in-search line whose score was exactly 0 or a proven one.

One answer is not a fault and stays invisible either way: a root the search proves solved without finding the
move that proves it. The engine then plays one of the root's own candidates, or the fallback, and prints only an
`info string` (`search incomplete`). It banks no node count, and fails the cell, unless an in-search line came
first; then it banks that line's count and score like any other move. None of this has been observed.

## Commands

The launcher and the reader are banked beside this record and checked by hash:

| File | SHA256 |
|---|---|
| [`gp.sh.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt) | `ef9f504845325e191233ddff71bdb1b367145da306e854183752638f9b15f707` |
| [`gp_read.py.txt`](source/2026-12-18-uci-gumbel-vs-puct-play/gp_read.py.txt) | `b346dc209a98e3ffc4db7bd77faf8602349b6d870e4e02929594ba8e3656b8aa` |

`W` is a clean detached worktree at `PIN`, the main commit that merges this record or a later one named in the launch
note, with both native builds verified. `PY` is the CPython 3.10 interpreter the scratch matches use, with
python-chess 1.11.2. `OPEN` is the opening split of the scratch matches (`eval.pgn` `067675c2…a4de`; its
`eval.jsonl`, 4,000 held-out lines, is `1d3d13ed11d669d0b2c7263fbd0bdc35059cbc2bb02d2babb0023159e8b5e325`). `TB` is
the production Syzygy pair. `NET_S` and `NET_S_SHA` are the scratch net and its recorded hash, `NET_B` the SL base,
`O` a new directory outside every bank and every checkout.

```bash
cd "$W" && echo "ef9f504845325e191233ddff71bdb1b367145da306e854183752638f9b15f707  docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt" | sha256sum --strict -c
cp docs/experiments/source/2026-12-18-uci-gumbel-vs-puct-play/gp.sh.txt "$O.gp.sh"
STAGE=setup bash "$O.gp.sh"    # CPU: copies and checks the nets, the reader and the opening files
STAGE=smoke bash "$O.gp.sh"    # GPU: two games per cell, then the reader; exit 0 only if both nets pass and the coverage is seen
STAGE=run   bash "$O.gp.sh"    # GPU: the cells of every net that passed, in table order, each read as it ends
```

Each cell is one harness process, with `ENG` the same string for both seats and `LIMIT` its wall limit in seconds:

```bash
ENG="$PY -m chess_anti_engine.uci --checkpoint $O/<net>.pt --device cuda --no-compile"
PYTHONUTF8=1 PYTHONPATH="$W" timeout --signal=TERM --kill-after=60 "$LIMIT" "$PY" -u scripts/match_vs_uci.py \
  --engine-a "$ENG" --engine-b "$ENG" --label-a <A> --label-b <B> \
  --nodes <N> --games <2 × pairs> --openings "$O/openings_<book>.txt" --openings-offset 0 --openings-limit <pairs> \
  --max-plies 600 --draw-rule threefold --syzygy-adjudicate-path "$TB" \
  --option-a <…> --option-b <…> \
  --games-out "$D/games.jsonl" --pgn-out "$D/match.pgn" --move-log-out "$D/moves.csv" > "$D/match.log" 2>&1
"$PY" "$O/gp_read.py" "$D" <N> <pairs> <path A> <options A> <path B> <options B> > "$D/read.json"
"$PY" "$O/gp_read.py" coverage "$O"/smoke/<passing cells>/read.json > "$O/smoke/coverage.json"   # after the smoke
"$PY" "$O/gp_read.py" gate "$O/readings/S256.json" "$O/readings/S400.json" > "$O/gate.json"   # after the last cell
```

Every refusal of the launcher prints its reason. `smoke` and `run` may be started again after a stop: a cell that
has a reading is skipped and never replayed, and a cell directory left without a reading stops the launcher with a
message, because a cell is never resumed.

**Openings.** `setup` writes four files from `eval.jsonl` by row number, each checked by hash: rows 0 mod 8 for the
256-node cells (500 lines), 4 mod 8 for the 400-node cells (500), 6 mod 16 for SC (250), 2 mod 800 for the smoke (5).
The file is sorted by move text, so a spread sample covers the whole book and a leading block would not. The four
sets are disjoint, and every line ends in a different position. The SL-base cells use the first 300 lines of the
same files, so the two nets share openings. Each opening is played once per colour; both engines are deterministic,
so the opening is the only source of variation and a repeated opening would add nothing.

**Smoke.** One pair per cell on its own opening, at most one hour a cell. Per cell it must show the gate line,
every proof line, the options as registered, and the node rule above with no unverified zero. It prints each
seat's count and share of every kind of move, and seconds per ply. Its games are never counted. A net passes only
if every one of its cells passes (scratch: S256, S400, SC; SL base: B256, B400); `run` plays only the nets that
passed. The coordinator copies each cell's smoke reading into the launch note before `run`. A threshold changes
only by a dated amendment before any counted game.

**Smoke coverage.** Ten games may not contain the three behaviours the node rule rests on. So before `run`, the
smoke's per-kind counts must show all three, counted over the cells that passed:

- at least one **proven Gumbel move**: a move of kind `proven` on a Gumbel seat;
- at least one **decisive ending on the PUCT seat**: a game that ended in checkmate in a cell with a PUCT seat. The
  PUCT seat played through it as the mating or the mated side, at roots a Gumbel seat would have stopped on;
- at least one **PUCT move at the full N with a proven score**: a move on a PUCT seat that ran exactly N and whose
  banked score is a mate score or ±41890. It shows PUCT simulating a proven root to N, which the checkmate alone
  does not.

The launcher prints `== smoke coverage:` with the three counts and `SEEN` or `NOT SEEN`. If it is `NOT SEEN`, the
smoke exits 1, `run` refuses, and the smoke is lengthened by a dated amendment before any counted game.

## Deciding yardstick

Per cell, the reader takes the game log, forms one score per opening pair (the mean of seat A's two results), and
reports the mean, its standard error from the sample variance over pairs (n − 1), and the interval mean ± 1.96 SE
with each end mapped to Elo by −400·log10(1/s − 1). This is the harness's own estimator (`_score_ci`, which clusters
by opening position); the reader recomputes it from the banked rows, and a cell whose two intervals differ at the
printed three decimals is invalid.

Verdict words for the four verdict cells, PUCT minus Gumbel, tested in this order:

- **PUCT WEAKER**: the upper bound is below 0.
- **PUCT STRONGER**: the lower bound is above 0.
- **CLOSE**: the interval lies inside ±25 Elo.
- **NOT RESOLVED**: anything else.
- **UNREAD**: the cell is missing, invalid, stopped at its wall limit or not started. UNREAD is not a result.

An interval that excludes zero and also lies inside ±25 carries both facts: the reader prints
`PUCT WEAKER AND INSIDE 25` (or `STRONGER`), and both as separate fields. PUCT WEAKER alone does not close the
plan's gate; that needs the [gate rule](#what-this-run-tells-the-plans-gate). SC is reported with its interval; the
word the reader prints for it is not a verdict.

**Expected precision.** Scratch direct matches gave a pair standard deviation near 0.33 (±15.9 Elo over 800 pairs,
[VGM](2026-12-17-rl-scratch-sqrt-weighting-match.md)), SL-base matches near 0.24 (±10.5 over 1,000 pairs,
[SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md)). That gives about ±20 at 500 pairs and ±19 at 300. Both figures
come from matches with move temperature 0.1 between different nets, so the real intervals may differ; cells are not
resized afterwards. At ±20 a true difference of about 29 Elo is found four times in five, and CLOSE can only be
reached when the estimate is within about 5 of zero. The gate's "clearly weaker" needs an estimate near −45 or
lower at both node counts. A difference of about 8 Elo does not matter to the plan.

## Validity

A cell is valid only if all of these hold; the reader checks each one and names any that fail:

1. Exit code 0. Exactly one gate line, `gpu_gate: match_vs_uci: OK`: no override, no inherited pass. No resumed or
   aborted game.
2. The header shows identical command lines for both engines with `--no-compile`, the node count on both seats sent
   as `go nodes`, the registered number of games, 600 plies, `threefold`, tablebase adjudication by
   `rule50_match_v1`, and each seat's options exactly as registered with `SyzygyPath` equal to the adjudication path
   and `Threads` last.
3. Every line under [At engine start](#at-engine-start).
4. Every game of the schedule is present once, on distinct openings. No game ended on an illegal or null move. At
   most 1% of games ended at the ply limit (scored as draws).
5. The node rule under [Moves below N nodes](#moves-below-n-nodes), on each seat. The game log, the per-move CSV
   and the PGN must agree on every move and node count.
6. At most 10% of pairs are move-for-move identical.
7. The harness's printed score interval equals the reader's.
8. No error-level line and no traceback from an engine's stderr in the harness log
   ([Moves below N nodes](#moves-below-n-nodes)).

A cell with fewer games than its schedule gets no estimate at all: the reader writes UNREAD with its reasons and
computes nothing further. A cell whose files the reader cannot parse (a row cut off by a stop, for example) reads
UNREAD with the parse error as its reason.

Reported with every cell, deciding nothing: W/D/L, pair-score counts, terminations, mean plies, seconds per game
and per ply, each seat's count and share of every kind of move, and any other engine line in the log.

## Budget, order and recovery

- **No recorded speed.** No record gives games per hour for UCI matches at a few hundred nodes. The nearest reading
  is the compiled SL base under classic Gumbel: `go movetime 100` searched a median 366 nodes in 65 ms. The harness
  plays one game at a time. A rough guess is 6–10 s a game for the scratch net and two to three times that for the SL
  base, so 3,700 games could take 10–15 hours.
- **Projection.** A cell's projected time is its smoke's seconds per ply × 160 plies × its games. The 160 is an
  assumption; two smoke games do not measure game length.
- **Cap: 16 hours of play.** Cells run in table order. Time used is the wall time of every cell handled so far,
  reruns and gate waits included. A cell whose projection is more than what is left is not started and is UNREAD;
  every later cell is tested the same way against what is left. If the smoke projects more than the cap for the
  four verdict cells, the remedy is a dated amendment before `run` (fewer pairs, or parallel shards under one gate
  pass), not a change at launch.
- **Hard stop.** A cell's wall limit is twice its projection, or what is left of the 16 hours if that is less. It
  is recomputed before every start, so no start is allowed past the cap. A cell that reaches its limit is stopped,
  is UNREAD and is not rerun; later cells are still tested. Away from the cap the limit is hit only by an average
  above 320 plies a game or a slowdown of more than twice the smoke's rate. The stop signals the harness and can
  take up to a minute more; its two engines exit when their input closes, unless one of them is what hung. An
  engine left behind shows as gate refusals on the next cell: after ten minutes the launcher stops with its
  message and can be started again once the process is gone. The launcher does not count the time of a cell during
  which the launcher itself was killed; the dated note that moves that directory aside states it.
- **Disk**: under 2 GiB.
- **GPU**: the harness's own gate must pass with no bypass flag or variable; the launcher refuses to start with one
  set. Nothing else may use the GPU while it runs: not the live run, not a collect, not another match. A refusal
  before the first game is not an attempt: its log is kept under `$O/refused` and the cell is tried again every 20
  seconds for ten minutes. After that the launcher stops with a message and can be started again.
- **Recovery.** Nothing is trained and nothing is rolled back. A cell that dies after its first game is kept and
  played whole once more in a new directory; it is never resumed or pooled. The rerun starts only if the cell's
  projection still fits in what is left of the cap, with its wall limit recomputed from what is left then;
  otherwise the cell is UNREAD. Each cell is read once, when it ends.

## Confounds and limits

- **Tree reuse.** A move's N nodes are added to the subtree kept from the previous move, by a search-dependent
  amount. The scratch loop searches a fresh tree every move, so a result here does not transfer one-to-one to
  collection.
- **Batching differs, and neither is the loop's.** PUCT gets 8 or 13 value updates a move; Gumbel gets about one
  per halving round, because the Gumbel seat keeps `MinibatchSize` 0, the engine's batching. The loop's collector
  batches across many games at once. None of them is the one-simulation-at-a-time search of the paper.
- **Virtual-loss weight.** The PUCT seat runs the default weight 3. In the scratch cells the Gumbel seat runs 1,
  the loop's value; in the SL-base cells both run 3.
- **Untuned PUCT.** Its constants are lc0's, never tuned on either net. The Gumbel seats use shapes each net has
  history with. A PUCT WEAKER reading is about this PUCT.
- **The scratch cells are not the plan's "play shape".** They compare PUCT with the loop's Gumbel shape run inside
  the UCI engine. SC measures the gap to the default play shape at 256 nodes only.
- **Rules the PUCT descent cannot change.** It keeps the any-twofold repetition rule, while the scratch Gumbel seat
  uses the in-tree rule. With tablebases, PUCT probes leaves only at halfmove clock 0 and Gumbel at any clock
  (`mcts/puct_tb.py`, `uci/tb_leaf.py`). Both are part of the implementations being compared.
- **Forced and proven roots.** Gumbel returns a forced move without simulating and stops at a proven root; PUCT
  simulates both to N. In those positions the kept trees grow differently.
- **Deterministic play.** One game pair per opening; the interval covers the book, not seeds. Two nets, one
  snapshot each.
- **UCI Gumbel is not the loop's search**, even with the loop's shape: temperature 0 instead of 0.1, tree reuse,
  the engine's tablebase probe.
- **The gate reads two cells.** Each has its own ±20 or so; requiring both below −25 makes a false "clearly
  weaker" unlikely and a missed one likely for a true gap under about 45 Elo.
- **Gate mode trusts the paths it is given.** The reader checks each reading's seat labels and node count, not its
  net. That the two readings are the scratch cells rests on the fixed paths the launcher passes; run by hand on
  other files it proves nothing.
- **The smoke coverage is a floor.** One proven Gumbel move, one checkmate and one full-N PUCT move with a proven
  score show that the kinds occur and are read as registered; they do not show how often each occurs in a counted
  cell.
- **A search fault is caught by two checks, neither observed on a real fault.** The stderr check depends on
  python-chess copying the engine's error line into the log. Without it, the node rule misses a fault that keeps a
  full count or, on the Gumbel seat, a partial count with a score of exactly 0 or a proven one
  ([Moves below N nodes](#moves-below-n-nodes)). A solved root with no witness move is not a fault and is not
  flagged.

## Prior evidence

- **Ledger, 2026-07-24, "256-sim Gumbel-vs-PUCT progress diagnostic"**: offline, on two old production nets at 256
  simulations. PUCT-minus-Gumbel expected regret of the search target against deep Stockfish was +11.64 cp
  [+5.27, +18.21] on the newer checkpoint and +5.26 [−3.99, +13.51] on the older. PUCT's top-visit move against the
  Gumbel target's top move was −6.93 cp [−14.25, +0.48] on the newer and −13.86 [−26.55, −3.07] on the older, so the
  move PUCT would play was not worse. Its visit target was much flatter (entropy 1.22–1.25 nats against 0.20–0.22).
  The entry scored search outputs on a frozen position set through the audit script's PUCT option of that time, not
  the UCI engine's batched PUCT, and no game was played.
- **[Evaluation protocol](../eval_protocol.md)**: PUCT was retired from self-play and matches on 2026-11-14 and is
  refused at every boundary that took it; the UCI engine's PUCT paths are separate and unchanged.
- **[Search paths](../search_and_encode_paths.md)**: classic Gumbel is the only strength-validated UCI path.
- **Ledger, 2026-08-03**: the harness "configures no logging; engine stdout is consumed by python-chess's UCI
  protocol and never persisted", and a fallback move shows in a match only as `nodes == 0`. That described the
  engine of that date; at the read pin a faulted search banks no node count or the last one it printed (see
  [Moves below N nodes](#moves-below-n-nodes)). The gap this record works around was already known.

## The gap and the change that would close it

Not made here. In `scripts/match_vs_uci.py`: after the options and before the first game, and again after the last,
send the engine's `searchconfig` command and write the returned lines per seat beside the game log, with
`--expect-path-a` / `--expect-path-b` refusing a start on the wrong path; send `debug on` and store each move's
chunk line (path, chunks) in the per-move CSV; and store each move's last `info string`, which names a fallback or
an incomplete search. The engine already prints all three. With that, the start-time proof becomes a per-move one,
the unverified-zero case disappears and the `Threads` label is no longer needed.
