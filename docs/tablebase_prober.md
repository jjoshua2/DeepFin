# C Syzygy prober (`chess_anti_engine.tb._tb_ext`)

Status: **built and proven equal to python-chess; its production callers are
the UCI engine's tablebase probes and selfplay's tablebase labels.** In the
UCI engine: the root DTZ shortcut (`chess_anti_engine/uci/tb_root.py`, "UCI
root shortcut" below) and the search's leaf and root-eval WDL overrides
(`chess_anti_engine/uci/tb_leaf.py`, "UCI leaf probe" below). With
`SyzygyPath` set the engine opens this one table set and no python-chess
tablebase. In selfplay (since 2026-12-16): the labels and adjudication in
`chess_anti_engine/tablebase.py` (`probe_wdl`, `rule50_adjudicate_result`,
`tb_adjudicate_result`, `probe_best_move`, `outcome_result`,
`rescore_game_samples`, `rescore_game_rule_aware`) read
`tb/label_tables.py` ("Selfplay labels" below). The search-leaf probe
(`SyzygyProbe`), the strict-match and root-move paths and the arena still use
`chess.syzygy` (follow-ups 1 and 3). The shared `REQUIRED_EXTENSIONS`
(`ext_check.py`) now includes `_tb_ext`, so the worker, training and the UCI
startup gate all require it.

## What was added

- `chess_anti_engine/tb/fathom/`: [Fathom](https://github.com/jdart1/Fathom)
  at commit `c9c6fef0`, vendored **unmodified** under its MIT licence
  (`LICENSE` kept beside it). `VENDORED.md` records the upstream commit and the
  sha256 of every file, and a test re-hashes them.
- `chess_anti_engine/tb/_tb_fathom.c`: the one translation unit that compiles
  Fathom. It `#include`s `fathom/src/tbprobe.c` so it can call Fathom's static
  `probe_wdl`/`probe_dtz` without patching the vendored file. Nothing Python
  in it.
- `chess_anti_engine/tb/_tb_ext.c`: the Python module: locking, a CBoard
  reader, a FEN reader.
- Build: a sixth `Extension` in `setup.py`. It is pure C, so the host's C++
  runtime mismatch does not apply. It is registered in
  `scripts/check_c_extensions_fresh.py` (the freshness table and build
  records) and is built by `scripts/build_production_extensions.py` like the
  others. It gets no fast-slider macros: `define_macros` apply to every source
  of an Extension, and Fathom defines its own `bishop_attacks`/`rook_attacks`.

## API

All results are from the side to move's point of view.

| call | returns |
|---|---|
| `init(path)` | Loads tables from a `:`-separated directory list (`;` on Windows, Fathom's own separator) and returns the largest man count found. Every directory is searched, and the first that holds a file wins. A second call replaces the table set; `init("")` clears it. **Raises `ValueError`** if a component is empty or not a readable directory (the old table set stays loaded), or if the path loads no table at all (the table set is then empty and `path()` is `None`). Fathom alone would skip a missing directory silently. Each component is resolved with `realpath()` and Fathom gets absolute paths (it opens table files lazily, so a relative path would break after a `chdir`); `path()` reports that absolute form, **with symlinks resolved**. The production directories are symlinks, so `path()` names their targets, not the configured strings: compare it against `os.path.realpath` of each component, never against the raw path. |
| `largest()`, `path()`, `free()` | Introspection and release. |
| `table_counts()` | `(n_wdl, n_dtz, largest_dtz)`: WDL tables loaded (a material and its colour mirror are one table), how many of them found a DTZ table in some directory, and the largest man count among those. `(0, 0, 0)` with nothing loaded. |
| `probe_wdl(cboard)` / `probe_wdl_fen(fen)` | -2 loss, -1 blessed loss, 0 draw, 1 cursed win, 2 win |
| `probe_wdl_batch(cboards, generation)` | `bytes`, one code per board: 0..4 = WDL -2..2, 5 = `probe_wdl`'s `None`, 6 = its `ValueError`. **`None`** (nothing probed) when the table set is no longer `generation`. One GIL release and one shared lock for the whole batch. |
| `generation()` | identity of the loaded table set; changes on every `init()` that reaches Fathom and every `free()` (a path refused before Fathom leaves it unchanged) |
| `probe_dtz(cboard)` / `probe_dtz_fen(fen)` | DTZ, python-chess `probe_dtz` convention |
| `probe_root(cboard, has_repeated=False, use_rule50=True)` / `probe_root_fen` | `[(uci, dtz, rank, score), ...]`, one entry per legal move; `[]` at a mate or stalemate root |
| `fen_bitboards(fen)`, `cboard_bitboards(cb)` | the parsed input, for tests |

`None` means the position cannot be probed here: it has castling rights, more
men than the loaded tables, or its table is missing from every directory.
Castling rights are read the way each input already carries them. A CBoard's
flags are used raw, as `CBoard.from_board` copied them. A FEN's castling field
is mapped to rook squares exactly as python-chess's FEN parser does
(`_set_castling_fen`), so the FEN path reaches the verdict `chess.Board(fen)`
reaches on clean, stale and absent rights. That parser is asymmetric for stale
letters: `Q`/`q` with no rook on the back rank adds nothing (the position
becomes probeable), while `K`/`k` with no such rook still sets the corner right
(the position stays unprobeable). A letter that lands on a non-corner rook
makes the FEN unprobeable (`None`; python-chess raises `KeyError`). The castling
field accepts `KQkq` letters only, uppercase before lowercase and at most two
per side (python-chess 1.11's `FEN_CASTLING_REGEX`); anything else is a malformed FEN (`ValueError`). python-chess also
accepts Shredder file letters (`A`-`H`), which this reader rejects.
python-chess raises `KeyError`/`MissingTableError` in the same cases. An
illegal position (Fathom's `is_valid`: wrong king count, side not to move in
check, pawn on a back rank, overlapping bitboards, or the impossible en-passant
square described below) or a malformed FEN raises `ValueError`. This holds from
import: the module builds Fathom's attack tables on load, so the legality check
works before the first `init()`.

The CBoard is read in place, with no python-chess object involved. The
`PyCBoard` struct layout is shared with `_lc0_ext` the same way `_mcts_tree`
shares it: the layout comes from `_cboard_impl.h`, and `tp_basicsize` is
checked on first use.

## WDL / DTZ mapping

**Raw probes: identity. No transform, no tolerance.**

- `probe_wdl` is Fathom's internal `probe_wdl`, through the same path as
  `tb_probe_wdl_impl`. It returns -2..2 exactly as python-chess
  `Tablebase.probe_wdl` does.
- `probe_dtz` is Fathom's internal `probe_dtz`. Both libraries implement
  Stockfish's `probe_dtz`, and both return the same signed value:
  - 0 for a draw;
  - ±1 / ±101 when the best move zeroes the counter (a capture or pawn move);
  - otherwise the table distance plus that offset;
  - |n| > 100 for a cursed win or blessed loss;
  - -1 for a checkmated side to move.
- **The halfmove clock is ignored by both** raw probes. Both assume the
  counter was just reset. Fathom's public `tb_probe_wdl` refuses a nonzero
  `rule50`, so the wrapper calls the internal function and documents the
  python-chess contract instead.
- En passant. Fathom trusts the ep square it is given, and its ep capture
  removes whatever stands on ep∓8. An impossible square can therefore delete a
  king (a segfault in the probe) or invent a capture (a wrong DTZ). The wrapper
  handles every ep square in one gate shared by the FEN and CBoard paths:
  - **No side-to-move pawn can capture onto it** (python-chess's
    `generate_pseudo_legal_ep`): the square is dropped. python-chess's probe
    ignores it too, so values are equal. This covers the ordinary "double push
    with no capturer" and any impossible square nobody can capture onto.
  - **A capturer exists and an enemy pawn stands on ep∓8:** passed through.
    Both probers then capture that pawn, and their values are equal. This
    includes squares python-chess's `status()` calls invalid because the
    origin square ep±8 is occupied, or the square is on the wrong rank: the
    capture is still well defined (it removes a real pawn), python-chess
    probes it, and so does the C prober. The equivalence harness's
    `ep_origin_occupied` class checks this case.
  - **A capturer exists but ep∓8 is not an enemy pawn** (empty, or another
    piece): python-chess applies a nonsense capture, removing a knight or the
    king from ep∓8, and its answer is not a table value for any real position.
    The C prober raises `ValueError` instead. This is the only refused ep
    class. python-chess's own `status()` also flags these positions
    (`STATUS_INVALID_EP_SQUARE`).
  - A FEN ep field of `a1` means "no ep square" in both readers (python-chess
    stores square 0 and its ep logic treats 0 as none); a CBoard cannot carry
    an a1 ep square at all.

**Root ranking: 50-move aware.** `probe_root` returns, per legal move:

- the move's DTZ counted from the root (Fathom `tb_probe_root`'s per-move
  results);
- the rank and score from Fathom's `root_probe_dtz`, which use the board's
  halfmove clock.

The rank is

```
dtz > 0: 1000 if dtz + clock <= 99 else 1000 - (dtz + clock)
dtz < 0: -1000 if 2*|dtz| + clock < 100 else -1000 + (|dtz| + clock)
dtz = 0: 0                                   (has_repeated=False)
```

These are the same buckets as the repo's `tablebase._rule50_dtz_key`.
`has_repeated=True` drops a win out of the 1000 bucket (rank
`1000 - (dtz + clock)`). **`use_rule50` changes only the score, never the
rank.** With it off, every win scores as a mate and every loss as mated, but
the rank stays clock-aware. For example, `8/8/8/4k3/8/8/8/KBN5 w - - 90 1`
gives `a1a2` = `(60, 850, 450)` with `use_rule50=True` and
`(60, 850, 31744)` with `use_rule50=False`.

**The one root difference from the repo's python-chess root logic is
documented, not tolerated.** `tablebase._dtz_of_played_move` returns 0 for a
move after which `child.is_fifty_moves()` holds (root clock ≥ 99, a
non-zeroing, non-mating move). It treats that move as a fifty-move claim.
Fathom has no claim concept: it reports the table distance (±(|child dtz|+1))
and ranks the move in the "50-move draw in sight" band. The equivalence
harness checks that move against `_dtz_ignoring_fifty` (the same function
without that short-circuit), so the comparison is still exact. Whoever
switches the UCI root shortcut must keep the repo's claim rule on top of
Fathom's numbers.

## Where the two probers answer differently

On every legal position within the loaded tables, the two probers return the
same WDL, DTZ and root values. They deliberately differ on these inputs:

1. **The refused ep class** above: a capturer exists but ep∓8 is not an enemy
   pawn. python-chess returns a value for a nonsense capture; C raises
   `ValueError`.
2. **Illegal positions** (Fathom's `is_valid`, listed under API): python-chess
   often returns values for them; C raises `ValueError`.
3. **Positions with more men than the loaded tables** (including 7+ men):
   python-chess sometimes still answers by resolving a capture that leads into
   the tables (its `probe_ab` capture cutoff), and C returns `None`. With
   only 3-4 man tables loaded this also hits 5-man positions with such a
   capture. The C prober never answers above `largest()`.
4. **Non-corner castling rights on a CBoard** (a right on a rook that is not
   on its corner, e.g. `K` with the rook on f1): python-chess raises
   `KeyError`, but `CBoard.from_board` keeps corner bits only, so the CBoard
   path probes the position without that right and returns a value. The FEN
   path refuses it (`None`), the same "no answer" as python-chess.
5. **Shredder castling letters** in a FEN: python-chess parses them, C raises
   `ValueError` (malformed FEN).
6. **FEN whitespace:** C requires exactly one space between FEN fields;
   python-chess accepts runs of spaces. A double space is a malformed FEN
   (`ValueError`) here.

Beyond these, the root's fifty-move-claim rule (above) is a difference in
convention, not in table values.

## Wiring rules for the switch PRs

- **Catch `ValueError` at the root probe and treat it as "no TB".** A UCI
  `position` command can deliver any of the refused or illegal inputs above;
  the engine must fall through to search, never crash.
- **Pass the production pair in full.** `init("<...>/syzygy_3-4-5")` alone
  returns 6 and raises nothing: 6-man WDL works (its WDL files are in that
  directory) and 6-man DTZ returns `None` (its DTZ files are in the second
  directory). The wiring must check DTZ availability for the largest class
  (for example, probe the DTZ of one known 6-man position after `init`) rather
  than trusting `largest()`.

## Thread safety, fork, platforms

Fathom's tables are process-global, so `_tb_ext` is a process-wide singleton:

- Every probe releases the GIL and holds a shared (read) lock on the table
  set. WDL/DTZ probes run concurrently; Fathom protects its lazy table loading
  with its own mutex and atomics.
- `init()`/`free()` take that lock exclusively, so tables are never unmapped
  under an in-flight probe.
- `probe_root` also holds a module mutex. Fathom documents `tb_probe_root` as
  not thread-safe, and the lock makes concurrent calls serialise instead of
  relying on callers.
- Each `probe_root` records, for its own thread, the wait for that mutex, the
  time holding it, Fathom's WDL / DTZ table look-ups (the recursive ones inside
  `probe_dtz` included; one `DEEPFIN-LOCAL` counter line in `probe_table`) and
  the thread's major page faults; `last_root_probe_stats()` returns them. Under
  UCI `debug on` the search's root shortcut prints them as one
  `debug: tb_shortcut` line before its answer (#1789). A search thread the
  watchdog (or the next go's park) has silenced writes that line to stderr
  instead, marked `late=1 mono_ms=<system monotonic clock>`, so a cold overrun
  is still measured and stdout gets nothing after the go's bestmove. That
  write can neither raise nor block the thread (it still owns the worker): it
  goes through the process's one bounded stderr writer
  (`chess_anti_engine/bounded_stderr.py`, shared with the C Gumbel search's
  own diagnostics, #1821). No stderr is a skip; a regular file or /dev/null
  is written inline; a pipe, pty or socket is skipped at once when `poll`
  finds it full, else written on a daemon thread waited at most 50 ms. One
  write is in flight at a time, and once a wait on it times out, later lines
  drop at once until it returns. The C
  numbers are collected on every root probe, debug on or off (three clock
  reads and two `getrusage` calls, about 2-4 us against a 0.1-4.5 ms warm
  probe); only the line is gated on `debug on`.
- `major_faults` caveats: it is the probing thread's own count, taken after
  the root mutex is acquired (a lock wait takes none); it counts MAJOR faults
  only, so a page whose read another thread already started (a leaf probe, the
  fallback helper) waits in the kernel without counting; and fault-around /
  readahead map several pages per fault, so it counts I/O events, not pages.
  Cold 6-man probes measured 104-206 faults at about 0.2 ms each (21-41 ms),
  warm ones 0.
- The search's root shortcut calls `probe_root` on a helper thread, waited at
  most the go's deadline minus a search reserve, and reserves through the
  engine's one-probe gate (`uci/tb_probe_gate.py`) shared with the busy /
  watchdog table tier: a probe given up on keeps the reservation until it
  returns, and later callers skip the table rather than wait on the root mutex
  behind it (#1789, #1781).
  A helper given up on still reports: when its probe returns it writes its
  own `debug: tb_shortcut outcome=late_return` line, with the C numbers, to
  stderr (`late=1 mono_ms=...`), never stdout.
  Its answer stays usable for the SAME root (position, history,
  `searchmoves`, ponder) until the bestmove: the search adopts it between
  chunks and once more just before its result goes out (`outcome=adopted`;
  the 50-move edge, where the leaves keep the table class but not the
  rule-50 class), and the real phase after `ponderhit` waits for it within
  its own limit instead of skipping (`outcome=reused`) -- or the ponder
  phase's search, still running just after `ponderhit`, adopts it. An answer
  landing after the bestmove is never used by that go. A kept answer is
  dropped whenever the tables or the rule change (`SyzygyPath`,
  `Syzygy50MoveRule`, a stale C set) and at `ucinewgame`; the record's key
  also carries a table epoch bumped at each of them.
- A shortcut that gives up (or finds another root's probe pending, or no time
  left) starts the root's **give-up screen** (`uci/tb_screen.py`, #1795's
  acceptance cell). The screen is a helper that reads the root's rule-50
  class, then its children's one at a time, in the net's prior order once the
  root eval is cached. Each read is one `probe_wdl_fen`, plus one
  `probe_dtz_fen` for a decisive answer at a positive clock (the leaf's
  boundary). Those take only the shared table lock, never the root mutex, so
  the screen runs beside the probe it shadows.
  The unsearched answers (the watchdog, busy and failed-search tiers) never
  play a move it shows dropping the class while a move it has not refuted
  remains. That covers every tier: the tree, the root policy, the fresh
  eval and the square-order move (review E's F1). The root-policy tier plays
  the best-prior move it shows keeping the class, when it knows one; with no
  cached prior, a `tb_screen` tier plays it. When the screen has refuted
  every allowed move, its knowledge cannot keep the class with any of them,
  so it withholds nothing and the tiers answer as without it. For a whole
  won or drawn root that cannot happen, and a screen part-way through still
  has unknown moves, which are played. A lost root is not screened. Nothing
  waits on the screen: it only narrows what those tiers may play. A screen
  belongs to one root with its history (FEN plus move stack). It is dropped
  with the tables, the rule and at `ucinewgame`, and is cancelled when another
  root's shortcut starts. A cancelled screen publishes nothing more: the
  cancel and each publication share one lock. Under
  `debug on` every unsearched answer on a screened root is preceded by `debug: tb_screen root=…
  keeping=… refuted=… done=… age_ms=… source=… move=…`.
  Why: on the cell's cold C1 root (`4kB2/8/2K1P3/8/2Bb4/8/8/8 w - - 2 78`) the
  probe returned 44-52 ms after it started, against the watchdog's 42 ms of a
  `go movetime 50`. The root policy's top move drew, 3 times out of 3. No
  wait inside the movetime holds both: one of the three probes returned past
  50 ms.
- `probe_wdl_batch` compares the caller's `generation` with the loaded one
  under the same shared lock as its probes, and `init()`/`free()` bump the
  generation under the exclusive lock. A caller therefore can neither probe
  unmapped tables nor be answered from a table set other than the one it was
  configured for, whatever thread it runs on and however late it runs.

Fork: there is no `pthread_atfork` handler. Do not fork while another thread
is probing, because the child could inherit a held lock. Call `init()` again in
a forked child before probing; the mappings are inherited, but nothing else
should be assumed. Windows is untested. The path separator follows Fathom's
(`;`), and the directory check uses POSIX `stat`/`access`.

Upstream behaviours to know about: if `mmap` of a table fails, Fathom calls
`exit()`. It prints `info string Incomplete tablebase file` for a truncated
file and skips that file. Tables are opened `O_RDONLY` and mapped `PROT_READ`.

## Evidence

- `scripts/tb_prober_equivalence.py` banks every observation and a manifest
  under the bulk-artifact root, `tb-prober-equivalence-20261114/`. The
  observations are the FEN, both probers' WDL/DTZ, and per-move root rows.
  That run was against the production pair (3-6 man WDL, 3-5 man DTZ in the
  first directory, 6-man DTZ only in the second). Its totals and throughput
  are in the PR that added this file.
- The 2026-12-01 extension of the same script (`--tables`, `--per-men`,
  `--edge-checks`) adds clocks 1/50/100, the `rule50_edge` and `ep_decisive`
  classes, a judge of the UCI root's actual pick
  (`RootTablebase.root_move`) against an independent python-chess rule-50
  oracle, and C-only checks of partial table sets. Run against the production
  pair: 35,223 positions (3-man 5,285, 4-man 6,178, 5-man 8,799, 6-man
  14,961), 6,945 roots (104,256 moves), 600 partial-set probes, zero
  mismatches; banked under `review-tb-20261201/equivalence_run/`. The same
  sweep found no ASan/UBSan report in the existing TB tests or in 574k probes
  racing 3,890 init/free/switch calls, and no fd or mapping left after 1,000
  init/free cycles.
- `tests/test_tb_prober.py`: the table-free tests run in CI. The table tests
  skip in CI with a printed reason, because CI ships no tables. Wherever tables
  are found (`$CAE_SYZYGY_PATH`, the production pair, or
  `data/syzygy_3-4man`), they run, and a disagreement fails.
- The committed crash fuzz (`scripts/tb_prober_fuzz.py`, and the fuzz test)
  only exercises probes when tables are present, so CI never runs it. What
  protects CI is the table-free refusal test: the illegal and refused-ep
  inputs raise `ValueError` before any table is touched, with no tables
  loaded.

## UCI root shortcut (`uci/tb_root.py`)

The engine's root DTZ shortcut (`search._try_tb_root_bestmove`) calls
`RootTablebase.root_move`, which makes ONE `probe_root_fen` call for the per-move
DTZ of every legal root move and then reproduces
`tablebase.try_tb_root_move`'s choice (two differences, both "searched
instead of answered", are listed after this list):

- the claim rules of `_dtz_of_played_move` are applied from the engine's
  `Position` on top of Fathom's numbers: a mating move is distance 1; a move
  into stalemate, insufficient material, threefold repetition (from the
  position's history since the last zeroing move, which Fathom never sees)
  or, with `Syzygy50MoveRule` on, a run-out 50-move counter is distance 0;
- moves are ranked with the repo's own `_rule50_dtz_key` / `_plain_dtz_key`
  over python-chess's legal-move order (`legal_in_generation_order`, the
  same order computed on `Position`), first best wins. Fathom's rank and
  score are not used at all, so the tie-break inside a bucket is the repo's
  (shortest win / longest loss, then move order), not Fathom's;
- the reported WDL is `try_tb_root_move`'s (`_wdl_adjusted_for_rule50`), on
  the leaf rule's edge (`_rule50_dtz_edge`). At a counter of 0 (a root at
  clock 0, or the counter after a zeroing move) a win or loss is certain
  for `|dtz| <= 100`: lc0's clock-0 rule, and Fathom's own guarantee ("n =
  100 immediately after a capture or pawn move" is "certainly a win"). At a
  positive clock it is certain when `|dtz| + clock <= 99` and a 50-move draw
  from 101. A sum of exactly 100 cannot be decided from the stored DTZ (one
  ply short it is a 50-move draw, exact it is the result), and the score is
  0 there. That is right for `8/8/8/5K2/1n5k/8/8/2R5 w - - 98` (c1c4: DTZ 2
  from the root, child stores -1, exact -2), reported as a win under the
  former `<= 100`, and under-reports a real win for KRvK
  `8/8/8/4k3/8/8/3K4/3R4 w - - 77` (stored and exact 23: White mates on the
  move from clock 99). A LOSS at that sum has a second witness, the root's
  own stored DTZ (one more probe, C `probe_dtz_fen` / python-chess
  `probe_dtz`): when the leaf rule decides the loss on it, the score is a TB
  loss, so the root never scores 0 where the leaf rule proves a loss in the
  same position (KRvKN `8/8/8/5K2/1nR4k/8/8/8 b - - 98`: the root stores -1,
  1 + 98 = 99, while every reply has DTZ -2 from the root). A win is decided
  by the chosen move alone. The move choice (`_rule50_dtz_key`) is unchanged.

Every reader of `uci/tb_root.py` and of the give-up screen (`uci/tb_screen.py`)
takes the engine's `Position` (#1831 slice 8); Fathom is handed its FEN, so
no python-chess board is built to answer a root.
`tests/test_uci_tables_on_position.py` compares the readers with their
board-era code (`tests/_board_era_tables.py`) on a given table set. CI runs it
on the 3-man fixture in the repository only (CI ships no other tables). The
production pair is compared by hand, with `CAE_SYZYGY_PATH` naming both
directories:

```bash
CAE_SYZYGY_PATH=<syzygy_3-4-5 dir>:<syzygy_6 dir> python -m pytest tests/test_uci_tables_on_position.py
```

That run adds a `[CAE_SYZYGY_PATH]` case and prints its coverage; so do the
real-table files (`test_uci_tb_root_c`, `test_uci_tb_leaf_c`,
`test_uci_tb_root_rule50_edge`, `test_uci_tb_leaf_rule50`,
`test_uci_final_info_matches_bestmove`), which skip their real-table cases
without tables.

The give-up screen's prior order (`SearchWorker._prior_order`) is not
trusted blindly. A cached prior row that cannot order the moves -- not numeric,
not exactly one position's row, or holding NaN -- raises ValueError, the one
data error (`tb_screen.ORDER_DATA_ERRORS`); so does a move it cannot index. The
screen then goes on in generation order, counted in `describe()` (the `debug
on` note's `order_errors=`) and logged with its traceback once per engine. Any
other exception, a TypeError included, ends the screen (`failed=` in the note),
also logged once. The engine-wide counts appear on the same `debug on` line
(`engine_order_errors=`, `engine_screen_failures=`), which is where the WARNING
sends the operator. Neither can make an answer late: the screen is a helper no
go waits on.

Two differences from `try_tb_root_move`, both "python-chess answered, the
engine now searches"; neither changes a move that is answered:

1. More men than the loaded tables: python-chess sometimes resolved such a
   root through a capture into the tables, the C prober never answers above
   `largest()`. Example: `8/8/8/2br4/3P2k1/4B3/2p5/4K3 w - - 95 40` (7 men)
   with 6-man tables.
2. WDL table present, DTZ table absent: python-chess could still rank the
   root when every child resolved by zeroing moves; `probe_root` needs the
   DTZ table. Example: `7n/8/4k3/8/6P1/5p1K/1p6/8 w - - 5 40` with only the
   first directory of the production pair. The engine warns at load when WDL
   tables lack DTZ.

### Eager validation at load

Fathom initialises a table on the first probe of its material. A corrupt
file therefore used to fail on move 60 instead of at `setoption`; one random
tail overwrite of `KQvKR.rtbw` made `setup_pairs` malloc a garbage size and
write through NULL (SIGSEGV, forfeit). Now:

- `tb_root.load` initialises EVERY registered table's WDL and DTZ file
  (`_tb_ext.validate_table`, the same `init_table` the first probe would run).
  Cost on the production pair (510 WDL + 510 DTZ): 0.16 s with the files in
  page cache, 0.01 s for `init` itself; it reads only each file's header and
  symbol table. A failure refuses the path, naming the file.
- A small marked local patch to the vendored `tbprobe.c` (see
  `fathom/VENDORED.md`, "Local patch") makes `init_table` fail cleanly
  instead of crashing for the header-level corruptions: allocation failure,
  an implausible header, a symbol table that indexes past itself or loops,
  and index/size/data sections that do not fit in the file. A local fuzz
  (300 corrupted copies of smoke-set tables: random tails, header bytes,
  scattered bytes) crashed validation 0 times (237 refused, 63 accepted:
  those corruptions sit in compressed data, which no header check sees).
- Table files present in the directories that Fathom did not register (it
  drops a file whose size is not 16 mod 64 with only an `info string
  Incomplete tablebase file` on stdout) also refuse the path, named.
- **What is still possible:** a file whose corruption is in its compressed
  data passes validation and can still crash or mis-answer at probe time.
  Every Syzygy prober shares this. `deepfin --selfcheck
  --syzygy <path> --syzygy-require-checksums` hashes every file against a
  checksum list (`chess_anti_engine/tb/checksums.py`; docs/TCEC_SETUP.md,
  section 7) and runs the full validation in a child process.

`try_tb_root_move` itself no longer has a production caller; it is the
reference `tests/test_uci_tb_root_c.py` compares against: per-move DTZ, chosen
move and WDL, both `Syzygy50MoveRule` settings, over ~1,700 roots on the
production pair (en passant, clocks 90-99, cursed/blessed results, mates and
stalemates in one, threefold-repetition children, both colours to move). The
test SKIPs without tables.

Engine wiring (`Engine._install_tablebase`): `SyzygyPath` loads the C table set
first, validating every table (below). A refusal (a component that is not a
readable directory, no table at all, a corrupt table, or a table file Fathom
did not load) frees the C tables, clears BOTH the root shortcut and the
python-chess leaf probe, and prints `info string error: SyzygyPath ... REFUSED
by the C tablebase prober (...)`, repeated before every `readyok` while that
path stays configured. A good path prints `info string Syzygy root prober: C Fathom ...`
with the table counts, and a warning when some WDL tables have no DTZ (the
split production pair given by halves). `Syzygy50MoveRule` rebuilds the handle
on the same tables; a new `SyzygyPath` re-initialises them. A handle built for
an earlier table set (another engine in the same process re-loaded it) is
never probed: the search drops the shortcut with one `info string root
tablebase shortcut disabled ...` and searches the root normally.
`Engine.close()` and clearing `SyzygyPath` free the C tables only while they
are still the set this engine loaded.
`go searchmoves` asks the shortcut for the DTZ-best of those moves
(`RootTablebase.root_move(allowed=...)`, #1740; it used to skip the
shortcut, and the restricted search's first chunk could overrun a short
clock). Restricted or not, the answer follows one history rule
(`RootTablebase.pick`, #1748): when the DTZ-best win lets the opponent
complete a threefold with one reply (read from the move stack; unknown
history counts as repetition-free), the DTZ-best win of the same class that
does not is played; when every such win does, the DTZ-best move is played
with a draw score (the opponent can claim). The check is one reply deep and
re-runs before every move; that residual case (no safe win left) needs a
history that already holds a twofold (#1754 review D). The shortcut never declines to a search on
history. An input the C prober refuses (`ValueError`) is "no TB answer" and
the search plays.

## UCI leaf probe (`uci/tb_leaf.py`)

The search's in-tree probe (leaf WDL overrides on every wired UCI search path,
and the root eval in `SearchWorker._ensure_root_eval_cached`, which runs
whenever the root shortcut does not answer) is `tb_leaf.CLeafProbe`. It is a subclass of
`tablebase.SyzygyProbe` so every search path's annotation accepts it, but it
never calls `SyzygyProbe.__init__` (which opens python-chess) and defines every
method the search uses. `Engine._install_tablebase` builds it from the table
set `tb_root.load` returned; `SyzygyProbe` is still what selfplay, the arena
and the worker construct.

`CLeafProbe.apply` is `SyzygyProbe.apply` with one `probe_wdl_batch` call in
place of a `chess.Board(cb.fen())` + `Tablebase.probe_wdl` per leaf:

- **Eligibility is the caller's, unchanged.** With `indices` the leaves were
  pre-filtered: classic Gumbel by the C tree (`get_pending_tb_leaves`: no
  castling, at most `max_pieces` men, any halfmove clock) and `puct_tb`
  (PUCV, pool, RPG) by its clock-0 rule (the walker pool, deleted in #1786,
  used the same clock-0 rule). Without `indices` (the
  root eval) the probe filters castling and piece count itself, as before.
  `max_pieces` is the largest WDL table's man count, the value `SyzygyProbe`
  derived from its `wdl` keys (`LoadedTables.largest_wdl`).
- **Value, unchanged.** One-hot WIN/DRAW/LOSS logits; with
  `Syzygy50MoveRule` on (`cursed_as_draw`) a cursed win / blessed loss is a
  draw, with it off it is decisive. `solved_out` gets 1 / -1 / 2.
- **The halfmove clock (the one deliberate difference from `SyzygyProbe`).**
  Both call `tablebase.rule50_leaf_status`; `SyzygyProbe(rule50_clock=False)`
  is the legacy clock-blind probe that selfplay builds only under
  `syzygy_outcome_mode: theoretical_wdl`. With `Syzygy50MoveRule` on, a WDL
  win is a win within 50 moves of a zeroing move, so at a positive clock it may
  be a 50-move draw (KRvK at clock 80 with DTZ 23 searched as a proven win
  while the root shortcut, which is clock-aware, scored it 0). At clock 0 a
  WIN/LOSS is written. A draw (including cursed / blessed) is a draw at any
  clock. With the rule off the clock bounds nothing (`SyzygyProbe` does not
  read it); `CLeafProbe` still applies the history condition below to a
  positive-clock WIN/LOSS (cursed / blessed included), because a threefold
  is no less a draw without the 50-move rule: reviewer D's line read SOLVED
  LOSS in that mode before the fix.
  - `SyzygyProbe` (selfplay, arena, worker) passes no DTZ: a positive-clock
    WIN/LOSS is "no TB answer" (the leaf keeps the net's WDL; a probe, not a
    hit), lc0's clock-0 rule and the statuses of the selfplay strict probe
    (`rule50_match_status`). The strict probe (`rule50_aware=True`) under a
    non-legacy draw rule also reads the DTZ it already probes, for the draw
    side only: at `|dtz| + clock >= 101` it writes the draw logits (a hit)
    but no `solved_out`, since strict adjudication plays that position on
    ([strict TB](selfplay_strict_tb.md)).
  - `CLeafProbe` (UCI) passes the leaf's DTZ (`_tb_ext.probe_dtz`, one scalar
    call per such leaf) when a DTZ table covers the material (`n_dtz` > 0, at
    most `largest_dtz` men; `probe_dtz` returning None, raising, or a DTZ that
    contradicts the WDL is "no TB answer"), and the shared rule decides: a
    DRAW (`solved_out` 2: cursed / blessed at this clock) when
    `|dtz| + clock >= 101`, "no TB answer" at exactly 100, and the WIN/LOSS
    at `<= 99` only under the history condition below (otherwise "no TB
    answer"). A stored DTZ can be one ply short (Fathom `probe_dtz`); the
    review of #1619 reproduced two clock-99 leaves with stored DTZ -1,
    `8/8/8/5K2/1nR4k/8/8/8 b - - 99` and `8/7K/8/P6P/1k6/p7/8/8 w - - 99`, that
    are 50-move draws and were searched as proven losses under `<= 100`.
    - History: `CBoard.repetition_free_since_zeroing()`, the leaf's board
       knows every position since the last zeroing move (its hash stack covers
       the halfmove clock: the game history the engine was given plus the tree
       path) and none of them, the leaf included, occurs twice. The 50-move
       DRAW does not need it: a repeat only adds draws. A repeat can turn a DTZ
       win into a threefold draw: from `8/8/8/4k3/8/8/3K4/3R4 w - - 0 1`,
       d2e2 e5f6 e2d2 f6e5 d2c2 e5f5 c2d2 leaves Black at clock 7 with DTZ -28,
       and f5e5 repeats the start a third time. With no repeat in the window,
       the exact |DTZ| strictly decreases every ply along play that is
       optimal by the exact DTZ, whatever the defender plays. So the future
       positions differ from one another and from the leaf, and each can
       match at most one window position: a window position may recur once,
       but nothing reaches a third occurrence, under either a genuine or a
       claimed threefold. This needs the exact DTZ: a stored DTZ can stay the
       same across a ply (`8/8/8/5K2/1nR4k/8/8/8 b` stores -1 and every reply
       leaves +1). The test is sufficient, not necessary; it compares
       positions with the board's raw castling bits, so it relies on the
       rights being clean, which the UCI `position` handler ensures. A root
       set up from a FEN with a positive clock (`position
       fen ... 40 100`, no moves) does not know its run, so its positive-clock
       leaves get no WIN/LOSS until a zeroing move (their 50-move draws are
       still answered); Stockfish's `root_probe` instead treats unknown
       history as repetition-free. The condition applies with
       `Syzygy50MoveRule` off too (every positive-clock WIN/LOSS, cursed /
       blessed included): the argument then runs over the exact distance to
       mate, which also falls every ply under optimal play.
  - `probe_dtz` takes no generation, so after a batch that used one,
    `is_current()` is checked and, if the set was replaced, the whole batch is
    refused (no leaf answered, `stale_batches` counts it), exactly as a stale
    `probe_wdl_batch`. `dtz_probes` counts the leaves handed a DTZ probe.
- **Counting, unchanged.** `probes` counts every leaf handed to the prober,
  `hits` every answered one; `tbhits` in `info` is `hits` (plus the root
  shortcut's 1). The counters take a lock: the GIL is released inside the
  batch call and pool threads share one probe.
- **"No TB answer"**, where the leaf keeps the net's WDL and counts as a probe:
  every input python-chess raised on (castling rights, a table missing from
  every directory with no capture cutoff, illegal positions, `KeyError` /
  `IndexError`) is a C `None` or refusal. On the inputs where python-chess
  answered and C does not (the list under "Where the two probers answer
  differently": the refused ep class and illegal positions, which a search
  below a legal root never produces, and positions above `largest()`, which no
  caller hands over because every filter uses `max_pieces`), the leaf is "no TB
  answer". There is no fallback to python-chess.
- **No cache.** Neither probe caches answers; `override_leaf_values` writes into a copy
  (as the walker pool did before #1786), classic Gumbel into the evaluator's fresh
  output (section 6 of `docs/search_and_encode_paths.md`), all unchanged.

Lifetime: the probe carries `LoadedTables.c_generation` and passes it to
`probe_wdl_batch`. After any re-init or free of the C set (another engine in
the process loading a different path, `SyzygyPath` cleared, `quit`), a batch
from that probe -- on any pool thread, including a worker abandoned after a
device fault that is still inside a call -- probes nothing and returns `None`;
the probe logs one warning and its leaves get no answer. `SearchWorker.run`
drops a stale probe before the next search, resets the tree (it was grown with
the old set's values) and prints `info string leaf tablebase probing disabled
(...)` before that search and every later one, until `setoption name
SyzygyPath` installs a fresh probe. `setoption` never runs beside a search:
like every option it first STOPS the running search (a `go infinite` or
ponder search answers its `bestmove` before the load line appears; the same as
before this change) and waits for the search thread; if the search does not
stop in time it is parked and the `SyzygyPath` change is rejected.

**Two engines in one process** (a test harness or an in-process tournament
runner, not the UCI binary, which holds one engine): Fathom's table set is
process-wide. When engine B loads a different path, engine A's leaf probe and
root shortcut go stale; A then plays WITHOUT tablebases (no leaf overrides,
no root shortcut) and prints the `leaf tablebase probing disabled` line before
every search until its own `setoption name SyzygyPath` reloads its path --
which in turn makes B's handles stale. The python-chess probe A had before
kept a per-engine handle and was unaffected. Re-installing automatically is
deliberately not done (it would silently take the table set from B). A
single engine process (normal tournament play) is unaffected.

Evidence (`tests/test_uci_tb_leaf_c.py`; and `tests/test_uci_tb_fixture.py`,
which runs in CI on the committed complete 3-man set in
`tests/fixtures/syzygy_3man/`, 25,824 bytes: known W/D/L codes from
`probe_wdl_batch`, the leaf differential against python-chess, the root
shortcut differential and a `SyzygyPath` engine subprocess):

- Differential, production pair: 5,247 leaves (2- to 7-man; 181 with castling
  rights, 32 with an en-passant square, 845 at halfmove 0, 1,091 at 50-99,
  2,033 at 100+, 90 checkmates/stalemates, 24 cursed wins / blessed losses,
  1,010 7-man), the root-eval call and the pre-filtered leaf call, both
  `Syzygy50MoveRule` settings: rows written, solved statuses, hits and probes
  identical. 7-man leaves handed over as if pre-filtered (no caller does) are
  the only difference: python-chess answered 666 of them through a capture into
  the 6-man tables, C answers none. An incomplete set (KQvKR, KQvK, KNvK
  only) agrees on every leaf, including which ones get no answer.
- Search identity, production pair: a fixed-seed CPU search (classic Gumbel
  and the 1-device multi-GPU PUCT pool, both rule settings) from 7- and 8-man
  roots and `searchmoves` roots gives the same bestmove, score, PV, nodes,
  `tbhits` and root visit vector with either probe, and the same as `main`.
- Throughput, production pair, 4,000 5-6-man leaves in batches of 32 through
  `apply`, pages warm: python-chess 7,260 leaves/s on one thread and 6,835 on
  four; C 412,977 and 339,844 (57x and 50x). The raw `probe_wdl_batch` call
  is about 1.0 M leaves/s against 0.54 M for a `probe_wdl` loop.

## Selfplay labels (`tb/label_tables.py`)

`tablebase.get_label_tablebase(path)` returns the handle every label function
reads (`probe_wdl`, `rule50_adjudicate_result`, `tb_adjudicate_result`,
`probe_best_move`, `outcome_result`, `rescore_game_samples`,
`rescore_game_rule_aware`). It reads the C prober when, and only when, its
answers can be exact:

- The path is a **complete, closed table set** (`require_complete_table_set`)
  holding every material up to its largest table, Fathom's table counts match
  the file stems, and every header validates. A closed set missing a material
  is not enough: Fathom's root search counts an en-passant capture into a
  present table where python-chess skips it and then misses the absent table.
  No table may sit in two directories of the path (Fathom reads the first
  copy, python-chess the last). The published 7-man set has no tables with a
  bare king, so a path with 7-man directories keeps python-chess (exact, but
  without the speed-up); the production 3-6 pair passes.
- A position Fathom refuses as illegal (no legal game reaches one) is answered
  by python-chess for that probe; the handle stays on the C prober.
- Positions with more men than the loaded tables are answered by a
  line-for-line port of python-chess's capture search (`probe_ab`,
  `probe_wdl`, `probe_dtz_no_ep`, `probe_dtz`) that asks C at each node it can
  answer. python-chess answers such positions; C alone returns nothing, so
  without the port labels would change above the table set.
- Positions whose castling rights python-chess refuses (raw rights, not just
  legal ones) or a non-standard variant raise the same `KeyError` family.

Otherwise the handle keeps the python-chess reader and logs why once: an
incomplete set, a second label path in one process (the C prober is a
process-wide singleton), a C set already loaded by another reader (the UCI
engine; with two label paths, such as `syzygy_path` and a different
`syzygy_rescore_path`, the first one called gets the C prober), or a C set
re-initialised during the handle's life (the generation is
checked before and after each C probe; on a change the handle drops to
python-chess for good). A forked child re-initialises its own copy.

Evidence: `scripts/tb_label_equivalence.py` runs every label function both
ways on a seeded set of positions and games and fails on any difference; the
2026-12-16 record has the run (0 differences in 109,500 comparisons on 3-4-man
tables) and, since 2026-12-17, the same harness on the production 3-6-man pair
(0 differences in 1,195,593 comparisons;
[record](experiments/2026-12-16-tb-labels-native-fathom.md#production-tables-2026-12-17)). `tests/test_tb_label_tables.py`
checks the same equality on the committed 3-man fixture, the fallbacks, and
that no label call reaches `chess.syzygy` once the C prober is loaded.

## Follow-ups (not in this PR)

Each switch is its own PR. Each one must prove bit-identical outputs on a
frozen input set, because a difference at a selfplay leaf is a target change.

1. **`SyzygyProbe.apply` leaf WDL for selfplay / arena** (`tablebase.py`).
   Done for the UCI engine (`CLeafProbe`, section above, root eval included)
   and for strict selfplay's rule50-aware probe (`c_prober=True`, below).
   Legacy (non-strict) selfplay and the arena still build
   `chess.Board(cb.fen())` per eligible leaf. Switching them is a
   selfplay-target question: experiment record and identical override rows on
   a frozen leaf set first.
2. ~~**UCI root DTZ shortcut**~~: done (section above).
3. ~~**Strict match status**~~ (`rule50_match_status`, `selfplay/strict_tb.py`):
   done for strict selfplay. `StrictSelfplayTablebase.prober` is the path's
   label handle ("Selfplay labels" above) while it is on the C prober, and the
   strict search probe (`SyzygyProbe(rule50_aware=True, c_prober=True)`) reads
   WDL and DTZ from the leaf's CBoard in place
   (`LabelTablebase.probe_wdl_dtz_cboard`) and its natural outcome natively
   where that is exact (mate or stalemate with a pawn, rook or queen on the
   board below clock 99), python-chess otherwise. Identical rows, statuses,
   witnesses and policy moves:
   `docs/experiments/2026-12-21-strict-leaf-probes-c-prober.md`. The arena
   and the BT4 scripts build the rule50-aware probe without `c_prober` and are
   unchanged.
4. ~~**Selfplay adjudication and rescoring**~~: done ("Selfplay labels"
   above; `docs/experiments/2026-12-16-tb-labels-native-fathom.md`).
5. **`puct_tb` leaf hooks** (the walker hook was deleted, #1786).

**Do not unify or change the leaf eligibility rules while switching.**
Selfplay, arena and classic UCI Gumbel probe at any halfmove clock. `puct_tb`
probes only at clock 0, and strict mode has a third rule. Moving
any of these changes selfplay targets or engine behaviour, and needs an
experiment record and the owner's go-ahead
(`docs/search_and_encode_paths.md` §6).
