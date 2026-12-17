# 2026-12-16 · Selfplay tablebase labels on the native Fathom prober

**IDENTICAL on a complete 3-4-man set.** Every selfplay tablebase label and
adjudication result read through the C prober (`tb/label_tables.py`) equals
the python-chess result on 11,500 positions and 1,500 games: 109,500
comparisons, 0 differences. Single label calls run about 10x faster. The
production 3-6-man pair has not been run through the label functions yet; run
the command under Limits on it before deploying. Where the switch changes no
label it needs no training readout.

## Question and rule

Can selfplay's tablebase labels and adjudication (`probe_wdl`,
`rule50_adjudicate_result`, `tb_adjudicate_result`, `probe_best_move`,
`outcome_result`, `rescore_game_samples`, `rescore_game_rule_aware`, and
`rule50_match_status` on the same handle) read the vendored Fathom prober
instead of `chess.syzygy` without changing any output?

Rule, fixed before the full run: ship only if every compared output is
identical. Any difference stops the switch and is reported with its cause;
no label change ships under this record. A 1,173-position, 200-game pilot on
the same code also had 0 differences and is not counted below.

This is an implementation-equality check, not a training experiment. It
moves no data distribution and spends no GPU time.

## What changed

- `chess_anti_engine/tb/label_tables.py` (new): `get_label_tablebase(path)`
  returns a handle that reads Fathom only when the answers can be exact (a
  complete, closed table set; Fathom's table counts match the file stems;
  every header validates; and every material up to the largest table
  present). Positions with more men than the loaded tables go
  through a line-for-line port of python-chess's capture search that asks C at
  each node it can answer, because python-chess answers those positions and C
  alone does not. Otherwise (incomplete set, a second label path in one
  process, a C set held by the UCI engine, or a C set re-initialised during
  the handle's life) it keeps the python-chess reader and logs why once.
- `chess_anti_engine/tablebase.py`: the label functions above read
  `get_label_tablebase`. Unchanged and still on python-chess: the search-leaf
  probe `SyzygyProbe`, `try_tb_root_move`, `_probe_root_dtz` and
  `open_strict_match_tablebase` (follow-ups 1 and 3 in
  `docs/tablebase_prober.md`).
- `ext_check.REQUIRED_EXTENSIONS` now includes `_tb_ext`, so the worker and
  training refuse to start without it.
- python-chess stays as the oracle in tests and in the equivalence harness.

## Method

Harness: `scripts/tb_label_equivalence.py` (seed 20261216, defaults). It runs
each label function twice in one process, once through the new handle and
once with `tablebase.get_label_tablebase` patched to the python-chess reader,
and compares every output.

- Tables: a complete standard 3-4-man set, 70 files, each md5 equal to
  `chess_anti_engine/tb/syzygy_standard_3-4-5-6.md5`. Fathom loaded 35 WDL,
  35 DTZ, largest 4 men. Per-file md5s are in `tables.json`.
- Positions (11,500, legal only, deduplicated by FEN):
  - In-table (3-4 men), 8,440: random 5,600; king on the board edge 1,400;
    halfmove clock at the 50-move boundary 1,160; castling rights 220;
    en passant 40; en passant where the capture decides 20.
  - Above the table set (5-7 men), 3,060: random 2,400; edge king 600;
    en passant 60. python-chess answered 159 of these through its capture
    search, so the port was exercised on real answers, not only refusals.
  - By men: 3: 1,140; 4: 7,300; 5: 1,160; 6: 950; 7: 950.
- Per position: raw WDL and DTZ, `probe_wdl`, `rule50_adjudicate_result`,
  `tb_adjudicate_result`, `probe_best_move`, `rule50_match_status`, and
  `outcome_result` in `rule50_v1` (production) and `theoretical_wdl`.
- Games (1,500, 43,458 plies): random play with a capture bias from 5-7-man
  starts, half cut before a rule ends them; `rescore_game_samples` in both
  outcome modes and `rescore_game_rule_aware` with the claimable and
  threefold draw rules.
- Platform: Linux x86_64, Python 3.13.18, python-chess 1.11.2, repository
  base `41885eed4`.
- After the full run, review found that a closed set missing a material
  (for example a 3-4-man set without KPvKP) let Fathom answer a root
  en-passant capture that python-chess refuses
  (`8/8/8/3pP3/8/8/k7/4K3 w - d6 0 1`: `outcome_result` "1-0" against None).
  The gate now also requires every material up to the largest table (so a
  path with the 7-man tables, which lack the bare-king materials, keeps
  python-chess) and no table in two directories; such a set keeps
  python-chess. A position Fathom refuses as illegal is now answered by
  python-chess. A complete set passes the gate as before, so the run
  above is unaffected.
- After the full run, the python-chess opener became an argument of
  `label_tables.get_label_tablebase` (to break an import cycle); no probe
  logic changed. A 1,725-position, 200-game rerun on the final code also had
  0 differences.

## Result

| Output | Compared | Differences |
| --- | ---: | ---: |
| raw WDL, raw DTZ | 11,500 each | 0 |
| `probe_wdl`, `tb_adjudicate_result`, `rule50_adjudicate_result` | 11,500 each | 0 |
| `probe_best_move` | 11,500 | 0 |
| `rule50_match_status` | 11,500 | 0 |
| `outcome_result` (`rule50_v1`, `theoretical_wdl`) | 11,500 each | 0 |
| `rescore_game_samples` (both modes) | 1,500 each | 0 |
| `rescore_game_rule_aware` (claimable, threefold) | 1,500 each | 0 |

Speed on the same tables, one thread, warm pages:

| Call | python-chess | Fathom |
| --- | ---: | ---: |
| `outcome_result` (`rule50_v1`), per call | 0.452 ms | 0.048 ms |
| `probe_best_move`, per call | 5.35 ms | 0.42 ms |
| whole positions pass | 60.8 s | 7.6 s |
| whole games pass (rescoring) | 14.1 s | 5.8 s |

python-chess always ran first, so it may have paid some cold-cache cost; the
per-call figures come from a separate timing pass after both runs.

Share of selfplay time (estimate, not measured on the live run): with
`rule50_v1` a game reaches these calls about twice (adjudication on table
entry and one rescore), about 1-4 ms per game on python-chess against about
2.4 worker-seconds per game, so roughly 0.1% before and 0.01% after. The
worker's `selfplay phase stats` line (`tb=`) gives the measured share on the
live machine. The larger tablebase cost in selfplay is the search-leaf probe
(`syzygy_in_search`), which this change does not touch; the C leaf probe was
measured at 57x python-chess (`docs/tablebase_prober.md`).

## Limits

- Tables: the cloud session could not download the 5- and 6-man tables, so
  in-table equality is shown for 3-4 men; 5-7-man positions were compared
  through the capture search above the loaded set. Raw WDL/DTZ equality on
  the production pair was shown on 2026-12-01 (35,223 positions, 0
  differences, `docs/tablebase_prober.md` "Evidence"), and the rule code on
  top of the raw probes is unchanged. To repeat this record on the production
  pair: `python scripts/tb_label_equivalence.py --tables <3-4-5 dir>:<6 dir>
  --out <new dir>`; it exits 1 on any difference.
- Cursed wins and blessed losses do not exist in 3-4-man tables, so they are
  covered only by the 2026-12-01 raw equality and the unchanged rule code.
- Positions Fathom refuses as illegal are not reachable from legal games and
  were not generated.
- The fallback paths run the python-chess reader exactly as before, so they
  are equal by construction; `tests/test_tb_label_tables.py` checks that each
  one is taken.

## Evidence

Compact files in
[`evidence/tb-labels-native-fathom-20261216/`](evidence/tb-labels-native-fathom-20261216/):
`summary.json` (counts, timings, arguments), `tables.json` (table md5s),
`mismatches.json` (empty). The committed copies replace the local table and
output paths with placeholders.

Full per-position and per-game outputs, outside the repository at
`/mnt/project-files/tb-labels-20261216/run1/` (project shared files):

- `positions.jsonl.gz` sha256 `183b1771880f8198d47c51e347ca4a14b41eced50856c09af219841ee13e1739`
- `games.jsonl.gz` sha256 `c194a7f9a6e7cb7ad428cb5e93049d5ad7e36ef6e516a800eee22f44a40d02ab`
- `summary.json` sha256 `fa4e3a7eb2cb6dc06333cdf5dce51feac6794638ffe482518f461165c223dd21`
- `tables.json` sha256 `6dab524639933d664a19288cd4e667c40178b9edca27c7f7974f10c03baa3df2`

Both are reproducible from the seed and the table set.

## Deployment

Nothing changes on the live run until main is deployed and the workers
restart. Workers and training then require `_tb_ext` to be built on every
host. On the first label call a worker validates every table header, which
maps the whole set (about 150 GB of address space for 3-6 men, shared page
cache); a worker under an address-space limit (`ulimit -v`) would fail there,
as the UCI engine already would.
