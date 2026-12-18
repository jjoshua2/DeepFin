# 2026-12-16 · Selfplay tablebase labels on the native Fathom prober

**IDENTICAL on a complete 3-4-man set and, on 2026-12-17, on the production
3-6-man pair.** Every selfplay tablebase label and adjudication result read
through the C prober (`tb/label_tables.py`) equals the python-chess result:
109,500 comparisons on 11,500 positions and 1,500 games with 3-4-man tables,
and 1,195,593 comparisons on 132,177 positions and 1,500 games with the
production tables ([below](#production-tables-2026-12-17)), 0 differences in
both. Single label calls run about 10x faster. The record's rule is met on
the production pair. Production has not been deployed: this is a check of
the harness as run on 2026-12-17 (revision not recorded), not a statement
about any running job. Where the switch
changes no label it needs no training readout.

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

## Production tables, 2026-12-17

**IDENTICAL: 0 differences in 1,195,593 comparisons.** The rule above (ship
only if every compared output is identical) is met on the production pair.

The same harness with its defaults (seed 20261216) and
`--tables <3-4-5 dir>:<6 dir>`, the production 3-6-man pair. Exit 0 by the
harness's rule (0 mismatches): `mismatches.json` is empty, and the operator's
`run1.rc` beside the run folder holds 0. The harness itself writes no
exit-code file.

- Tables: 1,020 files (510 WDL, 510 DTZ; Fathom loaded 510 and 510, largest
  6 men). All 1,020 md5s in the run's `tables.json` equal
  `chess_anti_engine/tb/syzygy_standard_3-4-5-6.md5`.
- Positions: 132,177, all distinct FENs. By men: 3: 1,140; 4: 7,300;
  5: 27,602; 6: 93,025; 7: 3,110. By category: random 81,600; edge king
  20,400; 50-move boundary 19,948; castling rights 5,120; en passant 1,440;
  en passant where the capture decides 559; above the table set (7 men)
  3,110, of which python-chess answered 872 through its capture search.
- Cursed wins and blessed losses, absent from 3-4-man tables, are now
  compared directly: 280 positions with raw WDL ±1 (48 with 5 men, 232 with
  6).
- Games: 1,500, 55,477 plies.

| Output | Compared | Differences |
| --- | ---: | ---: |
| raw WDL, raw DTZ | 132,177 each | 0 |
| `probe_wdl`, `tb_adjudicate_result`, `rule50_adjudicate_result` | 132,177 each | 0 |
| `probe_best_move` | 132,177 | 0 |
| `rule50_match_status` | 132,177 | 0 |
| `outcome_result` (`rule50_v1`, `theoretical_wdl`) | 132,177 each | 0 |
| `rescore_game_samples` (both modes) | 1,500 each | 0 |
| `rescore_game_rule_aware` (claimable, threefold) | 1,500 each | 0 |
| **Total** | **1,195,593** | **0** |

The counts were recounted for this section from the run's per-position and
per-game outputs by comparing the two stored answers field by field, without
the harness: 1,189,593 position comparisons and 6,000 game comparisons, 0
unequal.

Speed on the production tables, one thread, python-chess first:

| Call | python-chess | Fathom |
| --- | ---: | ---: |
| `outcome_result` (`rule50_v1`), per call | 0.527 ms | 0.063 ms |
| `probe_best_move`, per call | 8.31 ms | 0.60 ms |
| whole positions pass | 1,766.6 s | 125.1 s |
| whole games pass (rescoring) | 19.5 s | 7.6 s |

The positions pass is 14.1x faster (13.4 ms against 0.95 ms per position);
the timed single calls are 8.4x and 13.9x. python-chess ran first and may
have paid the cold page-cache cost for 6-man tables, so the pass ratio is an
upper reading. Speed decides nothing here.

Not established by this run: the summary does not record the repository
revision that ran the harness (Python 3.13.15, python-chess 1.11.2), and no
worker or training job has run on this code. See Deployment.

Evidence:
[`evidence/tb-labels-native-fathom-20261217-production/`](evidence/tb-labels-native-fathom-20261217-production/)
holds `summary.json` and `mismatches.json`, with local paths and the platform
string replaced by placeholders. The full outputs are outside the repository
in `operations/tb-label-equivalence-20261217/run1/` under the artifacts root:

- `positions.jsonl.gz` sha256 `b69327a508b98f6aca7f298f04543eb47a85f9b394cbd2d44459f9f1fd9d1550`
- `games.jsonl.gz` sha256 `b2139edc9e37bbc8d2e915eb0ea32b98ba02df045b6758a22ee341c9c9ae224e`
- `summary.json` sha256 `7762ec7bd85886cad801f6f5492ca5601d2250113eeb20d105f8d50b64da7bf3`
- `tables.json` sha256 `d0be3340acdf19e11c6351b015c8bbee0ff1b9268a40c868f152458b7b1320ca`

## Limits

- Tables: the first run (Method and Result above) was made in a cloud session
  that could not download the 5- and 6-man tables, so it shows in-table
  equality for 3-4 men only. The production-table run above closes that gap.
  To repeat it: `python scripts/tb_label_equivalence.py --tables <3-4-5 dir>:<6 dir>
  --out <new dir>`; it exits 1 on any difference.
- Cursed wins and blessed losses do not exist in 3-4-man tables; they are
  covered by the production-table run (280 positions) and by the 2026-12-01
  raw equality (`docs/tablebase_prober.md` "Evidence").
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

Not deployed as of 2026-12-17: the live checkout is far behind main and
production training is stopped, so no production label has been produced
through the C prober. The equivalence run clears the record's condition for
deploying; it does not deploy. Nothing changes on the live run until main is
deployed and the workers
restart. Workers and training then require `_tb_ext` to be built on every
host. On the first label call a worker validates every table header, which
maps the whole set (about 150 GB of address space for 3-6 men, shared page
cache); a worker under an address-space limit (`ulimit -v`) would fail there,
as the UCI engine already would.
