# 2026-12-17 · Can selfplay read its opening books without parsing PGN, and get the same openings?

**Identity check, no training compute. Result: IDENTICAL on the test book (prefixes, weights, order and seeded
samples for every `max_plies` up to the cap and eight `max_games` settings). The production books are not converted
yet; that is a separate, owner-run step with its own built-in check.**

## Question

Selfplay workers and arenas load PGN opening books (`.pgn`, `.pgn.zip`) with python-chess's PGN parser
(`_load_pgn_opening_sequences` in `chess_anti_engine/selfplay/opening.py`), which aggregates each game's first
`max_plies` moves into weighted prefixes and samples one with `rng.choice(p=weights)`. Can a book converted offline to
plain text give the same prefixes, the same weights in the same order, and so the same sampled openings for a fixed
seed, while the runtime reads it without PGN parsing?

## Change

- `scripts/convert_opening_book.py SOURCE OUT.openings.txt[.gz] --max-plies-cap N [--verify MAX_PLIES:MAX_GAMES ...]`
  reads the PGN book exactly as the loader does (same members, decoding and game order) and writes one line per
  game: the root (`start` or a FEN), the mainline's UCI moves up to the cap, a `null` flag when a null move cuts the
  mainline inside the cap, or `skip` for a game the loader skips (parse errors, Chess960 or other variants, an invalid
  FEN root). A header records the source name and SHA-256, the python-chess version, the cap and the game count.
  The book is then loaded both ways at the cap over every game and at every `--verify` setting; the output is
  written only if they agree. Whether a game is skipped and its root come from the loader's own `pgn_prefix`; a gzip
  output carries no time or name, so the same book converts to the same bytes.
- `_load_text_opening_sequences` reads that file (plain or gzip) without python-chess's parser and returns what the
  PGN loader would for any `max_plies` up to the cap and any `max_games`; it refuses a larger `max_plies`, and a file
  with fewer games than its header says when it reads to the end. `_sample_book` and `warm_opening_book_cache`
  dispatch on the `.openings.txt` / `.openings.txt.gz` suffix; PGN and Polyglot books are unchanged.

The sampled board is still a python-chess `Board` (selfplay plays on one), so this removes PGN parsing from the
worker, not python-chess. Polyglot `.bin` books, which no production config uses, still read through python-chess,
and `simple_rl/openings.py` (offline) still reads PGN books itself.

## Method and result

`tests/test_opening_book_text.py` converts a two-member zipped book with repeated games, shared prefixes, a FEN root,
a FEN root equal to the start position, an illegal move, a Chess960 game, null moves at plies 3 and 11 (inside a cap
of 12) and at ply 13 (past it), a one-move game, an empty game, comments, variations and non-ASCII text. Result:

- The text loader equals the PGN loader for every `max_plies` from −1 to 12 and `max_games` 0, 1, 3, 7, 9, 12, 14
  and 200,000, for both the plain and the gzip file.
- 300 seeded draws through `sample_starting_board` (book 1 and book 2, two settings) give the same source labels,
  FENs and move stacks from either book.
- The converter refuses to write when the two loaders disagree (tested by corrupting its lines), refuses an existing
  output, a wrong suffix and a `--verify` above the cap, and writes the same gzip bytes twice. Ignoring the `null`
  flag in the loader fails the tests.
- An independent review fuzzed 450 random books (plain and zipped, several members, CRLF, BOM, invalid UTF-8,
  comments, variations, NAGs, FEN, SetUp and Variant headers, four null-move spellings, illegal moves) with caps 0 to
  40, every `max_plies` from −2 to the cap and `max_games` from −5 to 1,000, comparing loader output and seeded
  samples: no difference.

On a synthetic 20,000-game book (cap 16), loading took 4.6 s from PGN and 0.04 s from the gzip text, with identical
output; the text file was 331 KB against the zip's 404 KB.

## Adopting it

Not live: nothing points at a converted book. To adopt, on the host that has the books:

```bash
python scripts/convert_opening_book.py <book>.pgn.zip <book>.openings.txt.gz --max-plies-cap 16 \
    --verify 4:200000 --verify 16:200000
```

for each production book (2-move book: `opening_book_max_plies` 4; 8-move book: 16; arenas use 4), then point
`opening_book_path` / `opening_book_path_2` at the outputs. These paths are fixed at launch (the server serves the
launch-time book), so the switch takes a server and trial restart. Workers must run a revision with this loader
first: an older worker refuses the new suffix as an unknown format. The worker cache keys books by SHA-256, so the new
file downloads once. A converted book serves `max_plies` only up to its cap: raising any book or arena
`max_plies` (or `arena_standard --opening-plies`) above 16 later makes every draw from it refuse, until the book is
converted again with a higher cap.
