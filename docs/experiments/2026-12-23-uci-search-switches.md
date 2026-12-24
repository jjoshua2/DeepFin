# 2026-12-23 · UQ · Do the fixed value scale and the in-tree repetition rule make the engine play better through UCI?

**REGISTERED, NOT launched.** One GPU cell of at most 90 minutes for issues #1582 (the value scale) and #1581 (the repetition rule).
It trains nothing and changes no setting of any run. The engine's defaults change only by [the rule](#the-rule-fixed-before-any-game).

## The question

Both faults are in the engine's search today, and both corrections are options that are off by default:

- **#1582, `QSpreadFloor`.** The search stretches the values of a node's moves to the full range before it weighs them against the
  policy. Where all moves are worth the same, rounding noise of 1e-7 then decides the move. A floor of 0.02 removes the noise only;
  a floor of 2.0 replaces the stretch by a fixed scale.
- **#1581, `RepetitionDraw`.** A position that occurred once before in the *game* counts as a proven draw. The side that is losing
  then "draws" by going back, and the side that is winning avoids harmless moves. lc0's rule (`in_tree_twofold`) counts only
  repetitions inside the search.

In the self-play loop's own search shape the fixed scale won clearly: +59.3 [+40.7, +78.2] Elo at 256 and +96.9 [+76.8, +117.7] at 100
searches ([search bench](2026-12-20-gumbel-search-bench.md)). **The engine plays another shape** and neither option was ever played in
it. The [repetition check](2026-12-01-repetition-draw-in-tree-strength-check.md) of 2026-12-01 was registered for the self-play path
and never run.

## What is played

**Net:** the SL base (sha256 `a39f900c…`), because it is the strongest net we have and the one the engine would play with. The scratch
net does not take part: its own matches set these options explicitly, so the engine's default does not reach them.

**The default seat** gets no search option at all. **A candidate's seat** gets these on top of the defaults, and nothing else:

| Candidate | Options | Why |
|---|---|---|
| **S**, the two switches | `QSpreadFloor=2.0`, `RepetitionDraw=in_tree_twofold` | what the two issues ask |
| **L**, the switches with the loop's scale | S and `CScale=1.0`, `CScaleRoot=-1`, `CVisitRoot=-1`, `QVisitExpRoot=99` | the scale at which the floor won its Elo |

**Why L is needed.** The floor divides by 2 instead of by the spread of the values, so it also makes every value count for less. The
loop's scale was made for that and the engine's was not. Logits that a value difference of 0.1 is worth against the policy, at a node
with 50 visits on its best move:

| | Today, spread 0.3 | S | L |
|---|---:|---:|---:|
| at the root | 16 | 2.4 | 5 |
| below the root | 0.8 | 0.13 | 5 |

Below the root, S hardly listens to the values at all. If S fails, that says nothing against a fixed scale; L asks that question.

**Why both switches together and no cell for each.** The default would change to what was played, so the package is what has to win.
The repetition rule alone cannot be resolved here. In 200 banked games of this net, 316 of 17,163 searched moves (1.8 %) had a way back
into an earlier position of the game; in 40 of those positions the rule changed the chosen move 4 times (64 nodes). That is one move in
about 500. A cell for one switch alone would only say which one the gain came from. It is not needed for the decision and is not
registered; if a package wins, it costs about 25 minutes more.

**Why no candidate with floor 0.02.** The condition was a real chance on the CPU, and I see none for a gain of 20 Elo, the least that
these cells show. In 60 positions from the same games, one a game, at 64 nodes:

| Against today's default | Floor 0.02 | Floor 2.0 | L's scale with floor 2.0 |
|---|---:|---:|---:|
| another move, 35 positions already decided by 3 pawns or more | 4 | 6 | 7 |
| another move, 25 open positions | 2 | 3 | 3 |
| score moved by more than 5 centipawns, all 60 | 18 | 45 | 34 |

It acts only where all moves are worth nearly the same. At the root that was so in 8 of the 60 positions, and all 8 were decided games.
These few positions show how often the settings differ, not which one plays better. If the default stays, floor 0.02 remains untested in
games.

## The cells

Matches at equal nodes. No switch costs time, so equal nodes is equal time here.

| Cell | Nodes a move | Opening pairs | Expected interval | Wall limit | Played |
|---|---:|---:|---:|---:|---|
| `64__S`, `64__L` | 64 | 500 each | about ±20 Elo | 10 min each | always |
| `256__S`, `256__L` | 256 | 400 each | about ±23 | 22 min each | only if the candidate passed at 64 |
| `2048__…` | 2,048 | 50 | about ±64 | 18 min | only for a candidate that passed at both |

- The intervals assume a spread of 0.33 a pair, as in earlier matches of one net against itself.
- **Why 2,048.** Today's scale was tuned at about 8,000 nodes, where a larger one below the root had lost 301 Elo. A real game is
  played at thousands of nodes and more. 2,048 is one full step of the engine's search (`ChunkSims`). The cell can only catch a
  large loss, and that is its job.
- **Openings:** rows of the loop's EVAL split, in the order of their sha256, each in one cell size only. S and L play the same ones.
- Six-man tablebases in every engine and for adjudication, genuine threefold, 600 plies at most, trees kept between moves,
  no noise: the engine as it is.

## The rule, fixed before any game

> The engine's default changes to a candidate if the lower end of its 95 % interval is above 0 at 64 **and** at 256 nodes, and its
> estimate at 2,048 nodes is not below −25 Elo. Of two such candidates, the one with the higher score at 256. Else nothing changes.

One command gives the verdict: `uq_read.py decide <run>/readings`, which prints one of these:

| Verdict | What follows |
|---|---|
| CHANGE THE DEFAULT TO S (or L) | a pull request with the new defaults and the cell's numbers; #1581 and #1582 are closed by it |
| THE DEFAULT STAYS | both options stay as they are, off; both issues are closed with the numbers, and #1582 says that floor 0.02 was not played |
| UNREAD, or NOT FINISHED | no statement; the reason is found first |

- **THE DEFAULT STAYS does not say that the faults do no harm**, only that correcting them this way wins less than about 20 to 40 Elo
  in games of this net against itself.
- A candidate has to pass at two node counts, so two candidates do not make a false alarm likely (below 1 in 500 for two that are worth
  nothing, if the two counts are independent).
- If the wall limit ends a cell, the pairs that were started are finished and read, from 300, 250 and 30 pairs on. Below that: UNREAD.
- The budget is 90 minutes of cells, warm-up included. If it is spent before the verdict, the run stops and says so.

## How it is played: one network process for all engines

One engine alone uses little of the card at 64 nodes, and in the first UCI matches this net took 0.32 s a move at 256 nodes. At that
pace 400 pairs would take six hours. So every engine of a match asks one network process for its evaluations.

- [`uq_net.py seat`](source/2026-12-23-uci-search-switches/uq_net.py.txt) **is the repository's engine**, started through its own
  `main`: protocol, options, search, tree and tablebase code are untouched. Only the object that would run its private copy of the net
  is replaced.
- `uq_net.py owner` holds the net and answers up to 24 searches in one pass. It is the collector's shared evaluator (#2087), with the
  plain evaluator's own forward pass.
- The harness is [`scripts/match_vs_uci.py`](../../scripts/match_vs_uci.py) with `--slots 24`, unchanged.

**What is proven on the CPU:**

- **A seat is the engine.** With a small net, 40 searches by seats and by plain engines gave the same lines, scores and moves, for the
  default and for S. A test repeats this for the default and for L.
- **An option at today's value changes nothing** (test). So the two sides differ only by the candidate's values.
- **Each switch reaches the search on this path**, with the SL base and 64 nodes:

| Position | Default | Floor 2.0 | In-tree rule | S | L |
|---|---|---|---|---|---|
| queen and rook down, may go back to an earlier position | g8f6, score 0.00 | g8f6, 0.00 | h8g7, −355 | h8g7, −355 | h8g7, −366 |
| two queens against a bare king | g1g2 | f2f5 | g1g2 | f2f5 | f2f5 |

The first line is #1581: the default believes it has a draw that it does not have. In the 40 positions with a way back, the search tree
itself also reported the rule that it ran: the right one for each setting in the 36 that built a tree.

**What is not proven, and where it stops the run.** The shared evaluator has never run on a GPU. The smoke first asks a seat and a
plain engine on the card for the same 24 searches: the same move at 21 or more and a median of at most 5 centipawns apart, or the run
stops. The two seats of a match share the process, so an error in it could not favour one side, but it could make both play badly.

**The reader** ([`uq_read.py`](source/2026-12-23-uci-search-switches/uq_read.py.txt)) gives no estimate unless: the two engine
commands are the same and the options differ by exactly the candidate's; every engine, by its process id, confirmed exactly those and
the default seat none; every move ran the full node count or has one of the known reasons not to; no engine reported an error; and the
network process served that number of engines with the registered net. The tests change each of these and see the reader refuse.

## Time on the card

| Part | Minutes |
|---|---:|
| check and smoke | 3 to 5 |
| both cells at 64 | 12 to 20 |
| a cell at 256, for each candidate that passed | 14 to 22 |
| the cell at 2,048 | 13 to 18 |

**15 to 25 minutes if both fail at 64, about 50 to 65 if one goes through, at most 90.** These are projections from the net's speed in
large batches (about 22,000 positions a second); the smoke measures the pace.

## Limits

- One net against itself. Against other engines the repetition rule may count for more: an opponent that sees the repetition for what
  it is does not help to draw.
- 64 and 256 nodes are the owner's yardstick for strength, not the engine's working point. A gain there with an unresolved cell at
  2,048 is what the rule accepts.
- Requests of several games share a forward pass, so a repeated run does not give the same games to the last move.

## Commands

The bank's `run.sh` runs the [launcher](source/2026-12-23-uci-search-switches/uq.sh.txt) with `STAGE=setup`, `smoke` and `run` from a
clean checkout of the pinned commit. **Recovery:** a stopped or failed cell is moved aside and played again from its start; cells with
a reading are kept. Nothing else in the repository or in a run is touched, so there is nothing to undo.
