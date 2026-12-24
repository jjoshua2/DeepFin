# 2026-12-23 · UQ · Do the fixed value scale and the in-tree repetition rule make the engine play better through UCI?

**VERDICT (2026-12-24): THE DEFAULT STAYS for the value scale. Neither candidate passed at 64 nodes. The repetition rule alone is NOT WORSE.**
Part 1 was played and ended the question; part 2 is not played. [Result](#result-2026-12-24).

Two parts on the GPU for issues #1582 (the value scale) and #1581 (the repetition rule). Part 1 takes 30 to
90 minutes and can end the question early. Part 2 is played only after a pass of part 1, in later gaps. **Only part 2 can change the
engine's value scale.** Nothing is trained, and no setting of any run changes. [The rule](#the-rule-fixed-before-any-game) is fixed here.

## Result, 2026-12-24

Part 1 at the registered commit, 64 nodes a move, against today's defaults:

| Seat | Pairs | Won, drawn, lost | Elo with 95 % interval | Reading |
|---|---:|---:|---:|---|
| **T**, fixed scale with today's weights | 337 | 246, 149, 279 | −17.0 [−37.7, +3.5] | not passed |
| **S**, the two switches alone | 323 | 209, 140, 297 | −47.6 [−70.6, −25.1] | not passed, clearly worse |
| **R**, the repetition rule alone | 329 | 263, 139, 256 | +3.7 [−12.1, +19.5] | not worse |

**What follows from the rule**

- **The value scale stays as it is**, and `QSpreadFloor` stays off. Neither lower end is above 0, so there is no finalist, no cell at 256 nodes
  and no final. A floor of 0.02 was not played.
- **`in_tree_twofold` becomes the engine's default** in a pull request of its own. It stands on the tests; R only had to show that nothing
  gets clearly worse. A loss of more than 12 Elo at 64 nodes is unlikely by its interval.

**The readings were checked from the raw games** with a second script that shares no code with the reader. It replayed all 1,978 games and
derived each result from the last position (rules of chess, or the six-man tables). All results, scores and intervals agree. The network
process served 48 engines in every cell, and the check on the card before the games gave the same move and score at 24 of 24 positions.
The evidence is in the [source folder](source/2026-12-23-uci-search-switches): [`decision.json`](source/2026-12-23-uci-search-switches/decision.json),
[`readings.json`](source/2026-12-23-uci-search-switches/readings.json) with the score of every pair, the
[second script](source/2026-12-23-uci-search-switches/raw_check.py.txt) and [its output](source/2026-12-23-uci-search-switches/raw_check.txt).
The raw games stay in the bank `UQ-20261223`, a folder below the external operations folder;
[`identities.json`](source/2026-12-23-uci-search-switches/identities.json) has the played commit, `7dd5711bd2bbd9dfc9268c39fe76b261cac0383b`,
and the sha256 of the net and of each cell's files.

**Why the cells have about 330 pairs instead of 500.** They ended at the registered wall limit of 12 minutes. The rule reads such a cell from
300 pairs on, and the pairs are the first ones of the schedule, each played to its end. The plan was too fast for three reasons: 8,000
network rows a second instead of 11,000 to 12,700, 102 rows a move instead of 64 (the search rounds each request up to a block of 16), and 92
plies a game instead of 82. At that pace 500 pairs take about 20 minutes. More pairs could hardly have changed the outcome:
a pass needs a lower end above 0, and the two estimates are −17 and −48.

**What the games show**

- **The fault of #1581 is real and frequent.** In the three cells the default seat, clearly losing, called its position 0.00 for one move
  102 times in 1,978 games, while its opponent's scores just before and after said 3 pawns or more. These cases lie in 65 games, and in
  100 of them the move really went back to an earlier position of the game. The seats with `in_tree_twofold` said it 3 times, and none of those moves went back.
- **It costs few points at this depth.** Only 8 of 124 draws by repetition came from a position in which one side was 3 pawns or more ahead.
- **S against T on the same openings:** T scores 0.043 ± 0.040 points a game more. Lighter values cost Elo at 64 nodes, as the record expected.

**What it does not show**

- **Not that the stretch does no harm.** T has today's weights only at nodes with 50 visits or more. In the 8 banked searches of 64 nodes no node
  below the root had more than 8. By the median spreads in those searches T weighs values there about 5 times less than today (4 to 8
  visits) and 35 times less (2 or 3 visits), so part of its loss may be that, and not the fixed scale.
- **Nothing about deep searches.** A gain of T at thousands of nodes stays possible and untested. By the rule fixed in advance it is not looked
  for now.

## The question

Both faults are in the engine's search today, and both corrections are options that are off by default:

- **#1582, `QSpreadFloor`.** The search stretches the values of a node's moves to the full range before it weighs them against the
  policy. Where all moves are worth the same, rounding noise of 1e-7 then decides the move. A floor of 2.0 replaces the stretch by a
  fixed scale.
- **#1581, `RepetitionDraw`.** A position that occurred once before in the *game* counts as a proven draw. The side that is losing
  then "draws" by going back, and the side that is winning avoids harmless moves. lc0's rule (`in_tree_twofold`) counts only
  repetitions inside the search.

In the self-play loop's own search shape the fixed scale won clearly: +59.3 [+40.7, +78.2] Elo at 256 and +96.9 [+76.8, +117.7] at 100
searches ([search bench](2026-12-20-gumbel-search-bench.md)). **The engine plays another shape**, and neither option was ever played in
it.

## What is played

**Net:** the SL base (sha256 `a39f900c…`), because it is the strongest net we have and the one the engine would play with. The scratch
net does not take part: its own matches set these options explicitly, so the engine's default does not reach them.

**The default seat** gets no search option at all. **The other seat** gets these on top of the defaults, and nothing else:

| Seat | Options | Why |
|---|---|---|
| **T**, a candidate | `QSpreadFloor=2.0`, `RepetitionDraw=in_tree_twofold`, `CScale=0.087`, `CScaleRoot=13` | the fixed scale, with the weights that the engine has today |
| **S**, a candidate | `QSpreadFloor=2.0`, `RepetitionDraw=in_tree_twofold` | the two switches as the issues ask |
| **R**, a check | `RepetitionDraw=in_tree_twofold` | does the repetition rule do harm? |

**Why T.** The floor divides by 2 instead of by the spread of the values, so it also changes how much a value counts against the policy.
How much a value should count depends on the number of nodes: 0.1 was better than today's 0.025 at 256 nodes, and 0.025 was better by
301 Elo at 8,000. A candidate that makes values lighter or heavier can therefore win or lose at 64 nodes for that reason alone. T keeps
today's weights where a search spends most of its nodes, and changes them elsewhere only because the stretch is gone.

**T's two numbers** come from the spreads that the default search really has, measured on the CPU in searches of 2,048 nodes from 5
open positions of this net's games (3,523 nodes with 2 visits or more below the roots; the root also in 8 searches of 64 nodes). The last
three columns are the logits that a value difference of 1 is worth against the policy, at the median spread:

| Visits of the node | Median spread | Today | T | S |
|---|---:|---:|---:|---:|
| root | 1.07 | 47 | 47 | 25 |
| 200 and more | 0.74 | 9.5 | 12 | 3.5 |
| 50 to 199 | 0.46 | 5.8 | 4.6 | 1.3 |
| 16 to 49 | 0.36 | 4.6 | 2.9 | 0.8 |
| 4 to 15 | 0.14 | 9.9 | 2.3 | 0.7 |
| 2 and 3 | 0.03 | 50 | 2.3 | 0.6 |

- **The spread grows with the visits**, because more bad moves have been tried. T equals today at the median spread of the nodes with 50
  visits or more, 0.58, weighted by their visits. A node reaches that spread at roughly 200 visits.
- **Above that T weighs values somewhat more than today, below it much less.** The last rows are the fault itself: with 2 or 3 visits, 47 %
  of the nodes have a spread below 0.02, and today the stretch gives such a difference its full weight.
- Between the 5 positions the median spread at such nodes runs from 0.27 to 0.84, so 0.087 could as well be 0.06 or 0.18. It is a
  reasonable value, not a tuned one.
- **S makes values lighter everywhere**, which few nodes punish. If S fails, that says little about real games.
- **The loop's own scale is not a candidate.** Its weight at the root grows with the visits: 2,025 per unit of value at 4,000 visits,
  against 59 today. A root like that made deeper search worse at 32,000 nodes.
- **A floor of 0.02 is not a candidate.** It removes the noise and leaves the rest of the stretch. In 60 positions of this net's games,
  at 64 nodes, it changed the move in 6 (floor 2.0 in 9), and in 2 of the 25 that were not yet decided. I see no gain of 20 Elo in that,
  the least that these cells show. It stays untested in games.

**The repetition rule is a question of correctness.** In chess a position is drawn at its third occurrence. The default calls the second
one a proven draw, although the opponent is free to play on. The tests in `tests/test_repetition_draw_rule.py` show this against the
rules of chess, show that `in_tree_twofold` does not do it, and show that a real threefold is a draw under both. (Counting a repetition
*inside* the search as a draw at once is a shortcut that remains, as in lc0.) No match has to prove a gain, and none of this size could:
in 200 banked games of this net 316 of 17,163 searched moves (1.8 %) had a way back into an earlier position, and in 40 of those
positions the rule changed the move 4 times, so about one move in 500. **R only checks that nothing gets worse.**

## The cells

Matches at equal nodes. No option costs time, so equal nodes is equal time here.

| Part | Cell | Nodes a move | Opening pairs | Expected interval | Wall limit | Played |
|---|---|---:|---:|---:|---:|---|
| 1 | `64__T`, `64__S`, `64__R` | 64 | 500 each | about ±20 Elo | 12 min | always |
| 1 | `256__T`, `256__S` | 256 | 400 each | about ±23 | 30 min | only if the candidate passed at 64 |
| 2 | `final1`, `final2`, `final3` | 8,192 | 24 each | about ±55 together | 60 min | only for the finalist, each in any gap |

- The intervals assume a spread of 0.33 a pair, as in earlier matches of one net against itself.
- **Why 8,192.** A real game is played with thousands of nodes a move and more, and the best weight of a value changes on the way there.
- **Openings:** rows of the loop's EVAL split, in the order of their sha256, each in one cell size only. All seats play the same ones.
- Six-man tablebases in every engine and for adjudication, genuine threefold, 600 plies at most, trees kept between moves,
  no noise: the engine as it is.

## The rule, fixed before any game

> **Part 1.** A candidate passes if the lower end of its 95 % interval is above 0 at 64 **and** at 256 nodes. Of two that pass, the one with
> the higher score at 256 is the finalist. If none passes, the default stays.
>
> **Part 2.** The engine's default changes to the finalist if its score over all three parts of the final is above one half. Else it stays.

`uq_read.py decide <run>/readings` prints the verdict:

| Verdict | What follows |
|---|---|
| THE DEFAULT STAYS | the value scale stays as it is; #1582 is closed with the numbers and with the note that floor 0.02 was not played |
| FINALIST T (or S): PLAY THE FINAL | part 2; nothing changes yet |
| CHANGE THE DEFAULT TO T (or S) | a pull request with the new defaults and the numbers closes #1582 |
| UNREAD, or NOT FINISHED | no statement; the reason is found first |

**The repetition rule has its own line, `repetition_rule_alone`.** WORSE means that the upper end of R's interval is below 0: then #1581 stays
open and this default does not change on its own. (T and S contain the rule. One that wins the final is adopted as it was played, also
then, because more and deeper games speak for the whole.) NOT WORSE means only that no loss of more than about 40 Elo at 64 nodes is hidden. Then a pull request of its
own makes `in_tree_twofold` the engine's default. It stands on the tests, not on this match.

**If a cell is UNREAD:** a candidate with an UNREAD cell has not passed, the other one is still played, and the verdict is UNREAD until the
cell has been played again. Once the reason is found, the same start command moves it aside and plays it again. An UNREAD cell shows no
score, so nobody can repeat a cell because of its result.

**What the outcome can show:**

- **THE DEFAULT STAYS is the likely end**, also if T is better. A true gain of 20 Elo passes each cell of part 1 about half the time,
  so both about once in five. It does not say that the fault does no harm, only that correcting it this way wins less than about 20 to 40
  Elo in games of this net against itself.
- **The final only guards against a loss in deep searches.** A finalist that is truly 25 Elo worse there still passes about once in six,
  one that is 50 worse about once in 30. After two clear passes I accept that.
- A candidate that is worth nothing passes both cells of part 1 less than once in 1,000 times.

## How it is played: one network process for all engines

One engine alone uses little of the card at 64 nodes, and in the first UCI matches this net took 0.32 s a move at 256 nodes. At that
pace 400 pairs would take six hours. So every engine of a match asks one network process for its evaluations.

- [`uq_net.py seat`](source/2026-12-23-uci-search-switches/uq_net.py.txt) **is the repository's engine**, started through its own
  `main`: protocol, options, search, tree and tablebase code are untouched. Only the object that would run its private copy of the net
  is replaced.
- `uq_net.py owner` holds the net and answers up to 24 searches in one pass. It is the collector's shared evaluator (#2087), with the
  plain evaluator's own forward pass.
- The harness is [`scripts/match_vs_uci.py`](../../scripts/match_vs_uci.py), unchanged, with `--slots 24` (12 in the final).

**What is proven on the CPU:**

- **A seat is the engine.** With a small net, 40 searches by seats and by plain engines gave the same lines, scores and moves, for the
  default and for S. A test repeats this for the default and for T.
- **An option at today's value changes nothing** (test). So the two sides differ only by the values in the table above.
- **Each switch reaches the search on this path**, with the SL base and 64 nodes:

| Position | Default | Floor 2.0 | In-tree rule | S | T |
|---|---|---|---|---|---|
| queen and rook down, may go back to an earlier position | g8f6, score 0.00 | g8f6, 0.00 | h8g7, −355 | h8g7, −355 | h8g7, −358 |
| two queens against a bare king | g1g2 | f2f5 | g1g2 | f2f5 | f2f5 |

  The first line is #1581: the default believes it has a draw that it does not have. In the 40 positions with a way back, the search tree
  itself also reported the rule that it ran: the right one for each setting in the 36 that built a tree.

**What is not proven, and where it stops the run.** The shared evaluator has never run on a GPU. The smoke first asks a seat and a
plain engine on the card for the same 24 searches: the same move at 21 or more and a median of at most 5 centipawns apart, or the run
stops. The two seats of a match share the process, so an error in it could not favour one side, but it could make both play badly.

**The reader** ([`uq_read.py`](source/2026-12-23-uci-search-switches/uq_read.py.txt)) gives no estimate unless: the two engine
commands are the same and the options differ by exactly the seat's; every engine, by its process id, confirmed exactly those and
the default seat none; every move ran the full node count or has one of the known reasons not to; no engine reported an error; and the
network process served that number of engines with the registered net. The tests change each of these and see the reader refuse, and
they hold the score and its interval to known numbers.

## Time on the card

The most that was measured for this net is 12,700 positions a second. I plan with 11,000 to 12,700 and 82 plies a game.

| Part | Network rows | Minutes |
|---|---:|---:|
| 1: check and smoke | | 3 to 5 |
| 1: a cell at 64 nodes (three) | 5.2 million | 7 to 9 each |
| 1: a cell at 256 nodes, for each candidate that passed | 16.8 million | 22 to 26 each |
| 2: a part of the final (three) | 32 million | 46 to 57 each |

- **Part 1: about 30 minutes if both candidates fail at 64, about 55 to 60 if one goes on, about 80 to 90 if both do.** One start plays cells
  for at most 85 minutes after the smoke, and starts a cell only if its whole wall limit is left of that. At the lower speed the second
  candidate's cell at 256 nodes then waits for the next gap.
- **Part 2: 2.3 to 2.9 hours in all, in up to three gaps of an hour.**
- If the wall limit ends a cell, the pairs that were started are finished and read, from 300, 250 and 18 pairs on. Below that: UNREAD.

## Limits

- One net against itself. Against other engines the repetition rule may count for more: an opponent that sees the repetition for what
  it is does not help to draw.
- 64 and 256 nodes are the owner's yardstick for strength, not the engine's working point. That is why they cannot change the default.
- Requests of several games share a forward pass, so a repeated run does not give the same games to the last move.

## Commands

The bank's `run.sh` runs the [launcher](source/2026-12-23-uci-search-switches/uq.sh.txt) from a clean checkout of the pinned commit, with
`STAGE=setup`, `smoke` and `run` for part 1 and `STAGE=final` for part 2. **Recovery:** a stopped or failed cell is moved aside and played
again from its start; cells with a reading are kept. Nothing else in the repository or in a run is touched, so there is nothing to undo.
