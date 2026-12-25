# 2026-12-24 · E0 · Do we learn as much from a game as Lc0's small run of 2018 did?

**MORE FROM A GAME (2026-12-25): with 64 searches our net A-615 (2.36M games) is 201 Elo [165, 238] ahead of T35's net after 2.35M games and 69 [39, 98] behind its net after 10.0M. By the registered straight line T35 needed 2.9 times our games for our strength [2.5, 3.4].**

- **The factor is rather too high.** Counted with T35's published ratings, or through Stockfish, it is 1.7 to 2.4. Every way gives more than 1.
- **The published small net leads ours by 252 [213, 291]: CARD USE.** With each net's prior at its own best temperature it leads by 159 [127, 191], and that word is LEVEL AT EQUAL WORK. So this answer depends on how sharp the priors are.
- **No claim is made from this block.** The rule asks for that when the third wave gives another word, and for the published net it does.

Ten cells of 400 games, played in 35 minutes of a gap of the long line in the night to 2026-12-25. None failed, none was played twice. Nothing was trained.

## Verdict

Read by [the rule](#the-rule-fixed-before-any-game), which was not changed after the start.

| A-615 against | Score | Lead, priors as trained (decides) | Score | Lead, each prior at its own temperature |
|---|---:|---:|---:|---:|
| T35's net 35162, 2.35M games | 0.761 | **+201 [165, 238]** | 0.755 | +196 [160, 231] |
| T35's net 35631, 10.0M games | 0.403 | **−69 [−98, −39]** | 0.433 | −47 [−76, −18] |
| Published net 896 | 0.190 | **−252 [−291, −213]** | 0.286 | −159 [−191, −127] |
| **What a game teaches** | | **MORE FROM A GAME,** `clear` | | the same word, `clear` |
| T35's games over ours, F | | **2.9 [2.5, 3.4]** | | 3.2 [2.7, 3.8] |
| **The published net** | | **CARD USE** | | LEVEL AT EQUAL WORK |

- **Counted a second time from the moves,** by a program that uses neither our player nor the decision file. It played all 4,000 games through again. Every game ends where the rules or the tablebases end it, and with that result. The leads are the same. Intervals from openings drawn again differ by at most 4 Elo.
- **The first lead is far above the expected 0 to +80.** The second lies inside the expected −80 to +20.
- **The two T35 nets come out in the right order,** 270 Elo apart in their games against us and 206 in those against Stockfish. Their published ratings are 197 apart.
- **On the card every net read as its reference:** no prior was off by more than 0.0008 and no value by more than 0.0001, with the same first move in 164 of 164 positions, in all ten cells.

### How far to trust the factor

| Leads from | T35's strength between its two nets | F |
|---|---|---:|
| **the direct games (registered)** | **straight line** | **2.9** |
| the direct games | its published ratings: 1,987, 2,137 and 2,184 after 2.35M, 5.0M and 10.0M games | 2.1 |
| the direct games at own temperatures | straight line / published ratings | 3.2 / 2.4 |
| the games against Stockfish | straight line / published ratings | 2.2 / 1.7 |

- **All these ways lie between 1.7 and 3.2.** The registration already said that the true F is rather lower, because T35 gained faster at first.
- **The interval [2.5, 3.4] holds the games only,** not the choice between these ways, nor the luck of one net a side.

### Two readings of the lead over net 35162

**The direct games say +201, the games against Stockfish +115 [69, 161].** They differ by 86 [28, 145], more than both errors allow. For the other two nets both agree: 23 and 22 apart.

- **The word does not depend on it.** Through Stockfish we are also ahead of the first net and behind the second (−91 [−132, −50]).
- **All three differences favour us in the direct games.** That is not three signs: the same cell of ours against Stockfish stands in each.
- **It is not one common stretch.** Direct games between our own nets have read 1.4 to 2 times those against Stockfish. Here it is 1.75 for this net, but 0.75 and 0.92 for the others.
- **Which one is right is not known.** The rule takes the direct one.

### The common exploration constant does not act alike on every net

This is the reviewer's note on #2204, taken further in the review of this verdict. **"Nothing was adjusted, because nothing needed it" ([below](#is-it-fair-to-every-net)) is too strong.** The stored positions hold two signs that T35's nets explore more than ours under the same constant of 1.25:

| What the constant acts like, where ours has 1.25 | Net 35162 | Net 35631 |
|---|---:|---:|
| By the spread of the net's values: 0.150 and 0.177, ours 0.178. The registration names this sign | 1.49 | 1.26 |
| By what one unit of its value difference is worth among Stockfish's best moves: 0.73 [0.66, 0.79] and 0.65 [0.60, 0.70], ours 0.57 [0.50, 0.63] | 1.60 | 1.43 |

(Ours was measured with A-614.) So both signs hold for net 35162, and only the second for net 35631.

**Which side this helps, and by how much, is unknown.** The third wave does not test it, because it changes only the priors. By the rule the point decides the word, and `clear` goes by the end of the interval. So this is what the constant would have to be worth:

| If the constant | `clear` is lost at | The word changes at | It is then |
|---|---:|---:|---|
| helps us against net 35162 | 165 Elo | 201 Elo | LESS FROM A GAME |
| costs us strength against net 35631 | 39 Elo | 69 Elo | FOUR TIMES AS MUCH FROM A GAME |

The second change is the nearer one. The factor moves with less than either.

### The published net

- **93 Elo of its lead [47, 141] go away** when each net plays at its own temperature. Ours is much too sure of its prior at 1 (its own is 1.65).
- **For our plans both words say the same.** CARD USE: speed comes first, and its recipe is not copied. LEVEL AT EQUAL WORK: the question is closed. MORE FROM A ROW would have made its recipe a candidate. It began at 345, and the interval ends at 291.

### A game is one of several measures of work

**"As many games" is not "as much work".** The other measures point in different directions:

| | Ours | T35 |
|---|---|---|
| Searches a move in self-play | 100 on a quarter of the moves, 16 on the others | 800, by Lc0's documentation |
| Plies that become training rows | that quarter | all |
| Cost of one evaluation, multiply-adds | 354M | 202M |
| Searches for the same cost in play | 64 | 112 |
| Hours of a card | known | unknown |

- **By searches and by rows we needed far less still.** That follows from the recipes and was not tested here.
- **Our net is the larger one,** and a larger net can take more from the same games. So the factor belongs to net and recipe together.
- **For a card second our lead is smaller than +201,** because an evaluation of ours costs more.

### What it does not show

- **Strength in general.** 64 searches, one search rule, one net a side. A claim of strength needs 100 and 256.
- **A new state of the art.** T35 was a small run of 2018 and not the best of its time. The one net of today in this block beats ours clearly.
- **That our recipe is better than Lc0's of today,** or that it uses a card hour better.
- **Which part of our recipe or net does it.**

### What follows

- **The plans stay as they are.** The word asks for no change, and it starts and stops nothing.
- **No text of ours uses the factor as a claim.** The rule says "No claim is then made from this block" when the third wave gives another word. It does not say whether that also holds when only the published net's word changes. This record takes it strictly, and so does the tool: its `same_words` compares both words and is false.
- **Where the result is mentioned,** the text calls it a reading of one block and says that no claim is made from it.

**Evidence:** [`readings.json`](source/2026-12-24-early-lc0-nets/readings.json) holds the points of every opening, the decision file and the digests of the ten sealed cells, and the tests apply the registered rule to it again. The second program is [`recount.py.txt`](source/2026-12-24-early-lc0-nets/recount.py.txt), its output [`recount.out.txt`](source/2026-12-24-early-lc0-nets/recount.out.txt).
`early_nets.py check` recounts the decision file too. The bank is `LC0-EARLY-20261224`.

## Corrected on 2026-12-25: the scale of the neutral positions

**The word, the factor F and the four temperatures do not depend on this.** The word and F come from the points of the games, the temperatures from how much weight a prior gives to Stockfish's best move. They use no scale at all. Two statements of the registration used a wrong scale for Stockfish's judgement of the 1,277 neutral positions.
The old text stands below as it was, each time with a note beside it.

**What was wrong.** The factor 1.552 belongs to a value made from centipawns (0.00368 for each centipawn). It turns that value into the expected result of our own games. Here it was applied to Stockfish's own win-draw-loss number, which is much steeper already.
So 73% of these positions counted as decided (an expected score beyond 0.035 or 0.965), where 39% are by HT's table and 22% by one line.

**Two right scales, and they do not agree everywhere.** Both start from centipawns. The first is [run HT's table by the number of men](2026-12-23-taught-mistakes.md#the-scale-of-the-values), which the positions of our own games had from the start. The rows called "corrected" use it.
The second is one line for every number of men, 0.00571 a centipawn. The table was fitted to the results of our own games, and these positions come from Stockfish's games. So here the table is a choice, not a measurement.

| Our net's value is as good as T35's after so many games (we had 2.36M) | Neutral positions on the wrong scale | on HT's table | on one line |
|---|---|---|---|
| neutral positions | 0.8M [0.4, 1.5] | 1.4M [0.7, 2.6] | 1.2M [0.6, 2.1] |
| positions of our own games | 2.7M [1.9, 3.9] | unchanged | unchanged |
| both, 3,544 positions | 1.6M [1.1, 2.2] | 2.3M [1.7, 3.2] | 2.2M [1.7, 3.1] |

- **The neutral positions alone leave open whether our value lags behind T35's at equal games.** On HT's table our 2.36M games lie inside the interval, near its upper end. On one line they lie outside it. Our error there is larger than T35's at equal games by 9% [-1, 19] on the table and by 11% [2, 21] on one line.
- **Over all 3,544 positions the two are level, on either scale.** On the wrong scale that did look like a lag. (The positions of our own games are not in this repository.)
- **The intervals hold the choice of the positions only,** not the choice of the scale.
- **Our first moves still stand far ahead of our value on T35's scale:** 7.6M games [4.6, 13.6]. There the loss of a move is measured in Stockfish's own win-draw-loss number, without the factor. On HT's table it is 10.0M [6.3, 17.3]. The published net shows the same lead, so this says more about the yardstick than about us.

| Stockfish's expected result per unit of the net's value | A-615 | 35162 | 35631 | 896 |
|---|---:|---:|---:|---:|
| positions of our games, unchanged | 0.96 | 1.04 | 0.93 | 0.88 |
| neutral book positions, as registered | 1.11 | 1.16 | 1.09 | 1.07 |
| neutral book positions, corrected | 1.00 | 1.04 | 0.96 | 0.94 |
| neutral random starts, as registered | 1.08 | 1.14 | 1.08 | 1.06 |
| neutral random starts, corrected | 0.97 | 1.01 | 0.94 | 0.93 |

- **"In each row of scales the four nets lie within 10% of their mean" still holds,** so the reason for adjusting nothing stands. On HT's table the neutral rows also come near the row of our own games. On one line they do too (0.87 to 0.97), so this does not prove the table.
- **Not touched:** the spread and the worth of a unit among Stockfish's five best moves. They were made from centipawns, and HT's table moves them by 0.02 at most.

[`neutral-positions.csv`](source/2026-12-24-early-lc0-nets/neutral-positions.csv) holds Stockfish's centipawns and win-draw-loss number for each neutral position with eight nets' values. The tests make both tables' neutral rows from it, on the wrong scale, on HT's table and on one line. The intervals come from whole games drawn again and are not repeated there.

## The registration

*From here on the text is the registration, as it was before the start.*

One block of about 25 minutes on the card, in a gap of the long line. The coordinator starts it. It trains nothing and changes nothing on the line.

**The problem.** Our line needs far fewer network evaluations than any published chess run of its strength. Whether it also needs fewer *games* is open. On fixed positions our newest net chooses first moves as well as Lc0's run T35 did after 7.6M games
(4.6M to 13.6M), but its value is only as good as T35's after 0.8M to 2.7M. We had 2.36M. A search lives on the value, and **no game has ever joined one of our nets to an Lc0 net.** This block plays those games.

*Note of 2026-12-25: the 0.8M rests on a wrong scale. HT's table gives 1.4M [0.7, 2.6] and one line 1.2M [0.6, 2.1], so the neutral positions alone leave a lag open; over all positions our value is level with T35's. The 7.6M are measured in Stockfish's own win-draw-loss number ([correction](#corrected-on-2026-12-25-the-scale-of-the-neutral-positions)).*

## Question and hypotheses

**With 64 searches a move and the same search for both sides, is our net A-615 (2.36M games) stronger than T35's net after 2.35M games, and than T35's net after 10.0M?**

- **Expected:** 0 to +80 Elo against the first, −80 to +20 against the second.
- **Alternative:** we are behind the first. Then our line saves searches, but a game teaches it less.

T35 is the right yardstick: a run from random weights, 10 blocks of 128 channels (7.3M parameters, 202M multiply-adds against our 354M), all plies as training rows, and 800 searches a move by Lc0's documentation of 2018.

**A second question in the same block:** how far is the published small net of arXiv 2609.37447 (net 896, 11.9M parameters) ahead of ours with search? Without search it leads by 173 [143, 206] in 484 games. With 64 searches about 230 was inferred, with 130 to 400 as the range.

## The cells

Every cell is 200 openings with both colours, 400 games.

| Wave | Cells (played at the same time) | Decides |
|---|---|---|
| 1 | A-615 against T35's net 35162, against T35's net 35631, against the published net 896 | **the words** |
| 2 | each of the four nets against Stockfish at 1,024 nodes, the panels' opponent | nothing: do leads against Stockfish agree with the direct ones? |
| 3 | wave 1 again, with each net's prior at its own best temperature | nothing: do the words depend on how sharp a prior is? |

- **Why A-615:** it is the newest net of the line's sealed first link, and it has 0.4% more games than net 35162. A newer one would blur "equal games". Today's studies of fixed positions used it too.
- **Openings:** rows 1,600 to 1,799 of VP's book. No panel has played them, so they chose none of our nets.

### The search

Plain PUCT with **one leaf at a time in each tree** (`chess_anti_engine/eval/serial_puct.py`): 64 evaluations a move with the root's own, a cold tree at every move, Q + 1.2533 · P · √N / (1 + n), an unvisited move counts as its parent's mean minus 0.2, the most visited
move is played, no noise. Tablebases inside the search and at the end of the game, threefold and fifty moves, the same for both.

- **It is not our panels' search.** That one was made for our net: Gumbel, with a value scale fitted to it. In this one nobody is at home but the published net, whose own ladder uses these constants.
- **It favours no side by its batching.** Batches go across games, never inside a tree.

### Is it fair to every net?

**Value scale: nothing was adjusted, because nothing needed it.** Every net gives the expected result, P(win) − P(loss), in [−1, 1], and was trained on game results (the published net with up to 10% of its search value mixed in). T35's nets give that one number, the others win, draw and loss. On 3,544 stored positions with Stockfish's judgement:

| | A-615 | 35162 | 35631 | 896 |
|---|---:|---:|---:|---:|
| Stockfish's expected result per unit of the net's value, positions of our games | 0.96 | 1.04 | 0.93 | 0.88 |
| the same, neutral book positions | 1.11 | 1.16 | 1.09 | 1.07 |
| the same, neutral random starts | 1.08 | 1.14 | 1.08 | 1.06 |
| Spread of the net's values between Stockfish's five best moves | 0.178 | 0.150 | 0.177 | 0.180 |
| Temperature at which the prior fits Stockfish's move best | 1.65 | 1.15 | 1.10 | 0.90 |

(The spread in the first column is A-614's.)

*Note of 2026-12-25: the two neutral rows rest on a wrong scale. HT's table gives 1.00, 1.04, 0.96, 0.94 and 0.97, 1.01, 0.94, 0.93 ([correction](#corrected-on-2026-12-25-the-scale-of-the-neutral-positions)). What follows from the table holds.*

- **In each row of scales the four nets lie within 10% of their mean.** A value that is too small by a factor acts like an exploration constant that is too large by it. The widest gap, net 35162's spread, is worth a constant of 1.5 instead of 1.25 for that net.
- **The priors do differ.** Ours is much too sure of itself, the published net's a little too modest. At temperature 1 for all, which is how the nets were trained, that is part of what a net has learned. Wave 3 gives every net its own best temperature by one and the same rule.
- **Equal searches are not equal cost.** For the cost of our 64 searches T35's nets could make 112. So "level" here is less than level for a card second.

## Is every net read correctly?

Proven on the processor on 164 positions with their real history, chosen so that every hard case occurs at least ten times: promotions of both colours (40) and with capture, castling to either side for either colour, castling rights that cannot be used now, a rook or queen that
moves from the king's square like a castling king, pieces that go to the last rank from the seventh, en passant, positions that occurred before, the fifty-move clock above 40, nine men or fewer.

| Net | Compared with | Largest difference of a prior | of a value | Same first move |
|---|---|---:|---:|---:|
| 35162 | Lc0's own program, version 0.32.1 | 0.0007 | 0.0001 | 164 of 164 |
| 35631 | the same | 0.0007 | 0.0001 | 164 of 164 |
| 896 | ONNX Runtime on the published file, planes and move numbers by a port written apart from this one | under 0.00001 | under 0.00001 | 164 of 164 |
| A-615 | our loader through python-chess boards | under 0.00001 | under 0.00001 | 164 of 164 |

- **The sign of the value:** the four nets' values correlate at 0.92 to 0.95 where White is to move and at 0.90 to 0.98 where Black is.
- **The search:** in tests every tree equals a plain search written from the formula, and with net 35162 it gave the same visits and moves as the older player in 14 of 14 positions.
- **On the card:** each process repeats the comparison on the device before its first game and refuses above 0.003.

## Deciding yardstick

**Our two leads over T35's nets,** in Elo from the mean score, with openings as the independent unit. Expected error: ±28 near level, ±35 for the published net's lead (from the scatter of the 484 games without search). Command:

```bash
python scripts/early_nets.py decide --inputs I --out O     # writes O/decision.json
python scripts/early_nets.py check  --inputs I --out O     # recounts it
```

### The rule, fixed before any game

| Word | When | What it means | What it changes |
|---|---|---|---|
| **LESS FROM A GAME** | no lead over 35162 | At equal games Lc0's small run was at least as strong. We save searches only | No text of ours claims more than fewer searches. Of the arms that wait, those on what a game teaches the value (value rows from the fast plies, a value for each move) go before those on speed |
| **MORE FROM A GAME** | a lead over 35162, none over 35631 | T35 needed F times our games for our strength; F lies between 1.0 and 4.2 and is in the decision file | The plans stay as they are. The claim is F, with its range |
| **FOUR TIMES AS MUCH FROM A GAME** | a lead over 35631 | Four times fewer games and about 140 times fewer evaluations than Lc0's small run, with search | The claim may be made in these words. The value's lag on fixed positions does not cost games at 64 searches, and arms made for it lose their priority |
| **UNREAD** | a cell of wave 1 is missing, a side won every game against one of the T35 nets, or the older T35 net comes out as the stronger one (their published ratings lie 197 apart, so something is wrong then) | – | nothing |

- **The point decides, `clear` says how firmly:** true if the 95% intervals of the leads that made the word exclude zero. If it is false, the verdict names the neighbouring word too.
- **F** is a straight line in the logarithm of games between the two nets. T35 gained faster at first (three quarters of the way by 5M games, by its published ratings), so the true F is rather lower. The interval in the file moves both leads to the same end.
- **If wave 3 gives another word,** the verdict gives both and says that the answer depends on the sharpness of the priors. No claim is then made from this block.

**The published net's lead** is read by itself, by zones that were fixed before, from its strength at equal work on its own ladder. If a side wins every game there, only this second word is UNREAD:

| Word | Its lead | What it changes |
|---|---:|---|
| **LEVEL AT EQUAL WORK** | under 180 | At equal card work we are level or ahead. The question is closed |
| **CARD USE** | 180 to 345 | Its better use of the card explains the lead. Speed comes first, its recipe is not copied |
| **MORE FROM A ROW** | over 345 | It also learns more from a training row. Its differences in recipe (every ply a row, value weight 1, long window) become candidates |

**No word launches anything.** An arm needs its own record.

### Reported, deciding nothing

- **Leads through Stockfish** beside the direct ones. Direct games between our own nets have read 1.4 to 2 times what games against Stockfish read. If a lead here differs by more than both errors allow, the verdict says so.
- Our four scores against 1,024 nodes place this search beside the panels' one, roughly: another search, other openings.

## What it does not show

- **Strength in general.** 64 searches, one search rule, one net a side. A claim of strength needs 100 and 256.
- **Efficiency for a card hour.** T35 ran on volunteers' machines; its hours are unknown.
- **That our recipe is better than Lc0's of today.** T35 is eight years old, had a high learning rate at 2.35M games and stopped at 17.8M.

## Registered values

They stand in `scripts/early_nets.py`; a test compares them with this block.

| value | registered |
|---|---|
| `OPENINGS` | `[1600, 200]` |
| `SEARCHES` | `64` |
| `C` | `1.2533` |
| `FPU` | `0.2` |
| `OWN_TEMPERATURE` | `{"A-615": 1.65, "35162": 1.15, "35631": 1.1, "published-896": 0.9}` |
| `RUNG` | `"n1024"` |
| `MAX_PLIES` | `600` |
| `AGREE` | `0.003` |
| `GAMES` | `{"A-615": 2361600, "35162": 2352568, "35631": 10007270}` |
| `PUBLISHED_ZONES` | `[180.0, 345.0]` |
| `CAP_MIB` | `1536` |
| `NEED_MIB` | `10240` |

| File | sha256 |
|---|---|
| A-615 | `32802daae0c8ff722f05219af750d3bc72f13a890b3731940cf0314772e5953a` |
| T35, net 35162, as downloaded (its name in Lc0's list is the digest of the unpacked file, `a5a1a1bf…`) | `1baf1af6279e3aa793e6edbcf1bc299ecc7caf99f0ea40bfa46d6b005ba6afa2` |
| T35, net 35631, as downloaded (`d5e0084e…`) | `beafd5d7b3f3cfe3efa476c0412428cc331f86771e86e3611d7f742e871be265` |
| Published net 896, ONNX file | `5c26b42bc7adf33ef20b6d5e6507d8bf01e023b7b2fbbfd53caa0fcc57e6ab91` |
| Openings, `openings_vp/vp_2400.jsonl` | `e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c` |

The nets are not in the repository.

## Launch and stop

- **The bank is `LC0-EARLY-20261224`,** sealed and on HOLD. Its launch script needs the long line's hold (`LM-HOLD`) and refuses without it.
- **Time:** 19 to 30 minutes, calculated from the processor's part (about 0.1 ms an evaluation, 20M to 26M evaluations in three to four processes). **The forward passes on the card were never timed.** No wave starts after 28 minutes, so the card is free after about 40. If the time ends the block, waves 2 and 3 are what is missing.
- **A stop loses the wave in progress.** The same launch goes on from there; sealed cells are kept, broken ones are set aside and played whole again.
- **The gate** is asked before every wave. Another job of the owner may stay on the card: it changes the time and not the moves. PyTorch may take 1,536 MiB in each of at most four processes, and a cell that wants more fails.
- **What is kept:** all moves, both sides' value of every position, the comparison of the nets on the device, times. Sealing plays every game through again under the same rules.

**Recovery:** nothing to recover. The block reads copies and writes only into its own folder. A wrong result is removed by a dated note here.

## Confounds

- **One net a side.** Neighbouring nets of our line lie about 10 Elo (one standard deviation) around their mean; for T35's nets nothing is known. The intervals hold the games only.
- **The constants are the published net's.** Neither T35's nor our net was trained with them.
- **Our net's value is about 0.034 too high for the side to move,** the published net's 0.021 too low. It stays, as part of the net.
- **Seen before the registration:** fixed positions, and games of A-615 against net 896 without search and with 16 searches. No game against an Lc0 net.
