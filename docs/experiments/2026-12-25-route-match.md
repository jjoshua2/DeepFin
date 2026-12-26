# 2026-12-25 · RM · Does a net raised on stored games come near the long line's own net?

**LONGER (2026-12-26): `ours_1` is 188.5 direct Elo [163.6, 213.5] weaker than the line's own net.** The road stays open, but a final on it needs 600 stored generations, not 400. [Verdict](#verdict).

One match of about 25 minutes on the card, in a gap of the [long line](2026-12-24-rl-long-line-newer-pin.md). Both nets exist, and nothing is trained. Its word decides whether a larger net for the line may be raised on stored games at all, before any hours go into that.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed. "Direct" Elo is from matches between our own nets; Elo against Stockfish is about half of that.

## Verdict

Read by [the rule](#the-rule-fixed-before-any-game), which was not changed after the start.

| 256 searches, 400 opening pairs | Won / drawn / lost | Score | D, direct Elo [M] | Word |
|---|---:|---:|---:|---|
| `ours_1` against `A-495` | 141 / 122 / 537 | 0.2525 | **−188.5 [−213.5, −163.6]** | **LONGER** |

- **All checks passed.** The match ran through at its first try, in 14 minutes. Counted a second time from the PGN file, the numbers are the same.
- **It lies near the limit of −200,** which is inside the interval. By the error of the match alone the true D is below that limit, ROUTE TOO SHORT, with about one chance in five; with the luck of one training [G], which the interval does not hold, it is one in four [C]. The point decides, as fixed. NEAR ENOUGH lies far outside.
- **How far behind that is:** by the first of the two rough models `ours_1` plays like the line's net of about generation 275, although it learned from rows up to 495 [C from G].
- **What it promises for a final:** after 600 windows such a net should stand 0 to 26 Elo behind the line, on Stockfish's scale [C from G, the table below for D from −125 to −200].

**What follows:** a final with 600 stored generations is worth its training and may be registered. This word starts nothing, and it is no claim of strength. [Run CU](2026-12-24-catch-up-larger-net.md#verdict), which was to go the same road, is not due.

**Evidence.** [`decision.json`](source/2026-12-25-route-match/decision.json) is the reading as the program wrote it. [`identity.json`](source/2026-12-25-route-match/identity.json) holds the results of all 400 pairs and the hashes of both nets, the openings, the games and the settings. The files themselves are in the bank `ROUTE-MATCH-20261225`, outside the repository. The sha256 of `identity.json` is `0cdcee03fbd8d9a540fc55a424a9d2190368370b2c149bb0aeb65dc6a88a1e9c`.

## Why

Every plan to give the line a larger net has the same road: a net starts from new weights and learns from the line's stored games until it can take the line's place. The plans assume that it then stands about 8 Elo behind [G].

**The only time that nets raised like this played nets of the line, they were far behind.** In [run VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) one of the line's own size lost by 64 [40, 88] on Stockfish's scale, though its policy loss was only 0.036 nats higher [M]. A better recipe has been used since: each row shown once, and a falling learning rate. Nets raised with it have never played a net of the line.

**Hypothesis.** `ours_1`, raised with that recipe on 71 stored generations, is at most 125 direct Elo weaker than the line's net after the last of these generations. **Control:** that net, `A-495`. Both have the same shape, so the difference belongs to the road and not to the net's size.

## The two nets

| | `ours_1` | `A-495` |
|---|---|---|
| What it is | the small net of [run BN](2026-12-23-bigger-net-stage1.md), after its last window | the line's own net after generation 495 |
| Shape | 256 × 8, 16.0M numbers | the same |
| Learned from | new weights, seed 2026122301; 71 generations between 421 and 495, each row once: 4,900,947 rows, 9,606 updates; rate 1e-3, then 2.5e-4 | its own games, generation after generation |
| Weights that play | average, decay 0.996 | the same |
| Policy / value loss on 29,940 held-out rows of 488 to 495 [M] | 1.3932 / 0.8008 | 1.2501 / 0.7857 |
| sha256 | `9b079bb9b3a1a10f5e1d8eb9c391022bc68900d211935065d35453648ae06181` | `457c65df7ab28c8baaa6c7da3d2cbae96d52c833cf5ace31a8dcc33d231e6bcb` |

- **Nobody picked them by their results.** `ours_1` is the first of three seeds, fixed before it trained, after the last window. In policy it is the best of the three, by 0.002 and 0.007 nats; in value the second [M]. `A-495` is the last generation of the rows.
- **The held-out rows are the line's own** and favour `A-495`, by about 0.025 nats in an earlier study [M].

## The match

Run BN's own match with its command, code (`3e3e72b56`), settings and reader: 256 searches each, the line's search, temperature 0.1, no noise, tablebases, 400 opening pairs with both colours. New are the nets, the openings and the seed, 2026122503.

**Openings: lines 2,001 to 2,400 of BN's book** (sha256 `5a4e168fce22727153ec7ee8ade6876e91057e4355123988b0fd54fe7ed08588`). The proposal for this match had 401 to 800. But [run CU](2026-12-24-catch-up-larger-net.md) is registered on 401 to 2,000. The book meets neither the training openings nor those of the panel that chose line A. No game has been played from these 400 lines.

**Deciding yardstick: D, `ours_1` minus `A-495`, in direct Elo from the mean score.**

```bash
python -IBu route.py read --inputs I --run R --out R/decision.json
```

The tool is [`route.py.txt`](source/2026-12-25-route-match/route.py.txt). It takes the command, the settings and the recount from [BN's tool](source/2026-12-23-bigger-net-stage1/bn_tool.py.txt), byte for byte.

## The rule, fixed before any game

**The point decides,** not its interval.

| D | Word | What follows |
|---|---|---|
| −125 or better | **NEAR ENOUGH** | The road stays open. A final with 400 stored generations is worth its training and may be registered |
| from −200 up to −125 | **LONGER** | The same, but with 600 stored generations |
| below −200 | **ROUTE TOO SHORT** | No test round and no final on this road until the cause is found, which needs a record of its own |
| no result, or a failed check | **UNREAD** | Nothing. Find the fault first |

- **No word starts anything,** and none is a claim of strength. That would need 100 and 256 searches, and Stockfish.
- **Run CU goes the same road.** Whether it waits for this word stands in its own record; this one does not change it.

**Where the limits come from [C from G].** Two rough models say how far behind such a net is after more windows. One counts in generations: `ours_1` plays like the line's net of generation `495 × exp(D/320)`, and a net gains that much with every window. The other lets the gap shrink with the loss.

| D | Behind after 400 windows, Elo against Stockfish: by generations / by losses | after 600 |
|---:|---:|---:|
| −125 | 23 / 11 to 22 | 0 / 8 to 16 |
| −200 | 60 / 18 to 35 | 0 / 12 to 26 |

So the limits keep the final within about 25 Elo of the line. Both models are guesses. A result near a limit says no more than that.

**How sharp the match is [C from BN's scatter].** One standard error is 11 to 13 Elo. The luck of one training adds about 10 [G]. With both:

| True D | −90 | −110 | −140 | −160 | −185 | −215 | −240 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NEAR ENOUGH | 99% | 84% | 17% | 1% | 0% | 0% | 0% |
| LONGER | 1% | 16% | 83% | 98% | 83% | 18% | 1% |
| ROUTE TOO SHORT | 0% | 0% | 0% | 1% | 17% | 82% | 99% |

**What is known foretells very different results [C]:** −10 to −85 from positions scored by Stockfish, about −100 from 700 Elo a nat, about −235 when VL2's nets are fitted too, −500 from VL2's own ratio. **My guess:** NEAR ENOUGH 25%, LONGER 35%, ROUTE TOO SHORT 40%.

## Do the settings suit both nets?

In [run E0](2026-12-24-early-lc0-nets.md) 93 Elo of a net's lead went away when each prior played at its own best temperature. So I measured these two the same way, on the same 3,544 positions with Stockfish's move [M]:

| | `ours_1` | `A-495` |
|---|---:|---:|
| Temperature at which the prior fits Stockfish's move best | **1.35** [1.30, 1.40] | **1.65** [1.60, 1.70] |
| Minus the log prior of that move, as trained | 1.781 | 1.893 |
| the same, at its own temperature | 1.729 | 1.726 |
| Entropy of the prior, nats | 1.41 | 1.19 |

- **They differ, and in favour of `ours_1`.** The line's net is the one that is too sure of itself. At their own temperatures both know Stockfish's move equally well.
- **So the sharpness of the priors is no likely cause of a bad result.** By this measure own temperatures would help `A-495` more, and D would rather fall. The proposal wanted to look at this first after ROUTE TOO SHORT. As far as a reading without games can, this answers it.
- **A good result may owe something to it.** Probably little: against two other nets A-615, whose own temperature is 1.65 too, gained −6 and +21 from own temperatures, in another search [M].

**Therefore no second reading at own temperatures.** A final would be judged with the line's settings, and so is this match. The shift to be expected is below what 200 more pairs could show, about ±40. More pairs at the same settings would not help either: the limits are rougher than the error.

Source: [`temperatures.txt`](source/2026-12-25-route-match/temperatures.txt).

## What it can say about a wider net, and what not

- **It says how far the road leaves a net behind.** A wider net raised the same way has to make up for that gap with its own lead first.
- **It says nothing about the wider net itself.** None plays. BN's 384 × 12 led `ours_1` by 38 [17, 59] direct Elo from the same rows [M]. For 384 × 5 about a quarter of that lead in loss is expected [C], and it has never been trained like this. Whether such leads simply add to D is not known.
- **A net of another size may need more rows, or fewer,** to come as near.
- **71 windows are not 400.** The step between them rests on the two models above.
- **One net, one seed.** The two other seeds exist, but their games would not make the limits any better.
- **It cannot tell why a net is behind:** too few updates, other nets' games instead of its own, or only the newest part of the line's history.
- **It does not show what happens after a switch,** when the new net learns from its own games.

## The run

- **When:** in any gap of the line, for example after the timing tests of a night. It needs no quiet machine: both sides play by searches and not by the clock.
- **Price: about 25 minutes of the card, 17 to 35 [C].** BN's took 30 on a full machine, with a larger net on one side. Two nets of today's size would have taken 27.
- **Jobs of another project** take nearly the whole card for some minutes, without notice. The rule is that of [the line's readings](2026-12-24-rl-long-line-newer-pin.md), from #2214:
  - The match waits until the card is free, as long as it takes.
  - A match that breaks off beside such a job, or that is stopped from outside, driver or player, **counts for nothing.** It is laid aside whole and unread, and played again from its first game, with the same openings and the same seed. So no game can drop out because it was long, or because it was lost.
  - The driver knows such a job by who has the card open, several times a minute and again at the end, or by a lack of memory in the log.
- **A match that fails by itself** is begun again once. A player that is killed outright (KILL) counts as such, because the machine does the same to a match that runs out of main memory. After the second failure the word is UNREAD.
- **The runner's log shows a running score.** Nobody reads it while the match is played, and no stop is decided by it. The decision file says how often the match was begun anew, and why.
- **If it is interrupted:** the same launch goes on. A word is not played away: with a decision on file the launch refuses.
- **Recovery:** nothing to put back. It reads copies of two nets and writes only into its own bank, `ROUTE-MATCH-20261225`.

**Checks before the word** (BN's, all of them): both nets on their seats by digest, the openings' digest, 400 pairs of different openings with both colours, every search setting on both sides as in the line's panel, seed, no cut or resumed game log, at most 1% of the games at 600 plies, and a recount that agrees with the result row and with the PGN.

## Confounds and limits

- **The stored rows are games of the line's own nets,** and `ours_1` never played one. That is the road, and part of the question.
- **The code is BN's pin of 2026-12-23,** older than the line's, so that this match and BN's are played alike.
- **Not checked, because no processor can:** this very match on the card. The same command ran there for BN with a larger net.

`tests/test_raised_net_route.py` runs the tool and its driver with made-up players: a job that comes in the middle, a stop, a killed driver, two failures, and a planted fault for each check.
