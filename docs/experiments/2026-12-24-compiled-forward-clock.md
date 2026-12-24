# 2026-12-24 · FK · Are whole generations of self-play faster with the compiled forward, by the clock?

**GO (2026-12-24): 1.26 times as many generations a day, 95% range 1.12 to 1.41.** Both answers are right: today's forward gave the line's own games in all four generations, and the compiled one gave the same games twice. For planning count on [about 1.2](#what-the-line-can-expect).

Four generations of the long line that were already sealed were collected again, each once with today's forward and once with the compiled one. On copies: nothing was trained, and no folder of the line was written. The run took 48 minutes in a gap of the long line.

## Verdict

Read on 2026-12-24 by [the rule](#the-rule-fixed-before-the-start), which was not changed after the start.

| Generation | Today's, s | Compiled, s | Rows, today's / compiled | Compiled's time a row against today's |
|---|---:|---:|---:|---:|
| 533 | 307.1 | 249.7 | 75,906 / 74,258 | 0.831 |
| 534 | 320.9 | 243.9 | 74,783 / 74,884 | 0.759 |
| 535 | 300.7 | 215.5 | 75,017 / 74,327 | 0.723 |
| 536 | 304.5 | 199.4 | 74,502 / 74,557 | 0.654 |
| **Geometric mean** | | | | **0.739 [0.631, 0.866]** |

**Generations a day: 1.259 [1.118, 1.411].** GO needed 1.10 in the middle and 1.05 at the lower end. No cell was paused, had another job of the card beside it or compiled a program anew. My expectation, 1.10 to 1.13, was too low.

**What follows:** a record of its own takes the forward into the long line, at the end of its running link.

### Why the gain grows from pair to pair

It looks like something that warms up. It is most likely the other work on the machine.

| In the order of play | M0 | F0 | F1 | M1 | M2 | F2 | F3 | M3 | `again` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Seconds until the last process was ready | 3.5 | 43.1 | 39.6 | 4.2 | 4.2 | 26.1 | 19.1 | 4.2 | 25.9 |
| Seconds after that | 299 | 202 | 199 | 312 | 292 | 185 | 176 | 295 | 191 |
| Load of the machine | 9.3 | 11.2 | 11.5 | 11.4 | 10.3 | 8.7 | 9.0 | 9.2 | 10.0 |
| Card in use, % | 88 | 66 | 69 | 84 | 89 | 67 | 71 | 88 | 68 |

- **No one-way warm-up.** `again` played the games of F0 at the end of the run. It was slower than F3 before it, both at the start and in play.
- **The compiled forward waits for the processor.** It keeps the card in use for about 68% of the time, today's for about 87%. So work of others on the processor costs it more, above all at its start. The load was highest in F0, F1 and M1.
- **Not the order.** Each form came first in two of the four pairs.
- The run was not made to separate these causes. The load is a mean over the whole machine, and nine cells are few.

### What the line can expect

**About 1.2.** The two pairs with more load give 1.19 together, the two with less 1.33. The line rarely has the machine for itself, so I plan with the lower one.

- **A collect was 81 s shorter on average,** 57 to 105 s.
- **The programs are made once for each new folder,** in 84 s. The rule left that out. A link of 120 generations pays it once.
- **One compile thread** (`again`) shortened the start by nothing that could be seen: 26 s, as F2. The switch leaves torch's own number.

### The four numbers outside the line's usual range

False resignations in F0 (none), draws in F1 and F2, prior entropy in F3. **They look like chance.**

- **So many are expected.** 28 numbers were held against the range of twelve generations. If nothing differs, each falls outside with a chance of 2 in 13, so about 4.3 would. There were 4.
- **In pairs nothing stands out.** The compiled forward's games against today's of the same generation:

| | Mean difference | In standard errors (3 degrees of freedom) |
|---|---:|---:|
| Draws | +0.4 percentage points | +1.1 |
| Length of a game, plies | −0.7 | −1.5 |
| Target entropy | −0.003 | −1.2 |
| Prior entropy | −0.001 | −0.8 |

- **False resignations** among the games that were played out: 9 of 1,002 with the compiled forward, 11 of 1,040 with today's.
- **This does not show that the games are equally good.** It shows no sign that they are not.

**Evidence:** [`readings.json`](source/2026-12-24-compiled-forward-clock/readings.json) holds every number above, and the tests apply the registered rule to it again. [`identities.json`](source/2026-12-24-compiled-forward-clock/identities.json) names the pin, the sealed inputs and the raw files with their sha256.

## Why

[Run FC](2026-12-24-compiled-forward.md#verdict) said GO for `lean16_compiled`: 1.16 times as many generations a day by the lower end. But it measured forwards, not play. Its own control suggests that such windows overstate what a forward does to play, and with that taken off the lower end is 1.09 to 1.115. So whole generations decide, before anything reaches the line. The forward is now a [switch of the collect](../simple_rl_loop.md#compiled-forward---forward-form-lean16_compiled), off by default.

## The run

*From here on the text is the registration, as it was before the start.*

`M` is today's forward, `F` is `--forward-form lean16_compiled`. A pair plays the same generation: the same net, openings, seeds and settings, those that the line itself had.

| Cell | What it does | Minutes, about |
|---|---|---:|
| `tests` | the switch's test on the card with all seven programs, and the tests of the captured graphs. If one fails, or the switch's test is skipped, nothing is played | 4 |
| `fill` | makes the programs that the later cells find on disk. The line pays this once, so it is not in the clock | 1.5 |
| **`M0 F0 F1 M1 M2 F2 F3 M3`, decide** | generations 533 to 536 of the line, 3,840 games each | 40 |
| `again` | F's first generation once more, with one compile thread in place of torch's own number. Are the games the same? Is the start shorter? | 5 |

## The rule, fixed before the start

**The time of a cell** is the whole collect, from the call to its return: start of the processes, programs, check, play, seal. It is divided by the rows, because F's games are other games. `x` is F's time a row over M's, the geometric mean of the four pairs, with its 95% range.

**Generations a day against today's = 360 / (76 + 284 · x).** On a quiet machine a generation takes 360 s, and 284 s of them are the collect.

| Word | When | What follows |
|---|---|---|
| **GO** | the middle is at least 1.10 and the lower end at least 1.05. With four pairs this also means that F is faster in each of them | a record of its own takes the forward into the long line, at the end of its running link |
| **SMALLER GAIN** | otherwise, if the lower end is at least 1.03 | the switch stays off. It goes into the line together with the next change that needs a new record anyway, never for its own sake |
| **UNCLEAR** | otherwise, if the middle is at least 1.03: the pairs scatter too much | four more pairs, on the line's next sealed generations, are added to this record. All eight are judged once by the same rule, and UNCLEAR then counts as NO |
| **NO** | otherwise | the switch stays off, and no more time goes into it |
| **UNREAD** | a cell did not finish, was paused or resumed, had another job beside it, ran another forward than its name says, or compiled programs anew | the same command plays what is missing, each such cell from its beginning |

**So a result just under 1.10 is a SMALLER GAIN.** The code is there by then, but taking it into the line ends the line's record and costs a closing reading of 1.3 to 3.8 GPU hours. A gain of 5% pays that back in one to three days. It does not pay for the risk of a new rounding in the middle of a comparison.

**Two answers must be right, whatever the clock says.** If one is not, the forward stays out of the line until it is explained:

1. **M gives the line's own games**, with the same digest, in all four generations. This shows that the new code changes nothing while the switch is off.
2. **F gives the same games twice** (`F0` and `again`). Its digest is then the known answer for the identity check that the line makes at every link.

To be looked at, no part of the rule: game length, draws, false resignations, target entropy and network calls a search, against the range of the line's last twelve generations.

**My expectation:** the middle at 1.10 to 1.13. GO is a little more likely than SMALLER GAIN, and UNCLEAR or NO one in twenty.

## What is not measured

- **Strength.** The two forwards are the same network. Run FC compared both with its exact answers, also in 2,048 searches: the compiled one is closer. A difference this small is below what a match resolves.
- **A busy machine.** The run needs a gap. On a full machine the players' own work takes a larger share, and the gain is smaller.
- **A long run.** Four collects say nothing about a fault that shows once in a hundred. Every process checks its answers before the first game and counts its programs after the last one, and a fault ends the collect.

## Can the 14 s start be shortened cheaply?

- **One compile thread.** The programs are on disk, so torch's helper processes have nothing to compile, but every collect process starts them. An environment variable switches them off. `again` measures it, and also what the helpers cost in memory.
- **One program for all sizes** might save about 7 s. It needs a few lines of code and a cell on the card, because torch's question about padding is only asked there. Not planned.
- **Keeping the processes from one generation to the next** would save nearly all of it: run FC showed that weights can be swapped into running programs in 0.01 s. That is a change of the collect's process model, so a project of its own. Not planned.

## Files

The driver, as it will run: [`clocktest.py.txt`](source/2026-12-24-compiled-forward-clock/clocktest.py.txt). `tests/test_compiled_forward_clock_record.py` holds the rule against made-up runs. The start refuses while the bank is on HOLD, while another job of ours is on the card, or if a file differs from the sealed ones.
