# 2026-12-24 · FC · Does a compiled forward pay for self-play once its start is paid for?

**Ended on 2026-12-24: GO for `lean16_compiled`, by a margin that the clock has to confirm. See the [verdict](#verdict).** The text up to there is the registration, written before anything ran on the GPU. Forwards and single searches only: no game is played, no net is trained, no run is changed.

## Why

[The last test](2026-12-23-faster-self-play-forward.md#verdict) said NO to the rewritten net `lean16`: 1.12 times as many rows a second as today's. For information it also timed `lean16` compiled by torch, and that was 2.2 to 2.5 times as fast as today's. Three things were left open:

- it was timed at 170 and 512 rows only, and 63% of the line's forwards have at most 128;
- its answers were never compared, and it never ran in six processes at once;
- **every generation starts six new processes with a new net.** Each has to get its programs ready first, and a few seconds for each batch size could eat the gain.

**Hypothesis.** With the longer start paid for, a compiled forward gives at least 1.10 times as many generations a day on a quiet machine, with answers at least as near to the exact network as today's.

**Control.** Today's forward in the same session.

## The arms

All use the collect's own evaluator with captured graphs. Only the net's code differs.

| Arm | The net's code | Programs |
|---|---|---|
| `today` | today's | none, the control |
| `lean16` | rewritten, in fp16 | none |
| `today_compiled` | today's | one for each of seven batch sizes |
| `lean16_compiled` | rewritten, in fp16 | one for each of seven batch sizes |
| `lean16_once` | rewritten, in fp16 | **one for all sizes**: traced and loaded once, not seven times |
| `today12` | today's, with 12 blocks in place of 8, untrained | none. A second control: the clock has already told how much slower play is with it |

- **The seven sizes are 64, 96, 128, 170, 256, 340 and 512 rows.** The line's own order of batches is played, with 16 and 32 rows as 64. A compiled arm rounds any other number up to the next size.
- **A compiled arm cannot silently run uncompiled.** By itself torch gives up after eight sizes and goes on without a word. Here that raises an error, and so does a net that does not compile as one piece. Every process also reports how many programs it holds.

- **The collect's evaluator refuses a compiled net while its graphs are on,** so that nobody takes one speed for the other. The test builds it around the plain net and puts the compiled one in before the first forward. A later switch has to lift this refusal in the production code on purpose.
- **An arm that cannot run is left out and named UNREAD;** the others keep their word. The same holds for an arm whose new process needs more than 100 s: it has not found its programs on disk, and its crews would use up the gap.

## The run

| Cell | What it does | Minutes, about |
|---|---|---:|
| `one_…`, five | one process: the card's time at every size, the answers at 512 rows; the first compile, which later cells find on disk | 9 |
| `refs` | the answers of the exact network (fp32) on 4,096 stored positions | 0.5 |
| `next_…`, three | **a new generation's net:** how long a fresh process needs when the programs of the earlier net are on disk. Then the earlier net's weights are written into the running programs: are the answers those of a fresh load, bit for bit? Then the answers at all seven sizes | 2.5 |
| `search` | a search of 100 from 2,048 real positions, the same random numbers for every arm | 3 |
| **`crews`, decides** | six processes at once, three crews for each of the six arms, all with the next generation's net. Each crew: time until the last process is ready, 6 s flat out, twice 10 s at the line's load | 18 |
| `launch` | for information: why `lean16`'s captured graph is slow to launch. Single graphs, whole and without parts, in fp16 and bf16, and a list of what each consists of | 1 |

About 35 minutes, 45 at most. If no compiled arm runs at all, the test stops after about 5 minutes and gives the gap back.

**At the line's load** means: before each batch a process pauses for as long as a player's own work would take, 85 microseconds a row. With today's forward this gives the 38,900 real rows a second that play itself takes from the card on a quiet machine. So these windows show what the players gain, not what the card could give.

[A small simulation](source/2026-12-24-compiled-forward/players.py.txt) of these pauses gives play 1.27 times as long for a net that needs 1.46 times the card's time. The clock said 1.21 and 1.26 for that net. The control `today12` repeats this check on the card.

## The rule, fixed before the start

**The deciding number is generations a day against today's:**

> 360 s / (76 s + 284 s / `p` + `s`)

- 360 s is a generation on a quiet machine, 284 s of it are play.
- `p` is rows a second at the line's load over today's, with six processes. **The lower end of its 95% range counts.**
- `s` is how many seconds later than today's the last of the six processes is ready: the middle one of three crews, or the `next_…` cell if that took longer.

| Play | `s` = 0 | 10 s | 20 s | 30 s |
|---|---:|---:|---:|---:|
| × 1.15 | 1.115 | 1.081 | 1.050 | 1.020 |
| × 1.20 | 1.151 | 1.116 | 1.082 | 1.051 |
| × 1.25 | 1.187 | 1.149 | 1.114 | 1.080 |
| × 1.30 | 1.223 | 1.182 | 1.145 | 1.110 |

```bash
python -B cmptest.py read --out <bank>/run      # the driver runs it at its end; it prints VERDICT and NEXT
```

| Word | When | What follows |
|---|---|---|
| **GO** | at least 1.10, and good answers | The arm becomes a switch of the collect, off by default. Then the proof: four generations each way by the clock, about 75 minutes. Only the clock lets it onto the line |
| **START FIRST** | below 1.10, but at least 1.10 with `s` = 0, and good answers | No switch yet. First a shorter start: programs built once and only loaded, or processes that stay and swap their weights, if the run shows that swapped weights arrive. A test of the start alone takes about 10 minutes |
| **NO** | below 1.10 even with `s` = 0, or the answers fail | Today's forward stays. [The learning test of the two convolutional shapes](https://github.com/jjoshua2/DeepFin/pull/2175) is next |
| **UNREAD** | see below | Find the cause; the same command plays what is missing, and a finished cell at fault is set aside and played anew |

- **Why 1.10.** By the line's own growth it is worth about 15 Elo in the long run (160 × ln 1.10). It pays for the proof on the card within a day. Less would not be worth new code in the main line.
- **Good answers** are the last test's limits: at most 1.25 times today's distance from the exact network in prior and value, never more than 0.010 and 0.006 on average and 0.10 at any position, and a search that chooses the exact network's move about as often as today's. Prior and value are checked **at all seven sizes**, because each is a program of its own.
- **Which arm.** The one with the most generations among those with the best word. `today_compiled` is taken if it is at most 0.03 behind, because it needs no rewritten net.
- **UNREAD**, if any of these holds:
  - a cell of the decision is missing, or the card was not ours alone;
  - a process did not run what its arm says;
  - today's graphs are more than 15% off the last test's time;
  - today's forward at the line's load is more than 13% off 38,900 real rows a second;
  - play with `today12` takes less than 1.15 or more than 1.35 times as long;
  - an arm gains more at the line's load than flat out, beyond the scatter of both;
  - six processes gain over 1.10 times what the card's time alone allows, where one process launches fast enough to read that time. The reading names an arm for which it is not.
- **Nothing is played twice after a word.** Only UNREAD allows a cell to be played anew.

**My expectation:** play × 1.2 to 1.3. I give GO and START FIRST about the same chance, and NO one in ten. `lean16_once` is the most likely winner, because it traces once.

## What the line would need after GO

| | |
|---|---|
| Switch | A setting of the collect, off by default. It lifts the evaluator's refusal of compiled nets for this one case, rounds batches up to the seven sizes, compiles in the main thread before the first search, and records what each process really ran. A check at every start: 512 positions against the exact network |
| Programs | Built once for a pin, about 2 to 4 minutes, and kept in the run's folder with their digest. Without them a process compiles again: slow, not wrong |
| Pin | The commit that merges the switch. It also fixes the torch version, because the programs depend on it |
| Record | **The long line's own record does not allow this change:** it moves games. A new record goes on from a sealed end of a link, with the same settings and this one change |
| Kit | An optional entry in the run table, which must leave the long line's digest as it is; the audit of a generation reads what was really run |
| Earliest generation | The line made generation 511 on 2026-12-23 at 21:06, at about 6.3 minutes each. Switch, review, proof and kit take most of a day. **So link 2's end (generation 735) if everything passes at once, more likely link 3's end (855).** Not after 975, where the reading of day two is due |

## What may mislead

- **The pauses are regular, a player's work is not.** The simulation overstates the slower net's effect a little (1.27 against 1.21 and 1.26). The gain of a faster one may be overstated too. That is why the lower end counts, and why the clock has the last word.
- **A slow card flatters.** If today's graphs need 8% more time than on 2026-12-23, `p` reads up to 0.05 higher, by the same simulation.
- **It is a quiet machine's number.** On a full one the start takes longer.
- **One net, one card, one driver, one torch.** The programs depend on all of them.
- **Other rounding moves games.** Equal games are not claimed, and strength is not measured.
- **Best of three arms** is slightly flattered. The arms share most of their code, so this is small beside the clock's later test.

## Files

- Driver, arms, rule: [`cmptest.py`](source/2026-12-24-compiled-forward/cmptest.py.txt). The harness and the rewritten net are [the last test's files](source/2026-12-23-faster-self-play-forward/), unchanged.
- Inputs: the last test's, and the net of the following generation.
- Kept after the run: every reading and the stored answers, see [below](#where-the-raw-files-are). The dumps of the graphs stayed empty.
- **Rehearsals on the CPU run only in [a sandbox without the card](source/2026-12-24-compiled-forward/rehearse.py.txt).** torch's compiler asks the driver whether there is a card. Under WSL the driver opens it before it looks at `CUDA_VISIBLE_DEVICES`, and the GPU gate then refuses a running line. This happened twice on 2026-12-23, and cost the line one try each time. `cmptest.py` now refuses to start on the CPU where it could see the card.

**Confounds:** none known. No other change of the line falls into this window.
**Recovery:** nothing to undo. No run, net or setting is touched.

## Verdict

**GO, by the rule. `lean16_compiled` gives 1.16 times as many generations a day by the lower end of its range, the longer start paid for.** The test ran for 21 minutes on 2026-12-24. Every number below was worked out again from the processes' own counts and the stored answers, with separate code, and agrees.

| Against today's forward | Flat out | At the line's load | Last process ready later by | Generations a day, lower end | If the start cost nothing | Word |
|---|---:|---:|---:|---:|---:|---|
| `lean16` | × 1.13 | × 1.04 [1.01, 1.07] | 1 s | 1.008 | 1.011 | not in question |
| `today_compiled` | × 1.61 | × 1.23 [1.20, 1.26] | 16 s | 1.0999 | 1.155 | START FIRST |
| **`lean16_compiled`** | × 2.29 | **× 1.32 [1.29, 1.35]** | 14 s | **1.160** | 1.215 | **GO** |
| `lean16_once` | | | | | | UNREAD: it did not run |

**The answers are better than today's,** at every batch size:

| Distance from the exact network | Limit | today | `today_compiled` | `lean16_compiled` | Its worst batch size |
|---|---:|---:|---:|---:|---:|
| prior, mean | 0.0079 | 0.0063 | 0.0055 | **0.0011** | 0.0011 |
| prior, largest | 0.10 | 0.038 | 0.033 | 0.006 | 0.007 |
| value, mean | 0.0054 | 0.0043 | 0.0036 | **0.0006** | 0.0006 |
| value, largest | 0.10 | 0.044 | 0.030 | 0.005 | 0.006 |
| same move after a search of 100 | 93.4% | 94.9% | 96.0% | **98.9%** | |

### How sure this is

- **The margin is thinner than it looks.** The control `today12` took 1.31 times as long at the line's load, inside its limits of 1.15 to 1.35, but the clock had said 1.21 and 1.26. So these windows overstate what a forward does to play. If they do that for a faster net to the same degree, the lower end is 1.09 to 1.115 in place of 1.160, so about at the line of 1.10: 1.099 to 1.115 if the gain in rate is scaled, 1.088 to 1.105 if the time saved is. This estimate is no part of the rule, and the control says nothing about faster nets.
- **So the clock decides, as registered.** Four generations each way come before anything reaches the line.
- Today's forward gave 37,200 real rows a second at the line's load, 4.5% below the 38,900 that were aimed at. The limit was 13%.
- Every process of a compiled arm held its seven programs, and none ran a batch uncompiled.

### What a new net costs

- **No new compile.** For a net that they had never seen, new processes found all programs on disk, and in them every kernel: 82 of 82, and 250 of 250 for `today_compiled`. Weights written into running programs gave the same bits as a fresh load.
- **The 14 s have two parts.** About 8 s go to the seven programs, 1.2 to 2.5 s each. About 6 s pass before the first of them, while the process loads the compiler and builds the rewritten net.
- The very first compile of `lean16_compiled` took about a minute. The compiler's files for both compiled arms take 175 MB, the driver's own cache 438 MB. A process needs 0.5 GB more of the machine's memory than today's, and less of the card's.

### Why `lean16_once` did not run

torch pads a matrix product to a multiple of 8 if the product is limited by arithmetic and not by memory. For a variable batch size that question becomes a condition on the size. Two layers raise it, because 3 and 9 are no multiples of 8: the last layer of the value head and the underpromotions. The condition, more than 0.300 operations for each number moved, holds for every size from 2 to 512. torch cannot prove that, and the strict marking that the test used then aborts. The question is asked only for a card, so the rehearsal on the CPU could not show it.

**Two ways around it, neither of them run:** a softer marking that allows such conditions, or this padding switched off. One program might then do for all sizes and save about 7 s of the 14.

### Why `lean16` launches slowly

It comes with the number format. As a captured graph in fp16 the net takes 3.6 ms to launch at 64 rows and 0.6 ms at 170. The same net in bf16 takes 0.03 and 0.2 ms, and compiled in fp16 0.2 and 0.1 ms. Four of its eight blocks take 0.4 ms. Which kernel causes it was not found: the dumps of the graphs stayed empty. The compiled form does not have the problem, so nothing more is done about it.

### Where the raw files are

In the bank `COMPILED-FORWARD-20261224`, a folder below the external operations folder. [`identities.json`](source/2026-12-24-compiled-forward/identities.json) has the sha256 of each of its files that the run read or wrote, without the compiler's cache.

| What | Identity |
|---|---|
| Code of the network and the search | commit `90f96bf4c129bdd7ec33cb0a65cc7f439d86f622`, on main |
| Code that measured and read, in every cell | sha256 `3b973b28d539d4405c9b2f13b3d061bbefca3d658cf92d2e9293e5a4433b63a6` over `cmptest`, `fastnet`, `fwdlib`, `fwdtest` and `cardtypes`, one after the other: the copies linked above |
| The seal, made before the start: scripts, inputs, start command | sha256 of `SHA256SUMS`: `cf168190bc81239b8973c2a98ce22952cad23d3dc833b1261c4a6a97ab042b55` |
| The net, average after generation 488 of run VP's line A | sha256 `22804f61aaa1f1088b807843cd5fcd2f329066980cb027431ba5335c0d269804` |
| The next net, average after generation 489 | sha256 `720b33c5c605e5c8ee8b7c9e08bbeb7bd7d891dfc3f2ec720df0293cf1036401` |

The raw files behind each part of the reading:

- **Speed, start and the checks for UNREAD:** `run/crews.json` with every process's counts, `run/card.csv` with the state of the card.
- **Answers:** `run/refs.npz` from the exact network, and `run/one_*.npz` for each arm.
- **The new net:** `run/next_*.npz`.
- **Searches:** `run/search.npz`.
- **The abort of `lean16_once`:** `run/logs/one_lean16_once.log` and `run/logs/next_lean16_once.log`.

### What follows

1. `lean16_compiled` becomes a switch of the collect, off by default.
2. The proof by the clock: four generations each way, about 75 minutes, on a copy of the line's settings.
3. The long line takes it up only at the end of a link, with a record of its own.

The learning test of the two convolutional shapes waits. By the card alone, over the line's batch sizes, 6 × 224 would be 1.30 times as fast as this forward and 12 × 160 1.17 times.
