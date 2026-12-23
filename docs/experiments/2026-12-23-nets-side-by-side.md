# 2026-12-23 · Can one run train several nets at the same time, with the weights that each would get alone?

**USE IT, for up to three nets at once ([`side_by_side.py`](../../scripts/side_by_side.py)). On the card, three nets that trained beside each other ended on
the same bits as alone, in 2.18 times less time.**

## Why

- An experiment on the shape of the net trains five to seven nets, one after another, each for 40 to 90 minutes.
- Run [BN](2026-12-23-bigger-net-stage1.md)'s trainer made 3.3 updates a second on a full machine while the card was about 20% busy. The rest of the time the card waited for
  the trainer's one Python thread. Its large net (32.8M numbers) kept the card 18% busy.

**Hypothesis.** Three nets that train together, each in a process of its own, take at least 1.5 times less time than one after another, and
end on the same bits.

**What speaks against it.** Several GPU processes on this machine have blocked each other before: in self-play on 2026-12-07, five of six went
silent while one ran. Two processes gave Ceres 1.83 times the searches of one, three gave 1.95 times.

## How

`side_by_side.py` is one run: it passes the GPU gate once and starts each trainer as its child. The gate lets a child through by its parent's pid;
that is not new. New are the memory limit of each trainer, one log, and the rules for the end of a trainer
([operations](../operations.md#gpu-launch-gate)). The rule that two runs never share the card stays.

## Shown on the CPU

Two tiny nets (2.2M numbers) trained three generations of real rows with run BN's own tool, once alone and once beside each other. Every value of the last
checkpoints was compared: weights, optimizer state, weight average and its state.

| Case | Result |
|---|---|
| Both nets beside each other | equal to alone in all 647 and all 857 values |
| One net killed after its first generation | the other ends equal to alone; the killed net, started again by itself, too |

The tests hold the same on the loop's own replay, and that no trainer outlives the program.

## The GPU cell

**Nets:** `ours` is the main line's shape (16.0M numbers), `links` is net `e6` of the test of a [small net after lc0's BT6](https://github.com/jjoshua2/DeepFin/pull/2143). Both train from new weights on the main line's
banked generations 421 and 422 with BN's settings: about 266 updates of 512 rows.

| Step | Trains | Torch may reserve |
|---|---|---|
| 1 | `ours1` | 6,000 MiB |
| 2 | `ours2`, `ours3`, `links2` and `starved`, together | 6,000 / 6,000 / 9,000 / **1,200** MiB |
| 3 | `links1` | 9,000 MiB |
| 4 and 5, only if weights differ in step 2 | `ours4`, then `links3`: does the card repeat these trainings at all? | 6,000 / 9,000 MiB |

`starved` is `ours` with too little memory. It must fail by itself.

**The deciding command** (about 8 minutes on an otherwise unused card; it ends with the reading):

```sh
bash "$BANK/cell.sh" prepare   # CPU, before the gap
bash "$BANK/cell.sh" run
```

**The rule, fixed before the start:**

- **USE IT:** `ours2`, `ours3` and `links2` ended as `ours1` and `links1` (below); `starved` failed by torch's refusal of more than its limit and no other net
  failed; in every step the card gave the trainers no more than torch reserved plus 1,024 MiB a process, on which the program's memory budget rests; and
  the training windows of the three nets took at least 1.5 times less time together than one after another. **This covers three nets that train beside each
  other,** not the four that the program accepts: the fourth one here ends at once.
- **CORRECT, BUT TOO LITTLE GAIN:** all but the last.
- **DO NOT USE IT:** anything else.

**"Ended as":** equal in every value. If a net differs, its control decides. If the control, trained alone, equals the first net alone, the card repeats this
training exactly, and the company changed the net: not as alone. If the control differs as well, the card repeats no training of this net. Then the net
may lie at most twice as far from the first one alone (L2 over all weights) as the control does. Older records suspect such differences between two
trainings on this card, but none measured them.

**Confounds.** The machine's load is not controlled. It is recorded every second. The gain counts the training windows with the readings after each,
and not the start of a process, which weighs far more in a training of a minute than in one of an hour.

**Recovery.** The cell writes only into its own bank and reads two sealed generations. Nothing has to be put back.

## Verdict

**USE IT** (2026-12-23, 12:48 to 12:58, at the merge commit f6951adb3). Steps 1 to 3 ran; the controls were not needed.

| Clause | Reading |
|---|---|
| ended as alone | `ours2` and `ours3` equal `ours1` in all 2,434 entries (tensors and single numbers, 91.9 million numbers in all), `links2` equals `links1` in all 1,416. The card repeated these trainings exactly |
| the starved net | failed by torch's refusal at its limit of 1,200 MiB; no other net failed |
| memory of each step, MiB: taken / torch reserved + 1,024 a process | 5,020 / 5,400; 17,821 / 19,812; 6,409 / 6,788. In step 2 the three nets alone, after the starved one had ended: 16,444 / 17,588 |
| time of the training windows | **2.18 times less** together than one after another (whole processes: 2.21 times) |

All five nets were given the same rows in the same order (`presented.npz` of both generations, compared after the reading).

| Net | Seconds of its two windows | Updates a second | Torch reserved at the most |
|---|---|---|---|
| `ours1`, alone | 85.0, 75.1 | 3.27, 3.51 | 4,376 MiB |
| `ours2`, beside two | 109.3, 107.7 | 2.80, 3.18 | 4,376 MiB |
| `ours3`, beside two | 106.7, 102.6 | 2.84, 3.07 | 4,376 MiB |
| `links1`, alone | 82.6, 70.9 | 3.82, 3.99 | 5,764 MiB |
| `links2`, beside two | 108.7, 101.6 | 2.77, 3.83 | 5,764 MiB |

- **Files.** The [reader's whole output](source/2026-12-23-nets-side-by-side/reading.txt). The observations lie in the bank `~/chess-artifacts/operations/SIDE-BY-SIDE-20261223/`
  (`$BANK` above): `run/cell.log` (sha256 `5bf32b14…1053a837`), `run/card.txt` (`6cffac8a…5dc1e4fc6`), the checkpoints of all nets, and the list of the cell's own files,
  `SHA256SUMS` (`4122de9d…444f6927`).
- **Where the time goes.** The updates took 4 to 38% longer beside two others. What a window does outside its updates (loading, copying, readings) took
  1.3 to 1.8 times as long.
- **Scope.** One cell on a busy machine (load 21 to 25), with trainings of 267 updates. The card was 8 to 11% busy with one net and 25% with three.
- **Not shown:** four nets at once, nets of more than 16M numbers, and the gain on a quiet machine.
