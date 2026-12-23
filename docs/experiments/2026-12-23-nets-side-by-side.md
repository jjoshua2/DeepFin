# 2026-12-23 · Can one run train several nets at the same time, with the weights that each would get alone?

**Proven on the CPU. The GPU cell below is registered, NOT launched. Until it reads USE IT, no run uses
[`side_by_side.py`](../../scripts/side_by_side.py).**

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
| 4, only if weights differ in step 2 | `ours4`: does the card repeat `ours` at all? | 6,000 MiB |

`starved` is `ours` with too little memory. It must fail by itself.

**The deciding command** (about 8 minutes on an otherwise unused card; it ends with the reading):

```sh
bash "$BANK/cell.sh" prepare   # CPU, before the gap
bash "$BANK/cell.sh" run
```

**The rule, fixed before the start:**

- **USE IT:** `ours2`, `ours3` and `links2` equal `ours1` and `links1` in every value; `starved` failed by torch's own refusal and no other net failed; the card's memory
  stayed within what the program allowed; and the three nets took at least 1.5 times less time together than one after another.
- **CORRECT, BUT TOO LITTLE GAIN:** all but the last.
- **DO NOT USE IT:** anything else. If `ours4` differs from `ours1` too, the card does not repeat a training, and this comparison of bits says nothing. Then the
  rule is amended before anybody reads the size of the differences.

**Confounds.** The machine's load is not controlled. It is recorded every second. The gain counts whole trainings, with the
start of each process and the readings after a generation.

**Recovery.** The cell writes only into its own bank and reads two sealed generations. Nothing has to be put back.

## Verdict

Open.
