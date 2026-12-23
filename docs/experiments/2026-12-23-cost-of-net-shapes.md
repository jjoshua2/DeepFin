# 2026-12-23 · What does a net's shape cost on the card?

**Measured on 2026-12-23, 14:43 to 14:47.** Sixteen untrained nets against today's net, by the time of the card alone. No net was trained and no game was played. The run had no hypothesis and no rule of its own. It says
nothing about strength.

- **Width is cheaper than depth, at about 14M learned numbers.** One shape of each was measured. With the small smolgen, a generation costs 1.31 times ours at 384 × 8, and 1.74 times at 256 × 16. The wide net has more numbers in its blocks (8.3M against 7.4M).
- **The small smolgen saves about 8% a search,** at both widths.
- **Links are dearer than smolgen at both widths, but less so in a wide net.** From 256 to 384 wide a search takes 1.37 times as long with links (`b6`; BTS read 1.093 at 256) and 1.50 times with smolgen. At 384 wide, six blocks with links still take as long as eight with today's smolgen.

## How to read the table

- **These are times of the card alone.** They leave out the players' own work on the processor, which is taken as the same for every net. So a net's time comes out too far from 1: **for a net that is slower than ours it is an upper bound, for a faster one
  a lower bound.** One assumption is in this: that launching a captured graph costs a player the same for every net. A deeper net has more kernels. The tool times the card and cannot see that.
- **By the clock the differences were smaller.** Older readings, each with other nets or on a full machine:

| | By the clock | By the card, here |
|---|---:|---:|
| 12 blocks against 8 (run VGR, 256 wide, today's smolgen; both readings stand [in BN's record](2026-12-23-bigger-net-stage1.md)) | 1.21 to 1.26 | 1.46 (with the small smolgen) |
| 384 × 8 against 256 × 8, untrained ([BN](2026-12-23-bigger-net-stage1.md#the-five-shapes-reported-only), full machine) | 1.30 | 1.50 |
| 256 × 16 against 256 × 8, untrained (BN, full machine) | 1.53 | 1.92 (with the small smolgen) |
| 384 × 12 against 256 × 8, untrained (BN, full machine) | 1.75 | 2.19 |
| 384 × 12 against 256 × 8, trained (BN, full machine) | 1.58 | 2.19 |

- **An update** is counted, not timed: the trainer launches kernel by kernel, slower than the card runs them, so the number of launches decides.
- **`c`** is the cost of a generation, 0.82 × search + 0.18 × update, as in run [BTS](2026-12-23-small-bt6.md#step-0-gpu-time-which-fixes-the-number-of-blocks). It inherits the bound of the search.

## The table

`k` is today's net with a small smolgen (16 / 128 / 64). The nets `b` have links and gates in place of smolgen; `m` are their cheaper form, whose blocks read only the mixed channels (#2150). All these names are BTS's. A head keeps 32 numbers in every net.

| Net | Learned numbers | in the blocks | Time per search | Time per update | Cost of a generation `c` |
|---|---:|---:|---:|---:|---:|
| `ours`, 256 × 8 | 16.0M | 3.7M | 1 | 1 | 1 |
| `k`, 256 × 8 | 8.3M | 3.7M | 0.918 | 1.00 | 0.933 |
| `k`, 256 × 12 | 11.0M | 5.5M | 1.341 | 1.33 | 1.338 |
| `k`, 256 × 16 | 13.6M | 7.4M | 1.765 | 1.65 | 1.745 |
| `k`, 384 × 8 | 13.8M | 8.3M | 1.381 | 1.00 | 1.313 |
| `k`, 384 × 12 | 18.9M | 12.4M | 2.021 | 1.33 | 1.895 |
| `ours`, 384 × 8 | 23.3M | 8.3M | 1.504 | 1.00 | 1.413 |
| `large` of run BN, 384 × 12 | 32.8M | 12.4M | 2.195 | 1.33 | 2.038 |
| `b6`, 384 × 6 | 10.7M | 7.1M | 1.499 | 0.72 | 1.359 |
| `b7`, 256 × 7 | 6.6M | 3.7M | 1.226 | 0.77 | 1.144 |
| `b7` without the weighting of the links by the piece | 6.4M | 3.7M | 0.918 | 0.74 | 0.885 |
| `m7`, 256 × 7 | 6.5M | 3.7M | 1.030 | 0.77 | 0.983 |
| `m7` with 24 channels | 6.5M | 3.7M | 1.111 | 0.77 | 1.049 |
| `m8`, 256 × 8 | 7.0M | 4.2M | 1.136 | 0.82 | 1.080 |
| `m8` with 24 channels | 7.1M | 4.2M | 1.225 | 0.82 | 1.153 |
| `m8` with the 34 channels added by constants | 7.0M | 4.2M | 1.220 | 0.83 | 1.150 |

- **The weighting of the links by the piece's query and key takes 25% of `b7`'s time.**
- What the number of `m8` means for run BTS stands in [its own record](2026-12-23-small-bt6.md).

## The measurement

- **Method:** step 0 of run BTS, with its own functions. Captured graphs of a forward with the heads that the search uses, at five batch sizes, 30 replays queued back to back and timed by the card's own events. All nets in turn inside a round, six rounds, every other one backwards.
  The five times are weighted with the batch sizes of the line's self-play. A net is compared with ours inside each round, and the median counts.
- **The load of the processor does not enter.** It stood at 21 to 22.
- **Two nets that BTS had measured came out the same:** `k` 0.918 (BTS: 0.914) and `b7` 1.226 (1.226). Had one differed by more than 3%, the table would not count.
- **Spread:** the six rounds of a net agree within 1.6%.
- **Nets with links:** before the timing, the captured graphs of all eight gave exactly the plain forward's outputs, with their zero tables filled.
- **One reading was not usable.** In both training passes of `k` at 256 × 16 only 20% of the replays still waited when the last one was launched, and 25% is asked. So the time of that pass (55 to 56 ms) may contain launch gaps and is left out. Its update rests on the count of
  launches alone. It would do so anyway: launching that pass takes the trainer about 138 ms.
- **Not measured:** self-play and training by the clock in a quiet hour.

**Evidence.** [`readings.json`](source/2026-12-23-cost-of-net-shapes/readings.json) holds every reading, and each net's learned numbers and launches. [`shape_cost.py.txt`](source/2026-12-23-cost-of-net-shapes/shape_cost.py.txt) is the tool; only the path of its worktree is replaced. The code was
`9e799dc1f`, the bank is `SHAPE-COST-20261223`. A test computes the table again from the readings.
