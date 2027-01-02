# 2027-01-01 · OA · Do Muon or Aurora learn more than NAdamW from the same rows, when all of them are tuned?

**REGISTERED, not launched.** The coordinator passed on the owner's yes on 2027-01-02: these new weights may be trained in a planned pause of the line,
after a review. It plays no games, reads only banked rows and changes no running line.

## Why

- We tested Muon and Aurora in the self-play loop on [2026-12-09](2026-12-09-rl-scratch-gumbel-va27-optimizer.md) and
  [12-10](2026-12-10-rl-scratch-gumbel-va27-optimizer-sweep2.md). In the second test Muon's held-out policy loss was 0.017 higher than NAdamW's after one
  generation, Aurora's 0.008. Since then the loop has used NAdamW only. **Those tests were not fair:**
  - Scope `block_all` takes the matrices inside the blocks. The smolgen matrices lie beside them. So only 23% of the net's numbers were under Muon or
    Aurora, and 59% stayed on AdamW.
  - The matrix rate was always 20 times the base rate. The block matrices moved about twice as far per step as under NAdamW, the smolgen matrices half
    as far. A matrix rate of 2e-3 to 5e-3 with the other tensors at 1e-3 was never run.
  - The other tensors changed their rule too, from NAdamW (0.9, 0.98) to AdamW (0.9, 0.95).
  - They lasted 321 updates, from weights that NAdamW had shaped.
- Published Go experiments in a loop like ours put Muon about 61 Elo ahead of the best of three AdamW rates, from new weights.

**Hypothesis.** From new weights on equal rows, the better of Muon and Aurora, tuned in its matrix rate, ends with a clearly lower held-out policy loss
than NAdamW, tuned in its rate.

## The arms

All start from the same new weights (the seed of [run BN](2026-12-23-bigger-net-stage1.md)) and see the rows of BN's first 18 windows once, in the same
order: 2,384 updates of 512. The net is today's, 256 wide with 8 blocks. Only the optimizer differs.

| Arm | Whole net | Matrix group | Other tensors | Runs |
|---|---:|---:|---:|---|
| `nadamw_1e-3`, **the control** | 1e-3 | | | banked by BN |
| `muon_5e-3`, `muon_2.5e-3` | | 5e-3, 2.5e-3 | 1e-3 | always |
| `muon_1e-2` or `muon_1.25e-3` | | 1e-2 or 1.25e-3 | 1e-3 | always, on the better side |
| `muon_2e-2` | | 2e-2 | 1e-3 | if 1e-2 is the best |
| `nadamw_2e-3` | 2e-3 | | | if the best matrix arm leads the control by 0.015 or more |
| `nadamw_5e-4` or `nadamw_4e-3` | 5e-4 or 4e-3 | | | the same, on the better side |
| `aurora_<rate>` | | Muon's best rate | 1e-3 | if the lead is 0 or more and there is no PASS without it |

**An arm runs only while it can change the word.**

- Another rate of NAdamW can only make the lead smaller. So below 0.015 against the control alone it is STOP, and NAdamW needs no training.
- NAdamW gets three rates like Muon before anything can pass. Otherwise the control would be tuned less.
- In our records Aurora was at most 0.015 ahead of Muon. So it cannot reach the line when Muon is behind NAdamW, and it is not needed when Muon passes alone.
- On 60 drawn cases the first word is always the one that all arms together give, if Aurora's lead over Muon stays below that 0.015 and each optimizer
  has a single best rate (`tests/test_optimizer_arms_tool.py`).

- **Matrix group:** the 48 matrices of the blocks and the 33 of the smolgen generators, 82% of the net's numbers
  (`--matrix-optimizer-scope block_all_smolgen`).
- **Other tensors:** the same NAdamW step as in the control (`--aux-optimizer nadamw`).
- **Aurora:** wide matrices take the plain polar factor, as published (`--aurora-wide-polar`). Two rounds with exponent 0.5 and momentum 0.95, also as
  published. Its polar factor comes from our 12 quintic steps, not from the 12 published ones.
- **An arm whose gradient is not finite has lost.** The others go on.

**Identity first.** The control's first window is trained again on the test's code. If its losses, its weight norms and its rows equal the banked ones to
the last digit, BN's nets are the control. If not, the control is trained anew.

## The rule

**The one yardstick:** the policy loss of the averaged net (EMA 0.996) on the 29,940 held-out rows of generations 488 to 495, which no arm trains on. Best
matrix arm against best NAdamW arm; 95% interval by games.

| Word | After 18 windows |
|---|---|
| **PASS** | lower by **0.030** or more, the interval above **0.020**, and the value loss not worse by more than **0.004** |
| **STOP** | lower by less than **0.015** |
| **LONGER** | everything else: these two arms go on to window 36 (4,835 updates) |

After 36 windows: **PASS** from **0.020**, with the same limit on the value, else **STOP**.

- For scale: BN's larger net was 0.0365 lower after 71 windows, and that was worth +38 Elo in a direct match.
- **PASS** earns a proposal for a second session on the mature line. It changes no line and no rate; that is the owner's decision.
- **STOP** closes Muon and Aurora for this loop, also for new nets.
- **Reported only, after a PASS, if wanted:** Aurora at Muon's best rate, if it was not needed, to choose the optimizer for the second session; and
  `muon098_7e-3`, the published Go setting (momentum 0.98). They cannot change the word.

**The deciding command:** `<python> -IBu oa_tool.py read --run <run> --inputs <inputs> --out <run>/decision.json`

Tool: [`oa_tool.py`](source/2027-01-01-optimizer-arms/oa_tool.py.txt), sha256 `8bafa4cafa53fad3afa7b49acee5705734f977c673de7853f6553b20f077912e`. It does only the step that is due, so no arm can be added after
a loss was seen. `read` says INVALID when an arm did not make the planned updates, saw other rows or another order, trained on a held-out row, or when its
live optimizer was not the one in the table (rule, matrix count, momentum, rates).

## How to run it

1. **No card, before the pause.** Copy the tool, `bn_tool.py` and `gr_tool.py` side by side. Then `plan --bank <BN's folder>`, `sources`, and `setup` for
   every arm that can become due. Each setup hashes 36 generations of rows.
   The first took 3 min 20 s, the next 1 min 20 s [measured on the processor with the real bank]. An arm that was not set up is set up in the session, on
   card time. The checkout must stay at its commit after the setups: each one seals it.
2. **On the card, in a planned pause of the line:** `session`. It takes the steps in the registered order and ends with the reading.
   - **In one piece or in parts.** `session --arms N` ends after N trainings, before the next one begins. The same command later goes on there, with the same
     result: each window starts from sealed files.
   - A file `HOLD` in the run's folder ends it after the running window, in half a minute to a minute and a half. Take the file away and give `session` again.
   - **It needs the card alone.** The GPU gate refuses it beside the line, and the line beside it.

**Card time in a quiet hour [calculated].** BN's 18 windows took 20 minutes on a busy machine: 12 for the updates, 8 for loading, held-out readings and saving.
An arm takes about 13 minutes with NAdamW, 17 to 22 with Muon, 22 to 30 with Aurora.

| How it ends | Card time |
|---|---:|
| STOP, Muon behind the control | about 1 h |
| STOP after Aurora too | 1 h 20 min to 1 h 40 min |
| PASS by Muon alone | about 1 h 30 min |
| Close: Aurora as well | 1 h 45 min to 2 h 10 min |
| LONGER | 20 to 45 min more |

- On a busy machine about half as long again.
- The speeds of Muon and Aurora (4.2 and 2.8 updates a second against 7.4) were measured with 48 matrices. With 81 they are a guess.
- If the control's first window is not the banked one, the control is trained again: 13 minutes more. BN ran on Python 3.10 with torch 2.10.0+cu128; on
  another torch expect that.

**Memory.**

| | Need | From |
|---|---:|---|
| The card, for the training | about 5 GB, **plan 8** | `ours` took at most 4,540 MiB for a pass ([2026-12-23](2026-12-23-two-link-nets.md)) [measured with NAdamW]; Muon and Aurora [guess] |
| The card in all, with the desktop | 6.4 GB with NAdamW | the same net on [2026-12-12](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) [measured] |
| The machine's memory | **plan 20 GB** | 17 to 19 GB for a window of a [larger run](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md); here a window is one generation of about 71,000 rows |
| Disk | about 5 GB, and the 5 GB of BN's rows are read | [calculated] |

The log gives the real peaks of both memories after each window (`card_peak_mib`, `ram_peak_mib`).

**If it breaks,** `session` goes on at the first window that was not sealed. Nothing outside its own folder is written. The folder can go after the verdict.
There is nothing to roll back.

## What it cannot show

- **One seed for each arm.** Supervised runs of ours from new weights scattered by about 0.019 in policy loss between seeds. Here all arms share the first
  weights and the order of the rows, which should help [guess]. So a lead just above 0.030 can still be chance; the neighbouring rates show whether the
  curve is smooth.
- **The best of three to five matrix arms against the best of three.** That favours the matrix side a little.
- **Aurora by itself, when Muon is behind the control.** Then STOP closes Aurora without a run of its own. That rests on our earlier runs, where it was
  at most 0.015 ahead of Muon and only the feed-forward matrices or the blocks were under it.
- **The rows favour NAdamW.** Their policy targets come from the search of a line that NAdamW trained.
- **Nothing about the mature line.** There the rates are a quarter and the step noise matters more.
- **Nothing about speed.** Updates a second are reported. A slower step would have to be paid for.
- No Elo is read.

## Confounds

None planned: no game is played and no live setting changes. Jobs beside it change the time, not the numbers.
