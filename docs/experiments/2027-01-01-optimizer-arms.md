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
| `aurora_<rate>` | | the best of Muon's three | 1e-3 | always |
| one further matrix rate | | see below | 1e-3 | if the better of Muon and Aurora is within 0.015 of NAdamW, ahead or behind |
| `nadamw_2e-3` | 2e-3 | | | if the better of Muon and Aurora leads the control by 0.015 or more |
| `nadamw_5e-4` or `nadamw_4e-3` | 5e-4 or 4e-3 | | | the same, on the better side |

- **All three optimizers always run.** Aurora has its own run also when Muon is behind the control. *(Changed on 2027-01-02, before any launch. The first
  version left Aurora out then, on the word of the earlier runs that this test calls unfair.)*
- **NAdamW's two other rates run only if they can change the word.** They can only make the lead smaller, so below 0.015 it is STOP without them. Nothing can
  pass before NAdamW has had three rates.
- **The further rate goes to the better of the two,** once, and "NAdamW" in its condition is the best rate of NAdamW run so far.
  - If Muon's best rate lies between two others, it goes towards the side on which Muon did better: a whole step for Aurora (half or twice the rate), half a
    step for Muon (1.8e-3, 3.5e-3 or 7e-3), whose whole step has been run.
  - If Muon's best rate is the lowest or the highest of its three, it goes one step further out. Then it runs also from further behind than 0.015, because
    the curve was still falling.

**How sure is a single matrix rate? Not sure enough to call a loss.**

- **What the matching says [calculated].** These matrix rates make a step as long as NAdamW's at 1e-3, from the optimizer state that the NAdamW arm of
  12-10 stored:

  | | 48 block matrices | 33 smolgen matrices |
  |---|---:|---:|
  | Muon | 4.8e-3 | 4.9e-3 |
  | Aurora | 3.7e-3 | 4.6e-3 |

  The review repeated it on the control of run BN after 71 windows, which began from new weights: 4.9e-3 and 5.1e-3 for Muon, 3.8e-3 and 4.6e-3 for Aurora.
  One exception: the eight smolgen matrices of 256 x 2048, 26% of the net, would need about 1.1e-2.
- **What it does not say.** An equally long step is not the best step. And neither optimizer has ever trained our smolgen matrices.
- **What a wrong rate costs.** In our supervised runs of May 2026 with Aurora (feed-forward matrices only, one run a rate) the best matrix rate was 6e-3.
  Half of it was 0.025 worse in policy loss, one and a half times it 0.03 worse. That is more than the 0.015 that separates STOP from the rest. Two seeds
  differ by about 0.019, so these costs are rough.
- **So I expect the best rate within a factor of two of 5e-3 for both [guess].** Muon's three rates cover that. Aurora has one rate of its own, borrowed from
  Muon, and a second one if it is the better of the two and close.

**In all arms:**

- **Matrix group:** the 48 matrices of the blocks and the 33 of the smolgen generators, 82% of the net's numbers
  (`--matrix-optimizer-scope block_all_smolgen`).
- **Other tensors:** the same NAdamW step as in the control (`--aux-optimizer nadamw`).
- **Aurora:** wide matrices take the plain polar factor, as published (`--aurora-wide-polar`). Two rounds with exponent 0.5 and momentum 0.95, also as
  published. Its polar factor is computed in fp32, as published (`--aurora-polar-dtype fp32`), and not in bf16, our default on the card. One thing stays ours:
  the 12 quintic steps, where the published code has 12 cubic ones. On the momentum of eight matrices of run BN's control, the cosine between our
  update and the published one was 0.970 to 0.9999 in bf16 and 0.994 to 1.0000 in fp32 [measured in the review].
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
- **PASS** earns a proposal: a second seed of the two best arms, which is cheap, and then a second session on the mature line. It changes no line and no rate;
  that is the owner's decision.
- **STOP** says that no lead of 0.03 or more is likely for the better of the two, with the recipe tested here. It is not followed up now: no second session, and
  no new test without new evidence. It does not show that neither optimizer can ever help here, and it does not close Aurora alone. "What it cannot show" says
  how often a real lead would be stopped.
- **Reported only, after a PASS, if wanted:** `muon098_7e-3`, the published Go setting (momentum 0.98). It cannot change the word.

**The deciding command:** `<python> -IBu oa_tool.py read --run <run> --inputs <inputs> --out <run>/decision.json`

Tool: [`oa_tool.py`](source/2027-01-01-optimizer-arms/oa_tool.py.txt), sha256 `03fc0d4020be60e872b819c1395d82ba859d99da431b252318f49ff867fdfd03`. It does only the step that is due, so no arm can be added after
a loss was seen. `read` says INVALID when an arm did not make the planned updates, saw other rows or another order, trained on a held-out row, or when its
live optimizer was not the one in the table (rule, matrix count, momentum, rates).

## Further rates of Aurora, report only

*Added on 2027-01-02, after the setups and before any arm was trained.* The session gives Aurora one sure run, at the rate borrowed from Muon. So that Aurora is
not left with that, it gets half and twice that rate afterwards.

- **When:** the session ends with STOP; or its first reading was LONGER with Muon as the better one, whatever the second reading says. Not after any other PASS,
  and not when `read` says INVALID.
- **Which:** half the borrowed rate first, because the step matching puts Aurora a little below Muon; then twice. A rate that the session has run is not run again,
  so only one is left when Aurora had its further rate.
- **It decides nothing.** The session's word stays, and `decision.json` is not written. Whatever Aurora shows here comes from more tries than the other two had
  and was looked at after the word. A lead of 0.030 or more would be the reason for a new registered test with new seeds, not a PASS.
- **Same conditions as in the session:** the same first weights, rows and updates, the same held-out rows, the same checks of every window.
- **Cost:** 25 to 30 minutes of the card for one rate, 45 to 60 for both, in a quiet hour [calculated]. The session measures Aurora's real speed. All six rates of
  Aurora are set up before the session.
- **How:** [`oa_extra.py`](source/2027-01-01-optimizer-arms/oa_extra.py.txt), sha256 `a1f66d98958715a0e8d4f595601394fa4e087a4528dc3326b6fb3127c29bc30c`, beside the unchanged
  `oa_tool.py`, whose commands it calls. It trains in the folders of these arms and writes `extra_aurora.json`.

`<python> -IBu oa_extra.py run --pin <pin> --inputs <inputs> --run <run> --device cuda` (`--arms 1`: one rate, then the report; the same command goes on)

## How to run it

1. **Before the pause, with the processor's Python,** one whose torch is the processor's build. Copy the tool, `bn_tool.py` and `gr_tool.py` side by side. Then
   `plan --bank <BN's folder>`, `sources`, and `setup` for **all 19 arms that can become due:**
   - NAdamW: 1e-3, 2e-3, 5e-4, 4e-3.
   - Muon: 6.25e-4, 1.25e-3, 1.8e-3, 2.5e-3, 3.5e-3, 5e-3, 7e-3, 1e-2, 2e-2.
   - Aurora: 6.25e-4, 1.25e-3, 2.5e-3, 5e-3, 1e-2, 2e-2.
   - **Every setup must print `starts_from_the_banked_weights` true.** The session starts only then.
   - **Why this Python:** a setup draws the new weights with a torch optimizer. Under a CUDA build that opens the card's device even when the card is hidden,
     and the running line would be refused the card. `setup` refuses such a Python.
   - **The result is the same.** Run BN's control was made in this way: set up with torch 2.14.0+cpu, trained with 2.10.0+cu128. Each setup compares its new
     weights with the control's bit for bit, and `read` says INVALID if they differ.
   - **No setup is left for the session.** It would draw the weights with the card's torch 2.10, and nobody has shown that this draws the same ones. If it does
     not, the whole run is INVALID at the end. Should `muon098_7e-3` be wanted after a PASS, it is set up in the same way first.
   - Each hashes 36 generations of rows: 3 min 20 s for the first, 1 min 20 s for the next [measured on the processor with the real bank]. So about 28 minutes
     for all [calculated].
   - The checkout must stay at its commit after the setups: each one seals it.
2. **In a planned pause of the line, with the card's Python:** `session`. It takes the steps in the registered order and ends with the reading.
   - **In one piece or in parts.** `session --arms N` ends after N trainings, before the next one begins. The same command later goes on there, with the same
     result: each window starts from sealed files.
   - A file `HOLD` in the run's folder ends it after the running window, in half a minute to a minute and a half. Take the file away and give `session` again.
   - **It needs the card alone.** The GPU gate refuses it beside the line, and the line beside it.

**Card time in a quiet hour [calculated].** BN's 18 windows took 20 minutes on a busy machine: 12 for the updates, 8 for loading, held-out readings and saving.
An arm takes about 13 minutes with NAdamW, 17 to 22 with Muon, 22 to 30 with Aurora.

| How it ends | Card time |
|---|---:|
| STOP, Muon and Aurora clearly behind | 1 h 20 min to 1 h 45 min |
| STOP after the further rate | 1 h 35 min to 2 h 15 min |
| PASS after NAdamW's two other rates | 1 h 45 min to 2 h 10 min |
| Everything: the further rate and NAdamW's two | 2 h to 2 h 40 min |
| LONGER | 20 to 45 min more |

- On a busy machine about half as long again.
- The speeds of Muon and Aurora (4.2 and 2.8 updates a second against 7.4) were measured with 48 matrices. With 81 they are a guess, and Aurora's was
  measured in bf16: in fp32 it will be slower.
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
  weights and the order of the rows, which should help [guess]. Nobody has measured the scatter for that.
  - **How often the first reading would say what** [calculated in the review: the tool's own rule on 2,000 drawn cases a cell; both optimizers equally good,
    their best rate within a factor of two of 5e-3, and 0.012 lost at twice or half of it]. STOP / LONGER / PASS in %:

    | Scatter of one run | No lead | True lead 0.020 | True lead 0.030 |
    |---|---:|---:|---:|
    | 0.0007 (run GR, a mature net) | 100 / 0 / 0 | 0 / 100 / 0 | 0 / 66 / 34 |
    | 0.005 | 98 / 2 / 0 | 10 / 81 / 9 | 0 / 39 / 61 |
    | 0.0134 (two seeds 0.019 apart) | 75 / 20 / 5 | **24** / 41 / 34 | **8** / 33 / 59 |

  - So at the largest scatter a true lead of 0.030 is stopped in 8% of cases and one of 0.020 in 24%.
  - **The interval does not cover this scatter.** It covers the held-out games only, about 0.004 either way in run BN. At a lead of 0.030 the condition "above
    0.020" then decides nothing.
- **The other tensors' rate under Muon and Aurora.** It stays at 1e-3. If NAdamW's best rate is another one, only NAdamW has had its other tensors tuned.
- **NAdamW beyond 5e-4 and 4e-3.** It gets no further rate there, while Muon and Aurora do. A PASS against one of these two should be read with that in mind.
- **The best of four or five matrix arms against the best of three.** That favours the matrix side a little.
- **Aurora alone.** The test asks whether the better of the two beats NAdamW. Aurora gets a second rate only when it is the better one. Whenever Muon is, also
  when it is close, Aurora has had only the rate borrowed from Muon.
  - So a lead that only Aurora has is stopped more often than one that only Muon has: at a true lead of 0.030 in 24% against 12% of cases, at 0.020 in 44%
    against 30%. [Calculated in the review: 2,000 drawn cases each, Aurora's best rate 0.77 to 0.90 of Muon's, 0.012 lost at twice or half the best rate,
    scatter of one run 0.0134. With the costs of a wrong rate of May 2026 it is 36% against 18% at 0.030.]
  - The reading gives Aurora's loss beside Muon's at the same rate. A STOP with Aurora ahead there leaves Aurora open. The further rates above show more of
    its curve.
- **The rows favour NAdamW.** Their policy targets come from the search of a line that NAdamW trained.
- **Nothing about the mature line.** There the rates are a quarter and the step noise matters more.
- **Nothing about speed.** Updates a second are reported. A slower step would have to be paid for.
- No Elo is read.

## Confounds

None planned: no game is played and no live setting changes. Jobs beside it change the time, not the numbers.
