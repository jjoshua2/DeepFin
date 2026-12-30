# 2026-12-30 · Would a longer replay window with the same two showings teach the long line more?

**PASSED OVER (2026-12-30): too little to build a sampler for.** The coordinator decided that on a CPU reading of banked nets. For a window of 16 generations about +2 to +4 Elo are to be expected, once, and at most about +7 [G, from the estimates below]. Neither a stage of the line nor an affordable replay would show that.

- **The rule was written down before the reading, and it said stop.** But a check afterwards showed that one of its two formulas gives about half of what it should. **With that corrected, window 16 straddles the limit of +5.** So stopping is a judgement and no clear verdict of the rule.
- **Nothing was played or trained,** no sampler was written, and the line was not touched.
- **Nobody has repeated or reviewed the reading.**

This is stage 2 of [the queue](2026-12-24-rl-long-line-after-2175.md#the-queue) in the plan for the time after A-2175: the second showing of a row at a random age of 1 to 16 generations, where today it always comes at 1.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed, **[R]** read in another record or study. Elo is against Stockfish at 256 searches.

## What was known

- **[Run VW](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md#vw-why-a-four-generation-window-with-replacement-at-329-updates-loses-about-35-elo)** lost 33 and 36 Elo with a window of four generations. It drew with replacement, so about a third of the rows came three times or more. A study of 2026-12-24 found over-fitting by these repeats and no sign that old targets did the harm [R]. So VW does not speak against exactly two showings.
- **One shuffled pass over four stored pools** against the same rows in their order, from the supervised net: +0.5 direct Elo [−4.8, +5.9] at 64 searches ([record](2026-11-29-rl-wide-window-from-sl-base.md#verdict-read-2026-11-29)) [R]. Other things differed there too.
- **For the policy, today's second showing teaches 0.17 [−0.03, 0.40] of what a new row teaches,** over 15 nets. **For the value it is about 1,** so there is nothing to be won for the value [R, studies of 2026-12-24, not in the repository].

A late second showing can teach more only if the net has forgotten by then what it learned by heart from the row. So the question was how fast that fades.

## The rule, written before any net was read

- **Fading:** `F(d)` is what is left at age `d` of the row's own effect on the policy loss, against ages 1 to 2.
- **Worth of a second showing at age `d`:** `R(d) = 1 − (1 − 0.17) × F(d)`, averaged over the ages 1 to W, for W = 4, 8 and 16.
- **Estimate 1, faster learning:** a generation then counts for `(1 + mean R) / 1.17` of today's. By the growth law of 160 Elo an e-fold that gives a gain after 650 generations from A-3255, a stage's length.
- **Estimate 2, less noise in training:** `(1 − mean F)` × 11 to 15 Elo, once. That is the part of the 23 to 31 Elo of all training noise [R] that an endless window could take away.
- **Both below +5 for every window up to 16: not worth it,** nothing is built. **One of them at +5 or more:** design, sampler and the plan of a replay test for that window.

The full text stands in the evidence file.

## The reading

Rows of generations 452 to 456 of [run VP](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md)'s line A, which has today's recipe. 3,500 trained rows and 2,808 held-out ones, scored by the averaged nets of eleven later generations, 454 to 495. A row's own effect is the change of its loss since net 451, minus the same change on held-out rows. In brackets 95%, drawn anew by game.

| Generations since the row was new | Own effect on the policy loss, nats [M] | Left of it |
|---|---:|---:|
| 1–2 | −0.142 [−0.157, −0.127] | 1 |
| 3–4 | −0.149 [−0.164, −0.133] | 1.05 [0.97, 1.12] |
| 5–7 | −0.129 [−0.145, −0.112] | 0.91 [0.81, 1.00] |
| 8–10 | −0.109 [−0.126, −0.090] | 0.76 [0.66, 0.87] |
| 11–13 | −0.097 [−0.117, −0.078] | 0.68 [0.56, 0.81] |
| 14–17 | −0.088 [−0.105, −0.070] | 0.62 [0.51, 0.73] |
| 18–24 | −0.088 [−0.108, −0.068] | 0.62 [0.49, 0.76] |
| 25–32 | −0.053 [−0.072, −0.034] | 0.37 [0.25, 0.50] |
| 33–43 | −0.058 [−0.077, −0.039] | 0.41 [0.28, 0.53] |

- **It fades slowly.** After 14 to 17 generations about 60% is still there.
- **A check:** rows that a net has not been shown yet read +0.012 [−0.005, +0.029], so nothing, as they should.
- **For the value** the own effect is small from the start, −0.011 [−0.018, −0.005], and its fading cannot be read.

## What that is worth

| Window, generations | Estimate 1, at 160 Elo an e-fold | The same at 75 | Estimate 2 by the rule | Estimate 2, corrected afterwards |
|---:|---:|---:|---:|---:|
| 4 | +0.6 | +0.3 | +0.3 to +0.4 | +1.4 to +3.2 |
| 8 | +1.7 | +0.8 | +1.0 to +1.3 | +2.4 to +4.5 |
| 16 | +3.8 [2.9, 4.8] | +1.8 | +2.3 to +3.1 | **+3.4 to +6.7** |

All [C]. The two estimates look at the same effect from two sides and must not be added.

- **For window 16** a second showing would teach the policy about 0.34 of a new row where today's teaches 0.17, so a generation would count for 1.15 of today's.
- **By the rule as written both stay below +5,** so it says stop.
- **The correction:** the rule took the noise that goes away to be in proportion to the fading. A toy, a linear net with noisy labels, says that it is more: 14 to 21% of the standing noise for window 16 and not about 10%. The toy ran after the reading, and of its four learning rates the two were then taken that fade most like the real net. With a target that moves, the gain is at the lower end but keeps its sign.
- **The corrected numbers are upper bounds.** They take the net's whole movement in a generation for noise, 24 to 32 Elo at today's movement, and a part of it is learning.
- **Estimate 1 is on the high side too:** it counts all strength as policy. Its interval holds only the draw of the games. Over the range of 0.17, −0.03 to 0.40, the +3.8 becomes +5.7 to +2.3.
- **75 Elo an e-fold is the most that form B can have,** because it begins only when a reading of the line is below +30.

## Why it is passed over

- **A stage cannot show it.** One reading has a standard deviation of 10.7 Elo, and only about +27 is seen in four cases of five [C].
- **The stages' own rule takes a part of it back.** If the change is worth +3 and the line gains +5 by itself, the stage reads below 0 and goes BACK in 23% of cases, and the line's own gain goes with it. Against a bridge about +1 is left, or +3 if the change is worth +5 [C].
- **A test costs about as much as it can bring.** Training and a match that would see such a gain take about 5.5 card hours, or 100 generations: 2 to 5 Elo [C].
- **It mostly makes learning faster,** and that is worth least when growth has died, which is when form B begins.
- **The work is not small:** the sampler, the count of showings (it is carried on from one earlier generation only), the reading ahead, the packer and the claims.

## What was not measured

- **Strength.** No game was played.
- **The step from "forgotten" to "teaches more".** It is inferred. The direct check would be how much a third showing teaches at ages of 16 to 40 generations.
- **The fading after a single showing,** which is what the change would act on. In the line every row has had its second showing after one generation, so the table is about rows shown twice.
- **Today's net.** The nets are from generations 454 to 495, the line stands at 2,300. The recipe is the same, and the net's movement in a generation is too: 0.031 against 0.029 at 600 [M].
- **Another line, seed or start.** It is one line and five generations of rows, and the high ages come from the latest nets only.
- **Windows above 16.** They would give more by the same estimates. For 32, estimate 1 is about +6.5, or +3.1 at 75 Elo an e-fold [C afterwards, from the table and not from the rule's straight line].

**How it was read:** the table was looked at twice before all eleven nets were in, with four and with eight of them. Neither the list of nets nor the rule was changed after that.

## What would bring it back

Nothing is planned, and no rows are held back for it. The queue's row stays as registered. A replay test would need about 64 generations with their rows, about 11 GiB, and a record of its own.

## Files

- [`reading.json`](source/2026-12-30-late-second-showing/reading.json): the rule as it was written, both tables of fading, all estimates, the toy's runs, and the sha256 of the banked files. Its own sha256 is `64a8c2ad6f452f83ecb26d79e9f25af9343d0ec501767f27cfa80ea2a484fc37`.
- The loss of every row with its game and generation, and the programs, lie in the bank `LATE-SHOWING-20261230`, outside the repository.
- `tests/test_late_second_showing_record.py` ties the tables to the evidence file and calculates the estimates again.
