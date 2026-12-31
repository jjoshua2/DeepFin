# 2026-12-30 · Would a longer replay window with the same two showings teach the long line more?

**PASSED OVER as a stage of form B, for now (2026-12-30).** The coordinator decided that on a CPU reading of banked nets. By its estimates a window of 16 generations gives about +2 to +4 Elo after one stage of 650 generations by faster learning, or +3.4 to +7.7 one time by less noise, corrected afterwards and an upper bound [C]. The faster learning grows for as long as the change stays: about +7 to +15 after 14 days, and +2.5 in a line that stands. No reading of a stage would show it, a replay test could show the one-time part but not the faster learning, and the stages' own rule can take the gain back.

- **This does not show that a longer window brings little.** Others hold far longer ones, and for 32 generations the estimate of faster learning, carried on beyond the rule, lies above the rule's limit.
- **The rule was written down before the reading, and it said stop** for windows up to 16. But one of its two formulas gives only about half of what it should, as a check showed afterwards. **With that corrected, window 16 straddles the limit of +5.** So stopping is a judgement and no clear verdict of the rule.
- **Nothing was played or trained,** no sampler was written, and the line was not touched.
- **Nobody has run the nets again.** A review has calculated the tables again from the stored losses of every row, with a program of its own, and found the same.
- **[What would reopen it](#what-would-reopen-it):** as a way to learn faster in form A, or together with the next change of the recipe.

This is stage 2 of [the queue](2026-12-24-rl-long-line-after-2175.md#the-queue) in the plan for the time after A-2175: the second showing of a row at a random age of 1 to 16 generations, where today it always comes at 1.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed, **[R]** read in another record or study. Elo is against Stockfish at 256 searches.

## What was known

- **Where the idea comes from:** a study of the literature of 2026-12-24, not in the repository. It proposed a replay test with the second showing at a random age of 1 to W generations, for **W = 16 or 32** [R]. The queue and the rule below took only 16.
- **What others hold.** KataGo's published rule ([arXiv 1902.10565](https://arxiv.org/html/1902.10565v5), appendix C) gives a window of **about 245 generations at A-2300** and 317 at A-3255, with our 70,260 rows a generation [C]. A published chess run (arXiv 2609.37447) held 24 to 80 [R]. We hold two.
- **That is practice and no proof.** By that study no outside project has tested the window alone, later nets fit the rows of old generations worse, and the sign is open [R]. KataGo's paper names one informal test: a run with fewer rows over-fitted until its window was doubled.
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

| Window, generations | Estimate 1 after a stage, at 160 Elo an e-fold | The same at 75 | Estimate 2 by the rule | Estimate 2, corrected afterwards |
|---:|---:|---:|---:|---:|
| 4 | +0.6 | +0.3 | +0.3 to +0.4 | +1.0 to +3.2 |
| 8 | +1.7 | +0.8 | +1.0 to +1.3 | +2.4 to +4.5 |
| 16 | +3.8 [2.9, 4.8] | +1.8 | +2.3 to +3.1 | **+3.4 to +7.7** |

All [C]. The two estimates overlap, nobody knows how far, so they are not added.

- **For window 16** a second showing would teach the policy about 0.34 of a new row where today's teaches 0.17, so a generation would count for 1.15 of today's.
- **By the rule as written both stay below +5,** so it says stop.
- **The correction:** the rule took the noise that goes away to be in proportion to the fading. A toy, a linear net with noisy labels, says that it is more: 14 to 24% of the standing noise for window 16 and not about 10%. The toy ran after the reading. It has four learning rates, and which of them fade like the real net depends on where the comparison begins: from age 4 on the two lowest, from ages 1 to 2 on the second and the third. The range covers these three. With a target that moves, the gain is at the lower end but keeps its sign.
- **The corrected numbers are upper bounds.** They take the net's whole movement in a generation for noise, 24 to 32 Elo at today's movement, and a part of it is learning.
- **Estimate 1 is on the high side too:** it counts all strength as policy. Its interval holds only the draw of the games. Over the range of 0.17, −0.03 to 0.40, the +3.8 becomes +5.7 to +2.3.
- **It also hangs a little on the way of averaging.** The rule does not say how `F` is averaged over the ages. The program took a straight line through the ages 1 to 17. With the steps of the table the +3.8 is +3.5, with a line through all ages +2.3.

### Over time

**Estimate 2 comes once. Estimate 1 is faster learning, and grows for as long as the change stays.** Window 16 from A-3255, at 436 generations a day [C]:

| Growth of the line, Elo an e-fold | After a stage of 650 | After 14 days | In the end |
|---|---:|---:|---:|
| 160, the law | +3.8 | +14.6 | +22 |
| 75, the most that form B can have | +1.8 | +6.8 | +10 |
| 27, a line that stands and gains +5 a stage | +0.7 | +2.5 | +4 |

Form B has at most 75, because it begins only when a reading of the line is below +30.

### Windows above 16

**For window 32 estimate 1 is +6.5 after a stage at 160 Elo an e-fold, above the rule's limit of +5,** and +3.1 at 75. After 14 days it is +24 and +11 [C]. This is an extrapolation: the rule names no window above 16, and the shares left were interpolated between the ages of the table. So "too little for a stage" is said of window 16 and not of every longer window.

## Why it is passed over

- **No reading of a stage can show it.** One reading has a standard deviation of 10.7 Elo, and only about +27 is seen in four cases of five [C].
- **The stages' own rule can take it back.** If the change is worth +3 at the end of its stage and the line gains +5 by itself, the stage reads below 0 and goes BACK in 23% of cases. Then the line's own gain is lost, and with the change all that it would have brought later. Against a bridge about +1 is left at that moment, or +3 if the change is worth +5 [C].
- **A replay test could show the one-time part, but not the faster learning.** Two arms with two seeds over 48 generations are 54,720 updates, 2.1 card hours. A match of 2,800 pairs, 2.9 to 3.5 hours, sees +10 direct Elo, about +5 against Stockfish, in four cases of five. Of estimate 2's range it would see +3.4 in 54% of cases, +4.9 in 80% and +7.7 in 99%, if that gain came within the 48 generations. The faster learning would be worth only about +0.5 by then, so a null result would leave it open [C]. The updates a second, the time of a match and two direct Elo for one against Stockfish are taken from the studies of 2026-12-24 [R], the updates a generation from the line [M]. The error of the match, ±20.3 for 400 pairs, is the author's own figure. The studies have ±22, and with that the three cases are 48, 75 and 98%.
- **The price of a test is not the reason.** Its 5 to 5.6 hours are about 100 generations, paid once: 2.3 to 4.8 Elo at A-3255, of which 0.8 to 1.7 are left after 14 days [C]. That is less than estimate 1 gives by then.
- **It mostly makes learning faster,** and that is worth least when growth has died, which is when form B begins.
- **The work is not small:** the sampler, the count of showings (it is carried on from one earlier generation only), the reading ahead, the packer and the claims.

## What was not measured

- **Strength.** No game was played.
- **The step from "forgotten" to "teaches more".** It is inferred. The direct check would be how much a third showing teaches at ages of 16 to 40 generations.
- **The fading after a single showing,** which is what the change would act on. In the line every row has had its second showing after one generation, so the table is about rows shown twice.
- **Today's net.** The nets are from generations 454 to 495, the line stands at 2,300. The recipe is the same, and the net's movement in a generation is too: 0.031 against 0.029 at 600 [M].
- **Another line, seed or start.** It is one line and five generations of rows, and the high ages come from the latest nets only.
- **Ages above 43 generations,** and so nothing for windows much longer than 32.

**How it was read:** the table was looked at twice before all eleven nets were in, with four and with eight of them. Neither the list of nets nor the rule was changed after that. By the author's own files the rule was last changed at 14:29 and the first net's losses were written at 14:34. Nobody else can check that.

## What would reopen it

- **As a way to learn faster in form A.** There the line grows, and the gain adds up over a long run. With all strength counted as policy, window 16 would be like a loop 1.15 times as fast, and it costs no card time.
- **Together with the next change of the recipe,** which needs a new table and tests of its own in any case.
- **The first step would need no card:** how much a third showing teaches at ages of 16 to 40 generations. It takes rows and raw nets that are held back from the packer, and nobody holds any back now. Windows of 32 and more belong in the same question.
- **A replay test** would need about 64 generations with their rows, about 11 GiB, and a record of its own.

Nothing of this is planned. The queue's row stays as registered.

## Files

- [`reading.json`](source/2026-12-30-late-second-showing/reading.json): the rule as it was written, both tables of fading, all estimates, the toy's runs, and the sha256 of the banked files. Its own sha256 is `797f2751d1aeb06e5b4c9fdcad1e8ee4343a61ea9c9dca0b638099637b234f19`.
- The loss of every row with its game and generation, and the programs, lie in the bank `LATE-SHOWING-20261230`, outside the repository.
- **Not banked: the inputs of the rows,** 176 MB. The reader `read.py` opens that file but uses only the four columns that `keys.npz` keeps, so the tables can be calculated without it. To run the nets again, `fade.py rows` draws the same rows by its seed, for as long as run VP keeps the rows of generations 452 to 456.
- `tests/test_late_second_showing_record.py` ties the tables, and the numbers that carry the decision, to the evidence file, here and in the plan and the index.
