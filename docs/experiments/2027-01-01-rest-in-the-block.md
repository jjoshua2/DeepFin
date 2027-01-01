# 2027-01-01 · A rest of the card as a setting of the block

**Built, off, not on the card yet.** A table can ask for it with `block.rest_s`. None does. A table, a pin and proofs on the card come later, with a record of their own.

**What it does:** after the last work of each generation nobody gives the card work for so many seconds, neither the trainer nor the players of the next generation. Reading the rows goes on. It changes no game, no row, no net and no order.

Numbers are marked **[M]** measured, **[C]** calculated, **[G]** guessed. None of them has been checked by anybody but the author.

## Why

[The coin test](2027-01-01-rl-long-line-card-rest.md#verdict) ended with HOLDS: of 20 learn steps after a rest of about 27 s none was slow, of the 20 others 17 were [M]. Its rests were made from outside, by holding the supervisor. That record names `block.stays = "after_first_update"` as the form meant for the next pin, and says that it was not tried.

**That setting would rest the card for only about 17 s [C].** So this one was built.

| Part of that rest, at places 2 to 12 | Seconds, median [M] | Taken from |
|---|---:|---|
| last work to the seal | 2.6 | places 2 to 11 |
| seal to the trainer's build, no players at work | 11.8 | place 1 |
| build to the first update, no players at work, the trainer stays | 2.6 | place 12 |

They come from the stamps of 781 generations of `LV`, A-2176 to A-2956. In the same record a slow learn step followed 46 % of 54 rests of 10 to 20 s, and 13 % of 72 rests of 20 s and more [M]. The coin test is part of both counts.

## How it works

- **The rest begins with the last work:** the last record of the generation's players, or the end of the learn step beside them if that came later.
- **The trainer's build touches the card.** The net and the optimizer go there, and the held-out rows are read before the first update. So the trainer waits before its build, and not only before its first update. What comes before, the seal, the audit and the rows, needs no card and goes on.
- **The players** begin when the rest is over, where `stays` lets them begin at the seal. At place 1, and everywhere with `after_first_update`, they begin after the first update as before, and so later still.
- **It is the same at every place of a block.** Place 12 has no players after it, and place 1 has a new trainer.
- **Without `rest_s` nothing differs.** A table that does not name it has the same digest as before.
- **Refused:** a value outside 1 to 60, a part of a second, and a table without `stays`.

## What does not carry over from the coin test

**With `rest_s` the trainer and the next players begin at the same moment. No record has seen that yet.**

| From the last work to ..., median of 20 seals [M] | the next players | the trainer's build |
|---|---:|---:|
| coin test, with a rest | 27 s | 45 s |
| coin test, as always | 4 s | 21 s |
| `rest_s` = 27 | 27 s | 27 s [C] |

- **In the 602 other seals of the record** the build came 14 to 26 s after the players had begun, and never closer [M].
- **So the card is idle for as long as in the coin test, and what follows is different:** the players load their net while the trainer is made.
- **In the coin test the supervisor's own work came later too.** Here only the card's work waits. That test could not separate the two.

Whether the slow learn steps stay away in this form has to be measured on the card. If they do not, the next thing to try is a trainer that waits some 18 s longer than the players. In a quiet spell that costs little, because in `LV` the learn step is done about 35 s before the play [M, means]. In `LY`, whose play is meant to be shorter, there is less room.

## What proves that it takes effect

- **The record of every learn step** says under `card_rest` when the last work was, when the trainer went on, how long the card had rested, and how much of that the trainer waited.
- **The audit does not believe it.** It takes the last work from the players' own records and from the learn step before, and refuses a trainer that began too early. In the next generation it refuses a player that began too early, by what the players say themselves. Both lengths stand in the generation's row, and the supervisor prints them.
- **It allows one second,** because several processes read a clock that the system may set. A rejected generation ends its link, and a rest changes no bit. In the 50.7 hours of `LV`'s stamps that clock was never set by more than 0.1 ms [M]. If it is set back by less than the rest, the wait is as much longer, and nothing is rejected.
- **A tiny line on the processor** made a block of twelve with a rest of 4 s, by the real supervisor, conductor and job. At each of the twelve places the trainer began 4.10 to 4.29 s after the last work, and at the eleven with a next play its first player 4.07 to 4.96 s after it, by their own times [M]. Every bit is that of a job for each generation. Without the setting every rest in the tiny line was shorter than 4 s.

**What the processor cannot show** is whether the driver does anything of its own in those seconds. Of ours, an idle player says once what memory it holds, and then only waits. The job seals, audits and reads the rows.

## What it costs, and what it gives

**In a bad spell a rested place was 34 s shorter, from seal to seal, the rest included** [M, by least squares over the 40 seals of the coin test, standard error about 12 s]. Its own record gets 32 s from pairs of the same seals, with a range of 13 to 50 s. Both are for the coin test's form, and not for this one.

**In a quiet spell a rest of 27 s only costs time** [C]:

| Place | Costs | Why |
|---|---:|---|
| 2 to 11 | 23 s each | the next play begins 24 s after the seal in place of 1 s. With a quick learn step the play is what the cycle waits for: 168 s, and the learn step is done 133 s after the seal [M, means] |
| 1 | 13 s | the trainer's build waits |
| 12 | nothing | the players' ends take longer than the rest [M] |

**That is 20 s a generation, about a tenth.** A slow learn step costs 60 s [M]. So a rest pays only where it takes away more than about 38 of 100 slow steps [C].

`LY`'s shorter play changes little here: as long as the play is the longer part, the cost stays the same.

## Could the run switch it by itself?

**Yes, and I recommend it as the next step. It is not built.** A rest changes no bit, so a rule may depend on the clock without changing any result.

**The rule: after a learn step that was slow, rest at the next three seals.** Slow is what the coin test called slow: more than 25 s from the last update to the receipt, or more than 115 s from the first update to the last. The fourth seal has no rest again, and its learn step shows whether the spell is over. Without such a look nobody could know, because a rest hides what it prevents.

Seconds for each later place [C, a simple model with the shares from the records; the calm and the quiet spell are assumed]:

| Spell, slow without a rest | never | always | the rule |
|---|---:|---:|---:|
| as since A-2729, 85 % | 228 | 203 | 208 |
| `LV` as a whole, 75 % | 222 | 206 | 209 |
| line `LS`, 43 % | 203 | 206 | 203 |
| calm, 10 % | 183 | 206 | 188 |
| quiet, none | 177 | 200 | 177 |

- **It keeps about four fifths of the gain in a bad spell,** and costs nothing in a quiet one.
- **What it needs:** each record has to say whether a rest was due and why, and the audit has to work that out again from the generations before. A new block has to read the state from there, too.
- **Until then** a table with a fixed `rest_s` is right only while about half of the learn steps or more are slow.

## Before a table uses it

1. **On the card, one block of at least three generations:** rests of 27 s and more at every place, games and rows equal to those without, and the seconds from seal to seal beside the line's own.
2. **In a bad spell, the share of slow learn steps with this form.** The coin test's result does not answer that. In a quiet spell nothing can be read.
3. **How long it should be.** 27 s is what was tried. Shorter ones are known only from rests that came by themselves.
4. **A table and a record of its own,** a new pin, and the line's rules for both.
