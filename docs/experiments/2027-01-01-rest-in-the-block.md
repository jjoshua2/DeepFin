# 2027-01-01 · A rest of the card as a setting of the block

**Built, off, not on the card yet.** A table can ask for it with `block.rest_s` and `block.trainer_later_s`. None does. A table, a pin and proofs on the card come later, with a record of their own.

**What it does:** after the last work of each generation nobody gives the card work for `rest_s` seconds, neither the trainer nor the players of the next generation. Reading the rows goes on. With `trainer_later_s` the trainer waits so many seconds longer than the players. Neither changes a game, a row or a net.

**The first table should use the coin test's form: `rest_s` 27 and `trainer_later_s` 18** ([why](#the-two-forms-and-which-one-comes-first)).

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
- **`trainer_later_s` counts from the moment when the players have been given the next generation.** Rows that are read late do not bring the trainer closer to them. Where nobody begins after the rest, at places 1 and 12, it counts from the rest that was asked for.
- **It is the same at every place of a block.** Place 12 has no players after it, and place 1 has a new trainer.
- **Without `rest_s` nothing differs.** A table that does not name it has the same digest as before.
- **Refused:** a value outside 1 to 60, a part of a second, `rest_s` without `stays`, and `trainer_later_s` without `rest_s` or with `after_first_update`, where no player begins before the trainer.

## The two forms, and which one comes first

| From the last work to ..., median of 20 seals [M] | the next players | the trainer's build |
|---|---:|---:|
| coin test, with a rest | 27 s | 45 s |
| coin test, as always | 4 s | 21 s |
| `rest_s` 27, `trainer_later_s` 18 [C] | 28 s | 45 s |
| `rest_s` 27 alone [C] | 28 s | 27 s |

**The first table should use 27 and 18.** It is the only order of which anything is known on the card. In the 602 other seals of the record, too, the build came 14 to 26 s after the players had begun, and never closer [M]. With `rest_s` alone the players load their net while the trainer is made, and no record has seen that.

**It costs hardly more.** At places 2 to 11 everything then has the order that it has today, only later: with a quick learn step `LV`'s trainer is done 32 s before the play, as it is now [C, median, from its own stamps]. In `LY`, whose play is meant to be shorter, there is less room in both cases.

**`rest_s` alone only after a measurement on the card.** It leaves the trainer 18 s more room, which only a much shorter play would need.

**What differs from the coin test all the same:** there the supervisor was held, so the seal, the audit and the reading of the rows came after the rest. Here they are done within it. The coin test could not separate the card's pause from that delay.

## What proves that it takes effect

- **The record of every learn step** says under `card_rest` when the last work was, when the players were given the next generation, when the trainer went on, and how much of that time it waited.
- **The audit does not believe it.** It takes the last work from the players' own records and from the learn step before, and refuses a trainer that began too early, after that work or after the players. In the next generation it refuses a player that began too early, by what the players say themselves, and one that began before a trainer who says that nobody did.
- **The generation's row** has the seconds from the last work to the trainer and to the players, and from the first player to the trainer. The supervisor prints them.
- **It allows one second,** because several processes read a clock that the system may set. A rejected generation ends its link, and a rest changes no bit. In the 50.7 hours of `LV`'s stamps that clock was never set by more than 0.1 ms [M]. If it is set back by less than the rest, the wait is as much longer, and nothing is rejected.
- **A tiny line on the processor** made two blocks of twelve by the real supervisor, conductor and job. The times are those of the workers, and not what the rest says of itself [M]:

| From the last work to ... | Places | `rest_s` 4 alone | `rest_s` 4, `trainer_later_s` 3 |
|---|---|---:|---:|
| the trainer's build | 1 to 12 | 4.07 to 4.28 s | 7.06 to 7.30 s |
| the next players | 2 to 11 | 4.07 to 4.08 s | 4.07 to 4.08 s |
| the next players, after the first update | 1 | 4.84 s | 7.84 s |

With both settings the trainer came 3.20 to 3.23 s after the players at places 2 to 11. Every bit is that of a job for each generation. Without a setting every rest in a tiny line of three generations was shorter than 4 s.

**What the processor cannot show** is whether the driver does anything of its own in those seconds. Of ours, an idle player says once what memory it holds, and then only waits. The job seals, audits and reads the rows.

## What it costs, and what it gives

**In a bad spell a rested place was 34 s shorter, from seal to seal, the rest included** [M, by least squares over the 40 seals of the coin test, standard error about 12 s]. Its own record gets 32 s from pairs of the same seals, with a range of 13 to 50 s. Both are for the coin test's order, and not for `rest_s` alone.

**In a quiet spell a rest of 27 s only costs time** [C]:

| Place | Costs | Why |
|---|---:|---|
| 2 to 11 | 23 s each | the next play begins 24 s after the seal in place of 1 s. With a quick learn step the play is what the cycle waits for: 168 s, and the learn step is done 133 s after the seal [M, means] |
| 1 | 13 s, with `trainer_later_s` 18: 31 s | the trainer's build waits |
| 12 | nothing, or some seconds with `trainer_later_s` | the players' ends take about 45 s [M, median] |

**That is 20 s a generation, and 22 s with `trainer_later_s` 18, about a tenth.** A slow learn step costs 60 s [M]. So a rest pays only where it takes away more than about 38 of 100 slow steps [C].

`LY`'s shorter play changes little here: as long as the play is the longer part, the cost stays the same.

## Could the run switch it by itself?

**Yes, as the next step, after a first table. It is not built, and was put off on 2027-01-01.** A rest changes no bit, so a rule may depend on the clock without changing any result.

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

1. **On the card, one block of at least three generations** with 27 and 18: both lengths at every place, games and rows equal to those without, and the seconds from seal to seal beside the line's own.
2. **In a bad spell, the share of slow learn steps.** The coin test makes it likely that it is small, and no more than that, because the seal and the rows come earlier here. In a quiet spell nothing can be read.
3. **How long it should be.** 27 s is what was tried. Shorter ones are known only from rests that came by themselves.
4. **A table and a record of its own,** a new pin, and the line's rules for both.
