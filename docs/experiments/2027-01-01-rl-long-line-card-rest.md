# 2027-01-01 · CR · Do the slow generations of the long line become rarer when the card rests before a seal?

**RAN on 2027-01-01, A-2910 to A-2955. The word is HOLDS: 0 of 20 learn steps were slow after a rest, and 17 of 20 without one ([verdict](#verdict)).** Everything above the verdict was registered before the first seal of the test and is unchanged, but for this paragraph. The coordinator, who did not write this record, had the kit reviewed and started it. It acts on the running line [`LV`](2026-12-29-rl-long-line-goes-on.md), needs no new pin, and changes no game, row or net.

Numbers are marked **[M]** measured, **[C]** calculated, **[G]** guessed.

## The question

- From place 3 of a block of twelve on, most of LV's learn steps are slow: the computer's disks hang for seconds to minutes. In the night this was written 17 to 20 of the last 20 were slow [M].
- In LV's record, A-2176 to A-2841, the learn step after a seal was slow in 73 % of 411 cases when the card had rested less than 6 s around that seal, and in 17 % of 52 when it had rested 20 s or more [M]. The effect wears off: of the next learn steps 60 % were slow, and of those after them 48 %, against 72 to 84 % in the three before the rest [M].
- **All those long rests came by themselves,** because the supervisor gave its turn late. Whatever made it late may have calmed the computer too. Only a rest made on purpose can tell.

**Hypothesis:** the rest itself prevents the hangs of the next learn step.

## What is done

- **Four blocks, the places 2 to 11 of each: 40 seals.** A list drawn beforehand says for each seal "rest" or "as always", five of each in every block. Its seed is the digest of the report that asked for the test, so nobody has chosen it.
- **For a rest the run's supervisor is stopped** (SIGSTOP, then SIGCONT), from the receipt of the generation before until 12 s after the sixth player's last record: 44 s as a rule [C]. Its turn then comes late, and the card rests about 27 s [C]. Players, trainer and the block's conductor go on untouched.
- **The control** is the seals "as always" in the same blocks.
- A second process, started first, lets the supervisor go after 120 s at the latest, or when the first one dies. Any hold or pause marker lets go within about a second. Only when the first process has to wait for a disk that hangs can that take until the 120 s are over.
- **Nothing is held** at places 1 and 12, in the first and last block of a link, or in a block that would pass A-3200. So the test is over before the reading at A-3255.

## The yardstick

**How many of the 20 learn steps after a rest are slow, against the 20 others.** Slow: more than 25 s from the last update to the receipt, or more than 115 s from the first update to the last, by the line's own stamps. In the kit's folder, `CARD-REST-20270101`:

```bash
python3 -I reader.py 1
```

The kit is no part of this repository. It was sealed before the start, and it refuses to begin with another file (SHA-256):

| File | |
|---|---|
| `reader.py`, the rule | `06a89e9f2a350adb32001a37b1eb7496deaf4dda8527fc1235c878d32662e9b2` |
| `list.json`, the coins | `fce4956ee2f1c21df75823d5085a1ef3de0f03b13fbd04541b05ec15d7cca3b7` |
| `rest.py`, what holds and lets go | `493d1141af53d38148899102939d649797b60eda5da69969c285ab224b8e405a` |
| `SHA256SUMS`, all files | `1d6265acdb68b47b6668e1ca3487919b4458db63a5607fc13a97a1f97cd09f4b` |

| Word | 20 rested against 20 others | Then |
|---|---|---|
| **UNREAD,** looked at first | fewer than 8 slow without rest | a good spell. The test may be given again in a bad one, with a new list |
| **HOLDS** | at most 7 slow with rest, and at least 7 fewer than without | a next pin may let the players begin after the trainer's first update (`block.stays = "after_first_update"`), by a record of its own |
| **FAILS** | fewer than 3 fewer | the rest is only a sign. Nothing is built, and the next suspect is the system that the computer runs under |
| **UNCLEAR** | anything else | 20 and 20 more, once, from the same list. All 80 are judged together, with every number of this table doubled. UNCLEAR again: nothing is built |

- **Every seal counts by its coin,** also when its hold was cut short. A seal that is lost, because its block ended early, or the test was stopped or killed, is not replaced. The word is then said only if it is the same whatever the lost ones might have been.
- **FAILS is not said when fewer than 16 of the 20 rests came about** (20 s and more by the stamps). Then it is UNCLEAR.
- The reader shows neither arm before the last of the 40 learn steps is done.
- **Second reading, decides nothing:** seconds from the seal to the last work before the next one, rested against others inside each block.

**The chances of the words, in 100 tests [C],** counted exactly for learn steps that do not depend on each other:

| Slow after a rest, against the others | HOLDS | FAILS | UNCLEAR | HOLDS after both rounds |
|---|---|---|---|---|
| 17 % against 73 %, as in the record, if a rest helps only the next learn step | 95 | under 1 | 5 | 99 |
| the same, if it also helps the one or two after that, as in the record | 81 to 88 | under 1 | 11 to 17 | 90 to 96 |
| 30 % against 73 %, 77 % of that effect | 68 | 2 | 30 | 82 |
| 45 % against 73 %, **half of that effect** | **20** | 15 | 65 | **24** |
| no effect, 73 % both | 0.03 | 81 | 19 | 0.03 |

- **The test can confirm an effect like the record's. One of half that size it will usually not confirm:** after both rounds it ends UNCLEAR in 58 and FAILS in 18 of 100 tests, and then nothing is built.
- The second row is the likely one if the rest is the cause: in the drawn list 11 of the 20 other seals come right after a rest.

**What was tried before [M]:** the reader gives slow and rest of 151 seals of the record as the report's own table has them, and its tests find 62 of 62 planted faults. The holding was rehearsed on stand-ins in 30 cases, with the pinned code's own link between supervisor and conductor, and the cases find 21 of 21 planted faults. Kit and record were repaired after a first review, before any seal. **The line's own supervisor was not held.**

## Cost, risk and the way back

- **Time:** about 3 hours of normal play. A rest costs about 25 s, so at most about 10 minutes are lost if it does nothing [C].
- **If a hold goes wrong,** as a rule the block ends: about 84 s for a new start, and at most one generation is played again [C]. The supervisor's turn came more than 20 s late 53 times by itself, 142 s at most, and the block went on every time [M].
- **The worst case, very unlikely:** at the end of each job the supervisor reads its two clocks one right after the other. A stop of more than 3 s exactly between them looks like a clock that jumped. That ends the link for good, and the line waits for a person. The chance is about 2 in 10 million for each hold [G].
- **If both helping processes were killed in the same moment during a hold,** the supervisor would stand until a person gives `stop.sh`. The line's own alarm would come after about 18 minutes.
- **The test ends by itself** when a block ends early, the link or the supervisor changes, or one of its two processes dies.
- **The way back:** the kit's `stop.sh` ends the test and lets the supervisor go. Nothing stays in the line: no table, setting, file or pin is changed. After a restart of the computer nothing of the test begins by itself.

## Confounds

- The disks also serve an archive of old files that works beside the line. The coin spreads that over both arms, and the reader counts beside how many seals of each it worked.
- A rest is seen only in the next learn step. A rest at place k may still help a little at k + 1, which makes the difference smaller, not larger.
- The result speaks for spells like this one. In a good spell the rest costs time and has nothing to prevent.

## Verdict

**HOLDS (2027-01-01).** Read after the last of the 40 learn steps, with the command above and the sealed files, by the rule that was fixed before. The rule wants at most 7 slow learn steps after a rest and at least 7 fewer than without: it is 0, and 17 fewer. Numbers without a mark are measured.

**What it rests on:** [`reading.json`](source/2027-01-01-rl-long-line-card-rest/reading.json) has the reader's output, the 40 seals with their stamps, from which every number here can be counted again, the pairs of the table below with their definition, and the digests. Its own sha256 is `f0f06024a0ca216c6f170eca86be548d043c88819dff59837e847c6bd2c0becc`. The banked list of the seals, `seals.jsonl` in the kit's folder, has `36f069a853b1078766855b6c904737c7df0d909d3a36cd24a9e2d000707483e8`.

| 20 seals each | Slow learn steps | Rest of the card, median | Rests of 20 s and more | Seal to the last work before the next, mean | Seals beside which the archive worked |
|---|---|---|---|---|---|
| **rest** | **0 of 20** | 27 s | 20 | 175 s | 3 |
| **as always** | **17 of 20** | 4 s | 0 | 221 s | 1 |

- **No seal is missing, and all 20 holds ended by the rule,** 12 s after the sixth player's last record. They lasted 51 s on average, 25 to 81 s. The second process never had to let go, and no block ended early.
- **The second reading, inside the blocks:** 46 s less with a rest (by block: 48, 39, 72 and 26 s less). It decides nothing.

### What the rest itself costs

The 46 s are not the gain, because they leave out the rest before the next seal. The table counts from one seal to the next, by the stamp `collect_sealed`, for each seal at the places 2 to 10. Both seals lie in the same block, so no beginning of a block is in it:

| This seal | The next seal | Pairs | Seconds from seal to seal, mean |
|---|---|---|---|
| rest | rest | 6 | **200** |
| as always | as always | 8 | **232** |
| rest | as always | 11 | 177 |
| as always | rest | 11 | 239 |

**If every seal were rested, a generation would take about 32 s less in such a spell, 200 against 232 s [C].** Drawing the 6 and the 8 pairs again at random gives a rough 95 % range of 13 to 50 s. This table was not registered, was made after the word was known, and rests on few pairs. It is an estimate and no result of the test.

### What it shows, and what it does not

- **It shows that a rest of the card made on purpose, by holding the supervisor just before a seal, prevents the slow learn step after it.** In the older record the long rests had come by themselves, so they could have been a mere sign of a calm moment. A list drawn beforehand excludes that.
- **It does not show why.** Nothing was measured of the system that the computer runs under. And while the supervisor is held its own work comes later too, so the test does not fully separate the card's pause from that delay.
- **The form meant for the next pin, `after_first_update`, was not tried.** In the test the seal and the trainer's build came late too: the seal 25 s after the last player's end, against 3 s without a rest, and the build 45 s after it, against 21 s (medians). With `after_first_update` only the players wait: the seal is not late, and the trainer works during their pause. So neither the 0 of 20 nor the 32 s carries over to it.
- **It speaks for a bad spell.** Without a rest 17 of 20 were slow here, against 73 % in the older record. In a good spell a rest costs time and has little to prevent.
- **It is one stretch of about three hours on one line.** Places 1 and 12, and the first and last block of a link, were not tried.
- **A rest at every seal was not tried either.** Only 6 of the rested seals came right after another rested one; none of their learn steps was slow.
- **The archive** worked only beside the first four seals, A-2910 to A-2913: 3 rested and 1 other. So 16 of the 17 slow steps came without it, and it does not explain them.
- **It says nothing about strength.** No game, row or net was changed.

**What follows, by the table above:** a next pin may let the players begin after the trainer's first update, by a record of its own. That record has to measure this form itself. Nothing is changed in the line by this record.
