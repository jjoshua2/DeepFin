# 2027-01-01 · CR · Do the slow generations of the long line become rarer when the card rests before a seal?

**Registered before any seal of the test. Not launched.** The coordinator, who did not write this record, reviews the kit and starts it. It acts on the running line [`LV`](2026-12-29-rl-long-line-goes-on.md), needs no new pin, and changes no game, row or net.

Numbers are marked **[M]** measured, **[C]** calculated, **[G]** guessed.

## The question

- From place 3 of a block of twelve on, most of LV's learn steps are slow: the computer's disks hang for seconds to minutes. In the night this was written 17 to 20 of the last 20 were slow [M].
- In LV's record, A-2176 to A-2841, the learn step after a seal was slow in 73 % of 411 cases when the card had rested less than 6 s around that seal, and in 17 % of 52 when it had rested 20 s or more [M]. The effect wears off after one learn step.
- **All those long rests came by themselves,** because the supervisor gave its turn late. Whatever made it late may have calmed the computer too. Only a rest made on purpose can tell.

**Hypothesis:** the rest itself prevents the hangs of the next learn step.

## What is done

- **Four blocks, the places 2 to 11 of each: 40 seals.** A list drawn beforehand says for each seal "rest" or "as always", five of each in every block. Its seed is the digest of the report that asked for the test, so nobody has chosen it.
- **For a rest the run's supervisor is stopped** (SIGSTOP, then SIGCONT), from the receipt of the generation before until 12 s after the sixth player's last record: 44 s as a rule [C]. Its turn then comes late, and the card rests about 27 s [C]. Players, trainer and the block's conductor go on untouched.
- **The control** is the seals "as always" in the same blocks.
- A second process, started first, lets the supervisor go after 120 s at the latest, or when the first one dies. Any hold or pause marker lets go at once.
- **Nothing is held** at places 1 and 12, in the first and last block of a link, or in a block that would pass A-3200. So the test is over before the reading at A-3255.

## The yardstick

**How many of the 20 learn steps after a rest are slow, against the 20 others.** Slow: more than 25 s from the last update to the receipt, or more than 115 s from the first update to the last, by the line's own stamps. In the kit's folder, `CARD-REST-20270101`:

```bash
python3 -I reader.py 1
```

The kit is no part of this repository. It was sealed before the start, and it refuses to begin with another file (SHA-256):

| File | |
|---|---|
| `reader.py`, the rule | `21faf8688d9b3fc3bb9d2732fc18fc2244d8b19a28acd883312d8b6077215097` |
| `list.json`, the coins | `fce4956ee2f1c21df75823d5085a1ef3de0f03b13fbd04541b05ec15d7cca3b7` |
| `rest.py`, what holds and lets go | `0378721416a0a672f083f14526a7f6fdbf096cf8df2e5c7b57b27c5c0d74f74d` |
| `SHA256SUMS`, all files | `c6ceeaeb3ca018d96a54786bbe87b39db8ec98fdf81b321b0955897e03d8fa38` |

| Word | 20 rested against 20 others | Then |
|---|---|---|
| **UNREAD,** looked at first | fewer than 8 slow without rest | a good spell. The test may be given again in a bad one, with a new list |
| **HOLDS** | at most 7 slow with rest, and at least 7 fewer than without | a next pin may let the players begin after the trainer's first update (`block.stays = "after_first_update"`), by a record of its own |
| **FAILS** | fewer than 3 fewer | the rest is only a sign. Nothing is built, and the next suspect is the system that the computer runs under |
| **UNCLEAR** | anything else | 20 and 20 more, once, from the same list. All 80 are judged together, with every number of this table doubled. UNCLEAR again: nothing is built |

- **Every seal counts by its coin,** also when its hold was cut short. A seal that is lost, because its block ended early or the test was stopped, is not replaced. The word is then said only if it is the same whatever the lost ones might have been.
- **FAILS is not said when fewer than 16 of the 20 rests came about** (20 s and more by the stamps). Then it is UNCLEAR.
- The reader shows neither arm before the last of the 40 learn steps is done.
- **Second reading, decides nothing:** seconds from the seal to the last work before the next one, rested against others inside each block.

**The chances of the first round [C]:** with the record's effect (17 % against 73 %) HOLDS comes in 95 of 100 tests. With none (73 % both) it comes in fewer than 1 in 1,000, FAILS in 81. With an effect half as large (30 % against 73 %) HOLDS comes in 68.

**What was tried before [M]:** the reader gives slow and rest of 151 seals of the record as the report's own table has them, and its tests find 56 of 56 planted faults. The holding was rehearsed on stand-ins in 27 cases, with the pinned code's own link between supervisor and conductor. **The line's own supervisor was not held.**

## Cost, risk and the way back

- **Time:** about 3 hours of normal play. A rest costs about 25 s, so at most about 10 minutes are lost if it does nothing [C].
- **If a hold goes wrong** the block ends: about 84 s for a new start, and at most one generation is played again [C]. The supervisor's turn came more than 20 s late 53 times by itself, 142 s at most, and the block went on every time [M].
- **The test ends by itself** when a block ends early, the link or the supervisor changes, or one of its two processes dies.
- **The way back:** the kit's `stop.sh` ends the test and lets the supervisor go. Nothing stays in the line: no table, setting, file or pin is changed. After a restart of the computer nothing of the test begins by itself.

## Confounds

- The disks also serve an archive of old files that works beside the line. The coin spreads that over both arms, and the reader counts beside how many seals of each it worked.
- A rest is seen only in the next learn step. A rest at place k may still help a little at k + 1, which makes the difference smaller, not larger.
- The result speaks for spells like this one. In a good spell the rest costs time and has nothing to prevent.

## Verdict

None yet.
