# A trainer that holds its memory: does it ever wait beside players at work?

**GO ON (2026-12-28).** A trainer that had taken this memory made eight learn steps in one process, seven of them beside six players at work. It asked the graphics driver for nothing more, and it never stood still for 3 s or more.
So players and a trainer that stay for a whole block of the long line can be built. [The verdict](#the-verdict-of-2026-12-28-go-on) has the numbers, and what the second word, HELD UP, means for them. The key `trainer_holds` is built, and off by default.

Registered and run on the same day. The rule is the one of commit `f0f4fa21f`, pushed at 05:06, with [three limits on the word GO ON](#amendment-of-2026-12-28-three-limits-on-go-on-fixed-before-any-card-result). The test began at 05:31. What the section "The word" says since then in addition only takes these three limits in.

Every number here says whether it was measured, calculated or guessed.

## What it is for

In the long line, six players play the next generation while the trainer learns the last one. If the trainer asks the graphics driver for new memory meanwhile, the answer often comes only when the players pause or end.
In the first link of [`LQ`](2026-12-27-rl-long-line-whole-set.md) all 53 trainers that had players beside them waited, most of them once, for up to 122 s [measured].

**The key alone gains almost nothing: 1.00 to 1.02 times as many generations a day [calculated].** Today the trainer waits while one crew of players leaves and the next one loads, and that takes as long.
It is the first step to something else: players and a trainer that stay in their processes for a whole block of twelve generations. That would make 1.23 to 1.27 times as many generations a day [calculated],
but only if a trainer can make a whole learn step beside players at work and never wait. The test asks that before the rest is built.

## What is held

torch keeps every piece of memory that it was ever given, so it asks the driver only for sizes that are new to it. After the first update of a learn step three kinds are left. The trainer now asks for all three with its first update, and before the
stamp that lets the next players begin (`trainer_first`). It gives them back to torch at once, and there they lie ready ([`held_memory.py`](../../chess_anti_engine/simple_rl/held_memory.py)).

| what | why it was new | what is held |
| --- | --- | --- |
| the last batch, in pinned memory | torch's pinned blocks have a power of two as their size, and none serves for another power. The positions of 94 to 374 rows need one of 4 or 8 MiB, which no full batch needs. All 33 trainers with such a last batch waited for it, and none of the 20 others [measured] | for each field of a batch, one block of every power of two up to that of a full batch |
| the last batch, on the card | torch keeps tensors of up to 1 MiB in segments of their own. In a full batch few tensors are so small, in a short one many are. 49 of the 53 trainers waited for memory of the card [measured]. That this was the reason follows from torch's rules [calculated] and was not seen | 1 MiB for each tensor above 1 MiB that the first update had on the card at once, at most 512 MiB |
| the readings after the last update | they make another net, and an average in float64 | 1,024 MiB of the card |

The claim of a run charges 1,536 MiB more for it. A card that has less ends the job with an error in its first update.

- **Off:** every program does what it did before.
- **On:** no tensor of the learn step is touched. Net, optimizer, average and metrics are the same, bit for bit [tested on the processor with tiny nets, once by itself and once in a line of the smallest size]. The test below compares the whole learn step on the card.
- **It cannot be without effect and stay unseen.** The log and the record of each learn step say what was taken, and how often torch asked the driver again after the first update (`trainer_holds`, `asked_since`). A run that asks for the key is stopped by its audit when the record does not show it. A recorded training pass is refused beside it, because each recording empties torch's stores.
- **A reserve that is too small is seen, and stops nothing.** The audit hands the count of later requests on, and the supervisor prints it with every generation (`trainer_holds` in the `health` line). It should be 0. Such a request can cost time beside players at work, but it changes no bit, so the generation passes.
- **A card that refuses it stops the run.** The learn step ends with an error after its first update. No player begins beside it, and nothing is sealed.
- **For a trainer that stays,** one object serves all its learn steps and takes the memory once. Before each new trainer is made, Python's collector runs, so that nothing of the last one is left on the card.

## Hypothesis

A process that has taken this memory once, with the first update of its first learn step, asks the driver for nothing more in the learn steps after that, however many rows their last batches have. So it does not wait, though six players compute beside it all the time.

## The test

One trainer process and six players of the line, on copies of the line's two newest sealed generations, g − 1 and g ([source](source/2026-12-28-trainer-holds-its-memory/holdtest.py.txt)):

1. **A short learn step that has the card for itself:** twelve full batches and a last one of 490 rows. With its first update the process takes the memory.
2. **The six players begin** generation g + 1 as the line would: its settings, its compiled programs, and the net that is due. They get eight times as many games, so that none runs out of them.
3. **Seven learn steps beside them,** all in the one trainer process. Each makes a new trainer from the sealed files. Six are short, with last batches of 15, 110, 180, 300, 400 and 510 rows, because today such batches waited at different places. The seventh is the whole learn step of g.
4. **A request on purpose while they play,** for sizes that are new to torch: 64 MiB pinned, 1,024 MiB of the card. It shows whether the driver lets requests wait in this hour, and it goes into no word.
5. **A minute at rest.** The players stop where they are. They keep their processes and their memory and compute nothing. The trainer asks for new sizes again: 128 MiB pinned and 1,280 MiB of the card at once, 256 and 1,536 MiB half a minute later.

**When the trainer stands too long.** If it stands for 60 s beside the players at work, they rest until it goes on, for 60 s at most, and then the test goes on. If it still stands then, the test ends, because only the players' end is left. Such a break also shows whether players at rest let a request through.

**What is counted.** *Requests:* torch's own counts of what it asked the driver for (`num_device_alloc`, `num_host_alloc`), read at every update and every stamp. *Waits:* the trainer's first thread does not run at all for 3 s or more. That is seen from outside, in the kernel's counts, ten times a second, and with it the kernel's function in which the thread stands.
A look at the line on 12-28 showed that this is what a waiting request looks like: a trainer whose readings took 75 s too long stood for 75 s, in `dxgvmb_send_sync_msg`, the call to the card's host, and never for a second in its updates [measured].
Both are counted at two places: **before the first update** of a learn step (it reads the rows and makes the trainer) and **after it** (the other updates, the last batch, the readings).

**The command,** whose last line is the word:

```
setsid --wait holdtest.py run --inputs INPUTS --out NEW_FOLDER --code PINNED_WORKTREE --marker OWNERS_MARKER --was "$(holdtest.py mark --marker OWNERS_MARKER)"
```

`holdtest.py read --out FOLDER` gives the table and the word again from what the run has written down.

## The word

**There is trouble at a place** if

- torch asked the driver for memory there, even once, after it had taken the reserve, or
- the waits of a learn step are 30 s or more together and most of them are there, in two or more of the seven learn steps beside players.

30 s is about what a trainer that stays has to spare before its next learn step is due [calculated]. A single learn step with such waits and without a request is taken for an accident. The program names it, and says so beside the word if it is the whole one: what only that one does can happen only once in this plan.

**The first line that fits gives the word:**

| | what was seen | the word | what follows |
| --- | --- | --- | --- |
| 1 | the averaged net of the whole learn step is not the sealed one, byte for byte | **OTHER NET** | the program does not do on the card what it should. No table asks for the key until that is explained |
| 2 | trouble at both places, or trouble at one of them and players at rest held a request up | **FIND THE REQUEST** | nothing is built on this before it is known what waits |
| 3 | a learn step is missing; or fewer than five of the six players were at work beside one, each with a quarter of a processor or more; or a request on purpose did not raise torch's count by exactly one; or the conductor was killed, so that nobody has written down the waits; or there is trouble, and the minute at rest could not be read; or there is none, and one of [the three limits on GO ON](#amendment-of-2026-12-28-three-limits-on-go-on-fixed-before-any-card-result) is passed | **UNREAD** | it never means GO ON. Somebody who did not write the test reads the run, and the same command is given again if that is needed |
| 4 | no trouble | **GO ON** | players and trainer that stay are built, and the next play begins at the seal: 1.23 to 1.27 times as many generations [calculated] |
| 5 | long waits after the first update, and no request there | **FIND THE REQUEST** | as in line 2 |
| 6 | trouble before the first update | **FIRST UPDATE ONLY** | they are built, and the next play begins only after the trainer's first update: 1.13 times [calculated] |
| 7 | requests after the first update | **GO ON, REPAIR THE END** | they are built, and the next play begins at the seal: 1.14 times until the request is found [calculated] |

**A second word says what players at rest do:** HELD UP if a request beside them was not answered within 20 s, LET THROUGH if each of the four was, and NOT READ in every other case: not all six rested, or the minute was over before the last answer. Lines 6 and 7 rest on it: in both, a trainer waits beside players that stay, and it goes on only if they let it through when they rest.
If they hold it up, they have to be ended and new ones have to load, which costs more than the whole step gains [calculated]. After GO ON it says whether a later conductor must end resting players when a trainer is stuck.

### Amendment of 2026-12-28: three limits on GO ON, fixed before any card result

An [independent review](https://github.com/jjoshua2/DeepFin/pull/2234#issuecomment-8146281079) found that the program can say GO ON although waits remain: when one learn step waited long before its first update and another one after it, each is taken for an accident.
It also found that the program measures correctly and keeps every line. So the test may run with the program of commit `63feebe89`, in the gap after the line's reading at A-1455 on 12-28.

The limits below were fixed on 12-28 before anything of this test had run on the card. The program of `63feebe89` does not know them. Whoever reads its run applies them, from its table and its `decision.json`.
The program that lies here now does know them, and changes nothing else about the word: its `read --out FOLDER` gives the word of an older run under these limits, and leaves that run's own `decision.json` as it is.

**GO ON counts as UNREAD if one of these holds:**

- **Two or more learn steps waited long,** wherever their waits lie. These are the ones under `long` in `decision.json`.
- **The waits below that limit add up to more than 60 s:** those of all learn steps with the key on that are not under `long`, together. The key is on in all eight.
- **A learn step with the key on takes more than 150 s without its waits.** The learn steps of the line's first link took about 100 s [measured].

**UNREAD then means:** somebody who did not write the test reads the run again, and the test is repeated in a later gap if that is needed. It never means GO ON. Every other word of the program stands.

### When requests and seconds disagree

- **A request, and no long wait: the count decides.** The same request can wait in another hour. How long depends on the driver's mood: within one day players took 1.6 to 35 s to leave the card [measured].
- **A long wait, and no request: the place decides, but memory is not the reason,** so no reserve can repair it. Before the first update the word can still be FIRST UPDATE ONLY, because then the next players do not compute yet. After it the word is FIND THE REQUEST: nobody knows whether such a wait is over when the players rest.
  When no update and no stamp comes for 6 s, the calls in which the process is go to `logs/stacks.log`, so the wait has a name.
  One candidate is the card's own code: the driver loads a kernel when it is first used, and a new number of rows may need a new one [guessed]. Such a wait would come once in a process and not in every learn step.
- **Slow, with no wait and no request: no GO ON.** That is the third limit above. A play of the line lasts 160 s [measured]. A trainer that needs as long as that sets the pace, and the factors in the table do not hold.

### What this replaces

The first plan had two learn steps beside players, with last batches of about 120 and 300 rows, and judged seconds: "No wait over 5 s: go on. Over 20 s only while it rebuilds: C begins after the first update (x1.13). Over 20 s in the last batch or the readings, or anything between: find the request first; until then C is not worth building."
A second look at that plan before anything was built found it wrong in three ways. Two learn steps miss a wait that comes in 15% of the generations 72 times in 100 [calculated]. A first update takes 5 to 6 s even alone [measured]. And waits at the end alone still leave 1.14 [calculated], which is no worse than a play that begins after the first update.

## What keeps the test honest

- **The counts work:** each request on purpose has to raise them by exactly one.
- **The learn step is the line's:** the whole one has to give the sealed net, byte for byte, as the eighth learn step of its process.
- **The players play:** how much of a processor each has used is read beside every learn step. In the line each of the six uses a whole one [measured], and one that waits for the card's host uses none.
- **There is no cell without the reserve.** That a trainer without it waits is known from 53 of 53 cases, and the request on purpose shows what the driver does in this hour.
- **Nothing is asked twice.** All lines that the processes write are kept, and a better estimate reads them again.
- **All of it was rehearsed on the processor,** with real learn steps and real players of a line of the smallest size: up to its own end, and stopped in each of the ways below. In one rehearsal the trainer is stopped from outside in the middle of a learn step. The test sees that it stands, the players rest, it goes on, and they play on.

## Cost, limits and recovery

- **About 7 minutes of the card [calculated], and never more than 15.** With the pause of the line that is about three of its generations. It runs only in such a pause: between two links, or in a gap that is opened for it.
- **It ends by itself** when the owner's marker for a game appears or changes, when a file `HOLD` is laid into the run's folder (`--hold` names another place), when less than 15 GiB of the machine's memory are free, or when a process fails. The process that conducts it computes nothing on the card, so it can always end. When it ends, for whatever reason, the kernel ends the others. Each of its processes also has a timer in the kernel, in case the one that conducts hangs. The last lines say whether anybody is left.
- **After a run with the program of `63feebe89`, ask again before the line goes on:** `holdtest.py left --out FOLDER`, with the program that lies here. The older one takes a process for gone as soon as its first thread has ended. Another thread may still be giving the card's memory back then, so its words "the card is free" can come too early [seen on the processor, not on the card]. After the run of 12-28 the coordinator of the line looked at the processes once more and reported nobody. That look was not kept with the run's files.
- **Recovery:** nothing of the line is written. Broken off, it is given again with a new folder. If somebody is left, `holdtest.py left --out FOLDER` names the processes. If the key itself turns out bad in a line, the next link's table leaves it out: a learn step without it reads the same sealed files.

## What it does not say

- Nothing about playing strength, and nothing about the speed of players and a trainer that stay. That needs a second test on the card, once they are built.
- Players that stay change their nets in place. The ones here do not.
- One hour of one machine. That is why requests decide and not seconds.

## The verdict of 2026-12-28: GO ON

The test ran once, from 05:31 to 05:37, in the gap after the reading at A-1455: the program and the code of `63feebe89`, on copies of generations 1412 and 1413. It ended by itself after 369 s. Every number in this section is measured unless it says something else.

| what was asked | fixed beforehand | seen |
| --- | --- | --- |
| requests to the driver after the reserve was taken | none | 0, in all eight learn steps |
| learn steps that waited 30 s or more | at most one | none |
| the shorter waits of all learn steps together | at most 60 s | none from 3 s on, and the run keeps no shorter ones |
| the slowest learn step without its waits | at most 150 s | 118 s, the whole one |
| the averaged net of the whole learn step | the sealed one, byte for byte | the same |
| players at work beside each learn step | five of six, each with a quarter of a processor | all six, each with 0.98 to 1.00 |
| torch's count after each request on purpose | one more | one more, six times out of six |

**So the word is GO ON.** The coordinator of the line applied the limits, and not the author of the test. The program that lies here now, which knows them, reads the same word from the same lines.

The learn steps, in seconds. None stood still for 3 s or more, and only the first one asked the driver for anything, up to its first update:

| learn step | rows of the last batch | reads the rows | makes the trainer | updates | last batch | readings | together |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short, alone on the card | 490 | 2.0 | 6.3 | 2.2 | 0.2 | 2.8 | 13.5 |
| short, beside players | 15 | 1.5 | 8.2 | 5.7 | 0.5 | 6.6 | 22.5 |
| short, beside players | 110 | 1.1 | 6.4 | 4.6 | 0.4 | 6.4 | 18.9 |
| short, beside players | 180 | 1.3 | 6.8 | 4.7 | 0.5 | 5.9 | 19.2 |
| short, beside players | 300 | 1.1 | 6.5 | 5.0 | 0.4 | 6.4 | 19.4 |
| short, beside players | 400 | 1.1 | 6.6 | 4.7 | 0.4 | 5.9 | 18.7 |
| short, beside players | 510 | 1.1 | 6.9 | 4.5 | 0.3 | 6.4 | 19.2 |
| whole, beside players | 378 | 12.1 | 7.4 | 89.8 | 0.4 | 8.7 | 118.4 |

- **The reserve** was 38 MiB of pinned memory in 185 blocks, and 222 + 1,024 MiB of the card. Taking it took 0.06 s.
- **The test was not blind.** Right after the last learn step the trainer asked for 64 MiB of pinned memory on purpose, beside the same players. It got them after 48.8 s. Seen from outside it stood for 48.7 s, in `dxgvmb_send_sync_msg`. So the driver did let requests wait in these minutes.
- **Waits of less than 3 s are not in the run's files.** The short learn steps took 5 to 9 s longer beside the players than the one that was alone. In the updates that is no single wait: one took 0.29 to 0.37 s beside the players and 0.13 s alone, and none came more than 0.5 s after the one before, but for the update after the snapshot. So all of them were slower. Whether the making of the trainer and the readings hold shorter waits is not known.
- **One thing that this request hid:** the second one on purpose, for 1,024 MiB of the card, came only when the players were at rest already. Whether requests for memory of the card waited in these minutes is not known.
- **The machine's memory** of the trainer's process was 2.1 to 4.3 GiB after each learn step, and it did not grow from the second to the last.

### HELD UP: what it means for players and a trainer that stay

**A request that already waits is not let through as soon as the players stop.** The test let them rest 20 s after the request on purpose, and 3 s later all six had stopped: from then on each used a thousandth of a processor. The answer came another 25.6 s later. The limit was 20 s, so the second word is HELD UP.
Whether the rest helped at all, one case cannot say. **New requests beside players at rest are quick:** five of them took 0.01 to 0.20 s. The first of them came when the players had rested for 26 s.

No line of the rule needs this word after GO ON. For a job that keeps its players and its trainer for a whole block it means:

- **The trainer must have nothing left to ask for while they compute.** This one request cost 49 s, and such a trainer has about 30 s to spare [calculated]. A rest for its sake costs all six players that time as well. So the count of its requests has to be 0 in every generation, and somebody has to look at it. `asked_since` begins with the first update. From the second learn step of a block on, the count is needed for the whole learn step, as this test made it.
- **The first learn step of a block keeps today's order.** The trainer's context, its nets and the reserve are all new to the driver then, so the players go on only after its first update (`trainer_first`). From the second learn step on the next play can begin at the seal. **This test never had players beside the first learn step of a process:** they were started when it was over. For that case it shows one short learn step, alone on the card, that asked for nothing after the reserve.
  That a whole one, or one with another last batch, asks for nothing there either follows from torch's rules [calculated] and is not measured. The second test has to look at it.
- **A rest is no way out of a stuck request that one can count on.** The conductor must be able to end the players too, as this record said beforehand. It should not do that too early: this request was answered within half a minute of rest, and new players took 29 s until their first moves here. The limit that is planned, 60 s after the last record of a play, leaves room for a request like this one.

### What is still open

- **The gain is calculated, not measured:** 1.23 to 1.27 times as many generations a day. The whole learn step took 118 s beside the players, and a play of the line takes 160 s. So the players set the pace, as the calculation assumes.
- **Eight learn steps are not a block of twelve,** and the players here did not change their nets. The second test on the card has both, once the job that stays is built. Players that stay are in the code already ([#2233](https://github.com/jjoshua2/DeepFin/pull/2233)).
- **A table of the line may ask for the key now,** but it rests on the same inference: the line makes every generation in a new process, so each of its learn steps is a first one, with players beside it from its first update on. `asked_since` in every generation's record will show whether the reserve is enough. Alone the key gains almost nothing.

**Sources:** `steps.jsonl`, all lines that the processes wrote, has the sha256 `4e8ea501b58f8634f5a9934ffcb12ec2b1ac3e14df7c3aeb3b24959900ae9f8d`, `decision.json` `130da627f03b4c5436bc0474765accfbeec479aae5f1ebbad0bd4797c0329990`, the log `dae88c9812ef817cd358719b457863502795ddb6c3ecfb12914af02df4f4bfd5`.
