# Players without torch's compile helpers

**BUILT (2026-12-26). The same programs run and the same games are played.** A chain's table can ask for it with `"run_change": {"forward_form": "lean16_compiled", "forward_helpers": false}`, a loop with
`--no-forward-helpers`. No table does. It stands by itself: it needs neither blocks nor players that load ahead or play early.

**Note of 2026-12-27: it has run on the card, together with the settings of [the whole set](2026-12-26-beside-play-whole-set.md#the-reading), and that set passed.** No part of it was timed by itself. [`LQ`](2026-12-27-rl-long-line-whole-set.md) is the first table of the line that asks for it. What is said below about the card was written before.

## What was found

Every number says whether it was measured, calculated or guessed.

**At the end of its play each player waits for a helper process that has done nothing.** When a net is compiled, torch starts a helper with as many workers as the machine has processors, at most 32, in every process that takes up its first
kernel for a card, also when that kernel comes from disk. The workers go after a minute, the helper stays to the end. It holds the card's device, because it reads the card's properties for its workers. A player that has played its last game runs
torch's exit handler, and that one asks its helper to end and waits up to 300 s for it (`SubprocPool.shutdown`) [read in torch 2.10].

In the long line on 2026-12-26 the end of the first helper hung in the machine's graphics driver, those of the others stood behind it for one lock, and each player waited for its own. When the driver answered, all helpers and all
players were gone within two seconds [measured, by looking at every process that waits there]:

| generation | first helper begins to end | last game of the last player | the driver answers | the crew is gone, after the last game |
| --- | --- | --- | --- | --- |
| 1094 | 16:22:17 | 16:22:41 | 16:23:16 | 36.6 s |
| 1095 | 16:31:33 | 16:32:42 | 16:33:03 | 22.9 s |

| the line's second link, 120 generations [measured] | |
| --- | --- |
| from the last game to the seal's beginning, usually | 1.8 s |
| generations in which it took more than 4 s | 27 |
| lost in these beyond the usual | 587 s in all; 23 to 48 s in each of the last 16 |

Why the driver takes so long to answer when a process ends beside others that compute is not known. It did not happen before 2026-12-25.

**The helpers compile nothing.** A collect has one process fill the folder of programs before it starts its players. In all 480 generations that the line has played with the compiled net, each of the six players found 7 of 7 programs on disk,
and in the second link no file of torch's or triton's was added after the filling [measured].

## What the setting does

- **A player tells torch to compile with one process** (`TORCHINDUCTOR_COMPILE_THREADS=1`, before it opens the card). Torch then starts no helper and loads each kernel in the player, as it does today for those that are due before the helper is
  ready.
- **A program that is missing on disk ends the collect.** Without helpers a player would make it alone, and six players at once, each more slowly than today: right games after a long silence. So a player looks after each batch size
  that it runs before its first game. If torch did not find the program, or a file below triton's folder was written, the player ends with an error that says so. The files are compared, and not only the kernels' folders: a kernel whose description or list of files is
  missing, or whose list names files in another place, is made anew inside its own folder [found by the review]. The player also removes `filled.json`, and the folder counts as not filled. The job fails, the run stops as after any failed job, and the resume makes all
  programs anew before it plays (84 to 93 s in the line [measured]). **So one miss uses up one of the job's two tries and one of the run's four;** if the programs are not found after the new filling either, the run is over. A crew that
  loads ahead is only lost: its job makes the programs in its turn, and nothing counts how often. The process that fills the folder is the one that may make programs. With the helpers on, a missing program is made and warned of as before.
  One look takes about 20 ms for the 1,121 files of the line's folder [measured].
- **The process that fills the folder keeps its helpers.** So the programs are made as they are made today.
- **Which programs run cannot change by it:** torch leaves the number of helpers out of the keys by which it finds a program [read in 2.10 and 2.14].
- **It is seen, not believed:** before its first game and after its last one each player looks whether torch has started a helper. If so the collect ends. Else `done.json` and `stats.json` say `forward_helpers_realised: false`, and the run's audit compares that
  with its table.

## Tests

In every test run, on the processor: a process with the setting and one without run a tiny compiled net from one folder; the answers are the same, the one without starts no helper and writes no file, and the one with does start it. A collect gives the same rows
with and without. Only the filling process has helpers, and only it goes on without a program: when torch's files are taken away between two generations, the second collect ends unsealed, and its next try fills the folder and plays. A crew that loads ahead then is
lost, and its collect fills the folder in its turn and plays the games of a crew that found everything. A chain's link with the setting is made, broken off, resumed, audited and followed by one without it.

## Not checked

- **The refusal on the card.** There torch's count of the programs that it found was 7 of 7 for each player in 480 generations, and no kernel was added after the filling [measured], so it should not refuse a whole folder. That it
  sees a kernel being made is tested with a stand-in for triton, which the machines that run the tests do not have.
- **A kernel that is found and cannot be read,** because its binary is gone or a file is empty. By triton's code the player then ends with triton's own error [read, not run], with the helpers too. The folder still counts as filled, so the next try
  meets the same, and the second failure ends the run for good. **So `filled.json` has to be taken away before the first resume.** A crash of the machine could leave such a file, because torch and triton do not sync what they write. Since this
  was found the file system is synced before `filled.json` is written, for all players. A folder that was filled by an older program has no such promise, but Linux writes what is older than half a minute to the disk by itself.
- **The seconds it saves on the card.** The players' wait for their helpers goes, but it may only move. The end of a player holds the card too, and on the evening of 2026-12-26 a player without a helper also stood in the driver for minutes
  when it ended beside others that played (the identity collect of the line's third link, which runs the net uncompiled) [measured]. So in hours like those the setting alone may save nothing. On a quiet machine a crew is gone 1.8 s after its last
  game, helpers included [measured], so there is little to win at the end of play. At the start 192 processes fewer are started for each generation; what that saves is not measured.
- **The first link that uses it reads it off its own stamps,** `collect_first_move` and `collect_played`, against the link before it.
