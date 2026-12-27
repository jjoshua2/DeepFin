# The collect is sealed while its players are still ending

**BUILT (2026-12-26). The same games, rows and nets; only the wait moves.** A chain's table asks for it with `"seal_beside_ends": true`, and no table did then. With a compiled net it needs `forward_helpers: false`
([players without torch's compile helpers](2026-12-26-players-without-compile-helpers.md)). It stands by itself: it needs neither blocks nor players that load ahead or play early.

**Note of 2026-12-27: it has run on the card, together with the settings of [the whole set](2026-12-26-beside-play-whole-set.md#the-reading), and that set passed.** No part of it was timed by itself. [`LQ`](2026-12-27-rl-long-line-whole-set.md) is the first table of the line that asks for it. What is said below about the card was written before.

## Why

Every number says whether it was measured, calculated or guessed.

When its players have played, a job waits until the last of them has ended. Then it seals the collect, checks it, and brings the rows into the form that the trainer takes. All of that is the processor's work, and nobody touches the card in it. The
wait is short on a quiet machine. In some hours of 2026-12-26 it was not, because the end of a process that holds the card hung in the machine's graphics driver; why it does is not known.

| the line's second link, 120 generations [measured] | from the last game to the end of all players | from there to the trainer | what one can hide behind the other [calculated] |
| --- | --- | --- | --- |
| 92 generations in which the ends took up to 4 s, median | 1.8 s | 13.2 s | 1.8 s |
| 28 in which they took longer, median | 24.6 s | 20.9 s | 20.9 s |
| the last 16, median | 34.9 s | 28.6 s | 25.8 s |
| all 120, summed | 815 s | | 688 s |

So it is worth about 2 s of a generation on a quiet machine, and 20 to 26 s in such hours. **That holds if the ends take as long without the helpers as with them,** which nobody has measured.

## What changes

- **A job goes on when each player has written its last record** and its shards' statistics, or has ended. A player writes both with a sync to the disk, and nothing after them. One that was drained, or whose statistics were not saved, is
  waited for as before.
- **It waits for the ends just before it makes the trainer.** Nothing is made on the card and no file of the learn step is written before every player has ended with 0. So the trainer never meets a player on the card.
- **A player that ends with an error after its last record stops the generation, as today.** The words are today's, and the run stops for a resume. **One thing is different and has to be known:** the seal is there by then. The job
  takes it back (`manifest.json` becomes `manifest.players_failed.json`). In between nobody uses it:
  - the job itself only checks it and reads its rows;
  - the conductor starts the next job's players when `collect/players_ended.json` is there, and no longer when the manifest is. The job writes that file when it has seen all of them end, with each exit code. It looks after the seal and
    after its checks, and waits at the latest before the trainer. On a quiet machine the players are gone when the seal is written, so the next ones start no later than today;
  - a job that is killed in between leaves a generation without a receipt, which a resume moves aside whole, as every other one.
- **The audit demands the file:** in a run that asks for this, each generation needs exit code 0 of every player. So a recount sees it too.
- The job's log says how long the players took to end after their last record, and how much of that the job waited for. While it waits it names each minute the players that are still there. There is no limit, as today.
- **Two numbers change their meaning with the setting on.** The stamp `collect_played` and the end of the collect's `wall_seconds` come at the players' last records and not at their ends. So "last game to `collect_played`", by which the table above
  was measured, reads about 0 then, and that is no gain. **The loss that is left is `waited_seconds` in `players_ended.json`;** `seconds` beside it is when all ends had been seen.
- **Why it needs players without helpers:** a player that waits for its helper is still a whole process with all its rows in memory, beside those of the learn step. One that ends gives its memory back before the driver is asked for
  anything [read in the kernel's order of a process's end, not measured here].

Refused are a single player with the loaded net, which plays in the job's own process, so that nobody ends (by the table), and collects with a shared evaluator and those with games against Stockfish, whose processes are started again for every block of games.

## Tests

In every test run, on the processor. Two players whose ends are held: the collect is sealed while both still run, and its content is that of a collect that waits. One of them ends with an error: the seal is taken back, also when the caller does
not ask or another player still ends, and without the setting the same error seals nothing. A caller that fails leaves no process. The learn step asks after its rows are ready and before the trainer or a file. A tiny line of three generations in a block, whose
players load ahead, loses a job between the seal and the trainer, is resumed, and has the bits of single jobs. Another one, whose players play beside the learn step and begin after the trainer, has those of its control. With the setting the
conductor is given the file of the ends to wait for, and not the manifest. The audit refuses a generation without the file, or with another exit code in it.

## Not checked

- **Nothing of this has run on the card** ([the test of the whole set](2026-12-26-beside-play-whole-set.md) will be the first), and the seconds above come from logs of jobs that waited.
- **It cannot reach a line before a new link:** a link's program and table are fixed when it is claimed.
- Ends that take longer than the preparation are still waited for: 124 s in the last 16 generations of the second link [calculated].
