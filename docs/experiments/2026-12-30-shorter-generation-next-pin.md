# The next pin: four savings that make a generation of the line shorter

**BUILT, OFF (2026-12-30), nothing launched and nothing timed on the card.** Four changes for the pin after [`LV`](2026-12-29-rl-long-line-goes-on.md)'s. Each is off unless a table or a permit asks for it. Three of them change no game and no row. The leaf cache changes no search
by its logic, but on a card it changes the last bits of some answers, so its games are other draws.

Every number says whether it was measured, calculated or guessed.

| | How it is asked for | Games and rows | What it saves |
|---|---|---|---|
| 1. Leaf cache for players that stay | a chain's table: `run_change.gumbel_leaf_cache_entries: 16384` | on a card **other draws of the same kind** | a generation takes 0.90 to 0.96 times as long [calculated, for a learn step and a check that keep up] |
| 2. Work that nobody reads | a chain's table: `run_change.drop_unread: true` | the same, byte for byte | 7 to 9 s of a play of about 150 s [calculated] |
| 3. No second identity collect | a link's permit: `identity_played` | the same | 258, 268 and 354 s in `LV`'s first three links, 263 to 726 s in `LS`'s four [measured] |
| 4. One folder of compiled programs | a link's permit: `programs` | the same | about 230 s a link [calculated: 77 to 89 s of compiling and one start of a block, which costs 148 s, both measured in `LV`] |

A link of `LV` has 120 generations and takes about seven hours, so 3 and 4 are worth about 1% each [calculated]. **1 and 2 shorten the play. The line gains by them only as far as the learn step and the supervisor's check do not already end after the play.**
Blocks stay at twelve.

## What each one does

### 1. The leaf cache

A player that stays takes the next net's weights in place, and nobody had tried the cache under that, so a table could not ask for both. Now the cache is told of the new net in three ways, each of which is enough:

- the player drops every cache at the start of each generation, as a process that has just started has none;
- the running net says that its weights have changed (`weights_changed`);
- the cache's own token sees it: it holds the version of every tensor and a sample of its numbers.

The player's record says how many answers it held and how many were left with the new net, and the audit rejects a generation in which any were left or a player says nothing of it.

**Why it needs a table.** A cached answer has the rounding of the batch that it came from, and a batch that has lost rows to the cache is run at another size. On the processor a net that gives each row the same answer in any batch plays the same games with and without the cache. On the card
no net does that. So it is of the kind of another number of players: the same recipe, other draws. [The rule for later pins](2026-12-24-rl-long-line-newer-pin.md#later-pins) names it among what may not come in by a pin alone.

### 2. Work that nobody reads

With `drop_unread`

- a ply without a row (three of four) keeps no planes, no prior and no root statistics;
- its policy is worked out only where its move is drawn from it, or where the row two plies before trains on it;
- the diagnostics of the search's policies are not worked out;
- at the end of a game the tables are asked for a best move only for a position inside them of which a row is built, and no final board is replayed for a route that is not taken. In the line no row got its move from the tables: 0 of 15.1 million, in every twelfth generation up to
  2,425 [measured]. A game goes on in the tables only while its result there is open, and then they name no best move;
- a leaf in the tables is asked for its distance (DTZ) only where the fifty-move rule needs it. What is lost: at the other leaves the two tables are no longer compared with each other;
- a player looks at the place of the net's weights at every 64th forward and once after its last game, and not at every forward. They never moved in the line: 0 new captures in all sealed generations up to 2,390 [measured]. A player whose weights did move ends with an error, and its
  generation is not sealed.

A record holds `None` where something was left out, so a reader that was forgotten fails at once and reads no zeros. Each player counts what it left out, and the audit compares that with the table.

**Left alone:** encoding the planes in the search itself (about 0.8 s [calculated] for a change in the C code), the columns that no loss of the line reads, the sizes of the programs, the arithmetic at the root.

### 3. The identity collect

Each link first plays a few registered games again and compares them with a sealed run's. **The guarantee stays,** because the answer goes by the code, the native modules, the interpreter with its packages, the driver, the card, Stockfish, the tablebases and the reference, and by nothing of the
line: no net, no opening and no setting of the table. Where none of these is another one, the same games and the same rows come out again. So a permit may name the sealed link that has made the collect, and the claim compares:

| What the collect goes by | How it is compared |
|---|---|
| code, native modules, the interpreter's path, bank, reference | by the permits and start records of the two links, also in every recount |
| packages | names, versions and times of installation, written into the job's log when it made the collect, and read again at the claim |
| interpreter, and the C, mathematics, C++ and OpenMP libraries of the system | place, size and time of the interpreter's own file behind its links, and of every library that it says it has loaded with those four, in the same way. An upgrade of the system puts others in the same places without a boot |
| Stockfish | place, size and time of the file behind its links, in the same way. The registered recipe names only where it lies. The collect labels every row with it at one node, and the labels are compared: with a later build in the same place a small collect had the same games and other rows [measured by the review]. The line's own rows have no such labels |
| tablebases | place, size and time of every table behind its links, in each folder of the registered path, in the same way. A table more or less is seen, too. The collect plays with them, and so does the line. These are 1,020 files, and the look takes 0.05 s [measured] |
| driver | its files, in the same way. The card is not asked |
| card | by the boot, whose number is compared: a card is not changed without one |

Anything else than equality refuses the claim, and a permit without the name makes the collect. A collect that was itself only named cannot be named again. A boot in the middle of a link is as before: a resume does not repeat the collect.
**The environment's variables are not compared:** a job has them from the shell that starts its link, so a link that names a collect has to be started as the one that made it. Nor is the content read of a file whose place, size and time are the same.
What the job cannot look at is written down as `null`. That ends no job, because the collect itself does not need it, but it is never the same later, so such a collect cannot be named.
**It takes effect from the second link of the new pin on:** older jobs did not write down what they saw of the machine.

### 4. One folder of compiled programs

Every link compiles the same seven programs. Its first generation then has players that do not stay, so the first block ends after one generation. With `programs` in the permit `<run>/forward-cache` is a symbolic link to a folder that the links share.
Triton's lists of files hold whole paths, which is why copying the folder failed. So torch, triton and the driver get the folder's own path. It may lie in no run's folder, because it is emptied there. The rule for emptying it is the old one: another torch, CUDA, Python or network code, a fill that did not finish, a missing program, more than 2 GiB.

**A fault in the folder would now meet every later link,** so two things are new, for a run's own folder too:

- `filled.json` lists size and digest of every file of torch's and triton's parts. Before a job's players start they are compared. If one is torn or gone, all programs are made anew in the same try and no job fails. Without that a torn file ended every try and every later link at the same place: torch's sources by an
  error, its libraries by a signal, after which nobody can say anything [measured on the processor, by the review]. In the line these are 1,300 files of 46 MB. The look takes 0.1 s, and 0.4 s when they have to be read from the disk [measured]. It is made once for each block, and once or twice for a single job.
- A player that makes no programs itself and in which one does not run takes `filled.json` away, as it did for one that is missing. That job fails, and the next try makes all anew. It is so for a kernel, too, that the driver refuses though its file is whole.

The driver's own part changes while the line plays and is not compared. **If the players end by a signal although the listed files are whole, the folder has to be deleted by hand.**

## Tests

On the processor, without a card:

- Whole collects with fixed seeds, with and without `drop_unread`: equal `games.jsonl`, equal digest of the rows, equal statistics. As in the line; with moves drawn from the policy; with a row of every ply; and on the strict route with the repository's three-man tables, where fewer distances and fewer best moves
  are asked for.
- 4,000 positions with three men, with a distance only where it is needed: the same answers.
- Three generations by players that stay and keep leaves, with both forms of the net: rows, games, statistics and the cache's own counters are those of fresh processes. With a net that gives each row the same answer in any batch they are those without a cache. A player that forgets nothing plays
  other games, and the audit rejects it.
- The tiny line with real processes: a block of three generations with `drop_unread` has the games, rows, nets, averages and optimizers of single jobs without it. With the cache as well the block is whole, every generation hits, and the audit and the recount pass.
- Three links, of which the later two name the first one's identity collect, through claim, walk and recount. Refused: another boot, driver, interpreter, system library, Stockfish, table or set of packages, a part that one of the two did not see, another pin, a link that made none, a changed log.
  Stockfish and the tables are stand-ins there: each is swapped by size, by time and by a link that leads elsewhere.
- A second run finds the programs in the shared folder when the first run is gone. Then all of its files are cut in the middle: the third run makes them anew and plays, and the fourth finds them.
- With everything off, the tiny line and four whole collects give the games, rows, nets, averages and optimizers of `LV`'s pin, each with its own native module [measured by the review].

## Not shown yet

- **Nothing here has run on a card,** and no saving was measured. The seconds and percentages above are calculated from sealed generations of the line.
- **That triton takes no file away after the filling** is not shown. In four links of the line none was written after it [measured by the review]. If one did go, the next block would make all programs anew and say so in `forward_fill`; the games would be right and the time would be lost.
- **The tiny line with the cache passed at the second try.** At the first its trainer stood still for 99 s between its last update and its readings, where 0.4 to 1.1 s are usual [measured], so the block ended after one generation, as it should after 60 s. That is where the net is saved. A slow disk is the likely
  cause [guessed]; it was not proven.
- **An answer of an earlier net was met only after some generations** in the test with the player that forgets nothing: two generations in a row need not share an opening. So equal games over one or two generations do not show that a cache is emptied. The count of answers that are left does, in every generation.

## What the card has to show

| Proof | Passed when | Card |
|---|---|---|
| 1. **A replay of the last generation before the change,** at the new pin, from its own net, openings and seeds, with the settings that the next link will have: `drop_unread` on if its table asks for it, else off | `games.jsonl` is equal byte for byte and `content_digest` gives the same digest for the rows | about 5 minutes [calculated: 85 s of compiling, 150 to 200 s of play] |
| The same with `drop_unread` off, only if it was on and the first is not equal | as above. It tells the pin from the setting | 5 minutes |
| 2. **The same net, openings and seeds with the leaf cache as well** | read against 1, in this order. **First the network's work, which is counted:** the number of its calls, and the rows that the cache took out of them. If neither is less by more than 3.4%, the table does not ask for the cache, whatever the clock says. **Second the seconds of play:** the table asks for the cache if the play is shorter, too. If it is shorter by less than 10%, both are played once more in the other order, and both pairs have to say so | about 5 minutes, or 15 with the second pair [calculated as above] |
| 3. **One block of three generations with players that stay and the cache,** on a copy of the line | from the second generation on every player held answers and had none left at the new net, all of them hit, and `leaf_cache_never_hit` is empty. No replay shows this, because its players are new | about 15 minutes [calculated: 85 s of compiling, 148 s to start a block, 3 times 210 s], and 4 to 6 more if the copy has to make the identity collect |
| The first link at the new pin | makes the identity collect and fills the shared folder, as every link does today. Its log names all six parts of the machine, none as `null` | none beyond today's |
| The second link | names the collect and finds the programs: its first job is a generation without `forward_fill`, and its first block has twelve | none |

Nothing else works on the machine during 1 to 3. **What the line gains by a shorter play follows from the sealed times of its learn step and its check, and not from a race of short blocks.** The first plan had one: four cells of five generations, off, on, on, off, 65 minutes. It could not have told what it was for. The same contrast over seven sealed links
in which nothing was changed (628 windows, which overlap) has two standard deviations of 21% from seal to seal and of 20% for the play alone, and 1.4% for the number of network calls [measured by the review, beside other work on the machine]. The gain that is expected is 4 to 10%.

**Why the count decides before the clock in 2.** From one generation of the line to the next, with nothing changed, two standard deviations are 3.4% for the number of network calls and 37% for the seconds of play [measured, 754 pairs in the same seven links]. With a cache that saves nothing, two pairs would still both look shorter one time in four by luck
[calculated by the review]. **Why the rows are counted beside the calls:** the cache takes rows out of a call, and a whole call only where it answers all of its rows. In a small run on the processor it left out 5.2% of the rows and 1.1% of the calls ([measured](2026-12-21-speed-lever-gpu-qualification.md#cpu-smoke-2026-12-21)).
So the calls alone could hardly speak for it. They are `gumbel_leaf_batches` in `stats.json`, and the rows left out are `hits` of `leaves` in each player's `leaf_cache`.
**For the rows the 3.4% is a share of the search's leaves, `hits / leaves`, which is larger than the share of the network's rows:** 11.1% against 5.2% in that small run [both measured].

**Without the card,** as the rule for later pins asks: two small generations at both pins on the processor, and the list below, read by somebody who did not write the changes.

**Added on 2026-12-31: the table that asks for 1 and 2 is [`LY`](2026-12-31-rl-long-line-faster.md),** from A-3255 on, if the reading there lets the line go on. Its record has the rules of the three proofs as they will be judged, and what else has come to main since this list.

**In what order.** `identity_played`, `programs` and the repaired gate need a new pin and no table. `drop_unread` and the leaf cache need a table that continues the line. If the replays speak against the cache, that table can ask for `drop_unread` alone.

## What differs from LV's pin

LV runs at `763e392d4`. In everything that a job, its supervisor, the audit and the readings run:

| File | Why |
|---|---|
| `utils/gpu_gate.py`, `scripts/rl_run_block.py` (a comment) | #2251: a process that is ending does not end a block by itself |
| `mcts/_mcts_tree.c` and `.pyi`, `mcts/search_options.py`, `uci/__main__.py`, `engine.py`, `root_parallel_gumbel.py`, `search.py`, `selfcheck.py` | #2243: the repetition rule in the engine's PUCT search. **Self-play and the readings search with Gumbel;** of the C code only the two PUCT descents and the setter of the rule changed. The native module has to be built anew |
| `simple_rl/common.py`, `evaluate.py`, `lineage.py`, `scripts/simple_rl_loop.py` | #2261: a run's generations are listed by their numbers. As text, 10,000 would come before 9,999. It plays and trains nothing otherwise [by reading the diff] |
| `scripts/runs/lx.py` (new) | #2253: a table for after A-3255, which only a permit for it uses |
| `scripts/validate.py` | lists of tests |
| `selfplay/network_turn.py`, `state.py`, `finalize.py`, `resume.py`, `config.py`, `mcts/gumbel_c.py` | 2: what is left out, behind `drop_unread` |
| `tablebase.py`, `tb/label_tables.py` | 2: a distance only where it is needed, behind the same setting |
| `inference.py` | 2: how often the graphs' place is looked at; every time without the setting |
| `simple_rl/collect.py`, `common.py`, `union.py`, `scripts/simple_rl_loop.py`, `vp_checks.py` | 2: the setting, its record and its refusals. 1: the caches are dropped |
| `mcts/leaf_cache.py`, `simple_rl/players_ahead.py` | 1: dropping, and the player's word |
| `simple_rl/compiled_forward.py` | 1: a net that takes other weights says so. 2: it is looked at again at once. 4: the folder's own path, and the digests of its files |
| `scripts/run_table.py`, `run_checks.py`, `runs/__init__.py` | 1 and 2: what a table may ask, and its proof |
| `scripts/run_identity.py` (new), `rl_run_phase.py`, `vn_control.py`, `vo_control.py`, `vp_control.py` | 3: a plan without the collect; the identity job writes down what it sees of the machine |
| `scripts/run_control.py`, `vp_operator.py` | 3 and 4: the two fields of a permit |
