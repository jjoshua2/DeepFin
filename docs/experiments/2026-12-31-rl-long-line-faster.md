# 2026-12-31 · LY · The long line goes on after A-3255 with a shorter generation

**Registered before the reading at A-3255. Not launched.** A coordinator who did not write this record reviews it, merges it and starts what it prepares.

**LY is [`LV`](2026-12-29-rl-long-line-goes-on.md) with the settings of [the next pin](2026-12-30-shorter-generation-next-pin.md) switched on, and nothing else is new.** The plan for this time names the way in: [how a faster loop comes in](2026-12-24-rl-long-line-after-2175.md#how-a-faster-loop-comes-in). LY takes over LV's chain at the end of link 9, right after the reading there,
and keeps what is left of it: the reading at A-4935 with its limit of +30, the 14 days from LV's first claim, the openings and the opponents.

| | LV | LY |
|---|---|---|
| Starts from | A-2175 | **A-3255,** the end of LV's link 9 |
| Links in the permit | 23 of 120, to A-4935 | **14 of 120, also to A-4935.** The table says 23, as LV's does |
| Days | 14, from its first claim on 2026-12-30, 06:03 | the same 14, so until 2027-01-13, 06:03 |
| Reading at A-3255, +30 | after link 9 | already held, as LV's |
| Reading at A-4935, +30 | after link 23 | **after link 14** |
| Leaf cache, `gumbel_leaf_cache_entries` | 0 | **16,384 answers of the net for each player** |
| Work that nobody reads, `drop_unread` | done | **left out** |
| The identity collect | in every link | **in link 1.** From link 2 on the permit names that one |
| Compiled programs | made in every link | **one folder for all links,** named by the permits |

The first two settings stand in the table, the last two in the permits. **Every other value is LV's,** and a test compares them one by one. The table says 23 links because the code asks every table for room for all its readings, also for one that the line has held; only the line's permit ends the line at A-4935.

Numbers are marked **[M]** measured, **[C]** calculated, **[G]** guessed.

## When it begins

| LV's reading at A-3255, at 256 searches | [The proofs on the card](#the-proofs-on-the-card) | What goes on |
|---|---|---|
| **+30 or more** | **all three passed, at LY's pin** | **LY** |
| +30 or more | one failed, is missing, or the time is over | LV, with its link 10, as it is |
| below +30 | not played | not LY and not LV: [`LX`](2026-12-30-rl-long-line-bridge-at-3255.md) |
| UNREAD | not played | LV, by its own rule |

- **The clock brings the change, not the reading.** The plan asks for that, and it is so here: LY would be right at any change of link. It waits for this one because the plan prefers the time right after a reading, and because the card is free then for the proofs. So a high reading is no reason for the change, and it says nothing for it.
- **The code would let LY go on after UNREAD, too.** This record does not: one distance should have one loop, and an UNREAD is played again or carried on by LV.
- **LV cannot go on beside LY.** Once LY has sealed a generation, a claim of LV's link 10 is refused, and the other way round.
- **LV's driver claims link 10 by itself** as soon as the reading says +30 or more. It has to be held before that, while the reading is played.

## Hypothesis, control and yardstick

**Hypothesis:** the generations come 1.05 to 1.15 times as fast and teach as much as before. The leaf cache gives a generation in 0.90 to 0.96 of its time and the work left out 7 to 9 s of a play of about 150 s, as far as the learn step and the check do not end later [C]; the two savings between links are about 1% each [C]. **Nothing of it was timed on the card before the proofs.**

**The control for the time** is LV's own sealed links. **There is no control for the strength.** What the change could cost there is far below what a reading can see.

**The deciding yardstick is LV's second reading, unchanged:** 4,932–4,935 minus 3,252–3,255 at 256 searches, 1,600 openings with both colours. **At +30 or more the line needs another record to go on; below it ends.** `R` is LY's link 14:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json
```

By the old law of growth it gives +67 [C, the plan].

### What the games are after the change

**LY's games are other draws than LV's would have been.** An answer that comes from the cache was rounded in another batch than the one that the net would run now, and a batch that lost rows to the cache runs at another size. So the last bits of some answers differ, and with them, after a while, the moves. It is the same recipe: the same net, openings, seeds, searches and rules.
It is of the kind of another number of players, and that is why it needs a table. `drop_unread`, the named identity collect and the shared programs change no game and no row.

### What the first reading after the change can tell, and what not

- **It tells whether the line grew by +30 or more from A-3255 to A-4935.** All 1,680 generations in between are LY's, so this distance has one loop. The reading at A-3255 lies wholly before the change.
- **It cannot tell what the cache did to the strength.** It measures growth and change together, nothing is compared with a line without the cache, and it is good to about ±21 Elo. A cost of a few Elo is lost in it.
- **A reading below +30 is therefore no finding against the cache,** and one far above it none for it. It is judged by the plan like any other.
- **One thing to say with it:** the older four nets were made by LV and the newer four by LY.
- **What would show a fault of the cache** is not the reading but the audit of every generation: a player that still holds an answer of an earlier net rejects the generation, and the line stops. A cache in which nothing ever hits stops nothing. It gives no wrong answer, it only saves nothing: the job's log warns and `leaf_cache_never_hit` names the player, so [a person looks there](#the-first-links).

## Before the first claim

| Check | Passed when |
|---|---|
| LV's link 9 is sealed and its reading decided | its point at 256 searches is +30 or more. The claim counts it again from its games |
| LV's driver is held | it waits at a person's hold and has claimed no link 10 |
| The proofs on the card | [below](#the-proofs-on-the-card): all three passed, at the commit that is LY's pin |
| Two small generations at LV's pin and at LY's, on the processor | equal games, rows, nets, averages and optimizers, with LV's block, by the plain and by the compiled net; and the same with `drop_unread` on at LY's pin. **Passed on 2026-12-31** [M]: of 42 and 48 sealed files none is another one, and with `drop_unread` only the collect's manifest and statistics are. It was played at `91e254ca5`; the commits after it change tests, texts and the list of tests |
| [What differs between the two pins](#what-differs-from-lvs-pin) | read by somebody who wrote none of it |
| The line's permit | table, pin, folder, **14 links,** 14 days |
| `LV-REVOKED` | lies beside the links once LY's first generation is sealed |
| The packer | knows the names of all tables of the line, this one as the last |
| The room | [about 170 GiB free before the proofs](#room), 162 after them [C] |

### The proofs on the card

They are those that [the next pin's record](2026-12-30-shorter-generation-next-pin.md#what-the-card-has-to-show) asks for, in the pause after the reading at A-3255, with nothing else at work on the machine. The rules here were written before any of them ran. **At the first one that fails the rest is not played, and LV goes on.**

| | What is played | Passed when | Card |
|---|---|---|---|
| 1 | A-3255 again at LY's pin, from its own net, openings and seeds, with `drop_unread` and without the cache, by the compiled programs of link 9 itself | `games.jsonl` is equal byte for byte, and the rows have the same `content_digest`. No program is made anew, so other games cannot come from its rounding, and **the first answer counts** | about 4 minutes [C, from 206 s for A-1455 in the same way, M] |
| 2 | the same with the cache, too | **first the count:** the calls of the net, or the share of the search's leaves that the cache answered, is more than 3.4% (calls fewer by that much, or `hits` / `leaves` above it). **Then the clock:** its play is shorter than that of 1, from the first move of any player to the last player's last record. If it is shorter by less than 10%, both are played once more in the other order, and both pairs have to say so. And every opening was played as often as in 1 | about 4 minutes, 12 with the second pair [C] |
| 3 | one block of three generations by players that stay, with LY's own table, from LV's link 9, in a folder of its own | each generation passes the line's own audit. From the second one on every player held answers of the net before and had none left at the new one, each of them hit, and `leaf_cache_never_hit` is empty. The identity collect's log names all six parts of the machine | 20 to 35 minutes [C, from LV's links, M] |

- **All together 28 to 52 minutes are likely [C], 75 are planned, and at 120 the proofs end** wherever they are. An end by the clock is no pass, and neither is one by a game, a card that answers late or a block that breaks. Such a proof can be given again; a failed one is not.
- **Proof 3 is what the plan asks for two changes at one time:** that they ran together once, not on the line itself. It is also a rehearsal of LY's claim, because it takes the same parent, reading, table and pin.
- **No copy of the line is made for it.** A link carries the small files of all generations before it, about 44 GiB at A-3255 [C]. The proof's folder has hard links to them, and copies of the last generation and of what the jobs write anew, less than 1 GB. Size and time of every linked file are compared at the end. **As long as the proof's folder is there, thinning link 9 frees no room,** so a person deletes it after the verdict.
- **If proof 2 speaks against the cache,** nothing is lost: LV goes on, and at a later change of link a table with `drop_unread` alone can go on from there, by a dated amendment here.

## What differs from LV's pin

LV runs at `763e392d4`. [The next pin's record](2026-12-30-shorter-generation-next-pin.md#what-differs-from-lvs-pin) has the list up to #2265. What came to main beside and after it, in all that a job, its supervisor, the audit, the readings and the program that plays them can load [M, by a walk over the imports]:

| File | Why | Plays, trains or judges otherwise? |
|---|---|---|
| `utils/gpu_gate.py` | #2258: the processes are looked at first, and when they refuse the card is not asked | no. It refuses in the same cases |
| `selfplay/manager.py` | #2259: the search tree keeps its memory at a reset, up to 256 MiB | no: the tree is empty after either way. The replay plays with it |
| `replay/shard.py`, `replay/dataset.py` | #2262: a small field of a shard is one file and not many. A number with a fraction in a field of whole numbers is refused. A row without the mark `is_network_turn` counts as the net's turn | the rows are the same, only their files are others; the digest goes by the content. Every row of the line has that mark |
| `simple_rl/learn.py`, `scripts/simple_rl_loop.py` | #2260: settings that nothing would read are refused before the collect; the probe file is written whole or not at all; a sync before the seal when no supervisor follows. #2267: the text of one refusal | no. The line's recorded settings are accepted and give the trainer the same values [M]. Its probe exists already, and its jobs run under a supervisor, so there is no further sync |
| `train/trainer.py` | #2255: a decay setting takes effect under nadamw, adamw and soap | no. The line leaves it at its default, the 1e-4 that was fixed there |
| `scripts/arena_standard.py` | #2256: a sealed mode that nobody could start is gone, and a timed run's row says less | no. The program that plays the readings takes its evaluator and its search shape from this file, and neither changed |
| `replay/disk_buffer.py`, `scripts/run_control.py`, `scripts/run_pack.py` | #2267: comments and help texts | no |
| `stockfish/pid.py`, `utils/config_yaml.py` | #2257: limits of the old loop's controller are checked | not used by the line |
| `scripts/runs/lx.py` | #2266: six links | no. A table of its own |
| `scripts/runs/ly.py`, `lz.py` (new) | this record and [the way back](2026-12-31-rl-long-line-faster-back.md) | |

- **Of the native modules only `mcts/_mcts_tree.c` changed,** in the two descents of the PUCT search (#2243), so all of them are built anew. The line plays and is read with Gumbel.
- **The yardstick is the same.** The program that plays the readings did not change, and of what it loads nothing that it calls does anything else than before [by reading]. That matters, because the reading at A-4935 may take games of 3,252–3,255 from LV's reading.
- **Not loaded by any of them** [M]: the engine for UCI (`uci/`: #2243, #2263), `eval/arena_durable.py` and `strict_arena_history.py`, `tune/trainable_init.py`, and the tools `elo_vs_sims.py`, `match_vs_handicapped_sf.py`, `ordo_pooled_fit.py`, `ratchet_slope.py`, `shrink_ffn_checkpoint.py`, `status.py`, `validate.py` and `validate_time_mgmt.py`.

**The pin is the commit that has this table and record and no other program file than the ones above.** A later commit of main needs a new list and new proofs.

## The first links

- **Link 1 is as long as one of LV's.** It makes the identity collect, because no older one wrote down what it saw of the machine, and it fills the shared folder of programs. Its first generation stands alone in its block, as in every link of LV.
- **From link 2 on** the permit names link 1's identity collect. Then the first job is a generation, it finds its programs, and the first block has twelve. After a boot, or when any of the parts that the claim compares is another one, the claim refuses the name, and the link makes the collect itself. Later links then name that one.
- **After the first block a person looks:** every generation passed its audit, the players' `stays` say that none kept an answer of an earlier net, `leaf_cache_never_hit` is empty, `unread_dropped` counts are there, and the time from seal to seal stands beside LV's last blocks. Nothing is stopped for the time.

## Room

- **The claim asks for as much as LV's link 10 would,** about 160 GiB [C, from 145.4 to 152.0 for LV's links 1 to 5, M], and the driver of either line does not try with less than 162 [C].
- **So about 170 GiB have to be free when link 9 is sealed,** because the proofs leave up to 8 GB behind [C]: five copies of the compiled programs with 0.4 GB each [M], two to four generations of games, and one block. With less than that, a person deletes these parts after the verdict and before the next claim, LY's or LV's. The answers and the logs stay.
- **A shorter generation fills the disk faster,** by the same 1.05 to 1.15 a day. Per link nothing changes, but for fewer files: about 2,900 a generation in place of 13,000 to 14,000 [C, #2262].

## What ends LY, and the way back

- **What ends it:** a reading below +30 at A-4935, link 14, the 14 days, `LY-REVOKED`, or a stop that `close` does not allow.
- **Before LY has sealed a generation** nothing is lost: its link 1 is put aside, and LV's link 10 is claimed from A-3255 at LV's pin and under LV's permit. If the audit has rejected that first generation, LY is not claimed again at its pin.
- **After that LV cannot go on, and its pin is no way back either.** The code at `763e392d4` refuses a table that goes on from LY, because it knows neither of the two settings [M, by the second reading]. A fault of the pin itself is mended by a later commit.
- **The line goes back to LV's values by [`LZ`](2026-12-31-rl-long-line-faster-back.md),** a table that continues from LY's last sealed generation.
- **When to go back:** when the audit rejects a generation for the cache or for the work left out, when a job fails twice for one of them, or when LY's generations are not shorter than LV's in quiet hours.
- **A rejected generation is not played again.** The first rejection ends the link for good; only a job that failed gets a second try. The link can then be closed, as [the line's first record](2026-12-23-rl-scratch-long-line.md#links) allows it, but **no later claim runs at the pin at which a generation was rejected, LZ's neither.** [Which pin LZ has in each case](2026-12-31-rl-long-line-faster-back.md#the-pin) is fixed in its record.
- **The two savings between links need no table to go back:** a permit that does not name them has neither.

## Budget

1,680 generations take about 108 hours at LV's pace so far, 232 s each [C, from A-2175 to A-2668 in 31.8 hours, claims and all], and 94 to 103 hours at 1.05 to 1.15 times that [C]. From the early morning of 2027-01-02 that is the evening of 2027-01-06, six days before the permit ends. The proofs cost at most two hours of the card, and the gain is 5 to 14 hours up to A-4935 [C]. So they pay in either case, if the hypothesis holds.

**Confounds:** the pin, the cache and the work left out change at one time, so a change of the pace belongs to all of them together. Proofs 1 and 2 tell the cache's part of the play alone. The state of the graphics driver changes the pace by more than the whole expected gain from day to day.

## Registered values

They stand in `scripts/runs/ly.py`. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LY"` |
| `record` | `"docs/experiments/2026-12-31-rl-long-line-faster.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LV-09"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `run_change.forward_helpers` | `false` |
| `run_change.gumbel_leaf_cache_entries` | `16384` |
| `run_change.drop_unread` | `true` |
| `chain.links` | `23` |
| `chain.days` | `14` |
| `chain.readings` | `[{"generations": 1080, "least": 30.0}, {"generations": 1680, "least": 30.0}]` |
| `chain.band` | `[0.45, 0.58]` |
| `control` | `"A"` |
| `lines.A.generations` | `120` |
| `lines.A.change` | `{}` |
| `lines.A.limits.measured_at.fork.sims` | `100` |
| `lines.A.limits.measured_at.fork.fast_sims` | `16` |
| `lines.A.limits.measured_at.fork.collect_procs` | `6` |
| `lines.A.limits.measured_at.fork.gumbel_leaf_cache_entries` | `0` |
| `lines.A.limits.measured_at.fork.resign_threshold` | `-0.93` |
| `lines.A.limits.measured_at.fork.value_search_weight` | `0.0` |
| `lines.A.limits.measured_at.line.sims` | `100` |
| `lines.A.limits.measured_at.line.fast_sims` | `16` |
| `lines.A.limits.measured_at.line.collect_procs` | `6` |
| `lines.A.limits.measured_at.line.gumbel_leaf_cache_entries` | `16384` |
| `lines.A.limits.measured_at.line.resign_threshold` | `-0.93` |
| `lines.A.limits.measured_at.line.value_search_weight` | `0.0` |
| `lines.A.limits.calls.least` | `0.8` |
| `lines.A.limits.calls.most` | `1.25` |
| `lines.A.limits.full_visits_min` | `0.95` |
| `value_drift` | `null` |
| `disk.floor_gib` | `40` |
| `disk.claim_min_gib` | `120` |
| `panel.book.file` | `"openings_ll/panel_2400.jsonl"` |
| `panel.book.sha256` | `"6b2e1c6921f4988fbc523626cf14ca913efeaaf7f8667341c0895907e015f5c4"` |
| `panel.ladder` | `["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"]` |
| `panel.start_rungs.100` | `"n2048"` |
| `panel.start_rungs.256` | `"n3072"` |
| `panel.pilot_chunks` | `[16, 17]` |
| `panel.order` | `[]` |
| `seal_beside_ends` | `true` |
| `block.generations` | `12` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |
| `block.trainer_first` | `true` |
| `block.trainer_holds` | `true` |
| `block.stays` | `"at_seal"` |

## Verdict

Open.
