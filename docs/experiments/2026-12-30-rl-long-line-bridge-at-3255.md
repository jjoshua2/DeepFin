# 2026-12-30 · LX · The bridge after A-3255

**Registered before the reading at A-3255. Not launched.** A coordinator who did not write this record reviews it, merges it and starts what it prepares. If that reading is +30 Elo or more, or has no point, LX is not used.

**Amendment of 2026-12-31, before the reading at A-3255: six links, not four.** [The reasons](#amendment-of-2026-12-31-six-links). What follows from it is changed in the text below: the end, the hours, the closing reading's nets, the permit and `chain.links`. No other registered value changes.

**LX is [the bridge](2026-12-24-rl-long-line-after-2175.md#no-standstill) of the plan for the time after A-2175, for the next reading.** The line runs as [`LV`](2026-12-29-rl-long-line-goes-on.md). Its first reading is due after link 9, at A-3255. Below +30 LV ends, and the plan wants single changes on the line itself, one after the other.
**None of these stages is ready.** So the line runs on unchanged for six links, and the card is not idle. It is no way round the reading: the line has ended as the line that was asked about.

| | [`LW`](2026-12-29-rl-long-line-bridge.md), not used | LX |
|---|---|---|
| Begins after | LS's closing reading at A-2175, below +30 | **LV's registered reading at A-3255, below +30** |
| Starts from | `LS-04`, A-2175 | **`LV-09`, A-3255** |
| Links and days | 4 and 4, to A-2655 | **6** and 4, **to A-3975** |
| Readings on the way | none. One closing reading at its end | the same |
| How a generation is made | as in LS | as in LV, which is as in LS |

**Only the name, the record, the parent and the number of links differ from LW's table.** Every value that LW does not change is LV's. A test compares both.

Numbers are marked **[M]** measured, **[C]** calculated.

## Why no stage is ready

As of 2026-12-30. What each one lacks stands in [the plan's queue](2026-12-24-rl-long-line-after-2175.md#the-queue).

- **All of them need a chain whose table changes the recipe.** The code refuses such a table, and a test shows it.
- **1, the larger net,** also needs the owner's word.
- **3, PUCT in self-play,** also needs the program that collects its games.

## What follows

- **It ends at the first change of link at which a stage is ready,** at the latest at A-3975.
- **Its closing reading** compares the last four nets with 3,252–3,255. After six links these are 3,972–3,975. The command is LL's, with `--closing`:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --closing --decision-out O/decision.json
```

| That reading at 256 searches | What follows, by [the plan](2026-12-24-rl-long-line-after-2175.md#no-standstill) |
|---|---|
| below +19 | the queue begins with its first stage that is ready; if none is, another bridge |
| +19 or more | the queue waits, and a second bridge runs for the length of a stage |
| UNREAD | the missing cells are played again |

**Hypothesis:** the line has stopped growing, so the reading is near 0. **Alternative:** it still grows by the old law, which gives +32 over this distance [C].

**Six links tell the two apart as well from here as four did from A-2175** [C]. Four would be a smaller part of the way:

| Links | Up to | By the old law | It reads +19 or more, if the line grows by the law | if it stands |
|---:|---|---:|---:|---:|
| 4, as first registered | A-3735 | +22 | 61% | 5% |
| **6, the length of a stage from here** | **A-3975** | **+32** | **89%** | **6%** |

So a reading below +19 does not prove that the line stands. **While no stage is ready, missed growth costs little, but not nothing.** Another bridge follows either way. It costs a reading of one to three hours, a table and a record, and the count of two readings at +19, after which form A returns, begins anew. It costs more once a stage is ready.

**The bridge after this one needs a table of its own,** ready before A-3975. That is 42 to 52 hours after LX's first claim [C].

### Amendment of 2026-12-31: six links

Written before the reading at A-3255. The independent review of this record's first version, which had four links, proposed it.

- **Six links see growth more often, and false alarms stay rare.** That is the table above.
- **LX starts only after a low reading, and that shifts the odds.** The four nets at A-3255 are the newer side of that reading and the older side of LX's. If they are weak by chance, the first reads too low and the second too high. With that carried along [C]:

| The line grows | +19 or more after 4 links | after 6 links |
|---|---:|---:|
| by the old law | 86% | 98% |
| at half of it | 29% | 47% |
| 10 Elo an e-fold, so it stands | 5% | 6% |

- **No stage waits longer for it.** LX still ends at the first change of link at which a stage is ready.
- **The 4 days stay.** Six links take [42 to 52 hours](#budget) of them.
- **It is the plan's own length:** a stage from A-3255 has 720 generations.
- **Four links stay possible.** The line's permit may name fewer links than the table, never more.
- **The price is room on the disk for two more links,** [see below](#before-the-first-claim).

## Before the first claim

| Check | Passed when |
|---|---|
| LV's link 9 is sealed and the reading that is due there is decided | its point at 256 searches is below +30. The claim recounts it from its games and refuses otherwise. A closing reading does not take its place |
| Only one goes on from A-3255 | LV cannot: its own claim refuses after such a reading |
| The pin | [below](#the-pin) |
| The line's permit | table, pin, folder, 6 links, 4 days |
| The driver's kit | knows LX, `LV-09` as its fork, and the decision file of LV's reading as the fork's decision |
| `LV-REVOKED` | lies beside the links once the first generation is sealed |
| The packer | knows the names of all tables of the line, this one as the last. Else LV's last link is never thinned |
| The room | about 160 GiB, and 1.6 more for each later claim [C]. LV's first two claims asked for 145.4 and 147.0 [M]. So the sixth asks for about 168 [C]. **Each link after the first wants about 10 to 27 GiB made free elsewhere** [C]: from one claim to the next the free space fell by 8.6 GiB at the end of LS, by 25.6 from LV's first claim to its second and by 16.6 from its third to its fourth [M] |

### If the reading is held at another link

`parent.kind` names link 9. **Then LX as it stands is refused,** and nothing starts by mistake.

- **The reading at A-3255 is UNREAD:** LV goes on by its own rule, and the reading is due again after link 10, at A-3375.
- **A link of LV was closed early or skipped:** the reading is due at the first change of link from A-3255 on, and that link has another number.
- **Another table has taken the line over from LV by then,** for a faster loop: the bridge goes on from that table's link and keeps that table's values. It also needs a later name than that table, because the packer takes the last link by name for the newest. So LX is not used, and a new table is.

In the first two cases, if the point there is below +30, `parent.kind` becomes that link, by a dated amendment here and a commit that changes this one value.

### The pin

**The pin is a commit that adds this table to LV's own pin,** `763e392d4`: a table, this record and a test, and nothing that plays, trains, seals or judges. So it needs no proofs of its own, [as LV's did not](2026-12-29-rl-long-line-goes-on.md#the-pin). Somebody who did not write it compares the two lists of files.

**Since the amendment of 2026-12-31 it is the commit that makes this amendment,** directly on `a847ee91f`, which added the table with four links. `a847ee91f` itself is not used as the pin. Both reach main by merge commits.

**If LV runs at a later pin by then,** the same table goes on top of that one. No value changes.

## What ends LX, and the way back

A stage that is ready, the last link, the 4 days, `LX-REVOKED`, or a stop that `close` does not allow. The way back is [LV's](2026-12-29-rl-long-line-goes-on.md#what-ends-lv-and-the-way-back). A second bridge gets later letters and a record of its own.

## Budget

LV's link 1 ran at 408 generations a day, and the first 90 of link 2 at 335 [M, 2026-12-30]. So 720 generations take 42 to 52 hours [C]. The closing reading takes one to three more.

## Registered values

They stand in `scripts/runs/lx.py`. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LX"` |
| `record` | `"docs/experiments/2026-12-30-rl-long-line-bridge-at-3255.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LV-09"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"anew"` |
| `parent.last_reading` | `[null, 30.0]` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `run_change.forward_helpers` | `false` |
| `chain.links` | `6` |
| `chain.days` | `4` |
| `chain.readings` | `[]` |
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
| `lines.A.limits.measured_at.line.gumbel_leaf_cache_entries` | `0` |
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

Open. It begins only if LV reads below +30 at A-3255.
