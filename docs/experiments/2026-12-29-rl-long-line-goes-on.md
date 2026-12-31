# 2026-12-29 · LV · The long line goes on after A-2175 as it runs

**[Runs since 2026-12-30, 06:02](#the-start),** from A-2175, because [LS's closing reading](2026-12-28-rl-long-line-job-stays.md#the-closing-reading-at-a-2175) gave +51.1 Elo [30.6, 71.5] at 256 searches, where +30 was needed. What stands between here and "The start" was written before that reading.

**LV is form A of [the plan for the time after A-2175](2026-12-24-rl-long-line-after-2175.md#form-a-the-unchanged-recipe-goes-on),** under the next free letters and from the line that runs now, [`LS`](2026-12-28-rl-long-line-job-stays.md). The plan calls it `LP` and lets it begin at LM's end; its notes say that name and parent are to be changed. **Nothing else is new:** the plan's
limits, distances, days and first opponents, and LS's way of making a generation. The other way on, for a reading below the limit, is [`LW`](2026-12-29-rl-long-line-bridge.md).

| | LS | LV |
|---|---|---|
| Starts from | A-1695 | **A-2175,** the end of LS's link 4 |
| The chain | goes on from LL | **begins anew:** fork, days and readings count from A-2175 |
| Links | 4 of 120 in the permit | 23 of 120, to A-4935 |
| Days | 9, from LL's first claim | 14, from its own first claim |
| Readings | the closing one, +30 | after 1,080 and after 1,680 generations more, **+30** each |
| First opponent of a reading's pilot | 1,536 nodes at 256 searches, 768 at 100 | 3,072 and 2,048, as in the plan |
| How a generation is made | | **the same** |

**"The same" is every other value of the table.** A setting that a table leaves out goes back to an old one without a word, so the table is built from LS's own, and a test compares the two value by value. These stay, which the plan's `LP` does not have:

- blocks of twelve generations, each block made by one job that keeps its six players (`stays`, `trainer_holds`);
- players that begin beside the trainer, after its first update, with the net of the generation before the last (`players_ahead`, `older_net`, `trainer_first`);
- a collect that is sealed beside the ends of its players, and players without torch's compile helpers (`seal_beside_ends`, `forward_helpers`).

**A walk of a tiny line** with real processes takes this step: a link with LS's block, a closing reading, and then a chain that begins anew. It makes the games, rows and nets that the next link would have made (`tests/test_run_way_back.py`).

## When it begins

| LS's closing reading at 256 searches: 2,172–2,175 minus 1,452–1,455 | |
|---|---|
| **+30 or more** | **LV** |
| below +30 | not LV. [`LW`](2026-12-29-rl-long-line-bridge.md), because no stage with a change is ready |
| UNREAD | neither. The missing cells are played again |

The point decides and not the interval. 100 searches stand beside it and decide nothing.

## Hypothesis, control and readings

**Hypothesis:** strength goes on growing by the logarithm, about 160 Elo for each e-fold of generations. **Alternative:** growth is dying. **Control:** the four nets at the fork, 2,172–2,175.

| Reading | Compares | By the law | Goes on from |
|---|---|---:|---:|
| after link 9, A-3255 | 3,252–3,255 with 2,172–2,175 | +65 | **+30** |
| after link 23, A-4935 | 4,932–4,935 with 3,252–3,255 | +67 | **+30** |

- **The deciding yardstick is LL's:** the point estimate at 256 searches, 1,600 openings with both colours, four nets on each side. `R` is the link at whose end the reading is due:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json
```

- **Below +30 the chain ends,** and [the plan's form B](2026-12-24-rl-long-line-after-2175.md#form-b-one-change-after-the-other) begins at that generation. After +30 or more at A-4935 the line needs another record.
- **The error rates** of such a reading stand in the plan.
- **Neither reading says anything about the older net or about `stays`.** Both sides of each have been made with the older net, and `stays` changes no game.

## Before the first claim

| Check | Passed when |
|---|---|
| LS's link 4 is sealed and its closing reading decided | its point at 256 searches is +30 or more. The claim recounts it from its games and refuses otherwise |
| Only one goes on from A-2175 | no link of `LW` lies beside the line. The claim looks for one |
| The pin | [below](#the-pin) |
| The line's permit | table, pin, folder, 23 links, 14 days |
| `LS-REVOKED` | lies beside the links once the first generation is sealed |
| The packer | knows the names of all tables of the line, this one as the last. Else LS's last link is never thinned |
| The room | about 145 GiB [calculated], [see there](#room) |

### The pin

**The pin is a commit that adds this table to LS's own pin,** `4be799724`, and nothing that plays, trains, seals or judges. Main has gone on since: the search code in C has changed there, for the engine's play over UCI. So the merge itself would need the proofs of a new pin, and this commit needs none.

- **What differs from LS's pin:** two tables under `scripts/runs`, two records, and tests. Every other file is the same byte for byte, and the extensions are copied with their build records. Somebody who did not write it compares the two lists of files.
- **The claim's identity collect** plays sealed games again and compares them, as at every change of link.
- **A later pin** comes in by [LO's rule](2026-12-24-rl-long-line-newer-pin.md#later-pins).

## Room

| Claim after | Needs, GiB | Free then, GiB |
|---|---:|---:|
| A-1695 | 138.9 | 174.0 |
| A-1815 | 140.5 | 162.5 |
| A-1935 | 142.1 | 181.3 |
| A-2055 | 143.8 | 172.7 |

- **Measured at LS's four claims.** The need grows by 1.6 GiB a link, so A-2175 wants about 145.4 [calculated]. The plan had said 146.
- **Between the last two claims the free space fell by 8.6 GiB.** If that goes on, about 164 GiB are free at A-2175, so 19 more than needed. It would be 8 more at A-2295 and **2 too few at A-2415** [calculated].
- **So from the third claim on about 10 GiB a link have to come from elsewhere,** 206 up to the last claim [calculated]. The plan has 8 a link. Nothing is deleted by this record.
- **Added on 2026-12-31: LV's own claims show a faster fall.** The first four asked for 145.4, 147.0, 148.7 and 150.3 GiB, and 184.6, 159.0, 200.0 and 183.4 were free [measured]. Before the third, room had been made. From the third to the fourth the free space fell by 16.6 GiB.
- **The claim after A-3255 wants about 160 GiB,** link 10's or LX's first. If the free space falls by 10 to 16.6 GiB at each of the six claims until then, 84 to 123 are free. **So 37 to 76 GiB have to be made free before** [calculated].

## What ends LV, and the way back

- **What ends it:** a reading below +30, the last link, the 14 days, `LV-REVOKED`, or a stop that `close` does not allow.
- **Added on 2026-12-30: after a reading below +30 at A-3255 the line runs on as [`LX`](2026-12-30-rl-long-line-bridge-at-3255.md),** a bridge of four links, because no stage of form B is ready. **Since 2026-12-31 it has [six](2026-12-30-rl-long-line-bridge-at-3255.md#amendment-of-2026-12-31-six-links),** to A-3975.
- **Added on 2026-12-31: after a reading of +30 or more at A-3255 [`LY`](2026-12-31-rl-long-line-faster.md) may go on in LV's place,** with a shorter generation, if its proofs on the card pass in the pause after that reading. It takes over the chain, the days and the reading at A-4935. If they do not pass, LV goes on with its link 10. Once LY has sealed a generation, LV cannot go on any more.
- **If LV cannot begin,** nothing is lost: A-2175 is sealed and its last two generations stay whole. The line stands until the cause is found. LS cannot go on by itself, because its permit ends there.
- **If one job for each block has to be given up,** a table goes on from LV's last sealed link with [LQ's block](2026-12-27-rl-long-line-whole-set.md), as [`LU`](2026-12-28-rl-long-line-back.md) does after LS. No game changes by that. It gets later letters than all tables before it and a record of its own.
- **Every end seal** is a point to go back to, as in [LL's record](2026-12-23-rl-scratch-long-line.md#recovery).

## Budget

At LS's pace, 480 generations in about 26 hours, the first reading is due after about 58 hours of generations, and the second after 91 more [calculated]. A change of link and a reading of one to three hours come on top. That is well inside the 14 days.

## Registered values

They stand in `scripts/runs/lv.py`. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LV"` |
| `record` | `"docs/experiments/2026-12-29-rl-long-line-goes-on.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LS-04"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"anew"` |
| `parent.last_reading` | `[30.0, null]` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `run_change.forward_helpers` | `false` |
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

## The start

- **2026-12-30, 06:01:12:** LS's closing reading is decided: +51.1 Elo [30.6, 71.5] at 256 searches. By [the table above](#when-it-begins) that is LV.
- **06:02:12:** LV's driver begins. The permit has 23 links and 14 days.
- **06:03:21:** link 1 is claimed from A-2175, at `763e392d4`, the commit that [adds this table to LS's pin](#the-pin).
- **06:18:12:** the job of A-2176, the first generation, has ended, and it passes its check. It stood alone in its block, [as the first one of every link does](2026-12-28-rl-long-line-job-stays.md#the-first-block-ended-early).
- **The room:** the claim needed 145.4 GiB, as calculated. 184.6 GiB were free, about 20 more than [forecast](#room).

## Verdict

Open. The first reading is due after link 9, at A-3255.
