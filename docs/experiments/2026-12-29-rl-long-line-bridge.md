# 2026-12-29 · LW · The bridge after A-2175

**Not used (2026-12-30).** [LS's closing reading](2026-12-28-rl-long-line-job-stays.md#the-closing-reading-at-a-2175) gave +51.1 Elo [30.6, 71.5] at 256 searches, and LW begins only below +30. So the line runs as [`LV`](2026-12-29-rl-long-line-goes-on.md#the-start). All below was written before that reading.

**LW is [the bridge](2026-12-24-rl-long-line-after-2175.md#no-standstill) of the plan for the time after A-2175,** under the next free letters and from the line that runs now, [`LS`](2026-12-28-rl-long-line-job-stays.md). After a reading below +30 the plan wants single changes on the line itself, one after the other. **None of these stages is ready.** So the line runs on unchanged for four links, and the card is not idle.
It is no way round the reading: the line has ended as the line that was asked about.

| | [`LV`](2026-12-29-rl-long-line-goes-on.md) | LW |
|---|---|---|
| LS's closing reading at 256 searches | +30 or more | **below +30** |
| Starts from | A-2175 | A-2175 |
| Links and days | 23 and 14 | **4 and 4,** to A-2655 |
| Readings on the way | two | **none.** One closing reading at its end |
| How a generation is made | as in LS | as in LS |

Every other value is LV's, and so LS's. A test compares them. An UNREAD closing reading begins neither.

**Why no stage is ready** (as of 2026-12-29): each one lacks what [the plan's queue](2026-12-24-rl-long-line-after-2175.md#the-queue) names, the first one also the owner's word. All of them need a chain whose table changes the recipe, and the code does not have that yet.

## What follows

- **It ends at the first change of link at which a stage is ready,** at the latest at A-2655.
- **Its closing reading** compares the last four nets with 2,172–2,175. After four links these are 2,652–2,655. The command is LL's, with `--closing`:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --closing --decision-out O/decision.json
```

| That reading at 256 searches | What follows, by [the plan](2026-12-24-rl-long-line-after-2175.md#no-standstill) |
|---|---|
| below +19 | the queue begins with its first stage that is ready; if none is, another bridge |
| +19 or more | the queue waits, and a second bridge runs for the length of a stage |
| UNREAD | the missing cells are played again |

**Hypothesis:** the line has stopped growing, so the reading is near 0. **Alternative:** it still grows by the old law, which gives about +32 over this distance [calculated]. How often +19 tells the two apart stands in the plan.

## Before the first claim

| Check | Passed when |
|---|---|
| LS's link 4 is sealed and its closing reading decided | its point at 256 searches is below +30. The claim recounts it from its games and refuses otherwise |
| Only one goes on from A-2175 | no link of `LV` lies beside the line. The claim looks for one |
| The pin | [below](#the-pin) |
| The line's permit | table, pin, folder, 4 links, 4 days |
| `LS-REVOKED` | lies beside the links once the first generation is sealed |
| The packer | knows the names of all tables of the line, this one as the last. Else LS's last link is never thinned |
| The room | about 145 GiB [calculated], [as for LV](2026-12-29-rl-long-line-goes-on.md#room). By the same forecast the third and the fourth claim are 2 and 12 GiB short |

### The pin

[LV's pin](2026-12-29-rl-long-line-goes-on.md#the-pin), which has both tables. The same holds for it.

## What ends LW, and the way back

A stage that is ready, the last link, the 4 days, `LW-REVOKED`, or a stop that `close` does not allow. The way back is [LV's](2026-12-29-rl-long-line-goes-on.md#what-ends-lv-and-the-way-back). A second bridge gets later letters and a record of its own.

## Budget

480 generations take about 26 hours at LS's pace, and the closing reading one to three.

## Registered values

They stand in `scripts/runs/lw.py`. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LW"` |
| `record` | `"docs/experiments/2026-12-29-rl-long-line-bridge.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LS-04"` |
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
| `chain.links` | `4` |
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

**Not used (2026-12-30).** No link of LW was claimed, and none can be: the claim asks for a closing reading below +30. The letters stay taken.
