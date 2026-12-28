# 2026-12-28 · LU · The way back from one job for each block

**Registration. Not launched, and only needed if [`LS`](2026-12-28-rl-long-line-job-stays.md) has to be given up after it has sealed a generation.** A coordinator who did not write it decides that by LS's record and starts it.

**LU is [`LQ`](2026-12-27-rl-long-line-whole-set.md) again:** every value of LQ's table, with `LS-01` as its parent. So `trainer_holds` and `stays` are gone from its blocks, and every generation has a job and six players of its own. **No game, no row and no net changes by it,** as none changed on the way to LS.

| | LS | LU |
|---|---|---|
| Starts from | A-1695 | **A-1815,** the end of LS's link 1 |
| Links | 4 of 120 in the permit | 3 of 120 in the permit, so it also ends at A-2175. The table says 8, as LQ's does |
| The closing reading: 2,172–2,175 minus 1,452–1,455, +30 | after link 4 | after link 3 |
| The rules | LS's record | **LQ's record,** with every amendment there |

**After a later link of LS** `parent.kind` becomes `LS-02` or `LS-03`, and the permit has 2 links or 1. **If the line went on in `LT` in place of LS,** it becomes `LT-01` or `LT-02`. Either way by a dated amendment of table and record, before the claim.

## When

- **What decides** stands in LS's record: "The first block", its amendment, and "What ends LS". Nothing of that is judged anew here.
- **Only at a change of link.** A block of LS that breaks begins anew by itself, and no generation of it is wrong. So there is no hurry.
- **Before LS has sealed a generation** this table is not needed: LQ's own link 4 is claimed then, as LS's record says.

**Hypothesis and yardstick:** none of its own. The line goes on at LQ's pace, 217 to 248 s from seal to seal in quick hours of the graphics driver [measured, medians of blocks], with the same games.

## Before the first claim

1. **A pin that has this table.** LS's pin, 3380432df, has not: it is older. The best one is the commit of main that brings this table, as long as no other program file differs there from LS's pin.
   With any other commit, or if one does, somebody who did not write it reads the list of the program files that differ from LS's pin. If one of them plays, trains or judges, the proofs of LQ's change of pin are due: known games on the card, and two small generations.
2. **A permit of its own** (LU, that pin, the links above), and `LS-REVOKED` beside the links, so that LS claims nothing any more.
3. **A kit** made from LS's, as that was made from LQ's: names, `AFTER`, the pins of the links before, the packer's names.
4. **The room** that a claim wants, about 141 GiB. The kit's `DRY=1 change.sh` says it.

## Cost, limits and recovery

Those of LQ. If LU cannot start at the end of a link, LS goes on with its next one, and nothing is lost by that.

## Registered values

They stand in `scripts/runs/lu.py`.

| value | registered |
| --- | --- |
| `name` | `"LU"` |
| `record` | `"docs/experiments/2026-12-28-rl-long-line-back.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LS-01"` |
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
| `chain.links` | `8` |
| `chain.days` | `9` |
| `chain.readings` | `[{"generations": 480, "least": 40.0}, {"generations": 480, "least": 30.0}]` |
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
| `panel.start_rungs.100` | `"n768"` |
| `panel.start_rungs.256` | `"n1536"` |
| `panel.pilot_chunks` | `[16, 17]` |
| `panel.order` | `[]` |
| `seal_beside_ends` | `true` |
| `block.generations` | `12` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |
| `block.trainer_first` | `true` |

## Verdict

Open.
