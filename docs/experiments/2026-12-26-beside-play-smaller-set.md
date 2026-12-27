# The smaller set of the test of everything that shortens a generation: without the older net

**Not played: the whole set was, on 2026-12-27, and it passed.** This file holds only the table of this set, because a record holds one table. The question, the rule and the reading are in [the test's record](2026-12-26-beside-play-whole-set.md), and so is
[when this set is played in place of the whole one](2026-12-26-beside-play-whole-set.md#which-of-the-two-sets-is-played).

The table is that of the whole set without `older_net` and `trainer_first`. The players load while the trainer works, wait for the newest net and play with it. So no game changes and the recipe stays the line's own. `trainer_first` has no use here, because
nobody plays before the learn step ends; the tables refuse it without the older net.

| value | registered |
| --- | --- |
| `name` | `"BV"` |
| `record` | `"docs/experiments/2026-12-26-beside-play-smaller-set.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LO-03"` |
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
| `chain.links` | `64` |
| `chain.days` | `9` |
| `chain.readings` | `[{"generations": 480, "least": 40.0}, {"generations": 480, "least": 30.0}]` |
| `chain.band` | `[0.45, 0.58]` |
| `control` | `"A"` |
| `lines.A.generations` | `15` |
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
| `block.generations` | `3` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
