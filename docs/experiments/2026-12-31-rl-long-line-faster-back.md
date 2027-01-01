# 2026-12-31 · LZ · The way back from the shorter generation

**Registration. Not launched, and only needed if [`LY`](2026-12-31-rl-long-line-faster.md) has to be given up after it has sealed a generation.** A coordinator who did not write it decides that by LY's record and starts it.

**LZ is [`LV`](2026-12-29-rl-long-line-goes-on.md) again,** with `LY-01` as its parent: no leaf cache, and the work that nobody reads is done as before. Its games are other draws than LY's would have been, as LY's are than LV's.

| | LY | LZ |
|---|---|---|
| Starts from | A-3255 | **A-3375,** the end of LY's link 1 |
| Links in the permit | 14 of 120 | **13 of 120,** so it also ends at A-4935. The table says 23, as LV's does |
| Leaf cache | 16,384 answers for each player | **0** |
| `drop_unread` | true | **false.** Both are named, because the claim refuses a table that leaves them out here |
| The reading at A-4935, +30, and the 14 days from LV's first claim | after link 14 | after link 13 |
| The rules | LY's record | **LV's record,** with every amendment there |

- **The two columns are for a start after LY's whole first link.** After any other end of LY [the pin](#the-pin) and [the start and the number of links](#the-parent-and-the-number-of-links) are others.
- **After a later link of LY** `parent.kind` becomes `LY-02` and so on, by a dated amendment of table and record before the claim.

## When

- **What decides** stands in [LY's record](2026-12-31-rl-long-line-faster.md#what-ends-ly-and-the-way-back). Nothing of that is judged anew here.
- **Only at a change of link.** The audit rejects a generation that kept an answer of an earlier net, so no sealed one is wrong.
- **Before LY has sealed a generation** this table is not needed: LV's own link 10 is claimed then.

### The pin

**LY's pin is LZ's only where the audit has rejected nothing.** The first rejection ends a link of LY for good, and no generation is played again by itself. The code closes such a link only for another pin, and it refuses every later claim at the pin at which a generation was rejected, LZ's too [M, by the review and by a test, with LY's own code on made-up links].

| What ended LY | The parent is `LY-01` | The parent is a later link |
|---|---|---|
| a whole link, or a close for failures or for the end of the hours | **LY's pin** | the amendment's commit |
| **a close for a rejection** | **the merge commit,** never LY's pin | the amendment's commit |

- **The merge commit** is the one that brought this record and the table to main. It may be the pin as long as it has LY's program files: `git diff --name-only <LY's pin> <merge commit>` names nothing outside `docs/`, `tests/` and `.github/`. If it does name something, the amendment's commit takes its place.
- **The amendment's commit** is made on top of LY's pin and not on main's newest state. It has the dated amendment here and, for a later parent, `parent.kind` in `scripts/runs/lz.py`, and no other program file. It goes to main by a merge commit.
- **So LZ always plays with LY's code,** and what was shown for LY's pin without the cache holds for it. After a close, the close's permit names LZ's pin.
- **What takes the cause of a rejection away is the table and not the commit:** LZ has neither the cache nor `drop_unread`. The code asks for the other commit. **So this way is only for a rejection whose reason in `invalid.json` is about the leaf caches or the work left out.** For any other reason LZ would play the same again. Then [the old rule](2026-12-23-rl-scratch-long-line.md#links) holds: a new commit has to explain the rejection, with a new list of what differs from LY's pin.
- **Where the close is refused there is no way back either:** after a stop for wrong resignations, or when a sealed generation no longer passes its audit. That is so for every link of the line.

### The parent and the number of links

`k` is the number of LY's last link.

| How link `k` ended | LZ's parent | Links in the permit | The reading |
|---|---|---|---|
| whole | link `k` | 14 − `k` | at A-4935 |
| closed, with generations of its own | link `k` | 15 − `k` | later than A-4935, by as many generations as link `k` has sealed. The limit stays +30 |
| closed without one, `k` from 2 on | link `k` − 1 | 15 − `k` | at A-4935 |

**Hypothesis and yardstick:** none of its own. The line goes on at LV's pace, and the reading at A-4935 is LV's second one. If LZ made a part of the way to it, that reading says so.

## Before the first claim

1. **The pin is the one that [the rule above](#the-pin) gives.** The first card proof for LY plays LV's last generation at LY's pin without the cache, with `drop_unread` on, and gets LV's own games. With `drop_unread` off no card proof is made; the comparison of the two pins on the processor has that case, too.
2. **A permit of its own** (LZ, that pin, [that number of links](#the-parent-and-the-number-of-links), 14 days), and `LY-REVOKED` beside the links.
3. **A kit** made from LY's: names, `AFTER`, the pins of the links before, the packer's names. **LZ's first link makes the identity collect itself** and fills a folder of programs of its own. At LY's pin a permit could name LY's collect; at another pin the claim refuses it.
4. **The room** that a claim wants, about 162 GiB [calculated: 1.6 more than at A-3255].

## Cost, limits and recovery

Those of LV. If LZ cannot start at the end of a link, LY goes on with its next one, unless its audit was the reason.

## Registered values

They stand in `scripts/runs/lz.py`.

| value | registered |
| --- | --- |
| `name` | `"LZ"` |
| `record` | `"docs/experiments/2026-12-31-rl-long-line-faster-back.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LY-01"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `16384` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `run_change.forward_helpers` | `false` |
| `run_change.gumbel_leaf_cache_entries` | `0` |
| `run_change.drop_unread` | `false` |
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
| `lines.A.limits.measured_at.fork.gumbel_leaf_cache_entries` | `16384` |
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

Open.
