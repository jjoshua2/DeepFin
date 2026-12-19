# 2026-12-18 · VK · Do KataGo's auxiliary policy targets or policy-surprise weighting clearly help the scratch main line?

**Registration, before any GPU work.** Nothing is launched by this record; a coordinator who did not write it
reviews, merges and starts it. It implements step 1 (wave 1) of the
[plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md): the lines, the size, the yardstick and the verdict
rule are the plan's. Mechanics (supervisor, child, identity check, recovery) are
[VM](2026-12-17-rl-scratch-vm-main-line.md)'s for several interleaved lines, with
[VLC](2026-12-17-rl-scratch-vlc-learning-rate-cut.md)'s per-line stop. Where the code forced a difference from the
plan it is listed under [Deviations from the plan](#deviations-from-the-plan).

**[Verdict on 2026-12-19](#verdict-on-2026-12-19): no arm reads CLEAR GAIN; no lever is adopted and the main line stays
M.** At 256 simulations against M: A (soft policy target) **NO CLEAR GAIN**, −19.70 Elo [−40.68, +1.27]; U (future
policy target) **NO CLEAR GAIN**, −4.80 [−25.71, +16.11]; S (policy-surprise weighting) **UNREAD**, its elapsed job
time being 7.6% above M's against the 5% rule. The registration follows.

**Launched 2026-12-18 15:23 as run `VK-20261218`; finished 2026-12-19 01:18, 96 generations; panel read 06:11.** Launch
facts as reported by the coordinating session, which started it:

- **Pin**: main commit `1d4aa127746ae46e7b565d0124270d4d0a860a95`, the merge of #2047.
- **Parent**: run `VM-20261219`, line V, end seal
  `32179200b658d780b1c9cc9d693a41eabbe54bcbf44319765338198919e31b82`
  ([VM's verdict](2026-12-17-rl-scratch-vm-main-line.md#verdict-on-2026-12-18)). So B = 351 and the four lines run
  generations 352–375.
- **Permit** sha256 `c83286c6873b16f894b402858c7a7b5485847f3c7d153fddbb8b66c294a6ba4f`; **start seal** (sha256 of
  the run's `start.json`) `352afa6d3afb805420de4ecf7d6ea0b1251e83f9bac2080ba768f57c285ed151`.
- **Claim**: made after the parent's `verify` was rerun. It printed that the parent feeds the levers (first shard
  of generation 351: 10,916 rows with a future target, 11,443 with a root prior; both auxiliary heads present;
  parent gradient clip mode `zclip`) and required 91.5 GiB free (four lineage copies of 5.04 GiB).
- **Identity collect**: validated after 276 s.

The registration below is unchanged.

**Launch dependency.** The parent is the main line's newest sealed run at launch. That is the 96-generation run
ending at generation 351 ([VM](2026-12-17-rl-scratch-vm-main-line.md)), the likely case, unless its continuation
([VM2](2026-12-18-rl-scratch-vm2-main-line-continuation.md), ending at generation 447) is run first. The parent is
named in the permit with its end seal; the boundary B is read from the parent, not written here. VK needs a pin
that contains the learn-step settings of #2043 and the supervisor fix of #2040.

**Lines changed before launch (owner, 2026-12-18).** The plan registered two auxiliary arms that each switched on
the soft and the future policy target together (soft weight 8 or 1). On the pre-launch gradient shares the owner
dropped soft weight 8 and replaced the two arms with one lever per line: A (soft target alone) and U (future
target alone). See [Deviations from the plan](#deviations-from-the-plan).

## Hypotheses

Each arm is read against M, the main line continuing unchanged. The gap to close is hundreds of Elo, so the run is
sized to show a clear gain, not to rank small ones.

- **A (soft policy target alone).** Training the soft-policy head on the main target at temperature 4, weight 1,
  gives the trunk more policy signal per row and yields a clearly stronger net after 24 generations. KataGo
  reports that the soft target "appears to greatly improve" policy learning, at weight 8; that is not a
  measurement on chess or under Gumbel, and weight 8 was dropped here on the
  [pre-launch gradient shares](#pre-launch-observation-gpu-smoke-2026-12-18). Weight 1 is the only value this
  codebase has run.
- **U (future policy target alone).** Training the future-policy head (weight 0.15) on the mover's own move two
  plies on makes the trunk represent where the game is going, and yields a clearly stronger net. KataGo reports a
  1.30× training-speed factor for its auxiliary policy targets together; neither target has a separate figure.
- **S (policy-surprise weighting).** Weighting each row's main policy term by `0.5 + 0.5 · KL_i / mean KL` puts the
  policy gradient on the positions where search disagreed with the net, and yields a clearly stronger net.
  KataGo's notes call it "one of the larger improvements" between two runs, without a number.

## Lines

Four lines fork the parent's final boundary B with its full state (raw net and optimizer, EMA, playing average,
replay window, presentation history, opening cursor, dup sketch, openings-seen set) into a new private directory
`VK-<YYYYMMDD>` outside every bank. Each line holds its own copy of the retained lineage (new inodes in every
line; `verify` refuses a hard link to the parent or to another line). Nothing is written in the parent. Each line
gets N = 24 generations, B+1 … B+24, in the fixed order `M-<B+1>`, `A-<B+1>`, `U-<B+1>`, `S-<B+1>`, `M-<B+2>`, …,
`S-<B+24>`; 3,840 games a generation.

| Line | Train settings against the parent's |
|---|---|
| **M** | none (control) |
| **A** | `w_soft` 1.0, `soft_policy_temp` 4.0 (`w_future` stays 0) |
| **U** | `w_future` 0.15 (`w_soft` stays 0, so `soft_policy_temp` stays at its default: the learn step refuses a non-default temperature without a soft weight) |
| **S** | `policy_surprise_mix` 0.5 (`policy_surprise_cap` stays 0: no cap) |

`w_moves_left` stays 0 in every line. Every line, M included, also runs the observation-only gradient probe
(`trunk_grad_probe`), see the deviations. **Collection is identical in every line and identical to the parent's**:
the parent's sealed collect settings, heads-only forward, same search (Gumbel, 100 searches on full moves, 16 on
fast moves, full share 0.25, 16 candidates, `c_visit` 50, `c_scale` 1.0, resign on, tablebase adjudication). The
lines differ in the learn step only. **The four lines are paired on openings and seeds in every generation**: each
carries the parent's opening cursor, and the collect and train seeds are functions of the base seed and the
generation number alone, so generation g draws the same openings with the same worker seeds in every line. What
differs is the net that plays. Generation B+1's collect is therefore the same job four times (same playing
average, same openings, same seeds): three of the four are redundant GPU time, about 15 minutes, accepted in
exchange for no new code, and their equality is read back (`verify`, below). From B+2 on the games differ through
the nets only. Everything else in the train
settings is the parent's (lr 2.5e-4 flat with nothing re-applied, value-head multiplier 0.5, sqrt game weighting,
the parent's `w_wdl`, EMA 0.996, two-generation replay), read from the parent's sealed generation-B manifests and
checked against these values as VM does.

The table lives once in the code: `LEVERS` in [`scripts/vk_checks.py`](../../scripts/vk_checks.py), with every
other name taken from the learn step. `tests/test_vk.py` binds those names to the learn step's own tables.

### Choices fixed before launch

- **One lever a line.** A trains the soft target only and U the future target only, so a reading on A or on U is
  a reading on that target alone. The pair is not run in this wave: if both A and U read CLEAR GAIN, wave 2 adds a
  line with the pair. The trunk-gradient share of every term and the norm of the line's own auxiliary head are
  recorded per generation (the heads have had no gradient for about 350 generations).
- **A, soft target derived in the learn step** from the stored main target at temperature 4, so collection and
  stored rows are the same as M's. Under Gumbel the main target already covers every legal move through completed
  Q, so it is denser than the visit-count target KataGo's claim was made on.
- **U, future policy as stored.** It is the mover's own move two plies on, taken from that ply's search whether
  full or fast (about three in four are fast). KataGo's is the opponent's reply on the next move. Stated, not
  changed.
- **S, three stated differences from KataGo.** KataGo resamples whole rows by this weight, measures surprise
  against the noised prior, and lets very surprising fast-search positions into the data. Here the weight
  multiplies the main policy term only (the value term already carries the square-root game weight), the prior is
  the stored root prior, and fast moves still store nothing. KL is KL(search target ‖ prior), recomputed from the
  stored fields; the mean is over the policy rows of the row's own collected generation, so a row has the same
  weight in both presentations. Weights are not capped; their distribution is recorded.
- **Pin at the fork.** Generation B was sealed at the parent's revision, before the lever settings existed, so its
  manifests carry none of them. That pin and those lever-free settings are accepted for the fork boundary only, in
  every line (the learn step leaves a lever setting at its off value out of the record, so the parent's manifests
  still equal what this revision records for the same settings). Every generation VK writes must carry VK's own
  revision and the line's registered settings. A parent whose boundary already carries a lever setting is refused.

## Code and commands

[Supervisor](../../scripts/vk_control.py), [generation child](../../scripts/rl_vk_phase.py),
[lines, fork and generation checks](../../scripts/vk_checks.py), [panel](../../scripts/vk_panel.py). They reuse
VM's and VLC's reviewed pieces unchanged: the parent authentication and lineage inventory (`scripts/vm_checks.py`),
the generation audit (`tied_phase_checks.Phase` through `VlcPhase`), the admission check, the safety stop, the
identity collect, the group stop of #2040 (`chess_anti_engine/utils/child_group.py`), the match arguments and the
estimator (`scripts/tied_matches.py`).

ROOT is a clean detached worktree at the merge commit of this record's PR (after #2043), with all six native
modules built for both CPython 3.10 (producer) and 3.13 (CPU), verified as VM's were
(`scripts.tied_control.native_inventory(ROOT)`). CPU_PY is CPython 3.13 with CPU-only PyTorch. PERMIT is a private
JSON file with exactly these fields:

| Field | Content |
|---|---|
| run | absolute path of the new `VK-<YYYYMMDD>` directory, outside every bank, ROOT and the parent |
| bank | the scratch bank root |
| revision, native | the merge commit and `native_inventory(ROOT)` |
| gpu_python | the CPython 3.10 interpreter VSC used (the identity check compares the stack) |
| vsc | the `VSC-20261216` directory (its `end.json` must hash to VSC's end seal) |
| parent | `{"run": "<sealed VM-kind run>", "end_sha256": "<its end seal>", "line": "V", "decision": null, "unread_continue_m": null}` |

```sh
"$CPU_PY" -IB "$ROOT/scripts/vk_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vk_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vk_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

Keep START_SHA, the SHA-256 of `<run>/start.json`, outside the run. After exit 75 (a resumable stop) clear its
cause and run `resume`: it continues at the first unsealed job, so with the line that was interrupted, never back
at M. After exit 0 keep END_SHA, printed by the supervisor. `verify` recounts the run offline and prints, for every
line that did not stop, its `continue_from` boundary (with the train settings it carries beyond the parent's) and,
per line, the cumulative elapsed job seconds, the generations sealed and the seconds lost to interrupted or failed
attempts. It also prints `first_generation_games`: the digest of generation B+1's games file in each line and
whether the four are equal. Equal digests show that the four forks started identical and that the collect is
deterministic on the production path; a difference is reported, decides nothing by this record, and is to be
explained in the verdict before any arm is read.

At the claim the supervisor also proves that every line's settings (the parent's plus the line's lever) build,
validate and are recorded unchanged by this revision's settings class, and that the lever names are the learn
step's own; a table the learn step would refuse or ignore refuses the claim, before any GPU work.

**The parent must be able to feed the levers** (`vk_checks.parent_feeds_levers`, at the claim, before the permit is
used and before the run directory exists). The first shard of the parent's generation B must store the fields the
arms read, with at least one row flagged: the future-policy target with its flag and its legal mask with its flag
(U), and the root prior with its flag and the root child visits (S); A's soft target is derived from the main
target and needs no stored field. The boundary's raw checkpoint must hold
a parameter under the `policy_soft` and under the `policy_future` head; the parameter names are read from the
checkpoint's pickle stream without torch and without unpickling. A missing field or head refuses the claim and
leaves the permit unused. The supervisor prints what it found, with the parent's recorded gradient-clip mode.
This is a presence check on one shard, not a coverage check: the learn step still refuses, per window generation,
a generation none of whose rows carries a target.

## Pre-entry identity check

The first job (I) is VM's and VLC's: VSC's first heads-only collect (seed 2026121601) repeated at the new pin after
a fresh GPU gate, compared with `VSC-20261216/0_2_T` on the seed, actor, openings, worker seeds, games, rows,
plies, shards, ordered starts, game bytes, decoded arrays and VSC's identity digest. **Any difference, or any
failed check, stops entry** (terminal, `stopped.json`); no generation starts. It shows that the collect path at
this pin still produces the same games from the same inputs. It does not cover the learn step, which is what this
run changes; that is what the per-generation lever check below is for.

## Every lever is proven live, every generation

The repo's standing defect is a setting that is accepted and then ignored. So a line's lever is not taken from
its settings: `vk_checks.lever_live` reads the generation's sealed train manifest (the summary the learn step
wrote off its own objects) and rejects the generation unless it shows the lever acting. The child runs the check
before it seals the generation, and the supervisor runs it again from the sealed files.

| Line | Realised settings | Observation that the lever acted |
|---|---|---|
| A | the manifest's recorded settings equal the line's; `aux_targets.realised_weights` (read off the arguments the loss was called with) are `w_soft` 1.0, `w_future` 0, `w_moves_left` 0; `soft_target.temperature` is 4.0 | a soft target on the rows of both window generations (soft rows = policy rows > 0); `soft_policy_loss` positive; the `policy_soft` head's parameter norm differs between the start and the end of the phase; the soft term has a positive gradient norm on the shared trunk in the probe, at weight 1. **No future term**: no future loss column or loss value, no future term in the probe, no future target rows, no `policy_future` head record |
| U | the manifest's recorded settings equal the line's; the realised weights are `w_future` 0.15, `w_soft` 0, `w_moves_left` 0 | a future target on rows of both window generations (future rows > 0); `future_policy_loss` positive; the `policy_future` head's parameter norm differs between start and end; the future term has a positive gradient norm on the trunk in the probe, at weight 0.15. **No soft term**: no soft loss column or loss value, no soft term in the probe, no soft target and no soft rows, no `policy_soft` head record |
| S | the manifest's recorded settings equal the line's; `policy_surprise.mix` is 0.5 and no cap is recorded | in both window generations: weighted rows > 0, not the all-one fallback, weight max > min, weight mean 1; the rows actually presented carry the weights; the batch the probe handed to the loss carries the per-row weight with max > min, before and after the phase |
| M | the manifest's recorded settings equal the parent's plus the probe | **absence** of all three: no `aux_targets` record, no `policy_surprise` record, no auxiliary loss column, and only the policy and value terms in the gradient probe |

In every line but S the batch the probe handed to the loss must carry no per-row weight.

An arm must also show no other arm's lever (A with a surprise record, U with a soft term, or S with an auxiliary record,
is rejected). A generation that fails is rejected like any other invalid generation: terminal for the run
(`stopped.json`), nothing replayed. The child additionally refuses, before any collect, a settings object whose
lever fields are not exactly the line's registered values. What was observed is stored in the generation's row of
the end seal and printed in its `health` line.

## Pre-launch observation (GPU smoke, 2026-12-18)

Before launch four settings were each run once as one full learn phase on the main line's last generation, with
the production net and the production rows, on the GPU, with the code at #2043's revision `7d4ebfe05` (before that
PR's last follow-up commit, which added the optional cap and further records). The four settings were the lines
as the plan registered them: the control, the surprise weighting, and **the two auxiliary terms together** at soft
weight 8 and at soft weight 1. All four phases completed with no refusal, the sealed parent run was not modified by
the smoke, and the weights trained with the probe on were bit-identical to those trained with it off. These are
single-phase observations at the fork, reported by the coordinator's smoke; they register nothing and decide
nothing. **A and U as now registered (each term alone) were not smoked separately**: each term was exercised only
in the combined runs, so round 1 is the first observation of either line, and its lever check and health lines
are read with that in mind.

- **Trunk-gradient shares before the first update, and why soft weight 8 was dropped.**

  | Setting smoked | soft | policy | future | value |
  |---|---|---|---|---|
  | control (M) | – | 0.927 | – | 0.073 |
  | soft weight 8 with future 0.15 (dropped) | 0.738 | 0.227 | 0.017 | 0.018 |
  | soft weight 1 with future 0.15 | 0.261 | 0.640 | 0.049 | 0.050 |
  | surprise weighting (S) | – | 0.955 | – | 0.045 |

  At weight 8 the soft term carries about three quarters of the trunk gradient (0.74, against policy 0.23 and
  value 0.018), and the value term's share falls about four-fold from the control's 0.073. At weight 1, with the
  future term on in both, the shares are soft 0.26, policy 0.64, value 0.05. KataGo's reason for weight 8, that
  the soft term's gradients are small, does not hold on this net: at weight 1 the soft term's trunk-gradient norm
  is 0.80 against the main policy term's 1.96. The future term's share is small at 0.15 (0.02 to 0.05), so U is
  expected to move the shares far less than A.
- **Auxiliary heads at the fork.** Parameter norms: `policy_soft` 9.41, `policy_future` 13.21, so about 350
  generations of weight decay without gradient have not decayed them away. Within the first phase the soft CE
  fell from 3.29 to 1.77 (in the weight-8 run) and the future CE from 3.36 to 2.54: both heads learn from the
  stored targets.
- **Surprise weights (S), no cap.** Per generation: mean 1, min 0.5, p50 0.85, p99 2.6, max 4.8; mean KL 1.14
  nats; policy rows without a stored prior 486 of 66,474 and 596 of 67,808. With a largest weight of 4.8 the
  weights stay uncapped: S keeps `policy_surprise_cap` at 0.
- **Future targets.** Every future row carried a legal mask (62,654 of 62,654 in generation 350).
- **Cost.** Learn updates took 35 to 42 s a phase in every setting (control 35.4, both terms at soft weight 8 41.8, both terms at soft weight 1 39.9, S 39.3), the window
  load 18 to 25 s. Against a generation of about 335 to 355 s (in the main line about 36 s of training and 250
  to 260 s of collection) the extra learn time is under 2% with both terms on, inside the 5% rule, and A and U each carry one of the two; collection time can still
  drift as the nets diverge, which the operator step after round 1 reads. Peak GPU memory allocated 4.7 GiB, peak
  host RSS 7.6 GiB.

## Stops

VM's and VLC's, nothing new. Terminal for the whole run (exit 13): a generation the child's or the supervisor's
checks reject (the lever check is one of them), **M's** false-resignation stop (Wilson lower bound of the line's
pooled wrong resignations above 2.5%), the identity check, the failure caps (the second failure of one job, the
fourth in the run), the budget. **An arm's false-resignation stop ends that arm only** (VLC's rule for a line other
than M): its later generations are skipped, the other lines continue to the end seal, and the arm reads UNREAD.
Resumable (exit 75): markers (`VK-…/STOP|PAUSE`, any `<line>/loop/STOP|PAUSE`, the bank's `STOP_ALL` and
`run_VLRQ/loop/PAUSE`), signals, 30 minutes of GPU-gate refusals, the disk and memory floors. Children are stopped
only through the shared group helper of #2040, and a job's log is hashed only once its whole process group is
gone, so a pause inside a generation is resumable. **No strength match runs during the run.** Each validated
generation prints one `health` line: line, generation, games, rows, resignation counts, the Wilson bound, probe KL,
held-out EMA value NLL and policy CE, value step ratio, updates, collect and learn seconds, the lever observation,
free disk.

## Budget, disk, openings

- **GPU**: 96 generation jobs (4 lines × 24) at about 5.6 to 7 minutes = 9 to 11.2 hours, plus 5 minutes of
  identity collect and four CPU copies. One interleaved round of four generations is about 23 to 28 minutes.
  **Wall budget 96 h** from the claim, as VM's; expiry is terminal.
- **Disk**: keep everything, nothing is pruned while live. The claim requires
  `4 × L + 1 GiB + 96 × 640 MiB + 300 MiB + 10 GiB`, where L is the size of one copy of the parent's retained
  lineage, measured from the parent at the claim (VM's copy was about 4 GiB at generation 255; it grows with every
  generation). That is **71.3 GiB plus four lineage copies: about 87 to 95 GiB free** for L between 4 and 6 GiB.
  The supervisor prints the exact figure and refuses the claim below it. Afterwards each dispatch needs only the
  next job plus the 10 GiB floor, and a running child 8 GiB; a shortfall pauses (exit 75).
- **Openings**: each line carries the parent's opening cursor forward on its own, as VM's line did. The cursor
  and the seeds advance identically in the four lines, so they play the same openings in the same generation (see
  Lines); the games are each line's own from generation B+2 on.

## Deciding yardstick

After the end seal, the Stockfish panel of VM generalised to four lines
([`scripts/vk_panel.py`](../../scripts/vk_panel.py), tested in `tests/test_vk_panel.py`).

- **Cells (128)**: for each line its last four playing averages. Block j (0–3) holds generation B+21+j of every
  line on the opening chunks VM's block j uses (chunks 2j, 2j+1, 2j+8, 2j+9 of the Ladder 3 book), both colours,
  at 100 and at 256 simulations: 32 cells and 1,600 opening pairs per depth for each line. Each cell is played by
  `scripts/bt4_node_odds_match.py` with the arguments of a VM panel cell (same Stockfish binary, book, Syzygy pair,
  threefold, training-shape Gumbel search, seed).
- **Pilot (held out)**: the last generation of each of the four lines on chunks **20 and 21** (openings
  2000–2199), at each depth starting from VM's start rungs (e2350 at 100, n768 at 256). The book has 2,400
  openings, chunks 0–23; the panel uses 0–15, VM's pilot used 16–17 and VM's continuation is registered on 18–19,
  so 20–21 is the next pair no pilot has used. A rung is chosen when all four scores lie in 0.30–0.70. Otherwise
  step one rung: a stronger Stockfish when any score is above 0.70 and none is below 0.30, a weaker one when any is
  below 0.30 and none is above 0.70. When neither helps (both at once, the ladder ends, a repeat, or 4 rungs
  tried), the tried rung whose mean is nearest 0.5 is chosen. Pilot games never enter the panel; `decide` refuses
  rungs that are not the pilot's own choice.
- **Estimator**: for each arm, arm minus M at each depth, pooled over the four block pairs with
  `scripts/tied_matches.py`'s estimator: a point and a standard error SE in Elo. The panel's interval does not hold
  the difference between two snapshots of one line (about 10 Elo a net in VLR's estimate, 50 Elo² on a
  difference), so the rule's bound is `1.96 · sqrt(SE² + 50)`, about ±21.

**Verdict, per arm, at 256 simulations:**

- **CLEAR GAIN**: point − bound > 0. The arm becomes the main line.
- **HARM**: point + bound < 0. Dropped.
- **NO CLEAR GAIN**: anything else. The lever stays off. This is deliberate: an arm that cannot show itself on
  this panel is not what the plan is looking for.
- **UNREAD**: a cell of the arm or of M is missing; a validity band is violated (a line's mean score at 256
  outside 0.25–0.75, a block outside 0.10–0.90); the arm ended on its false-resignation stop; or the arm's
  cumulative elapsed job time differs from M's by more than 5% (or is unknown). In the time case the equal-time
  rule of [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) applies; it is not implemented here and needs its
  own registered amendment before that arm is read.

**Operator step after round 1 (the time rule is knowable then).** The arms do CPU work in the learn step that M
does not (A derives a soft target for every window row, U reads the stored future targets, S computes a KL for every policy row), and collect time
drifts as the nets diverge. When the four generations of round 1 (B+1) have validated, read `collect_wall_s`,
`train_wall_s` and `ns` from their four `health` lines and project each arm's elapsed time against M's
(`ns` of the arm over `ns` of M). Repeat at round 4. If an arm projects more than 5% from M's, the equal-time
amendment is written and registered on main **while the run continues and before the end seal**, so that the
arm's reading rule exists before its panel cells do. The run is not paused or changed for it.

The 100-simulation word and the plain ±1.96·SE intervals at both depths are reported beside it and decide
nothing. If more than one arm reads CLEAR GAIN, `next_main_line` in the decision file names the one with the
larger 256-simulation point estimate; with none it names M. The decision file also lists `clear_gains`, and sets
`wave_2_adds_pair` when both A and U read CLEAR GAIN: wave 2 then adds a line that trains both targets (its own
registration), beside the line `next_main_line` names and M.

**What a reading means.** Three arms share one control. With the wider bound the chance that at least one reads
CLEAR GAIN with no true effect is about 7% (on the opening-sampling interval alone it would have been 15–20%).
A gain counts as established only when it repeats: wave 2 keeps M running beside the adopted line, 24 more
generations each, and the gain is established if the adopted line minus M reads CLEAR GAIN again on wave 2's own
panel. That is a second reading of the same two lineages on new nets and new games, not an independent fork. Wave
2 is registered separately.

`W` is a clean worktree at the VK run's revision, `PY` the producer interpreter, `RUN` the sealed VK run, `END` its
end seal (the digest given to `vk_control.py verify`), `BANK` the scratch bank, `O` a directory outside the run and
the bank, `B` the run's base generation (`start.json`). The block is VM's: restartable, a sealed cell is skipped, a
clean gate refusal (exit 8, no files written) is retried every 20 s up to 30 times with each refused log kept, any
other failure stops the block with the cell left unsealed. A cell is write-once. An interrupted pilot step is
continued: `P pilot` names a partly sealed rung as "next" again.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vk_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
cell() {  # cell <label> [rungs-json]: skip if sealed; retry a clean gate refusal; stop on any other failure
  local label=$1 rungs=${2:-} d args n k log rc
  if [[ $label == pilot_* ]]; then d="$O/pilot/$label"; else d="$O/cells/$label"; fi
  [[ -e "$d/DONE" ]] && return 0
  args=$(P argv --label "$label" ${rungs:+--rungs "$rungs"})  # a plain assignment: set -e stops on failure
  mapfile -t A <<< "$args"
  for n in $(seq 1 30); do
    k=0; while [[ -e "$O/$label.$k.log" ]]; do k=$((k + 1)); done  # never overwrite an earlier run's log
    log="$O/$label.$k.log"; rc=0
    PYTHONPATH="$W" "$PY" -Bsu scripts/bt4_node_odds_match.py "${A[@]}" > "$log" 2>&1 || rc=$?
    if (( rc == 0 )); then P seal --label "$label" ${rungs:+--rungs "$rungs"}; return 0; fi
    if (( rc == 8 )) && ! compgen -G "$d/games_*" > /dev/null && ! compgen -G "$d/settings_*" > /dev/null; then
      sleep 20; continue  # refused at the gate before any work: not an attempt
    fi
    echo "cell $label: exit $rc (log $log); left unsealed, stopping" >&2; exit 1
  done
  echo "cell $label: GPU gate refused 30 times; rerun the block later" >&2; exit 1
}
next() { P pilot | "$PY" -c "import json,sys;print(json.load(sys.stdin)['$1'].get('next',''))"; }
plan() {  # plan pilot <depth> <rung> | plan panel <rungs-json>: the registered labels, in order
  PYTHONPATH="$W" "$PY" -c "import json,sys;from scripts import vk_panel as v
s=v._start(v.Path(sys.argv[1]), dict(v.START_RUNG), sys.argv[2])
rows=v.pilot_rows(s, sys.argv[4], sys.argv[5]) if sys.argv[3]=='pilot' else v.plan(s, json.loads(sys.argv[4]))
print(' '.join(r['label'] for r in rows))" "$RUN" "$END" "$@"
}
# Pilot: play the cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    labels=$(plan pilot "$s" "$rung")
    for label in $labels; do cell "$label"; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: the 128 registered cells, then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`decide` writes `decision.json` whole or not at all. A missing cell gives that arm (every arm, if the cell is M's)
an UNREAD verdict in a written decision, with exit 1; if the block stopped on a dead cell, run the `P decide` line
alone to record it. A wrong end seal, rungs that are not the pilot's, a seal outside the plan or a sealed cell
whose evidence changed raise and write nothing. `P check --rungs "$RUNGS" --decision-out "$O/decision.json"`
recounts a written decision from its cells; the comparison is structural with floats equal within 1e-9 relative,
so it does not depend on the interpreter that wrote the file (VM's
[first launch deviation](2026-12-17-rl-scratch-vm-main-line.md#launch-deviation-2026-12-18)). A line ended by its
false-resignation stop has no cells; the plan then lists the remaining lines' cells only. Matches use VM's rates:
about 0.2 GPU h per depth for the pilot and 2 to 3 h for the panel (the plan budgets about 4 h of matches).

## Mechanism readings (reported in the verdict, deciding nothing)

Available from the sealed generations, with no new measurement code (each generation's row in the end seal holds
the lever observation; the rest is in its train manifest):

- **Per-term loss values**: `losses` (total, main policy, value, and `soft_policy_loss` for A,
  `future_policy_loss` for U). For S the reported `policy_loss` is the weighted term; the held-out policy CE stays
  unweighted.
- **Trunk-gradient share of every term**, before and after each phase, on the phase's first planned batch
  (`trunk_grad_probe`), in every line.
- **Auxiliary head norms** at the fork and at the end: `head_param_l2_start` of generation B+1 and
  `head_param_l2_end` of generation B+24, for the `policy_soft` head on A and the `policy_future` head on U (the
  record exists only where the head is trained).
- **Surprise-weight distribution** (S): per collected generation the weight and KL distributions (mean, min, max,
  p50, p99), the largest weight, the single-move-target rows (count, mean and largest weight), zero-KL rows, rows
  without a stored prior, the mean weight over the rows presented, and the weight range in the probe's batch.
- **Learn-step seconds, collect seconds, rows and updates** per generation (`health`), and elapsed job seconds per
  line (`verify`).
- Held-out EMA value NLL and policy CE and the probe KL per generation, as in VM.

Not available without new code, so not reported: **policy entropy of the target and of the prior** (no generation
records it), **value calibration as in the VLW record** (that was a separate calibration job, not run here), and
auxiliary head norms on M and S (the heads are not trained there and no record is written).

## Recovery

**The parent run must stay in place, unchanged, until VK has ended and been verified.** Every `run`, `resume` and
`verify` re-authenticates the parent and re-measures its lineage; archiving it blocks resume and verify (not
terminal: restoring the files fixes it).

A paused run resumes with the `resume` command. A terminal stop leaves the parent's boundary untouched as the main
line; nothing in the parent changes, so a corrected VK run forks from the same boundary into a new `VK-<date>`
directory. The boundary's dup sketch and openings-seen set are copied into every line but are not in the rehashed
inventory (the collect two generations later prunes them by design); they are bound by the digests in the
boundary's collect manifest, checked at the copy and again by each line's first child before its collect.

**No existing supervisor can continue a VK line, M included.** `verify` prints a `continue_from` boundary for every
line, but VM's supervisor accepts only a `VLW-` or `VM-` parent with the single line V, and VK's accepts only a
VM-kind line V whose boundary carries no lever setting; every VK line carries `trunk_grad_probe`, and the arms
their levers. So if no arm gains, the main line itself (M at B+24) cannot be continued by `vm_control.py` as it
stands, and wave 2 (the adopted line beside M) needs supervisor code as well as a registration: acceptance of a
VK run as parent (run name, a named line, the line's recorded settings, the per-line boundary seal). That is
built and reviewed while VK runs, so the GPU does not wait for it. It is not in this PR.

## Confounds and limits

- KataGo's reported gains are training-speed factors of 1.25× to 1.65× a technique, on Go. On a line that gains a
  few tens of Elo over 24 generations, a factor of that size is a gain below the bound: an arm with a true +10
  reads CLEAR GAIN about one time in seven. VK can find a technique that does clearly more than that here; it is
  unlikely to detect, and cannot rank, techniques that do only what KataGo reports.
- Lines differ in the learn step only, but each line plays its own games, so a difference is the lever plus its
  effect on the data it then trains on. That is the quantity of interest.
- The snapshot term in the bound is VLR's estimate, not re-measured; VHD's blocks at 256 spread more than their
  own standard errors (between-block SD 29 against about 16).
- The panel's Stockfish rungs and direct matches between scratch nets have disagreed before; the rule reads the
  panel only. The 256-search ruler was near its top rung at generation 151; the pilot picks the rung again.
- The lines are interleaved, so host load and pauses fall on all four about equally, and a pause's lost time is
  counted apart from the elapsed job time the 5% rule reads.
- **Gradient clipping is active in the scratch recipe.** The loop has run with the trainer's adaptive clip
  (zclip: a z-score clip against a running mean and variance of the total gradient norm) since its first
  registration, with the clip state carried from generation to generation; every generation's realised optimizer
  record names the mode, the generation audit requires it equal to the parent's in every line, and the claim
  prints the parent's. Read from the parent's sealed generation-351 train manifest (by the coordinator): `grad_clip`
  zclip with `zclip_max_norm` null, `accum_steps` 1, batch 512, two presentations. Two consequences. The clip acts
  on the total gradient, so an arm's larger total (A adds a soft term about 0.4 times the policy term's norm) is
  partly normalised by it and by the optimizer, and the probe's gradient norms and shares are taken before the
  clip: they describe the mix of the gradient, not the size of the step. And each arm inherits the parent's clip
  statistics, formed on the lever-free loss, so A's first updates are clipped against M's history until the
  running statistics adapt. The clip rate per line is not recorded in the sealed generations; only the mode and
  the end-of-phase state are.
- S's weights are checked at three places: as computed at load (per collected generation), over the rows
  presented, and in the tensor batch handed to the loss. The last is the gradient probe's reading, before and
  after the phase, of the per-row weight in the batch it built through the trainer's own pipeline and passed to
  the loss function: the key is present only when the batch carries the weight, and the check requires
  max > min there for S and the key's absence for M, A and U. It is one batch (the phase's first planned
  batch) at two moments, not every batch of the phase; that the loss multiplies by the weight it is handed is
  #2043's unit test, not a per-generation observation.
- S's weights are not capped (`policy_surprise_cap` stays off, the plan's choice). Rows whose stored target is a
  single move (tablebase-corrected rows) can carry very large weights; their count and largest weight, and the
  largest weight of each generation, are in every `health` line. A cap would be a registered change to S's entry
  in `LEVERS`, made before launch; the check then requires the recorded cap and no weight above it.

## Deviations from the plan

- **One lever per line instead of the plan's two combined arms (owner, 2026-12-18).** The plan registered A8 and
  A1: soft and future policy targets together, at soft weight 8 or 1. On the pre-launch gradient shares (soft
  weight 8 takes about three quarters of the trunk gradient and cuts the value term's share about four-fold) the
  owner dropped weight 8 and replaced the two arms with A (soft target alone, weight 1, temperature 4) and U
  (future target alone, weight 0.15). The family of three arms against one control, the bound and the
  false-positive statement are unchanged. If both A and U read CLEAR GAIN, wave 2 adds a line with the pair; the
  decision file records this as `wave_2_adds_pair`. The plan record carries a dated amendment that points here.
- **The gradient probe is on in every line and every generation, M included.** The plan asks for the first
  generation's trunk-gradient share of every term. The probe is a train setting (`trunk_grad_probe`), and a line's
  settings are constant over its generations, so it is on throughout, and on in M so that the lines stay
  comparable and M's shares are the reference. M's recorded train settings therefore differ from the parent's by
  this one flag. It is observation only: it draws no random number, writes no gradient and steps no optimizer, and
  #2043's test shows the trained weights bit-identical with it on. Its cost is two probes a generation, each one
  forward pass and one backward pass per active term over one batch (two terms for M and S, three for A and U):
  well under a second in a generation of about six minutes, slightly unequal between lines and negligible
  against the 5% rule.
- **Policy entropy of target and prior, and value calibration, are not reported** (the plan lists them among the
  mechanism readings): nothing in the sealed generations records them and this registration builds no new
  measurement code.
- **The equal-time reading is not implemented.** The plan reads an arm that is not within 5% of M's elapsed time by
  VHD's equal-time rule; here such an arm reads UNREAD and that rule needs its own registered amendment.
  "Elapsed time" is the sum of the supervisor's clocks over the jobs that produced the line's sealed generations
  (the child's startup and gate included); interrupted or failed attempts and gate refusals are reported apart
  and not counted, so an owner pause that happens to fall on one line does not make it unread.
- **The pilot chunks are 20–21.** No pilot has used them. Strictly, no chunk of this book is unread by every
  earlier run: arm [VG](2026-12-11-rl-scratch-gumbel-arm-vg-resign.md)'s panel (2026-12-11) played all 24 chunks
  with far older nets. The pilot starts at VM's registered start rungs, not at a rung chosen by VM's own pilot.
- **Every rejected generation is terminal for the run**, as in VM and VLC: a line whose lever is shown inert
  stops all four lines, not only itself. Only an arm's false-resignation stop is per-line.
- **No VK line can be continued by an existing supervisor** (see Recovery): continuing M, or wave 2, needs
  VK-parent acceptance that this PR does not build.

## Verdict on 2026-12-19

**No arm reads CLEAR GAIN; no lever is adopted; the main line stays M** (`next_main_line` M, `clear_gains` empty,
`wave_2_adds_pair` false). Each arm minus M over 1,600 opening pairs a line, with the registered bound
`1.96 · sqrt(SE² + 50)`:

| Arm | Verdict | 256 simulations (deciding, vs 768 nodes) | 100 simulations (reported, vs `UCI_Elo` 2350) | Word at 100 | Elapsed time against M |
|---|---|---:|---:|---|---:|
| **A** (soft policy target) | **NO CLEAR GAIN** | −19.70 [−40.68, +1.27] | −22.72 [−43.77, −1.68] | HARM | +1.8% |
| **U** (future policy target) | **NO CLEAR GAIN** | −4.80 [−25.71, +16.11] | +12.46 [−8.62, +33.54] | NO CLEAR GAIN | +2.2% |
| **S** (policy-surprise weighting) | **UNREAD** | (−21.55 [−42.28, −0.82]) | (−17.71 [−38.59, +3.17]) | (NO CLEAR GAIN) | **+7.6%** |

S is UNREAD because its cumulative elapsed job time differs from M's by more than 5%. Its numbers are in brackets
because the rule gives them no deciding word; they are discussed [below](#s-is-unread-what-the-extra-time-was). Every
cell is present and every validity band holds, so time is the only cause.

| Line | Generations 372 / 373 / 374 / 375 at 256 | Score at 256 | W/D/L at 256 | Generations 372 / 373 / 374 / 375 at 100 | Score at 100 | W/D/L at 100 |
|---|---|---:|---|---|---:|---|
| M | 0.5300 / 0.5438 / 0.5475 / 0.5169 | 0.5345 | 1587/247/1366 | 0.5663 / 0.5850 / 0.5606 / 0.5531 | 0.5663 | 1698/228/1274 |
| A | 0.4994 / 0.5094 / 0.5075 / 0.5088 | 0.5063 | 1460/320/1420 | 0.5144 / 0.5406 / 0.5488 / 0.5319 | 0.5339 | 1587/243/1370 |
| U | 0.5194 / 0.5400 / 0.5131 / 0.5381 | 0.5277 | 1545/287/1368 | 0.5619 / 0.5894 / 0.5844 / 0.5994 | 0.5838 | 1756/224/1220 |
| S | 0.4944 / 0.5094 / 0.5069 / 0.5038 | 0.5036 | 1460/303/1437 | 0.5525 / 0.5419 / 0.5363 / 0.5338 | 0.5411 | 1612/239/1349 |

| Arm − M | Block differences at 256 | SE | SD of blocks | Plain ±1.96·SE at 256 | Block differences at 100 | SE | SD of blocks | Plain ±1.96·SE at 100 |
|---|---|---:|---:|---|---|---:|---:|---|
| A | −21.3 / −24.0 / −27.9 / −5.6 | 8.03 | 9.75 | [−35.45, −3.96] | −36.3 / −31.4 / −8.4 / −14.9 | 8.08 | 13.26 | [−38.57, −6.88] |
| U | −7.4 / −2.6 / −24.0 / +14.8 | 7.99 | 15.96 | [−20.46, +10.86] | −3.1 / +3.1 / +16.9 / +32.9 | 8.10 | 15.99 | [−3.42, +28.34] |
| S | −24.8 / −24.0 / −28.3 / −9.1 | 7.87 | 8.50 | [−36.97, −6.13] | −9.7 / −30.5 / −17.1 / −13.6 | 7.97 | 9.03 | [−33.33, −2.09] |

**Pilot.** Both start rungs were in band at the first step, so no rung was stepped. On openings 2000–2199 (400
games a net, generation 375), M / A / U / S scored 0.5575 / 0.5338 / 0.5550 / 0.4913 at 256 against n768 and 0.5300
/ 0.5488 / 0.5938 / 0.5713 at 100 against e2350. No pilot game is in the panel.

### S is UNREAD: what the extra time was

S used 9,159.9 s of job time against M's 8,510.5 s: 649.4 s more. Of that, 101 s is collection, 5 s the timed
updates (`train_wall_s`), and 543 s the rest of the job. By the manifests' timestamps, nearly all of the 543 s lies
between the collect manifest and the train manifest, outside the timed updates: the window load, S's KL and weight
computation, and the writing of the checkpoints.

**Part of it was caused by the coordinating session.** By its own report, on 2026-12-18 from 20:18 to 22:28 it
copied two finished runs (two archives, 56.7 GB, hashed and checked) from the disk this run was writing to onto
another drive. The archive files' own times agree (first hash list finished 20:22, last check 22:27). The part of
the job outside collection and the timed updates grew in every line in that window, and most in S, which also
reads every row's stored prior and child visits:

| Seconds a generation outside collection and timed updates | M | A | U | S |
|---|---:|---:|---:|---:|
| Generations 352–357 (undisturbed) | 56.6 | 60.4 | 57.4 | 65.2 |
| Generations 364–366 | 66.8 | 93.5 | 80.0 | 143.9 |
| Generations 364–368 (the archive window) | 68.3 | 83.7 | 73.5 | 122.2 |
| Generations 369–375 (after it) | 56.2 | 61.3 | 58.8 | 77.5 |

| Generations counted | S's job time over M's |
|---|---:|
| all 24 (the registered reading) | +7.63% |
| 364–368 only (289 of the 649 s) | +15.90% |
| without 364–368 | +5.38% |
| without 363–368 (S-363 also ran into the window) | +5.27% |
| 352–357 only | +1.77% |
| 369–375 only | +7.75% |

Observation only; it changes no verdict. **Leaving those generations out, the gap is still 5.3 to 5.4%.** That is not
the same as knowing what would have happened without the copy, and the margin over 5% depends on one job, S's slow
collection of generation 358: with its excess of about 120 s set aside too, the gap is 3.3 to 3.6% (4.4 to 4.5% if M's
slow collection of generation 359, 314 s, is set aside as well). Two parts of the gap outside the window are visible
and neither has a recorded cause. One collection of S (generation 358, 18:08) took 374 s against about 250 s; the
other three lines' generation 359, in the half hour after it, was slow as well. And after the window M returned to its
earlier pace while S did not.

The operator step's two readings gave nothing to act on: S was +1.56% after round 1 and +2.34% after round 4. The
cumulative gap stood above 5% once after round 7 and then from round 13 (generation 364) to the end. No equal-time
amendment was registered before the end seal, and none is now (see the [deviations](#deviations-during-the-run)).

**What can be said about S without a new reading. This is an argument about direction, not a verdict; the
registered word stays UNREAD.** S had more time than M, not less. The equal-time rule of
[VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) picks the arm's generation nearest to M's total time. That is
S-373 (cumulative 8,412.5 s, −1.15% of M's total; S-374 is at +3.24%), so it would compare S's generations 370–373
with M's 372–375: earlier S nets, two of which (372 and 373) are already in this panel. The slow-down changes which
generations would be compared, not the nets themselves. At equal generations S's point at 256 is −21.55 with the
whole registered interval below zero. A CLEAR GAIN at equal time would need a point above about +21, so S's nets
would have to be about 42 Elo stronger two generations earlier. By the coordinating session's decision no GPU is
spent on an equal-time amendment for S, because no plausible equal-time reading of it could be a CLEAR GAIN. The
lever stays off. Whether such a reading would say HARM or NO CLEAR GAIN is not known.

### Validity

- **Run.** `VK-20261218` at pin `1d4aa1277`, claimed 2026-12-18 15:23:47, end seal written 2026-12-19 01:18:06,
  supervisor exit 0. 96 generations, 24 a line (352–375), 3,840 games each; 1 attempt, 0 gate refusals, 0 replays,
  no interrupted, failed or recovered job, no stopped line. Job time 9.81 h inside 9.91 h. End seal sha256
  `61003cbb502ce19d5591749d15c9ff8c3122d37bc1550936ee4f6fd83a7c34e6`.
- **Identity and forks.** The identity collect has no differences. The four first-generation games files are
  identical (`first_generation_games`: equal, sha256 `e8ce4d36…825d`), so the forks started the same.
- **`verify`** ran before and after a GPU smoke for the next run that read line M's generation 375 (01:27–01:47).
  Both exited 0 and their outputs are byte-identical (sha256 `866f9b3c…6d39`).
- **Levers.** Every generation passed its lever check in the child and in the supervisor; the 96 `health` lines equal
  the end seal's rows.
- **Wrong resignations** (stop: Wilson lower bound above 2.5%), with the largest bound of each line at any
  generation: M 69 of 6,514 (0.84%), A 52 of 6,517 (0.61%), U 92 of 6,485 (1.19%), S 84 of 6,615 (1.03%).
- **Panel.** The operator's block is byte-identical to the registered one (sha256 `b93f2a7d…7f49`). It ran once,
  01:54–06:11 on 2026-12-19, from a worktree at the pin. It exited 1, which is the registered exit when an arm is
  UNREAD; the decision was written (sha256 `027de93a92d78e181adc9b23d846ab46e67f8721d31f80015dff394b7b05383e`).
  All 128 panel cells and 16 pilot cells are sealed, each with one log, so none was refused or rerun; 25,600 panel
  games, all finished (15,584 by the rules, 10,016 by tablebase). Producer time 1.31 h (100) + 2.15 h (256), and
  0.44 h for the pilot.
- **Recount.** A separate recount for this verdict, from the game files only with the estimator re-implemented,
  reproduces every point, SE, bound, interval, block difference and block SD above to better than 1e-12 Elo.

**What the independent review could check.** The reviewer of this text recounted the strength readings from the
cells' game files and checked the digests, but could not read the run's per-generation records or logs. The
time-window tables were therefore checked for consistency only (with each other and with the decision file's
per-line totals), and the mechanism tables and resignation counts not at all.

### Deviations during the run

- **A bulk copy on the run's disk while the run was live** (2026-12-18, 20:18–22:28, by the coordinating session),
  described [above](#s-is-unread-what-the-extra-time-was). It slowed the lines unequally, S the most.
- **No equal-time amendment was registered for S, although its cumulative gap was above 5% from round 13 to the
  end.** The operator step names only rounds 1 and 4, and both readings were under 5%, so no rule was broken. A
  later check would have caught it: round 13 ended at about 20:49 on 2026-12-18, more than four hours before the end
  seal.

### Mechanism readings (deciding nothing)

Trunk-gradient shares are one batch per reading and scatter widely (the value share's SD over generations is 0.05
to 0.08), so the means carry more than any single generation.

| Line | Loss values at 352 / 363 / 375 | Trunk share before the phase at 352 / 363 / 375 | Mean share over 24 generations, before / after the phase |
|---|---|---|---|
| M | policy 1.267 / 1.267 / 1.255; value 0.727 / 0.721 / 0.709 | policy 0.873 / 0.770 / 0.790; value 0.127 / 0.230 / 0.210 | policy 0.830 / 0.833; value 0.170 / 0.167 |
| A | policy 1.282 / 1.271 / 1.277; soft 1.927 / 2.113 / 2.060; value 0.730 / 0.714 / 0.714 | policy 0.602 / 0.460 / 0.525; soft 0.310 / 0.383 / 0.410; value 0.087 / 0.157 / 0.065 | policy 0.524 / 0.525; soft 0.359 / 0.348; value 0.118 / 0.127 |
| U | policy 1.268 / 1.255 / 1.237; future 2.637 / 2.400 / 2.356; value 0.727 / 0.729 / 0.736 | policy 0.808 / 0.744 / 0.806; future 0.075 / 0.087 / 0.107; value 0.117 / 0.169 / 0.087 | policy 0.736 / 0.742; future 0.088 / 0.088; value 0.176 / 0.169 |
| S | policy (weighted) 1.736 / 1.687 / 1.696; value 0.729 / 0.714 / 0.734 | policy 0.945 / 0.905 / 0.857; value 0.055 / 0.095 / 0.143 | policy 0.846 / 0.865; value 0.154 / 0.135 |

- **Value term's share of the trunk gradient.** Arm minus M, paired by generation (± one standard error): A −0.052
  ± 0.018 before the phase and −0.040 ± 0.026 after; S −0.016 ± 0.016 and −0.032 ± 0.020; U +0.006 ± 0.024 and
  +0.002 ± 0.017. So it fell on A, clearly before the phase and not resolved after it. That is dilution: the
  value term's own gradient norm was not lower there (0.39 against M's 0.33). On S a fall is not resolved.
- **Auxiliary heads**, parameter norm at the fork and at the end: `policy_soft` on A 9.41 → 11.29, `policy_future`
  on U 13.21 → 18.68.
- **S's weights**, over the 24 collected generations: min 0.5, p50 0.85–0.91, p99 2.27–2.60, largest 3.78–5.17, mean
  1 over the rows presented; never the all-one fallback. Mean KL 1.14–1.19 nats, p50 0.80–0.97, p99 4.17–4.78,
  largest 10.6. Single-move-target rows were 20–23% of the policy rows with mean weight 0.94–0.97 and largest 5.17;
  464–590 rows a generation had no stored prior and 107–145 had zero KL. In the probe's batches the weights ran from
  0.5 to 4.41.

| Mean a generation | Held-out EMA policy CE, all 24 / last 8 | Held-out EMA value NLL, all 24 / last 8 | Probe KL | Rows | Updates | Collect s | Timed updates s | Whole job s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M | 1.301 / 1.304 | 0.758 / 0.748 | 0.037 | 69,666 | 259.5 | 258.6 | 36.0 | 354.6 |
| A | 1.311 / 1.298 | 0.766 / 0.761 | 0.035 | 68,389 | 254.2 | 257.7 | 36.2 | 360.9 |
| U | 1.290 / 1.286 | 0.766 / 0.758 | 0.035 | 70,149 | 261.0 | 261.8 | 38.2 | 362.3 |
| S | 1.357 / 1.362 | 0.744 / 0.748 | 0.037 | 70,222 | 261.4 | 262.8 | 36.3 | 381.7 |

These held-out losses are measured on each line's own new games, so they are not a comparison on common positions.
The one held-out difference that stands clear of its scatter is S's policy CE, 0.057 ± 0.007 above M's and higher in
23 of 24 generations. A stored 1.8% fewer rows a generation than M (−1,277 ± 209).

### What this shows, and what it does not

- At 24 generations this panel can show an effect of about ±21 Elo. Neither A nor U showed a gain of that size at
  these settings, and S is unread.
- **A**: the registered interval at 256 ends at +1.27, so a gain of useful size from the soft target (weight 1,
  temperature 4, 24 generations from this net) lies outside it. The interval includes zero, so the deciding word is
  NO CLEAR GAIN and not HARM; HARM is the word at 100, which decides nothing.
- **U** is unresolved around zero: the two depths have opposite signs and both intervals include zero. A gain below
  about +16 at 256 is not excluded.
- **S** has no verdict. Its points are about the same size as A's, at both depths.
- **One control for three arms.** The arm readings are not independent. From the per-opening scores, the sampling
  errors of A − M and S − M correlate at 0.48 at 256 and 0.45 at 100, and any snapshot luck in M's four nets is
  shared in full. It shows in the blocks at 256: all three arms read best in the block where M scored lowest
  (generation 375). So the negative readings of A and S are not two separate pieces of evidence. One check that does
  not use M, not registered and deciding nothing (± one standard error, panel sampling only): A − U is −14.9 ± 7.7
  and S − U −16.8 ± 8.1 at 256, −35.2 ± 8.1 and −30.2 ± 8.3 at 100. With the record's own bound, which adds the
  snapshot term, they are [−35.4, +5.6] and [−37.9, +4.4] at 256, both including zero, and [−56.3, −14.1] and
  [−51.6, −8.8] at 100, both excluding it. A lucky M alone would not produce such differences, though a lucky U
  could.
- **Why A reads low, and why S's points are low, is not established.** Hypotheses the readings allow: (a) on A the added term dilutes
  the value term's share of the trunk gradient, on a line whose value weight was chosen at the old shares; for S
  this is weak, since the fall is not resolved; (b) S fits the unweighted policy target worse (the CE above),
  trading ordinary positions for surprising ones; (c) KataGo's settings were built for a visit-count target under
  PUCT, and its surprise weighting resamples whole rows, while here the Gumbel target already covers every legal move
  and only the policy term is weighted; (d) chance, including the shared M. Nothing here separates them.
- **Pace of line M, observation only.** VM's panel played V348–351 on the same opening chunks, block by block, at the
  same rungs; the settings files differ only in the net, the revision, the label and the start time. With the
  panel's estimator, M 372–375 minus V348–351 is +17.6 [+2.1, +33.2] at 256 (0.5345 against 0.5092) and +11.7 [−4.4,
  +27.8] at 100 on the plain interval; with the snapshot term they are [−3.2, +38.5] and [−9.6, +33.0], and both
  include zero. Over 24 generations that is about +0.7 and +0.5 Elo a generation, against VM's +0.58 and +0.48. This
  reading neither shows nor excludes a lucky M. It decides nothing: the contrast was not registered, it has no
  control line, and V348–351 are also the nets VM's own pace was measured on.

**Limits.** One run, one seed and one fork a line. The levers were tried at one setting each, on a net already 351
generations old, and only in the learn step. Stockfish at these two settings is the only opponent, and no direct
match between the lines was played. The snapshot term in the bound is an earlier run's estimate. The two depths
use different opponents, so their Elo figures are not on one scale.

**What follows.** The main line is M's generation-375 boundary. The next run is
[VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md), registered and not launched. Since no arm was
adopted its lines are M, T (short-term value target) and H (32 / 200 collection searches), all from VK's M; there is
no W and no P line. This run and its panel directory must stay in place for as long as VN reads them.

Evidence: `operations/VK-20261218/` (`start.json`, `end.json`, `jobs/`, each generation's manifests),
`operations/VK-20261218-panel/` (`decision.json`, `cells/`, `pilot/`, one log per cell) and `operations/VK-job/`
(`driver.log`, `driver.rc`, `verify1.log`, `verify2.log`, `chain3.log`, `panel_block.sh`, `panel.log`, `panel.rc`).
