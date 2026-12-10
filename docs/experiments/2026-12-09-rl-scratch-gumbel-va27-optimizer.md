# 2026-12-09 RL — fresh optimizer recipes on VA27's frozen games

> **Registered; not launched.** Drafted by Codex on 2026-12-09 beside the apparatus in the bank
> (`va27_optimizer_apparatus/registration-draft.md`) and published for review unchanged except:
> local paths replaced by placeholders, the passed takeover deadline replaced by a launch-time
> `--deadline`, and this note. The pin `5bc99931f` is published as branch
> `exp/scratch-gumbel-pin-5bc99931f`.

Bank `rl-scratch-gumbel-20261206`. Output `run_VA27_optimizer/`. This is a one-phase test after the
[Ladder 2 transfer readout](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md).
The older Arm O proposal in #1848 stays on hold. It used K's earlier recipe and an unmatched rate
grid. The matched K15 shadow cells motivate the lower rates here.

## Hypothesis and controls

A fresh Muon or Aurora recipe can produce a stronger playing average on VA27's exact training
phase than the best fresh NAdamW recipe and VA27's existing continuation. The fresh NAdamW
control shares the reset and rate search. The existing VA27 average controls against replacing
the current loop recipe, including its carried optimizer state. An advance qualifies a recipe
for a separate on-policy test.

The observation motivating this grid is the 200-pair comparison through K15's update-125
snapshot. At a matched base rate of 3e-4, fresh NAdamW led Muon by +35.7 Elo [−10.0, +81.3] and
Aurora by +32.1 [−12.8, +76.9]. The 1e-3 split recipes performed substantially worse in those
cells. Sources are the sealed games under `run_K_stab/{nfresh03,muon03,aurora03}/match_vs_g15snap125/`.

## Freeze the phase

Every recipe starts from VA26's raw checkpoint and trains on the already banked VA26 and VA27
collects at pin `5bc99931fbc702118717370b4ff37294cd7db05e`. Each candidate gets 321 updates, 164,304
ordered training rows, batch 512, two scheduled presentations, the original seed `2026120601`,
the same probe, mirror rule and 5% holdout, value WDL weight 0.25, value-head LR multiplier 0.25,
and an average from all 321 updates. The GPU driver never calls collect. Before matching a
candidate, the reader checks its realised optimizer and rates, original input digests, exact
ordered `(gen,row)` arrays and output digest.

| VA27 receipt or input | SHA-256 |
|---|---|
| Original train manifest | `b08ffe9793247f082ac17ccea892e475544ed8715675cb07ccba0d092e44da28` |
| VA26 raw checkpoint | `71ef14b1471ea22d8d91b7b8c96e0b6bddbf20a2051148355e8b27d04647a2ee` |
| VA26 collect manifest | `44b5c9dfc424b062df2e8e808c959612a901aba63790342f4ccf020a584eaeae` |
| VA27 collect manifest | `421f24c9317d196e3ced8697502cd9ddccc5bc279f523f623917c84e9bdae788` |
| Probe | `8a151e6cb216003d784a0804fdf233c41c4e07b21f08dab21570a8840be1cfae` |
| VA27 playing average | `92d1b61e63eb85979ce83f2d4fbe690db94f268bc75bd2b8d33f620cbbc3517e` |
| VA27 presented rows | `da64feb24b73b5f444a089cf94f978d486f13db3685f105c56ab072b24e57c7a` |

| Recipe | Base LR | Matrix LR | Matrix scope |
|---|---|---|---|
| NAdamW | 1e-4 and 3e-4 | — | Whole model under NAdamW |
| Muon | 1e-4 and 3e-4 | 2e-3 and 6e-3 | `block_all` |
| Aurora | 1e-4 and 3e-4 | 2e-3 and 6e-3 | `block_all` |

All six start with fresh optimizer state, warm the base and matrix groups from zero for 25
steps, and use the flat schedule thereafter. Keep the original zclip flag. Muon and Aurora use
AdamW for their remaining groups. The CPU preflight built the actual 48 named matrix tensors
for each split at both rates. The explicit scope keeps the matrices matched across both splits.

## Screen on the first 200 opening pairs

Play 400 games per candidate per depth directly against the original VA27 average. Use both
colors on rows [0, 200) of `run_ladder2/ladder2_800.jsonl` with their full histories. The
`--openings-fen` loader consumed these exact 200 histories in order on CPU. Pin the output
sample file at SHA-256 `8237dd8ee029864f9e571531042ccf48c3f4ca6c18209e32b51929c77cd64d70`.

Use the pinned VA arena, 100 and 256 simulations, seed `2026120911`, the loop's matches
(`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`), temperature
0.1, no root noise, both Syzygy directories and threefold. The 600-ply cap after the opening
scores unresolved games as draws. Rank each recipe by the smaller of its two Elo point estimates
against the common control. Select one of the four split recipes and one of the two NAdamW rates.
A tie goes to the lower rate, then Muon before Aurora. An invalid, missing or saturated set
holds the screen unread until the registered observations can be recovered.

## Decide on rows [400, 800) through Stockfish

Play only the split finalist, the fresh NAdamW finalist and the existing VA27 average through
the same rung at each depth. Use 100 sims versus e1600 and 256 sims versus e1900 with the frozen
Ladder 2 binary and match pin `e1ee5c606cdf0953c6f98df6bacffb73f88f768f`. Eight Stockfish
processes, 4,096 nodes per move, Threads 1, Hash 16, the same Syzygy paths, both colors, same
search, and seed `2026120912`. The file `run_ladder2/ladder2_800.jsonl` remains pinned at
SHA-256 `c557de6fe4e514101672d39feeb6eae2cddecf81affe12b6d8640710185759af`. The four
100-pair chunks from [400, 800) are disjoint from the screen.

**Deciding yardstick** is the pair of 95% lower bounds through each common opponent against each
control. Estimate each difference by opening pair with the Ladder 2 delta method. Advance only
if **all four lower bounds exceed zero**. Otherwise hold VA. A missing or saturated deciding
comparison is `UNREAD`. The two Stockfish settings are nominal calibration labels. Assess only
differences within each rung.

Run this command from the VA pin after all sets seal.

```bash
bank=<the scratch Gumbel bank rl-scratch-gumbel-20261206>
CUDA_VISIBLE_DEVICES= PYTHONPATH=. <the shared venv python> -B \
  "$bank/va27_optimizer_apparatus/va27_optimizer_rule.py" confirm "$bank/run_VA27_optimizer"
```

**Power, stated before the run (added in review; no rule or file changed).** A paired difference
on 400 opening pairs through one rung has a standard error of about 17 Elo (ladder 2). All four
lower bounds above zero therefore needs a true advantage of roughly +50 Elo at both depths over
both controls. For scale, VA30 − VA26, four further generations, read +52.8 and +38.8 through
the same rungs. `HOLD VA` is the expected word; it shows that no recipe cleared that bar on one
phase, not that the recipes are equal.

**Reported only (pre-stated; decides nothing).** The fresh NAdamW finalist minus the existing
VA27 average through each rung, from the same deciding cells: it measures what resetting the
optimizer state at a lower rate does to this phase on its own.

## Apparatus and recovery

| File | SHA-256 |
|---|---|
| `prepare_va27_optimizer.py` | `06e359e9ebf6ed5b0b08da5cbe6c19f0f03596cba6f68e5b7f8543cab4799b5d` |
| `va27_optimizer_rule.py` | `bf1a1c61167c3d2b72abd8b50ef1f8076ca92e731d87070e0f90611ae05bfc05` |
| `va27_optimizer_driver.py` | `e7f3e01dfd314749d076279b7bb058f9c9e91a67281cd824020d7b4621e2ec6e` |
| `audit_ladder2.py` | `48cf254815822620a3ff7c3d91abcc00d092a7eead8c01cb2d2306b87fe46367` |

The above files live in the bank's `va27_optimizer_apparatus/`. The driver looks up the merged
registration commit, verifies the file hashes against it, verifies both clean pins, checks
Ladder 2's official and independent completion receipts and takes the bank's takeover lock.
Within each stage, the production GPU gate still applies after three clean samples spaced 20
seconds apart.

After the registration PR is merged, launch from the VA pin using its PR number and exact
merge SHA. The draft's takeover deadline (2026-12-09 19:00 EST) passed before this registration
was published; the launch passes a fresh `--deadline` (an epoch time chosen at launch and written
in the launch note). A running stage can
finish and seal. A new stage cannot start past that cutoff.

```bash
cd <the VA pin worktree at 5bc99931f>
bank=<the scratch Gumbel bank rl-scratch-gumbel-20261206>
CUDA_VISIBLE_DEVICES= PYTHONPATH=. <the shared venv python> -B -u \
  "$bank/va27_optimizer_apparatus/va27_optimizer_driver.py" \
  --registration-pr "$DEEPFIN_VA27_PR" --merge "$DEEPFIN_VA27_MERGE" --deadline "$DEEPFIN_VA27_DEADLINE"
```

The schedule is six frozen training phases, 12 direct sets and 24 Stockfish sets. Recent
timings put it near 2 h 20 min under clear idle checks. Allow up to three hours for start gates
and phase verification when scheduling. Resume using the same command. A validated training
manifest or match receipt is verified and reused. An unfinished match is moved aside before
replaying that cell. A rejected validity check stops progression and preserves the observations.
The driver respects the bank-wide and VA stop/pause markers between stages.

CPU preflight checked the original receipts, training inputs and six sets of trainer flags.
It verified each 321-update plan, same 48-matrix binding for split arms, the 200 full-history
openings, and CLI dispatch at both depths. A fixture exercised all 42 planned stages, finalist
selection, the deciding threshold, and re-entry with sealed, partial and altered plans. A two-game
CPU arena used the planned command builder to verify that the PGN distinguishes the two sides and
that game rows preserve opening history and ply-cap draw scores. Candidate strength remains unmeasured.

## Confounds

One frozen training seed and one phase. The rate grid compares complete recipes, including
the split optimizers' AdamW auxiliaries, weight decay and gradient clipping scope. The K15
screen reported an 82 Elo swing under a shuffle change. This design holds the shuffle fixed.
A result on the frozen phase still requires on-policy replication.

Added in review: (1) the incumbent trained at base rate 1e-3 with optimizer state carried from
generation 26, while every candidate restarts from a reset at 1e-4 or 3e-4, so a candidate
differs from the incumbent in rate and state as well as in optimizer; the fresh NAdamW control
shares the reset. (2) Each candidate's average includes its 25 warm-up updates. (3) The split
finalist is the best of four recipes and the NAdamW finalist the best of two, so the screen
favours the split side; the deciding cells are on disjoint openings.
