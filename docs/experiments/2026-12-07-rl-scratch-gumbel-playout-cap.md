# 2026-12-07: RL — from-scratch Gumbel loop with KataGo playout-cap randomisation (registered, not launched)

Parent: [2026-12-06 plain Gumbel loop from random weights](2026-12-06-rl-scratch-gumbel-loop.md), arm P
(c_scale 1.0, 100 sims, `s256x8`, 1,536 games per generation). This is that record's follow-up 3, moved ahead of
the SL-start control because of what arm P showed. One change: the playout cap.

## What arm P showed (generations 1–10; its verdict is recorded in the parent record)

- Step Elo (generation N vs N−1, 400 games, 100 sims): +90, +166, +6, +2, +72, 0, −20, +151, −100 for steps 2–10.
  Generation 6 vs generation 1: +348 [+300, +410]. Steps 7–10 sum to about +31: flat and oscillating.
- **The value head memorises games.** Mean training value loss per phase fell 0.87 → 0.67 → 0.45 → 0.28 → … → 0.17
  (generation 10), while value NLL on held-out games (5 % of each window's games, never trained on) was 0.69 at
  generation 2 and then 0.74–1.58, above the 1.10 of a uniform guess in six of generations 3–10, moving by up to
  0.7 between consecutive generations. Held-out policy cross-entropy has not improved since generation 2 (2.38;
  2.53–2.65 after).
- A generation is ≈ 118 k rows from 1,536 games: about 77 stored positions per game sharing one outcome label, each
  presented twice, and a two-generation window of about 3,000 games.

## Hypothesis and control

- **Hypothesis**: with full search (and a stored row) on a quarter of the plies and a cheap search on the rest, the
  same collection time yields about 2.5× the games with a quarter of the rows per game. The value head then
  generalises (held-out value NLL stays below 1.0 and close to the training loss), and the loop keeps gaining past
  the generation where arm P went flat.
- **Control**: arm P, already banked (generations 1–11), same net, seed, search settings on full plies, optimizer.
  No new control compute.

## Design (arm K) — identical to arm P except

- `--full-prob 0.25 --fast-sims 16`: each ply is a full ply with probability 0.25 (100 sims, Gumbel noise, stores a
  policy + value row) and otherwise a fast ply (16 sims, no root noise, plays the search's move, stores **no row**;
  `--fast-value-rows` stays off — value-only rows from fast plies would put the per-game label correlation back).
  KataGo's ratio is 600 / 100 visits at p = 0.25; 100 / 16 keeps the same ratio.
- **`GAMES = 3840`** (five waves of the 768 slots; arm P 1,536). Expected mean cost per ply 0.25 × 100 + 0.75 × 16 =
  37 sims against 100, so ≈ 2.5× the games is about the same collection time; the realised wall time per generation
  is reported beside arm P's (≈ 1,350 s with the owner's CPU jobs running beside it). Expected rows per generation
  ≈ 3,840 × 77 × 0.25 ≈ 74 k (arm P ≈ 118 k), so about 290 updates per phase against 440: fewer updates is part of
  the treatment, not a separate change.
- Everything else as arm P: random init with the same seed, `s256x8`, c_scale 1.0 with the min-max rescale, m 16,
  c_visit 50, fresh tree per move, corrected draw rules, Syzygy, book openings, value = outcome,
  `--presentations 2`, NAdamW 1e-3 (500-step warmup, continued optimizer state), step matches of 400 games at
  100 sims with noise off. Arena play is not capped (every arena move is a full search).

## Deciding yardstick (one)

Arm K's generation-11 net (candidate) vs arm P's generation-11 net (reference), the parent record's arena command
at 100 sims, c_scale 1.0 on both seats, 400 games (200 EVAL openings, both colours, pair = unit). The same match is
played at generations 4 and 8 and reported.

## Pre-committed rule

- **SUCCESS**: K11 vs P11 has LB95 > 0, AND the sum of arm K's own step point estimates for steps 7–11 is ≥ +100
  (arm P's flat stretch).
- **KILL**: K8 vs P8 has UB95 < 0 → stop at generation 8 (behind at equal generations with no sign of catching up).
- Otherwise NO-SUCCESS at generation 11. A K11-vs-P11 interval containing 0 is reported as "not resolved".
- **Mechanism prediction, reported whatever the Elo**: arm K's held-out value NLL is below 1.0 at every generation
  from 3 on, and its gap to the phase's mean training value loss is under half of arm P's at the same generation.
  If the prediction holds and the Elo rule fails, memorisation was not what held arm P back; if it fails, the cap
  did not fix memorisation and the next lever is the window (more games per update), not this one again.
- Budget: ≈ 0.75 GPU-h per generation, ≈ 8.5 GPU-h to generation 11, plus three cross-arm matches (≈ 0.3 GPU-h).

## Mechanism readings (every generation)

As the parent record, plus: rows per game, games per generation-hour, mean training value loss beside held-out
value NLL, share of plies searched in full (realised), self-play draw rate and game length (fast plies play weaker
moves, so outcomes get noisier — the known cost of the cap).

## Recovery

As the parent record: every generation keeps its collect, trainer checkpoint and arenas; resume = rerun the
launcher; `STOP` drains a collect. Arm P's bank is read-only for this record.

## Confounds

- Fewer rows and updates per generation come with the cap (stated above); a win or loss is for the package.
- Fast plies add weaker moves to the games, so positions and outcomes differ in kind, not only in count.
- One seed per arm; the owner's CPU jobs share the machine, so wall times are compared with that noted.
- Arm P's generation-11 net is the fixed reference; arm P is not extended.
