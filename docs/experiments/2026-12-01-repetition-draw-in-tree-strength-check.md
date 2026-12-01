# Search: in-tree twofold repetition rule (`repetition_draw = in_tree_twofold`, #1581) vs the current rule, 64-sim strength check (registered, not launched)

Date: 2026-12-01. Status: registered. It launches when the GPU is free and PR #1593 (the option) is merged; the
launcher runs from a checkout of main at or after that merge, with rebuilt extensions. Nothing trains. The live run and
its yaml are untouched.

## Why

The current search rule (`any_twofold`) scores any position that occurred earlier in the game as an exact draw, the
first time the search reaches it. That includes game history from before the search root. Over the board, a position
that has occurred once before is not a draw: it needs a third occurrence. lc0's rule (`in_tree_twofold`) applies the
twofold shortcut only when the earlier occurrence is inside the search tree (at or after the root). A position that
only repeats pre-root history is searched normally, and is a draw only on a genuine threefold.

The owner ranked this the top fix: "anything that causes weird optimism or drawishness cannot be fixed with more
training". A search rule that misprices repetitions biases every stored target and every played move it touches, and
training cannot correct it.

The mechanism, per side:
- **Losing side.** The rule shows a repetition escape that does not exist on the board yet. That is optimism.
- **Winning side.** It sees the opponent's single repeat as a forced draw and steers away from lines that allow one.
  That is drawishness.

Option B1 of [the twofold-as-proven-draw record](2026-11-19-twofold-repetition-as-proven-draw.md) is the same rule.
That record makes a frozen target-side audit its decider and the arena a guard. This record is the arena reading the
owner asked for; it does not replace that audit.

## Reach (banked, CPU, read-only)

**Stored-row census, pool_G3 (962,267 rows, 48 shards).**
- 3.56 % of rows have at least one root move into a pre-root twofold.
- In 29.7 % of those rows, that move is the target's top move.
- The share of rows rises with game phase: 0.22 % before ply 40, 12.31 % from ply 120.
- **How the draws end** (full replay; bank `~/chess-artifacts/draw-audit-20261201/`, `termination_mix.json`):
  - 27,955 games; 14,117 draws = 8,233 tablebase-adjudicated + 5,884 natural.
  - The natural draws are 5,698 repetition claims (96.8 %), 150 fifty-move claims (clock 99) and 36 stalemates.
- **The repetition draws are mostly genuine.** The judge used Syzygy ≤ 6 men with the 50-move rule, else Stockfish at 100k nodes.
  - 94–95 % of final positions are within ±50 cp.
  - The side to move was clearly winning (≥ +300 cp or a TB win) in only 0.4–0.5 % (3/785, 4/776, 4/764).
  - So the labels are nearly clean, and the rule is not shown to cost won games there.
- **Play evidence that does fit #1581:**
  - a side at ≤ −150 cp with a twofold available played it 8 of 8 times (only 8 such chances in 1,800 sampled games);
  - a side at ≥ +150 cp played it 3 of 736.

Details are in the #1593 PR body.

**Search-level counterfactual** (`reach_search_1581.py`, below). **Running; it is reported here by amendment before launch.**
- **Sample:** 400 uniformly sampled stored roots each from pool_G3 and from fast-volume pool_G1 (a fixed sealed prefix of
  that live collect).
- **Method:** each root is re-searched with its collect's own gen_0000 net in the collect's search shape, under both
  rules, with the same rng, noise off and a cold tree.
- **Per root:**
  - whether the old rule left a pre-root twofold DRAW leaf in the tree;
  - the target TV between the two rules (share above 0.01);
  - whether the chosen move changed.

## Arms, control, settings

- **Arm:** `sl_base.pt` searching with `repetition_draw=in_tree_twofold`.
- **Control:** the same file searching with the default `any_twofold`. The two seats differ only in that one search
  option (`--cand-gumbel` / `--ref-gumbel`).
- **Net:** `~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt`, sha256 `a39f900c944477c4…`. It is the same file on
  both seats, so there is no net confound.
- **Settings:**
  - 64 sims, `matched_sims`, search shape `training`, no Gumbel noise, compile off;
  - the pilot's `eval.pgn` (4,000 openings), 16 opening plies, max plies 600 scored as a draw on reaching them
    (`--on-max-plies draw`; the count is reported in reading 2);
  - the production Syzygy pair.
- **Games:** 12,800 in two seat legs of 6,400 games (3,200 colour-swapped pairs) each, at seed 2026120181. Both legs use
  the same seed, so pair id p is the same opening in both legs.
  - Leg A: arm = candidate.
  - Leg B: arm = reference.
- **What the arena cannot see:** it searches cold trees, so the #1593 reuse invalidation is not exercised. The rule
  itself acts at every root that has game history.
- **Game rule (#1604), the same in both arms:** `arena_standard.py` ends a game as soon as the side to move *could*
  claim (a move that would make a threefold, or clock 99), even when that side is winning. So this match measures the
  search rule under auto-claim, which is also how the RL collect scores its games.
- **Registered expectation: modest.** The rule changes play at about 3.6 % of stored positions, concentrated at ply
  ≥ 80, and the labels it touches are nearly clean. A point estimate near 0 is the likely outcome; the rule below
  does not change because of that.

## The ONE deciding yardstick

```bash
SL=$HOME/chess-artifacts/operations/rl-run1-pilot/sl_base.pt
OUT=$HOME/chess-artifacts/arena-repetition-draw-1581; mkdir -p "$OUT"
TB="$HOME/projects/chess/data/syzygy_3-4-5:$HOME/projects/chess/data/syzygy_6"
COMMON="--candidate $SL --reference $SL --sims 64 --games 6400 --mode matched_sims --search-shape training \
  --no-gumbel-noise --openings $HOME/chess-artifacts/operations/rl-run1-pilot/openings/eval.pgn --opening-plies 16 \
  --max-plies 600 --on-max-plies draw --syzygy $TB --compile off --seed 2026120181 --out $OUT/results.jsonl"
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --cand-gumbel repetition_draw=in_tree_twofold \
  --label rd1581_A --games-out $OUT/A.games.jsonl --pgn-out $OUT/A.pgn
PYTHONPATH=. python -u scripts/arena_standard.py $COMMON --ref-gumbel repetition_draw=in_tree_twofold \
  --label rd1581_B --games-out $OUT/B.games.jsonl --pgn-out $OUT/B.pgn
PYTHONPATH=. python scripts/arena_seat_balanced_pool.py --arm $SL \
  --a-games $OUT/A.games.jsonl --a-result $OUT/results.jsonl --a-label rd1581_A \
  --b-games $OUT/B.games.jsonl --b-result $OUT/results.jsonl --b-label rd1581_B --out $OUT/pool.json
```

Read `pool.json` → `result.pooled.elo_ci95`; the arm is the `in_tree_twofold` seat.

**Pre-committed rule** (12,800 games, final, no interim look):

| Reading | Verdict |
|---|---|
| LB95 > 0 | **adopt**: `in_tree_twofold` is stronger at 64 sims. |
| UB95 < 0 | **reject**: `in_tree_twofold` is weaker at 64 sims. |
| Otherwise | **not resolved at 12,800 games**: quote the interval (about ±4.6 Elo at the measured match-scale SE). |

"Adopt" licenses a separate production change: flip the default, or set the option in the RL collect. That change gets
its own record. A one-data-affecting-change window applies to it, because the rule moves the stored targets of the
3.6 % of rows above.

## Second pre-registered reading: how games end, per arm (reported, not deciding)

```bash
python3 ~/chess-artifacts/repetition-draw-1581/read_endings_1581.py \
  --a-pgn $OUT/A.pgn --b-pgn $OUT/B.pgn --out $OUT/endings.json
```

The script replays each game from its PGN start (the post-book FEN). It classifies each ending with the draw audit's
own classifier, `replay_games.py` `classify`, loaded from the audit bank with its sha256 `52bcc1e8…` pinned and
refused if changed. The arena's `syzygy` and `max_plies` terminations map to the audit's `tb_adjudication` and
`unresolved_cap`. The arm's side comes from the `WhiteSearch`/`BlackSearch` header that
carries `repetition_draw=in_tree_twofold`; the script refuses a game where that is ambiguous, and refuses a leg whose
pair ids do not each have two games. It reports:
- **R2a:** draw rate, repetition-ending rate (any `threefold*` class, i.e. genuine or claim-by-move) and max-plies rate over all 12,800 games and per leg, plus the
  arm's and the base's win rates.
- **R2b:** repetition endings **entered** by the arm vs by the base, where "entered" means the side whose move
  produced the final position. The claimant (the side to move at the end) and the full ending-class table are
  reported too.
- **R2c:** draw rate and repetition rate **when ahead**: among games whose final material favours side X by ≥ 3
  (P1 N3 B3 R5 Q9), for X = arm and X = base.
- 95 % intervals for the arm-minus-base differences of R2b and R2c, by a bootstrap over `PairId`. A key holds the
  same opening's four games.

**Expected direction under the hypothesis.** It is stated before the run, and a contrary sign is reported as such.
- The arm should enter fewer repetitions than the base when it is the side that is worse: it no longer sees a
  pre-root repeat as a free draw.
- When ahead, the arm should draw less often than the base (R2c).
- The match draw rate (R2a) has no expected sign. The base escapes into repetitions the arm would allow, and the arm
  may now find real threefold escapes the base misjudges.

None of these readings can override the Elo verdict. A draw-rate shift with an unresolved Elo is reported as
"behaviour changed, strength not resolved".

## Next step if the match is not negative (registered here, not launched)

If the verdict is not "reject" (that is, UB95 ≥ 0), the next experiment is one generation collected with the option on
vs the same generation with it off:
- the same recipe: SL base, the fast-volume G1 collect and trainer settings, rows once, the same recal;
- the only difference is `simple_rl_loop.py collect --repetition-draw in_tree_twofold`;
- each baked net is judged at 64 sims, 12,800 games, against the other. The same rule applies: LB95 > 0 better,
  UB95 < 0 worse, else not resolved;
- with the mechanism readings: the census above on each arm's collect, the draw-ending mix, and the endings reading on
  the match.

It needs its own record with the exact commands before any collect compute.

## Cost and recovery

- **Cost:** about 2.5 GPU-h. Basis: phase B's 64-sim seats took 4,534–4,587 s per 6,400 games. The reading script is
  CPU only.
- **Recovery:** nothing trains, and no live state, banked file or yaml changes. To stop, kill the arena process. A
  relaunch with the same `--out` / `--games-out` resumes from the game log and never re-rolls a finished pair.
  Production is unaffected whatever the verdict, because the default stays `any_twofold` until a separate change.

## Bank

`~/chess-artifacts/repetition-draw-1581/`:
- `read_endings_1581.py` (sha256 `faa85b830d93dcad…`). Fixture-checked on a constructed pair of legs: entry and claimant
  attribution, material sign, the classifier pin and leg refusal.
- `reach_search_1581.py` (sha256 `6647a33c3d7cbef1…`) and its outputs: per-row observations keyed by shard, row, game id and
  ply, with FEN.

## Readout

Not launched.
