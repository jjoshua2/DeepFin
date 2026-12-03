# Strict finite selfplay tablebases

`selfplay.syzygy_outcome_mode` defaults to `rule50_v1` (since 2026-12-01): the
continuous collector's adjudication, whole-game rescoring and in-search probe
use the same `rule50_match_status` decision as this strict route, without its
witnesses, censoring or Stockfish contract (see `docs/development.md`,
Tablebases). `theoretical_wdl` keeps the legacy theoretical labels. The opt-in
`rule50_match_v1` contract is supported by **finite `play_batch` calls only**.
Ray Tune, continuous Worker sessions, suspension and persisted-game resume are refused;
the Worker checks before asset/model synchronization. This feature does not
enable a running experiment or qualify a teacher, dataset or learned model.

Strict mode requires the same full WDL+DTZ path for selfplay and Stockfish,
`syzygy_in_search: true`, `syzygy_adjudicate: true` and adjudication fraction
one. The native Gumbel TB consumer is required; the volatility Python path and
other search routes refuse instead of silently ignoring TB. The caller supplies
an actual Stockfish engine/pool initialized with `syzygy_50_move_rule=True` and
`syzygy_probe_limit=6`; capability checks and a ready barrier must have completed.
Pool replacements retain these explicit options. Policy rescoring is optional.

Each call owns a safe no-eviction Python tablebase handle. Both WDL and DTZ
must contain every canonical 3–6-man material. Missing eligible probes raise.
The handle closes after synchronous search/finalization returns, on success or
exception; globally cached legacy handles are never closed by this session.
Live changes to the strict TB settings require a new finite call. The outcome
mode is restart-required in YAML reload and in the Worker manifest fingerprint.

Rules decisions replay the original opening stack plus played actions and
verify the exact native final FEN, including clocks. This separate rules board
does not alter `SelfplayState.replay_board` or the model's encoding history.
Natural endings under the game's draw rule (`GameConfig.draw_rule`, #1604) take
precedence. The default `threefold` ends a game only on a position that has
occurred three times, or at halfmove clock 100; `claimable` is the pre-#1604
claim policy (`claim_draw=True`: drawn as soon as the side to move could claim)
and is accepted only on this strict route. The in-search rule50-aware probe
(`SyzygyProbe(rule50_aware=True, draw_rule=...)`) follows the same rule: under
`claimable` a clock-99 leaf is a claim draw, under `threefold` it is probed.
Under `threefold` the probe also gives the draw VALUE to any positive-clock ±2
leaf whose `|dtz| + clock >= 101`, a win that cannot fit the moves left (the
draw direction of `rule50_leaf_status`; `rule50_match_status_and_dtz_draw`).
So the two rules' searches differ at every positive clock, not only at the game
end; the `claimable` search is unchanged. It is never a solved status: the
game's adjudication plays such a position on, and a solved draw could become a
reused root with no proven move to play. Strict `threefold` collects (and
`arena_standard.py --syzygy` runs) from #1622's merge (`fd27265ab`) until the
follow-up that added it (#1686, merged as `b1005f002`) searched those leaves
with the net's WDL.
A `simple_rl` collect's plan carries the code identity, so a resume across the
change is refused (`--redo` collects the generation anew); the arena binds it
into its fingerprint (`syzygy_leaf_dtz_draw`).
The shared conservative rule50 primitive treats cursed/blessed WDL ±1 as draw;
decisive ±2 is qualified at a reset clock. Positive-clock decisive results stay
unresolved and play on. At a fixed cap, unresolved attempts emit **no replay
rows**, no SF/default-draw label, and increment `BatchStats.censored_games`.
`BatchStats.games` counts finalized attempts, including these censored attempts;
it is not a count of qualified training games.

An `on_game_provenance` callback is mandatory, including for zero-row attempts.
The frozen witness distinguishes `NATURAL`, `TB_ADJUDICATED` and `UNRESOLVED`;
it records root/history, terminal position/clock/turn, played-move offset,
raw WDL/DTZ where probed, conservative status/result and max pieces. Asset
identity is explicitly a digest of resolved file paths, sizes and modification
times, **not a content hash**. An experiment must separately bind its actual
asset inventory and content authority. `native_result` retains the native
board string; strict `natural_result` uses the full-history board under the game's draw rule.

Strict finalization never replaces an actual result with the last theoretical
TB result found earlier in the game. If policy rescoring is enabled, it uses
the same owned handle, original legal histories and exact record ply/offset/POV
joins. It ranks only fully resolved legal children with the existing DTZ
ranking helper; ambiguous roots/children abstain, missing covered children
raise. Applied and abstained record plies are retained separately. It cannot
change hard game outcomes. No new loss, categorical-rebuild, optimizer or
architecture behavior is introduced.

SF node queries snapshot full `root_fen` and immutable ordered UCI moves at
the actual query position. A pending label retains that P1 history for later
escalation even after its slot advances. The public transport validates the
final FEN/clocks before I/O; strict queries never catch an unsupported-history
error and retry as bare FEN. Legacy callers omit these optional fields.

`tests/test_selfplay_strict_tb.py` contains synthetic consumer regressions for
configuration, opening-boundary claims, strict outcomes, caps, ownership,
policy-only finalization, per-record POV and SF snapshot/replacement custody.
These tests do not substitute for separately admitted actual CPU tablebase/SF
qualification and an excluded producer qualification before research collection.
