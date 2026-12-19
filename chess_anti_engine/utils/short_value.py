"""Short-term value targets: exponentially averaged future search values of one game (numpy only).

KataGo's auxiliary value targets. For a row at ply ``t`` of a game and a horizon ``h`` (mean ``h`` plies,
``lam = 1 - 1/h``):

    target_h(t) = (1 - lam) * sum_{k >= 0} lam**k * v(t + k)

``v(p)`` is the search's root value at ply ``p`` as a (win, draw, loss) triple, expressed from the point of view of
the side to move at ply ``t`` (win and loss swap whenever the mover at ``p`` is the other side). Every ply after
the last one played takes the game's final outcome (a one-hot triple, the outcome the main value target uses), so
the tail of the sum is ``lam**n * outcome`` with ``n`` the plies left from ``t``. The target is a convex combination
of distributions, so it is a distribution.

``short_value_targets`` builds the targets of every record of ONE finished game with the backward recursion
``G(p) = (1 - lam) * v(p) + lam * G(p + 1)``, ``G(end) = outcome``, in float64 and in White's point of view,
converting to the record's own point of view at the end. A record gets a target only when every ply from its own
to the game's last one has a KNOWN value: the recursion stops at the first ply without one (a ply played by
another engine, an outcome-only record), and every earlier record is left without a target instead of being given a
value averaged over a gap.

A ply with exactly one legal move is known without a search: its position is worth what the position after that
move is worth, ``v(p) = v(p + 1)`` in one point of view, and ``v(end)`` is the outcome. Self-play never searches
such a ply (``selfplay/network_turn.py`` ``_apply_forced_moves`` pushes the move and writes no record), so the
caller names them (``single_reply_plies``); any other ply without a usable record is a gap. The identity holds for
these plies only: a ply with a choice is not worth what the move played there led to.

The stored row field (``replay/shard.py``) has one slot per REGISTERED horizon (``SHORT_VALUE_HORIZONS``), in that
order, shape ``(len(SHORT_VALUE_HORIZONS), 3)``; the slot of a horizon the collect did not ask for is all zero,
which is how a reader tells "not collected" from a target (a target sums to 1).
"""
from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Sequence
from typing import Any

import numpy as np

# The registered horizons (mean plies), in stored slot order. Fixed: the stored field's shape is
# (len(SHORT_VALUE_HORIZONS), 3), so changing this tuple changes the shard schema.
SHORT_VALUE_HORIZONS: tuple[int, ...] = (4, 8, 16, 32)
SHORT_VALUE_FIELD = "short_value_target"
SHORT_VALUE_FLAG = "has_short_value"
# |sum - 1| a stored (float16) target may show: three entries, each rounded to 11 significant bits.
SHORT_VALUE_SUM_TOLERANCE = 5e-3
# Why the recursion stopped in a game (``gap_cause`` of selfplay/finalize.py; counted in the collect's stats.json).
GAP_STOCKFISH_PLY = "stockfish_ply"        # a ply the opponent engine played: no search value of this network
GAP_TWO_RECORDS = "two_search_records"     # two searches recorded for one ply
GAP_NO_RECORD = "no_search_record"         # a ply of this network with a choice of moves and no search value
SHORT_VALUE_GAP_CAUSES: tuple[str, ...] = (GAP_STOCKFISH_PLY, GAP_TWO_RECORDS, GAP_NO_RECORD)


def horizon_decay(horizon: int) -> float:
    """``lam = 1 - 1/h`` of a registered horizon."""
    return 1.0 - 1.0 / float(horizon_slot_and_value(horizon)[1])


def horizon_slot_and_value(horizon: Any) -> tuple[int, int]:
    """(stored slot, horizon) of a registered horizon; ValueError for anything else."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) not in SHORT_VALUE_HORIZONS:
        raise ValueError(f"short-value horizon {horizon!r} is not registered; the registered horizons are "
                         f"{list(SHORT_VALUE_HORIZONS)}")
    return SHORT_VALUE_HORIZONS.index(int(horizon)), int(horizon)


def validate_short_value_horizons(horizons: Iterable[Any] | None) -> tuple[int, ...]:
    """The collect setting as a tuple: registered horizons, strictly increasing (so no duplicates); () = off.

    A tuple or a list (what a JSON record hands back) or None; anything else, a string included, is refused."""
    if horizons is None:
        return ()
    if not isinstance(horizons, (tuple, list)):
        raise ValueError(f"short_value_horizons must be a tuple or list of registered horizons, got {horizons!r}")
    out = tuple(horizon_slot_and_value(h)[1] for h in horizons)
    if any(b <= a for a, b in itertools.pairwise(out)):
        raise ValueError(f"short_value_horizons must be strictly increasing without repeats, got {list(out)}")
    return out


def parse_short_value_horizons(spec: Any) -> tuple[int, ...]:
    """The collect setting's string form ("8", "4,8"; "" = off) as a tuple.

    The setting is a string so it round-trips through a JSON manifest and compares equal to itself wherever a
    collect's settings are pinned or compared. Only the canonical spelling is accepted (registered horizons,
    increasing, comma-separated, no spaces), so one horizon set has one recorded value."""
    if not isinstance(spec, str):
        raise ValueError(f"short_value_horizons must be a string such as '8' or '4,8' ('' = off), got {spec!r}")
    if spec == "":
        return ()
    try:
        raw = [int(x) for x in spec.split(",")]
    except ValueError as exc:
        raise ValueError(f"short_value_horizons wants comma-separated integers, got {spec!r}") from exc
    out = validate_short_value_horizons(raw)
    if ",".join(str(h) for h in out) != spec:
        raise ValueError(f"short_value_horizons {spec!r} is not in canonical form "
                         f"{','.join(str(h) for h in out)!r}")
    return out


def _swap(wdl: np.ndarray) -> np.ndarray:
    return wdl[..., ::-1]


def short_value_targets(*, ply_index: Sequence[int], pov_white: Sequence[bool], search_wdl: Any,
                        usable: Sequence[bool], outcome_white: int, end_ply: int,
                        horizons: Iterable[Any],
                        single_reply_plies: Collection[int] = ()) -> tuple[np.ndarray, np.ndarray]:
    """(targets ``(n, len(SHORT_VALUE_HORIZONS), 3)`` float64, has ``(n,)`` bool) for one finished game's records.

    ``ply_index[i]`` / ``pov_white[i]``: record i's absolute game ply and whether White is to move there.
    ``search_wdl[i]``: its search root value (W, D, L) from its own mover's point of view. ``usable[i]``: False for a
    record that carries no search value of its own (a ply another engine played, an outcome-only record).
    ``outcome_white``: the final outcome class from White's point of view (0 win, 1 draw, 2 loss). ``end_ply``: the
    game's ply count when it ended, i.e. the ply index after the last move played. ``single_reply_plies``: the plies
    whose position had exactly one legal move; one without a usable record takes the value of the ply after it (the
    outcome, after the last ply). A ply with a usable record always uses the record.

    Row i of ``targets`` is in record i's own point of view; the slot of a horizon not in ``horizons`` is zero, and
    so is every slot of a record with ``has[i]`` False. Refused: a usable search value that is not finite or has no
    mass, a record at or after ``end_ply``, an outcome class outside 0..2."""
    wanted = validate_short_value_horizons(horizons)
    ply = np.asarray(ply_index, dtype=np.int64).reshape(-1)
    n = int(ply.size)
    white = np.asarray(pov_white, dtype=bool).reshape(-1)
    ok = np.asarray(usable, dtype=bool).reshape(-1)
    v = np.asarray(search_wdl, dtype=np.float64).reshape(n, 3) if n else np.zeros((0, 3), dtype=np.float64)
    if white.size != n or ok.size != n:
        raise ValueError("short_value_targets: per-record inputs differ in length")
    if int(outcome_white) not in (0, 1, 2):
        raise ValueError(f"short_value_targets: outcome class {outcome_white!r} is not 0, 1 or 2")
    targets = np.zeros((n, len(SHORT_VALUE_HORIZONS), 3), dtype=np.float64)
    has = np.zeros(n, dtype=bool)
    if not wanted or n == 0:
        return targets, has
    if int(ply.max()) >= int(end_ply):
        raise ValueError(f"short_value_targets: a record at ply {int(ply.max())} of a game that ended at ply "
                         f"{int(end_ply)}")
    # One usable record per ply, or the ply is a gap: two records of one ply cannot both be "the" search there.
    by_ply: dict[int, int] = {}
    doubled: set[int] = set()
    for i in np.flatnonzero(ok):
        p = int(ply[i])
        if p in by_ply:
            doubled.add(p)
        by_ply[p] = int(i)
    outcome = np.zeros(3, dtype=np.float64)
    outcome[int(outcome_white)] = 1.0
    slots = [horizon_slot_and_value(h)[0] for h in wanted]
    lam = np.asarray([horizon_decay(h) for h in wanted], dtype=np.float64)[:, None]
    single_reply = frozenset(int(p) for p in single_reply_plies)
    running = np.repeat(outcome[None, :], len(wanted), axis=0)  # G(end) in White's point of view, one row a horizon
    value_white = outcome                                       # v(p + 1) in White's point of view; v(end) = outcome
    for p in range(int(end_ply) - 1, int(ply.min()) - 1, -1):
        i = by_ply.get(p)
        if p in doubled or (i is None and p not in single_reply):
            break
        if i is None:                                           # one legal move: v(p) = v(p + 1), value_white stays
            running = (1.0 - lam) * value_white[None, :] + lam * running
            continue
        value = v[i]
        if not np.isfinite(value).all():
            raise ValueError(f"short_value_targets: the search value at ply {p} is not finite ({value.tolist()})")
        value = np.maximum(value, 0.0)
        mass = float(value.sum())
        if not mass > 0.0:
            raise ValueError(f"short_value_targets: the search value at ply {p} has no mass")
        value = value / mass
        value_white = value if bool(white[i]) else _swap(value)
        running = (1.0 - lam) * value_white[None, :] + lam * running
        targets[i, slots] = running if bool(white[i]) else _swap(running)
        has[i] = True
    return targets, has


def target_entropy(target: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of rows of (W, D, L) triples, renormalised (float64)."""
    p = np.maximum(np.asarray(target, dtype=np.float64), 0.0)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(axis=-1)
