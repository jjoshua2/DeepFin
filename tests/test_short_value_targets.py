"""Short-term value targets (utils/short_value.py): the numpy builder, on games computed by hand.

``target_h(t) = (1 - lam) * sum_k lam**k * v(t + k)``, ``lam = 1 - 1/h``, every ``v`` in the point of view of the
side to move at ply ``t``, the final outcome past the last ply. The reference below is that SUM, written out term by
term with the perspective flip per ply; the builder under test is a backward recursion in White's point of view, so
the two share no arithmetic.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.utils.short_value import (
    SHORT_VALUE_HORIZONS,
    SHORT_VALUE_SUM_TOLERANCE,
    horizon_decay,
    horizon_slot_and_value,
    parse_short_value_horizons,
    short_value_targets,
    target_entropy,
    validate_short_value_horizons,
)

WHITE_WIN, DRAW, WHITE_LOSS = 0, 1, 2


def _game(values: Sequence[Sequence[float]], *, start_ply: int = 0, outcome: int, end_ply: int | None = None,
          horizons: tuple[int, ...] = SHORT_VALUE_HORIZONS, usable: list[bool] | None = None,
          plies: list[int] | None = None, single_reply: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Targets of a self-play game: one record a ply from ``start_ply``, White to move on even plies."""
    ply = list(range(start_ply, start_ply + len(values))) if plies is None else plies
    return short_value_targets(
        ply_index=ply, pov_white=[p % 2 == 0 for p in ply], search_wdl=np.asarray(values, dtype=np.float64),
        usable=[True] * len(values) if usable is None else usable, outcome_white=outcome,
        end_ply=(ply[-1] + 1 if ply else start_ply) if end_ply is None else end_ply, horizons=horizons,
        single_reply_plies=single_reply)


def _reference(values: Sequence[Sequence[float]], t: int, h: int, outcome_white: int,
               start_ply: int = 0) -> np.ndarray:
    """The definition as a sum over the remaining plies of record ``t`` (index into ``values``), in its own POV."""
    lam = 1.0 - 1.0 / h
    mover_white = (start_ply + t) % 2 == 0
    total = np.zeros(3)
    n = len(values) - t
    for k in range(n):
        w, d, l = values[t + k]
        same_side = ((start_ply + t + k) % 2 == 0) == mover_white
        total += (1.0 - lam) * lam ** k * np.asarray([w, d, l] if same_side else [l, d, w])
    outcome = np.zeros(3)
    outcome[outcome_white if mover_white else 2 - outcome_white] = 1.0
    return total + lam ** n * outcome   # (1 - lam) * sum_{k >= n} lam**k = lam**n


def test_registered_horizons_and_their_decays() -> None:
    assert SHORT_VALUE_HORIZONS == (4, 8, 16, 32)
    assert [horizon_decay(h) for h in SHORT_VALUE_HORIZONS] == [0.75, 0.875, 0.9375, 0.96875]
    assert [horizon_slot_and_value(h) for h in SHORT_VALUE_HORIZONS] == [(0, 4), (1, 8), (2, 16), (3, 32)]
    for bad in (0, 1, 6, 64, -8, 8.0, "8", True, None):
        with pytest.raises(ValueError, match="not registered"):
            horizon_slot_and_value(bad)


def test_a_short_decisive_game_by_hand() -> None:
    # Three plies (W, B, W to move), White wins. Horizon 4: lam = 3/4.
    values = [(0.6, 0.3, 0.1), (0.2, 0.3, 0.5), (0.9, 0.1, 0.0)]
    targets, has = _game(values, outcome=WHITE_WIN, horizons=(4,))
    assert has.tolist() == [True, True, True]
    # ply 2 (White): 1/4 * v2 + 3/4 * win
    np.testing.assert_allclose(targets[2, 0], [0.25 * 0.9 + 0.75, 0.25 * 0.1, 0.0], atol=1e-12)
    # ply 1 (Black): 1/4 * v1 + 3/16 * flip(v2) + 9/16 * loss (White won, Black to move)
    np.testing.assert_allclose(
        targets[1, 0], [0.25 * 0.2 + 0.1875 * 0.0, 0.25 * 0.3 + 0.1875 * 0.1, 0.25 * 0.5 + 0.1875 * 0.9 + 0.5625],
        atol=1e-12)
    # ply 0 (White): 1/4 * v0 + 3/16 * flip(v1) + 9/64 * v2 + 27/64 * win
    np.testing.assert_allclose(
        targets[0, 0],
        [0.25 * 0.6 + 0.1875 * 0.5 + 0.140625 * 0.9 + 0.421875,
         0.25 * 0.3 + 0.1875 * 0.3 + 0.140625 * 0.1,
         0.25 * 0.1 + 0.1875 * 0.2 + 0.140625 * 0.0], atol=1e-12)
    # the slots of the horizons not asked for stay empty
    assert not targets[:, 1:].any()


def test_every_horizon_matches_the_definition_on_a_longer_game() -> None:
    rng = np.random.default_rng(3)
    values = [tuple(float(x) for x in rng.dirichlet(np.ones(3))) for _ in range(23)]
    for outcome in (WHITE_WIN, DRAW, WHITE_LOSS):
        for start in (0, 7):                      # a game that starts on a Black-to-move book position too
            targets, has = _game(values, start_ply=start, outcome=outcome)
            assert has.all()
            np.testing.assert_allclose(targets.sum(axis=2), 1.0, atol=1e-12)
            assert (targets >= 0).all()
            for slot, h in enumerate(SHORT_VALUE_HORIZONS):
                for t in range(len(values)):
                    np.testing.assert_allclose(targets[t, slot], _reference(values, t, h, outcome, start), atol=1e-12)
    # the horizons really differ
    targets, _ = _game(values, outcome=WHITE_WIN)
    for a in range(len(SHORT_VALUE_HORIZONS)):
        for b in range(a + 1, len(SHORT_VALUE_HORIZONS)):
            assert np.abs(targets[:, a] - targets[:, b]).max() > 1e-2


def test_perspective_alternates_with_the_side_to_move() -> None:
    # Every search says "the side to move is winning" (0.8, 0.2, 0). In ONE point of view that alternates between
    # winning and losing, so a target that did not flip would keep 0.8 on its win channel at every ply.
    values = [(0.8, 0.2, 0.0)] * 6
    targets, _ = _game(values, outcome=DRAW, horizons=(4,))
    lam = 0.75
    for t in range(6):
        n = 6 - t
        win = sum(0.25 * lam ** k * (0.8 if k % 2 == 0 else 0.0) for k in range(n))
        loss = sum(0.25 * lam ** k * (0.0 if k % 2 == 0 else 0.8) for k in range(n))
        np.testing.assert_allclose(targets[t, 0], [win, 1.0 - win - loss, loss], atol=1e-12)
        if n >= 2:
            assert targets[t, 0, 2] > 0.1          # the opponent's "winning" plies are this row's losing mass
    # the same game seen from the other colour: White's rows and Black's rows are computed alike
    shifted, _ = _game(values, start_ply=1, outcome=DRAW, horizons=(4,))
    np.testing.assert_allclose(shifted[:, 0], targets[:, 0], atol=1e-12)


def test_the_outcome_fills_every_ply_after_the_last() -> None:
    values = [(0.2, 0.6, 0.2)] * 3
    lam = 0.75
    for outcome, last_mover_pov in ((WHITE_WIN, 0), (DRAW, 1), (WHITE_LOSS, 2)):
        targets, _ = _game(values, outcome=outcome, horizons=(4,))
        # the last record is White's (ply 2): its tail weight lam goes to the outcome in White's point of view
        want = 0.25 * np.asarray([0.2, 0.6, 0.2])
        want[last_mover_pov] += lam
        np.testing.assert_allclose(targets[2, 0], want, atol=1e-12)
        # Black's row (ply 1) sees the same outcome mirrored
        assert targets[1, 0, 2 - last_mover_pov] >= lam ** 2 - 1e-12
    # a drawn game: no decisive mass beyond what the searches themselves said
    drawn, _ = _game(values, outcome=DRAW, horizons=(32,))
    np.testing.assert_allclose(drawn[0, 3], _reference(values, 0, 32, DRAW), atol=1e-12)
    assert drawn[0, 3, 1] > 0.9                    # almost all of a long horizon's weight is on the drawn outcome


def test_a_resigned_game_and_its_played_through_twin() -> None:
    # White's searches collapse; the game resigns after ply 3 (0-1). The played-through twin goes on for four more
    # plies and Black converts. The first four plies' targets differ only by where the outcome's weight starts.
    head = [(0.5, 0.3, 0.2), (0.4, 0.3, 0.3), (0.05, 0.05, 0.9), (0.9, 0.05, 0.05)]
    tail = [(0.02, 0.03, 0.95), (0.95, 0.03, 0.02), (0.01, 0.01, 0.98), (0.98, 0.01, 0.01)]
    resigned, has = _game(head, outcome=WHITE_LOSS, horizons=(8,))
    played, has_played = _game(head + tail, outcome=WHITE_LOSS, horizons=(8,))
    assert has.all()
    assert has_played.all()
    for t in range(4):
        np.testing.assert_allclose(resigned[t, 1], _reference(head, t, 8, WHITE_LOSS), atol=1e-12)
        np.testing.assert_allclose(played[t, 1], _reference(head + tail, t, 8, WHITE_LOSS), atol=1e-12)
    # resigned: the last row (Black to move, ply 3) gets 7/8 of its weight from "Black won"
    np.testing.assert_allclose(resigned[3, 1], 0.125 * np.asarray(head[3]) + 0.875 * np.asarray([1.0, 0.0, 0.0]),
                               atol=1e-12)
    assert not np.allclose(resigned[:4, 1], played[:4, 1])
    # A false resignation that was played through and DRAWN: the fill is the real result, not the resign verdict.
    drawn, _ = _game(head + tail, outcome=DRAW, horizons=(8,))
    np.testing.assert_allclose(drawn[7, 1], 0.125 * np.asarray(tail[3]) + 0.875 * np.asarray([0.0, 1.0, 0.0]),
                               atol=1e-12)


def test_a_tablebase_adjudicated_game_ends_on_the_adjudicated_result() -> None:
    # The game is adjudicated when it reaches the tablebase: the last SEARCHED ply is 4, the adjudicated position
    # (ply 5) has no record, and the result is the tablebase's (a draw) whatever the searches believed.
    values = [(0.7, 0.2, 0.1), (0.1, 0.2, 0.7), (0.8, 0.1, 0.1), (0.1, 0.1, 0.8), (0.9, 0.05, 0.05)]
    targets, has = _game(values, outcome=DRAW, end_ply=5, horizons=(4, 8))
    assert has.all()
    for slot, h in ((0, 4), (1, 8)):
        for t in range(5):
            np.testing.assert_allclose(targets[t, slot], _reference(values, t, h, DRAW), atol=1e-12)
    assert targets[4, 0, 1] == pytest.approx(0.25 * 0.05 + 0.75)


def test_fast_plies_between_full_plies_enter_the_average() -> None:
    # Records exist for EVERY ply (full and fast); rows are written for the full ones only. The target of a full
    # ply is built from all of them, so it differs from one built on the full plies alone.
    rng = np.random.default_rng(5)
    values = [tuple(float(x) for x in rng.dirichlet(np.ones(3))) for _ in range(12)]
    full = [0, 4, 5, 9]                                    # the plies that would store a row
    targets, has = _game(values, outcome=WHITE_LOSS, horizons=(8,))
    assert has.all()
    for t in full:
        np.testing.assert_allclose(targets[t, 1], _reference(values, t, 8, WHITE_LOSS), atol=1e-12)
    only_full, _ = short_value_targets(
        ply_index=full, pov_white=[p % 2 == 0 for p in full], search_wdl=np.asarray([values[p] for p in full]),
        usable=[True] * 4, outcome_white=WHITE_LOSS, end_ply=12, horizons=(8,))
    # with the fast plies missing, the chain from the end is broken at ply 11: nothing can be built at all
    assert not only_full.any()


def test_a_gap_stops_the_chain_and_earlier_records_get_no_target() -> None:
    values = [(0.3, 0.4, 0.3)] * 8
    usable = [True, True, True, False, True, True, True, True]      # ply 3: another engine's move (no search value)
    targets, has = _game(values, outcome=WHITE_WIN, usable=usable)
    assert has.tolist() == [False, False, False, False, True, True, True, True]
    assert not targets[:4].any()
    np.testing.assert_allclose(targets[4, 1], _reference(values, 4, 8, WHITE_WIN), atol=1e-12)
    # a missing ply (no record at all) is a gap too, and so are plies missing at the END of the game
    skipped, has_skipped = _game(values[:6], plies=[0, 1, 2, 4, 5, 6], outcome=WHITE_WIN, end_ply=7)
    assert has_skipped.tolist() == [False, False, False, True, True, True]
    assert not skipped[:3].any()
    _, has_tail = _game(values[:6], outcome=WHITE_WIN, end_ply=9)   # plies 6..8 were played without a record
    assert not has_tail.any()
    # alternate plies only (a game against another engine): no row can be built
    _, has_alt = _game(values[:4], plies=[0, 2, 4, 6], outcome=DRAW, end_ply=8)
    assert not has_alt.any()
    # two usable records of one ply: neither is "the" search of that ply
    _, has_double = _game(values[:5], plies=[0, 1, 2, 2, 3], outcome=DRAW, end_ply=4)
    assert has_double.tolist() == [False, False, False, False, True]


def test_a_ply_with_one_legal_move_is_worth_the_position_its_move_leads_to() -> None:
    # Plies 1, 2 and 5 had one legal move: never searched, no record. Their values by hand, each in ITS mover's
    # point of view: ply 5 is the last, so it is the outcome (White won: a loss for Black); ply 2 is ply 3's value
    # seen from White; ply 1 is ply 2's value seen from Black, i.e. ply 3's own triple again.
    searched = {0: (0.5, 0.3, 0.2), 3: (0.1, 0.2, 0.7), 4: (0.6, 0.3, 0.1)}
    by_hand = [searched[0], (0.1, 0.2, 0.7), (0.7, 0.2, 0.1), searched[3], searched[4], (0.0, 0.0, 1.0)]
    for start in (0, 7):                                  # ply 1 is White's in the second game: the mirror image
        outcome = WHITE_WIN if start == 0 else WHITE_LOSS
        targets, has = _game(list(searched.values()), plies=[start + p for p in searched], outcome=outcome,
                             end_ply=start + 6, single_reply=tuple(start + p for p in (1, 2, 5)))
        assert has.all()
        for i, t in enumerate(searched):
            for slot, h in enumerate(SHORT_VALUE_HORIZONS):
                np.testing.assert_allclose(targets[i, slot], _reference(by_hand, t, h, outcome, start), atol=1e-12)
    # the same plies not named: each is a gap, and nothing is averaged across it
    _, none = _game(list(searched.values()), plies=list(searched), outcome=WHITE_WIN, end_ply=6)
    assert not none.any()
    _, late = _game(list(searched.values()), plies=list(searched), outcome=WHITE_WIN, end_ply=6, single_reply=(5,))
    assert late.tolist() == [False, True, True]


def test_naming_a_single_reply_ply_bridges_no_other_gap() -> None:
    values = [(0.3, 0.4, 0.3)] * 4
    # ply 2 had one legal move, ply 3 was another engine's: ply 2's value is unknown too
    _, has = _game(values, plies=[0, 1, 4, 5], outcome=DRAW, single_reply=(2,))
    assert has.tolist() == [False, False, True, True]
    # a placeholder record at a single-reply ply (the other engine's seat): the ply is known, the record is no row
    targets, has = _game([(0.3, 0.4, 0.3), (0.0, 1.0, 0.0), (0.8, 0.1, 0.1)], usable=[True, False, True],
                         outcome=WHITE_WIN, single_reply=(1,))
    assert has.tolist() == [True, False, True]
    np.testing.assert_allclose(
        targets[0, 1], _reference([(0.3, 0.4, 0.3), (0.1, 0.1, 0.8), (0.8, 0.1, 0.1)], 0, 8, WHITE_WIN), atol=1e-12)
    # a ply that WAS searched keeps its own value; two searches of one ply stay a gap
    own = [(0.5, 0.3, 0.2), (0.6, 0.3, 0.1), (0.8, 0.1, 0.1)]
    np.testing.assert_array_equal(_game(own, outcome=DRAW, single_reply=(1,))[0], _game(own, outcome=DRAW)[0])
    _, has = _game(values, plies=[0, 1, 1, 2], outcome=DRAW, single_reply=(1,))
    assert has.tolist() == [False, False, False, True]


def test_default_and_unrequested_horizons_build_nothing() -> None:
    values = [(0.3, 0.4, 0.3)] * 4
    targets, has = _game(values, outcome=DRAW, horizons=())
    assert targets.shape == (4, len(SHORT_VALUE_HORIZONS), 3)
    assert not targets.any()
    assert not has.any()
    only8, has8 = _game(values, outcome=DRAW, horizons=(8,))
    assert has8.all()
    assert not only8[:, [0, 2, 3]].any()
    np.testing.assert_allclose(only8[:, 1].sum(axis=1), 1.0, atol=1e-12)
    empty, has_empty = short_value_targets(ply_index=[], pov_white=[], search_wdl=np.zeros((0, 3)), usable=[],
                                           outcome_white=DRAW, end_ply=0, horizons=(8,))
    assert empty.shape == (0, len(SHORT_VALUE_HORIZONS), 3)
    assert has_empty.shape == (0,)


def test_search_values_are_renormalised_and_bad_ones_refused() -> None:
    # float16 / float32 search values need not sum to exactly 1: each is renormalised before it enters the average
    values = [(0.61, 0.3, 0.1), (0.2, 0.31, 0.5)]
    targets, _ = _game(values, outcome=DRAW, horizons=(4,))
    np.testing.assert_allclose(targets.sum(axis=2)[:, 0], 1.0, atol=1e-12)
    norm = [tuple(np.asarray(v) / sum(v)) for v in values]
    np.testing.assert_allclose(targets[0, 0], _reference(norm, 0, 4, DRAW), atol=1e-12)
    for bad, pattern in (((float("nan"), 0.5, 0.5), "not finite"), ((float("inf"), 0.0, 0.0), "not finite"),
                         ((0.0, 0.0, 0.0), "no mass"), ((-1.0, 0.0, 0.0), "no mass")):
        with pytest.raises(ValueError, match=pattern):
            _game([(0.3, 0.4, 0.3), bad], outcome=DRAW, horizons=(4,))
    # ... but only where the value is read: an unusable record's placeholder is never looked at
    targets, has = _game([(float("nan"),) * 3, (0.3, 0.4, 0.3)], outcome=DRAW, horizons=(4,), usable=[False, True])
    assert has.tolist() == [False, True]
    assert np.isfinite(targets).all()
    with pytest.raises(ValueError, match="ended at ply"):
        _game([(0.3, 0.4, 0.3)] * 3, outcome=DRAW, end_ply=2, horizons=(4,))
    with pytest.raises(ValueError, match="outcome class"):
        _game([(0.3, 0.4, 0.3)], outcome=3, horizons=(4,))
    with pytest.raises(ValueError, match="differ in length"):
        short_value_targets(ply_index=[0, 1], pov_white=[True], search_wdl=np.zeros((2, 3)), usable=[True, True],
                            outcome_white=DRAW, end_ply=2, horizons=(4,))


def test_the_float16_round_trip_keeps_a_distribution_within_the_stored_tolerance() -> None:
    rng = np.random.default_rng(11)
    values = [tuple(float(x) for x in rng.dirichlet(np.ones(3) * 0.3)) for _ in range(200)]
    targets, _ = _game(values, outcome=WHITE_LOSS)
    stored = targets.astype(np.float16)
    back = stored.astype(np.float64)
    assert np.abs(back.sum(axis=2) - 1.0).max() < SHORT_VALUE_SUM_TOLERANCE / 2
    assert np.abs(back - targets).max() < 2.0 ** -11
    assert (back >= 0).all()
    assert stored.dtype == np.float16
    assert stored.shape == (200, 4, 3)


def test_horizon_settings_are_validated_and_have_one_spelling() -> None:
    assert validate_short_value_horizons(()) == ()
    assert validate_short_value_horizons(None) == ()
    assert validate_short_value_horizons([4, 8]) == (4, 8)
    assert validate_short_value_horizons((8,)) == (8,)
    bad_sets: tuple[Any, ...] = ((8, 4), (8, 8), (5,), (8, 64), ("8",), (True,), "8", 8, 0, {8})
    for bad in bad_sets:
        with pytest.raises(ValueError, match=r"not registered|strictly increasing|tuple or list"):
            validate_short_value_horizons(bad)
    assert parse_short_value_horizons("") == ()
    assert parse_short_value_horizons("8") == (8,)
    assert parse_short_value_horizons("4,8,16,32") == (4, 8, 16, 32)
    bad_specs: tuple[Any, ...] = ("8,4", "8,8", " 8", "8 ", "4, 8", "08", "8,", "x", "5", None, 8, (8,), ["8"])
    for spec in bad_specs:
        with pytest.raises(ValueError, match=r"short_value_horizons|not registered"):
            parse_short_value_horizons(spec)


def test_target_entropy() -> None:
    e = target_entropy(np.asarray([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [2.0, 2.0, 0.0]]))
    np.testing.assert_allclose(e, [0.0, np.log(3.0), np.log(2.0), np.log(2.0)], atol=1e-12)
