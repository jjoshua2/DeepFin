"""Short-term value targets in the scratch loop: stored by collection, trained by the learn step.

Two default-off settings (collect ``short_value_horizons``, train ``w_short_value`` / ``short_value_horizon``), so
every test asks the repo's standing question: does an accepted value reach the consumer (the row finalize writes,
the batch and loss kwargs ``compute_loss`` is called with, the weights the phase saves), and does the default
change nothing. The builder itself is tests/test_short_value_targets.py.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import (
    KEY_NEUTRAL_DEFAULTS,
    LEVER_OFF_SETTINGS,
    SHORT_VALUE_BATCH_KEY,
    TrainSettings,
    load_window,
    recorded_settings,
    select_short_value_target,
    train_generation,
    trainer_kwargs,
)
from chess_anti_engine.utils.short_value import (
    SHORT_VALUE_FIELD,
    SHORT_VALUE_FLAG,
    SHORT_VALUE_HORIZONS,
    short_value_targets,
    target_entropy,
)
from tests.simple_rl_helpers import QuietStockfish, save_tiny_checkpoint, tiny_model
from tests.test_short_value_targets import _reference

H = len(SHORT_VALUE_HORIZONS)


def _settings(**kw: Any) -> TrainSettings:
    base: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.0, "seed": 7, "lr": 1e-3,
                            "mirror_prob": 0.0}
    return TrainSettings(**{**base, **kw})


# ---------------------------------------------------------------------------
# the row field: shard round trip, default rows unchanged
# ---------------------------------------------------------------------------

def _targets(n: int, seed: int, horizons: tuple[int, ...] = (4, 8)) -> np.ndarray:
    """(n, H, 3) stored-shape targets with the slots of ``horizons`` filled (distinct per slot)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, H, 3), dtype=np.float32)
    for h in horizons:
        out[:, SHORT_VALUE_HORIZONS.index(h)] = rng.dirichlet(np.ones(3), n).astype(np.float32)
    return out


def test_the_field_round_trips_through_a_shard_as_float16_and_default_rows_do_not_carry_it(tmp_path: Path) -> None:
    from chess_anti_engine.replay.augment import mirror_sample
    from chess_anti_engine.replay.shard import (
        arrays_to_samples, load_shard_arrays, prune_storage_arrays, samples_to_arrays, save_local_shard_arrays,
    )
    from tests.test_simple_rl_learn import _rows

    samples = _rows(6, marker=0.0, seed=1)[0]
    plain = prune_storage_arrays(samples_to_arrays(samples))
    assert SHORT_VALUE_FIELD not in plain
    assert SHORT_VALUE_FLAG not in plain
    assert all(s.short_value_target is None for s in arrays_to_samples(plain))

    stored = _targets(6, seed=2)
    for i in (0, 2, 3, 5):
        samples[i].short_value_target = stored[i]
    arrays = samples_to_arrays(samples)
    assert arrays[SHORT_VALUE_FIELD].dtype == np.float16
    assert arrays[SHORT_VALUE_FIELD].shape == (6, H, 3)
    assert arrays[SHORT_VALUE_FLAG].tolist() == [1, 0, 1, 1, 0, 1]
    # Every other array is what the plain rows hold: the field adds two keys and changes none.
    pruned = prune_storage_arrays(arrays)
    assert set(pruned) - set(plain) == {SHORT_VALUE_FIELD, SHORT_VALUE_FLAG}
    for k, v in plain.items():
        np.testing.assert_array_equal(pruned[k], v, err_msg=k)
    path = tmp_path / "shard_00000.zarr"
    save_local_shard_arrays(path, arrs=arrays)
    loaded, _ = load_shard_arrays(path, lazy=False, validate=True)
    assert np.asarray(loaded[SHORT_VALUE_FIELD]).dtype == np.float16
    np.testing.assert_array_equal(np.asarray(loaded[SHORT_VALUE_FLAG]), [1, 0, 1, 1, 0, 1])
    np.testing.assert_allclose(np.asarray(loaded[SHORT_VALUE_FIELD], dtype=np.float64)[[0, 2, 3, 5]],
                               stored[[0, 2, 3, 5]], atol=2.0 ** -11)
    assert not np.asarray(loaded[SHORT_VALUE_FIELD])[[1, 4]].any()
    back = arrays_to_samples({k: np.asarray(v) for k, v in loaded.items()})
    assert [s.short_value_target is not None for s in back] == [True, False, True, True, False, True]
    np.testing.assert_allclose(cast(np.ndarray, back[2].short_value_target), stored[2], atol=2.0 ** -11)
    # a value in the row's own point of view: the left-right mirror copies it
    mirrored = mirror_sample(back[2])
    np.testing.assert_array_equal(cast(np.ndarray, mirrored.short_value_target),
                                  np.asarray(back[2].short_value_target, dtype=np.float32))
    assert mirror_sample(back[1]).short_value_target is None


def test_a_flagged_row_without_mass_or_with_a_bad_value_is_refused_at_the_shard() -> None:
    from chess_anti_engine.replay.shard import samples_to_arrays, validate_arrays
    from tests.test_simple_rl_learn import _rows

    samples = _rows(3, marker=0.0, seed=1)[0]
    samples[0].short_value_target = _targets(1, seed=3)[0]
    samples[1].short_value_target = np.zeros((H, 3), dtype=np.float32)     # flagged, no horizon filled
    with pytest.raises(ValueError, match="non-positive sum"):
        validate_arrays(samples_to_arrays(samples))
    samples[1].short_value_target = _targets(1, seed=4)[0]
    arrays = samples_to_arrays(samples)
    validate_arrays(arrays)
    arrays[SHORT_VALUE_FIELD][0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_arrays(arrays)
    arrays[SHORT_VALUE_FIELD] = arrays[SHORT_VALUE_FIELD][:, :2]           # another horizon count
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_arrays(arrays)


# ---------------------------------------------------------------------------
# finalize: every ply's search value enters, rows are written for full plies only
# ---------------------------------------------------------------------------

def _record(ply: int, wdl: tuple[float, float, float], *, full: bool = True) -> Any:
    from chess_anti_engine.moves import POLICY_SIZE
    from chess_anti_engine.selfplay.state import _NetRecord

    policy = np.zeros((POLICY_SIZE,), dtype=np.float32)
    policy[0] = 1.0
    return _NetRecord(
        x=np.zeros((146, 8, 8), dtype=np.float32), policy_probs=policy,
        net_wdl_est=np.array([0.0, 1.0, 0.0], dtype=np.float32), search_wdl_est=np.array(wdl, dtype=np.float32),
        pov_color=chess.WHITE if ply % 2 == 0 else chess.BLACK, ply_index=ply, has_policy=full,
        priority=1.0, sample_weight=1.0, keep_prob=1.0)


def _state(**game: Any) -> Any:
    return cast(Any, SimpleNamespace(
        selfplay_arr=[False], starting_boards=[chess.Board()], opening_source_arr=["unit"], move_idx_history=[[]],
        rng=np.random.default_rng(1), net_color_arr=[1], short_value_coverage={},
        game=SimpleNamespace(categorical_bins=32, hlgauss_sigma=0.04, max_plies=240, policy_encoding="az_4672",
                             soft_policy_temp=1.0, input_history_encoding="lc0_root_legacy_meta",
                             history_rep_fix=False, record_prior_top1=True, policy_row_retention="all_eligible",
                             **game)))


def _samples(records: list[Any], *, result: str, total: int, **game: Any) -> list[Any]:
    from chess_anti_engine.selfplay.finalize import _build_replay_samples

    return _build_replay_samples(
        _state(**game), 0, records, result=result, tb_policy_overrides={}, vol_targets=[None] * len(records),
        sf_vol_targets=[None] * len(records), total_plies_played=total,
        ply_to_index={int(r.ply_index): i for i, r in enumerate(records)})


VALUES = [(0.5, 0.3, 0.2), (0.3, 0.3, 0.4), (0.6, 0.2, 0.2), (0.2, 0.2, 0.6), (0.7, 0.2, 0.1), (0.1, 0.2, 0.7),
          (0.8, 0.1, 0.1)]
FULL = [True, False, False, True, True, False, True]     # the plies searched at the full budget


def test_finalize_stores_the_target_on_full_ply_rows_built_from_every_plys_search_value() -> None:
    records = [_record(p, v, full=f) for p, (v, f) in enumerate(zip(VALUES, FULL, strict=True))]
    samples = _samples(records, result="1-0", total=7, short_value_horizons="4,8")
    assert [int(s.ply_index) for s in samples] == [0, 3, 4, 6]      # fast plies store no row
    for s in samples:
        t = int(s.ply_index)
        assert s.short_value_target is not None
        assert s.short_value_target.shape == (H, 3)
        assert s.short_value_target.dtype == np.float32
        for slot, h in ((0, 4), (1, 8)):
            # the definition over ALL seven plies (fast ones included), White won
            np.testing.assert_allclose(s.short_value_target[slot], _reference(VALUES, t, h, 0), atol=1e-6)
        assert not s.short_value_target[2:].any()
        # the row's own outcome label and the target's fill are the same result
        assert int(s.wdl_target) == (0 if t % 2 == 0 else 2)
    # ply 3 is Black's: White's win is its loss channel
    assert samples[1].short_value_target[1, 2] > samples[1].short_value_target[1, 0]
    # a target built from the full plies' values alone would be another number
    only_full = [VALUES[p] for p in (0, 3, 4, 6)]
    assert not np.allclose(samples[0].short_value_target[1], _reference(only_full, 0, 8, 0), atol=1e-3)


def test_finalize_default_builds_nothing_and_the_setting_changes_no_other_field() -> None:
    records = [_record(p, v, full=f) for p, (v, f) in enumerate(zip(VALUES, FULL, strict=True))]
    off = _samples(records, result="1-0", total=7)                               # a config without the field
    empty = _samples(records, result="1-0", total=7, short_value_horizons="")
    on = _samples(records, result="1-0", total=7, short_value_horizons="8")
    assert all(s.short_value_target is None for s in (*off, *empty))
    assert all(s.short_value_target is not None for s in on)
    for a, b in zip(off, on, strict=True):
        for f in dataclasses.fields(a):
            if f.name == "short_value_target":
                continue
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(x, np.ndarray):
                np.testing.assert_array_equal(x, y, err_msg=f.name)
            else:
                assert x == y, f.name


@pytest.mark.parametrize(("result", "outcome_white"), [("1-0", 0), ("0-1", 2), ("1/2-1/2", 1), ("*", 1)])
def test_finalize_fills_with_the_result_the_value_target_uses(result: str, outcome_white: int) -> None:
    # A resigned, adjudicated or capped game reaches finalize as its final result string; the last row's tail
    # weight goes to that result in the row's own point of view ("*", a capped game, is the draw wdl_target uses).
    records = [_record(p, v) for p, v in enumerate(VALUES)]
    samples = _samples(records, result=result, total=7, short_value_horizons="8")
    last = samples[-1]                                                           # ply 6, White to move
    want = 0.125 * np.asarray(VALUES[6])
    want[outcome_white] += 0.875
    np.testing.assert_allclose(last.short_value_target[1], want, atol=1e-6)
    assert int(last.wdl_target) == outcome_white
    black = samples[-2]                                                          # ply 5, Black to move
    np.testing.assert_allclose(black.short_value_target[1], _reference(VALUES, 5, 8, outcome_white), atol=1e-6)


def test_finalize_gives_no_target_across_a_ply_without_a_search_value() -> None:
    from chess_anti_engine.selfplay.finalize import _game_short_value_targets

    records = [_record(p, v) for p, v in enumerate(VALUES)]
    records[3].is_sf_outcome_only = True          # a Stockfish ply's placeholder record: not a search value
    targets, has = _game_short_value_targets(records, result="0-1", total_plies_played=7, horizons=(8,))
    assert targets is not None
    assert has.tolist() == [False, False, False, False, True, True, True]
    np.testing.assert_allclose(targets[4, 1], _reference(VALUES, 4, 8, 2), atol=1e-6)
    none, has_none = _game_short_value_targets(records, result="0-1", total_plies_played=7, horizons=())
    assert none is None
    assert not has_none.any()
    # plies played after the last record (none of them searched): no row can be given a target
    _, has_tail = _game_short_value_targets([_record(p, v) for p, v in enumerate(VALUES)], result="0-1",
                                            total_plies_played=9, horizons=(8,))
    assert not has_tail.any()


def test_a_missing_ply_with_a_choice_of_moves_stays_a_gap_and_names_its_cause() -> None:
    from chess_anti_engine.moves import move_to_index
    from chess_anti_engine.selfplay.finalize import _build_replay_samples

    def finalized(plies: list[int], *, selfplay: bool = True, net_white: bool = True, fen: str = chess.STARTING_FEN,
                  ucis: str = "e2e4 e7e5 g1f3 b8c6 f1b5") -> tuple[list[bool], dict[str, Any]]:
        start, board, history = chess.Board(fen), chess.Board(fen), []
        for uci in ucis.split():
            history.append(int(move_to_index(chess.Move.from_uci(uci), board)))
            board.push_uci(uci)
        records = [_record(p, VALUES[p - start.ply()]) for p in plies]
        state = _state(short_value_horizons="8")
        state.starting_boards, state.move_idx_history = [start], [history]
        state.selfplay_arr, state.net_color_arr = [selfplay], [int(net_white)]
        samples = _build_replay_samples(
            state, 0, records, result="1-0", tb_policy_overrides={}, vol_targets=[None] * len(records),
            sf_vol_targets=[None] * len(records), total_plies_played=board.ply(),
            ply_to_index={p: i for i, p in enumerate(plies)})
        return [s.short_value_target is not None for s in samples], state.short_value_coverage[0]

    def gap(ply: int | None, cause: str | None) -> dict[str, Any]:
        return {"gap_ply": ply, "gap_cause": cause, "single_reply_plies": 0}

    assert finalized([0, 1, 2, 3, 4]) == ([True] * 5, gap(None, None))
    assert finalized([0, 1, 3, 4]) == ([False, False, True, True], gap(2, "no_search_record"))
    assert finalized([0, 1, 2, 3]) == ([False] * 4, gap(4, "no_search_record"))
    assert finalized([0, 1, 2, 2, 3, 4]) == ([False] * 4 + [True, True], gap(2, "two_search_records"))
    # ply 3 is Black's: the opponent engine's when the network is White, the network's own when it is Black
    assert finalized([0, 2, 4], selfplay=False) == ([False, False, True], gap(3, "stockfish_ply"))
    assert finalized([0, 1, 2, 4], selfplay=False, net_white=False) == (
        [False, False, False, True], gap(3, "no_search_record"))
    # Ply 61 had one legal move but DID record a search: it is no single-reply ply, and twice recorded it is a gap.
    forced: dict[str, str] = {"fen": "6Q1/8/8/8/8/1b5k/8/1K6 w - - 0 30", "ucis": "b1b2 h3h4 g8g4 h4g4"}
    assert finalized([58, 60, 61], **cast(Any, forced)) == ([False, True, True], gap(59, "no_search_record"))
    assert finalized([58, 60, 61, 61], **cast(Any, forced)) == ([False] * 4, gap(61, "two_search_records"))


# ---------------------------------------------------------------------------
# real games (the production turn, the compiled recorder, finalize) with a ply the recorder skips
# ---------------------------------------------------------------------------

def _one_game(tmp_path: Path, line: str, *, index: int = 0, forced: dict[int, list[dict[str, Any]]] | None = None,
              opponent: Any = None, max_plies: int = 30, **settings: Any) -> tuple[list[Any], Any]:
    """Play one doled game on the tiny net; (its rows, the play_batch state with the game's records)."""
    from chess_anti_engine.selfplay import play_batch
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs

    starts = tmp_path / "starts.txt"
    starts.write_text(line + "\n")
    cfg = build_configs(CollectSettings(games=1, max_plies=max_plies, short_value_horizons="4,8", **settings),
                        _arch(), starts)
    states: list[Any] = []
    rows, _ = play_batch(
        tiny_model(), device="cpu", rng=np.random.default_rng(5), games=1, target_games=1, fen_dole_queue=[line],
        stockfish=QuietStockfish([0.0, 1.0, 0.0]) if opponent is None else opponent, curriculum_stockfish=opponent,
        game_rng_base=55, doled_game_indices=[index], forced_prefixes=forced, on_state_ready=states.append, **cfg)
    return rows, states[0]


def _legal_counts(state: Any) -> tuple[int, list[int], chess.Board]:
    """(first ply, number of legal moves at every ply, final board) of slot 0's game, by python-chess."""
    from chess_anti_engine.moves import index_to_move

    board = state.starting_boards[0].copy()
    first, counts = board.ply(), []
    for action in state.move_idx_history[0]:
        counts.append(board.legal_moves.count())
        board.push(index_to_move(int(action), board))
    return first, counts, board


def _values_by_hand(state: Any, first: int, counts: list[int], outcome_white: int) -> list[Any]:
    """Every ply's value in its own mover's point of view: the record's search value, or, at a ply without a record
    and with one legal move, the value of the position that move leads to (the outcome after the last ply); None
    where neither is known."""
    search = {int(r.ply_index): np.asarray(r.search_wdl_est, dtype=np.float64) for r in state.samples_per_game[0]
              if not r.is_sf_outcome_only}
    values: list[Any] = [None] * (len(counts) + 1)
    end = np.zeros(3)
    end[outcome_white if (first + len(counts)) % 2 == 0 else 2 - outcome_white] = 1.0
    values[-1] = end
    for k in range(len(counts) - 1, -1, -1):
        if first + k in search:
            values[k] = search[first + k] / search[first + k].sum()
        elif counts[k] == 1 and values[k + 1] is not None:
            values[k] = values[k + 1][::-1]               # the other side's view of the same position
    return values[:-1]


@pytest.mark.parametrize(("fen", "ucis", "single", "fast", "outcome_white"), [
    # Black's king is shut in; its pawn has one move at plies 41, 43 and 47, and White mates at ply 48.
    ("k7/P6p/1K6/8/8/8/8/5Q2 w - - 0 20", "f1f2 h7h6 f2e2 h6h5 e2d2 h5h4 b6c7 h4h3 c7b6 h3h2 d2d8",
     [41, 43, 47], [40, 45], 0),
    # The game ENDS on a single-reply ply: Black must take the queen, which leaves a dead draw.
    ("6Q1/8/8/8/8/1b5k/8/1K6 w - - 0 30", "b1b2 h3h4 g8g4 h4g4", [61], [], 1)])
def test_every_row_of_a_game_with_single_reply_plies_gets_its_target(
        tmp_path: Path, fen: str, ucis: str, single: list[int], fast: list[int], outcome_white: int) -> None:
    from chess_anti_engine.moves import move_to_index

    board, entries, first = chess.Board(fen), [], chess.Board(fen).ply()
    stream = np.random.default_rng(3).bit_generator.state
    for uci in ucis.split():                              # the move journal of this game; unsearched plies have none
        move = chess.Move.from_uci(uci)
        if board.ply() not in single:
            entries.append({"i": 0, "p": board.ply(), "m": int(move_to_index(move, board)),
                            "f": board.ply() not in fast, "s0": stream, "s1": stream})
        board.push(move)
    rows, state = _one_game(tmp_path, f"{fen} |", forced={0: entries}, sims=128, fast_sims=16, full_prob=0.5, topk=64)
    start, counts, final = _legal_counts(state)
    assert (start, final.fen()) == (first, board.fen())
    assert [first + k for k, n in enumerate(counts) if n == 1] == single
    plies = list(range(first, first + len(counts)))
    assert [int(r.ply_index) for r in state.samples_per_game[0]] == [p for p in plies if p not in single]
    assert [int(s.ply_index) for s in rows] == [p for p in plies if p not in single and p not in fast]
    values = _values_by_hand(state, first, counts, outcome_white)
    assert all(v is not None for v in values)
    for s in rows:
        assert s.short_value_target is not None, s.ply_index
        for slot, h in ((0, 4), (1, 8)):
            np.testing.assert_allclose(s.short_value_target[slot],
                                       _reference(values, int(s.ply_index) - first, h, outcome_white, first), atol=1e-6)
        assert int(s.wdl_target) == (outcome_white if int(s.ply_index) % 2 == 0 else 2 - outcome_white)
    assert state.short_value_coverage[0] == {"gap_ply": None, "gap_cause": None, "single_reply_plies": len(single)}
    if outcome_white == 0:                                # so a value taken from the wrong side would show
        before_mate = values[single[-1] - first]
        assert before_mate[2] - before_mate[0] > 0.5      # Black's only move at 47 walks into the mate


def test_a_ply_the_other_engine_chose_stays_a_gap_and_its_single_replies_do_not(tmp_path: Path) -> None:
    from tests.test_simple_rl_stockfish_mix import _CpuPool

    # The network is White. Stockfish's first move is a choice (h7h6 or h7h5); after it, its pawn has one move.
    rows, state = _one_game(tmp_path, "k7/Pp5p/1P6/8/8/8/3P4/4K3 w - - 0 1 |", index=2, opponent=_CpuPool(),
                            max_plies=6, sims=8, sf_opponent_one_in=2, sf_opponent_nodes=8, sf_opponent_regret=0.03)
    assert not state.selfplay_arr[0]
    first, counts, final = _legal_counts(state)
    assert counts[1] == 2
    assert len(counts) >= 4
    assert counts[3::2] == [1] * len(counts[3::2])
    outcome = {"1-0": 0, "0-1": 2}.get(final.result(), 1)
    values = _values_by_hand(state, first, counts, outcome)
    assert [k for k, v in enumerate(values) if v is None] == [1]
    by_ply = {int(s.ply_index) - first: s.short_value_target for s in rows}
    assert sorted(by_ply) == list(range(0, len(counts), 2))
    assert by_ply.pop(0) is None                          # the row before Stockfish's choice: no average across it
    for k, target in by_ply.items():                      # the rows after it: every later value is known
        assert target is not None
        np.testing.assert_allclose(target[1], _reference(values, k, 8, outcome, first), atol=1e-6)
    assert state.short_value_coverage[0] == {
        "gap_ply": first + 1, "gap_cause": "stockfish_ply", "single_reply_plies": len(counts[3::2])}


def test_a_collect_full_of_single_reply_plies_flags_every_row_and_records_its_coverage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import collect

    # Every Black reply is the only legal move, so before it was valued no row of these games had a target.
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings: QuietStockfish([0.0, 1.0, 0.0]))
    train = tmp_path / "train.jsonl"
    train.write_text("".join(
        json.dumps({"id": f"o{i}", "book": 1, "line": f"k7/Pp5p/1P6/8/8/8/3P4/4K3 w - - 0 1 | {uci} h7h6"}) + "\n"
        for i, uci in enumerate(("d2d3", "d2d4", "e1f1", "e1d1"))))
    checkpoint = save_tiny_checkpoint(tmp_path / "actor.pt")
    runs: dict[str, Path] = {}
    for name in ("", "4,8"):
        runs[name] = tmp_path / f"run_{name or 'off'}"
        settings = collect.CollectSettings(games=4, concurrency=2, max_plies=6, sims=8, book_mix=(1.0,),
                                           short_value_horizons=name)
        collect.collect_generation(gen_dir=runs[name] / "gen_0001" / "collect", generation=1, checkpoint=checkpoint,
                                   train_jsonl=train, settings=settings)
    off, on = _shards(runs[""]), _shards(runs["4,8"])
    assert len(off) == len(on) > 0
    rows = 0
    for (a, _), (b, _) in zip(off, on, strict=True):
        assert set(b) - set(a) == {SHORT_VALUE_FIELD, SHORT_VALUE_FLAG}
        for k, v in a.items():
            np.testing.assert_array_equal(b[k], v, err_msg=k)
        assert b[SHORT_VALUE_FLAG].astype(bool).all()
        rows += int(a["x"].shape[0])
    single = []
    for g in _games(runs["4,8"]):
        board = chess.Board("k7/Pp5p/1P6/8/8/8/3P4/4K3 w - - 0 1")
        line = next(r["line"] for r in map(json.loads, train.read_text().splitlines()) if r["id"] == g["opening_id"])
        for uci in line.split(" | ")[1].split():
            board.push_uci(uci)
        counts = []
        for uci in g["uci"]:
            counts.append(board.legal_moves.count())
            board.push_uci(uci)
        assert counts[1::2] == [1] * len(counts[1::2])
        single.append(counts.count(1))
        assert g["short_value"] == {"gap_ply": None, "gap_cause": None, "single_reply_plies": counts.count(1)}
    assert min(single) >= 1
    stats = {"horizons": [4, 8], "rows": rows, "of_rows": rows, "rows_without_target": 0, "games_with_gap": NO_GAPS,
             "single_reply_plies": sum(single)}
    assert _collect_json(runs["4,8"], "stats.json")["short_value"] == stats
    # the default: no key anywhere, the same games
    assert "short_value" not in _collect_json(runs[""], "stats.json")
    assert _games(runs[""]) == [{k: v for k, v in g.items() if k != "short_value"} for g in _games(runs["4,8"])]
    # The seal counts what each game recorded, by cause, and refuses a game that recorded nothing.
    gen = runs["4,8"] / "gen_0001" / "collect"
    games = _games(runs["4,8"])
    for g, cause in zip(games, ("stockfish_ply", "no_search_record", "stockfish_ply"), strict=False):
        g["short_value"].update(gap_ply=9, gap_cause=cause)
    (gen / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    settings = collect.CollectSettings(games=4, short_value_horizons="4,8")
    recounted = collect.generation_stats(gen, previous=[], generation=1, settings=settings)
    assert recounted["short_value"] == {**stats, "games_with_gap": {**NO_GAPS, "stockfish_ply": 2, "no_search_record": 1}}
    assert games[3]["rows"] > 0
    games[3]["short_value"] = None                        # null is for a game without rows
    for _ in range(2):
        (gen / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
        with pytest.raises(ValueError, match="records no short-term value coverage"):
            collect.generation_stats(gen, previous=[], generation=1, settings=settings)
        games[3].pop("short_value", None)                 # no key at all: refused too


class _StrictQuiet(QuietStockfish):
    """The quiet engine with the strict route's contract attributes; its queries carry the game's history."""

    syzygy_path = "synthetic-full-pair"
    syzygy_50_move_rule = True
    syzygy_probe_limit = 6
    syzygy_ready_after_requests = True

    def search(self, fen: str, **kwargs: Any) -> Any:
        return super().search(fen, nodes=kwargs.get("nodes"))


def _strict_collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, horizons: str, slots: int = 1) -> Path:
    """A strict-route collect (synthetic tables) of one game a slot drawn by the fifty-move rule after two plies,
    then two games undecided at the ply cap, played in this order (seed 1): with one slot it plays all three, with
    two each plays a drawn game and then a capped one. Returns the run directory."""
    from chess_anti_engine.selfplay import state as state_module
    from chess_anti_engine.simple_rl import collect
    from tests.test_selfplay_strict_tb import session

    monkeypatch.setattr(state_module, "StrictSelfplayTablebase", lambda _path: session())
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings: _StrictQuiet([0.0, 1.0, 0.0]))
    lines = ("k7/8/p1p1p1p1/P1P1P1P1/8/8/8/K7 w - - 98 60 |", f"{chess.STARTING_FEN} | e2e4 e7e5",
             f"{chess.STARTING_FEN} | d2d4 d7d5", "k7/8/p1p1p1p1/P1P1P1P1/8/8/8/1K6 w - - 98 60 |")[:slots + 2]
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(lines)))
    run = tmp_path / f"strict_{horizons or 'off'}"
    collect.collect_generation(
        gen_dir=run / "gen_0001" / "collect", generation=1, checkpoint=save_tiny_checkpoint(tmp_path / "actor.pt"),
        train_jsonl=train, settings=collect.CollectSettings(
            games=len(lines), concurrency=slots, max_plies=3, sims=8, book_mix=(1.0,), syzygy="synthetic-full-pair", seed=1,
            short_value_horizons=horizons))
    return run


@pytest.mark.parametrize("slots", [1, 2])
def test_a_game_censored_at_the_ply_cap_has_no_coverage_and_does_not_stop_the_collect(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slots: int) -> None:
    off, on = (_strict_collect(tmp_path, monkeypatch, h, slots) for h in ("", "4,8"))
    games = _games(on)
    # the drawn games first: a capped game must not inherit the record of the game its slot played before it
    assert [g["resolution"] for g in sorted(games, key=lambda g: g["dole_index"])] == [
        *["natural"] * slots, "unresolved", "unresolved"]
    for g in games:
        capped = g["resolution"] == "unresolved"
        assert (g["rows"] == 0) is capped
        assert g["short_value"] == (None if capped else {"gap_ply": None, "gap_cause": None, "single_reply_plies": 0})
    stats = _collect_json(on, "stats.json")
    rows = sum(g["rows"] for g in games)
    assert stats["unresolved_games"] == 2
    assert stats["short_value"] == {"horizons": [4, 8], "rows": rows, "of_rows": rows, "rows_without_target": 0,
                                    "games_with_gap": NO_GAPS, "single_reply_plies": 0}
    assert _games(off) == [{k: v for k, v in g.items() if k != "short_value"} for g in games]


def test_the_two_slot_collect_shows_a_record_kept_by_a_slot_other_than_the_first(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sensitivity of the two-slot case above: a refill that clears the record of slot 0 only leaves the capped
    game of slot 1 with the drawn game's."""
    from chess_anti_engine.selfplay.state import SelfplayState

    refill = SelfplayState.recycle_slot

    def first_slot_only(self: Any, i: int, *args: Any, **kwargs: Any) -> Any:
        kept = self.short_value_coverage.get(i)
        out = refill(self, i, *args, **kwargs)
        if i != 0 and kept is not None:
            self.short_value_coverage[i] = kept
        return out

    monkeypatch.setattr(SelfplayState, "recycle_slot", first_slot_only)
    capped = [g for g in _games(_strict_collect(tmp_path, monkeypatch, "4,8", 2)) if g["resolution"] == "unresolved"]
    assert [g["rows"] for g in capped] == [0, 0]
    assert sorted(g["short_value"] is None for g in capped) == [False, True]


def test_a_game_with_rows_and_no_coverage_record_stops_the_collect(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.selfplay import finalize as finalize_mod

    monkeypatch.setattr(finalize_mod, "_short_value_coverage", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="rows but finalize recorded no short-term value coverage"):
        _strict_collect(tmp_path, monkeypatch, "8")


# ---------------------------------------------------------------------------
# settings: validation, records, compatibility
# ---------------------------------------------------------------------------

def _arch() -> dict[str, Any]:
    return {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}


def test_collect_setting_reaches_the_game_config_and_the_default_records_nothing(tmp_path: Path) -> None:
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.simple_rl.collect import (
        COLLECT_OFF_SETTINGS, CollectSettings, build_configs, recorded_dataclasses, validate_settings,
    )

    off = CollectSettings(games=4)
    assert off.short_value_horizons == ""
    assert "short_value_horizons" not in off.recorded_settings()
    # the equality the supervised phase scripts check against a manifest sealed before the field existed
    assert dataclasses.asdict(off) == {**COLLECT_OFF_SETTINGS, **off.recorded_settings(), "search_heads_only": False}
    assert CollectSettings(**off.recorded_settings()) == off
    cfg = build_configs(off, _arch(), tmp_path / "s.txt")
    assert cfg["game"].short_value_horizons == ""
    assert GameConfig().short_value_horizons == ""
    record = recorded_dataclasses(cfg)
    assert "short_value_horizons" not in record["game"]
    full = {k: dataclasses.asdict(v) for k, v in cfg.items()}
    del full["game"]["short_value_horizons"]
    del full["search"]["gumbel_leaf_cache_entries"]                 # the leaf cache's off value, left out too
    # nothing else is left out but the rule below the root, off (tests/test_simple_rl_collect_interior_rule.py)
    for key in ("gumbel_interior_raw_value", "gumbel_full_tree", "gumbel_c_puct", "gumbel_fpu_reduction"):
        del full["search"][key]
    del full["search"]["gumbel_per_board_rounds"]                  # left out at False the same way
    del full["game"]["sf_labels"]                                  # left out at its legacy True (labels on)
    del full["game"]["drop_unread"]                                # left out at False (tests/test_drop_unread.py)
    assert record == full

    on = CollectSettings(games=4, short_value_horizons="4,8")
    validate_settings(on)
    assert on.recorded_settings()["short_value_horizons"] == "4,8"
    assert CollectSettings(**json.loads(json.dumps(on.recorded_settings()))).short_value_horizons == "4,8"
    cfg_on = build_configs(on, _arch(), tmp_path / "s.txt")
    assert cfg_on["game"].short_value_horizons == "4,8"
    assert recorded_dataclasses(cfg_on)["game"]["short_value_horizons"] == "4,8"
    assert dataclasses.replace(cfg_on["game"], short_value_horizons="") == cfg["game"]   # the only field it moves

    for bad in ("8,4", "5", "8 ", "eight"):
        with pytest.raises(ValueError, match=r"short_value_horizons|not registered"):
            validate_settings(CollectSettings(games=4, short_value_horizons=bad))
    for bad_value in ((8,), [8], 8, None, "8,4", "5", " 8"):
        with pytest.raises(ValueError, match=r"short_value_horizons|not registered"):
            GameConfig(short_value_horizons=cast(Any, bad_value))
    # A config rebuilt from its JSON record equals the record again: scripts/core_finite_collect.py rebuilds
    # GameConfig from a saved dict and compares asdict with the saved copy (a tuple field would differ there).
    for game in (cfg["game"], cfg_on["game"]):
        saved = json.loads(json.dumps(dataclasses.asdict(game)))
        assert dataclasses.asdict(GameConfig(**saved)) == saved
        assert GameConfig(**saved).short_value_horizons == game.short_value_horizons
    with pytest.raises(ValueError, match="sf-opponent-one-in 1"):
        validate_settings(CollectSettings(games=4, short_value_horizons="8", sf_opponent_one_in=1))


def test_train_settings_refuse_what_cannot_be_honoured() -> None:
    _settings(w_short_value=0.5).validate()
    _settings(w_short_value=0.5, short_value_horizon=32).validate()
    with pytest.raises(ValueError, match="w_short_value"):
        _settings(w_short_value=-0.1).validate()
    for horizon in (0, 6, 64, -8):
        with pytest.raises(ValueError, match="short_value_horizon"):
            _settings(w_short_value=0.5, short_value_horizon=horizon).validate()
    with pytest.raises(ValueError, match="would be ignored"):
        _settings(short_value_horizon=16).validate()
    with pytest.raises(ValueError, match="sl_mix_frac"):
        _settings(w_short_value=0.5, sl_mix_frac=0.25, sl_mix_dir="x").validate()
    # the value target is untouched by the two policy-target rewrites the other levers refuse
    _settings(w_short_value=0.5, policy_target_temp=1.5).validate()


def test_off_values_are_left_out_of_every_record_and_the_trainer_gets_the_weight() -> None:
    default = recorded_settings(_settings())
    assert not {"w_short_value", "short_value_horizon"} & set(default)
    assert {LEVER_OFF_SETTINGS["w_short_value"], LEVER_OFF_SETTINGS["short_value_horizon"]} == {0.0, 8}
    assert (TrainSettings().w_short_value, TrainSettings().short_value_horizon) == (0.0, 8)
    assert (KEY_NEUTRAL_DEFAULTS["w_short_value"], KEY_NEUTRAL_DEFAULTS["short_value_horizon"]) == (0.0, 8)
    assert recorded_settings(TrainSettings(**default)) == default           # an older manifest round-trips
    on = _settings(w_short_value=0.25, short_value_horizon=16)
    rec = recorded_settings(on)
    assert (rec["w_short_value"], rec["short_value_horizon"]) == (0.25, 16)
    assert TrainSettings(**rec) == on
    assert "short_value_horizon" not in recorded_settings(_settings(w_short_value=0.25))   # at its default
    off_kw, on_kw = trainer_kwargs(_settings()), trainer_kwargs(on)
    assert off_kw["w_sf_eval"] == 0.0
    assert on_kw["w_sf_eval"] == 0.25
    assert {k: v for k, v in on_kw.items() if k != "w_sf_eval"} == {k: v for k, v in off_kw.items() if k != "w_sf_eval"}


def test_the_reused_head_exists_on_the_net_and_a_model_without_it_is_refused() -> None:
    from chess_anti_engine.model.tiny import TinyNet

    model = cast(Any, tiny_model())
    learn.refuse_missing_aux_heads(model, _settings(w_short_value=0.5))
    assert model.value_sf_eval is not model.value_wdl
    # a (B, 3) output of the full forward, on the value pathway: the same module class as the main value head
    assert type(model.value_sf_eval) is type(model.value_wdl)
    out = model(torch.zeros((2, 175, 8, 8)))
    assert out["sf_eval"].shape == (2, 3)
    norms = learn.aux_head_norms(model, _settings(w_short_value=0.5))
    assert set(norms) == {"value_sf_eval"}
    assert norms["value_sf_eval"]["numel"] == sum(p.numel() for p in model.value_sf_eval.parameters())
    # the value-head step multiplier's tensors are the main value head's only
    scaled = {n for n, _ in learn.value_head_parameters(model)}
    assert scaled
    assert all(n.startswith("value_wdl.") for n in scaled)
    net = TinyNet(175)
    learn.refuse_missing_aux_heads(net, _settings())
    with pytest.raises(ValueError, match="no value_sf_eval head"):
        learn.refuse_missing_aux_heads(net, _settings(w_short_value=0.5))


def test_the_heads_only_collection_path_does_not_compute_the_reused_head() -> None:
    from chess_anti_engine.uci.model_loader import enable_search_heads_only

    model = tiny_model()
    enable_search_heads_only(model, volatility=False)
    out = model(torch.zeros((2, 175, 8, 8)))
    assert "sf_eval" not in out
    assert {"policy_own", "wdl"} <= set(out)


# ---------------------------------------------------------------------------
# numpy: selecting the trained horizon
# ---------------------------------------------------------------------------

def _stored_rows(n: int, seed: int, horizons: tuple[int, ...] = (4, 8)) -> dict[str, np.ndarray]:
    return {"x": np.zeros((n, 1), np.float32), "is_network_turn": np.ones(n, bool), "has_policy": np.ones(n, np.uint8),
            SHORT_VALUE_FIELD: _targets(n, seed, horizons).astype(np.float16), SHORT_VALUE_FLAG: np.ones(n, np.uint8)}


def _ids(*gens: tuple[int, int]) -> np.ndarray:
    return np.concatenate([np.stack([np.full(n, g, np.int64), np.arange(n, dtype=np.int64)], axis=1) for g, n in gens])


def test_the_selected_horizons_slot_is_what_reaches_the_rows() -> None:
    for horizon, slot in ((4, 0), (8, 1)):
        rows = _stored_rows(10, seed=5)
        stored = rows[SHORT_VALUE_FIELD].copy()
        info = select_short_value_target(rows, _ids((1, 10)), horizon)
        assert SHORT_VALUE_FIELD not in rows                       # the per-horizon field never reaches a batch
        assert rows[SHORT_VALUE_BATCH_KEY].shape == (10, 3)
        assert rows[SHORT_VALUE_BATCH_KEY].dtype == np.float32
        np.testing.assert_array_equal(rows[SHORT_VALUE_BATCH_KEY], stored[:, slot].astype(np.float32))
        assert not np.allclose(rows[SHORT_VALUE_BATCH_KEY], stored[:, 1 - slot].astype(np.float32))
        assert (info["horizon"], info["slot"], info["decay"]) == (horizon, slot, 1.0 - 1.0 / horizon)
        assert info["head"] == "value_sf_eval"
        gen = info["generations"]["1"]
        assert (gen["rows_with_target"], gen["rows_without_target"]) == (10, 0)
        want = target_entropy(stored[:, slot].astype(np.float64))
        assert gen["mean_target_entropy"] == pytest.approx(float(want.mean()), rel=1e-6)
        assert sum(gen["mean_target"]) == pytest.approx(1.0, abs=1e-6)


def test_rows_without_the_flag_are_cleared_and_counted_per_generation() -> None:
    rows = _stored_rows(12, seed=6)
    rows[SHORT_VALUE_FLAG][:5] = 0            # generation 1: the parent's rows, collected without the target
    rows[SHORT_VALUE_FIELD][:5] = 0
    rows[SHORT_VALUE_FLAG][7] = 0             # one unflagged row of the newest generation, with a stale value in it
    info = select_short_value_target(rows, _ids((1, 5), (2, 7)), 8)
    assert not rows[SHORT_VALUE_BATCH_KEY][:5].any()
    assert not rows[SHORT_VALUE_BATCH_KEY][7].any()
    assert rows[SHORT_VALUE_FLAG].tolist() == [0] * 5 + [1, 1, 0, 1, 1, 1, 1]
    g1, g2 = info["generations"]["1"], info["generations"]["2"]
    assert (g1["rows_with_target"], g1["rows_without_target"], g1["mean_target_entropy"]) == (0, 5, None)
    assert (g2["rows_with_target"], g2["rows_without_target"]) == (6, 1)
    cover = learn.check_aux_targets(_stored_rows(12, seed=6), _ids((1, 5), (2, 7)), _settings(w_short_value=0.5))
    assert cover is not None
    assert (cover["1"]["short_value_rows"], cover["2"]["short_value_rows"]) == (5, 7)
    assert learn.check_aux_targets(_stored_rows(4, seed=6), _ids((1, 4)), _settings()) is None


def test_rows_that_do_not_carry_the_horizon_are_refused() -> None:
    # collected with horizons 4 and 8: the slot of 16 is empty on every row
    with pytest.raises(ValueError, match=r"do not carry a normalised target for horizon 16 \(9 of them carry none"):
        select_short_value_target(_stored_rows(9, seed=7), _ids((1, 9)), 16)
    with pytest.raises(ValueError, match="not registered"):
        select_short_value_target(_stored_rows(9, seed=7), _ids((1, 9)), 6)
    # the newest generation without a single target: the term would train nothing on the rows just collected
    rows = _stored_rows(8, seed=8)
    rows[SHORT_VALUE_FLAG][4:] = 0
    with pytest.raises(ValueError, match="no row of generation 2, the phase's newest"):
        select_short_value_target(rows, _ids((1, 4), (2, 4)), 8)
    # non-normalised, negative and non-finite targets
    for edit, pattern in ((lambda r: r[SHORT_VALUE_FIELD].__setitem__((2, 1), [0.5, 0.2, 0.2]), "1 rows flagged"),
                          (lambda r: r[SHORT_VALUE_FIELD].__setitem__((2, 1), [1.2, -0.2, 0.0]), "1 rows flagged"),
                          (lambda r: r[SHORT_VALUE_FIELD].__setitem__((2, 1, 0), np.nan), "non-finite"),
                          # ... also on a row that is NOT flagged: 0 * nan would still reach the loss
                          (lambda r: (r[SHORT_VALUE_FLAG].__setitem__(3, 0),
                                      r[SHORT_VALUE_FIELD].__setitem__((3, 0, 0), np.inf)), "non-finite")):
        bad = _stored_rows(6, seed=9)
        edit(bad)
        with pytest.raises(ValueError, match=pattern):
            select_short_value_target(bad, _ids((1, 6)), 8)
    wrong = _stored_rows(6, seed=9)
    wrong[SHORT_VALUE_FIELD] = wrong[SHORT_VALUE_FIELD][:, :2]
    with pytest.raises(ValueError, match="has shape"):
        select_short_value_target(wrong, _ids((1, 6)), 8)
    # the stored field missing altogether (rows collected before the setting): the generic coverage refusal
    old = {k: v for k, v in _stored_rows(6, seed=9).items() if k not in (SHORT_VALUE_FIELD, SHORT_VALUE_FLAG)}
    with pytest.raises(ValueError, match=r"w_short_value 0.5 > 0, but the phase's rows carry no"):
        learn.check_aux_targets(old, _ids((1, 6)), _settings(w_short_value=0.5))


def test_accumulation_refuses_rows_without_the_target() -> None:
    rows = _stored_rows(8, seed=10)
    select_short_value_target(rows, _ids((1, 8)), 8)
    learn.refuse_masked_heads_under_accumulation(rows, _settings(w_short_value=0.5, accum_steps=2))
    rows[SHORT_VALUE_FLAG][3] = 0
    with pytest.raises(ValueError, match="short value"):
        learn.refuse_masked_heads_under_accumulation(rows, _settings(w_short_value=0.5, accum_steps=2))
    learn.refuse_masked_heads_under_accumulation(rows, _settings(accum_steps=2))      # off: not looked at


# ---------------------------------------------------------------------------
# compute_loss: the term, its mask and its row weight
# ---------------------------------------------------------------------------

LOSS_KW: dict[str, Any] = {"w_policy": 1.0, "w_wdl": 0.25, "w_soft": 0.0, "w_future": 0.0, "w_sf_move": 0.0,
                           "w_categorical": 0.0, "w_volatility": 0.0, "w_moves_left": 0.0}


def _loss_run(extra: dict[str, np.ndarray], *, w: float,
              seed: int = 3) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    from chess_anti_engine.replay.dataset import collate_arrays
    from chess_anti_engine.replay.shard import samples_to_arrays
    from chess_anti_engine.train.losses import compute_loss
    from tests.test_simple_rl_learn import _rows

    arrays = samples_to_arrays(_rows(6, marker=0.0, seed=seed)[0])
    batch = collate_arrays({**arrays, **extra}, device="cpu")
    model = tiny_model()
    out = model(batch["x"])
    out["sf_eval"].retain_grad()
    losses = compute_loss(out, batch, **LOSS_KW, w_sf_eval=w)
    losses["total"].backward()
    losses = {k: v.detach() for k, v in losses.items()}
    grad = out["sf_eval"].grad
    return losses, (torch.zeros_like(out["sf_eval"]) if grad is None else grad.detach().clone()), out["sf_eval"].detach()


def test_the_term_trains_the_sf_eval_logits_on_flagged_rows_only_and_leaves_the_other_terms_alone() -> None:
    target = np.random.default_rng(4).dirichlet(np.ones(3), 6).astype(np.float32)
    flag = np.asarray([1, 1, 0, 1, 0, 1], np.float32)
    plain, g_plain, _ = _loss_run({}, w=0.0)
    off, g_off, _ = _loss_run({SHORT_VALUE_BATCH_KEY: target, SHORT_VALUE_FLAG: flag}, w=0.0)
    on, g_on, logits = _loss_run({SHORT_VALUE_BATCH_KEY: target, SHORT_VALUE_FLAG: flag}, w=0.5)
    # weight 0: the term is not in the objective; no gradient reaches the head
    assert torch.equal(off["total"], plain["total"])
    assert not g_plain.any()
    assert not g_off.any()
    # weight on: d total / d logits = w * (softmax - target) / flagged rows, and exactly zero on unflagged rows
    want = 0.5 * (torch.softmax(logits, dim=-1) - torch.from_numpy(target)) * torch.from_numpy(flag)[:, None] / 4.0
    torch.testing.assert_close(g_on, want, rtol=1e-5, atol=1e-8)
    assert not g_on[[2, 4]].any()
    assert bool(g_on[[0, 1, 3, 5]].abs().sum(dim=1).gt(0).all())
    # the main value term, the policy term and every other reported term are bit-identical to the plain batch
    for key in ("wdl_ce", "blended_wdl_ce", "policy_ce", "wdl_onehot_ce", "soft_policy_ce", "moves_left"):
        assert torch.equal(on[key], plain[key]), key
    ce = -(torch.from_numpy(target) * torch.log_softmax(logits, dim=-1)).sum(dim=1)
    assert float(on["sf_eval_ce"]) == pytest.approx(float((ce * torch.from_numpy(flag)).sum() / 4.0), rel=1e-5)
    assert float(on["total"]) == pytest.approx(float(plain["total"]) + 0.5 * float(on["sf_eval_ce"]), rel=1e-6)
    assert float(plain["sf_eval_ce"]) == 0.0
    # a target on an unflagged row is never read: changing it changes nothing
    changed = target.copy()
    changed[[2, 4]] = [0.0, 0.0, 1.0]
    other, g_other, _ = _loss_run({SHORT_VALUE_BATCH_KEY: changed, SHORT_VALUE_FLAG: flag}, w=0.5)
    assert torch.equal(other["sf_eval_ce"], on["sf_eval_ce"])
    assert torch.equal(g_other, g_on)


def test_the_per_row_value_weight_multiplies_the_term_and_the_network_turn_mask_applies() -> None:
    target = np.random.default_rng(5).dirichlet(np.ones(3), 6).astype(np.float32)
    flag = np.ones(6, np.float32)
    weight = np.asarray([0.25, 0.5, 1.0, 1.25, 1.5, 2.5], np.float32)       # batch mean 7/6, not 1
    base = {SHORT_VALUE_BATCH_KEY: target, SHORT_VALUE_FLAG: flag}
    _, g_plain, _ = _loss_run(base, w=1.0)
    _, g_ones, _ = _loss_run({**base, "value_row_weight": np.ones(6, np.float32)}, w=1.0)
    weighted, g_w, _ = _loss_run({**base, "value_row_weight": weight}, w=1.0)
    assert torch.equal(g_ones, g_plain)
    torch.testing.assert_close(g_w, g_plain * torch.from_numpy(weight)[:, None], rtol=1e-5, atol=1e-9)
    assert float(weighted["sf_eval_ce"]) > 0
    turn = np.asarray([1, 1, 1, 0, 1, 1], bool)
    _, g_turn, logits = _loss_run({**base, "is_network_turn": turn}, w=1.0)
    assert not g_turn[3].any()
    want = (torch.softmax(logits, dim=-1) - torch.from_numpy(target)) * torch.from_numpy(turn.astype(np.float32))[:, None] / 5.0
    torch.testing.assert_close(g_turn, want, rtol=1e-5, atol=1e-8)


def test_compute_loss_refuses_a_target_it_cannot_train() -> None:
    from chess_anti_engine.replay.dataset import collate_arrays
    from chess_anti_engine.replay.shard import samples_to_arrays
    from chess_anti_engine.train.losses import compute_loss
    from tests.test_simple_rl_learn import _rows

    arrays = samples_to_arrays(_rows(6, marker=0.0, seed=3)[0])
    target = np.random.default_rng(4).dirichlet(np.ones(3), 6).astype(np.float32)
    model = tiny_model()

    def run(extra: dict[str, np.ndarray], drop_head: bool = False, drop_flag: bool = False, **kw: Any) -> None:
        batch = collate_arrays({**arrays, **extra}, device="cpu")
        if drop_flag:
            del batch[SHORT_VALUE_FLAG]
        out = model(batch["x"])
        if drop_head:
            del out["sf_eval"]
        compute_loss(out, batch, **LOSS_KW, w_sf_eval=0.5, **kw)

    # Rows built in memory carry a zero flag for every optional field; it does not reach a batch without the target.
    assert SHORT_VALUE_FLAG in arrays
    assert not arrays[SHORT_VALUE_FLAG].any()
    assert not {SHORT_VALUE_FLAG, SHORT_VALUE_FIELD, SHORT_VALUE_BATCH_KEY} & set(collate_arrays(arrays, device="cpu"))
    good = {SHORT_VALUE_BATCH_KEY: target, SHORT_VALUE_FLAG: np.ones(6, np.float32)}
    assert {SHORT_VALUE_FLAG, SHORT_VALUE_BATCH_KEY} <= set(collate_arrays({**arrays, **good}, device="cpu"))
    run(good)
    with pytest.raises(ValueError, match="without its row flag"):
        run(good, drop_flag=True)
    with pytest.raises(ValueError, match="no sf_eval output"):
        run(good, drop_head=True)
    with pytest.raises(ValueError, match=r"must be \(B, 3\)"):       # the stored per-horizon field, unselected
        run({**good, SHORT_VALUE_BATCH_KEY: np.repeat(target[:, None, :], H, axis=1)})
    with pytest.raises(ValueError, match="both short_value_t and sf_wdl"):
        run({**good, "sf_wdl": target, "has_sf_wdl": np.ones(6, np.uint8)})
    with pytest.raises(ValueError, match="report_exact_masked_sums"):
        run(good, report_exact_masked_sums=True)


# ---------------------------------------------------------------------------
# the loop, on rows a real collect wrote
# ---------------------------------------------------------------------------

# Playout cap: fast plies are played and store no row. The Q scale is named because the hold-out follows the games
# played: the four games this seed plays at 2.0 are all held out, which leaves nothing to train on.
CAP = ("--full-prob", "0.5", "--fast-sims", "4", "--q-spread-floor", "1e-8")


@pytest.fixture(scope="module")
def collected(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Two driver runs of one generation on the tiny net, same seed and flags: ``off`` at the defaults, ``on`` with
    ``--short-value-horizons 4,8`` (its finalize calls of the builder recorded). Arms retrain copies of them."""
    from chess_anti_engine.selfplay import finalize as finalize_mod
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    root = tmp_path_factory.mktemp("short_value")
    calls: list[tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]] = []
    real = finalize_mod.short_value_targets

    def spy(**kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        out = real(**kwargs)
        calls.append((kwargs, out))
        return out

    out: dict[str, Any] = {"root": root, "calls": calls}
    with pytest.MonkeyPatch.context() as mp:
        openings, model_config = _setup(root, mp)
        mp.setattr(finalize_mod, "short_value_targets", spy)
        for name, extra in (("off", ()), ("on", ("--short-value-horizons", "4,8"))):
            run = root / name
            argv = _argv(run, openings, model_config, *CAP, *extra)
            assert simple_rl_loop.main(argv) == 0
            out[name] = run
            out[f"{name}_argv"] = argv
            if name == "off":
                assert not calls                 # the default never reaches the builder
    return out


def _shards(run: Path) -> list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]:
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta

    out = []
    for shard in generation_shards(run / "gen_0001" / "collect"):
        arrays, _ = load_shard_arrays(shard, lazy=False, validate=True)
        out.append(({k: np.asarray(v) for k, v in arrays.items()}, shard_row_meta(shard)))
    return out


def _collect_json(run: Path, name: str) -> dict[str, Any]:
    return json.loads((run / "gen_0001" / "collect" / name).read_text())


NO_GAPS = {"stockfish_ply": 0, "two_search_records": 0, "no_search_record": 0}


def _games(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines()]


def test_the_default_collect_writes_no_field_and_the_setting_changes_nothing_else(collected: dict[str, Any]) -> None:
    off, on = _shards(collected["off"]), _shards(collected["on"])
    assert len(off) == len(on) > 0
    rows = 0
    for (a, meta_a), (b, meta_b) in zip(off, on, strict=True):
        assert SHORT_VALUE_FIELD not in a
        assert SHORT_VALUE_FLAG not in a
        # the same games, the same rows: every array the default collect wrote is in the other, equal
        assert set(b) - set(a) == {SHORT_VALUE_FIELD, SHORT_VALUE_FLAG}
        for k, v in a.items():
            np.testing.assert_array_equal(b[k], v, err_msg=k)
        for k, v in meta_a.items():
            np.testing.assert_array_equal(meta_b[k], v, err_msg=k)
        rows += int(a["x"].shape[0])
    assert rows > 16
    off_manifest, on_manifest = _collect_json(collected["off"], "manifest.json"), _collect_json(collected["on"], "manifest.json")
    assert "short_value_horizons" not in off_manifest["config"]["settings"]
    assert "short_value_horizons" not in off_manifest["config"]["dataclasses"]["game"]
    assert "short_value" not in _collect_json(collected["off"], "stats.json")
    assert on_manifest["config"]["settings"]["short_value_horizons"] == "4,8"
    assert on_manifest["config"]["dataclasses"]["game"]["short_value_horizons"] == "4,8"
    # ... and nothing else in the recorded settings or the game config moved
    on_manifest["config"]["settings"].pop("short_value_horizons")
    on_manifest["config"]["dataclasses"]["game"].pop("short_value_horizons")
    assert on_manifest["config"]["settings"] == off_manifest["config"]["settings"]
    assert on_manifest["config"]["dataclasses"]["game"] == off_manifest["config"]["dataclasses"]["game"]
    assert on_manifest["config"]["arch"] == off_manifest["config"]["arch"]
    assert _collect_json(collected["on"], "stats.json")["short_value"] == {
        "horizons": [4, 8], "rows": rows, "of_rows": rows, "rows_without_target": 0, "games_with_gap": NO_GAPS,
        "single_reply_plies": 0}
    # games.jsonl: the same lines but for the game's coverage, which the default collect does not write
    off_games, on_games = _games(collected["off"]), _games(collected["on"])
    assert all("short_value" not in g for g in off_games)
    assert [g.pop("short_value") for g in on_games] == [
        {"gap_ply": None, "gap_cause": None, "single_reply_plies": 0}] * len(on_games)
    assert on_games == off_games


def test_the_collect_stores_what_finalize_built_from_every_searched_ply(collected: dict[str, Any]) -> None:
    calls = collected["calls"]
    assert calls
    records = 0
    for kwargs, (targets, has) in calls:
        assert tuple(kwargs["horizons"]) == (4, 8)
        ply = [int(p) for p in kwargs["ply_index"]]
        assert ply == list(range(ply[0], ply[0] + len(ply)))          # self-play: one record a ply, no gap
        assert int(kwargs["end_ply"]) == ply[-1] + 1
        assert [bool(w) for w in kwargs["pov_white"]] == [p % 2 == 0 for p in ply]
        assert all(kwargs["usable"])
        assert has.all()
        values = np.asarray(kwargs["search_wdl"], dtype=np.float64)
        values = [tuple(v / v.sum()) for v in values]
        for t in (0, len(ply) // 2, len(ply) - 1):                    # the definition, on what finalize passed in
            for slot, h in ((0, 4), (1, 8)):
                np.testing.assert_allclose(targets[t, slot], _reference(values, t, h, int(kwargs["outcome_white"]), ply[0]),
                                           atol=1e-9)
        records += len(ply)
    # Every stored row carries the target finalize computed for its (game, ply); fast plies store no row.
    stored_rows = 0
    for arrays, meta in _shards(collected["on"]):
        flag = arrays[SHORT_VALUE_FLAG].astype(bool)
        assert flag.all()
        field = arrays[SHORT_VALUE_FIELD].astype(np.float64)
        assert arrays[SHORT_VALUE_FIELD].dtype == np.float16
        np.testing.assert_allclose(field[:, :2].sum(axis=2), 1.0, atol=2e-3)
        assert not field[:, 2:].any()
        for game in np.unique(meta["game_id"]):
            sel = meta["game_id"] == game
            plies = meta["ply_index"][sel].astype(int)
            matches = [
                targets for kwargs, (targets, _has) in calls
                if int(kwargs["ply_index"][0]) <= plies.min() and plies.max() < int(kwargs["end_ply"])
                and np.allclose(targets[plies - int(kwargs["ply_index"][0])], field[sel], atol=1e-3)]
            assert matches, f"game {int(game)}: no finalize call produced its stored targets"
        # the row's own outcome label agrees with where the long-horizon weight of a late row goes
        stored_rows += int(flag.sum())
    assert 0 < stored_rows < records                                    # rows for full plies only


def _arm(collected: dict[str, Any], tmp_path: Path, source: str = "on", name: str = "arm") -> Path:
    run = tmp_path / name
    shutil.copytree(collected[source], run)
    return run


class _Kill(BaseException):
    """A scripted kill no ``except Exception`` in the training path can swallow."""


def _spy(monkeypatch: pytest.MonkeyPatch, *, fail_at: int | None = None) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Every training-step ``compute_loss`` call: (batch, kwargs, returned losses)."""
    from chess_anti_engine.train import trainer as trainer_mod

    seen: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    real = trainer_mod.compute_loss

    def spy(*args: Any, **kwargs: Any) -> Any:
        batch = kwargs["batch"] if "batch" in kwargs else next(a for a in args if isinstance(a, dict) and "wdl_t" in a)
        if fail_at is not None and len(seen) == fail_at:
            raise _Kill
        out = real(*args, **kwargs)
        seen.append((dict(batch), dict(kwargs), {k: v.detach().clone() for k, v in out.items()}))
        return out

    monkeypatch.setattr(trainer_mod, "compute_loss", spy)
    return seen


def _train(run: Path, **kw: Any) -> dict[str, Any]:
    return train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                            prev_trainer_checkpoint=None, settings=_settings(**kw))


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def _head_moved(run: Path, head: str) -> bool:
    before, after = _weights(run / "gen_0000" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    keys = [k for k in before if k.startswith(f"{head}.") or f".{head}." in k]
    assert keys, f"no {head} parameters in the checkpoint"
    return any(not torch.equal(before[k], after[k]) for k in keys)


def _manifest(run: Path) -> dict[str, Any]:
    return json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())


def _sorted_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a[np.lexsort(a.T[::-1])]


def test_the_default_phase_loads_nothing_new_and_is_bit_identical_with_or_without_the_stored_field(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _arm(collected, tmp_path, "off", "plain")
    plain_summary = _train(plain)
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)                    # rows that DO store the target, trained at the defaults
    summary = _train(run)
    assert seen
    for batch, kwargs, _ in seen:
        assert not {SHORT_VALUE_BATCH_KEY, SHORT_VALUE_FLAG, SHORT_VALUE_FIELD} & set(batch)
        assert kwargs["w_sf_eval"] == 0.0
    assert not _head_moved(run, "value_sf_eval")
    assert "aux_targets" not in summary
    assert set(summary["losses"]) <= {"loss", "policy_loss", "wdl_loss", "blended_wdl_loss"}
    assert not {"w_short_value", "short_value_horizon"} & set(_manifest(run)["config"]["settings"])
    a, b = _weights(plain / "gen_0001" / "train" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert summary["losses"] == plain_summary["losses"]


@pytest.mark.parametrize(("horizon", "slot"), [(8, 1), (4, 0)])
def test_the_weight_trains_the_reused_head_on_the_selected_horizon(
        collected: dict[str, Any], tmp_path: Path, horizon: int, slot: int) -> None:
    base = _arm(collected, tmp_path, "on", "base")
    with pytest.MonkeyPatch.context() as mp:
        base_seen = _spy(mp)
        base_summary = _train(base)
    with pytest.MonkeyPatch.context() as mp:
        seen = _spy(mp)
        run = _arm(collected, tmp_path)
        summary = _train(run, w_short_value=0.5, short_value_horizon=horizon)
    assert len(seen) == len(base_seen) > 3
    # the loss was called with the weight, and every batch carried the (B, 3) target of the selected horizon
    for batch, kwargs, _ in seen:
        assert kwargs["w_sf_eval"] == 0.5
        assert batch[SHORT_VALUE_BATCH_KEY].shape == (int(batch["x"].shape[0]), 3)
        assert bool((batch[SHORT_VALUE_FLAG] == 1).all())
        assert SHORT_VALUE_FIELD not in batch
        assert "sf_wdl" not in batch
    rows = load_window(run, 1, _settings(w_short_value=0.5, short_value_horizon=horizon))[0]
    stored = np.asarray(rows[SHORT_VALUE_FIELD], dtype=np.float32)
    got = torch.cat([b[SHORT_VALUE_BATCH_KEY] for b, _, _ in seen]).numpy()
    assert got.shape[0] == stored.shape[0] > 16
    np.testing.assert_array_equal(_sorted_rows(got), _sorted_rows(stored[:, slot]))       # each row once, its slot
    assert not np.allclose(_sorted_rows(got), _sorted_rows(stored[:, 1 - slot]), atol=1e-3)
    # First step, same weights, same batch: the main value term and the policy term are bit-identical; the
    # objective differs by exactly w * the new term.
    first, base_first = seen[0][2], base_seen[0][2]
    assert torch.equal(seen[0][0]["x"], base_seen[0][0]["x"])
    for key in ("wdl_ce", "blended_wdl_ce", "policy_ce"):
        assert torch.equal(first[key], base_first[key]), key
    assert float(first["sf_eval_ce"]) > 0
    assert float(base_first["sf_eval_ce"]) == 0.0
    assert float(first["total"]) == pytest.approx(float(base_first["total"]) + 0.5 * float(first["sf_eval_ce"]), rel=1e-6)
    # the head moved; the main value head still trains; no other auxiliary head was touched
    assert _head_moved(run, "value_sf_eval")
    assert not _head_moved(base, "value_sf_eval")
    assert _head_moved(run, "value_wdl")
    for head in ("policy_soft", "policy_future", "moves_left"):
        assert not _head_moved(run, head), head
    # the trunk got the term's gradient: the trained net differs from the default phase's outside the head too
    a, b = _weights(base / "gen_0001" / "train" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
    assert any(not torch.equal(a[k], b[k]) for k in a if "value_sf_eval" not in k)
    # the record
    assert summary["losses"]["sf_eval_loss"] > 0
    assert "sf_eval_loss" not in base_summary["losses"]
    rec = summary["aux_targets"]
    assert rec["realised_weights"] == {"w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0, "w_short_value": 0.5}
    assert rec["losses"] == {"sf_eval_loss": summary["losses"]["sf_eval_loss"]}
    assert rec["rows"]["1"]["short_value_rows"] == stored.shape[0]
    assert set(rec["head_param_l2_start"]) == {"value_sf_eval"}
    assert rec["head_param_l2_end"]["value_sf_eval"]["l2"] != rec["head_param_l2_start"]["value_sf_eval"]["l2"]
    sv = rec["short_value"]
    assert (sv["horizon"], sv["slot"], sv["decay"], sv["head"]) == (horizon, slot, 1.0 - 1.0 / horizon, "value_sf_eval")
    gen = sv["generations"]["1"]
    assert (gen["rows_with_target"], gen["rows_without_target"]) == (stored.shape[0], 0)
    assert gen["mean_target_entropy"] == pytest.approx(
        float(target_entropy(stored[:, slot].astype(np.float64)).mean()), rel=1e-5)
    probe = sv["loss_on_first_batch"]
    assert probe["before"]["rows"] == probe["after"]["rows"] == int(seen[0][0]["x"].shape[0])
    # the same batch as the first update, before any update: the first step's own term
    assert probe["before"]["loss"] == pytest.approx(float(first["sf_eval_ce"]), rel=1e-4)
    assert probe["after"]["loss"] < probe["before"]["loss"]
    assert sv["value_row_weight_applied"] is False
    assert sv["value_head_lr_mult_scales_head"] is False
    settings = _manifest(run)["config"]["settings"]
    assert settings["w_short_value"] == 0.5
    assert settings.get("short_value_horizon", 8) == horizon
    assert _manifest(run)["summary"]["aux_targets"]["short_value"]["generations"] == sv["generations"]


def test_rows_that_never_stored_the_target_or_the_horizon_are_refused(collected: dict[str, Any], tmp_path: Path) -> None:
    old = _arm(collected, tmp_path, "off", "old")
    with pytest.raises(ValueError, match=r"w_short_value 0.5 > 0, but the phase's rows carry no"):
        _train(old, w_short_value=0.5)
    run = _arm(collected, tmp_path)
    with pytest.raises(ValueError, match="do not carry a normalised target for horizon 16"):
        _train(run, w_short_value=0.5, short_value_horizon=16)


def test_a_window_of_generations_with_and_without_the_target_skips_and_counts_the_old_rows(
        collected: dict[str, Any]) -> None:
    """The first phase of an arm forked from a line that stored no target: the window loader zero-fills the field
    for the older generation's shards, and its rows are counted as untargeted instead of trained or refused."""
    from chess_anti_engine.simple_rl.collect import gather_rows, generation_shards

    off = generation_shards(collected["off"] / "gen_0001" / "collect")
    on = generation_shards(collected["on"] / "gen_0001" / "collect")
    n_off = sum(int(a["x"].shape[0]) for a, _ in _shards(collected["off"]))
    n_on = sum(int(a["x"].shape[0]) for a, _ in _shards(collected["on"]))
    keys = (*learn.TRAIN_KEYS, SHORT_VALUE_FIELD, SHORT_VALUE_FLAG)
    settings = _settings(w_short_value=0.5)
    rows = gather_rows([[(s, None) for s in (*off, *on)]], keys=keys)[0]
    ids = _ids((1, n_off), (2, n_on))
    assert rows[SHORT_VALUE_FIELD].shape == (n_off + n_on, H, 3)
    cover = learn.check_aux_targets(rows, ids, settings)
    assert cover is not None
    assert (cover["1"]["short_value_rows"], cover["2"]["short_value_rows"]) == (0, n_on)
    info = select_short_value_target(rows, ids, 8)
    old, new = info["generations"]["1"], info["generations"]["2"]
    assert (old["rows_with_target"], old["rows_without_target"], old["mean_target_entropy"]) == (0, n_off, None)
    assert (new["rows_with_target"], new["rows_without_target"]) == (n_on, 0)
    assert not rows[SHORT_VALUE_BATCH_KEY][:n_off].any()
    assert not rows[SHORT_VALUE_FLAG][:n_off].any()
    np.testing.assert_allclose(rows[SHORT_VALUE_BATCH_KEY][n_off:].sum(axis=1), 1.0, atol=5e-3)
    # the other way round (the newest generation stores none): the term would train nothing new
    rows = gather_rows([[(s, None) for s in (*on, *off)]], keys=keys)[0]
    with pytest.raises(ValueError, match="no row of generation 2, the phase's newest"):
        select_short_value_target(rows, _ids((1, n_on), (2, n_off)), 8)


def test_the_value_weighting_reaches_the_term_and_the_value_head_multiplier_does_not_cover_the_head(
        collected: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    run = _arm(collected, tmp_path)
    summary = _train(run, w_short_value=0.5, value_game_weighting="sqrt", value_head_lr_mult=0.5)
    assert seen
    assert all("value_row_weight" in batch for batch, _, _ in seen)
    weights = torch.cat([b["value_row_weight"] for b, _, _ in seen]).numpy()
    assert weights.min() < 1.0 < weights.max()
    sv = summary["aux_targets"]["short_value"]
    assert sv["value_row_weight_applied"] is True
    assert sv["value_head_lr_mult_scales_head"] is False
    lr = summary["value_head_lr"]
    assert lr["applied"] is True
    assert lr["scaled_tensors"]
    assert all(name.startswith("value_wdl.") for name in lr["scaled_tensors"])
    assert _head_moved(run, "value_sf_eval")


HELDOUT_KEYS = {"rows", "policy_rows", "policy_ce", "policy_entropy", "value_nll"}
HELDOUT_SHORT_VALUE_KEYS = {"short_value_rows", "short_value_ce", "short_value_target_entropy"}


def _hand_ce_and_entropy(model: Any, x: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Mean soft-label CE of the model's sf_eval logits to ``target`` and the target's mean entropy, in float64."""
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(x)).float())["sf_eval"].double()
    logp = torch.log_softmax(logits, dim=-1).numpy()
    t = target.astype(np.float64)
    t = t / t.sum(axis=1, keepdims=True)
    ce = -(t * logp).sum(axis=1)
    ent = -np.where(t > 0, t * np.log(np.where(t > 0, t, 1.0)), 0.0).sum(axis=1)
    return float(ce.mean()), float(ent.mean())


def test_the_heldout_reading_is_the_heads_cross_entropy_on_flagged_network_rows_by_hand() -> None:
    from chess_anti_engine.replay.shard import samples_to_arrays
    from chess_anti_engine.simple_rl.learn import heldout_metrics, select_heldout_short_value_target
    from tests.test_simple_rl_learn import _rows

    plain = {k: v for k, v in samples_to_arrays(_rows(6, marker=0.0, seed=3)[0]).items()
             if not k.startswith("_") and k not in (SHORT_VALUE_FLAG, SHORT_VALUE_FIELD)}
    model = tiny_model(seed=1)
    off = heldout_metrics(model, plain, "cpu")
    assert set(off) == HELDOUT_KEYS                          # the lever off: the reading it always was

    stored = _targets(6, seed=12).astype(np.float16)
    flag = np.asarray([1, 1, 0, 1, 0, 1], np.uint8)
    turn = np.asarray([1, 1, 1, 0, 1, 1], bool)              # row 3 carries a target but is not a network turn
    used = [0, 1, 5]

    def rows_for(horizon: int, field: np.ndarray = stored) -> dict[str, np.ndarray]:
        rows = {**plain, "is_network_turn": turn.copy(), SHORT_VALUE_FIELD: field.copy(), SHORT_VALUE_FLAG: flag.copy()}
        select_heldout_short_value_target(rows, horizon)
        assert SHORT_VALUE_FIELD not in rows
        return rows

    for horizon, slot in ((8, 1), (4, 0)):
        got = heldout_metrics(model, rows_for(horizon), "cpu")
        assert set(got) == HELDOUT_KEYS | HELDOUT_SHORT_VALUE_KEYS
        assert {k: got[k] for k in HELDOUT_KEYS} == off      # the policy / value reading is untouched, bit for bit
        ce, ent = _hand_ce_and_entropy(model, plain["x"][used], stored[used, slot])
        assert got["short_value_rows"] == 3
        assert got["short_value_ce"] == pytest.approx(ce, rel=1e-6)
        assert got["short_value_target_entropy"] == pytest.approx(ent, rel=1e-6)
        assert got["short_value_ce"] > got["short_value_target_entropy"] > 0      # CE = entropy + KL
    eight, four = heldout_metrics(model, rows_for(8), "cpu"), heldout_metrics(model, rows_for(4), "cpu")
    assert eight["short_value_ce"] != four["short_value_ce"]
    # Rows that do not count are never read: another value on them changes nothing; on a counted row it does.
    other = stored.copy()
    other[[2, 3, 4], 1] = [0.0, 0.0, 1.0]
    assert heldout_metrics(model, rows_for(8, other), "cpu") == eight
    other[5, 1] = [0.0, 0.0, 1.0]
    assert heldout_metrics(model, rows_for(8, other), "cpu")["short_value_ce"] != eight["short_value_ce"]
    # No held-out row with the target, and no held-out row at all: a count of 0, never a number.
    none = {**plain, SHORT_VALUE_FIELD: stored.copy(), SHORT_VALUE_FLAG: np.zeros(6, np.uint8)}
    select_heldout_short_value_target(none, 8)
    got = heldout_metrics(model, none, "cpu")
    assert (got["short_value_rows"], got["short_value_ce"], got["short_value_target_entropy"]) == (0, None, None)
    empty = {k: v[:0] for k, v in plain.items()}
    select_heldout_short_value_target(empty, 8)
    assert heldout_metrics(model, empty, "cpu") == {"rows": 0, "short_value_rows": 0, "short_value_ce": None,
                                                    "short_value_target_entropy": None}
    # a flagged held-out row without the horizon is refused like a training row
    with pytest.raises(ValueError, match="held-out rows flagged"):
        rows_for(16)


def test_the_phase_reads_the_term_on_the_heldout_rows_only_with_the_lever_on(
        collected: dict[str, Any], tmp_path: Path) -> None:
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    kw: dict[str, Any] = {"holdout_frac": 0.5, "weight_average": "ema"}
    plain = _arm(collected, tmp_path, "on", "plain")
    plain_summary = _train(plain, **kw)
    for reading in (plain_summary["heldout_before"], plain_summary["heldout_after"],
                    plain_summary["weight_average"]["heldout_average"]):
        assert set(reading) == HELDOUT_KEYS
    run = _arm(collected, tmp_path)
    summary = _train(run, w_short_value=0.5, **kw)
    on = _settings(w_short_value=0.5, **kw)
    train, holdout, _gens, _row_ids = load_window(run, 1, on)
    n_held, n_train = int(holdout["x"].shape[0]), int(train["x"].shape[0])
    assert n_held > 4
    assert n_train > 4
    assert n_held != n_train                                  # so a reading of the training rows shows in the count
    assert summary["holdout_rows"] == n_held
    before, after = summary["heldout_before"], summary["heldout_after"]
    average = summary["weight_average"]["heldout_average"]
    for reading in (before, after, average):
        assert set(reading) == HELDOUT_KEYS | HELDOUT_SHORT_VALUE_KEYS
        assert reading["short_value_rows"] == n_held          # every row of this collect carries the target
        assert reading["short_value_ce"] > reading["short_value_target_entropy"] > 0
    # the policy / value reading before any update is the default phase's, bit for bit
    assert {k: before[k] for k in HELDOUT_KEYS} == plain_summary["heldout_before"]
    # The reading before the first update, by hand: the initial weights on the HELD-OUT rows' stored targets.
    stored = np.asarray(holdout[SHORT_VALUE_FIELD], dtype=np.float32)[:, 1]
    initial = load_model_from_checkpoint(run / "gen_0000" / "model.pt", device="cpu")
    ce, ent = _hand_ce_and_entropy(initial, np.asarray(holdout["x"], dtype=np.float32), stored)
    assert before["short_value_ce"] == pytest.approx(ce, rel=1e-5)
    assert before["short_value_target_entropy"] == pytest.approx(ent, rel=1e-6)
    assert after["short_value_target_entropy"] == before["short_value_target_entropy"]   # the same rows
    assert after["short_value_ce"] != before["short_value_ce"]                           # another model
    # ... and it is not the same number on the training rows
    train_ce, _ = _hand_ce_and_entropy(initial, np.asarray(train["x"], dtype=np.float32),
                                       np.asarray(train[SHORT_VALUE_FIELD], dtype=np.float32)[:, 1])
    assert abs(train_ce - ce) > 1e-6
    assert _manifest(run)["summary"]["heldout_after"]["short_value_rows"] == n_held


def test_the_gradient_probe_reports_the_new_term(collected: dict[str, Any], tmp_path: Path) -> None:
    run = _arm(collected, tmp_path)
    summary = _train(run, w_short_value=0.5, trunk_grad_probe=True)
    for when in ("before", "after"):
        probe = summary["trunk_grad_probe"][when]
        assert set(probe["terms"]) == {"policy", "wdl", "short_value"}
        assert probe["terms"]["short_value"]["weight"] == 0.5
        assert probe["terms"]["short_value"]["grad_norm"] > 0
        assert sum(t["share"] for t in probe["terms"].values()) == pytest.approx(1.0)
    plain = _arm(collected, tmp_path, "on", "plain")
    assert set(_train(plain, trunk_grad_probe=True)["trunk_grad_probe"]["before"]["terms"]) == {"policy", "wdl"}


def test_a_resume_under_the_same_settings_continues_and_under_another_value_restarts(
        collected: dict[str, Any], tmp_path: Path) -> None:
    kw: dict[str, Any] = {"w_short_value": 0.5, "snapshot_updates": (2,)}
    whole = _arm(collected, tmp_path, "on", "whole")
    with pytest.MonkeyPatch.context() as mp:
        full = _spy(mp)
        _train(whole, **kw)
    assert len(full) > 4
    killed = _arm(collected, tmp_path, "on", "killed")
    with pytest.MonkeyPatch.context() as mp:
        _spy(mp, fail_at=3)                       # killed in the update after the snapshot at 2
        with pytest.raises(_Kill):
            _train(killed, **kw)
    assert not (killed / "gen_0001" / "train" / "manifest.json").exists()
    changes: list[tuple[str, dict[str, Any], int | None]] = [
        ("same", {}, 2),                          # control: the snapshot IS resumable under the same settings
        ("weight", {"w_short_value": 0.25}, None),
        ("horizon", {"short_value_horizon": 4}, None),
        ("off", {"w_short_value": 0.0}, None)]
    for name, change, want in changes:
        run = tmp_path / name
        shutil.copytree(killed, run)
        with pytest.MonkeyPatch.context() as mp:
            seen = _spy(mp)
            summary = _train(run, **{**kw, **change})
        assert summary["resumed_from_snapshot"] == want, name
        if want is not None:
            assert len(seen) == len(full) - want
            for (got, _, _), (ref, _, _) in zip(seen, full[want:], strict=True):
                assert torch.equal(got[SHORT_VALUE_BATCH_KEY], ref[SHORT_VALUE_BATCH_KEY])
            a, b = _weights(whole / "gen_0001" / "train" / "model.pt"), _weights(run / "gen_0001" / "train" / "model.pt")
            assert all(torch.equal(a[k], b[k]) for k in a)
        else:                                     # every update of the phase ran again, from update 0
            assert len(seen) == len(full), name


def test_driver_flags_reach_both_settings_and_are_pinned(collected: dict[str, Any], tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    run = _arm(collected, tmp_path)
    argv = [str(run) if a == str(collected["on"]) else a for a in collected["on_argv"]]
    a = simple_rl_loop.parser().parse_args([*argv, "--w-short-value", "0.5", "--short-value-horizon", "4"])
    assert simple_rl_loop.collect_settings(a).short_value_horizons == "4,8"
    s = simple_rl_loop.train_settings(a, run)
    assert (s.w_short_value, s.short_value_horizon) == (0.5, 4)
    d = simple_rl_loop.train_settings(simple_rl_loop.parser().parse_args(argv), run)
    assert (d.w_short_value, d.short_value_horizon) == (0.0, 8)
    cfg = json.loads((run / "run_config.json").read_text())
    assert (cfg["settings"]["short_value_horizons"], cfg["settings"]["w_short_value"],
            cfg["settings"]["short_value_horizon"]) == ("4,8", 0.0, 8)
    with pytest.raises(SystemExit, match="w_short_value"):          # pinned: a changed weight is a config change
        simple_rl_loop.main([*argv, "--w-short-value", "0.5"])
    # a horizon the collect does not store is refused before anything is pinned or collected
    with pytest.raises(SystemExit, match="would not carry it"):
        simple_rl_loop.main([*argv, "--w-short-value", "0.5", "--short-value-horizon", "16"])
    # a run pinned before the flags existed resumes at the defaults
    off = _arm(collected, tmp_path, "off", "off")
    off_argv = [str(off) if x == str(collected["off"]) else x for x in collected["off_argv"]]
    cfg_path = off / "run_config.json"
    off_cfg = json.loads(cfg_path.read_text())
    assert off_cfg["settings"]["short_value_horizons"] == ""
    for key in ("short_value_horizons", "w_short_value", "short_value_horizon"):
        assert simple_rl_loop.ADDED_SINCE_PINNING[key] == off_cfg["settings"].pop(key)
    cfg_path.write_text(json.dumps(off_cfg))
    assert simple_rl_loop.main(off_argv) == 0
    with pytest.raises(SystemExit, match="would not carry it"):     # training a target this run never collects
        simple_rl_loop.main([*off_argv, "--w-short-value", "0.5"])
    with pytest.raises(SystemExit, match="short_value_horizons"):   # switching collection on mid-run is a change
        simple_rl_loop.main([*off_argv, "--short-value-horizons", "8"])
    with pytest.raises(SystemExit, match="collect settings refused"):
        simple_rl_loop.main([*off_argv, "--short-value-horizons", "8,4"])


def test_the_builder_is_the_one_finalize_imports() -> None:
    from chess_anti_engine.selfplay import finalize as finalize_mod

    assert finalize_mod.short_value_targets is short_value_targets
