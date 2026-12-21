"""Per-board halving rounds (`run_gumbel_root_many_c(per_board_rounds=True)`).

With shared rounds every board waits at each sequential-halving round boundary
for the board with the most visits per candidate in that round, so at leaf
target batch 1 a search costs the sum over rounds of the largest per-board rep
count, in evaluator calls. Per-board rounds let each board score, halve and
begin its next round as soon as its own visits are back, so it costs about the
largest per-board total instead.

What has to hold, and is checked here through the real C search on CPU with a
deterministic per-row evaluator:

* every board's search is the search it gets alone: root child visits, root
  child values, the improved-policy target, the chosen move and the value;
* fewer leaf batches, read from the C search's own counter;
* the option is refused unless the leaf target batch is 1, in Python and in C.

Each board draws its root noise from its own generator (`per_game_rng`) and
the in-tree twofold rule keeps transposition donors inside a board's own root
subtree, so a board's search cannot depend on the other boards in its batch;
the evaluator's output depends only on the row it is given. Both conditions are
needed. Under the legacy any_twofold rule a donor can sit in another board's
subtree when two boards hold the same position and history, and then a board's
search depends on how far the other board has got, which the rounds change. On a
GPU a row's output can depend on the rows that share its batch.
"""
from __future__ import annotations

import dataclasses
import random
import zlib
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts import gumbel_c as gumbel_c_mod
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import REPETITION_DRAW_IN_TREE_TWOFOLD, GumbelConfig
from chess_anti_engine.mcts.gumbel_c import leaf_batch_counts, run_gumbel_root_many_c
from chess_anti_engine.moves import POLICY_SIZE

_TABLE = 4093


class _RowEvaluator:
    """Policy and WDL logits that are a function of the encoded row alone. ``cap``
    is the copying path's leaf-buffer cap (``search_leaf_row_cap``)."""

    supports_legal_bf16 = False

    def __init__(self, cap: int | None = None) -> None:
        self.search_leaf_row_cap = cap
        rng = np.random.default_rng(20261220)
        self._pol = (rng.standard_normal((_TABLE, POLICY_SIZE)) * 2.0).astype(np.float32)
        self._wdl = (rng.standard_normal((_TABLE, 3)) * 1.5).astype(np.float32)
        self.calls: list[int] = []

    def evaluate_encoded(self, x, relations=None):
        del relations
        n = int(x.shape[0])
        self.calls.append(n)
        flat = np.ascontiguousarray(x, dtype=np.float32).reshape(n, -1)
        idx = np.array([zlib.crc32(flat[i].tobytes()) % _TABLE for i in range(n)])
        return self._pol[idx], self._wdl[idx]


def _positions() -> list[chess.Board]:
    """Seeded random-game positions: twelve with exactly two legal moves, a few
    with one or three, and the rest spread over ordinary widths."""
    picked: dict[str, list[chess.Board]] = {"1": [], "2": [], "3": [], "wide": []}
    want = {"1": 2, "2": 12, "3": 4, "wide": 22}
    rnd = random.Random(7)
    while any(len(picked[k]) < want[k] for k in want):
        board = chess.Board()
        for _ in range(rnd.randrange(6, 120)):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over(claim_draw=True):
                break
            board.push(rnd.choice(moves))
        if board.is_game_over(claim_draw=True):
            continue
        n = board.legal_moves.count()
        key = str(n) if n <= 3 else "wide"
        if len(picked[key]) < want[key]:
            picked[key].append(board.copy())
    return [b for k in ("2", "wide", "3", "1") for b in picked[k]]


_BOARDS = _positions()
# Budgets cycle through the production 16/100 pair and a few others, so the
# boards' round schedules differ, and through 9, 18, 19, 21 and 25: at topk 16
# those are the only budgets up to 400 whose last round on a root of 16 or more
# legal moves has fewer visits left than candidates x visits per candidate, so
# the budget rule cuts its last rep short (on a 5-wide root, only 9).
_SIMS = [(16, 100, 64, 37, 200, 9, 18, 19, 21, 25)[i % 10] for i in range(len(_BOARDS))]


def _cfg() -> GumbelConfig:
    return dataclasses.replace(
        GumbelConfig(simulations=100, topk=16, temperature=0.0, add_noise=True, gumbel_scale=1.0),
        full_tree=True, repetition_draw=REPETITION_DRAW_IN_TREE_TWOFOLD,
    )


def _run(boards: list[chess.Board], sims: list[int], seeds: list[int], *, per_board_rounds: bool,
         target_batch: int = 1, cap: int | None = None) -> tuple[list[dict[str, Any]], int, _RowEvaluator]:
    """Search ``boards`` together (board j with budget ``sims[j]`` and root noise from
    ``default_rng(seeds[j])``); per-board results in order, the tree's leaf-batch
    count and the evaluator."""
    ev = _RowEvaluator(cap)
    tree = MCTSTree()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gumbel_c_mod, "_COMPILED_BATCH_BUCKETS", ())
        probs, acts, vals, _masks, tree, root_ids = run_gumbel_root_many_c(
            None, [b.copy() for b in boards], device="cpu", rng=np.random.default_rng(0),
            cfg=_cfg(), evaluator=ev, target_batch=target_batch, vloss_weight=1, tree=tree,
            root_node_ids=None, per_game_simulations=list(sims),
            per_game_rng=[np.random.default_rng(s) for s in seeds],
            per_board_rounds=per_board_rounds,
        )
    out = []
    for j in range(len(boards)):
        rid = int(root_ids[j])
        actions, visits, q = tree.get_children_q(rid, 0.0)
        order = np.argsort(np.asarray(actions))
        out.append({
            "actions": np.asarray(actions)[order],
            "visits": np.asarray(visits)[order],
            "q": np.asarray(q)[order],
            "probs": np.asarray(probs[j]),
            "action": int(acts[j]),
            "value": float(vals[j]),
            "solved": int(tree.get_solved_status(rid)),
        })
    return out, int(tree.gumbel_eval_batches()), ev


def _search(idx: list[int], *, per_board_rounds: bool, target_batch: int = 1, cap: int | None = None):
    """Search the boards `idx` of `_BOARDS` together; returns per-board results by
    index, the tree's leaf-batch count and the evaluator."""
    res, batches, ev = _run([_BOARDS[i] for i in idx], [_SIMS[i] for i in idx], [1000 + i for i in idx],
                            per_board_rounds=per_board_rounds, target_batch=target_batch, cap=cap)
    return dict(zip(idx, res, strict=True)), batches, ev


def _assert_same_search(got: dict, want: dict, where: str) -> None:
    np.testing.assert_array_equal(got["actions"], want["actions"], err_msg=where)
    np.testing.assert_array_equal(got["visits"], want["visits"], err_msg=where)
    np.testing.assert_array_equal(got["q"], want["q"], err_msg=where)
    np.testing.assert_array_equal(got["probs"], want["probs"], err_msg=where)
    assert got["action"] == want["action"], where
    assert got["value"] == want["value"], where


@pytest.fixture(scope="module")
def solo() -> dict[int, tuple[dict, int]]:
    out = {}
    for i in range(len(_BOARDS)):
        res, batches, _ev = _search([i], per_board_rounds=False)
        out[i] = (res[i], batches)
    return out


def test_the_positions_cover_two_legal_move_roots() -> None:
    counts = [b.legal_moves.count() for b in _BOARDS]
    assert counts.count(2) == 12
    assert counts.count(1) == 2
    assert counts.count(3) == 4
    assert max(counts) > 16  # wider than topk: the halving starts from 16


def test_the_budgets_cut_a_last_rep_short_on_wide_roots() -> None:
    wide = {_SIMS[i] for i, b in enumerate(_BOARDS) if b.legal_moves.count() >= 16}
    assert {9, 18, 19, 21, 25} <= wide


def _mates_in_one(board: chess.Board) -> bool:
    for move in board.legal_moves:
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


def _assert_spends_its_budget(res: dict[int, dict[str, Any]], where: str) -> None:
    """Every root with a choice that the search did not prove spent exactly its
    budget: the budget rule cuts a short last rep at the budget, not one visit
    past it or before it. A fault that shared and per-board rounds have in common
    is invisible to the comparisons against the solo search; this sees it. (A
    root with a mate in one is played without a search.)"""
    checked = 0
    for i, r in res.items():
        board = _BOARDS[i]
        if board.legal_moves.count() < 2 or r["solved"] != 0 or _mates_in_one(board.copy()):
            continue
        assert int(r["visits"].sum()) == _SIMS[i], f"{where}: board {i} budget {_SIMS[i]}"
        checked += 1
    assert checked >= len(res) - 6, (where, checked)


def test_each_board_searches_as_it_does_alone(solo) -> None:
    """The deciding test: visits, child values, target, move and value of every
    board equal its solo search, bit for bit."""
    idx = list(range(len(_BOARDS)))
    together, _batches, _ev = _search(idx, per_board_rounds=True)
    for i in idx:
        _assert_same_search(together[i], solo[i][0], f"board {i}: {_BOARDS[i].fen()}")
    _assert_spends_its_budget(together, "per-board")
    _assert_spends_its_budget({i: solo[i][0] for i in idx}, "solo")
    # The search was not trivial: nearly every board with a choice spent its
    # budget on several children.
    choice = [i for i in idx if _BOARDS[i].legal_moves.count() > 1]
    spread = sum(int((solo[i][0]["visits"] > 0).sum()) >= 2 for i in choice)
    assert spread >= len(choice) - 2


def test_shared_rounds_at_target_batch_1_are_also_the_solo_search(solo) -> None:
    """The control: per-board rounds change the batching and nothing else, so the
    shared-round search at target batch 1 must already equal the solo one."""
    idx = list(range(len(_BOARDS)))
    together, _batches, _ev = _search(idx, per_board_rounds=False)
    for i in idx:
        _assert_same_search(together[i], solo[i][0], f"board {i}: {_BOARDS[i].fen()}")
    _assert_spends_its_budget(together, "shared")


def test_a_full_leaf_buffer_splits_reps_and_changes_nothing(solo) -> None:
    """An 8-row leaf buffer makes the search flush mid-rep many times; the per-board
    step then finishes the flushed list before any board advances. Splitting a
    rep changes nothing at target batch 1 (its candidates sit in disjoint child
    subtrees), so both round modes still equal the uncapped solo searches."""
    from chess_anti_engine.mcts.gumbel_c import buffer_full_flushes

    idx = list(range(len(_BOARDS)))
    for per_board_rounds in (False, True):
        before = buffer_full_flushes()
        together, _batches, ev = _search(idx, per_board_rounds=per_board_rounds, cap=8)
        assert buffer_full_flushes() - before >= 50, per_board_rounds
        assert max(ev.calls[1:]) <= 8
        for i in idx:
            _assert_same_search(together[i], solo[i][0], f"cap 8, per_board_rounds={per_board_rounds}, board {i}")
        _assert_spends_its_budget(together, f"cap 8, per_board_rounds={per_board_rounds}")


def test_duplicated_game_states_stay_independent_under_the_in_tree_rule() -> None:
    """Six game states, each on three boards with different budgets, in one call:
    with the in-tree twofold rule no board can take a transposition from another
    board's subtree, so every board equals its solo search in both round modes.
    (Under any_twofold this does not hold, and per-board rounds are not claimed
    to keep it.)"""
    states = [_BOARDS[i] for i in range(12, 18)]
    boards = [b for b in states for _ in range(3)]
    sims = [(16, 64, 100)[j % 3] for j in range(len(boards))]
    seeds = [2000 + j for j in range(len(boards))]
    alone = [_run([b], [n], [s], per_board_rounds=False)[0][0] for b, n, s in zip(boards, sims, seeds, strict=True)]
    for per_board_rounds in (False, True):
        together, _batches, _ev = _run(boards, sims, seeds, per_board_rounds=per_board_rounds)
        for j, (got, want) in enumerate(zip(together, alone, strict=True)):
            _assert_same_search(got, want, f"per_board_rounds={per_board_rounds}, board {j}")


def test_the_order_of_the_boards_does_not_matter(solo) -> None:
    idx = list(range(len(_BOARDS)))[::-1]
    together, _batches, _ev = _search(idx, per_board_rounds=True)
    for i in idx:
        _assert_same_search(together[i], solo[i][0], f"board {i}")


def test_per_board_rounds_take_fewer_leaf_batches(solo) -> None:
    """Shared rounds cost the sum over rounds of the slowest board's reps; per-board
    rounds cost the slowest board's total. Every evaluator call after the root
    batch is one counted leaf batch."""
    idx = list(range(len(_BOARDS)))
    _res, shared, ev_shared = _search(idx, per_board_rounds=False)
    _res, per_board, ev_per_board = _search(idx, per_board_rounds=True)
    slowest = max(solo[i][1] for i in idx)
    assert len(ev_shared.calls) - 1 == shared
    assert len(ev_per_board.calls) - 1 == per_board
    assert slowest <= per_board < shared
    assert sum(ev_shared.calls[1:]) == sum(ev_per_board.calls[1:])  # the same leaves, fewer calls
    # Positions with no rep made only of terminals: the cost is exactly the slowest board's.
    quiet = [i for i in idx if _BOARDS[i].legal_moves.count() > 3]
    _res, quiet_batches, _ev = _search(quiet, per_board_rounds=True)
    assert quiet_batches == max(solo[i][1] for i in quiet)


def test_the_process_counter_banks_the_c_count() -> None:
    calls0, batches0 = leaf_batch_counts()
    _res, batches, _ev = _search([0, 5, 9], per_board_rounds=True)
    calls1, batches1 = leaf_batch_counts()
    assert (calls1 - calls0, batches1 - batches0) == (1, batches)
    assert batches > 0
    assert MCTSTree().gumbel_eval_batches() == 0


@pytest.mark.parametrize("target_batch", [0, 2, 64])
def test_refused_unless_target_batch_is_1(target_batch: int) -> None:
    with pytest.raises(ValueError, match="per_board_rounds needs target_batch=1"):
        _search([0], per_board_rounds=True, target_batch=target_batch)


def test_a_non_bool_is_refused() -> None:
    with pytest.raises(ValueError, match="not a bool"):
        _search([0], per_board_rounds="yes", target_batch=1)  # pyright: ignore[reportArgumentType]


def test_the_c_search_refuses_it_too() -> None:
    """A caller that reaches `start_gumbel_sims` directly gets the same refusal."""
    board = chess.Board()
    tree = MCTSTree()
    from chess_anti_engine.encoding._lc0_ext import CBoard

    cb = CBoard.from_board(board)
    legal = cb.legal_move_indices().tolist()
    pri = np.full(POLICY_SIZE, 1.0 / len(legal))
    enc = np.zeros((64, 175, 8, 8), np.float32)
    args = ([cb], np.array([-1], np.int32), [legal[:4]], [np.zeros(POLICY_SIZE)], [pri],
            np.array([8], np.int32), np.zeros(1), 1.0, 50.0, 1.0, 0.0, True, enc)
    trailing = gumbel_c_mod._start_gumbel_trailing_args(
        cfg=GumbelConfig(), vloss_weight=1, target_batch=0, vloss_mode=0, rel_buf=None, per_board_rounds=True,
    )
    with pytest.raises(ValueError, match="per_board_rounds needs target_batch 1"):
        tree.start_gumbel_sims(*args, *trailing)


def test_the_trailing_args_carry_it_before_the_leaf_cache_and_the_build_must_take_it() -> None:
    """``per_board_rounds`` sits right after ``interior_raw_value`` and right before the cross-ply leaf
    cache's three trailing args (mcts/leaf_cache.py), which follow it; the build must take both."""
    from chess_anti_engine.ext_check import MCTS_TREE_EXT, REQUIRED_MCTSTREE_METHODS, REQUIRED_SYMBOLS

    kw: dict[str, Any] = {"cfg": GumbelConfig(), "vloss_weight": 1, "target_batch": 1, "vloss_mode": 0,
                          "rel_buf": None}
    off = gumbel_c_mod._start_gumbel_trailing_args(**kw, per_board_rounds=False)
    on = gumbel_c_mod._start_gumbel_trailing_args(**kw, per_board_rounds=True)
    assert off[-4] is False
    assert off[-3:] == (None, 0, 0)  # the leaf cache's "off" triple
    assert on == (*off[:-4], True, *off[-3:])
    assert "GSS_PER_BOARD_ROUNDS_ARG" in REQUIRED_SYMBOLS[MCTS_TREE_EXT]
    assert "GSS_LEAF_CACHE_ARG" in REQUIRED_SYMBOLS[MCTS_TREE_EXT]
    assert "gumbel_eval_batches" in REQUIRED_MCTSTREE_METHODS


# ---- through production selfplay ----------------------------------------------------------------------------------

def _lines(n: int) -> list[str]:
    out: list[str] = []
    for a in chess.Board().legal_moves:
        board = chess.Board()
        board.push(a)
        out += [f"{chess.STARTING_FEN} | {a.uci()} {b.uci()}" for b in list(board.legal_moves)[:3]]
    return out[:n]


def _play(tmp_path, *, per_board_rounds: bool) -> tuple[list[tuple[str, bytes]], int]:
    """Six games on six boards through `play_batch` with the collector's own config mapping: every stored row's
    bytes in game order, and the C search's leaf batches."""
    from chess_anti_engine.replay.shard import samples_to_arrays
    from chess_anti_engine.selfplay import play_batch
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs
    from tests.simple_rl_helpers import QuietStockfish

    settings = CollectSettings(games=6, concurrency=6, sims=48, full_prob=0.5, fast_sims=8, max_plies=24,
                               repetition_draw="in_tree_twofold", gumbel_target_batch=1,
                               gumbel_per_board_rounds=per_board_rounds)
    lines = _lines(12)
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(lines) + "\n")
    arch = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
    configs = build_configs(settings, arch, starts)
    assert configs["search"].gumbel_per_board_rounds is per_board_rounds
    games: list[tuple[str, bytes]] = []

    def on_game(batch) -> None:
        if not batch.samples:
            return
        arrays = samples_to_arrays(list(batch.samples))
        blob = b"".join(k.encode() + np.ascontiguousarray(arrays[k]).tobytes() for k in sorted(arrays))
        games.append((str(batch.samples[0].game_id), blob))

    _calls0, batches0 = leaf_batch_counts()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gumbel_c_mod, "_COMPILED_BATCH_BUCKETS", ())
        play_batch(None, device="cpu", rng=np.random.default_rng(5), stockfish=QuietStockfish([0.0, 1.0, 0.0]),
                   evaluator=_RowEvaluator(), games=6, target_games=6, fen_dole_queue=lines[:6], game_rng_base=31,
                   doled_game_indices=list(range(6)), on_game_complete=on_game, retain_samples=False, **configs)
    return sorted(games), leaf_batch_counts()[1] - batches0


def test_selfplay_stores_the_same_rows_with_fewer_network_calls(tmp_path) -> None:
    """End to end through production selfplay: per-board rounds change no move and no stored row, and cost fewer
    leaf batches (the evaluator answers each row on its own, so the batching cannot leak into a value)."""
    shared, shared_batches = _play(tmp_path, per_board_rounds=False)
    per_board, per_board_batches = _play(tmp_path, per_board_rounds=True)
    assert len(shared) == 6
    assert [g for g, _ in per_board] == [g for g, _ in shared]
    for (game, want), (_g, got) in zip(shared, per_board):
        assert got == want, game
    assert 0 < per_board_batches < shared_batches
