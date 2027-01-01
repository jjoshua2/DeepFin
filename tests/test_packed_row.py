"""``--packed-input``: 166 words a position in place of 175 planes of floats. The net gets the same input, bit for bit, and plays the same games."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
from collections.abc import Generator, Iterator, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine import inference
from chess_anti_engine.encoding import packed_row, rep_fix
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.mcts import _mcts_tree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import buffer_full_flushes, run_gumbel_root_many_c
from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.model.packed_forward import UNPACKED, PackedForward, Unpack
from chess_anti_engine.moves.encode import legal_move_indices
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import compiled_forward as cf
from chess_anti_engine.simple_rl import packed_check
from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE
from chess_anti_engine.simple_rl.packed_check import played, special
from chess_anti_engine.simple_rl.reference import settings_diff
from scripts import run_checks, run_table, simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_collect_compiled_forward import DESIGN, LINES, _args, _checkpoint, _collect, _graphs, _net, _settings
from tests.test_simple_rl_collect_game_resume import KILLS, Killed

KINDS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Also the sign of a zero."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(KINDS[a.element_size()]), b.contiguous().view(KINDS[b.element_size()]))


def planes_of(boards: Sequence[Any]) -> torch.Tensor:
    """What the live encoder writes, [boards, 175, 64]. The buffer is full of NaN before, as a reused one is full of other rows."""
    out = np.full((len(boards), packed_row.PLANES, 8, 8), np.nan, dtype=np.float32)
    _mcts_tree.batch_encode_146_lc0_root_legacy_meta(list(boards), out)
    return torch.from_numpy(out).flatten(2)


def unpacked(words: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return Unpack(dtype)(torch.from_numpy(words))


@pytest.fixture(params=[False, True], ids=["flags from the window", "flags from the push"])
def _rep_fix(request: pytest.FixtureRequest) -> Iterator[None]:
    with rep_fix.scoped(bool(request.param)):
        yield


@pytest.fixture(autouse=True)
def _fresh_dynamo() -> Iterator[None]:
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture(autouse=True)
def _the_lines_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """The borrowed nets and checkpoints read the input that the packed rows hold."""
    monkeypatch.setitem(DESIGN, "input_history_encoding", packed_row.HISTORY)


# ---------------------------------------------------------------- the boards

def anything(count: int, seed: int) -> list[Any]:
    """Boards that no game reaches: any men anywhere (pawns on the last ranks, no king, several), any clock, rights and en passant square."""
    rng, out = np.random.default_rng(seed), []
    for i in range(count):
        b = chess.Board(None)
        for square in rng.permutation(64)[:int(rng.integers(1, 48))]:
            b.set_piece_at(int(square), chess.Piece(int(rng.integers(1, 7)), bool(rng.integers(2))))
        if i % 3:   # mostly one king each
            for color in chess.COLORS:
                for square in list(b.pieces(chess.KING, color))[1:]:
                    b.remove_piece_at(square)
        b.turn, b.halfmove_clock = bool(rng.integers(2)), int(rng.integers(0, 140))
        b.castling_rights = int(rng.choice([0, chess.BB_H1, chess.BB_A1 | chess.BB_H8, chess.BB_CORNERS]))
        if rng.integers(2):
            b.ep_square = int(rng.integers(16, 24) if b.turn == chess.BLACK else rng.integers(40, 48))
        out.append(CBoard.from_board(b))
    return out


def held_against_the_live_encoder(boards: Sequence[Any]) -> tuple[np.ndarray, torch.Tensor]:
    words, want = packed_row.encode_rows(boards), planes_of(boards)
    got = unpacked(words)
    wrong = [(i, sorted({int(p) for p in (got[i] != want[i]).any(1).nonzero()})) for i in range(len(boards)) if not same_bits(got[i], want[i])]
    assert not wrong, f"{len(wrong)} of {len(boards)} rows differ, the first in the planes {wrong[0]}: {boards[wrong[0][0]].fen()}"
    assert same_bits(unpacked(words, torch.float16), want.to(torch.float16))     # as the fast forward rounds its input
    return words, want


@pytest.mark.usefixtures("_rep_fix")
class TestTheSamePlanes:
    def test_in_random_games(self) -> None:
        endings = ["8/5k2/8/3R4/8/2K5/8/8 w - - 80 90", "4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1"]
        boards = played(24, 160, seed=3) + played(30, 120, seed=4, fens=endings)
        words, want = held_against_the_live_encoder(boards)
        assert len(boards) > 4000
        last = words[:, 165]
        assert {int(x) for x in (last >> 20) & 15} == set(range(9))                 # every file of en passant, and none
        assert {int(x) for x in (last >> 8) & 15} >= {0, 15}
        assert {int(x) for x in (last >> 12) & 1} == {0, 1}
        assert ((last >> 13) & 127).max() == 100
        assert all(((last >> h) & 1).any() for h in range(8))                        # a repetition in each slot
        assert all(want[:, p].any() for p in range(packed_row.PLANES))               # no plane is equal because it is empty

    def test_on_special_boards(self) -> None:
        held_against_the_live_encoder([CBoard.from_board(b) for b in special().values()])

    def test_on_boards_that_no_game_reaches(self) -> None:
        held_against_the_live_encoder(anything(3000, seed=5))

    def test_with_the_missing_history_filled(self) -> None:
        boards = played(6, 10, seed=6)
        for b in boards:
            b.set_history_fill(True)
        words, _ = held_against_the_live_encoder(boards)
        assert words[:, 84:96].any(1).all()


def test_the_crowd_has_squares_with_more_attackers_than_are_counted() -> None:
    board = special()["a crowd"]
    assert max(len(board.attackers(c, s)) for c in chess.COLORS for s in chess.SQUARES) > 7


def test_rows_are_equal_exactly_where_the_planes_are() -> None:
    """What the leaf cache asks. Both ways, over every pair of some thousand positions, many of them met twice."""
    boards = played(40, 60, seed=7) + played(40, 60, seed=7)[:500] + anything(300, seed=8) + [CBoard.from_board(b) for b in special().values()]
    words, planes = packed_row.encode_rows(boards), planes_of(boards).numpy()
    by_words, by_planes = ([x.tobytes() for x in rows] for rows in (words, planes))
    pairs = set(zip(by_words, by_planes, strict=True))
    assert len(pairs) == len(set(by_words)) == len(set(by_planes))
    assert len(boards) - len(pairs) >= 500


def _flips(words: np.ndarray, word: int, bit: int) -> bool:
    """Whether one wrong bit changes a plane."""
    bad = words.copy()
    bad[0, word] ^= np.int64(1) << np.int64(bit) if bit < 63 else np.int64(-1 << 63)
    return not same_bits(unpacked(bad), unpacked(words))


def test_every_planted_wrong_bit_is_seen() -> None:
    """Of the first 148 words each bit. The counts of attackers show no more than 4, the moves only where a man stands: there each word has bits that show."""
    words = packed_row.encode_rows([CBoard.from_board(special()["pins"])])
    rng = np.random.default_rng(9)
    for word in range(148):
        for bit in rng.integers(0, 64, 4):
            assert _flips(words, word, int(bit)), (word, int(bit))
    for word in range(148, 165):
        assert any(_flips(words, word, bit) for bit in range(64)), word
    for bit in range(20):
        assert _flips(words, 165, bit), bit
    taken = packed_row.encode_rows([CBoard.from_board(special()["en passant 4 w"])])
    for bit in range(20, 24):       # the file of en passant; above 7 there is none, whatever the number, and the encoder writes 8
        assert _flips(taken, 165, bit), bit


def test_the_boards_of_the_check_have_what_openings_do_not() -> None:
    """Every plane is set somewhere and empty somewhere, and each field of the last word takes its values: what a program does wrong has a place to show."""
    boards = packed_check.boards()
    words, planes = packed_row.encode_rows(boards), planes_of(boards)
    last = words[:, 165]
    assert {int(x) for x in (last >> 20) & 15} == set(range(9))                             # each file of en passant, and none
    assert {int(x) for x in (last >> 13) & 127} >= {0, 1, 49, 50, 98, 99, 100}
    assert {int(x) for x in (last >> 8) & 15} >= {0, 1, 2, 4, 8, 15}
    for bit in (*range(8), 12):
        assert {int(x) for x in (last >> bit) & 1} == {0, 1}, bit
    seen = {p for p in range(packed_row.PLANES) if (planes[:, p] != 0).any() and (planes[:, p] == 0).any()}
    assert set(range(packed_row.PLANES)) - seen == {111}                                    # the plane of ones
    assert {len({tuple(w[12 * h:12 * h + 12]) for w in words}) > 1 for h in range(8)} == {True}
    assert any(not w[12:96].any() for w in words)                                           # no history at all
    assert packed_row.encode_rows(packed_check.boards()).tobytes() == words.tobytes()       # the same ones every time


def test_the_c_side_says_what_it_takes() -> None:
    assert _mcts_tree.PACKED_ROW_WORDS == packed_row.ROW_WORDS
    boards = [CBoard.from_board(chess.Board())]
    wrong: list[Any] = [np.empty((1, 165), np.int64), np.empty((0, 166), np.int64), np.empty((1, 166), np.float64), np.empty((1, 332), np.int64)[:, ::2]]
    for bad in wrong:
        with pytest.raises((ValueError, TypeError)):
            _mcts_tree.batch_encode_packed(boards, bad)
    _mcts_tree.batch_encode_packed([], np.empty((0, 166), np.int64))


# ---------------------------------------------------------------- the net and its evaluator

def _wrapped(net: Any) -> Any:
    """``torch.compile`` with a backend that runs the traced graph as it is."""
    return torch.compile(net, backend=lambda graph, _: graph, dynamic=False, fullgraph=True)


def _evaluator(net: Any, sizes: tuple[int, ...] = (2, 4, 8, 32, 64, 128), max_batch: int = 512, n_slots: int = 1) -> DirectGPUEvaluator:
    return DirectGPUEvaluator(_wrapped(net), device="cpu", max_batch=max_batch, n_slots=n_slots, use_amp=False, legal_bf16=False, compiled_sizes=sizes)


def _evaluators(dtype: torch.dtype = torch.float32, **changes: Any) -> tuple[DirectGPUEvaluator, DirectGPUEvaluator]:
    """Of one net: fed with planes, and with packed rows."""
    net = _net(num_layers=1)
    return _evaluator(FastForward(net, dtype=dtype), **changes), _evaluator(PackedForward(net, dtype=dtype), **changes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_net_gives_the_same_bits(dtype: torch.dtype) -> None:
    net, boards = _net(), [CBoard.from_board(b) for b in special().values()]
    plain, packed = FastForward(net, dtype=dtype), PackedForward(net, dtype=dtype)
    with torch.no_grad():
        want, got = plain(planes_of(boards).view(-1, 175, 8, 8)), packed(torch.from_numpy(packed_row.encode_rows(boards)))
    assert same_bits(got.pop(UNPACKED), planes_of(boards).to(dtype))     # what it read
    assert set(got) == set(want) == {"policy_own", "wdl"}
    for k, x in want.items():
        assert same_bits(got[k], x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_autocast_has_no_part_in_the_unpacking(dtype: torch.dtype) -> None:
    """A card's evaluator calls the net under bf16 autocast, the processor's does not. Here it is the processor's own autocast, which has rules for what the
    unpacking is made of: outside the region that switches it off, the planes would not be what they are without it."""
    words, net = torch.from_numpy(packed_row.encode_rows(packed_check.boards()[:80])), PackedForward(_net(num_layers=1), dtype=dtype)
    with torch.no_grad():
        want = net(words)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.is_autocast_enabled("cpu")
            got = net(words)
    for k, x in want.items():
        assert same_bits(got[k], x), k


def test_the_evaluator_gives_out_what_its_programs_unpack() -> None:
    plain, packed = _evaluators(torch.float16)
    boards = packed_check.boards()[:32]
    words = packed_row.encode_rows(boards)
    before = packed.packed_rows_run
    assert same_bits(packed.unpacked(words), planes_of(boards).to(torch.float16))
    assert packed.packed_rows_run == before     # no answer, so no row of play
    with pytest.raises(ValueError, match="a program of their own"):
        packed.unpacked(words[:31])
    with pytest.raises(ValueError, match="takes packed rows, int64"):
        packed.unpacked(words.astype(np.float64))
    with pytest.raises(ValueError, match="takes planes"):
        plain.unpacked(words)


def test_the_check_calls_the_net_as_an_answer_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same module, rows, device and autocast."""
    _, ev = _evaluators()
    ev.__dict__.update(_use_amp=True, _amp_dtype=torch.bfloat16)     # as on a card; the processor makes nothing of it
    calls, real, words = [], inference._forward_no_grad, packed_row.encode_rows(packed_check.boards()[:4])
    monkeypatch.setattr(inference, "_forward_no_grad", lambda net, x, **k: calls.append((id(net), x.numpy().tobytes(), {a: b for a, b in k.items() if b is not None})) or real(net, x, **k))
    ev.evaluate_encoded(words)
    ev.unpacked(words)
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert calls[1][2] == {"device": "cpu", "use_amp": True, "amp_dtype": torch.bfloat16}


def test_beside_the_graphs_it_runs_on_the_stream_of_their_warm_ups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a card: that the forward is made there, between the two waits, and read before the stream is left."""
    done: list[str] = []

    class Stream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: Any) -> None:
            done.append(f"{self.name} waits for {other.name}")

    @contextlib.contextmanager
    def on(stream: Any) -> Generator[None]:
        done.append(f"on {stream.name}")
        yield
        done.append(f"off {stream.name}")
    _, ev = _evaluators()
    graphs, real, words = _graphs(ev, None), inference._forward_no_grad, packed_row.encode_rows(packed_check.boards()[:2])
    graphs._side = Stream("side")
    ev.__dict__["_eager_graphs"] = graphs
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: Stream("caller"))
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(inference, "_forward_no_grad", lambda *a, **k: done.append("forward") or real(*a, **k))
    ev.unpacked(words)
    assert done == ["side waits for caller", "on side", "forward", "off side", "caller waits for side"]


@pytest.mark.parametrize("entry", ["evaluate_encoded", "evaluate_inplace", "evaluate_encoded_async", "evaluate_inplace_async"])
def test_every_entry_of_the_evaluator_takes_the_rows(entry: str) -> None:
    plain, packed = _evaluators()
    boards = played(3, 20, seed=11)[:45]
    words, planes, before = packed_row.encode_rows(boards), planes_of(boards).view(-1, 175, 8, 8).numpy(), 0
    assert (plain.takes_packed_rows, packed.takes_packed_rows) == (False, True)
    for n in (1, 3, 32, 45):
        got = []
        for ev, rows in ((plain, planes), (packed, words)):
            if "inplace" in entry:
                ev.get_input_buffer(n)[:] = rows[:n]
                got.append([np.array(x) for x in getattr(ev, entry)(n)[:2]])
            else:
                got.append([np.array(x) for x in getattr(ev, entry)(rows[:n])[:2]])
        for a, b in zip(*got, strict=True):
            assert a.tobytes() == b.tobytes()
        assert packed.packed_rows_run - before == n
        before = packed.packed_rows_run
    assert plain.packed_rows_run == 0


def test_the_other_form_is_refused_and_never_converted() -> None:
    plain, packed = _evaluators()
    boards = [CBoard.from_board(chess.Board())] * 2
    words, planes = packed_row.encode_rows(boards), planes_of(boards).view(-1, 175, 8, 8).numpy()
    for entry in ("evaluate_encoded", "evaluate_encoded_async"):
        with pytest.raises(ValueError, match="expected 4D input"):
            getattr(plain, entry)(words)
        for bad in (planes, words.astype(np.float64), words[:, :165], words.astype(np.uint64)):
            with pytest.raises(ValueError, match="takes packed rows, int64"):
                getattr(packed, entry)(bad)
    with pytest.raises(ValueError, match="expected 4D input"):
        packed.evaluate_legal_bf16(words, np.zeros(2, np.int32), np.ones(2, np.int32))
    assert "packed rows" in str(inference.DirectGPUEvaluator.collect_direct_refusal(_as_if_on_a_card(packed)))


def _as_if_on_a_card(ev: DirectGPUEvaluator) -> Any:
    fake: Any = object.__new__(DirectGPUEvaluator)
    fake.__dict__.update({**ev.__dict__, "_use_cuda": True, "_eager_graphs": SimpleNamespace(max_rows=512)})
    return fake


def test_only_the_compiled_forward_is_fed_with_them() -> None:
    net = PackedForward(_net(num_layers=1))
    with pytest.raises(ValueError, match="give compiled_sizes"):
        DirectGPUEvaluator(net, device="cpu", legal_bf16=False)
    with pytest.raises(ValueError, match="compact legal path"):
        DirectGPUEvaluator(_wrapped(net), device="cpu", compiled_sizes=(2, 4))
    others: list[dict[str, Any]] = [{"input_extra_features": "v1"}, {"input_history_encoding": "legacy"}, {"input_history_encoding": "lc0_root"}]
    for other in others:
        with pytest.raises(ValueError, match="packed rows hold the input lc0_root_legacy_meta"):
            PackedForward(_net(num_layers=1, **other))


def test_the_graphs_on_a_card_take_words_as_they_take_planes() -> None:
    """The static input has the form of the rows: words with room for the padding. Without a card: ``_graphs`` of the compiled forward's tests."""
    seen, rows = set(), torch.from_numpy(packed_row.encode_rows(played(1, 7, seed=12)))

    def run(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seen.add((x.dtype, tuple(x.shape)))
        return x[:, :1].float(), x[:, 1:2].float()
    pol, wdl = _graphs(_evaluator(PackedForward(_net(num_layers=1)), sizes=(2, 4, 8)), run).run(rows)
    assert torch.equal(pol, rows[:, :1].float())
    assert torch.equal(wdl, rows[:, 1:2].float())
    assert seen == {(torch.int64, (8, packed_row.ROW_WORDS))}


# ---------------------------------------------------------------- the search

def _searched(ev: Any, boards: Sequence[Any], entries: int = 0, abandon: int | None = None) -> dict[str, Any]:
    """Two searches of every board, and what the leaf cache, the transposition table and the full buffers counted in them. ``abandon``: the first one is given up
    when it has asked so many times whether it should be."""
    from chess_anti_engine.mcts import leaf_cache

    asked = iter(range(10**9))
    leaf_cache.drop_all()
    cfg = GumbelConfig(simulations=24, topk=8, input_history_encoding=packed_row.HISTORY, input_extra_features=packed_row.FEATURES, repetition_draw="in_tree_twofold")
    counted = _mcts_tree.leaf_cache_counters()
    _mcts_tree.tt_stats(reset=True)
    flushed = buffer_full_flushes()
    out = []
    for turn in range(2):       # the second finds answers of the first
        probs, actions, values, *_ = run_gumbel_root_many_c(None, None, device="cpu", rng=np.random.default_rng(turn), cfg=cfg, evaluator=ev, cboards=[b.copy() for b in boards],
                                                             leaf_cache_entries=entries, abandon_fn=(lambda: next(asked) >= abandon) if abandon is not None and turn == 0 else None)
        said = np.stack(probs).tobytes() + np.asarray(values, dtype=np.float64).tobytes()
        out.append((hashlib.sha256(said).hexdigest(), list(actions)))      # digests: pytest would take minutes to show how such bytes differ
    return {"searches": out, "cache": {k: x - counted[k] for k, x in _mcts_tree.leaf_cache_counters().items()}, "tt": _mcts_tree.tt_stats(),
            "asked": next(asked), "flushes": buffer_full_flushes() - flushed}


@pytest.mark.parametrize("entries", [0, 4096], ids=["no cache", "cache"])
@pytest.mark.parametrize("boards", [6, 70], ids=["one loop", "two groups"])
def test_the_search_is_the_same(entries: int, boards: int) -> None:
    """Every probability, move and value, and with the cache on every count of it: the hits are today's."""
    some = [b for b in played(8, 60, seed=13) if len(b.legal_move_indices()) > 1][::5][:boards]
    assert len(some) == boards
    plain, packed = _evaluators()
    want, got = (_searched(ev, some, entries) for ev in (plain, packed))
    assert got == want
    if entries:
        assert got["cache"]["hits"] > 10        # so that no two zeros are compared
        assert got["cache"]["lookups"] > got["cache"]["hits"]
    assert packed.packed_rows_run > 100
    assert plain.packed_rows_run == 0


@pytest.mark.parametrize("boards", [6, 70], ids=["one loop", "two groups"])
@pytest.mark.parametrize("trouble", ["a cache that evicts", "a buffer that is full", "a search that is abandoned"])
def test_the_search_is_the_same_in_trouble(trouble: str, boards: int) -> None:
    some = [b for b in played(8, 60, seed=16) if len(b.legal_move_indices()) > 1][::5][:boards]
    small = trouble == "a buffer that is full"
    given: dict[str, Any] = {"entries": 64} if trouble == "a cache that evicts" else {"entries": 4096}
    if trouble == "a search that is abandoned":
        if boards >= 64:
            pytest.skip("two groups have no place to be abandoned at: refused before any forward")
        given["abandon"] = 1
    room: dict[str, Any] = {} if not small else {"max_batch": 24} if boards < 64 else {"max_batch": 72, "n_slots": 2}     # two groups write in place, and so into what is there, with two slots
    want, got = (_searched(ev, some, **given) for ev in _evaluators(**room))
    assert got == want
    if trouble == "a cache that evicts":
        assert got["cache"]["evictions"] > 50
    elif small:
        assert got["flushes"] > 0
    else:
        assert got["asked"] == 2    # once in vain
        assert got["searches"][0] != _searched(_evaluators()[1], some)["searches"][0]     # the one that was given up is not the whole one


def test_a_wrong_bit_in_the_words_changes_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """So the test above would see one: here the net reads one man on another square."""
    some = played(3, 40, seed=14)[::20]
    _, packed = _evaluators()
    want = _searched(packed, some)
    real = Unpack.forward
    monkeypatch.setattr(Unpack, "forward", lambda self, w: real(self, w ^ (torch.arange(packed_row.ROW_WORDS) == 4).long() * 2))
    torch._dynamo.reset()
    _, packed = _evaluators()
    assert _searched(packed, some)["searches"] != want["searches"]


def one_position_twice(which: str) -> list[Any]:
    """Two boards with the same men, side, rights and legal moves that are two inputs: by the way there, or by the clock."""
    if which == "the clock":
        return [CBoard.from_board(chess.Board(f"8/5k2/8/3R4/8/2K5/8/8 w - - {clock} 60")) for clock in (0, 40)]
    boards = [chess.Board(), chess.Board()]
    for b, way in zip(boards, ("g1f3 g8f6 b1c3 b8c6", "b1c3 b8c6 g1f3 g8f6"), strict=True):
        for uci in way.split():
            b.push_uci(uci)
    assert boards[0] == boards[1]
    return [CBoard.from_board(b) for b in boards]


class _OneAnswer:
    """An evaluator that says the same of every row."""
    leaf_cache_identity = 1
    supports_legal_bf16 = False

    def __init__(self, packed: bool) -> None:
        self.takes_packed_rows = packed

    def evaluate_encoded(self, x: np.ndarray, **_: Any) -> tuple[np.ndarray, np.ndarray]:
        assert x.ndim == (2 if self.takes_packed_rows else 4)
        return np.zeros((len(x), 4672), np.float32), np.zeros((len(x), 3), np.float32)


@pytest.mark.parametrize("which", ["the way there", "the clock"])
def test_the_digest_of_a_packed_row_tells_two_inputs_apart(which: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache finds an entry by a fingerprint of the board and decides by the digest of the row. Here all boards have one fingerprint, and the net gives one
    answer to all, so that the second search asks for the moves of the first: nothing but the digest can refuse them."""
    from chess_anti_engine.mcts import leaf_cache

    monkeypatch.setattr(leaf_cache, "_new_table", lambda capacity: _mcts_tree.LeafEvalCache(capacity, fingerprint_bits=0))
    cfg = GumbelConfig(simulations=2, topk=2, input_history_encoding=packed_row.HISTORY, input_extra_features=packed_row.FEATURES)
    counts = []
    for packed in (False, True):
        ev: Any = _OneAnswer(packed)
        leaf_cache.drop_all()
        first, second = one_position_twice(which)
        seen = []
        for board in (first, first, second):
            before = _mcts_tree.leaf_cache_counters()
            run_gumbel_root_many_c(None, None, device="cpu", rng=np.random.default_rng(3), cfg=cfg, evaluator=ev, cboards=[board.copy()], leaf_cache_entries=4096)
            seen.append({k: x - before[k] for k, x in _mcts_tree.leaf_cache_counters().items()})
        assert seen[1]["hits"] == seen[1]["lookups"] > 0        # the same board again: all from the cache
        assert seen[2]["lookups"] == seen[1]["lookups"]
        assert seen[2]["hits"] == 0
        assert seen[2]["digest_rejects"] > 0
        counts.append(seen)
    assert counts[0] == counts[1]


def test_the_form_of_the_rows_is_in_the_name_of_the_network() -> None:
    """One net, one evaluator, and only what it is fed told otherwise: the cache must not take the answers of the one for the other's."""
    from chess_anti_engine.mcts.leaf_cache import network_identity, network_token

    _, ev = _evaluators()
    tokens = set()
    for packed in (True, False):
        ev.__dict__["_packed_rows"] = packed
        tokens.add(network_token(network_identity(ev)[1], policy_temp=1.0, transport="dense"))
    assert len(tokens) == 2


def test_a_search_with_another_input_is_refused() -> None:
    _, packed = _evaluators()
    board = [CBoard.from_board(chess.Board())]
    for change, said in (({"input_history_encoding": "lc0_root"}, "packed rows hold"), ({"input_extra_features": "v1"}, "packed rows hold"), ({"compute_relations": True}, "no relations")):
        given: dict[str, Any] = {"simulations": 4, "input_history_encoding": packed_row.HISTORY, "input_extra_features": packed_row.FEATURES, **change}
        cfg = GumbelConfig(**given)
        with pytest.raises(ValueError, match=said):
            run_gumbel_root_many_c(None, None, device="cpu", rng=np.random.default_rng(0), cfg=cfg, evaluator=packed, cboards=board)


@pytest.mark.parametrize(("buffer", "mode", "said"), [
    (np.empty((8, 166), np.int64), 1, "must be 2"), (np.empty((8, 166), np.int64), 0, "must be 2"), (np.empty((8, 165), np.int64), 2, "PACKED_ROW_WORDS"),
    (np.empty((8, 166), np.float32), 2, "PACKED_ROW_WORDS"), (np.empty((8, 166, 1), np.int64), 2, "4-D array")])
def test_the_c_search_refuses_a_buffer_that_it_would_read_otherwise(buffer: np.ndarray, mode: int, said: str) -> None:
    board, tree = CBoard.from_board(chess.Board()), _mcts_tree.MCTSTree()
    legal = [int(x) for x in legal_move_indices(chess.Board())]
    priors = np.full(4672, 1 / len(legal))
    root = tree.add_root(1, 0.0)
    tree.expand(root, np.array(legal, np.int32), np.full(len(legal), 1 / len(legal)))
    with pytest.raises(ValueError, match=said):
        tree.start_gumbel_sims([board], np.array([root], np.int32), [legal[:4]], [np.zeros(4672)], [priors], np.array([8], np.int32), np.zeros(1), 1.0, 50.0, 2.5, 1.2, True,
                               buffer, 0, 0, mode)


# ---------------------------------------------------------------- the check before the first game

def _starts(monkeypatch: pytest.MonkeyPatch, ev: DirectGPUEvaluator | None = None) -> dict[str, Any]:
    from chess_anti_engine.encoding.model_inputs import encode_positions_batch_for_model

    monkeypatch.setattr(cf, "programs", lambda: {"programs": 2, "breaks": 0, "from_disk": 0})
    exact = _net()
    ev = ev or _evaluator(PackedForward(exact), sizes=(4, 8))
    boards = collect_mod._start_positions([{"line": x} for x in LINES])
    planes = encode_positions_batch_for_model(exact, boards)
    return cf.start(ev, (4, 8), boards, planes, cf.exact_answers(exact, planes, "cpu", chunk=4))


def test_a_player_holds_the_rows_against_the_live_encoder_before_it_plays(monkeypatch: pytest.MonkeyPatch) -> None:
    got = _starts(monkeypatch)
    assert got["sizes"] == [4, 8]
    assert got["prior_mean"] < 0.002
    assert got["unpacked_positions"] == len(packed_check.boards()) > 400
    real = packed_row.encode_rows

    def planted(boards: Sequence[Any], out: np.ndarray | None = None) -> np.ndarray:
        words = real(boards, out)
        words[-1, 130] ^= 1 << 20     # one bit of one plane of the last position: far too little for the comparison of the answers
        return words
    monkeypatch.setattr(packed_row, "encode_rows", planted)
    with pytest.raises(cf.NotCompiled, match=r"the program for 4 rows does not make the live encoder's planes of packed rows: 1 of the \d+ boards of the check differ"):
        _starts(monkeypatch)


def test_its_programs_are_looked_at_before_their_first_answer_and_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before: on a card the memory is then that of the warm-up. Once: a process that stays has the same programs for the next net."""
    asked: list[tuple[str, int]] = []
    for name in ("unpacked", "evaluate_encoded"):
        real = getattr(DirectGPUEvaluator, name)
        monkeypatch.setattr(DirectGPUEvaluator, name, lambda self, x, name=name, real=real: asked.append((name, len(x))) or real(self, x))
    ev = _evaluator(PackedForward(_net()), sizes=(4, 8))
    first = _starts(monkeypatch, ev)
    assert list(dict.fromkeys(asked)) == [("unpacked", 4), ("evaluate_encoded", 4), ("unpacked", 8), ("evaluate_encoded", 8)]
    asked.clear()
    assert _starts(monkeypatch, ev)["unpacked_positions"] == first["unpacked_positions"]
    assert asked == [("evaluate_encoded", 4), ("evaluate_encoded", 8)]
    _starts(monkeypatch)        # another evaluator has programs of its own
    assert ("unpacked", 8) in asked


#: What a program could do wrong so that no opening shows it: words in, words out. En passant on the first file, a clock of 100, a repetition seven plies ago, a single right.
DAMAGE: dict[str, Any] = {
    "en passant": lambda w: torch.where((w >> 20) & 15 == 0, w ^ (1 << 20), w),
    "the clock": lambda w: torch.where((w >> 13) & 127 == 100, w - (1 << 13), w),
    "a repetition": lambda w: w & ~(1 << 7),
    "castling": lambda w: torch.where((w >> 8) & 15 == 4, w ^ (1 << 10), w),
}


@pytest.mark.parametrize("what", DAMAGE)
def test_the_check_looks_at_the_program_that_plays(monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    """The compiler gets one thing wrong, in one of the programs. The unpacking as it is written is right, and so is the C encoder."""
    def wrapped(net: Any) -> Any:
        def backend(graph: Any, _: Any) -> Any:
            def run(*args: Any) -> Any:
                return graph(*(torch.cat((a[:, :165], DAMAGE[what](a[:, 165:])), 1) if a.dtype == torch.int64 and a.shape == (8, packed_row.ROW_WORDS) else a for a in args))
            return run
        return torch.compile(net, backend=backend, dynamic=False, fullgraph=True)

    monkeypatch.setitem(globals(), "_wrapped", wrapped)
    boards = packed_check.boards()
    assert same_bits(unpacked(packed_row.encode_rows(boards)), planes_of(boards))
    with pytest.raises(cf.NotCompiled, match="the program for 8 rows does not make the live encoder's planes"):
        _starts(monkeypatch)


def test_a_player_that_stays_takes_the_next_net_in_the_same_form() -> None:
    _, packed = _evaluators(torch.float16)
    other, rows = _net(seed=8, num_layers=1), packed_row.encode_rows(played(1, 8, seed=15))
    before = packed.evaluate_encoded(rows)[0]
    assert cf.takes(packed, other) > 20
    after = packed.evaluate_encoded(rows)[0]
    assert not np.array_equal(before, after)
    fresh = _evaluator(PackedForward(other), sizes=(8,))
    assert after.tobytes() == fresh.evaluate_encoded(rows)[0].tobytes()
    packed.__dict__["_eager_graphs"] = None
    cf.counts_anew(packed)
    assert packed.packed_rows_run == 0


def test_the_programs_of_the_two_forms_are_not_taken_for_each_other(tmp_path: Path) -> None:
    """And without the setting the folder's key is the one of every run before, so nobody's programs are made anew by it."""
    assert cf.folder_key(False) == cf.cache_key()
    assert cf.folder_key(True).keys() - cf.cache_key().keys() == {"packed"}
    for filled in (False, True):
        folder = _filled(tmp_path / str(filled) / cf.CACHE, filled)
        assert cf.why_fill(folder, filled) is None
        assert cf.why_fill(folder) is None      # who names no form asks whether the folder is whole: a job, before its players load ahead
        assert str(cf.why_fill(folder, not filled)).startswith("it holds the programs of nets that are fed")


def _filled(folder: Path, packed: bool, finished: bool = True) -> Path:
    cf.empty_cache(folder, packed)
    (folder / "inductor").mkdir()
    (folder / "inductor/program").write_bytes(b"x")
    if finished:
        cf.mark_filled(folder, "a test", 1.0, packed)
    return folder


def _all_of(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("finished", [True, False], ids=["filled", "not finished, or a player missed a program"])
@pytest.mark.parametrize("shared", [False, True], ids=["its own", "shared with others"])
@pytest.mark.parametrize("asked", [True, False], ids=["a packed player", "a player with planes"])
def test_a_folder_of_the_other_form_is_refused_and_left_as_it_is(tmp_path: Path, asked: bool, shared: bool, finished: bool) -> None:
    """By the collect itself, before its first process: what other runs play with is not thrown away."""
    theirs = _filled(tmp_path / "others" / cf.CACHE, not asked, finished)
    run = tmp_path / "run"
    run.mkdir()
    if shared:
        (run / cf.CACHE).symlink_to(theirs)
    else:
        theirs = theirs.rename(run / cf.CACHE)
    was = _all_of(theirs)
    with pytest.raises(cf.NotCompiled, match="Nothing in it was touched: give this run a folder of its own"):
        _collect(tmp_path, _settings(packed_input=asked, eval_chunk_rows=96))
    assert _all_of(theirs) == was
    assert not (run / "gen_0001/collect/manifest.json").exists()


@pytest.mark.parametrize("helpers", [True, False], ids=["with helpers", "without"])
@pytest.mark.parametrize("asked", [True, False], ids=["a packed player", "a player with planes"])
def test_a_player_that_loads_ahead_is_refused_by_the_folder_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: bool, helpers: bool) -> None:
    """No collect has looked at the folder for it. In the folder's own form it gets its net as before; here that is traced and not compiled. With torch's own
    compiler: tests/test_players_stay.py, in both forms."""
    theirs, run = _filled(tmp_path / "others" / cf.CACHE, not asked), tmp_path / "run"
    run.mkdir()
    (run / cf.CACHE).symlink_to(theirs)
    checkpoint, was, compiles = _checkpoint(tmp_path / "net.pt", 1), _all_of(theirs), torch.compile

    def loads(packed: bool, with_helpers: bool) -> Any:
        spec: Any = SimpleNamespace(settings=_settings(eval_chunk_rows=96, forward_helpers=with_helpers, packed_input=packed), checkpoint=str(checkpoint), run_dir=str(run),
                                    openings=tuple({"line": x} for x in LINES))
        return collect_mod._own_network(spec, SimpleNamespace(volatility_q_scale=0.0, volatility_fpu=0.0))

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(theirs.resolve() / "inductor"))
    monkeypatch.setattr(torch, "compile", lambda net, **k: compiles(net, backend=lambda graph, _: graph, **k))
    monkeypatch.setattr(cf, "programs", lambda: {"programs": 2, "breaks": 0, "from_disk": 0})
    with torch._dynamo.config.patch(suppress_errors=False, recompile_limit=64, fail_on_recompile_limit_hit=True):    # what ``compiled`` sets; the tests after this one have the old ones
        with pytest.raises(cf.NotCompiled, match="Nothing in it was touched: give this run a folder of its own"):
            loads(asked, helpers)
        assert _all_of(theirs) == was
        _, evaluator, _, record = loads(not asked, True)
    assert packed_row.takes_packed_rows(evaluator) is not asked
    assert record["sizes"] == [64, 96]
    assert _all_of(theirs) == was


def test_a_folder_of_its_own_form_is_filled_anew_as_ever(tmp_path: Path) -> None:
    """Also one of which a player removed the mark of a whole fill, and an empty one, which is nobody's."""
    for packed in (False, True):
        folder = _filled(tmp_path / str(packed) / cf.CACHE, packed)
        (folder / cf.FILLED).unlink()
        assert cf.why_fill(folder, packed) == "the last fill did not finish, or a player missed a program"
        cf.empty_cache(folder, packed)
        assert set(_all_of(folder)) == ({cf.PACKED_MARK} if packed else set())
        (tmp_path / f"empty{packed}" / cf.CACHE).mkdir(parents=True)
        cf.empty_cache(tmp_path / f"empty{packed}" / cf.CACHE, packed)


# ---------------------------------------------------------------- the collect

#: What a clock gives, where a run lies, and what the setting itself changes in the record.
APART = {"wall_seconds", "active_seconds", "started_at", "games_per_hour", "rows_per_second", "slowest_process_wall_seconds", "slowest_process_active_seconds",
         "written_unix", "start_s", "seconds", "packed_input_realised", "packed_rows_run", "collect_dir", "unpacked_positions"}


def _steady(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _steady(v) for k, v in x.items() if k not in APART}
    return [_steady(v) for v in x] if isinstance(x, list) else x


def test_a_collect_plays_the_same_games_and_writes_the_same_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real thing on the processor: torch's own compiler, a spawned player, the leaf cache of the line. The rows for training are byte for byte the same."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    made = []
    for asked in (False, True):
        at = tmp_path / str(asked)
        at.mkdir()
        settings = _settings(eval_chunk_rows=96, collect_procs=1, games=4, sims=16, fast_sims=4, full_prob=0.5, tree_reuse=False, repetition_draw="in_tree_twofold",
                             gumbel_leaf_cache_entries=4096, drop_unread=True, packed_input=asked)
        stats, gen = _collect(at, settings)
        made.append(SimpleNamespace(stats=stats, gen=gen, digest={k: x for k, x in content_digest(gen).items() if k != "collect_dir"}))
    off, on = made
    assert on.digest == off.digest
    assert (on.gen / "games.jsonl").read_bytes() == (off.gen / "games.jsonl").read_bytes()
    assert _steady(on.stats) == _steady(off.stats)
    assert on.stats["rows"] > 20
    assert on.stats["leaf_cache"] == off.stats["leaf_cache"]
    assert on.stats["leaf_cache"]["hits"] > 0
    for record in (json.dumps(off.stats), (off.gen / "manifest.json").read_text()):
        assert '"packed_' not in record     # no such key; the bare word may stand in the command that the manifest names
    for x in (on.stats, *on.stats["procs"]):
        assert x["packed_input_realised"] is True
        assert x["packed_rows_run"] > 100
    assert on.stats["packed_rows_run"] == sum(p["packed_rows_run"] for p in on.stats["procs"])
    assert [["unpacked_positions" in p["compiled_forward"] for p in x.stats["procs"]] for x in made] == [[False], [True]]
    assert json.loads((on.gen / "manifest.json").read_text())["config"]["settings"]["packed_input"] is True


def _plays_here(monkeypatch: pytest.MonkeyPatch, packed: bool) -> None:
    """A collect of one player in this process, with a net of its own that is traced and not compiled."""
    def network(spec: Any, *_: Any) -> Any:
        net = _wrapped((PackedForward if packed else FastForward)(_net(num_layers=1)))
        return net, collect_mod._evaluator(net, spec.settings), "cpu", {"sizes": [64, 96], "programs": 2, "from_disk": 2, "breaks": 0, "prior_mean": 0.0, "value_mean": 0.0}

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(collect_mod, "_own_network", network)
    monkeypatch.setattr(collect_mod, "_fill_forward_cache", lambda _: None)
    monkeypatch.setattr(collect_mod, "_run_procs", lambda specs: [collect_mod._play_proc(specs[0])])
    monkeypatch.setattr(cf, "finish", lambda *_: None)


@pytest.mark.parametrize("kill", ["flush_before_commit", "before_done"])
def test_a_killed_player_goes_on_as_one_with_planes_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill: str) -> None:
    """``before_done``: all its games were played. Its net answers nothing when it starts again, and the run check knows that from the record."""
    made = []
    for asked in (False, True):
        at = tmp_path / str(asked)
        at.mkdir()
        _plays_here(monkeypatch, asked)
        settings = _settings(eval_chunk_rows=96, collect_procs=1, games=4, sims=4, max_plies=14, rows_per_shard=4, tree_reuse=False, repetition_draw="in_tree_twofold", gumbel_leaf_cache_entries=4096,
                             drop_unread=True, packed_input=asked)
        with monkeypatch.context() as mp:
            KILLS[kill](mp)
            with pytest.raises(Killed):
                _collect(at, settings)
        stats, gen = _collect(at, settings)
        made.append(SimpleNamespace(stats=stats, digest={k: x for k, x in content_digest(gen).items() if k != "collect_dir"}))
    off, on = made
    assert on.digest == off.digest
    assert _steady(on.stats) == _steady(off.stats)
    player = on.stats["procs"][0]
    assert [x["kept_games"] > 0 for x in player["resumes"]] == [True]
    assert player["packed_input_realised"] is True
    assert (player["games_this_attempt"] == 0) is (kill == "before_done") is run_checks.nothing_left(player)
    assert (player["packed_rows_run"] == 0) is (kill == "before_done") is (player["unread_dropped"]["turns"] == 0)
    assert run_checks.packed_rows_sent("A", on.stats) == player["packed_rows_run"]


@pytest.mark.parametrize("asked", [False, True])
def test_a_player_whose_net_is_fed_otherwise_ends_before_its_first_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asked: bool) -> None:
    """Asked for and not done, or done and not asked for. It leaves no game that a later try with the right net would keep and seal as its own."""
    _plays_here(monkeypatch, not asked)
    settings, gen = _settings(collect_procs=1, games=2, sims=4, max_plies=14, rows_per_shard=4, eval_chunk_rows=96, packed_input=asked), tmp_path / "run/gen_0001/collect"
    for _ in range(2):
        with pytest.raises(ValueError, match=f"--packed-input is {asked}, but its net {'does not take' if asked else 'takes'} them"):
            _collect(tmp_path, settings)
        assert not (gen / "manifest.json").exists()
        assert not [p for p in gen.rglob("*") if p.name.startswith("shard_") or (p.name == "games.jsonl" and p.read_text())]
    _plays_here(monkeypatch, asked)
    player = _collect(tmp_path, settings)[0]["procs"][0]
    assert (player["games"], player["games_this_attempt"]) == (2, 2)
    assert (player.get("packed_rows_run", 0) > 0) is asked


def test_a_player_whose_net_was_given_no_packed_row_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Counted where they go to the net, and looked at after the last game."""
    _plays_here(monkeypatch, True)
    monkeypatch.setattr(DirectGPUEvaluator, "packed_rows_run", 0)
    with pytest.raises(ValueError, match="--packed-input is True, but its net takes them and was given 0"):
        _collect(tmp_path, _settings(collect_procs=1, games=2, sims=4, max_plies=14, eval_chunk_rows=96, packed_input=True))
    assert not (tmp_path / "run/gen_0001/collect/manifest.json").exists()


def test_a_record_that_does_not_show_the_setting_is_not_kept_or_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    off, run, specs = _settings(collect_procs=1, games=2, forward_form="module"), collect_mod._run_procs, []

    def damaged(given: list[Any]) -> list[dict[str, Any]]:
        specs.extend(given)
        records = run(given)
        records[0]["packed_input_realised"] = True
        (given[0].proc_dir / collect_mod.PROC_DONE).write_text(json.dumps(records[0]))
        return records
    monkeypatch.setattr(collect_mod, "_run_procs", damaged)
    with pytest.raises(ValueError, match="disagrees with --packed-input"):
        _collect(tmp_path, off)
    state, done, why = collect_mod._spec_state(specs[0])
    assert (state, done) == ("damaged", None)
    assert str(why).endswith("disagrees with --packed-input")
    assert collect_mod._spec_state(replace(specs[0], settings=replace(off, packed_input=True)))[0] == "finished"


# ---------------------------------------------------------------- the setting

def test_off_leaves_every_record_as_it_was(tmp_path: Path) -> None:
    off, on, starts = _settings(), _settings(packed_input=True), tmp_path / "x"
    starts.write_text("")
    assert collect_mod.CollectSettings(games=2).packed_input is False
    assert COLLECT_SETTINGS_ADDED_SINCE["packed_input"] is simple_rl_loop.ADDED_SINCE_PINNING["packed_input"] is collect_mod.COLLECT_OFF_SETTINGS["packed_input"] is False
    old, new = (collect_mod._plan(s, 1, starts, [], None) for s in (off, on))
    assert "packed_input" not in json.dumps(old)
    assert new["settings"] == {**old["settings"], "packed_input": True}
    assert asdict(off) == {**off.recorded_settings(), **{k: v for k, v in collect_mod.COLLECT_OFF_SETTINGS.items() if k not in off.recorded_settings()}}
    assert settings_diff({"config": old}, off) == settings_diff({"config": new}, on) == {}
    assert settings_diff({"config": old}, on) == {"packed_input": {"source": False, "arm": True}}


@pytest.mark.parametrize(("change", "said"), [({"packed_input": 1}, "must be true or false"), ({"forward_form": "module"}, "needs a compiled --forward-form")])
def test_what_it_does_not_go_with_is_refused(change: dict[str, Any], said: str) -> None:
    collect_mod.validate_settings(_settings(packed_input=True))
    with pytest.raises(ValueError, match=said):
        collect_mod.validate_settings(_settings(**{"packed_input": True, **change}))


def test_the_loop_has_an_option_for_it_and_pins_it(tmp_path: Path) -> None:
    without, asked = _args(), _args("--packed-input")
    assert simple_rl_loop.collect_settings(without).packed_input is False
    assert simple_rl_loop.collect_settings(asked).packed_input is True
    path = tmp_path / simple_rl_loop.RUN_CONFIG
    simple_rl_loop.check_run_config(without, tmp_path)
    assert "packed_input" not in json.loads(path.read_text())["settings"]
    with pytest.raises(SystemExit, match="packed_input"):
        simple_rl_loop.check_run_config(asked, tmp_path)
    path.unlink()
    simple_rl_loop.check_run_config(asked, tmp_path)
    assert json.loads(path.read_text())["settings"]["packed_input"] is True


def test_a_run_table_names_it_beside_a_compiled_forward() -> None:
    table = json.loads(json.dumps(importlib.import_module("scripts.runs.ly").TABLE))
    table["run_change"]["packed_input"] = True
    assert run_table.Table(table).run_change["packed_input"] is True
    for change in ({"packed_input": 1}, {"forward_form": "module", "forward_helpers": True}):
        bad = {**table, "run_change": {**table["run_change"], **change}, **({"seal_beside_ends": False} if "forward_form" in change else {})}
        with pytest.raises(ValueError, match="packed_input"):
            run_table.Table(bad)


KILLED = {"resumes": [{"kept_games": 2}]}


@pytest.mark.parametrize(("sent", "total", "passes", "second"), [
    ((5, 7), 12, True, {}), ((5, 0), 5, False, {}), ((5, None), 5, False, {}), ((5, 7), 11, False, {}),
    ((5, 0), 5, True, {**KILLED, "games_this_attempt": 0}),         # started again when all its games were played
    ((5, 0), 5, False, {**KILLED, "games_this_attempt": 1}), ((5, 0), 5, False, {"resumes": [], "games_this_attempt": 0}),
    ((5, None), 5, False, {**KILLED, "games_this_attempt": 0})])
def test_the_check_of_a_run_refuses_players_that_do_not_show_it(sent: tuple[Any, ...], total: int, passes: bool, second: dict[str, Any]) -> None:
    procs = [{} if n is None else {"packed_rows_run": n} for n in sent]
    procs[1] |= second
    with contextlib.nullcontext() if passes else pytest.raises(Exception, match="were to feed the net packed rows"):
        run_checks.packed_rows_sent("A", {"packed_rows_run": total, "procs": procs})


@pytest.mark.parametrize(("second", "passes"), [({}, False), ({**KILLED, "games_this_attempt": 0}, True), ({**KILLED, "games_this_attempt": 1}, False), ({"games_this_attempt": 0}, False)])
def test_a_player_with_nothing_left_to_play_left_nothing_out_either(second: dict[str, Any], passes: bool) -> None:
    stats = {"unread_dropped": {"turns": 9}, "procs": [{"unread_dropped": {"turns": 9}}, {"unread_dropped": {"turns": 0}, **second}]}
    with contextlib.nullcontext() if passes else pytest.raises(Exception, match="were to leave out what nothing reads"):
        assert run_checks.unread_left_out("A", stats) == {"turns": 9}
