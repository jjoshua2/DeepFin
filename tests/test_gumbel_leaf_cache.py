"""The cross-ply leaf cache must change the rows the network sees and nothing else.

``LeafEvalCache`` (``_mcts_tree.c``) answers a Gumbel leaf whose encoded input the same network evaluated
earlier; ``mcts/leaf_cache.py`` keeps one per network and binds it to the network's identity on every search.
A hit keeps its place in its batch and only loses its row, so with an evaluator that gives a row the same
output in any batch the search with the cache is the search without it, at every target batch.

Driven on CPU through the real C search with a stub whose output is a pure function of the row's bytes (and
of the stub's net "version"), over several plies with fresh roots each ply, as the collect searches
(``tree_reuse`` off). The token's view of real torch models and evaluators is tested on CPU torch.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
from collections.abc import Iterator
from typing import Any, cast

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.mcts import gumbel_c, leaf_cache
from chess_anti_engine.mcts._mcts_tree import LeafEvalCache, MCTSTree, leaf_cache_counters
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE, index_to_move

# Quiet openings and middlegames, plus small endgames for the tablebase probe (no castling rights): 3-man
# ones and 4-man ones, so a probe at max_pieces 4 meets leaves at exactly its limit.
_FENS = (
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQK2R w KQkq - 0 6",
    "8/5k2/8/3K4/8/8/4P3/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/8/4k3/8/2R5/8/4K3/8 w - - 0 1",
    "8/8/4k3/8/2R5/8/4KP2/8 w - - 0 1",
    "8/2k5/8/8/8/3K4/3PP3/8 w - - 0 1",
)
# Production probes 6-man Syzygy: 6-man positions for a probe at max_pieces 6.
_SIX_MAN_FENS = (
    "8/5k2/3pp3/8/8/2K5/3PP3/8 w - - 0 1",
    "6k1/5pp1/8/8/8/8/5PP1/6K1 w - - 0 1",
    "4k3/8/8/3r4/8/2B5/3PP3/4K3 w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
)
_CAPACITY = 16_384


class _Rows:
    """The ``.numpy()`` surface of the async / in-place evaluator outputs."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def __getitem__(self, s: Any) -> _Rows:
        return _Rows(self.a[s])

    def numpy(self) -> np.ndarray:
        return self.a


class _RowNet:
    """A network whose output for a row depends only on the row's bytes and ``version``. Declares no identity.

    ``transport`` picks the leaf path the C search takes: "copy" (``evaluate_encoded``), "inplace" (the
    collect's ``DirectGPUEvaluator`` slot API), "legal_bf16" (compact policy) or "pipeline" (the 2-group
    path, >= 64 boards with no caller tree). ``policy_planes`` > 0 seeds the policy from the first that many
    planes of the row only (the WDL still from the whole row). The net state lives in a dict, so it is not
    one of the evaluator settings the cache token reads.
    """

    def __init__(self, transport: str, version: int = 1, *, frozen_identity: int | None = None,
                 policy_planes: int = 0) -> None:
        self.transport = transport
        self.net: dict[str, Any] = {"version": version, "frozen": frozen_identity}
        self.policy_planes = policy_planes
        self.supports_legal_bf16 = transport == "legal_bf16"
        self.wants_unpadded_leaf_rows = True
        self.supports_inplace_api = transport in ("inplace", "pipeline")
        if self.supports_inplace_api:
            self.n_slots = 2
            self._max_batch = 4096
            self._bufs = [np.zeros((4096, 175, 8, 8), np.float32) for _ in range(2)]

    @property
    def version(self) -> int:
        return int(self.net["version"])

    @version.setter
    def version(self, value: int) -> None:
        self.net["version"] = value

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = int(x.shape[0])
        flat = np.ascontiguousarray(x).reshape(n, -1)
        pol = np.empty((n, POLICY_SIZE), np.float32)
        wdl = np.empty((n, 3), np.float32)
        tag = bytes([self.version])
        cut = self.policy_planes * 64
        for i in range(n):
            row = flat[i].tobytes()
            seed = hashlib.blake2b((flat[i][:cut].tobytes() if cut else row) + tag, digest_size=8).digest()
            pol[i] = np.random.default_rng(int.from_bytes(seed, "little")).standard_normal(POLICY_SIZE) * 2.0
            seed = hashlib.blake2b(row + tag + b"wdl", digest_size=8).digest()
            wdl[i] = np.random.default_rng(int.from_bytes(seed, "little")).standard_normal(3)
        return pol, wdl

    def evaluate_encoded(self, x: np.ndarray, relations: Any = None, **_kw: Any) -> tuple[np.ndarray, np.ndarray]:
        del relations  # the protocol's keyword; refused with the cache on
        return self._eval(x)

    def evaluate_encoded_async(self, x: np.ndarray, relations: Any = None, **_kw: Any) -> tuple[_Rows, _Rows, None]:
        del relations
        pol, wdl = self._eval(x)
        return _Rows(pol), _Rows(wdl), None

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._bufs[slot][:bsz]

    def evaluate_inplace(self, bsz: int, *, slot: int = 0, **_kw: Any) -> tuple[np.ndarray, np.ndarray]:
        return self._eval(self._bufs[slot][:bsz])

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, **_kw: Any) -> tuple[_Rows, _Rows, None]:
        pol, wdl = self._eval(self._bufs[slot][:bsz])
        return _Rows(pol), _Rows(wdl), None

    def evaluate_legal_bf16(self, x: np.ndarray, legal_flat: np.ndarray,
                            legal_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pol, wdl = self._eval(x)
        offs = np.concatenate([[0], np.cumsum(legal_counts)]).astype(np.int64)
        out = np.empty(int(offs[-1]), np.uint16)
        for i in range(len(legal_counts)):
            bits = pol[i, legal_flat[offs[i]:offs[i + 1]]].view(np.uint32)
            out[offs[i]:offs[i + 1]] = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return out, wdl


class _RowStub(_RowNet):
    """``_RowNet`` declaring its version as the network identity (or a frozen value, for the control that
    shows a swap the identity cannot see IS served stale)."""

    @property
    def leaf_cache_identity(self) -> int:
        frozen = self.net["frozen"]
        return self.version if frozen is None else int(frozen)


class _Probe:
    """A deterministic stand-in tablebase: overrides the WDL of every leaf it is handed, solves some."""

    def __init__(self, max_pieces: int = 4) -> None:
        self.max_pieces = max_pieces
        self.seen: list[str] = []

    def apply(self, leaves: list[Any], wdl: np.ndarray, indices: Any = None, solved_out: Any = None) -> None:
        for k, cb in enumerate(leaves):
            fen = cb.fen()
            self.seen.append(fen)
            h = int(hashlib.blake2b(fen.encode(), digest_size=2).hexdigest(), 16)
            row = k if indices is None else int(indices[k])
            wdl[row] = np.array(((3.0, 0.0, -3.0), (0.0, 3.0, 0.0), (-3.0, 0.0, 3.0))[h % 3], np.float32)
            if solved_out is not None and h % 5 == 0:
                solved_out[k] = 2


def _men(fen: str) -> int:
    return sum(ch.isalpha() for ch in fen.split()[0])


def _counters() -> dict[str, int]:
    return {k: int(v) for k, v in leaf_cache_counters().items()}


def _delta(before: dict[str, int]) -> dict[str, int]:
    after = _counters()
    return {k: after[k] - before[k] for k in after}


def _plies(ev: _RowNet, *, entries: int, target_batch: int, vloss: int, plies: int = 4,
           probe: _Probe | None = None, versions: list[int] | None = None, fens: tuple[str, ...] = _FENS,
           cfg: GumbelConfig | None = None) -> Iterator[tuple[Any, ...]]:
    """Play ``plies`` plies from ``fens`` with fresh roots each ply; yield what each search returned."""
    boards = [chess.Board(f) for f in (fens * 11 if ev.transport == "pipeline" else fens)]
    if cfg is None:
        cfg = GumbelConfig(simulations=48, topk=8, temperature=0.0, add_noise=False, full_tree=True)
    for ply in range(plies):
        if versions is not None:
            ev.version = versions[ply]
        tree = None if ev.transport == "pipeline" else MCTSTree()
        out = gumbel_c.run_gumbel_root_many_c(
            None, boards, device="cpu", rng=np.random.default_rng(100 + ply), cfg=cfg, evaluator=ev,
            target_batch=target_batch, vloss_weight=vloss, tree=tree, tb_probe=probe, leaf_cache_entries=entries)
        probs, actions, values, _masks, rtree, root_ids = out[:6]
        visits = []
        for rid in root_ids:
            if rid >= 0:
                acts, vis, qs = rtree.get_children_q(int(rid), 0.0)
                visits.append((np.asarray(acts).tolist(), np.asarray(vis).tolist(), np.asarray(qs).tolist()))
        yield ([np.asarray(p).tobytes() for p in probs], [int(a) for a in actions],
               [float(v) for v in values], visits)
        nxt = []
        for b, a in zip(boards, actions):
            move = index_to_move(int(a), b) if int(a) >= 0 else None
            if move is None or move not in b.legal_moves:
                nxt.append(b)
                continue
            b2 = b.copy()
            b2.push(move)
            nxt.append(b if b2.is_game_over() else b2)
        boards = nxt


def _run(transport: str, entries: int, **kw: Any) -> tuple[list[tuple[Any, ...]], int, dict[str, int]]:
    """``(results, rows the evaluator was handed, counter deltas)`` of one multi-ply run."""
    rows_before = gumbel_c.forward_counts()[1]
    before = _counters()
    results = list(_plies(_RowStub(transport, version=kw.pop("version", 1)), entries=entries, **kw))
    return results, gumbel_c.forward_counts()[1] - rows_before, _delta(before)


@pytest.mark.parametrize("vloss", [0, 1])
@pytest.mark.parametrize("target_batch", [0, 1, 100])
@pytest.mark.parametrize("transport", ["copy", "inplace", "legal_bf16"])
def test_the_search_is_identical_with_the_cache_on(transport: str, target_batch: int, vloss: int) -> None:
    """Probabilities, actions, values and every root child's visits and Q, ply by ply. Non-vacuous: the
    cache answered leaves, and exactly those leaves' rows disappeared from what the evaluator saw."""
    off, rows_off, d_off = _run(transport, 0, target_batch=target_batch, vloss=vloss)
    on, rows_on, d_on = _run(transport, _CAPACITY, target_batch=target_batch, vloss=vloss)
    assert on == off
    assert set(d_off.values()) == {0}, "the cache-off search touched the cache counters"
    assert d_on["hits"] > 0.05 * d_on["leaves"], d_on
    assert rows_off - rows_on == d_on["hits"]
    # Every cacheable leaf is looked up once; a miss is written once (no token change mid-run).
    assert d_on["leaves"] == d_on["lookups"] + d_on["skipped_tb"] + d_on["skipped_wide"]
    assert d_on["lookups"] == d_on["hits"] + d_on["inserts"]


@pytest.mark.parametrize("vloss", [0, 1])
@pytest.mark.parametrize("target_batch", [0, 1])
@pytest.mark.parametrize("rule", ["puct_interior", "interior_raw_value"])
def test_the_search_is_identical_under_the_interior_rules(rule: str, target_batch: int, vloss: int) -> None:
    """The rule below the root is a collect setting now: PUCT below the root (full_tree False) and the
    Gumbel descent completing from the network value (interior_raw_value)."""
    base = GumbelConfig(simulations=48, topk=8, temperature=0.0, add_noise=False)
    cfg = (dataclasses.replace(base, full_tree=False, c_puct=1.7, fpu_reduction=0.4) if rule == "puct_interior"
           else dataclasses.replace(base, full_tree=True, interior_raw_value=True))
    off, rows_off, _ = _run("inplace", 0, target_batch=target_batch, vloss=vloss, cfg=cfg)
    on, rows_on, d_on = _run("inplace", _CAPACITY, target_batch=target_batch, vloss=vloss, cfg=cfg)
    assert on == off
    assert d_on["hits"] > 0, d_on
    assert rows_off - rows_on == d_on["hits"]


@pytest.mark.parametrize("target_batch", [0, 1])
def test_the_pipelined_two_tree_path_is_identical_too(target_batch: int) -> None:
    off, rows_off, _ = _run("pipeline", 0, target_batch=target_batch, vloss=1, plies=3)
    on, rows_on, d_on = _run("pipeline", _CAPACITY, target_batch=target_batch, vloss=1, plies=3)
    assert on == off
    assert d_on["hits"] > 0
    assert rows_off - rows_on == d_on["hits"]


@pytest.mark.parametrize("target_batch", [0, 1])
@pytest.mark.parametrize(("max_pieces", "fens"), [(4, _FENS), (6, _SIX_MAN_FENS)], ids=["4-man", "6-man"])
def test_tablebase_eligible_leaves_are_never_answered_by_the_cache(
        max_pieces: int, fens: tuple[str, ...], target_batch: int) -> None:
    """The probe overrides the WDL of every eligible leaf (by ROW index). The cache must leave every such
    leaf in the batch, and the rows the probe is told must be the rows it overrides. Leaves at EXACTLY the
    probe's max_pieces are eligible (production probes 6-man Syzygy), and the test makes sure it meets them."""
    results = {}
    for entries in (0, _CAPACITY):
        probe = _Probe(max_pieces)
        before = _counters()
        results[entries] = (list(_plies(_RowStub("inplace"), entries=entries, target_batch=target_batch, vloss=1,
                                        probe=probe, fens=fens)), sorted(probe.seen), _delta(before))
    (off, seen_off, _), (on, seen_on, d_on) = results[0], results[_CAPACITY]
    assert seen_on, "the probe saw no leaf: the test proves nothing"
    assert any(_men(f) == max_pieces for f in seen_off), "no leaf at exactly max_pieces reached the probe"
    assert seen_on == seen_off, "a different set of leaves reached the tablebase probe"
    assert on == off
    assert d_on["skipped_tb"] > 0
    assert d_on["hits"] > 0


def test_a_net_swap_never_serves_the_previous_nets_results() -> None:
    """Version 1 for three plies, then version 2 (different outputs for every row). A version-1 answer
    served after the swap changes the search; the cache must empty itself instead (one clear)."""
    versions = [1, 1, 1, 2, 2, 2]
    off, _, _ = _run("inplace", 0, target_batch=1, vloss=1, plies=6, versions=versions)
    on, _, d_on = _run("inplace", _CAPACITY, target_batch=1, vloss=1, plies=6, versions=versions)
    assert on == off
    assert d_on["clears"] == 1
    assert d_on["hits"] > 0
    # Control: the same swap with the declared identity frozen at 1 DOES change the search, so the test
    # above can fail (the stale answers exist and would be served).
    stale = list(_plies(_RowStub("inplace", frozen_identity=1), entries=_CAPACITY, target_batch=1, vloss=1,
                        plies=6, versions=versions))
    assert stale != off


def test_weights_changed_empties_the_cache_of_a_declared_network() -> None:
    """The explicit contract, for an evaluator whose declared identity cannot see a swap (frozen): calling
    ``weights_changed`` between the searches is what keeps the swap from being served stale."""
    versions = [1, 1, 1, 2, 2, 2]
    off, _, _ = _run("inplace", 0, target_batch=1, vloss=1, plies=6, versions=versions)
    ev = _RowStub("inplace", frozen_identity=1)
    before = _counters()
    got = []
    for ply, result in enumerate(_plies(ev, entries=_CAPACITY, target_batch=1, vloss=1, plies=6,
                                        versions=versions)):
        got.append(result)
        if ply == 2:
            ev.version = 2  # the swap the identity cannot see, then the declaration
            assert leaf_cache.weights_changed(ev) >= 1
    assert got == off
    assert _delta(before)["clears"] >= 1


class _Wrapper:
    """A minimal evaluator in front of a torch model (the identity walk reaches ``model``)."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model


def _token(ev: object) -> int:
    return leaf_cache.network_token(leaf_cache.network_identity(ev)[1], policy_temp=1.0, transport="dense")


def _small_net() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 3)).eval()


def test_the_identity_follows_the_model_weights() -> None:
    """For a real torch model: an in-place weight load, or another model object, is another identity."""
    net = torch.nn.Linear(4, 3)
    ev = _Wrapper(net)
    owner, ident = leaf_cache.network_identity(ev)
    assert owner is net
    token = leaf_cache.network_token(ident, policy_temp=1.0, transport="dense")
    assert token == _token(ev)
    assert token != leaf_cache.network_token(ident, policy_temp=1.5, transport="dense")
    assert token != leaf_cache.network_token(ident, policy_temp=1.0, transport="legal_bf16")
    with torch.no_grad():
        net.load_state_dict({k: v + 1.0 for k, v in net.state_dict().items()})
    assert _token(ev) != token
    cache = leaf_cache.cache_for(net, 64)
    assert leaf_cache.cache_for(net, 64) is cache
    ev.model = torch.nn.Linear(4, 3)
    owner2, _ = leaf_cache.network_identity(ev)
    assert owner2 is ev.model
    assert leaf_cache.cache_for(owner2, 64) is not cache
    frozen = torch.nn.Linear(4, 3)
    with torch.inference_mode():
        frozen.register_buffer("stats", torch.zeros(3))  # an inference tensor keeps no version counter
    with pytest.raises(ValueError, match="inference-mode"):
        leaf_cache.network_identity(_Wrapper(frozen))


def _data_copy(net: torch.nn.Module) -> None:
    for p in net.parameters():
        p.data.copy_(p.data * 0.5 + 0.1)


def _data_mul(net: torch.nn.Module) -> None:
    for p in net.parameters():
        p.data.mul_(0.9)


def _ema_lerp(net: torch.nn.Module) -> None:
    other = _small_net()
    with torch.no_grad():
        for p, q in zip(net.parameters(), other.parameters()):
            q.add_(1.0)
            p.data.lerp_(q.data, 0.01)


def _fused_adamw(net: torch.nn.Module) -> None:
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, fused=True)
    net(torch.randn(4, 8)).sum().backward()
    opt.step()


def _train_mode(net: torch.nn.Module) -> None:
    net.train()


def _declared_only(net: torch.nn.Module) -> None:
    leaf_cache.weights_changed(net)


@pytest.mark.parametrize("change", [_data_copy, _data_mul, _ema_lerp, _fused_adamw, _train_mode, _declared_only],
                         ids=lambda f: f.__name__.strip("_"))
def test_changes_the_version_counter_misses_still_change_the_token(change: Any) -> None:
    """The review's gaps: ``.data`` writes (the EMA ``p.data.lerp_`` idiom included) and fused optimizer
    steps leave ``_version`` alone, and ``train()`` changes outputs without touching a tensor. Each must
    give another token; so must an explicit ``weights_changed`` with no change the backstop can see."""
    net = _small_net()
    ev = _Wrapper(net)
    versions = [int(p._version) for p in net.parameters()]
    before = _token(ev)
    assert _token(ev) == before
    change(net)
    if change in (_data_copy, _data_mul, _ema_lerp):
        assert [int(p._version) for p in net.parameters()] == versions, "the version counter moved: not a gap"
    assert _token(ev) != before


def test_every_evaluator_setting_enters_the_token_and_counters_do_not() -> None:
    """``DirectGPUEvaluator`` (built on CPU): every plain attribute but its declared counters is part of the
    token (``_input_bf16`` included), a forward that bumps the counters leaves the token alone, and every
    declared counter exists (a stale list would let a renamed counter into the token)."""
    from chess_anti_engine.encoding import input_plane_count
    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.model import build_model
    from tests.simple_rl_helpers import tiny_model_config

    torch.manual_seed(0)
    model = build_model(tiny_model_config()).eval()
    ev = DirectGPUEvaluator(model, device="cpu", max_batch=8, use_amp=False, n_slots=1, cuda_graphs=False,
                            forward_chunk_rows=4)
    volatile = leaf_cache._volatile(DirectGPUEvaluator)
    assert volatile <= set(vars(ev)), sorted(volatile - set(vars(ev)))
    assert "_stream" in volatile, "the base class's list must reach the subclass"
    settings = dict(leaf_cache._settings(ev))
    plain = {k for k, v in vars(ev).items() if v is not None and isinstance(v, leaf_cache._SETTING_TYPES)}
    assert set(settings) == plain - volatile
    assert {"_input_bf16", "_legal_bf16", "_use_amp", "_amp_dtype", "device"} <= set(settings)
    before = _token(ev)
    planes = input_plane_count(str(getattr(model, "input_extra_features", "v2_threats")))
    ev.evaluate_encoded(np.zeros((8, planes, 8, 8), np.float32))  # 8 rows > 4 a chunk: chunk counters move
    assert ev.forward_chunk_stats["chunked_forwards"] == 1, "the counters did not move: the check proves nothing"
    assert _token(ev) == before
    ev._input_bf16 = not ev._input_bf16
    assert _token(ev) != before


class _FakeStream:
    """What ``torch.cuda.Stream`` is to the token: an object that is not a plain value."""


def test_a_stream_made_by_the_first_async_forward_keeps_the_token_and_the_hits(
        caplog: pytest.LogCaptureFixture) -> None:
    """On CUDA ``_stream`` is None at construction and a Stream after the first async forward, which in the
    collect happens during the first search. That must not change the token: no clear, the hits survive, and
    no "changed between two searches" warning. Simulated on CPU (no stream is ever made there) by setting it
    after the first search, on a real ``DirectGPUEvaluator`` searching a real model."""
    from chess_anti_engine.inference import DirectGPUEvaluator, LocalModelEvaluator
    from chess_anti_engine.model import build_model
    from tests.simple_rl_helpers import tiny_model_config

    torch.manual_seed(0)
    model = build_model(tiny_model_config()).eval()
    for cls in (LocalModelEvaluator, DirectGPUEvaluator):
        plain_ev = cls(model, device="cpu", use_amp=False)
        before = _token(plain_ev)
        plain_ev._stream = _FakeStream()  # pyright: ignore[reportAttributeAccessIssue]
        assert _token(plain_ev) == before, cls.__name__
    ev = DirectGPUEvaluator(model, device="cpu", max_batch=4096, use_amp=False, n_slots=2)
    cfg = GumbelConfig(simulations=32, topk=8, temperature=0.0, add_noise=False, full_tree=True,
                       input_history_encoding=getattr(model, "input_history_encoding", "lc0"),
                       input_extra_features=getattr(model, "input_extra_features", "v1"))
    boards = [chess.Board(f) for f in _FENS[:3]]
    before = _counters()
    with caplog.at_level(logging.WARNING, logger=leaf_cache.__name__):
        for ply in range(3):
            out = gumbel_c.run_gumbel_root_many_c(None, boards, device="cpu", rng=np.random.default_rng(ply),
                                                  cfg=cfg, evaluator=ev, tree=MCTSTree(),
                                                  leaf_cache_entries=_CAPACITY)
            if ply == 0:
                assert ev._stream is None
                ev._stream = _FakeStream()  # pyright: ignore[reportAttributeAccessIssue]
            nxt = []
            for b, a in zip(boards, out[1]):
                b2 = b.copy()
                b2.push(index_to_move(int(a), b))
                nxt.append(b2)
            boards = nxt
    d = _delta(before)
    assert d["clears"] == 0, d
    assert d["hits"] > 0, d
    assert not [r for r in caplog.records if "changed between two searches" in r.getMessage()]


def _flat_write(t: torch.Tensor, flat_index: int) -> None:
    """Add 1 to the element at row-major position ``flat_index`` of ``t``, through ``.data`` (the version
    counter does not move)."""
    idx = tuple(int(k) for k in np.unravel_index(flat_index, tuple(t.shape)))
    t.data[idx] += 1.0


@pytest.mark.parametrize("where", ["middle", "last", "middle_of_a_noncontiguous_buffer"])
def test_the_content_sample_reads_the_middle_and_the_last_element(where: str) -> None:
    """One element written through ``.data``, every other element left alone: the token must move when the
    element is the sampled middle or last one, also in a non-contiguous tensor (the sample's views must alias
    the storage there; a flattening copy would never see the write)."""
    net = _small_net()
    transposed = torch.randn(4, 6).t()
    net.register_buffer("transposed", transposed)
    ev = _Wrapper(net)
    target = transposed if where == "middle_of_a_noncontiguous_buffer" else next(net.parameters())
    assert where != "middle_of_a_noncontiguous_buffer" or not target.is_contiguous()
    n = target.numel()
    version = int(target._version)
    before = _token(ev)
    _flat_write(target, n - 1 if where == "last" else n // 2)
    assert int(target._version) == version, "the version counter moved: the content sample is not what is tested"
    assert _token(ev) != before


def test_the_cached_structure_is_rechecked_on_every_search() -> None:
    """The model's tensor list and sample views are read once (no rebuild while nothing changes), but a
    replaced parameter object (``load_state_dict(assign=True)``), new storage behind the same parameter
    (``p.data = ...``), a replaced submodule, a new buffer and a transpose of a square weight through ``.data``
    (same pointer and shape, other strides) each give another token."""
    net = cast(torch.nn.Sequential, _small_net())
    ev = _Wrapper(net)
    first = _token(ev)
    builds = leaf_cache._STRUCTURE_BUILDS[0]
    assert _token(ev) == first
    assert _token(ev) == first
    assert leaf_cache._STRUCTURE_BUILDS[0] == builds, "an unchanged model was walked again: no fast path"

    tokens = [first]

    def changed() -> None:
        tokens.append(_token(ev))
        assert tokens[-1] != tokens[-2]

    net.load_state_dict({k: v + 1.0 for k, v in net.state_dict().items()}, assign=True)
    changed()
    first_param = next(net.parameters())
    first_param.data = torch.randn_like(first_param)
    changed()
    replacement = torch.nn.Linear(16, 3)
    replacement.load_state_dict(net[2].state_dict())  # the same values: only the object is new
    net[2] = replacement
    changed()
    net.register_buffer("extra", torch.zeros(2))
    changed()
    square = torch.nn.Parameter(torch.randn(4, 4))
    net.register_parameter("square", square)
    changed()
    ptr, shape = square.data_ptr(), square.shape
    square.data = square.data.t()  # the same storage, pointer and shape; only the strides change
    assert (square.data_ptr(), square.shape) == (ptr, shape)
    changed()


def test_a_forwarding_wrapper_does_not_hide_its_inner_evaluator() -> None:
    """``EncodedEvalCache`` forwards unknown attributes to the evaluator it wraps. The walk must still pass
    THROUGH that evaluator (its settings are in the token) and must not count the cache's hit counters."""
    from chess_anti_engine.inference import LocalModelEvaluator
    from chess_anti_engine.inference_cache import EncodedEvalCache
    from chess_anti_engine.model import build_model
    from tests.simple_rl_helpers import tiny_model_config

    torch.manual_seed(0)
    model = build_model(tiny_model_config()).eval()
    inner = LocalModelEvaluator(model, device="cpu", use_amp=False)
    ev = EncodedEvalCache(inner, max_entries=64)
    owner, ident = leaf_cache.network_identity(ev)
    assert owner is model
    names = [w[0] for w in cast("tuple[tuple[object, ...], ...]", ident[1])]
    assert names == ["chess_anti_engine.inference_cache.EncodedEvalCache",
                     "chess_anti_engine.inference.LocalModelEvaluator"]
    before = _token(ev)
    x = np.zeros((2, 175, 8, 8), np.float32)
    ev.evaluate_encoded(x)
    ev.evaluate_encoded(x)  # a hit: the cache's counters move
    assert _token(ev) == before
    inner._use_amp = True
    assert _token(ev) != before


def test_a_real_model_keeps_its_token_across_plies_and_a_data_write_empties_the_cache() -> None:
    """The CPU path (a ``LocalModelEvaluator`` per call over one torch model): the token holds across plies
    (hits, no clear), and an EMA-style ``p.data.lerp_`` between two searches empties the cache at the next
    one. (No on-versus-off comparison: a CPU forward may round differently with the batch's size.)"""
    from chess_anti_engine.model import build_model
    from tests.simple_rl_helpers import tiny_model_config

    torch.manual_seed(0)
    model = build_model(tiny_model_config()).eval()
    cfg = GumbelConfig(simulations=32, topk=8, temperature=0.0, add_noise=False, full_tree=True,
                       input_history_encoding=getattr(model, "input_history_encoding", "lc0"),
                       input_extra_features=getattr(model, "input_extra_features", "v1"))
    boards = [chess.Board(f) for f in _FENS[:3]]
    deltas = []
    for ply in range(4):
        if ply == 2:
            with torch.no_grad():
                for p in model.parameters():
                    p.data.lerp_(torch.zeros_like(p), 0.05)
        before = _counters()
        out = gumbel_c.run_gumbel_root_many_c(model, boards, device="cpu", rng=np.random.default_rng(ply), cfg=cfg,
                                              tree=MCTSTree(), leaf_cache_entries=_CAPACITY)
        deltas.append(_delta(before))
        nxt = []
        for b, a in zip(boards, out[1]):
            b2 = b.copy()
            b2.push(index_to_move(int(a), b))
            nxt.append(b2)
        boards = nxt
    assert deltas[1]["hits"] > 0, deltas
    assert [d["clears"] for d in deltas] == [0, 0, 1, 0], deltas


def test_the_shared_loader_declares_the_weight_change() -> None:
    """``load_state_dict_tolerant`` (which ``load_model_from_checkpoint`` and so the collect and the UCI engine
    use) calls ``weights_changed``: every load is a new weights generation of that model, so a new token."""
    from chess_anti_engine import weights_generation
    from chess_anti_engine.model import build_model, load_state_dict_tolerant
    from tests.simple_rl_helpers import tiny_model_config

    model = build_model(tiny_model_config()).eval()
    ev = _Wrapper(model)
    gen = weights_generation.generation(model)
    before = _token(ev)
    load_state_dict_tolerant(model, model.state_dict(), label="t")  # the same weights: only the declaration moves
    assert weights_generation.generation(model) == gen + 1
    assert _token(ev) != before


def test_a_declared_change_of_a_compiled_models_inner_module_changes_the_token() -> None:
    """``train/async_eval`` loads into ``snap._orig_mod`` (the module ``torch.compile`` wraps) and declares
    THAT module, while the evaluator walk stops at the wrapper. The wrapper's token must still move."""

    class _Compiled(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    inner = _small_net()
    ev = _Wrapper(_Compiled(inner))
    owner, _ = leaf_cache.network_identity(ev)
    assert owner is ev.model
    before = _token(ev)
    leaf_cache.weights_changed(inner)
    assert _token(ev) != before


class _CountingStub(_RowStub):
    """A stub that counts its calls in a plain attribute, as evaluators do."""

    def __init__(self, transport: str) -> None:
        super().__init__(transport)
        self.calls = 0

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        return super()._eval(x)


class _DeclaredCountingStub(_CountingStub):
    LEAF_CACHE_VOLATILE_ATTRS = frozenset({"calls"})


class _Lazy:
    """A minimal evaluator in front of a declared network, with a lazily built buffer and an optional limit."""

    LEAF_CACHE_VOLATILE_ATTRS = frozenset({"calls"})
    leaf_cache_identity = 1

    def __init__(self) -> None:
        self._buffer: np.ndarray | None = None
        self._limit: int | None = None
        self.calls = 0


class _LazySub(_Lazy):
    LEAF_CACHE_VOLATILE_ATTRS = frozenset({"more_calls"})

    def __init__(self) -> None:
        super().__init__()
        self.more_calls = 0


def test_none_is_unset_and_counter_lists_combine_along_the_class_hierarchy() -> None:
    """A lazily built attribute (None, then an object that is not a plain value) leaves the token alone; None
    to a plain value changes it. A subclass's counter list adds to its base's: neither list's counter moves the
    token of the subclass."""
    ev = _LazySub()

    def token() -> int:
        return leaf_cache.network_token(leaf_cache.network_identity(ev)[1], policy_temp=1.0, transport="dense")

    assert leaf_cache._volatile(_LazySub) == {"calls", "more_calls"}
    before = token()
    ev._buffer = np.zeros(3)
    ev.calls += 1
    ev.more_calls += 1
    assert token() == before
    ev._limit = 4
    assert token() != before


def test_an_unlisted_counter_empties_the_cache_every_search_and_says_so(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Every plain evaluator attribute is a setting in the token, so a counter that is not listed in
    LEAF_CACHE_VOLATILE_ATTRS changes the token every search: the cache never hits (the safe direction) and
    the first change is logged by name. Listed, the same stub hits and logs nothing."""
    monkeypatch.setattr(leaf_cache, "_WARNED_SETTINGS", set())
    results = {}
    for cls in (_CountingStub, _DeclaredCountingStub):
        caplog.clear()
        before = _counters()
        with caplog.at_level(logging.WARNING, logger=leaf_cache.__name__):
            results[cls] = list(_plies(cls("inplace"), entries=_CAPACITY, target_batch=0, vloss=1))
        warned = [r.getMessage() for r in caplog.records if "changed between two searches" in r.getMessage()]
        d = _delta(before)
        if cls is _CountingStub:
            assert d["hits"] == 0, d
            assert d["clears"] == 3, d
            assert len(warned) == 1, warned
            assert "_CountingStub.calls" in warned[0]
        else:
            assert d["hits"] > 0, d
            assert d["clears"] == 0, d
            assert warned == []
    assert results[_CountingStub] == results[_DeclaredCountingStub]


def test_the_threaded_dispatcher_refuses_the_cache_by_name() -> None:
    """``ThreadedDispatcher`` keeps ~20 per-call counters as plain attributes; behind it the cache could never
    hit, so it refuses by name (the collect raises; UCI would search without the cache)."""
    from chess_anti_engine.inference_threaded import ThreadedDispatcher

    disp = ThreadedDispatcher.__new__(ThreadedDispatcher)
    with pytest.raises(leaf_cache.UnidentifiableNetwork, match="refused behind ThreadedDispatcher"):
        leaf_cache.network_identity(disp)
    assert not leaf_cache.identifiable(disp)


def test_an_evaluator_without_a_network_identity_is_refused() -> None:
    ev = _RowNet("copy")
    assert list(_plies(ev, entries=0, target_batch=0, vloss=1, plies=1))
    with pytest.raises(ValueError, match="cannot identify the network"):
        list(_plies(ev, entries=_CAPACITY, target_batch=0, vloss=1, plies=1))


def test_an_engine_may_search_on_without_the_cache_and_is_warned_once(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """``leaf_cache_unidentified="off"`` (what UCI passes): an evaluator the cache cannot identify searches
    without it (the same search, zero counters) with one warning, not an error on every move."""
    monkeypatch.setattr(gumbel_c, "_LEAF_CACHE_UNIDENTIFIED_WARNED", set())
    cfg = GumbelConfig(simulations=16, topk=4, temperature=0.0, add_noise=False)

    def search(**kw: Any) -> list[bytes]:
        out = gumbel_c.run_gumbel_root_many_c(None, [chess.Board(_FENS[0])], device="cpu",
                                              rng=np.random.default_rng(0), cfg=cfg, evaluator=_RowNet("copy"),
                                              tree=MCTSTree(), **kw)
        return [np.asarray(p).tobytes() for p in out[0]]

    off = search()
    before = _counters()
    with caplog.at_level(logging.WARNING, logger=gumbel_c.__name__):
        got = [search(leaf_cache_entries=_CAPACITY, leaf_cache_unidentified="off") for _ in range(2)]
    assert got == [off, off]
    assert set(_delta(before).values()) == {0}
    assert sum("cannot identify the network" in r.getMessage() for r in caplog.records) == 1
    with pytest.raises(ValueError, match="leaf_cache_unidentified"):
        search(leaf_cache_entries=_CAPACITY, leaf_cache_unidentified="maybe")


def test_fingerprint_collisions_are_caught_by_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-bit fingerprints: almost every lookup finds an entry of ANOTHER position under its fingerprint.
    Only the encoded-row digest stands between it and a wrong answer."""
    monkeypatch.setattr(leaf_cache, "_new_table", lambda capacity: LeafEvalCache(capacity, fingerprint_bits=2))
    off, _, _ = _run("inplace", 0, target_batch=1, vloss=1)
    on, _, d_on = _run("inplace", _CAPACITY, target_batch=1, vloss=1)
    assert d_on["digest_rejects"] > 100, d_on
    assert on == off


def test_the_digest_covers_the_whole_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two boards that differ only in the rule-50 clock: their leaves' rows differ only in a LATE plane, and
    with the fingerprint forced to collide only the digest of the whole row tells them apart. No pawns and
    nothing to capture, so no child resets the clock (a reset child's row WOULD be the other board's, a
    correct hit). The policy reads only the piece planes, so both searches visit the same leaves; the WDL
    reads the whole row, so a served answer of the other board changes the search."""
    monkeypatch.setattr(leaf_cache, "_new_table", lambda capacity: LeafEvalCache(capacity, fingerprint_bits=0))
    fen = "4k3/8/8/8/8/8/8/R3K2R w - - {} 40"
    board = chess.Board(fen.format(0))
    assert not board.pawns
    assert not any(board.is_capture(m) for m in board.legal_moves)
    cfg = GumbelConfig(simulations=4, topk=4, temperature=0.0, add_noise=False, full_tree=True)

    def search(ev: _RowNet, clock: int, entries: int) -> list[Any]:
        out = gumbel_c.run_gumbel_root_many_c(None, [chess.Board(fen.format(clock))], device="cpu",
                                              rng=np.random.default_rng(0), cfg=cfg, evaluator=ev,
                                              tree=MCTSTree(), leaf_cache_entries=entries)
        _acts, _vis, qs = out[4].get_children_q(int(out[5][0]), 0.0)
        return [np.asarray(out[0][0]).tobytes(), np.asarray(qs).tolist()]

    off = search(_RowStub("copy", policy_planes=13), 37, 0)
    ev = _RowStub("copy", policy_planes=13)
    search(ev, 0, 64)  # the clock-0 board's four leaves enter the one 4-way set
    before = _counters()
    on = search(ev, 37, 64)
    d = _delta(before)
    assert d["lookups"] == 4, d
    assert d["digest_rejects"] == 4, d
    assert d["hits"] == 0, d
    assert on == off


def test_a_small_cache_stays_within_its_capacity() -> None:
    ev = _RowStub("inplace")
    off, _, _ = _run("inplace", 0, target_batch=0, vloss=1)
    before = _counters()
    on = list(_plies(ev, entries=64, target_batch=0, vloss=1))
    d_on = _delta(before)
    assert on == off
    assert d_on["evictions"] > 0
    owner, _ = leaf_cache.network_identity(ev)
    stats = leaf_cache.cache_for(owner, 64).stats()
    assert stats["capacity"] == 64
    assert 0 < int(stats["entries"]) <= 64


def test_the_c_search_is_handed_the_cache_only_when_it_is_on() -> None:
    """Off: the trailing triple is (None, 0, 0), which the C reads as no cache. On: (cache, token, the
    probe's max_pieces), and every argument before them is the same."""
    seen: list[tuple[Any, ...]] = []

    class _SpyTree:
        def __init__(self) -> None:
            self._real = MCTSTree()

        def start_gumbel_sims(self, *args: Any) -> Any:
            seen.append(args)
            return self._real.start_gumbel_sims(*args)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

    cfg = GumbelConfig(simulations=16, topk=4, temperature=0.0, add_noise=False)
    for entries in (0, _CAPACITY):
        gumbel_c.run_gumbel_root_many_c(None, [chess.Board(_FENS[0])], device="cpu", rng=np.random.default_rng(0),
                                        cfg=cfg, evaluator=_RowStub("copy"), tree=_SpyTree(),  # pyright: ignore[reportArgumentType]
                                        tb_probe=_Probe(), leaf_cache_entries=entries)
    assert len(seen) == 2
    assert len(seen[1]) == len(seen[0])
    assert seen[0][-3:] == (None, 0, 0)
    for off_arg, on_arg in zip(seen[0][:-3], seen[1][:-3]):
        if isinstance(off_arg, (int, float, bool, str)) or off_arg is None:
            assert on_arg == off_arg
    cache, token, tb_pieces = seen[1][-3:]
    assert isinstance(cache, LeafEvalCache)
    assert isinstance(token, int)
    assert tb_pieces == _Probe().max_pieces


def test_refusals() -> None:
    with pytest.raises(ValueError, match="capacity must be in"):
        LeafEvalCache(0)
    with pytest.raises(ValueError, match="fingerprint_bits must be in"):
        LeafEvalCache(16, fingerprint_bits=65)
    cache = LeafEvalCache(16)
    with pytest.raises(RuntimeError, match="already initialised"):
        cache.__init__(32)  # a second init would orphan the table a running search holds
    cfg = dataclasses.replace(GumbelConfig(simulations=8, topk=4, temperature=0.0, add_noise=False),
                              compute_relations=True)
    with pytest.raises(ValueError, match="relations"):
        gumbel_c.run_gumbel_root_many_c(None, [chess.Board()], device="cpu", rng=np.random.default_rng(0), cfg=cfg,
                                        evaluator=_RowStub("copy"), tree=MCTSTree(), leaf_cache_entries=64)
    with pytest.raises(ValueError, match="leaf_cache_entries"):
        gumbel_c.run_gumbel_root_many_c(None, [chess.Board()], device="cpu", rng=np.random.default_rng(0),
                                        cfg=GumbelConfig(simulations=8), evaluator=_RowStub("copy"),
                                        tree=MCTSTree(), leaf_cache_entries=-1)


# --- the collect and the UCI engine ---------------------------------------------------------------------


_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
]


def _collect(tmp_path: Any, name: str, **kw: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """``(stats.json, manifest config, {shard name: digest of its arrays})`` of a tiny CPU collect."""
    import json

    from chess_anti_engine.simple_rl import collect as collect_mod
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from tests.simple_rl_helpers import save_tiny_checkpoint

    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    settings = CollectSettings(games=2, concurrency=2, sims=16, max_plies=24, rows_per_shard=100, book_mix=(1.0,),
                               seed=3, tree_reuse=False, **kw)
    gen = tmp_path / name / "gen_0001" / "collect"
    collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt, train_jsonl=book, settings=settings)
    shards = {}
    for f in sorted(gen.rglob("*.npz")):
        with np.load(f) as z:
            h = hashlib.sha256()
            for k in sorted(z.files):
                h.update(k.encode() + np.ascontiguousarray(z[k]).tobytes())
        shards[str(f.relative_to(gen))] = h.hexdigest()
    manifest = json.loads((gen / "manifest.json").read_text())
    return json.loads((gen / collect_mod.STATS).read_text()), manifest["config"], shards


def test_the_collect_banks_the_counters_and_records_the_setting_only_when_on(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Off: zero counters per process, and neither the settings nor the search dataclass name the key (old
    manifests stay equal). On: the process looked its leaves up, the key is recorded, the rows are the same.
    (A two-board collect keeps every earlier ply in its tree, whose transposition table answers the repeats
    first, so hits here are near zero; the share at production shape is in docs/simple_rl_loop.md.)"""
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import quiet_stockfish

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    stats_off, cfg_off, shards_off = _collect(tmp_path, "off")
    stats_on, cfg_on, shards_on = _collect(tmp_path, "on", gumbel_leaf_cache_entries=4096)
    assert shards_off
    assert shards_on == shards_off
    (proc_off,) = stats_off["procs"]
    (proc_on,) = stats_on["procs"]
    assert set(proc_off["leaf_cache"].values()) == {0}
    assert stats_off["leaf_cache"] == proc_off["leaf_cache"]
    assert proc_on["leaf_cache"]["lookups"] > 0
    assert proc_on["leaf_cache"]["lookups"] == proc_on["leaf_cache"]["hits"] + proc_on["leaf_cache"]["inserts"]
    assert stats_on["leaf_cache"] == proc_on["leaf_cache"]
    assert "gumbel_leaf_cache_entries" not in cfg_off["settings"]
    assert "gumbel_leaf_cache_entries" not in cfg_off["dataclasses"]["search"]
    assert cfg_on["settings"]["gumbel_leaf_cache_entries"] == 4096
    assert cfg_on["dataclasses"]["search"]["gumbel_leaf_cache_entries"] == 4096
    assert "leaf_cache_never_hit" not in stats_off
    assert stats_on["leaf_cache_never_hit"] == []


def test_the_collect_flags_a_process_whose_cache_never_hit(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A process whose cache was emptied more than once and never hit (an evaluator counter in the token) is
    listed in ``stats.json`` and announced on stderr, not left to one line of the process log."""
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import quiet_stockfish

    assert collect_mod.leaf_cache_never_hit({"hits": 0, "clears": 5})
    assert not collect_mod.leaf_cache_never_hit({"hits": 0, "clears": 1})  # one clear: a net swap
    assert not collect_mod.leaf_cache_never_hit({"hits": 3, "clears": 5})
    assert not collect_mod.leaf_cache_never_hit(None)
    keys = ("leaves", "lookups", "hits", "inserts", "evictions", "clears", "digest_rejects", "skipped_tb",
            "skipped_wide", "cached_batches")
    reads = iter([dict.fromkeys(keys, 0), {**dict.fromkeys(keys, 0), "leaves": 400, "lookups": 400,
                                             "inserts": 400, "clears": 9}])
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(collect_mod, "_leaf_cache_counters", lambda: next(reads))
    capsys.readouterr()
    stats, _, _ = _collect(tmp_path, "never", gumbel_leaf_cache_entries=4096)
    assert stats["leaf_cache_never_hit"] == [0]
    assert "the leaf cache never hit in process(es) [0]" in capsys.readouterr().err


@pytest.mark.parametrize("value", [-1, 262_145, 1.5, True])
def test_the_collect_refuses_a_bad_capacity(value: Any) -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings, validate_settings

    with pytest.raises(ValueError, match="gumbel_leaf_cache_entries"):
        validate_settings(CollectSettings(games=2, gumbel_leaf_cache_entries=value))


def test_the_loop_flag_reaches_the_search_config(tmp_path: Any) -> None:
    """``--gumbel-leaf-cache-entries`` -> CollectSettings -> SearchConfig (off by default, and pinned at 0 for
    runs pinned before the flag)."""
    from scripts import simple_rl_loop as loop

    from chess_anti_engine.simple_rl.collect import build_configs, validate_settings

    arch = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    for argv, want in ((base, 0), ([*base, "--gumbel-leaf-cache-entries", "16384"], 16384)):
        settings = loop.collect_settings(loop.parser().parse_args(argv))
        validate_settings(settings)
        assert settings.gumbel_leaf_cache_entries == want
        assert build_configs(settings, arch, tmp_path / "s.txt")["search"].gumbel_leaf_cache_entries == want
    assert loop.ADDED_SINCE_PINNING["gumbel_leaf_cache_entries"] == 0


def test_the_selfplay_turn_hands_the_runner_the_configured_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """The consumer's own parameter: what ``run_gumbel_root_many_c`` receives from a real network turn."""
    from chess_anti_engine.selfplay import network_turn

    seen: list[int] = []
    real = network_turn._run_gumbel_root_many_c
    assert real is not None

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["leaf_cache_entries"])
        return real(*args, **kwargs)

    monkeypatch.setattr(network_turn, "_run_gumbel_root_many_c", spy)
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import quiet_stockfish

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        _collect(Path(d), "spy", gumbel_leaf_cache_entries=1234)
    assert seen
    assert set(seen) == {1234}


def test_the_uci_option_reaches_the_worker(capsys: pytest.CaptureFixture[str]) -> None:
    """Advertised off; ``setoption`` hands the worker the value (clamped like every spin). The worker to
    runner leg is ``tests/test_uci_gumbel_vloss_plumbing.py::test_the_leaf_cache_knob_reaches_the_search``."""
    from unittest.mock import MagicMock

    from chess_anti_engine.uci.engine import Engine, EngineOptions, emit_handshake
    from chess_anti_engine.uci.protocol import CmdSetOption

    emit_handshake(EngineOptions())
    assert "option name GumbelLeafCache type spin default 0 min 0 max 1048576" in capsys.readouterr().out
    worker = MagicMock()
    engine = Engine(worker=worker)
    engine._handle_setoption(CmdSetOption(name="GumbelLeafCache", value="16384"))
    worker.set_gumbel_leaf_cache_entries.assert_called_once_with(16384)
    assert engine._options.gumbel_leaf_cache == 16384
    engine._handle_setoption(CmdSetOption(name="GumbelLeafCache", value="99999999"))
    worker.set_gumbel_leaf_cache_entries.assert_called_with(1048576)
    assert "cannot be identified" not in capsys.readouterr().out
    # An evaluator the cache cannot identify: the option is still taken (the search falls back to no cache,
    # tests/test_uci_gumbel_vloss_plumbing.py), and the GUI is told once, at setoption.
    worker.leaf_cache_identifiable.return_value = False
    engine._handle_setoption(CmdSetOption(name="GumbelLeafCache", value="4096"))
    worker.set_gumbel_leaf_cache_entries.assert_called_with(4096)
    assert "info string GumbelLeafCache: the current evaluator's network cannot be identified" in capsys.readouterr().out
    engine._handle_setoption(CmdSetOption(name="GumbelLeafCache", value="0"))
    assert "cannot be identified" not in capsys.readouterr().out
