"""The cross-ply leaf cache must change the rows the network sees and nothing else.

``LeafEvalCache`` (``_mcts_tree.c``) answers a Gumbel leaf whose encoded input the same network evaluated
earlier; ``mcts/leaf_cache.py`` keeps one per network and binds it to the network's identity on every search.
A hit keeps its place in its batch and only loses its row, so with an evaluator that gives a row the same
output in any batch the search with the cache is the search without it, at every target batch.

Driven on CPU through the real C search with a stub whose output is a pure function of the row's bytes (and
of the stub's net "version"), over several plies with fresh roots each ply, as the collect searches
(``tree_reuse`` off): about a fifth of each ply's leaves are the previous ply's.
"""
from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.mcts import gumbel_c, leaf_cache
from chess_anti_engine.mcts._mcts_tree import LeafEvalCache, MCTSTree, leaf_cache_counters
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE, index_to_move

# Quiet openings and middlegames, plus small endgames for the tablebase probe (<= 4 men, no castling).
_FENS = (
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2PP1N2/PP3PPP/RNBQK2R w KQkq - 0 6",
    "8/5k2/8/3K4/8/8/4P3/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/8/4k3/8/2R5/8/4K3/8 w - - 0 1",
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


class _RowStub:
    """A network whose output for a row depends only on the row's bytes and ``version``.

    ``transport`` picks the leaf path the C search takes: "copy" (``evaluate_encoded``), "inplace" (the
    collect's ``DirectGPUEvaluator`` slot API), "legal_bf16" (compact policy) or "pipeline" (the 2-group
    path, >= 64 boards with no caller tree). ``leaf_cache_identity`` is the declared network identity.
    """

    def __init__(self, transport: str, version: int = 1, *, identity: bool = True) -> None:
        self.transport = transport
        self.version = version
        self._identity = identity
        self.supports_legal_bf16 = transport == "legal_bf16"
        self.wants_unpadded_leaf_rows = True
        self.supports_inplace_api = transport in ("inplace", "pipeline")
        if self.supports_inplace_api:
            self.n_slots = 2
            self._max_batch = 4096
            self._bufs = [np.zeros((4096, 175, 8, 8), np.float32) for _ in range(2)]

    def __getattr__(self, name: str) -> Any:
        if name == "leaf_cache_identity" and self.__dict__.get("_identity"):
            return self.version
        raise AttributeError(name)

    def _eval(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = int(x.shape[0])
        flat = np.ascontiguousarray(x).reshape(n, -1)
        pol = np.empty((n, POLICY_SIZE), np.float32)
        wdl = np.empty((n, 3), np.float32)
        for i in range(n):
            seed = hashlib.blake2b(flat[i].tobytes() + bytes([self.version]), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(seed, "little"))
            pol[i] = rng.standard_normal(POLICY_SIZE).astype(np.float32) * 2.0
            wdl[i] = rng.standard_normal(3).astype(np.float32)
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


class _Probe:
    """A deterministic stand-in tablebase: overrides the WDL of every leaf it is handed, solves some."""

    max_pieces = 4

    def __init__(self) -> None:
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


def _counters() -> dict[str, int]:
    return {k: int(v) for k, v in leaf_cache_counters().items()}


def _delta(before: dict[str, int]) -> dict[str, int]:
    after = _counters()
    return {k: after[k] - before[k] for k in after}


def _boards(transport: str) -> list[chess.Board]:
    return [chess.Board(f) for f in (_FENS * 11 if transport == "pipeline" else _FENS)]


def _plies(ev: _RowStub, *, entries: int, target_batch: int, vloss: int, plies: int = 4,
           probe: _Probe | None = None, versions: list[int] | None = None) -> Iterator[tuple[Any, ...]]:
    """Play ``plies`` plies from ``_FENS`` with fresh roots each ply; yield what each search returned."""
    boards = _boards(ev.transport)
    cfg = dataclasses.replace(GumbelConfig(simulations=48, topk=8, temperature=0.0, add_noise=False), full_tree=True)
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


@pytest.mark.parametrize("target_batch", [0, 1])
def test_the_pipelined_two_tree_path_is_identical_too(target_batch: int) -> None:
    off, rows_off, _ = _run("pipeline", 0, target_batch=target_batch, vloss=1, plies=3)
    on, rows_on, d_on = _run("pipeline", _CAPACITY, target_batch=target_batch, vloss=1, plies=3)
    assert on == off
    assert d_on["hits"] > 0
    assert rows_off - rows_on == d_on["hits"]


@pytest.mark.parametrize("target_batch", [0, 1])
def test_tablebase_eligible_leaves_are_never_answered_by_the_cache(target_batch: int) -> None:
    """The probe overrides the WDL of every eligible leaf (by ROW index). The cache must leave every such
    leaf in the batch, and the rows the probe is told must be the rows it overrides."""
    results = {}
    for entries in (0, _CAPACITY):
        probe = _Probe()
        before = _counters()
        results[entries] = (list(_plies(_RowStub("inplace"), entries=entries, target_batch=target_batch, vloss=1,
                                        probe=probe)), sorted(probe.seen), _delta(before))
    (off, seen_off, _), (on, seen_on, d_on) = results[0], results[_CAPACITY]
    assert seen_on, "the probe saw no leaf: the test proves nothing"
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
    # Control: the same swap with the identity frozen at version 1 DOES change the search, so the test
    # above can fail (the stale answers exist and would be served).
    ev = _RowStub("inplace")
    stale = []
    for ply, result in enumerate(_plies(ev, entries=_CAPACITY, target_batch=1, vloss=1, plies=6,
                                        versions=versions)):
        stale.append(result)
        if ply == 2:
            ev.__dict__["_identity"] = False
            ev.__dict__["leaf_cache_identity"] = 1  # declared identity no longer follows the net
    assert stale != off


def test_the_identity_follows_the_model_weights() -> None:
    """For a real torch model: an in-place weight load, or another model object, is another identity."""

    class _Wrapper:
        def __init__(self, model: torch.nn.Module) -> None:
            self.model = model

    net = torch.nn.Linear(4, 3)
    ev = _Wrapper(net)
    owner, ident = leaf_cache.network_identity(ev)
    assert owner is net
    token = leaf_cache.network_token(ident, policy_temp=1.0, transport="dense")
    assert token == leaf_cache.network_token(leaf_cache.network_identity(ev)[1], policy_temp=1.0, transport="dense")
    assert token != leaf_cache.network_token(ident, policy_temp=1.5, transport="dense")
    assert token != leaf_cache.network_token(ident, policy_temp=1.0, transport="legal_bf16")
    with torch.no_grad():
        net.load_state_dict({k: v + 1.0 for k, v in net.state_dict().items()})
    assert leaf_cache.network_token(leaf_cache.network_identity(ev)[1], policy_temp=1.0, transport="dense") != token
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


def test_an_evaluator_without_a_network_identity_is_refused() -> None:
    ev = _RowStub("copy", identity=False)
    assert list(_plies(ev, entries=0, target_batch=0, vloss=1, plies=1))
    with pytest.raises(ValueError, match="cannot identify the network"):
        list(_plies(ev, entries=_CAPACITY, target_batch=0, vloss=1, plies=1))


def test_fingerprint_collisions_are_caught_by_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-bit fingerprints: almost every lookup finds an entry of ANOTHER position under its fingerprint.
    Only the encoded-row digest stands between it and a wrong answer."""
    monkeypatch.setattr(leaf_cache, "LeafEvalCache", lambda capacity: LeafEvalCache(capacity, fingerprint_bits=2))
    off, _, _ = _run("inplace", 0, target_batch=1, vloss=1)
    on, _, d_on = _run("inplace", _CAPACITY, target_batch=1, vloss=1)
    assert d_on["digest_rejects"] > 100, d_on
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
    assert tb_pieces == _Probe.max_pieces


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
    first, so hits here are near zero; at 128 boards the tree resets every few plies and the cache answers
    about a fifth of the leaves.)"""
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
