from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from chess_anti_engine.encoding.cboard_encode import encode_cboard
from chess_anti_engine.inference import (
    DirectGPUEvaluator,
    EagerRootEvaluator,
    FixedPassChessNet,
    LocalModelEvaluator,
    _policy_output_full,
)
from chess_anti_engine.inference_cache import EncodedEvalCache
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.model import ARCH_SCHEMA_VERSION, build_model
from chess_anti_engine.model.transformer import ChessNet
from chess_anti_engine.position import Position, startpos
from chess_anti_engine.uci import __main__ as uci_main
from chess_anti_engine.uci.model_loader import model_config_from_arch
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from chess_anti_engine.uci.time_manager import Deadline
from tests._child_env import gpu_free_env
from tests.simple_rl_helpers import S256X8

_ONE_PASS = list(range(8))
_TWO_PASS = [0, 1, 2, 3, 4, 3, 4, 5, 6, 7]


@pytest.fixture
def pilot_model() -> tuple[ChessNet, GumbelConfig]:
    arch = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **S256X8})
    torch.manual_seed(1924)
    model = cast(ChessNet, build_model(arch)).eval()
    search = GumbelConfig(
        simulations=16, topk=8, add_noise=False, temperature=0.0,
        input_history_encoding=arch.input_history_encoding, input_extra_features=arch.input_extra_features,
    )
    return model, search


def _trace_blocks(model: ChessNet) -> list[list[int]]:
    calls: list[list[int]] = []
    model.register_forward_pre_hook(lambda *_args: calls.append([]))
    for idx, block in enumerate(model.blocks):
        block.register_forward_pre_hook(lambda *_args, idx=idx: calls[-1].append(idx))
    return calls


def _fresh_root(model: ChessNet, x: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        out = model(torch.from_numpy(x), middle_block_passes=passes)
        return _policy_output_full(out).numpy(), out["wdl"].numpy()


def _encode_root(root: Position, cfg: GumbelConfig) -> np.ndarray:
    return encode_cboard(
        root.cboard(), input_history_encoding=cfg.input_history_encoding,
        input_extra_features=cfg.input_extra_features,
    )[None, ...]


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_root_cache_separates_both_pass_orders(
    pilot_model: tuple[ChessNet, GumbelConfig], order: tuple[int, int],
) -> None:
    model, cfg = pilot_model
    root = startpos()
    x = _encode_root(root, cfg)
    fresh = {passes: _fresh_root(model, x, passes) for passes in order}
    assert all(not np.array_equal(one, two) for one, two in zip(fresh[1], fresh[2], strict=True))
    leaf = EncodedEvalCache(LocalModelEvaluator(model, device="cpu"), max_entries=32, encoding_source=model)
    np.testing.assert_array_equal(leaf.evaluate_encoded(x)[0], fresh[1][0])
    calls = _trace_blocks(model)
    worker = SearchWorker(leaf, device="cpu", gumbel_cfg=cfg, chunk_sims=16)
    try:
        for passes in (*order, order[0]):
            # Exercise both identities on one occupied cache slot. UCI fixes the
            # evaluator at startup, so this switch is specific to the cache test.
            worker._eager_root_evaluator = EagerRootEvaluator(model, device="cpu", middle_block_passes=passes)
            assert worker.root_policy_bestmove(root) is None
            calls.clear()
            worker._ensure_root_eval_cached(root, None)
            assert worker._root_pol_key == (root.fen(), (), passes)
            np.testing.assert_array_equal(worker._root_pol_logits, fresh[passes][0])
            np.testing.assert_array_equal(worker._root_wdl_logits, fresh[passes][1])
            assert worker.root_policy_bestmove(root) is not None
            worker._ensure_root_eval_cached(root, None)
            worker._root_wdl_tb_probed = True
            worker._reset_tree_keep_root_eval(root)
            assert worker._root_pol_key == (root.fen(), (), passes)
            assert worker._root_wdl_tb_probed
            worker._ensure_root_eval_cached(root, None)
            assert calls == [_ONE_PASS if passes == 1 else _TWO_PASS]
        for cached, expected in zip(leaf.evaluate_encoded(x), fresh[1], strict=True):
            np.testing.assert_array_equal(cached, expected)
        assert len(calls) == 1
    finally:
        worker.close()


def test_eager_root_cache_distinguishes_histories(pilot_model: tuple[ChessNet, GumbelConfig]) -> None:
    model, cfg = pilot_model
    a, b = startpos(), startpos()
    for position, moves in ((a, "g1f3 g8f6 b1c3 b8c6"), (b, "b1c3 b8c6 g1f3 g8f6")):
        for move in moves.split():
            position.push(move)
    assert a.fen() == b.fen()
    first = _fresh_root(model, _encode_root(a, cfg), 2)
    second = _fresh_root(model, _encode_root(b, cfg), 2)
    assert not np.array_equal(first[0], second[0])

    worker = SearchWorker(
        LocalModelEvaluator(model, device="cpu"), device="cpu", gumbel_cfg=cfg,
        eager_root_evaluator=EagerRootEvaluator(model, device="cpu", middle_block_passes=2),
    )
    try:
        worker._ensure_root_eval_cached(a, None)
        np.testing.assert_array_equal(worker._root_pol_logits, first[0])
        assert worker.root_policy_bestmove(b) is None
        worker._ensure_root_eval_cached(b, None)
        np.testing.assert_array_equal(worker._root_pol_logits, second[0])
        np.testing.assert_array_equal(worker._root_wdl_logits, second[1])
    finally:
        worker.close()


def test_eager_root_accepts_one_pass_for_the_untied_control() -> None:
    arch = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **S256X8, "num_layers": 10})
    model = cast(ChessNet, build_model(arch)).eval()
    with pytest.raises(ValueError, match="require eight uniform-width blocks"):
        EagerRootEvaluator(model, device="cpu", middle_block_passes=2)
    assert len(set(model.blocks)) == 10
    calls = _trace_blocks(model)
    evaluator = EagerRootEvaluator(model, device="cpu", middle_block_passes=1)
    evaluator(np.zeros((1, model.cfg.in_planes, 8, 8), dtype=np.float32), None)
    assert calls == [list(range(10))]


@pytest.mark.parametrize("passes", [1, 2])
def test_native_search_uses_pilot_root_and_one_pass_leaves(
    pilot_model: tuple[ChessNet, GumbelConfig], passes: int,
) -> None:
    model, cfg = pilot_model
    worker = SearchWorker(
        LocalModelEvaluator(model, device="cpu"), device="cpu", gumbel_cfg=cfg, chunk_sims=16,
        eager_root_evaluator=EagerRootEvaluator(model, device="cpu", middle_block_passes=passes),
    )
    calls = _trace_blocks(model)
    root = startpos()

    def search(position: Position) -> None:
        calls.clear()
        result = worker.run(position, stop_event=threading.Event(), deadline=Deadline(30_000), max_nodes=32)
        assert result.nodes > 0
        assert len(calls) > 1
        assert calls[0] == (_TWO_PASS if passes == 2 else _ONE_PASS)
        assert all(order == _ONE_PASS for order in calls[1:])

    try:
        search(root)
        tree, root_id = worker._tree, worker._root_id
        assert tree is not None
        assert root_id is not None
        assert worker._root_pol_logits is not None
        legal, priors = tree.get_children_priors(root_id)
        logits = worker._root_pol_logits[0, legal].astype(np.float64)
        expected = np.exp(logits - logits.max())
        np.testing.assert_allclose(priors, expected / expected.sum(), rtol=1e-6, atol=1e-8)

        count = len(calls)
        assert worker.advance_root(root, [])
        worker._ensure_root_eval_cached(root, None)
        assert len(calls) == count

        expanded_move = next(
            root.uci(action) for action in root.legal_actions()
            if (child := tree.find_child(root_id, action)) >= 0 and tree.is_expanded(child)
        )
        assert not worker.advance_root(root, [expanded_move])
        worker.reset_tree()
        root.push(expanded_move)
        search(root)
        assert worker._tree is not tree
    finally:
        worker.close()


@pytest.mark.parametrize("flag", ["--root-middle-block-passes", "--middle-block-passes"])
@pytest.mark.parametrize(
    ("flags", "error"),
    [((), "requires --no-compile"), (("--no-compile", "--devices", "cpu,cpu"), "requires a single device")],
)
def test_pilot_refuses_incompatible_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    flag: str, flags: tuple[str, ...], error: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["uci", "--checkpoint", "unused", flag, "2", *flags])
    with pytest.raises(SystemExit) as exc:
        uci_main.main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_pass_options_are_exclusive(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        uci_main._build_parser().parse_args(["--root-middle-block-passes", "1", "--middle-block-passes", "2"])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_fixed_pass_evaluator_refuses_graphs(pilot_model: tuple[ChessNet, GumbelConfig]) -> None:
    model, _ = pilot_model
    fixed = FixedPassChessNet(model, middle_block_passes=2)
    with pytest.raises(ValueError, match="without graph capture"):
        DirectGPUEvaluator(fixed, device="cpu", cuda_graphs=True)
    with pytest.raises(ValueError, match="without graph capture"):
        DirectGPUEvaluator(fixed, device="cpu", pad_to_compiled_buckets=True)


def test_fixed_pass_evaluator_keeps_each_seats_outputs(pilot_model: tuple[ChessNet, GumbelConfig]) -> None:
    model, cfg = pilot_model
    root = startpos()
    x = _encode_root(root, cfg)
    xt = torch.from_numpy(x)
    legal = torch.tensor(root.legal_actions())
    counts = torch.tensor([len(legal)])
    rows = torch.zeros_like(legal)
    caches = {}
    references = {}
    for passes in (1, 2):
        fixed = FixedPassChessNet(model, middle_block_passes=passes)
        assert [id(p) for p in fixed.parameters()] == [id(p) for p in model.parameters()]
        assert fixed.input_extra_features == model.input_extra_features
        assert fixed.policy_encoding == model.policy_encoding
        caches[passes] = EncodedEvalCache(
            DirectGPUEvaluator(fixed, device="cpu", max_batch=16), max_entries=16, encoding_source=fixed,
        )
        references[passes] = _fresh_root(model, x, passes)
        with torch.no_grad():
            reference = model.forward_legal_policy(xt, legal, counts, middle_block_passes=passes)
            for out in (
                fixed.forward_legal_policy(xt, legal, counts),
                fixed.forward_legal_policy_rows(xt, legal, rows),
                fixed(xt, legal_flat=legal, legal_counts=counts),
            ):
                for key, expected in reference.items():
                    torch.testing.assert_close(out[key], expected, atol=0, rtol=0)

    assert not np.array_equal(references[1][0], references[2][0])
    # Pack the same encoded board into each evaluator, then query both warm caches.
    for passes in (1, 2, 2, 1):
        for out, expected in zip(caches[passes].evaluate_encoded(x), references[passes], strict=True):
            np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("passes", [1, 2])
def test_all_positions_keep_ordinary_tree_reuse(pilot_model: tuple[ChessNet, GumbelConfig], passes: int) -> None:
    model, cfg = pilot_model
    fixed = FixedPassChessNet(model, middle_block_passes=passes)
    worker = SearchWorker(LocalModelEvaluator(fixed, device="cpu"), device="cpu", gumbel_cfg=cfg, chunk_sims=16)
    root = startpos()
    try:
        result = worker.run(root, stop_event=threading.Event(), deadline=Deadline(30_000), max_nodes=32)
        assert result.nodes == 32
        tree, rid = worker._tree, worker._root_id
        assert tree is not None
        assert rid is not None
        move, promoted = next(
            (root.uci(action), child) for action in root.legal_actions()
            if (child := tree.find_child(rid, action)) >= 0 and tree.is_expanded(child)
        )
        assert worker.advance_root(root, [move])
        assert worker._tree is tree
        assert worker._root_id == promoted
    finally:
        worker.close()


# Instrument the actual checkpoint loader in the child. Keep the startup
# factory, dispatch, cache and both native search phases intact.
_TRACE_UCI = """
import torch
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.uci import __main__ as uci

torch.set_num_threads(2)
load_models = uci._load_models
compact = DirectGPUEvaluator.evaluate_inplace_legal_bf16_async

def trace_compact(self, *args, **kwargs):
    print("info string test compact policy transport", flush=True)
    return compact(self, *args, **kwargs)

def attach_hooks(checkpoint, devices):
    models = load_models(checkpoint, devices)
    model = models[0]
    count = 0

    def start(_model, _args, kwargs):
        nonlocal count
        count = 0
        if kwargs.get("relations") is not None:
            print("info string test transformer received relations", flush=True)

    def block(*args):
        nonlocal count
        count += 1

    def finish(*args):
        print(f"info string test transformer blocks {count}", flush=True)

    model.register_forward_pre_hook(start, with_kwargs=True)
    model.register_forward_hook(finish)
    for layer in model.blocks:
        layer.register_forward_pre_hook(block)
    return models

uci._load_models = attach_hooks
DirectGPUEvaluator.evaluate_inplace_legal_bf16_async = trace_compact
raise SystemExit(uci.main())
"""


@pytest.mark.parametrize(
    ("mode", "root_blocks", "leaf_blocks", "transport"),
    [
        ((), 8, 8, "dense"),
        (("--root-middle-block-passes", "2"), 10, 8, "dense"),
        (("--middle-block-passes", "1"), 8, 8, "dense"),
        (("--middle-block-passes", "2"), 10, 10, "dense"),
        (("--middle-block-passes", "2"), 10, 10, "compact"),
        (("--middle-block-passes", "2"), 10, 10, "relations"),
    ],
)
def test_uci_pass_counts_from_checkpoint(
    tmp_path: Path, pilot_model: tuple[ChessNet, GumbelConfig],
    mode: tuple[str, ...], root_blocks: int, leaf_blocks: int, transport: str,
) -> None:
    model, _ = pilot_model
    checkpoint = tmp_path / "model.pt"
    arch = {"_schema_version": ARCH_SCHEMA_VERSION, **S256X8}
    if transport == "relations":
        arch.update(use_dynamic_relations=True, policy_dynamic_relations=True)
        model = cast(ChessNet, build_model(model_config_from_arch(arch))).eval()
    torch.save({"arch": arch, "model": model.state_dict()}, checkpoint)
    env = gpu_free_env(os.environ.copy())
    env["CAE_UCI_COMPACT_BF16"] = "1" if transport == "compact" else "0"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", _TRACE_UCI, "--checkpoint", str(checkpoint), "--device", "cpu",
         "--no-compile", *mode, "--topk", "8", "--chunk-sims", "32",
         "--max-batch", "64", "--eval-cache-entries", "32"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )
    reader = LineReader(proc)
    try:
        send_line(proc, "uci")
        reader.read_until("uciok")
        send_line(proc, "isready")
        reader.read_until("readyok", timeout_s=60)
        if mode[:1] == ("--root-middle-block-passes",):
            send_line(proc, "setoption name UseVL value true")
            send_line(proc, "isready")
            assert any(line.startswith("info string UseVL refused") for line in reader.read_until("readyok"))
        send_line(proc, "position startpos moves c2c4 e7e5 g2g3 g8f6")
        send_line(proc, "go nodes 32")
        lines = reader.read_until("bestmove")
        assert not any("search error:" in line or "bestmove_fallback_used=" in line for line in lines)
        counts = [int(line.split()[-1]) for line in lines if line.startswith("info string test transformer blocks ")]
        assert len(counts) > 1, lines
        assert counts[0] == root_blocks, lines
        assert set(counts[1:]) == {leaf_blocks}, lines
        assert ("info string test compact policy transport" in lines) == (transport == "compact"), lines
        relation_calls = lines.count("info string test transformer received relations")
        assert relation_calls == (len(counts) if transport == "relations" else 0), lines
        send_line(proc, "quit")
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
