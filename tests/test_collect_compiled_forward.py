"""``--forward-form lean16_compiled``: the same network, really compiled on the collect's path, and never quietly not."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine import inference
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model import ModelConfig, build_model, with_trunk_parts
from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import common
from chess_anti_engine.simple_rl import compiled_forward as cf
from chess_anti_engine.simple_rl.collect import CollectSettings
from chess_anti_engine.uci.model_loader import enable_search_heads_only
from chess_anti_engine.utils.architecture import TrunkParts
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests._child_env import gpu_free_env
from tests.simple_rl_helpers import quiet_stockfish

#: A tiny net of the line's design.
DESIGN: dict[str, Any] = {
    "kind": "transformer", "embed_dim": 32, "num_layers": 2, "num_heads": 2, "ffn_mult": 1.5, "qkv_projection": "split", "use_smolgen": True,
    "smolgen_mode": "per_layer", "smolgen_hidden_channels": 8, "smolgen_hidden_sz": 16, "smolgen_gen_sz": 8, "smolgen_bias_norm": "center_rms",
    "smolgen_bias_scale": "layer_head", "smolgen_relation_basis": True, "use_deepnorm": True, "input_pos_encoding": "arc_adapter",
    "input_extra_features": "v2_threats", "policy_embedding_mode": "linear", "categorical_head_coupled": True}
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | "
LINES = [START + m for m in ("e2e4 e7e5", "d2d4 d7d5", "c2c4 e7e5", "g1f3 d7d5", "e2e4 c7c5", "b1c3 g8f6")]


def _net(seed: int = 5, **changes: Any) -> Any:
    """No weight at zero, so that every term counts."""
    torch.manual_seed(seed)
    parts = changes.pop("trunk_parts", None)
    model = build_model(with_trunk_parts(ModelConfig(**{**DESIGN, **changes}), parts)).eval()
    with torch.no_grad():
        for w in model.parameters():
            w.add_(0.05 * torch.randn_like(w))
    enable_search_heads_only(model, volatility=False)
    return model


def _planes(rows: int, seed: int = 6) -> torch.Tensor:
    return (torch.rand((rows, 175, 8, 8), generator=torch.Generator().manual_seed(seed)) < 0.2).float()


# ---------------------------------------------------------------- the network

def test_it_is_the_same_network_in_exact_arithmetic() -> None:
    """That it is also the one that was measured, bit for bit: tests/test_compiled_forward_clock_record.py."""
    x = _planes(12)
    with torch.no_grad():
        want, exact, half = _net()(x), FastForward(_net(), dtype=torch.float32)(x), FastForward(_net())(x)
    assert set(exact) == set(want) == {"policy_own", "wdl"}
    for k, v in want.items():
        assert v.abs().max() > 0.1
        torch.testing.assert_close(exact[k], v, atol=2e-5, rtol=2e-5)
        assert half[k].dtype == torch.float32
        assert not torch.equal(half[k], v)      # it did run in fp16


@pytest.mark.parametrize("part", ["relation_weight", "scale", "gate", "log_temp", "pos_adapter"])
def test_a_term_that_is_folded_away_still_counts(part: str) -> None:
    def changed() -> Any:
        m = _net()
        weight = {"relation_weight": m.layer_smolgens[1].relation_weight.weight, "scale": m.smolgen_layer_head_scale, "gate": m._embed_gate_mul_raw,
                  "log_temp": m.policy_own.log_temp, "pos_adapter": m.pos_adapter.weight}[part]
        with torch.no_grad():
            weight.add_(0.7)
        return m
    x = _planes(6)
    with torch.no_grad():
        plain, want, got = _net()(x)["policy_own"], changed()(x)["policy_own"], FastForward(changed(), dtype=torch.float32)(x)["policy_own"]
    assert (want - plain).abs().max() > 1e-3
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(("changes", "said"), [
    ({"qkv_projection": "fused"}, "split q, k, v"), ({"smolgen_bias_norm": "none"}, "bias norm and scale"), ({"smolgen_mode": "shared"}, "one smolgen a block"),
    ({"trunk_parts": TrunkParts(gated_ffn=True)}, "without trunk parts"), ({"trunk_parts": TrunkParts(output_gate=True)}, "without trunk parts")])
def test_a_net_of_another_design_is_refused(changes: dict[str, Any], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        FastForward(_net(**changes))


def test_it_holds_no_weight_of_the_net_it_was_made_from() -> None:
    """A later load of a net's own weights into it has to fail: patched into the net, it would change nothing and say nothing."""
    net = _net()
    fast = FastForward(net)
    theirs = {t.data_ptr() for t in (*net.parameters(), *net.buffers())}
    assert not theirs & {t.data_ptr() for t in (*fast.parameters(), *fast.buffers())}
    with pytest.raises(RuntimeError, match="Missing key"):
        fast.load_state_dict(net.state_dict())


# ---------------------------------------------------------------- the evaluator's fixed sizes

@pytest.fixture
def seen() -> Iterator[list[int]]:
    """The rows of every forward that a net compiled by ``_wrapped`` runs."""
    torch._dynamo.reset()
    yield []
    torch._dynamo.reset()


def _wrapped(net: Any, seen: list[int]) -> Any:
    """``torch.compile`` with a backend that runs the traced graph as it is and writes the batch size down."""
    def backend(graph: Any, _: Any) -> Any:
        def run(*args: Any) -> Any:
            seen.append(next(int(a.shape[0]) for a in args if a.dim() == 4 and a.shape[1] == 175))
            return graph(*args)
        return run
    return torch.compile(net, backend=backend, dynamic=False, fullgraph=True)


ENTRIES = ("evaluate_encoded", "evaluate_inplace", "evaluate_encoded_async", "evaluate_inplace_async")


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_entry_runs_only_the_listed_sizes(seen: list[int], entry: str) -> None:
    net = FastForward(_net(num_layers=1), dtype=torch.float32)
    ev = DirectGPUEvaluator(_wrapped(net, seen), device="cpu", max_batch=20, use_amp=False, legal_bf16=False, compiled_sizes=(2, 4, 8))
    assert ev.forward_chunk_rows == 8
    for n, ran in ((1, [2]), (2, [2]), (3, [4]), (8, [8]), (9, [8, 2]), (20, [8, 8, 4])):
        x = _planes(n, seed=n).numpy()
        seen.clear()
        if "inplace" in entry:
            ev.get_input_buffer(n)[:] = x
            got = getattr(ev, entry)(n)
        else:
            got = getattr(ev, entry)(x)
        assert seen == ran
        with torch.no_grad():
            want = net(torch.from_numpy(x))
        policy, wdl = (np.asarray(t) for t in got[:2])
        assert policy.shape == (n, 4672)
        assert wdl.shape == (n, 3)
        np.testing.assert_allclose(wdl, want["wdl"].numpy(), atol=1e-5)
        np.testing.assert_allclose(policy, inference._policy_output_full(want).numpy(), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="no relations input"):
        ev.evaluate_encoded(_planes(2).numpy(), relations=np.zeros((2, 5, 64, 64), dtype=np.uint8))


def _graphs(ev: Any, run: Any) -> Any:
    """The evaluator's CUDA graphs without a card: a capture keeps the rows it was made for, a replay runs ``run`` on them."""
    g: Any = object.__new__(inference._EagerForwardGraphs)
    g.__dict__.update(_owner=ev, _max_graphs=96, _max_rows=8, _static_in={}, _graphs={}, _binding=None, replays=0, captures=0, recaptures=0, eager_over_max_rows=0, eager_over_max_graphs=0)
    g._check_binding = lambda: None

    def capture(xt: torch.Tensor) -> Any:
        pol, wdl = torch.empty(len(xt), 1), torch.empty(len(xt), 1)

        def replay() -> None:
            pol.copy_(run(xt)[0])
            wdl.copy_(run(xt)[1])
        return SimpleNamespace(replay=replay), pol, wdl
    g._capture = capture
    return g


def test_the_graphs_round_up_and_give_each_row_its_own_answer() -> None:
    """The card's path: ``run`` for a process's own evaluator, ``run_filled`` for rows that the caller writes."""
    ev: Any = object.__new__(DirectGPUEvaluator)
    ev.__dict__.update(_compiled_sizes=(2, 4, 8), _max_batch=20, device="cpu")
    rows: list[int] = []

    def net(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows.append(len(x))
        return x[:, :1] * 2, x[:, :1] + 1
    g = _graphs(ev, net)
    for n in (8, 3, 1, 5, 2, 7):
        host = torch.arange(n, dtype=torch.float32).add(100 * n)[:, None]
        for pol, wdl in (g.run(host), g.run_filled(n, torch.float32, (1,), lambda xt, host=host: xt.copy_(host))):
            assert torch.equal(pol, host * 2)
            assert torch.equal(wdl, host + 1)
    assert set(rows) == {2, 4, 8} == set(g.shapes())
    assert g.captures == 3
    assert g.eager_over_max_rows == 0
    with pytest.raises(ValueError, match="the largest compiled size is 8"):
        g.run(torch.zeros(9, 1))
    ev._compiled_sizes = None       # as every evaluator before: the exact count, a graph for each
    g = _graphs(ev, net)
    rows.clear()
    assert len(g.run(torch.zeros(3, 1))[0]) == 3
    assert set(rows) == {3}


@pytest.mark.parametrize("most", [5, 7, 8, 9, 20])
def test_a_max_batch_between_two_sizes_still_runs_whole_sizes(most: int) -> None:
    """The static input has room for the padding: a slice of a shorter one would be a batch size without a program."""
    ev: Any = object.__new__(DirectGPUEvaluator)
    ev.__dict__.update(_compiled_sizes=(2, 4, 8), _max_batch=most, device="cpu")
    rows: list[int] = []

    def net(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows.append(len(x))
        return x[:, :1] * 2, x[:, :1] + 1
    g = _graphs(ev, net)
    top = min(most, 8)
    assert g.max_rows == top
    for n in (top, 5, 3):
        host = torch.arange(n, dtype=torch.float32)[:, None]
        for pol, _ in (g.run(host), g.run_filled(n, torch.float32, (1,), lambda xt, host=host: xt.copy_(host))):
            assert torch.equal(pol, host * 2)
    assert set(rows) == {4, 8}
    with pytest.raises(ValueError, match="run_filled: "):
        g.run_filled(top + 1, torch.float32, (1,), lambda _: None)

    seen: list[int] = []
    cpu = DirectGPUEvaluator(_wrapped(FastForward(_net(num_layers=1)), seen), device="cpu", max_batch=3, compiled_sizes=(2, 4, 8))
    cpu.evaluate_encoded(_planes(3).numpy())
    assert set(seen) == {4}


@pytest.mark.parametrize(("change", "said"), [
    ({"compiled_sizes": (4, 2)}, "increasing"), ({"compiled_sizes": ()}, "increasing"), ({"compiled_sizes": (0, 2)}, "increasing"),
    ({"pad_to_compiled_buckets": True}, "two lists"), ({"forward_chunk_rows": 9}, "above the largest compiled size 8")])
def test_sizes_that_would_not_be_used_as_written_are_refused(change: dict[str, Any], said: str) -> None:
    net = _wrapped(FastForward(_net(num_layers=1)), [])
    values: dict[str, Any] = {"device": "cpu", "max_batch": 20, "compiled_sizes": (2, 4, 8), **change}
    with pytest.raises(ValueError, match=said):
        DirectGPUEvaluator(net, **values)


def test_a_compiled_net_is_captured_only_with_its_sizes() -> None:
    plain, net = _net(num_layers=1), _wrapped(FastForward(_net(num_layers=1)), [])
    with pytest.raises(ValueError, match="this one runs eager"):
        DirectGPUEvaluator(plain, device="cpu", compiled_sizes=(2, 4))
    ask: dict[str, Any] = {"use_cuda": True, "pad_to_buckets": False, "legal_bf16": False}
    assert "graphs here capture the EAGER forward" in str(inference._eager_graph_refusal(net, **ask))
    assert inference._eager_graph_refusal(net, **ask, compiled_sizes=True) is None
    assert inference._eager_graph_refusal(plain, **ask) is None

    def check(graphs: bool, most: int) -> tuple[int, ...]:
        return inference._compiled_sizes_checked(net, cf.SIZES, use_cuda=True, cuda_graphs=graphs, max_rows=most, pad_to_buckets=False)
    assert check(True, 512) == cf.SIZES
    for graphs, most in ((False, 512), (True, 256)):
        with pytest.raises(ValueError, match="needs cuda_graphs=True with graphs of up to 512 rows"):
            check(graphs, most)


# ---------------------------------------------------------------- the programs on disk

def _filled(tmp_path: Path) -> Path:
    folder = tmp_path / cf.CACHE
    cf.empty_cache(folder)
    (folder / "inductor").mkdir()
    (folder / "inductor/program").write_bytes(b"x" * 1000)
    cf.mark_filled(folder, "there was none", 1.0)
    return folder


def test_a_folder_counts_as_filled_only_when_its_files_are_on_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a crash of the machine an empty kernel in such a folder would end every try to play."""
    seen: list[tuple[Path, bool, bool]] = []
    real = common.sync_file_system

    def syncs(path: Path) -> None:
        seen.append((path, (path / "inductor/program").exists(), (path / cf.FILLED).exists()))
        real(path)

    monkeypatch.setattr(common, "sync_file_system", syncs)
    folder = _filled(tmp_path)
    assert seen == [(folder, True, False)]
    assert cf.why_fill(folder) is None

    def fails(path: Path) -> None:
        raise OSError(5, "syncfs", str(path))

    monkeypatch.setattr(common, "sync_file_system", fails)
    with pytest.raises(OSError, match="syncfs"):
        _filled(tmp_path)
    assert cf.why_fill(folder) is not None
    with pytest.raises(FileNotFoundError):
        real(tmp_path / "not there")
    monkeypatch.setattr(common.ctypes, "CDLL", lambda *_, **__: SimpleNamespace(syncfs=lambda _: -1))
    with pytest.raises(OSError, match="syncfs"):
        real(tmp_path)


def test_when_the_programs_are_made_anew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cf.why_fill(tmp_path / cf.CACHE) == "there was none"
    folder = _filled(tmp_path)
    assert cf.why_fill(folder) is None
    key = cf.cache_key()
    for part in key:
        with monkeypatch.context() as m:
            m.setattr(cf, "cache_key", lambda part=part: {**key, part: "other"})
            assert cf.why_fill(folder) == f"made with another {part}"
    with monkeypatch.context() as m:
        m.setattr(cf, "SIZES", (64, 512))
        assert cf.why_fill(folder) == "made with another code"
        m.undo()
        m.setattr(cf, "LIMIT_BYTES", 1200)
        assert "over the limit" in str(cf.why_fill(folder))
    (folder / cf.FILLED).write_text("{")
    assert "does not read" in str(cf.why_fill(folder))
    (folder / cf.FILLED).unlink()
    assert cf.why_fill(folder) == "the last fill did not finish, or a player missed a program"
    cf.empty_cache(folder)
    assert not list(folder.iterdir())


@pytest.mark.parametrize(("damage", "says"), [
    (lambda at: at.write_bytes(b"x" * 500), "1 of its 3 files are gone or not as they were made, the first is triton/HASH/k.cubin"), (lambda at: at.write_bytes(bytes(1000)), "1 of its 3 files"),
    (lambda at: at.write_bytes(b""), "1 of its 3 files"), (lambda at: at.unlink(), "1 of its 3 files"), (lambda at: shutil.rmtree(at.parent), "2 of its 3 files"),
    (lambda at: (at.unlink(), at.mkdir()), "1 of its 3 files"), (lambda at: (at.with_name("added").write_bytes(b"x"), at.with_name("added.lock").write_bytes(b"")), None),
    (lambda at: at.with_name("k.lock").unlink(), None), (lambda at: (at.parents[2] / "cuda/index").write_bytes(b"y"), None)],
    ids=["half", "zeros of the same length", "empty", "gone", "the kernel's folder gone", "a folder in its place", "others added", "a lock gone", "the driver's own part"])
def test_a_file_that_is_not_as_it_was_made_has_all_of_them_made_anew(tmp_path: Path, damage: Any, says: str | None) -> None:
    """Whoever loads a torn one ends, by an error or by a signal, and says nothing of the folder. So it is found before anybody does."""
    folder = tmp_path / cf.CACHE
    for x, held in {"inductor/program": b"p", "triton/HASH/k.json": b"{}", "triton/HASH/k.cubin": b"x" * 1000, "triton/HASH/k.lock": b"", "cuda/index": b"x"}.items():
        (folder / x).parent.mkdir(parents=True, exist_ok=True)
        (folder / x).write_bytes(held)
    cf.mark_filled(folder, "a test", 1.0)
    assert cf.why_fill(folder) is None
    damage(folder / "triton/HASH/k.cubin")
    got = cf.why_fill(folder)
    assert got is None if says is None else says in str(got)


def test_a_folder_that_does_not_say_what_was_made_or_does_not_read_is_filled_anew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first as those of the program before this rule."""
    folder = _filled(tmp_path)
    said = json.loads((folder / cf.FILLED).read_text())
    assert list(said.pop("files")) == ["inductor/program"]
    (folder / cf.FILLED).write_text(json.dumps(said))
    assert cf.why_fill(folder) == f"{cf.FILLED} does not read (KeyError)"
    folder = _filled(tmp_path)

    def fails(_: Path) -> bytes:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", fails)
        with pytest.raises(OSError, match="Input/output error"):
            cf.made_files(folder)
    monkeypatch.setattr(cf, "made_files", fails)
    assert "a file in it does not read ([Errno 5]" in str(cf.why_fill(folder))


def test_only_a_cache_folder_is_ever_emptied(tmp_path: Path) -> None:
    kept = tmp_path / "gen_0001"
    kept.mkdir()
    (tmp_path / "far").mkdir()
    (tmp_path / "far" / cf.CACHE).symlink_to(kept)
    for path in (kept, tmp_path / "far" / cf.CACHE):
        with pytest.raises(ValueError, match="not a folder of compiled programs"):
            cf.empty_cache(path)
    assert kept.exists()


def test_a_link_to_the_folder_that_runs_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Triton's lists of files hold whole paths. So no process may see the folder by the path of the run that it plays for."""
    shared, own = tmp_path / "shared" / cf.CACHE, tmp_path / "run" / cf.CACHE
    own.parent.mkdir()
    own.symlink_to(shared)
    assert cf.why_fill(own) == "there was none"
    cf.empty_cache(own)
    (shared / "old").write_text("x")
    cf.mark_filled(own, "a test", 1.0)
    assert cf.why_fill(own) is cf.why_fill(shared) is None
    for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE"):
        monkeypatch.setenv(k, "before")
    cf.use_cache(own)
    assert [os.environ[k] for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")] == [str(shared / x) for x in ("inductor", "triton", "cuda")]
    cf.empty_cache(own)
    assert own.is_symlink()
    assert not list(shared.iterdir())


def test_the_sizes_that_a_collect_needs() -> None:
    assert [cf.sizes_for(n) for n in (1, 64, 65, 300)] == [(64,), (64,), (64, 96), (64, 96, 128, 170, 256, 340)]
    assert cf.sizes_for(512) == cf.SIZES
    for n in (0, 513):
        with pytest.raises(ValueError, match="programs for 1 to 512"):
            cf.sizes_for(n)
    line = CollectSettings(games=3840, concurrency=128, sims=100, eval_chunk_rows=512, search_heads_only=True, forward_form=cf.LEAN16_COMPILED)
    assert collect_mod.forward_sizes(line) == cf.SIZES


# ---------------------------------------------------------------- the check before the first game

class _Answers:
    """An evaluator that answers with a network of its own."""

    def __init__(self, net: Any) -> None:
        self.model = net

    def evaluate_encoded(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            out = self.model(torch.from_numpy(x))
        return inference._policy_output_full(out).float().numpy(), out["wdl"].float().numpy()


def _start(net: Any, monkeypatch: pytest.MonkeyPatch, *, programs: int = 2, breaks: int = 0, from_disk: int = 0, only_from: Path | None = None) -> dict[str, Any]:
    from chess_anti_engine.encoding.model_inputs import encode_positions_batch_for_model

    monkeypatch.setattr(cf, "programs", lambda: {"programs": programs, "breaks": breaks, "from_disk": from_disk})
    exact, boards = _net(), collect_mod._start_positions([{"line": x} for x in LINES])
    assert len(boards) == len(LINES)
    planes = encode_positions_batch_for_model(exact, boards)
    return cf.start(_Answers(net), (4, 8), boards, planes, cf.exact_answers(exact, planes, "cpu", chunk=4), only_from)


def _changed(name: str, by: float) -> Any:
    fast = FastForward(_net())
    with torch.no_grad():
        fast.weights[name].mul_(by)
    return fast


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_the_start_check_stops_a_bad_number_that_its_positions_do_not_use(monkeypatch: pytest.MonkeyPatch, bad: float) -> None:
    """None of them has a promotion, so the answers are the same with it."""
    fast = FastForward(_net())
    with torch.no_grad():
        fast.weights["promo_b"].view(-1)[0] = bad
    with pytest.raises(cf.NotCompiled, match=r"numbers that are not finite, in weights\.promo_b:"):
        _start(fast, monkeypatch)


def test_the_start_check_passes_the_same_net_and_stops_another(monkeypatch: pytest.MonkeyPatch) -> None:
    got = _start(FastForward(_net()), monkeypatch)
    assert 0 < got["prior_mean"] < 0.002
    assert 0 < got["value_mean"] < 0.002
    assert (got["programs"], got["sizes"], got["positions"]) == (2, [4, 8], len(LINES))
    with pytest.raises(cf.NotCompiled, match="from the exact network's"):
        _start(_changed("v2_w", 1.5), monkeypatch)
    with pytest.raises(cf.NotCompiled, match="from the exact network's"):
        _start(_changed("pq_w", 1.5), monkeypatch)
    with pytest.raises(cf.NotCompiled, match="not finite"):
        _start(_changed("vt_w", 1e5), monkeypatch)


@pytest.mark.parametrize("counted", [{"programs": 0}, {"programs": 3}, {"breaks": 1}])
def test_a_forward_that_does_not_run_as_planned_stops(monkeypatch: pytest.MonkeyPatch, counted: dict[str, Any]) -> None:
    with pytest.raises(cf.NotCompiled, match="does not run as compiled"):
        _start(FastForward(_net()), monkeypatch, **counted)


KERNEL = ("k.json", "k.cubin", "__grp__k.json")  # the last one names the others by their whole paths


def _kernel(place: Path) -> int:
    """A stand-in for triton's look at a kernel's folder, by the rules of its ``runtime/cache.py``: the kernel is found if the group's file and the first one that it
    names are there, and else made anew, each file in the place of the one that was there. How many were written."""
    names, group, _ = KERNEL[:2], place / KERNEL[2], place.mkdir(parents=True, exist_ok=True)
    if group.exists() and Path(json.loads(group.read_text())["child_paths"][names[0]]).exists():
        return 0
    for name, said in (*((n, "made") for n in names), (group.name, json.dumps({"child_paths": {n: str(place / n) for n in names}}))):
        new = place / f"tmp.{name}"
        new.write_text(said)
        new.replace(place / name)
    return len(KERNEL)


@pytest.mark.parametrize(("from_disk", "damage", "ends"), [
    (2, None, False), (1, None, True), (0, None, True), (2, "the folder", True), (2, "k.json", True), (2, "__grp__k.json", True), (2, "another place", True)])
def test_a_process_without_helpers_ends_when_a_program_is_not_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_disk: int, damage: str | None, ends: bool) -> None:
    """Its graph or one of its kernels, which torch keeps apart. A kernel's folder may be there without one of its files, or with a list that names the files of a folder
    that is gone, as after a copy: then no name is new. The folder is no filled one after that, so a new try does not find the same."""
    folder, wrote = _filled(tmp_path), []
    place = folder / "triton/HASH"
    assert _kernel(place) == len(KERNEL)
    if damage == "the folder":
        shutil.rmtree(place)
    elif damage == "another place":
        (place / KERNEL[2]).write_text(json.dumps({"child_paths": {n: str(tmp_path / "gone" / n) for n in KERNEL[:2]}}))
    elif damage is not None:
        (place / damage).unlink()

    class Net(FastForward):
        def forward(self, x: Any) -> Any:
            wrote.append(_kernel(place))
            return super().forward(x)

    assert cf.why_fill(folder) is None
    with pytest.raises(cf.NotCompiled, match="the program for 4 rows was not whole") if ends else contextlib.nullcontext():
        _start(Net(_net()), monkeypatch, from_disk=from_disk, only_from=folder)
    assert wrote[0] == (0 if damage is None else len(KERNEL))
    assert cf.why_fill(folder) == ("the last fill did not finish, or a player missed a program" if ends else None)


@pytest.mark.parametrize("alone", [True, False])
def test_a_program_that_does_not_run_is_not_met_by_the_next_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alone: bool) -> None:
    """As a kernel that the driver refuses, though its file is whole. A process that may make programs itself says nothing of the folder."""
    class Refused(FastForward):
        def forward(self, x: Any) -> Any:
            raise RuntimeError(f"the driver refuses the kernel for {len(x)} rows")

    folder = _filled(tmp_path)
    with pytest.raises(RuntimeError, match="the driver refuses the kernel for 4 rows"):
        _start(Refused(_net()), monkeypatch, from_disk=2, only_from=folder if alone else None)
    assert cf.why_fill(folder) == ("the last fill did not finish, or a player missed a program" if alone else None)


def test_every_other_process_may_make_what_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _filled(tmp_path)
    assert _start(FastForward(_net()), monkeypatch, from_disk=0)["from_disk"] == 0
    assert cf.why_fill(folder) is None


def test_the_last_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cf, "programs", lambda: {"programs": 2, "breaks": 0, "from_disk": 2})
    good = {"graphs": 2, "eager_over_max_rows": 0, "eager_over_max_graphs": 0, "eager_relations": 0}
    cf.finish(SimpleNamespace(cuda_graph_stats=None), (64, 96))
    cf.finish(SimpleNamespace(cuda_graph_stats=good), (64, 96))
    with pytest.raises(cf.NotCompiled, match="after play"):
        cf.finish(SimpleNamespace(cuda_graph_stats=good), (64, 96, 128))
    for k in good:
        with pytest.raises(cf.NotCompiled, match="outside the 2 captured programs"):
            cf.finish(SimpleNamespace(cuda_graph_stats={**good, k: 1}), (64, 96))


def test_compiling_needs_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    with pytest.raises(cf.NotCompiled, match="does not keep its programs"):
        cf.compiled(_net(), tmp_path / cf.CACHE)


# ---------------------------------------------------------------- torch's compile helpers

RUNS_COMPILED = """
import hashlib, json, sys
from pathlib import Path
from torch._inductor import async_compile, config
imported = config.compile_threads
import torch
from chess_anti_engine.simple_rl import compiled_forward as cf
from tests.test_collect_compiled_forward import _net, _planes
if __name__ == "__main__":
    folder = Path(sys.argv[1])
    cf.use_cache(folder, helpers=sys.argv[2] == "with")
    net = cf.compiled(_net(num_layers=1), folder)
    with torch.no_grad():
        out = net(_planes(64))
    async_compile.AsyncCompile.use_process_pool()  # torch asks this before each kernel for a card (AsyncCompile.triton), also for one from disk; the first time starts them
    answers = hashlib.sha256(b"".join(out[k].numpy().tobytes() for k in sorted(out))).hexdigest()
    files = sorted((str(p.relative_to(folder)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in folder.rglob("*") if p.is_file())
    print(json.dumps({"started": cf.helpers_started(), "imported": imported, "answers": answers, "files": files, **cf.programs()}))
"""


def test_a_process_without_helpers_runs_the_same_programs(tmp_path: Path) -> None:
    """torch's own start of its helpers, with two workers for the 32 of the machine: on the processor nothing but that question starts them. The variable is
    read before ``use_cache``, as in a process that has imported torch already."""
    program, folder, ran = tmp_path / "runs.py", tmp_path / cf.CACHE, []
    program.write_text(RUNS_COMPILED)
    folder.mkdir()
    for helpers in ("with", "without", "with"):
        env = gpu_free_env({**os.environ, "PYTHONPATH": str(Path(cf.__file__).parents[2]), cf.THREADS: "2", "OMP_NUM_THREADS": "1"})
        done = subprocess.run([sys.executable, "-B", str(program), str(folder), helpers], env=env, capture_output=True, text=True, check=False, timeout=600)
        assert done.returncode == 0, done.stderr[-3000:]
        ran.append(json.loads(done.stdout.splitlines()[-1]))
    filled, without, again = ran
    assert [x["started"] for x in ran] == [True, False, True]
    assert [x["imported"] for x in ran] == [2, 2, 2]
    assert [x["from_disk"] for x in ran] == [0, 1, 1]
    assert [(x["programs"], x["breaks"]) for x in ran] == [(1, 0)] * 3
    assert without["answers"] == again["answers"] == filled["answers"]
    assert without["files"] == filled["files"]  # it has made none


def test_only_the_process_that_fills_the_folder_has_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.stockfish import uci

    did: list[Any] = []
    monkeypatch.setattr(uci, "_child_reap_guard", lambda _: None)
    monkeypatch.setattr(cf, "use_cache", lambda folder, helpers: did.append((folder, helpers)))
    monkeypatch.setattr(collect_mod, "_own_network", lambda *_, fills=False: did.append(("the net", fills)))
    monkeypatch.setattr(collect_mod, "_play_proc", lambda _: did.append("plays"))
    monkeypatch.setattr(collect_mod, "build_configs", lambda *_: {"search": None})
    monkeypatch.setattr(collect_mod, "_arch", lambda _: {})
    monkeypatch.setattr("chess_anti_engine.simple_rl.common.exit_after_durable_outputs", lambda _: None)
    monkeypatch.setenv("SIMPLE_RL_COLLECT_PROC", "")
    for asked in (True, False):
        spec: Any = SimpleNamespace(run_dir=str(tmp_path), parent_pid=0, proc=1, torch_threads=torch.get_num_threads(), checkpoint="n", starts_path="s",
                                    settings=_settings(forward_helpers=asked))
        collect_mod._fill_main(spec)
        collect_mod._proc_main(spec)
    folder = tmp_path / cf.CACHE
    assert did == [(folder, True), ("the net", True), (folder, True), "plays", (folder, True), ("the net", True), (folder, False), "plays"]


def test_players_without_helpers_play_the_same_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    made = []
    for asked in (True, False):
        (tmp_path / str(asked)).mkdir()
        stats, gen = _collect(tmp_path / str(asked), _settings(eval_chunk_rows=96, collect_procs=1, games=2, forward_helpers=asked))
        assert [x.get("forward_helpers_realised") for x in (stats, *stats["procs"])] == ([None] * 2 if asked else [False] * 2)
        manifest = json.loads((gen / "manifest.json").read_text())
        assert manifest["config"]["settings"].get("forward_helpers") is (None if asked else False)
        made.append({k: x for k, x in content_digest(gen).items() if k != "collect_dir"})
    assert made[0] == made[1]
    assert {"content_sha256", "rows"} <= set(made[0])


def test_a_collect_without_its_programs_stops_and_the_next_try_makes_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    """The real thing on the processor, with torch's own files taken away after the first generation, and nobody the wiser: as when torch looks for other programs than those that are there."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    folder, settings = tmp_path / "run" / cf.CACHE, _settings(eval_chunk_rows=96, collect_procs=1, games=2, forward_helpers=False)
    stats, _ = _collect(tmp_path, settings, 1)
    assert stats["forward_fill"]["why"] == "there was none"  # the process that fills it finds nothing there, and goes on
    shutil.rmtree(folder / "inductor")
    cf.mark_filled(folder, "a test", 1.0)
    assert cf.why_fill(folder) is None  # nobody has seen it yet
    with pytest.raises(RuntimeError, match=r"collect process\(es\) failed"):
        _collect(tmp_path, settings, 2)
    assert "the program for 64 rows was not whole" in capfd.readouterr().err
    assert not (tmp_path / "run/gen_0002/collect/manifest.json").exists()
    assert not (folder / cf.FILLED).exists()
    stats, _ = _collect(tmp_path, settings, 2)
    assert stats["forward_fill"]["why"] == "the last fill did not finish, or a player missed a program"
    assert stats["games"] == 2
    assert [p["compiled_forward"]["from_disk"] for p in stats["procs"]] == [2]


@pytest.mark.parametrize(("fills", "helpers", "alone"), [(False, False, True), (True, False, False), (False, True, False)])
def test_helpers_are_looked_for_before_the_first_game_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fills: bool, helpers: bool, alone: bool) -> None:
    """A whole generation earlier than after the last one. Only of players that must have none: the process that fills the folder and players with helpers may make what is missing."""
    from torch._inductor import async_compile

    monkeypatch.setattr(async_compile, "_pool_set", {"a pool"})
    monkeypatch.setattr(cf, "compiled", lambda net, *_: net)
    monkeypatch.setattr(collect_mod, "_evaluator", lambda net, _: SimpleNamespace(model=net))
    monkeypatch.setattr(cf, "exact_answers", lambda *_: None)
    got: list[Any] = []
    monkeypatch.setattr(cf, "start", lambda *a: got.append(a[-1]) or {})
    spec: Any = SimpleNamespace(settings=_settings(eval_chunk_rows=96, forward_helpers=helpers), checkpoint=str(_checkpoint(tmp_path / "net.pt", 1)), run_dir=str(tmp_path),
                                openings=tuple({"line": x} for x in LINES))
    with pytest.raises(cf.NotCompiled, match="against --no-forward-helpers") if alone else contextlib.nullcontext():
        collect_mod._own_network(spec, SimpleNamespace(volatility_q_scale=0.0, volatility_fpu=0.0), fills=fills)
    assert got == [tmp_path / cf.CACHE if alone else None]


@pytest.mark.parametrize(("asked", "started", "stops"), [(True, True, False), (True, False, False), (False, False, False), (False, True, True)])
def test_helpers_that_start_all_the_same_end_the_collect(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seen: list[int], asked: bool, started: bool, stops: bool) -> None:
    """Looked up in torch's own list after the last game."""
    from torch._inductor import async_compile

    def network(spec: Any, *_: Any) -> Any:
        net = _wrapped(FastForward(_net(num_layers=1)), seen)
        return net, collect_mod._evaluator(net, spec.settings), "cpu", {"sizes": [64, 96], "programs": 2, "from_disk": 2}

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(collect_mod, "_own_network", network)
    monkeypatch.setattr(collect_mod, "_fill_forward_cache", lambda _: None)
    monkeypatch.setattr(collect_mod, "_run_procs", lambda specs: [collect_mod._play_proc(specs[0])])
    monkeypatch.setattr(cf, "finish", lambda *_: None)
    monkeypatch.setattr(async_compile, "_pool_set", {"a pool"} if started else set())
    with pytest.raises(cf.NotCompiled, match="against --no-forward-helpers") if stops else contextlib.nullcontext():
        stats, _ = _collect(tmp_path, _settings(collect_procs=1, games=2, eval_chunk_rows=96, forward_helpers=asked))
        assert stats.get("forward_helpers_realised") is (None if asked else False)


# ---------------------------------------------------------------- the setting

def _settings(**changes: Any) -> CollectSettings:
    values: dict[str, Any] = {"games": 4, "concurrency": 2, "sims": 8, "max_plies": 24, "rows_per_shard": 25, "book_mix": (1.0,), "collect_procs": 2,
                              "seed": 77, "search_heads_only": True, "forward_form": cf.LEAN16_COMPILED, **changes}
    return CollectSettings(**values)


@pytest.mark.parametrize(("change", "said"), [
    ({"forward_form": "compiled"}, "must be one of"), ({"search_heads_only": False}, "needs --search-heads-only"),
    ({"collect_evaluator": "shared"}, "only been measured"), ({"eval_chunk_rows": 1024}, "up to 512 rows"),
    ({"forward_helpers": 0}, "must be true or false"), ({"forward_helpers": False, "forward_form": "module"}, "needs a compiled --forward-form")])
def test_settings_that_it_does_not_serve_are_refused(change: dict[str, Any], said: str) -> None:
    collect_mod.validate_settings(_settings())
    with pytest.raises(ValueError, match=said):
        collect_mod.validate_settings(_settings(**change))


def test_off_leaves_every_record_as_it_was(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE
    from chess_anti_engine.simple_rl.reference import settings_diff

    off, on = _settings(forward_form="module"), _settings()
    assert CollectSettings(games=2).forward_form == "module"
    assert "forward_form" not in off.recorded_settings()
    assert asdict(off) == {**off.recorded_settings(), **{k: v for k, v in collect_mod.COLLECT_OFF_SETTINGS.items() if k not in off.recorded_settings()}}
    assert COLLECT_SETTINGS_ADDED_SINCE["forward_form"] == simple_rl_loop.ADDED_SINCE_PINNING["forward_form"] == "module"
    path = tmp_path / "x"
    path.write_text("")
    old, new = (collect_mod._plan(s, 1, path, [], None) for s in (off, on))
    assert "forward_form" not in json.dumps(old)
    assert new["settings"] == {**old["settings"], "forward_form": cf.LEAN16_COMPILED}
    assert settings_diff({"config": old}, off) == {}
    assert settings_diff({"config": old}, on) == {"forward_form": {"source": "module", "arm": cf.LEAN16_COMPILED}}
    without = collect_mod._plan(_settings(forward_helpers=False), 1, path, [], None)
    assert COLLECT_SETTINGS_ADDED_SINCE["forward_helpers"] is simple_rl_loop.ADDED_SINCE_PINNING["forward_helpers"] is True
    assert "forward_helpers" not in json.dumps(new)
    assert without["settings"] == {**new["settings"], "forward_helpers": False}
    assert settings_diff({"config": new}, on) == {}
    assert settings_diff({"config": without}, on) == {"forward_helpers": {"source": False, "arm": True}}


def _args(*extra: str) -> Any:
    return simple_rl_loop.parser().parse_args(["run", "--run-dir", "x", "--openings-dir", "o", "--generations", "1", *extra])


def test_the_flag_reaches_the_settings_and_is_pinned(tmp_path: Path) -> None:
    off, on = _args(), _args("--search-heads-only", "--forward-form", cf.LEAN16_COMPILED)
    assert simple_rl_loop.collect_settings(off).forward_form == "module"
    assert simple_rl_loop.collect_settings(on).forward_form == cf.LEAN16_COMPILED
    simple_rl_loop.check_run_config(off, tmp_path)
    path = tmp_path / simple_rl_loop.RUN_CONFIG
    assert "forward_form" not in json.loads(path.read_text())["settings"]
    with pytest.raises(SystemExit, match="forward_form"):
        simple_rl_loop.check_run_config(on, tmp_path)
    on.allow_config_change = True
    simple_rl_loop.check_run_config(on, tmp_path)
    assert json.loads(path.read_text())["settings"]["forward_form"] == cf.LEAN16_COMPILED
    with pytest.raises(SystemExit, match="forward_form"):
        simple_rl_loop.check_run_config(off, tmp_path)
    without = _args("--search-heads-only", "--forward-form", cf.LEAN16_COMPILED, "--no-forward-helpers")
    assert simple_rl_loop.collect_settings(on).forward_helpers is True
    assert simple_rl_loop.collect_settings(without).forward_helpers is False
    assert "forward_helpers" not in json.loads(path.read_text())["settings"]
    with pytest.raises(SystemExit, match="forward_helpers"):
        simple_rl_loop.check_run_config(without, tmp_path)
    without.allow_config_change = True
    simple_rl_loop.check_run_config(without, tmp_path)
    assert json.loads(path.read_text())["settings"]["forward_helpers"] is False


def test_the_leaf_cache_tells_the_two_forms_apart() -> None:
    from chess_anti_engine.mcts.leaf_cache import network_identity, network_token

    net = _net(num_layers=1)
    fast = _wrapped(FastForward(net), [])
    evs = (DirectGPUEvaluator(net, device="cpu"), DirectGPUEvaluator(fast, device="cpu", compiled_sizes=(2, 4)))
    tokens = {network_token(network_identity(e)[1], policy_temp=1.0, transport="dense") for e in evs}
    assert len(tokens) == 2


# ---------------------------------------------------------------- the collect itself

def _checkpoint(path: Path, seed: int) -> Path:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    torch.manual_seed(seed)
    config = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **asdict(ModelConfig()), **DESIGN, "num_layers": 1})
    build_trainer(config, TrainSettings(device="cpu"), log_dir=None).save(path)
    return path


def _collect(tmp_path: Path, settings: CollectSettings, generation: int = 1) -> tuple[dict[str, Any], Path]:
    openings = tmp_path / "train.jsonl"
    openings.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(LINES)))
    gen = tmp_path / "run" / f"gen_{generation:04d}" / "collect"
    net = tmp_path / f"net{generation}.pt"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=generation, checkpoint=net if net.exists() else _checkpoint(net, generation),
                                           train_jsonl=openings, settings=settings)
    return stats, gen


def test_a_collect_plays_with_the_compiled_net_and_a_new_net_finds_the_programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real thing on the CPU: torch's own compiler, spawned processes, two generations with different nets."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    folder, filled, settings = tmp_path / "run" / cf.CACHE, [], _settings(eval_chunk_rows=96)
    for generation in (1, 2):
        stats, gen = _collect(tmp_path, settings, generation)
        assert stats["games"] == 4
        assert stats["forward_form_realised"] == cf.LEAN16_COMPILED
        assert (stats.get("forward_fill") or {}).get("why") == ("there was none" if generation == 1 else None)
        assert stats["timing_independent"]
        if generation == 1:         # the filling is named, and is no part of the collect's own clock
            begun = json.loads((folder / cf.FILLED).read_text())["at"]
            assert min(p["started_at"] for p in stats["procs"]) >= begun
            assert stats["forward_fill"]["seconds"] > 1.0
            assert stats["forward_fill"]["paused_seconds"] == 0.0
        assert json.loads((gen / "manifest.json").read_text())["config"]["settings"]["forward_form"] == cf.LEAN16_COMPILED
        assert len(stats["procs"]) == 2
        for p in stats["procs"]:
            made = p["compiled_forward"]
            assert (made["programs"], made["breaks"], made["from_disk"]) == (len(made["sizes"]), 0, len(made["sizes"]))
            assert made["sizes"] == [64, 96] == list(collect_mod.forward_sizes(settings))
            assert 0 < made["prior_mean"] < cf.PRIOR_MEAN
            assert made["positions"] == 2
        filled.append((folder / cf.FILLED).read_text())
    assert filled[0] == filled[1]
    assert json.loads(filled[0])["why"] == "there was none"


def test_a_later_run_finds_the_programs_in_the_folder_that_both_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real thing on the CPU, also when the first run is there no more. Its players make no program themselves. Before the third run all files are torn in
    the middle: it makes them anew and plays, and the fourth finds them."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    shared, filled, why, torn = tmp_path / "shared" / cf.CACHE, [], [], list[Path]()
    for n in (1, 2, 3, 4):
        if n == 3:
            torn = [p for p in (shared / "inductor").rglob("*") if p.is_file() and p.stat().st_size]
            assert {".py", ".so"} <= {p.suffix for p in torn}  # what an error and what a signal ends
            for p in torn:
                p.write_bytes(p.read_bytes()[:p.stat().st_size // 2])
        run = tmp_path / f"{n}/run"
        run.mkdir(parents=True)
        (run / cf.CACHE).symlink_to(shared)
        _checkpoint(run.parent / "net1.pt", n)  # each run has a net of its own
        stats, _ = _collect(run.parent, _settings(eval_chunk_rows=96, forward_helpers=False))
        why.append((stats.get("forward_fill") or {}).get("why"))
        assert [p["compiled_forward"]["from_disk"] for p in stats["procs"]] == [2, 2]
        filled.append((shared / cf.FILLED).read_text())
        shutil.rmtree(run.parent)
    assert why[:2] + why[3:] == ["there was none", None, None]
    assert why[2].startswith(f"{len(torn)} of its {len(torn)} files are gone or not as they were made")
    assert (filled[0] == filled[1], filled[2] == filled[3], filled[1] == filled[2]) == (True, True, False)


@pytest.mark.parametrize(("switch", "said"), [("TORCH_COMPILE_DISABLE", ("0 compiled programs", "skipfiles")), ("TORCHDYNAMO_DISABLE", ("this one runs eager",))])
def test_a_collect_whose_compiler_is_switched_off_plays_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: str, said: tuple[str, ...],
                                                                 capfd: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setenv(switch, "1")
    with pytest.raises(RuntimeError, match="did not compile"):
        _collect(tmp_path, _settings())
    err = capfd.readouterr().err        # torch versions notice it at different places
    assert any(x in err for x in said)
    gen = tmp_path / "run/gen_0001/collect"
    assert not (gen / "manifest.json").exists()
    assert not (gen / collect_mod.PROCS_DIR).exists()
    assert cf.why_fill(tmp_path / "run" / cf.CACHE) == "the last fill did not finish, or a player missed a program"


def test_a_pause_holds_the_filling_and_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker, folder, held = tmp_path / "PAUSE", tmp_path / cf.CACHE, []

    class Child:
        exitcode, pid = 0, None

        def __init__(self, **_: Any) -> None:
            assert not marker.exists()      # nothing starts while the pause lasts

        def start(self) -> None: ...
        def join(self) -> None: ...

    def sleep(_: float) -> None:
        held.append((folder / collect_mod.PAUSED_ACK).exists())
        marker.unlink()
    marker.touch()
    monkeypatch.setattr(collect_mod.time, "sleep", sleep)
    monkeypatch.setattr("multiprocessing.get_context", lambda _: SimpleNamespace(Process=Child))
    spec: Any = SimpleNamespace(run_dir=str(tmp_path), pause_markers=(), generation=1, settings=_settings())
    record = collect_mod._fill_forward_cache(spec)
    assert held == [True]
    assert record is not None
    assert set(record) == {"why", "seconds", "paused_seconds"}
    assert not (folder / collect_mod.PAUSED_ACK).exists()
    assert collect_mod._fill_forward_cache(spec) is None        # filled: neither a child nor a record


def test_a_fault_that_shows_after_play_is_not_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: list[int]) -> None:
    """The process counts its programs again after its last game, with the evaluator that played."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    settings, played = _settings(collect_procs=1, games=2, eval_chunk_rows=96), []

    def network(spec: Any, _: Any, running: Any) -> Any:
        assert running is None
        net = _wrapped(FastForward(_net(num_layers=1)), seen)
        ev = collect_mod._evaluator(net, spec.settings)
        return net, ev, "cpu", {"sizes": [64, 96], "programs": 2, "from_disk": 2}

    def finish(ev: Any, sizes: Any) -> None:
        played.append((ev.compiled_sizes, sizes))
        raise cf.NotCompiled("after play")
    monkeypatch.setattr(collect_mod, "_own_network", network)
    monkeypatch.setattr(collect_mod, "_fill_forward_cache", lambda _: None)
    monkeypatch.setattr(collect_mod, "_run_procs", lambda specs: [collect_mod._play_proc(specs[0])])
    monkeypatch.setattr(cf, "finish", finish)
    with pytest.raises(cf.NotCompiled, match="after play"):
        _collect(tmp_path, settings)
    assert played == [((64, 96), [64, 96])]
    assert len(seen) > 5
    assert set(seen) <= {64, 96}        # the search itself went through the compiled net, at its sizes only
    assert not (tmp_path / "run/gen_0001/collect/manifest.json").exists()


def test_on_the_card_the_graphs_get_the_compiled_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[dict[str, Any]] = []
    monkeypatch.setattr(inference, "DirectGPUEvaluator", lambda _, **kw: made.append(kw))
    line: dict[str, Any] = {"device": "cuda", "games": 3840, "concurrency": 128, "sims": 100, "eval_chunk_rows": 512}
    for form in cf.FORMS:
        collect_mod._evaluator(None, _settings(**line, forward_form=form))
    off, on = made
    assert off.pop("compiled_sizes") is None
    assert on.pop("compiled_sizes") == cf.SIZES
    assert off == on
    assert (on["cuda_graphs"], on["forward_chunk_rows"], on["cuda_graph_max_rows"], on["max_batch"]) == (True, 512, 512, 4096)


@pytest.mark.parametrize("ran", ["lean16", "module_compiled", cf.LEAN16_COMPILED])
def test_a_process_that_ran_another_form_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ran: str) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(cf, "realised_form", lambda _: ran)
    with pytest.raises(ValueError, match="ran the forward"):
        _collect(tmp_path, _settings(collect_procs=1, games=2, forward_form="module"))


@pytest.mark.parametrize("record", [None, "module", cf.LEAN16_COMPILED])
def test_a_record_of_another_form_is_not_sealed_or_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: str | None) -> None:
    """The seal and the resume each compare the setting with what the process wrote."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    off, run, specs = _settings(collect_procs=1, games=2, forward_form="module"), collect_mod._run_procs, []

    def damaged(given: list[Any]) -> list[dict[str, Any]]:
        specs.extend(given)
        records = run(given)
        if record is not None:
            records[0]["forward_form_realised"] = record
        (given[0].proc_dir / collect_mod.PROC_DONE).write_text(json.dumps(records[0]))
        return records
    monkeypatch.setattr(collect_mod, "_run_procs", damaged)
    if record == cf.LEAN16_COMPILED:
        with pytest.raises(ValueError, match="--forward-form"):
            _collect(tmp_path, off)
        assert collect_mod._spec_state(specs[0])[0] == "damaged"
        assert "--forward-form" in str(collect_mod._spec_state(specs[0])[2])
        kept = replace(specs[0], settings=replace(specs[0].settings, forward_form=cf.LEAN16_COMPILED))
        assert collect_mod._spec_state(kept)[0] == "finished"
    else:
        stats, _ = _collect(tmp_path, off)
        assert stats["games"] == 2


def test_the_forms_read_off_a_net() -> None:
    net = _net(num_layers=1)
    fast = FastForward(net)
    forms = [cf.realised_form(m) for m in (net, fast, _wrapped(fast, []), _wrapped(net, []))]
    assert forms == ["module", "lean16", cf.LEAN16_COMPILED, "module_compiled"]


@pytest.mark.skipif(not os.environ.get("CAE_COMPILED_FORWARD_CUDA_TEST"), reason="compiles on the card: the proof's bank runs it")
def test_cuda_a_process_starts_with_its_compiled_net(tmp_path: Path) -> None:
    """On the card, all seven sizes: the graphs record the compiled programs, and every entry gives the start check's answers."""
    folder = tmp_path / cf.CACHE
    cf.use_cache(folder)
    settings = _settings(device="cuda", games=3840, concurrency=128, sims=100, eval_chunk_rows=512)      # the long line's load
    net = _checkpoint(tmp_path / "net.pt", 1)
    spec: Any = SimpleNamespace(settings=settings, checkpoint=str(net), run_dir=str(tmp_path), openings=tuple({"line": x} for x in LINES))
    _, ev, device, record = collect_mod._own_network(spec, SimpleNamespace(volatility_q_scale=0.0, volatility_fpu=0.0))
    assert device.startswith("cuda")
    assert record is not None
    assert (record["programs"], record["breaks"], record["sizes"]) == (7, 0, list(cf.SIZES))
    assert ev.cuda_graph_shapes == cf.SIZES
    x = _planes(700).numpy()
    whole = ev.evaluate_encoded(x)
    ev.get_input_buffer(300)[:] = x[:300]
    policy, wdl, done = ev.evaluate_inplace_async(300)
    done.synchronize()
    np.testing.assert_allclose(wdl.numpy(), whole[1][:300], atol=0.05)
    np.testing.assert_allclose(policy.numpy(), whole[0][:300], atol=0.1)
    cf.finish(ev, cf.SIZES)
