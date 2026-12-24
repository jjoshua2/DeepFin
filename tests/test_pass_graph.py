"""A recorded training pass (train/pass_graph.py) trains the same net as one that launches its kernels one by one.

A CPU has no graphs, so most tests use a recorder that does what a card's does: it notes every call with the memory that the call reads and
writes, refuses a read by the host, leaves nothing computed, and replays the calls without running Python again. The last test needs a card.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes, _get_current_dispatch_mode
from torch.utils._pytree import tree_flatten

from chess_anti_engine.encoding.lc0 import LC0_HISTORY_ROOT_LEGACY_META
from chess_anti_engine.model import with_trunk_parts
from chess_anti_engine.simple_rl import weight_average as wavg
from chess_anti_engine.simple_rl.learn import TrainSettings, attach_value_head_lr, build_trainer, train_generation
from chess_anti_engine.train import losses, pass_graph
from chess_anti_engine.train.trainer import Trainer
from chess_anti_engine.utils.architecture import TrunkParts
from tests.simple_rl_helpers import tiny_model_config

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
ROWS = 60                       # seven batches of eight and a short one of four


HOST_CALLS = {"aten::_local_scalar_dense", "aten::item", "aten::is_nonzero", "aten::equal", "aten::nonzero", "aten::masked_select",
              "aten::unique", "aten::_unique2", "aten::unique_dim", "aten::unique_consecutive", "aten::bincount"}
HOST_METHODS = ("tolist", "numpy", "cpu", "item", "__bool__", "__float__", "__int__", "__index__", "__array__", "__repr__", "__format__")     # on a CPU not all of them are calls


def _refused(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("operation not permitted when stream is capturing")


class _Tape(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[Any, tuple[Any, ...], dict[str, Any], Any, bool]] = []
        self.born: dict[int, torch.Tensor] = {}
        self.random: list[str] = []
        self.outside: dict[int, str] = {}       # memory that it did not make, and the first call that reads it

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        del types
        kwargs = kwargs or {}
        name = func.name().split(".")[0]
        tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        # A mask as an index: the card has to say how many rows it leaves. The same for counts of repeats.
        by_mask = name in ("aten::index", "aten::index_put", "aten::index_put_") and any(x is not None and x.dtype == torch.bool for x in args[1])
        if name in HOST_CALLS or by_mask or func.name() == "aten::repeat_interleave.Tensor":
            _refused()
        if torch.Tag.nondeterministic_seeded in func.tags:
            self.random.append(func.name())
        read = {x.untyped_storage()._cdata for x in tensors}
        for at in read - set(self.born):
            self.outside.setdefault(at, func.name())
        out = func(*args, **kwargs)
        fresh = [x for x in tree_flatten(out)[0] if isinstance(x, torch.Tensor) and x.untyped_storage()._cdata not in read]
        self.born.update({x.untyped_storage()._cdata: x for x in fresh})
        writes = any(a.alias_info is not None and a.alias_info.is_write for a in func._schema.arguments)
        if writes or fresh:             # else a view, which computes nothing
            self.calls.append((func, args, kwargs, out, writes))
        return out

    def replay(self) -> None:
        with torch.no_grad():
            for func, args, kwargs, was, writes in self.calls:
                new = func(*args, **kwargs)
                if not writes:
                    for a, b in zip(tree_flatten(was)[0], tree_flatten(new)[0], strict=True):
                        if isinstance(a, torch.Tensor):
                            a.copy_(b)


class _Recorder:
    def __init__(self) -> None:
        self.made: list[str] = []
        self.random: list[str] = []
        self.passes: list[tuple[pass_graph._Recording, _Tape]] = []

    def __call__(self, work: Callable[[], Any]) -> tuple[Any, Callable[[], None]]:
        average = getattr(work, "__self__", None)
        self.made.append("average" if isinstance(average, wavg.WeightAverage) else "pass")
        before = [a.clone() for a in average.acc] if isinstance(average, wavg.WeightAverage) else []
        threshold = losses._as_floor_threshold

        def of_the_host(value: float) -> float:          # its tensor never is on a card
            with _disable_current_modes():
                return threshold(value)

        def host_method(name: str) -> Callable[..., Any]:
            plain = getattr(torch.Tensor, name)
            return lambda *a, **k: plain(*a, **k) if _get_current_dispatch_mode() is None else _refused()

        with pytest.MonkeyPatch.context() as mp:
            for name in HOST_METHODS:
                mp.setattr(torch.Tensor, name, host_method(name))
            mp.setattr(losses, "_as_floor_threshold", of_the_host)
            # On a CPU, one_hot reads the classes to check them. On a card it does not.
            mp.setattr(torch.nn.functional, "one_hot", lambda t, n: torch.zeros((*t.shape, n), dtype=torch.long).scatter_(-1, t.unsqueeze(-1), 1))
            with _Tape() as tape:
                out = work()
        self.random += tape.random
        if isinstance(out, pass_graph._Recording):
            self.passes.append((out, tape))
        if isinstance(average, wavg.WeightAverage):
            for a, b in zip(average.acc, before, strict=True):
                a.copy_(b)
        for t in tape.born.values():                    # nothing has been computed yet
            whole = t.detach().new_empty(0).set_(t.untyped_storage())
            whole.fill_(math.nan if t.is_floating_point() else 1)
        return out, tape.replay


def _batches() -> list[np.ndarray]:
    return [np.arange(i, min(i + 8, ROWS)) for i in range(0, ROWS, 8)]


def _links() -> Any:
    """The parts of the small net after lc0's BT6: attention links, edge state, gates, no smolgen."""
    parts = TrunkParts(pair_links=True, pair_channels=4, link_query_key=True, policy_link=True, edge_channels=4, edge_sites=(0,), edge_hidden=8,
                       output_gate=True, gated_ffn=True, pre_norm=True)
    return with_trunk_parts(dataclasses.replace(tiny_model_config(), num_layers=2, use_smolgen=False,
                                                input_history_encoding=LC0_HISTORY_ROOT_LEGACY_META), parts)


def _trained(record: Any = None, *, net: Any = None, device: str = "cpu", between: Callable[[Trainer, int], None] | None = None, windows: tuple[int, ...] = (8,),
             batches: list[np.ndarray] | None = None, rows: Callable[[dict[str, Any]], None] | None = None, **settings: Any,
             ) -> tuple[dict[str, Any], Trainer]:
    """Eight updates with the loop's own parts (NAdam, the value head's step scale, the average): everything that they leave behind."""
    from tests.test_simple_rl_learn import _scheduled

    chosen: dict[str, Any] = {"device": device, "mirror_prob": 0.0, "lr": 1e-3, "optimizer": "nadamw", "value_head_lr_mult": 0.25, **settings}
    s = TrainSettings(**chosen)
    torch.manual_seed(0)
    t = build_trainer(tiny_model_config() if net is None else net, s, log_dir=None)
    attach_value_head_lr(t, s)
    average = wavg.WeightAverage(t.model, mode="ema", updates=8, decay=0.7).attach(t.opt)
    if record is not None:
        t.record_training_pass(None if record is pass_graph.record_on_card else record)
        average.replay_updates(record)
    sampler = _scheduled(ROWS, _batches() if batches is None else batches)
    if rows is not None:
        rows(sampler.rows)
    if net is not None:         # its planes; what they show does not matter here
        sampler.rows["x_lc0_root"], sampler.rows["has_x_lc0_root"] = sampler.rows["x"], np.ones(ROWS, dtype=np.uint8)
    if between is not None:
        serve = sampler.sample_batch_arrays

        def changed(batch_size: int) -> dict[str, np.ndarray]:
            between(t, sampler.cursor)
            return serve(batch_size)

        sampler.sample_batch_arrays = changed
    metrics = [t.train_steps(sampler, batch_size=8, steps=n) for n in windows]
    left = {**{f"weight {k}": v for k, v in t.model.state_dict().items()},
            **{f"average {k}": v for k, v in zip(average.keys, average.averaged(), strict=True)},
            **{f"optimizer {i} {k}": v for i, st in t.opt.state_dict()["state"].items() for k, v in st.items() if torch.is_tensor(v)}}
    out = {k: v.detach().cpu().clone() for k, v in left.items()}
    out["zclip"] = t.zclip_state_dict()
    out["losses"] = [(m.loss, m.policy_loss, m.wdl_loss, m.grad_norm_median, m.policy_own_acc_top1) for m in metrics]
    return out, t


def _differ(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    assert list(a) == list(b)
    assert len(a) > 100
    return [k for k in a if not (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k])]


@pytest.mark.parametrize("settings", [{}, {"grad_clip": "zclip", "zclip_max_norm": 0.05}, {"grad_clip": "none"}, {"w_wdl": 0.3, "w_policy": 0.7},
                                      {"net": _links()}])
def test_a_replayed_pass_leaves_the_same_net_optimizer_average_and_metrics(monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any]) -> None:
    recorder = _Recorder()
    plain, t = _trained(**settings)
    norm, measured = type(t.zclip)._compute_grad_norm, []
    monkeypatch.setattr(type(t.zclip), "_compute_grad_norm", lambda self, model: measured.append(1) or norm(self, model))
    recorded, t = _trained(recorder, **settings)
    assert _differ(plain, recorded) == []
    # Seven equal batches: one plain, six replayed. The short last one has another shape and another scale, and runs plainly.
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 1, "replayed": 6, "plain": 2}
    assert len(measured) == 2        # a replayed pass brings its norm along
    assert recorder.made == ["average", "pass"]
    assert recorder.random == []
    # All that it reads is in its key or in its own batch. A table that the code makes in the pass would come from the host's memory.
    ((made, tape),) = recorder.passes
    known = {x.untyped_storage()._cdata for x in (*t.model.parameters(), *t.model.buffers(), *made.batch.values())}
    assert {at: call for at, call in tape.outside.items() if at not in known} == {}


READS: dict[str, Callable[[torch.Tensor], Any]] = {
    "item": lambda x: x.sum().item(), "tolist": lambda x: x.tolist(), "float": lambda x: float(x.sum()), "int": lambda x: int(x.sum()),
    "a branch": lambda x: 1 if x.sum() > 0 else 0, "all": lambda x: bool((x > 0).all()), "numpy": lambda x: x.numpy(), "asarray": np.asarray,
    "cpu": lambda x: x.cpu(), "print": str, "equal": lambda x: torch.equal(x, x), "nonzero": lambda x: x.nonzero(), "a mask": lambda x: x[x > 0],
    "a mask written": lambda x: x.clone().index_put_((x > 0,), x[0]), "masked_select": lambda x: x.masked_select(x > 0),
    "unique": lambda x: x.unique(), "repeats": lambda x: x.repeat_interleave((x > 0).long())}


@pytest.mark.parametrize("read", READS)
def test_the_stand_in_refuses_every_read_by_the_host(read: str) -> None:
    """What makes the tests above say something about a card: the first version of the recorded loss read a count with ``tolist``."""
    with pytest.raises(RuntimeError, match="not permitted when stream is capturing"):
        _Recorder()(lambda: READS[read](torch.arange(3.0) + 1))


def test_short_batches_in_a_row_are_replayed_at_their_own_scale() -> None:
    batches = [np.arange(i, i + n) for i, n in ((0, 8), (8, 8), (16, 4), (20, 4), (24, 4), (28, 4))]
    plain, _ = _trained(batches=batches, windows=(6,))
    recorded, t = _trained(_Recorder(), batches=batches, windows=(6,))
    assert _differ(plain, recorded) == []
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 2, "replayed": 4, "plain": 2}


def test_a_recording_holds_for_one_shape_and_one_scale_and_its_counts_are_copies() -> None:
    from tests.test_simple_rl_learn import _scheduled

    t = build_trainer(tiny_model_config(), TrainSettings(device="cpu"), log_dir=None)
    graphs = t.record_training_pass(_Recorder())
    sampler = _scheduled(20, [np.arange(8), np.arange(8, 16), np.arange(16, 20)])
    one, two, short = (t._host_batch_to_tensors(sampler.sample_batch_arrays(8)) for _ in range(3))
    two["policy_t"] = t.model(two["x"])["policy_own"].detach().masked_fill(two["legal_mask"] == 0, -1e9).softmax(-1)      # every guess is right
    assert graphs.run(one, 1.0) is None
    first = graphs.run(one, 1.0)
    assert first is not None
    kept = {k: (n.clone(), d.clone()) for k, (n, d) in first.accuracy.items()}
    second = graphs.run(two, 1.0)
    assert second is not None
    assert any(not torch.equal(second.accuracy[k][0], kept[k][0]) for k in kept)
    assert all(torch.equal(first.accuracy[k][i], kept[k][i]) for k in kept for i in (0, 1))
    assert graphs.run(two, 0.5) is None
    assert graphs.run(two, 0.5) is not None
    assert graphs.run(short, 0.5) is None
    assert graphs.run(short, 0.5) is not None
    t.model.eval()
    assert graphs.run(short, 0.5) is None
    assert graphs.run(short, 0.5) is not None
    assert any(x.grad is not None for x in t.model.parameters())
    graphs.drop()           # the gradients are the recording's memory
    assert all(x.grad is None for x in t.model.parameters())


@pytest.mark.parametrize("graphs", [False, True])
def test_a_value_label_that_claims_to_be_real_and_is_not_stops_the_update(graphs: bool) -> None:
    """In the fifth batch, which is replayed. The host reads the count only after the pass, and still before the optimizer."""
    def broken(rows: dict[str, Any]) -> None:
        rows["search_wdl"] = np.array(rows["search_wdl"])
        rows["has_search_wdl"] = np.ones(ROWS, dtype=np.uint8)
        rows["search_wdl"][35] = np.nan

    stopped: list[Trainer] = []
    with pytest.raises(ValueError, match=r"search_wdl: 1 row\(s\)"):
        _trained(_Recorder() if graphs else None, rows=broken, between=lambda t, _update: stopped.append(t))
    t = stopped[-1]
    assert int(t.step) == 4
    assert {int(st["step"]) for st in t.opt.state.values()} == {4}
    if graphs:
        assert t._pass_graph is not None
        assert t._pass_graph.counts == {"recorded": 1, "replayed": 4, "plain": 1}


def test_a_weight_that_changes_between_two_updates_reaches_the_next_one() -> None:
    def between(t: Trainer, update: int) -> None:
        t.w_wdl = 1.0 if update < 3 else 0.25

    plain, _ = _trained(between=between)
    unchanged, _ = _trained()
    recorded, t = _trained(_Recorder(), between=between)
    assert _differ(plain, unchanged)            # the change matters
    assert _differ(plain, recorded) == []
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 2, "replayed": 5, "plain": 3}


def _moved_weight(t: Trainer) -> None:
    p = next(t.model.parameters())
    p.data = p.data.clone()


def _moved_buffer(t: Trainer) -> None:
    module, name = next((m, n) for m in t.model.modules() for n, b in m.named_buffers(recurse=False) if b.numel())
    setattr(module, name, getattr(module, name).clone())


def _frozen_weight(t: Trainer) -> None:
    next(t.model.parameters()).requires_grad_(False)


@pytest.mark.parametrize(("change", "averages"), [(_moved_weight, 2), (_moved_buffer, 1), (_frozen_weight, 1)])
def test_a_tensor_of_the_net_that_moves_or_freezes_ends_the_recording(change: Callable[[Trainer], None], averages: int) -> None:
    def between(t: Trainer, update: int) -> None:
        if update == 3:
            change(t)

    recorder = _Recorder()
    plain, _ = _trained(between=between)
    recorded, t = _trained(recorder, between=between)
    assert _differ(plain, recorded) == []
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 2, "replayed": 5, "plain": 3}
    assert recorder.made.count("average") == averages


def test_the_recording_ends_with_the_window() -> None:
    plain, _ = _trained(windows=(4, 4))
    recorded, t = _trained(_Recorder(), windows=(4, 4))
    assert _differ(plain, recorded) == []
    graphs = t._pass_graph
    assert graphs is not None
    assert graphs.counts == {"recorded": 2, "replayed": 5, "plain": 3}
    assert (graphs._recording, graphs._key) == (None, None)


@pytest.mark.parametrize(("why", "change"), [
    ("gradient accumulation", lambda t: setattr(t, "accum_steps", 2)),
    ("a penalty", lambda t: setattr(t, "_frozen_policy_anchor", object())),
    ("compiled", lambda t: setattr(t.model, "_orig_mod", t.model.embed)),
    ("dropout", lambda t: setattr(t, "resid_channel_dropout", 0.1)),
    ("dropout", lambda t: setattr(t, "resid_channel_balance_weight", 0.1)),
    ("dropout", lambda t: setattr(t, "_feature_group_dropout", [(0, 1, 0.1)])),
    ("matrix group", lambda t: setattr(t, "_matrix_clip_params", [torch.nn.Parameter(torch.zeros(2, 2))])),
])
def test_a_pass_that_is_not_the_plain_one_is_refused_at_the_start_and_later(why: str, change: Callable[[Any], None]) -> None:
    before = build_trainer(tiny_model_config(), TrainSettings(device="cpu", mirror_prob=0.0), log_dir=None)
    graphs = before.record_training_pass(_Recorder())
    change(before)
    with pytest.raises(ValueError, match=why):
        before.record_training_pass(_Recorder())
    with pytest.raises(RuntimeError, match=why):
        graphs.run({}, 1.0)


def test_no_card_no_graph() -> None:
    t = build_trainer(tiny_model_config(), TrainSettings(device="cpu"), log_dir=None)
    with pytest.raises(ValueError, match="CUDA device only"):
        t.record_training_pass()


def test_another_card_than_the_current_one_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    t = build_trainer(tiny_model_config(), TrainSettings(device="cpu"), log_dir=None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for device in ("cuda", "cuda:0"):
        t.device = device
        t.record_training_pass()
    t.device = "cuda:1"
    with pytest.raises(ValueError, match="current CUDA device only"):
        t.record_training_pass()


@pytest.mark.parametrize(("against", "settings"), [
    ("device cpu", {"device": "cpu"}), ("accum_steps 2", {"accum_steps": 2}), ("a KL anchor", {"kl_policy": 0.1}),
    ("a KL anchor", {"kl_wdl": 0.1}), ("w_sibling", {"w_sibling": 0.1, "sibling_dir": "x"}), ("optimizer aurora", {"optimizer": "aurora"}),
    ("optimizer muon", {"optimizer": "muon"})])
def test_the_settings_refuse_it_before_a_collect_is_spent(against: str, settings: dict[str, Any]) -> None:
    settings = {"device": "cuda", **settings}
    TrainSettings(**settings).validate()
    with pytest.raises(ValueError, match=against):
        TrainSettings(**settings, cuda_graphs=True).validate()


def test_the_loops_phase_uses_it_says_so_and_seals_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_aux_surprise import _same
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    recorder = _Recorder()
    monkeypatch.setattr(pass_graph, "record_on_card", recorder)
    on = Trainer.record_training_pass
    monkeypatch.setattr(Trainer, "record_training_pass", lambda self: on(self, recorder))
    runs, records = {}, {}
    for name, graphs in (("off", False), ("on", True)):
        run = runs[name] = _phase_run(tmp_path / name)
        if graphs:
            monkeypatch.setattr(TrainSettings, "validate", lambda _self: None)      # it refuses this device
        records[name] = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt", prev_trainer_checkpoint=None,
                                         settings=TrainSettings(**_COMMON, weight_average="ema", cuda_graphs=graphs))
    for file in ("model.pt", wavg.AVERAGE_MODEL_FILE, wavg.AVERAGE_STATE_FILE):
        a, b = (torch.load(runs[k] / "gen_0001" / "train" / file, map_location="cpu", weights_only=False) for k in ("off", "on"))
        assert _same(a, b), file
    updates = records["on"]["updates"]
    counts = records["on"]["cuda_graphs"]
    assert counts["replayed"] + counts["plain"] == updates
    assert counts["replayed"] >= updates - 2 > 0
    assert counts["average"] == {"recorded": 1, "replayed": updates}
    assert recorder.made == ["average", "pass"]
    sealed = {k: json.loads((runs[k] / "gen_0001" / "train" / "manifest.json").read_text()) for k in runs}
    assert sealed["on"]["config"]["settings"]["cuda_graphs"] is True
    assert sealed["on"]["summary"]["cuda_graphs"] == counts
    said = {k: v for k, v in sealed["off"].items() if k != "runtime"}      # that holds pytest's own arguments, and a test file has the word in its name
    assert "cuda_graphs" not in json.dumps(said)
    # The loop's own line says it too; the reader of the GPU cell reads it there.
    monkeypatch.setattr(simple_rl_loop, "sealed_model", lambda *_: None)
    monkeypatch.setattr(simple_rl_loop, "train_settings", lambda *_: None)
    for name, run in runs.items():
        monkeypatch.setattr(simple_rl_loop, "train_generation", lambda name=name, **_: records[name])
        simple_rl_loop.do_train(argparse.Namespace(command="run"), run, 1)
        line = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert (line["stage"], line.get("cuda_graphs")) == ("train", counts if name == "on" else None)


def test_a_resumed_window_counts_every_update_of_the_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Killed in its sixth update and resumed from the snapshot behind its third: the net and the counts of a window that nobody stopped."""
    from tests.test_simple_rl_aux_surprise import _same
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    class Killed(BaseException):
        pass

    recorder = _Recorder()
    monkeypatch.setattr(pass_graph, "record_on_card", recorder)
    on = Trainer.record_training_pass
    monkeypatch.setattr(Trainer, "record_training_pass", lambda self: on(self, recorder))
    monkeypatch.setattr(TrainSettings, "validate", lambda _self: None)      # it refuses this device
    chosen: dict[str, Any] = {**_COMMON, "weight_average": "ema", "batch_size": 4, "snapshot_updates": (3,), "cuda_graphs": True}
    settings = TrainSettings(**chosen)

    def window(run: Path) -> dict[str, Any]:
        return train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt", prev_trainer_checkpoint=None, settings=settings)

    whole, cut = _phase_run(tmp_path / "whole"), _phase_run(tmp_path / "cut")
    want = window(whole)
    with monkeypatch.context() as mp:
        update = wavg.WeightAverage.update

        def dies_in_the_sixth(self: wavg.WeightAverage) -> None:
            if self.steps == 5:
                raise Killed
            update(self)

        mp.setattr(wavg.WeightAverage, "update", dies_in_the_sixth)
        with pytest.raises(Killed):
            window(cut)
    got = window(cut)
    assert (want["resumed_from_snapshot"], got["resumed_from_snapshot"]) == (None, 3)
    counts = got["cuda_graphs"]
    assert counts["replayed"] + counts["plain"] == got["updates"] > 6
    average = {"recorded": want["cuda_graphs"]["average"]["recorded"] + 1, "replayed": got["updates"]}      # the new process records once more
    assert counts == {**want["cuda_graphs"], "average": average}
    for file in ("model.pt", wavg.AVERAGE_MODEL_FILE):
        x, y = (torch.load(run / "gen_0001" / "train" / file, map_location="cpu", weights_only=False) for run in (whole, cut))
        assert _same(x, y), file


def test_an_exact_epoch_is_refused_before_anything_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its loss is weighted by the whole epoch's row counts, which a recorded pass is not given."""
    from chess_anti_engine.simple_rl.learn import ScheduledSampler

    recorder = _Recorder()
    monkeypatch.setattr(ScheduledSampler, "exact_without_replacement", True, raising=False)
    with pytest.raises(ValueError, match="a recorded training pass refuses exact-epoch replay"):
        _trained(recorder)
    assert recorder.made == []


def test_the_loops_flag_reaches_the_settings_and_is_pinned(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    assert simple_rl_loop.ADDED_SINCE_PINNING["cuda_graphs"] is False
    run = tmp_path / "r"
    run.mkdir()
    argv = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path / "o"), "--generations", "1", "--device", "cuda"]
    off, on = (simple_rl_loop.parser().parse_args([*argv, *more]) for more in ([], ["--cuda-graphs"]))
    assert simple_rl_loop.train_settings(off, run).cuda_graphs is False
    assert simple_rl_loop.train_settings(on, run).cuda_graphs is True
    simple_rl_loop.check_run_config(off, run)
    with pytest.raises(SystemExit, match="cuda_graphs"):
        simple_rl_loop.check_run_config(on, run)


def test_the_probe_of_torch_compile_speaks_only_of_a_compiled_model(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    _, t = _trained(windows=(4, 4))
    assert t._compile_probe_steps_remaining == 0
    assert "torch.compile probe" not in caplog.text
    monkeypatch.setattr("chess_anti_engine.train.trainer.apply_compile", lambda model, **_: torch.compile(model))
    compiled = build_trainer(tiny_model_config(), TrainSettings(device="cpu"), log_dir=None)
    assert compiled._compile_probe_steps_remaining == 10


@needs_cuda
@pytest.mark.parametrize("net", [None, _links()])
def test_on_a_card_the_real_graph_leaves_the_same_net(net: Any) -> None:
    plain, _ = _trained(device="cuda", net=net)
    again, _ = _trained(device="cuda", net=net)
    recorded, t = _trained(pass_graph.record_on_card, device="cuda", net=net)
    if _differ(plain, again):       # this card repeats no training exactly: the graph may not add to that
        def away(net: dict[str, Any]) -> float:
            return sum(float((net[k].double() - plain[k].double()).square().sum()) for k in plain if k.startswith("weight ")) ** 0.5

        assert away(recorded) <= 2 * away(again)
    else:
        assert _differ(plain, recorded) == []
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 1, "replayed": 6, "plain": 2}
