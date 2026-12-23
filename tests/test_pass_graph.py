"""A recorded training pass (train/pass_graph.py) trains the same net as one that launches its kernels one by one.

A CPU has no graphs, so most tests use a recorder that does what a card does, as far as the trainer can see: nothing is computed while it
records, and every replay computes from the same inputs into the same memory. The last test needs a card.
"""
from __future__ import annotations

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

from chess_anti_engine.encoding.lc0 import LC0_HISTORY_ROOT_LEGACY_META
from chess_anti_engine.model import with_trunk_parts
from chess_anti_engine.simple_rl import weight_average as wavg
from chess_anti_engine.simple_rl.learn import TrainSettings, attach_value_head_lr, build_trainer, train_generation
from chess_anti_engine.train import pass_graph
from chess_anti_engine.train.trainer import Trainer
from chess_anti_engine.utils.architecture import TrunkParts
from tests.simple_rl_helpers import tiny_model_config

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
ROWS = 60                       # seven batches of eight and a short one of four


def _tensors(made: pass_graph._Recording) -> list[torch.Tensor]:
    return [*made.losses.values(), *(x for pair in made.accuracy.values() for x in pair), *(g for _, g in made.grads if g is not None),
            made.grad_norm]


class _Recorder:
    """A card's recorder for a pass (which returns its results) and for an average's update (which works in place)."""

    def __init__(self) -> None:
        self.made: list[str] = []

    def __call__(self, work: Callable[[], Any]) -> tuple[Any, Callable[[], None]]:
        if getattr(work, "__name__", "") == "_accumulate":
            self.made.append("average")
            return None, work
        self.made.append("pass")
        out = work()
        memory = _tensors(out)
        for t in memory:
            t.fill_(math.nan)

        def replay() -> None:
            for t, new in zip(memory, _tensors(work()), strict=True):
                t.copy_(new)

        return out, replay


def _batches() -> list[np.ndarray]:
    return [np.arange(i, min(i + 8, ROWS)) for i in range(0, ROWS, 8)]


def _links() -> Any:
    """The parts of the small net after lc0's BT6: attention links, edge state, gates, no smolgen."""
    parts = TrunkParts(pair_links=True, pair_channels=4, link_query_key=True, policy_link=True, edge_channels=4, edge_sites=(0,), edge_hidden=8,
                       output_gate=True, gated_ffn=True, pre_norm=True)
    return with_trunk_parts(dataclasses.replace(tiny_model_config(), num_layers=2, use_smolgen=False,
                                                input_history_encoding=LC0_HISTORY_ROOT_LEGACY_META), parts)


def _trained(record: Any = None, *, net: Any = None, device: str = "cpu", between: Callable[[Trainer, int], None] | None = None, windows: tuple[int, ...] = (8,),
             **settings: Any) -> tuple[dict[str, Any], Trainer]:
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
    sampler = _scheduled(ROWS, _batches())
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
def test_a_replayed_pass_leaves_the_same_net_optimizer_average_and_metrics(settings: dict[str, Any]) -> None:
    recorder = _Recorder()
    plain, _ = _trained(**settings)
    recorded, t = _trained(recorder, **settings)
    assert _differ(plain, recorded) == []
    # Seven equal batches: one plain, six replayed. The short last one has another shape and another scale, and runs plainly.
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 1, "replayed": 6, "plain": 2}
    assert recorder.made == ["average", "pass"]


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


@pytest.mark.parametrize("change", [_moved_weight, _moved_buffer, _frozen_weight])
def test_a_tensor_of_the_net_that_moves_or_freezes_ends_the_recording(change: Callable[[Trainer], None]) -> None:
    """A real recording would go on reading the old memory. The stand-in cannot show that, so the count has to."""
    def between(t: Trainer, update: int) -> None:
        if update == 3:
            change(t)

    plain, _ = _trained(between=between)
    recorded, t = _trained(_Recorder(), between=between)
    assert _differ(plain, recorded) == []
    assert t._pass_graph is not None
    assert t._pass_graph.counts == {"recorded": 2, "replayed": 5, "plain": 3}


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


@pytest.mark.parametrize(("against", "settings"), [
    ("device cpu", {"device": "cpu"}), ("accum_steps 2", {"accum_steps": 2}), ("a KL anchor", {"kl_policy": 0.1}),
    ("a KL anchor", {"kl_wdl": 0.1}), ("w_sibling", {"w_sibling": 0.1, "sibling_dir": "x"}), ("optimizer aurora", {"optimizer": "aurora"}),
    ("optimizer muon", {"optimizer": "muon"})])
def test_the_settings_refuse_it_before_a_collect_is_spent(against: str, settings: dict[str, Any]) -> None:
    settings = {"device": "cuda", **settings}
    TrainSettings(**settings).validate()
    with pytest.raises(ValueError, match=against):
        TrainSettings(**settings, cuda_graphs=True).validate()


def test_the_loops_phase_uses_it_says_so_and_seals_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert recorder.made == ["average", "pass"]
    sealed = {k: json.loads((runs[k] / "gen_0001" / "train" / "manifest.json").read_text()) for k in runs}
    assert sealed["on"]["config"]["settings"]["cuda_graphs"] is True
    assert sealed["on"]["summary"]["cuda_graphs"] == counts
    assert "cuda_graphs" not in json.dumps(sealed["off"])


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
