"""The test in docs/experiments/2026-12-23-faster-self-play-forward.md: its two rewritten networks are the same network, and its rule reads made-up runs right."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.uci.model_loader import enable_search_heads_only

SOURCE = Path(__file__).resolve().parents[1] / "docs/experiments/source/2026-12-23-faster-self-play-forward"
POSITIONS, MOVES = 4096, 10
STATS = {"replays": 9, "captures": 7, "eager_over_max_rows": 0, "eager_over_max_graphs": 0}
CARD_MS = {"64": 1.6, "96": 1.9, "128": 2.3, "256": 3.975, "512": 8.601}      # today's graphs on the card, by rows
WEIGHTS = {"today": "float32", "lean": "bfloat16", "lean16": "float16"}


def _load(name: str) -> Any:
    loader = SourceFileLoader(name, str(SOURCE / f"{name}.py.txt"))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the rewritten networks

def _net(**changes: Any) -> Any:
    """A tiny net of the line's design with no weight at zero, so that every term counts."""
    torch.manual_seed(5)
    settings: dict[str, Any] = {
        "kind": "transformer", "embed_dim": 32, "num_layers": 2, "num_heads": 2, "ffn_mult": 1.5, "qkv_projection": "split", "use_smolgen": True,
        "smolgen_mode": "per_layer", "smolgen_hidden_channels": 8, "smolgen_hidden_sz": 16, "smolgen_gen_sz": 8, "smolgen_bias_norm": "center_rms",
        "smolgen_bias_scale": "layer_head", "smolgen_relation_basis": True, "use_deepnorm": True, "input_pos_encoding": "arc_adapter",
        "input_extra_features": "v2_threats", "policy_embedding_mode": "linear", "categorical_head_coupled": True, **changes}
    model = build_model(ModelConfig(**settings)).eval()
    with torch.no_grad():
        for w in model.parameters():
            w.add_(0.05 * torch.randn_like(w))
    enable_search_heads_only(model, volatility=False)
    return model


def _planes(rows: int) -> torch.Tensor:
    return (torch.rand((rows, 175, 8, 8), generator=torch.Generator().manual_seed(6)) < 0.2).float()


def test_lean16_is_the_same_network_in_exact_arithmetic() -> None:
    fastnet, x = _load("fastnet"), _planes(12)
    with torch.no_grad():
        want = _net()(x)
        got = fastnet.make_lean16(_net(), dtype=torch.float32)(x)
        half = fastnet.make_lean16(_net())(x)
    assert set(got) == set(want) == {"policy_own", "wdl"}
    for k, v in want.items():
        assert v.abs().max() > 0.1
        torch.testing.assert_close(got[k], v, atol=2e-5, rtol=2e-5)
        assert half[k].dtype == torch.float32
        torch.testing.assert_close(half[k], v, atol=2e-2, rtol=2e-2)
        assert not torch.equal(half[k], v)     # it did run in fp16


@pytest.mark.parametrize("part", ["relation_weight", "scale", "gate", "log_temp", "pos_adapter"])
def test_a_term_that_a_rewrite_folds_away_still_counts(part: str) -> None:
    """Each folded weight is changed in the original before the rewrite: the rewrite has to follow it."""
    fastnet, x = _load("fastnet"), _planes(6)

    def changed() -> Any:
        m = _net()
        weight = {"relation_weight": m.layer_smolgens[1].relation_weight.weight, "scale": m.smolgen_layer_head_scale, "gate": m._embed_gate_mul_raw,
                  "log_temp": m.policy_own.log_temp, "pos_adapter": m.pos_adapter.weight}[part]
        with torch.no_grad():
            weight.add_(0.7)
        return m
    with torch.no_grad():
        plain, want, got = _net()(x)["policy_own"], changed()(x)["policy_own"], fastnet.make_lean16(changed(), dtype=torch.float32)(x)["policy_own"]
    assert (want - plain).abs().max() > 1e-3
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


def test_a_net_of_another_design_is_refused() -> None:
    fastnet = _load("fastnet")
    for changes, said in (({"qkv_projection": "fused"}, "split q, k, v"), ({"smolgen_bias_norm": "none"}, "bias norm and scale"), ({"smolgen_mode": "shared"}, "one smolgen a block")):
        for make in (fastnet.make_lean, fastnet.make_lean16):
            with pytest.raises(ValueError, match=said):
                make(_net(**changes))


def _shape(monkeypatch: pytest.MonkeyPatch, name: str) -> tuple[Any, Any]:
    monkeypatch.setitem(sys.modules, "fastnet", _load("fastnet"))
    shapes = _load("shapes")
    monkeypatch.setitem(shapes.SHAPES, "tiny", (2, 16, 1))
    monkeypatch.setitem(shapes.SHAPES, "tiny, no attention", (2, 16, 0))
    monkeypatch.setattr(shapes, "TOKEN", 32)
    return shapes, shapes.make_shape(_net(num_layers=1), name)


@pytest.mark.parametrize("name", ["tiny", "tiny, no attention"])
def test_a_shape_is_what_the_record_says(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    shapes, model = _shape(monkeypatch, name)
    x = _planes(5)
    with torch.no_grad():
        out = model(x)
        trunk = model.fast_trunk
        tokens = trunk(x.to(dtype=torch.bfloat16, memory_format=torch.channels_last))
        # by hand, in fp32: every second block feeds the mean and the maximum of a quarter of its channels back
        y = torch.relu(torch.nn.functional.conv2d(x, trunk.stem.weight.float(), trunk.stem.bias.float(), padding=1))
        for i, b in enumerate(trunk.blocks):
            z = torch.relu(torch.nn.functional.conv2d(y, b.a.weight.float(), b.a.bias.float(), padding=1))
            assert (b.back is not None) == (i == 1)
            if b.back is not None:
                g = z[:, :4].flatten(2)
                z = z + torch.nn.functional.linear(torch.cat((g.mean(2), g.amax(2)), 1), b.back.weight.float(), b.back.bias.float())[:, :, None, None]
            y = torch.relu(y + torch.nn.functional.conv2d(z, b.b.weight.float(), b.b.bias.float(), padding=1))
        want = torch.nn.functional.linear(y.flatten(2).transpose(1, 2), trunk.last.weight.float(), trunk.last.bias.float())
    torch.testing.assert_close(tokens.float(), want, atol=2e-2, rtol=2e-2)
    assert {k: tuple(v.shape) for k, v in out.items()} == {"policy_own": (5, 1858), "wdl": (5, 3)}
    assert all(v.isfinite().all() for v in out.values())
    assert len(model.fast_blocks) == (name == "tiny")
    assert any(k.startswith("qkv") for k in model.fast_weights) == (name == "tiny")
    assert not any(k.startswith("embed") for k in model.fast_weights)
    assert shapes.parameters(model) < sum(w.numel() for w in model.parameters())


# ---------------------------------------------------------------- the rule

def _replay(faster: float) -> dict[str, Any]:
    return {"replay_ms_and_share_waiting": {n: [[x / faster, 0.9]] * 3 for n, x in CARD_MS.items()}}


class Run:
    """A finished run, written and not measured. ``rate`` maps an arm to its rows a second against today's; ``off`` to its distance from the fp32 network."""

    def __init__(self, fwd: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.fwd, self.out, self.fwd_moves = fwd, root / "run", torch.empty(0)
        (root / "inputs").mkdir(parents=True)
        self.out.mkdir()
        (root / "inputs/mix.json").write_text(json.dumps({"sequence": [[128, 1536, 96]], "live_share_of_rows_sent": 0.85}))
        monkeypatch.setattr(fwd, "BANK", root)
        self.rate = {"today": 1.0, "lean": 1.40, "lean16": 1.70}
        self.off = {"today": 0.02, "lean": 0.02, "lean16": 0.004}
        self.move = {"fp32": 1.0, "today": 0.96, "lean": 0.96, "lean16": 0.99}
        self.target = {"fp32": 0.0, "today": 0.02, "lean": 0.02, "lean16": 0.004}
        self.base, self.known, self.stored = 60000.0, 1.0, 0.0005
        self.alone: dict[str, float] = {}       # an arm's speed by the card's time alone, where it is not that of six processes
        self.not_finite: dict[str, int] = {}
        self.roots = 2048
        self.odd = 0                            # positions at which lean16's prior is upside down
        self.facts = {a: {"form": a, "weights": w, "graphs": True, "stats": dict(STATS)} for a, w in WEIGHTS.items()}

    def write(self, cells: int = 1) -> Any:
        rng = np.random.default_rng(3)
        rows = np.repeat(np.arange(POSITIONS), MOVES)
        policy, wdl = np.tile(np.linspace(3, 0, MOVES), POSITIONS).astype(np.float32), rng.normal(size=(POSITIONS, 3)).astype(np.float32)
        refs: dict[str, Any] = {"fp32|policy": policy, "fp32|wdl": wdl, "today16|policy": policy, "today16|wdl": wdl, "legal_rows": rows}
        np.savez(self.out / "refs.npz", **refs)
        self.put("refs", {"finished": True})
        for arm, off in self.off.items():
            noise = np.random.default_rng(4)
            mine = policy + off * noise.normal(size=policy.shape)
            if arm == "lean16":
                mine[:self.odd * MOVES] = np.tile(np.linspace(0, 3, MOVES), self.odd)
            np.savez(self.out / f"one_{arm}.npz", policy=mine, wdl=wdl + 0.3 * off * noise.normal(size=wdl.shape))
            self.put(f"one_{arm}", {"finished": True, "device": "cuda", "stored": {"mean": self.stored},
                                    **_replay(self.alone.get(arm, self.rate[arm]) / (self.known if arm == "today" else 1.0))})
        self.put("search", {"finished": True, "arms": {a: {"against fp32": {"same_move": m, "target_tv_mean": self.target[a]},
                                                           "answers": {"rows": 9000, "not_finite": self.not_finite.get(a, 0)}, "roots": self.roots} for a, m in self.move.items()}})
        for k in range(cells):
            runs = [{"arm": a, "ready_s": 9.0, "workers": [{"facts": self.facts[a]}],
                     "windows": [{"rows_per_s": self.base * self.rate[a], "workers": [{"facts": self.facts[a]}]}] * 2} for a in self.fwd.ORDER]
            self.put(f"mix{k + 1}", {"finished": True, "order": list(self.fwd.ORDER), "runs": runs})
        return self

    def put(self, name: str, value: dict[str, Any]) -> None:
        (self.out / f"{name}.json").write_text(json.dumps({"cell": name, "made_by": self.fwd.made_by(self.out), **value}))

    def verdict(self) -> tuple[str, str]:
        r = self.fwd.decide(self.out)
        return r["verdict"], r.get("arm", "")


@pytest.fixture
def made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    return Run(_load("fwdtest"), tmp_path, monkeypatch)


@pytest.mark.parametrize(("lean16", "lean", "cells", "want"), [
    (1.70, 1.40, 1, ("YES", "lean16")),
    (1.54, 1.40, 1, ("YES", "lean16")),                       # the range is at least 2.3 % on each side
    (1.52, 1.40, 1, ("NOT RESOLVED at 1.5", "lean16")),
    (1.50, 1.40, 3, ("SMALLER GAIN", "lean16")),              # still open after the third cell: the lower word
    (1.40, 1.30, 1, ("SMALLER GAIN", "lean16")),
    (1.40, 1.26, 1, ("SMALLER GAIN", "lean16")),              # an open question about the slower arm holds nobody up
    (1.26, 1.10, 1, ("NOT RESOLVED at 1.25", "lean16")),
    (1.25, 1.10, 3, ("NO", "lean16")),
    (1.10, 1.05, 1, ("NO", "lean16")),
    (1.20, 1.60, 1, ("YES", "lean")),
])
def test_the_words(made: Run, lean16: float, lean: float, cells: int, want: tuple[str, str]) -> None:
    made.rate.update(lean16=lean16, lean=lean)
    assert made.write(cells).verdict() == want


@pytest.mark.parametrize("break_it", [
    lambda r: r.off.update(lean16=0.03),                       # 1.5 times as far as today
    lambda r: r.off.update(today=0.2, lean16=0.2),             # as today, but both are over the cap
    lambda r: r.off.update(lean16=float("nan")),
    lambda r: r.move.update(lean16=0.94),
    lambda r: r.target.update(lean16=0.03),
    lambda r: vars(r).update(odd=5),                           # wrong at five positions: only the cap on the largest error sees it
    lambda r: r.not_finite.update(lean16=1),                   # seen only inside the searches
])
def test_a_fast_arm_with_worse_answers_cannot_win(made: Run, break_it: Any) -> None:
    break_it(made)
    r = made.write().fwd.decide(made.out)
    assert r["arms"]["lean16"]["word"] == "NO", r["arms"]["lean16"]
    assert (r["verdict"], r["arm"]) == ("SMALLER GAIN", "lean")


@pytest.mark.parametrize("speed", [1.7, 1.1])                    # also when the arms are too slow anyway
@pytest.mark.parametrize("cell", ["search", "refs"])
def test_answers_that_were_never_compared_are_unread(made: Run, cell: str, speed: float) -> None:
    made.rate.update(lean=speed, lean16=speed)
    made.write()
    assert made.verdict()[0] == ("YES" if speed == 1.7 else "NO")
    made.put(cell, {"finished": False, "arms": {}})
    assert made.verdict()[0] == "UNREAD"


@pytest.mark.parametrize(("speed", "verdict"), [(1.7, "YES"), (1.51, "NOT RESOLVED at 1.5"), (1.35, "SMALLER GAIN"), (1.1, "NO")])
def test_the_deciding_cell_is_played_again_only_after_not_resolved(made: Run, monkeypatch: pytest.MonkeyPatch, speed: float, verdict: str) -> None:
    f = made.fwd
    played: list[str] = []

    class Driver:
        out, dry, gate, budget, device = made.out, False, None, 60.0, "cuda"

        def __init__(self, _: Any) -> None: ...

        def mix(self, name: str, *_: Any) -> None:
            played.append(name)
    monkeypatch.setattr(f, "Driver", Driver)
    monkeypatch.setattr(f, "read", lambda _: None)
    monkeypatch.setattr(f, "stop_on_signals", lambda: None)
    made.rate.update(lean=speed, lean16=speed)
    assert made.write().verdict()[0] == verdict
    again = argparse.Namespace(dry=False, redo=[], again=True)
    if verdict.startswith("NOT RESOLVED"):
        f.run(again)
    else:
        with pytest.raises(SystemExit):
            f.run(again)
    assert played == (["mix2"] if verdict.startswith("NOT RESOLVED") else [])


# What a crew needs until it is ready and for a window, of the 100 s that are left; the windows that it gets.
@pytest.mark.parametrize(("start_s", "window_s", "windows"), [(5, 8, 2), (80, 8, 2), (90, 8, 0), (80, 15, 1), (80, 500, 0), (500, 8, 0)])
def test_no_crew_runs_past_the_time_limit(made: Run, monkeypatch: pytest.MonkeyPatch, start_s: float, window_s: float, windows: int) -> None:
    f = made.fwd
    d = f.Driver.__new__(f.Driver)

    def takes(seconds: float, limit: float) -> None:
        d.budget -= min(seconds, limit)
        if seconds > limit:
            raise TimeoutError

    class Crew:
        def __init__(self, *_: Any) -> None: ...

        def lines(self, limit: float) -> list[dict[str, Any]]:
            takes(start_s, limit)
            return [{"ready_s": start_s}]

        def window(self, _plan: Any, seconds: float, limit: float) -> dict[str, float]:
            assert limit > seconds                  # none begins that could not end in time
            takes(window_s, limit)
            return {"rows_per_s": 1.0}

        def close(self, limit: float) -> None:
            d.budget -= min(30.0, limit)

        def kill(self) -> None: ...
    vars(d).update(out=made.out, dry=False, budget=100.0, started=f.time.monotonic(), procs=6, gate=None, made_by=f.made_by(made.out), may_start=lambda: None)
    monkeypatch.setattr(f, "Crew", Crew)
    done = d.mix("mix1", ["today"], (4,), [[4]], 8.0)
    cell = f.load(made.out / "mix1.json")
    assert (done, cell["finished"], len(cell["runs"][0].get("windows", []))) == (windows == 2, windows == 2, windows)
    assert d.left() > -0.5


@pytest.mark.parametrize("break_it", [
    lambda r: r.facts["lean16"].update(form="today", weights="float32"),    # the rewrite did not take effect
    lambda r: r.facts["lean16"]["stats"].update(eager_over_max_rows=3),     # not from captured graphs
    lambda r: r.facts["today"]["stats"].update(replays=0),
    lambda r: vars(r).update(known=1.2),                                    # the control's time on the card is not the known one
    lambda r: vars(r).update(stored=0.01),                                  # not the net and the positions of the collect
    lambda r: vars(r).update(base=30000.0) or r.rate.update(lean16=1.4),    # the card gave less than play takes
    lambda r: vars(r).update(base=30000.0),                                 # ... which can also make a gain, not only hide one
    lambda r: r.alone.update(lean16=1.2, lean=1.2),                         # six processes gained more than the forward did
    lambda r: r.alone.update(lean16=float("nan"), lean=float("nan")),
    lambda r: vars(r).update(roots=2047),
    lambda r: vars(r.fwd).update(POSITIONS=POSITIONS + 1),
])
def test_what_makes_a_run_unread(made: Run, break_it: Any) -> None:
    break_it(made)
    assert made.write().verdict()[0] == "UNREAD"


def test_gross_errors_at_a_few_positions_hide_in_the_mean(made: Run) -> None:
    made.odd = 5
    r = made.write().fwd.distances(made.out)["lean16"]
    assert r["prior"] < made.fwd.CAPS["prior"] < made.fwd.CAPS["prior_max"] < r["prior_max"]


@pytest.mark.parametrize("cell", ["one_today", "one_lean16", "refs", "search", "mix1"])
def test_a_cell_that_other_code_made_is_not_read(made: Run, cell: str) -> None:
    assert made.write().verdict()[0] == "YES"
    made.put(cell, {**json.loads((made.out / f"{cell}.json").read_text()), "made_by": {"scripts": "0", "pin": None}})
    assert made.verdict()[0] != "YES"
    made.write()
    (made.out / "pin.json").write_text('{"pin": "another commit"}')
    assert made.verdict()[0] == "UNREAD"


def test_the_driver_sets_a_cell_of_other_code_aside(made: Run) -> None:
    f = made.fwd
    d = f.Driver.__new__(f.Driver)
    d.out = made.write().out
    assert d.kept("mix1")
    made.put("mix1", {"finished": True, "made_by": None})
    assert not d.kept("mix1")
    assert not (made.out / "mix1.json").exists()
    assert len(list(made.out.glob("set-aside/mix1-*/mix1.json"))) == 1


def test_only_an_unread_part_is_played_anew(made: Run) -> None:
    f = made.fwd
    with pytest.raises(SystemExit):
        f.redo(made.write().out, ["mix1"])
    made.stored = 0.01
    made.write()
    with pytest.raises(SystemExit):
        f.redo(made.out, ["flat"])                  # not there
    f.redo(made.out, ["one_today"])
    assert not (made.out / "one_today.json").exists()
    assert len(list(made.out.glob("set-aside/one_today-*/one_today.*"))) == 2


def test_no_says_whether_the_speed_or_the_answers_failed(made: Run) -> None:
    f = made.fwd
    made.rate.update(lean=1.1, lean16=1.1)
    assert f.what_follows(made.write().fwd.decide(made.out)) == f.NEXT["NO"]
    made.rate.update(lean16=1.7)
    made.move.update(lean16=0.5)
    assert f.what_follows(made.write().fwd.decide(made.out)) == f.NO_ANSWERS


def test_an_answer_inside_a_search_that_is_not_a_number_is_counted(made: Run) -> None:
    class Evaluator:
        def evaluate_inplace_async(self, n: int, *, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor, None]:
            assert slot == 0
            p, w = torch.full((8, 4672), float("-inf")), torch.zeros(8, 3)
            p[:, made.fwd_moves] = 0.0              # what is no move is filled, and does not count
            if n == 3:
                p[1, made.fwd_moves[7]] = float("nan")
                w[2, 0] = float("inf")
                w[5, 0] = float("nan")              # a row that nobody asked for
            return p, w, None
    from chess_anti_engine.moves.torch_maps import compact_to_full_index
    made.fwd_moves = compact_to_full_index(torch.device("cpu"))
    ev = Evaluator()
    seen = made.fwd.watch(ev)
    for n in (2, 3, 4):
        ev.evaluate_inplace_async(n, slot=0)
    assert seen == {"rows": 9, "not_finite": 2}


def test_an_unfinished_deciding_cell_is_never_read(made: Run) -> None:
    cell = json.loads((made.write().out / "mix1.json").read_text())
    for change in ({"finished": False}, {"runs": cell["runs"][:-1]}, {"runs": [*cell["runs"][:-1], {**cell["runs"][-1], "beside_another_job": "x"}]}):
        made.put("mix1", {**cell, **change})
        assert made.verdict()[0] == "UNREAD"


@pytest.mark.parametrize("wait", [0.0, 60.0])
def test_waiting_for_the_card_uses_up_the_time_of_a_cell(made: Run, monkeypatch: pytest.MonkeyPatch, wait: float) -> None:
    f, started = made.fwd, []

    class Child:
        def __init__(self, *_: Any, **__: Any) -> None:
            started.append(1)

        def wait(self, limit: float | None = None) -> int:
            assert limit is not None
            assert limit <= 100 - wait
            return 0

        def poll(self) -> int:
            return 0
    d = f.Driver.__new__(f.Driver)
    vars(d).update(out=made.out, dry=False, budget=100.0, started=f.time.monotonic(), python=["python"], env={}, device="cuda", made_by=f.made_by(made.out),
                   may_start=lambda: vars(d).update(budget=100.0 - wait))
    (made.out / "logs").mkdir()
    monkeypatch.setattr(f.subprocess, "Popen", Child)
    d.child("refs", "refs", (4,), reserve=0)
    assert len(started) == (wait == 0)
    assert f.load(made.out / "refs.json").get("skipped") == ("no time left" if wait else None)


def test_the_estimate_of_a_generation(made: Run) -> None:
    f = made.fwd
    for play_s, generation_s in f.PLAY.values():
        assert f.generations(1.0, play_s, generation_s) == (1.0, 1.0)
        low, high = f.generations(1.5, play_s, generation_s)
        assert 1.11 < low < high < 1.21
    # the share gives back the play times that it was read from (card, play by the clock)
    for card, play in ((1.46, 1.21), (1.46, 1.26), (1.50, 1.30), (1.92, 1.53), (2.19, 1.58), (2.19, 1.75)):
        low, high = (1 + share * (card - 1) for share in f.SHARE)
        assert low - 0.03 <= play <= high + 0.03


# ---------------------------------------------------------------- the second part: convolutional shapes

def _shapes(made: Run, speed: dict[str, float], *, copies: float = 0.0) -> dict[str, Any]:
    """Finished cells of the second part: ``speed`` maps a shape to its speed on the card against today's net; ``copies``: added to every forward of six processes."""
    f = made.write().fwd
    for k, v in speed.items():
        made.put(f"shape_{k}", {"finished": True, "parameters": 7e6, "settings": {k: _replay(v / 1.2), f"{k}:tuned": _replay(v)}})
    first = f.decide(made.out)
    form = f.best_form(first)
    able = [f"{k}:tuned" for k in speed if f.reach(made.out, f"{k}:tuned", form)[0]]
    unit = f.mean_ms(json.loads((made.out / "one_today.json").read_text()))
    rate = {**made.rate, **{f"{k}:tuned": (unit + copies) / (unit / v + copies) for k, v in speed.items()}}
    facts = {**made.facts, **{f"{k}:tuned": {"form": f"{k}:tuned", "weights": "bfloat16", "graphs": True, "stats": dict(STATS)} for k in speed}}
    order = f.shape_order(["today", *([form] if form else []), *able])
    made.put("shapes_mix", {"finished": True, "order": order, "runs": [
        {"arm": a, "workers": [{"facts": facts[a]}], "windows": [{"rows_per_s": made.base * rate[a], "workers": [{"facts": facts[a]}]}] * 2} for a in order]})
    return f.decide_shapes(made.out, first)


def test_both_lines_must_be_passed(made: Run) -> None:
    assert (made.fwd.SHAPE_TODAY, made.fwd.SHAPE_BEST) == (2.0, 2.0)
    speed = dict(zip(made.fwd.SHAPES, (3.7, 3.3, 1.7), strict=True))   # the best rewritten form gives 1.70: its line is at 3.40
    r = _shapes(made, speed)
    words = {k: x["word"] for k, x in r["shapes"].items()}
    assert r["form"] == "lean16"
    assert words == dict(zip(made.fwd.SHAPES, ("GO ON", "STOP", "STOP"), strict=True))
    assert r["verdict"] == "GO ON"
    assert r["shapes"][made.fwd.SHAPES[0]]["setting"].endswith(":tuned")       # the faster of the two settings
    assert [r["shapes"][k]["why"] for k in made.fwd.SHAPES] == ["both lines", "a line is missed", "the card's time alone rules it out"]
    low, high = r["shapes"][made.fwd.SHAPES[0]]["generations_against_form"]["quiet machine"]
    assert 1.1 < low < high < 1.3


def test_a_rewritten_form_slower_than_today_does_not_lower_the_line_against_today(made: Run) -> None:
    made.rate.update(lean=0.90, lean16=0.93)
    r = _shapes(made, dict.fromkeys(made.fwd.SHAPES, 1.95))      # 2.1 times the rewritten form, but not twice today's net
    assert all(x["factor_form"][0] > made.fwd.SHAPE_BEST and x["word"] == "STOP" for x in r["shapes"].values())


def test_copies_that_do_not_shrink_can_cost_a_shape_its_place(made: Run) -> None:
    r = _shapes(made, dict.fromkeys(made.fwd.SHAPES, 3.7), copies=1.0)
    assert {x["why"] for x in r["shapes"].values()} == {"a line is missed"}


def test_without_a_rewritten_form_that_keeps_the_answers_only_todays_line_counts(made: Run) -> None:
    made.move.update(lean=0.9, lean16=0.9)
    r = _shapes(made, dict.fromkeys(made.fwd.SHAPES, 2.1))
    assert r["form"] is None
    assert r["verdict"] == "GO ON"


@pytest.mark.parametrize("change", [
    lambda c: c.update(finished=False),
    lambda c: c["runs"][-1].update(error="x"),
    lambda c: c["runs"][-1]["workers"][0]["facts"].update(form="today"),
    lambda c: c.update(runs=[r for r in c["runs"] if r["arm"] != "lean16"]),
    lambda c: c.update(made_by=None),
    lambda c: [w.update(rows_per_s=w["rows_per_s"] / 2) for r in c["runs"] for w in r["windows"]],                       # a starved card
    lambda c: [w.update(rows_per_s=w["rows_per_s"] * 1.2) for r in c["runs"] if ":" in r["arm"] for w in r["windows"]],  # more than the forward gained
])
def test_a_second_part_that_did_not_finish_is_unread(made: Run, change: Any) -> None:
    f = made.fwd
    assert _shapes(made, dict.fromkeys(f.SHAPES, 3.7))["verdict"] == "GO ON"
    cell = json.loads((made.out / "shapes_mix.json").read_text())
    change(cell)
    made.put("shapes_mix", cell)
    assert f.decide_shapes(made.out, f.decide(made.out))["verdict"] == "UNREAD"


def test_each_arm_plays_once_in_each_round(made: Run) -> None:
    for n in (3, 4, 5):
        arms = [str(i) for i in range(n)]
        order = made.fwd.shape_order(arms)
        assert [sorted(order[k:k + n]) for k in (0, n, 2 * n)] == [arms] * 3
        assert all(len({order[k + i] for k in (0, n, 2 * n)}) >= 2 for i in range(n) if n > 3)


@pytest.mark.parametrize("hangs", ["a window", "the end"])
def test_a_real_crew_is_ended_at_its_limit(made: Run, tmp_path: Path, hangs: str) -> None:
    """Real processes: one that gives no answer to a window, and one that does not end when it is told to."""
    worker = tmp_path / "worker.py"
    worker.write_text("import sys, time\nprint('{\"ready_s\": 0}', flush=True)\nsys.stdin.readline()\ntime.sleep(60)\n")
    (made.out / "logs").mkdir()
    crew = made.fwd.Crew(types.SimpleNamespace(out=made.out, python=[sys.executable, str(worker)], device="cpu", dry=False, env=None), "today", (4,), 2, 4)
    try:
        assert len(crew.lines(30.0)) == 2
        begun = time.monotonic()
        if hangs == "a window":
            with pytest.raises(TimeoutError):
                crew.window([[4]], 0.1, 0.5)
        else:
            crew.close(0.5)
            assert all(p.poll() is not None for p in crew.procs)
        assert time.monotonic() - begun < 10
    finally:
        crew.kill()


# ---------------------------------------------------------------- the verdict, from the readings

READINGS = json.loads((SOURCE / "readings.json").read_text())


def _crews(part: str, arm: str) -> list[float]:
    return [(a + b) / 2 for name, a, b in READINGS[part] if name == arm]


@pytest.mark.parametrize(("arm", "want", "word"), [("lean", (1.04, 1.06, 1.09), "NO"), ("lean16", (1.09, 1.12, 1.14), "NO")])
def test_the_verdict_of_the_first_part(made: Run, arm: str, want: tuple[float, ...], word: str) -> None:
    got = made.fwd.interval(_crews("crews_first_part", arm), _crews("crews_first_part", "today"))
    assert tuple(round(x, 2) for x in got) == want
    assert made.fwd.judge(got[0], got[2], 1) == word == READINGS["words"][arm]


@pytest.mark.parametrize(("arm", "today", "form"), [
    ("conv6x224:tuned", (2.82, 2.92, 3.02), (2.50, 2.59, 2.69)),
    ("conv12x160", (2.49, 2.55, 2.61), (2.21, 2.26, 2.31)),
    ("conv4x256+2", (2.12, 2.17, 2.22), (1.88, 1.92, 1.97))])
def test_the_verdict_of_the_second_part(made: Run, arm: str, today: tuple[float, ...], form: tuple[float, ...]) -> None:
    f, mine = made.fwd, _crews("crews_second_part", arm)
    a, b = (f.interval(mine, _crews("crews_second_part", x)) for x in ("today", "lean16"))
    assert (tuple(round(x, 2) for x in a), tuple(round(x, 2) for x in b)) == (today, form)
    assert ("GO ON" if a[0] >= f.SHAPE_TODAY and b[0] >= f.SHAPE_BEST else "STOP") == READINGS["words"][arm.split(":")[0]]


def test_the_compiled_form_takes_most_of_the_shapes_lead() -> None:
    """On one scale: the captured lean16 was timed in both ways, and tells by how much the way of the compiled ones reads lower."""
    card, other = READINGS["card_ms_by_rows"], READINGS["compiled_ms_by_rows"]
    scale = {n: card["lean16"][n] / other["lean16, captured"][n]["ms"] for n in ("170", "512")}
    ms = {k: {n: other[k][n]["ms"] * scale[n] for n in scale} for k in ("lean16, compiled", "today, compiled")}
    assert [round(100 * (1 - 1 / x)) for x in scale.values()] == [4, 7]
    assert {k: [round(x, 2) for x in v.values()] for k, v in ms.items()} == {"lean16, compiled": [1.50, 3.75], "today, compiled": [1.83, 5.98]}

    def times(over: dict[str, float], under: dict[str, float]) -> list[float]:
        return [round(over[n] / under[n], 2) for n in scale]
    compiled = ms["lean16, compiled"]
    assert times(card["today"], compiled) == [2.18, 2.45]
    assert times(card["lean16"], compiled) == [1.92, 1.79]
    assert times(compiled, card["conv6x224"]) == [1.48, 1.31]
    assert times(compiled, card["conv12x160"]) == [1.13, 1.25]


@pytest.mark.parametrize(("arm", "fixed", "rows", "waiting", "launch"), [("today", 0.74, 1.65, 1.0, 1.1), ("lean", 0.40, 1.75, 1.0, 1.1), ("lean16", 1.11, 1.10, 0.37, 2.0)])
def test_the_fixed_part_of_a_forward(arm: str, fixed: float, rows: float, waiting: float, launch: float) -> None:
    ms = READINGS["card_ms_by_rows"][arm]
    slope = (ms["512"] - ms["64"]) / 448
    assert (round(ms["64"] - 64 * slope, 2), round(100 * slope, 2)) == (fixed, rows)
    still = READINGS["share_of_replays_still_waiting_when_the_last_was_launched"][arm]
    assert min(still[n] for n in ("64", "96", "128", "170", "256")) == waiting
    assert round(READINGS["launch_ms_a_call_with_six_processes"][arm], 1) == launch


def _in_step(card: float, own: float) -> float:
    """Forwards of six players in a unit of time, all of whose work has a fixed length."""
    return 6 / max(6 * card, card + own)


def _at_random(card: float, own: float) -> float:
    """The same when every piece of work has a random length (exponential; mean value analysis of a closed queue)."""
    waiting = rate = 0.0
    for n in range(1, 7):
        here = card * (1 + waiting)
        rate = n / (here + own)
        waiting = rate * here
    return rate


def _own_work(rate: Any, used: float) -> float:
    """The players' own work between two forwards at which the card is used as much as ``used``; a forward of today's takes 1."""
    low, high = 0.0, 100.0
    while high - low > 1e-9:
        own = (low + high) / 2
        low, high = (own, high) if rate(1.0, own) > used else (low, own)
    return low


def _play(forward: float, used: float) -> list[float]:
    """How many times as fast play is with a forward ``forward`` times as fast: players in step, and at random."""
    return [rate(1 / forward, own) / rate(1.0, own) for rate in (_in_step, _at_random) for own in (_own_work(rate, used),)]


@pytest.mark.parametrize(("forward", "want"), [(2.3, (1.08, 1.31, 1.06, 1.23)), (2.92, (1.10, 1.36, 1.08, 1.26)), (1e9, (1.16, 1.49, 1.12, 1.35))])
def test_what_a_faster_forward_brings_when_the_players_queue(forward: float, want: tuple[float, ...]) -> None:
    play = _play(forward, 0.81)
    days = [360 / (360 - 284 + 284 / x) for x in play]
    assert all(math.isclose(a, b, abs_tol=0.00501) for a, b in zip((*play, *days), want, strict=True)), (play, days)


def test_the_queue_against_the_clock() -> None:
    """Slower nets, by the clock: 1.21 and 1.26 on a quiet machine for 1.46 times the card's time, 1.30 on a full one for 1.50 times."""
    assert [round(1 / x, 2) for x in _play(1 / 1.46, 0.81)] == [1.18, 1.28]
    assert [round(1 / x, 2) for x in _play(1 / 1.50, 0.62)] == [1.05, 1.17]
    full = []
    for i, used in ((0, 0.87), (1, 0.80)):                   # the use of the card that gives the clock's 1.30
        assert abs(1 / _play(1 / 1.50, used)[i] - 1.30) < 0.012
        full.append(round(616 / (616 - 416 + 416 / _play(2.92, used)[i]), 2))
    assert full == [1.07, 1.21]
