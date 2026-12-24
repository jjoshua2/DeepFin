"""The test in docs/experiments/2026-12-24-compiled-forward.md: its rule reads made-up runs right, and its compiled nets really are compiled, whole, for every size."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-compiled-forward.md"
POSITIONS, MOVES = 4096, 10
SIZES = (64, 96, 128, 170, 256, 340, 512)


def _load(name: str, folder: str) -> Any:
    loader = SourceFileLoader(name, str(DOCS / "source" / folder / f"{name}.py.txt"))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


@pytest.fixture
def cmp(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ("fwdtest", "cmptest"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    _load("fwdtest", "2026-12-23-faster-self-play-forward")
    c = _load("cmptest", "2026-12-24-compiled-forward")
    monkeypatch.setattr(c.F, "script_digest", lambda: "these files")
    yield c
    for name in ("fwdtest", "cmptest"):
        sys.modules.pop(name, None)


class Run:
    """A finished run, written and not measured. ``play``: an arm's rows a second at the line's load against today's; ``ready``: seconds until its crew is ready."""

    def __init__(self, c: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.c, self.out = c, root / "run"
        (root / "inputs").mkdir(parents=True)
        self.out.mkdir()
        (root / "inputs/mix.json").write_text(json.dumps({"sequence": [[128, 1536, 96]], "live_share_of_rows_sent": 0.85}))
        monkeypatch.setattr(c.F, "BANK", root)
        self.play = {"today": 1.0, "lean16": 1.05, "today_compiled": 1.20, "lean16_compiled": 1.28, "lean16_once": 1.26, c.SLOWER: 1 / 1.25}
        self.flat = {"today": 1.0, "lean16": 1.12, "today_compiled": 1.8, "lean16_compiled": 2.3, "lean16_once": 2.2, c.SLOWER: 1 / 1.46}
        self.ready = {"today": 8.0, "lean16": 9.0, "today_compiled": 40.0, "lean16_compiled": 28.0, "lean16_once": 13.0, c.SLOWER: 9.0}
        self.first = {"today_compiled": 30.0, "lean16_compiled": 20.0, "lean16_once": 10.0}
        self.off = {"today": 0.02, "lean16": 0.004, "today_compiled": 0.02, "lean16_compiled": 0.004, "lean16_once": 0.004}
        self.off_at: dict[tuple[str, int], float] = {}
        self.load = 45800.0
        self.waiting, self.slow = 0.9, 1.0      # replays still waiting at the last launch; how much slower the compiled arms are alone than with six processes
        self.skip: set[str] = set()
        self.without: set[str] = set()          # arms that did not enter the deciding cell
        self.swapped = True
        self.facts = {a: {"form": {c.SLOWER: "today", "lean16_once": "lean16_compiled"}.get(a, a), "weights": "float16" if a.startswith("lean16") else "float32", "graphs": True,
                          "blocks": 12 if a == c.SLOWER else 8, "stats": {"replays": 9, "captures": 7, "eager_over_max_rows": 0, "eager_over_max_graphs": 0},
                          **({"programs": 1 if a == "lean16_once" else 7, "breaks": 0} if a in c.COMPILED else {})} for a in self.play}

    def put(self, name: str, value: dict[str, Any]) -> None:
        if name not in self.skip:
            (self.out / f"{name}.json").write_text(json.dumps({"cell": name, "made_by": self.c.F.made_by(self.out), "finished": True, **value}))

    def decide(self) -> dict[str, Any]:
        rows, noise = np.repeat(np.arange(POSITIONS), MOVES), np.random.default_rng(4)
        policy, wdl = np.tile(np.linspace(3, 0, MOVES), POSITIONS), noise.normal(size=(POSITIONS, 3))
        refs: dict[str, Any] = {"fp32|policy": policy, "fp32|wdl": wdl, "legal_rows": rows}
        np.savez(self.out / "refs.npz", **refs)
        self.put("refs", {})
        a, b = noise.normal(size=policy.shape), 0.3 * noise.normal(size=wdl.shape)
        for arm, off in self.off.items():
            np.savez(self.out / f"one_{arm}.npz", policy=policy + off * a, wdl=wdl + off * b)
            slow, waiting = (self.slow, self.waiting) if arm in self.c.COMPILED else (1.0, 0.9)
            self.put(f"one_{arm}", {"device": "cuda", "stored": {"mean": 0.0005},
                                    "replay_ms_and_share_waiting": {n: [[x * slow / self.flat[arm], waiting]] * 3 for n, x in {"96": 2.1, "128": 2.5, "256": 4.36, "512": 9.2}.items()}})
            if arm in self.c.COMPILED:
                dump: dict[str, Any] = {}
                for n in SIZES:
                    k, x = POSITIONS - POSITIONS % n, self.off_at.get((arm, n), off)
                    dump.update({f"policy@{n}": (policy + x * a)[:k * MOVES], f"wdl@{n}": (wdl + x * b)[:k]})
                np.savez(self.out / f"next_{arm}.npz", **dump)
                self.put(f"next_{arm}", {"ready_s": self.first[arm], "swapped": {"equal": self.swapped}})
        self.put("search", {"arms": {k: {"against fp32": {"same_move": 0.95, "target_tv_mean": 0.02}, "answers": {"rows": 9000, "not_finite": 0}, "roots": 2048}
                                     for k in ("fp32", *self.off)}})
        self.put("crews", {"order": list(self.c.ORDER), "runs": [
            {"arm": arm, "ready_s": self.ready[arm], "workers": [{"facts": self.facts[arm], "by_size_s": dict.fromkeys(SIZES, 1.0), "memory": {"peak_host_mib": 2000.0}}],
             "windows": [{"kind": k, "rows_per_s": 56000 * self.flat[arm] if k == "flat" else self.load * self.play[arm], "workers": [{"facts": self.facts[arm]}]}
                         for k, _ in self.c.WINDOWS]} for arm in self.c.ORDER if arm not in self.without]})
        return self.c.decide(self.out)


@pytest.fixture
def made(cmp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Run:
    return Run(cmp, tmp_path, monkeypatch)


@pytest.mark.parametrize(("play", "ready", "want"), [
    (1.28, 13.0, "GO"), (1.28, 50.0, "START FIRST"), (1.10, 8.0, "NO"), (1.16, 8.0, "GO"), (1.16, 13.0, "START FIRST")])
def test_the_words(made: Run, play: float, ready: float, want: str) -> None:
    for arm in made.c.COMPILED:
        made.play[arm], made.ready[arm], made.first[arm] = play, ready, ready
    assert made.decide()["verdict"] == want


def test_the_start_is_paid_for(made: Run) -> None:
    """One program for all sizes plays a little slower than one a size, and wins by its start; a first start slower than the crews' counts instead of theirs."""
    r = made.decide()
    assert (r["verdict"], r["arm"]) == ("GO", "lean16_once")
    assert r["arms"]["lean16_once"]["start_costs_s"] == 5.0
    assert r["arms"]["lean16_compiled"]["start_costs_s"] == 20.0
    made.first["lean16_once"] = 90.0
    r = made.decide()
    assert r["arms"]["lean16_once"]["start_costs_s"] == 82.0
    assert r["arms"]["lean16_once"]["word"] == "START FIRST"
    assert r["arm"] != "lean16_once"


@pytest.mark.parametrize(("own_ready", "best"), [(18.0, "today_compiled"), (28.0, "lean16_once")])
def test_todays_own_code_is_preferred_when_it_is_close(made: Run, own_ready: float, best: str) -> None:
    made.play.update(today_compiled=1.26)
    made.ready["today_compiled"] = made.first["today_compiled"] = own_ready
    r = made.decide()
    assert (r["verdict"], r["arm"]) == ("GO", best)


def test_answers_at_one_batch_size_count(made: Run) -> None:
    """Every size is a program of its own: a fault in one of them must not hide behind the others."""
    made.off_at["lean16_once", 170] = 0.3
    r = made.decide()
    assert r["arms"]["lean16_once"]["word"] == "NO"
    assert "at 170 rows" in r["arms"]["lean16_once"]["why"]
    assert r["arm"] == "lean16_compiled"
    for arm in made.c.COMPILED:
        made.off_at[arm, 64] = 0.3
    assert made.decide()["verdict"] == "NO"


@pytest.mark.parametrize("fault", ["load", "control", "programs", "breaks", "once", "format", "crew", "today"])
def test_what_makes_the_run_unread(made: Run, fault: str) -> None:
    c = made.c
    if fault == "load":
        made.load *= 1.2
    elif fault == "control":
        made.play[c.SLOWER] = 1 / 1.05
    elif fault == "programs":
        made.facts["today_compiled"]["programs"] = 6
    elif fault == "breaks":
        made.facts["lean16_compiled"]["breaks"] = 1
    elif fault == "once":
        made.facts["lean16_once"]["programs"] = 7
    elif fault == "format":
        made.facts["lean16_once"]["weights"] = "float32"
    elif fault == "crew":
        made.skip.add("crews")
    else:
        made.skip.add("one_today")
    assert made.decide()["verdict"] == "UNREAD"


def test_a_gain_that_the_card_cannot_give(made: Run) -> None:
    """It makes an arm unread; a card's time that could not be read says nothing either way."""
    for waiting, want in ((0.9, "UNREAD"), (0.1, "GO")):
        made.waiting, made.slow = waiting, 2.0
        assert made.decide()["verdict"] == want


@pytest.mark.parametrize("cell", ["search", "refs", "next"])
def test_answers_that_were_never_compared_are_unread(made: Run, cell: str) -> None:
    made.skip.update([f"next_{a}" for a in made.c.COMPILED] if cell == "next" else [cell])
    assert made.decide()["verdict"] == "UNREAD"


@pytest.mark.parametrize("fault", ["it failed", "it did not find its programs"])
def test_an_arm_that_cannot_play_takes_nothing_from_the_others(made: Run, fault: str) -> None:
    if fault == "it failed":
        made.skip.add("next_lean16_once")
    else:
        made.first["lean16_once"] = 150.0
    made.without = {"lean16_once"}
    r = made.decide()
    assert set(made.c.out_of_play(made.out)) == {"lean16_once"}
    assert (r["verdict"], r["arm"], r["arms"]["lean16_once"]["word"]) == ("GO", "lean16_compiled", "UNREAD")
    made.without = set(made.c.COMPILED)
    assert made.decide()["verdict"] == "UNREAD"


def test_the_deciding_cell_ends_with_the_first_crew_that_fails(made: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    c, played = made.c, []

    class Crew:
        def __init__(self, _d: Any, arm: str, *_: Any) -> None:
            played.append(arm)

        def lines(self, _limit: float) -> list[dict[str, Any]]:
            if len(played) == 2:
                raise RuntimeError("a worker ended")
            return [{"ready_s": 1.0}]

        def window(self, *_: Any) -> dict[str, Any]:
            return {"rows_per_s": 1.0}

        def close(self, _limit: float) -> None: ...
        def kill(self) -> None: ...
    monkeypatch.setattr(c, "Crew", Crew)
    d = types.SimpleNamespace(dry=False, out=made.out, made_by={}, procs=6, gate=None, left=lambda: 2000.0, kept=lambda _: False, may_start=lambda: None, held=lambda: None,
                              ask_gate=lambda: (None, []))
    assert not c.crews(d, c.ORDER, SIZES, [[64]])
    assert played == list(c.ORDER[:2])
    assert not json.loads((made.out / "crews.json").read_text())["finished"]


def test_pauses_cannot_make_a_gain_larger(made: Run) -> None:
    for arm in made.c.COMPILED:
        made.flat[arm], made.play[arm] = 1.15, 1.50
    r = made.decide()
    assert r["verdict"] == "UNREAD"
    assert "flat out" in r["because"]


@pytest.mark.parametrize("swapped", [True, False])
def test_processes_that_stay_are_advised_only_if_swapped_weights_arrive(made: Run, swapped: bool) -> None:
    made.swapped = swapped
    for arm in made.c.COMPILED:
        made.ready[arm] = 60.0
    r = made.decide()
    assert r["verdict"] == "START FIRST"
    assert ("are no way out" in made.c.what_follows(r)) is not swapped


def test_only_an_unread_run_is_played_anew(made: Run) -> None:
    made.decide()
    with pytest.raises(SystemExit):
        made.c.F.redo(made.out, ["crews"])
    made.play[made.c.SLOWER] = 1.0
    assert made.decide()["verdict"] == "UNREAD"
    made.c.F.redo(made.out, ["crews"])
    assert not (made.out / "crews.json").exists()
    assert len(list((made.out / "set-aside").iterdir())) == 1


def test_every_arm_stands_once_in_each_round_at_different_places(cmp: Any) -> None:
    arms = {*cmp.ARMS, cmp.SLOWER}
    assert all(set(cmp.ORDER[k:k + 6]) == arms for k in (0, 6, 12))
    assert len(cmp.ORDER) == 18
    places = {a: [i % 6 for i, x in enumerate(cmp.ORDER) if x == a] for a in arms}
    assert all(len(set(p)) == 3 and 6 <= sum(p) <= 9 for p in places.values()), places


def test_the_numbers_of_the_rule(cmp: Any) -> None:
    """Play must be 1.13 times as fast if the start costs nothing; at 1.25 and 1.30 a generation may begin 24 and 33 s later."""
    assert cmp.days(1.0, 0.0) == 1.0
    assert cmp.days(1.129, 0.0) < cmp.GO < cmp.days(1.131, 0.0)
    assert cmp.days(1.25, 23.5) > cmp.GO > cmp.days(1.25, 24.5)
    assert cmp.days(1.30, 32.0) > cmp.GO > cmp.days(1.30, 33.5)


def test_the_record_says_what_the_code_does(cmp: Any) -> None:
    text = RECORD.read_text()
    for line in [x for x in text.splitlines() if x.startswith("| × 1.")]:
        play, *cells = (float(x.strip(" ×")) for x in line.strip("|").split("|"))
        assert [round(cmp.days(play, s), 3) for s in (0, 10, 20, 30)] == cells, line
    for said in (f"{cmp.GENERATION_S:.0f} s / (76 s + {cmp.PLAY_S:.0f} s / `p` + `s`)", f"{cmp.OWN_US:.0f} microseconds a row", f"at least {cmp.GO:.2f}, and good answers",
                 f"more than {100 * cmp.F.KNOWN_BAND:.0f}% off the last test's time", f"more than {100 * cmp.LOAD_BAND:.0f}% off 38,900", f"at most {cmp.SIMPLER} behind",
                 "less than {} or more than {} times as long".format(*cmp.SLOWER_BAND), "64, 96, 128, 170, 256, 340 and 512 rows"):
        assert said in text, said
    assert (cmp.F.QUIET_ROWS, tuple(cmp.F.MIX_SIZES)) == (38900.0, SIZES)
    assert all(f"`{a}`" in text for a in (*cmp.ARMS, cmp.SLOWER))


def test_the_pauses_give_the_lines_own_load(cmp: Any) -> None:
    """85 microseconds a row: play's own 38,900 rows a second with today's forward, and about the clock's answer for the 12-block net."""
    p = _load("players", "2026-12-24-compiled-forward")
    now = p.real_rows_per_s(own_us=cmp.OWN_US)
    assert abs(now / cmp.F.QUIET_ROWS - 1) < 0.01
    assert round(now / p.real_rows_per_s(1 / 1.46, own_us=cmp.OWN_US), 2) == 1.27
    slow = [p.real_rows_per_s(2.3, pace) / p.real_rows_per_s(1.0, pace) for pace in (1.0, 1.08)]
    assert 0.03 < slow[1] - slow[0] <= 0.055
    for pace in (p.QUIET, 1.08):              # neither sanity limit is reached by a card 8% slower than on 2026-12-23
        today = p.real_rows_per_s(pace=pace, beside_ms=2.0)
        assert abs(today / cmp.F.QUIET_ROWS - 1) < cmp.LOAD_BAND
        assert cmp.SLOWER_BAND[0] < today / p.real_rows_per_s(1 / 1.46, pace, beside_ms=2.0) < cmp.SLOWER_BAND[1]


def test_a_rehearsal_cannot_start_where_it_could_open_the_card(cmp: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """torch's compiler asks the driver for a card, and under WSL that opens it even with CUDA_VISIBLE_DEVICES empty: the gate then refuses a running line."""
    card = tmp_path / "dxg"
    cmp.refuse_a_visible_card("cpu", card)
    card.touch()
    cmp.refuse_a_visible_card("cuda", card)
    with pytest.raises(SystemExit, match=r"rehearse\.py"):
        cmp.refuse_a_visible_card("cpu", card)
    asked = []
    monkeypatch.setattr(cmp, "refuse_a_visible_card", asked.append)
    for name in ("run", "cell", "worker"):
        monkeypatch.setattr(cmp, name, lambda _: None)
    for args in (["run", "--out", "x", "--pin", "x"], ["cell", "--out", "x", "--sizes", "4", "--kind", "one", "--name", "x"], ["worker", "--sizes", "4", "--most", "4"]):
        monkeypatch.setattr(sys, "argv", ["cmptest.py", *args, "--device", "cpu"])
        cmp.main()
    assert asked == ["cpu"] * 3


def test_rows_are_rounded_up_to_a_compiled_size(cmp: Any) -> None:
    assert [cmp.padded_rows(n, SIZES) for n in (16, 64, 65, 166, 384, 512, 680, 1536, 1190)] == [64, 64, 96, 170, 512, 512, 682, 1536, 1194]


# ---------------------------------------------------------------- the verdict, from the readings

READINGS = json.loads((DOCS / "source/2026-12-24-compiled-forward/readings.json").read_text())


def _crews(arm: str, kind: str) -> list[float]:
    return [sum(c["rows_per_s"][kind]) / len(c["rows_per_s"][kind]) for c in READINGS["crews"] if c["arm"] == arm]


def _ready(arm: str) -> float:
    return sorted(c["ready_s"] for c in READINGS["crews"] if c["arm"] == arm)[1]


@pytest.mark.parametrize(("arm", "flat", "load", "later", "days", "free"), [
    ("lean16", 1.13, (1.01, 1.04, 1.07), 1, 1.008, 1.011), ("today_compiled", 1.61, (1.20, 1.23, 1.26), 16, 1.0999, 1.155),
    ("lean16_compiled", 2.29, (1.29, 1.32, 1.35), 14, 1.160, 1.215)])
def test_the_verdict_follows_from_the_readings(cmp: Any, arm: str, flat: float, load: tuple[float, ...], later: int, days: float, free: float) -> None:
    got = cmp.F.interval(_crews(arm, "load"), _crews("today", "load"))
    start = max(_ready(arm), READINGS["a_new_net"].get(arm, {}).get("ready_s", 0.0)) - _ready("today")
    assert round(cmp.F.interval(_crews(arm, "flat"), _crews("today", "flat"))[1], 2) == flat
    assert all(abs(a - b) < 0.0051 for a, b in zip(got, load, strict=True))
    assert round(start) == later
    assert abs(cmp.days(got[0], start) - days) < 0.0006
    assert abs(cmp.days(got[0], 0.0) - free) < 0.0006
    row = next(x for x in RECORD.read_text().splitlines() if x.replace("*", "").startswith(f"| `{arm}` | ×"))
    assert f"{days}" in row.replace("*", "")
    assert f"× {load[1]:.2f} [{load[0]:.2f}, {load[2]:.2f}]" in row


def test_what_the_control_takes_off_the_margin(cmp: Any) -> None:
    """The slower net took 1.31 times as long; the clock had said 1.21 and 1.26. The same overstatement for a faster net leaves 1.099 to 1.115 of the rate gained, 1.088 to 1.105 of the time saved."""
    slower = 1 / cmp.F.interval(_crews(cmp.SLOWER, "load"), _crews("today", "load"))[1]
    assert round(slower, 2) == 1.31
    low = cmp.F.interval(_crews("lean16_compiled", "load"), _crews("today", "load"))[0]
    start = _ready("lean16_compiled") - _ready("today")
    left = [cmp.days(1 + (low - 1) * said / (slower - 1), start) for said in (0.21, 0.235)]
    saved = [cmp.days(1 / (1 - (1 - 1 / low) * said / (slower - 1)), start) for said in (0.21, 0.235)]
    assert [round(x, 3) for x in left] == [1.099, 1.115]
    assert [round(x, 3) for x in saved] == [1.088, 1.105]
    text = RECORD.read_text()
    assert "the lower end is 1.09 to 1.115 in place of 1.160" in text
    assert "1.099 to 1.115 if the gain in rate is scaled, 1.088 to 1.105 if the time saved is" in text


def test_the_condition_that_stopped_one_program_for_all_sizes_is_true_at_every_size() -> None:
    """torch pads a product of M x K times K x N where M*N*K / (M*K + N*K + M*N) is above half of what the card computes for each number it moves."""
    line = 0.5 * 1000 * (680 * 3090 * 512 * 1e-9) / 1792.128
    assert round(line, 14) == 0.30014998928648       # the number in the log
    for m, k, n in ((1, 128, 3), (64, 256, 9)):      # the value head's last layer, the underpromotions; m times the batch
        assert all(b * m * k * n / (b * m * k + k * n + b * m * n) > line for b in range(2, 513))


def test_answers_and_start_as_the_record_says(cmp: Any) -> None:
    text, near = RECORD.read_text(), READINGS["answers_against_fp32"]
    for line, key in (("prior, mean", "prior"), ("value, mean", "value")):
        cells = [x.strip(" *") for x in next(x for x in text.splitlines() if x.startswith(f"| {line} |")).strip("|").split("|")]
        assert float(cells[1]) == round(min(cmp.F.MARGIN * near["today"][key], cmp.F.CAPS[key]), 4)
        assert [float(x) for x in cells[2:5]] == [round(near[a][key], 4) for a in ("today", "today_compiled", "lean16_compiled")]
        assert float(cells[5]) == round(READINGS["worst_of_the_seven_sizes"]["lean16_compiled"][key], 4)
    assert all(x["programs_found"] == 7 for x in READINGS["a_new_net"].values())
    assert all(x["swapped_weights_give_the_same_bits"] for x in READINGS["a_new_net"].values())
    programs = [sum(READINGS["seconds_until_a_size_is_ready"][a].values()) for a in ("lean16_compiled", "today")]
    assert round(programs[0] - programs[1]) == 8
    assert round(_ready("lean16_compiled") - _ready("today") - (programs[0] - programs[1])) == 6


# ---------------------------------------------------------------- the compiled nets

class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x).view(x.shape[0], 3).softmax(1)


class Broken(Net):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        torch._dynamo.graph_break()
        return super().forward(x)


@pytest.mark.parametrize("arm", ["today_compiled", "lean16_compiled", "lean16_once"])
def test_the_collects_evaluator_takes_every_compiled_arm(cmp: Any, monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    """The real class refuses a compiled net when it builds its graphs. So it is built around the plain one, and runs the compiled one."""
    from chess_anti_engine.inference import _eager_graph_refusal

    def refusal(net: Any) -> str | None:
        return _eager_graph_refusal(net, use_cuda=True, pad_to_buckets=False, legal_bf16=False)

    def build(net: Any, _device: str) -> Any:
        assert refusal(net) is None
        return types.SimpleNamespace(model=net, evaluate_inplace_async=lambda n, **_: (torch.zeros(n), torch.zeros(n), None))
    monkeypatch.setitem(sys.modules, "fwdlib", types.SimpleNamespace(on_card=lambda _: True, collect_evaluator=build))
    monkeypatch.setitem(sys.modules, "cardtypes", types.SimpleNamespace())
    monkeypatch.setattr(cmp, "network", lambda *_: Net())
    ev = cmp.evaluator(arm, "cuda")
    assert "compile" in str(refusal(ev.model))
    assert [len(x) for x in ev.evaluate_inplace_async(100, slot=0)[:2]] == [100, 100]


@pytest.fixture
def eager(monkeypatch: pytest.MonkeyPatch) -> Any:
    """torch traces and guards for real; only the code generator is left out."""
    real = torch.compile
    monkeypatch.setattr(torch, "compile", lambda m, **k: real(m, backend="eager", **k))
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    yield torch._dynamo.utils.counters
    torch._dynamo.reset()


@pytest.mark.parametrize(("once", "programs"), [(False, 10), (True, 1)])
def test_more_sizes_than_torch_allows_by_itself_are_all_compiled(cmp: Any, eager: Any, once: bool, programs: int) -> None:
    net = Net()
    fast, x = cmp.compiled(net, once), torch.randn(64, 4)
    for n in range(2, 12):
        assert torch.equal(fast(x[:n]), net(x[:n]))
    assert eager["stats"]["unique_graphs"] == programs
    with torch.no_grad():                      # weights written in place reach the compiled programs
        net.layer.weight.mul_(-1)
    assert torch.equal(fast(x[:4]), net(x[:4]))
    assert eager["stats"]["unique_graphs"] == programs


@pytest.mark.usefixtures("eager")
def test_a_net_that_cannot_be_compiled_whole_raises(cmp: Any) -> None:
    with pytest.raises(Exception, match=r"[Gg]raph.break|graph_break"):
        cmp.compiled(Broken())(torch.randn(4, 4))


def test_the_raw_files_are_named_by_what_they_are() -> None:
    """The record's identities are those of the manifest, and its code digests are those of the copies in this repository."""
    ids = json.loads((DOCS / "source/2026-12-24-compiled-forward/identities.json").read_text())
    copies = {f"{p.name[:-len('.txt')]}": p.read_bytes() for folder in ("2026-12-23-faster-self-play-forward", "2026-12-24-compiled-forward")
              for p in (DOCS / "source" / folder).glob("*.py.txt")}
    assert hashlib.sha256(b"".join(copies[name] for name in ids["code"]["of"])).hexdigest() == ids["code"]["sha256"]
    sealed = ids["seal"]["files"]
    for name in (*ids["code"]["of"], "rehearse.py"):
        assert hashlib.sha256(copies[name]).hexdigest() == sealed[f"scripts/{name}"], name
    mix = (DOCS / "source/2026-12-24-compiled-forward/mix.json").read_bytes()
    assert hashlib.sha256(mix).hexdigest() == sealed["inputs/mix.json"]
    assert set(ids["inputs"]) <= set(sealed)
    text = RECORD.read_text()
    for said in (ids["bank"], ids["pin"], ids["code"]["sha256"], ids["seal"]["sha256_of_SHA256SUMS"], sealed["inputs/model_avg.pt"], sealed["inputs/model_next.pt"]):
        assert f"`{said}`" in text
    raw = ids["raw_files"]
    assert {"run.log", "run/crews.json", "run/card.csv", "run/decision.json", "run/refs.npz", "run/search.npz"} <= set(raw)
    for arm in ("today", "lean16", "today_compiled", "lean16_compiled"):
        assert f"run/one_{arm}.npz" in raw
    assert {f"run/{kind}_lean16_once.{end}" for kind in ("one", "next") for end in ("json", "npz")}.isdisjoint(raw)     # it aborted: only its logs exist
    assert {f"run/logs/{kind}_lean16_once.log" for kind in ("one", "next")} <= set(raw)
    assert all(len(f["sha256"]) == 64 for f in raw.values())
