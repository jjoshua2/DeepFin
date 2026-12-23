"""The reader of the GPU cell in docs/experiments/2026-12-23-nets-side-by-side.md, on made-up cells: every line of its rule decides."""
from __future__ import annotations

import importlib.util
import json
import time
from collections.abc import Callable
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

READER = Path(__file__).resolve().parents[1] / "docs/experiments/source/2026-12-23-nets-side-by-side/read_cell.py.txt"
NETS = ("ours1", "ours2", "ours3", "links1", "links2")


@pytest.fixture(scope="module")
def reader() -> ModuleType:
    loader = SourceFileLoader("read_cell", str(READER))
    spec = importlib.util.spec_from_loader("read_cell", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _train(run: Path, net: str, change: float = 0.0) -> None:
    """A net's last checkpoints; ``change`` moves one weight."""
    train = run / net / "small" / "run" / "gen_0002" / "train"
    train.mkdir(parents=True, exist_ok=True)
    kind = 1.0 if net.startswith("ours") else 2.0
    torch.save({"model": {"w": torch.tensor([kind, kind + change])}, "opt": {"state": [{"step": 2, "m": torch.tensor([0.5, kind])}]}}, train / "model.pt")
    for name in ("model_avg.pt", "weight_average_state.pt"):
        torch.save({"w": torch.full((2,), kind, dtype=torch.float64)}, train / name)


def _cell(run: Path, *, beside: float = 200.0, codes: dict[str, int] | None = None, refusal: str = "CUDA out of memory. 1.17 GiB allowed; Of the",
          context: int = 900, over: int | None = None, controls: float | None = None,
          slowest: float | None = None) -> None:
    """Two windows a net: 75 s each alone, ``beside`` in all beside the others. ``over``: the step whose processes take more than 1,024 MiB beside torch."""
    for net in NETS:
        _train(run, net)
    if controls is not None:
        _train(run, "ours4", controls)
        _train(run, "links3", controls)
    log, card, now = [], [], time.mktime((2026, 12, 23, 13, 0, 0, 0, 0, -1))

    def say(**x: Any) -> None:
        log.append(json.dumps({"at": time.strftime("%F %T", time.localtime(now)), **x}))

    steps: list[tuple[list[str], float]] = [(["ours1"], 150.0), (["ours2", "ours3", "links2", "starved"], beside), (["links1"], 150.0)]
    if controls is not None:
        steps += [(["ours4"], 150.0), (["links3"], 150.0)]
    for step, (nets, seconds) in enumerate(steps):
        ends = {n: (codes or {}).get(n, 1 if n == "starved" else 0) for n in nets}
        reserved = {n: 1100 if n == "starved" else 7300 if n.startswith("links") else 4300 for n in nets}
        before = 3500 + 100 * step       # the desktop takes a little more all the time
        card.append(f"{now:.0f} 0, {before} 20.5 before")
        now += 2
        for n in nets:
            say(side_by_side="started", net=n)
            if n == "starved":
                log.append(f"{n}| {refusal}")
                continue
            log.extend([f"{n}| [trainer] window_timing steps=134 train_time_s=40.0 fwd_loss_s=1",
                        f'{n}| {json.dumps({"at": "x", "stage": "window", "wall_seconds": (slowest if slowest and n == "ours3" else seconds) / 2})}'] * 2)
        log.extend(f'{n}| {json.dumps({"at": "x", "side_by_side": "peak", "reserved_mib": mib})}' for n, mib in reserved.items())
        taken = sum(reserved.values()) + (1025 if step == over else context) * len(nets)
        card += [f"{now + s:.0f} 40, {before + (1000 if s < 3 else taken)} 20.5" for s in range(int(seconds) + 30)]
        now += seconds + 30              # the start of a process counts in no window
        for n in nets:
            say(side_by_side="ended", net=n, rc=ends[n], wall_seconds=seconds + 30)
        say(side_by_side="done", nets=ends, allowed_mib=30000)
        now += 5
    (run / "cell.log").write_text("\n".join(log) + "\n")
    (run / "card.txt").write_text("\n".join(card) + "\n")


def _word(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out.strip().splitlines()[-1].removeprefix("VERDICT: ").strip()


@pytest.mark.parametrize(("cell", "rc", "word"), [
    ({}, 0, "USE IT"),
    ({"beside": 300.0}, 0, "USE IT"),                                  # 450 s one after another: exactly 1.5 times
    ({"beside": 301.0}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    ({"slowest": 301.0}, 0, "CORRECT, BUT TOO LITTLE GAIN"),           # they are done when the last one is
    ({"context": 1024}, 0, "USE IT"),
    *[({"over": step}, 1, "DO NOT USE IT") for step in range(3)],      # a process took more beside torch than the program allows for
    ({"codes": {"links2": 1}}, 1, "DO NOT USE IT"),                    # another net failed with the starved one
    ({"codes": {"starved": 0}}, 1, "DO NOT USE IT"),                   # the limit did not hold
    ({"refusal": "bus error"}, 1, "DO NOT USE IT"),
    ({"refusal": "CUDA out of memory. Of the"}, 1, "DO NOT USE IT"),   # the card was full, not the limit reached
])
def test_the_rule(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], cell: dict[str, Any], rc: int, word: str) -> None:
    _cell(tmp_path, **cell)
    assert reader.read(tmp_path) == rc
    assert _word(capsys) == word


@pytest.mark.parametrize("net", ["ours2", "ours3", "links2"])
@pytest.mark.parametrize(("controls", "rc", "word"), [
    (0.0, 1, "DO NOT USE IT"),                  # the card repeats a net alone, so the company changed this one
    (2e-3, 0, "USE IT"),                        # it repeats none: 0.004 away, and the control is 0.002 away
    (1.9e-3, 1, "DO NOT USE IT"),
])
def test_a_weight_apart_asks_for_the_controls_which_decide(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], net: str,
                                                           controls: float, rc: int, word: str) -> None:
    _cell(tmp_path)
    _train(tmp_path, net, 4e-3 - 1e-5)
    assert reader.read(tmp_path) == 4
    assert _word(capsys).startswith("open")
    _cell(tmp_path, controls=controls)
    _train(tmp_path, net, 4e-3 - 1e-5)
    assert reader.read(tmp_path) == rc
    assert _word(capsys) == word


def test_one_net_too_far_is_not_excused_by_the_next(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _cell(tmp_path, controls=2e-3)
    _train(tmp_path, "ours2", 1e-2)
    _train(tmp_path, "links2", 1e-3)
    assert reader.read(tmp_path) == 1
    assert _word(capsys) == "DO NOT USE IT"


@pytest.mark.parametrize("name", ["model_avg.pt", "weight_average_state.pt"])
def test_the_average_apart_counts_too(reader: ModuleType, tmp_path: Path, name: str) -> None:
    _cell(tmp_path)
    (file,) = (tmp_path / "ours2").rglob(name)
    torch.save({"w": torch.full((2,), 1.0 + 1e-12, dtype=torch.float64)}, file)
    assert reader.read(tmp_path) == 4


def test_a_number_of_the_optimizer_apart_counts_too(reader: ModuleType, tmp_path: Path) -> None:
    _cell(tmp_path)
    (file,) = (tmp_path / "ours2").rglob("model.pt")
    saved = torch.load(file, weights_only=False)
    saved["opt"]["state"][0]["m"][1] += 1e-6
    torch.save(saved, file)
    assert reader.read(tmp_path) == 4


@pytest.mark.parametrize("cut", [lambda x: x[:-1], lambda x: [y for y in x if "links1" not in y]])
def test_an_unfinished_cell_has_no_verdict(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                           cut: Callable[[list[str]], list[str]]) -> None:
    _cell(tmp_path)
    log = tmp_path / "cell.log"
    log.write_text("\n".join(cut(log.read_text().splitlines())))
    assert reader.read(tmp_path) == 1
    assert _word(capsys).startswith("none")
