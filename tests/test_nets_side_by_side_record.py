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
    """A net's last checkpoints; ``change`` moves one number of the optimizer's state."""
    train = run / net / "small" / "run" / "gen_0002" / "train"
    train.mkdir(parents=True, exist_ok=True)
    kind = 1.0 if net.startswith("ours") else 2.0
    torch.save({"model": {"w": torch.full((3,), kind)}, "opt": {"state": [{"step": 2, "m": torch.tensor([0.5, kind + change])}]}}, train / "model.pt")
    for name in ("model_avg.pt", "weight_average_state.pt"):
        torch.save({"w": torch.full((2,), kind, dtype=torch.float64)}, train / name)


def _cell(run: Path, *, beside: float = 200.0, codes: dict[str, int] | None = None, refusal: str = "CUDA out of memory", peak: int = 20000,
          fourth: float | None = None) -> None:
    for net in NETS:
        _train(run, net)
    if fourth is not None:
        _train(run, "ours4", fourth)
    log, card, now = [], [], time.mktime((2026, 12, 23, 13, 0, 0, 0, 0, -1))

    def say(**x: Any) -> None:
        log.append(json.dumps({"at": time.strftime("%F %T", time.localtime(now)), **x}))

    steps = [(["ours1"], 150.0, 7024), (["ours2", "ours3", "links2", "starved"], beside, 26000), (["links1"], 150.0, 10024)]
    for nets, seconds, allowed in [*steps, *([(["ours4"], 150.0, 7024)] if fourth is not None else [])]:
        ends = {n: (codes or {}).get(n, 1 if n == "starved" else 0) for n in nets}
        for n in nets:
            say(side_by_side="started", net=n)
            log.append(f"{n}| {refusal}" if n == "starved" else f"{n}| [trainer] window_timing steps=134 train_time_s=40.0 fwd_loss_s=1")
        card += [f"{now + s:.0f} 40, {3500 if s < 3 else peak} 20.5" for s in range(int(seconds))]
        now += seconds
        for n in nets:
            say(side_by_side="ended", net=n, rc=ends[n], wall_seconds=seconds)
        say(side_by_side="done", nets=ends, allowed_mib=allowed)
    (run / "cell.log").write_text("\n".join(log) + "\n")
    (run / "card.txt").write_text("\n".join(card) + "\n")


def _word(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out.strip().splitlines()[-1].removeprefix("VERDICT: ").strip()


@pytest.mark.parametrize(("cell", "rc", "word"), [
    ({}, 0, "USE IT"),
    ({"beside": 300.0}, 0, "USE IT"),                                  # 450 s one after another: exactly 1.5 times
    ({"beside": 301.0}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    ({"peak": 29500}, 0, "USE IT"),                                    # 3,500 before, 26,000 allowed
    ({"peak": 29501}, 1, "DO NOT USE IT"),
    ({"codes": {"links2": 1}}, 1, "DO NOT USE IT"),                    # another net failed with the starved one
    ({"codes": {"starved": 0}}, 1, "DO NOT USE IT"),                   # the limit did not hold
    ({"refusal": "bus error"}, 1, "DO NOT USE IT"),
])
def test_the_rule(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], cell: dict[str, Any], rc: int, word: str) -> None:
    _cell(tmp_path, **cell)
    assert reader.read(tmp_path) == rc
    assert _word(capsys) == word


@pytest.mark.parametrize("net", ["ours2", "ours3", "links2"])
def test_one_number_apart_asks_for_the_control_and_then_refuses(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], net: str) -> None:
    _cell(tmp_path)
    _train(tmp_path, net, 1e-6)
    assert reader.read(tmp_path) == 4
    capsys.readouterr()
    _cell(tmp_path, fourth=0.0)
    _train(tmp_path, net, 1e-6)
    assert reader.read(tmp_path) == 1
    assert _word(capsys) == "DO NOT USE IT"
    _cell(tmp_path, fourth=1e-6)       # nor does the card repeat a net alone
    _train(tmp_path, net, 1e-6)
    assert reader.read(tmp_path) == 1
    assert "amend the rule" in _word(capsys)


@pytest.mark.parametrize("cut", [lambda x: x[:-1], lambda x: [y for y in x if "links1" not in y]])
def test_an_unfinished_cell_has_no_verdict(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                           cut: Callable[[list[str]], list[str]]) -> None:
    _cell(tmp_path)
    log = tmp_path / "cell.log"
    log.write_text("\n".join(cut(log.read_text().splitlines())))
    assert reader.read(tmp_path) == 1
    assert _word(capsys).startswith("none")
