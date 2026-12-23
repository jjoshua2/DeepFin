"""The reader of the GPU cell in docs/experiments/2026-12-23-recorded-training-pass.md, on made-up cells."""
from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.test_nets_side_by_side_record import READER, _train, _word

SOURCE = READER.parents[1] / "2026-12-23-recorded-training-pass/read_graph.py.txt"
ALONE = ("ours1", "oursg1", "links1", "linksg1")
TOGETHER = ("oursg2", "oursg3", "linksg2")
WITH_GRAPHS = ("oursg1", "linksg1", *TOGETHER)


def _module(name: str, path: Path) -> ModuleType:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


@pytest.fixture
def reader() -> Iterator[ModuleType]:
    _module("read_cell", READER)          # the bank holds the two side by side
    yield _module("read_graph", SOURCE)
    for name in ("read_cell", "read_graph"):
        del sys.modules[name]


def _cell(run: Path, *, seconds: float = 25.0, links_seconds: float | None = None, replayed: dict[str, int] | None = None, average: int = 134,
          silent: str = "", other_rows: tuple[str, int] = ("", 0), controls: float | None = None, rc: int = 0) -> None:
    """Two windows of 134 and 133 updates a net: 40 s each without graphs, ``seconds`` with them. All else is as it should be, but for the
    updates that single nets ``replayed``, the ``average``'s, the net that is ``silent`` about them, and the one with ``other_rows`` in a generation."""
    log: list[str] = []
    steps = [*([n] for n in ALONE), list(TOGETHER), *([["ours2"], ["links2"]] if controls is not None else [])]
    for nets in steps:
        for net in nets:
            graph = "g" in net
            took = 40.0 if not graph else links_seconds if links_seconds and net.startswith("links") else seconds
            _train(run, net, controls or 0.0 if net in ("ours2", "links2") else 0.0)
            for k in (1, 2):
                fed = run / net / "small" / "run" / f"gen_000{k}" / "train"
                fed.mkdir(parents=True, exist_ok=True)
                np.savez(fed / "presented.npz", gen=np.full(3, k), row=np.arange(3) if (net, k) != other_rows else np.arange(3)[::-1])
            for n in (134, 133):
                log.append(f"{net}| [trainer] window_timing steps={n} train_time_s={took:.1f} fwd_loss_s=1")
                counts = {"cuda_graphs": {"recorded": 1, "replayed": (replayed or {}).get(net, 132) - 134 + n, "plain": 2,
                                          "average": {"recorded": 1, "replayed": average - 134 + n}}} if graph and net != silent else {}
                log.append(f"{net}| {json.dumps({'stage': 'train', **counts})}")
            log.append(f'{net}| {json.dumps({"side_by_side": "peak", "reserved_mib": 5000})}')
        log += [json.dumps({"side_by_side": "ended", "net": net, "rc": 0, "wall_seconds": 100.0}) for net in nets]
        log.append(json.dumps({"side_by_side": "done", "nets": dict.fromkeys(nets, rc if nets == ["links1"] else 0)}))
    (run / "cell.log").write_text("\n".join(log) + "\n")


@pytest.mark.parametrize(("cell", "rc", "word"), [
    ({}, 0, "USE IT"),
    ({"seconds": 26.6}, 0, "USE IT"),
    ({"seconds": 26.8}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    ({"links_seconds": 26.8}, 0, "CORRECT, BUT TOO LITTLE GAIN"),     # both nets have to gain
    ({"seconds": 26.8, "links_seconds": 25.0}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    *(({"replayed": {net: 131}}, 1, "DO NOT USE IT") for net in WITH_GRAPHS),      # an update ran plainly that should not have
    *(({"silent": net}, 1, "DO NOT USE IT") for net in WITH_GRAPHS),               # the switch did not reach the training
    ({"average": 133}, 1, "DO NOT USE IT"),
    *(({"other_rows": (net, k)}, 1, "DO NOT USE IT") for net in WITH_GRAPHS for k in (1, 2)),
    ({"rc": 1}, 1, "none, the cell is not complete"),
])
def test_the_rule(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], cell: dict[str, Any], rc: int, word: str) -> None:
    _cell(tmp_path, **cell)
    assert reader.read(tmp_path) == rc
    assert _word(capsys) == word


@pytest.mark.parametrize("net", WITH_GRAPHS)
def test_a_weight_apart_asks_for_the_controls_which_decide(reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], net: str) -> None:
    for controls, rc, word in ((None, 4, "open until the controls say whether the card repeats a training"), (0.0, 1, "DO NOT USE IT"),
                               (2e-3, 0, "USE IT"), (1.9e-3, 1, "DO NOT USE IT")):
        _cell(tmp_path, controls=controls)
        _train(tmp_path, net, 4e-3 - 1e-5)
        assert reader.read(tmp_path) == rc
        assert _word(capsys) == word
