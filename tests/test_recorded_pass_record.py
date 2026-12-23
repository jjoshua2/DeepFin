"""The readers of the two GPU cells in docs/experiments/2026-12-23-recorded-training-pass.md, on made-up cells."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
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
PAIRS = SOURCE.with_name("read_pairs.py.txt")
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


# ---- the second timing: three nets at once, plain, with graphs, with graphs, plain ----

TRIOS = (("links1", "ours1", "ours2"), ("linksg1", "oursg1", "oursg2"), ("linksg2", "oursg3", "oursg4"), ("links2", "ours3", "ours4"))
GRAPH_NETS = TRIOS[1] + TRIOS[2]
PLAIN_NETS = TRIOS[0] + TRIOS[3]


def _pairs(run: Path, *, took: tuple[float, ...] = (180.0, 100.0, 100.0, 180.0), slow: str = "", apart: tuple[str, ...] = (), other_rows: tuple[str, int] = ("", 0),
           replayed: tuple[str, int] = ("", 0), average: tuple[str, int] = ("", 0), silent: str = "", loud: str = "", rc: str = "", code: int = 1, stopped: str = "", steps: int = 4,
           card: tuple[int | None, ...] = (30000, 26072, 26072, 30000)) -> None:
    """Four steps of three nets. ``took``: the whole windows of each net of a step, in seconds; the one that is ``slow`` needs 40 more. The other
    arguments name a net that is not as it should be."""
    log: list[str] = []
    for nets, seconds, used in list(zip(TRIOS, took, card, strict=True))[:steps]:
        for net in nets:
            _train(run, net, 1e-6 if net in apart else 0.0)
            for k, n in ((1, 134), (2, 133)):
                fed = run / net / "small" / "run" / f"gen_000{k}" / "train"
                fed.mkdir(parents=True, exist_ok=True)
                np.savez(fed / "presented.npz", gen=np.full(3, k), row=np.arange(3) if (net, k) != other_rows else np.arange(3)[::-1])
                counts = {"cuda_graphs": {"recorded": 1, "replayed": n - 2 - (net == replayed[0] and k == replayed[1]), "plain": 2,
                                          "average": {"recorded": 1, "replayed": n - (net == average[0] and k == average[1])}}}
                log += [f"{net}| [trainer] window_timing steps={n} train_time_s=30.0 fwd_loss_s=1",
                        f"{net}| " + json.dumps({"stage": "train", "generation": k, **(counts if (net in GRAPH_NETS and net != silent) or net == loud else {})}),
                        f"{net}| " + json.dumps({"stage": "window", "window": k, "wall_seconds": (seconds + 40 * (net == slow)) * (0.6 if (k == 1) == (net in GRAPH_NETS) else 0.4)})]
            log.append(f"{net}| " + json.dumps({"stage": "train", "arm": "small", "complete": True, "wall_seconds": 1.0}))
        ended = [json.dumps({"side_by_side": "ended", "net": net, "rc": code * (net == rc), "wall_seconds": 1.0}) for net in sorted(nets, key=lambda n: n != rc)]
        if stopped in nets:                  # its step was stopped: after it had failed if it is the one that fails, else before anything ended
            ended.insert(int(stopped == rc), json.dumps({"side_by_side": "stopping", "signal": 15}))
        log += ended
        log.append(json.dumps({"side_by_side": "done", "nets": {net: code * (net == rc) for net in nets}, "allowed_mib": 26072, "card_used_peak_mib": used}))
    (run / "cell.log").write_text("\n".join(log) + "\n")


@pytest.fixture
def pairs_reader(reader: ModuleType) -> Iterator[ModuleType]:
    del reader                           # it has put read_cell beside this one
    path = list(sys.path)
    yield _module("read_pairs", PAIRS)
    sys.path[:] = path
    del sys.modules["read_pairs"]


@pytest.mark.parametrize(("cell", "rc", "word"), [
    ({}, 0, "USE IT"),
    ({"took": (150.0, 100.0, 100.0, 150.0)}, 0, "USE IT"),
    ({"took": (149.0, 100.0, 100.0, 150.0)}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    ({"took": (200.0, 100.0, 160.0, 160.0)}, 0, "USE IT"),                                   # 2.0 and 1.0: the median of the pairs is 1.5
    ({"took": (190.0, 100.0, 160.0, 160.0)}, 0, "CORRECT, BUT TOO LITTLE GAIN"),
    *(({"took": (160.0, 100.0, 100.0, 160.0), "slow": net}, 0, "CORRECT, BUT TOO LITTLE GAIN") for net in GRAPH_NETS),      # the slowest net counts
    *(({"took": (140.0, 100.0, 100.0, 140.0), "slow": net}, 0, "USE IT") for net in PLAIN_NETS),
    *(({"apart": (net,)}, 1, "DO NOT USE IT") for net in GRAPH_NETS),
    ({"apart": ("ours3",)}, 1, "none, the card does not repeat the plain training"),
    ({"apart": ("links2", "linksg1")}, 1, "none, the card does not repeat the plain training"),
    *(({"other_rows": (net, k)}, 1, "DO NOT USE IT") for net in (*GRAPH_NETS, "links2", "ours2") for k in (1, 2)),
    *(({what: (net, k)}, 1, "DO NOT USE IT") for what in ("replayed", "average") for net in GRAPH_NETS for k in (1, 2)),
    *(({"silent": net}, 1, "DO NOT USE IT") for net in GRAPH_NETS),
    *(({"loud": net}, 1, "DO NOT USE IT") for net in PLAIN_NETS),                               # a plain net that had graphs is no control
    *(({"rc": net}, 1, "none, the cell is not complete") for net in PLAIN_NETS),
    *(({"rc": net}, 1, "DO NOT USE IT") for net in GRAPH_NETS),                                # it failed by itself
    *(({"rc": net, "stopped": other}, 1, "none, the cell is not complete") for nets in TRIOS[1:3] for net, other in zip(nets, nets[1:] + nets[:1], strict=True)),
    *(({"rc": net, "stopped": net}, 1, "DO NOT USE IT") for net in GRAPH_NETS),                 # it failed first, and then someone stopped the others
    ({"rc": "oursg4", "stopped": "ours1"}, 1, "DO NOT USE IT"),                                # a stop of an earlier step explains nothing
    *(({"rc": net, "code": code}, 1, "none, the cell is not complete") for net in GRAPH_NETS for code in (9, -15)),     # a marker in its folder; TERM
    ({"rc": "oursg3", "steps": 3}, 1, "DO NOT USE IT"),
    ({"rc": "linksg1", "code": -9}, 1, "DO NOT USE IT"),
    ({"steps": 3}, 1, "none, the cell is not complete"),
])
def test_the_rule_of_the_second_timing(pairs_reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], cell: dict[str, Any], rc: int,
                                       word: str) -> None:
    _pairs(tmp_path, **cell)
    assert pairs_reader.read(tmp_path) == rc
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == f"VERDICT: {word}"
    if rc:
        assert out[-2].endswith("side_by_side.py: no")


@pytest.mark.parametrize(("cell", "adopt", "word"), [
    ({}, "yes", "USE IT"),
    ({"took": (110.0, 100.0, 100.0, 110.0)}, "yes", "CORRECT, BUT TOO LITTLE GAIN"),
    ({"took": (109.0, 100.0, 100.0, 300.0)}, "no", "USE IT"),                                  # each pair counts, not their median
    ({"took": (300.0, 100.0, 100.0, 109.0)}, "no", "USE IT"),
    *(({"card": card}, "no", "USE IT") for card in ((1, 26073, 1, 1), (1, 1, 26073, 1), (1, None, 1, 1), (1, 1, None, 1))),       # memory, also outside torch
])
def test_the_adoption_is_a_reading_of_its_own(pairs_reader: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], cell: dict[str, Any], adopt: str,
                                              word: str) -> None:
    _pairs(tmp_path, **cell)
    assert pairs_reader.read(tmp_path) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [f"ADOPTION, for test runs with several nets through side_by_side.py: {adopt}", f"VERDICT: {word}"]


def test_the_reader_runs_as_the_cell_starts_it(tmp_path: Path) -> None:
    """The first cell could not read itself: ``python -I`` leaves the reader's own folder out, where read_cell.py stands."""
    for file in (PAIRS, READER):
        shutil.copy(file, tmp_path / file.name.removesuffix(".txt"))
    _pairs(tmp_path)
    done = subprocess.run([sys.executable, "-IBu", str(tmp_path / "read_pairs.py"), str(tmp_path)], capture_output=True, text=True, check=False)
    assert (done.returncode, done.stdout.splitlines()[-1:]) == (0, ["VERDICT: USE IT"]), done.stderr
