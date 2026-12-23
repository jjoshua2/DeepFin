"""docs/experiments/2026-12-23-cost-of-net-shapes.md: its table and findings computed again from the published readings, with the published tool."""

from __future__ import annotations

import importlib.util
import json
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
SOURCE = RECORDS / "source"
SLUG = "2026-12-23-cost-of-net-shapes"
#: The table's name of each net, in the table's order.
ROWS = {"ours": "`ours`, 256 × 8", "k": "`k`, 256 × 8", "256x12-k": "`k`, 256 × 12", "256x16-k": "`k`, 256 × 16", "384x8-k": "`k`, 384 × 8", "384x12-k": "`k`, 384 × 12",
        "384x8": "`ours`, 384 × 8", "large": "`large` of run BN, 384 × 12", "384x6-links": "`b6`, 384 × 6", "b7": "`b7`, 256 × 7",
        "b7-shared": "`b7` without the weighting of the links by the piece", "m7": "`m7`, 256 × 7", "m7_24": "`m7` with 24 channels", "m8": "`m8`, 256 × 8",
        "m8_24": "`m8` with 24 channels", "m8_raw": "`m8` with the 34 channels added by constants"}


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    monkeypatch.setitem(sys.modules, "gr_tool", _load("gr_tool", SOURCE / "2026-12-21-grow-12-blocks-replay/gr_tool.py.txt"))
    monkeypatch.setitem(sys.modules, "bn_tool", _load("bn_tool", SOURCE / "2026-12-23-bigger-net-stage1/bn_tool.py.txt"))
    return _load("shape_cost", SOURCE / SLUG / "shape_cost.py.txt"), _load("bts_tool", SOURCE / "2026-12-23-small-bt6/bts_tool.py.txt")


def _published() -> tuple[str, dict[str, Any]]:
    return (RECORDS / f"{SLUG}.md").read_text(), json.loads((SOURCE / SLUG / "readings.json").read_text())


def test_the_table_follows_from_the_readings(tools: tuple[Any, Any]) -> None:
    tool, bts = tools
    text, doc = _published()
    result = tool.table(doc["readings"], doc["nets"], bts)
    nets = result["nets"]
    assert set(nets) == set(ROWS) == set(tool.SHAPES)
    lines = []
    for name, label in ROWS.items():
        x, parts = nets[name], doc["nets"][name]["parameters"]
        times = "1 | 1 | 1" if name == "ours" else f"{x['time_per_search']:.3f} | {x['time_per_update']:.2f} | {x['generation_cost']:.3f}"
        lines.append(f"| {label} | {parts['all'] / 1e6:.1f}M | {parts['blocks'] / 1e6:.1f}M | {times} |\n")
    assert "".join(lines) in text
    assert result["notes"] == ["256x16-k: no training pass without launch gaps: its update is by the number of launches alone"]
    assert [share for _, share in doc["readings"]["pass_ms_and_share_waiting"]["256x16-k"]] == [0.2, 0.2]
    launch, ours = (doc["nets"][n]["launches"]["passes"] for n in ("256x16-k", "ours"))
    assert f"launching that pass takes the trainer about {bts.UPDATE_MS['passes'] * launch / ours:.0f} ms" in text
    assert max(max(x["rounds"]) / min(x["rounds"]) - 1 for x in nets.values()) < 0.0165
    assert "the six rounds of a net agree within 1.6%" in text
    graphs = doc["readings"]["graphs"]
    assert len(graphs) == 8
    assert all(g["largest_difference"] == 0.0 for g in graphs.values())


def test_the_findings_follow_from_the_table(tools: tuple[Any, Any]) -> None:
    tool, bts = tools
    text, doc = _published()
    nets = tool.table(doc["readings"], doc["nets"], bts)["nets"]
    t, c = ({n: x[key] for n, x in nets.items()} for key in ("time_per_search", "generation_cost"))
    index = next(line for line in (RECORDS / "README.md").read_text().splitlines() if f"({SLUG}.md" in line)
    assert f"a generation costs {c['384x8-k']:.2f} times ours at 384 × 8, and {c['256x16-k']:.2f} times at 256 × 16" in text
    assert f"a generation costs {c['384x8-k']:.2f} times ours at 384 × 8 and {c['256x16-k']:.2f} times at 256 × 16" in index
    for small, today in (("k", "ours"), ("384x8-k", "384x8"), ("384x12-k", "large")):
        assert round(1 - t[small] / t[today], 2) == 0.08  # "saves about 8% a search"
    assert f"a search takes {t['384x6-links'] / 1.093:.2f} times as long with links" in text
    assert abs(t["384x6-links"] / t["384x8"] - 1) < 0.01  # "six blocks with links still take as long as eight with today's smolgen"
    assert round(t["384x8-k"] / t["k"], 2) == round(t["384x8"], 2) == 1.50  # "1.50 times with smolgen"
    assert f"takes {1 - t['b7-shared'] / t['b7']:.0%} of `b7`'s time" in text
    assert f"| 1.21 to 1.26 | {t['256x12-k'] / t['k']:.2f} (with the small smolgen) |" in text
    bn = SOURCE / "2026-12-23-bigger-net-stage1"
    rate = {s["shape"]: s["searches_per_second"] for s in json.loads((bn / "identity.json").read_text())["shapes"]["shapes"]}
    clock = {shape: rate["256x8"] / rate[shape] for shape in ("384x8", "256x16", "384x12")}
    trained = json.loads((bn / "decision.json").read_text())["speed"]["time_per_search"]
    for shape, state, by_clock, by_card in (("384 × 8", "untrained", clock["384x8"], f"{t['384x8']:.2f}"),
                                            ("256 × 16", "untrained", clock["256x16"], f"{t['256x16-k'] / t['k']:.2f} (with the small smolgen)"),
                                            ("384 × 12", "untrained", clock["384x12"], f"{t['large']:.2f}"), ("384 × 12", "trained", trained, f"{t['large']:.2f}")):
        rows = [line for line in text.splitlines() if line.startswith(f"| {shape} against 256 × 8, {state} (")]
        assert len(rows) == 1
        assert rows[0].endswith(f"full machine) | {by_clock:.2f} | {by_card} |")
    for name, known in tool.KNOWN.items():
        assert abs(t[name] / known - 1) < tool.AGREE


def test_run_bn_quotes_the_bound_of_its_large_net(tools: tuple[Any, Any]) -> None:
    tool, bts = tools
    _, doc = _published()
    nets, bn = tool.table(doc["readings"], doc["nets"], bts)["nets"], bts.bn
    bound = nets["large"]["time_per_search"]
    text = (RECORDS / "2026-12-23-bigger-net-stage1.md").read_text()
    assert f"the card alone takes {bound:.2f} times as long** for a search with an untrained net of `large`'s shape" in text
    assert f"the\n  true `t` probably lies between about 1.58 and {bound:.2f}, and GO ON would have been a STOP from 2.15 on." in text
    decision = json.loads((SOURCE / "2026-12-23-bigger-net-stage1/decision.json").read_text())

    def word(searches: float) -> str:
        small, large = ({"readings": [{"searches_per_second": s, "active_seconds": 1.0}] * 2, "updates_per_second": u}
                        for s, u in ((40000.0, 7.0), (40000.0 / searches, 7.0 / decision["speed"]["time_per_update"])))
        lines = bn.cost(small, large)
        assert lines["not_quiet"] == []
        return bn.verdict(decision["match"]["elo"], decision["losses"]["policy_lead"][-1]["lead"], lines["go_elo"], lines["stop_elo"])

    assert [word(x) for x in (1.58, 2.14, 2.15, bound)] == ["GO ON", "GO ON", "STOP", "STOP"]
