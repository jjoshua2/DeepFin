"""The withdrawal of run LK in docs/experiments/2026-12-23-two-link-nets.md: its numbers are those of its calculation, and that rests on what the runs read."""
from __future__ import annotations

import importlib.util
import json
import re
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-23-two-link-nets.md"
FOLDER = DOCS / "source/2026-12-23-two-link-nets"
TITLE = "## Withdrawn on 2026-12-24: no net of this run trains"


@pytest.fixture(scope="module")
def price() -> Any:
    loader = SourceFileLoader("lk_compiled_price", str(FOLDER / "compiled_price.py.txt"))
    spec = importlib.util.spec_from_loader("lk_compiled_price", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def section() -> str:
    text = RECORD.read_text()
    assert text.count(TITLE) == 1
    return text.split(TITLE)[1]


def _row(section: str, start: str, number: int = 0) -> list[str]:
    lines = [x for x in section.splitlines() if x.replace("*", "").startswith(f"| {start}")]
    return [c.strip(" *") for c in lines[number].strip("|").split("|")]


def _signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace("-", "\N{MINUS SIGN}") if round(x, digits) else f"{0:.{digits}f}"


def _to(pair: tuple[float, float], sign: str = "", digits: int = 2) -> str:
    a, b = (_signed(x, digits) if sign else f"{x:.{digits}f}" for x in pair)
    return a if a == b else f"{a} to {b}"


# ---------------------------------------------------------------- the evidence

def test_the_losses_are_those_that_the_runs_judged(price: Any, section: str) -> None:
    nets, rows = price.readings(), json.loads((FOLDER / "mid_training.json").read_text())["rows"]
    assert {n: len(x["policy"]) for n, x in nets.items() if len(x["policy"]) != 71} == {"b6_1": 29}
    assert all(len(x["value"]) == len(x["policy"]) for x in nets.values())
    assert len(rows) == 71
    judged = {}
    for run in ("2026-12-23-small-bt6", "2026-12-23-wide-flat-net"):
        judged |= json.loads((DOCS / "source" / run / "decision.json").read_text())["reported"]["levels"]
    apart = [abs(price.minus_ours(n, price.LATE) - (judged[n]["policy"] - judged[f"ours_{n[-1]}"]["policy"])) for n in judged if not n.startswith("ours")]
    assert len(apart) == 6
    assert f"the two differ by at most {max(apart):.4f}" in section


def test_what_b6_had_learned(price: Any, section: str) -> None:
    for start, nets in (("b6_1", ["b6_1"]), ("k", ["k_1", "k_2", "k_3"]), ("384 × 6 with", ["k384x6_1", "k384x6_2", "k384x6_3"]), ("384 × 12", ["384x12_1"])):
        found = _row(section, f"`{start}`" if start in ("b6_1", "k") else start)[1:]
        for cell, (windows, loss) in zip(found, ((price.FIRST, "policy"), (price.EARLY, "policy"), (price.LATE, "policy"), (price.EARLY, "value"), (price.LATE, "value")), strict=True):
            if nets == ["b6_1"] and windows is price.LATE:
                assert cell == "stopped"
            else:
                assert cell == _signed(sum(price.minus_ours(n, windows, loss) for n in nets) / len(nets), 4)
    policy, value, too_early = price.foretold(), price.foretold("value"), price.foretold("policy", price.FIRST)
    assert policy["nets"] == 7
    assert f"lay {-policy['drift']:.4f} below that over windows 20 to 29, give or take {policy['sd']:.4f}" in section
    assert f"heading for about {_signed(policy['b6_1 at the end'], 3)} in policy and {_signed(value['b6_1 at the end'], 3)} in value" in section
    assert -0.010 < policy["b6_1 at the end"] < 0                                              # LK's rule: no win, for either reason
    assert value["b6_1 at the end"] > 0.003
    assert too_early["sd"] > 2 * policy["sd"]
    assert abs(too_early["drift"]) > 5 * abs(policy["drift"])


# ---------------------------------------------------------------- the price

def test_the_costs(price: Any, section: str) -> None:
    for start, names in (("384 × 5", ["384 × 5"]), ("384 × 6", ["384 × 6"]), ("384 × 8", ["384 × 8"]), ("a fixed table", ["tables, 256 × 8, low", "tables, 256 × 8, high"]),
                         ("the same", ["tables, 384 × 8, low", "tables, 384 × 8, high"])):
        cells = _row(section, start)
        for cell, form in ((cells[2], "as ours"), (cells[3], "by arithmetic")):
            pairs = [price.cost(n)[form] for n in names]
            assert cell == _to((min(p[0] for p in pairs), max(p[1] for p in pairs))), (start, form)
        assert (cells[1] == "yes") == price.nets()[names[0]].taken
    for net, blocks in (("free", (8, 10, 11)), ("bt6w", (6, 7, 8))):
        cells = _row(section, f"`{net}`")
        assert {price.nets()[f"{net}, {b} blocks"].taken for b in blocks} == {False}
        assert cells[1:] == ["no", " / ".join(_to(price.cost(f"{net}, {b} blocks")["as ours"]) for b in blocks), "not known"]
        most = [b for b in blocks if price.cost(f"{net}, {b} blocks")["as ours"][1] <= 1.05][-1]
        assert f"`{net}` could have {most} blocks" in section or f"and `{net}` {most} within the limit of 1.05" in section
    # As it would have to play: refused, so with today's forward beside a line that is compiled
    free, bt6w = (price.cost(n)["today's forward"] for n in ("free, 8 blocks", "bt6w, 6 blocks"))
    assert f"`free8` would cost {_to(free)} of our generation and `bt6w6` {_to((bt6w[0], bt6w[0]))}" in section
    assert max(bt6w) < 1.38


def test_the_queue_is_cus(price: Any) -> None:
    """At CU's own share of card time the cost of its net is CU's, by both bounds, and today's forward is near what run FK's clock gave."""
    cu = price.cu.costs("as in the proof")["nets"]["384x8"]
    ours = price.cost("384 × 8")
    assert ours["as ours"][0] == pytest.approx(cu["low"], abs=0.01)
    assert ours["by arithmetic"][0] == pytest.approx(cu["high"], abs=0.015)
    fast, today = price.cu.card_ms()["lean16_compiled"], price.cu.card_ms()["today"]
    for share in price.CARD_IN_USE:
        assert price.generation(today, share, 1.0, "today") / price.generation(fast, share, 1.0) == pytest.approx(1.30, abs=0.01)
    assert price.own_work(0.71) < price.own_work(0.66) < price.own_work(0.59)                 # a card in use for longer: players with less work of their own


# ---------------------------------------------------------------- the worth

def test_what_the_nets_are_worth(price: Any, section: str) -> None:
    def said(start: str, leads: tuple[float, float], costs: tuple[float, float]) -> None:
        cells = _row(section, start, -1)
        assert cells[1] == (_to(leads, "+", 3) if leads[0] < 0 else _to(leads, digits=3))
        for cell, run in zip(cells[2:], ("BN", "VL2"), strict=True):
            assert cell.split(",")[0] == _to((price.worth(leads[0], costs[1], run), price.worth(leads[1], costs[0], run)), "+", 0), (start, run)

    for name in ("384 × 5", "384 × 6"):
        said(name, (price.lead_by_size(name, price.BY_WIDTH), price.lead_by_size(name)), price.between(name))
    links = -price.foretold()["b6_1 at the end"]
    said("links as good", (links, links), (0.98, 1.05))
    for width, gain in ((256, (0.0, 0.0)), (384, (price.lead_by_size("384 × 8", price.BY_WIDTH), price.lead_by_size("384 × 8")))):
        said(f"tables, {width}", (gain[0] - 0.033, gain[1] - 0.016), price.between(f"tables, {width} × 8, low", f"tables, {width} × 8, high"))
    assert f"take a lead of {price.needed(10, 1):.3f} nats in policy" in section
    assert f"By VL2's, 10 Elo would take {price.needed(10, 1, 'VL2'):.3f} nats" in section
    for run in ("BN", "VL2"):
        assert price.worth(price.needed(10, 1.05, run), 1.05, run) == pytest.approx(10)


def test_what_a_test_is_worth(price: Any, section: str) -> None:
    bn, vl2 = price.of_a_test("384 × 5"), price.of_a_test("384 × 5", "VL2")
    assert (f"with a chance of {bn['at least 10']:.0%} by BN's ratio and {vl2['at least 10']:.0%} by VL2's, and 20 or more with {bn['at least 20']:.0%} "
            f"and {vl2['at least 20']:.0%}") in section
    assert f"win in loss in {bn['wins']:.0%} of cases" in section
    assert f"worth about {bn['test']:.0f} to {vl2['test']:.0f} Elo two weeks later" in section
    assert f"worth only {bn['perfect test']:.0f} to {vl2['perfect test']:.0f}." in section
    assert f"with its {price.HOURS['test']} card hours" in section
    at = price.reading_of_equal_worth("384 × 5", "384 × 8", "VL2")
    assert f"above a reading of about {_signed(at, 0)}" in section
    assert price.reading_of_equal_worth("384 × 5", "384 × 8") < 40                              # below +40 the long line ends by its own rule


# ---------------------------------------------------------------- what the reader is told first

def test_the_record_and_the_list_say_withdrawn(price: Any) -> None:
    anchor = "#" + re.sub(r"[^a-z0-9 -]", "", TITLE.removeprefix("## ").lower()).replace(" ", "-")
    first = next(x for x in RECORD.read_text().splitlines()[1:] if x)
    assert first.startswith("**Withdrawn on 2026-12-24, before any net trained")
    assert f"]({anchor})" in first
    (entry,) = [x for x in (DOCS / "README.md").read_text().splitlines() if x.startswith("- [2026-12-23 · LK · ")]
    assert f"({RECORD.name}{anchor})" in entry
    assert "**WITHDRAWN on 2026-12-24, before any net trained.**" in entry
    assert f"a lead of {price.needed(10, 1):.3f} nats" in entry
