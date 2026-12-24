"""docs/experiments/2026-12-24-catch-up-larger-net.md: its numbers are those of its study, and the cost cell reads made-up runs as the record says."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-catch-up-larger-net.md"
FOLDER = DOCS / "source/2026-12-24-catch-up-larger-net"
Patch = pytest.MonkeyPatch


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def cc(monkeypatch: Patch) -> Any:
    monkeypatch.setitem(sys.modules, "clocktest", _load("clocktest", DOCS / "source/2026-12-24-compiled-forward-clock/clocktest.py.txt"))
    return _load("costcell", FOLDER / "costcell.py.txt")


@pytest.fixture(scope="module")
def study() -> Any:
    return _load("catch_up_study", FOLDER / "study.py.txt")


def _row(start: str) -> list[str]:
    (line,) = [x for x in RECORD.read_text().splitlines() if x.startswith(f"| {start}")]
    return [c.strip(" *") for c in line.strip("|").split("|")]


def _signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "\N{MINUS SIGN}")


# ---------------------------------------------------------------- the study

def test_the_costs_are_the_queues(study: Any) -> None:
    text, proof = RECORD.read_text(), study.costs("as in the proof")
    for start, net in (("384 × 12 | 1.83", "384x12"), ("384 × 8, today's smolgen", "384x8"), ("384 × 6, small smolgen", "384x6, small smolgen")):
        cells, x = _row(start), proof["nets"][net]
        assert cells[1].split(" ")[0] == f"{x['today']:.2f}"
        assert cells[2] == f"{x['low']:.2f} to {x['high']:.2f}"
    assert f"The model gives {proof['faster']:.2f} times as many generations" in text
    measured = sum(study.COMPILED_PLAY) / sum(study.TODAY_PLAY)
    assert proof["share_of_play"] == pytest.approx(measured, abs=0.03)                 # what the model was set to
    fuller = [study.costs(m)["nets"] for m in ("slower players", "a full machine")]
    for net, said in (("384x12", "{:.2f} to {:.2f} for 384 × 12"), ("384x8", "{:.2f} to {:.2f} for 384 × 8")):
        assert said.format(min(m[net]["low"] for m in fuller), max(m[net]["high"] for m in fuller)) in text


def test_when_a_switch_pays(study: Any) -> None:
    text = RECORD.read_text()
    for gain in (20, 38, 60):
        for cost, cell in zip((1.13, 1.39, 1.56), _row(f"{gain} | ")[1:], strict=True):
            at = study.pays_from(gain, cost, 14)
            assert cell.split(",")[0] == "any" if at == 0 else cell.replace(",", "").startswith(f"{at:.0f}")
    assert study.pays_from(20, 1.13, 14) == pytest.approx(353, abs=1)
    assert study.lead(20, 1.13, 353.5, 14) == pytest.approx(0, abs=0.05)
    small, large = study.wrong_switch(1.13), study.wrong_switch(1.39)
    assert (f"loses {small['days']:.1f} days (384 × 8) or {large['days']:.1f} days (384 × 12): {small['at_once']:.0f} or {large['at_once']:.0f} Elo of growth at that moment, "
            f"of which {small['after_two_weeks']:.0f} or {large['after_two_weeks']:.0f} are still missing") in text
    line = study.held(7)
    assert f"Seven hours cost it {line['generations']:.0f} generations: {line['at_once']:.0f} Elo at once and {line['after_two_weeks']:.0f} after two weeks" in text


def test_what_the_match_can_see(study: Any) -> None:
    for line in (40, 50, 60):
        assert _row(f"line at +{line} ")[1:] == [f"{study.passes(t, line):.0%}" for t in (0, 10, 25, 40, 55, 70)]


# ---------------------------------------------------------------- what a cost changes

def test_what_each_cost_would_change(cc: Any, study: Any) -> None:
    text = RECORD.read_text()
    for net, costs in (("384x8", ("1.05", "1.10", "1.13", "1.16", "1.20")), ("384x12", ("1.20", "1.32", "1.39", "1.45", "1.56"))):
        table = text.split(f"| Cost of 384 × {net.split('x')[1]} |")[1].split("\n\n")[0]
        rows = {c[0].split(",")[0]: c for c in ([x.strip(" *") for x in line.strip("|").split("|")] for line in table.splitlines()[2:])}
        for said in costs:
            cells, c = rows[said], float(said)
            assert cells[1] == f"{cc.need(c):.0f}"
            assert cells[2] == f"{cc.breaks_even(c, cc.GAIN[net]):+.0f}"
            assert cells[3] == " / ".join(_signed(study.lead(g, c, 975, 14)) for g in (20, 38, 60))
            if net == "384x8":
                assert cells[4:] == [f"+{cc.switch_line(c):.0f}", "as registered"]
    assert cc.LAW == study.LAW
    assert cc.follows({"384x8": 1.206, "384x12": 1.5})["test"] == "as registered"
    assert cc.follows({"384x8": 1.207, "384x12": 1.5})["test"] == "NOT WITHOUT AN AMENDMENT"
    assert "| above 1.206 |" in text


def test_the_costs_choose_the_net_and_the_line_but_never_the_threshold(cc: Any) -> None:
    text = RECORD.read_text()
    for costs, net, line in (((1.13, 1.39), "384x8", 40.0), ((1.16, 1.30), "384x8", 50.0), ((1.10, 1.166), "384x12", 50.0), ((1.10, 1.167), "384x8", 40.0),
                             ((1.0, 1.4), "384x8", 40.0)):
        got = cc.follows({"384x8": costs[0], "384x12": costs[1]})
        assert (got["net"], got["line_of_the_match"], got["no_test_from_reading"]) == (net, line, 70.0)
    assert f"if it costs at most {cc.INSTEAD:.2f} times as much as 384 × 8" in text
    assert "| **+70 or more** |" in text
    assert "| **below +70** |" in text
    assert "103 × ln(later / earlier)" in text
    assert round(cc.READING / cc.SPAN) == 103
    assert cc.breaks_even(1.13, 13.0) == pytest.approx(72, abs=0.5)
    assert cc.breaks_even(1.39, 19.0) == pytest.approx(39, abs=0.5)
    assert "a day-two reading of +72 and 384 × 12 at +39" in text
    assert "up to generation 615" in text
    assert "generations 972 to 975 minus that of 492 to 495" in text


def test_the_rule_of_the_test(cc: Any) -> None:
    text, plan = RECORD.read_text(), cc.TEST
    assert (cc.due(69.9), cc.due(70.0), cc.due(-5.0)) == (True, False, True)
    assert round(70 * math.log(1093.5 / 493.5) / cc.SPAN) == 82                     # a reading taken one link later: the same growth asks for more
    assert (cc.due(81.9, later=1093.5), cc.due(82.1, later=1093.5)) == (True, False)
    for given, said in (({"behind": 0.0151}, "NOT CAUGHT UP"), ({"behind": 0.015}, "MATCH OWED"), ({"behind": -0.01, "first": 9.9}, "STOP"), ({"behind": 0, "first": 10.0}, "MORE PAIRS OWED"),
                        ({"behind": 0, "first": 50.0, "whole": (40.0, 25.0)}, "SWITCH MAY BE REGISTERED"), ({"behind": 0, "first": 50.0, "whole": (39.9, 25.0)}, "STRONGER, BUT DOES NOT PAY"),
                        ({"behind": 0, "first": 50.0, "whole": (8.0, 0.0)}, "STOP"), ({"behind": 0, "first": 50.0, "whole": (45.0, -1.0)}, "STOP")):
        assert cc.word(line=40.0, **given) == said
        assert f"**{said}**" in text or said.endswith("OWED")
    first, last = plan["generations"]
    assert f"the line's generations {first} to {last}, each row once" in text
    assert f"The rows of generations {first} to {last} stay on the run's disk" in text
    assert last - first + 1 == 400
    assert f"is more than **{plan['behind']}** above the line's" in text
    assert f"**First {plan['first_pairs']} opening pairs; below +{plan['first_least']:.0f} the test ends.** Otherwise 1,200 more, and all {plan['pairs']:,} count together" in text
    assert _row("**+70 or more**")[1] == "103 or more"
    assert _row("**below +70**")[1] == "below 103"


# ---------------------------------------------------------------- the reading of the cell

GIVEN = {"nets": {n: {"file": f"{n}.pt", "sha256": f"sha-{n}"} for n in ("ours", "x8", "x12", "small", "large")}}


def _cells(cc: Any, drift: float = 1.0, **speed: float) -> dict[str, dict[str, Any]]:
    """A run in which a net needs ``speed`` times 20 microseconds a search. ``drift``: how much slower the machine gets from cell to cell."""
    speed = {"ours": 1.0, "x8": 1.2, "x12": 1.8, "small": 1.0, "large": 1.4, **speed}
    start = {"256x8": 20.0, "384x8": 22.0, "384x12": 27.0}
    out = {}
    for i, (net, k) in enumerate(cc.ORDER):
        searches, ready = 2.7e6 if cc.NETS[net][1] == "short" else 4.2e6, start[cc.NETS[net][0]]
        out[f"{net}_{k}"] = {"finished": True, "net": f"sha-{net}", "forward_form_realised": "lean16_compiled", "timing_independent": True, "paused_seconds": 0.0, "load": 9.0,
                             "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6, "searches": searches, "ready_s": [ready - 1, ready],
                             "wall_seconds": ready + searches * 20e-6 * speed[net] * drift ** i}
    return out


def test_the_cost_of_a_generation(cc: Any) -> None:
    got = cc.decide(_cells(cc), GIVEN)
    assert got["verdict"] == "READ"
    assert got["time_per_search"] == pytest.approx({"256x8": 1.0, "384x8": 1.1, "384x12": 1.4})             # 0.2 x 0.4 / 0.8
    ours = 190 + 20 + 41 + 45
    assert got["cost_of_a_generation"] == pytest.approx({"384x8": (190 * 1.1 + 22 + 41 + 45) / ours, "384x12": (190 * 1.4 + 27 + 41 * 1.33 + 45) / ours})
    text = RECORD.read_text()
    assert f"= {cc.PLAY_S:.0f} × time a search + start + {cc.UPDATES_S:.0f} × time an update + {cc.REST_S:.0f}." in text
    assert "1 for 8 blocks, 1.33 for 12" in text
    assert got["follows"]["net"] == "384x8"
    for start, wall in ((-9.0, -9.0), (9.0, 9.0)):              # one start faster or slower than the others does not count
        cells = _cells(cc)
        cells["ours_2"] |= {"ready_s": [20 + start], "wall_seconds": cells["ours_2"]["wall_seconds"] + wall}
        assert cc.decide(cells, GIVEN)["start_s"]["256x8"] == 20


def test_a_drift_of_the_machine_cancels(cc: Any) -> None:
    steady, drifting = (cc.decide(_cells(cc, d), GIVEN)["cost_of_a_generation"] for d in (1.0, 1.007))
    assert drifting == pytest.approx(steady, rel=1e-6)


@pytest.mark.parametrize(("cell", "change", "said"), [
    ("x8_2", {"finished": False, "why": "exit 1"}, "x8_2 did not finish (exit 1)"), ("large_1", {"net": "another"}, "large_1 played another net"),
    ("ours_1", {"forward_form_realised": "module"}, "ours_1 ran the forward module"), ("small_1", {"paused_seconds": 3.0}, "small_1 was paused or resumed"),
    ("x12_1", {"timing_independent": False}, "x12_1 was paused or resumed"),
    ("x12_2", {"compiled_forward": [{"programs": 7, "from_disk": 6}]}, "x12_2 compiled programs anew")])
def test_what_makes_it_unread(cc: Any, cell: str, change: dict[str, Any], said: str) -> None:
    cells = _cells(cc)
    cells[cell] |= change
    assert cc.decide(cells, GIVEN) == {"problems": [said], "verdict": "UNREAD"}


@pytest.mark.parametrize(("net", "faster", "apart", "want"), [
    ("x8", 1.06, [], (1.2 / math.sqrt(1.06), 1.8, 1.4)), ("x8", 1.08, ["384x8"], (1.2, 1.8, 1.4)), ("large", 1.08, ["384x12, trained"], (1.2, 1.8, 1.4)),
    ("x12", 1.08, ["384x12"], (1.2, 1.8 / 1.08, 1.4))])
def test_when_the_rounds_differ_the_dearer_one_counts(cc: Any, net: str, faster: float, apart: list[str], want: tuple[float, ...]) -> None:
    cells = _cells(cc)
    cells[f"{net}_1"]["searches"] *= faster
    got = cc.decide(cells, GIVEN)
    assert (got["verdict"], got["one_round_counts"]) == ("READ", apart)
    assert got["time_per_search_as_measured"] == pytest.approx(dict(zip(("384x8", "384x12", "384x12, trained"), want, strict=True)))
    if apart:           # no cost comes out lower than without the fast round
        steady = cc.decide(_cells(cc), GIVEN)["cost_of_a_generation"]
        assert all(got["cost_of_a_generation"][s] >= steady[s] - 1e-9 for s in steady)


@pytest.mark.parametrize("speed", [{"x8": 1.9}, {"x8": 0.99}, {"large": 0.98}])
def test_nets_out_of_order_are_unread(cc: Any, speed: dict[str, float]) -> None:
    assert cc.decide(_cells(cc, **speed), GIVEN)["verdict"] == "UNREAD"


# ---------------------------------------------------------------- the driver

def _run(cc: Any, monkeypatch: Patch, tmp_path: Path, fails: str = "") -> list[str]:
    played: list[str] = []

    class Fake(cc.Driver):
        def __init__(self, a: argparse.Namespace) -> None:      # pyright: ignore[reportMissingSuperCall]
            self.out, self.dry, self.budget, self.gate = Path(a.out), a.dry, 60.0, None

        def child(self, name: str, cmd: Any, *limits_and_place: Any) -> bool:
            net = cmd[cmd.index("--net") + 1]
            assert limits_and_place[2] == Path(self.out) / cc.NETS[net][0] / "gen_0001"
            assert ("--fill" in cmd) == name.startswith("fill")
            played.append(name)
            if name == fails:
                return False
            if not name.startswith("fill"):
                (Path(self.out) / f"{name}.json").write_text(json.dumps(_cells(cc)[name]))
            return True
    monkeypatch.setattr(cc, "Driver", Fake)
    given = tmp_path / "generations.json"
    given.write_text(json.dumps(GIVEN))
    cc.run(argparse.Namespace(out=str(tmp_path), dry=str(given), pin="", minutes=1.0))
    return played


def test_the_driver_makes_the_programs_first_and_plays_there_and_back(cc: Any, monkeypatch: Patch, tmp_path: Path) -> None:
    there = ["ours_1", "x8_1", "x12_1", "small_1", "large_1"]
    assert _run(cc, monkeypatch, tmp_path) == ["fill_256x8", "fill_384x8", "fill_384x12", *there, *(n.replace("_1", "_2") for n in reversed(there))]
    assert json.loads((tmp_path / "decision.json").read_text())["verdict"] == "READ"


@pytest.mark.parametrize(("fails", "count"), [("fill_384x8", 2), ("x12_1", 6)])
def test_the_driver_ends_at_the_first_cell_that_fails(cc: Any, monkeypatch: Patch, tmp_path: Path, fails: str, count: int) -> None:
    assert _run(cc, monkeypatch, tmp_path, fails)[count - 1:] == [fails]
    assert json.loads((tmp_path / "decision.json").read_text())["verdict"] == "UNREAD"


def test_a_second_start_plays_a_faulty_cell_again_and_no_other(cc: Any, tmp_path: Path) -> None:
    driver, given = object.__new__(cc.Driver), tmp_path / "generations.json"
    driver.out, driver.dry, driver.made_by = tmp_path / "run", str(given), {"pin": "here"}
    driver.left = lambda: -1.0                                                      # so ``child`` keeps a cell or refuses to start it
    driver.out.mkdir()
    given.write_text(json.dumps(GIVEN))
    cells = _cells(cc)
    cells["x8_1"]["compiled_forward"][3] = {"programs": 7, "from_disk": 6}
    for time in (0, 1):
        for name, c in cells.items():
            (driver.out / f"{name}.json").write_text(json.dumps({**c, "made_by": driver.made_by}))
        assert [f"{net}_{k}" for net, k in cc.ORDER if not driver.play(f"{net}_{k}", net)] == ["x8_1"]
        assert not (driver.out / "x8_1.json").exists()
        assert json.loads((driver.out / f"rejected/x8_1.{time}.json").read_text())["compiled_forward"][3]["from_disk"] == 6
    (driver.out / "fill_256x8.json").write_text(json.dumps({"finished": True, "made_by": driver.made_by}))
    assert driver.play("fill_256x8", "ours", "--fill")


def test_hold_stops_a_start(cc: Any, monkeypatch: Patch, tmp_path: Path) -> None:
    (tmp_path / "HOLD").write_text("")
    monkeypatch.setattr(cc.ck, "BANK", tmp_path)
    with pytest.raises(SystemExit):
        cc.run(argparse.Namespace(out=str(tmp_path / "run"), dry="", pin="", minutes=1.0))
    assert not (tmp_path / "run").exists()


def test_the_cell_asks_for_what_the_record_says(cc: Any) -> None:
    text = RECORD.read_text()
    assert cc.PLAY == {"short": {"games": 1536, "max_plies": 48, "resign_threshold": None}, "whole": {"games": 1536}}
    assert "1,536 games each, cut at 48 plies" in text
    assert f"If they differ by more than {cc.AGREE:.0%}, the one that makes the larger net dearer counts." in text
    assert cc.FORM == "lean16_compiled"
    assert [n for n, _ in cc.ORDER] == [*cc.NETS, *reversed(cc.NETS)]
    assert cc.UPDATES == {"256x8": 1.0, "384x8": 1.0, "384x12": 1.33}
    assert math.isclose(cc.SPAN, 0.679, abs_tol=0.001)
