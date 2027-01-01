"""docs/experiments/2026-12-25-wider-net-cost.md: its numbers are its script's, its rule keeps to them, and the games that every net plays are the sealed ones."""
from __future__ import annotations

import importlib.util
import io
import json
import math
import re
import shutil
import sys
import time
from collections.abc import Iterator
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests._child_env import gpu_free_env

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/experiments/2026-12-25-wider-net-cost.md"
SOURCES = {"widthcost": "2026-12-25-wider-net-cost", "forced": "2026-12-25-wider-net-cost", "mkinputs": "2026-12-25-wider-net-cost", "mknets": "2026-12-25-wider-net-cost",
           "playcount": "2026-12-24-player-count"}
KNOWN: dict[str, Any] = {
    "generation": 5, "games": 2304, "digest": "sealed", "rows": 45000, "searched_plies": [30000] * 6, "players": 6, "updates": 276, "searches": {"played": 6_000_000, "all": 10_000_000},
    "nets": {n: {"sha256": f"sha {n}", "shape": list(s)} for n, s in {"256x8": (256, 8, 8), "384x5": (384, 12, 5), "384x6": (384, 12, 6), "384x8": (384, 12, 8)}.items()}}


@pytest.fixture(scope="module")
def bank(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """The scripts under the names that they have in the bank, and loaded from there."""
    folder = tmp_path_factory.mktemp("bank") / "scripts"
    folder.mkdir()
    for name, record in SOURCES.items():
        shutil.copyfile(ROOT / f"docs/experiments/source/{record}/{name}.py.txt", folder / f"{name}.py")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        modules = {}
        for name in ("playcount", "forced", "mknets", "mkinputs", "widthcost"):
            loader = SourceFileLoader(name, str(folder / f"{name}.py"))
            spec = importlib.util.spec_from_loader(name, loader)
            assert spec is not None
            modules[name] = importlib.util.module_from_spec(spec)
            patch.setitem(sys.modules, name, modules[name])
            loader.exec_module(modules[name])
        yield SimpleNamespace(folder=folder, **modules)


# ---------------------------------------------------------------- made-up cells

def _turns(width: Any = 1.0, *, boards: int = 128, begins: float = 20.0) -> list[list[tuple[float, int, int]]]:
    """Six players, 100 turns a second apart. 1,000 rows a turn while the boards are full, which they are for 60 turns; then they empty."""
    out = []
    for p in range(6):
        rows, t = 0, []
        for k in range(100):
            at_play = boards if k < 60 else boards * (100 - k) // 50
            rows += round(1000 * at_play / boards)
            t.append((begins + 0.1 * p + k * width, at_play, rows))
        out.append(t)
    return out


def _cell(wc: Any, name: str, *, play: float = 100.0, learn: float = 50.0, load: float = 20.0, speed: float = 60_000.0, rows: int = 6_000_000) -> dict[str, Any]:
    net = KNOWN["nets"][wc.net_of(name)]
    first, played = [load - 1.0, load, load, load, load, load + 1.0], load + play
    return {"cell": name, "finished": True, "why": "", "others": False, "zero": 0.0, "over_the_card_limit_mib": 0, "looks": 200, "least_free_mib": 50_000, "neighbours": {}, "took_s": 200.0,
            "speed": speed, "full_for": 60.0, "turns": [100] * 6, "memory": {"crew": {"peak_mib": 10_000, "in_use": 70.0}, "learner": {"peak_mib": 8_000, "in_use": 95.0}},
            "crew": {"started": 0.0, "first": first, "played": played, "sealed": played + 2.0, "net": net["sha256"], "forward_form_realised": "lean16_compiled",
                     "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6, "timing_independent": True, "paused_seconds": 0.0, "buffer_full_flushes": 0, "prior_entropy": 1.1,
                     "top1_agreement": 0.8, "mean_root_visited_children": 9.0},
            "learner": {"released": played + 3.0, "build": played + 9.0, "updating": played + 14.0, "updated": played + 9.0 + learn - 6.0, "read_out": played + 9.0 + learn, "done": played + 60.0,
                        "shape": list(net["shape"]), "updates": 276, "rows_ahead": [1], "ledger_ahead": True, "reserved_mib": 5000},
            "players": [{"searched_plies": 30_000, "not_played": 0, "rows": rows // 6, "calls": 7000, "programs": {"128": 4000, "512": 3000}, "reserved_mib": 1100}] * 6,
            "games": {"games": 2304, "digest": "sealed", "rows": 45_000, "plies": 180_000}}


def _run(wc: Any, seconds: dict[str, tuple[float, float]]) -> dict[str, dict[str, Any]]:
    """Cells of a whole run whose generations take ``seconds``: the learn step is the same everywhere, and the play takes what is left."""
    fixed = 20.0 + 50.0 + wc.REST_S
    out = {}
    for name in wc.ORDER:
        whole = seconds[wc.net_of(name)][int(name[-1]) - 1] - fixed        # the play of a whole generation, of which 4/6.0 are missing here at 60,000 rows a second
        out[name] = _cell(wc, name, play=whole - 4_000_000 / 60_000)
    return out


def _decided(wc: Any, cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return wc.decide(cells, {n: wc.measured(c, KNOWN) for n, c in cells.items() if not wc.problems(n, c, KNOWN)}, KNOWN)


EXAMPLE = {"256x8": (270.0, 272.0), "384x5": (269.0, 268.0), "384x6": (288.0, 284.0), "384x8": (322.0, 324.0)}


# ---------------------------------------------------------------- the rule

def test_the_records_limits_are_those_of_the_growth_law(bank: SimpleNamespace) -> None:
    """A generation that takes r times as long costs 160 ln r Elo in the long run, and A times the arithmetic brings W log2 A."""
    wc, text = bank.widthcost, RECORD.read_text()
    for net, arithmetic in {"384x5": 1.30, "384x6": 1.54, "384x8": 2.03}.items():
        limits = [math.exp(w * math.log2(arithmetic) / 160.0) for w in (25.0, 38.0)]
        assert [wc.needed(x, net) for x in limits] == pytest.approx([25.0, 38.0])
        assert wc.needed(1.0, net) == 0.0
        assert f"| {net.replace('x', ' × ')} | {arithmetic:.2f} | {limits[0]:.3f} | {limits[1]:.3f} |" in text
        just = 1e-6
        assert wc.word_of(net, (1.0, 0.9, limits[0] - just)) == "IN"
        assert wc.word_of(net, (1.0, 0.9, limits[0] + just)) == "IN ONLY WITH PROOF"
        assert wc.word_of(net, (1.0, limits[1] - just, 2.0)) == "IN ONLY WITH PROOF"
        assert wc.word_of(net, (1.0, limits[1] + just, 2.0)) == "OUT"


def test_the_records_example(bank: SimpleNamespace) -> None:
    """The ratios and their ranges once more by least squares, and the record's table of them."""
    wc, text = bank.widthcost, RECORD.read_text()
    res = _decided(wc, _run(wc, EXAMPLE))
    assert not res["problems"]
    for n, s in EXAMPLE.items():
        assert res["seconds_a_generation"][n] == pytest.approx(s)
    nets = list(EXAMPLE)
    design = np.array([[*(float(n == m) for m in nets), r - 0.5] for n in nets for r in (0, 1)])
    y = np.log([EXAMPLE[n][r] for n in nets for r in (0, 1)])
    fit, rest, _, _ = np.linalg.lstsq(design, y, rcond=None)
    half = 3.182 * math.sqrt(float(rest[0]) / 3)         # eight cells less four nets and one round
    for n in wc.WIDE:
        m = float(fit[nets.index(n)] - fit[0])
        want = [math.exp(m + k * half) for k in (0, -1, 1)]
        assert res["nets"][n]["ratio"] == pytest.approx(want)
        a, b = EXAMPLE[n]
        assert f"| {n.replace('x', ' × ')} | {a:.0f}, {b:.0f} | {want[0]:.3f} [{want[1]:.3f}, {want[2]:.3f}] | {res['words'][n]} |" in text, (n, want, res["words"][n])
    assert set(res["words"].values()) == {"IN", "IN ONLY WITH PROOF"}


def test_a_scatter_too_small_to_be_true_is_not_believed(bank: SimpleNamespace) -> None:
    wc = bank.widthcost
    got = wc.ratios({"256x8": (270.0, 270.0), "384x5": (270.0, 270.0), "384x6": (270.0, 270.0), "384x8": (324.0, 324.0)})["384x8"]
    assert got == pytest.approx((1.2, 1.2 * math.exp(-3.182 * 0.004), 1.2 * math.exp(3.182 * 0.004)))


def test_a_steady_drift_changes_no_ratio(bank: SimpleNamespace) -> None:
    wc = bank.widthcost
    true = {"256x8": 270.0, "384x5": 268.0, "384x6": 285.0, "384x8": 325.0}
    at = {n: tuple(true[n] * math.exp(0.01 * wc.ORDER.index(f"{n}-{r}")) for r in "12") for n in true}
    for n, (ratio, low, high) in wc.ratios(at).items():
        assert ratio == pytest.approx(true[n] / true["256x8"])
        assert low < ratio < high
    assert [wc.net_of(c) for c in wc.ORDER] == [wc.net_of(c) for c in reversed(wc.ORDER)]


def test_no_word_without_both_cells(bank: SimpleNamespace) -> None:
    wc = bank.widthcost
    cells = _run(wc, EXAMPLE)
    three = _decided(wc, {k: v for k, v in cells.items() if k != "384x8-2"})
    assert three["words"]["384x8"] == "UNREAD"
    assert "UNREAD" not in (three["words"]["384x5"], three["words"]["384x6"])
    assert set(three["nets"]) == {"384x5", "384x6"}
    without_ours = _decided(wc, {k: v for k, v in cells.items() if k != "256x8-1"})
    assert set(without_ours["words"].values()) == {"UNREAD"}
    two = _decided(wc, {k: v for k, v in cells.items() if k not in ("384x8-2", "384x6-1")})
    assert set(two["words"].values()) == {"UNREAD"}


def test_a_net_that_does_not_fit_is_out_and_the_others_keep_their_words(bank: SimpleNamespace) -> None:
    wc = bank.widthcost
    cells = _run(wc, EXAMPLE)
    cells["384x8-1"].update(finished=False, why="25000 MiB on the card, the limit is 24576", over_the_card_limit_mib=25_000)
    del cells["384x8-2"]
    res = _decided(wc, cells)
    assert res["words"]["384x8"] == "NOT USABLE"
    assert {res["words"][n] for n in ("384x5", "384x6")} <= {"IN", "IN ONLY WITH PROOF", "OUT"}
    assert "384x8" not in res["nets"]
    # also when a cell came to its end before the driver saw the card full: no ratio speaks for that net
    cells = _run(wc, EXAMPLE)
    assert _decided(wc, cells)["words"]["384x5"] == "IN"
    cells["384x5-2"]["over_the_card_limit_mib"] = 25_000
    res = _decided(wc, cells)
    assert res["words"] == {"384x5": "NOT USABLE", "384x6": "IN", "384x8": "IN ONLY WITH PROOF"}
    assert "384x5" not in res["nets"]


FAULTS: dict[str, tuple[str, dict[str, Any], str]] = {
    "another net at play": ("crew", {"net": "sha of another"}, "another net"),
    "another net learns": ("learner", {"shape": [256, 8, 8]}, "another net"),
    "today's forward": ("crew", {"forward_form_realised": "module"}, "not the compiled forward"),
    "compiled anew": ("crew", {"compiled_forward": [{"programs": 7, "from_disk": 7}] * 5 + [{"programs": 7, "from_disk": 6}]}, "compiled anew"),
    "resumed": ("crew", {"timing_independent": False}, "paused, resumed"),
    "paused": ("crew", {"paused_seconds": 3.0}, "paused, resumed"),
    "a full buffer": ("crew", {"buffer_full_flushes": 1}, "full buffer"),
    "fewer updates": ("learner", {"updates": 275}, "updates instead of"),
    "read its rows itself": ("learner", {"rows_ahead": []}, "read its older rows itself"),
    "a moment is missing": ("learner", {"read_out": None}, "not everything"),
}


def test_a_good_cell_counts(bank: SimpleNamespace) -> None:
    wc = bank.widthcost
    for name in wc.ORDER:
        assert wc.problems(name, _cell(wc, name), KNOWN) == []


@pytest.mark.parametrize("fault", FAULTS)
def test_a_cell_with_a_fault_does_not_count(bank: SimpleNamespace, fault: str) -> None:
    wc = bank.widthcost
    part, change, said = FAULTS[fault]
    c = _cell(wc, "384x6-1")
    c[part].update(change)
    c[part] = {k: v for k, v in c[part].items() if v is not None}
    found = wc.problems("384x6-1", c, KNOWN)
    assert len(found) == 1
    assert said in found[0]


@pytest.mark.parametrize(("change", "said"), [
    ({"finished": False, "why": "time limit"}, "did not finish"), ({"looks": 20}, "not watched"), ({"speed": 0.0}, "never had all their boards"),
    ({"games": {"games": 2303, "digest": "other", "rows": 45_000}}, "not the line's games"), ({"games": {"games": 2304, "digest": "other", "rows": 45_100}}, "rows, the line has")])
def test_a_cell_that_was_not_the_registered_work_does_not_count(bank: SimpleNamespace, change: dict[str, Any], said: str) -> None:
    wc = bank.widthcost
    found = wc.problems("256x8-1", {**_cell(wc, "256x8-1"), **change}, KNOWN)
    assert len(found) == 1
    assert said in found[0]


def test_plies_that_were_left_out(bank: SimpleNamespace) -> None:
    """A few games may end otherwise with another net's arithmetic; more than 0.2 % of the plies may not go unplayed."""
    wc = bank.widthcost
    c = _cell(wc, "384x5-2")
    c["players"] = [{**p, "not_played": n} for p, n in zip(c["players"], (360, 0, 0, 0, 0, 0), strict=True)]
    assert wc.problems("384x5-2", c, KNOWN) == []
    c["players"][1] = {**c["players"][1], "not_played": 1}
    assert "361 of their plies" in wc.problems("384x5-2", c, KNOWN)[0]
    c = _cell(wc, "384x5-2")
    c["players"] = [{**c["players"][0], "searched_plies": 29_999}, *c["players"][1:]]
    assert "not the line's games" in wc.problems("384x5-2", c, KNOWN)[0]


# ---------------------------------------------------------------- the seconds

def test_the_missing_games_are_added_at_the_speed_of_full_boards(bank: SimpleNamespace) -> None:
    """6 of 10 million searches were played, with one row each. The other 4 million rows take 66.7 s at 60,000 a second."""
    wc = bank.widthcost
    got = wc.measured(_cell(wc, "256x8-1", play=110.0, learn=50.0, load=20.0, speed=60_000.0), KNOWN)
    assert got["play"] == pytest.approx(110.0)
    assert got["whole_play"] == pytest.approx(110.0 + 4_000_000 / 60_000)
    assert (got["load"], got["seal"], got["learn"]) == pytest.approx((20.0, 2.0, 50.0))
    assert got["a_second"] == pytest.approx(6_000_000 / 110.0)


def test_the_speed_is_read_while_all_boards_are_at_play(bank: SimpleNamespace) -> None:
    speed, seconds = bank.widthcost.full_speed(_turns())
    # the last player's first turn is at 20.5, the first player's last full one at 79; each makes 1,000 rows a second
    assert seconds == pytest.approx(58.5)
    assert speed == pytest.approx(6000.0)
    slower, _ = bank.widthcost.full_speed(_turns(1.25))
    assert slower == pytest.approx(4800.0)
    dip = _turns()
    at, boards, rows = dip[2][10]
    dip[2][10] = (at, boards - 4, rows)     # four boards wait a turn for their next game
    assert bank.widthcost.full_speed(dip) == pytest.approx((speed, seconds))
    # the first player has 124 boards from turn 40 on, which still counts as full, or 120, which does not
    for fewer, until in ((4, 58.5), (8, 38.5)):
        some = _turns()
        some[0] = [(at, b - fewer if 40 <= k < 60 else b, n) for k, (at, b, n) in enumerate(some[0])]
        assert bank.widthcost.full_speed(some) == pytest.approx((speed, until))
    assert bank.widthcost.full_speed([*_turns()[:5], [(200.0, 128, 10)]]) == (0.0, 0.0)


# ---------------------------------------------------------------- the driver

def _driver(wc: Any, out: Path, plays: list[dict[str, Any]]) -> tuple[Any, list[str]]:
    """The driver without a card and without children: it is given what each cell was."""
    d, played = object.__new__(wc.Driver), []
    d.out, d.dry, d.known, d.nets, d.budget, d.started = out, "", KNOWN, list(wc.NETS), math.inf, 0.0

    def play(cell: str) -> dict[str, Any]:
        played.append(cell)
        (out / cell).mkdir()
        return plays.pop(0)
    d.play = play
    return d, played


def test_a_cell_with_a_problem_is_played_once_more(bank: SimpleNamespace, tmp_path: Path) -> None:
    wc = bank.widthcost
    bad = {**_cell(wc, "384x8-1"), "looks": 0}
    d, played = _driver(wc, tmp_path, [bad, _cell(wc, "384x8-1")])
    assert d.next("384x8-1")
    assert played == ["384x8-1"] * 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["384x8-1", "384x8-1.first"]
    assert "384x8" in d.nets


def test_the_run_ends_when_no_net_can_get_a_word(bank: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fault that every cell has does not keep the line waiting for all eight of them, twice."""
    wc = bank.widthcost
    d, played = _driver(wc, tmp_path, [{**_cell(wc, n), "looks": 0} for n in ("384x8-1", "384x8-1", "384x6-1", "384x6-1")])
    d.cells()
    assert played == ["384x8-1"] * 2 + ["384x6-1"] * 2
    # one net less is no reason to stop, today's net is
    for bad, order in (("384x5-1", "384x8-1 384x6-1 384x5-1 256x8-1 256x8-2 384x6-2 384x8-2"), ("256x8-1", "384x8-1 384x6-1 384x5-1 256x8-1")):
        d, played = _driver(wc, tmp_path, [])

        def step(cell: str, d: Any = d, played: list[str] = played, bad: str = bad) -> bool:
            played.append(cell)
            if cell == bad:
                d.nets.remove(wc.net_of(cell))
            return True
        monkeypatch.setattr(d, "next", step, raising=False)
        d.cells()
        assert " ".join(played) == order


def test_a_net_too_large_for_the_card_is_left_out_and_another_job_ends_the_run(bank: SimpleNamespace, tmp_path: Path) -> None:
    wc = bank.widthcost
    full = {**_cell(wc, "384x8-1"), "finished": False, "why": "25000 MiB", "over_the_card_limit_mib": 25_000}
    d, played = _driver(wc, tmp_path, [full, {**_cell(wc, "384x6-1"), "finished": False, "others": True}])
    assert d.next("384x8-1")
    assert d.nets == ["256x8", "384x5", "384x6"]
    assert not d.next("384x6-1")
    assert played == ["384x8-1", "384x6-1"]


def test_no_cell_begins_that_cannot_end(bank: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wc = bank.widthcost
    d, played = _driver(wc, tmp_path, [])
    monkeypatch.setattr(d, "left", lambda: wc.NEED_S["384x8"] - 1.0, raising=False)
    assert not d.next("384x8-2")
    assert played == []


def test_a_word_is_not_played_away(bank: SimpleNamespace, tmp_path: Path) -> None:
    wc = bank.widthcost
    for n, words in (("0.void", dict.fromkeys(wc.WIDE, "OUT")), (1, {"384x5": "IN", "384x6": "UNREAD", "384x8": "UNREAD"}), (2, {"384x5": "OUT", "384x6": "IN", "384x8": "NOT USABLE"})):
        (tmp_path / f"run-{n}").mkdir()
        (tmp_path / f"run-{n}/decision.json").write_text(json.dumps({"words": words}))
    a = SimpleNamespace(out=str(tmp_path / "run-3"), dry="known.json")
    with pytest.raises(SystemExit) as stop:
        wc.run(a)
    assert stop.value.code == 1
    assert not (tmp_path / "run-3").exists()
    assert wc.first_words(tmp_path / "run-3") == {"384x5": ("IN", "run-1"), "384x6": ("IN", "run-2"), "384x8": ("NOT USABLE", "run-2")}
    assert wc.first_words(tmp_path / "run-2") == {"384x5": ("IN", "run-1")}
    assert wc.first_words(tmp_path / "run-1") == {}


STAND_IN = '''"""In place of the crew and the learn step: it writes what they write. A second of the line is 3 milliseconds here, and it is slept through."""
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("what")
for x in ("net", "run", "out", "dry", "programs"):
    p.add_argument(f"--{x}")
p.add_argument("--fill", action="store_true")
a = p.parse_args()
base = Path(a.dry or Path(__file__).resolve().parents[1] / "inputs/known.json")         # as widthcost.inputs has it
known, plan = (json.loads(base.with_name(x).read_text()) for x in ("known.json", "plan.json"))
assert a.dry or (os.environ["GATE"], os.environ["NUMPY_MADVISE_HUGEPAGE"], os.environ["CUDA_VISIBLE_DEVICES"]) == ("inherited", "0", "77")
assert a.fill or a.what != "crew" or os.environ.get("WIDTH_TOGETHER") == ("6" if a.dry else None)
play, learn = (3 * x for x in plan[a.net])
cell, out, zero = Path(a.out).parent, Path(a.out), time.monotonic_ns()
if a.fill:
    if cell.name == plan.get("full"):
        Path(plan["card"]).write_text("25000, 90, 0, 0, 0")
        time.sleep(60)
    time.sleep(plan.get("a fill takes", 0.0))
    Path(os.environ["WIDTH_ALONE"]).write_text(json.dumps({"ms": {"128": play / 100, "512": play / 50}, "waiting": {"128": 0.4, "512": 0.9}}))
    raise SystemExit(0)
if cell.name == plan.get("fails") and not Path(f"{cell}.first").exists():
    raise SystemExit(5)


def at(ms, *stamps):
    time.sleep(max(0.0, ms / 1e3 - (time.monotonic_ns() - zero) / 1e9))
    for name in stamps:
        print(f"[simple_rl] stamp {name} generation=5 mono_ns={zero + int(ms * 1e6)}", flush=True)


if a.what == "learn":
    out.with_suffix(".primed").touch()
    assert sys.stdin.readline() == "go\\n"
    zero = time.monotonic_ns()
    at(15, "trainer_build_started")
    at(18, "updates_started")
    at(15 + learn - 3, "last_update")
    at(15 + learn, "post_train_readings")
    out.write_text(json.dumps({"released_ns": zero, "done_ns": zero + int((learn + 18) * 1e6), "updates": known["updates"], "shape": known["nets"][a.net]["shape"], "rows_ahead": [1],
                               "ledger_ahead": True, "reserved_mib": 5000}))
    raise SystemExit(0)
at(0, "collect_started")
at(60, *["collect_first_move"] * 6)
if cell.name == plan.get("full"):
    Path(plan["card"]).write_text("25000, 90, 0, 0, 0")
    time.sleep(60)
for n in range(6):          # 60 turns with all boards, 40 more in which they empty. All of it takes ``play``, and three fifths of the rows come before the boards empty
    rows = [10_000 * k for k in range(1, 61)] + [600_000 + 10_000 * k for k in range(1, 41)]
    lines = [f"{zero + int((60 + play * (k + 1) / 100) * 1e6)},{128 if k < 60 else 120 - 3 * (k - 60)},{r}\\n" for k, r in enumerate(rows)]
    Path(os.environ["WIDTH_TURNS"], f"player_{n}.csv").write_text("".join(lines))
    Path(os.environ["WIDTH_TURNS"], f"player_{n}.json").write_text(json.dumps({"searched_plies": 30_000, "not_played": 0, "rows": 1_000_000, "calls": 7000, "programs": {"128": 4000, "512": 3000},
                                                                               "reserved_mib": 1100}))
at(60 + play, "collect_played")
at(66 + play, "collect_sealed")
made = Path(a.run, "gen_0005/collect")
made.mkdir(parents=True)
(made / "games.jsonl").write_text("".join(json.dumps(g) + "\\n" for g in plan["games"]))
assert (cell.parent / f"fill-{a.net}/crew/forward-cache") == Path(a.programs)
out.write_text(json.dumps({"net": known["nets"][a.net]["sha256"], "forward_form_realised": "lean16_compiled", "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6, "timing_independent": True,
                           "paused_seconds": 0.0, "buffer_full_flushes": 0, "prior_entropy": 1.1, "top1_agreement": 0.8, "mean_root_visited_children": 9.0}))
'''


def _games(bank: SimpleNamespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Twelve made-up games, and what is known of them."""
    games = [{"opening_id": f"o{n}", "dole_index": n // 6, "moves": [1, 2, n], "result": "1-0", "resolution": "resign", "rows": 15, "resign": None} for n in range(12)]
    return games, {**KNOWN, "games": 12, "rows": 180, "digest": bank.mkinputs.digest(games)}


@pytest.fixture
def small_run(bank: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The whole driver with stand-in children, a made-up card, and a clock on which a second of the line is 3 milliseconds. -> play it with a plan"""
    wc, (games, known), card = bank.widthcost, _games(bank), tmp_path / "card"
    card.write_text("9000, 70, 0, 0, 0")
    (tmp_path / "stand_in.py").write_text(STAND_IN)
    (tmp_path / "known.json").write_text(json.dumps(known))
    for name in ("widthcost.py", "forced.py", "playcount.py"):
        shutil.copyfile(bank.folder / name, tmp_path / name)
    monkeypatch.setattr(wc, "HERE", tmp_path / "stand_in.py")
    monkeypatch.setattr(wc, "REST_S", wc.REST_S * 3e-3)
    monkeypatch.setattr(wc, "adopt", lambda: None)
    monkeypatch.setattr(wc.signal, "signal", lambda *_: None)
    monkeypatch.setattr(wc.pc, "smi", card.read_text)
    monkeypatch.setattr(wc.pc, "free_mib", lambda: 40_000)          # a CI runner has less than the driver asks for
    monkeypatch.setattr(wc.pc.Card, "EVERY_S", 0.01)
    monkeypatch.setattr(wc.pc.Card.__init__, "__defaults__", (card.read_text,))
    driver = wc.Driver.__init__

    def init(self: Any, a: Any) -> None:
        driver(self, a)
        self.card.read = card.read_text         # a rehearsal has no card; here it is made up

    def ask_gate(_: Any) -> list[str]:          # the gate passes once the memory of our last child is given back
        card.write_text("9000, 70, 0, 0, 0")
        time.sleep(0.05)
        return []
    monkeypatch.setattr(wc.Driver, "__init__", init)
    monkeypatch.setattr(wc.Driver, "ask_gate", ask_gate)

    def play(seconds: dict[str, tuple[float, float]], **more: Any) -> dict[str, Any]:
        (tmp_path / "plan.json").write_text(json.dumps({**seconds, "games": games, "card": str(card), **more}))
        wc.run(SimpleNamespace(out=str(tmp_path / "run-1"), code=str(ROOT), dry=str(tmp_path / "known.json"), minutes=45.0))
        return json.loads((tmp_path / "run-1/decision.json").read_text())
    return play


SECONDS = {"256x8": (90.0, 50.0), "384x5": (88.0, 50.0), "384x6": (96.0, 54.0), "384x8": (120.0, 66.0)}         # play of the cell and learn step


def test_the_driver_plays_reads_and_says_its_words(small_run: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = small_run(SECONDS)
    said = capsys.readouterr().out
    assert res["problems"] == res["first_tries_that_do_not_count"] == res["no_room"] == []
    # 100 turns take ``play``, and each has 60,000 rows. 4 of 6 million rows more are played at the same speed.
    for net, (play, learn) in SECONDS.items():
        assert res["seconds_a_generation"][net] == pytest.approx([(20.0 + play * (1 + 4 / 6) + learn + 30.7) * 3e-3] * 2, rel=1e-3)
    ours = 20.0 + 150.0 + 50.0 + 30.7
    assert res["nets"]["384x8"]["ratio"][0] == pytest.approx((20.0 + 200.0 + 66.0 + 30.7) / ours, rel=1e-3)
    assert res["words"] == {"384x5": "IN", "384x6": "IN", "384x8": "OUT" if 1.263 / 1.013 > 1.275 else "IN ONLY WITH PROOF"}
    assert [x.split()[3:5] for x in said.splitlines() if " == " in x] == [["384x5", "IN"], ["384x6", "IN"], ["384x8", "IN"]]
    assert " broke: " not in said
    assert len(re.findall(r"^(?:256x8|384x[568])-[12] .* True$", said, re.M)) == 8
    assert "MiB" in said
    cell = json.loads((tmp_path / "run-1/384x6-2/cell.json").read_text())
    assert cell["memory"]["crew"] == {"peak_mib": 9000, "in_use": 70.0}
    assert not (tmp_path / "run-1/384x6-2/crew").exists()           # half a gigabyte a cell is not kept
    order = sorted((json.loads(p.read_text())["zero"], p.parent.name) for p in (tmp_path / "run-1").glob("*/cell.json"))
    assert " ".join(n[:-2] for _, n in order) == "384x8 384x6 384x5 256x8 256x8 384x5 384x6 384x8"
    assert "Order: `384x8 384x6 384x5 256x8 | 256x8 384x5 384x6 384x8`" in RECORD.read_text()


def test_the_driver_repeats_a_cell_and_leaves_out_a_net_that_is_too_large(small_run: Any, tmp_path: Path) -> None:
    res = small_run(SECONDS, fails="384x5-1", full="384x8-1")
    assert res["words"]["384x8"] == "NOT USABLE"
    assert res["words"]["384x5"] == "IN"
    assert "ended with 5" in res["first_tries_that_do_not_count"][0]
    assert not (tmp_path / "run-1/384x8-2").exists()
    assert "25000 MiB" in res["no_room"][0]


def test_the_driver_leaves_out_a_net_whose_programs_alone_fill_the_card(small_run: Any, tmp_path: Path) -> None:
    res = small_run(SECONDS, full="fill-384x8")
    assert res["words"] == {"384x5": "IN", "384x6": "IN", "384x8": "NOT USABLE"}
    assert res["no_room"] == ["384x8-1: 25000 MiB on the card, the limit is 24576"]
    assert [p.name for p in (tmp_path / "run-1").glob("384x8-*/*")] == ["cell.json"]


def test_the_first_word_of_a_net_stands(small_run: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A later launch plays all of it again for a net that has no word. The others keep theirs, whatever it would say now, and a net that was too large for the card is not loaded again."""
    (tmp_path / "run-0").mkdir()
    (tmp_path / "run-0/decision.json").write_text(json.dumps({"words": {"384x5": "OUT", "384x6": "UNREAD", "384x8": "NOT USABLE"}}))
    res = small_run(SECONDS)
    assert res["words"] == {"384x5": "OUT", "384x6": "IN", "384x8": "NOT USABLE"}
    assert res["words_of_this_launch_alone"] == {"384x5": "IN", "384x6": "IN", "384x8": "UNREAD"}
    assert res["words_from_before"] == {"384x5": "run-0", "384x8": "run-0"}
    assert not list((tmp_path / "run-1").glob("*384x8*"))
    said = [x.split(" == ")[1] for x in capsys.readouterr().out.splitlines() if " == " in x]
    assert [x.split(" -> ")[0] for x in said] == ["384x5 OUT", "384x6 IN", "384x8 NOT USABLE"]
    assert said[0].endswith("So said run-0, and it stands; this launch alone: IN")
    assert "run-0" not in said[1]


DRIVE = '''"""The driver as launch.sh starts it, with a made-up gate and card. ``gate``: what the gate says after each cell; empty is a pass, and when nothing is left, too."""
import os, sys, types
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import widthcost as wc
bank, asked = here.parent, 0


def require_gpu_idle(tool):
    print("the gate is asked for", tool)
    os.environ["GATE"] = "inherited"


def check(tool, env):
    global asked
    assert "GATE" not in env
    said = (bank / "gate").read_text().splitlines()
    asked += 1
    reasons = [x for x in (said[asked - 1] if asked <= len(said) else "").split(";") if x]
    if "HOLD" in reasons:
        (bank / "HOLD").touch()
        reasons = []
    return types.SimpleNamespace(passed=not reasons, reasons=reasons)


def probe_processes(seams, pid, uid):
    """Somebody is on the card while ``beside`` runs, and has left when the gate is asked."""
    place = bank / "run-1" / (bank / "beside").read_text() if (bank / "beside").exists() else None
    there = place and place.exists() and not any((place / x).exists() for x in ("cell.json", "alone.json"))
    return "a process holds the GPU device: pid 78 via fd 8: python" if there else None, "", []


gate = types.ModuleType("gpu_gate")
gate.ENV_PASSED, gate.ENV_ALLOW, gate.require_gpu_idle, gate.check = "GATE", "ALLOW", require_gpu_idle, check
gate.Seams, gate.probe_processes = object, probe_processes
sys.modules["chess_anti_engine.utils.gpu_gate"] = gate
sleep = wc.time.sleep
wc.HERE, wc.time.sleep = here / "stand_in.py", lambda s: sleep(min(s, 0.05))
wc.REST_S, wc.LOOK_S, wc.pc.Card.EVERY_S = wc.REST_S * 3e-3, 0.01, 0.01
os.environ["CUDA_VISIBLE_DEVICES"] = "77"       # no such card, and nothing here loads torch: a launch leaves the name as it is
wc.pc.smi = lambda: "9000, 70, 0, 0, 0"
wc.pc.Card.__init__.__defaults__ = (wc.pc.smi,)
wc.pc.free_mib = lambda: 40_000
wc.main()
'''


@pytest.mark.parametrize(("gate", "beside", "code", "played", "said"), [
    # memory that nobody accounts for is ours and goes back; a look at the card is no job
    (["GPU memory.used 9000 MiB > ceiling 4608 MiB", "GPU utilisation 12 %;a process holds the GPU device: pid 77 via fd 3: nvidia-smi"], "", 0, 8, "== 384x8 IN ONLY WITH PROOF"),
    (["", "a process holds the GPU device: pid 77 via fd 8: python"], "", 0, 2, "the run ends here: a process holds the GPU device: pid 77"),
    ([], "384x6-1", 0, 2, "the run ends here: a process holds the GPU device: pid 78"),
    ([], "fill-384x5", 4, 0, "the run ends here: a process holds the GPU device: pid 78"),
    (["", "", "HOLD"], "", 3, 3, "HOLD appeared: stopped before 256x8-1")])
def test_a_launch_goes_through_the_gate(bank: SimpleNamespace, tmp_path: Path, gate: list[str], beside: str, code: int, played: int, said: str) -> None:
    """The way that a rehearsal does not take: the gate before the start and after every cell, HOLD, and the pass that the children inherit."""
    import os
    import subprocess
    (games, known), scripts = _games(bank), tmp_path / "bank/scripts"
    shutil.copytree(bank.folder, scripts, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "bank/inputs").mkdir()
    for name, text in (("scripts/stand_in.py", STAND_IN), ("scripts/drive.py", DRIVE), ("gate", "\n".join(gate)), ("inputs/known.json", json.dumps(known)), ("beside", beside or "nothing"),
                       ("inputs/plan.json", json.dumps({**SECONDS, "games": games, "a fill takes": 0.5 if beside.startswith("fill") else 0.0}))):
        (tmp_path / "bank" / name).write_text(text)
    done = subprocess.run([sys.executable, "-B", str(scripts / "drive.py"), "run", "--out", str(tmp_path / "bank/run-1"), "--code", str(ROOT)], env=gpu_free_env({**os.environ}),
                          capture_output=True, text=True, timeout=100, check=False)
    assert done.returncode == code, done.stdout + done.stderr
    assert said in done.stdout
    assert "the gate is asked for width_cost" in done.stdout
    cells = sorted((tmp_path / "bank/run-1").glob("*-[12]/cell.json"))
    assert len(cells) == played
    res = json.loads((tmp_path / "bank/run-1/decision.json").read_text())
    assert ("UNREAD" in res["words"].values()) == (played < 8)
    if played == 8:
        assert res["problems"] == []


# ---------------------------------------------------------------- the games

def test_the_streams_stand_where_the_line_had_them(bank: SimpleNamespace, tmp_path: Path) -> None:
    """The journal of each ply holds the state of the game's own generator after as many numbers as the line had drawn."""
    drawn = {0: [0, 1, 32, 33], 3: [0, 29]}
    game = [g for g, x in drawn.items() for _ in x]
    np.savez(tmp_path / "player_0.npz", seed=np.int64(77), game=np.asarray(game), ply=np.arange(len(game)), move=np.arange(len(game)), full=np.zeros(len(game), bool),
             drawn=np.asarray([k for x in drawn.values() for k in x]), value=np.zeros(len(game)))
    got = bank.forced.entries(tmp_path / "player_0.npz", 77)
    assert sorted(got) == [0, 3]
    for g, x in drawn.items():
        for k, entry in zip(x, got[g], strict=True):
            stream = np.random.default_rng(np.random.SeedSequence(77, spawn_key=(g,)))
            stream.random(k)
            other = np.random.default_rng(0)
            other.bit_generator.state = entry["s0"]
            assert other.random(3).tolist() == stream.random(3).tolist()
    with pytest.raises(RuntimeError, match="belongs to seed 77"):
        bank.forced.entries(tmp_path / "player_0.npz", 78)


def test_in_a_rehearsal_the_players_begin_together(bank: SimpleNamespace, tmp_path: Path) -> None:
    """Else the tiny games of the first player are over before the second has loaded, and no cell counts. The cells on the card do without: they are the line's."""
    import threading
    early = threading.Thread(target=bank.forced.meet, args=(tmp_path, 0, 2), daemon=True)
    early.start()
    early.join(0.2)
    assert early.is_alive()
    bank.forced.meet(tmp_path, 1, 2)
    early.join(10.0)
    assert not early.is_alive()


def _play_settings(**kw: Any) -> Any:
    """The line's search settings, with few searches. The threshold ends most games early, half of them only on paper."""
    from tests.test_simple_rl_resign import _settings
    return _settings(concurrency=4, seed=79, sims=16, fast_sims=4, full_prob=0.25, temp_start=0.0, temp_floor=0.0, root_noise_after=1.0, tree_reuse=False, c_scale=1.0,
                     q_spread_floor=2.0, repetition_draw="in_tree_twofold", max_plies=40, resign_threshold=-1e-4, resign_min_ply=0, resign_playthrough=0.5, **kw)


@pytest.fixture(scope="module")
def line(bank: SimpleNamespace, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A tiny generation of the real collect, with the journal that it wrote, and its first games counted again from what it sealed."""
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
    from tests.test_simple_rl_resign import _openings
    to, journal = tmp_path_factory.mktemp("line"), []
    write = collect_mod._Journal.write

    def kept(self: Any, entries: list[dict[str, Any]]) -> None:
        journal.extend(json.loads(json.dumps(entries)))
        write(self, entries)
    settings = _play_settings(games=8, collect_procs=1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
        patch.setattr(collect_mod._Journal, "write", kept)
        gen = to / "loop/gen_0001/collect"
        collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=save_tiny_checkpoint(to / "net.pt"), train_jsonl=_openings(to), settings=settings)
    (to / "play").mkdir()
    known = bank.mkinputs.forced_games(gen, _openings(to), 5, to / "play")
    return {"to": to, "gen": gen, "journal": journal, "known": known, "settings": settings, "book": _openings(to)}


def test_the_sealed_games_give_the_journal_that_the_collect_wrote(bank: SimpleNamespace, line: dict[str, Any]) -> None:
    seed = json.loads((line["gen"] / "manifest.json").read_text())["seeds"]["collect_procs"][0]
    got = bank.forced.entries(line["to"] / "play/player_0.npz", seed)
    assert sorted(got) == [0, 1, 2, 3, 4]
    mine = {(e["i"], e["p"]): e for g in got.values() for e in g}
    theirs = {(e["i"], e["p"]): e for e in line["journal"] if e["i"] < 5}
    assert mine.keys() == theirs.keys()
    assert {f for e in theirs.values() for f in (e["f"],)} == {True, False}
    for k, e in theirs.items():
        assert (mine[k]["m"], mine[k]["f"], mine[k]["s0"]) == (e["m"], e["f"], e["s0"]), k
    resigned = [g["resign"] for g in map(json.loads, (line["gen"] / "games.jsonl").read_text().splitlines()) if g["dole_index"] < 5 and g["resign"]]
    assert {r["played_out"] for r in resigned} == {True, False}
    assert sorted(e["v"] for e in mine.values() if e["v"]) == sorted(r["value"] for r in resigned)
    searches = {True: 16, False: 4}
    assert line["known"]["searches"] == {"played": sum(searches[e["f"]] for e in theirs.values()), "all": sum(searches[e["f"]] for e in line["journal"])}
    assert line["known"]["searched_plies"] == [len(theirs)]


def test_a_forced_reply_and_a_mate_draw_no_numbers(bank: SimpleNamespace) -> None:
    """A game by hand, because the tiny line has neither: g2g3 is white's only legal move at its third ply, and after it Qxg3 would mate. What is drawn is worked out here a second way."""
    import chess

    from chess_anti_engine.moves import move_to_index
    from chess_anti_engine.selfplay.opening import seed_board_from_line
    start = chess.STARTING_FEN
    line, mates = f"{start} | f2f3 e7e5 h2h3 d8h4 g2g3 h4d8 a2a3 a7a6 b2b3 b7b6 c2c3 c7c6 d2d3 d7d6", 0
    moves = seed_board_from_line(line).move_stack
    for game in range(40):
        numbers, board, at = np.random.default_rng(np.random.SeedSequence(7, spawn_key=(game,))), chess.Board(), 0
        played, want = [], []
        for move in moves:
            legal = list(board.legal_moves)
            played.append(move_to_index(move, board))
            if len(legal) > 1:
                full = bool(numbers.random() < 0.25)
                want.append((board.ply(), played[-1], full, at, 0.0))
                at += 1
                mate = "Qxg3#" in map(board.san, legal)
                mates += full and mate
                if full and not mate:
                    numbers.random(len(legal))
                    at += len(legal)
            board.push(move)
        assert len(want) == len(moves) - 1
        assert bank.mkinputs.counted({"moves": played, "dole_index": game, "resign": None}, start, 7, {w[0] for w in want if w[2]}) == want
    assert mates > 3


def test_another_net_plays_the_same_games(bank: SimpleNamespace, line: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The claim on which the timing rests, on the collect's own path: the moves, ends and rows are the line's, although the net would have played otherwise."""
    from dataclasses import replace

    from chess_anti_engine import selfplay
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    for name in ("_draw_book", "_own_network", "_play_proc"):        # what the scripts replace is put back after the test
        monkeypatch.setattr(collect_mod, name, getattr(collect_mod, name))
    bank.forced.first_openings(collect_mod, 8)
    settings, net = replace(line["settings"], games=5), save_tiny_checkpoint(line["to"] / "other.pt", 1)
    ends = {}
    batch = selfplay.play_batch
    for forced in (False, True):
        def play_batch(*a: Any, _forced: bool = forced, **k: Any) -> Any:
            return batch(*a, **{**k, **({"forced_prefixes": bank.forced.entries(line["to"] / "play/player_0.npz", k["game_rng_base"])} if _forced else {})})
        monkeypatch.setattr(selfplay, "play_batch", play_batch)
        gen = line["to"] / f"again-{forced}/gen_0001/collect"
        collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=net, train_jsonl=line["book"], settings=settings)
        ends[forced] = bank.mkinputs.digest([json.loads(x) for x in (gen / "games.jsonl").read_text().splitlines()])
    assert ends[True] == line["known"]["digest"]
    assert ends[False] != line["known"]["digest"]


# ---------------------------------------------------------------- a cell's two children, on a tiny line

SHAPES = {"256x8": (32, 2, 2), "384x5": (48, 3, 1), "384x6": (48, 3, 1), "384x8": (48, 3, 2)}


def _small_net(path: Path, seed: int = 1) -> Path:
    """A tiny net of the line's design, with two blocks."""
    from dataclasses import asdict

    import torch

    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
    from chess_anti_engine.uci.model_loader import model_config_from_arch
    from tests.test_collect_compiled_forward import DESIGN
    torch.manual_seed(seed)
    build_trainer(model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **asdict(ModelConfig()), **DESIGN}), TrainSettings(device="cpu"), log_dir=None).save(path)
    return path


def _in_this_process(patch: pytest.MonkeyPatch) -> None:
    """The collect on the path of the compiled forward, but without torch's compiler and without processes of its own: the rewritten net runs as it is, and two programs count as
    found on disk. What the crew and a player replace is put back at the end."""
    import torch

    from chess_anti_engine import inference, selfplay
    from chess_anti_engine.model.fast_forward import FastForward
    from chess_anti_engine.selfplay import manager
    from chess_anti_engine.simple_rl import collect, common, compiled_forward
    from tests.simple_rl_helpers import quiet_stockfish
    for module, name in ((collect, "_draw_book"), (collect, "_proc_main"), (collect, "_fill_main"), (collect, "_own_network"), (collect, "_play_proc"), (selfplay, "play_batch"),
                         (manager, "run_network_turn")):
        patch.setattr(module, name, getattr(module, name))
    main = collect._proc_main

    def run(specs: list[Any]) -> list[dict[str, Any]]:
        entry, collect._proc_main = collect._proc_main, main        # a spawned process has the module as it is
        for spec in specs:
            entry(spec)
        collect._proc_main = entry
        return collect._proc_records(specs)
    patch.setattr(collect, "_run_procs", run)
    patch.setattr(collect, "_open_stockfish", quiet_stockfish)
    patch.setattr(collect, "_enter_proc", lambda spec: None)
    patch.setattr(collect, "_fill_forward_cache", lambda spec: None)
    patch.setattr(common, "exit_after_durable_outputs", lambda code: None)
    patch.setattr(compiled_forward, "compiled", lambda model, folder, *_: FastForward(model, dtype=torch.float32))
    patch.setattr(inference, "_is_compiled_module", lambda module: isinstance(module, FastForward))
    patch.setattr(compiled_forward, "realised_form", lambda model: compiled_forward.LEAN16_COMPILED)
    patch.setattr(compiled_forward, "programs", lambda: {"programs": 2, "breaks": 0, "from_disk": 2})


@pytest.fixture(scope="module")
def copies(bank: SimpleNamespace, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two generations played and learned by the line's code, and what mkinputs.py lays out of them for the cells."""
    from chess_anti_engine.simple_rl import collect as collect_mod
    from chess_anti_engine.simple_rl import learn
    from tests.test_simple_rl_resign import _LINES
    to = tmp_path_factory.mktemp("small line")
    book = to / "book.jsonl"         # so many openings that no generation begins two games alike
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(x + m for m in ("", " a2a3 a7a6", " h2h3 h7h6") for x in _LINES)))
    play, step = _play_settings(games=10, collect_procs=1, forward_form="lean16_compiled", eval_chunk_rows=96, search_heads_only=True), learn.TrainSettings(device="cpu", batch_size=8, probe_rows=32, holdout_frac=0.2, presentations=2, weight_average="ema",
                                                                                 weight_average_decay=0.9, value_head_lr_mult=0.5, w_wdl=0.25, snapshot_updates=(1,))
    net, trained = _small_net(to / "net.pt"), None
    last = net
    with pytest.MonkeyPatch.context() as patch:
        _in_this_process(patch)
        for g in (1, 2):
            collect_mod.collect_generation(gen_dir=to / f"loop/gen_{g:04d}/collect", generation=g, checkpoint=net, train_jsonl=book, settings=play)
            learn.train_generation(run_dir=to / "loop", generation=g, init_checkpoint=trained or net, prev_trainer_checkpoint=trained, settings=step, resume_files=False)
            last, trained, net = net, to / f"loop/gen_{g:04d}/train/model.pt", to / f"loop/gen_{g:04d}/train/model_avg.pt"
    bank.mkinputs.lay_out(to / "loop", 2, book, last, 6, to / "copies",
                          lambda n, rows, there: bank.mknets.make(n, *bank.mknets.positions(rows), there, SHAPES, {2: (), 1: (1,)}))
    return to / "copies"


def test_a_wide_net_plays_and_learns_what_the_line_did(bank: SimpleNamespace, copies: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    """The two children of a cell, in this process and without compiling: the real collect and the real learn step. What they leave is a cell that counts."""
    wc, known, before = bank.widthcost, json.loads((copies / "known.json").read_text()), bank.mkinputs.tree(copies)
    (tmp_path / "turns").mkdir()
    _in_this_process(monkeypatch)
    monkeypatch.setattr(wc, "begin", lambda: None)
    monkeypatch.setenv("WIDTH_GAMES", str(copies / "play"))
    monkeypatch.setenv("WIDTH_TURNS", str(tmp_path / "turns"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("go\n"))
    c: dict[str, Any] = {"cell": "384x8-1", "finished": True, "looks": 10**6, "zero": 0.0}
    for name, child, more in (("crew", wc.crew, {"programs": "", "fill": False}), ("learner", wc.learn, {"until_build": False})):
        out = tmp_path / f"{name}.json"
        capfd.readouterr()
        child(SimpleNamespace(net="384x8", run=str(tmp_path / name), out=str(out), dry=str(copies / "known.json"), **more))
        told = json.loads(out.read_text())
        c[name] = {**told, **wc.stamps("".join(capfd.readouterr()), 0.0), **{x: told[f"{x}_ns"] / 1e9 for x in ("released", "done") if f"{x}_ns" in told}}
    assert (tmp_path / "learner.primed").exists()
    c["players"] = [json.loads(p.read_text()) for p in sorted((tmp_path / "turns").glob("player_*.json"))]
    turns = wc.turns_of(tmp_path, 0.0)
    c["speed"], c["full_for"] = wc.full_speed(turns)
    c["games"] = wc.Driver.games(None, tmp_path / "crew/gen_0002/collect/games.jsonl")
    assert c["games"]["digest"] == known["digest"]
    assert (known["games"], known["games_of_the_generation"], len(turns)) == (6, 10, 1)
    (player,), (turn,) = c["players"], turns
    assert turn[-1][2] == player["rows"] > player["searched_plies"] == known["searched_plies"][0]
    assert sum(player["programs"].values()) == player["calls"]
    assert set(player["programs"]) <= {"64", "96"}
    assert c["learner"]["updates"] == known["updates"] > 2
    assert wc.problems("384x8-1", c, known) == []
    got = wc.measured(c, known)
    assert got["whole_play"] > got["play"] > 0 < got["learn"]
    assert bank.mkinputs.tree(copies) == before             # nothing wrote into the copies


# ---------------------------------------------------------------- the nets

def test_the_wide_nets_answer_as_the_net_that_they_were_made_from(bank: SimpleNamespace, tmp_path: Path) -> None:
    import torch

    from tests.test_collect_compiled_forward import _planes
    nets, source, x = bank.mknets, _small_net(tmp_path / "line.pt"), _planes(24)
    payload = torch.load(source, weights_only=False)
    for k, v in payload["model"].items():           # a fresh net has no mean over its directions, a trained one has
        if re.fullmatch(r"blocks\.\d\.ln[12]\.bias|embed_gate_add|layer_smolgens\.\d\.dense2\.bias", k):
            v += 0.3
    torch.save(payload, source)
    legal = torch.rand((24, 1858), generator=torch.Generator().manual_seed(3)) < 0.05
    shapes = {"ours": (32, 2, 2), "shorter": (48, 3, 1), "wide": (48, 3, 2)}
    got = nets.make(source, x, legal, tmp_path / "nets", shapes, {2: (), 1: (1,)})
    sealed = torch.load(source, weights_only=True)["model"]
    for k, v in torch.load(tmp_path / "nets/ours.pt", weights_only=True)["model"].items():
        assert torch.equal(v, sealed[k]), k
    for name, shape in shapes.items():
        payload = torch.load(tmp_path / f"nets/{name}.pt", weights_only=True)
        assert nets.shape_of(payload["arch"]) == shape
        assert got[name]["shape"] == list(shape)
    # the shorter net was made sharper and the wide one was made after it: nothing of that may be left in it
    assert got["shorter"]["sharpened"] != 1.0
    wide = torch.load(tmp_path / "nets/wide.pt", weights_only=True)["model"]
    assert float(wide["policy_own.log_temp"]) == pytest.approx(float(sealed["policy_own.log_temp"]) + 0.5 * math.log(48 / 32), abs=1e-6)
    # what the spare directions bring into a layer norm has the mean of the net's own ones, so that the norm takes the same mean away
    models = {n: nets.build(p["arch"], p["model"]) for n in ("ours", "wide") for p in (torch.load(tmp_path / f"nets/{n}.pt", weights_only=True),)}
    own = {n: m.weight.numel() for n, m in models["ours"].named_modules() if isinstance(m, torch.nn.LayerNorm)}
    came: dict[str, torch.Tensor] = {}

    def look(name: str) -> Any:
        return lambda _, given: came.update({name: given[0].detach().float()})
    for n, m in models["wide"].named_modules():
        if isinstance(m, torch.nn.LayerNorm) and m.weight.numel() > own[n]:
            m.register_forward_pre_hook(look(n))
    with torch.no_grad():
        models["wide"](x)
    assert sorted(came) == sorted(f"{part}.{i}.{norm}" for i in range(2) for part, norm in (("blocks", "ln1"), ("blocks", "ln2"), ("layer_smolgens", "ln2")))
    for n, v in came.items():
        mine, spare = v[..., :own[n]], v[..., own[n]:]
        assert abs(float(mine.mean())) > 0.05 * float(mine.std()), n
        assert float(spare.mean()) == pytest.approx(float(mine.mean()), abs=0.02 * float(mine.std())), n
    nets.make(source, x, legal, tmp_path / "alone", {n: shapes[n] for n in ("ours", "wide")}, {2: (), 1: (1,)})
    for k, v in torch.load(tmp_path / "alone/wide.pt", weights_only=True)["model"].items():
        assert torch.equal(v, wide[k]), k
    assert got["wide"]["from_the_lines_net"]["policy_kl"] < 0.02
    assert got["wide"]["from_the_lines_net"]["value"] < 0.02
    assert got["shorter"]["from_the_same_net_256_wide"]["policy_kl"] < 0.02
    assert got["shorter"]["prior_entropy"] == pytest.approx(got["ours"]["prior_entropy"], abs=0.02)
    assert got["wide"]["arithmetic"] > got["shorter"]["arithmetic"]
    assert got["wide"]["arithmetic"] > 1.5


def test_the_record_names_what_the_nets_are(bank: SimpleNamespace) -> None:
    """Shapes, blocks left out (counted from 1 in the record), and the arithmetic of the break-even table."""
    text = RECORD.read_text()
    assert {n: s for n, s in bank.mknets.SHAPES.items() if n != "256x8"} == {"384x5": (384, 12, 5), "384x6": (384, 12, 6), "384x8": (384, 12, 8)}
    for net, blocks in {"384x6": bank.mknets.LEFT_OUT[6], "384x5": bank.mknets.LEFT_OUT[5]}.items():
        said = ", ".join(str(b + 1) for b in blocks[:-1]) + f" and {blocks[-1] + 1}"
        assert re.search(rf"\| {net.replace('x', ' × ')} \|[^\n]*without blocks {said}", text), (net, said)
    assert bank.mknets.LEFT_OUT[8] == ()
