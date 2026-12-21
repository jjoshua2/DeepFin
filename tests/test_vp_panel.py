"""VP's Stockfish panel: the registered consequence of every pair of readings (made-up scores through VN's estimator), an arm
that ended early, the cells and the pilot, the fork's nets read from the sealed VO run, and the pooled reading of H. No game is
played; cell files are synthetic."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from scripts import vk_panel, vo_checks, vp_checks
from scripts import vp_panel as op
from scripts import vp_values as v
from scripts.tied_prepare import sha, write
from tests.test_vn_panel import CYCLES
from tests.test_vo_panel import _slight

FORK, S = 447, 10**9
RUNGS = {"100": "n768", "256": "n1024"}
PACE = {"A": 381, "B": 381, "H": 641}
BA, HA = ("B", "A"), ("H", "A")


def _start_record() -> dict:
    """A VP start record as the claim writes it, reduced to what the panel and the table check read."""
    table = vp_checks.roster()
    line = {"source": "F", "base": FORK, "history_lost_ns": [], "history_unrecorded": [], "history_ns": []}
    return {"origin": FORK, "lines": list(table), "table": table, "n": {k: x["n"] for k, x in table.items()},
            "bases": dict.fromkeys(table, FORK), "source": dict.fromkeys(table, "F"), "syzygy": "/tb/a:/tb/b", "revision": "d" * 40,
            "lr": {k: vo_checks.rate(x) for k, x in table.items()}, "run_collect": dict(v.RUN_COLLECT),
            "disk_floor": v.DISK_FLOOR_GIB * 2**30, "skip_resume_files": True,
            "parent": {"origin": FORK, "run": "/vo", "end_sha256": "e", "revision": "c" * 40, "lines": {k: dict(line) for k in table}}}


def _end(sealed: dict[str, int] | None = None, rejected: tuple[str, ...] = (), pace: dict[str, int] | None = None) -> dict:
    """An end record. ``sealed``: how many generations an arm that ended early sealed; ``rejected``: it ended on a rejection."""
    n = {"A": v.N, "B": v.N, "H": v.N_H, **(sealed or {})}
    cost = {**PACE, **(pace or {})}

    def job(line: str, g: int, code: int = 0) -> dict:
        return {"name": f"{line}-{g}_a00_0", "code": code, "ns": cost[line] * S, "recovered": None, "interrupted": None}

    return {"stopped": {x: FORK + k + (x in rejected) for x, k in (sealed or {}).items()},
            "rejected": {x: {"generation": FORK + n[x] + 1, "stage": "train", "reason": "r", "invalid": "i"} for x in rejected},
            "jobs": [job(x, FORK + k) for x in n for k in range(1, n[x] + 1)] + [job(x, FORK + n[x] + 1, 12) for x in rejected],
            "generations": {x: [{"generation": FORK + k} for k in range(1, n[x] + 1)] for x in n}, "host_losses": []}


def _seal(tmp: Path, end: dict, si: dict | None = None) -> str:
    tmp.mkdir(parents=True, exist_ok=True)
    for name, data in (("start.json", si or _start_record()), ("end.json", end)):
        (tmp / name).unlink(missing_ok=True)
        write(tmp / name, data)
    return sha(tmp / "end.json")


def _started(tmp: Path, end: dict | None = None, rungs: dict | None = None) -> dict:
    return op._start(tmp, rungs or RUNGS, _seal(tmp, end or _end()))


# ── The consequence ────────────────────────────────────────────────────────

WORDS = {"gain": "CLEAR GAIN", "harm": "HARM", "none": "NO CLEAR GAIN", "unread": "UNREAD"}


def _arm(word: str, point: float = 0.0, at_100: str = "none") -> dict:
    return {"verdict": WORDS[word], "256": {"point": point, "se": 8.0}, "reported_100": WORDS[at_100]}


@pytest.mark.parametrize(("b", "h", "line", "basis", "on_top", "owner"), [
    # H only on a CLEAR GAIN: its point alone takes nothing and asks the owner
    (("none", -1), ("none", 9), "A", "no arm ahead", [], ["H"]),
    (("harm", -40), ("none", 9), "A", "no arm ahead", [], ["H"]),
    (("none", 5), ("none", 9), "B", "point estimate", [], ["H"]),
    # a CLEAR GAIN goes before a preference, whichever point is higher
    (("none", 5), ("gain", 30), "H", "clear gain", ["B"], []),
    (("none", 35), ("gain", 30), "H", "clear gain", ["B"], []),
    # with two, B leads and H is the owner's question, whichever point is higher
    (("gain", 40), ("gain", 30), "B", "clear gain", [], ["H"]),
    (("gain", 30), ("gain", 40), "B", "clear gain", [], ["H"]),
    (("gain", 30), ("none", 9), "B", "clear gain", [], ["H"]),
    (("gain", 30), ("harm", -40), "B", "clear gain", [], []),
    (("none", 5), ("none", -5), "B", "point estimate", [], []),
    (("none", 0), ("none", 0), "A", "no arm ahead", [], []),  # above zero, not at it
    (("none", -1), ("gain", 30), "H", "clear gain", [], []),
    (("harm", -40), ("harm", -40), "A", "no arm ahead", [], []),
    (("unread", 50), ("unread", 50), "A", "no arm ahead", [], []),
    (("unread", 50), ("gain", 30), "H", "clear gain", [], []),
    # HARM at 100 stops an arm; UNREAD there does not
    (("gain", 40, "harm"), ("none", -5), "A", "harm at 100 simulations", [], []),
    (("none", 5, "harm"), ("none", -5), "A", "harm at 100 simulations", [], []),
    (("none", 5, "unread"), ("none", -5), "B", "point estimate", [], []),
    (("gain", 40, "harm"), ("gain", 30), "H", "clear gain", [], []),
    (("none", 5, "harm"), ("gain", 30), "H", "clear gain", [], []),
    (("gain", 30), ("gain", 40, "harm"), "B", "clear gain", [], []),
    (("none", -1), ("none", 9, "harm"), "A", "no arm ahead", [], []),  # nor is that the owner's question
    (("none", -1), ("none", 9, "unread"), "A", "no arm ahead", [], ["H"])])
def test_the_next_main_line(b, h, line, basis, on_top, owner):
    arms = {"B": _arm(*b), "H": _arm(*h)}
    assert op.next_main_line(arms) == (line, basis, on_top)
    assert op.owner_decides(arms) == owner


def test_an_arm_that_ended_early_is_never_the_next_main_line():
    arms = {"B": _arm("gain", 40), "H": _arm("gain", 30)}
    assert op.next_main_line(arms, {"B": 480}) == ("H", "clear gain", [])
    assert op.next_main_line(arms, {"H": 470}) == ("B", "clear gain", [])
    assert op.owner_decides(arms, {"H": 470}) == op.owner_decides(arms, {"B": 480}) == []
    assert op.next_main_line(arms, {"B": 480, "H": 470}) == ("A", "the arm ahead ended early", [])
    assert op.owner_decides({"B": _arm("none", -1), "H": _arm("none", 9)}, {"H": 470}) == []


# ── From the seals to the decision, over made-up scores ────────────────────


def _decide(monkeypatch, tmp: Path, cycles: dict[str, Any], end: dict | None = None, skip: tuple[str, ...] = ()) -> dict:
    monkeypatch.setitem(CYCLES, "slight", _slight())
    monkeypatch.setitem(CYCLES, "out", [1.0])  # outside the validity band
    seal = _seal(tmp, end or _end())
    monkeypatch.setattr(op, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        cycle = cycles.get(row["line"], "base")
        cyc = CYCLES[cycle[row["sims"]] if isinstance(cycle, dict) else cycle]
        lo = 100 * row["chunk"]
        return {i: cyc[i % len(cyc)] for i in range(lo, lo + 100)}, {}

    monkeypatch.setattr(op, "_audit", audit)
    out = tmp / "fixed"
    for r in op.plan(op._start(tmp, RUNGS, seal), RUNGS):
        if r["label"] not in skip:
            (out / "cells" / r["label"]).mkdir(parents=True, exist_ok=True)
            (out / "cells" / r["label"] / "DONE").write_text("{}")
    return op.decide(tmp, tmp, out, RUNGS, seal)


@pytest.mark.parametrize(("cycles", "words", "line", "owner"), [
    ({}, ("NO CLEAR GAIN", "NO CLEAR GAIN"), "A", []),
    ({"B": "gain"}, ("CLEAR GAIN", "NO CLEAR GAIN"), "B", []),
    ({"H": "gain"}, ("NO CLEAR GAIN", "CLEAR GAIN"), "H", []),
    ({"B": "gain", "H": "gain"}, ("CLEAR GAIN", "CLEAR GAIN"), "B", ["H"]),
    ({"H": {256: "slight", 100: "base"}}, ("NO CLEAR GAIN", "NO CLEAR GAIN"), "A", ["H"]),
    ({"B": {256: "slight", 100: "base"}}, ("NO CLEAR GAIN", "NO CLEAR GAIN"), "B", []),
    ({"B": {256: "slight", 100: "out"}}, ("NO CLEAR GAIN", "NO CLEAR GAIN"), "B", []),
    ({"B": {256: "gain", 100: "harm"}}, ("CLEAR GAIN", "NO CLEAR GAIN"), "A", []),
    ({"B": "harm", "H": "gain"}, ("HARM", "CLEAR GAIN"), "H", []),
    ({"B": "out", "H": "harm"}, ("UNREAD", "HARM"), "A", [])])
def test_the_decision_file_from_scores(monkeypatch, tmp_path, cycles, words, line, owner):
    data = _decide(monkeypatch, tmp_path, cycles)
    assert (data["arms"]["B"]["verdict"], data["arms"]["H"]["verdict"]) == words
    assert (data["next_main_line"], data["owner_decides"], data["ended_arms"]) == (line, owner, {})
    b, h = data["arms"]["B"], data["arms"]["H"]
    assert (b["control"], b["generations"]) == ("A", {"B": [492, 493, 494, 495], "A": [492, 493, 494, 495]})
    assert h["generations"]["H"][-1] == h["matched"]["arm_g"] <= FORK + v.N_H
    assert b["256"].get("bound") == (vk_panel.bound(b["256"]["se"]) if b["256"]["readable"] else None)
    assert data["rule"]["min_sealed"] == {"B": 24, "H": 15}
    assert data["openings"] == list(v.BOOK)
    assert json.loads(json.dumps(data)) is not None


def test_the_progress_reading_is_as_last_four_against_the_forks(monkeypatch, tmp_path):
    data = _decide(monkeypatch, tmp_path / "a", {"F": "harm"})
    progress = data["reported"]["progress"]
    assert progress["generations"] == {"A": [492, 493, 494, 495], "F": [444, 445, 446, 447]}
    assert (progress["control"], progress["verdict"]) == ("F", "CLEAR GAIN")
    assert data["next_main_line"] == "A"
    lost = _decide(monkeypatch, tmp_path / "b", {"B": "gain"}, skip=("n1024_F-445_s256_c2",))  # it costs this reading alone
    assert (lost["reported"]["progress"]["verdict"], lost["next_main_line"], lost["unread_arms"]) == ("UNREAD", "B", [])


def test_a_lost_cell_of_an_arm_leaves_it_unread(monkeypatch, tmp_path):
    data = _decide(monkeypatch, tmp_path, {"B": "gain"}, skip=("n1024_B-492_s256_c0",))
    assert (data["arms"]["B"]["verdict"], data["unread_arms"], data["next_main_line"]) == ("UNREAD", ["B"], "A")
    assert data["arms"]["B"]["missing"] == ["n1024_B-492_s256_c0"]


@pytest.mark.parametrize(("sealed", "rejected", "read"), [
    ({"B": 24}, ("B",), True), ({"B": 23}, ("B",), False), ({"B": 25}, (), True), ({"B": 24}, (), False),
    ({"H": 15}, ("H",), True), ({"H": 14}, ("H",), False), ({"H": 16}, (), True), ({"H": 15}, (), False), ({"B": 0}, ("B",), False),
    ({"B": 1}, (), False), ({"B": 48}, (), True)])  # stopped by its last generation: still an arm that ended early
def test_an_arm_that_ended_early_is_read_only_with_the_registered_generations(monkeypatch, tmp_path, sealed, rejected, read):
    """Its last four before the generation that ended it, at equal time against A. That one is in no cell and in no total,
    whether it was rejected (never sealed) or set off a stop (sealed)."""
    (arm, k), = sealed.items()
    k -= not rejected
    data = _decide(monkeypatch, tmp_path, {arm: "gain"}, end=_end(sealed, rejected))
    got = data["arms"][arm]
    assert data["next_main_line"] == "A"  # never this arm, whatever it reads
    assert data["ended_arms"][arm]["sealed_before"] == k
    assert (data["ended_arms"][arm]["rejected"] is not None) is bool(rejected)
    if read:
        assert (got["verdict"], data["basis"], data["unread_arms"]) == ("CLEAR GAIN", "the arm ahead ended early", [])
        assert got["generations"][arm] == [FORK + k - 3 + j for j in range(4)]
        assert got["matched"]["arm_total_ns"] == k * PACE[arm] * S
        assert abs(got["matched"]["gap"]) < 0.05
        assert got["matched"]["control_g"] < 495  # A is cut back to the arm's time
    else:
        assert (got["verdict"], data["unread_arms"]) == ("UNREAD", [arm])
        assert "not a loss" in got["unread"][0]
    assert not list((tmp_path / "fixed/cells").glob(f"*_{arm}-{FORK + k + 1}_*"))
    assert (data["reported"]["pooled_h"] is None) is (arm == "H" and not read)


def test_seals_that_disagree_with_the_run_are_refused(tmp_path):
    good = _end()
    for name, end, message in (
            ("a", {**good, "stopped": {"A": 460}}, "stopped lines"), ("b", {**good, "stopped": {"X": 460}}, "stopped lines"),
            ("c", {**good, "stopped": {"B": 460}}, "sealed generations"),
            ("d", {**good, "generations": {**good["generations"], "H": good["generations"]["H"][:-1]}}, "sealed generations"),
            ("e", {**_end({"B": 30}, ("B",)), "rejected": {}}, "sealed generations")):
        with pytest.raises(ValueError, match=message):
            _started(tmp_path / name, end)
    with pytest.raises(ValueError, match="end seal"):
        op._start(tmp_path / "a", RUNGS, "0" * 64)
    with pytest.raises(ValueError, match="rungs or stopped run"):  # the old ladder's rung at 100
        _started(tmp_path / "f", rungs={"100": "e2500", "256": "n1024"})
    seal = _seal(tmp_path / "g", good, {**_start_record(), "disk_floor": 1})
    with pytest.raises(ValueError, match="tablebases or lines"):
        op._start(tmp_path / "g", RUNGS, seal)


# ── Cells, pilot, opponent, openings ───────────────────────────────────────


def test_the_plan_is_128_cells_when_a_is_read_at_its_last_four(tmp_path):
    start = _started(tmp_path, _end(pace={"H": 630}))
    rows = op.plan(start, RUNGS)
    assert len(rows) == len({r["label"] for r in rows}) == 128
    assert {(r["line"], r["generation"]) for r in rows} == {
        *((x, g) for x in "AB" for g in range(492, 496)), *(("H", g) for g in range(473, 477)), *(("F", g) for g in range(444, 448))}
    assert {r["chunk"] for r in rows} == set(range(16))
    assert {(r["sims"], r["rung"]) for r in rows} == {(100, "n768"), (256, "n1024")}
    cut = op.plan(_started(tmp_path / "x", _end(pace={"H": 580})), RUNGS)  # H fast: A is read at a second four
    assert len(cut) == 160
    assert {r["generation"] for r in cut if r["line"] == "F"} == {444, 445, 446, 447}


def test_the_match_at_the_undisturbed_pace_is_shown_beside_the_registered_one(tmp_path):
    """One slow generation of B (a pause inside it): the registered match charges it; the one beside it charges the median."""
    plain = _started(tmp_path / "a")["matched"]
    assert all(m["if_undisturbed"] == {k: m[k] for k in m["if_undisturbed"]} for m in plain.values())
    end = _end()
    for j in end["jobs"]:
        if j["name"].startswith("B-460"):
            j["ns"] += 3000 * S
    m = _started(tmp_path / "b", end)["matched"][BA]
    assert (m["arm_g"], m["control_g"], m["if_undisturbed"]["arm_g"], m["if_undisturbed"]["control_g"]) == (487, 495, 495, 495)
    assert m["if_undisturbed"]["arm_total_ns"] == v.N * PACE["B"] * S


def test_the_pilot_starts_at_the_registered_rungs_on_its_own_chunks(tmp_path, monkeypatch):
    start = _started(tmp_path, _end({"H": 20}, ("H",)))
    late = _started(tmp_path / "late", {**(end := _end()), "jobs": [
        {**j, "code": None, "ns": None, "recovered": "start unknown"} if j["name"].startswith("H-450") else j for j in end["jobs"]]})
    assert late["matched"][HA]["cause"] is not None  # its time is unknown, so it is UNREAD already
    assert {r["line"] for r in op.pilot_rows(late, "100", "n768")} == {"A", "B"}
    assert [r["label"] for r in op.pilot_rows(start, "100", "n768")] == [
        f"pilot_n768_{x}_s100_c{c}" for c in (16, 17) for x in ("A-495", "B-495", "H-467")]  # H's last sealed net
    few = _started(tmp_path / "few", _end({"H": 14}, ("H",)))
    assert {r["line"] for r in op.pilot_rows(few, "100", "n768")} == {"A", "B"}
    assert op.LADDER["100"] == op.LADDER["256"] == ["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"]
    score: dict[tuple, float] = {("100", "n768"): 0.75, ("100", "n1024"): 0.6, ("256", "n1024"): 0.5}
    monkeypatch.setattr(op, "_audit", lambda *a, **kw: ({0: score[str(a[4]["sims"]), a[4]["rung"]]}, {}))
    seal = _seal(tmp_path / "p", _end())
    out = tmp_path / "p/fixed"

    def played(s: str, rung: str) -> None:
        for r in op.pilot_rows(op._start(tmp_path / "p", RUNGS, seal), s, rung):
            (out / "pilot" / r["label"]).mkdir(parents=True)
            (out / "pilot" / r["label"] / "DONE").write_text("{}")

    def step(s: str) -> dict:
        return {k: x for k, x in op.pilot(tmp_path / "p", tmp_path, out, seal)[s].items() if k != "scores"}

    assert (step("100"), step("256")) == ({"next": "n768"}, {"next": "n1024"})
    played("100", "n768")
    assert step("100") == {"next": "n1024"}  # too strong for it: a stronger opponent, one rung up
    played("100", "n1024")
    played("256", "n1024")
    assert (step("100")["chosen"], step("256")["chosen"]) == ("n1024", "n1024")


def test_every_cell_plays_the_new_book_with_the_corrected_search(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "_inputs", lambda run, bank, start, row: (Path("/net.pt"), "n" * 64, Path("/m"), "t"))
    start = _started(tmp_path)
    for label in ("n768_A-492_s100_c0", "n1024_F-444_s256_c1", "pilot_n1024_H-476_s256_c17"):
        argv = op.argv(tmp_path, Path("/bank"), tmp_path / "fixed", start, op.find(start, label))
        said = dict(zip(argv[::2], argv[1::2], strict=False))
        assert (said["--openings"], said["--openings-sha256"]) == (f"/bank/{v.BOOK[0]}", v.BOOK[1])
        assert said["--gumbel"].endswith("q_spread_floor=2.0")
        assert "topk=16" in said["--gumbel"]
        assert said["--lc0-nodes"] == label.split("n", 1)[1].split("_")[0] if not label.startswith("pilot") else "1024"
        assert "UCI_LimitStrength=false" in argv
        assert said["--pgn-event"] == "scratch-vp-fixed"
        assert said["--pair-offset"] == str(100 * int(label.rsplit("c", 1)[1]))
    with pytest.raises(ValueError, match="must be named fixed"):
        op.argv(tmp_path, Path("/bank"), tmp_path / "stock", start, op.find(start, "n768_A-492_s100_c0"))
    with pytest.raises(ValueError, match="unplanned cell"):
        op.find(start, "n768_F-443_s100_c0")


def test_another_runs_cells_keep_their_book():
    assert op.tm.book_of({"label": "x"}) == (op.tm.BOOK, op.tm.BOOK_SHA) != v.BOOK
    assert op.tm.book_of(op._cell({"label": "x"})) == v.BOOK


def test_the_books_digest_is_checked_before_a_cell_is_built(tmp_path, monkeypatch):
    held = {op.tm.SF: op.tm.SF_SHA, op.tm.REF: op.tm.REF_SHA, op.tm.BOOK: op.tm.BOOK_SHA, v.BOOK[0]: v.BOOK[1]}
    monkeypatch.setattr(op.tm, "_sha", lambda p: held[str(p.relative_to(tmp_path))])
    monkeypatch.setattr(vk_panel, "_source", lambda run, start, row: ("net", "d", "m", "t"))
    assert vk_panel._inputs(tmp_path, tmp_path, {}, op._cell({})) == ("net", "d", "m", "t")
    held[v.BOOK[0]] = "0" * 64
    with pytest.raises(ValueError, match="opponent, book or reference digest"):
        vk_panel._inputs(tmp_path, tmp_path, {}, op._cell({}))
    assert vk_panel._inputs(tmp_path, tmp_path, {}, {}) == ("net", "d", "m", "t")  # another run's cell does not read it


def test_the_forks_nets_are_read_from_the_sealed_vo_run(tmp_path, monkeypatch):
    """Their producer is VO's revision and their files VO's, bound by the end seal this run's start record holds; the match
    itself is this run's: its PyTorch build comes from A's first generation."""
    vo, run = tmp_path / "VO", tmp_path / "VP"
    gen = vo / "F/loop/gen_0445"
    write_ = lambda p, d: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(d)))  # noqa: E731
    write_(gen / "train/manifest.json", {"x": 1})
    write_(gen / "phase.json", {"train_sha": sha(gen / "train/manifest.json")})
    write_(vo / "start.json", {"bases": {"F": 399}})
    write_(vo / "end.json", {"generations": {"F": [{"generation": 445, "seal": sha(gen / "phase.json")}]}})
    write_(run / "A/loop/gen_0448/train/manifest.json", {"runtime": {"torch": "own"}})
    seen: list = []
    monkeypatch.setattr(vk_panel, "_inputs", lambda r, bank, start, row: seen.append((r, start)) or (
        Path("/net"), "d", gen / "train/manifest.json", "vos"))
    start = _start_record()
    start["parent"].update(run=str(vo), end_sha256=sha(vo / "end.json"))
    row = {"line": "F", "generation": 445}
    assert op._inputs(run, tmp_path, start, row) == (Path("/net"), "d", gen / "train/manifest.json", "own")
    assert seen == [(vo, {"revision": "c" * 40, "base": 399})]
    own = op._inputs(run, tmp_path, start, {"line": "H", "generation": 470})
    assert (own[3], seen[-1][0], seen[-1][1]["base"], seen[-1][1]["revision"]) == ("vos", run, FORK, "d" * 40)
    good = json.loads((gen / "phase.json").read_text())
    for bad in ({"train_sha": "0"}, {**good, "line": "M"}):  # another manifest; another receipt over the same one
        write_(gen / "phase.json", bad)
        with pytest.raises(ValueError, match="parent generation seal"):
            op._inputs(run, tmp_path, start, row)
    start["parent"]["end_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parent end seal"):
        op._inputs(run, tmp_path, start, row)


# ── H, pooled with VN's ────────────────────────────────────────────────────


def test_h_is_pooled_by_inverse_variance_with_the_allowance_in_each():
    out = op.pooled_h(_arm("none", 5.0))
    assert out is not None
    v1, v2 = v.VN_H["se"] ** 2 + 50, 8.0**2 + 50
    point = (v.VN_H["point"] / v1 + 5.0 / v2) / (1 / v1 + 1 / v2)
    half = 1.96 / math.sqrt(1 / v1 + 1 / v2)
    assert out["point"] == pytest.approx(point)
    assert out["interval"] == pytest.approx([point - half, point + half])
    assert half == pytest.approx(14.8, abs=0.05)  # the record's figure
    assert out["decides"] == "nothing"
    assert op.pooled_h(_arm("unread")) is None


def test_the_command_reads_checks_and_recounts(monkeypatch, tmp_path, capsys):
    seal = _seal(tmp_path, _end())
    base = ["--run", str(tmp_path), "--bank", str(tmp_path), "--out", str(tmp_path / "fixed"), "--end-sha256", seal]

    def run(*action: str) -> int:
        monkeypatch.setattr("sys.argv", ["vp_panel.py", action[0], *base, *action[1:]])
        return op.main()

    assert run("times") == 0  # with this run's own start rungs, which VN's ladder has not at 100
    assert set(json.loads(capsys.readouterr().out)) == {"B-A", "H-A"}
    base[-1] = _seal(tmp_path, _end({"H": 14}, ("H",)))
    assert run("times") == 0  # an arm with too few generations is UNREAD and holds nothing up
    assert set(json.loads(capsys.readouterr().out)) == {"B-A"}
    base[-1] = _seal(tmp_path, _end())
    _decide(monkeypatch, tmp_path, {"H": {256: "slight", 100: "base"}})
    tail = ("--rungs", json.dumps(RUNGS), "--decision-out", str(tmp_path / "decision.json"))
    assert run("decide", *tail) == 0
    assert json.loads((tmp_path / "decision.json").read_text())["owner_decides"] == ["H"]
    assert run("check", *tail) == 0
    data = json.loads((tmp_path / "decision.json").read_text())
    (tmp_path / "decision.json").write_text(json.dumps({**data, "next_main_line": "H"}))
    with pytest.raises(ValueError, match="does not recount"):
        run("check", *tail)
