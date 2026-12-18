"""VK's Stockfish panel: the 128 registered cells, the held-out pilot rule over four scores, the estimator with the
snapshot term, the verdict words, each UNREAD cause, the choice between two clear gains, and a decision that is
written whole or not at all. No match is run; cell files are synthetic."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from scripts import vk_panel as kp
from scripts import vm_panel as vp

B = 351
START = {"base": B, "stopped": {}}
RUNGS = {"100": "e2350", "256": "n768"}
LINES = ("M", "A", "U", "S")
EQUAL = {line: {"job_ns": 1000, "generations": 24, "lost_ns": 0} for line in LINES}


# ── Plan ───────────────────────────────────────────────────────────────────


def test_panel_is_128_cells_of_the_last_four_generations_of_every_line():
    rows = kp.plan(START, RUNGS)
    assert len(rows) == 128
    assert len({r["label"] for r in rows}) == 128
    for line in LINES:
        mine = [r for r in rows if r["line"] == line]
        assert len(mine) == 32
        assert {r["generation"] for r in mine} == {B + 21, B + 22, B + 23, B + 24}
        assert {(r["sims"], r["chunk"]) for r in mine} == {(s, c) for s in (100, 256) for c in range(16)}
    for r in rows:  # block j pairs generation B+21+j of every line on VM's block-j chunks
        j = next(i for i, b in enumerate(kp.tm.BLOCKS) if r["chunk"] in b)
        assert r["generation"] == B + 21 + j
        assert r["rung"] == RUNGS[str(r["sims"])]
    # Within a chunk and depth the four lines are adjacent, M first: the fixed play order.
    assert [r["line"] for r in rows[:8]] == ["M", "A", "U", "S", "M", "A", "U", "S"]
    assert rows[0]["label"] == "e2350_M-372_s100_c0"
    # The same chunks at the same depths in the same blocks as VM's panel.
    vm_rows = vp.plan({"base": 255}, RUNGS)
    vm_block = {(r["sims"], r["chunk"]): r["generation"] - (255 + vp.N - 3) for r in vm_rows if r["line"] == "V"}
    assert {(r["sims"], r["chunk"]): r["generation"] - (B + 21) for r in rows if r["line"] == "M"} == vm_block


def test_cells_are_vms_match_arguments(monkeypatch, tmp_path):
    """The same match script arguments as a VM panel cell of the same model, chunk, depth and rung."""
    model = (tmp_path / "model_avg.pt", "ab" * 32, tmp_path / "manifest.json", "2.10.0")
    monkeypatch.setattr(kp, "_inputs", lambda run, bank, start, row: model)
    monkeypatch.setattr(vp, "_inputs", lambda run, bank, start, row: model)
    start = {**START, "syzygy": "/tb/a:/tb/b"}
    ours = kp.argv(tmp_path, tmp_path / "bank", tmp_path / "out", start, kp.plan(START, RUNGS)[5])
    theirs = vp.argv(tmp_path, tmp_path / "bank", tmp_path / "out", start, vp.plan({"base": 255}, RUNGS)[2])

    def options(argv: list[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for flag, value in zip(argv[::2], argv[1::2], strict=True):
            out.setdefault(flag, []).append(value)
        return out

    a, b = options(ours), options(theirs)
    assert (a["--pair-offset"], a["--sims"]) == (b["--pair-offset"], b["--sims"]) == (["100"], ["100"])
    differing = {k for k in a if a[k] != b[k]}
    assert differing == {"--out-dir", "--label", "--pgn-event"}
    assert a["--label"] == ["e2350_A-372_s100_c1"]
    assert a["--pgn-event"] == ["scratch-vk"]


def test_pilot_is_held_out_from_every_earlier_pilot_and_the_panel():
    rows = kp.pilot_rows(START, "256", "n768")
    assert len(rows) == 8
    assert {r["chunk"] for r in rows} == {20, 21}
    assert {(r["line"], r["generation"]) for r in rows} == {(line, B + 24) for line in LINES}
    assert not {r["label"] for r in rows} & {r["label"] for r in kp.plan(START, RUNGS)}
    assert not set(kp.PILOT_CHUNKS) & {*range(16), *vp.PILOT_CHUNKS, 18, 19}  # the panel, VM's pilot, VM2's pilot
    assert max(kp.PILOT_CHUNKS) < 24  # the book holds 2,400 openings: chunks 0-23


def test_a_stopped_arm_has_no_cells():
    start = {"base": B, "stopped": {"S": 360}}
    rows = kp.plan(start, RUNGS)
    assert len(rows) == 96
    assert {r["line"] for r in rows} == {"M", "A", "U"}
    assert {r["line"] for r in kp.pilot_rows(start, "100", "e2350")} == {"M", "A", "U"}


def _scores(m: float, a: float, u: float, s: float) -> dict[str, float]:
    return {"M": m, "A": a, "U": u, "S": s}


@pytest.mark.parametrize(("tried", "expected"), [
    ({"n768": _scores(0.5, 0.4, 0.6, 0.7)}, {"chosen": "n768", "status": "in band"}),
    ({"n768": _scores(0.5, 0.5, 0.5, 0.71)}, {"next": "n1024"}),  # any score above 0.70, none below 0.30: stronger
    ({"n768": _scores(0.85, 0.8, 0.9, 0.75)}, {"next": "n1024"}),
    ({"n768": _scores(0.29, 0.5, 0.5, 0.5)}, {"next": "n512"}),  # any below 0.30, none above 0.70: weaker
    ({"n768": _scores(0.85, 0.8, 0.9, 0.75), "n1024": _scores(0.72, 0.6, 0.6, 0.6)}, {"next": "n1536"}),
    ({"n768": _scores(0.85, 0.8, 0.9, 0.75), "n1024": _scores(0.65, 0.5, 0.6, 0.55)},
     {"chosen": "n1024", "status": "in band"}),
    # One score above and one below: no rung fixes it, the nearest-to-0.5 fallback, and the panel's bands decide.
    ({"n768": _scores(0.75, 0.5, 0.5, 0.25)}, {"chosen": "n768", "status": "nearest 0.5 after the pilot limit"}),
    ({"n768": _scores(0.9, 0.9, 0.9, 0.9), "n1024": _scores(0.85, 0.85, 0.85, 0.85),
      "n1536": _scores(0.8, 0.8, 0.8, 0.8), "n2048": _scores(0.76, 0.72, 0.74, 0.78)},
     {"chosen": "n2048", "status": "nearest 0.5 after the pilot limit"}),
    # Stepping back onto a rung already tried: the tried rung with the mean nearest 0.5.
    ({"n768": _scores(0.72, 0.6, 0.6, 0.6), "n1024": _scores(0.28, 0.45, 0.45, 0.45)},
     {"chosen": "n1024", "status": "nearest 0.5 after the pilot limit"}),
])
def test_pilot_rule_over_four_scores(tried, expected):
    assert kp.next_rung("256", tried) == expected


def test_pilot_must_start_at_vms_start_rung():
    with pytest.raises(ValueError, match="pilot order"):
        kp.next_rung("100", {"e2200": _scores(0.5, 0.5, 0.5, 0.5)})
    assert kp.next_rung("100", {"e2350": _scores(0.5, 0.5, 0.5, 0.5)})["chosen"] == vp.START_RUNG["100"]


# ── Estimator, bound, words ────────────────────────────────────────────────


def test_bound_adds_the_snapshot_term():
    assert kp.SNAPSHOT_VARIANCE == 50.0
    assert kp.bound(0.0) == pytest.approx(1.96 * math.sqrt(50))
    assert kp.bound(8.0) == pytest.approx(1.96 * math.sqrt(64 + 50))
    assert 20.5 < kp.bound(8.0) < 21.5  # the plan's "about +-21" at the panel's usual standard error


@pytest.mark.parametrize(("depth", "word"), [
    ({"readable": False}, "UNREAD"),
    ({"readable": True, "diff": 30.0, "se": 8.0}, "CLEAR GAIN"),
    ({"readable": True, "diff": -30.0, "se": 8.0}, "HARM"),
    ({"readable": True, "diff": 5.0, "se": 8.0}, "NO CLEAR GAIN"),
    # Outside the plain interval (1.96 x 5 = 9.8) but inside the bound (1.96 x sqrt(75) = 16.97): not a gain.
    ({"readable": True, "diff": 15.0, "se": 5.0}, "NO CLEAR GAIN"),
    ({"readable": True, "diff": -15.0, "se": 5.0}, "NO CLEAR GAIN"),
    ({"readable": True, "diff": 17.0, "se": 5.0}, "CLEAR GAIN"),
    ({"readable": True, "diff": -17.0, "se": 5.0}, "HARM"),
])
def test_verdict_words(depth, word):
    assert kp.word(depth) == word


M_CYCLE = [0.5, 0.0, 0.5, 1.0]  # mean 0.5
CYCLES = {
    "gain": [0.5, 1.0, 0.5, 1.0],  # mean 0.75
    "big": [1.0, 1.0, 0.5, 1.0],  # mean 0.875: outside the line band 0.25-0.75
    "more": [0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5],  # mean 0.6875
    "harm": [0.5, 0.0, 0.5, 0.0],  # mean 0.25
    "same": [0.0, 0.5, 1.0, 0.5],  # mean 0.5
}


def _panel(arms: dict[str, list[float]]) -> dict:
    """Every panel opening id at both depths; each line's pair scores cycle through its list."""
    cycles = {"M": M_CYCLE, **arms}
    return {(s, line): {i: cyc[i % len(cyc)] for i in range(1600)} for s in kp.tm.DEPTHS for line, cyc in cycles.items()}


@pytest.mark.parametrize(("cycle", "word"), [("gain", "CLEAR GAIN"), ("harm", "HARM"), ("same", "NO CLEAR GAIN")])
def test_arm_verdict_is_arm_minus_m_at_256(cycle, word):
    out = kp.arm_verdict("A", _panel({"A": CYCLES[cycle]}), RUNGS, EQUAL)
    assert out["verdict"] == word
    assert out["reported_100"] == word
    assert out["unread"] == []
    d = out["256"]
    tied = kp.tm._readout(_panel({"T": CYCLES[cycle]}), RUNGS, ("T", "M"))["depths"]["256"]
    assert (d["point"], d["se"]) == (tied["diff"], tied["se"])  # tied_matches' estimator, pooled over four blocks
    assert d["bound"] == pytest.approx(1.96 * math.sqrt(d["se"] ** 2 + 50))
    assert d["interval"] == pytest.approx([d["point"] - d["bound"], d["point"] + d["bound"]])
    assert d["plain_interval"] == pytest.approx([d["point"] - 1.96 * d["se"], d["point"] + 1.96 * d["se"]])
    assert "word" not in out["readout"]  # no second verdict word in the file
    if cycle == "gain":
        assert d["point"] == pytest.approx(400 * math.log10(3))


def test_256_decides_and_100_is_only_reported():
    panel = _panel({"S": CYCLES["gain"]})
    panel[100, "S"] = dict(panel[100, "M"])  # no difference at 100 simulations
    out = kp.arm_verdict("S", panel, RUNGS, EQUAL)
    assert (out["verdict"], out["reported_100"]) == ("CLEAR GAIN", "NO CLEAR GAIN")
    panel = _panel({"S": CYCLES["same"]})
    panel[100, "S"] = {i: CYCLES["gain"][i % 4] for i in range(1600)}
    out = kp.arm_verdict("S", panel, RUNGS, EQUAL)
    assert (out["verdict"], out["reported_100"]) == ("NO CLEAR GAIN", "CLEAR GAIN")


def test_two_clear_gains_name_the_larger_point_as_the_next_main_line():
    panel = _panel({"A": CYCLES["more"], "U": CYCLES["gain"], "S": CYCLES["same"]})
    arms = {arm: kp.arm_verdict(arm, panel, RUNGS, EQUAL) for arm in kp.ARMS}
    assert [arms[a]["verdict"] for a in ("A", "U", "S")] == ["CLEAR GAIN", "CLEAR GAIN", "NO CLEAR GAIN"]
    assert arms["U"]["256"]["point"] > arms["A"]["256"]["point"] > 0
    data = kp.decision(arms, {}, EQUAL)
    assert data["next_main_line"] == "U"
    assert data["unread_arms"] == []
    # Both auxiliary targets gained, each on its own: the decision says wave 2 adds the pair.
    assert (data["clear_gains"], data["wave_2_adds_pair"]) == (["A", "U"], True)
    one = kp.decision({**arms, "U": arms["S"]}, {}, EQUAL)
    assert (one["clear_gains"], one["wave_2_adds_pair"], one["next_main_line"]) == (["A"], False, "A")
    other = kp.decision({"A": arms["S"], "U": arms["U"], "S": arms["A"]}, {}, EQUAL)  # U and S gain: not the pair
    assert (other["clear_gains"], other["wave_2_adds_pair"]) == (["U", "S"], False)
    swapped = {"A": arms["U"], "U": arms["A"], "S": arms["S"]}
    assert kp.next_main_line(swapped) == "A"
    assert kp.next_main_line(dict.fromkeys(kp.ARMS, arms["S"])) == "M"  # no clear gain: the lever stays off
    harm = kp.arm_verdict("S", _panel({"S": CYCLES["harm"]}), RUNGS, EQUAL)
    assert kp.next_main_line({"A": arms["S"], "U": arms["S"], "S": harm}) == "M"


# ── UNREAD ─────────────────────────────────────────────────────────────────


def test_unread_when_a_validity_band_is_violated():
    out = kp.arm_verdict("A", _panel({"A": CYCLES["big"]}), RUNGS, EQUAL)  # the arm's mean score is 0.875
    assert out["verdict"] == "UNREAD"
    assert out["unread"] == ["validity band at 256 simulations"]
    assert out["256"] == {"readable": False}
    # The block band alone: one block scores 0.95 while the arm's mean over the panel stays inside 0.25-0.75.
    panel = _panel({"A": CYCLES["same"]})
    for c in kp.tm.BLOCKS[0]:
        for i in range(100 * c, 100 * (c + 1)):
            panel[256, "A"][i] = 0.0 if i % 20 == 0 else 1.0
    assert sum(panel[256, "A"].values()) / 1600 == pytest.approx(0.6125)
    out = kp.arm_verdict("A", panel, RUNGS, EQUAL)
    assert (out["verdict"], out["reported_100"]) == ("UNREAD", "NO CLEAR GAIN")


@pytest.mark.parametrize(("arm_ns", "verdict"), [
    (1000, "CLEAR GAIN"), (1050, "CLEAR GAIN"), (950, "CLEAR GAIN"), (1051, "UNREAD"), (949, "UNREAD"),
    (None, "UNREAD")])
def test_unread_when_elapsed_time_differs_from_ms_by_more_than_five_percent(arm_ns, verdict):
    elapsed = {**EQUAL, "U": {"job_ns": arm_ns, "generations": 24, "lost_ns": 0}}
    out = kp.arm_verdict("U", _panel({"U": CYCLES["gain"]}), RUNGS, elapsed)
    assert out["verdict"] == verdict
    if verdict == "UNREAD":
        assert len(out["unread"]) == 1
        assert ("VHD" in out["unread"][0] and "amendment" in out["unread"][0]) or arm_ns is None
        assert out["256"]["readable"] is True  # the numbers are still reported
    # Another arm is not affected by this arm's time.
    assert kp.arm_verdict("S", _panel({"S": CYCLES["gain"]}), RUNGS, elapsed)["verdict"] == "CLEAR GAIN"


def test_unknown_time_on_m_leaves_every_arm_unread():
    elapsed = {**EQUAL, "M": {"job_ns": None, "generations": 24, "lost_ns": 0}}
    assert kp.arm_verdict("S", _panel({"S": CYCLES["gain"]}), RUNGS, elapsed)["verdict"] == "UNREAD"


# ── decide: missing cells, stopped arms, tampered evidence ─────────────────


def _decide_on(monkeypatch, tmp_path: Path, arms: dict[str, list[float]], *, stopped=None, elapsed=None,
               skip: tuple[str, ...] = ()) -> dict:
    """decide over sealed markers on disk, with the cell audit replaced by synthetic pair scores."""
    start = {"base": B, "stopped": stopped or {}, "elapsed": elapsed or EQUAL, "rungs": RUNGS}
    panel = _panel(arms)
    monkeypatch.setattr(kp, "_start", lambda run, rungs, end_sha: start)
    monkeypatch.setattr(kp, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        lo = 100 * row["chunk"]
        return {i: panel[row["sims"], row["line"]][i] for i in range(lo, lo + 100)}, {}

    monkeypatch.setattr(kp, "_audit", audit)
    for r in kp.plan(start, RUNGS):
        if r["label"] not in skip:
            (tmp_path / "cells" / r["label"]).mkdir(parents=True, exist_ok=True)
            (tmp_path / "cells" / r["label"] / "DONE").write_text("{}")
    return kp.decide(tmp_path, tmp_path, tmp_path, RUNGS, "e" * 64)


ALL = {"A": CYCLES["gain"], "U": CYCLES["same"], "S": CYCLES["harm"]}


def test_decide_reads_every_arm_against_m(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, ALL)
    assert {a: data["arms"][a]["verdict"] for a in kp.ARMS} == {"A": "CLEAR GAIN", "U": "NO CLEAR GAIN", "S": "HARM"}
    assert data["next_main_line"] == "A"
    assert data["unread_arms"] == []
    assert data["rule"]["snapshot_variance"] == 50.0
    assert json.loads(json.dumps(data)) == json.loads(json.dumps(data))  # JSON-serialisable


def test_a_missing_arm_cell_leaves_only_that_arm_unread(monkeypatch, tmp_path):
    lost = "n768_S-373_s256_c2"
    data = _decide_on(monkeypatch, tmp_path, ALL, skip=(lost,))
    assert data["arms"]["S"]["verdict"] == "UNREAD"
    assert data["arms"]["S"]["missing"] == [lost]
    assert data["arms"]["A"]["verdict"] == "CLEAR GAIN"
    assert data["unread_arms"] == ["S"]


def test_a_missing_control_cell_leaves_every_arm_unread(monkeypatch, tmp_path):
    lost = "e2350_M-372_s100_c0"  # even at the depth that only reports: the panel is the registered 128 cells
    data = _decide_on(monkeypatch, tmp_path, ALL, skip=(lost,))
    assert {data["arms"][a]["verdict"] for a in kp.ARMS} == {"UNREAD"}
    assert data["next_main_line"] == "M"
    assert data["unread_arms"] == list(kp.ARMS)


def test_a_stopped_arm_is_unread_and_the_others_are_read(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, {"A": CYCLES["gain"], "U": CYCLES["same"]}, stopped={"S": 360})
    assert data["arms"]["S"]["verdict"] == "UNREAD"
    assert "false-resignation" in data["arms"]["S"]["unread"][0]
    assert data["arms"]["A"]["verdict"] == "CLEAR GAIN"


def test_a_seal_outside_the_plan_and_foreign_rungs_raise(monkeypatch, tmp_path):
    (tmp_path / "cells/stray").mkdir(parents=True)
    (tmp_path / "cells/stray/DONE").write_text("{}")
    with pytest.raises(ValueError, match="DONE outside the plan"):
        _decide_on(monkeypatch, tmp_path, ALL)
    monkeypatch.setattr(kp, "pilot", lambda *a: {"100": {"chosen": "e2200"}, "256": {"chosen": "n768"}})
    with pytest.raises(ValueError, match="rungs not the pilot's"):
        kp.decide(tmp_path, tmp_path, tmp_path, RUNGS, "e" * 64)


def _real_audit_run(monkeypatch, tmp_path: Path) -> tuple[Path, Path, dict, list[dict]]:
    """A run folder, an output folder and one sealed cell per planned row, sealed by the real ``_audit``: only
    the producer checks (match settings, game records, the bank's digests) are replaced."""
    tmp_path = tmp_path.resolve()
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    (run / "start.json").write_text("{}")
    (run / "end.json").write_text("{}")
    manifest = run / "manifest.json"
    manifest.write_text("{}")
    start = {"base": B, "stopped": {}, "elapsed": EQUAL, "rungs": RUNGS, "syzygy": "/a:/b"}
    panel = _panel(ALL)
    monkeypatch.setattr(kp, "_start", lambda r, rungs, end_sha: start)
    monkeypatch.setattr(kp, "pilot", lambda r, bank, o, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})
    monkeypatch.setattr(kp, "_inputs", lambda *a: (run / "model_avg.pt", "ab", manifest, "torch"))
    monkeypatch.setattr(kp.tm, "_settings", lambda *a: 768)
    monkeypatch.setattr(kp.tm, "_read", lambda p: p.read_bytes() if p.exists() else b"")

    def games(_raw, row, *_producer):
        lo = 100 * row["chunk"]
        return {i: panel[row["sims"], row["line"]][i] for i in range(lo, lo + 100)}

    monkeypatch.setattr(kp.tm, "_games", games)
    rows = kp.plan(start, RUNGS)
    for r in rows:
        d = out / "cells" / r["label"]
        d.mkdir(parents=True)
        for name, text in ((f"settings_{r['label']}.json", "{}"), (f"games_{r['label']}.jsonl", r["label"]),
                           (f"summary_{r['label']}.json", "{}")):
            (d / name).write_text(text)
        kp._audit(run, tmp_path, out, start, r, commit=True)
    return run, out, start, rows


def _main(monkeypatch, action: str, run: Path, out: Path, target: Path) -> int:
    monkeypatch.setattr(sys, "argv", ["vk_panel.py", action, "--run", str(run), "--bank", str(run.parent),
                                      "--out", str(out), "--end-sha256", "e" * 64, "--rungs", json.dumps(RUNGS),
                                      "--decision-out", str(target)])
    return kp.main()


def test_decision_is_written_whole_and_recounts(monkeypatch, tmp_path, capsys):
    run, out, _, _ = _real_audit_run(monkeypatch, tmp_path)
    target = tmp_path / "decision.json"
    assert _main(monkeypatch, "decide", run, out, target) == 0
    data = json.loads(target.read_text())
    assert data["next_main_line"] == "A"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["decision.json", "out", "run"]  # no temporary file left
    assert _main(monkeypatch, "check", run, out, target) == 0
    # A file written by another interpreter differs in the last digit of a summed float: still the same decision.
    se = data["arms"]["A"]["256"]["se"]
    data["arms"]["A"]["256"]["se"] = se * (1 + 1e-15)
    target.write_text(json.dumps(data))
    assert _main(monkeypatch, "check", run, out, target) == 0
    data["arms"]["A"]["256"]["se"] = se * (1 + 1e-6)
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="decision does not recount"):
        _main(monkeypatch, "check", run, out, target)
    data["arms"]["A"]["256"]["se"] = se
    data["next_main_line"] = "S"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="decision does not recount"):
        _main(monkeypatch, "check", run, out, target)
    capsys.readouterr()


def test_decision_is_not_written_on_tampered_evidence(monkeypatch, tmp_path):
    run, out, _, rows = _real_audit_run(monkeypatch, tmp_path)
    target = tmp_path / "decision.json"
    label = rows[17]["label"]
    games = out / "cells" / label / f"games_{label}.jsonl"
    games.write_text(games.read_text() + "one more game\n")  # a sealed cell's evidence changed after its seal
    with pytest.raises(ValueError, match="evidence changed"):
        _main(monkeypatch, "decide", run, out, target)
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "run"]
    games.write_text(label)  # restored: the seal holds again
    (run / "end.json").write_text('{"other": 1}')  # the run's end record changed under the seals
    with pytest.raises(ValueError, match="evidence changed"):
        _main(monkeypatch, "decide", run, out, target)
    assert not target.exists()


def test_end_seal_is_required(tmp_path):
    tmp_path = tmp_path.resolve()
    (tmp_path / "start.json").write_text(json.dumps({"syzygy": "/a:/b", "lines": list(LINES), "N": 24}))
    (tmp_path / "end.json").write_text(json.dumps({"stopped": {"S": 360}, "jobs": []}))
    with pytest.raises(ValueError, match="end seal"):
        kp._start(tmp_path, RUNGS, "0" * 64)
    start = kp._start(tmp_path, RUNGS, kp.tm._sha(tmp_path / "end.json"))
    assert start["rungs"] == RUNGS
    assert start["stopped"] == {"S": 360}
    assert set(start["elapsed"]) == set(LINES)
    (tmp_path / "end.json").write_text(json.dumps({"stopped": {"M": 360}, "jobs": []}))
    with pytest.raises(ValueError, match="stopped lines"):
        kp._start(tmp_path, RUNGS, kp.tm._sha(tmp_path / "end.json"))
