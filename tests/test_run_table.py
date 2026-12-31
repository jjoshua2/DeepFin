"""Runs that are described by a table (scripts/run_table.py), on the CPU. Three example tables, one for each line of VP that can win,
each walked by the table's own supervisor from a sealed tiny VP run with the real claim and the real phase code
(tests/run_tiny.py). Every value of a table is changed in turn, and something that a check, a command or a record says must
change. No GPU child is started, nothing is signalled."""

from __future__ import annotations

import copy
import functools
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import chess
import numpy as np
import pytest

from chess_anti_engine.utils import gpu_gate
from scripts import (
    rl_run_phase,
    rl_vn_phase,
    run_checks,
    run_control,
    run_panel,
    run_table,
    vk_panel,
    vm_control,
    vn_control,
    vn_panel,
    vo_search,
    vp_checks,
    vp_operator,
    vp_panel,
    vp_proofs,
)
from scripts import vp_values as v
from scripts.run_checks import Checks
from scripts.tied_prepare import read, sha, write
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import around as _around
from tests.run_tiny import changed

GIB = 2**30
CHECK_RECORD, CARD_MIB = run_table.check_record, run_checks.card_mib  # the tiny runs have no record and no card, and leave them out
TABLES = {"A": rt.after_a, "B": rt.after_b, "H": rt.after_h}


@pytest.fixture(autouse=True)
def few(monkeypatch):
    """The example lines have fewer generations than the panel needs."""
    monkeypatch.setattr(run_table, "N_MIN", 1)


# ── The real phase code, from each of VP's lines ───────────────────────────


@pytest.fixture(scope="module")
def vp(tmp_path_factory) -> Iterator[SimpleNamespace]:
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as made:
        yield made


@pytest.fixture(scope="module", params=sorted(TABLES))
def walked(request, vp, tmp_path_factory) -> SimpleNamespace:
    """The tiny run after one of VP's lines; the supervisor of the one after B is lost at the control's second generation."""
    table = TABLES[request.param](vp.probe)
    with patch.object(run_table, "N_MIN", 1), _around(vp), rt.Walk(tmp_path_factory.mktemp(table["name"]), table, vp.run,
                                                                   lost=("C-6",) if request.param == "B" else ()) as w:
        if request.param == "B":
            with pytest.raises(vp_tiny.SupervisorLost):
                w.start()
        code = w.resume() if request.param == "B" else w.start()
        assert code == 0, (w.run / "stopped.json").read_text() if (w.run / "stopped.json").exists() else code
        return SimpleNamespace(base=request.param, table=table, walk=w, run=w.run, end=read(w.run / "end.json"), recount=w.recount(), start=dict(w.a))


@pytest.fixture(scope="module")
def split(tmp_path_factory) -> SimpleNamespace:
    """The sealed tiny VP run in two parts: A-3, B-3 and H-3 in the first one's directory, the fourth generations in the second's."""
    root = tmp_path_factory.mktemp("split").resolve()
    with vp_tiny.opened(vp_tiny.EVEN) as mp, vp_tiny.two_parts(root, mp) as made:
        return SimpleNamespace(first=made.one.run, run=made.two.run, probe=sha(made.two.run / "A/loop/probe.npz"))


@contextmanager
def _in_two(split: SimpleNamespace) -> Generator[None]:
    """``_around`` for the parent in two parts."""
    with vp_tiny.replaced(vp_tiny.EVEN), patch.object(v, "DRIFT_PROBE", split.probe), \
            vp_tiny.continues(split.first, {"A": 3, "B": 3, "H": 3}, "A-4"):
        yield


SHOWN = {  # base -> line -> (searches, the search's share of the value target, whether its loss was told from the control's)
    "A": {"C": ([100, 16], 0.0, False), "D": ([200, 32], 0.0, False), "E": ([100, 16], 0.5, True)},
    "B": {"C": ([100, 16], 0.5, False), "D": ([200, 32], 0.5, False)},
    "H": {"C": ([200, 32], 0.0, False), "E": ([200, 32], 0.5, True)}}


def test_a_run_continues_each_line_of_vp_and_shows_what_its_lines_realise(walked):
    """The control inherits what the winner changed, and its proofs know it: after B it must show the blend, after H 200
    searches. The arms add their own change to that."""
    base = {"A": 4, "B": 4, "H": 3}[walked.base]
    assert (walked.start["parent"]["main_line"], set(walked.start["bases"].values())) == (walked.base, {base})
    rows = walked.end["generations"]
    assert {x: [r["generation"] for r in rows[x]] for x in rows} == {
        x: list(range(base + 1, base + 1 + walked.table["lines"][x]["generations"])) for x in SHOWN[walked.base]}
    for x, (searches, mix, apart) in SHOWN[walked.base].items():
        for r in rows[x]:
            gen = walked.run / x / f"loop/gen_{r['generation']:04d}"
            cs, ts = (read(gen / k / "manifest.json")["config"]["settings"] for k in ("collect", "train"))
            assert ([cs["sims"], cs["fast_sims"]], ts["value_search_weight"], cs["resign_threshold"]) == (searches, 2 * mix, -0.93)
            shown, target = r["lever"]["collect"]["search"], r["lever"]["value_target"]
            assert shown["visits"]["searches"] == shown["visits"]["most"] == searches[0]
            assert shown["calls"]["band"] == list(walked.table["lines"][x]["limits"]["calls"].values())
            assert target["mix"] == mix
            assert ("control_value_loss" in target) is apart
    read_drift = {x for x in rows for r in rows[x] if "value_drift" in r}
    assert read_drift == {"C", *(x for x, (_, mix, _) in SHOWN[walked.base].items() if mix)}
    assert walked.end["stopped"] == walked.end["rejected"] == {}
    assert walked.recount["continue_from"].keys() == rows.keys()
    assert walked.recount["decides"].startswith("nothing: D and E are read against C" if walked.base == "A" else f"nothing: {'D' if walked.base == 'B' else 'E'} is read against C")


def test_the_start_record_binds_the_table_and_says_what_the_jobs_need(walked):
    """One digest of the values and their order; the memory is the collect's own demand of the largest line."""
    from chess_anti_engine.simple_rl import collect

    checks = Checks(walked.table)
    assert walked.start["definition"] == {"name": walked.table["name"], "sha256": checks.t.digest}
    assert (walked.start["run_collect"], walked.start["disk_floor"]) == ({}, 40 * GIB)
    need = max(collect.vram_settings_detail(collect.CollectSettings(**read(
        walked.run / x / f"loop/gen_{walked.start['bases'][x] + 1:04d}/collect/manifest.json")["config"]["settings"]))["need_gib"] for x in checks.LINES)
    assert walked.start["shared_need_mib"] == round(need * 1024) + 4096
    si = read(walked.run / "start.json")
    assert checks.registered(si)
    for edit in ({"definition": None}, {"definition": {**si["definition"], "sha256": "0" * 64}}, {"disk_floor": GIB}, {"run_collect": {"resign_threshold": -0.9}}):
        assert not checks.registered({**si, **edit})
    assert not checks.registered({**si, "run": str(Path(si["run"]).with_name("VP-20261231"))})
    assert not checks.registered({**si, "parent": {**si["parent"], "chain": {}}})  # no link of a chain
    lines = list(walked.table["lines"].items())
    swapped = Checks({**walked.table, "lines": dict([lines[0], *reversed(lines[1:])])})
    assert (swapped.t.digest == checks.t.digest) is (len(lines) == 2)  # the order of the lines is the order of a round


def test_a_run_with_a_table_can_be_the_next_runs_parent(walked, vp, tmp_path):
    """The next table continues a sealed run of another table, by that table's checks."""
    if walked.base != "B":
        pytest.skip("one of them is enough")
    base = walked.table["lines"]["D"]["limits"]["measured_at"]["line"]
    table = rt.table("WX", "D", base, {"C": rt._line(base, {}, 1, (0.8, 1.25), control=True), "E": rt._line(base, {"value_search_weight": 0.0}, 1, (0.8, 1.25))},
                     {"stops_control": False}, vp.probe)
    table["parent"]["kind"] = "WB"
    with _around(vp), rt.Walk(tmp_path, table, walked.run, known={"WB": walked.table}) as w:
        si = w.command.authorization(w.permit, sha(w.permit))
        assert (si["parent"]["kind"], si["parent"]["lines"]["E"]["loop"], si["bases"]) == ("WB", str(walked.run / "D/loop"), {"C": 5, "E": 5})
        with patch.object(run_table, "load", lambda name: {"WB": changed(walked.table, ("disk", "floor_gib"), 41), "WX": table}[name]), \
                pytest.raises(ValueError, match="the parent is not WB as registered"):
            w.command.authorization(w.permit, sha(w.permit))


# ── Every value changes something ──────────────────────────────────────────


def _refusal(f: Any) -> Any:
    try:
        return f()
    except (ValueError, KeyError) as exc:
        return f"refused: {exc}"


def _claimed(walk: rt.Walk, table: dict) -> Any:
    """What the claim makes of the table: the start record's fields without the digest, and what the claim says and needs."""
    said: list[str] = []
    with patch.object(run_table, "load", lambda _name: table), patch.object(vn_control, "open_run", lambda si, argv, kind: 0), \
            patch("builtins.print", lambda *a, **kw: said.append(" ".join(map(str, a)))):
        a = walk.command.authorization(walk.permit, sha(walk.permit))
        walk.command.claim(a, [])
    return {k: x for k, x in a.items() if k != "definition"}, said


def _audited(walked: SimpleNamespace, table: dict, line: str | None = None, tilt: float = 1.0) -> Any:
    """What the table's supervisor makes, offline, of the sealed run: every proof, the drift readings and the stops; of one line's
    first generation only when ``line`` is given. The readings are made worse than the tiny run's perfect ones, so that a limit can
    tell: a few roots lack a visit, a few targets are the outcome, a few rows have only the stored search value, and the loss
    counts a few without any. ``tilt``: a factor on the line's evaluator calls a ply."""
    visits, shown, rebuilt, calls, a_ply = (vo_search._visits, vp_proofs.value_mix_shown, vp_proofs.rebuilt_target, vp_proofs.calls_shown,
                                            vo_search.calls_a_ply)

    def fewer(counts: dict) -> dict:
        ours, _, stored, _ = vp_proofs.COUNTS
        k = max(1, counts[ours] // 33)
        return {**counts, ours: counts[ours] - k, stored: counts[stored] + k}

    def told(name: str, stats: dict, *a: Any, **kw: Any) -> dict:
        with patch.object(vo_search, "calls_a_ply", lambda s: a_ply(s) * (tilt if s is stats else 1.0)):
            return calls(name, stats, *a, **kw)

    def short(shard: Path) -> np.ndarray:
        x = np.array(visits(shard))
        few = np.arange(max(1, len(x) // 33))
        x[few, x[few].argmax(axis=1)] -= 1
        return x

    def seen(line: str, mix: float, summary: dict, *a: Any) -> dict:
        worse = {"realised_search_wdl_effective_frac": 0.99, "targets": fewer(summary["targets"])} if mix else {}
        return shown(line, mix, {**summary, **worse}, *a)

    def rows(*a: Any) -> tuple:
        counts, target, outcome = rebuilt(*a)
        target = np.array(target)
        target[: max(1, len(target) // 33)] = np.asarray(outcome)[: max(1, len(target) // 33)]
        return fewer(counts), target, outcome

    def values(*a: Any) -> np.ndarray:
        out = drift(*a)
        lengths.append(len(out))
        return out

    si, drift, lengths = read(walked.run / "start.json"), vp_proofs.values, []
    with patch.object(run_table, "load", lambda _name: table), patch.object(Checks, "registered", lambda _self, _si: True), \
            patch.object(vo_search, "_visits", short), patch.object(vp_proofs, "value_mix_shown", seen), patch.object(vp_proofs, "rebuilt_target", rows), \
            patch.object(vp_proofs, "values", values), patch.object(vp_proofs, "calls_shown", told):
        if line is not None:
            Checks(table).check_generation(walked.run, line, si["bases"][line] + 1)
            return "passes"
        end = run_control.Run.of(Checks(table))(si, False).finish()
    return json.loads(json.dumps({x: [{k: y for k, y in r.items() if k != "lever"} for r in rows] for x, rows in end["generations"].items()})), end["stopped"], lengths


def _seen_by_the_panel(checks: Checks, tmp: Path) -> Any:
    """What the panel does with the table: the cells, their commands, the pilot's first and later rungs, which early end leaves
    an arm unread, and the next main line for every pair of readings."""
    panel = run_panel.Panel(checks)
    rows, start_rungs = checks.roster(), panel.START_RUNG
    si: dict[str, Any] = {"origin": 9, "lines": list(rows), "table": rows, "n": {x: r["n"] for x, r in rows.items()}, "bases": dict.fromkeys(rows, 9),
          "syzygy": "/a:/b", "revision": "d" * 40, "parent": {"lines": {x: {"base": 9, "history_ns": [], "history_lost_ns": [], "history_unrecorded": []} for x in rows}}}

    def end(short: dict[str, int]) -> dict:
        n = {**si["n"], **short}
        return {"stopped": {x: 9 + k for x, k in short.items()}, "rejected": {}, "host_losses": [],
                "generations": {x: [{"generation": 9 + k} for k in range(1, n[x] + 1)] for x in n},
                "jobs": [{"name": f"{x}-{9 + k}_a00_0", "code": 0, "ns": 10**12, "recovered": None, "interrupted": None} for x in n for k in range(1, n[x] + 1)]}

    def started(short: dict[str, int], rungs: dict[str, str]) -> dict:
        for name, data in (("start.json", si), ("end.json", end(short))):
            (tmp / name).unlink(missing_ok=True)
            write(tmp / name, data)
        return panel._start(tmp, rungs, sha(tmp / "end.json"))

    out: list[Any] = []
    with patch.object(Checks, "registered", lambda _self, _si: True), patch.object(panel, "_inputs", lambda *a: (Path("/net.pt"), "n" * 64, Path("/m"), "t")):
        rungs = {s: panel.LADDER[s][0] for s in ("100", "256")}
        start = started({}, rungs)
        plan = panel.plan(start, rungs)
        out += [[r["label"] for r in plan], panel.argv(tmp, Path("/bank"), tmp / "fixed", start, plan[0]), panel._cell(plan[0])]
        out += [[r["label"] for r in panel.pilot_rows(start, s, rung)] for s in panel.LADDER for rung in panel.LADDER[s]]
        out.append(panel.pilot(tmp, Path("/bank"), tmp / "fixed", sha(tmp / "end.json")))
        out.append(start_rungs)
        out += [started({x: k}, rungs)["stopped"] for x in checks.t.arms for k in range(1, checks.t.lines[x].n + 1)]
    words = [("CLEAR GAIN", 30), ("CLEAR GAIN", 40), ("NO CLEAR GAIN", 5), ("NO CLEAR GAIN", 9), ("NO CLEAR GAIN", -5)]
    arms = checks.t.arms
    for i in range(len(words) ** len(arms)):
        said = {x: {"verdict": words[i // len(words) ** j % len(words)][0], "256": {"point": words[i // len(words) ** j % len(words)][1]},
                    "reported_100": "NO CLEAR GAIN"} for j, x in enumerate(arms)}
        out.append([vp_panel.next_main_line(said, (), panel), vp_panel.owner_decides(said, (), panel)])
    return json.loads(json.dumps(out))


# What each value is changed to, by the end of its name; the first entry that fits. One change that shows is enough: a limit is moved
# past what the run shows.
OTHERS: list[tuple[str, list[Any]]] = [
    ("name", ["WY"]), ("record", [rt.RECORD.replace("example", "none")]), ("smoke_waived", [False]), ("parent.kind", ["WY"]), ("parent.line", ["A", "B"]),
    ("chosen_by", ["owner"]), ("sims", [150]), ("fast_sims", [8]), ("collect_procs", [2]), ("gumbel_leaf_cache_entries", [512]), ("resign_threshold", [-0.8]),
    ("value_search_weight", [0.5]), ("run_change", [{"resign_threshold": -0.8}]), ("chain", [{"links": 2, "days": 1, "readings": [], "band": [0.45, 0.58]}]), ("control", ["D"]), ("generations", [5]), ("lines.C.change", [{"sims": 150}]),
    ("calls.least", [0.95, 1.7]), ("calls.most", [1.05, 1.6]), ("full_visits_min", [0.99]), ("search_seen_min", [0.995]), ("survivor_min", [1.0]),
    ("fallback_max", [1e-9]), ("target_apart", [0.49]), ("target_apart_min", [0.99]), ("loss_apart", [1.0]), ("value_drift_max", [1e-9]),
    ("min_sealed", [4]), ("qualifies", ["point", "clear gain"]), ("positions", [8]), ("probe", ["3" * 64]), ("stops_control", [True, False]),
    ("floor_gib", [41]), ("claim_min_gib", [121]), ("book.file", ["openings/other.jsonl"]), ("book.sha256", ["3" * 64]), ("ladder", [["n512", "n768", "n1024", "n2048"]]),
    ("start_rungs.100", ["n1024"]), ("start_rungs.256", ["n768"]), ("pilot_chunks", [[17, 16], [16]]), ("panel.order", [["E", "D"]])]


def _others(path: tuple[str, ...], value: Any) -> list[Any]:
    name = ".".join(path)
    return [x for x in next(xs for end, xs in OTHERS if name.endswith(end)) if x != value]


def test_every_value_of_a_table_changes_a_check_a_command_or_a_record(walked, vp, tmp_path):
    """The most important test here: a value that is accepted and ignored is this repository's typical fault. Each value in turn is
    given another one. Then the table is refused, or the claim refuses or writes another start record, or the offline walk of the
    sealed run judges it otherwise, or the panel does something else. The table's own digest and the record's block, which hold every
    value by definition, do not count. For a proof's limit only the proof's own refusal of the sealed generation counts."""
    table = copy.deepcopy(walked.table)
    for x in table["lines"].values():  # a panel can read these
        x["generations"] = 6
        if "min_sealed" in x:
            x["min_sealed"] = 5
    (tmp_path / "panel").mkdir()
    seen: dict[str, str] = {}
    with _around(vp), walked.walk:
        def views(t: dict) -> Iterator[tuple[str, Any]]:
            yield "table", _refusal(lambda: Checks(t) and None)
            yield "claim", _refusal(lambda: _claimed(walked.walk, t))
            yield "panel", _refusal(lambda: _seen_by_the_panel(Checks(t), tmp_path / "panel"))

        def sealed(t: dict, *a: Any) -> Any:  # with the counts that were played
            return _refusal(lambda: _audited(walked, {**t, "lines": {x: {**y, **{k: walked.table["lines"][x][k] for k in ("generations", "min_sealed") if k in y}}
                                                                    for x, y in t["lines"].items()}}, *a))

        before, walk = dict(views(table)), sealed(table)
        assert before["table"] is None
        assert not isinstance(before["claim"], str), before["claim"]
        assert not isinstance(before["panel"], str), before["panel"]
        assert not isinstance(walk, str), walk
        tilts = {"least": 0.9, "most": 1.1}
        assert {sealed(table, x, tilt) for x in table["lines"] for tilt in (1.0, *tilts.values())} == {"passes"}
        for path, value in run_table.leaves(table):
            for other in _others(path, value):
                t, name = changed(table, path, other), ".".join(path)
                if "limits" in path and "measured_at" not in path and path[-1] != "value_drift_max":
                    if _refusal(lambda t=t: Checks(t) and None) is None and "proof" in sealed(t, path[1], tilts.get(path[-1], 1.0)):
                        seen[name] = "proof"
                    continue
                if path == ("record",):
                    assert "has no record" in _refusal(lambda t=t: CHECK_RECORD(t, tmp_path))
                    seen[name] = "record"
                if name not in seen:
                    seen |= next(({name: view} for view, x in views(t) if x != before[view]), {})
                if name not in seen and sealed(t) != walk:
                    seen[name] = "sealed run"
    ignored = [".".join(p) for p, _ in run_table.leaves(table) if ".".join(p) not in seen]
    assert not ignored
    # The table's own refusal says that a value is read, not who uses it: these must show in what the claim, the walk or the panel does.
    # Of one arm there is no other order; the word on the control's stop also decides which limits the table holds (the stop has a test).
    by_the_table = {n for n, view in seen.items() if view == "table" and n.split(".")[0] in ("disk", "panel", "parent", "smoke_waived", "value_drift")}
    assert by_the_table <= {"value_drift.stops_control", *(["panel.order"] if len(walked.table["lines"]) == 2 else [])}
    assert {n for n, view in seen.items() if view == "sealed run"} <= {"value_drift.positions", *(f"lines.{x}.limits.value_drift_max" for x in table["lines"])}


def test_a_missing_value_is_refused_by_its_name():
    for make in TABLES.values():
        table = make()
        run_table.Table(table)
        for path, _ in run_table.leaves(table):
            for k in range(1, len(path) + 1):  # the value, and every group it lies in
                with pytest.raises(ValueError, match="VTP fork: ") as exc:
                    run_table.Table(changed(table, path[:k], KeyError))
                whole_line = k == 2 and path[0] == "lines"  # then the lines do not fit the control or the panel's order
                assert ".".join(path[:k]) in str(exc.value) or "change" in path or whole_line, (path[:k], exc.value)


def test_a_value_that_nothing_reads_is_refused_wherever_it_stands():
    """At every load, and so at the claim: beside the known names, and where this line does not need it."""
    table = rt.after_b()
    groups = {p[:k] for p, _ in run_table.leaves(table) for k in range(len(p))} - {("lines",)}  # there it is a line's name
    for at in sorted(groups):
        with pytest.raises(ValueError, match=r"nothing reads|a table must|one lever") as exc:
            run_table.Table(changed(table, (*at, "spare"), 1))
        assert ".".join((*at, "spare")) in str(exc.value)
    for path, value in ((("lines", "C", "limits", "loss_apart"), 0.1), (("lines", "C", "min_sealed"), 1), (("lines", "C", "qualifies"), "point")):
        with pytest.raises(ValueError, match=re.escape(f"nothing reads {'.'.join(path)}")):
            run_table.Table(changed(table, path, value))
    after_a = rt.after_a()
    for path, value in ((("lines", "D", "limits", "value"), rt.VALUE), (("lines", "D", "limits", "value_drift_max"), 0.3), (("lines", "C", "limits", "value_drift_max"), 0.3)):
        with pytest.raises(ValueError, match="nothing reads lines"):
            run_table.Table(changed(after_a, path, value))


REFUSED = [  # (the table, the place, the value, why)
    (rt.after_a, ("name",), "VP", "code of its own"), (rt.after_a, ("name",), "wa", "no value of it"), (rt.after_a, ("parent", "kind"), "WA", "cannot continue itself"),
    (rt.after_a, ("smoke_waived",), 1, "no value of it"), (rt.after_a, ("record",), "../x.md", "no value of it"), (rt.after_a, ("parent", "chosen_by"), "me", "no value of it"),
    (rt.after_a, ("control",), "D", "the control must be the first line"), (rt.after_a, ("run_change",), {"resign_threshold": -0.93}, "is no change"),
    (rt.after_a, ("run_change",), {"sims": 150}, "nothing reads run_change.sims"), (rt.after_a, ("base_settings", "collect_procs"), 7, "no value of it"),
    (rt.after_a, ("lines", "C", "change"), dict(rt.BLEND), "the control changes nothing"), (rt.after_a, ("lines", "D", "change"), {}, "one lever"),
    (rt.after_a, ("lines", "D", "change", "sims"), 100, "is no change"), (rt.after_a, ("lines", "D", "change"), {**rt.DEEPER, **rt.BLEND}, "one lever"),
    (rt.after_a, ("lines", "D", "change"), {"collect_procs": 4}, "another number of processes alone"),
    (rt.after_a, ("lines", "D", "change"), {"sims": 16}, "must be deeper than the fast ones"),
    (rt.after_a, ("lines", "D", "generations"), 2, "more generations than the control"), (rt.after_a, ("lines", "D", "min_sealed"), 2, "no value of it"),
    (rt.after_a, ("lines", "D", "qualifies"), "maybe", "no value of it"), (rt.after_a, ("lines", "D", "limits", "calls", "least"), 0.9, "must tell its searches"),
    (rt.after_a, ("lines", "D", "limits", "calls", "least"), 2.0, "2.0 to 3.0, exclude what its searches can cost: 1.0 to 2.0 times"),
    (rt.after_b, ("lines", "C", "limits", "calls", "most"), 0.9, "0.8 to 0.9, exclude what its searches can cost"),
    (rt.after_b, ("lines", "C", "limits", "value", "target_apart"), 0.5, "with 0.5 of the search's value in it no target is further"),
    (rt.after_a, ("panel", "ladder"), ["n640", "n768", "n1024"], "no value of it"), (rt.after_a, ("lines", "D", "change", "sims"), 15, "no value of it"),
    (rt.after_a, ("lines", "D", "limits", "calls", "most"), 1.2, "the least is not below the most"),
    (rt.after_a, ("lines", "E", "limits", "calls", "least"), 1.1, "1.1 to 1.25, exclude what its searches can cost: 1.0 to 1.0 times"), (rt.after_a, ("lines", "E", "limits", "full_visits_min"), 0.0, "no value of it"),
    (rt.after_b, ("lines", "C", "limits", "value", "fallback_max"), 1.0, "no value of it"), (rt.after_b, ("lines", "C", "limits", "value", "survivor_min"), 0.5, "no value of it"),
    (rt.after_b, ("lines", "D", "limits", "value_drift_max"), 2.0, "no value of it"), (rt.after_a, ("lines", "D", "limits", "calls", "most"), 1e300, "too wide to tell anything"),
    (rt.after_a, ("lines", "C", "limits", "calls", "least"), 0.4, "too wide to tell anything"),
    (rt.after_a, ("lines", "E", "limits", "loss_apart"), 1, "no value of it"), (rt.after_a, ("value_drift",), None, "must say how the drift is read"),
    (rt.after_a, ("value_drift", "stops_control"), None, "no value of it"), (rt.after_a, ("disk", "claim_min_gib"), 39, "no value of it"),
    (rt.after_a, ("panel", "ladder"), ["n768", "n512"], "no value of it"), (rt.after_a, ("panel", "start_rungs", "100"), "n4096", "no value of it"),
    (rt.after_a, ("panel", "pilot_chunks"), [15, 16], "no value of it"), (rt.after_a, ("panel", "pilot_chunks"), [16, 16], "no value of it"),
    (rt.after_a, ("panel", "order"), ["D"], "no value of it"), (rt.after_b, ("value_drift", "stops_control"), False, "nothing reads lines.C.limits.value_drift_max")]


@pytest.mark.parametrize(("make", "path", "value", "why"), REFUSED)
def test_a_table_the_code_cannot_run_or_prove_is_refused(make, path, value, why):
    with pytest.raises(ValueError, match="VTP fork: ") as exc:
        run_table.Table(changed(make(), path, value))
    assert why in str(exc.value)


@pytest.mark.parametrize("name", ["I", "T", "P", "A", "c", "CC"])
def test_a_lines_name_has_no_meaning_of_its_own(name):
    table = rt.after_a()
    lines = {name if x == "D" else x: y for x, y in table["lines"].items()}
    with pytest.raises(ValueError, match="a line is one capital letter"):
        run_table.Table({**table, "lines": lines})


def test_two_arms_with_one_change_are_refused():
    table = rt.after_a()
    with pytest.raises(ValueError, match="two arms make the same change"):
        run_table.Table({**table, "lines": {**table["lines"], "F": table["lines"]["D"]}, "panel": {**table["panel"], "order": ["D", "E", "F"]}})
    with pytest.raises(ValueError, match="a line beside its control"):
        run_table.Table({**table, "lines": {"C": table["lines"]["C"]}})


@pytest.mark.parametrize("whose", ["fork", "line"])
@pytest.mark.parametrize("setting", sorted(run_table.SETTINGS))
def test_limits_of_other_conditions_do_not_carry_over(whose, setting):
    """Whatever a table can change is part of the conditions, for the fork's generation and for the line's."""
    assert run_table.SETTINGS.keys() == rt.BASE_A.keys()
    other = {"sims": 400, "fast_sims": 8, "collect_procs": 2, "gumbel_leaf_cache_entries": 9, "resign_threshold": -0.5, "value_search_weight": 0.5}[setting]
    with pytest.raises(ValueError, match=f"line D: its limits were measured at other settings of the {whose}: .*{setting}.*{other} and not"):
        run_table.Table(changed(rt.after_b(), ("lines", "D", "limits", "measured_at", whose, setting), other))


def test_a_change_of_the_cache_frees_the_controls_band_and_reaches_every_line():
    """The run's own change is part of what every line realises; a setting brought to its off value is not recorded."""
    base = {**rt.BASE_A, "gumbel_leaf_cache_entries": 512}
    for run_change, want in (({"gumbel_leaf_cache_entries": 0}, {}), ({"gumbel_leaf_cache_entries": 1024}, {"gumbel_leaf_cache_entries": 1024})):
        table = rt.after_a()
        table["base_settings"], table["run_change"] = base, run_change
        for x in table["lines"].values():
            x["limits"]["measured_at"] = {"fork": dict(base), "line": {**base, **run_change, **x["change"]}}
        table["lines"]["C"]["limits"]["calls"] = {"least": 1.1, "most": 1.6} if want == {} else {"least": 0.15, "most": 0.9}
        checks = Checks(table)
        assert {x.settings["gumbel_leaf_cache_entries"] for x in checks.t.lines.values()} == set(run_change.values())
        parent = {"search": {"simulations": 100, "fast_simulations": 16, "gumbel_leaf_cache_entries": 512}, "game": {}}
        for x, row in checks.roster().items():
            assert checks.line_settings(row, dict(base), {})[0].get("gumbel_leaf_cache_entries") == want.get("gumbel_leaf_cache_entries")
            deep = x == "D"
            assert checks.expected_dataclasses(row, parent)["search"] == {"simulations": 200 if deep else 100, "fast_simulations": 32 if deep else 16, **want}


# ── The record ─────────────────────────────────────────────────────────────


def test_the_claim_reads_the_record(vp, tmp_path):
    with _around(vp), rt.Walk(tmp_path, rt.after_b(vp.probe), vp.run) as w, patch.object(run_table, "check_record", CHECK_RECORD), \
            pytest.raises(ValueError, match=f"the run has no record {rt.RECORD}"):
        w.command.authorization(w.permit, sha(w.permit))


def test_a_run_is_named_after_its_table(monkeypatch):
    module = SimpleNamespace(TABLE=rt.after_b())
    monkeypatch.setitem(sys.modules, "scripts.runs.wb", module)
    monkeypatch.setitem(sys.modules, "scripts.runs.wa", module)
    assert run_checks.of_run(Path("/x/WB-20261231")).RUN_PREFIX == "WB"
    with pytest.raises(ValueError, match="holds the table of another run"):
        run_checks.of_run(Path("/x/WA-20261231"))
    for name, why in (("WQ-20261231", "no table of a run WQ"), ("../x-1", "names no run"), ("wb-20261231", "names no run")):
        with pytest.raises(ValueError, match=why):
            run_checks.of_run(Path("/x") / name)


# ── The claim ──────────────────────────────────────────────────────────────


def _claim(vp: SimpleNamespace, tmp: Path, table: dict, **kw: Any) -> dict:
    with _around(vp), rt.Walk(tmp, table, kw.pop("parent", vp.run), **kw) as w:
        return w.a


def test_the_claim_binds_the_line_that_the_decision_names(vp, tmp_path):
    a = _claim(vp, tmp_path / "rule", rt.after_h(vp.probe))
    assert (a["parent"]["main_line"], a["parent"]["chosen_by"]) == ("H", "rule")
    with pytest.raises(ValueError, match="names B as the next main line, not H"):
        _claim(vp, tmp_path / "other", rt.after_h(vp.probe), decision={"next_main_line": "B", "owner_decides": ["H"]})
    owners = changed(rt.after_h(vp.probe), ("parent", "chosen_by"), "owner")
    assert _claim(vp, tmp_path / "owner", owners, decision={"next_main_line": "B", "owner_decides": ["H"]})["parent"]["chosen_by"] == "owner"
    with pytest.raises(ValueError, match="leaves no line to the owner, not H"):
        _claim(vp, tmp_path / "none", owners)


@pytest.mark.parametrize(("edit", "why"), [
    (lambda t: _based(t, "sims", 120), "base_settings: VP's line B recorded {'sims': '100 and not 120'}"),
    (lambda t: _based(t, "resign_threshold", -0.9), "'resign_threshold': '-0.93 and not -0.9'"),
    (lambda t: _based(t, "gumbel_leaf_cache_entries", 64), "'gumbel_leaf_cache_entries': '0 and not 64'"),
    (lambda t: t["value_drift"].update(probe="4" * 64), "value_drift.probe is not the base line's probe file"),
    (lambda t: t["panel"]["book"].update(file="openings/none.jsonl"), "is not the registered file"),
    (lambda t: t["panel"]["book"].update(sha256="4" * 64), "is not the registered file"),
    (lambda t: t["panel"].update(pilot_chunks=[17, 18]), "fewer than the 1900 openings"),
    (lambda t: t["lines"]["C"].update(generations=10**8), "generations take at least "),
    (lambda t: t["value_drift"].update(positions=10**6), "value_drift.positions: 1000000, and the probe holds "),
    (lambda t: t["lines"]["C"]["limits"]["value"].update(target_apart=0.49, target_apart_min=1.0),
     "line C: its limits refuse the base line's last generation, which has its settings: C: proof that the target moved")])
def test_the_claim_compares_the_table_with_the_parent_and_the_bank(vp, tmp_path, edit, why):
    table = rt.after_b(vp.probe)
    edit(table)
    with pytest.raises(ValueError, match="VTP fork: ") as exc:
        _claim(vp, tmp_path, table)
    assert why in str(exc.value)


@pytest.mark.parametrize("name", sorted(run_table.VALUE_TARGET))
def test_a_base_line_with_another_value_target_is_refused(vp, monkeypatch, name):
    """The blend's share and its proof are about one kind of target; the table cannot say another."""
    other = 2.0 if name == "value_outcome_weight" else "other"
    monkeypatch.setitem(run_table.VALUE_TARGET, name, other)
    with pytest.raises(ValueError, match=f"base_settings: VP's line B recorded .*{name}.* and not {other}"):
        Checks(rt.after_b(vp.probe))._base_as_claimed({"loop": str(vp.run / "B/loop"), "base": 4})


def _based(table: dict, setting: str, value: Any) -> None:
    """Another base setting, everywhere the table repeats it."""
    table["base_settings"][setting] = value
    for x in table["lines"].values():
        x["limits"]["measured_at"]["fork"][setting] = value
        if setting not in x["change"]:
            x["limits"]["measured_at"]["line"][setting] = value


def test_the_parents_decision_is_recounted_by_its_own_panel(monkeypatch):
    monkeypatch.setattr(run_table, "load", lambda name: {"WB": rt.after_b()}[name])
    monkeypatch.setattr(vp_checks, "recount_decision", lambda *a: a)
    at = (Path("/r"), Path("/b"), Path("/d.json"), "e")
    assert run_control.recount_decision(*at, "VP") == (*at, vp_panel)
    *same, panel = run_control.recount_decision(*at, "WB")
    assert (tuple(same), panel.CONTRASTS, panel.PARENT_LINE) == (at, [("D", "C")], "B")


def test_a_shallower_line_has_limits_that_its_searches_can_reach():
    table = rt.after_a()
    for part in (table["lines"]["D"]["change"], table["lines"]["D"]["limits"]["measured_at"]["line"]):
        part.update(sims=50, fast_sims=16)
    del table["lines"]["D"]["change"]["fast_sims"]  # the base line's own
    table["lines"]["D"]["limits"]["calls"] = {"least": 0.4, "most": 0.9}
    assert run_table.Table(table).lines["D"].calls == (0.4, 0.9)
    table["lines"]["D"]["limits"]["calls"] = {"least": 0.4, "most": 0.5}
    with pytest.raises(ValueError, match=re.escape("exclude what its searches can cost: 0.5 to 1.0 times")):
        run_table.Table(table)


@pytest.mark.parametrize(("row", "why"), [
    ({"line": json.loads(rt.BOOK.splitlines()[0])["line"]}, "1 of its first 1800 openings end where another one does"),
    ({"line": f"{chess.STARTING_FEN} | g1f3 d7d6 e2e4 c7c5"}, "1 of its openings are in the book of the parent's panel"),  # by another order of moves
    ({"line": f"{chess.STARTING_FEN} | e2e5"}, "next.jsonl is no list of openings that the panel's match can read: IllegalMoveError"),
    ({"line": "e2e4 e7e5"}, "is no list of openings"), ({"id": KeyError}, "is no list of openings"), ({"line": None}, "is no list of openings")])
def test_the_panels_book_is_read_as_its_match_reads_it_and_is_new(vp, tmp_path, monkeypatch, row, why):
    rows = [json.loads(x) for x in rt.BOOK.splitlines()]
    rows[-1] = {k: x for k, x in {**rows[-1], **row}.items() if x is not KeyError}
    monkeypatch.setattr(rt, "BOOK", "".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(ValueError, match="VTP fork: ") as exc:
        _claim(vp, tmp_path, rt.after_b(vp.probe))
    assert why in str(exc.value)


def test_the_parents_whole_book_is_compared(vp, tmp_path, monkeypatch):
    """An opening of the parent's that stands beyond the ones which this panel's pilot reaches counts as well."""
    others = [json.dumps({"id": f"t{i}", "line": x}) for i, x in enumerate([json.loads(rt.THEIRS)["line"]] * 1900)]
    for tail, name in (([], "none"), (rt.BOOK.splitlines()[:1], "one")):
        monkeypatch.setattr(rt, "THEIRS", "\n".join([*others, *tail]) + "\n")
        if not tail:
            _claim(vp, tmp_path / name, rt.after_b(vp.probe))
            continue
        with pytest.raises(ValueError, match="1 of its openings are in the book of the parent's panel"):
            _claim(vp, tmp_path / name, rt.after_b(vp.probe))


@pytest.mark.parametrize("openings", [["openings/none.jsonl", "2" * 64], ["openings/theirs.jsonl", "2" * 64]])
def test_the_parents_book_must_be_there_to_compare_with(vp, tmp_path, openings):
    with pytest.raises(ValueError, match=f"the book of the parent's panel, {openings[0]}, is not in the bank"):
        _claim(vp, tmp_path, rt.after_b(vp.probe), decision={"openings": openings})


def test_a_line_whose_collect_does_not_fit_on_the_card_is_refused_before_the_permit_is_used(vp, tmp_path, monkeypatch):
    """The collect's own demand and limit. Both commands that come before a run ask; the offline verify needs no GPU."""
    from chess_anti_engine.simple_rl.collect import VRAM_USABLE_FRACTION

    table = changed(rt.after_a(vp.probe), ("disk",), {"floor_gib": 50, "claim_min_gib": 150})
    with _around(vp), rt.Walk(tmp_path, table, vp.run) as w:
        checks, jobs = w.command.Run.CHECKS, w.command.plan_of(w.a)
        need = checks.collect_needs_mib(w.a["parent"], w.a["table"])
        assert need["C"] == need["E"] < need["D"]
        assert checks.shared_need_mib(w.a["parent"], w.a["table"]) == round(need["D"]) + run_checks.SHARED_SPARE_MIB
        for line, over in (("D", ["D"]), ("C", ["C", "D", "E"])):
            monkeypatch.setattr(run_checks, "card_mib", lambda line=line: need[line] / VRAM_USABLE_FRACTION - 1)
            for ask in (lambda: w.command.claim(w.a, []), lambda: w.command.claim_need(w.a, jobs)):
                with pytest.raises(ValueError, match="these lines need more: ") as exc:
                    ask()
                assert [x for x in "CDE" if f"'{x}': " in str(exc.value)] == over
        assert "with 4 processes at 200 searches" in str(exc.value)
        assert not w.run.exists()
        monkeypatch.setattr(run_checks, "card_mib", lambda: need["D"] / VRAM_USABLE_FRACTION + 1)
        assert w.command.claim_need(w.a, jobs) == 150 * GIB  # the table's, not VP's 120
        assert w.a["disk_floor"] == 50 * GIB  # and not VP's 40
        assert checks.registered(w.a)
        monkeypatch.setattr(run_checks, "card_mib", lambda: pytest.fail("the authorization of a verify asked for a GPU"))
        assert w.command.authorization(w.permit, sha(w.permit))["lines"] == ["C", "D", "E"]


def test_the_generations_must_fit_in_the_supervisors_time(tmp_path):
    """By the median of the base line's own jobs that ended well; a deeper line at the base line's time, a shallower one at its share."""
    table = rt.after_a(n=(400, 400, 1))
    stats = tmp_path / "gen_0447/collect/stats.json"
    stats.parent.mkdir(parents=True)
    write(stats, {"active_seconds": 330.0})
    bound = {"loop": str(tmp_path), "base": 447}
    end = {"jobs": [{"name": f"{x}_a00_0", "code": code, "ns": minutes * 60 * 10**9} for x, code, minutes in (
        ("A-448", 0, 5), ("A-449", 0, 7), ("A-450", 0, 9), ("A-451", 8, 600), ("B-448", 0, 90), ("I", 0, 90))]}
    # least: 801 x 7 min; likely: 400 of them D's, 1.5 min and a collect of 5.5 min times the middle of D's band of the calls
    calls = table["lines"]["D"]["limits"]["calls"]
    deeper = 1.5 + 5.5 * (calls["least"] + calls["most"]) / 2
    hours = Checks(table)._ends_in_time(bound, end)
    assert hours == {"least": round(801 * 7 / 60, 1), "likely": round((401 * 7 + 400 * deeper) / 60, 1), "ends_for_good": 96.0}
    assert hours["likely"] > 96  # and is not refused
    table["lines"]["C"]["generations"] = 430
    with pytest.raises(ValueError, match=re.escape("831 generations take at least 97 h at the 7.0 min of the base line's, and the run ends for good after 96 h")):
        Checks(table)._ends_in_time(bound, end)
    for part in (table["lines"]["D"]["change"], table["lines"]["D"]["limits"]["measured_at"]["line"]):
        part.update(sims=50, fast_sims=16)
    del table["lines"]["D"]["change"]["fast_sims"]
    table["lines"]["D"]["limits"]["calls"] = {"least": 0.4, "most": 0.9}
    hours = Checks(table)._ends_in_time(bound, end)  # half as deep: 631 x 7 min; its collect costs 0.65 of the calls
    assert hours == {"least": round(631 * 7 / 60, 1), "likely": round((431 * 7 + 400 * (1.5 + 5.5 * 0.65)) / 60, 1), "ends_for_good": 96.0}


def test_both_commands_before_the_run_say_how_long_it_takes(vp, tmp_path, capsys):
    with _around(vp), rt.Walk(tmp_path, rt.after_a(vp.probe), vp.run) as w:
        assert set(w.a["parent"]["hours"]) == {"least", "likely", "ends_for_good"}
        for ask in (lambda: w.command.claim_need(w.a, w.command.plan_of(w.a)), lambda: w.command.claim(w.a, [])):
            for likely, longer in ((95.0, False), (101.7, True)):
                w.a["parent"]["hours"] = {"least": 51.2, "likely": likely, "ends_for_good": 96.0}
                with patch.object(vn_control, "open_run", lambda si, argv, kind: 0):
                    ask()
                said = capsys.readouterr().err
                assert f"take at least 51 h and likely about {likely:.0f} h; the run ends for good after 96 h." in said
                assert ("THE LIKELY TIME IS LONGER THAN THAT" in said) == longer


# ── A parent in two parts ──────────────────────────────────────────────────


def test_a_table_continues_a_run_in_two_parts(split, tmp_path):
    """The claim, the real phase code and the recount, from the fourth generation, which the second part made at its own revision."""
    # the tiny net's few hundred rows after H-4 have a search value near the outcome; the proof itself is tested elsewhere
    table = changed(rt.after_h(split.probe), ("lines", "E", "limits", "value", "target_apart_min"), 0.01)
    with _in_two(split), rt.Walk(tmp_path, table, split.run) as w:
        assert w.a["parent"]["revision"] == vp_tiny.SECOND
        assert set(w.a["bases"].values()) == {4}
        assert w.start() == 0
        assert w.launched == ["I", *(f"{x}-5" for x in table["lines"])]
        assert w.recount()["continue_from"].keys() == table["lines"].keys()
    # its panel reads the nets of the fork where each was made, at the revision that made it
    panel = run_panel.Panel(Checks(table))
    start, seen = read(w.run / "start.json"), []

    def inputs(home: Path, _bank: Path, view: dict, row: dict) -> tuple:
        seen.append((home, view["revision"], view["base"]))
        return Path("/net"), "d", home / row["line"] / f"loop/gen_{row['generation']:04d}/train/manifest.json", "theirs"

    with patch.object(vk_panel, "_inputs", inputs):
        for g in (3, 4):
            panel._inputs(w.run, tmp_path, start, {"line": "H", "generation": g})
    assert seen == [(split.first, vp_tiny.REVISION["sha"], 2), (split.run, vp_tiny.SECOND, 3)]


@pytest.mark.parametrize(("part", "file", "why"), [
    ("first", "H/loop/gen_0003/phase.json", "parent seal of gen_0003"),
    ("first", "H/loop/gen_0003/train/manifest.json", "parent seal of gen_0003"),
    ("first", "H/loop/gen_0002/collect/manifest.json", "parent origin of H"),
    ("first", "start.json", "the parent's first part"),
    ("run", "H/loop/gen_0003/collect/manifest.json", "parent origin of H"),  # the copy that the second part went on from
    ("run", "H/loop/gen_0004/phase.json", "parent seal of gen_0004")])
def test_each_part_of_the_parent_is_read_where_it_was_made(split, tmp_path, part, file, why):
    path = getattr(split, part) / file
    held = path.read_bytes()
    with _in_two(split):
        path.write_bytes(held + b" ")
        try:
            with pytest.raises(ValueError, match=why), rt.Walk(tmp_path, rt.after_h(split.probe), split.run):
                pytest.fail("claimed")
        finally:
            path.write_bytes(held)


def test_each_part_of_the_parent_has_its_own_revision(split):
    """The first part's generations at the first part's, the second's at the second's: the other way round is refused."""
    start, end = read(split.run / "start.json"), read(split.run / "end.json")
    assert vp_checks._made(split.run, start, end, "H")[0]["generation"] == 4
    with pytest.raises(ValueError, match="parent producer"):
        vp_checks._made(split.run, {**start, "revision": vp_tiny.REVISION["sha"]}, end, "H")
    rows = [r for r in end["generations"]["H"] if r["generation"] != 3]
    with pytest.raises(ValueError, match="parent generation roster"):
        vp_checks._made(split.run, start, {**end, "generations": {"H": rows}}, "H")


def test_a_rejection_is_dated_by_the_tables_own_rounds(walked):
    """The restart rule asks for the round of a rejected generation: how often the control had been planned by then."""
    kind = run_control.Run.of(Checks(walked.table))
    run: Any = SimpleNamespace(si=read(walked.run / "start.json"), CHECKS=kind.CHECKS)
    order = [x for x in dict.fromkeys(walked.walk.launched) if x != "I"]
    for i, label in enumerate(order):
        assert kind.round_of(run, {"label": label}) == sum(x.startswith("C-") for x in order[:i + 1])


@pytest.mark.parametrize("change", [{"generation": 9}, {"more": 1}])
def test_the_supervisor_compares_the_childs_receipt_with_its_own(walked, vp, monkeypatch, change):
    """The last check of a sealed generation: ``phase.json`` is what the supervisor makes of the same files."""
    g = walked.end["generations"]["C"][0]["generation"]
    with _around(vp), walked.walk:
        checks = Checks(walked.table)
        checks.check_generation(walked.run, "C", g)
        monkeypatch.setattr(run_checks, "read", lambda p: {**read(p), **(change if p.name == "phase.json" else {})})
        with pytest.raises(ValueError, match="phase receipt"):
            checks.check_generation(walked.run, "C", g)


def test_the_cards_memory_is_read_as_the_gate_reads_it(monkeypatch):
    asked = []
    monkeypatch.setattr(gpu_gate, "_run_smi", lambda args: asked.append(args) or "32607\n24576\n")
    assert CARD_MIB() == 24576
    assert asked == [["--query-gpu=memory.total", "--format=csv,noheader,nounits"]]


@pytest.mark.parametrize(("make", "visits", "value"), [(rt.after_a, "CE", ""), (rt.after_b, "C", "C"), (rt.after_h, "CE", "")])
def test_the_lines_that_repeat_the_base_have_limits_it_passes(monkeypatch, tmp_path, make, visits, value):
    seen: dict[str, list] = {"visits_shown": [], "value_mix_shown": []}
    for name, calls in seen.items():
        monkeypatch.setattr(vp_proofs, name, lambda *a, calls=calls: calls.append(a))
    table, loop = make(), tmp_path / "loop"
    (loop / "gen_0004/train").mkdir(parents=True)
    write(loop / "gen_0004/train/manifest.json", {"summary": {}, "config": {"settings": {"holdout_frac": 0.02}}})
    checks = Checks(table)
    checks._limits_admit_the_base({"loop": str(loop), "base": 4})
    assert [(a[0], a[2], a[3]) for a in seen["visits_shown"]] == [(x, table["base_settings"]["sims"], checks.t.lines[x].limits) for x in visits]
    assert [(a[0], a[1], a[3], a[5]) for a in seen["value_mix_shown"]] == [
        (x, 0.5, [loop / "gen_0003/collect", loop / "gen_0004/collect"], checks.t.lines[x].limits) for x in value]
    assert {a[1] for a in seen["visits_shown"]} == {loop / "gen_0004/collect"}


def test_a_parent_without_an_end_seal_is_refused_with_its_reason(vp, tmp_path):
    """A VP that stopped for good: another boundary needs code of its own."""
    stopped = tmp_path / vp.run.name
    shutil.copytree(vp.run, stopped)
    (stopped / "stopped.json").write_text("{}")
    with pytest.raises(ValueError, match="stopped parent"):
        _claim(vp, tmp_path / "x", rt.after_b(vp.probe), parent=stopped)

    class Gone(rt.Walk):
        def __enter__(self):
            (stopped / "end.json").unlink()
            return super().__enter__()

    with _around(vp), pytest.raises(ValueError, match="has no end seal: it stopped for good or is not finished"), Gone(tmp_path / "y", rt.after_b(vp.probe), stopped):
        pass


def test_a_parent_line_that_ended_early_is_refused(vp):
    end = read(vp.run / "end.json")
    pst = read(vp.run / "start.json")
    with _around(vp), pytest.raises(ValueError, match="parent line B"):
        vp_checks.line_boundary(vp.run, pst, {**end, "stopped": {"B": 4}}, "B", vp_checks)


def test_the_claim_needs_the_waiver_and_the_room(vp, tmp_path, capsys):
    with _around(vp), rt.Walk(tmp_path / "a", rt.after_b(vp.probe), vp.run) as w, patch.object(vn_control, "open_run", lambda si, argv, kind: (kind.CHECKS.RUN_PREFIX, kind.TAG)):
        assert w.command.claim(w.a, []) == ("WB", "RUN")
        said = capsys.readouterr().out
        assert "lines ['C', 'D'] from VP's {'C': 'B', 'D': 'B'} at {'C': 4, 'D': 4}; generations {'C': 2, 'D': 1}" in said
        assert "claim needs 120.0 GiB free" in said
        with patch.object(vn_control.shutil, "disk_usage", lambda path: SimpleNamespace(free=119 * GIB)), pytest.raises(ValueError, match=r"claim needs 120\.0 GiB free"):
            w.command.claim(w.a, [])
    with _around(vp), rt.Walk(tmp_path / "b", changed(rt.after_b(vp.probe), ("smoke_waived",), False), vp.run) as w, pytest.raises(ValueError, match="no waiver is recorded"):
        w.command.claim(w.a, [])


# ── The supervisor ─────────────────────────────────────────────────────────


class Made(rt.Walk):
    """The table's supervisor over made-up generations of a made-up parent. ``moves``: the nets' value by (line, generation), 0.1 where
    not given; ``says``: what the child of the control's generation 10 prints and how it exits, one entry a launch (without a word it
    ends before its gate); ``chain``: what a first
    link's start record holds of its line; ``wrong``: a generation's false resignations of 100 games played out."""

    def __init__(self, tmp: Path, table: dict, moves: dict | None = None, says: list[tuple[str, int]] | None = None, chain: dict | None = None,
                 wrong: dict[int, int] | None = None) -> None:
        parent = tmp / "VP-20261221"
        parent.mkdir(parents=True)
        (parent / "end.json").write_text("{}")
        super().__init__(tmp / "w", table, parent, child=self.generation, link=None if chain is None else 1)
        self.first = (table["control"], 10)
        self.says, self.asked = says or [], []
        one = {"source": table["parent"]["line"], "vk_source": "M", "base": 9, "loop": str(parent / "x/loop"), "w_wdl": 0.25, "history_ns": [], "history_lost_ns": [],
               "history_unrecorded": []}
        bound = {"kind": "VP", "run": str(parent), "end_sha256": "e", "decision": {}, "main_line": one["source"], "unread_arms": [], "origin": 9, "revision": "c",
                 "train_jsonl": "", "train_sha256": "", "syzygy": "", "lines": {x: dict(one) for x in table["lines"]}, **({} if chain is None else {"chain": chain})}

        def prepare(_self: Any, run: Path, _ready: Any = None) -> dict:
            for x in table["lines"]:
                for g in range(10):
                    (run / x / f"loop/gen_{g:04d}").mkdir(parents=True)
            (run / "prepared.json").write_text("{}")
            return {}

        def values(net: Path, *_: Any) -> Any:
            return np.zeros(4) + (moves or {}).get((net.parents[3].name, int(net.parent.parent.name[4:])), 0.1)

        from tests import test_vn as vnt

        self.patches += [patch.object(Checks, "parent_boundary", lambda *a: json.loads(json.dumps(bound))), patch.object(Checks, "settings_round_trip", lambda *a: None),
                         patch.object(Checks, "boundary_carry", lambda *a: None), patch.object(Checks, "shared_need_mib", lambda *a: 7000),
                         patch.object(Checks, "lineage_bytes", staticmethod(lambda parent: dict.fromkeys(parent["lines"], 1))), patch.object(Checks, "prepare", prepare),
                         patch.object(Checks, "verify_prepared", lambda *a, **kw: {"ok": 1}), patch.object(Checks, "check_generation", lambda _self, _run, x, g: vnt._row(x, g, (wrong or {}).get(g, 0))),
                         patch.object(vp_proofs, "values", values), patch.object(sys.modules["scripts.vp_control"], "sha", lambda p: sha(p) if p.exists() else "0")]

    def launch(self, si: dict, request: dict, log: Path, _reserve: int, _need: int) -> dict:
        if request["label"] == "{}-{}".format(*self.first):
            self.asked.append("--own-gpu" in request["argv"])
        return super().launch(si, request, log, _reserve, _need)

    def generation(self, run: Path, line: str, g: int) -> tuple[int, str]:
        d = run / line / f"loop/gen_{g:04d}"
        said, code = self.says.pop(0) if (line, g) == self.first and self.says else ("", 0)
        if code and not said:
            self.LOG = "Killed\n"  # before the gate let it in: no word of the gate, and no directory
            return code, said
        (d / "collect").mkdir(parents=True)
        (d / "collect/games.jsonl").write_text(json.dumps({"g": g}) + "\n")
        if code == 0:
            (d / "phase.json").write_text(json.dumps({"line": line, "g": g}))
        beside = rt.Walk.LOG.replace('"OK"', '"OK shared"').replace("phase: OK", "phase: OK shared")
        self.LOG = beside if said else rt.Walk.LOG  # what the launch log begins with
        return code, said


def _table(make: Any, **kw: Any) -> dict:
    return make(n=(4, 2), **kw)


@pytest.mark.parametrize(("make", "moves", "code", "stopped"), [
    # after B the table says whether the stop applies to the control: it then ends the run, and else it only reads
    (functools.partial(_table, rt.after_b, stops=True), {("C", 11): 1.1}, vm_control.EXIT_STOPPED, None),
    (functools.partial(_table, rt.after_b, stops=False), {("C", 11): 1.1}, 0, {}),
    (functools.partial(_table, rt.after_b, stops=True), {("D", 10): 1.1}, 0, {"D": 10}),
    (functools.partial(_table, rt.after_h), {("C", 11): 1.1}, 0, {}), (functools.partial(_table, rt.after_h), {("E", 10): 1.1}, 0, {"E": 10})])
def test_the_drift_stop_applies_as_the_table_says(tmp_path, make, moves, code, stopped):
    with Made(tmp_path, make(), moves) as w:
        assert w.start() == code
        if code:
            assert "value drift stop of the control: " in read(w.run / "stopped.json")["reason"]
            return
        end = read(w.run / "end.json")
        assert end["stopped"] == stopped
        assert w.recount()["stopped_lines"] == stopped
        assert "C" in {x for x, rows in end["generations"].items() for r in rows if "value_drift" in r}


def test_a_run_without_the_blend_reads_no_drift(tmp_path):
    table = _table(rt.after_h)
    table["lines"] = {"C": table["lines"]["C"], "D": rt._line(rt.BASE_H, {"sims": 400, "fast_sims": 64}, 2, (1.25, 3.0))}
    table["value_drift"], table["panel"]["order"] = None, ["D"]
    with Made(tmp_path, table) as w:
        assert w.start() == 0
        assert not any("value_drift" in r for rows in read(w.run / "end.json")["generations"].values() for r in rows)
        assert w.recount()["value_drift"] == []


def test_a_table_run_shares_the_card_and_pauses_when_its_memory_is_taken(tmp_path, capsys):
    """VP's rule under this child's markers: three pauses that count as no failure, then a start that asks for the card alone."""
    full = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB\n"
    with Made(tmp_path, _table(rt.after_b), says=[(full, 1)] * 3) as w:
        assert [w.start(), w.resume(), w.resume(), w.resume()] == [vm_control.EXIT_PAUSED] * 3 + [0]
        assert w.asked == [False, False, False, True]
        jobs = {j["name"]: (j["interrupted"], j["gpu"]["status"]) for j in read(w.run / "end.json")["jobs"] if j["name"].startswith("C-10_")}
        assert jobs == {**{f"C-10_a0{k}_0": ("gpu memory", "OK shared") for k in range(3)}, "C-10_a03_0": (None, "OK")}
        out = w.recount()
        assert (out["failed_ns"], out["interrupted_ns"] > 0) == (0, True)
    assert "paused: gpu memory" in capsys.readouterr().out


def test_the_supervisor_names_its_own_command_and_child(tmp_path):
    assert (run_control.CONTROL.is_file(), run_control.PHASE.is_file()) == (True, True)
    kind = run_control.Run.of(Checks(rt.after_b()))
    assert (kind.PHASE, kind.TOOL, kind.TAG, kind.GATE_PASSES) == (run_control.PHASE, "rl_run_phase", "RUN", ("OK", "OK shared"))
    assert run_control.Command.canonical("resume", "/p.json", "ab", "cd") == [
        "-IB", str(run_control.CONTROL), "resume", "--permit", "/p.json", "--sha256", "ab", "--start-sha256", "cd"]
    with pytest.raises(ValueError, match="no permit was read"):
        run_control.Command().plan_of({})
    with Made(tmp_path, _table(rt.after_b)) as w, patch.object(vn_control, "command", lambda this: this):
        assert isinstance(run_control.main(), run_control.Command)
        (tmp_path / "w/permit.json").chmod(0o644)
        (tmp_path / "w/permit.json").write_text("{}")
        with pytest.raises(ValueError, match="external permit digest"):
            w.command.authorization(w.permit, "0" * 64)


# ── The child ──────────────────────────────────────────────────────────────


def test_the_child_asks_the_gate_for_what_the_start_record_says(tmp_path, monkeypatch, capsys):
    (tmp_path / "start.json").write_text(json.dumps({"shared_need_mib": 7000}))
    asked: list = []
    monkeypatch.setattr(rl_run_phase, "require_gpu_idle", lambda tool, **kw: asked.append((tool, kw)) or SimpleNamespace(status="OK shared", readings={"foreign": ["x"]}))
    for name in (rl_run_phase.ENV_ALLOW, rl_run_phase.ENV_PASSED, rl_run_phase.ENV_TEST):
        monkeypatch.delenv(name, raising=False)
    with patch.dict("sys.modules"):
        sys.modules.pop("torch", None)
        rl_run_phase.gate(tmp_path)
        log = capsys.readouterr().out
        assert log == 'RUN_GPU {"foreign": ["x"], "status": "OK shared"}\nRUN_ADMITTED\n'
        assert vp_checks.gpu_state(log, "RUN") == {"status": "OK shared", "foreign": ["x"]}
        rl_run_phase.gate(tmp_path, share=False)
        for share in (True, False):  # the identity collect needs what it always needed, however little the run's own generations take
            rl_run_phase.gate(tmp_path, share=share, identity=True)
        assert asked == [("rl_run_phase", {"device": "cuda", "shared_need_mib": n}) for n in (7000, None, run_checks.IDENTITY_NEED_MIB, None)]
        (tmp_path / "start.json").write_text(json.dumps({"shared_need_mib": 30000}))
        rl_run_phase.gate(tmp_path, identity=True)
        assert asked[-1][1]["shared_need_mib"] == 30000
        capsys.readouterr()
        monkeypatch.setattr(rl_run_phase, "require_gpu_idle", lambda *a, **kw: SimpleNamespace(status="OK allowed", readings={}))
        with pytest.raises(ValueError, match="fresh GPU admission required"):
            rl_run_phase.gate(tmp_path)
        monkeypatch.setattr(rl_run_phase, "require_gpu_idle", lambda *a, **kw: (_ for _ in ()).throw(SystemExit(8)))
        with pytest.raises(SystemExit):
            rl_run_phase.gate(tmp_path)
        assert capsys.readouterr().out == "RUN_GATE_REFUSED\n"
        monkeypatch.setenv(rl_run_phase.ENV_ALLOW, "1")
        with pytest.raises(ValueError, match="fresh GPU check required"):
            rl_run_phase.gate(tmp_path)


def test_the_child_audits_by_the_table_of_its_run(monkeypatch, tmp_path):
    seen: list = []
    monkeypatch.setattr(run_table, "load", lambda name: {"WB": rt.after_b()}[name])
    monkeypatch.setattr(rl_vn_phase, "main", lambda *a, **kw: seen.append((a, kw)) or 0)
    monkeypatch.setattr(sys, "argv", ["child", "generation", "--run", str(tmp_path / "WB-20261231"), "--start-sha", "s"])
    assert rl_run_phase.main() == 0
    ((checks, phase, gate, _), kw), = seen
    assert (checks.RUN_PREFIX, phase, gate.func, gate.args, kw) == ("WB", checks.phase, rl_run_phase.gate, (tmp_path / "WB-20261231",), {"exit_after_receipt": True})
    monkeypatch.setattr(sys, "argv", ["child", "identity", "--run", str(tmp_path / "WB-20261231"), "--start-sha", "s"])
    assert rl_run_phase.main() == 0
    assert (seen[1][0][2].func, seen[1][0][2].args, seen[1][0][2].keywords) == (rl_run_phase._admits_the_identity, (tmp_path / "WB-20261231",), {})
    monkeypatch.setattr(sys, "argv", ["child", "generation", "--run"])
    with pytest.raises(ValueError, match="no --run"):
        rl_run_phase.main()


def test_supervisor_child_and_panel_start_without_torch():
    code = "import sys; from scripts import rl_run_block, rl_run_phase, run_control, run_panel, run_reading, run_table; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=run_control.ROOT, check=False).returncode == 0


# ── The panel and the operator ─────────────────────────────────────────────


def _panel(make: Any = rt.after_a, **edits: Any) -> run_panel.Panel:
    table = make()
    for k, x in edits.items():
        table["panel"][k] = x
    return run_panel.Panel(Checks(table))


def test_the_panel_plays_the_tables_lines_on_its_own_openings(monkeypatch):
    monkeypatch.setattr(vp_panel, "_inputs", lambda *a, **kw: (Path("/net.pt"), "n" * 64, Path("/m"), "t"))
    panel = _panel()
    assert (panel.CONTRASTS, panel.PARENT_LINE, panel.ON_POINT, panel.MIN_SEALED) == ([("D", "C"), ("E", "C")], "A", ("E",), {"D": 1, "E": 1})
    row = {"label": "n768_D-9_s100_c0", "line": "D", "generation": 9, "sims": 100, "rung": "n768", "chunk": 0}
    argv = panel.argv(Path("/r"), Path("/bank"), Path("/o/fixed"), {"syzygy": "/a:/b"}, row)
    said = dict(zip(argv[::2], argv[1::2], strict=False))
    table = rt.after_a()
    assert (said["--openings"], said["--openings-sha256"]) == ("/bank/openings/next.jsonl", table["panel"]["book"]["sha256"])
    assert (said["--pgn-event"], argv[-1]) == ("scratch-wa-fixed", "--share-gpu")
    assert (vp_panel.SHARES_GPU, run_panel.Panel.SHARES_GPU) == (False, True)
    assert said["--gumbel"].endswith("q_spread_floor=2.0")
    with pytest.raises(ValueError, match="must be named fixed"):
        panel.argv(Path("/r"), Path("/bank"), Path("/o/other"), {"syzygy": "/a:/b"}, row)


GAIN, AHEAD, BEHIND, HARM = ("CLEAR GAIN", 30), ("NO CLEAR GAIN", 9), ("NO CLEAR GAIN", -3), ("HARM", -40)


@pytest.mark.parametrize(("d", "e", "line", "basis", "on_top", "owner"), [
    # D needs a CLEAR GAIN, E qualifies on its point; the table's order is D, E
    (GAIN, GAIN, "D", "clear gain", ["E"], []), (GAIN, AHEAD, "D", "clear gain", ["E"], []), (GAIN, BEHIND, "D", "clear gain", [], []),
    (AHEAD, GAIN, "E", "clear gain", [], ["D"]), (AHEAD, AHEAD, "E", "point estimate", [], ["D"]), (AHEAD, BEHIND, "C", "no arm ahead", [], ["D"]),
    (HARM, AHEAD, "E", "point estimate", [], []), (BEHIND, BEHIND, "C", "no arm ahead", [], [])])
def test_the_next_main_line_by_the_tables_rule(d, e, line, basis, on_top, owner):
    arms = {x: {"verdict": word, "256": {"point": point}, "reported_100": "NO CLEAR GAIN"} for x, (word, point) in (("D", d), ("E", e))}
    panel = _panel()
    assert vp_panel.next_main_line(arms, (), panel) == (line, basis, on_top)
    assert vp_panel.owner_decides(arms, (), panel) == owner
    other = _panel(order=["E", "D"])
    if (d, e) == (GAIN, GAIN):  # the other order, and the arm that then follows needs its own CLEAR GAIN: the owner's question
        assert vp_panel.next_main_line(arms, (), other) == ("E", "clear gain", [])
        assert vp_panel.owner_decides(arms, (), other) == ["D"]
    assert vp_panel.next_main_line(arms, {line: 12}, panel)[0] != line or line == "C"


def test_a_decision_reports_its_own_lines_and_no_pooled_reading():
    arms = {x: {"verdict": "NO CLEAR GAIN", "256": {"point": 1.0}, "reported_100": "NO CLEAR GAIN"} for x in "DE"}
    start = {"ended": {}, "elapsed": {}, "host_losses": [], "origin": 9, "rejected": {}, "n": {}, "revision": "f" * 40}
    out = _panel().decision(arms, {"p": 1}, {}, start)
    assert (out["next_main_line"], out["reported"], out["openings"][0]) == ("E", {"progress": {"p": 1}}, "openings/next.jsonl")
    assert out["played_at"] == "f" * 40
    assert out["rule"]["decides"].startswith("256 simulations, arm minus C, ")
    assert (out["rule"]["min_sealed"], out["rule"]["on_point"]) == ({"D": 1, "E": 1}, ["E"])


def test_the_panels_command_is_chosen_by_the_runs_name(monkeypatch):
    monkeypatch.setattr(run_table, "load", lambda name: {"WB": rt.after_b()}[name])
    monkeypatch.setattr(vn_panel, "command", lambda this: (this.EVENT, "qualifies" in this.__doc__))
    monkeypatch.setattr(sys, "argv", ["panel", "times", "--run", "/x/WB-20261231", "--bank", "/b"])
    assert run_panel.main() == ("scratch-wb", True)
    monkeypatch.setattr(sys, "argv", ["panel", "times", "--run"])
    with pytest.raises(SystemExit, match="--run is needed"):
        run_panel.main()


def test_the_operator_checks_a_table_run_by_its_table(walked, vp, monkeypatch, capsys):
    with _around(vp), walked.walk:
        monkeypatch.setattr(sys, "argv", ["operator", "first", "--run", str(walked.run)])
        assert vp_operator.main() == 0
        rows = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
        assert [r["generation"] for r in rows] == [x for x in dict.fromkeys(walked.walk.launched) if x != "I"]
        assert all(r["passes"] for r in rows)
        seen: list = []
        monkeypatch.setattr(vp_operator.vo_operator, "before_permit", lambda a, checks, control, more: seen.append((checks.RUN_PREFIX, control.registered_start, control.claim_need, control.plan_of)))
        monkeypatch.setattr(vp_operator.vo_operator, "report", lambda out: 0)
        monkeypatch.setattr(sys, "argv", ["operator", "before-permit", "--run", str(walked.run), *(y for x in ("bank", "gpu-python", "vsc", "parent", "decision", "end-sha256", "decision-sha256")
                                                                                                    for y in (f"--{x}", "/x"))])
        assert vp_operator.main() == 0
        assert seen[0][0] == walked.table["name"]
        monkeypatch.setattr(sys, "argv", [x for x, before in zip(sys.argv, ["", *sys.argv], strict=False) if "decision" not in x + before])
        with pytest.raises(ValueError, match="only a chain's link goes without"):
            vp_operator.main()
