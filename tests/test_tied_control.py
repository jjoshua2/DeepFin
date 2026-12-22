"""CPU-only schedule, refusal and seal mutations. Neither GPU child is started."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from scripts import tied_control as c
from tests import late_writer


def test_endpoints():
    for remaining, n in [(27000, 12), (26999, 8), (23400, 8)]:
        assert c.horizon(remaining * c.NS) == n
    with pytest.raises(ValueError, match=r"less than"):
        c.horizon(23400 * c.NS - 1)
    si = {"wall": (c.END - 27000) * c.NS, "mono": 100}
    c.boundary(si, si["wall"], 100)
    for wall, mono, reserve in [
        (si["wall"], 99, 0),
        (si["wall"] + 4 * c.NS, 100, 0),
        (si["wall"], 100, 27000),
        ((c.END - 600) * c.NS, 100 + 26400 * c.NS, 600),
    ]:
        with pytest.raises(ValueError, match=r"clock|deadline"):
            c.boundary(si, wall, mono, reserve)


@pytest.mark.parametrize("n", [8, 12])
@pytest.mark.parametrize("ratio", [0.5, 0.8, 1.0, 1.1, 1.2, 1.5, 2.1, 3.5])
def test_equal_time(n, ratio):
    spans = {"M": [], "T": []}
    while line := c.next_line(n, spans):
        m, t = spans["M"], spans["T"]
        if len(m) < n and len(t) < 5 * n // 4:
            assert line == ("M" if sum(m) <= sum(t) else "T")
        spans[line].append(round(100 * (ratio if line == "T" else 1)))
        assert len(spans["T"]) <= 5 * n // 4
        assert len(spans["M"]) <= n
    t = spans["T"]
    k = c.select(n, spans, [0.01] * len(t))
    assert k["target_ns"] == n * 100
    assert k["K"] == min(range(1, len(t) + 1), key=lambda j: abs(j * t[0] - 100 * n))
    valid = sum(t) >= n * 100 and k["K"] >= 4 and abs(k["K"] * t[0] - 100 * n) <= 5 * n
    assert k["state"] == ("READ" if valid else "UNREAD")


def test_tie_threshold_and_inactive_ema():
    s = {"M": [100] * 8, "T": [100] * 7 + [60, 80]}
    assert c.select(8, s, [1e-4] * 9)["K"] == 8
    assert c.select(8, s, [-1e-4] * 9)["state"] == "READ"
    for gate in (float("nan"), 0, 0.000099):
        assert c.select(8, s, [0.1] * 7 + [gate, 0.01])["reasons"] == ["gate"]
    s["T"][-2:] = [59, 82]
    assert c.select(8, s, [0.1] * 9)["reasons"] == ["time"]
    assert 0 < c.safety([{"played_out": 293, "wrong": 4}]) < 0.006
    for n, w in ((0, 0), (100, 12), (100, -1)):
        with pytest.raises(ValueError, match=r"counts|false resignation"):
            c.safety([{"played_out": n, "wrong": w}])


@pytest.mark.parametrize("phase", [True, False])
def test_admission(phase):
    prefix = "gpu_gate: " + ("rl_tied_phase" if phase else "bt4_node_odds_match") + ": "
    ok = (
        prefix
        + "note: measurement\n"
        + prefix
        + "OK\n"
        + ("VTP_ADMITTED\n" if phase else "")
    )
    refused = (
        prefix
        + "REFUSED: busy\n"
        + prefix
        + "refused to start GPU work beside a running GPU job.\nVTP_GATE_REFUSED\n"
    )
    c.admission(ok, phase, 0)
    c.admission(refused, phase, 8)
    for log, code in (
        (ok, 8),
        (refused, 0),
        (refused, 1),
        (ok + refused, 8),
        ("", 8),
        ("", 0),
        (ok + ok, 0),
        (ok + "BUSY-GPU OVERRIDE", 0),
        (ok.replace("OK", "OK inherited"), 0),
        (ok.replace("OK", "OK no-gpu"), 0),
        (ok.replace("OK", "OK cpu-only"), 0),
    ):
        with pytest.raises(ValueError, match=r"refusal|failed child|override"):
            c.admission(log, phase, code)
    shared = ok.replace("OK", "OK shared")
    with pytest.raises(ValueError, match="failed child"):
        c.admission(shared, phase, 0)
    c.admission(shared, phase, 0, passes=("OK", "OK shared"))
    for log, code in ((ok + shared, 0), (shared, 8), (shared.replace("shared", "allowed"), 0)):
        with pytest.raises(ValueError, match=r"refusal|failed child|override"):
            c.admission(log, phase, code, passes=("OK", "OK shared"))


def test_job_trace(tmp_path):
    root = tmp_path / "jobs"
    root.mkdir()
    c.write(tmp_path / "start.json", {})
    c.write(tmp_path / "prepared.json", {})
    w = (c.END - 20000) * c.NS
    si = {"wall": w, "mono": 0, "run": str(tmp_path), "bank": str(tmp_path)}
    schedule = c.Schedule(si, False)
    request = {
        "label": "M248",
        "argv": ["stub"],
        "start": schedule.start_hash,
        "prepared": schedule.forks,
    }
    for i in (0, 1):
        path = root / f"M248_{i}.json"
        log = root / f"M248_{i}.log"
        if i:
            log.write_text("gpu_gate: rl_tied_phase: OK\nVTP_ADMITTED\n")
        else:
            log.write_text(
                "gpu_gate: rl_tied_phase: REFUSED: busy\ngpu_gate: rl_tied_phase: refused to start GPU work now\nVTP_GATE_REFUSED\n"
            )
        begin = (1 + 21 * i) * c.NS
        c.write(
            path,
            {
                "request": request,
                "wall": w + begin,
                "begin": begin,
                "end": begin + c.NS,
                "done": w + begin + c.NS,
                "code": 0 if i else 8,
                "log": c.sha(log),
            },
        )

    def execute():
        return c.Schedule(si, False).job("M248", ["stub"], tmp_path / "unused", True)

    assert execute() == c.NS
    final = root / "M248_1.json"
    row = c.read(final)
    for key, value in (
        ("begin", 21 * c.NS),
        ("end", 19 * c.NS),
        ("done", w + 45 * c.NS),
        ("code", 1),
        ("request", {**request, "label": "T248"}),
        ("log", "a" * 64),
    ):
        final.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError, match=r"job order|clock|launch|failed child"):
            execute()
    final.write_text(json.dumps(row))
    (root / "M248_1.log").write_text("changed")
    with pytest.raises(ValueError, match=r"unexpected launch"):
        execute()


def test_no_orphan(tmp_path):
    c.write(tmp_path / "start.json", {"pid": 12345, "run": str(tmp_path)})
    with (
        patch.object(c.os, "getppid", return_value=14343),
        pytest.raises(ValueError, match=r"wrong supervisor"),
    ):
        c.require_parent(tmp_path, "T", 245)


def test_record_and_recount_full_schedule(tmp_path, monkeypatch):
    """16 sealed phases plus 64 match requests using virtual children and clocks."""
    run = tmp_path / "run"
    a = {
        "bank": str(tmp_path / "bank"),
        "run": str(run),
        "gpu_python": "stub",
        "base": 5,
    }
    si = c.start(a, 99, (c.END - 25000) * c.NS, c.NS)
    run.mkdir()
    c.write(run / "start.json", si)
    c.write(run / "prepared.json", {})
    for folder in ("jobs", "cells"):
        (run / folder).mkdir()
    for line in c.LINES:
        for g in range(6):
            (run / line / "loop" / f"gen_{g:04d}").mkdir(parents=True)
    now = si["mono"]

    def launch(self, request, log, phase, reserve):
        nonlocal now
        argv = request["argv"]
        assert self.live
        assert request["prepared"] == c.sha(run / "prepared.json")
        assert argv[0] == "stub"
        if phase:
            assert reserve == 1200
            assert argv[2].endswith("/rl_tied_phase.py")
            line = argv[argv.index("--line") + 1]
            g = int(argv[argv.index("--generation") + 1])
            assert argv[-1] == c.sha(run / "start.json")
            gen = run / line / "loop" / f"gen_{g:04d}"
            gen.mkdir()
            c.write(gen / "phase.json", {"g": g})
            log.write_text("gpu_gate: rl_tied_phase: OK\nVTP_ADMITTED\n")
        else:
            assert reserve == 600
            assert argv[2].endswith("/bt4_node_odds_match.py")
            assert argv[-1] == request["label"]
            (run / "cells" / argv[-1]).mkdir()
            log.write_text("gpu_gate: bt4_node_odds_match: OK\n")
        begin = now + 2 * c.NS
        now = begin + (400 if phase else 150) * c.NS
        w = si["wall"] - si["mono"]
        return {
            "request": request,
            "wall": w + begin,
            "begin": begin,
            "end": now,
            "done": w + now,
            "code": 0,
            "log": c.sha(log),
        }

    monkeypatch.setattr(c.Schedule, "launch", launch)
    monkeypatch.setattr(c, "source", lambda *args: None)
    monkeypatch.setattr(c.tied_prepare, "verify", lambda *args: None)
    monkeypatch.setattr(
        c.tied_phase_checks,
        "check",
        lambda r, b, line, g: {
            "gate": 0.05 if line == "T" else None,
            "wrong": 3,
            "played_out": 300,
        },
    )
    monkeypatch.setattr(c, "verify_actor", lambda *args: None)
    monkeypatch.setattr(
        c.tied_matches,
        "plan",
        lambda *args: [{"label": f"cell_{i}"} for i in range(64)],
    )
    monkeypatch.setattr(
        c.tied_matches, "argv", lambda r, b, row: ["--label", row["label"]]
    )
    monkeypatch.setattr(
        c.tied_matches,
        "check",
        lambda r, b, row: c.write(r / "cells" / row["label"] / "DONE", row),
    )
    monkeypatch.setattr(c.tied_matches, "decide", lambda *args: {"word": "fixture"})
    data = c.Schedule(si, True).finish()
    end = run / "end.json"
    c.write(end, {**data, "wall": si["wall"] + now - si["mono"], "mono": now})
    seal = c.sha(end)
    result = c.recount(a, seal)
    assert result["word"] == "fixture"
    assert result["k"]["K"] == 8
    assert result["job_ns"] == 16000 * c.NS
    for path, msg in (
        (run / "cells/cell_7/DONE", "inconsistent execution"),
        (run / "T/loop/gen_0008/phase.json", "inconsistent execution"),
        (run / "k.json", "time selection"),
        (end, "external end seal"),
    ):
        original = path.read_bytes()
        path.write_bytes(b"{}")
        with pytest.raises(ValueError, match=msg):
            c.recount(a, seal)
        path.write_bytes(original)
    (run / "cells/more").mkdir()
    with pytest.raises(ValueError, match="cell roster"):
        c.recount(a, seal)


def test_interrupted_supervisor_stops_before_dispatch():
    with patch.object(c, "_interruptions", []):
        c.interrupted(c.signal.SIGTERM, None)
        with pytest.raises(ValueError, match="supervisor interrupted"):
            c.ready({})


def test_source_requires_both_native_builds(tmp_path):
    from chess_anti_engine.ext_build_record import record_path, write_record
    from scripts.check_c_extensions_fresh import EXTENSION_SPECS

    for spec in EXTENSION_SPECS:
        inputs = {}
        for name in spec.dependencies:
            source = tmp_path / name
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(name.encode())
            inputs[name] = c.sha(source)
        for abi in ("310", "313"):
            binary = tmp_path / (spec.module.replace(".", "/") + f".cpython-{abi}-x86_64-linux-gnu.so")
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_bytes(abi.encode())
            write_record(binary, module=spec.module, input_hashes=inputs)

    inventory = c.native_inventory(tmp_path)
    assert len(inventory) == 24
    for name in inventory:
        if name.endswith(".so"):
            path = tmp_path / name
            original = path.read_bytes()
            path.unlink()
            with pytest.raises(ValueError, match="native module roster"):
                c.native_inventory(tmp_path)
            path.write_bytes(original + b"bad")
            with pytest.raises(ValueError, match="native build"):
                c.native_inventory(tmp_path)
            path.write_bytes(original)

    (tmp_path / "setup.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="native build"):
        c.native_inventory(tmp_path)
    (tmp_path / "setup.py").write_bytes(b"setup.py")
    record = record_path(tmp_path / next(k for k in inventory if k.endswith(".so")))
    record.write_text(json.dumps({**c.read(record), "module": "wrong"}))
    with pytest.raises(ValueError, match="native build"):
        c.native_inventory(tmp_path)


# ── The launch log is final when it is hashed (real child, tests/late_writer.py) ──


def _live_schedule(tmp_path, monkeypatch, stop: bool):
    run = tmp_path / "run"
    (run / "jobs").mkdir(parents=True)
    c.write(run / "start.json", {})
    c.write(run / "prepared.json", {})
    si = {"wall": 0, "mono": 0, "run": str(run), "bank": str(tmp_path)}

    def ready(_si, _reserve=0):  # stands in for the stop marker: it appears once the child is up
        c.check(not (stop and late_writer.up(tmp_path)), "stop marker")

    monkeypatch.setattr(c, "ready", ready)
    monkeypatch.setattr(c, "boundary", lambda *a, **kw: None)
    return c.Schedule(si, True), run / "jobs/M248_0.log"


def test_finished_launch_records_the_exit_code_and_the_final_log(tmp_path, monkeypatch):
    s, log = _live_schedule(tmp_path, monkeypatch, False)
    request = {"label": "M248", "argv": late_writer.argv(tmp_path, "exit3")}
    rec = s.launch(request, log, True, 0)
    assert rec["code"] == 3
    assert late_writer.settled(log) == late_writer.FINAL_LOG
    assert rec["log"] == c.sha(log)
    assert rec["begin"] < rec["end"]


def test_stopped_launch_leaves_no_group_member_behind(tmp_path, monkeypatch):
    s, log = _live_schedule(tmp_path, monkeypatch, True)
    with pytest.raises(ValueError, match="stop marker"):
        s.launch({"label": "M248", "argv": late_writer.argv(tmp_path, "stay")}, log, True, 0)
    assert late_writer.helper_state(tmp_path) in ("Z", "X")
    assert log.read_text() == late_writer.FINAL_LOG
