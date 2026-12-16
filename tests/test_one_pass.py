"""One-pass supervisor replay, no children, test fixtures only."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import one_pass as op


def setup_panel(root, monkeypatch):
    run = root / "V1P-20261216"
    permit = root / "permit.json"
    bank, vtp = root / "bank", root / "VTP-20261216"
    bank.mkdir()
    vtp.mkdir()
    plan = {
        "run": str(run),
        "bank": str(bank),
        "vtp": str(vtp),
        "revision": "d" * 40,
        "gpu_python": "unused",
        "vtp_end": "e" * 64,
        "prior": "receipt",
        "prior_sha256": "f" * 64,
        "native": {},
    }
    op.write(permit, plan)
    args = [str(op.ROOT / "scripts/one_pass.py"), "run", "--permit", str(permit), "--sha256", op.sha(permit)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(sys, "orig_argv", ["unused", "-IB", *args])
    monkeypatch.setattr(op.signal, "signal", lambda *_: None)
    monkeypatch.setattr(op.shutil, "disk_usage", lambda _: SimpleNamespace(free=15 * 2**30))
    monkeypatch.setattr(op.ht, "unmarked", lambda: None)
    monkeypatch.setattr(op.ht, "clear", lambda *_: None)
    monkeypatch.setattr(op.tied_control, "source", lambda *_: None)
    monkeypatch.setattr(op, "prior", lambda *_: None)
    ts = iter(range(1, 200))

    def clock():
        t = next(ts) * op.NS * 22
        return [t, t]

    monkeypatch.setattr(op, "clock", clock)
    rows = [{"label": f"c{i}", "generation": 254 + i // 8, "sims": 100, "line": "T"} for i in range(32)]
    monkeypatch.setattr(op.games, "schedule", lambda *_: rows)

    def export(_a, _rows, _live):
        return {str(i): {"sha256": "a" * 64, "source_sha256": "b" * 64} for i in range(254, 258)}

    monkeypatch.setattr(op, "actors", export)
    monkeypatch.setattr(op.games, "argv", lambda *_: ["--device", "cuda", "--checkpoint-sha256", "a" * 64])

    def launch(_a, req, log):
        if log.name == "c0_0.log":
            text = "REFUSED: test\ngpu_gate: bt4_node_odds_match: refused to start GPU work"
            code = 8
        else:
            text = "OK"
            code = 0
            (run / "cells" / req["label"]).mkdir()
        log.write_text("gpu_gate: bt4_node_odds_match: " + text)
        return {"begin": clock(), "end": clock(), "request": req, "log": op.sha(log), "code": code}

    monkeypatch.setattr(op.ht, "launch", launch)
    monkeypatch.setattr(op.time, "sleep", lambda _: None)

    def check(*_):
        return {"one": {"wall_s": 12.5, "checkpoint_sha256": "a" * 64}, "two": {"checkpoint_sha256": "b" * 64}}

    monkeypatch.setattr(op.games, "check", check)
    monkeypatch.setattr(op.games, "score", lambda checks: {"word": "fixture", "n": len(checks)})
    return run, op.authorize(permit, op.sha(permit))


def test_recount_and_mutations(tmp_path, monkeypatch):
    run, plan = setup_panel(tmp_path.resolve(), monkeypatch)
    op.main()
    end = run / "end.json"
    digest = op.sha(end)
    result = op.verify(plan, digest)
    assert result["n"] == 32
    assert [j["code"] for j in result["trace"]] == [8] + [0] * 32
    with pytest.raises(FileExistsError):
        op.main()
    with pytest.raises(ValueError, match="end seal"):
        op.verify(plan, "0" * 64)
    with pytest.raises(ValueError, match="start identity"):
        op.verify(dict(plan, revision="f" * 40), digest)
    with monkeypatch.context() as m:
        m.setattr(op.games, "argv", lambda *_: ["--device", "cuda", "--checkpoint-sha256", "c" * 64])
        with pytest.raises(ValueError, match="actor request"):
            op.verify(plan, digest)
    altered = op.read(end)
    altered["checks"][5]["one"]["wall_s"] = 13.5
    end.write_text(op.json.dumps(altered))
    with pytest.raises(ValueError, match="panel changed"):
        op.verify(plan, op.sha(end))
    log = run / "c9_0.log"
    log.write_text("different")
    with pytest.raises(ValueError, match="request or log"):
        op.verify(plan, op.sha(end))


def test_start_bounds(tmp_path, monkeypatch):
    run, plan = setup_panel(tmp_path.resolve(), monkeypatch)
    with pytest.raises(ValueError, match="permit"):
        op.authorize(Path(plan["permit"]), "0" * 64)
    monkeypatch.setattr(op, "clock", lambda: [(op.END - op.WINDOW) * op.NS + 1, 1])
    with pytest.raises(ValueError, match="entry"):
        op.main()
    assert not run.exists()
