"""Synthetic clocks, receipts, admission and roster. No subprocess or GPU."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts import head_timing as ht, head_timing_collect as collect, head_timing_games as games, tied_control


def results() -> list[dict]:
    return [
        dict(
            **r,
            elapsed_ns=99 if r["trimmed"] else 100,
            proof={"games": 200 if r["sims"] else 3840, "identity": "f" * 64},
        )
        for r in ht.roster()
    ]


def test_roster_and_exact_boundaries():
    rows = results()
    assert [r["label"] for r in rows] == [
        "0_0_M",
        "0_0_T",
        "100_0_M",
        "100_0_T",
        "256_0_T",
        "256_0_M",
        "256_1_M",
        "256_1_T",
        "100_1_T",
        "100_1_M",
        "100_2_T",
        "100_2_M",
        "256_2_M",
        "256_2_T",
        "0_1_T",
        "0_1_M",
        "256_3_T",
        "256_3_M",
        "100_3_M",
        "100_3_T",
    ]
    rows[3]["elapsed_ns"] = rows[4]["elapsed_ns"] = 101
    assert ht.score(rows)["word"] == "FAST"
    for i in (1, 14, 16, 19):
        rows[i]["elapsed_ns"] = 100
        assert ht.score(rows)["word"] == "NO SCREEN PASS"
        rows[i]["elapsed_ns"] = 99
    rows[1]["elapsed_ns"] = 999
    rows[6]["proof"]["identity"] = "a" * 64
    assert ht.score(rows)["word"] == "DIFFERENT"
    for bad in (rows[:-1], rows[::-1], rows[1:] + rows[:1]):
        with pytest.raises(ValueError, match=r"roster|order"):
            ht.score(bad)
    rows[0]["trimmed"] = 0
    with pytest.raises(ValueError, match=r"order"):
        ht.score(rows)


def test_refusals(monkeypatch):
    p = "gpu_gate: head_timing: "
    refusal = p + "REFUSED: fixture\n" + p + "refused to start GPU work beside a running GPU job."
    ht.check_gate(refusal, 0, 8)
    ht.check_gate(p + "note: read\n" + p + "OK", 0, 0)
    for text, code in (
        (p + "OK inherited", 0),
        (p + "OK no-gpu", 0),
        (p + "OK", 8),
        (refusal, 0),
        (p + "OK", False),
        (p + "OK\nBUSY-GPU OVERRIDE", 0),
        ("", 8),
        (refusal + "\n" + p + "OK", 8),
    ):
        with pytest.raises(ValueError, match=r"gate|admission|refusal"):
            ht.check_gate(text, 0, code)
    with pytest.raises(ValueError, match=r"admission"):
        ht.check_gate(p + "OK", 100, 0)
    for k in ("CUDA_VISIBLE_DEVICES", "CAE_ALLOW_BUSY_GPU", "CAE_GPU_GATE_PASSED", "CAE_GPU_GATE_TEST"):
        with monkeypatch.context() as m:
            m.setenv(k, "")
            with pytest.raises(ValueError, match=r"unsafe"):
                ht.unmarked()


def test_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(ht.shutil, "disk_usage", lambda _: SimpleNamespace(free=30 * 2**30))
    monkeypatch.setattr(ht, "clock", lambda: [ht.END * ht.NS - 16 * ht.NS, 20])
    a = {"run": str(tmp_path), "bank": str(tmp_path), "begin": [ht.END * ht.NS - 16 * ht.NS - 10, 10]}
    ht.clear(a, 15)
    with pytest.raises(ValueError, match=r"deadline"):
        ht.clear(a, 16)
    for bad in ([1, 1], [2.0, 2], [2, 2 * ht.NS + 2]):
        with pytest.raises(ValueError, match=r"clock"):
            ht.interval([1, 1], json.loads(json.dumps(bad)))
    for name in ("STOP", "STOP_ALL", "PAUSE", "run_VLRQ/loop/PAUSE"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        with pytest.raises(ValueError, match=r"operator stop"):
            ht.clear(a, 15)
        p.unlink()
    monkeypatch.setattr(ht, "_STOP", [15])
    with pytest.raises(ValueError, match=r"stop or"):
        ht.clear(a, 15)


@pytest.mark.parametrize("fresh", [False, True])
def test_end_to_end_and_replay(tmp_path, monkeypatch, capsys, fresh):
    root = tmp_path.resolve()
    bank, run, permit, prior = (
        root / k for k in ("bank", "VSC-20261216" if fresh else "VSH-20261216", "permit", "prior")
    )
    bank.mkdir()
    rev = "a" * 40
    ht.write(
        prior,
        {
            "experiment": "V1P" if fresh else "VTP",
            "vsh_verified": True,
            "vsh_seal": "82128a48c4e889525e5e270bfe2c00d208957291661af3489ef2c653b6894546",
            "reviewed": rev,
            "supervisor_exited": True,
            "gpu_released": True,
        },
    )
    ht.write(
        permit,
        {
            "run": str(run),
            "bank": str(bank),
            "native": {},
            "revision": rev,
            "gpu_python": "unused",
            "prior": str(prior),
            "prior_sha256": ht.sha(prior),
        },
    )
    monkeypatch.setattr(tied_control, "source", lambda _: None)
    monkeypatch.setattr(ht.shutil, "disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    monkeypatch.setattr(ht.signal, "signal", lambda *_: None)
    monkeypatch.setattr(ht, "unmarked", lambda: None)
    ticks = iter(range(1, 500))

    def clock():
        t = next(ticks) * 30 * ht.NS
        return [t, t]

    monkeypatch.setattr(ht, "clock", clock)

    def flags(_bank, _dest, _i, trim, *_s):
        return ["--device", "cuda"] + (["--search-heads-only"] if trim else [])

    monkeypatch.setattr(games, "argv", flags)
    monkeypatch.setattr(collect, "argv", lambda *a: ["collect", *flags(*a)])

    def receipt(*_a):
        return {"games": 3840, "wall_s": 25}

    monkeypatch.setattr(collect, "quick_check", receipt)
    monkeypatch.setattr(collect, "check", lambda *a: dict(**receipt(*a), identity="b" * 64, content_sha256="c" * 64))
    monkeypatch.setattr(games, "check", lambda *_: {"games": 200, "identity": "d" * 64, "wall_s": 28})

    def launch(_a, req, log):
        dest = run / req["label"]
        refused = log.name == ("0_2_M_0.log" if fresh else "0_0_M_0.log")
        if not refused:
            dest.mkdir()
        name = "head_timing" if req["collect"] else "bt4_node_odds_match"
        log.write_text(
            "gpu_gate: "
            + name
            + ": "
            + ("REFUSED: test\ngpu_gate: head_timing: refused to start GPU work" if refused else "OK")
        )
        return {"request": req, "begin": clock(), "end": clock(), "code": 8 if refused else 0, "log": ht.sha(log)}

    monkeypatch.setattr(ht, "launch", launch)
    monkeypatch.setattr(ht.time, "sleep", lambda _: None)
    args = [str(ht.SCRIPT), "run", "--permit", str(permit), "--sha256", ht.sha(permit)]
    monkeypatch.setattr(sys, "orig_argv", ["unused", "-IB", *args])
    monkeypatch.setattr(sys, "argv", args)
    assert ht.main() == 0
    end = run / "end.json"
    digest = capsys.readouterr().out.strip()
    assert digest == ht.sha(end)
    with pytest.raises(FileExistsError):
        ht.main()

    def replay(pin):
        monkeypatch.setattr(sys, "argv", [args[0], "verify", *args[2:], "--end-sha256", pin])
        return ht.main()

    assert replay(digest) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["word"] == "NO SCREEN PASS"
    assert len(report["trace"]) == (17 if fresh else 21)
    with pytest.raises(ValueError, match=r"external seal"):
        replay("0" * 64)
    stray = Path(run / "unexpected")
    stray.touch()
    with pytest.raises(ValueError, match=r"inventory"):
        replay(digest)
    stray.unlink()
    old = ht.read(end)
    old["results"][0]["proof"] = {}
    end.write_text(json.dumps(old))
    with pytest.raises(ValueError, match=r"output changed"):
        replay(ht.sha(end))
    (run / ("0_9_M_0.log" if fresh else "256_3_M_0.log")).write_text("different")
    with pytest.raises(ValueError, match=r"job identity"):
        replay(ht.sha(end))


def test_fresh_collection_roster_and_boundaries():
    assert ht.collection_only(Path("VSC-20261216"))
    assert not ht.collection_only(Path("VSH-20261216"))
    with pytest.raises(ValueError, match="run name"):
        ht.collection_only(Path("other"))
    rows: list[dict] = [dict(**entry, elapsed_ns=100, proof={"games": 3840, "identity": "e" * 64})
                        for entry in ht.roster(True)]
    assert [r["label"] for r in rows] == [
        "0_2_M",
        "0_2_T",
        "0_3_T",
        "0_3_M",
        "0_4_T",
        "0_4_M",
        "0_5_M",
        "0_5_T",
        "0_6_T",
        "0_6_M",
        "0_7_M",
        "0_7_T",
        "0_8_M",
        "0_8_T",
        "0_9_T",
        "0_9_M",
    ]
    new = [r for r in rows if r["trimmed"]]
    assert [collect.SEEDS[r["index"]] for r in new] == list(range(2026121601, 2026121609))
    for i, r in enumerate(new):
        r["elapsed_ns"] = [90, 92, 93, 96, 98, 99, 99, 111][i]
    assert ht.score(rows, True)["word"] == "FAST"
    new[4]["elapsed_ns"] = 99
    assert ht.score(rows, True)["word"] == "NO SCREEN PASS"
    new[4]["elapsed_ns"] = 97
    new[5]["elapsed_ns"] = 100
    assert ht.score(rows, True)["word"] == "NO SCREEN PASS"
    new[6]["proof"]["identity"] = "f" * 64
    assert ht.score(rows, True)["word"] == "DIFFERENT"
    with pytest.raises(ValueError, match="incomplete"):
        ht.score(rows)
    with pytest.raises(ValueError, match="order"):
        ht.score(rows[::-1], True)
