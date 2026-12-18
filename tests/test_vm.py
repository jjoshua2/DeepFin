"""CPU-only VM checks: the parent boundary and its permit, the pin accepted at the fork only, the copied lineage,
the schedule, the disk pause and the health line. No GPU child and no supervisor process is started; every
manifest is synthetic. The launch tests at the end start real (tiny, CPU-only) children of their own and
signal nothing themselves: only the supervisor's guarded group signal reaches the group it started.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import NamedTuple
from pathlib import Path

import pytest

from scripts import vm_checks, vm_control
from scripts.tied_prepare import sha, tree, write

PARENT_REV, OWN_REV = "a" * 40, "b" * 40
ARCH = {"_schema_version": 20, "num_layers": 8, "embed_dim": 256}
LR = vm_checks.LR
OPT = {"base_lrs": [LR, LR], "param_group_lr": [LR, LR], "peak_lr": LR, "lr_floor": LR}


def _train_settings(w_wdl: float) -> dict:
    return {"lr": LR, "value_head_lr_mult": 0.5, "value_game_weighting": "sqrt", "w_wdl": w_wdl, "presentations": 2,
            "weight_average_decay": 0.996, "lr_schedule": "flat", "optimizer_state": "continue",
            "reapply_optimizer_hparams": True}


COLLECT_SETTINGS = {"search_heads_only": True, "games": 3840, "syzygy": "/tb/a:/tb/b"}


def _file(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return sha(path)


def _generation(loop: Path, g: int, rev: str, w_wdl: float, openings: dict) -> None:
    """One sealed generation with every output inventory() reads, its manifests binding each digest."""
    gen = loop / f"gen_{g:04d}"
    col, tr = gen / "collect", gen / "train"
    shards = {name: _file(col / "shards" / name, f"{name}{g}") for name in ("shard_0.npz", "shard_0.meta.npz")}
    c_out = {"games": {"path": str(col / "games.jsonl"), "sha256": _file(col / "games.jsonl", f"games{g}")},
             "starts": {"path": str(col / "starts.txt"), "sha256": _file(col / "starts.txt", f"starts{g}")},
             "shards": {"path": str(col / "shards"), "sha256": tree(shards)}}
    _file(col / "stats.json", "{}")
    diag = {name: {"path": str(loop / name / f"through_gen_{g:04d}.{ext}"),
                   "sha256": _file(loop / name / f"through_gen_{g:04d}.{ext}", f"{name}{g}")}
            for name, ext in (("dup_sketch", "npz"), ("openings_seen", "npy"))}
    write(col / "manifest.json", {
        "generation": g, "stage": "collect", "git": {"sha": rev, "dirty": False}, "outputs": c_out,
        "diagnostics_files": diag, "inputs": {"train_openings": openings},
        "config": {"arch": ARCH, "settings": COLLECT_SETTINGS, "dataclasses": {"opening": {"opening_fen_list_path": "x"}}}})
    files = {"model": "model.pt", "model_avg": "model_avg.pt", "weight_average_state": "weight_average_state.pt",
             "presented": "presented.npz", "snapshot_125_model": "snapshots/step_125/model.pt",
             "snapshot_125_metrics": "snapshots/step_125/metrics.json"}
    t_out = {k: {"path": str(tr / f), "sha256": _file(tr / f, f"{k}{g}{rev}")} for k, f in files.items()}
    _file(tr / "snapshots/step_125/snapshot.json", "{}")
    _file(tr / "metrics.json", "{}")
    write(tr / "manifest.json", {
        "generation": g, "stage": "train", "git": {"sha": rev, "dirty": False}, "outputs": t_out,
        "config": {"arch": ARCH, "settings": _train_settings(w_wdl), "realised": {"optimizer": OPT}}})


class Parent(NamedTuple):
    run: Path
    end: int
    permit: dict


def _parent(tmp: Path, kind: str = "VLW", line: str = "M", base: int = 1, n: int = 2) -> Parent:
    """A sealed parent run: generations 1..base+n of ``line``; its last generation carries phase.json."""
    run = (tmp / f"{kind}-20261218").resolve()
    loop = run / line / "loop"
    w = vm_checks.VLW_W_WDL[line] if kind == "VLW" else 0.1
    openings = {"path": str(tmp / "train.jsonl"), "sha256": _file(tmp / "train.jsonl", "openings")}
    for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json"):
        _file(loop / name, name)
    for g in range(1, base + n + 1):
        _generation(loop, g, PARENT_REV, w, openings)
    st = {"base": base, "N": n, "revision": PARENT_REV, "mult": 0.5, "weighting": "sqrt",
          "lr": {line: LR}, "w_wdl": {line: w}}
    write(run / "start.json", st)
    b = base + n
    gen = loop / f"gen_{b:04d}"
    write(gen / "phase.json", {"line": line, "generation": b, "start_sha": sha(run / "start.json"),
                               "collect_sha": sha(gen / "collect/manifest.json"),
                               "train_sha": sha(gen / "train/manifest.json")})
    rows = [{"generation": g, "seal": "x"} for g in range(base + 1, b)] + [{"generation": b, "seal": sha(gen / "phase.json")}]
    write(run / "end.json", {"start": sha(run / "start.json"), "stopped": {}, "generations": {line: rows}})
    decision = None
    if kind == "VLW":
        decision = {"file": str(tmp / "decision.json"), "sha256": _file(tmp / "decision.json", "{}")}
    permit = {"run": str(run), "end_sha256": sha(run / "end.json"), "line": line, "decision": decision,
              "unread_continue_m": None}
    return Parent(run, b, permit)


class Usage(NamedTuple):
    total: int
    used: int
    free: int


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Free disk and memory are set here, never read from the host: CI runners differ."""
    box = {"disk": 2**50, "mem_kib": 2**40}
    monkeypatch.setattr(vm_checks.shutil, "disk_usage", lambda p: Usage(0, 0, box["disk"]))
    monkeypatch.setattr(vm_control, "mem_available_kib", lambda: box["mem_kib"])
    return box


@pytest.fixture
def winner(monkeypatch):
    """The VLW decision's recounted winner (the recount itself is vlw_h2h's, tested there)."""
    box = {"winner": "M"}
    monkeypatch.setattr(vm_checks, "decision_winner", lambda run, decision: box["winner"])
    return box


# ── Parent and permit ──────────────────────────────────────────────────────


@pytest.mark.usefixtures("winner")
def test_vlw_parent_boundary_names_the_winners_generation(tmp_path):
    p = _parent(tmp_path)
    out = vm_checks.parent_boundary(p.permit)
    assert (out["kind"], out["line"], out["base"], out["w_wdl"], out["revision"]) == ("VLW", "M", 3, 0.25, PARENT_REV)
    gen = p.run / "M/loop/gen_0003"
    assert out["raw"] == sha(gen / "train/model.pt")
    assert out["seal"] == sha(gen / "phase.json")
    assert out["train_jsonl"] == str(tmp_path / "train.jsonl")
    assert out["syzygy"] == "/tb/a:/tb/b"


def test_parent_refused_unless_the_decision_names_the_line(tmp_path, winner):
    p = _parent(tmp_path)
    winner["winner"] = "W"
    with pytest.raises(ValueError, match="winner is not the permitted line"):
        vm_checks.parent_boundary(p.permit)


@pytest.mark.parametrize(("winner_", "line", "override", "ok"), [
    ("M", "M", None, True), ("W", "W", None, True), ("W", "M", None, False), ("M", "W", None, False),
    ("M", "M", "reason", False),  # an override with a decided winner is refused
    (None, "M", None, False), (None, "M", "  ", False), (None, "W", "rerun was UNREAD", False),
    (None, "M", "256-sim cell UNREAD after its one rerun", True),
])
def test_unread_decision_permits_only_m_with_a_reason(winner_, line, override, ok):
    assert vm_checks.permitted_line(winner_, line, override) is ok


def _decision() -> dict:
    """The shape of a VLW decision: counts, flags, strings, a null, and float standard errors and interval ends."""
    cell = {"games": 500, "pairs": 250, "valid": True, "refused": None, "pentanomial": [20, 60, 90, 55, 25],
            "score": 0.487, "score_se": 0.020057747954644538, "elo": -9.03, "elo_se": 13.955637315734565}
    return {"cells": {"g252_256": cell, "g253_256": dict(cell, score_se=0.019919920001129653)},
            "pooled": {"256": {"elo": -8.522325312304984, "se": 7.155724349314564,
                               "ci95": [-22.54754503696153, 5.502894412351562]}},
            "decision": {"winner": "M", "status": "chosen, not resolved", "elo": -8.522325312304984,
                         "ci95": [-22.54754503696153, 5.502894412351562]},
            "reported_only": "100 sims and calibration"}


def _edit(d: dict, path: tuple, change) -> dict:
    """A deep copy of d with the leaf at path replaced by change(leaf)."""
    out = json.loads(json.dumps(d))
    at = out
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = change(at[path[-1]])
    return out


FLOAT_LEAVES = [("cells", "g252_256", "score_se"), ("cells", "g252_256", "elo_se"), ("pooled", "256", "se"),
                ("pooled", "256", "ci95", 0), ("decision", "ci95", 1)]


def _recounted(monkeypatch, tmp_path, stored: dict, recount: dict) -> Path:
    """A stored decision file beside a reader that recounts `recount` (the reader itself is tested in test_vlw_h2h)."""
    from scripts import vlw_h2h

    monkeypatch.setattr(vlw_h2h, "read_all", lambda out, run, openings: recount)
    path = tmp_path / "h2h/decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=1, sort_keys=True))
    return path


@pytest.mark.parametrize("leaf", FLOAT_LEAVES)
def test_decision_recount_accepts_a_last_digit_float_difference(monkeypatch, tmp_path, leaf):
    """The 2026-12-18 launch refusal: a file written under Python 3.10, recounted under 3.13, differs only in the
    last digit of standard errors and interval ends (relative difference about 1e-15)."""
    stored = _decision()
    recount = _edit(stored, leaf, lambda v: v * (1 + 1e-15))
    assert recount != stored  # the old exact comparison refused this
    assert vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, stored, recount)) == "M"


def test_decision_recount_accepts_an_identical_recount_and_an_unread_one(monkeypatch, tmp_path):
    stored = _decision()
    assert vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, stored, _decision())) == "M"
    unread = _edit(stored, ("decision",), lambda v: {"winner": None, "status": "UNREAD"})
    assert vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, unread, unread)) is None


@pytest.mark.parametrize("leaf", FLOAT_LEAVES)
def test_decision_recount_refuses_a_real_float_difference(monkeypatch, tmp_path, leaf):
    stored = _decision()
    recount = _edit(stored, leaf, lambda v: v * (1 + 1e-6))
    with pytest.raises(ValueError, match="decision does not recount"):
        vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, stored, recount))


def _without(d: dict, key: str) -> dict:
    return {k: v for k, v in d.items() if k != key}


@pytest.mark.parametrize(("path", "change"), [
    (("decision", "winner"), lambda v: "W"),                      # a differing winner
    (("decision", "winner"), lambda v: None),
    (("decision", "status"), lambda v: "resolved"),
    (("cells", "g252_256", "games"), lambda v: v + 1),            # a differing count
    (("cells", "g253_256", "pentanomial", 2), lambda v: v - 1),
    (("cells", "g252_256", "valid"), lambda v: False),
    (("cells", "g252_256", "refused"), lambda v: "seed"),
    (("cells", "g252_256"), lambda v: _without(v, "elo_se")),     # a missing key
    (("cells",), lambda v: _without(v, "g253_256")),
    (("cells", "g252_256"), lambda v: dict(v, extra=1)),          # an extra key
    (("decision",), lambda v: dict(v, note="x")),
    (("pooled", "256", "ci95"), lambda v: [*v, 0.0]),             # a longer list
    (("cells", "g252_256", "score"), lambda v: 0.0),              # zero is not close to anything but zero
    (("cells", "g252_256", "elo"), lambda v: -v),
    # Types are never mixed: JSON keeps int, float and bool apart, so a count that became a float is a difference.
    (("cells", "g252_256", "games"), float),                     # 500 against 500.0
    (("cells", "g252_256", "valid"), lambda v: 1),                # True against 1
    (("cells", "g252_256", "pairs"), lambda v: True),
    (("cells", "g252_256", "refused"), lambda v: False),          # null against False
    (("cells", "g252_256", "score_se"), str),
    (("pooled", "256", "se"), lambda v: math.nan),
])
def test_decision_recount_refuses_every_other_difference(monkeypatch, tmp_path, path, change):
    """Each difference is refused whichever side holds it: in the recount, or in the stored file."""
    stored = _decision()
    changed = _edit(stored, path, change)
    assert not vm_checks.same_decision(changed, stored)
    assert not vm_checks.same_decision(stored, changed)
    for a, b in ((stored, changed), (changed, stored)):
        with pytest.raises(ValueError, match="decision does not recount"):
            vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, a, b))


def test_zero_recounts_only_against_zero(monkeypatch, tmp_path):
    """The float tolerance is relative only: no absolute tolerance lets a tiny nonzero value pass for zero."""
    assert vm_checks.same_decision({"e": 0.0}, {"e": 0.0})
    assert not vm_checks.same_decision({"e": 0.0}, {"e": 1e-300})
    assert not vm_checks.same_decision({"e": 1e-300}, {"e": 0.0})
    assert not vm_checks.same_decision({"e": 0.0}, {"e": 1e-13})
    zero = _edit(_decision(), ("cells", "g252_256", "elo"), lambda v: 0.0)
    tiny = _edit(zero, ("cells", "g252_256", "elo"), lambda v: 1e-300)
    for stored, recount in ((zero, tiny), (tiny, zero)):
        with pytest.raises(ValueError, match="decision does not recount"):
            vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, stored, recount))


def test_recount_is_compared_after_the_same_json_round_trip(monkeypatch, tmp_path):
    """The reader may hold a tuple where the stored file, read back from JSON, holds a list: the same value."""
    stored = _decision()
    recount = _decision()
    recount["pooled"]["256"]["ci95"] = tuple(recount["pooled"]["256"]["ci95"])
    recount["decision"]["ci95"] = tuple(recount["decision"]["ci95"])
    assert not vm_checks.same_decision(recount, stored)  # compared raw, a tuple is not a list
    assert vm_checks.decision_winner(tmp_path, _recounted(monkeypatch, tmp_path, stored, recount)) == "M"


def test_nan_never_recounts_and_infinities_compare_exactly():
    assert not vm_checks.same_decision({"se": math.nan}, {"se": math.nan})
    assert vm_checks.same_decision({"se": math.inf}, {"se": math.inf})
    assert not vm_checks.same_decision({"se": math.inf}, {"se": -math.inf})


def test_vm_parent_has_one_line_and_no_decision(tmp_path):
    p = _parent(tmp_path, kind="VM", line="V")
    out = vm_checks.parent_boundary(p.permit)
    assert (out["kind"], out["base"], out["w_wdl"]) == ("VM", 3, 0.1)
    bad = dict(p.permit, decision={"file": "/d.json", "sha256": "0"})
    with pytest.raises(ValueError, match="one line"):
        vm_checks.parent_boundary(bad)


@pytest.mark.usefixtures("winner")
@pytest.mark.parametrize("case", ["end seal", "stopped", "line stopped", "w_wdl", "lr", "pin"])
def test_parent_refusals(tmp_path, case):
    p = _parent(tmp_path)
    permit = dict(p.permit)
    gen = p.run / "M/loop/gen_0003"
    if case == "end seal":
        permit["end_sha256"] = "0" * 64
    elif case == "stopped":
        write(p.run / "stopped.json", {})
    elif case == "line stopped":
        end = json.loads((p.run / "end.json").read_text())
        end["stopped"] = {"M": 3}
        (p.run / "end.json").write_text(json.dumps(end))
        permit["end_sha256"] = sha(p.run / "end.json")
    else:
        t = json.loads((gen / "train/manifest.json").read_text())
        if case == "w_wdl":
            t["config"]["settings"]["w_wdl"] = 0.1  # M's line must carry 0.25
        elif case == "lr":
            t["config"]["settings"]["lr"] = 0.0005
        else:
            t["git"]["sha"] = OWN_REV
        (gen / "train/manifest.json").write_text(json.dumps(t))
        ph = json.loads((gen / "phase.json").read_text())
        ph["train_sha"] = sha(gen / "train/manifest.json")
        (gen / "phase.json").write_text(json.dumps(ph))
        end = json.loads((p.run / "end.json").read_text())
        end["generations"]["M"][-1]["seal"] = sha(gen / "phase.json")
        (p.run / "end.json").write_text(json.dumps(end))
        permit["end_sha256"] = sha(p.run / "end.json")
    with pytest.raises(ValueError, match=r"parent|seal|stopped|recipe|producer"):
        vm_checks.parent_boundary(permit)


def test_run_path_must_be_private_and_named(tmp_path):
    tmp_path = tmp_path.resolve()
    bank, parent = tmp_path / "bank", tmp_path / "VLW-20261218"
    parent.mkdir()
    bank.mkdir()
    assert vm_control.private_run(tmp_path / "VM-20261219", bank, parent)
    assert not vm_control.private_run(tmp_path / "VLW-20261219", bank, parent)
    assert not vm_control.private_run(parent / "VM-20261219", parent, parent)
    assert not vm_control.private_run(bank / "VM-20261219", bank, parent)


# ── Fork and pin ───────────────────────────────────────────────────────────


def _vm_run(tmp: Path, p: Parent) -> Path:
    boundary = vm_checks.parent_boundary(p.permit)
    run = (tmp / "VM-20261219").resolve()
    run.mkdir()
    write(run / "start.json", {"run": str(run), "parent": boundary, "base": boundary["base"], "N": vm_checks.N,
                               "line": "V", "revision": OWN_REV, "lr": {"V": LR}, "mult": 0.5,
                               "w_wdl": {"V": boundary["w_wdl"]}, "weighting": "sqrt",
                               "train_jsonl": boundary["train_jsonl"], "train_sha256": boundary["train_sha256"],
                               "pid": 10, "wall": 0, "mono": 0, "boot": "b", "permit": "/p.json", "pin": "ab",
                               "bank": str(tmp), "gpu_python": "/py"})
    return run


@pytest.mark.usefixtures("winner")
def test_prepare_copies_the_boundary_with_its_state_and_never_links(tmp_path):
    p = _parent(tmp_path)
    run = _vm_run(tmp_path, p)
    receipt = vm_checks.prepare(run)
    loop = run / "V/loop"
    assert receipt["raw"] == sha(p.run / "M/loop/gen_0003/train/model.pt")
    for rel in ("gen_0003/train/model.pt", "gen_0003/train/weight_average_state.pt", "gen_0003/collect/shards/shard_0.npz",
                "dup_sketch/through_gen_0003.npz", "openings_seen/through_gen_0003.npy", "gen_0002/train/presented.npz"):
        assert sha(loop / rel) == sha(p.run / "M/loop" / rel)
        assert os.stat(loop / rel).st_ino != os.stat(p.run / "M/loop" / rel).st_ino
    assert not (loop / "gen_0003/phase.json").exists()  # the parent's seal stays in the parent
    assert not (loop / "gen_0002/train/model.pt").exists()  # only the boundary carries nets
    assert vm_checks.verify_prepared(run)["inventory_sha256"] == receipt["inventory_sha256"]
    # A copy replaced by a link to the parent's file is caught.
    target = loop / "gen_0003/train/model.pt"
    target.unlink()
    os.link(p.run / "M/loop/gen_0003/train/model.pt", target)
    with pytest.raises(ValueError, match="linked to the parent"):
        vm_checks.verify_prepared(run)


@pytest.mark.usefixtures("winner")
def test_parent_extra_file_at_the_boundary_is_refused(tmp_path):
    p = _parent(tmp_path)
    _file(p.run / "M/loop/gen_0003/train/stray.pt", "x")
    with pytest.raises(ValueError, match="extra parent files"):
        vm_checks.inventory(p.run / "M/loop", 3)


def _own_generation(run: Path, g: int, rev: str) -> None:
    tr = run / "V/loop" / f"gen_{g:04d}/train"
    outs = {k: {"path": str(tr / f), "sha256": _file(tr / f, f"{k}{g}")}
            for k, f in (("model", "model.pt"), ("model_avg", "model_avg.pt"),
                         ("weight_average_state", "weight_average_state.pt"))}
    write(tr / "manifest.json", {"generation": g, "stage": "train", "git": {"sha": rev, "dirty": False},
                                 "outputs": outs, "config": {"arch": ARCH, "settings": _train_settings(0.25)}})


@pytest.mark.usefixtures("winner")
def test_parent_pin_is_accepted_for_the_fork_boundary_only(tmp_path):
    p = _parent(tmp_path)
    run = _vm_run(tmp_path, p)
    vm_checks.prepare(run)
    phase = vm_checks.VmPhase(run, "V", 4)  # its parent is the fork boundary, built at the parent's pin
    assert phase.prev.name == "gen_0003"
    assert phase.w_wdl == 0.25
    assert phase.lr == LR
    assert phase.heads_only
    assert phase.train == _train_settings(0.25)
    assert phase.collect == COLLECT_SETTINGS
    assert phase.dataclasses["opening"]["opening_fen_list_path"] == str(run / "V/loop/gen_0004/collect/starts.txt")
    _own_generation(run, 4, PARENT_REV)
    with pytest.raises(ValueError, match="unexpected git"):
        vm_checks.VmPhase(run, "V", 5)
    (run / "V/loop/gen_0004/train/manifest.json").unlink()
    _own_generation(run, 4, OWN_REV)
    assert vm_checks.VmPhase(run, "V", 5).parents["model"] == sha(run / "V/loop/gen_0004/train/model.pt")
    with pytest.raises(ValueError, match="outside registered generation range"):
        vm_checks.VmPhase(run, "V", 3 + vm_checks.N + 1)


# ── Schedule, disk, budget, health ─────────────────────────────────────────


def test_plan_is_identity_then_ninety_six_generations():
    jobs = vm_control.plan(255)
    assert vm_checks.N == 96
    assert len(jobs) == 97
    assert jobs[0] == {"label": "I", "kind": "identity"}
    assert [j["label"] for j in jobs[1:3]] == ["V256", "V257"]
    assert jobs[-1]["label"] == "V351"


def test_claim_disk_and_budget():
    need = vm_control.claim_bytes(255)
    # 96 x 640 MiB + identity 300 MiB + copy 5 GiB + 10 GiB floor
    assert need == 96 * 640 * 2**20 + 300 * 2**20 + 5 * 2**30 + 10 * 2**30
    assert 75 * 2**30 < need < 76 * 2**30
    assert vm_control.BUDGET_S == 96 * 3600


def test_low_disk_pauses_against_the_next_job_only(monkeypatch, tmp_path, host):
    free = {"bytes": 11 * 2**30}
    monkeypatch.setattr(vm_control.shutil, "disk_usage", lambda p: Usage(0, 0, free["bytes"]))
    si = {"run": str(tmp_path), "bank": str(tmp_path), "stop_all": str(tmp_path / "STOP_ALL"),
          "pause": str(tmp_path / "PAUSE"), "deadline": 10**30}
    att = {"wall": 0, "mono": 0}
    monkeypatch.setattr(vm_control, "boundary", lambda *a, **k: None)
    gen = vm_control.JOB_BYTES["generation"]
    # 11 GiB free holds one more generation over the 10 GiB floor, though not the 60 GiB still to come.
    assert vm_control.stop_reason(si, att, 0, gen) is None
    free["bytes"] = 10 * 2**30 + gen - 1
    assert vm_control.stop_reason(si, att, 0, gen) == "disk"
    with pytest.raises(vm_control.Interrupted):  # a resumable pause (exit 75), never a terminal stop
        vm_control.halt("disk")
    free["bytes"] = vm_control.CHILD_FLOOR
    assert vm_control.stop_reason(si, att) == "disk"  # while a child runs
    free["bytes"] = 2**50
    host["mem_kib"] = vm_control.MEMORY_KIB - 1
    assert vm_control.stop_reason(si, att, 0, gen) == "memory"  # also a resumable pause
    with pytest.raises(vm_control.Interrupted):
        vm_control.halt("memory")


def test_health_line_carries_the_cheap_values():
    row = {k: i for i, k in enumerate(vm_control.HEALTH)} | {"ns": 5, "other": 1}
    out = vm_control.health(row, 3 * 2**30)
    assert set(out) == {*vm_control.HEALTH, "ns", "free_gib"}
    assert out["free_gib"] == 3.0


def test_canonical_commands_name_the_vm_supervisor():
    argv = vm_control.canonical("resume", "/p.json", "ab", "cd")
    assert argv[1].endswith("scripts/vm_control.py")
    assert argv[-2:] == ["--start-sha256", "cd"]
    roster, fields = vm_control.ROSTER, vm_checks.PARENT_FIELDS
    assert roster == {"run", "bank", "revision", "native", "gpu_python", "vsc", "parent"}
    assert fields == {"run", "end_sha256", "line", "decision", "unread_continue_m"}


def test_settings_from_the_parent_pin_must_round_trip():
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import collect, learn

    ts = learn.recorded_settings(learn.TrainSettings())
    cs = collect.CollectSettings(games=3840).recorded_settings()
    vm_checks.settings_round_trip({"config": {"settings": cs}}, {"config": {"settings": ts}})
    missing = dict(ts)
    missing.pop(next(k for k in asdict(learn.TrainSettings()) if k in missing))  # a field added since the pin
    with pytest.raises(ValueError, match="train settings changed"):
        vm_checks.settings_round_trip({"config": {"settings": cs}}, {"config": {"settings": missing}})


OK_LOG = "gpu_gate: rl_vm_phase: OK\nVM_ADMITTED\n"
REFUSED_LOG = ("gpu_gate: rl_vm_phase: REFUSED: busy\ngpu_gate: rl_vm_phase: refused to start GPU work now\n"
               "VM_GATE_REFUSED\n")


def test_replay_accepts_refusal_then_success_on_the_vm_schedule(tmp_path):
    run = tmp_path / "VM-20261219"
    for name in ("jobs", "identity", "attempts", "aside"):
        (run / name).mkdir(parents=True)
    si = {"run": str(run), "bank": str(tmp_path), "permit": "/p.json", "pin": "ab", "pid": 10, "wall": 0, "mono": 0,
          "boot": "b", "deadline": 10**6 * vm_control.NS, "gpu_python": "/py", "base": 255}
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    write(run / "attempts/00.json", {"k": 0, "pid": 10, "wall": 0, "mono": 0, "boot": "b", "start": sha(run / "start.json"),
                                     "argv": vm_control.canonical("run", "/p.json", "ab"), "aside": []})
    s = vm_control.Run(si, False)
    spec = s.plan[1]
    assert spec["label"] == "V256"
    assert s.argv(spec)[2:4] == [str(vm_control.PHASE), "generation"]
    ns = vm_control.NS
    for i, (begin, code, log) in enumerate(((1, 8, REFUSED_LOG), (31, 0, OK_LOG))):
        name = f"V256_a00_{i}"
        (run / "jobs" / f"{name}.log").write_text(log)
        write(run / "jobs" / f"{name}.json", {
            "request": s.request(spec, 0), "wall": begin * ns, "begin": begin * ns, "end": (begin + 10) * ns,
            "done": (begin + 10) * ns, "code": code, "log": sha(run / "jobs" / f"{name}.log"), "interrupted": None,
            "attempt": 0})
    replay = vm_control.Run(si, False)
    assert replay.job(1) == 10 * ns
    assert [r["code"] for r in replay.trace] == [8, 0]
    assert vm_control.first_unsealed(run) == replay.plan[0]  # the identity job is still open


def test_dispatch_needs_only_the_next_job():
    gen, ident = vm_control.plan(255)[1], vm_control.plan(255)[0]
    assert vm_control.dispatch_need(gen, True) == 640 * 2**20
    assert vm_control.dispatch_need(gen, False) == 640 * 2**20 + vm_control.PREPARE_BYTES
    assert vm_control.dispatch_need(ident, False) == 300 * 2**20


@pytest.mark.usefixtures("winner")
def test_carried_diagnostics_survive_the_runs_own_prune(tmp_path):
    """Generation B+2's collect prunes the copied boundary diagnostics; the full verify and the resume walk still
    pass, and V<B+1>'s pre-collect check binds the copies to the boundary manifest's digests."""
    from chess_anti_engine.simple_rl.collect import OPENINGS_SEEN_DIR
    from chess_anti_engine.simple_rl.dup_sketch import prune

    p = _parent(tmp_path)  # boundary B = 3
    run = _vm_run(tmp_path, p)
    receipt = vm_checks.prepare(run)
    loop = run / "V/loop"
    assert set(receipt["diagnostics"]) == {"dup_sketch/through_gen_0003.npz", "openings_seen/through_gen_0003.npy"}
    vm_checks.check_carried_diagnostics(run)  # what V4's child runs before its collect
    # The collect's own pruning at generation B+2 = 5 (collect.generation_stats): keep generation 4 onward.
    for g in (4, 5):
        (loop / "dup_sketch" / f"through_gen_{g:04d}.npz").write_text(str(g))
        (loop / OPENINGS_SEEN_DIR / f"through_gen_{g:04d}.npy").write_text(str(g))
    prune(loop, keep_from=4)
    for old in (loop / OPENINGS_SEEN_DIR).glob("through_gen_*.npy"):
        if int(old.stem.rsplit("_", 1)[1]) < 4:
            old.unlink()
    assert not (loop / "dup_sketch/through_gen_0003.npz").exists()
    assert vm_checks.verify_prepared(run) == receipt  # the full rehash, as every resume and verify runs it
    si = json.loads((run / "start.json").read_text())
    for name in ("jobs", "identity", "attempts", "aside"):
        (run / name).mkdir()
    write(run / "attempts/00.json", {"k": 0, "pid": 10, "wall": 0, "mono": 0, "boot": "b", "start": sha(run / "start.json"),
                                     "argv": vm_control.canonical("run", "/p.json", "ab"), "aside": []})
    assert vm_control.Run(si, False).prepared() == receipt  # the resume walk's fork check


@pytest.mark.usefixtures("winner")
def test_carried_diagnostics_must_match_the_boundary_manifest(tmp_path):
    p = _parent(tmp_path)
    run = _vm_run(tmp_path, p)
    vm_checks.prepare(run)
    (run / "V/loop/dup_sketch/through_gen_0003.npz").write_text("rebuilt elsewhere")
    with pytest.raises(ValueError, match="carried diagnostics"):
        vm_checks.check_carried_diagnostics(run)


# ── The launch log is final when it is hashed ──────────────────────────────

# The child of the 2026-12-18 run in miniature. The leader starts a helper in its own process group that ignores
# SIGTERM/SIGINT, shares the launch log and learns of the leader's end only from a closed pipe: the exit condition of
# Python's multiprocessing resource tracker, which then wrote its "leaked semaphore objects" warning.
LEADER = """
import os, subprocess, sys, time
mode, helper = sys.argv[1], sys.argv[2]
r, w = os.pipe()
subprocess.Popen([sys.executable, helper, mode, str(r)], pass_fds=[r])
os.close(r)
print("leader up", flush=True)
while not os.path.exists("helper_ready"):
    time.sleep(0.01)
open("leader_ready", "w").close()
if mode == "exit":
    sys.exit(0)
time.sleep(60)
"""
HELPER = """
import os, signal, sys, time
mode, r = sys.argv[1], int(sys.argv[2])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
with open("helper_pid", "w") as f:
    f.write(str(os.getpid()))
open("helper_ready", "w").close()
os.read(r, 1)  # returns at end of file: the leader is gone
time.sleep(0.3)
print("late line from the helper", flush=True)
if mode == "stay":
    time.sleep(4)  # holds the log open; bounded so that a failing run leaves nothing behind
    print("second late line", flush=True)
"""


def _live_launch(tmp_path, monkeypatch, mode: str):
    """Run.launch on a real child. The stop is a stand-in for the marker: it arrives once the child is up."""
    run = tmp_path / "VM-20261219"
    for name in ("jobs", "identity", "attempts", "aside"):
        (run / name).mkdir(parents=True)
    si = {"run": str(run), "bank": str(tmp_path), "permit": "/p.json", "pin": "ab", "pid": 10, "wall": 0, "mono": 0,
          "boot": "b", "deadline": 10**6 * vm_control.NS, "gpu_python": "/py", "base": 255}
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    write(run / "attempts/00.json", {"k": 0, "pid": 10, "wall": 0, "mono": 0, "boot": "b", "start": sha(run / "start.json"),
                                     "argv": vm_control.canonical("run", "/p.json", "ab"), "aside": []})
    (tmp_path / "leader.py").write_text(LEADER)
    (tmp_path / "helper.py").write_text(HELPER)
    argv = [sys.executable, str(tmp_path / "leader.py"), mode, str(tmp_path / "helper.py")]
    monkeypatch.setattr(vm_control.Run, "argv", lambda self, spec: argv)
    stop = None if mode == "exit" else "marker"
    monkeypatch.setattr(vm_control, "stop_reason",
                        lambda *a, **kw: stop if (run / "leader_ready").exists() else None)
    s = vm_control.Run(si, True)
    spec = s.plan[1]
    path, log = run / "jobs/V256_a00_0.json", run / "jobs/V256_a00_0.log"
    rec = s.launch(s.request(spec, 0), log, 0, 0)
    write(path, rec)
    return s, spec, path, rec, log


def _settled(log: Path) -> str:
    """The log once the helper's late line is in it (it is already there unless the hash was taken early)."""
    limit = time.monotonic() + 10
    while "late line" not in log.read_text() and time.monotonic() < limit:
        time.sleep(0.05)
    return log.read_text()


def test_stopped_launch_records_the_final_log_and_replays(tmp_path, monkeypatch):
    """The 2026-12-18 resume failure, ``ValueError: VTP fork: log changed``: a marker stopped the child, the log was
    hashed at the leader's exit, and a group member that ignores SIGTERM wrote to the log afterwards."""
    s, spec, path, rec, log = _live_launch(tmp_path, monkeypatch, "stop")
    assert (rec["code"], rec["interrupted"]) == (-15, "marker")
    assert _settled(log) == "leader up\nlate line from the helper\n"
    assert rec["log"] == sha(log)
    assert s.accept(spec, path, rec, 0, {}) is False  # resumable: the replay accepts its own record


def test_finished_launch_records_the_final_log(tmp_path, monkeypatch):
    """The same late writer behind a child that exits 0 by itself."""
    _, _, _, rec, log = _live_launch(tmp_path, monkeypatch, "exit")
    assert (rec["code"], rec["interrupted"]) == (0, None)
    assert _settled(log) == "leader up\nlate line from the helper\n"
    assert rec["log"] == sha(log)


def test_stopped_launch_kills_a_group_member_that_stays(tmp_path, monkeypatch):
    """A member that neither obeys SIGTERM nor finishes is killed with its group before the log is hashed."""
    _, _, _, rec, log = _live_launch(tmp_path, monkeypatch, "stay")
    helper = int((log.parent.parent / "helper_pid").read_text())
    stat = Path(f"/proc/{helper}/stat")
    state = stat.read_text().rpartition(")")[2].split()[0] if stat.exists() else "X"  # looked at, never signalled
    assert state in ("Z", "X")
    assert rec["log"] == sha(log)
    assert log.read_text() == "leader up\nlate line from the helper\n"
