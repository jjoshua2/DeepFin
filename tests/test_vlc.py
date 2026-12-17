"""CPU-only VLC checks: realised rates, multiplier, weighting and heads-only; schedule, resume and identity.

No GPU child and no supervisor process is started. Records and manifests are synthetic or come
from tiny CPU trainers.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.simple_rl import learn
from scripts import tied_matches, vlc_checks, vlc_control, vlc_matches
from scripts.tied_phase_checks import heads_only_realised
from scripts.tied_prepare import sha, write
from tests.simple_rl_helpers import tiny_model_config

Q = vlc_checks.Q_LR


def _q_optimizer(lr: float = Q) -> dict:
    return {
        "base_lrs": [lr, lr],
        "lr_floor": lr,
        "peak_lr": lr,
        "param_group_lr": [lr, lr],
        "lr_schedule": {"class": "CosineAnnealingWarmRestarts", "T_0": 10**9, "eta_min": lr, "warmup_steps": 500},
        "param_group_table": [{"lr": lr, "params": 110}, {"lr": lr, "params": 161}],
        "grad_clip": {"mode": "zclip"},
    }


def _q247_train() -> dict:
    settings = {"lr": Q, "value_head_lr_mult": 0.25, "w_wdl": 0.25, "reapply_optimizer_hparams": True}
    return {"config": {"settings": settings, "realised": {"optimizer": _q_optimizer()}}}


def _phase(line: str, generation: int = 248, weighting: str = "sqrt") -> vlc_checks.VlcPhase:
    """A VlcPhase carrying only what the rate and weighting checks read."""
    phase = object.__new__(vlc_checks.VlcPhase)
    t = _q247_train()
    phase.line, phase.g, phase.weighting = line, generation, weighting
    phase.lr, phase.w_wdl = vlc_checks.LR[line], vlc_checks.W_WDL[line]
    phase.train = vlc_checks.train_settings(t, line, weighting)
    phase.optimizer = vlc_checks.realised_optimizer(t, phase.lr)
    phase.continued = vlc_checks.continue_record(line, generation)
    return phase


def _realised(line: str, generation: int = 248) -> tuple[dict, dict, dict]:
    """The manifest fragments a correct generation of ``line`` records."""
    lr = vlc_checks.LR[line]
    # set_peak_lr rescales by a ratio: the last bit may differ.
    lr_bits = lr * (1 + 2e-16)
    t = {"config": {"realised": {"optimizer": _q_optimizer(lr_bits)}}}
    s = {"realised_lr_param_groups": [lr_bits, lr], "optimizer_continue_check": vlc_checks.continue_record(line, generation)}
    head = {"final_effective_lr": [lr * 0.5] * 2, "peak_effective_lr": [lr_bits * 0.5] * 2}
    return t, s, head


@pytest.mark.parametrize("line", ["M", "L", "W"])
def test_rates_pass_only_when_realised(line):
    phase = _phase(line)
    phase.check_rates(*_realised(line), 0.5)
    t, s, head = _realised(line)
    ignored = "M" if line == "L" else "L"  # another line's rate: accepted and not applied
    other = vlc_checks.LR[ignored]
    mutants = [
        ("groups", lambda t, s, h: s.update(realised_lr_param_groups=[other, other])),
        ("one group", lambda t, s, h: s.update(realised_lr_param_groups=[vlc_checks.LR[line], other])),
        ("scheduler bases", lambda t, s, h: t["config"]["realised"]["optimizer"].update(base_lrs=[other, other])),
        ("eta_min", lambda t, s, h: t["config"]["realised"]["optimizer"]["lr_schedule"].update(eta_min=other)),
        ("floor", lambda t, s, h: t["config"]["realised"]["optimizer"].update(lr_floor=other)),
        ("head lr", lambda t, s, h: h.update(final_effective_lr=[vlc_checks.LR[line] * 0.25] * 2)),
        ("head peak", lambda t, s, h: h.update(peak_effective_lr=[vlc_checks.LR[line]] * 2)),
        ("restore", lambda t, s, h: s.update(optimizer_continue_check=vlc_checks.continue_record(ignored, 248))),
    ]
    for name, mutate in mutants:
        if name == "restore" and line in ("M", "W"):
            # M at the fork and L after it share the "nothing differed" record; M's rate is Q247's.
            continue
        t, s, head = _realised(line)
        mutate(t, s, head)
        with pytest.raises(ValueError, match="unexpected"):
            phase.check_rates(t, s, head, 0.5)
    with pytest.raises(ValueError, match="configured rates"):
        phase.check_rates(*_realised(line), 0.25)


def test_l_reapplies_only_at_the_fork():
    fork = vlc_checks.continue_record("L", 248)
    assert fork["reapplied"] is True
    assert set(fork["differed"]) == {"peak_lr", "lr_floor"}
    for line, g in (("L", 249), ("M", 248), ("M", 271)):
        assert vlc_checks.continue_record(line, g) == {"reapplied": False, "differed": {}, "group_differed": []}
    phase = _phase("L", 249)
    t, s, head = _realised("L", 249)
    phase.check_rates(t, s, head, 0.5)
    s["optimizer_continue_check"] = fork
    with pytest.raises(ValueError, match="unexpected reapplied"):
        phase.check_rates(t, s, head, 0.5)


def test_settings_carry_every_change():
    t = _q247_train()
    for line in ("M", "L", "W"):
        out = vlc_checks.train_settings(t, line, "sqrt")
        assert out["lr"] == vlc_checks.LR[line]
        assert out["w_wdl"] == vlc_checks.W_WDL[line]
        assert out["value_head_lr_mult"] == 0.5
        assert out["value_game_weighting"] == "sqrt"
        changed = {k for k in out if out[k] != t["config"]["settings"].get(k)}
        assert changed == ({"lr"} if line == "L" else set()) | ({"w_wdl"} if line == "W" else set()) | {
            "value_head_lr_mult", "value_game_weighting"}
    for other in ("position", "game"):  # VGM's verdict fixed sqrt (#2029)
        with pytest.raises(ValueError, match="line or weighting"):
            vlc_checks.train_settings(t, "M", other)


def test_permit_accepts_only_sqrt(tmp_path):
    """authorization refuses a permit naming any weighting but sqrt, before reading anything else."""
    evidence = tmp_path / "evidence.json"
    evidence.write_text("{}")
    (tmp_path / "bank").mkdir()
    (tmp_path / "VSC-20261216").mkdir()
    (tmp_path / "VSC-20261216/end.json").write_text("{}")  # not VSC's seal: a sqrt permit gets this far
    for weighting, ok in (("sqrt", True), ("position", False)):
        permit = tmp_path / f"permit_{weighting}.json"
        permit.write_text(json.dumps({"run": str(tmp_path / "VLC-20261217"), "bank": str(tmp_path / "bank"),
                                      "revision": "r",
                                      "native": {}, "gpu_python": "/py", "weighting": weighting,
                                      "weighting_evidence": {"file": str(evidence), "sha256": sha(evidence)},
                                      "vsc": str(tmp_path / "VSC-20261216")}))
        with patch.object(vlc_control.tc, "source", lambda a: None), \
                pytest.raises(ValueError, match="VSC evidence" if ok else "unregistered weighting"):
            vlc_control.authorization(permit, sha(permit))


@pytest.mark.parametrize("weighting", ["sqrt"])
def test_settings_objects_record_what_they_run(weighting):
    """The recorded settings round-trip through TrainSettings: an omitted key would fall back to the default."""
    base = learn.recorded_settings(learn.TrainSettings(device="cpu"))
    base.update(lr=Q, value_head_lr_mult=0.25, w_wdl=0.25, reapply_optimizer_hparams=True)
    t = {"config": {"settings": base}}
    recorded = vlc_checks.train_settings(t, "L", weighting)
    ts = learn.TrainSettings(**recorded)
    ts.validate()
    assert (ts.lr, ts.value_head_lr_mult, ts.value_game_weighting) == (1e-4, 0.5, weighting)
    assert learn.recorded_settings(ts) == recorded
    dropped = {k: v for k, v in recorded.items() if k != "value_game_weighting"}
    if weighting == "sqrt":  # accepted without the key, the run would silently weight by position
        assert learn.recorded_settings(learn.TrainSettings(**dropped)) != recorded


def _weighting(scheme: str = "sqrt", g: int = 248) -> dict:
    return {"value_game_weighting": {
        "scheme": scheme, "exponent": 0.5, "value_rows": 1000, "games": 100, "realised_mean_weight": 1.00001,
        "realised_weight_range": [0.3, 2.1], "verification": {str(g - 1): {}, str(g): {}}}}


def test_weighting_must_be_realised():
    _phase("M").check_train_extra(_weighting())
    mutants = [
        ("missing", {}),
        ("position scheme", _weighting("position")),
        ("flat weights", {"value_game_weighting": dict(_weighting()["value_game_weighting"],
                                                       realised_weight_range=[1.0, 1.0])}),
        ("wrong window", _weighting(g=249)),
        ("no rows", {"value_game_weighting": dict(_weighting()["value_game_weighting"], value_rows=0)}),
    ]
    for _name, summary in mutants:
        with pytest.raises((ValueError, KeyError)):
            _phase("M").check_train_extra(summary)


def test_heads_only_must_be_realised():
    heads_only_realised({"search_heads_only_realised": True}, True)
    heads_only_realised({}, False)
    for worker, expected in (({}, True), ({"search_heads_only_realised": False}, True),
                             ({"search_heads_only_realised": True}, False)):
        with pytest.raises(ValueError, match="heads-only"):
            heads_only_realised(worker, expected)
    assert vlc_checks.collect_settings({"config": {"settings": {"sims": 100}}}) == {
        "sims": 100, "search_heads_only": True}


def _tiny(lr: float, mult: float, tmp: Path | None = None):
    settings = learn.TrainSettings(device="cpu", lr=lr, value_head_lr_mult=mult, reapply_optimizer_hparams=True,
                                   mirror_prob=0.0, lr_schedule="flat", optimizer="nadamw", warmup_steps=0)
    trainer = learn.build_trainer(tiny_model_config(), settings, log_dir=None)
    if tmp is not None:
        trainer.save(tmp)
    return settings, trainer


@pytest.mark.parametrize("line", ["M", "L"])
def test_tiny_trainer_realises_the_registered_rates(tmp_path, line):
    """The real restore path: a Q-rate checkpoint, then each line's settings and the 0.5 multiplier."""
    ckpt = tmp_path / "q.pt"
    _, q = _tiny(Q, 0.25, ckpt)
    q_record = learn.realised_optimizer(q)
    settings, trainer = _tiny(vlc_checks.LR[line], 0.5)
    check = learn.continue_optimizer(trainer, ckpt, settings)
    scale = learn.attach_value_head_lr(trainer, settings)
    head = learn.value_head_lr_record(trainer, settings, scale)
    record = learn.realised_optimizer(trainer)
    phase = _phase(line)
    phase.optimizer = vlc_checks.realised_optimizer({"config": {"realised": {"optimizer": q_record}}}, phase.lr)
    for key in ("grad_clip",):
        record[key] = phase.optimizer[key]
    summary = {"realised_lr_param_groups": [float(g["lr"]) for g in trainer.opt.param_groups],
               "optimizer_continue_check": {k: check[k] for k in ("reapplied", "differed", "group_differed")}}
    phase.check_rates({"config": {"realised": {"optimizer": record}}}, summary, head, 0.5)
    # The multiplier is a step hook: not installed, the head would train at the full rate.
    none = learn.value_head_lr_record(trainer, settings, None)
    with pytest.raises(ValueError, match="final_effective_lr"):
        phase.check_rates({"config": {"realised": {"optimizer": record}}}, summary, none, 0.5)


def test_tiny_trainer_ignored_rate_is_caught(tmp_path):
    """Mutant: the restore keeps Q's rate (set_peak_lr ignored). Only the rate check sees it."""
    ckpt = tmp_path / "q.pt"
    _, q = _tiny(Q, 0.25, ckpt)
    q_record = learn.realised_optimizer(q)
    settings, trainer = _tiny(1e-4, 0.5)
    trainer.load(ckpt, exact_resume=True)  # no continue_optimizer: the configured rate is lost
    scale = learn.attach_value_head_lr(trainer, settings)
    head = learn.value_head_lr_record(trainer, settings, scale)
    record = learn.realised_optimizer(trainer)
    phase = _phase("L")
    phase.optimizer = vlc_checks.realised_optimizer({"config": {"realised": {"optimizer": q_record}}}, phase.lr)
    record["grad_clip"] = phase.optimizer["grad_clip"]
    summary = {"realised_lr_param_groups": [float(g["lr"]) for g in trainer.opt.param_groups],
               "optimizer_continue_check": phase.continued}
    with pytest.raises(ValueError, match="unexpected optimizer"):
        phase.check_rates({"config": {"realised": {"optimizer": record}}}, summary, head, 0.5)


# ── Schedule and supervisor ────────────────────────────────────────────────


def test_plan_alternates_equal_generations_then_cells():
    jobs = vlc_control.plan()
    assert jobs[0]["label"] == "I"
    assert jobs[-1] == {"label": "C", "kind": "calibration"}
    assert len(jobs) == 1 + 72 + 128 + 1
    gens = [j["label"] for j in jobs if j["kind"] == "generation"]
    assert gens[:6] == ["M248", "L248", "W248", "M249", "L249", "W249"]
    assert gens[-3:] == ["M271", "L271", "W271"]
    cells = [j for j in jobs if j["kind"] == "cell"]
    assert {(c["line"], c["generation"]) for c in cells} == {
        (line, g) for line in ("M", "L", "W") for g in range(268, 272)} | {("Q", g) for g in range(244, 248)}
    for line in ("M", "L", "W", "Q"):
        for s in (100, 256):
            rows = [c for c in cells if c["line"] == line and c["sims"] == s]
            assert len(rows) == 16
            assert sorted(c["chunk"] for c in rows) == list(range(16))
            assert {c["rung"] for c in rows} == {vlc_matches.RUNGS[str(s)]}
    # Same chunk, same block: every line meets the same openings in the same position of the order.
    assert [c["line"] for c in cells[:4]] == ["M", "L", "W", "Q"]
    assert len({c["label"] for c in cells}) == 128
    # A stopped line drops out of the cells and nothing else moves.
    assert vlc_matches.plan(frozenset({"W"})) == [c for c in vlc_matches.plan() if c["line"] != "W"]


def test_disk_projection_and_budget():
    jobs = vlc_control.plan()
    total = vlc_control.projected_bytes(jobs, False)
    assert 49 * 2**30 < total < 50 * 2**30  # + the 10 GiB floor: the claim needs about 59.6 GiB
    assert vlc_control.projected_bytes(jobs[1:], True) < total
    si = {"deadline": 10_000 * vlc_control.NS}
    att = {"wall": 0, "mono": 0}
    assert vlc_control.boundary(si, att, 0, 0, 1200) is None
    assert vlc_control.boundary(si, att, 9_000 * vlc_control.NS, 9_000 * vlc_control.NS, 1200) == "budget"
    assert vlc_control.boundary(si, att, 5 * vlc_control.NS, 0) == "clock"
    assert vlc_control.boundary(si, att, 0, -1) == "clock"
    with pytest.raises(vlc_control.Stopped):
        vlc_control.halt("budget")
    for reason in ("signal", "clock", "marker", "disk", "memory"):
        with pytest.raises(vlc_control.Interrupted):
            vlc_control.halt(reason)


def test_canonical_commands():
    run = vlc_control.canonical("run", "/p.json", "ab")
    assert run == ["-IB", str(vlc_control.CONTROL), "run", "--permit", "/p.json", "--sha256", "ab"]
    assert vlc_control.canonical("resume", "/p.json", "ab", "cd")[-2:] == ["--start-sha256", "cd"]


def _run_dir(tmp_path: Path, attempts: int = 1) -> tuple[Path, dict]:
    run = tmp_path / "VLC-20261217"
    run.mkdir()
    for name in ("jobs", "cells", "identity", "attempts", "aside"):
        (run / name).mkdir()
    si = {"run": str(run), "bank": str(tmp_path), "permit": "/p.json", "pin": "ab", "pid": 10, "wall": 0,
          "mono": 0, "boot": "b", "deadline": 10**6 * vlc_control.NS, "gpu_python": "/py"}
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    start_hash = sha(run / "start.json")
    for k in range(attempts):
        argv = vlc_control.canonical("run" if k == 0 else "resume", "/p.json", "ab", None if k == 0 else start_hash)
        write(run / "attempts" / f"{k:02d}.json", {
            "k": k, "pid": 10 + k, "wall": k * 1000 * vlc_control.NS, "mono": 0, "boot": "b", "argv": argv,
            "start": start_hash, "aside": []})
    return run, si


OK_LOG = "gpu_gate: rl_vlc_phase: OK\nVLC_ADMITTED\n"
REFUSED_LOG = ("gpu_gate: rl_vlc_phase: REFUSED: busy\ngpu_gate: rl_vlc_phase: refused to start GPU work now\n"
               "VLC_GATE_REFUSED\n")


def _record(run: Path, schedule: vlc_control.Run, label: str, k: int, i: int, begin_s: int, code: int,
            log: str, interrupted: str | None = None) -> None:
    spec = next(j for j in schedule.plan if j["label"] == label)
    name = f"{label}_a{k:02d}_{i}"
    (run / "jobs" / f"{name}.log").write_text(log)
    ns = vlc_control.NS
    att = schedule.attempts[k]
    write(run / "jobs" / f"{name}.json", {
        "request": schedule.request(spec, k), "wall": att["wall"] + begin_s * ns, "begin": begin_s * ns,
        "end": (begin_s + 10) * ns, "done": att["wall"] + (begin_s + 10) * ns, "code": code,
        "log": sha(run / "jobs" / f"{name}.log"), "interrupted": interrupted, "attempt": k})


def _replay(si: dict, label: str):
    schedule = vlc_control.Run(si, False)
    index = next(i for i, j in enumerate(schedule.plan) if j["label"] == label)
    return schedule, schedule.job(index)


def test_replay_accepts_refusal_then_success(tmp_path):
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    _record(run, s, "M248", 0, 0, 1, 8, REFUSED_LOG)
    _record(run, s, "M248", 0, 1, 31, 0, OK_LOG)
    schedule, ns = _replay(si, "M248")
    assert ns == 10 * vlc_control.NS
    assert [r["code"] for r in schedule.trace] == [8, 0]


def test_replay_resumes_after_an_interruption(tmp_path):
    run, si = _run_dir(tmp_path, attempts=2)
    s = vlc_control.Run(si, False)
    _record(run, s, "M248", 0, 0, 1, -15, "gpu_gate: rl_vlc_phase: OK\nVLC_ADMITTED\n", "marker")
    _record(run, s, "M248", 1, 0, 1, 0, OK_LOG)
    schedule, _ = _replay(si, "M248")
    assert [r["attempt"] for r in schedule.trace] == [0, 1]
    assert schedule.closed == 0


@pytest.mark.parametrize("case", ["failed child", "after interruption", "unsealed", "too early", "tampered log"])
def test_replay_refuses_invalid_records(tmp_path, case):
    run, si = _run_dir(tmp_path, attempts=2)
    s = vlc_control.Run(si, False)
    if case == "failed child":
        _record(run, s, "M248", 0, 0, 1, 1, OK_LOG)
    elif case == "after interruption":
        _record(run, s, "M248", 0, 0, 1, -15, OK_LOG, "signal")
        _record(run, s, "M248", 0, 1, 40, 0, OK_LOG)
    elif case == "unsealed":
        _record(run, s, "M248", 0, 0, 1, 8, REFUSED_LOG)
    elif case == "too early":
        _record(run, s, "M248", 0, 0, 1, 8, REFUSED_LOG)
        _record(run, s, "M248", 0, 1, 15, 0, OK_LOG)
    else:
        _record(run, s, "M248", 1, 0, 1, 0, OK_LOG)
        (run / "jobs/M248_a01_0.log").write_text(OK_LOG + "x")
    with pytest.raises(ValueError, match=r"failed child|outside|unsealed|job order|log changed"):
        _replay(si, "M248")


def test_resume_moves_partial_work_aside(tmp_path):
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    _record(run, s, "I", 0, 0, 1, 0, OK_LOG)
    loop = run / "M/loop"
    (loop / "gen_0248/collect").mkdir(parents=True)
    (loop / "gen_0248/collect/games.jsonl").write_text("partial\n")
    (loop / "dup_sketch").mkdir()
    (loop / "dup_sketch/through_gen_0248.npz").write_text("x")
    (loop / "dup_sketch/through_gen_0247.npz").write_text("keep")
    (run / "jobs/M248_a00_0.log").write_text("host stopped")
    write(run / "active.json", {"label": "M248"})
    first = vlc_control.first_unsealed(run)
    assert first is not None
    assert first["label"] == "M248"
    moved = vlc_control.move_aside(run, 1)
    assert set(moved) == {"active.json", "jobs/M248_a00_0.log", "M/loop/gen_0248",
                          "M/loop/dup_sketch/through_gen_0248.npz"}
    aside = run / "aside/01"
    assert (aside / "M/loop/gen_0248/collect/games.jsonl").read_text() == "partial\n"
    assert (loop / "dup_sketch/through_gen_0247.npz").exists()
    assert not (loop / "gen_0248").exists()


def test_resume_without_prepared_moves_both_forks(tmp_path):
    run, _ = _run_dir(tmp_path)
    (run / "prepared.json").unlink()
    (run / "M/loop").mkdir(parents=True)
    (run / "L").mkdir()
    (run / "prepared.pending").write_text("{}")
    (run / "identity/0_2_T").mkdir()
    assert set(vlc_control.move_aside(run, 1)) == {"M", "L", "prepared.pending", "identity/0_2_T"}
    assert {p.name for p in (run / "aside/01").iterdir()} == {"M", "L", "prepared.pending", "identity"}


def test_identity_comparison_stops_on_any_difference(tmp_path):
    base = dict.fromkeys(vlc_control.IDENTITY_FIELDS, 1)
    si = {"bank": str(tmp_path), "run": str(tmp_path / "run"), "revision": "a" * 40, "vsc": str(tmp_path / "vsc")}
    with patch("scripts.head_timing_collect.check", side_effect=[dict(base), dict(base)]):
        assert vlc_control.identity_compare(si)["same"] is True
    for field in vlc_control.IDENTITY_FIELDS:
        with patch("scripts.head_timing_collect.check", side_effect=[dict(base, **{field: 2}), dict(base)]):
            out = vlc_control.identity_compare(si)
        assert out["same"] is False
        assert out["differences"] == [field]


def test_pool_words_and_pair_direction():
    readable = {"readable": True, "lo": 1.0, "hi": 3.0}
    assert vlc_matches.pool_word({"100": readable, "256": readable}) == "PROGRESS"
    assert vlc_matches.pool_word({"100": readable, "256": dict(readable, lo=-5, hi=-1)}) == "REGRESSION"
    assert vlc_matches.pool_word({"100": readable, "256": dict(readable, lo=-1)}) == "UNCLEAR"
    assert vlc_matches.pool_word({"100": readable, "256": {"readable": False}}) == "UNREAD"
    # pair[0] minus pair[1]: a stronger first line gives a positive contrast.
    panel = {}
    for line, p in (("L", 0.6), ("M", 0.5)):
        panel[100, line] = {i: (p if i % 2 else p - 0.1) for i in range(1600)}
    forward = tied_matches._contrast(panel, (100,), pair=("L", "M"))
    backward = tied_matches._contrast(panel, (100,), pair=("M", "L"))
    assert forward["diff"] > 0
    assert backward["diff"] == pytest.approx(-forward["diff"])


def test_child_gate_imports_no_torch_and_names_itself():
    import subprocess
    import sys

    root = str(Path(__file__).resolve().parents[1])
    code = (f"import sys; sys.path.insert(0, {root!r}); import scripts.rl_vlc_phase, scripts.vlc_control; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert out.stdout.strip() == "False"
    from scripts import rl_vlc_phase

    with patch.object(rl_vlc_phase, "require_gpu_idle") as gate, patch.object(rl_vlc_phase, "sys", modules={}), \
            patch.object(rl_vlc_phase, "os", environ={}):
        gate.return_value.status = "OK"
        rl_vlc_phase.gate()
        gate.assert_called_with("rl_vlc_phase", device="cuda")
        gate.return_value.status = "OK inherited"
        with pytest.raises(ValueError, match="admission"):
            rl_vlc_phase.gate()


def test_vtp_contrast_default_is_unchanged():
    panel = {(100, "T"): dict.fromkeys(range(1600), 0.55), (100, "M"): dict.fromkeys(range(1600), 0.5)}
    for i in range(0, 1600, 3):
        panel[100, "T"][i] = 0.45
        panel[100, "M"][i] = 0.52
    assert tied_matches._contrast(copy.deepcopy(panel), (100,)) == tied_matches._contrast(panel, (100,), pair=("T", "M"))


def test_permit_roster_is_closed():
    roster = {"run", "bank", "revision", "native", "gpu_python", "weighting", "weighting_evidence", "vsc"}
    assert roster == vlc_control.ROSTER
    assert vlc_checks.WEIGHTINGS == ("sqrt",)


# ── Failed-after-admission replays ─────────────────────────────────────────


def _set_aside(run: Path, k: int, items: list[str]) -> None:
    path = run / "attempts" / f"{k:02d}.json"
    att = json.loads(path.read_text())
    path.unlink()
    write(path, dict(att, aside=items))


def _failure(run: Path, s: vlc_control.Run, *, output: bool = True, complete: bool = False, log: str = OK_LOG,
             label: str = "M248") -> None:
    _record(run, s, label, 0, 0, 1, 1, log, "failed")
    path = run / "jobs" / f"{label}_a00_0.json"
    rec = json.loads(path.read_text())
    path.unlink()
    write(path, dict(rec, output=output, complete=complete))


def test_failed_child_is_replayed_only_by_the_next_attempt(tmp_path):
    run, si = _run_dir(tmp_path, attempts=2)
    _set_aside(run, 1, ["M/loop/gen_0248"])
    (run / "aside/01/M/loop/gen_0248/collect").mkdir(parents=True)
    s = vlc_control.Run(si, False)
    _failure(run, s)
    _record(run, s, "M248", 1, 0, 1, 0, OK_LOG)
    schedule, ns = _replay(si, "M248")
    assert ns == 10 * vlc_control.NS
    assert schedule.failures == ["M248"]
    assert [r["interrupted"] for r in schedule.trace] == ["failed", None]


@pytest.mark.parametrize("case", ["complete record", "complete aside", "not moved", "not admitted"])
def test_replay_refuses_an_invalid_failure(tmp_path, case):
    run, si = _run_dir(tmp_path, attempts=2)
    moved = case != "not moved"
    _set_aside(run, 1, ["M/loop/gen_0248"] if moved else [])
    gen = run / "aside/01/M/loop/gen_0248"
    gen.mkdir(parents=True)
    s = vlc_control.Run(si, False)
    if case == "complete aside":  # a complete output was set aside and the job drawn again
        (gen / "phase.json").write_text("{}")
    _failure(run, s, complete=case == "complete record", log=REFUSED_LOG if case == "not admitted" else OK_LOG)
    _record(run, s, "M248", 1, 0, 1, 0, OK_LOG)
    with pytest.raises(ValueError, match=r"complete output|moved aside|fresh admission|finished job"):
        _replay(si, "M248")


def test_failed_child_with_complete_output_is_terminal(tmp_path):
    _, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    spec = s.plan[1]
    with pytest.raises(vlc_control.Stopped, match="complete output"):
        s.failed(spec, {"complete": True, "code": 1})
    with pytest.raises(vlc_control.Interrupted, match="failed child"):
        s.failed(spec, {"complete": False, "code": 1})
    assert vlc_control.completion_file(spec) == "phase.json"
    assert vlc_control.completion_file(s.plan[0]) == "gen_0001/collect/manifest.json"
    assert vlc_control.completion_file(s.plan[-2]) == f"summary_{s.plan[-2]['label']}.json"
    assert vlc_control.completion_file(s.plan[-1]) == "done.json"


def test_failure_caps(tmp_path):
    _, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    spec = s.plan[1]  # M248
    rec = {"complete": False, "code": 1}
    s.failures = ["L248"]
    with pytest.raises(vlc_control.Interrupted):
        s.failed(spec, rec)
    s.failures = ["M248"]  # the job's second failure
    with pytest.raises(vlc_control.Stopped, match="failure cap"):
        s.failed(spec, rec)
    s.failures = ["I", "L248", "M249"]  # the run's fourth failure
    with pytest.raises(vlc_control.Stopped, match="failure cap"):
        s.failed(spec, rec)
    # Replay applies the same caps to recorded failures.
    s.failures = ["M248"]
    with pytest.raises(ValueError, match="failure cap"):
        s.check_failure(spec, {"complete": False, "output": False}, _log(tmp_path), 0)


def _log(tmp_path: Path) -> Path:
    path = tmp_path / "ok.log"
    path.write_text(OK_LOG)
    return path


def test_admission_evidence_for_a_failure():
    assert vlc_control.admitted(OK_LOG, True)
    assert not vlc_control.admitted(REFUSED_LOG, True)
    assert not vlc_control.admitted("", True)
    assert not vlc_control.admitted(OK_LOG + "VLC_ADMITTED\n", True)
    assert vlc_control.admitted("gpu_gate: bt4_node_odds_match: OK\n", False)


# ── Line W: the value-loss weight ──────────────────────────────────────────


def test_w_differs_from_m_only_in_the_value_loss_weight():
    t = _q247_train()
    m, w = (vlc_checks.train_settings(t, line, "sqrt") for line in ("M", "W"))
    assert {k for k in m if m[k] != w[k]} == {"w_wdl"}
    assert (m["w_wdl"], w["w_wdl"]) == (0.25, 0.1)
    phase = _phase("W")
    phase.check_rates(*_realised("W"), 0.5)
    phase.train = dict(phase.train, w_wdl=0.25)  # W configured with M's weight
    with pytest.raises(ValueError, match="configured rates"):
        phase.check_rates(*_realised("W"), 0.5)


def test_w_wdl_reaches_the_trainers_loss():
    """The producer's ``realised_w_wdl`` is read off the trainer's own loss kwargs."""
    t = {"config": {"settings": dict(learn.recorded_settings(learn.TrainSettings(device="cpu")),
                                     lr=Q, value_head_lr_mult=0.25, w_wdl=0.25, reapply_optimizer_hparams=True)}}
    for line in ("M", "W"):
        settings = learn.TrainSettings(**vlc_checks.train_settings(t, line, "sqrt"))
        trainer = learn.build_trainer(tiny_model_config(), settings, log_dir=None)
        assert float(trainer._loss_kwargs["w_wdl"]) == vlc_checks.W_WDL[line]


def test_train_check_requires_the_lines_realised_w_wdl():
    """Phase.train_check compares the manifest's realised_w_wdl with the phase's own w_wdl, not a constant."""
    from scripts import tied_phase_checks as tpc

    seen = []

    class Anything(dict):
        def __getitem__(self, key):
            return Anything()

        def __add__(self, other):
            return 0

        __radd__ = __sub__ = __rsub__ = __add__

    phase = _phase("W")
    phase.train = dict(phase.train, device="cuda")
    phase.d = phase.prev = phase.loop = Path("/nonexistent")
    phase.parents = Anything()
    phase.old = {"summary": {"holdout_rows": 0, "end_step": 0}}
    phase.manifest = lambda stage: {"summary": Anything(), "inputs": Anything(), "config": Anything(),
                                    "seeds": Anything(), "outputs": Anything()}
    stop = RuntimeError("stop after the summary check")

    def record(obj, **want):
        del obj
        seen.append(want)
        if "realised_w_wdl" in want:
            raise stop

    with patch.object(tpc, "expect", record), patch.object(tpc, "read", lambda p: Anything()), \
            patch.object(tpc, "sha", lambda p: "x"), patch.object(tpc, "require", lambda ok, why: None), \
            pytest.raises(RuntimeError, match="stop after"):
        phase.train_check({"rows": 0, "holdout": 0})
    assert next(w for w in seen if "realised_w_wdl" in w)["realised_w_wdl"] == 0.1


# ── Codex 2: a child-side validity rejection is terminal ───────────────────


def _games_out_of_band(path: Path) -> None:
    """3,840 games whose stored-row share is 0.30, outside [0.235, 0.265]."""
    with path.open("w") as f:
        for gid in range(3840):
            f.write(json.dumps({"game_id": gid, "rows": 30, "total_plies": 100, "start_ply": 0, "resign": None,
                                "resolution": "checkmate", "result": {}}) + "\n")


def test_child_rejects_a_completed_collect_outside_the_row_band(tmp_path):
    from scripts import rl_vlc_phase
    from scripts.tied_phase_checks import game_counts

    games = tmp_path / "games.jsonl"
    _games_out_of_band(games)
    with pytest.raises(ValueError, match="game or row count"):
        game_counts(games, {})
    phase = _phase("M")
    phase.d, phase.prev, phase.loop, phase.run = tmp_path / "gen_0248", tmp_path / "gen_0247", tmp_path, tmp_path
    phase.start = {"train_jsonl": str(games), "pause": str(tmp_path / "PAUSE")}
    phase.arch = {}
    phase.collect_check = lambda: game_counts(games, {})
    phase.train_check = lambda games: pytest.fail("train after a rejected collect")
    with patch.object(rl_vlc_phase, "settings", lambda p: (None, None)), \
            patch.object(rl_vlc_phase, "_controls", lambda run, label: None), \
            patch("chess_anti_engine.simple_rl.collect.collect_generation", lambda **kw: None), \
            pytest.raises(SystemExit) as stop:
        rl_vlc_phase.produce(phase, "M248")
    assert stop.value.code == vlc_checks.EXIT_INVALID == 12
    marker = json.loads((phase.d / vlc_checks.INVALID).read_text())
    assert marker["stage"] == "collect"
    assert "game or row count" in marker["reason"]
    assert not (phase.d / "phase.json").exists()


class _Child:
    """A fake Popen for launch(); its pid never reaches a real signal (stop_child_group is replaced)."""

    def __init__(self, codes: list[int | None]) -> None:
        self.codes, self.returncode, self.pid = list(codes), None, 424242

    def poll(self):
        code = self.codes.pop(0) if self.codes else self.returncode
        if code is not None:
            self.returncode = code
        return code


def _launch(tmp_path: Path, codes: list[int | None], stops: list[str | None], log: str, label: str = "M248"):
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, True)
    spec = next(j for j in s.plan if j["label"] == label)
    request = s.request(spec, 0)
    stopped = []
    with patch.object(vlc_control.subprocess, "Popen", lambda *a, **kw: _Child(codes)), \
            patch.object(vlc_control, "stop_child_group", stopped.append), \
            patch.object(vlc_control, "stop_reason", lambda *a, **kw: stops.pop(0) if stops else None), \
            patch.object(vlc_control.time, "sleep", lambda x: None):
        logpath = run / "jobs" / f"{label}_a00_0.log"
        rec = s.launch(request, logpath, spec["kind"], 0, 0)
        logpath.write_text(log)
        rec["log"] = sha(logpath)
        s.classify(spec, rec, log)
    assert len(stopped) == 1
    return run, si, s, spec, rec


def test_supervisor_marks_a_child_rejection_terminal(tmp_path):
    run, _, s, spec, rec = _launch(tmp_path, [None, 12], [None, None, None], OK_LOG)
    assert rec["invalid"] is True
    assert rec["interrupted"] is None
    # Also on a marker file alone (any exit code) and never as a resumable failure.
    (s.dest(spec)).mkdir(parents=True)
    (s.dest(spec) / vlc_checks.INVALID).write_text("{}")
    rec2 = dict(rec, code=1)
    rec2.pop("invalid")
    s.classify(spec, rec2, OK_LOG)
    assert rec2.get("invalid") is True
    assert "complete" not in rec2
    write(run / "jobs/M248_a00_0.json", rec)
    with pytest.raises(ValueError, match="terminal record"):
        s.accept(spec, run / "jobs/M248_a00_0.json", rec, 0, {})


# ── Exit-8 race: a refusal in the same poll as a stop marker ───────────────


def test_refusal_racing_a_marker_stays_a_refusal_and_replays(tmp_path):
    # The poll loop sees the marker (stop) and the child's exit 8 together.
    run, si, s, spec, rec = _launch(tmp_path, [8], [None, "marker", "marker"], REFUSED_LOG)
    assert (rec["code"], rec["interrupted"]) == (8, None)
    assert "invalid" not in rec
    assert "complete" not in rec
    ns = vlc_control.NS
    rec.update(wall=1 * ns, begin=1 * ns, end=11 * ns, done=11 * ns)  # the fake child's times, on the test clock
    write(run / "jobs/M248_a00_0.json", rec)
    # The next dispatch sees the marker and halts before launching anything.
    with patch.object(vlc_control, "stop_reason", lambda *a, **kw: "marker"), \
            pytest.raises(vlc_control.Interrupted, match="marker"):
        s.launch(s.request(spec, 0), run / "jobs/M248_a00_1.log", "generation", 0, 0)
    # Resume: attempt 1 succeeds; verify's replay accepts refusal, then success.
    path = run / "attempts/01.json"
    write(path, {"k": 1, "pid": 11, "wall": rec["done"] + 1, "mono": 0, "boot": "b",
                 "argv": vlc_control.canonical("resume", "/p.json", "ab", sha(run / "start.json")),
                 "start": sha(run / "start.json"), "aside": []})
    _record(run, vlc_control.Run(si, False), "M248", 1, 0, 1, 0, OK_LOG)
    schedule, ns = _replay(si, "M248")
    assert ns == 10 * vlc_control.NS
    assert [(r["code"], r["interrupted"]) for r in schedule.trace] == [(8, None), (0, None)]


# ── Codex 1: a finished child whose record was never written ───────────────


def _finished_unrecorded(tmp_path: Path, *, phase_json: bool = True, active: bool = True, logs: int = 1):
    """Attempt 0 launched M248; the child wrote phase.json; the supervisor died before the record."""
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    _record(run, s, "I", 0, 0, 1, 0, OK_LOG)
    gen = run / "M/loop/gen_0248"
    gen.mkdir(parents=True)
    (gen / "collect").mkdir()
    if phase_json:
        (gen / "phase.json").write_text("{}")
    ns = vlc_control.NS
    if active:
        write(run / "active.json", s.request(next(j for j in s.plan if j["label"] == "M248"), 0))
        os.utime(run / "active.json", ns=(400 * ns, 400 * ns))
    for i in range(logs):
        (run / f"jobs/M248_a00_{i}.log").write_text(OK_LOG)
        os.utime(run / f"jobs/M248_a00_{i}.log", ns=(700 * ns, 700 * ns))
    return run, si


def _resume(run: Path) -> list[str]:
    moved = vlc_control.move_aside(run, 1)
    write(run / "attempts/01.json", {"k": 1, "pid": 11, "wall": 3000 * vlc_control.NS, "mono": 0, "boot": "b",
                                     "argv": vlc_control.canonical("resume", "/p.json", "ab", sha(run / "start.json")),
                                     "start": sha(run / "start.json"), "aside": moved})
    return moved


def test_resume_keeps_a_finished_job_and_seals_it_from_evidence(tmp_path):
    run, si = _finished_unrecorded(tmp_path)
    moved = _resume(run)
    assert moved == ["active.json"]  # output, dup files and the launch log stay
    assert (run / "M/loop/gen_0248/phase.json").exists()
    live = vlc_control.Run(si, True)
    index = next(i for i, j in enumerate(live.plan) if j["label"] == "M248")
    ns = live.job(index)
    rec = json.loads((run / "jobs/M248_a00_0.json").read_text())
    assert rec["recovered"]["timing"] == "open request mtime to launch log mtime"
    assert (rec["recovered"]["begin_wall"], rec["recovered"]["end_wall"]) == (400 * vlc_control.NS, 700 * vlc_control.NS)
    assert rec["recovered"]["by_attempt"] == 1
    assert ns == rec["recovered"]["end_wall"] - rec["recovered"]["begin_wall"]
    assert live.trace[-1]["recovered"] == rec["recovered"]["timing"]
    # verify replays the recovered record; the full generation checks (post) still run after it.
    schedule, _ = _replay(si, "M248")
    assert schedule.trace[-1]["recovered"] == rec["recovered"]["timing"]
    assert schedule.closed == 0
    assert _first(run) == "L248"
    with patch.object(vlc_checks, "check_generation", side_effect=ValueError("bad generation")), \
            pytest.raises(vlc_control.Stopped, match="bad generation"):
        live.post(live.plan[index], {"M": [], "L": [], "W": []})


def _first(run: Path) -> str:
    spec = vlc_control.first_unsealed(run)
    assert spec is not None
    return spec["label"]


@pytest.mark.parametrize("case", ["two logs", "no log", "foreign request"])
def test_finished_job_without_clear_evidence_is_terminal(tmp_path, case):
    run, si = _finished_unrecorded(tmp_path, logs={"two logs": 2, "no log": 0}.get(case, 1))
    if case == "foreign request":
        (run / "active.json").unlink()
        write(run / "active.json", {"label": "L248"})
    _resume(run)
    live = vlc_control.Run(si, True)
    index = next(i for i, j in enumerate(live.plan) if j["label"] == "M248")
    with pytest.raises(vlc_control.Stopped, match=r"completed output|open request"):
        live.job(index)
    assert (run / "M/loop/gen_0248/phase.json").exists()


def test_recovered_record_is_checked_on_replay(tmp_path):
    run, si = _finished_unrecorded(tmp_path)
    _resume(run)
    live = vlc_control.Run(si, True)
    live.job(next(i for i, j in enumerate(live.plan) if j["label"] == "M248"))
    path = run / "jobs/M248_a00_0.json"
    rec = json.loads(path.read_text())
    for mutate in (lambda r: r["recovered"].update(end_wall=r["recovered"]["end_wall"] + 1),
                   lambda r: r["recovered"].update(by_attempt=0),
                   lambda r: r.update(wall=r["wall"] - 1)):
        bad = copy.deepcopy(rec)
        mutate(bad)
        path.unlink()
        write(path, bad)
        with pytest.raises(ValueError, match=r"recovered|recovery"):
            _replay(si, "M248")
    path.unlink()
    write(path, rec)
    (run / "M/loop/gen_0248/phase.json").unlink()
    with pytest.raises(ValueError, match="completion file"):
        _replay(si, "M248")


@pytest.mark.parametrize("name", ["phase.json", "invalid.json"])
def test_verify_rejects_an_aside_copy_holding_a_finished_job(tmp_path, name):
    run, si = _run_dir(tmp_path, attempts=2)
    _set_aside(run, 1, ["M/loop/gen_0248"])
    gen = run / "aside/01/M/loop/gen_0248"
    (gen / "collect").mkdir(parents=True)
    (gen / "collect/done.json").write_text("{}")  # a collect worker's own marker: not a finished job
    vlc_control.Run(si, False)
    (gen / name).write_text("{}")
    with pytest.raises(ValueError, match="finished job"):
        vlc_control.Run(si, False)


def test_finished_files_cover_every_job_kind(tmp_path):
    for rel, kind in (("phase.json", "generation"), ("summary_x.json", "cell"), ("done.json", "calibration"),
                      ("gen_0001/collect/manifest.json", "identity"), ("loop/gen_0248/phase.json", "line")):
        d = tmp_path / kind
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text("{}")
        assert vlc_control.finished_files(d) == [rel]
    assert vlc_control.finished_files(tmp_path / "missing") == []


def test_invalid_marker_stays_in_place_and_stops_the_resume(tmp_path):
    run, si = _finished_unrecorded(tmp_path, phase_json=False)
    (run / "M/loop/gen_0248" / vlc_checks.INVALID).write_text("{}")
    moved = _resume(run)
    assert "M/loop/gen_0248" not in moved
    live = vlc_control.Run(si, True)
    with pytest.raises(vlc_control.Stopped, match="rejected"):
        live.job(next(i for i, j in enumerate(live.plan) if j["label"] == "M248"))


def test_child_finished_before_the_stop_is_sealed_not_replayed(tmp_path):
    """The stop reached a child after it wrote phase.json: its output is checked and kept."""
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, False)
    _record(run, s, "I", 0, 0, 1, 0, OK_LOG)
    _record(run, s, "M248", 0, 0, 20, -15, OK_LOG, "marker")
    path = run / "jobs/M248_a00_0.json"
    rec = json.loads(path.read_text())
    path.unlink()
    write(path, dict(rec, complete=True))
    with pytest.raises(ValueError, match="finished-before-stop"):
        _replay(si, "M248")  # no completion file: refused
    (run / "M/loop/gen_0248").mkdir(parents=True)
    (run / "M/loop/gen_0248/phase.json").write_text("{}")
    schedule, _ = _replay(si, "M248")
    assert schedule.trace[-1]["recovered"].startswith("child finished before the stop")
    assert _first(run) == "L248"


# ── Per-line false-resignation stop and the W rule ─────────────────────────


def test_false_resignation_stops_only_that_line(tmp_path):
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, True)
    bad = {"played_out": 10, "wrong": 5}
    for line, g in (("W", 248), ("M", 248)):
        spec = next(j for j in s.plan if j["label"] == f"{line}{g}")
        with patch.object(vlc_checks, "check_generation", lambda *a: dict(bad)), \
                patch.object(vlc_control, "sha", lambda p: "x"):
            if line == "W":
                row = s.post(spec, {"M": [], "L": [], "W": []})
                assert row["stopped"] == "false resignation stop"
            else:
                with pytest.raises(vlc_control.Stopped, match="false resignation"):
                    s.post(spec, {"M": [], "L": [], "W": []})
    assert s.stopped == {"W": 248}
    assert vlc_control.stopped_lines(run) == {"W": 248}
    assert s.skipped(next(j for j in s.plan if j["label"] == "W249"))
    assert not s.skipped(next(j for j in s.plan if j["label"] == "L249"))
    assert all(s.skipped(c) for c in s.plan if c["kind"] == "cell" and c["line"] == "W")
    assert s.argv({"kind": "calibration"})[-2:] == ["--lines", "M,L"]
    assert _first(run) == "I"


def test_w_rule_reads_256_only_and_both_helps_picks_the_larger():
    up = {"readable": True, "lo": 1.0, "hi": 9.0, "diff": 5.0}
    flat = {"readable": True, "lo": -4.0, "hi": 4.0, "diff": 0.0}
    down = {"readable": True, "lo": -9.0, "hi": -1.0, "diff": -5.0}
    assert vlc_matches.w_word({"100": down, "256": up}) == "HELPS"  # 100 sims is reported only
    assert vlc_matches.w_word({"100": up, "256": flat}) == "NOT RESOLVED"
    assert vlc_matches.w_word({"100": up, "256": down}) == "HARM"
    assert vlc_matches.w_word({"100": up, "256": {"readable": False}}) == "UNREAD"
    pick = vlc_matches.consequence
    for pool in ("PROGRESS", "UNCLEAR", "UNREAD"):  # an UNREAD pool is reported and overrides nothing
        assert pick({"L": "HELPS", "W": "HELPS"}, {"L": 3.0, "W": 7.0}, pool)["main_line_next"] == "W271"
        assert pick({"L": "HELPS", "W": "HELPS"}, {"L": 8.0, "W": 7.0}, pool)["main_line_next"] == "L271"
        assert pick({"L": "HELPS", "W": "NOT RESOLVED"}, {"L": 1.0, "W": 9.0}, pool)["main_line_next"] == "L271"
        out = pick({"L": "HARM", "W": "STOPPED"}, {}, pool)
        assert (out["main_line_next"], out["pool"], out["overridden"]) == ("M271", pool, {})


def test_pool_regression_overrides_every_line_word():
    words = {"L": "HELPS", "W": "HELPS"}
    out = vlc_matches.consequence(words, {"L": 3.0, "W": 7.0}, "REGRESSION")
    assert out["main_line_next"] == "Q247 with Q247's settings"
    assert out["overridden"] == words
    out = vlc_matches.consequence({"L": "HARM", "W": "HARM"}, {}, "REGRESSION")  # Codex's example: not M271
    assert out["main_line_next"].startswith("Q247")


# ── Calibration (reported, deciding nothing) ───────────────────────────────


def test_calibration_report_from_banked_logits(tmp_path):
    import numpy as np

    from scripts import vlc_calibration

    rng = np.random.default_rng(1)
    finals = vlc_control.calibration_finals(["M", "L", "W"])
    names = [f"{line}{g}" for line, gens in finals.items() for g in gens] + ["Q247"]
    games = 60
    game = np.repeat(np.arange(games), 5)
    target = rng.integers(0, 3, game.size).astype(np.int8)
    good = np.eye(3)[target] * 2.0
    logits = {f"logits_{n}": (good * (0.5 if n.startswith("W") else 1.0) + rng.normal(0, 1, (game.size, 3)))
              .astype(np.float32) for n in names}
    sources = [str(p) for p in vlc_calibration.sources(tmp_path, finals)]
    game_source = np.arange(games) % len(sources)
    payload: dict[str, Any] = {"game": game, "game_source": game_source, "game_ids": np.arange(games),
                               "ply": np.zeros(game.size), "value": np.ones(game.size, bool), "target": target,
                               **logits}
    with (tmp_path / vlc_calibration.LOGITS).open("xb") as f:
        np.savez(f, **payload)
    done = {"models": dict.fromkeys(names, "x"), "sources": sources,
            "logits_sha256": sha(tmp_path / vlc_calibration.LOGITS)}
    (tmp_path / vlc_calibration.DONE).write_text(json.dumps(done))
    out = vlc_calibration.report(tmp_path, finals)
    assert out["note"].startswith("calibration does not judge playing strength")
    assert set(out["paired"]) == {"L-M", "W-M"}
    w = out["paired"]["W-M"]
    for metric in ("nll", "brier", "bias", "ece_expected_score"):
        for how in ("row_weighted", "game_weighted"):
            lo, hi = w[metric][how]["ci95"]
            assert lo <= w[metric][how]["diff"] <= hi
    assert w["nll"]["row_weighted"]["diff"] > 0  # W's logits are the flatter ones here
    assert set(out["per_model"]) == set(names)
    assert set(out["per_line"]["M"]) == {"row", "game"}
    assert sum(out["value_rows_by_line"].values()) == game.size
    # Tampered logits are refused.
    (tmp_path / vlc_calibration.LOGITS).write_bytes((tmp_path / vlc_calibration.LOGITS).read_bytes() + b"x")
    with pytest.raises(ValueError, match="logits changed"):
        vlc_calibration.report(tmp_path, finals)


# ── Review of a4a593b ──────────────────────────────────────────────────────


@pytest.mark.parametrize("exc", [KeyError("value_game_weighting"), TypeError("'NoneType' is not subscriptable")])
@pytest.mark.parametrize("stage", ["settings", "collect", "train"])
def test_any_check_exception_is_a_rejection(tmp_path, exc, stage):
    from scripts import rl_vlc_phase

    phase = _phase("M")
    phase.d, phase.prev, phase.loop, phase.run = tmp_path / "gen_0248", tmp_path / "gen_0247", tmp_path, tmp_path
    phase.start = {"train_jsonl": str(tmp_path / "t.jsonl"), "pause": str(tmp_path / "PAUSE")}

    def boom(*_args):
        raise exc

    phase.collect_check = boom if stage == "collect" else (lambda: {"rows": 1})
    phase.train_check = boom if stage == "train" else (lambda games: {})  # pyright: ignore[reportAttributeAccessIssue]
    phase.receipt = lambda gate: {}
    with patch.object(rl_vlc_phase, "settings", boom if stage == "settings" else (lambda p: (None, None))), \
            patch.object(rl_vlc_phase, "_controls", lambda run, label: None), \
            patch("chess_anti_engine.simple_rl.collect.collect_generation", lambda **kw: None), \
            patch("chess_anti_engine.simple_rl.learn.train_generation", lambda **kw: None), \
            pytest.raises(SystemExit) as stop:
        rl_vlc_phase.produce(phase, "M248")
    assert stop.value.code == 12
    marker = json.loads((phase.d / vlc_checks.INVALID).read_text())
    assert marker["stage"] == stage
    assert marker["reason"].startswith(type(exc).__name__)
    assert not (phase.d / "phase.json").exists()


def test_a_crash_outside_the_checks_is_not_a_rejection(tmp_path):
    """Only the check calls are rejections: a crash in collect itself stays a replayable failure."""
    from scripts import rl_vlc_phase

    phase = _phase("M")
    phase.d, phase.prev, phase.loop, phase.run = tmp_path / "gen_0248", tmp_path / "gen_0247", tmp_path, tmp_path
    phase.start = {"train_jsonl": str(tmp_path / "t.jsonl"), "pause": str(tmp_path / "PAUSE")}

    def crash(**_kw):
        raise KeyError("worker")

    with patch.object(rl_vlc_phase, "settings", lambda p: (None, None)), \
            patch.object(rl_vlc_phase, "_controls", lambda run, label: None), \
            patch("chess_anti_engine.simple_rl.collect.collect_generation", crash), \
            pytest.raises(KeyError):
        rl_vlc_phase.produce(phase, "M248")
    assert not (phase.d / vlc_checks.INVALID).exists()


def test_refusals_wait_up_to_30_minutes_then_stop_resumably(tmp_path):
    """Refusals never end the run: 20 s three times, then 60 s, and exit 75 after 30 minutes of refusals."""
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, True)
    _record(run, s, "I", 0, 0, 1, 0, OK_LOG)
    s = vlc_control.Run(si, True)
    s.job(0)
    index = next(i for i, j in enumerate(s.plan) if j["label"] == "M248")
    clock = {"now": 100 * vlc_control.NS}
    sleeps: list[float] = []

    def launch(request, log, _kind, _reserve, _remaining):
        log.write_text(REFUSED_LOG)
        begin = clock["now"]
        clock["now"] += 2 * vlc_control.NS
        return {"request": request, "wall": begin, "begin": begin, "end": clock["now"], "done": clock["now"],
                "code": 8, "log": sha(log), "interrupted": None, "attempt": request["attempt"]}

    def sleep(x):
        sleeps.append(x)
        clock["now"] += int(x * vlc_control.NS)

    with patch.object(s, "launch", launch), patch.object(vlc_control.tc, "source", lambda si: None), \
            patch.object(vlc_control.time, "sleep", sleep), \
            patch.object(vlc_control.time, "monotonic_ns", lambda: clock["now"]), \
            pytest.raises(vlc_control.Interrupted, match="refused"):
        s.job(index)
    assert sleeps[:3] == [20, 20, 20]
    assert set(sleeps[3:]) == {60}
    assert 25 * 60 < sum(sleeps) <= 30 * 60
    n = len(sleeps) + 1
    assert n > 4  # the old rule stopped terminally at the 4th refusal
    assert len(list((run / "jobs").glob("M248_a00_*.json"))) == n
    # Replay accepts any number of clean refusals; their waiting time is recorded separately.
    replay = vlc_control.Run(si, False)
    replay.job(0)
    with pytest.raises(ValueError, match="unsealed job M248"):
        replay.job(index)
    waits = [r["wait_ns"] for r in replay.trace if r["code"] == 8]
    assert len(waits) == n
    assert waits[0] == 0
    assert sum(waits) == pytest.approx(sum(sleeps) * vlc_control.NS, rel=1e-9)


def test_live_classify_marks_a_child_that_finished_before_the_stop(tmp_path):
    """The live path: a marker stops a child after it wrote phase.json; classify marks it complete and the job is
    sealed from its output (not a terminal 'completed output' and not a replay)."""
    run, si = _run_dir(tmp_path)
    s = vlc_control.Run(si, True)
    spec = next(j for j in s.plan if j["label"] == "M248")
    s.dest(spec).mkdir(parents=True)
    (s.dest(spec) / "phase.json").write_text("{}")
    child = _Child([None, None, None])
    stopped = []

    def stop(c):  # stands in for stop_child_group: records the call, signals nothing
        stopped.append(c.pid)
        c.returncode = -15

    stops = [None, None, "marker"]
    with patch.object(vlc_control.subprocess, "Popen", lambda *a, **kw: child), \
            patch.object(vlc_control, "stop_child_group", stop), \
            patch.object(vlc_control, "stop_reason", lambda *a, **kw: stops.pop(0) if stops else None), \
            patch.object(vlc_control.time, "sleep", lambda x: None):
        log = run / "jobs/M248_a00_0.log"
        rec = s.launch(s.request(spec, 0), log, "generation", 0, 0)
    log.write_text(OK_LOG)
    rec["log"] = sha(log)
    s.classify(spec, rec, OK_LOG)
    assert stopped == [child.pid]
    assert (rec["code"], rec["interrupted"], rec["complete"]) == (-15, "marker", True)
    assert vlc_control.finished_before_stop(rec)
    ns = vlc_control.NS
    rec.update(wall=1 * ns, begin=1 * ns, end=11 * ns, done=11 * ns)
    write(run / "jobs/M248_a00_0.json", rec)
    assert s.accept(spec, run / "jobs/M248_a00_0.json", rec, 0, {}) is True


def _fork_source(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    src = tmp_path / "bank/run_VLRQ/loop"
    items = {}
    for name in ("probe.npz", "gen_0247/train/model.pt", "gen_0247/collect/manifest.json"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(name)
        items[name] = sha(src / name)
    run = tmp_path / "VLC-20261217"
    run.mkdir()
    return run, src, items


@pytest.mark.parametrize("mutant", [None, "link the bank", "copy for L", "M links the bank"])
def test_l_and_w_link_ms_private_copy(tmp_path, mutant):
    run, src, items = _fork_source(tmp_path)
    patches: list[Any] = [patch.object(vlc_checks, "_context", lambda r, b: {}), patch.object(vlc_checks, "source_loop", lambda b: src),
               patch.object(vlc_checks, "inventory", lambda s, b: items), patch.object(vlc_checks, "record", lambda r, b: {}),
               patch.object(vlc_checks, "tree", lambda i: "t")]
    if mutant == "link the bank":
        patches.append(patch.object(vlc_checks, "link_file",
                                    lambda s, d, e: (d.parent.mkdir(parents=True, exist_ok=True),
                                                     os.link(src / s.relative_to(run / "M/loop"), d))))
    elif mutant == "copy for L":
        from scripts.tied_prepare import copy_file
        patches.append(patch.object(vlc_checks, "link_file", copy_file))
    elif mutant == "M links the bank":  # M's "copy" shares the bank's inode, and L and W follow it
        patches.append(patch.object(vlc_checks, "copy_file",
                                    lambda s, d, e: (d.parent.mkdir(parents=True, exist_ok=True), os.link(s, d))))
    for p in patches:
        p.start()
    try:
        if mutant is None:
            vlc_checks.prepare(run, tmp_path / "bank")
        else:
            with pytest.raises(ValueError, match="fork link"):
                vlc_checks.prepare(run, tmp_path / "bank")
    finally:
        for p in reversed(patches):
            p.stop()
    if mutant is None:
        for name in items:
            m = os.stat(run / "M/loop" / name)
            assert m.st_ino != os.stat(src / name).st_ino
            for line in ("L", "W"):
                assert os.stat(run / line / "loop" / name).st_ino == m.st_ino


def test_stopped_line_survives_interrupt_resume_and_verify(tmp_path):
    """L stops on false resignations, a marker interrupts the run, resume re-derives L's stop (reusing its record),
    the run seals and verify recounts it. Reduced schedule: BASE 1, N 2, no cells; launches are simulated (no
    process starts, nothing is signalled); every supervisor check other than the generation audit runs."""
    base, n = 1, 2
    bank = tmp_path / "bank"
    bank.mkdir()
    run = tmp_path / "VLC-20261217"
    permit = tmp_path / "permit.json"
    permit.write_text("{}")
    a = {"run": str(run), "bank": str(bank), "permit": str(permit), "pin": "ab", "gpu_python": "/py", "weighting": "sqrt"}
    si = vlc_control.start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), vlc_control.boot_id())
    run.mkdir()
    for name in ("jobs", "cells", "identity", "attempts", "aside"):
        (run / name).mkdir()
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    (run / "supervisor.lock").write_text("")
    permit.with_suffix(".used").write_text("")
    start_hash = sha(run / "start.json")
    write(run / "attempts/00.json", {"k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"],
                                     "boot": si["boot"], "argv": vlc_control.canonical("run", str(permit), "ab"),
                                     "start": start_hash, "aside": []})
    for line in vlc_checks.LINES:
        for g in range(base + 1):
            (run / line / "loop" / f"gen_{g:04d}").mkdir(parents=True)
    interrupt = {"M3": True}

    def launch(self, request, log, _kind, _reserve, _remaining):
        label = request["label"]
        log.write_text(OK_LOG)
        wall, begin = time.time_ns(), time.monotonic_ns()
        spec = next(j for j in self.plan if j["label"] == label)
        code, stop = 0, None
        if interrupt.pop(label, False):
            code, stop = -15, "marker"
        else:
            dest = self.dest(spec)
            target = dest / vlc_control.completion_file(spec)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("{}")
        time.sleep(0.001)
        return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(), "done": time.time_ns(),
                "code": code, "log": sha(log), "interrupted": stop, "attempt": request["attempt"]}

    resign = {"M": {"played_out": 100, "wrong": 0}, "L": {"played_out": 10, "wrong": 6},
              "W": {"played_out": 100, "wrong": 0}}
    patches = [
        patch.object(vlc_control, "BASE", base), patch.object(vlc_control, "N", n),
        patch.object(vlc_control.vlc_matches, "plan", lambda stopped=frozenset(): []),
        patch.object(vlc_control.vlc_matches, "decide", lambda *a: {"words": "stub"}),
        patch.object(vlc_control.Run, "launch", launch),
        patch.object(vlc_control.Run, "prepared", lambda self: {}),
        patch.object(vlc_control.Run, "calibration", lambda self: {"lines": self.active_lines()}),
        patch.object(vlc_control.tc, "source", lambda si: None),
        patch.object(vlc_control.tc, "verify_actor", lambda *a: None),
        patch.object(vlc_control, "identity_compare", lambda si: {"same": True, "differences": []}),
        patch.object(vlc_checks, "check_generation", lambda run, bank, line, g: dict(resign[line])),
        patch.object(vlc_control, "markers", lambda si: []),
    ]
    for p in patches:
        p.start()
    try:
        assert vlc_control.execute(si) == vlc_control.EXIT_PAUSED  # L2 stopped, then M3 interrupted
        assert vlc_control.stopped_lines(run) == {"L": 2}
        resume_argv = vlc_control.canonical("resume", str(permit), "ab", start_hash)
        assert vlc_control.resume(a, start_hash, resume_argv) == 0
        assert not (run / "stopped.json").exists()
        end = sha(run / "end.json")
        out = vlc_control.recount(a, end)
    finally:
        for p in reversed(patches):
            p.stop()
    assert out["stopped_lines"] == {"L": 2}
    assert out["calibration"]["lines"] == ["M", "W"]
    assert not (run / "L/loop/gen_0003").exists()
    assert (run / "W/loop/gen_0003/phase.json").exists()
    # A record naming another generation is terminal on replay.
    (run / "lines_stopped/L.json").unlink()
    write(run / "lines_stopped/L.json", {"generation": 3})
    for p in patches:
        p.start()
    try:
        with pytest.raises(ValueError, match="stopped-line record"):
            vlc_control.recount(a, end)
    finally:
        for p in reversed(patches):
            p.stop()
