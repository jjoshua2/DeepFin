"""CPU-only VLC checks: realised rates, multiplier, weighting and heads-only; schedule, resume and identity.

No GPU child and no supervisor process is started. Records and manifests are synthetic or come
from tiny CPU trainers.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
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
    phase.lr = vlc_checks.LR[line]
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


@pytest.mark.parametrize("line", ["M", "L"])
def test_rates_pass_only_when_realised(line):
    phase = _phase(line)
    phase.check_rates(*_realised(line), 0.5)
    t, s, head = _realised(line)
    ignored = "L" if line == "M" else "M"  # the other line's rate: accepted and not applied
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
        if name == "restore" and line == "M":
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


@pytest.mark.parametrize("weighting", ["sqrt", "position"])
def test_settings_carry_every_change(weighting):
    t = _q247_train()
    for line in ("M", "L"):
        out = vlc_checks.train_settings(t, line, weighting)
        assert out["lr"] == vlc_checks.LR[line]
        assert out["value_head_lr_mult"] == 0.5
        assert ("value_game_weighting" in out) is (weighting == "sqrt")
        changed = {k for k in out if out[k] != t["config"]["settings"].get(k)}
        assert changed == ({"lr"} if line == "L" else set()) | {"value_head_lr_mult"} | (
            {"value_game_weighting"} if weighting == "sqrt" else set())
    with pytest.raises(ValueError, match="line or weighting"):
        vlc_checks.train_settings(t, "M", "game")


@pytest.mark.parametrize("weighting", ["sqrt", "position"])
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
    _phase("M", weighting="position").check_train_extra({})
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
    with pytest.raises(ValueError, match="unexpected game weighting"):
        _phase("M", weighting="position").check_train_extra(_weighting())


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
    assert len(jobs) == 1 + 48 + 96
    gens = [j["label"] for j in jobs if j["kind"] == "generation"]
    assert gens[:4] == ["M248", "L248", "M249", "L249"]
    assert gens[-2:] == ["M271", "L271"]
    cells = [j for j in jobs if j["kind"] == "cell"]
    assert {(c["line"], c["generation"]) for c in cells} == {
        (line, g) for line in ("M", "L") for g in range(268, 272)} | {("Q", g) for g in range(244, 248)}
    for line in ("M", "L", "Q"):
        for s in (100, 256):
            rows = [c for c in cells if c["line"] == line and c["sims"] == s]
            assert len(rows) == 16
            assert sorted(c["chunk"] for c in rows) == list(range(16))
            assert {c["rung"] for c in rows} == {vlc_matches.RUNGS[str(s)]}
    # Same chunk, same block: every line meets the same openings in the same position of the order.
    assert [c["line"] for c in cells[:3]] == ["M", "L", "Q"]
    assert len({c["label"] for c in cells}) == 96


def test_disk_projection_and_budget():
    jobs = vlc_control.plan()
    total = vlc_control.projected_bytes(jobs, False)
    assert 33 * 2**30 < total < 36 * 2**30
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
    assert json.dumps(sorted(vlc_checks.WEIGHTINGS)) == '["position", "sqrt"]'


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
    if case == "complete aside":  # a complete output was set aside and the job drawn again
        (gen / "phase.json").write_text("{}")
    s = vlc_control.Run(si, False)
    _failure(run, s, complete=case == "complete record", log=REFUSED_LOG if case == "not admitted" else OK_LOG)
    _record(run, s, "M248", 1, 0, 1, 0, OK_LOG)
    with pytest.raises(ValueError, match=r"complete output|moved aside|fresh admission"):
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
    assert vlc_control.completion_file(s.plan[-1]) == f"summary_{s.plan[-1]['label']}.json"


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
