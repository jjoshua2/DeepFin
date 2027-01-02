"""CPU-only VN checks: the roster a VK decision gives, each line's registered levers, the lever-live checks on the
train summary and on the collect, the VK parent read in the form its pin wrote (three realised auxiliary weights)
against this run's own form (four), the per-line private copies, the interleave with H's fewer generations, pause
and resume, disk, and the claim's refusal of provisional constants. No GPU child and no supervisor process is
started; manifests are synthetic. The launch test at the end starts a real (tiny, CPU-only) child of its own and
signals nothing itself: only the supervisor's guarded group signal reaches the group it started.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest

from chess_anti_engine.utils import short_value
from scripts import vk_checks, vn_checks, vn_control
from scripts.tied_prepare import files, sha, write
from tests import late_writer
from tests import test_vm as vmt

PARENT_REV, OWN_REV = vmt.PARENT_REV, vmt.OWN_REV
B = 3  # the synthetic VK parent's final boundary (its base 1 plus its two generations)
# The registration, written out a second time: a changed table in scripts/vn_checks.py fails here.
# ══ PRE-LAUNCH AMENDMENT BLOCK (2 of 3: the test's copy of the table) ══════
# An amendment edits this line, the block of the same name in scripts/vn_checks.py and the block of the same name in
# the record. Everything else in the tests follows from these four names.
T_WEIGHT, N_H, COVERAGE_FLOOR, SMOKE_CONFIRMED = 0.25, 13, 0.99, True
# ══ END OF THE PRE-LAUNCH AMENDMENT BLOCK ══════════════════════════════════
HORIZONS = "4,8,16,32"
VK = {"M": {}, "A": {"w_soft": 1.0, "soft_policy_temp": 4.0}, "U": {"w_future": 0.15}, "S": {"policy_surprise_mix": 0.5}}
ALL_OFF = {"w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0, "soft_policy_temp": 2.0, "policy_surprise_mix": 0.0,
           "policy_surprise_cap": 0.0, "w_short_value": 0.0, "short_value_horizon": 8, "cuda_graphs": False,
           "matrix_momentum": None, "aux_optimizer": "adamw", "aurora_wide_polar": False}
SHORT = {"w_short_value": T_WEIGHT}
DEEP = {"sims": 200, "fast_sims": 32, "collect_procs": 4}
SHALLOW = {"sims": 100, "fast_sims": 16, "collect_procs": 6}
COLLECT = {**vmt.COLLECT_SETTINGS, **SHALLOW, "device": "cuda"}
DATACLASSES = {"opening": {"opening_fen_list_path": "x"}, "game": {"max_plies": 512},
               "search": {"simulations": 100, "fast_simulations": 16, "gumbel_topk": 16}}
# (winner, pair) -> line -> (VK source line, train levers, generations)
ROSTERS: dict[tuple[str, bool], dict[str, tuple[str, dict, int]]] = {
    ("M", False): {"M": ("M", {}, 24), "T": ("M", SHORT, 24), "H": ("M", {}, N_H)},
    ("A", False): {"M": ("M", {}, 24), "W": ("A", VK["A"], 24), "T": ("A", {**VK["A"], **SHORT}, 24),
                   "H": ("A", VK["A"], N_H)},
    ("U", True): {"M": ("M", {}, 24), "W": ("U", VK["U"], 24), "T": ("U", {**VK["U"], **SHORT}, 24),
                  "P": ("U", {**VK["U"], **VK["A"]}, 24), "H": ("U", VK["U"], N_H)},
    ("A", True): {"M": ("M", {}, 24), "W": ("A", VK["A"], 24), "T": ("A", {**VK["A"], **SHORT}, 24),
                  "P": ("A", {**VK["A"], **VK["U"]}, 24), "H": ("A", VK["A"], N_H)},
    ("S", False): {"M": ("M", {}, 24), "W": ("S", VK["S"], 24), "T": ("S", {**VK["S"], **SHORT}, 24),
                   "H": ("S", VK["S"], N_H)},
    # both auxiliary targets gained but the surprise line is the winner: no pair line
    ("S", True): {"M": ("M", {}, 24), "W": ("S", VK["S"], 24), "T": ("S", {**VK["S"], **SHORT}, 24),
                  "H": ("S", VK["S"], N_H)},
}
CASES = [(w, p, line) for (w, p), lines in ROSTERS.items() if (w, p) != ("S", True) for line in lines]


class Usage(NamedTuple):
    total: int
    used: int
    free: int


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Free disk and memory are set here, never read from the host: CI runners differ. The synthetic VK parent has
    two generations a line (VK registered 24; the registered count is checked by its own test)."""
    box = {"disk": 2**50, "mem_kib": 2**40}
    monkeypatch.setattr(vn_control.shutil, "disk_usage", lambda p: Usage(0, 0, box["disk"]))
    monkeypatch.setattr(vn_checks.shutil, "disk_usage", lambda p: Usage(0, 0, box["disk"]))
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: box["mem_kib"])
    monkeypatch.setattr(vk_checks, "N", 2)
    return box


# ── Synthetic summaries, in this revision's form and in the form VK's pin wrote ─

HEADS = {"w_soft": ("soft_policy_loss", "policy_soft", "soft_policy"),
         "w_future": ("future_policy_loss", "policy_future", "future_policy"),
         "w_short_value": ("sf_eval_loss", "value_sf_eval", "short_value")}


COLLECTED_T = {"short_value": {"rows": 140}}  # T's checked collect for _summary's 100 training and 40 held-out rows


def _summary(lever: dict, g: int, base: int = B, form: str = "now") -> dict:
    """The lever part of a train summary as the learn step writes it for a line with ``lever`` (window g-1, g).
    ``form`` "vk": as VK's pin wrote it (three realised auxiliary weights, no short-term value key)."""
    window = (str(g - 1), str(g))
    on = [k for k in HEADS if lever.get(k)]
    soft, future, short = (k in on for k in HEADS)
    weights = {"policy": 1.0, "wdl": 0.25, **{HEADS[k][2]: lever[k] for k in on}}
    terms = {t: {"weight": w, "grad_norm": 0.5, "share": 1 / len(weights)} for t, w in weights.items()}
    batch = {"policy_row_weight": {"min": 0.5, "max": 3.9}} if "policy_surprise_mix" in lever else {}
    held: dict = {"rows": 50, "value_nll": 0.6, "policy_ce": 1.9}
    if short:
        held.update(short_value_rows=40, short_value_ce=0.9, short_value_target_entropy=0.7)
    s: dict = {"losses": {"loss": 2.1, "policy_loss": 1.5, "wdl_loss": 0.6, **{HEADS[k][0]: 1.7 for k in on}},
               "trunk_grad_probe": {"batch": "the phase's first planned batch, unmirrored",
                                    "before": {"terms": terms, **batch}, "after": {"terms": terms, **batch}},
               "heldout_before": dict(held), "heldout_after": dict(held),
               "weight_average": {"heldout_average": dict(held)}}
    if on:
        realised = {"w_soft": lever.get("w_soft", 0.0), "w_future": lever.get("w_future", 0.0), "w_moves_left": 0.0}
        rows = {}
        for x in window:
            rows[x] = {"network_turn_rows": 100, "policy_rows": 100}
            if soft:
                rows[x]["soft_rows"] = 100
            if future:
                rows[x].update(future_rows=90, future_rows_with_legal_mask=90)
            if short:
                rows[x]["short_value_rows"] = 0 if int(x) == base else 100
        s["aux_targets"] = {
            "realised_weights": realised, "losses": {HEADS[k][0]: 1.7 for k in on}, "rows": rows,
            "soft_target": {"temperature": lever["soft_policy_temp"], "source": "stored", "rows": 200,
                            "main_policy_rows": 200} if soft else None,
            "head_param_l2_start": {HEADS[k][1]: {"l2": 3.0} for k in on},
            "head_param_l2_end": {HEADS[k][1]: {"l2": 3.1} for k in on}}
        if form == "now":
            realised["w_short_value"] = lever.get("w_short_value", 0.0)
            s["aux_targets"]["short_value"] = None
        if short:
            s["aux_targets"]["short_value"] = {
                "horizon": 8, "decay": 0.875, "slot": 1, "registered_horizons": [4, 8, 16, 32], "head": "value_sf_eval",
                "generations": {x: ({"rows_with_target": 0, "rows_without_target": 100, "mean_target_entropy": None,
                                     "mean_target": None} if int(x) == base else
                                    {"rows_with_target": 100, "rows_without_target": 0, "mean_target_entropy": 0.7,
                                     "mean_target": [0.4, 0.3, 0.3]}) for x in window},
                "loss_on_first_batch": {"batch": "b", "before": {"loss": 1.1, "rows": 8}, "after": {"loss": 0.9, "rows": 8}},
                "value_row_weight_applied": True, "value_head_lr_mult_scales_head": False}
    if "policy_surprise_mix" in lever:
        s["policy_surprise"] = {
            "mix": lever["policy_surprise_mix"],
            "generations": {x: {"policy_rows": 100, "weighted_rows": 100, "policy_rows_without_prior": 0,
                                "mean_kl": 0.3, "zero_kl_rows": 0, "all_one": False,
                                "weight": {"mean": 1.0, "min": 0.5, "max": 4.2, "p50": 0.9, "p99": 3.0},
                                "weight_max": 4.2, "one_hot": {"rows": 7, "weight_mean": 2.0, "weight_max": 3.5},
                                "weight_mean_policy_rows": 1.0} for x in window},
            "presented": {x: {"rows": 100, "policy_rows": 100, "weight_mean_policy_rows": 1.0} for x in window}}
    return json.loads(json.dumps(s))


def _edit(d: dict, path: tuple, value) -> dict:
    out = json.loads(json.dumps(d))
    at = out
    for k in path[:-1]:
        at = at[k]
    if value is _edit:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return out


def _lever(winner: str, pair: bool, line: str) -> tuple[str, dict]:
    source, lever, _ = ROSTERS[winner, pair][line]
    return source, lever


# ── A sealed VK parent with its decision file ──────────────────────────────


class Parent(NamedTuple):
    run: Path
    permit: dict
    bank: Path


def _decision(winner: str, pair: bool) -> dict:
    gains = [] if winner == "M" else ([*vn_checks.PAIR] if pair else [winner])
    if winner not in gains and winner != "M":
        gains.append(winner)
    arms = {x: {"verdict": "CLEAR GAIN" if x in gains else "NO CLEAR GAIN"} for x in ("A", "U", "S")}
    return {"arms": arms, "next_main_line": winner, "clear_gains": gains, "wave_2_adds_pair": pair,
            "unread_arms": [], "pilot": {"100": {"chosen": "e2350"}, "256": {"chosen": "n768"}}}


def _rewrite(path: Path, edit) -> None:
    data = json.loads(path.read_text())
    edit(data)
    path.unlink()
    write(path, data)


def _vk_parent(tmp: Path, winner: str = "A", pair: bool = False, form: str = "vk") -> Parent:
    """A sealed VK run: generations 1..3 of M, A, U, S (base 1, two generations of its own), whose boundary
    manifests record VK's registered settings and a summary in the form VK's pin wrote."""
    run = (tmp / "VK-20261218").resolve()
    bank = (tmp / "bank").resolve()
    bank.mkdir(parents=True, exist_ok=True)
    openings = {"path": str(tmp / "train.jsonl"), "sha256": vmt._file(tmp / "train.jsonl", "openings")}
    inherited = vmt._train_settings(0.1)
    for line in vk_checks.LINES:
        loop = run / line / "loop"
        for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json"):
            vmt._file(loop / name, name + line)
        for g in range(1, B + 1):
            vmt._generation(loop, g, PARENT_REV, 0.1, openings)
            _rewrite(loop / f"gen_{g:04d}/collect/manifest.json",
                     lambda c: c["config"].update(settings=dict(COLLECT), dataclasses=json.loads(json.dumps(DATACLASSES))))
        _rewrite(loop / f"gen_{B:04d}/train/manifest.json", lambda t, line=line: (
            t["config"].update(settings=vk_checks.line_settings(inherited, line)),
            t.update(summary=_summary(VK[line], B, form=form))))
    write(run / "start.json", {"base": 1, "N": 2, "revision": PARENT_REV, "mult": 0.5, "weighting": "sqrt",
                               "lines": list(vk_checks.LINES), "levers": vk_checks.LEVERS, "common": vk_checks.COMMON,
                               "lr": dict.fromkeys(vk_checks.LINES, vmt.LR), "w_wdl": dict.fromkeys(vk_checks.LINES, 0.1)})
    generations = {}
    for line in vk_checks.LINES:
        gen = run / line / "loop" / f"gen_{B:04d}"
        write(gen / "phase.json", {"line": line, "generation": B, "start_sha": sha(run / "start.json"),
                                   "collect_sha": sha(gen / "collect/manifest.json"),
                                   "train_sha": sha(gen / "train/manifest.json")})
        generations[line] = [{"generation": 2, "seal": "x"}, {"generation": B, "seal": sha(gen / "phase.json")}]
    write(run / "end.json", {"start": sha(run / "start.json"), "stopped": {}, "generations": generations})
    decision = tmp / "panel" / "decision.json"
    decision.parent.mkdir(exist_ok=True)
    decision.write_text(json.dumps(_decision(winner, pair)))
    permit = {"run": str(run), "end_sha256": sha(run / "end.json"),
              "decision": {"file": str(decision.resolve()), "sha256": sha(decision)}}
    return Parent(run, permit, bank)


def _stored(_run, _bank, decision, _end_sha) -> dict:
    """In place of the recount: the stored decision (the recount itself has its own test)."""
    return json.loads(Path(decision).read_text())


def _reseal(p: Parent, line: str, edit, stage: str = "train") -> dict:
    """Edit a boundary manifest of the parent and reseal the run around it, as a parent that was sealed so."""
    gen = p.run / line / f"loop/gen_{B:04d}"
    _rewrite(gen / stage / "manifest.json", edit)
    ph = json.loads((gen / "phase.json").read_text())
    ph[f"{stage}_sha"] = sha(gen / stage / "manifest.json")
    (gen / "phase.json").write_text(json.dumps(ph))
    end = json.loads((p.run / "end.json").read_text())
    end["generations"][line][-1]["seal"] = sha(gen / "phase.json")
    (p.run / "end.json").write_text(json.dumps(end))
    return dict(p.permit, end_sha256=sha(p.run / "end.json"))


def _authorized(tmp: Path, p: Parent, permit: dict | None = None, round_trip: Any = lambda parent: None) -> dict:
    """The supervisor's own authorization of a permit naming ``p`` (the source pin, the VSC evidence, the recount
    and the settings classes replaced: each has its own test)."""
    tmp = tmp.resolve()
    vsc = tmp / "VSC"
    vsc.mkdir(exist_ok=True)
    (vsc / "end.json").write_text("{}")
    path = tmp / "permit.json"
    path.write_text(json.dumps({"run": str(tmp / "VN-20261219"), "bank": str(p.bank), "revision": OWN_REV,
                                "native": {}, "gpu_python": "/py", "vsc": str(vsc), "parent": permit or p.permit}))
    with patch.object(vn_control.tc, "source", lambda a: None), patch.object(vn_control, "VSC_NAME", "VSC"), \
            patch.object(vn_control, "VSC_END", sha(vsc / "end.json")), \
            patch.object(vn_control, "recount_decision", _stored), \
            patch.object(vn_checks, "settings_round_trip", round_trip):
        return vn_control.authorization(path, sha(path))


def _vn_run(tmp: Path, p: Parent) -> Path:
    a = _authorized(tmp, p)
    run = Path(a["run"])
    run.mkdir()
    write(run / "start.json", vn_control.start(a, 10, 0, 0, "b"))
    return run


# ── The registration ───────────────────────────────────────────────────────


def test_the_registered_table():
    assert (vn_checks.N, vn_checks.N_H, vn_checks.T_WEIGHT) == (24, N_H, T_WEIGHT)
    assert vn_checks.COVERAGE_FLOOR == COVERAGE_FLOOR
    assert vn_checks.SMOKE_CONFIRMED is SMOKE_CONFIRMED
    assert vn_checks.valid_n_h(vn_checks.N_H)
    assert (vn_checks.HORIZON, vn_checks.HORIZONS) == (8, HORIZONS)
    assert vn_checks.DEEP == DEEP
    assert vn_checks.PARENT_COLLECT == SHALLOW
    assert vn_checks.LINES == ("M", "W", "T", "P", "H")
    assert vn_checks.CONTROL == "M"
    assert vn_checks.VK_PIN_WEIGHTS == ("w_soft", "w_future", "w_moves_left")
    assert vn_checks.RUN_PREFIX == "VN"


@pytest.mark.parametrize(("winner", "pair"), list(ROSTERS))
def test_roster_and_levers_follow_the_vk_decision(winner, pair):
    """Mutants caught here: T forked from M instead of C, P given the base line's own lever again, the pair run on
    the surprise line, H given the short-term value weight, H's generation count."""
    want = ROSTERS[winner, pair]
    lines = vn_checks.roster(winner, pair)
    assert list(lines) == list(want)  # round order
    for line, (source, lever, n) in want.items():
        assert lines[line] == {"source": source, "n": n}
        assert vn_checks.levers(line, source) == lever
        assert vn_checks.lever_values(line, source) == {**ALL_OFF, "trunk_grad_probe": True, **lever}
        assert vn_checks.added_collect(line) == ({"short_value_horizons": HORIZONS} if line == "T"
                                                 else DEEP if line == "H" else {})
    c = "W" if "W" in want else "M"
    for line in want:
        if line != "M":
            assert vn_checks.control_of(line, list(want)) == ("M" if line == "W" else c)


def test_names_are_the_learn_steps_and_the_collects_own():
    """Every name vn_checks takes from #2048, against the tables it came from: a rename there fails here instead
    of registering a setting that is accepted and ignored."""
    from dataclasses import fields

    from chess_anti_engine.simple_rl import collect, learn

    assert vn_checks.SHORT_WEIGHT in learn.AUX_TARGET_KEYS
    assert vn_checks.SHORT_WEIGHT in learn.LEVER_OFF_SETTINGS
    assert learn.LEVER_OFF_SETTINGS[vn_checks.SHORT_HORIZON] == vn_checks.HORIZON
    assert learn.AUX_HEAD_MODULES[vn_checks.SHORT_WEIGHT] == vn_checks.SHORT_HEAD_CHECKPOINT
    assert vk_checks.AUX[vn_checks.SHORT_WEIGHT][1] == vn_checks.SHORT_HEAD_CHECKPOINT
    assert set(vn_checks.VK_PIN_WEIGHTS) | {vn_checks.SHORT_WEIGHT} == set(learn.AUX_TARGET_KEYS)
    assert vn_checks.SHORT_COLLECT in {f.name for f in fields(collect.CollectSettings)}
    assert vn_checks.SHORT_COLLECT in collect.COLLECT_OFF_SETTINGS
    assert {*vn_checks.DEEP, *vn_checks.PARENT_COLLECT} <= {f.name for f in fields(collect.CollectSettings)}
    assert [int(x) for x in vn_checks.HORIZONS.split(",")] == list(learn.SHORT_VALUE_HORIZONS)
    assert vn_checks.HORIZON in learn.SHORT_VALUE_HORIZONS
    # the trained weight is a legal one, and the horizon is the default (so recorded settings carry no horizon key)
    built = learn.TrainSettings(w_short_value=vn_checks.T_WEIGHT)
    built.validate()
    assert learn.recorded_settings(built)[vn_checks.SHORT_WEIGHT] == T_WEIGHT
    assert vn_checks.SHORT_HORIZON not in learn.recorded_settings(built)


def _real_parent(tmp: Path, winner: str) -> dict:
    """A parent record whose boundary manifests carry settings this revision's classes really record."""
    from chess_anti_engine.simple_rl import collect, learn

    arch = {"input_history_encoding": "none", "input_extra_features": "v2_threats"}
    lines = {}
    for line, v in vn_checks.roster(winner, winner in vn_checks.PAIR).items():
        gen = tmp / v["source"] / "gen_0003"
        if not gen.exists():
            cs = collect.CollectSettings(games=3840, sims=100, fast_sims=16, full_prob=0.25, collect_procs=6)
            ts = learn.recorded_settings(learn.TrainSettings())
            assert not set(ts) & set(vk_checks.OFF)
            configs = collect.build_configs(cs, arch, gen / "collect/starts.txt")
            for stage in ("collect", "train"):
                (gen / stage).mkdir(parents=True)
            write(gen / "collect/manifest.json", {"config": {
                "settings": cs.recorded_settings(),
                "dataclasses": json.loads(json.dumps(collect.recorded_dataclasses(configs)))}})
            write(gen / "train/manifest.json", {"config": {
                "arch": arch, "settings": vk_checks.line_settings(ts, v["source"])}})
        lines[line] = {"loop": str(tmp / v["source"]), "base": 3, "source": v["source"]}
    return {"lines": lines}


@pytest.mark.parametrize("winner", ["M", "A", "U", "S"])
def test_every_lines_settings_validate_record_and_build_the_expected_dataclasses(tmp_path, winner):
    """The claim's check on real settings objects: each line's train and collect settings build, validate and are
    recorded unchanged, and the dataclasses the collect would record are the parent's with the line's own edit."""
    parent = _real_parent(tmp_path, winner)
    vn_checks.settings_round_trip(parent)
    c = json.loads((tmp_path / "M/gen_0003/collect/manifest.json").read_text())["config"]["dataclasses"]
    deep = vn_checks.expected_dataclasses(c, "H")
    assert (deep["search"]["simulations"], deep["search"]["fast_simulations"]) == (200, 32)
    assert vn_checks.expected_dataclasses(c, "T")["game"]["short_value_horizons"] == HORIZONS
    assert vn_checks.expected_dataclasses(c, "M") == vn_checks.expected_dataclasses(c, "W") == c
    with patch.object(vn_checks, "T_WEIGHT", -1.0), pytest.raises((ValueError, TypeError)):
        vn_checks.settings_round_trip(parent)
    with patch.object(vn_checks, "SHORT_WEIGHT", "w_short"), pytest.raises((TypeError, ValueError, KeyError)):
        vn_checks.settings_round_trip(parent)
    with patch.object(vn_checks, "HORIZONS", "4,8,9"), pytest.raises((ValueError, TypeError)):
        vn_checks.settings_round_trip(parent)
    with patch.object(vn_checks, "DEEP_RECORDED", {("search", "simulations"): 200}), \
            pytest.raises(ValueError, match="recorded dataclasses of line H"):
        vn_checks.settings_round_trip(parent)


def test_the_claim_refuses_a_collector_that_names_the_gap_causes_differently(tmp_path):
    """T's collect check asks for the collector's own causes; a mismatch either way refuses in ``authorization``, so
    the permit stays unused and no run directory exists, instead of ending the run at T's first collect."""
    causes = short_value.SHORT_VALUE_GAP_CAUSES
    assert causes == vn_checks.SHORT_GAPS
    vn_checks.settings_round_trip({"lines": {}})  # the comparisons that need no parent line
    real, p = vn_checks.settings_round_trip, _vk_parent(tmp_path, "M")
    for other in (causes[:-1], (*causes, "a_new_cause"), (*causes[:-1], "no_record")):
        with patch.object(short_value, "SHORT_VALUE_GAP_CAUSES", other):
            with pytest.raises(ValueError, match="the collector counts missing short-term value targets by"):
                real({"lines": {}})
            with pytest.raises(ValueError, match="the collector counts missing short-term value targets by"):
                _authorized(tmp_path, p, round_trip=real)
    assert not (tmp_path / "permit.used").exists()
    assert not (tmp_path / "VN-20261219").exists()


def test_deep_collection_fits_four_processes_and_not_six():
    """Why H runs four processes: the collect's own memory arithmetic at 200 searches."""
    from chess_anti_engine.simple_rl import collect

    def need(**kw):
        return collect.vram_need_gib(collect.CollectSettings(games=3840, concurrency=128, full_prob=0.25,
                                                             device="cuda", **kw))

    usable = collect.VRAM_USABLE_FRACTION * 32  # of the 32 GiB card
    assert need(**DEEP) < usable < need(**{**DEEP, "collect_procs": 6})
    assert need(**SHALLOW) < usable


class _Phase(NamedTuple):
    """What the child's settings checks read of a phase."""
    line: str
    source: str
    train: dict
    lr: float
    w_wdl: float
    weighting: str


def _child_phase(line: str, source: str, lever: dict) -> _Phase:
    from chess_anti_engine.simple_rl import learn

    base = learn.TrainSettings(device="cpu", lr=vmt.LR, w_wdl=0.25, value_head_lr_mult=0.5,
                               value_game_weighting="sqrt", optimizer_state="continue",
                               reapply_optimizer_hparams=True, weight_average="ema", weight_average_decay=0.996)
    base.validate()
    return _Phase(line, source, {**learn.recorded_settings(base), "trunk_grad_probe": True, **lever}, vmt.LR, 0.25, "sqrt")


@pytest.mark.parametrize(("winner", "pair", "line"), CASES)
def test_each_lines_levers_reach_the_childs_settings_object(winner, pair, line):
    from scripts import rl_vn_phase

    source, lever = _lever(winner, pair, line)
    t = rl_vn_phase.train_settings(_child_phase(line, source, lever))  # pyright: ignore[reportArgumentType]
    for k, v in {**ALL_OFF, "trunk_grad_probe": True, **lever}.items():
        assert getattr(t, k) == v


@pytest.mark.parametrize(("line", "source", "lever"), [
    ("T", "M", {}),                                        # the short-term value weight dropped
    ("T", "A", VK["A"]),                                   # ... on a line that keeps its inherited lever
    ("T", "M", {"w_short_value": 0.5}),                    # another weight
    ("T", "M", {**SHORT, "short_value_horizon": 16}),      # another horizon
    ("T", "A", SHORT),                                     # the inherited lever dropped
    ("H", "M", SHORT),                                     # T's lever on H
    ("M", "M", SHORT),                                     # ... on the control
    ("W", "A", {**VK["A"], **SHORT}),                      # ... on the repeat line
    ("W", "A", {}),                                        # the repeat line without its lever
    ("P", "A", VK["A"]),                                   # the pair without the other target
    ("P", "A", {**VK["A"], **VK["S"]}),                    # the pair given the surprise weighting instead
    ("P", "U", {**VK["U"], **VK["A"], **SHORT}),           # three levers
])
def test_a_swapped_or_dropped_lever_is_refused_by_the_child(line, source, lever):
    from scripts import rl_vn_phase

    with pytest.raises(ValueError, match=f"lever settings of line {line}"):
        rl_vn_phase.train_settings(_child_phase(line, source, lever))  # pyright: ignore[reportArgumentType]


# ── The levers are proven live from the sealed train summary ───────────────


@pytest.mark.parametrize(("winner", "pair", "line"), CASES)
@pytest.mark.parametrize("g", [B + 1, B + 2])
def test_lever_check_accepts_each_lines_own_summary(winner, pair, line, g):
    source, lever = _lever(winner, pair, line)
    seen = vn_checks.lever_live(line, source, _summary(lever, g), (g - 1, g), B)
    if line == "T":
        sv = seen["short_value"]
        assert sv["horizon"] == 8
        assert sv["rows_with_target"] == {str(g - 1): 0 if g - 1 == B else 100, str(g): 100}
        assert sv["first_batch_loss"] == {"before": 1.1, "after": 0.9}
        assert sv["heldout"]["short_value_rows"] == 40
        assert seen["head_l2"]["value_sf_eval"] == [3.0, 3.1]
        assert set(seen["trunk_grad"]["after"]) >= {"policy", "wdl", "short_value"}
    else:
        assert seen["short_value"] == {}
        assert "short_value" not in seen["trunk_grad"]["after"]


SV = ("aux_targets", "short_value")
T_INERT = [
    (("aux_targets", "realised_weights", "w_short_value"), 0.0),
    (("aux_targets", "realised_weights", "w_short_value"), 0.5),
    (("aux_targets", "realised_weights", "w_short_value"), _edit),     # the three-key form of VK's pin
    ((*SV,), None),
    ((*SV, "horizon"), 16),
    ((*SV, "generations", str(B + 2), "rows_with_target"), 0),
    ((*SV, "generations", str(B + 1), "rows_with_target"), 0),          # the older half, past the fork
    ((*SV, "value_row_weight_applied"), False),
    ((*SV, "value_head_lr_mult_scales_head"), True),
    ((*SV, "loss_on_first_batch", "after", "loss"), 0.0),
    ((*SV, "loss_on_first_batch", "before", "loss"), None),
    (("aux_targets", "rows", str(B + 2), "short_value_rows"), 0),
    (("losses", "sf_eval_loss"), _edit),
    (("losses", "sf_eval_loss"), 0.0),
    (("aux_targets", "head_param_l2_end", "value_sf_eval", "l2"), 3.0),  # the head did not move
    (("aux_targets", "head_param_l2_end", "value_sf_eval"), _edit),
    (("trunk_grad_probe", "after", "terms", "short_value"), _edit),
    (("trunk_grad_probe", "before", "terms", "short_value", "grad_norm"), 0.0),
    (("trunk_grad_probe", "after", "terms", "short_value", "weight"), 0.5),
    (("heldout_after", "short_value_rows"), 0),
    (("heldout_after", "short_value_rows"), _edit),
    (("heldout_before", "short_value_ce"), None),
    (("weight_average", "heldout_average", "short_value_rows"), 0),
    (("weight_average", "heldout_average", "short_value_target_entropy"), _edit),
]


@pytest.mark.parametrize(("path", "value"), T_INERT)
@pytest.mark.parametrize("winner", ["M", "A"])
def test_lever_check_rejects_a_t_summary_that_shows_the_short_value_term_inert(winner, path, value):
    source, lever = _lever(winner, False, "T")
    good = _summary(lever, B + 2)
    vn_checks.lever_live("T", source, good, (B + 1, B + 2), B)
    with pytest.raises((ValueError, KeyError, TypeError)):
        vn_checks.lever_live("T", source, _edit(good, path, value), (B + 1, B + 2), B)


def test_the_fork_window_mixes_a_generation_without_the_target_and_one_with():
    """T's first phase presents the parent's last generation (no target stored) beside its own first: accepted.
    Rows with a target in the fork boundary's generation are not: the parent never stored one."""
    good = _summary(SHORT, B + 1)
    seen = vn_checks.lever_live("T", "M", good, (B, B + 1), B)
    assert seen["short_value"]["rows_with_target"] == {str(B): 0, str(B + 1): 100}
    assert seen["short_value"]["rows_without_target"] == {str(B): 100, str(B + 1): 0}
    with pytest.raises(ValueError, match="fork boundary"):
        vn_checks.lever_live("T", "M", _edit(good, (*SV, "generations", str(B), "rows_with_target"), 5), (B, B + 1), B)
    with pytest.raises(ValueError, match="newest generation"):
        vn_checks.lever_live("T", "M", _edit(good, (*SV, "generations", str(B + 1), "rows_with_target"), 0), (B, B + 1), B)
    with pytest.raises(ValueError, match="rows"):  # the phase's own window, not another generation's
        vn_checks.lever_live("T", "M", _summary(SHORT, B + 2), (B + 2, B + 3), B)


def test_an_older_own_generation_without_the_target_and_an_extra_generation_are_rejected():
    good = _summary(SHORT, B + 2)
    # the older generation of the window is this run's own (past the fork): it must carry the target. Both records
    # are edited together, so only that requirement can reject it.
    none = _edit(good, (*SV, "generations", str(B + 1), "rows_with_target"), 0)
    none = _edit(none, ("aux_targets", "rows", str(B + 1), "short_value_rows"), 0)
    with pytest.raises(ValueError, match=f"generation {B + 1} has no row with the target"):
        vn_checks.lever_live("T", "M", none, (B + 1, B + 2), B)
    # a generation in the record that is not in the phase's window
    extra = _edit(good, (*SV, "generations", str(B)), good["aux_targets"]["short_value"]["generations"][str(B + 1)])
    with pytest.raises(ValueError, match="horizon or window"):
        vn_checks.lever_live("T", "M", extra, (B + 1, B + 2), B)
    missing = _edit(good, (*SV, "generations", str(B + 1)), _edit)
    with pytest.raises(ValueError, match="horizon or window"):
        vn_checks.lever_live("T", "M", missing, (B + 1, B + 2), B)


@pytest.mark.parametrize(("winner", "pair", "line"), [c for c in CASES if c[2] != "T"])
def test_every_other_line_rejects_any_trace_of_the_short_value_term(winner, pair, line):
    source, lever = _lever(winner, pair, line)
    good = _summary(lever, B + 2)
    vn_checks.lever_live(line, source, good, (B + 1, B + 2), B)
    # T's whole summary (the same inherited lever plus the term)
    with pytest.raises(ValueError, match=line):
        vn_checks.lever_live(line, source, _summary({**lever, **SHORT}, B + 2), (B + 1, B + 2), B)
    for reading in ("heldout_before", "heldout_after"):
        with pytest.raises(ValueError, match="held-out"):
            vn_checks.lever_live(line, source, _edit(good, (reading, "short_value_rows"), 0), (B + 1, B + 2), B)
    with pytest.raises(ValueError, match="held-out"):
        vn_checks.lever_live(line, source, _edit(good, ("weight_average", "heldout_average", "short_value_ce"), 0.9),
                             (B + 1, B + 2), B)
    if "aux_targets" in good:
        record = _summary(SHORT, B + 2)["aux_targets"]["short_value"]
        for path, value in ((SV, record), (("aux_targets", "rows", str(B + 2), "short_value_rows"), 0),
                            (("aux_targets", "realised_weights", "w_short_value"), T_WEIGHT)):
            with pytest.raises(ValueError, match=line):
                vn_checks.lever_live(line, source, _edit(good, path, value), (B + 1, B + 2), B)


@pytest.mark.parametrize(("line", "source", "other"), [
    ("M", "M", VK["A"]), ("M", "M", VK["S"]), ("W", "A", {}), ("W", "A", VK["U"]), ("W", "U", VK["A"]),
    ("W", "S", {}), ("H", "A", {}), ("H", "M", VK["A"]), ("T", "A", SHORT), ("T", "M", {**VK["A"], **SHORT}),
    ("P", "A", VK["A"]), ("P", "A", VK["U"]), ("P", "U", {**VK["U"], **VK["S"]}),
    ("P", "A", {**VK["A"], **VK["U"], **SHORT}),
])
def test_lever_check_rejects_another_lines_summary(line, source, other):
    with pytest.raises((ValueError, KeyError, TypeError)):
        vn_checks.lever_live(line, source, _summary(other, B + 2), (B + 1, B + 2), B)


# ── The revision boundary: VK's pin wrote three realised weights, this revision writes four ──


@pytest.mark.parametrize("source", ["A", "U"])
def test_the_parents_three_key_summary_is_accepted_for_the_parent_only(source):
    lever = VK[source]
    old, new = _summary(lever, B, form="vk"), _summary(lever, B, form="now")
    assert set(old["aux_targets"]["realised_weights"]) == {"w_soft", "w_future", "w_moves_left"}
    assert set(new["aux_targets"]["realised_weights"]) == {"w_soft", "w_future", "w_moves_left", "w_short_value"}
    assert "short_value" not in old["aux_targets"]
    assert new["aux_targets"]["short_value"] is None
    vn_checks.parent_lever(source, old, B)
    with pytest.raises(ValueError, match="realised auxiliary weights"):  # a parent in this revision's form is not VK's
        vn_checks.parent_lever(source, new, B)
    with pytest.raises(ValueError, match="newer than VK's pin"):
        vn_checks.parent_lever(source, {**old, "aux_targets": {**old["aux_targets"], "short_value": None}}, B)
    # This run's own generation of the same lever must carry the current form.
    own_new = _summary(lever, B + 2)
    vn_checks.lever_live("W", source, own_new, (B + 1, B + 2), B)
    own_old = _summary(lever, B + 2, form="vk")
    with pytest.raises(ValueError, match="realised auxiliary weights"):
        vn_checks.lever_live("W", source, own_old, (B + 1, B + 2), B)
    # the current weights but the record key missing: still not this revision's record
    with pytest.raises(ValueError, match="short-term value record"):
        vn_checks.lever_live("W", source, _edit(own_new, SV, _edit), (B + 1, B + 2), B)


@pytest.mark.parametrize("source", ["M", "S"])
def test_a_parent_line_without_an_auxiliary_record_reads_the_same_in_both_forms(source):
    old = _summary(VK[source], B, form="vk")
    assert "aux_targets" not in old
    vn_checks.parent_lever(source, old, B)
    assert vn_checks.lever_live("M" if source == "M" else "W", source, _summary(VK[source], B + 2), (B + 1, B + 2), B)


def test_parent_lever_must_be_live_at_the_boundary():
    with pytest.raises(ValueError, match="A: "):
        vn_checks.parent_lever("A", _summary({}, B, form="vk"), B)
    with pytest.raises(ValueError, match="M: "):
        vn_checks.parent_lever("M", _summary(VK["S"], B, form="vk"), B)


# ── The collect's levers ───────────────────────────────────────────────────


def _short_stats(rows: int, of_rows: int) -> dict:
    """The collect's ``short_value`` record in stats.json, with #2052's coverage counts."""
    return {"horizons": [4, 8, 16, 32], "rows": rows, "of_rows": of_rows, "rows_without_target": of_rows - rows,
            "single_reply_plies": 1788,
            "games_with_gap": {"stockfish_ply": 0, "two_search_records": 0, "no_search_record": 0 if rows == of_rows else 3}}


def _collect(line: str) -> tuple[dict, dict]:
    """(collect manifest, stats.json) as a collect of ``line`` records them."""
    deep = DEEP if line == "H" else SHALLOW
    settings = {**COLLECT, **deep}
    game: dict = {"max_plies": 512}
    stats: dict = {"rows": 68000, "rows_by_search_budget": {str(deep["sims"]): 17000}}
    if line == "T":
        settings["short_value_horizons"] = HORIZONS
        game["short_value_horizons"] = HORIZONS
        stats["short_value"] = _short_stats(68000, 68000)
    c = {"collect_procs": deep["collect_procs"], "config": {"settings": settings, "dataclasses": {
        "game": game, "search": {"simulations": deep["sims"], "fast_simulations": deep["fast_sims"], "gumbel_topk": 16}}}}
    return c, stats


@pytest.mark.parametrize("line", ["M", "W", "T", "P", "H"])
def test_collect_check_accepts_each_lines_own_collect_and_no_other(line):
    c, st = _collect(line)
    seen = vn_checks.collect_live(line, c, st)
    assert seen["searches"] == ([200, 32] if line == "H" else [100, 16])
    assert seen["collect_procs"] == (4 if line == "H" else 6)
    assert seen["gumbel_topk"] == 16
    assert ("short_value" in seen) == (line == "T")
    if line == "T":
        assert seen["short_value"] == {
            "rows": 68000, "of_rows": 68000, "share": 1.0, "rows_without_target": 0, "single_reply_plies": 1788,
            "games_with_gap": {"stockfish_ply": 0, "two_search_records": 0, "no_search_record": 0}}
    kind = {"M": "plain", "W": "plain", "P": "plain", "T": "T", "H": "H"}
    for other in ("M", "T", "H"):
        if kind[other] != kind[line]:
            with pytest.raises((ValueError, KeyError, TypeError)):
                vn_checks.collect_live(line, *_collect(other))


@pytest.mark.parametrize(("line", "where", "path", "value"), [
    ("T", "stats", ("short_value",), _edit),
    ("T", "stats", ("short_value", "rows"), 0),
    ("T", "stats", ("short_value", "horizons"), [8]),
    ("T", "stats", ("short_value", "of_rows"), 67000),
    ("T", "stats", ("short_value", "rows_without_target"), _edit),     # a revision without #2052
    ("T", "stats", ("short_value", "single_reply_plies"), _edit),
    ("T", "stats", ("short_value", "games_with_gap"), _edit),
    ("T", "stats", ("short_value", "games_with_gap"), 0),
    ("T", "stats", ("short_value", "games_with_gap", "no_search_record"), _edit),
    ("T", "stats", ("short_value", "rows_without_target"), 1),         # does not add up with rows and of_rows
    ("H", "stats", ("rows_by_search_budget",), {"100": 17000}),
    ("H", "manifest", ("collect_procs",), 6),
    ("H", "manifest", ("config", "settings", "fast_sims"), 16),
    ("H", "manifest", ("config", "dataclasses", "search", "simulations"), 100),
    ("H", "manifest", ("config", "dataclasses", "search", "fast_simulations"), 16),
    ("M", "manifest", ("collect_procs",), 4),
    ("M", "manifest", ("config", "dataclasses", "search", "fast_simulations"), 32),
    ("W", "manifest", ("config", "settings", "sims"), 200),
    ("P", "stats", ("rows_by_search_budget",), {"200": 17000}),
])
def test_collect_check_rejects_an_inert_or_foreign_collect_lever(line, where, path, value):
    c, st = _collect(line)
    vn_checks.collect_live(line, c, st)
    if where == "stats":
        st = _edit(st, path, value)
    else:
        c = _edit(c, path, value)
    with pytest.raises((ValueError, KeyError, TypeError)):
        vn_checks.collect_live(line, c, st)


@pytest.mark.parametrize("floor", [COVERAGE_FLOOR, 0.5])
def test_a_collect_that_stores_the_target_on_too_few_rows_is_rejected(monkeypatch, floor):
    """The share is the collect's own count of the written rows (stats.json), against the registered floor. 73.6% is
    what the pre-launch smoke's collect stored before #2052. The counts behind a share reach the health line."""
    monkeypatch.setattr(vn_checks, "COVERAGE_FLOOR", floor)
    c, st = _collect("T")
    st["short_value"].pop("games_with_gap")
    with pytest.raises(ValueError, match="without #2052"):
        vn_checks.collect_live("T", c, st)
    further = _edit(_collect("T")[1], ("short_value", "games_with_gap", "a_new_cause"), 2)  # accepted, and reported
    assert vn_checks.collect_live("T", c, further)["short_value"]["games_with_gap"]["a_new_cause"] == 2
    least = round(floor * 68000)
    for rows, ok in ((least, True), (least - 1, False), (round(0.736 * 68000), floor < 0.736), (68000, True)):
        at = {**st, "short_value": _short_stats(rows, 68000)}
        if ok:
            seen = vn_checks.collect_live("T", c, at)["short_value"]
            assert (seen["share"], seen["rows_without_target"]) == (rows / 68000, 68000 - rows)
            assert seen["games_with_gap"] == at["short_value"]["games_with_gap"]
        else:
            with pytest.raises(ValueError, match="carry the short-term value target, below the floor"):
                vn_checks.collect_live("T", c, at)


def _collect_phase(tmp: Path, line: str, collect_of: str | None = None):
    """What the child's settings builder reads of a phase of ``line`` (on M), built from real settings objects;
    ``collect_of``: record another line's collect settings instead."""
    from types import SimpleNamespace

    from chess_anti_engine.simple_rl import collect

    arch = {"input_history_encoding": "none", "input_extra_features": "v2_threats"}
    d = tmp / "gen_0004"
    cs = collect.CollectSettings(games=3840, sims=100, fast_sims=16, full_prob=0.25, collect_procs=6,
                                 search_heads_only=True)
    parent = json.loads(json.dumps(collect.recorded_dataclasses(
        collect.build_configs(cs, arch, d / "collect/starts.txt"))))
    base = _child_phase(line, "M", ROSTERS["M", False].get(line, ("M", {}, 0))[1])
    return SimpleNamespace(line=line, source="M", train=base.train, lr=base.lr, w_wdl=base.w_wdl,
                           weighting=base.weighting, arch=arch, d=d, shape=vn_checks.VnPhase.shape,
                           collect={**cs.recorded_settings(), **vn_checks.added_collect(collect_of or line)},
                           dataclasses=vn_checks.expected_dataclasses(parent, collect_of or line))


@pytest.mark.parametrize("line", ["M", "T", "H"])
def test_the_childs_collect_settings_object_holds_the_lines_collect_lever_and_no_other(tmp_path, line):
    from scripts import rl_vn_phase

    c, _ = rl_vn_phase.settings(_collect_phase(tmp_path, line))  # pyright: ignore[reportArgumentType]
    assert (c.sims, c.fast_sims, c.collect_procs) == ((200, 32, 4) if line == "H" else (100, 16, 6))
    assert c.short_value_horizons == (HORIZONS if line == "T" else "")
    for other in ("M", "T", "H"):
        if other != line:
            with pytest.raises(ValueError, match=f"collect lever settings of line {line}"):
                rl_vn_phase.settings(_collect_phase(tmp_path, line, collect_of=other))  # pyright: ignore[reportArgumentType]


# ── The parent: a sealed VK run and its decision ───────────────────────────


@pytest.mark.parametrize(("winner", "pair"), [k for k in ROSTERS if k != ("S", True)])
def test_parent_boundary_gives_every_line_its_vk_source_boundary(tmp_path, winner, pair):
    p = _vk_parent(tmp_path, winner, pair)
    out = vn_checks.parent_boundary(p.permit, p.bank, _stored)
    want = ROSTERS[winner, pair]
    assert (out["kind"], out["winner"], out["pair"], out["base"]) == ("VK", winner, pair, B)
    assert list(out["lines"]) == list(want)
    for line, (source, _, _) in want.items():
        b = out["lines"][line]
        assert b["source"] == source
        assert b["loop"] == str(p.run / source / "loop")
        assert b["raw"] == sha(p.run / source / f"loop/gen_{B:04d}/train/model.pt")
        assert b["seal"] == sha(p.run / source / f"loop/gen_{B:04d}/phase.json")
    assert set(p.permit) == vn_checks.PARENT_FIELDS == {"run", "end_sha256", "decision"}


def test_parent_refusals(tmp_path, monkeypatch):
    p = _vk_parent(tmp_path, "A")
    ok = vn_checks.parent_boundary
    with pytest.raises(ValueError, match="end seal"):
        ok(dict(p.permit, end_sha256="0" * 64), p.bank, _stored)
    with pytest.raises(ValueError, match="parent fields"):
        ok({**p.permit, "line": "A"}, p.bank, _stored)
    with pytest.raises(ValueError, match="decision digest"):
        ok(dict(p.permit, decision={**p.permit["decision"], "sha256": "0" * 64}), p.bank, _stored)
    with pytest.raises(ValueError, match="decision fields"):
        ok(dict(p.permit, decision=None), p.bank, _stored)
    # a VM-kind run is not a parent of this run
    other = p.run.with_name("VM-20261218")
    p.run.rename(other)
    with pytest.raises(ValueError, match="VK-kind"):
        ok(dict(p.permit, run=str(other)), p.bank, _stored)
    other.rename(p.run)
    (p.run / "stopped.json").write_text("{}")
    with pytest.raises(ValueError, match="stopped parent"):
        ok(p.permit, p.bank, _stored)
    (p.run / "stopped.json").unlink()
    monkeypatch.setattr(vk_checks, "N", 24)  # VK as registered ran 24 generations a line
    with pytest.raises(ValueError, match="not VK as registered"):
        ok(p.permit, p.bank, _stored)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda d: d.update(next_main_line="U"), "decision winner"),          # a winner that did not read CLEAR GAIN
    (lambda d: d.update(next_main_line="V"), "decision winner"),
    (lambda d: d.update(wave_2_adds_pair="yes"), "decision winner"),
])
def test_a_decision_that_does_not_name_a_gaining_line_is_refused(tmp_path, edit, message):
    p = _vk_parent(tmp_path, "A")

    def stored(run, bank, decision, end_sha):
        d = _stored(run, bank, decision, end_sha)
        edit(d)
        return d

    with pytest.raises(ValueError, match=message):
        vn_checks.parent_boundary(p.permit, p.bank, stored)


def test_the_decision_is_recounted_from_its_own_cells(tmp_path, monkeypatch):
    """recount_decision calls VK's own panel with the pilot's chosen rungs, against the parent's end seal, and
    refuses a stored decision that differs."""
    from scripts import vk_panel

    p = _vk_parent(tmp_path, "A")
    decision = Path(p.permit["decision"]["file"])
    seen = {}

    def decide(run, bank, out, rungs, end_sha):
        seen.update(run=run, bank=bank, out=out, rungs=rungs, end_sha=end_sha)
        return seen["answer"]

    monkeypatch.setattr(vk_panel, "decide", decide)
    seen["answer"] = _decision("A", False)
    assert vn_checks.recount_decision(p.run, p.bank, decision, "e" * 64)["next_main_line"] == "A"
    assert seen["rungs"] == {"100": "e2350", "256": "n768"}
    assert (seen["run"], seen["bank"], seen["out"], seen["end_sha"]) == (p.run, p.bank, decision.parent, "e" * 64)
    seen["answer"] = _decision("U", False)
    with pytest.raises(ValueError, match="does not recount"):
        vn_checks.recount_decision(p.run, p.bank, decision, "e" * 64)
    assert vn_control.recount_decision is vn_checks.recount_decision


def test_a_stopped_or_unregistered_parent_line_is_refused(tmp_path):
    p = _vk_parent(tmp_path, "A")
    # the source line records something other than VK's registered settings
    permit = _reseal(p, "A", lambda t: t["config"]["settings"].update(w_soft=8.0))
    with pytest.raises(ValueError, match="does not record VK's registered settings"):
        vn_checks.parent_boundary(permit, p.bank, _stored)


@pytest.mark.parametrize(("line", "edit", "message"), [
    ("A", lambda t: t["config"]["settings"].pop("trunk_grad_probe"), "registered settings"),   # no probe
    ("M", lambda t: t["config"]["settings"].update(w_future=0.15), "registered settings"),     # a lever on M
    ("A", lambda t: t["config"]["settings"].update(w_short_value=0.25), "registered settings"),
    ("A", lambda t: t.update(summary=_summary({}, B, form="vk")), "lever not live"),
    ("A", lambda t: t.update(summary=_summary(VK["A"], B, form="now")), "lever not live"),      # not VK's form
    ("M", lambda t: t.update(summary=_summary(VK["U"], B, form="vk")), "lever not live"),
    ("A", lambda t: t["git"].update(sha=OWN_REV), "parent producer"),
])
def test_a_parent_line_that_is_not_what_vk_registered_is_refused(tmp_path, line, edit, message):
    p = _vk_parent(tmp_path, "A")
    vn_checks.parent_boundary(p.permit, p.bank, _stored)
    permit = _reseal(p, line, edit)
    with pytest.raises(ValueError, match=message):
        vn_checks.parent_boundary(permit, p.bank, _stored)


@pytest.mark.parametrize(("edit", "message"), [
    (lambda c: c["config"]["settings"].update(collect_procs=4), "parent collect settings"),
    (lambda c: c["config"]["settings"].update(sims=200), "parent collect settings"),
    (lambda c: c["config"]["settings"].update(short_value_horizons=HORIZONS), "parent collect settings"),
])
def test_a_parent_collect_that_is_not_vks_is_refused(tmp_path, edit, message):
    p = _vk_parent(tmp_path, "A")
    permit = _reseal(p, "A", edit, stage="collect")
    with pytest.raises(ValueError, match=message):
        vn_checks.parent_boundary(permit, p.bank, _stored)


def test_a_parent_whose_winner_stopped_is_refused(tmp_path):
    p = _vk_parent(tmp_path, "A")
    end = json.loads((p.run / "end.json").read_text())
    end["stopped"] = {"A": 2}
    (p.run / "end.json").write_text(json.dumps(end))
    with pytest.raises(ValueError, match="parent line A stopped"):
        vn_checks.parent_boundary(dict(p.permit, end_sha256=sha(p.run / "end.json")), p.bank, _stored)


# ── Authorization, the start record, and the provisional constants ─────────


@pytest.mark.parametrize(("winner", "pair"), [k for k in ROSTERS if k != ("S", True)])
def test_authorization_writes_the_registered_start_record(tmp_path, winner, pair):
    p = _vk_parent(tmp_path, winner, pair)
    a = _authorized(tmp_path, p)
    want = ROSTERS[winner, pair]
    assert a["lines"] == list(want)
    assert a["n"] == {k: v[2] for k, v in want.items()}
    assert a["source"] == {k: v[0] for k, v in want.items()}
    assert a["levers"] == {k: v[1] for k, v in want.items()}
    assert (a["t_weight"], a["horizons"], a["deep"], a["base"]) == (T_WEIGHT, HORIZONS, DEEP, B)
    assert a["common"] == {"trunk_grad_probe": True}
    assert set(a["lineage_bytes"]) == set(want)
    assert all(v > 0 for v in a["lineage_bytes"].values())
    si = vn_control.start(a, 10, 0, 0, "b")
    assert vn_checks.registered(si)
    for key, value in (("t_weight", 0.5), ("horizons", "8"), ("deep", {**DEEP, "collect_procs": 6}),
                       ("n", {**a["n"], "H": 24}), ("lines", [*a["lines"], "P"] if "P" not in want else a["lines"][:-1]),
                       ("source", {**a["source"], "T": "M" if winner != "M" else "A"})):
        assert not vn_checks.registered({**si, key: value})


def test_private_run_and_canonical_commands_name_the_vn_supervisor(tmp_path):
    argv = vn_control.canonical("resume", "/p.json", "ab", "cd")
    assert argv[1].endswith("scripts/vn_control.py")
    assert argv[-2:] == ["--start-sha256", "cd"]
    assert vn_control.PHASE.name == "rl_vn_phase.py"
    assert (vn_control.TOOL, vn_control.TAG) == ("rl_vn_phase", "VN")
    assert {"run", "bank", "revision", "native", "gpu_python", "vsc", "parent"} == vn_control.ROSTER
    tmp_path = tmp_path.resolve()
    bank, parent = tmp_path / "bank", tmp_path / "VK-20261218"
    parent.mkdir()
    bank.mkdir()
    assert vn_control.private_run(tmp_path / "VN-20261219", bank, parent)
    assert not vn_control.private_run(tmp_path / "VK-20261219", bank, parent)
    assert not vn_control.private_run(parent / "VN-20261219", bank, parent)
    assert not vn_control.private_run(bank / "VN-20261219", bank, parent)


def test_the_claim_refuses_while_the_constants_are_provisional(tmp_path, monkeypatch):
    """T_WEIGHT and N_H are fixed by the dated pre-launch amendment. While SMOKE_CONFIRMED is False the claim
    refuses before anything else in the claim: no feed check, no permit used, no run directory made. The flag is
    set here, so this test reads the same before and after the amendment."""
    permit = tmp_path / "permit.json"
    permit.write_text("{}")
    a = {"run": str(tmp_path / "VN-20261219"), "permit": str(permit), "parent": {"lines": {}}}
    reached = []
    monkeypatch.setattr(vn_checks, "parent_feeds_levers", lambda parent: reached.append(parent) or {})
    for closed in (False, 1, "yes", None):  # only the literal True opens it
        monkeypatch.setattr(vn_checks, "SMOKE_CONFIRMED", closed)
        with pytest.raises(ValueError, match="provisional"):
            vn_control.claim(a, [])
    assert not reached
    assert not permit.with_suffix(".used").exists()
    assert not (tmp_path / "VN-20261219").exists()
    monkeypatch.setattr(vn_checks, "SMOKE_CONFIRMED", True)
    with pytest.raises(KeyError):  # past the gate: the claim goes on to the next step (this stub has no fields)
        vn_control.claim(a, [])
    assert reached == [{"lines": {}}]


# ── Claim-time: the parent can feed every line's levers ────────────────────


def _feed_parent(tmp: Path, winner: str, pair: bool, names: tuple[str, ...]) -> dict:
    """A parent record whose source boundaries hold one shard directory and a zip checkpoint naming ``names``."""
    import pickle
    import zipfile

    lines = {}
    for line, v in vn_checks.roster(winner, pair).items():
        gen = tmp / v["source"] / "loop/gen_0003"
        if not gen.exists():
            (gen / "collect/shards/shard_000000.zarr").mkdir(parents=True)
            (gen / "train").mkdir()
            with zipfile.ZipFile(gen / "train/model.pt", "w") as z:
                z.writestr("archive/data.pkl", pickle.dumps({"model": dict.fromkeys(names, 0), "step": 7}))
        lines[line] = {"loop": str(tmp / v["source"] / "loop"), "base": 3, "source": v["source"]}
    return {"lines": lines}


NAMES = ("policy_own.w", "_orig_mod.policy_soft.proj.weight", "policy_future.proj.bias", "value_sf_eval.fc.weight")
FULL = {**{k: None for names in vk_checks.STORED.values() for k in names}, "x": None,
        "has_future": 40, "has_root_log_prior": 90}


def test_parent_feeds_levers_demands_what_each_line_reads(tmp_path, monkeypatch):
    stored = dict(FULL)
    monkeypatch.setattr(vk_checks, "stored_fields", lambda shard: dict(stored))
    parent = _feed_parent(tmp_path / "a", "U", True, NAMES)
    seen = vn_checks.parent_feeds_levers(parent)
    assert seen["M"] == {"levers": {}, "heads": []}
    assert seen["W"]["heads"] == ["policy_future"]
    assert seen["W"]["flagged_rows"] == {"has_future": 40}
    assert seen["T"]["heads"] == ["policy_future", "value_sf_eval"]  # the inherited lever's and its own
    assert seen["P"]["heads"] == ["policy_future", "policy_soft"]
    assert seen["H"]["heads"] == ["policy_future"]
    # T on M: nothing stored in the parent is needed (no stored-field read at all), only the reused head
    stored.clear()
    only_t = vn_checks.parent_feeds_levers(_feed_parent(tmp_path / "b", "M", False, NAMES))
    assert only_t["T"] == {"levers": SHORT, "heads": ["value_sf_eval"]}
    assert "flagged_rows" not in only_t["T"]
    # the reused head must exist in the checkpoint; a name that only contains its name does not count
    for kept in (NAMES[:3], (*NAMES[:3], "not_value_sf_eval.w", "value_sf_eval_scale")):
        with pytest.raises(ValueError, match="T: the parent's checkpoint has no value_sf_eval head"):
            vn_checks.parent_feeds_levers(_feed_parent(tmp_path / f"c{len(kept)}", "M", False, kept))
    # W and P need what VK's claim demanded
    stored.update({k: v for k, v in FULL.items() if k != "future_legal_mask"})
    with pytest.raises(ValueError, match="future_legal_mask"):
        vn_checks.parent_feeds_levers(parent)
    stored.update(FULL, has_future=0)
    with pytest.raises(ValueError, match="carries has_future"):
        vn_checks.parent_feeds_levers(parent)
    stored.update(FULL)
    with pytest.raises(ValueError, match="P: the parent's checkpoint has no policy_soft head"):
        vn_checks.parent_feeds_levers(_feed_parent(tmp_path / "d", "U", True, (NAMES[0], NAMES[2], NAMES[3])))
    surprise = vn_checks.parent_feeds_levers(_feed_parent(tmp_path / "e", "S", False, NAMES))
    assert surprise["W"]["flagged_rows"] == {"has_root_log_prior": 90}
    stored.update(FULL, has_root_log_prior=0)
    with pytest.raises(ValueError, match="carries has_root_log_prior"):
        vn_checks.parent_feeds_levers(_feed_parent(tmp_path / "f", "S", False, NAMES))


# ── The forks ──────────────────────────────────────────────────────────────


def test_prepare_gives_every_line_a_copy_of_its_own_source_boundary(tmp_path):
    p = _vk_parent(tmp_path, "A", True)
    run = _vn_run(tmp_path, p)
    receipt = vn_checks.prepare(run)
    want = ROSTERS["A", True]
    assert set(receipt["lines"]) == set(want)
    inodes = set()
    rels = ("gen_0003/train/model.pt", "gen_0003/train/weight_average_state.pt", "gen_0003/train/model_avg.pt",
            "gen_0003/collect/shards/shard_0.npz", "dup_sketch/through_gen_0003.npz",
            "openings_seen/through_gen_0003.npy", "gen_0002/train/presented.npz")
    for line, (source, _, _) in want.items():
        src, loop = p.run / source / "loop", run / line / "loop"
        assert receipt["lines"][line]["raw"] == sha(src / "gen_0003/train/model.pt")
        assert sha(loop / "probe.npz") == sha(src / "probe.npz")  # the source line's, not another line's
        for rel in rels:
            assert sha(loop / rel) == sha(src / rel)
            inodes.add(os.stat(loop / rel).st_ino)
            assert os.stat(loop / rel).st_ino != os.stat(src / rel).st_ino
        assert not (loop / "gen_0003/phase.json").exists()  # the parent's seal stays in the parent
        vn_checks.check_carried_diagnostics(run, line)
    assert sha(run / "M/loop/probe.npz") != sha(run / "T/loop/probe.npz")
    assert len(inodes) == len(rels) * len(want)
    assert vn_checks.verify_prepared(run)["inventory_sha256"] == receipt["inventory_sha256"]
    assert not [q for q in files(p.run) if q.stat().st_mtime_ns > (run / "start.json").stat().st_mtime_ns]
    si = json.loads((run / "start.json").read_text())
    for line in want:
        assert sum(q.stat().st_size for q in files(run / line)) == si["lineage_bytes"][line]
    target = run / "T/loop/gen_0003/train/model.pt"
    target.unlink()
    os.link(run / "W/loop/gen_0003/train/model.pt", target)
    with pytest.raises(ValueError, match="linked to another line"):
        vn_checks.verify_prepared(run)
    target.unlink()
    os.link(p.run / "A/loop/gen_0003/train/model.pt", target)
    with pytest.raises(ValueError, match="linked to the parent"):
        vn_checks.verify_prepared(run)


def _own_generation(run: Path, line: str, g: int, rev: str, settings: dict, summary: dict | None = None) -> None:
    tr = run / line / "loop" / f"gen_{g:04d}/train"
    outs = {k: {"path": str(tr / f), "sha256": vmt._file(tr / f, f"{k}{g}{line}")}
            for k, f in (("model", "model.pt"), ("model_avg", "model_avg.pt"),
                         ("weight_average_state", "weight_average_state.pt"))}
    manifest = tr / "manifest.json"
    if manifest.exists():
        manifest.unlink()
    write(manifest, {"generation": g, "stage": "train", "git": {"sha": rev, "dirty": False},
                     "outputs": outs, "config": {"arch": vmt.ARCH, "settings": settings},
                     **({} if summary is None else {"summary": summary})})


@pytest.mark.parametrize(("winner", "pair", "line"), [c for c in CASES if c[:2] in (("M", False), ("A", True))])
def test_each_lines_phase_expects_its_source_settings_plus_its_own_change(tmp_path, winner, pair, line):
    """The source line's recorded settings (VK's, with its lever) are accepted for the fork boundary only; every
    later generation must carry this run's revision and the line's registered settings."""
    p = _vk_parent(tmp_path, winner, pair)
    run = _vn_run(tmp_path, p)
    vn_checks.prepare(run)
    source, lever = _lever(winner, pair, line)
    inherited = {**vmt._train_settings(0.1), "trunk_grad_probe": True, **VK[source]}
    boundary = json.loads((run / line / "loop/gen_0003/train/manifest.json").read_text())
    assert boundary["config"]["settings"] == inherited
    assert boundary["git"]["sha"] == PARENT_REV
    phase = vn_checks.VnPhase(run, line, 4)
    assert (phase.source, phase.prev.name) == (source, "gen_0003")
    own = {**vmt._train_settings(0.1), "trunk_grad_probe": True, **lever}
    assert phase.train == own
    assert phase.collect == {**COLLECT, **({"short_value_horizons": HORIZONS} if line == "T" else {}),
                             **(DEEP if line == "H" else {})}
    procs, searches = phase.PROCS, phase.SEARCHES
    assert (procs, searches) == ((4, (200, 32)) if line == "H" else (6, (100, 16)))
    assert phase.TIED_LINE is None  # this run's T is not VTP's tied line (no extra parameter, no gate)
    for stage in ("collect", "train"):
        vmt._file(phase.d / stage / "manifest.json", "{}")
    assert (phase.receipt(None)["line"], phase.receipt(None)["gate"]) == (line, None)
    for stage in ("collect", "train"):
        (phase.d / stage / "manifest.json").unlink()
        (phase.d / stage).rmdir()
    phase.d.rmdir()
    want = json.loads(json.dumps(DATACLASSES))
    want["opening"]["opening_fen_list_path"] = str(run / line / "loop/gen_0004/collect/starts.txt")
    if line == "T":
        want["game"]["short_value_horizons"] = HORIZONS
    if line == "H":
        want["search"].update(simulations=200, fast_simulations=32)
    assert phase.dataclasses == want
    assert (phase.lr, phase.w_wdl, phase.heads_only) == (vmt.LR, 0.1, True)
    _own_generation(run, line, 4, PARENT_REV, own)  # the parent's pin on a generation this run wrote
    with pytest.raises(ValueError, match="unexpected git"):
        vn_checks.VnPhase(run, line, 5)
    if own != inherited:
        _own_generation(run, line, 4, OWN_REV, inherited)  # the source line's settings past the fork
        with pytest.raises(ValueError, match="unexpected settings"):
            vn_checks.VnPhase(run, line, 5)
    _own_generation(run, line, 4, OWN_REV, {**own, "w_moves_left": 0.02})
    with pytest.raises(ValueError, match="unexpected settings"):
        vn_checks.VnPhase(run, line, 5)
    _own_generation(run, line, 4, OWN_REV, own)
    assert vn_checks.VnPhase(run, line, 5).parents["model"] == sha(run / line / "loop/gen_0004/train/model.pt")
    last = 3 + (N_H if line == "H" else 24)
    with pytest.raises(ValueError, match="outside registered generation range"):
        vn_checks.VnPhase(run, line, last + 1)
    with pytest.raises(ValueError, match="outside registered generation range"):
        vn_checks.VnPhase(run, "P" if "P" not in ROSTERS[winner, pair] else "X", 4)


def test_a_start_record_off_the_table_is_refused(tmp_path):
    p = _vk_parent(tmp_path, "A")
    run = _vn_run(tmp_path, p)
    vn_checks.prepare(run)
    si = json.loads((run / "start.json").read_text())
    si["t_weight"] = 1.0
    (run / "start.json").unlink()
    write(run / "start.json", si)
    with pytest.raises(ValueError, match="outside registered generation range"):
        vn_checks.VnPhase(run, "T", 4)
    with pytest.raises(ValueError, match="start record"):
        vn_checks.verify_prepared(run, quick=True)


def _weighting(g: int) -> dict:
    return {"value_game_weighting": {
        "scheme": "sqrt", "exponent": 0.5, "value_rows": 1000, "games": 100, "realised_mean_weight": 1.00001,
        "realised_weight_range": [0.3, 2.1], "verification": {str(g - 1): {}, str(g): {}}}}


@pytest.mark.parametrize("line", ["M", "W", "T", "P", "H"])
def test_the_generation_check_runs_the_lever_checks_through_the_phases_hooks(tmp_path, line):
    """Through the phase's own train-check hook, the one both the child and the supervisor run."""
    p = _vk_parent(tmp_path, "A", True)
    run = _vn_run(tmp_path, p)
    vn_checks.prepare(run)
    source, lever = _lever("A", True, line)
    phase = vn_checks.VnPhase(run, line, 4)
    good = {**_weighting(4), **_summary(lever, 4)}
    phase.collected = dict(COLLECTED_T) if line == "T" else {}
    phase.check_train_extra(good)
    assert phase.lever == vn_checks.lever_live(line, source, good, (3, 4), B)
    wrong = {**VK["A"], **SHORT} if line != "T" else VK["A"]
    with pytest.raises(ValueError, match=line):
        vn_checks.VnPhase(run, line, 4).check_train_extra({**_weighting(4), **_summary(wrong, 4)})
    with pytest.raises((ValueError, KeyError)):  # VLC's own check still runs
        vn_checks.VnPhase(run, line, 4).check_train_extra(_summary(lever, 4))
    # The next generation: both window generations are this run's own, and the fork base is still B (for T the
    # older one must now carry the target, where at B+1 it had to carry none).
    _own_generation(run, line, 4, OWN_REV, phase.train, good)
    later = vn_checks.VnPhase(run, line, 5)
    second = {**_weighting(5), **_summary(lever, 5)}
    later.collected = dict(phase.collected)
    later.check_train_extra(second)
    assert later.lever == vn_checks.lever_live(line, source, second, (4, 5), B)
    if line == "T":
        assert later.lever["short_value"]["rows_with_target"] == {"4": 100, "5": 100}
        assert phase.lever["short_value"]["rows_with_target"] == {"3": 0, "4": 100}


def test_ts_phase_must_use_every_row_its_collects_stored_the_target_on(tmp_path):
    """Training plus held-out rows with the target are the collect's count, and the older generation's training rows
    with it are the same as in that generation's own phase; one row off either way is refused, as is a phase whose
    collect was never checked."""
    run = _vn_run(tmp_path, _vk_parent(tmp_path, "M"))
    vn_checks.prepare(run)
    first = {**_weighting(4), **_summary(SHORT, 4)}

    def check(g: int, s: dict, rows: int | None) -> None:
        phase = vn_checks.VnPhase(run, "T", g)
        if rows is not None:
            phase.collected = {"short_value": {"rows": rows}}
        phase.check_train_extra(s)

    check(4, first, 140)
    for rows in (139, 141, 100, 40, 68000):
        with pytest.raises(ValueError, match="generation 4 trained 100 rows with the short-term value target and held out 40"):
            check(4, first, rows)
    with pytest.raises(KeyError):
        check(4, first, None)

    def trained_rows(s: dict, g: int, k: int) -> dict:
        s = _edit(s, (*SV, "generations", str(g), "rows_with_target"), k)
        return _edit(s, ("aux_targets", "rows", str(g), "short_value_rows"), k)

    inert = trained_rows(first, 4, 1)  # live by every other reading, and training on one row
    vn_checks.lever_live("T", "M", inert, (3, 4), B)
    with pytest.raises(ValueError, match="trained 1 rows"):
        check(4, inert, 140)
    settings = vn_checks.VnPhase(run, "T", 4).train
    second = {**_weighting(5), **_summary(SHORT, 5)}
    _own_generation(run, "T", 4, OWN_REV, settings, first)
    check(5, second, 140)
    for k in (1, 99, 101):
        with pytest.raises(ValueError, match=f"generation 4 has {k} training rows with the target in the phase of 5, 100"):
            check(5, trained_rows(second, 4, k), 140)
    with pytest.raises(ValueError, match="generation 5 trained 100"):
        check(5, second, 141)


def test_ts_row_check_compares_the_stored_targets_not_the_stored_rows(tmp_path):
    """Between the floor and full coverage a healthy T generation uses fewer rows with the target than it collected
    rows: the collect's record passes through ``collect_live``, as in the run, and the phase is accepted."""
    run = _vn_run(tmp_path, _vk_parent(tmp_path, "M"))
    vn_checks.prepare(run)
    first = _edit({**_weighting(4), **_summary(SHORT, 4)}, (*SV, "generations", "4", "rows_without_target"), 1)
    c, st = _collect("T")
    phase = vn_checks.VnPhase(run, "T", 4)
    for stored, healthy in ((140, True), (141, False)):  # of 141 rows; the phase used 100 + 40 with the target
        phase.collected = vn_checks.collect_live("T", c, {**st, "rows": 141, "short_value": _short_stats(stored, 141)})
        assert (phase.collected["short_value"]["rows"], phase.collected["short_value"]["of_rows"]) == (stored, 141)
        if healthy:
            phase.check_train_extra(first)
        else:
            with pytest.raises(ValueError, match="its collect stored it on 141"):
                phase.check_train_extra(first)


# ── The collect audit itself, on a whole synthetic collect ─────────────────


def _sealed_collect(phase, procs: int, full: int, stored: int, drawn: tuple[list, dict, dict] | None = None,
                    seeded: int | None = None) -> list[dict]:
    """Write a complete collect of ``phase``'s generation as a collect with ``procs`` processes at ``full``
    searches would seal it (``stored``: how many of its 3,840 rows carry the short-term value target; 0: a collect
    that stores none). ``drawn``: the openings it played with the cursors before and after them; ``seeded``: the
    generation whose seeds it played. Returns the openings."""
    import hashlib

    from scripts.tied_phase_checks import _seed, shards

    d = phase.d / "collect"
    per = 3840 // procs
    openings: list[dict[str, Any]] = [{"id": f"o{j}", "book": j % 2 + 1, "line": f"line {j}"} for j in range(3840)]
    openings, before, after = drawn or (openings, {"at": 0}, {"at": 3840})
    g = phase.g if seeded is None else seeded
    blocks = []
    for w in range(procs):
        lines = []
        for index in range(per):
            j = procs * index + w
            game: dict[str, Any] = {"game_id": j, "dole_index": index, "opening_id": openings[j]["id"],
                    "book": openings[j]["book"], "rows": 1,
                    "start_ply": 0, "total_plies": 4, "resign": None, "resolution": "mate", "result": "1-0"}
            if j < 1000:  # 900 resigned, 100 played through
                game.update(resign={"side": "white", "played_out": j < 100, "wrong": False, "value": -0.95},
                            resolution="mate" if j < 100 else "resign", result="0-1")
            lines.append((json.dumps(game) + "\n").encode())
        blocks.append(b"".join(lines))
    d.mkdir(parents=True)
    (d / "games.jsonl").write_bytes(b"".join(blocks))
    (d / "starts.txt").write_text("".join(x["line"] + "\n" for x in openings))
    vmt._file(d / "shards/shard_000000.zarr/data", "rows")
    seeds = [_seed("collect", g, "proc", i, "of", procs) for i in range(procs)]
    common = {"cuda_graphs": True, "evaluator_mode": "cuda_graphs", "buffer_full_flushes": 0,
              "eval_chunk_rows_realised": 512, "eval_max_batch_realised": 4096}
    stats: dict = {
        **common, "games": 3840, "rows": 3840, "policy_rows": 3840, "rows_by_search_budget": {str(full): 3840},
        "mean_plies_after_book": 4.0, "wall_seconds": 250.0, "collect_procs": procs, "timing_independent": True,
        "procs_resumed": [], "procs_game_resumed": {},
        "resign": {"consecutive": 1, "false_max": 0.05, "min_ply": 0, "games": 3840, "triggered": 1000,
                   "played_out": 100, "played_out_wrong": 0, "resigned": 900, "threshold": -0.9, "playthrough": 0.1,
                   "counts_plies": "full_search_only"},
        "procs": [{**common, "proc": i, "games": per, "seed": seeds[i], "device": "cuda", "model_device": "cuda:0",
                   "games_sha256": hashlib.sha256(blocks[i]).hexdigest(), "games_this_attempt": per, "resumes": [],
                   "search_heads_only_realised": True} for i in range(procs)]}
    if stored:
        stats["short_value"] = _short_stats(stored, 3840)
    write(d / "stats.json", stats)
    write(d / "manifest.json", {
        "generation": phase.g, "stage": "collect", "schema": "SIMPLE_RL_STAGE_V1",
        "git": {"sha": OWN_REV, "dirty": False},
        "config": {"arch": phase.arch, "settings": phase.collect, "dataclasses": phase.dataclasses},
        "stats": stats, "collect_procs": procs, "opening_cursor_before": before, "opening_cursor": after,
        "game_resumes": {},
        "inputs": {"checkpoint": {"path": str(phase.prev / "train/model_avg.pt"), "sha256": phase.parents["model_avg"]},
                   "train_openings": {"path": phase.start["train_jsonl"], "sha256": phase.start["train_sha256"]}},
        "outputs": {"games": {"path": str(d / "games.jsonl"), "sha256": sha(d / "games.jsonl")},
                    "starts": {"path": str(d / "starts.txt"), "sha256": sha(d / "starts.txt")},
                    "shards": {"path": str(d / "shards"), "sha256": shards(d / "shards")}},
        "seeds": {"collect_procs": seeds, "openings": _seed("openings", g)}})
    return openings


def _collect_audit(tmp_path: Path, line: str, procs: int, full: int, stored: int) -> dict:
    """The phase's own collect audit (the generation audit with this line's process count and searches, then the
    collect lever check) over a synthetic collect of the given shape."""
    from chess_anti_engine.simple_rl import collect

    p = _vk_parent(tmp_path, "M")
    run = _vn_run(tmp_path, p)
    vn_checks.prepare(run)
    phase = vn_checks.VnPhase(run, line, B + 1)
    openings = _sealed_collect(phase, procs, full, stored)
    with patch.object(collect, "draw_openings", lambda *a: (openings, {"at": 0}, {"at": 3840}, [])):
        games = phase.collect_check()
    return {"games": games, "seen": phase.collected}


@pytest.mark.parametrize(("line", "procs", "full", "fast"), [("M", 6, 100, 16), ("T", 6, 100, 16), ("H", 4, 200, 32)])
def test_the_collect_audit_accepts_each_lines_own_collect_shape(tmp_path, line, procs, full, fast):
    out = _collect_audit(tmp_path, line, procs, full, stored=3840 if line == "T" else 0)
    assert out["games"]["sims"] == 3840 * full + (3840 * 4 - 3840) * fast  # full and fast moves at the line's budgets
    assert out["seen"]["searches"] == [full, fast]
    assert out["seen"]["collect_procs"] == procs
    assert ("short_value" in out["seen"]) == (line == "T")


@pytest.mark.parametrize(("line", "procs", "full", "stored", "message"), [
    ("H", 6, 200, 0, "collect_procs"),       # H collected with six processes
    ("H", 4, 100, 0, "rows_by_search_budget"),  # H's rows stored under the 100-search budget
    ("M", 4, 100, 0, "collect_procs"),       # another line with H's process count
    ("M", 6, 200, 0, "rows_by_search_budget"),
    ("T", 4, 100, 3840, "collect_procs"),
    ("T", 6, 100, 0, "short-term value targets stored"),  # T's collect stored no target
    ("T", 6, 100, 2826, "below the floor"),  # 73.6% of its rows
    ("M", 6, 100, 3840, "unexpected short-term value target"),
    ("H", 4, 200, 3840, "unexpected short-term value target"),
])
def test_the_collect_audit_rejects_another_lines_collect_shape(tmp_path, line, procs, full, stored, message):
    with pytest.raises(ValueError, match=message):
        _collect_audit(tmp_path, line, procs, full, stored)


# ── Schedule, disk, budget, health ─────────────────────────────────────────


def _lines(winner: str = "M", pair: bool = False, n_h: int = N_H) -> dict:
    lines = vn_checks.roster(winner, pair)
    lines["H"] = {**lines["H"], "n": n_h}
    return lines


def test_h_follows_the_round_in_which_c_completed_its_share_n_h_13():
    """The rule, exactly: H's k-th generation follows round ceil(24 k / N_H). (For 13, whatever is registered.)"""
    jobs = vn_checks.schedule(351, _lines(n_h=13))
    rounds = {}
    r = 0
    for line, g in jobs:
        if line == "M":
            r += 1
            assert g == 351 + r
        if line == "H":
            rounds[g - 351] = r
    assert rounds == {1: 2, 2: 4, 3: 6, 4: 8, 5: 10, 6: 12, 7: 13, 8: 15, 9: 17, 10: 19, 11: 21, 12: 23, 13: 24}
    assert rounds == {k: math.ceil(24 * k / 13) for k in range(1, 14)}
    assert jobs[:5] == [("M", 352), ("T", 352), ("M", 353), ("T", 353), ("H", 352)]
    assert jobs[-3:] == [("M", 375), ("T", 375), ("H", 364)]
    assert len(jobs) == 24 * 2 + 13


@pytest.mark.parametrize("n_h", [12, 13, 14, 24, 4])
@pytest.mark.parametrize(("winner", "pair"), [("M", False), ("A", False), ("U", True)])
def test_interleave_order(winner, pair, n_h):
    lines = _lines(winner, pair, n_h)
    jobs = vn_checks.schedule(351, lines)
    others = [x for x in ("M", "W", "T", "P") if x in lines]
    assert len(jobs) == 24 * len(others) + n_h
    assert len(set(jobs)) == len(jobs)
    for line in others:
        assert [g for x, g in jobs if x == line] == list(range(352, 376))
    assert [g for x, g in jobs if x == "H"] == list(range(352, 352 + n_h))
    without = [j for j in jobs if j[0] != "H"]
    assert without == [(x, 351 + r) for r in range(1, 25) for x in others]  # rounds, in the fixed line order
    done = 0
    for line, g in jobs:
        if line == others[-1]:
            done = g - 351  # a round has just ended: every other line completed this many generations
        if line == "H":
            k = g - 351
            assert done == math.ceil(24 * k / n_h)  # placed right after that round, never earlier or later
            assert done * n_h >= 24 * k > (done - 1) * n_h
    assert jobs[-1] == ("H", 351 + n_h)
    if n_h == 12:
        placed = [math.ceil(24 * k / 12) for k in range(1, 13)]
        assert placed == list(range(2, 25, 2))
    if n_h == 14:
        assert [math.ceil(24 * k / 14) for k in range(1, 15)] == [2, 4, 6, 7, 9, 11, 12, 14, 16, 18, 19, 21, 23, 24]


def test_schedule_refuses_more_h_generations_than_rounds():
    with pytest.raises(ValueError, match="generation counts"):
        vn_checks.schedule(351, _lines(n_h=25))
    for n_h in (0, 1, 3):  # fewer than four: the panel has no last four generations of H to read
        with pytest.raises(ValueError, match="generation counts"):
            vn_checks.schedule(351, _lines(n_h=n_h))
    with pytest.raises(ValueError, match="generation counts"):
        vn_control.plan(351, _lines(n_h=3))  # so the claim, which builds the plan before the permit is used


def test_plan_is_identity_then_the_schedule():
    lines = vn_checks.roster("A", True)
    jobs = vn_control.plan(351, lines)
    assert jobs[0] == {"label": "I", "kind": "identity"}
    assert [j["label"] for j in jobs[1:11]] == ["M-352", "W-352", "T-352", "P-352", "M-353", "W-353", "T-353",
                                                "P-353", "H-352", "M-354"]
    assert jobs[-1] == {"label": f"H-{351 + N_H}", "kind": "generation", "line": "H", "generation": 351 + N_H}
    assert len(jobs) == 1 + 4 * 24 + N_H
    assert len({j["label"] for j in jobs}) == len(jobs)
    si = {"base": 351, "lines": list(lines), "n": {k: v["n"] for k, v in lines.items()},
          "source": {k: v["source"] for k, v in lines.items()}}
    assert vn_control.plan_of(si) == jobs


def test_claim_disk_is_one_copy_per_line_and_every_generation_job():
    gib, mib = 2**30, 2**20
    lines = vn_checks.roster("A", False)
    jobs = vn_control.plan(351, lines)
    lineage = {"M": 5 * gib, "W": 6 * gib, "T": 6 * gib, "H": 6 * gib}
    need = vn_control.claim_bytes(jobs, lineage)
    assert need == 23 * gib + gib + (3 * 24 + N_H) * 640 * mib + 300 * mib + 10 * gib
    gen, ident = jobs[1], jobs[0]
    assert vn_control.dispatch_need(gen, True, lineage) == 640 * mib
    assert vn_control.dispatch_need(gen, False, lineage) == 640 * mib + 23 * gib + gib
    assert vn_control.dispatch_need(ident, False, lineage) == 300 * mib
    assert vn_control.BUDGET_S == 96 * 3600
    assert vn_control.RESERVE_S["generation"] == 1800


def test_low_disk_pauses_against_the_next_job_only(monkeypatch, tmp_path, host):
    si: dict[str, Any] = {"run": str(tmp_path), "bank": str(tmp_path), "stop_all": str(tmp_path / "STOP_ALL"),
                          "pause": str(tmp_path / "PAUSE"), "deadline": 10**30, "lines": ["M", "T", "H"]}
    att = {"wall": 0, "mono": 0}
    monkeypatch.setattr(vn_control, "boundary", lambda *a, **k: None)
    gen = vn_control.JOB_BYTES["generation"]
    host["disk"] = 10 * 2**30 + gen
    assert vn_control.stop_reason(si, att, 0, gen) is None
    host["disk"] -= 1
    assert vn_control.stop_reason(si, att, 0, gen) == "disk"
    with pytest.raises(vn_control.Interrupted):  # a resumable pause (exit 75), never a terminal stop
        vn_control.halt("disk")
    host["disk"] = vn_control.CHILD_FLOOR
    assert vn_control.stop_reason(si, att) == "disk"  # while a child runs
    host["disk"] = 2**50
    host["mem_kib"] = vn_control.MEMORY_KIB - 1
    assert vn_control.stop_reason(si, att, 0, gen) == "memory"
    host["mem_kib"] = 2**40
    for line in si["lines"]:  # a marker in any line's loop pauses the run
        marker = tmp_path / line / "loop/PAUSE"
        marker.parent.mkdir(parents=True)
        marker.write_text("")
        assert vn_control.stop_reason(si, att, 0, gen) == "marker"
        marker.unlink()
    assert vn_control.stop_reason(si, att, 0, gen) is None


def test_health_line_names_the_line_and_carries_the_lever_readings():
    row = {k: i for i, k in enumerate(vn_control.HEALTH)} | {"ns": 5, "other": 1, "line": "T"}
    out = vn_control.health(row, 3 * 2**30)
    assert set(out) == {*vn_control.HEALTH, "ns", "free_gib"}
    assert {"line", "collect_wall_s", "train_wall_s", "lever"} <= set(vn_control.HEALTH)
    assert out["line"] == "T"


def test_elapsed_job_time_is_counted_per_line():
    def job(name, code, ns, recovered=None):
        return {"name": name, "code": code, "ns": ns, "recovered": recovered, "interrupted": None}

    jobs = [job("I_a00_0", 0, 7), job("M-352_a00_0", 0, 100), job("T-352_a00_0", 8, 3), job("T-352_a00_1", 0, 110),
            job("H-352_a00_0", -15, 40), job("H-352_a01_0", 0, 205), job("W-352_a01_0", None, 90, "mtime"),
            job("M-353_a01_0", 0, 101), job("P-352_a01_0", 0, 99)]
    out = vn_checks.elapsed_by_line(jobs, ["M", "W", "T", "P", "H"])
    assert out["M"] == {"job_ns": 201, "generations": 2, "lost_ns": 0}
    assert out["T"] == {"job_ns": 110, "generations": 1, "lost_ns": 0}  # the refusal is not work
    assert out["H"] == {"job_ns": 205, "generations": 1, "lost_ns": 40}  # the interrupted attempt is lost time
    assert out["W"] == {"job_ns": 90, "generations": 1, "lost_ns": 0}
    assert set(vn_checks.elapsed_by_line(jobs[:2], ["M", "T", "H"])) == {"M", "T", "H"}  # only the run's own lines
    unknown = vn_checks.elapsed_by_line([*jobs, job("T-353_a01_0", None, None, "launch log mtime only")],
                                        ["M", "W", "T", "P", "H"])
    assert unknown["T"]["job_ns"] is None


def test_a_generations_time_is_the_one_job_that_sealed_it():
    """generation_ns on a trace with a gate refusal, a failed attempt, an interrupted one and a job that finished
    before a stop reached it: each generation once, with its sealing job's time and no other."""
    def job(name, code, ns, interrupted=None, recovered=None):
        return {"name": name, "code": code, "ns": ns, "interrupted": interrupted, "recovered": recovered}

    jobs = [job("I_a00_0", 0, 7),
            job("T-352_a00_0", 8, 3), job("T-352_a00_1", 8, 4), job("T-352_a00_2", 0, 110),  # refused twice, then run
            job("M-352_a00_0", 0, 100),
            job("T-353_a00_0", 1, 60, "failed"), job("T-353_a01_0", 0, 111),                 # failed, then replayed
            job("T-354_a01_0", -15, 50, "marker"), job("T-354_a02_0", 0, 112),               # paused, then replayed
            job("T-355_a02_0", -15, 113, "marker", "child finished before the stop; sealed from its output"),
            job("H-352_a03_0", 0, 205), job("T-356_a03_0", None, None, None, "launch log mtime only; start unknown")]
    assert vn_checks.generation_ns(jobs, "T") == {352: 110, 353: 111, 354: 112, 355: 113, 356: None}
    assert vn_checks.generation_ns(jobs, "M") == {352: 100}
    assert vn_checks.generation_ns(jobs, "H") == {352: 205}
    assert vn_checks.generation_ns(jobs, "W") == {}
    # the per-line totals of the same trace count the same jobs, and the rest as lost or as nothing
    known = [j for j in jobs if j["name"] != "T-356_a03_0"]
    assert vn_checks.elapsed_by_line(known, ["M", "T", "H"])["T"] == {
        "job_ns": sum(x for x in vn_checks.generation_ns(known, "T").values() if x), "generations": 4, "lost_ns": 110}
    with pytest.raises(ValueError, match="two sealed jobs for one generation"):
        vn_checks.generation_ns([*jobs, job("T-352_a03_0", 0, 1)], "T")


# ── The interleaved walk: pause, resume at each kind of job, per-line stop, recount ──

OK_LOG = "gpu_gate: rl_vn_phase: OK\nVN_ADMITTED\n"
REFUSED_LOG = ("gpu_gate: rl_vn_phase: REFUSED: busy\ngpu_gate: rl_vn_phase: refused to start GPU work now\n"
               "VN_GATE_REFUSED\n")


def _table(winner: str, pair: bool, base: int) -> dict:
    lines = vn_checks.roster(winner, pair)
    return {"base": base, "lines": list(lines), "n": {k: v["n"] for k, v in lines.items()},
            "source": {k: v["source"] for k, v in lines.items()},
            "levers": {k: vn_checks.levers(k, v["source"]) for k, v in lines.items()},
            "common": vk_checks.COMMON, "t_weight": T_WEIGHT, "horizons": HORIZONS, "deep": DEEP,
            "lineage_bytes": dict.fromkeys(lines, 0), "w_wdl": dict.fromkeys(lines, 0.25),
            "parent": {"run": "/parent", "winner": winner, "pair": pair}}


def _run_dir(tmp_path: Path) -> tuple[Path, dict]:
    run = tmp_path / "VN-20261219"
    for name in ("jobs", "identity", "attempts", "aside"):
        (run / name).mkdir(parents=True)
    si = {"run": str(run), "bank": str(tmp_path), "permit": "/p.json", "pin": "ab", "pid": 10, "wall": 0, "mono": 0,
          "boot": "b", "deadline": 10**6 * vn_control.NS, "gpu_python": "/py", **_table("A", True, 351)}
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    write(run / "attempts/00.json", {"k": 0, "pid": 10, "wall": 0, "mono": 0, "boot": "b", "start": sha(run / "start.json"),
                                     "argv": vn_control.canonical("run", "/p.json", "ab"), "aside": []})
    return run, si


def test_replay_accepts_refusal_then_success_on_hs_job(tmp_path):
    run, si = _run_dir(tmp_path)
    s = vn_control.Run(si, False)
    spec = s.plan[9]
    assert spec["label"] == "H-352"
    assert s.argv(spec)[2:4] == [str(vn_control.PHASE), "generation"]
    assert s.argv(spec)[-4:] == ["--line", "H", "--generation", "352"]
    assert s.dest(spec) == run / "H/loop/gen_0352"
    ns = vn_control.NS
    for i, (begin, code, log) in enumerate(((1, 8, REFUSED_LOG), (31, 0, OK_LOG))):
        name = f"H-352_a00_{i}"
        (run / "jobs" / f"{name}.log").write_text(log)
        write(run / "jobs" / f"{name}.json", {
            "request": s.request(spec, 0), "wall": begin * ns, "begin": begin * ns, "end": (begin + 10) * ns,
            "done": (begin + 10) * ns, "code": code, "log": sha(run / "jobs" / f"{name}.log"), "interrupted": None,
            "attempt": 0})
    replay = vn_control.Run(si, False)
    assert replay.job(9) == 10 * ns
    assert [r["code"] for r in replay.trace] == [8, 0]
    assert vn_control.first_unsealed(run) == replay.plan[0]  # the identity job is still open
    # A log admitted under VK's tool name is not this supervisor's child.
    (run / "jobs/H-352_a00_1.log").write_text("gpu_gate: rl_vk_phase: OK\nVK_ADMITTED\n")
    rec = json.loads((run / "jobs/H-352_a00_1.json").read_text())
    rec["log"] = sha(run / "jobs/H-352_a00_1.log")
    (run / "jobs/H-352_a00_1.json").unlink()
    write(run / "jobs/H-352_a00_1.json", rec)
    with pytest.raises(ValueError, match="no fresh admission"):
        vn_control.Run(si, False).job(9)


def test_resume_without_prepared_moves_every_fork_of_this_roster(tmp_path):
    run, _ = _run_dir(tmp_path)
    (run / "prepared.json").unlink()
    for line in ("M", "W", "T"):  # the copy was interrupted while writing T
        (run / line / "loop").mkdir(parents=True)
    (run / "prepared.pending").write_text("{}")
    assert set(vn_control.move_aside(run, 1)) == {"M", "W", "T", "prepared.pending"}


def _row(line: str, g: int, wrong: int = 0) -> dict:
    return {"games": 3840, "rows": 68000, "resigned": 2400, "played_out": 100, "wrong": wrong,
            "probe_kl": 0.01, "ema_nll": 0.6, "ema_ce": 1.9, "value_ratio": 0.5, "updates": 250,
            "collect_wall_s": 250.0, "train_wall_s": 60.0, "lever": {"line": line, "g": g}}


class _Walk:
    """The whole schedule on a reduced size (B = 1, 8 rounds, 4 generations of H) with simulated launches: no
    process starts, nothing is signalled; every supervisor check other than the generation audit and the fork
    runs. With N = 8 and N_H = 4, H's generations follow rounds 2, 4, 6 and 8."""

    def __init__(self, tmp_path: Path, interrupt: set[str], wrong: dict[str, int], winner: str = "A",
                 pair: bool = True):
        self.launched: list[str] = []
        self.interrupt = set(interrupt)
        bank = tmp_path / "bank"
        bank.mkdir()
        self.run = run = tmp_path / "VN-20261219"
        self.permit = permit = tmp_path / "permit.json"
        permit.write_text("{}")
        self.patches: list[Any] = [patch.object(vn_checks, "N", 8), patch.object(vn_checks, "N_H", 4)]
        for p in self.patches:
            p.start()
        self.a = {"run": str(run), "bank": str(bank), "permit": str(permit), "pin": "ab", "gpu_python": "/py",
                  "stop_all": str(bank / "STOP_ALL"), "pause": str(bank / "PAUSE"), **_table(winner, pair, 1)}
        self.lines = self.a["lines"]
        self.si = si = vn_control.start(self.a, os.getpid(), time.time_ns(), time.monotonic_ns(), vn_control.boot_id())
        for name in ("jobs", "identity", "attempts", "aside"):
            (run / name).mkdir(parents=True)
        write(run / "start.json", si)
        write(run / "prepared.json", {})
        (run / "supervisor.lock").write_text("")
        permit.with_suffix(".used").write_text("")
        self.start_hash = sha(run / "start.json")
        write(run / "attempts/00.json", {"k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"],
                                         "boot": si["boot"], "argv": vn_control.canonical("run", str(permit), "ab"),
                                         "start": self.start_hash, "aside": []})
        for line in self.lines:
            for g in range(2):
                (run / line / "loop" / f"gen_{g:04d}").mkdir(parents=True)
        walk = self

        def launch(self, request, log, _reserve, _need):
            label = request["label"]
            walk.launched.append(label)
            log.write_text(OK_LOG)
            wall, begin = time.time_ns(), time.monotonic_ns()
            spec = next(j for j in self.plan if j["label"] == label)
            code, stop = 0, None
            if label in walk.interrupt:
                walk.interrupt.discard(label)
                code, stop = -15, "marker"
                (self.dest(spec) / "collect").mkdir(parents=True)  # partial work
            else:
                target = self.dest(spec) / vn_control.completion_file(spec)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}")
                if spec["kind"] == "generation":
                    (self.dest(spec) / "collect").mkdir()
                    game: dict[str, Any] = {"game_id": 0, "of": "H" if spec["line"] == "H" else self.si["source"][spec["line"]]}
                    if spec["line"] == "T":  # #2052: a collect that stores the target says so in every game's record
                        game["short_value"] = {"gap_ply": None, "gap_cause": None, "single_reply_plies": 2}
                    text = json.dumps(game) + "\n"
                    (self.dest(spec) / "collect/games.jsonl").write_text(text)
            time.sleep(0.001)
            return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(),
                    "done": time.time_ns(), "code": code, "log": sha(log), "interrupted": stop,
                    "attempt": request["attempt"]}

        self.patches += [
            patch.object(vn_control.Run, "launch", launch),
            patch.object(vn_control.Run, "prepared", lambda self: {"prepared": True}),
            patch.object(vn_control.tc, "source", lambda si: None),
            patch.object(vn_control.tc, "verify_actor", lambda *a: None),
            patch.object(vn_control, "identity_compare", lambda si: {"same": True, "differences": []}),
            patch.object(vn_checks, "check_generation",
                         lambda run, line, g: _row(line, g, wrong=wrong.get(line, 0))),
        ]

    def __enter__(self):
        for p in self.patches[2:]:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()

    def resume(self) -> int:
        argv = vn_control.canonical("resume", str(self.permit), "ab", self.start_hash)
        return vn_control.resume(self.a, self.start_hash, argv)


def _walk(lines: tuple[str, ...] = ("M", "W", "T", "P", "H"), without: dict[str, int] | None = None) -> list[str]:
    """The reduced schedule's labels in order; ``without``: a line -> its last generation (it stopped there)."""
    out = ["I"]
    for r in range(1, 9):
        out += [f"{x}-{1 + r}" for x in lines if x != "H"]
        if r % 2 == 0 and "H" in lines:
            out.append(f"H-{1 + r // 2}")
    last = without or {}
    return [x for x in out if x == "I" or int(x.split("-")[1]) <= last.get(x.split("-")[0], 99)]


FULL_WALK = _walk()


@pytest.mark.parametrize("at", ["I", "M-2", "W-3", "T-2", "P-3", "H-2", "M-4", "H-5"])
def test_pause_then_resume_continues_at_the_first_unsealed_job(tmp_path, at):
    """A marker stops the run inside one job of each kind (the identity collect, a generation of each line, H's
    placed generations). The resume replays that job and goes on in schedule order, never back and never skipping."""
    with _Walk(tmp_path, {at}, {}) as w:
        assert vn_control.execute(w.si) == vn_control.EXIT_PAUSED
        k = FULL_WALK.index(at)
        assert w.launched == FULL_WALK[:k + 1]
        first = vn_control.first_unsealed(w.run)
        assert first is not None
        assert first["label"] == at
        assert w.resume() == 0
        assert w.launched == FULL_WALK[:k + 1] + FULL_WALK[k:]
        att = json.loads((w.run / "attempts/01.json").read_text())
        if at != "I":
            line, g = at.split("-")
            assert att["aside"] == [f"{line}/loop/gen_{int(g):04d}"]  # only the interrupted job's partial output
        out = vn_control.recount(w.a, sha(w.run / "end.json"))
    assert set(out["continue_from"]) == set(w.lines)
    for line in w.lines:
        entry = out["continue_from"][line]
        n = 4 if line == "H" else 8
        assert entry["generation"] == 1 + n
        assert entry["seal"] == sha(w.run / line / f"loop/gen_{1 + n:04d}/phase.json")
        assert entry["settings"] == {"trunk_grad_probe": True, **ROSTERS["A", True][line][1]}
        assert entry["source"] == ROSTERS["A", True][line][0]
        assert entry["collect"] == ({"short_value_horizons": HORIZONS} if line == "T" else DEEP if line == "H" else {})
        assert out["elapsed"][line]["generations"] == n
        assert [r["generation"] for r in out["health"][line]] == list(range(2, 2 + n))
    assert out["lines"] == {"source": w.si["source"], "n": w.si["n"], "winner": "A", "pair": True}
    assert out["attempts"] == 2
    first = out["first_generation_games"]
    assert (first["generation"], first["equal"]) == (2, True)
    assert {k: set(v) for k, v in first["by_source"].items()} == {"M": {"M"}, "A": {"W", "T", "P"}}  # H in no group


def test_the_games_digest_is_of_everything_a_game_records_but_ts_coverage_entry(tmp_path):
    """Equal for the same games with and without #2052's entry (null on a capped game); different as soon as any
    other field, the order of the games or their number differs."""
    games: list[dict[str, Any]] = [
        {"game_id": i, "opening_id": f"o{i}", "book": 1, "moves": ["e2e4", "e7e5", f"g1f{i}"], "start_ply": 2,
         "total_plies": 80 + i, "rows": 20, "result": "1-0", "resolution": "mate", "final_fen": f"8/8/{i}",
         "resign": {"side": "black", "played_out": True, "wrong": False, "value": -0.95}} for i in range(3)]

    def digest(rows: list[dict]) -> str:
        path = tmp_path / "games.jsonl"
        path.write_text("".join(json.dumps(g) + "\n" for g in rows))
        return vn_control.games_digest(path)

    plain = digest(games)
    entries = ({"gap_ply": None, "gap_cause": None, "single_reply_plies": 2}, None, {"gap_ply": 7, "gap_cause": "x"})
    assert digest([{**g, "short_value": e} for g, e in zip(games, entries, strict=True)]) == plain
    other = {"game_id": 9, "opening_id": "o9", "book": 2, "moves": ["d2d4"], "start_ply": 3, "total_plies": 7, "rows": 21,
             "result": "0-1", "resolution": "resign", "final_fen": "8/9", "resign": None}
    assert set(other) == set(games[0])
    changed = [digest([games[0], {**games[1], k: v}, games[2]]) for k, v in other.items()]
    deeper = {**games[1], "resign": {**games[1]["resign"], "value": -0.96}}
    changed += [digest([games[0], deeper, games[2]]), digest([games[1], games[0], games[2]]), digest(games[:2])]
    assert len({plain, *changed}) == len(changed) + 1


def test_the_smallest_roster_walks_and_reports_a_differing_first_collect(tmp_path, capsys):
    with _Walk(tmp_path, set(), {}, winner="M", pair=False) as w:
        assert vn_control.execute(w.si) == 0
        assert w.launched == _walk(("M", "T", "H"))
        assert w.launched[:6] == ["I", "M-2", "T-2", "M-3", "T-3", "H-2"]
        out = vn_control.recount(w.a, sha(w.run / "end.json"))
        assert out["first_generation_games"]["equal"] is True
        games = w.run / "T/loop/gen_0002/collect/games.jsonl"
        assert sha(games) != sha(w.run / "M/loop/gen_0002/collect/games.jsonl")  # only T's own coverage entry differs
        games.write_text(games.read_text().replace('"game_id": 0', '"game_id": 1'))
        assert vn_control.first_generation_games(w.run, w.si)["equal"] is False
    health = [json.loads(x[7:]) for x in capsys.readouterr().out.splitlines() if x.startswith("health ")]
    assert [(h["line"], h["generation"]) for h in health][:5] == [("M", 2), ("T", 2), ("M", 3), ("T", 3), ("H", 2)]
    assert all(h["lever"]["line"] == h["line"] for h in health)


def test_an_arms_false_resignation_stop_ends_that_arm_only(tmp_path):
    with _Walk(tmp_path, set(), {"H": 60}) as w:
        assert vn_control.execute(w.si) == 0
        assert w.launched == _walk(without={"H": 2})
        assert vn_control.stopped_lines(w.run) == {"H": 2}
        out = vn_control.recount(w.a, sha(w.run / "end.json"))
    assert out["stopped_lines"] == {"H": 2}
    assert set(out["continue_from"]) == {"M", "W", "T", "P"}
    assert not (w.run / "H/loop/gen_0003").exists()


def test_pause_and_resume_after_an_arms_stop_skip_the_stopped_arm(tmp_path):
    """W ends on its false-resignation stop in its first generation; later a marker interrupts T. The resume
    starts at T's interrupted job: W's unsealed later generations are not the first unsealed job, and none runs."""
    expected = _walk(without={"W": 2})
    with _Walk(tmp_path, {"T-4"}, {"W": 60}) as w:
        assert vn_control.execute(w.si) == vn_control.EXIT_PAUSED
        k = expected.index("T-4")
        assert w.launched == expected[:k + 1]
        first = vn_control.first_unsealed(w.run)
        assert first is not None
        assert first["label"] == "T-4"
        assert w.resume() == 0
        assert w.launched == expected[:k + 1] + expected[k:]
        assert [x for x in w.launched if x.startswith("W-")] == ["W-2"]
        out = vn_control.recount(w.a, sha(w.run / "end.json"))
    assert out["stopped_lines"] == {"W": 2}
    assert set(out["continue_from"]) == {"M", "T", "P", "H"}


def test_the_shared_audits_defaults_are_the_earlier_runs(tmp_path):
    """The collect audit's process count, searches and tied-line name became class attributes for this run. Their
    defaults are what VTP, VLC, VM and VK were audited with, in the base class and in every earlier subclass."""
    import inspect

    from scripts import tied_phase_checks as audit
    from scripts import vlc_checks, vm_checks

    for cls in (audit.Phase, vlc_checks.VlcPhase, vm_checks.VmPhase, vk_checks.VkPhase):
        assert (cls.PROCS, cls.SEARCHES, cls.TIED_LINE) == (6, (100, 16), "T")
    counts = inspect.signature(audit.game_counts).parameters
    assert (counts["full"].default, counts["fast"].default) == (100, 16)
    assert inspect.signature(audit.check_openings).parameters["procs"].default == 6
    # The receipt of a real base-class phase: VTP's line T carries the learned gate, its line M none.
    for name in ("start.json", "d/collect/manifest.json", "d/train/manifest.json"):
        vmt._file(tmp_path / name, "{}")
    phase = object.__new__(audit.Phase)
    phase.run, phase.d, phase.g, phase.parents = tmp_path, tmp_path / "d", 7, {}
    phase.line = "T"
    assert phase.receipt(0.25)["gate"] == 0.25
    for gate in (None, 0.0):
        with pytest.raises(ValueError, match="unlearned tied gate"):
            phase.receipt(gate)
    phase.line = "M"
    assert phase.receipt(None)["gate"] is None
    with pytest.raises(ValueError, match="unexpected control gate"):
        phase.receipt(0.25)


def test_the_controls_false_resignation_stop_is_terminal(tmp_path):
    with _Walk(tmp_path, set(), {"M": 60}) as w:
        assert vn_control.execute(w.si) == vn_control.EXIT_STOPPED
        assert w.launched == ["I", "M-2"]
        assert "false resignation" in json.loads((w.run / "stopped.json").read_text())["reason"]
        assert not (w.run / "end.json").exists()


def test_a_generation_that_fails_the_lever_check_stops_the_run(tmp_path):
    def check(_run, line, g):
        if line == "T":
            raise ValueError("T: the value_sf_eval head did not move")
        return _row(line, g)

    with _Walk(tmp_path, set(), {}) as w, patch.object(vn_checks, "check_generation", check):
        assert vn_control.execute(w.si) == vn_control.EXIT_STOPPED
        assert w.launched == ["I", "M-2", "W-2", "T-2"]
        assert "did not move" in json.loads((w.run / "stopped.json").read_text())["reason"]


# ── A real learn phase on the tiny net ─────────────────────────────────────


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> dict[str, dict]:
    """One real collect on the tiny net that stores the short-term value target, then one real learn phase with
    T's registered lever and one without: the records the collect and the learn step themselves write."""
    import shutil

    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    root = tmp_path_factory.mktemp("vn_levers")
    with pytest.MonkeyPatch.context() as mp:
        openings, model_config = _setup(root, mp)
        # a playout cap as in every registered collect: without one the recorded fast searches are the full ones; VN's Q
        # scale, the old one (this seed's four games at a new run's 2.0 are all held out: nothing to train on)
        argv = [*_argv(root / "run", openings, model_config), "--full-prob", "0.5", "--fast-sims", "4",
                "--q-spread-floor", "1e-8", "--short-value-horizons", vn_checks.HORIZONS]
        assert simple_rl_loop.main(argv) == 0
    out: dict[str, dict] = {}
    for line in ("M", "T"):
        run = root / line
        shutil.copytree(root / "run", run)
        kw: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.5, "seed": 7, "lr": 1e-3,
                              "mirror_prob": 0.0, "weight_average": "ema", "trunk_grad_probe": True,
                              "value_game_weighting": "sqrt",
                              **vn_checks.added_train(line, "M")}
        train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None, settings=TrainSettings(**kw))
        out[line] = json.loads((run / "gen_0001/train/manifest.json").read_text())
    out["collect"] = {"stats": json.loads((root / "run/gen_0001/collect/stats.json").read_text()),
                      "manifest": json.loads((root / "run/gen_0001/collect/manifest.json").read_text()),
                      "games": (root / "run/gen_0001/collect/games.jsonl").read_text()}
    return out


def test_a_real_learn_phase_shows_ts_lever_live_and_fails_every_other_lines_check(trained):
    """The check against the records the learn step really writes: T's sealed manifest records its registered
    weight (and no horizon key), passes its own check and fails every other line's; the plain phase passes M's and
    fails T's."""
    t, m = trained["T"], trained["M"]
    recorded = {k: v for k, v in t["config"]["settings"].items() if k in vk_checks.OFF}
    assert recorded == {"trunk_grad_probe": True, "w_short_value": T_WEIGHT}
    # a one-generation window: generation 1 is the newest and only one, and nothing is a fork boundary
    own = vn_checks.lever_live("T", "M", t["summary"], (1,), 0)  # its own whole check, on the real records
    assert own["short_value"]["rows_with_target"]["1"] > 0
    assert own["short_value"]["heldout"]["short_value_rows"] > 0
    start, end = own["head_l2"]["value_sf_eval"]
    assert start != end
    assert set(own["trunk_grad"]["after"]) == {"policy", "wdl", "short_value"}
    a = t["summary"]["aux_targets"]
    assert set(a["realised_weights"]) == {*vn_checks.VK_PIN_WEIGHTS, "w_short_value"}  # this revision's four keys
    record = a["short_value"]
    assert record["horizon"] == 8
    assert record["generations"]["1"]["rows_with_target"] == a["rows"]["1"]["short_value_rows"] > 0
    assert record["value_row_weight_applied"] is True  # the sqrt game weight, as in the main line
    assert record["value_head_lr_mult_scales_head"] is False
    assert all(record["loss_on_first_batch"][w]["loss"] > 0 for w in ("before", "after"))
    for reading in (t["summary"]["heldout_before"], t["summary"]["heldout_after"],
                    t["summary"]["weight_average"]["heldout_average"]):
        assert reading["short_value_rows"] > 0
        assert reading["short_value_ce"] > 0
    for line, source in (("M", "M"), ("W", "A"), ("H", "M"), ("P", "A")):
        with pytest.raises((ValueError, KeyError, TypeError)):
            vn_checks.lever_live(line, source, t["summary"], (1,), 0)
    assert vn_checks.lever_live("M", "M", m["summary"], (1,), 0)["short_value"] == {}
    with pytest.raises((ValueError, KeyError, TypeError)):
        vn_checks.lever_live("T", "M", m["summary"], (1,), 0)
    with pytest.raises((ValueError, KeyError, TypeError)):
        vn_checks.short_value_live("T", True, m["summary"], (1,), 0)
    # the real collect's count is the real phase's training plus held-out rows with the target
    stored = trained["collect"]["stats"]["short_value"]["rows"]
    vn_checks.short_value_rows_trained(t["summary"], 1, stored, None)
    assert own["short_value"]["rows_with_target"]["1"] < stored
    with pytest.raises(ValueError, match="generation 1 trained"):
        vn_checks.short_value_rows_trained(t["summary"], 1, stored + 1, None)


def test_a_real_collect_records_the_stored_target_where_the_collect_check_reads_it(trained):
    """``collect_live`` on the records a real collect writes, with that collect's own small search settings in place
    of the registered ones: the names it asks for are the collector's."""
    st, c = trained["collect"]["stats"], trained["collect"]["manifest"]
    stored = st["short_value"]
    assert set(stored) == {"horizons", "rows", "of_rows", *vn_checks.SHORT_COVERAGE}
    assert set(vn_checks.SHORT_COVERAGE) == {"rows_without_target", "single_reply_plies", "games_with_gap"}
    assert set(stored["games_with_gap"]) == set(vn_checks.SHORT_GAPS) == set(short_value.SHORT_VALUE_GAP_CAUSES)
    own = {k: c["config"]["settings"][k] for k in vn_checks.PARENT_COLLECT}
    assert own == {"sims": 8, "fast_sims": 4, "collect_procs": 1}
    with patch.object(vn_checks, "PARENT_COLLECT", own):
        seen = vn_checks.collect_live("T", c, st)["short_value"]
        with pytest.raises(ValueError, match="below the floor"):
            vn_checks.collect_live("T", c, {**st, "short_value": {
                **stored, "rows": stored["rows"] // 2, "rows_without_target": stored["of_rows"] - stored["rows"] // 2}})
    assert seen == {**{k: stored[k] for k in ("rows", "of_rows", *vn_checks.SHORT_COVERAGE)},
                    "share": stored["rows"] / stored["of_rows"]}
    games = [json.loads(x) for x in trained["collect"]["games"].splitlines()]
    assert games
    assert all(vn_checks.SHORT_RECORD in g for g in games)  # the entry vn_control.games_digest leaves out
    assert stored["horizons"] == [4, 8, 16, 32]
    assert 0 < stored["rows"] <= stored["of_rows"] == st["rows"]
    assert c["config"]["settings"]["short_value_horizons"] == HORIZONS
    assert c["config"]["dataclasses"]["game"]["short_value_horizons"] == HORIZONS
    assert {"simulations", "fast_simulations", "gumbel_topk"} <= set(c["config"]["dataclasses"]["search"])
    assert set(st["rows_by_search_budget"]) == {str(c["config"]["settings"]["sims"])}
    assert c["collect_procs"] == c["config"]["settings"]["collect_procs"]


# ── The launch log is final when it is hashed (a real child, tests/late_writer.py) ──


def test_stopped_launch_records_the_final_log_and_replays(tmp_path, monkeypatch):
    """The supervisor's own stop path on a real child whose helper ignores SIGTERM and writes late (#2040)."""
    run, si = _run_dir(tmp_path)
    argv = late_writer.argv(tmp_path, "stop")
    monkeypatch.setattr(vn_control.Run, "argv", lambda self, spec: argv)
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a, **kw: "marker" if late_writer.up(tmp_path) else None)
    s = vn_control.Run(si, True)
    spec = s.plan[3]
    assert spec["label"] == "T-352"
    path, log = run / "jobs/T-352_a00_0.json", run / "jobs/T-352_a00_0.log"
    rec = s.launch(s.request(spec, 0), log, 0, 0)
    write(path, rec)
    assert (rec["code"], rec["interrupted"]) == (-15, "marker")
    assert late_writer.settled(log) == late_writer.FINAL_LOG
    assert rec["log"] == sha(log)
    assert s.accept(spec, path, rec, 0, {}) is False  # resumable: the replay accepts its own record
