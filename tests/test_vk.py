"""CPU-only VK checks: the four lines and their registered levers, the lever-live check, the parent boundary sealed
before the lever settings existed, the four private copies, the interleaved schedule with pause and resume, disk
and elapsed time. No GPU child and no supervisor process is started; manifests are synthetic (tests/test_vm.py's
sealed parent). The launch test at the end starts a real (tiny, CPU-only) child of its own and signals nothing
itself: only the supervisor's guarded group signal reaches the group it started.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest

from scripts import vk_checks, vk_control
from scripts.tied_prepare import files, sha, write
from tests import late_writer
from tests import test_vm as vmt

OWN_REV = vmt.OWN_REV
# The registration, written out a second time: a changed table in scripts/vk_checks.py fails here.
REGISTERED = {
    "M": {},
    "A": {"w_soft": 1.0, "soft_policy_temp": 4.0},
    "U": {"w_future": 0.15},
    "S": {"policy_surprise_mix": 0.5},
}
ALL_OFF = {"w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0, "soft_policy_temp": 2.0, "policy_surprise_mix": 0.0,
           "policy_surprise_cap": 0.0, "w_short_value": 0.0, "short_value_horizon": 8, "cuda_graphs": False,
           "matrix_momentum": None, "aux_optimizer": "adamw", "aurora_wide_polar": False}


class Usage(NamedTuple):
    total: int
    used: int
    free: int


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Free disk and memory are set here, never read from the host: CI runners differ."""
    box = {"disk": 2**50, "mem_kib": 2**40}
    monkeypatch.setattr(vk_control.shutil, "disk_usage", lambda p: Usage(0, 0, box["disk"]))
    monkeypatch.setattr(vk_control, "mem_available_kib", lambda: box["mem_kib"])
    return box


def _parent(tmp: Path) -> vmt.Parent:
    """A sealed VM-kind parent, line V, final boundary B = 3. Its manifests carry no lever setting: they were
    sealed before the fields existed."""
    return vmt._parent(tmp, kind="VM", line="V")


def _vk_run(tmp: Path, p: vmt.Parent) -> Path:
    boundary = vk_checks.parent_boundary(p.permit)
    run = (tmp / "VK-20261219").resolve()
    run.mkdir()
    write(run / "start.json", {
        "run": str(run), "parent": boundary, "base": boundary["base"], "N": vk_checks.N,
        "lines": list(vk_checks.LINES), "levers": vk_checks.LEVERS, "common": vk_checks.COMMON, "revision": OWN_REV,
        "lr": dict.fromkeys(vk_checks.LINES, vmt.LR), "mult": 0.5,
        "w_wdl": dict.fromkeys(vk_checks.LINES, boundary["w_wdl"]), "weighting": "sqrt",
        "train_jsonl": boundary["train_jsonl"], "train_sha256": boundary["train_sha256"],
        "pid": 10, "wall": 0, "mono": 0, "boot": "b", "permit": "/p.json", "pin": "ab", "bank": str(tmp),
        "gpu_python": "/py", "lineage_bytes": 0})
    return run


# ── The registration ───────────────────────────────────────────────────────


def test_four_lines_twenty_four_generations_and_the_registered_levers():
    """Mutants caught here: A and U swapped, S given A's settings, A's soft weight zeroed, the surprise mix
    dropped."""
    assert vk_checks.LINES == ("M", "A", "U", "S")
    assert vk_checks.N == 24
    assert vk_checks.LEVERS == REGISTERED
    assert vk_checks.COMMON == {"trunk_grad_probe": True}
    assert vk_checks.CONTROL == "M"
    for line, lever in REGISTERED.items():
        assert vk_checks.lever_values(line) == {**ALL_OFF, "trunk_grad_probe": True, **lever}
    assert all(v["w_moves_left"] == 0.0 for v in map(vk_checks.lever_values, vk_checks.LINES))


def test_line_settings_are_the_parents_plus_the_lines_lever():
    parent = vmt._train_settings(0.25)
    for line, lever in REGISTERED.items():
        got = vk_checks.line_settings(parent, line)
        assert got == {**parent, "trunk_grad_probe": True, **lever}
        assert {k: v for k, v in got.items() if k not in parent} == {"trunk_grad_probe": True, **lever}
    assert parent == vmt._train_settings(0.25)  # the parent's record is not edited
    with pytest.raises(ValueError, match="already carries a lever"):
        vk_checks.line_settings({**parent, "w_soft": 1.0}, "M")
    with pytest.raises(ValueError, match="lever setting"):
        vk_checks.line_settings(parent, "V")  # not a line of this run


def test_lever_names_are_the_learn_steps_own():
    """Every name vk_checks takes from the learn step, against the learn step's tables: a rename there fails here
    instead of registering a setting that is accepted and ignored."""
    from chess_anti_engine.simple_rl import learn

    assert dict(learn.LEVER_OFF_SETTINGS) == vk_checks.OFF
    assert set(vk_checks.AUX) == set(learn.AUX_TARGET_KEYS)
    for weight, (column, head, term) in vk_checks.AUX.items():
        assert learn.AUX_LOSS_KEYS[weight] == column
        assert learn.AUX_HEAD_MODULES[weight] == head
        # the probe term's loss-weight kwarg is the one the setting is passed to compute_loss as
        assert learn.PROBE_TERMS[term][1] == learn.AUX_LOSS_KWARGS[weight]
    assert set(vk_checks.BASE_PROBE_TERMS) <= set(learn.PROBE_TERMS)
    assert {vk_checks.SOFT_WEIGHT, vk_checks.SOFT_TEMP, vk_checks.SURPRISE_MIX,
            vk_checks.SURPRISE_CAP} <= set(learn.LEVER_OFF_SETTINGS)
    assert learn.SURPRISE_ROW_WEIGHT == vk_checks.ROW_WEIGHT
    for lever in vk_checks.LEVERS.values():
        assert set(lever) <= set(learn.LEVER_OFF_SETTINGS)
    assert {"w_future": learn.AUX_TARGET_KEYS["w_future"],
            vk_checks.SURPRISE_MIX: learn.SURPRISE_SOURCE_KEYS} == vk_checks.STORED
    assert learn.AUX_TARGET_KEYS["w_soft"] == ()  # the soft target is derived, so it needs no stored field
    assert set(vk_checks.STORED_FLAG.values()) <= {x for v in vk_checks.STORED.values() for x in v}


def test_every_lines_settings_validate_and_record_themselves():
    """The claim's check: each line's settings build, validate and are recorded unchanged; a table the learn step
    would refuse or ignore (a soft temperature without a soft weight) refuses the claim."""
    from chess_anti_engine.simple_rl import collect, learn

    ts = learn.recorded_settings(learn.TrainSettings())
    assert not set(ts) & set(vk_checks.OFF)  # a parent sealed without the new fields
    c = {"config": {"settings": collect.CollectSettings(games=3840).recorded_settings()}}
    vk_checks.settings_round_trip(c, {"config": {"settings": ts}})
    zeroed = {**vk_checks.LEVERS, "A": {**vk_checks.LEVERS["A"], "w_soft": 0.0}}
    with patch.object(vk_checks, "LEVERS", zeroed), pytest.raises(ValueError, match="soft_policy_temp"):
        vk_checks.settings_round_trip(c, {"config": {"settings": ts}})
    unknown = {**vk_checks.LEVERS, "S": {"policy_surprise": 0.5}}
    with patch.object(vk_checks, "LEVERS", unknown), pytest.raises(TypeError):
        vk_checks.settings_round_trip(c, {"config": {"settings": ts}})


class _Phase(NamedTuple):
    """What the child's train-settings check reads of a phase."""
    line: str
    train: dict
    lr: float
    w_wdl: float
    weighting: str


def _child_phase(line: str, lever: dict) -> _Phase:
    """A phase whose recorded train settings are the main line's kind (carried optimizer, EMA, sqrt weighting,
    head multiplier 0.5) plus ``lever``."""
    from chess_anti_engine.simple_rl import learn

    base = learn.TrainSettings(device="cpu", lr=vmt.LR, w_wdl=0.25, value_head_lr_mult=0.5,
                               value_game_weighting="sqrt", optimizer_state="continue",
                               reapply_optimizer_hparams=True, weight_average="ema", weight_average_decay=0.996)
    base.validate()
    return _Phase(line, {**learn.recorded_settings(base), "trunk_grad_probe": True, **lever}, vmt.LR, 0.25, "sqrt")


@pytest.mark.parametrize("line", ["M", "A", "U", "S"])
def test_each_lines_lever_reaches_the_childs_settings_object(line):
    from scripts import rl_vk_phase

    t = rl_vk_phase.train_settings(_child_phase(line, REGISTERED[line]))  # pyright: ignore[reportArgumentType]
    for k, v in {**ALL_OFF, "trunk_grad_probe": True, **REGISTERED[line]}.items():
        assert getattr(t, k) == v


@pytest.mark.parametrize(("line", "lever"), [
    ("S", REGISTERED["A"]),                                   # S given A's settings
    ("A", REGISTERED["U"]),                                   # A and U swapped
    ("U", REGISTERED["A"]),
    ("A", {**REGISTERED["A"], **REGISTERED["U"]}),            # both auxiliary terms in one line (the dropped pair)
    ("U", {**REGISTERED["A"], **REGISTERED["U"]}),
    ("A", {"w_soft": 8.0, "soft_policy_temp": 4.0}),          # the dropped soft weight
    ("A", {"w_soft": 1.0}),                                   # the temperature left at its default
    ("U", {}),                                                # the future weight dropped
    ("S", {}),                                                # the surprise mix dropped
    ("M", REGISTERED["S"]),                                   # a lever on the control
    ("A", {**REGISTERED["A"], "w_moves_left": 0.02}),         # moves-left stays 0 everywhere
    ("U", {**REGISTERED["U"], "policy_surprise_mix": 0.5}),   # two arms' levers in one line
])
def test_a_swapped_or_dropped_lever_is_refused_by_the_child(line, lever):
    from scripts import rl_vk_phase

    with pytest.raises(ValueError, match=f"lever settings of line {line}"):
        rl_vk_phase.train_settings(_child_phase(line, lever))  # pyright: ignore[reportArgumentType]


# ── The lever is proven live from the sealed train summary ─────────────────


def _probe(line: str) -> dict:
    lever = REGISTERED[line]
    weights = {"policy": 1.0, "wdl": 0.25}
    if "w_soft" in lever:
        weights.update(soft_policy=lever["w_soft"])
    if "w_future" in lever:
        weights.update(future_policy=lever["w_future"])
    terms = {t: {"weight": w, "grad_norm": 0.5, "share": 1 / len(weights)} for t, w in weights.items()}
    # read off the tensor batch handed to the loss: present only when that batch carries the weight
    batch = {"policy_row_weight": {"min": 0.5, "max": 3.9}} if "policy_surprise_mix" in lever else {}
    return json.loads(json.dumps({"batch": "the phase's first planned batch, unmirrored",
                                  "before": {"terms": terms, **batch}, "after": {"terms": terms, **batch}}))


def _summary(line: str, g: int = 5) -> dict:
    """The lever part of a train summary as the learn step writes it for ``line`` (window g-1, g)."""
    lever = REGISTERED[line]
    window = (str(g - 1), str(g))
    s: dict = {"losses": {"loss": 2.1, "policy_loss": 1.5, "wdl_loss": 0.6}, "trunk_grad_probe": _probe(line)}
    soft, future = "w_soft" in lever, "w_future" in lever
    if soft or future:  # the record names only the term the line trains (the other weight is realised as 0)
        own = {"soft_policy_loss": 2.5} if soft else {"future_policy_loss": 1.9}
        head = "policy_soft" if soft else "policy_future"
        s["losses"].update(own)
        s["aux_targets"] = {
            "realised_weights": {"w_soft": lever.get("w_soft", 0.0), "w_future": lever.get("w_future", 0.0),
                                 "w_moves_left": 0.0, "w_short_value": 0.0},
            "losses": dict(own),
            "rows": {x: {"network_turn_rows": 100, "policy_rows": 100,
                         **({"soft_rows": 100} if soft else {"future_rows": 90, "future_rows_with_legal_mask": 90})}
                     for x in window},
            "soft_target": {"temperature": lever["soft_policy_temp"], "source": "stored", "rows": 200,
                            "main_policy_rows": 200} if soft else None,
            "head_param_l2_start": {head: {"l2": 3.0}}, "head_param_l2_end": {head: {"l2": 3.1}}}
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


AUX_RECORD_OF_A = _summary("A")["aux_targets"]
AUX_RECORD_OF_U = _summary("U")["aux_targets"]
TERM = {"weight": 1.0, "grad_norm": 0.5, "share": 0.2}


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


@pytest.mark.parametrize("line", ["M", "A", "U", "S"])
def test_lever_check_accepts_each_lines_own_summary_and_reports_what_it_saw(line):
    seen = vk_checks.lever_live(line, _summary(line), (4, 5))
    assert set(seen["trunk_grad"]) == {"before", "after"}
    assert seen["losses"]["policy_loss"] == 1.5
    if line == "A":
        assert seen["realised_weights"] == {"w_soft": 1.0, "w_future": 0.0, "w_moves_left": 0.0, "w_short_value": 0.0}
        assert seen["soft_temperature"] == 4.0
        assert seen["head_l2"] == {"policy_soft": [3.0, 3.1]}
        assert set(seen["trunk_grad"]["before"]) == {"policy", "wdl", "soft_policy"}
        assert "future_policy_loss" not in seen["losses"]
    elif line == "U":
        assert seen["realised_weights"] == {"w_soft": 0.0, "w_future": 0.15, "w_moves_left": 0.0, "w_short_value": 0.0}
        assert seen["soft_temperature"] is None
        assert seen["head_l2"] == {"policy_future": [3.0, 3.1]}
        assert set(seen["trunk_grad"]["before"]) == {"policy", "wdl", "future_policy"}
        assert "soft_policy_loss" not in seen["losses"]
    else:
        assert "realised_weights" not in seen
        assert set(seen["trunk_grad"]["before"]) == {"policy", "wdl"}
    if line == "S":
        assert seen["mix"] == 0.5
        assert seen["weights"]["5"]["max"] > seen["weights"]["5"]["min"]
    else:
        assert "weights" not in seen


@pytest.mark.parametrize(("line", "path", "value"), [
    ("A", ("aux_targets",), _edit),                                          # the record is absent
    ("U", ("aux_targets",), _edit),
    ("A", ("aux_targets", "losses", "soft_policy_loss"), 0.0),                # a zero soft loss
    ("U", ("aux_targets", "losses", "future_policy_loss"), None),             # no future loss value
    ("A", ("losses", "soft_policy_loss"), _edit),                             # the loss column is missing
    ("U", ("losses", "future_policy_loss"), _edit),
    ("A", ("aux_targets", "realised_weights", "w_soft"), 8.0),                # the dropped weight reached the loss
    ("A", ("aux_targets", "realised_weights", "w_soft"), 0.0),                # the weight was zeroed
    ("U", ("aux_targets", "realised_weights", "w_future"), 0.0),
    ("A", ("aux_targets", "realised_weights", "w_moves_left"), 0.02),         # moves-left must stay 0
    ("A", ("aux_targets", "realised_weights", "w_short_value"), 0.25),        # the short-term value weight must stay 0
    ("U", ("losses", "sf_eval_loss"), 0.4),                                   # a loss column of a term no line trains
    ("A", ("aux_targets", "soft_target", "temperature"), 2.0),                # the default temperature
    ("A", ("aux_targets", "rows", "4", "soft_rows"), 0),                      # a window generation without targets
    ("U", ("aux_targets", "rows", "4", "future_rows"), 0),
    ("A", ("aux_targets", "rows", "5"), _edit),
    ("A", ("aux_targets", "head_param_l2_end", "policy_soft", "l2"), 3.0),    # the soft head did not move
    ("U", ("aux_targets", "head_param_l2_end", "policy_future", "l2"), 3.0),  # the future head did not move
    ("A", ("trunk_grad_probe", "before", "terms", "soft_policy"), _edit),     # the term never reached the trunk
    ("U", ("trunk_grad_probe", "after", "terms", "future_policy", "grad_norm"), 0.0),
    ("A", ("trunk_grad_probe", "before", "terms", "soft_policy", "weight"), 8.0),
    # One lever a line: A shows nothing of the future term, U nothing of the soft term.
    ("A", ("aux_targets", "realised_weights", "w_future"), 0.15),             # the future weight reached A's loss
    ("U", ("aux_targets", "realised_weights", "w_soft"), 1.0),                # the soft weight reached U's loss
    ("A", ("trunk_grad_probe", "after", "terms", "future_policy"), TERM),     # the other term in the probe
    ("U", ("trunk_grad_probe", "before", "terms", "soft_policy"), TERM),
    ("A", ("losses", "future_policy_loss"), 1.9),                             # the other term's loss column
    ("U", ("losses", "soft_policy_loss"), 2.5),
    ("A", ("aux_targets", "losses", "future_policy_loss"), 1.9),              # ... its loss value in the record
    ("U", ("aux_targets", "losses", "soft_policy_loss"), 2.5),
    ("A", ("aux_targets", "rows", "5", "future_rows"), 90),                   # ... its target rows
    ("U", ("aux_targets", "rows", "4", "soft_rows"), 100),
    ("A", ("aux_targets", "head_param_l2_end", "policy_future"), {"l2": 2.0}),  # ... its head
    ("U", ("aux_targets", "head_param_l2_start", "policy_soft"), {"l2": 2.0}),
    ("U", ("aux_targets", "soft_target"), AUX_RECORD_OF_A["soft_target"]),    # a soft target derived for U
    ("S", ("policy_surprise",), _edit),                                       # the record is absent
    ("S", ("policy_surprise", "mix"), 0.25),
    ("S", ("policy_surprise", "generations", "5", "weight", "max"), 0.5),     # max equals min: every weight alike
    ("S", ("policy_surprise", "generations", "4", "all_one"), True),
    ("S", ("policy_surprise", "generations", "4", "weighted_rows"), 0),
    ("S", ("policy_surprise", "generations", "4"), _edit),                    # one window generation unweighted
    ("S", ("policy_surprise", "presented"), None),                            # nothing was presented
    # The weight must be in the tensor batch the loss was called with, and vary there.
    ("S", ("trunk_grad_probe", "before", "policy_row_weight"), _edit),
    ("S", ("trunk_grad_probe", "after", "policy_row_weight"), _edit),
    ("S", ("trunk_grad_probe", "after", "policy_row_weight", "max"), 0.5),    # every row of the batch alike
    ("S", ("trunk_grad_probe", "before", "policy_row_weight"), {"min": 1.0, "max": 1.0}),
    ("M", ("trunk_grad_probe", "before", "policy_row_weight"), {"min": 0.5, "max": 3.9}),  # a weight on the control
    ("A", ("trunk_grad_probe", "after", "policy_row_weight"), {"min": 0.5, "max": 3.9}),
    ("U", ("trunk_grad_probe", "before", "policy_row_weight"), {"min": 1.0, "max": 1.0}),
    ("S", ("policy_surprise", "generations", "4", "weight_max"), _edit),      # the readings the operator sees
    ("S", ("policy_surprise", "generations", "5", "one_hot"), _edit),
    ("S", ("policy_surprise", "cap"), 4.5),                                   # a cap that is not registered
    ("S", ("policy_surprise", "presented", "5", "policy_rows"), 0),
    ("M", ("trunk_grad_probe",), _edit),                                      # the probe did not run
    ("M", ("losses", "soft_policy_loss"), 2.5),                               # an auxiliary loss column on the control
    # The control's probe reads the arguments the loss was called with: an auxiliary term there is a weight that
    # reached the loss, whatever the settings object says.
    ("M", ("trunk_grad_probe", "before", "terms", "soft_policy"), {"weight": 8.0, "grad_norm": 0.5, "share": 0.3}),
    ("M", ("trunk_grad_probe", "after", "terms", "future_policy"), {"weight": 0.15, "grad_norm": 0.5, "share": 0.1}),
    ("S", ("trunk_grad_probe", "before", "terms", "soft_policy"), {"weight": 8.0, "grad_norm": 0.5, "share": 0.3}),
    ("M", ("aux_targets",), AUX_RECORD_OF_A),                                 # the record alone, nothing else changed
    ("S", ("aux_targets",), AUX_RECORD_OF_A),
    ("M", ("aux_targets",), AUX_RECORD_OF_U),
    ("S", ("aux_targets",), AUX_RECORD_OF_U),
    ("S", ("losses", "future_policy_loss"), 1.9),
    ("S", ("trunk_grad_probe", "after"), _edit),
])
def test_lever_check_rejects_a_summary_that_shows_the_lever_inert(line, path, value):
    vk_checks.lever_live(line, _summary(line), (4, 5))
    with pytest.raises((ValueError, KeyError, TypeError)):
        vk_checks.lever_live(line, _edit(_summary(line), path, value), (4, 5))


@pytest.mark.parametrize(("line", "column"), [("A", "soft_policy_loss"), ("U", "future_policy_loss")])
@pytest.mark.parametrize("value", [0.0, -1.0, None])
def test_lever_check_needs_a_positive_auxiliary_loss(line, column, value):
    """The same non-positive value in the record and in the loss columns: a term that was in the loss at weight
    w but trained on nothing reads 0."""
    s = _edit(_edit(_summary(line), ("aux_targets", "losses", column), value), ("losses", column), value)
    with pytest.raises(ValueError, match="not a positive loss value"):
        vk_checks.lever_live(line, s, (4, 5))


@pytest.mark.parametrize(("line", "other"), [
    ("M", "A"), ("M", "U"), ("M", "S"), ("S", "A"), ("S", "U"), ("A", "S"), ("U", "S"), ("A", "U"), ("U", "A"),
    ("S", "M"), ("A", "M"), ("U", "M")])
def test_lever_check_rejects_another_lines_summary(line, other):
    """M must show the absence of all three records; an arm must show its own lever and no other."""
    with pytest.raises(ValueError, match=line):
        vk_checks.lever_live(line, _summary(other), (4, 5))


def test_surprise_readings_reach_the_health_line_and_a_cap_is_one_table_entry(monkeypatch):
    """What the operator sees every generation for S: the largest weight, the one-hot rows' count and largest
    weight, and the weight range in the batch handed to the loss. And a cap added to S's table entry alone
    reaches the settings and is then required of the record: recorded, and no weight above it."""
    seen = vk_checks.lever_live("S", _summary("S"), (4, 5))
    assert seen["weight_max"] == {"4": 4.2, "5": 4.2}
    assert seen["one_hot"] == {g: {"rows": 7, "weight_max": 3.5} for g in ("4", "5")}
    assert seen["batch_weight"] == {w: {"min": 0.5, "max": 3.9} for w in ("before", "after")}
    row = {**_row("S", 5), "line": "S", "generation": 5, "wilson_lower": 0.0, "ns": 1, "lever": seen}
    assert vk_control.health(row, 2**40)["lever"]["one_hot"]["5"] == {"rows": 7, "weight_max": 3.5}
    assert "batch_weight" not in vk_checks.lever_live("M", _summary("M"), (4, 5))

    monkeypatch.setitem(vk_checks.LEVERS, "S", {"policy_surprise_mix": 0.5, "policy_surprise_cap": 5.0})
    assert vk_checks.lever_values("S")["policy_surprise_cap"] == 5.0
    assert vk_checks.line_settings({"lr": 1e-3}, "S")["policy_surprise_cap"] == 5.0
    assert vk_checks.lever_values("A")["policy_surprise_cap"] == 0.0
    with pytest.raises((ValueError, KeyError), match="cap"):
        vk_checks.lever_live("S", _summary("S"), (4, 5))  # the cap never reached the weights
    capped = _edit(_summary("S"), ("policy_surprise", "cap"), 5.0)
    assert vk_checks.lever_live("S", capped, (4, 5))["mix"] == 0.5
    with pytest.raises(ValueError, match="maximum"):
        vk_checks.lever_live("S", _edit(capped, ("policy_surprise", "generations", "4", "weight_max"), 6.0), (4, 5))
    with pytest.raises(ValueError, match="batch"):
        vk_checks.lever_live("S", _edit(capped, ("trunk_grad_probe", "before", "policy_row_weight", "max"), 6.0),
                             (4, 5))


def test_lever_check_reads_the_phases_own_window():
    with pytest.raises(ValueError, match="rows"):
        vk_checks.lever_live("A", _summary("A", g=5), (5, 6))
    with pytest.raises(ValueError, match="generations"):
        vk_checks.lever_live("S", _summary("S", g=5), (5, 6))


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> dict[str, dict]:
    """One real collect on the tiny net, then one real learn phase per line with that line's registered lever:
    the train summaries the learn step itself writes, read back from the sealed manifests."""
    import shutil

    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    root = tmp_path_factory.mktemp("vk_levers")
    with pytest.MonkeyPatch.context() as mp:
        openings, model_config = _setup(root, mp)
        assert simple_rl_loop.main(_argv(root / "run", openings, model_config)) == 0
    out = {}
    for line in vk_checks.LINES:
        run = root / line
        shutil.copytree(root / "run", run)
        kw: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.0, "seed": 7, "lr": 1e-3,
                              "mirror_prob": 0.0, **vk_checks.line_settings({}, line)}
        settings = TrainSettings(**kw)
        train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None, settings=settings)
        out[line] = json.loads((run / "gen_0001/train/manifest.json").read_text())
    out["root"] = {"path": str(root)}
    return out


def test_the_claim_readers_see_what_a_real_collect_and_checkpoint_store(trained):
    """The two torch-free readers of the claim check against real files: a shard the collect wrote stores every
    field the levers read, with rows flagged, and a checkpoint the trainer wrote names both auxiliary heads."""
    root = Path(trained["root"]["path"])
    shard = sorted((root / "run").rglob("shard_*.zarr"))[0]
    fields = vk_checks.stored_fields(shard)
    for lever, names in vk_checks.STORED.items():
        assert set(names) <= set(fields)
        assert (fields[vk_checks.STORED_FLAG[lever]] or 0) > 0
    names = vk_checks.checkpoint_names(Path(trained["A"]["outputs"]["model"]["path"]))
    assert any(".policy_soft." in f".{n}" for n in names)
    assert any(".policy_future." in f".{n}" for n in names)


def _boundary(tmp: Path, names: tuple[str, ...]) -> Path:
    """A parent loop whose generation 3 has one shard directory and a zip checkpoint naming ``names``."""
    import pickle
    import zipfile

    gen = tmp / "loop/gen_0003"
    (gen / "collect/shards/shard_000000.zarr").mkdir(parents=True)
    (gen / "train").mkdir()
    with zipfile.ZipFile(gen / "train/model.pt", "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps({"model": dict.fromkeys(names, 0), "step": 7}))
    write(gen / "train/manifest.json", {"config": {"realised": {"optimizer": {"grad_clip": {"mode": "zclip"}}}}})
    return tmp / "loop"


def test_claim_refuses_a_parent_that_cannot_feed_a_lever_before_the_permit_is_used(tmp_path, monkeypatch):
    """A parent whose rows lack a stored field a lever reads, or whose checkpoint lacks an auxiliary head, is
    refused at the claim: no used-permit file, no run directory."""
    heads = ("policy_own.w", "_orig_mod.policy_soft.proj.weight", "policy_future.proj.bias")
    full = {**{k: None for names in vk_checks.STORED.values() for k in names}, "x": None,
            "has_future": 40, "has_root_log_prior": 90}
    stored = dict(full)
    monkeypatch.setattr(vk_checks, "stored_fields", lambda shard: dict(stored))
    loop = _boundary(tmp_path, heads)
    seen = vk_checks.parent_feeds_levers(loop, 3)
    assert seen == {"shard": "shard_000000.zarr", "flagged_rows": {"has_future": 40, "has_root_log_prior": 90},
                    "heads": ["policy_future", "policy_soft"], "grad_clip": {"mode": "zclip"}}

    permit = tmp_path / "permit.json"
    permit.write_text("{}")
    a = {"run": str(tmp_path / "VK-20261219"), "permit": str(permit), "base": 3, "parent": {"loop": str(loop)}}
    for drop, message in (("future_legal_mask", "future_legal_mask"), ("root_log_prior", "root_log_prior"),
                          ("root_child_visits", "root_child_visits")):
        stored.clear()
        stored.update({k: v for k, v in full.items() if k != drop})
        with pytest.raises(ValueError, match=message):
            vk_control.claim(a, [])
    for flag in ("has_future", "has_root_log_prior"):
        stored.clear()
        stored.update({**full, flag: 0})
        with pytest.raises(ValueError, match=f"carries {flag}"):
            vk_control.claim(a, [])
    stored.clear()
    stored.update(full)
    for missing in ("policy_soft", "policy_future"):
        other = tmp_path / missing
        other.mkdir()
        # a name that only contains the head's name (no such module) does not count
        kept = (*(n for n in heads if missing not in n), f"not_{missing}.w", f"{missing}_scale")
        a["parent"] = {"loop": str(_boundary(other, kept))}
        with pytest.raises(ValueError, match=f"no {missing} head"):
            vk_control.claim(a, [])
    assert not permit.with_suffix(".used").exists()
    assert not (tmp_path / "VK-20261219").exists()


@pytest.mark.parametrize("line", ["M", "A", "U", "S"])
def test_a_real_learn_phase_shows_its_own_lever_live_and_no_other(trained, line):
    """The check against the records the learn step really writes (not a hand-built summary): each line's sealed
    manifest records its registered settings and passes its own lever check, and fails every other line's."""
    m = trained[line]
    recorded = {k: v for k, v in m["config"]["settings"].items() if k in vk_checks.OFF}
    assert recorded == {"trunk_grad_probe": True, **REGISTERED[line]}
    seen = vk_checks.lever_live(line, m["summary"], (1,))
    assert seen["losses"] == m["summary"]["losses"]
    for other in vk_checks.LINES:
        if other != line:
            with pytest.raises((ValueError, KeyError)):
                vk_checks.lever_live(other, m["summary"], (1,))


# ── Parent, fork and pin ───────────────────────────────────────────────────


def test_parent_must_be_a_sealed_vm_kind_run_without_a_lever(tmp_path):
    p = _parent(tmp_path)
    out = vk_checks.parent_boundary(p.permit)
    assert (out["kind"], out["line"], out["base"]) == ("VM", "V", 3)
    assert set(p.permit) == {"run", "end_sha256", "line", "decision", "unread_continue_m"}
    with pytest.raises(ValueError, match="end seal"):
        vk_checks.parent_boundary(dict(p.permit, end_sha256="0" * 64))
    with pytest.raises(ValueError, match="one line"):
        vk_checks.parent_boundary(dict(p.permit, decision={"file": "/d.json", "sha256": "0"}))
    with pytest.raises(ValueError, match="parent fields"):
        vk_checks.parent_boundary({k: v for k, v in p.permit.items() if k != "decision"})


def test_a_vlw_parent_is_refused(tmp_path):
    p = vmt._parent(tmp_path, kind="VLW", line="M")
    with pytest.raises(ValueError, match="VM-kind"):
        vk_checks.parent_boundary(p.permit)


def _reseal(p: vmt.Parent, edit) -> dict:
    """Edit the parent's boundary train manifest and reseal the run around it, as a parent that was sealed so."""
    gen = p.run / "V/loop/gen_0003"
    t = json.loads((gen / "train/manifest.json").read_text())
    edit(t)
    (gen / "train/manifest.json").write_text(json.dumps(t))
    ph = json.loads((gen / "phase.json").read_text())
    ph["train_sha"] = sha(gen / "train/manifest.json")
    (gen / "phase.json").write_text(json.dumps(ph))
    end = json.loads((p.run / "end.json").read_text())
    end["generations"]["V"][-1]["seal"] = sha(gen / "phase.json")
    (p.run / "end.json").write_text(json.dumps(end))
    return dict(p.permit, end_sha256=sha(p.run / "end.json"))


def test_a_parent_that_already_carries_a_lever_is_refused(tmp_path):
    p = _parent(tmp_path)
    permit = _reseal(p, lambda t: t["config"]["settings"].update(policy_surprise_mix=0.5))
    with pytest.raises(ValueError, match="already carries a lever"):
        vk_checks.parent_boundary(permit)


def test_prepare_gives_every_line_its_own_copy_of_the_boundary(tmp_path):
    p = _parent(tmp_path)
    run = _vk_run(tmp_path, p)
    receipt = vk_checks.prepare(run)
    src = p.run / "V/loop"
    assert set(receipt["lines"]) == set(vk_checks.LINES)
    inodes = set()
    for line in vk_checks.LINES:
        loop = run / line / "loop"
        assert receipt["lines"][line]["raw"] == sha(src / "gen_0003/train/model.pt")
        for rel in ("gen_0003/train/model.pt", "gen_0003/train/weight_average_state.pt",
                    "gen_0003/train/model_avg.pt", "gen_0003/collect/shards/shard_0.npz",
                    "dup_sketch/through_gen_0003.npz", "openings_seen/through_gen_0003.npy",
                    "gen_0002/train/presented.npz"):
            assert sha(loop / rel) == sha(src / rel)
            inodes.add(os.stat(loop / rel).st_ino)
            assert os.stat(loop / rel).st_ino != os.stat(src / rel).st_ino
        assert not (loop / "gen_0003/phase.json").exists()  # the parent's seal stays in the parent
        vk_checks.check_carried_diagnostics(run, line)
    assert len(inodes) == 7 * len(vk_checks.LINES)  # new inodes in every line
    assert vk_checks.verify_prepared(run)["inventory_sha256"] == receipt["inventory_sha256"]
    assert not [q for q in files(p.run) if q.stat().st_mtime_ns > (run / "start.json").stat().st_mtime_ns]
    # A copy replaced by a link to another line's copy, or to the parent's file, is caught.
    target = run / "S/loop/gen_0003/train/model.pt"
    target.unlink()
    os.link(run / "M/loop/gen_0003/train/model.pt", target)
    with pytest.raises(ValueError, match="linked to another line"):
        vk_checks.verify_prepared(run)
    target.unlink()
    os.link(src / "gen_0003/train/model.pt", target)
    with pytest.raises(ValueError, match="linked to the parent"):
        vk_checks.verify_prepared(run)


def test_lineage_bytes_is_the_size_of_one_copy(tmp_path):
    p = _parent(tmp_path)
    src = p.run / "V/loop"
    items = vk_checks.inventory(src, 3)
    carried = vk_checks.diagnostics(json.loads((src / "gen_0003/collect/manifest.json").read_text()))
    expected = sum((src / k).stat().st_size for k in [*items, *carried])
    assert vk_checks.lineage_bytes(src, 3) == expected > 0
    run = _vk_run(tmp_path, p)
    vk_checks.prepare(run)
    for line in vk_checks.LINES:
        assert sum(q.stat().st_size for q in files(run / line)) == expected


def _own_generation(run: Path, line: str, g: int, rev: str, settings: dict) -> None:
    tr = run / line / "loop" / f"gen_{g:04d}/train"
    outs = {k: {"path": str(tr / f), "sha256": vmt._file(tr / f, f"{k}{g}{line}")}
            for k, f in (("model", "model.pt"), ("model_avg", "model_avg.pt"),
                         ("weight_average_state", "weight_average_state.pt"))}
    manifest = tr / "manifest.json"
    if manifest.exists():
        manifest.unlink()
    write(manifest, {"generation": g, "stage": "train", "git": {"sha": rev, "dirty": False},
                     "outputs": outs, "config": {"arch": vmt.ARCH, "settings": settings}})


@pytest.mark.parametrize("line", ["M", "A", "U", "S"])
def test_parent_boundary_without_the_new_fields_is_accepted_at_the_fork_only(tmp_path, line):
    """Generation B was sealed at the parent's revision without any lever field: accepted as the parent of
    generation B+1 in every line. Every later generation must carry VK's revision and the line's settings."""
    p = _parent(tmp_path)
    run = _vk_run(tmp_path, p)
    vk_checks.prepare(run)
    inherited = vmt._train_settings(0.1)
    boundary = json.loads((run / line / "loop/gen_0003/train/manifest.json").read_text())
    assert boundary["config"]["settings"] == inherited  # no lever field
    assert boundary["git"]["sha"] == vmt.PARENT_REV
    phase = vk_checks.VkPhase(run, line, 4)
    assert phase.prev.name == "gen_0003"
    assert phase.train == {**inherited, "trunk_grad_probe": True, **REGISTERED[line]}
    assert phase.collect == vmt.COLLECT_SETTINGS  # the parent's collection in every line
    assert (phase.lr, phase.w_wdl, phase.heads_only) == (vmt.LR, 0.1, True)
    own = phase.train
    other = {**inherited, "trunk_grad_probe": True, **REGISTERED["A" if line != "A" else "S"]}
    _own_generation(run, line, 4, vmt.PARENT_REV, own)  # the parent's pin on a generation this run wrote
    with pytest.raises(ValueError, match="unexpected git"):
        vk_checks.VkPhase(run, line, 5)
    _own_generation(run, line, 4, OWN_REV, inherited)  # the parent's lever-free settings past the fork
    with pytest.raises(ValueError, match="unexpected settings"):
        vk_checks.VkPhase(run, line, 5)
    _own_generation(run, line, 4, OWN_REV, other)  # another line's settings
    with pytest.raises(ValueError, match="unexpected settings"):
        vk_checks.VkPhase(run, line, 5)
    _own_generation(run, line, 4, OWN_REV, own)
    assert vk_checks.VkPhase(run, line, 5).parents["model"] == sha(run / line / "loop/gen_0004/train/model.pt")
    with pytest.raises(ValueError, match="outside registered generation range"):
        vk_checks.VkPhase(run, line, 3 + vk_checks.N + 1)


def test_start_record_must_carry_the_registered_levers(tmp_path):
    p = _parent(tmp_path)
    run = _vk_run(tmp_path, p)
    vk_checks.prepare(run)
    si = json.loads((run / "start.json").read_text())
    si["levers"]["S"] = si["levers"]["A"]
    (run / "start.json").unlink()
    write(run / "start.json", si)
    with pytest.raises(ValueError, match="unregistered levers"):
        vk_checks.VkPhase(run, "S", 4)


def _weighting(g: int) -> dict:
    return {"value_game_weighting": {
        "scheme": "sqrt", "exponent": 0.5, "value_rows": 1000, "games": 100, "realised_mean_weight": 1.00001,
        "realised_weight_range": [0.3, 2.1], "verification": {str(g - 1): {}, str(g): {}}}}


@pytest.mark.parametrize("line", ["M", "A", "U", "S"])
def test_the_generation_check_rejects_an_inert_lever(tmp_path, line):
    """Through the phase's own train check hook, the one both the child and the supervisor run."""
    p = _parent(tmp_path)
    run = _vk_run(tmp_path, p)
    vk_checks.prepare(run)
    phase = vk_checks.VkPhase(run, line, 4)
    good = {**_weighting(4), **_summary(line, g=4)}
    phase.check_train_extra(good)
    assert phase.lever == vk_checks.lever_live(line, good, (3, 4))
    inert = {**_weighting(4), **_summary("S" if line == "M" else "M", g=4)}  # the lever's records are not there
    with pytest.raises(ValueError, match=line):
        vk_checks.VkPhase(run, line, 4).check_train_extra(inert)
    with pytest.raises((ValueError, KeyError)):  # VLC's own check still runs
        vk_checks.VkPhase(run, line, 4).check_train_extra(_summary(line, g=4))


# ── Schedule, disk, budget, health ─────────────────────────────────────────


def test_plan_is_identity_then_twenty_four_interleaved_rounds():
    jobs = vk_control.plan(351)
    assert len(jobs) == 1 + 4 * 24
    assert jobs[0] == {"label": "I", "kind": "identity"}
    assert [j["label"] for j in jobs[1:10]] == ["M-352", "A-352", "U-352", "S-352", "M-353", "A-353", "U-353",
                                                "S-353", "M-354"]
    assert jobs[-1] == {"label": "S-375", "kind": "generation", "line": "S", "generation": 375}
    for i, line in enumerate(vk_checks.LINES):
        mine = [j for j in jobs[1:] if j["line"] == line]
        assert [j["generation"] for j in mine] == list(range(352, 376))
        assert all(jobs[1:].index(j) % 4 == i for j in mine)
    assert len({j["label"] for j in jobs}) == len(jobs)
    assert [j["label"] for j in vk_control.plan(447)[1:5]] == ["M-448", "A-448", "U-448", "S-448"]


def test_claim_disk_is_four_copies_and_ninety_six_generation_jobs():
    gib, mib = 2**30, 2**20
    lineage = 5 * gib
    need = vk_control.claim_bytes(351, lineage)
    assert need == 4 * lineage + gib + 96 * 640 * mib + 300 * mib + 10 * gib
    assert 91 * gib < need < 92 * gib
    assert vk_control.claim_bytes(351, 4 * gib) == need - 4 * gib
    gen, ident = vk_control.plan(351)[1], vk_control.plan(351)[0]
    assert vk_control.dispatch_need(gen, True, lineage) == 640 * mib
    assert vk_control.dispatch_need(gen, False, lineage) == 640 * mib + 4 * lineage + gib
    assert vk_control.dispatch_need(ident, False, lineage) == 300 * mib
    assert vk_control.BUDGET_S == 96 * 3600


def test_low_disk_pauses_against_the_next_job_only(monkeypatch, tmp_path, host):
    si = {"run": str(tmp_path), "bank": str(tmp_path), "stop_all": str(tmp_path / "STOP_ALL"),
          "pause": str(tmp_path / "PAUSE"), "deadline": 10**30}
    att = {"wall": 0, "mono": 0}
    monkeypatch.setattr(vk_control, "boundary", lambda *a, **k: None)
    gen = vk_control.JOB_BYTES["generation"]
    host["disk"] = 10 * 2**30 + gen
    assert vk_control.stop_reason(si, att, 0, gen) is None
    host["disk"] -= 1
    assert vk_control.stop_reason(si, att, 0, gen) == "disk"
    with pytest.raises(vk_control.Interrupted):  # a resumable pause (exit 75), never a terminal stop
        vk_control.halt("disk")
    host["disk"] = vk_control.CHILD_FLOOR
    assert vk_control.stop_reason(si, att) == "disk"  # while a child runs
    host["disk"] = 2**50
    host["mem_kib"] = vk_control.MEMORY_KIB - 1
    assert vk_control.stop_reason(si, att, 0, gen) == "memory"
    host["mem_kib"] = 2**40
    for line in vk_checks.LINES:  # a marker in any line's loop pauses the run
        marker = tmp_path / line / "loop/PAUSE"
        marker.parent.mkdir(parents=True)
        marker.write_text("")
        assert vk_control.stop_reason(si, att, 0, gen) == "marker"
        marker.unlink()
    assert vk_control.stop_reason(si, att, 0, gen) is None


def test_canonical_commands_and_permit_roster_name_the_vk_supervisor(tmp_path):
    argv = vk_control.canonical("resume", "/p.json", "ab", "cd")
    assert argv[1].endswith("scripts/vk_control.py")
    assert argv[-2:] == ["--start-sha256", "cd"]
    assert vk_control.PHASE.name == "rl_vk_phase.py"
    assert {"run", "bank", "revision", "native", "gpu_python", "vsc", "parent"} == vk_control.ROSTER
    tmp_path = tmp_path.resolve()
    bank, parent = tmp_path / "bank", tmp_path / "VM-20261219"
    parent.mkdir()
    bank.mkdir()
    assert vk_control.private_run(tmp_path / "VK-20261220", bank, parent)
    assert not vk_control.private_run(tmp_path / "VM-20261220", bank, parent)
    assert not vk_control.private_run(parent / "VK-20261220", bank, parent)
    assert not vk_control.private_run(bank / "VK-20261220", bank, parent)


def test_health_line_names_the_line_and_carries_collect_and_learn_seconds():
    row = {k: i for i, k in enumerate(vk_control.HEALTH)} | {"ns": 5, "other": 1, "line": "A"}
    out = vk_control.health(row, 3 * 2**30)
    assert set(out) == {*vk_control.HEALTH, "ns", "free_gib"}
    assert {"line", "collect_wall_s", "train_wall_s", "lever"} <= set(vk_control.HEALTH)
    assert out["line"] == "A"
    assert out["free_gib"] == 3.0


def test_elapsed_job_time_is_counted_per_line():
    def job(name, code, ns, recovered=None):
        return {"name": name, "code": code, "ns": ns, "recovered": recovered, "interrupted": None}

    jobs = [job("I_a00_0", 0, 7), job("M-352_a00_0", 0, 100), job("A-352_a00_0", 8, 3), job("A-352_a00_1", 0, 110),
            job("U-352_a00_0", -15, 40), job("U-352_a01_0", 0, 105), job("S-352_a01_0", None, 90, "mtime"),
            job("M-353_a01_0", 0, 101), job("S-353_a01_0", -15, 99, "child finished before the stop")]
    out = vk_checks.elapsed_by_line(jobs)
    assert out["M"] == {"job_ns": 201, "generations": 2, "lost_ns": 0}
    assert out["A"] == {"job_ns": 110, "generations": 1, "lost_ns": 0}  # the refusal is not work
    assert out["U"] == {"job_ns": 105, "generations": 1, "lost_ns": 40}  # the interrupted attempt is lost time
    assert out["S"] == {"job_ns": 189, "generations": 2, "lost_ns": 0}
    unknown = vk_checks.elapsed_by_line([*jobs, job("A-353_a01_0", None, None, "launch log mtime only")])
    assert unknown["A"]["job_ns"] is None
    assert unknown["A"]["generations"] == 2


# ── The interleaved walk: pause, resume with the right next line, per-line stop, recount ──

OK_LOG = "gpu_gate: rl_vk_phase: OK\nVK_ADMITTED\n"
REFUSED_LOG = ("gpu_gate: rl_vk_phase: REFUSED: busy\ngpu_gate: rl_vk_phase: refused to start GPU work now\n"
               "VK_GATE_REFUSED\n")


def _run_dir(tmp_path: Path) -> tuple[Path, dict]:
    run = tmp_path / "VK-20261219"
    for name in ("jobs", "identity", "attempts", "aside"):
        (run / name).mkdir(parents=True)
    si = {"run": str(run), "bank": str(tmp_path), "permit": "/p.json", "pin": "ab", "pid": 10, "wall": 0, "mono": 0,
          "boot": "b", "deadline": 10**6 * vk_control.NS, "gpu_python": "/py", "base": 351, "lineage_bytes": 0}
    write(run / "start.json", si)
    write(run / "prepared.json", {})
    write(run / "attempts/00.json", {"k": 0, "pid": 10, "wall": 0, "mono": 0, "boot": "b", "start": sha(run / "start.json"),
                                     "argv": vk_control.canonical("run", "/p.json", "ab"), "aside": []})
    return run, si


def test_replay_accepts_refusal_then_success_on_an_arms_job(tmp_path):
    run, si = _run_dir(tmp_path)
    s = vk_control.Run(si, False)
    spec = s.plan[2]
    assert spec["label"] == "A-352"
    assert s.argv(spec)[2:4] == [str(vk_control.PHASE), "generation"]
    assert s.argv(spec)[-4:] == ["--line", "A", "--generation", "352"]
    assert s.dest(spec) == run / "A/loop/gen_0352"
    ns = vk_control.NS
    for i, (begin, code, log) in enumerate(((1, 8, REFUSED_LOG), (31, 0, OK_LOG))):
        name = f"A-352_a00_{i}"
        (run / "jobs" / f"{name}.log").write_text(log)
        write(run / "jobs" / f"{name}.json", {
            "request": s.request(spec, 0), "wall": begin * ns, "begin": begin * ns, "end": (begin + 10) * ns,
            "done": (begin + 10) * ns, "code": code, "log": sha(run / "jobs" / f"{name}.log"), "interrupted": None,
            "attempt": 0})
    replay = vk_control.Run(si, False)
    assert replay.job(2) == 10 * ns
    assert [r["code"] for r in replay.trace] == [8, 0]
    assert vk_control.first_unsealed(run) == replay.plan[0]  # the identity job is still open
    # A log admitted under another tool's name is not this supervisor's child.
    (run / "jobs/A-352_a00_1.log").write_text("gpu_gate: rl_vm_phase: OK\nVM_ADMITTED\n")
    rec = json.loads((run / "jobs/A-352_a00_1.json").read_text())
    rec["log"] = sha(run / "jobs/A-352_a00_1.log")
    (run / "jobs/A-352_a00_1.json").unlink()
    write(run / "jobs/A-352_a00_1.json", rec)
    with pytest.raises(ValueError, match="no fresh admission"):
        vk_control.Run(si, False).job(2)


def test_resume_without_prepared_moves_all_four_forks(tmp_path):
    run, _ = _run_dir(tmp_path)
    (run / "prepared.json").unlink()
    for line in vk_checks.LINES[:3]:  # the copy was interrupted while writing U
        (run / line / "loop").mkdir(parents=True)
    (run / "prepared.pending").write_text("{}")
    assert set(vk_control.move_aside(run, 1)) == {"M", "A", "U", "prepared.pending"}


def _row(line: str, g: int, played_out: int = 100, wrong: int = 0) -> dict:
    return {"games": 3840, "rows": 68000, "resigned": 2400, "played_out": played_out, "wrong": wrong,
            "probe_kl": 0.01, "ema_nll": 0.6, "ema_ce": 1.9, "value_ratio": 0.5, "updates": 250,
            "collect_wall_s": 250.0, "train_wall_s": 60.0, "lever": {"line": line, "g": g}}


class _Walk:
    """The whole schedule on a reduced size (B = 1, N = 2) with simulated launches: no process starts, nothing is
    signalled; every supervisor check other than the generation audit and the fork runs."""

    def __init__(self, tmp_path: Path, interrupt: set[str], wrong: dict[str, int]):
        self.launched: list[str] = []
        self.interrupt = set(interrupt)
        self.games = lambda spec: f"games of generation {spec['generation']}\n"  # the same in every line
        bank = tmp_path / "bank"
        bank.mkdir()
        self.run = run = tmp_path / "VK-20261219"
        self.permit = permit = tmp_path / "permit.json"
        permit.write_text("{}")
        self.a = {"run": str(run), "bank": str(bank), "permit": str(permit), "pin": "ab", "gpu_python": "/py",
                  "base": 1, "lineage_bytes": 0, "stop_all": str(bank / "STOP_ALL"), "pause": str(bank / "PAUSE"),
                  "w_wdl": dict.fromkeys(vk_checks.LINES, 0.25), "levers": vk_checks.LEVERS,
                  "common": vk_checks.COMMON, "parent": {"run": "/parent"}}
        self.si = si = vk_control.start(self.a, os.getpid(), time.time_ns(), time.monotonic_ns(), vk_control.boot_id())
        for name in ("jobs", "identity", "attempts", "aside"):
            (run / name).mkdir(parents=True)
        write(run / "start.json", si)
        write(run / "prepared.json", {})
        (run / "supervisor.lock").write_text("")
        permit.with_suffix(".used").write_text("")
        self.start_hash = sha(run / "start.json")
        write(run / "attempts/00.json", {"k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"],
                                         "boot": si["boot"], "argv": vk_control.canonical("run", str(permit), "ab"),
                                         "start": self.start_hash, "aside": []})
        for line in vk_checks.LINES:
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
                target = self.dest(spec) / vk_control.completion_file(spec)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}")
                if spec["kind"] == "generation":
                    (self.dest(spec) / "collect").mkdir()
                    (self.dest(spec) / "collect/games.jsonl").write_text(walk.games(spec))
            time.sleep(0.001)
            return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(),
                    "done": time.time_ns(), "code": code, "log": sha(log), "interrupted": stop,
                    "attempt": request["attempt"]}

        self.patches = [
            patch.object(vk_control, "N", 2),
            patch.object(vk_control.Run, "launch", launch),
            patch.object(vk_control.Run, "prepared", lambda self: {"prepared": True}),
            patch.object(vk_control.tc, "source", lambda si: None),
            patch.object(vk_control.tc, "verify_actor", lambda *a: None),
            patch.object(vk_control, "identity_compare", lambda si: {"same": True, "differences": []}),
            patch.object(vk_checks, "check_generation",
                         lambda run, line, g: _row(line, g, wrong=wrong.get(line, 0))),
        ]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()

    def resume(self) -> int:
        argv = vk_control.canonical("resume", str(self.permit), "ab", self.start_hash)
        return vk_control.resume(self.a, self.start_hash, argv)


def test_pause_then_resume_continues_with_the_right_next_line(tmp_path, capsys):
    """A marker stops the run inside U's first generation. The resume replays that job and goes on with S, never
    back to M and never skipping a line; the run seals and verify recounts it."""
    with _Walk(tmp_path, {"U-2"}, {}) as w:
        assert vk_control.execute(w.si) == vk_control.EXIT_PAUSED
        assert w.launched == ["I", "M-2", "A-2", "U-2"]
        first = vk_control.first_unsealed(w.run)
        assert first is not None
        assert first["label"] == "U-2"
        assert w.resume() == 0
        assert w.launched == ["I", "M-2", "A-2", "U-2", "U-2", "S-2", "M-3", "A-3", "U-3", "S-3"]
        att = json.loads((w.run / "attempts/01.json").read_text())
        assert att["aside"] == ["U/loop/gen_0002"]  # only the interrupted job's partial output moved
        assert (w.run / "aside/01/U/loop/gen_0002/collect").is_dir()
        assert (w.run / "A/loop/gen_0002/phase.json").exists()
        end = sha(w.run / "end.json")
        out = vk_control.recount(w.a, end)
    health = [json.loads(x[7:]) for x in capsys.readouterr().out.splitlines() if x.startswith("health ")]
    # The first attempt validated M and A; the resume's walk validates them again, then goes on.
    assert [(h["line"], h["generation"]) for h in health] == [
        ("M", 2), ("A", 2),
        ("M", 2), ("A", 2), ("U", 2), ("S", 2), ("M", 3), ("A", 3), ("U", 3), ("S", 3)]
    assert all(h["collect_wall_s"] == 250.0 and h["train_wall_s"] == 60.0 and h["lever"]["line"] == h["line"]
               for h in health)
    assert set(out["continue_from"]) == set(vk_checks.LINES)
    for line in vk_checks.LINES:
        entry = out["continue_from"][line]
        assert entry["generation"] == 3
        assert entry["seal"] == sha(w.run / line / "loop/gen_0003/phase.json")
        assert entry["settings"] == {"trunk_grad_probe": True, **REGISTERED[line]}
        assert out["elapsed"][line]["generations"] == 2
        assert out["elapsed"][line]["job_s"] > 0
        assert [r["generation"] for r in out["health"][line]] == [2, 3]
    assert out["elapsed"]["U"]["lost_s"] > 0  # the interrupted attempt, counted apart
    assert out["elapsed"]["M"]["lost_s"] == 0
    assert out["stopped_lines"] == {}
    assert out["attempts"] == 2
    first = out["first_generation_games"]
    assert (first["generation"], first["equal"], set(first["sha256"])) == (2, True, set(vk_checks.LINES))
    # A line whose first collect differs is reported, not hidden: the reading is per line.
    (w.run / "S/loop/gen_0002/collect/games.jsonl").write_text("other games\n")
    differs = vk_control.first_generation_games(w.run, w.si)
    assert differs["equal"] is False
    assert differs["sha256"]["S"] != differs["sha256"]["M"] == first["sha256"]["M"]


def test_an_arms_false_resignation_stop_ends_that_arm_only(tmp_path):
    """VLC's rule: an arm's stop skips its later generations and the other lines go on to the end seal."""
    with _Walk(tmp_path, set(), {"S": 60}) as w:
        assert vk_control.execute(w.si) == 0
        assert w.launched == ["I", "M-2", "A-2", "U-2", "S-2", "M-3", "A-3", "U-3"]
        assert vk_control.stopped_lines(w.run) == {"S": 2}
        out = vk_control.recount(w.a, sha(w.run / "end.json"))
    assert out["stopped_lines"] == {"S": 2}
    assert set(out["continue_from"]) == {"M", "A", "U"}
    assert out["elapsed"]["S"]["generations"] == 1
    assert not (w.run / "S/loop/gen_0003").exists()


def test_the_controls_false_resignation_stop_is_terminal(tmp_path):
    with _Walk(tmp_path, set(), {"M": 60}) as w:
        assert vk_control.execute(w.si) == vk_control.EXIT_STOPPED
        assert w.launched == ["I", "M-2"]
        assert "false resignation" in json.loads((w.run / "stopped.json").read_text())["reason"]
        assert not (w.run / "end.json").exists()


def test_a_generation_that_fails_the_lever_check_stops_the_run(tmp_path):
    """Rejected like any other invalid generation: terminal, and no later line is dispatched."""
    def check(_run, line, g):
        if line == "A":
            raise ValueError("A: the policy_soft head did not move")
        return _row(line, g)

    with _Walk(tmp_path, set(), {}) as w, patch.object(vk_checks, "check_generation", check):
        assert vk_control.execute(w.si) == vk_control.EXIT_STOPPED
        assert w.launched == ["I", "M-2", "A-2"]
        assert "did not move" in json.loads((w.run / "stopped.json").read_text())["reason"]


# ── The launch log is final when it is hashed (a real child, tests/late_writer.py) ──


def test_stopped_launch_records_the_final_log_and_replays(tmp_path, monkeypatch):
    """The supervisor's own stop path on a real child whose helper ignores SIGTERM and writes late (#2040)."""
    run, si = _run_dir(tmp_path)
    argv = late_writer.argv(tmp_path, "stop")
    monkeypatch.setattr(vk_control.Run, "argv", lambda self, spec: argv)
    monkeypatch.setattr(vk_control, "stop_reason", lambda *a, **kw: "marker" if late_writer.up(tmp_path) else None)
    s = vk_control.Run(si, True)
    spec = s.plan[4]
    assert spec["label"] == "S-352"
    path, log = run / "jobs/S-352_a00_0.json", run / "jobs/S-352_a00_0.log"
    rec = s.launch(s.request(spec, 0), log, 0, 0)
    write(path, rec)
    assert (rec["code"], rec["interrupted"]) == (-15, "marker")
    assert late_writer.settled(log) == late_writer.FINAL_LOG
    assert rec["log"] == sha(log)
    assert s.accept(spec, path, rec, 0, {}) is False  # resumable: the replay accepts its own record
