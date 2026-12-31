"""The old loop refuses a missing start file and swapped regret limits, and obeys a raised floor.

A start file that was named but missing gave one printed line and a run from random
weights. Swapped regret limits loaded, and the regret then sat above its own ceiling.
A raised floor (or lowered ceiling) did nothing while the win rate was on target.
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from chess_anti_engine.stockfish.pid import DifficultyPID, pid_from_config
from chess_anti_engine.tune.trainable_config_ops import _reload_yaml_into_config
from chess_anti_engine.tune.trainable_init import _maybe_load_bootstrap
from chess_anti_engine.tune.trainable_phases import _run_pid_and_eval
from chess_anti_engine.tune.trial_config import (
    DifficultyState,
    RestoreResult,
    SelfplayResult,
    TrialConfig,
)
from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults

LO, HI = "sf_pid_wdl_regret_min", "sf_pid_wdl_regret_max"
PID_LOG = "chess_anti_engine.stockfish.pid"


# ---------------------------------------------------------------- the start file
def _trainer() -> SimpleNamespace:
    calls: list[str] = []
    return SimpleNamespace(
        model=torch.nn.Linear(3, 2), calls=calls,
        reset_optimizer_reference_weights=lambda: calls.append("reference"),
        _init_swa=lambda: calls.append("swa"),
    )


def _start(
    trainer: SimpleNamespace, named: str | None, *, ckpt: object = None, salvaged: bool = False,
) -> None:
    _maybe_load_bootstrap(
        tc=TrialConfig(bootstrap_checkpoint=named), trainer=trainer, device="cpu",
        ckpt=ckpt, restore=RestoreResult(seed_warmstart_used=salvaged),
    )


def _weights(trainer: SimpleNamespace) -> list[torch.Tensor]:
    return [p.detach().clone() for p in trainer.model.parameters()]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("named", ["gone.pt", "a_folder"])
def test_a_fresh_start_refuses_a_named_file_that_is_missing(tmp_path: Path, named: str) -> None:
    (tmp_path / "a_folder").mkdir()
    trainer = _trainer()
    with pytest.raises(RuntimeError, match="Refusing to train from random weights") as info:
        _start(trainer, str(tmp_path / named))
    assert str(tmp_path / named) in str(info.value)
    assert trainer.calls == []


def test_the_refusal_says_where_a_relative_path_was_looked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError) as info:
        _start(_trainer(), "nets/start.pt")
    assert str(tmp_path / "nets" / "start.pt") in str(info.value)


@pytest.mark.parametrize("named", [None, ""])
def test_a_fresh_start_without_a_start_file_keeps_its_random_weights(named: str | None) -> None:
    trainer = _trainer()
    before = _weights(trainer)
    _start(trainer, named)
    assert _same(_weights(trainer), before)
    assert trainer.calls == []


@pytest.mark.parametrize("how", [{"ckpt": object()}, {"salvaged": True}], ids=["resume", "salvage"])
def test_a_resume_or_a_salvage_start_does_not_need_the_start_file(
    tmp_path: Path, how: dict[str, Any],
) -> None:
    trainer = _trainer()
    before = _weights(trainer)
    _start(trainer, str(tmp_path / "gone.pt"), **how)
    assert _same(_weights(trainer), before)


def test_a_start_file_that_is_there_is_loaded(tmp_path: Path) -> None:
    donor = torch.nn.Linear(3, 2)
    torch.save({"model": donor.state_dict()}, tmp_path / "start.pt")
    trainer = _trainer()
    _start(trainer, str(tmp_path / "start.pt"))
    assert _same(_weights(trainer), [p.detach() for p in donor.parameters()])
    assert trainer.calls == ["reference", "swa"]


# ---------------------------------------------------------------- swapped limits
BAD_LIMITS: list[dict[str, Any]] = [
    {LO: 0.6, HI: 0.05},
    {LO: "0.6", HI: "0.05"},
    {LO: 1.5},  # above the ceiling an absent key gets, 1.0
    {HI: 0.005},  # below the floor an absent key gets, 0.01
    {LO: float("nan"), HI: 0.7},
    {LO: 0.01, HI: float("inf")},
    {LO: True, HI: 1.0},
    {LO: "low", HI: 0.7},
]


@pytest.mark.parametrize("limits", BAD_LIMITS, ids=str)
def test_the_loader_and_the_build_refuse_bad_limits(limits: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=LO):
        flatten_run_config_defaults({"stockfish": limits})
    with pytest.raises(ValueError, match=LO):
        pid_from_config({"sf_pid_wdl_regret_start": 0.2, **limits})


@pytest.mark.parametrize(("limits", "expected"), [
    ({LO: 0.0075, HI: 0.7}, (0.0075, 0.7)),
    ({LO: "7.5e-3", HI: 1}, (0.0075, 1.0)),
    ({LO: 0.05, HI: 0.05}, (0.05, 0.05)),  # equal limits pin the regret
    ({}, (0.01, 1.0)),
], ids=str)
def test_good_limits_load_as_before(
    limits: dict[str, Any], expected: tuple[float, float],
) -> None:
    flat = flatten_run_config_defaults({"stockfish": {"sf_pid_wdl_regret_start": 0.2, **limits}})
    assert {k: flat[k] for k in limits} == limits
    pid = pid_from_config(flat)
    assert (pid.wdl_regret_min, pid.wdl_regret_max) == expected
    assert (pid.regret_lever.min_value, pid.regret_lever.max_value) == expected
    assert pid.wdl_regret == min(max(0.2, expected[0]), expected[1])


def test_swapped_limits_in_a_live_edit_reject_the_whole_reload(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    doc: dict[str, Any] = {"stockfish": {LO: 0.01, HI: 0.7, "sf_pid_target_winrate": 0.5}}
    path = tmp_path / "cfg.yaml"
    config = dict(flatten_run_config_defaults(doc))
    before = dict(config)
    doc["stockfish"].update({LO: 0.6, HI: 0.05, "sf_pid_target_winrate": 0.9})
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config == before
    assert any("YAML reload failed" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- live limits
def _pid(regret: float = 0.01, **more: Any) -> DifficultyPID:
    return pid_from_config({
        "sf_nodes": 5000, "sf_pid_min_nodes": 1000, "sf_pid_target_winrate": 0.5,
        "sf_pid_wdl_regret_start": regret, LO: 0.01, HI: 0.7, **more,
    })


@pytest.mark.parametrize(("start", "edit", "after"), [
    (0.01, {LO: 0.03}, 0.03),
    (0.5, {HI: 0.2}, 0.2),
    (0.1, {LO: 0.03, HI: 0.2}, 0.1),
], ids=["raised-floor", "lowered-ceiling", "inside"])
def test_new_limits_move_the_regret_while_the_win_rate_is_on_target(
    start: float, edit: dict[str, float], after: float, caplog: pytest.LogCaptureFixture,
) -> None:
    pid = _pid(start)
    with caplog.at_level(logging.WARNING, logger=PID_LOG):
        for _ in range(3):  # one change, then twice the same limits
            pid.refresh_live_params({LO: 0.01, HI: 0.7, **edit})
            update = pid.observe(wins=50, draws=0, losses=50, force=True)
            assert update.regret_diag is not None
            assert update.regret_diag.reason == "deadband"
            assert pid.wdl_regret == after
    lines = [r for r in caplog.records if "PID regret limits [" in r.getMessage()]
    assert len(lines) == 1
    assert f"regret {start:g} -> {after:g}" in lines[0].getMessage()
    assert lines[0].levelno == logging.WARNING


def test_unchanged_limits_change_and_log_nothing(caplog: pytest.LogCaptureFixture) -> None:
    pid = _pid(0.123456789)
    state = pid.state_dict()
    with caplog.at_level(logging.WARNING, logger=PID_LOG):
        pid.refresh_live_params({LO: 0.01, HI: 0.7})
        pid.refresh_live_params({})
    assert pid.state_dict() == state
    assert not caplog.records


def test_a_regret_that_is_not_steered_keeps_its_value() -> None:
    """A start below 0 switches the regret lever off; new limits do not move it."""
    pid = _pid(-1.0)
    before = pid.wdl_regret
    pid.refresh_live_params({LO: 0.03})
    assert pid.wdl_regret == before
    assert (pid.regret_lever.min_value, pid.regret_lever.max_value) == (0.03, 0.7)


@pytest.mark.parametrize("edit", [
    {LO: 0.6, HI: 0.05}, {LO: 0.9}, {HI: float("nan")}, {HI: None},
], ids=str)
def test_bad_limits_by_another_route_keep_the_previous_ones(
    edit: dict[str, Any], caplog: pytest.LogCaptureFixture,
) -> None:
    """The loop calls the refresh without the loader's check in reach: it must not raise."""
    pid = _pid(0.1)
    with caplog.at_level(logging.WARNING, logger=PID_LOG):
        pid.refresh_live_params({"sf_pid_target_winrate": 0.55, **edit})
    assert (pid.wdl_regret_min, pid.wdl_regret_max, pid.wdl_regret) == (0.01, 0.7, 0.1)
    assert (pid.regret_lever.min_value, pid.regret_lever.max_value) == (0.01, 0.7)
    assert pid.target == 0.55
    assert any("PID regret limits NOT changed" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("games", [0, 50], ids=["no-game-against-stockfish", "on-target"])
def test_a_raised_floor_reaches_the_next_iteration(games: int) -> None:
    """The loop's own step, up to the difficulty that the next iteration plays at."""
    config = {"device": "cpu", LO: 0.03, HI: 0.7, "sf_pid_target_winrate": 0.5}
    tc = TrialConfig.from_dict(config)
    pid = _pid(0.01)
    result = _run_pid_and_eval(
        tc=tc, config=config, pid=pid, sf=None,
        sp_result=SelfplayResult(
            total_w=games, total_d=0, total_l=games,
            matching_games=max(1, 2 * games), total_selfplay_games=1,
        ),
        opp_strength_ema=0.0, opp_ema_alpha=0.1,
        ds=DifficultyState(sf_nodes=pid.nodes, wdl_regret=0.01),
    )
    assert result.wdl_regret_next == 0.03
    assert DifficultyState.from_pid(pid, None, tc).wdl_regret == 0.03
