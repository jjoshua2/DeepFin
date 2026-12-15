"""A phase resumed from a snapshot seals the same mirror-rule evidence as the uninterrupted phase.

The seal's ``config.realised.mirror_rule`` and ``summary.mirror.served_batches_by_rule`` are read off the batches the
sampler served. Before the snapshot carried that record, a resume from the LAST update served no batch and sealed
``mirror_rule: []``, and a resume from an interior snapshot counted only the batches served after it. Covered through
the whole ``simple_rl_loop`` (tiny real collect on the production encoding, mirror_prob 0.5), with the window
unpacked and packed on the resume (``--pack-window-rows`` trains through the same snapshot code):

- resumes from the final and from an interior snapshot seal the uninterrupted phase's manifest;
- a snapshot written by code that did not record the served rules is refused (never treated as "none served") and
  kept;
- a snapshot whose recorded rules disagree with the configured rule, or do not cover its served batches, is refused.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.simple_rl import learn as learn_mod
from scripts import simple_rl_loop
from tests.simple_rl_helpers import legacy_snapshot_record
from tests.test_simple_rl_packed_rows_e2e import _production
from tests.test_simple_rl_resume import Killed
from tests.test_simple_rl_snapshots_arms import _same, _train, _weights
from tests.test_simple_rl_snapshots_arms import _argv as _base_argv

# Clocks, and what is about the attempt rather than the phase (which snapshot it resumed, how it held the window).
_ATTEMPT = {"wall_seconds", "updates_per_second", "resumed_from_snapshot", "window_packed", "window_train_bytes"}


def _argv(run_dir: Path, openings: Path, model_config: Path, *extra: str) -> list[str]:
    return _base_argv(run_dir, openings, model_config, "--mirror-prob", "0.5", *extra)


@pytest.fixture
def straight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, int]:
    """(openings, model config, run, updates) of one uninterrupted phase without snapshots (it sizes the plan)."""
    openings, model_config = _production(tmp_path, monkeypatch)
    run = tmp_path / "straight"
    assert simple_rl_loop.main(_argv(run, openings, model_config)) == 0
    updates = int(json.loads((_train(run) / "metrics.json").read_text())["summary"]["updates"])
    assert updates >= 4  # an interior snapshot with at least two batches before it, and one after
    return openings, model_config, run, updates


def _manifest(run: Path) -> dict[str, Any]:
    return json.loads((_train(run) / "manifest.json").read_text())


def _killed_after(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, straight: tuple[Path, Path, Path, int],
                  name: str, kill_at: int) -> tuple[list[str], Path]:
    """A run with snapshots at the midpoint and the last update, killed right after writing ``step_<kill_at>``."""
    openings, model_config, _run, updates = straight
    argv = _argv(tmp_path / name, openings, model_config, "--snapshot-updates", f"{updates // 2},{updates}")
    real = learn_mod.write_snapshot

    def die(**kw: Any) -> Any:
        rec = real(**kw)
        if kw["update"] == kill_at:
            raise Killed
        return rec

    monkeypatch.setattr(learn_mod, "write_snapshot", die)
    with pytest.raises(Killed):
        simple_rl_loop.main(argv)
    monkeypatch.setattr(learn_mod, "write_snapshot", real)
    assert not (_train(tmp_path / name) / "manifest.json").exists()
    return argv, _train(tmp_path / name) / learn_mod.SNAPSHOTS / f"step_{kill_at}"


@pytest.mark.parametrize(("at", "pack"), [("midpoint", False), ("final", False), ("final", True)],
                         ids=["midpoint", "final", "final_packed"])
def test_a_resumed_phase_seals_the_uninterrupted_mirror_evidence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, straight: tuple[Path, Path, Path, int],
        at: str, pack: bool) -> None:
    openings, model_config, _run, updates = straight
    whole = tmp_path / "whole"
    assert simple_rl_loop.main(_argv(whole, openings, model_config,
                                     "--snapshot-updates", f"{updates // 2},{updates}")) == 0
    kill_at = updates if at == "final" else updates // 2
    argv, _snap = _killed_after(tmp_path, monkeypatch, straight, "killed", kill_at)
    assert simple_rl_loop.main([*argv, *(["--pack-window-rows"] if pack else [])]) == 0

    want, got = _manifest(whole), _manifest(tmp_path / "killed")
    assert got["summary"]["resumed_from_snapshot"] == kill_at
    assert got["summary"]["window_packed"] is pack
    batches = int(want["summary"]["rows_per_optimizer_step"]["steps"])   # accum_steps 1: one batch per step
    assert want["config"]["realised"]["mirror_rule"] == "no_castling_rights"
    assert want["summary"]["mirror"]["served_batches_by_rule"] == {"no_castling_rights": batches}
    assert want["summary"]["mirror"]["castling_rights_rows"] > 0   # the rule had rows to keep unmirrored
    assert got["config"]["realised"]["mirror_rule"] == want["config"]["realised"]["mirror_rule"]
    assert got["summary"]["mirror"]["served_batches_by_rule"] == want["summary"]["mirror"]["served_batches_by_rule"]
    # ... and otherwise the uninterrupted phase's seal, as the other snapshot-resume tests require.
    assert got["config"]["realised"] == want["config"]["realised"]
    assert got["summary"]["mirror"] == want["summary"]["mirror"]
    assert ({k: v for k, v in got["summary"].items() if k not in _ATTEMPT}
            == {k: v for k, v in want["summary"].items() if k not in _ATTEMPT})
    assert _same(_weights(_train(tmp_path / "killed") / "model.pt"), _weights(_train(whole) / "model.pt"))
    assert ((_train(tmp_path / "killed") / "presented.npz").read_bytes()
            == (_train(whole) / "presented.npz").read_bytes())


def _files(snap: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(snap.iterdir())}


def test_a_snapshot_without_the_served_rules_is_refused_and_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, straight: tuple[Path, Path, Path, int]) -> None:
    """Old code's snapshot: no record is not "no rule served". Refused like any snapshot missing state, not deleted."""
    updates = straight[3]
    argv, snap = _killed_after(tmp_path, monkeypatch, straight, "old", updates // 2)
    legacy_snapshot_record(snap)
    state = torch.load(str(snap / learn_mod.RESUME_STATE), map_location="cpu", weights_only=False)
    assert state["served_rules"] == ["no_castling_rights"] * int(state["cursor"])   # what this code writes
    del state["served_rules"]
    torch.save(state, str(snap / learn_mod.RESUME_STATE))
    before = _files(snap)
    with pytest.raises(RuntimeError, match=r"did not record the mirror rule its served batches carried"):
        simple_rl_loop.main(argv)
    assert _files(snap) == before
    assert not (_train(tmp_path / "old") / "manifest.json").exists()


@pytest.mark.parametrize("damage", ["other_rule", "mixed", "short"])
def test_a_snapshot_whose_served_rules_disagree_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, straight: tuple[Path, Path, Path, int], damage: str) -> None:
    updates = straight[3]
    argv, snap = _killed_after(tmp_path, monkeypatch, straight, damage, updates // 2)
    legacy_snapshot_record(snap)
    state = torch.load(str(snap / learn_mod.RESUME_STATE), map_location="cpu", weights_only=False)
    n = int(state["cursor"])
    assert n >= 2
    state["served_rules"] = {"other_rule": ["all"] * n,
                             "mixed": ["no_castling_rights"] * (n - 1) + ["all"],
                             "short": ["no_castling_rights"] * (n - 1)}[damage]
    torch.save(state, str(snap / learn_mod.RESUME_STATE))
    before = _files(snap)
    match = r"records the mirror rule of \d+ served batches" if damage == "short" else (
        r"mirror rule: snapshot step_\d+'s served batches carried .*'all'.*refusing to resume")
    with pytest.raises(RuntimeError, match=match):
        simple_rl_loop.main(argv)
    assert _files(snap) == before
    assert not (_train(tmp_path / damage) / "manifest.json").exists()
