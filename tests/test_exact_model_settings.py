"""Every reader that takes only a net of exactly its own settings takes each kind of net that ``Trainer.save`` writes.

``model.checkpoint_arch`` is that form. ``dataclasses.asdict`` with the ordinary version number is the same for an ordinary net only: one with
tied passes or trunk parts was refused against its own checkpoint.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chess_anti_engine.model import ModelConfig, build_model, checkpoint_arch, with_trunk_parts
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from chess_anti_engine.utils import sha256_file
from scripts import core_finite_collect, core_finite_learner, core_generation_holdout_score
from scripts import core_selfplay_union_policy_anchor_stored_row_once_proof as anchored_proof
from scripts import core_selfplay_union_stored_row_once_proof as plain_proof
from scripts.bootstrap_checkpoint_resume import resume_bootstrap
from tests.test_bootstrap_checkpoint_resume import donor
from tests.test_core_finite_learner import contract
from tests.test_fresh_rl_handoff import _fixture, _load
from tests.test_tied_passes import _base, _tied
from tests.test_trunk_parts import B7, E6, MIXED, MIXED_RAW

ROOT = replace(_base(), smolgen_mode=ModelConfig.smolgen_mode, use_smolgen=False, phase_smolgen=False, use_deepnorm=False,
               input_history_encoding="lc0_root_legacy_meta", history_rep_fix=True)
NETS = {"ordinary": ROOT, "tied": _tied(), "B7": with_trunk_parts(ROOT, B7), "E6": with_trunk_parts(ROOT, E6),
        "mixed": with_trunk_parts(ROOT, MIXED), "mixed+raw": with_trunk_parts(ROOT, MIXED_RAW)}
OTHER = {"ordinary": replace(ROOT, history_rep_fix=False), "tied": _tied(2), "B7": NETS["mixed"], "E6": NETS["B7"], "mixed": NETS["mixed+raw"],
         "mixed+raw": NETS["mixed"]}       # nets of the same kind, or without one of the parts
each_net = pytest.mark.parametrize("kind", NETS)


@each_net
def test_the_strict_donor(tmp_path: Path, kind: str) -> None:
    config, payload, trainer = _fixture(tmp_path, NETS[kind])
    _load(config, trainer)
    assert trainer.fresh_rl_donor_provenance is not None
    assert trainer.fresh_rl_donor_provenance["architecture"] == checkpoint_arch(NETS[kind])
    assert all(torch.equal(v, payload["model"][k]) for k, v in trainer.model.state_dict().items())
    trainer._model_config = OTHER[kind]
    with pytest.raises(ValueError, match="recipient architecture/encoding differs"):
        _load(config, trainer)


@each_net
def test_the_strict_resume(tmp_path: Path, kind: str) -> None:
    trainer, path, _ = donor(tmp_path, NETS[kind])
    assert resume_bootstrap(trainer, path, sha256_file(path), 9, 102)["step_start"] == 9
    trainer._model_config = OTHER[kind]
    with pytest.raises(ValueError, match="identical checkpoint architecture metadata"):
        resume_bootstrap(trainer, path, sha256_file(path), 9, 102)


@pytest.mark.parametrize("version", [19, 20, 21, 23])
def test_an_extension_is_resumed_under_its_own_version_only(tmp_path: Path, version: int) -> None:
    trainer, path, state = donor(tmp_path, NETS["B7"])
    assert state["arch"]["_schema_version"] == 22
    state["arch"]["_schema_version"] = version
    torch.save(state, path)
    with pytest.raises(ValueError, match="supported checkpoint architecture schema"):
        resume_bootstrap(trainer, path, sha256_file(path), 9, 102)


def test_an_ordinary_net_is_resumed_from_an_older_version_too(tmp_path: Path) -> None:
    trainer, path, state = donor(tmp_path)
    state["arch"]["_schema_version"] = 19
    torch.save(state, path)
    assert resume_bootstrap(trainer, path, sha256_file(path), 9, 102)["step_start"] == 9


def _refused_when_changed(read: Any, arch: dict[str, Any], match: str) -> None:
    """A missing setting would be filled in with its default, a foreign version belongs to other code."""
    read(arch)
    for change in ({k: v for k, v in arch.items() if k != "use_nla"}, {**arch, "_schema_version": 19}):
        with pytest.raises((ValueError, RuntimeError), match=match):
            read(change)


@each_net
def test_the_core_learner(tmp_path: Path, kind: str) -> None:
    c, _ = contract(tmp_path)

    def read(arch: dict[str, Any]) -> None:
        trainer = core_finite_learner.make_trainer({**c, "architecture": arch}, tmp_path / "log")
        assert trainer._model_config == NETS[kind]
        trainer.writer.close()

    _refused_when_changed(read, checkpoint_arch(NETS[kind]), "defaulted or dropped|unsupported architecture schema")


@each_net
def test_the_core_collect(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str) -> None:
    from chess_anti_engine.selfplay import config as config_mod
    from chess_anti_engine.selfplay import opening as opening_mod
    from chess_anti_engine.utils import syzygy_config

    # Its other conditions are not looked at here: every settings group says what they ask for.
    game = {"policy_row_retention": "all_eligible", "selfplay_fraction": 1, "record_fast_ply_value": False, "syzygy_outcome_mode": "rule50_match_v1",
            "syzygy_rescore_policy": True, "syzygy_path": "tb", "policy_encoding": "lc0_1858", "history_rep_fix": True,
            "input_history_encoding": NETS[kind].input_history_encoding, "input_extra_features": NETS[kind].input_extra_features}
    starts = tmp_path / "starts.txt"
    starts.write_text("")
    given = {"GameConfig": game, "SearchConfig": {"mcts_type": "gumbel", "simulations": 64, "fast_simulations": 64, "playout_cap_fraction": 1},
             "DiffFocusConfig": {"enabled": False}, "TemperatureConfig": {}, "OpponentConfig": {}}
    for name, values in given.items():
        monkeypatch.setattr(config_mod, name, lambda values=values, **_k: SimpleNamespace(**values))
    monkeypatch.setattr(opening_mod, "OpeningConfig", lambda **_k: SimpleNamespace(
        opening_fen_list_path=str(starts), opening_fen_dole_per_iter=1, opening_book_path=None, opening_book_path_2=None, opening_fen_sf_refute_frac=0))
    monkeypatch.setattr(core_finite_collect, "asdict", vars)
    monkeypatch.setattr(syzygy_config, "validate_selfplay_syzygy", lambda _c: None)

    def read(arch: dict[str, Any]) -> None:
        core_finite_collect.build_configs({
            "configs": {k: {} for k in ("game", "search", "temp", "opening", "opponent", "diff_focus")}, "tablebase": {"path": "tb"},
            "actor": {"architecture": arch}, "starts": {"path": str(starts)}, "seed": 1}, [])

    _refused_when_changed(read, checkpoint_arch(NETS[kind]), "defaulted or dropped|require checkpoint arch schema")


@each_net
def test_the_core_holdout_score(tmp_path: Path, kind: str) -> None:
    net = build_model(NETS[kind])

    def read(arch: dict[str, Any]) -> None:
        path = tmp_path / f"net{len(list(tmp_path.iterdir()))}.pt"
        torch.save({"model": net.state_dict(), "arch": arch, "step": 3}, path)
        path.chmod(0o444)
        core_generation_holdout_score.load_model({
            "checkpoint": {"path": str(path), "sha256": sha256_file(path)}, "architecture": arch, "step": 3, "tag": None,
            "model_state_sha256": core_finite_collect.state_sha256(net.state_dict())}, device="cpu")

    _refused_when_changed(read, checkpoint_arch(NETS[kind]), "default/drop fields|require checkpoint arch schema")


@each_net
def test_both_union_proofs(tmp_path: Path, kind: str) -> None:
    trainer = build_trainer(NETS[kind], TrainSettings(device="cpu"), log_dir=tmp_path)
    try:
        arch = checkpoint_arch(NETS[kind])
        facts = plain_proof.model_facts(trainer, torch, arch)
        assert facts["architecture"] == arch
        assert anchored_proof.actual_model_facts(trainer.model, torch, arch)["actual_model_configuration"] == facts["actual_model_configuration"]
        assert anchored_proof.state_snapshot(SimpleNamespace(**{**vars(trainer), **{k: getattr(trainer, k) for k in (
            "zclip_state_dict", "grad_clip_mode", "frozen_policy_anchor_state", "_optimizer_param_names")}}))["arch"] == arch
        wrong = copy.deepcopy(arch)
        wrong["ffn_mult"] = 9.0
        with pytest.raises(ValueError, match="architecture differs"):
            plain_proof.model_facts(trainer, torch, wrong)
        with pytest.raises(ValueError, match="Transformer configuration differs"):
            anchored_proof.actual_model_facts(trainer.model, torch, wrong)
    finally:
        trainer.writer.close()
