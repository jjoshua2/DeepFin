"""A boolean yaml key must hold a YAML boolean.

The trial and the distributed runtime read many keys with a bare
``bool(config.get(key))``. A quoted ``"false"`` (or ``"no"``, or ``0.0`` typed
as a string) is truthy there, so it would silently turn a data- or
topology-affecting feature ON. ``flatten_run_config_defaults`` refuses any
non-boolean value for a key in ``_RUN_BOOLEAN_KEYS``:

* at launch, the run refuses to start (fatal, like an unknown key);
* on a mid-run reload, the WHOLE reload is rejected and the previous config
  stays in force (``_reload_yaml_into_config`` catches the ValueError and logs
  ``YAML reload failed``); the trial keeps running.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from chess_anti_engine.tune.trainable_config_ops import _reload_yaml_into_config
from chess_anti_engine.utils.config_yaml import (
    _FLAT_ALLOWLIST,
    _RUN_BOOLEAN_KEYS,
    flatten_run_config_defaults,
    load_yaml_file,
)

_REPO = Path(__file__).resolve().parents[1]

# Spelled out, not derived: these were read with bare bool() and accepted any
# value until this change. A parametrize over the module set would go vacuous
# the moment a key is dropped from it.
_ADDED = (
    "bootstrap_reinit_volatility_heads", "distributed_async_test_eval",
    "distributed_inference_use_compile", "distributed_pause_selfplay_during_training",
    "distributed_prefetch_shards", "gumbel_root_full_width",
    "gumbel_target_untempered_prior", "rebuild_sf_targets", "replay_upgrade_v1_planes",
    "require_worker_lease", "selfplay_resume_inflight_games",
    "sf_refute_full_node_moves", "sf_refute_record_opp_rows", "sf_wdl_use_cp_logistic",
    "syzygy_adjudicate", "syzygy_in_search", "syzygy_rescore_policy",
    "use_adjusted_wdl_target", "worker_self_register",
    # Outside tune/: train/trainer.py builds TrainerConfig from the trial config.
    "rebuild_categorical_target", "sf_policy_sparse_ce",
)

_BARE_BOOL_READ = (
    re.compile(r'bool\(\s*[\w.]+?\.get\(\s*["\']([a-z_0-9]+)["\']'),
    re.compile(r'bool\(\s*[\w.]+?\[\s*["\']([a-z_0-9]+)["\']\s*\]'),
)


def _scanned_files() -> list[Path]:
    """Every module that could read the flattened trial config.

    The trial config dict travels through tune/, train/, selfplay/, replay/,
    the distributed runtime and run.py, and scripts re-read it; rather than
    guess which modules hold it, scan ALL of them and scope by KEY: a bare
    ``bool()`` read of any flattened trial-config key (``_FLAT_ALLOWLIST``).
    """
    return [
        *sorted((_REPO / "chess_anti_engine").rglob("*.py")),
        *sorted((_REPO / "scripts").rglob("*.py")),
    ]


def _bare_bool_reads() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _scanned_files():
        src = path.read_text(encoding="utf-8")
        for pattern in _BARE_BOOL_READ:
            for key in pattern.findall(src):
                found.setdefault(key, set()).add(str(path.relative_to(_REPO)))
    return found


def test_the_scan_covers_every_trial_config_reader() -> None:
    names = {str(p.relative_to(_REPO)) for p in _scanned_files()}
    for module in (
        "chess_anti_engine/run.py", "chess_anti_engine/train/trainer.py",
        "chess_anti_engine/tune/trainable.py",
    ):
        assert module in names
    for package in ("train", "selfplay", "replay", "tune"):
        assert any(n.startswith(f"chess_anti_engine/{package}/") for n in names), package
    reads = _bare_bool_reads()
    # The two reads the first scan (tune/ + run.py only) missed.
    assert "chess_anti_engine/train/trainer.py" in reads["rebuild_categorical_target"]
    assert "chess_anti_engine/train/trainer.py" in reads["sf_policy_sparse_ce"]


def test_every_bare_bool_read_of_a_yaml_key_is_type_checked() -> None:
    reads = _bare_bool_reads()
    assert "syzygy_adjudicate" in reads, "the scan itself found nothing"
    unchecked = {
        key: sorted(files) for key, files in reads.items()
        if key in _FLAT_ALLOWLIST and key not in _RUN_BOOLEAN_KEYS
    }
    assert not unchecked, (
        f"yaml keys read with bare bool() but not in _RUN_BOOLEAN_KEYS: {unchecked}"
    )


@pytest.mark.parametrize("key", _ADDED)
@pytest.mark.parametrize("value", ["false", "no", "true", 0, 1])
def test_a_non_boolean_value_is_refused_at_load(key: str, value: object) -> None:
    assert key in _FLAT_ALLOWLIST
    with pytest.raises(ValueError, match=key):
        flatten_run_config_defaults({key: value})


@pytest.mark.parametrize("key", _ADDED)
@pytest.mark.parametrize("value", [True, False])
def test_a_real_boolean_is_accepted(key: str, value: bool) -> None:
    # The two companions other loader checks demand when these flags are on.
    companions = {
        "gumbel_target_untempered_prior": {"temperature": 0.0, "temperature_endgame": 0.0},
        "worker_self_register": {"worker_self_register_max_accounts": 10},
    }.get(key, {}) if value else {}
    assert flatten_run_config_defaults({key: value, **companions})[key] is value


@pytest.mark.parametrize("name", ["pbt2_small.yaml", "default.yaml"])
def test_the_checked_in_configs_are_not_newly_refused(name: str) -> None:
    flatten_run_config_defaults(load_yaml_file(str(_REPO / "configs" / name)))


def test_a_mid_run_reload_with_a_quoted_false_keeps_the_old_config(tmp_path: Path) -> None:
    path = tmp_path / "live.yaml"
    path.write_text(yaml.safe_dump({"selfplay": {"syzygy_adjudicate": True}}), encoding="utf-8")
    config: dict = {"syzygy_adjudicate": True, "sf_nodes": 5000}
    _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config["syzygy_adjudicate"] is True

    path.write_text(
        yaml.safe_dump({"stockfish": {"nodes": 9000}, "selfplay": {"syzygy_adjudicate": "false"}}),
        encoding="utf-8",
    )
    _reload_yaml_into_config(config, str(path), live_reload=True)
    assert config["syzygy_adjudicate"] is True  # not the truthy string
    assert config["sf_nodes"] == 5000  # the whole reload was rejected, not one key
