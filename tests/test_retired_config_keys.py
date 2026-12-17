"""Retired training-config keys load with a WARNING and are dropped, never refused.

``config_keys.RETIRED_CONFIG_KEYS`` lists keys that used to be in the yaml
schema and reached no production consumer at any value
(``replay_sf_gap_priority_signed``, the three corpses of the removed 1-sim
vs-Stockfish gate, and the two FPU knobs of the retired selfplay PUCT search).
They replaced the old "dead key" class, which tolerated one inert value and made
the trial REFUSE to start on any other. A key that cannot do anything has
nothing to refuse; what is left is telling the operator the line can go.

Every entry point that can see one drops it with a warning naming the key and
the value:

* the yaml loader (``flatten_run_config_defaults``) -- at launch, and on every
  live reload, because the reloader parses the yaml through the same function;
* the trial's own config gateway (``_reload_yaml_into_config``), which also
  sees the config Ray restores from ``experiment_state`` on ``--resume``, where
  an older launch saved these keys.

What must NOT change: a genuinely unknown key is still class (a) -- fatal at
launch, the whole reload rejected mid-run.
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest
import yaml

from chess_anti_engine.config_keys import (
    RETIRED_CONFIG_KEYS,
    reset_retired_config_key_warnings,
)
from chess_anti_engine.tune.trainable_config_ops import (
    _reload_yaml_into_config,
    reset_yaml_reload_key_tracking,
    restart_required_config_keys,
    seed_yaml_reload_baseline,
)
from chess_anti_engine.tune.trial_config import TrialConfig
from chess_anti_engine.utils.config_yaml import (
    _FLAT_ALLOWLIST,
    flatten_run_config_defaults,
    load_yaml_file,
)

_REPO = Path(__file__).resolve().parents[1]
_LOGGER = "chess_anti_engine.config_keys"

# Spelled out, not derived from the table: a parametrize over the table would
# go vacuous the moment an entry is dropped from it. The section is where the
# key lived in the shipped configs; the first value is the one those configs
# carried (the old "inert" value), the second is any other value (the old
# refusal).
_RETIRED = {
    "replay_sf_gap_priority_signed": ("tune", False, True),
    "gate_threshold": ("tune", 0.50, 0.55),
    "gate_interval": ("tune", 1, 5),
    "gate_mcts_sims": ("tune", 1, 32),
    "fpu_reduction": ("selfplay", 1.2, 0.7),
    "fpu_at_root": ("selfplay", 1.0, 0.0),
}
_CASES = [
    (key, section, value)
    for key, (section, inert, live) in _RETIRED.items()
    for value in (inert, live)
]


@pytest.fixture(autouse=True)
def _fresh_warning_state():
    """Each test is a fresh process as far as the once-per-key memory goes."""
    reset_retired_config_key_warnings()
    reset_yaml_reload_key_tracking()
    yield
    reset_retired_config_key_warnings()
    reset_yaml_reload_key_tracking()


def _retired_warnings(caplog, key: str) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING
        and r.name == _LOGGER
        and r.getMessage().startswith(f"retired config key {key}=")
    ]


def _write(path: Path, doc: dict) -> str:
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return str(path)


def test_the_table_is_the_six_keys_and_each_says_why() -> None:
    assert set(RETIRED_CONFIG_KEYS) == set(_RETIRED)
    for key, reason in RETIRED_CONFIG_KEYS.items():
        assert reason.strip(), key


def test_a_retired_key_is_no_setting_anywhere() -> None:
    """Out of the schema, out of TrialConfig, out of every reload class."""
    fields = {f.name for f in dataclasses.fields(TrialConfig)}
    for key in _RETIRED:
        assert key not in _FLAT_ALLOWLIST, key
        assert key not in fields, key
        assert key not in restart_required_config_keys(), key


def test_run_py_no_longer_injects_them_as_argparse_defaults() -> None:
    """run.py forwards every argparse dest into the trial config. A flag left
    behind would re-add the key to EVERY launch, and every trial would warn."""
    src = (_REPO / "chess_anti_engine" / "run.py").read_text(encoding="utf-8")
    for key in _RETIRED:
        assert f'"--{key.replace("_", "-")}"' not in src, key


@pytest.mark.parametrize(("key", "section", "value"), _CASES)
def test_launch_yaml_loads_warns_and_drops(tmp_path, caplog, key, section, value) -> None:
    path = _write(tmp_path / "launch.yaml", {section: {key: value}, "seed": 7})

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        flat = flatten_run_config_defaults(load_yaml_file(path), source=path)

    assert key not in flat
    assert flat["seed"] == 7
    hits = _retired_warnings(caplog, key)
    assert len(hits) == 1, caplog.text
    assert repr(value) in hits[0]
    assert path in hits[0]
    assert "NO EFFECT" in hits[0]
    assert "Delete it from the yaml" in hits[0]


@pytest.mark.parametrize("key", sorted(_RETIRED))
def test_a_retired_key_at_the_yaml_root_is_dropped_too(tmp_path, caplog, key) -> None:
    path = _write(tmp_path / "root.yaml", {key: _RETIRED[key][2]})
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        flat = flatten_run_config_defaults(load_yaml_file(path), source=path)
    assert key not in flat
    assert len(_retired_warnings(caplog, key)) == 1, caplog.text


def test_the_loader_does_not_mutate_the_callers_document() -> None:
    raw = {"tune": {"gate_interval": 5}, "selfplay": {"fpu_reduction": 0.7}}
    flatten_run_config_defaults(raw)
    assert raw == {"tune": {"gate_interval": 5}, "selfplay": {"fpu_reduction": 0.7}}


@pytest.mark.parametrize(("key", "section", "value"), _CASES)
def test_live_reload_applies_the_other_edits_and_warns_once(
    tmp_path, caplog, key, section, value,
) -> None:
    """A retired line must not cost the operator the rest of the save.

    Under the old schema a non-inert value was declined for that key only;
    under a missing schema entry it would have rejected the WHOLE reload
    (class (a)). Neither: the other edit lands, the retired key never enters
    the trial config, and the warning is said once, not every iteration.
    """
    path = _write(tmp_path / "live.yaml", {
        section: {key: value},
        "tune": {**({key: value} if section == "tune" else {}),
                 "replay_sf_gap_priority_weight": 3.0},
    })
    config: dict = {"replay_sf_gap_priority_weight": 0.0}

    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, path, live_reload=True)

    assert config["replay_sf_gap_priority_weight"] == 3.0, caplog.text
    assert key not in config
    assert not [r for r in caplog.records if r.getMessage().startswith("YAML reload failed")]
    assert len(_retired_warnings(caplog, key)) == 1, caplog.text

    # The next iteration re-reads the same yaml: no second warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, path, live_reload=True)
    assert _retired_warnings(caplog, key) == [], caplog.text
    assert key not in config


@pytest.mark.parametrize(("key", "value"), [(k, v) for k, _s, v in _CASES])
def test_a_resumed_trial_config_carrying_one_loads_warns_and_drops(
    tmp_path, caplog, key, value,
) -> None:
    """The resume path: Ray hands the trial the config an OLDER launch saved
    in experiment_state, retired keys included (run.py used to inject them as
    argparse defaults), patched with a yaml that no longer names them. Before
    this change a non-inert saved value made the resumed trial refuse to start
    even after the line was deleted from the yaml."""
    path = _write(tmp_path / "resume.yaml", {"tune": {"replay_sf_gap_priority_weight": 0.0}})
    saved: dict = {key: value, "seed": 3}

    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(saved, path)  # the startup call in train_trial

    assert key not in saved
    hits = _retired_warnings(caplog, key)
    assert len(hits) == 1, caplog.text
    assert "saved config" in hits[0]
    assert repr(value) in hits[0]
    tc = TrialConfig.from_dict(saved)
    assert not hasattr(tc, key)
    assert tc.seed == 3

    # The delete-observable's restart leg compares against the yaml key set the
    # checkpoint banked, which still names the key. The trial no longer carries
    # it, so there is nothing "STILL RUNNING" to report.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        seed_yaml_reload_baseline(yaml_path=path, keys={key}, config=saved)
    assert "STILL RUNNING" not in caplog.text, caplog.text


def test_the_saved_config_is_cleaned_even_without_a_yaml(caplog) -> None:
    saved: dict = {"gate_interval": 5}
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(saved, None)
    assert saved == {}
    assert len(_retired_warnings(caplog, "gate_interval")) == 1, caplog.text


def test_the_historical_snapshot_still_loads() -> None:
    """configs/snapshots/ is history and is deliberately left as it was."""
    path = _REPO / "configs" / "snapshots" / "live_20260904.yaml"
    flat = flatten_run_config_defaults(load_yaml_file(str(path)), source=str(path))
    assert not set(flat) & set(_RETIRED)


def test_no_checked_in_launch_config_carries_a_retired_key() -> None:
    paths = sorted((_REPO / "configs").glob("*.yaml"))
    assert paths, "no configs found; the glob is wrong and this test is vacuous"
    offenders = []
    for path in paths:
        doc = load_yaml_file(str(path))
        keys = set(doc)
        for value in doc.values():
            if isinstance(value, dict):
                keys |= set(value)
        offenders += [f"{path.name}:{k}" for k in sorted(keys & set(_RETIRED))]
    assert not offenders, offenders


# ---------------------------------------------------------------------------
# What must NOT change: an unknown key is still class (a)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("doc", [
    {"selfplay": {"fpu_reductionn": 1.2}},
    {"tune": {"gate_thresholds": 0.5}},
    {"definitely_not_a_key": 1},
])
def test_an_unknown_key_is_still_refused_at_launch(tmp_path, doc) -> None:
    path = _write(tmp_path / "bad.yaml", doc)
    with pytest.raises(ValueError, match="Unknown"):
        flatten_run_config_defaults(load_yaml_file(path), source=path)


def test_an_unknown_key_still_rejects_the_whole_live_reload(tmp_path, caplog) -> None:
    """A retired key beside a typo does not soften the typo: the reload is
    rejected and the other edit in the save does not land."""
    path = _write(tmp_path / "live.yaml", {
        "tune": {"gate_interval": 5, "replay_sf_gap_priority_weight": 3.0,
                 "replay_sf_gap_priority_weightt": 1.0},
    })
    config: dict = {"replay_sf_gap_priority_weight": 0.0}
    with caplog.at_level(logging.WARNING):
        _reload_yaml_into_config(config, path, live_reload=True)
    assert config == {"replay_sf_gap_priority_weight": 0.0}
    assert any(r.getMessage().startswith("YAML reload failed") for r in caplog.records), caplog.text
