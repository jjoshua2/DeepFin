"""Both readers of a net's settings take over every ``ModelConfig`` field.

``model_config_from_manifest_dict`` and ``model_config_from_flat_config`` list the fields by hand. A field that one of
them forgets would fall back to its default without a word, and another net would be built.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from chess_anti_engine.encoding.features import EXTRA_FEATURES_V1, EXTRA_FEATURES_V2_THREATS
from chess_anti_engine.encoding.lc0 import LC0_HISTORY_ROOT
from chess_anti_engine.model import (
    ModelConfig,
    model_config_from_flat_config,
    model_config_from_manifest_dict,
)

FIELDS = tuple(field.name for field in dataclasses.fields(ModelConfig))
# Every net has the compact policy width, whatever a file says.
FIXED = {"policy_encoding"}
READERS: dict[str, tuple[Callable[[dict], ModelConfig], dict[str, str]]] = {
    "manifest": (model_config_from_manifest_dict, {"use_gradient_checkpointing": "gradient_checkpointing"}),
    "checkpoint": (model_config_from_manifest_dict, {}),
    "flat": (model_config_from_flat_config,
             {"kind": "model", "use_gradient_checkpointing": "gradient_checkpointing"}),
}


def _another_value(name: str, base: ModelConfig) -> Any:
    old = getattr(base, name)
    by_name: dict[str, Any] = {
        "embed_dim_by_layer": (64,) * base.num_layers,
        "ffn_mult_by_layer": (3.0,) * base.num_layers,
        "aux_policy_head_dim": 64,
        "phase_piece_thresholds": (9, 21),
        "input_history_encoding": LC0_HISTORY_ROOT,
        "input_extra_features": EXTRA_FEATURES_V1 if old != EXTRA_FEATURES_V1 else EXTRA_FEATURES_V2_THREATS,
    }
    if name in by_name:
        return by_name[name]
    if isinstance(old, bool):
        return not old
    if isinstance(old, (int, float)):
        return old + 1
    if isinstance(old, str):
        return "another"
    raise AssertionError(f"ModelConfig.{name} is new: give this test another value for it")


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("name", [name for name in FIELDS if name not in FIXED])
def test_the_reader_takes_over_the_field(reader: str, name: str) -> None:
    read, renamed = READERS[reader]
    base = read({})
    value = _another_value(name, base)
    assert value != getattr(base, name)
    # The whole config is compared: the value lands in its own field and in no other.
    assert read({renamed.get(name, name): value}) == dataclasses.replace(base, **{name: value})


@pytest.mark.parametrize("reader", READERS)
def test_the_policy_width_is_fixed(reader: str) -> None:
    read, _ = READERS[reader]
    assert read({"policy_encoding": "another"}) == read({})
