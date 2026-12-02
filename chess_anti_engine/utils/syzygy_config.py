"""Selfplay TB contract validation, without importing native/model code."""
from __future__ import annotations

from collections.abc import Mapping


#: Default ``syzygy_outcome_mode`` (``chess_anti_engine.tablebase.OUTCOME_RULE50``;
#: not imported, this module stays free of native code).
DEFAULT_SYZYGY_OUTCOME_MODE = "rule50_v1"
SYZYGY_OUTCOME_MODES = ("rule50_v1", "theoretical_wdl", "rule50_match_v1")


def syzygy_outcome_mode(value: object) -> str:
    if not isinstance(value, str) or value not in SYZYGY_OUTCOME_MODES:
        raise ValueError(
            "syzygy_outcome_mode must be one of " + ", ".join(SYZYGY_OUTCOME_MODES)
        )
    return value


# Kept literal here (not imported from tablebase) so this module stays free of
# native imports; tests pin it equal to tablebase.RESCORE_MODES.
SYZYGY_RESCORE_MODES = ("last_wdl", "rule_aware")


def syzygy_rescore_mode_value(value: object) -> str:
    if not isinstance(value, str) or value not in SYZYGY_RESCORE_MODES:
        raise ValueError(f"syzygy_rescore_mode must be one of {list(SYZYGY_RESCORE_MODES)}, got {value!r}")
    return value


def syzygy_rescore_path_value(value: object) -> str | None:
    """``syzygy_rescore_path``: None (meaning ``syzygy_path``) or a non-blank string."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"syzygy_rescore_path must be a non-empty string or null, got {value!r}")
    return value


def validate_rescore_options(config: Mapping[str, object], *, outcome_mode: str) -> None:
    """Refuse a rescore setting that would be accepted and then ignored.

    * ``syzygy_rescore_path`` is read only by ``rule_aware``; with ``last_wdl``
      it would be dropped silently.
    * ``rule_aware`` with no table path at all (neither ``syzygy_rescore_path``
      nor ``syzygy_path``) never runs.
    * The strict route (``rule50_match_v1``) never rewrites a game's result
      from an earlier position, so ``rule_aware`` would be ignored there.
    """
    rescore_mode = syzygy_rescore_mode_value(config.get("syzygy_rescore_mode", "last_wdl"))
    rescore_path = syzygy_rescore_path_value(config.get("syzygy_rescore_path"))
    if rescore_mode != "rule_aware":
        if rescore_path is not None:
            raise ValueError(
                "syzygy_rescore_path is read only by syzygy_rescore_mode=rule_aware; "
                f"it would be ignored under {rescore_mode!r}"
            )
        return
    if outcome_mode == "rule50_match_v1":
        raise ValueError("rule50_match_v1 does not rescore results; syzygy_rescore_mode must stay last_wdl")
    syzygy_path = config.get("syzygy_path")
    if rescore_path is None and not (isinstance(syzygy_path, str) and syzygy_path.strip()):
        raise ValueError("syzygy_rescore_mode=rule_aware needs syzygy_rescore_path or syzygy_path")


def validate_selfplay_syzygy(config: Mapping[str, object]) -> None:
    """Validate effective strict options; legacy settings retain their behavior."""
    mode = syzygy_outcome_mode(config.get("syzygy_outcome_mode", DEFAULT_SYZYGY_OUTCOME_MODE))
    validate_rescore_options(config, outcome_mode=mode)
    if mode != "rule50_match_v1":
        return
    path = config.get("syzygy_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("rule50_match_v1 requires syzygy_path")
    sf_path = config.get("stockfish_syzygy_path") or path
    if sf_path != path:
        raise ValueError("rule50_match_v1 requires the same full Stockfish/Syzygy path")
    for key in ("syzygy_adjudicate", "syzygy_in_search"):
        if config.get(key, False) is not True:
            raise ValueError(f"rule50_match_v1 requires {key}=true")
    if config.get("syzygy_adjudicate_fraction", 1.0) != 1.0:
        raise ValueError("rule50_match_v1 requires syzygy_adjudicate_fraction=1")
    if type(config.get("syzygy_rescore_policy", False)) is not bool:
        raise ValueError("syzygy_rescore_policy must be a bool")
    if isinstance(config.get("syzygy_adjudicate_fraction"), bool):
        raise ValueError("syzygy_adjudicate_fraction must be numeric, not a bool")



def refuse_strict_worker_session(config: Mapping[str, object]) -> None:
    """The initial strict producer is finite play_batch, without disk resume."""
    validate_selfplay_syzygy(config)
    if config.get("syzygy_outcome_mode", DEFAULT_SYZYGY_OUTCOME_MODE) == "rule50_match_v1":
        raise ValueError(
            "rule50_match_v1 supports finite play_batch only; continuous/resumed "
            "Tune/Worker sessions cannot preserve the strict outcome witness"
        )
