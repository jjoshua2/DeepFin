"""Selfplay TB contract validation, without importing native/model code."""
from __future__ import annotations

import logging
from collections.abc import Mapping

log = logging.getLogger(__name__)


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
    """Refuse a rescore setting that cannot run as configured.

    * ``syzygy_rescore_mode`` / ``syzygy_rescore_path`` of the wrong type or value.
    * ``rule_aware`` with no table path at all (neither ``syzygy_rescore_path``
      nor ``syzygy_path``): it would never run.
    * ``rule_aware`` on the strict route (``rule50_match_v1``), which never
      rewrites a game's result from an earlier position.

    A ``syzygy_rescore_path`` under a mode other than ``rule_aware`` is NOT
    refused here, because a trial's own config can hold one legitimately: the
    yaml overlay is add/update-only, so deleting the path line while reverting
    to ``last_wdl`` leaves the old path in the running (and the resumed) trial
    config. Refusing it here would kill the trial on that revert (class (b)) and
    block ``--resume``. :func:`effective_rescore_path` makes it inert; the yaml
    text that WRITES both is refused by :func:`refuse_unread_rescore_path`.
    """
    rescore_mode = syzygy_rescore_mode_value(config.get("syzygy_rescore_mode", "last_wdl"))
    rescore_path = syzygy_rescore_path_value(config.get("syzygy_rescore_path"))
    if rescore_mode != "rule_aware":
        return
    if outcome_mode == "rule50_match_v1":
        raise ValueError("rule50_match_v1 does not rescore results; syzygy_rescore_mode must stay last_wdl")
    syzygy_path = config.get("syzygy_path")
    if rescore_path is None and not (isinstance(syzygy_path, str) and syzygy_path.strip()):
        raise ValueError(
            "syzygy_rescore_mode=rule_aware needs syzygy_rescore_path or syzygy_path. To turn rule_aware "
            "off, write syzygy_rescore_mode: last_wdl: a deleted line keeps its old value in a running "
            "or resumed trial's config")


def refuse_unread_rescore_path(config: Mapping[str, object]) -> None:
    """Refuse a config that WRITES ``syzygy_rescore_path`` without ``rule_aware``.

    Only ``rule_aware`` reads the path, so as written it would be silently
    ignored. For configs built whole -- the yaml text (the loader, class (a))
    and a ``GameConfig`` -- never for a trial's accumulated config, where a
    deleted line survives (:func:`effective_rescore_path`). To turn the mode
    off, write ``syzygy_rescore_mode: last_wdl`` and DELETE the path line.
    """
    rescore_mode = syzygy_rescore_mode_value(config.get("syzygy_rescore_mode", "last_wdl"))
    if rescore_mode != "rule_aware" and syzygy_rescore_path_value(config.get("syzygy_rescore_path")) is not None:
        raise ValueError(
            "syzygy_rescore_path is read only by syzygy_rescore_mode=rule_aware; "
            f"it would be ignored under {rescore_mode!r}. To turn rule_aware off, "
            "set syzygy_rescore_mode: last_wdl and delete the syzygy_rescore_path line"
        )


_WARNED_INERT_RESCORE_PATHS: set[tuple[str, str]] = set()


def effective_rescore_path(config: Mapping[str, object]) -> str | None:
    """The ``syzygy_rescore_path`` a consumer acts on: the path under ``rule_aware``, else None.

    A path under another mode is left over from an earlier ``rule_aware``
    setting (a deleted yaml line keeps its value in the trial config, live and
    across ``--resume``). It is dropped with a WARNING, once per value per
    process, instead of being refused, so the revert to ``last_wdl`` works. It
    stays in the trial config and comes back into force if ``rule_aware`` is
    enabled again without writing a new path.
    """
    rescore_mode = syzygy_rescore_mode_value(config.get("syzygy_rescore_mode", "last_wdl"))
    rescore_path = syzygy_rescore_path_value(config.get("syzygy_rescore_path"))
    if rescore_path is None or rescore_mode == "rule_aware":
        return rescore_path
    if (rescore_mode, rescore_path) not in _WARNED_INERT_RESCORE_PATHS:
        _WARNED_INERT_RESCORE_PATHS.add((rescore_mode, rescore_path))
        log.warning(
            "syzygy_rescore_path=%r is inert under syzygy_rescore_mode=%r and is ignored "
            "(left over from an earlier rule_aware setting: deleting the yaml line does "
            "not remove it from the trial config, and it applies again if rule_aware is "
            "re-enabled without a new path)",
            rescore_path, rescore_mode,
        )
    return None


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
