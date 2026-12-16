from __future__ import annotations

import logging
from collections.abc import MutableMapping
from typing import Any

_log = logging.getLogger(__name__)


# Runtime-mutable trainer attributes sourced from config each iteration.
# Shared by YAML allowlisting, live trainer sync, and salvage-donor overlay.
TRAINER_WEIGHT_KEYS: tuple[str, ...] = (
    "w_policy",
    "w_soft",
    "w_future",
    "w_sf_own",
    "w_sf_own_regret",
  # SF-approved-move probability floor. The WEIGHT only: the four
  # `sf_policy_floor_*` SHAPE keys are deliberately NOT here. This list is the
  # every-iteration live-push AND the salvage-donor overlay, and it pushes by
  # `setattr(trainer, key, float(...))` -- which the shape keys cannot ride,
  # because they are folded into one resolved, validated object at construction.
  # They are classified restart-required instead (`_STARTUP_ONLY_TRIAL_KEYS`),
  # so a live edit warns rather than no-ops.
    "w_sf_policy_floor",
  # ⚑ The fabricated-tail gate keys (`sf_own_regret_listed_mass_min`,
  # `sf_own_regret_unlisted_scale`) are deliberately NOT here. Same criterion as
  # the `sf_policy_floor_*` shape keys immediately above, reached from the other
  # direction: they are not loss WEIGHTS, they select WHICH ROWS the term applies
  # to, i.e. they re-interpret rows already in the replay window -- the same
  # reason `policy_target_temp` is excluded. Being in this tuple would make them
  # every-iteration live-pushable AND part of the salvage-donor overlay, so a
  # mid-run edit would silently re-shape the term's population under a
  # half-finished readout window, and the arm's readout is a day-plus paired
  # arena. They live in the startup-only group in `utils/config_yaml.py`, which
  # warns on a mid-run edit instead.
  # SF-shape conditional KL. The WEIGHT only, same split as the floor above:
  # `sf_shape_temp_cp` is folded into a resolved, validated object at Trainer
  # construction and is classified restart-required instead. Being HERE is what
  # puts the term under the holdout ruler -- `eval_ruler.active_loss_terms`
  # hashes the set of non-zero weights read off this tuple, so flipping
  # `w_sf_shape` off 0.0 moves the ruler id and hands the best-model record over
  # instead of freezing it against an objective that gained a term.
    "w_sf_shape",
    "w_wdl",
    "w_sf_move",
    "w_sf_eval",
    "w_categorical",
    "w_volatility",
    "w_sf_volatility",
    "w_moves_left",
    "sf_wdl_frac",
    "search_wdl_frac",
    "sf_wdl_conf_power",
    "sf_wdl_draw_scale",
    "sf_wdl_temperature",
    "sf_search_dampen_sf_low",
    "sf_search_dampen_sf_high",
    "soft_policy_min_tv",
)


# ---------------------------------------------------------------------------
# Retired training-config keys.
#
# Keys that USED to be in the yaml schema and reached no production consumer at
# any value. They are no longer settings: the yaml loader
# (``utils.config_yaml.flatten_run_config_defaults``, at launch and on every
# live reload) and the trial's own config gateway
# (``tune.trainable_config_ops._reload_yaml_into_config``, which also sees a
# config restored from Ray's ``experiment_state`` on resume) DROP them with a
# WARNING naming the key and its value. They never refuse: an old yaml, a saved
# trial config or a historical snapshot that still carries one keeps loading.
#
# This replaces the earlier "dead key" class (an inert value tolerated, any
# other value refused at restart). A retired key cannot make anything happen,
# so there is nothing left to refuse; what is left to do is tell the operator
# the line can go.
#
# Scope: these are the TRAINING-YAML / trial-config keys only. The same words
# are still live elsewhere under their own names: ``fpu_reduction`` /
# ``fpu_at_root`` are UCI/match/arena search options (``mcts/``, ``uci/``,
# ``selfplay/match.py``, the arena scripts), and
# ``replay_sf_gap_priority_signed`` is an override the OFFLINE replay rigs
# (``scripts/retarget_retrain.py``, ``scripts/holdout_policy_screen.py``) read
# off their own flat config. Neither is touched by this table.
#
# Keys map to one line saying why the key has no effect.
RETIRED_CONFIG_KEYS: dict[str, str] = {
    "replay_sf_gap_priority_signed": (
        "the training replay buffer never received it; only the offline replay "
        "rigs read it, and the gap-priority family was killed by experiment #104"
    ),
    "gate_threshold": "win-rate line of the removed 1-sim vs-Stockfish gate",
    "gate_interval": (
        "interval of the removed 1-sim vs-Stockfish gate; the anchored gate "
        "judges every iteration"
    ),
    "gate_mcts_sims": "search width of the removed 1-sim vs-Stockfish gate",
    "fpu_reduction": (
        "its only training reader was the selfplay/arena PUCT search, retired "
        "2026-11-14; the UCI engine has its own --fpu-reduction option"
    ),
    "fpu_at_root": (
        "its only training reader was the selfplay/arena PUCT search, retired "
        "2026-11-14"
    ),
}

# (source, key, repr(value)) triples already warned about in this process. The
# live reload runs every iteration and the trial's config gateway runs on every
# reload, so without this a yaml that keeps a retired line would repeat the same
# warning each iteration. A changed value, or another source, warns again.
_WARNED_RETIRED: set[tuple[str, str, str]] = set()


def reset_retired_config_key_warnings() -> None:
    """Forget which retired keys were reported (tests; a fresh process starts empty)."""
    _WARNED_RETIRED.clear()


def drop_retired_config_keys(config: MutableMapping[str, Any], *, source: str) -> list[str]:
    """Remove every retired key from *config* in place, warning once per source, key and value.

    Returns the keys removed, sorted. The warning names the key, its value and
    *source*, and says the setting has no effect and can be deleted. Never
    raises: a retired key is not an error.
    """
    dropped = sorted(k for k in config if k in RETIRED_CONFIG_KEYS)
    for key in dropped:
        value = config.pop(key)
        marker = (source, key, repr(value))
        if marker in _WARNED_RETIRED:
            continue
        _WARNED_RETIRED.add(marker)
        _log.warning(
            "retired config key %s=%r in %s has NO EFFECT and was ignored (%s). "
            "Delete it from the yaml if it is still there.",
            key, value, source, RETIRED_CONFIG_KEYS[key],
        )
    return dropped


_FLAG_TRUE = frozenset({"1", "1.0", "true", "yes", "on"})
_FLAG_FALSE = frozenset({"0", "0.0", "false", "no", "off"})


def offline_flag(key: str, value: object) -> bool:
    """Read an offline rig's boolean knob, refusing anything that is not one.

    For knobs such as ``replay_sf_gap_priority_signed`` that the offline rigs
    take on their command line. A native bool, 0/1 (int or float, as an
    override parser may turn ``=1`` into ``1.0``) or a true/false word is read;
    any other value raises ``SystemExit`` instead of quietly reading as off.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _FLAG_TRUE:
            return True
        if low in _FLAG_FALSE:
            return False
    raise SystemExit(f"{key}={value!r} is not a boolean (use true/false or 1/0)")
