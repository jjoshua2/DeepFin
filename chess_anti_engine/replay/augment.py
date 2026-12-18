from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from chess_anti_engine.encoding.lc0 import uses_lc0_root_history
from chess_anti_engine.moves.encode import (
    COMPACT_MIRROR_POLICY_MAP,
    COMPACT_POLICY_SIZE,
    MIRROR_POLICY_MAP,
    POLICY_SIZE,
    mirror_policy,
    mirror_policy_index,
)

from .buffer import ReplaySample
from .shard import (
    LEGAL_MASK_FIELDS,
    POLICY_DENSE_VALUE_FIELDS,
    POLICY_INDEX_FIELDS,
    POLICY_SPACE_FIELDS,
)

# Fields whose rows live in POLICY_SIZE move space and must be remapped under
# the mirror permutation. Includes all policy-like targets, dense per-action
# value vectors (e.g. sf_p0_regret), and legal masks.
_MIRROR_POLICY_FIELDS = (*POLICY_SPACE_FIELDS, *POLICY_DENSE_VALUE_FIELDS, *LEGAL_MASK_FIELDS)
_LEGACY_CASTLING_SWAP_PAIRS = ((96, 97), (98, 99))
_LC0_ROOT_CASTLING_SWAP_PAIRS = ((104, 105), (106, 107))


def _castling_swap_pairs(input_history_encoding: str | None) -> tuple[tuple[int, int], ...]:
    return _LC0_ROOT_CASTLING_SWAP_PAIRS if uses_lc0_root_history(input_history_encoding) else _LEGACY_CASTLING_SWAP_PAIRS


# Which rows the left-right mirror may flip. ``all`` is the legacy rule (every
# row is eligible; byte-identical to the code before the rule existed).
# ``no_castling_rights`` keeps every row that has any castling right for either
# side unmirrored: its file flip puts the king on d1/d8 while the castling
# planes still claim rights, a position that cannot occur in chess.
MIRROR_RULE_ALL = "all"
MIRROR_RULE_NO_CASTLING_RIGHTS = "no_castling_rights"
MIRROR_RULES: tuple[str, ...] = (MIRROR_RULE_ALL, MIRROR_RULE_NO_CASTLING_RIGHTS)


# Batch metadata key ("_" keys ride through the samplers and are never collated)
# that carries the rule to the Trainer's batch path. simple_rl's samplers set it
# on every batch they serve, so the rule reaches `maybe_mirror_batch_arrays`
# without a Trainer field: the Trainer's host-batch frames are hashed into the
# holdout ruler id (`Trainer.eval_ruler_id_for`), and a production ruler
# handover for a simple_rl-only setting would be a production side effect. A
# batch without the key is mirrored under the legacy rule.
MIRROR_RULE_ARRAY_KEY = "_mirror_rule"


def validate_mirror_rule(rule: str) -> str:
    if rule not in MIRROR_RULES:
        raise ValueError(f"mirror_rule must be one of {MIRROR_RULES}, got {rule!r}")
    return rule


def batch_mirror_rule(arrs: Mapping[str, Any], rule: str | None = None) -> str:
    """The rule for one batch: ``rule`` if given, else the batch's own key, else ``all``.
    Refuses a batch whose key contradicts an explicitly passed rule."""
    stored = arrs.get(MIRROR_RULE_ARRAY_KEY)
    stored_rule = None if stored is None else validate_mirror_rule(str(np.asarray(stored).item()))
    if rule is None:
        return MIRROR_RULE_ALL if stored_rule is None else stored_rule
    validate_mirror_rule(rule)
    if stored_rule is None and rule != MIRROR_RULE_ALL:
        # Under a non-legacy rule the batch must say so itself (with_mirror_rule / the simple_rl samplers):
        # an untagged batch reaching the Trainer is mirrored under the legacy rule, so refuse it here.
        raise ValueError(f"batch carries no {MIRROR_RULE_ARRAY_KEY} tag but mirror rule {rule!r} was requested")
    if stored_rule is not None and stored_rule != rule:
        raise ValueError(f"batch carries mirror rule {stored_rule!r} but {rule!r} was requested")
    return rule


def castling_rights_rows(x: np.ndarray, *, input_history_encoding: str | None = None) -> np.ndarray:
    """(N,) bool: the row has any castling right for either side.

    Read off the encoded input itself -- the four constant castling planes the
    mirror swaps (96..99 for the legacy/v2_threats layout, 104..107 for LC0
    root history), so the rule judges exactly the tensor it would flip. Raises
    when ``x`` is too narrow to hold those planes: an unreadable right must not
    be read as "none".
    """
    arr = np.asarray(x)
    if arr.ndim != 4 or tuple(arr.shape[-2:]) != (8, 8):
        raise ValueError(f"x must be (N,C,8,8); got {arr.shape}")
    planes = [p for pair in _castling_swap_pairs(input_history_encoding) for p in pair]
    if arr.shape[1] <= max(planes):
        raise ValueError(f"x has {arr.shape[1]} planes; the castling planes {planes} "
                         f"({input_history_encoding!r}) are not all present")
    return np.asarray(arr[:, planes].reshape(arr.shape[0], -1).any(axis=1), dtype=bool)


def mirror_eligible_rows(x: np.ndarray, *, rule: str, input_history_encoding: str | None = None) -> np.ndarray:
    """(N,) bool: rows the mirror rule allows to be flipped."""
    validate_mirror_rule(rule)
    n = int(np.asarray(x).shape[0])
    if rule == MIRROR_RULE_ALL:
        return np.ones(n, dtype=bool)
    return ~castling_rights_rows(x, input_history_encoding=input_history_encoding)


def _swap_constant_planes(x: np.ndarray, pairs: tuple[tuple[int, int], ...]) -> None:
    for a, b in pairs:
        if x.shape[-3] <= max(a, b):
            continue
        tmp = x[..., a, :, :].copy()
        x[..., a, :, :] = x[..., b, :, :]
        x[..., b, :, :] = tmp


def _mirror_map_for_policy_width(width: int) -> np.ndarray:
    if int(width) == int(COMPACT_POLICY_SIZE):
        return COMPACT_MIRROR_POLICY_MAP
    if int(width) == int(POLICY_SIZE):
        return MIRROR_POLICY_MAP
    raise ValueError(f"policy width must be {POLICY_SIZE} or {COMPACT_POLICY_SIZE}, got {width}")


def _mirror_policy_index_for_width(index: int, width: int) -> int:
    if int(width) == int(POLICY_SIZE):
        return mirror_policy_index(index)
    mapping = _mirror_map_for_policy_width(width)
    if index < 0 or index >= int(mapping.shape[0]):
        raise ValueError(f"policy index {index} out of range for policy width {width}")
    return int(mapping[index])


def _mirror_policy_index_array(values: np.ndarray, mask: np.ndarray, *, policy_width: int) -> np.ndarray:
    out = np.array(values, copy=True, order="C")
    idx = out[mask].astype(np.int64, copy=False)
    mirrored_idx = np.array(idx, copy=True)
    valid = mirrored_idx >= 0
    if np.any(valid):
        mirror_map = _mirror_map_for_policy_width(policy_width)
        mirrored_idx[valid] = mirror_map[mirrored_idx[valid]]
    out[mask] = mirrored_idx.astype(out.dtype, copy=False)
    return out


_FILE_FLIP_SQUARES = np.arange(64) ^ 7  # a1<->h1 etc.; ranks unchanged


def mirror_relations(rel: np.ndarray) -> np.ndarray:
    """File-flip dynamic relation matrices on BOTH square axes.

    Relations are side-to-move oriented (rank flips already baked in), so a
    left-right board mirror permutes from- and to-squares with sq ^ 7.
    Accepts (..., K, 64, 64).
    """
    arr = np.asarray(rel)
    if arr.shape[-2:] != (64, 64):
        raise ValueError(f"relations must end with (64, 64); got {arr.shape}")
    return np.ascontiguousarray(
        arr[..., _FILE_FLIP_SQUARES, :][..., :, _FILE_FLIP_SQUARES]
    )


def mirror_x(x: np.ndarray, *, input_history_encoding: str | None = None) -> np.ndarray:
    """Mirror an encoded (C,8,8) position tensor left-right (file flip)."""
    arr = np.asarray(x)
    if arr.ndim != 3 or tuple(arr.shape[-2:]) != (8, 8):
        raise ValueError(f"x must be (C,8,8); got {arr.shape}")
  # Flip file axis (last axis). Force a positive-stride array.
    out = arr[:, :, ::-1].copy()
    _swap_constant_planes(out, _castling_swap_pairs(input_history_encoding))
    return out


def _mirror_x_batch(x: np.ndarray, mask: np.ndarray, *, input_history_encoding: str | None = None) -> np.ndarray:
    out = np.array(x, copy=True, order="C")
    out[mask] = out[mask, :, :, ::-1]
    rows = np.flatnonzero(mask)
    for a, b in _castling_swap_pairs(input_history_encoding):
        if out.shape[1] <= max(a, b):
            continue
        tmp = out[rows, a, :, :].copy()
        out[rows, a, :, :] = out[rows, b, :, :]
        out[rows, b, :, :] = tmp
    return out


def mirror_sample(s: ReplaySample, *, input_history_encoding: str | None = None) -> ReplaySample:
    """Create the left-right mirrored version of a ReplaySample."""
    x_m = mirror_x(s.x, input_history_encoding=input_history_encoding)
    x_lc0_root = getattr(s, "x_lc0_root", None)

    pol_m = mirror_policy(s.policy_target)

    out = ReplaySample(
        x=x_m,
        policy_target=pol_m,
        wdl_target=int(s.wdl_target),
        priority=float(getattr(s, "priority", 1.0)),
        priority_policy_kl=getattr(s, "priority_policy_kl", None),
        priority_q_delta=getattr(s, "priority_q_delta", None),
        priority_sf_search_gap=getattr(s, "priority_sf_search_gap", None),
        game_id=getattr(s, "game_id", None),
        ply_index=getattr(s, "ply_index", None),
        seed_id=getattr(s, "seed_id", None),
        seed_family_id=getattr(s, "seed_family_id", None),
        opening_source_code=getattr(s, "opening_source_code", None),
        has_policy=bool(getattr(s, "has_policy", True)),
        x_lc0_root=None if x_lc0_root is None else mirror_x(x_lc0_root, input_history_encoding="lc0_root"),
        relations=(
            None if getattr(s, "relations", None) is None
            else mirror_relations(np.asarray(s.relations))
        ),
        input_history_encoding=getattr(s, "input_history_encoding", None),
        history_rep_fix=bool(getattr(s, "history_rep_fix", False)),
    )

  # Aux targets
    out.sf_wdl = None if s.sf_wdl is None else np.asarray(s.sf_wdl, dtype=np.float32)
    policy_width = int(np.asarray(s.policy_target).shape[-1])
  # Every move-index scalar, driven off the shard registry rather than a
  # hand-written list: a copied index is silently wrong on mirrored rows (no
  # exception, no shape change), so the set that gets remapped must be the same
  # set the schema calls index-valued. See POLICY_INDEX_FIELDS.
    for name, _flag in POLICY_INDEX_FIELDS:
        v = getattr(s, name, None)
        setattr(
            out, name,
            None if v is None else _mirror_policy_index_for_width(int(v), policy_width),
        )
    out.sf_played_rank = getattr(s, "sf_played_rank", None)
    out.sf_played_regret = getattr(s, "sf_played_regret", None)
  # Scalar probability attached to prior_top1_index: mirror-invariant, so a
  # plain copy is correct here (unlike the index above).
    out.prior_top1_prob = getattr(s, "prior_top1_prob", None)
    out.sf_policy_target = None if s.sf_policy_target is None else mirror_policy(s.sf_policy_target)
    out.moves_left = None if s.moves_left is None else float(s.moves_left)
    out.is_network_turn = None if s.is_network_turn is None else bool(s.is_network_turn)
    out.is_selfplay = None if s.is_selfplay is None else bool(s.is_selfplay)

    out.categorical_target = None if s.categorical_target is None else np.asarray(s.categorical_target, dtype=np.float32)

    out.policy_soft_target = None if s.policy_soft_target is None else mirror_policy(s.policy_soft_target)
    out.future_policy_target = None if s.future_policy_target is None else mirror_policy(s.future_policy_target)
    out.has_future = getattr(s, "has_future", None)
    out.sf_p0_policy_target = None if s.sf_p0_policy_target is None else mirror_policy(s.sf_p0_policy_target)
    out.has_sf_p0 = getattr(s, "has_sf_p0", None)
  # Per-move value vector: same move-index permutation as a policy under reflection.
    out.sf_p0_regret = None if s.sf_p0_regret is None else mirror_policy(s.sf_p0_regret)
  # Root search statistics: per-move vectors permute like a policy; values,
  # the root WDL and the budgets are mirror-invariant. (The two move indices
  # are POLICY_INDEX_FIELDS, remapped by the loop above.)
    for name in ("root_log_prior", "root_child_q", "root_child_visits"):
        v = getattr(s, name, None)
        setattr(out, name, None if v is None else mirror_policy(np.asarray(v, dtype=np.float32)))
    for name in ("root_net_value", "root_survivor_q", "root_node_q", "root_start_visits", "search_budget",
                 "root_prelude_visits"):
        setattr(out, name, getattr(s, name, None))
    wdl = getattr(s, "root_net_wdl", None)
    out.root_net_wdl = None if wdl is None else np.asarray(wdl, dtype=np.float32).copy()
    out.has_sf_p0_regret = getattr(s, "has_sf_p0_regret", None)

    out.volatility_target = None if s.volatility_target is None else np.asarray(s.volatility_target, dtype=np.float32)
    out.has_volatility = getattr(s, "has_volatility", None)

    out.sf_volatility_target = None if getattr(s, "sf_volatility_target", None) is None else np.asarray(s.sf_volatility_target, dtype=np.float32)
    out.has_sf_volatility = getattr(s, "has_sf_volatility", None)

    out.search_wdl = None if getattr(s, "search_wdl", None) is None else np.asarray(s.search_wdl, dtype=np.float32)
    # A value in the row's own point of view: mirror-invariant, copied.
    short_value = getattr(s, "short_value_target", None)
    out.short_value_target = None if short_value is None else np.asarray(short_value, dtype=np.float32).copy()
    out.future_sf_regret_sum = getattr(s, "future_sf_regret_sum", None)
    out.future_sf_regret_d95 = getattr(s, "future_sf_regret_d95", None)
    out.future_sf_regret_d98 = getattr(s, "future_sf_regret_d98", None)
    out.future_sf_regret_max = getattr(s, "future_sf_regret_max", None)
    out.future_sf_regret_h4 = getattr(s, "future_sf_regret_h4", None)
    out.future_sf_regret_h6 = getattr(s, "future_sf_regret_h6", None)
    out.future_sf_regret_h12 = getattr(s, "future_sf_regret_h12", None)
    out.future_sf_regret_h24 = getattr(s, "future_sf_regret_h24", None)
    out.future_sf_regret_h50 = getattr(s, "future_sf_regret_h50", None)
    out.future_sf_regret_count = getattr(s, "future_sf_regret_count", None)

    for name in LEGAL_MASK_FIELDS:
        v = getattr(s, name, None)
        if v is None:
            setattr(out, name, None)
        else:
            mirrored = mirror_policy(np.asarray(v, dtype=np.float32))
            setattr(out, name, mirrored.astype(np.asarray(v).dtype, copy=False))

  # Sparse MultiPV labels: move-index column mirrors with policy space,
  # scores/wdl and the record-level meta are mirror-invariant.
    raw = getattr(s, "sf_multipv_raw", None)
    if raw is not None:
        out.sf_multipv_raw = _mirror_sparse_multipv(
            np.asarray(raw)[None, ...],
            np.array([True]),
            policy_width=policy_width,
        )[0]
    meta = getattr(s, "sf_label_meta", None)
    out.sf_label_meta = None if meta is None else np.array(meta, copy=True)

    return out


def maybe_mirror_samples(
    samples: list[ReplaySample],
    *,
    rng: np.random.Generator,
    prob: float,
    input_history_encoding: str | None = None,
    rule: str = MIRROR_RULE_ALL,
) -> list[ReplaySample]:
    """Apply mirroring augmentation to a batch of samples with given probability.

    One coin per sample is drawn whatever ``rule`` says, so the RNG stream (and
    every other row's decision) is the legacy one; a row the rule makes
    ineligible is presented unmirrored when its coin says mirror.
    """
    validate_mirror_rule(rule)
    p = float(prob)
    if p <= 0.0:
        return samples

    out: list[ReplaySample] = []
    for s in samples:
        coin = float(rng.random()) < p
        if coin and rule != MIRROR_RULE_ALL:
            coin = bool(mirror_eligible_rows(np.asarray(s.x)[None], rule=rule,
                                             input_history_encoding=input_history_encoding)[0])
        out.append(mirror_sample(s, input_history_encoding=input_history_encoding) if coin else s)
    return out


def maybe_mirror_batch_arrays(
    arrs: dict[str, np.ndarray],
    *,
    rng: np.random.Generator,
    prob: float,
    input_history_encoding: str | None = None,
    rule: str | None = None,
) -> dict[str, np.ndarray]:
    """Apply mirroring augmentation to array-backed replay batches.

    The rule is ``rule``, else the batch's ``MIRROR_RULE_ARRAY_KEY``, else
    ``all`` (``batch_mirror_rule``). The per-row coins are drawn exactly as under
    the legacy rule, then restricted to the rows the rule allows: a row the rule
    makes ineligible is presented once, unmirrored, never dropped or redrawn.
    """
    rule = batch_mirror_rule(arrs, rule)
    p = float(prob)
    if p <= 0.0:
        return arrs

    x = np.asarray(arrs["x"])
    n = int(x.shape[0])
    if n <= 0:
        return arrs

    mask = rng.random(n) < p
    if rule != MIRROR_RULE_ALL:
        mask &= mirror_eligible_rows(x, rule=rule, input_history_encoding=input_history_encoding)
    if not np.any(mask):
        return arrs

    out = dict(arrs)
    out["x"] = _mirror_x_batch(np.asarray(arrs["x"]), mask, input_history_encoding=input_history_encoding)
    if "x_lc0_root" in arrs:
        out["x_lc0_root"] = _mirror_x_batch(
            np.asarray(arrs["x_lc0_root"]),
            mask,
            input_history_encoding="lc0_root",
        )

    for key in _MIRROR_POLICY_FIELDS:
        if key in arrs:
            out[key] = np.array(arrs[key], copy=True, order="C")
            mirror_columns = _mirror_map_for_policy_width(int(out[key].shape[1]))
            out[key][mask] = out[key][mask][:, mirror_columns]

    if "relations" in arrs:
        out["relations"] = np.array(arrs["relations"], copy=True, order="C")
        out["relations"][mask] = mirror_relations(out["relations"][mask])

    policy_width = int(np.asarray(arrs["policy_target"]).shape[1])
    for key, _flag in POLICY_INDEX_FIELDS:
        if key in arrs:
            out[key] = _mirror_policy_index_array(
                np.asarray(arrs[key]),
                mask,
                policy_width=policy_width,
            )

    if "sf_multipv_raw" in arrs:
        out["sf_multipv_raw"] = _mirror_sparse_multipv(
            np.asarray(arrs["sf_multipv_raw"]), mask, policy_width=policy_width,
        )

    return out


def _mirror_sparse_multipv(
    raw: np.ndarray, mask: np.ndarray, *, policy_width: int,
) -> np.ndarray:
    """Remap sparse MultiPV move indices (col 0) under the mirror permutation.

    Scores/wdl columns are mirror-invariant; only the move index column
    lives in policy space. Pad rows (idx -1) pass through.
    """
    out = np.array(raw, copy=True, order="C")
    rows = out[mask]
    idx = rows[..., 0].astype(np.int64)
    valid = idx >= 0
    if np.any(valid):
        mirror_map = _mirror_map_for_policy_width(policy_width)
        idx[valid] = mirror_map[idx[valid]]
        rows[..., 0] = idx.astype(rows.dtype, copy=False)
        out[mask] = rows
    return out
