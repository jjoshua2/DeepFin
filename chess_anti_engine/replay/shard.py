from __future__ import annotations

import io
from contextlib import contextmanager
import json
import math
import os
import secrets
import shutil
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Callable, Collection, Mapping
from typing import Any
from collections.abc import Generator

import numpy as np
import zarr

from .target_overlay import BaseSeal
from .codec_safety import _reject_unsafe_shard_codecs
from .directory_seal import (
    sealed_row_count,
    verify_directory_producer_seal,
    write_directory_producer_seal,
)
from numcodecs import Blosc

from chess_anti_engine.moves import (
    COMPACT_POLICY_SIZE,
    POLICY_ENCODING_AZ_4672,
    POLICY_ENCODING_LC0_1858,
    POLICY_SIZE,
    normalize_policy_encoding,
    policy_size_for_encoding,
)
from chess_anti_engine.train.targets import DEFAULT_CATEGORICAL_BINS
from chess_anti_engine.utils.atomic import atomic_write
from chess_anti_engine.utils.short_value import SHORT_VALUE_FIELD, SHORT_VALUE_FLAG, SHORT_VALUE_HORIZONS

from .sample import ReplaySample

SHARD_VERSION = 2  # v2: sparse MultiPV label storage (sf_multipv_raw/sf_label_meta)

# Sparse MultiPV raw-label layout. Per SF-labeled sample we keep the exact
# candidate list the targets were built from, so sf_policy_temp /
# label-smoothing / cp->WDL params can be re-tuned offline
# (train/target_builder.py) without a fresh live run.
#   sf_multipv_raw: (SF_MULTIPV_RAW_MAX, 5) int16, one row per legal MultiPV
#     line in rank order, padded with SF_MULTIPV_PAD_ROW:
#       col 0: move policy index in the SHARD's policy encoding (-1 = pad)
#       col 1: raw cp score clamped to +/-32000 (SF_CP_SENTINEL = no cp)
#       col 2: mate distance, clamped to +/-127 (0 = no mate; collides with
#         UCI "score mate 0", which is unreachable here because labels are
#         only requested for positions that still have legal moves)
#       col 3: native SF wdl W permille (-1 = absent)
#       col 4: native SF wdl D permille (-1 = absent; L = 1000 - W - D)
#   sf_label_meta: (6,) int32 for the record-level eval:
#       [nodes (-1 unknown), depth (-1 unknown), eval_cp (SF_CP_SENTINEL),
#        eval_mate (0 = none), eval_wdl_w (-1), eval_wdl_d (-1)]
SF_MULTIPV_RAW_MAX = 48   # production sf_multipv is 40; cap with headroom
SF_MULTIPV_RAW_COLS = 5
SF_LABEL_META_LEN = 6
SF_CP_SENTINEL = -32768
SF_MULTIPV_PAD_ROW = (-1, SF_CP_SENTINEL, 0, -1, -1)
LOCAL_SHARD_SUFFIX = ".zarr"
LEGACY_SHARD_SUFFIX = ".npz"

# Field names `sf_eval_pv_orphan_flags` reads and the two it publishes. Named
# once so the trainer's payload prune, the collate spec and the offline readers
# cannot disagree about which columns the check consumes.
SF_EVAL_PV_ORPHAN_INPUT_FIELDS: tuple[str, ...] = (
    "sf_multipv_raw", "sf_label_meta", "has_sf_multipv_raw",
    "has_sf_label_meta", "has_sf_wdl",
)
SF_EVAL_PV_ORPHAN_FIELD = "sf_eval_pv_orphan"
SF_EVAL_PV_CHECKED_FIELD = "sf_eval_pv_checked"
DEFAULT_MAX_SHARD_POSITIONS = 50_000
DEFAULT_MAX_SHARD_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024
INPUT_HISTORY_ENCODING_ARRAY_KEY = "_input_history_encoding"
POLICY_ENCODING_ARRAY_KEY = "_policy_encoding"
# Scalar "true"/"false" marker (string, so the buffer's str()-based scalar
# merge compares it safely). Always materialized by samples_to_arrays and
# load_shard_arrays; a missing shard attr provably means the flag was off.
HISTORY_REP_FIX_ARRAY_KEY = "_history_rep_fix"

# Scalar encoding-identity markers that travel with the arrays. They are tiny
# and the loader keys model-encoding identity off them, so prune_storage_arrays
# must preserve every one — dropping a marker makes pruned shards reload with it
# defaulted off (e.g. history_rep_fix=False, silently mixing fixed/unfixed
# repetition planes). One tuple so a newly-added marker can't be lost by one
# site. (POLICY_ENCODING_ARRAY_KEY is synthesized fresh by prune, not copied.)
_ENCODING_METADATA_ARRAY_KEYS = (INPUT_HISTORY_ENCODING_ARRAY_KEY, HISTORY_REP_FIX_ARRAY_KEY)


def history_rep_fix_from_arrays(arrs: dict[str, Any]) -> bool:
    """Read the history_rep_fix marker from a chunk dict (absent = off)."""
    raw = np.asarray(arrs.get(HISTORY_REP_FIX_ARRAY_KEY, np.asarray("false")))
    return bool(raw.size) and str(raw.reshape(-1)[0]).strip().lower() == "true"

# Server-managed staging dir for crash-recoverable uploads. Lives at
# ``inbox_root/_pending`` and is replayed by ``server.app.create_app`` on
# startup; learner-side ingest skips it (see ``_iter_shard_paths_nested``)
# so the same samples don't reach replay through both channels.
PENDING_DIR_NAME = "_pending"

# Server-managed flush staging. While a compacted shard is being written,
# the contributing pending zarrs are moved into
# ``inbox_root/_in_flight/<flush_token>/``. The same ``flush_token`` is
# embedded in the compacted shard's filename, so recovery can decide per
# in-flight group whether the flush committed (matching compacted shard
# exists → safe to delete the group) or crashed before commit (no match →
# move the contents back to ``_pending`` for re-seeding).
IN_FLIGHT_DIR_NAME = "_in_flight"


def is_tmp_shard_name(name: str) -> bool:
    """In-progress upload staging name: tmp directories the server is mid-write
    on (or the ``._tmp_*`` ``Path.replace`` stems numpy/zarr leave behind).
    """
    return name.startswith(("tmp_", "._tmp_"))


@dataclass(frozen=True)
class _OptFieldSpec:
    """Storage spec for one optional shard field.

    ``arr`` is the value array name, ``flag`` is the per-sample uint8 flag
    indicating presence. ``shape`` is the trailing shape (no batch dim).
    Single source of truth for the schema — ``_SHARD_FIELDS``,
    ``_OPTIONAL_STORAGE_PAIRS``, the zero-fill allocations in
    ``samples_to_arrays``/``arrays_to_samples``, and the lazy zarr loader
    all derive from this.
    """
    arr: str
    flag: str
    shape: tuple[int, ...]
    dtype: np.dtype


_POLICY_SHAPE: tuple[int, ...] = (POLICY_SIZE,)
_F16: np.dtype = np.dtype(np.float16)
_F32: np.dtype = np.dtype(np.float32)
_U8_DT: np.dtype = np.dtype(np.uint8)
_I32_DT: np.dtype = np.dtype(np.int32)
_I64_DT: np.dtype = np.dtype(np.int64)

_OPTIONAL_FIELD_SPECS: tuple[_OptFieldSpec, ...] = (
    # x_lc0_root's stored plane count follows x (146 v1 / 175 v2_threats);
    # zeros_for_storage_field special-cases it on x_planes. The spec shape is
    # the v1 fallback for paths that don't know the runtime plane count.
    _OptFieldSpec("x_lc0_root",           "has_x_lc0_root",        (146, 8, 8),   _F16),
    # Dynamic board-relation matrices (model.use_dynamic_relations); binary.
    _OptFieldSpec("relations",            "has_relations",         (5, 64, 64),   _U8_DT),
    _OptFieldSpec("priority_policy_kl",   "has_priority_policy_kl",(),            _F16),
    _OptFieldSpec("priority_q_delta",     "has_priority_q_delta",  (),            _F16),
    _OptFieldSpec("priority_sf_search_gap","has_priority_sf_search_gap", (),       _F16),
    _OptFieldSpec("game_id",              "has_game_id",           (),            _I64_DT),
    _OptFieldSpec("ply_index",            "has_ply_index",         (),            _I32_DT),
    _OptFieldSpec("seed_id",             "has_seed_id",            (), _I32_DT),
    _OptFieldSpec("seed_family_id",      "has_seed_family_id",     (), _I32_DT),
    _OptFieldSpec("opening_source_code", "has_opening_source_code",(), _U8_DT),
    _OptFieldSpec("sf_wdl",               "has_sf_wdl",            (3,),          _F16),
    _OptFieldSpec("sf_move_index",        "has_sf_move",           (),            _I32_DT),
    _OptFieldSpec("sf_played_move_index", "has_sf_played_move",    (),            _I32_DT),
    _OptFieldSpec("sf_played_rank",       "has_sf_played_rank",    (),            _I32_DT),
    _OptFieldSpec("sf_played_regret",     "has_sf_played_regret",  (),            _F16),
    # Generating net's raw root prior top-1 (see ReplaySample). The index is a
    # MOVE INDEX in this shard's policy encoding -> it is registered in
    # POLICY_INDEX_FIELDS below, which is what makes mirror augmentation remap
    # rather than copy it. The prob is a plain scalar and is mirror-invariant,
    # and is the net's T=1.0 mass, NOT the search's tempered prior -- see
    # selfplay/network_turn._prior_top1 before reading a confidence off it.
    _OptFieldSpec("prior_top1_index",     "has_prior_top1",        (),            _I32_DT),
    _OptFieldSpec("prior_top1_prob",      "has_prior_top1_prob",   (),            _F16),
    _OptFieldSpec("future_sf_regret_sum", "has_future_sf_regret_sum", (),         _F16),
    _OptFieldSpec("future_sf_regret_d95", "has_future_sf_regret_d95", (),         _F16),
    _OptFieldSpec("future_sf_regret_d98", "has_future_sf_regret_d98", (),         _F16),
    _OptFieldSpec("future_sf_regret_max", "has_future_sf_regret_max", (),         _F16),
    _OptFieldSpec("future_sf_regret_h4",  "has_future_sf_regret_h4",  (),         _F16),
    _OptFieldSpec("future_sf_regret_h6",  "has_future_sf_regret_h6",  (),         _F16),
    _OptFieldSpec("future_sf_regret_h12", "has_future_sf_regret_h12", (),         _F16),
    _OptFieldSpec("future_sf_regret_h24", "has_future_sf_regret_h24", (),         _F16),
    _OptFieldSpec("future_sf_regret_h50", "has_future_sf_regret_h50", (),         _F16),
    _OptFieldSpec("future_sf_regret_count", "has_future_sf_regret_count", (),     _I32_DT),
    _OptFieldSpec("sf_policy_target",     "has_sf_policy",         _POLICY_SHAPE, _F16),
    _OptFieldSpec("sf_multipv_raw",       "has_sf_multipv_raw",
                  (SF_MULTIPV_RAW_MAX, SF_MULTIPV_RAW_COLS), np.dtype(np.int16)),
    _OptFieldSpec("sf_label_meta",        "has_sf_label_meta",     (SF_LABEL_META_LEN,), _I32_DT),
    _OptFieldSpec("moves_left",           "has_moves_left",        (),            _F16),
    _OptFieldSpec("is_network_turn",      "has_is_network_turn",   (),            _U8_DT),
    _OptFieldSpec("is_selfplay",          "has_is_selfplay",       (),            _U8_DT),
    _OptFieldSpec("categorical_target",   "has_categorical",       (DEFAULT_CATEGORICAL_BINS,), _F16),
    _OptFieldSpec("policy_soft_target",   "has_policy_soft",       _POLICY_SHAPE, _F16),
    _OptFieldSpec("future_policy_target", "has_future",            _POLICY_SHAPE, _F16),
    _OptFieldSpec("sf_p0_policy_target",  "has_sf_p0",             _POLICY_SHAPE, _F16),
    _OptFieldSpec("sf_p0_regret",         "has_sf_p0_regret",      _POLICY_SHAPE, _F16),
    _OptFieldSpec("volatility_target",    "has_volatility",        (3,),          _F16),
    _OptFieldSpec("sf_volatility_target", "has_sf_volatility",     (3,),          _F16),
    _OptFieldSpec("search_wdl",           "has_search_wdl",        (3,),          _F16),
    _OptFieldSpec("legal_mask",           "has_legal_mask",        _POLICY_SHAPE, _U8_DT),
    _OptFieldSpec("sf_legal_mask",        "has_sf_legal_mask",     _POLICY_SHAPE, _U8_DT),
    _OptFieldSpec("future_legal_mask",    "has_future_legal_mask", _POLICY_SHAPE, _U8_DT),
    # Root search statistics (selfplay record_root_stats; see ReplaySample).
    # float32, not float16: they are the inputs a stored target is re-derived
    # from, and visit counts above 2048 are not exact in float16.
    _OptFieldSpec("root_log_prior",       "has_root_log_prior",    _POLICY_SHAPE, _F32),
    _OptFieldSpec("root_child_q",         "has_root_child_q",      _POLICY_SHAPE, _F32),
    _OptFieldSpec("root_child_visits",    "has_root_child_visits", _POLICY_SHAPE, _F32),
    _OptFieldSpec("root_net_value",       "has_root_net_value",    (),            _F32),
    _OptFieldSpec("root_net_wdl",         "has_root_net_wdl",      (3,),          _F32),
    _OptFieldSpec("root_survivor_q",      "has_root_survivor_q",   (),            _F32),
    _OptFieldSpec("root_node_q",          "has_root_node_q",       (),            _F32),
    _OptFieldSpec("root_start_visits",    "has_root_start_visits", (),            _I32_DT),
    _OptFieldSpec("root_survivor_index",  "has_root_survivor",     (),            _I32_DT),
    _OptFieldSpec("played_move_index",    "has_played_move",       (),            _I32_DT),
    _OptFieldSpec("search_budget",        "has_search_budget",     (),            _I32_DT),
    _OptFieldSpec("root_prelude_visits",  "has_root_prelude_visits", (),          _I32_DT),
    # Short-term value targets (utils/short_value.py; simple-RL collect `short_value_horizons`, default off):
    # one (W, D, L) triple per REGISTERED horizon, in SHORT_VALUE_HORIZONS order, row POV. The slot of a
    # horizon the collect did not build is all zero. Mirror-invariant (a value, not a move).
    _OptFieldSpec(SHORT_VALUE_FIELD,      SHORT_VALUE_FLAG,        (len(SHORT_VALUE_HORIZONS), 3), _F16),
)

_REQUIRED_STORAGE_FIELDS: tuple[str, ...] = (
    "x",
    "policy_target",
    "wdl_target",
    "priority",
    "has_policy",
)

_OPTIONAL_STORAGE_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (s.arr, s.flag) for s in _OPTIONAL_FIELD_SPECS
)
_OPTIONAL_DISTRIBUTION_FIELDS = frozenset({
    "sf_wdl",
    "sf_policy_target",
    "categorical_target",
    "policy_soft_target",
    "future_policy_target",
    "sf_p0_policy_target",
    "search_wdl",
    SHORT_VALUE_FIELD,
})

_SHARD_FIELDS: tuple[str, ...] = (
    *_REQUIRED_STORAGE_FIELDS,
    *(name for s in _OPTIONAL_FIELD_SPECS for name in (s.arr, s.flag)),
)

# Fields the schema stores as integers. Readers cast them to an integer type,
# so `validate_arrays` refuses a value that the cast would change (an outcome of
# 1.9 would read as 1).
_INTEGER_STORAGE_FIELDS: tuple[str, ...] = (
    "wdl_target",
    "has_policy",
    *(s.arr for s in _OPTIONAL_FIELD_SPECS if s.dtype.kind in "iu"),
    *(s.flag for s in _OPTIONAL_FIELD_SPECS),
)


# Stored fields whose "missing" default is NOT zeros. The two required fields
# (`has_policy`, `priority`) are refused when chunks disagree about presence;
# the optional legacy-default `is_network_turn` is safely synthesized as true.
# A bare `np.zeros` silently changes training semantics for all three. Kept honest by
# tests/test_replay_field_defaults.py, which re-derives it from
# `zeros_for_storage_field` itself.
NONZERO_DEFAULT_STORAGE_FIELDS: frozenset[str] = frozenset({
    "priority", "has_policy", "is_network_turn",
})


def zeros_for_storage_field(
    name: str,
    *,
    n: int,
    x_planes: int,
    policy_size: int = POLICY_SIZE,
    categorical_bins: int = DEFAULT_CATEGORICAL_BINS,
) -> np.ndarray:
    """Default array for a missing stored replay field.

    Required fields have explicit defaults because their shapes can depend on
    runtime policy/input dimensions. Optional fields are driven by
    ``_OPTIONAL_FIELD_SPECS`` so mixed-schema shard concatenation stays in sync
    with validation and serialization.
    """
    if name in ("x", "x_lc0_root"):
        return np.zeros((n, x_planes, 8, 8), dtype=np.float16)
    if name == "policy_target":
        return np.zeros((n, policy_size), dtype=np.float16)
    if name == "wdl_target":
        return np.zeros((n,), dtype=np.int8)
    if name == "priority":
        return np.ones((n,), dtype=np.float32)
    if name == "has_policy":
        return np.ones((n,), dtype=np.uint8)
    if name == "is_network_turn":
        # Legacy shards predate the explicit turn tag and contain only network
        # turns. This must match compute_loss's absent-key default even when a
        # mixed-schema concatenation makes the key present for the whole batch.
        return np.ones((n,), dtype=np.uint8)
    for spec in _OPTIONAL_FIELD_SPECS:
        if name == spec.flag:
            return np.zeros((n,), dtype=np.uint8)
        if name == spec.arr:
            shape = (categorical_bins,) if name == "categorical_target" else spec.shape
            if name in POLICY_SIZED_FIELDS:
                shape = (policy_size,)
            return np.zeros((n, *shape), dtype=spec.dtype)
    raise KeyError(f"unknown replay field {name!r}")

# Legal-mask fields: per-head masks in different positions/POVs. Stored as
# packed indices in shards since values are always 0/1.
LEGAL_MASK_FIELDS: tuple[str, ...] = ("legal_mask", "sf_legal_mask", "future_legal_mask")
LEGAL_MASK_HAS_FIELDS: tuple[str, ...] = ("has_legal_mask", "has_sf_legal_mask", "has_future_legal_mask")


# ---------------------------------------------------------------------------
# Sparse policy storage for in-memory shuffle buffers
# ---------------------------------------------------------------------------
# Policy arrays are (N, 4672) but only ~30-40 entries are non-zero per row.
# Storing as padded-sparse (values + column indices + lengths) saves ~10x
# memory per policy field in the shuffle buffer.

POLICY_SPACE_FIELDS = ("policy_target", "sf_policy_target", "policy_soft_target", "future_policy_target", "sf_p0_policy_target")
# Policy-sized per-action VALUE vectors (not sparse distributions). sf_p0_regret
# fills unlisted moves with a non-zero default (the midpoint between the worst
# scored regret and 1.0), so it is dense -> sparsifying it would store vals+cols
# for ~every entry (~2x bloat). Keep dense, but it is still policy-sized
# (allocation) and lives in move space (mirror augmentation).
POLICY_DENSE_VALUE_FIELDS = ("sf_p0_regret", "root_log_prior", "root_child_q", "root_child_visits")
POLICY_SIZED_FIELDS = frozenset((*POLICY_SPACE_FIELDS, *POLICY_DENSE_VALUE_FIELDS, *LEGAL_MASK_FIELDS))
# Scalar fields holding a single MOVE INDEX in policy space. Two consumers
# depend on this being the COMPLETE list, and both fail silently if it is not:
# `validate_arrays` range-checks against the shard's policy width, and
# replay/augment.py remaps these under the mirror permutation. A move index
# that is merely COPIED through a mirror is wrong on every mirrored row with no
# exception, no shape change and no failing test -- so a new index-valued field
# belongs here, not in a second hand-written tuple.
POLICY_INDEX_FIELDS: tuple[tuple[str, str], ...] = (
    ("sf_move_index", "has_sf_move"),
    ("sf_played_move_index", "has_sf_played_move"),
    ("prior_top1_index", "has_prior_top1"),
    ("root_survivor_index", "has_root_survivor"),
    ("played_move_index", "has_played_move"),
)


def _policy_encoding_for_size(policy_size: int) -> str:
    size = int(policy_size)
    if size == int(COMPACT_POLICY_SIZE):
        return POLICY_ENCODING_LC0_1858
    if size == int(POLICY_SIZE):
        return POLICY_ENCODING_AZ_4672
    raise ValueError(
        f"policy size must be {POLICY_SIZE} or {COMPACT_POLICY_SIZE}, got {size}",
    )


def _scalar_metadata_string(arrs: dict[str, Any], key: str) -> str | None:
    if key not in arrs:
        return None
    arr = np.asarray(arrs[key])
    if arr.ndim > 1:
        raise ValueError(f"{key} must be scalar or (N,)")
    values = [str(v) for v in arr.reshape(-1).tolist() if str(v)]
    if not values:
        return None
    first = values[0]
    if any(value != first for value in values[1:]):
        labels = sorted(set(values))
        raise ValueError(f"mixed replay metadata {key}: {labels}")
    return first


def _policy_metadata_from_arrays(arrs: dict[str, Any]) -> tuple[str, int]:
    policy_shape = _shape_of(arrs["policy_target"])
    if len(policy_shape) != 2:
        raise ValueError(f"policy_target must be (N,A); got {policy_shape}")
    policy_size = int(policy_shape[1])
    declared = _scalar_metadata_string(arrs, POLICY_ENCODING_ARRAY_KEY)
    policy_encoding = (
        normalize_policy_encoding(declared)
        if declared is not None
        else _policy_encoding_for_size(policy_size)
    )
    expected_size = int(policy_size_for_encoding(policy_encoding))
    if expected_size != policy_size:
        raise ValueError(
            f"{POLICY_ENCODING_ARRAY_KEY}={policy_encoding!r} expects policy width "
            f"{expected_size}, got {policy_size}",
        )
    return policy_encoding, policy_size


def _attach_identity_meta_arrays(arrs: dict[str, Any], meta: dict[str, Any]) -> None:
    """Materialize shard-attr encoding-identity fields as scalar chunk arrays.

    ``history_rep_fix`` is materialized unconditionally (a missing attr
    provably means off), so every loaded chunk carries the marker and the
    replay buffer's scalar-metadata merge can hard-fail on mixed encodings.
    """
    if meta.get("input_history_encoding") is not None:
        arrs[INPUT_HISTORY_ENCODING_ARRAY_KEY] = np.asarray(str(meta["input_history_encoding"]))
    if meta.get("policy_encoding") is not None:
        arrs[POLICY_ENCODING_ARRAY_KEY] = np.asarray(str(meta["policy_encoding"]))
    arrs[HISTORY_REP_FIX_ARRAY_KEY] = np.asarray(
        "true" if bool(meta.get("history_rep_fix") or False) else "false"
    )


def _attach_policy_metadata(arrs: dict[str, Any], meta: dict[str, Any]) -> None:
    policy_encoding, policy_size = _policy_metadata_from_arrays(arrs)
    declared = meta.get("policy_encoding")
    if declared is not None:
        meta_encoding = normalize_policy_encoding(str(declared))
        if meta_encoding != policy_encoding:
            raise ValueError(
                f"policy_encoding mismatch: metadata has {meta_encoding!r}, "
                f"arrays have {policy_encoding!r}",
            )
        policy_encoding = meta_encoding
    if "policy_size" in meta and int(meta["policy_size"]) != policy_size:
        raise ValueError(
            f"policy_size mismatch: metadata has {int(meta['policy_size'])}, "
            f"policy_target has {policy_size}",
        )
    meta["policy_encoding"] = policy_encoding
    meta["policy_size"] = policy_size
    arrs[POLICY_ENCODING_ARRAY_KEY] = np.asarray(policy_encoding)
    arrs["_policy_size"] = np.array(policy_size, dtype=np.int32)


def _meta_with_policy(meta: ShardMeta | dict[str, Any] | None, *, arrs: dict[str, Any]) -> dict[str, Any]:
    attrs = _meta_dict(meta, positions=int(_shape_of(arrs["x"])[0]))
    policy_encoding, policy_size = _policy_metadata_from_arrays(arrs)
    if attrs.get("policy_encoding") is not None:
        policy_encoding = normalize_policy_encoding(str(attrs["policy_encoding"]))
        expected_size = int(policy_size_for_encoding(policy_encoding))
        if expected_size != policy_size:
            raise ValueError(
                f"policy_encoding {policy_encoding!r} expects policy width "
                f"{expected_size}, got {policy_size}",
            )
    if attrs.get("policy_size") is not None and int(attrs["policy_size"]) != policy_size:
        raise ValueError(
            f"policy_size {int(attrs['policy_size'])} does not match policy width {policy_size}",
        )
    attrs["policy_encoding"] = policy_encoding
    attrs["policy_size"] = policy_size
    # Promote the scalar encoding-identity markers from the arrays into the meta
    # so BOTH save paths persist them: zarr via group attrs, and the legacy NPZ
    # path via meta_json. On load, _attach_identity_meta_arrays rematerializes
    # the marker arrays FROM this meta (overwriting any stored array), so a
    # marker that lives only in the arrays would otherwise be lost on the NPZ
    # round trip — reverting history_rep_fix to False.
    if attrs.get("input_history_encoding") is None and INPUT_HISTORY_ENCODING_ARRAY_KEY in arrs:
        hist = np.asarray(arrs[INPUT_HISTORY_ENCODING_ARRAY_KEY])
        if hist.size:
            attrs["input_history_encoding"] = str(hist.reshape(-1)[0])
    if attrs.get("history_rep_fix") is None and HISTORY_REP_FIX_ARRAY_KEY in arrs:
        attrs["history_rep_fix"] = history_rep_fix_from_arrays(arrs)
    return attrs


def _padded_positions(nnz: np.ndarray, rows: np.ndarray, N: int) -> np.ndarray:
    """Compute within-row position for each nonzero element (for padded-sparse layout)."""
    row_starts = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(nnz, out=row_starts[1:])
    return np.arange(len(rows), dtype=np.int64) - row_starts[rows]


def _sparsify_policy(dense: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, P) float16 dense policy → padded sparse (vals, cols, nnz)."""
    N = dense.shape[0]
    nz_mask = dense != 0
    nnz = nz_mask.sum(axis=1).astype(np.uint16)
    K = int(nnz.max()) if N > 0 else 0
    if K == 0:
        return (np.zeros((N, 0), dtype=dense.dtype),
                np.zeros((N, 0), dtype=np.uint16),
                nnz)
    rows, col_idxs = np.nonzero(nz_mask)
    vals_flat = dense[rows, col_idxs]
    positions = _padded_positions(nnz, rows, N)
    out_vals = np.zeros((N, K), dtype=dense.dtype)
    out_cols = np.zeros((N, K), dtype=np.uint16)
    out_vals[rows, positions] = vals_flat
    out_cols[rows, positions] = col_idxs.astype(np.uint16)
    return out_vals, out_cols, nnz


def _densify_policy(vals: np.ndarray, cols: np.ndarray, nnz: np.ndarray,
                    policy_size: int) -> np.ndarray:
    """Convert padded sparse (vals, cols, nnz) → (N, P) dense."""
    N = vals.shape[0]
    K = vals.shape[1] if vals.ndim == 2 else 0
    out = np.zeros((N, policy_size), dtype=vals.dtype)
    if K == 0 or N == 0:
        return out
    valid = np.arange(K, dtype=np.uint16)[None, :] < nnz[:, None]
    rows, ks = np.nonzero(valid)
    out[rows, cols[rows, ks]] = vals[rows, ks]
    return out


def sparsify_chunk(arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert dense policy arrays in a chunk dict to padded-sparse format."""
    out = dict(arrs)
    if (
        "policy_target" in out
        and np.asarray(out["policy_target"]).ndim == 2
        and ("_policy_size" not in out or POLICY_ENCODING_ARRAY_KEY not in out)
    ):
        policy_encoding, policy_size = _policy_metadata_from_arrays(out)
        out["_policy_size"] = np.array(policy_size, dtype=np.int32)
        out[POLICY_ENCODING_ARRAY_KEY] = np.asarray(policy_encoding)
    for key in POLICY_SPACE_FIELDS:
        if key not in out:
            continue
        dense = out[key]
        if dense.ndim != 2 or dense.shape[1] <= 0:
            continue
        vals, cols, nnz = _sparsify_policy(dense)
        out[key] = vals
        out[f"{key}_cols"] = cols
        out[f"{key}_nnz"] = nnz
  # legal masks: store as indices only (values are always 1)
    for key in LEGAL_MASK_FIELDS:
        if key not in out:
            continue
        mask = out[key]
        if mask.ndim != 2 or mask.shape[1] <= 0:
            continue
        N = mask.shape[0]
        nz_mask = mask != 0
        nnz = nz_mask.sum(axis=1).astype(np.uint16)
        K = int(nnz.max()) if N > 0 else 0
        if K > 0:
            rows, col_idxs = np.nonzero(nz_mask)
            positions = _padded_positions(nnz, rows, N)
            idx_arr = np.zeros((N, K), dtype=np.uint16)
            idx_arr[rows, positions] = col_idxs.astype(np.uint16)
        else:
            idx_arr = np.zeros((N, 0), dtype=np.uint16)
        out[key] = idx_arr
        out[f"{key}_nnz"] = nnz
    return out


def densify_chunk(arrs: dict[str, np.ndarray], policy_size: int = POLICY_SIZE) -> dict[str, np.ndarray]:
    """Convert padded-sparse policy arrays back to dense format."""
    out = dict(arrs)
    for key in POLICY_SPACE_FIELDS:
        cols_key = f"{key}_cols"
        nnz_key = f"{key}_nnz"
        if cols_key not in out:
            continue
        dense = _densify_policy(out[key], out[cols_key], out[nnz_key], policy_size)
        out[key] = dense
        del out[cols_key]
        del out[nnz_key]
  # legal masks
    for key in LEGAL_MASK_FIELDS:
        nnz_key = f"{key}_nnz"
        if nnz_key not in out:
            continue
        idx_arr = out[key]
        nnz = out[nnz_key]
        N = idx_arr.shape[0]
        K = idx_arr.shape[1] if idx_arr.ndim == 2 else 0
        mask = np.zeros((N, policy_size), dtype=np.uint8)
        if K > 0 and N > 0:
            valid = np.arange(K, dtype=np.uint16)[None, :] < nnz[:, None]
            rows, ks = np.nonzero(valid)
            mask[rows, idx_arr[rows, ks]] = 1
        out[key] = mask
        del out[nnz_key]
    return out


def sf_eval_pv_orphan_flags(
    arrs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """(orphaned, checked) per row — the SF-desync fingerprint on the VALUE half.

    **What it tests.** ``sf_wdl`` — realized 0.45 of the trained value target —
    is built by ``selfplay/stockfish_turn.py::_sf_result_wdl_for_record`` from
    ``res.cp`` / ``res.mate``. Those two fields are literally
    ``_SearchInfoAccumulator.cp_pv1`` / ``mate_pv1``, and the same accumulator
    files the rank-1 line into ``res.pvs[0]``, so on a healthy row the stored
    ``sf_label_meta`` eval and the stored ``sf_multipv_raw`` row 0 carry the
    SAME (cp, mate) pair — by construction whenever the search's last rank-1
    line was exact. Since the MultiPV rerank parser fix that is no longer
    every healthy row: a search that stops on a rank-1 BOUND line for a
    different move splits the pair with no desync involved (the benign route
    below, ~0.2% of searches at MultiPV 6 / 150k nodes). So a healthy row
    agrees by construction in the common case, not on every row.

    They differ when rank 1's line was dropped by ``_collect_sparse_pv_rows``,
    leaving a lower-ranked line at row 0. That is a Stockfish answering a
    DIFFERENT position: the score that became this row's value label belongs to
    a move that is not playable here. ORPHANED is the name — the eval outlived
    the PV it came from.

    ⚑ Two smaller routes, so the prose does not claim more than the code
    enforces. ``_collect_sparse_pv_rows`` drops a line on ``a < 0 or a not in
    legal_set``, so UNMAPPABLE is a second route beside illegal. And ``cp_pv1``
    is updated by ANY ``multipv 1`` info line carrying a score while
    ``self.pvs[1]`` is written only by lines that also carry a ``pv`` token
    (``stockfish/uci.py:162-179``), so a rank-1 score with no PV — or no rank-1
    PV line at all, leaving ``pvs[0]`` as rank 2 — would also split the pair
    with no drop involved. Real Stockfish ships ``pv`` on every scored MultiPV
    line and this was never observed: 0 orphans over the 474,278 labelled rows
    of the pre-episode range. It is not proven impossible, only unobserved.

    ⚑ A third, BENIGN route since the MultiPV rerank parser fix
    (docs/experiments/2026-11-11-multipv-rerank-parser.md): a node-limited
    search that stops while rank 1 is a bound line for a DIFFERENT move than
    the last exact rank-1 line files that move (SF's ``bestmove``, with its
    own earlier exact score) at row 0, while the scalar stays on the previous
    exact rank-1 line. Real Stockfish produced it on 2 of 1000 MultiPV-6
    searches at 150k nodes (0 of 200 at MultiPV 40 / 150k in the independent
    review's bank), on random-playout positions, so the production rate is
    unmeasured. That is 5x below ``_SF_EVAL_PV_ORPHAN_WARN_RATE`` (0.01). Row 0 is
    deliberately NOT reordered to match the scalar: the full-strength
    curriculum path plays ``cand_indices[0]`` as SF's best.

    **Why it is not a second copy of the policy detector.** The policy-side
    fingerprint (``train/losses.py::sf_multipv_presence_counts``) fires when NO
    MultiPV move survived, i.e. on rows with ``has_sf_multipv_raw == 0``. This
    one is only computable on rows WITH the block, so the two populations are
    DISJOINT and this one is exactly the population the policy detector
    declares healthy — the ~41 % desync pass-through that
    ``sf_multipv_presence_counts``' docstring prices and nothing measured.

    Measured 2026-08-03 **through this function**, on ``has_sf_wdl`` rows (the
    policy detector's own denominator). Provenance and the corrected-numbers
    note in docs/experiment_ledger.md — an earlier draft of this table quoted a
    scan that excluded mate-scored rows and its numbers are NOT these:

    ==========================================  ============  ============
    population                                  policy no_pv  value orphan
    ==========================================  ============  ============
    122 quarantined shards (209,259 labelled)       0.207461      0.117386
    post-quarantine window (1,264,058 labelled)     0.000199      0.000166
    its 640 policy-clean shards (1,128,248 lab.)    0.000000      0.000030
    pre-episode ids 33118:33387 (474,278 lab.)      0.000000      0.000000
    ==========================================  ============  ============

    **Floor.** These measurements predate the MultiPV rerank parser fix. On
    data parsed by that older code the floor was exactly 0.000000 on the
    pre-episode range. On data parsed after the fix the floor is NOT zero: the
    benign bound route above adds about 0.002 (2/1000 at MultiPV 6 / 150k nodes,
    measured on random-playout positions, not production ones). Desync is
    indicated by a rate above ``_SF_EVAL_PV_ORPHAN_WARN_RATE`` (0.01, about 5x
    that benign floor; the quarantined shards read ~0.1). A rate between ~0.002
    and 0.01 is not alarming on its own. Re-measure the floor on production
    labels before tightening the bar.
    The 3.0e-5 on the policy-clean subset is 34 rows in 25 shards, and it is
    burst-edge RESIDUE rather than a background: those 25 shard ids sit a median
    of 25 from the nearest quarantined id against 49.7 +/- 15.0 for a uniform
    draw from the same pool (p = 0.0145), and 34 of 34 run in the
    eval-better-than-best-surviving-line direction the dropped-rank-1 mechanism
    predicts, where a benign stale-score artifact would be sign-symmetric.
    Do not restate it as "the normal background" — that is the PR #304 mistake.

    **What it cannot see.** (a) A desynced search whose rank-1 move happens to
    be legal here keeps a matching pair and passes — the same coincidental-
    legality escape the policy half has. (b) A (cp, mate) TIE between rank 1 and
    the top surviving line passes; ties are why the 19,468 flagged rows are
    0.0930 of the quarantined labelled rows against a pass-through share of
    ~0.144, i.e. it catches ~65 % of the population it can see. (c) Rows with no
    MultiPV block at all are NOT counted here (they are the policy detector's
    numerator), so the two rates must be read together and never summed onto a
    shared denominator. (d) It says nothing about whether the eval was RIGHT,
    only about whether its own PV survived.

    Returns two float32 (N,) vectors so the caller can sum them: ``checked`` is
    rows where all three blocks are present and row 0 is a real candidate
    (``-1`` is the pad index), ``orphaned`` is the subset that disagrees.
    Missing inputs yield all-zero vectors — UNMEASURED, which is why ``checked``
    is published next to the rate instead of being folded into it.
    """
  # Row count from `x` first: a batch that lost every SF field must still get
  # correctly-SHAPED zero vectors, or collate would emit a column shorter than
  # the batch and the reduction would silently read a different population.
    n = 0
    for key in ("x", "has_sf_wdl", "has_sf_label_meta", "has_sf_multipv_raw"):
        value = arrs.get(key)
        if value is not None:
            n = int(np.asarray(value).shape[0])
            break
    zero = np.zeros((n,), dtype=np.float32)
    if any(k not in arrs for k in SF_EVAL_PV_ORPHAN_INPUT_FIELDS):
        return zero, zero.copy()

    raw = np.asarray(arrs["sf_multipv_raw"])
    meta = np.asarray(arrs["sf_label_meta"])
    if raw.ndim != 3 or raw.shape[1] < 1 or raw.shape[2] < 3 or meta.ndim != 2 or meta.shape[1] < 4:
        return zero, zero.copy()
    present = (
        np.asarray(arrs["has_sf_wdl"]).astype(bool).reshape(-1)
        & np.asarray(arrs["has_sf_label_meta"]).astype(bool).reshape(-1)
        & np.asarray(arrs["has_sf_multipv_raw"]).astype(bool).reshape(-1)
    )
    top = raw[:, 0, :].astype(np.int64)
    checked = present & (top[:, 0] >= 0)
    meta_i = meta.astype(np.int64)
  # int16 (raw) vs int32 (meta) storage, but both clipped to the SAME bounds by
  # `_collect_sparse_pv_rows` / `_collect_sf_label_meta` (+/-32000 cp, +/-127
  # mate), so equality after a widening cast is exact, not approximate.
    orphaned = checked & ((top[:, 1] != meta_i[:, 2]) | (top[:, 2] != meta_i[:, 3]))
    return orphaned.astype(np.float32), checked.astype(np.float32)


@dataclass(frozen=True)
class ShardMeta:
    version: int = SHARD_VERSION
    username: str | None = None
  # ⚑ SECURITY PROVENANCE, not bookkeeping. ``username`` on a compacted shard
  # names the COMPACTOR ("server_compactor"), because a compacted shard merges
  # several uploaders and no single one owns it. That is correct as a writer
  # identity and useless as provenance -- and `docs/operations.md`'s documented
  # incident response ("shards carry a `username` attribute, so a banned
  # volunteer's contributions can be found and quarantined after the fact")
  # reads exactly that attribute. Compaction therefore destroyed the control
  # the ban procedure depends on: after a ban there was nothing left on disk
  # that said whose rows these were.
  #
  # Entries are ``{"username": str, "start": int, "count": int}`` over the
  # shard's OWN row order, appended in upload order and never reordered, so a
  # downstream tool can excise one contributor's rows instead of discarding
  # the whole compacted shard. None on a shard written before this field
  # existed and on raw single-uploader shards, where ``username`` is still the
  # answer -- read ``contributors or [{"username": username, ...}]``, never
  # ``contributors`` alone.
    contributors: list[dict[str, Any]] | None = None
  # True only when the SERVER wrote `username` from the authenticated account.
  # ⚑ Absent/False means the value is the UPLOADER'S OWN CLAIM and must not be
  # treated as provenance: shards promoted by a server predating the stamp are
  # still on disk and get re-seeded at restart, and a worker can put any name it
  # likes in its own meta. A ban that trusted an unverified name would quarantine
  # the wrong volunteer's rows -- laundering a claim into evidence.
    provenance_verified: bool | None = None
    run_id: str | None = None
    generated_at_unix: int | None = None
    model_sha256: str | None = None
    model_step: int | None = None
    input_history_encoding: str | None = None
    # Whether the gated repetition-plane fix was active during encoding.
    # Absent in shards from before the field existed, which provably means
    # off — readers should treat None as False.
    history_rep_fix: bool | None = None
    policy_encoding: str | None = None
    policy_size: int | None = None
  # The OPPONENT DIFFICULTY these games were played at, as the worker had it
  # applied when it buffered them. Both levers ship in the same
  # ``recommended_worker`` manifest as the model itself and are applied
  # together, so a shard's sha and its difficulty are not independent: a shard
  # still tagged with the previous model was also played one PID step behind on
  # difficulty. Without these two fields that lag is UNOBSERVABLE, and the
  # promotion gate's anchored current-vs-previous delta carries a controller
  # term nothing can measure. See "THE PID LAG DOES NOT CANCEL" in
  # ``chess_anti_engine/tune/promotion_gate.py``.
  #
  # None on shards written before this field existed, which is why every
  # consumer treats absent as UNKNOWN and never as zero -- a 0.0 regret means
  # "unhandicapped Stockfish", the opposite end of the range from "no data".
  # ``worker_buffer`` refuses to mix two difficulties into one shard: a change
  # raises the same metadata-mismatch that a model change does, and flushes.
    opponent_wdl_regret_limit: float | None = None
    sf_nodes: int | None = None
  # The tablebase outcome rule these rows' value labels (in-play adjudication
  # and finalize rescoring) and in-search TB values were produced under:
  # ``GameConfig.syzygy_outcome_mode`` ("rule50_v1" -- cursed wins draw, wins
  # decisive only at a reset clock -- or the legacy "theoretical_wdl"), or the
  # string "none" when the worker had no tablebase path. None on shards written
  # before this field existed: those were produced under "theoretical_wdl"
  # whenever tablebases were on. Part of the buffer and compaction identity,
  # so one shard never mixes two rules.
    syzygy_outcome_mode: str | None = None
    games: int | None = None
    positions: int | None = None
    wins: int | None = None
    draws: int | None = None
    losses: int | None = None
    total_game_plies: int | None = None
    adjudicated_games: int | None = None
    tb_adjudicated_games: int | None = None
    total_draw_games: int | None = None
    selfplay_games: int | None = None
    selfplay_adjudicated_games: int | None = None
    selfplay_draw_games: int | None = None
    curriculum_games: int | None = None
    curriculum_adjudicated_games: int | None = None
    curriculum_draw_games: int | None = None
    plies_win: int | None = None
    plies_draw: int | None = None
    plies_loss: int | None = None
    checkmate_games: int | None = None
    stalemate_games: int | None = None
    sf_d6_sum: float | None = None
    sf_d6_n: int | None = None
    diff_focus_records: int | None = None
    diff_focus_kept: int | None = None
    diff_focus_keep_prob_sum: float | None = None
    diff_focus_keep_limited: int | None = None
    diff_focus_sample_weight_sum: float | None = None
    diff_focus_sample_weight_limited: int | None = None
    diff_focus_priority_sum: float | None = None
    diff_focus_priority_sq_sum: float | None = None
    diff_focus_priority_min: float | None = None
    diff_focus_priority_max: float | None = None
    gumbel_policy_diag_n: int | None = None
    gumbel_policy_top_prob_sum: float | None = None
    gumbel_policy_action_prob_sum: float | None = None
    gumbel_policy_entropy_sum: float | None = None
    gumbel_policy_eff_moves_sum: float | None = None
    gumbel_policy_candidate_mass_sum: float | None = None
    gumbel_policy_non_candidate_top_prob_sum: float | None = None
    gumbel_policy_argmax_is_candidate_sum: int | None = None
    gumbel_policy_argmax_is_action_sum: int | None = None
    gumbel_policy_legal_count_sum: int | None = None
    gumbel_policy_candidate_count_sum: int | None = None
    outcome_stats: dict[str, int] | None = None


@dataclass(frozen=True)
class ReplayShardMeta(ShardMeta):
    """Local replay only. The upload/compaction schema stays single-mode."""

    replay_syzygy_outcome_runs: list[tuple[str, int]] | None = None


def _u8(x: np.ndarray) -> np.ndarray:
    return x.astype(np.uint8, copy=False)


def _copy_row(arr: np.ndarray, i: int, *, dtype: np.dtype | type | None = None) -> np.ndarray:
    if dtype is None:
        return np.array(arr[i], copy=True, order="C")
    return np.array(arr[i], dtype=dtype, copy=True, order="C")


def _meta_dict(meta: ShardMeta | dict[str, Any] | None, *, positions: int) -> dict[str, Any]:
    if meta is None:
        return asdict(ShardMeta(positions=int(positions)))
    if isinstance(meta, ShardMeta):
        return asdict(meta)
    if "replay_syzygy_outcome_runs" in meta:
        return asdict(ReplayShardMeta(**meta))
    return asdict(ShardMeta(**meta))


def prune_storage_arrays(arrs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Drop universally-absent optional fields before writing a shard.

    The loader and replay buffers already synthesize zero defaults for missing
    optional arrays, so persisting all-zero target tensors and has-flags wastes
    disk, I/O, and decode CPU without changing training semantics.

    ``priority`` is required downstream but legacy/partial shards may be missing
    it; synthesize ones to match the ``arrs.get("priority", ones)`` default in
    ``arrays_to_samples`` rather than crashing ingest.
    """
    validate_arrays(arrs)
    n = int(np.asarray(arrs["x"]).shape[0])
    out: dict[str, np.ndarray] = {}
    for name in _REQUIRED_STORAGE_FIELDS:
        if name == "priority" and name not in arrs:
            out[name] = np.ones((n,), dtype=np.float32)
        else:
            out[name] = np.asarray(arrs[name])
    for value_name, flag_name in _OPTIONAL_STORAGE_PAIRS:
        flag = np.asarray(arrs.get(flag_name, np.zeros((out["x"].shape[0],), dtype=np.uint8)), dtype=np.uint8)
        if np.any(flag):
            out[flag_name] = flag
            # UNCONDITIONAL on purpose. This used to be `if value_name in arrs`,
            # which reads as "the value array is optional next to a set flag" --
            # it is not, and persisting `has_X = 1` with X absent is a false
            # NEGATIVE generator: compute_loss takes the target-absent branch
            # (loss == 0) while the head's mask still counts the row, so a dead
            # head reports as a perfectly-fit one. `validate_arrays` above
            # already raises ("<flag> is set but <arr> is missing") on that
            # input, so this indexing cannot KeyError from any caller that has
            # not first weakened the validator -- and if one does, a KeyError
            # here is the loud failure, not a silently mislabelled shard.
            out[value_name] = np.asarray(arrs[value_name])
    # Preserve every scalar encoding-identity marker (history encoding, rep-fix);
    # dropping one makes pruned shards reload with the flag defaulted off and
    # silently mix encodings across a training window (the mixed-value guard in
    # samples_to_arrays only fires when SOME rows still carry the marker).
    for key in _ENCODING_METADATA_ARRAY_KEYS:
        if key in arrs:
            out[key] = np.asarray(arrs[key])
    policy_encoding, policy_size = _policy_metadata_from_arrays(out)
    out[POLICY_ENCODING_ARRAY_KEY] = np.asarray(policy_encoding)
    out["_policy_size"] = np.array(policy_size, dtype=np.int32)
    return out


def local_shard_path(shard_dir: str | Path, index: int) -> Path:
    return Path(shard_dir) / f"shard_{int(index):06d}{LOCAL_SHARD_SUFFIX}"


def iter_shard_paths(shard_dir: str | Path) -> list[Path]:
    """List local replay shards (``shard_NNNNNN.zarr``) under *shard_dir*."""
    return sorted(Path(shard_dir).glob(f"shard_*{LOCAL_SHARD_SUFFIX}"))


def find_shard_path(shard_dir: str | Path, index: int) -> Path | None:
    p = local_shard_path(shard_dir, index)
    return p if p.exists() else None


def shard_index(path: str | Path) -> int:
    stem = Path(path).stem
    try:
        return int(stem.split("_")[1])
    except Exception:
        return -1


def shard_positions(path: str | Path) -> int:
    """Row count from ``x``.

    A sealed shard whose declaration does not match counts as 0, so window
    deletion cannot treat a forged shape as rows. The count is the shape in
    the ``.zarray`` bytes that matched the seal, and only when that shape's
    chunk grid equals the sealed inventory. Present arrays must agree on that
    count and carry the manifest digest. Removing ``priority`` entirely does
    not zero the count. Any other declared array that is gone refuses it.
    The manifest must declare ``x``, ``policy_target``, ``wdl_target``, and
    ``has_policy``. A leftover ``.zattrs`` refuses the count. An unsealed
    shard still returns the shape on disk.
    """
    try:
        return shard_positions_strict(path)
    except Exception:
        return 0


def shard_positions_strict(path: str | Path) -> int:
    """``shard_positions``' read without its fallback: it raises where that
    returns 0 for a failure, so a 0 here is a shard that opened and declares 0
    rows -- the zero-row index reservation ``scripts/quarantine_desync_shards.py
    --apply`` installs -- never a read that failed."""
    p = Path(path)
    g = zarr.open_group(str(p), mode="r")
    rows = sealed_row_count(g, "x")
    if rows is not None:
        return rows
    return _shape_of(g["x"])[0]


def copy_or_link_shard(src: str | Path, dst: str | Path) -> Path:
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    rel = None
    try:
        rel = Path(os.path.relpath(src_p, start=dst_p.parent))
    except Exception:
        rel = None
    try:
        os.symlink(str(rel if rel is not None else src_p), str(dst_p), target_is_directory=src_p.is_dir())
        return dst_p
    except FileExistsError:
        return dst_p
    except OSError:
        pass
    if src_p.is_dir():
        if dst_p.exists():
            shutil.rmtree(dst_p, ignore_errors=True)
        shutil.copytree(str(src_p), str(dst_p))
    else:
        shutil.copy2(str(src_p), str(dst_p))
    return dst_p


def delete_shard_path(path: str | Path) -> None:
    """Evict one shard from a window directory.

    The ``is_symlink()`` branch is load-bearing, not a tidiness detail.
    ``copy_or_link_shard`` seeds windows with relative symlinks into salvage
    pools, so a window eviction routinely targets a link whose target is a
    designated revert point the live run may still need. ``shutil.rmtree`` on a
    symlinked directory follows it and empties the pool; unlinking removes only
    the link. Measured 2026-07-26 (audit G10): 280 links already evicted from
    the live window, and ``swap_512x16_20260711`` still held all 815 shards.
    Collapsing this to a plain ``rmtree`` destroys a revert point mid-run —
    ``tests/test_replay_window_safety.py`` pins it.
    """
    p = Path(path)
    if p.is_symlink():
        p.unlink(missing_ok=True)
    elif p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Worker → server upload wire format
# ---------------------------------------------------------------------------
# Workers tar their local zarr shard directory and POST the bytes as a single
# upload. The server detects the .zarr.tar filename, extracts safely, and
# parses with load_shard_arrays. These two functions own that wire format so
# it stays in sync across producer, consumer, and tests.

UPLOAD_TAR_SUFFIX = LOCAL_SHARD_SUFFIX + ".tar"


def pack_shard_for_upload(shard_path: str | Path) -> tuple[str, io.BytesIO]:
    """Tar a local zarr shard directory for HTTP upload.

    Returns ``(upload_filename, stream)``. The filename carries
    ``UPLOAD_TAR_SUFFIX`` so the server can dispatch by name.
    """
    p = Path(shard_path)
    if p.suffix != LOCAL_SHARD_SUFFIX or not p.is_dir():
        raise ValueError(f"expected a {LOCAL_SHARD_SUFFIX} directory, got {p}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        tf.add(str(p), arcname=p.name)
    buf.seek(0)
    return p.stem + UPLOAD_TAR_SUFFIX, buf


# MEASURED, not guessed: a real 2000-position production shard
# (`runs/pbt2_small/.../replay_shards/shard_001224.zarr`) tars to 513 members --
# 85 arrays x (4 chunks + `.zarray`) plus directories. (That was before small
# fields got one chunk each, see `_local_chunks`; such a shard has fewer members,
# but a worker with the older writer still sends this many.) At the server's own
# position ceiling (`DEFAULT_MAX_SHARD_POSITIONS`, 50,000) the same shape gives
# ~8,500, so this cap sits ~2.35x above the largest upload the server will
# accept. ⚑ That margin shrinks as arrays are ADDED (an older shard has 75
# arrays, today's has 85) -- re-measure before assuming it still holds.
#
# The cap exists because declared BYTES and member COUNT are independent
# complexity axes: an archive of zero-byte members declares zero payload,
# passes `max_extract_bytes`, and still burns one inode and one path resolution
# per member in the walk below.
#
# ⚑ It bounds the EXTRACTION WALK, not the parse. `getmembers()` below
# materializes every TarInfo before this check can fire -- measured at ~43.7 MB
# peak for 100k members, and the 256 MB request cap allows ~524k members
# (~229 MB) regardless of this value. Bounding the parse means streaming the
# members, which `extractall` then re-walks; that is a separate change.
MAX_UPLOAD_TAR_MEMBERS = 20000
# Longest legitimate member is `<shard>.zarr/<array>/<chunk indices>`; 4096 is
# PATH_MAX-shaped headroom, not a fit to observed names.
MAX_UPLOAD_TAR_NAME_LEN = 4096


def extract_uploaded_shard_tar(
    tar_path: str | Path,
    dest: str | Path,
    *,
    max_extract_bytes: int | None = None,
    max_members: int | None = MAX_UPLOAD_TAR_MEMBERS,
) -> Path:
    """Safely extract a worker-uploaded zarr tarball at *tar_path* into *dest*.

    *dest* must not already exist; it is created by this function. Raises
    ``ValueError`` on any tar member that would escape the extract dir — links
    (sym or hard), absolute paths, ``..`` traversal, non-regular files, or
    resolved paths outside *dest*. On success, returns the zarr group root
    (either *dest* itself or a single nested child dir containing ``.zgroup``).

    Defense in depth: the manual member walk rejects link-based escape attacks
    and oversized declared payloads before any bytes touch the filesystem;
    ``tarfile.extractall(filter="data")`` strips mode/uid/gid bits and catches
    anything the walk missed.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    dest_resolved = dest.resolve()
    with tarfile.open(str(tar_path), mode="r:") as tf:
        declared_bytes = 0
        members = tf.getmembers()
        if max_members is not None and len(members) > int(max_members):
            raise ValueError(
                f"tar has too many members: {len(members)} > {int(max_members)}"
            )
        for member in members:
            if len(member.name) > MAX_UPLOAD_TAR_NAME_LEN:
                raise ValueError(
                    f"rejected over-long member name: {len(member.name)} chars"
                )
            if member.issym() or member.islnk():
                raise ValueError(f"rejected link member: {member.name!r}")
            if not (member.isreg() or member.isdir()):
                raise ValueError(f"rejected non-regular member: {member.name!r}")
            name = member.name
            if not name:
                raise ValueError("rejected empty member name")
            parts = Path(name).parts
            if Path(name).is_absolute() or any(p == ".." for p in parts):
                raise ValueError(f"rejected traversal path: {name!r}")
            resolved = (dest / name).resolve()
            if resolved != dest_resolved and not str(resolved).startswith(
                str(dest_resolved) + os.sep
            ):
                raise ValueError(f"tar member escapes extract dir: {name!r}")
            if member.isreg():
                declared_bytes += max(0, int(member.size))
                if max_extract_bytes is not None and declared_bytes > int(max_extract_bytes):
                    raise ValueError(
                        f"tar declared payload too large: {declared_bytes} > {int(max_extract_bytes)} bytes"
                    )
        try:
            tf.extractall(str(dest), filter="data")
        except TypeError:
            # Python 3.10.12 and newer patched tarfile support ``filter``.
            # Some supported 3.11 patch releases may not; the explicit member
            # prewalk above already rejects links, device nodes, and traversal.
            tf.extractall(str(dest))
    entries = list(dest.iterdir())
    if len(entries) == 1 and entries[0].is_dir() and (entries[0] / ".zgroup").exists():
        return entries[0]
    return dest


  # Each entry: (sample_attr, target_arr, has_arr, scalar_caster_or_None_for_array_asarray).
  # ``None`` ⇒ generic ``np.asarray(v, dtype=spec.dtype)`` — used for the float16
  # vector heads. Custom callables handle scalar packing (int/bool/half).
_SCALAR_FIELDS: tuple[tuple[str, str, str, object], ...] = (
    (
        "priority_policy_kl", "priority_policy_kl", "has_priority_policy_kl",
        lambda v: np.float16(float(v)),
    ),
    (
        "priority_q_delta", "priority_q_delta", "has_priority_q_delta",
        lambda v: np.float16(float(v)),
    ),
    (
        "priority_sf_search_gap", "priority_sf_search_gap", "has_priority_sf_search_gap",
        lambda v: np.float16(float(v)),
    ),
    ("game_id",           "game_id",            "has_game_id",           int),
    ("ply_index",         "ply_index",          "has_ply_index",         int),
    ("seed_id",            "seed_id",             "has_seed_id",            int),
    ("seed_family_id",     "seed_family_id",      "has_seed_family_id",     int),
    ("opening_source_code","opening_source_code", "has_opening_source_code",int),
    ("sf_move_index",     "sf_move_index",  "has_sf_move",          int),
    ("sf_played_move_index", "sf_played_move_index", "has_sf_played_move", int),
    ("sf_played_rank",    "sf_played_rank",     "has_sf_played_rank",    int),
    (
        "sf_played_regret", "sf_played_regret", "has_sf_played_regret",
        lambda v: np.float16(float(v)),
    ),
    ("prior_top1_index",  "prior_top1_index",   "has_prior_top1",        int),
    (
        "prior_top1_prob", "prior_top1_prob", "has_prior_top1_prob",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_sum", "future_sf_regret_sum", "has_future_sf_regret_sum",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_d95", "future_sf_regret_d95", "has_future_sf_regret_d95",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_d98", "future_sf_regret_d98", "has_future_sf_regret_d98",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_max", "future_sf_regret_max", "has_future_sf_regret_max",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_h4", "future_sf_regret_h4", "has_future_sf_regret_h4",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_h6", "future_sf_regret_h6", "has_future_sf_regret_h6",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_h12", "future_sf_regret_h12", "has_future_sf_regret_h12",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_h24", "future_sf_regret_h24", "has_future_sf_regret_h24",
        lambda v: np.float16(float(v)),
    ),
    (
        "future_sf_regret_h50", "future_sf_regret_h50", "has_future_sf_regret_h50",
        lambda v: np.float16(float(v)),
    ),
    ("future_sf_regret_count", "future_sf_regret_count", "has_future_sf_regret_count", int),
    ("moves_left",        "moves_left",     "has_moves_left",       lambda v: np.float16(float(v))),
    ("is_network_turn",   "is_network_turn","has_is_network_turn",  lambda v: 1 if bool(v) else 0),
    ("is_selfplay",       "is_selfplay",    "has_is_selfplay",      lambda v: 1 if bool(v) else 0),
    ("root_net_value",    "root_net_value", "has_root_net_value",   lambda v: np.float32(float(v))),
    ("root_survivor_q",   "root_survivor_q", "has_root_survivor_q", lambda v: np.float32(float(v))),
    ("root_node_q",       "root_node_q",    "has_root_node_q",      lambda v: np.float32(float(v))),
    ("root_start_visits", "root_start_visits", "has_root_start_visits", int),
    ("root_survivor_index", "root_survivor_index", "has_root_survivor", int),
    ("played_move_index", "played_move_index", "has_played_move",   int),
    ("search_budget",     "search_budget",  "has_search_budget",    int),
    ("root_prelude_visits", "root_prelude_visits", "has_root_prelude_visits", int),
)
_VECTOR_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("x_lc0_root",           "x_lc0_root",           "has_x_lc0_root"),
    ("relations",            "relations",            "has_relations"),
    ("sf_wdl",               "sf_wdl",               "has_sf_wdl"),
    ("sf_policy_target",     "sf_policy_target",     "has_sf_policy"),
    ("categorical_target",   "categorical_target",   "has_categorical"),
    ("policy_soft_target",   "policy_soft_target",   "has_policy_soft"),
    ("future_policy_target", "future_policy_target", "has_future"),
    ("sf_p0_policy_target",  "sf_p0_policy_target",  "has_sf_p0"),
    ("sf_p0_regret",         "sf_p0_regret",         "has_sf_p0_regret"),
    ("volatility_target",    "volatility_target",    "has_volatility"),
    ("sf_volatility_target", "sf_volatility_target", "has_sf_volatility"),
    ("search_wdl",           "search_wdl",           "has_search_wdl"),
    (SHORT_VALUE_FIELD,      SHORT_VALUE_FIELD,      SHORT_VALUE_FLAG),
)
# Integer-valued vector fields keep their exact dtype (the generic
# _VECTOR_FIELDS loop casts through float16, which corrupts ints > 2048).
# The root-statistics vectors ride here too: the loop casts to the field's own
# spec dtype (float32 for them), which is the exactness they need.
_INT_VECTOR_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("sf_multipv_raw", "sf_multipv_raw", "has_sf_multipv_raw"),
    ("sf_label_meta",  "sf_label_meta",  "has_sf_label_meta"),
    ("root_log_prior", "root_log_prior", "has_root_log_prior"),
    ("root_child_q",   "root_child_q",   "has_root_child_q"),
    ("root_child_visits", "root_child_visits", "has_root_child_visits"),
    ("root_net_wdl",   "root_net_wdl",   "has_root_net_wdl"),
)

_VECTOR_EXPLICIT_HAS_ATTRS: dict[str, str] = {
    "future_policy_target": "has_future",
    "sf_p0_policy_target": "has_sf_p0",
    "sf_p0_regret": "has_sf_p0_regret",
    "volatility_target": "has_volatility",
    "sf_volatility_target": "has_sf_volatility",
}


def _sample_has_vector_field(s: ReplaySample, src: str) -> bool:
    explicit = _VECTOR_EXPLICIT_HAS_ATTRS.get(src)
    if explicit is not None:
        flag = getattr(s, explicit, None)
        if flag is not None:
            return bool(flag)
    return getattr(s, src, None) is not None


def samples_to_arrays(samples: list[ReplaySample]) -> dict[str, np.ndarray]:
    if not samples:
        raise ValueError("cannot serialize empty shard")
    n = len(samples)
    policy_size = int(np.asarray(samples[0].policy_target).shape[0])

    arrs: dict[str, np.ndarray] = {
        "x": np.stack([s.x for s in samples], axis=0, dtype=np.float16),
        "policy_target": np.stack(
            [s.policy_target for s in samples], axis=0, dtype=np.float16,
        ),
        "wdl_target": np.array([int(s.wdl_target) for s in samples], dtype=np.int8),
        "priority": np.array([float(getattr(s, "priority", 1.0)) for s in samples], dtype=np.float32),
        "has_policy": _u8(np.array(
            [1 if getattr(s, "has_policy", True) else 0 for s in samples], dtype=np.uint8,
        )),
    }
    history_values = [
        str(v)
        for s in samples
        if (v := getattr(s, "input_history_encoding", None)) is not None and str(v)
    ]
    if history_values:
        first_history = history_values[0]
        if len(history_values) != n or any(v != first_history for v in history_values[1:]):
            raise ValueError("mixed ReplaySample input_history_encoding values")
        arrs[INPUT_HISTORY_ENCODING_ARRAY_KEY] = np.asarray(first_history)
    # history_rep_fix is replay identity (same encoding name, different
    # planes). Always materialized — absent on a sample provably means off —
    # so the buffer's scalar-metadata merge can hard-fail on mixed chunks.
    rep_fix_values = {bool(getattr(s, "history_rep_fix", False)) for s in samples}
    if len(rep_fix_values) > 1:
        raise ValueError("mixed ReplaySample history_rep_fix values")
    arrs[HISTORY_REP_FIX_ARRAY_KEY] = np.asarray(
        "true" if (rep_fix_values and rep_fix_values.pop()) else "false"
    )
    x_planes = int(arrs["x"].shape[1])
    for spec in _OPTIONAL_FIELD_SPECS:
        arrs[spec.flag] = np.zeros((n,), dtype=np.uint8)
        # Skip the (often policy-sized) dense allocation when no sample carries
        # the field. A default-off optional field (e.g. sf_p0_policy_target)
        # otherwise allocates a full N*policy_size zero array per batch only to
        # be dropped — prune_storage_arrays (run by every writer, incl. inside
        # save_local_shard_arrays) and the loader both tolerate a missing dense
        # array, keying presence off the flag. The populate loops below only
        # write arrs[spec.arr] when a sample's value is not None (=> allocated).
        # A row without a value keeps the schema's default. For `is_network_turn`
        # that is 1: the losses read the value and not the flag, so a 0 would
        # drop an untagged row from every loss.
        if any(getattr(s, spec.arr, None) is not None for s in samples):
            arrs[spec.arr] = zeros_for_storage_field(
                spec.arr, n=n, x_planes=x_planes, policy_size=policy_size,
            )

    for i, s in enumerate(samples):
        for src, target, has, cast in _SCALAR_FIELDS:
            v = getattr(s, src, None)
            if v is not None:
                arrs[target][i] = cast(v)  # pyright: ignore[reportCallIssue]
                arrs[has][i] = 1
        for src, target, has in _VECTOR_FIELDS:
            v = getattr(s, src, None)
            if v is not None and _sample_has_vector_field(s, src):
                arrs[target][i] = np.asarray(v, dtype=np.float16)
                arrs[has][i] = 1
        for src, target, has in _INT_VECTOR_FIELDS:
            v = getattr(s, src, None)
            if v is not None:
                arrs[target][i] = np.asarray(v, dtype=arrs[target].dtype)
                arrs[has][i] = 1
        for mk, hk in zip(LEGAL_MASK_FIELDS, LEGAL_MASK_HAS_FIELDS, strict=True):
            v = getattr(s, mk, None)
            if v is not None:
                arrs[mk][i] = np.asarray(v, dtype=np.uint8)
                arrs[hk][i] = 1

    return arrs


def _shape_of(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is None:
        shape = np.asarray(value).shape
    return tuple(int(dim) for dim in shape)


def _dtype_of(value: Any) -> np.dtype:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        dtype = np.asarray(value).dtype
    return np.dtype(dtype)


def _declared_nbytes(value: Any) -> int:
    nbytes = int(_dtype_of(value).itemsize)
    for dim in _shape_of(value):
        nbytes *= int(dim)
    return int(nbytes)


def validate_array_declarations(
    arrs: dict[str, Any],
    *,
    max_positions: int | None = None,
    max_uncompressed_bytes: int | None = None,
) -> None:
    if "x" not in arrs or "policy_target" not in arrs or "wdl_target" not in arrs:
        raise ValueError("shard missing required fields")

    x_shape = _shape_of(arrs["x"])
    policy_shape = _shape_of(arrs["policy_target"])
    wdl_shape = _shape_of(arrs["wdl_target"])

    if len(x_shape) != 4:
        raise ValueError(f"x must be (N,C,8,8); got {x_shape}")
    if x_shape[-2:] != (8, 8):
        raise ValueError(f"x must end with (8,8); got {x_shape}")
    # Feature extensions may vary, but every replay input retains the complete
    # 112-plane LC0 base. Check declarations before any lazy array is decoded.
    if x_shape[1] < 112:
        raise ValueError(f"x must have at least 112 input planes; got {x_shape[1]}")
    if len(policy_shape) != 2:
        raise ValueError(f"policy_target must be (N,A); got {policy_shape}")
    if policy_shape[0] != x_shape[0]:
        raise ValueError("policy_target N mismatch")
    policy_size = int(policy_shape[1])
    if policy_size not in (int(POLICY_SIZE), int(COMPACT_POLICY_SIZE)):
        raise ValueError(
            f"policy_target A mismatch: expected {POLICY_SIZE} or {COMPACT_POLICY_SIZE}, "
            f"got {policy_shape[1]}",
        )
    _policy_metadata_from_arrays(arrs)
    if len(wdl_shape) != 1 or wdl_shape[0] != x_shape[0]:
        raise ValueError("wdl_target must be (N,) matching x")
    if "_policy_size" in arrs:
        declared_policy_sizes = np.asarray(arrs["_policy_size"])
        if np.any(declared_policy_sizes != policy_size):
            min_declared = int(np.min(declared_policy_sizes))
            max_declared = int(np.max(declared_policy_sizes))
            raise ValueError(
                f"_policy_size mismatch: attr range [{min_declared}, {max_declared}], "
                f"policy_target has {policy_size}",
            )
    n = int(x_shape[0])
    if max_positions is not None and int(max_positions) > 0 and n > int(max_positions):
        raise ValueError(f"shard has too many positions: {n} > {int(max_positions)}")
    if max_uncompressed_bytes is not None and int(max_uncompressed_bytes) > 0:
        total_bytes = sum(
            _declared_nbytes(value)
            for key, value in arrs.items()
            if not str(key).startswith("_")
        )
        if total_bytes > int(max_uncompressed_bytes):
            raise ValueError(
                f"shard declared uncompressed arrays too large: "
                f"{total_bytes} > {int(max_uncompressed_bytes)} bytes",
            )

    for spec in _OPTIONAL_FIELD_SPECS:
        if spec.flag in arrs and _shape_of(arrs[spec.flag]) != (n,):
            raise ValueError(f"{spec.flag} must be (N,) matching x")
        if spec.arr in arrs:
            if spec.arr == "x_lc0_root":
                expected_tail: tuple[int, ...] = (int(x_shape[1]), 8, 8)
            elif spec.arr in POLICY_SIZED_FIELDS:
                expected_tail = (policy_size,)
            else:
                expected_tail = spec.shape
            expected_shape = (n, *expected_tail)
            value_shape = _shape_of(arrs[spec.arr])
            if value_shape != expected_shape:
                raise ValueError(
                    f"{spec.arr} shape mismatch: expected {expected_shape}, got {value_shape}",
                )


def validate_active_optional_values_present(
    arrs: Mapping[str, Any], *, content: Collection[str] | None = None,
) -> None:
    """Reject active optional flags whose promised value array is absent.

    Declaration validation must remain metadata-only because upload callers
    apply their size limits only after the lazy loader returns. Exact-epoch
    planning needs the stronger content check before training, so scan orphan
    flags here in bounded slices instead of materializing a whole vector.
    ``content`` (None: every flag) limits the scan to the flags whose flag OR
    value is named in it -- a caller asking for the value alone must still learn
    that the flag promises one the shard does not hold; see :func:`validate_arrays`.
    """
    max_scan_rows = 65_536
    for spec in _OPTIONAL_FIELD_SPECS:
        if spec.flag not in arrs or spec.arr in arrs:
            continue
        if content is not None and spec.flag not in content and spec.arr not in content:
            continue
        flag = arrs[spec.flag]
        rows = int(_shape_of(flag)[0])
        raw_chunks = getattr(flag, "chunks", ())
        chunk_rows = (
            int(raw_chunks[0])
            if isinstance(raw_chunks, tuple) and raw_chunks
            else max_scan_rows
        )
        step = max(1, min(max_scan_rows, chunk_rows))
        for start in range(0, rows, step):
            if bool(np.any(np.asarray(flag[start : start + step]) != 0)):
                raise ValueError(f"{spec.flag} is set but {spec.arr} is missing")


def shard_meta_violations(meta: dict[str, Any], *, positions: int) -> list[str]:
    """Internal-consistency check on a shard's counter metadata.

    ⚑ WHY THIS EXISTS AT ALL. The arrays get incidental but strong protection:
    they are Blosc/zstd compressed, so a corrupt block fails to decompress,
    loudly. ``.zattrs`` is plain uncompressed JSON, where a flipped digit stays
    valid JSON with a wrong number. The least-protected channel feeds the most
    consequential consumer -- ``wins``/``draws``/``losses`` become the PID's
    curriculum winrate, which sets training difficulty.

    ⚑ WHAT THIS IS NOT. It is not authentication. A worker that wants to forge
    these numbers can forge a self-consistent set; nothing here stops that, and
    there is no trusted server-side source to check them against (the server
    never sees a game). It raises the cost of *silent* wrongness -- corruption,
    and forgery that does not bother to stay consistent -- and that is all it
    claims.

    Every predicate below is `<=` or `>= 0`, and each is satisfied by
    CONSTRUCTION rather than by observation of live data, so none can reject a
    legitimate shard:

    * ``w + d + l <= games``. NOT ``==``. `selfplay/finalize.py` increments
      ``w``/``d``/``l`` only when ``not is_sp`` (curriculum games, not
      selfplay) AND ``not source.startswith("fenlist")`` -- blind-spot seeds
      force the net onto the historically-losing seat, so they are systematic
      losses and are deliberately kept out of the PID's sample. Any shard
      containing selfplay or seeded games has a STRICT inequality here, which
      is why the obvious equality would reject nearly every real shard.
    * ``selfplay_games + curriculum_games <= games`` -- same reasoning, kept
      as `<=` rather than `==` so a future third game source cannot turn this
      into an ingest outage.
    * per-source subsets (adjudicated, draws, checkmate/stalemate) ``<=``
      their parent count.
    * every counter ``>= 0``. A negative games count is meaningless and would
      corrupt the accumulator totals it is summed into.

    ⚑ ``positions`` is the SERVER's own count (``shard_arrs["x"].shape[0]``),
    not the uploader's. Deliberately NOT compared against ``games``: diff-focus
    filtering can drop every position of a game, so ``games > positions`` is
    legitimate. That predicate looks obvious and is wrong -- it is named here
    so it does not get "fixed" back in.

    Returns a list of human-readable violations; empty means consistent.
    """
    def _int(key: str) -> int | None:
        if key not in meta:
            return None
        try:
            return int(meta[key])
        except (TypeError, ValueError):
            return None

    out: list[str] = []
    counters = (
        "games", "wins", "draws", "losses", "positions", "total_game_plies",
        "adjudicated_games", "tb_adjudicated_games", "total_draw_games",
        "selfplay_games", "selfplay_adjudicated_games", "selfplay_draw_games",
        "curriculum_games", "curriculum_adjudicated_games", "curriculum_draw_games",
        "checkmate_games", "stalemate_games", "plies_win", "plies_draw", "plies_loss",
    )
    values: dict[str, int] = {}
    for key in counters:
        v = _int(key)
        if v is None:
            continue
        values[key] = v
        if v < 0:
            out.append(f"{key}={v} is negative")

    games = values.get("games")
    if games is not None and games >= 0:
        wdl = [values.get(k) for k in ("wins", "draws", "losses")]
        if all(v is not None for v in wdl):
            total = sum(int(v) for v in wdl if v is not None)
            if total > games:
                out.append(
                    f"wins+draws+losses={total} exceeds games={games}",
                )
    # ⚑⚑ SUMMED ONLY WHERE THE CHILDREN PARTITION THE PARENT, AND ONLY ONE
    # GROUP DOES. `finalize.py` is `if is_sp: selfplay_games += 1 else:
    # curriculum_games += 1` -- a strict partition, so the sum is sound.
    #
    # NOTHING ELSE IS. The adjudication and draw counters OVERLAP: `if
    # was_adjudicated:` and `if result == "1/2-1/2":` are INDEPENDENT blocks
    # (`finalize.py:510-558`), so a single adjudicated draw increments
    # `selfplay_games`, `selfplay_adjudicated_games` AND `selfplay_draw_games`.
    # Summing the children then reads 1+1=2 > 1 and TERMINALLY REJECTS a
    # completely ordinary shard -- adjudicated draws are common, so this would
    # have been mass rejection of real selfplay, i.e. ingest to zero.
    #
    # I shipped exactly that and an independent review caught it. The lesson is
    # not "check the counters" but: a sum-of-children bound silently assumes a
    # partition, and every group here EXCEPT one is a set of overlapping tags
    # on the same game. Per-child `<=` assumes nothing.
        for parent, children in (
            ("games", ("selfplay_games", "curriculum_games")),
        ):
            p = values.get(parent)
            present = [values[c] for c in children if c in values]
            if p is None or len(present) != len(children):
                continue
            total = sum(present)
            if total > p:
                out.append(f"{'+'.join(children)}={total} exceeds {parent}={p}")

        for parent, child in (
            ("games", "adjudicated_games"),
            ("games", "tb_adjudicated_games"),
            ("games", "total_draw_games"),
            ("games", "checkmate_games"),
            ("games", "stalemate_games"),
            ("selfplay_games", "selfplay_adjudicated_games"),
            ("selfplay_games", "selfplay_draw_games"),
            ("curriculum_games", "curriculum_adjudicated_games"),
            ("curriculum_games", "curriculum_draw_games"),
        ):
            p = values.get(parent)
            c_val = values.get(child)
            if p is None or c_val is None:
                continue
            if c_val > p:
                out.append(f"{child}={c_val} exceeds {parent}={p}")

    declared_positions = values.get("positions")
    if declared_positions is not None and declared_positions != int(positions):
    # The server counted the rows itself. A mismatch means the counter and the
    # arrays disagree -- exactly the flipped-digit case, and the one predicate
    # here with a genuinely trusted right-hand side.
        out.append(
            f"positions={declared_positions} disagrees with the "
            f"{int(positions)} rows actually present",
        )
    return out


_F16_EXPONENT = np.uint16(0x7C00)
_FINITE_SCAN = 1 << 20


def all_finite(a: np.ndarray) -> bool:
    """``np.isfinite(a).all()``. A float16 value is NaN/Inf exactly when its five exponent bits are all set, so float16
    arrays are scanned as bits in 1 Mi-element slices (several times faster than ``np.isfinite`` on float16, which
    has no vector loop, and without an array-sized temporary)."""
    a = np.asarray(a)
    if a.dtype != np.float16:
        return bool(np.isfinite(a).all())
    bits = np.ascontiguousarray(a).reshape(-1).view(np.uint16)
    for start in range(0, bits.size, _FINITE_SCAN):
        if bool(((bits[start:start + _FINITE_SCAN] & _F16_EXPONENT) == _F16_EXPONENT).any()):
            return False
    return True


def validate_arrays(arrs: dict[str, Any], *, content: Collection[str] | None = None) -> None:
    """Declaration (shape/dtype) checks on every array, then content checks.

    ``content=None`` checks the content of every array. Otherwise only the
    content checks that read a field named in ``content`` run -- every one of
    them, with the flag arrays they need read as well; ``content`` may name
    fields the shard lacks (the orphan-flag scan uses them) -- and ``arrs`` may hold
    lazy (zarr) arrays for the other fields: those are only asked for their
    shape and dtype, never decoded. This is the lean read of
    ``collect.gather_rows`` / ``collect.load_shard``, which decode only the
    fields they return.
    """
    validate_array_declarations(arrs)

    def checked(name: str) -> bool:
        return content is None or name in content

    policy_shape = _shape_of(arrs["policy_target"])
    policy_size = int(policy_shape[1])
    n = int(_shape_of(arrs["x"])[0])
    x_planes = int(_shape_of(arrs["x"])[1])
    for name in _INTEGER_STORAGE_FIELDS:
        if name in arrs and checked(name) and _dtype_of(arrs[name]).kind == "f":
            value = np.asarray(arrs[name])
            if not (np.isfinite(value) & (value == np.trunc(value))).all():
                raise ValueError(f"{name} must hold whole numbers; got other {value.dtype} values")
    if checked("x"):
        x = np.asarray(arrs["x"])
        if not all_finite(x):
            raise ValueError("x contains NaN/Inf")
    if checked("policy_target"):
        policy = np.asarray(arrs["policy_target"])
        if not all_finite(policy):
            raise ValueError("policy_target contains NaN/Inf")
        if (policy < -1e-6).any():
            raise ValueError("policy_target contains negative values")
      # fp32 accumulation of fp16 inputs is plenty for a non-positive-sum check
      # and avoids a full f64 upcast (~2x faster, half the memory on f16 shards).
        row_sums = policy.sum(axis=1, dtype=np.float32)
        if (row_sums <= 0).any():
            raise ValueError("policy_target has rows with non-positive sum")
    if checked("wdl_target"):
        wdl_i = np.asarray(arrs["wdl_target"]).astype(np.int64, copy=False)
        if ((wdl_i < 0) | (wdl_i > 2)).any():
            raise ValueError("wdl_target out of range")

    validate_active_optional_values_present(arrs, content=content)
    for value_name, flag_name in POLICY_INDEX_FIELDS:
        if value_name not in arrs or not checked(value_name):
            continue
        idx = np.asarray(arrs[value_name]).astype(np.int64, copy=False)
        if idx.shape != (n,):
            raise ValueError(f"{value_name} must be (N,) matching x")
        if flag_name in arrs:
            active_rows = np.asarray(arrs[flag_name]) != 0
        else:
            active_rows = np.ones((n,), dtype=np.bool_)
        if np.any(active_rows):
            active_idx = idx[active_rows]
            if ((active_idx < 0) | (active_idx >= policy_size)).any():
                raise ValueError(
                    f"{value_name} active rows out of range for policy width {policy_size}",
                )
    for spec in _OPTIONAL_FIELD_SPECS:
        flag_present = spec.flag in arrs
        value_present = spec.arr in arrs

        if flag_present and checked(spec.flag):
            flag = np.asarray(arrs[spec.flag])
            if flag.ndim != 1 or flag.shape[0] != n:
                raise ValueError(f"{spec.flag} must be (N,) matching x")

        if value_present and checked(spec.arr):
            value = np.asarray(arrs[spec.arr])
            if spec.arr == "x_lc0_root":
                expected_tail: tuple[int, ...] = (x_planes, 8, 8)
            elif spec.arr in POLICY_SIZED_FIELDS:
                expected_tail = (policy_size,)
            else:
                expected_tail = spec.shape
            expected_shape = (n, *expected_tail)
            if value.shape != expected_shape:
                raise ValueError(
                    f"{spec.arr} shape mismatch: expected {expected_shape}, got {value.shape}",
                )
            if np.issubdtype(value.dtype, np.floating) and not all_finite(value):
                raise ValueError(f"{spec.arr} contains NaN/Inf")
            if spec.arr in _OPTIONAL_DISTRIBUTION_FIELDS and flag_present:
                active_rows = np.asarray(arrs[spec.flag]) != 0
                if np.any(active_rows):
                    active_value = value[active_rows]
                    if (active_value < -1e-6).any():
                        raise ValueError(f"{spec.arr} active rows contain negative values")
                    row_sums = active_value.sum(axis=tuple(range(1, active_value.ndim)), dtype=np.float32)
                    if (row_sums <= 0).any():
                        raise ValueError(f"{spec.arr} active rows have non-positive sum")

def arrays_to_samples(arrs: dict[str, np.ndarray]) -> list[ReplaySample]:
    validate_arrays(arrs)

    x = np.asarray(arrs["x"])
    policy = np.asarray(arrs["policy_target"])
    wdl = np.asarray(arrs["wdl_target"]).astype(np.int64, copy=False)
    n = int(x.shape[0])

    priority = np.asarray(arrs.get("priority", np.ones((n,), dtype=np.float32)), dtype=np.float32)
    has_policy = np.asarray(arrs.get("has_policy", np.ones((n,), dtype=np.uint8)), dtype=np.uint8)
    input_history = np.asarray(arrs.get(INPUT_HISTORY_ENCODING_ARRAY_KEY, np.asarray("")))
    if input_history.ndim not in (0, 1):
        raise ValueError(f"{INPUT_HISTORY_ENCODING_ARRAY_KEY} must be scalar or (N,)")
    if input_history.ndim == 1 and input_history.shape != (n,):
        raise ValueError(f"{INPUT_HISTORY_ENCODING_ARRAY_KEY} must be scalar or (N,)")
    rep_fix_flag = history_rep_fix_from_arrays(arrs)

    opt: dict[str, np.ndarray] = {}
    for spec in _OPTIONAL_FIELD_SPECS:
        flag = np.asarray(arrs.get(spec.flag, np.zeros((n,), dtype=np.uint8)), dtype=np.uint8)
        opt[spec.flag] = flag
        # The per-sample loop only reads ``opt[spec.arr]`` inside ``if flag[i]``,
        # so when the shard omits the dense array AND no row is active, skip the
        # (often policy-sized) zero allocation entirely — a default-off optional
        # field (e.g. sf_p0_policy_target) otherwise zero-fills N*policy_size f16
        # per read just to never touch it. Synthesize zeros only if a row is
        # active but the dense array is somehow missing.
        if spec.arr in arrs:
            opt[spec.arr] = np.asarray(arrs[spec.arr])
        elif flag.any():
            shape = (int(policy.shape[1]),) if spec.arr in POLICY_SIZED_FIELDS else spec.shape
            opt[spec.arr] = np.zeros((n, *shape), dtype=spec.dtype)

    out: list[ReplaySample] = []
    for i in range(n):
        s = ReplaySample(
            x=_copy_row(x, i),
            policy_target=_copy_row(policy, i),
            wdl_target=int(wdl[i]),
            priority=float(priority[i]),
            has_policy=bool(has_policy[i]),
        )
        hist_value = input_history.item() if input_history.ndim == 0 else input_history[i]
        if str(hist_value):
            s.input_history_encoding = str(hist_value)
        s.history_rep_fix = rep_fix_flag
        if opt["has_x_lc0_root"][i]:
            s.x_lc0_root = _copy_row(opt["x_lc0_root"], i)
        if opt["has_relations"][i]:
            s.relations = _copy_row(opt["relations"], i)
        if opt["has_priority_policy_kl"][i]:
            s.priority_policy_kl = float(opt["priority_policy_kl"][i])
        if opt["has_priority_q_delta"][i]:
            s.priority_q_delta = float(opt["priority_q_delta"][i])
        if opt["has_priority_sf_search_gap"][i]:
            s.priority_sf_search_gap = float(opt["priority_sf_search_gap"][i])
        if opt["has_game_id"][i]:
            s.game_id = int(opt["game_id"][i])
        if opt["has_ply_index"][i]:
            s.ply_index = int(opt["ply_index"][i])
        if opt["has_seed_id"][i]:
            s.seed_id = int(opt["seed_id"][i])
        if opt["has_seed_family_id"][i]:
            s.seed_family_id = int(opt["seed_family_id"][i])
        if opt["has_opening_source_code"][i]:
            s.opening_source_code = int(opt["opening_source_code"][i])
        if opt["has_sf_wdl"][i]:
            s.sf_wdl = _copy_row(opt["sf_wdl"], i)
        if opt["has_sf_multipv_raw"][i]:
            s.sf_multipv_raw = _copy_row(opt["sf_multipv_raw"], i)
        if opt["has_sf_label_meta"][i]:
            s.sf_label_meta = _copy_row(opt["sf_label_meta"], i)
        if opt["has_sf_move"][i]:
            s.sf_move_index = int(opt["sf_move_index"][i])
        if opt["has_sf_played_move"][i]:
            s.sf_played_move_index = int(opt["sf_played_move_index"][i])
        if opt["has_sf_played_rank"][i]:
            s.sf_played_rank = int(opt["sf_played_rank"][i])
        if opt["has_sf_played_regret"][i]:
            s.sf_played_regret = float(opt["sf_played_regret"][i])
        if opt["has_prior_top1"][i]:
            s.prior_top1_index = int(opt["prior_top1_index"][i])
        if opt["has_prior_top1_prob"][i]:
            s.prior_top1_prob = float(opt["prior_top1_prob"][i])
        if opt["has_future_sf_regret_sum"][i]:
            s.future_sf_regret_sum = float(opt["future_sf_regret_sum"][i])
        if opt["has_future_sf_regret_d95"][i]:
            s.future_sf_regret_d95 = float(opt["future_sf_regret_d95"][i])
        if opt["has_future_sf_regret_d98"][i]:
            s.future_sf_regret_d98 = float(opt["future_sf_regret_d98"][i])
        if opt["has_future_sf_regret_max"][i]:
            s.future_sf_regret_max = float(opt["future_sf_regret_max"][i])
        if opt["has_future_sf_regret_h4"][i]:
            s.future_sf_regret_h4 = float(opt["future_sf_regret_h4"][i])
        if opt["has_future_sf_regret_h6"][i]:
            s.future_sf_regret_h6 = float(opt["future_sf_regret_h6"][i])
        if opt["has_future_sf_regret_h12"][i]:
            s.future_sf_regret_h12 = float(opt["future_sf_regret_h12"][i])
        if opt["has_future_sf_regret_h24"][i]:
            s.future_sf_regret_h24 = float(opt["future_sf_regret_h24"][i])
        if opt["has_future_sf_regret_h50"][i]:
            s.future_sf_regret_h50 = float(opt["future_sf_regret_h50"][i])
        if opt["has_future_sf_regret_count"][i]:
            s.future_sf_regret_count = int(opt["future_sf_regret_count"][i])
        if opt["has_sf_policy"][i]:
            s.sf_policy_target = _copy_row(opt["sf_policy_target"], i)
        if opt["has_moves_left"][i]:
            s.moves_left = float(opt["moves_left"][i])
        if opt["has_is_network_turn"][i]:
            s.is_network_turn = bool(opt["is_network_turn"][i])
        if opt["has_is_selfplay"][i]:
            s.is_selfplay = bool(opt["is_selfplay"][i])
        if opt["has_categorical"][i]:
            s.categorical_target = _copy_row(opt["categorical_target"], i)
        if opt["has_policy_soft"][i]:
            s.policy_soft_target = _copy_row(opt["policy_soft_target"], i)
        if opt["has_future"][i]:
            s.future_policy_target = _copy_row(opt["future_policy_target"], i)
            s.has_future = True
        if opt["has_sf_p0"][i]:
            s.sf_p0_policy_target = _copy_row(opt["sf_p0_policy_target"], i)
            s.has_sf_p0 = True
        if opt["has_sf_p0_regret"][i]:
            s.sf_p0_regret = _copy_row(opt["sf_p0_regret"], i)
            s.has_sf_p0_regret = True
        if opt["has_volatility"][i]:
            s.volatility_target = _copy_row(opt["volatility_target"], i)
            s.has_volatility = True
        if opt["has_sf_volatility"][i]:
            s.sf_volatility_target = _copy_row(opt["sf_volatility_target"], i)
            s.has_sf_volatility = True
        if opt["has_search_wdl"][i]:
            s.search_wdl = _copy_row(opt["search_wdl"], i)
        if opt[SHORT_VALUE_FLAG][i]:
            s.short_value_target = _copy_row(opt[SHORT_VALUE_FIELD], i)
        for mk, hk in zip(LEGAL_MASK_FIELDS, LEGAL_MASK_HAS_FIELDS, strict=True):
            if opt[hk][i]:
                setattr(s, mk, _copy_row(opt[mk], i, dtype=np.uint8))
        for vk, hk in (("root_log_prior", "has_root_log_prior"), ("root_child_q", "has_root_child_q"),
                       ("root_child_visits", "has_root_child_visits"), ("root_net_wdl", "has_root_net_wdl")):
            if opt[hk][i]:
                setattr(s, vk, _copy_row(opt[vk], i, dtype=np.float32))
        for fk, hk in (("root_net_value", "has_root_net_value"), ("root_survivor_q", "has_root_survivor_q"),
                       ("root_node_q", "has_root_node_q")):
            if opt[hk][i]:
                setattr(s, fk, float(opt[fk][i]))
        for ik, hk in (("root_start_visits", "has_root_start_visits"), ("root_survivor_index", "has_root_survivor"),
                       ("played_move_index", "has_played_move"), ("search_budget", "has_search_budget"),
                       ("root_prelude_visits", "has_root_prelude_visits")):
            if opt[hk][i]:
                setattr(s, ik, int(opt[ik][i]))
        out.append(s)
    return out


def save_npz_arrays(
    path: str | Path,
    *,
    arrs: dict[str, np.ndarray],
    meta: ShardMeta | dict[str, Any] | None = None,
    compress: bool = True,
) -> Path:
    """Write dense *arrs* as a single-file ``.npz`` shard, atomically.

    The zarr writer (``save_local_shard_arrays``) is the production shard
    path and should stay that way; this exists for the callers that need
    ONE file rather than a directory — the bootstrap tooling and the holdout
    sidecar, which is copied by name alongside ``trainer.pt`` into salvage
    pools. ``load_shard_arrays`` reads both formats.

    ``preserve_suffix`` matters: ``numpy.savez`` appends ``.npz`` when the
    path does not already end in it, so the tmp name has to keep the suffix
    or the rename would chase a file that does not exist.
    """
    p = Path(path)
    stored = prune_storage_arrays(arrs)
    meta_json = json.dumps(_meta_with_policy(meta, arrs=stored), sort_keys=True)
    saver: Callable[..., Any] = np.savez_compressed if compress else np.savez
    atomic_write(
        p,
        lambda tmp: saver(str(tmp), **stored, meta_json=np.array(meta_json)),
        preserve_suffix=True,
    )
    return p


def save_npz(
    path: str | Path,
    *,
    samples: list[ReplaySample],
    meta: ShardMeta | dict[str, Any] | None = None,
    compress: bool = True,
) -> Path:
    """Write *samples* as a legacy ``.npz`` shard.

    Used by the bootstrap tooling (``scripts/generate_bootstrap.py`` /
    ``scripts/train_bootstrap.py``) only. The production pipeline writes
    zarr via ``save_local_shard_arrays``.
    """
    return save_npz_arrays(
        path, arrs=samples_to_arrays(samples), meta=meta, compress=compress,
    )


def _local_chunks(arr: np.ndarray) -> tuple[int, ...]:
    """512 rows a chunk, but one chunk for a field under 512 bytes a row.

    Every chunk is a file. Cutting flags of one byte a row into 512-row chunks
    made most of a shard's files, and every digest, copy and seal check pays by
    the file. Shards of either layout read the same: the chunk shape is in
    each array's own ``.zarray``.
    """
    rows = max(1, int(arr.shape[0]))
    row_bytes = int(arr.dtype.itemsize) * math.prod(arr.shape[1:])
    return (rows if row_bytes < 512 else min(rows, 512), *arr.shape[1:])


def save_local_shard_arrays(
    path: str | Path,
    *,
    arrs: dict[str, np.ndarray],
    meta: ShardMeta | dict[str, Any] | None = None,
) -> Path:
    """Write a directory Zarr shard and a dense producer seal.

    The seal, including its manifest-byte cap and its final store-key cap, is
    checked before the existing delete-then-rename. A refusal removes the
    temporary directory and leaves an existing destination in place. See
    ``directory_seal``. A shard with neither the manifest nor the per-array
    attribute stays on the legacy fill path and is not claimed to be validated.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stored = prune_storage_arrays(arrs)
  # Write to a temp path then atomic-rename to avoid races with concurrent
  # readers/writers that can cause "Directory not empty" on rmtree.
  # Prefix matches the ingest-side tmp filter (_is_tmp_shard_name) so a
  # crashed-mid-write tmp dir isn't mistaken for a real shard on resume.
    tmp = p.with_name(f"._tmp_{os.getpid()}_{secrets.token_hex(8)}_{p.name}")
    try:
        g = zarr.open_group(str(tmp), mode="w")
        # _meta_with_policy promotes the encoding-identity markers (history
        # encoding, rep-fix) from the pruned arrays into attrs; prune preserves
        # those markers, so no separate fallback off the un-pruned arrs is
        # needed.
        attrs = _meta_with_policy(meta, arrs=stored)
        g.attrs.update(attrs)
        compressor = Blosc(cname="zstd", clevel=2, shuffle=Blosc.BITSHUFFLE)
        for name, value in stored.items():
            if str(name).startswith("_"):
                continue
            arr = np.asarray(value)
            g.create_dataset(name, data=arr, chunks=_local_chunks(arr), compressor=compressor, overwrite=True)
        write_directory_producer_seal(g)
  # Existing replace: remove old, rename new. The seal check above has
  # already finished; this gap is unchanged.
        if p.exists():
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        tmp.rename(p)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return p


@contextmanager
def open_shard_arrays(
    path: str | Path, *, lazy: bool = False, validate: bool = True,
    allow_target_overlay: bool = False, overlay_seal: BaseSeal | None = None,
) -> Generator[tuple[dict[str, Any], dict[str, Any]], None, None]:
    """Scope lazy archive arrays to an explicit owner; directory reads are unchanged."""
    from .packed_zarr import is_packed, open_store
    p = Path(path)
    if is_packed(p):
        if overlay_seal is not None:
            raise ValueError("packed ordinary shards cannot carry an overlay seal")
        with open_store(p) as store:
            yield _load_shard_arrays(p, lazy=lazy, validate=validate,
                                     allow_target_overlay=allow_target_overlay,
                                     overlay_seal=overlay_seal, _store=store)
    else:
        yield _load_shard_arrays(p, lazy=lazy, validate=validate,
                                 allow_target_overlay=allow_target_overlay,
                                 overlay_seal=overlay_seal)


def load_shard_arrays(
    path: str | Path, *, lazy: bool = False, validate: bool = True,
    allow_target_overlay: bool = False, overlay_seal: BaseSeal | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ordinary/qualified overlay shards; packed lazy reads require ownership.

    Use ``with open_shard_arrays(..., lazy=True)`` for packed Zarr declarations.
    Eager archives close before return, including on decoder/validation errors.
    """
    from .packed_zarr import is_packed
    if lazy and is_packed(Path(path)):
        raise ValueError("lazy packed Zarr requires the open_shard_arrays context")
    with open_shard_arrays(path, lazy=lazy, validate=validate,
                           allow_target_overlay=allow_target_overlay,
                           overlay_seal=overlay_seal) as result:
        return result


def load_npz_arrays(
    source: str | io.BytesIO, *, validate: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Decode an NPZ file or the exact snapshot whose digest was checked."""
    with np.load(source, allow_pickle=False) as z:
        arrs = {k: np.array(z[k], copy=False) for k in z.files if k != "meta_json"}
        meta_json = z["meta_json"].item() if "meta_json" in z.files else "{}"
    meta = json.loads(str(meta_json)) if meta_json else {}
    _attach_identity_meta_arrays(arrs, meta)
    _attach_policy_metadata(arrs, meta)
    if validate:
        validate_arrays(arrs)
    return arrs, meta


def _load_shard_arrays(
    path: str | Path,
    *,
    lazy: bool = False,
    validate: bool = True,
    allow_target_overlay: bool = False,
    overlay_seal: BaseSeal | None = None,
    _store: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a shard's arrays + meta, dispatching on suffix.

    Handles current ``.zarr`` shards (lazy or eager) and legacy ``.npz`` files
    (always eager). ``.npz`` support exists for the bootstrap pipeline and
    as a defensive read path for archival shards; the production writer is
    ``save_local_shard_arrays``.

    ``validate=False`` skips ``validate_arrays`` -- the content sanity pass
    (NaN/Inf, policy row sums, index ranges) AND, because it is the first thing
    ``validate_arrays`` calls, the ``validate_array_declarations`` shape/dtype
    pass with it. It does NOT skip ``_reject_unsafe_shard_codecs``, which is
    the untrusted-deserialization guard (issue #411) and runs before any chunk
    is decoded on every path. It also does not skip the directory producer
    seal: when the manifest or a per-array seal attribute is present, the
    check runs before fill decoding on both the lazy and eager paths. The
    seal compares raw ``.zarray`` bytes and the chunk-key inventory, then
    installs those bytes onto the opened arrays before fill decoding. It does
    not hash chunk payloads. Overlay loads skip it. A shard with neither the
    manifest nor the attribute keeps the legacy fill behavior and is not
    claimed to be validated.

    ⚑ DEFAULT True, AND THE DEFAULT IS THE POINT. Every other caller -- the
    server's upload handler, the boot-time pending-dir recovery, the inbox
    walk, the worker -- reads shards it did not just validate, and several of
    them read shards that arrived over the network. The one caller that opts
    out is ``DiskReplayBuffer``, which re-reads the SAME local shard ~19x per
    run and memoizes the verdict per (path, file count, total size, newest
    mtime); see ``DiskReplayBuffer._shard_validation_fingerprint``. Making
    this opt-out rather than a module-level cache keeps the weakening scoped
    to one buffer instance's own re-reads instead of applying it to readers
    whose first sight of a shard this is.
    """
    p = Path(path)
    if p.suffix == LEGACY_SHARD_SUFFIX:
        return load_npz_arrays(str(p), validate=validate)
    from .target_overlay import has_overlay, overlay_content_sha256, overlay_proxies, seal_for_overlay
    is_overlay = has_overlay(p)
    if is_overlay and not allow_target_overlay:
        raise ValueError("immutable target overlay requires explicit qualified exact-epoch opt-in")
    if overlay_seal is not None and not is_overlay:
        raise ValueError("overlay seal supplied for ordinary shard")
    if is_overlay and overlay_seal is None:
        overlay_seal = seal_for_overlay(p)
    overlay_before = overlay_content_sha256(p, seal=overlay_seal) if is_overlay else None
    # Ordinary directory and packed groups are sealed here. Overlay proxies are
    # not: policy ``.zattrs`` are copied from the base and are not a seal of the
    # overlay tree. ``group is None`` is that skip.
    group: Any = None
    if is_overlay:
        proxies, meta = overlay_proxies(p, _SHARD_FIELDS, seal=overlay_seal)
    else:
        group = zarr.open_group(_store if _store is not None else str(p), mode="r")
        meta = dict(group.attrs.asdict())
        proxies = {name: group[name] for name in _SHARD_FIELDS if name in group}
    # Untrusted-deserialization guard (issue #411): reject object dtypes and
    # non-allowlisted codecs BEFORE any chunk is decoded. This runs on BOTH the
    # lazy and eager path so every materialization sink -- the upload handler's
    # eager ``load_shard_arrays``, the boot-time ``_scan_pending_dir`` recovery
    # load (which does NOT do a lazy pre-pass), and the inbox walk behind
    # ``_queued_games_by_model`` -- is covered at the one chokepoint they share,
    # symmetric with the ``.npz`` ``allow_pickle=False`` above.
    #
    # ⚑ The proxy dict is built ONCE and both guarded and returned/materialized,
    # so the guard provably inspects the very objects that get decoded. Building
    # it twice would re-walk all ~89 `_SHARD_FIELDS` (measured +140% on the lazy
    # path, which is the hot one: replay_exchange, trainable_init startup, the
    # worker, and the inbox loop) and would let the two walks drift apart.
    _reject_unsafe_shard_codecs(proxies)
    if group is not None:
        # Rebinds ``proxies`` onto the approved .zarray bytes. The guard above
        # saw the metadata from open; decode uses the cache after this call,
        # so the same guard runs on those objects again.
        verify_directory_producer_seal(group, proxies)
        _reject_unsafe_shard_codecs(proxies)
    if lazy:
        arrs: dict[str, Any] = proxies
        _attach_identity_meta_arrays(arrs, meta)
        _attach_policy_metadata(arrs, meta)
        validate_array_declarations(arrs)
        if is_overlay and overlay_content_sha256(p, seal=overlay_seal) != overlay_before:
            raise ValueError("overlay changed while loading declarations")
        return arrs, meta
    arrs = {name: np.asarray(value) for name, value in proxies.items()}
    _attach_identity_meta_arrays(arrs, meta)
    _attach_policy_metadata(arrs, meta)
    if validate:
        validate_arrays(arrs)
    if is_overlay and overlay_content_sha256(p, seal=overlay_seal) != overlay_before:
        raise ValueError("overlay changed during decode")
    return arrs, meta


def load_npz(path: str | Path) -> tuple[list[ReplaySample], dict[str, Any]]:
    """Read a legacy ``.npz`` shard into ``ReplaySample`` objects.

    Used by ``scripts/train_bootstrap.py``; prefer ``load_shard_arrays`` for
    everything else.
    """
    arrs, meta = load_shard_arrays(path)
    return arrays_to_samples(arrs), meta
