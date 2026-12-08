"""Run one network turn for a batch of network-assigned slots.

The C fast paths (``batch_encode_146``, ``batch_process_ply``) consume
plain Python lists of ``CBoard`` objects + numpy arrays by reference.
``temperature_resample`` is still a required C symbol (in
``ext_check.REQUIRED_SYMBOLS`` and probed by ``selfplay/state.py``; the
``scripts/core_finite_collect.py`` gate depends on that requirement, so keep
it), but nothing in selfplay calls it since the PUCT retirement (2026-11-14):
temperature resampling is Python-only. The zero-copy inplace path writes
into the evaluator's pinned buffer. Torch-compile shape-stability
buckets are kept as a module constant so the evaluator sees a stable
set of batch shapes.

``_run_mcts_group`` is nested inside ``run_network_turn`` so it can
capture the large local pol/wdl logit matrices without a parameter
explosion.
"""

from __future__ import annotations

import math
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import chess
import numpy as np

from chess_anti_engine.encoding import check_encode_buffer_planes, input_plane_count
from chess_anti_engine.ext_check import refuse_fallback
from chess_anti_engine.mcts._mcts_tree import (
    SWDL_DRAW_NET_RAW,
    SWDL_DRAW_PARAMETRIC_Q,
    batch_compute_relations,
)
from chess_anti_engine.encoding.features import extra_feature_plane_count
from chess_anti_engine.encoding import encode_position
from chess_anti_engine.encoding.cboard_encode import encode_cboard, encode_cboard_batch
from chess_anti_engine.encoding.lc0 import (
    LC0_HISTORY_ROOT,
    LC0_HISTORY_ROOT_LEGACY_META,
    c_input_history_mode,
    normalize_lc0_history_encoding,
    uses_lc0_root_history,
)
from chess_anti_engine.mcts import GumbelConfig
from chess_anti_engine.mcts.gumbel import (
    run_gumbel_root_many,
    volatility_search_enabled,
    warn_volatility_python_path,
)
from chess_anti_engine.mcts.sampling import sample_action_with_temperature
from chess_anti_engine.mcts.solved_root import SolvedRootWitnessUnavailable

if TYPE_CHECKING:
    from chess_anti_engine.mcts.gumbel_c import RootSearchStats

# The ImportError text is kept: a refusal (manager._require_compiled_search
# and the dispatch below) names what actually failed to import.
try:
    from chess_anti_engine.mcts.gumbel_c import (
        run_gumbel_root_many_c as _run_gumbel_root_many_c,
    )
    _HAS_GUMBEL_C = True
    _GUMBEL_C_IMPORT_ERROR: str | None = None
except ImportError as _exc:
    _run_gumbel_root_many_c = None
    _HAS_GUMBEL_C = False
    _GUMBEL_C_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"

from chess_anti_engine.moves import (
    POLICY_SIZE,
    index_to_move,
    legal_move_mask,
    policy_batch_to_full_if_needed,
)
from chess_anti_engine.selfplay.state import (
    SOFT_RESIGN_CONSECUTIVE,
    SOFT_RESIGN_THRESHOLD,
    SelfplayState,
    _NetRecord,
)
from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
from chess_anti_engine.selfplay.resign import ResignTracker, resign_config_from_game
from chess_anti_engine.selfplay.strict_tb import replayed_history_board
from chess_anti_engine.selfplay.temperature import temperature_for_ply
from chess_anti_engine.stockfish.wdl import (
    SEARCH_WDL_DRAW_MODES,
    SEARCH_WDL_DRAW_NET_RAW,
    SEARCH_WDL_DRAW_PARAMETRIC_Q,
    q_to_wdl_parametric,
)


# torch.compile shape-stability buckets.
_ROOT_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 512)

# The ONE place the config string is turned into the C extension's int. Both
# ply paths route through it, so the Python fallback and the C fast path cannot
# end up disagreeing about which mode a config selects.
_SWDL_DRAW_MODE_TO_C: dict[str, int] = {
    SEARCH_WDL_DRAW_NET_RAW: SWDL_DRAW_NET_RAW,
    SEARCH_WDL_DRAW_PARAMETRIC_Q: SWDL_DRAW_PARAMETRIC_Q,
}


def _search_wdl_draw_mode(game: GameConfig) -> str:
    """The configured search_wdl draw mode, validated.

    ``getattr`` because a resumed session can carry a ``GameConfig`` pickled
    before the field existed; the fallback is the production construction, so
    an old record keeps its old semantics. An unrecognised string is a hard
    error rather than a silent fallback -- ``GameConfig.__post_init__`` already
    refuses one, and this is the second gate for the paths that build a config
    some other way (tests, tools).
    """
    mode = str(getattr(game, "search_wdl_draw_mode", SEARCH_WDL_DRAW_NET_RAW))
    if mode not in SEARCH_WDL_DRAW_MODES:
        raise ValueError(
            f"search_wdl_draw_mode must be one of {list(SEARCH_WDL_DRAW_MODES)}, "
            f"got {mode!r}",
        )
    return mode


def _batch_encoder_pair(state: SelfplayState):
    hist_enc = normalize_lc0_history_encoding(state.game.input_history_encoding)
    if hist_enc == LC0_HISTORY_ROOT_LEGACY_META:
        return state.batch_enc_146_lc0_root_legacy_meta, state.batch_enc_146_lc0_root_legacy_meta_bf16
    if uses_lc0_root_history(hist_enc):
        return state.batch_enc_146_lc0_root, state.batch_enc_146_lc0_root_bf16
    return state.batch_enc_146, state.batch_enc_146_bf16


def _check_root_buffer(buf: np.ndarray, state: SelfplayState, kind: str) -> None:
    """The evaluator's pinned buffer must carry the game config's plane count.

    On this branch the plane count comes from the evaluator/model; on the
    ``np.empty`` branch below it comes from ``state.game.input_extra_features``.
    The C batch encoder reads the feature version off the buffer and never sees
    the config, so a disagreement encodes a different layout at one batch size
    and not the other, silently (encoding audit E4). This is the selfplay
    production path: every training row is written from these planes.
    """
    check_encode_buffer_planes(
        buf, state.game.input_extra_features,
        where=f"selfplay root inplace ({kind})",
    )


def _padded_batch_size(bsz: int) -> int:
    """Round ``bsz`` up to the next torch.compile-friendly bucket."""
    for b in _ROOT_BUCKETS:
        if b >= bsz:
            return b
    return bsz


def _root_submit_size(eval_impl: Any, bsz: int, *, use_inplace: bool) -> int:
    """Row count to submit for one root evaluation.

    In-process evaluators run the caller's exact shape: ``DirectGPUEvaluator``
    forwards ``bsz`` straight into the compiled graph, and the AOT packages key
    on an exact bucket. Handing them a raw ``bsz`` costs a recompile (or an AOT
    miss) per distinct size, so those paths must keep the ``_ROOT_BUCKETS``
    floor.

    Broker clients are the opposite case. They own no graph, and the broker
    re-pads the *coalesced* total across all slots (``_compiled_padded_batch_size``
    in ``inference.py``) before it forwards, so client-side padding buys no
    shape stability at all — it only inflates the shared-memory write, the H2D
    copy and the rows in the forward. Such evaluators declare
    ``pads_batches_internally`` and get exactly ``bsz`` rows.

    This matters because production selfplay is Stockfish-bound: with ~1
    runnable game per network turn, the 32-row floor was 26.9% of every row the
    clients submitted in that regime (7.6% row-weighted across a full window
    that also covers the high-concurrency ramp; measured 2026-07-27).
    """
    if not use_inplace and bool(getattr(eval_impl, "pads_batches_internally", False)):
        return bsz
    return _padded_batch_size(bsz)


def _temperature_clock(state: SelfplayState, slot: int) -> int:
    """The step the move-temperature schedule is evaluated at for ``slot``.

    Default: the board's 1-based fullmove number. With
    ``TemperatureConfig.schedule_plies_from_start``: plies played since the
    slot's starting position (0 on the first move after the opening book).
    """
    ply = int(state.cboards[slot].ply)
    if not bool(getattr(state.temp, "schedule_plies_from_start", False)):
        return ply // 2 + 1
    return max(0, ply - int(state.starting_ply_arr[slot]))


def _resample_actions_with_temperature(
    probs_list: list[np.ndarray],
    actions: list[int],
    temps: list[float],
    rng: np.random.Generator,
    per_game_rng: Sequence[np.random.Generator] | None = None,
) -> None:
    """Apply final move temperature to Gumbel search policies in-place.

    Gumbel's temperature-0 action is the sequential-halving survivor, not the
    argmax of the returned improved policy, so a temperature <= 0 keeps the
    survivor and only a positive temperature resamples (falling back to the
    survivor when the policy is degenerate). The PUCT variant (argmax at
    temperature 0, and the C ``temperature_resample`` helper that treated
    t == 1 as a no-op because PUCT had already sampled) went with the selfplay
    PUCT search on 2026-11-14.
    """
    temps_arr = np.array(temps, dtype=np.float64)
    need_resample = temps_arr > 0.0
    if not need_resample.any():
        return

    p_stack = np.stack(probs_list)  # (G, 4672)
    for gi in need_resample.nonzero()[0]:
        p = p_stack[gi]
        t = float(temps_arr[gi])
        legal = np.flatnonzero(p > 0)
        if len(legal) == 0:
            continue
        matches = np.flatnonzero(legal == int(actions[gi]))
        fallback_idx = int(matches[0]) if matches.size else 0
        actions[gi] = sample_action_with_temperature(
            rng if per_game_rng is None else per_game_rng[gi],
            legal,
            p[legal],
            t,
            argmax_idx=fallback_idx,
        )


def _refresh_gumbel_action_diag(
    diag: dict[str, float] | None,
    probs: np.ndarray,
    action: int,
) -> dict[str, float] | None:
    """Update action-dependent diagnostics after final temperature resampling."""
    if diag is None:
        return None
    p = np.asarray(probs, dtype=np.float64)
    legal = np.flatnonzero(p > 0.0)
    if legal.size == 0:
        return diag
    legal_p = np.maximum(p[legal], 0.0)
    total = float(legal_p.sum(dtype=np.float64))
    if total <= 0.0 or not math.isfinite(total):
        return diag
    legal_p = legal_p / total
    top_action = int(legal[int(np.argmax(legal_p))])
    out = dict(diag)
    out["action_prob"] = max(0.0, float(p[int(action)])) if 0 <= int(action) < p.shape[0] else 0.0
    out["argmax_is_action"] = 1.0 if top_action == int(action) else 0.0
    return out


def _scheduled_scale(
    *,
    start: float,
    after: float,
    decay_start: int,
    decay_moves: int,
    move_number: int,
) -> float:
    if decay_start <= 0 or decay_moves <= 0 or move_number < decay_start:
        return start
    if move_number >= decay_start + decay_moves:
        return after
    frac = float(move_number - decay_start) / float(decay_moves)
    return start + (after - start) * frac


def _scheduled_gumbel_scale(search, *, move_number: int, curriculum: bool = False) -> float:
    if curriculum:
        return _scheduled_scale(
            start=float(search.curriculum_gumbel_scale),
            after=float(search.curriculum_gumbel_scale_after),
            decay_start=int(search.curriculum_gumbel_scale_decay_start_move),
            decay_moves=int(search.curriculum_gumbel_scale_decay_moves),
            move_number=move_number,
        )
    return _scheduled_scale(
        start=float(search.gumbel_scale),
        after=float(search.gumbel_scale_after),
        decay_start=int(search.gumbel_scale_decay_start_move),
        decay_moves=int(search.gumbel_scale_decay_moves),
        move_number=move_number,
    )


def build_selfplay_gumbel_config(
    *, search: SearchConfig, game: GameConfig, simulations: int,
) -> GumbelConfig:
    """The SearchConfig -> GumbelConfig mapping production selfplay searches with.

    Module-level and public on purpose. It used to be an inline expression
    inside ``run_network_turn._run_mcts_group``, which is a closure inside a
    600-line function: nothing outside could call it, so every test of "does
    this knob reach the search" had to read the SOURCE instead of running it.
    An AST test cannot tell a wired field from one assigned to a constant, and
    "accepted then silently ignored" is this codebase's signature defect. With
    the mapping addressable, a test can build the config the production path
    builds and watch a real search change.
    """
    return GumbelConfig(
        simulations=int(simulations),
        topk=int(search.gumbel_topk),
        temperature=0.0,
        policy_temp=float(search.gumbel_policy_temp),
        c_scale=float(search.gumbel_c_scale),
        c_visit=float(search.gumbel_c_visit),
        target_max_visit_cap=int(search.gumbel_target_max_visit_cap),
        target_untempered_prior=bool(search.gumbel_target_untempered_prior),
        target_q_rescale=bool(search.gumbel_target_q_rescale),
        root_full_width=bool(search.gumbel_root_full_width),
        repetition_draw=str(search.gumbel_repetition_draw),
        q_spread_floor=float(search.gumbel_q_spread_floor),
        add_noise=True,
        gumbel_scale=1.0,
        input_history_encoding=game.input_history_encoding,
        input_extra_features=game.input_extra_features,
        policy_encoding=game.policy_encoding,
        compute_relations=bool(game.record_relations),
        volatility_q_scale=float(search.volatility_q_scale),
        volatility_fpu=float(search.volatility_fpu),
        volatility_anchor=float(search.volatility_anchor),
    )


@dataclass(frozen=True)
class SelfplaySearchShape:
    """EVERY config-derived argument the selfplay search runner is handed.

    ⚑ ``GumbelConfig`` is not that set, and believing it was is a measured
    defect. ``gumbel_vloss_weight`` and ``gumbel_target_batch`` are read off
    the selfplay ``SearchConfig`` and passed to the C runner as ordinary
    keyword arguments — there are no such ``GumbelConfig`` fields — so an
    instrument that certifies itself "field-complete over ``GumbelConfig``"
    is blind to two knobs that change the search, and therefore the stored
    target, by construction. (``chess_anti_engine/uci/search.py`` records the
    same class: every arena before 2026-07-28 silently ran ``vloss_weight=0``
    while production ran 1.)

    So the certifiable boundary is this object, not the dataclass one level
    inside it, and production selfplay builds the runner's arguments FROM it
    (``runner_kwargs`` below) rather than assembling them beside it, which is
    what makes "field-complete over ``SelfplaySearchShape``" a claim about the
    consumer instead of a claim about a hand-drawn dataclass.

    ⚑ WHAT IS PINNED, EXACTLY — because an earlier revision of this docstring
    claimed "a knob has to pass through here to reach production at all" and
    the test behind it did not enforce that. It enforced only that no argument
    was spelled ``search.*``, which a config value routed through ``state.game``
    walks straight past (measured: ``allow_terminal_root_shortcuts=
    bool(state.game.syzygy_in_search)`` survived 120 tests). The claim is now
    true because ``tests/test_production_shape_guard.py`` pins the call site's
    NON-shape arguments as an exhaustive whitelist with a reason each: a new
    argument fails until someone decides whether it is config or runtime.

    What is deliberately NOT here, and is therefore on that whitelist:

    * ``per_game_add_noise`` / ``per_game_gumbel_scale`` — per-PLY schedules
      (``_scheduled_gumbel_scale``), not scalars. A single value cannot
      represent them, so an instrument that wants to match production's root
      noise has to say what it does about the schedule rather than compare a
      field.
    * the ``tb_probe`` gate. The prober is a runtime object, but the gate
      ``game.syzygy_in_search`` IS config and reaches the runner beside this
      object. It is value-compared by a different instrument
      (``audit_targets.AUDIT_DIRECT_CONFIG_KEYS``) rather than left uncovered.

    ``chess_anti_engine/eval/production_shape.py`` names both gaps explicitly
    in ``SHAPE_COVERAGE_NOTE`` instead of implying coverage it does not have.
    """

    cfg: GumbelConfig
    target_batch: int
    vloss_weight: int

    def runner_kwargs(self) -> dict[str, Any]:
        """The config-derived keyword arguments for ``run_gumbel_root_many_c``.

        Production unpacks this. That is the whole mechanism: a new
        config-derived runner argument added beside the unpack instead of
        inside this shape is caught by
        ``tests/test_production_shape_guard.py``'s call-site pin, because the
        call site is then no longer sourced entirely from one object.
        """
        return {
            "cfg": self.cfg,
            "target_batch": int(self.target_batch),
            "vloss_weight": int(self.vloss_weight),
        }


def build_selfplay_search_shape(
    *, search: SearchConfig, game: GameConfig, simulations: int,
) -> SelfplaySearchShape:
    """The complete search shape production selfplay hands its runner.

    Thin by design: it is the one place the ``GumbelConfig`` half and the
    two runner-argument knobs are assembled together, so "what production
    searches with" has a single addressable answer.
    """
    return SelfplaySearchShape(
        cfg=build_selfplay_gumbel_config(
            search=search, game=game, simulations=int(simulations),
        ),
        target_batch=int(search.gumbel_target_batch),
        vloss_weight=int(search.gumbel_vloss_weight),
    )


def _draw_is_full(
    rng: np.random.Generator,
    net_idxs: list[int],
    *,
    playout_cap_fraction: float,
    pair_fraction: float,
    force_flags: list[bool],
    per_game_rng: Sequence[np.random.Generator] | None = None,
) -> np.ndarray:
    """Full/fast schedule, optionally forcing consecutive full-ply PAIRS.

    pair_fraction=0 reproduces the historical iid draw bit-for-bit-in-law.
    With pair_fraction p, each base full forces the slot's NEXT net turn full
    with probability p (forced follow-ups never chain). Base fulls fire at
    r = f / (1 + p*(1-f)) — the stationary-corrected rate (forced turns
    displace base-draw opportunities), so the expected full fraction — and
    the SF-label volume — stays exactly f = playout_cap_fraction. At p=1,
    f=0.25 the sf_p0 teacher adjacency P(ply t-1 full | ply t full) rises
    ~0.25 -> ~0.57 (the one-ply label shift needs ply t-1 full; see
    finalize's sf_p0 block).
    """
    n = len(net_idxs)
    if per_game_rng is not None:
        # One draw (two with pairs) from each game's own stream, so a game's
        # schedule does not depend on the other games of the batch.
        draws = np.asarray([g.random() for g in per_game_rng], dtype=np.float64)
        if pair_fraction <= 0.0:
            return draws < float(playout_cap_fraction)
        pair_draws = np.asarray([g.random() for g in per_game_rng], dtype=np.float64)
    else:
        if pair_fraction <= 0.0:
            return rng.random(size=n) < float(playout_cap_fraction)
        draws = rng.random(size=n)
        pair_draws = rng.random(size=n)
    p_pair = min(1.0, float(pair_fraction))
    f = float(playout_cap_fraction)
    base_rate = f / (1.0 + p_pair * (1.0 - f))
    out = np.zeros(n, dtype=bool)
    for j, idx in enumerate(net_idxs):
        if force_flags[idx]:
            out[j] = True
            force_flags[idx] = False
            continue
        full = bool(draws[j] < base_rate)
        out[j] = full
        if full and pair_draws[j] < p_pair:
            force_flags[idx] = True
    return out


def _apply_forced_moves(state: SelfplayState, net_idxs: list[int]) -> list[int]:
    """Push the only-legal-move for each forced game and return remaining indices.

    Forced-move (only one legal move) games skip both NN eval and MCTS — the
    policy target would collapse to one-hot regardless and the value head
    can't compare alternatives. ``state.boards`` is only kept in sync with
    ``state.cboards`` on the Python fallback path; the C-ply fast path
    replays history from ``move_idx_history`` instead.
    """
    forced_idxs: list[int] = []
    forced_actions: list[int] = []
    play_idxs: list[int] = []
    for idx in net_idxs:
        legal = state.cboards[idx].legal_move_indices()
        if legal.size == 1:
            forced_idxs.append(idx)
            forced_actions.append(int(legal[0]))
        else:
            play_idxs.append(idx)
    if not forced_idxs:
        return play_idxs
    for idx, act in zip(forced_idxs, forced_actions, strict=True):
        state.cboards[idx].push_index(act)
        if not state.has_c_ply:
            state.boards[idx].push(index_to_move(act, state.boards[idx]))
        state.move_idx_history[idx].append(act)
        state.last_net_full[idx] = True
        if state.cboards[idx].is_game_over():
            state.done_arr[idx] = 1
  # No tree carryover — without an MCTS root expansion there's nothing to reuse.
        if state.mcts_tree is not None:
            state.root_ids[idx] = -1
    return play_idxs


def _evaluate_root_batch(
    state: SelfplayState, net_idxs: list[int],
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Encode + run one batched root NN eval.

    Returns ``(xs_batch_or_None, pol_logits, wdl_logits_raw, wdl_softmax)``.
    The fast path encodes into the evaluator's pinned input buffer (zero-copy
    H2D), in which case ``xs_batch`` is None — callers that need per-game x
    arrays must use the fallback path.
    """
    eval_impl = state.evaluator
    bsz = len(net_idxs)
    cb_encode_list = [state.cboards[idx] for idx in net_idxs]
    hist_enc = normalize_lc0_history_encoding(state.game.input_history_encoding)
    batch_enc, batch_enc_bf16 = _batch_encoder_pair(state)

    use_inplace = (
        batch_enc is not None
        and callable(getattr(eval_impl, "get_input_buffer", None))
        and callable(getattr(eval_impl, "evaluate_inplace", None))
    )
    padded_bsz = _root_submit_size(eval_impl, bsz, use_inplace=use_inplace)
    use_bf16_input = (
        state.has_c_ply
        and batch_enc_bf16 is not None
        and bool(getattr(eval_impl, "supports_input_bf16_bits", False))
    )
    if use_inplace:
  # evaluate_inplace + get_input_buffer exist on DirectGPU-style evaluators only.
        if use_bf16_input and hasattr(eval_impl, "get_input_buffer_bf16_bits"):
            buf = eval_impl.get_input_buffer_bf16_bits(padded_bsz)  # pyright: ignore[reportAttributeAccessIssue]
            assert batch_enc_bf16 is not None
            _check_root_buffer(buf, state, "bf16")
            batch_enc_bf16(cb_encode_list, buf)
        else:
            buf = eval_impl.get_input_buffer(padded_bsz)  # pyright: ignore[reportAttributeAccessIssue]
            assert batch_enc is not None
            _check_root_buffer(buf, state, "fp32")
            batch_enc(cb_encode_list, buf)
        if state.game.record_relations:
            _rel = np.zeros((padded_bsz, 5, 64, 64), dtype=np.uint8)
            batch_compute_relations(cb_encode_list, _rel)
            pol_padded, wdl_padded = eval_impl.evaluate_inplace(  # pyright: ignore[reportAttributeAccessIssue]
                padded_bsz, copy_out=True, relations=_rel,
            )
        else:
            pol_padded, wdl_padded = eval_impl.evaluate_inplace(  # pyright: ignore[reportAttributeAccessIssue]
                padded_bsz, copy_out=True,
            )
        xs_batch: np.ndarray | None = None
    else:
        dtype = np.uint16 if use_bf16_input else np.float32
        xs_batch = np.empty(
            (bsz, input_plane_count(state.game.input_extra_features), 8, 8), dtype=dtype,
        )
        if use_bf16_input:
            assert batch_enc_bf16 is not None
            batch_enc_bf16(cb_encode_list, xs_batch)
        elif batch_enc is not None:
            batch_enc(cb_encode_list, xs_batch)
        else:
            for j, idx in enumerate(net_idxs):
                xs_batch[j] = encode_cboard(
                    state.cboards[idx],
                    input_history_encoding=hist_enc,
                    input_extra_features=state.game.input_extra_features,
                )
        if padded_bsz > bsz:
            pad = np.zeros((padded_bsz - bsz, *xs_batch.shape[1:]), dtype=xs_batch.dtype)
            xs_padded = np.concatenate([xs_batch, pad], axis=0)
        else:
            xs_padded = xs_batch
        if state.game.record_relations:
            _rel = np.zeros((padded_bsz, 5, 64, 64), dtype=np.uint8)
            batch_compute_relations(cb_encode_list, _rel)
            pol_padded, wdl_padded = eval_impl.evaluate_encoded(xs_padded, relations=_rel)
        else:
            pol_padded, wdl_padded = eval_impl.evaluate_encoded(xs_padded)
        if use_bf16_input:
            xs_batch = None

    pol_logits = pol_padded[:bsz]
    wdl_logits_raw = wdl_padded[:bsz]
  # Pure numpy softmax avoids torch tensor roundtrip for small arrays.
    wdl_f = wdl_logits_raw.astype(np.float64, copy=True)
    wdl_f -= wdl_f.max(axis=-1, keepdims=True)
    np.exp(wdl_f, out=wdl_f)
    wdl_f /= wdl_f.sum(axis=-1, keepdims=True)
    return xs_batch, pol_logits, wdl_logits_raw, wdl_f.astype(np.float32, copy=False)


def _compute_resign_weights(
    state: SelfplayState, wdl_est: np.ndarray, net_idxs: list[int],
) -> list[float]:
    """Soft-resign sample weights based on consecutive low-winrate plies."""
    sample_weights = [1.0] * len(net_idxs)
    for j, idx in enumerate(net_idxs):
        win_p = float(wdl_est[j][0])
        if win_p < SOFT_RESIGN_THRESHOLD:
            state.consecutive_low_winrate[idx] += 1
        else:
            state.consecutive_low_winrate[idx] = 0
        if state.consecutive_low_winrate[idx] >= SOFT_RESIGN_CONSECUTIVE:
            sample_weights[j] = 0.1 + 0.9 * (win_p / SOFT_RESIGN_THRESHOLD)
    return sample_weights


def _expand_policy_logits_for_ply(pol_logits: np.ndarray) -> np.ndarray:
    """Expand compact model logits to full 4672 for search consumers."""
    pol = np.asarray(pol_logits, dtype=np.float32)
    return policy_batch_to_full_if_needed(pol, fill_value=-1e9)


def _prior_top1(logits_full: np.ndarray, mask: np.ndarray) -> tuple[int, float]:
    """Raw root-prior top-1 move (full 4672 action id) and its probability.

    Reads the network's policy logits for one ply BEFORE search touches them,
    so the returned move is ``argmax pi_theta(s)`` for exactly the theta that is
    about to choose a move via MCTS at the same node.

    ⚑⚑ TEMPERATURE: the softmax is over the legal moves at **T = 1.0**, which is
    NOT the temperature the search ran. Search divides the root (and every leaf)
    logit by ``SearchConfig.gumbel_policy_temp`` -- production runs **1.5** --
    so the returned probability is the NET's prior mass on that move, and is
    NOT the prior mass the tree was seeded with. At T > 1 the search's prior is
    flatter, so this value is systematically the HIGHER of the two. The returned
    INDEX is unaffected: argmax is invariant under division by a positive
    scalar, so ``a_P`` is identical either way and the DeltaQ pair is unharmed.

    T = 1.0 is deliberate, on three grounds:

    1. ``pi_theta`` is a property of theta. ``gumbel_policy_temp`` is a search
       hyperparameter, and a stored column defined in terms of it silently
       changes meaning the day someone moves the knob -- while old and new rows
       sit in the same replay window under the same name, which is this repo's
       "same name, different measurement" defect written to disk.
    2. The schema already takes this side elsewhere: ``target_untempered_prior``
       (production **true**) exists precisely to undo ``gumbel_policy_temp`` on
       the STORED target's log-prior term, so "store the untempered prior" is
       the established convention here, not a new one.
    3. It is recoverable in neither direction from the other, and T = 1 is the
       one of the two that does not need a per-row record of which temperature
       was live when the row was written.

    ⇒ read ``prior_top1_prob`` as "the net's confidence in its own top move",
    never as "the mass search gave that move". A consumer that wants the latter
    must apply the era's ``gumbel_policy_temp`` itself, and must first establish
    what it was for those rows.

    ⚑ Called from BOTH ``_append_records_via_c`` and
    ``_append_records_via_python`` on purpose. The two paths must store the same
    value for the same inputs, and the only way to guarantee that is to have one
    implementation -- the same rule the search-WDL target follows above.

    Returns ``(-1, 0.0)`` when there is no usable prior (no legal moves, or
    non-finite / degenerate logits); callers store nothing for such a row rather
    than inventing a uniform one.
    """
    m = np.asarray(mask).astype(bool, copy=False).reshape(-1)
    legal = np.flatnonzero(m)
    if legal.size == 0:
        return -1, 0.0
  # Index THEN widen: masking first keeps the float64 copy to the ~30 legal
  # entries instead of allocating a 4672-wide (37 KB) one per net ply. float32
  # -> float64 is exact, so this is bit-identical to widening first.
    lg = np.asarray(logits_full).reshape(-1)[legal].astype(np.float64, copy=False)
    k = int(np.argmax(lg))
    top = float(lg[k])
    if not math.isfinite(top):
        return -1, 0.0
    e = np.exp(lg - top)
    total = float(e.sum())
    if not math.isfinite(total) or total <= 0.0:
        return -1, 0.0
    return int(legal[k]), float(e[k] / total)


def _policy_kl(
    prior: np.ndarray, search_probs: np.ndarray, legal_mask: np.ndarray,
) -> float:
    """KL(policy prior || search visit target), restricted to the shared support.

    ⚑ THIS MUST MATCH ``_mcts_tree.c``'s ``py_batch_process_ply`` EXACTLY.
    Production runs the C path; this function only runs when the C extension is
    unavailable, and a fallback that quietly computes a DIFFERENT training
    signal is the defect, not the safety net.

    The two implementations used to disagree. C iterated legal moves and SKIPPED
    a term when either side underflowed; Python floored BOTH distributions at
    1e-12 and summed over all 4672 entries. Measured on 2,400 real production
    (prior, visit) pairs reconstructed from live shards, they differed on 51-60%
    of rows: mean KL 0.6047 (C) vs 0.6642 (Python) post-bundle, with a worst
    single row differing by 23.29 nats -- which at ``pol_scale=3.5`` is +81.5
    difficulty, more than the entire observed dynamic range of the metric.

    C's convention is the correct one to converge on, on three grounds:

    1. Production runs it. Every calibrated diff-focus constant, every stored
       ``priority`` in the ~1.5M-row window, and every ``diff_focus_*`` number
       in the ledger is denominated in C's value. Moving C would silently
       redefine a metric that is already in ``progress.csv``.
    2. Python's extra mass is ``sum(p * (log p - log eps))`` over moves the
       search never visited, which is dominated by ``-log(1e-12) = 27.63`` -- a
       constant nobody chose on evidence. Changing eps to 1e-10 moves the metric
       ~15%. A statistic whose magnitude is a free parameter of its own
       implementation is not a measurement. The 1e-12 here is only an underflow
       guard: moving it to 1e-15 changes nothing observable.
    3. The true KL is +infinity whenever the search leaves prior mass unvisited,
       which is the normal case (measured: 9-19% of legal moves get no visits).
       Both are approximations; only the support-restricted one has a limit that
       does not depend on the guard constant.

    ``tests/test_diff_focus_norm.py::test_python_and_c_kl_agree_on_sparse_targets``
    fails if they diverge again.
    """
    mask = np.asarray(legal_mask, dtype=bool)
    p = np.asarray(prior, dtype=np.float64)[mask]
    mp = np.asarray(search_probs, dtype=np.float64)[mask]
    both = (p > 1e-12) & (mp > 1e-12)
    if not both.any():
        return 0.0
    p = p[both]
    return float(np.sum(p * (np.log(p) - np.log(mp[both]))))


def _append_records_via_c(
    state: SelfplayState, net_idxs: list[int],
    *, cb_encode_list, pol_logits: np.ndarray, wdl_logits_raw: np.ndarray,
    actions: list[int | None], values_list: list[float | None],
    probs_list: list[np.ndarray | None],
    gumbel_diags: list[dict[str, float] | None],
    is_full_py: list[bool], sample_weights: list[float],
    diff_focus,
    exact_draws: list[bool] | None = None,
) -> None:
    """C-fast-path per-ply append (GIL released inside ``c_process_ply``).

    ``exact_draws[j]``: row j's search value is a PROVEN draw (the search's
    ``value_exact_draw_out``), so its stored search WDL is (0, 1, 0) (#1777)."""
    n = len(net_idxs)
    actions_arr = np.array(actions, dtype=np.int32)
    values_arr = np.array(values_list, dtype=np.float64)
    exact_arr = np.zeros(n, dtype=np.uint8) if exact_draws is None else np.asarray(exact_draws, dtype=np.uint8)
    # All slots filled by _run_mcts_group above; cast for np.stack's strict ArrayLike protocol.
    probs_arr = np.stack(cast("list[np.ndarray]", probs_list)).astype(np.float32, copy=False)
    pol_logits_full = _expand_policy_logits_for_ply(pol_logits)

    assert state.c_process_ply is not None
    # 0.0 = normalization off, which is also what an un-armed estimator reports,
    # so "warming up" and "disabled" take the identical C branch rather than a
    # third half-configured behaviour. See selfplay/diff_focus_norm.py.
    df_norm_scale = (
        state.diff_focus_norm.scale if state.diff_focus_norm is not None else 0.0
    )
    alt_lc0_root_xs = None
    if (
        bool(state.game.record_lc0_root_input)
        and not uses_lc0_root_history(state.game.input_history_encoding)
    ):
        # One Python->C call; indexable as alt_lc0_root_xs[j] like the old list.
        alt_lc0_root_xs = encode_cboard_batch(
            cb_encode_list,
            input_history_encoding=LC0_HISTORY_ROOT,
            input_extra_features=state.game.input_extra_features,
        )
    _want_rel = bool(state.game.record_relations)
    want_prior_top1 = bool(state.game.record_prior_top1)
    # BEFORE c_process_ply, which pushes the move on these very CBoards: this
    # is the identity of the position the record is about (selfplay/resume.py
    # verifies its replay against it). One attribute read per board per turn.
    pos_hashes = [int(cb.zobrist_hash) for cb in cb_encode_list[:n]]
    c_result = state.c_process_ply(
        cb_encode_list, pol_logits_full[:n], wdl_logits_raw[:n],
        actions_arr, values_arr, probs_arr,
        int(diff_focus.enabled), float(diff_focus.q_weight),
        float(diff_focus.pol_scale), float(diff_focus.min_keep), float(diff_focus.slope),
        c_input_history_mode(state.game.input_history_encoding),
        extra_feature_plane_count(state.game.input_extra_features),
        int(_want_rel),
        float(df_norm_scale),
        float(diff_focus.norm_slope),
        float(diff_focus.norm_clip),
  # Passed on EVERY ply, in both modes, rather than only when the parametric
  # arm is armed: a stale .so then fails on the first ply of the first game
  # instead of only once someone flips the flag. The mode int and the two curve
  # knobs travel together because C has no other way to reach the config.
        _SWDL_DRAW_MODE_TO_C[_search_wdl_draw_mode(state.game)],
        float(state.game.sf_wdl_cp_slope),
        float(state.game.sf_wdl_cp_draw_width),
        exact_arr,
    )
    c_rel = c_result[12] if _want_rel else None
    (c_x, c_probs, c_wdl_net, c_wdl_search, c_priority,
     c_priority_policy_kl, c_priority_q_delta,
     c_keep, c_mask, c_ply, c_pov, c_over) = c_result[:12]

    # Pre-extract Python scalars from numpy arrays (batch conversion is cheaper
    # than per-element conversion in the loop).
    c_ply_list = c_ply.tolist()
    c_pov_list = c_pov.tolist()
    c_priority_list = c_priority.tolist()
    c_priority_policy_kl_list = (
        c_priority_policy_kl.tolist()
        if isinstance(c_priority_policy_kl, np.ndarray)
        else list(c_priority_policy_kl)
    )
    c_priority_q_delta_list = (
        c_priority_q_delta.tolist()
        if isinstance(c_priority_q_delta, np.ndarray)
        else list(c_priority_q_delta)
    )
    c_keep_list = c_keep.tolist()
    c_over_list = c_over.tolist()
    act_list = actions_arr.tolist()

    eligible = np.zeros(n, dtype=bool)
    for j in range(n):
        idx = net_idxs[j]
        state.move_idx_history[idx].append(act_list[j])
        state.last_net_full[idx] = is_full_py[j]

        # Skip training on positions with a single legal move: the policy
        # target collapses to one-hot regardless of search, so there's no
        # learning signal. Same shape as low-sim filtering (has_policy=False).
        has_policy = bool(is_full_py[j]) and int(c_mask[j].sum()) > 1
        eligible[j] = has_policy
        # Read off the SAME logits row that was just handed to c_process_ply,
        # i.e. the prior before search re-ranked it. C returns the improved
        # target (c_probs) and never sees this, so no .so change is involved.
        prior_idx, prior_p = (
            _prior_top1(pol_logits_full[j], c_mask[j])
            if want_prior_top1 else (-1, 0.0)
        )
        rec = _NetRecord(
            c_x[j], c_probs[j], c_wdl_net[j], c_wdl_search[j],
            chess.WHITE if c_pov_list[j] else chess.BLACK,
            c_ply_list[j], has_policy,
            c_priority_list[j], sample_weights[j], c_keep_list[j],
            c_mask[j],
            # .copy(): a bare row view would pin the whole (N, C, 8, 8)
            # batch in memory until this record's game finalizes.
            x_lc0_root=(None if alt_lc0_root_xs is None else alt_lc0_root_xs[j].copy()),
            relations=(None if c_rel is None else c_rel[j]),
            priority_policy_kl=c_priority_policy_kl_list[j],
            priority_q_delta=c_priority_q_delta_list[j],
            gumbel_policy_diag=gumbel_diags[j],
            # The move was appended just above, so the recorded position is
            # the one BEFORE it: len-1 moves preceded it. selfplay/resume.py
            # re-encodes x at exactly this offset.
            move_offset=len(state.move_idx_history[idx]) - 1,
            pos_hash=pos_hashes[j],
        )
        if prior_idx >= 0:
            rec.prior_top1_index = prior_idx
            rec.prior_top1_prob = prior_p
        state.samples_per_game[idx].append(rec)

        if c_over_list[j]:
            state.done_arr[idx] = 1

    if state.diff_focus_norm is not None and eligible.any():
        # Re-derive the RAW difficulty from the raw KL / q_delta columns rather
        # than reading `c_priority`, which is already normalized once the
        # estimator is armed. Feeding a normalized value back into its own
        # quantile window would pin the reference at 1.0 and freeze the scale
        # at whatever it happened to be when the estimator first armed.
        state.diff_focus_norm.observe(
            _raw_difficulty(
                np.asarray(c_priority_q_delta, dtype=np.float64)[:n][eligible],
                np.asarray(c_priority_policy_kl, dtype=np.float64)[:n][eligible],
                diff_focus,
            ),
        )


def _raw_difficulty(q_delta: np.ndarray, kl: np.ndarray, diff_focus) -> np.ndarray:
    """The unnormalized ``difficulty``, matching ``_mcts_tree.c``'s formula.

    Kept as one function so the C path's estimator input and the Python
    fallback's own arithmetic cannot drift apart;
    ``test_diff_focus_norm.py::test_python_reconstruction_matches_the_c_priority``
    pins it against the value C actually computed.
    """
    return (
        np.abs(q_delta) * float(diff_focus.q_weight)
        + kl * float(diff_focus.pol_scale)
    )


def _append_records_via_python(
    state: SelfplayState, net_idxs: list[int],
    *, xs_batch: np.ndarray | None,
    pol_logits: np.ndarray, wdl_est: np.ndarray,
    probs_list: list[np.ndarray | None], actions: list[int | None],
    values_list: list[float | None],
    gumbel_diags: list[dict[str, float] | None],
    masks_list: list[np.ndarray | None],
    is_full: np.ndarray, sample_weights: list[float],
    diff_focus,
    exact_draws: list[bool] | None = None,
) -> None:
    """Python reference per-ply loop (only runs when C ply path is unavailable).

    Refuses outside ``ext_check.python_reference_paths``: it replays without
    seed history and encodes its side row with a different encoder.
    """
    if net_idxs:
        refuse_fallback(
            "selfplay network turn", "batch_process_ply/batch_encode_146* (state.has_c_ply=False)",
            "the Python per-ply recorder",
        )
    lg_buf = np.empty(POLICY_SIZE, dtype=np.float64)
    swdl_buf = np.empty(3, dtype=np.float32)
    df_enabled = bool(diff_focus.enabled)
    df_q_w = float(diff_focus.q_weight)
    df_p_s = float(diff_focus.pol_scale)
    df_slope = float(diff_focus.slope)
    df_min = float(diff_focus.min_keep)
    df_norm_scale = (
        float(state.diff_focus_norm.scale) if state.diff_focus_norm is not None else 0.0
    )
    df_norm_slope = float(diff_focus.norm_slope)
    df_norm_clip = float(diff_focus.norm_clip)
    want_prior_top1 = bool(state.game.record_prior_top1)
    swdl_draw_mode = _search_wdl_draw_mode(state.game)
    swdl_cp_slope = float(state.game.sf_wdl_cp_slope)
    swdl_cp_draw_width = float(state.game.sf_wdl_cp_draw_width)
    raw_difficulties: list[float] = []
    pol_logits_full = _expand_policy_logits_for_ply(pol_logits)

    # ``not state.has_c_ply`` ⇒ ``state.batch_enc_146 is None``
    # (coupled import in SelfplayState.create) ⇒ ``_use_inplace is False``
    # ⇒ ``xs_batch`` was set in the else-branch of _evaluate_root_batch.
    assert xs_batch is not None

    for j, (idx, probs, a, v) in enumerate(
        zip(net_idxs, probs_list, actions, values_list, strict=True),
    ):
        assert probs is not None
        assert a is not None
        assert v is not None

        board_before = state.boards[idx]
        # Use the CBoard ply so FEN-created positions retain their absolute
        # ply. On this Python-only path, state.boards is synchronized at net,
        # forced, and curriculum/SF-refute moves, so the position, side, legal
        # mask, and move decoding below match the CBoard too. The C-ply path
        # does not enter this recorder; it replays move_idx_history.
        ply_index = int(state.cboards[idx].ply)
        pov_color = board_before.turn
        # Read before the push below (mirrors the C path's snapshot).
        pos_hash = int(state.cboards[idx].zobrist_hash)
        x_lc0_root = (
            encode_position(
                board_before, add_features=True,
                input_history_encoding=LC0_HISTORY_ROOT,
                input_extra_features=state.game.input_extra_features,
            )
            if (
                bool(state.game.record_lc0_root_input)
                and not uses_lc0_root_history(state.game.input_history_encoding)
            )
            else None
        )

        mask = masks_list[j]
        if mask is None:
            mask = legal_move_mask(board_before)

        np.copyto(lg_buf, pol_logits_full[j])
        lg_buf[~mask] = -1e9
        lg_buf -= float(np.max(lg_buf))
        np.exp(lg_buf, out=lg_buf)
        lg_buf[~mask] = 0.0
        s = float(lg_buf.sum())
        if s > 0:
            raw = (lg_buf / s).astype(np.float32, copy=False)
        else:
            raw = mask.astype(np.float32) / float(mask.sum())

        # Same eligibility rule as the C path: keep_prob is only CONSUMED for
        # policy-bearing rows (finalize.py gates the drop on row_has_policy), so
        # the quantile window must be estimated on exactly that population.
        row_has_policy = bool(is_full[j]) and int(mask.sum()) > 1
        kl = _policy_kl(raw, probs, mask)

        orig_q = float(wdl_est[j][0] - wdl_est[j][2])
        best_q = float(v)
        q_delta = best_q - orig_q
        q_surprise = abs(q_delta)

        difficulty = q_surprise * df_q_w + kl * df_p_s
        # Fed to the estimator BEFORE the non-finite substitution, so this path
        # matches _append_records_via_c: there the estimator is re-derived from
        # the raw kl/q_delta columns and `observe` drops the non-finite rows.
        # Folding the substituted 1.0 in instead -- which the substitution below
        # would do -- lets a numerical accident drag the reference quantile, the
        # exact thing DiffFocusNormalizer.observe's docstring says it does not.
        if row_has_policy:
            raw_difficulties.append(difficulty)
        if not math.isfinite(difficulty):
            difficulty = 1.0
        priority = difficulty
        keep_prob = 1.0
        # Mirrors _mcts_tree.c exactly, including the branch order: scale > 0
        # takes the normalized path, everything else keeps the original
        # arithmetic. See _append_records_via_c for why the estimator is fed the
        # RAW difficulty.
        if df_norm_scale > 0.0:
            dn = difficulty / df_norm_scale
            priority = dn if df_norm_clip <= 0.0 else min(dn, df_norm_clip)
            if df_enabled:
                keep_prob = max(df_min, min(1.0, dn * df_norm_slope))
        elif df_enabled:
            keep_prob = max(df_min, min(1.0, difficulty * df_slope))

        move = index_to_move(int(a), board_before)
        board_before.push(move)
        state.cboards[idx].push_index(int(a))
        state.move_idx_history[idx].append(int(a))

        # ⚑ MUST MATCH ``_mcts_tree.c``'s ``py_batch_process_ply`` EXACTLY, on
        # both branches — this is the stored training target, and a fallback
        # that quietly builds a DIFFERENT one is the defect, not the safety net
        # (same rule as ``_policy_kl`` above).
        # ``tests/test_search_wdl_draw_mode.py::test_c_and_python_ply_paths_agree``
        # fails if they diverge.
        if swdl_draw_mode == SEARCH_WDL_DRAW_PARAMETRIC_Q:
            swdl_buf[:] = q_to_wdl_parametric(
                best_q, slope=swdl_cp_slope, draw_width_cp=swdl_cp_draw_width,
            )
        else:
            d_raw = float(wdl_est[j][1])
            rem = max(0.0, 1.0 - d_raw)
            q = float(max(-rem, min(rem, best_q)))
            w_search = 0.5 * (rem + q)
            swdl_buf[0] = w_search
            swdl_buf[1] = d_raw
            swdl_buf[2] = rem - w_search
        if exact_draws is not None and exact_draws[j]:
            swdl_buf[:] = (0.0, 1.0, 0.0)  # a proven draw (#1777), as in C
        search_wdl_est = swdl_buf.copy()
        if not np.all(np.isfinite(search_wdl_est)):
            search_wdl_est = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        state.last_net_full[idx] = bool(is_full[j])
        # Same helper, same inputs as the C path -- see _prior_top1. Uses
        # pol_logits_full/mask rather than the local `raw` so both paths are
        # literally one implementation.
        prior_idx, prior_p = (
            _prior_top1(pol_logits_full[j], mask)
            if want_prior_top1 else (-1, 0.0)
        )
        rec = _NetRecord(
            x=xs_batch[j],
            policy_probs=probs,
            net_wdl_est=(
                wdl_est[j] if np.all(np.isfinite(wdl_est[j]))
                else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            ),
            search_wdl_est=search_wdl_est,
            pov_color=pov_color,
            ply_index=ply_index,
            has_policy=row_has_policy,
            priority=float(priority),
            sample_weight=float(sample_weights[j]),
            keep_prob=float(keep_prob),
            legal_mask=mask.view(np.uint8),
            x_lc0_root=x_lc0_root,
            priority_policy_kl=float(kl),
            priority_q_delta=float(q_delta),
            gumbel_policy_diag=gumbel_diags[j],
            # Move already pushed above — see the C path's note.
            move_offset=len(state.move_idx_history[idx]) - 1,
            pos_hash=pos_hash,
        )
        if prior_idx >= 0:
            rec.prior_top1_index = prior_idx
            rec.prior_top1_prob = prior_p
        state.samples_per_game[idx].append(rec)

        if state.cboards[idx].is_game_over():
            state.done_arr[idx] = 1

    if state.diff_focus_norm is not None and raw_difficulties:
        state.diff_focus_norm.observe(np.asarray(raw_difficulties, dtype=np.float64))


def run_network_turn(state: SelfplayState, net_idxs: list[int], *,
                     witness_stop_fn: Callable[[], bool] | None = None) -> None:
    """Run one network turn for the games in ``net_idxs``.

    Side effects:
    * Advances ``state.cboards[idx]`` (and ``state.boards[idx]`` in the
      Python fallback) with the chosen move.
    * Appends an ``_NetRecord`` to ``state.samples_per_game[idx]``.
    * Appends the chosen policy index to ``state.move_idx_history[idx]``.
    * Updates ``state.consecutive_low_winrate``, ``state.last_net_full``,
      ``state.root_ids``, and ``state.done_arr``.
    """
    if not net_idxs:
        return

    if (getattr(state.game, "syzygy_outcome_mode", "theoretical_wdl") == "rule50_match_v1"
            and (not _HAS_GUMBEL_C
                 or state.search.volatility_q_scale or state.search.volatility_fpu
                 or getattr(state, "strict_tb", None) is None)):
        raise ValueError("strict TB selfplay cannot fall back to a search without its TB consumer")
    net_idxs = _apply_forced_moves(state, net_idxs)
    if not net_idxs:
        return

    eval_impl = state.evaluator
    rng = state.rng
    search = state.search
    temp = state.temp
    diff_focus = state.diff_focus

    xs_batch, pol_logits, wdl_logits_raw, wdl_est = _evaluate_root_batch(state, net_idxs)
    _cb_encode_list = [state.cboards[_idx] for _idx in net_idxs]

    # Per-game streams (simple_rl collect): every draw for slot i comes from
    # that game's own generator, never from the batch-shared one.
    # (read by getattr: the opt-in fields are absent from lightweight state doubles)
    game_rngs = state.game_rngs_for(net_idxs) if getattr(state, "game_rngs", None) is not None else None
    # A journaled ply of a game being replayed after a kill: its stream is set to
    # the state it had before that ply's draws, so the search re-runs under the
    # same noise; its full/fast choice and played move are then forced below.
    forced = [state.forced_entry(i) for i in net_idxs] if getattr(state, "forced_prefixes", None) else None
    if forced is not None:
        for i, entry in zip(net_idxs, forced, strict=True):
            if entry is not None:
                state.rng_for(i).bit_generator.state = entry["s0"]
    stream_before = (
        {i: g.bit_generator.state for i, g in zip(net_idxs, game_rngs, strict=True)}
        if getattr(state, "game_journal", None) is not None and game_rngs is not None else None
    )
    is_full = _draw_is_full(
        rng, net_idxs,
        playout_cap_fraction=float(search.playout_cap_fraction),
        pair_fraction=float(getattr(search, "full_ply_pair_fraction", 0.0)),
        force_flags=state.force_full_next,
        per_game_rng=game_rngs,
    )
    if forced is not None:
        for j, entry in enumerate(forced):
            if entry is not None:
                is_full[j] = bool(entry["f"])
    full_sims = int(search.simulations)
    fast_sims = int(search.fast_simulations)
    sample_weights = _compute_resign_weights(state, wdl_est, net_idxs)

    probs_list: list[np.ndarray | None] = [None] * len(net_idxs)
    actions: list[int | None] = [None] * len(net_idxs)
    values_list: list[float | None] = [None] * len(net_idxs)
    masks_list: list[np.ndarray | None] = [None] * len(net_idxs)
    gumbel_diags: list[dict[str, float] | None] = [None] * len(net_idxs)
    record_root_stats = bool(getattr(state.game, "record_root_stats", False))
    root_stats_list: list[RootSearchStats | None] = [None] * len(net_idxs)
    # Rows whose search value is a PROVEN draw (#1777); the compiled search
    # reports them (value_exact_draw_out), the Python search does not.
    exact_draw_list: list[bool] = [False] * len(net_idxs)

    # Per-game action temperature based on each game's own ply count.  Pure
    # selfplay can keep exploration while SF-curriculum games stay sharp.
    temps = [
        temperature_for_ply(
            ply=_temperature_clock(state, i),
            temperature=(
                float(temp.selfplay_temperature)
                if bool(state.selfplay_arr[i]) and temp.selfplay_temperature is not None
                else float(temp.temperature)
            ),
            drop_plies=int(temp.drop_plies),
            after=float(temp.after),
            decay_start_move=(
                int(temp.selfplay_decay_start_move)
                if bool(state.selfplay_arr[i]) and temp.selfplay_decay_start_move is not None
                else int(temp.decay_start_move)
            ),
            decay_moves=(
                int(temp.selfplay_decay_moves)
                if bool(state.selfplay_arr[i]) and temp.selfplay_decay_moves is not None
                else int(temp.decay_moves)
            ),
            endgame=(
                float(temp.selfplay_endgame)
                if bool(state.selfplay_arr[i]) and temp.selfplay_endgame is not None
                else float(temp.endgame)
            ),
        )
        for i in net_idxs
    ]
    gumbel_scales = [
        _scheduled_gumbel_scale(
            search,
            move_number=state.cboards[i].ply // 2 + 1,
            curriculum=not bool(state.selfplay_arr[i]),
        )
        for i in net_idxs
    ]

    adjudicated_rows: set[int] = set()

    def _run_mcts_group(
        idxs: list[int],
        sims_per: list[int],
        *,
        per_game_noise: list[bool] | None = None,
        per_game_gumbel_scale: list[float] | None = None,
        per_game_full: list[bool] | None = None,
    ) -> None:
        if not idxs:
            return

        # Gumbel accepts per-game budgets. Apply each game's temperature after search.
        group = idxs
        sub_cboards = [state.cboards[net_idxs[j]] for j in group]
        sub_temps = [temps[j] for j in group]
        sub_sims = [int(sims_per[j]) for j in group]
        sim_count = max(sub_sims)

        sub_pol = pol_logits[group, :]
        sub_wdl = wdl_logits_raw[group, :]
        diag_sub: list[dict[str, float] | None]

        sub_noise = [per_game_noise[j] for j in group] if per_game_noise is not None else None
        sub_scale = [
            float(per_game_gumbel_scale[j])
            for j in group
        ] if per_game_gumbel_scale is not None else [float(search.gumbel_scale) for _ in group]
          # ⚑ ONE object supplies EVERY config-derived argument the C runner
          # gets. `cfg=`, `target_batch=` and `vloss_weight=` used to be three
          # independent expressions here, and the two that were not
          # `GumbelConfig` fields were invisible to every instrument that
          # certified itself "field-complete over GumbelConfig". Sourcing them
          # from one shape is what makes that certification a claim about this
          # call site.
        search_shape = build_selfplay_search_shape(
            search=search, game=state.game, simulations=int(sim_count),
        )
        gumbel_cfg = search_shape.cfg
        if volatility_search_enabled(gumbel_cfg):
            warn_volatility_python_path()
        used_gumbel_c = _HAS_GUMBEL_C and not volatility_search_enabled(gumbel_cfg)
        if record_root_stats and not used_gumbel_c:
            raise ValueError(
                "record_root_stats needs the compiled Gumbel search; the Python "
                "search path does not export per-child statistics",
            )
        root_stats_sub: list[RootSearchStats | None] | None = (
            [] if record_root_stats else None
        )
        exact_sub: list[bool] = []
        if used_gumbel_c:
            # Map group indices to game-level root IDs for tree reuse.
            # SearchConfig.gumbel_tree_reuse=False hands the runner no carried
            # roots, so every ply searches a fresh root on its own budget.
            sub_root_ids = (
                [state.root_ids[net_idxs[j]] for j in group]
                if state.mcts_tree is not None and bool(getattr(search, "gumbel_tree_reuse", True))
                else None
            )
            gumbel_c_fn = cast(Any, _run_gumbel_root_many_c)
            try:
                _gumbel_result = gumbel_c_fn(
                    state.model,
                    sub_cboards,
                    device=state.device,
                    rng=rng,
                    evaluator=eval_impl,
                    pre_pol_logits=sub_pol,
                    pre_wdl_logits=sub_wdl,
                    per_game_simulations=sub_sims,
                    per_game_add_noise=sub_noise,
                    per_game_gumbel_scale=sub_scale,
                    cboards=sub_cboards,
                    tree=state.mcts_tree,
                    root_node_ids=sub_root_ids,
                    tb_probe=state.tb_probe if state.game.syzygy_in_search else None,
                    allow_terminal_root_shortcuts=True,
                    return_diagnostics=True,
                    witness_stop_fn=witness_stop_fn,
                    root_stats_out=root_stats_sub,
                    value_exact_draw_out=exact_sub,
                    per_game_rng=None if game_rngs is None else [game_rngs[j] for j in group],
                    per_game_root_full_width=None if per_game_full is None else [per_game_full[j] for j in group],
                    **search_shape.runner_kwargs(),
                )
            except SolvedRootWitnessUnavailable as exc:
                _gumbel_result = exc.partial_result
                for local_j, status in exc.outcomes.items():
                    row = group[local_j]
                    slot = net_idxs[row]
                    if status == 2:
                        result = "1/2-1/2"
                    else:
                        white_wins = (status == 1) == bool(state.cboards[slot].turn)
                        result = "1-0" if white_wins else "0-1"
                    # Emergency adjudication from an existing search proof,
                    # independent of the ordinary TB play-through roll.
                    state.tb_result_arr[slot] = result
                    state.done_arr[slot] = 1
                    adjudicated_rows.add(row)
                    logging.getLogger(__name__).warning(
                        "search witness exhausted: adjudicating slot %d result=%s child_checks=%d",
                        slot, result, exc.child_checks.get(local_j, 0),
                    )
        else:
            if not _HAS_GUMBEL_C:
                # Volatility selects the Python search by config; a missing
                # compiled Gumbel runner must not select it silently.
                refuse_fallback(
                    "selfplay network turn",
                    f"mcts.gumbel_c ({_GUMBEL_C_IMPORT_ERROR or 'not imported'})",
                    "the pure-Python Gumbel search",
                )
            if game_rngs is not None:
                raise ValueError("per-game RNG streams need the compiled Gumbel search; the Python "
                                 "search draws every game from one shared generator")
            sub_boards = [state.replay_board(net_idxs[j]) for j in group]
            _gumbel_result = run_gumbel_root_many(
                state.model,
                sub_boards,
                device=state.device,
                rng=rng,
                cfg=gumbel_cfg,
                evaluator=eval_impl,
                pre_pol_logits=sub_pol,
                pre_wdl_logits=sub_wdl,
                per_game_simulations=sub_sims,
                per_game_add_noise=sub_noise,
                per_game_gumbel_scale=sub_scale,
                return_diagnostics=True,
            )
        # C diagnostics return tree/root ids before diagnostics; Python diagnostics do not.
        p_sub, a_sub, v_sub, m_sub = _gumbel_result[:4]
        if used_gumbel_c and len(_gumbel_result) >= 7:
            diag_sub = cast(list[dict[str, float] | None], _gumbel_result[6])
        elif (not used_gumbel_c) and len(_gumbel_result) >= 5:
            diag_sub = cast(list[dict[str, float] | None], _gumbel_result[4])
        else:
            diag_sub = [None] * len(group)
        # Store returned root IDs for tree reuse
        if state.mcts_tree is not None and len(_gumbel_result) >= 6:
            _ret_root_ids = _gumbel_result[5]
            for gi, jj in enumerate(group):
                state.root_ids[net_idxs[jj]] = _ret_root_ids[gi]
        # Re-select actions with per-game temperature from the returned policy.
        # For Gumbel, temperature <= 0 must preserve the sequential-halving
        # survivor returned by the search instead of taking policy argmax.
        active = [j for j, row in enumerate(group) if row not in adjudicated_rows]
        active_actions = [a_sub[j] for j in active]
        _resample_actions_with_temperature(
            [p_sub[j] for j in active],
            active_actions,
            [sub_temps[j] for j in active],
            rng,
            per_game_rng=None if game_rngs is None else [game_rngs[group[j]] for j in active],
        )

        for j, action in zip(active, active_actions, strict=True):
            a_sub[j] = action
        if forced is not None:
            for j in active:
                entry = forced[group[j]]
                if entry is not None:
                    move = int(entry["m"])
                    slot = net_idxs[group[j]]
                    if move not in {int(x) for x in state.cboards[slot].legal_move_indices()}:
                        raise ValueError(f"journaled move {move} at ply {entry['p']} is not legal in slot {slot}'s "
                                         "position: the journal does not belong to this game")
                    a_sub[j] = move
        for local_j, (jj, p, a, v, m) in enumerate(zip(group, p_sub, a_sub, v_sub, m_sub, strict=True)):
            if jj in adjudicated_rows:
                continue
            probs_list[jj] = p
            actions[jj] = a
            values_list[jj] = float(v)
            masks_list[jj] = m
            gumbel_diags[jj] = _refresh_gumbel_action_diag(diag_sub[local_j], p, int(a))
            if root_stats_sub is not None:
                root_stats_list[jj] = root_stats_sub[local_j]
            if exact_sub:
                exact_draw_list[jj] = bool(exact_sub[local_j])
            # Advance tree root to chosen move's child for next-ply reuse
            if state.mcts_tree is not None:
                game_idx = net_idxs[jj]
                rid = state.root_ids[game_idx]
                if rid >= 0:
                    child = state.mcts_tree.find_child(rid, int(a))
                    state.root_ids[game_idx] = child  # -1 if not found

    # Batch games together where the runner supports per-game budgets.
    # Full-sim games get configured Gumbel noise for exploration. Fast games
    # remain deterministic (KataGo playout cap convention).
    all_idxs = list(range(len(net_idxs)))
    is_full_py = is_full.tolist()
    combined_sims = [full_sims if is_full_py[j] else fast_sims for j in all_idxs]
    scale_py = [
        float(gumbel_scales[j]) if bool(is_full_py[j]) else 0.0
        for j in all_idxs
    ]
    noise_py = [scale > 0.0 for scale in scale_py]
    # One call: the Gumbel runner takes per-game budgets.
    _run_mcts_group(
        all_idxs,
        combined_sims,
        per_game_noise=noise_py,
        per_game_gumbel_scale=scale_py,
        per_game_full=[bool(f) for f in is_full_py],
    )

    if adjudicated_rows:
        keep = [j for j in range(len(net_idxs)) if j not in adjudicated_rows]
        if not keep:
            return
        net_idxs = [net_idxs[j] for j in keep]
        _cb_encode_list = [_cb_encode_list[j] for j in keep]
        pol_logits, wdl_logits_raw, wdl_est = pol_logits[keep], wdl_logits_raw[keep], wdl_est[keep]
        xs_batch = xs_batch[keep] if xs_batch is not None else None
        actions = [actions[j] for j in keep]
        values_list = [values_list[j] for j in keep]
        probs_list = [probs_list[j] for j in keep]
        masks_list = [masks_list[j] for j in keep]
        gumbel_diags = [gumbel_diags[j] for j in keep]
        root_stats_list = [root_stats_list[j] for j in keep]
        exact_draw_list = [exact_draw_list[j] for j in keep]
        is_full_py, is_full = [is_full_py[j] for j in keep], is_full[keep]
        sample_weights = [sample_weights[j] for j in keep]

    resign = getattr(state, "resign", None)  # absent from lightweight state doubles
    # This ply's journal entries of replayed games, read before they are consumed below.
    forced_now = [state.forced_entry(i) for i in net_idxs] if forced is not None else None
    if forced_now is not None:
        # The last journaled ply: the stream continues from the state the
        # original game had after it, exactly.
        for i, entry in zip(net_idxs, forced_now, strict=True):
            if entry is not None and entry.get("last"):
                state.rng_for(i).bit_generator.state = entry["s1"]
    if stream_before is not None:
        assert state.game_journal is not None
        # Journaled BEFORE the moves are applied: a kill loses no applied move.
        # With resign on, ``v`` is the value this ply's resign check reads
        # (_observe_resign): a replay reads it back instead of its recomputed
        # search, so its streaks and trigger are the original game's (and a
        # replayed ply journals the original's value again, not its own).
        journal_v = values_list if forced_now is None else [
            v if e is None or "v" not in e else e["v"] for e, v in zip(forced_now, values_list, strict=True)
        ]
        state.game_journal([
            {"i": state.slot_dole_index[i], "p": int(state.cboards[i].ply), "m": int(a),
             "f": bool(f), "s0": stream_before[i], "s1": state.rng_for(i).bit_generator.state,
             **({"v": v} if resign is not None else {})}
            for i, a, f, v in zip(net_idxs, actions, is_full_py, journal_v, strict=True) if a is not None
        ])
        for i in net_idxs:
            state.consume_forced_entry(i)
    elif forced is not None:
        for i in net_idxs:
            state.consume_forced_entry(i)

    # (side to move is white, board ply) of each searched position, read BEFORE
    # the appends below push the played move.
    resign_pre_move = (
        [(bool(state.cboards[idx].turn), int(state.cboards[idx].ply)) for idx in net_idxs]
        if resign is not None else None
    )
    records_before = (
        [len(state.samples_per_game[idx]) for idx in net_idxs]
        if record_root_stats else None
    )
    if state.has_c_ply and len(net_idxs) > 0:
        _append_records_via_c(
            state, net_idxs,
            cb_encode_list=_cb_encode_list,
            pol_logits=pol_logits, wdl_logits_raw=wdl_logits_raw,
            actions=actions, values_list=values_list, probs_list=probs_list,
            gumbel_diags=gumbel_diags,
            is_full_py=is_full_py, sample_weights=sample_weights,
            diff_focus=diff_focus,
            exact_draws=exact_draw_list,
        )
    else:
        _append_records_via_python(
            state, net_idxs,
            xs_batch=xs_batch,
            pol_logits=pol_logits, wdl_est=wdl_est,
            probs_list=probs_list, actions=actions, values_list=values_list,
            gumbel_diags=gumbel_diags,
            masks_list=masks_list,
            is_full=is_full, sample_weights=sample_weights,
            diff_focus=diff_focus,
            exact_draws=exact_draw_list,
        )
    if records_before is not None:
        budgets = [full_sims if bool(f) else fast_sims for f in is_full_py]
        _attach_root_stats(state, net_idxs, records_before, root_stats_list, actions, budgets)
    if resign is not None:
        assert resign_pre_move is not None
        _observe_resign(state, resign, net_idxs, values_list, is_full_py, resign_pre_move, forced_now)


def _in_tablebase_reach(state: SelfplayState, idx: int) -> bool:
    """True when slot ``idx``'s current position is one the game's tablebase
    route can end (strict route, or adjudication rolled on for this game): at
    most the probe's men and no castling rights. Such games never resign."""
    probe = state.tb_probe
    if probe is None:
        return False
    if getattr(state, "strict_tb", None) is None and not (
            bool(state.game.syzygy_adjudicate) and bool(state.tb_adj_roll_arr[idx])):
        return False
    cb = state.cboards[idx]
    occ = int(cb.occ_white) | int(cb.occ_black)
    return occ.bit_count() <= int(probe.max_pieces) and int(cb.castling) == 0


def _decided_by_rule(state: SelfplayState, idx: int) -> bool:
    """True when the strict route's own rules already end slot ``idx``'s game at
    its current position (natural end or a draw under ``draw_rule``, e.g. a
    claimable fifty-move draw at halfmove 99) though the native board is not over.
    The manager's strict scan skips done slots, so a resign here would replace
    that outcome. The native route ends a game only by the native board, whose
    end already sets ``done_arr`` before the resign check."""
    strict_tb = getattr(state, "strict_tb", None)
    if strict_tb is None:
        return False
    return strict_tb.resolve_if_decided(
        replayed_history_board(state, idx), move_offset=len(state.move_idx_history[idx]),
        draw_rule=state.game.draw_rule,
    ) is not None


def _observe_resign(
    state: SelfplayState, resign: ResignTracker, net_idxs: list[int], values_list: list[float | None],
    is_full_py: list[bool], pre_move: list[tuple[bool, int]],
    forced: list[dict[str, Any] | None] | None = None,
) -> None:
    """Account this turn's searched plies for resignation (selfplay/resign.py)
    and end every game that resigns now. A game the move just ended is skipped,
    and so is a trigger in tablebase reach or in a position the rules decide.

    ``forced``: this ply's journal entry per game being replayed after a kill
    (SelfplayState.forced_prefixes). Its journaled value ``v`` replaces the
    recomputed search value, so the replay takes the original game's decision
    rather than a new one; a replay that resigns before its last journaled ply
    disagrees with its journal and is refused."""
    if resign_config_from_game(state.game) != resign.config:
        raise ValueError("resign settings changed inside a play_batch call; they are fixed per call")
    for j, idx in enumerate(net_idxs):
        if state.done_arr[idx]:
            continue
        white, ply = pre_move[j]
        if not bool(is_full_py[j]):
            continue  # fast ply: neither counts nor resets (resign.py)
        entry = None if forced is None else forced[j]
        if entry is not None and "v" not in entry:
            raise ValueError(f"resign is on but the journal of replayed game {entry.get('i')} has no resign value "
                             f"at ply {ply}: it was written by a collect without resign")
        value = values_list[j] if entry is None else entry["v"]
        if value is None:
            continue  # unsearched ply
        if resign.observe(
            idx, white=white, ply=ply, plies_played=ply - int(state.starting_ply_arr[idx]),
            value=value, full=True,
            blocked=lambda idx=idx: _in_tablebase_reach(state, idx) or _decided_by_rule(state, idx),
        ):
            if entry is not None and not entry.get("last"):
                raise ValueError(f"replayed game {entry.get('i')} resigned at journaled ply {ply}, before its "
                                 "journal ends: the journal and the replay disagree")
            state.done_arr[idx] = 1


def _attach_root_stats(
    state: SelfplayState, net_idxs: list[int], records_before: list[int],
    root_stats_list: list[RootSearchStats | None], actions: list[int | None],
    budgets: list[int],
) -> None:
    """Pin each new record to the root statistics its target came from.

    Exactly one record per searched slot is appended per turn; anything else
    means the pairing below would attach one ply's search to another's row,
    so it is refused rather than guessed.
    """
    for j, idx in enumerate(net_idxs):
        records = state.samples_per_game[idx]
        if len(records) != records_before[j] + 1:
            raise ValueError("record_root_stats: expected exactly one new record per searched slot")
        rec = records[-1]
        rec.root_stats = root_stats_list[j]
        rec.played_action = None if actions[j] is None else int(cast(int, actions[j]))
      # The budget the ply was GIVEN (full vs fast). `root_full_width`'s round-0
      # simulations are stored apart, as root_prelude_visits (from root_stats).
        rec.search_budget = int(budgets[j])


__all__ = [
    "SelfplaySearchShape",
    "build_selfplay_gumbel_config",
    "build_selfplay_search_shape",
    "run_network_turn",
]
