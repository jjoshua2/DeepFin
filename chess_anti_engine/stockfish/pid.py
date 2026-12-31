from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

_LOG = logging.getLogger(__name__)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def positive_node_count(value: object) -> int | None:
    """``value`` as a node budget, or None when it is not one.

    A node budget is a positive integer. Integral floats (``50000.0``) and
    integer strings (``"50000"``) are accepted because ``int()`` has always
    accepted them here; what is refused is everything ``int()`` would silently
    TRUNCATE (``1.5`` -> 1), zero and negatives (``0`` is not a budget), bools,
    and non-finite values. Shared by the yaml loader's range check and by the
    PID's live/restore paths so both apply one rule.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        n = int(value)
    elif isinstance(value, str):
        try:
            n = int(value.strip())
        except ValueError:
            return None
    else:
        return None
    return n if n >= 1 else None


def regret_limits(lo: object, hi: object) -> tuple[float, float] | None:
    """``(lo, hi)`` as the limits of the regret lever, or None when they cannot be.

    Both must be finite numbers (numeric strings count, as ``float()`` has always
    taken them here), and ``lo`` must not exceed ``hi``. ``_clamp`` answers a
    swapped pair with ``lo``: the regret would sit above its own ceiling and
    Stockfish would play too weakly. The yaml loader, ``pid_from_config`` and the
    live refresh share this rule.
    """
    out: list[float] = []
    for raw in (lo, hi):
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            return None
        try:
            value = float(raw)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(value):
            return None
        out.append(value)
    return (out[0], out[1]) if out[0] <= out[1] else None


# Floor on per-observation SE to prevent saturated (all-win/all-loss/all-draw)
# batches from dominating the weighted fit with 1/SE^2 weights.
_OBSERVATION_SE_FLOOR = 0.01


def _observation_se(wins: int, draws: int, losses: int) -> float:
    """Standard error of the mean score for a batch of wins/draws/losses.

    Score per game x_i in {1, 0.5, 0}. Floored at max(_OBSERVATION_SE_FLOOR,
    0.5/sqrt(n)) — see the sample-size floor note below.
    """
    n = int(wins) + int(draws) + int(losses)
    if n <= 1:
        return 0.5
    mu = (float(wins) + 0.5 * float(draws)) / float(n)
    var_sum = (
        float(wins) * (1.0 - mu) ** 2
        + float(draws) * (0.5 - mu) ** 2
        + float(losses) * (0.0 - mu) ** 2
    )
    sample_var = var_sum / float(n - 1)
    raw_se = math.sqrt(max(sample_var, 0.0) / float(n))
  # Sample-size floor. A tiny batch — especially a UNANIMOUS one, where the observed
  # sample_var is 0 — has large TRUE uncertainty the observed variance misses: 2
  # straight losses must not read as a confident 0% and trip the airbag
  # (raw_wr + 1.5*se < safety_floor). 0.5/sqrt(n) is the widest binomial SE (at
  # p=0.5), so a small n yields a wide CI (n=2 -> 0.35: the airbag cannot fire on 2
  # losses) while a large n lets raw_se dominate and real crashes still fire. This
  # subsumes a hard min-games cutoff and the curriculum-starvation airbag misfire.
    return max(raw_se, _OBSERVATION_SE_FLOOR, 0.5 / math.sqrt(float(n)))


@dataclass(frozen=True)
class _LeverFitDiagnostics:
    predicted_value: float
    intercept: float
    slope: float


def _fit_inverse_lever_diagnostics(
    history: list[tuple[float, float, float]],
    *,
    target_wr: float,
    expected_slope_sign: int,
    recency_half_life: float = 0.0,
) -> _LeverFitDiagnostics | None:
    if len(history) < 3:
        return None
    x_vals = [float(h[0]) for h in history]
    w_vals = [float(h[1]) for h in history]
    se_vals = [max(float(h[2]), _OBSERVATION_SE_FLOOR) for h in history]
    weights = [1.0 / (s * s) for s in se_vals]
    if recency_half_life > 0.0:
        n = len(history)
        for i in range(n):
            age = (n - 1) - i
            weights[i] *= 0.5 ** (age / recency_half_life)
    # At a bound every observation can have exactly the same setting.
    # Subtracting large raw moments can invent a slope there, or lose a
    # small real spread at high node budgets. Center before multiplying.
    if min(x_vals) == max(x_vals) or min(w_vals) == max(w_vals):
        return None
    sw = sum(weights)
    if sw == 0.0:  # extreme saved errors can make every inverse weight zero
        return None
    mean_x = sum(w * x for w, x in zip(weights, x_vals, strict=True)) / sw
    mean_wr = sum(w * v for w, v in zip(weights, w_vals, strict=True)) / sw
    dx = [x - mean_x for x in x_vals]
    sxx = sum(w * d * d for w, d in zip(weights, dx, strict=True))
    if sw * sxx < 1e-12:  # same determinant threshold as the uncentered fit
        return None
    sxr = sum(w * d * (v - mean_wr) for w, d, v in zip(weights, dx, w_vals, strict=True))
    b = sxr / sxx
    # Reject only floating-point zeros and wrong-sign slopes — nodes-side
    # b is O(1e-6/node), so a 1e-4 cutoff would reject every real fit.
    if b * expected_slope_sign <= 1e-12:
        return None
    return _LeverFitDiagnostics(
        predicted_value=mean_x + (target_wr - mean_wr) / b,
        intercept=mean_wr - b * mean_x,
        slope=b,
    )


def _fit_inverse_lever(
    history: list[tuple[float, float, float]],
    *,
    target_wr: float,
    expected_slope_sign: int,
    recency_half_life: float = 0.0,
) -> float | None:
    """Weighted least-squares fit ``winrate = a + b*x``, solve for x* at target.

    History is ``(lever_value, raw_winrate, observation_se)`` entries ordered
    oldest-first. When ``recency_half_life > 0`` each point is additionally
    weighted by ``0.5 ** (age / half_life)`` so recent points dominate.

    ``expected_slope_sign`` ±1 is a physics check on b: regret-style levers
    expect b > 0 (more regret → more wins), nodes-style levers expect b < 0
    (more nodes → fewer wins). A wrong-sign fit is treated as degenerate.

    Returns the predicted x* at ``target_wr``, or None if degenerate (fewer
    than 3 points, zero x variance, or wrong-sign slope).
    """
    fit = _fit_inverse_lever_diagnostics(
        history,
        target_wr=target_wr,
        expected_slope_sign=expected_slope_sign,
        recency_half_life=recency_half_life,
    )
    return None if fit is None else float(fit.predicted_value)


@dataclass
class _Lever:
    """A difficulty knob with inverse-fit + dual z-gate update logic.

    ``direction``:
      +1 → raising ``value`` makes things HARDER (lowers winrate). Used for
           sf_nodes: more nodes = stronger Stockfish.
      -1 → lowering ``value`` makes things HARDER. Used for wdl_regret:
           less regret = stronger Stockfish (closer to optimal play).

    The fit ``wr = a + b·value`` has expected slope ``b`` of sign
    ``-direction``: regret slope is positive, nodes slope is negative.
    Stored under ``history`` with ``deque(maxlen=window)`` for replay.

    All knobs except ``window`` (deque maxlen) and ``min_value/max_value``
    are intended to be live-reloadable.
    """

    name: str
    value: float
    min_value: float
    max_value: float
    direction: int
    max_step: float
    max_step_frac: float = 0.0
    ease_step_frac: float = 0.0
    safety_floor: float = 0.50
    emergency_ease_step: float = 0.01
    emergency_ease_mult: float = 2.0
    recency_half_life: float = 0.0
    deadband_sigma: float = 1.0
    degen_step_frac: float = 0.5
    tighten_gain: float = 1.0
    tighten_streak_after: int = 0
    tighten_streak_gain: float = 1.0
    crash_ease_z: float = 0.0
    crash_ease_min_frac: float = 0.0
    window: int = 20
    history: deque[tuple[float, float, float]] = field(default_factory=deque)
    cap_hits: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.direction = 1 if self.direction >= 0 else -1
        self.value = _clamp(float(self.value), self.min_value, self.max_value)
        self.degen_step_frac = _clamp(self.degen_step_frac, 0.0, 1.0)
        self.tighten_gain = _clamp(self.tighten_gain, 0.0, 1.0)
        self.tighten_streak_after = max(0, int(self.tighten_streak_after))
        self.tighten_streak_gain = _clamp(self.tighten_streak_gain, 0.0, 1.0)
        self.crash_ease_min_frac = _clamp(self.crash_ease_min_frac, 0.0, 1.0)
        self.history = deque(self.history, maxlen=max(3, self.window))


@dataclass(frozen=True)
class LeverStepDiagnostics:
    name: str
    value_before: float
    value_after: float
    changed: bool
    reason: str
    observation_se: float
    raw_deadband: float
    ema_deadband: float
    history_len: int
    predicted_value: float | None = None
    fit_slope: float | None = None
    raw_delta: float = 0.0
    applied_delta: float = 0.0
    cap: float = 0.0
    tighten_gain_applied: float = 1.0
    crash_ease_applied: bool = False


def _tighten_streak(history: list[tuple[float, float, float]], *, ease_sign: int) -> int:
    streak = 0
    for older, newer in zip(reversed(history[:-1]), reversed(history[1:]), strict=True):
        delta = float(newer[0]) - float(older[0])
        if delta * ease_sign < -1e-12:
            streak += 1
        else:
            break
    return streak


def _step_lever(
    lever: _Lever,
    *,
    target_wr: float,
    raw_wr: float,
    ema_wr: float,
    ema_alpha: float,
    se: float,
) -> LeverStepDiagnostics:
    """Apply one observation to ``lever`` and return step diagnostics."""
    value_before = lever.value
    ease_sign = -lever.direction  # +1 for regret (up=easier), -1 for nodes

    err = target_wr - raw_wr
    ema_err = target_wr - ema_wr
    prior_history = list(lever.history)
    # EMA's steady-state variance is alpha/(2-alpha)*sigma^2.
    ema_se_factor = math.sqrt(ema_alpha / max(2.0 - ema_alpha, 1e-9))
    sigma = max(0.0, lever.deadband_sigma)
    raw_deadband = sigma * se
    ema_deadband = raw_deadband * ema_se_factor
    in_deadband = abs(err) <= raw_deadband and abs(ema_err) <= ema_deadband
    history_len_before = len(lever.history)

    # Per-iter step caps (the "typical drop limit"): fractional when a
    # *_step_frac is set, else the absolute max_step. Hoisted above the airbag
    # so the emergency ease can size itself relative to a normal step.
    abs_tighten_step = (
        lever.max_step_frac * value_before if lever.max_step_frac > 0.0
        else lever.max_step
    )
    abs_ease_step = (
        lever.ease_step_frac * value_before if lever.ease_step_frac > 0.0
        else abs_tighten_step
    )

    airbag = raw_wr + 1.5 * se < lever.safety_floor
    if in_deadband and not airbag:
        return LeverStepDiagnostics(
            name=lever.name,
            value_before=value_before,
            value_after=value_before,
            changed=False,
            reason="deadband",
            observation_se=se,
            raw_deadband=raw_deadband,
            ema_deadband=ema_deadband,
            history_len=history_len_before,
        )

    lever.history.append((value_before, raw_wr, se))
    # The airbag sets a minimum ease. Only evaluate the usual response
    # (including its sparse-history fallback) when it could ease further.
    # Nodes normally use twice the fractional ease, regret a fixed floor.
    emergency_step = min(
        max(lever.emergency_ease_mult * abs_ease_step, lever.emergency_ease_step),
        lever.max_step,
    )
    ease_limit = min(abs_ease_step, lever.max_step)
    capped_key = None
    predicted_value = None
    fit_slope = None
    tighten_gain_applied = 1.0
    crash_ease_applied = False
    if airbag and (in_deadband or ease_limit <= emergency_step):
        reason = "airbag"
        raw_delta = delta = ease_sign * emergency_step
        cap = emergency_step
    else:
        fit = _fit_inverse_lever_diagnostics(
            list(lever.history),
            target_wr=target_wr,
            expected_slope_sign=ease_sign,
            recency_half_life=lever.recency_half_life,
        )
        if fit is not None:
            predicted_value = float(fit.predicted_value)
            fit_slope = float(fit.slope)
            raw_delta = predicted_value - value_before
            cap = abs_ease_step if raw_delta * ease_sign >= 0 else abs_tighten_step
            delta = _clamp(raw_delta, -cap, cap)
            if abs(raw_delta) > cap + 1e-12:
                capped_key = "ease_capped" if raw_delta * ease_sign >= 0 else "tighten_capped"
                reason = "fit_capped"
            else:
                reason = "fit"
        else:
            if err > 0:
                cap = abs_ease_step
                delta = ease_sign * lever.degen_step_frac * cap
            else:
                cap = abs_tighten_step
                delta = -ease_sign * lever.degen_step_frac * cap
            raw_delta = delta
            reason = "degenerate"

        # Raw is fresh; the fit lags by roughly the window length. If signs
        # disagree outside the raw deadband, use a half-step in raw's direction.
        if err > raw_deadband and delta * ease_sign < -1e-12:
            cap = abs_ease_step
            delta = ease_sign * 0.5 * cap
            reason = "raw_override"
        elif err < -raw_deadband and delta * ease_sign > 1e-12:
            cap = abs_tighten_step
            delta = -ease_sign * 0.5 * cap
            reason = "raw_override"

        if delta * ease_sign < -1e-12:
            tighten_gain = lever.tighten_gain
            if (
                lever.tighten_streak_after > 0
                and _tighten_streak(prior_history, ease_sign=ease_sign)
                >= lever.tighten_streak_after
            ):
                tighten_gain *= lever.tighten_streak_gain
            delta *= tighten_gain
            tighten_gain_applied = float(tighten_gain)
            # Don't overwrite `reason`: tighten_gain is a multiplier on top of
            # the magnitude-deciding branch (fit/fit_capped/degenerate/
            # raw_override), and it is already reported via
            # `tighten_gain_applied`. Clobbering `reason` here would hide the
            # branch that actually chose the step.

        if (
            lever.crash_ease_z > 0.0
            and lever.crash_ease_min_frac > 0.0
            and err > max(raw_deadband, lever.crash_ease_z * se)
        ):
            min_ease = lever.crash_ease_min_frac * abs_ease_step
            old_delta = delta
            delta = ease_sign * max(delta * ease_sign, min_ease)
            # Like tighten_gain, crash_ease is a floor applied on top of the
            # chosen branch and is already reported via `crash_ease_applied`;
            # keep `reason` pointing at the magnitude-deciding branch.
            crash_ease_applied = abs(delta - old_delta) > 1e-12

        if airbag:
            if delta * ease_sign <= emergency_step:
                predicted_value = None
                fit_slope = None
                raw_delta = delta = ease_sign * emergency_step
                cap = emergency_step
                capped_key = None
                crash_ease_applied = False
            else:
                cap = ease_limit
                delta = ease_sign * min(delta * ease_sign, cap)
                if reason == "fit" and abs(raw_delta) > cap + 1e-12:
                    capped_key = "ease_capped"
            tighten_gain_applied = 1.0
            reason = "airbag"

    if capped_key is not None:
        lever.cap_hits[capped_key] = lever.cap_hits.get(capped_key, 0) + 1
    new_value = _clamp(value_before + delta, lever.min_value, lever.max_value)
    # A step that lands on a bound can leave float residue (0.005 - 0.005
    # steps give 5e-18, not 0.0). That is the bound: consumers test it by
    # equality (zero regret plays the engine's best move) and the stage
    # gate by <=, so residue would cost one observation at the wrong setting.
    for bound in (lever.min_value, lever.max_value):
        if abs(new_value - bound) <= 1e-12:
            new_value = float(bound)

    lever.value = new_value
    return LeverStepDiagnostics(
        name=lever.name,
        value_before=value_before,
        value_after=new_value,
        changed=abs(new_value - value_before) > 1e-12,
        reason=reason,
        observation_se=se,
        raw_deadband=raw_deadband,
        ema_deadband=ema_deadband,
        history_len=len(lever.history),
        predicted_value=predicted_value,
        fit_slope=fit_slope,
        raw_delta=raw_delta,
        applied_delta=new_value - value_before,
        cap=cap,
        tighten_gain_applied=tighten_gain_applied,
        crash_ease_applied=crash_ease_applied,
    )


@dataclass
class PIDUpdate:
    nodes_before: int
    nodes_after: int
    ema_winrate: float
    err: float
    adjusted: bool

    wdl_regret_before: float = -1.0
    wdl_regret_after: float = -1.0
    wdl_regret_changed: bool = False
    raw_winrate: float = 0.0
    observation_se: float = 0.0
    regret_frozen: bool = False
    nodes_active: bool = False
    regret_diag: LeverStepDiagnostics | None = None
    nodes_diag: LeverStepDiagnostics | None = None


# Sentinel "no absolute cap" for the nodes lever. The nodes-side
# max_step_frac (default 10%) is the real per-iter cap; this absolute fallback
# only matters if max_step_frac is unset. Set high so it never caps the airbag
# (emergency_ease_mult * abs_ease_step), letting the fractional emergency ease
# scale with node count.
_NODES_MAX_STEP_DEFAULT = 1_000_000_000.0


_LEVER_LIVE_FIELDS = (
    "max_step",
    "max_step_frac",
    "ease_step_frac",
    "safety_floor",
    "emergency_ease_step",
    "emergency_ease_mult",
    "recency_half_life",
    "deadband_sigma",
    "degen_step_frac",
    "tighten_gain",
    "tighten_streak_after",
    "tighten_streak_gain",
    "crash_ease_z",
    "crash_ease_min_frac",
)
# Fields where negative values are physically meaningless; clamp at 0.
_LEVER_NONNEG_FIELDS: frozenset[str] = frozenset({
    "max_step", "max_step_frac", "ease_step_frac",
    "emergency_ease_step", "emergency_ease_mult", "recency_half_life", "deadband_sigma",
    "degen_step_frac", "tighten_gain", "tighten_streak_after",
    "tighten_streak_gain", "crash_ease_z", "crash_ease_min_frac",
})


class DifficultyPID:
    """Adaptive difficulty controller — regret + nodes via shared lever logic.

    Two ``_Lever`` instances share the same inverse-fit + dual z-gate code
    via ``_step_lever``; the only difference is ``direction``:
      - regret_lever (direction=-1): lowering regret makes SF stronger.
      - nodes_lever (direction=+1):  raising nodes makes SF stronger.

    Series gate (one-way): regret moves first. Once ``self.wdl_regret`` ≤
    stage_end, the regret lever freezes and the nodes lever takes over for
    the life of this PID. The nodes lever has its own airbag for stage-2
    wr-crash response — keeping the controller a single-knob system in
    each regime so a change has one observable effect.
    """

    def __init__(
        self,
        *,
        initial_nodes: int,
        target_winrate: float = 0.60,
        ema_alpha: float = 0.03,
        min_games_between_adjust: int = 30,
        min_games_for_adjust: int = 0,
        min_nodes: int = 1_000,
        max_nodes: int = 1_000_000,
        # WDL regret bounds + stage gate
        initial_wdl_regret: float = -1.0,
        wdl_regret_min: float = 0.01,
        wdl_regret_max: float = 1.0,
        wdl_regret_stage_end: float = -1.0,
        # Regret lever
        regret_window: int = 20,
        regret_max_step: float = 0.01,
        regret_max_step_frac: float = 0.0,
        regret_ease_step_frac: float = 0.0,
        regret_safety_floor: float = 0.50,
        regret_emergency_ease_step: float = 0.01,
        regret_emergency_ease_mult: float = 0.0,  # 0 = legacy regret airbag; nodes default 2.0
        regret_recency_half_life: float = 0.0,
        regret_deadband_sigma: float = 1.0,
        regret_degen_step_frac: float = 0.5,
        regret_tighten_gain: float = 1.0,
        regret_tighten_streak_after: int = 0,
        regret_tighten_streak_gain: float = 1.0,
        regret_crash_ease_z: float = 0.0,
        regret_crash_ease_min_frac: float = 0.0,
        # Nodes lever — defaults match the prior proportional controller
        nodes_window: int = 20,
        nodes_max_step: float | None = None,
        nodes_max_step_frac: float = 0.10,
        nodes_ease_step_frac: float = 0.0,
        nodes_safety_floor: float = 0.0,
        nodes_emergency_ease_step: float = 0.0,
        nodes_emergency_ease_mult: float = 2.0,
        nodes_recency_half_life: float = 0.0,
        nodes_deadband_sigma: float = 0.0,
        nodes_degen_step_frac: float = 0.5,
        nodes_tighten_gain: float = 1.0,
        nodes_tighten_streak_after: int = 0,
        nodes_tighten_streak_gain: float = 1.0,
        nodes_crash_ease_z: float = 0.0,
        nodes_crash_ease_min_frac: float = 0.0,
    ):
        init = int(initial_nodes)
        nodes_clamped = int(_clamp(init, int(min_nodes), int(max_nodes)))
        self.target = float(target_winrate)
        self.alpha = float(ema_alpha)
        self.min_games_between_adjust = int(min_games_between_adjust)
        # Hard floor on the curriculum sample required to STEP the levers, applied
        # even on the forced iteration-boundary call. A 1-2 game raw winrate is
        # pure noise; when a slow SF opponent starves curriculum-game completion
        # (e.g. 500k-node SF → only ~1-7 finished curriculum games/iter) it was
        # tripping the airbag and blowing regret around. Below this floor we hold
        # the levers and let games_since_adjust accumulate across iterations until
        # enough signal piles up. 0 = disabled (legacy behavior).
        self.min_games_for_adjust = int(min_games_for_adjust)
        self.min_nodes = int(min_nodes)
        self.max_nodes = int(max_nodes)
        # Frozen reference bounds for the opponent_strength metric normalizer.
        # min/max_nodes are live-reloadable (operator ratchets the floor up), but
        # the metric must normalize against a STABLE range — otherwise a floor
        # bump makes the higher node count score as the new "minimum"
        # (contribution 0), depressing the Tune metric / best-regret ranking.
        self.metric_min_nodes = int(min_nodes)
        self.metric_max_nodes = int(max_nodes)
        # Saved node fields the last restore could NOT use (the built value was
        # kept instead). Nonzero means the restart did not resume the saved
        # difficulty -- a step indistinguishable from the net changing. Kept
        # OUT of state_dict (pid_state.json is unchanged); it reaches the
        # iteration result as `pid_restore_fallbacks` via PidResult.
        self.restore_fallbacks = 0

        self._regret_enabled = float(initial_wdl_regret) >= 0.0
        self._regret_gate_enabled = self._regret_enabled and float(wdl_regret_stage_end) >= 0.0
        self.wdl_regret_min = float(wdl_regret_min)
        self.wdl_regret_max = float(wdl_regret_max)
        regret_init = (
            _clamp(float(initial_wdl_regret), self.wdl_regret_min, self.wdl_regret_max)
            if self._regret_enabled else float(initial_wdl_regret)
        )

        if self._regret_gate_enabled:
            self.wdl_regret_stage_end = _clamp(
                float(wdl_regret_stage_end), self.wdl_regret_min, self.wdl_regret_max
            )
            self._regret_stage_complete = float(regret_init) <= float(self.wdl_regret_stage_end)
        else:
            self.wdl_regret_stage_end = float(wdl_regret_stage_end)
            self._regret_stage_complete = True

        self.ema_winrate: float = float(target_winrate)
  # Most recent d(winrate)/d(wdl_regret) from the regret lever's inverse fit,
  # or None until one exists. Read by ``DifficultyState.from_pid`` for the
  # promotion gate's PID-lag confound column; see observe().
        self.last_regret_fit_slope: float | None = None
        self._games_since_adjust = 0
        # Wins/draws/losses accumulated since the last lever step. While the
        # sample floor (or the cadence gate) holds the levers across iterations,
        # these pool the held games so the eventual step scores on the COMBINED
        # sample, not just the iteration that happens to cross the threshold.
        self._held_wins = 0
        self._held_draws = 0
        self._held_losses = 0

        self.regret_lever = _Lever(
            name="regret",
            value=regret_init,
            min_value=self.wdl_regret_min,
            max_value=self.wdl_regret_max,
            direction=-1,  # lowering regret makes harder
            max_step=float(regret_max_step),
            max_step_frac=float(regret_max_step_frac),
            ease_step_frac=float(regret_ease_step_frac),
            safety_floor=float(regret_safety_floor),
            emergency_ease_step=float(regret_emergency_ease_step),
            emergency_ease_mult=float(regret_emergency_ease_mult),
            recency_half_life=float(regret_recency_half_life),
            deadband_sigma=float(regret_deadband_sigma),
            degen_step_frac=float(regret_degen_step_frac),
            tighten_gain=float(regret_tighten_gain),
            tighten_streak_after=int(regret_tighten_streak_after),
            tighten_streak_gain=float(regret_tighten_streak_gain),
            crash_ease_z=float(regret_crash_ease_z),
            crash_ease_min_frac=float(regret_crash_ease_min_frac),
            window=int(regret_window),
        )
        self.nodes_lever = _Lever(
            name="nodes",
            value=float(nodes_clamped),
            min_value=float(self.min_nodes),
            max_value=float(self.max_nodes),
            direction=+1,  # raising nodes makes harder
            max_step=float(nodes_max_step) if nodes_max_step is not None
                else _NODES_MAX_STEP_DEFAULT,
            max_step_frac=float(nodes_max_step_frac),
            ease_step_frac=float(nodes_ease_step_frac),
            safety_floor=float(nodes_safety_floor),
            emergency_ease_step=float(nodes_emergency_ease_step),
            emergency_ease_mult=float(nodes_emergency_ease_mult),
            recency_half_life=float(nodes_recency_half_life),
            deadband_sigma=float(nodes_deadband_sigma),
            degen_step_frac=float(nodes_degen_step_frac),
            tighten_gain=float(nodes_tighten_gain),
            tighten_streak_after=int(nodes_tighten_streak_after),
            tighten_streak_gain=float(nodes_tighten_streak_gain),
            crash_ease_z=float(nodes_crash_ease_z),
            crash_ease_min_frac=float(nodes_crash_ease_min_frac),
            window=int(nodes_window),
        )
        _seed_lever_history(self.regret_lever, target_wr=self.target)
        _seed_lever_history(self.nodes_lever, target_wr=self.target)

    # Compatibility shims — call sites in worker.py / tune/* still read
    # pid.wdl_regret and pid.nodes directly; renaming them is a separate
    # refactor (~48 sites across production + tests).
    @property
    def wdl_regret(self) -> float:
        return float(self.regret_lever.value)

    @wdl_regret.setter
    def wdl_regret(self, value: float) -> None:
        self.regret_lever.value = _clamp(
            float(value), float(self.regret_lever.min_value), float(self.regret_lever.max_value)
        )

    @property
    def nodes(self) -> int:
        # Ceil so a sub-1.0 step in the float lever still produces a visible
        # node change. With round-down, frac=10% at value≈1 (post-airbag floor)
        # ate every step until cumulative drift cleared 1.0 — recovery from
        # the floor took ~10 winning iters before SF visibly strengthened.
        return math.ceil(float(self.nodes_lever.value))

    @nodes.setter
    def nodes(self, value: int) -> None:
        self.nodes_lever.value = float(_clamp(int(value), self.min_nodes, self.max_nodes))

    def refresh_live_params(self, config: dict) -> None:
        """Re-read live-reloadable knobs from a flat config dict.

        Construction-time fields (lever ``window``, regret enable/gate flags)
        stay pinned. Everything else is a scalar attr that can be safely
        overwritten each iteration so live-reloaded yaml takes effect.

        ``min_nodes``/``max_nodes`` ARE live (2026-06-20): raising
        ``sf_pid_min_nodes`` ratchets the (stage-1-frozen) node count up with no
        restart — the intended "bump nodes as regret dips" workflow. Coupling to
        be aware of: in stage 2, raising ``min_nodes`` up to the *current* node
        count makes ``nodes == min_nodes``, which trips the no-ease-headroom guard
        and unfreezes the regret lever — so that one edit both ramps nodes AND
        re-activates the regret knob (a deliberate dual-knob regime, not a bug).
        """
        if "sf_pid_target_winrate" in config:
            self.target = float(config["sf_pid_target_winrate"])
        if "sf_pid_ema_alpha" in config:
            self.alpha = float(config["sf_pid_ema_alpha"])
        if "sf_pid_min_games_between_adjust" in config:
            self.min_games_between_adjust = int(config["sf_pid_min_games_between_adjust"])
        if "sf_pid_min_games_for_adjust" in config:
            self.min_games_for_adjust = int(config["sf_pid_min_games_for_adjust"])
        # A changed limit moves the value at once, like the node bounds below. The
        # lever's own step clamps as well, but not while the win rate is on target.
        # Bad limits keep the previous two: the loader refuses them first, and a
        # raise here would kill the trial. A regret that is not steered (start
        # below 0) keeps its value.
        raw_lo = config.get("sf_pid_wdl_regret_min", self.wdl_regret_min)
        raw_hi = config.get("sf_pid_wdl_regret_max", self.wdl_regret_max)
        limits = regret_limits(raw_lo, raw_hi)
        if limits is None:
            _LOG.warning(
                "PID regret limits NOT changed: sf_pid_wdl_regret_min=%r "
                "sf_pid_wdl_regret_max=%r must be finite, the first not above the "
                "second; keeping [%g, %g]",
                raw_lo, raw_hi, self.wdl_regret_min, self.wdl_regret_max,
            )
        elif limits != (self.wdl_regret_min, self.wdl_regret_max):
            old_lo, old_hi, old_regret = self.wdl_regret_min, self.wdl_regret_max, self.wdl_regret
            self.wdl_regret_min, self.wdl_regret_max = limits
            self.regret_lever.min_value, self.regret_lever.max_value = limits
            if self._regret_enabled:
                self.wdl_regret = old_regret  # the setter clamps
            _LOG.warning(
                "PID regret limits [%g,%g] -> [%g,%g], regret %g -> %g",
                old_lo, old_hi, *limits, old_regret, self.wdl_regret,
            )
        if self._regret_gate_enabled and "sf_pid_wdl_regret_stage_end" in config:
            self.wdl_regret_stage_end = _clamp(
                float(config["sf_pid_wdl_regret_stage_end"]),
                self.wdl_regret_min, self.wdl_regret_max,
            )

        # Node bounds are live so the operator can ratchet the fixed (stage-1)
        # node count up without a restart. Only act when a bound VALUE actually
        # changes. Clamp the accumulator itself, since going through the
        # ceil-based `nodes` property loses precision even on a wider range.
        #
        # Both bounds are parsed BEFORE either is assigned, so a bad max can no
        # longer land after the min has already moved. A value that is not a
        # positive integer keeps BOTH previous bounds and warns: the yaml loader
        # (`flatten_run_config_defaults`) already rejects such an edit as a
        # whole, so reaching here means another route (a hand-built config, a
        # caller that skipped the loader) -- and raising from inside the
        # iteration loop would kill the trial over one typo.
        raw_min = config.get("sf_pid_min_nodes", self.min_nodes)
        raw_max = config.get("sf_pid_max_nodes", self.max_nodes)
        new_min = positive_node_count(raw_min)
        new_max = positive_node_count(raw_max)
        if new_min is None or new_max is None:
            _LOG.warning(
                "PID node bounds NOT changed: sf_pid_min_nodes=%r sf_pid_max_nodes=%r "
                "must both be positive integers; keeping [%d, %d]",
                raw_min, raw_max, self.min_nodes, self.max_nodes,
            )
        elif (new_min, new_max) != (self.min_nodes, self.max_nodes):
            # Normalize inverted live bounds (operator error: floor above ceiling)
            # so the clamp can't strand nodes above max_nodes. Floor yields to the
            # ceiling — the tightest valid range.
            new_min = min(new_min, new_max)
            if (new_min, new_max) != (self.min_nodes, self.max_nodes):
                old_min, old_max, old_nodes = self.min_nodes, self.max_nodes, int(self.nodes)
                self.min_nodes, self.max_nodes = new_min, new_max
                self.nodes_lever.min_value = float(new_min)
                self.nodes_lever.max_value = float(new_max)
                self.nodes_lever.value = _clamp(self.nodes_lever.value, float(new_min), float(new_max))
                # Only on an actual change, and at WARNING: INFO is discarded on
                # some paths here, and the realized value must be verifiable even
                # when the clamp does not bite.
                _LOG.warning(
                    "PID node bounds [%d,%d] -> [%d,%d], nodes %d -> %d",
                    old_min, old_max, new_min, new_max, old_nodes, int(self.nodes),
                )

        _refresh_lever_from_config(self.regret_lever, config, "sf_pid_regret_")
        _refresh_lever_from_config(self.nodes_lever, config, "sf_pid_nodes_")

    def state_dict(self) -> dict:
        return {
            "nodes": int(self.nodes),
            # Stockfish gets the ceiling, but the next fit and step start
            # from the unrounded value. Omit it when the integer suffices
            # so older sealed controller states still round-trip exactly.
            **({"nodes_lever_value": self.nodes_lever.value}
               if self.nodes_lever.value != self.nodes else {}),
            "wdl_regret": float(self.wdl_regret),
            "ema_winrate": float(self.ema_winrate),
            "games_since_adjust": int(self._games_since_adjust),
            "held_wins": int(self._held_wins),
            "held_draws": int(self._held_draws),
            "held_losses": int(self._held_losses),
            "regret_stage_complete": bool(self._regret_stage_complete),
  # Persisted so a restart does not blank the promotion gate's confound
  # column for the iterations before the first post-resume PID step.
            "last_regret_fit_slope": (
                float(self.last_regret_fit_slope)
                if self.last_regret_fit_slope is not None else None
            ),
            "regret_history": [
                [float(x), float(w), float(s)]
                for (x, w, s) in self.regret_lever.history
            ],
            "nodes_history": [
                [float(x), float(w), float(s)]
                for (x, w, s) in self.nodes_lever.history
            ],
            # Frozen so the opponent_strength normalizer survives resumes even
            # after a live node-floor ratchet (see load_state_dict).
            "metric_min_nodes": int(self.metric_min_nodes),
            "metric_max_nodes": int(self.metric_max_nodes),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore controller state. Tolerates legacy ``inverse_history``."""
        # Node fields never raise and never half-apply: a value that cannot be
        # read keeps the just-built one, loudly, and the rest of the state
        # still restores (a raise here made `_init_pid` drop the WHOLE state).
        # A finite number is accepted exactly as before -- truncated, then
        # clamped into the live bounds -- so legacy checkpoints load unchanged.
        self.restore_fallbacks = 0
        raw_nodes = state.get("nodes", self.nodes)
        try:
            restored_nodes = int(raw_nodes)
        except (TypeError, ValueError, OverflowError):
            self.restore_fallbacks += 1
            _LOG.error(
                "PID restore: saved nodes=%r is not a number; using the built %d instead. "
                "This restart does NOT resume the saved difficulty (see "
                "pid_restore_fallbacks in the iteration result).",
                raw_nodes, self.nodes,
            )
        else:
            self.nodes = restored_nodes
            if "nodes_lever_value" in state:
                value = state["nodes_lever_value"]
                # Validate against the saved budget before applying live bounds.
                if (isinstance(value, float) and math.isfinite(value) and value > 0
                        and math.ceil(value) == restored_nodes):
                    self.nodes_lever.value = _clamp(value, float(self.min_nodes), float(self.max_nodes))
                else:
                    self.restore_fallbacks += 1
                    _LOG.error(
                        "PID restore: nodes_lever_value=%r inconsistent with saved nodes=%r; "
                        "using integer budget %d (see pid_restore_fallbacks).",
                        value, raw_nodes, self.nodes,
                    )

        if self._regret_enabled:
            self.wdl_regret = _clamp(
                float(state.get("wdl_regret", self.wdl_regret)),
                self.wdl_regret_min, self.wdl_regret_max,
            )

        self.ema_winrate = float(state.get("ema_winrate", self.ema_winrate))

        # Restore the ORIGINAL frozen metric bounds. The PID is rebuilt from the
        # current (possibly node-ratcheted) yaml before this runs, so re-reading
        # them from the checkpoint keeps opponent_strength normalized against the
        # construction-time range across resumes (Codex review #2 follow-up).
        # Legacy checkpoints without these keys fall back to the just-built value.
        # The pair is validated together and assigned together.
        raw_mmin = state.get("metric_min_nodes", self.metric_min_nodes)
        raw_mmax = state.get("metric_max_nodes", self.metric_max_nodes)
        metric_min = positive_node_count(raw_mmin)
        metric_max = positive_node_count(raw_mmax)
        if metric_min is None or metric_max is None:
            self.restore_fallbacks += 1
            _LOG.error(
                "PID restore: saved metric_min_nodes=%r metric_max_nodes=%r are not "
                "positive integers; using the construction-time [%d, %d] instead "
                "(opponent_strength normalization changes at this restart; see "
                "pid_restore_fallbacks in the iteration result).",
                raw_mmin, raw_mmax, self.metric_min_nodes, self.metric_max_nodes,
            )
        else:
            self.metric_min_nodes, self.metric_max_nodes = metric_min, metric_max

        # `inverse_history` is the pre-2026-04-26-rename key. Drop the
        # fallback once no live training run still has a checkpoint with it
        # (i.e., when every active trial has saved at least once on the new
        # code — first checkpoint after restart suffices).
        regret_hist = state.get("regret_history") or state.get("inverse_history") or []
        nodes_hist = state.get("nodes_history") or []
        for name, lever, saved in (
            ("regret_history", self.regret_lever, regret_hist),
            ("nodes_history", self.nodes_lever, nodes_hist),
        ):
            dropped = _restore_history(lever, saved)
            if dropped:
                # A row that cannot be read is skipped as before, but COUNTED: a
                # silently shortened history changes the inverse fit and so the
                # next difficulty steps (a strict resume refuses on this count).
                self.restore_fallbacks += 1
                _LOG.error(
                    "PID restore: %d of %d saved %s rows are malformed (need three "
                    "finite numbers) and were dropped (see pid_restore_fallbacks "
                    "in the iteration result).",
                    dropped, len(saved) if isinstance(saved, list) else -1, name,
                )

        # If saved history was empty (legacy / pre-seed checkpoints), the
        # construction-time seed entry is now stale because we just restored
        # `nodes` / `wdl_regret` to potentially different values. Re-seed at
        # the restored values so the inverse fit's first anchor point matches
        # current state instead of the configured initial_nodes / initial_regret.
        if not regret_hist:
            _seed_lever_history(self.regret_lever, target_wr=self.target)
        if not nodes_hist:
            _seed_lever_history(self.nodes_lever, target_wr=self.target)

        self._games_since_adjust = int(state.get("games_since_adjust", self._games_since_adjust))
        # Pooled held sample (legacy checkpoints lack these → 0, i.e. start the
        # accumulation fresh; the count above still gates).
        self._held_wins = int(state.get("held_wins", self._held_wins))
        self._held_draws = int(state.get("held_draws", self._held_draws))
        self._held_losses = int(state.get("held_losses", self._held_losses))

        rgc = state.get("regret_stage_complete")
        if rgc is not None and self._regret_gate_enabled:
            self._regret_stage_complete = bool(rgc)

        slope = state.get("last_regret_fit_slope")
        if isinstance(slope, (int, float)) and math.isfinite(float(slope)):
            self.last_regret_fit_slope = float(slope)

    def _no_change_update(
        self,
        err: float,
        *,
        raw_winrate: float = 0.0,
        observation_se: float = 0.0,
        regret_frozen: bool = False,
        nodes_active: bool = False,
    ) -> PIDUpdate:
        return PIDUpdate(
            nodes_before=int(self.nodes),
            nodes_after=int(self.nodes),
            ema_winrate=float(self.ema_winrate),
            err=err,
            adjusted=False,
            wdl_regret_before=float(self.wdl_regret),
            wdl_regret_after=float(self.wdl_regret),
            wdl_regret_changed=False,
            raw_winrate=float(raw_winrate),
            observation_se=float(observation_se),
            regret_frozen=bool(regret_frozen),
            nodes_active=bool(nodes_active),
        )

    def observe(self, *, wins: int, draws: int, losses: int, force: bool = False) -> PIDUpdate:
        games = wins + draws + losses
        if games <= 0:
            return self._no_change_update(0.0)

        raw_wr = (wins + 0.5 * draws) / games
        self.ema_winrate = (1.0 - self.alpha) * self.ema_winrate + self.alpha * raw_wr

        self._games_since_adjust += games
        self._held_wins += wins
        self._held_draws += draws
        self._held_losses += losses
        err = self.ema_winrate - self.target
        se = _observation_se(wins, draws, losses)
        # Hard sample floor: never step the levers (incl. the airbag) on too few
        # curriculum games, even when forced. Unlike min_games_between_adjust this
        # is NOT bypassed by force, and the counter is NOT reset below it, so the
        # sample accumulates across iterations until it's meaningful. The EMA above
        # still updates every iteration.
        below_sample_floor = self._games_since_adjust < self.min_games_for_adjust
        if below_sample_floor or (
            not force and self._games_since_adjust < self.min_games_between_adjust
        ):
            return self._no_change_update(
                err,
                raw_winrate=raw_wr,
                observation_se=se,
            )

        # Step on the POOLED sample accumulated since the last adjust, not just
        # this iteration's games. Under curriculum starvation the iteration that
        # finally crosses the floor can itself be a tiny 1-3 game sweep; scoring
        # the lever (and its airbag, which reads raw_wr — not the EMA) on that
        # lone sample would let a 0% boundary iter trip the airbag exactly as if
        # the floor weren't there. The pooled winrate/se are the real signal the
        # floor promised. (Normal non-starved operation resets every iter, so the
        # pool is just the current iteration and behavior is unchanged.)
        held_games = self._held_wins + self._held_draws + self._held_losses
        step_raw_wr = (self._held_wins + 0.5 * self._held_draws) / held_games
        step_se = _observation_se(self._held_wins, self._held_draws, self._held_losses)

        nodes_before = self.nodes
        regret_before = self.wdl_regret

        # Regret lever freezes one-way once the stage gate fires; otherwise
        # a stage-2 wr dip would trip its airbag and double-mutate alongside
        # the nodes lever, hiding cause from effect. Exception: if the nodes
        # lever has no ease-direction headroom (already at min_nodes), there's
        # no stage-2 channel to handle a winrate drop — unfreeze regret so the
        # controller still has an ease lever instead of wedging.
        regret_changed = False
        regret_diag = None
        regret_frozen = (
            self._regret_gate_enabled
            and self._regret_stage_complete
            and self.nodes > self.min_nodes
        )
        if self._regret_enabled and not regret_frozen:
            regret_diag = _step_lever(
                self.regret_lever,
                target_wr=self.target, raw_wr=step_raw_wr,
                ema_wr=self.ema_winrate, ema_alpha=self.alpha, se=step_se,
            )
            regret_changed = bool(regret_diag.changed)
  # Keep the fit slope readable AFTER observe() returns. The promotion
  # gate needs d(winrate)/d(regret) to size the difficulty gap between
  # its two arms in Elo, and it runs earlier in the iteration than the
  # PID does -- so it reads the most recent fit rather than this one.
  # Keep the last estimate when a deadband or fixed airbag skips the fit. The
  # slope is a slowly-varying regression over the lever's history, and
  # the last real estimate is a better answer than "unknown" for an
  # iteration where the controller simply chose not to move.
            if regret_diag.fit_slope is not None:
                self.last_regret_fit_slope = float(regret_diag.fit_slope)
            if self._regret_gate_enabled:
                regret_end = _clamp(
                    self.wdl_regret_stage_end, self.wdl_regret_min, self.wdl_regret_max
                )
                if self.wdl_regret <= regret_end:
                    self._regret_stage_complete = True

        nodes_changed = False
        nodes_diag = None
        # Nodes lever runs when nodes is the active controller — either regret
        # is disabled entirely (initial_wdl_regret<0 → nodes is the only knob)
        # or the stage gate is wired up AND has fired (regret descended to the
        # floor and is intentionally handing off). With regret enabled but
        # gate disabled (stage_end=-1, "no second stage"), stage_complete is
        # set True unconditionally at construction; without this guard that
        # silently gave a dual-knob system — regret AND nodes both moving each
        # iter, with nodes ratcheting up as the model won, making SF steadily
        # harder behind our backs.
        nodes_active = (
            not self._regret_enabled
            or (self._regret_gate_enabled and self._regret_stage_complete)
        )
        if nodes_active:
            nodes_diag = _step_lever(
                self.nodes_lever,
                target_wr=self.target, raw_wr=step_raw_wr,
                ema_wr=self.ema_winrate, ema_alpha=self.alpha, se=step_se,
            )
            nodes_changed = bool(nodes_diag.changed)

        self._games_since_adjust = 0
        self._held_wins = self._held_draws = self._held_losses = 0
        nodes_after = int(self.nodes)
        adjusted = bool(regret_changed) or bool(nodes_changed) or (nodes_after != nodes_before)

        return PIDUpdate(
            nodes_before=nodes_before,
            nodes_after=nodes_after,
            ema_winrate=float(self.ema_winrate),
            err=err,
            adjusted=bool(adjusted),
            wdl_regret_before=regret_before,
            wdl_regret_after=float(self.wdl_regret),
            wdl_regret_changed=bool(regret_changed),
            # Report the pooled sample the step actually scored on (not just this
            # iteration's games), so the dashboard's raw_winrate matches the
            # signal that moved the levers.
            raw_winrate=float(step_raw_wr),
            observation_se=float(step_se),
            regret_frozen=bool(regret_frozen),
            nodes_active=bool(nodes_active),
            regret_diag=regret_diag,
            nodes_diag=nodes_diag,
        )


def _refresh_lever_from_config(lever: _Lever, config: dict, prefix: str) -> None:
    """Update ``lever``'s live-reloadable knobs from ``config[f"{prefix}{field}"]``."""
    for field_name in _LEVER_LIVE_FIELDS:
        key = f"{prefix}{field_name}"
        if key not in config:
            continue
        value = float(config[key])
        if field_name == "degen_step_frac":
            value = _clamp(value, 0.0, 1.0)
        elif field_name in _LEVER_NONNEG_FIELDS:
            value = max(0.0, value)
        setattr(lever, field_name, value)


def _restore_history(lever: _Lever, saved: object) -> int:
    """Replace ``lever.history`` with the readable rows of ``saved``.

    Returns the number of rows DROPPED (not three finite numbers); the caller
    counts any drop as a restore fallback.
    """
    if not saved:
        return 0
    if not isinstance(saved, (list, tuple)):
        lever.history.clear()
        return 1
    lever.history.clear()
    dropped = 0
    for entry in saved:
        try:
            x, w, s = float(entry[0]), float(entry[1]), float(entry[2])
        except (TypeError, ValueError, IndexError, KeyError):
            dropped += 1
            continue
        if not (math.isfinite(x) and math.isfinite(w) and math.isfinite(s)):
            dropped += 1
            continue
        lever.history.append((x, w, s))
    return dropped


def _seed_lever_history(lever: _Lever, *, target_wr: float) -> None:
    """Replace history with a single anchor entry at the lever's current value.

    The inverse fit needs ≥3 points to activate, so seeding gives it a head
    start; without it the first 2 real observations produce no fit and the
    controller blindly explores. The seed encodes "until proven otherwise,
    assume the current value yields target_wr" — biases the fit toward
    holding still rather than ramping. recency_half_life ages it out within
    a window once real data arrives.
    """
    lever.history.clear()
    lever.history.append((float(lever.value), float(target_wr), _OBSERVATION_SE_FLOOR))


def pid_from_config(config: dict) -> DifficultyPID:
    """Construct a DifficultyPID from a flat config dict (yaml-flattened)."""
    raw_lo = config.get("sf_pid_wdl_regret_min", 0.01)
    raw_hi = config.get("sf_pid_wdl_regret_max", 1.0)
    limits = regret_limits(raw_lo, raw_hi)
    if limits is None:
        raise ValueError(
            f"sf_pid_wdl_regret_min={raw_lo!r} and sf_pid_wdl_regret_max={raw_hi!r} "
            "must be finite numbers, the first not above the second"
        )
    return DifficultyPID(
        initial_nodes=int(config.get("sf_nodes", 500)),
        target_winrate=float(config.get("sf_pid_target_winrate", 0.60)),
        ema_alpha=float(config.get("sf_pid_ema_alpha", 0.03)),
        min_games_between_adjust=int(config.get("sf_pid_min_games_between_adjust", 10)),
        min_games_for_adjust=int(config.get("sf_pid_min_games_for_adjust", 0)),
        min_nodes=int(config.get("sf_pid_min_nodes", 100)),
        max_nodes=int(config.get("sf_pid_max_nodes", 50000)),
        initial_wdl_regret=float(config.get("sf_pid_wdl_regret_start", -1.0)),
        wdl_regret_min=limits[0],
        wdl_regret_max=limits[1],
        wdl_regret_stage_end=float(config.get("sf_pid_wdl_regret_stage_end", -1.0)),
        regret_window=int(config.get("sf_pid_regret_window", 20)),
        regret_max_step=float(config.get("sf_pid_regret_max_step", 0.01)),
        regret_max_step_frac=float(config.get("sf_pid_regret_max_step_frac", 0.0)),
        regret_ease_step_frac=float(config.get("sf_pid_regret_ease_step_frac", 0.0)),
        regret_safety_floor=float(config.get("sf_pid_regret_safety_floor", 0.50)),
        regret_emergency_ease_step=float(config.get("sf_pid_regret_emergency_ease_step", 0.01)),
        regret_emergency_ease_mult=float(config.get("sf_pid_regret_emergency_ease_mult", 0.0)),
        regret_recency_half_life=float(config.get("sf_pid_regret_recency_half_life", 0.0)),
        regret_deadband_sigma=float(config.get("sf_pid_regret_deadband_sigma", 1.0)),
        regret_degen_step_frac=float(config.get("sf_pid_regret_degen_step_frac", 0.5)),
        regret_tighten_gain=float(config.get("sf_pid_regret_tighten_gain", 1.0)),
        regret_tighten_streak_after=int(config.get("sf_pid_regret_tighten_streak_after", 0)),
        regret_tighten_streak_gain=float(config.get("sf_pid_regret_tighten_streak_gain", 1.0)),
        regret_crash_ease_z=float(config.get("sf_pid_regret_crash_ease_z", 0.0)),
        regret_crash_ease_min_frac=float(config.get("sf_pid_regret_crash_ease_min_frac", 0.0)),
        nodes_window=int(config.get("sf_pid_nodes_window", 20)),
        nodes_max_step=float(config["sf_pid_nodes_max_step"])
            if "sf_pid_nodes_max_step" in config else None,
        nodes_max_step_frac=float(config.get("sf_pid_nodes_max_step_frac", 0.10)),
        nodes_ease_step_frac=float(config.get("sf_pid_nodes_ease_step_frac", 0.0)),
        nodes_safety_floor=float(config.get("sf_pid_nodes_safety_floor", 0.0)),
        nodes_emergency_ease_step=float(config.get("sf_pid_nodes_emergency_ease_step", 0.0)),
        nodes_emergency_ease_mult=float(config.get("sf_pid_nodes_emergency_ease_mult", 2.0)),
        nodes_recency_half_life=float(config.get("sf_pid_nodes_recency_half_life", 0.0)),
        nodes_deadband_sigma=float(config.get("sf_pid_nodes_deadband_sigma", 0.0)),
        nodes_degen_step_frac=float(config.get("sf_pid_nodes_degen_step_frac", 0.5)),
        nodes_tighten_gain=float(config.get("sf_pid_nodes_tighten_gain", 1.0)),
        nodes_tighten_streak_after=int(config.get("sf_pid_nodes_tighten_streak_after", 0)),
        nodes_tighten_streak_gain=float(config.get("sf_pid_nodes_tighten_streak_gain", 1.0)),
        nodes_crash_ease_z=float(config.get("sf_pid_nodes_crash_ease_z", 0.0)),
        nodes_crash_ease_min_frac=float(config.get("sf_pid_nodes_crash_ease_min_frac", 0.0)),
    )
