from __future__ import annotations

import dataclasses
import hashlib
import logging
import stat
import sys
import math
import threading
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from zclip import ZClip

from chess_anti_engine.utils.amp import inference_autocast
from chess_anti_engine.utils.atomic import atomic_write

if TYPE_CHECKING:
    from .frozen_policy_anchor import FrozenPolicyAnchor

try:
    from torch.utils.tensorboard import SummaryWriter as _ImportedSummaryWriter

    _SummaryWriter: Any = _ImportedSummaryWriter
except ImportError:  # pragma: no cover
  # ⚑ ImportError ONLY, and the narrowing is the point. This used to be
  # `except Exception`, which caught not just the intended "tensorboard is not
  # installed" but ANY failure inside a tensorboard that IS installed -- a
  # version incompatibility, a broken transitive dep, a protobuf mismatch.
  # The fallback's methods are `pass`, so the run then produced no event files
  # and said nothing, and every `self.writer.add_scalar(...)` in this file was
  # a silent no-op. This repo has a documented incident where flat live
  # progress signals let a real degradation go unread; a metrics writer that
  # can quietly become a no-op is the same family. A genuine breakage now
  # propagates at import instead of being absorbed as "not installed", and the
  # intended case still works and now says so.
    import logging as _logging

    _logging.getLogger(__name__).warning(
        "tensorboard is not installed: SummaryWriter falls back to a no-op and "
        "NO scalar metrics will be recorded for this run (install the `train` "
        "extra to restore them)",
    )

    class _FallbackSummaryWriter:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:  # skylos: ignore (stub signature parity)
            pass

        def add_scalar(self, *_args: Any, **_kwargs: Any) -> None:  # skylos: ignore (stub signature parity)
            pass

        def close(self) -> None:
            pass

    _SummaryWriter = _FallbackSummaryWriter

from chess_anti_engine.encoding.lc0 import (
    LC0_FULL,
    normalize_lc0_history_encoding,
    uses_lc0_root_history,
    uses_lc0_root_legacy_meta,
)
from chess_anti_engine.config_keys import TRAINER_WEIGHT_KEYS
from chess_anti_engine.model import ModelConfig, checkpoint_arch
from chess_anti_engine.model.pair_links import is_link_table
from chess_anti_engine.train.eval_ruler import call_closure, eval_ruler_id
from chess_anti_engine.train.target_builder import (
    DEFAULT_CATEGORICAL_BINS,
    CategoricalTargetParams,
    SfRebuildCoverage,
    SfTargetParams,
    rebuild_categorical_target_in_arrays,
    rebuild_sf_targets_in_arrays,
    rebuild_sf_wdl_batch,
)
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.moves import torch_maps
from chess_anti_engine.replay.augment import (
    maybe_mirror_batch_arrays,
    maybe_mirror_samples,
)
from chess_anti_engine.replay.buffer import ReplayBuffer, ReplaySample
from chess_anti_engine.replay.dataset import collate, collate_arrays
from chess_anti_engine.replay.shard import (
    INPUT_HISTORY_ENCODING_ARRAY_KEY,
    SF_EVAL_PV_CHECKED_FIELD,
    SF_EVAL_PV_ORPHAN_FIELD,
    sf_eval_pv_orphan_flags,
)

from .aurora import AURORA_WIDE_POLAR_KEY, AuroraWithAuxAdam, OptimizerStepFailed
from .aux_nadamw import (
    AUX_OPTIMIZER_KEY,
    AUX_OPTIMIZERS,
    NADAMW_BETAS,
    NADAMW_EPS,
    nadamw_group_settings,
    runs_nadamw,
)
from .compile_probe import CompileProbe, apply_compile
from .pass_graph import PassGraph, PassResult, Record
from .constants import DEFAULT_GUMBEL_TOPK, normalize_gumbel_topk
from .losses import (
    EXACT_OBJECTIVE_NAMES,
    SfPolicyFloorParams,
    SfShapeParams,
    align_policy_mask,
    align_policy_target,
    apply_policy_mask_to_logits,
    compute_loss,
    _compute_sf_wdl_mask,
    _normalize_sf_wdl_probs,
    normalize_value_blend_fracs,
    policy_target_temp_active,
    resolve_sf_regret_gate_keys,
    retemper_main_policy_target,
    search_inclusion_guarantee_tau,
    warn_if_below_search_inclusion,
    wdl_brier_ece_from_stats,
    wdl_calibration_stats,
)
from .sparse_sf_ce import sparse_sf_policy_availability
from .muon import MuonWithAuxAdam
from .soda import SODA_STEP_KEY, SODAWeightDecayWrapper, mark_soda_weight_decay_groups

SummaryWriter = _SummaryWriter  # skylos: ignore (used via runtime fallback)


def _restore_nadam_host_scalars(optimizer: torch.optim.Optimizer) -> None:
    """Restore NAdam's non-capturable scalar placement after any state load.

    Covers ``torch.optim.NAdam`` and the groups of Muon / Aurora that run its
    rule (``aux_nadamw``)."""
    whole = isinstance(optimizer, torch.optim.NAdam)
    for group in optimizer.param_groups:
        if group.get("capturable", False) or not (whole or runs_nadamw(group)):
            continue
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            if not state:
                continue
            for key in ("step", "mu_product"):
                value = state.get(key)
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    # NAdam initializes these on CPU when not capturable, but
                    # torch.load(map_location=device) moves step to CUDA and
                    # Optimizer.load_state_dict casts mu_product there even
                    # from a CPU checkpoint. Eager NAdam reads both via .item()
                    # per parameter/update. Restore placement, not their value,
                    # dtype or shape; moments must stay with the parameters.
                    state[key] = value.to(device="cpu")


class UnsupportedWarmStartError(Exception):
    """This optimizer layout cannot be warm-started across a parameter change.

    ⚑ NOT a subclass of ``ValueError``/``RuntimeError``, deliberately: the
    generic handler in ``Trainer.load`` catches those and reports
    *"Optimizer state incompatible with new model layout"*, which is a
    MISATTRIBUTION here. The layout is fine; the warm-start machinery does not
    cover it. A dedicated type gets a dedicated message naming the exact config
    combination, so an operator is told the combination is unsupported instead
    of hunting a layout bug that does not exist.

    Two combinations raise it, both found by independent review of PR #439 and
    both **unreachable from production**, which runs ``optimizer: aurora`` +
    ``matrix_optimizer_scope: mlp_out`` with no ``weight_decay_mode`` key:

    * ``weight_decay_mode: soda`` reaching the NAME-based re-key. The re-key
      reconstructs ``{state, param_groups}`` and nothing else, so
      ``SODAWeightDecayWrapper``'s top-level ``soda_anchors`` is dropped; its
      ``load_state_dict`` then finds an anchor missing for every marked
      parameter and raises, and the whole optimizer cold-starts.
    * ``optimizer: soap`` with a non-default matrix scope, which builds a
      ``_ChainedOptimizer`` whose state lives in its CHILDREN while the outer
      ``state`` stays empty. ``reset_mismatched_optimizer_state`` sweeps the
      outer view, finds nothing, and leaves donor-shaped moments under resized
      tensors -- silent until the first child ``opt.step()``.

    ⚑ PR #439 does not create either defect; the ``_ChainedOptimizer`` nesting
    is documented at its construction site. What #439 changes is WHO CAN REACH
    them: before it, ``aux_policy_head_dim`` did not exist on ``main``, so no
    ``main``-based warm start could resize the auxiliary heads. Widening
    reachability without widening the guard is this repo's signature defect, so
    the combinations are refused here rather than filed. Refusing means the
    donor state is discarded and the run cold-starts -- loud and bounded --
    instead of training on moments that belong to other tensors.

    The real fix (carry wrapper keys through the re-key; recurse the sweep into
    child optimizers) is optimizer-state surgery on warm-start code and belongs
    in its own reviewed PR, not in a forward-port bridge.
    """


@dataclass(frozen=True)
class CheckpointLoadReport:
    """What ``Trainer.load`` actually restored from a ``trainer.pt``.

    ``Trainer.load`` is deliberately tolerant: it is the warm-start loader as
    well as the resume loader, so a missing or incompatible optimizer,
    scheduler, ZClip EMA, step or peak LR falls back to a fresh value with at
    most a log line. A warm start wants that. A resume of the SAME trial must
    not: model, optimizer, RNG, sampler and schedule are restored together or
    not at all. This record is what lets the resume path
    (``tune.trainable_init._restore_from_ray_checkpoint``) tell the two apart
    without re-reading the checkpoint.

    ``payload_keys`` is the set of top-level keys the file carried; the
    ``model_*`` tuples are ``TolerantLoadReport``'s (tensors left at their
    fresh initialisation, or checkpoint tensors the model ignored).
    """

    payload_keys: frozenset[str]
    model_missing: tuple[str, ...]
    model_shape_skipped: tuple[str, ...]
    model_unexpected: tuple[str, ...]
    optimizer_restored: bool
    scheduler_restored: bool
    swa_expected: bool
    swa_restored: bool
    # Parameters whose optimizer moments were DROPPED after an accepted load
    # (``reset_mismatched_optimizer_state``): they restart at zero moments.
    optimizer_slots_reset: tuple[str, ...] = ()
    # ``load_zclip_state`` took the checkpoint's adaptive EMA. False with
    # ``zclip_payload_poisoned`` is the loader's deliberate refusal of a
    # non-finite or negative-variance EMA (a fresh warmup is the designed
    # recovery from a poisoned clipper); False without it is a lost EMA.
    zclip_restored: bool = True
    zclip_payload_poisoned: bool = False
    # The optimizer payload was ACCEPTED, the checkpoint had trained
    # (``step > 0``), yet some optimizer PART holds no per-parameter state at
    # all (``optimizer_parts_without_state``: the whole optimizer, or one child
    # of a chained one): its moments would cold-start while
    # ``optimizer_restored`` reads True. Individual parameters may legitimately
    # lack slots -- unused ones -- so only an all-empty part is decided.
    optimizer_state_empty: bool = False
    optimizer_empty_parts: tuple[str, ...] = ()
    # torch's global CPU/CUDA generator states (``torch_rng`` in trainer.pt,
    # written since #1627). ``Trainer.load`` never installs them -- a warm start
    # must keep its own seed -- the same-trial resume path does, through
    # ``restore_checkpoint_torch_rng``, which sets ``torch_rng_restored``.
    torch_rng_recorded: bool = False
    torch_rng_restored: bool = False
    # Restored on a CPU resume with the recorded CUDA generator states skipped
    # (they cannot be installed without CUDA and drive nothing on CPU).
    torch_rng_cuda_skipped: bool = False
    # Restored on a CUDA resume of a checkpoint that recorded no CUDA generator
    # state (written by a process that never initialised CUDA): only the CPU
    # generator was installed; the CUDA generators keep this process's seed.
    torch_rng_cuda_unrecorded: bool = False
    # Why an ACCEPTED scheduler payload still did not restore the saved state
    # (``scheduler_payload_problem`` or a post-load mismatch); "" otherwise.
    scheduler_problem: str = ""


def torch_rng_state() -> dict[str, Any]:
    """torch's global generator states: CPU always, CUDA when CUDA is already
    initialised in this process (never initialised just to read it)."""
    out: dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["torch_cuda"] = torch.cuda.get_rng_state_all()
    return out


def cuda_rng_installable(state: Any) -> bool:
    """True when ``state``'s CUDA generator states (if any) fit this process."""
    cuda = state.get("torch_cuda") if isinstance(state, dict) else None
    return cuda is None or (
        torch.cuda.is_available() and len(cuda) == torch.cuda.device_count()
    )


def set_torch_rng_state(state: Any, *, skip_cuda: bool = False) -> str | None:
    """Install a ``torch_rng_state()`` payload; returns None, or why it could not.

    ``skip_cuda`` installs only the CPU generator (a CPU resume, where the CUDA
    generators drive nothing).
    """
    if not isinstance(state, dict) or "torch_cpu" not in state:
        return "the torch_rng payload is malformed"
    cuda = None if skip_cuda else state.get("torch_cuda")
    if cuda is not None:
        if not torch.cuda.is_available():
            return "it recorded CUDA generator states but CUDA is not available"
        if len(cuda) != torch.cuda.device_count():
            return (
                f"it recorded {len(cuda)} CUDA generator state(s) but this process "
                f"sees {torch.cuda.device_count()} device(s)"
            )
    try:
        # `Trainer.load` maps the payload onto the training device; generator
        # states must be CPU ByteTensors.
        torch.set_rng_state(state["torch_cpu"].detach().cpu())
        if cuda is not None:
            torch.cuda.set_rng_state_all([t.detach().cpu() for t in cuda])
    except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
        return f"installing it failed: {exc}"
    return None


# The fields each scheduler's POSITION depends on. Only these must be present
# and must load back equal; other keys (torch's private bookkeeping such as
# `_step_count`, `_is_initial`, `_get_lr_called_within_step`, which come and go
# between torch versions) differing is a WARNING, not a refusal. A class not
# listed falls back to every key of a freshly built scheduler.
SCHEDULER_POSITION_FIELDS: dict[str, tuple[str, ...]] = {
    "_SqrtReleaseLRScheduler": ("base_lrs", "_last_lr", "last_epoch"),
    "CosineAnnealingWarmRestarts": (
        "last_epoch", "T_cur", "T_i", "T_0", "T_mult", "eta_min", "base_lrs", "_last_lr",
    ),
}


def scheduler_position_fields(live_class: str, fresh: dict[str, Any]) -> tuple[str, ...]:
    return SCHEDULER_POSITION_FIELDS.get(live_class, tuple(sorted(fresh)))


def scheduler_payload_problem(
    saved: Any, fresh: dict[str, Any], *, saved_class: Any, live_class: str,
) -> tuple[str, str]:
    """``(problem, warning)`` for a saved scheduler entry against the live one.

    ``problem`` (refuses a same-trial resume): not a mapping; a recorded class
    (``scheduler_class``, written since #1627) that differs from the live one;
    or a missing position field (``SCHEDULER_POSITION_FIELDS``). ``warning``:
    other keys present on one side only. Older checkpoints carry no class and
    their complete entries are accepted as before.
    """
    if not isinstance(saved, dict):
        return f"the scheduler entry is a {type(saved).__name__}, not a state mapping", ""
    if saved_class is not None and str(saved_class) != live_class:
        return f"the checkpoint's scheduler is a {saved_class}, this run builds a {live_class}", ""
    required = scheduler_position_fields(live_class, fresh)
    missing = sorted(set(required) - set(saved))
    if missing:
        return f"the scheduler entry lacks {missing}", ""
    other = sorted((set(fresh) ^ set(saved)) - set(required))
    warning = (
        f"scheduler keys outside the position fields differ from this torch's "
        f"(ignored): {other}" if other else ""
    )
    return "", warning


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def zclip_payload_is_poisoned(state: Any) -> bool:
    """True for a ZClip payload ``load_zclip_state`` refuses as poisoned.

    Mirrors that method's two deliberate refusals (non-finite mean/var/buffer,
    negative variance); malformed or absent payloads are NOT poisoned, they
    are missing state.
    """
    if not isinstance(state, dict):
        return False
    try:
        mean, var = state.get("mean"), state.get("var")
        values = [float(v) for v in (mean, var, *(state.get("buffer") or [])) if v is not None]
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in values):
        return True
    return var is not None and float(var) < 0.0


class UntrustedOptimizerStateError(ValueError):
    """The donor optimizer state could not be re-keyed by NAME, and its INDEX
    order must not be trusted either.

    ⚑ This type exists because "cannot remap" splits into two cases that need
    OPPOSITE handling, and conflating them silently corrupts a warm start:

    * **Not applicable** — an ordinary resume where the live and donor names are
      identical, or a checkpoint whose manifest is unreadable. Nothing needs
      re-keying; the positional ``load_state_dict`` below is exactly right, and
      declining silently is correct. Those paths still ``return None``.
    * **Untrusted** — a donor name that resolves to nothing, a moment tensor
      whose shape disagrees with the parameter it claims to belong to, or
      duplicate slot ids. Here the name mapping is KNOWN to be unreliable, and
      optimizer state is keyed by an integer index into the flattened
      ``param_groups`` order, so falling back to a positional load hands every
      parameter some OTHER parameter's moments.

    Measured by independent review 2026-08-14, on both live optimizer layouts:
    with the counts equal, that fallback installed state that is non-empty,
    correctly shaped, steppable, **wrong, and silent** — no warning, and
    ``optimizer_state_loaded`` left True so the scheduler and zclip were
    restored on top of it. ``reset_mismatched_optimizer_state`` cannot catch it,
    because the shapes match by construction.

    So an untrusted mapping REFUSES the positional load and cold-starts instead.
    That costs the donor moments and biases the first iterations, which is a real
    price — but absent moments are loud and bounded, while wrong moments are
    undetectable by every instrument downstream.
    """


class _TrainBatchIterator:
    """Keep replay prefetch alive across optimizer steps and CUDA retries."""

    def __init__(
        self,
        factory: Callable[[int], Iterator[dict[str, torch.Tensor]]],
        count: int,
    ) -> None:
        self._factory = factory
        self._current = factory(max(0, int(count)))
        self._extra_count = 0
        self._closed = False
        self.consumed = 0

    def __iter__(self) -> _TrainBatchIterator:
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self._closed:
            raise StopIteration
        while True:
            try:
                batch = next(self._current)
            except StopIteration:
                if self._extra_count <= 0:
                    raise
                count = self._extra_count
                self._extra_count = 0
                self._current = self._factory(count)
                continue
            self.consumed += 1
            return batch

    def add_retry_batches(self, count: int) -> None:
        if self._closed:
            raise RuntimeError("cannot extend a closed training batch iterator")
        self._extra_count += max(0, int(count))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._current, "close", None)
        if callable(close):
            close()


@dataclass
class _BatchPrefetchSplitTiming:
    """Opt-in CPU spans inside the existing `next(batches)` wall phase.

    These are subsets, not additional partition phases. Synchronous sampling
    has its own span; the remainder includes exact-overlap H2D retirement.
    """

    future_wait_s: float = 0.0
    host_sample_s: float = 0.0
    tensor_issue_s: float = 0.0
    future_calls: int = 0
    host_sample_calls: int = 0
    tensor_calls: int = 0


def _guard_exact_host_overlap(
    source: Iterator[dict[str, torch.Tensor]], buf: object, count: int,
) -> Generator[dict[str, torch.Tensor], None, None]:
    """Join the producer and prove delivery and natural exhaustion per window."""
    begin = getattr(buf, "begin_overlap", None)
    mark = getattr(buf, "mark_overlap_delivery", None)
    end = getattr(buf, "end_overlap", None)
    close = getattr(source, "close", None)
    if (not callable(begin) or not callable(mark)
            or not callable(end) or not callable(close)):
        raise RuntimeError("exact host overlap lacks delivery/close guard")

    wanted = max(0, int(count))
    delivered = 0
    failed = False
    exhausted = False
    begin()
    try:
        for _ in range(wanted):
            try:
                batch = next(source)
            except StopIteration as exc:
                raise RuntimeError("exact host-overlap source ended before window") from exc
            mark()
            delivered += 1
            yield batch
    except BaseException as exc:
        # Closing after the last yield is clean only if the source also ends
        # naturally. Closing earlier must never drain or sample another row.
        failed = not isinstance(exc, GeneratorExit) or delivered != wanted
        raise
    finally:
        try:
            if delivered == wanted and not failed:
                try:
                    next(source)
                except StopIteration:
                    exhausted = True
                else:
                    raise RuntimeError("exact host-overlap source yielded extra batch")
        except BaseException:
            failed = True
            raise
        finally:
            try:
                # The source owns its one producer and any in-flight H2D copy.
                close()
            except BaseException:
                failed = True
                raise
            finally:
                end(aborted=failed or delivered != wanted or not exhausted)


class _DeviceLossSums:
    """``compute_loss`` scalars accumulated ON DEVICE, one host transfer per window.

    ⚑ WHAT THIS REMOVES. ``Trainer._extract_loss_scalars`` materializes its
    stack with ``.tolist()``, and on CUDA that is a HOST SYNC: the training
    thread blocks on everything queued so far immediately after
    ``loss.backward()`` -- before zclip, the matrix grad norm and the optimizer
    step have even been ENQUEUED. It is paid once per microbatch. This class
    holds the same detached scalars as 0-dim device tensors and adds them
    there, so the window pays ONE transfer, taken in ``train_steps`` where the
    window's metrics are assembled.

    ⚑ BIT-EXACT, NOT "close enough". Every value is cast to float64 on arrival
    -- lossless from bf16/fp32 -- and the additions happen in the SAME ORDER
    the host loop used: microbatches accumulate into a per-step instance,
    per-step instances ``merge`` into the window instance. IEEE-754 double
    addition is deterministic, so the window totals equal the ones the
    ``float(...)`` path produced, digit for digit.
    ``tests/test_train_window_loss_sync.py`` asserts ``==``, not ``approx``.

    ⚑ THE PER-STEP INSTANCE IS NOT AN OPTIMIZATION, IT IS THE RETRY SEMANTICS.
    ``train_steps`` throws a step's ``step_sums`` away when a transient CUDA
    error forces a retry, and commits it only on success. Accumulating
    straight into the window sum would double-count every retried step.

    ⚑ ``_extract_loss_scalars`` ITSELF IS DELIBERATELY UNTOUCHED. It sits
    inside ``call_closure(Trainer._compute_metrics)`` -- the frozen holdout
    ruler's source digest -- so editing its body moves ``v1:full_pass:...`` and
    fires a best-model handover on every running trial. This class is the
    TRAINING path's accumulator; the eval path still calls the original, whose
    per-batch sync is not on the hot loop (``_compute_metrics`` runs once per
    iteration, under ``torch.no_grad``).
    """

    __slots__ = ("_names", "_vec")

    def __init__(self) -> None:
        self._names: list[str] = []
        self._vec: torch.Tensor | None = None

    def add_losses(
        self,
        losses: Mapping[str, torch.Tensor],
        *,
        total_override: torch.Tensor | None = None,
        total_scale: float = 1.0,
        mean_weight: float = 1.0,
    ) -> None:
        """One microbatch's scalars, with ``_extract_loss_scalars``' semantics.

        Same key rename (``total`` -> ``loss``), same ``total_override`` /
        ``total_scale`` treatment of the gradient-accumulation divisor -- the
        DIVIDED loss is what gets materialized and the scale is applied after,
        so the reported number is the undivided total either way.

        ⚑ ONE ``stack`` and ONE cast per microbatch, not a cast per key (Codex
        review, PR #496): ``compute_loss`` returns dozens of scalars, and on a
        launch-bound step a kernel per key per microbatch is the very overhead
        this class exists to remove. ``stack`` promotes exactly as the old
        ``_extract_loss_scalars`` stack did, so a mixed bf16/fp32 dict lands
        in the same dtype before the lossless widen to float64.
        """
        names: list[str] = []
        scalars: list[torch.Tensor] = []
        total_at = -1
        for key, tensor in losses.items():
            src = total_override if (key == "total" and total_override is not None) else tensor
            if key == "total":
                total_at = len(names)
                names.append("loss")
            else:
                names.append(key)
            scalars.append(src)
        if not scalars:
            return
  # `detach` AFTER the stack: it is a view op, not a kernel, but it is still
  # one dispatch per key, and the test below pins the dispatch count to be
  # independent of the key count.
        vec = torch.stack(scalars).detach().to(torch.float64)
        if total_at >= 0 and float(total_scale) != 1.0:
            vec[total_at] = vec[total_at] * float(total_scale)
        if float(mean_weight) != 1.0:
            # Raw numerator/denominator/count scalars are already row sums.
            # Every other value is a batch mean and needs a row-count weight
            # before pooling ragged exact batches. One vector multiply keeps
            # this to a single dispatch on the exact-epoch-only path.
            raw_keys = _RAW_SUM_LOSS_KEYS | {
                "disarmed_nonfinite_terms", "blend_unclaimed_nonfinite_rows",
            }
            weights = vec.new_tensor([
                1.0 if key in raw_keys else float(mean_weight)
                for key in losses
            ])
            vec = vec * weights
        self._accumulate(names, vec)

    def merge(self, other: _DeviceLossSums) -> None:
        """Commit a completed step's sums into this window's sums."""
        if other._vec is not None:
            self._accumulate(other._names, other._vec)

    def _accumulate(self, names: list[str], vec: torch.Tensor) -> None:
        if self._vec is None:
            self._names = list(names)
  # `+ 0.0`, not a bare store: the host fold began every key with
  # `0.0 + v`, which turns a `-0.0` first value into `+0.0`. One elementwise
  # kernel per instance keeps the sign of zero bit-identical too (found by the
  # independent review's probe against the real `_extract_loss_scalars`).
            self._vec = vec + 0.0
            return
        if names == self._names:
  # One elementwise kernel: per key, the same float64 add in the same order
  # the host fold performed -- bit-identical by construction.
            self._vec = self._vec + vec
            return
  # Key sets drift only when an optional term (a channel-balance loss, a
  # disarmed blend) appears or vanishes mid-window. Align by name and keep
  # FIRST-SEEN order, exactly as the old dict did; a key seen for the first
  # time lands on a 0.0 slot, and 0.0 + v == v for every finite v.
        known = set(self._names)
        fresh = [name for name in names if name not in known]
        if fresh:
            self._names = self._names + fresh
            pad = torch.zeros(len(fresh), dtype=self._vec.dtype, device=self._vec.device)
            self._vec = torch.cat([self._vec, pad])
        positions = _drift_positions(tuple(self._names), tuple(names), vec.device)
        self._vec = self._vec.index_add(0, positions, vec)

    def tensor(self, name: str) -> torch.Tensor | None:
        """The running device sum for one key, or None when it never appeared."""
        if self._vec is None or name not in self._names:
            return None
        return self._vec[self._names.index(name)]

    def items(self) -> list[tuple[str, torch.Tensor]]:
        """(key, device sum) pairs in FIRST-SEEN order, matching the old dict."""
        if self._vec is None:
            return []
        vec = self._vec
        return [(name, vec[i]) for i, name in enumerate(self._names)]


_DRIFT_POSITIONS_CACHE: dict[tuple[tuple[str, ...], tuple[str, ...], str], torch.Tensor] = {}


def _drift_positions(all_names: tuple[str, ...], names: tuple[str, ...], device: Any) -> torch.Tensor:
    """Slot indices of `names` inside `all_names`, as a device tensor, CACHED.

    ⚑ Built once per distinct (layout, device), not per microbatch: the
    uncached form was an unpinned host->device copy sitting between
    `backward()` and zclip on every step whose optional keys flickered -- the
    kind of stall this accumulator exists to remove (Grok review, PR #496).
    Key sets are a handful of layouts per run, so the cache is tiny.
    """
    key = (all_names, names, str(device))
    hit = _DRIFT_POSITIONS_CACHE.get(key)
    if hit is None:
        index = {name: i for i, name in enumerate(all_names)}
        hit = torch.tensor([index[name] for name in names], device=device)
        _DRIFT_POSITIONS_CACHE[key] = hit
    return hit


def _materialize_device_scalars(tensors: Sequence[torch.Tensor]) -> list[float]:
    """One host transfer for a whole window's worth of 0-dim device scalars.

    ⚑ ONE ``.tolist()``, not one per tensor: the point of the batching is that
    the window blocks on the CUDA queue exactly once, and N separate
    ``.item()`` calls would put N sync points back.
    """
    if not tensors:
        return []
    return [float(v) for v in torch.stack(list(tensors)).tolist()]


#: Pipeline phase -> the metric key carrying that phase's GPU-timeline span.
#:
#: The phase NAME is itself a metric key and carries the CPU WALL CLOCK, so
#: each phase publishes two numbers that mean different things: how long the
#: training thread was inside it, and how long the GPU spent on the work it
#: enqueued. They diverge exactly where the bubble is.
#:
#: ⚑ `batch_prefetch_wait_s` HAS NO GPU TWIN, on purpose. Its region is
#: `next(batches)`: the prefetch future, then `pin_memory` + the H2D issue. A
#: pair of events around that region would bracket the HOST wait too -- the
#: device idles between the two records whenever the sampler is late -- so the
#: span would report starvation as a slow copy (Codex review, PR #496). The
#: copy itself is issued inside `_host_batch_to_tensors`, which sits in the
#: frozen holdout-ruler digest and cannot grow a probe; a span that does not
#: mean what its name says is worse than no span, so the twin is `None`.
_PIPELINE_PHASE_GPU_KEY: dict[str, str | None] = {
    "batch_prefetch_wait_s": None,
    "fwd_loss_s": "gpu_fwd_loss_s",
    "bwd_s": "gpu_bwd_s",
    "gradnorm_zclip_s": "gpu_gradnorm_zclip_s",
    "opt_step_s": "gpu_opt_step_s",
}
_PIPELINE_RESIDUAL_KEY = "pipeline_other_s"


class _PipelinePhaseSpan:
    """One timed region. Not reentrant, and never nested with itself."""

    __slots__ = ("_name", "_start", "_t0", "_timer")

    def __init__(self, timer: _PipelinePhaseTimer, name: str) -> None:
        self._timer = timer
        self._name = name
        self._t0 = 0.0
        self._start: Any = None

    def __enter__(self) -> _PipelinePhaseSpan:
        self._t0 = time.perf_counter()
        self._start = self._timer.begin_gpu(self._name)
        return self

  # ⚑ Returns None, NOT False. They behave identically at runtime, and a
  # `-> bool` return makes a type checker treat every `with` on this span as
  # potentially SUPPRESSING the exception -- which reports every variable bound
  # inside the block as possibly-unbound afterwards. 28 basedpyright errors
  # came from that one annotation.
    def __exit__(self, *_exc: Any) -> None:
        end = self._timer.end_gpu(self._start)
        self._timer.record(self._name, self._start, end, time.perf_counter() - self._t0)
        self._start = None


class _PipelinePhaseTimer:
    """Where ONE training window's wall clock went, and where its GPU time went.

    ⚑ ALWAYS ON, NO KNOB. A decomposition you have to remember to switch on is
    a decomposition nobody has when the throughput question comes up. The cost
    is two `perf_counter()` reads and (on CUDA) two `cudaEventRecord`s per
    phase per optimizer step -- order 1.5 ms across a ~300 s window.

    ⚑ NO `torch.cuda.synchronize()` ANYWHERE ON THE HOT PATH. Recording an
    event is asynchronous; the elapsed times are read once, in `drain`, at the
    point the window's loss scalars transfer anyway. An instrument that
    serialized the pipeline to measure the pipeline would be measuring itself.

    Two clocks, published side by side because the GAP between them IS the
    bubble:

    * the phase key (`fwd_loss_s`, ...) is the CPU wall clock -- how long the
      training thread was inside that region. These five plus
      `pipeline_other_s` PARTITION `train_time_s` by construction.
    * `gpu_*_s` are CUDA event spans -- how long the device spent on
      the work the region enqueued. They overlap each other and the CPU walls,
      and they do not sum to anything.

    ⚑ WITHOUT CUDA THE `gpu_*` KEYS ARE 0.0, AND 0.0 THERE MEANS "NOT
    MEASURED", NOT "NO GPU TIME". That is exactly the shape of defect this repo
    keeps paying for, so the window's summary line prints `gpu_events=on|off`
    next to the numbers rather than leaving a reader to infer it.
    """

    __slots__ = ("_cpu", "_device", "_events", "cuda")

    def __init__(self, *, device: Any) -> None:
        self.cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self._device: Any = torch.device(device) if self.cuda else None
        self._cpu: dict[str, float] = dict.fromkeys(_PIPELINE_PHASE_GPU_KEY, 0.0)
        self._events: list[tuple[str, Any, Any]] = []

    def phase(self, name: str) -> _PipelinePhaseSpan:
        return _PipelinePhaseSpan(self, name)

    def begin_gpu(self, name: str) -> Any:
  # The lookup runs BEFORE the CUDA check, so an unknown phase fails the same
  # way (KeyError) on every device, not only on the one that records events.
        if _PIPELINE_PHASE_GPU_KEY[name] is None or not self.cuda:
            return None
        return self._record_event()

    def end_gpu(self, start: Any) -> Any:
        if start is None:
            return None
        return self._record_event()

    def _record_event(self) -> Any:
  # ⚑ Recorded on the CONFIGURED device's current stream, never the bare
  # `event.record()`: that form uses the process's CURRENT device -- `cuda:0`
  # unless someone called `set_device` -- so a trainer built on `cuda:1`
  # would be timing an idle GPU's stream (Codex review, PR #496).
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self._device))
        return event

    def record(self, name: str, start: Any, end: Any, elapsed_s: float) -> None:
  # `+=` on a pre-seeded dict, NOT `.get(name, 0.0)`: a phase name that is not
  # in `_PIPELINE_PHASE_GPU_KEY` has no metric field to land in, and a KeyError
  # here is far better than a timing silently accumulated into nothing.
        self._cpu[name] += float(elapsed_s)
        if start is not None and end is not None:
            self._events.append((name, start, end))

    def drain(self, *, window_wall_s: float) -> dict[str, float]:
        """Every phase key for this window. Call ONCE, at window end.

        The single `synchronize()` is on the LAST EVENT, not the device. On
        the stream the trainer uses, the window's loss-scalar `.tolist()` is a
        stream-ordered memcpy, so every kernel enqueued before it -- the last
        `opt.step()` included -- has completed by the time it returns, and the
        event wait is redundant there. It stays because `elapsed_time` on an
        unfinished event is an error, and because that stream-order argument
        does not cover work a future change might enqueue on a side stream;
        it is one wait per window either way, never per step.
        """
        gpu = {twin: 0.0 for twin in _PIPELINE_PHASE_GPU_KEY.values() if twin is not None}
        if self._events:
            self._events[-1][2].synchronize()
            for name, start, end in self._events:
                twin = _PIPELINE_PHASE_GPU_KEY[name]
                if twin is None:  # `begin_gpu` never records for these, so never appended
                    continue
                gpu[twin] += float(start.elapsed_time(end)) / 1000.0
            self._events.clear()
        out = {key: float(value) for key, value in self._cpu.items()}
        out.update(gpu)
  # Clamped at 0: the phases are disjoint CPU regions inside the window, so the
  # residual is non-negative in practice, and a negative one would mean the
  # window clock and the phase clocks disagree -- report no residual rather
  # than a negative duration.
        out[_PIPELINE_RESIDUAL_KEY] = max(0.0, float(window_wall_s) - sum(self._cpu.values()))
        return out


_LC0_HISTORY_STEPS = LC0_FULL.history_len
_LC0_PIECE_PLANES = LC0_FULL.piece_planes_per_history
_INPUT_HISTORY_SELECTED_KEY = "_input_history_encoding_selected"


class _SqrtReleaseLRScheduler:
    """Flat LR cycle with a configurable WSD release tail.

    This is a WSD-style release schedule for indefinite training: hold each
    param group's base LR for most of the cycle, then decay to ``min_scale`` in
    the final tail before restarting. ``cycle_steps <= 0`` means callers supply
    the effective cycle length at ``step()`` time. ``release_shape`` controls
    only the tail curve; ``sqrt`` keeps the original behavior.
    """

    def __init__(
        self,
        optimizer: Any,
        *,
        cycle_steps: int,
        release_start_frac: float,
        min_scale: float,
        release_shape: str = "sqrt",
    ) -> None:
        self.optimizer = optimizer
        self.cycle_steps = int(cycle_steps)
        self.release_start_frac = min(1.0, max(0.0, float(release_start_frac)))
        self.min_scale = min(1.0, max(0.0, float(min_scale)))
        self.release_shape = str(release_shape).lower()
        if self.release_shape not in ("sqrt", "cosine"):
            raise ValueError(f"Unsupported lr_release_shape {release_shape!r}; expected sqrt or cosine")
        self.base_lrs = [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups]
        self._last_lr = list(self.base_lrs)
        self.last_epoch = -1

    def _scale_from_progress(self, progress: float) -> float:
        if self.release_shape == "cosine":
            tail_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            tail_scale = 1.0 - math.sqrt(progress)
        return self.min_scale + (1.0 - self.min_scale) * tail_scale

    def _scale_for_epoch(self, epoch: float, *, cycle_steps: int | None = None) -> float:
        effective_cycle_steps = max(1, int(cycle_steps if cycle_steps is not None else self.cycle_steps))
        phase = float(epoch) % float(effective_cycle_steps)
        release_start = float(effective_cycle_steps) * self.release_start_frac
        if phase <= release_start:
            return 1.0
        release_len = max(1e-12, float(effective_cycle_steps) - release_start)
        progress = min(1.0, max(0.0, (phase - release_start) / release_len))
        return self._scale_from_progress(progress)

    def _scale_for_window_step(self, local_step: int, *, cycle_steps: int) -> float:
        effective_cycle_steps = max(1, int(cycle_steps))
        last_phase = float(max(0, effective_cycle_steps - 1))
        phase = min(last_phase, max(0.0, float(local_step)))
        if last_phase <= 0.0 or self.release_start_frac >= 1.0:
            return 1.0
        if phase >= last_phase:
            return self._scale_from_progress(1.0)
        release_start = float(effective_cycle_steps) * self.release_start_frac
        if phase <= release_start:
            return 1.0
        release_len = max(1e-12, last_phase - release_start)
        progress = min(1.0, max(0.0, (phase - release_start) / release_len))
        return self._scale_from_progress(progress)

    def step(self, epoch: float | None = None, *, cycle_steps: int | None = None) -> None:
        if epoch is None:
            epoch = float(self.last_epoch + 1)
        self.last_epoch = int(epoch)
        scale = self._scale_for_epoch(float(epoch), cycle_steps=cycle_steps)
        self._last_lr = [float(base_lr) * scale for base_lr in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            pg["lr"] = lr

    def step_window(self, local_step: int, *, cycle_steps: int) -> None:
        self.last_epoch = int(local_step)
        scale = self._scale_for_window_step(int(local_step), cycle_steps=cycle_steps)
        self._last_lr = [float(base_lr) * scale for base_lr in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            pg["lr"] = lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs),
            "_last_lr": list(self._last_lr),
            "last_epoch": int(self.last_epoch),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        base_lrs = [float(v) for v in state_dict.get("base_lrs", self.base_lrs)]
        if len(base_lrs) != len(self.optimizer.param_groups):
            raise ValueError(
                f"loaded scheduler has {len(base_lrs)} param groups, "
                f"expected {len(self.optimizer.param_groups)}"
            )
        self.base_lrs = base_lrs
        last_lr = [float(v) for v in state_dict.get("_last_lr", base_lrs)]
        self._last_lr = last_lr if len(last_lr) == len(base_lrs) else list(base_lrs)
        self.last_epoch = int(state_dict.get("last_epoch", self.last_epoch))


def _metadata_strings(
    arrs: dict[str, np.ndarray],
    key: str,
    *,
    n: int | None = None,
) -> np.ndarray | None:
    value = arrs.get(key)
    if value is None:
        return None
    array = np.asarray(value)
    if array.size == 0:
        return None
    flat = array.reshape(-1).astype(str)
    if n is not None:
        if flat.size == 1:
            return np.full((n,), str(flat[0]), dtype=object)
        if flat.size != n:
            raise ValueError(f"replay metadata {key} has {flat.size} values for {n} rows")
    return flat.astype(object, copy=False)


def _single_metadata_string(arrs: dict[str, np.ndarray], key: str) -> str | None:
    flat = _metadata_strings(arrs, key)
    if flat is None:
        return None
    first = str(flat[0])
    if any(str(item) != first for item in flat[1:]):
        raise ValueError(f"mixed replay metadata {key}: {sorted({str(item) for item in flat})}")
    return first


def _legacy_x_to_synthetic_lc0_root(x: np.ndarray) -> np.ndarray:
    """Best-effort LC0-root history remap for legacy replay tensors.

    LOSSY, and not fixable in place: the root layout's plane 108 is the
    absolute side-to-move flag (1.0 when the root side to move is black),
    while the legacy layout has no absolute colour anywhere — its plane 101
    is a constant 1.0 for every position (``_write_metadata_planes``). Every
    converted row therefore reads as white-to-move. Callers must opt in via
    ``allow_lossy_legacy_remap`` (docs/rl_loop_audit.md M12).
    """
    src = np.asarray(x)
    out = np.array(src, copy=True, order="C")
    out[:, :LC0_FULL.num_planes, :, :] = 0
    half = _LC0_PIECE_PLANES // 2  # per-color split within a piece-plane slot
    rep_base = LC0_FULL.legacy_repetition_base
    ones_plane = LC0_FULL.ones_plane
    for hist_idx in range(_LC0_HISTORY_STEPS):
        legacy_start = hist_idx * _LC0_PIECE_PLANES
        root_start = hist_idx * (_LC0_PIECE_PLANES + 1)
        planes = src[:, legacy_start:legacy_start + _LC0_PIECE_PLANES, :, :]
        if hist_idx % 2 == 0:
            out[:, root_start:root_start + _LC0_PIECE_PLANES, :, :] = planes
        else:
            out[:, root_start:root_start + half, :, :] = planes[:, half:_LC0_PIECE_PLANES, ::-1, :]
            out[:, root_start + half:root_start + _LC0_PIECE_PLANES, :, :] = planes[:, 0:half, ::-1, :]
        rep_plane = rep_base + hist_idx
        if rep_plane < ones_plane:
            out[:, root_start + _LC0_PIECE_PLANES, :, :] = src[:, rep_plane, :, :]
    # Per-board metadata: legacy castling order is (K,Q) per side, root is (Q,K).
    meta = LC0_FULL.metadata_base
    root_meta = LC0_FULL.root_metadata_base
    out[:, root_meta + 0, :, :] = src[:, meta + 1, :, :]  # castle Q us
    out[:, root_meta + 1, :, :] = src[:, meta + 0, :, :]  # castle K us
    out[:, root_meta + 2, :, :] = src[:, meta + 3, :, :]  # castle Q them
    out[:, root_meta + 3, :, :] = src[:, meta + 2, :, :]  # castle K them
    out[:, root_meta + 4, :, :] = 0                        # side-to-move flag
    out[:, root_meta + 5, :, :] = src[:, meta + 6, :, :]  # rule50
    out[:, root_meta + 6, :, :] = 0                        # legacy movecount (zero)
    out[:, ones_plane, :, :] = src[:, ones_plane, :, :]  # all-ones bias
    return out


def _apply_lc0_root_legacy_meta(root_x: np.ndarray, legacy_x: np.ndarray) -> np.ndarray:
    root = np.array(root_x, copy=True, order="C")
    legacy = np.asarray(legacy_x)
    root_rule50 = LC0_FULL.root_metadata_base + 5
    root_movecount = LC0_FULL.root_metadata_base + 6
    legacy_rule50 = LC0_FULL.metadata_base + 6
    legacy_ep = LC0_FULL.metadata_base + 4
    root[:, root_rule50, :, :] = legacy[:, legacy_rule50, :, :].astype(root.dtype, copy=False)
    root[:, root_movecount, :, :] = legacy[:, legacy_ep, :, :].astype(root.dtype, copy=False)
    return root


def select_input_history_arrays(
    arrs: dict[str, np.ndarray],
    *,
    input_history_encoding: str,
    allow_lossy_legacy_remap: bool = False,
) -> dict[str, np.ndarray]:
    """Select the replay input tensor matching the model's configured history layout.

    Rows already stored in the target layout, and legacy rows that carry a
    recorded ``x_lc0_root`` tensor, convert losslessly. Legacy rows with
    neither can only go through :func:`_legacy_x_to_synthetic_lc0_root`, which
    cannot recover side-to-move — every such row would train as white-to-move.
    That case raises unless the caller passes ``allow_lossy_legacy_remap``,
    which offline tooling may do knowingly; the training path never does.
    """
    hist_enc = normalize_lc0_history_encoding(input_history_encoding)
    n = int(np.asarray(arrs["x"]).shape[0])
    stored_value = arrs.get(INPUT_HISTORY_ENCODING_ARRAY_KEY)
    if stored_value is not None:
        stored_array = np.asarray(stored_value)
        flat_stored = stored_array.reshape(-1)
        if flat_stored.size == 1 or (
            flat_stored.size == n
            and bool(np.all(flat_stored == flat_stored[0]))
        ):
            text = str(flat_stored[0]).strip()
            scalar_enc = normalize_lc0_history_encoding(text) if text else ""
            if not uses_lc0_root_history(hist_enc):
                if scalar_enc and uses_lc0_root_history(scalar_enc):
                    raise ValueError(
                        "replay x contains rows stored as LC0-root, "
                        f"cannot train {hist_enc!r} input"
                    )
                return arrs
            selected_enc = _single_metadata_string(arrs, _INPUT_HISTORY_SELECTED_KEY)
            if selected_enc is not None:
                if selected_enc != hist_enc:
                    raise ValueError(
                        f"replay input history already selected as {selected_enc!r}, "
                        f"cannot reselect as {hist_enc!r}"
                    )
                return arrs
            if scalar_enc == hist_enc:
                out = dict(arrs)
                out[_INPUT_HISTORY_SELECTED_KEY] = np.asarray(hist_enc)
                return out
            if scalar_enc and uses_lc0_root_history(scalar_enc):
                raise ValueError(f"replay x contains incompatible stored history encodings: {[scalar_enc]}")
    elif not uses_lc0_root_history(hist_enc):
        return arrs

    stored_raw = _metadata_strings(arrs, INPUT_HISTORY_ENCODING_ARRAY_KEY, n=n)
    stored_enc = np.full((n,), "", dtype=object)
    if stored_raw is not None:
        for i, raw in enumerate(stored_raw):
            text = str(raw).strip()
            stored_enc[i] = normalize_lc0_history_encoding(text) if text else ""
    if not uses_lc0_root_history(hist_enc):
        root_rows = np.array(
            [uses_lc0_root_history(str(enc)) if str(enc) else False for enc in stored_enc],
            dtype=bool,
        )
        if bool(np.any(root_rows)):
            raise ValueError(
                f"replay x contains {int(root_rows.sum())} rows stored as LC0-root, "
                f"cannot train {hist_enc!r} input"
            )
        return arrs
    selected_enc = _single_metadata_string(arrs, _INPUT_HISTORY_SELECTED_KEY)
    if selected_enc is not None:
        if selected_enc != hist_enc:
            raise ValueError(
                f"replay input history already selected as {selected_enc!r}, "
                f"cannot reselect as {hist_enc!r}"
            )
        return arrs
    already_root = stored_enc == hist_enc
    mismatched_root = np.array(
        [
            bool(enc) and enc != hist_enc and uses_lc0_root_history(str(enc))
            for enc in stored_enc
        ],
        dtype=bool,
    )
    if bool(np.any(mismatched_root)):
        bad = sorted({str(enc) for enc in stored_enc[mismatched_root]})
        raise ValueError(f"replay x contains incompatible stored history encodings: {bad}")
    if bool(np.all(already_root)):
        out = dict(arrs)
        out[_INPUT_HISTORY_SELECTED_KEY] = np.asarray(hist_enc)
        return out
    out = dict(arrs)
    legacy_x = np.asarray(out["x"])
    convert_rows = ~already_root
    use_recorded = np.zeros_like(convert_rows)
    if "x_lc0_root" in out:
        recorded = np.asarray(out["x_lc0_root"])
        has = np.asarray(out.get("has_x_lc0_root", np.ones((legacy_x.shape[0],), dtype=np.uint8))) != 0
        if recorded.shape == legacy_x.shape and has.shape == (legacy_x.shape[0],):
            use_recorded = has & convert_rows
    needs_synthetic = convert_rows & ~use_recorded
    n_synthetic = int(needs_synthetic.sum())
    if n_synthetic and not allow_lossy_legacy_remap:
        raise ValueError(
            f"{n_synthetic} of {n} replay rows are stored as legacy history with no "
            f"recorded x_lc0_root, so selecting {hist_enc!r} would synthesize them via "
            "a remap that CANNOT recover side-to-move: every converted row reads as "
            "white-to-move (docs/rl_loop_audit.md M12). Re-encode the shards for the "
            "current model (scripts/convert_shards_v2_threats.py) or drop them from "
            "the window; pass allow_lossy_legacy_remap=True only for offline "
            "diagnostics that accept a wrong POV plane."
        )
    root_x = np.array(legacy_x, copy=True, order="C")
    if n_synthetic:
        root_x[needs_synthetic] = _legacy_x_to_synthetic_lc0_root(legacy_x[needs_synthetic])
    if bool(np.any(use_recorded)):
        root_x[use_recorded] = np.asarray(out["x_lc0_root"])[use_recorded]
    if uses_lc0_root_legacy_meta(hist_enc) and bool(np.any(convert_rows)):
        patched = _apply_lc0_root_legacy_meta(root_x[convert_rows], legacy_x[convert_rows])
        root_x[convert_rows] = patched
    out["x"] = root_x
    out[_INPUT_HISTORY_SELECTED_KEY] = np.asarray(hist_enc)
    out[INPUT_HISTORY_ENCODING_ARRAY_KEY] = np.full((n,), hist_enc, dtype=object)
    return out


def select_input_history_samples(
    samples: list[ReplaySample],
    *,
    input_history_encoding: str,
    allow_lossy_legacy_remap: bool = False,
) -> list[ReplaySample]:
    """Select configured input planes for in-memory replay samples.

    ``allow_lossy_legacy_remap`` has the same meaning as in
    :func:`select_input_history_arrays`.
    """
    hist_enc = normalize_lc0_history_encoding(input_history_encoding)
    if not samples:
        return samples
    if not uses_lc0_root_history(hist_enc):
        root_samples = [
            sample
            for sample in samples
            if sample.input_history_encoding
            and uses_lc0_root_history(sample.input_history_encoding)
        ]
        if root_samples:
            raise ValueError(
                f"replay samples contain {len(root_samples)} rows stored as LC0-root, "
                f"cannot train {hist_enc!r} input"
            )
        return samples

    legacy_x = np.stack([np.asarray(s.x) for s in samples], axis=0)
    arrs: dict[str, np.ndarray] = {
        "x": legacy_x,
        INPUT_HISTORY_ENCODING_ARRAY_KEY: np.asarray(
            [
                normalize_lc0_history_encoding(sample.input_history_encoding)
                if sample.input_history_encoding
                else ""
                for sample in samples
            ],
            dtype=object,
        ),
    }
    if any(s.x_lc0_root is not None for s in samples):
        recorded = np.zeros_like(legacy_x)
        has = np.zeros((len(samples),), dtype=np.uint8)
        for i, sample in enumerate(samples):
            if sample.x_lc0_root is not None:
                recorded[i] = np.asarray(sample.x_lc0_root)
                has[i] = 1
        arrs["x_lc0_root"] = recorded
        arrs["has_x_lc0_root"] = has

    selected = select_input_history_arrays(
        arrs,
        input_history_encoding=hist_enc,
        allow_lossy_legacy_remap=allow_lossy_legacy_remap,
    )["x"]
    return [
        dataclasses.replace(sample, x=selected[i], input_history_encoding=hist_enc)
        for i, sample in enumerate(samples)
    ]


class _ChainedOptimizer(torch.optim.Optimizer):
    """Expose multiple optimizers as one optimizer for trainer scheduling."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        params = [
            param
            for opt in optimizers
            for group in opt.param_groups
            for param in group["params"]
        ]
        self._initializing = True
        super().__init__(params, defaults={})
        self._initializing = False
        self.optimizers = optimizers
        self.param_groups = [
            group
            for opt in optimizers
            for group in opt.param_groups
        ]
        self.state.clear()

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        if getattr(self, "_initializing", False):
            torch.optim.Optimizer.add_param_group(self, param_group)
            return
        del param_group
        raise NotImplementedError(
            "_ChainedOptimizer cannot route add_param_group() to a child optimizer; "
            "add new parameters to the intended child optimizer directly."
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable[[], float] | None = None) -> float:  # pyright: ignore[reportIncompatibleMethodOverride]
        loss = 0.0
        for i, opt in enumerate(self.optimizers):
            loss_i = opt.step(closure if i == 0 else None)
            if loss_i is not None:
                loss = float(loss_i)
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for opt, opt_state in zip(self.optimizers, state_dict["optimizers"], strict=True):
            opt.load_state_dict(opt_state)
        self.param_groups = [
            group
            for opt in self.optimizers
            for group in opt.param_groups
        ]


def _unwrap_optimizer(opt: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """The innermost optimizer behind any ``.base`` wrapper chain.

    ``SODAWeightDecayWrapper`` wraps whatever the optimizer branch built, so an
    ``isinstance`` test on ``self.opt`` alone misses a ``_ChainedOptimizer``
    sitting one layer down -- and SOAP + SODA is precisely the combination that
    produces both. Bounded by identity so a wrapper that returns itself as its
    own ``base`` cannot spin.
    """
    seen: set[int] = set()
    while id(opt) not in seen:
        seen.add(id(opt))
        base = getattr(opt, "base", None)
        if not isinstance(base, torch.optim.Optimizer):
            break
        opt = base
    return opt


def optimizer_parts_without_state(opt: torch.optim.Optimizer) -> list[str]:
    """The parts of ``opt`` that hold NO per-parameter state, as labels.

    Asks each layout the trainer builds where its state lives instead of
    probing one payload key: a ``.base`` wrapper (``SODAWeightDecayWrapper``)
    is unwrapped to what it wraps; a ``_ChainedOptimizer`` (scoped SOAP) keeps
    its state in its children, each checked on its own; every other optimizer
    (NAdam, AdamW, SOAP, Muon/Aurora with aux Adam) keeps it in ``.state``.
    After a trained checkpoint is loaded, every part should hold some; one that
    holds none would cold-start all of its moments.
    """
    inner = _unwrap_optimizer(opt)
    if isinstance(inner, _ChainedOptimizer):
        return [
            f"optimizers[{i}] ({type(child).__name__})"
            for i, child in enumerate(inner.optimizers)
            if optimizer_parts_without_state(child)
        ]
    return [] if any(bool(v) for v in inner.state.values()) else [type(inner).__name__]


@dataclass(frozen=True)
class _DecayGroupLayout:
    """How the four decay buckets were laid out across the optimizer's groups.

    Recorded at construction, next to the code that builds the groups, so
    ``Trainer._donor_optimizer_param_names`` can replay the assignment over a
    checkpoint instead of guessing it. ``bucket_to_group[i]`` is the index of
    the ``optimizer.param_groups`` entry that received decay bucket ``i``, or
    ``-1`` when that bucket has no group (the plain two-group AdamW layout has
    no hidden buckets, and ``hidden_filter`` is then None so they stay empty).

    Absent (None on the Trainer) for the layouts this cannot describe — the
    ``global_board_*`` branch groups, SOAP's chained/flattened forms — in which
    case the name-based optimizer remap declines and the caller keeps its
    existing behaviour.
    """

    hidden_filter: Callable[[str, Any], bool] | None
    bucket_to_group: tuple[int, int, int, int]


def decay_bucket_index(
    name: str,
    param: Any,
    hidden_filter: Callable[[str, Any], bool] | None,
) -> int:
    """Which of (hidden_decay, hidden_no_decay, aux_decay, aux_no_decay) *param* lands in.

    The SINGLE definition of the bucketing rule. ``_split_decay_groups`` applies
    it to a live model; ``Trainer._donor_optimizer_param_names`` replays it over
    a CHECKPOINT's tensors to recover which optimizer slot each donor parameter
    occupied. Two copies of this rule would let the replay drift away from the
    construction it is supposed to mirror, and the failure that produces —
    donor moments re-associated with the wrong parameter — is silent.

    Only ``name``, ``param.ndim`` and the filter are consulted, which is exactly
    what makes the replay possible: every input is recoverable from a saved
    ``state_dict`` entry. The tables of the attention links are named out
    (``is_link_table``): no net without them has such a name, so the replay of
    an older checkpoint is unchanged.
    """
    is_no_decay = param.ndim <= 1 or name.endswith(".bias") or is_link_table(name)
    is_hidden = bool(hidden_filter(name, param)) if hidden_filter else False
    if is_hidden and not is_no_decay:
        return 0
    if is_hidden:
        return 1
    if is_no_decay:
        return 3
    return 2


def _split_decay_groups(
    model: torch.nn.Module,
    *,
    hidden_filter: Callable[[str, torch.nn.Parameter], bool] | None = None,
) -> tuple[list, list, list, list]:
    """Bucket parameters into (hidden_decay, hidden_no_decay, aux_decay, aux_no_decay).

    ``no_decay`` are 1-D tensors and biases (norms, biases — selective weight
    decay convention). ``hidden_filter`` separates a "trunk" subset (hidden_*)
    from the rest (aux_*); without it, hidden_* are empty and all params go
    into aux_*.
    """
    buckets: tuple[list, list, list, list] = ([], [], [], [])
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        buckets[decay_bucket_index(name, param, hidden_filter)].append(param)
    hidden_decay, hidden_no_decay, aux_decay, aux_no_decay = buckets
    return hidden_decay, hidden_no_decay, aux_decay, aux_no_decay


def _extract_named_params(
    groups: tuple[list, ...],
    model: torch.nn.Module,
    predicate: Callable[[str, torch.nn.Parameter], bool],
) -> list:
    """Remove matching parameters from ``groups`` and return them in model order."""
    wanted_ids = {
        id(param)
        for name, param in model.named_parameters()
        if param.requires_grad and predicate(name, param)
    }
    if not wanted_ids:
        return []
    extracted: list = []
    for group in groups:
        kept = []
        for param in group:
            if id(param) in wanted_ids:
                extracted.append(param)
            else:
                kept.append(param)
        group[:] = kept
    return extracted


SMOLGEN_SCOPE = "block_all_smolgen"


def _is_smolgen_matrix(name: str, param: torch.nn.Parameter) -> bool:
    """A weight matrix of the smolgen (attention-bias) generators, per layer or shared."""
    return param.ndim >= 2 and name.startswith(("layer_smolgens.", "smolgen."))


def _matrix_optimizer_filter(
    scope: str,
    *,
    include_embed_default: bool,
) -> Callable[[str, torch.nn.Parameter], bool]:
    """Return the 2D matrix subset owned by Muon/Aurora-style optimizers."""
    scope = str(scope or "default").lower()

    def _is_block_matrix(name: str, param: torch.nn.Parameter) -> bool:
        return param.ndim >= 2 and name.startswith("blocks.")

    def _is_ffn(name: str) -> bool:
        return ".ffn." in name

    def _is_attn_out(name: str) -> bool:
        return ".out_proj." in name

    def _is_attn_input(name: str) -> bool:
        return any(part in name for part in (".qkv_proj.", ".q_proj.", ".k_proj.", ".v_proj."))

    def _is_attn_v(name: str) -> bool:
        return ".v_proj." in name

    if scope in ("default", "", "legacy"):
        return lambda name, p: p.ndim >= 2 and (
            (include_embed_default and name == "embed.weight") or name.startswith("blocks.")
        )
    if scope in ("blocks", "block_all", "all_blocks", "all_block"):
        return _is_block_matrix
    if scope == SMOLGEN_SCOPE:
  # `block_all` takes the names under `blocks.` only, and the smolgen generators
  # sit beside the blocks: in a net with per-layer smolgen they can hold more
  # numbers than every block matrix together.
        return lambda name, p: _is_block_matrix(name, p) or _is_smolgen_matrix(name, p)
    if scope in ("mlp", "mlp_only", "ffn", "ffn_only"):
        return lambda name, p: _is_block_matrix(name, p) and _is_ffn(name)
    if scope in ("mlp_out", "mlp_o", "mlp_attn_o", "mlp_attention_o"):
        return lambda name, p: _is_block_matrix(name, p) and (_is_ffn(name) or _is_attn_out(name))
    if scope in ("mlp_out_v", "mlp_v_out", "mlp_attn_ov", "mlp_attention_ov"):
        return lambda name, p: _is_block_matrix(name, p) and (
            _is_ffn(name) or _is_attn_out(name) or _is_attn_v(name)
        )
    if scope in ("mlp_attn_all", "mlp_attention_all", "attn_mlp", "all_attention_mlp"):
        return lambda name, p: _is_block_matrix(name, p) and (
            _is_ffn(name) or _is_attn_out(name) or _is_attn_input(name)
        )
    raise ValueError(
        f"Unknown matrix_optimizer_scope {scope!r}. Supported: default, block_all, "
        "block_all_smolgen, mlp_only, mlp_out, mlp_out_v, mlp_attn_all"
    )


# Optimizers whose matrix group applies a SCALE-INVARIANT update, so a global
# gradient-norm clip provably cannot move it. Muon and Aurora both take the
# polar factor of the (momentum-smoothed) gradient via Newton-Schulz; measured
# on `_polar_factor`, max|polar(c*G) - polar(G)| is 1.6e-07 at c=0.90 and
# exactly 0.0 at c=0.50. Every other optimizer here keeps the historical
# whole-model clip, because none of them has been shown to have this property.
_SCALE_INVARIANT_MATRIX_OPTIMIZERS = frozenset({"muon", "aurora"})


class _GradClipScope:
    """A fixed parameter list wearing the exact surface `ZClip` consumes.

    `ZClip` reaches into the model it is handed through only two methods:
    `parameters()` (the norm it measures in `_compute_grad_norm`, the tensors
    it rescales in `apply_in_place_clipping`, and the warmup
    `clip_grad_norm_`) and `modules()` (its `is_fsdp_model` probe). Handing it
    one of these instead of the model therefore restricts BOTH what the clip
    measures and what it rescales, with no other behavioural difference.

    `modules()` is deliberately empty: training here is single-process, and an
    empty iterator keeps `is_fsdp_model` False so zclip stays on its local
    path rather than trying to `all_reduce` on an uninitialised process group.
    """

    def __init__(self, params: Iterable[torch.nn.Parameter]) -> None:
        self._params: list[torch.nn.Parameter] = list(params)

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        return iter(self._params)

    def modules(self) -> Iterator[torch.nn.Module]:
        return iter(())


def split_matrix_and_clipped_params(
    model: torch.nn.Module,
    *,
    optimizer: str,
    matrix_optimizer_scope: str,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split trainable parameters into (scale-invariant matrix group, the rest).

    The predicate is `_matrix_optimizer_filter` — literally the one the
    optimizer used to build its param groups — so the clip scope and the
    optimizer cannot drift apart by someone editing one and forgetting the
    other. `include_embed_default` mirrors the optimizer branch exactly: under
    the legacy `default` scope Muon claims `embed.weight` and Aurora does not.

    The 1-D/bias carve-out mirrors `_split_decay_groups`, which routes those to
    an AdamW group (`use_muon`/`use_aurora` False) even when the filter matches
    them. `Trainer.__init__` cross-checks the result against the optimizer's
    own groups, so a future divergence is a hard failure rather than a silently
    mis-scoped clip.
    """
    if str(optimizer).lower() not in _SCALE_INVARIANT_MATRIX_OPTIMIZERS:
        return [], [p for p in model.parameters() if p.requires_grad]
    predicate = _matrix_optimizer_filter(
        matrix_optimizer_scope,
        include_embed_default=str(optimizer).lower() == "muon",
    )
    matrix: list[torch.nn.Parameter] = []
    clipped: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or name.endswith(".bias")
        if predicate(name, param) and not is_no_decay:
            matrix.append(param)
        else:
            clipped.append(param)
    return matrix, clipped


def _optimizer_matrix_param_ids(opt: torch.optim.Optimizer) -> set[int]:
    """ids of the parameters the optimizer actually routes to its matrix path."""
    return {
        id(param)
        for group in getattr(opt, "param_groups", [])
        if bool(group.get("use_aurora", False)) or bool(group.get("use_muon", False))
        for param in group["params"]
    }


@dataclass
class TrainMetrics:
    loss: float
    policy_loss: float
    soft_policy_loss: float
    future_policy_loss: float
  # The value loss the optimizer sees (blended soft CE). ``blended_wdl_loss``
  # below carries the same number under its explicit name; ``wdl_onehot_loss``
  # is the hard one-hot diagnostic that used to be reported here.
    wdl_loss: float
    sf_move_loss: float
    sf_move_acc: float
    sf_eval_loss: float
    categorical_loss: float
    volatility_loss: float
    sf_volatility_loss: float
    moves_left_loss: float
    blended_wdl_loss: float = 0.0
  # Diagnostic: hard one-hot CE against the recorded result. No gradient.
    wdl_onehot_loss: float = 0.0
    channel_balance: float = 0.0
    sf_search_agree_frac: float = 0.0
    sf_search_disagree_sf_low_frac: float = 0.0
    sf_search_disagree_sf_high_frac: float = 0.0
  # Terminal-proximal outcome transfer (train/losses.py). `_frac` is the mean
  # weight moved onto the recorded game outcome over ALL batch rows (off the
  # SEARCH component, plus the SF component only when
  # `wdl_terminal_outcome_sf_frac` is raised off 0.0); `_rows` is how many rows
  # received any. Both are exactly 0.0
  # while `wdl_terminal_outcome_plies` is 0, so a non-zero `_frac` is the proof
  # the knob reached the trained target — the config value alone is not. Read
  # them together: `_frac == 0` with `_rows == 0` cannot distinguish the knob
  # being off from a batch holding no near-terminal rows.
    wdl_terminal_outcome_frac: float = 0.0
    wdl_terminal_outcome_rows: float = 0.0
    sf_move_acc_top5: float = 0.0
  # Policy move-ordering accuracy, and its DENOMINATOR. An accuracy divides by
  # the number of rows carrying the head's target (`has_policy` / `has_future`),
  # and on an empty denominator `_acc` returns 0.0 — which for an accuracy is
  # the WORST attainable value, not a null. Without `_rows` alongside it, "the
  # policy head ranks nothing correctly" and "no row in this batch had a policy
  # target" are the same published number. `policy_future` is the live risk:
  # `has_future` is false for rows near the end of a game, so a batch can
  # legitimately hold none.
    policy_own_acc_top1: float = 0.0
    policy_own_acc_top5: float = 0.0
    policy_own_acc_rows: float = 0.0
    policy_future_acc_top1: float = 0.0
    policy_future_acc_top5: float = 0.0
    policy_future_acc_rows: float = 0.0
    train_time_s: float = 0.0
    opt_step_time_s: float = 0.0
    train_steps_done: int = 0
    train_samples_seen: int = 0
  # Pipeline-bubble decomposition of ONE training window (`train_steps`), from
  # `_PipelinePhaseTimer`. Read that class before reading these.
  #
  # ⚑ THESE FIVE PLUS `pipeline_other_s` PARTITION `train_time_s`. They are CPU
  # WALL CLOCKS -- how long the training thread sat in each region -- so
  # `gradnorm_zclip_s` being large is the normal reading, not an anomaly: that
  # region contains the step's only host sync, so the GPU work enqueued by
  # forward and backward is DRAINED there and shows up as its wall time.
  # `pipeline_other_s` is the residual: the accuracy accumulators, the
  # on-device loss adds, the SWA update, the retry bookkeeping and loop
  # overhead. `opt_step_s` and the pre-existing `opt_step_time_s` cover the
  # same region; the outer `opt_step_time_s` additionally spans the phase's
  # two CUDA-event records (tens of microseconds per step), so the pair
  # agrees to that overhead and no more. The old one is kept because
  # `optimizer_steps_per_s` in the Ray report is derived from it.
    batch_prefetch_wait_s: float = 0.0
  # Opt-in CPU subspans of `batch_prefetch_wait_s`, not extra partition phases.
  # Zero with `batch_prefetch_split_enabled == 0` means unmeasured.
    batch_future_wait_s: float = 0.0
    batch_host_sample_s: float = 0.0
    batch_tensor_issue_s: float = 0.0
    batch_prefetch_residual_s: float = 0.0
    batch_future_calls: int = 0
    batch_host_sample_calls: int = 0
    batch_tensor_calls: int = 0
    batch_prefetch_split_enabled: int = 0
    fwd_loss_s: float = 0.0
    bwd_s: float = 0.0
    gradnorm_zclip_s: float = 0.0
    opt_step_s: float = 0.0
    pipeline_other_s: float = 0.0
  # ⚑ GPU-TIMELINE SPANS FROM CUDA EVENTS, AND ALL-ZERO MEANS "NOT MEASURED",
  # NOT "NO GPU TIME". They are 0.0 on any CPU-only run. The window's
  # `[trainer] window_timing` line prints `gpu_events=on|off` beside them so
  # the two cases cannot be confused. Unlike the block above these OVERLAP each
  # other and the wall clocks, and they sum to nothing in particular.
    gpu_fwd_loss_s: float = 0.0
    gpu_bwd_s: float = 0.0
    gpu_gradnorm_zclip_s: float = 0.0
    gpu_opt_step_s: float = 0.0
    aurora_uw_floor: float = 0.0
  # The matrix-group LR the effective-ratio pair below was multiplied by.
  # Sampled at the sqrt_release sawtooth FLOOR (M4-2) -- ~10x under a typical
  # step -- so the pair is only readable against this column.
    aurora_uw_lr: float = 0.0
    aurora_uw_count: float = 0.0
    aurora_uw_ratio_min: float = 0.0
    aurora_uw_ratio_p10: float = 0.0
    aurora_uw_ratio_median: float = 0.0
    aurora_uw_ratio_p90: float = 0.0
    aurora_uw_scale_max: float = 0.0
    aurora_uw_floored_frac: float = 0.0
    aurora_uw_effective_ratio_min: float = 0.0
    aurora_uw_effective_ratio_median: float = 0.0
  # Which AdamW-fallback path the iteration's LAST optimizer step ran
  # (`AuroraWithAuxAdam.last_adamw_stats`). `adamw_foreach_params` is the
  # take-effect column for the batched `_foreach_*` update: it counts the
  # fallback tensors that carried a gradient (the lc0 control reads 394 of
  # 431 in 2 buckets, the rest dead heads) with `adamw_loop_params` 0.0. A
  # non-zero loop
  # count means a batchability predicate sent tensors down the per-parameter
  # path, which nothing else reports. `adamw_foreach_recoveries` counts
  # buckets whose denominator allocation failed and were finished per tensor
  # instead (see `_DenominatorAllocationFailed`), summed over EVERY step of
  # the window (the optimizer's monotone counter, differenced) -- the path
  # counts are the last step's, this one is not. 0.0 on a healthy window.
    adamw_foreach_buckets: float = 0.0
    adamw_foreach_params: float = 0.0
    adamw_loop_params: float = 0.0
    adamw_foreach_recoveries: float = 0.0
  # Polar residual of the update Aurora applied, sampled on ONE designated
  # tensor per shape class per iteration (`train.aurora.polar_convergence`).
  # `_sv_ratio_*` is sigma_min/sigma_max (1.0 = a true orthogonal step) and
  # `_orth_err_*` is ||QQ^T - I||_F/sqrt(n) (0.0 = converged); both are read
  # AGAINST `aurora_polar_steps_configured`, which is the step count that
  # produced them. `aurora_polar_sv_samples` is 2 when both shape classes
  # were sampled -- below 2, a 0.0 ratio means "not measured", not
  # "degenerate". M4-1 / audit I3.
    aurora_polar_steps_configured: float = 0.0
    aurora_polar_sv_samples: float = 0.0
    aurora_polar_sv_errors: float = 0.0
    aurora_polar_sv_ratio_square: float = 0.0
    aurora_polar_sv_ratio_rect: float = 0.0
    aurora_polar_orth_err_square: float = 0.0
    aurora_polar_orth_err_rect: float = 0.0
  # Per-source loss split (observation-only; only meaningful once shards carry is_selfplay).
    policy_loss_selfplay: float = 0.0
    policy_loss_curriculum: float = 0.0
    wdl_loss_selfplay: float = 0.0
    wdl_loss_curriculum: float = 0.0
    frac_is_selfplay: float = 0.0
    frac_tagged: float = 0.0
  # Fraction of soft-policy rows surviving the soft_policy_min_tv mask (1.0 when off).
    soft_mask_kept_frac: float = 1.0
  # sf_p0 policy teacher (w_sf_own / w_sf_own_regret on policy_own, the head
  # MCTS reads). `m_*` are the masked losses over ELIGIBLE rows only; the
  # `_frac` pair is the eligible fraction of the iteration's rows and is the
  # part that catches an outage — it goes to exactly 0.0 when the selfplay
  # workers stop recording sf_p0 labels, independently of the loss weights.
  # Reporting only the masked means would leave "no eligible rows" and
  # "eligible rows at zero loss" indistinguishable, which is what let the
  # teacher sit dead for a month unnoticed (docs/experiment_ledger.md,
  # 2026-07-27 sf_p0 restore).
    m_sf_own: float = 0.0
    m_sf_own_regret: float = 0.0
    has_sf_p0_frac: float = 0.0
    has_sf_p0_regret_frac: float = 0.0
  # Share of the rows `sf_own_regret` acted on that the fabricated-tail gate
  # scaled DOWN. ⚑ A `_RATIO_METRIC_FIELDS` entry without a field here is not a
  # missing metric, it is a CRASH: `_ratio_metric_kwargs` emits its keys
  # UNFILTERED (unlike the loss-key loop, which filters on
  # `_TRAIN_METRICS_FIELDS`), so `_build_metrics` splats an unknown name into
  # `TrainMetrics(**...)` and raises `TypeError` on iteration 1 -- on both the
  # train and EVAL paths, inside a `try:` that has a `finally:` and zero
  # `except`. Measured: the trial dies mid-iteration. Every entry in that table
  # needs a field here.
    sf_own_regret_gated_frac: float = 0.0
  # SF-approved-move probability floor (`w_sf_policy_floor`). `m_sf_policy_floor`
  # is the masked mean deficit; `sf_policy_floor_binds_frac` is the share of the
  # SAME eligible rows on which the floor actually bound on at least one move.
  # ⚑ NEITHER IS A FUNCTION OF `w`, AND EACH ANSWERS A DIFFERENT QUESTION. Both
  # are computed from the deficit tensor BEFORE the weight is applied -- which is
  # deliberate, it is what makes the term's reach readable at
  # `w_sf_policy_floor: 0.0`, before it is ever switched on -- and
  # `test_a_positive_weight_moves_total_and_the_columns_report_it` asserts that
  # both are bit-equal at w=0.0 and w=1.0 on one batch. So:
  #   * "does the term SELECT anything on this data?" -> binds_frac. At 0.0 the
  #     term cannot contribute at ANY weight: the set is empty or the net already
  #     clears every floor. This is the one that separates "reaches the loss and
  #     never binds" from "dead knob", which the mean alone cannot (both read 0).
  #   * "is the term IN the objective, and is it working?" -> m_sf_policy_floor,
  #     because `total` gains exactly `w * m_sf_policy_floor` (losses.py). Once
  #     `w > 0` it is the column whose TRAJECTORY over a training window reads
  #     the effect, and the column to read against the weight.
  # An earlier version of this comment called binds_frac "the one that answers
  # 'did it take effect'" full stop; it answers the selection half only, and the
  # take-effect question does not have a single-column answer within one step.
  # Denominator is `has_sf_p0_regret_frac`'s numerator, the same
  # eligible-row count, so the three columns cannot disagree about the
  # population.
    m_sf_policy_floor: float = 0.0
    sf_policy_floor_binds_frac: float = 0.0
  # FEASIBILITY CAP (losses.SfPolicyFloorOutputs). The floors are simultaneous
  # lower bounds on one distribution, so a requested mass above 1.0 describes an
  # EMPTY constraint set -- a residual deficit that no net can ever clear. The
  # loss admits members in ascending SF regret and stops at the budget; these
  # five columns are what make that cap readable instead of silent.
  #   * `..._member_count_raw` / `..._requested_mass` -- the UNCAPPED set and
  #     its mass: how big a demand the cap had to cut down.
  #   * `..._truncated_frac` -- share of eligible rows where the cap dropped a
  #     member. Exactly 0.0 means the cap is currently inert on this data.
  #     ⚑⚑ THIS IS THE ONLY COLUMN THAT ANSWERS "DID THE CAP FIRE", and the two
  #     reasons are independent. (a) The admission test is exact (float64) while
  #     the mass columns are narrowed to float32, so ten floors of 0.1 truncate
  #     while `requested_mass` reads exactly 1.0 -- `> 1` is sufficient, not
  #     necessary. (b) EVERY COLUMN HERE IS A ROW MEAN over
  #     `sf_own_regret_rows`, so `requested_mass > 1.0` is nearly unreachable at
  #     the column level even when a large minority of ROWS are infeasible
  #     (measured: 0.552 on a batch whose `truncated_frac` was 0.333).
  #   * `..._member_count_applied` / `..._applied_mass` -- after the cap.
  #     `applied_mass <= 1.0` EXACTLY, not to within a slack -- ⚑ CONDITIONAL
  #     on `w_sf_policy_floor != 0.0`. At weight 0 an infeasible MANDATORY pair
  #     is permitted with a warning so an inert term cannot kill a live trial,
  #     and the cap cannot repair that (it only drops OPTIONAL members), so
  #     these columns then correctly describe an impossible floor. On that
  #     population the resolve-time WARNING, not `truncated_frac`, is the
  #     signal. ⚑ And separately: 
  #     `member_count_applied == member_count_raw` does NOT mean "not
  #     truncated": a demoted move that still carries a mandatory floor stays in
  #     the count. Read the MASS pair, or `truncated_frac`.
  # ⚑ Read raw AGAINST applied. The pair is the only way to tell whether the
  # term's strength came from the configured tau or from a `|F| * tau` that
  # nobody set. Same `sf_own_regret_rows` denominator as the two columns above.
    sf_policy_floor_member_count_raw: float = 0.0
    sf_policy_floor_requested_mass: float = 0.0
    sf_policy_floor_truncated_frac: float = 0.0
    sf_policy_floor_member_count_applied: float = 0.0
    sf_policy_floor_applied_mass: float = 0.0
  # SF-shape conditional KL (`w_sf_shape`) AND ITS PERMANENT ENTROPY INSTRUMENT.
  # Every column here is computed BEFORE the weight is applied and is therefore
  # live at `w_sf_shape: 0.0` -- that is not a convenience, it is the reason the
  # instrument exists. Our selfplay policy drifted to being SHARPER than the SF
  # target it learns from (0.6784 nats against SF's 1.0572, flatter on 63.8% of
  # rows) and NO metric reported it, for months. ⚑ THAT HEADLINE COMPARISON IS
  # CROSS-SUPPORT AND INVALID as a magnitude -- see `compute_loss` -- which is
  # exactly why the pair published here is CONDITIONED ON THE SAME SET on both
  # sides.
  #
  # Read them in this order:
  #   * `sf_shape_surfaced_moves` -- mean |S|, the size of the set SF actually
  #     scored, recovered from the regret vector (`sf_surfaced_move_mask`). It is
  #     the health of the mask every other column here stands on; at
  #     `sf_multipv: 6` it should sit near 5-6 against ~27 legal moves. A
  #     collapse toward 0 or a jump toward the legal count means the recovery
  #     broke, and every entropy below it becomes meaningless first.
  #   * `sf_shape_active_frac` -- share of eligible rows with |S| >= 2. Below two
  #     surfaced moves the KL is EXACTLY zero at every weight, so those rows are
  #     structural zeros in the mean and only this rate can say so. Same role as
  #     `sf_policy_floor_binds_frac`: it separates "reaches the loss and does
  #     nothing" from "dead knob".
  #   * `sf_shape_entropy_gap` = `sf_shape_h_sf_given_s` - `sf_shape_h_ours_given_s`,
  #     both conditioned on the SAME set S, and `sf_shape_sharper_frac`, the row
  #     rate of that gap being positive. POSITIVE GAP MEANS WE ARE THE SHARP ONE.
  #     The rate is not redundant with the mean: a large gap on a few rows and a
  #     small gap on all of them read alike in the mean.
  #   * ⚑ `sf_shape_regret_cp_given_s` -- E over our CONDITIONAL policy of SF's
  #     cp regret: "how bad are the moves we prefer among the ones SF scored".
  #     ENTROPY ALONE MUST NOT GATE THIS TERM: two distributions with identical
  #     entropy can rank the surfaced moves in opposite orders, and the KL
  #     supplies SF's RANKING, not only its sharpness. `m_sf_shape` IS
  #     KL(q_S || p_S) -- the ranking/shape disagreement itself, live at weight
  #     zero -- so it is not published a second time under another name.
  #   * `sf_shape_h_ours_full_legal` -- `policy_own`'s entropy over ALL legal
  #     moves, the continuity column for the ledger's historical 0.6784. ⚑ It
  #     carries its support in its NAME and is NEVER differenced against
  #     `sf_shape_h_sf_given_s`, whose support is the ~5.6 surfaced moves.
  #   * ⚑⚑ `sf_shape_surfaced_mass` (M_S) -- OUR probability mass on the set SF
  #     scored, and THE COLUMN THAT DECIDES WHETHER `w_sf_shape` SHOULD EVER BE
  #     RAISED. Two independent pathologies exist and this term reaches only the
  #     first: (A) wrong SHAPE inside S, which the conditional KL fixes, and
  #     (B) wrong MASS on S, which it is INVARIANT to by construction and cannot
  #     fix at any weight -- that needs a WIDER LABELLING SET, not a loss. A low
  #     M_S beside a matched `sf_shape_entropy_gap` means the loss addresses the
  #     wrong pathology and must stay at 0.0. (The share of our mass on moves SF
  #     never scored is exactly `1 - M_S`; one quantity, so the two cannot
  #     drift.) It cannot be got offline from the banked wide-era shards, whose
  #     labels cover 26.63 of 26.82 legal moves and therefore restrict nothing.
  #   * `sf_shape_p_sf_best` -- p_own on SF's single best move, ABSOLUTE rather
  #     than conditioned, so it moves with M_S. It is the quantity
  #     `sf_policy_floor_tau` is a floor on, which is what makes the two families
  #     readable against each other.
  # Denominator is `has_sf_p0_regret_frac`'s numerator for all nine, the same
  # eligible-row count the floor's columns use, so none of them can disagree
  # about the population.
    m_sf_shape: float = 0.0
    sf_shape_active_frac: float = 0.0
    sf_shape_h_sf_given_s: float = 0.0
    sf_shape_h_ours_given_s: float = 0.0
    sf_shape_entropy_gap: float = 0.0
    sf_shape_sharper_frac: float = 0.0
    sf_shape_regret_cp_given_s: float = 0.0
    sf_shape_h_ours_full_legal: float = 0.0
    sf_shape_surfaced_moves: float = 0.0
    sf_shape_surfaced_mass: float = 0.0
    sf_shape_p_sf_best: float = 0.0
  # MATCHED-SUPPORT instrument for the ORDINARY policy target, and a DIFFERENT
  # question from every column above: is the search target the main CE trains
  # against ITSELF a sharpening teacher? `dL/dz = p - t`, so if the target is
  # sharper than the net ON MATCHED SUPPORT then cross-entropy is directly
  # rewarding concentration -- which would explain `policy_own`'s `log_temp`
  # learning NEGATIVE (the head trying to flatten) while the net stayed
  # over-sharp. If the gap vanishes on matched support, that story is an artifact
  # and the search target is not the culprit.
  #
  # ⚑⚑ THE SUPPORT IS IN EVERY NAME BECAUSE THE UNMATCHED VERSION OF THIS
  # COMPARISON IS A LARGE, PLAUSIBLE, WRONG NUMBER. `scripts/audit_targets.py`
  # reads the raw policy at 0.8827 nats over ~27 legal moves against the training
  # target's 0.6255 over the ~16-move candidate set (ZERO elsewhere); a ~5% tail
  # over ~20 moves is worth ~0.30 nats by itself, MORE than the 0.26 gap. That
  # comparison is UNVERIFIED and must not be cited. Here both entropies are taken
  # over the TARGET'S support and renormalized there, and what the restriction
  # drops is published on its own as `policy_tail_mass_ours` -- our probability
  # on moves the search never made a candidate.
  #
  # Sign convention matches the SF family: `policy_support_gap` is
  # H(target) - H(ours), so POSITIVE means WE are the sharper one and NEGATIVE
  # means the TARGET is. Population is every row that has a policy target, NOT
  # the SF-regret rows -- these divide by `policy_target_rows`.
    policy_support_h_ours: float = 0.0
    policy_support_h_target: float = 0.0
    policy_support_gap: float = 0.0
    policy_support_size: float = 0.0
    policy_tail_mass_ours: float = 0.0
  # ALWAYS-ON SF-label contamination detector. `sf_labelled_no_multipv_frac`
  # is the share of the iteration's SF-LABELLED rows that carry no
  # `sf_multipv_raw` block — the Stockfish UCI desync fingerprint, whose value
  # on healthy data is EXACTLY 0.000000 (11.05M labelled rows across every
  # clean stretch on disk, PR #302). Because the floor is exactly zero the
  # alert rule needs no threshold: any non-zero reading is an incident.
  # Denominator is stated once, in `losses.sf_multipv_presence_counts`, and it
  # is `has_sf_wdl` rows — the same population the offline gate
  # `eval/value_optimism.py::sf_multipv_missing_rate` divides by.
  #
  # It reads the batch's own `has_` vectors and consults NO flag. A former
  # dense-only heuristic compared the two rebuild coverage fractions, but
  # supported sparse-policy rows legitimately separate them. This metric is
  # the format-independent label-health contract.
  #
  # ⚑ NEVER READ THE RATE WITHOUT `sf_multipv_checked_frac`, which reports that
  # same denominator as a share of all batch rows. (The RATE's own denominator
  # is the SF-labelled rows, above — not all batch rows.)
  # `has_sf_multipv_raw` is an OPTIONAL shard field, so a batch that lost it
  # reports rate 0.0 — which is also what perfect health reports. checked_frac
  # 0.0 means UNMEASURED, and it reads 0.0 in two cases that are operationally
  # identical: the field was absent from the batch, OR the batch held no
  # SF-labelled rows at all. Either way nothing was inspected. On the
  # production window it sits at the SF-labelled share of the batch (~0.99 on
  # the 2026-08-01 live window).
  #
  # ⚑⚑ THE `test_` TWINS WILL NOT READ ZERO ON THE FIRST LIVE ROW, AND THAT IS
  # NOT A PLUMBING BUG. The frozen holdout bundled with the checkpoints is
  # itself desync-contaminated: 194 no-PV rows out of 1915 labelled over 2000
  # rows, byte-identical across checkpoint_000474/476/478, so
  # `test_sf_labelled_no_multipv_frac` = 0.101305 and
  # `test_sf_multipv_checked_frac` = 0.957500 — about 500x the train row's
  # ~2e-4 post-quarantine residue. Unlike the train row it does NOT age out:
  # the holdout is FROZEN, so it stays at 0.101305 until the set is re-cut.
  # Do not read it as a wiring fault and mute the column.
    sf_labelled_no_multipv_frac: float = 0.0
    sf_multipv_checked_frac: float = 0.0
  # ALWAYS-ON SF-label contamination detector, VALUE HALF (audit P2). The
  # column above reads only the POLICY half of the SF label block; `sf_wdl` —
  # realized `sf_wdl_frac` 0.45 of the trained value target — had no detector
  # in EITHER direction until 2026-08-03, and 99.99 % of the rows the policy
  # column flagged on the quarantined shards still carried one.
  #
  # `sf_eval_pv_orphan_frac` is the one with detection power, and it is the
  # first instrument that looks INSIDE the population the policy column
  # passes: it fires when the record-level SF eval that BECAME this row's
  # `sf_wdl` disagrees with the top surviving MultiPV line. On a healthy row
  # both usually come from the same accumulator line, but since the MultiPV
  # rerank parser fix a search that stops on a rank-1 bound line for another
  # move splits them benignly (~0.002 of searches at MultiPV 6 / 150k nodes on
  # random-playout positions; see `replay/shard.py::sf_eval_pv_orphan_flags`).
  # Measured 2026-08-03 THROUGH THIS COLUMN, on data parsed BEFORE that fix:
  # 0.117386 over the 122 quarantined shards (19,468 orphans of 165,846
  # checked), 3.0e-5 over the 640 policy-clean post-quarantine shards (34 rows,
  # 1,128,248 labelled), and exactly 0.000000 over the 474,278 labelled rows of
  # the pre-episode range 33118:33387. That zero was the floor for pre-fix
  # data. For data parsed after the fix, expect ~0.002, and read desync only
  # above the 0.01 warn bar (`_SF_EVAL_PV_ORPHAN_WARN_RATE` in
  # `selfplay/stockfish_turn.py`). Its denominator is rows carrying ALL THREE
  # blocks, published as
  # `sf_eval_pv_checked_frac` — read them together, exactly as with the policy
  # pair, because a rate over zero checked rows is UNMEASURED, not clean.
  #
  # `sf_wdl_degenerate_frac` has NO power against desync and is not pretending
  # to: it reads exactly 0 on the quarantined shards too, because a desynced
  # engine's label is well-formed and wrong. It is a producer/parameter
  # tripwire with a floor proven over 1.47 M rows.
  #
  # `sf_wdl_orphaned_frac` is the P2 blind spot counted rather than described:
  # policy-flagged rows still carrying a well-formed value label. It is a
  # near-twin of `sf_labelled_no_multipv_frac` BY DESIGN (0.9999 of flagged
  # rows on the quarantined set) — the pair being equal is the finding. Never
  # sum it with the policy rate; they count the same rows.
    sf_wdl_degenerate_frac: float = 0.0
    sf_wdl_orphaned_frac: float = 0.0
  # ⚑ THE VALUE-BLEND FALLBACK, MADE VISIBLE — BOTH HALVES OF IT.
  # `compute_loss` builds the SF component as
  # `sf_effective * sf_wdl_probs + (1 - sf_effective) * game_oh` and the SEARCH
  # component the same way, and `_get_mask` defaults an absent mask to 0.0, so
  # an unlabelled row silently puts that component's whole share onto the raw
  # one-hot game outcome — no error, no warning, and until now no column whose
  # name said so. These are the denominators that make it computable:
  #
  #     outcome_borne = game_frac
  #                   + sf_wdl_frac     * (1 - sf_wdl_effective_frac)
  #                   + search_wdl_frac * (1 - search_wdl_effective_frac)
  #
  # ⚑ EFFECTIVE, not labelled. The numerators are `sf_available * keep` and
  # `search_available` taken off the blend site itself, so they also carry the
  # `sf_search_dampen_*` shortfall (which lands on the one-hot too) and read 0
  # when the `sf_wdl`/`search_wdl` COLUMN is missing, where a mask sum would
  # not. Shipping only the SF half was PR #438's review finding F1: the search
  # half is 0.70 of the lc0 control's value target.
  #
  # Production reads ~1.0 on both (712/713 live shards carry the SF label),
  # which is exactly why the condition needs a column rather than a raise — a
  # fatal path in the iteration loop (which has `finally:` and zero `except`)
  # for a state production cannot reach is a new way to lose a trial. It is
  # LOG-ONLY by design: see `chess_anti_engine/train/value_blend_guard.py` for
  # the asserting form, used by the offline lc0 driver where the state is
  # normal. Had these columns existed in 2026-05 the realized `sf_wdl_frac
  # 0.45` episode referenced above would have been visible in TB rather than
  # reconstructed.
    sf_wdl_effective_frac: float = 0.0
    search_wdl_effective_frac: float = 0.0
    sf_eval_pv_orphan_frac: float = 0.0
    sf_eval_pv_checked_frac: float = 0.0
  # SF target rebuild coverage (train.rebuild_sf_targets). All 0.0 when the
  # flag is off, so a non-zero value IS the proof the flip reached the batch
  # pipeline — the transition log only proves the config push, and
  # has_sf_p0_frac -> 0 only proves it on a window that has p0 rows at all.
  # Policy counts dense targets actually rewritten. WDL also counts supported
  # sparse-policy rows, so a gap is expected for healthy mixed-format corpora
  # and must not be used as a contamination signal. Use the always-on
  # sf_labelled_no_multipv_frac plus its checked denominator for label health.
  # ⚑ Both rebuild fields read 0.0 when
  # `rebuild_sf_targets` is off, which is the default and is not in any config
  # — see target_builder's metric_kwargs before treating it as a live alarm.
  # `eval_full_pass` — the frozen ruler, and the only eval production runs
  # (tune/trainable_phases.py) — pins the rebuild off, so these stay 0.0 on
  # its `eval` row by construction and a non-zero value there means the ruler
  # moved. The SAMPLED `Trainer.eval` is explicitly not a ruler and does
  # rebuild, mirroring the training distribution; it has no production caller.
    sf_rebuild_policy_frac: float = 0.0
    sf_rebuild_wdl_frac: float = 0.0
    sf_rebuild_masked_frac: float = 0.0
  # Per-flag PRE-mask decomposition of `sf_rebuild_masked_frac`. The cross-ply
  # mask zeroes has_sf_p0 / has_sf_volatility indistinguishably from "never
  # recorded", which pins `has_sf_p0_frac` — the outage detector above — at
  # 0.0 for the whole of any rebuild experiment. These columns carry the
  # pre-mask presence fractions, so the detector keeps working while the flag
  # is on: `sf_rebuild_masked_p0_frac == 0.0` with the rebuild running means
  # the selfplay workers stopped recording sf_p0 rows.
    sf_rebuild_masked_p0_frac: float = 0.0
    sf_rebuild_masked_volatility_frac: float = 0.0
  # Per-game-phase loss split, bucketed by PIECE COUNT on the same constant
  # `eval/audit.py` uses, so these columns and the audit's per-phase deep-SF
  # regret name the same positions.
  #
  # ⚑ RENAMED FROM `*_loss_{open,mid,end}` IN THE SAME COMMIT THAT CHANGED THE
  # DEFINITION. Until 2026-08-02 the split bucketed on `moves_left` =
  # plies-remaining / `max_plies` (the CAP), which is not a board property at
  # all and put 96.37 % of the live window in `end`. The old and new columns
  # measure different sets of rows, so they deliberately do not share a name —
  # see train/losses.py for the measurement.
    policy_loss_phase_open: float = 0.0
    policy_loss_phase_mid: float = 0.0
    policy_loss_phase_end: float = 0.0
    wdl_loss_phase_open: float = 0.0
    wdl_loss_phase_mid: float = 0.0
    wdl_loss_phase_end: float = 0.0
  # Rows each `wdl_loss_phase_{open,mid,end}` was actually averaged over,
  # summed across the iteration's microbatches. Raw COUNTS, not rates: a rate
  # would need a denominator to divide by and the whole point is that the
  # denominator is the thing that goes missing. `masked_mean` clamps its
  # denominator to 1.0, so a bucket that collected NO rows publishes 0.0 — the
  # best possible loss — and no other column can contradict it.
    wdl_loss_phase_n_open: float = 0.0
    wdl_loss_phase_n_mid: float = 0.0
    wdl_loss_phase_n_end: float = 0.0
  # The policy head's own denominators. NOT redundant with the three above: the
  # policy mask carries `has_policy` as well as `net_mask`, so the two counts
  # diverge on any window holding value-only rows. `scripts/status.py` prints
  # the POLICY phase columns, so these are the ones an operator reads against.
    policy_loss_phase_n_open: float = 0.0
    policy_loss_phase_n_mid: float = 0.0
    policy_loss_phase_n_end: float = 0.0
  # Value-head calibration (populated on holdout eval).
    wdl_brier: float = 0.0
    wdl_ece: float = 0.0
  # Rows the evaluation actually scored, and the denominator every loss above
  # was divided by on the eval path. Reported rather than reconstructed from
  # steps x batch_size because a full pass ends on a RAGGED batch, so that
  # product is not the row count (docs/rl_loop_audit.md G6, G14). Zero on the
  # training path, which reports `train_samples_seen` instead.
    eval_rows: int = 0
  # Identity of the MEASUREMENT that produced the numbers above, set by
  # `_compute_metrics` from what actually ran (see train/eval_ruler). Empty on
  # the training path, which is not a ruler. It travels on the metrics rather
  # than being re-derived by the consumer so that the async holdout path --
  # which calls `_compute_metrics` directly, on its own thread, with its own
  # `full_pass` argument -- cannot report a number under a ruler it did not
  # use. `tune.trainable` turns a change in this string into a
  # `holdout_generation` bump, which is what stops a best-model promotion
  # across two different instruments.
    eval_ruler: str = ""
  # Gradient-norm / clipping, aggregated over EVERY optimizer step of the
  # iteration (not the tb_log_interval subsample). These used to exist only as
  # TensorBoard scalars, whose event files rotate per Ray session — so the
  # history died at every restart and no ledger yardstick could cite them
  # (docs/rl_loop_audit.md I9).
    grad_norm_mean: float = 0.0
    grad_norm_median: float = 0.0
    grad_norm_p95: float = 0.0
    grad_norm_max: float = 0.0
    grad_clip_rate: float = 0.0
  # ⚑ THREE RATES, TWO DIFFERENT QUESTIONS — do not read one for the other.
  # `grad_adaptive_clip_rate` is how often the adaptive z-score threshold
  # FIRED (zclip's `_compute_clip_val` returned a value below the step's own
  # norm). `grad_hard_clip_rate` and `grad_adaptive_bound_rate` are how often
  # each of the two clips BOUND — i.e. was the `min()` winner in
  # `_apply_clipping`'s `effective_clip = min(adaptive_clip, max_grad_norm)`.
  # Firing and binding are not the same event: a step where the adaptive
  # threshold fires at 8.0 under a `zclip_max_norm` of 6.5 counts in
  # `grad_adaptive_clip_rate` AND in `grad_hard_clip_rate`, because the hard
  # cap is what the gradient was actually scaled to.
  #
  # The two BOUND rates partition `grad_clip_rate` exactly
  # (`grad_hard_clip_rate + grad_adaptive_bound_rate == grad_clip_rate`), which
  # is what makes "which clip bound?" answerable from the metric stream instead
  # of by subtraction the reader has to know to perform. Before
  # `grad_adaptive_bound_rate` existed the I11 warning had no honest way to name
  # the binding clip, and it named `zclip_max_norm` unconditionally — on a run
  # where that cap bound on 0.0% of steps.
    grad_adaptive_clip_rate: float = 0.0
    grad_adaptive_bound_rate: float = 0.0
    grad_hard_clip_rate: float = 0.0
    grad_norm_samples: int = 0
  # Per-optimizer-group grad norms, iteration means. The clip acts on the
  # AdamW group ALONE (the matrix group's update is scale-invariant, so the
  # clip cannot move it), which makes `grad_norm_adamw` equal to
  # `grad_norm_mean` by construction — kept as its own column so a reader does
  # not have to know the clip scope to know which group they are looking at,
  # and so a future scope change shows up as the two disagreeing rather than
  # as `grad_norm_mean` silently changing meaning.
  #
  # ⚑ ONLY `grad_norm_total` IS COMPARABLE ACROSS OPTIMIZERS. Under a split
  # optimizer (Muon/Aurora matrix group + AdamW for the rest) `grad_norm_mean`
  # and `grad_norm_adamw` EXCLUDE the matrix tensors; under a single-group
  # optimizer (NAdamW/AdamW/SOAP) they are the whole model. A NAdamW run's
  # `grad_norm_mean` against a Muon run's is therefore a whole-model norm
  # against a partial one. `grad_norm_total` is the pre-clip L2 norm over EVERY
  # trainable gradient (root-sum-square of the two groups per step) for every
  # optimizer, and equals `grad_norm_mean` exactly when there is one group.
  #
  # `grad_norm_matrix` is the scale-invariant matrix group's norm under BOTH
  # Muon and Aurora (0.0 without such a group). `grad_norm_aurora` carries the
  # identical value and is a DEPRECATED alias: it predates Muon sharing the
  # path and is misnamed under Muon, but banked progress.csv / metrics.json
  # records and frozen readout scripts read it, so it stays.
    grad_norm_aurora: float = 0.0
    grad_norm_adamw: float = 0.0
    grad_norm_matrix: float = 0.0
    grad_norm_total: float = 0.0
  # Fraction of optimizer steps skipped because some gradient was inf/nan.
  # Expected to be exactly 0.0 in a healthy run.
    grad_nonfinite_skip_rate: float = 0.0
  # Iteration mean/max of param_groups[0] (the matrix/trunk group) LR. The
  # end-of-iteration LR reported elsewhere is the TROUGH of the sqrt_release
  # ramp, ~9x below the LR the trunk actually trains at (I19). Every group
  # shares the schedule's scale factor, so the aux groups' means are this one
  # divided by matrix_lr_multiplier.
    opt_lr_mean: float = 0.0
    opt_lr_max: float = 0.0
  # ⚑ DRAW-SEQUENCE PROVENANCE — the other half of "same seed, same rows".
  # `batches_drawn` is the total microbatches this call pulled from the buffer,
  # and `transient_cuda_retry_batches` is how many of them were REPLACEMENT
  # draws after a transient CUDA error (`train_steps`' retry path calls
  # `add_retry_batches`, which advances the buffer's RNG). A single retry in one
  # arm of a paired offline A/B desynchronises that arm's row sequence from the
  # other's PERMANENTLY, for every subsequent step, and it was previously
  # visible only as a `logging.warning` — nothing in a report or a metrics row
  # recorded it, so a silently de-paired sweep looked exactly like a clean one.
  # `scripts/retarget_retrain.py` asserts both are equal across arms.
  # Expected to be exactly 0.0 in a healthy run.
  #
  # ⚑ REVIEW FINDING N5, DECIDED — these two fields are ALWAYS ON, and the PR
  # that added them is titled "default-off". Both statements are true and the
  # gap is deliberate: "default-off" describes the temperature's effect on
  # TRAINING, and these are observations, not behaviour. `batches_drawn` reads
  # `batch_iter.consumed`, which the loop already maintained; the retry counter
  # sums `_retry_batches`, a value the retry path already computed and already
  # passed to `add_retry_batches`. No new call, no new branch, no reordering on
  # the training path.
  #
  # They are deliberately NOT gated on `policy_target_temp != 1.0`. The counter
  # exists to detect a de-paired A/B, and in that A/B the arm that runs at 1.0
  # is the CONTROL -- the one that defines the reference draw sequence. Gating
  # the instrument on the intervention would leave the reference arm as the only
  # one with no counter, which is conditioning a control on the thing it is
  # controlling for. A retry is also not caused by the temperature; it is caused
  # by the box.
  #
  # The cost is one more `TrainMetrics` field pair on the live path, both
  # additive with defaults, neither read by the best-model comparison or the
  # promotion gate. The benefit is that a transient CUDA retry -- previously a
  # `logging.warning` on a thousand-line console and nothing else -- becomes a
  # recorded fact.
  #
  # ⚑ "RECORDED" MEANS THE RAY RESULT ROW, NOT `_log_metrics`. As merged, these
  # two reached only TensorBoard, whose event files rotate per Ray session --
  # the same non-sink that forced the grad-norm family to be promoted. They are
  # published by `_train_metrics_dict` in tune/trainable_report.py, which
  # enumerates report columns BY NAME (there is no `asdict` pass-through), so a
  # field added here and not added there is computed every step and read by
  # nobody.
  #
  # ⚑ WHAT IS GUARDED, EXACTLY -- three separate things, because a claim that
  # blurs them is the false confidence this pair exists to remove:
  #   * the COLUMN exists: `_train_metrics_dict` emits both keys, and
  #     `_TRAIN_METRIC_DEFAULTS` declares them so the row is never ragged;
  #   * the column carries the METRIC's value, not a literal (a key wired to a
  #     constant 0.0 passes any membership check and reads as a healthy run);
  #   * the SOURCE is real: `train_steps` below sets them from
  #     `batch_iter.consumed` and the retry accumulator, asserted against
  #     `steps * accum_steps` at two different `accum_steps` -- one value cannot
  #     tell `batches_drawn` apart from `train_steps_done`.
  # All three live in `tests/test_trainable_report.py`. Each was a surviving
  # mutant before it was written.
  #
  # The offline consumer, `scripts/retarget_retrain.py`, reads both DIRECTLY.
  # It used to read them through `getattr(metrics, ..., 0.0)`, which made its
  # de-pairing `SystemExit` a gate that could not fail: delete either field and
  # both arms read 0.0, so the check compared `0.0 == 0.0` and passed. Renaming
  # or removing a field now raises there instead of certifying an unchecked
  # sweep -- keep it that way.
    batches_drawn: float = 0.0
    transient_cuda_retry_batches: float = 0.0


# Map compute_loss dict keys → TrainMetrics field names where they differ.
# Keys not listed pass through unchanged (e.g. the split losses are same-named).
_LOSS_KEY_TO_METRIC_FIELD = {
    "policy_ce": "policy_loss",
    "soft_policy_ce": "soft_policy_loss",
    "future_policy_ce": "future_policy_loss",
    "wdl_ce": "wdl_loss",
    "wdl_onehot_ce": "wdl_onehot_loss",
    "sf_move_ce": "sf_move_loss",
    "sf_eval_ce": "sf_eval_loss",
    "categorical_ce": "categorical_loss",
    "volatility": "volatility_loss",
    "sf_volatility": "sf_volatility_loss",
    "moves_left": "moves_left_loss",
    "blended_wdl_ce": "blended_wdl_loss",
}
_TRAIN_METRICS_FIELDS = frozenset(f.name for f in dataclasses.fields(TrainMetrics))


# TrainMetrics field -> (numerator key, denominator key) among the compute_loss
# scalars accumulated in ``sums``. These are RATIOS OF SUMS: the numerator and
# the denominator are each summed over every microbatch of the iteration and
# divided once, so the result is weighted by how many rows each batch actually
# contributed. The `sums`/`n` path above cannot express that — it averages
# per-batch values with equal weight, which silently assumes every batch
# contributed the same number of rows. That holds for the whole-batch losses
# (their denominator is `net_mask`, ~constant) and does NOT hold for the sf_p0
# terms, whose eligible count swings batch to batch.
_RATIO_METRIC_FIELDS: dict[str, tuple[str, str]] = {
    "m_sf_own": ("sf_own_ce_sum", "sf_own_rows"),
    "m_sf_own_regret": ("sf_own_regret_sum", "sf_own_regret_rows"),
  # Fabricated-tail gate share. Same denominator as `m_sf_own_regret` above, on
  # purpose: it answers "of the rows this term acted on, what share did the gate
  # scale down", and reads exactly 0.0 at the identity defaults.
    "sf_own_regret_gated_frac": ("sf_own_regret_gated_rows", "sf_own_regret_rows"),
    "has_sf_p0_frac": ("sf_own_rows", "net_rows"),
    "has_sf_p0_regret_frac": ("sf_own_regret_rows", "net_rows"),
  # The floor's two columns, over the sf_p0-regret eligible rows -- literally
  # `sf_own_regret_rows`, because both terms are masked by the same tensor. A
  # separately-emitted count for the floor would be the same quantity twice and
  # could drift; one quantity cannot.
    "m_sf_policy_floor": ("sf_policy_floor_sum", "sf_own_regret_rows"),
    "sf_policy_floor_binds_frac": ("sf_policy_floor_binds_sum", "sf_own_regret_rows"),
  # Feasibility-cap diagnostics, same denominator for the same reason.
    "sf_policy_floor_member_count_raw": (
        "sf_policy_floor_raw_members_sum", "sf_own_regret_rows",
    ),
    "sf_policy_floor_requested_mass": (
        "sf_policy_floor_requested_mass_sum", "sf_own_regret_rows",
    ),
    "sf_policy_floor_truncated_frac": (
        "sf_policy_floor_truncated_sum", "sf_own_regret_rows",
    ),
    "sf_policy_floor_member_count_applied": (
        "sf_policy_floor_applied_members_sum", "sf_own_regret_rows",
    ),
    "sf_policy_floor_applied_mass": (
        "sf_policy_floor_applied_mass_sum", "sf_own_regret_rows",
    ),
  # The SF-shape family, over the SAME `sf_own_regret_rows` count and for the
  # same reason: they are masked by the same tensor, so a separately-emitted
  # denominator would be one quantity twice and could drift.
    "m_sf_shape": ("sf_shape_ce_sum", "sf_own_regret_rows"),
    "sf_shape_active_frac": ("sf_shape_active_sum", "sf_own_regret_rows"),
    "sf_shape_h_sf_given_s": ("sf_shape_h_sf_given_s_sum", "sf_own_regret_rows"),
    "sf_shape_h_ours_given_s": ("sf_shape_h_ours_given_s_sum", "sf_own_regret_rows"),
    "sf_shape_entropy_gap": ("sf_shape_entropy_gap_sum", "sf_own_regret_rows"),
    "sf_shape_sharper_frac": ("sf_shape_sharper_sum", "sf_own_regret_rows"),
    "sf_shape_regret_cp_given_s": ("sf_shape_regret_cp_sum", "sf_own_regret_rows"),
    "sf_shape_h_ours_full_legal": (
        "sf_shape_h_ours_full_legal_sum", "sf_own_regret_rows",
    ),
    "sf_shape_surfaced_moves": ("sf_shape_surfaced_sum", "sf_own_regret_rows"),
    "sf_shape_surfaced_mass": ("sf_shape_surfaced_mass_sum", "sf_own_regret_rows"),
    "sf_shape_p_sf_best": ("sf_shape_p_sf_best_sum", "sf_own_regret_rows"),
  # The matched-support family, over `policy_target_rows` -- its OWN denominator.
  # Borrowing `sf_own_regret_rows` would silently restrict a whole-batch
  # measurement to the ~21% of rows that carry SF regret.
    "policy_support_h_ours": ("policy_support_h_ours_sum", "policy_target_rows"),
    "policy_support_h_target": ("policy_support_h_target_sum", "policy_target_rows"),
    "policy_support_gap": ("policy_support_gap_sum", "policy_target_rows"),
    "policy_support_size": ("policy_support_size_sum", "policy_target_rows"),
    "policy_tail_mass_ours": ("policy_tail_mass_sum", "policy_target_rows"),
  # Contamination detector. Row-weighted for the same reason: the SF-labelled
  # count varies batch to batch, so a mean of per-batch rates is the wrong
  # estimator. `sf_multipv_checked_rows` is BOTH the rate's denominator and the
  # checked-frac's numerator — one quantity, so the pair cannot disagree about
  # how many rows were actually inspected.
    "sf_labelled_no_multipv_frac": ("sf_no_multipv_rows", "sf_multipv_checked_rows"),
    "sf_multipv_checked_frac": ("sf_multipv_checked_rows", "batch_rows"),
  # Value half. The first two divide by `sf_wdl_rows` — their OWN denominator,
  # not the policy pair's `sf_multipv_checked_rows`, so a batch that lost
  # `has_sf_multipv_raw` still reports them over the rows that have a value
  # label. The eval-PV pair keeps its own `checked` count for the same reason
  # the policy pair does: it is the blind-instrument column, and a rate above
  # zero checked rows is unmeasured rather than clean.
    "sf_wdl_degenerate_frac": ("sf_wdl_degenerate_rows", "sf_wdl_rows"),
    "sf_wdl_orphaned_frac": ("sf_wdl_orphaned_rows", "sf_wdl_rows"),
  # ⚑ Denominator is ALL batch rows, unlike the two above, because the question
  # is "what share of the trained value target fell through the blend's
  # fallback" — the numerators are the numerators of exactly that, so dividing
  # by them would publish a constant 1.0. Numerators are the blend site's own
  # EFFECTIVE mass (`sf_available * keep`, `search_available`), never
  # `sf_wdl_rows`: see the field comments.
    "sf_wdl_effective_frac": ("sf_wdl_effective_rows", "batch_rows"),
    "search_wdl_effective_frac": ("search_wdl_effective_rows", "batch_rows"),
    "sf_eval_pv_orphan_frac": ("sf_eval_pv_orphan_rows", "sf_eval_pv_checked_rows"),
    "sf_eval_pv_checked_frac": ("sf_eval_pv_checked_rows", "batch_rows"),
  # Terminal-proximal outcome transfer. Row-weighted like the pairs above: the
  # near-terminal share of a batch swings, so a mean of per-batch means would
  # be the wrong estimator. Denominator is ALL batch rows, which makes the
  # column read as "share of the value target moved onto the outcome" rather
  # than "average taper among the rows that got one".
    "wdl_terminal_outcome_frac": ("wdl_terminal_outcome_weight_sum", "batch_rows"),
}

# TrainMetrics field -> the compute_loss scalar reported VERBATIM, with no
# division at all. `_loss_sums_to_metric_kwargs` divides every other key by the
# step count and `_ratio_metric_kwargs` divides one sum by another; a row COUNT
# needs neither, and passing it through either path would turn "how many rows
# were in this bucket over the iteration" into rows-per-step or a ratio.
#
# These are the denominators of `wdl_loss_{open,mid,end}` (rl_loop_audit /
# backlog #124). `masked_mean` clamps its denominator to 1.0, so a bucket with
# zero rows publishes a loss of 0.0 — the best possible value — and no other
# column can contradict it. The counts make that state legible.
_RAW_COUNT_METRIC_FIELDS: dict[str, str] = {
    "wdl_loss_phase_n_open": "wdl_rows_phase_open",
    "wdl_loss_phase_n_mid": "wdl_rows_phase_mid",
    "wdl_loss_phase_n_end": "wdl_rows_phase_end",
    "policy_loss_phase_n_open": "policy_rows_phase_open",
    "policy_loss_phase_n_mid": "policy_rows_phase_mid",
    "policy_loss_phase_n_end": "policy_rows_phase_end",
  # How many rows the terminal-proximal transfer actually touched this
  # iteration — `wdl_terminal_outcome_frac`'s companion count, for the same
  # reason the phase losses carry theirs: a rate of 0.0 over 0 eligible rows
  # is unmeasured, not clean.
    "wdl_terminal_outcome_rows": "wdl_terminal_outcome_rows",
}

# Exact-epoch-only masked diagnostics.  ``compute_loss`` emits these internal
# numerator/denominator pairs only when the exact training path asks for them;
# legacy training and holdout eval keep their established estimator.  The
# ordinary whole-objective ``loss`` and unmasked ``channel_balance`` remain
# weighted by realized batch rows through ``mean_weight``.
_EXACT_MASKED_METRIC_FIELDS: dict[str, tuple[str, str]] = {
    field: (f"_exact_{field}_sum", f"_exact_{field}_weight")
    for field in (
        "policy_loss",
        "soft_policy_loss",
        "future_policy_loss",
        "wdl_loss",
        "blended_wdl_loss",
        "wdl_onehot_loss",
        "sf_move_loss",
        "sf_eval_loss",
        "categorical_loss",
        "volatility_loss",
        "sf_volatility_loss",
        "moves_left_loss",
        "policy_loss_selfplay",
        "policy_loss_curriculum",
        "wdl_loss_selfplay",
        "wdl_loss_curriculum",
        "policy_loss_phase_open",
        "policy_loss_phase_mid",
        "policy_loss_phase_end",
        "wdl_loss_phase_open",
        "wdl_loss_phase_mid",
        "wdl_loss_phase_end",
        "frac_is_selfplay",
        "frac_tagged",
        "soft_mask_kept_frac",
        "sf_search_agree_frac",
        "sf_search_disagree_sf_low_frac",
        "sf_search_disagree_sf_high_frac",
    )
}

# The compute_loss scalars consumed by ``_ratio_metric_kwargs`` and
# ``_raw_count_metric_kwargs``. They are already SUMS over the batch's rows, so
# they accumulate unweighted; every other scalar is a per-batch MEAN and must be
# weighted by the batch's row count before it can be pooled across ragged
# batches (see ``Trainer._compute_metrics``). Weighting these would scale
# numerator and denominator by the same factor per batch and so silently change
# the ratio.
_RAW_SUM_LOSS_KEYS: frozenset[str] = frozenset(
    [key for pair in _RATIO_METRIC_FIELDS.values() for key in pair]
    + list(_RAW_COUNT_METRIC_FIELDS.values())
    + [key for pair in _EXACT_MASKED_METRIC_FIELDS.values() for key in pair],
)


# Param-group keys the CHECKPOINT legitimately owns on resume: the schedule's
# phase (`lr` amplitudes are reconciled after load, `initial_lr` is
# scheduler bookkeeping) and per-group counters (SODA's step). EVERY other
# param-group key is config-derived and must be re-applied from this run's
# config after a load — see Trainer._reapply_configured_param_group_hparams.
_CHECKPOINT_OWNED_GROUP_KEYS = frozenset({"params", "lr", "initial_lr", SODA_STEP_KEY})


def _scalar_hparam_differs(old: Any, new: Any) -> bool:
    """True when a plain-scalar param-group hyperparameter changed.

    Restricted to scalars so a non-comparable group value (tuple of tensors,
    dtype object, ...) can never make the diagnostic logging path raise.
    """
    if not isinstance(old, (int, float, bool, str)) or not isinstance(new, (int, float, bool, str)):
        return False
    return old != new


# Pre-committed watch threshold from docs/rl_loop_audit.md I11: once the
# windowed MEDIAN grad norm passes this (hard-clip rate ~10%), zclip_max_norm
# has stopped being a tail guard and has become an LR cap in disguise. Recorded
# here (and in the yaml comment on zclip_max_norm) so the call is not made
# post-hoc.
#
# The median it is compared against is the CLIPPED group's norm, which is what
# makes the comparison meaningful: since 2026-07-27 the clip scope excludes the
# scale-invariant matrix group, so both sides of this inequality are the same
# quantity. Threshold unchanged; the series it reads steps down ~4.4% at that
# deploy, which is the measurement narrowing onto the clip, not the run moving.
GRAD_NORM_MEDIAN_WATCH = 4.75

# The OTHER half of I11's condition, and until 2026-08-24 it was in the prose
# and not in the code. I11 reads "median past GRAD_NORM_MEDIAN_WATCH (hard-clip
# rate ~10%)": a CONJUNCTION, because the claim the warning makes — that
# `zclip_max_norm` "has become an LR cap in disguise" — is a claim about the
# HARD cap, and a cap that never binds cannot be capping anything. The median
# alone was the whole gate, and it fired on EVERY iteration of the production
# run (trial dea5e, 728 of 728) at a measured `grad_hard_clip_rate` of exactly
# 0.000000 on 536 of 536 recorded rows: `zclip_max_norm` was not the binding
# constraint on a single step, and the remediation the message named (re-set
# zclip_max_norm) was a no-op on an inert knob.
#
# ⚑ AND `grad_clip_rate` CANNOT STAND IN FOR IT. That run reads clip rate
# 1.000000 and adaptive-clip rate 1.000000 on all 536 rows, with a pre-clip
# `grad_norm_median` of ~12.0 against a 6.5 cap. That is not the cap biting; it
# is a degenerate fixed point of the installed zclip's EMA. `ZClip.step` folds
# the CLIPPED value back into the EMA (`_update_ema(clip_val if clip_val is not
# None else total_norm)`), so once the adaptive branch fires on every step the
# EMA is being fed only its own output. Measured against the installed library
# at the production settings (alpha 0.97, z_thresh 2.0, clip_factor 1.0, cap
# 6.5): warm the EMA on norms with median 3.0, step the regime to median 12.0,
# and within ~600 steps `mean` is pinned at 3.104, `var` has collapsed to 1e-8,
# the z-score reads 1e5 and then 1e7, and the clip rate is 1.000 with the hard
# rate 0.000 — for as long as the regime stays up. Warm the EMA ON the median-12
# stream instead and the same gradients produce the opposite reading: EMA mean
# 11.9, adaptive branch essentially silent, HARD cap binding 99.5% of steps. Same
# gradients, different EMA history, opposite attribution. So a sustained clip
# rate of 1.000 is a statement about run history, is pinned by the state it
# reports, and carries no information about the cap at all.
#
# 10% is I11's own figure, and the two halves are calibrated to co-occur: on a
# stationary lognormal stream with median 4.99 (a hair past the median watch)
# the hard-clip rate measures 8.8%. Push that stream's median to ~9.0 and the
# hard rate is 90.9% with the adaptive threshold binding on 0.0% of steps — the
# genuine I11 state, an order of magnitude clear of this gate. So the gate does
# not narrow the warning to a sliver of the pathology; it removes the regime
# where the hard cap is provably not the thing doing the clipping.
GRAD_HARD_CLIP_RATE_WATCH = 0.10


def _nearest_rank_quantile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank quantile of an already-sorted list (0.0 when empty)."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(q * len(sorted_values)) - 1
    return float(sorted_values[min(len(sorted_values) - 1, max(0, rank))])


def _mean(values: list[float]) -> float:
    """Arithmetic mean, 0.0 when empty (matches the other aggregators here)."""
    return float(sum(values) / len(values)) if values else 0.0


def _median(sorted_values: list[float]) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(sorted_values[mid])
    return 0.5 * (float(sorted_values[mid - 1]) + float(sorted_values[mid]))


def _grad_clip_metric_kwargs(
    grad_norms: list[float],
    clip_counts: dict[str, int],
    aurora_grad_norms: list[float] | None = None,
    total_grad_norms: list[float] | None = None,
) -> dict[str, float | int]:
    """Aggregate per-step grad norms + clip flags into TrainMetrics kwargs.

    Aggregated over EVERY step of the iteration, not the tb_log_interval
    subsample — a 1-in-10 sample cannot rule out a burst pattern aligned to the
    stride (the caveat recorded against I10).

    `grad_norms` is the CLIPPED group's norm (see `Trainer._grad_clip_target`);
    `aurora_grad_norms` is the scale-invariant matrix group's (Muon OR Aurora;
    zeros when the optimizer has no such group), published as
    `grad_norm_matrix` and under its deprecated alias `grad_norm_aurora`;
    `total_grad_norms` is each step's whole-model pre-clip norm
    (`Trainer._whole_model_grad_norm`), published as `grad_norm_total`.

    Every column here is a MEAN OF PER-STEP NORMS. In particular
    `grad_norm_total` is the mean of per-step root-sum-squares, which is NOT
    `hypot(grad_norm_adamw, grad_norm_matrix)` — the root-sum-square of the
    two per-group means — except when the per-step split is constant. The
    identity `total**2 == adamw**2 + matrix**2` holds per step, not for the
    iteration means.

    A DISCARDED step (non-finite norm, see `Trainer._run_optimizer_step`) still
    counts toward the RATES — it is a step that happened — but is kept out of
    the order statistics. `sorted()` does not order nan, so one of them takes
    the mean, the median AND the max with it: `[12.0, 12.1, nan, 11.9]` reports
    a max of 11.9, the smallest value in the list.
    """
    n = len(grad_norms)
    if n == 0:
        return {}
    ordered = sorted(v for v in grad_norms if math.isfinite(v))
    out: dict[str, float | int] = {
        "grad_norm_mean": _mean(ordered),
        "grad_norm_median": _median(ordered),
        "grad_norm_p95": _nearest_rank_quantile(ordered, 0.95),
        "grad_norm_max": float(ordered[-1]) if ordered else 0.0,
        "grad_clip_rate": float(clip_counts.get("clipped", 0)) / n,
        "grad_adaptive_clip_rate": float(clip_counts.get("adaptive_clip", 0)) / n,
        "grad_adaptive_bound_rate": float(clip_counts.get("adaptive_bound", 0)) / n,
        "grad_hard_clip_rate": float(clip_counts.get("hard_clip", 0)) / n,
        "grad_nonfinite_skip_rate": float(clip_counts.get("nonfinite_grad", 0)) / n,
  # Steps, not finite readings: the rates above are over this denominator.
  # The two agree unless `grad_nonfinite_skip_rate` is non-zero.
        "grad_norm_samples": n,
        "grad_norm_adamw": _mean(ordered),
    }
    matrix_mean = _mean([v for v in (aurora_grad_norms or []) if math.isfinite(v)])
    out["grad_norm_matrix"] = matrix_mean
  # Deprecated alias of `grad_norm_matrix`, kept for banked records and frozen
  # readers (see the TrainMetrics comment); misnamed under Muon.
    out["grad_norm_aurora"] = matrix_mean
    out["grad_norm_total"] = _mean([v for v in (total_grad_norms or []) if math.isfinite(v)])
    return out


def _loss_sums_to_metric_kwargs(sums: dict[str, float], n: float) -> dict[str, float]:
    """Convert accumulated per-batch loss sums into TrainMetrics kwargs.

    Keys that don't map to a TrainMetrics field are dropped silently so
    compute_loss can add experimental scalars before TrainMetrics catches up.
    That drop also disposes of the raw numerator/denominator pairs consumed by
    ``_ratio_metric_kwargs``: they are sums over the whole iteration and would
    be meaningless divided by the step count.
    """
    out: dict[str, float] = {}
    for k, v in sums.items():
        field = _LOSS_KEY_TO_METRIC_FIELD.get(k, k)
        if field in _TRAIN_METRICS_FIELDS:
            out[field] = v / n
    out.update(_ratio_metric_kwargs(sums))
    out.update(_raw_count_metric_kwargs(sums))
    return out


def _raw_count_metric_kwargs(sums: dict[str, float]) -> dict[str, float]:
    """Row-count metrics passed through with no division of any kind.

    An absent key is reported as 0.0 rather than omitted: these columns are read
    as "how many rows landed here", and a missing column and a zero column mean
    the same thing to the reader, while omitting it would let the field's
    dataclass default supply the same 0.0 anyway with no record of which path
    produced it.
    """
    return {
        field: float(sums.get(sum_key, 0.0))
        for field, sum_key in _RAW_COUNT_METRIC_FIELDS.items()
    }


def _ratio_metric_kwargs(sums: dict[str, float]) -> dict[str, float]:
    """Row-weighted ratio metrics from accumulated numerator/denominator sums.

    A zero denominator reports 0.0 rather than raising or emitting NaN: for the
    sf_p0 terms that is the no-eligible-rows case, and the companion `_frac`
    column is what says so unambiguously.
    """
    out: dict[str, float] = {}
    for field, (num_key, den_key) in _RATIO_METRIC_FIELDS.items():
        if num_key not in sums or den_key not in sums:
            continue
        den = float(sums[den_key])
        out[field] = float(sums[num_key]) / den if den > 0.0 else 0.0
    return out


def _exact_masked_metric_kwargs(sums: dict[str, float]) -> dict[str, float]:
    """Pool exact-epoch masked means by their own eligible observations."""
    out: dict[str, float] = {}
    for field, (sum_key, weight_key) in _EXACT_MASKED_METRIC_FIELDS.items():
        if sum_key not in sums or weight_key not in sums:
            continue
        weight = float(sums[weight_key])
        out[field] = float(sums[sum_key]) / weight if weight > 0.0 else 0.0
    return out


def state_dict_unique_param_count(sd: Mapping[str, Any]) -> int:
    """Parameters in *sd*, counting each STORAGE once.

    ``sum(v.numel())`` over `state_dict` entries double-counts weight tying: the
    production net shares one smolgen generator across 16 keys, so the naive sum
    reads 78,812,768 against a true 63,084,128 (CLAUDE.md, rl_loop_audit J11).
    A published-model log line that reported the naive number would be a count
    that does not mean what its name says, in the very place this log exists to
    make unambiguous.
    """
    seen: set[int] = set()
    total = 0
    for value in sd.values():
        if not isinstance(value, torch.Tensor):
            continue
        ptr = value.untyped_storage().data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += int(value.numel())
    return total


def state_dict_digest(sd: Mapping[str, Any]) -> str:
    """Short content hash over every tensor in *sd*, key order independent.

    Hashes the VALUES (plus each key, dtype and shape), so it changes when the
    weights change and matches when two artifacts carry the same weights under
    different names. That is the property the publish log needs: it is what
    distinguishes ``self.model`` from ``self._swa_model.module`` — measured in
    repro, those differ in 86/86 tensors under SWA — and what lets a reader
    tie a published file to the checkpoint it claims to be.

    Not `sha256_file` on the written path: this must describe the object that
    was exported, not the bytes torch happened to serialize, so a future change
    to the container format cannot make the identity silently drift.
    """
    digest = hashlib.sha256()
    for key in sorted(sd):
        value = sd[key]
        if not isinstance(value, torch.Tensor):
            continue
        digest.update(key.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(
            value.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes(),
        )
    return digest.hexdigest()[:16]


def strip_compile_prefix_from_name(name: str) -> str:
    """Drop ``torch.compile``'s ``_orig_mod.`` wrapper segment from ONE name.

    ⚑⚑ THE PROJECT'S SINGLE DEFINITION OF THIS RULE. ``strip_compile_prefix``
    (keys of a mapping) and ``Trainer._wrap_agnostic_name`` (a single
    ``named_parameters()`` name) both delegate here, so the two cannot drift
    apart. They previously carried the rule TWICE, and independent review of
    PR #439 mutated the second copy to ``removeprefix`` and watched the whole
    suite pass — the only survivor of 20 mutations.

    ⚑ ``replace(..., 1)``, NEVER ``removeprefix``: the segment is not always
    leading. ``AveragedModel`` (SWA) nests the compiled module, so its keys read
    ``module._orig_mod.embed.weight`` and ``removeprefix`` leaves them untouched.
    That is not hypothetical — it is PR #267's J9 defect verbatim, which shipped
    because its own tests only inspected output where the prefix happened to be
    leading. No real submodule is named ``_orig_mod``, so removing the first
    occurrence anywhere is safe.
    """
    return name.replace("_orig_mod.", "", 1)


def strip_compile_prefix(sd: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``torch.compile``'s ``_orig_mod.`` wrapper segment from state_dict keys.

    Every tensor this project writes to disk must be wrap-agnostic: whether the
    producing trainer ran under ``use_compile`` is an implementation detail of
    the producer, and a consumer that rebuilds an unwrapped model must not have
    to know. Without this, a save under ``use_compile: true`` emits keys like
    ``_orig_mod.embed.weight``; a plain ``load_state_dict(..., strict=False)``
    then reports every key as unexpected and leaves a fresh-init model behind
    with no error — the failure mode that destroyed the model on 2026-04-27.

    The rule itself lives in ``strip_compile_prefix_from_name`` -- including why
    it is ``replace(..., 1)`` and never ``removeprefix`` -- so that this and
    ``Trainer._wrap_agnostic_name`` cannot disagree.
    """
    return {strip_compile_prefix_from_name(k): v for k, v in sd.items()}


def align_compile_prefix(
    sd: Mapping[str, Any], *, reference: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-key *sd* into whatever ``_orig_mod.`` convention *reference* uses.

    The load-side counterpart of :func:`strip_compile_prefix`. Checkpoints are
    written wrap-agnostic, but the live module may be compiled, so a stored key
    ``module.embed.weight`` has to become ``module._orig_mod.embed.weight``
    before it will load. Matching on the *stripped* key handles both directions
    and both nesting depths (bare model, and ``AveragedModel``'s extra
    ``module.``) without hard-coding where the segment sits. Keys the reference
    does not know are passed through unchanged so the caller's own
    missing/unexpected reporting still sees them.
    """
    ref_by_stripped = {k.replace("_orig_mod.", "", 1): k for k in reference}
    return {
        ref_by_stripped.get(k.replace("_orig_mod.", "", 1), k): v
        for k, v in sd.items()
    }


def _configured_zclip_max_norm(config: dict) -> Any:
    return config.get("zclip_max_norm", config.get("grad_clip", 1.0))


def _parse_zclip_max_norm(raw: Any) -> float | None:
    return None if raw is None else float(raw)


def resolve_zclip_max_norm(config: dict) -> float | None:
    """The one answer to "what fixed grad-norm cap does this config mean?".

    Two callers need it and they must not disagree: the constructor path
    (``trainer_kwargs_from_config``) and the per-iteration live push in
    ``tune/trainable.py``. An earlier revision of the push spelled this
    ``config.get("zclip_max_norm")``, which resolves an ABSENT key to ``None``
    -- i.e. "cap disabled" -- while the constructor resolved the same config to
    ``grad_clip`` or ``1.0``. Any config that sets only ``grad_clip``
    (``configs/default.yaml``, or a bare CLI run) would have had its hard cap
    silently switched off at iteration 1. Resolve in one place so the divergence
    cannot come back.

    ``grad_clip`` is the argparse spelling in run.py. An explicit ``None``
    disables the fixed cap while leaving adaptive z-score clipping active.
    """
    return _parse_zclip_max_norm(_configured_zclip_max_norm(config))


# Construction-site bounds for the per-group optimizer scalars that reach the
# optimizer RAW. Wide enough that every config in `configs/` passes (all set
# `matrix_lr_multiplier: 20`, `matrix_weight_decay` 0 or 1e-4, `aux_weight_decay`
# 1e-4) and that a deliberate 5x re-tune needs no code change; tight enough that
# the realistic accident — a misplaced decimal, 20 -> 200 — cannot reach the
# optimizer. The downward typo 20 -> 2 is INSIDE the band on purpose: it is a
# legitimate setting, not a runaway, and a validator that rejects legitimate
# settings gets deleted.
_MATRIX_LR_MULTIPLIER_MAX = 100.0
_OPTIMIZER_WEIGHT_DECAY_MAX = 1.0


def _validated_optimizer_scalar(
    name: str,
    raw: Any,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool,
    consequence: str,
) -> float:
    """Range-check one construction-only optimizer scalar, or raise ValueError.

    ⚑ PLACEMENT — this is a CONSTRUCTION-SITE validator and deliberately NOT a
    `TrialConfig.from_dict` one. A `from_dict` validator would be a category-(b)
    live-edit kill hazard: `_reload_yaml_into_config` re-reads the live yaml
    every iteration, `from_dict` runs inside `train_trial`'s iteration loop, and
    that loop has a `finally:` and zero `except` — so an out-of-range value
    typed into the live file does not get rejected, it takes the trial down
    mid-iteration (CLAUDE.md, "Working on a live run"). These three keys are
    construction-only by design: `tune/trainable_config_ops.py` lists them in
    `_STARTUP_ONLY_TRIAL_KEYS`. They are read once, by
    `trainer_kwargs_from_config` on the way into `Trainer.__init__`, and are
    re-applied to the live optimizer groups only from the snapshot taken there.
    A live reload refuses a mid-run edit instead of copying it into `config`
    while the groups keep the launch value, and the restart IS the construction —
    which means construction-site validation covers the entire window in which
    the value can take effect, at zero live-reload hazard. A `from_dict`
    validator would cover the same window and add a way to kill a running trial.

    ⚑ NOT A CLAMP. `min`/`max` PROPAGATE nan — `min(float("nan"), 100.0)` is
    `nan` on CPython, and a silently-clamped value is this repo's signature
    defect (accepted, then quietly something else). The finiteness test is
    explicit and comes FIRST, because every ordering comparison against nan is
    False and a bare range test would therefore reject it with a message about
    bounds rather than about nan.
    """
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name}={raw!r} is not a number. {consequence}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"{name}={raw!r} is not finite. {consequence}"
        )
    low_ok = value >= minimum if minimum_inclusive else value > minimum
    if not (low_ok and value <= maximum):
        low = f"{minimum:g} <=" if minimum_inclusive else f"{minimum:g} <"
  # ⚑ `!r`, NOT `:g`. `:g` truncates to 6 significant figures, so the value
  # that fails a boundary by a hair prints AS the boundary and the message
  # contradicts itself: `f"{100.0001:g}"` is "100", giving "100 is outside the
  # accepted range (0 < ... <= 100)". A rejection an operator cannot believe is
  # worse than no rejection, because the next move is to distrust the guard.
  # The bounds keep `:g` — they are exact literals (0, 1, 100) and `!r` would
  # print them as "100.0".
        raise ValueError(
            f"{name}={value!r} is outside the accepted range "
            f"({low} {name} <= {maximum:g}). {consequence}"
        )
    return value


# Quoted into every rejection message for `matrix_lr_multiplier`, because the
# number an operator needs in order to pick a replacement is the one this repo
# already paid for: `tune/trainable_init.py:guard_warm_start_lr` records the
# 2026-07-11 warm start that put the matrix group at 6e-3 -- double the 0.003
# recorded as model-destroying -- and cost -494 Elo in 74 iterations.
#
# ⚑ THE CURRENT PAIR AND THE FAILING PAIR ARE DIFFERENT, AND THE MESSAGE SAYS
# WHICH IS WHICH. `configs/pbt2_small.yaml` runs `lr: 0.00003`, so production is
# 3e-5 x 20 = 6e-4 for this group. The 3e-4 x 20 = 6e-3 figure is the HISTORICAL
# FAILURE, not today's setting; quoting it as "the production lr" would overstate
# the live matrix-group LR by 10x in the one piece of text an operator reads
# while deciding what to replace a rejected value with.
_MATRIX_LR_MULTIPLIER_CONSEQUENCE = (
    "matrix_lr_multiplier is the ENTIRE step-size control for the Aurora "
    "matrix group (28.6% of trainable params under "
    "matrix_optimizer_scope: mlp_out): that update is scale-invariant and "
    "carries no adaptive denominator, so nothing downstream absorbs a bad "
    "value. Production is multiplier 20 at lr 3e-5, i.e. 6e-4 for that group. "
    "The historical FAILING pair is lr 3e-4 x 20 = 6e-3 -- double the 0.003 "
    "this project recorded as model-destroying (tune/trainable_init.py "
    "guard_warm_start_lr, 2026-07-11: -494 Elo in 74 iterations). Production "
    "multiplier is 20."
)

_WEIGHT_DECAY_CONSEQUENCE = (
    "It is applied to its param group verbatim on every optimizer step. "
    "Production is 1e-4; 0 disables decay for the group."
)


class _SfRebuildCoverageAccumulator:
    """Thread-safe running total of what the SF target rebuild touched.

    The rebuild runs on the host PREFETCH thread and the metrics are built on
    the thread that consumes the batches, so the counters need a lock. Drained
    (read-and-reset) at each metrics boundary; a window in which the rebuild
    never ran drains to all-zero rather than to nothing, so "the rebuild
    stopped happening" is visible as 0.0 instead of as an absent column.

    ONE INSTANCE PER MEASUREMENT, not one per process. The trainer holds the
    training one; ``_compute_metrics`` makes a fresh one for each eval and
    passes it down through ``coverage=``. A shared instance is wrong because
    ``drain()`` RESETS: the async holdout eval calls ``_compute_metrics`` on
    the same Trainer from its own thread while the next iteration is training
    (``distributed_async_test_eval: true`` in the production config), so its
    drain would take counts the training path had accumulated, publish them on
    the ``eval`` row, and leave the ``train`` row short by an unknowable
    amount. Reasoning about which paths ACCUMULATE is not sufficient — the
    full pass accumulates nothing yet still drains.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = SfRebuildCoverage()

    def add(self, coverage: SfRebuildCoverage) -> None:
        with self._lock:
            self._total = self._total + coverage

    def drain(self) -> dict[str, float]:
        with self._lock:
            total = self._total
            self._total = SfRebuildCoverage()
        return total.metric_kwargs()


def resolve_sf_target_params(config: dict) -> SfTargetParams:
    """SfTargetParams from a flat config dict.

    Shared by `trainer_kwargs_from_config` (construction) and the per-iteration
    live push, so the two cannot read the same yaml keys differently — the
    defect shape where a live edit lands in a value the constructor never saw.

    Defaults come FROM THE DATACLASS, not from a re-hardcoded copy: the same
    seven yaml keys are also read by `tune/distributed_runtime.py` (worker
    manifest), `worker.py` (reco resolution) and `tune/trial_config.py`, all
    of which now derive from `SfTargetParams` too, and
    `test_sf_target_param_defaults_have_one_home` pins the `GameConfig` /
    `TrialConfig` dataclass defaults to it. Five independent copies of the
    same default is how a drifted reader ships a silent capture/rebuild
    mismatch.
    """
    d = SfTargetParams()
    return SfTargetParams(
        sf_policy_temp=float(config.get("sf_policy_temp", d.sf_policy_temp)),
        sf_policy_label_smooth=float(
            config.get("sf_policy_label_smooth", d.sf_policy_label_smooth)
        ),
        sf_wdl_use_cp_logistic=bool(
            config.get("sf_wdl_use_cp_logistic", d.sf_wdl_use_cp_logistic)
        ),
        sf_wdl_cp_slope=float(config.get("sf_wdl_cp_slope", d.sf_wdl_cp_slope)),
        sf_wdl_cp_draw_width=float(
            config.get("sf_wdl_cp_draw_width", d.sf_wdl_cp_draw_width)
        ),
        sf_policy_score_mode=str(
            config.get("sf_policy_score_mode", d.sf_policy_score_mode)
        ),
        sf_policy_cp_temp=float(
            config.get("sf_policy_cp_temp", d.sf_policy_cp_temp)
        ),
    )


def trainer_kwargs_from_config(config: dict, *, log_dir: Path | None = None) -> dict:
    """Extract Trainer constructor kwargs from a flat config dict.

    Single source of truth for config → Trainer mapping, used by both
    run.py (single mode) and tune/trainable.py.  Callers can override
    individual keys in the returned dict before passing to Trainer().

    Accepts ``grad_clip`` as an alias for ``zclip_max_norm`` (the argparse
    name used in run.py).
    """
    def _f(key: str, default: float, typ: type = float) -> Any:
        return typ(config.get(key, default))

    zclip_max_norm = resolve_zclip_max_norm(config)

  # w_sf_volatility falls back to w_volatility if not explicitly set
    w_volatility = _f("w_volatility", 0.05)
    w_sf_volatility_raw = config.get("w_sf_volatility")
    w_sf_volatility = float(w_sf_volatility_raw) if w_sf_volatility_raw is not None else w_volatility

    kw: dict[str, Any] = {
        "device": str(config.get("device", "cpu")),
        "lr": _f("lr", 3e-4),
        "zclip_z_thresh": _f("zclip_z_thresh", 2.5),
        "zclip_alpha": _f("zclip_alpha", 0.97),
        "zclip_clip_factor": _f("zclip_clip_factor", 1.0),
        "zclip_max_norm": zclip_max_norm,
        "grad_clip_mode": config.get("grad_clip_mode", "zclip"),
        "use_amp": bool(config.get("use_amp", True)),
        "feature_dropout_p": _f("feature_dropout_p", 0.3),
        "rebuild_sf_targets": bool(config.get("rebuild_sf_targets", False)),
        "sf_policy_sparse_ce": bool(config.get("sf_policy_sparse_ce", False)),
        "sf_target_params": resolve_sf_target_params(config),
        "rebuild_categorical_target": bool(config.get("rebuild_categorical_target", False)),
        "categorical_target_params": CategoricalTargetParams(
            blend_frac=_f("categorical_blend_frac", 0.0),
            search_blend_frac=_f("categorical_search_blend_frac", 0.0),
            num_bins=int(config.get("categorical_bins", DEFAULT_CATEGORICAL_BINS)),
            sigma=_f("hlgauss_sigma", 0.04),
        ),
        "fdp_king_safety": config.get("fdp_king_safety"),
        "fdp_pins": config.get("fdp_pins"),
        "fdp_pawns": config.get("fdp_pawns"),
        "fdp_mobility": config.get("fdp_mobility"),
        "fdp_outposts": config.get("fdp_outposts"),
        "w_volatility": w_volatility,
        "resid_channel_dropout": _f("resid_channel_dropout", 0.0),
        "resid_channel_balance_weight": _f("resid_channel_balance_weight", 0.0),
        "accum_steps": _f("accum_steps", 1, int),
        "warmup_steps": _f("warmup_steps", 1500, int),
        "warmup_lr_start": config.get("warmup_lr_start"),
        "lr_eta_min": _f("lr_eta_min", 1e-5),
        "lr_T0": _f("lr_T0", 5000, int),
        "lr_T_mult": _f("lr_T_mult", 2, int),
        "lr_schedule": str(config.get("lr_schedule", "cosine")),
        "lr_release_cycle_steps": _f("lr_release_cycle_steps", 0, int),
        "lr_release_start_frac": _f("lr_release_start_frac", 0.85),
        "lr_release_min_scale": _f("lr_release_min_scale", 0.1),
        "lr_release_shape": str(config.get("lr_release_shape", "sqrt")),
        "use_compile": bool(config.get("use_compile", False)),
        "compile_mode": str(config.get("compile_mode", "reduce-overhead")),
        "optimizer": str(config.get("optimizer", "nadamw")),
        "matrix_optimizer_scope": str(config.get("matrix_optimizer_scope", "default")),
        # Literal `config.get`, not `_f`. These three, plus `aurora_uw_floor`
        # below, are startup-only (`_STARTUP_ONLY_TRIAL_KEYS`). The derivation
        # cannot see an `_f` read, and declaring them startup-only while it
        # cannot see them is the hand-override that test forbids.
        "matrix_lr_multiplier": float(config.get("matrix_lr_multiplier", 20.0)),
        "matrix_weight_decay": float(config.get("matrix_weight_decay", 1e-4)),
        "aux_weight_decay": float(config.get("aux_weight_decay", 1e-4)),
        "global_board_preprocess_lr_multiplier": _f("global_board_preprocess_lr_multiplier", 1.0),
        "global_board_preprocess_weight_decay": _f("global_board_preprocess_weight_decay", 0.0),
        "global_board_adapter_lr_multiplier": _f("global_board_adapter_lr_multiplier", 1.0),
        "global_board_adapter_weight_decay": _f("global_board_adapter_weight_decay", 0.0),
        "weight_decay_mode": str(config.get("weight_decay_mode", "weight_decay")),
        "soda_scope": str(config.get("soda_scope", "decay")),
        "soda_start_step": _f("soda_start_step", 0, int),
        "aurora_uw_floor": float(config.get("aurora_uw_floor", 0.0)),
        "aurora_pp_iterations": _f("aurora_pp_iterations", 2, int),
        "aurora_pp_beta": _f("aurora_pp_beta", 0.5),
        "aurora_polar_steps": _f("aurora_polar_steps", 12, int),
        "aurora_polar_method": str(config.get("aurora_polar_method", "simple")),
        "aurora_polar_dtype": str(config.get("aurora_polar_dtype", "auto")),
        "aurora_polar_safety": _f("aurora_polar_safety", 1.01),
        "aurora_cuda_graphs": bool(config.get("aurora_cuda_graphs", True)),
        "swa_start": _f("swa_start", 0, int),
        "swa_freq": _f("swa_freq", 50, int),
        "w_policy": _f("w_policy", 1.0),
        "w_soft": _f("w_soft", 0.5),
        "soft_policy_min_tv": _f("soft_policy_min_tv", 0.0),
  # ⚑ EVERY STARTUP-ONLY KEY BELOW IS SPELLED AS A LITERAL `config.get` RATHER THAN
  # `_f(...)`, DELIBERATELY: tests/test_startup_only_config_keys.py derives the
  # startup-only set from literal config reads, and a key read through the `_f`
  # helper is INVISIBLE to it. Declaring one startup-only while the instrument
  # cannot see it would be exactly the hand-override that file's docstring forbids.
  #
  # ⚑⚑ THIS COMMENT WAS ALREADY HERE AND THE TWO GATE KEYS WERE ADDED THROUGH `_f`
  # ANYWAY, two lines below it. Two independent consequences, both real:
  #   * `test_the_hand_maintained_startup_only_set_is_derivable` went RED -- the keys
  #     appear in neither the startup nor the loop read-set, so the deriver reported
  #     them as "declared startup-only but the source shows a live consumer";
  #   * `test_construction_only_keys_have_no_live_consumer` went GREEN **VACUOUSLY**.
  #     Its `_config_read_pattern` matches only `.get("k"`, `["k"]`, `tc.k`, so with
  #     an `_f` read it can see NO read anywhere -- it could neither confirm the
  #     declared reader file nor find an undeclared one. A reviewer's mutant that
  #     pointed the declaration at `worker.py`, a file which never reads the key,
  #     still passed. **A green from that test carried zero information.**
  # ⇒ keeping these three together, under one comment, so the next key added here
  #   inherits the rule instead of the trap.
        "policy_target_temp": float(config.get("policy_target_temp", 1.0)),
        "sf_own_regret_listed_mass_min": float(
            config.get("sf_own_regret_listed_mass_min", 0.0),
        ),
        "sf_own_regret_unlisted_scale": float(
            config.get("sf_own_regret_unlisted_scale", 1.0),
        ),
        "w_future": _f("w_future", 0.15),
        "w_sf_own": _f("w_sf_own", 0.0),
        "w_sf_own_regret": _f("w_sf_own_regret", 0.0),
        "w_sf_policy_floor": _f("w_sf_policy_floor", 0.0),
  # Literal `config.get` for the same reason `policy_target_temp` is one: these
  # four are Trainer-construction-only and `tests/test_startup_only_config_keys.py`
  # derives that class from LITERAL config reads. Routed through `_f` they would
  # be invisible to it, and the classification in `_STARTUP_ONLY_TRIAL_KEYS`
  # would be a hand assertion the instrument cannot check.
  #
  # `gumbel_topk` is read here as the tau DEFAULT's input, not as a training
  # knob -- see `SfPolicyFloorParams.resolve`. It is a live selfplay key, so it
  # is NOT startup-only; only the value the floor was resolved against is.
        "sf_policy_floor_delta_cp": config.get("sf_policy_floor_delta_cp"),
        "sf_policy_floor_tau": config.get("sf_policy_floor_tau"),
        "sf_policy_floor_tau_top1": config.get("sf_policy_floor_tau_top1"),
        "sf_policy_floor_tau_played": config.get("sf_policy_floor_tau_played"),
        "sf_policy_floor_gumbel_topk": normalize_gumbel_topk(
            config.get("gumbel_topk", DEFAULT_GUMBEL_TOPK),
        ),
        "w_sf_shape": _f("w_sf_shape", 0.0),
  # Literal `config.get` for the same reason as the four above: startup-only,
  # and the classification test derives that class from LITERAL config reads.
        "sf_shape_temp_cp": config.get("sf_shape_temp_cp"),
        "w_wdl": _f("w_wdl", 1.0),
        "w_sf_move": _f("w_sf_move", 0.15),
        "w_sf_eval": _f("w_sf_eval", 0.15),
        "w_categorical": _f("w_categorical", 0.10),
        "w_sf_volatility": w_sf_volatility,
        "w_moves_left": _f("w_moves_left", 0.02),
        "sf_wdl_frac": _f("sf_wdl_frac", 0.0),
        "search_wdl_frac": _f("search_wdl_frac", 0.0),
        "sf_wdl_conf_power": _f("sf_wdl_conf_power", 0.0),
        "sf_wdl_draw_scale": _f("sf_wdl_draw_scale", 1.0),
        "sf_wdl_temperature": _f("sf_wdl_temperature", 1.0),
        "sf_search_dampen_sf_low": _f("sf_search_dampen_sf_low", 0.0),
        "sf_search_dampen_sf_high": _f("sf_search_dampen_sf_high", 0.0),
        "use_adjusted_wdl_target": bool(config.get("use_adjusted_wdl_target", False)),
        "adjusted_wdl_regret_source": str(config.get("adjusted_wdl_regret_source", "sum")),
        "adjusted_wdl_regret_scale": _f("adjusted_wdl_regret_scale", 1.0),
        "adjusted_wdl_regret_cap": _f("adjusted_wdl_regret_cap", 0.0),
        "wdl_terminal_outcome_plies": _f("wdl_terminal_outcome_plies", 0, int),
        "wdl_terminal_outcome_full_plies": _f("wdl_terminal_outcome_full_plies", 2, int),
        "wdl_terminal_outcome_sf_frac": _f("wdl_terminal_outcome_sf_frac", 0.0),
  # The SELFPLAY ply cap, not a training knob — `moves_left` is stored as
  # plies-remaining divided by it, so the terminal-proximal transfer cannot
  # recover a ply distance without the same number the writers used. Default
  # matches `TrialConfig.max_plies` / `GameConfig.max_plies` (240); production
  # sets 450.
        "moves_left_max_plies": _f("max_plies", 240, int),
    }
    if log_dir is not None:
        kw["log_dir"] = log_dir
    return kw


@dataclasses.dataclass(frozen=True)
class ObjectiveSnapshot:
    """The loss + ruler inputs of ONE evaluation, frozen together.

    Exists so an asynchronous evaluation cannot pair a snapshotted model with a
    later iteration's objective. Frozen because the whole point is that nothing
    can move between the moment it is taken and the moment the worker uses it.
    """

    loss_kwargs: Mapping[str, Any]
    loss_weights: Mapping[str, float]
    loss_shape: Mapping[str, float]


def _checkpoint_output_mode(path: Path) -> int | None:
    """Preserve ordinary mode bits in a trusted, stable output directory.

    Atomic replacement does not preserve owner/group, ACLs, xattrs or hard-link
    identity. Refuse terminal links, non-regular files and special mode bits
    rather than reinterpret them. Require owner read/write: the filename-based
    writer reopens the temporary for writing, and durability reopens for reading.
    Refuse unsupported modes before writing rather than temporarily broaden them.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"refusing non-regular or symlink checkpoint: {path}")
    mode = stat.S_IMODE(info.st_mode)
    if mode & ~0o777:
        raise ValueError(f"refusing special mode bits on checkpoint: {path}")
    if mode & 0o600 != 0o600:
        raise ValueError(f"checkpoint requires owner read/write mode bits: {path}")
    return mode


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str,
        lr: float,
        zclip_z_thresh: float = 2.5,
        zclip_alpha: float = 0.97,
        zclip_clip_factor: float = 1.0,
        zclip_max_norm: float | None = 1.0,
        grad_clip_mode: str = "zclip",
        log_dir: Path | None = None,
        use_amp: bool = True,
        feature_dropout_p: float = 0.3,
        rebuild_sf_targets: bool = False,
        sf_policy_sparse_ce: bool = False,
        sf_target_params: SfTargetParams | None = None,
        rebuild_categorical_target: bool = False,
        categorical_target_params: CategoricalTargetParams | None = None,
        fdp_king_safety: float | None = None,
        fdp_pins: float | None = None,
        fdp_pawns: float | None = None,
        fdp_mobility: float | None = None,
        fdp_outposts: float | None = None,
        w_volatility: float = 0.05,
        accum_steps: int = 1,
        warmup_steps: int = 1500,
        warmup_lr_start: float | None = None,
        lr_eta_min: float = 1e-5,
        lr_T0: int = 5000,
        lr_T_mult: int = 2,
        lr_schedule: str = "cosine",
        lr_release_cycle_steps: int = 0,
        lr_release_start_frac: float = 0.85,
        lr_release_min_scale: float = 0.1,
        lr_release_shape: str = "sqrt",
        use_compile: bool = False,
        compile_mode: str = "reduce-overhead",
        optimizer: str = "nadamw",
        matrix_optimizer_scope: str = "default",
        matrix_lr_multiplier: float = 20.0,
        matrix_weight_decay: float = 1e-4,
        aux_weight_decay: float = 1e-4,
        matrix_momentum: float = 0.95,
        aux_optimizer: str = "adamw",
        aurora_wide_polar: bool = False,
        global_board_preprocess_lr_multiplier: float = 1.0,
        global_board_preprocess_weight_decay: float = 0.0,
        global_board_adapter_lr_multiplier: float = 1.0,
        global_board_adapter_weight_decay: float = 0.0,
        weight_decay_mode: str = "weight_decay",
        soda_scope: str = "decay",
        soda_start_step: int = 0,
        aurora_uw_floor: float = 0.0,
        aurora_pp_iterations: int = 2,
        aurora_pp_beta: float = 0.5,
        aurora_polar_steps: int = 12,
        aurora_polar_method: str = "simple",
        aurora_polar_dtype: str = "auto",
        aurora_polar_safety: float = 1.01,
        aurora_cuda_graphs: bool = True,
        swa_start: int = 0,
        swa_freq: int = 50,
        mirror_prob: float = 0.5,
  # Loss weights (all tunable for Ray Tune ablations)
        w_policy: float = 1.0,
        w_soft: float = 0.5,
        soft_policy_min_tv: float = 0.0,
        policy_target_temp: float = 1.0,
        w_future: float = 0.15,
        w_sf_own: float = 0.0,
        w_sf_own_regret: float = 0.0,
        sf_own_regret_listed_mass_min: float = 0.0,
        sf_own_regret_unlisted_scale: float = 1.0,
        w_sf_policy_floor: float = 0.0,
        sf_policy_floor_delta_cp: float | None = None,
        sf_policy_floor_tau: float | None = None,
        sf_policy_floor_tau_top1: float | None = None,
        sf_policy_floor_tau_played: float | None = None,
        sf_policy_floor_gumbel_topk: int = DEFAULT_GUMBEL_TOPK,
        w_sf_shape: float = 0.0,
        sf_shape_temp_cp: float | None = None,
        w_wdl: float = 1.0,
        w_sf_move: float = 0.15,
        w_sf_eval: float = 0.15,
        w_categorical: float = 0.10,
        resid_channel_dropout: float = 0.0,
        resid_channel_balance_weight: float = 0.0,
        w_sf_volatility: float | None = None,
        w_moves_left: float = 0.02,
        sf_wdl_frac: float = 0.0,
        search_wdl_frac: float = 0.0,
        sf_wdl_conf_power: float = 0.0,
        sf_wdl_draw_scale: float = 1.0,
        sf_wdl_temperature: float = 1.0,
        sf_search_dampen_sf_low: float = 0.0,
        sf_search_dampen_sf_high: float = 0.0,
        use_adjusted_wdl_target: bool = False,
        adjusted_wdl_regret_source: str = "sum",
        adjusted_wdl_regret_scale: float = 1.0,
        adjusted_wdl_regret_cap: float = 0.0,
        wdl_terminal_outcome_plies: int = 0,
        wdl_terminal_outcome_full_plies: int = 2,
        wdl_terminal_outcome_sf_frac: float = 0.0,
        moves_left_max_plies: float = 0.0,
        tb_log_interval: int = 10,
        prefetch_batches: bool = True,
        prefetch_split_timing: bool = False,
        model_config: ModelConfig | None = None,
    ):
        if grad_clip_mode not in ("zclip", "none"):
            raise ValueError("grad_clip_mode must be 'zclip' or 'none'")
        if grad_clip_mode == "none" and zclip_max_norm is not None:
            raise ValueError("grad_clip_mode='none' requires zclip_max_norm=None")
        self.grad_clip_mode = grad_clip_mode
        self.device = device
  # Declared as nn.Module; torch.compile (below) wraps it in a Module
  # subclass at runtime, but its stub types return Callable — cast on
  # assignment there to keep attribute access (.train/.eval/.state_dict)
  # type-checked here.
        self.model: torch.nn.Module = model.to(device)
  # Optional — when provided, `save()` and the SWA export embed it
  # into the checkpoint so standalone loaders (UCI engine) don't need
  # a sibling params.json. Kept optional for backward compatibility
  # with direct Trainer() construction in tests.
        self._model_config = model_config
        self.fresh_rl_donor_provenance: dict[str, Any] | None = None
        # Set by every ``load()``; see ``CheckpointLoadReport``.
        self.last_load_report: CheckpointLoadReport | None = None
        # Set by the resume check when the ONE opt-in override was used.
        self.resume_reset_nonfinite_zclip: bool = False
        # Set by the resume path when an ACKNOWLEDGED config-owned migration was
        # applied ({"keys": {key: [checkpoint, run]}, "tensors": [...]}); written
        # into trial_meta.json and the result row.
        self.resume_accepted_migration: dict[str, Any] | None = None
        # The last loaded checkpoint's ``torch_rng`` payload (None: absent).
        self._checkpoint_torch_rng: Any = None
        # Set by the resume check when CAE_RESUME_ACCEPT_RNG_RESET=1 accepted an
        # uninstallable torch generator state; written into trial_meta.json.
        self.resume_accepted_rng_reset: bool = False
        self._input_history_encoding = normalize_lc0_history_encoding(
            model_config.input_history_encoding if model_config is not None else None
        )

  # Range-check the per-group optimizer scalars BEFORE any of them is folded
  # into a param group. Unconditional, not gated on `optimizer in (muon,
  # aurora)`: the same yaml key means the same thing whichever optimizer is
  # configured, and a guard that only fires on the production branch is a guard
  # that is not tested by the configs people actually experiment with. See
  # `_validated_optimizer_scalar` for why this lives here and not in
  # `TrialConfig.from_dict`.
        matrix_lr_multiplier = _validated_optimizer_scalar(
            "matrix_lr_multiplier", matrix_lr_multiplier,
            minimum=0.0, maximum=_MATRIX_LR_MULTIPLIER_MAX,
            minimum_inclusive=False,
            consequence=_MATRIX_LR_MULTIPLIER_CONSEQUENCE,
        )
        matrix_weight_decay = _validated_optimizer_scalar(
            "matrix_weight_decay", matrix_weight_decay,
            minimum=0.0, maximum=_OPTIMIZER_WEIGHT_DECAY_MAX,
            minimum_inclusive=True,
            consequence=_WEIGHT_DECAY_CONSEQUENCE,
        )
        aux_weight_decay = _validated_optimizer_scalar(
            "aux_weight_decay", aux_weight_decay,
            minimum=0.0, maximum=_OPTIMIZER_WEIGHT_DECAY_MAX,
            minimum_inclusive=True,
            consequence=_WEIGHT_DECAY_CONSEQUENCE,
        )

        optimizer = str(optimizer).lower()
        matrix_optimizer_scope = str(matrix_optimizer_scope).lower()
  # Three settings of the Muon / Aurora split, constructor-only (no yaml key maps
  # to them). One that the built optimizer would not read is refused here.
        matrix_momentum = float(matrix_momentum)
        if not 0.0 <= matrix_momentum < 1.0:
            raise ValueError(f"matrix_momentum must be in [0, 1), got {matrix_momentum!r}")
        aux_optimizer = str(aux_optimizer).lower()
        if aux_optimizer not in AUX_OPTIMIZERS:
            raise ValueError(f"aux_optimizer must be one of {AUX_OPTIMIZERS}, got {aux_optimizer!r}")
        if optimizer not in ("muon", "aurora") and (matrix_momentum != 0.95 or aux_optimizer != "adamw"):
            raise ValueError(f"matrix_momentum and aux_optimizer are read by muon and aurora only, not {optimizer!r}")
        if aurora_wide_polar and optimizer != "aurora":
            raise ValueError(f"aurora_wide_polar is read by aurora only, not {optimizer!r}")
        if matrix_optimizer_scope == SMOLGEN_SCOPE and not any(
            _is_smolgen_matrix(name, param) for name, param in self.model.named_parameters()
        ):
            raise ValueError(f"matrix_optimizer_scope {SMOLGEN_SCOPE}: this model has no smolgen matrices, so the "
                             "scope would be block_all under another name")
        weight_decay_mode = str(weight_decay_mode).lower()
        if weight_decay_mode not in ("weight_decay", "soda"):
            raise ValueError(
                f"Unknown weight_decay_mode {weight_decay_mode!r}. "
                "Supported: weight_decay, soda"
            )
        soda_scope = str(soda_scope or "decay").lower()
        soda_scope_aliases = {
            "decay": "decay",
            "weight_decay": "decay",
            "nonzero_decay": "decay",
            "hidden_matrix_only": "hidden_matrix_only",
        }
        if soda_scope not in soda_scope_aliases:
            raise ValueError(
                f"Unknown soda_scope {soda_scope!r}. "
                "Supported: decay, hidden_matrix_only "
                "(aliases: weight_decay, nonzero_decay)"
            )
        soda_scope = soda_scope_aliases[soda_scope]
        soda_start_step = max(0, int(soda_start_step))
        use_soda_weight_decay = False

        def _mark_soda(param_groups: list[dict], *, hidden_group_indices: tuple[int, ...] = (0,)) -> bool:
            if weight_decay_mode != "soda":
                return False
            if soda_scope == "decay":
                return mark_soda_weight_decay_groups(param_groups, start_step=soda_start_step)
            for group in param_groups:
                group["weight_decay"] = 0.0
            marked = False
            for idx in hidden_group_indices:
                if 0 <= idx < len(param_groups):
                    marked = (
                        mark_soda_weight_decay_groups(
                            [param_groups[idx]],
                            start_step=soda_start_step,
                            force=True,
                        )
                        or marked
                    )
            return marked

  # Set by whichever branch below builds the groups; stays None for the
  # layouts `_DecayGroupLayout` cannot describe. See `_donor_optimizer_param_names`.
        self._decay_group_layout: _DecayGroupLayout | None = None
        if optimizer in ("muon", "aurora"):
            if optimizer == "muon":
                hidden_filter = _matrix_optimizer_filter(matrix_optimizer_scope, include_embed_default=True)
            else:
                hidden_filter = _matrix_optimizer_filter(matrix_optimizer_scope, include_embed_default=False)
            hd, hnd, ad, and_ = _split_decay_groups(
                self.model,
                hidden_filter=hidden_filter,
            )
            global_board_preprocess_params = _extract_named_params(
                (hd, hnd, ad, and_),
                self.model,
                lambda name, _param: name.startswith("global_board_preprocess."),
            )
            global_board_adapter_params = _extract_named_params(
                (hd, hnd, ad, and_),
                self.model,
                lambda name, _param: name.startswith("global_board_adapter."),
            )
  # Groups 0-3 are [hd, hnd, ad, and_] on both the muon and the aurora
  # branch below. Any `global_board_*` branch group re-homes parameters
  # OUT of those four by name, which `decay_bucket_index` alone cannot
  # reproduce, so the layout is withheld and the name-based remap declines.
            self._decay_group_layout = (
                None
                if (global_board_preprocess_params or global_board_adapter_params)
                else _DecayGroupLayout(hidden_filter=hidden_filter, bucket_to_group=(0, 1, 2, 3))
            )
  # Muon/Aurora trunk gets a larger LR than the AdamW fallback for heads/norms.
  # Keep one Tune-search LR and derive trunk LR so search stays simple.
            matrix_lr = float(lr) * float(matrix_lr_multiplier)
            matrix_wd = float(matrix_weight_decay)
            aux_wd = float(aux_weight_decay)
            branch_groups = []
            if global_board_preprocess_params:
                branch_groups.append(
                    {
                        "params": global_board_preprocess_params,
                        "weight_decay": float(global_board_preprocess_weight_decay),
                        "use_muon": False,
                        "use_aurora": False,
                        "lr": float(lr) * float(global_board_preprocess_lr_multiplier),
                    }
                )
            if global_board_adapter_params:
                branch_groups.append(
                    {
                        "params": global_board_adapter_params,
                        "weight_decay": float(global_board_adapter_weight_decay),
                        "use_muon": False,
                        "use_aurora": False,
                        "lr": float(lr) * float(global_board_adapter_lr_multiplier),
                    }
                )
            aux: dict[str, Any] = nadamw_group_settings() if aux_optimizer == "nadamw" else {}
            for group in branch_groups:
                group.update(aux)
            if optimizer == "muon":
                param_groups = [
                    {"params": hd, "weight_decay": matrix_wd, "use_muon": True, "lr": matrix_lr},
                    {"params": hnd, "weight_decay": 0.0, "use_muon": True, "lr": matrix_lr},
                    {"params": ad, "weight_decay": aux_wd, "use_muon": False, "lr": float(lr), **aux},
                    {"params": and_, "weight_decay": 0.0, "use_muon": False, "lr": float(lr), **aux},
                    *branch_groups,
                ]
                use_soda_weight_decay = _mark_soda(param_groups)
                self.opt = MuonWithAuxAdam(param_groups, muon_momentum=matrix_momentum)
            else:
                param_groups = [
                    {
                        "params": hd,
                        "weight_decay": matrix_wd,
                        "use_aurora": True,
                        "lr": matrix_lr,
                        "aurora_uw_floor": float(aurora_uw_floor),
                        **({AURORA_WIDE_POLAR_KEY: True} if aurora_wide_polar else {}),
                    },
                    {"params": hnd, "weight_decay": 0.0, "use_aurora": False, "lr": float(lr), **aux},
                    {"params": ad, "weight_decay": aux_wd, "use_aurora": False, "lr": float(lr), **aux},
                    {"params": and_, "weight_decay": 0.0, "use_aurora": False, "lr": float(lr), **aux},
                    *branch_groups,
                ]
                use_soda_weight_decay = _mark_soda(param_groups)
                self.opt = AuroraWithAuxAdam(
                    param_groups,
                    aurora_momentum=matrix_momentum,
                    aurora_pp_iterations=int(aurora_pp_iterations),
                    aurora_pp_beta=float(aurora_pp_beta),
                    aurora_polar_steps=int(aurora_polar_steps),
                    aurora_polar_method=str(aurora_polar_method),
                    aurora_polar_dtype=str(aurora_polar_dtype),
                    aurora_polar_safety=float(aurora_polar_safety),
                    aurora_cuda_graphs=bool(aurora_cuda_graphs),
                )
            if aux:
                self.opt.register_load_state_dict_post_hook(_restore_nadam_host_scalars)
        else:
  # Selective weight decay: apply only to non-bias, non-LayerNorm parameters.
            if weight_decay_mode == "soda" and soda_scope == "hidden_matrix_only":
                soda_hidden_filter = _matrix_optimizer_filter(
                    matrix_optimizer_scope,
                    include_embed_default=False,
                )
                hd, hnd, ad, and_ = _split_decay_groups(
                    self.model,
                    hidden_filter=soda_hidden_filter,
                )
                param_groups = [
                    {"params": hd, "weight_decay": 0.0},
                    {"params": hnd, "weight_decay": 0.0},
                    {"params": ad, "weight_decay": 0.0},
                    {"params": and_, "weight_decay": 0.0},
                ]
                self._decay_group_layout = _DecayGroupLayout(
                    hidden_filter=soda_hidden_filter, bucket_to_group=(0, 1, 2, 3),
                )
                use_soda_weight_decay = _mark_soda(param_groups)
            else:
                _, _, decay_params, no_decay_params = _split_decay_groups(self.model)
                # No matrix group here: `aux_weight_decay` is the decay of every decayed weight. Its default is the
                # 1e-4 that was fixed here before, so a run that does not set it is unchanged.
                if matrix_weight_decay != 1e-4 and (
                    optimizer != "soap" or matrix_optimizer_scope in ("default", "", "legacy")
                ):
                    logging.getLogger(__name__).warning(
                        "matrix_weight_decay=%r has no effect with optimizer %s, which has no matrix group; "
                        "aux_weight_decay=%r is the decay of every decayed weight",
                        matrix_weight_decay, optimizer, aux_weight_decay,
                    )
                param_groups = [
                    {"params": decay_params, "weight_decay": aux_weight_decay},
                    {"params": no_decay_params, "weight_decay": 0.0},
                ]
  # No hidden_filter above, so buckets 0/1 are provably empty and only
  # aux_decay/aux_no_decay (2/3) map onto the two groups.
                self._decay_group_layout = _DecayGroupLayout(
                    hidden_filter=None, bucket_to_group=(-1, -1, 0, 1),
                )
                use_soda_weight_decay = _mark_soda(param_groups)

        if optimizer == "nadamw":
  # NAdam with decoupled weight decay (spec: β1=0.9, β2=0.98, ε=1e-7).
  # PyTorch NAdam supports decoupled_weight_decay since 2.x; param-group
  # weight_decay values are applied per-group.
            self.opt = torch.optim.NAdam(
                param_groups, lr=lr, betas=NADAMW_BETAS, eps=NADAMW_EPS,
                decoupled_weight_decay=True,
            )
            # A post-hook covers exact, warm and delegated optimizer restores.
            self.opt.register_load_state_dict_post_hook(_restore_nadam_host_scalars)
        elif optimizer == "adamw":
            self.opt = torch.optim.AdamW(param_groups, lr=lr)
        elif optimizer == "muon" or optimizer == "aurora":
            pass
        elif optimizer == "soap":
  # SOAP: Shampoo-like second-order optimizer. Prefer a local
  # `soap.py`; otherwise fall back to pytorch-optimizer's SOAP.
            try:
                from soap import SOAP  # pyright: ignore[reportMissingImports] # optional local module
            except ImportError as exc:
                try:
                    from pytorch_optimizer import SOAP
                except ImportError:
                    raise ImportError(
                        "SOAP optimizer requires either a local `soap.py` module "
                        "or the `pytorch-optimizer` package (ships in the "
                        "`train` extra: pip install -e '.[train]')"
                    ) from exc
            if matrix_optimizer_scope in ("default", "", "legacy"):
                try:
                    self.opt = SOAP(param_groups, lr=lr)
                except TypeError as exc:
  # ⚑ LOG, do not silently degrade. On this branch every parameter
  # gets the same flat `lr` and no group-specific weight decay: the
  # per-group split the caller configured is DISCARDED. Nothing
  # recorded that, so a later analysis would cite a decay/grouping
  # setting that never applied -- the same shape as the
  # `matrix_weight_decay is decorative` finding.
  # The fallback is kept rather than made fatal because production
  # runs `aurora`, not `soap` (see configs/pbt2_small.yaml), so
  # raising here would convert a dormant path into a hard failure
  # for a research config nobody is running, for no benefit today.
  # If SOAP is ever promoted, this warning is the thing that stops
  # every group-wise conclusion drawn from it being unfalsifiable.
                    logging.getLogger(__name__).warning(
                        "SOAP rejected param_groups (%s): falling back to a "
                        "FLAT parameter list. Per-group lr and weight decay "
                        "are NOT in effect for this run -- %d group(s) were "
                        "discarded. Do not draw group-wise conclusions from "
                        "it without fixing the SOAP signature first.",
                        exc, len(param_groups),
                    )
                    self.opt = SOAP(self.model.parameters(), lr=lr)
  # One flat group in model order, not the four this layout describes.
                    self._decay_group_layout = None
            else:
                hd, hnd, ad, and_ = _split_decay_groups(
                    self.model,
                    hidden_filter=_matrix_optimizer_filter(matrix_optimizer_scope, include_embed_default=False),
                )
                matrix_wd = float(matrix_weight_decay)
                aux_wd = float(aux_weight_decay)
                soap_groups = [{"params": hd, "weight_decay": matrix_wd}]
                adam_groups = [
                    {"params": hnd, "weight_decay": 0.0, "lr": float(lr)},
                    {"params": ad, "weight_decay": aux_wd, "lr": float(lr)},
                    {"params": and_, "weight_decay": 0.0, "lr": float(lr)},
                ]
                if weight_decay_mode == "soda" and soda_scope == "hidden_matrix_only":
                    for group in adam_groups:
                        group["weight_decay"] = 0.0
                    use_soda_weight_decay = mark_soda_weight_decay_groups(
                        soap_groups,
                        start_step=soda_start_step,
                        force=True,
                    )
                else:
                    soap_soda = _mark_soda(soap_groups)
                    adam_soda = _mark_soda(adam_groups, hidden_group_indices=())
                    use_soda_weight_decay = soap_soda or adam_soda
  # `_ChainedOptimizer.state_dict` nests one state dict per sub-optimizer
  # instead of the flat {state, param_groups} the remap operates on.
                self._decay_group_layout = None
                self.opt = _ChainedOptimizer(
                    [
                        SOAP(soap_groups, lr=lr, weight_decay=0.0),
                        torch.optim.AdamW(adam_groups, lr=lr),
                    ]
                )
        else:
            raise ValueError(
                f"Unknown optimizer {optimizer!r}. Supported: nadamw, adamw, muon, aurora, soap"
            )

        if use_soda_weight_decay:
            self.opt = SODAWeightDecayWrapper(self.opt)
  # Snapshot the CONFIGURED param-group hyperparameters before any checkpoint
  # restore can overwrite them. See _reapply_configured_param_group_hparams.
        self._configured_param_group_hparams = self._snapshot_param_group_hparams()
        # Store relative amplitudes before warmup or a checkpoint can change LR.
        # The checkpoint owns schedule phase; construction config owns group ratios.
        self._configured_param_group_lr_ratios = (
            [float(group["lr"]) / float(lr) for group in self.opt.param_groups]
            if float(lr) > 0.0 else []
        )
  # Gradient-clip scope. Muon/Aurora take the POLAR FACTOR of the gradient,
  # which is scale-invariant, so a global norm clip is exactly inert for that
  # group while still inflating the norm the clip decides on — measured on
  # checkpoint_000122 over 8 real batches: ||g|| aurora 3.648, adamw 12.137,
  # global 12.673, i.e. the AdamW group carries 91.7% of the global norm^2 on
  # 71.4% of the parameters and the global norm sits 4.4% above the only
  # quantity the clip can actually move. Clip on the AdamW group alone, for
  # both the fixed cap and the adaptive z-score EMA.
        self._matrix_clip_params, clipped_params = split_matrix_and_clipped_params(
            self.model,
            optimizer=str(optimizer),
            matrix_optimizer_scope=str(matrix_optimizer_scope),
        )
  # The optimizer's own groups are the ground truth for who gets the
  # scale-invariant update. The predicate above is the one that BUILT those
  # groups, so this can only fire if the two are edited apart — in which case
  # the clip would be silently mis-scoped, which is the exact defect class
  # this change exists to remove. Fail loudly at construction instead.
        expected_matrix_ids = _optimizer_matrix_param_ids(self.opt)
        if {id(p) for p in self._matrix_clip_params} != expected_matrix_ids:
            raise ValueError(
                "grad-clip scope disagrees with the optimizer's matrix groups: "
                f"{len(self._matrix_clip_params)} param(s) from "
                f"matrix_optimizer_scope={matrix_optimizer_scope!r} vs "
                f"{len(expected_matrix_ids)} flagged use_muon/use_aurora "
                f"(optimizer={optimizer!r})"
            )
  # None = nothing to exclude (or nothing left to clip), in which case zclip
  # keeps getting the model and behaviour is bit-identical to before. Also
  # keeps `_compute_grad_norm`'s `next(model.parameters())` off an empty
  # iterator. Stored as a sentinel rather than as `self.model` because
  # `apply_compile` REBINDS `self.model` further down this constructor.
        self._grad_clip_scope: _GradClipScope | None = (
            _GradClipScope(clipped_params)
            if self._matrix_clip_params and clipped_params
            else None
        )
        max_grad_norm = None if zclip_max_norm is None else float(zclip_max_norm)
        self.zclip = ZClip(
            mode="zscore",
            alpha=float(zclip_alpha),
            z_thresh=float(zclip_z_thresh),
            max_grad_norm=max_grad_norm,  # pyright: ignore[reportArgumentType] # zclip accepts None to disable the hard cap.
            clip_factor=float(zclip_clip_factor),
            warmup_steps=25,
        )
        self.writer = SummaryWriter(log_dir=str(log_dir or "tb"))
        self.step = 0
        self._tb_log_interval = max(1, int(tb_log_interval))
        self._prefetch_batches = bool(prefetch_batches)
        # Explicit finite-family opt-in only; no YAML/default/reload surface.
        self._frozen_policy_anchor: FrozenPolicyAnchor | None = None
        self._pass_graph: PassGraph | None = None
        self._frozen_policy_anchor_identity: dict[str, Any] | None = None
        self._prefetch_split_timing = bool(prefetch_split_timing)

        self.use_amp = bool(use_amp)
        self._amp_dtype = torch.bfloat16 if device.startswith("cuda") else None

        self.feature_dropout_p = float(feature_dropout_p)
  # Rebuild SF targets from sparse MultiPV labels at sample time, so an
  # SfTargetParams change applies to the SF-labelled rows already in the replay
  # window instead of waiting ~18h for it to turn over. On healthy data that is
  # ALL of them: every labelled row is written with sf_multipv_raw, so the
  # rebuild reaches 100% of the SF-labelled window and there is no mixture of
  # two target regimes. sf_rebuild_policy_frac reports dense targets actually
  # rewritten; sparse-policy rows can legitimately appear only in the WDL
  # coverage. sf_labelled_no_multipv_frac is the label-health detector.
  # False = use stored targets, bitwise identical to the pre-flag pipeline.
  # `set_sf_target_rebuild` flips it live.
        self.rebuild_sf_targets = bool(rebuild_sf_targets)
        self.sf_policy_sparse_ce = bool(sf_policy_sparse_ce)
        self.sf_target_params = sf_target_params or SfTargetParams()
  # Proof-of-effect for the rebuild: reported as sf_rebuild_*_frac.
        self._sf_rebuild_coverage = _SfRebuildCoverageAccumulator()
  # Offline-only: recompute categorical_target from stored outcome + sf_wdl so
  # categorical_blend_frac can be screened on existing shards (sidecar). Default
  # off = stored targets used unchanged.
        self.rebuild_categorical_target = bool(rebuild_categorical_target)
        self.categorical_target_params = categorical_target_params or CategoricalTargetParams()
        self._base_input_planes = int(LC0_FULL.num_planes)
  # Per-group dropout: (start_offset_from_base, num_planes, dropout_prob)
  # Groups: king_safety(10), pins(6), pawns(8), mobility(6), outposts(4).
  # Per-group overrides default to a -1 sentinel in TrialConfig (not None),
  # so treat any negative value as "fall back to global feature_dropout_p".
        _fdp = float(feature_dropout_p)

        def _resolve_fdp(v: float | None) -> float:
            return _fdp if v is None or v < 0 else float(v)

        self._feature_group_dropout = [
            (0, 10, _resolve_fdp(fdp_king_safety)),
            (10, 6, _resolve_fdp(fdp_pins)),
            (16, 8, _resolve_fdp(fdp_pawns)),
            (24, 6, _resolve_fdp(fdp_mobility)),
            (30, 4, _resolve_fdp(fdp_outposts)),
  # v2_threats block [34:63]. On v1 inputs (146 planes) the slice past
  # x.shape[1] is empty, so this entry is a no-op there.
            (34, 29, _fdp),
        ]
        self.w_policy = float(w_policy)
        self.w_soft = float(w_soft)
        self.soft_policy_min_tv = float(soft_policy_min_tv)
  # Validated HERE, at construction, so a bad yaml value fails the trial's
  # startup instead of raising (or silently inverting the target) inside the
  # first training step. `retemper_main_policy_target` re-checks it, because a
  # test or the offline rig can call the helper without a Trainer.
        self.policy_target_temp = float(policy_target_temp)
        retemper_main_policy_target(torch.ones(1, 2), temp=self.policy_target_temp)
        self.w_future = float(w_future)
        self.w_sf_own = float(w_sf_own)
        self.w_sf_own_regret = float(w_sf_own_regret)
  # Fabricated-tail gate. RESOLVED ONCE, HERE, and the REALIZED pair is what this
  # object stores -- so `_loss_kwargs`, the Ray RESULT ROW (`trainable_report.py`
  # emits both from these attributes) and anything else reading them carry the
  # value actually in force, not the one an operator typed. ⚑ `params.json` is the
  # exception and it is not fixable here: it persists the Ray `config`, i.e. the
  # typed value, which is exactly why the realized pair is emitted as a column.
  # `sf_regret_gate_scale` re-applies the same rule (a no-op on an already
  # resolved pair) so the offline rigs that call it directly are covered too.
  # ⚑ This WARNS and does not raise, unlike the floor's shape keys immediately
  # below; `resolve_sf_regret_gate_keys` records why the two differ.
        (
            self.sf_own_regret_listed_mass_min,
            self.sf_own_regret_unlisted_scale,
        ) = resolve_sf_regret_gate_keys(
            sf_own_regret_listed_mass_min, sf_own_regret_unlisted_scale,
        )
  # SF-approved-move floor. The WEIGHT is a plain live-pushable attribute like
  # every other `w_*` (`TRAINER_WEIGHT_KEYS`); the SHAPE is resolved ONCE, here,
  # and validated at construction so a bad tau kills startup rather than the
  # first step. `_loss_kwargs` re-stamps the live weight onto this object each
  # step, and `replace` re-runs `__post_init__`, so a live `w_sf_policy_floor`
  # edit is validated too instead of arriving raw at the consumer.
        self.w_sf_policy_floor = float(w_sf_policy_floor)
        self.sf_policy_floor_gumbel_topk = normalize_gumbel_topk(sf_policy_floor_gumbel_topk)
  # Whether `tau_played` is DERIVED from the search width or PINNED by the yaml.
  # `sync_search_width` re-derives only the former; a number an operator typed is
  # theirs to keep, and silently moving it would be a config edit nobody made.
        self._sf_policy_floor_tau_played_derived = sf_policy_floor_tau_played is None
        self.sf_policy_floor_params = SfPolicyFloorParams.resolve(
            w=self.w_sf_policy_floor,
            delta_cp=sf_policy_floor_delta_cp,
            tau=sf_policy_floor_tau,
            tau_top1=sf_policy_floor_tau_top1,
            tau_played=sf_policy_floor_tau_played,
            gumbel_topk=self.sf_policy_floor_gumbel_topk,
        )
  # SF-shape conditional KL, split exactly like the floor above: a live-pushable
  # WEIGHT plus a SHAPE resolved and validated once here, so a bad temperature
  # kills startup rather than the first step. `_loss_kwargs` re-stamps the live
  # weight with `replace`, which re-runs `__post_init__`, so a live
  # `w_sf_shape` edit is validated too instead of arriving raw at the consumer.
        self.w_sf_shape = float(w_sf_shape)
        self.sf_shape_params = SfShapeParams.resolve(
            w=self.w_sf_shape, temp_cp=sf_shape_temp_cp,
        )
        self.w_wdl = float(w_wdl)
        self.w_sf_move = float(w_sf_move)
        self.w_sf_eval = float(w_sf_eval)
        self.w_categorical = float(w_categorical)
        self.w_volatility = float(w_volatility)
        self.resid_channel_dropout = max(0.0, min(0.95, float(resid_channel_dropout)))
        if hasattr(self.model, "resid_channel_dropout"):
            setattr(self.model, "resid_channel_dropout", self.resid_channel_dropout)
        self.resid_channel_balance_weight = max(0.0, float(resid_channel_balance_weight))
        if hasattr(self.model, "resid_channel_balance_weight"):
            setattr(self.model, "resid_channel_balance_weight", self.resid_channel_balance_weight)
        self.w_sf_volatility = float(w_sf_volatility) if w_sf_volatility is not None else float(w_volatility)
        self.w_moves_left = float(w_moves_left)
        self.sf_wdl_frac = float(sf_wdl_frac)
        self.search_wdl_frac = float(search_wdl_frac)
        self.sf_wdl_conf_power = float(sf_wdl_conf_power)
        self.sf_wdl_draw_scale = float(sf_wdl_draw_scale)
        self.sf_wdl_temperature = float(sf_wdl_temperature)
        self.sf_search_dampen_sf_low = float(sf_search_dampen_sf_low)
        self.sf_search_dampen_sf_high = float(sf_search_dampen_sf_high)
        self.use_adjusted_wdl_target = bool(use_adjusted_wdl_target)
        self.adjusted_wdl_regret_source = str(adjusted_wdl_regret_source)
        self.adjusted_wdl_regret_scale = float(adjusted_wdl_regret_scale)
        self.adjusted_wdl_regret_cap = float(adjusted_wdl_regret_cap)
  # Terminal-proximal outcome share of the value target (train/losses.py).
  # `moves_left_max_plies` is NOT a knob of its own: it is the selfplay
  # `max_plies` cap the stored `moves_left` field was normalized by, and it is
  # captured at construction rather than pushed live because changing the cap
  # mid-run would retroactively re-interpret every row already in the replay
  # window. Do not move the cap while the transfer is on.
        self.wdl_terminal_outcome_plies = int(wdl_terminal_outcome_plies)
        self.wdl_terminal_outcome_full_plies = int(wdl_terminal_outcome_full_plies)
        self.wdl_terminal_outcome_sf_frac = float(wdl_terminal_outcome_sf_frac)
        self.moves_left_max_plies = float(moves_left_max_plies)

  # Data augmentation: mirror positions left-right (files) with given probability.
        self.mirror_prob = float(mirror_prob)

  # Optional torch.compile for training throughput. Failures and recompile
  # thrash are surfaced via apply_compile + CompileProbe instead of being
  # swallowed silently.
        self.model = apply_compile(
            self.model,
            mode=(compile_mode if use_compile else "off"),
            device=device,
        )
        self._compile_probe = CompileProbe()
        self._compile_probe.snapshot_baseline()
        # Report after the first 10 steps, and only for a compiled model: there "no graphs captured" is a finding.
        self._compile_probe_steps_remaining = 10 if hasattr(self.model, "_orig_mod") else 0

  # Gradient accumulation
        self.accum_steps = max(1, int(accum_steps))

  # LR schedule: linear warmup, then either cosine restarts or a WSD-style
  # release cycle that stays flat until the final tail.
        self._peak_lr = float(lr)
        self._warmup_steps = int(warmup_steps)
        if warmup_lr_start is None:
            self._warmup_lr_start = max(0.0, float(lr_eta_min))
        else:
            self._warmup_lr_start = max(0.0, float(warmup_lr_start))
        self._lr_schedule = str(lr_schedule).lower()
        self._lr_release_cycle_steps = int(lr_release_cycle_steps)
        if self._lr_schedule in ("cosine", "cosine_warm_restarts", "warm_restarts"):
            self._scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.opt, T_0=int(lr_T0), T_mult=int(lr_T_mult), eta_min=float(lr_eta_min),
            )
        elif self._lr_schedule in ("sqrt_release", "wsd_sqrt", "wsd_sqrt_release"):
            self._scheduler = _SqrtReleaseLRScheduler(
                self.opt,
                cycle_steps=int(lr_release_cycle_steps),
                release_start_frac=float(lr_release_start_frac),
                min_scale=float(lr_release_min_scale),
                release_shape=str(lr_release_shape),
            )
        else:
            raise ValueError(
                f"Unknown lr_schedule {lr_schedule!r}. "
                "Supported: cosine, sqrt_release"
            )
        self._set_initial_lrs()

  # Stochastic Weight Averaging (SWA): maintain a running average of model
  # weights for smoother, more generalizable exported networks.
        self._swa_start = int(swa_start)
        self._swa_freq = max(1, int(swa_freq))
        self._swa_model: torch.optim.swa_utils.AveragedModel | None = None
        self._init_swa()

  # ⚑ THE ONLY ARTIFACT THAT NAMES THE REALIZED TARGET TEMPERATURE. Everything
  # else a reader might reach for reports a DIFFERENT number: `params.json` is
  # the LAUNCH config (and says nothing about what the constructor accepted),
  # `scripts/retarget_retrain.py` never writes one at all, and
  # `scripts/audit_targets.py`'s "production training target" row is rebuilt
  # from the flat `temperature` key -- the selfplay SAMPLING temperature, an
  # unrelated knob -- so it reads identically whether or not this one is live.
  # Without this line an arm whose value never reached `compute_loss` is
  # indistinguishable from one whose did reach it, which is this codebase's
  # signature defect (a value accepted and then silently ignored).
  #
  # ⚑ LAST STATEMENT OF `__init__`, and that placement is load-bearing. Review
  # found `eval_pinned_temp=1` written as a string LITERAL when the print sat
  # beside the assignment above -- a claim, not a measurement, in the one line
  # whose entire justification is that it reports realized values. It cannot be
  # a real read up there: `_loss_kwargs` touches `self.w_future` and every other
  # weight, so reading `_eval_loss_kwargs` mid-constructor raises
  # `AttributeError: 'Trainer' object has no attribute 'w_future'`. Down here all
  # three fields are reads of state the training step will actually use. Keep any
  # new attribute assignment ABOVE this print.
  #
  # UNCONDITIONAL on purpose: the control arm's `1.0` has to be a positive
  # record, not an absent line that could equally mean "old code".
  # `reshape_active` comes from `policy_target_temp_active`, the same predicate
  # `retemper_main_policy_target` gates its early return on, so the claim and
  # the arithmetic cannot drift apart.
  # `!r`, not `.6g`: review found `.6g` renders 1.0000001 as `1`, which is both
  # self-contradictory next to `reshape_active=True` and indistinguishable from
  # the control arm. `repr` is shortest-round-trip, so the printed text always
  # reconstructs the float that was installed.
  # print(), NOT logging.info() -- the trial actor installs no logging handler,
  # so an INFO record is discarded; see the export_swa comment below.
  # ⚑ NO `^` ANCHOR when grepping for this. Ray prefixes actor stdout with
  # `(train_trial pid=NNNN)` and an ANSI colour code, so an anchored grep
  # returns 0 matches on a real trial log and reads as "the arm never ran".
        self._assert_gated_heads_exist()

        print(
            f"[trainer] policy_target_temp={self.policy_target_temp!r} "
            f"reshape_active={policy_target_temp_active(self.policy_target_temp)} "
            f"eval_pinned_temp={self._eval_loss_kwargs['policy_target_temp']!r}",
            flush=True,
        )

  # ⚑ ANNOUNCED OFF `_loss_kwargs`, THE DICT `compute_loss` IS ACTUALLY CALLED
  # WITH -- not off `self.sf_policy_floor_params`, and emphatically not by
  # re-deriving `1 / topk` here. "Resolve and print in one place, re-derive the
  # default at the call site" is a mutant that survives every executing wiring
  # test we have, because both halves are individually right. Reading the
  # consumer's own parameter is the only phrasing that cannot express it.
  # The root-search inclusion guarantee `1/gumbel_topk` is printed NEXT TO the
  # tau actually installed, so the comparison the guard makes is on the record
  # even in the (normal) case where it does not fire.
  #
  # ⚑ `guarantees_inclusion` TOOK ITS MIN OVER TWO OF THE THREE THRESHOLDS AND
  # PRINTED A CLAIM ABOUT ALL OF THEM. `tau_top1` was omitted, so the line read
  # `guarantees_inclusion=True` next to `tau_top1=0.001` -- and that is the one
  # threshold SF's best move gets ALONE, on the rows where our argmax already is
  # it (`adaptive` is empty there, so the running max reduces to `tau_top1`).
  # The floor was behaving correctly; the boolean was lying, which is the worse
  # of the two because it is the half an operator reads. It now takes the min
  # over the same three keys `warn_if_below_search_inclusion` checks, so the
  # printed claim and the guard cannot disagree.
        floor = self._loss_kwargs["sf_policy_floor"]
        guarantee = search_inclusion_guarantee_tau(self.sf_policy_floor_gumbel_topk)
        floored = min(floor.tau, floor.tau_top1, floor.tau_played or 1.0)
        print(
            f"[trainer] sf_policy_floor w={floor.w!r} delta_cp={floor.delta_cp!r} "
            f"tau={floor.tau!r} tau_top1={floor.tau_top1!r} "
            f"tau_played={floor.tau_played!r} "
            f"gumbel_topk={self.sf_policy_floor_gumbel_topk!r} "
            f"deterministic_rank_tau={guarantee!r} "
  # ⚑ NOT "guarantees_inclusion". Under production Gumbel noise admission is a
  # PROBABILITY, not a guarantee -- measured at 0.73 for a move at exactly
  # 1/topk with a broad prior tail at gumbel_scale 1.0. The operator-facing
  # string now says only what is true: tau is at or above the
  # DETERMINISTIC-RANKING threshold. A correction note elsewhere is no defence
  # for a line that literally prints the wrong word.
            f"at_or_above_deterministic_rank_tau={floored >= guarantee}",
            flush=True,
        )
      # ⚑ ANNOUNCED FROM THE CONSUMER'S OWN OBJECT, like the floor above: this
      # reads `self._loss_kwargs["sf_shape"]`, the exact object `compute_loss`
      # is handed, NOT `self.w_sf_shape` and NOT the yaml. A line rebuilt from
      # `self` would agree with a trainer that dropped the config on the floor,
      # which is the trap this repo has already paid for. It prints
      # unconditionally, including at `w=0.0`, because "the term is present and
      # inert" and "the term never got wired" are the two states an operator
      # most needs to tell apart -- and the shipped weight is 0.0, so a
      # print-only-when-active line would be invisible exactly when it matters.
        sf_shape = self._loss_kwargs["sf_shape"]
        print(
            f"[trainer] sf_shape w={sf_shape.w!r} temp_cp={sf_shape.temp_cp!r} "
            f"active={sf_shape.w != 0.0} "
            f"in_ruler_shape={'sf_shape_temp_cp' in self._ruler_loss_shape()}",
            flush=True,
        )

    def sync_search_width(self, gumbel_topk: object) -> None:
        """Re-point the SF-policy floor at the LIVE root width.

        ⚑ `gumbel_topk` IS LIVE AND THE FLOOR'S DERIVED `tau_played` WAS NOT.
        `gumbel_topk` is deliberately NOT in `_STARTUP_ONLY_TRIAL_KEYS` -- the
        loop re-reads it off `tc` every iteration and it reaches selfplay
        immediately -- while `tau_played = 1/topk` was resolved ONCE, at
        construction. A live width edit therefore moved the search and left the
        collar guaranteeing inclusion in a top-k that no longer exists, and the
        startup-only machinery structurally could not warn, because the key
        genuinely IS live for its other consumer. That is this repo's signature
        defect wearing the opposite mask: not a knob that never arrives, but a
        DERIVED value that stops tracking the thing it was derived from.

        Called from `trainable_config_ops._sync_trainer_weights`, beside the
        other per-iteration pushes, so it runs on the same cadence as the edit
        it is reacting to. A PINNED `tau_played` is never moved -- it is
        re-CHECKED instead, through the same `warn_if_below_search_inclusion`
        the config loader uses, so the guard and the criterion cannot drift.
        """
        topk = normalize_gumbel_topk(gumbel_topk)
        if topk == self.sf_policy_floor_gumbel_topk:
            return
        previous = self.sf_policy_floor_gumbel_topk
        self.sf_policy_floor_gumbel_topk = topk
        floor = self.sf_policy_floor_params
        if self._sf_policy_floor_tau_played_derived:
            floor = replace(floor, tau_played=search_inclusion_guarantee_tau(topk))
            self.sf_policy_floor_params = floor
        warn_if_below_search_inclusion(
            tau=floor.tau, tau_top1=floor.tau_top1, tau_played=floor.tau_played,
            gumbel_topk=topk,
            context=f"live gumbel_topk edit {previous} -> {topk}",
        )
        print(
            f"[trainer] sf_policy_floor gumbel_topk {previous} -> {topk}: "
            f"tau_played={self._loss_kwargs['sf_policy_floor'].tau_played!r} "
            f"(derived={self._sf_policy_floor_tau_played_derived})",
            flush=True,
        )

    def _assert_gated_heads_exist(self) -> None:
        """⚑ FAIL CLOSED on a positive weight whose head was DELIBERATELY not built.

        `enable_policy_sf_head: false` omits `policy_sf` entirely, and
        `compute_loss` treats a missing optional head as a zero loss -- correct
        for partial-model rigs, but it would let someone turn the SF-move teacher
        on against a net that has no head to train, see a clean run, and read the
        whole readout window as if the teacher had been training. That is this
        codebase's signature defect (a value accepted and then silently ignored).

        `w_sf_move` is the ONLY weight that reads `policy_sf`; `w_sf_own` and
        `w_sf_own_regret` train `policy_own` through the sf_p0 terms.

        ⚑ TWO THINGS REVIEW FOUND WRONG with the obvious implementation, both of
        which this docstring exists to keep fixed:

        1. **Trigger on the DELIBERATE CHOICE, not on `policy_sf is None`.** Every
           test double and partial-model rig in the repo lacks the attribute, so
           the `is None` form refused to construct 107 of them. `ChessNet` records
           `enable_policy_sf_head`, so its ABSENCE means "not a net that made this
           choice" and the guard must stay silent.
        2. **A construction-time check CANNOT FIRE for the case named above.**
           `w_sf_move` is in `TRAINER_WEIGHT_KEYS`, and `_sync_trainer_weights`
           does `setattr(trainer, wk, ...)` EVERY ITERATION so live-yaml and PB2
           changes take effect immediately (`_apply_donor_config_overlay` is a
           second post-construction writer). Measured: construct at 0.0, sync to
           0.15, and `sf_move_ce` is 0.0 with no exception. ⇒ the check must be
           re-evaluated after every possible mutation, not only at construction.

        ⚑ 3. **AND IT MUST NOT BE EVALUATED IN `_loss_kwargs`, WHICH IS WHERE (2)
           FIRST PUT IT.** `_loss_kwargs` is on the HOLDOUT RULER's call graph:
           `eval_ruler_id_for` derives the ruler identity from
           `call_closure(Trainer._compute_metrics)`, which reaches
           `_eval_loss_kwargs` -> `_loss_kwargs`. Adding a frame there changed the
           pinned id (`v1:full_pass:73ff47d368fbe10e` ->
           `...:05909d0fdfd8bbad`) and CI caught it -- a ruler-identity change
           invalidates every best-model comparison across it, which is strictly
           worse than the defect this guard prevents. ⇒ it is called from the TOP
           OF `train_steps` (every iteration, training-only call graph) and once
           from `__init__` so an already-wrong launch config fails before any
           compute. Do not move it back onto anything `_compute_metrics` reaches.
        """
        model = getattr(self.model, "_orig_mod", self.model)
        # Absent attribute => not a net that opted out => nothing to check.
        if getattr(model, "enable_policy_sf_head", True):
            return
        if float(self.w_sf_move) > 0.0:
            raise ValueError(
                f"w_sf_move={float(self.w_sf_move)} > 0 but the model was built "
                "with enable_policy_sf_head=false, so there is no `policy_sf` head "
                "to train; rebuild with enable_policy_sf_head=true or set "
                "w_sf_move=0.0",
            )

    def _init_swa(self) -> None:
        """(Re)initialize SWA from current model weights.

        Must be called after any external weight load (bootstrap, salvage)
        because AveragedModel deep-copies at creation time.
        """
        if self._swa_start >= 0:  # 0 = start immediately, <0 = disabled
            self._swa_model = torch.optim.swa_utils.AveragedModel(self.model)
        else:
            self._swa_model = None

    def _should_log_step_scalars(self) -> bool:
        return (self.step % self._tb_log_interval) == 0

  # ⚑ LOG-ONLY, deliberately. See `sf_wdl_effective_frac`'s field comment: a
  # raise here would be a new fatal path in an iteration loop that has
  # `finally:` and zero `except`, for a state production (712/713 labelled
  # shards) cannot reach. The bar is not 0 for the same reason — a single
  # partially-labelled shard would otherwise warn every iteration forever.
    _VALUE_BLEND_LEAK_WARN = 0.01

    def _warn_if_value_blend_leaks_to_outcome(self, metrics: TrainMetrics) -> None:
        """Say so when a value-blend share lands on the raw game outcome.

        ⚑ BOTH components, because both fall back to the same one-hot. Reading
        only the SF half reports a clean 0.0000 on a batch training its ENTIRE
        value target on the outcome through the search half — measured through
        the real `compute_loss` in `tests/test_value_blend_guard.py`.

        ⚑ AND ONLY ON AN ITERATION THAT TRAINED. When no microbatch ran, the
        ratio keys never reach `sums`, `_ratio_metric_kwargs` skips the fields
        entirely, and both columns sit at their 0.0 dataclass default — which
        reads as "nothing was labelled" and would warn that the whole value
        target became the game outcome on an ingest-drought iteration where
        nothing was trained at all. An absent measurement is not a measurement
        of zero.

        ⚑⚑ AND THE WEIGHTS ARE THE NORMALIZED ONES, NOT THE RAW ATTRIBUTES.
        `compute_loss` puts both fracs through `normalize_value_blend_fracs`, so
        when they sum above 1 the APPLIED weights are smaller than the
        attributes — and this warning multiplied the shortfall by the raw ones.
        Measured: `sf_wdl_frac 0.8` + `search_wdl_frac 0.8` with 50% effective SF
        coverage realizes a 0.25 leak and this reported 0.40, i.e. 1.6x, so the
        0.01 incident bar could fire on a leak the objective never had. The same
        helper the loss uses, per its own docstring: one implementation, two
        callers.

        ⚑⚑ THAT CORRECTION IS **LATENT ON TODAY'S PRODUCTION CONFIG** — STATE THAT
        BEFORE ANYONE HUNTS A 1.6x ERROR IN A LIVE TB SERIES. `blend_sum > 1.0` is
        the only branch `normalize_value_blend_fracs` renormalises on, and the
        live `configs/pbt2_small.yaml` cannot reach it: `sf_wdl_frac: 0.69` +
        `search_wdl_frac: 0.31` is EXACTLY 1.0 (measured in IEEE754, not assumed —
        `0.69 + 0.31 == 1.0` is True, so not even a float epsilon crosses it), and
        `sf_wdl_frac_floor: 0.69` equals the start, so `_dynamic_sf_wdl_weight`
        interpolates between 0.69 and 0.69 and the PID ramp cannot lift it. On
        production this function is therefore bit-identical before and after the
        fix. The states that DO reach it, all real:

          * a live-yaml edit raising either frac. Both keys are in
            `TRAINER_WEIGHT_KEYS`, so `_sync_trainer_weights` pushes them onto the
            running trainer every iteration, and neither has a `TrialConfig`
            validator (CLAUDE.md category (c)) — `search_wdl_frac: 0.8` lands
            silently;
          * a PB2 mutation of either key, same path;
          * the lc0 positive control's own oversubscribed arms, which is where the
            regression test lives.

        ⇒ this is a correct fix to a REACHABLE-BUT-UNVISITED path, i.e. a latent
        guard, not a live 1.6x mis-report. Do not "fix" the reach by changing the
        blend: the 0.69/0.31 split is load-bearing (CLAUDE.md, "the WDL blend's SF
        component is load-bearing — do not zero it").
        """
        if metrics.train_steps_done <= 0:
            return
        sf_frac, search_frac, _game_frac = normalize_value_blend_fracs(
            float(getattr(self, "sf_wdl_frac", 0.0) or 0.0),
            float(getattr(self, "search_wdl_frac", 0.0) or 0.0),
        )
        leaks = [
            (name, frac * (1.0 - effective))
            for name, frac, effective in (
                ("sf_wdl_frac", sf_frac, float(metrics.sf_wdl_effective_frac)),
                ("search_wdl_frac", search_frac,
                 float(metrics.search_wdl_effective_frac)),
            )
            if frac > 0.0
        ]
        leaked = sum(leak for _name, leak in leaks)
        if leaked <= self._VALUE_BLEND_LEAK_WARN:
            return
        logging.getLogger(__name__).warning(
            "value blend: %.4f of the WDL target fell onto the RAW GAME OUTCOME "
            "this iteration (%s; effective label mass sf=%.4f search=%.4f). "
            "losses.py does this silently; see train/value_blend_guard.py.",
            leaked,
            ", ".join(f"{name} leaked {leak:.4f}" for name, leak in leaks),
            float(metrics.sf_wdl_effective_frac),
            float(metrics.search_wdl_effective_frac),
        )

    def _warn_if_grad_norm_median_past_watch(self, metrics: TrainMetrics) -> None:
        """Fire the pre-committed I11 watch when the hard cap stops being a tail guard.

        BOTH halves of I11's condition are gates: the windowed median past
        `GRAD_NORM_MEDIAN_WATCH` *and* the hard-clip rate past
        `GRAD_HARD_CLIP_RATE_WATCH`. The median alone was the whole gate until
        2026-08-24, which made this a broken instrument rather than a noisy one:
        it emitted on EVERY iteration of the production run — 728 of 728 on
        trial dea5e, and 124 of 124 windows on the earlier run the ledger
        quotes — at a measured hard-clip rate of 0.0%, telling operators to
        re-set a `zclip_max_norm` that had not bound on a single step. The
        median is a property of the gradients; only the hard-clip rate is a
        property of the CAP, and the cap is what the message is about.

        ⚑ THE MESSAGE NAMES THE CLIP THAT BOUND, not the one the reader might
        assume. `effective_clip = min(adaptive_threshold, zclip_max_norm)`, so
        two different knobs can be the one scaling the gradient, and only
        `zclip_max_norm` is re-settable as a "cap". Naming the wrong one sends
        the operator to a knob that cannot move the number they are looking at
        — the defect this method exists to stop repeating.
        """
        max_grad_norm = getattr(self.zclip, "max_grad_norm", None)
        if max_grad_norm is None or metrics.grad_norm_samples <= 0:
            return
        if metrics.grad_norm_median <= GRAD_NORM_MEDIAN_WATCH:
            return
        if metrics.grad_hard_clip_rate < GRAD_HARD_CLIP_RATE_WATCH:
            return
  # Both rates are BOUND rates (see the TrainMetrics comment): they partition
  # `grad_clip_rate`, so ">=" here is "the hard cap won the min() at least as
  # often as the adaptive threshold did".
        hard_binds = metrics.grad_hard_clip_rate >= metrics.grad_adaptive_bound_rate
        if hard_binds:
            binding = (
                f"the HARD cap zclip_max_norm={float(max_grad_norm):.2f} is the "
                f"binding clip ({100.0 * metrics.grad_hard_clip_rate:.1f}% of "
                f"steps, vs {100.0 * metrics.grad_adaptive_bound_rate:.1f}% for "
                "the adaptive threshold): it is acting as an LR cap, not a tail "
                "guard — re-set zclip_max_norm"
            )
        else:
  # ⚑ NAMING A KNOB IS NOT ENOUGH — SAY WHETHER IT CAN BE REACHED. The
  # adaptive threshold's knobs are `zclip_z_thresh` and `zclip_alpha`, and
  # `ZClip.__init__` reads BOTH once: nothing in `tune/` pushes either at a
  # running trial, so a live yaml edit to them is overlaid into the config,
  # never re-read, and silently ignored until the next restart. Only
  # `zclip_max_norm` has a live path (`set_grad_clip_max_norm`, pushed every
  # iteration from `tune/trainable.py`) — and that setter exists precisely
  # because editing it live USED to be a silent no-op. Telling an operator to
  # "re-set zclip_z_thresh" without saying it needs a restart reproduces this
  # repo's signature defect inside the very message that exists to stop it.
            binding = (
                "the ADAPTIVE z-score threshold is the binding clip "
                f"({100.0 * metrics.grad_adaptive_bound_rate:.1f}% of steps, vs "
                f"{100.0 * metrics.grad_hard_clip_rate:.1f}% for the hard cap "
                f"zclip_max_norm={float(max_grad_norm):.2f}). Its knobs are "
                "zclip_z_thresh / zclip_alpha and BOTH ARE RESTART-GATED: zclip "
                "reads them once at construction and nothing pushes them at a "
                "running trial, so a live yaml edit to either is silently "
                "ignored until the next restart. zclip_max_norm is the only "
                "clip knob that takes effect mid-run, and it is binding the "
                "smaller share here"
            )
        logging.getLogger(__name__).warning(
            "grad-norm median %.3f over %d step(s) is past the pre-committed "
            "watch threshold %.2f and the hard-clip rate %.1f%% is past %.1f%%: "
            "%s (adaptive threshold fired on %.1f%% of steps; any clip bound on "
            "%.1f%%) (docs/rl_loop_audit.md I11)",
            metrics.grad_norm_median, metrics.grad_norm_samples,
            GRAD_NORM_MEDIAN_WATCH,
            100.0 * metrics.grad_hard_clip_rate,
            100.0 * GRAD_HARD_CLIP_RATE_WATCH,
            binding,
            100.0 * metrics.grad_adaptive_clip_rate,
            100.0 * metrics.grad_clip_rate,
        )

    def model_arch(self) -> dict[str, Any]:
        """The net's settings as :meth:`save` writes them, for a loader that takes nothing but a checkpoint of exactly this net."""
        if self._model_config is None:
            raise ValueError("this trainer was given no model settings")
        return checkpoint_arch(self._model_config)

    def record_training_pass(self, record: Record | None = None) -> PassGraph:
        """Run every training pass from now on as a replayed CUDA graph (``pass_graph.py``), but the first with a new batch shape.
        Refused where the pass is not the plain one. ``record`` replaces the recorder in tests."""
        self._pass_graph = PassGraph(self, record)
        return self._pass_graph

    @contextmanager
    def _grad_norm_from(self, recorded: PassResult | None) -> Generator[None]:
        """Have ZClip read the norm that a recorded pass has measured, in place of measuring it tensor by tensor."""
        if recorded is None:
            yield
            return
        self.zclip._compute_grad_norm = lambda _model: recorded.grad_norm()  # pyright: ignore[reportAttributeAccessIssue]
        try:
            yield
        finally:
            del self.zclip._compute_grad_norm

    @property
    def _grad_clip_target(self) -> Any:
        """Whatever `ZClip.step` is handed: the AdamW scope, or the whole model.

        Resolved on every call so it follows `self.model` through
        `apply_compile`'s rebinding, exactly as the pre-scope code did.
        """
        return self.model if self._grad_clip_scope is None else self._grad_clip_scope

    def _matrix_grad_norm(self) -> float:
        """2-norm of the scale-invariant matrix group's grads (0.0 when empty).

        Accumulated in float32 regardless of parameter dtype: the number has to
        be comparable with the AdamW group's, and it doubles as the non-finite
        guard in `_run_optimizer_step`, so it must not itself overflow. A
        2-norm is non-finite exactly when some element is, which is what makes
        that guard free — it rides the sync `_zclip_step` already pays for.
        """
        norms = [
            param.grad.detach().to(torch.float32).norm(2)
            for param in self._matrix_clip_params
            if param.grad is not None
        ]
        if not norms:
            return 0.0
        return float(torch.linalg.vector_norm(torch.stack(norms)))

    def _whole_model_grad_norm(self, clipped_norm: float, matrix_norm: float) -> float:
        """Pre-clip L2 norm over EVERY trainable gradient, from the per-group norms.

        Both inputs are the pre-clip readings `_run_optimizer_step` already
        holds (`_matrix_grad_norm` and `_zclip_step`'s return), so this costs
        no further pass over the parameters. With a clip scope the two groups
        partition the trainable parameters, so the whole-model norm is their
        root-sum-square. Without one, zclip measured the whole model itself,
        and adding the matrix norm again would double-count it.
        """
        if self._grad_clip_scope is None:
            return float(clipped_norm)
        return math.hypot(float(clipped_norm), float(matrix_norm))

    def _zclip_stats_snapshot(self) -> tuple[bool, Any, Any, list[float]]:
        """zclip's whole adaptive state: (initialized, mean, var, warmup buffer)."""
        return (
            bool(getattr(self.zclip, "initialized", False)),
            getattr(self.zclip, "mean", None),
            getattr(self.zclip, "var", None),
            list(getattr(self.zclip, "buffer", None) or []),
        )

    def _restore_zclip_stats(self, snapshot: tuple[bool, Any, Any, list[float]]) -> None:
        """Roll zclip's adaptive state back to a snapshot.

        `_run_optimizer_step` uses this when it discards a step, because
        `ZClip.step` folds whatever norm it computed into the EMA
        unconditionally and a single nan there is PERMANENT: `mean` becomes
        nan, every later `z = (norm - nan) / std` is nan, `nan > z_thresh` is
        False, so `_compute_clip_val` returns None for the rest of the run and
        the adaptive clipper is silently switched off while the fixed cap goes
        on reporting normally. During warmup the same value lands in `buffer`
        and `_initialize_ema` averages it, seeding the EMA nan from the start.
        A discarded step is not a gradient magnitude and must not shape the
        statistics.
        """
        self.zclip.initialized, self.zclip.mean, self.zclip.var, self.zclip.buffer = snapshot

    def zclip_state_dict(self) -> dict[str, Any]:
        """zclip's adaptive state, as plain JSON-able scalars for a checkpoint.

        Built from `_zclip_stats_snapshot` rather than reading `self.zclip`
        again, so "zclip's adaptive state" has ONE definition in this file. A
        second field list here would drift the moment the upstream class grows
        one, and the failure would be silent: the missing field simply resets
        every restart, which is the very bug this method exists to close.
        """
        initialized, mean, var, buffer = self._zclip_stats_snapshot()
        return {
            "initialized": bool(initialized),
            "mean": None if mean is None else float(mean),
            "var": None if var is None else float(var),
            "buffer": [float(v) for v in buffer],
            "warmup_steps": int(getattr(self.zclip, "warmup_steps", 0)),
        }

    def load_zclip_state(self, state: Any) -> bool:
        """Restore zclip's EMA from a checkpoint payload. True when it took.

        Returns False -- leaving the fresh warmup state exactly as the
        constructor built it -- for every reason a restore should not happen,
        and says which in the log. The caller reports the outcome either way;
        a restore that quietly does nothing is the failure mode this whole
        change is about.

        ⚑ A non-finite `mean` or `var`, or a negative `var`, is REFUSED
        rather than restored. Per
        `_restore_zclip_stats`: one nan in the EMA is permanent, because every
        later `z = (norm - nan) / std` is nan, `nan > z_thresh` is False, and
        `_compute_clip_val` returns None for the rest of the run -- the
        adaptive clipper is off while the fixed cap goes on reporting
        normally. Persisting the state means a poisoned EMA would otherwise
        survive the restart that used to clear it, so this path can only be
        added together with the refusal.
        """
        log = logging.getLogger(__name__)
        if state is None:
            log.info(
                "zclip: checkpoint carries no adaptive state; starting a fresh "
                "%d-step EMA warmup (expected for checkpoints written before "
                "this key existed)",
                int(getattr(self.zclip, "warmup_steps", 0)),
            )
            return False
        if not isinstance(state, dict):
            log.warning(
                "zclip: checkpoint adaptive state is %s, not a dict; starting "
                "a fresh EMA warmup", type(state).__name__,
            )
            return False

        try:
            initialized = bool(state["initialized"])
            raw_mean = state.get("mean")
            raw_var = state.get("var")
            mean = None if raw_mean is None else float(raw_mean)
            var = None if raw_var is None else float(raw_var)
            buffer = [float(v) for v in (state.get("buffer") or [])]
        except (KeyError, TypeError, ValueError) as exc:
            log.warning(
                "zclip: checkpoint adaptive state is malformed (%s); starting "
                "a fresh EMA warmup", exc,
            )
            return False

        if initialized and (mean is None or var is None):
            log.warning(
                "zclip: checkpoint claims an initialized EMA but carries "
                "mean=%r var=%r; starting a fresh EMA warmup", mean, var,
            )
            return False
        finite = [v for v in (mean, var, *buffer) if v is not None]
        if not all(math.isfinite(v) for v in finite):
            log.warning(
                "zclip: REFUSING a non-finite checkpoint EMA (mean=%r var=%r); "
                "a nan here disables the adaptive clipper permanently while "
                "the fixed cap keeps reporting normally. Starting a fresh EMA "
                "warmup", mean, var,
            )
            return False

        if var is not None and var < 0.0:
            log.warning(
                "zclip: REFUSING a negative checkpoint EMA variance (%r); "
                "keeping the current adaptive state", var,
            )
            return False

        self._restore_zclip_stats((initialized, mean, var, buffer))
        if initialized and mean is not None and var is not None:
            log.info(
                "zclip: restored adaptive EMA from checkpoint "
                "(mean=%.4f var=%.4f std=%.4f); the adaptive branch is live "
                "from the first step of this run instead of after a %d-step "
                "warmup", mean, var, var ** 0.5,
                int(getattr(self.zclip, "warmup_steps", 0)),
            )
        else:
            log.info(
                "zclip: restored a PARTIAL warmup buffer from checkpoint "
                "(%d/%d norms collected); the EMA was not yet initialized "
                "when the checkpoint was written",
                len(buffer), int(getattr(self.zclip, "warmup_steps", 0)),
            )
        return True

    def _zclip_step(self, *, collect_stats: bool) -> tuple[float, dict[str, float] | None]:
        if self.grad_clip_mode == "none":
            # Measure through the same local/distributed norm implementation,
            # without ZClip.step's gradient scaling OR adaptive-state update.
            # The optimizer-step nonfinite guard still consumes this norm.
            total_norm = float(self.zclip._compute_grad_norm(self._grad_clip_target))
            stats = {
                "total_norm": total_norm, "effective_clip": total_norm,
                "adaptive_clip": 0.0, "adaptive_bound": 0.0,
                "hard_clip": 0.0, "clipped": 0.0,
            } if collect_stats else None
            return total_norm, stats
        if not collect_stats:
            return float(self.zclip.step(self._grad_clip_target)), None

        was_initialized = bool(getattr(self.zclip, "initialized", False))
        mean_raw = getattr(self.zclip, "mean", 0.0)
        var_raw = getattr(self.zclip, "var", 0.0)
        mean = float(mean_raw if mean_raw is not None else 0.0)
        var = float(var_raw if var_raw is not None else 0.0)
        total_norm = float(self.zclip.step(self._grad_clip_target))
        clip_val = None
        if was_initialized:
            std = var ** 0.5
            mode = str(getattr(self.zclip, "mode", "zscore"))
            z_thresh = float(getattr(self.zclip, "z_thresh", 0.0))
            if mode == "percentile":
                threshold = mean + z_thresh * std
                if total_norm > threshold:
                    clip_val = threshold
            elif mode == "zscore":
                z_score = (total_norm - mean) / (std + float(getattr(self.zclip, "eps", 1e-8)))
                if z_score > z_thresh:
                    clip_option = str(getattr(self.zclip, "clip_option", "adaptive_scaling"))
                    if clip_option == "adaptive_scaling":
                        eta = z_score / z_thresh
                        clip_val = (mean + (z_thresh * std) / eta) * float(getattr(self.zclip, "clip_factor", 1.0))
                    elif clip_option == "mean":
                        clip_val = mean
        adaptive_clip = float(clip_val) if clip_val is not None else total_norm
        max_grad_norm = getattr(self.zclip, "max_grad_norm", None)
        effective_clip = adaptive_clip
        if max_grad_norm is not None:
            effective_clip = min(effective_clip, float(max_grad_norm))

        clipped = effective_clip < total_norm
  # WHICH clip bound, not which fired. `effective_clip` is the `min()` of the
  # two candidates, so the hard cap bound exactly when it IS that min and the
  # min is below the step's own norm. Everything else that clipped was bound by
  # the adaptive threshold, which makes the two flags a partition of `clipped`
  # — asserted in tests, and relied on by `_warn_if_grad_norm_median_past_watch`
  # to name the binding clip. A tie (adaptive threshold exactly equal to the
  # cap) is credited to the hard cap: the gradient is scaled to `max_grad_norm`
  # either way, and the operator's re-settable knob is the one worth naming.
        hard_bound = (
            max_grad_norm is not None
            and clipped
            and effective_clip == float(max_grad_norm)
        )
        stats = {
            "total_norm": total_norm,
            "effective_clip": float(effective_clip),
            "adaptive_clip": 1.0 if clip_val is not None and adaptive_clip < total_norm else 0.0,
            "adaptive_bound": 1.0 if clipped and not hard_bound else 0.0,
            "hard_clip": 1.0 if hard_bound else 0.0,
            "clipped": 1.0 if clipped else 0.0,
        }
        return total_norm, stats

    @property
    def _loss_kwargs(self) -> dict[str, Any]:
        return {
            "w_policy": self.w_policy, "w_soft": self.w_soft, "w_future": self.w_future,
            "w_sf_own": self.w_sf_own, "w_sf_own_regret": self.w_sf_own_regret,
            "sf_own_regret_listed_mass_min": self.sf_own_regret_listed_mass_min,
            "sf_own_regret_unlisted_scale": self.sf_own_regret_unlisted_scale,
            "soft_policy_min_tv": self.soft_policy_min_tv,
            "policy_target_temp": self.policy_target_temp,
            "w_wdl": self.w_wdl, "w_sf_move": self.w_sf_move, "w_sf_eval": self.w_sf_eval,
            "w_categorical": self.w_categorical, "w_volatility": self.w_volatility,
            "w_sf_volatility": self.w_sf_volatility, "w_moves_left": self.w_moves_left,
            "sf_wdl_frac": self.sf_wdl_frac, "search_wdl_frac": self.search_wdl_frac,
            "sf_wdl_conf_power": self.sf_wdl_conf_power,
            "sf_wdl_draw_scale": self.sf_wdl_draw_scale,
            "sf_wdl_temperature": self.sf_wdl_temperature,
            "sf_search_dampen_sf_low": self.sf_search_dampen_sf_low,
            "sf_search_dampen_sf_high": self.sf_search_dampen_sf_high,
            "use_adjusted_wdl_target": self.use_adjusted_wdl_target,
            "adjusted_wdl_regret_source": self.adjusted_wdl_regret_source,
            "adjusted_wdl_regret_scale": self.adjusted_wdl_regret_scale,
            "adjusted_wdl_regret_cap": self.adjusted_wdl_regret_cap,
            "wdl_terminal_outcome_plies": self.wdl_terminal_outcome_plies,
            "wdl_terminal_outcome_full_plies": self.wdl_terminal_outcome_full_plies,
            "wdl_terminal_outcome_sf_frac": self.wdl_terminal_outcome_sf_frac,
            "moves_left_max_plies": self.moves_left_max_plies,
            "sf_sparse_params": self.sf_target_params if self.sf_policy_sparse_ce else None,
  # `replace`, not the stored object: `w_sf_policy_floor` is live-pushed by
  # `_apply_lr_gamma_weights` (it is in `TRAINER_WEIGHT_KEYS`), and a frozen
  # object captured at construction would swallow that edit -- a knob that is
  # accepted, echoed back correct in the result row, and never reaches the
  # consumer. The SHAPE fields stay as resolved at construction; they are
  # classified restart-required in `_STARTUP_ONLY_TRIAL_KEYS`.
            "sf_policy_floor": replace(
                self.sf_policy_floor_params, w=float(self.w_sf_policy_floor),
            ),
  # `replace` for the same reason: `w_sf_shape` is in `TRAINER_WEIGHT_KEYS` and
  # is pushed by `setattr` every iteration, so a frozen object captured at
  # construction would swallow the edit.
            "sf_shape": replace(self.sf_shape_params, w=float(self.w_sf_shape)),
        }

    @property
    def _eval_loss_kwargs(self) -> dict[str, Any]:
        """``_loss_kwargs`` with the policy-target RESHAPE pinned off.

        ⚑ THE RULER MUST NOT MOVE WITH THE ARM. `policy_target_temp` reshapes
        the target `policy_ce` is measured against, and `CE = H(target) +
        KL(target||model)`, so an UNCHANGED model reads a different `policy_ce`
        purely from the reshape. The direction is model-dependent -- flattening
        raises `H` but can lower `KL` by more, and it has been measured falling
        on a random-logit fixture -- so no magnitude is quoted here; the pin
        needs only that the number MOVES. Sharing `_loss_kwargs` between the
        training step and the holdout/EMA eval would therefore make every
        arm-vs-baseline CE comparison a comparison of two different rulers --
        the exact defect docs/experiment_ledger.md logs as "a ruler change must
        invalidate its records". Eval scores the model against the target the
        shards ACTUALLY carry, identically in every arm.

        Only the target-SHAPE knob is pinned. Loss WEIGHTS stay as configured,
        so that `total` keeps matching the trained objective and the per-term
        columns (`policy_ce`, `wdl_ce`, ...) stay comparable.

        ⚑⚑ THE REASON THAT USED TO BE GIVEN FOR IT WAS HALF FALSE, AND THE
        FALSE HALF COST A FROZEN BEST-MODEL RECORD. It read "they scale a term
        without redefining it", which is true of a weight moving 0.3 -> 0.6 and
        silently FALSE of a weight moving 0.0 -> anything: `compute_loss` adds
        these terms under an `if`, not by multiplying, so a zero weight means
        the term is NOT IN `total`. Flip one live and `total` gains a whole
        term -- and for a non-negative term (`sf_policy_floor` is a sum of
        `relu`; `sf_own_regret` is `sum p*r`) it steps strictly UP and can
        never come back, so `_update_best_model` compares the new objective
        against a record made under the old one and never promotes again.
        Nothing re-checked this sentence when such a weight was added, which is
        why the guarantee now lives in code: `eval_ruler_id_for` hashes the SET
        of non-zero weights (`eval_ruler.active_loss_terms`), so a membership
        flip moves the ruler id, bumps `holdout_generation` and HANDS THE
        RECORD OVER instead of freezing it. Weight MAGNITUDES are still
        excluded, deliberately -- see `active_loss_terms` for why hashing them
        would abolish the comparison rather than tighten it.

        ⚑⚑ THE FABRICATED-TAIL GATE IS PINNED OFF, and it is pinned by the
        redefines-vs-scales criterion above rather than by category. It LOOKS
        like a weight —
        `sf_own_regret * scale` — but it is applied PER ROW on a data-dependent
        predicate, so it changes WHICH rows the term is measured over. That
        REDEFINES the column instead of scaling it: an unchanged model reads a
        different `sf_own_regret`, measured 0.4174 -> 0.2112 on one identical
        model/batch, a 2x move from a training knob. Left unpinned, arming the arm
        would look like the eval loss improving with zero model change — the
        false-positive class this project is repeatedly burned by — and every
        arm-vs-baseline comparison of that column would compare two rulers.

        ⚑ This also closes the ID's blind spot at the root rather than by widening
        a digest closure. ⚑⚑ AND THE BLIND SPOT IS WIDER THAN AN EARLIER REVISION
        OF THIS PARAGRAPH CLAIMED. It said the id "moves when `compute_loss` is
        edited but is blind to `sf_regret_gate_scale`" -- an asymmetry that does
        not exist. `eval_ruler_id_for`'s own docstring below says recursion stops
        at this module's edge, so the closure is blind to `compute_loss`'s BODY
        too; VERIFIED BY EXECUTION (a dead statement inserted into `compute_loss`
        leaves the pins in `tests/test_holdout_ruler_identity.py` passing, one
        inserted into this property fails them). ⇒ the pin is MORE necessary than
        the false version argued, not less: nothing downstream of `_loss_kwargs`
        is watched at all, so the gate could otherwise move the eval number with
        the id sitting perfectly still. With it pinned off, no code below this
        line can affect the eval measurement, and there is nothing for the
        closure to have to see.
        """
        return {
            **self._loss_kwargs,
            "policy_target_temp": 1.0,
            "sf_own_regret_listed_mass_min": 0.0,
            "sf_own_regret_unlisted_scale": 1.0,
        }


    def objective_snapshot(self) -> ObjectiveSnapshot:
        """The whole objective as ONE immutable value, taken at a single instant.

        Everything the holdout measurement depends on that a live yaml edit can
        move: the kwargs the batches are scored with, and the two inputs the
        ruler identity is derived from. Taken together so a flip landing
        mid-iteration cannot split them across the three fields.
        """
        return ObjectiveSnapshot(
            loss_kwargs=dict(self._eval_loss_kwargs),
            loss_weights=self._ruler_loss_weights(),
            loss_shape=self._ruler_loss_shape(),
        )

    def _ruler_loss_shape(self) -> dict[str, float]:
        """Non-weight parameters that change WHAT AN ACTIVE TERM MEASURES.

        ⚑ READ OFF THE CONSUMER'S OWN OBJECT, not off `self` and not off the
        yaml. `sf_policy_floor` is resolved and validated once into a single
        `SfPolicyFloorParams`, and that object is what `compute_loss` uses; a
        re-derivation here would be a second source of truth for the same
        number, which is the "announce from the consumer's own parameter" trap
        this repo has already paid for.

        ⚑ ONLY FOR TERMS THAT ARE IN THE OBJECTIVE. At `w == 0.0` the floor
        contributes nothing to `total` (`compute_loss` adds it under an `if`),
        so its shape cannot move `test_loss` and hashing it would fire a
        best-model handover every time a DISABLED knob was retuned -- a false
        positive with no hazard behind it.

        `w` itself is deliberately absent: membership already covers it, and
        including the value here would reintroduce the magnitude hash that
        `active_loss_terms` argues against.

        ⚑ EVERY restart-required shape parameter of an ACTIVE term belongs here,
        and the set is not "the floor's". `sf_shape_temp_cp` is the SF-shape
        term's teacher temperature: it sets the entropy of `q_S`, so retuning it
        changes what `m_sf_shape` measures exactly as `tau` does for the floor.
        It ships as an uncalibrated placeholder that is expected to be tuned
        before the term is taken seriously, so "it will never change" is the
        opposite of true. Omitting it would let a re-tuned objective inherit the
        previous ruler id across a same-trial restart and compare its new
        `test_loss` against the old record -- the PR #277 failure this whole
        mechanism exists to prevent.
        """
        shape: dict[str, float] = {}
        floor = self._eval_loss_kwargs.get("sf_policy_floor")
        if floor is not None and float(getattr(floor, "w", 0.0)) != 0.0:
            for field in ("delta_cp", "tau", "tau_top1", "tau_played"):
                shape[f"sf_policy_floor_{field}"] = float(getattr(floor, field))
        sf_shape = self._eval_loss_kwargs.get("sf_shape")
        if sf_shape is not None and float(getattr(sf_shape, "w", 0.0)) != 0.0:
            shape["sf_shape_temp_cp"] = float(getattr(sf_shape, "temp_cp"))
        return shape

    def _ruler_loss_weights(self) -> dict[str, float]:
        """The loss weights the holdout ruler's identity is keyed on.

        ⚑ DERIVED FROM `TRAINER_WEIGHT_KEYS`, WHICH IS THE ONE SOURCE OF TRUTH
        FOR "WHICH ATTRIBUTE CAN A LIVE YAML EDIT MOVE". That tuple IS the
        per-iteration live-push list -- `_apply_lr_gamma_weights` walks it and
        does `setattr(trainer, key, float(config[key]))` -- so reading the same
        tuple back off `self` covers exactly the surface the hazard has, and a
        weight added there is covered by the ruler on the day it is added. A
        second, hand-copied list of weight names would have to be re-drawn at
        every addition, and this repo has already lost a ruler boundary twice
        to exactly that (see `eval_ruler.call_closure`).

        ⚑ AND IT MUST BE THE TRAINER'S ATTRIBUTES, NOT `_eval_loss_kwargs`'
        KEYS. `w_sf_policy_floor` -- the weight this defect was found on --
        does not appear in that dict under its own name at all: it is folded
        into the `sf_policy_floor` params object by `_loss_kwargs`. An
        intersection with the kwargs keys would therefore have silently omitted
        the one key that motivated the fix, while looking derived.
        """
        return {key: float(getattr(self, key)) for key in TRAINER_WEIGHT_KEYS}

    def _amp_context(self):
        # Pinned to bf16: training has no GradScaler, so an FP16 fallback
        # would silently underflow gradients on non-BF16 CUDA cards. The
        # ``inference_autocast`` helper would auto-fallback to FP16 there.
        return inference_autocast(device=self.device, enabled=self.use_amp, dtype="bf16")

  # ⚑⚑ FROZEN SOURCE — EDIT THE BODY AND YOU MOVE THE HOLDOUT RULER.
  # This method is inside `call_closure(Trainer._compute_metrics)`, so its
  # source digest is part of `v1:full_pass:...` / `v1:sampled:...`. Changing
  # a line here bumps `holdout_generation` and makes every running trial hand
  # over its best-model record. That is why the training loop's per-microbatch
  # sync was removed by ADDING `_DeviceLossSums` rather than by restructuring
  # this function: the eval path (once per iteration, `torch.no_grad`) still
  # calls it and its per-batch `.tolist()` is not on the hot loop.
    @staticmethod
    def _extract_loss_scalars(
        losses: dict[str, torch.Tensor], *,
        total_override: torch.Tensor | None = None,
        total_scale: float = 1.0,
    ) -> dict[str, float]:
        """Extract loss scalars from compute_loss output in one host transfer.

        ``total_override`` preserves gradient-accumulation reporting semantics:
        materialize the divided loss, then apply ``total_scale`` on the host.
        """
        keys = list(losses)
        if not keys:
            return {}
        stacked = torch.stack([
            (total_override if k == "total" and total_override is not None else losses[k]).detach()
            for k in keys
        ])
        values = stacked.tolist()
        return {
            ("loss" if key == "total" else key): (
                float(value) * total_scale if key == "total" else float(value)
            )
            for key, value in zip(keys, values, strict=True)
        }

    def _log_metrics(self, metrics: TrainMetrics, tag: str) -> None:
        """Log every SCALAR TrainMetrics field to TensorBoard under ``tag``.

        `eval_ruler` is an identity, not a measurement: it names the
        instrument the rest of these numbers came off. TensorBoard takes
        floats, and the loop used to assume every field was one, so the
        non-numeric field is skipped here rather than left to raise
        mid-evaluation. It reaches an operator through the checkpoint's
        trial_meta.json, `best.json` and the handover log line instead.
        """
        for field_name, value in dataclasses.asdict(metrics).items():
            if isinstance(value, str):
                continue
            self.writer.add_scalar(f"{tag}/{field_name}", float(value), self.step)

    @staticmethod
    def _build_metrics(
        sums: dict[str, float],
        acc_sums: dict[str, tuple[torch.Tensor, torch.Tensor]],
        n: float,
        **extras: Any,
    ) -> TrainMetrics:
        """Common tail of ``_compute_metrics`` and ``train_steps`` — averages
        loss sums by ``n`` and computes per-head accuracy ratios from
        (numerator, denominator) GPU-tensor pairs in ``acc_sums``. The
        tensors get materialized to CPU floats here in a single sync per
        head rather than per-microbatch.
        """
        def _acc(name: str) -> float:
            val = acc_sums.get(name)
            if val is None:
                return 0.0
            num, den = val
            den_f = float(den.item())
            if den_f <= 0:
                return 0.0
            return float(num.item()) / den_f

  # The denominator `_acc` divided by, published so a 0.0 accuracy can be told
  # apart from an absent one. Same accumulated tensor `_acc` reads, so this is
  # one extra sync per head, not an extra reduction.
        def _den(name: str) -> float:
            val = acc_sums.get(name)
            return 0.0 if val is None else float(val[1].item())

        return TrainMetrics(
            **_loss_sums_to_metric_kwargs(sums, n),  # dict[str,float] splat covers int fields (step counters) at runtime
            sf_move_acc=_acc("sf_move_acc"),
            sf_move_acc_top5=_acc("sf_move_acc_top5"),
            policy_own_acc_top1=_acc("policy_own_acc_top1"),
            policy_own_acc_top5=_acc("policy_own_acc_top5"),
            policy_own_acc_rows=_den("policy_own_acc_top1"),
            policy_future_acc_rows=_den("policy_future_acc_top1"),
            policy_future_acc_top1=_acc("policy_future_acc_top1"),
            policy_future_acc_top5=_acc("policy_future_acc_top5"),
            **extras,
        )

    def exact_objective_mask_counter(
        self, arrays: Mapping[str, Any],
    ) -> Mapping[str, float]:
        """Count corpus-wide optimizer-mask weights for an exact epoch.

        The sampler calls this first on lazy zarr arrays and again on each
        eagerly decoded shard. Work is row-chunked and normally reads only the
        scalar flags plus the three-value SF WDL field when its fractional mask
        is configured; input planes are never decoded. Dense policy targets are
        also read when a legacy best-move fallback candidate lacks the modern
        dense-target mask.

        Optional TV and sparse-policy masks reuse the same target transforms as
        ``compute_loss``. Their chunks are deliberately small so exactness does
        not turn preflight into a second eager replay-buffer load.
        """
        x = arrays.get("x")
        if x is None or getattr(x, "shape", None) is None:
            raise ValueError("exact objective census requires the shard x shape")
        rows = int(x.shape[0])
        totals = dict.fromkeys(EXACT_OBJECTIVE_NAMES, 0.0)
        dynamic_wide_mask = (
            float(self.soft_policy_min_tv) > 0.0
            or bool(self.sf_policy_sparse_ce)
            or (
                "sf_policy_target" in arrays
                and "has_sf_move" in arrays
            )
        )
        chunk_rows = 512 if dynamic_wide_mask else 65_536
        model = getattr(self.model, "_orig_mod", self.model)
        model_policy_width = int(getattr(model, "policy_size", POLICY_SIZE))

        def _slice(
            name: str, start: int, stop: int, *, default: float = 0.0,
        ) -> torch.Tensor:
            value = arrays.get(name)
            if value is None:
                return torch.full((stop - start,), default, dtype=torch.float32)
            return torch.as_tensor(
                np.asarray(value[start:stop]), dtype=torch.float32,
            ).reshape(-1)

        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            net = _slice("is_network_turn", start, stop, default=1.0)
            has_policy = _slice("has_policy", start, stop, default=1.0)
            has_soft = _slice("has_policy_soft", start, stop)
            has_future = _slice("has_future", start, stop)
            has_sf_p0 = _slice("has_sf_p0", start, stop)
            has_sf_p0_regret = _slice("has_sf_p0_regret", start, stop)
            has_sf_policy = _slice("has_sf_policy", start, stop)
            has_sf_move = _slice("has_sf_move", start, stop)
            dense_fallback_candidates = (
                (has_sf_policy <= 0.0) & (has_sf_move > 0.0)
            )
            if (
                bool(dense_fallback_candidates.any())
                and "sf_policy_target" in arrays
            ):
                dense_target = torch.as_tensor(
                    np.asarray(arrays["sf_policy_target"][start:stop]),
                    dtype=torch.float32,
                )
                dense_target_present = (
                    dense_target.sum(dim=-1) > 0.0
                ).to(torch.float32)
                has_sf_policy = torch.maximum(
                    has_sf_policy,
                    has_sf_move * dense_target_present,
                )
            has_cat = _slice("has_categorical", start, stop)
            has_vol = _slice("has_volatility", start, stop)
            has_sf_vol = _slice("has_sf_volatility", start, stop)
            has_moves_left = _slice("has_moves_left", start, stop)
            has_sf_wdl = _slice("has_sf_wdl", start, stop)

            if (
                float(self.soft_policy_min_tv) > 0.0
                and "policy_soft_target" in arrays
            ):
                hard_target = align_policy_target(
                    torch.as_tensor(
                        np.asarray(arrays["policy_target"][start:stop]),
                        dtype=torch.float32,
                    ),
                    model_policy_width,
                )
                soft_target = align_policy_target(
                    torch.as_tensor(
                        np.asarray(arrays["policy_soft_target"][start:stop]),
                        dtype=torch.float32,
                    ),
                    model_policy_width,
                )
                shaped_hard = retemper_main_policy_target(
                    hard_target, temp=float(self.policy_target_temp),
                )
                tv = 0.5 * (shaped_hard - soft_target).abs().sum(dim=-1)
                has_soft = has_soft * (
                    tv >= float(self.soft_policy_min_tv)
                ).to(has_soft.dtype)

            if bool(self.rebuild_sf_targets):
                # Same unconditional cross-ply invalidation as
                # rebuild_sf_targets_in_arrays.
                has_sf_p0 = torch.zeros_like(has_sf_p0)
                has_sf_vol = torch.zeros_like(has_sf_vol)

            conf_power = max(0.0, float(self.sf_wdl_conf_power))
            draw_scale = max(0.0, float(self.sf_wdl_draw_scale))
            sf_wdl_raw = (
                arrays.get("sf_wdl")
                if conf_power > 0.0 or draw_scale != 1.0
                else None
            )
            sf_wdl = None
            if sf_wdl_raw is not None:
                sf_wdl_array = np.array(
                    sf_wdl_raw[start:stop], copy=bool(self.rebuild_sf_targets),
                )
                if (
                    bool(self.rebuild_sf_targets)
                    and "has_sf_label_meta" in arrays
                    and "sf_label_meta" in arrays
                ):
                    has_meta = np.asarray(
                        arrays["has_sf_label_meta"][start:stop], dtype=bool,
                    )
                    if bool(has_meta.any()):
                        rebuilt_wdl, ok_wdl = rebuild_sf_wdl_batch(
                            np.asarray(
                                arrays["sf_label_meta"][start:stop],
                            )[has_meta],
                            self.sf_target_params,
                        )
                        write = np.flatnonzero(has_meta)[ok_wdl]
                        sf_wdl_array[write] = rebuilt_wdl[ok_wdl]
                sf_wdl = torch.as_tensor(sf_wdl_array, dtype=torch.float32)
            wdl_target = (
                _slice("wdl_target", start, stop)
                if draw_scale != 1.0 else torch.zeros_like(net)
            )
            sf_eval_mask = _compute_sf_wdl_mask(
                net_mask=net,
                has_sf_wdl=has_sf_wdl,
                sf_wdl_probs=_normalize_sf_wdl_probs(
                    sf_wdl, temperature=float(self.sf_wdl_temperature),
                ),
                wdl_target=wdl_target,
                conf_power=conf_power,
                draw_scale=draw_scale,
            )
            if (
                bool(self.sf_policy_sparse_ce)
                and bool(getattr(model, "enable_policy_sf_head", True))
            ):
                sparse_keys = (
                    "sf_multipv_raw",
                    "has_sf_multipv_raw",
                    "sf_legal_mask",
                    "has_sf_legal_mask",
                    "sf_move_index",
                    "has_sf_move",
                )
                sparse_batch = {
                    name: torch.as_tensor(np.asarray(arrays[name][start:stop]))
                    for name in sparse_keys
                    if name in arrays
                }
                legal = sparse_batch.get("sf_legal_mask")
                if legal is not None:
                    sparse_available = sparse_sf_policy_availability(
                        sparse_batch,
                        params=self.sf_target_params,
                        legal_aligned=align_policy_mask(
                            legal, model_policy_width,
                        ),
                        dst_width=model_policy_width,
                    )
                    has_sf_policy = torch.maximum(
                        has_sf_policy, sparse_available.to(torch.float32),
                    )
            no_rows = torch.zeros_like(net)
            sf_p0_mask = (
                net * has_sf_p0
                if "sf_p0_policy_target" in arrays else no_rows
            )
            sf_p0_regret_mask = (
                net * has_sf_p0_regret
                if "sf_p0_regret" in arrays else no_rows
            )
            masks = {
                "policy": net * has_policy,
                "soft_policy": net * has_soft,
                "future_policy": net * has_future,
                "sf_own": sf_p0_mask,
                "sf_own_regret": sf_p0_regret_mask,
                "wdl": net,
                "sf_move": net * has_sf_policy,
                "sf_eval": sf_eval_mask,
                "categorical": net * has_cat,
                "volatility": net * has_vol,
                "sf_volatility": net * has_sf_vol,
                "moves_left": net * has_moves_left,
                "sf_policy_floor": sf_p0_regret_mask,
                "sf_shape": sf_p0_regret_mask,
            }
            if tuple(masks) != EXACT_OBJECTIVE_NAMES:
                raise AssertionError("objective census names drifted from loss terms")
            for name, mask in masks.items():
                totals[name] += float(mask.to(torch.float64).sum().item())
        return totals

    def _prepare_host_arrays(
        self,
        arrs: dict[str, np.ndarray],
        *,
        rng: np.random.Generator,
        mirror_prob: float,
        rebuild_sf_targets: bool = False,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> dict[str, np.ndarray]:
        """Target rebuilds, payload pruning, history selection and mirroring.

        Everything the host-side batch pipeline does AFTER the rows have been
        chosen. Shared by the sampling path and the deterministic full-pass
        path so the two cannot drift into scoring differently-shaped batches.
        Every step here is a pure function of ``arrs`` except the mirror, which
        is a no-op at ``mirror_prob <= 0`` and does not touch ``rng`` there.

        ``rebuild_sf_targets`` gates the SF target rebuild and DEFAULTS OFF —
        fail-closed. Only ``_sample_batch_host``, the training path, opts in
        with True (and even then nothing rebuilds unless
        ``self.rebuild_sf_targets`` is on). The default used to be True with
        the ruler protected by a per-callsite ``False`` pin, which made every
        FUTURE producer a hazard: a new caller that took no position would
        silently rebuild — i.e. retarget its measurement whenever the flag
        was on. Defaulting False inverts that: forgetting the kwarg can only
        under-apply a training experiment (visible as ``sf_rebuild_*_frac``
        staying 0), never move a ruler
        (test_prepare_host_arrays_defaults_to_stored_targets).

        ``coverage`` is the sink the rebuild's row counts land in, defaulting
        to the trainer-wide one that the TRAINING metrics drain. It has to be
        selectable per measurement, not per thread: an eval reaches this method
        on its own thread AND on a prefetch thread it owns, while training is
        doing the same, and `_compute_metrics` drains at the end. Sharing one
        sink would let the async holdout eval — which in production runs
        concurrently with the next iteration's training (`async_eval.py`, and
        `distributed_async_test_eval: true`) — drain counts the training path
        produced, reporting them on the `eval` row and under-reporting the
        `train` row by an unknowable amount. That would break both things the
        metric exists for: the training row's proof-of-effect, and the rule
        that a non-zero value on the ruler's row means the RULER rebuilt.
        """
        sink = coverage if coverage is not None else self._sf_rebuild_coverage
        if rebuild_sf_targets and self.rebuild_sf_targets:
            arrs, rebuilt_coverage = rebuild_sf_targets_in_arrays(
                arrs, params=self.sf_target_params,
            )
            sink.add(rebuilt_coverage)
        if self.rebuild_categorical_target:
            arrs = rebuild_categorical_target_in_arrays(
                arrs, params=self.categorical_target_params,
            )
  # The VALUE-half desync check, derived HERE because its two inputs
  # (`sf_multipv_raw`, `sf_label_meta`) never reach the GPU: the first is
  # pruned three lines below in production and the second is not in the collate
  # spec at all. Deriving it before the prune turns 960 B/row + 24 B/row of raw
  # blocks into two (B,) float32 vectors — 4 KB at batch_size 512, 0.03 % of
  # the `x` tensor — so the check rides the same always-on channel as
  # `sf_labelled_no_multipv_frac` instead of being gated behind
  # `sf_policy_sparse_ce`, which defaults False and is in no config file. That
  # gating is exactly how `sf_rebuild_policy_frac` came to read 0.0 through
  # three desync episodes; see `replay/shard.py::sf_eval_pv_orphan_flags`.
  #
  # Placed before the mirror as well as before the prune: mirroring permutes
  # move indices, and the (cp, mate) columns this compares are mirror-invariant,
  # so the two orders agree — but only this one is also independent of the
  # mirror ever learning to touch a score column.
        orphaned, checked = sf_eval_pv_orphan_flags(arrs)
        arrs[SF_EVAL_PV_ORPHAN_FIELD] = orphaned
        arrs[SF_EVAL_PV_CHECKED_FIELD] = checked
        if not self.sf_policy_sparse_ce:
            # Keep the H2D payload small: the (B, 40, 4) int32 candidate block
            # only rides to the GPU when the sparse loss consumes it. (Dropped
            # AFTER the rebuild hook, which also reads it.)
            #
            # Its `has_` flag is NOT dropped with it, and that is deliberate.
            # It is a (B,) float32 vector — 2 KB at batch_size 512, 0.017 % of
            # the `x` tensor alone (512x175x8x8 float16 = 11.5 MB), and the
            # smallest payload any batch field has — and it is the whole input to
            # `sf_labelled_no_multipv_frac`, the always-on desync detector.
            # Pruning it here would gate that column behind
            # `sf_policy_sparse_ce`, which defaults False and is in no config
            # file: the column would read 0.0 in production, which is also what
            # a healthy window reads. That is precisely the defect
            # `sf_rebuild_policy_frac` already has and the reason a 25-day
            # desync went unseen in-loop. `sparse_sf_policy_ce` tolerates the
            # flag arriving without its block (it needs `sf_multipv_raw` too
            # and returns an all-zero eligibility mask when any input is
            # missing), so the loss path is unchanged either way.
            arrs.pop("sf_multipv_raw", None)
        arrs = select_input_history_arrays(
            arrs,
            input_history_encoding=self._input_history_encoding,
        )
        return maybe_mirror_batch_arrays(
            arrs,
            rng=rng,
            prob=mirror_prob,
            input_history_encoding=self._input_history_encoding,
        )

    def _sample_batch_host(
        self,
        buf: ReplayBuffer,
        *,
        batch_size: int,
        mirror_prob: float,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> dict[str, np.ndarray] | list:
        if hasattr(buf, "sample_batch_arrays"):
            return self._prepare_host_arrays(
                buf.sample_batch_arrays(batch_size),
                rng=buf.rng,
                mirror_prob=mirror_prob,
  # The one explicit opt-in: sampled batches are the TRAINING
  # distribution, the thing the rebuild exists to retarget.
                rebuild_sf_targets=True,
                coverage=coverage,
            )

        samples = buf.sample_batch(batch_size)
        samples = select_input_history_samples(
            samples,
            input_history_encoding=self._input_history_encoding,
        )
        return maybe_mirror_samples(
            samples,
            rng=buf.rng,
            prob=mirror_prob,
            input_history_encoding=self._input_history_encoding,
        )

    def _host_batch_to_tensors(self, batch: dict[str, np.ndarray] | list) -> dict[str, torch.Tensor]:
        if isinstance(batch, dict):
            return collate_arrays(batch, device=self.device)
        return collate(batch, device=self.device)

    def _timed_host_batch_to_tensors(
        self, batch: dict[str, np.ndarray] | list,
        timing: _BatchPrefetchSplitTiming,
    ) -> dict[str, torch.Tensor]:
        started = time.perf_counter()
        try:
            return self._host_batch_to_tensors(batch)
        finally:
            timing.tensor_issue_s += time.perf_counter() - started
            timing.tensor_calls += 1

    def _iter_prefetched_batches(
        self,
        buf: ReplayBuffer,
        *,
        batch_size: int,
        mirror_prob: float,
        count: int,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        n = int(count)
        if n <= 0:
            return
        if not self._prefetch_batches or n == 1:
            for _ in range(n):
                host_batch = self._sample_batch_host(
                    buf, batch_size=batch_size, mirror_prob=mirror_prob, coverage=coverage,
                )
                yield self._host_batch_to_tensors(host_batch)
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                self._sample_batch_host,
                buf,
                batch_size=batch_size,
                mirror_prob=mirror_prob,
                coverage=coverage,
            )
            for idx in range(n):
                host_batch = future.result()
                if idx + 1 < n:
                    future = pool.submit(
                        self._sample_batch_host,
                        buf,
                        batch_size=batch_size,
                        mirror_prob=mirror_prob,
                        coverage=coverage,
                    )
                yield self._host_batch_to_tensors(host_batch)

    def _iter_timed_prefetched_training_batches(
        self,
        buf: ReplayBuffer,
        *,
        batch_size: int,
        mirror_prob: float,
        count: int,
        timing: _BatchPrefetchSplitTiming,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Training-only measured twin; leave the eval ruler's sampler untouched."""
        n = int(count)
        if n <= 0:
            return
        if not self._prefetch_batches or n == 1:
            for _ in range(n):
                started = time.perf_counter()
                try:
                    host_batch = self._sample_batch_host(
                        buf, batch_size=batch_size, mirror_prob=mirror_prob,
                        coverage=coverage,
                    )
                finally:
                    timing.host_sample_s += time.perf_counter() - started
                    timing.host_sample_calls += 1
                yield self._timed_host_batch_to_tensors(host_batch, timing)
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                self._sample_batch_host,
                buf,
                batch_size=batch_size,
                mirror_prob=mirror_prob,
                coverage=coverage,
            )
            for idx in range(n):
                started = time.perf_counter()
                try:
                    host_batch = future.result()
                finally:
                    timing.future_wait_s += time.perf_counter() - started
                    timing.future_calls += 1
                if idx + 1 < n:
                    future = pool.submit(
                        self._sample_batch_host,
                        buf,
                        batch_size=batch_size,
                        mirror_prob=mirror_prob,
                        coverage=coverage,
                    )
                yield self._timed_host_batch_to_tensors(host_batch, timing)

    def _iter_training_batches(
        self,
        buf: ReplayBuffer,
        *,
        batch_size: int,
        mirror_prob: float,
        count: int,
        coverage: _SfRebuildCoverageAccumulator | None = None,
        split_timing: _BatchPrefetchSplitTiming | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Training batches, serialized when exact replay owns a hard cap."""
        if not (bool(getattr(buf, "exact_without_replacement", False))
                or bool(getattr(buf, "stored_row_quota", False))):
            if split_timing is not None:
                yield from self._iter_timed_prefetched_training_batches(
                    buf, batch_size=batch_size, mirror_prob=mirror_prob,
                    count=count, coverage=coverage, timing=split_timing,
                )
                return
            if coverage is None:
                yield from self._iter_prefetched_batches(
                    buf,
                    batch_size=batch_size,
                    mirror_prob=mirror_prob,
                    count=count,
                )
            else:
                yield from self._iter_prefetched_batches(
                    buf,
                    batch_size=batch_size,
                    mirror_prob=mirror_prob,
                    count=count,
                    coverage=coverage,
                )
            return

        if bool(getattr(buf, "host_batch_overlap", False)):
            source = self._iter_exact_overlapped_batches(
                buf, batch_size=batch_size, mirror_prob=mirror_prob,
                count=count, coverage=coverage, split_timing=split_timing,
            )
            yield from _guard_exact_host_overlap(source, buf, count)
            return

        # The exact planner prices one materialized host batch at a time.  The
        # ordinary prefetch path retains batch N while assembling N+1, so exact
        # training deliberately gives up that overlap to keep the cap hard.
        for _ in range(max(0, int(count))):
            if split_timing is None:
                host_batch = self._sample_batch_host(
                    buf,
                    batch_size=batch_size,
                    mirror_prob=mirror_prob,
                    coverage=coverage,
                )
            else:
                started = time.perf_counter()
                try:
                    host_batch = self._sample_batch_host(
                        buf,
                        batch_size=batch_size,
                        mirror_prob=mirror_prob,
                        coverage=coverage,
                    )
                finally:
                    split_timing.host_sample_s += time.perf_counter() - started
                    split_timing.host_sample_calls += 1
            if split_timing is None:
                device_batch = self._host_batch_to_tensors(host_batch)
            else:
                device_batch = self._timed_host_batch_to_tensors(
                    host_batch, split_timing,
                )
            del host_batch
            try:
                yield device_batch
            finally:
                # Release the final CPU tensor alias before returning borrowed
                # host-byte credit. Optimizer success is acknowledged separately;
                # faults must retain taint and cannot produce a clean checkpoint.
                del device_batch
                if bool(getattr(buf, "borrowed_row_batches", False)):
                    release_completed = getattr(buf, "release_completed_batch")
                    release_completed()

    def _iter_exact_overlapped_batches(
        self, buf: ReplayBuffer, *, batch_size: int, mirror_prob: float,
        count: int, coverage: _SfRebuildCoverageAccumulator | None = None,
        split_timing: _BatchPrefetchSplitTiming | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """One host future; CUDA and transfer lifetime stay on the caller."""
        n = max(0, int(count))
        if not n:
            return
        reserve = int(getattr(getattr(buf, "plan", None), "host_overlap_reserve_bytes", 0))
        if reserve <= 0:
            raise RuntimeError("exact host overlap lacks a planned reservation")
        transfer: torch.cuda.Event | None = None

        def prepare() -> dict[str, np.ndarray] | list:
            batch = self._sample_batch_host(
                buf, batch_size=batch_size, mirror_prob=mirror_prob,
                coverage=coverage,
            )
            # Every collated source appears at most once and the widest
            # output dtype is int64. Bound prepared storage plus either CPU
            # aliases/conversions or the pinned CUDA generation by 8 bytes per
            # prepared element, including derived fields. Ignored metadata is
            # deliberately overcharged. Check before conversion or overlap.
            if not isinstance(batch, dict):
                raise RuntimeError("exact host overlap requires array replay")
            retained_bound = sum(
                np.asarray(v).nbytes + 8 * np.asarray(v).size
                for v in batch.values()
            )
            if retained_bound > reserve:
                raise RuntimeError("prepared host batch exceeds overlap reservation")
            return batch

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="exact-host") as pool:
            future = pool.submit(prepare)
            try:
                for index in range(n):
                    future_started = (
                        time.perf_counter() if split_timing is not None else 0.0
                    )
                    host_batch = future.result()
                    future_elapsed = (
                        time.perf_counter() - future_started
                        if split_timing is not None else 0.0
                    )
                    # Nonblocking copies can outlive collate's local pinned
                    # tensors. Retire that generation before pinning another;
                    # this waits for H2D, not all subsequent model computation.
                    if transfer is not None:
                        transfer.synchronize()  # pyright: ignore[reportUnreachable]  # Retained across generator yields.
                        transfer = None
                    if split_timing is not None:
                        split_timing.future_wait_s += future_elapsed
                        split_timing.future_calls += 1
                    if str(self.device).startswith("cuda"):
                        transfer = torch.cuda.Event()
                    try:
                        if split_timing is None:
                            device_batch = self._host_batch_to_tensors(host_batch)
                        else:
                            device_batch = self._timed_host_batch_to_tensors(
                                host_batch, split_timing,
                            )
                    finally:
                        # Collation may enqueue only some fields before raising.
                        # Record their lifetime too, without replacing the
                        # primary failure if the CUDA context is unusable.
                        primary_error = sys.exc_info()[1]
                        if transfer is not None:
                            try:
                                transfer.record(torch.cuda.current_stream(self.device))
                            except Exception:
                                transfer = None
                                if primary_error is None or isinstance(primary_error, GeneratorExit):
                                    raise
                                logging.getLogger(__name__).warning(
                                    "failed to record partial H2D lifetime during collation failure",
                                    exc_info=True,
                                )
                    del host_batch
                    if index + 1 < n:
                        future = pool.submit(prepare)
                    yield device_batch
                    del device_batch
            finally:
                future.cancel()
                # Executor exit joins an already-running producer before any
                # window census, checkpoint or buffer close. No daemon/queue
                # survives close; failed exact training never retries rows.
                if transfer is not None:
                    primary_error = sys.exc_info()[1]
                    try:
                        transfer.synchronize()
                    except Exception:
                        if primary_error is None or isinstance(primary_error, GeneratorExit):
                            raise
                        logging.getLogger(__name__).warning(
                            "failed to retire H2D lifetime while preserving primary failure",
                            exc_info=True,
                        )

    def _full_pass_host_batch(
        self, buf: ReplayBuffer, *, start: int, stop: int,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> dict[str, np.ndarray]:
        """One deterministic chunk of rows, host-side, ready to collate.

        ``mirror_prob=0.0``: mirroring is a random augmentation, and a ruler
        that flips a random half of its positions is not a fixed ruler. The
        eval path already passed 0.0 here; it is pinned rather than plumbed so
        the full pass cannot acquire an rng dependency by configuration.

        ``rebuild_sf_targets=False`` is also the DEFAULT (fail-closed since
        the PR #283 review follow-up), but stays pinned explicitly here for
        the same reason: the ruler must not depend on a default that a
        refactor could flip back. With the rebuild on, this path would (a) score the
        model against REBUILT `sf_policy_target` / `sf_wdl` and (b) drop
        `w_sf_own` and `w_sf_volatility` from `total`, because the rebuild
        masks the two cross-ply targets it cannot move. Both change what
        `test_loss` MEANS with no `holdout_generation` bump, and the second
        moves it DOWN — a definitional fall that reads as improvement and that
        `_update_best_model` would happily promote across (the G16 / PR #277
        shape, docs/rl_loop_audit.md).

        A ruler that re-parameterises itself with the training target also
        cannot measure that target's effect: the bump would fire exactly when
        the experiment starts, so the holdout could never read it. Pinning
        keeps the pre-flip and post-flip numbers on one instrument. The cost —
        the SF-derived legs then score against capture-time targets while
        training uses rebuilt ones — is stated in
        docs/target_rebuildability.md; those legs are contaminated FOR THE
        DURATION and the experiment's yardstick must be an external one.

        ``coverage`` is still forwarded even though the pin above means nothing
        can ever be added to it here. That is deliberate: it is what keeps
        "``sf_rebuild_*`` non-zero on the `eval` row ⇒ the ruler rebuilt" a
        statement that can actually FAIL. If a later edit removes the pin, the
        counts land on the eval's OWN sink and the alarm fires on the eval row;
        wired to the trainer-wide sink instead, the same edit would have shown
        up as training-row counts going missing, which reads as nothing at all.
        """
        return self._prepare_host_arrays(
            buf.rows_slice_arrays(start, stop), rng=buf.rng, mirror_prob=0.0,
            rebuild_sf_targets=False, coverage=coverage,
        )

    def _iter_full_pass_batches(
        self, buf: ReplayBuffer, *, batch_size: int,
        coverage: _SfRebuildCoverageAccumulator | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Every row of ``buf`` exactly once, oldest first, in fixed order.

        Deliberately does NOT go through ``buf.sample_batch_arrays`` -- that
        method draws with replacement, WDL-rebalances and priority-weights, and
        those are precisely the three things a frozen ruler must not do
        (docs/rl_loop_audit.md G14).

        The final batch is ragged unless the row count divides evenly; the
        consumer weights by ``x.shape[0]``. Under ``torch.compile`` that second
        shape costs one extra graph on the first pass and is cached after.

        The bounds are computed once, up front. On the async holdout path this
        generator runs while the next iteration ingests, so a buffer that is
        still GROWING can shift underneath it -- the same exposure the sampler
        had, and inert in production because a frozen holdout takes no new rows
        (`_ingest_train_arrays` skips it). ``rows_slice_arrays`` clamps, so the
        worst case is a short last batch rather than an IndexError.
        """
        bs = int(batch_size)
        if len(buf) <= 0 or bs <= 0:
            return
        if not hasattr(buf, "batch_row_bounds"):
  # Loud rather than a silent fall back to sampling: a ruler that quietly
  # stops being a full pass is the failure this method exists to remove.
            raise TypeError(
                f"{type(buf).__name__} cannot be read in a fixed row order "
                "(no batch_row_bounds); a full-pass eval needs one that can",
            )
        bounds = buf.batch_row_bounds(bs)

        if not self._prefetch_batches or len(bounds) == 1:
            for start, stop in bounds:
                yield self._host_batch_to_tensors(
                    self._full_pass_host_batch(buf, start=start, stop=stop, coverage=coverage),
                )
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                self._full_pass_host_batch,
                buf, start=bounds[0][0], stop=bounds[0][1], coverage=coverage,
            )
            for idx in range(len(bounds)):
                host_batch = future.result()
                if idx + 1 < len(bounds):
                    nxt = bounds[idx + 1]
                    future = pool.submit(
                        self._full_pass_host_batch,
                        buf, start=nxt[0], stop=nxt[1], coverage=coverage,
                    )
                yield self._host_batch_to_tensors(host_batch)

    @classmethod
    def eval_ruler_id_for(
        cls, *, batch_size: int, steps: int, mirror_prob: float, full_pass: bool,
        loss_weights: Mapping[str, float],
        loss_shape: Mapping[str, float] | None = None,
    ) -> str:
        """Identity of the measurement `_compute_metrics` performs.

        A CLASSMETHOD, and that is load-bearing rather than tidiness: the id
        depends on nothing but code and its arguments, so an operator's
        deploy check (and every test here) can ask for it without building a
        Trainer, a model or a device. The earlier instance form forced callers
        to assemble a stand-in object whose attributes had to be kept in step
        with the covered set BY HAND -- the same class of hand-maintained list
        this method exists to stop relying on. `type(self)` at the call site
        keeps a subclass that overrides part of the measurement fingerprinted
        as itself.

        **Covered: derived, not listed.** ``call_closure`` walks the call
        graph from `_compute_metrics` and returns every frame defined in this
        module that the taken branch can reach -- 19 for the full pass, from row
        selection through host-array prep, target rebuilds, history selection
        and tensor collation to the metric-assembly tail
        (`_extract_loss_scalars`, `_build_metrics`,
        `_loss_sums_to_metric_kwargs`) where the pooling denominator is
        actually APPLIED. Two hand-written lists were wrong here before: the
        first let a pooling change through, the second let `test_loss` be
        DOUBLED with every test in the suite green. A list is a claim about
        the call graph; this reads the call graph.

        **NOT covered -- the module edge, and it is real.** Recursion stops at
        anything defined outside this module: `compute_loss`'s body, the
        encoders, torch/numpy. Module-level CONSTANTS are not hashed either
        (`_RAW_SUM_LOSS_KEYS` decides which loss keys are row-summed at all),
        because the ones on this path include `_TRAIN_METRICS_FIELDS`, derived
        from the `TrainMetrics` dataclass -- hashing it would bump the ruler
        every time an unrelated diagnostic FIELD is added, which provably
        cannot change `loss`.

        **Loss weights: MEMBERSHIP covered, MAGNITUDE not.** `_loss_kwargs` is
        on the call graph but only its SOURCE is hashed, so until 2026-08-17 a
        weight could switch a term on live and the id sat still -- see
        `_eval_loss_kwargs` for what that cost. `loss_weights` closes it: the
        SET of non-zero names (`eval_ruler.active_loss_terms`) is in the
        descriptor. The VALUES stay out, for the reason docs/rl_loop_audit.md
        L15 gives -- the PID recomputes `sf_wdl_frac` every iteration, so a
        value hash could not tell a 0.006 controller excursion from a 0.10
        config step, and would move the id on every iteration of a production
        run. Named in the ledger's not-covered list, like the rest.

        Two arguments are PINNED in the full-pass branch rather than passed
        through, because neither reaches that measurement: ``steps`` is a
        sampled-batch budget the pass ignores, and ``_full_pass_host_batch``
        hard-codes ``mirror_prob=0.0`` so a fixed ruler cannot flip a random
        half of its positions. A knob that cannot move the number must not be
        able to move its identity, or the handover fires on nothing.
        """
        measured_by = call_closure(
            cls._compute_metrics, owner=cls,
  # Prune the branch not taken, so the sampled path cannot move the
  # full-pass ruler (and vice versa). This is the only name the closure
  # is told about, and it is the one the `mode` field already declares.
            skip=(
                (cls._iter_prefetched_batches,) if full_pass
                else (cls._iter_full_pass_batches,)
            ),
        )
        if full_pass:
            return eval_ruler_id(
                mode="full_pass", batch_size=int(batch_size), steps=0,
                mirror_prob=0.0, measured_by=measured_by,
                loss_weights=loss_weights, loss_shape=loss_shape,
            )
        return eval_ruler_id(
            mode="sampled", batch_size=int(batch_size), steps=int(steps),
            mirror_prob=float(mirror_prob), measured_by=measured_by,
            loss_weights=loss_weights, loss_shape=loss_shape,
        )

    def reset_optimizer_reference_weights(self) -> None:
        """Refresh optimizer reference weights after model-only loads."""
        reset_anchors = getattr(self.opt, "reset_anchors", None)
        if callable(reset_anchors):
            reset_anchors()

    def _base_lrs(self) -> list[float]:
        base_lrs = list(getattr(self._scheduler, "base_lrs", []))
        if base_lrs:
            return [float(v) for v in base_lrs]
        return [float(pg.get("lr", self._peak_lr)) for pg in self.opt.param_groups]

    def _reference_lr_from_bases(self, base_lrs: list[float] | None = None) -> float:
        vals = [float(v) for v in (base_lrs if base_lrs is not None else self._base_lrs()) if float(v) > 0.0]
        if vals:
            return min(vals)
        return max(float(self._peak_lr), 1e-12)

    def _warmup_start_lr_for(self, base_lr: float) -> float:
        peak = max(float(self._peak_lr), 1e-12)
        return float(self._warmup_lr_start) * float(base_lr) / peak

    def _set_initial_lrs(self) -> None:
        if self._warmup_steps <= 0:
            return
        for pg, base_lr in zip(self.opt.param_groups, self._base_lrs(), strict=True):
            pg["lr"] = self._warmup_start_lr_for(float(base_lr))

    def _uses_train_window_release_cycle(self) -> bool:
        return (
            self._lr_schedule in ("sqrt_release", "wsd_sqrt", "wsd_sqrt_release")
            and self._lr_release_cycle_steps <= 0
            and self.step >= self._warmup_steps
        )

    def _set_train_window_release_lr(self, *, local_step: int, cycle_steps: int) -> None:
        scheduler: Any = self._scheduler
        scheduler.step_window(int(local_step), cycle_steps=max(1, int(cycle_steps)))

    def set_lr_release_config(
        self,
        *,
        cycle_steps: Any | None = None,
        release_start_frac: Any | None = None,
        min_scale: Any | None = None,
        release_shape: Any | None = None,
    ) -> None:
        """Live-update WSD release knobs without rebuilding optimizer state.

        Switching scheduler families still requires a trainer restart; this only
        mutates the release scheduler that is already active.
        """
        if not isinstance(self._scheduler, _SqrtReleaseLRScheduler):
            return
        if cycle_steps is not None:
            self._lr_release_cycle_steps = int(cycle_steps)
            self._scheduler.cycle_steps = int(cycle_steps)
        if release_start_frac is not None:
            self._scheduler.release_start_frac = min(1.0, max(0.0, float(release_start_frac)))
        if min_scale is not None:
            self._scheduler.min_scale = min(1.0, max(0.0, float(min_scale)))
        if release_shape is not None:
            shape = str(release_shape).lower()
            if shape not in ("sqrt", "cosine"):
                raise ValueError(f"Unsupported lr_release_shape {release_shape!r}; expected sqrt or cosine")
            self._scheduler.release_shape = shape

    def _update_lr(self) -> None:
        """Apply linear warmup, then hand off to the post-warmup scheduler."""
        if self.step < self._warmup_steps:
  # Called after optimizer.step(); set the LR for the *next* training step.
            next_frac = min(1.0, float(self.step + 1) / max(1, self._warmup_steps))
            for pg, base_lr in zip(self.opt.param_groups, self._base_lrs(), strict=True):
                start_lr = self._warmup_start_lr_for(float(base_lr))
                pg["lr"] = start_lr + (float(base_lr) - start_lr) * next_frac
        else:
            self._scheduler.step(self.step - self._warmup_steps)

    def _resolve_old_bases(self, n_groups: int) -> list[float]:
        """Per-group base LRs to scale from. Falls back to ``self._peak_lr`` if
        the scheduler hasn't recorded any, and pads/truncates to ``n_groups``."""
        old = (
            [float(v) for v in self._scheduler.base_lrs]
            if hasattr(self._scheduler, "base_lrs") else []
        )
        if not old:
            old = [float(self._peak_lr)] * n_groups
        if len(old) < n_groups:
            old.extend([old[-1]] * (n_groups - len(old)))
        return old[:n_groups]

    def _rescale_active_lr_for_group(
        self,
        pg: dict,
        *,
        old_base: float,
        new_base: float,
        scheduler_last_lr_for_group: float | None,
    ) -> None:
        """Rebase one optimizer group's active ``lr``. Cold-start cases (old_base==0)
        recreate the warmup-phase LR from ``self.step`` and ``self._warmup_steps``."""
        if old_base > 0.0:
            pg["lr"] = float(pg.get("lr", 0.0)) * (new_base / old_base)
            return
        if self.step < self._warmup_steps:
            frac = self.step / max(1, self._warmup_steps)
            warm_start = self._warmup_start_lr_for(new_base)
            pg["lr"] = warm_start + (new_base - warm_start) * frac
        else:
            pg["lr"] = float(scheduler_last_lr_for_group) if scheduler_last_lr_for_group is not None else new_base

    def set_grad_clip_from_config(self, config: dict) -> bool:
        """Live config uses startup's key precedence but refuses malformed caps."""
        return self.set_grad_clip_max_norm(_configured_zclip_max_norm(config))

    def set_grad_clip_max_norm(self, max_norm: Any) -> bool:
        """Re-point zclip's fixed hard cap on a RUNNING trainer.

        ``ZClip`` reads ``max_grad_norm`` once in its constructor, so before
        this existed a live yaml edit to ``zclip_max_norm`` was a silent no-op:
        the key is in none of the restart-required sets, so ``_reload_yaml_into_config``
        overlaid it into the config every iteration, nothing pushed it at the
        optimizer, and the reloader did not even log the ``requires restart``
        warning it gives ``lr_schedule``. Same shape as the ``weight_decay``
        defect in ``_reapply_configured_param_group_hparams`` (rl_loop_audit
        I13): a control surface that reads as live and is not.

        The cap is a per-step threshold with no state behind it, so re-pointing
        it mid-run is safe and takes effect on the next optimizer step.

        Returns True when the value actually changed, so the caller can log the
        transition rather than every iteration.

        Rejects values that would corrupt training rather than clip it. zclip
        computes ``clip_coef = max_grad_norm / (global_norm + 1e-6)`` with no
        clamp, so a cap of ``0`` zeroes every gradient and a NEGATIVE cap flips
        their sign into gradient ASCENT. Those were restart-only typos before
        this became a live surface; now a slip in the live yaml would land
        within one iteration. A bad value is refused and the current cap kept,
        because erroring out would take down a running trial over a typo.
        """
        old = self.grad_clip_max_norm
        try:
            new = _parse_zclip_max_norm(max_norm)
        except (TypeError, ValueError, OverflowError):
            print(
                f"[trainer] REFUSING zclip_max_norm={max_norm!r} "
                f"(must be numeric, finite and > 0, or None); keeping {old}",
                flush=True,
            )
            return False
        if new is not None and (not math.isfinite(new) or new <= 0.0):
            print(
                f"[trainer] REFUSING zclip_max_norm={max_norm!r} "
                f"(must be finite and > 0); keeping {old}",
                flush=True,
            )
            return False
        if getattr(self, "grad_clip_mode", "zclip") == "none" and new is not None:
            print(
                "[trainer] REFUSING zclip_max_norm while grad_clip_mode='none'; "
                "changing clipping mode requires restart",
                flush=True,
            )
            return False
        if new == old:
            return False
        self.zclip.max_grad_norm = new  # pyright: ignore[reportAttributeAccessIssue]
        return True

    def set_sf_target_rebuild(
        self, *, enabled: bool, params: SfTargetParams,
    ) -> bool:
        """Re-point the SF target rebuild on a RUNNING trainer.

        ``rebuild_sf_targets`` and every ``SfTargetParams`` knob are read at
        Trainer construction, so without this a live yaml edit would sit in
        ``config`` doing nothing until the next restart — the
        "config_change_may_not_be_in_effect" shape. The rebuild is a pure
        function of the sampled batch with no optimizer or model state behind
        it, so re-pointing it mid-run is safe and takes effect on the next
        batch the prefetch thread builds.

        Turning it ON is the whole point of the flag: an ``SfTargetParams``
        change then applies to the SF-LABELLED rows already in the replay
        window on the next iteration, instead of only to data generated after
        the edit (~18h for a 1.5M-row window to turn over at the current ingest
        rate). On healthy data that is every one of them — a labelled row is
        written with ``sf_multipv_raw`` — so the window does NOT become a
        mixture of two target regimes. ``sf_rebuild_policy_frac`` reports
        dense targets actually rewritten. It may legitimately fall below
        ``sf_rebuild_wdl_frac`` when sparse-policy rows are present; use the
        always-on ``sf_labelled_no_multipv_frac`` label-health detector.

        ``sf_target_params`` is written only when a CONSUMER is active — this
        rebuild, or ``sf_policy_sparse_ce``, which reads the same field as
        ``sf_sparse_params`` in `_loss_kwargs`. Writing it unconditionally
        would mean that the day `sf_policy_sparse_ce` is switched on, a live
        `sf_policy_temp` edit silently retargets the sparse-CE `w_sf_move`
        loss; that it is inert today rests only on a key being absent from the
        yaml, which is not a guarantee. With both consumers off the field keeps
        its construction-time value and nothing reads it.

        Returns True when something actually changed, so the caller logs the
        transition rather than every iteration.
        """
        consumer_active = bool(enabled) or self.sf_policy_sparse_ce
        changed = bool(enabled) != self.rebuild_sf_targets or (
            consumer_active and params != self.sf_target_params
        )
        self.rebuild_sf_targets = bool(enabled)
        if consumer_active:
            self.sf_target_params = params
        return changed

    @property
    def grad_clip_max_norm(self) -> float | None:
        """The fixed hard cap the LIVE zclip object is currently applying."""
        raw = getattr(self.zclip, "max_grad_norm", None)
        return None if raw is None else float(raw)

    def set_peak_lr(self, lr: float, *, rescale_current: bool = True) -> None:
        """Rebase LR schedule to a new peak while preserving schedule phase.

        PB2 mutates `lr` in the trial config. When a trial restores from another
        trial's checkpoint, optimizer/scheduler state is cloned too, so we need
        to explicitly rebind the schedule to the mutated peak LR.
        """
        new_peak = float(lr)
        if new_peak <= 0.0:
            return

        n_groups = len(self.opt.param_groups)
        old_bases = self._resolve_old_bases(n_groups)
        ref_old = max(float(self._peak_lr), self._reference_lr_from_bases(old_bases))
        scale = new_peak / ref_old

        new_bases = [(ob * scale if ob > 0.0 else new_peak) for ob in old_bases]
        self._peak_lr = new_peak

  # Keep scheduler phase but rebase amplitude.
        scheduler: Any = self._scheduler
        if hasattr(scheduler, "base_lrs"):
            scheduler.base_lrs = list(new_bases)
        if hasattr(scheduler, "_last_lr"):
            last_lrs = scheduler._last_lr
            if last_lrs:
                scheduler._last_lr = [float(v) * scale for v in last_lrs]

  # Keep optimizer param-group metadata aligned.
        for pg, ob, nb in zip(self.opt.param_groups, old_bases, new_bases, strict=True):
            if "initial_lr" in pg:
                pg["initial_lr"] = float(pg["initial_lr"]) * (nb / ob) if ob > 0.0 else nb

        if not rescale_current:
            return

  # Rebase currently active optimizer LR so training continues at same phase.
        last_lrs = getattr(self._scheduler, "_last_lr", None)
        for i, (pg, ob, nb) in enumerate(zip(self.opt.param_groups, old_bases, new_bases, strict=True)):
            sched_lr = (
                float(last_lrs[i]) if isinstance(last_lrs, list) and i < len(last_lrs) else None
            )
            self._rescale_active_lr_for_group(
                pg, old_base=ob, new_base=nb, scheduler_last_lr_for_group=sched_lr,
            )

    @staticmethod
    def _policy_accuracy_stats(
        out: dict, batch: dict,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Top-1/top-5 accuracy for policy_own, policy_sf, policy_future.

        Returns (numerator, denominator) GPU 0-d tensors per head — accumulated
        on-device by callers so per-microbatch ``.item()`` syncs stay out of
        the inner loop. Per-head legal masks (``legal_mask`` at t,
        ``sf_legal_mask`` at t+1 opp-POV, ``future_legal_mask`` at t+2
        net-POV) are gated on ``has_*`` flags so old shards without them
        fall through unmasked.
        """
        stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        def _topk(
            logits: torch.Tensor, target: torch.Tensor, mask_f: torch.Tensor,
            k_values: tuple[int, ...],
        ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
            total = mask_f.sum()
            max_k = max(k_values)
            _, top_idx = torch.topk(logits, k=max_k, dim=-1)
            match = (top_idx == target.unsqueeze(-1))
            return {
                k: ((match[:, :k].any(dim=-1).to(torch.float32) * mask_f).sum(), total)
                for k in k_values
            }

        def _align_index(
            target: torch.Tensor, *, source_width: int, dst_width: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
  # ONE dispatch, in torch_maps, which owns both the width->table binding and
  # the ONE device cache for these tables (CLAUDE.md: "Use the shared
  # device-cached lookups in moves/torch_maps.py -- don't add per-module
  # lru_cache copies"). This module used to carry a private lru_cache over
  # the same two arrays, keyed on target.device.index RAW, so
  # torch.device("cuda") and ("cuda", 0) allocated two separate copies of
  # both tables; torch_maps._device_key normalises that away.
  #
  # The width dispatch lives there too, deliberately: duplicating it here
  # meant the branch->direction binding could be swapped with both symbol
  # names still present, which no test in this repo could see (a reviewer
  # swapped the two branch bodies and every value-identity test passed --
  # only the ruler-id source hash noticed, and a source hash is a tripwire,
  # not a semantic control). With one dispatch there is no pair of branches
  # to swap, and the binding is asserted directly in
  # tests/test_trainer_policy_index_lut.py.
            lut = torch_maps.policy_index_remap_table(
                source_width, dst_width, target.device,
            )
            if lut is None:  # widths already agree
                return target, torch.ones_like(target, dtype=torch.bool)
            valid = (target >= 0) & (target < source_width)
            safe_target = target.clamp(0, source_width - 1).to(torch.long)
            mapped = lut.index_select(0, safe_target)
  # `full_to_compact` stores -1 for "no compact move"; `compact_to_full` is
  # total (min 0), so the extra term is a no-op on that direction rather
  # than a behaviour change -- asserted, not assumed.
            return mapped, valid & (mapped >= 0)

        def _policy_width_from_batch(*keys: str) -> int:
            for key in keys:
                value = batch.get(key)
                if value is not None and value.ndim >= 2:
                    return int(value.shape[-1])
            return POLICY_SIZE

        pol_logits = out.get("policy") if "policy" in out else out.get("policy_own")
        pol_target = batch.get("policy_t")
        has_policy = batch.get("has_policy")
        if pol_logits is not None and pol_target is not None and has_policy is not None:
            logits = apply_policy_mask_to_logits(pol_logits.detach(), batch, "legal_mask", "has_legal_mask")
            tgt = torch.argmax(align_policy_target(pol_target, int(pol_logits.shape[-1])), dim=-1)
            tk = _topk(logits, tgt, has_policy.to(torch.float32), (1, 5))
            stats["policy_own_acc_top1"] = tk[1]
            stats["policy_own_acc_top5"] = tk[5]

        sf_logits = out.get("policy_sf")
        has_sf_move = batch.get("has_sf_move")
        if sf_logits is not None and has_sf_move is not None and "sf_move_index" in batch:
            dst_width = int(sf_logits.shape[-1])
            logits = apply_policy_mask_to_logits(sf_logits.detach(), batch, "sf_legal_mask", "has_sf_legal_mask")
            source_width = _policy_width_from_batch("sf_legal_mask", "sf_policy_t", "policy_t")
            tgt, valid_idx = _align_index(batch["sf_move_index"], source_width=source_width, dst_width=dst_width)
            tk = _topk(logits, tgt, has_sf_move.to(torch.float32) * valid_idx.to(torch.float32), (1, 5))
            stats["sf_move_acc"] = tk[1]
            stats["sf_move_acc_top5"] = tk[5]

        fut_logits = out.get("policy_future")
        fut_target = batch.get("future_policy_t")
        has_future = batch.get("has_future")
        if fut_logits is not None and fut_target is not None and has_future is not None:
            logits = apply_policy_mask_to_logits(fut_logits.detach(), batch, "future_legal_mask", "has_future_legal_mask")
            tgt = torch.argmax(align_policy_target(fut_target, int(fut_logits.shape[-1])), dim=-1)
            tk = _topk(logits, tgt, has_future.to(torch.float32), (1, 5))
            stats["policy_future_acc_top1"] = tk[1]
            stats["policy_future_acc_top5"] = tk[5]

        return stats

    @torch.no_grad()
    def _compute_metrics(
        self, *, buf: ReplayBuffer, batch_size: int, steps: int, tag: str,
        model_override: torch.nn.Module | None = None,
        full_pass: bool = False,
        objective: ObjectiveSnapshot | None = None,
    ) -> TrainMetrics:
        """Score ``buf`` and pool the per-batch results into one TrainMetrics.

        ⚑ ``objective`` PINS THE LOSS AND THE RULER TO ONE LOGICAL TIME. The
        async path snapshots the MODEL at ``start()`` and evaluates it on a
        worker thread, but this method used to re-read ``self._eval_loss_kwargs``
        and re-derive the ruler when the worker finally ran -- which can be a
        whole iteration later, AFTER a live weight flip. The model, the loss it
        was scored under, and the identity stamped on the result would then come
        from three different times, and the recorded ``test_loss`` would belong
        to no objective that ever existed. ``None`` keeps the synchronous
        behaviour of reading current state, which is correct because there is no
        gap to race.

        ``full_pass`` walks every row of ``buf`` exactly once in a fixed order
        and ignores ``steps``; otherwise ``steps`` batches are SAMPLED from it.

        Pooling is ROW-WEIGHTED in both modes: each per-batch mean is scaled by
        that batch's row count and the total is divided by the rows scored.
        Sampled batches are all ``batch_size`` rows, so this is numerically
        identical to the old ``sum(mean_i) / steps`` there. A full pass is not
        -- its last batch is ragged (2000 rows at 512 = 3 x 512 + 464), and
        unweighted averaging would count each of those 464 rows 1.10x.
        """
        sums: dict[str, float] = {}
        acc_sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
  # Accumulate on-device so each eval batch adds ~0 host syncs; one .item()
  # at the end produces the global Brier + ECE.
        calib_accum: dict[str, torch.Tensor] = {}
        total_rows = 0

        mirror_p = self.mirror_prob if str(tag).startswith("train") else 0.0

  # ``model_override`` lets the async test-eval path drive the loop on a
  # snapshot model while ``self.model`` is being mutated by the next iter's
  # train phase. ``self.model`` is read elsewhere (notably by
  # _policy_accuracy_stats — but that takes ``out`` already, not ``self.model``).
        eval_model = model_override if model_override is not None else self.model

  # This eval's OWN rebuild-coverage sink, never the trainer-wide one. The
  # async holdout eval runs on its own thread while the next iteration
  # trains (`distributed_async_test_eval: true`), so draining the shared
  # accumulator here would move counts the TRAINING path produced onto this
  # `eval` row and silently under-report the train row.
        eval_coverage = _SfRebuildCoverageAccumulator()
        batches = (
            self._iter_full_pass_batches(
                buf, batch_size=batch_size, coverage=eval_coverage,
            )
            if full_pass else
            self._iter_prefetched_batches(
                buf, batch_size=batch_size, mirror_prob=mirror_p, count=int(steps),
                coverage=eval_coverage,
            )
        )
  # ⚑ ONE logical time for the whole objective. Read HERE, per evaluation,
  # never captured at trainer construction: the weights are live-pushed every
  # iteration, and a build-time snapshot would make the ruler blind to exactly
  # the edit it exists to catch. The `objective` argument is NOT that mistake --
  # it is taken per evaluation too, at `AsyncTestEval.start()`, alongside the
  # model weights it belongs to, so the async path pairs a model with the loss
  # it was actually scored under instead of with whatever is current when the
  # worker gets around to it.
        if objective is None:
            eval_loss_kwargs = self._eval_loss_kwargs
            ruler_weights = self._ruler_loss_weights()
            ruler_shape = self._ruler_loss_shape()
        else:
            eval_loss_kwargs = objective.loss_kwargs
            ruler_weights = objective.loss_weights
            ruler_shape = objective.loss_shape
        ruler = type(self).eval_ruler_id_for(
            batch_size=int(batch_size), steps=int(steps),
            mirror_prob=float(mirror_p), full_pass=bool(full_pass),
            loss_weights=ruler_weights,
            loss_shape=ruler_shape,
        )
        for batch in batches:
            n_rows = int(batch["x"].shape[0])
            if n_rows <= 0:
                continue
            with self._amp_context():
                _rel = batch.get("relations")
                out = eval_model(batch["x"], relations=_rel) if _rel is not None else eval_model(batch["x"])
                losses = compute_loss(out, batch, **eval_loss_kwargs)

            scalars = self._extract_loss_scalars(losses)
            for k, v in scalars.items():
  # `_RAW_SUM_LOSS_KEYS` are already row sums; the rest are row means.
  #
  # ⚑ UNITS TRAP, NAMED SO IT CANNOT BE INHERITED BY ACCIDENT. This branch
  # decides units by MEMBERSHIP, so a key that is a per-batch COUNT and is not
  # in `_RAW_SUM_LOSS_KEYS` is multiplied by `n_rows` here and stops being a
  # count. `disarmed_nonfinite_terms` and `blend_unclaimed_nonfinite_rows` are
  # exactly that shape. They are inert TODAY only because
  # `_loss_sums_to_metric_kwargs` drops every key that is not a `TrainMetrics`
  # field, so the scaled value is computed and thrown away -- and the day one of
  # them is given a field, this line silently starts publishing rows-times-count.
  # The fix then is to add it to `_RAW_COUNT_METRIC_FIELDS` (which puts it in
  # `_RAW_SUM_LOSS_KEYS`) in the SAME change, never to add the field alone.
  # ⚑ This comment is deliberate: `_compute_metrics` is on the holdout ruler's
  # hashed call graph, and `digest_source` is blind to comments and docstrings
  # (measured, and `test_the_production_ruler_id_is_pinned` re-measures it) -- so
  # a note is free here and a line of code is not.
                sums[k] = sums.get(k, 0.0) + (v if k in _RAW_SUM_LOSS_KEYS else v * n_rows)
            total_rows += n_rows

            for name, (n_, d_) in self._policy_accuracy_stats(out, batch).items():
                prev = acc_sums.get(name)
                acc_sums[name] = (n_, d_) if prev is None else (prev[0] + n_, prev[1] + d_)

            wdl_logits = out.get("wdl")
            wdl_target = batch.get("wdl_t")
            if wdl_logits is not None and wdl_target is not None and wdl_target.numel() > 0:
                stats = wdl_calibration_stats(wdl_logits.detach(), wdl_target)
                for k, v in stats.items():
                    calib_accum[k] = calib_accum.get(k, torch.zeros_like(v)) + v

        wdl_brier, wdl_ece = wdl_brier_ece_from_stats(calib_accum) if calib_accum else (0.0, 0.0)
        metrics = self._build_metrics(
            sums, acc_sums, float(max(1, total_rows)),
            wdl_brier=wdl_brier, wdl_ece=wdl_ece, eval_rows=int(total_rows),
            eval_ruler=ruler,
            **eval_coverage.drain(),
        )
        self._log_metrics(metrics, tag)
        return metrics

    def configure_frozen_policy_anchor(self, specification: dict[str, Any]) -> None:
        """One explicit new-family setup; coefficient0 never touches a reference."""
        from chess_anti_engine.policy_anchor_spec import validate_spec
        from .frozen_policy_anchor import FrozenPolicyAnchor

        if self._frozen_policy_anchor_identity is not None or self._model_config is None:
            raise ValueError("frozen policy anchor requires one complete explicit setup")
        arch = checkpoint_arch(self._model_config)
        identity = validate_spec(specification, arch)
        if identity["coefficient"] == 0:
            self._frozen_policy_anchor_identity = identity
            return
        if self._prefetch_batches or self.accum_steps != 1 or hasattr(self.model, "_orig_mod") or self.resid_channel_dropout != 0:
            raise ValueError("frozen policy anchor supports eager single-microbatch replacement replay only")
        anchor = FrozenPolicyAnchor(identity, self.model)
        optimized = {id(p) for group in self.opt.param_groups for p in group["params"]}
        if any(id(p) in optimized for p in anchor.model.parameters()):
            raise ValueError("reference belongs to student optimizer")
        self._frozen_policy_anchor = anchor
        self._frozen_policy_anchor_identity = identity

    def frozen_policy_anchor_state(self) -> dict[str, Any] | None:
        """Fixed identity only, never duplicate reference weights in student state."""
        from copy import deepcopy

        if self._frozen_policy_anchor is not None:
            self._frozen_policy_anchor.custody()
        return deepcopy(self._frozen_policy_anchor_identity)

    def frozen_policy_anchor_diagnostics(self) -> dict[str, Any] | None:
        if self._frozen_policy_anchor is None:
            return None
        return self._frozen_policy_anchor.diagnostics()

    def _apply_feature_group_dropout(self, x: torch.Tensor) -> None:
        """Per-group classical-feature dropout applied in-place on x[:, base:, ...]."""
        base = int(self._base_input_planes)
        if x.shape[1] <= base:
            return
        for g_off, g_len, g_p in self._feature_group_dropout:
            if g_p > 0.0:
                drop = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) < g_p).to(x.dtype)
                x[:, base + g_off : base + g_off + g_len, :, :] *= (1.0 - drop)

    def _run_optimizer_step(
        self, *,
        step_sums: _DeviceLossSums,
        step_acc_sums: dict[str, tuple[torch.Tensor, torch.Tensor]],
        step_opt_stats: dict[str, float],
        buf: ReplayBuffer,
        batch_size: int,
        update_lr: bool = True,
        collect_optimizer_stats: bool = True,
        batch_iter: Iterator[dict[str, torch.Tensor]] | None = None,
        timer: _PipelinePhaseTimer | None = None,
    ) -> tuple[int, float]:
        """Run accum_steps microbatches, do zclip + opt.step + lr update.

        Mutates step_sums/step_acc_sums/step_opt_stats in place. Returns
        (step_n_micro, opt_step_time_s).

        ⚑ ``step_sums`` is a ``_DeviceLossSums``, NOT a ``dict[str, float]``:
        the loss scalars stay on the device until ``train_steps`` drains the
        whole window. Everything in ``step_opt_stats`` is still a host float,
        including the two grad norms the non-finite guard below branches on --
        that sync is DELIBERATELY KEPT, see the guard's own comment.

        ``timer`` accumulates this step's phase spans into the caller's window.
        A direct caller that passes none still runs the spans, into a throwaway
        CPU-only timer -- the instrumentation is never conditional, only its
        destination is.
        """
        phases = timer if timer is not None else _PipelinePhaseTimer(device="cpu")
        self.opt.zero_grad(set_to_none=True)
        step_n_micro = 0
        step_samples_seen = 0
        batches = batch_iter
        if batches is None:
            batches = self._iter_training_batches(
                buf,
                batch_size=batch_size,
                mirror_prob=self.mirror_prob,
                count=self.accum_steps,
            )
        recorded: PassResult | None = None
        for _ in range(self.accum_steps):
  # ⚑ THE STARVATION PHASE. Everything the loop waits for to get a batch: the
  # prefetch thread's sample (`future.result()`) and then `pin_memory` + the
  # H2D issue. Deliberately no GPU twin -- see `_PIPELINE_PHASE_GPU_KEY`.
            with phases.phase("batch_prefetch_wait_s"):
                batch = next(batches)
            # Shape metadata is available without a device synchronization.
            # Count what the buffer actually returned: an exact finite epoch
            # deliberately spreads a remainder over near-full ragged batches,
            # so ``n_micro * requested batch_size`` is not generally true.
            realized_batch_rows = int(batch["x"].shape[0])
            step_samples_seen += realized_batch_rows
            exact_epoch = bool(
                getattr(buf, "exact_without_replacement", False)
            )
            stored_row_quota = bool(getattr(buf, "stored_row_quota", False))
            if self._pass_graph is not None:
                if exact_epoch:
                    raise ValueError("a recorded training pass refuses exact-epoch replay")
                # The whole pass, backward included: `bwd_s` stays 0 for a step that is replayed.
                with phases.phase("fwd_loss_s"):
                    recorded = self._pass_graph.run(
                        batch, float(realized_batch_rows) / float(batch_size) if stored_row_quota else 1.0,
                    )
            if recorded is not None:
                step_sums.add_losses(
                    recorded.losses,
                    total_override=recorded.losses["total"] / self.accum_steps,
                    total_scale=float(self.accum_steps),
                    mean_weight=float(realized_batch_rows) if stored_row_quota else 1.0,
                )
                step_acc_sums.update(recorded.accuracy)
                step_n_micro += 1
                del batch
                continue
            with phases.phase("fwd_loss_s"):
                self._apply_feature_group_dropout(batch["x"])
                with self._amp_context():
                    _rel = batch.get("relations")
  # kwarg only when present: TinyNet's forward has no relations param.
                    out = self.model(batch["x"], relations=_rel) if _rel is not None else self.model(batch["x"])
                    losses = compute_loss(
                        out,
                        batch,
                        report_exact_masked_sums=exact_epoch,
                        exact_corpus_rows=(
                            getattr(buf, "exact_corpus_rows", None)
                            if exact_epoch else None
                        ),
                        exact_objective_mask_weights=(
                            getattr(buf, "exact_objective_mask_weights", None)
                            if exact_epoch else None
                        ),
                        **self._loss_kwargs,
                    )
                    balance_loss = getattr(self.model, "_last_channel_balance_loss", None)
                    if balance_loss is not None and self.resid_channel_balance_weight > 0.0:
                        losses["channel_balance"] = balance_loss
                        losses["total"] = losses["total"] + self.resid_channel_balance_weight * balance_loss
                    # ``compute_loss`` returns a row mean. Exact epochs and
                    # stored-row quotas keep a constant 1/requested_batch_size
                    # coefficient per real row, including a final partial batch.
                    # The scale below applies after any anchor penalty is added.
                    # The tail is still one real adaptive optimizer/decay step;
                    # no padded-batch or fixed-update arithmetic equivalence is
                    # claimed. Ordinary replacement keeps its historical scale.
                    exact_row_scale = (
                        float(realized_batch_rows) / float(batch_size)
                        if exact_epoch or stored_row_quota
                        else 1.0
                    )
                    training_total = losses["total"]
                    if self._frozen_policy_anchor is not None:
                        if exact_epoch:
                            raise ValueError("frozen policy anchor refuses exact-epoch replay")
                        penalty = self._frozen_policy_anchor.penalty(out, batch)
                        if penalty is not None:
                            training_total = training_total + penalty
                        del penalty
                    loss = training_total * exact_row_scale / self.accum_steps
            with phases.phase("bwd_s"):
                loss.backward()

  # ⚑ ON-DEVICE, so no `.tolist()` sync lands between `backward()` and the
  # zclip/optimizer work below. Same keys, same values, same accumulation
  # order as the `_extract_loss_scalars` path this replaced -- see
  # `_DeviceLossSums`. The window pays one transfer, in `train_steps`.
            step_sums.add_losses(
                losses,
                # Metrics remain the unscaled per-row loss. The row-fraction
                # factor above is optimizer normalization, not a ruler change.
                total_override=losses["total"] / self.accum_steps,
                total_scale=float(self.accum_steps),
                mean_weight=(
                    float(realized_batch_rows)
                    if exact_epoch or stored_row_quota
                    else 1.0
                ),
            )

            with torch.no_grad():
                for name, (n_, d_) in self._policy_accuracy_stats(out, batch).items():
                    prev = step_acc_sums.get(name)
                    step_acc_sums[name] = (n_, d_) if prev is None else (prev[0] + n_, prev[1] + d_)

            step_n_micro += 1
            # Release the consumed tensor mapping before ``next(batches)`` asks
            # the exact sampler to materialize another host batch.  Assignment
            # evaluates its RHS first, so merely reusing the name on the next
            # loop iteration would otherwise keep this batch alive throughout
            # construction of its successor.
            del batch, out, losses, loss, _rel, training_total

        step_opt_stats["samples_seen"] = float(step_samples_seen)

  # Collect on EVERY step, not just tb_log_interval ones: the stats are
  # pure Python arithmetic over floats zclip already materialized, and a
  # 1-in-10 sample cannot be aggregated into an honest per-iteration clip
  # rate (rl_loop_audit I9/I10).
  # Measured BEFORE the clip, which is a distinction without a difference
  # while the matrix group is outside the clip scope, and the honest
  # pre-clip reading if it ever is not.
  # ⚑ THE STEP'S ONLY REMAINING HOST SYNC LIVES IN THIS PHASE, so its wall
  # clock is where the forward and backward GPU work gets DRAINED. A large
  # `gradnorm_zclip_s` next to a small `gpu_gradnorm_zclip_s` is the normal
  # reading and says "the loop is GPU-bound", not "zclip is slow".
        with phases.phase("gradnorm_zclip_s"):
            zclip_stats_before = self._zclip_stats_snapshot()
            matrix_grad_norm = self._matrix_grad_norm()
            with self._grad_norm_from(recorded):
                grad_norm, zclip_stats = self._zclip_step(collect_stats=True)
        if zclip_stats is not None:
            step_opt_stats.update(zclip_stats)
        step_opt_stats["grad_norm"] = float(grad_norm)
        step_opt_stats["grad_norm_aurora"] = float(matrix_grad_norm)
  # Whole-model, pre-clip: both inputs were read before `_zclip_step` scaled
  # anything. The only grad-norm reading comparable across optimizers.
        total_grad_norm = self._whole_model_grad_norm(grad_norm, matrix_grad_norm)
        step_opt_stats["grad_norm_total"] = total_grad_norm
  # The matrix group no longer passes through the clip, and scale-invariance
  # covers a FINITE rescale only: an inf/nan gradient is not a rescale and
  # would reach `_polar_factor` unchecked, where it becomes a hard
  # RuntimeError mid-iteration. Guard the clipped group too — zclip never
  # protected it either (`clip_coef = cap / (nan + 1e-6)` leaves `nan > cap`
  # False, so the whole non-finite gradient passes through unscaled).
  #
  # ⚑⚑ THE KEPT SYNC. `_matrix_grad_norm` and `_zclip_step` return HOST floats,
  # i.e. one device->host transfer per optimizer step, and this line BRANCHES on
  # them: it decides whether `self.opt.step()` runs at all, whether zclip's EMA
  # is rolled back, and whether the step is counted as skipped. It therefore
  # cannot be batched to the end of the window the way the LOSS scalars were --
  # a window-batched safety check would apply a non-finite update ~88 times
  # before noticing. Do not "finish the optimization" by moving it.
  # `tests/test_train_window_loss_sync.py::test_the_nonfinite_gradient_guard_is_
  # still_read_every_step` pins that it is consulted once per step.
        if not (math.isfinite(matrix_grad_norm) and math.isfinite(grad_norm)):
            logging.getLogger(__name__).warning(
                "non-finite gradient at step %d (matrix ||g||=%r, clipped "
                "||g||=%r): skipping the optimizer step",
                self.step, matrix_grad_norm, grad_norm,
            )
  # zclip has already folded this step's norm into its EMA. The step is
  # being discarded, so un-fold it — see _restore_zclip_stats for why a
  # single nan there would be permanent, and why even a finite reading
  # from a discarded step should not shape the clipper's statistics.
            self._restore_zclip_stats(zclip_stats_before)
            step_opt_stats["nonfinite_grad"] = 1.0
            step_opt_stats["lr"] = float(self.opt.param_groups[0]["lr"])
            self.opt.zero_grad(set_to_none=True)
            if (bool(getattr(buf, "exact_without_replacement", False))
                    or bool(getattr(buf, "stored_row_quota", False))):
                raise RuntimeError(
                    "exact without-replacement training cannot discard a "
                    "non-finite-gradient update after consuming its rows; "
                    "restart the deterministic epoch after correcting the fault",
                )
            if update_lr:
                self._update_lr()
            return step_n_micro, 0.0
        if self._should_log_step_scalars():
            self.writer.add_scalar("train/grad_norm", float(grad_norm), self.step)
            self.writer.add_scalar("train/grad_norm_aurora", float(matrix_grad_norm), self.step)
            self.writer.add_scalar("train/grad_norm_matrix", float(matrix_grad_norm), self.step)
            self.writer.add_scalar("train/grad_norm_total", total_grad_norm, self.step)
            if zclip_stats is not None:
                self.writer.add_scalar("zclip/total_norm", zclip_stats["total_norm"], self.step)
                self.writer.add_scalar("zclip/effective_clip", zclip_stats["effective_clip"], self.step)
                self.writer.add_scalar("zclip/adaptive_clipped", zclip_stats["adaptive_clip"], self.step)
                self.writer.add_scalar("zclip/adaptive_bound", zclip_stats["adaptive_bound"], self.step)
                self.writer.add_scalar("zclip/hard_clipped", zclip_stats["hard_clip"], self.step)
                self.writer.add_scalar("zclip/clipped", zclip_stats["clipped"], self.step)
  # The LR in force for THIS step, sampled before opt.step() and before
  # _update_lr() moves it on. Averaging these is the only honest answer to
  # "what LR is the trunk training at" under sqrt_release (I19).
        step_opt_stats["lr"] = float(self.opt.param_groups[0]["lr"])
        opt_step_start = time.perf_counter()
        with phases.phase("opt_step_s"):
            set_collect_uw_stats = getattr(self.opt, "set_collect_uw_stats", None)
            if callable(set_collect_uw_stats):
                set_collect_uw_stats(bool(collect_optimizer_stats))
  # Polar residual rides the same one-step-per-iteration gate. It is
  # scale-invariant and carries no `lr` factor, so unlike the uw-effective
  # pair (M4-2) sampling at the sawtooth floor does not bias it.
            set_collect_polar_stats = getattr(self.opt, "set_collect_polar_stats", None)
            if callable(set_collect_polar_stats):
                set_collect_polar_stats(bool(collect_optimizer_stats))
  # ⚑ THE OPTIMIZER-STEP BOUNDARY. Anything that escapes `opt.step()` -- the
  # Aurora / AdamW paths in `AuroraWithAuxAdam`, a wrapper's post-step work
  # (`SODAWeightDecayWrapper`), a chained child, a plain torch optimizer --
  # may have left moments and parameters partially advanced, and
  # `train_steps`' CUDA retry would double-apply them (PR #495 measured this
  # on both AdamW paths). So it leaves here as `OptimizerStepFailed`, which
  # that retry explicitly does not catch, keyed by CLASS at this boundary and
  # not by the "CUDA" substring: a non-CUDA failure inside the step is just as
  # unretryable. `AuroraWithAuxAdam` already raises the class with the
  # tensor / bucket named; this fills in the step index it cannot know, and
  # wraps everything else with the index alone.
            failed_step_index = self.step + 1
            try:
                self.opt.step()
            except OptimizerStepFailed as exc:
                if exc.step_index is None:
                    exc.step_index = failed_step_index
                raise
            except Exception as exc:
                raise OptimizerStepFailed(
                    f"inside {type(self.opt).__name__}.step(): {type(exc).__name__}: {exc}",
                    step_index=failed_step_index,
                ) from exc
  # Unchanged boundaries: `opt_step_time_s` is still the wall clock of exactly
  # this region, because `optimizer_steps_per_s` in the Ray report divides by
  # it and a redefinition would move that column without moving the run.
        opt_step_time_s = time.perf_counter() - opt_step_start
        if update_lr:
            self._update_lr()
        return step_n_micro, opt_step_time_s

    def train_steps(self, buf: ReplayBuffer, *, batch_size: int, steps: int) -> TrainMetrics:
        # ⚑ Re-checked EVERY iteration, and this placement is load-bearing TWICE.
        #
        # (a) `w_sf_move` is re-`setattr`'d by `_sync_trainer_weights` on every
        #     iteration so live-yaml and PB2 edits take effect immediately, so a
        #     construction-time check alone CANNOT fire for the case the guard
        #     exists for. `train_steps` runs after that sync and before any
        #     gradient is applied.
        # (b) ⚑ It must NOT live in `_loss_kwargs`. `eval_ruler_id_for` derives the
        #     holdout ruler's identity from `call_closure(_compute_metrics)`, which
        #     reaches `_eval_loss_kwargs` -> `_loss_kwargs`; adding a frame there
        #     CHANGED THE RULER ID and `test_the_production_ruler_id_is_pinned`
        #     caught it. A ruler-identity change invalidates every best-model
        #     comparison across it, which is far worse than the defect the guard
        #     prevents. Training-only placement keeps the measurement's call graph
        #     byte-identical.
        self._assert_gated_heads_exist()
        if bool(getattr(buf, "borrowed_row_batches", False)):
            if (not bool(getattr(buf, "stored_row_quota", False)) or self.accum_steps != 1
                    or self._prefetch_batches or bool(getattr(buf, "host_batch_overlap", False))):
                raise ValueError("borrowed row batches require serialized single-microbatch training")
            if not callable(getattr(buf, "mark_batch_completed", None)) or not callable(getattr(buf, "release_completed_batch", None)):
                raise TypeError("borrowed row batch completion hooks required")
        self.model.train()
  # Always on, one instance per window, no config key. See
  # `_PipelinePhaseTimer` for why there is no switch and what the two clocks
  # mean.
        phase_timer = _PipelinePhaseTimer(device=self.device)
        split_timing = (
            _BatchPrefetchSplitTiming() if self._prefetch_split_timing else None
        )
        train_wall_start = time.perf_counter()

  # ⚑ DEVICE-RESIDENT until the window ends. `sums` (the host dict every
  # downstream consumer reads) is built below, after the loop, from ONE
  # transfer. See `_DeviceLossSums`.
        window_sums = _DeviceLossSums()
  # (step at which it was logged, device tensor for that step's mean total
  # loss). The per-step `train/loss` TB series is PRESERVED EXACTLY -- same
  # values, same step numbers -- by deferring the WRITE to the window's single
  # transfer instead of dropping the series or replacing it with a mean. A
  # scalar is written with an explicit `global_step`, so writing it late is
  # indistinguishable in the event file from writing it on time.
        pending_step_loss: list[tuple[int, torch.Tensor]] = []
        acc_sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        n_micro = 0
        opt_step_time_s = 0.0
        train_steps_done = 0
        train_samples_seen = 0
  # Committed only on a successful step, so a retried CUDA-error attempt
  # can't double-count (same discipline as step_sums).
        grad_norms: list[float] = []
        aurora_grad_norms: list[float] = []
        total_grad_norms: list[float] = []
        lr_samples: list[float] = []
        clip_counts: dict[str, int] = {
            "clipped": 0, "adaptive_clip": 0, "adaptive_bound": 0, "hard_clip": 0,
            "nonfinite_grad": 0,
        }
        transient_cuda_retry_batches = 0
  # Window baseline for the optimizer's monotone recovery counter; the row
  # publishes the DIFFERENCE, i.e. every recovery in this window, where the
  # last-step-only `last_adamw_stats` would drop all but the final step's.
        adamw_recoveries_at_start = int(getattr(self.opt, "adamw_foreach_recoveries_total", 0))

        _log = logging.getLogger(__name__)

        requested_steps = int(steps)
        effective_cycle_steps = max(1, requested_steps)
        def batches_for_count(count: int) -> Iterator[dict[str, torch.Tensor]]:
            if split_timing is None:
                return self._iter_training_batches(
                    buf,
                    batch_size=batch_size,
                    mirror_prob=self.mirror_prob,
                    count=count,
                )
            return self._iter_training_batches(
                buf,
                batch_size=batch_size,
                mirror_prob=self.mirror_prob,
                count=count,
                split_timing=split_timing,
            )

        batch_iter = _TrainBatchIterator(
            batches_for_count,
            requested_steps * self.accum_steps,
        )

        try:
            for _ in range(requested_steps):
              for _attempt in range(3):
                step_sums = _DeviceLossSums()
                step_acc_sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                step_opt_stats: dict[str, float] = {}
                consumed_before_attempt = batch_iter.consumed
                try:
                    local_release_cycle = self._uses_train_window_release_cycle()
                    if local_release_cycle:
                        self._set_train_window_release_lr(
                            local_step=train_steps_done,
                            cycle_steps=effective_cycle_steps,
                        )
                    step_n_micro, this_opt_time = self._run_optimizer_step(
                        step_sums=step_sums, step_acc_sums=step_acc_sums,
                        step_opt_stats=step_opt_stats,
                        buf=buf, batch_size=batch_size,
                        update_lr=not local_release_cycle,
                        collect_optimizer_stats=train_steps_done + 1 >= requested_steps,
                        batch_iter=batch_iter,
                        timer=phase_timer,
                    )
                    opt_step_time_s += this_opt_time
  # ⚑ NOT RETRYABLE, and the clause is written out so a reader sees it: the
  # optimizer has (or may have) partially mutated its moments and parameters
  # by the time it raises, and a replacement batch on top of that state is
  # the double application PR #495 measured. Its message still says "CUDA"
  # when the cause did, so the substring test below would take it. Ordering
  # is the whole mechanism -- this clause must stay above the `RuntimeError`
  # one, and `OptimizerStepFailed` IS a `RuntimeError`.
                except OptimizerStepFailed:
                    raise
                except RuntimeError as exc:
                    # An exact finite-corpus epoch cannot replace a consumed
                    # batch without silently leaving those rows unused.  The
                    # rolling replay sampler is allowed to retry from a fresh
                    # draw; a without-replacement sampler must fail closed so
                    # the whole epoch can be restarted from its deterministic
                    # seed.  This check is deliberately before the generic
                    # CUDA retry branch -- otherwise the first fault advances
                    # the one-shot iterator and the run can still report a
                    # complete step count over an incomplete corpus.
                    if (bool(getattr(buf, "exact_without_replacement", False))
                            or bool(getattr(buf, "stored_row_quota", False))):
                        raise
                    if "CUDA" not in str(exc) or _attempt >= 2:
                        raise
                    _retry_batches = batch_iter.consumed - consumed_before_attempt
                    batch_iter.add_retry_batches(_retry_batches)
  # Counted, not merely logged. These replacement draws advance the buffer's
  # RNG, so an arm that retried and an arm that did not are no longer sampling
  # the same rows — see the TrainMetrics field comment.
                    transient_cuda_retry_batches += int(_retry_batches)
                    _log.warning("Transient CUDA error (attempt %d/3), retrying: %s", _attempt + 1, exc)
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    time.sleep(0.5 * (_attempt + 1))
                    self.opt.zero_grad(set_to_none=True)
                    continue

  # Success — commit metrics from this step.
                window_sums.merge(step_sums)
                for name, (n_, d_) in step_acc_sums.items():
                    prev = acc_sums.get(name)
                    acc_sums[name] = (n_, d_) if prev is None else (prev[0] + n_, prev[1] + d_)
                n_micro += step_n_micro
                train_samples_seen += int(step_opt_stats.get("samples_seen", 0.0))
                if "grad_norm" in step_opt_stats:
                    grad_norms.append(step_opt_stats["grad_norm"])
                    for flag in clip_counts:
                        clip_counts[flag] += int(step_opt_stats.get(flag, 0.0) > 0.0)
                if "grad_norm_aurora" in step_opt_stats:
                    aurora_grad_norms.append(step_opt_stats["grad_norm_aurora"])
                if "grad_norm_total" in step_opt_stats:
                    total_grad_norms.append(step_opt_stats["grad_norm_total"])
                if "lr" in step_opt_stats:
                    lr_samples.append(step_opt_stats["lr"])

                if (
                    self._swa_model is not None
                    and not bool(step_opt_stats.get("nonfinite_grad", 0.0))
                    and self.step >= self._swa_start
                    and self.step % self._swa_freq == 0
                ):
                    self._swa_model.update_parameters(self.model)

                if self._should_log_step_scalars():
  # ⚑ QUEUED, NOT DROPPED. The value is `step_sums["loss"] / step_n_micro`
  # exactly as before; only the host read moves to the window's single
  # transfer, and the `global_step` is captured HERE so the series lands on
  # the same x-axis it always did. The absent-key case still publishes the
  # literal 0.0 the old `.get("loss", 0.0)` produced, immediately, because
  # there is nothing to transfer.
                    step_loss = step_sums.tensor("loss")
                    if step_loss is None:
                        self.writer.add_scalar("train/loss", 0.0, self.step)
                    else:
                        step_loss_denominator = (
                            int(step_opt_stats.get("samples_seen", 0.0))
                            if (bool(getattr(buf, "exact_without_replacement", False))
                                or bool(getattr(buf, "stored_row_quota", False)))
                            else step_n_micro
                        )
                        pending_step_loss.append((
                            int(self.step),
                            step_loss / float(max(1, step_loss_denominator)),
                        ))
                    self.writer.add_scalar("train/lr", self.opt.param_groups[0]["lr"], self.step)
                self.step += 1
                train_steps_done += 1
                if bool(getattr(buf, "borrowed_row_batches", False)):
                    mark_completed = getattr(buf, "mark_batch_completed")
                    mark_completed()
                break
        except BaseException as error:
            if bool(getattr(buf, "stored_row_quota", False)):
                abort = getattr(buf, "abort_consumption", None)
                if not callable(abort):
                    raise TypeError("stored-row quota buffer lacks abort_consumption") from error
                abort()
            raise
        finally:
            batch_iter.close()
            if self._pass_graph is not None:
                # Its memory is wanted by whatever comes after the window.
                self._pass_graph.drop()

  # ⚑⚑ THE WINDOW'S ONE HOST TRANSFER, and the only one the loss scalars now
  # cost. Every per-microbatch `.tolist()` this replaced was a full CUDA sync
  # immediately after `backward()`; here the window's accumulated sums AND the
  # deferred per-step `train/loss` series ride out together in a single
  # `torch.stack(...).tolist()`.
  #
  # ⚑ Taken BEFORE `train_time_s` is read, deliberately. The syncs it replaces
  # were inside the loop and therefore inside the window's wall clock, so
  # counting the replacement keeps `train_time_s` (and everything derived from
  # it -- `steps_per_s`, `samples_per_s`, the phase decomposition's residual)
  # measuring the same thing it did before.
        _sum_items = window_sums.items()
        _flat = _materialize_device_scalars(
            [t for _, t in _sum_items] + [t for _, t in pending_step_loss],
        )
        sums: dict[str, float] = {
            key: _flat[i] for i, (key, _) in enumerate(_sum_items)
        }
        for (_logged_step, _), _value in zip(
            pending_step_loss, _flat[len(_sum_items):], strict=True,
        ):
            self.writer.add_scalar("train/loss", _value, _logged_step)

        train_time_s = time.perf_counter() - train_wall_start
  # ⚑ ONE `elapsed_time` sweep for the whole window, taken here because the
  # transfer above has already drained the CUDA queue -- so the events are
  # complete and reading them costs nothing. `pipeline_other_s` is whatever of
  # `train_time_s` the phases did not claim.
        phase_timings = phase_timer.drain(window_wall_s=train_time_s)
        # The three CPU subspans are inside next(batches), not a new partition
        # of the training window. This remainder includes iterator bookkeeping
        # and exact-overlap transfer retirement, without a CUDA synchronization.
        prefetch_residual_s = (
            phase_timings["batch_prefetch_wait_s"]
            - split_timing.future_wait_s
            - split_timing.host_sample_s
            - split_timing.tensor_issue_s
            if split_timing is not None else 0.0
        )
        split_timings = (
            {
                "batch_future_wait_s": split_timing.future_wait_s,
                "batch_host_sample_s": split_timing.host_sample_s,
                "batch_tensor_issue_s": split_timing.tensor_issue_s,
                "batch_prefetch_residual_s": prefetch_residual_s,
                "batch_future_calls": split_timing.future_calls,
                "batch_host_sample_calls": split_timing.host_sample_calls,
                "batch_tensor_calls": split_timing.tensor_calls,
                "batch_prefetch_split_enabled": 1,
            }
            if split_timing is not None else {}
        )
  # print(), NOT logging.info() -- the trial actor installs no logging handler;
  # see the `export_swa` comment. One line per window, unconditional: a
  # throughput decomposition that only appears when someone remembers to ask
  # for it is not there on the day the throughput question comes up.
  # ⚑ `gpu_events=` is part of the reading, not decoration: without it a
  # CPU-only run's all-zero `gpu_*` columns are indistinguishable from a GPU
  # that did no work.
        print(
            f"[trainer] window_timing steps={train_steps_done} "
            f"train_time_s={train_time_s:.3f} "
            f"batch_prefetch_wait_s={phase_timings['batch_prefetch_wait_s']:.3f} "
            f"fwd_loss_s={phase_timings['fwd_loss_s']:.3f} "
            f"bwd_s={phase_timings['bwd_s']:.3f} "
            f"gradnorm_zclip_s={phase_timings['gradnorm_zclip_s']:.3f} "
            f"opt_step_s={phase_timings['opt_step_s']:.3f} "
            f"pipeline_other_s={phase_timings['pipeline_other_s']:.3f} "
            f"gpu_fwd_loss_s={phase_timings['gpu_fwd_loss_s']:.3f} "
            f"gpu_bwd_s={phase_timings['gpu_bwd_s']:.3f} "
            f"gpu_gradnorm_zclip_s={phase_timings['gpu_gradnorm_zclip_s']:.3f} "
            f"gpu_opt_step_s={phase_timings['gpu_opt_step_s']:.3f} "
            f"gpu_events={'on' if phase_timer.cuda else 'off'}"
            + (
                f" batch_future_wait_s={split_timing.future_wait_s:.3f}"
                f" batch_host_sample_s={split_timing.host_sample_s:.3f}"
                f" batch_tensor_issue_s={split_timing.tensor_issue_s:.3f}"
                f" batch_prefetch_residual_s={prefetch_residual_s:.3f}"
                f" batch_future_calls={split_timing.future_calls}"
                f" batch_host_sample_calls={split_timing.host_sample_calls}"
                f" batch_tensor_calls={split_timing.tensor_calls}"
                f" prefetch_split=on"
                if split_timing is not None else ""
            ),
            flush=True,
        )
  # ⚑ ANNOUNCE THE NaN THE ZERO-WEIGHT GUARD SWALLOWED. A term at weight 0.0 is
  # skipped by `compute_loss`'s assembly, so a NaN in it never reaches `total`
  # and never trips the non-finite-GRADIENT guard in `_run_optimizer_step`: it
  # survives only as a TB column nobody reads. Read off THIS loop's own
  # accumulated `sums`, not off a value handed down from the producer, and
  # emitted at most once per iteration -- `train_steps` is called once per
  # training iteration and this line is outside the step loop.
  #
  # Deliberately not a `TrainMetrics` field: F6's finding is that a silent
  # column is what failed here, so the fix is an active announcement. The
  # per-term columns already say WHICH head, and they are unchanged.
        disarmed_nonfinite = float(sums.get("disarmed_nonfinite_terms", 0.0))
        if disarmed_nonfinite > 0.0:
            _log.warning(
                "%.0f zero-weighted loss component reading(s) were non-finite "
                "this iteration (summed over %d microbatch(es)). The zero "
                "weight keeps them out of `total`, so no gradient guard can "
                "see them -- read the per-term loss columns to find which head "
                "and treat it as a label/data defect, not a benign disarm.",
                disarmed_nonfinite, n_micro,
            )
  # The blend's own substitutions, on the same once-per-iteration rule. An
  # unclaimed non-finite label row is TOLERATED (it takes the game outcome) and
  # must still be visible: +-inf and NaN both land here, so a shard writing
  # -inf -- which `_normalize_sf_wdl_probs`'s clamp would otherwise launder into
  # a valid-looking distribution -- is reported rather than trained on.
        blend_unclaimed = float(sums.get("blend_unclaimed_nonfinite_rows", 0.0))
        if blend_unclaimed > 0.0:
            _log.warning(
                "%.0f value-label row reading(s) were non-finite with a zero "
                "blend mask this iteration (summed over %d microbatch(es)). "
                "They were replaced with the game outcome, which is correct and "
                "is still a shard defect -- +-inf and NaN both count here.",
                blend_unclaimed, n_micro,
            )
        metric_denominator = (
            train_samples_seen
            if (bool(getattr(buf, "exact_without_replacement", False))
                or bool(getattr(buf, "stored_row_quota", False)))
            else n_micro
        )
        metrics = self._build_metrics(
            sums, acc_sums, float(max(1, metric_denominator)),
            train_time_s=float(train_time_s),
            opt_step_time_s=float(opt_step_time_s),
            train_steps_done=int(train_steps_done),
            train_samples_seen=int(train_samples_seen),
            opt_lr_mean=float(sum(lr_samples) / len(lr_samples)) if lr_samples else 0.0,
            opt_lr_max=float(max(lr_samples)) if lr_samples else 0.0,
  # `batch_iter.consumed` survives `close()`, and it is the TOTAL microbatches
  # this call pulled from the buffer -- retries included. Two paired arms that
  # disagree on it did not sample the same rows, whatever their shard pools say.
            batches_drawn=float(batch_iter.consumed),
            transient_cuda_retry_batches=float(transient_cuda_retry_batches),
            **phase_timings,
            **split_timings,
            **_grad_clip_metric_kwargs(grad_norms, clip_counts, aurora_grad_norms, total_grad_norms),
            **self._sf_rebuild_coverage.drain(),
            **getattr(self.opt, "last_uw_stats", {}),
            **getattr(self.opt, "last_polar_stats", {}),
            **{
                **getattr(self.opt, "last_adamw_stats", {}),
                "adamw_foreach_recoveries": float(
                    int(getattr(self.opt, "adamw_foreach_recoveries_total", 0))
                    - adamw_recoveries_at_start
                ),
            },
        )
        if bool(getattr(buf, "exact_without_replacement", False)):
            metrics = dataclasses.replace(
                metrics,
                **_exact_masked_metric_kwargs(sums),
            )
        self._warn_if_grad_norm_median_past_watch(metrics)
        self._warn_if_value_blend_leaks_to_outcome(metrics)
        self._log_metrics(metrics, "train_avg")

  # Compile probe: report once after the first batch of train steps that
  # reach the configured threshold. This catches: (a) compile not engaged,
  # (b) graphs failing to capture, (c) per-step recompile thrash.
        if self._compile_probe_steps_remaining > 0 and train_steps_done > 0:
            self._compile_probe_steps_remaining -= train_steps_done
            if self._compile_probe_steps_remaining <= 0:
                self._compile_probe.report(step_count=10)

  # Log throughput stats that aren't in TrainMetrics
        self.writer.add_scalar("train_avg/steps_per_s", float(train_steps_done / max(train_time_s, 1e-9)), self.step)
        self.writer.add_scalar("train_avg/samples_per_s", float(train_samples_seen / max(train_time_s, 1e-9)), self.step)
        self.writer.add_scalar("train_avg/opt_steps_per_s", float(train_steps_done / max(opt_step_time_s, 1e-9)) if opt_step_time_s > 0.0 else 0.0, self.step)
        return metrics

    @torch.no_grad()
    def eval_steps(self, buf: ReplayBuffer, *, batch_size: int, steps: int) -> TrainMetrics:
        """``steps`` SAMPLED batches. Not a ruler -- see :meth:`eval_full_pass`."""
        self.model.eval()
        return self._compute_metrics(buf=buf, batch_size=batch_size, steps=steps, tag="eval")

    @torch.no_grad()
    def eval_full_pass(self, buf: ReplayBuffer, *, batch_size: int) -> TrainMetrics:
        """Deterministic single pass over ``buf``: every row scored exactly once.

        Two evaluations of the same weights over the same rows return the same
        number, which ``eval_steps`` does not -- it resamples with replacement
        through the training sampler's rebalancing and priority weighting, and
        on the live 2000-row frozen holdout that gave `test_loss` a floor of
        sd 0.0522 nats with nothing to do with the model (docs/rl_loop_audit.md
        G14). ``steps`` has no counterpart here on purpose: the row count is
        the set's, not a budget.
        """
        self.model.eval()
        return self._compute_metrics(
            buf=buf, batch_size=batch_size, steps=0, tag="eval", full_pass=True,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Strip torch.compile's `_orig_mod.` segment before saving so the
        # checkpoint is wrap-agnostic; see strip_compile_prefix for why.
        state: dict[str, Any] = {
            "model": strip_compile_prefix(self.model.state_dict()),
            "opt": self.opt.state_dict(),
            "scheduler": self._scheduler.state_dict(),
            "step": self.step,
            "peak_lr": float(self._peak_lr),
            "fresh_rl_donor_provenance": self.fresh_rl_donor_provenance,
  # zclip's EMA is trained state, not configuration: without it every
  # restart re-enters the 25-step warmup during which the adaptive branch
  # cannot fire at all (`ZClip.step` returns before `_compute_clip_val`
  # while `initialized` is False), so the run drops into a hard-cap-only
  # regime and then re-converges the EMA from wherever warmup put it.
            "zclip": self.zclip_state_dict(),
            "grad_clip_mode": self.grad_clip_mode,
  # torch's global generators (dropout, sampling, any torch.rand in training):
  # restored only by a same-trial resume (`restore_checkpoint_torch_rng`).
            "torch_rng": torch_rng_state(),
  # Which scheduler class wrote `scheduler`: a cosine entry carries a superset
  # of the sqrt-release fields, so key sets alone cannot tell them apart.
            "scheduler_class": type(self._scheduler).__name__,
        }
  # ⚑ The NAMES behind `opt`'s integer indices. `Optimizer.state_dict()` keys
  # its `state` by position in the flattened `param_groups` order and records
  # nothing about WHICH parameter each slot belongs to, so a resume into a model
  # with a different parameter set has no way to tell a surviving parameter from
  # a shifted one. Recording the names makes the correspondence a stored fact
  # rather than an inference; `_donor_optimizer_param_names` reconstructs it from
  # `model` for checkpoints written before this key existed.
  # Record the name->slot assignment rather than leaving the loader to infer it.
  # ⚑ For `_ChainedOptimizer` this is written and can never be READ back: it
  # exposes `param_groups`, so the names here are correct, but its `state_dict()`
  # omits `param_groups`, so `_donor_optimizer_param_names` declines at its first
  # check. KEPT DELIBERATELY (2026-08-14) rather than suppressed -- the entry is
  # accurate, costs a list of strings, and the thing that makes it unusable is
  # that optimizer's state_dict shape, not this manifest. Suppressing it would
  # trade a true-but-unused record for a special case, and would silently start
  # lying the moment `_ChainedOptimizer.state_dict` learns to emit groups.
        opt_param_names = self._optimizer_param_names()
        if self._frozen_policy_anchor_identity is not None:
            from chess_anti_engine.policy_anchor_spec import CHECKPOINT_KEY

            state[CHECKPOINT_KEY] = self.frozen_policy_anchor_state()
        if opt_param_names is not None:
            state["opt_param_names"] = opt_param_names
        if self._model_config is not None:
            state["arch"] = self.model_arch()
        if self._swa_model is not None:
            state["swa_model"] = strip_compile_prefix(self._swa_model.state_dict())
  # Atomic write so workers polling for new checkpoints never see a partial
  # file (matches the export_swa path; previously diverged).
        mode = _checkpoint_output_mode(path)

        def write_checkpoint(tmp: Path) -> None:
            if mode is not None:
                # atomic_write exclusively created this owned, empty temporary.
                # Undo only umask filtering, never exceed the requested mode.
                tmp.chmod(mode)
            torch.save(state, str(tmp))

        atomic_write(path, write_checkpoint, mode=mode)

    # `policy_embedding.*` belongs here for the same reason as the relation weights:
    # zero-init, function-preserving, ADDED params. Without it, enabling the shared
    # policy adapter falls into the reinit path, which resets every moment AND the
    # scheduler AND skips `load_zclip_state` -- forcing the control arm to absorb an
    # identical boot shock just to stay comparable. Spliced, the embedding-ON arm
    # keeps its donor moments.
    #
    # This list is now the FALLBACK, not the primary path: `load` tries
    # `_remap_optimizer_state_by_param_name` first, which needs no allowlist and
    # also covers REMOVED parameters (dropping `policy_sf` or the standalone
    # `value_categorical` head) and add+remove in the same load. The positional
    # splice stays for donors whose slot names cannot be recovered -- no
    # `opt_param_names` manifest, no `model` payload, or a param-group layout
    # `_DecayGroupLayout` does not describe.
    #
    # ⚑ DECIDED, not overlooked (2026-08-14): this list is therefore UNREACHABLE
    # whenever names are recoverable, which on production is always. The name
    # path warm-starts ANY added parameter, not just these four. That is a real
    # behaviour change and it is the one we want -- measured base vs branch on a
    # non-allowlisted addition (`enable_policy_sf_head` off->on, 79 -> 86 slots):
    # the old code reinitialised the WHOLE optimizer at WARNING, losing all 79
    # donor moments to warm-start 7 new ones; the new code keeps the 79 and
    # leaves the 7 state-less. Keeping the list is not dead weight -- it still
    # governs the positional splice, which is the only path left for a donor
    # whose names cannot be recovered -- but it is no longer the gate on which
    # additions are permitted, and nothing should be added to it expecting it to
    # act as one.
    _FRESH_PARAM_NAME_SUFFIXES = (
        "dynamic_relation_weight",
        "policy_relation_weight",
        "policy_embedding.weight",
        "policy_embedding.bias",
    )

    @staticmethod
    def _wrap_agnostic_name(name: str) -> str:
        """The parameter's name with ``torch.compile``'s wrapper segment removed.

        Checkpoints are written wrap-agnostic, while a compiled trainer's
        ``named_parameters()`` reports ``_orig_mod.``-prefixed names for the very
        same parameter objects the optimizer holds — so every name-based path
        here has to normalise before it compares.

        ⚑ DELEGATES to ``strip_compile_prefix_from_name`` rather than restating
        the rule. It used to carry its own ``replace(..., 1)``, which made this
        the project's SECOND copy: independent review of PR #439 mutated it to
        ``removeprefix`` and the entire suite still passed, the only survivor of
        20 mutations. Equivalent in this function's actual domain today (these
        names are never nested), but that is a fact about today's inputs, and the
        divergence of exactly these two spellings is PR #267's J9 defect.
        """
        return strip_compile_prefix_from_name(name)

    def _optimizer_param_names(self) -> list[str] | None:
        """Wrap-agnostic parameter names in the optimizer's flattened order.

        Index ``i`` of the result names the parameter that
        ``self.opt.state_dict()["state"]`` keys under ``i``. None when a
        parameter in the optimizer is not one of the model's (nothing to name it
        with), which makes every name-based path decline rather than guess.
        """
        names = {
            id(param): self._wrap_agnostic_name(name)
            for name, param in self.model.named_parameters()
        }
        flat: list[str] = []
        for group in getattr(self.opt, "param_groups", []):
            for param in group["params"]:
                name = names.get(id(param))
                if name is None:
                    return None
                flat.append(name)
        return flat

    def _donor_optimizer_param_names(self, ckpt: Mapping[str, Any]) -> list[str] | None:
        """Recover the donor's per-optimizer-slot parameter names, or None.

        Prefers the ``opt_param_names`` manifest ``save`` now writes. For older
        checkpoints it RECONSTRUCTS the mapping from ``ckpt["model"]``:

        * ``state_dict()`` emits parameters in ``named_parameters()`` order
          (both walk modules in registration order), so the checkpoint's key
          order IS the donor's model order -- measured on the production config:
          496 keys, 481 trainable parameters, 34 (all non-persistent) buffers,
          the parameter subsequence equal to ``named_parameters()`` exactly.
        * Tied weights appear once per NAME in ``state_dict`` but once per
          TENSOR in ``named_parameters()`` (production ties one
          ``layer_smolgens.*.gen_weight.weight`` storage across 16 keys, which
          is why the parameter count is 63.08M and not 78.81M). Storage
          identity, not the name, decides which of them the optimizer holds.
        * ``decay_bucket_index`` then replays the very rule that BUILT the
          groups, using ``self._decay_group_layout`` recorded at construction.

        Every step above is an assumption about the donor, so the RECONSTRUCTED
        result is CHECKED before it is trusted: the replayed per-group counts
        must equal the donor's own. A mismatch -- a frozen parameter, a
        persistent buffer, a layout this cannot describe -- returns None, and the
        caller keeps its previous behaviour. A wrong mapping is worse than no
        mapping, so it must not be reachable by guessing.

        ⚑ Two limits of that check, both MEASURED (independent review
        2026-08-14), because an earlier version of this docstring overstated it:

        * **The manifest path never reaches the count check at all** -- it
          returns as soon as ``opt_param_names`` is present and the right length.
          That is correct (a recorded mapping is not an inference) but it means
          the guarantees below are about the RECONSTRUCTION only. A donor saved
          under ``matrix_optimizer_scope: mlp_out`` re-keys successfully onto an
          arm running ``block_all``; verified by execution.
        * A count check is not an identity check. It rejects a different
          ``matrix_optimizer_scope`` on THIS model only because the per-group
          counts happen to differ for all six supported scopes -- enumerated, and
          the only equal-count pairs are also equal-MEMBERSHIP pairs, so the
          rejection is incidental to the model, not structural. The load-bearing
          guard against a wrong mapping is the shape/name check in
          ``_remap_optimizer_state_by_param_name``, not this count.
        """
        opt_state = ckpt.get("opt")
        if not isinstance(opt_state, Mapping):
            return None
        donor_groups = opt_state.get("param_groups")
        if not isinstance(donor_groups, list) or not donor_groups:
            return None
        donor_sizes = [len(group.get("params", ())) for group in donor_groups]
        recorded = ckpt.get("opt_param_names")
        if (
            isinstance(recorded, list)
            and len(recorded) == sum(donor_sizes)
            and all(isinstance(name, str) for name in recorded)
        ):
            return [self._wrap_agnostic_name(name) for name in recorded]

        layout = self._decay_group_layout
        model_state = ckpt.get("model")
        if layout is None or not isinstance(model_state, Mapping) or not model_state:
            return None
        if len(donor_sizes) != len(self.opt.param_groups):
            return None
        buffer_names = {
            self._wrap_agnostic_name(name) for name, _ in self.model.named_buffers()
        }
        seen_storage: set[tuple[Any, ...]] = set()
        by_group: list[list[str]] = [[] for _ in donor_sizes]
        for raw_name, tensor in model_state.items():
            name = self._wrap_agnostic_name(str(raw_name))
            if not torch.is_tensor(tensor) or name in buffer_names:
                continue
            if tensor.numel():
  # Empty tensors can share a null data_ptr without being tied, so
  # they skip the dedup rather than collapse onto each other.
                identity = (
                    tensor.untyped_storage().data_ptr(),
                    tensor.storage_offset(),
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                )
                if identity in seen_storage:
                    continue
                seen_storage.add(identity)
            group_index = layout.bucket_to_group[
                decay_bucket_index(name, tensor, layout.hidden_filter)
            ]
            if not 0 <= group_index < len(by_group):
                return None
            by_group[group_index].append(name)
        if [len(names) for names in by_group] != donor_sizes:
            return None
        return [name for group_names in by_group for name in group_names]

    def _remap_optimizer_state_by_param_name(
        self,
        ckpt_opt: Mapping[str, Any],
        donor_names: Sequence[str],
        donor_model_state: Mapping[str, Any] | None,
    ) -> tuple[dict, str, int, int] | None:
        """Re-key a donor optimizer state dict onto THIS model's parameters, by name.

        Handles added, removed and simultaneously added-and-removed parameters
        in one load, which is the case ``_remap_optimizer_state_for_new_params``
        cannot express: it splices fresh slots in by POSITION, so it is defined
        only when the donor is shorter, and ``Trainer.load`` only ever called it
        then. A parameter REMOVED from the middle shifts every later index, so
        the untouched path would either raise (different count -> whole optimizer
        reinitialised, every donor moment lost) or -- at equal count -- silently
        hand one parameter's moments to another.

        Returns ``(state_dict, report, kept, changed)`` where ``changed`` is
        dropped + fresh, so the caller can WARN on a mass turnover instead of
        printing a line that differs from a healthy one only in its digits.
        ⚑⚑ THE TWO DECLINE KINDS ARE NOT INTERCHANGEABLE, AND CONFUSING THEM IS
        EXACTLY HOW THE POSITIONAL-FALLBACK DEFECT COMES BACK. ``None`` means
        "not applicable, the caller's positional load is CORRECT here"; the
        exception means "the mapping is WRONG, and loading by position would
        install some other parameter's moments". Anything moved from the second
        list to the first re-opens that defect silently -- the load would
        succeed, be correctly shaped, step, and be wrong.

        **Returns None** -- no re-keying is called for, positional is safe:

        * the group count differs, or the live name list is unavailable or
          disagrees in length with the live parameter count;
        * a name occurs twice on either side, or the donor's slot-id count
          disagrees with its name count (nothing to key on);
        * the donor's ``state`` is not a mapping;
        * the mapping is the identity, i.e. an ordinary resume. Declining there
          keeps the common path byte-identical to before this method existed.

        **Raises** :class:`UntrustedOptimizerStateError` -- the recovered
        mapping is untrustworthy, so the INDEX order must not be trusted either:

        * a donor slot id occurs twice, so the slot -> name correspondence is
          not one-to-one and would collapse under ``dict(zip(...))``;
        * a recovered name is not a key of the donor's own model payload --
          the names are supposed to BE those keys, so a miss is proof the
          mapping is wrong, NOT a slot to skip. Skipping was how a stale
          manifest installed an EMPTY optimizer state successfully;
        * a donor moment's shape disagrees with the donor tensor the name maps
          to, which means the recovered mapping is WRONG -- the one outcome that
          must never be acted on. Only 0-dim tensors (step counters) are exempt;
          an ndim disagreement is evidence, not an exemption.

        Removed parameters' state is dropped whole; added parameters get no
        entry at all, so the optimizer initialises them on their first step.
        Partial entries are never produced: ``AuroraWithAuxAdam`` decides whether
        to initialise by probing ONE key per group (``momentum_buffer`` for the
        Aurora matrix group, ``exp_avg`` for the AdamW aux groups), so a
        half-populated entry is worse than an absent one.
        """
        groups_ckpt = ckpt_opt.get("param_groups", [])
        groups_new = self.opt.param_groups
        if not isinstance(groups_ckpt, list) or len(groups_ckpt) != len(groups_new):
            return None
        live_names = self._optimizer_param_names()
        if live_names is None or len(live_names) != sum(len(g["params"]) for g in groups_new):
            return None
  # ⚑ TWO DIFFERENT FAILURES, and they are deliberately NOT merged. Reviewed and
  # decided 2026-08-16 (independent review of PR #439, F5).
  #
  # LIVE names duplicated -> `return None`, and that is right: the LIVE model is
  # this process's own `named_parameters()`, so a repeat means two parameters
  # genuinely share a name and no name-keyed mapping can address them. The donor
  # file is not implicated, its index order is as good as it ever was, and the
  # positional load the caller falls back to is the correct behaviour.
  #
  # DONOR names duplicated -> a CORRUPT MANIFEST, the same category the duplicate
  # slot-id check below RAISES on. By this method's own argument a corrupt donor
  # cannot establish that its index order is trustworthy.
        if len(set(live_names)) != len(live_names):
            return None
        if len(set(donor_names)) != len(donor_names):
            raise UntrustedOptimizerStateError(
                f"donor optimizer manifest repeats a parameter name "
                f"({len(donor_names)} names, {len(set(donor_names))} distinct); "
                "the name -> slot mapping is not one-to-one and the donor's own "
                "index order cannot be trusted either"
            )
        donor_slot_ids: list[Any] = []
        for group in groups_ckpt:
            donor_slot_ids.extend(group.get("params", ()))
        if len(donor_slot_ids) != len(donor_names):
            return None
  # Duplicate slot ids would collapse under `dict(zip(...))`, silently mapping
  # one id to whichever name came last. `strict=True` cannot see it -- the two
  # sequences are the same LENGTH -- so check distinctness explicitly.
        if len(set(donor_slot_ids)) != len(donor_slot_ids):
            raise UntrustedOptimizerStateError(
                f"donor param_groups repeat a slot id ({len(donor_slot_ids)} slots, "
                f"{len(set(donor_slot_ids))} distinct); the slot -> name mapping is "
                "not one-to-one"
            )
  # NOT a distrust decline: the live and donor names agree, so this is an
  # ordinary resume with nothing to re-key, and the positional load the caller
  # falls back to is the CORRECT behaviour rather than a hazard.
        if list(live_names) == list(donor_names):
            return None
        name_of_slot = dict(zip(donor_slot_ids, donor_names, strict=True))
        donor_state = ckpt_opt.get("state", {})
        if not isinstance(donor_state, Mapping):
            return None
  # ⚑ The mapping is an inference until this passes. Every moment tensor a
  # donor slot carries must fit the DONOR tensor its recovered name points
  # at; an off-by-N slot walk fails here instead of installing a
  # plausible-looking, non-empty, wrong optimizer state.
        if donor_model_state:
            for slot_id, entry in donor_state.items():
                name = name_of_slot.get(slot_id)
  # ⚑⚑ A recovered name that is NOT a key of the donor's own model payload is
  # PROOF the mapping is wrong -- the names are supposed to BE those keys.
  # Skipping the slot instead (the original `continue`) turned a whole-mapping
  # failure into a silent one: a stale `opt_param_names` manifest, e.g. after a
  # module rename, misses on EVERY slot, `state_remap` comes out empty, and an
  # EMPTY optimizer state installs successfully -- "0 kept, N dropped, N fresh"
  # with no warning, while `optimizer_state_loaded` stays True so the scheduler
  # and zclip are restored on top of a wiped optimizer. That is precisely the
  # wipe this method exists to prevent, relocated from a WARNING into the quiet
  # channel. Found by independent review 2026-08-14.
  #
  # ⚑ WHAT CAN ACTUALLY TRIP THIS -- and the answer is "nothing in the tree
  # today", which is the state we worked to reach, NOT evidence it is useless.
  # BOTH operands of the predicate below are read out of the SAME checkpoint:
  # the name comes from that file's `opt_param_names`, the membership test is
  # against that file's `model` payload. The LIVE model appears nowhere in it.
  # So a rename BETWEEN save and load cannot fire it -- one `save` wrote both
  # sides, both carry the OLD name, they still agree with each other, and the
  # renamed parameter simply falls out of `new_index_of_name` as an ordinary
  # `dropped`. (Two earlier revisions of this comment got this wrong in two
  # different directions; the third was falsified BY EXECUTION in independent
  # review, arm "rename in manifest AND payload" -> accepted, `85 kept, 1
  # dropped, 1 fresh`, no raise. Only "manifest renamed alone" raises.)
  #
  # The trigger is therefore ONE shape and only one: a checkpoint whose manifest
  # and payload were written by DIFFERENT code -- an external tool that rewrites
  # one side and leaves the other. `Trainer.save` is the sole in-tree writer of
  # `opt_param_names`, and TWO scripts rewrote the payload while leaving the
  # manifest: `scripts/reinit_value_heads.py` (fixed in PR #427) and
  # `scripts/shrink_ffn_checkpoint.py` (fixed here -- independent review of
  # #439 found this comment claimed the first was "the last tool", which was
  # false the moment it was written). ⇒ **this guard is defence in depth against
  # a FUTURE such tool. Do not delete it on finding that nothing produces its
  # input today** -- the class has now produced two instances, and both were
  # harmless only because a separate caller-side accident (no `opt` in the file
  # ⇒ the manifest is never read) stopped them short. That is a property of the
  # caller, not of the producers.
  #
  # Not the reason a self-consistent save is safe, though it reads like one:
  # `save` putting both sides through the identical `.replace("_orig_mod.",
  # "", 1)` shows only that the NORMALISATION introduces no discrepancy. The
  # property actually required is that the optimizer-held `named_parameters()`
  # names are a SUBSET of the `state_dict()` keys -- which holds because nothing
  # in the package overrides `state_dict`/`_save_to_state_dict` on an
  # `nn.Module` and `save` writes the payload unfiltered. Measured on the live
  # arm-B donor: 479 manifest names, 0 misses against 494 payload keys.
                if name is None or name not in donor_model_state:
                    raise UntrustedOptimizerStateError(
                        f"donor optimizer slot {slot_id!r} resolves to "
                        f"{name!r}, which is not a tensor in the donor model "
                        "payload; the recovered name mapping is unreliable"
                    )
                donor_tensor = donor_model_state[name]
                if not torch.is_tensor(donor_tensor) or not isinstance(entry, Mapping):
                    continue
                for value in entry.values():
  # 0-dim tensors are step counters, which carry no shape relationship to the
  # parameter. EVERY other tensor in an entry is per-element, so compare shapes
  # outright: an ndim DISAGREEMENT is the strongest evidence the mapping is
  # wrong, and the previous `value.dim() == donor_tensor.dim()` guard waved
  # exactly that case through.
                    if (
                        torch.is_tensor(value)
                        and value.dim() != 0
                        and tuple(value.shape) != tuple(donor_tensor.shape)
                    ):
                        raise UntrustedOptimizerStateError(
                            f"donor optimizer slot {slot_id!r} claims to be "
                            f"{name!r}, but carries a moment tensor of shape "
                            f"{tuple(value.shape)} against that parameter's "
                            f"{tuple(donor_tensor.shape)}; the slot walk is "
                            "off and the mapping cannot be trusted"
                        )

  # ⚑ THE RECONSTRUCTION BELOW EMITS EXACTLY {state, param_groups}. Any other
  # top-level key the donor carries is therefore DROPPED, silently, and the only
  # signal is whatever the consumer does when it finds it missing. Today that is
  # `SODAWeightDecayWrapper`'s `soda_anchors`: losing it makes its
  # `load_state_dict` raise for every marked parameter, and the generic handler
  # then cold-starts the WHOLE optimizer and skips the donor scheduler/ZClip
  # while blaming the model layout.
  #
  # Checked STRUCTURALLY rather than by testing `weight_decay_mode == "soda"`:
  # the hazard is "this re-key cannot carry that key", which is true of the next
  # wrapper too, and a mode-name test would not see it. Reached only after the
  # identical-names early return above, so an ORDINARY resume -- SODA included --
  # never comes here and keeps carrying its anchors through the positional load.
        unsupported = sorted(set(ckpt_opt) - {"state", "param_groups"})
        if unsupported:
            raise UnsupportedWarmStartError(
                f"the donor optimizer state carries top-level key(s) {unsupported} "
                "that the name-based re-key cannot reconstruct, and this warm "
                "start changes parameter names so the re-key is required. Most "
                "likely `weight_decay_mode: soda` (SODAWeightDecayWrapper adds "
                "`soda_anchors`). That combination is NOT supported by the "
                "warm-start path -- see UnsupportedWarmStartError. Production "
                "(`aurora` + `mlp_out`, no `weight_decay_mode`) never reaches this"
            )
        new_index_of_name = {name: index for index, name in enumerate(live_names)}
        state_remap = {
            slot_id: new_index_of_name[name]
            for slot_id, name in name_of_slot.items()
            if name in new_index_of_name
        }
        out_groups: list[dict] = []
        next_index = 0
        for g_new, g_ckpt in zip(groups_new, groups_ckpt, strict=True):
            out_group = {k: v for k, v in g_ckpt.items() if k != "params"}
            out_group["params"] = list(range(next_index, next_index + len(g_new["params"])))
            next_index += len(g_new["params"])
            out_groups.append(out_group)
        remapped = {
            "state": {
                state_remap[slot_id]: entry
                for slot_id, entry in donor_state.items()
                if slot_id in state_remap
            },
            "param_groups": out_groups,
        }
        donor_set, live_set = set(donor_names), set(live_names)
        kept = len(donor_set & live_set)
        dropped = len(donor_set - live_set)
        fresh = len(live_set - donor_set)
        report = f"{kept} kept, {dropped} dropped, {fresh} fresh"
        return remapped, report, kept, dropped + fresh

    def _remap_optimizer_state_for_new_params(self, ckpt_opt: dict) -> dict | None:
        """Remap a donor optimizer state dict around newly added parameters.

        Warm-starting a dynamic-relations model from a checkpoint without
        those (zero-init) parameters leaves the donor param groups one or two
        entries short; ``Optimizer.load_state_dict`` then raises on the group
        size mismatch and the caller's fallback would reinitialize ALL
        moments + the scheduler. Instead, splice fresh (state-less) slots in
        at the new parameters' positions so every donor moment lands on the
        parameter it belongs to. Returns None when the mismatch isn't
        explained by exactly the known fresh parameters (caller falls back
        to the existing reinit path).

        Order assumption: within each param group, the donor's parameters
        appear in the SAME relative order as the new model's non-fresh
        parameters -- true as long as fresh params are only APPENDED to the
        module registration order (the relation weights register after the
        trunk). A refactor that moves them earlier would silently splice
        donor moments onto the wrong slots; the per-group length check
        below cannot catch reordering.
        """
        fresh_ids = {
            id(param)
            for name, param in self.model.named_parameters()
            if name.endswith(self._FRESH_PARAM_NAME_SUFFIXES)
        }
        groups_ckpt = ckpt_opt.get("param_groups", [])
        groups_new = self.opt.param_groups
        if not fresh_ids or len(groups_ckpt) != len(groups_new):
            return None
        state_remap: dict[int, int] = {}
        out_groups: list[dict] = []
        new_idx = 0
        for g_new, g_ckpt in zip(groups_new, groups_ckpt, strict=True):
            ckpt_params = list(g_ckpt.get("params", []))
            n_fresh = sum(1 for param in g_new["params"] if id(param) in fresh_ids)
            if len(g_new["params"]) != len(ckpt_params) + n_fresh:
                return None
            donor_iter = iter(ckpt_params)
            new_param_ids: list[int] = []
            for param in g_new["params"]:
                if id(param) not in fresh_ids:
                    state_remap[next(donor_iter)] = new_idx
                new_param_ids.append(new_idx)
                new_idx += 1
            out_group = {k: v for k, v in g_ckpt.items() if k != "params"}
            out_group["params"] = new_param_ids
            out_groups.append(out_group)
        return {
            "state": {
                state_remap[k]: v
                for k, v in ckpt_opt.get("state", {}).items()
                if k in state_remap
            },
            "param_groups": out_groups,
        }

    def _snapshot_param_group_hparams(self) -> list[dict[str, Any]]:
        """Copy every config-derived key out of the live optimizer groups."""
        return [
            {
                key: value
                for key, value in group.items()
                if key not in _CHECKPOINT_OWNED_GROUP_KEYS
            }
            for group in self.opt.param_groups
        ]

    def _reapply_configured_param_group_hparams(self) -> None:
        """Restore this run's configured param-group hyperparameters after a load.

        ``torch.optim.Optimizer.load_state_dict`` does not merge group
        hyperparameters — it REPLACES each live group dict with the
        checkpoint's, keeping only ``params``. So every construction-time group
        key is inherited from whatever checkpoint the run happens to resume
        from, and the config value is silently discarded.

        LR amplitudes are reconciled separately after scheduler restore; the
        aurora polar knobs are also re-pushed by _apply_lr_gamma_weights
        every iteration.
        ``weight_decay`` had no such path, which is how ``matrix_weight_decay:
        0`` sat in the yaml for seven weeks while the live Aurora group ran at
        ``1e-4`` — a config key that could not be changed (rl_loop_audit I13).
        ``aurora_uw_floor`` and the SODA marker keys are in the same class.

        Re-applying the whole snapshot (rather than special-casing
        ``weight_decay``) means any future construction-time group key is
        covered automatically. ``_CHECKPOINT_OWNED_GROUP_KEYS`` is the
        deliberate exception list: schedule phase and per-group counters must
        come from the checkpoint, not from config.
        """
        configured = getattr(self, "_configured_param_group_hparams", None)
        if not configured:
            return
        log = logging.getLogger(__name__)
        groups = self.opt.param_groups
        if len(groups) != len(configured):
            log.warning(
                "Optimizer has %d param group(s) after restore but %d were "
                "configured — skipping the configured-hyperparameter "
                "re-application (rl_loop_audit I13)",
                len(groups), len(configured),
            )
            return
        for idx, (group, hparams) in enumerate(zip(groups, configured, strict=True)):
            for key in (AUX_OPTIMIZER_KEY, "momentum_decay", AURORA_WIDE_POLAR_KEY):
  # Present only when the setting is on, so "off" is re-applied by removing it.
                if key not in hparams and group.pop(key, None) is not None:
                    log.info("Restore switched optimizer group %d %s on; re-applying the configured off", idx, key)
            for key, value in hparams.items():
                if _scalar_hparam_differs(group.get(key), value):
                    log.info(
                        "Restore overwrote optimizer group %d %s (%r); "
                        "re-applying the configured %r",
                        idx, key, group.get(key), value,
                    )
            group.update(hparams)

    def _reapply_configured_lr_ratios(self) -> None:
        """Apply constructor group ratios without resetting the restored LR phase.

        set_peak_lr rescales every group uniformly, so it cannot repair a
        donor's matrix multiplier. Rebase individual amplitudes at the donor's
        peak first; the caller can then change the overall peak as usual.
        """
        ratios = self._configured_param_group_lr_ratios
        groups = self.opt.param_groups
        if len(ratios) != len(groups):
            return
        old_bases = self._resolve_old_bases(len(groups))
        new_bases = [float(self._peak_lr) * ratio for ratio in ratios]
        scheduler: Any = self._scheduler
        last_lrs = list(getattr(scheduler, "_last_lr", []))
        for idx, (group, old_base, new_base) in enumerate(zip(groups, old_bases, new_bases, strict=True)):
            if math.isclose(old_base, new_base, rel_tol=1e-12, abs_tol=0.0):
                new_bases[idx] = old_base
                continue
            if idx < len(last_lrs):
                last_lrs[idx] = float(last_lrs[idx]) * (new_base / old_base) if old_base > 0.0 else new_base
            if "initial_lr" in group:
                group["initial_lr"] = (
                    float(group["initial_lr"]) * (new_base / old_base) if old_base > 0.0 else new_base
                )
            if (
                isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts)
                and self.step >= self._warmup_steps
            ):
                # Cosine's floor is absolute: scaling the old LR would scale
                # eta_min too. Evaluate the restored phase at the new base.
                scale = (1.0 + math.cos(math.pi * scheduler.T_cur / scheduler.T_i)) / 2.0
                active_lr = scheduler.eta_min + (new_base - scheduler.eta_min) * scale
                group["lr"] = active_lr
                if idx < len(last_lrs):
                    last_lrs[idx] = active_lr
            else:
                self._rescale_active_lr_for_group(
                    group, old_base=old_base, new_base=new_base,
                    scheduler_last_lr_for_group=float(last_lrs[idx]) if idx < len(last_lrs) else None,
                )
        scheduler.base_lrs = list(new_bases)
        if hasattr(scheduler, "_last_lr"):
            scheduler._last_lr = last_lrs

    def load(self, path: Path, *, exact_resume: bool = False) -> None:
        from chess_anti_engine.model import (
            check_loop_arch,
            load_state_dict_tolerant,
            migrate_optimizer_input_plane_state,
            reset_mismatched_optimizer_state,
        )

        # Trainer checkpoints include optimizer/scheduler/RNG pickles, so resume needs the
        # full trusted checkpoint payload rather than PyTorch's weights-only loader.
        self.last_load_report = None
        self._checkpoint_torch_rng = None
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        check_loop_arch(ckpt.get("arch"), self.model)
        if exact_resume and ckpt.get("grad_clip_mode", "zclip") != self.grad_clip_mode:
            raise ValueError("exact resume requires identical grad_clip_mode")
        self.fresh_rl_donor_provenance = ckpt.get("fresh_rl_donor_provenance")
        if exact_resume:
            # Fixed-epoch restart must refuse the warm-start loader's deliberate
            # partial-model and cold-optimizer fallbacks. Its run spec already
            # pins the architecture and code, so every trained state must fit.
            self.model.load_state_dict(
                align_compile_prefix(ckpt["model"], reference=self.model.state_dict()),
                strict=True,
            )
            self.opt.load_state_dict(ckpt["opt"])
            self._scheduler.load_state_dict(ckpt["scheduler"])
            self._peak_lr = float(ckpt["peak_lr"])
            if not self.load_zclip_state(ckpt["zclip"]):
                raise ValueError("exact resume could not restore ZClip state")
            if self._swa_model is None:
                if "swa_model" in ckpt:
                    raise ValueError("exact resume checkpoint has unexpected SWA state")
            else:
                self._swa_model.load_state_dict(
                    align_compile_prefix(
                        ckpt["swa_model"], reference=self._swa_model.state_dict(),
                    ),
                    strict=True,
                )
            self.step = int(ckpt["step"])
            self.writer.add_scalar("zclip/restored", 1.0, self.step)
            self.last_load_report = CheckpointLoadReport(
                payload_keys=frozenset(str(k) for k in ckpt),
                model_missing=(), model_shape_skipped=(), model_unexpected=(),
                optimizer_restored=True, scheduler_restored=True,
                swa_expected=self._swa_model is not None,
                swa_restored=self._swa_model is not None,
                torch_rng_recorded="torch_rng" in ckpt,
            )
            self._checkpoint_torch_rng = ckpt.get("torch_rng")
            return
        model_report = load_state_dict_tolerant(self.model, ckpt["model"], label="resume")
        fresh_opt_state = self.opt.state_dict()
        fresh_scheduler_state = self._scheduler.state_dict()
        optimizer_state_loaded = True
        optimizer_slots_reset: tuple[str, ...] = ()
        try:
            opt_state = ckpt["opt"]
            n_ckpt_params = sum(len(g.get("params", ())) for g in opt_state.get("param_groups", []))
            n_model_params = sum(len(g["params"]) for g in self.opt.param_groups)
  # ⚑ NAME-based first, and NOT gated on the direction of the count change.
  # `n_ckpt_params < n_model_params` only ever admitted parameter ADDITIONS;
  # a warm start that also REMOVES parameters (arm B: policy_embedding +2,
  # value_categorical -6, value_categorical_coupled +2, 481 -> 479) made the
  # test false, so the splice never ran, `load_state_dict` raised on the group
  # size, and the handler below threw away EVERY donor moment at WARNING level
  # inside a Ray actor. A removal also shifts every later index, so an
  # equal-count relayout (+2/-2) would have been accepted and silently
  # mis-associated -- which is why this runs on every resume, not just on a
  # count mismatch. It declines on an ordinary resume, leaving that path
  # untouched.
            by_name = None
            donor_names = self._donor_optimizer_param_names(ckpt)
            if donor_names is not None:
                by_name = self._remap_optimizer_state_by_param_name(
                    opt_state, donor_names, ckpt.get("model"),
                )
            if by_name is not None:
                opt_state, remap_report, kept, changed = by_name
  # print, not logging.info: the Ray actor has no logging handler, so INFO is
  # dropped (measured 2026-08-12: zero INFO records in arm A's 2,494-line log)
  # and a successful re-key would be silent while only the WARNINGs below are
  # loud. Same channel as the tolerant-load report. ⚑ Rationale inlined rather
  # than cross-referenced: it used to say "see the splice message below", and
  # that message is a `logging.info` on this branch, so the pointer contradicted
  # itself. Don't reintroduce the cross-reference — the two call sites are free
  # to disagree, and this note has to stand on its own.
                print(
                    "[resume] Re-keyed the donor optimizer state onto this "
                    f"model's parameters by name ({remap_report})"
                )
  # ⚑ A healthy warm start moves a handful of parameters: arm B was
  # "475 kept, 6 dropped, 4 fresh". A mass turnover is the signature of a
  # mapping that is wrong in a way the shape guard could not see, and on the
  # `print` channel alone it reads exactly like the healthy line -- same words,
  # different digits, and nobody diffs digits in a log. Anything past a tenth of
  # the live slots is louder than INFO so it survives the Ray actor's handler-
  # less logger, which drops INFO outright
  # (see `server_info_logs_are_discarded_by_uvicorn` for the same failure mode).
  # ⚑ "changed" is `dropped + fresh`, and those count DIFFERENT SIDES: dropped is
  # donor-side (names the live model no longer has), fresh is live-side (names the
  # donor never had). Their sum is therefore NOT a subset of the live parameters
  # and can legitimately EXCEED `n_model_params` -- a donor and a live model that
  # share no names at all give `changed == len(donor) + len(live)`. The old
  # wording, "changed %d of %d parameters" against the live-only denominator,
  # could print "changed 958 of 479", which reads as a corrupted counter and
  # invites the reader to distrust the instrument instead of the load. Report it
  # as a turnover COUNT against the live size, never as a fraction of it.
                if changed > max(1, n_model_params // 10):
                    logging.getLogger(__name__).warning(
                        "[resume] name-based optimizer remap turned over %d slot(s) "
                        "(%s) against %d live parameters, keeping only %d donor "
                        "moment set(s). A warm start normally touches a few; this "
                        "many means the recovered name mapping may be wrong. Verify "
                        "the donor's parameter names before trusting the restored "
                        "moments.",
                        changed, remap_report, n_model_params, kept,
                    )
  # ⚑ There is deliberately NO `elif kept == 0:` companion here, and it is not
  # an oversight -- it was written, and it was UNREACHABLE. `kept == 0` forces
  # `dropped == len(donor)` and `fresh == len(live)`, hence
  # `changed >= n_model_params`, which always exceeds `n_model_params // 10`, so
  # the branch above already fired. Brute-forced over
  # n_model in [0,599] x n_donor in [0,599]: THREE reachable cases --
  # (0,0), (0,1) and (1,0). An earlier revision of this comment claimed exactly
  # one, (1,0); that scan started at n_model=1 and so could not see the two
  # n_model=0 cases. All three need a model with at most one optimizer slot, and
  # production carries 481. Corrected by independent review 2026-08-14, which
  # re-ran the enumeration over the full domain instead of trusting the note.
  # Found by independent
  # review 2026-08-14 -- a guard that cannot fire, added in a change about
  # guards that cannot fire.
            elif n_ckpt_params < n_model_params:
                remapped = self._remap_optimizer_state_for_new_params(opt_state)
                if remapped is not None:
                    # print, not logging.info: the Ray actor has no handler, so
                    # INFO is dropped and a successful splice would be silent
                    # while only the reinit WARNING below is loud (audit
                    # 2026-08-12). Same channel as the tolerant-load report.
                    print(
                        "[resume] Spliced "
                        f"{n_model_params - n_ckpt_params} fresh parameter "
                        "slot(s) into the donor optimizer state "
                        "(zero-init warm start)"
                    )
                    opt_state = remapped
            self.opt.load_state_dict(opt_state)
  # torch restores moment tensors without shape validation, so a v1
  # checkpoint under a v2_threats model would crash at the first
  # opt.step() instead of here. Pad the input-plane columns to match.
            migrated = migrate_optimizer_input_plane_state(self.opt)
            if migrated:
                logging.getLogger(__name__).info(
                    "Zero-padded %d optimizer state tensor(s) for the "
                    "v1 -> v2_threats input-plane migration", migrated,
                )
  # ⚑ THE GENERAL CASE, and it must run AFTER the v1-plane pad above (which
  # REPAIRS a mismatch this sweep would otherwise discard). The param-count
  # check on the way in cannot see a warm start that changes a SHAPE without
  # changing the count -- e.g. aux_policy_head_dim re-widening
  # policy_soft/policy_sf q/k -- so load_state_dict "succeeds" and the first
  # opt.step() crashes OUTSIDE this try. Drop what no longer fits, loudly.
  # ⚑ ...but the sweep reads the FLAT `{state, param_groups}` view, and
  # `_ChainedOptimizer` does not have one: its state lives in its children while
  # the outer `state` stays empty (documented at its construction site, which is
  # also why `_decay_group_layout` is None there). The sweep would report zero
  # drops and leave donor-shaped moments under the resized q/k -- exactly the
  # `aux_policy_head_dim` case above -- until the first CHILD step crashes.
  # Refuse instead of sweeping a view that cannot see the state.
  #
  # ⚑⚑ GATED ON AN ACTUAL SHAPE CHANGE, NOT ON THE OPTIMIZER TYPE. An earlier
  # revision tested only `isinstance(..., _ChainedOptimizer)`, which turned every
  # ORDINARY chained resume -- identical config, nothing resized, 172/172 donor
  # moments restored correctly -- into a full cold start that also skipped the
  # donor scheduler and ZClip. That is a regression against working behaviour,
  # and the message was FALSE in the case it fired on: it asserted moments sat
  # "under tensors this warm start resized" when nothing had been. Found by
  # delta review of `051210c08`.
  #
  # ⚑ The reason it survived my own tests is worth keeping: the production
  # negative control ran `aurora`/`mlp_out`, which is the right control FOR
  # PRODUCTION and structurally blind to this guard, whose entire domain is
  # `soap`. A negative control has to run in the GUARD's domain or it cannot
  # reach the guard at all and passes for the wrong reason. The tell was already
  # in the suite: the SODA test had an ordinary-resume control and this one did
  # not. That asymmetry WAS the defect.
  #
  # Compared donor-side, because it is the donor's stored shapes the child
  # optimizers' moments were built against; an ADDED parameter is absent from
  # the payload, is not a resize, and is the splice path's business, not this
  # sweep's.
            donor_model = ckpt.get("model") or {}
            resized = [
                name
                for name, param in self.model.named_parameters()
                if torch.is_tensor(
                    donor := donor_model.get(self._wrap_agnostic_name(name))
                )
                and tuple(donor.shape) != tuple(param.shape)
            ]
            if resized and isinstance(_unwrap_optimizer(self.opt), _ChainedOptimizer):
                raise UnsupportedWarmStartError(
                    "this run's optimizer is a _ChainedOptimizer (`optimizer: "
                    "soap` with a non-default `matrix_optimizer_scope`), whose "
                    "state lives in its child optimizers, and this warm start "
                    f"resizes {len(resized)} parameter(s) ({', '.join(resized[:4])}"
                    f"{', ...' if len(resized) > 4 else ''}). "
                    "reset_mismatched_optimizer_state sweeps the outer flat view "
                    "and would report NOTHING while leaving donor-shaped moments "
                    "under those tensors, crashing at the first CHILD step. That "
                    "combination is NOT supported by the warm-start path -- see "
                    "UnsupportedWarmStartError. An ordinary chained resume, which "
                    "resizes nothing, is unaffected. Production (`aurora` + "
                    "`mlp_out`) never reaches this"
                )
            reset = reset_mismatched_optimizer_state(
                self.opt,
                param_names={id(p): n for n, p in self.model.named_parameters()},
            )
            # Entries read 'name (shape) <- stale ...'; the report keeps the name.
            optimizer_slots_reset = tuple(str(r).split(" ", 1)[0] for r in reset)
            if reset:
                logging.getLogger(__name__).warning(
                    "Dropped donor optimizer state for %d parameter(s) whose "
                    "shape changed in this warm start; they restart at zero "
                    "moments / step 0: %s", len(reset), "; ".join(reset),
                )
        except UnsupportedWarmStartError as exc:
  # ⚑ Its own handler, above the generic one, so the message names the CONFIG
  # COMBINATION instead of the generic "incompatible with new model layout",
  # which is a misattribution: the layout is fine, the warm-start path does not
  # cover this optimizer. End state is the same cold start -- the point is that
  # the operator is told which knob to change, and that removing the guard is a
  # visible change rather than a silent return to wrong moments.
            optimizer_state_loaded = False
            logging.getLogger(__name__).warning(
                "REFUSING to warm-start this optimizer: %s. The optimizer "
                "cold-starts at zero moments and the donor scheduler/ZClip state "
                "is NOT restored. This is deliberate: the alternative is an "
                "optimizer holding moments that belong to other tensors, which "
                "no downstream instrument can detect.",
                exc,
            )
            self.opt.load_state_dict(fresh_opt_state)
            self._scheduler.load_state_dict(fresh_scheduler_state)
            self.reset_optimizer_reference_weights()
        except UntrustedOptimizerStateError as exc:
  # ⚑ REFUSE the positional fallback rather than take it. Reaching the generic
  # handler below would be enough to cold-start, but this branch exists so the
  # message says WHY, and so that deleting it is a visible change rather than a
  # silent reversion to `self.opt.load_state_dict(opt_state)` by index.
            optimizer_state_loaded = False
            logging.getLogger(__name__).warning(
                "REFUSING to load the donor optimizer state by position: %s. "
                "The optimizer cold-starts at zero moments. This is deliberate: "
                "optimizer state is keyed by index into the flattened "
                "param_groups order, so a positional load under an untrusted "
                "name mapping gives each parameter ANOTHER parameter's moments "
                "-- non-empty, correctly shaped, and undetectable downstream.",
                exc,
            )
            self.opt.load_state_dict(fresh_opt_state)
            self._scheduler.load_state_dict(fresh_scheduler_state)
            self.reset_optimizer_reference_weights()
        except (ValueError, KeyError, RuntimeError) as exc:
            optimizer_state_loaded = False
            logging.getLogger(__name__).warning(
                "Optimizer state incompatible with new model layout, "
                "reinitialising optimizer: %s", exc,
            )
            self.opt.load_state_dict(fresh_opt_state)
            self._scheduler.load_state_dict(fresh_scheduler_state)
            self.reset_optimizer_reference_weights()
  # Both branches above went through Optimizer.load_state_dict, which
  # replaces every group's hyperparameters wholesale. Put this run's
  # configured values back (rl_loop_audit I13).
        self._reapply_configured_param_group_hparams()
        scheduler_state_loaded = False
        scheduler_problem = ""
        if "scheduler" in ckpt and optimizer_state_loaded:
            live_class = type(self._scheduler).__name__
            scheduler_problem, scheduler_warning = scheduler_payload_problem(
                ckpt["scheduler"], fresh_scheduler_state,
                saved_class=ckpt.get("scheduler_class"), live_class=live_class,
            )
            if scheduler_warning:
                logging.getLogger(__name__).warning("%s", scheduler_warning)
                print(f"[trainer] WARNING: {scheduler_warning}", flush=True)
            try:
                self._scheduler.load_state_dict(ckpt["scheduler"])
                scheduler_state_loaded = True
                if not scheduler_problem:
                    # Both scheduler classes accept a partial mapping silently
                    # (constructor defaults / a no-op update), so the proof of a
                    # restore is the loaded state equalling the saved one.
                    loaded = self._scheduler.state_dict()
                    differs = sorted(
                        k for k in scheduler_position_fields(live_class, fresh_scheduler_state)
                        if loaded.get(k) != ckpt["scheduler"].get(k)
                    )
                    if differs:
                        scheduler_problem = (
                            f"the loaded scheduler state differs from the saved one in {differs}"
                        )
            except (ValueError, KeyError, RuntimeError) as exc:
                logging.getLogger(__name__).warning(
                    "Scheduler state incompatible with current optimizer layout, "
                    "reinitialising scheduler: %s", exc,
                )
                self._scheduler.load_state_dict(fresh_scheduler_state)
  # A rejected donor restores the pre-load optimizer and scheduler snapshots.
  # Keep their peak too: a donor peak would make the next set_peak_lr call
  # rescale fresh bases by configured_peak / donor_peak, for either value of
  # rescale_current. Accepted optimizer state still adopts its donor peak.
        if optimizer_state_loaded:
            if "peak_lr" in ckpt:
                self._peak_lr = float(ckpt["peak_lr"])
            else:
                self._peak_lr = self._reference_lr_from_bases()
  # Gated on `optimizer_state_loaded` for the same reason the scheduler is:
  # that branch only fails when the model's parameter layout no longer
  # matches the donor's, and an EMA of gradient norms taken over a
  # DIFFERENT set of parameters is not a description of this run's
  # gradients. Fresh warmup is the honest state there.
        zclip_restored = False
        if optimizer_state_loaded:
            zclip_restored = self.load_zclip_state(ckpt.get("zclip"))
        else:
            logging.getLogger(__name__).info(
                "zclip: not restoring the adaptive EMA -- the optimizer state "
                "was reinitialised for a new parameter layout, so the "
                "checkpoint's gradient-norm statistics describe a different "
                "model. Starting a fresh EMA warmup",
            )
        swa_restored = False
        if "swa_model" in ckpt and self._swa_model is not None:
            try:
                # Checkpoints store SWA weights wrap-agnostic (module.*), but a
                # compiled trainer's AveragedModel expects module._orig_mod.*.
                # Without the realignment a compile-on resume would silently
                # discard the running average and restart it from the current
                # weights via the reinit below.
                self._swa_model.load_state_dict(
                    align_compile_prefix(
                        ckpt["swa_model"], reference=self._swa_model.state_dict(),
                    )
                )
                swa_restored = True
            except (RuntimeError, KeyError) as exc:
                logging.getLogger(__name__).warning(
                    "SWA model state incompatible, reinitialising: %s", exc,
                )
  # A cold-started optimizer keeps its pre-load schedule phase (normally 0),
  # rather than skipping warmup or the release window using the donor step.
        if optimizer_state_loaded:
            self.step = int(ckpt.get("step", 0))
        if optimizer_state_loaded and scheduler_state_loaded:
            self._reapply_configured_lr_ratios()
  # Emitted AFTER `self.step` is set so the point lands on the resumed step
  # rather than on 0. This is the observation that distinguishes "restored"
  # from "accepted and ignored" on a real restart without reading a log:
  # `zclip/restored` is 1.0 at the resume step, and `zclip/ema_mean` is the
  # previous run's EMA rather than whatever a fresh warmup would produce.
        self.writer.add_scalar("zclip/restored", 1.0 if zclip_restored else 0.0, self.step)
        if zclip_restored and self.zclip.initialized:
            self.writer.add_scalar("zclip/ema_mean", float(self.zclip.mean or 0.0), self.step)
            self.writer.add_scalar("zclip/ema_var", float(self.zclip.var or 0.0), self.step)
        empty_parts = (
            tuple(optimizer_parts_without_state(self.opt))
            if optimizer_state_loaded and _int_or_zero(ckpt.get("step")) > 0 else ()
        )
        self.last_load_report = CheckpointLoadReport(
            payload_keys=frozenset(str(k) for k in ckpt),
            model_missing=tuple(model_report.missing),
            model_shape_skipped=tuple(model_report.shape_skipped),
            model_unexpected=tuple(model_report.unexpected),
            optimizer_restored=optimizer_state_loaded,
            scheduler_restored=scheduler_state_loaded and not scheduler_problem,
            swa_expected=self._swa_model is not None,
            swa_restored=swa_restored,
            optimizer_slots_reset=optimizer_slots_reset,
            zclip_restored=zclip_restored,
            zclip_payload_poisoned=zclip_payload_is_poisoned(ckpt.get("zclip")),
            optimizer_state_empty=bool(empty_parts),
            optimizer_empty_parts=empty_parts,
            torch_rng_recorded="torch_rng" in ckpt,
            scheduler_problem=scheduler_problem if scheduler_state_loaded else "",
        )
        self._checkpoint_torch_rng = ckpt.get("torch_rng")

    def restore_checkpoint_torch_rng(self) -> str | None:
        """Install the last loaded checkpoint's torch generator states.

        Called by the same-trial resume path only. Returns None when restored,
        else why not ("not recorded" for a checkpoint written before #1627),
        and records the outcome in ``last_load_report.torch_rng_restored``.
        """
        if self._checkpoint_torch_rng is None:
            return "not recorded"
        # A CPU resume of a GPU checkpoint: the CUDA generators drive nothing in
        # this process, so the CPU generator is installed and CUDA skipped (and
        # reported) rather than the resume refused.
        skip_cuda = (
            str(self.device).startswith("cpu")
            and not cuda_rng_installable(self._checkpoint_torch_rng)
        )
        # A CUDA resume of a checkpoint with no CUDA states: only the CPU
        # generator can be installed. Reported apart from "restored", which
        # would claim the CUDA generators continue the saved run.
        cuda_unrecorded = (
            str(self.device).startswith("cuda")
            and isinstance(self._checkpoint_torch_rng, dict)
            and self._checkpoint_torch_rng.get("torch_cuda") is None
        )
        why = set_torch_rng_state(self._checkpoint_torch_rng, skip_cuda=skip_cuda)
        if why is None and self.last_load_report is not None:
            self.last_load_report = dataclasses.replace(
                self.last_load_report, torch_rng_restored=True,
                torch_rng_cuda_skipped=skip_cuda,
                torch_rng_cuda_unrecorded=cuda_unrecorded,
            )
        return why

    def export_swa(self, path: Path, dataloader: Any = None) -> None:
        """Export the SWA-averaged model weights.

        If a dataloader is provided, batch normalization statistics are updated
        using ``torch.optim.swa_utils.update_bn``.

        Written atomically to avoid races with workers downloading the file
        while the learner is writing it.

        Keys go through ``strip_compile_prefix`` for the same reason
        ``save()`` does. This path used not to, so with ``use_compile: true``
        (production since 2026-04-27) every published ``latest_model.pt``
        carried ``_orig_mod.`` on all 496 keys while the sibling checkpoint
        carried it on none — two conventions for the same weights. Nothing
        broke only because every in-tree consumer routes through
        ``load_state_dict_tolerant``, which normalizes; a plain
        ``load_state_dict(..., strict=False)`` on the published file returns
        missing=86/unexpected=86 and a fresh-init model, with no exception
        (rl_loop_audit J9).

        WHEN SWA IS ON, THIS FILE IS NOT THE FILE THE ARENA MEASURES. ``save``
        writes the raw model under ``"model"`` — resume must continue the real
        training trajectory, not an average — and the ratchet arena reads
        exactly that key out of ``checkpoint_*/trainer.pt``, so the strength
        ruler would be scoring a different net than the workers play (measured
        in repro: all 86/86 tensors differ). The two artifacts genuinely cannot
        be reconciled; what is available is refusing to let the divergence be
        quiet, so the warning below fires on every publish while SWA is
        enabled. Production runs ``swa_start: -1``, so it never fires today
        (rl_loop_audit J10).
        """
        swa_samples = (
            0 if self._swa_model is None
            else int(self._swa_model.n_averaged.item())
        )
        use_swa = self._swa_model is not None and swa_samples > 0
        if self._swa_model is not None and dataloader is not None:
            torch.optim.swa_utils.update_bn(
                dataloader,
                self._swa_model if use_swa else self.model,
                device=torch.device(self.device),
            )
        if not use_swa:
            source = "model"
            raw_state = self.model.state_dict()
        else:
            assert self._swa_model is not None
            source = "swa_model.module"
            raw_state = self._swa_model.module.state_dict()
            logging.getLogger(__name__).warning(
                "export_swa: SWA has %d averaged samples, so %s carries the "
                "SWA average while checkpoint trainer.pt['model'] carries the "
                "raw model. Every consumer that reads the checkpoint -- the "
                "ratchet arena, value_regret, audit_targets -- is measuring a "
                "DIFFERENT net than the selfplay workers play. Point those "
                "tools at the published file, or keep swa_start negative. "
                "(audit J10)",
                swa_samples, path,
            )
        state_dict = strip_compile_prefix(raw_state)
        export: dict[str, Any] = {"model": state_dict}
        if self._model_config is not None:
            export["arch"] = checkpoint_arch(self._model_config)
        atomic_write(path, lambda tmp: torch.save(export, str(tmp)))
  # ⚑ print(), NOT logging.info(). The trial actor installs NO logging handler:
  # `tune/trainable.py::_set_log_level` sets a LEVEL on the `chess_anti_engine`
  # logger and stops there, and nothing in this package or in Ray attaches one
  # for that process. So an INFO record falls through to `logging.lastResort`,
  # which is WARNING+, and is DISCARDED — verified directly: with no handler,
  # `logger.warning` reaches stderr and `logger.info` reaches nothing at all.
  # Every operator-visible line in this process is a print() for that reason
  # (`[trial]`, `[disk_buf]`, `[tune]`), and this line exists precisely so that
  # which weights shipped is OBSERVABLE rather than re-derived from the config.
  # A provenance line nobody can read would be this PR's own defect: a value
  # emitted and then silently dropped. Do not "fix" this back to a logger
  # without also installing a handler, and do not promote it to WARNING — it is
  # not a warning, it is the normal record of a normal publish.
        print(
            f"[trial] export_swa: wrote {path} source={source} "
            f"step={int(self.step)} tensors={len(state_dict)} "
            f"params={state_dict_unique_param_count(state_dict)} "
            f"digest={state_dict_digest(state_dict)} "
            f"swa_enabled={self._swa_model is not None}",
            flush=True,
        )
