"""Optional weight averaging for the simple RL loop: the average plays, the raw weights train.

``--weight-average tail`` keeps the uniform mean of the weights after every optimizer update from
``ceil(tail_start x planned updates)`` (at least 1) to the phase's last update, the final included;
it starts again every phase. The default tail start 0 averages EVERY update of the phase, uniformly.

``--weight-average ema`` keeps an accumulator ``m <- d * m + (1 - d) * w`` after every update, started at ZERO when
the EMA begins, and publishes ``m / (1 - d^n)`` (n = updates since the EMA began; Adam's bias correction): an
exponential average of the post-step weights only -- no share is left on the weights the EMA started beside
(``start_share`` 0). A phase continues the previous phase's uncorrected accumulator and update count
(``weight_average_state.pt``, float64), so a carried average is exactly the exponential average over every update
since the EMA began. A decay change across a carry restarts the EMA (only when the run adopted the change through
``--allow-config-change``; otherwise refused).

Training is untouched: the average is read from the weights after each optimizer step (a step
post-hook, so any optimizer -- NAdamW, Muon, Aurora, SOAP -- and any value-head step scale, whose
post-hook is registered first, have finished), accumulated in float64 on the training device, and
written beside the raw ``model.pt`` as ``model_avg.pt`` (weights + arch only, the snapshot format
every checkpoint loader reads). ``model.pt`` stays the raw final weights with the optimizer state that
belongs to them, and is what the next generation's training restores. The average is what the next
generation's collect and the loop's arena play (``playing_output``).

Every floating-point parameter and buffer is averaged (tied tensors once, by storage); non-float
buffers take the final value. A model carrying batch-norm-style running statistics is refused: its
averaged statistics would not be the averaged net's, and no recalibration is implemented.

Nothing in this module imports torch at module level: ``simple_rl.lineage`` reads the resolver.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chess_anti_engine.simple_rl.common import read_manifest

if TYPE_CHECKING:
    from chess_anti_engine.train.pass_graph import Record

MODES = ("off", "tail", "ema")
DEFAULT_TAIL_START = 0.0
DEFAULT_DECAY = 0.99
# The TrainSettings fields, at the values that mean "off". With averaging off they are left out of
# every record (manifest settings, resume key), so the default path's files are unchanged.
OFF_SETTINGS: dict[str, Any] = {"weight_average": "off", "weight_average_tail_start": DEFAULT_TAIL_START,
                                "weight_average_decay": DEFAULT_DECAY}
AVERAGE_MODEL_FILE = "model_avg.pt"
AVERAGE_STATE_FILE = "weight_average_state.pt"
RAW_MODEL_FILE = "model.pt"
# Train-manifest output keys.
RAW_OUTPUT = "model"
AVERAGE_OUTPUT = "model_avg"
AVERAGE_STATE_OUTPUT = "weight_average_state"
# Train-manifest input key of the carried EMA state.
CARRIED_INPUT = "weight_average_carried"
# The carried EMA state's definition: an uncorrected accumulator started at zero, plus its update count.
CARRY_FORMAT = "zero_init_bias_corrected"
RUNNING_STAT_NAMES = ("running_mean", "running_var", "num_batches_tracked")


def validate_settings(mode: Any, tail_start: Any, decay: Any) -> None:
    """Range checks, and refusal of a knob the chosen mode would ignore."""
    if mode not in MODES:
        raise ValueError(f"weight_average must be one of {MODES}, got {mode!r}")
    for name, v in (("weight_average_tail_start", tail_start), ("weight_average_decay", decay)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    if not 0.0 <= float(tail_start) < 1.0:
        raise ValueError(f"weight_average_tail_start must be in [0, 1), got {tail_start!r}")
    if not 0.0 < float(decay) < 1.0:
        raise ValueError(f"weight_average_decay must be in (0, 1), got {decay!r}")
    if mode != "tail" and float(tail_start) != DEFAULT_TAIL_START:
        raise ValueError(f"weight_average_tail_start {tail_start} is read only with weight_average tail; with "
                         f"{mode!r} it would be ignored")
    if mode != "ema" and float(decay) != DEFAULT_DECAY:
        raise ValueError(f"weight_average_decay {decay} is read only with weight_average ema; with {mode!r} it "
                         "would be ignored")


def tail_first_update(tail_start: float, updates: int) -> int:
    """The first optimizer update (1-based) the tail average includes: ceil(tail_start x updates), at least 1.
    Rounded to 9 decimals before the ceiling so 0.07 x 100 is 7, not 8."""
    return max(1, math.ceil(round(float(tail_start) * int(updates), 9)))


def running_statistics(model: Any) -> list[str]:
    """Names of every batch-norm-style running statistic on ``model`` (buffers named like BatchNorm's, or any
    module tracking running stats / holding a ``running_mean`` / ``running_var`` tensor). Empty for the
    simple loop's nets, which normalise per token and keep no running statistics."""
    import torch

    base = getattr(model, "_orig_mod", model)
    found = {n for n, _ in base.named_buffers() if n.rsplit(".", 1)[-1] in RUNNING_STAT_NAMES}
    for name, m in base.named_modules():
        if bool(getattr(m, "track_running_stats", False)) or any(
                torch.is_tensor(getattr(m, a, None)) for a in ("running_mean", "running_var")):
            found.add(f"{name or '<root>'} ({type(m).__name__})")
    return sorted(found)


def refuse_running_statistics(model: Any) -> None:
    stats = running_statistics(model)
    if stats:
        raise ValueError(f"weight averaging refused: the model carries batch-norm-style running statistics {stats}. "
                         "Averaging them does not give the averaged weights' statistics and no recalibration is "
                         "implemented")


class WeightAverage:
    """Running average of a model's weights, updated after every optimizer step.

    ``tail``: a float64 sum of the weights after updates ``first .. planned`` (``tail_first_update``) and the
    count; the average is sum / count. ``ema``: a float64 accumulator ``m``, zero when the EMA begins or the carried
    ``start`` (with ``start_total`` updates already in it), ``m <- d * m + (1 - d) * w`` per update, published as
    ``m / (1 - d^total)``.
    Tensors are tracked by storage (``state_dict(keep_vars=True)``), so the tied Smolgen weight is averaged once
    and written under each of its keys; non-float tensors are not averaged and take the final value."""

    def __init__(self, model: Any, *, mode: str, updates: int, tail_start: float = DEFAULT_TAIL_START,
                 decay: float = DEFAULT_DECAY, start: dict[str, Any] | None = None, start_total: int = 0) -> None:
        import torch

        if mode not in ("tail", "ema"):
            raise ValueError(f"WeightAverage mode must be tail or ema, got {mode!r}")
        if int(updates) < 1:
            raise ValueError(f"WeightAverage needs at least one planned update, got {updates}")
        refuse_running_statistics(model)
        base = getattr(model, "_orig_mod", model)
        self.mode = mode
        self.planned = int(updates)
        self.tail_start = float(tail_start)
        self.decay = float(decay)
        self.first = tail_first_update(tail_start, updates) if mode == "tail" else 1
        live = base.state_dict(keep_vars=True)
        first_key: dict[int, str] = {}
        self.order: list[str] = list(live)
        self.keys: list[str] = []
        self.live: list[Any] = []
        self.aliases: dict[str, str] = {}
        self.non_float: list[str] = []
        for k, t in live.items():
            if id(t) in first_key:
                self.aliases[k] = first_key[id(t)]
                continue
            first_key[id(t)] = k
            if t.is_floating_point():
                self.keys.append(k)
                self.live.append(t)
            else:
                self.non_float.append(k)
        if not self.keys:
            raise ValueError("WeightAverage: the model has no floating-point tensors")
        self.carried = start is not None
        with torch.no_grad():
            if mode == "tail":
                self.acc = [torch.zeros_like(t, dtype=torch.float64) for t in self.live]
            elif start is not None:
                if sorted(start) != sorted(self.keys):
                    raise ValueError(f"carried EMA state has keys {sorted(set(start) ^ set(self.keys))[:8]} that differ "
                                     "from this model's floating-point tensors; it was made for another architecture")
                for k, t in zip(self.keys, self.live, strict=True):
                    if tuple(start[k].shape) != tuple(t.shape):
                        raise ValueError(f"carried EMA state {k} has shape {tuple(start[k].shape)}, the model "
                                         f"{tuple(t.shape)}")
                self.acc = [start[k].detach().to(device=t.device, dtype=torch.float64, copy=True)
                            for k, t in zip(self.keys, self.live, strict=True)]
            else:
                # Zero, not the current weights: the published average is bias-corrected (averaged()), so it weights
                # only the post-step weights; a start from the weights would keep d^n of them in the average.
                self.acc = [torch.zeros_like(t, dtype=torch.float64) for t in self.live]
        if start is None and int(start_total) != 0:
            raise ValueError("start_total without a carried start")
        # ema: updates in the accumulator since the EMA began (carried ones included).
        self.start_total = int(start_total)
        self.total = self.start_total
        self.steps = 0
        self.points = 0
        self.first_included: int | None = None
        self.last_included: int | None = None
        self._handle: Any = None
        self._record: Record | None = None
        self._replay: Callable[[], None] | None = None
        self._where: list[int] = []
        self.replays = {"recorded": 0, "replayed": 0}

    # -- per update ------------------------------------------------------------------------------------------
    def attach(self, optimizer: Any) -> WeightAverage:
        """Update after every ``optimizer.step()``. Register AFTER any other post-hook that moves weights (the
        value-head step scale), so the average reads the weights the step finally left."""
        self._handle = optimizer.register_step_post_hook(self._post)
        return self

    def _post(self, _opt: Any, _args: Any, _kwargs: Any) -> None:
        self.update()

    def update(self) -> None:
        import torch

        self.steps += 1
        if self.steps < self.first:
            return
        with torch.no_grad():
            if self._record is None:
                self._accumulate()
            else:
                where = [t.data_ptr() for t in (*self.acc, *self.live)]
                if self._replay is None or where != self._where:
                    _, self._replay = self._record(self._accumulate)
                    self._where = where
                    self.replays["recorded"] += 1
                self._replay()
                self.replays["replayed"] += 1
        if self.mode == "ema":
            self.total += 1
        self.points += 1
        if self.first_included is None:
            self.first_included = self.steps
        self.last_included = self.steps

    def _accumulate(self) -> None:
        """The update's kernels, two a tensor. Nothing else belongs here: a recorded update repeats the kernels only."""
        if self.mode == "tail":
            for a, t in zip(self.acc, self.live, strict=True):
                a.add_(t.detach())
        else:
            for a, t in zip(self.acc, self.live, strict=True):
                a.mul_(self.decay).add_(t.detach(), alpha=1.0 - self.decay)

    def replay_updates(self, record: Record) -> None:
        """From the next update on, launch the update's kernels as one recorded graph (``train/pass_graph.py``), and record it again
        when a tensor that it reads or writes has moved."""
        self._record = record

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    # -- reading ---------------------------------------------------------------------------------------------
    def averaged(self) -> list[Any]:
        """The float64 average, one tensor per tracked key (on the training device)."""
        if self.mode == "tail":
            if self.points == 0:
                raise RuntimeError("tail weight average: no update was included")
            return [a / self.points for a in self.acc]
        if self.total == 0:
            raise RuntimeError("ema weight average: no update was included")
        return [a / self.bias_correction() for a in self.acc]

    def bias_correction(self) -> float:
        """ema: 1 - d^total, the weight the accumulator holds on the post-step weights (the rest is its zero start)."""
        return 1.0 - self.decay ** self.total

    def state_dict(self, model: Any) -> dict[str, Any]:
        """The average as a full state dict of ``model`` on CPU, in each tensor's own dtype: what
        ``model_avg.pt`` holds. Tied keys share one tensor; non-float tensors carry ``model``'s final value."""
        self.check_bound(model)
        live = getattr(model, "_orig_mod", model).state_dict(keep_vars=True)
        out = {k: a.to(dtype=t.dtype).cpu() for k, a, t in zip(self.keys, self.averaged(), self.live, strict=True)}
        for k in self.non_float:
            out[k] = live[k].detach().cpu().clone()
        for k, src in self.aliases.items():
            out[k] = out[src]
        return {k: out[k] for k in self.order}

    def check_bound(self, model: Any) -> None:
        """Refuse if the tensors averaged are no longer the model's (a restore that replaced them would leave the
        average reading stale storage while the phase trains on new tensors)."""
        live = getattr(model, "_orig_mod", model).state_dict(keep_vars=True)
        stale = [k for k, t in zip(self.keys, self.live, strict=True) if live.get(k) is not t]
        if stale:
            raise RuntimeError(f"weight average: tracked tensors {stale[:4]} are no longer the model's")

    def l2_to(self, model: Any) -> dict[str, float]:
        """L2 distance between the model's (raw) weights and the average as written (cast to each tensor's
        dtype), over the averaged tensors, and the raw weights' own L2 norm for scale."""
        import torch

        live = getattr(model, "_orig_mod", model).state_dict(keep_vars=True)
        d2 = torch.zeros((), dtype=torch.float64)
        n2 = torch.zeros((), dtype=torch.float64)
        with torch.no_grad():
            for k, a, t in zip(self.keys, self.averaged(), self.live, strict=True):
                raw = live[k].detach().double()
                d2 += (raw - a.to(dtype=t.dtype).double()).square().sum().cpu()
                n2 += raw.square().sum().cpu()
        return {"l2_raw_to_average": math.sqrt(float(d2)), "raw_l2_norm": math.sqrt(float(n2))}

    # -- resume / carry --------------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        """Snapshot-resume state (CPU float64 copies)."""
        return {"mode": self.mode, "planned": self.planned, "first": self.first, "steps": self.steps,
                "points": self.points, "first_included": self.first_included, "last_included": self.last_included,
                "keys": list(self.keys), "acc": [a.detach().cpu().clone() for a in self.acc],
                **({"total": self.total} if self.mode == "ema" else {})}

    def restore(self, state: dict[str, Any], *, expected_steps: int | None = None) -> None:
        """Check the snapshot against the phase and carry before replacing any accumulator."""
        import torch

        if (state.get("mode"), state.get("planned"), state.get("first"), list(state.get("keys", []))) != (
                self.mode, self.planned, self.first, self.keys):
            raise RuntimeError("weight average: the snapshot's averaging state was made for another mode, plan or "
                               "model")
        if self.mode == "ema" and "total" not in state:
            raise RuntimeError("weight average: the snapshot's ema state has no update count; it was written before "
                               "the ema bias correction (its accumulator started from the phase-start weights), so "
                               "resuming it would publish a differently defined average. Redo this train phase "
                               "(--redo), or remove its snapshots/ to restart the phase from its first update")
        steps = state.get("steps")
        if type(steps) is not int or not 0 <= steps <= self.planned:
            raise RuntimeError(f"weight average: invalid snapshot steps {steps} for {self.planned} planned updates")
        if expected_steps is not None and steps != expected_steps:
            raise RuntimeError(f"weight average: snapshot steps {steps}, expected {expected_steps}")
        # The count divides the tail sum and controls the EMA bias correction.
        # An EMA snapshot includes the updates carried into this phase, even
        # though the phase's post-hook counter starts again at zero.
        points = max(0, steps - self.first + 1)
        expected = {"points": points, "first_included": self.first if points else None,
                    "last_included": steps if points else None}
        if self.mode == "ema":
            expected["total"] = self.start_total + steps
        for key, want in expected.items():
            if key not in state or type(state[key]) is not type(want) or state[key] != want:
                raise RuntimeError(f"weight average: snapshot {key} is {state.get(key)}, expected {want}")
        saved_acc = state.get("acc")
        if not isinstance(saved_acc, list) or len(saved_acc) != len(self.acc):
            raise RuntimeError("weight average: snapshot accumulator count does not match the model")
        for key, a, saved in zip(self.keys, self.acc, saved_acc, strict=True):
            # copy_ accepts broadcast shapes and implicit dtype conversions.
            if not torch.is_tensor(saved) or saved.shape != a.shape or saved.dtype != a.dtype:
                raise RuntimeError(f"weight average: snapshot accumulator {key} must be {a.dtype} "
                                   f"with shape {tuple(a.shape)}")
        for a, saved in zip(self.acc, saved_acc, strict=True):
            a.copy_(saved)
        self.steps = steps
        self.points = points
        self.first_included = state["first_included"]
        self.last_included = state["last_included"]
        if self.mode == "ema":
            self.total = int(state["total"])

    def carry_state(self, *, generation: int) -> dict[str, Any]:
        """What ``weight_average_state.pt`` holds (ema only): the UNCORRECTED float64 accumulator and the updates in it,
        which the next phase continues (and corrects at publish)."""
        return {"mode": "ema", "accumulator": CARRY_FORMAT, "decay": self.decay, "generation": int(generation),
                "total_updates": int(self.total),
                "tensors": {k: a.detach().cpu().clone() for k, a in zip(self.keys, self.acc, strict=True)}}

    def effective_points(self) -> float:
        """ema: Kish's effective sample size of the published average's weights over the ``total`` updates."""
        d, n = self.decay, self.total
        return (1.0 - d ** n) ** 2 * (1.0 + d) / ((1.0 - d) * (1.0 - d ** (2 * n))) if n else 0.0

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode, "planned_updates": self.planned, "steps_seen": self.steps, "points": self.points,
            "first_update": self.first_included, "last_update": self.last_included,
            "averaged_tensors": len(self.keys), "averaged_numel": int(sum(int(t.numel()) for t in self.live)),
            "tied_keys": len(self.aliases), "final_value_tensors": list(self.non_float),
            "accumulator_dtype": "float64", "running_statistics": [],
        }
        if self.mode == "tail":
            out["tail_start"] = self.tail_start
            out["tail_first_planned"] = self.first
        else:
            out["decay"] = self.decay
            out["initialised_from"] = "carried_state" if self.carried else "zero_bias_corrected"
            out["total_updates"] = int(self.total)
            out["bias_correction"] = self.bias_correction()
            # The weight the published average puts on anything that is not a post-step weight: the accumulator starts
            # at zero and is divided by its own weight, so none.
            out["start_share"] = 0.0
            out["effective_points"] = self.effective_points()
        return out


def write_average(avg: WeightAverage, model: Any, path: Path, arch: dict[str, Any]) -> None:
    """``model_avg.pt``: ``{"model": <averaged state dict>, "arch": arch}``, the snapshot format."""
    import torch

    tmp = Path(path).with_name(f".{Path(path).name}.tmp")
    torch.save({"model": avg.state_dict(model), "arch": arch}, str(tmp))
    tmp.replace(path)


def write_carry_state(avg: WeightAverage, path: Path, *, generation: int) -> None:
    import torch

    tmp = Path(path).with_name(f".{Path(path).name}.tmp")
    torch.save(avg.carry_state(generation=generation), str(tmp))
    tmp.replace(path)


def load_carry_state(path: Path) -> dict[str, Any]:
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("mode") != "ema" or not isinstance(state.get("tensors"), dict):
        raise ValueError(f"{path} is not an EMA weight-average state")
    if state.get("accumulator") != CARRY_FORMAT:
        raise ValueError(f"{path} holds an EMA state without the zero-start bias correction (written before it); "
                         "continuing it would publish a differently defined average. Start the EMA again (redo that "
                         "generation's train, or run one phase without ema)")
    return state


# ---------------------------------------------------------------------------------------------------------------
# records: which file plays, which file trains
# ---------------------------------------------------------------------------------------------------------------

def recorded_mode(train_manifest: dict[str, Any]) -> str:
    """The averaging mode a sealed train stage ran, checked against its outputs (the average is sealed iff it ran)."""
    mode = str(train_manifest.get("config", {}).get("settings", {}).get("weight_average", "off"))
    if mode not in MODES:
        raise ValueError(f"train manifest records unknown weight_average {mode!r}")
    outputs = train_manifest.get("outputs", {})
    for key, filename, needed in ((AVERAGE_OUTPUT, AVERAGE_MODEL_FILE, mode != "off"),
                                  (AVERAGE_STATE_OUTPUT, AVERAGE_STATE_FILE, mode == "ema")):
        if (key in outputs) != needed:
            raise ValueError(f"train manifest records weight_average {mode!r} but "
                             f"{'seals' if key in outputs else 'does not seal'} {filename}")
    return mode


def _producer(run_dir: Path, generation: int) -> tuple[Path, dict[str, Any] | None]:
    """The stage dir that produced generation g's weights (gen_0000 for 0, else its train stage) and its manifest."""
    d = Path(run_dir) / f"gen_{int(generation):04d}"
    d = d if int(generation) == 0 else d / "train"
    return d, read_manifest(d)


def playing_output(run_dir: Path, generation: int) -> tuple[Path, str]:
    """THE resolver of "the playing weights of generation g": every consumer that plays a generation (the next
    collect, the loop's arena, the printed path) uses it. Returns the file and the manifest output key that seals
    it: ``model_avg.pt`` / ``model_avg`` when generation g's sealed train stage averaged, else ``model.pt`` /
    ``model`` (and generation 0's init model). Decided by the sealed record, not the current flags, so a flag
    changed later cannot make a consumer read a file other than the one the record says plays. Raises ValueError
    when generation g's weights are not sealed."""
    d, manifest = _producer(run_dir, generation)
    if manifest is None:
        raise ValueError(f"generation {generation} model is not sealed (no manifest in {d}); redo that stage")
    if int(generation) == 0 or recorded_mode(manifest) == "off":
        return d / RAW_MODEL_FILE, RAW_OUTPUT
    return d / AVERAGE_MODEL_FILE, AVERAGE_OUTPUT


def raw_output(run_dir: Path, generation: int) -> tuple[Path, str]:
    """Generation g's RAW weights (with their optimizer state): what the next generation's training restores."""
    d, manifest = _producer(run_dir, generation)
    if manifest is None:
        raise ValueError(f"generation {generation} model is not sealed (no manifest in {d}); redo that stage")
    return d / RAW_MODEL_FILE, RAW_OUTPUT


def recorded_shas(run_dir: Path, generation: int) -> dict[str, str] | None:
    """The sha256s generation g's producing stage sealed, by role ("raw", and "average" when it averaged); None
    when that stage is not sealed in this run (e.g. a retarget output's missing upstream) or seals no model."""
    _, manifest = _producer(run_dir, generation)
    if manifest is None:
        return None
    outputs = manifest.get("outputs", {})
    raw = outputs.get(RAW_OUTPUT)
    if not isinstance(raw, dict) or "sha256" not in raw:
        return None
    out = {"raw": str(raw["sha256"])}
    if int(generation) > 0 and recorded_mode(manifest) != "off":
        out["average"] = str(outputs[AVERAGE_OUTPUT]["sha256"])
    return out
