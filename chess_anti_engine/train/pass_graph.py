"""One training pass (forward, loss, backward, gradient norm) recorded once as a CUDA graph and replayed.

An update of a small net launches about 1,800 kernels one by one from one Python thread, and the card waits for the launches most of the
time. A recorded pass is one launch. It holds the same kernels in the same order as the pass that ``Trainer._run_optimizer_step`` runs
without it, so the results are the same.

What a recording fixes, and what follows from it:

* **Shapes, everything that is a Python number in the pass** (loss weights, the scale of a short batch), **and where the net's tensors lie**
  (and which of them train). They are the recording's key. A step with another key drops the recording and runs without one. The second step in a row with a new key
  records. So the short last batch of a phase runs plainly, and a weight that changes between two steps is never ignored.
* **Its inputs are tensors of its own.** Each batch is copied into them.
* **Its outputs are overwritten by the next replay**: the gradients, the losses, the norm. The caller uses them up inside the step; the
  accuracy counts, which it keeps, come back as copies.
* **It keeps the memory of a pass** until it is dropped. ``Trainer.train_steps`` drops it at its end, and a step without it drops it first,
  so that no two passes' memory is held at once.

The first step with a key runs plainly for a second reason: tables that the code puts on the card at their first use must not be born
inside a recording.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from chess_anti_engine.train.losses import compute_loss

#: ``record(work)`` runs ``work`` once under a recorder and returns what it returned and the function that repeats it.
Record = Callable[[Callable[[], Any]], tuple[Any, Callable[[], None]]]


def record_on_card(work: Callable[[], Any]) -> tuple[Any, Callable[[], None]]:
    """Record ``work`` as a CUDA graph. Its kernels run at the first replay, not here."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):      # waits for the card and gives its cached memory back first
        out = work()
    return out, graph.replay


class PassResult(NamedTuple):
    losses: dict[str, torch.Tensor]                             # overwritten by the next replay
    accuracy: dict[str, tuple[torch.Tensor, torch.Tensor]]      # copies
    grad_norm: torch.Tensor                                     # of the clipped parameters, before the clip; overwritten


class _Recording(NamedTuple):
    batch: dict[str, torch.Tensor]
    losses: dict[str, torch.Tensor]
    accuracy: dict[str, tuple[torch.Tensor, torch.Tensor]]
    grads: list[tuple[torch.nn.Parameter, torch.Tensor | None]]
    grad_norm: torch.Tensor
    replay: Callable[[], None]


class PassGraph:
    """The recorded pass of one ``Trainer`` (not named as a type: its module imports this one). ``run`` returns None when the caller has
    to run the step itself."""

    def __init__(self, trainer: Any, record: Record | None = None) -> None:
        self._trainer = trainer
        self._record: Record = record_on_card if record is None else record
        self._recording: _Recording | None = None
        self._key: Any = None
        self.counts = {"recorded": 0, "replayed": 0, "plain": 0}
        if reason := self._cannot():
            raise ValueError(f"the training pass cannot be recorded: {reason}")
        if record is None and not str(trainer.device).startswith("cuda"):
            raise ValueError(f"the training pass can be recorded on a CUDA device only, not on {trainer.device}")

    def _cannot(self) -> str | None:
        """Why this trainer's pass is not the one that ``_work`` runs; checked again at every step."""
        t = self._trainer
        if t.accum_steps != 1:
            return "gradient accumulation"
        if t._frozen_policy_anchor is not None:
            return "a penalty on the loss (KL anchor or sibling term)"
        if hasattr(t.model, "_orig_mod"):
            return "the model is compiled"
        if t.resid_channel_dropout or t.resid_channel_balance_weight or any(p > 0.0 for _, _, p in t._feature_group_dropout):
            return "dropout or channel balance"
        if t._matrix_clip_params:
            return "an optimizer with a matrix group, whose gradient norm is measured apart"
        return None

    def _work(self, batch: dict[str, torch.Tensor], scale: float) -> _Recording:
        t = self._trainer
        parameters = list(t.model.parameters())
        for p in parameters:
            p.grad = None              # so that the backward pass makes new gradients and adds to none
        with t._amp_context():
            relations = batch.get("relations")
            out = t.model(batch["x"], relations=relations) if relations is not None else t.model(batch["x"])
            losses = compute_loss(out, batch, report_exact_masked_sums=False, exact_corpus_rows=None,
                                  exact_objective_mask_weights=None, **t._loss_kwargs)
            loss = losses["total"] * scale / t.accum_steps
        loss.backward()
        with torch.no_grad():
            accuracy = t._policy_accuracy_stats(out, batch)
            # ZClip._compute_grad_norm without its read by the host
            clipped = list(t._grad_clip_target.parameters())
            norms = torch.stack([p.grad.to(clipped[0].dtype).norm(2) for p in clipped if p.grad is not None])
            grad_norm = torch.sqrt(torch.sum(torch.pow(norms, 2)))
        return _Recording(batch, {k: v.detach() for k, v in losses.items()}, accuracy, [(p, p.grad) for p in parameters], grad_norm, _nothing)

    def run(self, batch: dict[str, torch.Tensor], scale: float) -> PassResult | None:
        if reason := self._cannot():
            raise RuntimeError(f"the training pass is recorded, and now it cannot be: {reason}")
        t = self._trainer
        key = (scale, repr(t._loss_kwargs), t.model.training, tuple((k, v.shape, v.dtype) for k, v in sorted(batch.items())),
               tuple((x.data_ptr(), x.requires_grad) for x in (*t.model.parameters(), *t.model.buffers())))
        if key != self._key:
            self.drop()
            self._key = key
            self.counts["plain"] += 1
            return None
        r = self._recording
        if r is None:
            own = {k: torch.empty_like(v).copy_(v) for k, v in batch.items()}
            made, replay = self._record(lambda: self._work(own, scale))
            r = self._recording = made._replace(replay=replay)
            self.counts["recorded"] += 1
        for k, v in batch.items():
            r.batch[k].copy_(v, non_blocking=True)
        r.replay()
        self.counts["replayed"] += 1
        for p, g in r.grads:
            p.grad = g
        kept = torch.stack([x for pair in r.accuracy.values() for x in pair]).unbind() if r.accuracy else ()
        return PassResult(r.losses, {name: (kept[2 * i], kept[2 * i + 1]) for i, name in enumerate(r.accuracy)}, r.grad_norm)

    def drop(self) -> None:
        """Give the recording's memory back. The next step runs plainly."""
        self._key = None
        if self._recording is None:
            return
        for p, _ in self._recording.grads:
            p.grad = None
        self._recording = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _nothing() -> None:
    raise RuntimeError("not recorded")
