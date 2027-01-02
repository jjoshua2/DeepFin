"""The Trainer's NAdamW rule for the tensors that Muon and Aurora leave alone.

Muon and Aurora step one group of matrices; every other tensor (heads, norms, biases, embeddings) is stepped by their
own AdamW (betas 0.9 / 0.95, eps 1e-8, no Nesterov term). A comparison of ``--optimizer muon`` with ``--optimizer
nadamw`` therefore changes two things at once. With ``aux_optimizer: nadamw`` those tensors take the step that
``torch.optim.NAdam`` takes under ``--optimizer nadamw``: the same kernel (``torch.optim.nadam.nadam``), the same
settings and the same state, so the update is bit-identical for equal gradients (tests/test_matrix_optimizer_settings.py).

A group runs this rule when it carries ``AUX_OPTIMIZER_KEY: "nadamw"``. The key is absent otherwise, so param groups,
manifests and checkpoints written without the setting are what they were.
"""
from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import torch
from torch.optim.nadam import nadam

# What ``--optimizer nadamw`` builds (Trainer.__init__), shared with it so that the two cannot drift apart.
NADAMW_BETAS: tuple[float, float] = (0.9, 0.98)
NADAMW_EPS = 1e-7
NADAMW_MOMENTUM_DECAY = 4e-3  # torch.optim.NAdam's default, which the Trainer does not change

AUX_OPTIMIZERS = ("adamw", "nadamw")
AUX_OPTIMIZER_KEY = "aux_optimizer"


def nadamw_group_settings() -> dict[str, Any]:
    """The param-group entries that make a non-matrix group of Muon / Aurora run NAdamW."""
    return {AUX_OPTIMIZER_KEY: "nadamw", "betas": NADAMW_BETAS, "eps": NADAMW_EPS,
            "momentum_decay": NADAMW_MOMENTUM_DECAY}


def runs_nadamw(group: dict[str, Any]) -> bool:
    return group.get(AUX_OPTIMIZER_KEY) == "nadamw"


@torch.no_grad()
def nadamw_group_step(state_of: MutableMapping[Any, Any], group: dict[str, Any]) -> int:
    """One ``torch.optim.NAdam`` step (decoupled weight decay) over ``group``; the number of tensors stepped.

    ``state_of`` is the optimizer's ``state``. The state is torch's: ``step`` and ``mu_product`` on the host,
    ``exp_avg`` and ``exp_avg_sq`` beside the parameter."""
    params: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []
    exp_avgs: list[torch.Tensor] = []
    exp_avg_sqs: list[torch.Tensor] = []
    mu_products: list[torch.Tensor] = []
    steps: list[torch.Tensor] = []
    scalar = torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
    for param in group["params"]:
        if param.grad is None:
            continue
        if param.grad.is_sparse:
            raise RuntimeError("the NAdamW fallback does not support sparse gradients")
        state = state_of[param]
        if len(state) == 0:
            state["step"] = torch.tensor(0.0, dtype=scalar)
            state["mu_product"] = torch.tensor(1.0, dtype=scalar)
            state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
        elif "mu_product" not in state:
            # Moments of the AdamW fallback (betas 0.9 / 0.95): NAdam's bias correction does not fit them.
            raise RuntimeError("the restored optimizer state of the non-matrix tensors was written by the AdamW "
                               "fallback, so aux_optimizer nadamw cannot continue it; start from fresh state")
        params.append(param)
        grads.append(param.grad)
        exp_avgs.append(state["exp_avg"])
        exp_avg_sqs.append(state["exp_avg_sq"])
        mu_products.append(state["mu_product"])
        steps.append(state["step"])
    if not params:
        return 0
    beta1, beta2 = group["betas"]
    nadam(params, grads, exp_avgs, exp_avg_sqs, mu_products, steps, decoupled_weight_decay=True,
          beta1=float(beta1), beta2=float(beta2), lr=float(group["lr"]),
          weight_decay=float(group.get("weight_decay", 0.0)), momentum_decay=float(group["momentum_decay"]),
          eps=float(group["eps"]))
    return len(params)
