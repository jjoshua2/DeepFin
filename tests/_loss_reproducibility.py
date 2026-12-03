"""Tell a host nondeterminism apart from the claim a loss test makes.

A test that compares two ``compute_loss`` calls bitwise and blames any
difference on its intervention misattributes a host/kernel nondeterminism to
that intervention. CI saw exactly that once (#1678 at 4f451e93d:
``policy_support_h_ours_sum``/``_gap_sum`` moved between two calls whose graph
and inputs were identical; unexplained, never reproduced locally). The control
is the same call run twice: if THAT differs, the failure names the host, not
the claim. Every message carries exact hex values and the host's kernel set.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch


def differing_keys(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor],
                   skip: Iterable[str] = ()) -> list[str]:
    """Keys of ``a`` whose value is not bitwise equal in ``b``."""
    skipped = set(skip)
    return sorted(k for k in a if k not in skipped and not torch.equal(a[k], b[k]))


def host_line() -> str:
    return (f"cpu_capability={torch.backends.cpu.get_cpu_capability()} "
            f"threads={torch.get_num_threads()} torch={torch.__version__}")


def hex_values(keys: Iterable[str], **runs: Mapping[str, torch.Tensor]) -> str:
    return "; ".join(
        f"{k}: " + " ".join(f"{name}={float(run[k]).hex()}" for name, run in runs.items())
        for k in keys
    )


def assert_reproducible(first: Mapping[str, torch.Tensor], again: Mapping[str, torch.Tensor], *,
                        call: str, skip: Iterable[str] = ()) -> None:
    """``first`` and ``again`` are the same call run twice; they must agree bitwise."""
    bad = differing_keys(first, again, skip)
    assert not bad, (
        f"compute_loss is not bitwise reproducible on this host ({host_line()}): {call} twice "
        f"differs in {hex_values(bad, first=first, again=again)} -- a host/kernel nondeterminism, "
        "not the claim under test"
    )
