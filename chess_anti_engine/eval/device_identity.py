"""Which device played an arena seat, as far as comparability goes.

A seat-balanced read may play its legs on different cards (one seat process per
device, launched by the caller). Two legs are comparable when the arithmetic
that played them is the same: the same card model and the same software stack.
``device_identity`` records that at the start of a run; the pool compares the
records with the per-instance keys (which card) left out.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from typing import Any, cast

# Keys that say WHICH card, not WHAT card: never part of the comparison.
INSTANCE_KEYS = frozenset({"index", "uuid"})


def comparable(identity: dict[str, Any]) -> dict[str, Any]:
    """The identity without its per-instance keys."""
    return {k: v for k, v in identity.items() if k not in INSTANCE_KEYS}


def identity_digest(identity: dict[str, Any]) -> str:
    """sha256 of the comparable identity: what every game row of a run carries, so a
    seat resumed on another card or stack is visible game by game."""
    return hashlib.sha256(json.dumps(comparable(identity), sort_keys=True).encode()).hexdigest()


def _nvidia_driver_version() -> str | None:
    """The NVIDIA driver release (machine-wide), or None when nvidia-smi cannot say."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    versions = {ln.strip() for ln in out.splitlines() if ln.strip()}
    return versions.pop() if len(versions) == 1 else None


def _cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def device_identity(device: str) -> dict[str, Any]:
    """The card model and software stack ``device`` runs on. A field that cannot
    be read is None, which the pool treats as unknown (never as equal)."""
    import torch

    dev = torch.device(device)
    out: dict[str, Any] = {"type": dev.type, "torch": str(torch.__version__),
                           "torch_cuda": torch.version.cuda}
    if dev.type != "cuda":
        out["cpu"] = _cpu_model()
        return out
    index = cast("int | None", dev.index)  # typed int by torch's stubs; None for a bare "cuda"
    out.update(index=index, name=None, capability=None, total_memory_mib=None, multi_processor_count=None,
               uuid=None, cudnn=None, driver_version=_nvidia_driver_version())
    if not torch.cuda.is_available():
        return out   # nothing can run on this device; the nulls refuse any cross-device pool
    if not out["torch_cuda"]:
        # A usable CUDA device on a build that cannot name its CUDA version: the stack is unknown,
        # and recording None would leave the identity unable to tell two stacks apart.
        raise RuntimeError(f"{device}: torch {torch.__version__} reports CUDA available but no torch.version.cuda")
    idx = int(torch.cuda.current_device()) if index is None else int(index)
    props = torch.cuda.get_device_properties(idx)
    out.update(index=idx, name=str(props.name), capability=[int(props.major), int(props.minor)],
               total_memory_mib=int(props.total_memory) // 2**20,
               multi_processor_count=int(props.multi_processor_count),
               uuid=str(getattr(props, "uuid", "") or "") or None,
               cudnn=torch.backends.cudnn.version())
    return out


def bind_current_device(device: str) -> None:
    """Make ``cuda:N`` this process's CURRENT device, so a call that relies on
    the current device (a bare ``torch.cuda`` query, a library default) runs on
    the seat's card and opens no context on ``cuda:0``. No-op otherwise."""
    import torch

    dev = torch.device(device)
    index = cast("int | None", dev.index)
    if dev.type == "cuda" and index is not None and torch.cuda.is_available():
        torch.cuda.set_device(index)
