"""What a learn step in this process meets: torch's global settings, printed before the rehearsal's tests."""
import os

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if "test_trainer_holds_rehearsal" not in item.nodeid or getattr(item.config, "_said", False):
        return
    item.config._said = True
    import torch

    b = torch.backends
    print("\nSTATE", {
        "threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(), "precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(), "dtype": str(torch.get_default_dtype()), "mkldnn": b.mkldnn.enabled,
        "sdp": (b.cuda.flash_sdp_enabled(), b.cuda.mem_efficient_sdp_enabled(), b.cuda.math_sdp_enabled()), "cpu": b.cpu.get_cpu_capability(),
        "grad": torch.is_grad_enabled(), "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("OMP", "MKL", "KMP", "GOMP", "TORCH", "CAE", "DNNL", "ONEDNN", "NUMPY", "PYTORCH"))},
    }, flush=True)
