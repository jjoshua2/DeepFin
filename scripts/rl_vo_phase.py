"""One admitted, supervised VO GPU job: the pre-entry identity collect or one generation of one line.

Started only by scripts/vo_control.py. VN's child (scripts/rl_vn_phase.py) with VO's checks, audit and gate: each
invocation passes a fresh full GPU gate before torch is imported, and a generation whose own settings, collect or
train check rejects its output writes ``invalid.json`` and exits 12 (terminal). The train check includes the line's
learning rate, read off the live optimizer after the phase's steps.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.gpu_gate import (
    ENV_ALLOW,
    ENV_PASSED,
    ENV_TEST,
    require_gpu_idle,
)
from scripts import rl_vn_phase, vo_checks
from scripts.tied_phase_checks import require


def gate() -> None:
    """VTP's admission (rl_tied_phase._gate) under this tool's name and markers."""
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    try:
        result = require_gpu_idle("rl_vo_phase", device="cuda")
    except SystemExit as exc:
        if exc.code == 8:
            print("VO_GATE_REFUSED", flush=True)
        raise
    require(result.status == "OK", "fresh GPU admission required")
    print("VO_ADMITTED", flush=True)


if __name__ == "__main__":
    sys.exit(rl_vn_phase.main(vo_checks, vo_checks.VoPhase, gate, __doc__, exit_after_receipt=True))
