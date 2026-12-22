"""One admitted, supervised VP GPU job: the pre-entry identity collect or one generation of one line.

Started only by scripts/vp_control.py. VN's child (scripts/rl_vn_phase.py) with VP's checks, audit and gate: each
invocation passes a fresh full GPU gate before torch is imported, and a generation whose own settings, collect or
train check rejects its output writes ``invalid.json`` and exits 12. The supervisor ends the run on that for line A,
and the line alone for B or H.

The gate may pass a job beside foreign GPU processes while the owner allows it (``OK shared``, chess_anti_engine/utils/gpu_gate.py);
no other pass than ``OK`` and that one starts a job, and with ``--own-gpu`` only ``OK``. The ``VP_GPU`` line says what the gate saw: the foreign processes, the
memory in use and the utilisation. The supervisor banks it with the job's record.
"""
from __future__ import annotations

import json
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
from scripts import rl_vn_phase, vp_checks
from scripts.tied_phase_checks import require


def gate(share: bool = True) -> None:
    """VTP's admission (rl_tied_phase._gate) under this tool's name and markers. ``share``: False asks for the card alone."""
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    try:
        result = require_gpu_idle("rl_vp_phase", device="cuda", shared_need_mib=vp_checks.SHARED_NEED_MIB if share else None)
    except SystemExit as exc:
        if exc.code == 8:
            print("VP_GATE_REFUSED", flush=True)
        raise
    require(result.status in vp_checks.GATE_PASSES, "fresh GPU admission required")
    print("VP_GPU " + json.dumps({"status": result.status, **result.readings}, sort_keys=True), flush=True)
    print("VP_ADMITTED", flush=True)


if __name__ == "__main__":
    sys.exit(rl_vn_phase.main(vp_checks, vp_checks.VpPhase, gate, __doc__, exit_after_receipt=True))
