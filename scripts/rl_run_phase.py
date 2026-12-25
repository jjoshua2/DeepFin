"""One admitted, supervised GPU job of a run that is described by a table: the identity collect or one generation of one line.

Started only by scripts/run_control.py. VN's child (scripts/rl_vn_phase.py) with the checks and the audit of the run's table: each
invocation passes a fresh full GPU gate before torch is imported, and a generation whose own settings, collect or train check
rejects its output writes ``invalid.json`` and exits 12. In a run whose table has a ``block``, the block's conductor
(scripts/rl_run_block.py) starts the generations for the supervisor, and they inherit its pass.

As VP's child it may start beside foreign GPU processes while the owner allows it (``OK shared``, chess_anti_engine/utils/gpu_gate.py),
and with ``--own-gpu`` it does not ask to. The memory it asks for is the start record's. The ``RUN_GPU`` line says what the gate saw.
"""
from __future__ import annotations

import functools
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
from scripts import rl_vn_phase, run_block, run_checks
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read


def gate(run: Path, share: bool = True, identity: bool = False) -> None:
    """VP's admission under this tool's name and markers. ``share``: False asks for the card alone. ``identity``: for the identity collect,
    which may need more memory than the run's own generations. A generation inside a block (scripts/run_block.py) inherits the pass of its
    parent, the block's conductor, which has written what was seen of the card."""
    require("torch" not in sys.modules, "torch already imported")
    start, passed = read(run / "start.json"), os.environ.get(ENV_PASSED)
    inside = "block" in start and passed is not None and not identity
    require(not {ENV_ALLOW, ENV_TEST}.intersection(os.environ) and (passed is None or inside), "fresh GPU check required")
    need = start["shared_need_mib"] if share else None
    if need is not None and identity:
        need = max(need, run_checks.IDENTITY_NEED_MIB)
    try:
        result = require_gpu_idle("rl_run_phase", device="cuda", shared_need_mib=need)
    except SystemExit as exc:
        if exc.code == 8:
            print("RUN_GATE_REFUSED", flush=True)
        raise
    if passed is not None:
        require(result.status == "OK inherited" and passed.split(":")[:2] == [str(os.getppid()), run_block.TOOL], "not the pass of the block's conductor")
    else:
        require(result.status in run_checks.Checks.GATE_PASSES, "fresh GPU admission required")
        print("RUN_GPU " + json.dumps({"status": result.status, **result.readings}, sort_keys=True), flush=True)
    print("RUN_ADMITTED", flush=True)


def main() -> int:
    require("--run" in sys.argv[:-1], "no --run")
    run = Path(sys.argv[sys.argv.index("--run") + 1])
    checks = run_checks.of_run(run)
    admit = functools.partial(gate, run, **({"identity": True} if "identity" in sys.argv[1:] else {}))
    return rl_vn_phase.main(checks, checks.phase, admit, __doc__, exit_after_receipt=True)


if __name__ == "__main__":
    sys.exit(main())
