"""Side branch only: a reviewer's planted faults, none of which the author's list has. The author's own test files run against each.

    python -u tests/planted_review_2234.py <number of the part> <number of parts>
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOLDS, OLDER, RULE, WHOLE = (f"tests/{x}.py" for x in ("test_trainer_holds", "test_run_older_net", "test_trainer_holds_record", "test_trainer_holds_rehearsal"))
HELD, LEARN = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("held_memory", "learn"))
CHECKS, JOB = "scripts/run_checks.py", "scripts/rl_vn_phase.py"
TOOL = "docs/experiments/source/2026-12-28-trainer-holds-its-memory/holdtest.py.txt"
LINE = [OLDER, "-k", "trainer_that_holds or claim_charges or table_may_ask"]

# name, file, [(what stands there, with the fault)], the arguments of pytest
FAULTS: list[tuple[str, str, list[tuple[str, str]], list[str]]] = [
    ("the count of later requests begins anew with every update", LEARN,
     [("        if self.fired:\n            return\n        self.fired = True\n        if self.device.startswith(\"cuda\"):\n            import torch\n\n            with torch.cuda.device(self.device):  # the capture",
       "        if self.fired:\n            if self.before is not None:\n                self.before()\n            return\n        self.fired = True\n        if self.device.startswith(\"cuda\"):\n            import torch\n\n            with torch.cuda.device(self.device):  # the capture")],
     [HOLDS]),
    ("a refused request is passed over, and the record says that all was taken", HELD,
     [("            held = [*(card.pinned(n) for n in pinned), *(card.block(MIB) for _ in range(small)), *(card.block(PIECE_MIB * MIB) for _ in range(LARGE_MIB // PIECE_MIB))]\n",
       "            held = []\n            try:\n                held += [*(card.pinned(n) for n in pinned), *(card.block(MIB) for _ in range(small)), *(card.block(PIECE_MIB * MIB) for _ in range(LARGE_MIB // PIECE_MIB))]\n            except RuntimeError:\n                pass\n")],
     [HOLDS]),
    ("the tensors that are there now are counted, not the most at once", HELD, [("large_blocks()[1] - self._large_before", "large_blocks()[0] - self._large_before")], [HOLDS]),
    ("at most 64 MiB for the small tensors", HELD, [("min(max(at_once, 1), SMALL_MOST_MIB)", "min(max(at_once, 1), 64)")], [HOLDS]),
    ("one block of 1,024 MiB is held in eight pieces less one", HELD, [("range(LARGE_MIB // PIECE_MIB)", "range(LARGE_MIB // PIECE_MIB - 1)")], [HOLDS]),
    ("the audit of the memory only looks where the job seals beside its players' ends", CHECKS,
     [("        held = read(self.d / \"train/metrics.json\")[\"summary\"].get(\"trainer_holds\")\n",
       "        if not run_block.seals_beside_ends(self.start):\n            return out\n        held = read(self.d / \"train/metrics.json\")[\"summary\"].get(\"trainer_holds\")\n")], [HOLDS]),
    ("the job loses the key on the way, in a line", JOB, [("holds=HeldMemory() if run_block.trainer_holds(phase.start) else None", "holds=None")], LINE),
    ("the test looks at the conductor's own thread instead of the trainer's", TOOL, [("self.stands = Stands(self.live[\"trainer\"].pid, time.monotonic())", "self.stands = Stands(os.getpid(), time.monotonic())")], [RULE, WHOLE]),
    ("players that rested for a stuck trainer are never let on again", TOOL, [("        (self.out / \"rest\").unlink()\n", "")], [RULE, WHOLE]),
    ("the test's processes have no timer of their own", TOOL, [("    signal.setitimer(signal.ITIMER_REAL, max(0.05, a.until - time.monotonic()))\n", "")], [RULE, WHOLE]),
    ("the test does not go through the GPU gate", TOOL, [("            gpu_gate.require_gpu_idle(\"trainer_holds\")\n", "")], [RULE, WHOLE]),
    ("what the trainer waited for is not written down at the end", TOOL, [("were = [] if self.stands is None else [*self.stands.were, *self.stands.still()]", "were = []")], [RULE, WHOLE]),
]


def runs(arguments: list[str]) -> tuple[bool, str]:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", *arguments], cwd=ROOT, capture_output=True, text=True, check=False, timeout=1500)
    except subprocess.TimeoutExpired:
        return True, "FAILED: it hangs"
    return r.returncode != 0, r.stdout


def main() -> int:
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    chosen, bad = FAULTS[part::parts], 0
    for name, file, edits, _ in chosen:
        text = (ROOT / file).read_text()
        found = [text.count(there) for there, _ in edits]
        if found != [1] * len(edits):
            print(f"NOT PLANTED {found}: {name}")
            bad += 1
    if bad:
        return 1
    for name, file, edits, arguments in chosen:
        path, begun = ROOT / file, time.monotonic()
        text = planted = path.read_text()
        for there, fault in edits:
            planted = planted.replace(there, fault)
        path.write_text(planted)
        try:
            seen, said = runs(arguments)
        finally:
            path.write_text(text)
        by = re.findall(r"^(?:FAILED|ERROR) (.+)$", said, re.M)
        print(f"{'seen' if seen else 'NOT SEEN'}: {name} ({time.monotonic() - begun:.0f} s) {[x[:230] for x in by[:3]]}", flush=True)
        if "in a line" in name or (seen and not by):
            print("\n".join(said.splitlines()[-60:]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
