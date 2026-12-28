"""Side branch only: faults planted in the repairs, none of which the author's list has."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAYERS, COMPILED = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("players_ahead", "compiled_forward"))
STAY, AHEAD, FORWARD = (f"tests/{x}.py" for x in ("test_players_stay", "test_players_ahead", "test_collect_compiled_forward"))
FAULTS = [
    ("only NaN is bad at the start, infinity is not", COMPILED, "if not t.isfinite().all()]:", "if t.isnan().any()]:", [FORWARD, "-k", "start_check"]),
    ("only the last tensor is looked at", COMPILED, "for k, t in (*net.named_parameters(), *net.named_buffers()) if not", "for k, t in [*net.named_parameters(), *net.named_buffers()][-1:] if not", [FORWARD, "-k", "start_check"]),
    ("a crew that does not stay remembers its loss, too", PLAYERS, "        if not self.stays or self.why is None:\n", "        if self.why is None:\n", [AHEAD, "-k", "not lean16_compiled"]),
    ("a log that says() named is not remembered", PLAYERS, "            self.logs.setdefault(os.path.realpath(output), out[\"plays\"])\n", "", [STAY, "-k", "log_of_a_generation"]),
    ("a log may be named for the generation after", PLAYERS, "self.turn + 1) <= self.turn:", "self.turn + 1) < self.turn:", [STAY, "-k", "log_of_a_generation"]),
]
for name, file, there, fault, arguments in FAULTS:
    path, begun = ROOT / file, time.monotonic()
    text = path.read_text()
    assert text.count(there) == 1, name
    path.write_text(text.replace(there, fault))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", *arguments], cwd=ROOT, capture_output=True, text=True, check=False, timeout=1500)
    finally:
        path.write_text(text)
    why = [x[:260] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR", "E  "))][:3]
    print(f"{'SEEN' if r.returncode == 1 else 'NOT SEEN' if r.returncode == 0 else 'BROKEN'} ({time.monotonic() - begun:.0f} s): {name} {why}", flush=True)
