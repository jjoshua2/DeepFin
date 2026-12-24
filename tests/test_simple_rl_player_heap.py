"""The allocator setting of the spawned collect processes (simple_rl/player_heap.py): set, seen to act, and recorded."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc's allocator")

# Three blocks of 8 MB held at once, written and freed, twenty times: what a ply does to the heap. glibc trims the 24 MB
# that are free at the end of each round (its own threshold ends at twice the largest block freed so far).
_ROUNDS = """
import json, sys
from chess_anti_engine.simple_rl import player_heap
import numpy as np
if sys.argv[1] == "set":
    player_heap.keep_large_buffers()
before = player_heap.page_faults()
for _ in range(20):
    held = [np.ones(1 << 20) for _ in range(3)]
    del held
print(json.dumps(player_heap.facts(before)))
"""


def _run(code: str, *args: str) -> Any:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MALLOC_", "GLIBC_TUNABLES"))}
    out = subprocess.run([sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=120, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def test_a_player_keeps_its_large_buffers_and_says_so() -> None:
    kept, plain = _run(_ROUNDS, "set"), _run(_ROUNDS, "not")
    assert kept["set"] is True
    assert kept["acted"] in (True, None)  # None: a C library without mallinfo2
    assert plain["set"] is False
    assert "acted" not in plain
    assert kept["page_faults"] < plain["page_faults"] / 4  # 24 MB once against 24 MB twenty times
    assert kept["page_faults"] < 2 * (24 << 20) // 4096    # those of the rounds only, not of the start of Python


def test_the_probe_says_no_when_nothing_was_set() -> None:
    code = "import ctypes, json\nfrom chess_anti_engine.simple_rl import player_heap\nprint(json.dumps(player_heap._acted(ctypes.CDLL(None))))"
    assert _run(code) in (False, None)


def test_a_refused_value_and_a_missing_mallopt_are_recorded_and_fail_nothing() -> None:
    code = ("import json, sys\nfrom chess_anti_engine.simple_rl import player_heap as h\n"
            "h._M_TOP_PAD = 1  # M_MXFAST, which takes no such value\nh.keep_large_buffers()\nprint(json.dumps(h.facts(0)))")
    got = _run(code)
    assert (got["set"], got["refused"]) == (False, ["top_pad"])
    code = ("import json\nfrom chess_anti_engine.simple_rl import player_heap as h\n"
            "h.ctypes.CDLL = lambda name: object()\nh.keep_large_buffers()\nprint(json.dumps(h.facts(0)))")
    got = _run(code)
    assert got["set"] is False
    assert "mallopt" in got["why"]
