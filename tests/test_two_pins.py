"""This branch only: three small generations with LQ's block, for the comparison of two pins. The same file runs in both checkouts and writes down what they hold by content."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from tests import block_tiny as bt
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _older

# The newer checkout's words for what a clock, a path or the machine gives, for both sides
CLOCKED = re.compile(r"wall|seconds|_s$|_ns$|_at$|_unix$|per_hour|per_second|pid|time|sha256|parents|path|git|host|rss|mib|load|timing|cpu|elapsed|start_sha|collect_sha|train_sha|"
                     r"forward_fill|loaded_ahead|played_ahead|ledger_read|^stays$", re.I)


@pytest.mark.parametrize("compiled", [False, True], ids=["plain", "compiled"])
def test_three_generations(vp, tmp_path, compiled):
    real = bt.World

    def world(at, vp, table):
        return real(at, vp, {**table, "run_change": {**table["run_change"], "forward_helpers": False}} if compiled else table)  # as LQ has it

    with patch.object(bt, "World", world):
        w = _older(vp, tmp_path / "w", 3, trainer_first=True, beside=True, **({"compiled": True} if compiled else {}))
    assert w.to_its_end() == [0], w.said[-4000:]
    assert w.verified()["seal"]
    with patch.object(bt, "CLOCKED", CLOCKED):
        bits = w.bits()
    Path(os.environ["BITS"] + ("-compiled" if compiled else "-plain") + ".json").write_text(json.dumps(bits, indent=1, sort_keys=True))
