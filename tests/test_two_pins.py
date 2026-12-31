"""This branch only: three small generations with LV's block, for the comparison of two pins. The same file runs in both checkouts and writes down what they hold by content."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest

from tests.test_job_stays import _bits, _stays
from tests.test_run_block_line import _line, _made
from tests.test_run_block_line import vp as vp

NEW = "drop" in inspect.signature(_line).parameters


@pytest.mark.parametrize("drop", [False, True], ids=["all", "less"])
@pytest.mark.parametrize("compiled", [False, True], ids=["plain", "compiled"])
def test_three_generations(vp, tmp_path, compiled, drop):
    if drop and not NEW:
        pytest.skip("the old pin has no drop_unread")
    w = _made(_stays(vp, tmp_path / "w", 3, **({"compiled": True, "helpers": False} if compiled else {}), **({"drop": True} if drop else {})), [0])
    name = f"{'compiled' if compiled else 'plain'}-{'less' if drop else 'all'}.json"
    Path(os.environ["BITS"] + "-" + name).write_text(json.dumps(_bits(w), indent=1, sort_keys=True))
