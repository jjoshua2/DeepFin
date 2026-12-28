"""This branch only: when is the reason of a block's end printed, if the job itself ends or is stopped? Prints what was said at each end; asserts nothing about it but in the last test."""
from __future__ import annotations

import time
from typing import Any

import pytest

from chess_anti_engine.utils import child_group
from scripts import run_block, vn_control
from tests.test_run_block import ADMITTED
from tests.test_run_block import bench as bench


def watched(monkeypatch, capsys, fails: bool) -> tuple[list[str], Any]:
    seen, real = [], run_block.stop_child_group

    def end(child: Any, **how: Any) -> None:
        seen.append(f"end asked {how}; said since the last one: {capsys.readouterr().out!r}")
        real(child, **how)
        if fails:
            raise child_group.ChildGroupAlive("the group is still running")

    monkeypatch.setattr(run_block, "stop_child_group", end)
    return seen, real


@pytest.mark.parametrize("fails", [False, True], ids=["ends", "end-fails"])
@pytest.mark.parametrize("how", ["job-fails", "stopped"])
def test_order(bench, monkeypatch, capsys, how, fails):
    b = bench()
    assert b.launch(ADMITTED).code == 0
    seen, real = watched(monkeypatch, capsys, fails)
    if how == "stopped":
        since, asked = time.monotonic(), vn_control.stop_reason
        monkeypatch.setattr(vn_control, "stop_reason", lambda *a, **k: "marker" if time.monotonic() - since > 3 else asked(*a, **k))
    raised = "nothing"
    try:
        b.launch(ADMITTED + ("import sys\nsys.exit(1)\n" if how == "job-fails" else "import time\ntime.sleep(60)\n"))
    except BaseException as e:
        raised = f"{type(e).__name__}: {e}"
    rest = capsys.readouterr().out
    monkeypatch.setattr(run_block, "stop_child_group", real)
    with capsys.disabled():
        print(f"\nORDER {how}, fails={fails}: raised {raised}")
        for x in [*seen, f"at the end: {rest!r}"]:
            print("ORDER   ", x)
    assert "the block is over" in seen[0], "the reason was not there when the first end was asked for"
