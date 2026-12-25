"""What LM's record registers for its two checks is what the programs do (docs/experiments/2026-12-24-rl-long-line-compiled-forward.md)."""
from __future__ import annotations

import os
import subprocess
from dataclasses import astuple
from pathlib import Path

import pytest

from scripts import line_pace as lp
from scripts import sealed_answers as sa

RECORD = (Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-24-rl-long-line-compiled-forward.md").read_text()


def test_the_speed_is_read_by_the_registered_values() -> None:
    assert f"at most {lp.QUIET_MS:g} ms an update" in RECORD
    assert f"fewer than {lp.LEAST} quiet generations" in RECORD
    assert f"at least {lp.GAIN:.2f} times as fast" in RECORD


def test_the_answers_are_judged_by_the_registered_limits() -> None:
    lines = [[x.strip() for x in text.strip("|").split("|")] for text in RECORD.splitlines()]
    at = next(i for i, x in enumerate(lines) if x[0] == "Distance from the exact network")
    assert lines[at][-2:] == ["Allowed, compiled", "Allowed, today's"]
    rows = lines[at + 2:at + 6]
    assert [x[0] for x in rows] == ["moves' probabilities, mean", "W − L, mean", "moves' probabilities, largest", "W − L, largest"]
    for form, column in (("lean16_compiled", -2), ("module", -1)):
        assert tuple(float(x[column]) for x in rows) == astuple(sa.LIMITS[form]), form
    assert set(sa.LIMITS) == {"lean16_compiled", "module"}


@pytest.mark.parametrize("code", [sa.UNKNOWN, sa.FAULT])
def test_the_registered_loop_goes_on_while_all_is_well_and_ends_with_the_programs_code(tmp_path: Path, code: int) -> None:
    """The first registered loop ended with 0 whatever the program had found, and whoever watched it was told that all was well."""
    (loop,) = [text for text in RECORD.splitlines() if "scripts/sealed_answers.py --links" in text]
    assert loop in (sa.__doc__ or "")
    calls = tmp_path / "calls"
    for name, does in (("python", f'echo "$@" >> "{calls}"; [ "$(wc -l < "{calls}")" -lt 3 ] || exit {code}'), ("sleep", ":")):
        (tmp_path / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / name).chmod(0o755)
    r = subprocess.run(["bash", "-c", loop], env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}, timeout=60, check=False)
    assert r.returncode == code
    assert calls.read_text().splitlines() == ["-B scripts/sealed_answers.py --links DIR --name LM --books B"] * 3
