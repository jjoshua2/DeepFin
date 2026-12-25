"""What LM's record registers for its two checks is what the programs do, and what it says of link 1 is what they found (docs/experiments/2026-12-24-rl-long-line-compiled-forward.md)."""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import astuple
from pathlib import Path

import pytest

from scripts import line_pace as lp
from scripts import sealed_answers as sa

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = (DOCS / "2026-12-24-rl-long-line-compiled-forward.md").read_text()
LINK_1 = json.loads((DOCS / "2026-12-24-rl-long-line-compiled-forward/link-1.json").read_text())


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


def test_the_speed_at_735_is_what_the_program_makes_of_the_two_logs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("before", "after"):
        (tmp_path / name).write_text("".join(
            "health " + json.dumps({"generation": int(g), "ns": None if s is None else s * 1e9, "train_wall_s": ms / 1000, "updates": 1}) + "\n" for g, (s, ms) in LINK_1[name].items()))
    assert lp.main(["--before", str(tmp_path / "before"), "--after", str(tmp_path / "after"), "--last", "735"]) == lp.PAYS
    printed = capsys.readouterr().out
    assert f"```\n{printed}```" in RECORD
    (now, then, least), = re.findall(r"^PAYS: ([\d.]+) s over all hours against ([\d.]+) s in quiet hours, .*; the limit is ([\d.]+) s", printed, re.M)
    assert (f"**Link 1 is sealed at A-735 (2026-12-24): the forward [PAYS](2026-12-24-rl-long-line-compiled-forward.md#link-1-the-speed-at-a-735-and-the-answers-so-far),** {now} s a generation over all hours against {then} s in LL's quiet hours (limit {least}), "
            "and two looks at its answers in play are GOOD.") in (DOCS / "README.md").read_text()
    seconds = [s for s, _ in LINK_1["after"].values()]
    old = lp.generations(tmp_path / "before")
    limit = lp.median(old, lp.quiet(old, lp.QUIET_MS)) / lp.GAIN
    assert f"**{sum(s <= limit for s in seconds)} of the {len(seconds)} generations were at or below the limit.** LL's fastest one took {min(old.seconds.values()):.1f} s" in RECORD


def test_the_note_at_the_top_says_what_was_found() -> None:
    """The words of the two tests below and above, where a reader sees them first."""
    assert ("**Note of 2026-12-25: link 1 is sealed at A-735. The compiled forward PAYS by the registered reading of the speed, and both looks at link 1's answers are GOOD.** "
            "[The numbers](#link-1-the-speed-at-a-735-and-the-answers-so-far) stand at the end. No reading of strength is due before A-975.\n") in RECORD
    assert "\n### The speed: PAYS\n" in RECORD
    assert "\n### The answers in play: two looks, both GOOD\n" in RECORD
    assert len(LINK_1["answers"]) == 2


def test_the_two_looks_at_the_answers_are_the_records() -> None:
    lines = [[x.strip() for x in text.strip("|").split("|")] for text in RECORD.splitlines()]
    for g, a in LINK_1["answers"].items():
        (row,) = [x for x in lines if x[0] == f"A-{g}" and len(x) == 6]
        assert (a["word"], a["faults"], a["far_off"]) == ("GOOD", [], [])
        assert tuple(a["limits"][k] for k in ("prior_mean", "value_mean", "prior_one", "value_one")) == astuple(sa.LIMITS[a["form"]])
        value = [a[k] for k in ("root_value", "leaf_value")]
        assert row[1:] == [f"{a['roots']} and {a['leaves']:,}", f"{a['root_prior']['mean']:.4f}", f"{a['root_prior']['max']:.3f}", " / ".join(f"{v['mean']:.4f}" for v in value),
                           f"{max(v['max'] for v in value):.3f}"]
    assert LINK_1["end_seal"] in RECORD
