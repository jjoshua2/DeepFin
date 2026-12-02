"""scripts/ci_file_durations.py: per-file seconds, averaged over CI runs."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import ci_file_durations as cfd


def _junit(path: Path, cases: list[tuple[str, float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f'<testcase classname="{cls}" name="t" time="{secs}"/>' for cls, secs in cases)
    path.write_text(f'<testsuites><testsuite name="pytest">{body}</testsuite></testsuites>', encoding="utf-8")
    return path


def test_each_directory_is_one_run_and_runs_are_averaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Run A: two shards; test_a split over two cases in shard 1.
    _junit(tmp_path / "a/shard-1/cpu.xml", [("tests.test_a", 3.0), ("tests.test_a.TestK", 1.0)])
    _junit(tmp_path / "a/shard-2/cpu-serial.xml", [("tests.test_s", 10.0)])
    # Run B: test_a slower, test_s faster, and a file that run A did not have.
    _junit(tmp_path / "b/shard-1/cpu.xml", [("tests.test_a", 8.0), ("tests.test_new", 6.0)])
    _junit(tmp_path / "b/shard-2/cpu-serial.xml", [("tests.test_s", 20.0)])
    monkeypatch.setattr(cfd, "ROOT", tmp_path)
    (tmp_path / "tests").mkdir()

    assert cfd.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0

    written = json.loads((tmp_path / "tests/ci_file_durations.json").read_text(encoding="utf-8"))
    assert written == {
        "serial": {"tests/test_s.py": 15.0},
        # (3 + 1 + 8) / 2; a file present in one run of two counts 0 in the other.
        "xdist": {"tests/test_a.py": 6.0, "tests/test_new.py": 3.0},
    }


def test_loose_report_files_together_are_one_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xdist = _junit(tmp_path / "r/cpu.xml", [("tests.test_a", 4.0)])
    serial = _junit(tmp_path / "r/cpu-serial.xml", [("tests.test_s", 2.0)])
    monkeypatch.setattr(cfd, "ROOT", tmp_path)
    (tmp_path / "tests").mkdir()

    assert cfd.main([str(xdist), str(serial)]) == 0

    written = json.loads((tmp_path / "tests/ci_file_durations.json").read_text(encoding="utf-8"))
    assert written == {"serial": {"tests/test_s.py": 2.0}, "xdist": {"tests/test_a.py": 4.0}}
