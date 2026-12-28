"""Reviewer's checks of #2232, on this side branch only: what a difference does to a line and how it goes on, a learn step that is lost after it carried, and what is carried
for a window of three generations."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl import presentation_ledger as pl
from chess_anti_engine.simple_rl.learn import TrainSettings
from scripts.tied_prepare import read
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED
from tests import test_presentation_ledger as unit
from tests import test_run_older_net as older
from tests.test_presentation_ledger import run as run  # noqa: PLC0414
from tests.test_run_block_line import _line, _made
from tests.test_run_block_line import vp as vp  # noqa: PLC0414

LEDGER = Path(pl.__file__)
THERE = "    if other := _differences(full, one, before):\n"
MARK = "REVIEW_DIFFERS"  # a file that names the generation in which the record of the one before is to say otherwise


@pytest.fixture(scope="module")
def differs() -> Iterator[None]:
    text = LEDGER.read_text()
    assert text.count(THERE) == 1
    LEDGER.write_text(text.replace(THERE, (
        "    import os\n"
        f"    mark = Path(os.environ.get('{MARK}', '/nowhere'))\n"
        "    if mark.exists() and int(mark.read_text()) == generation:\n"
        "        one.histograms[1]['holdout_rows'] += 1\n") + THERE))
    yield
    LEDGER.write_text(text)


@pytest.fixture(scope="module")
def four(vp: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    return older._control(vp, tmp_path_factory.mktemp("four") / "w", 4)


def _blocks_of_two(vp: Any, at: Path, n: int, mark: int) -> Any:
    w = _line(vp, at, n, 2, two=True, ahead={}, older=True)
    w.has(meets={str(w.base + g): f"{w.base + g + 1}-early game" for g in range(1, n, 2)})
    (at.parent / f"{at.name}.mark").write_text(str(w.base + mark))
    w.env[MARK] = str(at.parent / f"{at.name}.mark")
    return w


def test_a_difference_pauses_the_line_and_it_goes_on_with_the_same_bits_once_the_cause_is_gone(vp: Any, differs: None, four: dict[str, str], tmp_path: Path) -> None:
    w = _blocks_of_two(vp, tmp_path / "w", 4, 3)
    code = w.does("run")
    print("exit", code, w.said[-1500:])
    assert code == EXIT_PAUSED
    d = w.folder(3)
    assert (d / "collect/manifest.json").exists()
    assert not (d / "train/manifest.json").exists()
    assert not (d / "phase.json").exists()
    log = next(p for p in sorted((w.run / "jobs").glob(f"A-{w.base + 3}_*.log"))).read_text()
    assert f"RuntimeError: presentation ledger: before generation {w.base + 3} the record of generation {w.base + 2} says otherwise than the count" in log
    print("in train/ after the failure:", sorted(str(p.relative_to(d)) for p in (d / "train").rglob("*")) if (d / "train").exists() else None)
    Path(w.env[MARK]).unlink()
    assert w.resumes() == 0, w.said[-3000:]
    assert w.verified()["seal"]
    assert older._ledgers(w) == ["counted", "carried", "counted", "carried"]
    assert w.bits() == four


def test_a_difference_that_stays_ends_the_link_for_good_at_the_second_try(vp: Any, differs: None, tmp_path: Path) -> None:
    w = _blocks_of_two(vp, tmp_path / "w", 2, 1)
    codes = w.to_its_end()
    print("exit codes", codes, w.said[-1500:])
    assert codes == [EXIT_PAUSED, EXIT_STOPPED]
    assert not (w.folder(1) / "phase.json").exists()


@pytest.mark.parametrize("stage", ["first_update", "last_update", "post_train_readings"])
def test_a_learn_step_that_is_lost_after_it_carried_is_made_again_from_the_count(vp: Any, four: dict[str, str], tmp_path: Path, stage: str) -> None:
    w = _made(older._older(vp, tmp_path / "w", 3, ((stage, 2, "job"),)), [EXIT_PAUSED, 0])
    lost = [p.read_text() for p in sorted((w.run).glob(f"jobs/A-{w.base + 2}_a00_*.log"))]
    assert len(lost) == 1
    assert older._ledgers(w) == ["counted", "counted", "carried"]
    assert w.bits() == {k: x for k, x in four.items() if not k.startswith(f"gen_{w.base + 4:04d}/")}


# ── A window of three generations ──────────────────────────────────────────


@pytest.fixture
def three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(unit, "SETTINGS", TrainSettings(presentations=3, holdout_frac=0.25))
    for g in range(1, unit.LAST + 2):
        unit._seal_collect(tmp_path, g)
        if g <= unit.LAST:
            unit._seal_train(tmp_path, g)
    return tmp_path


def test_what_is_carried_for_a_window_of_three(three: Path) -> None:
    """Says what happens, and passes either way."""
    s, g = unit.SETTINGS, unit.LAST + 1
    window = learn.phase_generations(g, s)
    assert window == [4, 5, 6]
    both = pl.read(three, g, s, sealed=unit._sealed(three))
    one = pl.read(three, g, s, sealed=unit._sealed(three), carry=True)
    print("compared:", both.said["way"], "equals" in both.said, "; carried:", one.said["way"], sorted(one.counts))
    for name, ledger in (("counted", both), ("carried", one)):
        bad = []
        for k in window:  # learn.train_generation's guard
            rows = np.flatnonzero(~learn.holdout_mask({"game_id": unit._games(k)}, s.holdout_frac))
            seen = ledger.counts.get(k, np.zeros(int(rows.max(initial=-1)) + 1, np.int64))
            if not np.all(seen[rows] == g - k):
                bad.append((k, sorted(set(seen[rows].tolist())), g - k))
        print(f"WINDOW OF THREE: {name}: the guard refuses (generation, counts, expected) {bad}")


def test_a_wrong_sealed_histogram_stops_every_later_compare_until_a_count_was_sealed(run: Path) -> None:
    """How a line gets out: a generation made at the pin that only counts seals the right ones again."""
    s = unit.SETTINGS
    unit._edit(run, lambda m: m["summary"]["presentation_histograms"]["2"].update(histogram={"1": 18}))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="the histogram of generation 2"):
            pl.read(run, unit.LAST + 1, s, sealed=unit._sealed(run))
    unit._seal_train(run, unit.LAST + 1)  # as the pin before does it: from the count
    unit._seal_collect(run, unit.LAST + 2)
    assert pl.read(run, unit.LAST + 2, s, sealed=unit._sealed(run, unit.LAST + 1)).said["way"] == "counted"
    assert "equals" in pl.read(run, unit.LAST + 2, s, sealed=unit._sealed(run, unit.LAST + 1)).said


def test_the_ways_leave_the_random_numbers_alone(run: Path) -> None:
    np.random.seed(5)
    before = json.dumps([np.random.get_state()[1].tolist(), np.random.get_state()[2]])  # pyright: ignore
    for carry in (True, False):
        pl.read(run, unit.LAST + 1, unit.SETTINGS, sealed=unit._sealed(run), carry=carry)
    assert json.dumps([np.random.get_state()[1].tolist(), np.random.get_state()[2]]) == before  # pyright: ignore


def test_an_older_record_that_is_damaged_in_a_block_is_seen_at_the_next_count_only(run: Path) -> None:
    path = unit._train(run, 2) / learn.PRESENTED
    path.write_bytes(path.read_bytes()[:-1])
    assert pl.read(run, unit.LAST + 1, unit.SETTINGS, sealed=unit._sealed(run), carry=True).carried
    with pytest.raises(ValueError, match=r"gen_0002.*does not match the sealed training phase"):
        pl.read(run, unit.LAST + 1, unit.SETTINGS, sealed=unit._sealed(run))
    assert read(unit._train(run, 2) / "manifest.json")["generation"] == 2
    assert os.environ.get(MARK) is None
