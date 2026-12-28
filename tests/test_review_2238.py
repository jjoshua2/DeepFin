"""This branch only: a reviewer's losses at a turn. ``turned``: the job has said that it goes on, and has not opened its log yet. ``unmarking``: its players' words are in the log, and the
mark of early play is still there. The others are block_tiny's own."""
from __future__ import annotations

import json
import time

import pytest

from scripts import run_control
from scripts.vm_control import EXIT_PAUSED
from tests.test_job_stays import _bits, _cuts, _places, _stays
from tests.test_run_block_line import LOST
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _control, _older


@pytest.fixture(scope="module")
def three(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("three") / "w", 3)


def _tells(w, codes) -> None:
    records = []
    for p in sorted((w.run / "jobs").glob("A-*.json")):
        r, log = json.loads(p.read_text()), p.with_suffix(".log").read_text()
        records.append([p.stem, r["code"], r["interrupted"], r.get("output"), "played" if run_control.played(log) else "no move", "RUN_ADMITTED" in log.splitlines()])
    print(json.dumps({"codes": codes, "records": records, "end": (w.run / "end.json").exists(), "stopped": (w.run / "stopped.json").exists()}, indent=1))
    print("SAID", w.said[-2500:])


@pytest.mark.slow
@pytest.mark.parametrize("who", ["job", "conductor", "supervisor", "all", "player"])
@pytest.mark.parametrize("stage", ["turned", "told", "let in", "unmarking"])
def test_a_loss_between_the_turn_and_the_admission(vp, three, tmp_path, stage, who):
    w = _stays(vp, tmp_path / "w", 3, kills=((stage, 3, who),))
    codes = [w.does("run")]
    while codes[-1] != 0 and len(codes) < 4:
        codes.append(w.resumes())
    _tells(w, codes)
    assert len(w.killed()) == 1
    assert codes in ([EXIT_PAUSED, 0], [LOST, 0], [0]), codes
    assert w.verified()["seal"]
    assert _bits(w) == three
    print(_places(w), _cuts(w))


@pytest.mark.slow
def test_the_same_loss_where_every_generation_has_a_job(vp, three, tmp_path):
    """The line's present setting, at its own moment between the turn and the log."""
    w = _older(vp, tmp_path / "w", 3, trainer_first=True, beside=True, kills=(("turn", 3, "job"),))
    codes = w.to_its_end(4)
    _tells(w, codes)
    assert codes == [EXIT_PAUSED, 0]
    assert _bits(w) == three


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["turned", "told", "let in", "asked", "receipt_written"])
def test_a_game_in_that_moment(vp, three, tmp_path, stage):
    """The owner's PAUSE falls there. Everybody is gone within seconds, and the run goes on afterwards."""
    w = _stays(vp, tmp_path / "w", 3)
    w.has(pauses=[stage, w.base + 3])
    code = w.does("run")
    gone = time.time() - float(w.met("paused").read_text())
    (w.run / "PAUSE").unlink()
    codes = [code] if stage == "receipt_written" else [code, w.resumes()]  # the last generation is complete then
    _tells(w, codes)
    print("gone after", round(gone, 1))
    assert codes == ([0] if stage == "receipt_written" else [EXIT_PAUSED, 0])
    assert gone < (25 if stage == "asked" else 15)  # the job is held for 20 s; nobody looks for a marker while the supervisor waits for its answer
    assert w.verified()["seal"]
    assert _bits(w) == three


@pytest.mark.slow
@pytest.mark.parametrize("way", ["stays", "today"])
def test_a_job_alone_is_lost_with_its_receipt_written(vp, tmp_path, way):
    """The supervisor's rule for that is older than this change: no replay of a complete output."""
    kills = (("receipt_written", 2, "job"),)
    w = _stays(vp, tmp_path / "w", 3, kills=kills) if way == "stays" else _older(vp, tmp_path / "w", 3, trainer_first=True, beside=True, kills=kills)
    codes = [w.does("run")]
    _tells(w, codes)
    assert w.killed()
    assert codes == [13]


@pytest.mark.slow
@pytest.mark.parametrize("way", ["stays", "today"])
def test_an_ordinary_error_when_the_players_begin_early(vp, three, tmp_path, way):
    """It should cost the early play, and not the generation that is learning."""
    w = _stays(vp, tmp_path / "w", 3) if way == "stays" else _older(vp, tmp_path / "w", 3, trainer_first=True, beside=True)
    w.has(early_fails=w.base + 3)
    codes = [w.does("run")]
    while codes[-1] != 0 and len(codes) < 3:
        codes.append(w.resumes())
    _tells(w, codes)
    assert w.met("failed early").exists()
    assert _bits(w) == three
    assert codes == [0]


def test_players_that_were_told_another_plan_are_not_gone_on_with(vp, three, tmp_path):
    """At the turn the job draws the generation anew, and says what differs. New players make it."""
    w = _stays(vp, tmp_path / "w", 3)
    w.has(other_plan=w.base + 3)
    codes = w.to_its_end(3)
    _tells(w, codes)
    assert codes == [0]
    assert _cuts(w) == [(3, "it was played by another plan than the one at its turn, which differs in plan.opening_cursor_before")]
    assert _bits(w) == three
