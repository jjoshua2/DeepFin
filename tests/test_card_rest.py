"""The card's rest between two generations (``block.rest_s``, simple_rl/card_rest.py) and the trainer's longer wait (``block.trainer_later_s``): how long they are, who waits, what a table may
ask for, and what the audit wants to see. The last part makes a tiny line with the real supervisor, conductor and job, and takes the times from those who worked. Its blocks of twelve, the other
order of ``stays`` and a lost player are slow, and the CI leaves them out:

    python -m pytest -m slow tests/test_card_rest.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import card_rest
from chess_anti_engine.simple_rl.card_rest import CardRest
from scripts import rl_run_phase, rl_vn_phase, run_block, run_checks, run_table
from scripts.tied_prepare import read
from tests import block_tiny as bt
from tests.test_job_stays import _bits, _cuts, _places, _said, _stays
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _control
from tests.test_run_stays import _phase, _table, _two
from tests.test_run_stays import kept as kept


class Clock:
    """Both clocks of the machine. A sleep moves them, and ``step`` the one that the system may set."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now, self.step, self.slept = 1000.0, 0.0, 0.0
        monkeypatch.setattr(card_rest, "time", SimpleNamespace(time=lambda: self.now + self.step, monotonic=lambda: self.now, sleep=self.sleep))

    def sleep(self, s: float) -> None:
        assert s > 0
        self.now += s
        self.slept += s


# ── The rest ───────────────────────────────────────────────────────────────


def _nobody() -> bool:
    """No player begins when the card has rested."""
    return False


def test_it_lasts_from_the_last_work_until_the_trainer_goes_on(monkeypatch, capsys):
    clock, rest = Clock(monkeypatch), CardRest(27)
    rest.waits(985.0, _nobody)  # 15 s ago: the rows were read since
    assert clock.slept == pytest.approx(12)
    clock.now += 0.5
    rest.ends()
    assert "[simple_rl] the trainer goes to the card 27.5 s after the last work there, 27 s were asked for. It waited 12.0 s of them" in capsys.readouterr().err
    clock.now += 100
    assert rest.says() == {"asked_s": 27.0, "trainer_later_s": 0.0, "last_work": 985.0, "players_told": None, "trainer_began": 1012.5, "trainer_after_s": 27.5, "waited_s": 12.0, "trainer_left": 1112.5}


@pytest.mark.parametrize(("read", "told", "trainer"), [(15.0, 27.5, 45.5), (40.0, 40.5, 58.5)], ids=["rows read within the rest", "rows that took longer than the rest"])
def test_the_trainer_waits_longer_than_the_players_from_when_they_were_given_the_next_generation(monkeypatch, capsys, read, told, trainer):
    """Not from the last work: rows that came late would bring it closer to them."""
    clock, rest = Clock(monkeypatch), CardRest(27, 18)
    began: list[float] = []

    def begin() -> bool:
        began.append(clock.now)
        clock.now += 0.5  # so long it takes to tell them
        return True

    rest.waits(1000.0 - read, begin)
    rest.ends()
    said = rest.says()
    last = 1000.0 - read
    assert began == [last + told - 0.5]
    assert (said["players_told"] - last, said["trainer_began"] - last, said["trainer_after_s"]) == (told, trainer, trainer)
    assert said["waited_s"] == clock.slept == trainer - read - 0.5
    assert f"the trainer goes to the card {trainer} s after the last work there, 45 s were asked for" in capsys.readouterr().err


@pytest.mark.parametrize(("read", "trainer"), [(15.0, 45.0), (40.0, 45.0), (60.0, 60.0)])
def test_where_no_player_begins_the_longer_wait_counts_from_the_rest(monkeypatch, read, trainer):
    """At the first place of a block, and at the last, where the players' ends take longer than the rest."""
    clock, rest = Clock(monkeypatch), CardRest(27, 18)
    rest.waits(1000.0 - read, _nobody)
    rest.ends()
    assert clock.now - (1000.0 - read) == trainer
    assert rest.says()["players_told"] is None


def test_players_who_began_after_one_rest_are_not_said_to_have_begun_after_the_next(monkeypatch):
    """The last place of a block follows one where they did."""
    clock, rest = Clock(monkeypatch), CardRest(27, 18)
    for begins in (True, False):
        rest.waits(clock.now, lambda begins=begins: begins)
        rest.ends()
        assert (rest.says()["players_told"] is not None) is begins


def test_nobody_waits_for_a_rest_that_is_over(monkeypatch):
    clock, rest = Clock(monkeypatch), CardRest(27)
    rest.waits(900.0, _nobody)
    rest.ends()
    assert (clock.slept, rest.says()["trainer_after_s"], rest.says()["waited_s"]) == (0, 100.0, 0.0)


@pytest.mark.parametrize(("step", "waits"), [(-5.0, 32.0), (-3600.0, 54.0), (3600.0, 0.0)])
def test_a_clock_that_is_set_costs_some_seconds_and_never_more_than_two_rests(monkeypatch, step, waits):
    clock, rest = Clock(monkeypatch), CardRest(27)
    last, clock.step = clock.now, step
    rest.waits(last, _nobody)
    assert clock.slept == waits
    rest.ends()
    assert (rest.says()["trainer_after_s"] >= 27) is (step > -27)  # so a small step rejects no generation


def test_a_clock_that_is_set_while_the_trainer_waits_longer_does_the_same(monkeypatch):
    clock, rest = Clock(monkeypatch), CardRest(27, 18)
    for step, waits in ((-5.0, 27 + 18), (-3600.0, 27 + 36)):
        clock.step, clock.slept, last = 0.0, 0.0, clock.now

        def begin(step: float = step) -> bool:
            clock.step = step
            return False  # so that the longer wait counts from before the step

        rest.waits(last, begin)
        assert clock.slept == waits + (5 if step == -5 else 0)


def test_a_learn_step_for_which_nobody_waited_is_refused(monkeypatch):
    Clock(monkeypatch)
    rest = CardRest(27)
    with pytest.raises(RuntimeError, match="was to rest before this learn step, and did not"):
        rest.says()
    with pytest.raises(RuntimeError, match="nobody waited for that"):
        rest.ends()
    rest.waits(1000.0, _nobody)
    rest.ends()
    with pytest.raises(RuntimeError, match="nobody waited for that"):  # the wait before one learn step is not another one's
        rest.ends()


# ── The learn step ─────────────────────────────────────────────────────────


def _learns(at: Path, rest: CardRest | None, before: Any = None, **more: Any) -> tuple[Path, dict[str, Any]]:
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    run = _phase_run(at)
    said = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000/model.pt", prev_trainer_checkpoint=None,
                            settings=TrainSettings(**_COMMON, weight_average="ema", **more), before_trainer=before, rest=rest)
    return run / "gen_0001/train", said


def test_the_learn_step_reads_its_rows_during_the_rest_and_makes_its_trainer_after_it(tmp_path, monkeypatch):
    """The same nets and reports, but for what the rest itself says."""
    import time

    from chess_anti_engine.simple_rl import learn

    done: list[str] = []
    for name in ("load_window", "build_trainer", "heldout_metrics"):
        real = getattr(learn, name)
        monkeypatch.setattr(learn, name, lambda *a, _real=real, _name=name, **kw: (done.append(_name), _real(*a, **kw))[1])
    off, _ = _learns(tmp_path / "off", None)
    assert "card_rest" not in (off / "metrics.json").read_text()
    done.clear()
    rest = CardRest(1)
    on, said = _learns(tmp_path / "on", rest, lambda: (done.append("rest"), rest.waits(time.time(), _nobody)))
    assert done[:5] == ["build_trainer", "load_window", "rest", "build_trainer", "heldout_metrics"]  # the first makes generation 0, which is this test's own
    for name in ("metrics.json", "manifest.json"):
        assert bt._report(off / name) == bt._report(on / name), name
    for name in sorted(p.name for p in off.iterdir() if p.suffix == ".pt"):
        assert bt._net(off / name) == bt._net(on / name), name
    assert read(on / "metrics.json")["summary"]["card_rest"] == said["card_rest"]
    assert said["card_rest"]["trainer_after_s"] >= 1
    assert said["card_rest"]["trainer_left"] > said["card_rest"]["trainer_began"]


def test_a_learn_step_without_the_wait_or_with_work_before_it_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="nobody waited for that"):
        _learns(tmp_path / "a", CardRest(1))
    with pytest.raises(ValueError, match="so the card would not rest"):
        _learns(tmp_path / "b", CardRest(1), policy_prior_mix=0.5, prior_mix_source="reference", prior_mix_reference="/net")


def test_only_a_job_that_stays_can_keep_it(tmp_path, monkeypatch):
    """The table refuses it without one. A start record that says so all the same gets no generation without its rest."""
    from chess_anti_engine.simple_rl import collect, learn

    monkeypatch.setattr(rl_vn_phase, "settings", lambda _: (SimpleNamespace(collect_procs=1), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda *_: None)
    monkeypatch.setattr(collect, "collect_generation", lambda **_: None)
    monkeypatch.setattr(learn, "train_generation", lambda **_: pytest.fail("it learns"))
    phase: Any = SimpleNamespace(run=tmp_path, loop=tmp_path, d=tmp_path / "gen_0005", prev=tmp_path / "gen_0004", g=5, line="M", resume_files=False, actor=lambda: {"path": "/n"}, collect_check=lambda: None,
                                 start={"train_jsonl": "/t", "pause": "/p", "block": {"rest_s": 27}, "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}})
    with pytest.raises(ValueError, match="only a job that stays for its block lets the card rest"):
        rl_vn_phase.produce(phase, "M-5")


# ── The players ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("order", run_block.STAYS)
def test_players_that_stay_begin_after_the_rest(kept, monkeypatch, order):
    """And whoever keeps the rest learns whether they did, because the trainer's longer wait counts from there."""
    b = kept.block(order)
    rested: list[float] = []
    told: list[bool] = []
    b.rest = CardRest(27)
    monkeypatch.setattr(b.rest, "waits", lambda last, begin: (rested.append(last), kept.began.append("rest"), told.append(begin())))
    for g in (1, 2, 3):
        kept.began.clear()
        kept.says(why=None)
        phase = _phase(g)
        phase.last_work = lambda g=g: 160.0 + g
        b.sealed(phase)
        assert kept.began == []
        b.rests(phase)
        at_once = order == "at_seal" and g > 1
        assert kept.began == ["rest", *([g + 1] if at_once else [])]
        assert told.pop() is at_once
        b.holds.takes()
        assert kept.began == ["rest", g + 1]
        b.words = None
    assert rested == [161.0, 162.0, 163.0]


def test_players_that_end_at_the_seal_are_given_nothing_after_the_rest(kept, monkeypatch):
    b = kept.block()
    b.holds.taken, b.rest, b.next = {}, CardRest(27), None
    told: list[bool] = []
    monkeypatch.setattr(b.rest, "waits", lambda _, begin: told.append(begin()))
    phase = _phase(4)
    phase.last_work = lambda: 1.0
    b.sealed(phase)
    b.rests(phase)
    assert (b.crew.ended, kept.began, told) == (True, [], [False])


def test_players_that_could_not_be_given_the_next_generation_were_not(kept, monkeypatch):
    """The trainer then waits as at a place where nobody begins."""
    def fails(*_):
        raise RuntimeError("a player is gone")

    monkeypatch.setattr(rl_run_phase, "_plays_early", fails)
    b = kept.block()
    b.holds.taken, b.rest = {}, CardRest(27)
    told: list[bool] = []
    monkeypatch.setattr(b.rest, "waits", lambda _, begin: told.append(begin()))
    kept.says(why=None)
    kept.says(why=None)
    phase = _phase(4)
    phase.last_work = lambda: 1.0
    b.sealed(phase)
    b.rests(phase)
    assert (b.ends, b.crew.ended, told) == ("a player is gone", True, [False])


def test_a_block_takes_both_lengths_from_the_table(kept):
    assert kept.block().rest is None
    link: Any = None
    rest = rl_run_phase.Block(link, "at_seal", 27, 18).rest
    assert rest is not None
    assert (rest.seconds, rest.later) == (27, 18)


# ── The table ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seconds", [1, 27, run_block.REST_MOST_S])
def test_a_table_may_ask_for_it(monkeypatch, seconds):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    t = run_table.Table(_two(_table(rest_s=seconds)))
    assert t.block is not None
    assert (run_block.rest_s({"block": t.block}), run_block.trainer_later_s({"block": t.block})) == (seconds, 0)
    t = run_table.Table(_two(_table(rest_s=27, trainer_later_s=seconds)))
    assert t.block is not None
    assert (run_block.rest_s({"block": t.block}), run_block.trainer_later_s({"block": t.block})) == (27, seconds)


@pytest.mark.parametrize(("change", "why"), [
    ({"rest_s": 0}, "is no value of it"), ({"rest_s": run_block.REST_MOST_S + 1}, "is no value of it"), ({"rest_s": True}, "is no value of it"), ({"rest_s": 27.5}, "is no value of it"),
    ({"rest_s": "27"}, "is no value of it"), ({"rest_s": 27, "stays": None}, "block.rest_s needs block.stays"), ({"rests_s": 27}, "rests_s"),
    ({"rest_s": 27, "trainer_later_s": 0}, "is no value of it"), ({"rest_s": 27, "trainer_later_s": run_block.REST_MOST_S + 1}, "is no value of it"), ({"rest_s": 27, "trainer_later_s": 18.5}, "is no value of it"),
    ({"trainer_later_s": 18}, "block.trainer_later_s needs block.rest_s"), ({"rest_s": 27, "trainer_later_s": 18, "stays": "after_first_update"}, "and block.stays at_seal"),
    ({"rest_s": 27, "trainer_later_s": 18, "stays": None}, "and block.stays at_seal")])
def test_a_table_may_not_ask_for_it_otherwise(monkeypatch, change, why):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    with pytest.raises(ValueError, match=why):
        run_table.Table(_two(_table(**change)))


def test_a_table_that_does_not_name_it_has_none(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    block = run_table.Table(_two(_table())).block
    assert block is not None
    assert not {"rest_s", "trainer_later_s"} & set(block)
    assert [f(x) for f in (run_block.rest_s, run_block.trainer_later_s) for x in ({"block": block}, {"block": None}, {})] == [0] * 6


# ── The audit ──────────────────────────────────────────────────────────────

ENDS, LEFT = 5000.0, 4990.0  # the last record of generation 5's players, and when the trainer of generation 4 left the card


@pytest.fixture
def audit(tmp_path, monkeypatch) -> Any:
    """Generation 5 of a line that began at 3. ``says`` writes what the trainers and players say, and gives the generation's row."""
    monkeypatch.setattr(run_checks.VpPhase, "train_check", lambda *_: {"lever": {}})
    phase: Any = object.__new__(run_checks.RunPhase)
    phase.line, phase.g, phase.d, phase.prev = "A", 5, tmp_path / "5", tmp_path / "4"
    for name in ("5/train", "5/collect", "4/train"):
        (tmp_path / name).mkdir(parents=True)
    own = {"asked_s": 27.0, "trainer_later_s": 0.0, "last_work": ENDS, "players_told": ENDS + 27.1, "trainer_began": ENDS + 27.2, "waited_s": 12.04, "trainer_left": ENDS + 200}
    before = {"asked_s": 27.0, "trainer_later_s": 0.0, "last_work": 4800.0, "players_told": 4827.0, "trainer_began": 4827.1, "waited_s": 0.0, "trainer_left": LEFT}

    def metrics(name: str, said: dict[str, Any] | None) -> None:
        (tmp_path / name / "train/metrics.json").write_text(json.dumps({"summary": {"updates": 3, **({} if said is None else {"card_rest": said})}}))

    def says(asked: int | None = 27, said: dict[str, Any] | None = own, prev: dict[str, Any] | None = before, began: float = 4827.5, base: int = 3, later: int = 0) -> tuple[Any, Any]:
        phase.start, phase.collected = {"bases": {"A": base}, "block": {"stays": "at_seal", **({} if asked is None else {"rest_s": asked}), **({"trainer_later_s": later} if later else {})}}, {}
        metrics("5", said)
        metrics("4", prev)
        stats = {"procs": [{"started_at": began, "wall_seconds": ENDS - began}, {"started_at": began + 1, "wall_seconds": 20.0}]}
        (tmp_path / "5/collect/stats.json").write_text(json.dumps(stats))
        phase.players_rested(stats)
        return phase.train_check({})["lever"].get("card_rest"), phase.collected.get("card_rest")

    waits = {"said": {**own, "trainer_later_s": 18.0, "trainer_began": ENDS + 45.2}, "prev": {**before, "trainer_later_s": 18.0, "trainer_began": 4845.1}, "later": 18}
    return SimpleNamespace(says=says, own=own, before=before, phase=phase, waits=waits)


def test_the_row_of_a_generation_says_how_long_the_card_rested(audit):
    assert audit.says() == ({"trainer_after_s": 27.2, "waited_s": 12.0}, {"asked_s": 27, "players_after_s": 27.5})
    later = {**audit.own, "last_work": ENDS + 40, "trainer_began": ENDS + 67.1}  # the trainer before was not done when the players were
    assert audit.says(said=later, prev={**audit.before, "trainer_left": ENDS + 40})[0] == {"trainer_after_s": 27.1, "waited_s": 12.0}


def test_the_row_says_by_how_much_the_trainer_came_later_than_the_players(audit):
    assert audit.says(**audit.waits) == ({"trainer_after_s": 45.2, "waited_s": 12.0}, {"asked_s": 27, "players_after_s": 27.5, "trainer_after_players_s": 17.6})
    began = {**audit.waits, "prev": {**audit.waits["prev"], "players_told": None}, "began": 4850.0}  # as at the first place of a block: after the trainer's first update
    assert audit.says(**began)[1] == {"asked_s": 27, "players_after_s": 50.0}


def test_the_last_work_is_the_players_or_that_of_the_learn_step_beside_them(audit):
    audit.says()
    assert audit.phase.last_work() == ENDS  # of the player that ended last
    with pytest.raises(ValueError, match=r"by the records it was at 5003\.0"):
        audit.says(prev={**audit.before, "trainer_left": ENDS + 3})
    assert audit.phase.last_work() == ENDS + 3
    audit.says(prev=None, base=4)
    assert audit.phase.last_work() == ENDS


def test_a_run_that_does_not_ask_says_nothing_of_it(audit):
    assert audit.says(asked=None, said=None, prev=None) == (None, None)
    with pytest.raises(ValueError, match="which the run does not ask for"):
        audit.says(asked=None)


def test_the_first_generation_of_a_run_follows_one_that_may_know_of_no_rest(audit):
    assert audit.says(prev=None, base=4) == ({"trainer_after_s": 27.2, "waited_s": 12.0}, None)
    with pytest.raises(ValueError, match="the record of generation 4 says nothing of a rest of the card"):
        audit.says(prev=None)


@pytest.mark.parametrize(("change", "why"), [
    ({"said": None}, "was to let the card rest for 27 s and to wait 0 s longer than the players, and its record says nothing"),
    ({"asked": 30}, "was to let the card rest for 30 s and to wait 0 s longer than the players, and its record says"),
    ({"own": {"trainer_began": ENDS + 25.9}}, r"began 25\.9 s after the last work on the card, and 27 s were asked for"),
    ({"own": {"last_work": ENDS - 20}}, "and by the records it was at 5000.0"),  # it counted from a player that was not the last one
    ({"before": {"trainer_left": ENDS + 5}}, "and by the records it was at 5005.0"),  # it forgot the learn step beside them
    ({"began": 4825.9}, r"a player of generation 5 began 25\.9 s after the last work of the one before, and 27 s of rest were asked for")])
def test_a_rest_that_was_shorter_than_asked_is_refused(audit, change, why):
    args = {k: x for k, x in change.items() if k not in ("own", "before")}
    if "own" in change:
        args["said"] = {**audit.own, **change["own"]}
    if "before" in change:
        args["prev"] = {**audit.before, **change["before"]}
    with pytest.raises(ValueError, match=why):
        audit.says(**args)


@pytest.mark.parametrize(("who", "change", "why"), [
    ("said", {"trainer_later_s": 0.0}, "was to let the card rest for 27 s and to wait 18 s longer than the players, and its record says"),
    ("said", {"trainer_began": ENDS + 43.9}, r"began 43\.9 s after the last work on the card, and 45 s were asked for"),
    ("said", {"trainer_began": ENDS + 50, "players_told": ENDS + 40}, r"began 10\.0 s after the players had been given the next generation, and 18 s were asked for"),  # its rows came late
    ("prev", {"players_told": None}, r"a player of generation 5 began 17\.6 s before the trainer of the one before, which says that nobody had been given that generation")])
def test_a_trainer_that_waited_less_than_asked_after_the_players_is_refused(audit, who, change, why):
    with pytest.raises(ValueError, match=why):
        audit.says(**{**audit.waits, who: {**audit.waits[who], **change}})


def test_a_trainer_that_waited_longer_than_the_run_asks_for_is_refused(audit):
    with pytest.raises(ValueError, match="and to wait 0 s longer than the players, and its record says"):
        audit.says(**{**audit.waits, "later": 0})


def test_a_clock_that_differs_by_less_than_a_second_rejects_no_generation(audit):
    """A rejected generation ends its link, and a rest changes no bit."""
    assert audit.says(said={**audit.own, "trainer_began": ENDS + 26.1}, began=4826.1)[0]["trainer_after_s"] == 26.1
    near = {**audit.waits, "said": {**audit.waits["said"], "players_told": ENDS + 27.9, "trainer_began": ENDS + 45}}
    assert audit.says(**near)[0]["trainer_after_s"] == 45.0


# ── A tiny line ────────────────────────────────────────────────────────────


def _rests(w: bt.World) -> list[tuple[float, float]]:
    """Of each place of a block but the last: seconds from the last work, by those who did it, to the trainer's build and to the first player of the next generation. Nothing here is taken
    from what the rest says of itself."""
    out, left = [], 0.0
    dirs = w.generations()
    for k, d in enumerate(dirs):
        last = max(left, *(p["started_at"] + p["wall_seconds"] for p in read(d / "collect/stats.json")["procs"]))
        after = [min(p["started_at"] for p in read(dirs[k + 1] / "collect/stats.json")["procs"])] if k + 1 < len(dirs) else [float("inf")]
        out.append((_said(w, k, "trainer_build_started").wall_ns / 1e9 - last, after[0] - last))
        left = _said(w, k, "post_train_readings").wall_ns / 1e9
    return out


REST, LATER = 4, 3


def _rested(w: bt.World, n: int, later: int = 0) -> None:
    """Every place had its rest, before the trainer and before the next players, and the trainer came so much later than they. None of that was there by itself."""
    assert _places(w) == [(1, k, k + 1) for k in range(n)]
    assert _cuts(w) == []
    rests = _rests(w)
    assert all(trainer >= REST + later and players >= REST for trainer, players in rests), rests
    rows = [r["lever"] for r in read(w.run / "end.json")["generations"]["A"]]
    assert len(rows) == n
    for k, (row, (trainer, players)) in enumerate(zip(rows, rests, strict=True)):
        assert row["card_rest"]["trainer_after_s"] == pytest.approx(trainer, abs=0.3)
        assert row["card_rest"]["waited_s"] > 0, k  # it was not long enough by itself
        if k + 1 == n:
            continue
        said = rows[k + 1]["collect"]["card_rest"]
        assert said.pop("trainer_after_players_s", 0) == pytest.approx(max(trainer - players, 0), abs=0.3)
        assert said == {"asked_s": REST, "players_after_s": pytest.approx(players, abs=0.06)}
        if later:
            assert (players < trainer) is (k > 0), rests  # at the first place they begin after the first update
            assert k == 0 or later - 1 < trainer - players, rests
    assert "card_rest" not in rows[0]["collect"]


@pytest.fixture(scope="module")
def control(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("control") / "w", 3)


@pytest.mark.parametrize(("order", "later"), [("at_seal", 0), ("at_seal", LATER), pytest.param("after_first_update", 0, marks=pytest.mark.slow)])
def test_a_rest_makes_the_same_bits_and_is_there_at_every_place(vp, control, tmp_path, order, later):
    w = _made(_stays(vp, tmp_path / "w", 3, order, rest=REST, later=later), [0])
    assert _bits(w) == control
    _rested(w, 3, later)
    assert w.verified()["cut_short"] == {"times": 0, "why": {}}


def test_without_it_the_card_rests_less(vp, control, tmp_path):
    """So the rest above is the setting's."""
    w = _made(_stays(vp, tmp_path / "w", 3), [0])
    assert _bits(w) == control
    assert all(min(x) < REST for x in _rests(w)), _rests(w)
    assert "card_rest" not in (w.run / "end.json").read_text()


@pytest.mark.slow
def test_a_block_that_loses_a_player_rests_all_the_same(vp, control, tmp_path):
    """The next generation begins a block with new players, long after the rest."""
    w = _made(_stays(vp, tmp_path / "w", 3, kills=(("early game", 2, "player"),), rest=REST, later=LATER), [0])
    assert _bits(w) == control
    assert _places(w) == [(1, 0, 1), (2, 0, 1), (2, 1, 2)]
    assert all(min(x) >= REST for x in _rests(w)), _rests(w)


@pytest.fixture(scope="module")
def twelve(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("twelve") / "w", 12)


@pytest.mark.slow
@pytest.mark.parametrize("later", [0, LATER])
def test_a_block_of_twelve_rests_at_each_of_its_places(vp, twelve, tmp_path, later):
    """As the long line's blocks."""
    w = _made(_stays(vp, tmp_path / "w", 12, rest=REST, later=later), [0])
    print(json.dumps({"later": later, "rests": _rests(w)}))
    _rested(w, 12, later)
    assert _bits(w) == twelve
