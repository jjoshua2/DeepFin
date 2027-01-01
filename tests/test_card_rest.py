"""The card's rest between two generations (``block.rest_s``, simple_rl/card_rest.py): how long it is, who waits for it, what a table may ask for, and what the audit wants to see.
The last part makes a tiny line with the real supervisor, conductor and job, and takes the rest from the times of those who worked. Its block of twelve is slow, and no default run holds it:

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
from scripts import rl_vn_phase, run_block, run_checks, run_table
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


def test_it_lasts_from_the_last_work_until_the_trainer_goes_on(monkeypatch, capsys):
    clock, rest = Clock(monkeypatch), CardRest(27)
    rest.waits(played=985.0)  # 15 s ago: the rows were read since
    assert clock.slept == pytest.approx(12)
    clock.now += 0.5  # the players were told to begin
    rest.ends()
    assert "[simple_rl] the card has rested for 27.5 s, 27 s were asked for. The trainer waited 12.0 s of them" in capsys.readouterr().err
    clock.now += 100
    assert rest.says() == {"asked_s": 27.0, "last_work": 985.0, "trainer_began": 1012.5, "rested_s": 27.5, "waited_s": 12.0, "trainer_left": 1112.5}


def test_the_work_of_the_learn_step_before_counts_when_it_ended_later(monkeypatch):
    clock, rest = Clock(monkeypatch), CardRest(27)
    rest.waits(played=clock.now)
    rest.ends()
    rest.says()  # the trainer left the card at 1027
    clock.now, clock.slept = 1030.0, 0.0
    rest.waits(played=1010.0)  # its players were done before that
    assert clock.slept == pytest.approx(24)
    rest.ends()
    assert rest.says()["last_work"] == 1027.0


def test_nobody_waits_for_a_rest_that_is_over(monkeypatch):
    clock, rest = Clock(monkeypatch), CardRest(27)
    rest.waits(played=900.0)
    rest.ends()
    assert (clock.slept, rest.says()["rested_s"], rest.says()["waited_s"]) == (0, 100.0, 0.0)


@pytest.mark.parametrize("step", [-3600.0, 3600.0])
def test_a_clock_that_is_set_makes_nobody_wait_longer_than_a_whole_rest(monkeypatch, step):
    clock, rest = Clock(monkeypatch), CardRest(27)
    played, clock.step = clock.now, step
    rest.waits(played)
    assert clock.slept == (27 if step < 0 else 0)


def test_a_learn_step_for_which_nobody_waited_is_refused(monkeypatch):
    Clock(monkeypatch)
    rest = CardRest(27)
    with pytest.raises(RuntimeError, match="was to rest before this learn step, and did not"):
        rest.says()
    with pytest.raises(RuntimeError, match="nobody waited for that"):
        rest.ends()
    rest.waits(played=1000.0)
    rest.ends()
    with pytest.raises(RuntimeError, match="nobody waited for that"):  # the wait before one learn step is not another one's
        rest.ends()


# ── The learn step ─────────────────────────────────────────────────────────


def _learns(at: Path, rest: CardRest | None, before: Any = None, **more: Any) -> tuple[Path, dict[str, Any]]:
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    run = _phase_run(at)
    said = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000/model.pt", prev_trainer_checkpoint=None,
                            settings=TrainSettings(**{**_COMMON, "weight_average": "ema", **more}), before_trainer=before, rest=rest)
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
    on, said = _learns(tmp_path / "on", rest, lambda: (done.append("rest"), rest.waits(time.time())))
    assert done[:4] == ["load_window", "rest", "build_trainer", "heldout_metrics"]
    for name in ("metrics.json", "manifest.json"):
        assert bt._report(off / name) == bt._report(on / name), name
    for name in sorted(p.name for p in off.iterdir() if p.suffix == ".pt"):
        assert bt._net(off / name) == bt._net(on / name), name
    assert read(on / "metrics.json")["summary"]["card_rest"] == said["card_rest"]
    assert said["card_rest"]["rested_s"] >= 1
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
def test_players_that_stay_begin_after_the_rest(kept, monkeypatch, tmp_path, order):
    b = kept.block(order)
    rested: list[float] = []
    b.rest = CardRest(27)
    monkeypatch.setattr(b.rest, "waits", lambda played: (rested.append(played), kept.began.append("rest")))
    (tmp_path / "collect").mkdir()
    (tmp_path / "collect/stats.json").write_text(json.dumps({"procs": [{"started_at": 100.0, "wall_seconds": 60.0}, {"started_at": 101.0, "wall_seconds": 61.5}, {"started_at": 102.0, "wall_seconds": 7.0}]}))
    for g in (1, 2, 3):
        kept.began.clear()
        kept.says(why=None)
        phase = _phase(g)
        phase.d = tmp_path
        b.sealed(phase)
        assert kept.began == []
        b.rests(phase)
        at_once = order == "at_seal" and g > 1
        assert kept.began == ["rest", *([g + 1] if at_once else [])]
        b.holds.takes()
        assert kept.began == ["rest", g + 1]
        b.words = None
    assert rested == [162.5] * 3  # the last record of all


def test_players_that_end_at_the_seal_are_given_nothing_after_the_rest(kept, monkeypatch, tmp_path):
    b = kept.block()
    b.holds.taken, b.rest, b.next = {}, CardRest(27), None
    monkeypatch.setattr(b.rest, "waits", lambda _: None)
    (tmp_path / "collect").mkdir()
    (tmp_path / "collect/stats.json").write_text(json.dumps({"procs": [{"started_at": 1.0, "wall_seconds": 1.0}]}))
    phase = _phase(4)
    phase.d = tmp_path
    b.sealed(phase)
    b.rests(phase)
    assert (b.crew.ended, kept.began) == (True, [])


# ── The table ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seconds", [1, 27, run_block.REST_MOST_S])
def test_a_table_may_ask_for_it(monkeypatch, seconds):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    t = run_table.Table(_two(_table(rest_s=seconds)))
    assert t.block is not None
    assert run_block.rest_s({"block": t.block}) == seconds


@pytest.mark.parametrize(("change", "why"), [
    ({"rest_s": 0}, "is no value of it"), ({"rest_s": run_block.REST_MOST_S + 1}, "is no value of it"), ({"rest_s": True}, "is no value of it"), ({"rest_s": 27.5}, "is no value of it"),
    ({"rest_s": "27"}, "is no value of it"), ({"rest_s": 27, "stays": None}, "block.rest_s needs block.stays"), ({"rests_s": 27}, "rests_s")])
def test_a_table_may_not_ask_for_it_otherwise(monkeypatch, change, why):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    with pytest.raises(ValueError, match=why):
        run_table.Table(_two(_table(**change)))


def test_a_table_that_does_not_name_it_has_none(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    block = run_table.Table(_two(_table())).block
    assert block is not None
    assert "rest_s" not in block
    assert [run_block.rest_s(x) for x in ({"block": block}, {"block": None}, {})] == [0, 0, 0]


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
    own = {"asked_s": 27.0, "last_work": ENDS, "trainer_began": ENDS + 27.2, "rested_s": 27.2, "waited_s": 12.04, "trainer_left": ENDS + 200}
    before = {"asked_s": 27.0, "last_work": 4800.0, "trainer_began": 4827.1, "rested_s": 27.1, "waited_s": 0.0, "trainer_left": LEFT}

    def metrics(name: str, said: dict[str, Any] | None) -> None:
        (tmp_path / name / "train/metrics.json").write_text(json.dumps({"summary": {"updates": 3, **({} if said is None else {"card_rest": said})}}))

    def says(asked: int | None = 27, said: dict[str, Any] | None = own, prev: dict[str, Any] | None = before, began: float = 4827.5, base: int = 3) -> tuple[Any, Any]:
        phase.start, phase.collected = {"bases": {"A": base}, "block": {"stays": "at_seal", **({} if asked is None else {"rest_s": asked})}}, {}
        metrics("5", said)
        metrics("4", prev)
        stats = {"procs": [{"started_at": began, "wall_seconds": ENDS - began}, {"started_at": began + 1, "wall_seconds": 20.0}]}
        (tmp_path / "5/collect/stats.json").write_text(json.dumps(stats))
        phase.players_rested(stats)
        return phase.train_check({})["lever"].get("card_rest"), phase.collected.get("card_rest")

    return SimpleNamespace(says=says, own=own, before=before)


def test_the_row_of_a_generation_says_how_long_the_card_rested(audit):
    assert audit.says() == ({"rested_s": 27.2, "waited_s": 12.0}, {"asked_s": 27, "players_began_s": 27.5})
    later = {**audit.own, "last_work": ENDS + 40, "trainer_began": ENDS + 67.1}  # the trainer before was not done when the players were
    assert audit.says(said=later, prev={**audit.before, "trainer_left": ENDS + 40})[0] == {"rested_s": 27.1, "waited_s": 12.0}


def test_a_run_that_does_not_ask_says_nothing_of_it(audit):
    assert audit.says(asked=None, said=None, prev=None) == (None, None)
    with pytest.raises(ValueError, match="which the run does not ask for"):
        audit.says(asked=None)


def test_the_first_generation_of_a_run_follows_one_that_may_know_of_no_rest(audit):
    assert audit.says(prev=None, base=4) == ({"rested_s": 27.2, "waited_s": 12.0}, None)
    with pytest.raises(ValueError, match="the record of generation 4 says nothing of a rest of the card"):
        audit.says(prev=None)


@pytest.mark.parametrize(("change", "why"), [
    ({"said": None}, "was to let the card rest for 27 s, and its record says None"),
    ({"asked": 30}, "was to let the card rest for 30 s, and its record says"),
    ({"own": {"trainer_began": ENDS + 25.9}}, r"began 25\.9 s after the last work on the card, and 27 s of rest were asked for"),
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


def test_a_clock_that_differs_by_less_than_a_second_rejects_no_generation(audit):
    """A rejected generation ends its link, and a rest changes no bit."""
    assert audit.says(said={**audit.own, "trainer_began": ENDS + 26.1}, began=4826.1)[0]["rested_s"] == 26.1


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


REST = 4


def _rested(w: bt.World, n: int) -> None:
    """Every place had its rest, before the trainer and before the next players, and none was there already."""
    assert _places(w) == [(1, k, k + 1) for k in range(n)]
    assert _cuts(w) == []
    rests = _rests(w)
    assert all(min(x) >= REST for x in rests), rests
    end = read(w.run / "end.json")["generations"]["A"]
    rows = [r["lever"] for r in end]
    assert len(rows) == n
    for k, (row, (trainer, players)) in enumerate(zip(rows, rests, strict=True)):
        assert row["card_rest"]["rested_s"] == pytest.approx(trainer, abs=0.3)
        assert row["card_rest"]["waited_s"] > 0, k  # it was not long enough by itself
        if k + 1 < n:
            assert rows[k + 1]["collect"]["card_rest"] == {"asked_s": REST, "players_began_s": pytest.approx(players, abs=0.06)}
    assert "card_rest" not in rows[0]["collect"]


@pytest.fixture(scope="module")
def control(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("control") / "w", 3)


@pytest.mark.parametrize("order", run_block.STAYS)
def test_a_rest_makes_the_same_bits_and_is_there_at_every_place(vp, control, tmp_path, order):
    w = _made(_stays(vp, tmp_path / "w", 3, order, rest=REST), [0])
    assert _bits(w) == control
    _rested(w, 3)
    assert w.verified()["cut_short"] == {"times": 0, "why": {}}


def test_without_it_the_card_rests_less(vp, control, tmp_path):
    """So the rest above is the setting's."""
    w = _made(_stays(vp, tmp_path / "w", 3), [0])
    assert _bits(w) == control
    assert all(min(x) < REST for x in _rests(w)), _rests(w)
    assert "card_rest" not in (w.run / "end.json").read_text()


def test_a_block_that_loses_a_player_rests_all_the_same(vp, control, tmp_path):
    """The next generation begins a block with new players, long after the rest."""
    w = _made(_stays(vp, tmp_path / "w", 3, kills=(("early game", 2, "player"),), rest=REST), [0])
    assert _bits(w) == control
    assert _places(w) == [(1, 0, 1), (2, 0, 1), (2, 1, 2)]
    assert all(min(x) >= REST for x in _rests(w)), _rests(w)


@pytest.mark.slow
def test_a_block_of_twelve_rests_at_each_of_its_places(vp, tmp_path):
    """As the long line's blocks."""
    w = _made(_stays(vp, tmp_path / "w", 12, rest=REST), [0])
    _rested(w, 12)
    print(json.dumps({"rests": _rests(w)}))
    assert _bits(w) == _control(vp, tmp_path / "control", 12)
