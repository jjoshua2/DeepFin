"""A collect that is sealed while its processes are still ending (``collect.Leaving``, a table's ``seal_beside_ends``): the same data, and a process that ends with an error after
its last record stops the generation as it does without it."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.common import stage_done
from scripts import rl_vn_phase, run_block, run_checks, run_table
from scripts.simple_rl_collect_gates import content_digest
from scripts.tied_prepare import read
from scripts.vm_control import EXIT_PAUSED
from tests import run_tiny as rt
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_run_block_line import _by_single_jobs, _line, _loaded_ahead, _made
from tests.test_run_block_line import vp as vp
from tests.test_simple_rl_collect_procs import _collect
from tests.test_simple_rl_sibling import _fresh_run, _settings
from tests.test_simple_rl_sibling import run as run  # the module-scoped collect

MAY_END = "may-end"  # beside the run's generations: how the processes end, {number: exit code}


def _ends_late(spec: collect_mod.ProcSpec) -> None:
    """A collect process whose end waits, as one does that holds the card. What it plays and writes is the real one's."""
    collect_mod._enter_proc(spec)
    collect_mod._play_proc(spec)
    says, deadline = Path(spec.run_dir) / MAY_END, time.monotonic() + 300
    while not says.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    os._exit(json.loads(says.read_text())[str(spec.proc)])


@pytest.fixture
def late(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The place of a collect of two such processes, and ``ends`` to let them go."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(collect_mod, "_proc_main", _ends_late)

    def ends(first: int = 0, second: int = 0) -> None:
        (tmp_path / "new").write_text(json.dumps({"0": first, "1": second}))
        (tmp_path / "new").replace(tmp_path / "late" / MAY_END)

    return SimpleNamespace(at=tmp_path, gen=tmp_path / "late/gen_0001/collect", ends=ends)


def test_the_collect_is_sealed_before_its_processes_have_ended(late, monkeypatch, capsys):
    """With the data of a collect that waits for them."""
    with collect_mod.Leaving() as leaving:
        _collect(late.at, "late", 2, leaving=leaving)
        assert [c.exitcode for c in leaving.children] == [None, None]
        assert stage_done(late.gen)
        leaving.looks()
        assert not (late.gen / collect_mod.PLAYERS_ENDED).exists()
        late.ends()
        for c in leaving.children:
            c.join()
        leaving.looks()
        ended = read(late.gen / collect_mod.PLAYERS_ENDED)
        assert ended["exit_codes"] == {"0": 0, "1": 0}
        assert ended["seconds"] >= ended["waited_seconds"] >= 0
        assert "generation 1: its players were seen to be gone " in capsys.readouterr().out
        leaving.gone()  # once is enough
    monkeypatch.undo()
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    _, today = _collect(late.at, "today", 2)
    assert not (today / collect_mod.PLAYERS_ENDED).exists()
    same = [{k: x for k, x in content_digest(d).items() if k != "collect_dir"} for d in (late.gen, today)]
    assert same[0] == same[1]


@pytest.mark.parametrize("asks", [True, False])
def test_an_error_after_the_last_record_takes_the_seal_back(late, asks):
    """Also when the caller forgets to ask."""
    def job() -> None:
        with collect_mod.Leaving() as leaving:
            _collect(late.at, "late", 2, leaving=leaving)
            assert stage_done(late.gen)
            late.ends(0, 3)
            if asks:
                leaving.gone()

    with pytest.raises(RuntimeError, match=r"collect process\(es\) failed \(proc, exit code\): \[\(1, 3\)\], after their last record"):
        job()
    assert not stage_done(late.gen)
    assert (late.gen / collect_mod.PLAYERS_FAILED).exists()
    assert not (late.gen / collect_mod.PLAYERS_ENDED).exists()


def test_an_error_is_told_while_another_process_still_ends(late, monkeypatch, capsys):
    """As ``_run_procs`` does: whoever is left is stopped. The words come before that, because the stop waits for a process that hangs."""
    leaving, stops, said = collect_mod.Leaving(), collect_mod._stop_children, []
    monkeypatch.setattr(collect_mod, "_stop_children", lambda children: said.append(capsys.readouterr().out) or stops(children))
    _collect(late.at, "late", 2, leaving=leaving)
    leaving.children[1].kill()
    with pytest.raises(RuntimeError, match=r"\(proc, exit code\): \[\(1, -9\)\], after their last record"):
        leaving.gone()
    assert "generation 1: collect process(es) failed (proc, exit code): [(1, -9)], " in said[-1]
    assert leaving.children[0].exitcode is not None
    assert not stage_done(late.gen)


def test_it_names_whom_it_still_waits_for(late, monkeypatch, capsys):
    monkeypatch.setattr(collect_mod, "SAYS_EVERY_S", 0.2)
    with collect_mod.Leaving() as leaving:
        _collect(late.at, "late", 2, leaving=leaving)
        threading.Timer(1.0, late.ends).start()
        leaving.gone()
    said = [x for x in capsys.readouterr().out.splitlines() if "still waits for the end of player(s) [0, 1]" in x]
    assert 1 <= len(said) <= 6


def test_the_same_error_without_it_seals_nothing(late):
    """Today's order, which is the default."""
    (late.at / "late").mkdir()
    late.ends(0, 3)
    with pytest.raises(RuntimeError, match=r"collect process\(es\) failed \(proc, exit code\): \[\(1, 3\)\]; the finished ones are kept"):
        _collect(late.at, "late", 2)
    assert not stage_done(late.gen)


def test_an_exception_of_the_caller_leaves_no_process(late):
    said: list[int] = []
    leaving = collect_mod.Leaving()

    def job() -> None:
        with leaving:
            _collect(late.at, "late", 2, leaving=leaving)
            leaving.passes_on = lambda: said.append(1)
            raise ValueError("the check of the collect")

    with pytest.raises(ValueError, match="the check of the collect"):
        job()
    assert [c.exitcode in (None, 0) for c in leaving.children] == [False, False]
    assert said == [1]
    assert not (late.gen / collect_mod.PLAYERS_ENDED).exists()


def test_the_last_words_of_players_that_were_started_ahead_are_passed_on_when_all_have_ended(tmp_path):
    """They write into a file that is not the job's log (rl_run_phase._Words). What is due then comes once, and not at the seal, when one of them may still say something."""
    specs: list[Any] = []
    for p in (0, 1):
        folder = tmp_path / f"collect/procs/{p:02d}"
        folder.mkdir(parents=True)
        (folder / collect_mod.PROC_DONE).write_text(json.dumps({"proc": p}))
        (folder / collect_mod.ROW_STATS).write_text("{}")
        specs.append(SimpleNamespace(proc=p, proc_dir=folder, generation=1))
    said: list[str] = []
    children: list[Any] = [SimpleNamespace(exitcode=0), SimpleNamespace(exitcode=None)]
    leaving = collect_mod.Leaving()
    crew = SimpleNamespace(children=children, stays=False, part="theirs", passes_on=lambda: said.append("their last words"))
    assert collect_mod._run_procs(specs, crew, leaving) == [{"proc": 0}, {"proc": 1}]
    leaving.looks()
    assert said == []
    children[1].exitcode = 0
    leaving.looks()
    assert said == ["their last words"]
    leaving.gone()
    assert said == ["their last words"]


@pytest.mark.parametrize("there", [(), (collect_mod.PROC_DONE,), (collect_mod.ROW_STATS,), (collect_mod.PROC_DONE, collect_mod.ROW_STATS)])
def test_a_process_is_left_only_when_it_has_written_everything(tmp_path, there):
    """A drained one writes no last record, and one whose statistics were not saved is waited for."""
    for name in there:
        (tmp_path / name).write_text("{}")
    spec: Any = SimpleNamespace(proc_dir=tmp_path)
    assert collect_mod._all_written(spec) is (len(there) == 2)


@pytest.mark.parametrize("change", [{"collect_evaluator": "shared", "device": "cuda"}, {"sf_opponent_one_in": 2}])
def test_other_collects_are_refused(tmp_path, monkeypatch, change):
    monkeypatch.setattr(collect_mod, "validate_settings", lambda _: None)
    values: dict[str, Any] = {"games": 4, "collect_procs": 2, **change}
    settings = collect_mod.CollectSettings(**values)
    with pytest.raises(ValueError, match="only processes with their own evaluators"):
        _collect(tmp_path, "x", 2, settings, leaving=collect_mod.Leaving())
    assert not (tmp_path / "x").exists()


def test_a_single_player_with_the_loaded_net_is_refused_before_any_work(tmp_path):
    """It plays in the driver's own process, so nobody would ever write that the players have ended."""
    with pytest.raises(ValueError, match="a single process with the loaded net is this one"):
        _collect(tmp_path, "x", 1, leaving=collect_mod.Leaving())
    assert not (tmp_path / "x").exists()


def test_the_learn_step_asks_before_it_makes_anything(run, monkeypatch):
    """After its rows are ready, and before the trainer or a file of the phase."""
    did: list[str] = []
    windows, build = learn.load_window, learn.build_trainer

    def window(*a: Any, **kw: Any) -> Any:
        did.append("rows")
        return windows(*a, **kw)

    def trainer(*a: Any, **kw: Any) -> Any:
        did.append("trainer")
        return build(*a, **kw)

    def refuses() -> None:
        did.append("asks")
        raise RuntimeError("a player failed")

    monkeypatch.setattr(learn, "load_window", window)
    monkeypatch.setattr(learn, "build_trainer", trainer)
    d = _fresh_run(run, "asks")
    how: dict[str, Any] = {"run_dir": d, "generation": 1, "init_checkpoint": run["ckpt"], "prev_trainer_checkpoint": None, "settings": _settings(run)}
    with pytest.raises(RuntimeError, match="a player failed"):
        learn.train_generation(**how, before_trainer=refuses)
    assert did == ["rows", "asks"]
    assert not (d / "gen_0001/train").exists()
    did.clear()
    learn.train_generation(**how, before_trainer=lambda: did.append("asks"))
    assert did == ["rows", "asks", "trainer"]


@pytest.mark.parametrize("asked", [None, False, True])
def test_the_job_waits_between_its_checks_and_the_trainer(tmp_path, monkeypatch, asked):
    did: list[Any] = []

    class Leaving(collect_mod.Leaving):
        def looks(self) -> None:
            did.append("looks")

        def gone(self) -> None:
            did.append("gone")

    def learns(**kw: Any) -> None:
        did.append("learn")
        if "before_trainer" in kw:
            kw["before_trainer"]()

    monkeypatch.setattr(collect_mod, "Leaving", Leaving)
    monkeypatch.setattr(rl_vn_phase, "settings", lambda _: (SimpleNamespace(collect_procs=1), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda *_: None)
    monkeypatch.setattr(collect_mod, "collect_generation", lambda **kw: did.append(("collect", isinstance(kw.get("leaving"), Leaving))))
    monkeypatch.setattr(learn, "train_generation", learns)
    start = {"train_jsonl": "/t", "pause": "/p", "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}},
             **({} if asked is None else {"seal_beside_ends": asked})}
    phase: Any = SimpleNamespace(run=tmp_path, loop=tmp_path, d=tmp_path / "gen_0005", prev=tmp_path / "gen_0004", g=5, line="M", start=start, resume_files=False,
                                 collect_check=lambda: did.append("check"), actor=lambda: {"path": "/n"}, train_check=lambda _: {"ok": 1}, receipt=lambda _: {"sealed": 5})
    assert rl_vn_phase.produce(phase, "M-5") == {"ok": 1}
    assert did == ([("collect", True), "looks", "check", "looks", "learn", "gone", "gone"] if asked else [("collect", False), "check", "learn"])  # the end of the block asks once more


def test_a_table_asks_for_it_only_without_helpers_and_for_players_that_end(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)

    def table(players: int, change: dict[str, Any], **more: Any) -> run_table.Table:
        made = {**rt.a_chain(), "run_change": {"collect_procs": players, **change}, **more}
        return run_table.Table(rt.changed(made, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), players))

    compiled, asks = {"forward_form": "lean16_compiled"}, {"seal_beside_ends": True}
    alone = {**compiled, "forward_helpers": False}
    for change, more, says in (({}, {}, False), ({}, {"seal_beside_ends": False}, False), ({}, asks, True), (alone, asks, True)):
        assert table(2, change, **more).seal_beside_ends is says
    for change in (compiled, {**compiled, "forward_helpers": True}):
        with pytest.raises(ValueError, match=r"seal_beside_ends needs run_change\.forward_helpers false"):
            table(2, change, **asks)
    with pytest.raises((ValueError, TypeError), match="seal_beside_ends"):
        table(2, {}, seal_beside_ends=1)
    with pytest.raises(ValueError, match="a single player with the loaded net plays in its job's own process"):
        run_table.Table({**rt.a_chain(), **asks})  # after a line with one
    assert run_block.PLAYERS_ENDED == collect_mod.PLAYERS_ENDED


def test_a_line_that_seals_beside_the_ends_makes_the_same_bits(vp, tmp_path, monkeypatch):
    """Three generations whose players load ahead, which the conductor starts when the players before them have ended. The second loses its job between the seal and the trainer:
    a resume plays it anew. The audit wants the end of every player."""
    single = _by_single_jobs(vp, tmp_path / "s", 3)
    w = _made(_line(vp, tmp_path / "w", 3, 3, (("collect_sealed", 2, "job"),), two=True, ahead={}, beside=True), [EXIT_PAUSED, 0])
    assert read(w.run / "start.json")["seal_beside_ends"] is True
    assert _loaded_ahead(w) == [0, 0, 2]
    assert w.broken_off() == [(w.base + 2, "failed")]
    ended = [d / "collect" / collect_mod.PLAYERS_ENDED for d in w.generations()]
    assert [read(p)["exit_codes"] for p in ended] == [{"0": 0, "1": 0}] * 3
    assert {k: x for k, x in w.bits().items() if not k.endswith(collect_mod.PLAYERS_ENDED)} == single

    monkeypatch.setattr(run_checks.VpPhase, "train_check", lambda *_: {"passed": True})
    phase: Any = object.__new__(run_checks.RunPhase)
    phase.start, phase.line, phase.g, phase.d, phase.PROCS = {"seal_beside_ends": True}, "A", w.base + 2, w.folder(2), 2
    assert phase.train_check({}) == {"passed": True}
    for codes in ({"0": 0, "1": 1}, {"0": 0}, {}):
        ended[1].write_text(json.dumps({"exit_codes": codes}))
        with pytest.raises(ValueError, match="the players of generation"):
            phase.train_check({})
    ended[1].unlink()
    with pytest.raises(ValueError, match=f"missing or linked .*{collect_mod.PLAYERS_ENDED}"):
        phase.train_check({})
    phase.start = {}
    assert phase.train_check({}) == {"passed": True}
