"""A line that goes on under another table, with its network run otherwise (run_table.FORWARD), on the CPU: a tiny LL-01, two links of LM
with the net that torch compiled, and LN-01 with the loaded net again, by the real claim, supervisor, phase code and recount. Then a
link of LP, a chain that begins anew where that one ended."""

from __future__ import annotations

import fcntl
import gc
import io
import json
import os
import re
import shutil
import sys
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.simple_rl.compiled_forward import CACHE, why_fill
from chess_anti_engine.utils import gpu_gate
from chess_anti_engine.utils.gpu_gate import argv_entry_point
from scripts import run_chain, run_checks, run_close, run_control, run_pack, run_reading, run_table, tied_control, vo_search
from scripts.tied_prepare import read, sha, write
from scripts.vlc_checks import INVALID
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import changed
from tests.test_collect_compiled_forward import DESIGN

COMPILED, HIDE, SOURCE = "lean16_compiled", "CUDA_VISIBLE_DEVICES", tied_control.source
FIRST = 4  # the first generation of LL-01; every link here makes one


def _forward(form: str) -> dict:
    """The compiled net runs without torch's helpers here."""
    return {"forward_form": form, "forward_helpers": form != COMPILED}


def _table(name: str, parent: str, form: str, ll: dict) -> dict:
    return {**ll, "name": name, "parent": {"kind": parent, "line": "A", "chosen_by": "continues"}, "run_change": _forward(form)}


def _anew(parent: str, ll: dict, form: str | None = None, last: tuple[float | None, float | None] = (30.0, None)) -> dict:
    """LP: two links with a reading of their own at the end of the second."""
    return {**ll, "name": "LP", "parent": {"kind": parent, "line": "A", "chosen_by": "anew", "last_reading": list(last)},
            "run_change": {} if form is None else _forward(form),
            "chain": {**ll["chain"], "links": 2, "days": 1, "readings": [{"generations": 2, "least": 30.0}]}}


def _closing(run: Path, g: int, point: float | None = 31.0) -> dict:
    return {"run": str(run), "generation": g, "closing": True, "point": point, "opponents": {"100": ["n1024"], "256": ["n1536"]}}


def _read(run: Path, point: float | None = 31.0) -> dict:
    """LL's second reading, which is due after LN-01."""
    return {"run": str(run), "generation": 7, "reading": 2, "goes_on": None if point is None else point >= 30.0, "point": point, "least": 30.0,
            "opponents": {"100": ["n1024"], "256": ["n1536"]}}


@pytest.fixture(autouse=True)
def few(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)


def _fails_in_training_once(run: Path, line: str, g: int) -> tuple[int, str]:
    if any((run / "jobs").glob(f"{line}-{g}_a*.json")):
        return vp_tiny.produce(run, line, g, rt._child, run_control.PHASE)
    with patch("chess_anti_engine.simple_rl.learn.train_generation", side_effect=RuntimeError("lost")), pytest.raises(RuntimeError, match="lost"):
        vp_tiny.produce(run, line, g, rt._child, run_control.PHASE)
    return 1, f"[simple_rl] stamp collect_first_move generation={g} mono_ns=1 wall_ns=1 pid=1 proc=0/1\nRuntimeError: lost\n"


def _given_up(out: SimpleNamespace, parent: Path) -> str:
    """LM-03 never gets to a first move: it stops for good and is closed. Returns why LN-01 cannot be claimed before that."""
    said = "[simple_rl] stamp gate_passed generation=7 mono_ns=1 wall_ns=1 pid=1 proc=0/1\nNotCompiled\n"
    with rt.Walk(out.tmp, out.known["LM"], parent, link=3, known=out.known, child=lambda *a: (1, said)) as lost:
        codes = [lost.start()]
        while codes[-1] == EXIT_PAUSED:
            codes.append(lost.resume())
        assert codes[-1] == EXIT_STOPPED, codes
        with rt.Walk(out.tmp, out.known["LN"], parent, link=1, known=out.known) as w, pytest.raises(ValueError, match="LM-03") as why:
            w.command.only_a_claim(w.a)
        for x in (w.permit, w.line_permit):  # it is claimed again below
            x.unlink()
        permit = lost.run.parent / "close.json"
        write(permit, {"run": str(lost.run), "cause": "failures", "stopped_sha256": sha(lost.run / "stopped.json"), "revision": vp_tiny.REVISION["sha"],
                       "amendment": None})
        assert run_close.close(lost.a, sha(lost.run / "start.json"), permit, sha(permit), lost.command.Run) == 0
    out.lost = lost.run
    return str(why.value)


@contextmanager
def _around(vp: SimpleNamespace) -> Generator[None]:
    """``rt.around`` for the links. With every generation the tiny net calls its positions more alike, all of them draws: the visited
    moves differ by 0.019 in value (median) in its second generation and by 0.0014 in its seventh. The proof of the Q scale leaves out
    rows below 0.001, and on some processors only 4 of 180 were left, none of them far behind by the legacy rule. So it reads
    smaller differences here and asks for no such row. That the targets are the fixed scale's and not the legacy one's is proven as ever."""
    with patch.object(run_table, "N_MIN", 1), patch.object(vo_search, "SPREAD_MIN", 1e-4), patch.object(vo_search, "BEHIND_LEGACY_MIN", 0.0), \
            rt.around(vp):
        yield


def _verified(w: rt.Walk) -> dict:
    """The whole verify command with the card hidden, as a driver gives it beside the next link's jobs. The real check of the
    environment and the pin gets as far as the pin, which the tiny run does not have."""
    argv = ["run_control.py", "verify", "--permit", str(w.permit), "--sha256", sha(w.permit), "--end-sha256", sha(w.run / "end.json")]
    checked: list[str | None] = []

    def source(a: dict) -> None:
        with pytest.raises(ValueError, match="source pin"):
            SOURCE(a)
        checked.append(os.environ.get(HIDE))

    said = io.StringIO()
    with patch.dict(os.environ, {HIDE: ""}), patch.object(sys, "argv", argv), patch.object(tied_control, "source", source), redirect_stdout(said):
        assert run_control.main() == 0
        assert (checked, os.environ[HIDE]) == ([None], "")
    return json.loads(said.getvalue().splitlines()[-1])


@pytest.mark.parametrize(("action", "value", "why"), [
    ("verify", None, "source pin"), ("verify", "", "source pin"), ("verify", "0", "unsafe environment"), ("run", "", "unsafe environment"),
    ("resume", "", "unsafe environment")])
def test_only_a_verify_may_hide_the_card(monkeypatch, action, value, why):
    """The jobs of a run or a resume would not see it."""
    if value is None:
        monkeypatch.delenv(HIDE, raising=False)
    else:
        monkeypatch.setenv(HIDE, value)
    monkeypatch.setattr(sys, "argv", ["run_control.py", action])
    monkeypatch.setattr(run_table, "check_record", lambda *a: None)
    monkeypatch.setattr(run_control.vp_control, "registered_start", lambda *a: tied_control.source({"revision": "0" * 40}))

    def command(this: run_control.Command) -> int:
        this.checks = run_checks.Checks(rt.after_a())
        this.registered_start({})
        return 0

    monkeypatch.setattr(run_control.vn_control, "command", command)
    with pytest.raises(ValueError, match=why):
        run_control.main()
    assert os.environ.get(HIDE) == value


def test_the_gpu_gate_lets_such_a_verify_run_beside_a_job():
    """It is a GPU entry point by its name, and exempt by the environment it was started with. The look at open devices stays."""
    assert argv_entry_point(["/bin/python", "-IB", str(run_control.CONTROL), "verify", "--permit", "/p"]) == "run_control.py"
    assert gpu_gate._cpu_only_environ([f"{HIDE}=", "PATH=/bin"])
    assert not gpu_gate._cpu_only_environ(["PATH=/bin"])


@pytest.fixture(scope="module")
def line(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """A-4 in LL-01, A-5 in LM-01, after which a reading is due, A-6 in LM-02 and A-7 in LN-01. LM-01's first
    job fails after its collect, and the link is resumed. LM-03 fails before its first move and is closed; LN-01 takes its place."""
    tmp = tmp_path_factory.mktemp("line").resolve()
    with patch("tests.test_simple_rl_resume.TINY_ARCH", {**DESIGN, "num_layers": 1}), \
            patch.object(vp_tiny, "RECIPE", [*vp_tiny.RECIPE, "--eval-chunk-rows", "96"]), patch.object(vp_tiny, "N", {"A": 1, "B": 1, "H": 1}), \
            rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as vp, _around(vp):
        ll = changed(rt.a_chain(vp.probe, n=1, readings=((2, 40.0), (2, 30.0))), ("chain", "links"), 4)
        known = {"LL": ll, "LM": _table("LM", "LL-01", COMPILED, ll), "LN": _table("LN", "LM-02", "module", ll), "LP": _anew("LN-01", ll)}
        out = SimpleNamespace(tmp=tmp, vp=vp, known=known, runs=[], counts=[])
        parent = vp.run
        for name, link, held in (("LL", 1, None), ("LM", 1, None), ("LM", 2, FIRST + 1), ("LN", 1, None)):
            reading = None if held is None else {"run": str(parent), "generation": held, "reading": 1, "goes_on": True, "point": 52.0, "least": 40.0,
                                                 "opponents": {"100": ["n1024"], "256": ["n1536"]}}
            if name == "LN":
                out.refused = _given_up(out, parent)
            again = (name, link) == ("LM", 1)
            (tmp / "programs").mkdir(exist_ok=True)
            shares = {"programs": str(tmp / "programs" / CACHE)} if (name, link) == ("LM", 2) else {}
            with rt.Walk(tmp, known[name], parent, link=link, reading=reading, known=known, child=_fails_in_training_once if again else None, permit=shares) as w:
                if name != "LL":  # a first link looks for four nets of the fork, which made one here
                    w.command.only_a_claim(w.a)
                code = w.start()
                if again:
                    assert code == EXIT_PAUSED
                    gc.collect()  # the failure's traceback holds the first supervisor's lock file: here both live in one process
                    code = w.resume()
                why = [p.read_text() for p in (*w.run.glob(f"A/loop/gen_*/{INVALID}"), *w.run.glob("stopped.json"))]
                assert code == 0, "\n".join([f"{w.run.name} ended with {code}", *why])
                out.counts.append(_verified(w))
            out.runs.append(parent := w.run)
        real = run_reading.nets_there
        with rt.Walk(tmp, known["LP"], parent, link=1, reading=_read(parent), known=known) as w, \
                patch.object(run_reading, "nets_there", lambda home, wanted: real(home, wanted[-1:])):  # the tiny fork made one net, not four
            w.command.only_a_claim(w.a)
            assert w.start() == 0
            out.anew, out.anew_count = w.run, _verified(w)
        yield out


def _claim(line: SimpleNamespace, table: dict, parent: Path, link: int = 1, tmp: Path | None = None, **kw: Any) -> rt.Walk:
    with _around(line.vp), rt.Walk(tmp or line.tmp, table, parent, link=link, known=line.known, **kw) as w:
        return w


def _collect(run: Path, g: int, name: str = "stats") -> dict:
    return read(run / f"A/loop/gen_{g:04d}/collect/{name}.json")


def test_the_line_goes_on_and_only_its_forward_changes(line):
    assert [c["generation"] for c in line.counts] == [4, 5, 6, 7]
    stats = [_collect(run, g) for g, run in enumerate(line.runs, FIRST)]
    assert [s.get("forward_form_realised") for s in stats] == [None, COMPILED, COMPILED, None]
    settings = [_collect(run, g, "manifest")["config"]["settings"] for g, run in enumerate(line.runs, FIRST)]
    assert [s.pop("forward_form", None) for s in settings] == [None, COMPILED, COMPILED, None]
    assert [s.pop("forward_helpers", None) for s in settings] == [None, False, False, None]
    assert [[x.get("forward_helpers_realised") for x in (s, *s["procs"])] for s in stats] == [[None] * 2, [False] * 2, [False] * 2, [None] * 2]
    assert settings[0] == settings[1] == settings[2] == settings[3]
    shown = [read(run / "end.json")["generations"]["A"][0]["lever"]["collect"].get("forward") for run in line.runs]
    assert [x and x["forward_form"] for x in shown] == [None, COMPILED, COMPILED, None]


def test_a_resumed_link_finds_the_programs_and_plays_its_generation_anew(line):
    first, second = (_collect(run, g) for g, run in enumerate(line.runs[1:3], FIRST + 1))
    assert [j["code"] for j in read(line.runs[1] / "end.json")["jobs"] if j["name"].startswith("A-")] == [1, 0]
    assert "forward_fill" not in first  # the failed job made them
    assert first["procs_resumed"] == []
    assert second["forward_fill"]["why"] == "there was none"  # once in every link, or once for all that share a folder


def test_a_link_may_keep_its_programs_in_a_folder_that_others_share(line):
    """That the next one finds them there: tests/test_collect_compiled_forward.py."""
    own, theirs = line.runs[2] / "A/loop" / CACHE, line.tmp / "programs" / CACHE
    assert (own.is_symlink(), own.readlink()) == (True, theirs)
    assert why_fill(theirs) is None
    assert not (line.runs[1] / "A/loop" / CACHE).is_symlink()
    assert [read(run / "start.json").get("programs") for run in line.runs] == [None, None, str(theirs), None]


@pytest.mark.parametrize(("at", "why"), [
    ("programs/forward-cache", "a folder forward-cache in a folder of its own"), ("/programs", "a folder forward-cache in a folder of its own"), ("{tmp}/forward-cache", "a folder of its own"),
    ("{run}/forward-cache", "a folder of its own"), ("{tmp}/x/../forward-cache", "a folder of its own"), (None, "a folder of its own"), ("{tmp}/missing/forward-cache", "needs a parent folder that is there"),
    ("{tmp}/linked/forward-cache", "is no link itself")])
def test_a_folder_that_cannot_be_shared(line, tmp_path, at, why):
    tmp = tmp_path.resolve()
    (tmp / "linked").mkdir()
    (tmp / "linked/forward-cache").symlink_to(tmp)
    named = None if at is None else at.format(tmp=tmp, run=tmp / "LM-02-20261231")
    with pytest.raises(ValueError, match=why), _around(line.vp), patch.object(run_control.run_chain, "may_claim", lambda *a: None), patch.object(run_control.run_chain, "passed_by", lambda *a: []), \
            rt.Walk(tmp, line.known["LM"], line.runs[1], link=2, known=line.known, permit={"programs": named},
                    reading={"run": str(line.runs[1]), "generation": 5, "reading": 1, "goes_on": True, "point": 52.0, "least": 40.0, "opponents": {"100": ["n1024"], "256": ["n1536"]}}) as w:
        w.command.only_a_claim(w.a)


def test_a_folder_in_a_run_is_not_shared(tmp_path):
    """It is emptied when its programs are due to be made anew, and a sealed run's is a part of that run. Also when a link leads there, and wherever the run lies."""
    tmp = tmp_path.resolve()
    for run in ("LM-01-20261231", "elsewhere/LK-07-20261231"):
        (tmp / run / "A/loop").mkdir(parents=True)
        (tmp / run / "start.json").write_text("{}")
    (tmp / "to-a-run").symlink_to(tmp / "LM-01-20261231/A")
    (tmp / "programs").mkdir()
    for at, of in (("LM-01-20261231/A/loop", "LM-01-20261231"), ("LM-01-20261231", "LM-01-20261231"), ("to-a-run/loop", "LM-01-20261231"), ("elsewhere/LK-07-20261231/A/loop", "elsewhere/LK-07-20261231")):
        with pytest.raises(ValueError, match=f"lies in the run {tmp}/{of}, and would be emptied there"):
            run_control.programs_at(str(tmp / at / CACHE), tmp / "LM-02-20261231")
    for at in ("programs", "elsewhere"):
        assert run_control.programs_at(str(tmp / at / CACHE), tmp / "LM-02-20261231") == tmp / at / CACHE


def test_players_of_the_loaded_net_share_no_programs(line, tmp_path):
    with pytest.raises(ValueError, match="programs: this table's players run no compiled net"):
        _claim(line, line.known["LN"], line.runs[2], tmp=tmp_path, permit={"programs": "/p/forward-cache"})


def test_a_folder_of_its_own_is_not_taken_for_the_shared_one(tmp_path):
    loop, at = tmp_path / "loop", tmp_path / "programs" / CACHE
    loop.mkdir()
    for _ in range(2):  # a resume finds it
        run_control.shares_programs(loop, at)
        assert (loop / CACHE).readlink() == at
    with pytest.raises(ValueError, match="is not the link to"):
        run_control.shares_programs(loop, tmp_path / "others" / CACHE)
    (loop / CACHE).unlink()
    (loop / CACHE).mkdir()
    with pytest.raises(ValueError, match="is not the link to"):
        run_control.shares_programs(loop, at)


def test_the_way_back_is_open_once_the_failed_link_is_closed(line):
    """A net that does not compile stops at the first generation of a link, so the last sealed one is the link before."""
    assert line.refused.endswith(f"{line.lost.name} got further than its claim: it is closed first, for a cause that lets the line go on")
    assert (line.lost.name[:5], (line.lost / "end.json").exists(), run_chain.own_generations(line.lost)) == ("LM-03", False, [])
    assert read(line.runs[3] / "start.json")["parent"]["run"] == str(line.runs[2])


def test_the_net_and_the_openings_go_on_across_the_change(line):
    for g, (before, after) in enumerate(zip(line.runs, line.runs[1:], strict=False), FIRST):
        gen = f"A/loop/gen_{g:04d}/train/model.pt"
        assert sha(before / gen) == sha(after / gen)
        assert _collect(after, g + 1, "manifest")["opening_cursor_before"]["books"] == _collect(before, g, "manifest")["opening_cursor"]["books"]


def test_the_chain_the_days_and_the_readings_are_taken_over(line):
    """The reading at the end of LM-01 compares with the fork of LL-01, two generations before."""
    chains = [read(run / "start.json")["parent"]["chain"] for run in line.runs]
    assert [[Path(x["run"]).name[:5] for x in c["links"]] for c in chains] == [[], ["LL-01"], ["LL-01", "LM-01"], ["LL-01", "LM-01", "LM-02"]]
    assert all(c["fork"] == chains[0]["fork"] for c in chains)
    assert [c["reading_due"] for c in line.counts] == [None, 1, None, 2]
    assert [[r["generation"] for r in c["readings"]] for c in chains] == [[], [], [5], [5]]
    assert chains[3]["links"][0]["claimed"] == read(line.runs[0] / "start.json")["wall"]


def _spoiled(line: SimpleNamespace, **what: Any) -> Any:
    """LM-01's generation audited with a collect that recorded something else."""
    run, real = line.runs[1], run_checks.read

    def reads(path: Path) -> dict:
        out = real(path)
        if path.name == "stats.json" and path.is_relative_to(run / "A/loop/gen_0005"):
            for x in (out, *out["procs"]):
                x.update({k: v for k, v in what.items() if k in x})
        return out

    with patch.object(run_table, "load", line.known.get), patch.object(run_table, "check_record", lambda *a: None), _around(line.vp), \
            patch.object(run_checks, "read", reads):
        return run_checks.of_run(run).check_generation(run, "A", 5)


def test_a_collect_that_ran_another_forward_is_rejected(line):
    assert _spoiled(line)["lever"]["collect"]["forward"]["forward_form"] == COMPILED
    with pytest.raises(ValueError, match=re.escape("the network ran as {'forward_form': 'module'}, not as {'forward_form': 'lean16_compiled'}")):
        _spoiled(line, forward_form_realised="module")
    with pytest.raises(ValueError, match=re.escape("the network ran as {'forward_helpers': True}, not as {'forward_helpers': False}")):
        _spoiled(line, forward_helpers_realised=True)
    good = _collect(line.runs[1], 5)["procs"][0]["compiled_forward"]
    for bad in ({"breaks": 1}, {"programs": good["programs"] - 1}):
        with pytest.raises(ValueError, match="compiled programs"):
            _spoiled(line, compiled_forward={**good, **bad})


# ── What the claim refuses ─────────────────────────────────────────────────


def test_only_the_named_link_is_continued(line, tmp_path):
    with pytest.raises(ValueError, match="the parent must be a sealed LL-01-kind run"):
        _claim(line, line.known["LM"], line.runs[3], tmp=tmp_path)
    for path, value, why in ((("chain", "readings"), [{"generations": 3, "least": 40.0}], "the readings of LL go on in LM, and these differ: ['readings']"),
                             (("chain", "band"), [0.4, 0.58], "these differ: ['band']"), (("panel", "pilot_chunks"), [16], "these differ: ['pilot_chunks']")):
        with pytest.raises(ValueError, match=re.escape(why)):
            _claim(line, changed(line.known["LM"], path, value), line.runs[0], tmp=tmp_path / path[-1])


@pytest.mark.parametrize(("name", "at", "form", "why"), [
    ("LM", 0, "module", "the base line recorded module, and the table changes it to module"),
    ("LN", 2, None, "the base line recorded lean16_compiled, and the table changes it to None")])
def test_a_table_says_what_it_changes(line, tmp_path, name, at, form, why):
    """So a line never falls back to the loaded net, or stays with the compiled one, without a word."""
    table = {**line.known[name], "run_change": {} if form is None else {"forward_form": form}}
    with pytest.raises(ValueError, match=re.escape(f"forward_form: {why}")):
        _claim(line, table, line.runs[at], tmp=tmp_path)


def test_a_table_may_keep_the_forward_of_the_one_before(line, tmp_path):
    """It says so."""
    w = _claim(line, _table("LO", "LM-02", COMPILED, line.known["LL"]), line.runs[2], tmp=tmp_path)
    assert w.a["parent"]["lines"]["A"]["base"] == FIRST + 2


# ── A chain that begins anew where another one ended ───────────────────────


def test_a_chain_begins_anew_with_a_fork_and_readings_of_its_own(line):
    assert (line.anew_count["generation"], line.anew_count["reading_due"]) == (8, None)
    old, first = line.runs[3], read(line.anew / "start.json")["parent"]["chain"]
    assert first == {"fork": {"run": str(old), "end_sha256": sha(old / "end.json"), "line": "A", "base": 7, "revision": vp_tiny.REVISION["sha"],
                              "decision": first["fork"]["decision"], "closed": None, "resignations": None, "tables": ["LL", "LM", "LN"]}, "links": [], "readings": []}
    assert Path(first["fork"]["decision"]["file"]).is_file()
    second = _claim(line, line.known["LP"], line.anew, link=2).a["parent"]["chain"]
    assert (second["fork"], [Path(x["run"]).name[:5] for x in second["links"]], second["readings"]) == (first["fork"], ["LP-01"], [])
    ended = {**second, "links": [*second["links"], {**second["links"][0], "base": 8}]}
    assert (run_chain.generation(ended), run_chain.due(ended, run_table.Table(line.known["LP"]))) == (9, 0)  # its own first: two generations after LN-01


def test_nothing_of_the_recipe_changes_where_a_chain_begins_anew(line):
    first, last = _collect(line.anew, 8, "manifest"), _collect(line.runs[3], 7, "manifest")
    assert first["config"]["settings"] == last["config"]["settings"]
    assert first["opening_cursor_before"]["books"] == last["opening_cursor"]["books"]
    assert sha(line.anew / "A/loop/gen_0007/train/model.pt") == sha(line.runs[3] / "A/loop/gen_0007/train/model.pt")


ENDED = Path("/o/LM-02-20261231")
CLOSED = {"cause": "failures", "last": 7, "amendment": None, "revision": "f" * 40, "rejected": False}


def _begun_anew(d: dict, due: tuple[tuple[int, float], ...] = (), last: tuple[float | None, float | None] = (30.0, None)) -> dict:
    """LP's chain from a made-up LM-02, which was closed at generation 7, four after its fork. ``due``: the readings of its table."""
    link = {"run": str(ENDED), "end_sha256": "e", "revision": "d" * 40, "claimed": 1, "base": 5, "n": 2, "closed": CLOSED,
            "resignations": {"played_out": 9, "wrong": 1}}
    old, new = (run_table.Table(x) for x in (rt.a_chain(readings=due), _anew("LM-02", rt.a_chain(), last=last)))
    return run_chain.begun_anew({"fork": {"run": "/o/VP-20261231", "base": 3}, "links": [link], "readings": []}, old, d, {"file": "/d", "sha256": "s"}, new)


@pytest.mark.parametrize(("last", "point", "why"), [
    ((30.0, None), 30.0, None), ((30.0, None), 29.9, "says 29.9, and LP begins only from 30.0 on"), ((30.0, None), None, "says None"),
    ((None, 30.0), 29.9, None), ((None, 30.0), 30.0, "says 30.0, and LP begins only below 30.0"), ((None, 30.0), None, "says None"),
    ((10.0, 30.0), 9.0, "says 9.0, and LP begins only from 10.0 on and below 30.0")])
def test_the_last_reading_of_the_old_chain_must_lie_where_the_table_says(last, point, why):
    with nullcontext() if why is None else pytest.raises(ValueError, match=re.escape(why)):
        _begun_anew(_closing(ENDED, 7, point), last=last)


def test_where_a_reading_was_due_no_closing_one_takes_its_place():
    due: Any = ((2, 30.0),)
    assert _begun_anew(_read(ENDED), due)["fork"]["base"] == 7
    with pytest.raises(ValueError, match="at generation 7 a reading of LL was due, and the permit names a closing one"):
        _begun_anew(_closing(ENDED, 7), due)
    for other in (_closing(ENDED, 6), _closing(ENDED.with_name("LM-01-20261231"), 7)):
        with pytest.raises(ValueError, match="the reading is of another generation"):
            _begun_anew(other)


def test_the_claim_asks_for_the_last_reading_that_was_made_there(line, tmp_path):
    with pytest.raises(ValueError, match="the reading is of another generation"):
        _claim(line, line.known["LP"], line.runs[3], tmp=tmp_path / "a", reading=_closing(line.runs[2], 6))
    with pytest.raises(ValueError, match="at generation 7 a chain ended: the permit must name its last reading"):
        _claim(line, line.known["LP"], line.runs[3], tmp=tmp_path / "b")
    with pytest.raises(ValueError, match="at generation 7 a reading of LN was due, and the permit names a closing one"):
        _claim(line, line.known["LP"], line.runs[3], tmp=tmp_path / "c", reading=_closing(line.runs[3], 7))
    with pytest.raises(ValueError, match=re.escape("says 29.9, and LP begins only from 30.0 on")):
        _claim(line, line.known["LP"], line.runs[3], tmp=tmp_path / "d", reading=_read(line.runs[3], 29.9))


@pytest.mark.parametrize(("form", "why"), [
    (COMPILED, None), ("module", None), (None, "the base line recorded lean16_compiled, and the table changes it to None")])
def test_a_chain_that_begins_anew_names_how_its_network_runs(line, tmp_path, form, why):
    """As every table that goes on from a link: LP keeps LM's compiled forward and says so."""
    table = _anew("LM-02", line.known["LL"], form)
    with nullcontext() if why is None else pytest.raises(ValueError, match=re.escape(f"forward_form: {why}")):
        _claim(line, table, line.runs[2], tmp=tmp_path, reading=_closing(line.runs[2], 6))


def test_what_a_closed_last_link_leaves_goes_to_the_chain_that_begins_anew():
    chain = _begun_anew(_closing(ENDED, 7))
    assert run_chain.carried(chain) == [{"played_out": 9, "wrong": 1}]
    assert run_chain.closes_before(Path("/o/LP-01-20261231"), chain, []) == [("LM-02-20261231", CLOSED, "d" * 40)]
    assert (run_chain.generation(chain), chain["links"], chain["readings"]) == (7, [], [])


def test_a_chain_that_begins_anew_names_every_table_of_the_line():
    """Those of the chain that ended, and those that it had taken over from older ones: with them a close finds the older closes."""
    ended: dict[str, Any] = {"fork": {"run": "/o/LK-04-20261230", "base": 3, "tables": ["LJ", "LK"]}, "readings": [], "links": [
        {"run": str(ENDED.with_name(name)), "end_sha256": "e", "revision": "d" * 40, "base": base, "n": 2, "closed": None, "resignations": None}
        for name, base in (("LL-01-20261231", 3), (ENDED.name, 5))]}
    old, new = run_table.Table(rt.a_chain()), run_table.Table(_anew("LM-02", rt.a_chain()))
    chain = run_chain.begun_anew(ended, old, _closing(ENDED, 7), {}, new)
    assert chain["fork"]["tables"] == run_chain.tables(chain) == ["LJ", "LK", "LL", "LM"]
    assert run_chain.tables({"fork": {"run": "/o/VP-20261231"}, "links": ended["links"]}) == ["LL", "LM"]  # VP is no link


BEGAN, PIN, NEXT = 10**18, "d" * 40, "f" * 40


def _lies(tmp: Path, name: str, after: str, made: int = 0, *, open_: bool = False, closed: str | None = None, anew: bool = False) -> None:
    """A link in a made-up folder: how many generations it made, whether it got further than its claim, the pin its close named, and
    whether a chain begins anew with it."""
    run = tmp / f"{name}-20261231"
    run.mkdir()
    write(run / "start.json", {"lines": ["A"], "bases": {"A": 5}, "wall": BEGAN, "revision": PIN,
                               "parent": {"run": str(tmp / f"{after}-20261231"), "chain": {"links": [] if anew else [{}]}}})
    for g in range(6, 6 + made):
        (run / f"A/loop/gen_{g:04d}").mkdir(parents=True)
        (run / f"A/loop/gen_{g:04d}/phase.json").touch()
    if open_ or closed:
        (run / "attempts").mkdir()
        (run / "attempts/00.json").touch()
    if closed:
        write(run / "closed.json", {"line": "A", "last": 5, "cause": "failures", "revision": closed, "rejected": False})


def _may(line: SimpleNamespace, tmp: Path, name: str, *links: str, skipped: tuple[str, ...] = (), now: int = BEGAN, pin: str = PIN,
         fork: str = "VP") -> None:
    """The claim of ``name`` from the last of ``links``, as the command asks it. ``fork``: where the chain began."""
    chain = {"fork": {"run": str(tmp / f"{fork}-20261231"), "base": 3, "closed": None, "revision": PIN}, "readings": [],
             "links": [{"run": str(tmp / f"{x}-20261231"), "claimed": BEGAN, "closed": None, "revision": PIN} for x in links]}
    (tmp / "line.json").unlink(missing_ok=True)
    write(tmp / "line.json", {"folder": str(tmp), "days": 2, "skipped": [f"{x}-20261231" for x in skipped], "repinned": [], "goes_on_unread": []})
    a = {"run": str(tmp / f"{name}-20261231"), "line_permit": {"file": str(tmp / "line.json")}, "parent": {"chain": chain}, "revision": pin, "table": {}}
    table, link = run_chain.named(name)
    with patch.object(run_checks.Checks, "fits_the_card", lambda *a: None), patch.object(run_checks.Checks, "say_hours", lambda *a: None), \
            patch.object(run_control.time, "time_ns", lambda: now):
        run_control.Command(run_checks.Checks(line.known[table], link)).only_a_claim(a)


@pytest.mark.parametrize(("name", "beside", "why"), [
    ("LN-01", None, None),
    ("LN-01", ("LM-03", "LM-02", 0, {"open_": True}), "LM-03-20261231 got further than its claim: it is closed first"),
    ("LN-01", ("LM-03", "LM-02", 1, {}), "LM-03-20261231 sealed generations of its own"),
    ("LN-01", ("LL-02", "LL-01", 1, {}), "LL-02-20261231 sealed generations of its own"),
    ("LN-01", ("LM-03", "LM-02", 0, {"closed": NEXT}), f"LM-03-20261231 was closed for the pin {NEXT}, and this is {PIN}"),
    ("LN-01", ("LM-03", "LM-02", 0, {"closed": PIN}), None),
    ("LN-01", ("LL-02", "LL-01", 0, {"closed": NEXT}), None),  # LM-01 took its place, not this one
    ("LN-01", ("LL-02", "LK-01", 1, {}), None),  # another line's
    ("LM-03", ("LN-01", "LM-02", 0, {"open_": True}), "LN-01-20261231 got further than its claim: it is closed first"),
    ("LM-03", ("LN-01", "LM-02", 1, {}), "LN-01-20261231 sealed generations of its own"),
    ("LM-03", ("LN-01", "LM-02", 0, {"closed": PIN}), None),
    ("LM-03", ("LL-02", "LL-01", 1, {}), "LL-02-20261231 sealed generations of its own")])
def test_two_links_never_continue_one(line, tmp_path, name, beside, why):
    """Whatever table they are of. One without a generation is out of the way when nothing can take it up again."""
    _lies(tmp_path, "LL-01", "A", 1)
    _lies(tmp_path, "LM-01", "LL-01", 1)
    _lies(tmp_path, "LM-02", "LM-01", 1)
    if beside is not None:
        _lies(tmp_path, *beside[:3], **beside[3])
    with nullcontext() if why is None else pytest.raises(ValueError, match=why):
        _may(line, tmp_path, name, "LL-01", "LM-01", "LM-02")


@pytest.mark.parametrize(("beside", "why"), [
    (None, None),
    (("LM-03", "LM-02", 1, {}), "LM-03-20261231 sealed generations of its own"),  # the old line went on
    (("LN-01", "LM-02", 1, {}), "LN-01-20261231 sealed generations of its own"),  # also under another table
    (("LM-03", "LM-02", 0, {"open_": True}), "LM-03-20261231 got further than its claim: it is closed first"),
    (("LM-03", "LM-02", 0, {"closed": PIN}), None),
    (("LM-03", "LM-02", 0, {"closed": NEXT}), f"LM-03-20261231 was closed for the pin {NEXT}, and this is {PIN}"),
    (("LQ-01", "LM-02", 1, {"anew": True}), "LQ-01-20261231 sealed generations of its own"),  # nothing says whether its reading sent it back
    (("LQ-01", "LM-02", 0, {"anew": True, "open_": True}), "LQ-01-20261231 got further than its claim: it is closed first"),
    (("LQ-01", "LM-02", 0, {"anew": True, "closed": PIN}), None),
    (("LQ-01", "LM-01", 1, {"anew": True}), None)])  # another parent's
def test_a_chain_begins_anew_only_where_nothing_went_on(line, tmp_path, monkeypatch, beside, why):
    monkeypatch.setattr(run_reading, "nets_there", lambda *a: None)
    _lies(tmp_path, "LM-01", "LL-01", 1)
    _lies(tmp_path, "LM-02", "LM-01", 1)
    if beside is not None:
        _lies(tmp_path, *beside[:3], **beside[3])
    with nullcontext() if why is None else pytest.raises(ValueError, match=why):
        _may(line, tmp_path, "LP-01", fork="LM-02")


@pytest.mark.parametrize(("beside", "after"), [("LN-01", "LP-01"), ("LQ-01", "LM-02")])
def test_a_later_link_of_it_asks_who_went_on_from_its_own_links_and_its_fork(line, tmp_path, beside, after):
    for name, parent in (("LM-02", "LM-01"), ("LP-01", "LM-02"), (beside, after)):
        _lies(tmp_path, name, parent, 1, anew=parent == "LM-02")
    with pytest.raises(ValueError, match=f"{beside}-20261231 sealed generations of its own"):
        _may(line, tmp_path, "LP-02", "LP-01", fork="LM-02")


def test_a_chain_begins_anew_beside_the_link_where_the_old_one_ended(line, tmp_path, monkeypatch):
    """In another folder it would see nobody who went on from there, and hold another lock."""
    monkeypatch.setattr(run_reading, "nets_there", lambda *a: None)
    for name, links, fork in (("LP-01", (), "../elsewhere/LM-02"), ("LP-02", ("../elsewhere/LP-01",), "LM-02")):
        with pytest.raises(ValueError, match="the links of a line lie side by side"):
            _may(line, tmp_path, name, *links, fork=fork)
    _may(line, tmp_path, "LP-01", fork="../elsewhere/VP")  # which is no link


def test_a_second_line_from_a_run_without_links_stands_in_no_ones_way(line, tmp_path, monkeypatch):
    """Only where a chain ended does a first link ask who went on: from VP's end a panel may choose several."""
    monkeypatch.setattr(run_reading, "nets_there", lambda *a: None)
    _lies(tmp_path, "LQ-01", "VP", 1, anew=True)
    _may(line, tmp_path, "LP-01", fork="VP")


def test_the_old_line_does_not_go_on_beside_a_chain_that_began_anew(line, tmp_path):
    for name, after in (("LL-01", "A"), ("LM-01", "LL-01"), ("LM-02", "LM-01")):
        _lies(tmp_path, name, after, 1)
    _lies(tmp_path, "LP-01", "LM-02", 1, anew=True)
    with pytest.raises(ValueError, match="LP-01-20261231 sealed generations of its own"):
        _may(line, tmp_path, "LM-03", "LL-01", "LM-01", "LM-02")


def test_the_days_of_a_chain_that_begins_anew_are_its_own(line, tmp_path, monkeypatch):
    monkeypatch.setattr(run_reading, "nets_there", lambda *a: None)
    _lies(tmp_path, "LM-02", "LM-01", 1)
    late = BEGAN + 9 * run_chain.DAY_NS
    _may(line, tmp_path, "LP-01", fork="LM-02", now=late)
    _lies(tmp_path, "LP-01", "LM-02", 1, anew=True)
    with pytest.raises(ValueError, match="the line's permit ended 2 days after the first link's claim"):
        _may(line, tmp_path, "LP-02", "LP-01", fork="LM-02", now=late)


def test_the_first_line_goes_on_when_the_other_was_given_up(line, tmp_path):
    """LL-02 beside LM-01, which is at its first generation, then closed; or which ended in its claim."""
    _lies(tmp_path, "LL-01", "A", 1)
    lm = tmp_path / "LM-01-20261231"
    lm.mkdir()
    _may(line, tmp_path, "LL-02", "LL-01")
    with (lm / "supervisor.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match=f"a supervisor holds {lm.name}"):
            _may(line, tmp_path, "LL-02", "LL-01")
    shutil.rmtree(lm)
    _lies(tmp_path, "LM-01", "LL-01", open_=True)
    with pytest.raises(ValueError, match=f"{lm.name} got further than its claim: it is closed first"):
        _may(line, tmp_path, "LL-02", "LL-01")
    write(lm / "closed.json", {"line": "A", "last": 5, "cause": "failures", "revision": PIN, "rejected": False})
    _may(line, tmp_path, "LL-02", "LL-01")


@pytest.mark.parametrize(("name", "fork", "links", "lock"), [
    ("LL-01", "VP", (), "LL"), ("LM-01", "VP", ("LL-01",), "LL"), ("LM-03", "VP", ("LL-01", "LM-01", "LM-02"), "LL"),
    ("LP-01", "LM-02", (), "LL"), ("LQ-01", "LM-02", (), "LL"),  # as LM-03, which could go on from there too
    ("LQ-01", "LL-01", (), "LL"), ("LP-02", "LM-02", ("LP-01",), "LP"), ("LQ-01", "LP-01", (), "LP")])
def test_two_that_could_go_on_from_one_parent_are_not_claimed_together(line, tmp_path, name, fork, links, lock):
    """LL's claim takes this lock at its older pin too, and holds it until the link ends."""
    def run(x: str) -> str:
        return str(tmp_path / (f"{x}-20261231"))

    for x, before in (("LL-01", ()), ("LM-02", ("LL-01", "LM-01")), ("LP-01", ())):
        Path(run(x)).mkdir()
        write(Path(run(x)) / "start.json", {"parent": {"chain": {"links": [{"run": run(y)} for y in before]}}})
    chain = {"fork": {"run": run(fork)}, "links": [{"run": run(x)} for x in links]}
    assert run_chain.claim_lock(Path(run(name)), chain) == tmp_path / f"{lock}-CLAIM.lock"
    table, link = run_chain.named(name)
    command = run_control.Command(run_checks.Checks({**line.known["LL"], "name": table, "parent": {**line.known["LL"]["parent"], "kind": "VP"}}, link))
    with (tmp_path / f"{lock}-CLAIM.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="another claim of the line is at work"):
            command.claim({"run": run(name), "parent": {"chain": chain}}, [])


def test_the_days_count_from_the_first_link_of_the_first_table(line, tmp_path):
    _lies(tmp_path, "LL-01", "A", 1)
    _may(line, tmp_path, "LM-01", "LL-01", now=BEGAN + 2 * run_chain.DAY_NS)
    with pytest.raises(ValueError, match="the line's permit ended 2 days after the first link's claim"):
        _may(line, tmp_path, "LM-01", "LL-01", now=BEGAN + 2 * run_chain.DAY_NS + 1)


def test_a_closed_and_skipped_first_link_still_binds_the_pin(line, tmp_path):
    """Its number is that of the link before it, which is another table's."""
    _lies(tmp_path, "LL-01", "A", 1)
    _lies(tmp_path, "LM-01", "LL-01", closed=NEXT)
    with pytest.raises(ValueError, match="LM-01-20261231 was closed for the pin"):
        _may(line, tmp_path, "LM-02", "LL-01", skipped=("LM-01",))
    _may(line, tmp_path, "LM-02", "LL-01", skipped=("LM-01",), pin=NEXT)


@pytest.mark.parametrize(("path", "value", "why"), [
    (("run_change",), {"resign_threshold": -0.8}, "a chain changes nothing but the number of players, their leaf cache and how the network runs"),
    (("run_change",), {"forward_form": "lean16"}, "run_change.forward_form"),
    (("run_change",), {"forward_form": "module", "forward_helpers": False}, "forward_form beside it must be a compiled one"),
    (("run_change",), {"forward_helpers": False}, "forward_form beside it must be a compiled one"),
    (("run_change",), {"forward_form": COMPILED, "forward_helpers": 0}, "run_change.forward_helpers"),
    (("parent", "chosen_by"), "rule", "is continued without a panel"), (("parent", "kind"), "LL", "is continued without a panel"),
    (("parent", "kind"), "LM-01", "a run cannot continue itself")])
def test_a_table_that_cannot_be_is_refused(line, path, value, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        run_table.Table(changed(line.known["LM"], path, value))


def test_a_run_with_arms_does_not_go_on_from_a_link():
    for word in ({"chosen_by": "continues"}, {"chosen_by": "anew", "last_reading": [30.0, None]}):
        with pytest.raises(ValueError, match="only a chain goes on from a link of another one"):
            run_table.Table(changed(rt.after_a(), ("parent",), {"kind": "LL-01", "line": "A", **word}))


@pytest.mark.parametrize("value", [KeyError, None, [], [30.0], [None, None], [30, None], [30.0, 30.0], [30.0, 10.0], [float("inf"), None], [30.0, None, 1.0]])
def test_a_table_that_begins_anew_says_where_the_last_reading_must_lie(line, value):
    with pytest.raises(ValueError, match=r"last_reading|JSON values only"):
        run_table.Table(changed(line.known["LP"], ("parent", "last_reading"), value))


def test_no_other_table_says_it(line):
    with pytest.raises(ValueError, match=r"nothing reads parent\.last_reading"):
        run_table.Table(changed(line.known["LM"], ("parent", "last_reading"), [30.0, None]))
    with pytest.raises(ValueError, match="is continued without a panel"):
        run_table.Table(changed(line.known["LP"], ("parent", "kind"), "LL"))


# ── The registered tables ──────────────────────────────────────────────────


def test_lm_is_ll_with_another_forward():
    ll, lm = (run_table.load(x) for x in ("LL", "LM"))
    assert run_table.Table(ll).digest == "b11cfa0c383028a4380972852eda13b07b60d3beb14938cc6fa85a081ea7767a"  # the one in LL's permit
    assert {k for k in ll if ll[k] != lm[k]} == {"name", "record", "parent", "run_change", "chain"}
    assert {**lm["chain"], "links": 14} == ll["chain"]
    run_chain.goes_on(run_checks.Checks(ll, 1), run_table.Table(lm))


def test_lp_is_lm_with_days_and_readings_of_its_own():
    lm, lp = (run_table.load(x) for x in ("LM", "LP"))
    assert run_table.Table(lm).digest == "370f67b51b5a649307ed27cc46b20f15549acf6bb729490c3afc4dcbaf766966"  # the one in LM's permit
    assert {k for k in lm if lm[k] != lp[k]} == {"name", "record", "parent", "chain", "panel"}
    assert {**lp["panel"], "start_rungs": lm["panel"]["start_rungs"]} == lm["panel"]
    assert lp["parent"] == {"kind": f"LM-{lm['chain']['links']}", "line": "A", "chosen_by": "anew", "last_reading": [30.0, None]}


def test_the_packer_thins_the_old_chains_last_link_once_the_new_one_has_its_copy(line):
    p = run_pack.Packer(line.tmp, "LL,LM,LN,LP", line.tmp / "B", line.tmp / "V", SimpleNamespace())  # pyright: ignore[reportArgumentType]
    assert p.next_link(line.runs[3]) == [line.anew]
    assert p.original(line.anew, 7) == (line.runs[3] / "A/loop/gen_0007", line.runs[3])


def test_the_packer_takes_the_links_of_both_names(line):
    p = run_pack.Packer(line.tmp, "LL,LM", line.tmp / "B", line.tmp / "V", SimpleNamespace())  # pyright: ignore[reportArgumentType]
    assert p.runs() == [*line.runs[:3], line.lost]
    assert p.own(line.lost) == []
    assert p.next_link(line.runs[0]) == [line.runs[1]]  # so LL-01 may be thinned once LM-01 has its copy
    assert p.original(line.runs[2], 4) == (line.runs[0] / "A/loop/gen_0004", line.runs[0])
    assert json.dumps([x.name for x in p.runs()]) == json.dumps(sorted(x.name for x in p.runs()))
