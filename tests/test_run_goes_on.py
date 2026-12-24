"""A line that goes on under another table, with its network run otherwise (run_table.FORWARD), on the CPU: a tiny LL-01, two links of LM
with the net that torch compiled, and LN-01 with the loaded net again, by the real claim, supervisor, phase code and recount."""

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

from chess_anti_engine.utils import gpu_gate
from chess_anti_engine.utils.gpu_gate import argv_entry_point
from scripts import run_chain, run_checks, run_close, run_control, run_pack, run_table, tied_control, vo_search
from scripts.tied_prepare import read, sha, write
from scripts.vlc_checks import INVALID
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import changed
from tests.test_collect_compiled_forward import DESIGN

COMPILED, HIDE, SOURCE = "lean16_compiled", "CUDA_VISIBLE_DEVICES", tied_control.source
FIRST = 4  # the first generation of LL-01; every link here makes one


def _table(name: str, parent: str, form: str, ll: dict) -> dict:
    return {**ll, "name": name, "parent": {"kind": parent, "line": "A", "chosen_by": "continues"}, "run_change": {"forward_form": form}}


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
        known = {"LL": ll, "LM": _table("LM", "LL-01", COMPILED, ll), "LN": _table("LN", "LM-02", "module", ll)}
        out = SimpleNamespace(tmp=tmp, vp=vp, known=known, runs=[], counts=[])
        parent = vp.run
        for name, link, held in (("LL", 1, None), ("LM", 1, None), ("LM", 2, FIRST + 1), ("LN", 1, None)):
            reading = None if held is None else {"run": str(parent), "generation": held, "reading": 1, "goes_on": True, "point": 52.0, "least": 40.0,
                                                 "opponents": {"100": ["n1024"], "256": ["n1536"]}}
            if name == "LN":
                out.refused = _given_up(out, parent)
            again = (name, link) == ("LM", 1)
            with rt.Walk(tmp, known[name], parent, link=link, reading=reading, known=known, child=_fails_in_training_once if again else None) as w:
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
    assert settings[0] == settings[1] == settings[2] == settings[3]
    shown = [read(run / "end.json")["generations"]["A"][0]["lever"]["collect"].get("forward") for run in line.runs]
    assert [x and x["forward_form"] for x in shown] == [None, COMPILED, COMPILED, None]


def test_a_resumed_link_finds_the_programs_and_plays_its_generation_anew(line):
    first, second = (_collect(run, g) for g, run in enumerate(line.runs[1:3], FIRST + 1))
    assert [j["code"] for j in read(line.runs[1] / "end.json")["jobs"] if j["name"].startswith("A-")] == [1, 0]
    assert "forward_fill" not in first  # the failed job made them
    assert first["procs_resumed"] == []
    assert second["forward_fill"]["why"] == "there was none"  # once in every link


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


BEGAN, PIN, NEXT = 10**18, "d" * 40, "f" * 40


def _lies(tmp: Path, name: str, after: str, made: int = 0, *, open_: bool = False, closed: str | None = None) -> None:
    """A link in a made-up folder: how many generations it made, whether it got further than its claim, the pin its close named."""
    run = tmp / f"{name}-20261231"
    run.mkdir()
    write(run / "start.json", {"lines": ["A"], "bases": {"A": 5}, "wall": BEGAN, "revision": PIN, "parent": {"run": str(tmp / f"{after}-20261231")}})
    for g in range(6, 6 + made):
        (run / f"A/loop/gen_{g:04d}").mkdir(parents=True)
        (run / f"A/loop/gen_{g:04d}/phase.json").touch()
    if open_ or closed:
        (run / "attempts").mkdir()
        (run / "attempts/00.json").touch()
    if closed:
        write(run / "closed.json", {"line": "A", "last": 5, "cause": "failures", "revision": closed, "rejected": False})


def _may(line: SimpleNamespace, tmp: Path, name: str, *links: str, skipped: tuple[str, ...] = (), now: int = BEGAN, pin: str = PIN) -> None:
    """The claim of ``name`` from the last of ``links``, as the command asks it."""
    chain = {"fork": {"base": 3}, "readings": [],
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


def test_a_line_and_the_one_that_took_it_over_are_not_claimed_together(line, tmp_path):
    """LL's claim takes this lock at its older pin too, and holds it until the link ends."""
    command = run_control.Command(run_checks.Checks(line.known["LM"], 1))
    a = {"run": str(tmp_path / "LM-01-20261231"), "parent": {"chain": {"links": [{"run": str(tmp_path / "LL-01-20261231")}]}}}
    with (tmp_path / "LL-CLAIM.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="another claim of the line is at work"):
            command.claim(a, [])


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
    (("run_change",), {"resign_threshold": -0.8}, "a chain changes nothing but the number of players and how the network runs"),
    (("run_change",), {"forward_form": "lean16"}, "run_change.forward_form"),
    (("parent", "chosen_by"), "rule", "is continued without a panel"), (("parent", "kind"), "LL", "is continued without a panel"),
    (("parent", "kind"), "LM-01", "a run cannot continue itself")])
def test_a_table_that_cannot_be_is_refused(line, path, value, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        run_table.Table(changed(line.known["LM"], path, value))


def test_a_run_with_arms_does_not_go_on_from_a_link():
    table = changed(changed(rt.after_a(), ("parent", "kind"), "LL-01"), ("parent", "chosen_by"), "continues")
    with pytest.raises(ValueError, match="only a chain goes on from a link of another one"):
        run_table.Table(table)


# ── The registered tables ──────────────────────────────────────────────────


def test_lm_is_ll_with_another_forward():
    ll, lm = (run_table.load(x) for x in ("LL", "LM"))
    assert run_table.Table(ll).digest == "b11cfa0c383028a4380972852eda13b07b60d3beb14938cc6fa85a081ea7767a"  # the one in LL's permit
    assert {k for k in ll if ll[k] != lm[k]} == {"name", "record", "parent", "run_change", "chain"}
    assert {**lm["chain"], "links": 14} == ll["chain"]
    run_chain.goes_on(run_checks.Checks(ll, 1), run_table.Table(lm))


def test_the_packer_takes_the_links_of_both_names(line):
    p = run_pack.Packer(line.tmp, "LL,LM", line.tmp / "B", line.tmp / "V", SimpleNamespace())  # pyright: ignore[reportArgumentType]
    assert p.runs() == [*line.runs[:3], line.lost]
    assert p.own(line.lost) == []
    assert p.next_link(line.runs[0]) == [line.runs[1]]  # so LL-01 may be thinned once LM-01 has its copy
    assert p.original(line.runs[2], 4) == (line.runs[0] / "A/loop/gen_0004", line.runs[0])
    assert json.dumps([x.name for x in p.runs()]) == json.dumps(sorted(x.name for x in p.runs()))
