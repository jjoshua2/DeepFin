"""A line that goes on over several runs (scripts/run_chain.py), on the CPU: three tiny links after the sealed tiny VP run, by the real
claim, supervisor, phase code and recount. The second link is resumed, fails, and is closed; the third goes on from there. Then
what a claim and a close refuse, how a job waits, and the readings on synthetic scores. No GPU child is started, nothing is
signalled."""

from __future__ import annotations

import contextlib
import fcntl
import gc
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import (
    run_chain,
    run_checks,
    run_close,
    run_control,
    run_reading,
    run_table,
    vm_control,
    vn_control,
    vp_operator,
)
from scripts import tied_control as tc
from scripts.run_checks import Checks
from scripts.tied_prepare import read, sha, write
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED, NS
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import changed

MOVED = "[simple_rl] stamp collect_first_move generation=8 mono_ns=1 wall_ns=1 pid=1 proc=0/1\n"
NEXT_PIN, OLD_PIN = "f" * 40, "d" * 40
FORK = {"run": "/o/VP-20261222", "base": 4}  # as a chain of LL has it


@pytest.fixture(autouse=True)
def few(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)


@pytest.fixture(scope="module")
def vp(tmp_path_factory) -> Iterator[SimpleNamespace]:
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as made:
        yield made


def _fails(says: dict[int, list[str]]) -> Any:
    """A child whose generation ends with exit 1 and these words, one after the other, and then works."""

    def child(run: Path, line: str, g: int) -> tuple[int, str]:
        if says.get(g):
            (run / line / f"loop/gen_{g:04d}/collect").mkdir(parents=True)
            return 1, says[g].pop(0)
        return vp_tiny.produce(run, line, g, rt._child, run_control.PHASE)

    return child


def _cut_short(path: Path, data: dict) -> None:
    """A record whose writer died in the middle of it."""
    path.write_text(json.dumps(data)[:20])
    raise KeyboardInterrupt


def _permit(w: rt.Walk, cause: str, **more: Any) -> Path:
    """The coordinator's permit to close this link."""
    run, stop = w.run, w.run / "stopped.json"
    path = run.parent / f"close-{run.name}-{len(list(run.parent.glob('close-*.json')))}.json"
    write(path, {"run": str(run), "cause": cause, "stopped_sha256": sha(stop) if stop.exists() else None, "revision": NEXT_PIN,
                 "amendment": None, **more})
    return path


def _close(w: rt.Walk, permit: Path) -> int:
    return run_close.close(w.a, sha(w.run / "start.json"), permit, sha(permit), w.command.Run)


def _reading(run: Path, g: int, n: int) -> dict:
    return {"run": str(run), "generation": g, "reading": n, "goes_on": True, "point": 52.0, "least": 40.0,
            "opponents": {"100": ["n1024"], "256": ["n1536"]}}


@pytest.fixture(scope="module")
def line(vp, tmp_path_factory) -> SimpleNamespace:
    """Links 1 to 3, planned at two generations each. The first makes 5 and 6, and a reading is held. The second makes 7 after a child
    that ended before its first move, fails twice at 8 and is closed, at the second try of the command. The third makes 8 and 9."""
    tmp = tmp_path_factory.mktemp("line")
    out = SimpleNamespace(table=rt.a_chain(vp.probe, readings=((2, 40.0), (2, 30.0))), walks=[], ends=[], counts=[], refused="", tmp=tmp)
    died = MOVED + "RuntimeError: CUDA error: unknown error\n"
    with patch.object(run_table, "N_MIN", 1), rt.around(vp):
        with rt.Walk(tmp, out.table, vp.run, link=1) as w:
            assert w.start() == 0
            _sealed(out, w)
        with rt.Walk(tmp, out.table, w.run, link=2, reading=_reading(w.run, 6, 1), child=_fails({7: ["no CUDA-capable device\n"], 8: [died, died]})) as w:
            w.command.only_a_claim(w.a)
            assert [w.start(), w.resume(), w.resume()] == [EXIT_PAUSED, EXIT_PAUSED, EXIT_STOPPED]
            permit = _permit(w, "failures", revision=vp_tiny.REVISION["sha"])
            with patch.object(run_control.Run, "finish", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
                _close(w, permit)  # everything lies aside, and nothing is sealed
            with pytest.raises(ValueError, match="finished run") as exc:
                w.resume()
            out.refused = str(exc.value)
            assert _close(w, permit) == 0
            _sealed(out, w)
        with rt.Walk(tmp, out.table, w.run, link=3) as w:
            w.command.only_a_claim(w.a)
            assert w.start() == 0
            _sealed(out, w)
    return out


def _sealed(out: SimpleNamespace, w: rt.Walk) -> None:
    out.walks.append(w)
    out.ends.append(read(w.run / "end.json"))
    out.counts.append(w.recount())


# ── The walk ───────────────────────────────────────────────────────────────


def test_a_line_goes_on_from_link_to_link(line, vp):
    made = [[r["generation"] for r in end["generations"]["A"]] for end in line.ends]
    assert made == [[5, 6], [7], [8, 9]]
    assert [c["generation"] for c in line.counts] == [6, 7, 9]
    assert [c["reading_due"] for c in line.counts] == [1, None, 2]  # after 2, 1 and 3 generations since the last one
    fork, runs = {"run": str(vp.run), "end_sha256": sha(vp.run / "end.json"), "line": "A", "base": 4}, [w.run for w in line.walks]
    chains = [read(run / "start.json")["parent"]["chain"] for run in runs]
    assert all(fork.items() <= c["fork"].items() for c in chains)
    assert [[(x["run"], x["end_sha256"], x["base"], x["n"]) for x in c["links"]] for c in chains] == \
        [[(str(run), sha(run / "end.json"), b, n) for run, b, n in zip(runs, (4, 6), (2, 1), strict=False)][:k] for k in range(3)]
    assert [[r["reading"] for r in c["readings"]] for c in chains] == [[], [1], [1]]
    assert all(c["decides"].startswith("nothing: a chain's readings") for c in line.counts)


def test_the_net_and_the_games_go_on_where_the_last_link_ended(line):
    """The third link trains generation 7's net on, and draws its openings from there."""
    second, third = (w.run / "A/loop" for w in line.walks[1:])
    before, first = read(second / "gen_0007/collect/manifest.json"), read(third / "gen_0008/collect/manifest.json")
    assert first["opening_cursor_before"]["books"] == before["opening_cursor"]["books"]
    assert sha(third / "gen_0007/train/model.pt") == sha(second / "gen_0007/train/model.pt")
    assert (third / "gen_0007/train/model.pt").stat().st_ino != (second / "gen_0007/train/model.pt").stat().st_ino


def test_a_child_that_ended_before_its_first_move_is_no_failure(line):
    jobs = {j["name"]: j["interrupted"] for j in line.ends[1]["jobs"]}
    assert jobs == {"I_a00_0": None, "A-7_a00_0": run_control.NOT_PLAYED, "A-7_a01_0": None}
    assert line.counts[1]["replays"] == 0


def test_a_closed_link_ends_at_its_last_sound_generation_and_says_what_it_set_aside(line):
    run, closed = line.walks[1].run, line.ends[1]["closed"]
    assert (closed["last"], closed["planned"], closed["cause"], closed["dropped_whole"]) == (7, 2, "failures", None)
    assert closed["stopped"]["reason"].startswith("A-8: failure cap (2 for the job, ")
    assert {"A/loop/gen_0008", "stopped.json", "jobs/A-8_a01_0.json", "jobs/A-8_a02_0.log"} <= set(closed["aside"])
    assert all((run / "closed" / x).exists() and not (run / x).exists() for x in closed["aside"])
    assert "closed.json" in line.refused  # between the two tries no resume could take it up
    assert read(line.walks[2].run / "start.json")["parent"]["chain"]["links"][1]["closed"] == \
        {"cause": "failures", "last": 7, "amendment": None, "revision": vp_tiny.REVISION["sha"], "rejected": False}


def test_the_link_after_a_close_counts_its_false_resignations_on(line):
    rows, after = line.ends[1]["generations"]["A"], line.ends[2]["generations"]["A"]
    chain = read(line.walks[2].run / "start.json")["parent"]["chain"]
    carried = {k: rows[0][k] for k in ("played_out", "wrong")}
    assert chain["links"][1]["resignations"] == carried
    assert chain["links"][0]["resignations"] is None  # a full link hands on none
    assert after[0]["wilson_lower"] == tc.safety([carried, after[0]]) != tc.safety([after[0]])
    assert line.ends[1]["generations"]["A"][0]["wilson_lower"] == tc.safety([rows[0]])


# ── The claim ──────────────────────────────────────────────────────────────


def _authorized(line: SimpleNamespace, vp: SimpleNamespace, tmp: Path, parent: Path, link: int, **kw: Any) -> rt.Walk:
    with rt.around(vp), rt.Walk(tmp, line.table, parent, link=link, **kw) as w:
        return w


@pytest.mark.parametrize(("reading", "why"), [
    (None, "at generation 6 reading 1 is due: the permit must name its decision"),
    ({"goes_on": False, "point": 39.9}, "the reading at generation 6 ends the line: 39.9 at 256 searches is below 40.0"),
    ({"generation": 5}, "the reading is of another generation"), ({"run": "/other"}, "the reading is of another generation")])
def test_a_link_waits_for_the_reading_that_is_due(line, vp, tmp_path, reading, why):
    first = line.walks[0].run
    with pytest.raises(ValueError, match=re.escape(why)):
        _authorized(line, vp, tmp_path, first, 2, reading=None if reading is None else {**_reading(first, 6, 1), **reading})


def test_a_reading_that_is_not_due_is_refused(line, vp, tmp_path):
    second = line.walks[1].run
    with pytest.raises(ValueError, match="at generation 7 no reading is due, and the permit names a decision"):
        _authorized(line, vp, tmp_path, second, 3, reading=_reading(second, 7, 2))


def test_a_later_link_is_checked_as_a_first_one(line, vp, tmp_path, monkeypatch):
    """Its base line's settings and limits, and the panel's openings, which must still be the registered ones."""
    seen: list[str] = []
    for name in ("_base_as_claimed", "_limits_admit_the_base", "_openings"):
        monkeypatch.setattr(Checks, name, lambda self, *a, name=name, real=getattr(Checks, name): seen.append(name) or real(self, *a))
    second = line.walks[1].run
    _authorized(line, vp, tmp_path / "a", second, 3)
    assert {"_base_as_claimed", "_limits_admit_the_base", "_openings"} == set(seen)
    si, checks = read(second / "start.json"), Checks(line.table, 2)
    assert checks.registered(si)
    assert not checks.registered({**si, "parent": {k: x for k, x in si["parent"].items() if k != "chain"}})
    monkeypatch.setattr(rt, "BOOK", rt.BOOK + "\n")
    with pytest.raises(ValueError, match="in the bank is not the registered file"):
        _authorized(line, vp, tmp_path / "b", second, 3)


@pytest.mark.parametrize(("link", "permit", "why"), [
    (2, {"revision": NEXT_PIN}, "the line's permit is for another table or another pin"), (2, {"table": "0" * 64}, "for another table or another pin"),
    (2, {"line": "LM"}, "for another table or another pin"), (2, {"links": 4}, "goes beyond the table's 3 links and 2 days"),
    (2, {"days": 3}, "goes beyond the table's 3 links and 2 days"), (3, {"links": 2}, "link 3: the line's permit is for 2"),
    (2, {"more": 1}, "the line's permit fields"), (1, {}, "a link continues an earlier one of its line")])
def test_the_lines_permit_is_for_this_table_this_pin_and_so_many_links(line, vp, tmp_path, link, permit, why):
    first = line.walks[0].run
    with pytest.raises(ValueError, match=re.escape(why)):
        _authorized(line, vp, tmp_path, first, link, line_permit=permit, reading=_reading(first, 6, 1))


def test_a_run_and_its_table_agree_on_being_a_link(line, monkeypatch):
    monkeypatch.setattr(run_table, "load", lambda name: line.table if name == "LL" else rt.after_a())
    assert (run_checks.of_run(Path("/x/LL-07-20261231")).RUN_PREFIX, run_checks.of_parent("LL-07").link) == ("LL-07", 7)
    with pytest.raises(ValueError, match="a run of the table LL is named LL-<link>-<date>"):
        run_checks.of_run(Path("/x/LL-20261231"))
    with pytest.raises(ValueError, match="a run of the table WA is named WA-<date>"):
        run_checks.of_run(Path("/x/WA-01-20261231"))


class Beside:
    """A claim's record and permit in a made-up folder of links."""

    def __init__(self, tmp: Path, links: int = 1, link: int = 2, **permit: Any) -> None:
        self.table, self.now = run_table.Table(rt.a_chain()), time.time_ns()
        self.runs = [tmp / f"LL-{k:02d}-20261231" for k in range(1, links + 1)]
        for run in self.runs:
            run.mkdir()
        self.file = tmp / "line.json"
        write(self.file, {"line": "LL", "table": "", "revision": "", "folder": str(tmp), "links": 3, "days": 2, "skipped": [], "repinned": [],
                          "goes_on_unread": [], **permit})
        chain = {"fork": FORK, "readings": [], "links": [{"run": str(x), "claimed": self.now - 86400 * NS, "closed": None, "revision": OLD_PIN}
                                                                for x in self.runs if x.name not in permit.get("skipped", [])]}
        self.a: dict[str, Any] = {"run": str(tmp / f"LL-{link:02d}-20261231"), "line_permit": {"file": str(self.file)}, "parent": {"chain": chain}, "revision": OLD_PIN}

    def claim(self, now: int | None = None) -> None:
        run_chain.may_claim(self.a, self.table, now or self.now)


def test_a_claim_ends_with_the_permits_days_or_its_revocation(tmp_path):
    x = Beside(tmp_path)
    x.claim()
    x.claim(x.now + 86400 * NS)
    with pytest.raises(ValueError, match="the line's permit ended 2 days after the first link's claim"):
        x.claim(x.now + 86401 * NS)
    (tmp_path / "LL-REVOKED").touch()  # beside the links, for every permit file of the line
    with pytest.raises(ValueError, match="the line's permit is revoked"):
        x.claim()


def test_a_lines_permit_is_for_links_in_one_folder(tmp_path):
    """Else two first links in two folders could both continue the fork."""
    x = Beside(tmp_path, links=0, link=1)
    x.claim()
    (tmp_path / "other").mkdir()
    x.a["run"] = str(tmp_path / "other/LL-01-20261231")
    with pytest.raises(ValueError, match="the line's permit is for links in"):
        x.claim()


@pytest.mark.parametrize("cause", ["failures", "budget", "rejection"])
@pytest.mark.parametrize("skipped", [False, True])
def test_the_link_after_a_close_runs_at_the_pin_that_the_close_named(tmp_path, cause, skipped):
    """Whether it continues the closed link or takes its place."""
    name = "LL-02-20261231"
    x = Beside(tmp_path, links=2, link=3, **({"skipped": [name]} if skipped else {}))
    closed = {"cause": cause, "revision": NEXT_PIN, "rejected": cause == "rejection"}
    if skipped:
        write(x.runs[1] / "closed.json", closed)
        write(x.runs[1] / "start.json", {"lines": ["A"], "bases": {"A": 6}, "wall": x.now - 1, "revision": OLD_PIN})
    else:
        x.a["parent"]["chain"]["links"][1]["closed"] = closed
    with pytest.raises(ValueError, match=f"{name} was closed for the pin {NEXT_PIN}, and this is {OLD_PIN}"):
        x.claim()
    x.a["revision"] = NEXT_PIN
    x.claim()
    x.a["revision"] = "e" * 40
    with pytest.raises(ValueError, match="was closed for the pin"):
        x.claim()
    x.file.write_text(json.dumps({**read(x.file), "repinned": [name]}))  # the coordinator's word for a third pin
    x.claim()
    x.a["revision"] = OLD_PIN
    if cause == "rejection":
        with pytest.raises(ValueError, match="a rejected generation is not played again at the same pin"):
            x.claim()
    else:
        x.claim()


def test_two_closes_before_a_link_bind_it_each_in_its_way(tmp_path):
    """The newest one names the pin. A generation that any of them rejected is not played again at its pin."""
    third, second = "c" * 40, "LL-03-20261231"
    x = Beside(tmp_path, links=3, link=4, skipped=[second])
    x.a["parent"]["chain"]["links"][1]["closed"] = {"cause": "rejection", "revision": NEXT_PIN, "rejected": True}
    write(x.runs[2] / "closed.json", {"cause": "budget", "revision": third, "rejected": False})
    write(x.runs[2] / "start.json", {"lines": ["A"], "bases": {"A": 6}, "wall": x.now - 1, "revision": NEXT_PIN})
    x.a["revision"] = NEXT_PIN  # the older close named it
    with pytest.raises(ValueError, match=f"{second} was closed for the pin {third}, and this is {NEXT_PIN}"):
        x.claim()
    x.a["revision"] = third
    x.claim()
    x.file.write_text(json.dumps({**read(x.file), "repinned": [second]}))
    x.a["revision"] = OLD_PIN
    with pytest.raises(ValueError, match="a rejected generation is not played again at the same pin"):
        x.claim()


def test_a_close_that_a_later_link_followed_binds_no_more(tmp_path):
    """Link 2 was closed and skipped, link 3 took its place and ran to its end: link 4 follows that one."""
    x = Beside(tmp_path, links=3, link=4, skipped=["LL-02-20261231"])
    write(x.runs[1] / "closed.json", {"cause": "rejection", "revision": NEXT_PIN, "rejected": True})
    write(x.runs[1] / "start.json", {"lines": ["A"], "bases": {"A": 6}, "wall": x.now - 1, "revision": "e" * 40})
    x.claim()


def test_two_links_cannot_continue_one_parent(tmp_path):
    """A link whose directory stands there and is not in the chain stops every claim, whatever became of it."""
    x = Beside(tmp_path, link=3)
    x.runs[0].with_name("LL-02-20261230").mkdir()
    with pytest.raises(ValueError, match=re.escape("beside this link lie ['LL-01-20261231', 'LL-02-20261230']; it follows ['LL-01-20261231']")):
        x.claim()
    (tmp_path / "LL-02-20261230").rmdir()
    with pytest.raises(ValueError, match=re.escape("the links' numbers [1, 3] do not follow on")):
        x.claim()


def test_the_links_of_a_line_lie_side_by_side(tmp_path):
    x = Beside(tmp_path)
    x.a["parent"]["chain"]["links"][0]["run"] = "/elsewhere/LL-01-20261231"  # where no look at the neighbours would find a second one
    with pytest.raises(ValueError, match="the links of a line lie side by side"):
        x.claim()


def test_the_command_refuses_before_the_permit_is_used(tmp_path, monkeypatch):
    """Everything above through the command that the operator gives: the revocation, a neighbour, a skipped link that could go on."""
    opened: list[str] = []
    monkeypatch.setattr(vn_control, "open_run", lambda si, argv, kind: opened.append(si["run"]) or 0)
    for name in ("fits_the_card", "say_hours", "unused_draws"):  # these read the parent's files, which are made up here
        monkeypatch.setattr(Checks, name, lambda *a: {})
    with _made(tmp_path) as w:
        beside, used = w.run.parent, w.permit.with_suffix(".used")
        (beside / "LL-REVOKED").touch()
        with pytest.raises(ValueError, match="the line's permit is revoked"):
            w.command.claim(w.a, [])
        (beside / "LL-REVOKED").unlink()
        (beside / "LL-01-20261230").mkdir()
        with pytest.raises(ValueError, match="beside this link lie"):
            w.command.claim(w.a, [])
        permit = Path(w.a["line_permit"]["file"])
        whole = permit.read_text()
        permit.write_text(json.dumps({**json.loads(whole), "skipped": ["LL-01-20261230"]}))
        (beside / "LL-01-20261230/attempts").mkdir()
        (beside / "LL-01-20261230/attempts/00.json").touch()
        with patch.object(run_chain, "named", lambda x, real=run_chain.named: ("LL", 2) if x == w.run.name else real(x)), \
                pytest.raises(ValueError, match="LL-01-20261230 got further than its claim: it is closed first"):
            w.command.claim(w.a, [])
        assert (opened, used.exists(), w.run.exists()) == ([], False, False)
        shutil.rmtree(beside / "LL-01-20261230")
        permit.write_text(whole)
        with (beside / "LL-CLAIM.lock").open("a") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(ValueError, match="another claim of the line is at work"):
                w.command.claim(w.a, [])
        assert w.command.claim(w.a, []) == 0
        assert opened == [str(w.run)]


def test_the_false_resignations_of_closed_links_in_a_row_add_up():
    def end(played: int, wrong: int) -> dict:
        return {"closed": {"cause": "failures", "last": 7, "amendment": None, "revision": NEXT_PIN, "rejected": False},
                "generations": {"A": [{"played_out": played, "wrong": wrong}] * 2}}

    chain: dict[str, Any] = {"fork": FORK, "links": [], "readings": []}
    totals = []
    pst: dict[str, Any] = {"revision": OLD_PIN, "wall": 1, "bases": {"A": 4}, "n": {"A": 2}}
    for k, (played, wrong) in enumerate([(100, 1), (50, 2)]):
        chain = run_chain.grown(Path(f"/x/LL-0{k + 1}-20261231"), "e", "A", {**pst, "parent": {"chain": chain}}, end(played, wrong))
        totals.append(run_chain.carried(chain))
    assert totals == [[{"played_out": 200, "wrong": 2}], [{"played_out": 300, "wrong": 6}]]
    full = {k: x for k, x in end(9, 9).items() if k != "closed"}
    chain = run_chain.grown(Path("/x/LL-03-20261231"), "e", "A", {**pst, "parent": {"chain": chain}}, full)
    assert run_chain.carried(chain) == []  # a full link hands on none


def test_a_link_without_a_generation_is_skipped_by_the_lines_permit(tmp_path):
    x = Beside(tmp_path, links=2, link=3, skipped=["LL-02-20261231"])
    x.claim()  # it ended before its start record
    lost = x.runs[1]
    write(lost / "start.json", {"lines": ["A"], "bases": {"A": 6}, "wall": x.now - 1})
    for g in (6, 7):  # the copy of the parent's last one, and one of its own without a seal
        (lost / f"A/loop/gen_{g:04d}").mkdir(parents=True)
    (lost / "A/loop/gen_0006/phase.json").touch()
    x.claim()
    (lost / "A/loop/gen_0007/phase.json").touch()
    with pytest.raises(ValueError, match="LL-02-20261231 sealed generations of its own: it is continued, and not skipped"):
        x.claim()


def test_a_link_is_skipped_when_nothing_can_take_it_up_again(tmp_path):
    lost = tmp_path / "LL-02-20261231"
    lost.mkdir()
    run_close.may_skip(lost)  # it ended in its claim
    (lost / "supervisor.lock").touch()
    with (lost / "supervisor.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="a supervisor holds LL-02-20261231"):
            run_close.may_skip(lost)
    with patch.object(run_close, "survivors", lambda run: [77]), pytest.raises(ValueError, match=re.escape("processes [77] name LL-02-20261231")):
        run_close.may_skip(lost)
    run_close.may_skip(lost)
    write(lost / "start.json", {"bases": {"A": 6}})
    (lost / "attempts").mkdir()
    (lost / "attempts/00.json").touch()  # from here on a resume could take it up
    with pytest.raises(ValueError, match="got further than its claim: it is closed first"):
        run_close.may_skip(lost)
    write(lost / "closed.json", {"line": "A", "last": 6})
    run_close.may_skip(lost)
    (lost / "closed.json").unlink()
    write(lost / "closed.json", {"line": "A", "last": 7})
    with pytest.raises(ValueError, match="it is closed first"):
        run_close.may_skip(lost)


def test_a_skipped_first_link_began_the_lines_days(tmp_path):
    x = Beside(tmp_path, links=1, link=2, skipped=["LL-01-20261231"])
    write(x.runs[0] / "start.json", {"lines": ["A"], "bases": {"A": 4}, "wall": x.now - 3 * 86400 * NS})
    with pytest.raises(ValueError, match="ended 2 days after the first link's claim"):
        x.claim()


def test_a_second_unread_reading_in_a_row_needs_the_lines_permit(tmp_path):
    x = Beside(tmp_path)
    chain = x.a["parent"]["chain"]
    chain["readings"] = [{"generation": 6, "goes_on": None}]
    x.claim()
    chain["readings"] += [{"generation": 8, "goes_on": True}, {"generation": 10, "goes_on": None}]
    x.claim()
    chain["readings"].append({"generation": 12, "goes_on": None})
    with pytest.raises(ValueError, match=re.escape("the readings at generations [10, 12] could not be read")):
        x.claim()
    x.file.write_text(json.dumps({**read(x.file), "goes_on_unread": [12]}))
    x.claim()


@pytest.mark.parametrize(("readings", "now", "due"), [
    ([], 483, None), ([], 484, 0), ([], 604, 0), ([(484, True)], 963, None), ([(484, True)], 964, 1), ([(484, None)], 604, 0),
    ([(484, None), (604, True)], 1083, None), ([(484, None), (604, True)], 1084, 1), ([(484, True), (964, True)], 1684, None)])
def test_a_reading_is_due_by_the_generations_since_the_last_one_held(readings, now, due):
    """An unread one is due again at the next link's end, and the next one's distance counts from where it was held."""
    table = SimpleNamespace(chain=SimpleNamespace(readings=[{"generations": 480}, {"generations": 480}]))
    chain: dict[str, Any] = {"fork": FORK, "links": [{"base": now - 4, "n": 4}], "readings": [{"generation": g, "goes_on": x} for g, x in readings]}
    with patch.object(run_table, "N_MIN", 4):
        assert run_chain.due(chain, table) == due  # pyright: ignore[reportArgumentType]
        chain["links"][-1]["n"] = 3
        assert run_chain.due(chain, table) is None  # it has not made the four nets  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(("path", "value", "why"), [
    (("control",), "B", "the control must be the first line"), (("parent", "line"), "B", "a chain is one line, which keeps the parent's letter B"),
    (("run_change",), {"resign_threshold": -0.8}, "a chain changes nothing"), (("chain", "links"), 1, "chain.links: 1 is no value"),
    (("chain", "band"), [0.45, 0.8], "chain.band"), (("chain", "readings"), [{"generations": 7, "least": 40.0}], "the last one is held at the end of link 4, and there are 3"),
    (("chain", "readings"), [{"generations": 3, "least": 40.0}] * 2, "the last one is held at the end of link 4, and there are 3"),
    (("chain", "readings"), [{"generations": 4, "least": 40}], "chain.readings"), (("chain",), None, "a run needs a line beside its control"),
    (("chain", "days"), KeyError, "the table gives no chain.days"), (("chain", "more"), 1, "nothing reads chain.more")])
def test_a_chain_that_cannot_be_is_refused(path, value, why):
    with pytest.raises(ValueError, match=re.escape(why)):
        run_table.Table(changed(rt.a_chain(), path, value))


def test_every_value_of_a_chain_is_read():
    """What each one changes: links and days the line's permit, the readings when one is due and its limit, the band the pilot (below)."""
    table = rt.a_chain(readings=((4, 40.0),))
    t = run_table.Table(table)
    assert t.chain is not None
    assert (t.chain.links, t.chain.days, t.chain.readings, t.chain.band) == (3, 2, [{"generations": 4, "least": 40.0}], [0.45, 0.58])


# ── The close ──────────────────────────────────────────────────────────────


CAP, REJECTED = "A-8: failure cap (2 for the job, 2 in the run)", "A-8: the child's own check rejected the generation (exit 12)"


class Stopped:
    """A link that stopped for good at generation 8, whose first own one is 7."""

    def __init__(self, tmp: Path, reason: str | None, invalid: str | None = None, hours_left: float = 9.0, closed: str | None = None,
                 fork: dict | None = None) -> None:
        self.run = tmp / "LL-02-20261231"
        gen = self.run / "A/loop/gen_0008"
        gen.mkdir(parents=True)
        if invalid is None and "rejected" in str(reason):
            invalid = "ValueError: another scale"
        if invalid is not None:
            write(gen / "invalid.json", {"reason": invalid})
        if reason is not None:
            write(self.run / "stopped.json", {"reason": reason})
        links = [{"run": str(tmp / "LL-01-20261231"), "closed": None}]
        links += [] if closed is None else [{**links[0], "closed": {"cause": closed}}]
        self.si = {"revision": OLD_PIN, "bases": {"A": 6}, "n": {"A": 120}, "deadline": time.time_ns() + round(hours_left * 3600 * NS),
                   "parent": {"chain": {"fork": FORK, "links": links} if fork is None else {"fork": fork, "links": []}}}
        self.kind = SimpleNamespace(CHECKS=SimpleNamespace(CONTROL="A"))
        self.failed: dict[str, Any] = {"kind": "generation", "line": "A", "generation": 8, "label": "A-8"}

    def close(self, cause: str, **more: Any) -> dict:
        stop = self.run / "stopped.json"
        p = {"run": str(self.run), "cause": cause, "stopped_sha256": sha(stop) if stop.exists() else None, "revision": NEXT_PIN, "amendment": None, **more}
        with patch.object(run_close, "first_unsealed", lambda run, kind: self.failed):
            return run_close.record(self.si, self.run, p, {}, self.kind)


@pytest.mark.parametrize(("reason", "cause"), [(CAP, "failures"), ("budget", "budget"), (REJECTED, "rejection"),
                                               ("A-8: the child's own check rejected the generation (invalid.json)", "rejection")])
def test_the_three_causes_close_a_link(tmp_path, reason, cause):
    assert Stopped(tmp_path, reason).close(cause)["last"] == 7


@pytest.mark.parametrize("cause", ["failures", "budget", "rejection", "other"])
@pytest.mark.parametrize("reason", [
    "A-8: VTP fork: false resignation stop", "A-8: VTP fork: value drift stop of the control: {'moved': 0.4}", "I: VTP fork: identity differs from VSC: x",
    "A-8: failed child left a complete output; no replay", "A-8: VTP fork: phase receipt"])
def test_every_other_stop_is_final(tmp_path, reason, cause):
    with pytest.raises(ValueError, match="is refused: the link stopped with"):
        Stopped(tmp_path, reason).close(cause)


@pytest.mark.parametrize(("reason", "cause", "more", "why"), [
    (CAP, "budget", {}, "is refused"), (CAP, "rejection", {}, "is refused"), (REJECTED, "failures", {}, "is refused"),
    (CAP, "failures", {"stopped_sha256": "0" * 64}, "the permit is for another stop"), (CAP, "failures", {"run": "/x"}, "close permit fields"),
    (CAP, "failures", {"revision": "main"}, "close permit fields"), (CAP.replace("A-8", "A-9"), "failures", {}, "the stop is not that of A-8"),
    (REJECTED, "rejection", {"revision": OLD_PIN}, "for a new pin only")])
def test_a_close_needs_the_permit_for_this_stop(tmp_path, reason, cause, more, why):
    with pytest.raises(ValueError, match=why):
        Stopped(tmp_path, reason).close(cause, **more)


@pytest.mark.parametrize("invalid", ["ValueError: VTP fork: false resignation stop", "ValueError: too many resigned games", "ValueError: value drift 0.4"])
def test_a_child_that_rejected_a_runs_own_stop_closes_nothing(tmp_path, invalid):
    with pytest.raises(ValueError, match="a close is refused after"):
        Stopped(tmp_path, REJECTED, invalid=invalid).close("rejection")


@pytest.mark.parametrize("reason", ["budget", None])
def test_a_rejection_that_nobody_judged_is_not_closed_as_the_end_of_the_hours(tmp_path, reason):
    """The supervisor was lost after the child had rejected the generation, and then the hours ran out."""
    x = Stopped(tmp_path / "a", reason, invalid="ValueError: another scale", hours_left=0.4)
    with pytest.raises(ValueError, match="a rejection is closed for a new pin only"):
        x.close("budget", revision=OLD_PIN)
    assert x.close("budget")["rejected"] is True  # so that the next claim keeps the old pin out, whatever its permit says
    with pytest.raises(ValueError, match="a close is refused after"):
        Stopped(tmp_path / "b", reason, invalid="ValueError: VTP fork: false resignation stop", hours_left=0.4).close("budget")


def test_a_link_whose_hours_ended_while_it_was_paused_is_closed_for_that_alone(tmp_path):
    with pytest.raises(ValueError, match="the link has hours left: resume it"):
        Stopped(tmp_path / "a", None, hours_left=0.6).close("budget")
    late = Stopped(tmp_path / "b", None, hours_left=0.4)  # less than a generation's reserve, which a resume asks for
    assert late.close("budget")["stopped"] is None
    with pytest.raises(ValueError, match="only the end of the hours closes such a link"):
        late.close("failures")


def test_a_second_close_for_the_same_cause_needs_an_amendment(tmp_path):
    x = Stopped(tmp_path, CAP, closed="failures")
    for amendment in (None, " "):
        with pytest.raises(ValueError, match="the line was closed for failures before"):
            x.close("failures", amendment=amendment)
    assert x.close("failures", amendment="Amendment 2")["amendment"] == "Amendment 2"
    assert Stopped(tmp_path / "other", CAP, closed="budget").close("failures")["last"] == 7


@pytest.mark.parametrize("where", ["a link of the older chain", "a skipped link of the older table"])
def test_a_chain_that_begins_anew_forgets_no_close(tmp_path, where):
    """Its first link is closed for a cause for which the line was closed before it began."""
    fork: dict[str, Any] = {"run": str(tmp_path / "LK-03-20261230"), "base": 6}
    if where == "a link of the older chain":
        fork["causes"] = ["failures"]
    else:
        (tmp_path / "LK-02-20261230").mkdir()
        write(tmp_path / "LK-02-20261230/closed.json", {"cause": "failures"})
    x = Stopped(tmp_path, CAP, fork=fork)
    with pytest.raises(ValueError, match="the line was closed for failures before"):
        x.close("failures")
    assert x.close("failures", amendment="Amendment 1")["last"] == 7
    assert Stopped(tmp_path / "other", "budget", fork={**fork, "run": str(tmp_path / "other/LK-03-20261230")}).close("budget")["last"] == 7


def test_a_close_without_a_generation_leaves_none_behind(tmp_path, monkeypatch):
    """The first one was finished, its supervisor was lost before the record, and then the hours were over. A claim that skips the link
    would find that generation. The close is broken off between two moves as well."""
    with _made(tmp_path) as w:
        def lost(run: Path, line: str, g: int, real: Any = w.child) -> None:
            real(run, line, g)
            raise vp_tiny.SupervisorLost

        w.child = lost
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        gc.collect()  # the traceback holds the supervisor's lock file open
        assert run_chain.own_generations(w.run) == ["A-10"]
        over = read(w.run / "start.json")["deadline"]
        monkeypatch.setattr(run_close, "time", SimpleNamespace(time_ns=lambda: over))
        permit, moved, real = _permit(w, "budget"), [], os.rename

        def rename(a: Any, b: Any) -> None:
            if "closed" in Path(b).parts:
                moved.append(b)
                if len(moved) == 2:
                    raise KeyboardInterrupt
            real(a, b)

        with patch.object(os, "rename", rename), pytest.raises(KeyboardInterrupt):
            _close(w, permit)
        assert _close(w, permit) == 0
        closed = read(w.run / "closed.json")
        assert (closed["last"], closed["dropped_whole"]) == (9, "A-10")
        assert (w.run / "closed/A/loop/gen_0010/phase.json").exists()
        assert run_chain.own_generations(w.run) == []
        run_close.may_skip(w.run)
        with pytest.raises(ValueError, match="made no generation and is closed: the line's permit names it as skipped"):
            _close(w, permit)


def test_a_close_that_was_broken_off_anywhere_goes_on_with_the_same_permit(tmp_path):
    with _made(tmp_path, says=[(MOVED + "died\n", 1)] * 2) as w:
        w.first = ("A", 11)
        assert [w.start(), w.resume()] == [EXIT_PAUSED, EXIT_STOPPED]
        permit = _permit(w, "failures")
        for name in ("closed.json", "end.json"):
            with patch.object(vn_control, "write", _cut_short), pytest.raises(KeyboardInterrupt):
                _close(w, permit)
            assert not (w.run / name).exists()  # what is half written has another name
            with patch.object(vn_control, "write", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
                _close(w, permit)
            if name == "closed.json":
                assert permit.with_suffix(".used").exists()
                with patch.object(run_control.Run, "finish", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
                    _close(w, permit)
        assert _close(w, permit) == 0
        assert w.recount()["generation"] == 10
        assert not list(w.run.glob("*.pending"))


def test_a_close_holds_the_link_and_takes_its_permit_once(tmp_path):
    with _made(tmp_path, says=[(MOVED + "died\n", 1)] * 2) as w:
        w.first = ("A", 11)  # generation 10 is sealed
        assert [w.start(), w.resume()] == [EXIT_PAUSED, EXIT_STOPPED]
        permit = _permit(w, "failures")
        with pytest.raises(ValueError, match="external start seal"):
            run_close.close(w.a, "0" * 64, permit, sha(permit), w.command.Run)
        with pytest.raises(ValueError, match="close permit digest"):
            run_close.close(w.a, sha(w.run / "start.json"), permit, "0" * 64, w.command.Run)
        with (w.run / "supervisor.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(ValueError, match="a supervisor holds the link"):
                _close(w, permit)
        with patch.object(run_close, "survivors", lambda run: [77]), pytest.raises(ValueError, match=re.escape("processes [77] name the link")):
            _close(w, permit)
        assert not (w.run / "closed.json").exists()
        assert not permit.with_suffix(".used").exists()
        with patch.object(run_control.Run, "finish", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
            _close(w, permit)
        with pytest.raises(ValueError, match="the permit is for another stop"):  # the stop lies aside now, and is still the one that counts
            _close(w, _permit(w, "failures"))
        stop = sha(w.run / "closed/stopped.json")
        with pytest.raises(ValueError, match="the link is closed by another permit"):
            _close(w, _permit(w, "failures", stopped_sha256=stop, revision="9" * 40))
        assert _close(w, permit) == 0
        with pytest.raises(ValueError, match="the link is sealed"):
            _close(w, permit)
        end = read(w.run / "end.json")
        assert ([r["generation"] for r in end["generations"]["A"]], end["closed"]["last"]) == ([10], 10)
        assert w.recount()["generation"] == 10
        (w.run / "A/loop/gen_0012").mkdir()
        with pytest.raises(ValueError, match="generation roster"):
            w.recount()


def test_a_close_clears_what_a_lost_supervisor_had_not_finished_writing(tmp_path):
    """B's line: the value drift reading of its last sealed generation is torn. A resume would make it again, and there is none any more."""
    from tests.test_run_table import Made

    table = rt.a_chain(n=4, base=rt.BASE_B, line="B")
    w: Any = Made(tmp_path, table, chain={"fork": {**FORK, "base": 9}, "links": [], "readings": []}, says=[(MOVED + "died\n", 1)] * 2)
    with w:
        w.first = ("B", 12)
        assert [w.start(), w.resume()] == [EXIT_PAUSED, EXIT_STOPPED]
        folder = w.run / "value_drift"
        whole = read(folder / "B-11.json")
        (folder / "B-11.json").rename(folder / "B-11.json.pending")
        assert _close(w, _permit(w, "failures")) == 0
        assert read(folder / "B-11.json") == whole
        assert "value_drift/B-11.json.pending" in read(w.run / "end.json")["closed"]["aside"]
        assert w.recount()["generation"] == 11


def test_the_first_claim_looks_for_the_nets_that_the_first_reading_plays(vp, tmp_path):
    run = tmp_path / vp.run.name
    shutil.copytree(vp.run, run)
    made = [r["generation"] for r in read(run / "end.json")["generations"]["A"]]
    home = {"run": str(run), "end_sha256": sha(run / "end.json"), "line": "A", "revision": vp_tiny.REVISION["sha"]}
    run_reading.nets_there(home, made)
    receipt = run / f"A/loop/gen_{made[1]:04d}/phase.json"
    whole = receipt.read_text()
    receipt.write_text(whole + "\n")  # the same words, and not the file that the end seal names
    with pytest.raises(ValueError, match=f"the fork's net A-{made[1]} is not as it was sealed"):
        run_reading.nets_there(home, made)
    receipt.write_text(whole)
    net = run / f"A/loop/gen_{made[0]:04d}/train/model_avg.pt"
    data = net.read_bytes()
    net.write_bytes(data[:-1] + b"?")
    with pytest.raises(ValueError, match=f"the fork's net A-{made[0]} is not as it was sealed"):
        run_reading.nets_there(home, made)
    net.unlink()
    with pytest.raises(ValueError, match=f"the fork's net A-{made[0]} is not there, and the first reading plays it"):
        run_reading.nets_there(home, made)


def test_only_the_first_claim_of_a_chain_with_readings_asks_for_them(line, monkeypatch):
    """Through the command: the four nets up to the fork, for the first link; none for a later one."""
    asked: list[list[int]] = []
    monkeypatch.setattr(run_reading, "nets_there", lambda home, generations: asked.append(generations))
    monkeypatch.setattr(run_chain, "may_claim", lambda *a: None)
    monkeypatch.setattr(Checks, "fits_the_card", lambda *a: None)
    monkeypatch.setattr(Checks, "say_hours", lambda *a: None)
    for w in line.walks[:2]:
        run_control.Command(Checks(line.table, 1)).only_a_claim({**w.a, "table": {}})
    assert asked == [[1, 2, 3, 4]]


def test_a_close_checks_every_generation_that_it_seals(tmp_path):
    """One that no longer passes its audit leaves the link without an end seal."""
    with _made(tmp_path, says=[(MOVED + "died\n", 1)] * 2) as w:
        w.first = ("A", 11)
        assert [w.start(), w.resume()] == [EXIT_PAUSED, EXIT_STOPPED]

        def fails(*_: Any) -> dict:
            raise ValueError("phase receipt")

        with patch.object(Checks, "check_generation", fails), pytest.raises(ValueError, match="phase receipt"):
            _close(w, _permit(w, "failures"))
        assert not (w.run / "end.json").exists()


@pytest.mark.parametrize(("reason", "cause"), [(CAP, "failures"), (REJECTED, "rejection")])
def test_a_link_without_a_generation_is_closed_for_the_same_causes_only(tmp_path, reason, cause):
    x = Stopped(tmp_path / "a", reason.replace("A-8", "A-7"))
    (x.run / "A/loop/gen_0008").rename(x.run / "A/loop/gen_0007")
    x.failed = {**x.failed, "generation": 7, "label": "A-7"}
    assert x.close(cause)["last"] == 6
    if cause == "rejection":
        with pytest.raises(ValueError, match="for a new pin only"):
            x.close(cause, revision=OLD_PIN)
    y = Stopped(tmp_path / "b", "I: VTP fork: identity differs from VSC: x")
    y.failed = {"kind": "identity", "label": "I"}
    with pytest.raises(ValueError, match="is refused: the link stopped with"):
        y.close(cause)
    z = Stopped(tmp_path / "c", "I: failure cap (2 for the job, 2 in the run)")
    z.failed = {"kind": "identity", "label": "I"}
    assert z.close("failures")["last"] == 6


def test_a_skipped_links_close_counts_for_the_amendment_too(tmp_path):
    x = Stopped(tmp_path, CAP)
    (tmp_path / "LL-01-20261230").mkdir()
    write(tmp_path / "LL-01-20261230/closed.json", {"cause": "failures"})
    with pytest.raises(ValueError, match="the line was closed for failures before"):
        x.close("failures")
    assert x.close("failures", amendment="Amendment 2")["last"] == 7


def test_a_generation_that_was_complete_without_a_record_is_named(tmp_path):
    x = Stopped(tmp_path, "budget")
    (x.run / "A/loop/gen_0008/phase.json").touch()
    assert x.close("budget")["dropped_whole"] == "A-8"


# ── Waiting, and the jobs that fail ────────────────────────────────────────


def _made(tmp: Path, **kw: Any) -> Any:
    from tests.test_run_table import Made

    return Made(tmp, rt.a_chain(n=4), chain=kw.pop("chain", {"fork": {**FORK, "base": 9}, "links": [], "readings": []}), **kw)


def _lines(text: str, word: str) -> list[str]:
    return [x for x in text.splitlines() if x.startswith(word)]


def test_a_job_that_never_begins_is_tried_three_times_and_then_ends_the_link(tmp_path, capsys):
    said = MOVED.replace("collect_first_move", "gate_passed") + "no CUDA-capable device\n"  # every child stamps that much
    with _made(tmp_path, says=[(said, 1)] * 9) as w:
        assert [w.start(), *(w.resume() for _ in range(3))] == [EXIT_PAUSED] * 3 + [EXIT_STOPPED]
        assert read(w.run / "stopped.json")["reason"] == "A-10: failure cap (1 for the job, 1 in the run)"
        with pytest.raises(ValueError, match="got further than its claim: it is closed first"):
            run_close.may_skip(w.run)
        assert _close(w, _permit(w, "failures")) == 0  # no end seal, for there is nothing to seal
        assert (read(w.run / "closed.json")["last"], (w.run / "end.json").exists()) == (9, False)
        run_close.may_skip(w.run)
        with pytest.raises(ValueError, match="finished run"):
            w.resume()
        with pytest.raises(ValueError, match="made no generation and is closed: the line's permit names it as skipped"):
            _close(w, _permit(w, "failures"))
    said = capsys.readouterr().out
    assert [x.rpartition(", ")[2] for x in _lines(said, "A-10 ended")] == [f"{n} of at most 3 times" for n in (1, 2, 3)]
    assert len(_lines(said, f"paused: {run_control.NOT_PLAYED};")) == 3


def test_a_resume_never_writes_an_attempt_that_no_reader_takes(tmp_path):
    with _made(tmp_path, says=[("", 1)]) as w:
        assert w.start() == EXIT_PAUSED
        real = vn_control.attempts(w.run)
        with patch.object(vn_control, "attempts", lambda run: real * 100), pytest.raises(ValueError, match="has used its 100 attempts"):
            w.resume()
        assert len(list((w.run / "attempts").iterdir())) == 1
        assert w.resume() == 0


@pytest.mark.parametrize("code", [1, -9])
def test_a_child_that_ended_before_its_gate_is_tried_three_times_too(tmp_path, code):
    """Killed for memory or by a failed import: no word of the gate, no directory. It ended the link for good, and no close could help."""
    with _made(tmp_path / "a", says=[("", code)] * 3) as w:
        assert [w.start(), w.resume(), w.resume(), w.resume()] == [EXIT_PAUSED] * 3 + [0]
        assert w.recount()["replays"] == 0
    with _made(tmp_path / "b", says=[("", code)] * 9) as w:
        assert [w.start(), *(w.resume() for _ in range(3))] == [EXIT_PAUSED] * 3 + [EXIT_STOPPED]
        assert read(w.run / "stopped.json")["reason"] == "A-10: failure cap (1 for the job, 1 in the run)"


def test_a_child_without_a_word_of_the_gate_that_left_something_ends_the_link(tmp_path):
    def child(run: Path, line: str, g: int) -> tuple[int, str]:
        (run / line / f"loop/gen_{g:04d}/collect").mkdir(parents=True)
        w.LOG = ""  # of this child only: the jobs before it were let in
        return 1, ""

    with _made(tmp_path) as w:
        w.child = child
        assert w.start() == EXIT_STOPPED
        assert "no fresh admission" in read(w.run / "stopped.json")["reason"]
        assert [x.name for x in sorted((w.run / "jobs").glob("A-10*.json"))] == ["A-10_a00_0.json"]


def test_a_child_that_left_something_and_never_played_has_it_moved_aside(tmp_path):
    """Admitted, a directory made, no move: tried again, and the resume's record must name what it moved."""
    def child(run: Path, line: str, g: int) -> tuple[int, str]:
        (run / line / f"loop/gen_{g:04d}/collect").mkdir(parents=True)
        return 1, "no CUDA-capable device\n"

    with _made(tmp_path) as w:
        real, w.child = w.child, child
        assert w.start() == EXIT_PAUSED
        w.child = real
        assert w.resume() == 0
        file = w.run / "attempts/01.json"
        (att := read(file))["aside"].remove("A/loop/gen_0010")
        file.chmod(0o644)
        file.write_text(json.dumps(att))
        with pytest.raises(ValueError, match="its output was not moved aside"):
            w.recount()


@pytest.mark.parametrize("first", [0, 2])
def test_a_job_that_fails_after_it_played_has_two_tries_as_before(tmp_path, first):
    """Whatever came before it: children that never began take none of its tries away and give it none more."""
    with _made(tmp_path, says=[("no device\n", 1)] * first + [(MOVED + "died\n", 1)] * 9) as w:
        assert [w.start(), *(w.resume() for _ in range(first + 1))] == [EXIT_PAUSED] * (first + 1) + [EXIT_STOPPED]
        assert read(w.run / "stopped.json")["reason"] == "A-10: failure cap (2 for the job, 2 in the run)"


def test_a_record_cannot_call_a_played_job_unplayed(tmp_path):
    with _made(tmp_path, says=[(MOVED + "died\n", 1)]) as w, patch.object(run_control, "played", lambda text: False):
        assert w.start() == EXIT_PAUSED
        run_control.played = lambda text: MOVED in text  # the resume reads the log again
        with pytest.raises(ValueError, match="a child that ended before its first move"):
            w.resume()


def test_false_resignations_carried_from_a_closed_link_stop_the_next_one(tmp_path):
    """Three wrong of 100 stop nothing alone. After 400 with 20 wrong they do."""
    links = [{"run": "/x", "claimed": 1, "base": 6, "n": 3, "closed": {"cause": "failures"}, "resignations": {"played_out": 400, "wrong": 20}}]
    for name, chain, code in (("alone", [], 0), ("after", links, EXIT_STOPPED)):
        with _made(tmp_path / name, chain={"fork": FORK, "links": chain, "readings": []}, wrong={10: 3}) as w:
            assert w.start() == code
            if code:
                assert "false resignation stop" in read(w.run / "stopped.json")["reason"]
                with pytest.raises(ValueError, match="a close for 'failures' is refused"):
                    _close(w, _permit(w, "failures"))


REFUSED = ("gpu_gate: rl_run_phase: REFUSED: a process holds the GPU device: pid 4711 (game)\ngpu_gate: rl_run_phase: refused to start GPU work now\n"
           "RUN_GATE_REFUSED\n")


class Clock:
    """Time that passes only while something sleeps."""

    def __init__(self) -> None:
        self.ns, self.slept, self.at = 10**18, [], {}

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        assert len(self.slept) < 1000, "it waits for ever"
        self.ns += round(s * NS)
        for when, do in list(self.at.items()):
            if self.ns >= when:
                del self.at[when]
                do()

    def __getattr__(self, name: str) -> Any:
        return (lambda: self.ns) if name in ("time_ns", "monotonic_ns") else getattr(time, name)


def _waiting(tmp: Path) -> tuple[Any, Clock]:
    clock, run = Clock(), object.__new__(run_control.Run)
    (tmp / "LL-01-20261231").mkdir()
    run.run, run.CHECKS, run.said_ns = tmp / "LL-01-20261231", Checks(rt.a_chain(), 1), 0
    run.si, run.att = {}, {}
    return run, clock


def test_a_job_waits_for_the_gpu_as_long_as_the_run_has_hours(tmp_path, capsys):
    """The base supervisor's loop with a gate that refuses for 14 hours: no pause, and a line every ten minutes with the process."""
    run, clock = _waiting(tmp_path)
    end, log = clock.ns + 14 * 3600 * NS, tmp_path / "log"
    log.write_text(REFUSED)
    refusals = 0
    first = clock.ns
    while clock.ns < end:
        refusals += 1
        run.waits("A-10", refusals, clock.ns - first, log)
        clock.sleep(20 if refusals <= vn_control.REFUSAL_FAST else 60)
    said = _lines(capsys.readouterr().out, "waiting for ")
    assert len(said) == 84
    assert said[0] == "waiting for 0 min: the GPU for A-10, refused 1 times. " + REFUSED.splitlines()[0]
    assert all("pid 4711 (game)" in x for x in said)
    assert run_control.Run.GATE_WAIT_S is None
    assert vn_control.Run.GATE_WAIT_S == vn_control.REFUSAL_WAIT_S == 1800  # every earlier run pauses as before


def test_a_refused_job_is_tried_again_beyond_the_half_hour(tmp_path, capsys):
    """Through the walk itself, with a clock that only sleeping and launches move: 50 refusals, and then the job plays."""
    clock, left = Clock(), [50]
    launch = vp_tiny.Walk.launch

    def refused(w: Any, si: dict, request: dict, log: Path, reserve: int, need: int) -> dict:
        clock.ns += NS
        if request["label"] != "A-10" or not left[0]:
            rec = launch(w, si, request, log, reserve, need)
            clock.ns += NS
            return {**rec, "end": rec["end"] + NS, "done": rec["done"] + NS}
        left[0] -= 1
        log.write_text(REFUSED)
        clock.ns += NS
        return {"request": request, "wall": clock.ns - NS, "begin": clock.ns - NS, "end": clock.ns, "done": clock.ns, "code": 8, "log": sha(log),
                "interrupted": None, "attempt": request["attempt"]}

    with contextlib.ExitStack() as held:
        for module in (rt, vp_tiny, vm_control, vn_control, run_control):
            held.enter_context(patch.object(module, "time", clock))
        held.enter_context(patch.object(vp_tiny.Walk, "launch", refused))
        w = held.enter_context(_made(tmp_path))
        assert w.start() == 0, read(w.run / "stopped.json")
        jobs = [j for j in read(w.run / "end.json")["jobs"] if j["name"].startswith("A-10_")]
        assert w.recount()["refusals"] == 50
    assert [j["code"] for j in jobs] == [8] * 50 + [0]
    assert sum(clock.slept) > 45 * 60 > vn_control.REFUSAL_WAIT_S
    assert len(_lines(capsys.readouterr().out, "waiting for ")) == 5


def test_the_lines_marker_holds_the_next_job_and_not_the_one_that_plays(tmp_path, capsys, monkeypatch):
    run, clock = _waiting(tmp_path)
    monkeypatch.setattr(run_control, "time", clock)
    monkeypatch.setattr(vn_control, "stop_reason", lambda si, att, reserve: None)
    run.hold("A-10", 1800)
    assert (clock.slept, capsys.readouterr().out) == ([], "")
    marker = tmp_path / "LL-HOLD"
    marker.touch()
    clock.at[clock.ns + 25 * 60 * NS] = marker.unlink
    run.hold("A-10", 1800)
    assert sum(clock.slept) == 25 * 60
    said = capsys.readouterr().out.splitlines()
    assert [x.partition(":")[0] for x in said] == ["waiting for 0 min", "waiting for 10 min", "waiting for 20 min", "LL-HOLD is gone"]
    assert marker not in vn_control.markers({"run": str(run.run), "bank": str(tmp_path / "bank"), "lines": ["A"], "stop_all": "/s", "pause": "/p"})


@pytest.mark.parametrize(("reason", "raised"), [("signal", vn_control.Interrupted), ("budget", vn_control.Stopped)])
def test_a_held_run_still_ends_on_a_stop(tmp_path, monkeypatch, reason, raised):
    run, clock = _waiting(tmp_path)
    monkeypatch.setattr(run_control, "time", clock)
    monkeypatch.setattr(vn_control, "stop_reason", lambda si, att, reserve: reason if len(clock.slept) == 3 else None)
    (tmp_path / "LL-HOLD").touch()
    with pytest.raises(raised, match=reason):
        run.hold("A-10", 1800)


def test_the_walk_asks_for_the_marker_before_every_launch_and_the_copy(tmp_path):
    asked: list[str] = []
    with _made(tmp_path) as w, patch.object(run_control.Run, "hold", lambda _self, label, _reserve: asked.append(label)):
        assert w.start() == 0
    assert asked == ["I", "the copy of the lineage", "A-10", "A-11", "A-12", "A-13"]


# ── The operator ───────────────────────────────────────────────────────────


def test_the_operator_writes_a_links_permit(line, vp, monkeypatch):
    """Without a decision when no reading is due; with everything else that the claim asks."""
    seen: list[dict] = []
    with rt.around(vp), rt.Walk(line.tmp / "again", line.table, line.walks[1].run, link=3) as w:
        a = read(w.permit)
        monkeypatch.setattr(vp_operator.vo_operator, "before_permit", lambda args, checks, control, more: seen.append(more) or {})
        monkeypatch.setattr(vp_operator.vo_operator, "report", lambda out: 0)
        monkeypatch.setattr(sys, "argv", ["operator", "--line-permit", str(w.line_permit), "before-permit", "--run", str(w.run), "--bank", a["bank"], "--gpu-python",
                                          "/py", "--vsc", a["vsc"], "--parent", a["parent"]["run"], "--end-sha256", a["parent"]["end_sha256"]])
        assert vp_operator.main() == 0
        assert seen == [{"line_permit": a["line_permit"], "parent": a["parent"]}]
