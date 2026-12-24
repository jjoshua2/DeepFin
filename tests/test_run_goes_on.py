"""A line that goes on under another table, with its network run otherwise (run_table.FORWARD), on the CPU: a tiny LL-01, two links of LM
with the net that torch compiled, and LN-01 with the loaded net again, by the real claim, supervisor, phase code and recount."""

from __future__ import annotations

import gc
import json
import re
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import run_chain, run_checks, run_control, run_pack, run_table, vo_search
from scripts.tied_prepare import read, sha, write
from scripts.vlc_checks import INVALID
from scripts.vm_control import EXIT_PAUSED
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import changed
from tests.test_collect_compiled_forward import DESIGN

COMPILED = "lean16_compiled"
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


@contextmanager
def _around(vp: SimpleNamespace) -> Generator[None]:
    """``rt.around`` for the links. With every generation the tiny net calls its positions more alike, all of them draws: the visited
    moves differ by 0.019 in value (median) in its second generation and by 0.0014 in its seventh. The proof of the Q scale leaves out
    rows below 0.001, and on some processors only 4 of 180 were left, none of them far behind by the legacy rule. So it reads
    smaller differences here and asks for no such row. That the targets are the fixed scale's and not the legacy one's is proven as ever."""
    with patch.object(run_table, "N_MIN", 1), patch.object(vo_search, "SPREAD_MIN", 1e-4), patch.object(vo_search, "BEHIND_LEGACY_MIN", 0.0), \
            rt.around(vp):
        yield


@pytest.fixture(scope="module")
def line(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """A-4 in LL-01, A-5 in LM-01, after which a reading is due, A-6 in LM-02 and A-7 in LN-01. LM-01's first
    job fails after its collect, and the link is resumed."""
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
            again = (name, link) == ("LM", 1)
            with rt.Walk(tmp, known[name], parent, link=link, reading=reading, known=known, child=_fails_in_training_once if again else None) as w:
                if name != "LL":  # a first link looks for four nets of the fork, which made one here
                    w.command.only_a_claim(w.a)
                code = w.start()
                if again:
                    assert code == EXIT_PAUSED
                    gc.collect()  # the failure's traceback holds the first supervisor's lock file: here both live in one process
                    code = w.resume()
                assert code == 0, [p.read_text()[:2000] for p in (*w.run.glob(f"A/loop/gen_*/{INVALID}"), *w.run.glob("stopped.json"))]
                out.counts.append(w.recount())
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
    ("LN", 2, COMPILED, "the base line recorded lean16_compiled, and the table changes it to lean16_compiled"),
    ("LN", 2, None, "the base line recorded lean16_compiled, and the table changes it to None")])
def test_a_table_says_what_it_changes(line, tmp_path, name, at, form, why):
    """So a line never falls back to the loaded net, or stays with the compiled one, without a word."""
    table = {**line.known[name], "run_change": {} if form is None else {"forward_form": form}}
    with pytest.raises(ValueError, match=re.escape(f"forward_form: {why}")):
        _claim(line, table, line.runs[at], tmp=tmp_path)


def _may(line: SimpleNamespace, tmp: Path, *beside: str, skipped: tuple[str, ...] = (), days: int = 2, now: int = 0) -> None:
    """The claim of LM-02 from LM-01, or of LM-01 from LL-01 when LM-01 does not lie there, in a made-up folder."""
    links: list[dict[str, Any]] = [{**x, "run": str(tmp / Path(x["run"]).name)} for x in read(line.runs[2] / "start.json")["parent"]["chain"]["links"]]
    again = line.runs[1].name in beside and line.runs[1].name not in skipped
    chain = {"fork": {"base": 3}, "readings": [], "links": links if again else links[:1]}
    for x in beside:
        (tmp / x).mkdir(exist_ok=True)
    link = 1 + sum(x.startswith("LM-") for x in beside)
    file = tmp / "line.json"
    write(file, {"folder": str(tmp), "days": days, "skipped": list(skipped), "repinned": [], "goes_on_unread": []})
    with patch.object(run_table, "N_MIN", 1):
        run_chain.may_claim({"run": str(tmp / f"LM-{link:02d}-20261231"), "line_permit": {"file": str(file)}, "parent": {"chain": chain}, "revision": "d" * 40},
                            run_table.Table(line.known["LM"]), now or links[0]["claimed"])


def test_nothing_else_continues_the_link_that_lm_took_over(line, tmp_path):
    ll, lm = line.runs[0].name, line.runs[1].name
    for i, beside in enumerate([(ll,), (ll, lm)]):
        (tmp_path / str(i)).mkdir()
        _may(line, tmp_path / str(i), *beside)
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError, match=re.escape("LL has gone on by itself: ['LL-02-20261231']")):
        _may(line, tmp_path / "other", ll, "LL-02-20261231")


def test_a_line_stops_where_another_table_took_over_and_made_a_generation(line, tmp_path):
    """Without one the line may go on itself: that is the way back when the other's first link fails."""
    ll, lm, ln = line.runs[0].name, line.runs[1].name, tmp_path / "LN-01-20261231"
    ln.mkdir()
    write(ln / "start.json", {"lines": ["A"], "bases": {"A": 5}, "parent": {"run": str(tmp_path / lm)}})
    _may(line, tmp_path, ll, lm)
    (tmp_path / "line.json").unlink()
    (ln / "A/loop/gen_0006").mkdir(parents=True)
    (ln / "A/loop/gen_0006/phase.json").write_text("{}")
    with pytest.raises(ValueError, match=f"LN-01-20261231 has gone on from {lm} already"):
        _may(line, tmp_path, ll, lm)


def test_the_days_count_from_the_first_link_of_the_first_table(line, tmp_path):
    began = read(line.runs[0] / "start.json")["wall"]
    with pytest.raises(ValueError, match="the line's permit ended 2 days after the first link's claim"):
        _may(line, tmp_path, line.runs[0].name, now=began + 2 * run_chain.DAY_NS + 1)


def test_a_closed_and_skipped_first_link_still_binds_the_pin(line, tmp_path):
    """Its number is that of the link before it, which is another table's."""
    ll, lm = line.runs[0].name, line.runs[1].name
    (tmp_path / lm).mkdir()
    write(tmp_path / lm / "closed.json", {"cause": "failures", "revision": "f" * 40, "rejected": False})
    write(tmp_path / lm / "start.json", {"lines": ["A"], "bases": {"A": 4}, "wall": read(line.runs[1] / "start.json")["wall"], "revision": "d" * 40})
    with pytest.raises(ValueError, match=f"{lm} was closed for the pin"):
        _may(line, tmp_path, ll, lm, skipped=(lm,))


@pytest.mark.parametrize(("path", "value", "why"), [
    (("run_change",), {"resign_threshold": -0.8}, "a chain changes nothing but how the network runs"),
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
    assert p.runs() == line.runs[:3]
    assert p.next_link(line.runs[0]) == [line.runs[1]]  # so LL-01 may be thinned once LM-01 has its copy
    assert p.original(line.runs[2], 4) == (line.runs[0] / "A/loop/gen_0004", line.runs[0])
    assert json.dumps([x.name for x in p.runs()]) == json.dumps(sorted(x.name for x in p.runs()))
