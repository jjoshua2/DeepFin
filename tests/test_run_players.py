"""A line that goes on under another table with more players (run_table.PLAYERS), on the CPU: a tiny LL-01 with one player and two links of
LO with two, by the real claim, supervisor, phase code and recount. How the network runs may change beside it: tests/test_run_goes_on.py."""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.simple_rl.common import seed_for
from scripts import run_chain, run_checks, run_table, vo_checks, vo_search
from scripts.runs.lo import table as lo_table
from scripts.tied_prepare import read
from tests import run_tiny as rt
from tests import vp_tiny
from tests.run_tiny import changed

LM_DIGEST = "370f67b51b5a649307ed27cc46b20f15549acf6bb729490c3afc4dcbaf766966"
FIRST = 4  # the first generation of LL-01; every link here makes one


def _more(table: dict, players: int, parent: str = "LL-01") -> dict:
    """``table`` going on as LO with so many players in all its links."""
    out = {**table, "name": "LO", "parent": {"kind": parent, "line": "A", "chosen_by": "continues"}, "run_change": {"collect_procs": players}}
    return changed(out, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), players)


@pytest.fixture(autouse=True)
def few(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)


@pytest.fixture(scope="module")
def line(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """A-4 in LL-01 with one player, A-5 in LO-01 and A-6 in LO-02 with two."""
    tmp = tmp_path_factory.mktemp("line").resolve()
    with patch.object(vp_tiny, "N", {"A": 1, "B": 1, "H": 1}), rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as vp, \
            patch.object(run_table, "N_MIN", 1), patch.object(vo_search, "SPREAD_MIN", 1e-4), patch.object(vo_search, "BEHIND_LEGACY_MIN", 0.0), \
            rt.around(vp):
        ll = rt.a_chain(vp.probe, n=1)
        known, runs, parent = {"LL": ll, "LO": _more(ll, 2)}, [], vp.run
        for name, link in (("LL", 1), ("LO", 1), ("LO", 2)):
            with rt.Walk(tmp, known[name], parent, link=link, known=known) as w:
                code = w.start()
                assert code == 0, [p.read_text() for p in w.run.glob("stopped.json")]
            runs.append(parent := w.run)
        yield SimpleNamespace(tmp=tmp, vp=vp, known=known, runs=runs)


def _collect(run: Path, g: int, name: str = "manifest") -> dict:
    return read(run / f"A/loop/gen_{g:04d}/collect/{name}.json")


def test_the_line_goes_on_with_more_players_and_nothing_else_changes(line):
    made = [_collect(run, g) for g, run in enumerate(line.runs, FIRST)]
    settings = [m["config"]["settings"] for m in made]
    assert [s.pop("collect_procs") for s in settings] == [1, 2, 2]
    assert settings[0] == settings[1] == settings[2]
    assert [len(_collect(run, g, "stats")["procs"]) for g, run in enumerate(line.runs, FIRST)] == [1, 2, 2]
    for before, after in pairwise(made):  # every opening once, whoever plays it
        assert after["opening_cursor_before"]["books"] == before["opening_cursor"]["books"]
    chains = [read(run / "start.json")["parent"]["chain"] for run in line.runs]
    assert [[Path(x["run"]).name[:5] for x in c["links"]] for c in chains] == [[], ["LL-01"], ["LL-01", "LO-01"]]


def test_the_claim_looks_at_the_seeds_that_the_new_players_will_draw(line, tmp_path, monkeypatch):
    """The number of players is part of a player's seed, and the link that changes it has not played with it before."""
    drawn = [{p["seed"] for p in _collect(run, g, "stats")["procs"]} for g, run in enumerate(line.runs, FIRST)]
    assert [len(x) for x in drawn] == [1, 2, 2]
    assert len(set().union(*drawn)) == 5
    w = _claims(line, line.known["LO"], 0, tmp_path)
    monkeypatch.setattr(vo_checks, "_seed", lambda *parts: seed_for(77, *parts))  # the tiny line's own base seed (vp_tiny.RECIPE)
    checks, asked, real = w.command.checks, (w.a["parent"], w.a["table"]), vo_checks._drawn_seeds
    assert checks.unused_draws(*asked)["A"]["seeds_planned"] == 2 + 2  # two players, the openings and the training
    for seed in drawn[1]:
        monkeypatch.setattr(vo_checks, "_drawn_seeds", lambda manifest, seed=seed: real(manifest) | {seed})
        with pytest.raises(ValueError, match="line A would reuse a seed of its lineage"):
            checks.unused_draws(*asked)


def _claims(line: SimpleNamespace, table: dict, at: int, tmp: Path) -> Any:
    with patch.object(vo_search, "SPREAD_MIN", 1e-4), patch.object(vo_search, "BEHIND_LEGACY_MIN", 0.0), rt.around(line.vp), \
            rt.Walk(tmp, table, line.runs[at], link=1, known=line.known) as w:
        return w


def test_a_table_must_say_how_many_players_made_its_base_line(line, tmp_path):
    ll = line.known["LL"]
    back = changed(changed(changed({**_more(ll, 1, "LO-02"), "name": "LQ"}, ("base_settings", "collect_procs"), 2),
                           ("lines", "A", "limits", "measured_at", "fork", "collect_procs"), 2), ("run_change",), {"collect_procs": 1})
    assert _claims(line, back, 2, tmp_path / "back").a["table"]
    six = {**ll, "name": "LQ", "parent": {"kind": "LO-02", "line": "A", "chosen_by": "continues"}}
    with pytest.raises(ValueError, match=re.escape("recorded {'collect_procs': '2 and not 1'}")):
        _claims(line, six, 2, tmp_path / "six")


def test_the_claim_asks_for_the_memory_that_the_collect_will_ask_for(line, tmp_path, monkeypatch):
    """That of players whose memory was measured, when they are the ones; beside a foreign job with room for that check's own reserve."""
    from chess_anti_engine.simple_rl import collect

    seen: list[Path] = []
    w = _claims(line, line.known["LO"], 0, tmp_path)
    checks, asked = w.command.checks, (w.a["parent"], w.a["table"])
    fit = checks.collect_needs_mib(*asked)["A"]
    charge = 2 * collect._COMPILED_PLAYER_MIB * collect._COMPILED_PLAYER_MARGIN
    assert charge < fit
    assert checks.shared_need_mib(*asked) == round(fit) + run_checks.SHARED_SPARE_MIB
    monkeypatch.setattr(run_checks, "card_mib", lambda: (charge + 1) / collect.VRAM_USABLE_FRACTION)
    with pytest.raises(ValueError, match="with 2 processes at 100 searches"):
        checks.fits_the_card(*asked)
    monkeypatch.setattr(collect, "compiled_players", lambda settings, net: seen.append(net) or settings.collect_procs == 2)
    checks.fits_the_card(*asked)
    assert seen == [line.runs[0] / f"A/loop/gen_{FIRST:04d}/train/model_avg.pt"]  # the net that plays the first generation
    assert seen[0].is_file()
    beside = checks.shared_need_mib(*asked)
    assert beside == round(charge) + run_checks.SHARED_SPARE_MEASURED_MIB
    card = 32607  # with only so much free, the players and the foreign job stay together under the part of the card that the collect may use
    assert (card - beside) + charge <= collect.VRAM_USABLE_FRACTION * card


def test_the_audit_asks_for_the_players_that_the_table_says(line):
    """It takes the number from the settings that the table gives, and compares the sealed collect with it (tied_phase_checks.Phase)."""
    with patch.object(run_table, "load", line.known.get), patch.object(run_table, "check_record", lambda *a: None), rt.around(line.vp):
        phases = [run_checks.of_run(run).phase(run, "A", g) for g, run in enumerate(line.runs, FIRST)]
        assert [p.PROCS for p in phases] == [1, 2, 2]
        phases[1].PROCS = 1
        with pytest.raises(ValueError, match="processes"):
            phases[1].collect_check()


def test_the_audit_knows_the_players_that_loaded_ahead(line):
    """All of them or none, each with the net that the generation before played, and only where the run's table asks for it."""
    with patch.object(run_table, "load", line.known.get), patch.object(run_table, "check_record", lambda *a: None), rt.around(line.vp):
        phase = run_checks.of_run(line.runs[1]).phase(line.runs[1], "A", FIRST + 1)
        net = read(phase.prev / "collect/manifest.json")["inputs"]["checkpoint"]["sha256"]
        assert net != read(phase.d / "collect/manifest.json")["inputs"]["checkpoint"]["sha256"]
        sealed, real = read(phase.d / "collect/stats.json"), run_checks.read
        assert phase.collect_check()

        def says(*nets: str, count: int | None = None) -> None:
            stats = {**sealed, "loaded_ahead": len(nets) if count is None else count,
                     "procs": [{**p, **({"loaded_ahead": {"net_sha256": nets[k]}} if k < len(nets) else {})} for k, p in enumerate(sealed["procs"])]}
            with patch.object(run_checks, "read", lambda p: stats if Path(p) == phase.d / "collect/stats.json" else real(p)):
                phase.collect_check()

        with pytest.raises(ValueError, match="2 players had loaded ahead"):
            says(net, net)
        phase.start = {**phase.start, "players_ahead": {}}
        says()
        says(net, net)
        for nets, count in (((net,), None), ((net, "0" * 64), None), ((net, net), 1), ((), 2)):
            with pytest.raises(ValueError, match="had loaded ahead"):
                says(*nets, count=count)


def test_a_base_line_that_did_not_run_as_its_own_table_says_is_refused(line):
    """The table before said the compiled forward, and its link recorded the loaded net: that is a fault, and no change of this table's."""
    said = run_table.Table({**line.known["LL"], "run_change": {"forward_form": "lean16_compiled"}})
    checks = run_checks.Checks(line.known["LO"], 1)
    bound = {"loop": str(line.runs[0] / "A/loop"), "base": FIRST}
    checks._base_as_claimed(bound, run_table.Table(line.known["LL"]))
    with pytest.raises(ValueError, match="forward_form: the base line recorded module, and not what its own table says"):
        checks._base_as_claimed(bound, said)


def test_only_a_chain_changes_the_number_of_players():
    """In a run with arms it is part of a deeper search's lever (run_table.LEVERS), and no table changes it to what it is."""
    with pytest.raises(ValueError, match=re.escape("nothing reads run_change.collect_procs")):
        run_table.Table(changed(rt.after_a(), ("run_change",), {"collect_procs": 2}))
    with pytest.raises(ValueError, match="a value that is the base line's own is no change"):
        run_table.Table(_more(rt.a_chain(), 1))
    with pytest.raises(ValueError, match=re.escape("run_change.collect_procs")):
        run_table.Table(_more(rt.a_chain(), 7))


def test_a_later_link_may_be_claimed_at_another_pin(line, tmp_path, monkeypatch):
    """By a new permit of the line, after a link that was sealed as planned. The chain keeps every link's own pin."""
    old, new = vp_tiny.REVISION["sha"], "e" * 40
    monkeypatch.setitem(vp_tiny.REVISION, "sha", new)
    with patch.object(vo_search, "SPREAD_MIN", 1e-4), patch.object(vo_search, "BEHIND_LEGACY_MIN", 0.0), rt.around(line.vp):
        with rt.Walk(tmp_path, line.known["LO"], line.runs[1], link=2, known=line.known) as w:
            assert (w.a["revision"], [x["revision"] for x in w.a["parent"]["chain"]["links"]]) == (new, [old, old])
        with pytest.raises(ValueError, match="the line's permit is for another table or another pin"), \
                rt.Walk(tmp_path / "old", line.known["LO"], line.runs[1], link=2, known=line.known, line_permit={"revision": old}):
            pass


# ── The registered table ───────────────────────────────────────────────────


def test_lo_is_lm_from_its_second_link_on():
    lm, lo = run_table.load("LM"), lo_table(6)
    assert run_table.Table(lm).digest == LM_DIGEST  # the one in LM's permit
    assert {k for k in lm if lm[k] != lo[k]} == {"name", "record", "parent", "chain"}
    assert (lo["parent"]["kind"], {**lo["chain"], "links": 13}) == ("LM-02", lm["chain"])
    n = lm["lines"]["A"]["generations"]
    assert 855 + n * lo["chain"]["links"] == 615 + n * lm["chain"]["links"] == 2175  # LM began after A-615, and LO after two links more
    run_chain.goes_on(run_checks.Checks(lm, 2), run_table.Table(lo))


def test_the_place_for_eight_players_is_the_only_other_table():
    """What the amendment changes, and nothing beside it. The claim reads it like any other table."""
    six, eight = lo_table(6), lo_table(8)
    assert run_table.load("LO") in (six, eight)
    assert {k for k in six if six[k] != eight[k]} == {"run_change", "lines"}
    assert eight["run_change"] == {**six["run_change"], "collect_procs": 8}
    assert changed(eight, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 6)["lines"] == six["lines"]
    t = run_table.Table(eight)
    assert (t.lines["A"].settings["collect_procs"], t.run_change["forward_form"]) == (8, "lean16_compiled")
    run_chain.goes_on(run_checks.Checks(run_table.load("LM"), 2), t)


def test_the_claim_reckons_with_players_that_load_beside_a_learn_step(line, tmp_path, monkeypatch):
    """What it finds goes into the start record. Players whose memory nobody has measured are refused, and so is a card on which both do not fit."""
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.utils import gpu_gate

    table = {**line.known["LO"], "block": {"generations": 2, "lanes": 1, "players_ahead": True}}
    with pytest.raises(ValueError, match="the memory of these players, or of this net's learn step beside them, was never measured"):
        _claims(line, table, 0, tmp_path / "other")
    monkeypatch.setattr(collect, "compiled_players", lambda *a: True)
    w, off = (_claims(line, {**table, "block": {**table["block"], "players_ahead": flag}}, 0, tmp_path / str(flag)) for flag in (True, False))
    both = 2 * 1064 + 5020
    assert w.a["players_ahead"] == {"held_mib": 2 * 1064, "free_mib": 1.5 * both, "usable_share": 0.83, "host_gib": 20 + 7 + 2 * 3}
    assert "players_ahead" not in off.a
    checks = w.command.checks
    assert [checks.registered(w.a), off.command.checks.registered(off.a)] == [True, True]
    assert not checks.registered({k: x for k, x in w.a.items() if k != "players_ahead"})
    assert not off.command.checks.registered({**off.a, "players_ahead": w.a["players_ahead"]})
    idle, asked = gpu_gate.memory_ceiling(Path.home())[0], (w.a["parent"], w.a["table"])
    monkeypatch.setattr(run_checks, "card_mib", lambda: (idle + 1.5 * both + 1) / 0.83)
    checks.fits_the_card(*asked)
    monkeypatch.setattr(run_checks, "card_mib", lambda: (idle + 1.5 * both - 1) / 0.83)
    off.command.checks.fits_the_card(*asked)
    with pytest.raises(ValueError, match=re.escape(f"block.players_ahead: up to {idle} MiB of the idle card, and 10722 for the players and the learn step")):
        checks.fits_the_card(*asked)
