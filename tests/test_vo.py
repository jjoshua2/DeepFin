"""CPU-only VO checks: the lines table and its optional line, VN as the parent without VK or VM on disk, lines that
fork at different generations (schedule, copies, opening cursor, seeds, window, recount), job time counted from VN's
fork, work lost without a job record, and the learning-rate line's proof. No GPU child and no supervisor process is
started and nothing is signalled; manifests are synthetic, the opening draws are the collect's own.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest

from scripts import rl_vn_phase, vk_checks, vm_control, vn_checks, vn_control, vo_checks, vo_control, vo_operator
from scripts.tied_phase_checks import _seed
from scripts.tied_prepare import files, sha, write
from tests import test_vm as vmt
from tests import test_vn as vnt

VN_REV, OWN_REV = "c" * 40, "d" * 40
LR, L_LR = 0.00025, 0.000125
# The registration, written out a second time: a changed table in scripts/vo_checks.py fails here.
# F's two values and its length are fixed shortly before the claim: tests/test_vo_record.py ties them to the record.
F_CHANGE = vo_checks.search_change(vo_checks.F_FLOOR, vo_checks.F_BATCH, vo_checks.F_TOPK)
# E and D (off): F's search with one rule below the root each, the network value's or a PUCT descent's.
RAW = {"interior_raw_value": True}
PUCT = {"full_tree": False, "c_puct": 1.75, "fpu_reduction": 0.33}
TABLE: dict[str, tuple] = {"M": ("M", 48, {}, {}), "F": ("M", vo_checks.F_N, {}, F_CHANGE["collect"]),
                           "L": ("M", 48, {"lr": L_LR}, {}), "H": ("H", 29, {}, {}),
                           "E": ("M", 48, {}, {**F_CHANGE["collect"], **RAW}),
                           "D": ("M", 48, {}, {**F_CHANGE["collect"], **PUCT})}
# The synthetic VN run: origin 1, M and T three generations, H two; so M ends at 4 and H at 3.
ORIGIN, VN_N, VN_N_H = 1, 3, 2
FORKS = {"M": 4, "L": 4, "H": 3}
AT = {**FORKS, "F": 4, "E": 4, "D": 4}
F_ROW = vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64))
E_ROW = vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64, interior_raw_value=True))
D_ROW = vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64, interior_puct=(1.75, 0.33)))
SMALL = {"M": vo_checks.row("M", 6), "L": vo_checks.row("M", 6, train={"lr": L_LR}), "H": vo_checks.row("H", 4)}
R_ROW = vo_checks.row("M", 6, **vo_checks.search_change(1e-8, 0, 8))  # a narrower root halving alone
CYCLE: dict[str, Any] = {"opening_sampling": "cycle", "book_mix": [0.95, 0.05], "seed": 2026120601, "target_q_rescale": True,
                         "q_spread_floor": 1e-8}
DATACLASSES = {"opening": {"opening_fen_list_path": "x"}, "game": {"max_plies": 512},
               "search": {"simulations": 100, "fast_simulations": 16, "gumbel_topk": 16, "gumbel_target_q_rescale": True,
                          "gumbel_q_spread_floor": 1e-8, "gumbel_target_batch": 0}}
OPTIMIZER: dict[str, Any] = {"base_lrs": [LR, LR], "param_group_lr": [LR, LR], "peak_lr": LR, "lr_floor": LR,
             "optimizer_class": "NAdam", "lr_schedule": {"class": "C", "T_0": 10**9, "eta_min": LR, "warmup_steps": 500},
             "param_group_table": [{"lr": LR, "params": 110}, {"lr": LR, "params": 161}]}
BOOKS = {1: 9000, 2: 500}  # short books: the synthetic lineage passes the end of each more than once
ON_REGISTERED = vo_checks.ON


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Free disk and memory are set here, never read from the host; the two tables are the small synthetic ones."""
    box = {"disk": 2**50, "mem_kib": 2**40}
    for module in (vn_control, vn_checks, vo_control):
        monkeypatch.setattr(module.shutil, "disk_usage", lambda p: vnt.Usage(0, 0, box["disk"]))
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: box["mem_kib"])
    monkeypatch.setattr(vn_checks, "N", VN_N)
    monkeypatch.setattr(vn_checks, "N_H", VN_N_H)
    monkeypatch.setattr(vo_checks, "TABLE", json.loads(json.dumps(SMALL)))
    return box


@pytest.fixture(autouse=True)
def l_off(monkeypatch):
    """These tests name the roster they need, so they hold whatever the pinned revision registers. M and H, VO's first
    registration, fork at different generations: the mechanism's harder case."""
    monkeypatch.setattr(vo_checks, "ON", ("M", "H"))


@pytest.fixture
def l_on(l_off, monkeypatch):
    del l_off  # after it, not instead of it
    monkeypatch.setattr(vo_checks, "ON", ("M", "L", "H"))


@pytest.fixture
def f_on(l_off, monkeypatch):
    """This run's roster, on the small table."""
    del l_off
    monkeypatch.setitem(vo_checks.TABLE, "F", json.loads(json.dumps(F_ROW)))
    monkeypatch.setattr(vo_checks, "ON", ("M", "F"))


@pytest.fixture(autouse=True)
def search_proof(monkeypatch):
    """The synthetic collects have no readable rows or evaluator counters: the proof is replaced by a record of its calls, and
    tests/test_vo_search.py runs it on real ones."""
    seen: list = []
    monkeypatch.setattr(vo_checks.vo_search, "scale_shown", lambda line, d, floor: seen.append((line, d, floor)) or {"floor": floor})
    monkeypatch.setattr(vo_checks.vo_search, "batch_shown",
                        lambda line, stats, fork, batch, floor: seen.append((line, stats, fork, batch, floor)) or {"batch": batch})
    monkeypatch.setattr(vo_checks.vo_search, "width_shown", lambda line, d, topk: seen.append((line, d, topk)) or {"topk": topk})
    rule = vo_checks.vo_search.interior_rule
    monkeypatch.setattr(vo_checks.vo_search, "interior_shown",
                        lambda line, stats, collect: seen.append((line, "interior", rule(collect))) or {"rule": rule(collect)})
    return seen


# ── The synthetic VN run ───────────────────────────────────────────────────


def put(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, data)


@functools.cache
def _openings_text() -> str:
    return "".join(json.dumps({"id": f"b{b}-{i}", "book": b, "line": f"fen {b} {i}"}) + "\n"
                   for b, n in BOOKS.items() for i in range(n))


_DRAWN: dict[int, tuple[list, dict, dict]] = {}


def _drawn(path: Path, g: int) -> tuple[list, dict, dict]:
    """The collect's own draw of generation ``g`` in an unbroken lineage from generation 1: its 3,840 openings and
    the cursor before and after. (The draw depends on the generation and the cursor only, not on the line.)"""
    from chess_anti_engine.simple_rl.collect import cycle_openings

    if g not in _DRAWN:
        before: Any = None if g == 1 else _drawn(path, g - 1)[2]
        picked, after, _ = cycle_openings(path, games=3840, book_mix=(0.95, 0.05), base_seed=CYCLE["seed"],
                                          generation=g, start=before)
        _DRAWN[g] = json.loads(json.dumps([picked, before, after]))
    return _DRAWN[g]


def _vn_ns(line: str, g: int) -> int:
    return {"M": 400, "T": 410, "H": 700}[line] * 10**9 + g


class Parent(NamedTuple):
    run: Path
    permit: dict
    bank: Path


def _vn_parent(tmp: Path) -> Parent:
    """A sealed VN run as VN's supervisor leaves one: M's and H's loops with every generation's manifests, seeds,
    opening cursors and seals, the job trace, and the panel decision file. The VK run it names does not exist."""
    tmp = tmp.resolve()
    run, bank = tmp / "VN-20261219", tmp / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    train = tmp / "train.jsonl"
    openings = {"path": str(train), "sha256": vmt._file(train, _openings_text())}
    table = vnt._table("M", False, ORIGIN)
    held: dict[str, dict] = {line: {"source": "M"} for line in table["lines"]}
    for line in ("M", "H"):
        loop = run / line / "loop"
        for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json"):
            vmt._file(loop / name, name + line)
        for g in range(1, ORIGIN + table["n"][line] + 1):
            _vn_generation(loop, line, g, openings)
        origin = loop / f"gen_{ORIGIN:04d}"
        held[line].update(collect_manifest=sha(origin / "collect/manifest.json"),
                          train_manifest=sha(origin / "train/manifest.json"))
    put(run / "start.json", {
        **table, "revision": VN_REV, "mult": 0.5, "weighting": "sqrt", "lr": dict.fromkeys(table["lines"], LR),
        "parent": {"kind": "VK", "run": str(tmp / "VK-20261218"), "winner": "M", "pair": False, "base": ORIGIN,
                   "end_sha256": "e" * 64, "decision": {"file": str(tmp / "VK-20261218-panel/decision.json"),
                                                        "sha256": "f" * 64}, "lines": held}})
    put(run / "prepared.json", {})
    start = sha(run / "start.json")
    generations: dict[str, list] = {line: [] for line in table["lines"]}
    for line in ("M", "H"):
        for g in range(ORIGIN + 1, ORIGIN + table["n"][line] + 1):
            gen = run / line / f"loop/gen_{g:04d}"
            put(gen / "phase.json", {"line": line, "generation": g, "start_sha": start,
                                       "collect_sha": sha(gen / "collect/manifest.json"),
                                       "train_sha": sha(gen / "train/manifest.json")})
            generations[line].append({"generation": g, "seal": sha(gen / "phase.json")})
    jobs = [{"name": f"{line}-{g}_a00_0", "code": 0, "ns": _vn_ns(line, g), "interrupted": None, "recovered": None}
            for line in table["lines"] for g in range(ORIGIN + 1, ORIGIN + table["n"][line] + 1)]
    put(run / "end.json", {"start": start, "prepared": sha(run / "prepared.json"), "stopped": {}, "jobs": jobs,
                             "generations": generations})
    (run / "jobs").mkdir()
    (run / "aside").mkdir()
    put(run / "attempts/00.json", {"k": 0, "wall": 1000, "mono": 1000, "boot": "a", "aside": []})
    decision = tmp / "VN-20261219-panel/decision.json"
    decision.parent.mkdir()
    decision.write_text(json.dumps({"next_main_line": "M", "clear_gains": [], "unread_arms": []}))
    return Parent(run, {"run": str(run), "end_sha256": sha(run / "end.json"),
                        "decision": {"file": str(decision), "sha256": sha(decision)}}, bank)


def _vn_generation(loop: Path, line: str, g: int, openings: dict) -> None:
    vmt._generation(loop, g, VN_REV if g > ORIGIN else "a" * 40, 0.25, openings)
    gen = loop / f"gen_{g:04d}"
    deep = line == "H" and g > ORIGIN
    shape = vnt.DEEP if deep else vnt.SHALLOW
    dataclasses = json.loads(json.dumps(DATACLASSES))
    if deep:
        dataclasses["search"].update(simulations=200, fast_simulations=32)
    stats = {"rows": 68000, "rows_by_search_budget": {str(shape["sims"]): 68000}}
    _, before, after = _drawn(Path(openings["path"]), g)
    (gen / "collect/stats.json").write_text(json.dumps(stats))
    vnt._rewrite(gen / "collect/manifest.json", lambda c: (
        c["config"].update(settings={**vnt.COLLECT, **shape, **CYCLE}, dataclasses=dataclasses),
        c.update(stats=stats, collect_procs=shape["collect_procs"], opening_cursor_before=before, opening_cursor=after,
                 seeds={"base": 2026120601, "openings": _seed("openings", g), "collect": None, "collect_procs": [
                     _seed("collect", g, "proc", i, "of", shape["collect_procs"]) for i in range(shape["collect_procs"])]})))
    vnt._rewrite(gen / "train/manifest.json", lambda t: (
        t["config"].update(settings={**vmt._train_settings(0.25), "trunk_grad_probe": True},
                           realised={"optimizer": OPTIMIZER}),
        t.update(summary=vnt._summary({}, g, base=ORIGIN), seeds={"base": 2026120601, "train": _seed("train", g)})))


def _reseal(p: Parent, line: str, g: int, edit, stage: str = "train") -> dict:
    """Edit one generation's manifest of the parent and reseal the run around it, as a parent that was sealed so."""
    gen = p.run / line / f"loop/gen_{g:04d}"
    vnt._rewrite(gen / stage / "manifest.json", edit)
    if g > ORIGIN:
        vnt._rewrite(gen / "phase.json", lambda ph: ph.update({f"{stage}_sha": sha(gen / stage / "manifest.json")}))
    return _reseal_end(p, lambda end: [r.update(seal=sha(p.run / line / f"loop/gen_{r['generation']:04d}/phase.json"))
                                       for r in end["generations"][line]])


def _reseal_end(p: Parent, edit) -> dict:
    vnt._rewrite(p.run / "end.json", edit)
    return dict(p.permit, end_sha256=sha(p.run / "end.json"))


def _stored(_run, _bank, decision, _end_sha) -> dict:
    """In place of the recount: the stored decision (the recount itself has its own test)."""
    return json.loads(Path(decision).read_text())


def _boundary(p: Parent, permit: dict | None = None) -> dict:
    return vo_checks.parent_boundary(permit or p.permit, p.bank, vo_checks.roster(), _stored)


@contextlib.contextmanager
def _replaced(tmp: Path, ran: list | None = None):
    """The source pin, the VSC seal, the recount and the settings classes replaced (each has its own test). ``ran``
    receives the name and first argument of the source pin's and the settings classes' calls."""
    vsc = tmp.resolve() / "VSC"
    vsc.mkdir(exist_ok=True)
    (vsc / "end.json").write_text("{}")
    ran = [] if ran is None else ran
    with patch.object(vn_control.tc, "source", lambda a: ran.append(("source", a))), \
            patch.object(vn_control, "VSC_NAME", "VSC"), \
            patch.object(vn_control, "VSC_END", sha(vsc / "end.json")), \
            patch.object(vo_control, "recount_decision", _stored), \
            patch.object(vo_checks, "settings_round_trip", lambda parent, table: ran.append(("settings", parent))):
        yield vsc


def _authorized(tmp: Path, p: Parent, edit=lambda a: None, ran: list | None = None) -> dict:
    """The supervisor's own authorization of a permit naming ``p``, after ``edit``."""
    tmp = tmp.resolve()
    with _replaced(tmp, ran) as vsc:
        a = {"run": str(tmp / "VO-20261220"), "bank": str(p.bank), "revision": OWN_REV, "native": {},
             "gpu_python": "/py", "vsc": str(vsc), "parent": p.permit}
        edit(a)
        path = tmp / "permit.json"
        path.write_text(json.dumps(a))
        return vo_control.authorization(path, sha(path))


def _vo_run(tmp: Path, p: Parent) -> Path:
    a = _authorized(tmp, p)
    run = Path(a["run"])
    run.mkdir()
    put(run / "start.json", vn_control.start(a, 10, 0, 0, "b"))
    return run


# ── The registration ───────────────────────────────────────────────────────


def _registered_table(monkeypatch, on: tuple[str, ...]) -> dict:
    """The module's own table, as imported (the fixture above replaced it with the small one), with the rows ``on``."""
    monkeypatch.setattr(vo_checks, "TABLE", json.loads(json.dumps(REGISTERED)))
    monkeypatch.setattr(vo_checks, "ON", on)
    return vo_checks.roster()


REGISTERED = json.loads(json.dumps(vo_checks.TABLE))  # read at import, before any test changes it


def test_the_registered_table():
    assert {k: (v["source"], v["n"], v["train"], v["collect"]) for k, v in REGISTERED.items()} == TABLE
    f = F_CHANGE["recorded"].get("search", {})
    assert {k: v["recorded"] for k, v in REGISTERED.items() if v["recorded"]} == {
        "F": F_CHANGE["recorded"], "E": {"search": {**f, "gumbel_interior_raw_value": True}},
        "D": {"search": {**f, "gumbel_full_tree": False, "gumbel_c_puct": 1.75, "gumbel_fpu_reduction": 0.33}}}
    assert list(REGISTERED) == ["M", "F", "L", "H", "E", "D"] == list(vo_checks.LINES)
    assert ON_REGISTERED == ("M", "F")  # the owner declined L; H waits for a search without the scale fault
    assert (vo_checks.CONTROL, vo_checks.RUN_PREFIX) == ("M", "VO")
    assert vo_checks.admissible(REGISTERED)
    assert type(vo_checks.SMOKE_WAIVED) is bool


@pytest.mark.parametrize(("on", "lines"), [
    (("M", "F"), ["M", "F"]), (("F", "M"), ["M", "F"]), (("M", "L", "H"), ["M", "L", "H"]),
    (("H", "F", "L", "M"), ["M", "F", "L", "H"]), (("D", "M", "E"), ["M", "E", "D"]), (("M", "F", "Q"), None),
    (("M", "M"), None)])
def test_the_lines_that_are_on_run_in_the_tables_order(monkeypatch, on, lines):
    if lines is None:
        with pytest.raises(ValueError, match="no row"):
            _registered_table(monkeypatch, on)
    else:
        assert list(_registered_table(monkeypatch, on)) == lines


@pytest.mark.parametrize(("floor", "batch", "topk", "fields"), [
    (2.0, 64, 16, {"q_spread_floor": 2.0, "gumbel_target_batch": 64}), (2.0, 0, 16, {"q_spread_floor": 2.0}),
    (1e-8, 1, 16, {"gumbel_target_batch": 1}), (1e-8, 0, 16, {}),
    (2.0, 64, 8, {"q_spread_floor": 2.0, "gumbel_target_batch": 64, "topk": 8}), (1e-8, 0, 8, {"topk": 8})])
def test_a_value_of_f_that_is_ms_own_is_no_change(monkeypatch, floor, batch, topk, fields):
    """The coordinator may set any of F's values to M's before launch: it then shows in neither record, and an F that
    would be M unchanged cannot be registered."""
    changed = vo_checks.search_change(floor, batch, topk)
    assert changed["collect"] == fields
    assert changed["recorded"] == ({"search": {f"gumbel_{k.removeprefix('gumbel_')}": v for k, v in fields.items()}} if fields
                                   else {})
    table = _registered_table(monkeypatch, ("M", "F"))
    table["F"] = vo_checks.row("M", 48, **changed)
    assert vo_checks.admissible(table) is bool(fields)
    vo_checks.expected_dataclasses(table["F"], DATACLASSES)  # every recorded change differs from the parent's value


def test_a_rule_below_the_root_is_one_more_change_of_fs_search(monkeypatch):
    """E and D change F's search below the root. Their recorded fields are absent from a boundary that had the rule
    off (the collect leaves them out), so the expected dataclasses add them there; a recorded field at its off value
    is no change, and any other field the boundary does not record is still refused."""
    raw = vo_checks.search_change(2.0, 64, interior_raw_value=True)
    puct = vo_checks.search_change(1e-8, 0, interior_puct=(1.75, 0.33))
    assert raw == {"collect": {"q_spread_floor": 2.0, "gumbel_target_batch": 64, **RAW}, "recorded": {"search": {
        "gumbel_q_spread_floor": 2.0, "gumbel_target_batch": 64, "gumbel_interior_raw_value": True}}}
    assert puct == {"collect": PUCT, "recorded": {"search": {
        "gumbel_full_tree": False, "gumbel_c_puct": 1.75, "gumbel_fpu_reduction": 0.33}}}
    fields = {"gumbel_interior_raw_value", "gumbel_full_tree", "gumbel_c_puct", "gumbel_fpu_reduction"}
    assert fields == vo_checks.INTERIOR_FIELDS
    assert not vo_checks.INTERIOR_FIELDS & set(DATACLASSES["search"])
    for change in (raw, puct):
        line = vo_checks.row("M", 48, **change)
        assert vo_checks.expected_dataclasses(line, DATACLASSES)["search"] == {
            **DATACLASSES["search"], **change["recorded"]["search"]}
        table = _registered_table(monkeypatch, ("M", "F"))
        table["F"] = line
        assert vo_checks.admissible(table)
    # a PUCT descent at the default constants is a change: the collect records all three, the constants at 2.5 and 1.2
    defaults = vo_checks.search_change(1e-8, 0, interior_puct=(2.5, 1.2))
    assert vo_checks.expected_dataclasses(vo_checks.row("M", 48, **defaults), DATACLASSES)["search"] == {
        **DATACLASSES["search"], "gumbel_full_tree": False, "gumbel_c_puct": 2.5, "gumbel_fpu_reduction": 1.2}
    table = _registered_table(monkeypatch, ("M", "F"))
    table["F"] = vo_checks.row("M", 48, **defaults)
    assert vo_checks.admissible(table)
    for recorded in ({"search": {"gumbel_interior_raw_value": False}}, {"search": {"gumbel_full_tree": True}},
                     {"search": {"gumbel_c_puct": 2.5}}, {"search": {"gumbel_cpuct_base": 19652.0}},
                     {"search": {"gumbel_c_puct": 1.75}}, {"search": {"gumbel_fpu_reduction": 0.33}},  # no PUCT descent
                     {"search": {"gumbel_full_tree": True, "gumbel_c_puct": 1.75, "gumbel_fpu_reduction": 0.33}},
                     {"game": {"gumbel_full_tree": False}},
                     {"search": {"gumbel_root_full_width": True}}):  # added since, but not a field of this rule
        with pytest.raises(ValueError, match="recorded"):
            vo_checks.expected_dataclasses({**D_ROW, "recorded": recorded}, DATACLASSES)


@pytest.mark.parametrize("edit", [
    lambda t: t["L"]["train"].update(w_wdl=0.1),               # a train change nothing here proves
    lambda t: t["L"]["train"].update(w_short_value=0.25),
    lambda t: t["L"]["train"].update(lr=0.00125),              # a decimal slip: the learn step's settings accept it
    lambda t: t["L"]["train"].update(lr=-L_LR),
    lambda t: t["L"]["train"].update(lr="0.000125"),
    lambda t: t["M"]["train"].update(lr=L_LR),                 # the control changed
    lambda t: t["M"].update(source="H"),
    lambda t: t["H"].update(source="T"),                       # a VN line whose lever this module does not carry
    lambda t: t["H"].update(n=49),                             # more generations than rounds
    lambda t: t["H"].update(n=3),                              # fewer than the panel reads
    lambda t: t["H"]["collect"].update(target_q_rescale=False),  # a collect change that shows nowhere
    lambda t: t["H"]["recorded"].update(search={"simulations": 1}),
    lambda t: t.update(LL=dict(t["L"])),
    lambda t: t["F"]["collect"].update(q_spread_floor=0.1),    # too close to M's rule for the live proof
    lambda t: t["F"]["collect"].update(q_spread_floor=3.0),
    lambda t: t["F"]["collect"].update(q_spread_floor=2),
    lambda t: t["F"]["collect"].update(gumbel_target_batch=512),  # its calls per ply are too close to M's
    lambda t: t["F"]["collect"].update(gumbel_target_batch=0),
    lambda t: t["F"]["collect"].update(topk=9),                # a width the visited root children cannot tell from M's
    lambda t: t["F"]["collect"].update(topk=16),
    lambda t: t["F"]["collect"].update(topk=1),
    lambda t: t["F"]["collect"].update(topk=8.0),
    # a collect change that shows in the record but that no proof here can see acted
    lambda t: (t["F"]["collect"].update(target_q_rescale=False),
               t["F"]["recorded"]["search"].update(gumbel_target_q_rescale=False)),
    lambda t: t["F"].update(collect={}, recorded={}),          # a second M
    lambda t: t["E"]["collect"].update(PUCT),                  # both rules below the root: the collect refuses them
    lambda t: t["E"]["collect"].update(interior_raw_value=False),  # off is no change
    lambda t: t["D"]["collect"].pop("fpu_reduction"),          # a PUCT descent is all three settings
    lambda t: t["D"]["collect"].update(c_puct=0.0),
    lambda t: t["D"]["collect"].update(full_tree=True),
    lambda t: t.pop("M"),
])
def test_a_table_the_module_cannot_audit_is_refused(monkeypatch, edit):
    table = _registered_table(monkeypatch, vo_checks.LINES)
    assert vo_checks.admissible(table)
    edit(table)
    assert not vo_checks.admissible(table)


# ── Schedule ───────────────────────────────────────────────────────────────

REAL_BASES = {"M": 399, "F": 399, "L": 399, "H": 388}


def test_the_registered_schedule_alternates_m_and_f(monkeypatch):
    table = _registered_table(monkeypatch, ON_REGISTERED)
    jobs = vo_checks.schedule(table, {"M": 399, "F": 399})
    assert jobs[:4] == [("M", 400), ("F", 400), ("M", 401), ("F", 401)]
    if vo_checks.F_N == 48:
        assert jobs == [(line, g) for g in range(400, 448) for line in ("M", "F")]


@pytest.mark.parametrize("on", [False, True])
def test_the_schedule_runs_each_line_from_its_own_fork(monkeypatch, on):
    table = _registered_table(monkeypatch, ("M", "L", "H") if on else ("M", "H"))
    bases = {k: REAL_BASES[k] for k in table}
    jobs = vo_checks.schedule(table, bases)
    by_line = {x: [g for line, g in jobs if line == x] for x in table}
    assert by_line["M"] == list(range(400, 448))
    assert by_line["H"] == list(range(389, 418))
    if on:
        assert by_line["L"] == by_line["M"]
    assert len(jobs) == len(set(jobs)) == (125 if on else 77)
    # every round: M, then L, then at most one H; H's k-th after the round in which M completed its share
    done = {"M": 0, "L": 0, "H": 0}
    for line, _ in jobs:
        done[line] += 1
        if line == "H":
            assert done["M"] == -(-done["H"] * 48 // 29)  # ceil
        if on:
            assert 0 <= done["M"] - done["L"] <= 1
    assert jobs[-1] == ("H", 417)
    assert jobs[:3] == ([("M", 400), ("L", 400), ("M", 401)] if on else [("M", 400), ("M", 401), ("H", 389)])
    si = json.loads(json.dumps({"table": table, "bases": bases, "lines": list(table)}, sort_keys=True))  # as on disk
    plan = vo_control.plan_of(si)
    assert plan[0] == {"label": "I", "kind": "identity"}
    assert [j["label"] for j in plan[1:]] == [f"{line}-{g}" for line, g in jobs]
    assert vo_control.Run.planned(si) == plan


def test_the_schedule_refuses_forks_of_other_lines(monkeypatch):
    table = _registered_table(monkeypatch, ("M", "H"))
    with pytest.raises(ValueError, match="lines table"):
        vo_checks.schedule(table, REAL_BASES)


def test_a_second_optional_line_fits_the_table_the_schedule_and_the_audit(tmp_path, monkeypatch):
    """A narrower-width line, not registered here: a row with a collect change is scheduled, forked from M's boundary,
    and its collect must record the change in its settings and its dataclasses."""
    monkeypatch.setitem(vo_checks.TABLE, "R", R_ROW)
    monkeypatch.setattr(vo_checks, "ON", ("M", "H", "R"))
    table = vo_checks.roster()
    assert list(table) == ["M", "H", "R"]
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    jobs = vo_checks.schedule(table, json.loads((run / "start.json").read_text())["bases"])
    assert jobs[:3] == [("M", 5), ("R", 5), ("M", 6)]
    vo_checks.prepare(run)
    r, m = vo_checks.VoPhase(run, "R", 5), vo_checks.VoPhase(run, "M", 5)
    assert ("topk" in m.collect, r.collect["topk"]) == (False, 8)  # the synthetic parent leaves topk at the default
    assert {k: v for k, v in r.collect.items() if k != "topk"} == m.collect
    assert r.dataclasses["search"] == {**m.dataclasses["search"], "gumbel_topk": 8}
    assert (r.train, r.optimizer, r.continued) == (m.train, m.optimizer, m.continued)
    # a recorded change that is already the parent's, or names a field the parent does not record, changes nothing
    for recorded in ({"search": {"gumbel_topk": 16}}, {"search": {"topk": 8}}):
        with pytest.raises(ValueError, match="recorded search"):
            vo_checks.expected_dataclasses({**R_ROW, "recorded": recorded}, DATACLASSES)


# ── The parent: VN, with nothing of VK or VM on disk ───────────────────────


@pytest.mark.usefixtures("l_on")
def test_the_parent_gives_each_line_its_own_last_generation(tmp_path):
    p = _vn_parent(tmp_path)
    out = _boundary(p)
    assert (out["kind"], out["main_line"], out["origin"], out["revision"]) == ("VN", "M", ORIGIN, VN_REV)
    assert {k: (v["source"], v["base"]) for k, v in out["lines"].items()} == {"M": ("M", 4), "L": ("M", 4), "H": ("H", 3)}
    for v in out["lines"].values():
        gen = p.run / v["source"] / f"loop/gen_{v['base']:04d}"
        assert v["loop"] == str(p.run / v["source"] / "loop")
        assert (v["raw"], v["seal"]) == (sha(gen / "train/model.pt"), sha(gen / "phase.json"))
        assert v["history_ns"] == [[g, _vn_ns(v["source"], g)] for g in range(ORIGIN + 1, v["base"] + 1)]
        assert (v["history_lost_ns"], v["history_unrecorded"], v["vk_source"]) == ([], [], "M")
    # named from VN's own start record; neither directory exists
    assert out["grandparent"] == {"kind": "VK", "run": "VK-20261218", "end_sha256": "e" * 64, "decision_sha256": "f" * 64}
    assert not list(tmp_path.glob("VK-*"))
    assert json.loads(json.dumps(out)) == out  # a resume compares it with the start record read back from JSON


def test_parent_refusals(tmp_path):
    p = _vn_parent(tmp_path)
    _boundary(p)
    for permit, message in (
            (dict(p.permit, end_sha256="0" * 64), "end seal"), ({**p.permit, "line": "M"}, "parent fields"),
            (dict(p.permit, decision={**p.permit["decision"], "sha256": "0" * 64}), "decision digest"),
            (dict(p.permit, decision=None), "decision fields")):
        with pytest.raises(ValueError, match=message):
            _boundary(p, permit)
    other = p.run.with_name("VK-20261219")  # a VK-kind run is not a parent of this run
    p.run.rename(other)
    with pytest.raises(ValueError, match="VN-kind"):
        _boundary(p, dict(p.permit, run=str(other)))
    other.rename(p.run)
    (p.run / "stopped.json").write_text("{}")
    with pytest.raises(ValueError, match="stopped parent"):
        _boundary(p)
    (p.run / "stopped.json").unlink()
    with patch.object(vn_checks, "N_H", 1), pytest.raises(ValueError, match="not VN as registered"):
        _boundary(p)
    decision = Path(p.permit["decision"]["file"])
    decision.write_text(json.dumps({"next_main_line": "H", "unread_arms": []}))
    with pytest.raises(ValueError, match="does not keep M"):
        _boundary(p, dict(p.permit, decision={"file": str(decision), "sha256": sha(decision)}))


@pytest.mark.parametrize(("line", "g", "stage", "edit", "message"), [
    ("H", 3, "train", lambda t: t["git"].update(sha=OWN_REV), "parent producer"),
    ("H", 2, "collect", lambda c: c["git"].update(sha=OWN_REV), "parent producer"),
    ("H", 3, "collect", lambda c: c["config"]["settings"].update(sims=100), "registered settings"),
    ("H", 3, "collect", lambda c: c["config"]["settings"].update(collect_procs=6), "registered settings"),
    ("M", 4, "collect", lambda c: c["config"]["settings"].update(sims=200), "registered settings"),
    ("M", 4, "train", lambda t: t["config"]["settings"].update(w_short_value=0.25), "registered settings"),
    ("M", 4, "train", lambda t: t["config"]["settings"].pop("trunk_grad_probe"), "registered settings"),
    ("M", 4, "train", lambda t: t["config"]["settings"].update(lr=L_LR), "parent recipe"),
    ("M", 4, "train", lambda t: t.update(summary=vnt._summary(vnt.SHORT, 4, base=ORIGIN)), "not live at the boundary"),
    ("H", 3, "collect", lambda c: c.update(collect_procs=6), "not live at the boundary"),
    ("H", 3, "collect", lambda c: c["stats"].update(rows=1), "parent collect statistics"),
    ("H", 3, "collect", lambda c: c.update(opening_cursor_before=_DRAWN[2][1]), "opening cursor of gen_0003"),
    ("M", 3, "collect", lambda c: c.update(opening_cursor=_DRAWN[2][2]), "opening cursor of gen_0004"),
    ("M", 1, "collect", lambda c: c.update(opening_cursor={}), "parent origin of M"),
    ("H", 1, "train", lambda t: t.update(note="edited"), "parent origin of H"),
])
def test_a_parent_line_that_is_not_what_vn_registered_is_refused(tmp_path, line, g, stage, edit, message):
    p = _vn_parent(tmp_path)
    permit = _reseal(p, line, g, edit, stage)
    with pytest.raises(ValueError, match=message):
        _boundary(p, permit)


def test_every_generation_of_the_parents_line_is_bound_to_the_end_seal(tmp_path):
    p = _vn_parent(tmp_path)
    vnt._rewrite(p.run / "H/loop/gen_0002/phase.json", lambda ph: ph.update(note="edited"))  # not the boundary
    with pytest.raises(ValueError, match="parent seal of gen_0002"):
        _boundary(p)
    q = _vn_parent(tmp_path / "b")
    vnt._rewrite(q.run / "M/loop/gen_0003/train/manifest.json", lambda t: t.update(note="edited"))
    with pytest.raises(ValueError, match="parent seal of gen_0003"):
        _boundary(q)
    (q.run / "prepared.json").write_text('{"x": 1}')
    with pytest.raises(ValueError, match="parent start seal"):
        _boundary(q)


def test_a_parent_with_a_stopped_line_or_an_unknown_job_time_is_refused(tmp_path):
    p = _vn_parent(tmp_path)
    with pytest.raises(ValueError, match="parent line H"):
        _boundary(p, _reseal_end(p, lambda e: e.update(stopped={"H": 3})))
    _reseal_end(p, lambda e: e.update(stopped={}))
    recovered = {"code": None, "ns": None, "recovered": "launch log mtime only; start unknown"}
    with pytest.raises(ValueError, match="parent job times of H"):
        _boundary(p, _reseal_end(p, lambda e: [j.update(recovered) for j in e["jobs"] if j["name"] == "H-2_a00_0"]))
    with pytest.raises(ValueError, match="parent job times of H"):
        _boundary(p, _reseal_end(p, lambda e: e.update(jobs=[j for j in e["jobs"] if j["name"] != "H-2_a00_0"])))


def test_the_decision_is_recounted_by_vns_own_panel(tmp_path, monkeypatch):
    from scripts import vn_panel

    p = _vn_parent(tmp_path)
    decision = Path(p.permit["decision"]["file"])
    stored = {"next_main_line": "M", "unread_arms": [], "pilot": {"100": {"chosen": "e2350"}, "256": {"chosen": "n768"}}}
    decision.write_text(json.dumps(stored))
    seen: dict[str, Any] = {"answer": stored}

    def decide(*args):
        seen["args"] = args
        return seen["answer"]

    monkeypatch.setattr(vn_panel, "decide", decide)
    assert vo_checks.recount_decision(p.run, p.bank, decision, "e" * 64) == stored
    assert seen["args"] == (p.run, p.bank, decision.parent, {"100": "e2350", "256": "n768"}, "e" * 64)
    seen["answer"] = {**stored, "next_main_line": "H"}
    with pytest.raises(ValueError, match="does not recount"):
        vo_checks.recount_decision(p.run, p.bank, decision, "e" * 64)
    assert vo_control.recount_decision is vo_checks.recount_decision

    def refused(*_args):
        raise ValueError("decision does not recount")

    with pytest.raises(ValueError, match="does not recount"):
        vo_checks.parent_boundary(dict(p.permit, decision={"file": str(decision), "sha256": sha(decision)}), p.bank,
                                  vo_checks.roster(), refused)


@pytest.mark.parametrize(("line", "g", "name"), [("M", 4, "model"), ("H", 3, "model_avg"), ("H", 3, "weight_average_state")])
def test_a_changed_net_of_a_boundary_is_refused(tmp_path, line, g, name):
    p = _vn_parent(tmp_path)
    net = p.run / line / f"loop/gen_{g:04d}/train/{name}.pt"
    net.write_bytes(net.read_bytes() + b"x")
    with pytest.raises(ValueError, match=f"parent {name}"):
        _boundary(p)


# ── Openings and seeds: nothing a line already drew is drawn again ─────────


def _places(before: dict | None, after: dict) -> dict[str, set[tuple[int, int]]]:
    """Per book, the (pass, position) places drawn between two cursors."""
    out = {}
    for b, n in ((str(k), v) for k, v in BOOKS.items()):
        lo = 0 if before is None else (before["books"][b]["pass"] - 1) * n + before["books"][b]["pos"]
        hi = (after["books"][b]["pass"] - 1) * n + after["books"][b]["pos"]
        out[b] = {divmod(x, n) for x in range(lo, hi)}
    return out


def test_each_lines_draws_follow_its_own_lineage_and_never_repeat_a_place(tmp_path):
    """Every generation of both lines, VN's and this run's, through the collect's own ``draw_openings`` on the
    run's own directories: the places drawn are disjoint, contiguous, and H's continue H's cursor, not M's."""
    from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings

    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    si = json.loads((run / "start.json").read_text())
    for line in si["lines"]:
        loop, b = run / line / "loop", FORKS[line]
        seen: dict[str, set] = {str(k): set() for k in BOOKS}
        ids: dict[tuple, set] = {}
        for g in range(1, b + si["n"][line] + 1):
            if g <= b:
                c = json.loads((loop / f"gen_{g:04d}/collect/manifest.json").read_text())
                before, after, drawn = c["opening_cursor_before"], c["opening_cursor"], _DRAWN[g][0]
            else:
                phase = vo_checks.VoPhase(run, line, g)
                drawn, before, after, _ = draw_openings(phase.d / "collect", g, Path(si["train_jsonl"]),
                                                        CollectSettings(**phase.collect))
                assert before is not None
                assert after is not None
                _next_generation(phase, before, after)
            places = _places(before, after)
            assert sum(map(len, places.values())) == len(drawn) == 3840
            for book, new in places.items():
                assert not seen[book] & new, f"{line}-{g} draws a place of its lineage again"
                seen[book] |= new
            # within one pass of a book an opening comes once, whichever generation drew it
            count = {str(k): 0 for k in BOOKS}
            first = {k: min(v) for k, v in places.items() if v}
            for o in drawn:
                k = str(o["book"])
                n_pass = (first[k][0] * BOOKS[o["book"]] + first[k][1] + count[k]) // BOOKS[o["book"]]
                count[k] += 1
                held = ids.setdefault((k, n_pass), set())
                assert o["id"] not in held, f"{line}-{g} plays {o['id']} twice in pass {n_pass} of book {k}"
                held.add(o["id"])
        assert all(v == {divmod(x, BOOKS[int(book)]) for x in range(len(v))} for book, v in seen.items())  # no gap
        assert max(p_ for p_, _ in seen["1"]) >= 2  # the test's lineage does cross passes


def _next_generation(phase, before: dict, after: dict) -> None:
    """A stand-in for a sealed generation of this run: what the next generation's phase and draw read of it."""
    g, b = phase.g, phase.start["base"]
    procs = phase.collect["collect_procs"]
    put(phase.d / "collect/manifest.json", {
        "generation": g, "stage": "collect", "git": {"sha": OWN_REV, "dirty": False}, "opening_cursor_before": before,
        "opening_cursor": after, "config": {"settings": phase.collect},
        "seeds": {"openings": _seed("openings", g), "collect_procs": [_seed("collect", g, "proc", i, "of", procs)
                                                                       for i in range(procs)]}})
    tr = phase.d / "train"
    outs = {k: {"path": str(tr / f), "sha256": vmt._file(tr / f, f"{k}{g}{phase.line}{b}")}
            for k, f in (("model", "model.pt"), ("model_avg", "model_avg.pt"),
                         ("weight_average_state", "weight_average_state.pt"))}
    put(tr / "manifest.json", {"generation": g, "stage": "train", "git": {"sha": OWN_REV, "dirty": False},
                                 "outputs": outs, "config": {"arch": vmt.ARCH, "settings": phase.train}})


@pytest.mark.usefixtures("l_on")
def test_the_claim_checks_the_draws_of_every_line_before_the_permit_is_used(tmp_path):
    p = _vn_parent(tmp_path)
    parent, table = _boundary(p), vo_checks.roster()
    out = vo_checks.unused_draws(parent, table)
    for line, v in out.items():
        b = FORKS[line]
        assert v["after_generation"] == b
        assert v["openings_from"] == {k: [x["pass"], x["pos"]] for k, x in _DRAWN[b][2]["books"].items()}
        procs = 4 if line == "H" else 6
        assert v["seeds_planned"] == table[line]["n"] * (procs + 2)
    assert out["M"] == out["L"]  # one boundary, one draw: their first collects are the same job
    assert out["M"]["openings_from"] != out["H"]["openings_from"]


def test_the_claim_refuses_a_line_that_would_draw_again(tmp_path):
    p = _vn_parent(tmp_path)
    table = vo_checks.roster()
    parent = _boundary(p)
    # H forked one generation early: H-3's openings and seeds would be played a second time
    early = json.loads(json.dumps(parent))
    early["lines"]["H"]["base"] = 2
    with pytest.raises(ValueError, match="line H does not fork its lineage's last generation"):
        vo_checks.unused_draws(early, table)
    # a boundary whose cursor was set back (an authenticated parent cannot have one: its chain is checked)
    at = p.run / "H/loop/gen_0003/collect/manifest.json"
    vnt._rewrite(at, lambda c: c.update(opening_cursor=_DRAWN[2][1]))
    with pytest.raises(ValueError, match="line H does not start at its lineage's furthest opening"):
        vo_checks.unused_draws(parent, table)
    vnt._rewrite(at, lambda c: c.update(opening_cursor=_DRAWN[3][2]))
    vo_checks.unused_draws(parent, table)
    # a lineage that already played a seed of H-5 (four processes)
    vnt._rewrite(p.run / "H/loop/gen_0002/collect/manifest.json",
                 lambda c: c["seeds"]["collect_procs"].append(_seed("collect", 5, "proc", 3, "of", 4)))
    with pytest.raises(ValueError, match="line H would reuse a seed"):
        vo_checks.unused_draws(parent, table)


def test_the_registered_generations_use_no_seed_of_their_lineage():
    """The real numbers: six processes to 375 and on M, four on H from 376. H's generations 389 to 399 carry numbers
    that M already used, with M's process count; the seeds still differ, because the count is part of the seed."""
    def seeds(generations, procs) -> set[int]:
        return {_seed("collect", g, "proc", i, "of", procs) for g in generations for i in range(procs)}

    def steps(generations) -> set[int]:
        return {_seed(name, g) for g in generations for name in ("openings", "train")}

    m_before, m_now = range(1, 400), range(400, 448)
    h_before, h_now = range(376, 389), range(389, 418)
    common = range(1, 376)
    assert not (seeds(m_before, 6) | steps(m_before)) & (seeds(m_now, 6) | steps(m_now))
    assert not (seeds(common, 6) | seeds(h_before, 4) | steps(common) | steps(h_before)) & (seeds(h_now, 4) | steps(h_now))
    assert not seeds(h_now, 4) & seeds(range(1, 448), 6)


def _sealed(phase, drawn, seeded: int | None = None) -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings, realised_eval_max_batch

    procs, (full, _) = phase.PROCS, phase.SEARCHES
    vnt._sealed_collect(phase, procs, full, 0, drawn, seeded)
    vnt._rewrite(phase.d / "collect/manifest.json", lambda c: c["git"].update(sha=OWN_REV))
    _capacity(phase, realised_eval_max_batch(CollectSettings(**phase.collect)))  # what the collector would realise


def _capacity(phase, rows: int) -> None:
    """The evaluator batch capacity a sealed collect records, in its stats and in its manifest's copy of them."""
    def put(stats: dict) -> None:
        for record in (stats, *stats["procs"]):
            record["eval_max_batch_realised"] = rows

    vnt._rewrite(phase.d / "collect/stats.json", put)
    vnt._rewrite(phase.d / "collect/manifest.json", lambda c: put(c["stats"]))


@pytest.mark.parametrize("line", ["M", "H"])
def test_the_generation_audit_accepts_only_the_lines_own_next_draw(tmp_path, line):
    """The audit the child and the supervisor run, with the collect's own draw: the first generation after the fork
    must have played the openings after the line's own cursor, with its own generation's seeds."""
    b = FORKS[line]
    for name, drawn_of, seeded, message in (
            ("own", b + 1, None, None),
            ("again", b, None, "unexpected opening_cursor_before"),            # the fork generation's draw again
            ("other", {"M": 4, "H": 5}[line], None, "unexpected opening_cursor_before"),  # the other line's next draw
            ("seeds", b + 1, b, "unexpected collect_procs"),                   # the fork generation's seeds again
    ):
        p = _vn_parent(tmp_path / name)
        run = _vo_run(tmp_path / name, p)
        vo_checks.prepare(run)
        phase = vo_checks.VoPhase(run, line, b + 1)
        _sealed(phase, _drawn(tmp_path / name / "train.jsonl", drawn_of), seeded)
        if message is None:
            games = phase.collect_check()
            full, fast = (200, 32) if line == "H" else (100, 16)
            assert games["sims"] == 3840 * full + 3 * 3840 * fast
            assert phase.collected["collect_procs"] == (4 if line == "H" else 6)
        else:
            with pytest.raises(ValueError, match=message):
                phase.collect_check()


# ── The forks ──────────────────────────────────────────────────────────────


@pytest.mark.usefixtures("l_on")
def test_prepare_copies_each_line_up_to_its_own_fork(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    receipt = vo_checks.prepare(run)
    assert receipt["bases"] == FORKS
    assert "base" not in receipt
    inodes = []
    for line, b in FORKS.items():
        src, loop = p.run / SMALL[line]["source"] / "loop", run / line / "loop"
        assert {q.name for q in loop.glob("gen_*")} == {f"gen_{g:04d}" for g in range(b + 1)}
        for rel in (f"gen_{b:04d}/train/model.pt", f"gen_{b:04d}/collect/shards/shard_0.npz",
                    f"gen_{b:04d}/train/weight_average_state.pt", f"openings_seen/through_gen_{b:04d}.npy",
                    f"dup_sketch/through_gen_{b:04d}.npz", "probe.npz"):
            assert sha(loop / rel) == sha(src / rel)
            inodes += [os.stat(loop / rel).st_ino, os.stat(src / rel).st_ino]
        assert not (loop / f"gen_{b:04d}/phase.json").exists()  # VN's seal stays in VN
        vn_checks.check_carried_diagnostics(run, line)
    assert len(set(inodes)) == 6 * 5  # three private copies of two sources
    si = json.loads((run / "start.json").read_text())
    for line in FORKS:
        assert sum(q.stat().st_size for q in files(run / line)) == si["lineage_bytes"][line]
    assert vo_checks.verify_prepared(run) == vo_checks.verify_prepared(run, quick=True) == receipt
    target = run / "H/loop/gen_0003/train/model.pt"
    target.write_text("edited")
    with pytest.raises(ValueError, match="changed input"):
        vo_checks.verify_prepared(run)


@pytest.mark.usefixtures("l_on")
def test_a_start_record_off_the_table_is_refused(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    si = json.loads((run / "start.json").read_text())
    assert vo_checks.registered(si)
    for key, value in (("bases", {**FORKS, "H": 4}), ("n", {**si["n"], "H": 5}), ("lr", {**si["lr"], "L": LR}),
                       ("source", {**si["source"], "H": "M"}), ("lines", ["M", "H"]), ("origin", 2),
                       ("table", {k: v for k, v in si["table"].items() if k != "L"})):
        assert not vo_checks.registered({**si, key: value}), key
    with patch.object(vo_checks, "ON", ("M", "H")):  # another revision's table
        assert not vo_checks.registered(si)
        with pytest.raises(ValueError, match="start record"):
            vo_checks.prepare(run)




@pytest.mark.usefixtures("f_on")
def test_every_generation_is_held_to_the_proof_of_its_own_search(tmp_path, monkeypatch, search_proof):
    """The audit both the child and the supervisor run asks the sealed collect for the line's registered scale and batch,
    against the line's fork, keeps the numbers in the generation's row, and is refused when the proof is."""
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line, floor, batch in (("M", 1e-8, 0), ("F", 2.0, 64)):
        at_fork = json.loads((run / line / "loop/gen_0004/collect/stats.json").read_text())
        phase = vo_checks.VoPhase(run, line, 5)
        assert (phase.collect["q_spread_floor"], phase.collect.get("gumbel_target_batch", 0)) == (floor, batch)
        assert ("gumbel_target_batch" in phase.collect) is (line == "F")  # M's settings are VN's, key for key
        _sealed(phase, _drawn(tmp_path / "train.jsonl", 5))
        search_proof.clear()
        assert phase.collect_check()["sims"] == 3840 * 100 + 3 * 3840 * 16
        (_, d, asked), (_, stats, fork, asked_batch, beside) = search_proof
        assert (d, asked, asked_batch, beside) == (phase.d / "collect", floor, batch, floor)
        assert (stats["wall_seconds"], fork) == (250.0, at_fork)
        assert stats != at_fork
        assert phase.collected["search"] == {"scale": {"floor": floor}, "batch": {"batch": batch}}
        for name in ("scale_shown", "batch_shown"):
            with monkeypatch.context() as m:
                m.setattr(vo_checks.vo_search, name, lambda *a, n=name: (_ for _ in ()).throw(ValueError(f"not {n}")))
                with pytest.raises(ValueError, match=f"not {name}"):
                    phase.collect_check()


@pytest.mark.usefixtures("f_on")
def test_the_width_is_proven_only_in_a_run_that_changes_it(tmp_path, monkeypatch, search_proof):
    """F at topk 8: every line's generation (M's too) must show its own width from the stored roots, and the batch
    capacity the audit asks for is the line's own (the synthetic lines collect 32 games a process)."""
    monkeypatch.setitem(vo_checks.TABLE, "F", vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64, 8)))
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line, topk, capacity in (("M", 16, 1024), ("F", 8, 512)):
        phase = vo_checks.VoPhase(run, line, 5)
        assert (phase.collect.get("topk", 16), phase.dataclasses["search"]["gumbel_topk"]) == (topk, topk)
        _sealed(phase, _drawn(tmp_path / "train.jsonl", 5))
        search_proof.clear()
        phase.collect_check()
        assert search_proof[-1] == (line, phase.d / "collect", topk)
        assert phase.collected["search"]["width"] == {"topk": topk}
        assert capacity == phase.EVAL_MAX_BATCH
        _capacity(phase, 4096)  # the old fixed capacity: a collect that did not ask for its own
        with pytest.raises(ValueError, match="unexpected eval_max_batch_realised"):
            phase.collect_check()
        _capacity(phase, capacity)
        with monkeypatch.context() as m:
            m.setattr(vo_checks.vo_search, "width_shown", lambda *a: (_ for _ in ()).throw(ValueError("not the width")))
            with pytest.raises(ValueError, match="not the width"):
                phase.collect_check()


@pytest.mark.usefixtures("f_on")
def test_the_capacity_is_4096_at_topk_16_and_2048_at_8_for_the_real_collect_shape(tmp_path, monkeypatch):
    """An anchor beside the formula: at VN's 128 boards a search call and no eval_max_batch, the audit asks for 4096 rows
    at topk 16 and 2048 at topk 8. The constants are written here, not computed by the function the audit calls."""
    monkeypatch.setitem(vo_checks.TABLE, "F", vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64, 8)))
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line, rows, other in (("M", 4096, 2048), ("F", 2048, 4096)):
        phase = vo_checks.VoPhase(run, line, 5)
        phase.collect = {**phase.collect, "concurrency": 128}  # VN's collect; the synthetic parent leaves the default 32
        assert phase.collect.get("eval_max_batch") is None
        _sealed(phase, _drawn(tmp_path / "train.jsonl", 5))
        _capacity(phase, rows)
        phase.collect_check()
        assert rows == phase.EVAL_MAX_BATCH
        _capacity(phase, other)
        with pytest.raises(ValueError, match="unexpected eval_max_batch_realised"):
            phase.collect_check()


@pytest.mark.usefixtures("f_on")
def test_the_rule_below_the_root_is_proven_only_in_a_run_that_changes_it(tmp_path, monkeypatch, search_proof):
    """E and D on: every line's generation (M's and F's too) must show its own rule below the root in the search's
    counts, and E's and D's collects record their rule in the settings and the dataclasses."""
    monkeypatch.setitem(vo_checks.TABLE, "E", E_ROW)
    monkeypatch.setitem(vo_checks.TABLE, "D", D_ROW)
    monkeypatch.setattr(vo_checks, "ON", ("M", "F", "E", "D"))
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    m = vo_checks.VoPhase(run, "M", 5)
    for line, change, rule in (("M", {}, None), ("F", {}, None), ("E", RAW, "raw_value_selections"),
                               ("D", PUCT, "puct_selections")):
        phase = vo_checks.VoPhase(run, line, 5)
        assert phase.interior_told
        fixed = {} if line == "M" else F_ROW["collect"]
        assert phase.collect == {**m.collect, **fixed, **change}   # a rule's settings are recorded only where it is on
        fields = {vo_checks.GUMBEL_FIELD[k]: v for k, v in {**fixed, **change}.items()}
        assert phase.dataclasses["search"] == {**m.dataclasses["search"], **fields}
        _sealed(phase, _drawn(tmp_path / "train.jsonl", 5))
        search_proof.clear()
        phase.collect_check()
        assert search_proof[-1] == (line, "interior", rule)
        assert phase.collected["search"]["interior"] == {"rule": rule}
        with monkeypatch.context() as mp:
            mp.setattr(vo_checks.vo_search, "interior_shown", lambda *a: (_ for _ in ()).throw(ValueError("not the rule")))
            with pytest.raises(ValueError, match="not the rule"):
                phase.collect_check()


# ── One generation: the window, the settings, the learning rate ────────────


@pytest.mark.usefixtures("l_on")
def test_each_phase_continues_its_own_line_at_its_own_rate(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    inherited = {**vmt._train_settings(0.25), "trunk_grad_probe": True}
    for line, b in FORKS.items():
        phase = vo_checks.VoPhase(run, line, b + 1)
        lr = L_LR if line == "L" else LR
        assert (phase.prev.name, phase.d.name, phase.base.name) == (f"gen_{b:04d}", f"gen_{b + 1:04d}", f"gen_{b:04d}")
        assert phase.loop == run / line / "loop"
        assert phase.start["base"] == b
        assert (phase.lr, phase.train) == (lr, {**inherited, "lr": lr})
        assert phase.parents["model"] == sha(p.run / SMALL[line]["source"] / f"loop/gen_{b:04d}/train/model.pt")
        procs, searches = phase.PROCS, phase.SEARCHES
        assert (procs, searches) == ((4, (200, 32)) if line == "H" else (6, (100, 16)))
        assert phase.optimizer["param_group_lr"] == [lr, lr]
        assert phase.optimizer["lr_schedule"]["eta_min"] == lr
        changed = {"checkpoint": LR, "requested": L_LR}
        assert phase.continued == ({"reapplied": True, "differed": {"peak_lr": changed, "lr_floor": changed},
                                    "group_differed": []} if line == "L" else
                                   {"reapplied": False, "differed": {}, "group_differed": []})
        for g in (b, b + SMALL[line]["n"] + 1):
            with pytest.raises(ValueError, match="outside registered generation range"):
                vo_checks.VoPhase(run, line, g)
        # past the fork: this run's pin, this line's settings, and nothing re-applied a second time
        own = phase.train
        for rev, settings, message in ((VN_REV, own, "unexpected git"), (OWN_REV, {**own, "lr": 0.0005}, "unexpected settings"),
                                       *([(OWN_REV, inherited, "unexpected settings")] if line == "L" else [])):
            vnt._own_generation(run, line, b + 1, rev, settings)
            with pytest.raises(ValueError, match=message):
                vo_checks.VoPhase(run, line, b + 2)
        vnt._own_generation(run, line, b + 1, OWN_REV, own)
        second = vo_checks.VoPhase(run, line, b + 2)
        assert second.continued == {"reapplied": False, "differed": {}, "group_differed": []}
        assert second.optimizer == phase.optimizer


def test_a_phase_refuses_a_changed_boundary_or_one_with_a_lever(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for stage, line in (("collect", "M"), ("train", "H")):
        at = run / line / f"loop/gen_{FORKS[line]:04d}/{stage}/manifest.json"
        vnt._rewrite(at, lambda m: m.update(note="edited"))
        with pytest.raises(ValueError, match="fork boundary seal"):
            vo_checks.VoPhase(run, line, FORKS[line] + 1)
    # a lever recorded at the boundary, with every digest around it agreeing
    vnt._rewrite(at, lambda t: t["config"]["settings"].update(policy_surprise_mix=0.5))
    vnt._rewrite(run / "start.json", lambda si: si["parent"]["lines"]["H"].update(train_manifest=sha(at)))
    with patch.object(vo_checks, "recipe", lambda *a: None), pytest.raises(ValueError, match="line levers"):
        vo_checks.VoPhase(run, "H", 4)


def test_the_supervisors_recheck_includes_the_parent_check(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    ran = []
    with patch.object(vo_checks.VoPhase, "check_parent", lambda self: ran.append(("parent", self.prev.name))), \
            patch.object(vo_checks.VoPhase, "collect_check", lambda self: ran.append("collect") or {}), \
            patch.object(vo_checks.VoPhase, "train_check", lambda self, games: ran.append("train") or {"games": 1}), \
            patch.object(vo_checks.VoPhase, "receipt", lambda self, _gate: {"sealed": self.g}):
        put(run / "H/loop/gen_0004/phase.json", {"sealed": 4})
        assert vo_checks.check_generation(run, "H", 4) == {"games": 1}
        assert ran == [("parent", "gen_0003"), "collect", "train"]
        vnt._rewrite(run / "H/loop/gen_0004/phase.json", lambda r: r.update(sealed=5))
        with pytest.raises(ValueError, match="phase receipt"):
            vo_checks.check_generation(run, "H", 4)


def _rates(lr: float, reapplied: bool, old: float = LR) -> tuple[dict, dict, dict]:
    """(train manifest, summary, value-head record) as the learn step reads them off an optimizer at ``lr``."""
    opt = {**OPTIMIZER, "base_lrs": [lr, lr], "param_group_lr": [lr, lr], "peak_lr": lr, "lr_floor": lr,
           "lr_schedule": {**OPTIMIZER["lr_schedule"], "eta_min": lr},
           "param_group_table": [{**g, "lr": lr} for g in OPTIMIZER["param_group_table"]]}
    changed = {"checkpoint": old, "requested": lr}
    check = {"reapplied": reapplied, "differed": {"peak_lr": changed, "lr_floor": changed} if reapplied else {},
             "group_differed": [], "group_resolution": None}
    return ({"config": {"realised": {"optimizer": opt}}},
            {"realised_lr_param_groups": [lr, lr], "optimizer_continue_check": check},
            {"final_effective_lr": [lr / 2, lr / 2], "peak_effective_lr": [lr / 2, lr / 2]})


@pytest.mark.usefixtures("l_on")
def test_the_halved_rate_is_proven_from_the_optimizers_own_record(tmp_path):
    """L's first generation must show the rate re-applied once and both trainer groups and the value head at it; the
    next must show it carried. Every way of accepting the setting and training at another rate is refused."""
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    phase = vo_checks.VoPhase(run, "L", 5)
    # the optimizer's own numbers after set_peak_lr's rescaling differ from the request in the last digit at most
    rescaled = LR * (L_LR / LR)
    phase.check_rates(*_rates(rescaled, True), 0.5)
    assert phase.rates == {"trunk": [rescaled] * 2, "value_head": [L_LR / 2] * 2, "reapplied": True}
    good = _rates(L_LR, True)
    floor = {**good[0]["config"]["realised"]["optimizer"], "lr_floor": LR}
    for bad in (
            _rates(LR, False),                                                            # the old rate kept
            _rates(L_LR, False),                                                          # no record of the change
            (good[0], {**good[1], "realised_lr_param_groups": [LR, LR]}, good[2]),        # the groups at the old rate
            (good[0], {**good[1], "realised_lr_param_groups": [L_LR, LR]}, good[2]),      # one of them
            ({"config": {"realised": {"optimizer": floor}}}, *good[1:]),                  # the schedule's floor
            (*good[:2], {k: [LR / 2] * 2 for k in good[2]}),                              # the value head's old rate
            (*good[:2], {k: [L_LR] * 2 for k in good[2]}),                                # ... its multiplier gone
            _rates(L_LR, True, old=0.0005)):                                              # halved from another rate
        with pytest.raises(ValueError, match="unexpected"):
            phase.check_rates(*bad, 0.5)
    vnt._own_generation(run, "L", 5, OWN_REV, phase.train)
    second = vo_checks.VoPhase(run, "L", 6)
    second.check_rates(*_rates(L_LR, False), 0.5)
    with pytest.raises(ValueError, match="unexpected reapplied"):
        second.check_rates(*_rates(L_LR, True), 0.5)  # re-applied every generation: the carried rate was not L's
    with pytest.raises(ValueError, match="unexpected"):
        second.check_rates(*_rates(L_LR / 2, False), 0.5)  # halved again
    # the other lines accept the parent's rate alone
    for line in ("M", "H"):
        own = vo_checks.VoPhase(run, line, FORKS[line] + 1)
        own.check_rates(*_rates(LR, False), 0.5)
        with pytest.raises(ValueError, match="unexpected"):
            own.check_rates(*_rates(L_LR, True), 0.5)


@pytest.mark.usefixtures("l_on")
def test_the_generation_check_rejects_vns_target_line_and_reports_the_rates(tmp_path):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line, b in FORKS.items():
        phase = vo_checks.VoPhase(run, line, b + 1)
        good = {**vnt._weighting(b + 1), **vnt._summary({}, b + 1, base=b)}
        phase.check_train_extra(good)
        assert phase.lever == vn_checks.lever_live(line, "M", good, (b, b + 1), b)
        with pytest.raises(ValueError, match=line):
            phase.check_train_extra({**vnt._weighting(b + 1), **vnt._summary(vnt.SHORT, b + 1, base=b)})
        with patch.object(vn_checks.VmPhase, "train_check", lambda self, games: {"games": 1}):
            phase.rates = {"trunk": [1.0]}
            assert phase.train_check({})["lever"]["rates"] == {"trunk": [1.0]}


@pytest.mark.parametrize(("line", "lr"), [("M", LR), ("L", L_LR), ("H", LR)])
def test_the_childs_train_settings_hold_the_lines_rate_and_no_lever(line, lr):
    base = vnt._child_phase(line, "M", {})
    t = rl_vn_phase.train_settings(base._replace(train={**base.train, "lr": lr}, lr=lr))  # pyright: ignore[reportArgumentType]
    assert (t.lr, t.value_head_lr_mult, t.lr_floor, t.lr_schedule) == (lr, 0.5, None, "flat")
    with pytest.raises(ValueError, match="train settings"):  # the registered rate not in the settings object
        rl_vn_phase.train_settings(base._replace(train={**base.train, "lr": 0.0005}, lr=lr))  # pyright: ignore[reportArgumentType]


def _real_boundaries(tmp: Path) -> dict:
    """A parent record whose boundary manifests carry settings this revision's classes really record."""
    from chess_anti_engine.simple_rl import collect, learn

    arch = {"input_history_encoding": "none", "input_extra_features": "v2_threats"}
    ts = {**learn.recorded_settings(learn.TrainSettings(lr=LR)), "trunk_grad_probe": True}
    lines = {}
    for line, v in vo_checks.roster().items():
        b = FORKS.get(line, 4)
        gen = tmp / v["source"] / f"gen_{b:04d}"
        if not gen.exists():
            shape: dict[str, Any] = vnt.DEEP if v["source"] == "H" else vnt.SHALLOW
            cs = collect.CollectSettings(games=3840, full_prob=0.25, **shape)
            configs = collect.build_configs(cs, arch, gen / "collect/starts.txt")
            put(gen / "collect/manifest.json", {"config": {
                "settings": cs.recorded_settings(),
                "dataclasses": json.loads(json.dumps(collect.recorded_dataclasses(configs)))}})
            put(gen / "train/manifest.json", {"config": {"arch": arch, "settings": ts}})
        lines[line] = {"loop": str(tmp / v["source"]), "base": b, "source": v["source"], "vk_source": "M"}
    return {"lines": lines}


@pytest.mark.usefixtures("l_on")
def test_every_lines_settings_validate_record_and_build_the_expected_dataclasses(tmp_path, monkeypatch):
    """The claim's check on real settings objects, for this run's lines and for a row with a collect change."""
    monkeypatch.setitem(vo_checks.TABLE, "R", R_ROW)
    monkeypatch.setitem(vo_checks.TABLE, "F", F_ROW)
    monkeypatch.setitem(vo_checks.TABLE, "E", E_ROW)
    monkeypatch.setitem(vo_checks.TABLE, "D", D_ROW)
    monkeypatch.setattr(vo_checks, "ON", ("M", "L", "H", "R", "F", "E", "D"))
    table, parent = vo_checks.roster(), _real_boundaries(tmp_path)
    assert set(table) == {"M", "L", "H", "R", "F", "E", "D"}
    vo_checks.settings_round_trip(parent, table)
    # D at the PUCT defaults: the collect records the constants too, and the claim expects them
    vo_checks.settings_round_trip(parent, {**table, "D": vo_checks.row("M", 6, **vo_checks.search_change(
        2.0, 64, interior_puct=(2.5, 1.2)))})
    rec = F_ROW["recorded"]["search"]
    for line, edit in (("R", {"recorded": {"search": {"gumbel_topk": 4}}}),
                       ("L", {"train": {"w_short_value": 0.25}}), ("H", {"collect": {"simz": 1}}),
                       ("H", {"collect": {"sims": 100}}), ("F", {"recorded": {}}),
                       ("F", {"collect": {"q_spread_floor": 2.0}}),  # the batch recorded and not set
                       ("F", {"collect": {"q_spread_floor": 2.0, "gumbel_target_batch": 64.0}}),
                       ("E", {"collect": {**F_ROW["collect"], **RAW, **PUCT}}),  # the collect refuses both rules
                       ("E", {"recorded": {"search": rec}}),                # the rule set and not recorded
                       ("D", {"collect": {**F_ROW["collect"], "full_tree": False, "c_puct": 1.75}}),  # fpu recorded, not set
                       ("D", {"recorded": {"search": {**rec, "gumbel_full_tree": False}}})):
        with pytest.raises((ValueError, TypeError)):
            vo_checks.settings_round_trip(parent, {**table, line: {**table[line], **edit}})


def test_a_real_optimizer_restored_at_half_the_rate_gives_the_record_l_must_show(tmp_path):
    """The learn step's own restore on a tiny net: one phase at the parent's rate, then two at L's. What it records
    is exactly what VoPhase demands of L's first and second generations."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, continue_optimizer, realised_optimizer
    from scripts.vlc_checks import near, realised_optimizer as at_rate
    from tests.simple_rl_helpers import tiny_model_config

    def trainer(lr: float):
        s = TrainSettings(device="cpu", lr=lr, mirror_prob=0.0, reapply_optimizer_hparams=True)
        return build_trainer(tiny_model_config(), s, log_dir=None), s

    first, _ = trainer(LR)
    parent = json.loads(json.dumps(realised_optimizer(first)))
    first.save(tmp_path / "parent.pt")
    expected = at_rate({"config": {"realised": {"optimizer": parent}}}, L_LR)
    for source, saved, reapplied in (("parent.pt", "one.pt", True), ("one.pt", "two.pt", False)):
        t, s = trainer(L_LR)
        record = json.loads(json.dumps(continue_optimizer(t, tmp_path / source, s)))
        changed = {"checkpoint": LR, "requested": L_LR}
        near(record, reapplied=reapplied, group_differed=[],
             differed={"peak_lr": changed, "lr_floor": changed} if reapplied else {})
        got = json.loads(json.dumps(realised_optimizer(t)))
        near({k: got[k] for k in expected if k != "grad_clip"}, **{k: v for k, v in expected.items() if k != "grad_clip"})
        t.save(tmp_path / saved)


# ── Work lost without a job record ─────────────────────────────────────────

S = 10**9


def _lost_run(tmp: Path, *, active: bool | str, log: bool, output: bool, boot: str = "after") -> Path:
    """A run whose attempt 0 ended inside H-383 at 1,000 to 1,506 s; attempt 1 started at 2,000 s, 311 s after the
    host's boot (so the host booted at 1,689 s). ``active``: a text stands for the open request's content."""
    run = tmp / "VN-20261219"
    aside = []
    put(run / "attempts/00.json", {"k": 0, "wall": 100 * S, "mono": 50 * S, "boot": "before", "aside": []})
    (run / "jobs").mkdir()
    put(run / "jobs/H-382_a00_0.json", {"attempt": 0, "done": 990 * S, "code": 0, "recovered": None})

    def at_time(rel: str, text: str, at: int) -> None:
        vmt._file(run / "aside/01" / rel, text)
        os.utime(run / "aside/01" / rel, ns=(at * S, at * S))

    if active is not False:
        at_time("active.json", json.dumps({"label": "H-383"}) if active is True else active, 1000)
        aside.append("active.json")
    if log:
        at_time("jobs/H-383_a00_0.log", "log", 1003)
        aside.append("jobs/H-383_a00_0.log")
    if output:
        at_time("H/loop/gen_0383/collect/shards/a", "x", 1400)
        at_time("H/loop/gen_0383/collect/b", "x", 1506)
        aside.append("H/loop/gen_0383")
    put(run / "attempts/01.json", {"k": 1, "wall": 2000 * S, "mono": 311 * S, "boot": boot, "aside": aside})
    return run


def test_a_host_loss_is_bounded_by_the_files_and_the_boot(tmp_path):
    """The shape and numbers of VN's: the open request, the log and the partial output, then a reboot."""
    out = vo_checks.unrecorded_losses(_lost_run(tmp_path, active=True, log=True, output=True))
    assert out == [{"label": "H-383", "line": "H", "generation": 383, "attempt": 0, "found_by_attempt": 1,
                    "at_least_ns": 506 * S, "at_most_ns": 689 * S, "start": "open request", "end": "host boot"}]
    assert vo_checks.loss_bounds(out) == [506 * S, 689 * S]


@pytest.mark.parametrize(("kw", "least", "most", "start", "end"), [
    ({"active": True, "log": True, "output": True, "boot": "before"}, 506, 1000, "open request", "next attempt"),
    ({"active": True, "log": False, "output": False}, 0, 689, "open request", "host boot"),  # lost at the launch
    # lost between the child's end and its record: only the files' own span, and the gap after the last record
    ({"active": False, "log": True, "output": True}, 503, 699, "unknown, after the last recorded job", "host boot"),
])
def test_losses_with_less_evidence_are_bounded_wider(tmp_path, kw, least, most, start, end):
    out = vo_checks.unrecorded_losses(_lost_run(tmp_path, **kw))
    assert [(x["at_least_ns"], x["at_most_ns"], x["start"], x["end"]) for x in out] == [(least * S, most * S, start, end)]


# What a host that goes down just after a launch can leave of an unsynced file.
DAMAGED = ["", "\0" * 64, '{"label": "H-']


@pytest.mark.parametrize("damage", [*DAMAGED, "[]", '{"label": 3}'])
def test_a_damaged_request_is_a_missing_one_and_the_loss_is_never_zero(tmp_path, damage):
    """The log still names the job, then the moved output; with neither, the job is unknown and any line may have
    lost it. Always an entry, always with an upper bound."""
    x: dict[str, Any] = {}
    for log, output, label, least in ((True, True, "H-383", 503), (False, True, "H-383", 106), (True, False, "H-383", 0),
                                      (False, False, "unknown", 0)):
        (x,) = vo_checks.unrecorded_losses(_lost_run(tmp_path / f"{log}{output}", active=damage, log=log, output=output))
        assert (x["label"], x["at_least_ns"], x["at_most_ns"]) == (label, least * S, 699 * S)
        assert (x["start"], x["end"]) == ("unknown, after the last recorded job", "host boot")
        assert (x["line"], x["generation"]) == (("H", 383) if label == "H-383" else (None, None))
    assert vo_checks.losses_of("M", [x]) == vo_checks.losses_of("H", [x]) == [x]  # unknown: every line's upper bound
    known = {**x, "label": "H-383", "line": "H", "at_least_ns": 5}
    assert (vo_checks.losses_of("M", [known]), vo_checks.losses_of("H", [known])) == ([], [known])


def test_unrecorded_launches_of_two_jobs_are_one_loss_of_an_unknown_job(tmp_path):
    run = _lost_run(tmp_path, active=False, log=True, output=False)
    vmt._file(run / "aside/01/jobs/M-400_a00_0.log", "log")
    os.utime(run / "aside/01/jobs/M-400_a00_0.log", ns=(1010 * S, 1010 * S))
    (x,) = vo_checks.unrecorded_losses(run)
    assert (x["label"], x["at_least_ns"], x["at_most_ns"]) == ("unknown", 7 * S, 699 * S)


def test_files_that_cannot_be_read_widen_the_loss_to_the_whole_attempt(tmp_path):
    for k, spoil in enumerate((
            lambda run: (run / "jobs/H-382_a00_0.json").write_text(""),          # an earlier job's record
            lambda run: (run / "aside/01/H/loop/link").symlink_to("/nowhere"))):  # something no run leaves
        run = _lost_run(tmp_path / str(k), active=False, log=True, output=True)
        spoil(run)
        (x,) = vo_checks.unrecorded_losses(run)
        assert (x["label"], x["at_least_ns"], x["at_most_ns"]) == ("unknown", 0, (1689 - 100) * S)
        assert "cannot be read" in x["start"]


def test_a_recorded_stop_and_a_recovered_job_are_not_losses(tmp_path):
    # a pause or a failed child: its record exists, and only its partial output was moved
    run = _lost_run(tmp_path / "a", active=False, log=False, output=True)
    assert vo_checks.unrecorded_losses(run) == []
    # the child had finished: the resume leaves its log and output in place and seals the job from them
    run = _lost_run(tmp_path / "b", active=True, log=False, output=False)
    log = run / "jobs/H-383_a00_0.log"
    log.write_text("log")
    assert vo_checks.unrecorded_losses(run) == []  # before the resume has written the record
    put(log.with_suffix(".json"), {"attempt": 0, "done": 1506 * S, "recovered": {"by_attempt": 1}})
    assert vo_checks.unrecorded_losses(run) == []
    # an earlier attempt at the same job with its own record does not hide the loss
    vnt._rewrite(log.with_suffix(".json"), lambda r: r.update(recovered=None, code=8))
    assert [x["label"] for x in vo_checks.unrecorded_losses(run)] == ["H-383"]


def test_vns_own_counters_read_zero_for_the_same_loss(tmp_path):
    """The defect: VN's end record has no entry for the lost attempt, so its counters show nothing. They still do
    (VN's sealed run must verify as it was sealed); the loss is read from the files instead."""
    p = _vn_parent(tmp_path)
    end = json.loads((p.run / "end.json").read_text())
    assert all(v["lost_ns"] == 0 for v in vn_checks.elapsed_by_line(end["jobs"], ["M", "T", "H"]).values())
    lost = _lost_run(tmp_path / "x", active=True, log=True, output=True)
    (p.run / "aside").rmdir()
    (lost / "aside").rename(p.run / "aside")
    (lost / "attempts/01.json").rename(p.run / "attempts/01.json")
    out = _boundary(p)["lines"]
    assert out["M"]["history_unrecorded"] == []
    assert vo_checks.loss_bounds(out["H"]["history_unrecorded"]) == [506 * S, 689 * S]


@pytest.mark.usefixtures("l_on")
def test_job_time_is_counted_from_vns_fork(tmp_path):
    p = _vn_parent(tmp_path)
    si = json.loads((_vo_run(tmp_path, p) / "start.json").read_text())

    def job(name, code, ns, recovered=None):
        return {"name": name, "code": code, "ns": ns, "recovered": recovered, "interrupted": None}

    jobs = [job("I_a00_0", 0, 7), job("M-5_a00_0", 8, 3), job("M-5_a00_1", 0, 100), job("L-5_a00_0", 0, 110),
            job("H-4_a00_0", -15, 40), job("H-4_a01_0", 0, 205), job("M-6_a01_0", 0, 101)]
    times = vo_checks.job_times(si, jobs)
    assert times["M"] == {g: _vn_ns("M", g) for g in (2, 3, 4)} | {5: 100, 6: 101}
    assert times["L"] == {g: _vn_ns("M", g) for g in (2, 3, 4)} | {5: 110}  # L shares M's history
    assert times["H"] == {g: _vn_ns("H", g) for g in (2, 3)} | {4: 205}
    loss = {"label": "H-4", "line": "H", "generation": 4, "at_least_ns": 20, "at_most_ns": 30}
    lost_by_vn = json.loads(json.dumps(si))
    lost_by_vn["parent"]["lines"]["H"]["history_lost_ns"] = [[2, 5], [3, 6]]
    assert vo_checks.elapsed(lost_by_vn, jobs, [])["H"]["since_origin"]["lost_ns"] == 40 + 11
    out = vo_checks.elapsed(si, jobs, [loss])
    h = sum(_vn_ns("H", g) for g in (2, 3))
    assert out["H"] == {
        "this_run": {"job_ns": 205, "generations": 1, "lost_ns": 40, "unrecorded_lost_ns": [20, 30]},
        "since_origin": {"job_ns": h + 205, "generations": 3, "lost_ns": 40, "unrecorded_lost_ns": [20, 30]}}
    assert out["M"]["since_origin"] == {"job_ns": sum(times["M"].values()), "generations": 5, "lost_ns": 0,
                                        "unrecorded_lost_ns": [0, 0]}
    assert vo_checks.lost_ns(jobs, "H") == {4: 40}
    assert vo_checks.lost_ns(jobs, "M") == {}  # a refusal is not work
    unknown = vo_checks.elapsed(si, [*jobs, job("H-5_a01_0", None, None, "start unknown")], [])
    assert unknown["H"]["since_origin"]["job_ns"] is None
    for bad in (job("H-3_a00_0", 0, 1),):  # a job of a generation VN made
        with pytest.raises(ValueError, match="job time history"):
            vo_checks.job_times(si, [*jobs, bad])


# ── Authorization and the claim ────────────────────────────────────────────


@pytest.mark.usefixtures("l_on")
def test_authorization_writes_the_registered_start_record(tmp_path):
    p = _vn_parent(tmp_path)
    a = _authorized(tmp_path, p)
    assert a["lines"] == ["M", "L", "H"]
    assert (a["bases"], a["origin"]) == (FORKS, ORIGIN)
    assert (a["lr"], a["mult"]) == ({"M": LR, "L": L_LR, "H": LR}, 0.5)
    assert (a["n"], a["source"]) == ({"M": 6, "L": 6, "H": 4}, {"M": "M", "L": "M", "H": "H"})
    assert "base" not in a  # nothing may take one fork for every line's
    assert a["common"] == {"trunk_grad_probe": True}
    assert a["lineage_bytes"]["M"] == a["lineage_bytes"]["L"] > a["lineage_bytes"]["H"] > 0
    assert vo_checks.registered(json.loads(json.dumps(vn_control.start(a, 10, 0, 0, "b"))))
    with patch.object(vo_checks, "ON", ("M", "H")):
        assert _authorized(tmp_path, p)["lines"] == ["M", "H"]


def test_authorization_makes_every_check_it_lists(tmp_path):
    p = _vn_parent(tmp_path)
    ran: list = []
    a = _authorized(tmp_path, p, ran=ran)
    assert [name for name, _ in ran] == ["source", "settings"]
    assert (ran[0][1]["revision"], ran[1][1]) == (OWN_REV, a["parent"])
    other = tmp_path.resolve() / "VSX"
    put(other / "end.json", {})
    for edit, message in (
            (lambda x: x.update(note="more"), "permit fields"),
            (lambda x: x.pop("native"), "permit fields"),
            (lambda x: x.update(run=str(tmp_path.resolve() / "VN-20261220")), "private run path"),
            (lambda x: x.update(run=str(p.bank / "VO-20261220")), "private run path"),
            (lambda x: x.update(run=str(p.run / "VO-20261220")), "private run path"),
            (lambda x: x.update(vsc=str(other)), "VSC evidence")):
        with pytest.raises(ValueError, match=message):
            _authorized(tmp_path, p, edit)
    with _replaced(tmp_path), patch.object(vn_control, "VSC_END", "0" * 64), pytest.raises(ValueError, match="VSC evidence"):
        vo_control.authorization(tmp_path.resolve() / "good.json", _permit(tmp_path, a))
    with _replaced(tmp_path), pytest.raises(ValueError, match="external permit digest"):
        vo_control.authorization(tmp_path.resolve() / "good.json", "0" * 64)


def _permit(tmp: Path, a: dict) -> str:
    """``good.json``: the permit fields of an authorized start record."""
    path = tmp.resolve() / "good.json"
    path.write_text(json.dumps({**{k: a[k] for k in vn_control.ROSTER}, "parent": {
        "run": a["parent"]["run"], "end_sha256": a["parent"]["end_sha256"], "decision": a["parent"]["decision"]}}))
    return sha(path)


def test_the_supervisors_records_are_on_the_disk_before_it_goes_on(tmp_path, monkeypatch):
    """The open request above all: a host loss seconds after a launch must not leave it empty."""
    synced = []
    monkeypatch.setattr(vn_control.os, "fsync", lambda fd: synced.append(os.readlink(f"/proc/self/fd/{fd}")))
    at = tmp_path.resolve() / "active.json"
    vn_control.write(at, {"label": "M-400"})
    assert synced == [str(at), str(at.parent)]
    launched = []

    def popen(*_args, **_kw):  # no process: the child has already exited
        launched.append(list(synced))
        return SimpleNamespace(returncode=0)

    run = SimpleNamespace(run=tmp_path.resolve() / "r", si={}, att={})
    run.meanwhile = lambda label: None
    run.puts_away = lambda child: vo_control.Run.puts_away(run, child)  # pyright: ignore[reportArgumentType]
    run.run.mkdir()
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a: None)
    monkeypatch.setattr(vn_control, "child_running", lambda child: False)
    monkeypatch.setattr(vn_control, "stop_child_group", lambda child: None)
    monkeypatch.setattr(vn_control.subprocess, "Popen", popen)
    synced.clear()
    log = run.run / "log"
    rec = vo_control.Run.launch(run, {"argv": [], "attempt": 0}, log, 0, 0)  # pyright: ignore[reportArgumentType]
    assert launched == [[str(run.run / "active.json"), str(run.run)]]  # synced, then started
    assert (synced[2:], rec["log"]) == ([str(log)], sha(log))  # the log, before a record holds its digest


def test_the_copies_are_on_the_disk_before_the_receipt_of_the_preparation(tmp_path, monkeypatch):
    from chess_anti_engine.simple_rl import collect

    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p).resolve()
    seen: list[tuple] = []

    def state() -> tuple[bool, bool]:
        return (run / "prepared.pending").exists(), (run / "prepared.json").exists()

    monkeypatch.setattr(collect, "_make_durable", lambda root, paths: seen.append(
        ("copies", root, list(paths), (run / "H/loop/gen_0003/train/model.pt").exists(), *state())))
    monkeypatch.setattr(vn_checks.os, "fsync", lambda fd: seen.append((os.readlink(f"/proc/self/fd/{fd}"), *state())))
    vo_checks.prepare(run)
    assert seen == [("copies", run, [run / "M", run / "H"], True, False, False),
                    (str(run / "prepared.pending"), True, False), (str(run), True, False), (str(run), False, True)]


def test_the_nets_are_on_the_disk_before_the_generations_receipt(tmp_path, monkeypatch):
    """A resume takes phase.json for a finished job: a host crash must not keep it and lose the nets."""
    from chess_anti_engine.simple_rl import collect, learn

    d = tmp_path / "gen_0005"
    seen: list[Any] = []
    real = collect._make_durable

    def train(**_kw) -> None:
        (d / "train").mkdir()
        for name in ("model", "model_avg", "weight_average_state"):
            (d / f"train/{name}.pt").write_text(name)

    def durable(root, paths) -> str:
        seen.append(("durable", root, list(paths), sorted(x.name for x in d.rglob("*"))))
        return real(root, paths)

    monkeypatch.setattr(rl_vn_phase, "settings", lambda phase: (SimpleNamespace(collect_procs=6), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda run, label: None)
    monkeypatch.setattr(collect, "collect_generation", lambda **kw: None)
    monkeypatch.setattr(learn, "train_generation", train)
    monkeypatch.setattr(collect, "_make_durable", durable)
    phase = SimpleNamespace(run=tmp_path, loop=tmp_path, d=d, prev=tmp_path / "gen_0004", g=5, line="M",
                            start={"train_jsonl": "/t", "pause": "/p", "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}},
                            collect_check=dict, actor=lambda: {"path": "/n"}, resume_files=True,
                            train_check=lambda games: seen.append("checked") or {"ok": 1}, receipt=lambda gate: {"sealed": 5})
    assert rl_vn_phase.produce(phase, "M-5") == {"ok": 1}  # pyright: ignore[reportArgumentType]
    assert seen == ["checked", ("durable", d, [d], ["model.pt", "model_avg.pt", "train", "weight_average_state.pt"])]
    assert json.loads((d / "phase.json").read_text()) == {"sealed": 5}


def test_before_permit_checks_what_the_claim_checks_and_leaves_nothing(tmp_path, monkeypatch, capsys, host):
    p = _vn_parent(tmp_path)
    tmp, run = tmp_path.resolve(), tmp_path.resolve() / "VO-20261221"
    (tmp / "VSC").mkdir()
    (tmp / "VSC/end.json").write_text("{}")
    evidence: list = []
    monkeypatch.setattr(vo_operator, "native_inventory", lambda root: {"of": root.name})
    monkeypatch.setattr(vo_operator.head_timing_collect, "check", lambda *a: evidence.append(a))
    monkeypatch.setattr(vo_operator.subprocess, "check_output", lambda *a, **kw: OWN_REV + "\n")
    monkeypatch.setattr("sys.argv", [
        "vo_operator.py", "before-permit", "--run", str(run), "--bank", str(p.bank), "--gpu-python", "/py",
        "--vsc", str(tmp / "VSC"), "--parent", p.permit["run"], "--end-sha256", p.permit["end_sha256"],
        "--decision", p.permit["decision"]["file"], "--decision-sha256", p.permit["decision"]["sha256"]])
    before, ran = files(tmp), []
    with _replaced(tmp, ran):
        assert vo_operator.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert files(tmp) == before
    assert not run.exists()
    assert [name for name, _ in ran] == ["source", "settings"]
    assert evidence == [(p.bank, tmp / "VSC/0_2_T", 2, True, vm_control.VSC_REVISION)]
    assert (out["lines"], out["bases"]) == (["M", "H"], {"M": 4, "H": 3})
    assert (out["passed"], out["disk_is_enough_now"]) == (True, True)
    assert out["draws"]["H"]["after_generation"] == 3
    # the printed permit is the one the claim's authorization takes
    permit = tmp / "permit.json"
    permit.write_text(json.dumps(out["permit"]))
    with _replaced(tmp):
        a = vo_control.authorization(permit, sha(permit))
    assert (a["run"], a["revision"], a["native"]) == (str(run), OWN_REV, {"of": vo_control.ROOT.name})
    assert out["claim_gib"] == round(vn_control.claim_bytes(vo_control.plan_of(a), a["lineage_bytes"]) / 2**30, 1)
    host["disk"] = 1
    with _replaced(tmp):
        assert vo_operator.main() == 1
        short, said = capsys.readouterr()
        assert {k: json.loads(short)[k] for k in ("passed", "disk_is_enough_now", "permit")} == {
            "passed": False, "disk_is_enough_now": False, "permit": out["permit"]}
        assert f"NOT PASSED: the claim needs {out['claim_gib']} GiB free" in said
        with patch.object(vo_checks, "unused_draws", side_effect=ValueError("would reuse a seed")), \
                pytest.raises(ValueError, match="reuse a seed"):
            vo_operator.main()
        with patch.object(vo_checks, "SMOKE_WAIVED", False), pytest.raises(ValueError, match="no waiver"):
            vo_operator.main()
        run.mkdir()
        with pytest.raises(ValueError, match="this name is taken"):
            vo_operator.main()


def _shown(run: Path, line: str, g: int, edit=lambda c, t: None) -> None:
    """One sealed generation of ``line`` as the operator's ``first`` reads it."""
    si = json.loads((run / "start.json").read_text())
    b, lr, procs = AT[line], si["lr"][line], 4 if line == "H" else 6
    full, fast = (200, 32) if line == "H" else (100, 16)
    _, before, after = _drawn(Path(si["train_jsonl"]), g)
    rows, chunks = 400, {"M": 78, "F": 78, "L": 78, "H": 169}.get(line, 78)
    c = {"opening_cursor_before": before, "opening_cursor": after, "git": {"sha": OWN_REV},
         "config": {"settings": {"sims": full, "fast_sims": fast, "collect_procs": procs, "q_spread_floor": 1e-8,
                                 **si["table"][line]["collect"]}},
         "seeds": {"openings": _seed("openings", g),
                   "collect_procs": [_seed("collect", g, "proc", i, "of", procs) for i in range(procs)]},
         "stats": {"procs": [{}] * procs, "rows": rows, "rows_by_search_budget": {str(full): rows}, "games": 10,
                   "mean_plies_after_book": 100.0, "cuda_graph_stats": {"forward_chunks": chunks}}}
    t = {"summary": {"realised_lr_param_groups": [lr, lr], "value_head_lr": {"final_effective_lr": [lr / 2, lr / 2]},
                     "optimizer_continue_check": {"reapplied": g == b + 1 and lr != LR}}}
    edit(c, t)
    gen = run / line / f"loop/gen_{g:04d}"
    for stage, m in (("collect", c), ("train", t)):
        (gen / stage / "manifest.json").unlink(missing_ok=True)
        put(gen / stage / "manifest.json", m)
    (gen / "phase.json").write_text("{}")


@pytest.mark.usefixtures("l_on")
def test_the_first_generations_are_shown_beside_what_is_registered(tmp_path, monkeypatch, capsys):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line, b in FORKS.items():  # what VN's manifests hold and the synthetic ones leave out
        vnt._rewrite(run / line / f"loop/gen_{b:04d}/collect/manifest.json", lambda c: c["stats"].update(
            games=10, mean_plies_after_book=100.0, cuda_graph_stats={"forward_chunks": 80}))
    monkeypatch.setattr("sys.argv", ["vo_operator.py", "first", "--run", str(run)])

    def shown() -> tuple[int, list[dict]]:
        code = vo_operator.main()
        return code, [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    assert shown() == (1, [])  # nothing sealed yet
    for line, b in FORKS.items():
        for g in (b + 1, b + 2, b + 3):
            _shown(run, line, g)
    code, rows = shown()
    assert code == 0
    assert [r["generation"] for r in rows] == ["M-5", "L-5", "M-6", "L-6", "H-4", "H-5"]  # as they run, two a line
    by = {r["generation"]: r for r in rows}
    assert [(by[x]["after"], by[x]["previous_revision"]) for x in ("M-5", "M-6", "L-5", "H-4")] == [
        ("VN's M-4", VN_REV[:9]), ("M-5", OWN_REV[:9]), ("VN's M-4", VN_REV[:9]), ("VN's H-3", VN_REV[:9])]
    for line, b in FORKS.items():
        assert by[f"{line}-{b + 1}"]["opens_at"] == {k: [v["pass"], v["pos"]] for k, v in _DRAWN[b][2]["books"].items()}
    assert (by["H-4"]["processes"], by["H-4"]["searches_set"]) == (4, {"full": 200, "fast": 32})
    assert (by["M-5"]["processes"], by["M-5"]["searches_set"]) == (6, {"full": 100, "fast": 16})
    assert (by["H-5"]["network_chunks_a_ply"], by["H-4"]["network_chunks_a_ply_before"]) == (0.169, 0.08)
    assert [(by[x]["reapplied"], by[x]["rates"]["trunk"][0]) for x in ("L-5", "L-6", "M-5")] == [
        (True, L_LR), (False, L_LR), (False, LR)]
    for line, g, edit, differs in (
            ("H", 4, lambda c, t: c.update(opening_cursor_before=_DRAWN[4][2]), ["opens_at"]),  # M's cursor
            ("H", 4, lambda c, t: c["stats"].update(procs=[{}] * 6), ["processes"]),
            ("H", 4, lambda c, t: c["config"]["settings"].update(fast_sims=16), ["searches_set"]),
            ("H", 4, lambda c, t: c["stats"].update(rows_by_search_budget={"100": 400}), ["stored_rows_by_searches"]),
            ("M", 5, lambda c, t: c["seeds"].update(openings=_seed("openings", 4)), ["seeds"]),
            ("M", 5, lambda c, t: t["summary"].update(realised_lr_param_groups=[LR, L_LR]), ["trunk"]),
            ("M", 5, lambda c, t: t["summary"]["value_head_lr"].update(final_effective_lr=[]), ["value_head"]),
            ("L", 5, lambda c, t: t["summary"]["optimizer_continue_check"].update(reapplied=False), ["reapplied"]),
            ("L", 6, lambda c, t: t["summary"]["optimizer_continue_check"].update(reapplied=True), ["reapplied"])):
        _shown(run, line, g, edit)
        code, rows = shown()
        assert (code, {r["generation"]: r["differs"] for r in rows if not r["as_registered"]}) == (1, {f"{line}-{g}": differs})
        _shown(run, line, g)


@pytest.mark.usefixtures("f_on")
def test_fs_first_generations_show_its_search_set_and_shown(tmp_path, monkeypatch, capsys, search_proof):
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line in ("M", "F"):
        vnt._rewrite(run / line / "loop/gen_0004/collect/manifest.json", lambda c: c["stats"].update(
            games=10, mean_plies_after_book=100.0, cuda_graph_stats={"forward_chunks": 80}))
        _shown(run, line, 5)
    monkeypatch.setattr("sys.argv", ["vo_operator.py", "first", "--run", str(run)])

    def shown() -> tuple[int, dict]:
        code = vo_operator.main()
        return code, {r["generation"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}

    code, rows = shown()
    assert (code, list(rows)) == (0, ["M-5", "F-5"])
    assert rows["M-5"]["search_set"] == {"q_spread_floor": 1e-8, "gumbel_target_batch": 0}
    assert rows["F-5"]["search_set"] == rows["F-5"]["registered"]["search_set"] == {
        "q_spread_floor": 2.0, "gumbel_target_batch": 64}
    assert [rows[x]["search_shown"] for x in rows] == [
        {"scale": {"floor": 1e-8}, "batch": {"batch": 0}}, {"scale": {"floor": 2.0}, "batch": {"batch": 64}}]
    assert [x[0] for x in search_proof] == ["M", "M", "F", "F"]
    assert rows["M-5"]["opens_at"] == rows["F-5"]["opens_at"]
    _shown(run, "F", 5, lambda c, t: c["config"]["settings"].update(gumbel_target_batch=0))
    code, rows = shown()
    assert (code, rows["F-5"]["differs"], rows["M-5"]["differs"]) == (1, ["search_set"], [])


@pytest.mark.usefixtures("f_on")
def test_a_run_that_changes_the_width_shows_it_for_every_line(tmp_path, monkeypatch, capsys, search_proof):
    """F at topk 8: the operator reports each line's topk beside the registered one, and reads the width of both lines'
    roots again (at F_TOPK 16 neither appears: the test above)."""
    monkeypatch.setitem(vo_checks.TABLE, "F", vo_checks.row("M", 6, **vo_checks.search_change(2.0, 64, 8)))
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line in ("M", "F"):
        vnt._rewrite(run / line / "loop/gen_0004/collect/manifest.json", lambda c: c["stats"].update(
            games=10, mean_plies_after_book=100.0, cuda_graph_stats={"forward_chunks": 80}))
        _shown(run, line, 5)
    monkeypatch.setattr("sys.argv", ["vo_operator.py", "first", "--run", str(run)])
    code = vo_operator.main()
    rows = {r["generation"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert (code, list(rows)) == (0, ["M-5", "F-5"])
    assert rows["F-5"]["search_set"] == rows["F-5"]["registered"]["search_set"] == {
        "q_spread_floor": 2.0, "gumbel_target_batch": 64, "topk": 8}
    assert rows["M-5"]["search_set"]["topk"] == rows["M-5"]["registered"]["search_set"]["topk"]
    assert [rows[x]["search_shown"]["width"] for x in rows] == [{"topk": 16}, {"topk": 8}]
    assert [x for x in search_proof if len(x) == 3 and isinstance(x[2], int)] == [
        ("M", run / "M/loop/gen_0005/collect", 16), ("F", run / "F/loop/gen_0005/collect", 8)]


@pytest.mark.usefixtures("f_on")
def test_a_run_that_changes_the_rule_below_the_root_shows_it_for_every_line(tmp_path, monkeypatch, capsys, search_proof):
    """E and D on: the operator reports each line's rule below the root beside the registered one, an unrecorded setting
    at the collect's off value, and reads the search's counts of every line again (with neither on, none appears: the
    test of F's first generations above)."""
    monkeypatch.setitem(vo_checks.TABLE, "E", E_ROW)
    monkeypatch.setitem(vo_checks.TABLE, "D", D_ROW)
    monkeypatch.setattr(vo_checks, "ON", ("M", "F", "E", "D"))
    p = _vn_parent(tmp_path)
    run = _vo_run(tmp_path, p)
    vo_checks.prepare(run)
    for line in ("M", "F", "E", "D"):
        vnt._rewrite(run / line / "loop/gen_0004/collect/manifest.json", lambda c: c["stats"].update(
            games=10, mean_plies_after_book=100.0, cuda_graph_stats={"forward_chunks": 80}))
        _shown(run, line, 5)
    monkeypatch.setattr("sys.argv", ["vo_operator.py", "first", "--run", str(run)])

    def shown() -> tuple[int, dict]:
        code = vo_operator.main()
        return code, {r["generation"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}

    code, rows = shown()
    assert (code, list(rows)) == (0, ["M-5", "F-5", "E-5", "D-5"])
    off = {"interior_raw_value": False, "full_tree": True, "c_puct": 2.5, "fpu_reduction": 1.2}
    fixed = {"q_spread_floor": 2.0, "gumbel_target_batch": 64}
    for line, want in (("M", {"q_spread_floor": 1e-8, "gumbel_target_batch": 0, **off}), ("F", {**fixed, **off}),
                       ("E", {**fixed, **off, **RAW}), ("D", {**fixed, **off, **PUCT})):
        assert rows[f"{line}-5"]["search_set"] == rows[f"{line}-5"]["registered"]["search_set"] == want, line
    assert [rows[x]["search_shown"]["interior"] for x in rows] == [
        {"rule": None}, {"rule": None}, {"rule": "raw_value_selections"}, {"rule": "puct_selections"}]
    assert [x for x in search_proof if x[1] == "interior"] == [
        ("M", "interior", None), ("F", "interior", None), ("E", "interior", "raw_value_selections"),
        ("D", "interior", "puct_selections")]
    _shown(run, "D", 5, lambda c, t: c["config"]["settings"].update(c_puct=2.5))
    code, rows = shown()
    assert (code, rows["D-5"]["differs"], rows["E-5"]["differs"]) == (1, ["search_set"], [])


def test_the_supervisor_is_vns_with_its_own_names():
    argv = vo_control.canonical("resume", "/p.json", "ab", "cd")
    assert argv == ["-IB", str(vo_control.CONTROL), "resume", "--permit", "/p.json", "--sha256", "ab", "--start-sha256", "cd"]
    assert vo_control.CONTROL.name == "vo_control.py"
    run, base = vo_control.Run, vn_control.Run
    assert (run.TOOL, run.TAG, run.PHASE.name, run.CONTROL) == ("rl_vo_phase", "VO", "rl_vo_phase.py", vo_control.CONTROL)
    assert (base.TOOL, base.TAG, base.PHASE.name, base.CONTROL) == ("rl_vn_phase", "VN", "rl_vn_phase.py", vn_control.CONTROL)
    assert run.CHECKS is vo_checks
    assert base.CHECKS is vn_checks
    # everything else is VN's own code, so VN's launch, stop and recovery tests cover this run
    assert {k for k in vars(run) if not k.startswith("__")} == {"CONTROL", "PHASE", "TOOL", "TAG", "CHECKS", "planned", "finish"}
    for name in ("jobs", "start", "run"):
        assert name not in vars(run)
    assert vn_control.private_run(Path("/tmp").resolve() / "VO-20261220", Path("/b"), Path("/tmp/VN-20261219"), "VO")
    assert not vn_control.private_run(Path("/tmp").resolve() / "VN-20261220", Path("/b"), Path("/tmp/VN-20261219"), "VO")


def test_claim_disk_is_one_copy_per_line_and_every_generation_job(monkeypatch):
    gib, mib = 2**30, 2**20
    for on, jobs_, copies in ((False, 77, 2), (True, 125, 3)):
        table = _registered_table(monkeypatch, ("M", "L", "H") if on else ("M", "H"))
        jobs = vo_control.plan_of({"table": table, "bases": {k: REAL_BASES[k] for k in table}, "lines": list(table)})
        need = vn_control.claim_bytes(jobs, dict.fromkeys(table, 5 * gib))
        assert need == copies * 5 * gib + gib + jobs_ * 640 * mib + 300 * mib + 10 * gib


def test_the_claim_refuses_before_the_permit_is_used(tmp_path, monkeypatch, host):
    p = _vn_parent(tmp_path)
    a = _authorized(tmp_path, p)
    opened = []
    monkeypatch.setattr(vn_control, "open_run", lambda si, argv, kind: opened.append((si, kind)) or 0)
    for closed in (False, 1, "yes", None):  # only the literal True opens it
        monkeypatch.setattr(vo_checks, "SMOKE_WAIVED", closed)
        with pytest.raises(ValueError, match="no pre-launch smoke was run and no waiver"):
            vo_control.claim(a, [])
    monkeypatch.setattr(vo_checks, "SMOKE_WAIVED", True)
    need = vn_control.claim_bytes(vo_control.plan_of(a), a["lineage_bytes"])
    host["disk"] = need - 1
    with pytest.raises(ValueError, match="GiB free"):
        vo_control.claim(a, [])
    host["disk"] = need
    again = {**a, "parent": json.loads(json.dumps(a["parent"]))}
    again["parent"]["lines"]["H"]["base"] = 2
    with pytest.raises(ValueError, match="does not fork its lineage's last generation"):
        vo_control.claim(again, [])
    assert opened == []
    assert vo_control.claim(a, []) == 0
    (si, kind), = opened
    assert kind is vo_control.Run
    assert vo_checks.registered(si)
    assert not (tmp_path / "permit.used").exists()


# ── The walk: forks at different generations, a host loss, resume, recount ──

OK_LOG = "gpu_gate: rl_vo_phase: OK\nVO_ADMITTED\n"


class HostLoss(BaseException):
    """The supervisor is gone: nothing after the raise in the launch runs, no record is written."""


class _Walk:
    """The whole small schedule with simulated launches: no process starts and nothing is signalled; every
    supervisor check other than the generation audit and the fork copies runs. ``lost``: jobs in which the
    supervisor dies with the child unfinished; ``finished``: jobs in which it dies just after the child finished."""

    def __init__(self, tmp_path: Path, lost: tuple[str, ...] = (), finished: tuple[str, ...] = (),
                 wrong: dict[str, int] | None = None):
        self.launched: list[str] = []
        lose, finish, wrong = set(lost), set(finished), wrong or {}
        p = _vn_parent(tmp_path)
        self.a = a = _authorized(tmp_path, p)
        self.run = run = Path(a["run"])
        self.permit = Path(a["permit"])
        self.si = si = vn_control.start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), vm_control.boot_id())
        for name in ("jobs", "identity", "attempts", "aside"):
            (run / name).mkdir(parents=True)
        put(run / "start.json", si)
        put(run / "prepared.json", {})
        (run / "supervisor.lock").write_text("")
        self.permit.with_suffix(".used").write_text("")
        self.start_hash = sha(run / "start.json")
        put(run / "attempts/00.json", {
            "k": 0, "pid": si["pid"], "wall": si["wall"], "mono": si["mono"], "boot": si["boot"], "aside": [],
            "argv": vo_control.canonical("run", str(self.permit), a["pin"]), "start": self.start_hash})
        for line, b in a["bases"].items():
            for g in range(b + 1):
                (run / line / "loop" / f"gen_{g:04d}").mkdir(parents=True)
        walk = self

        def launch(self, request, log, _reserve, _need):
            label = request["label"]
            walk.launched.append(label)
            wall, begin = time.time_ns(), time.monotonic_ns()
            put(self.run / "active.json", request)
            log.write_text(OK_LOG)
            spec = next(j for j in self.plan if j["label"] == label)
            target = self.dest(spec) / vm_control.completion_file(spec)
            target.parent.mkdir(parents=True, exist_ok=True)
            time.sleep(0.002)
            if spec["kind"] == "generation":
                (self.dest(spec) / "collect").mkdir()
                (self.dest(spec) / "collect/games.jsonl").write_text(json.dumps({"of": self.si["source"][spec["line"]]}) + "\n")
            if label in lose:
                lose.discard(label)
                raise HostLoss
            target.write_text("{}")
            if label in finish:
                finish.discard(label)
                raise HostLoss
            (self.run / "active.json").unlink()
            return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(),
                    "done": time.time_ns(), "code": 0, "log": sha(log), "interrupted": None, "attempt": request["attempt"]}

        self.patches: list[Any] = [
            patch.object(vo_control.Run, "launch", launch),
            patch.object(vo_control.Run, "prepared", lambda self: {"prepared": True}),
            patch.object(vn_control.tc, "source", lambda si: None),
            patch.object(vn_control.tc, "verify_actor", self._verify),
            patch.object(vn_control, "identity_compare", lambda si: {"same": True, "differences": []}),
            patch.object(vo_checks, "check_generation",
                         lambda run, line, g: vnt._row(line, g, wrong=wrong.get(line, 0))),
        ]
        self.verified: set[tuple[str, str]] = set()

    def _verify(self, dest, g, _gate, base) -> None:
        self.verified.add((dest.parent.parent.name, base.name))
        assert dest.name == f"gen_{g:04d}"

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()

    def execute(self) -> int:
        return vn_control.execute(self.si, vo_control.Run)

    def resume(self) -> int:
        argv = vo_control.canonical("resume", str(self.permit), self.a["pin"], self.start_hash)
        return vn_control.resume(self.a, self.start_hash, argv, vo_control.Run)

    def recount(self) -> dict:
        return vo_control.recount(self.a, sha(self.run / "end.json"))


WALK = ["I", "M-5", "M-6", "H-4", "M-7", "H-5", "M-8", "M-9", "H-6", "M-10", "H-7"]
WALK_L = ["I", "M-5", "L-5", "M-6", "L-6", "H-4", "M-7", "L-7", "H-5", "M-8", "L-8", "M-9", "L-9", "H-6", "M-10", "L-10",
          "H-7"]


def test_the_walk_ends_each_line_at_its_own_last_generation(tmp_path, capsys):
    with _Walk(tmp_path) as w:
        assert w.execute() == 0
        assert w.launched == WALK
        out = w.recount()
        assert w.verified == {("M", "gen_0004"), ("H", "gen_0003")}
    end = json.loads((w.run / "end.json").read_text())
    assert (end["host_losses"], out["host_lost_ns"]) == ([], [0, 0])
    assert {k: v["generation"] for k, v in out["continue_from"].items()} == {"M": 10, "H": 7}
    assert out["continue_from"]["H"]["seal"] == sha(w.run / "H/loop/gen_0007/phase.json")
    assert (out["continue_from"]["H"]["source"], out["continue_from"]["H"]["lr"]) == ("H", LR)
    lines = out["elapsed"]["lines"]
    assert out["elapsed"]["origin"] == ORIGIN
    assert (lines["M"]["this_run"]["generations"], lines["M"]["since_origin"]["generations"]) == (6, 9)
    assert (lines["H"]["this_run"]["generations"], lines["H"]["since_origin"]["generations"]) == (4, 6)
    own = lines["H"]["this_run"]["job_ns"]
    assert lines["H"]["since_origin"]["job_ns"] == own + sum(_vn_ns("H", g) for g in (2, 3))
    assert [r["generation"] for r in out["health"]["H"]] == [4, 5, 6, 7]
    text = capsys.readouterr().out
    assert "lost without a job record" not in text
    assert [json.loads(x[7:])["line"] for x in text.splitlines() if x.startswith("health ")][:3] == ["M", "M", "H"]


@pytest.mark.usefixtures("l_on")
def test_the_walk_with_l_reports_its_first_collect_as_ms_own(tmp_path):
    with _Walk(tmp_path) as w:
        assert w.execute() == 0
        assert w.launched == WALK_L
        out = w.recount()
        first = out["first_generation_games"]
        assert first["equal"] is True
        own = {x: w.run / x / f"loop/gen_{g:04d}/collect/games.jsonl" for x, g in (("M", 5), ("L", 5), ("H", 4))}
        (own["H"]).write_text('{"of": "H-4"}\n')
        games = {x: vn_control.games_digest(path) for x, path in own.items()}
        assert vo_control.first_generation_games(w.run, w.si)["by_source"] == {
            "M": {"M": games["M"], "L": games["L"]}, "H": {"H": games["H"]}}
        (w.run / "L/loop/gen_0005/collect/games.jsonl").write_text('{"of": "x"}\n')
        assert vo_control.first_generation_games(w.run, w.si)["equal"] is False
    assert out["continue_from"]["L"]["settings"] == {"trunk_grad_probe": True, "lr": L_LR}


@pytest.mark.parametrize("at", ["I", "M-6", "H-4", "H-7"])
def test_a_host_loss_is_replayed_and_reported(tmp_path, capsys, at):
    """The supervisor dies inside one job. The resume replays that job and goes on in order; the loss is printed at
    the resume and sealed with its bounds, and the job times hold the replay alone."""
    with _Walk(tmp_path, lost=(at,)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        capsys.readouterr()
        assert w.resume() == 0
        k = WALK.index(at)
        assert w.launched == WALK[:k + 1] + WALK[k:]
        assert f"lost without a job record: {at} in attempt 0" in capsys.readouterr().out
        out = w.recount()
    (loss,) = out["host_losses"]
    line, _, g = at.partition("-")
    assert (loss["label"], loss["line"], loss["generation"]) == (at, line if g else None, int(g) if g else None)
    assert (loss["attempt"], loss["found_by_attempt"], loss["start"], loss["end"]) == (0, 1, "open request", "next attempt")
    assert 0 < loss["at_least_ns"] <= loss["at_most_ns"] or at == "I"
    assert out["host_lost_ns"] == [loss["at_least_ns"], loss["at_most_ns"]]
    assert out["interrupted_ns"] == 0  # the old counter still cannot see it
    for x, v in out["elapsed"]["lines"].items():
        assert v["this_run"]["unrecorded_lost_ns"] == (out["host_lost_ns"] if x == line else [0, 0])
        assert v["this_run"]["generations"] == w.si["n"][x]
    trace = json.loads((w.run / "end.json").read_text())["jobs"]
    assert [j["name"] for j in trace if j["name"].startswith(at + "_")] == [f"{at}_a01_0"]


@pytest.mark.parametrize("damage", DAMAGED)
def test_a_damaged_open_request_does_not_stop_a_resume(tmp_path, capsys, damage):
    with _Walk(tmp_path, lost=("H-4",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        (w.run / "active.json").write_text(damage)
        assert w.resume() == 0
        assert "lost without a job record: H-4 in attempt 0" in capsys.readouterr().out
        out = w.recount()
    (loss,) = out["host_losses"]
    assert (loss["label"], loss["start"]) == ("H-4", "unknown, after the last recorded job")
    assert 0 <= loss["at_least_ns"] <= loss["at_most_ns"]
    assert out["host_lost_ns"][1] == loss["at_most_ns"] > 0
    assert out["elapsed"]["lines"]["H"]["since_origin"]["unrecorded_lost_ns"] == out["host_lost_ns"]


@pytest.mark.parametrize("damage", DAMAGED)
def test_a_finished_job_behind_a_damaged_request_is_sealed_with_an_unknown_time(tmp_path, damage):
    with _Walk(tmp_path, finished=("H-5",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        (w.run / "active.json").write_text(damage)
        assert w.resume() == 0
        assert w.launched == WALK
        out = w.recount()
    assert out["host_losses"] == []
    assert out["recovered_jobs"] == {"H-5_a00_0": "launch log mtime only; start unknown"}
    assert out["elapsed"]["lines"]["H"]["since_origin"]["job_ns"] is None  # so H is unread on time, not misread


@pytest.mark.parametrize("edit", [
    lambda q: q.update(label="H-4"), lambda q: q["argv"].append("--x"), lambda q: q.update(start="0" * 64),
    lambda q: q.update(attempt=3), lambda q: q.pop("label"), lambda q: q.update(label=3), lambda q: None],
    ids=["job", "argv", "start", "attempt", "no label", "label not text", "null"])
def test_a_request_that_parses_and_is_not_the_finished_jobs_ends_the_run(tmp_path, request, edit):
    """Only a missing request, or one that does not parse, leaves the start unknown."""
    with _Walk(tmp_path, finished=("H-5",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        at = w.run / "active.json"
        q = json.loads(at.read_text())
        edit(q)
        at.write_text("null" if request.node.callspec.id == "null" else json.dumps(q))
        assert w.resume() == vn_control.EXIT_STOPPED
    assert json.loads((w.run / "stopped.json").read_text())["reason"] == "H-5: the open request does not match the completed job"
    assert not list((w.run / "jobs").glob("H-5_*.json"))


def test_a_read_error_of_the_request_stops_nothing_for_good(tmp_path):
    """It is not damage. The next resume reads the request and seals the job with its real time."""
    real = vn_control.regular

    def failing(path: Path) -> Path:
        if path.name == "active.json":
            raise OSError(5, "Input/output error")
        return real(path)

    with _Walk(tmp_path, finished=("H-5",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        with patch.object(vn_control, "regular", failing), pytest.raises(OSError, match="Input/output"):
            w.resume()
        assert not [x for x in ("stopped.json", "end.json") if (w.run / x).exists()]
        assert w.resume() == 0
        out = w.recount()
        assert out["recovered_jobs"] == {"H-5_a00_0": "open request mtime to launch log mtime"}
        assert out["elapsed"]["lines"]["H"]["since_origin"]["job_ns"] is not None
        assert out["host_losses"] == []
        held = w.run / "aside/01/active.json"
        for text in ("", json.dumps({"label": "H-5"})):  # damaged or changed after the seal: refused
            st, kept = held.stat(), held.read_text()
            held.write_text(text)
            os.utime(held, ns=(st.st_atime_ns, st.st_mtime_ns))
            with pytest.raises(ValueError, match="recovered start time"):
                w.recount()
            held.write_text(kept)
            os.utime(held, ns=(st.st_atime_ns, st.st_mtime_ns))
        w.recount()


@pytest.mark.parametrize(("spoil", "reason"), [
    (lambda log: log.with_name("H-5_a00_1.log").write_text(OK_LOG), r"exactly one unrecorded launch log \(2\)"),
    (lambda log: log.unlink(), r"exactly one unrecorded launch log \(0\)"),
    (lambda log: log.write_text("nothing\n"), "recovered job without a fresh admission")])
def test_a_finished_job_is_sealed_only_on_one_admitted_log(tmp_path, spoil, reason):
    with _Walk(tmp_path, finished=("H-5",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        (w.run / "active.json").write_text("")  # the log is then the only evidence
        spoil(w.run / "jobs/H-5_a00_0.log")
        assert w.resume() == vn_control.EXIT_STOPPED
    assert re.search(reason, json.loads((w.run / "stopped.json").read_text())["reason"])


def test_a_resume_killed_before_its_attempt_record_still_reports_the_loss(tmp_path):
    """The files are aside and no record lists them; the next resume takes the same folder."""
    with _Walk(tmp_path, lost=("H-4",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        with patch.object(vn_control, "new_attempt", side_effect=HostLoss), pytest.raises(HostLoss):
            w.resume()
        assert w.resume() == 0
        out = w.recount()
    assert [(x["label"], x["start"]) for x in out["host_losses"]] == [("H-4", "open request")]


def test_a_job_that_finished_before_the_loss_is_sealed_and_not_a_loss(tmp_path, capsys):
    with _Walk(tmp_path, finished=("H-5",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        assert w.resume() == 0
        assert w.launched == WALK  # never replayed
        out = w.recount()
    assert "lost without a job record" not in capsys.readouterr().out
    assert out["host_losses"] == []
    assert list(out["recovered_jobs"]) == ["H-5_a00_0"]


def test_a_replay_that_finished_behind_a_second_loss_does_not_hide_the_first(tmp_path, capsys):
    with _Walk(tmp_path, lost=("H-4",), finished=("H-4",)) as w:
        for step in (w.execute, w.resume):
            with pytest.raises(HostLoss):
                step()
        capsys.readouterr()
        assert w.resume() == 0
        assert "lost without a job record: H-4 in attempt 0" in capsys.readouterr().out  # before the replay is sealed
        out = w.recount()
    assert [(x["label"], x["attempt"]) for x in out["host_losses"]] == [("H-4", 0)]
    assert list(out["recovered_jobs"]) == ["H-4_a01_0"]


def test_two_losses_are_two_entries(tmp_path):
    with _Walk(tmp_path, lost=("M-7", "H-5")) as w:
        for step in (w.execute, w.resume):
            with pytest.raises(HostLoss):
                step()
        assert w.resume() == 0
        out = w.recount()
    assert [(x["label"], x["attempt"]) for x in out["host_losses"]] == [("M-7", 0), ("H-5", 1)]


def test_a_lost_file_changes_the_recount(tmp_path):
    """The bounds are evidence in the end seal: the recount reads them again from the files."""
    with _Walk(tmp_path, lost=("H-4",)) as w:
        with pytest.raises(HostLoss):
            w.execute()
        assert w.resume() == 0
        os.utime(w.run / "aside/01/active.json", ns=(1, 1))
        with pytest.raises(ValueError, match="inconsistent execution"):
            w.recount()


@pytest.mark.usefixtures("l_on")
def test_hs_and_ls_false_resignation_stops_end_that_line_only(tmp_path):
    with _Walk(tmp_path, wrong={"L": 60}) as w:
        assert w.execute() == 0
        assert [x for x in w.launched if x.startswith("L-")] == ["L-5"]
        assert [x for x in w.launched if not x.startswith("L-")] == WALK
        out = w.recount()
    assert out["stopped_lines"] == {"L": 5}
    assert set(out["continue_from"]) == {"M", "H"}


def test_the_controls_false_resignation_stop_is_terminal(tmp_path):
    with _Walk(tmp_path, wrong={"M": 60}) as w:
        assert w.execute() == vm_control.EXIT_STOPPED
        assert w.launched == ["I", "M-5"]


# ── The child ──────────────────────────────────────────────────────────────


class _Child:
    """scripts/rl_vo_phase.py run as the supervisor runs it (as ``__main__``, with its own arguments) over a prepared
    run. Replaced: the GPU gate's probe, the supervisor check, the sealed-parent hashes and the GPU work itself."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        import chess_anti_engine.simple_rl.common as common
        import chess_anti_engine.utils.gpu_gate as gg

        self.run = _vo_run(tmp_path, _vn_parent(tmp_path))
        vo_checks.prepare(self.run)
        self.patch, self.seen = monkeypatch, []
        self.status, self.git = "OK", {"sha": OWN_REV, "dirty": False}
        seen = self.seen
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        monkeypatch.setattr(sys.implementation, "cache_tag", "cpython-310")
        for name in ("CAE_ALLOW_BUSY_GPU", "CAE_GPU_GATE_PASSED", "VO_TEST_NOT_SET"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(gg, "ENV_TEST", "VO_TEST_NOT_SET")  # the test session's own variable stays
        monkeypatch.setattr(gg, "require_gpu_idle", lambda tool, device: seen.append(("gate", tool, device)) or
                            SimpleNamespace(status=self.status))
        monkeypatch.setattr(common, "git_identity", lambda: self.git)
        monkeypatch.setattr(rl_vn_phase, "_controls", lambda run, label: seen.append(("supervisor", label)))
        monkeypatch.setattr(rl_vn_phase, "produce", lambda phase, label, crew, _block: seen.append(
            ("work" if crew is None else "a crew", label, type(phase).__name__, phase.SCHEMA, phase.PROCS, phase.SEARCHES, phase.lr, phase.prev.name)) or {"ok": 1})
        monkeypatch.setattr(vo_checks.VoPhase, "check_parent", lambda self: seen.append(("parent", self.prev.name)))

        def hard_exit(code: int) -> None:  # the real one would end this test process with os._exit
            seen.append(("exit_after_durable_outputs", code))
            raise SystemExit(code)

        monkeypatch.setattr(common, "exit_after_durable_outputs", hard_exit)

        def recorded(name, module, attribute):
            real = getattr(module, attribute)

            def call(*args, **kw):
                seen.append((name, *args[1:], *kw.items()))
                return real(*args, **kw)

            monkeypatch.setattr(module, attribute, call)

        recorded("copies", vo_checks, "verify_prepared")
        recorded("diagnostics", rl_vn_phase, "check_carried_diagnostics")

    def __call__(self, line: str, g: int, start: str | None = None) -> int:
        self.seen.clear()
        self.patch.setattr("sys.argv", ["rl_vo_phase.py", "generation", "--run", str(self.run), "--start-sha",
                                        start or sha(self.run / "start.json"), "--line", line, "--generation", str(g)])
        with patch.dict("sys.modules"):
            sys.modules.pop("torch", None)
            with pytest.raises(SystemExit) as exc:
                runpy.run_path(str(vo_control.PHASE), run_name="__main__")
        return int(exc.value.code or 0)


def test_the_childs_entry_takes_each_line_through_this_runs_checks_audit_and_gate(tmp_path, monkeypatch, capsys):
    child = _Child(tmp_path, monkeypatch)
    for line, g, shape in (("M", 5, (6, (100, 16))), ("H", 4, (4, (200, 32)))):
        assert child(line, g) == 0
        label, prev = f"{line}-{g}", f"gen_{g - 1:04d}"
        assert child.seen == [
            ("supervisor", label), ("copies", ("quick", True)), ("diagnostics", line), ("parent", prev),
            ("gate", "rl_vo_phase", "cuda"), ("supervisor", label),
            ("work", label, "VoPhase", "VO_PHASE_V1", *shape, LR, prev),
            ("exit_after_durable_outputs", 0)]  # after the receipt: leaves without interpreter teardown
        assert capsys.readouterr().out == 'VO_ADMITTED\n{"ok": 1}\n'
    assert vn_control.admitted(OK_LOG, vo_control.TOOL, vo_control.TAG)
    assert not vn_control.admitted(OK_LOG)  # not VN's child


def test_the_childs_entry_refuses_before_any_gpu_work(tmp_path, monkeypatch):
    child = _Child(tmp_path, monkeypatch)

    def refused(message: str, line: str = "H", g: int = 4, start: str | None = None) -> None:
        with pytest.raises(ValueError, match=message):
            child(line, g, start)
        assert "work" not in [x[0] for x in child.seen]

    refused("unbound start", start="0" * 64)
    refused("outside registered generation range", g=3)
    for git in ({"sha": OWN_REV, "dirty": True}, {"sha": VN_REV, "dirty": False}):
        child.git = git
        refused("unexpected")
    child.git = {"sha": OWN_REV, "dirty": False}
    for name in ("CAE_ALLOW_BUSY_GPU", "CAE_GPU_GATE_PASSED", "VO_TEST_NOT_SET"):  # a way round the gate
        monkeypatch.setenv(name, "1")
        refused("fresh GPU check required")
        monkeypatch.delenv(name)
    child.status = "BYPASSED"
    refused("fresh GPU admission required")
    child.status = "OK"
    (child.run / "H/loop/gen_0004").mkdir()
    refused("occupied generation")
    (child.run / "H/loop/gen_0004").rmdir()
    carried = json.loads((child.run / "prepared.json").read_text())["diagnostics"]["H"]
    at = child.run / "H/loop" / sorted(carried)[0]
    held = at.read_bytes()
    at.write_bytes(held + b"x")
    refused("carried diagnostics")
    at.write_bytes(held)
    vnt._rewrite(child.run / "prepared.json", lambda q: q["lines"].popitem())
    refused("changed identities")


def test_m_and_h_carry_no_lever_of_vk():
    """M's and H's VK source is M, which carries no lever: the settings the audit demands of them are the probe."""
    assert vk_checks.LEVERS["M"] == {}
    assert vn_checks.lever_values("L", "M") == {**vk_checks.OFF, **vk_checks.COMMON}


# ── Mid-phase resume files (vo_checks.SKIP_RESUME_FILES) ───────────────────


@pytest.mark.parametrize("skip", [False, True])
def test_the_supervisor_passes_skip_resume_files_only_for_a_run_that_holds_it(tmp_path, monkeypatch, skip):
    """The run-level switch: in the start record only when on, the supervisor's generation argv carries the flag only
    then, and the child takes it only when it matches the start record. Without the switch every request keeps the
    argv earlier runs recorded."""
    monkeypatch.setattr(vo_checks, "SKIP_RESUME_FILES", skip)
    child = _Child(tmp_path, monkeypatch)
    si = json.loads((child.run / "start.json").read_text())
    assert si.get("skip_resume_files") is (True if skip else None)
    assert vo_checks.registered(si)
    monkeypatch.setattr(vo_checks, "SKIP_RESUME_FILES", not skip)  # another revision's switch
    assert not vo_checks.registered(si)
    monkeypatch.setattr(vo_checks, "SKIP_RESUME_FILES", skip)
    sup = SimpleNamespace(si=si, run=child.run, start_hash=sha(child.run / "start.json"), PHASE=vo_control.PHASE)
    spec = {"kind": "generation", "line": "M", "generation": 5}
    argv = vo_control.Run.argv(sup, spec)  # pyright: ignore[reportArgumentType]
    assert argv[-4:] == ["--line", "M", "--generation", "5"] if not skip else argv[-5:] == [
        "--line", "M", "--generation", "5", "--skip-resume-files"]
    assert "--skip-resume-files" not in vo_control.Run.argv(sup, {"kind": "identity"})  # pyright: ignore[reportArgumentType]

    got: list = []
    monkeypatch.setattr(rl_vn_phase, "produce", lambda phase, label, crew, _block: got.append(phase.resume_files) or {"ok": 1})

    def launch(*flag: str) -> int:
        child.seen.clear()
        monkeypatch.setattr("sys.argv", ["rl_vo_phase.py", "generation", "--run", str(child.run), "--start-sha",
                                         sha(child.run / "start.json"), "--line", "M", "--generation", "5", *flag])
        with patch.dict("sys.modules"):
            sys.modules.pop("torch", None)
            with pytest.raises(SystemExit) as exc:
                runpy.run_path(str(vo_control.PHASE), run_name="__main__")
        return int(exc.value.code or 0)

    as_supervised, other = (("--skip-resume-files",), ()) if skip else ((), ("--skip-resume-files",))
    assert launch(*as_supervised) == 0
    assert got == [not skip]  # the learn step keeps its resume files unless the run skips them
    with pytest.raises(ValueError, match="differs from the start record"):
        launch(*other)
    assert got == [not skip]
    assert "gate" not in [x[0] for x in child.seen]  # refused before the GPU gate


def test_the_childs_entry_stamps_its_gate_once_it_has_passed(tmp_path, monkeypatch, capsys):
    """The child entry's phase stamps (simple_rl/phase_stamps.py): right after the gate, and before any work once the
    job before has passed its validation (at once here: that run does not overlap). On standard error, so the result line stays the child's only standard output."""
    from chess_anti_engine.simple_rl.phase_stamps import parse_stamps

    child = _Child(tmp_path, monkeypatch)
    real = rl_vn_phase.stamp
    monkeypatch.setattr(rl_vn_phase, "stamp", lambda phase, **kw: child.seen.append(("stamp", phase, kw)) or
                        real(phase, **kw))
    assert child("M", 5) == 0
    names = [x[0] for x in child.seen]
    assert names.index("gate") + 1 == names.index("stamp") < names.index("work")
    assert [x for x in child.seen if x[0] == "stamp"] == [
        ("stamp", "gate_passed", {"generation": 5}), ("stamp", "validation_passed", {"generation": 5})]
    out, err = capsys.readouterr()
    assert [(s.phase, s.generation) for s in parse_stamps(err)] == [("gate_passed", 5), ("validation_passed", 5)]
    assert out == 'VO_ADMITTED\n{"ok": 1}\n'
