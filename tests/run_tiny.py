"""Three example tables, one for each line of VP that can become the next base, and a tiny run of each on the CPU: continued from
the sealed tiny VP run of tests/vp_tiny.py by the table's own supervisor, with the real claim and the real phase code as its child.

Replaced beside vp_tiny's replacements: the recount of the parent's decision (its panel was not played), the native pin, the
identity collect, and the record's file. The tables' limits are those a few hundred rows hold.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import chess

from scripts import rl_run_phase, rl_vn_phase, run_ahead, run_chain, run_checks, run_control, run_table, vm_checks, vm_control, vn_control, vp_values
from scripts.tied_prepare import sha, write
from tests import vp_tiny

BASE_A = {"sims": 100, "fast_sims": 16, "collect_procs": 1, "gumbel_leaf_cache_entries": 0, "resign_threshold": -0.93,
          "value_search_weight": 0.0}
BASE_B = {**BASE_A, "value_search_weight": 1.0}
BASE_H = {**BASE_A, "sims": 200, "fast_sims": 32, "collect_procs": 4}
DEEPER = {"sims": 200, "fast_sims": 32, "collect_procs": 4}
BLEND = {"value_search_weight": 1.0}
VALUE = {"search_seen_min": 0.98, "survivor_min": 0.9, "fallback_max": 0.1, "target_apart": 0.05, "target_apart_min": 0.5}
RECORD = "docs/experiments/2026-12-31-example.md"


def _book(most: int) -> str:
    """Openings of three plies that end in different positions."""
    rows, seen, start = [], set(), chess.Board()
    for one in start.legal_moves:
        for two in _after(start, one).legal_moves:
            board = _after(start, one, two)
            for three in list(board.legal_moves)[::2]:
                end = _after(board, three).epd()
                if end not in seen and len(rows) < most:
                    seen.add(end)
                    rows.append(json.dumps({"id": f"o{len(rows)}", "line": f"{chess.STARTING_FEN} | {one} {two} {three}"}))
    assert len(rows) == most
    return "\n".join(rows) + "\n"


def _after(board: chess.Board, *moves: chess.Move) -> chess.Board:
    out = board.copy(stack=False)
    for m in moves:
        out.push(m)
    return out


BOOK, THEIRS = _book(1800), json.dumps({"id": "t", "line": f"{chess.STARTING_FEN} | e2e4 c7c5 g1f3 d7d6"}) + "\n"


def _line(base: dict, change: dict, n: int, calls: tuple[float, float], *, control: bool = False, **more: Any) -> dict:
    settings = {**base, **change}
    limits = {"measured_at": {"fork": dict(base), "line": settings}, "calls": {"least": calls[0], "most": calls[1]}, "full_visits_min": 0.95}
    if settings["value_search_weight"]:
        limits |= {"value": dict(VALUE)}
    if "value_search_weight" in change:
        limits |= {"loss_apart": 0.00001}
    if settings["value_search_weight"] and (not control or more.pop("stops_control", False)):
        limits |= {"value_drift_max": 0.9}
    return {"generations": n, "change": dict(change), "limits": limits, **({} if control else {"min_sealed": 1, "qualifies": "clear gain"}), **more}


def table(name: str, base_line: str, base: dict, lines: dict[str, dict], drift: dict | None, probe: str = "", book: str = "") -> dict:
    return {"name": name, "record": RECORD, "smoke_waived": True, "parent": {"kind": "VP", "line": base_line, "chosen_by": "rule"},
            "base_settings": dict(base), "run_change": {}, "chain": None, "control": "C", "lines": lines,
            "value_drift": None if drift is None else {"positions": 16, "probe": probe or "0" * 64, **drift},
            "disk": {"floor_gib": 40, "claim_min_gib": 120},
            "panel": {"book": {"file": "openings/next.jsonl", "sha256": book or hashlib.sha256(BOOK.encode()).hexdigest()}, "ladder": ["n512", "n768", "n1024", "n1536"],
                      "start_rungs": {"100": "n768", "256": "n1024"}, "pilot_chunks": [16, 17], "order": [x for x in lines if x != "C"]}}


def after_a(probe: str = "", book: str = "", n: tuple[int, int, int] = (1, 1, 1)) -> dict:
    """A stays the main line: both of VP's levers again."""
    return table("WA", "A", BASE_A, {"C": _line(BASE_A, {}, n[0], (0.8, 1.25), control=True), "D": _line(BASE_A, DEEPER, n[1], (1.25, 3.0)),
                                     "E": _line(BASE_A, BLEND, n[2], (0.8, 1.25), qualifies="point")}, {"stops_control": False}, probe, book)


def after_b(probe: str = "", book: str = "", n: tuple[int, int] = (2, 1), stops: bool = True) -> dict:
    """B is the main line: the control carries the blend and changes nothing."""
    return table("WB", "B", BASE_B, {"C": _line(BASE_B, {}, n[0], (0.8, 1.25), control=True, stops_control=stops), "D": _line(BASE_B, DEEPER, n[1], (1.25, 3.0))},
                 {"stops_control": stops}, probe, book)


def after_h(probe: str = "", book: str = "", n: tuple[int, int] = (1, 1)) -> dict:
    """H is the main line: the control searches 200 deep, and the blend is tried on top."""
    out = table("WH", "H", BASE_H, {"C": _line(BASE_H, {}, n[0], (0.8, 1.25), control=True), "E": _line(BASE_H, BLEND, n[1], (0.8, 1.25))},
                {"stops_control": False}, probe, book)
    out["lines"]["E"]["limits"]["value"]["target_apart_min"] = 0.2  # the tiny net's deeper searches often find the outcome: 39 % apart
    return out


def a_chain(probe: str = "", n: int = 2, readings: tuple[tuple[int, float], ...] = (), base: dict | None = None, line: str = "A") -> dict:
    """One line that goes on over three links of ``n`` generations: VP's A, or B with its blend."""
    base = base or BASE_A
    drift = {"stops_control": True} if base["value_search_weight"] else None
    out = table("LL", line, base, {line: _line(base, {}, n, (0.8, 1.25), control=True, **({} if drift is None else {"stops_control": True}))}, drift, probe)
    out["chain"] = {"links": 3, "days": 2, "readings": [{"generations": g, "least": least} for g, least in readings], "band": [0.45, 0.58]}
    return {**out, "control": line, "panel": {**out["panel"], "order": []}}


def _recounted(d: dict, last: bool) -> dict:
    """A decision as run_reading.recount gives it: a closing one only to a caller that asks for the ``last`` of a chain."""
    if "closing" in d and not last:
        raise ValueError("a closing reading lets no link start")
    return d


def inventory(src: Path, b: int) -> dict[str, str]:
    """The real inventory (vp_tiny's asks for every file and refuses none), without the 125-step snapshot that a tiny net has not."""
    snapshot = f"gen_{b:04d}/train/snapshots/step_125/snapshot.json"
    outputs = {k: v for k, v in vm_checks.TRAIN.items() if not k.startswith("snapshot")}
    with patch.object(vm_checks, "TRAIN", outputs), patch.object(vm_checks, "sha", lambda p: "" if str(p).endswith(snapshot) else sha(p)):
        items = vm_checks.inventory(src, b)
    del items[snapshot]
    return items


class around:
    """vp_tiny's replacements, and VP's probe as the tiny parent has it."""

    def __init__(self, vp: SimpleNamespace) -> None:
        self.held: list[Any] = [vp_tiny.replaced(), patch.object(vp_values, "DRIFT_PROBE", vp.probe)]

    def __enter__(self) -> None:
        for x in self.held:
            x.__enter__()

    def __exit__(self, *exc: Any) -> None:
        for x in reversed(self.held):
            x.__exit__(*exc)


@contextlib.contextmanager
def sealed_vp(root: Path) -> Generator[SimpleNamespace]:
    """The sealed tiny VP run: A and B two generations each, H one."""
    with vp_tiny.opened() as mp:
        loop, train_jsonl = vp_tiny.parent(root, mp)
        with vp_tiny.Walk(root / "walk", vp_tiny.boundary(loop, train_jsonl)) as w:
            assert w.start() == 0
        yield SimpleNamespace(run=w.run, probe=sha(w.run / "A/loop/probe.npz"), root=root)


def changed(table_: dict, path: tuple[str, ...], value: Any) -> dict:
    """The table with one value replaced; ``KeyError`` as the value removes it."""
    out = copy.deepcopy(table_)
    at = out
    for k in path[:-1]:
        at = at[k]
    if value is KeyError:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return out


def _child() -> int:
    """The child's own command, whose gate lets it pass and whose exit is a return."""
    with patch.object(rl_run_phase, "gate", lambda _run, share=True, identity=False: print(Walk.LOG, end="", flush=True)), \
            patch("chess_anti_engine.simple_rl.common.exit_after_durable_outputs", lambda _code: None):
        return rl_run_phase.main()


class Walk(vp_tiny.Walk):
    """The table's supervisor, from the sealed tiny VP run. ``decision``: what the parent's says other than that it names the table's line;
    ``known``: the tables of earlier runs."""

    LOG = 'gpu_gate: rl_run_phase: OK\nRUN_GPU {"foreign": [], "status": "OK"}\nRUN_ADMITTED\n'

    def __init__(self, tmp: Path, table_: dict, parent: Path, *,  # pyright: ignore[reportMissingSuperCall]
                 lost: tuple[str, ...] = (), child: Any = None, decision: dict | None = None, known: dict[str, dict] | None = None,
                 link: int | None = None, line_permit: dict | None = None, reading: dict | None = None) -> None:
        """``link``: its number in a chain, whose links share ``tmp``; ``line_permit``: what the line's permit says other than the
        table's own; ``reading``: the decision that the parent link's end called for, as its recount gives it."""
        tmp = tmp.resolve()
        self.table, self.run = table_, tmp / (f"{table_['name']}-20261231" if link is None else f"{table_['name']}-{link:02d}-20261231")
        self.launched, self.a, self.lost = [], {}, set(lost)
        self.command = run_control.Command()
        self.child = child or (lambda run, line, g: vp_tiny.produce(run, line, g, _child, run_control.PHASE))
        vsc, bank = tmp / "VSC", tmp / "bank"
        vsc.mkdir(parents=True, exist_ok=link is not None)
        (vsc / "end.json").write_text("{}")
        book = bank / "openings/next.jsonl"  # the example tables' own, whatever this one names
        book.parent.mkdir(parents=True, exist_ok=link is not None)
        book.write_text(BOOK)
        book.with_name("theirs.jsonl").write_text(THEIRS)
        self.permit = tmp / ("permit.json" if link is None else f"permit-{self.run.name}.json")
        d = bank / ("decision.json" if link is None else f"decision-{self.run.name}.json")
        if not d.exists():
            write(d, reading or {})
        more: dict[str, Any] = {}
        if link is not None:
            self.line_permit = tmp / f"line-{self.run.name}.json"
            chain = table_["chain"]
            write(self.line_permit, {"line": table_["name"], "table": run_table.Table(table_).digest, "revision": vp_tiny.REVISION["sha"], "folder": str(tmp),
                                     "links": chain["links"], "days": chain["days"], "skipped": [], "repinned": [], "goes_on_unread": [], **(line_permit or {})})
            more["line_permit"] = {"file": str(self.line_permit), "sha256": sha(self.line_permit)}
            if run_chain.named(parent.name)[1] is not None and reading is None:
                more["parent"] = {"run": str(parent), "end_sha256": sha(parent / "end.json"), "decision": None}
        write(self.permit, {"run": str(self.run), "bank": str(bank), "revision": vp_tiny.REVISION["sha"], "native": {}, "gpu_python": "/py", "vsc": str(vsc),
                            "parent": {"run": str(parent), "end_sha256": sha(parent / "end.json"), "decision": {"file": str(d), "sha256": sha(d)}}, **more})
        room = SimpleNamespace(total=2**50, used=0, free=2**50)
        said = {"next_main_line": table_["parent"]["line"], "owner_decides": [], "unread_arms": [],
                "openings": ["openings/theirs.jsonl", hashlib.sha256(THEIRS.encode()).hexdigest()], **(decision or {})}
        self.patches = [
            patch.object(run_table, "N_MIN", 1), patch.object(run_table, "load", lambda name: {**(known or {}), table_["name"]: table_}[name]),
            patch.object(run_table, "check_record", lambda *a: None), patch.object(run_checks, "card_mib", lambda: 32607),
            patch.object(run_control, "recount_decision", lambda run, bank, file, end, kind, last=False: _recounted(reading or said, last)),
            patch.object(vn_control.shutil, "disk_usage", lambda path: room), patch.object(vn_control, "mem_available_kib", lambda: 2**40),
            patch.object(vn_control, "VSC_NAME", "VSC"), patch.object(vn_control, "VSC_END", sha(vsc / "end.json")),
            patch.object(vn_control.tc, "source", lambda a: None), patch.object(vn_control.tc, "verify_actor", lambda *a: None),
            patch.object(vn_control, "identity_compare", lambda si: {"same": True, "differences": []}),
            patch.object(vn_control.Run, "launch", lambda run, *a: self.launch(run.si, *a)),  # below the table's own, which ends the audit first
            patch.object(rl_vn_phase, "_controls", lambda run, label: None)]
        if run_ahead.SETTING not in os.environ:  # a test of the parallel audit says how many, and gives its processes the tiny run's replacements
            self.patches.append(patch.dict(os.environ, {run_ahead.SETTING: "1"}))

    def __enter__(self):  # pyright: ignore[reportMissingSuperCall]
        for p in self.patches:
            p.start()
        try:
            self.a = self.command.authorization(self.permit, sha(self.permit))
        except BaseException:
            self.__exit__()
            raise
        return self

    def start(self) -> int:
        si = vn_control.start(self.a, os.getpid(), time.time_ns(), time.monotonic_ns(), vm_control.boot_id())
        return vn_control.open_run(si, self.command.canonical("run", str(self.permit), self.a["pin"]), self.command.Run)

    def resume(self) -> int:
        start = sha(self.run / "start.json")
        return vn_control.resume(self.a, start, self.command.canonical("resume", str(self.permit), self.a["pin"], start), self.command.Run)

    def recount(self) -> dict:
        return self.command.recount(self.a, sha(self.run / "end.json"))


