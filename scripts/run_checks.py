"""The checks of a run that is described by a table (scripts/run_table.py), in place of a module of its own such as vp_checks.py.

``Checks`` offers the names that the shared supervisor, child and panel ask of such a module. What is general in VP's module is
called from there; what follows from the table is here. ``RunPhase`` is VP's audit of a generation with the limits of its line.

Every expectation comes from what a line realises: the base line's settings, the run's change, the line's own. The base line's
settings are the table's claim, and the claim of the run compares them with the parent's sealed manifests. CPU only.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scripts import run_table, vn_checks, vo_checks, vp_checks
from scripts.run_table import TRAIN, VALUE_TARGET, Table
from scripts.tied_phase_checks import require
from scripts.tied_prepare import check, read, sha
from scripts.vp_checks import OFF, VpPhase

SHARED_SPARE_MIB = 4096  # free GPU memory beside a foreign job, above what the collect's own check demands


def of_parent(kind: str) -> Any:
    """The checks of a sealed run that a table can continue: VP, or a run with a table."""
    return vp_checks if kind == vp_checks.RUN_PREFIX else Checks(run_table.load(kind))


def of_run(run: Path) -> Checks:
    """The checks of the run in this directory, whose name begins with its table's."""
    return Checks(run_table.load(run.name.partition("-")[0]))


class Checks:
    GATE_PASSES = vp_checks.GATE_PASSES
    CARRY_GAMES = vp_checks.CARRY_GAMES
    SKIP_RESUME_FILES = vp_checks.SKIP_RESUME_FILES
    boundary_carry = staticmethod(vp_checks.boundary_carry)
    lineage_bytes = staticmethod(vp_checks.lineage_bytes)
    unused_draws = staticmethod(vp_checks.unused_draws)
    rate = staticmethod(vp_checks.rate)

    def __init__(self, table: dict) -> None:
        t = self.t = Table(table)
        self.RUN_PREFIX, self.CONTROL, self.LINES = t.name, t.control, tuple(t.lines)
        self.PARENT_KIND, self.PARENT_LINE = t.parent_kind, t.parent_line
        self.SMOKE_WAIVED = t.smoke_waived
        self.LIMITS = SimpleNamespace(  # the run's, by the names of scripts/vp_values.py; a line's own are RunPhase's
            RUN_COLLECT=t.run_change, SMOKE_WAIVED=t.smoke_waived, DISK_FLOOR_GIB=t.disk_floor_gib, CLAIM_MIN_GIB=t.claim_min_gib,
            **({} if t.drift is None else {"DRIFT_POSITIONS": t.drift.positions, "DRIFT_PROBE": t.drift.probe}))
        self.definition = {"name": t.name, "sha256": t.digest}

    # ── The lines ──

    def roster(self) -> dict[str, dict]:
        """The lines as VO's and VP's tables hold them: the source, the count and the line's own change."""
        out = {}
        for x, line in self.t.lines.items():
            collect = {k: y for k, y in line.change.items() if k not in TRAIN}
            out[x] = vo_checks.row(self.PARENT_LINE, line.n, collect=collect, recorded=vp_checks.recorded(collect),
                                   train={k: y for k, y in line.change.items() if k in TRAIN})
        return out

    def admissible(self, table: dict[str, dict]) -> bool:
        return table == self.roster()  # what a table may say is run_table's

    def schedule(self, table: dict[str, dict], bases: dict[str, int]) -> list[tuple[str, int]]:
        """VO's order (vo_checks.interleave)."""
        require(self.admissible(table) and set(bases) == set(table), "lines table")
        return vo_checks.interleave(table, bases, table[self.CONTROL]["n"])

    def mix_wanted(self, line: str, _row: dict) -> float:
        return self.t.lines[line].mix

    def line_settings(self, line: dict, collect: dict, train: dict) -> tuple[dict, dict]:
        return vp_checks.line_settings(line, collect, train, self)

    def expected_dataclasses(self, line: dict, parent: dict) -> dict:
        return vp_checks.expected_dataclasses(line, parent, self)

    def drift_limits(self, _si: dict) -> dict[str, float | None]:
        """The lines whose value drift is read, each with its stop; None: read, and stops nothing. The control's is read beside
        any other."""
        if self.t.drift is None:
            return {}
        return {x: line.drift_max for x, line in self.t.lines.items() if x == self.CONTROL or line.mix > 0}

    # ── The claim ──

    def parent_boundary(self, p: dict, bank: Path, table: dict[str, dict], recount: Any) -> dict:
        """Authenticate the permitted parent (a sealed run and its panel's decision) and return, per line of this run, the
        boundary it forks: the last generation of the line that the table names, for every one. ``recount``: the parent's
        decision from the cells of its panel (run_control.recount_decision)."""
        require(self.admissible(table), "lines table")
        run, line = Path(str(p.get("run"))), self.PARENT_LINE
        check(os.path.lexists(run / "end.json"), f"{run.name} has no end seal: it stopped for good or is not finished. A table continues "
                                                 "sealed runs only; another boundary needs code of its own")
        checks = of_parent(self.PARENT_KIND)
        run, end, pst, decision = vo_checks.sealed_parent(p, self.PARENT_KIND, checks.registered)
        d = recount(run, bank, decision, p["end_sha256"], self.PARENT_KIND)
        if self.t.chosen_by == "rule":
            check(d["next_main_line"] == line, f"the decision of {run.name} names {d['next_main_line']} as the next main line, not {line}")
        else:
            check(line in d["owner_decides"], f"the decision of {run.name} leaves {d['owner_decides'] or 'no line'} to the owner, not {line}")
        bound = vp_checks.line_boundary(run, pst, end, line, checks)
        self._base_as_claimed(bound)
        self._openings(bank, d)
        return {"kind": self.PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"],
                "main_line": d["next_main_line"], "chosen_by": self.t.chosen_by, "unread_arms": d["unread_arms"], "origin": bound["base"],
                "revision": pst["revision"], "train_jsonl": bound["train_jsonl"], "train_sha256": bound["train_sha256"],
                "syzygy": bound["syzygy"], "lines": {x: dict(bound) for x in table}}

    def _base_as_claimed(self, bound: dict) -> None:
        """The base line's settings, and the probe of its drift reading, are what the table says."""
        gen = Path(bound["loop"]) / f"gen_{bound['base']:04d}"
        recorded = {k: x for part in ("collect", "train") for k, x in read(gen / part / "manifest.json")["config"]["settings"].items()}
        want = {**self.t.base, **VALUE_TARGET}
        realised = {k: recorded.get(k, OFF.get(k)) for k in want}
        other = {k: f"{realised[k]} and not {x}" for k, x in want.items() if realised[k] != x}
        check(not other, f"base_settings: {self.PARENT_KIND}'s line {self.PARENT_LINE} recorded {other}")
        if self.t.drift is not None:
            check(sha(Path(bound["loop"]) / "probe.npz") == self.t.drift.probe, "value_drift.probe is not the base line's probe file")

    def _openings(self, bank: Path, d: dict) -> None:
        """The panel's openings are there, enough of them, and new."""
        name, digest = self.t.book
        path = bank / name
        check(path.is_file() and sha(path) == digest, f"panel.book: {name} in the bank is not the registered file")
        need = 100 * (max(self.t.pilot_chunks) + 1)
        check(len(path.read_text().splitlines()) >= need, f"panel.book holds fewer than the {need} openings that the pilot reaches")
        check(d["openings"][1] != digest, "panel.book: the parent's panel, which chose the base line, played the same openings")

    def settings_round_trip(self, parent: dict, table: dict[str, dict]) -> None:
        """VP's: the classes of this revision record every line's settings, and they give the value target of the table."""
        vp_checks.settings_round_trip(parent, table, self)

    def shared_need_mib(self, parent: dict, table: dict[str, dict]) -> int:
        """Free GPU memory a job needs beside a foreign one: the most that the collect's own check demands of a line, and spare.
        With less a job would pass the gate and be refused by the collect."""
        from chess_anti_engine.simple_rl import collect

        need = []
        for x, p in parent["lines"].items():
            c = read(Path(p["loop"]) / f"gen_{p['base']:04d}/collect/manifest.json")["config"]["settings"]
            own = collect.CollectSettings(**self.line_settings(table[x], c, {})[0])
            need.append(collect.vram_settings_detail(own)["need_gib"] * 1024)
        return round(max(need)) + SHARED_SPARE_MIB

    # ── The run ──

    def registered(self, si: dict) -> bool:
        """The start record holds this table and its lines over the parent's boundary."""
        return si.get("definition") == self.definition and vp_checks.registered(si, self)

    def prepare(self, run: Path, ready=lambda: None) -> dict:
        return vn_checks.prepare(run, ready, self.registered)

    def verify_prepared(self, run: Path, *, quick: bool = False) -> dict:
        return vn_checks.verify_prepared(run, quick=quick, table=self.registered)

    def phase(self, run: Path, line: str, generation: int) -> RunPhase:
        return RunPhase(run, line, generation, self)

    def check_generation(self, run: Path, line: str, generation: int) -> dict:
        """Recheck one sealed generation: parent, collect, train (the line's proofs included) and receipt."""
        phase = self.phase(run, line, generation)
        phase.check_parent()
        result = phase.train_check(phase.collect_check())
        require(read(phase.d / "phase.json") == phase.receipt(None), "phase receipt")
        return result


class RunPhase(VpPhase):
    """VP's generation audit under a table: what a line must show follows from what it realises."""

    SCHEMA = "RUN_PHASE_V1"

    def __init__(self, run: Path, line: str, generation: int, checks: Checks) -> None:
        self._checks = checks  # the inherited audit asks for it at once
        super().__init__(run, line, generation)
        own = checks.t.lines[line]
        self.mix, self.limits, self.band, self.apart = own.mix, own.limits, own.calls, own.apart

    def checks(self) -> Any:
        return self._checks

