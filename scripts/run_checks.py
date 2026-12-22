"""The checks of a run that is described by a table (scripts/run_table.py), in place of a module of its own such as vp_checks.py.

``Checks`` offers the names that the shared supervisor, child and panel ask of such a module. What is general in VP's module is
called from there; what follows from the table is here. ``RunPhase`` is VP's audit of a generation with the limits of its line.

Every expectation comes from what a line realises: the base line's settings, the run's change, the line's own. The base line's
settings are the table's claim, and the claim of the run compares them with the parent's sealed manifests. CPU only.
"""

from __future__ import annotations

import contextlib
import json
import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scripts import hard_starts, run_table, start_proofs, vn_checks, vo_checks, vp_checks, vp_proofs
from scripts.run_table import TRAIN, VALUE_TARGET, Table, result_only
from scripts.tied_matches import SF_SHA
from scripts.tied_phase_checks import require
from scripts.tied_prepare import check, read, sha
from scripts.vp_checks import OFF, VpPhase

SHARED_SPARE_MIB = 4096  # free GPU memory beside a foreign job, above what the collect's own check demands


def card_mib() -> int:
    """The GPU's whole memory, as the gate asks for the free part of it; of several cards the smallest."""
    from chess_anti_engine.utils import gpu_gate

    return min(gpu_gate._int_lines(gpu_gate._run_smi(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]), "memory.total"))


def last_positions(book: Path, most: int) -> list[str]:
    """Where the first ``most`` openings of a panel's book end, read as its match reads them."""
    from scripts.bt4_node_odds_match import load_openings

    try:
        return [board.epd() for _, _, board in load_openings(book, 0, most)]
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"VTP fork: {book.name} is no list of openings that the panel's match can read: {type(exc).__name__}: {exc}") from exc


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
        """The lines as VO's and VP's tables hold them: the source, the count and the line's own change, with what follows from it:
        where the collect finds the list of hard starts, and whether its rows learn from the result alone."""
        out = {}
        for x, line in self.t.lines.items():
            collect = {k: y for k, y in line.change.items() if k not in TRAIN}
            if "start_share" in collect:
                collect["start_lines"] = hard_starts.TEMPLATE if collect["start_share"] else ""
            train = {k: y for k, y in line.change.items() if k in TRAIN}
            if result_only(line.settings) is not result_only(self.t.base):
                train["start_rows_result_only"] = result_only(line.settings)
            out[x] = vo_checks.row(self.PARENT_LINE, line.n, collect=collect, recorded=vp_checks.recorded(collect), train=train)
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
        own, learn = vp_checks.line_settings(line, collect, train, self)
        return own, {k: x for k, x in learn.items() if k != "start_rows_result_only" or x}  # a manifest leaves it out when off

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
        self._limits_admit_the_base(bound)
        hours = self._ends_in_time(bound, end)
        self._openings(bank, d)
        return {"kind": self.PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"],
                "main_line": d["next_main_line"], "chosen_by": self.t.chosen_by, "unread_arms": d["unread_arms"], "origin": bound["base"],
                "revision": pst["revision"], "train_jsonl": bound["train_jsonl"], "train_sha256": bound["train_sha256"],
                "syzygy": bound["syzygy"], "hours": hours, "lines": {x: dict(bound) for x in table}}

    def _base_as_claimed(self, bound: dict) -> None:
        """The base line's settings, and the probe of its drift reading, are what the table says."""
        gen = Path(bound["loop"]) / f"gen_{bound['base']:04d}"
        recorded = {k: x for part in ("collect", "train") for k, x in read(gen / part / "manifest.json")["config"]["settings"].items()}
        want = {**self.t.base, **VALUE_TARGET, "start_lines": hard_starts.TEMPLATE if self.t.base["start_share"] else ""}
        realised = {k: recorded.get(k, OFF.get(k)) for k in want}
        other = {k: f"{realised[k]} and not {x}" for k, x in want.items() if realised[k] != x}
        check(not other, f"base_settings: {self.PARENT_KIND}'s line {self.PARENT_LINE} recorded {other}")
        if self.t.drift is not None:
            import numpy as np

            probe = Path(bound["loop"]) / "probe.npz"
            check(sha(probe) == self.t.drift.probe, "value_drift.probe is not the base line's probe file")
            with np.load(probe) as z:
                held = len(z["x"])
            check(self.t.drift.positions <= held, f"value_drift.positions: {self.t.drift.positions}, and the probe holds {held}")

    def _limits_admit_the_base(self, bound: dict) -> None:
        """The base line's last generation passes the limits of every line that repeats its settings: the control's first of all,
        unless the run changes a setting for every line. Limits it does not pass would reject the control's first generation, and
        with it the run. The limits of a line with other settings were measured elsewhere and are not tried here."""
        last = Path(bound["loop"]) / f"gen_{bound['base']:04d}"
        train = read(last / "train/manifest.json")
        for x, line in self.t.lines.items():
            if any(line.settings[k] != y for k, y in self.t.base.items() if k not in TRAIN):
                continue  # it searches otherwise, and its limits were measured elsewhere
            try:
                vp_proofs.visits_shown(x, last / "collect", line.settings["sims"], line.limits)
                if line.mix > 0 and not line.apart:
                    window = [last.with_name(f"gen_{bound['base'] - 1:04d}") / "collect", last / "collect"]
                    vp_proofs.value_mix_shown(x, line.mix, train["summary"], window, train["config"]["settings"]["holdout_frac"], line.limits,
                                              result_only=result_only(self.t.base))
            except ValueError as exc:
                raise ValueError(f"VTP fork: line {x}: its limits refuse the base line's last generation, which has its settings: {exc}") from exc

    def _ends_in_time(self, bound: dict, end: dict) -> dict[str, float]:
        """The hours that the generations take, by the base line's sealed jobs, beside those after which the supervisor ends a run for
        good. ``least`` is reckoned low, so that only what cannot be is refused: a line that searches deeper at the base line's
        time, a shallower one at its share of it. ``likely`` refuses nothing: the collect's part of the base line's time grows
        with the evaluator's calls that the line's limits expect of its searches, at the middle of their band."""
        from scripts.vn_control import BUDGET_S

        took = statistics.median(j["ns"] for j in end["jobs"] if j["code"] == 0 and j["name"].startswith(f"{self.PARENT_LINE}-")) / 1e9
        last = Path(bound["loop"]) / f"gen_{bound['base']:04d}/collect/stats.json"
        collect = min(took, read(last)["active_seconds"])
        least = likely = 0.0
        for x in self.t.lines.values():
            searches = [x.settings[k] / self.t.base[k] for k in ("sims", "fast_sims")]
            least += x.n * took * min(1.0, *searches)
            likely += x.n * (took - collect + collect * (statistics.mean(x.calls) if any(k != 1 for k in searches) else 1.0))
        check(least <= BUDGET_S, f"lines: {sum(x.n for x in self.t.lines.values())} generations take at least {least / 3600:.0f} h at the "
                                 f"{took / 60:.1f} min of the base line's, and the run ends for good after {BUDGET_S // 3600} h")
        return {"least": round(least / 3600, 1), "likely": round(likely / 3600, 1), "ends_for_good": BUDGET_S / 3600}

    @staticmethod
    def say_hours(parent: dict) -> None:
        """At the claim and before the permit is written, on stderr: what the run will take, beside the hours it has."""
        h = parent["hours"]
        over = " THE LIKELY TIME IS LONGER THAN THAT: the run would not reach its panel." if h["likely"] > h["ends_for_good"] else ""
        print(f"the generations take at least {h['least']:.0f} h and likely about {h['likely']:.0f} h; the run ends for good after "
              f"{h['ends_for_good']:.0f} h.{over}", file=sys.stderr, flush=True)

    def _openings(self, bank: Path, d: dict) -> None:
        """The panel's openings are there, enough of them, each once, and none that the parent's panel had in its book."""
        name, digest = self.t.book
        path = bank / name
        check(path.is_file() and sha(path) == digest, f"panel.book: {name} in the bank is not the registered file")
        need = 100 * (max(self.t.pilot_chunks) + 1)
        check(len(path.read_text().splitlines()) >= need, f"panel.book holds fewer than the {need} openings that the pilot reaches")
        ends, theirs = last_positions(path, need), bank / d["openings"][0]
        check(len(set(ends)) == need, f"panel.book: {need - len(set(ends))} of its first {need} openings end where another one does")
        check(theirs.is_file() and sha(theirs) == d["openings"][1], f"the book of the parent's panel, {d['openings'][0]}, is not in the bank")
        shared = set(ends) & set(last_positions(theirs, len(theirs.read_text().splitlines())))
        check(not shared, f"panel.book: {len(shared)} of its openings are in the book of the parent's panel, which chose the base line")

    def settings_round_trip(self, parent: dict, table: dict[str, dict]) -> None:
        """VP's: the classes of this revision record every line's settings, and they give the value target of the table."""
        vp_checks.settings_round_trip(parent, table, self)

    def collect_needs_mib(self, parent: dict, table: dict[str, dict]) -> dict[str, float]:
        """The GPU memory that the collect's own check demands of each line."""
        from chess_anti_engine.simple_rl import collect

        need = {}
        for x, p in parent["lines"].items():
            c = read(Path(p["loop"]) / f"gen_{p['base']:04d}/collect/manifest.json")["config"]["settings"]
            own = collect.CollectSettings(**self.line_settings(table[x], c, {})[0])
            need[x] = collect.vram_settings_detail(own)["need_gib"] * 1024
        return need

    def shared_need_mib(self, parent: dict, table: dict[str, dict]) -> int:
        """Free GPU memory a job needs beside a foreign one: the most that the collect demands of a line, and spare. With less a
        job would pass the gate and be refused by the collect."""
        return round(max(self.collect_needs_mib(parent, table).values())) + SHARED_SPARE_MIB

    def fits_the_card(self, parent: dict, table: dict[str, dict]) -> None:
        """Every line's collect can run on this GPU with nothing beside it: the collect's own demand and its own limit. One that
        cannot would pause the run once and then end it, with all its lines."""
        from chess_anti_engine.simple_rl.collect import VRAM_USABLE_FRACTION

        usable = VRAM_USABLE_FRACTION * card_mib()
        over = {x: f"{need / 1024:.1f} GiB with {self.t.lines[x].settings['collect_procs']} processes at {self.t.lines[x].settings['sims']} searches"
                for x, need in self.collect_needs_mib(parent, table).items() if need > usable}
        check(not over, f"the collect can use {usable / 1024:.1f} GiB of this GPU, and these lines need more: {over}")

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

    def lists(self, start: dict, line: str, loop: Path, collect: dict) -> hard_starts.Lists | None:
        """What makes and checks the lists of a line with hard starts; None for every other line. ``collect``: its settings, whose
        Stockfish and tablebases are the panel's own binary and the loop's own tables."""
        if not self.t.lines[line].starts:
            return None
        assert self.t.hard_starts is not None
        return hard_starts.Lists(loop=loop, book=Path(start["train_jsonl"]), engine=collect["sf_path"], engine_sha256=SF_SHA,
                                 syzygy=collect["syzygy"] or "", wanted=self.t.lines[line].starts, games=self.t.hard_starts.games,
                                 procs=self.t.hard_starts.processes)


class RunPhase(VpPhase):
    """VP's generation audit under a table: what a line must show follows from what it realises."""

    SCHEMA = "RUN_PHASE_V1"

    def __init__(self, run: Path, line: str, generation: int, checks: Checks) -> None:
        self._checks = checks  # the inherited audit asks for it at once
        super().__init__(run, line, generation)
        own = checks.t.lines[line]
        self.mix, self.limits, self.band, self.apart = own.mix, own.limits, own.calls, own.apart
        self.lists = checks.lists(self.start, line, self.loop, self.collect)
        self.last = vn_checks.fork(self.start, line) + own.n

    def checks(self) -> Any:
        return self._checks

    # A line with hard starts (scripts/hard_starts.py)
    def before_collect(self) -> None:
        if self.lists is not None:
            print("hard starts " + json.dumps(self.lists.make(self.g), sort_keys=True), flush=True)

    def beside_collect(self) -> contextlib.AbstractContextManager[None]:
        """The last generation of the line searches for no list: no job of this run would play it."""
        return contextlib.nullcontext() if self.lists is None or self.g == self.last else self.lists.beside(self.g)

    def check_parent(self) -> None:
        """Also the seal of what this generation's list is made from: the search beside the one before."""
        super().check_parent()
        if self.lists is not None and self.g > vn_checks.fork(self.start, self.line) + 1:
            require(read(self.prev / "phase.json")["starts"] == start_proofs.sealed(self.prev), "previous starts seal")

    def collect_check(self) -> dict:
        games = super().collect_check()
        if self.lists is not None:
            control = self._checks.CONTROL
            beside = None if self.line == control else self.run / control / f"loop/gen_{self.g:04d}/collect"  # sealed first in the round
            self.collected["starts"] = start_proofs.starts_shown(
                self.line, self.lists, self.g, beside, weighting=self.train["value_game_weighting"], holdout_frac=self.train["holdout_frac"])
        return games

    def receipt(self, gate: float | None) -> dict:
        out = super().receipt(gate)
        return out if self.lists is None else {**out, "starts": start_proofs.sealed(self.d)}

