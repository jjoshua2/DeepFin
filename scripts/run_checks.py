"""The checks of a run that is described by a table (scripts/run_table.py), in place of a module of its own such as vp_checks.py.

``Checks`` offers the names that the shared supervisor, child and panel ask of such a module. What is general in VP's module is
called from there; what follows from the table is here. ``RunPhase`` is VP's audit of a generation with the limits of its line.

Every expectation comes from what a line realises: the base line's settings, the run's change, the line's own. The base line's
settings are the table's claim, and the claim of the run compares them with the parent's sealed manifests. CPU only.
"""

from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from scripts import run_block, run_chain, run_table, vn_checks, vo_checks, vp_checks, vp_proofs
from scripts.run_table import FORWARD, TRAIN, VALUE_TARGET, Table
from scripts.tied_phase_checks import require
from scripts.tied_prepare import check, read, sha
from scripts.vp_checks import OFF, VpPhase

SHARED_SPARE_MIB = 4096  # free GPU memory beside a foreign job, above what the collect's fit demands
# The same above the charge of players whose memory was measured. That check leaves 17% of the card free, 5,543 MiB of this one.
SHARED_SPARE_MEASURED_MIB = 6144
IDENTITY_NEED_MIB = vp_checks.SHARED_NEED_MIB  # of the identity collect, which plays VSC's games with six players of the loaded net in every run
# A training of the net whose players were measured (collect.compiled_players), alone on the card: nvidia-smi's memory.used above the idle card
# (docs/experiments/2026-12-23-nets-side-by-side.md, step 1). It is charged with the players' margin.
LEARN_STEP_MIB = 5020
# Of the machine's memory: a player of the line in play, which is more than one that waits takes (six were read at 18), and a job in its learn step (up to 6.6).
PLAYER_HOST_GIB = 3
LEARN_STEP_HOST_GIB = 7
# Players that begin early play to their end, with their rows in memory until the seal. There six of them alone took up to 29.8 GiB, where the two lines above allow 25
# (docs/experiments/2026-12-26-learner-beside-play.md).
EARLY_PLAY_HOST_GIB = 6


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


def net_of(start: dict, line: str, g: int) -> int:
    """The generation whose average plays generation ``g`` of a line that begins after ``base``: the one before, or, in a run whose table asks for
    ``block.older_net``, the one before that. It is ``base`` for the first two then, and for the first in any run. The number alone decides, and nothing that happened to
    the run: a generation that begins a block, or is played again after a stop, has the same net as one that was played early."""
    return max(g - (2 if run_block.older_net(start) else 1), vn_checks.fork(start, line))


def player_net(start: dict, loop: Path, line: str, g: int) -> dict:
    """The file of that net and its digest, as its generation sealed it, compared with the file."""
    gen = loop / f"gen_{net_of(start, line, g):04d}"
    path, manifest = gen / "train/model_avg.pt", gen / "train/manifest.json"
    if gen != loop / f"gen_{vn_checks.fork(start, line):04d}":  # the base's manifest is authenticated by the claim, and at every phase (VoPhase)
        require(read(gen / "phase.json")["train_sha"] == sha(manifest), f"the receipt of {gen.name} does not name its train manifest")
    digest = read(manifest)["outputs"]["model_avg"]["sha256"]
    require(sha(path) == digest, f"the average of {gen.name}, which plays generation {g}, is not the sealed one")
    return {"path": str(path), "sha256": digest}


def named_by_players(collect: Path) -> list[str]:
    """The digests of the nets that a sealed collect's players say they played. Each wrote its own reading of the file that it loaded into every one of its shards
    as it played; a shard is under the collect's sealed digest."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    out = set()
    for shard in vp_proofs._shards(collect):
        with open_shard_arrays(shard, lazy=True, validate=False) as (_, meta):  # its content is under the digest already
            out.add(str(meta.get("model_sha256")))
    return sorted(out)


def of_parent(kind: str) -> Any:
    """The checks of a sealed run that a table can continue: VP, a run with a table, or a link of its own line (``LL-03``)."""
    if kind == vp_checks.RUN_PREFIX:
        return vp_checks
    name, link = run_chain.named(kind)
    return Checks(run_table.load(name), link)


def of_run(run: Path) -> Checks:
    """The checks of the run in this directory, whose name begins with its table's."""
    name, link = run_chain.named(run.name)
    return Checks(run_table.load(name), link)


def nothing_left(player: dict) -> bool:
    """Whether a player was started again after all its games were played: then its net had nothing to answer, and its counts are 0."""
    return bool(player.get("resumes")) and player.get("games_this_attempt") == 0


def unread_left_out(line: str, stats: dict) -> dict:
    """What the players of a collect left out because nothing reads it; each has to have come to where it is left out."""
    left = [p["unread_dropped"] for p in stats["procs"]]
    require(all(x["turns"] > 0 or nothing_left(p) for x, p in zip(left, stats["procs"], strict=True)),
            f"line {line}: the players were to leave out what nothing reads, and what they left out is {left}")
    return stats["unread_dropped"]


def packed_rows_sent(line: str, stats: dict) -> int:
    """The rows that the nets of a collect were given packed, each player's counted where they went to its net, from its first game on."""
    sent = [p.get("packed_rows_run") for p in stats["procs"]]
    require(all(type(n) is int and (n > 0 or (n == 0 and nothing_left(p))) for n, p in zip(sent, stats["procs"], strict=True)) and stats.get("packed_rows_run") == sum(sent),
            f"line {line}: the players were to feed the net packed rows, and what they fed it is {sent}, together {stats.get('packed_rows_run')}")
    return sum(sent)


class Checks:
    GATE_PASSES = vp_checks.GATE_PASSES
    CARRY_GAMES = vp_checks.CARRY_GAMES
    SKIP_RESUME_FILES = vp_checks.SKIP_RESUME_FILES
    boundary_carry = staticmethod(vp_checks.boundary_carry)
    lineage_bytes = staticmethod(vp_checks.lineage_bytes)
    rate = staticmethod(vp_checks.rate)

    def __init__(self, table: dict, link: int | None = None) -> None:
        """``link``: the number of this link in a chain, None for a run that is not one of them."""
        t = self.t = Table(table)
        check((link is None) is (t.chain is None), f"a run of the table {t.name} is named {t.name}-{'' if t.chain is None else '<link>-'}<date>")
        self.link = link
        self.RUN_PREFIX, self.CONTROL, self.LINES = t.name if link is None else f"{t.name}-{link:02d}", t.control, tuple(t.lines)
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

    def unused_draws(self, parent: dict, table: dict[str, dict]) -> dict:
        """VO's, by the settings that the generations will have: the number of players, which a chain may change for all its links, is part of
        every player's seed."""
        return vo_checks.unused_draws(parent, {x: {**row, "collect": {**self.t.run_change, **row["collect"]}} for x, row in table.items()})

    def parent_boundary(self, p: dict, bank: Path, table: dict[str, dict], recount: Any) -> dict:
        """Authenticate the permitted parent (a sealed run and its panel's decision) and return, per line of this run, the
        boundary it forks: the last generation of the line that the table names, for every one. ``recount``: the parent's
        decision from the cells of its panel (run_control.recount_decision)."""
        require(self.admissible(table), "lines table")
        run, line = Path(str(p.get("run"))), self.PARENT_LINE
        check(os.path.lexists(run / "end.json"), f"{run.name} has no end seal: it stopped for good or is not finished. A table continues "
                                                 "sealed runs only; another boundary needs code of its own")
        if self.link is not None and run_chain.named(run.name)[0] == self.t.name:
            return self._after_a_link(p, bank, table, recount)
        checks = of_parent(self.PARENT_KIND)
        if self.t.chosen_by in ("continues", "anew"):
            if self.t.chosen_by == "continues":
                run_chain.goes_on(checks, self.t)
            return self._after_a_link(p, bank, table, recount, checks)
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
        chain = {} if self.link is None else {"chain": run_chain.begun(run, p["end_sha256"], line, bound["base"], pst["revision"], p["decision"])}
        return {"kind": self.PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"],
                "main_line": d["next_main_line"], "chosen_by": self.t.chosen_by, "unread_arms": d["unread_arms"],
                **self._from(bound, pst), "hours": hours, "lines": {x: dict(bound) for x in table}, **chain}

    @staticmethod
    def _from(bound: dict, pst: dict) -> dict:
        return {"origin": bound["base"], "revision": pst["revision"], "train_jsonl": bound["train_jsonl"], "train_sha256": bound["train_sha256"],
                "syzygy": bound["syzygy"]}

    def _after_a_link(self, p: dict, bank: Path, table: dict[str, dict], recount: Any, other: Checks | None = None) -> dict:
        """The boundary of a link that continues an earlier one: the last generation of its line, authenticated as any parent's, and
        the chain with that link added. A reading that is due there must be named, is recounted, and must not end the line.
        ``other``: the checks of that link when it is another table's, whose chain goes on here, or ended there: then this table's
        begins anew, and the last reading of the old one is named and recounted, whatever it was for."""
        check(set(p) == vo_checks.PARENT_FIELDS, "parent fields")
        name, line = run_chain.named(Path(p["run"]).name), self.CONTROL
        check(other is not None or (name[1] is not None and self.link is not None and name[1] < self.link), "a link continues an earlier one of its line")
        checks = other or Checks(self.t.table, name[1])
        run, end, sealed = vo_checks.sealed_run(p, checks.RUN_PREFIX, checks.registered)
        pst = run_chain.counted(sealed, run)
        chain = run_chain.grown(run, p["end_sha256"], line, pst, end)
        anew = other is not None and self.t.chosen_by == "anew"
        due = None if anew else run_chain.due(chain, self.t)
        at, given = f"at generation {run_chain.generation(chain)} ", p["decision"] is not None
        check(given or not anew, at + "a chain ended: the permit must name its last reading")
        check(anew or given is (due is not None), at + ("no reading is due, and the permit names a decision" if due is None
                                                       else f"reading {due + 1} is due: the permit must name its decision"))
        if due is not None or anew:
            check(isinstance(p["decision"], dict) and set(p["decision"]) == {"file", "sha256"}, "decision fields")
            file = Path(str(p["decision"]["file"]))
            check(file.is_absolute() and sha(file) == p["decision"]["sha256"], "decision digest")
            if anew:
                d = recount(run, bank, file, p["end_sha256"], checks.RUN_PREFIX, True)
                chain = run_chain.begun_anew(chain, checks.t, d, p["decision"], self.t)
            else:
                chain = run_chain.with_reading(chain, recount(run, bank, file, p["end_sha256"], checks.RUN_PREFIX), p["decision"])
        bound = vp_checks.line_boundary(run, pst, end, line, checks)
        self._base_as_claimed(bound, checks.t)
        self._limits_admit_the_base(bound)
        hours = self._ends_in_time(bound, end)
        self._openings(bank, None)
        return {"kind": checks.RUN_PREFIX, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"], "main_line": line,
                "chosen_by": "chain", "unread_arms": [], **self._from(bound, pst), "hours": hours, "lines": {x: dict(bound) for x in table},
                "chain": chain}

    def _base_as_claimed(self, bound: dict, made: Table | None = None) -> None:
        """The base line's settings, and the probe of its drift reading, are what the table says. ``made``: the table of the link that made
        the base line, when a chain goes on from it. The first link of a table names how the network runs whenever that, or how the base
        line ran it, is not the loaded net as it is: so no line changes it, or keeps it, without a word."""
        gen = Path(bound["loop"]) / f"gen_{bound['base']:04d}"
        recorded = {k: x for part in ("collect", "train") for k, x in read(gen / part / "manifest.json")["config"]["settings"].items()}
        want = {**self.t.base, **VALUE_TARGET}
        own = made is not None and made.digest == self.t.digest
        if own:  # an earlier link of its own already ran with the table's change
            want |= {k: x for k, x in self.t.run_change.items() if k in want}
        realised = {k: recorded.get(k, OFF.get(k)) for k in want}
        other = {k: f"{realised[k]} and not {x}" for k, x in want.items() if realised[k] != x}
        check(not other, f"base_settings: {self.PARENT_KIND}'s line {self.PARENT_LINE} recorded {other}")
        for k in FORWARD:
            is_, new = recorded.get(k, OFF[k]), self.t.run_change.get(k)
            check(made is None or is_ == made.run_change.get(k, OFF[k]), f"{k}: the base line recorded {is_}, and not what its own table says")
            due = is_ != OFF[k] or new not in (None, OFF[k])
            check(own or due is (new is not None), f"{k}: the base line recorded {is_}, and the table changes it to {new}")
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
                    vp_proofs.value_mix_shown(x, line.mix, train["summary"], window, train["config"]["settings"]["holdout_frac"], line.limits)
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

    def _openings(self, bank: Path, d: dict | None) -> None:
        """The panel's openings are there, enough of them, each once, and none that the parent's panel had in its book. ``d``: that
        panel's decision; None in a later link, whose book is the first one's."""
        name, digest = self.t.book
        path = bank / name
        check(path.is_file() and sha(path) == digest, f"panel.book: {name} in the bank is not the registered file")
        need = 100 * (max(self.t.pilot_chunks) + 1)
        check(len(path.read_text().splitlines()) >= need, f"panel.book holds fewer than the {need} openings that the pilot reaches")
        ends = last_positions(path, need)
        check(len(set(ends)) == need, f"panel.book: {need - len(set(ends))} of its first {need} openings end where another one does")
        if d is None:
            return
        theirs = bank / d["openings"][0]
        check(theirs.is_file() and sha(theirs) == d["openings"][1], f"the book of the parent's panel, {d['openings'][0]}, is not in the bank")
        shared = set(ends) & set(last_positions(theirs, len(theirs.read_text().splitlines())))
        check(not shared, f"panel.book: {len(shared)} of its openings are in the book of the parent's panel, which chose the base line")

    def settings_round_trip(self, parent: dict, table: dict[str, dict]) -> None:
        """VP's: the classes of this revision record every line's settings, and they give the value target of the table."""
        vp_checks.settings_round_trip(parent, table, self)

    def players(self, parent: dict, table: dict[str, dict]) -> dict[str, tuple[Any, Path]]:
        """Of each line: the settings of its collects, and the net that the first of them plays."""
        from chess_anti_engine.simple_rl import collect

        out = {}
        for x, p in parent["lines"].items():
            base = Path(p["loop"]) / f"gen_{p['base']:04d}"
            c = read(base / "collect/manifest.json")["config"]["settings"]
            out[x] = collect.CollectSettings(**self.line_settings(table[x], c, {})[0]), base / "train/model_avg.pt"
        return out

    def collect_needs_mib(self, parent: dict, table: dict[str, dict], net: bool = False) -> dict[str, float]:
        """The GPU memory that the collect's fit demands of each line. ``net``: what the collect itself will ask for, which knows the net and
        may have measured its players (``compiled_players``)."""
        from chess_anti_engine.simple_rl import collect

        return {x: (collect.players_need_gib(own, plays) if net else collect.vram_settings_detail(own)["need_gib"]) * 1024
                for x, (own, plays) in self.players(parent, table).items()}

    def players_ahead(self, parent: dict, table: dict[str, dict]) -> dict[str, float]:
        """For players that load while the generation before theirs learns (scripts/rl_run_block.py), of a chain's one line. ``held_mib``: what they hold
        on the card while they wait. ``free_mib``: what they and the learn step may take, with the margin that the collect puts on its players; with
        ``trainer_holds`` also what that learn step takes beforehand. ``usable_share``: of the card, the collect's own limit. ``host_gib``: the machine's memory
        that must be free before they start, so that the supervisor's own floor is still free beside them and the learn step, and with an older net until these
        players have played."""
        from chess_anti_engine.simple_rl import collect, held_memory, players_ahead
        from scripts.vn_control import MEMORY_KIB

        (own, plays), = self.players(parent, table).values()
        check(collect.compiled_players(own, plays), "block.players_ahead: the memory of these players, or of this net's learn step beside them, was never measured")
        older = run_block.older_net({"block": self.t.block})
        check(not older or players_ahead.can_begin_early(own),
              "block.older_net: only games that start at the book's openings, against itself, can begin before their job's turn, and the older net would be for nothing")
        c, k = collect.players_charge(own, plays), int(own.collect_procs)
        learns = LEARN_STEP_MIB + run_block.trainer_holds({"block": self.t.block}) * held_memory.HELD_MIB
        there = run_block.players_stay({"block": self.t.block})  # players that stay are asked for before each play, and hold what they loaded already
        return {"held_mib": round(k * c["per_proc_mib"]), "free_mib": round(c["safety"] * (k * c["per_proc_mib"] + learns)),
                "usable_share": collect.VRAM_USABLE_FRACTION, "host_gib": (MEMORY_KIB >> 20) + LEARN_STEP_HOST_GIB + (0 if there else k * PLAYER_HOST_GIB) + older * EARLY_PLAY_HOST_GIB}

    def shared_need_mib(self, parent: dict, table: dict[str, dict]) -> int:
        """Free GPU memory a job needs beside a foreign one: the most that the collect demands of a line, and spare. With less a
        job would pass the gate and be refused by the collect. The learn step in the same job takes less (4.7 GiB at its peak,
        docs/experiments/2026-12-18-rl-scratch-vk-katago-arms.md)."""
        fit, asks = (self.collect_needs_mib(parent, table, net=x) for x in (False, True))
        return max(round(need) + (SHARED_SPARE_MIB if need == fit[x] else SHARED_SPARE_MEASURED_MIB) for x, need in asks.items())

    def fits_the_card(self, parent: dict, table: dict[str, dict]) -> None:
        """Every line's collect can run on this GPU with nothing beside it: the collect's own demand and its own limit. One that
        cannot would pause the run once and then end it, with all its lines. So can players that load beside a learn step, on the card as the gate
        calls it idle."""
        from chess_anti_engine.simple_rl.collect import VRAM_USABLE_FRACTION
        from chess_anti_engine.utils.gpu_gate import memory_ceiling

        usable = VRAM_USABLE_FRACTION * card_mib()
        if (self.t.block or {}).get("players_ahead"):
            idle, need = memory_ceiling(Path.home())[0], self.players_ahead(parent, table)["free_mib"]
            check(idle + need <= usable, f"block.players_ahead: up to {idle} MiB of the idle card, and {need} for the players and the learn step beside them, "
                                         f"are more than the {usable:.0f} MiB of it that can be used")
        over = {x: f"{need / 1024:.1f} GiB with {self.t.lines[x].settings['collect_procs']} processes at {self.t.lines[x].settings['sims']} searches"
                for x, need in self.collect_needs_mib(parent, table, net=True).items() if need > usable}
        check(not over, f"the collect can use {usable / 1024:.1f} GiB of this GPU, and these lines need more: {over}")

    # ── The run ──

    def registered(self, si: dict) -> bool:
        """The start record holds this table and its lines over the parent's boundary, and a link's holds the chain before it."""
        return (si.get("definition") == self.definition and si.get("block") == self.t.block and si.get("seal_beside_ends", False) is self.t.seal_beside_ends
                and ("players_ahead" in si) is bool((self.t.block or {}).get("players_ahead")) and ("chain" in si["parent"]) is (self.link is not None)
                and Path(si["run"]).name.startswith(f"{self.RUN_PREFIX}-") and vp_checks.registered(si, self))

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

    def actor(self) -> dict:
        return player_net(self.start, self.loop, self.line, self.g) if run_block.older_net(self.start) else super().actor()

    def train_check(self, games: dict) -> dict:
        """VP's. And that every player whose rows were sealed before it had ended did end without an error, which today's collect sees before it seals. And what the
        trainer says of the memory that it took beforehand."""
        if run_block.seals_beside_ends(self.start):
            self.players_came_to_their_end()
        out = super().train_check(games)
        if (held := self.held_by_the_trainer()) is not None:
            out["lever"]["trainer_holds"] = held
        if (rest := self.card_rested()) is not None:
            out["lever"]["card_rest"] = rest
        return out

    def card_rested(self) -> dict | None:
        """That the card had its whole rest before this generation's trainer if the run asks for that, that the trainer waited so much longer as it asks for too, and that no rest is spoken
        of if it asks for none. What the trainer says is compared with the records of those who worked before it: the players, and the learn step beside them."""
        said, asked, later = read(self.d / "train/metrics.json")["summary"].get("card_rest", {}), run_block.rest_s(self.start), run_block.trainer_later_s(self.start)
        if not asked:
            require(not said, f"line {self.line}: the card rested before the trainer of generation {self.g}, which the run does not ask for: {said}")
            return None
        who = f"line {self.line}: the trainer of generation {self.g}"
        require(said.get("asked_s") == asked and said.get("trainer_later_s") == later,
                f"{who} was to let the card rest for {asked} s and to wait {later} s longer than the players, and its record says {said or 'nothing'}")
        last = self.last_work()
        require(abs(said["last_work"] - last) < 1e-3, f"{who} says that the last work before it was at {said['last_work']}, and by the records it was at {last}")
        after, told = said["trainer_began"] - last, said["players_told"]
        require(after >= asked + later - run_block.REST_CLOCK_S, f"{who} began {after:.1f} s after the last work on the card, and {asked + later} s were asked for")
        require(told is None or said["trainer_began"] - told >= later - run_block.REST_CLOCK_S,
                f"{who} began {said['trainer_began'] - (told or 0):.1f} s after the players had been given the next generation, and {later} s were asked for")
        return {"trainer_after_s": round(after, 1), "waited_s": round(said["waited_s"], 1)}

    def last_work(self) -> float:
        """When somebody last gave the card work before this generation's trainer: its players, or the learn step beside them, which a run without a rest does not say."""
        before = self.rest_before()
        return max([run_block.ended(p) for p in read(self.d / "collect/stats.json")["procs"]] + ([] if before is None else [before["trainer_left"]]))

    def rest_before(self) -> dict | None:
        """What the generation before says of its rest. None: it was made by a run that asked for none."""
        here = self.g - 1 > vn_checks.fork(self.start, self.line)
        path = self.prev / "train/metrics.json"
        said = read(path)["summary"].get("card_rest") if here or path.is_file() else None
        require(said is not None or not here, f"line {self.line}: the record of generation {self.g - 1} says nothing of a rest of the card")
        return said

    def players_rested(self, stats: dict) -> None:
        """The same of the players: none of them began within the rest that followed the generation before. They say themselves when they did. And the trainer of that one knew of each who
        began before it, so that it has waited for as long as asked after them."""
        if (asked := run_block.rest_s(self.start)) and (before := self.rest_before()) is not None:
            first = min(p["started_at"] for p in stats["procs"])
            after, ahead = first - before["last_work"], before["trainer_began"] - first
            require(after >= before["asked_s"] - run_block.REST_CLOCK_S,
                    f"line {self.line}: a player of generation {self.g} began {after:.1f} s after the last work of the one before, and {before['asked_s']:g} s of rest were asked for")
            require(ahead <= run_block.REST_CLOCK_S or before["players_told"] is not None,
                    f"line {self.line}: a player of generation {self.g} began {ahead:.1f} s before the trainer of the one before, which says that nobody had been given that generation")
            self.collected["card_rest"] = {"asked_s": asked, "players_after_s": round(after, 1), **({"trainer_after_players_s": round(ahead, 1)} if ahead > 0 else {})}

    def players_came_to_their_end(self) -> None:
        """Each ended with 0, or, where they stay for the next generation, has said that it is idle after this one."""
        plays = read(self.d / "collect/stats.json").get("stays", {}).get("plays")
        if plays is None:
            codes = read(self.d / "collect" / run_block.PLAYERS_ENDED)["exit_codes"]
            require(codes == {str(p): 0 for p in range(self.PROCS)}, f"line {self.line}: the players of generation {self.g} ended with {codes}")
            return
        said = {p: [w["generation"], w["plays"]] for p, w in read(self.d / "collect" / run_block.PLAYERS_IDLE)["idle"].items()}
        require(said == {str(p): [self.g, plays] for p in range(self.PROCS)}, f"line {self.line}: the players of generation {self.g}, the {plays}. that they played, said that "
                                                                            f"they were idle after [generation, how many]: {said}")

    def players_stayed(self, stats: dict) -> bool:
        """Whether the players had played the generation before too. Of players that stay: all of them do, only in a run that asks for it, each has compared its net with
        the sealed file, and the running programs with that."""
        own = [p.get("stays") for p in stats["procs"]]
        if (stays := stats.get("stays")) is None:
            require(not any(own), f"line {self.line}: players of generation {self.g} stayed, and its collect does not say so")
            return False
        require(run_block.players_stay(self.start), f"line {self.line}: the players of generation {self.g} stayed, which the run does not ask for")
        require(stays["players"] == len(own) == self.PROCS and all(p is not None and p["plays"] == stays["plays"] for p in own),
                f"line {self.line}: {stays} by the collect of generation {self.g}, and by its players {[p and p['plays'] for p in own]}")
        due = {"file"} if self.collect.get("forward_form", OFF["forward_form"]) == OFF["forward_form"] else {"file", "programs"}
        compared = [p["compared"] for p in own if p is not None]
        require(all(set(c) == due and min(c.values()) > 0 for c in compared), f"line {self.line}: the players of generation {self.g} compared {compared} tensors, and {sorted(due)} are due")
        cache = [p.get("leaf_cache") for p in own if p is not None]
        require(all(c is not None and c.get("left") == 0 for c in cache) if self.collect.get("gumbel_leaf_cache_entries") else not any(cache),
                f"line {self.line}: what the players of generation {self.g} kept in their leaf caches of the net before: {cache}")
        return stays["plays"] > 1

    def collect_check(self) -> dict:
        """VP's, and that every process ran its network as the line's settings say. Shown only when it is not the loaded net as it is. And that all of
        its processes had loaded ahead of their turn, or none, which is so in every run whose table does not ask for it. With an older net, that the players say
        themselves that they played the one that was due."""
        games, stats, older = super().collect_check(), read(self.d / "collect/stats.json"), run_block.older_net(self.start)
        if older:
            due, collect = self.actor(), self.d / "collect"
            is_ = read(collect / "manifest.json")["inputs"]["checkpoint"]
            require(is_ == due, f"line {self.line}: generation {self.g} was planned with the net {is_}, and generation {net_of(self.start, self.line, self.g)}'s is due: {due}")
            played = named_by_players(collect)
            require(played == [due["sha256"]], f"line {self.line}: the players of generation {self.g} say they played the net {played}, and generation "
                                               f"{net_of(self.start, self.line, self.g)}'s is due: {due['sha256']}")
            self.collected["net"] = {"generation": net_of(self.start, self.line, self.g), "sha256": played[0]}
        ahead = [p["loaded_ahead"]["net_sha256"] for p in stats["procs"] if "loaded_ahead" in p]
        said = f"line {self.line}: {len(ahead)} players had loaded ahead, with the nets {ahead}"
        require(stats.get("loaded_ahead", 0) == len(ahead), f"{said}, and the collect says {stats.get('loaded_ahead', 0)}")
        stayed = self.players_stayed(stats)
        self.players_rested(stats)
        if ahead:  # with the net that the generation before played, or with the one that they play when that is there already. Those that have played the one before hold its net
            loaded = self.actor()["sha256"] if older and not stayed else read(self.prev / "collect/manifest.json")["inputs"]["checkpoint"]["sha256"]
            require("players_ahead" in self.start and ahead == [loaded] * self.PROCS, said)
        require(("played_ahead" in stats) <= bool(older and ahead), f"line {self.line}: players had played before their job's turn")
        want = {k: self.collect.get(k, OFF[k]) for k in FORWARD}
        for x in (stats, *stats["procs"]):
            ran = {k: x.get(f"{k}_realised", OFF[k]) for k in FORWARD if k != "drop_unread"} | {"drop_unread": "unread_dropped" in x}
            other = [k for k in FORWARD if ran[k] != want[k]]
            require(not other, f"line {self.line}: the network ran as { {k: ran[k] for k in other} }, not as { {k: want[k] for k in other} }")
        if want["drop_unread"]:  # counted by each player where it was left out
            self.collected["unread_dropped"] = unread_left_out(self.line, stats)
        if want["packed_input"]:
            self.collected["packed_rows_run"] = packed_rows_sent(self.line, stats)
        if want["forward_form"] != OFF["forward_form"]:
            made = [p["compiled_forward"] for p in stats["procs"]]
            require(all(m["breaks"] == 0 and m["programs"] == len(m["sizes"]) for m in made), f"line {self.line}: compiled programs {made}")
            self.collected["forward"] = {**{k: x for k, x in want.items() if x != OFF[k]}, "prior_mean": max(m["prior_mean"] for m in made), "value_mean": max(m["value_mean"] for m in made),
                                         "from_disk": min(m["from_disk"] for m in made)}
        return games

    def held_by_the_trainer(self) -> dict | None:
        """That it took memory of each kind beforehand if the run asks for that, and none if it does not. How often it asked the driver again after that goes into the
        generation's row, which the supervisor prints for each one (``health``). Such a request may have waited beside players at work, but it changes no bit, so the
        generation passes."""
        from chess_anti_engine.simple_rl import held_memory

        held = read(self.d / "train/metrics.json")["summary"].get("trainer_holds")
        if not run_block.trainer_holds(self.start):
            require(held is None, f"line {self.line}: the trainer of generation {self.g} took memory beforehand, which the run does not ask for: {held}")
            return None

        def counts(asked: Any) -> bool:
            return isinstance(asked, dict) and set(asked) == {"card", "pinned"} and all(type(n) is int and n >= 0 for n in asked.values())

        took = held or {}
        asked = took.get("asked_since")
        require(took.get("pinned_mib", 0) > 0 < took.get("small_mib", 0) and took.get("large_mib") == held_memory.LARGE_MIB and counts(asked),
                f"line {self.line}: the trainer of generation {self.g} was to take its memory beforehand, and its record says {held}")
        # Of a job that stays: from its players' second generation on they compute from the beginning of the learn step, and it counts from there.
        again = run_block.players_stay(self.start) and read(self.d / "collect/stats.json").get("stays", {}).get("plays", 1) > 1
        whole = took.get("asked_in_step")
        require(counts(whole) if again else whole is None, f"line {self.line}: the trainer of generation {self.g} was {'' if again else 'not '}the second or a later one of its job, and its record says {held}")
        return {"asked_since": asked, **({} if whole is None else {"asked_in_step": whole})}
