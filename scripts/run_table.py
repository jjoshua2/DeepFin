"""The table of a run: every value that differs from one supervised run to the next, in one file (scripts/runs/<name>.py).

``Table`` reads one. It takes every value by its name; one it does not take refuses, and so does one that is missing. Nothing has a
default; one group, ``block``, may be left out, and is off then. What the lines realise follows from the base line's settings, the
run's change and the line's own change, in that order: whether a line has the value blend, which searches it plays, which limits it
therefore needs. A line's own change alone says nothing of that, because the control may inherit what the last run's winner changed.

The limits of a line hold for the settings they were measured at. The table names those settings (``measured_at``), for the
fork's generation and for the line's own, and they must be the ones that the two realise. Limits measured with another number of
searches, another value target or another cache are refused.

    python scripts/run_table.py <NAME>     the block of values that the run's record must hold, word for word

What a name means is in scripts/runs/__init__.py; who reads it, in scripts/run_checks.py and scripts/run_panel.py. No torch.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_block
from scripts.tied_matches import NODES  # the opponents that the panel can play, full-strength Stockfish at so many nodes
from scripts.tied_prepare import check
from scripts.vm_checks import GAMES  # a generation's, which the collect processes share evenly

ROOT = Path(__file__).resolve().parents[1]
N_MIN = 4  # the panel reads a line at four generations
DEPTHS = ("100", "256")  # the panel's two
PANEL_CHUNKS = 16  # the panel's own chunks of 100 openings; the pilot's come after them
ROOT_MOVES = 16  # a full search visits every one of its 16 candidates, which the proof of its width counts
OLD_RUNS = frozenset({"VK", "VL", "VM", "VN", "VO", "VP"})  # runs with code of their own


def _whole(least: int) -> Callable[[Any], bool]:
    return lambda x: type(x) is int and x >= least


def _number(low: float, high: float = math.inf) -> Callable[[Any], bool]:
    """A float above ``low`` and at most ``high``."""
    return lambda x: type(x) is float and math.isfinite(x) and low < x <= high


def _text(form: str) -> Callable[[Any], bool]:
    return lambda x: type(x) is str and re.fullmatch(form, x) is not None


def _one_of(*words: str) -> Callable[[Any], bool]:
    return lambda x: x in words


def _bounds(x: Any) -> bool:
    """[least, below]: one of the two may be null."""
    if not isinstance(x, list) or len(x) != 2 or not all(y is None or (type(y) is float and math.isfinite(y)) for y in x):
        return False
    return x != [None, None] and (None in x or x[0] < x[1])


SHARE, FLAG, DIGEST = _number(0, 1), (lambda x: type(x) is bool), _text("[0-9a-f]{64}")
MOST, FEW = _number(0.5, 1), _number(0, 0.5)  # a limit that says "nearly all" or "nearly none"; beyond the half it could not fail

# Every setting that a table can change, and what it may be. A line's base settings and ``measured_at`` name them all.
SETTINGS: dict[str, Callable[[Any], bool]] = {
    "sims": _whole(ROOT_MOVES), "fast_sims": _whole(1), "collect_procs": lambda x: _whole(1)(x) and GAMES % x == 0,
    "gumbel_leaf_cache_entries": _whole(0), "resign_threshold": lambda x: type(x) is float and -1 < x < 0,
    "value_search_weight": lambda x: type(x) is float and math.isfinite(x) and x >= 0}
RUN_LEVEL = ("gumbel_leaf_cache_entries", "resign_threshold")  # changed for every line alike, or not at all
# What a chain may change, in all its links: how its games are played on the machine, which is no part of the recipe. That is the number of
# players, among whom the same openings are shared out otherwise (so the games are other draws), the leaf cache, whose answers are those of
# the net but for the rounding of the batch that they came from (so on a card the games are other draws too), how the network runs and is fed, and
# whether the players leave out what nothing reads. No base settings name the last two, so that the tables before them keep their digests;
# the claim reads the base line's own from its manifest (run_checks._base_as_claimed).
PLAYERS = ("collect_procs", "gumbel_leaf_cache_entries")
FORWARD: dict[str, Callable[[Any], bool]] = {"forward_form": _one_of("module", "lean16_compiled"), "forward_helpers": FLAG, "drop_unread": FLAG,
                                            "packed_input": FLAG}
# What one line may change. A line has one lever, and each lever has its proof in the sealed files (run_checks.RunPhase).
# A second source of start positions (the collect's --start-lines) belongs here: its settings (a file, its sha256, a share, a cursor)
# join SETTINGS and with them ``base_settings`` and ``measured_at``, and a lever of their names joins LEVERS. Its proof joins
# run_checks.RunPhase, and the sealed output that such a collect has more, ``start_lines``, has to be allowed at the fork.
LEVERS: dict[str, tuple[str, ...]] = {"searches": ("sims", "fast_sims", "collect_procs"), "value blend": ("value_search_weight",)}
TRAIN = ("value_search_weight",)  # the settings of the learn step; every other one is the collect's

# The limits of the value blend's proof, by the names of scripts/vp_proofs.py, and what each may be.
VALUE_LIMITS = {"search_seen_min": ("SEARCH_SEEN_MIN", MOST), "survivor_min": ("SURVIVOR_MIN", MOST), "fallback_max": ("FALLBACK_MAX", FEW),
                "target_apart": ("TARGET_APART", SHARE), "target_apart_min": ("TARGET_APART_MIN", SHARE)}


def leaves(table: Any, at: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    """Every value of the table with its place, in the table's order; an empty group is a value."""
    if not isinstance(table, dict) or not table:
        return [(at, table)]
    return [x for k, sub in table.items() for x in leaves(sub, (*at, k))]


class Reader:
    """Takes a table's values one by one, and knows which were not taken."""

    def __init__(self, table: Any) -> None:
        check(isinstance(table, dict) and json.loads(json.dumps(table)) == table, "a table holds JSON values only")
        self.table, self.taken = json.loads(json.dumps(table)), set()

    def _at(self, path: tuple[str, ...]) -> Any:
        x: Any = self.table
        for i, k in enumerate(path):
            check(isinstance(x, dict) and k in x, f"the table gives no {'.'.join(path[:i + 1])}")
            x = x[k]
        return x

    def group(self, *path: str) -> list[str]:
        """The names in a group, in the table's order."""
        x = self._at(path)
        check(isinstance(x, dict), f"{'.'.join(path)} must be a group of values")
        if not x:
            self.taken.add(path)
        return list(x)

    def take(self, *path: str, of: Callable[[Any], bool]) -> Any:
        x = self._at(path)
        check(of(x), f"{'.'.join(path)}: {x!r} is no value of it")
        self.taken.add(path)
        return x

    def untaken(self) -> list[str]:
        return [".".join(p) for p, _ in leaves(self.table) if p not in self.taken]


@dataclass(frozen=True)
class Line:
    n: int
    change: dict[str, Any]
    settings: dict[str, Any]  # every one of SETTINGS as the line's generations realise it
    limits: SimpleNamespace  # what the proofs judge the line by, under the names of scripts/vp_values.py
    calls: tuple[float, float]  # the least and the most evaluator calls a ply against the fork's generation
    apart: bool  # it trains on another value target than the control
    drift_max: float | None  # its value drift stop; None: it has none
    min_sealed: int | None  # arms: the fewest sealed generations it is read with when it ended early
    needs_clear_gain: bool

    @property
    def mix(self) -> float:
        return mix(self.settings)


# What the blend's share and its proof take for granted, and no table can change. The claim compares the base line's.
VALUE_TARGET = {"value_outcome_weight": 1.0, "value_search_source": "survivor_q", "value_draw_source": "net"}


def mix(settings: dict[str, Any]) -> float:
    """The search's share of the value target, under ``VALUE_TARGET``."""
    return settings["value_search_weight"] / (VALUE_TARGET["value_outcome_weight"] + settings["value_search_weight"])


class Table:
    """One table, read in full. Raises ValueError when a value is missing, unread, or not admissible beside the others."""

    def __init__(self, table: dict) -> None:
        r = Reader(table)
        self.table = r.table
        self.name: str = r.take("name", of=_text("[A-Z]{2}"))
        check(self.name not in OLD_RUNS, f"{self.name} is a run with code of its own")
        self.record: str = r.take("record", of=_text(r"docs/experiments/[\w.-]+\.md"))
        self.smoke_waived: bool = r.take("smoke_waived", of=FLAG)
        self.parent_kind: str = r.take("parent", "kind", of=_text(r"[A-Z]{2}(-\d{2})?"))
        check(self.parent_kind[:2] != self.name, "a run cannot continue itself")  # the links of a line: scripts/run_chain.py
        self.parent_line: str = r.take("parent", "line", of=_text("[A-Z]"))
        self.chosen_by: str = r.take("parent", "chosen_by", of=_one_of("rule", "owner", "continues", "anew"))
        check((self.chosen_by in ("continues", "anew")) is ("-" in self.parent_kind), "a link of another chain, and nothing else, is continued without a panel")
        # Between which points the last reading of the chain that ended must lie: [least, below], null for no limit on that side.
        self.last_reading: list[float | None] | None = r.take("parent", "last_reading", of=_bounds) if self.chosen_by == "anew" else None
        self.base: dict[str, Any] = self._settings(r, "base_settings")
        allowed = (*RUN_LEVEL, *FORWARD, *(() if r._at(("chain",)) is None else PLAYERS))
        self.run_change: dict[str, Any] = {k: r.take("run_change", k, of={**SETTINGS, **FORWARD}[k]) for k in self._known(r, allowed, "run_change")}
        check(self.run_change.get("forward_helpers", True) or self.run_change.get("forward_form", "module") != "module",
              "run_change.forward_helpers: false keeps the helpers that compile away, so forward_form beside it must be a compiled one")
        check(not self.run_change.get("packed_input", False) or self.run_change.get("forward_form", "module") != "module",
              "run_change.packed_input: the rows are unpacked inside the compiled forward, so forward_form beside it must be a compiled one")
        changed = {k: x for k, x in self.run_change.items() if k in SETTINGS}
        self._differs(changed, self.base, "run_change")
        self.control: str = r.take("control", of=_text("[A-Z]"))
        names = r.group("lines")
        check(names[:1] == [self.control], "the control must be the first line")
        self.chain: SimpleNamespace | None = self._chain(r)
        if self.chain is None:
            check(len(names) > 1, "a run needs a line beside its control")
            check("-" not in self.parent_kind, "only a chain goes on from a link of another one")
        else:
            check(names == [self.parent_line], f"a chain is one line, which keeps the parent's letter {self.parent_line}")
            check(set(changed) <= set(PLAYERS), "run_change: a chain changes nothing but the number of players, their leaf cache and how the network runs")
        self.block: dict[str, Any] | None = self._block(r)
        # Left out by every table before it, which keep their digests.
        self.seal_beside_ends: bool = r.take("seal_beside_ends", of=FLAG) if "seal_beside_ends" in r.table else False
        check(not self.seal_beside_ends or self.run_change.get("forward_form", "module") == "module" or not self.run_change.get("forward_helpers", True),
              "seal_beside_ends needs run_change.forward_helpers false: a player that waits for its compile helper keeps all its rows in memory, beside those of the learn step")
        check(self.block is None or self.chain is not None, "block: only a chain's generations are made in blocks")
        check(all(re.fullmatch("[A-Z]", x) and x not in ("I", "T", "P", *(() if self.chain else self.parent_line)) for x in names),
              "a line is one capital letter: not I, T or P, which mean something in older code, and not the parent's line")
        self.drift: SimpleNamespace | None = self._drift(r)
        self.lines: dict[str, Line] = {}
        for x in names:
            self.lines[x] = self._line(r, x)
        check(not self.seal_beside_ends or self.run_change.get("forward_form", "module") != "module" or all(x.settings["collect_procs"] > 1 for x in self.lines.values()),
              "seal_beside_ends: a single player with the loaded net plays in its job's own process, so there is no end to wait for")
        if run_block.stays({"block": self.block}) is not None:
            check(self.seal_beside_ends, "block.stays needs seal_beside_ends: a job that waits for its players until they are idle is one that seals before it waits")
        self.arms = tuple(names[1:])
        if self.chain is not None:
            each = self.lines[self.control].n  # a reading is held at the first end of a link that is far enough
            last = sum(-(-x["generations"] // each) for x in self.chain.readings)
            check(last <= self.chain.links, f"chain.readings: the last one is held at the end of link {last}, and there are {self.chain.links}")
        check(all(x.n <= self.lines[self.control].n for x in self.lines.values()), "a line has more generations than the control")
        changes = [json.dumps(self.lines[x].change, sort_keys=True) for x in self.arms]
        check(len(set(changes)) == len(changes), "two arms make the same change")
        check((self.drift is not None) is any(x.mix > 0 for x in self.lines.values()),
              "value_drift: a table must say how the drift is read when a line has the value blend, and null when none has")
        self.disk_floor_gib: int = r.take("disk", "floor_gib", of=_whole(1))
        self.claim_min_gib: int = r.take("disk", "claim_min_gib", of=_whole(self.disk_floor_gib))
        self.book: tuple[str, str] = (r.take("panel", "book", "file", of=_text(r"[\w./-]+\.jsonl")), r.take("panel", "book", "sha256", of=DIGEST))
        self.ladder: list[str] = r.take("panel", "ladder", of=lambda x: isinstance(x, list) and all(k in NODES for k in x)
                                        and [int(k[1:]) for k in x] == sorted({int(k[1:]) for k in x}))
        self.start_rungs: dict[str, str] = {s: r.take("panel", "start_rungs", s, of=_one_of(*self.ladder)) for s in DEPTHS}
        self.pilot_chunks: list[int] = r.take("panel", "pilot_chunks", of=lambda x: isinstance(x, list) and len(x) > 0
                                              and all(map(_whole(PANEL_CHUNKS), x)) and len(set(x)) == len(x))
        self.order: list[str] = r.take("panel", "order", of=lambda x: isinstance(x, list) and sorted(map(str, x)) == sorted(self.arms))
        left = r.untaken()
        check(not left, f"nothing reads {', '.join(left)}")

    @staticmethod
    def _known(r: Reader, names: tuple[str, ...], *path: str) -> list[str]:
        """The names in a group that may hold only some of ``names``. Another one is left for ``untaken`` to report."""
        return [k for k in r.group(*path) if k in names]

    @staticmethod
    def _settings(r: Reader, *path: str) -> dict[str, Any]:
        """A full set of the settings."""
        return {k: r.take(*path, k, of=test) for k, test in SETTINGS.items()}

    @staticmethod
    def _differs(change: dict[str, Any], base: dict[str, Any], what: str) -> None:
        check(all(base[k] != x for k, x in change.items()), f"{what}: a value that is the base line's own is no change")

    @staticmethod
    def _chain(r: Reader) -> SimpleNamespace | None:
        """How many links a line may have, in how many days, and what the panels on the way ask of it (scripts/run_chain.py)."""
        if r._at(("chain",)) is None:
            return r.take("chain", of=lambda x: x is None)

        def readings(x: Any) -> bool:
            return isinstance(x, list) and all(isinstance(y, dict) and set(y) == {"generations", "least"} and _whole(N_MIN)(y["generations"])
                                               and _number(0)(y["least"]) for y in x)

        return SimpleNamespace(
            links=r.take("chain", "links", of=lambda x: _whole(2)(x) and x < 100), days=r.take("chain", "days", of=_whole(1)),
            readings=r.take("chain", "readings", of=readings),
            band=r.take("chain", "band", of=lambda x: isinstance(x, list) and len(x) == 2 and all(map(SHARE, x)) and 0.25 < x[0] < 0.5 < x[1] < 0.75))

    @staticmethod
    def _block(r: Reader) -> dict[str, Any] | None:
        """How many generations at most share one pass of the GPU gate, and in how many lanes they are made (scripts/run_block.py). A table may
        leave the group out: each generation then passes the gate for itself, as in every table before it, which keep their digests."""
        if "block" not in r.table:
            return None
        lanes = r.take("block", "lanes", of=lambda x: _whole(1)(x) and x <= 2)
        check(lanes == 1, "block.lanes: the second lane is not built. In one lane a generation begins when the one before it is sealed and checked")
        out: dict[str, Any] = {"generations": r.take("block", "generations", of=_whole(2)), "lanes": lanes}
        out |= {k: r.take("block", k, of=FLAG) for k in ("players_ahead", "older_net", "trainer_first", "trainer_holds") if k in r.group("block")}
        if "stays" in r.group("block"):
            out["stays"] = r.take("block", "stays", of=_one_of(*run_block.STAYS))
            check(out.get("trainer_holds", False), "block.stays needs block.trainer_holds: a trainer that asks the driver for memory beside players who stay is answered when they rest, or later")
        for k in ("rest_s", "trainer_later_s"):
            if k in r.group("block"):
                out[k] = r.take("block", k, of=lambda x: _whole(1)(x) and x <= run_block.REST_MOST_S)
        if "trainer_later_s" in out:
            check("rest_s" in out and out.get("stays") == "at_seal", "block.trainer_later_s needs block.rest_s, and block.stays at_seal: in the other order no player begins before the trainer")
        if "rest_s" in out:
            check("stays" in out, "block.rest_s needs block.stays: only a job that makes the whole block knows when the work before has ended, and keeps its players until the rest is over")
        check(not out.get("older_net") or out.get("players_ahead", False),
              "block.older_net needs block.players_ahead: only players that load ahead can play before their turn, and the older net is the price of that")
        check(not out.get("trainer_first") or out.get("older_net", False),
              "block.trainer_first needs block.older_net: only players that begin before their turn can wait for the trainer beside them")
        check(not out.get("trainer_holds") or out.get("trainer_first", False),
              "block.trainer_holds needs block.trainer_first: a trainer takes its memory while nobody computes beside it, and only that keeps the players waiting so long")
        return out

    @staticmethod
    def _drift(r: Reader) -> SimpleNamespace | None:
        if r._at(("value_drift",)) is None:
            return r.take("value_drift", of=lambda x: x is None)
        return SimpleNamespace(positions=r.take("value_drift", "positions", of=_whole(1)), probe=r.take("value_drift", "probe", of=DIGEST),
                               stops_control=r.take("value_drift", "stops_control", of=FLAG))

    def _line(self, r: Reader, x: str) -> Line:
        at, control = ("lines", x), x == self.control
        n = r.take(*at, "generations", of=_whole(N_MIN))
        allowed = tuple(k for names in LEVERS.values() for k in names)
        change = {k: r.take(*at, "change", k, of=SETTINGS[k]) for k in self._known(r, allowed, *at, "change")}
        self._differs(change, self.base, f"line {x}")
        settings = {**self.base, **{k: y for k, y in self.run_change.items() if k in SETTINGS}, **change}
        check(settings["sims"] > settings["fast_sims"], f"line {x}: the full searches must be deeper than the fast ones")
        levers = [name for name, keys in LEVERS.items() if set(keys) & set(change)]
        check(not levers if control else len(levers) == 1, f"line {x}: the control changes nothing, and every other line one lever: {levers}")
        searches = any(k in change for k in ("sims", "fast_sims"))
        check(searches or "collect_procs" not in change, f"line {x}: another number of processes alone is no lever")
        # The limits, and what they were measured at.
        for whose, realised in (("fork", self.base), ("line", settings)):
            measured = self._settings(r, *at, "limits", "measured_at", whose)
            other = {k: f"{measured[k]} and not {realised[k]}" for k in SETTINGS if measured[k] != realised[k]}
            check(not other, f"line {x}: its limits were measured at other settings of the {whose}: {other}")
        calls = tuple(r.take(*at, "limits", "calls", k, of=_number(0)) for k in ("least", "most"))
        check(calls[0] < calls[1], f"line {x}: limits.calls: the least is not below the most")
        if searches:
            check(not calls[0] <= 1 <= calls[1], f"line {x}: its limits of the calls must tell its searches from the fork's")
        factors = (1.0, *(settings[k] / self.base[k] for k in ("sims", "fast_sims")))  # a ply costs at most as many calls more
        same_cache = "gumbel_leaf_cache_entries" not in self.run_change
        slack = 2 if same_cache else 10
        check(min(factors) / slack <= calls[0] and calls[1] <= max(factors) * slack,
              f"line {x}: its limits of the calls, {calls[0]} to {calls[1]}, are too wide to tell anything")
        if same_cache:
            check(calls[0] < max(factors) and calls[1] > min(factors) if searches else calls[0] <= 1 <= calls[1],
                  f"line {x}: its limits of the calls, {calls[0]} to {calls[1]}, exclude what its searches can cost: {min(factors)} to "
                  f"{max(factors)} times the fork's")
        limits = {"FULL_VISITS_MIN": r.take(*at, "limits", "full_visits_min", of=MOST)}
        if mix(settings) > 0:
            limits |= {name: r.take(*at, "limits", "value", k, of=test) for k, (name, test) in VALUE_LIMITS.items()}
            check(limits["TARGET_APART"] < mix(settings), f"line {x}: limits.value.target_apart: with {mix(settings)} of the search's value "
                                                          "in it no target is further than that from the outcome")
        apart = "value_search_weight" in change
        if apart:
            limits["LOSS_APART"] = r.take(*at, "limits", "loss_apart", of=SHARE)
        stops = self.drift is not None and (self.drift.stops_control if control else mix(settings) > 0)
        return Line(
            n=n, change=change, settings=settings, limits=SimpleNamespace(**limits), calls=(calls[0], calls[1]), apart=apart,
            drift_max=r.take(*at, "limits", "value_drift_max", of=_number(0, 1)) if stops else None,  # of the 2 between a won and a lost value
            min_sealed=None if control else r.take(*at, "min_sealed", of=lambda y: _whole(N_MIN)(y) and y <= n),
            needs_clear_gain=not control and r.take(*at, "qualifies", of=_one_of("clear gain", "point")) == "clear gain")

    @property
    def digest(self) -> str:
        """Of the values and of their order, which is the order of the lines in a round."""
        return hashlib.sha256(json.dumps(self.table).encode()).hexdigest()


def load(name: str) -> dict:
    """The table of the run ``name``, from its file."""
    check(re.fullmatch("[A-Z]{2}", name) is not None, f"{name!r} names no run")
    try:
        table = importlib.import_module(f"scripts.runs.{name.lower()}").TABLE
    except ModuleNotFoundError as exc:
        raise ValueError(f"no table of a run {name} (scripts/runs/{name.lower()}.py)") from exc
    check(table.get("name") == name, f"scripts/runs/{name.lower()}.py holds the table of another run")
    return table


def block(table: dict) -> str:
    """Every value of the table as the run's record must hold it."""
    return "\n".join(["| value | registered |", "| --- | --- |",
                      *(f"| `{'.'.join(p)}` | `{json.dumps(x)}` |" for p, x in leaves(table))]) + "\n"


def check_record(table: dict, root: Path = ROOT) -> None:
    """The run's record holds the table's values, all of them and no others."""
    path = root / table["record"]
    check(path.is_file(), f"the run has no record {table['record']}")
    rows = path.read_text().splitlines()
    heads = [i for i, x in enumerate(rows) if x.replace(" ", "") == "|value|registered|"]
    first = last = heads[0] if len(heads) == 1 else 0
    while first > 0 and rows[first - 1].strip():
        first -= 1
    while last < len(rows) and rows[last].strip():
        last += 1  # up to a blank line on either side: a row more above or below the block would look registered
    check("\n".join(rows[first:last]) + "\n" == block(table), f"{table['record']} does not hold the table's values, once and alone between "
          f"two blank lines (python scripts/run_table.py {table['name']} prints them)")


if __name__ == "__main__":
    print(block(Table(load(sys.argv[1])).table), end="")
