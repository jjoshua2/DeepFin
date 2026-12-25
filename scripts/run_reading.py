"""The panels on the way of a line that goes on over many runs (scripts/run_chain.py): has it gained enough since the last one?

A reading plays the last four nets of the newest sealed link and the four of the reading before it (at first the fork's last four)
against full-strength Stockfish at fixed nodes, on the same openings, at 100 and 256 searches. The table's ``chain.readings`` say
when one is due and how much the point estimate at 256 searches must be at the least. Below that the line ends. The next link's claim
recounts the decision file and refuses unless it lets the line go on.

The opponent, at each number of searches:

  - First reading: the pilot plays the newest net alone on the table's pilot chunks, from the table's start rung. A score above
    ``chain.band`` asks for the next stronger opponent, one below it for the next weaker. Without one in the band, or after four steps,
    it is the one tried whose score is nearest to the band's middle.
  - A later reading starts at the opponent on which the last one ended, and takes the older four's cells from there.
  - A four that scores outside 0.25 to 0.75 cannot be read. Then both fours are played again on the next opponent, stronger above and
    weaker below, once, and that one decides.

A reading with missing cells, or still outside, is UNREAD: ``goes_on`` is null, nothing is decided and it is due again at the next
link's end. ``--closing`` makes the last reading of a line instead: the same one over any distance, whether or not one is due, without a
limit and without ``goes_on``. No permit is looked at here, so it can be played after the line's time.

    python scripts/run_reading.py ACTION --run R --bank B --out O --end-sha256 E [--closing] ..

    next   [--lost L ..]         the cells to play now, one label a line, none when the reading can be decided. Give it again after them:
                                 the pilot's next step and the second opponent follow from the scores. ``--lost``: cells that will not be
                                 played. Their depth is given up, and everything if it is 256 searches, where the reading decides
    argv   --label L             the arguments of the match program for one cell, one a line
    seal   --label L             checks one played cell and seals it
    decide --decision-out D [--unread WHY]    writes the decision. WHY: cells are missing and will not be played
    check  --decision-out D      recounts it

``O`` is the reading's own directory. CPU only; the match program plays the games. A reading belongs to the pin of the link at whose end
it is due: this program and the match program run from a worktree of that pin, also when the next link gets another one.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_chain, run_checks, vk_panel, vn_panel, vp_panel
from scripts import tied_matches as tm
from scripts.run_table import DEPTHS
from scripts.vm_checks import same_decision
from scripts.vm_panel import MAX_PILOT_STEPS, cells_dir, write_decision

READABLE = (0.25, 0.75)  # a four's score at one opponent (tied_matches._readout)
NEW, OLD = "new", "old"


def pilot_step(tried: dict[str, float], ladder: list[str], first: str, band: list[float]) -> dict:
    """The next opponent of the pilot or the chosen one. ``tried``: opponent -> the newest net's score, in any order."""
    order: list[str] = []
    cur = first
    while cur in tried:
        order.append(cur)
        x = tried[cur]
        i = ladder.index(cur) + (x > band[1]) - (x < band[0])
        if band[0] <= x <= band[1] or len(order) == MAX_PILOT_STEPS or not 0 <= i < len(ladder) or ladder[i] in order:
            tm._need(set(order) == set(tried), "pilot opponents off the registered walk")
            inside = band[0] <= x <= band[1]
            best = cur if inside else min(order, key=lambda r: abs(tried[r] - sum(band) / 2))
            return {"chosen": best, "status": "in band" if inside else "nearest to the band's middle", "scores": {r: tried[r] for r in order}}
        cur = ladder[i]
    tm._need(set(order) == set(tried), "pilot opponents off the registered walk")
    return {"next": cur, "scores": {r: tried[r] for r in order}}


def second(scores: dict[str, float], rung: str, ladder: list[str]) -> str | None:
    """The opponent on which both fours are played again, or None: both can be read, or there is none on that side."""
    high, low = max(scores.values()) > READABLE[1], min(scores.values()) < READABLE[0]
    i = ladder.index(rung) + int(high) - int(low)
    return ladder[i] if high is not low and 0 <= i < len(ladder) else None


def nets_there(home: dict, generations: list[int]) -> None:
    """The averaged nets that a later reading plays lie where ``home``, a chain's fork, sealed them. The first claim asks it, days before."""
    run, line = Path(home["run"]), home["line"]
    tm._need(tm._sha(run / "end.json") == home["end_sha256"], "the fork's end seal")
    seals = {r["generation"]: r["seal"] for r in tm._json(run / "end.json")["generations"][line]}
    start = {**tm._json(run / "start.json"), "revision": home["revision"]}
    for g in generations:
        made, _ = vp_panel._made_by(run, start, line, g)
        gen = made / line / f"loop/gen_{g:04d}"
        try:
            manifest = tm._json(gen / "train/manifest.json")
            whole = (tm._sha(gen / "phase.json") == seals.get(g) and tm._json(gen / "phase.json")["train_sha"] == tm._sha(gen / "train/manifest.json")
                     and tm._sha(gen / "train/model_avg.pt") == manifest["outputs"]["model_avg"]["sha256"])
        except (OSError, ValueError) as exc:  # _sha refuses a missing file, and one behind a link
            raise ValueError(f"the fork's net {line}-{g} is not there, and the first reading plays it: {exc}") from exc
        tm._need(whole, f"the fork's net {line}-{g} is not as it was sealed")


class Reading:
    """The reading that is due at the end of the sealed link ``run``, or a closing one there, whose cells lie in ``out``."""

    def __init__(self, run: Path, bank: Path, out: Path, end_sha: str, closing: bool = False) -> None:
        self.run, self.bank, self.out, self.closing = run, bank, out, closing
        self.checks = run_checks.of_run(run)
        t = self.t = self.checks.t
        if t.chain is None:
            raise ValueError("only a chain's links are read here")
        self.asks = t.chain
        tm._need(tm._sha(run / "end.json") == end_sha and not (run / "stopped.json").exists(), "end seal")
        sealed, end = tm._json(run / "start.json"), tm._json(run / "end.json")
        tm._need(self.checks.registered(sealed) and end["start"] == tm._sha(run / "start.json"), "start record")
        tm._need(len(set(sealed["syzygy"].split(":"))) == 2, "tablebases")
        self.line: str = self.checks.CONTROL
        self.start = run_chain.counted(sealed, run)
        self.chain = run_chain.grown(run, end_sha, self.line, self.start, end)
        self.generation, self.held = run_chain.generation(self.chain), run_chain.held(self.chain)
        index = run_chain.due(self.chain, t)
        tm._need(closing or index is not None, f"no reading is due at generation {self.generation}")
        tm._need(self.start["n"][self.line] >= 4, "the link has fewer than the four generations of a reading")  # so no two fours overlap
        self.index = index
        self.before = self.held[-1]["generation"] if self.held else self.chain["fork"]["base"]
        self.homes = {g: self._home(g) for g in (*self.four(NEW), *self.four(OLD))}
        self.earlier = self._earlier() if self.held else None

    # ── The nets ──

    def four(self, side: str) -> list[int]:
        last = self.generation if side == NEW else self.before
        return [last - 3 + j for j in range(4)]

    def _home(self, g: int) -> dict:
        """The sealed run whose jobs made the generation: a link, or the fork's."""
        for x in self.chain["links"]:
            if x["base"] < g <= x["base"] + x["n"]:
                return x
        tm._need(g <= self.chain["fork"]["base"], f"no run made generation {g}")
        return self.chain["fork"]

    def _inputs(self, _run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
        """VP's reading of a net that another sealed run made (vp_panel._inputs), of every net here."""
        home = self.homes[row["generation"]]
        this: Any = SimpleNamespace(PARENT_LINE=self.line, CONTROL=self.line)
        return vp_panel._inputs(self.run, bank, {**start, "parent": home}, row, this)

    # ── The cells ──

    def _row(self, side: str, rung: str, s: str, j: int, chunk: int) -> dict:
        return {**vn_panel._row(rung, self.line, self.four(side)[j], int(s), chunk), "net": side}

    def panel_rows(self, s: str, rung: str, side: str | None = None) -> list[dict]:
        """The cells of both fours, or of one, at one depth and opponent: each net on its own block of the openings."""
        return [self._row(x, rung, s, j, chunk) for j, block in enumerate(tm.BLOCKS) for chunk in block for x in (NEW, OLD)
                if side in (None, x)]

    def pilot_rows(self, s: str, rung: str) -> list[dict]:
        rows = [self._row(NEW, rung, s, 3, chunk) for chunk in self.t.pilot_chunks]
        return [{**r, "label": f"pilot_{r['label']}"} for r in rows]

    def every_row(self) -> list[dict]:
        return [r for s in DEPTHS for rung in self.t.ladder for r in (*self.pilot_rows(s, rung), *self.panel_rows(s, rung))]

    def find(self, label: str | None) -> dict:
        found = [r for r in self.every_row() if r["label"] == label]
        tm._need(len(found) == 1, "unplanned cell")
        return found[0]

    def _cell(self, row: dict) -> dict:
        return {**row, "gumbel": vp_panel.SEARCH, "book": self.t.book}

    def argv(self, label: str | None) -> list[str]:
        row = self._cell(self.find(label))
        model, digest, _, _ = self._inputs(self.run, self.bank, self.start, row)
        return [*tm.match_argv(self.bank, cells_dir(self.out, row), row, model, digest, self.start["syzygy"], f"scratch-{self.t.name.lower()}-reading"),
                "--share-gpu"]

    def scores_of(self, row: dict, commit: bool = False) -> dict:
        """The pair scores of one sealed cell, after every check of its files and nets."""
        return vk_panel._audit(self.run, self.bank, self.out, self.start, self._cell(row), commit=commit, inputs=self._inputs)[0]

    def sealed(self, row: dict) -> bool:
        return (cells_dir(self.out, row) / row["label"] / "DONE").exists()

    def _earlier(self) -> Reading:
        """The last reading held, whose newest four are this one's older four."""
        last = self.held[-1]
        home = self._home(last["generation"])
        file = Path(last["decision"]["file"])
        tm._need(tm._sha(file) == last["decision"]["sha256"], "the last reading's decision file")
        return Reading(Path(home["run"]), self.bank, file.parent, home["end_sha256"])

    def opponent_before(self, s: str) -> str | None:
        """The opponent on which the last reading ended at this depth; None when it came to none."""
        return (self.held[-1]["opponents"][s] or [None])[-1] if self.held else None

    def side(self, s: str, rung: str, side: str) -> tuple[dict[int, float], list[str]]:
        """(opening -> pair score, the labels of the missing cells) of one four."""
        reader: Reading = self
        rows = self.panel_rows(s, rung, side)
        if side == OLD and self.earlier is not None and rung == self.opponent_before(s) and all(map(self.earlier.sealed, rows)):
            reader = self.earlier  # it played these nets there as its newest four, under the same labels
        missing = [r["label"] for r in rows if not reader.sealed(r)]
        scores: dict[int, float] = {}
        for r in rows:
            if r["label"] not in missing:
                scores.update(reader.scores_of(r))
        return scores, missing

    # ── What is played, and what it says ──

    def pilot(self, s: str) -> dict:
        if (before := self.opponent_before(s)) is not None:
            return {"chosen": before, "status": "the last reading's", "scores": {}}
        tried, partial = {}, []
        for rung in self.t.ladder:
            rows = self.pilot_rows(s, rung)
            done = [r for r in rows if self.sealed(r)]
            if len(done) == len(rows):
                tried[rung] = statistics.mean(x for r in rows for x in self.scores_of(r).values())
            elif done:
                partial.append(rung)
        step = pilot_step(tried, self.t.ladder, self.t.start_rungs[s], self.asks.band)
        tm._need(set(partial) <= {step.get("next")}, "pilot opponents off the registered walk")
        return step

    def at(self, s: str, rung: str) -> dict:
        """One depth on one opponent: both fours' scores, or the cells that are missing."""
        sides = {x: self.side(s, rung, x) for x in (NEW, OLD)}
        missing = [label for _, lost in sides.values() for label in lost]
        if missing:
            return {"missing": missing}
        panel = {(int(s), x): scores for x, (scores, _) in sides.items()}
        return {"missing": [], "panel": panel, "scores": {x: statistics.mean(scores.values()) for x, (scores, _) in sides.items()}}

    def depth(self, s: str) -> dict:
        """The pilot, the panel and, when a four cannot be read there, the second opponent; ``missing``: what is to be played next."""
        step = self.pilot(s)
        if "next" in step:
            rows = self.pilot_rows(s, step["next"])
            return {"pilot": step, "opponents": [], "missing": [r["label"] for r in rows if not self.sealed(r)]}
        opponents, got = [step["chosen"]], self.at(s, step["chosen"])
        more = None if got["missing"] else second(got["scores"], step["chosen"], self.t.ladder)
        first = got.get("scores")
        if more is not None:
            opponents, got = [step["chosen"], more], self.at(s, more)
        return {"pilot": step, "opponents": opponents, "first_scores": first, **got}

    def to_play(self, lost_cells: tuple[str, ...] = ()) -> list[str]:
        """The labels to play now: the pilots first, then the panels, depth beside depth in the order of the openings' blocks.
        ``lost_cells`` will not be played: nothing more at their depth, and nothing at all when 256 searches cannot be read."""
        depths = {s: d for s in DEPTHS if not set((d := self.depth(s))["missing"]) & set(lost_cells)}
        if "256" not in depths:
            return []
        lost = {x for d in depths.values() for x in d["missing"]}
        pilots = [x for d in depths.values() if not d["opponents"] for x in d["missing"]]
        if pilots:
            return pilots
        rows = [self.panel_rows(s, d["opponents"][-1]) for s, d in depths.items()]
        return [r["label"] for pair in zip(*rows, strict=True) for r in pair if r["label"] in lost]

    def _outside_the_plan(self, depths: dict[str, dict]) -> None:
        """Every sealed cell is one that the walk asked for."""
        asked = {r["label"] for s, d in depths.items() for rung in d["opponents"] for r in self.panel_rows(s, rung)}
        asked |= {r["label"] for s, d in depths.items() for rung in (*d["pilot"]["scores"], d["pilot"].get("next"))
                  if rung is not None for r in self.pilot_rows(s, rung)}
        extra = {p.parent.name for x in ("cells", "pilot") for p in (self.out / x).glob("*/DONE")} - asked
        tm._need(not extra, f"DONE outside the plan: {sorted(extra)}")

    def _read(self, d: dict, s: str) -> dict:
        """The contrast at one depth."""
        if d["missing"]:
            return {"readable": False, "cause": "missing cells"}
        numbers = tm._contrast(d["panel"], (int(s),), pair=(NEW, OLD))
        numbers["readable"] &= all(READABLE[0] <= x <= READABLE[1] for x in d["scores"].values())
        out = vk_panel._numbers(numbers)
        return {**out, "scores": d["scores"], **({} if out["readable"] else {"cause": "a score outside 0.25 to 0.75"})}

    def _against_the_fork(self, depths: dict[str, dict]) -> dict | None:
        """At a second reading, 256 searches: the newest four against the fork's own, when both met the same opponent."""
        e, d = self.earlier, depths["256"]
        if e is None or e.held or d["missing"] or not d["opponents"] or d["opponents"][-1] != self.opponent_before("256"):
            return None
        theirs, missing = e.side("256", d["opponents"][-1], OLD)
        if missing:
            return None
        return vk_panel._numbers(tm._contrast({(256, NEW): d["panel"][256, NEW], (256, OLD): theirs}, (256,), pair=(NEW, OLD)))

    def decide(self, unread: str | None = None) -> dict:
        """The decision. ``unread``: why cells that are missing will not be played."""
        depths = {s: self.depth(s) for s in DEPTHS}
        self._outside_the_plan(depths)
        missing = [x for d in depths.values() for x in d["missing"]]
        tm._need(bool(missing) is (unread is not None), f"{len(missing)} cells are missing: play them, or say with --unread why they will not be"
                 if missing else "no cell is missing: --unread is for a reading that cannot be completed")
        reads = {s: self._read(depths[s], s) for s in DEPTHS}
        point = reads["256"]["point"] if reads["256"]["readable"] else None
        out = {"run": str(self.run), "line": self.line, "generation": self.generation, "since": self.before, "nets": {x: self.four(x) for x in (NEW, OLD)},
               "point": point, "at": reads, "opponents": {s: d["opponents"] for s, d in depths.items()},
               "pilot": {s: d["pilot"] for s, d in depths.items()}, "first_scores": {s: d.get("first_scores") for s, d in depths.items()},
               "against_the_fork": self._against_the_fork(depths), "missing": missing, "unread": unread, "openings": list(self.t.book),
               "search": vp_panel.SEARCH, "played_at": self.start["revision"]}
        if self.closing:
            return {**out, "closing": True}  # it decides nothing: there is no ``goes_on`` to be used
        assert self.index is not None
        least = self.asks.readings[self.index]["least"]
        return {**out, "reading": self.index + 1, "least": least, "goes_on": None if point is None else point >= least,
                "rule": "the point estimate at 256 searches, the newest four nets minus the older four; below the least the line ends"}


def recount(run: Path, bank: Path, decision: Path, end_sha: str, last: bool = False) -> dict:
    """The decision of a reading that decides, recounted from the cells beside it. ``last``: a closing one too, for a chain that begins
    anew where this one ended."""
    d = tm._json(decision)
    tm._need(last or "goes_on" in d, "a closing reading lets no link start")
    data = json.loads(json.dumps(Reading(run, bank, decision.parent, end_sha, closing="goes_on" not in d).decide(d["unread"])))
    tm._need(same_decision(data, d), "decision does not recount")
    return d


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("action", choices=("next", "argv", "seal", "decide", "check"))
    for name in ("run", "bank", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--end-sha256", required=True)
    p.add_argument("--closing", action="store_true")
    p.add_argument("--label")
    p.add_argument("--decision-out", type=Path)
    p.add_argument("--unread")
    p.add_argument("--lost", nargs="+", default=[])
    a = p.parse_args()
    r = Reading(a.run, a.bank, a.out, a.end_sha256, a.closing)
    if a.action == "next":
        print("\n".join(r.to_play(tuple(a.lost))))
    elif a.action == "argv":
        print("\n".join(r.argv(a.label)))
    elif a.action == "seal":
        r.scores_of(r.find(a.label), commit=True)
    else:
        file: Path | None = a.decision_out
        if file is None or file.parent != a.out:
            raise ValueError("the decision lies beside its cells")
        stored = tm._json(file) if a.action == "check" else None
        data = json.loads(json.dumps(r.decide(a.unread if stored is None else stored["unread"])))
        if stored is not None:
            tm._need(same_decision(data, stored), "decision does not recount")
            print("decision recounts")
            return 0
        write_decision(file, data)
        print(json.dumps(data, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
