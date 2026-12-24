"""A line that goes on for days: a chain of ordinary runs of one table, its links, each continued from the sealed end of an earlier one.

A table with a ``chain`` describes one line and nothing beside it. Every link is claimed, supervised, sealed and verified as any run
with a table (scripts/run_control.py). A link's directory is ``<NAME>-<number>-<date>``, and the line keeps the letter and the
numbering of the line it was forked from. Here is what one link knows of the ones before it:

  - ``parent.chain`` in its start record: the fork, every link so far with its end seal, and every reading held. It is read from the
    parent link's sealed start record and grows by one entry, so that the last end seal vouches for all of it.
  - The permit of the line, one file for all links: the table, the pin, the folder in which the links lie, how many links, how many
    days since the first claim. Each link's own permit names it by its digest, so a change of it is a new file, never a change of the
    old one. A file ``<NAME>-REVOKED`` beside the links stops every later claim under any permit, and nothing that runs.
  - The readings: a panel of the newest four nets against the four of the last reading (of the fork at first) is due at the first
    change of link after so many generations, and its decision file must say that the line goes on. A reading that could not be
    read (``goes_on`` null) stops nothing and is due again at the next change; the second one in a row needs the line's permit.
  - A closed link (scripts/run_close.py) ends at its last sound generation, and the next one counts its false resignations on. It
    runs at the pin that the close's permit named, or the line's permit names the closed link in ``repinned``.
  - A link that made no generation is skipped: the next one continues the same parent, and the line's permit names the skipped one,
    which must be closed too, unless it ended in its claim. No other directory of the line may stand beside a claim, so two links
    cannot continue one parent. A link of another table that went on from this chain must have been given up in the same way
    (``passed_by``); no permit names it.
  - Where a chain has ended, by its own reading, its links or its days, another table may begin a chain anew (``begun_anew``): with a
    fork, days and readings of its own, if the last reading made there lies where that table says. Only one can begin at a link.

CPU only.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from scripts import run_table
from scripts.run_table import Table
from scripts.tied_prepare import check, read, sha

NAME = re.compile(r"(?P<table>[A-Z]{2})-(?P<link>\d{2})-\d{8}")
CLOSED = "closed.json"  # a closed link's record of it (scripts/run_close.py)
DAY_NS = 86400 * 10**9
PERMIT = {"line", "table", "revision", "folder", "links", "days", "skipped", "repinned", "goes_on_unread"}


def named(run: str) -> tuple[str, int | None]:
    """(the table's name, the link's number or None) in the name of a run's directory, or in the front part of one."""
    m = NAME.fullmatch(run) or NAME.fullmatch(run + "-00000000")
    return (m["table"], int(m["link"])) if m else (run.partition("-")[0], None)


def counted(si: dict, run: Path) -> dict:
    """The start record with the count of the generations that a closed link was sealed with; of any other run as it is."""
    if not os.path.lexists(run / CLOSED):
        return si
    c = read(run / CLOSED)
    return {**si, "n": {x: c["last"] - si["bases"][x] for x in si["n"]}}


# ── What a link knows of the line ──────────────────────────────────────────


def own(chain: dict, t: Table) -> list[dict]:
    """The links that this table made. A chain that goes on from a link of another one holds that one's links before them."""
    return [x for x in chain["links"] if named(Path(x["run"]).name)[0] == t.name]


def behind(chain: dict) -> list[str]:
    """The runs of the chain's links, and first of all that of the link where it began anew."""
    fork = chain["fork"]["run"]
    return [*([fork] if named(Path(fork).name)[1] is not None else []), *(x["run"] for x in chain["links"])]


def passed_by(run: Path, chain: dict) -> list[str]:
    """The links of other tables beside ``run`` that went on from a link of ``chain`` and are not in it, or from the link where it began
    anew. One without a start record may have been about to. So a second chain cannot begin anew where one did already, also when the
    first one's reading has sent the line back: nothing here can tell that one from a chain that runs."""
    there = set(behind(chain))
    beside = [d for d in sorted(run.parent.iterdir()) if there and str(d) not in there and named(d.name)[1] is not None
              and named(d.name)[0] != named(run.name)[0]]
    return [d.name for d in beside if not os.path.lexists(d / "start.json") or read(d / "start.json")["parent"]["run"] in there]


def claim_lock(run: Path, chain: dict) -> Path:
    """What a claim holds beside the links. Two claims at the same moment see no neighbour, so those that could go on from one parent hold
    the same file: it has the name of the first table of the chain that the parent lies in, also for a chain that begins anew there."""
    links = chain["links"]
    if not links and named(Path(chain["fork"]["run"]).name)[1] is not None:
        links = [*read(Path(chain["fork"]["run"]) / "start.json")["parent"]["chain"]["links"], chain["fork"]]
    return run.parent / f"{named(Path(links[0]['run'] if links else run).name)[0]}-CLAIM.lock"


def goes_on(checks: Any, t: Table) -> None:
    """``t`` may go on from a link of the chain ``checks``: it is read as that line was, so that a reading compares across the change."""
    other = [k for k in ("days", "readings", "band") if getattr(checks.t.chain, k) != getattr(t.chain, k)]
    other += [k for k in ("book", "ladder", "start_rungs", "pilot_chunks") if getattr(checks.t, k) != getattr(t, k)]
    check(not other, f"the readings of {checks.t.name} go on in {t.name}, and these differ: {other}")


def begun(run: Path, end_sha: str, line: str, base: int, revision: str, decision: dict) -> dict:
    """The chain of a first link: its fork, the sealed run and line that the table names, with its panel's decision."""
    return {"fork": {"run": str(run), "end_sha256": end_sha, "line": line, "base": base, "revision": revision, "decision": decision},
            "links": [], "readings": []}


def begun_anew(ended: dict, old: Table, d: dict, decision: dict, t: Table) -> dict:
    """The chain that begins where another one, of the table ``old``, ``ended``, at its last link: that link is the fork, and the days and
    the readings count from there. ``d``: the recounted decision of the last reading that was made there, in the file ``decision``; where
    ``old`` had one due it is that one, and no closing reading takes its place. What a closed link leaves to the next one, it leaves to
    this chain's first; and ``causes``, for which links of the line were closed so far, are never forgotten (run_close.record)."""
    last, base = ended["links"][-1], generation(ended)
    assert t.last_reading is not None
    least, below = t.last_reading
    check((d["run"], d["generation"]) == (last["run"], base), "the reading is of another generation")
    check("goes_on" in d or due(ended, old) is None, f"at generation {base} a reading of {old.name} was due, and the permit names a closing one")
    check(d["point"] is not None and (least is None or d["point"] >= least) and (below is None or d["point"] < below),
          f"the last reading at generation {base} says {d['point']}, and {t.name} begins only {'' if least is None else f'from {least} on'}"
          f"{'' if None in (least, below) else ' and '}{'' if below is None else f'below {below}'}")
    return {"fork": {"run": last["run"], "end_sha256": last["end_sha256"], "line": t.parent_line, "base": base, "revision": last["revision"],
                     "decision": decision, "closed": last["closed"], "resignations": last["resignations"], "causes": causes(ended)},
            "links": [], "readings": []}


def causes(chain: dict) -> list[str]:
    """For which causes links of the line were closed, those before this chain began anew among them."""
    return [*chain["fork"].get("causes", []), *(x["closed"]["cause"] for x in chain["links"] if x["closed"] is not None)]


def grown(run: Path, end_sha: str, line: str, pst: dict, end: dict) -> dict:
    """The chain with the sealed link ``run`` added. ``pst``: its start record, ``counted``."""
    chain = pst["parent"]["chain"]
    entry = {"run": str(run), "end_sha256": end_sha, "revision": pst["revision"], "claimed": pst["wall"], "base": pst["bases"][line],
             "n": pst["n"][line], "closed": None, "resignations": None}
    if "closed" in end:
        rows, before = end["generations"][line], carried(chain)
        entry["closed"] = {k: end["closed"][k] for k in ("cause", "last", "amendment", "revision", "rejected")}
        entry["resignations"] = {k: sum(r[k] for r in [*before, *rows]) for k in ("played_out", "wrong")}
    return {**chain, "links": [*chain["links"], entry]}


def carried(chain: dict) -> list[dict]:
    """The false resignations that the link after ``chain`` counts on from: a closed link's, and none after a full one. A close
    would otherwise give the stop's count a new start."""
    return [x["resignations"] for x in newest(chain) if x.get("resignations") is not None]


def newest(chain: dict) -> list[dict]:
    """What the next link of ``chain`` continues: its newest link, or its fork."""
    return chain["links"][-1:] or [chain["fork"]]


def generation(chain: dict) -> int:
    """The line's last sealed generation."""
    return chain["links"][-1]["base"] + chain["links"][-1]["n"] if chain["links"] else chain["fork"]["base"]


def held(chain: dict) -> list[dict]:
    return [r for r in chain["readings"] if r["goes_on"] is not None]


def due(chain: dict, t: Table) -> int | None:
    """The index of the reading that is due at the end of the newest link, or None. The newest link must have made the four nets."""
    assert t.chain is not None
    done = held(chain)
    if len(done) == len(t.chain.readings) or not chain["links"] or chain["links"][-1]["n"] < run_table.N_MIN:
        return None
    since = done[-1]["generation"] if done else chain["fork"]["base"]
    return len(done) if generation(chain) - since >= t.chain.readings[len(done)]["generations"] else None


def with_reading(chain: dict, d: dict, decision: dict) -> dict:
    """The chain with the reading that its last link's end called for. ``d``: the recounted decision, in the file ``decision``."""
    check((d["run"], d["generation"]) == (chain["links"][-1]["run"], generation(chain)), "the reading is of another generation")
    check(d["goes_on"] is not False, f"the reading at generation {d['generation']} ends the line: {d['point']} at 256 searches is below "
                                     f"{d['least']}")
    return {**chain, "readings": [*chain["readings"], {"reading": d["reading"], "generation": d["generation"], "goes_on": d["goes_on"],
                                                      "opponents": d["opponents"], "decision": decision}]}


def unread_in_a_row(chain: dict) -> list[int]:
    """The generations of the readings since the last one that could be read."""
    out: list[int] = []
    for r in chain["readings"]:
        out = [] if r["goes_on"] is not None else [*out, r["generation"]]
    return out


# ── The line's permit ──────────────────────────────────────────────────────


def permitted(entry: Any, revision: str, t: Table, definition: dict, link: int) -> dict:
    """The line's permit that a link's names, as far as it says the same on every day."""
    check(isinstance(entry, dict) and set(entry) == {"file", "sha256"}, "line_permit fields")
    path = Path(str(entry["file"]))
    check(path.is_absolute() and sha(path) == entry["sha256"], "the line's permit digest")
    p = read(path)
    check(set(p) == PERMIT and type(p["links"]) is int and type(p["days"]) is int
          and all(isinstance(p[k], list) for k in ("skipped", "repinned", "goes_on_unread")), "the line's permit fields")
    check((p["line"], p["table"], p["revision"]) == (t.name, definition["sha256"], revision),
          "the line's permit is for another table or another pin")
    assert t.chain is not None
    check(1 <= p["links"] <= t.chain.links and 1 <= p["days"] <= t.chain.days, f"the line's permit goes beyond the table's {t.chain.links} "
                                                                             f"links and {t.chain.days} days")
    check(1 <= link <= p["links"], f"link {link}: the line's permit is for {p['links']}")
    return p


def may_claim(a: dict, t: Table, now: int) -> None:
    """What only a claim asks: the time, the revocation, the links beside this one, and a second unread reading. A link that runs
    asks none of it again."""
    file, run, chain = Path(a["line_permit"]["file"]), Path(a["run"]), a["parent"]["chain"]
    p = read(file)
    check(not os.path.lexists(run.parent / f"{t.name}-REVOKED"), "the line's permit is revoked")
    check(p["folder"] == str(run.parent), f"the line's permit is for links in {p['folder']}")
    passed = passed_by(run, chain)
    closes = closes_before(run, chain, [*p["skipped"], *passed])
    for name, closed, _ in closes[-1:]:
        check(a["revision"] == closed["revision"] or name in p["repinned"], f"{name} was closed for the pin {closed['revision']}, and this is {a['revision']}")
    check(all(not closed["rejected"] or a["revision"] != pin for _, closed, pin in closes), "a rejected generation is not played again at the same pin")
    starts = [run.parent / x / "start.json" for x in p["skipped"]]
    since = min([now, *(x["claimed"] for x in chain["links"]), *(read(x)["wall"] for x in starts if os.path.lexists(x))])
    check(now <= since + p["days"] * DAY_NS, f"the line's permit ended {p['days']} days after the first link's claim")
    mine = {Path(x["run"]).name for x in own(chain, t)}
    check(all(Path(x).parent == run.parent for x in behind(chain)), "the links of a line lie side by side")  # else no neighbour is seen
    beside = {d.name for d in run.parent.iterdir() if named(d.name)[0] == t.name and named(d.name)[1] is not None and d.name != run.name}
    check(beside == mine | set(p["skipped"]), f"beside this link lie {sorted(beside)}; it follows {sorted(mine)}, and the line's permit "
                                              f"skips {sorted(p['skipped'])}")
    for x in [*p["skipped"], *passed]:
        check(not own_generations(run.parent / x), f"{x} sealed generations of its own: it is continued, and not skipped")
    numbers = [named(x)[1] for x in (*sorted(beside), run.name)]
    check(numbers == list(range(1, len(numbers) + 1)), f"the links' numbers {numbers} do not follow on")
    unread = unread_in_a_row(chain)
    check(len(unread) < 2 or unread[-1] in p["goes_on_unread"], f"the readings at generations {unread} could not be read: the line's permit "
                                                                "must name the last one to go on")


def closes_before(run: Path, chain: dict, given_up: list[str]) -> list[tuple[str, dict, str]]:
    """(link, its close, the pin it ran at) of the closed links whose place this one takes or whose end it continues, the newest last."""
    def instead(x: str, si: dict) -> bool:
        return (named(x)[1] or 0) > after if named(x)[0] == named(run.name)[0] else si["parent"]["run"] == last[0]["run"]

    last = newest(chain)
    out = [(Path(x["run"]).name, x["closed"], x["revision"]) for x in last if x.get("closed") is not None]
    after = max((named(x)[1] or 0 for x in (Path(y["run"]).name for y in last) if named(x)[0] == named(run.name)[0]), default=0)
    closed = [(x, read(run.parent / x / CLOSED), read(run.parent / x / "start.json")) for x in given_up if os.path.lexists(run.parent / x / CLOSED)]
    return out + [(x, c, si["revision"]) for x, c, si in sorted(closed, key=lambda y: y[2]["wall"]) if instead(x, si)]


def own_generations(run: Path) -> list[str]:
    """The generations that this link sealed itself; none when it ended before its start record or its copy was made."""
    if not os.path.lexists(run / "start.json"):
        return []
    si = read(run / "start.json")
    return [f"{x}-{int(p.parent.name[4:])}" for x in si["lines"] for p in sorted((run / x / "loop").glob("gen_*/phase.json"))
            if int(p.parent.name[4:]) > si["bases"][x]]
