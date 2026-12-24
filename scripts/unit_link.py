"""How far ahead is the SL base, in the unit in which the scratch line's growth is counted (Elo against Stockfish at 256 searches)?

One card cell: the SL base, the line's nets 612-615 and its nets 492-495 play the same openings against the same Stockfish
(2,048 nodes) with the panels' own search. Record: docs/experiments/2026-12-24-unit-link.md. The games are played by the panels'
runner (``tied_matches.match_argv``); this module plans the cells, checks and seals them, and reads them. CPU only.

    python scripts/unit_link.py next   --inputs I --bank B --out O            # the next cell's label, or nothing
    python scripts/unit_link.py argv   --inputs I --bank B --out O --label L  # the runner's arguments, one a line
    python scripts/unit_link.py seal   --inputs I --bank B --out O --label L
    python scripts/unit_link.py decide --inputs I --bank B --out O            # writes O/decision.json, once
    python scripts/unit_link.py check  --inputs I --bank B --out O            # recounts it

``I/start.json`` names the runner's revision, its PyTorch build, the tablebases and the nets' files; the digests are the
registered ones below. ``I/vp`` holds VP's 16 sealed cells of the nets 492-495 against 1,024 nodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm

NETS = {
    "A-492": "ab0beee07f634ae55ea5d98b358dd21d27ad7ddfb7f54619a88d9cb1ee7f709f",
    "A-493": "b52f832495b5ea90630dafd05771759b5c178aa4261709021e41e890cfd051ac",
    "A-494": "df145031fc31038882890483756f9dab22e25809780c2729402aae90c44ac5ea",
    "A-495": "457c65df7ab28c8baaa6c7da3d2cbae96d52c833cf5ace31a8dcc33d231e6bcb",
    "A-612": "121f2d7db735a48928a5c04a9c2df431fe93cd28a47361a1528866e7a6d996e4",
    "A-613": "ab4716ed9d000ea59799d989e4610bd5ec2479e8b3a990893a4b711776b1512d",
    "A-614": "724111b6d55163ffbd150e1fa252e58173c74e5677c7c2f5d6cfba2f1ce67994",
    "A-615": "32802daae0c8ff722f05219af750d3bc72f13a890b3731940cf0314772e5953a",
    "SL": "a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0",
}
OLD, NEW = ("A-492", "A-493", "A-494", "A-495"), ("A-612", "A-613", "A-614", "A-615")
BOOK = ("openings_vp/vp_2400.jsonl", "e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c")
CHUNKS = (0, 2, 4, 6)  # in VP's panel A-492 played chunk 0, A-493 chunk 2, A-494 chunk 4 and A-495 chunk 6
COMMON, UPPER = "n2048", "n4096"
PANEL, USUAL = {"q_spread_floor": 2.0}, {"c_scale": 0.1}  # the panels' search; the one the SL base's own matches used
BAND = (0.15, 0.85)  # a score outside it is not turned into a distance at that opponent

VP_BLOCKS = {"A-492": (0, 1, 8, 9), "A-493": (2, 3, 10, 11), "A-494": (4, 5, 12, 13), "A-495": (6, 7, 14, 15)}
VP_DIGEST = "a481aad9a34a60fb64ace2c8766ac4d4e81a180fefedec9d5d5b5e735c009fcb"  # over "<label> <sha256 of its DONE>" lines, sorted

# Stockfish against Stockfish (record of 2026-12-14), Elo and standard error, the two inner steps taken as independent
STEPS = {"n1024-n2048": (214.6, 15.7), "n2048-n4096": (204.3, 14.2)}
NET_TERM = 25.0  # variance of a mean of four neighbouring nets around the line: half of the panels' 50 for four against four
LAW, LAW_SE = 158.0, 34.0 / 1.96  # Elo an e-fold of generations, record of the long line, with VP's reading
CENTRE = {"old": 493.5, "new": 613.5}
LAST = 615  # the generation from which days are counted
PACE = 250  # generations a day: 86,400 s / 296 s (median of A-617 to A-623) at 85 % of the time
DYING_LEFT = 52.0  # all that is left from A-613.5 if the rate dies at its best fit (276 generations)
ZONES = ((300.0, "WEEKS"), (600.0, "MONTHS"), (math.inf, "NOT BY RUNNING ALONE"))


def elo(p: float) -> float:
    return 400 * math.log10(p / (1 - p))


# ── The cells ──────────────────────────────────────────────────────────────


def row(net: str, rung: str, chunk: int, *, usual: bool = False) -> dict[str, Any]:
    return {"label": f"{rung}_{net}{'-usual' if usual else ''}_s256_c{chunk}", "net": net, "sims": 256, "rung": rung, "chunk": chunk,
            "gumbel": dict(USUAL if usual else PANEL), "book": BOOK, "side": "usual" if usual else side_of(net)}


def side_of(net: str) -> str:
    return "SL" if net == "SL" else "old" if net in OLD else "new"


def main_rows() -> list[dict]:
    """Twelve cells that decide. One chunk of openings after the other, so that a stopped run holds equal parts of all sides."""
    return [row(net, COMMON, c) for j, c in enumerate(CHUNKS) for net in (NEW[j], "SL", OLD[j])]


def later_rows(far: bool) -> list[dict]:
    """After them: the SL base against 4,096 nodes (two chunks as a check, all four if the common opponent was too weak for it),
    then two chunks with its usual search against the opponent that its distance is read from."""
    rung = UPPER if far else COMMON
    return [*(row("SL", UPPER, c) for c in (CHUNKS if far else CHUNKS[:2])), *(row("SL", rung, c, usual=True) for c in CHUNKS[:2])]


def every_row() -> dict[str, dict]:
    return {r["label"]: r for r in (*main_rows(), *later_rows(False), *later_rows(True))}


# ── A cell's files ─────────────────────────────────────────────────────────


def start_record(inputs: Path) -> dict:
    start = tm._json(inputs / "start.json")
    tm._need(set(start) == {"revision", "torch", "syzygy", "nets"} and set(start["nets"]) == set(NETS), "start record")
    tm._need(len(start["revision"]) == 40 and len(set(start["syzygy"].split(":"))) == 2, "revision or tablebases")
    return start


def argv(inputs: Path, bank: Path, out: Path, cell: dict) -> list[str]:
    start = start_record(inputs)
    model = Path(start["nets"][cell["net"]])
    tm._need(tm._sha(bank / tm.SF) == tm.SF_SHA and tm._sha(bank / BOOK[0]) == BOOK[1], "opponent or book digest")
    tm._need(tm._sha(model) == NETS[cell["net"]], f"{cell['net']}: another net")
    # the owner's own jobs may keep the card beside the games, as in the line's readings: it changes their time and not their moves
    return [*tm.match_argv(bank, out / "cells", cell, model, NETS[cell["net"]], start["syzygy"], "unit-link"), "--share-gpu"]


def audit(inputs: Path, bank: Path, out: Path, cell: dict, *, commit: bool) -> dict[int, float]:
    """The score of each opening of one cell, after the panels' own checks of its settings and games. ``commit`` seals it."""
    start, label = start_record(inputs), cell["label"]
    book_file = bank / BOOK[0]
    tm._need(tm._sha(bank / tm.REF) == tm.REF_SHA and tm._sha(book_file) == BOOK[1], "reference or book digest")
    book = [json.loads(x) for x in tm._read(book_file).splitlines()[100 * cell["chunk"]: 100 * (cell["chunk"] + 1)]]
    names = [f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json"]
    data = {n: tm._read(out / "cells" / label / n) for n in names}
    settings, games, summary = (data[n] for n in names)
    digest = NETS[cell["net"]]
    source = (Path(start["nets"][cell["net"]]), digest, None, start["torch"])
    nodes = tm._settings(bank, cell, start, source, json.loads(settings, object_pairs_hook=tm._pairs), book)
    scores = tm._games(games, cell, book, nodes, digest, json.loads(summary, object_pairs_hook=tm._pairs))
    hashes = {n: hashlib.sha256(x).hexdigest() for n, x in data.items()} | {"start.json": tm._sha(inputs / "start.json")}
    marker = out / "cells" / label / "DONE"
    if commit and not marker.exists():
        tm._seal(marker, hashes)
    tm._need(tm._json(marker) == hashes, f"{label}: evidence changed")
    return scores


def banked(inputs: Path, bank: Path) -> dict[int, float]:
    """The nets 492-495 against 1,024 nodes, from VP's sealed panel: 1,600 openings of the same file."""
    labels = {f"n1024_{net}_s256_c{c}": (net, c) for net, chunks in VP_BLOCKS.items() for c in chunks}
    marks = {x: tm._read(inputs / "vp" / x / "DONE") for x in labels}
    lines = "".join(f"{x} {hashlib.sha256(marks[x]).hexdigest()}\n" for x in sorted(marks))
    tm._need(hashlib.sha256(lines.encode()).hexdigest() == VP_DIGEST, "VP's cells")
    tm._need(tm._sha(bank / BOOK[0]) == BOOK[1], "book digest")
    book = [json.loads(x) for x in tm._read(bank / BOOK[0]).splitlines()]
    out: dict[int, float] = {}
    for label, (net, c) in labels.items():
        d, sealed = inputs / "vp" / label, json.loads(marks[label])
        games, summary = tm._read(d / f"games_{label}.jsonl"), tm._read(d / f"summary_{label}.json")
        tm._need(hashlib.sha256(games).hexdigest() == sealed[f"games_{label}.jsonl"]
                 and hashlib.sha256(summary).hexdigest() == sealed[f"summary_{label}.json"], f"{label}: evidence changed")
        out |= tm._games(games, {"label": label, "sims": 256, "chunk": c}, book[100 * c: 100 * (c + 1)], 1024, NETS[net], json.loads(summary))
    return out


# ── The reading ────────────────────────────────────────────────────────────


def part(scores: dict[int, float], sign: float = 1.0) -> tuple[float, dict[int, float]]:
    """(the Elo of a mean score, what each opening adds to its error), both times ``sign``."""
    p = statistics.mean(scores.values())
    tm._need(0 < p < 1, "a side that won or lost every game has no Elo")
    g = sign * 400 / (math.log(10) * p * (1 - p) * len(scores))
    return sign * elo(p), {i: g * (x - p) for i, x in scores.items()}


def difference(a: dict[int, float], b: dict[int, float]) -> dict[str, float]:
    """Elo of ``a`` minus Elo of ``b`` and its standard error; an opening that both played counts once, with both results."""
    (x, u), (y, v) = part(a), part(b, -1.0)
    joint = [u.get(i, 0.0) + v.get(i, 0.0) for i in u.keys() | v.keys()]
    return {"point": x + y, "se": math.sqrt(sum(e * e for e in joint))}


def interval(point: float, se: float) -> list[float]:
    return [point - 1.96 * se, point + 1.96 * se]


def when(distance: float, se: float) -> dict[str, Any]:
    """The generation at which a line that follows the logarithm draws level, with the errors of the distance and of the law."""
    x, sd = distance / LAW, math.hypot(se / LAW, distance * LAW_SE / LAW**2)
    g = [CENTRE["new"] * math.exp(x + k * 1.96 * sd) for k in (0, -1, 1)]
    days = [max(0.0, (q - LAST) / PACE) for q in g]
    return {"generation": g[0], "generation_interval": g[1:], "days": days[0], "days_interval": days[1:], "generations_a_day": PACE,
            "if_the_rate_is_dying": "it draws level" if distance <= DYING_LEFT else "never"}


def zone(distance: float) -> str:
    return next(name for limit, name in ZONES if distance <= limit)


def is_far(sl: dict[int, float]) -> bool:
    return statistics.mean(sl.values()) > BAND[1]


def step(name: str, seen: dict[str, float]) -> dict[str, Any]:
    known, known_se = STEPS[name]
    gap = seen["point"] - known
    return {**seen, "interval": interval(seen["point"], seen["se"]), "stockfish_only": known, "differs_by": gap,
            "agrees": abs(gap) <= 1.96 * math.hypot(seen["se"], known_se)}


def read(sides: dict[tuple[str, str], dict[int, float]], vp: dict[int, float]) -> dict[str, Any]:
    """``sides``: the scores by (side, opponent) of every sealed cell. The word needs the twelve main cells, and in the far case
    the SL base's four against 4,096 nodes; everything else is reported only."""
    cells = {f"{s} {r}": {"openings": len(x), "score": statistics.mean(x.values())} for (s, r), x in sides.items()}
    old, new, sl = (sides.get((s, COMMON), {}) for s in ("old", "new", "SL"))
    full = 100 * len(CHUNKS)
    unread = {"word": "UNREAD", "cells": cells}
    if min(map(len, (old, new, sl))) < full:
        return {**unread, "why": "a main cell is missing"}
    if not BAND[0] <= statistics.mean(new.values()) <= BAND[1] or statistics.mean(sl.values()) < BAND[0]:
        return {**unread, "why": "a score outside the band"}
    far, upper = is_far(sl), sides.get(("SL", UPPER), {})
    if far and len(upper) < full:
        return {**unread, "why": "the SL base is too strong for the common opponent and has not finished against the next one"}
    out: dict[str, Any] = {"cells": cells, "read_at": UPPER if far else COMMON}
    d = difference(upper if far else sl, new)
    var = d["se"] ** 2 + NET_TERM
    if far:
        d["point"] += STEPS["n2048-n4096"][0]
        var += STEPS["n2048-n4096"][1] ** 2
    se = math.sqrt(var)
    lo, hi = interval(d["point"], se)
    beyond = far and statistics.mean(upper.values()) > BAND[1]
    out |= {"word": ZONES[-1][1] if beyond else zone(d["point"]),
            "distance": {"point": d["point"], "interval": [lo, hi], "se": se, "games_only_se": d["se"], "at_least_only": beyond},
            "inside_one_zone": beyond or zone(lo) == zone(hi), "when": when(d["point"], se)}
    grown = difference(new, old)
    forecast = LAW * math.log(CENTRE["new"] / CENTRE["old"])
    reported: dict[str, Any] = {
        "new_minus_old": {**grown, "interval": interval(grown["point"], math.sqrt(grown["se"] ** 2 + 2 * NET_TERM)), "law": forecast,
                          "decides": "nothing: the line's own readings at generations 975 and 1455 judge its growth"},
        "step_n1024_n2048": step("n1024-n2048", difference(vp, old))}
    if not far and upper:
        reported["step_n2048_n4096"] = step("n2048-n4096", difference(sl, upper))
    usual = sides.get(("usual", out["read_at"]), {})
    if usual:
        base = upper if far else sl
        u = difference(usual, {i: base[i] for i in usual})
        lo_u, hi_u = interval(u["point"], u["se"])
        reported["usual_minus_panel_search"] = {**u, "interval": [lo_u, hi_u], "stronger": lo_u > 0}
        if lo_u > 0:
            reported["word_with_usual_search"] = zone(d["point"] + u["point"])
    return {**out, "reported": reported}


# ── The commands ───────────────────────────────────────────────────────────


def sealed(out: Path, cell: dict) -> bool:
    return (out / "cells" / cell["label"] / "DONE").exists()


def rows_now(inputs: Path, bank: Path, out: Path) -> list[dict]:
    """The main cells, and once all are sealed the later ones, whose number the SL base's score decides."""
    rows = main_rows()
    if not all(sealed(out, r) for r in rows):
        return rows
    sl: dict[int, float] = {}
    for r in rows:
        if r["side"] == "SL":
            sl |= audit(inputs, bank, out, r, commit=False)
    return rows + later_rows(is_far(sl))


def compute(inputs: Path, bank: Path, out: Path) -> dict[str, Any]:
    rows = rows_now(inputs, bank, out)
    done = {p.parent.name for p in (out / "cells").glob("*/DONE")}
    tm._need(done <= {r["label"] for r in rows}, "a sealed cell outside the plan")
    sides: dict[tuple[str, str], dict[int, float]] = {}
    for r in rows:
        if r["label"] in done:
            sides.setdefault((r["side"], r["rung"]), {}).update(audit(inputs, bank, out, r, commit=False))
    return {**read(sides, banked(inputs, bank)), "missing": [r["label"] for r in rows if r["label"] not in done],
            "played_at": start_record(inputs)["revision"]}


def main(args: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("next", "argv", "seal", "decide", "check"))
    for name in ("--inputs", "--bank", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--label")
    a = ap.parse_args(args)
    where = (a.inputs, a.bank, a.out)
    if a.action == "next":
        print(next((r["label"] for r in rows_now(*where) if not sealed(a.out, r)), ""))
        return 0
    if a.action in ("argv", "seal"):
        cell = every_row().get(a.label)
        if cell is None:
            ap.error(f"no such cell: {a.label}")
        if a.action == "argv":
            print("\n".join(argv(*where, cell)))
        else:
            print(f"{a.label}: sealed, score {statistics.mean(audit(*where, cell, commit=True).values()):.4f}")
        return 0
    data, target = compute(*where), a.out / "decision.json"
    if a.action == "check":
        tm._need(tm._json(target) == json.loads(json.dumps(data)), "the decision file is not what the cells give")
        print(f"the decision file recounts: {data['word']}")
        return 0
    with target.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(json.dumps(data, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
