"""V1P. Reuse sealed VTP T matches against a single pass of the same actors.

The supervisor verifies VTP, the signed actor exports, jobs and timing envelope.
Only score freshly reconstructed checks after those verifications. This module
does not launch jobs, load checkpoints or modify either run.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from scripts import tied_matches as tm

CLOCKS = ("wall_s", "ours_search_s", "lc0_wall_s")


def _canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def schedule(vtp: Path, bank: Path) -> list[dict]:
    """Visit the four selected T generations, including both depths in VTP order."""
    rows = [r for r in tm.plan(vtp, bank) if r["line"] == "T"]
    tm._need(len(rows) == len({r["label"] for r in rows}) == 32, "incomplete T panel")
    return rows


def _actor(vtp, bank, run, row):
    tm._need(any(_canonical(row) == _canonical(r) for r in schedule(vtp, bank)), "unplanned T cell")
    dest = run / "cells" / row["label"]
    tm._need(dest.resolve() == dest and not any(run.is_relative_to(d) for d in (vtp, bank)), "output path")
    actor = run / "actors" / f"{row['generation']}.pt"
    return actor, tm._sha(actor), dest


def argv(vtp: Path, bank: Path, run: Path, row: dict) -> list[str]:
    """Only change checkpoint, digest and destination in the gated match argv."""
    actor, digest, dest = _actor(vtp, bank, run, row)
    args = tm.argv(vtp, bank, row)
    tm._need(args[args.index("--checkpoint-sha256") + 1] != digest, "unchanged two-pass actor")
    for key, value in (
        ("--checkpoint", str(actor)),
        ("--checkpoint-sha256", digest),
        ("--out-dir", str(dest)),
    ):
        args[args.index(key) + 1] = value
    return args


def _files(dest, label, original):
    names = (f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json", f"{label}.pgn")
    expected = set(names) | ({"DONE"} if original else set())
    tm._need({p.name for p in dest.iterdir()} == expected, "match files")
    files = {name: tm._read(dest / name) for name in names}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    settings, games, summary, pgn = files.values()
    tm._need(pgn.count(b'[Event "scratch-vtp ' + label.encode() + b'"]') == 200, "PGN roster")
    return (
        json.loads(settings, object_pairs_hook=tm._pairs),
        games,
        json.loads(summary, object_pairs_hook=tm._pairs),
        hashes,
    )


def _record(scores, sm, hashes):
    offset = sm["pair_offset"]
    tm._need(sm["ours_search_s"] <= sm["lc0_wall_s"] <= sm["wall_s"], "match clocks")
    return {
        "scores": [scores[i] for i in range(offset, offset + 100)],
        "sha256": hashes,
        **{k: sm[k] for k in (*CLOCKS, "W", "D", "L", "unresolved_max_plies", "checkpoint_sha256")},
    }


def check(vtp: Path, bank: Path, run: Path, row: dict, revision: str) -> dict:
    """Rebuild paired scores and bind all raw files. Pair IDs start at chunk × 100."""
    tm._need(re.fullmatch("[0-9a-f]{40}", revision), "producer revision")
    actor, digest, dest = _actor(vtp, bank, run, row)
    label = row["label"]
    old = vtp / "cells" / label
    two, summary = tm._audit(vtp, bank, row, commit=False)
    original, _, prior, old_hashes = _files(old, label, True)
    marker = tm._json(old / "DONE")
    tm._need(
        prior == summary and all(marker[k] == h for k, h in old_hashes.items() if not k.endswith(".pgn")),
        "original cell changed",
    )
    tm._need(digest != prior["checkpoint_sha256"], "unchanged two-pass actor")
    fresh, raw, sm, new_hashes = _files(dest, label, False)
    original["git_head"] = revision
    original["ours"].update(checkpoint=str(actor), sha256=digest)
    for doc in (original, fresh):
        doc.pop("started")
    tm._need(_canonical(original) == _canonical(fresh), "settings drift")
    lo = 100 * row["chunk"]
    book = [json.loads(x) for x in tm._read(bank / tm.BOOK).splitlines()[lo : lo + 100]]
    start = {"revision": revision, "syzygy": tm._json(vtp / "start.json")["syzygy"]}
    nodes = tm._settings(bank, row, start, (actor, digest, None, original["torch"]), fresh, book)
    one = tm._games(raw, row, book, nodes, digest, sm)
    return {
        "row": dict(row),
        "revision": revision,
        "original_seal": tm._sha(old / "DONE"),
        "one": _record(one, sm, new_hashes),
        "two": _record(two, summary, old_hashes),
    }


def score(checks: list[dict]) -> dict:
    """Full panel only. M = one pass, T = original two passes. Positive favors two."""
    tm._need(len(checks) == 32 and len({x["revision"] for x in checks}) == 1, "panel count or revision")
    first = checks[0]["row"]["generation"]
    tm._need(type(first) is int and first > 0, "initial generation")
    panel = {(s, line): {} for s in tm.DEPTHS for line in tm.LINES}
    times = {key: Counter() for key in panel}
    rungs, actors = {}, {}
    layout = ((first + j, s, c) for j, block in enumerate(tm.BLOCKS) for s in tm.DEPTHS for c in block)
    for cell, (generation, sims, chunk) in zip(checks, layout, strict=True):
        rung = rungs.setdefault(str(sims), cell["row"]["rung"])
        tm._need(rung in tm.ELO | tm.NODES, "opponent")
        expected = {
            "generation": generation,
            "sims": sims,
            "chunk": chunk,
            "line": "T",
            "rung": rung,
            "label": f"{rung}_T{generation}_s{sims}_c{chunk}",
        }
        tm._need(_canonical(cell["row"]) == _canonical(expected), "misassigned cell")
        for line, arm in (("M", "one"), ("T", "two")):
            data = cell[arm]
            digest = data["checkpoint_sha256"]
            tm._need(actors.setdefault((generation, line), digest) == digest, "actor changed within block")
            scores = data["scores"]
            tm._need(
                len(scores) == 100
                and all(type(x) in (int, float) and x in (0, 0.25, 0.5, 0.75, 1) for x in scores),
                "opening scores",
            )
            w, d, l, caps = (data[k] for k in ("W", "D", "L", "unresolved_max_plies"))
            tm._need(
                all(type(v) is int and v >= 0 for v in (w, d, l, caps))
                and w + d + l + caps == 200
                and sum(scores) * 4 == 2 * w + d + caps,
                "game count or points",
            )
            tm._need(
                all(type(data[k]) in (int, float) and math.isfinite(data[k]) and data[k] > 0 for k in CLOCKS),
                "invalid timing",
            )
            panel[sims, line].update(enumerate(scores, chunk * 100))
            times[sims, line].update({k: data[k] for k in (*CLOCKS, "W", "D", "L", "unresolved_max_plies")})
        tm._need(actors[generation, "M"] != actors[generation, "T"], "same actor")
    report = tm._readout(panel, rungs)
    for s in tm.DEPTHS:
        report["depths"][str(s)]["totals"] = {line: dict(times[s, line]) for line in tm.LINES}
    return report
