"""VLC's fixed Stockfish panel: VTP's cells and estimator for M, L, W and the Q244-Q247 pool.

Builds match arguments and audits the producer's files. No execution and no imports from the
bank. Deciding contrasts on each line's last four averages: L minus M (both depths) and W minus M
(256 simulations; 100 reported). Reported pool: M minus Q. A line stopped by its false-resignation
stop plays no cells and reads STOPPED.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import tied_matches as tm
from scripts.tied_prepare import PARENT_PIN
from scripts.vlc_checks import BASE, N, SOURCE

RUNGS = {"100": "e2350", "256": "n768"}
PANEL = ("M", "L", "W", "Q")
EVENT = "scratch-vlc"


def plan(stopped: frozenset[str] = frozenset()) -> list[dict]:
    """The cells in their fixed order: block, depth, chunk, then M, L, W, Q; 128 with no stopped line."""
    last = {"M": BASE + N, "L": BASE + N, "W": BASE + N, "Q": BASE}
    rows = []
    for j, block in enumerate(tm.BLOCKS):
        for s in tm.DEPTHS:
            rung = RUNGS[str(s)]
            for chunk in block:
                for line in (x for x in PANEL if x not in stopped):
                    g = last[line] - 3 + j
                    rows.append({"label": f"{rung}_{line}{g}_s{s}_c{chunk}", "line": line, "generation": g,
                                 "sims": s, "rung": rung, "chunk": chunk})
    return rows


def _train_dir(run: Path, bank: Path, row: dict) -> Path:
    g = row["generation"]
    if row["line"] == "Q":
        return bank / SOURCE / f"loop/gen_{g:04d}/train"
    return run / row["line"] / f"loop/gen_{g:04d}/train"


def _source(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    g = row["generation"]
    train = _train_dir(run, bank, row)
    model, manifest = train / "model_avg.pt", train / "manifest.json"
    m = tm._json(manifest)
    pin = PARENT_PIN if row["line"] == "Q" else start["revision"]
    tm._need(
        m["schema"] == "SIMPLE_RL_STAGE_V1"
        and m["stage"] == "train"
        and m["generation"] == g
        and m["git"] == {"sha": pin, "dirty": False},
        "train producer",
    )
    arch = m["config"]["arch"]
    tm._need(
        not any(k.startswith("loop_") for k in arch)
        and arch["_schema_version"] == 20
        and arch["num_layers"] == 8
        and arch["embed_dim"] == 256
        and arch["qkv_projection"] == "split",
        "checkpoint architecture",
    )
    realised = m["config"]["realised"]
    tm._need(realised["device"] in ("cuda", "cuda:0"), "train device")
    digest = tm._sha(model)
    tm._need(
        m["outputs"]["model_avg"] == {"path": str(model), "sha256": digest}
        and m["summary"]["weight_average"]["sha256"] == digest
        and realised["weight_average"]["sha256"] == digest,
        "playing EMA seal",
    )
    torch = producer_torch(run, start)
    tm._need(m["runtime"]["torch"] == torch, "torch stack")
    return model, digest, manifest, torch


def producer_torch(run: Path, start: dict) -> str:
    """Every cell, Q's included, is played on the torch stack that produced the new lines."""
    producer = tm._json(run / f"M/loop/gen_{BASE + 1:04d}/train/manifest.json")
    tm._need(producer["git"] == {"sha": start["revision"], "dirty": False}, "producer manifest")
    return producer["runtime"]["torch"]


def _inputs(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    tm._need(row in plan(), "unplanned cell")
    tm._need(start["rungs"] == RUNGS and len(set(start["syzygy"].split(":"))) == 2, "rungs or tablebases")
    tm._need(
        tm._sha(bank / tm.SF) == tm.SF_SHA
        and tm._sha(bank / tm.BOOK) == tm.BOOK_SHA
        and tm._sha(bank / tm.REF) == tm.REF_SHA,
        "opponent, book or reference digest",
    )
    return _source(run, bank, start, row)


def argv(run: Path, bank: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = _inputs(run, bank, start, row)
    return tm.match_argv(bank, run / "cells", row, model, digest, start["syzygy"], EVENT)


def _audit(run: Path, bank: Path, start: dict, row: dict, *, commit: bool) -> tuple[dict, dict]:
    source = _inputs(run, bank, start, row)
    label = row["label"]
    directory = run / "cells" / label
    lo = 100 * row["chunk"]
    book = [json.loads(x) for x in tm._read(bank / tm.BOOK).splitlines()[lo : lo + 100]]
    names = [f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json"]
    data = {name: tm._read(directory / name) for name in names}
    settings, games, summary = data.values()
    nodes = tm._settings(bank, row, start, source, json.loads(settings, object_pairs_hook=tm._pairs), book)
    sm = json.loads(summary, object_pairs_hook=tm._pairs)
    scores = tm._games(games, row, book, nodes, source[1], sm)
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()}
    hashes["start.json"] = tm._sha(run / "start.json")
    hashes["source_manifest"] = tm._sha(source[2])
    marker = directory / "DONE"
    if commit and not marker.exists():
        tm._seal(marker, hashes)
    tm._need(tm._json(marker) == hashes, f"{label}: evidence changed")
    return scores, sm


def check(run: Path, bank: Path, start: dict, row: dict) -> None:
    """Seal a newly completed cell or reverify its original marker."""
    _audit(run, bank, start, row, commit=True)


def pool_word(depths: dict) -> str:
    """M minus Q: PROGRESS, REGRESSION, UNCLEAR or UNREAD."""
    return {"HELPS": "PROGRESS", "HARM": "REGRESSION", "NOT RESOLVED": "UNCLEAR", "UNREAD": "UNREAD"}[
        tm._word(depths)
    ]


def w_word(depths: dict) -> str:
    """W minus M: the owner's yardstick is 256 simulations alone; 100 is reported."""
    d = depths["256"]
    if not d["readable"]:
        return "UNREAD"
    if d["lo"] > 0:
        return "HELPS"
    if d["hi"] < 0:
        return "HARM"
    return "NOT RESOLVED"


def consequence(words: dict[str, str], w256: dict[str, float], pool: str) -> dict:
    """Registered next step. A pool REGRESSION overrides everything: the next run starts from Q247 with the old
    settings, whatever L and W read. Otherwise both HELPS: the larger 256-sim estimate (the combination was not
    tested); one HELPS: that line; else M. An UNREAD pool is reported and overrides nothing."""
    out: dict = {"pool": pool, "combination_tested": False, "overridden": {}}
    if pool == "REGRESSION":
        out.update(main_line_next=f"Q{BASE} with Q{BASE}'s settings", overridden=dict(words))
        return out
    helps = [x for x in ("L", "W") if words[x] == "HELPS"]
    pick = max(helps, key=lambda x: w256[x]) if helps else "M"
    out["main_line_next"] = f"{pick}{BASE + N}"
    return out


def decide(run: Path, bank: Path, start: dict, stopped: frozenset[str] = frozenset()) -> dict:
    """Require every registered seal. Never create a missing marker."""
    rows = plan(stopped)
    seen = {p.parent.name for p in (run / "cells").glob("*/DONE")}
    tm._need(seen == {row["label"] for row in rows}, "missing or extra DONE")
    panel: dict = {(s, line): {} for s in tm.DEPTHS for line in PANEL}
    times: dict = {s: {line: {} for line in PANEL} for s in tm.DEPTHS}
    for row in rows:
        s, line = row["sims"], row["line"]
        scores, sm = _audit(run, bank, start, row, commit=False)
        panel[s, line].update(scores)
        for k in ("wall_s", "ours_search_s", "lc0_wall_s", "unresolved_max_plies"):
            times[s][line][k] = times[s][line].get(k, 0) + sm[k]
    out: dict = {"totals": times, "stopped": sorted(stopped)}
    words: dict[str, str] = {}
    w256: dict[str, float] = {}
    for line in ("L", "W"):
        if line in stopped:
            words[line] = "STOPPED"
            continue
        read = tm._readout(panel, RUNGS, (line, "M"))
        words[line] = read["word"] if line == "L" else w_word(read["depths"])
        read["word"] = words[line]
        out[f"{line}-M"] = read
        w256[line] = read["depths"]["256"].get("diff", float("-inf"))
    pool = tm._readout(panel, RUNGS, ("M", "Q"))
    pool["word"] = pool_word(pool["depths"])
    out.update(words=words, pool=pool, consequence=consequence(words, w256, pool["word"]))
    return out
