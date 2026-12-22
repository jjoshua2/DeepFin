"""Fixed-rung paired Stockfish panel for VTP. No imports or code execution from the bank.

The driver authenticates start.json, reconstructs the equal-time k.json, validates
lineage and obtains fresh admission before each match. This module only builds
arguments and audits the files emitted by the producer. Settings record the CUDA
device and graph request, not graph replay statistics or physical block calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import statistics
import tempfile
from collections import Counter
from pathlib import Path

BOOK = "openings_ladder3/ladder3_2400.jsonl"
BOOK_SHA = "88f57a51eab63e9b5ee4c8564c769f66e72458660a5cc32305accee265540dcf"
SF = "run_anchor/bin/stockfish"
SF_SHA = "2764e7ef36bee844347586c8025ba81464315352128ef250f8c609f76044a68e"
REF = "run_x_V_V/arenas/g0021_V_vs_Vg16_cs1.0/results.jsonl"
REF_SHA = "c8a2b1cbfce0ae866be817e6858d137e0452638f49ac1d3d39ed5978193d48b1"
GUMBEL = "c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold"
# A row's ``gumbel`` for the search of every panel before run VO's: GUMBEL and nothing else, so the old Q scale
# (q_spread_floor 1e-8, which GUMBEL does not name). A panel of the fixed scale has {"q_spread_floor": 2.0}.
STOCK: dict = {}
# Search settings that the runner records and the bank's reference does not know, because they were added after it was written:
# each with its off value, which leaves the search as the reference's was. Any other setting that the reference lacks is refused.
ADDED = {"interior_raw_value": False}
SEED = 2026120814
DEPTHS = (100, 256)
LINES = ("M", "T")
BLOCKS = ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13), (6, 7, 14, 15))
ELO = {f"e{v}" for v in range(1600, 2501, 150)}
NODES = {"n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"}


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _pairs(items):
    d = dict(items)
    _need(len(d) == len(items), "duplicate JSON key")
    return d


def _read(p):
    _need(p.is_file() and p.resolve() == p.absolute(), f"missing or linked {p}")
    return p.read_bytes()


def _json(p):
    return json.loads(_read(p), object_pairs_hook=_pairs)


def _sha(p):
    _need(p.is_file() and p.resolve() == p.absolute(), f"missing or linked {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _schedule(run, bank):
    _need(run.is_absolute() and bank.is_absolute(), "absolute paths required")
    start, k = _json(run / "start.json"), _json(run / "k.json")
    _need(re.fullmatch("[0-9a-f]{40}", start["revision"]), "producer revision")
    tb = start["syzygy"].split(":")
    _need(len(set(tb)) == len(tb) == 2 and all(Path(p).is_absolute() for p in tb), "tablebase pair")
    predecessor = _json(bank / "run_VHDnext/rungs.json")
    rungs = {str(s): predecessor[str(s)]["rung"] for s in DEPTHS}
    _need(start["rungs"] == rungs and set(rungs.values()) <= ELO | NODES, "predecessor rungs")
    _need(type(start["base"]) is int and start["base"] > 0 and k["state"] == "READ", "invalid schedule")
    last = {}
    for line, key in zip(LINES, ("N", "K"), strict=True):
        _need(type(k[key]) is int and k[key] >= 4, "missing final four")
        last[line] = start["base"] + k[key]
    _need(k["N"] == start["N"] and k["K"] <= 5 * k["N"] // 4, "schedule horizon")
    rows = []
    for j, block in enumerate(BLOCKS):
        for s in DEPTHS:
            rung = rungs[str(s)]
            for chunk in block:
                for line in LINES:
                    g = last[line] - 3 + j
                    label = f"{rung}_{line}{g}_s{s}_c{chunk}"
                    rows.append(
                        {"label": label, "line": line, "generation": g, "sims": s, "rung": rung, "chunk": chunk}
                    )
    return start, rows


def plan(run: Path, bank: Path) -> list[dict]:
    """All cells in fixed order, including completed cells."""
    return _schedule(run, bank)[1]


def _source(run, start, row):
    g = row["generation"]
    train = run / row["line"] / f"loop/gen_{g:04d}/train"
    model = train / "model_avg.pt"
    manifest = train / "manifest.json"
    m = _json(manifest)
    _need(
        m["schema"] == "SIMPLE_RL_STAGE_V1"
        and m["stage"] == "train"
        and m["generation"] == g
        and m["git"] == {"sha": start["revision"], "dirty": False},
        "train producer",
    )
    arch = m["config"]["arch"]
    tied = row["line"] == "T"
    loop = {k: v for k, v in arch.items() if k.startswith("loop_")}
    _need(
        loop == ({"loop_passes": 2, "loop_length": 4, "loop_start": 2} if tied else {})
        and arch["_schema_version"] == (21 if tied else 20)
        and arch["num_layers"] == 8
        and arch["embed_dim"] == 256
        and arch["qkv_projection"] == "split",
        "checkpoint architecture",
    )
    realised = m["config"]["realised"]
    _need(realised["device"] in ("cuda", "cuda:0"), "train device")
    digest = _sha(model)
    _need(
        m["outputs"]["model_avg"] == {"path": str(model), "sha256": digest}
        and m["summary"]["weight_average"]["sha256"] == digest
        and realised["weight_average"]["sha256"] == digest,
        "playing EMA seal",
    )
    return model, digest, manifest, m["runtime"]["torch"]


def _inputs(run, bank, row):
    start, schedule = _schedule(run, bank)
    _need(row in schedule, "unplanned cell")
    _need(
        _sha(bank / SF) == SF_SHA and _sha(bank / BOOK) == BOOK_SHA and _sha(bank / REF) == REF_SHA,
        "opponent, book or reference digest",
    )
    return start, _source(run, start, row)


def _opponent(rung, tb):
    opts = [["Threads", "1"], ["Hash", "16"], ["SyzygyPath", tb]]
    if rung in ELO:
        return 4096, [*opts, ["UCI_LimitStrength", "true"], ["UCI_Elo", rung[1:]]]
    _need(rung in NODES, "unknown opponent")
    return int(rung[1:]), [*opts, ["UCI_LimitStrength", "false"]]


def argv(run: Path, bank: Path, row: dict) -> list[str]:
    """Arguments only for a fresh, normally admitted bt4_node_odds_match process."""
    start, (model, digest, _, _) = _inputs(run, bank, row)
    return match_argv(bank, run / "cells", {**row, "gumbel": STOCK}, model, digest, start["syzygy"], "scratch-vtp")


def book_of(row: dict) -> tuple[str, str]:
    """(path under the bank, sha256) of a cell's openings: ladder3, unless the row names its own (``book``; run VP's)."""
    return row.get("book", (BOOK, BOOK_SHA))


def _spec(row: dict) -> str:
    """The player's ``--gumbel`` spec: the stock search, with the overrides a row carries (``gumbel``; run VO's)."""
    return ",".join([GUMBEL, *(f"{k}={v}" for k, v in row.get("gumbel", {}).items())])


def match_argv(bank: Path, cells: Path, row: dict, model: Path, digest: str, tb: str, event: str) -> list[str]:
    """One registered cell against the fixed book, opponent and search. Shared with VLC. The row must name its search:
    left out, it would be played at the old Q scale and nothing would say so. (``_settings``, which reads a panel
    that was played, takes a row without one as STOCK: the panels before VO recorded none.)"""
    label, rung = row["label"], row["rung"]
    _need("gumbel" in row, f"{label}: the row names no search: set row['gumbel'], {{'q_spread_floor': 2.0}} for the "
                           "loop's fixed Q scale or STOCK for the old one")
    nodes, opts = _opponent(rung, tb)
    book, book_sha = book_of(row)
    return [
        "--checkpoint",
        str(model),
        "--checkpoint-sha256",
        digest,
        "--openings",
        str(bank / book),
        "--openings-sha256",
        book_sha,
        "--pair-offset",
        str(100 * row["chunk"]),
        "--pairs",
        "100",
        "--sims",
        str(row["sims"]),
        "--lc0-nodes",
        str(nodes),
        "--seed",
        str(SEED),
        "--draw-rule",
        "threefold",
        "--max-plies",
        "600",
        "--device",
        "cuda",
        "--lc0-cmd",
        shlex.quote(str(bank / SF)),
        "--lc0-procs",
        "8",
        *(x for k, v in opts for x in ("--engine-option", f"{k}={v}")),
        "--opponent-name",
        f"SF_{rung}",
        "--pgn-event",
        event,
        "--gumbel",
        _spec(row),
        "--syzygy",
        tb,
        "--eval-max-batch",
        "4096",
        "--torch-threads",
        "2",
        "--out-dir",
        str(cells / label),
        "--label",
        label,
    ]


def _as_reference(ours, ref):
    """The recorded search without the ``ADDED`` settings that are off, unless the row's own change names one."""
    return {k: x for k, x in ours.items() if k in ref or k not in ADDED or x is not ADDED[k]}


def _settings(bank, row, start, source, st, book):
    model, digest, _, torch = source
    rung, tb, offset = row["rung"], start["syzygy"], row["chunk"] * 100
    ref = json.loads(_read(bank / REF).splitlines()[0])["search_candidate"]
    spec = _spec(row)  # the realised search must be the reference's with exactly the row's overrides
    if changed := row.get("gumbel"):
        ref = {**ref, "source": ref["source"].replace(GUMBEL, spec), "gumbel": {**ref["gumbel"], **changed}}
    nodes, opts = _opponent(rung, tb)
    _need(
        st["label"] == row["label"]
        and st["git_head"] == start["revision"]
        and st["torch"] == torch
        and st["draw_rule"] == "threefold"
        and st["max_plies"] == 600
        and st["adjudication"] == "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
        "match producer",
    )
    _need(
        st["openings"]
        == {
            "file": str(bank / book_of(row)[0]),
            "sha256": book_of(row)[1],
            "pair_offset": offset,
            "pairs": 100,
            "ids": [o["id"] for o in book],
        },
        "opening schedule",
    )
    ours = st["ours"]
    _need(
        ours["checkpoint"] == str(model)
        and ours["sha256"] == digest
        and ours["sims"] == row["sims"]
        and ours["device"] == "cuda"
        and ours["cuda_graphs"] is True
        and "search_heads_only_realised" not in ours
        and ours["syzygy"] == tb
        and ours["tb_max_pieces"] == 6
        and ours["eval_max_batch"] == 4096
        and ours["seed"] == SEED
        and ours["rng"] == f"default_rng([{SEED}, {offset}])"
        and ours["temperature"] == 0.1
        and ours["gumbel_add_noise"] is False,
        "player or device",
    )
    realised = _as_reference(ours["gumbel"], ref["gumbel"])
    _need(
        {**ours["search"], "gumbel": _as_reference(ours["search"]["gumbel"], ref["gumbel"])} == ref
        and ours["gumbel_spec"] == spec
        and ours["mode"] == "arena matched_sims side"
        and ours["search_shape"] == "training"
        and all(ours[k] == ref[k] for k in ("vloss_weight", "target_batch", "tree_reuse"))
        and all(realised[k] == v for k, v in ref["gumbel"].items())
        and set(realised) - set(ref["gumbel"]) <= {"c_puct", "cpuct_factor", "cpuct_base", "fpu_reduction"},
        "search",
    )
    sf = st["lc0"]
    _need(
        sf["binary"] == str(bank / SF)
        and sf["cmd"] == [sf["binary"]]
        and sf["binary_sha256"] == SF_SHA
        and sf["weights"] is None
        and sf["weights_sha256"] is None
        and "id name Stockfish dev-20260420-ed651aab" in sf["id"]
        and sf["name"] == f"SF_{rung}"
        and sf["options_source"] == "--engine-option"
        and sf["options"] == opts
        and sf["procs"] == 8
        and sf["go"] == f"go nodes {nodes}"
        and sf["per_move"] == "ucinewgame + position fen <root> moves <...>"
        and "info string Found 510 WDL and 510 DTZ tablebase files (up to 6-man)." in sf["tb_lines"],
        "Stockfish",
    )
    return nodes


def _games(raw, row, book, nodes, digest, summary):
    """Rebuild pairs by opening ID and colour. Only the producer summary excludes caps."""
    offset = 100 * row["chunk"]
    scores, endings, reports = {}, Counter(), []
    for line in raw.splitlines():
        g = json.loads(line, object_pairs_hook=_pairs)
        i, h, n = g["pair_id"], g["half"], g["plies"]
        _need(
            type(i) is int and offset <= i < offset + 100 and type(h) is int and h in (0, 1) and (i, h) not in scores,
            "duplicate or unscheduled half",
        )
        op = book[i - offset]
        root, moves = op["line"].split("|")
        _need(
            g["opening_id"] == op["id"]
            and g["opening_root_fen"] == root.strip()
            and g["opening_uci"] == moves.split(),
            "opening identity",
        )
        _need(
            g["label"] == row["label"]
            and g["sims"] == row["sims"]
            and g["draw_rule"] == "threefold"
            and g["lc0_nodes"] == nodes
            and g["we_are_white"] is (h == 0),
            "game settings",
        )
        _need(
            type(n) is int and 0 <= n <= 600 and isinstance(g["moves"], list) and len(g["moves"]) == n, "played plies"
        )
        white_first = (root.split()[1] == "w") != bool(len(g["opening_uci"]) % 2)
        nr = g["lc0_reported_nodes"]
        _need(
            isinstance(nr, list)
            and len(nr) == (n + int(white_first != g["we_are_white"])) // 2
            and all(type(v) is int and v > 0 for v in nr),
            "opponent turn reports",
        )
        reports.extend(nr)
        reason = g["termination"]
        _need(reason in ("rules", "syzygy", "max_plies") and (reason != "max_plies" or n == 600), "termination")
        endings[reason] += 1
        white = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5, "*": None}[g["result"]]
        score = white if h == 0 or white is None else 1 - white
        _need(
            (score is None) == (reason == "max_plies")
            and g["our_score"] == score
            and type(g["our_score"]) is not bool,
            "wrong score",
        )
        scores[i, h] = score
    _need(
        len(scores) == 200 and reports and 0.9 * nodes <= statistics.median(reports) <= 1.1 * nodes,
        "incomplete cell or node budget",
    )
    done = [x for x in scores.values() if x is not None]
    expected = {
        "label": row["label"],
        "games": 200,
        "finished": len(done),
        "unresolved_max_plies": 200 - len(done),
        "score": statistics.mean(done) if done else None,
        "W": done.count(1),
        "D": done.count(0.5),
        "L": done.count(0),
        "terminations": dict(endings),
        "pair_offset": offset,
        "pairs": 100,
        "checkpoint_sha256": digest,
    }
    _need(all(summary[k] == v for k, v in expected.items()), "summary mismatch")
    _need(
        all(
            type(summary[k]) in (float, int) and math.isfinite(summary[k]) and summary[k] > 0
            for k in ("wall_s", "ours_search_s", "lc0_wall_s")
        ),
        "missing timing",
    )
    return {
        i: sum(0.5 if scores[i, h] is None else scores[i, h] for h in (0, 1)) / 2 for i in range(offset, offset + 100)
    }


def _seal(path, hashes):
    """Commit a whole marker on the same volume, never replace an old one."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write((json.dumps(hashes, sort_keys=True) + "\n").encode())
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def _audit(run, bank, row, *, commit):
    start, source = _inputs(run, bank, row)
    label = row["label"]
    directory = run / "cells" / label
    lo = 100 * row["chunk"]
    book = [json.loads(x) for x in _read(bank / BOOK).splitlines()[lo : lo + 100]]
    names = [f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json"]
    data = {name: _read(directory / name) for name in names}
    settings, games, summary = data.values()
    nodes = _settings(bank, row, start, source, json.loads(settings, object_pairs_hook=_pairs), book)
    sm = json.loads(summary, object_pairs_hook=_pairs)
    scores = _games(games, row, book, nodes, source[1], sm)
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()}
    for p in (run / "start.json", run / "k.json", source[2]):
        hashes[str(p.relative_to(run))] = _sha(p)
    marker = directory / "DONE"
    if commit and not marker.exists():
        _seal(marker, hashes)
    _need(_json(marker) == hashes, f"{label}: evidence changed")
    return scores, sm


def check(run: Path, bank: Path, row: dict) -> None:
    """Seal a newly completed cell or reverify its original marker."""
    _audit(run, bank, row, commit=True)


def _interval(diff, se):
    return {"diff": diff, "se": se, "lo": diff - 1.96 * se, "hi": diff + 1.96 * se}


def _contrast(panel, depths, half=None, pair=("T", "M")) -> dict:
    """Average differences of logits, pair[0] minus pair[1]. Keep both colours and all depths paired."""
    blocks = []
    for block in BLOCKS:
        ids = [i for c in block if half is None or c // 8 == half for i in range(100 * c, 100 * (c + 1))]
        influence = [0.0] * len(ids)
        means, diff, readable = {}, 0.0, True
        for s in depths:
            means[str(s)] = {}
            for line, sign in zip(pair, (1, -1), strict=True):
                x = [panel[s, line][i] for i in ids]
                p = statistics.mean(x)
                means[str(s)][line] = p
                if not 0.1 <= p <= 0.9 or min(x) == max(x):
                    readable = False
                    continue
                w = sign * 400 / len(depths)
                diff += w * math.log10(p / (1 - p))
                g = w / (math.log(10) * p * (1 - p))
                for i, value in enumerate(x):
                    influence[i] += g * (value - p)
        estimate = _interval(diff, statistics.stdev(influence) / math.sqrt(len(ids))) if readable else {}
        blocks.append(dict(scores=means, pairs=len(ids), **estimate))
    if any("diff" not in b for b in blocks):
        return {"blocks": blocks, "readable": False}
    diffs = [b["diff"] for b in blocks]
    pooled = _interval(statistics.mean(diffs), math.sqrt(sum(b["se"] ** 2 for b in blocks)) / 4)
    return dict(blocks=blocks, readable=True, between_sd=statistics.stdev(diffs), **pooled)


def _word(depths):
    both = [depths[str(s)] for s in DEPTHS]
    if not all(d["readable"] for d in both):
        return "UNREAD"
    if all(d["lo"] > 0 for d in both):
        return "HELPS"
    if any(d["hi"] < 0 for d in both):
        return "HARM"
    return "NOT RESOLVED"


def _readout(panel, rungs, pair=("T", "M")) -> dict:
    depths = {}
    for s in DEPTHS:
        for line in pair:
            _need(set(panel[s, line]) == set(range(1600)), "incomplete depth")
        scores = {line: statistics.mean(panel[s, line].values()) for line in pair}
        result = _contrast(panel, (s,), pair=pair)
        result["readable"] &= all(0.25 <= p <= 0.75 for p in scores.values())
        halves = [_contrast(panel, (s,), h, pair) for h in (0, 1)]
        depths[str(s)] = dict(rung=rungs[str(s)], scores=scores, halves=halves, **result)
    return {"word": _word(depths), "depths": depths, "mean_of_depths": _contrast(panel, DEPTHS, pair=pair)}


def decide(run: Path, bank: Path) -> dict:
    """Require the entire predeclared set of seals. Never create missing markers."""
    start, rows = _schedule(run, bank)
    seen = {p.parent.name for p in (run / "cells").glob("*/DONE")}
    _need(seen == {row["label"] for row in rows}, "missing or extra DONE")
    panel = {(s, line): {} for s in DEPTHS for line in LINES}
    times = {s: {line: Counter() for line in LINES} for s in DEPTHS}
    for row in rows:
        s, line = row["sims"], row["line"]
        scores, sm = _audit(run, bank, row, commit=False)
        panel[s, line].update(scores)
        times[s][line].update({k: sm[k] for k in ("wall_s", "ours_search_s", "lc0_wall_s", "unresolved_max_plies")})
    report = _readout(panel, start["rungs"])
    for s in DEPTHS:
        report["depths"][str(s)]["totals"] = {line: dict(c) for line, c in times[s].items()}
    return report
