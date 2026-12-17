"""VM's Stockfish panel after the end seal: V's last four averages against Q244-Q247, VLC's cells and estimator.

Builds match arguments, picks the rungs from a held-out pilot, and audits the producer's files. No execution;
the cells are played by the command block in docs/experiments/2026-12-17-rl-scratch-vm-main-line.md with
``scripts/bt4_node_odds_match.py`` (each cell gates itself). CPU only.

    python scripts/vm_panel.py argv   --run R --bank B --out O --end-sha256 E --label L [--rungs '{"100": ..}']
    python scripts/vm_panel.py seal   --run R --bank B --out O --end-sha256 E --label L [--rungs ..]
    python scripts/vm_panel.py pilot  --run R --bank B --out O --end-sha256 E  # the next pilot rung, or the choice
    python scripts/vm_panel.py decide --run R --bank B --out O --end-sha256 E --rungs .. --decision-out D

Every action requires the VM run's end seal (``E``, the digest ``vm_control.py verify`` was given).

Panel (64 cells): blocks x depths (100, 256) x chunks x lines (V, Q); V<B+N-3+j> and Q<244+j> in block j, 100
book openings (200 games) per cell, chunks 0-15. Verdict at 256 simulations, V minus Q pooled over the four
blocks: PROGRESS (95% lower bound above 0), REGRESSION (upper bound below 0), UNCLEAR, or UNREAD (any cell
missing, or a score outside 0.25-0.75). 100 simulations reported.

Pilot (held out, never in the panel): V<B+N> and Q247 on chunks 16 and 17 (openings 1600-1799), at each depth
starting from VLC's rung (e2350 at 100, n768 at 256). A rung is chosen when both pilot scores lie in 0.30-0.70;
otherwise step one rung: a stronger Stockfish when a score is above 0.70, a weaker one when a score is below 0.30.
When both happen, a rung repeats, the ladder ends or MAX_PILOT_STEPS rungs were tried, the tried rung whose mean
is nearest 0.5 is chosen, and the panel's own 0.25-0.75 rule then decides readability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_matches as tm
from scripts.tied_prepare import PARENT_PIN
from scripts.vm_checks import LINE, N

Q_SOURCE = "run_VLRQ"
Q_LAST = 247
LADDER = {
    "100": [f"e{v}" for v in range(1600, 2501, 150)],
    "256": ["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"],
}
START_RUNG = {"100": "e2350", "256": "n768"}
PILOT_CHUNKS = (16, 17)
PILOT_BAND = (0.30, 0.70)
MAX_PILOT_STEPS = 4
EVENT = "scratch-vm"
PANEL = (LINE, "Q")


def last(start: dict) -> dict[str, int]:
    return {LINE: start["base"] + N, "Q": Q_LAST}


def plan(start: dict, rungs: dict[str, str]) -> list[dict]:
    """The 64 panel cells in their fixed order: block, depth, chunk, then V, Q."""
    rows = []
    for j, block in enumerate(tm.BLOCKS):
        for s in tm.DEPTHS:
            rung = rungs[str(s)]
            for chunk in block:
                for line in PANEL:
                    g = last(start)[line] - 3 + j
                    rows.append({"label": f"{rung}_{line}{g}_s{s}_c{chunk}", "line": line, "generation": g,
                                 "sims": s, "rung": rung, "chunk": chunk})
    return rows


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last V and Q247 at ``rung`` on the held-out chunks."""
    return [{"label": f"pilot_{rung}_{line}{last(start)[line]}_s{s}_c{chunk}", "line": line,
             "generation": last(start)[line], "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in PILOT_CHUNKS for line in PANEL]


def next_rung(s: str, tried: dict[str, dict[str, float]]) -> dict:
    """The pilot rule. ``tried``: rung -> {line: pilot score}, in the order played. Returns the chosen rung or the
    next one to play."""
    ladder = LADDER[s]
    order = list(tried)
    tm._need(bool(order) and order[0] == START_RUNG[s] and all(r in ladder for r in order), "pilot order")
    for rung in order:
        if all(PILOT_BAND[0] <= tried[rung][x] <= PILOT_BAND[1] for x in PANEL):
            return {"chosen": rung, "status": "in band"}
    cur = order[-1]
    high, low = max(tried[cur].values()) > PILOT_BAND[1], min(tried[cur].values()) < PILOT_BAND[0]
    # A score above the band asks for a stronger Stockfish, one below for a weaker; both at once no rung fixes.
    i = ladder.index(cur) + (int(high) - int(low))
    if len(order) < MAX_PILOT_STEPS and 0 <= i < len(ladder) and ladder[i] not in tried:
        return {"next": ladder[i]}
    best = min(order, key=lambda r: abs(statistics.mean(tried[r].values()) - 0.5))
    return {"chosen": best, "status": "nearest 0.5 after the pilot limit"}


def _train_dir(run: Path, bank: Path, row: dict) -> Path:
    g = row["generation"]
    if row["line"] == "Q":
        return bank / Q_SOURCE / f"loop/gen_{g:04d}/train"
    return run / LINE / f"loop/gen_{g:04d}/train"


def _source(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    g = row["generation"]
    train = _train_dir(run, bank, row)
    model, manifest = train / "model_avg.pt", train / "manifest.json"
    m = tm._json(manifest)
    pin = PARENT_PIN if row["line"] == "Q" else start["revision"]
    tm._need(m["schema"] == "SIMPLE_RL_STAGE_V1" and m["stage"] == "train" and m["generation"] == g
             and m["git"] == {"sha": pin, "dirty": False}, "train producer")
    arch = m["config"]["arch"]
    tm._need(not any(k.startswith("loop_") for k in arch) and arch["_schema_version"] == 20
             and arch["num_layers"] == 8 and arch["embed_dim"] == 256 and arch["qkv_projection"] == "split",
             "checkpoint architecture")
    realised = m["config"]["realised"]
    tm._need(realised["device"] in ("cuda", "cuda:0"), "train device")
    digest = tm._sha(model)
    tm._need(m["outputs"]["model_avg"] == {"path": str(model), "sha256": digest}
             and m["summary"]["weight_average"]["sha256"] == digest
             and realised["weight_average"]["sha256"] == digest, "playing EMA seal")
    producer = tm._json(run / LINE / f"loop/gen_{start['base'] + 1:04d}/train/manifest.json")
    tm._need(producer["git"] == {"sha": start["revision"], "dirty": False}, "producer manifest")
    torch = producer["runtime"]["torch"]
    tm._need(m["runtime"]["torch"] == torch, "torch stack")
    return model, digest, manifest, torch


def _start(run: Path, rungs: dict[str, str], end_sha: str) -> dict:
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2, "tablebases")
    return dict(start, rungs=rungs)


def _inputs(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    tm._need(tm._sha(bank / tm.SF) == tm.SF_SHA and tm._sha(bank / tm.BOOK) == tm.BOOK_SHA
             and tm._sha(bank / tm.REF) == tm.REF_SHA, "opponent, book or reference digest")
    return _source(run, bank, start, row)


def cells_dir(out: Path, row: dict) -> Path:
    return out / ("pilot" if row["label"].startswith("pilot_") else "cells")


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = _inputs(run, bank, start, row)
    return tm.match_argv(bank, cells_dir(out, row), row, model, digest, start["syzygy"], EVENT)


def _audit(run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool) -> tuple[dict, dict]:
    source = _inputs(run, bank, start, row)
    label = row["label"]
    directory = cells_dir(out, row) / label
    lo = 100 * row["chunk"]
    book = [json.loads(x) for x in tm._read(bank / tm.BOOK).splitlines()[lo: lo + 100]]
    names = [f"settings_{label}.json", f"games_{label}.jsonl", f"summary_{label}.json"]
    data = {name: tm._read(directory / name) for name in names}
    settings, games, summary = data.values()
    nodes = tm._settings(bank, row, start, source, json.loads(settings, object_pairs_hook=tm._pairs), book)
    sm = json.loads(summary, object_pairs_hook=tm._pairs)
    scores = tm._games(games, row, book, nodes, source[1], sm)
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()}
    hashes["start.json"] = tm._sha(run / "start.json")
    hashes["end.json"] = tm._sha(run / "end.json")
    hashes["source_manifest"] = tm._sha(source[2])
    marker = directory / "DONE"
    if commit and not marker.exists():
        tm._seal(marker, hashes)
    tm._need(tm._json(marker) == hashes, f"{label}: evidence changed")
    return scores, sm


def find(start: dict, label: str) -> dict:
    rows = plan(start, start["rungs"]) + [r for s in LADDER for rung in LADDER[s] for r in pilot_rows(start, s, rung)]
    found = [r for r in rows if r["label"] == label]
    tm._need(len(found) == 1, "unplanned cell")
    return found[0]


def pilot(run: Path, bank: Path, out: Path, end_sha: str) -> dict:
    """Read every sealed pilot cell, then apply the pilot rule per depth. A partly sealed rung is only allowed as the
    walk's next rung (an interrupted pilot step): it is named "next" again and its sealed cells are skipped."""
    start = _start(run, dict(START_RUNG), end_sha)
    result = {}
    for s in ("100", "256"):
        tried: dict[str, dict[str, float]] = {}
        partial: set[str] = set()
        for rung in LADDER[s]:
            rows = pilot_rows(start, s, rung)
            sealed = [(cells_dir(out, r) / r["label"] / "DONE").exists() for r in rows]
            if not any(sealed):
                continue
            if not all(sealed):
                partial.add(rung)
                continue
            per: dict[str, list[float]] = {x: [] for x in PANEL}
            for r in rows:
                scores, _ = _audit(run, bank, out, start, r, commit=False)
                per[r["line"]].extend(scores.values())
            tried[rung] = {x: statistics.mean(v) for x, v in per.items()}
        # Played order is the walk from the start rung; rebuild it from the rule itself.
        order: dict[str, dict[str, float]] = {}
        step: dict = {"next": START_RUNG[s]}
        while "next" in step and step["next"] in tried:
            order[step["next"]] = tried[step["next"]]
            step = next_rung(s, order)
        tm._need(set(order) == set(tried) and partial <= {step.get("next")}, "pilot rungs off the registered walk")
        result[s] = {**step, "scores": order}
    return result


def word(depth: dict) -> str:
    """V minus Q at 256 simulations."""
    if not depth["readable"]:
        return "UNREAD"
    if depth["lo"] > 0:
        return "PROGRESS"
    if depth["hi"] < 0:
        return "REGRESSION"
    return "UNCLEAR"


def verdict(panel: dict, rungs: dict[str, str]) -> dict:
    """V minus Q over the sealed panel scores (``panel[sims, line]``: opening id -> pair score)."""
    read = tm._readout(panel, rungs, PANEL)
    return {"verdict": word(read["depths"]["256"]), "reported_100": word(read["depths"]["100"]), "readout": read}


def missing_cells(out: Path, rows: list[dict]) -> list[str]:
    """Planned cells without a seal (never played, refused 30 times, or dead: an invalid cell is never sealed).
    A DONE marker outside the plan is an integrity failure."""
    seen = {p.parent.name for p in (out / "cells").glob("*/DONE")}
    labels = [r["label"] for r in rows]
    tm._need(seen <= set(labels), "DONE outside the plan")
    return [x for x in labels if x not in seen]


def unread(missing: list[str], chosen: dict) -> dict:
    """The registered UNREAD decision: no verdict for a panel with missing or invalid cells."""
    return {"verdict": "UNREAD", "reported_100": "UNREAD", "missing": missing, "pilot": chosen}


def write_decision(path: Path, data: dict) -> None:
    """Write the decision whole or not at all (no empty or partial file on any failure)."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        try:
            json.dump(data, tmp, indent=1, sort_keys=True)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, path)


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str) -> dict:
    """The verdict, or UNREAD when a planned cell has no seal. Integrity failures raise: a wrong end seal, rungs that
    are not the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha)
    chosen = pilot(run, bank, out, end_sha)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    rows = plan(start, rungs)
    missing = missing_cells(out, rows)
    if missing:
        return unread(missing, chosen)
    panel: dict = {(s, line): {} for s in tm.DEPTHS for line in PANEL}
    for row in rows:
        scores, _ = _audit(run, bank, out, start, row, commit=False)
        panel[row["sims"], row["line"]].update(scores)
    return {**verdict(panel, rungs), "pilot": chosen}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("argv", "seal", "pilot", "decide"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--end-sha256", required=True)
    p.add_argument("--label")
    p.add_argument("--rungs", type=json.loads, default=dict(START_RUNG))
    p.add_argument("--decision-out", type=Path, help="decide: write the decision here (exit 1 when UNREAD)")
    a = p.parse_args()
    if a.action == "pilot":
        print(json.dumps(pilot(a.run, a.bank, a.out, a.end_sha256), sort_keys=True))
        return 0
    if a.action == "decide":
        tm._need(a.decision_out is not None, "decide needs --decision-out")
        data = decide(a.run, a.bank, a.out, a.rungs, a.end_sha256)
        write_decision(a.decision_out, data)
        print(json.dumps(data, indent=1, sort_keys=True))
        return 1 if data["verdict"] == "UNREAD" else 0
    start = _start(a.run, a.rungs, a.end_sha256)
    row = find(start, a.label)
    if a.action == "argv":
        print("\n".join(argv(a.run, a.bank, a.out, start, row)))
        return 0
    _audit(a.run, a.bank, a.out, start, row, commit=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
