"""VM's Stockfish panel after the end seal: V's last four averages against Q244-Q247, VLC's cells and estimator.

Builds match arguments, picks the rungs from a held-out pilot, and audits the producer's files. No execution;
the cells are played by the command block in docs/experiments/2026-12-17-rl-scratch-vm-main-line.md (for a VM
parent: docs/experiments/2026-12-18-rl-scratch-vm2-main-line-continuation.md) with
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

A run whose parent is itself a VM run (``start.json``'s parent record) is read against that parent instead of Q:
block j plays V<B+N-3+j> of the run against V<B-3+j> of the parent, B the run's base. The parent's nets are
labelled ``P<generation>`` (never ``V``), are read from the parent run's own directory and are bound to its end
seal; the verdict is V minus P. The pilot plays V<B+N> and P<B> on chunks 18 and 19 (openings 1800-1999) and
starts at the rungs the parent's own panel chose: every action then also needs
``--parent-decision D --parent-decision-sha256 S`` (the parent's decision file; refused when it is UNREAD).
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
from scripts.vm_checks import LINE, N, parent_kind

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
# A VM parent: its nets are the reference line, labelled P so that no cell label can be read as the run's own V.
PARENT_LINE = "P"
PARENT_PANEL = (LINE, PARENT_LINE)
PARENT_PILOT_CHUNKS = (18, 19)
WORDS = ("PROGRESS", "REGRESSION", "UNCLEAR")


def vm_parent(start: dict) -> bool:
    """Whether the run's parent is a VM run (vm_checks.parent_kind on the recorded parent run)."""
    parent = start.get("parent")
    if parent is None:
        return False
    kind = parent_kind(Path(parent["run"]))
    tm._need(kind == parent["kind"], "parent kind")
    return kind == "VM"


def lines(start: dict) -> tuple[str, str]:
    return PARENT_PANEL if vm_parent(start) else PANEL


def pilot_chunks(start: dict) -> tuple[int, int]:
    return PARENT_PILOT_CHUNKS if vm_parent(start) else PILOT_CHUNKS


def last(start: dict) -> dict[str, int]:
    if vm_parent(start):
        return {LINE: start["base"] + N, PARENT_LINE: start["base"]}
    return {LINE: start["base"] + N, "Q": Q_LAST}


def plan(start: dict, rungs: dict[str, str]) -> list[dict]:
    """The 64 panel cells in their fixed order: block, depth, chunk, then V, Q."""
    rows = []
    for j, block in enumerate(tm.BLOCKS):
        for s in tm.DEPTHS:
            rung = rungs[str(s)]
            for chunk in block:
                for line in lines(start):
                    g = last(start)[line] - 3 + j
                    rows.append({"label": f"{rung}_{line}{g}_s{s}_c{chunk}", "line": line, "generation": g,
                                 "sims": s, "rung": rung, "chunk": chunk})
    return rows


def pilot_rows(start: dict, s: str, rung: str) -> list[dict]:
    """One pilot step: the last V and the last reference net (Q247, or the parent's last) at ``rung`` on the
    held-out chunks."""
    return [{"label": f"pilot_{rung}_{line}{last(start)[line]}_s{s}_c{chunk}", "line": line,
             "generation": last(start)[line], "sims": int(s), "rung": rung, "chunk": chunk}
            for chunk in pilot_chunks(start) for line in lines(start)]


def next_rung(s: str, tried: dict[str, dict[str, float]], first: str | None = None,
              pair: tuple[str, str] = PANEL) -> dict:
    """The pilot rule. ``tried``: rung -> {line: pilot score}, in the order played. Returns the chosen rung or the
    next one to play. ``first`` is the registered start rung (VLC's unless the parent's decision gave one)."""
    ladder = LADDER[s]
    order = list(tried)
    first = START_RUNG[s] if first is None else first
    tm._need(bool(order) and order[0] == first and all(r in ladder for r in order), "pilot order")
    for rung in order:
        if all(PILOT_BAND[0] <= tried[rung][x] <= PILOT_BAND[1] for x in pair):
            return {"chosen": rung, "status": "in band"}
    cur = order[-1]
    high, low = max(tried[cur].values()) > PILOT_BAND[1], min(tried[cur].values()) < PILOT_BAND[0]
    # A score above the band asks for a stronger Stockfish, one below for a weaker; both at once no rung fixes.
    i = ladder.index(cur) + (int(high) - int(low))
    if len(order) < MAX_PILOT_STEPS and 0 <= i < len(ladder) and ladder[i] not in tried:
        return {"next": ladder[i]}
    best = min(order, key=lambda r: abs(statistics.mean(tried[r].values()) - 0.5))
    return {"chosen": best, "status": "nearest 0.5 after the pilot limit"}


def _parent_end(start: dict) -> dict:
    """The VM parent's end record, bound to the end seal the run's start record names."""
    parent = start["parent"]
    end = Path(parent["run"]) / "end.json"
    tm._need(tm._sha(end) == parent["end_sha256"], "parent end seal")
    return tm._json(end)


def _parent_rungs(start: dict, decision: tuple[Path | None, str | None] | None) -> dict:
    """The pilot's start rungs: what the parent's own panel chose (``pilot[depth].chosen`` in its decision file)."""
    tm._need(decision is not None and None not in decision, "a VM parent needs --parent-decision and its sha256")
    assert decision is not None
    file, digest = decision
    assert file is not None
    assert digest is not None
    _parent_end(start)
    tm._need(tm._sha(file) == digest, "parent decision digest")
    d = tm._json(file)
    tm._need(isinstance(d, dict) and d.get("verdict") in WORDS, "parent decision is UNREAD")
    steps = d.get("pilot")
    chosen = {s: steps[s].get("chosen") for s in LADDER if isinstance(steps, dict) and isinstance(steps.get(s), dict)}
    tm._need(set(chosen) == set(LADDER) and all(chosen[s] in LADDER[s] for s in LADDER),
             "parent decision has no chosen rung")
    return {"start_rungs": chosen, "parent_decision_sha256": digest}


def _train_dir(run: Path, bank: Path, start: dict, row: dict) -> Path:
    g = row["generation"]
    if row["line"] == "Q":
        return bank / Q_SOURCE / f"loop/gen_{g:04d}/train"
    if row["line"] == PARENT_LINE:
        return Path(start["parent"]["loop"]) / f"gen_{g:04d}/train"
    return run / LINE / f"loop/gen_{g:04d}/train"


def _source(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    g = row["generation"]
    train = _train_dir(run, bank, start, row)
    model, manifest = train / "model_avg.pt", train / "manifest.json"
    m = tm._json(manifest)
    pin = PARENT_PIN if row["line"] == "Q" else start["revision"]
    if row["line"] == PARENT_LINE:
        # The parent's manifest is the one its end seal names: end.json -> the generation's seal -> train manifest.
        parent = start["parent"]
        pin = parent["revision"]
        tm._need(Path(parent["loop"]) == Path(parent["run"]) / parent["line"] / "loop", "parent loop")
        seals = {r["generation"]: r["seal"] for r in _parent_end(start)["generations"][parent["line"]]}
        phase = train.parent / "phase.json"
        tm._need(seals.get(g) == tm._sha(phase) and tm._json(phase)["train_sha"] == tm._sha(manifest),
                 "parent generation seal")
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


def _start(run: Path, rungs: dict[str, str], end_sha: str,
           decision: tuple[Path | None, str | None] | None = None) -> dict:
    """The sealed run's start record with the rungs; for a VM parent also the pilot's start rungs, read from the
    parent's decision file (``decision``: file and sha256, required then and refused otherwise)."""
    start = tm._json(run / "start.json")
    tm._need(set(rungs) == {"100", "256"} and all(rungs[s] in LADDER[s] for s in rungs)
             and not (run / "stopped.json").exists(), "rungs or stopped run")
    tm._need(tm._sha(run / "end.json") == end_sha, "end seal")
    tm._need(len(set(start["syzygy"].split(":"))) == 2, "tablebases")
    if vm_parent(start):
        return dict(start, rungs=rungs, **_parent_rungs(start, decision))
    tm._need(decision is None, "a parent decision is read only for a VM parent")
    return dict(start, rungs=rungs)


def _inputs(run: Path, bank: Path, start: dict, row: dict) -> tuple[Path, str, Path, str]:
    tm._need(tm._sha(bank / tm.SF) == tm.SF_SHA and tm._sha(bank / tm.BOOK) == tm.BOOK_SHA
             and tm._sha(bank / tm.REF) == tm.REF_SHA, "opponent, book or reference digest")
    return _source(run, bank, start, row)


def cells_dir(out: Path, row: dict) -> Path:
    return out / ("pilot" if row["label"].startswith("pilot_") else "cells")


def argv(run: Path, bank: Path, out: Path, start: dict, row: dict) -> list[str]:
    model, digest, _, _ = _inputs(run, bank, start, row)
    return tm.match_argv(bank, cells_dir(out, row), {**row, "gumbel": tm.STOCK}, model, digest, start["syzygy"], EVENT)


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
    if vm_parent(start):
        hashes["parent_end.json"] = start["parent"]["end_sha256"]
        hashes["parent_decision"] = start["parent_decision_sha256"]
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


def pilot(run: Path, bank: Path, out: Path, end_sha: str,
          decision: tuple[Path | None, str | None] | None = None) -> dict:
    """Read every sealed pilot cell, then apply the pilot rule per depth. A partly sealed rung is only allowed as the
    walk's next rung (an interrupted pilot step): it is named "next" again and its sealed cells are skipped."""
    start = _start(run, dict(START_RUNG), end_sha, decision)
    first, pair = start.get("start_rungs", START_RUNG), lines(start)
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
            per: dict[str, list[float]] = {x: [] for x in pair}
            for r in rows:
                scores, _ = _audit(run, bank, out, start, r, commit=False)
                per[r["line"]].extend(scores.values())
            tried[rung] = {x: statistics.mean(v) for x, v in per.items()}
        # Played order is the walk from the start rung; rebuild it from the rule itself.
        order: dict[str, dict[str, float]] = {}
        step: dict = {"next": first[s]}
        while "next" in step and step["next"] in tried:
            order[step["next"]] = tried[step["next"]]
            step = next_rung(s, order, first[s], pair)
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


def verdict(panel: dict, rungs: dict[str, str], pair: tuple[str, str] = PANEL) -> dict:
    """V minus the reference line (Q, or the parent's P) over the sealed panel scores (``panel[sims, line]``:
    opening id -> pair score)."""
    read = tm._readout(panel, rungs, pair)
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


def parent_record(start: dict) -> dict:
    """What a decision against a VM parent records about its reference: the parent's end seal and the digest of the
    parent decision that gave the pilot's start rungs. Empty for the Q reference."""
    if not vm_parent(start):
        return {}
    return {"parent": {"reference": PARENT_LINE, "end_sha256": start["parent"]["end_sha256"],
                       "decision_sha256": start["parent_decision_sha256"]}}


def decide(run: Path, bank: Path, out: Path, rungs: dict[str, str], end_sha: str,
           decision: tuple[Path | None, str | None] | None = None) -> dict:
    """The verdict, or UNREAD when a planned cell has no seal. Integrity failures raise: a wrong end seal, rungs that
    are not the pilot's own choice, a DONE outside the plan, or a sealed cell whose evidence changed."""
    start = _start(run, rungs, end_sha, decision)
    chosen = pilot(run, bank, out, end_sha, decision)
    tm._need(all("chosen" in chosen[s] and chosen[s]["chosen"] == rungs[s] for s in rungs), "rungs not the pilot's")
    rows = plan(start, rungs)
    missing = missing_cells(out, rows)
    if missing:
        return {**unread(missing, chosen), **parent_record(start)}
    pair = lines(start)
    panel: dict = {(s, line): {} for s in tm.DEPTHS for line in pair}
    for row in rows:
        scores, _ = _audit(run, bank, out, start, row, commit=False)
        panel[row["sims"], row["line"]].update(scores)
    return {**verdict(panel, rungs, pair), "pilot": chosen, **parent_record(start)}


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
    p.add_argument("--parent-decision", type=Path, help="a VM parent's panel decision file (the pilot's start rungs)")
    p.add_argument("--parent-decision-sha256")
    a = p.parse_args()
    given = (a.parent_decision, a.parent_decision_sha256)
    decision = None if given == (None, None) else given
    if a.action == "pilot":
        print(json.dumps(pilot(a.run, a.bank, a.out, a.end_sha256, decision), sort_keys=True))
        return 0
    if a.action == "decide":
        tm._need(a.decision_out is not None, "decide needs --decision-out")
        data = decide(a.run, a.bank, a.out, a.rungs, a.end_sha256, decision)
        write_decision(a.decision_out, data)
        print(json.dumps(data, indent=1, sort_keys=True))
        return 1 if data["verdict"] == "UNREAD" else 0
    start = _start(a.run, a.rungs, a.end_sha256, decision)
    row = find(start, a.label)
    if a.action == "argv":
        print("\n".join(argv(a.run, a.bank, a.out, start, row)))
        return 0
    _audit(a.run, a.bank, a.out, start, row, commit=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
