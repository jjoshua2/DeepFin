"""VO: the run after VN. VN's main line M continued from its own last generation, and F, the same line collecting with a
corrected Gumbel search.

The parent is a sealed VN run, named in the permit with its end seal and its panel decision file. The lines are the
rows of ``TABLE``; each continues one VN line from that line's own last generation (``bases``):

  M  VN's M, unchanged (the control and main line): generations 400 to 447.
  F  VN's M collecting on a fixed Q scale (``F_FLOOR``) and, where ``F_BATCH`` is not 0, evaluated in smaller batches,
     where ``F_TOPK`` is not 16 starting the root halving from fewer moves: 400 to 447.
  L  VN's M with the learning rate halved to 1.25e-4 at the fork (the value head keeps 0.5 of it): 400 to 447. Off.
  H  VN's H, unchanged (32 / 200 searches, four processes): generations 389 to 417. Off.
  E  F's search, below the root completing unvisited children from the network's evaluation of their node
     (``interior_raw_value``, as mctx does): 400 to 447. Off.
  D  F's search with a PUCT descent below the Gumbel root (``D_PUCT``: c_puct and the first-play reduction of the
     PUCT seat): 400 to 447. Off.

``ON`` names the rows that run; the amendment of 2026-12-20 in the record says why H and L do not.

A row may change collect settings and the learning rate, nothing else: any other train setting needs a check that it
acted, which is code. Whether the Q scale and the batch acted is read off the sealed rows and the evaluator's counters
(scripts/vo_search.py). Elapsed job time is counted from VN's own fork (``origin``), reading VN's sealed job times, so a
line's total covers the whole stretch in which the lines differed.

VN is authenticated from its own sealed files. VK and VM, the runs before it, are not read: what VN's supervisor
checked against them at its claim is taken from VN's start record. CPU only.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts import vk_checks, vm_checks, vn_checks, vo_search
from scripts.tied_phase_checks import _seed, expect, require
from scripts.tied_prepare import ROLES, check, files, read, sha
from scripts.vlc_checks import close, realised_optimizer
from scripts.vm_checks import CONTINUED, LR, recipe
from scripts.vn_checks import JOB, LABEL, VnPhase, elapsed_by_line, fork, generation_ns

RUN_PREFIX = "VO"
PARENT_KIND = "VN"
PARENT_FIELDS = {"run", "end_sha256", "decision"}
CONTROL = "M"
TRAIN_CHANGES = {"lr"}  # the train settings a row may change: VoPhase proves the rate from the live optimizer


# ── The lines table ────────────────────────────────────────────────────────


def row(source: str, n: int, *, collect: dict | None = None, recorded: dict | None = None,
        train: dict | None = None) -> dict:
    """One line: the VN line it continues, its generation count, and what it changes of that line's recorded
    settings. ``recorded``: where a changed collect setting shows in the collect manifest's dataclasses
    (section -> field -> value), written out here because the generation audit compares against it."""
    return {"source": source, "n": n, "collect": collect or {}, "recorded": recorded or {}, "train": train or {}}


N = 48
# ══ F's two values and its generation count: set in a commit before the claim, with the same rows of the record's
# registered values (tests/test_vo_record.py ties them) ══
F_FLOOR = 2.0  # q_spread_floor: the least Q spread the rescale divides by; 2.0 is a fixed scale, 1e-8 is M's min-max
F_BATCH = 64  # gumbel_target_batch: leaves over all 128 boards gathered before evaluation; 0 is M's own (1,024)
F_TOPK = 16  # topk: the root moves the halving starts with; 16 is M's own, 8 the narrower search
F_N = N
# The rule below the root of the two lines that collect with F's search and one interior change each (E, D; both off).
# D's PUCT constants (c_puct, fpu_reduction) are the PUCT seat's, which the search bench played in FP and FPB. (VN gives
# its own meaning to the names T, P, W and H, and VM's line was V: the two rows are named apart from them.)
D_PUCT = (1.75, 0.33)


def search_change(floor: float, batch: int, topk: int = vo_search.M_TOPK, *, interior_raw_value: bool = False,
                  interior_puct: tuple[float, float] | None = None) -> dict[str, dict]:
    """``row``'s collect and recorded changes for a search at ``floor``, ``batch`` and ``topk``, below the root on the
    network value (``interior_raw_value``) or a PUCT descent at (c_puct, fpu_reduction); a value that is M's own is no
    change and is in neither."""
    ours = {"q_spread_floor": vo_search.LEGACY_FLOOR, "gumbel_target_batch": 0, "topk": vo_search.M_TOPK}
    changed: dict = {k: v for k, v in (("q_spread_floor", floor), ("gumbel_target_batch", batch), ("topk", topk))
                     if v != ours[k]}
    if interior_raw_value:
        changed["interior_raw_value"] = True
    if interior_puct is not None:  # the collect's PUCT descent (mcts/gumbel.py, INERT_GUMBEL_KNOBS, names this route)
        changed.update({"full_tree": False, "c_puct": interior_puct[0], "fpu_reduction": interior_puct[1]})
    return {"collect": changed, "recorded": {"search": {GUMBEL_FIELD[k]: v for k, v in changed.items()}} if changed else {}}


GUMBEL_FIELD = {"q_spread_floor": "gumbel_q_spread_floor", "gumbel_target_batch": "gumbel_target_batch",
                "topk": "gumbel_topk", "interior_raw_value": "gumbel_interior_raw_value",
                "full_tree": "gumbel_full_tree", "c_puct": "gumbel_c_puct", "fpu_reduction": "gumbel_fpu_reduction"}
INTERIOR_FIELDS = frozenset(GUMBEL_FIELD[k] for k in vo_search.INTERIOR)  # recorded only while on
PUCT_CONSTANT_FIELDS = frozenset(GUMBEL_FIELD[k] for k in ("c_puct", "fpu_reduction"))  # recorded with full_tree False
TABLE: dict[str, dict] = {  # in the order of a round; a line with fewer generations than N is placed by ``schedule``
    "M": row("M", N),
    "F": row("M", F_N, **search_change(F_FLOOR, F_BATCH, F_TOPK)),
    "L": row("M", N, train={"lr": 0.000125}),
    "H": row("H", 29),
    "E": row("M", N, **search_change(F_FLOOR, F_BATCH, F_TOPK, interior_raw_value=True)),
    "D": row("M", N, **search_change(F_FLOOR, F_BATCH, F_TOPK, interior_puct=D_PUCT)),
}
LINES: tuple[str, ...] = tuple(TABLE)
# The rows that run, fixed by the revision the permit pins. The owner declined L on 2026-12-20; H waits for a search
# without the scale fault; E and D wait for the search bench's interior round. Another roster is an amendment of the
# record, made before the claim.
ON: tuple[str, ...] = ("M", "F")
# Run level: every line collects with carried games (simple_rl --carry-games: no board drains, the games still on the
# boards at a generation's end are played on by the next one), or none does, so the panel compares lines that pay the
# first generation's extra plies alike. VO registers False; a run after it sets True in a commit before its claim, which
# also needs vo_search.CARRY_BANDS (scripts/carry_checks.py has the audit, vn_control.resignation_rows the stop rule).
CARRY_GAMES: bool = False
# Run level: the generation jobs keep no mid-phase resume files (learn.write_snapshot's resume_trainer.pt and
# resume_state.pt, ~0.8 s a generation written, hashed and deleted at the seal). These supervisors never resume a
# partial job (they move it aside), so the files are never read. The start record carries ``skip_resume_files`` only
# when on, the supervisor passes ``--skip-resume-files`` to every generation job, and each generation's sealed
# step-125 snapshot record must then lack its resume digests (tied_phase_checks.Phase.train_check). VO registers False;
# a run after it sets True in a commit before its claim.
SKIP_RESUME_FILES: bool = False
# No pre-launch smoke was run, and none has passed. The coordinator waived it, for line F too, because its GPU jobs are this
# run's first two ("The smoke is waived" in the record). The claim refuses when this is not True.
SMOKE_WAIVED: bool = True


def roster() -> dict[str, dict]:
    """The run's lines in round order: the rows of the table that are on."""
    require(set(ON) <= set(TABLE) and len(set(ON)) == len(ON), "a line that is on has no row")
    return {k: json.loads(json.dumps(v)) for k, v in TABLE.items() if k in ON}


def admissible(table: dict[str, dict]) -> bool:
    """A table this module can run and audit: the unchanged control first, every line from a VN line with a full
    recipe here, generation counts the schedule can place and the panel can read, no train change but a lower rate (the
    learn step's settings accept any number), every collect change shown in the recorded dataclasses, a search change
    the live proof can tell from M's, and no second line that is M unchanged."""
    return (next(iter(table), None) == CONTROL and table[CONTROL] == row(CONTROL, table[CONTROL]["n"])
            and all(re.fullmatch("[A-Z]", k) and k != "I" and v["source"] in (CONTROL, "H") for k, v in table.items())
            and all(type(v["n"]) is int and 4 <= v["n"] <= table[CONTROL]["n"] for v in table.values())
            and all(set(v["train"]) <= TRAIN_CHANGES and type(rate(v)) is float and 0 < rate(v) <= LR
                    and bool(v["collect"]) == bool(v["recorded"]) for v in table.values())
            and all(vo_search.tellable(v["collect"]) for v in table.values())
            and all(k == CONTROL or v["source"] != CONTROL or v["collect"] or v["train"] for k, v in table.items())
            and not any("carry_games" in v["collect"] for v in table.values()))  # run level: CARRY_GAMES


def rate(line: dict) -> float:
    return line["train"].get("lr", LR)


def line_settings(line: dict, collect: dict, train: dict) -> tuple[dict, dict]:
    """(collect, train) settings every generation of a line records: its fork boundary's, plus the row's change, with
    carried games as the run sets them (``CARRY_GAMES``), whatever the boundary did."""
    own = {k: v for k, v in collect.items() if k != "carry_games"}
    return {**own, **line["collect"], **({"carry_games": True} if CARRY_GAMES else {})}, {**train, **line["train"]}


def boundary_carry(parent: dict, table: dict[str, dict]) -> None:
    """At the claim: a boundary that left unfinished games is forked only by a run that plays them on, and only by a
    line that keeps the parent's search (their rows so far were searched under it, which vo_search.scale_shown would
    read as this line's)."""
    for line, p in parent["lines"].items():
        left = read(Path(p["loop"]) / f"gen_{p['base']:04d}/collect/manifest.json").get("carried_games")
        check(not left or CARRY_GAMES, f"line {line}: its boundary left unfinished games, which this run would drop")
        check(not left or not table[line]["collect"],
              f"line {line} changes the search at a boundary that left unfinished games searched under the old one")


def expected_dataclasses(line: dict, parent: dict) -> dict:
    """The collect manifest's recorded dataclasses for a line: the fork boundary's with the row's ``recorded``. A field
    of the rule below the root is recorded only while it is on, so a boundary without it had it at its off value (the
    one ``union.DATACLASS_ADDED_SINCE`` holds). The PUCT constants are recorded whenever the descent is PUCT, at any
    value: a row that records ``gumbel_full_tree`` False adds them there even at their defaults (2.5, 1.2), which are
    the same numbers as the off values but are now read by the search."""
    from chess_anti_engine.simple_rl.union import DATACLASS_ADDED_SINCE

    out = json.loads(json.dumps(parent))
    for section, changed in line["recorded"].items():
        for name, value in changed.items():
            off = name not in out[section] and name in INTERIOR_FIELDS and (section, name) in DATACLASS_ADDED_SINCE
            require(off or name in out[section], f"recorded {section}.{name}")
            if off and name in PUCT_CONSTANT_FIELDS:
                require(changed.get(GUMBEL_FIELD["full_tree"]) is False, f"recorded {section}.{name}")
            else:
                have = DATACLASS_ADDED_SINCE[(section, name)] if off else out[section][name]
                require(have != value, f"recorded {section}.{name}")
            out[section][name] = value
    return out


def schedule(table: dict[str, dict], bases: dict[str, int]) -> list[tuple[str, int]]:
    """Every generation job in order, fixed by the table and the forks alone. Round r = 1..N runs generation
    ``bases[line] + r`` of every line with N generations, in table order; the k-th of a line with n < N follows the
    round r = ceil(k * N / n), in which the others have just completed that share of theirs. With n <= N a round
    holds at most one generation of each line and every line ends with the last round."""
    require(admissible(table) and set(bases) == set(table), "lines table")
    return interleave(table, bases, table[CONTROL]["n"])


def interleave(table: dict[str, dict], bases: dict[str, int], rounds: int) -> list[tuple[str, int]]:
    """``schedule``'s order, for a table its own run has found admissible."""
    place = {line: {math.ceil(k * rounds / v["n"]): k for k in range(1, v["n"] + 1)} for line, v in table.items()}
    require(all(len(place[line]) == v["n"] for line, v in table.items()), "two generations of a line in one round")
    full = [x for x in table if table[x]["n"] == rounds]
    order = full + [x for x in table if x not in full]
    return [(line, bases[line] + place[line][r]) for r in range(1, rounds + 1) for line in order if r in place[line]]


# ── The parent ─────────────────────────────────────────────────────────────


def recount_decision(run: Path, bank: Path, decision: Path, end_sha: str) -> dict:
    """VN's panel decision, recounted from its own cells (the files beside it) against the parent run."""
    from scripts import vn_panel

    d = read(decision)
    rungs = {s: d["pilot"][s]["chosen"] for s in ("100", "256")}
    recount = json.loads(json.dumps(vn_panel.decide(run, bank, decision.parent, rungs, end_sha)))
    check(vm_checks.same_decision(recount, d), "decision does not recount")
    return d


def sealed_generations(run: Path, pst: dict, end: dict, source: str, b0: int, n: int) -> tuple[dict, dict]:
    """Every generation line ``source`` of the sealed run made from its origin ``b0``: each one's seal, its manifests'
    digests and producer pin, and the opening cursor's unbroken chain. Returns the last one's two manifests."""
    b, loop = b0 + n, run / source / "loop"
    rows = end["generations"][source]
    check([r["generation"] for r in rows] == list(range(b0 + 1, b + 1)), "parent generation roster")
    origin = loop / f"gen_{b0:04d}"
    held = pst["parent"]["lines"][source]
    # VN's copy of its own fork is the one VN's claim recorded; VK's directory is not read.
    check(sha(origin / "collect/manifest.json") == held["collect_manifest"]
          and sha(origin / "train/manifest.json") == held["train_manifest"], f"parent origin of {source}")
    pin = {"sha": pst["revision"], "dirty": False}
    cursor = read(origin / "collect/manifest.json")["opening_cursor"]
    c, t = {}, {}
    for r in rows:
        gen = loop / f"gen_{r['generation']:04d}"
        phase = read(gen / "phase.json")
        check(sha(gen / "phase.json") == r["seal"]
              and phase["line"] == source and phase["generation"] == r["generation"] and phase["start_sha"] == end["start"]
              and phase["collect_sha"] == sha(gen / "collect/manifest.json")
              and phase["train_sha"] == sha(gen / "train/manifest.json"), f"parent seal of {gen.name}")
        c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
        check(c["git"] == t["git"] == pin and c["generation"] == t["generation"] == r["generation"], "parent producer")
        # The first draw of a run adds the per-book pass seeds to an older cursor; the positions must follow on.
        check(c["opening_cursor_before"]["books"] == cursor["books"], f"parent opening cursor of {gen.name}")
        cursor = c["opening_cursor"]
    return c, t


def line_boundary(run: Path, pst: dict, end: dict, source: str) -> dict:
    """One VN line's last generation, authenticated from VN's files alone: every generation's seal, the manifests'
    digests and producer pin, the opening cursor's chain, VN's registered settings, its collect and train checks of
    the line at the boundary, and the boundary's outputs. With it, the job time of every generation VN made of it."""
    check(source in pst["lines"] and source not in end["stopped"], f"parent line {source}")
    b0, n = pst["base"], pst["n"][source]
    b, loop = b0 + n, run / source / "loop"
    c, t = sealed_generations(run, pst, end, source, b0, n)
    gen, vk_source = loop / f"gen_{b:04d}", pst["source"][source]
    recipe(c, t, pst["lr"][source], pst["w_wdl"][source], pst["weighting"], pst["mult"])
    cs, ts = vn_checks.line_settings(loop, b0, source, vk_source)
    check(c["config"]["settings"] == cs and t["config"]["settings"] == ts,
          f"parent line {source} does not record VN's registered settings")
    stats = read(gen / "collect/stats.json")
    check(c["stats"] == stats, "parent collect statistics")
    try:
        vn_checks.collect_live(source, c, stats)
        vn_checks.lever_live(source, vk_source, t["summary"], (b - 1, b), b0)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"VTP fork: parent line {source}: not live at the boundary ({exc})") from exc
    o = t["outputs"]
    for key, file in ROLES.items():
        check(o[key] == {"path": str(gen / "train" / file), "sha256": sha(gen / "train" / file)}, f"parent {key}")
    ns = generation_ns(end["jobs"], source)
    check(sorted(ns) == list(range(b0 + 1, b + 1)) and None not in ns.values(), f"parent job times of {source}")
    opening = c["inputs"]["train_openings"]
    return {"source": source, "vk_source": vk_source, "base": b, "loop": str(loop), "seal": end["generations"][source][-1]["seal"],
            "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
            "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
            "carry": o["weight_average_state"]["sha256"], "w_wdl": pst["w_wdl"][source],
            "train_jsonl": opening["path"], "train_sha256": opening["sha256"], "syzygy": cs["syzygy"],
            "history_ns": [[g, ns[g]] for g in sorted(ns)],
            "history_lost_ns": sorted([g, v] for g, v in lost_ns(end["jobs"], source).items()),
            "history_unrecorded": losses_of(source, unrecorded_losses(run))}


def sealed_parent(p: dict, kind: str, registered_as: Callable[[dict], bool]) -> tuple[Path, dict, dict, Path]:
    """(run, end record, start record, decision file) of the permitted parent, a sealed run of ``kind`` with the table
    its own checks registered: its seals and its decision file's digest. The recount and the lines come after."""
    check(set(p) == PARENT_FIELDS, "parent fields")
    run, end, pst = sealed_run(p, kind, registered_as)
    dec = p["decision"]
    check(isinstance(dec, dict) and set(dec) == {"file", "sha256"}, "decision fields")
    decision = Path(str(dec["file"]))
    check(decision.is_absolute() and sha(decision) == dec["sha256"], "decision digest")
    return run, end, pst, decision


def sealed_run(p: dict, kind: str, registered_as: Callable[[dict], bool]) -> tuple[Path, dict, dict]:
    """(run, end record, start record) of the permitted parent, by its seals alone."""
    run = Path(str(p["run"]))
    check(run.is_absolute() and run.resolve(strict=True) == run
          and re.fullmatch(kind + r"-\d{8}", run.name) is not None, f"the parent must be a sealed {kind}-kind run")
    check(sha(run / "end.json") == p["end_sha256"], "parent end seal")
    check(not os.path.lexists(run / "stopped.json"), "stopped parent")
    end, pst = read(run / "end.json"), read(run / "start.json")
    check(end["start"] == sha(run / "start.json") and end["prepared"] == sha(run / "prepared.json"), "parent start seal")
    check(registered_as(pst), f"the parent is not {kind} as registered")
    return run, end, pst


def parent_boundary(p: dict, bank: Path, table: dict[str, dict], recount=recount_decision) -> dict:
    """Authenticate the permitted parent (a sealed VN run and its panel decision) and return, per line of this run,
    the VN boundary it forks. Reads VN's run directory, VN's panel directory and the bank's panel inputs only."""
    run, end, pst, decision = sealed_parent(p, PARENT_KIND, vn_checks.registered)
    d = recount(run, bank, decision, p["end_sha256"])
    # The table continues VN's M as the main line. After any other decision it is the wrong table.
    check(d["next_main_line"] == CONTROL, "VN's decision does not keep M as the main line")
    require(admissible(table), "lines table")
    bounds = {source: line_boundary(run, pst, end, source) for source in sorted({v["source"] for v in table.values()})}
    first = bounds[CONTROL]
    check(all(b[k] == first[k] for b in bounds.values() for k in ("train_jsonl", "train_sha256", "syzygy")),
          "parent lines disagree")
    before = pst["parent"]
    return {"kind": PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"],
            "main_line": d["next_main_line"], "unread_arms": d["unread_arms"], "origin": pst["base"],
            "revision": pst["revision"],
            # What VN's claim recorded of the run before it. Named here, not read.
            "grandparent": {"kind": before["kind"], "run": Path(before["run"]).name, "end_sha256": before["end_sha256"],
                            "decision_sha256": before["decision"]["sha256"]},
            "train_jsonl": first["train_jsonl"], "train_sha256": first["train_sha256"], "syzygy": first["syzygy"],
            "lines": {line: bounds[v["source"]] for line, v in table.items()}}


def settings_round_trip(parent: dict, table: dict[str, dict]) -> None:
    """At the claim: this revision's settings classes record each boundary's settings unchanged (VM's check), and
    every line's settings validate, record themselves unchanged, hold no lever of VK's or VN's, and build the
    expected dataclasses. A setting this revision does not know, or would refuse, refuses the claim here."""
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import collect, learn

    for line, p in parent["lines"].items():
        gen = Path(p["loop"]) / f"gen_{p['base']:04d}"
        c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
        vm_checks.settings_round_trip(c, t)
        cs, ts = line_settings(table[line], c["config"]["settings"], t["config"]["settings"])
        built = learn.TrainSettings(**ts)
        built.validate()
        check(learn.recorded_settings(built) == ts and close(built.lr, rate(table[line]))
              and {k: asdict(built)[k] for k in vk_checks.OFF} == vn_checks.lever_values(line, p["vk_source"]),
              f"train settings of line {line} do not round-trip")
        cbuilt = collect.CollectSettings(**cs)
        collect.validate_settings(cbuilt)
        check(cbuilt.recorded_settings() == cs, f"collect settings of line {line} do not round-trip")
        configs = collect.build_configs(cbuilt, t["config"]["arch"], gen / "collect/starts.txt")
        check(json.loads(json.dumps(collect.recorded_dataclasses(configs)))
              == expected_dataclasses(table[line], c["config"]["dataclasses"]), f"recorded dataclasses of line {line}")


def _positions(cursor: dict) -> dict[str, int]:
    """Openings drawn from each book since its first pass."""
    return {b: (v["pass"] - 1) * v["lines"] + v["pos"] for b, v in cursor["books"].items()}


def _drawn_seeds(manifest: dict) -> set[int]:
    """Every per-generation seed a sealed collect or train recorded (its ``base`` seed is the run's, not one)."""
    out: set[int] = set()
    for key, value in manifest.get("seeds", {}).items():
        if key != "base":
            out |= {x for x in (value if isinstance(value, list) else [value]) if type(x) is int}
    return out


def unused_draws(parent: dict, table: dict[str, dict]) -> dict:
    """At the claim, over every retained manifest of each line's whole lineage: the fork is the lineage's last
    generation, the line starts at the furthest opening position the lineage reached, and none of the seeds its
    generations will use was used in it.
    (A book is drawn pass after pass in a new order, so a line meets an opening again in a later pass, as it always
    has; what must not happen is drawing the same positions, or playing the same seeds, a second time.)"""
    out = {}
    for line, p in parent["lines"].items():
        loop, b = Path(p["loop"]), p["base"]
        used: set[int] = set()
        reached: dict[str, int] = {}
        c: dict = {}
        check({q.name for q in loop.glob("gen_*")} == {f"gen_{g:04d}" for g in range(b + 1)},
              f"line {line} does not fork its lineage's last generation")
        for g in range(1, b + 1):
            c = read(loop / f"gen_{g:04d}/collect/manifest.json")
            used |= _drawn_seeds(c) | _drawn_seeds(read(loop / f"gen_{g:04d}/train/manifest.json"))
            cursor = c.get("opening_cursor")
            if isinstance(cursor, dict) and all("lines" in v for v in cursor["books"].values()):
                at = _positions(cursor)
                reached = {k: max(v, reached.get(k, 0)) for k, v in at.items()}
        cs, _ = line_settings(table[line], c["config"]["settings"], {})
        start = c["opening_cursor"]
        check(_positions(start) == reached, f"line {line} does not start at its lineage's furthest opening")
        procs = cs["collect_procs"]
        planned = [_seed(*x) for g in range(b + 1, b + table[line]["n"] + 1)
                   for x in (*(("collect", g, "proc", i, "of", procs) for i in range(procs)), ("openings", g),
                             ("train", g))]
        check(len(set(planned)) == len(planned) and not used.intersection(planned),
              f"line {line} would reuse a seed of its lineage")
        out[line] = {"after_generation": b, "openings_from": {k: [v["pass"], v["pos"]] for k, v in start["books"].items()},
                     "seeds_planned": len(planned), "seeds_used_by_lineage": len(used)}
    return out


def lineage_bytes(parent: dict) -> dict[str, int]:
    """Bytes of each line's copy of its source line's retained lineage (file sizes only)."""
    return vn_checks.lineage_bytes(parent)


# ── Work lost without a job record ─────────────────────────────────────────


UNKNOWN = "unknown"  # the label of a loss whose job nothing names
MOVED = re.compile(r"^(?P<line>[A-Z])/loop/gen_(?P<g>\d+)/")


def unrecorded_losses(run: Path) -> list[dict]:
    """Every job a host or supervisor loss ended before its record was written, from a VN-form run directory.

    Such a job has no entry in the run's job trace, so no counter derived from the trace shows it. What is left is in
    the next attempt's ``aside`` folder: the open request (written just before the child started), the launch log
    and the partial output. From those and the attempt records, ``at_least_ns`` runs from the request to the last
    file the child wrote, and ``at_most_ns`` from the request to the host's next boot, or, when the host did not
    restart, to the next attempt. Without a readable request the start is bounded by the end of the last recorded job
    of that attempt. Work that the resume sealed from its completed output is in the trace and is not a loss.

    Nothing here enters the time match (the registered rule leaves lost attempts out) and nothing here may stop a
    run: whatever cannot be read widens the bounds, up to the whole attempt, and is said in ``start``."""
    from scripts.vm_control import attempts  # supervisor side only: not for collect's workers

    found = attempts(run)
    out = []
    for k, (before, after) in enumerate(itertools.pairwise(found), 1):
        rebooted = after["boot"] != before["boot"]
        end = after["wall"] - after["mono"] if rebooted else after["wall"]
        loss: dict[str, Any] | None
        try:
            loss = _loss(run, k, before["wall"], end)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            loss = {"label": UNKNOWN, "begin": before["wall"], "least": 0,
                    "start": f"unknown, the attempt's files cannot be read ({type(exc).__name__})"}
        if loss is not None:
            m = LABEL.match(loss["label"])  # None for the identity collect and for an unknown job
            out.append({"label": loss["label"], "line": m["line"] if m else None, "generation": int(m["g"]) if m else None,
                        "attempt": k - 1, "found_by_attempt": k, "at_least_ns": max(0, loss["least"]),
                        "at_most_ns": max(0, loss["least"], end - loss["begin"]), "start": loss["start"],
                        "end": "host boot" if rebooted else "next attempt"})
    return out


def _loss(run: Path, k: int, started: int, end: int) -> dict | None:
    """What attempt ``k - 1`` (started at ``started``, over by ``end``) lost, from the files moved aside for attempt
    ``k``; None when it ended with its last job recorded (a pause, a failed child, a stop between jobs)."""
    from scripts.vm_control import RECORD
    from scripts.vn_control import legible

    folder = run / "aside" / f"{k:02d}"
    if not folder.is_dir():
        return None
    held = folder / "active.json"
    logs = sorted((folder / "jobs").glob("*.log"))
    if not os.path.lexists(held) and not logs:
        return None
    for log in (run / "jobs").glob("*.log"):  # the child had finished: its log stayed, and the resume seals the job
        name, kept = RECORD.match(log.name), log.with_suffix(".json")
        if name is not None and int(name["k"]) < k and (
                not kept.exists() or ((read(kept).get("recovered") or {}).get("by_attempt") or 0) >= k):
            return None
    request = read(held) if os.path.lexists(held) and legible(held) else None
    written = {q: os.stat(q).st_mtime_ns for q in files(folder) if q != held}
    if isinstance(request, dict) and isinstance(request.get("label"), str):
        begin = os.stat(held).st_mtime_ns
        return {"label": request["label"], "begin": begin, "least": max(written.values(), default=begin) - begin,
                "start": "open request"}
    named = {m["label"] for q in logs if (m := RECORD.match(q.name))} or {
        f"{m['line']}-{int(m['g'])}" for q in written if (m := MOVED.match(q.relative_to(folder).as_posix()))}
    done = [r["done"] for r in map(read, sorted((run / "jobs").glob("*.json")))
            if r["attempt"] == k - 1 and r["done"] <= end]
    return {"label": named.pop() if len(named) == 1 else UNKNOWN, "begin": max([started, *done]),
            "least": max(written.values(), default=0) - min(written.values(), default=0),
            "start": "unknown, after the last recorded job"}


def lost_ns(jobs: list[dict], line: str) -> dict[int, int]:
    """From an end seal's job trace: generation -> recorded time of ``line``'s failed and interrupted attempts at it
    (``elapsed_by_line``'s ``lost_ns``, by generation)."""
    out: dict[int, int] = {}
    for r in jobs:
        job = JOB.match(r["name"])
        m = LABEL.match(job["label"]) if job else None
        if m is not None and m["line"] == line and r["code"] not in (0, 8) and r["recovered"] is None:
            out[int(m["g"])] = out.get(int(m["g"]), 0) + r["ns"]
    return out


def losses_of(line: str, losses: list[dict]) -> list[dict]:
    """The losses that were, or may have been, ``line``'s: one whose job is unknown widens every line's upper bound."""
    return [x if x["line"] == line else {**x, "at_least_ns": 0} for x in losses
            if x["line"] == line or x["label"] == UNKNOWN]


def loss_bounds(losses: list[dict]) -> list[int]:
    return [sum(x["at_least_ns"] for x in losses), sum(x["at_most_ns"] for x in losses)]


def job_times(si: dict, jobs: list[dict]) -> dict[str, dict]:
    """Per line, generation -> elapsed job time from the origin: VN's sealed times from this run's start record,
    then this run's own (None when a recovered job's start is unknown)."""
    out = {}
    for line in si["lines"]:
        own, b = generation_ns(jobs, line), fork(si, line)
        history = dict(si["parent"]["lines"][line]["history_ns"])
        check(sorted(history) == list(range(si["origin"] + 1, b + 1)) and all(g > b for g in own), "job time history")
        out[line] = {**history, **own}
    return out


def elapsed(si: dict, jobs: list[dict], losses: list[dict]) -> dict[str, dict]:
    """Per line: the job time of its sealed generations in this run and since the origin, the recorded time of
    failed and interrupted attempts, and the bounds of unrecorded losses. The last two are in neither total."""
    own, times = elapsed_by_line(jobs, si["lines"]), job_times(si, jobs)
    out = {}
    for line in si["lines"]:
        p, ns = si["parent"]["lines"][line], times[line]
        mine = losses_of(line, losses)
        out[line] = {
            "this_run": {**own[line], "unrecorded_lost_ns": loss_bounds(mine)},
            "since_origin": {
                "job_ns": None if None in ns.values() else sum(ns.values()), "generations": len(ns),
                "lost_ns": own[line]["lost_ns"] + sum(v for _, v in p["history_lost_ns"]),
                "unrecorded_lost_ns": loss_bounds([*p["history_unrecorded"], *mine])}}
    return out


# ── Preparation: one private copy of its source line's retained lineage per line ─


def registered(si: dict) -> bool:
    """The start record carries exactly the registered table over its parent's boundaries."""
    table, p = roster(), si["parent"]
    return (admissible(table) and si["table"] == table and si["lines"] == list(table)
            and si["n"] == {k: v["n"] for k, v in table.items()}
            and si["source"] == {k: v["source"] for k, v in table.items()}
            and si["lr"] == {k: rate(v) for k, v in table.items()}
            and si["bases"] == {k: p["lines"][k]["base"] for k in table} and si["origin"] == p["origin"]
            and si.get("carry_games", False) is CARRY_GAMES
            and si.get("skip_resume_files", False) is SKIP_RESUME_FILES
            and set(p["lines"]) == set(table) and all(p["lines"][k]["source"] == v["source"] for k, v in table.items()))


def prepare(run: Path, ready=lambda: None) -> dict:
    return vn_checks.prepare(run, ready, registered)


def verify_prepared(run: Path, *, quick: bool = False) -> dict:
    return vn_checks.verify_prepared(run, quick=quick, table=registered)


# ── One generation ─────────────────────────────────────────────────────────


class VoPhase(VnPhase):
    """VN's generation audit for a line that continues a VN line from its own fork, at the line's own rate."""

    SCHEMA = "VO_PHASE_V1"

    def checks(self) -> Any:
        """The module that holds the run's table and settings: this one, or a later run's (scripts/vp_checks.py)."""
        return sys.modules[__name__]

    # Replaces VnPhase's __init__, which adds VN's levers to a VK boundary; every attribute it sets is set here.
    def __init__(self, run: Path, line: str, generation: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        s, checks = read(run / "start.json"), self.checks()
        require(checks.registered(s) and line in s["lines"], "outside registered generation range")
        b, row_, p = fork(s, line), s["table"][line], s["parent"]["lines"][line]
        require(b < generation <= b + row_["n"], "outside registered generation range")
        self.start = {**s, "base": b}  # the inherited audit asks where this line's own generations begin
        self.width_told = vo_search.topk_told(s["table"])  # the width is proven only in a run where a line changes it
        self.interior_told = vo_search.interior_told(s["table"])  # so is the rule below the root
        self.run, self.line, self.g = run, line, generation
        self.source = p["vk_source"]
        self.loop = run / line / "loop"
        self.d = self.loop / f"gen_{generation:04d}"
        self.prev = self.loop / f"gen_{generation - 1:04d}"
        require(
            self.loop.resolve() == self.loop and self.d.resolve() == self.d and self.prev.resolve() == self.prev,
            "need absolute physical loop paths",
        )
        self.base = self.loop / f"gen_{b:04d}"
        require(sha(self.base / "collect/manifest.json") == p["collect_manifest"]
                and sha(self.base / "train/manifest.json") == p["train_manifest"], "fork boundary seal")
        c, t = read(self.base / "collect/manifest.json"), read(self.base / "train/manifest.json")
        self.weighting = s["weighting"]
        self.lr, self.w_wdl, self.heads_only = s["lr"][line], s["w_wdl"][line], True
        recipe(c, t, LR, self.w_wdl, self.weighting, s["mult"])  # the boundary's own rate, whatever the line's is
        expect(c["inputs"]["train_openings"], sha256=s["train_sha256"], path=s["train_jsonl"])
        inherited = t["config"]["settings"]
        self.collect, self.train = checks.line_settings(row_, c["config"]["settings"], inherited)
        require(close(self.train["lr"], self.lr)
                and vn_checks.lever_part(self.train) == {**vk_checks.COMMON, **vk_checks.LEVERS[self.source]}, "line levers")
        self.dataclasses = checks.expected_dataclasses(row_, c["config"]["dataclasses"])
        self.dataclasses["opening"]["opening_fen_list_path"] = str(self.d / "collect/starts.txt")
        self.PROCS = self.collect["collect_procs"]
        self.SEARCHES = (self.collect["sims"], self.collect["fast_sims"])
        self.arch = dict(t["config"]["arch"])
        # The optimizer's record as it must be read off the live optimizer: the boundary's at this line's rate.
        self.optimizer = realised_optimizer(t, self.lr)
        fork_next = generation - 1 == b
        self.continued = dict(CONTINUED)
        if fork_next and not close(self.lr, LR):  # the restore brings the old rate back; it is replaced once, here
            changed = {"checkpoint": LR, "requested": self.lr}
            self.continued = {"reapplied": True, "differed": {"peak_lr": changed, "lr_floor": changed},
                              "group_differed": []}
        self.old = read(self.prev / "train/manifest.json")
        expect(self.old, generation=generation - 1)
        # The parent's pin and settings are accepted for the fork boundary only; every later parent is this run's
        # own, at this run's revision (``revision_of``), with the line's registered settings.
        expect(self.old["config"], arch=self.arch, settings=inherited if fork_next else self.train)
        expect(self.old, git={"sha": self.revision_of(s, generation - 1), "dirty": False})
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in ROLES}
        self.lever: dict = {}
        self.collected: dict = {}
        self.rates: dict = {}

    def revision_of(self, s: dict, generation: int) -> str:
        """The revision that made ``generation`` of this line: the parent's at the fork, then this run's."""
        return s["parent"]["revision"] if generation == fork(s, self.line) else s["revision"]

    def collect_check(self) -> dict:
        """VN's audit of the collect, then the proof that the line's own search settings acted (scripts/vo_search.py)."""
        from chess_anti_engine.simple_rl.collect import CollectSettings, realised_eval_max_batch

        # The batch capacity the collect must have realised follows the line's own settings: 4096 at 128 games and
        # topk 16, 2048 at topk 8.
        settings = CollectSettings(**self.collect)
        self.EVAL_MAX_BATCH = realised_eval_max_batch(settings)
        games = super().collect_check()
        stats, fork_stats = (read(x / "collect/stats.json") for x in (self.d, self.base))
        self.collected["search"] = self.search_shown(stats, fork_stats, int(settings.topk))
        return games

    def search_shown(self, stats: dict, fork_stats: dict, topk: int) -> dict:
        """What the sealed collect's rows and counters show of the line's search; each reading refuses another one."""
        out = {"scale": vo_search.scale_shown(self.line, self.d / "collect", self.collect["q_spread_floor"]),
               "batch": vo_search.batch_shown(self.line, stats, fork_stats, self.collect.get("gumbel_target_batch", 0),
                                              self.collect["q_spread_floor"])}
        if self.width_told:
            out["width"] = vo_search.width_shown(self.line, self.d / "collect", topk)
        if self.interior_told:
            out["interior"] = vo_search.interior_shown(self.line, stats, self.collect)
        return out

    def check_rates(self, t: dict, s: dict, head: dict, mult: float) -> None:
        super().check_rates(t, s, head, mult)
        self.rates = {"trunk": s["realised_lr_param_groups"], "value_head": head["final_effective_lr"],
                      "reapplied": s["optimizer_continue_check"]["reapplied"]}

    def train_check(self, games: dict) -> dict:
        out = super().train_check(games)
        out["lever"]["rates"] = self.rates
        return out


def check_generation(run: Path, line: str, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train (rates and levers included) and receipt."""
    phase = VoPhase(run, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(None), "phase receipt")
    return result

