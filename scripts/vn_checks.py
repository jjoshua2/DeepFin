"""VN: the run after VK. Lines forked from a sealed VK run's final boundaries, differing in one lever each.

The parent is a sealed VK-kind run, named in the permit with its end seal and its panel decision file. From the
decision: W, the line VK's rule named as the next main line (``M`` when no arm gained), and whether both auxiliary
policy targets gained (``wave_2_adds_pair``). C is the line new levers fork from and are read against: VK's W
line (VK's M when no arm gained).

  M  VK's M, unchanged (the control and main line).
  W  VK's W line continuing with its lever; only when W is not M (the repeat reading W - M).
  T  from C, plus the short-term value target: the collect stores it, the learn step trains it.
  P  from W, plus the other auxiliary policy target; only when both gained and W is one of the two.
  H  from C, collecting at 32 / 200 searches with four processes; N_H generations instead of N.

Each line's boundary B (VK's base + 24), with all of its state, is copied into this run's own ``<line>/loop`` (new
inodes, never links). Nothing is written in the parent. Generation B was built at VK's revision with VK's recorded
settings: that pin and those settings are accepted for the fork boundary only, and the parent's sealed summary is
read in the form VK's revision wrote. Every generation this run writes carries this run's revision, the line's
registered settings and the current form of every record, and must show its lever acting. CPU only.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from scripts import vk_checks, vm_checks
from scripts.tied_phase_checks import expect, require
from scripts.tied_prepare import ROLES, check, copy_file, files, read, sha, tree
from scripts.tied_prepare import write as write_file
from scripts.vlc_checks import close
from scripts.vm_checks import CONTINUED, LR, VmPhase, diagnostics, inventory, recipe

RUN_PREFIX = "VN"
PARENT_KIND = "VK"
PARENT_FIELDS = {"run", "end_sha256", "decision"}
CONTROL = "M"
LINES: tuple[str, ...] = ("M", "W", "T", "P", "H")  # every possible line, in the order of a round (H is placed)
N = 24  # generations of M, W, T, P

# ══ PRE-LAUNCH AMENDMENT BLOCK (1 of 3: this table) ════════════════════════
# T_WEIGHT and N_H are set from the GPU smoke of 2026-12-19 (numbers and arithmetic in the record's amendment
# section). SMOKE_CONFIRMED is set by the commit that records a second smoke, with everything the record lists under
# "What a smoke must show before the claim": COVERAGE_FLOOR against a real collect with #2052, T's generation B+2
# with the target in both window generations, and this module's own checks run on that real output. The claim refuses
# without it. An edit here is an edit of three blocks (this one, the block of the same name in tests/test_vn.py, the
# record's) and, when the flag changes, of the texts tests/test_vn_record.py ties to it.
T_WEIGHT = 0.25  # the short-term value term's weight in T's objective
N_H = 13  # H's generations: floor(24 / r), r = whole-job seconds of one 32/200 generation over one 16/100 one
COVERAGE_FLOOR = 0.99  # the least share of a T collect's stored rows that must carry the short-term value target
SMOKE_CONFIRMED: bool = True
# ══ END OF THE PRE-LAUNCH AMENDMENT BLOCK ══════════════════════════════════

# ── The lines table ────────────────────────────────────────────────────────
# Names taken from #2048 (learn step and collect) are in this block and nowhere else in the VN scripts; the
# auxiliary and surprise names stay in scripts/vk_checks.py. tests/test_vn.py binds each to its own table.
SHORT_WEIGHT, SHORT_HORIZON = "w_short_value", "short_value_horizon"
SHORT_COLLECT = "short_value_horizons"  # the collect setting; also its key in the recorded GameConfig
SHORT_RECORD = "short_value"  # in the train summary's aux_targets, and in the collect's stats.json
# #2052's additions to the collect's record: required, so a pin without it is refused at T's first collect.
SHORT_COVERAGE = ("rows_without_target", "single_reply_plies", "games_with_gap")
# The causes games_with_gap counts by: utils.short_value.SHORT_VALUE_GAP_CAUSES, compared at the claim.
SHORT_GAPS = ("stockfish_ply", "two_search_records", "no_search_record")
SHORT_ROWS = "short_value_rows"  # in aux_targets.rows[generation], and in every held-out reading
HELDOUT_KEYS = ("short_value_rows", "short_value_ce", "short_value_target_entropy")
HELDOUT_READINGS = ("heldout_before", "heldout_after")
HORIZON = 8  # the learn step's default: recorded settings carry no horizon key at this value
HORIZONS = "4,8,16,32"  # every registered horizon is stored, so a later run can train another without recollecting
SHORT_HEAD_CHECKPOINT = "value_sf_eval"  # the reused head's module name in the checkpoint
# H's collect settings, and where the recorded dataclasses show them.
DEEP = {"sims": 200, "fast_sims": 32, "collect_procs": 4}
DEEP_RECORDED = {("search", "simulations"): 200, ("search", "fast_simulations"): 32}
PARENT_COLLECT = {"sims": 100, "fast_sims": 16, "collect_procs": 6}
# The realised auxiliary weights a train summary sealed at VK's pin carries (before #2048 added the fourth).
VK_PIN_WEIGHTS = ("w_soft", "w_future", "w_moves_left")
PAIR = ("A", "U")  # VK's two auxiliary policy target lines


def roster(winner: str, pair: bool) -> dict[str, dict]:
    """The run's lines for a VK decision, in round order: line -> its VK source line and its generation count.
    P runs only when both auxiliary targets gained and W is one of them (with W = S the pair has no single base
    line; that case needs its own registration)."""
    require(winner in vk_checks.LINES, "decision winner")
    lines = {"M": {"source": "M", "n": N}}
    if winner != CONTROL:
        lines["W"] = {"source": winner, "n": N}
    lines["T"] = {"source": winner, "n": N}
    if pair and winner in PAIR:
        lines["P"] = {"source": winner, "n": N}
    lines["H"] = {"source": winner, "n": N_H}
    return lines


def valid_n_h(n_h: object) -> bool:
    """The generation counts H may be registered with: the schedule can place them (at most one a round) and the
    panel can plan them (four generations of H's own). The one definition, used by the schedule and the panel."""
    return type(n_h) is int and 4 <= n_h <= N


def control_of(line: str, lines: tuple[str, ...] | list[str]) -> str:
    """The line each arm is read against: W against M; T, H and P against C (W when it runs, else M)."""
    require(line in lines and line != CONTROL, "arm")
    return CONTROL if line == "W" or "W" not in lines else "W"


def added_train(line: str, source: str) -> dict:
    """What ``line`` adds to its source line's recorded train settings."""
    if line == "T":
        return {SHORT_WEIGHT: T_WEIGHT}
    if line == "P":
        require(source in PAIR, "the pair needs an auxiliary base line")
        return dict(vk_checks.LEVERS[PAIR[1 - PAIR.index(source)]])
    return {}


def added_collect(line: str) -> dict:
    """What ``line`` changes in its source line's recorded collect settings."""
    return {"T": {SHORT_COLLECT: HORIZONS}, "H": dict(DEEP)}.get(line, {})


def levers(line: str, source: str) -> dict:
    """Every train lever ``line`` carries: its VK source line's, plus its own."""
    return {**vk_checks.LEVERS[source], **added_train(line, source)}


def lever_values(line: str, source: str) -> dict:
    """Every lever setting as ``line``'s settings object must hold it: the registered value, or off."""
    return {**vk_checks.OFF, **vk_checks.COMMON, **levers(line, source)}


def lever_part(settings: dict) -> dict:
    """The lever settings a recorded settings dict carries (a field at its off value is not recorded)."""
    return {k: v for k, v in settings.items() if k in vk_checks.OFF}


def expected_dataclasses(parent: dict, line: str) -> dict:
    """The collect manifest's recorded dataclasses for ``line``: the parent's, with the line's own change written
    out here (not rebuilt from the settings object the child checks against it)."""
    out = json.loads(json.dumps(parent))
    if line == "T":
        require(SHORT_COLLECT not in out["game"], "the parent already stores the short-term value target")
        out["game"][SHORT_COLLECT] = HORIZONS
    if line == "H":
        want = {("search", "simulations"): PARENT_COLLECT["sims"], ("search", "fast_simulations"): PARENT_COLLECT["fast_sims"]}
        require(all(out[a][b] == v for (a, b), v in want.items()), "the parent's recorded searches")
        for (a, b), v in DEEP_RECORDED.items():
            out[a][b] = v
    return out


def schedule(base: int, lines: dict[str, dict]) -> list[tuple[str, int]]:
    """Every generation job in order, fixed by the table alone. Round r = 1..N runs generation base + r of every
    line but H, in ``LINES`` order; H's k-th generation (k = 1..n_H) follows the round r = ceil(k * N / n_H), the
    round in which the other lines have just completed that many generations. With n_H <= N a round holds at
    most one generation of H, and H's last generation follows the last round."""
    n_h = lines["H"]["n"]
    require(valid_n_h(n_h) and all(v["n"] == N for k, v in lines.items() if k != "H"), "generation counts")
    place = {math.ceil(k * N / n_h): k for k in range(1, n_h + 1)}
    require(len(place) == n_h, "two generations of H in one round")
    out: list[tuple[str, int]] = []
    for r in range(1, N + 1):
        out.extend((line, base + r) for line in LINES if line in lines and line != "H")
        if r in place:
            out.append(("H", base + place[r]))
    return out


# ── Lever checks ───────────────────────────────────────────────────────────


def _number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def short_value_live(line: str, on: bool, s: dict, generations: tuple[int, ...], base: int) -> dict:
    """The short-term value term in one sealed train summary of this run (``generations``: the phase's window, g-1
    and g in this run). On (T): the registered horizon, rows with the target in the newest window generation (and
    in an older one unless it is the fork boundary, whose rows the parent collected without the target), the per-row value weight applied, the value-head step
    multiplier not applied to the head, and a held-out reading on rows > 0. Off: none of that, anywhere.
    The realised weight, the loss, the head's movement and the trunk-gradient term are vk_checks.levers_live's."""
    a = s.get(vk_checks.AUX_RECORD)
    record = a.get(SHORT_RECORD) if isinstance(a, dict) else None
    readings = {k: s[k] for k in HELDOUT_READINGS}
    readings["heldout_average"] = s["weight_average"]["heldout_average"]
    if not on:
        require(record is None and (not isinstance(a, dict) or (SHORT_RECORD in a and all(SHORT_ROWS not in r for r in a["rows"].values()))),
                f"{line}: unexpected short-term value record")
        require(all(k not in r for r in readings.values() for k in HELDOUT_KEYS),
                f"{line}: unexpected short-term value held-out reading")
        return {}
    require(isinstance(record, dict) and isinstance(a, dict), f"{line}: no short-term value record")
    assert isinstance(record, dict)
    assert isinstance(a, dict)
    window = [str(g) for g in sorted(generations)]
    new = window[-1]
    gens = record["generations"]
    require(record["horizon"] == HORIZON and set(gens) == set(window), f"{line}: short-term value horizon or window")
    require(gens[new]["rows_with_target"] > 0, f"{line}: the newest generation has no row with a short-term value target")
    for old in window[:-1]:
        if int(old) == base:
            require(gens[old]["rows_with_target"] == 0, f"{line}: the fork boundary's rows carry a short-term value target")
        else:
            require(gens[old]["rows_with_target"] > 0, f"{line}: generation {old} has no row with the target")
    require(all(a["rows"][g][SHORT_ROWS] == gens[g]["rows_with_target"] for g in window),
            f"{line}: short-term value rows of the window")
    require(record["value_row_weight_applied"] is True and record["value_head_lr_mult_scales_head"] is False,
            f"{line}: short-term value weighting or head step")
    first = record["loss_on_first_batch"]
    require(all(_number(first[w]["loss"]) and first[w]["loss"] > 0 for w in ("before", "after")),
            f"{line}: short-term value loss on the first batch")
    for name, r in readings.items():
        require(isinstance(r.get(HELDOUT_KEYS[0]), int) and r[HELDOUT_KEYS[0]] > 0 and _number(r[HELDOUT_KEYS[1]])
                and _number(r[HELDOUT_KEYS[2]]), f"{line}: no held-out short-term value reading in {name}")
    held = readings["heldout_after"]
    return {"horizon": record["horizon"], "rows_with_target": {g: gens[g]["rows_with_target"] for g in window},
            "rows_without_target": {g: gens[g]["rows_without_target"] for g in window},
            "mean_target_entropy": gens[new]["mean_target_entropy"],
            "first_batch_loss": {w: first[w]["loss"] for w in ("before", "after")},
            "heldout": {k: held[k] for k in HELDOUT_KEYS},
            "heldout_average": {k: readings["heldout_average"][k] for k in HELDOUT_KEYS}}


def lever_live(line: str, source: str, s: dict, generations: tuple[int, ...], base: int) -> dict:
    """Prove from one sealed train summary of this run that ``line``'s levers acted and no other did.
    ``generations`` are the collected generations of the phase's window (g-1 and g in this run)."""
    own = levers(line, source)
    out = vk_checks.levers_live(line, own, s, generations)
    out[SHORT_RECORD] = short_value_live(line, SHORT_WEIGHT in own, s, generations, base)
    return out


def short_value_rows_trained(s: dict, g: int, collected: int, earlier: dict | None) -> None:
    """T's phase of generation ``g`` used every row its two collects stored the target on. ``collected``: the count
    in g's sealed collect statistics; ``earlier``: g-1's own train summary, None when g-1 is the fork boundary (whose
    rows carry no target, required by short_value_live).

    Both are equalities, because the learn step gives them by construction. It splits a collect's rows into training
    and held-out ones by game id alone (``learn.holdout_mask``), so every row is in exactly one part, the same one in
    g's phase and in g+1's; it counts the target on the rows as loaded, before the sampler, the per-game thinning and
    the target preparation; nothing removes duplicates; and its one extra condition, a network-turn row, holds for
    every row ``selfplay.finalize`` writes. The collect counts the same flag on the same shards."""
    gens = s[vk_checks.AUX_RECORD][SHORT_RECORD]["generations"]
    trained, held = gens[str(g)]["rows_with_target"], s["heldout_after"][SHORT_ROWS]
    require(trained + held == collected, f"T: generation {g} trained {trained} rows with the short-term value target and "
                                         f"held out {held}; its collect stored it on {collected}")
    if earlier is not None:
        before = earlier[vk_checks.AUX_RECORD][SHORT_RECORD]["generations"][str(g - 1)]["rows_with_target"]
        again = gens[str(g - 1)]["rows_with_target"]
        require(again == before, f"T: generation {g - 1} has {again} training rows with the target in the phase of {g}, "
                                 f"{before} in its own")


def parent_lever(source: str, s: dict, generation: int) -> dict:
    """The VK line's lever in its boundary summary, in the form VK's pin wrote: three realised auxiliary weights
    and no short-term value key anywhere. Raises unless the parent line's lever was live at the boundary."""
    out = vk_checks.levers_live(source, vk_checks.LEVERS[source], s, (generation - 1, generation),
                                weights=VK_PIN_WEIGHTS)
    a = s.get(vk_checks.AUX_RECORD)
    require(not isinstance(a, dict) or SHORT_RECORD not in a, f"parent {source}: a record newer than VK's pin")
    return out


def collect_live(line: str, c: dict, st: dict, shape: dict | None = None) -> dict:
    """The collect levers in one sealed collect of this run: T stores the short-term value target on at least
    COVERAGE_FLOOR of its rows (counted by the collect off the written rows, ``short_value`` in its sealed
    stats.json, which must carry #2052's coverage counts; a further gap cause is accepted, since the floor judges the
    coverage and the causes are for the operator); H realises 32 / 200 searches with four processes; every other line
    shows neither. The process
    count, the search budget of the stored rows and the recorded dataclasses are checked by the generation audit
    itself. ``shape``: the searches and processes of a line of a later run, whose own table names them."""
    stored = st.get(SHORT_RECORD)
    if line == "T":
        require(isinstance(stored, dict) and stored["horizons"] == [int(x) for x in HORIZONS.split(",")]
                and 0 < stored["rows"] <= stored["of_rows"] == st["rows"], "T: short-term value targets stored")
        assert isinstance(stored, dict)
        gaps = stored.get("games_with_gap")
        require(set(SHORT_COVERAGE) <= set(stored) and isinstance(gaps, dict) and set(SHORT_GAPS) <= set(gaps),
                "T: the collect does not record the short-term value target's coverage (a revision without #2052)")
        require(stored["rows_without_target"] == stored["of_rows"] - stored["rows"], "T: short-term value row counts")
        require(stored["rows"] >= COVERAGE_FLOOR * stored["of_rows"],
                f"T: {stored['rows']} of {stored['of_rows']} rows ({stored['rows'] / stored['of_rows']:.1%}) carry the "
                f"short-term value target, below the floor of {COVERAGE_FLOOR:.0%}")
    else:
        require(stored is None and SHORT_ROWS not in st, f"{line}: unexpected short-term value target in the collect")
    want = shape or (DEEP if line == "H" else PARENT_COLLECT)
    settings, search = c["config"]["settings"], c["config"]["dataclasses"]["search"]
    require(all(settings[k] == v for k, v in want.items()) and c["collect_procs"] == want["collect_procs"]
            and search["simulations"] == want["sims"] and search["fast_simulations"] == want["fast_sims"]
            and set(st["rows_by_search_budget"]) == {str(want["sims"])}, f"{line}: realised searches or processes")
    out = {"searches": [search["simulations"], search["fast_simulations"]], "collect_procs": c["collect_procs"],
           "gumbel_topk": search["gumbel_topk"]}
    if isinstance(stored, dict):
        out[SHORT_RECORD] = {"rows": stored["rows"], "of_rows": stored["of_rows"],
                             "share": stored["rows"] / stored["of_rows"], **{k: stored[k] for k in SHORT_COVERAGE}}
    return out


# ── The parent ─────────────────────────────────────────────────────────────


def recount_decision(run: Path, bank: Path, decision: Path, end_sha: str) -> dict:
    """VK's panel decision, recounted from its own cells (the files beside it) against the parent run."""
    from scripts import vk_panel

    d = read(decision)
    rungs = {s: d["pilot"][s]["chosen"] for s in ("100", "256")}
    recount = json.loads(json.dumps(vk_panel.decide(run, bank, decision.parent, rungs, end_sha)))
    check(vm_checks.same_decision(recount, d), "decision does not recount")
    return d


def line_boundary(run: Path, pst: dict, end: dict, source: str) -> dict:
    """One VK line's final boundary, authenticated as vm_checks.parent_boundary authenticates a VM parent's: seal,
    producer pin, recipe, outputs; plus VK's registered settings for that line and its lever live at the boundary."""
    check(source not in end["stopped"], f"parent line {source} stopped")
    rows = end["generations"][source]
    b0, n = pst["base"], pst["N"]
    check([r["generation"] for r in rows] == list(range(b0 + 1, b0 + n + 1)), "parent generation roster")
    b = b0 + n
    loop = run / source / "loop"
    gen = loop / f"gen_{b:04d}"
    phase = read(gen / "phase.json")
    check(sha(gen / "phase.json") == rows[-1]["seal"]
          and phase["line"] == source and phase["generation"] == b and phase["start_sha"] == end["start"]
          and phase["collect_sha"] == sha(gen / "collect/manifest.json")
          and phase["train_sha"] == sha(gen / "train/manifest.json"), "parent boundary seal")
    c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
    pin = {"sha": pst["revision"], "dirty": False}
    check(c["git"] == t["git"] == pin and c["generation"] == t["generation"] == b, "parent producer")
    w_wdl = pst["w_wdl"][source]
    recipe(c, t, pst["lr"][source], w_wdl, pst["weighting"], pst["mult"])
    # VK recorded, for every generation of this line, its own parent's settings plus the line's lever.
    inherited = read(loop / f"gen_{b0:04d}/train/manifest.json")["config"]["settings"]
    check(t["config"]["settings"] == vk_checks.line_settings(inherited, source),
          f"parent line {source} does not record VK's registered settings")
    cs = c["config"]["settings"]
    check(all(cs[k] == v for k, v in PARENT_COLLECT.items()) and SHORT_COLLECT not in cs, "parent collect settings")
    try:
        parent_lever(source, t["summary"], b)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"VTP fork: parent line {source}: lever not live at the boundary ({exc})") from exc
    o = t["outputs"]
    for key, file in ROLES.items():
        check(o[key] == {"path": str(gen / "train" / file), "sha256": sha(gen / "train" / file)}, f"parent {key}")
    opening = c["inputs"]["train_openings"]
    return {"source": source, "base": b, "loop": str(loop), "seal": rows[-1]["seal"],
            "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
            "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
            "carry": o["weight_average_state"]["sha256"], "w_wdl": w_wdl,
            "train_jsonl": opening["path"], "train_sha256": opening["sha256"], "syzygy": cs["syzygy"]}


def parent_boundary(p: dict, bank: Path, recount=recount_decision) -> dict:
    """Authenticate the permitted parent (a sealed VK run and its panel decision) and return, per line of this
    run, the VK boundary it forks. Reads only."""
    check(set(p) == PARENT_FIELDS, "parent fields")
    run = Path(str(p["run"]))
    check(run.is_absolute() and run.resolve(strict=True) == run
          and re.fullmatch(PARENT_KIND + r"-\d{8}", run.name) is not None, "the parent must be a sealed VK-kind run")
    check(sha(run / "end.json") == p["end_sha256"], "parent end seal")
    check(not os.path.lexists(run / "stopped.json"), "stopped parent")
    end, pst = read(run / "end.json"), read(run / "start.json")
    check(end["start"] == sha(run / "start.json"), "parent start seal")
    check(pst["lines"] == list(vk_checks.LINES) and pst["levers"] == vk_checks.LEVERS
          and pst["common"] == vk_checks.COMMON and pst["N"] == vk_checks.N, "the parent is not VK as registered")
    dec = p["decision"]
    check(isinstance(dec, dict) and set(dec) == {"file", "sha256"}, "decision fields")
    decision = Path(str(dec["file"]))
    check(decision.is_absolute() and sha(decision) == dec["sha256"], "decision digest")
    d = recount(run, bank, decision, p["end_sha256"])
    winner, pair = d["next_main_line"], d["wave_2_adds_pair"]
    check(winner in vk_checks.LINES and isinstance(pair, bool)
          and (winner == CONTROL or d["arms"][winner]["verdict"] == "CLEAR GAIN"), "decision winner")
    lines = roster(winner, pair)
    bounds = {source: line_boundary(run, pst, end, source) for source in sorted({v["source"] for v in lines.values()})}
    first = bounds[CONTROL]
    check(all(b[k] == first[k] for b in bounds.values() for k in ("base", "train_jsonl", "train_sha256", "syzygy")),
          "parent lines disagree")
    return {"kind": PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": dec,
            "winner": winner, "pair": pair, "unread_arms": d["unread_arms"],
            "base": first["base"], "revision": pst["revision"],
            "train_jsonl": first["train_jsonl"], "train_sha256": first["train_sha256"], "syzygy": first["syzygy"],
            "lines": {line: bounds[v["source"]] for line, v in lines.items()}}


def line_settings(run_or_loop: Path, b: int, line: str, source: str) -> tuple[dict, dict]:
    """(collect settings, train settings) every generation of ``line`` records: its source boundary's, plus the
    line's own change."""
    gen = run_or_loop / f"gen_{b:04d}"
    c = read(gen / "collect/manifest.json")["config"]["settings"]
    t = read(gen / "train/manifest.json")["config"]["settings"]
    return {**c, **added_collect(line)}, {**t, **added_train(line, source)}


def settings_round_trip(parent: dict) -> None:
    """At the claim: this revision's settings classes record each source line's settings unchanged (VM's check),
    and every line's settings validate, record themselves unchanged and hold exactly the registered lever values;
    the collect settings likewise, and the dataclasses they build are the expected ones. A name this revision does
    not know, or a table the learn step or the collect would refuse, refuses the claim here; so does a collector
    that counts the causes of a missing short-term value target under other names than ``collect_live`` asks for."""
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import collect, learn
    from chess_anti_engine.utils import short_value

    check(set(learn.LEVER_OFF_SETTINGS) == set(vk_checks.OFF) and dict(learn.LEVER_OFF_SETTINGS) == vk_checks.OFF,
          "the lever settings differ from this revision's")
    check(learn.LEVER_OFF_SETTINGS[SHORT_HORIZON] == HORIZON, "the default short-term value horizon")
    check(set(short_value.SHORT_VALUE_GAP_CAUSES) == set(SHORT_GAPS),
          f"the collector counts missing short-term value targets by {sorted(short_value.SHORT_VALUE_GAP_CAUSES)}, "
          f"T's collect check asks for {sorted(SHORT_GAPS)}")
    for line, p in parent["lines"].items():
        gen = Path(p["loop"]) / f"gen_{p['base']:04d}"
        c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
        vm_checks.settings_round_trip(c, t)
        cs, ts = line_settings(Path(p["loop"]), p["base"], line, p["source"])
        built = learn.TrainSettings(**ts)
        built.validate()
        check(learn.recorded_settings(built) == ts
              and {k: asdict(built)[k] for k in vk_checks.OFF} == lever_values(line, p["source"]),
              f"train settings of line {line} do not round-trip")
        cbuilt = collect.CollectSettings(**cs)
        collect.validate_settings(cbuilt)
        check(cbuilt.recorded_settings() == cs, f"collect settings of line {line} do not round-trip")
        configs = collect.build_configs(cbuilt, t["config"]["arch"], gen / "collect/starts.txt")
        want = expected_dataclasses(c["config"]["dataclasses"], line)
        check(json.loads(json.dumps(collect.recorded_dataclasses(configs))) == want,
              f"recorded dataclasses of line {line}")


def parent_feeds_levers(parent: dict) -> dict:
    """At the claim, before the permit is used: every line's source boundary can feed the line's levers. The
    auxiliary and surprise levers (W, P, and T or H when they inherit one) need what VK's claim demanded: the
    stored fields with a row flagged, and the head's parameters. T's own lever needs nothing stored in the parent:
    its first window presents the parent's last generation, collected without the target, beside its own first
    generation, which the learn step accepts (it refuses only a newest generation without it). It does need the
    reused head's parameters in the checkpoint. Reads only."""
    out = {}
    for line, p in parent["lines"].items():
        gen = Path(p["loop"]) / f"gen_{p['base']:04d}"
        own = levers(line, p["source"])
        found: dict = {"levers": own}
        shards = sorted((gen / "collect/shards").glob("shard_*.zarr"))
        check(bool(shards), f"no shards in the parent's line {p['source']}")
        stored = {k for k in own if k in vk_checks.STORED and own[k]}
        if stored:
            fields = vk_checks.stored_fields(shards[0])
            for k in sorted(stored):
                missing = [name for name in vk_checks.STORED[k] if name not in fields]
                check(not missing, f"{line}: the parent's rows store no {missing}: {k} would have nothing to read")
                check((fields[vk_checks.STORED_FLAG[k]] or 0) > 0,
                      f"{line}: no row of the parent's {shards[0].name} carries {vk_checks.STORED_FLAG[k]}")
            found["flagged_rows"] = {vk_checks.STORED_FLAG[k]: fields[vk_checks.STORED_FLAG[k]] for k in sorted(stored)}
        heads = sorted({vk_checks.AUX[k][1] for k in own if k in vk_checks.AUX and own[k]})
        if heads:
            names = vk_checks.checkpoint_names(gen / "train" / ROLES["model"])
            for head in heads:
                check(any(re.search(rf"(^|\.){head}\.", name) for name in names),
                      f"{line}: the parent's checkpoint has no {head} head")
        found["heads"] = heads
        out[line] = found
    return out


def lineage_bytes(parent: dict) -> dict[str, int]:
    """Bytes of each line's copy of its source line's retained lineage (file sizes only)."""
    return {line: vk_checks.lineage_bytes(Path(p["loop"]), p["base"]) for line, p in parent["lines"].items()}


# ── Preparation: one private copy of its source line's retained lineage per line ─


def fork(si: dict, line: str) -> int:
    """The parent generation ``line`` continues: this run's one ``base``, or, in a run whose lines fork at different
    generations (scripts/vo_checks.py), the line's own entry of ``bases``."""
    return si["bases"][line] if "bases" in si else si["base"]


def seam(si: dict, line: str) -> int:
    """The last generation of ``line`` that this run's own jobs did not make, up to which its loop is a copy: the fork, or, in
    a run continued from its stopped first part (scripts/vp_continue.py), that part's last sealed generation."""
    return si["predecessor"]["lines"][line]["base"] if "predecessor" in si else fork(si, line)


def copied(si: dict, line: str) -> tuple[dict, int]:
    """(the boundary whose lineage the run's copy for ``line`` holds, its generation): the parent's, or the first part's."""
    return si["predecessor" if "predecessor" in si else "parent"]["lines"][line], seam(si, line)


def copy_items(si: dict, line: str) -> dict[str, str]:
    """``inventory`` of that boundary. A continued line's next generation also reads its boundary's receipt."""
    p, b = copied(si, line)
    items = inventory(Path(p["loop"]), b)
    return {**items, f"gen_{b:04d}/phase.json": p["seal"]} if "predecessor" in si else items


def record(run: Path) -> dict:
    si = read(run / "start.json")
    out: dict = {**{k: si[k] for k in ("base", "bases") if k in si}, "parent_end": si["parent"]["end_sha256"],
                 "start": sha(run / "start.json"), "lines": {}}
    for line in si["lines"]:
        p, b = copied(si, line)
        gen = run / line / "loop" / f"gen_{b:04d}"
        o = read(gen / "train/manifest.json")["outputs"]
        row = {"raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
               "carry": o["weight_average_state"]["sha256"],
               "train_manifest": sha(gen / "train/manifest.json"),
               "collect_manifest": sha(gen / "collect/manifest.json")}
        check(all(row[k] == p[k] for k in row), f"fork boundary of {line} differs from the parent")
        out["lines"][line] = row
    return out


def registered(si: dict) -> bool:
    """The start record carries exactly the registered table for its parent's decision."""
    p = si["parent"]
    lines = roster(p["winner"], p["pair"])
    return (si["lines"] == list(lines) and si["n"] == {k: v["n"] for k, v in lines.items()}
            and si["source"] == {k: v["source"] for k, v in lines.items()}
            and si["t_weight"] == T_WEIGHT and si["horizons"] == HORIZONS and si["deep"] == DEEP
            and si["base"] == p["base"] and set(p["lines"]) == set(lines)
            and all(p["lines"][k]["source"] == v["source"] for k, v in lines.items()))


def _context(run: Path, table: Callable[[dict], bool]) -> dict:
    check(run.resolve(strict=True) == run.absolute(), "linked work area")
    si = read(run / "start.json")
    check(table(si) and not run.absolute().is_relative_to(Path(si["parent"]["run"])), "start record")
    return si


def sync(*paths: Path) -> None:
    """Put each file's bytes, or a directory's entries, on the disk."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write(path: Path, data: dict) -> None:
    """Write one of the supervisor's records, with its name, to the disk before going on: a host that goes down
    seconds later must not leave an empty request or job record, which the next resume could not read."""
    write_file(path, data)
    sync(path, path.parent)


def prepare(run: Path, ready=lambda: None, table: Callable[[dict], bool] = registered) -> dict:
    """Copy each line's source lineage into its loop (new inodes, never links). Call under the supervisor lock.
    ``table``: whether a start record is the run's registered one."""
    from chess_anti_engine.simple_rl.collect import _make_durable

    run = run.absolute()
    si = _context(run, table)
    for name in (*si["lines"], "prepared.json", "prepared.pending"):
        check(not os.path.lexists(run / name), f"already exists {name}")
    need = sum(si["lineage_bytes"].values())
    check(shutil.disk_usage(run).free > need + 12 * 2**30, "insufficient preparation space")
    trees, carried_all = {}, {}
    for line in si["lines"]:
        p, b = copied(si, line)
        src, items = Path(p["loop"]), copy_items(si, line)
        carried = diagnostics(read(src / f"gen_{b:04d}/collect/manifest.json"))
        ready()
        (run / line).mkdir(mode=0o700)
        for name, digest in items.items():
            if name.endswith("/collect/manifest.json"):
                ready()
            copy_file(src / name, run / line / "loop" / name, digest)
        for rel, digest in carried.items():
            copy_file(src / rel, run / line / "loop" / rel, digest)
        trees[line], carried_all[line] = tree(items), carried
    receipt = record(run)
    receipt["inventory_sha256"] = trees
    receipt["diagnostics"] = carried_all
    _make_durable(run, [run / line for line in si["lines"]])  # the copies before the receipt that vouches for them
    write(run / "prepared.pending", receipt)
    ready()
    (run / "prepared.json").hardlink_to(run / "prepared.pending")
    (run / "prepared.pending").unlink()
    sync(run)
    return receipt


def verify_prepared(run: Path, *, quick: bool = False, table: Callable[[dict], bool] = registered) -> dict:
    """Recheck the forks. Rehash every inherited byte unless quick."""
    run = run.absolute()
    si = _context(run, table)
    prepared = read(run / "prepared.json")
    for line in si["lines"]:
        check(prepared["diagnostics"][line] == diagnostics(
            read(run / line / f"loop/gen_{seam(si, line):04d}/collect/manifest.json")), f"diagnostics roster of {line}")
    check(prepared == {**record(run), "inventory_sha256": prepared["inventory_sha256"],
                       "diagnostics": prepared["diagnostics"]}, "changed identities")
    if quick:
        return prepared
    seen: set[tuple[int, int]] = set()
    for line in si["lines"]:
        p, b = copied(si, line)
        src, items = Path(p["loop"]), copy_items(si, line)
        check(tree(items) == prepared["inventory_sha256"][line], f"parent inventory of {line} changed")
        loop = run / line / "loop"
        expected = {loop / k: v for k, v in items.items()}
        for path, digest in expected.items():
            check(sha(path) == digest, f"changed input {path}")
            theirs, mine = os.stat(src / path.relative_to(loop)), os.stat(path)
            inode = (mine.st_dev, mine.st_ino)
            check((theirs.st_dev, theirs.st_ino) != inode, f"linked to the parent {path}")
            check(inode not in seen, f"linked to another line {path}")
            seen.add(inode)
        for g in range(b + 1):
            for q in files(loop / f"gen_{g:04d}"):
                check(q in expected, f"unexpected inherited file {q}")
    return prepared


def check_carried_diagnostics(run: Path, line: str) -> None:
    """Before generation B+1's collect of ``line``: its copied diagnostics are the ones its boundary's collect
    manifest names. (The collect itself only reuses a file whose digest matches; otherwise it silently rebuilds.)"""
    si = read(run / "start.json")
    loop = run / line / "loop"
    carried = read(run / "prepared.json")["diagnostics"][line]
    for rel, digest in carried.items():
        check(sha(loop / rel) == digest, f"carried diagnostics {line}/{rel}")
    check(carried == diagnostics(read(loop / f"gen_{seam(si, line):04d}/collect/manifest.json")), "diagnostics roster")


# ── One generation ─────────────────────────────────────────────────────────


class VnPhase(VmPhase):
    """VM's generation audit, per line: its VK source line's recipe plus the line's registered levers, proven live."""

    SCHEMA = "VN_PHASE_V1"
    TIED_LINE = None  # this run's line T is not VTP's tied line: no extra parameter, no gate in the receipt
    # Whether the learn step keeps its mid-phase resume files: set False only by the child's --skip-resume-files
    # (scripts/rl_vn_phase.py), which must match the run's start record.
    resume_files: bool = True
    # The line's searches and processes (DEEP's keys) in a run whose own table names them (scripts/vp_checks.py);
    # None: this run's rule, DEEP for line H and PARENT_COLLECT for every other.
    shape: dict | None = None

    # Replaces VmPhase's __init__, which binds the single line V; every attribute it sets is set here.
    def __init__(self, run: Path, line: str, generation: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.start = s = read(run / "start.json")
        self.run, self.line, self.g = run, line, generation
        b = s["base"]
        require(registered(s) and line in s["lines"] and b < generation <= b + s["n"][line],
                "outside registered generation range")
        p = s["parent"]["lines"][line]
        self.source = p["source"]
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
        recipe(c, t, self.lr, self.w_wdl, self.weighting, s["mult"])
        expect(c["inputs"]["train_openings"], sha256=s["train_sha256"], path=s["train_jsonl"])
        inherited_c, inherited = c["config"]["settings"], t["config"]["settings"]
        # The source line must record exactly VK's registered levers (the probe everywhere, the lever on W).
        require(lever_part(inherited) == {**vk_checks.COMMON, **vk_checks.LEVERS[self.source]},
                "the fork boundary does not record VK's registered levers")
        self.collect = {**inherited_c, **added_collect(line)}
        self.train = {**inherited, **added_train(line, self.source)}
        require(lever_part(self.train) == {**vk_checks.COMMON, **levers(line, self.source)}, "line levers")
        self.dataclasses = expected_dataclasses(c["config"]["dataclasses"], line)
        self.dataclasses["opening"]["opening_fen_list_path"] = str(self.d / "collect/starts.txt")
        self.PROCS = self.collect["collect_procs"]
        self.SEARCHES = (self.collect["sims"], self.collect["fast_sims"])
        self.arch = dict(t["config"]["arch"])
        o = t["config"]["realised"]["optimizer"]
        require(close(o["base_lrs"], [LR, LR]) and close(o["param_group_lr"], [LR, LR])
                and close(o["peak_lr"], LR) and close(o["lr_floor"], LR), "parent optimizer record")
        self.optimizer = o
        self.continued = dict(CONTINUED)
        self.old = read(self.prev / "train/manifest.json")
        expect(self.old, generation=generation - 1)
        # The parent's pin and the source line's settings are accepted for the fork boundary only; every later
        # parent is this run's own, at this run's revision, with the line's registered settings.
        fork = generation - 1 == b
        expect(self.old["config"], arch=self.arch, settings=inherited if fork else self.train)
        expect(self.old, git={"sha": s["parent"]["revision"] if fork else s["revision"], "dirty": False})
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in ROLES}
        self.lever: dict = {}
        self.collected: dict = {}

    def before_collect(self) -> None:
        """What a line of a later run makes in its own job before the collect (scripts/run_checks.py). ValueError: it cannot be made."""

    def beside_collect(self) -> contextlib.AbstractContextManager[None]:
        """What a line of a later run does beside its collect and its learn step."""
        return contextlib.nullcontext()

    def collect_check(self) -> dict:
        games = super().collect_check()
        self.collected = collect_live(self.line, read(self.d / "collect/manifest.json"),
                                      read(self.d / "collect/stats.json"), self.shape)
        return games

    def check_train_extra(self, s: dict) -> None:
        super().check_train_extra(s)
        self.lever = lever_live(self.line, self.source, s, (self.g - 1, self.g), self.start["base"])
        if self.line == "T":  # collect_check has run: without its record this raises
            short_value_rows_trained(s, self.g, self.collected[SHORT_RECORD]["rows"],
                                     self.old["summary"] if self.g - 1 > self.start["base"] else None)

    def train_check(self, games: dict) -> dict:
        row = super().train_check(games)
        row["lever"] = {**self.lever, "collect": self.collected}
        return row


def check_generation(run: Path, line: str, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train (the levers included) and receipt."""
    phase = VnPhase(run, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(None), "phase receipt")
    return result


# ── Elapsed job time per line ──────────────────────────────────────────────

LABEL = re.compile(r"^(?P<line>[A-Z])-(?P<g>\d+)$")  # a generation job of any line; the identity collect is "I"
JOB = re.compile(r"^(?P<label>.+)_a\d{2}_\d+$")


def job_label(line: str, generation: int) -> str:
    return f"{line}-{generation}"


def generation_ns(jobs: list[dict], line: str) -> dict[int, int | None]:
    """From an end seal's job trace: generation -> elapsed time of the job that produced ``line``'s sealed
    generation (None when a recovered job's start is unknown). Failed and interrupted attempts and gate refusals
    are not in it."""
    out: dict[int, int | None] = {}
    for r in jobs:
        m = JOB.match(r["name"])
        m = LABEL.match(m["label"]) if m else None
        if m is not None and m["line"] == line and r["code"] != 8 and (r["code"] == 0 or r["recovered"] is not None):
            require(int(m["g"]) not in out, "two sealed jobs for one generation")
            out[int(m["g"])] = r["ns"]
    return out


def elapsed_by_line(jobs: list[dict], lines: list[str]) -> dict[str, dict]:
    """Per line, from an end seal's job trace: ``job_ns``, the elapsed time of the jobs that produced its sealed
    generations (None when a recovered job's start is unknown), their count, and ``lost_ns``, the time of its
    failed and interrupted attempts. Gate refusals do no work and are counted in neither."""
    done: dict[str, list[int | None]] = {line: [] for line in lines}
    lost = dict.fromkeys(lines, 0)
    for r in jobs:
        m = JOB.match(r["name"])
        m = LABEL.match(m["label"]) if m else None
        if m is None or r["code"] == 8:
            continue
        if r["code"] == 0 or r["recovered"] is not None:
            done[m["line"]].append(r["ns"])
        else:
            lost[m["line"]] += r["ns"]
    return {line: {"job_ns": None if None in ns else sum(x for x in ns if x is not None), "generations": len(ns),
                   "lost_ns": lost[line]} for line, ns in done.items()}
