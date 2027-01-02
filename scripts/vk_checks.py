"""VK: four lines forked from one sealed main-line boundary, N generations each, differing in the learn step only.

The parent is a sealed VM-kind run (one line ``V``), named in the permit with its end seal exactly as VM's "later
continuation" permit names it. Its last generation B, with all of its state (raw net and optimizer, EMA, playing
average, replay window, presentation history, opening cursor, dup sketch, openings-seen set), is copied once per
line into this run's own ``<line>/loop`` (new inodes in every line, never links) and continued for N generations.
Nothing is written in the parent. Collection is the parent's in every line. The train settings are the parent's
plus the line's entry in ``LEVERS`` (and ``COMMON`` in every line).

Generation B was built at the parent's revision, with the parent's settings: that pin and those settings are
accepted for the fork boundary only. Every generation this run writes must carry this run's own revision and the
line's registered settings, and its sealed train summary must show that the line's lever acted (``lever_live``).
CPU only.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path

from scripts import vm_checks
from scripts.tied_phase_checks import expect, require
from scripts.tied_prepare import COLLECT, ROLES, TRAIN, check, copy_file, files, read, sha, tree, write
from scripts.vlc_checks import close
from scripts.vm_checks import CONTINUED, LR, VmPhase, diagnostics, inventory, recipe

N = 24
RUN_PREFIX = "VK"
LINES: tuple[str, ...] = ("M", "A", "U", "S")
CONTROL = "M"
PARENT_KIND = "VM"

# ── The learn-step settings of #2043 ───────────────────────────────────────
# Every name this run takes from chess_anti_engine/simple_rl/learn.py (settings fields, summary records, loss
# columns, gradient-probe terms) is in this block and nowhere else in the VK scripts. tests/test_vk.py binds each
# to learn's own tables, so a rename there fails a test instead of silently registering an ignored setting.
#
# The off value of every lever setting (learn.LEVER_OFF_SETTINGS): a field at its off value is left out of the
# manifest, which is why the parent's manifests, sealed before the fields existed, carry none of them.
OFF = {"w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0, "soft_policy_temp": 2.0, "policy_surprise_mix": 0.0,
       "policy_surprise_cap": 0.0, "trunk_grad_probe": False,
       # the short-term value target, added after this run was registered: off in every line
       "w_short_value": 0.0, "short_value_horizon": 8,
       # recorded training passes, added later still
       "cuda_graphs": False,
       # settings of the Muon / Aurora split: no line here uses either optimizer
       "matrix_momentum": None, "aux_optimizer": "adamw", "aurora_wide_polar": False}
# Each line's change against the parent's train settings. M changes nothing; w_moves_left stays 0 everywhere.
# S's weights are not capped (policy_surprise_cap stays at its off value). A cap is registered by adding
# "policy_surprise_cap": <value> to S's entry here and nowhere else: the settings, the child's check and
# lever_live (the recorded cap, and no weight above it) all read this table.
LEVERS: dict[str, dict[str, float]] = {
    "M": {},
    "A": {"w_soft": 1.0, "soft_policy_temp": 4.0},  # the soft policy target alone
    "U": {"w_future": 0.15},  # the future policy target alone (the soft temperature stays at its off value)
    "S": {"policy_surprise_mix": 0.5},
}
# In every line, M included: the observation-only gradient probe (the plan's trunk-gradient share of every term).
# It draws no random number and steps nothing, so the training is bit-identical with it on (#2043's test).
COMMON = {"trunk_grad_probe": True}
# Train-summary records, each present only with its lever on.
AUX_RECORD, SURPRISE_RECORD, PROBE_RECORD = "aux_targets", "policy_surprise", "trunk_grad_probe"
# Auxiliary weight -> its loss column, its head module, its gradient-probe term.
AUX = {"w_soft": ("soft_policy_loss", "policy_soft", "soft_policy"),
       "w_future": ("future_policy_loss", "policy_future", "future_policy"),
       "w_moves_left": ("moves_left_loss", "moves_left", "moves_left"),
       # no line of this run sets it: lever_live then requires its weight 0 and no loss column, head or probe term
       "w_short_value": ("sf_eval_loss", "value_sf_eval", "short_value")}
SOFT_WEIGHT, SOFT_TEMP, SURPRISE_MIX = "w_soft", "soft_policy_temp", "policy_surprise_mix"
FUTURE_WEIGHT = "w_future"
SURPRISE_CAP = "policy_surprise_cap"
# The gradient probe's reading of the per-row policy weight in the tensor batch it handed to the loss: min and
# max, present exactly when the batch carries the weight.
ROW_WEIGHT = "policy_row_weight"
BASE_PROBE_TERMS = ("policy", "wdl")  # the two terms every line trains
# Stored row fields a lever's learn step reads off the window's rows (learn.AUX_TARGET_KEYS, SURPRISE_SOURCE_KEYS;
# the soft target is derived from the main target and needs none), and the flag marking a row that carries them.
STORED = {"w_future": ("future_policy_target", "has_future", "future_legal_mask", "has_future_legal_mask"),
          SURPRISE_MIX: ("has_root_log_prior", "root_log_prior", "root_child_visits")}
STORED_FLAG = {"w_future": "has_future", SURPRISE_MIX: "has_root_log_prior"}


def lever_values(line: str) -> dict:
    """Every lever setting as ``line``'s settings object must hold it: the registered value, or off."""
    require(line in LINES, "line")
    return {**OFF, **COMMON, **LEVERS[line]}


def line_settings(parent: dict, line: str) -> dict:
    """The recorded train settings of every generation of ``line``: the parent's, plus the line's own."""
    require(line in LINES and not set(parent) & set(OFF), "the parent boundary already carries a lever setting")
    return {**parent, **COMMON, **LEVERS[line]}


def _number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _positive(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def lever_live(line: str, s: dict, generations: tuple[int, ...]) -> dict:
    """``levers_live`` for a line of this run: its registered entry in ``LEVERS``."""
    return levers_live(line, LEVERS[line], s, generations)


def levers_live(line: str, levers: dict, s: dict, generations: tuple[int, ...],
                weights: tuple[str, ...] = tuple(AUX)) -> dict:
    """The check itself, for any set of lever settings (a later run's line may carry more than one; ``line`` only
    names it in messages). ``weights``: the keys the summary's realised auxiliary weights must have, every
    auxiliary weight at this revision; a summary sealed at an earlier pin has fewer.

    Prove from one sealed train summary that ``line``'s lever acted, and return what was observed.
    ``generations`` are the collected generations of the phase's window (g-1 and g in this run).

    Raises ValueError (a rejected generation) unless the summary shows, for A (soft target alone) and U (future
    target alone): the auxiliary weights the loss was called with, the line's own target on the rows of both
    window generations (A: at the registered temperature), a positive value of its own loss, its own head's
    parameters moved and its own term reaching the trunk in the gradient probe, and nothing of the other term
    (no loss column, probe term, target rows, loss value or head record); for S: the mix, and in both window generations a weight on every prior-carrying
    policy row with max > min, also over the rows actually presented, and the per-row weight with max > min in
    the tensor batch the probe handed to the loss (the cap as registered: absent, or recorded with no weight
    above it); for M: none of those records, loss columns or probe terms. Every line but S: no per-row weight in
    the probe's batch. Every line: the gradient probe ran, on exactly the terms the line trains."""
    window = {str(g) for g in generations}
    on = [k for k in AUX if levers.get(k, 0.0) != 0.0]
    losses = s["losses"]
    require(set(losses) & {AUX[k][0] for k in AUX} == {AUX[k][0] for k in on}, f"{line}: auxiliary loss columns")
    out: dict = {"losses": dict(losses)}

    probe = s.get(PROBE_RECORD)
    require(isinstance(probe, dict) and {"before", "after"} <= set(probe), f"{line}: no gradient probe record")
    assert isinstance(probe, dict)
    terms = {*BASE_PROBE_TERMS, *(AUX[k][2] for k in on)}
    out["trunk_grad"] = {}
    for when in ("before", "after"):
        seen = probe[when]["terms"]
        require(set(seen) == terms and all(_positive(seen[t]["grad_norm"]) for t in terms),
                f"{line}: gradient probe terms {when} the phase")
        require(all(close(float(seen[AUX[k][2]]["weight"]), float(levers[k])) for k in on),
                f"{line}: gradient probe weights {when} the phase")
        out["trunk_grad"][when] = {t: {"grad_norm": seen[t]["grad_norm"], "share": seen[t]["share"]} for t in seen}
    mix = levers.get(SURPRISE_MIX, 0.0)
    cap = levers.get(SURPRISE_CAP, 0.0)
    if mix:
        out["batch_weight"] = {}
        for when in ("before", "after"):
            b = probe[when].get(ROW_WEIGHT)
            require(isinstance(b, dict) and _number(b.get("min")) and _number(b.get("max")) and b["max"] > b["min"] >= 0
                    and (not cap or b["max"] <= cap * (1 + 1e-6)),
                    f"{line}: the batch handed to the loss {when} the phase carries no varying {ROW_WEIGHT}")
            out["batch_weight"][when] = b
    else:
        require(all(ROW_WEIGHT not in probe[when] for when in ("before", "after")),
                f"{line}: unexpected {ROW_WEIGHT} in the batch handed to the loss")

    if on:
        a = s.get(AUX_RECORD)
        require(isinstance(a, dict), f"{line}: no auxiliary-target record")
        assert isinstance(a, dict)
        realised = a["realised_weights"]
        require(set(realised) == set(weights)
                and all(close(float(realised[k]), float(levers.get(k, 0.0))) for k in weights),
                f"{line}: realised auxiliary weights")
        soft_on, future_on = SOFT_WEIGHT in on, FUTURE_WEIGHT in on
        soft = a["soft_target"]
        if soft_on:
            require(isinstance(soft, dict) and close(float(soft["temperature"]), float(levers[SOFT_TEMP]))
                    and soft["rows"] == soft["main_policy_rows"] > 0, f"{line}: soft target temperature or rows")
        else:
            require(soft is None, f"{line}: unexpected soft target")
        rows = a["rows"]
        require(set(rows) == window, f"{line}: auxiliary target rows of the window")
        for r in rows.values():
            require(("soft_rows" in r) == soft_on and (not soft_on or r["soft_rows"] == r["policy_rows"] > 0)
                    and ("future_rows" in r) == future_on and (not future_on or r["future_rows"] > 0),
                    f"{line}: auxiliary target rows")
        heads = {AUX[k][1] for k in on}
        require(set(a["losses"]) == {AUX[k][0] for k in on} and set(a["head_param_l2_start"]) == heads
                and set(a["head_param_l2_end"]) == heads, f"{line}: auxiliary losses or heads of another term")
        out["head_l2"] = {}
        for k in on:
            column, head, _ = AUX[k]
            require(_positive(a["losses"][column]) and a["losses"][column] == losses[column],
                    f"{line}: {column} is not a positive loss value")
            l2 = [a[f"head_param_l2_{when}"][head]["l2"] for when in ("start", "end")]
            require(all(_positive(v) for v in l2) and l2[0] != l2[1], f"{line}: the {head} head did not move")
            out["head_l2"][head] = l2
        out.update(realised_weights=realised, soft_temperature=soft["temperature"] if soft_on else None, rows=rows)
    else:
        require(AUX_RECORD not in s, f"{line}: unexpected auxiliary-target record")

    if mix:
        p = s.get(SURPRISE_RECORD)
        require(isinstance(p, dict), f"{line}: no policy-surprise record")
        assert isinstance(p, dict)
        gens, presented = p["generations"], p["presented"]
        require(close(float(p["mix"]), float(mix)) and set(gens) == window, f"{line}: surprise mix or generations")
        require(close(float(p["cap"]), float(cap)) if cap else "cap" not in p, f"{line}: surprise weight cap")
        for g in sorted(window):
            w = gens[g]["weight"]
            hot = gens[g].get("one_hot")
            require(_number(gens[g].get("weight_max")) and gens[g]["weight_max"] >= w["max"]
                    and (not cap or gens[g]["weight_max"] <= cap * (1 + 1e-6))
                    and isinstance(hot, dict) and isinstance(hot.get("rows"), int) and "weight_max" in hot,
                    f"{line}: surprise weight maximum or one-hot record of generation {g}")
            require(gens[g]["weighted_rows"] > 0 and gens[g]["all_one"] is False and _number(w["min"])
                    and _number(w["max"]) and w["max"] > w["min"] >= 0 and abs(w["mean"] - 1.0) <= 1e-3,
                    f"{line}: surprise weights of generation {g} are inert")
        require(isinstance(presented, dict) and set(presented) == window
                and all(r["policy_rows"] > 0 and _positive(r["weight_mean_policy_rows"]) for r in presented.values()),
                f"{line}: surprise weights were not presented")
        out.update(mix=p["mix"], weights={g: gens[g]["weight"] for g in sorted(window)},
                   weight_max={g: gens[g]["weight_max"] for g in sorted(window)},
                   one_hot={g: {"rows": gens[g]["one_hot"]["rows"], "weight_max": gens[g]["one_hot"]["weight_max"]}
                            for g in sorted(window)},
                   mean_kl={g: gens[g]["mean_kl"] for g in sorted(window)}, presented=presented)
    else:
        require(SURPRISE_RECORD not in s, f"{line}: unexpected policy-surprise record")
    return out


# ── The parent ─────────────────────────────────────────────────────────────


def parent_boundary(p: dict) -> dict:
    """Authenticate the permitted parent (a sealed VM-kind run, line V) and return its final boundary. Reads only."""
    check(set(p) == vm_checks.PARENT_FIELDS, "parent fields")
    check(re.fullmatch(PARENT_KIND + r"-\d{8}", Path(str(p["run"])).name) is not None,
          "the parent must be a sealed VM-kind run")
    out = vm_checks.parent_boundary(p)
    check(out["kind"] == PARENT_KIND and out["line"] == vm_checks.LINE, "the parent must be line V of a VM-kind run")
    gen = Path(out["loop"]) / f"gen_{out['base']:04d}"
    line_settings(read(gen / "train/manifest.json")["config"]["settings"], CONTROL)  # refuses a lever-on parent
    return out


def settings_round_trip(c: dict, t: dict) -> None:
    """At the claim: this revision's settings classes record the parent's settings unchanged (VM's check), and
    every line's settings (the parent's plus its lever) validate, record themselves unchanged and hold exactly
    the registered lever values. A lever name this revision does not know refuses the claim here."""
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import learn

    vm_checks.settings_round_trip(c, t)
    check(dict(learn.LEVER_OFF_SETTINGS) == OFF, "the lever settings differ from this revision's")
    for line in LINES:
        want = line_settings(t["config"]["settings"], line)
        built = learn.TrainSettings(**want)
        built.validate()
        check(learn.recorded_settings(built) == want
              and {k: asdict(built)[k] for k in OFF} == lever_values(line), f"settings of line {line} do not round-trip")


def stored_fields(shard: Path) -> dict[str, int | None]:
    """The array names one shard stores (declarations only), with the number of set rows for the flags in
    ``STORED_FLAG``. A field the collect did not write is absent here, as it is for the learn step."""
    import numpy as np

    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _meta):
        flags = set(STORED_FLAG.values())
        return {k: int(np.count_nonzero(np.asarray(arrays[k]))) if k in flags else None for k in arrays}


def checkpoint_names(path: Path) -> set[str]:
    """Every string constant in a zip checkpoint's pickle stream (parameter names among them), read without
    torch and without unpickling anything."""
    import pickletools
    import zipfile

    check(zipfile.is_zipfile(path), f"not a zip checkpoint {path}")
    with zipfile.ZipFile(path) as z:
        members = [n for n in z.namelist() if n.rsplit("/", 1)[-1] == "data.pkl"]
        check(len(members) == 1, f"no single pickle stream in {path}")
        data = z.read(members[0])
    return {arg for _op, arg, _pos in pickletools.genops(data) if isinstance(arg, str)}


def parent_feeds_levers(loop: Path, b: int) -> dict:
    """At the claim, before the permit is used: the parent's boundary can feed every registered lever. One shard
    of generation B stores the fields the levers' targets are read from, with at least one row flagged, and the
    boundary's raw checkpoint has a parameter under every auxiliary head an arm trains. Without this the first
    arm's learn step raises about 25 GPU minutes in, with the run directory spent. Reads only."""
    gen = loop / f"gen_{b:04d}"
    shards = sorted((gen / "collect" / COLLECT["shards"]).glob("shard_*.zarr"))
    check(bool(shards), f"no shards in the parent's generation {b}")
    fields = stored_fields(shards[0])
    used = {k for lever in LEVERS.values() for k, v in lever.items() if v}
    for k in sorted(used & set(STORED)):
        missing = [name for name in STORED[k] if name not in fields]
        check(not missing, f"the parent's generation {b} rows store no {missing}: {k} would have nothing to read")
        check((fields[STORED_FLAG[k]] or 0) > 0, f"no row of the parent's {shards[0].name} carries {STORED_FLAG[k]}")
    names = checkpoint_names(gen / "train" / ROLES["model"])
    heads = sorted({AUX[k][1] for k in used & set(AUX)})
    for head in heads:
        check(any(re.search(rf"(^|\.){head}\.", name) for name in names),
              f"the parent's checkpoint has no {head} head")
    optimizer = read(gen / "train/manifest.json")["config"]["realised"]["optimizer"]
    return {"shard": shards[0].name, "flagged_rows": {v: fields[v] for v in sorted(STORED_FLAG.values())},
            "heads": heads, "grad_clip": optimizer.get("grad_clip")}


def lineage_bytes(src: Path, b: int) -> int:
    """Bytes of one copy of the parent's retained lineage: ``inventory``'s selection, by file size alone (nothing
    is hashed here; ``prepare`` hashes every copied byte). The claim's disk requirement is computed from it."""
    paths = [src / name for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json")]
    for g in range(1, b):
        gen = src / f"gen_{g:04d}"
        paths += [gen / "collect/manifest.json", gen / "collect/stats.json", gen / "collect" / COLLECT["games"],
                  gen / "collect" / COLLECT["starts"], gen / "train/manifest.json", gen / "train/metrics.json",
                  gen / "train" / TRAIN["presented"]]
        paths += sorted((gen / "collect" / COLLECT["shards"]).glob("shard_*.meta.npz"))
    last = src / f"gen_{b:04d}"
    paths += [q for q in files(last) if q != last / "phase.json"]
    paths += [src / rel for rel in diagnostics(read(last / "collect/manifest.json"))]
    return sum(q.stat().st_size for q in paths)


# ── Preparation: one private copy of the parent's retained lineage per line ─


def record(run: Path) -> dict:
    si = read(run / "start.json")
    p, b = si["parent"], si["base"]
    out: dict = {"base": b, "parent_end": p["end_sha256"], "start": sha(run / "start.json"), "lines": {}}
    for line in LINES:
        gen = run / line / "loop" / f"gen_{b:04d}"
        o = read(gen / "train/manifest.json")["outputs"]
        row = {"raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
               "carry": o["weight_average_state"]["sha256"],
               "train_manifest": sha(gen / "train/manifest.json"),
               "collect_manifest": sha(gen / "collect/manifest.json")}
        check(all(row[k] == p[k] for k in row), f"fork boundary of {line} differs from the parent")
        out["lines"][line] = row
    return out


def _context(run: Path) -> tuple[dict, Path]:
    check(run.resolve(strict=True) == run.absolute(), "linked work area")
    si = read(run / "start.json")
    src = Path(si["parent"]["loop"])
    check(si["N"] == N and si["lines"] == list(LINES) and si["levers"] == LEVERS and si["common"] == COMMON
          and not run.absolute().is_relative_to(Path(si["parent"]["run"])), "start record")
    return si, src


def prepare(run: Path, ready=lambda: None) -> dict:
    """Copy the parent's retained lineage into every line's loop (new inodes, never links). Call under the
    supervisor lock."""
    run = run.absolute()
    si, src = _context(run)
    for name in (*LINES, "prepared.json", "prepared.pending"):
        check(not os.path.lexists(run / name), f"already exists {name}")
    items = inventory(src, si["base"])
    size = sum((src / k).stat().st_size for k in items)
    check(shutil.disk_usage(run).free > len(LINES) * size + 12 * 2**30, "insufficient preparation space")
    carried = diagnostics(read(src / f"gen_{si['base']:04d}/collect/manifest.json"))
    for line in LINES:
        ready()
        (run / line).mkdir(mode=0o700)
        for name, digest in items.items():
            if name.endswith("/collect/manifest.json"):
                ready()
            copy_file(src / name, run / line / "loop" / name, digest)
        for rel, digest in carried.items():
            copy_file(src / rel, run / line / "loop" / rel, digest)
    receipt = record(run)
    receipt["inventory_sha256"] = tree(items)
    receipt["diagnostics"] = carried
    write(run / "prepared.pending", receipt)
    ready()
    (run / "prepared.json").hardlink_to(run / "prepared.pending")
    (run / "prepared.pending").unlink()
    return receipt


def verify_prepared(run: Path, *, quick: bool = False) -> dict:
    """Recheck the four forks. Rehash every inherited byte unless quick."""
    run = run.absolute()
    si, src = _context(run)
    prepared = read(run / "prepared.json")
    b = si["base"]
    for line in LINES:
        check(prepared["diagnostics"] == diagnostics(read(run / line / f"loop/gen_{b:04d}/collect/manifest.json")),
              f"diagnostics roster of {line}")
    check(prepared == {**record(run), "inventory_sha256": prepared["inventory_sha256"],
                       "diagnostics": prepared["diagnostics"]}, "changed identities")
    if quick:
        return prepared
    items = inventory(src, b)
    check(tree(items) == prepared["inventory_sha256"], "parent inventory changed")
    seen: set[tuple[int, int]] = set()
    for line in LINES:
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
    """Before generation B+1's collect of ``line``: its copied diagnostics are the ones the boundary's collect
    manifest names. (The collect itself only reuses a file whose digest matches; otherwise it silently rebuilds.)"""
    si = read(run / "start.json")
    loop = run / line / "loop"
    carried = read(run / "prepared.json")["diagnostics"]
    for rel, digest in carried.items():
        check(sha(loop / rel) == digest, f"carried diagnostics {line}/{rel}")
    check(carried == diagnostics(read(loop / f"gen_{si['base']:04d}/collect/manifest.json")), "diagnostics roster")


# ── One generation ─────────────────────────────────────────────────────────


class VkPhase(VmPhase):
    """VM's generation audit, per line: the parent's recipe plus the line's registered lever, proven live."""

    SCHEMA = "VK_PHASE_V1"

    # Replaces VmPhase's __init__, which binds the single line V; every attribute it sets is set here.
    def __init__(self, run: Path, line: str, generation: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.start = s = read(run / "start.json")
        self.run, self.line, self.g = run, line, generation
        b = s["base"]
        require(line in LINES and s["lines"] == list(LINES) and s["N"] == N and b < generation <= b + N,
                "outside registered generation range")
        require(s["levers"] == LEVERS and s["common"] == COMMON, "unregistered levers")
        p = s["parent"]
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
        self.collect = c["config"]["settings"]
        inherited = t["config"]["settings"]
        self.train = line_settings(inherited, line)
        self.dataclasses = c["config"]["dataclasses"]
        self.dataclasses["opening"]["opening_fen_list_path"] = str(self.d / "collect/starts.txt")
        self.arch = dict(t["config"]["arch"])
        o = t["config"]["realised"]["optimizer"]
        require(close(o["base_lrs"], [LR, LR]) and close(o["param_group_lr"], [LR, LR])
                and close(o["peak_lr"], LR) and close(o["lr_floor"], LR), "parent optimizer record")
        self.optimizer = o
        self.continued = dict(CONTINUED)
        self.old = read(self.prev / "train/manifest.json")
        expect(self.old, generation=generation - 1)
        # The parent's pin and the parent's lever-free settings are accepted for the fork boundary only; every
        # later parent is this run's own, at this run's revision, with the line's registered settings.
        fork = generation - 1 == b
        expect(self.old["config"], arch=self.arch, settings=inherited if fork else self.train)
        expect(self.old, git={"sha": p["revision"] if fork else s["revision"], "dirty": False})
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in ROLES}
        self.lever: dict = {}

    def check_train_extra(self, s: dict) -> None:
        super().check_train_extra(s)
        self.lever = lever_live(self.line, s, (self.g - 1, self.g))

    def train_check(self, games: dict) -> dict:
        row = super().train_check(games)
        row["lever"] = self.lever
        return row


def check_generation(run: Path, line: str, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train (the lever included) and receipt."""
    phase = VkPhase(run, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(None), "phase receipt")
    return result


# ── Elapsed job time per line ──────────────────────────────────────────────

LABEL = re.compile(r"^(?P<line>" + "|".join(LINES) + r")-(?P<g>\d+)$")
JOB = re.compile(r"^(?P<label>.+)_a\d{2}_\d+$")


def job_label(line: str, generation: int) -> str:
    return f"{line}-{generation}"


def elapsed_by_line(jobs: list[dict]) -> dict[str, dict]:
    """Per line, from an end seal's job trace: ``job_ns``, the elapsed time of the jobs that produced its sealed
    generations (None when a recovered job's start is unknown), their count, and ``lost_ns``, the time of its
    failed and interrupted attempts. Gate refusals do no work and are counted in neither."""
    done: dict[str, list[int | None]] = {line: [] for line in LINES}
    lost = dict.fromkeys(LINES, 0)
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
