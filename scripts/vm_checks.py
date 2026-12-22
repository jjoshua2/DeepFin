"""VM: the scratch main line continued from a sealed parent boundary, one line, N generations. CPU only.

The parent is a sealed supervised run, named in the permit with its end seal and the line to continue:
a VLW run (``VLW-<date>``, line M or W, with the head-to-head decision file that picked that line) or an
earlier VM run (``VM-<date>``, line V, no decision). The parent's last generation B of that line, with
all of its state (raw net and optimizer, EMA, playing average, replay window, presentation history,
opening cursor, dup sketch), is copied into this run's own ``V/loop`` and continued for N generations
with the parent's recorded settings unchanged. Nothing is written in the parent.

Generation B was built at the parent's revision: that pin is accepted for generation B only. Every
generation this run writes must carry this run's own revision.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path

from scripts.tied_phase_checks import expect, require
from scripts.tied_prepare import COLLECT, ROLES, START_LINES, STARTS_FOLDER, STARTS_USED, TRAIN, check, copy_file, files, read, sha, tree, write
from scripts.vlc_checks import VlcPhase, close

N = 96
RUN_PREFIX = "VM"
LINE = "V"
# The registered recipe every parent must carry (and VM keeps): lr flat at 2.5e-4, value-head multiplier 0.5,
# sqrt value game weighting, heads-only collect, EMA 0.996, two-generation replay, 3,840 games.
LR = 0.00025
MULT = 0.5
WEIGHTING = "sqrt"
GAMES = 3840
# A VLW parent's line -> its value-loss weight (the VLW record). A VM parent records its own.
VLW_W_WDL = {"M": 0.25, "W": 0.1}
# VLW's deciding arenas used VGM's eval.pgn (the VLW record); the decision is recounted from its cells.
VLW_OPENINGS_SHA = "067675c264fb6b88251a2afdcdb298a720646a19b26aa1a90e7ca779eaf2a4de"
# ``unread_continue_m``: null, or the operator's reason string for continuing M after an UNREAD decision that
# followed its one real rerun (the VLW rule lets M continue then). Only with a VLW parent and line M.
# The stored decision's floats may differ from the recount's by this much, relative (see same_decision): the
# interpreters differ by about 1e-15; any change in a game result moves a standard error by far more.
DECISION_FLOAT_REL = 1e-9
PARENT_FIELDS = {"run", "end_sha256", "line", "decision", "unread_continue_m"}
CONTINUED = {"reapplied": False, "differed": {}, "group_differed": []}


def parent_kind(run: Path) -> str:
    m = re.fullmatch(r"(VLW|VM)-\d{8}", run.name)
    check(m is not None, "parent run name")
    assert m is not None
    return m[1]


def same_decision(recount: object, stored: object) -> bool:
    """Whether a recounted decision is the stored one, whichever interpreter wrote the file.

    The standard errors are sums of floats, and the built-in ``sum`` adds floats differently from Python 3.12 on
    (compensated summation), so a file written under 3.10 differs from a 3.13 recount in the last digit of some
    floats and in nothing else. Only that is tolerated: two finite floats may differ by ``DECISION_FLOAT_REL``
    relative. Everything else must be identical: the keys of every object, the length of every list, and every
    other leaf with its exact type (winner, status, counts, strings, booleans, null). Types are never mixed:
    ``True`` is not ``1`` and ``1`` is not ``1.0``, because JSON keeps them apart and a count that became a
    float is a real difference. NaN equals nothing.
    """
    if type(recount) is not type(stored):
        return False
    if isinstance(recount, dict):
        assert isinstance(stored, dict)
        return set(recount) == set(stored) and all(same_decision(v, stored[k]) for k, v in recount.items())
    if isinstance(recount, list):
        assert isinstance(stored, list)
        return len(recount) == len(stored) and all(same_decision(u, v) for u, v in zip(recount, stored))
    if isinstance(recount, float):
        assert isinstance(stored, float)
        if math.isfinite(recount) and math.isfinite(stored):
            return math.isclose(recount, stored, rel_tol=DECISION_FLOAT_REL, abs_tol=0.0)
    return recount == stored


def decision_winner(parent_run: Path, decision: Path) -> str | None:
    """The VLW head-to-head winner (None when UNREAD), recounted from the decision's own arena cells against the
    parent run."""
    from scripts import vlw_h2h

    d = read(decision)
    # The recount goes through the same JSON round trip as the stored file, so both sides hold JSON types only.
    recount = json.loads(json.dumps(vlw_h2h.read_all(decision.parent, parent_run, VLW_OPENINGS_SHA)))
    check(same_decision(recount, d), "decision does not recount")
    return d["decision"]["winner"]


def permitted_line(winner: str | None, line: str, unread_continue_m: object) -> bool:
    """A decided winner must be the permitted line, with no override. An UNREAD decision (winner null) permits
    only M, and only with an explicit, non-empty override reason."""
    if winner is None:
        return line == "M" and isinstance(unread_continue_m, str) and bool(unread_continue_m.strip())
    return winner == line and unread_continue_m is None


def recipe(c: dict, t: dict, lr: float, w_wdl: float, weighting: str, mult: float) -> None:
    """The registered settings, as the parent's sealed generation-B manifests record them."""
    s, arch, cs = t["config"]["settings"], t["config"]["arch"], c["config"]["settings"]
    check(
        arch["_schema_version"] == 20
        and arch["num_layers"] == 8
        and arch["embed_dim"] == 256
        and not any(k.startswith("loop_") for k in arch)
        and c["config"]["arch"] == arch
        and close(s["lr"], LR) and close(lr, LR)
        and close(s["value_head_lr_mult"], MULT) and close(mult, MULT)
        and s["value_game_weighting"] == weighting == WEIGHTING
        and close(s["w_wdl"], w_wdl)
        and s["presentations"] == 2
        and s["weight_average_decay"] == 0.996
        and s["lr_schedule"] == "flat"
        and s["optimizer_state"] == "continue"
        and s["reapply_optimizer_hparams"] is True
        and cs["search_heads_only"] is True
        and cs["games"] == GAMES,
        "parent recipe",
    )


def parent_boundary(p: dict) -> dict:
    """Authenticate the permitted parent and return its generation-B boundary. Reads only."""
    check(set(p) == PARENT_FIELDS, "parent fields")
    run = Path(p["run"])
    check(run.is_absolute() and run.resolve(strict=True) == run, "parent run path")
    kind = parent_kind(run)
    check(sha(run / "end.json") == p["end_sha256"], "parent end seal")
    check(not os.path.lexists(run / "stopped.json"), "stopped parent")
    end, pst = read(run / "end.json"), read(run / "start.json")
    check(end["start"] == sha(run / "start.json"), "parent start seal")
    line = p["line"]
    if kind == "VLW":
        check(line in VLW_W_WDL, "parent line")
        dec = p["decision"]
        check(isinstance(dec, dict) and set(dec) == {"file", "sha256"}, "decision fields")
        decision = Path(str(dec["file"]))
        check(decision.is_absolute() and sha(decision) == dec["sha256"], "decision digest")
        check(permitted_line(decision_winner(run, decision), line, p["unread_continue_m"]),
              "the decision's winner is not the permitted line")
    else:
        check(line == LINE and p["decision"] is None and p["unread_continue_m"] is None,
              "a VM parent has one line, no decision and no override")
    check(line not in end["stopped"], "parent line stopped")
    rows = end["generations"][line]
    b0, n = pst["base"], pst["N"]
    check([r["generation"] for r in rows] == list(range(b0 + 1, b0 + n + 1)), "parent generation roster")
    b = b0 + n
    loop = run / line / "loop"
    gen = loop / f"gen_{b:04d}"
    phase = read(gen / "phase.json")
    check(sha(gen / "phase.json") == rows[-1]["seal"]
          and phase["line"] == line and phase["generation"] == b and phase["start_sha"] == end["start"]
          and phase["collect_sha"] == sha(gen / "collect/manifest.json")
          and phase["train_sha"] == sha(gen / "train/manifest.json"), "parent boundary seal")
    c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
    pin = {"sha": pst["revision"], "dirty": False}
    check(c["git"] == t["git"] == pin and c["generation"] == t["generation"] == b, "parent producer")
    w_wdl = VLW_W_WDL[line] if kind == "VLW" else pst["w_wdl"][line]
    recipe(c, t, pst["lr"][line], w_wdl, pst["weighting"], pst["mult"])
    o = t["outputs"]
    for key, file in ROLES.items():
        check(o[key] == {"path": str(gen / "train" / file), "sha256": sha(gen / "train" / file)}, f"parent {key}")
    opening = c["inputs"]["train_openings"]
    return {
        "kind": kind, "run": str(run), "end_sha256": p["end_sha256"], "line": line, "decision": p["decision"],
        "unread_continue_m": p["unread_continue_m"],
        "base": b, "revision": pst["revision"], "loop": str(loop), "seal": rows[-1]["seal"],
        "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
        "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
        "carry": o["weight_average_state"]["sha256"], "w_wdl": w_wdl,
        "train_jsonl": opening["path"], "train_sha256": opening["sha256"], "syzygy": c["config"]["settings"]["syzygy"],
    }


def settings_round_trip(c: dict, t: dict) -> None:
    """At the claim: this revision's settings classes record the parent's settings unchanged. A field added since
    the parent's pin would otherwise reject the first generation (terminal) instead of refusing the claim."""
    from chess_anti_engine.simple_rl import collect, learn

    cs, ts = c["config"]["settings"], t["config"]["settings"]
    check(collect.CollectSettings(**cs).recorded_settings() == cs, "collect settings changed since the parent pin")
    check(learn.recorded_settings(learn.TrainSettings(**ts)) == ts, "train settings changed since the parent pin")


# ── Preparation: copy the parent's retained lineage ────────────────────────


def inventory(src: Path, b: int) -> dict[str, str]:
    """The retained files the continuation needs, read from the parent's line loop (tied_prepare.inventory's
    rule, plus the boundary's own seal and diagnostics). Every file is hashed and bound to its manifest."""
    items: dict[str, str] = {}

    def add(path: Path) -> str:
        items[str(path.relative_to(src))] = sha(path)
        return items[str(path.relative_to(src))]

    for name in ("probe.npz", "run_config.json", "gen_0000/manifest.json"):
        add(src / name)
    for g in range(1, b + 1):
        gen = src / f"gen_{g:04d}"
        for stage, fields in (("collect", COLLECT), ("train", TRAIN)):
            root = gen / stage
            manifest = root / "manifest.json"
            add(manifest)
            m = read(manifest)
            out = m["outputs"]
            check(m["generation"] == g and m["stage"] == stage and m["git"]["dirty"] is False,
                  f"incorrect stage {manifest}")
            add(root / ("stats.json" if stage == "collect" else "metrics.json"))
            if stage == "collect" or g == b:  # a collect with carried games also seals the games it left (#2064)
                more = {"carried_games", *([START_LINES] if START_LINES in m else [])} if stage == "collect" else set()
                check(set(out) - more == set(fields), f"unexpected outputs {manifest}")
            if stage == "collect" and START_LINES in m:  # the rows of its start list: no later list repeats them
                check(add(root / STARTS_USED) == out[START_LINES]["sha256"], f"seal differs {root / STARTS_USED}")
            if stage == "collect" and g == b and "carried_games" in out:  # the next collect plays them on
                kept = root / "carried"
                check(tree({str(q.relative_to(kept)): add(q) for q in files(kept)}) == out["carried_games"]["sha256"],
                      f"seal differs {kept}")
            for key, file in fields.items():
                if g < b and stage == "train" and key != "presented":
                    continue
                path = root / file
                if key == "shards":
                    meta = sorted(path.glob("shard_*.meta.npz"))
                    check(bool(meta), f"no metadata {path}")
                    if g < b:
                        for q in meta:
                            add(q)
                        continue
                    digest = tree({str(q.relative_to(path)): add(q) for q in files(path)})
                else:
                    digest = add(path)
                check(digest == out[key]["sha256"], f"seal differs {path}")
    last = src / f"gen_{b:04d}"
    add(last / "train/snapshots/step_125/snapshot.json")
    found = {str(q.relative_to(src)) for q in files(last)}
    left = {f"{last.name}/phase.json", *(p for p in found if p.startswith(f"{last.name}/{STARTS_FOLDER}/"))}  # read by the parent's audit
    check(found - {p for p in items if p.startswith(last.name + "/")} == left, "extra parent files")
    return items


def diagnostics(collect_manifest: dict) -> dict[str, str]:
    """The boundary's dup sketch and openings-seen set, ``<dir>/<file>`` -> digest, as its collect manifest binds
    them. They are not in the rehashed inventory: the collect two generations later prunes them by design
    (dup_sketch.prune and the openings_seen unlink keep only generation g-1 onward)."""
    out = {}
    for name, ref in collect_manifest.get("diagnostics_files", {}).items():
        path = Path(ref["path"])
        check(path.parent.name == name, f"diagnostics {name}")
        out[f"{name}/{path.name}"] = ref["sha256"]
    return out


def check_carried_diagnostics(run: Path) -> None:
    """Before generation B+1's collect: the copied diagnostics are the ones the boundary's collect manifest names.
    (The collect itself only reuses a file whose digest matches; otherwise it silently rebuilds.)"""
    si = read(run / "start.json")
    loop = run / LINE / "loop"
    carried = read(run / "prepared.json")["diagnostics"]
    for rel, digest in carried.items():
        check(sha(loop / rel) == digest, f"carried diagnostics {rel}")
    check(carried == diagnostics(read(loop / f"gen_{si['base']:04d}/collect/manifest.json")), "diagnostics roster")


def record(run: Path) -> dict:
    si = read(run / "start.json")
    p, b = si["parent"], si["base"]
    gen = run / LINE / "loop" / f"gen_{b:04d}"
    o = read(gen / "train/manifest.json")["outputs"]
    out = {"base": b, "parent_end": p["end_sha256"], "start": sha(run / "start.json"),
           "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
           "carry": o["weight_average_state"]["sha256"],
           "train_manifest": sha(gen / "train/manifest.json"), "collect_manifest": sha(gen / "collect/manifest.json")}
    check(all(out[k] == p[k] for k in ("raw", "average", "carry", "train_manifest", "collect_manifest")),
          "fork boundary differs from the parent")
    return out


def _context(run: Path) -> tuple[dict, Path]:
    check(run.resolve(strict=True) == run.absolute(), "linked work area")
    si = read(run / "start.json")
    src = Path(si["parent"]["loop"])
    check(si["N"] == N and si["line"] == LINE and not run.absolute().is_relative_to(Path(si["parent"]["run"])),
          "start record")
    return si, src


def prepare(run: Path, ready=lambda: None) -> dict:
    """Copy the parent's retained lineage into V/loop (new inodes, never links). Call under the supervisor lock."""
    run = run.absolute()
    si, src = _context(run)
    for name in (LINE, "prepared.json", "prepared.pending"):
        check(not os.path.lexists(run / name), f"already exists {name}")
    items = inventory(src, si["base"])
    size = sum((src / k).stat().st_size for k in items)
    check(shutil.disk_usage(run).free > size + 12 * 2**30, "insufficient preparation space")
    ready()
    (run / LINE).mkdir(mode=0o700)
    for name, digest in items.items():
        if name.endswith("/collect/manifest.json"):
            ready()
        copy_file(src / name, run / LINE / "loop" / name, digest)
    carried = diagnostics(read(src / f"gen_{si['base']:04d}/collect/manifest.json"))
    for rel, digest in carried.items():
        copy_file(src / rel, run / LINE / "loop" / rel, digest)
    receipt = record(run)
    receipt["inventory_sha256"] = tree(items)
    receipt["diagnostics"] = carried
    write(run / "prepared.pending", receipt)
    ready()
    (run / "prepared.json").hardlink_to(run / "prepared.pending")
    (run / "prepared.pending").unlink()
    return receipt


def verify_prepared(run: Path, *, quick: bool = False) -> dict:
    """Recheck the fork. Rehash every inherited byte unless quick."""
    run = run.absolute()
    si, src = _context(run)
    prepared = read(run / "prepared.json")
    loop = run / LINE / "loop"
    check(prepared == {**record(run), "inventory_sha256": prepared["inventory_sha256"],
                       "diagnostics": diagnostics(read(loop / f"gen_{si['base']:04d}/collect/manifest.json"))},
          "changed identities")
    if quick:
        return prepared
    items = inventory(src, si["base"])
    check(tree(items) == prepared["inventory_sha256"], "parent inventory changed")
    expected = {loop / k: v for k, v in items.items()}
    for path, digest in expected.items():
        check(sha(path) == digest, f"changed input {path}")
        theirs, mine = os.stat(src / path.relative_to(loop)), os.stat(path)
        check((theirs.st_dev, theirs.st_ino) != (mine.st_dev, mine.st_ino), f"linked to the parent {path}")
    for g in range(si["base"] + 1):
        for q in files(loop / f"gen_{g:04d}"):
            check(q in expected, f"unexpected inherited file {q}")
    return prepared


# ── One generation ─────────────────────────────────────────────────────────


class VmPhase(VlcPhase):
    """VTP's generation audit with the parent's recipe, adopted unchanged at the fork."""

    SCHEMA = "VM_PHASE_V1"

    # Replaces VlcPhase's __init__, which binds Q247; every attribute it sets is set here.
    def __init__(self, run: Path, line: str, generation: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.start = s = read(run / "start.json")
        self.run, self.line, self.g = run, line, generation
        b = s["base"]
        require(line == LINE == s["line"] and s["N"] == N and b < generation <= b + N,
                "outside registered generation range")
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
        self.train = t["config"]["settings"]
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
        expect(self.old["config"], arch=self.arch, settings=self.train)
        # The parent's pin is accepted for the fork boundary only; every later parent is this run's own.
        pin = p["revision"] if generation - 1 == b else s["revision"]
        expect(self.old, git={"sha": pin, "dirty": False})
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in ROLES}


def check_generation(run: Path, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train and receipt."""
    phase = VmPhase(run, LINE, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(None), "phase receipt")
    return result
