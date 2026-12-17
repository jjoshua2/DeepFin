"""VLW forks of Q247 and the audit of one sealed generation. CPU only, no GPU child.

The line set, N and the run-name prefix below drive the supervisor, the cells and the calibration.
Two lines continue Q247 (run_VLRQ generation 247) in a private copy: M (w_wdl 0.25) and W (w_wdl 0.1),
both at lr 2.5e-4 with value-head multiplier 0.5, sqrt value game weighting and the heads-only collect
forward. Everything else is Q247's sealed recipe. The checks reuse VTP's Phase
(scripts/tied_phase_checks.py) with these expected values. (Same scripts as VLC, 2026-12-17; VLC's
L line was dropped by the owner.)
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from scripts.head_timing_collect import ACTOR_SHA, COLLECT_SHA, TRAIN_SHA
from scripts.tied_phase_checks import Phase, expect, require
from scripts.tied_prepare import (
    PARENT_PIN,
    ROLES,
    check,
    copy_file,
    files,
    inventory,
    read,
    regular,
    sha,
    tree,
    write,
)

BASE = 247
SOURCE = "run_VLRQ"
N = 8
RUN_PREFIX = "VLW"
LINES = ("M", "W")
LR = {"M": 0.00025, "W": 0.00025}
W_WDL = {"M": 0.25, "W": 0.1}
Q_LR = 0.00025
Q_W_WDL = 0.25
MULT = 0.5
# VGM read ADOPT and the owner adopted sqrt (#2029): the permit must name it, with VGM's evidence file.
WEIGHTINGS = ("sqrt",)
REL = 1e-9  # set_peak_lr rescales by a ratio; an ignored lr differs by 2.5x
# A generation child whose own collect or train check rejects its output writes INVALID in the generation
# directory and exits EXIT_INVALID: a terminal validity stop, never a resumable failure.
EXIT_INVALID = 12
INVALID = "invalid.json"


def close(a: object, b: object) -> bool:
    """Equal, with floats to 1e-9 relative. bool and int never compare equal to float."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=REL, abs_tol=0.0)
    return type(a) is type(b) and a == b


def near(actual: dict, **values: object) -> None:
    for key, value in values.items():
        require(key in actual and close(actual[key], value), f"unexpected {key}")


def source_loop(bank: Path) -> Path:
    return bank / SOURCE / "loop"


def q247(bank: Path) -> tuple[dict, dict]:
    """Q247's sealed collect and train manifests, bound by digest."""
    gen = source_loop(bank) / f"gen_{BASE:04d}"
    require(
        sha(gen / "collect/manifest.json") == COLLECT_SHA
        and sha(gen / "train/manifest.json") == TRAIN_SHA
        and sha(gen / "train/model_avg.pt") == ACTOR_SHA,
        "Q247 seal",
    )
    c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
    cfg = t["config"]
    arch, s = cfg["arch"], cfg["settings"]
    require(
        arch["_schema_version"] == 20
        and arch["num_layers"] == 8
        and arch["embed_dim"] == 256
        and not any(k.startswith("loop_") for k in arch)
        and s["lr"] == Q_LR
        and s["value_head_lr_mult"] == 0.25
        and s["w_wdl"] == Q_W_WDL
        and "value_game_weighting" not in s
        and "search_heads_only" not in c["config"]["settings"]
        and s["presentations"] == 2
        and s["weight_average_decay"] == 0.996
        and s["reapply_optimizer_hparams"] is True
        and s["optimizer_state"] == "continue"
        and s["lr_schedule"] == "flat"
        and c["git"] == t["git"] == {"sha": PARENT_PIN, "dirty": False},
        "unexpected Q247 recipe",
    )
    return c, t


def train_settings(t: dict, line: str, weighting: str) -> dict:
    """The recorded train settings of every VLC generation of ``line``."""
    require(line in LINES and weighting in WEIGHTINGS, "line or weighting")
    return {**t["config"]["settings"], "lr": LR[line], "value_head_lr_mult": MULT, "w_wdl": W_WDL[line],
            "value_game_weighting": weighting}


def collect_settings(c: dict) -> dict:
    return dict(c["config"]["settings"], search_heads_only=True)


def realised_optimizer(t: dict, lr: float) -> dict:
    """Q247's realised optimizer record with every learning-rate field at ``lr``."""
    o = t["config"]["realised"]["optimizer"]
    require(
        o["base_lrs"] == o["param_group_lr"] == [Q_LR, Q_LR]
        and o["peak_lr"] == o["lr_floor"] == o["lr_schedule"]["eta_min"] == Q_LR
        and [g["lr"] for g in o["param_group_table"]] == [Q_LR, Q_LR],
        "Q247 optimizer record",
    )
    return {
        **o,
        "base_lrs": [lr, lr],
        "param_group_lr": [lr, lr],
        "peak_lr": lr,
        "lr_floor": lr,
        "lr_schedule": {**o["lr_schedule"], "eta_min": lr},
        "param_group_table": [{**g, "lr": lr} for g in o["param_group_table"]],
    }


def continue_record(line: str, generation: int) -> dict:
    """What the optimizer restore must report: both lines keep Q247's rate, so nothing is ever re-applied."""
    require(line in LINES and LR[line] == Q_LR and BASE < generation <= BASE + N, "continue record")
    return {"reapplied": False, "differed": {}, "group_differed": []}


# ── Preparation ────────────────────────────────────────────────────────────


def _context(run: Path, bank: Path) -> dict:
    check(
        run.resolve(strict=True) == run.absolute()
        and bank.resolve(strict=True) == bank.absolute()
        and not run.absolute().is_relative_to(bank.absolute()),
        "linked or in-bank work area",
    )
    si = read(run / "start.json")
    check(si["base"] == BASE and si["source"] == SOURCE and si["N"] == N, "start record")
    q247(bank)
    return si


def link_file(src: Path, dest: Path, expected: str) -> None:
    """Every line but M shares M's inherited bytes. The trees are read-only inputs and every byte is rehashed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.link(regular(src), dest)
    check(sha(dest) == expected, f"link differs {dest}")


def record(run: Path, bank: Path) -> dict:
    parent = source_loop(bank) / f"gen_{BASE:04d}"
    result: dict = {"base": BASE, "source": SOURCE, "start": sha(run / "start.json"), "lines": {}}
    for line in LINES:
        gen = run / line / "loop" / f"gen_{BASE:04d}"
        o = read(gen / "train/manifest.json")["outputs"]
        result["lines"][line] = {
            "raw": o["model"]["sha256"],
            "average": o["model_avg"]["sha256"],
            "carry": o["weight_average_state"]["sha256"],
            "train_manifest": sha(gen / "train/manifest.json"),
            "collect_manifest": sha(gen / "collect/manifest.json"),
        }
        check(
            result["lines"][line]["train_manifest"] == sha(parent / "train/manifest.json") == TRAIN_SHA
            and result["lines"][line]["collect_manifest"] == sha(parent / "collect/manifest.json") == COLLECT_SHA
            and result["lines"][line]["average"] == ACTOR_SHA,
            "fork manifests",
        )
    return result


def check_links(run: Path, src: Path, line: str, items: dict[str, str]) -> None:
    """M holds private copies (new inodes); every other line's inherited files are hard links to M's copies."""
    for name in items:
        mine, m = os.stat(run / line / "loop" / name), os.stat(run / "M/loop" / name)
        bank = os.stat(src / name)
        check((mine.st_dev, mine.st_ino) == (m.st_dev, m.st_ino) and (m.st_dev, m.st_ino) != (bank.st_dev, bank.st_ino),
              f"fork link {line}/{name}")


def prepare(run: Path, bank: Path, ready=lambda: None) -> dict:
    """Copy Q247's retained lineage once for M and hard-link it for the other lines. Call under the supervisor lock."""
    run, bank = run.absolute(), bank.absolute()
    _context(run, bank)
    for name in (*LINES, "prepared.json", "prepared.pending"):
        check(not os.path.lexists(run / name), f"already exists {name}")
    src = source_loop(bank)
    items = inventory(src, BASE)
    size = sum((src / k).stat().st_size for k in items)
    check(shutil.disk_usage(run).free > size + 12 * 2**30, "insufficient preparation space")
    for line in LINES:
        ready()
        (run / line).mkdir(mode=0o700)
        for name, digest in items.items():
            if name.endswith("/collect/manifest.json"):
                ready()
            if line == "M":
                copy_file(src / name, run / "M/loop" / name, digest)
            else:
                link_file(run / "M/loop" / name, run / line / "loop" / name, digest)
    for line in LINES:
        check_links(run, src, line, items)
    receipt = record(run, bank)
    receipt["inventory_sha256"] = tree(items)
    write(run / "prepared.pending", receipt)
    ready()
    (run / "prepared.json").hardlink_to(run / "prepared.pending")
    (run / "prepared.pending").unlink()
    return receipt


def verify_prepared(run: Path, bank: Path, *, quick: bool = False) -> dict:
    """Recheck both forks. Rehash every inherited byte unless quick."""
    run, bank = run.absolute(), bank.absolute()
    _context(run, bank)
    prepared = read(run / "prepared.json")
    check(prepared == {**record(run, bank), "inventory_sha256": prepared["inventory_sha256"]}, "changed identities")
    if quick:
        return prepared
    items = inventory(source_loop(bank), BASE)
    check(tree(items) == prepared["inventory_sha256"], "source inventory changed")
    src = source_loop(bank)
    for line in LINES:
        loop = run / line / "loop"
        expected = {loop / k: v for k, v in items.items()}
        for path, digest in expected.items():
            check(sha(path) == digest, f"changed input {path}")
        check_links(run, src, line, items)
        for g in range(BASE + 1):
            for p in files(loop / f"gen_{g:04d}"):
                check(p in expected, f"unexpected inherited file {p}")
    return prepared


# ── One generation ─────────────────────────────────────────────────────────


class VlcPhase(Phase):
    """VTP's generation audit with VLC's recipe: per-line lr and w_wdl, multiplier 0.5, weighting, heads-only."""

    SCHEMA = "VLC_PHASE_V1"

    # Replaces VTP's __init__, which binds Q223 and the VHD fork; every attribute it sets is set here.
    def __init__(self, run: Path, bank: Path, line: str, generation: int) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.start = s = read(run / "start.json")
        self.run, self.line, self.g = run, line, generation
        b = s["base"]
        require(
            line in LINES and b == BASE and s["N"] == N and b < generation <= b + N,
            "outside registered generation range",
        )
        require(s["source"] == SOURCE and s["mult"] == MULT and s["lr"] == LR and s["w_wdl"] == W_WDL,
                "unregistered rates")
        weighting = s["weighting"]
        require(weighting in WEIGHTINGS, "unregistered weighting")
        self.loop = run / line / "loop"
        self.d = self.loop / f"gen_{generation:04d}"
        self.prev = self.loop / f"gen_{generation - 1:04d}"
        require(
            self.loop.resolve() == self.loop and self.d.resolve() == self.d and self.prev.resolve() == self.prev,
            "need absolute physical loop paths",
        )
        self.base = source_loop(bank) / f"gen_{b:04d}"
        c, t = q247(bank)
        expect(
            c["inputs"]["train_openings"],
            sha256=s["train_sha256"],
            path=s["train_jsonl"],
        )
        self.collect = collect_settings(c)
        self.train = train_settings(t, line, weighting)
        self.weighting = weighting
        self.dataclasses = c["config"]["dataclasses"]
        self.dataclasses["opening"]["opening_fen_list_path"] = str(self.d / "collect/starts.txt")
        self.arch = dict(t["config"]["arch"])
        self.lr, self.heads_only, self.w_wdl = LR[line], True, W_WDL[line]
        self.optimizer = realised_optimizer(t, self.lr)
        self.continued = continue_record(line, generation)
        self.old = read(self.prev / "train/manifest.json")
        expect(self.old, generation=generation - 1)
        expect(
            self.old["config"],
            arch=self.arch,
            settings=t["config"]["settings"] if generation - 1 == b else self.train,
        )
        self.parents = {k: self.old["outputs"][k]["sha256"] for k in ROLES}

    def check_rates(self, t: dict, s: dict, head: dict, mult: float) -> None:
        require(mult == MULT and self.train["lr"] == self.lr and self.train["w_wdl"] == self.w_wdl,
                "configured rates")
        near(t["config"]["realised"], optimizer=self.optimizer)
        near(s, realised_lr_param_groups=[self.lr, self.lr])
        near(s["optimizer_continue_check"], **self.continued)
        near(
            head,
            final_effective_lr=[self.lr * mult] * 2,
            peak_effective_lr=[self.lr * mult] * 2,
        )

    def check_train_extra(self, s: dict) -> None:
        w = s["value_game_weighting"]
        lo, hi = w["realised_weight_range"]
        expect(w, scheme=self.weighting, exponent=0.5)
        require(
            w["value_rows"] > 0
            and w["games"] > 0
            and abs(w["realised_mean_weight"] - 1.0) <= 1e-4
            and 0 < lo < hi
            and set(w["verification"]) == {str(self.g - 1), str(self.g)},
            "game weighting not realised",
        )

    def receipt(self, gate: float | None) -> dict:
        require(gate is None, "unexpected gate")
        return super().receipt(None)


def check_generation(run: Path, bank: Path, line: str, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train and receipt."""
    phase = VlcPhase(run, bank, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    receipt = read(phase.d / "phase.json")
    require(receipt == phase.receipt(None), "phase receipt")
    return result
