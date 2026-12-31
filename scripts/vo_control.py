"""CPU supervisor and deterministic recount for VO: the lines of scripts/vo_checks.py continued from a sealed VN run.

VN's supervisor (scripts/vn_control.py) with its own command, child, checks and table; the walk, the stops, the
pauses, the failure caps and the recovery are VN's code. New here: each line forks at its own generation, and a job
that a host or supervisor loss ended before its record was written is reported (``host_losses``), at every resume
and in the end seal. The parent (a sealed VN run and its decision file) is named in the permit; vo_checks binds it.
Commands (absolute paths, CPython 3.13 with CPU-only PyTorch):

    run     --permit P --sha256 S                       single use: claims the run and starts it
    resume  --permit P --sha256 S --start-sha256 T      after a host stop or a deliberate pause
    verify  --permit P --sha256 S --end-sha256 E        offline; prints continue_from and elapsed time per line

Exit 0 is the end seal, exit 75 a resumable stop, exit 13 a terminal stop, each for VN's reasons (vn_control's module
text). Every validated generation prints one ``health`` JSON line with its line name. Nothing is deleted.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import tied_control as tc
from scripts import vk_checks, vm_checks, vn_control, vo_checks, vo_search
from scripts.tied_prepare import COLLECT, check, read, sha
from scripts.vm_control import GIB, NS, RUN_FLOOR, SHARED_PAUSE, boot_id
from scripts.vn_checks import fork, job_label
from scripts.vn_control import BUDGET_S, ROSTER, claim_bytes, games_digest

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "scripts/vo_control.py"
PHASE = ROOT / "scripts/rl_vo_phase.py"
TOOL, TAG = "rl_vo_phase", "VO"
recount_decision = vo_checks.recount_decision  # replaced in tests: the recount plays no part in the schedule


# ── Registration ───────────────────────────────────────────────────────────


def plan_of(si: dict, checks: Any = vo_checks) -> list[dict]:
    """Every job in order, for no stopped line: the identity collect, then ``checks.schedule``'s generations. The
    order of a round is ``lines``': a start record read back from disk has its table in key order. A link whose permit names the
    identity collect of an earlier one (scripts/run_identity.py) makes none."""
    jobs: list[dict] = [] if "identity_played" in si else [{"label": "I", "kind": "identity"}]
    jobs.extend({"label": job_label(line, g), "kind": "generation", "line": line, "generation": g}
                for line, g in checks.schedule({k: si["table"][k] for k in si["lines"]}, si["bases"]))
    return jobs


def canonical(action: str, permit: str, pin: str, start_sha: str | None = None) -> list[str]:
    return vn_control.canonical(action, permit, pin, start_sha, CONTROL)


def authorization(permit: Path, pin: str) -> dict:
    check(permit.is_absolute() and sha(permit) == pin, "external permit digest")
    return {**registered_start(read(permit)), "permit": str(permit), "pin": pin}


def registered_start(a: dict, checks: Any = vo_checks, recount: Any = None) -> dict:
    """The start record's fields that follow from a permit's, after every check the claim makes of them. Writes
    nothing and makes no directory: scripts/vo_operator.py runs it before the permit is written. ``checks`` and
    ``recount``: a later run's table and its recount of its parent's decision (scripts/vp_control.py)."""
    check(set(a) == ROSTER, "permit fields")
    tc.source(a)
    bank, run, table = Path(a["bank"]), Path(a["run"]), checks.roster()
    parent = checks.parent_boundary(a["parent"], bank, table, recount or recount_decision)
    check(bank.resolve(strict=True) == bank
          and vn_control.private_run(run, bank, Path(parent["run"]), checks.RUN_PREFIX), "private run path")
    vn_control.vsc_evidence(Path(a["vsc"]), run)
    checks.settings_round_trip(parent, table)
    checks.boundary_carry(parent, table)
    check(not checks.CARRY_GAMES or vo_search.CARRY_BANDS is not None,
          "carried games need the calls-per-ply bands of the carry reference cell (vo_search.CARRY_BANDS)")
    return {
        **a,
        "parent": parent,
        "origin": parent["origin"],
        "table": table,
        "lines": list(table),
        "n": {k: v["n"] for k, v in table.items()},
        "source": {k: v["source"] for k, v in table.items()},
        "bases": {k: parent["lines"][k]["base"] for k in table},
        "common": vk_checks.COMMON,
        "lr": {k: checks.rate(v) for k, v in table.items()},
        "mult": vm_checks.MULT,
        "w_wdl": {k: parent["lines"][k]["w_wdl"] for k in table},
        "weighting": vm_checks.WEIGHTING,
        "budget_s": BUDGET_S,
        "stop_all": str(bank / "STOP_ALL"),
        "pause": str(bank / SHARED_PAUSE),
        "train_jsonl": parent["train_jsonl"],
        "train_sha256": parent["train_sha256"],
        "syzygy": parent["syzygy"],
        "lineage_bytes": checks.lineage_bytes(parent),
        **({"carry_games": True} if checks.CARRY_GAMES else {}),
        **({"skip_resume_files": True} if checks.SKIP_RESUME_FILES else {}),
    }


# A generation's saved games (carried/, one file per process): at most 16 MiB a process at 6 x 128 boards (6.5 MB
# measured at 256 boards, #2064). Charged per generation job of a run with carried games.
CARRY_JOB_BYTES = 6 * 16 * 2**20


def claim_need(si: dict, jobs: list[dict]) -> int:
    """Free space the claim requires (vn_control.claim_bytes), with every generation's saved games."""
    return claim_bytes(jobs, si["lineage_bytes"]) + CARRY_JOB_BYTES * (len(jobs) - 1) * bool(si.get("carry_games"))


class Run(vn_control.Run):
    """VN's walk over this run's table, with this run's command, child and checks."""

    CONTROL, PHASE, TOOL, TAG = CONTROL, PHASE, TOOL, TAG
    CHECKS = vo_checks

    def __init__(self, si: dict, live: bool) -> None:
        super().__init__(si, live)
        for x in vo_checks.unrecorded_losses(self.run) if live else []:  # at a resume: what the last attempt lost
            print(f"lost without a job record: {x['label']} in attempt {x['attempt']}, {x['at_least_ns'] / NS:.0f} to "
                  f"{x['at_most_ns'] / NS:.0f} s ({x['start']} to {x['end']})", flush=True)

    @staticmethod
    def planned(si: dict) -> list[dict]:
        return plan_of(si)

    def finish(self) -> dict:
        return {**super().finish(), "host_losses": vo_checks.unrecorded_losses(self.run)}


# ── Claim, resume and recount ──────────────────────────────────────────────


def claim(a: dict, argv: list[str]) -> int:
    check(vo_checks.SMOKE_WAIVED is True, "no pre-launch smoke was run and no waiver is recorded (vo_checks.SMOKE_WAIVED)")
    print("no pre-launch smoke was run: it is waived, and the first generations are read as one (see the record)", flush=True)
    draws = vo_checks.unused_draws(a["parent"], a["table"])  # refuses before the permit is used
    print("unused draws " + json.dumps(draws, sort_keys=True), flush=True)
    si = vn_control.start(a, os.getpid(), time.time_ns(), time.monotonic_ns(), boot_id())
    jobs = plan_of(si)
    need = claim_need(si, jobs)
    print(f"lines {a['lines']} from VN's {a['source']} at {a['bases']}; generations {a['n']}; rates {a['lr']}", flush=True)
    print(f"claim needs {need / GIB:.1f} GiB free: {len(a['lines'])} lineage copies of "
          f"{sum(a['lineage_bytes'].values()) / GIB:.2f} GiB in all, {len(jobs) - 1} generation jobs"
          f"{' with their saved games' if si.get('carry_games') else ''}, the identity collect and the "
          f"{RUN_FLOOR // GIB} GiB floor", flush=True)
    check(shutil.disk_usage(Path(a["run"]).parent).free >= need, f"claim needs {need / GIB:.1f} GiB free")
    return vn_control.open_run(si, argv, Run)


def continue_from(run: Path, si: dict, line: str) -> dict:
    """The boundary a later run starts from if ``line`` is continued (vn_control.continue_from's fields)."""
    g = fork(si, line) + si["n"][line]
    loop, changed = run / line / "loop", si["table"][line]
    gen = loop / f"gen_{g:04d}"
    return {"line": line, "source": si["source"][line], "w_wdl": si["w_wdl"][line], "lr": si["lr"][line],
            "settings": {**si["common"], **changed["train"]}, "collect": changed["collect"], "generation": g,
            "loop": str(loop), "raw_and_optimizer": str(gen / "train/model.pt"),
            "ema": str(gen / "train/weight_average_state.pt"), "playing_average": str(gen / "train/model_avg.pt"),
            "seal": sha(gen / "phase.json")}


def first_generation_games(run: Path, si: dict) -> dict:
    """Each line's first collect as one digest, grouped by the VN line it continues. Lines of one source that change
    no collect setting start from the same playing average, opening cursor and seeds: their first collects are the
    same job, so their digests must be equal. Reported, decides nothing."""
    groups: dict[str, dict[str, str]] = {}
    for line in si["lines"]:
        if not si["table"][line]["collect"]:
            gen = run / line / "loop" / f"gen_{fork(si, line) + 1:04d}"
            groups.setdefault(si["source"][line], {})[line] = games_digest(gen / "collect" / COLLECT["games"])
    return {"by_source": groups, "equal": all(len(set(v.values())) == 1 for v in groups.values())}


def recount(a: dict, seal: str, kind: type[Run] = Run) -> dict:
    run = Path(a["run"])
    si, end = vn_control.recount_end(a, seal, kind)
    live = [line for line in si["lines"] if line not in end["stopped"]]
    return {
        "decides": "nothing: each arm is read against M on the registered Stockfish panel after the end seal",
        "parent": si["parent"],
        "continue_from": {line: continue_from(run, si, line) for line in live},
        "lines": {k: si[k] for k in ("table", "bases", "lr")},
        "elapsed": {"origin": si["origin"], "lines": vo_checks.elapsed(si, end["jobs"], end["host_losses"])},
        "first_generation_games": first_generation_games(run, {**si, "lines": [x for x in si["lines"] if end["generations"][x]]}),
        "host_losses": end["host_losses"],
        "host_lost_ns": vo_checks.loss_bounds(end["host_losses"]),
        "seal": seal,
        **vn_control.accounting(si, end),
    }


def main() -> int:
    return vn_control.command(sys.modules[__name__])


if __name__ == "__main__":
    sys.exit(main())
