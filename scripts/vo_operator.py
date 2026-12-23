"""The operator's two read-only commands for run VO (docs/experiments, the VO record). CPU only.

Neither starts a job, writes a file, makes a run directory or takes a permit. The file name is deliberately not one of
the GPU launch gate's entry points, so the gate does not take these commands for GPU work beside a run or a match.

    before-permit --run R --bank B --gpu-python P --vsc V --parent VN --end-sha256 E --decision D --decision-sha256 S
        Before the permit is written: every check ``vo_control.py run`` makes of a permit and of the real parent, at
        this worktree's revision, and the evidence the identity collect will be compared with. Imports torch, last, to
        build the settings objects. Needs the supervisor's interpreter (CPython 3.13 with CPU-only PyTorch). Prints
        one JSON object; its ``permit`` is the content of the permit that was checked. Exit 0 only if all passed and
        the disk has the room the claim needs.

    first --run R
        While the run goes on: what each line's first two sealed generations show beside what is registered (the
        opening cursor, seeds, processes, searches, Q scale, batch, rates), one JSON line each. No torch. Exit 0 when at least one is
        sealed and all are as registered. The child and the supervisor have checked the same values; this shows them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import head_timing_collect, vm_control, vo_checks, vo_control, vo_search
from scripts.carry_checks import plies_played
from scripts.tied_control import native_inventory
from scripts.tied_phase_checks import _seed
from scripts.tied_prepare import check, read
from scripts.vlc_checks import close
from scripts.vm_checks import LR
from scripts.vm_control import GIB
from scripts.vn_checks import fork, job_label


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# ── Before the permit is written ───────────────────────────────────────────


def before_permit(a: argparse.Namespace, checks: Any = vo_checks, control: Any = vo_control, more: dict | None = None) -> dict:
    """Run the claim's checks on the permit these arguments make, and return that permit with what they found.
    ``checks`` and ``control``: a later run's own modules (scripts/vp_operator.py), and ``more`` its further permit fields."""
    git = ["git", "--no-optional-locks", "rev-parse", "HEAD"]
    permit = {
        "run": str(a.run), "bank": str(a.bank), "gpu_python": str(a.gpu_python), "vsc": str(a.vsc),
        "revision": subprocess.check_output(git, cwd=vo_control.ROOT, text=True, timeout=30).strip(),
        "native": native_inventory(vo_control.ROOT),
        "parent": {"run": str(a.parent), "end_sha256": a.end_sha256,
                   "decision": {"file": str(a.decision), "sha256": a.decision_sha256}}, **(more or {})}
    check(checks.SMOKE_WAIVED is True, "no waiver of the pre-launch smoke is recorded")
    check(not os.path.lexists(a.run), "the run directory exists: this name is taken")
    head_timing_collect.check(a.bank, a.vsc / vm_control.IDENTITY_LABEL, vm_control.IDENTITY_INDEX, True,
                              vm_control.VSC_REVISION)
    _say("passed: the bank's and VSC's inputs of the identity check")
    start = control.registered_start(permit)
    _say(f"passed: source pin, native modules, {start['parent']['kind']} and its recounted decision, settings round trip")
    draws = checks.unused_draws(start["parent"], start["table"])
    _say("passed: no line draws an opening place or a seed again")
    need, free = control.claim_need(start, control.Run.planned(start)), shutil.disk_usage(a.run.parent).free
    check(not os.path.lexists(a.run), "a run directory appeared")
    return {"passed": free >= need, "permit": permit, "lines": start["lines"], "bases": start["bases"], "n": start["n"],
            "lr": start["lr"], "draws": draws, "claim_gib": round(need / GIB, 1), "free_gib": round(free / GIB, 1),
            "disk_is_enough_now": free >= need}


# ── The first generations ──────────────────────────────────────────────────


def _places(cursor: dict) -> dict[str, list[int]]:
    """Book -> [pass, position]."""
    return {b: [v["pass"], v["pos"]] for b, v in sorted(cursor["books"].items())}


def _chunks_a_ply(stats: dict) -> float:
    """Network chunks evaluated per ply played: what the searches really cost, not what they were set to."""
    return round(stats["cuda_graph_stats"]["forward_chunks"] / plies_played(stats), 4)


def reading(run: Path, si: dict, line: str, g: int) -> dict:
    """One sealed generation's own record of where it opened, with how many processes, at which searches and rates,
    beside the registered values (its fork boundary's settings with the table's change)."""
    from chess_anti_engine.simple_rl.collect import COLLECT_OFF_SETTINGS

    b, loop = fork(si, line), run / line / "loop"
    gen, prev = loop / f"gen_{g:04d}", loop / f"gen_{g - 1:04d}"
    c, t, before = (read(x / "manifest.json") for x in (gen / "collect", gen / "train", prev / "collect"))
    fork_collect = read(loop / f"gen_{b:04d}/collect/manifest.json")
    parent, parent_stats = fork_collect["config"]["settings"], fork_collect["stats"]
    want, _ = vo_checks.line_settings(si["table"][line], parent, {})
    have, stats, summary, lr = c["config"]["settings"], c["stats"], t["summary"], si["lr"][line]
    procs = want["collect_procs"]
    told = vo_search.topk_told(si["table"])  # the width is read, and reported, only where a line changes it
    interior = vo_search.interior_told(si["table"])  # so is the rule below the root
    search_keys = [k for k in vo_checks.GUMBEL_FIELD
                   if (k != "topk" or told) and (k not in vo_search.INTERIOR or interior)]
    # what a setting left out of a record holds: the collect's off value for the rule below the root, else 0 as before
    unset = {**dict.fromkeys(vo_checks.GUMBEL_FIELD, 0), **{k: COLLECT_OFF_SETTINGS[k] for k in vo_search.INTERIOR}}
    shown = {
        "opens_at": _places(c["opening_cursor_before"]), "processes": len(stats["procs"]),
        "seeds": [c["seeds"]["openings"], *c["seeds"]["collect_procs"]],
        "searches_set": {"full": have["sims"], "fast": have["fast_sims"]},
        "search_set": {k: have.get(k, unset[k]) for k in search_keys},
        "stored_rows_by_searches": stats["rows_by_search_budget"],
        "reapplied": summary["optimizer_continue_check"]["reapplied"],
    }
    registered = {
        "opens_at": _places(before["opening_cursor"]), "processes": procs,
        "seeds": [_seed("openings", g), *(_seed("collect", g, "proc", i, "of", procs) for i in range(procs))],
        "searches_set": {"full": want["sims"], "fast": want["fast_sims"]},
        "search_set": {k: want.get(k, unset[k]) for k in search_keys},
        "stored_rows_by_searches": {str(want["sims"]): stats["rows"]},
        "reapplied": g == b + 1 and not close(lr, LR),
    }
    rates = {"trunk": summary["realised_lr_param_groups"], "value_head": summary["value_head_lr"]["final_effective_lr"]}
    wrong = [k for k in shown if shown[k] != registered[k]]
    wrong += [k for k, at in (("trunk", lr), ("value_head", lr * si["mult"]))
              if not rates[k] or not all(close(x, at) for x in rates[k])]
    return {"generation": job_label(line, g), "as_registered": not wrong, "differs": wrong,
            "after": f"VN's {job_label(si['source'][line], g - 1)}" if g == b + 1 else job_label(line, g - 1),
            "previous_revision": before["git"]["sha"][:9], "revision": c["git"]["sha"][:9],
            **{k: v for k, v in shown.items() if k != "seeds"}, "own_seeds": "seeds" not in wrong, "rates": rates,
            "registered": {**{k: registered[k] for k in ("opens_at", "processes", "searches_set", "search_set")}, "rate": lr,
                           "value_head_rate": lr * si["mult"]},
            # What the search settings left in the sealed rows and counters (the checks' own proof, read again).
            "search_shown": {"scale": vo_search.scale_shown(line, gen / "collect", want["q_spread_floor"]),
                             "batch": vo_search.batch_shown(line, stats, parent_stats, want.get("gumbel_target_batch", 0),
                                                            want["q_spread_floor"]),
                             # every real collect records topk; 16 is CollectSettings' own default
                             **({"width": vo_search.width_shown(line, gen / "collect", int(want.get("topk", vo_search.M_TOPK)))}
                                if told else {}),
                             **({"interior": vo_search.interior_shown(line, stats, want)} if interior else {})},
            # The fast searches are set, never counted. A fall to 16 from 32 would take about 16% off this number;
            # the previous generation's stands beside it.
            "network_chunks_a_ply": _chunks_a_ply(stats), "network_chunks_a_ply_before": _chunks_a_ply(before["stats"])}


def first(run: Path) -> list[dict]:
    si = read(run / "start.json")
    check(vo_checks.registered(si), "not a VO run of this revision's table")
    wanted = [(line, g) for line, g in vo_checks.schedule({k: si["table"][k] for k in si["lines"]}, si["bases"])
              if g <= fork(si, line) + 2]
    return [reading(run, si, line, g) for line, g in wanted if (run / line / f"loop/gen_{g:04d}/phase.json").exists()]


def parser(doc: str | None = __doc__, *, decision: bool = True) -> argparse.ArgumentParser:
    """``decision``: False when the parent may be one without a panel's decision (a later run's link)."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    actions = p.add_subparsers(dest="action", required=True)
    q = actions.add_parser("before-permit", allow_abbrev=False)
    for name in ("run", "bank", "gpu-python", "vsc", "parent"):
        q.add_argument(f"--{name}", required=True, type=Path)
    q.add_argument("--decision", required=decision, type=Path)
    q.add_argument("--end-sha256", required=True)
    q.add_argument("--decision-sha256", required=decision)
    actions.add_parser("first", allow_abbrev=False).add_argument("--run", required=True, type=Path)
    return p


def report(out: dict) -> int:
    """Print ``before_permit``'s result; the command's exit code."""
    print(json.dumps(out, indent=1, sort_keys=True))
    if not out["passed"]:
        _say(f"NOT PASSED: the claim needs {out['claim_gib']} GiB free and {out['free_gib']} are")
    return 0 if out["passed"] else 1


def main() -> int:
    a = parser().parse_args()
    if a.action == "before-permit":
        return report(before_permit(a))
    rows = first(a.run)
    for row in rows:
        print(json.dumps(row, sort_keys=False))
    return 0 if rows and all(row["as_registered"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
