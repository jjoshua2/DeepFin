"""VP: the run after VO. VO's line F, the main line, continued from its own last generation in three interleaved lines.

  A  F's recipe unchanged (the control and main line): 48 generations.
  B  A with the value target half the game's outcome, half the search's survivor Q: 48 generations.
  H  A collecting at 32 / 200 searches with four processes: 29 generations.

A thin layer over scripts/vo_checks.py: the table, the parent and what a generation must show are VP's own, everything else
is VO's or VN's code. Every registered number is in scripts/vp_values.py. The parent is a sealed VO run, named in the permit
with its end seal and the decision file of its deciding panel, which must name F as the next main line. All three lines
fork from the same boundary, so elapsed job time is counted from it and no earlier job time is read.

What changed against F is set at run level for every line alike (``RUN_COLLECT``) or is one line's own change; each must be
seen to have acted in the sealed files of every generation (scripts/vp_proofs.py, scripts/vo_search.py). CPU only.

A later run (scripts/run_checks.py) shares what is general here. Such a function takes ``this``, the later run's own names in
place of this module's, or the one thing it needs of them.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from scripts import vm_checks, vn_checks, vo_checks, vo_search, vp_continue, vp_proofs
from scripts import vp_values as v
from scripts.tied_phase_checks import require
from scripts.tied_prepare import check, read, sha
from scripts.vm_checks import LR
from scripts.vn_checks import DEEP, JOB, LABEL
from scripts.vo_checks import VoPhase, rate, row
from scripts.vp_values import CARRY_GAMES, SKIP_RESUME_FILES, SMOKE_WAIVED

RUN_PREFIX = "VP"
PARENT_KIND = "VO"
PARENT_LINE = "F"  # the VO line every line of this run continues
CONTROL = "A"
LIMITS = v  # the run's registered limits, for the code that a later run shares (scripts/run_checks.py)
VP: Any = sys.modules[__name__]

__all__ = ["CARRY_GAMES", "SKIP_RESUME_FILES", "SMOKE_WAIVED", "boundary_carry", "lineage_bytes", "rate", "unused_draws"]
boundary_carry = vo_checks.boundary_carry
lineage_bytes = vo_checks.lineage_bytes
unused_draws = vo_checks.unused_draws

# ── The GPU at a job's start ───────────────────────────────────────────────

GATE_PASSES = ("OK", "OK shared")  # the gate's words a job of this run may start on (chess_anti_engine/utils/gpu_gate.py)
# Free GPU memory a job needs to share the card: the largest amount the collect's own check demands of this run's lines
# (H, four processes at 200 / 32: 21,929 MiB; six at 100 / 16: 21,732), and 4 GiB. With less it would refuse after the gate.
SHARED_NEED_MIB = 26_025
GPU_MEMORY = "gpu memory"  # the job record's word for a child that a foreign job's memory ended
GPU_MEMORY_PAUSES = 3  # so many pauses of one job for that cause, and its next start asks for the card alone

# How a child says that the card had too little memory: torch's own exceptions, and the collect's check before it plays.
_NO_MEMORY = re.compile(
    r"\btorch\.(?:cuda\.)?OutOfMemoryError: CUDA out of memory\b"
    r"|\b(?:RuntimeError|torch\.AcceleratorError): CUDA error: out of memory\b"
    r"|\bValueError: --collect-procs .* of GPU memory .* GiB is usable\b")


def memory_taken(log_text: str, tag: str = RUN_PREFIX) -> bool:
    """The log of a child that started beside a foreign GPU process, and said after its admission that the card had too
    little memory. The gate's lines come before the admission, and with them every foreign command line. ``tag``: the word
    before the child's own markers."""
    state, said = gpu_state(log_text, tag), log_text.partition(f"\n{tag}_ADMITTED\n")[2]
    return state is not None and state["status"] == "OK shared" and _NO_MEMORY.search(said) is not None


def gpu_state(log_text: str, tag: str = RUN_PREFIX) -> dict | None:
    """What the gate saw when the job of this log started: its child's one ``VP_GPU`` line (scripts/rl_vp_phase.py)."""
    said = [x for x in log_text.splitlines() if x.startswith(f"{tag}_GPU ")]
    return json.loads(said[0].partition(" ")[2]) if len(said) == 1 else None


def shared(jobs: list[dict], lines: list[str]) -> dict[str, list[int]]:
    """From an end seal's job trace: each line's sealed generations whose job started beside a foreign GPU process. One that
    came later is not seen: the gate looks once."""
    out: dict[str, list[int]] = {x: [] for x in lines}
    for r in jobs:
        job = JOB.match(r["name"])
        m = LABEL.match(job["label"]) if job else None
        if m is not None and (r["code"] == 0 or r["recovered"] is not None) and (r.get("gpu") or {}).get("status") == "OK shared":
            out[m["line"]].append(int(m["g"]))
    return out


def elapsed(si: dict, jobs: list[dict], losses: list[dict]) -> dict[str, dict]:
    """VO's time report, and in a run with a shared generation each line's: a foreign job can slow them, and time decides which
    nets are read. A run without one reads as before: the decision file of a sealed run holds this report, and a later
    revision recounts it word for word."""
    out, beside = vo_checks.elapsed(si, jobs, losses), shared(jobs, si["lines"])
    return {x: {**t, "shared_generations": beside[x]} for x, t in out.items()} if any(beside.values()) else out


# ── The lines table ────────────────────────────────────────────────────────

# Where a changed collect setting shows in the collect manifest's dataclasses: setting -> (section, field). The process
# count shows in none; the audit reads it off the workers.
RECORDED = {"sims": ("search", "simulations"), "fast_sims": ("search", "fast_simulations"),
            "sf_labels": ("game", "sf_labels"), "resign_threshold": ("game", "resign_threshold"),
            "gumbel_leaf_cache_entries": ("search", "gumbel_leaf_cache_entries"),
            "gumbel_per_board_rounds": ("search", "gumbel_per_board_rounds"),
            "q_spread_floor": ("search", "gumbel_q_spread_floor"), "gumbel_target_batch": ("search", "gumbel_target_batch"),
            "topk": ("search", "gumbel_topk"), "drop_unread": ("game", "drop_unread")}
# The settings a manifest leaves out at these values (collect.COLLECT_OFF_SETTINGS, which the claim compares).
OFF = {"sf_labels": True, "gumbel_leaf_cache_entries": 0, "gumbel_per_board_rounds": False, "forward_form": "module", "forward_helpers": True,
       "drop_unread": False, "packed_input": False}


def recorded(collect: dict) -> dict[str, dict]:
    """``collect``'s changes as the recorded dataclasses must show them."""
    out: dict[str, dict] = {}
    for k, x in collect.items():
        if k in RECORDED:
            section, field = RECORDED[k]
            out.setdefault(section, {})[field] = x
    return out


TABLE: dict[str, dict] = {  # in the order of a round; H is placed by the schedule
    "A": row(PARENT_LINE, v.N),
    "B": row(PARENT_LINE, v.N, train=v.B_TRAIN),
    "H": row(PARENT_LINE, v.N_H, collect=v.H_COLLECT, recorded=recorded(v.H_COLLECT)),
}
LINES: tuple[str, ...] = tuple(TABLE)


def roster() -> dict[str, dict]:
    return {k: json.loads(json.dumps(x)) for k, x in TABLE.items()}


N_MIN = 4  # the panel reads a line at four generations


def _whole(x: object, least: int) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= least


def admissible(table: dict[str, dict]) -> bool:
    """A table this module can run and audit: the unchanged control first, every line from the parent's line, counts the
    schedule can place and the panel can read, and for every other line a change that a proof here can see."""
    def value_change(t: dict) -> bool:
        w = t.get("value_search_weight")
        return (set(t) == set(v.B_TRAIN) and type(w) is float and math.isfinite(w) and w > 0
                and t["value_search_source"] == "survivor_q" and t["value_draw_source"] == "net")

    def search_change(x: dict) -> bool:
        c = x["collect"]
        return (set(c) == set(DEEP) and all(_whole(n, 1) for n in c.values()) and c["sims"] > c["fast_sims"]
                and 3840 % c["collect_procs"] == 0 and x["recorded"] == recorded(c))

    return (next(iter(table), None) == CONTROL and table[CONTROL] == row(PARENT_LINE, table[CONTROL]["n"])
            and all(re.fullmatch("[A-Z]", k) and k != "I" and x["source"] == PARENT_LINE for k, x in table.items())
            and all(_whole(x["n"], N_MIN) and x["n"] <= table[CONTROL]["n"] for x in table.values())
            and all(value_change(x["train"]) if x["train"] else not x["collect"] or search_change(x) for x in table.values())
            and all(not (x["train"] and x["collect"]) for x in table.values())
            and all(k == CONTROL or x["train"] or x["collect"] for k, x in table.items()))


def admissible_run(collect: dict) -> None:
    """The run-level settings the proofs cover. Refuses per-board rounds, which no registered band of calls tells apart."""
    require(collect["gumbel_per_board_rounds"] is False,
            "per-board rounds need a target batch of 1 and their own registered band of evaluator calls (vp_values.CALLS_SAME)")
    require(collect["sf_labels"] is False and collect["sf_nodes"] == 1 and _whole(collect["gumbel_leaf_cache_entries"], 0)
            and type(collect["resign_threshold"]) is float and -1 < collect["resign_threshold"] < 0
            and vo_search.tellable({k: collect[k] for k in ("q_spread_floor", "gumbel_target_batch")})
            and collect["topk"] == vo_search.M_TOPK, "run-level collect settings")


def mix(line: dict, train: dict) -> float:
    """The share of the search's value in the line's value target, from the settings its generations record."""
    own = {**train, **line["train"]}
    return own["value_search_weight"] / (own["value_outcome_weight"] + own["value_search_weight"])


def mix_wanted(_line: str, row_: dict) -> float:
    """The registered share of the search's value in a line's value target."""
    return v.B_MIX if row_["train"] else 0.0


def line_settings(line: dict, collect: dict, train: dict, this: Any = None) -> tuple[dict, dict]:
    """(collect, train) settings every generation of a line records: its fork boundary's, the run's, then the row's."""
    own = {k: x for k, x in {**collect, **(this or VP).LIMITS.RUN_COLLECT, **line["collect"]}.items()
           if k != "carry_games" and (k not in OFF or x != OFF[k])}
    return own, {**train, **line["train"]}


def expected_dataclasses(line: dict, parent: dict, this: Any = None) -> dict:
    """The collect manifest's recorded dataclasses for a line: the fork boundary's with the run's and the row's changes,
    written out here and not rebuilt from the settings object the child checks against them. A setting that the run brings to
    its off value is not recorded."""
    out = json.loads(json.dumps(parent))
    run_level = {k: x for k, x in (this or VP).LIMITS.RUN_COLLECT.items() if k in RECORDED}
    for section, fields in recorded({k: x for k, x in run_level.items() if k in OFF and x == OFF[k]}).items():
        for field in fields:
            out[section].pop(field, None)
    changed = {k: x for k, x in run_level.items() if k not in OFF or x != OFF[k]}
    for section, fields in (*recorded(changed).items(), *line["recorded"].items()):
        out[section].update(fields)
    return out


def schedule(table: dict[str, dict], bases: dict[str, int]) -> list[tuple[str, int]]:
    """VO's order (vo_checks.interleave): a round is a generation of A and one of B; H's k-th follows the round in which
    they have completed that share of theirs. An ended line's jobs are skipped by the walk: this order never changes."""
    require(admissible(table) and set(bases) == set(table), "lines table")
    return vo_checks.interleave(table, bases, table[CONTROL]["n"])


# ── The parent ─────────────────────────────────────────────────────────────


def recount_decision(run: Path, bank: Path, decision: Path, end_sha: str, panel: Any = None) -> dict:
    """VO's decision, recounted from the cells of its deciding panel (the files beside it) against the parent run.
    ``panel``: the panel of a later run's parent."""
    if panel is None:
        from scripts import vo_panel as panel

    check(decision.parent.name == panel.DECIDES, f"the decision must be the {panel.DECIDES} panel's own")
    d = read(decision)
    rungs = {s: d["pilot"][s]["chosen"] for s in ("100", "256")}
    recount = json.loads(json.dumps(panel.decide(run, bank, decision.parent, rungs, end_sha)))
    check(vm_checks.same_decision(recount, d), "decision does not recount")
    return d


def _made(run: Path, pst: dict, end: dict, line: str) -> tuple[dict, dict]:
    """``vo_checks.sealed_generations`` of a parent's whole line. A VP run that went on in a second directory is asked once for
    each part: the first one's generations where they were made, with that part's start record and revision, and the second
    one's from the seam on, whose origin is the copy of the first one's last. Their cursors make one chain."""
    b0, n = pst["bases"][line], pst["n"][line]
    if "predecessor" not in pst:
        return vo_checks.sealed_generations(run, pst, end, line, b0, n)
    p, rows, last = pst["predecessor"], end["generations"][line], vn_checks.seam(pst, line)
    first = Path(p["run"])
    check(sha(first / "start.json") == p["start_sha256"], "the parent's first part")

    def part(start_sha: str, mine: list[dict]) -> dict:
        return {"start": start_sha, "generations": {line: mine}}

    vo_checks.sealed_generations(first, read(first / "start.json"), part(p["start_sha256"], [r for r in rows if r["generation"] <= last]),
                                 line, b0, last - b0)
    return vo_checks.sealed_generations(run, {**pst, "parent": p}, part(end["start"], [r for r in rows if r["generation"] > last]),
                                        line, last, b0 + n - last)


def line_boundary(run: Path, pst: dict, end: dict, line: str = PARENT_LINE, checks: Any = vo_checks) -> dict:
    """The parent line's last generation: every generation's seal and producer and the opening cursor's chain, then VO's
    own audit of the last one (its registered settings, its live proofs, its rates, its outputs' digests). ``line`` and
    ``checks``: the line a later run continues, and the audit of its parent."""
    check(line in pst["lines"] and line not in end["stopped"], f"parent line {line}")
    b0, n = pst["bases"][line], pst["n"][line]
    b, loop = b0 + n, run / line / "loop"
    c, t = _made(run, pst, end, line)
    try:
        checks.check_generation(run, line, b)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"VTP fork: parent line {line}: not live at the boundary ({exc})") from exc
    gen, o, opening = loop / f"gen_{b:04d}", t["outputs"], c["inputs"]["train_openings"]
    return {"source": line, "vk_source": pst["parent"]["lines"][line]["vk_source"], "base": b, "loop": str(loop),
            "seal": end["generations"][line][-1]["seal"],
            "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
            "raw": o["model"]["sha256"], "average": o["model_avg"]["sha256"],
            "carry": o["weight_average_state"]["sha256"], "w_wdl": pst["w_wdl"][line],
            "train_jsonl": opening["path"], "train_sha256": opening["sha256"],
            "syzygy": c["config"]["settings"]["syzygy"],
            # Time is counted from this boundary: no line carries job time or losses into this run.
            "history_ns": [], "history_lost_ns": [], "history_unrecorded": []}


def parent_boundary(p: dict, bank: Path, table: dict[str, dict], recount=recount_decision) -> dict:
    """Authenticate the permitted parent (a sealed VO run and its deciding panel's decision) and return, per line of this
    run, the boundary it forks: F's last generation for every one."""
    run, end, pst, decision = vo_checks.sealed_parent(p, PARENT_KIND, vo_checks.registered)
    d = recount(run, bank, decision, p["end_sha256"])
    check(d["next_main_line"] == PARENT_LINE, f"VO's decision does not name {PARENT_LINE} as the next main line")
    require(admissible(table), "lines table")
    admissible_run(v.RUN_COLLECT)
    bound = line_boundary(run, pst, end)
    return {"kind": PARENT_KIND, "run": str(run), "end_sha256": p["end_sha256"], "decision": p["decision"],
            "main_line": d["next_main_line"], "unread_arms": d["unread_arms"], "origin": bound["base"],
            "revision": pst["revision"], "train_jsonl": bound["train_jsonl"], "train_sha256": bound["train_sha256"],
            "syzygy": bound["syzygy"], "lines": {line: dict(bound) for line in table}}


def settings_round_trip(parent: dict, table: dict[str, dict], this: Any = None) -> None:
    """At the claim: this revision's settings classes record the boundary's settings unchanged (VM's check), and every
    line's settings validate, record themselves unchanged, hold no lever of an earlier run, realise the registered value
    target and build the expected dataclasses."""
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import collect, learn

    this = this or VP
    check(all(collect.COLLECT_OFF_SETTINGS[k] == x for k, x in OFF.items()), "the collect's off values")
    for line, p in parent["lines"].items():
        gen = Path(p["loop"]) / f"gen_{p['base']:04d}"
        c, t = read(gen / "collect/manifest.json"), read(gen / "train/manifest.json")
        vm_checks.settings_round_trip(c, t)
        cs, ts = this.line_settings(table[line], c["config"]["settings"], t["config"]["settings"])
        built = learn.TrainSettings(**ts)
        built.validate()
        want = this.mix_wanted(line, table[line])
        check(learn.recorded_settings(built) == ts and built.lr == rate(table[line]) == LR
              and {k: asdict(built)[k] for k in learn.LEVER_OFF_SETTINGS} == vn_checks.lever_values(line, p["vk_source"])
              and built.search_wdl_frac() == mix(table[line], t["config"]["settings"]) == want,
              f"train settings of line {line} do not round-trip")
        cbuilt = collect.CollectSettings(**cs)
        collect.validate_settings(cbuilt)
        check(cbuilt.recorded_settings() == cs, f"collect settings of line {line} do not round-trip")
        configs = collect.build_configs(cbuilt, t["config"]["arch"], gen / "collect/starts.txt")
        check(json.loads(json.dumps(collect.recorded_dataclasses(configs)))
              == this.expected_dataclasses(table[line], c["config"]["dataclasses"]), f"recorded dataclasses of line {line}")


def drift_limits(si: dict) -> dict[str, float | None]:
    """The lines whose value drift is read, each with the most it may move in a generation; None: read, and stops nothing."""
    blended = [x for x in si["lines"] if si["table"][x]["train"]]
    return {x: v.DRIFT_MAX if x in blended else None for x in si["lines"] if x == CONTROL or x in blended}


# ── Preparation ────────────────────────────────────────────────────────────


def registered(si: dict, this: Any = None) -> bool:
    """The start record carries exactly the registered table and run-level settings over its parent's boundary."""
    this = this or VP
    table, p = this.roster(), si["parent"]
    return (this.admissible(table) and si["table"] == table and si["lines"] == list(table)
            and si["n"] == {k: x["n"] for k, x in table.items()} and si["source"] == {k: x["source"] for k, x in table.items()}
            and si["lr"] == {k: rate(x) for k, x in table.items()}
            and si["run_collect"] == this.LIMITS.RUN_COLLECT and si["disk_floor"] == this.LIMITS.DISK_FLOOR_GIB * 2**30
            and si["bases"] == {k: p["lines"][k]["base"] for k in table} == dict.fromkeys(table, p["origin"])
            and si["origin"] == p["origin"] and "carry_games" not in si and si.get("skip_resume_files", False) is SKIP_RESUME_FILES
            and set(p["lines"]) == set(table) and all(x["source"] == this.PARENT_LINE for x in p["lines"].values())
            and vp_continue.registered(si))


def prepare(run: Path, ready=lambda: None) -> dict:
    return vn_checks.prepare(run, ready, registered)


def verify_prepared(run: Path, *, quick: bool = False) -> dict:
    return vn_checks.verify_prepared(run, quick=quick, table=registered)


# ── One generation ─────────────────────────────────────────────────────────


class VpPhase(VoPhase):
    """VO's generation audit under this run's table and settings, with this run's proofs."""

    SCHEMA = "VP_PHASE_V1"

    def checks(self) -> Any:
        return VP

    def __init__(self, run: Path, line: str, generation: int) -> None:
        super().__init__(run, line, generation)
        # A continued run's directory holds copies of the first part's generations; they are audited where they were made.
        require(generation > vn_checks.seam(self.start, line), "made by the run's first part")
        own = read(run / "start.json")["table"][line]
        self.shape = {k: self.collect[k] for k in DEEP}
        self.RESIGN_AT = self.collect["resign_threshold"]
        self.deeper = bool(own["collect"])
        self.mix = mix_wanted(line, own)
        self.value_target: dict = {}
        # What the proofs judge by: a later run's phase sets its line's own limits, its band of evaluator calls, and whether the
        # line must train on another value target than the control.
        self.limits: Any = v
        self.band: tuple[float, float] | None = None
        self.apart = bool(self.mix)

    def revision_of(self, s: dict, generation: int) -> str:
        first_part = vn_checks.fork(s, self.line) < generation <= vn_checks.seam(s, self.line)
        return s["predecessor"]["revision"] if first_part else super().revision_of(s, generation)

    def start_of(self, generation: int) -> str:
        start: dict = self.start
        first_part = generation <= vn_checks.seam(start, self.line)
        return start["predecessor"]["start_sha256"] if first_part else super().start_of(generation)

    def collect_check(self) -> dict:
        games = super().collect_check()
        again = vp_continue.same_games(self.d, self.start, self.line, self.g)
        if again is not None:
            self.collected["replayed"] = again
        return games

    def search_shown(self, stats: dict, fork_stats: dict, topk: int) -> dict:
        d = self.d / "collect"
        roots = [vo_search._visits(x) for x in vp_proofs._shards(d)]  # read once for the two proofs that need them
        visits = vp_proofs.visits_shown(self.line, d, self.collect["sims"], self.limits, roots)  # first: the calls' refusal quotes it
        return {"visits": visits, "scale": vo_search.scale_shown(self.line, d, self.collect["q_spread_floor"]),
                "width": vo_search.width_shown(self.line, d, topk, roots),
                "calls": vp_proofs.calls_shown(self.line, stats, fork_stats, visits, deeper=self.deeper, band=self.band),
                "cache": vp_proofs.cache_shown(self.line, stats, self.collect.get("gumbel_leaf_cache_entries", 0))}

    def check_train_extra(self, s: dict) -> None:
        super().check_train_extra(s)
        self.value_target = vp_proofs.value_mix_shown(
            self.line, self.mix, s, [x / "collect" for x in (self.prev, self.d)], self.train["holdout_frac"], self.limits)
        if self.apart and self.g == vn_checks.fork(self.start, self.line) + 1:
            control = self.run / self.checks().CONTROL / f"loop/gen_{self.g:04d}"  # the control's comes first in the order
            self.value_target.update(vp_proofs.differs_from_control(self.line, self.d, control, self.limits))

    def train_check(self, games: dict) -> dict:
        out = super().train_check(games)
        out["lever"]["value_target"] = self.value_target
        return out


def check_generation(run: Path, line: str, generation: int) -> dict:
    """Recheck one sealed generation: parent, collect, train (this run's proofs included) and receipt."""
    phase = VpPhase(run, line, generation)
    phase.check_parent()
    result = phase.train_check(phase.collect_check())
    require(read(phase.d / "phase.json") == phase.receipt(None), "phase receipt")
    return result
