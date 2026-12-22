"""Run VP on a tiny net, on the CPU: a real parent lineage, then VP's own supervisor walk with the real phase code as its
child (scripts/rl_vn_phase.main under the supervisor's own arguments: the settings proof, the collect with its processes, the
collect check, the learn step, the train check, the receipt), for every line. No GPU, no Stockfish; no supervisor child is started and nothing is signalled.

Replaced, and only this: the parent's authentication (its own tests read synthetic parents), the source pin, the identity
collect, the actor's round trip of a recount, and the two functions of the oldest audit that hold the production sizes as
literals (scripts/tied_phase_checks.Phase: 3,840 games, CUDA, batch 512, 16,001,237 parameters), with the recipe and the file
list of a full-size parent; and two of the target's bounds, which a few hundred rows do not hold. Everything above them runs
as it is: the registered table's settings with their real search counts and process counts, the settings and dataclass records,
the lever checks of VK to VO, this run's proofs, the parent, seal and receipt checks.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar
from unittest.mock import patch

import pytest

from scripts import rl_vn_phase, tied_phase_checks, vm_control, vn_checks, vn_control, vo_checks, vo_search
from scripts import vp_checks, vp_continue, vp_control
from scripts import vp_values as v
from scripts.tied_prepare import files, read, sha, write

REVISION = {"sha": "d" * 40, "dirty": False}
BASE, GAMES = 2, 12  # 12 games: in one process as the parent's (A and B), in four (H)
N = {"A": 2, "B": 2, "H": 1}
LOG = "gpu_gate: rl_vp_phase: OK\nVP_ADMITTED\n"
# F's recorded recipe, at the tiny net's sizes: what the registered lines change is applied to these by the module's own code.
RECIPE = ["--games", str(GAMES), "--concurrency", "2", "--sims", "100", "--fast-sims", "16", "--full-prob", "0.5",
          "--topk", "16", "--c-scale", "1.0", "--q-spread-floor", "2.0", "--gumbel-target-batch", "64", "--max-plies", "30",
          "--rows-per-shard", "200", "--book-mix", "1.0", "--opening-sampling", "cycle", "--resign-threshold", "-0.9",
          "--temp-start", "0", "--temp-floor", "0", "--no-tree-reuse", "--search-heads-only", "--collect-procs", "1",
          "--batch-size", "16", "--lr", "0.00025", "--w-wdl", "0.25", "--holdout-frac", "0.25", "--presentations", "2",
          "--value-head-lr-mult", "0.5", "--value-game-weighting", "sqrt", "--weight-average", "ema", "--trunk-grad-probe",
          "--optimizer-state", "continue", "--reapply-optimizer-hparams", "--value-draw-source", "net",
          "--value-search-source", "survivor_q", "--no-eval", "--seed", "77"]


def parent(root: Path, mp: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Two real generations with the parent line's recipe: (the loop, the training openings)."""
    from scripts import simple_rl_loop
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_simple_rl_resume import _setup

    root = root.resolve()
    openings, model = _setup(root, mp)
    mp.setattr("chess_anti_engine.simple_rl.collect._open_stockfish", quiet_stockfish)  # _setup's cannot reach a process
    loop = root / "VO/F/loop"
    loop.parent.mkdir(parents=True)
    mp.setattr("chess_anti_engine.simple_rl.common.git_identity", lambda: dict(REVISION))
    assert simple_rl_loop.main(["run", "--run-dir", str(loop), "--openings-dir", str(openings), "--random-init",
                                "--model-config", str(model), "--generations", str(BASE), *RECIPE]) == 0
    return loop, openings / "train.jsonl"


# ── In place of the two functions with production sizes ────────────────────


def collect_check(self: Any) -> dict:
    """The manifest with every registered setting, the recorded dataclasses, and the games' own counts."""
    c = self.manifest("collect")
    tied_phase_checks.expect(c["config"], dataclasses=self.dataclasses)
    tied_phase_checks.require(c["collect_procs"] == self.PROCS == len(c["stats"]["procs"]), "processes")
    tied_phase_checks.expect(c["stats"]["resign"], threshold=self.RESIGN_AT)
    games = [json.loads(x) for x in (self.d / "collect/games.jsonl").read_text().splitlines()]
    return {"games": len(games), "rows": c["stats"]["rows"], "resigned": 90, "played_out": 100, "wrong": 1,
            "collect_wall_s": c["stats"]["wall_seconds"]}


def train_check(self: Any, games: dict) -> dict:
    """The manifest with every registered setting and the learn step's rates; then every later run's own checks."""
    t = self.manifest("train")
    s = t["summary"]
    tied_phase_checks.expect(s, window_generations=[self.g - 1, self.g], realised_w_wdl=self.w_wdl)
    self.check_rates(t, s, s["value_head_lr"], self.start["mult"])
    self.check_train_extra(s)
    return {**games, "updates": s["updates"], "probe_kl": s["probe_vs_previous"]["policy_kl_prev_to_new"], "ema_nll": 0.0,
            "ema_ce": 0.0, "train_wall_s": s["wall_seconds"], "value_ratio": s["value_head_lr"]["realised_step_ratio"]}


def calls_a_ply(stats: dict) -> float:
    """In place of the CUDA graphs' counters, which the CPU evaluator has not: about what the real nets showed."""
    return {1: 0.24, 4: 0.40}[len(stats["procs"])]  # by process count: the parent's, A's and B's; H's


def inventory(src: Path, b: int) -> dict[str, str]:
    """Every file of the generations up to ``b``, and the two of the loop: the tiny parent has no 125-step snapshot, which the
    real inventory asks for. As there, the receipt of ``b`` is not one of them."""
    return {str(rel): sha(q) for q in files(src)
            if str(rel := q.relative_to(src)) in ("probe.npz", "run_config.json")
            or (rel.parts[0].startswith("gen_") and int(rel.parts[0][4:]) <= b and str(rel) != f"gen_{b:04d}/phase.json")}


@contextlib.contextmanager
def replaced(n: dict[str, int] | None = None):
    from tests.simple_rl_helpers import quiet_stockfish

    table = {k: {**x, "n": (n or N)[k]} for k, x in vp_checks.roster().items()}
    with patch.object(tied_phase_checks.Phase, "collect_check", collect_check), \
            patch.object(tied_phase_checks.Phase, "train_check", train_check), \
            patch.object(vo_checks, "recipe", lambda *a: None), patch.object(vn_checks, "inventory", inventory), \
            patch.object(vo_search, "calls_a_ply", calls_a_ply), \
            patch.object(vp_checks, "TABLE", table), patch.object(vp_checks, "N_MIN", 1), \
            patch.object(v, "DRIFT_POSITIONS", 16), \
            patch.object(v, "SURVIVOR_MIN", 0.9), patch.object(v, "FALLBACK_MAX", 0.1), \
            patch("chess_anti_engine.simple_rl.collect._open_stockfish", quiet_stockfish), \
            patch("chess_anti_engine.simple_rl.common.git_identity", lambda: dict(REVISION)):
        yield


@contextlib.contextmanager
def opened(n: dict[str, int] | None = None) -> Generator[pytest.MonkeyPatch]:
    """``replaced``, and inside it the MonkeyPatch for ``parent``, which sets two of the same names. With the MonkeyPatch outside, it
    is undone last and puts ``replaced``'s functions back for every later test of the process."""
    from chess_anti_engine.simple_rl import collect, common

    real = common.git_identity, collect._open_stockfish
    with replaced(n), pytest.MonkeyPatch.context() as mp:
        yield mp
    assert (common.git_identity, collect._open_stockfish) == real, "the tiny run leaves its stand-ins behind"


# ── The walk ───────────────────────────────────────────────────────────────


def boundary(loop: Path, train_jsonl: Path) -> dict:
    """What vp_checks.parent_boundary returns of a parent, for this one."""
    gen = loop / f"gen_{BASE:04d}"
    t = read(gen / "train/manifest.json")
    bound = {"source": "F", "vk_source": "M", "base": BASE, "loop": str(loop), "seal": "0" * 64,
             "collect_manifest": sha(gen / "collect/manifest.json"), "train_manifest": sha(gen / "train/manifest.json"),
             **{k: t["outputs"][x]["sha256"] for k, x in (("raw", "model"), ("average", "model_avg"),
                                                          ("carry", "weight_average_state"))},
             "w_wdl": 0.25, "train_jsonl": str(train_jsonl), "train_sha256": sha(train_jsonl), "syzygy": "",
             "history_ns": [], "history_lost_ns": [], "history_unrecorded": []}
    return {"kind": "VO", "run": str(loop.parents[1]), "end_sha256": "e" * 64, "decision": {}, "main_line": "F",
            "unread_arms": [], "origin": BASE, "revision": REVISION["sha"], "train_jsonl": str(train_jsonl),
            "train_sha256": sha(train_jsonl), "syzygy": "", "lines": {line: dict(bound) for line in vp_checks.TABLE}}


class SupervisorLost(BaseException):
    """The supervisor is gone: nothing after the raise runs and no record is written."""


W = TypeVar("W", bound="Walk")


class Walk:
    """VP's supervisor over the lines of ``replaced``, from the boundary ``bound``. ``child`` runs a generation; ``lost``:
    jobs in which the supervisor dies while the child is at work; ``first``: the stopped run that this one continues, whose
    directory, bank and evidence it shares, as run ``name`` at ``revision``."""

    def __init__(self, tmp: Path, bound: dict, lost: tuple[str, ...] = (), child: Any = None, *, first: Path | None = None,
                 name: str = "VP-20261221", revision: str = "d" * 40) -> None:
        tmp = tmp.resolve()
        self.run = tmp / name
        self.launched: list[str] = []
        self.a: dict = {}
        self.lost = set(lost)
        self.child = child or produce
        vsc = tmp / "VSC"
        if first is None:
            vsc.mkdir(parents=True)
            (vsc / "end.json").write_text("{}")
            (tmp / "bank").mkdir()
        permit = tmp / f"permit-{name}.json"
        write(permit, {"run": str(self.run), "bank": str(tmp / "bank"), "revision": revision, "native": {},
                       "gpu_python": "/py", "vsc": str(vsc), "parent": {},
                       **({} if first is None else {"predecessor": vp_continue.permit_entry(first)})})
        room = SimpleNamespace(total=2**50, used=0, free=2**50)
        self.patches: list[Any] = [
            # the host's free disk and memory, which a CI runner has less of than the run's floors
            patch.object(vn_control.shutil, "disk_usage", lambda path: room),
            patch.object(vn_control, "mem_available_kib", lambda: 2**40),
            patch.object(vn_control, "VSC_NAME", "VSC"), patch.object(vn_control, "VSC_END", sha(vsc / "end.json")),
            patch.object(vn_control.tc, "source", lambda a: None),
            patch.object(vn_control.tc, "verify_actor", lambda *a: None),
            patch.object(vn_control, "identity_compare", lambda si: {"same": True, "differences": []}),
            patch.object(vp_checks, "parent_boundary", lambda *a: json.loads(json.dumps(bound))),
            patch.object(vp_checks, "settings_round_trip", lambda *a: None),
            patch.object(vp_checks, "boundary_carry", lambda *a: None),
            patch.object(vp_control.Run, "launch", lambda run, *a: self.launch(run.si, *a)),
            patch.object(rl_vn_phase, "_controls", lambda run, label: None),
            patch.object(v, "DRIFT_PROBE", sha(probe) if (probe := Path(bound["lines"]["B"]["loop"]) / "probe.npz").exists() else ""),
        ]
        self.permit = permit

    def __enter__(self: W) -> W:
        for p in self.patches:
            p.start()
        self.a = vp_control.authorization(self.permit, sha(self.permit))
        return self

    def __exit__(self, *exc: object) -> None:
        for p in reversed(self.patches):
            p.stop()

    def launch(self, si: dict, request: dict, log: Path, _reserve: int, _need: int) -> dict:
        if any(os.path.lexists(p) for p in vn_control.markers(si)):  # as the real one does before it starts a child
            vm_control.halt("marker")
        label = request["label"]
        self.launched.append(label)
        wall, begin = time.time_ns(), time.monotonic_ns()
        write(self.run / "active.json", request)
        code, said = 0, ""
        if label == "I":
            done = vm_control.job_dest(self.run, {"label": "I", "kind": "identity"}) / vm_control.completion_file({"kind": "identity"})
            done.parent.mkdir(parents=True)
            done.write_text("{}")
        else:
            line, _, g = label.partition("-")
            if label in self.lost:
                self.lost.discard(label)
                (self.run / line / f"loop/gen_{int(g):04d}/collect").mkdir(parents=True)
                log.write_text(LOG)
                raise SupervisorLost
            code, said = self.child(self.run, line, int(g))
        log.write_text(said if LOG in said else LOG + said)  # a real child's log holds its gate's lines already
        (self.run / "active.json").unlink()
        return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(), "done": time.time_ns(),
                "code": code, "log": sha(log), "interrupted": None, "attempt": request["attempt"]}

    def start(self) -> int:
        si = vn_control.start(self.a, os.getpid(), time.time_ns(), time.monotonic_ns(), vm_control.boot_id())
        return vn_control.open_run(si, vp_control.canonical("run", str(self.permit), self.a["pin"]), vp_control.Run)

    def resume(self) -> int:
        start = sha(self.run / "start.json")
        return vn_control.resume(self.a, start, vp_control.canonical("resume", str(self.permit), self.a["pin"], start),
                                 vp_control.Run)

    def recount(self) -> dict:
        return vp_control.recount(self.a, sha(self.run / "end.json"))


def command(run: Path, line: str, g: int) -> list[str]:
    """The arguments the supervisor gave the child of this generation: of the open request, else of its last job record."""
    label = f"{line}-{g}"
    if (run / "active.json").exists():
        argv = read(run / "active.json")["argv"]
    else:
        argv = read(sorted((run / "jobs").glob(f"{label}_a*.json"))[-1])["request"]["argv"]
    return argv[argv.index(str(vp_control.PHASE)):]


def produce(run: Path, line: str, g: int) -> tuple[int, str]:
    """The real child's command (scripts/rl_vp_phase.py: rl_vn_phase.main with VP's checks and audit) in this process: (exit
    code, its log, with what its collect processes wrote). Replaced: the interpreter's name and the GPU gate."""
    log = run.parent / f"{line}-{g}.child.log"
    log.unlink(missing_ok=True)
    host = SimpleNamespace(**{**vars(sys), "implementation": SimpleNamespace(cache_tag="cpython-310")})
    held = [os.dup(x) for x in (1, 2)]
    with log.open("a", buffering=1) as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            for x in (1, 2):  # the collect processes inherit these
                os.dup2(f.fileno(), x)
            with patch.object(sys, "argv", command(run, line, g)), patch.object(rl_vn_phase, "sys", host):
                code = rl_vn_phase.main(vp_checks, vp_checks.VpPhase, lambda: print(LOG, end="", flush=True))
        except SystemExit as exc:
            code = int(exc.code or 0)
        finally:
            for x, old in zip((1, 2), held, strict=True):
                os.dup2(old, x)
                os.close(old)
    return code, log.read_text()
