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
import gc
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

from scripts import rl_vn_phase, tied_phase_checks, vm_checks, vm_control, vn_checks, vn_control, vo_checks, vo_search
from scripts import vp_checks, vp_continue, vp_control
from scripts import vp_values as v
from scripts.tied_prepare import read, sha, tree, write

REVISION = {"sha": "d" * 40, "dirty": False}
SECOND = "e" * 40  # the revision of a run's second part
BASE, GAMES = 2, 12  # 12 games: in one process as the parent's (A and B), in four (H)
N = {"A": 2, "B": 2, "H": 1}
EVEN = {"A": 2, "B": 2, "H": 2}  # of a run in two parts
LOG = "gpu_gate: rl_vp_phase: OK\nVP_ADMITTED\n"
FAILED = LOG + "Traceback (most recent call last):\nGameTableRefused: 1 game id(s) appear in more than one collect\n"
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
    (loop / f"gen_{BASE:04d}/phase.json").write_text("{}\n")  # the receipt, which a job writes and this loop does not. A real parent has one, and a link leaves it out of its copy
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
    return {1: 0.24, 2: 0.24, 4: 0.40}[len(stats["procs"])]  # by process count: the parent's, A's and B's; tests/test_run_players.py; H's


def inventory(src: Path, b: int) -> dict[str, str]:
    """The real inventory, which refuses a parent with a file that it does not know, but for the 125-step snapshot that a tiny net has not."""
    snapshot = f"gen_{b:04d}/train/snapshots/step_125/snapshot.json"
    outputs = {k: v for k, v in vm_checks.TRAIN.items() if not k.startswith("snapshot")}
    with patch.object(vm_checks, "TRAIN", outputs), patch.object(vm_checks, "sha", lambda p: "" if str(p).endswith(snapshot) else sha(p)):
        items = vm_checks.inventory(src, b)
    del items[snapshot]
    return items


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

    LOG = LOG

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
            said = self.sees()
        else:
            line, _, g = label.partition("-")
            if label in self.lost:
                self.lost.discard(label)
                (self.run / line / f"loop/gen_{int(g):04d}/collect").mkdir(parents=True)
                log.write_text(self.LOG)
                raise SupervisorLost
            code, said = self.child(self.run, line, int(g))
        log.write_text(said if self.LOG in said else self.LOG + said)  # a real child's log holds its gate's lines already
        (self.run / "active.json").unlink()
        return {"request": request, "wall": wall, "begin": begin, "end": time.monotonic_ns(), "done": time.time_ns(),
                "code": code, "log": sha(log), "interrupted": None, "attempt": request["attempt"]}

    def sees(self) -> str:
        """What the identity job says beside its gate's lines."""
        return ""

    def start(self) -> int:
        si = vn_control.start(self.a, os.getpid(), time.time_ns(), time.monotonic_ns(), vm_control.boot_id())
        return vn_control.open_run(si, vp_control.canonical("run", str(self.permit), self.a["pin"]), vp_control.Run)

    def resume(self) -> int:
        start = sha(self.run / "start.json")
        return vn_control.resume(self.a, start, vp_control.canonical("resume", str(self.permit), self.a["pin"], start),
                                 vp_control.Run)

    def recount(self) -> dict:
        return vp_control.recount(self.a, sha(self.run / "end.json"))


@contextlib.contextmanager
def continues(first: Path, sealed: dict[str, int], failed: str) -> Generator[None]:
    """The registered continuation, of this stopped run."""
    value: dict[str, Any] = {"run": first.name, "start_sha256": sha(first / "start.json"), "sealed": sealed, "failed": failed,
                             "as": "VP-20261222"}
    with patch.object(v, "CONTINUES", value):
        value["records_sha256"] = tree(vp_continue.records(first))
        yield


@contextlib.contextmanager
def two_parts(root: Path, mp: pytest.MonkeyPatch) -> Generator[SimpleNamespace]:
    """A sealed VP run over two directories and two revisions, inside ``replaced(EVEN)``: the first part stops in the learn step
    of A-4, the second goes on from there. The registered continuation is this one until the block ends."""
    from chess_anti_engine.simple_rl.game_weighting import GameTableRefused

    def refuses(run: Path, line: str, g: int) -> tuple[int, str]:
        if (line, g) != ("A", 4):
            return produce(run, line, g)
        with patch("chess_anti_engine.simple_rl.learn.train_generation", side_effect=GameTableRefused("one game twice")), \
                pytest.raises(GameTableRefused):
            produce(run, line, g)
        return 1, FAILED

    bound = boundary(*parent(root, mp))
    with Walk(root / "walk", bound, child=refuses) as one:
        assert one.start() == vm_control.EXIT_PAUSED
        assert one.launched == ["I", "A-3", "B-3", "H-3", "A-4"]
    gc.collect()  # the refusal's traceback holds the first supervisor's lock file open: here both live in one process
    before = {str(q): sha(q) for q in sorted(one.run.rglob("*")) if q.is_file()}
    with continues(one.run, {"A": 3, "B": 3, "H": 3}, "A-4"), \
            patch("chess_anti_engine.simple_rl.common.git_identity", lambda: {"sha": SECOND, "dirty": False}):
        two = Walk(one.run.parent, bound, first=one.run, name="VP-20261222", revision=SECOND)
        carried: list[str] = []
        real = rl_vn_phase.check_carried_diagnostics
        with two, patch.object(rl_vn_phase, "check_carried_diagnostics", lambda run, line: carried.append(line) or real(run, line)):
            code = two.start()
            assert code == 0, (two.run / "stopped.json").read_text() if (two.run / "stopped.json").exists() else code
            yield SimpleNamespace(one=one, two=two, bound=bound, end=read(two.run / "end.json"), recount=two.recount(), carried=carried,
                                  unchanged=before == {str(q): sha(q) for q in sorted(one.run.rglob("*")) if q.is_file()})


def command(run: Path, line: str, g: int, phase: Path = vp_control.PHASE) -> list[str]:
    """The arguments the supervisor gave the child of this generation: of the open request, else of its last job record."""
    label = f"{line}-{g}"
    if (run / "active.json").exists():
        argv = read(run / "active.json")["argv"]
    else:
        argv = read(sorted((run / "jobs").glob(f"{label}_a*.json"))[-1])["request"]["argv"]
    return argv[argv.index(str(phase)):]


def _vps_child() -> int:
    """scripts/rl_vp_phase.py's command: rl_vn_phase.main with VP's checks and audit."""
    return rl_vn_phase.main(vp_checks, vp_checks.VpPhase, lambda: print(LOG, end="", flush=True))


def produce(run: Path, line: str, g: int, child: Any = _vps_child, phase: Path = vp_control.PHASE) -> tuple[int, str]:
    """The real child's command in this process: (exit code, its log, with what its collect processes wrote). Replaced: the
    interpreter's name and the GPU gate."""
    log = run.parent / f"{line}-{g}.child.log"
    log.unlink(missing_ok=True)
    host = SimpleNamespace(**{**vars(sys), "implementation": SimpleNamespace(cache_tag="cpython-310")})
    held = [os.dup(x) for x in (1, 2)]
    with log.open("a", buffering=1) as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            for x in (1, 2):  # the collect processes inherit these
                os.dup2(f.fileno(), x)
            with patch.object(sys, "argv", command(run, line, g, phase)), patch.object(rl_vn_phase, "sys", host):
                code = child()
        except SystemExit as exc:
            code = int(exc.code or 0)
        finally:
            for x, old in zip((1, 2), held, strict=True):
                os.dup2(old, x)
                os.close(old)
    return code, log.read_text()
