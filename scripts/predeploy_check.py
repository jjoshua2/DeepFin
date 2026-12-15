#!/usr/bin/env python3
"""Check a deploy checkout of main before a live run restarts onto it.

Read-only against the live run. It never stops, restarts or signals a process,
and it never writes to the live checkout, the config it is given, the
checkpoint folder or the replay directory. The config is read through a
temporary copy, the strict resume runs on a temporary folder of copied
sidecars and symlinked weights, and the shared-memory check makes and removes
one 4 KiB segment of its own.

Each check prints one PASS, WARN, FAIL, INFO or SKIP line. A FAIL means the
restart would refuse or would silently change something the run depends on.
After the automatic checks it prints what can only be watched once the run is
back. The checks and why each exists are in docs/operations.md, "Pre-deploy
check".

Run it from the deploy checkout, with the interpreter train.sh uses:

    python3 scripts/predeploy_check.py \\
        --config <the yaml the restart will read> \\
        --checkpoint-dir <trial>/checkpoint_NNNNNN \\
        [--trainer-pt <file>] [--holdout-npz <file>] \\
        [--replay-dir <trial replay dir>] [--live-dir <live checkout>] \\
        [--bank-dir <bank_rolling_checkpoints.sh's BANK_DIR>]

Exit status: 0 when nothing failed, 1 when a check failed, 2 for bad arguments.

The heavy checks run in child processes with the GPU hidden
(CUDA_VISIBLE_DEVICES=), one CPU thread and ``nice -n 19``, so they can share
the machine with a training job. The strict resume loads trainer.pt on CPU and
needs roughly twice its size in memory; ``--skip-strict-resume`` leaves it out.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PASS, WARN, FAIL, INFO, SKIP = "PASS", "WARN", "FAIL", "INFO", "SKIP"
RESULT_MARKER = "PREDEPLOY_PROBE_RESULT "
THIS_FILE = Path(__file__).resolve()
DEFAULT_DEPLOY_DIR = THIS_FILE.parent.parent

# The production gate's flags (scripts/train.sh, check_c_extensions).
EXTENSION_GATE_FLAGS = (
    "--min-gcc-major",
    "15",
    "--require-production-recipe",
    "--check-symbols",
)

# Folders whose changes reach the training loop. Used only to list what a
# deploy changes; the list is informational.
PRODUCTION_PATHS = (
    "chess_anti_engine",
    "setup.py",
    "scripts/train.sh",
    "scripts/watchdog_loop.sh",
    "scripts/ratchet_loop.sh",
    "scripts/recover_stall.sh",
    "scripts/pause_window.sh",
)

AOT_SHAPES_KEY = b"DEEPFIN_CONSTANT_SHAPES_V1"  # inference.AOT_SHAPES_KEY (#1949)


@dataclass
class Result:
    status: str
    name: str
    summary: str
    details: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "name": self.name,
            "summary": self.summary,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Result:
        return cls(
            str(d["status"]),
            str(d["name"]),
            str(d["summary"]),
            [str(x) for x in d.get("details", [])],
        )


# --------------------------------------------------------------------------
# Pure decisions (unit-tested without torch)
# --------------------------------------------------------------------------


def classify_holdout(
    *,
    meta: dict[str, Any] | None,
    file_exists: bool,
    rows: int | None,
    problem: str | None,
) -> Result:
    """What a restart onto this checkout does with the checkpoint's holdout.

    Mirrors ``trainable_init._restore_from_ray_checkpoint`` and
    ``holdout_state._read_optional_holdout`` (#1950). ``problem`` is why the
    file could not be read or does not match the run (None when it read and
    matched). A checkpoint written before #1950 has no ``holdout_rows_saved``:
    the resume then never refuses, and a file it cannot use silently becomes an
    empty holdout with a new generation, so best-model selection moves to a new
    ruler. That case is a FAIL here even though the launch would succeed.
    """
    meta = meta or {}
    frozen = meta.get("holdout_frozen", False)
    gen = meta.get("holdout_generation", 0)
    state = f"frozen={frozen} generation={gen}"
    if "holdout_rows_saved" in meta:
        saved = meta["holdout_rows_saved"]
        if (
            type(saved) is not int
            or saved < 0
            or (saved == 0 and "holdout_sha256" in meta)
        ):
            return Result(
                FAIL,
                "holdout",
                f"the resume refuses: invalid holdout_rows_saved={saved!r}",
            )
        if saved == 0:
            return Result(
                PASS,
                "holdout",
                f"the checkpoint recorded an empty holdout; it refills after the restart ({state})",
            )
        if not file_exists:
            return Result(
                FAIL,
                "holdout",
                f"the resume refuses: trial_meta.json records {saved} rows but holdout.npz is missing",
            )
        if problem:
            return Result(
                FAIL,
                "holdout",
                f"the resume refuses: holdout.npz does not verify ({problem})",
            )
        return Result(
            PASS,
            "holdout",
            f"{rows} rows verified against the recorded SHA-256 and row count ({state})",
        )
    # Written before #1950: no digest, tolerant path.
    if not file_exists:
        return Result(
            WARN,
            "holdout",
            "no holdout.npz: the restart starts an empty holdout and a new generation "
            "(best-model comparisons restart on a new ruler)",
        )
    if problem:
        return Result(
            FAIL,
            "holdout",
            f"holdout.npz cannot be used ({problem}). The launch would NOT refuse: it would "
            "silently start an empty holdout with a new generation",
        )
    return Result(
        PASS,
        "holdout",
        f"{rows} rows load (checkpoint predates #1950, so no digest to verify; "
        f"the next checkpoint records one) ({state})",
    )


def classify_strict_resume(returncode: int, output: str) -> Result:
    """Map ``scripts/strict_resume.py``'s documented exit statuses."""
    tail = [line for line in output.strip().splitlines() if line.strip()][-12:]
    if returncode == 0:
        warn = [line for line in tail if line.startswith("WARNING")]
        status = WARN if warn else PASS
        summary = "the checkpoint restores on this checkout" + (
            " (with warnings)" if warn else ""
        )
        return Result(status, "strict-resume", summary, tail)
    if returncode == 3:
        return Result(FAIL, "strict-resume", "the resume refuses this checkpoint", tail)
    if returncode == 4:
        return Result(
            FAIL,
            "strict-resume",
            "the replay directory does not match the checkpoint's record",
            tail,
        )
    return Result(
        FAIL,
        "strict-resume",
        f"strict_resume.py itself failed (exit {returncode}); read its output",
        tail,
    )


def diff_realized(
    live: dict[str, Any], deploy: dict[str, Any], *, limit: int = 25
) -> list[str]:
    """Keys of the flattened config whose value differs between live code and
    the deploy checkout for the same YAML."""
    changed = sorted(k for k in set(live) & set(deploy) if live[k] != deploy[k])
    lines = [f"{k}: live={live[k]!r} -> deploy={deploy[k]!r}" for k in changed[:limit]]
    if len(changed) > limit:
        lines.append(f"... and {len(changed) - limit} more")
    only_live = sorted(set(live) - set(deploy))
    if only_live:
        lines.append(f"only live code realizes: {', '.join(only_live[:limit])}")
    return lines


def scan_aot_package(path: Path) -> bool | None:
    """True when a .pt2 package carries the #1949 shape metadata, False when it
    does not, None when it cannot be read as a zip."""
    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                with zf.open(info) as fh:
                    tail = b""
                    while chunk := fh.read(1 << 20):
                        if AOT_SHAPES_KEY in tail + chunk:
                            return True
                        tail = chunk[-len(AOT_SHAPES_KEY) :]
    except (OSError, zipfile.BadZipFile):
        return None
    return False


def check_aot_dir(aot_dir: str, deploy_dir: Path) -> Result:
    if not aot_dir:
        return Result(
            SKIP,
            "aot-packages",
            "AOT inference is off in this config (distributed_inference_aot_dir is empty)",
        )
    root = Path(aot_dir) if Path(aot_dir).is_absolute() else deploy_dir / aot_dir
    pkgs = sorted(root.glob("*.pt2")) if root.is_dir() else []
    if not pkgs:
        return Result(
            FAIL,
            "aot-packages",
            f"AOT is on but {root} holds no .pt2 packages (the broker would refuse to start)",
        )
    legacy, unreadable = [], []
    for p in pkgs:
        found = scan_aot_package(p)
        if found is None:
            unreadable.append(p.name)
        elif not found:
            legacy.append(p.name)
    if unreadable:
        return Result(
            FAIL,
            "aot-packages",
            f"cannot read {len(unreadable)} package(s) as zip files",
            unreadable[:10],
        )
    if legacy:
        return Result(
            WARN,
            "aot-packages",
            f"{len(legacy)} of {len(pkgs)} packages predate #1949 (no shape metadata). They still load, "
            "with a 'lack compiled shapes' warning; rebuild with scripts/build_aot_packages.py "
            "to check shapes on the first bind",
            legacy[:10],
        )
    return Result(
        PASS, "aot-packages", f"all {len(pkgs)} packages carry shape metadata"
    )


def is_live_checkout(root: Path, live_dir: Path | None) -> bool:
    """check_c_extensions_fresh.is_live_checkout, plus the --live-dir given here."""
    if live_dir is not None:
        try:
            if root.resolve() == live_dir.resolve():
                return True
        except OSError:
            pass
    spec = importlib.util.spec_from_file_location(
        "_predeploy_ext_fresh", THIS_FILE.parent / "check_c_extensions_fresh.py"
    )
    if spec is None or spec.loader is None:
        return False
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = (
        mod  # its dataclasses resolve annotations through sys.modules
    )
    spec.loader.exec_module(mod)
    return bool(mod.is_live_checkout(root, live_dir))


def build_scratch_checkpoint(
    src: Path, dest: Path, *, trainer_pt: Path | None, holdout_npz: Path | None
) -> list[str]:
    """Copy the JSON sidecars of *src* into *dest* and symlink everything else,
    so nothing that reads *dest* can change *src*. Returns notes."""
    notes = []
    dest.mkdir(parents=True, exist_ok=True)
    overrides = {"trainer.pt": trainer_pt, "holdout.npz": holdout_npz}
    for entry in sorted(src.iterdir()):
        if entry.name in overrides and overrides[entry.name] is not None:
            continue
        target = dest / entry.name
        if entry.is_file() and not entry.is_symlink() and entry.suffix == ".json":
            shutil.copy2(entry, target)
        else:
            target.symlink_to(entry.resolve())
    for name, path in overrides.items():
        if path is not None:
            (dest / name).symlink_to(path.resolve())
            notes.append(f"{name} from {path}")
    return notes


# --------------------------------------------------------------------------
# Probes: run in a child process with PYTHONPATH set to one checkout
# --------------------------------------------------------------------------


def _emit(results: Sequence[Result] | dict[str, Any]) -> None:
    payload = (
        results
        if isinstance(results, dict)
        else {"results": [r.as_dict() for r in results]}
    )
    print(RESULT_MARKER + json.dumps(payload, default=repr), flush=True)


def probe_import_path(args: argparse.Namespace) -> None:
    import chess_anti_engine

    where = Path(chess_anti_engine.__file__).resolve()
    root = Path(args.code_root).resolve()
    ok = where.is_relative_to(root)
    _emit(
        [
            Result(
                PASS if ok else FAIL,
                "import-path",
                f"chess_anti_engine imports from {where.parent}"
                + (
                    ""
                    if ok
                    else f", not from {root}: an editable install or PYTHONPATH points elsewhere"
                ),
            )
        ]
    )


def probe_flatten(args: argparse.Namespace) -> None:
    """The flattened config this checkout realizes for the YAML (category (a))."""
    from chess_anti_engine.utils.config_yaml import (
        flatten_run_config_defaults,
        load_yaml_file,
    )

    try:
        flat = flatten_run_config_defaults(load_yaml_file(args.yaml_copy))
    except Exception as exc:  # the loader's refusal is the answer
        _emit({"error": f"{type(exc).__name__}: {exc}"})
        return
    _emit({"flat": {k: v for k, v in flat.items() if not k.startswith("_")}})


def probe_launch(args: argparse.Namespace) -> None:
    """run.main() up to run_tune, then the trial's own config checks.

    Covers the loader (category (a)), run.py's validate_config and transport
    checks, the C-core gate, TrialConfig.from_dict (category (b)) and the
    dead-key refusal (category (d)). run_tune is replaced by a capture, so no
    server, broker, worker or trial starts.
    """
    results: list[Result] = []
    import chess_anti_engine.tune.harness as harness
    from chess_anti_engine import run as run_mod

    captured: dict[str, Any] = {}

    def _capture(*, base_config: dict, **_kw: Any) -> None:
        captured.update(base_config)

    real_run_tune = harness.run_tune
    harness.run_tune = _capture  # type: ignore[assignment]
    argv = sys.argv
    sys.argv = ["chess_anti_engine.run", "--config", args.yaml_copy, "--mode", "tune"]
    try:
        run_mod.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            results.append(
                Result(
                    FAIL, "config-launch", f"the launch refuses this config: {exc.code}"
                )
            )
    except Exception as exc:
        results.append(
            Result(
                FAIL,
                "config-launch",
                f"the launch refuses this config: {type(exc).__name__}: {exc}",
            )
        )
    finally:
        sys.argv = argv
        harness.run_tune = real_run_tune  # type: ignore[assignment]
    if not captured:
        if not results:
            results.append(
                Result(
                    FAIL,
                    "config-launch",
                    "run.main() returned without reaching run_tune",
                )
            )
        _emit(results)
        return
    results.append(
        Result(
            PASS,
            "config-launch",
            "the YAML passes the loader, run.py's validation and the C-core gate",
        )
    )

    from chess_anti_engine.tune.trainable_config_ops import dead_config_key_violations
    from chess_anti_engine.tune.trial_config import TrialConfig

    try:
        TrialConfig.from_dict(captured)
        results.append(
            Result(
                PASS,
                "config-trial",
                "TrialConfig.from_dict accepts the realized config",
            )
        )
    except Exception as exc:
        results.append(
            Result(
                FAIL,
                "config-trial",
                f"the trial would die at start: {type(exc).__name__}: {exc}",
            )
        )
    bad = list(dead_config_key_violations(captured))
    if bad:
        results.append(
            Result(
                FAIL,
                "config-dead-keys",
                "dead keys with non-inert values refuse at restart",
                [f"{k}={v!r} (inert: {inert!r})" for k, v, inert in bad],
            )
        )
    else:
        results.append(
            Result(PASS, "config-dead-keys", "no dead key carries a live value")
        )
    broker = bool(captured.get("distributed_inference_broker_enabled", False))
    _emit(
        {
            "results": [r.as_dict() for r in results],
            "aot_dir": str(captured.get("distributed_inference_aot_dir") or ""),
            "broker_enabled": broker,
            "sf_pid_enabled": bool(captured.get("sf_pid_enabled", True)),
        }
    )


def probe_checkpoint(args: argparse.Namespace) -> None:
    """Sidecars, holdout (#1950) and PID state (#1955) of the checkpoint."""
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.moves.encode import policy_size_for_encoding
    from chess_anti_engine.tune.holdout_state import read_holdout_arrays
    from chess_anti_engine.tune.trainable import (
        PID_RESUME_REQUIRED_KEYS,
        _insane_pid_values,
    )
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import (
        flatten_run_config_defaults,
        load_yaml_file,
    )

    ckpt = Path(args.checkpoint_dir)
    config = flatten_run_config_defaults(load_yaml_file(args.yaml_copy))
    tc = TrialConfig.from_dict(config)
    results: list[Result] = []

    trainer_pt = Path(args.trainer_pt) if args.trainer_pt else ckpt / "trainer.pt"
    missing = [
        str(p)
        for p in (trainer_pt, ckpt / "trial_meta.json", ckpt / "rng_state.json")
        if not p.is_file()
    ]
    if missing:
        results.append(
            Result(
                FAIL,
                "checkpoint-files",
                "the resume refuses: required files are missing",
                missing,
            )
        )
    else:
        results.append(
            Result(
                PASS,
                "checkpoint-files",
                f"trainer.pt ({trainer_pt.stat().st_size:,} B) and sidecars present",
            )
        )

    meta: dict[str, Any] | None = None
    try:
        loaded = json.loads((ckpt / "trial_meta.json").read_text(encoding="utf-8"))
        meta = loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        meta = None
    holdout = Path(args.holdout_npz) if args.holdout_npz else ckpt / "holdout.npz"
    rows, problem = None, None
    if holdout.is_file():
        try:
            arrs = read_holdout_arrays(holdout, meta or {})
            rows = int(arrs["x"].shape[0])
            planes, width = int(arrs["x"].shape[1]), int(arrs["policy_target"].shape[1])
            want_planes = input_plane_count(tc.input_extra_features)
            want_width = policy_size_for_encoding(tc.policy_encoding)
            if planes != want_planes or width != want_width:
                problem = f"{planes} planes / policy {width}, but the config needs {want_planes} / {want_width}"
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
    results.append(
        classify_holdout(
            meta=meta, file_exists=holdout.is_file(), rows=rows, problem=problem
        )
    )

    pid_path = ckpt / "pid_state.json"
    if not bool(config.get("sf_pid_enabled", True)):
        results.append(Result(SKIP, "pid-state", "the PID is off in this config"))
    elif not pid_path.is_file():
        results.append(
            Result(FAIL, "pid-state", "the resume refuses: pid_state.json is missing")
        )
    else:
        try:
            state = json.loads(pid_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("not a JSON object")
            problems = [
                f"missing {k}" for k in PID_RESUME_REQUIRED_KEYS if k not in state
            ]
            problems += _insane_pid_values(state)
        except (OSError, ValueError) as exc:
            problems = [f"unreadable: {exc}"]
            state = {}
        if problems:
            results.append(
                Result(FAIL, "pid-state", "the resume refuses this PID state", problems)
            )
        else:
            results.append(
                Result(
                    PASS,
                    "pid-state",
                    f"PID state passes the strict resume checks (nodes={state.get('nodes')} "
                    f"wdl_regret={state.get('wdl_regret')} ema_winrate={state.get('ema_winrate')})",
                )
            )
    _emit(results)


def probe_shm(_args: argparse.Namespace) -> None:
    """The #1949 broker-slot attach on this interpreter: a client's close must
    leave the broker's segment in place."""
    from multiprocessing.shared_memory import SharedMemory

    from chess_anti_engine.inference import _attach_slot

    name = f"deepfin_predeploy_{os.getpid()}"
    owner = SharedMemory(name=name, create=True, size=4096)
    try:
        owner.buf[0] = 42
        client = _attach_slot(name=name)
        seen = client.buf[0]
        client.close()
        again = SharedMemory(name=name, create=False)
        survived = again.buf[0] == 42
        again.close()
        path = (
            "track=False" if sys.version_info >= (3, 13) else "untracked POSIX mapping"
        )
        ok = seen == 42 and survived
        _emit(
            [
                Result(
                    PASS if ok else FAIL,
                    "shm-attach",
                    f"Python {platform.python_version()}: a client attach ({path}) reads the slot and its close "
                    + (
                        "leaves the segment in place"
                        if ok
                        else "does not behave as the broker needs"
                    ),
                )
            ]
        )
    finally:
        owner.close()
        owner.unlink()


def probe_bank(args: argparse.Namespace) -> None:
    """The rolling checkpoint bank is the newest recovery copy before a deploy;
    loop_health's own staleness rule says whether it is still being made."""
    from scripts.loop_health import bank_staleness_alerts

    alerts = bank_staleness_alerts(Path(args.bank_dir), float(args.bank_max_age_min))
    if alerts:
        _emit(
            [
                Result(
                    FAIL,
                    "checkpoint-bank",
                    "the rolling checkpoint bank is stale or empty",
                    alerts,
                )
            ]
        )
    else:
        _emit(
            [
                Result(
                    PASS,
                    "checkpoint-bank",
                    f"the bank's newest copy is under {args.bank_max_age_min:g} min old",
                )
            ]
        )


PROBES: dict[str, Callable[[argparse.Namespace], None]] = {
    "bank": probe_bank,
    "import-path": probe_import_path,
    "flatten": probe_flatten,
    "launch": probe_launch,
    "checkpoint": probe_checkpoint,
    "shm": probe_shm,
}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


@dataclass
class Runner:
    python: str
    deploy_dir: Path
    nice: bool = True

    def env(self, code_root: Path) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(code_root),
            }
        )
        return env

    def cmd(self, argv: Sequence[str]) -> list[str]:
        prefix = ["nice", "-n", "19"] if self.nice and shutil.which("nice") else []
        return [*prefix, self.python, *argv]

    def run(
        self, argv: Sequence[str], *, code_root: Path, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.cmd(argv),
            cwd=code_root,
            env=self.env(code_root),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )

    def probe(
        self,
        name: str,
        extra: Sequence[str],
        *,
        code_root: Path | None = None,
        timeout: float = 900,
    ) -> tuple[dict[str, Any] | None, str]:
        root = code_root or self.deploy_dir
        argv = [str(THIS_FILE), "--probe", name, "--code-root", str(root), *extra]
        try:
            proc = self.run(argv, code_root=root, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, f"timed out after {timeout:.0f} s"
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(RESULT_MARKER):
                return json.loads(line[len(RESULT_MARKER) :]), proc.stdout
        return None, proc.stdout


def _tail(text: str, n: int = 8) -> list[str]:
    return [line for line in text.strip().splitlines() if line.strip()][-n:]


def _probe_results(
    payload: dict[str, Any] | None, output: str, name: str
) -> list[Result]:
    if payload is None or "results" not in payload:
        return [
            Result(FAIL, name, "the check could not run (output below)", _tail(output))
        ]
    return [Result.from_dict(d) for d in payload["results"]]


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def check_checkout(deploy: Path, live: Path | None) -> list[Result]:
    results: list[Result] = []
    if is_live_checkout(deploy, live):
        return [
            Result(
                FAIL,
                "checkout",
                f"{deploy} is the live checkout (or an ops/live-* branch). Make a separate deploy "
                "worktree of main; never rebuild or switch the live checkout",
            )
        ]
    head = _git(deploy, "rev-parse", "HEAD")
    main = _git(deploy, "rev-parse", "--verify", "-q", "origin/main")
    dirty = _git(deploy, "status", "--porcelain", "--untracked-files=no")
    note = (
        "is origin/main"
        if head and head == main
        else "is NOT the local origin/main ref (fetch, or check the revision you mean)"
    )
    status = PASS if head and head == main and not dirty else WARN
    details = [f"modified tracked files: {len(dirty.splitlines())}"] if dirty else []
    results.append(
        Result(
            status,
            "checkout",
            f"deploy checkout {deploy} at {(head or '?')[:12]} {note}",
            details,
        )
    )
    if live is not None:
        live_head = _git(
            live, "rev-parse", "HEAD"
        )  # read-only; no status/index refresh in the live tree
        if live_head is None:
            results.append(
                Result(
                    WARN,
                    "live-revision",
                    f"cannot read the live checkout's HEAD at {live}",
                )
            )
        elif _git(deploy, "cat-file", "-e", f"{live_head}^{{commit}}") is None:
            results.append(
                Result(
                    INFO,
                    "live-revision",
                    f"live runs {live_head[:12]}, which this checkout does not have; cannot list the changes",
                )
            )
        else:
            prs = (
                _git(
                    deploy, "log", "--first-parent", "--format=%s", f"{live_head}..HEAD"
                )
                or ""
            )
            merged = sum(
                1 for s in prs.splitlines() if s.startswith("Merge pull request")
            )
            files = (
                _git(
                    deploy,
                    "diff",
                    "--name-only",
                    live_head,
                    "HEAD",
                    "--",
                    *PRODUCTION_PATHS,
                )
                or ""
            )
            changed = files.splitlines()
            results.append(
                Result(
                    INFO,
                    "live-revision",
                    f"live runs {live_head[:12]}; deploying adds {merged} merged PR(s) and changes "
                    f"{len(changed)} production file(s)",
                    changed[:30],
                )
            )
    return results


def check_extensions(runner: Runner) -> Result:
    script = runner.deploy_dir / "scripts" / "check_c_extensions_fresh.py"
    proc = runner.run(
        [str(script), "--root", str(runner.deploy_dir), *EXTENSION_GATE_FLAGS],
        code_root=runner.deploy_dir,
        timeout=600,
    )
    if proc.returncode == 0:
        return Result(
            PASS,
            "extensions",
            "native extensions are built here, current, and pass train.sh's gate",
        )
    return Result(
        FAIL,
        "extensions",
        "train.sh would refuse to start (#1947 and #1952 changed C code). Build in THIS checkout: "
        "python3 scripts/build_production_extensions.py",
        _tail(proc.stdout, 12),
    )


def check_processes() -> Result:
    """Which checkout each training-related process runs from (read-only /proc scan)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return Result(SKIP, "processes", "no /proc on this system")
    patterns = (
        "chess_anti_engine.run",
        "chess_anti_engine.worker",
        "watchdog_loop.sh",
        "ratchet_loop.sh",
        "bank_rolling_checkpoints",
    )
    found = []
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmdline = (
                (d / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace")
                .strip()
            )
            if "predeploy_check" in cmdline:
                continue
            hit = next((p for p in patterns if p in cmdline), None)
            if hit:
                found.append(f"pid {d.name} {hit} cwd={os.readlink(d / 'cwd')}")
        except OSError:
            continue
    if not found:
        return Result(
            INFO,
            "processes",
            "no training, worker, watchdog or ratchet process is running",
        )
    return Result(
        INFO,
        "processes",
        f"{len(found)} training-related process(es) running (left untouched)",
        sorted(found)[:20],
    )


def manual_checklist(broker_enabled: bool | None) -> list[str]:
    back_off = (
        "Selfplay polling back-off (#1949): workers waiting on the inference broker now poll 1,000 times, "
        "then sleep 50 us for 100 polls, then 1 ms per poll, instead of spinning. Over the first few "
        "iterations compare the workers' 'dispatcher live stats' lines (leaf_per_s, complete_pos_s, "
        "avg_wait_ms) and the iteration wall time with the last iterations before the deploy. Lower "
        "worker CPU is expected; a clear drop in leaf_per_s or longer iterations points at the back-off."
    )
    if broker_enabled is False:
        back_off += " (This config has the broker off, so the change does not apply.)"
    return [
        back_off,
        (
            "Restart order (docs/operations.md): restart watchdog_loop.sh before ratchet_loop.sh, between "
            "ratchet polls, and prove each from its own log line, not its pid."
        ),
        (
            "Holdout (#1950): the trial log's '[trial] holdout init: restored_rows=N ... generation=G' line "
            "should show the rows and generation this check reported."
        ),
        (
            "Extensions: after launch, every training pid's /proc/<pid>/maps should name this checkout's "
            "_mcts_tree .so, not the live checkout's."
        ),
        (
            "Replay report (#1951): status.csv gains replay_rows_by_syzygy_outcome_mode. Shards that predate "
            "the outcome-mode field count as legacy_none; new rows should carry the configured mode."
        ),
        (
            "Run record Confounds line: #1947 ends bishop-only dead draws earlier in self-play and search, a small "
            "data-affecting change. #1948 changes emergency easing only for PID settings unlike pbt2_small's "
            "(its PR shows no difference on pbt2_small's settings)."
        ),
        (
            "UCI engine only (#1954), not the training loop: scripts/uci_prewarm.py now fails when the engine "
            "hangs on quit (30 s), stops early, exits with an error, reports degraded or fallback mode or "
            "returns no move. A prewarm failure is now a real engine problem to read, not noise. Run it only "
            "on an idle GPU."
        ),
    ]


def _report(results: Sequence[Result], checklist: Sequence[str]) -> int:
    width = max(len(r.name) for r in results) if results else 10
    for r in results:
        print(f"{r.status:<4}  {r.name:<{width}}  {r.summary}")
        for d in r.details:
            print(f"{'':<4}  {'':<{width}}    {d}")
    counts = {
        s: sum(1 for r in results if r.status == s)
        for s in (PASS, WARN, FAIL, INFO, SKIP)
    }
    print()
    print(", ".join(f"{n} {s.lower()}" for s, n in counts.items() if n))
    if counts[FAIL]:
        print("NOT READY: fix every FAIL line before deploying.")
    elif counts[WARN]:
        print("No failures. Read each WARN line before deploying.")
    else:
        print("No failures or warnings.")
    if checklist:
        print()
        print("Watch after the restart (cannot be checked beforehand):")
        for i, item in enumerate(checklist, 1):
            print(f"  {i}. {item}")
    return 1 if counts[FAIL] else 0


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--config",
        type=Path,
        help="the YAML the restart will read (read through a temporary copy)",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="the checkpoint folder the restart resumes from",
    )
    p.add_argument(
        "--trainer-pt",
        type=Path,
        help="trainer.pt when it lives outside the checkpoint folder",
    )
    p.add_argument(
        "--holdout-npz",
        type=Path,
        help="holdout.npz when it lives outside the checkpoint folder",
    )
    p.add_argument(
        "--replay-dir",
        type=Path,
        help="the trial's replay directory, for strict_resume's read-only check",
    )
    p.add_argument(
        "--live-dir",
        type=Path,
        help="the live checkout (only its HEAD and its code are read)",
    )
    p.add_argument(
        "--deploy-dir",
        type=Path,
        default=DEFAULT_DEPLOY_DIR,
        help="the deploy checkout (default: this one)",
    )
    p.add_argument(
        "--python",
        default="python3",
        help="the interpreter train.sh uses (default: python3)",
    )
    p.add_argument(
        "--bank-dir",
        type=Path,
        help="bank_rolling_checkpoints.sh's BANK_DIR, to check that its newest copy is recent",
    )
    p.add_argument(
        "--bank-max-age-min",
        type=float,
        default=400.0,
        help="oldest acceptable bank copy, in minutes (default 400, as in loop_health's example)",
    )
    p.add_argument(
        "--skip-strict-resume",
        action="store_true",
        help="leave out the CPU strict resume",
    )
    p.add_argument("--no-nice", action="store_true", help=argparse.SUPPRESS)
    # Internal: run one probe in this process (used by the child processes).
    p.add_argument("--probe", choices=sorted(PROBES), help=argparse.SUPPRESS)
    p.add_argument("--code-root", help=argparse.SUPPRESS)
    p.add_argument("--yaml-copy", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.probe is None:
        if args.config is None:
            p.error("--config is required")
        for opt in (
            "config",
            "checkpoint_dir",
            "trainer_pt",
            "holdout_npz",
            "replay_dir",
            "live_dir",
            "deploy_dir",
            "bank_dir",
        ):
            val = getattr(args, opt)
            if val is not None and not val.exists():
                p.error(f"--{opt.replace('_', '-')} {val} does not exist")
        if args.checkpoint_dir is None and (
            args.trainer_pt or args.holdout_npz or args.replay_dir
        ):
            p.error(
                "--trainer-pt, --holdout-npz and --replay-dir need --checkpoint-dir"
            )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    if args.probe:
        PROBES[args.probe](args)
        return 0

    deploy = args.deploy_dir.resolve()
    runner = Runner(args.python, deploy, nice=not args.no_nice)
    print(f"DeepFin pre-deploy check: deploy checkout {deploy}, config {args.config}")
    print("Read-only: nothing is stopped, restarted or written in the live run.\n")

    results = check_checkout(deploy, args.live_dir)
    if results[0].status == FAIL:
        return _report(results, [])

    with tempfile.TemporaryDirectory(prefix="predeploy_") as tmp_s:
        tmp = Path(tmp_s)
        yaml_copy = tmp / "config.yaml"
        shutil.copyfile(args.config, yaml_copy)
        yarg = ["--yaml-copy", str(yaml_copy)]

        payload, out = runner.probe("import-path", [])
        results += _probe_results(payload, out, "import-path")
        results.append(check_extensions(runner))

        payload, out = runner.probe("launch", yarg)
        results += _probe_results(payload, out, "config-launch")
        launch = payload or {}

        if args.live_dir is not None:
            live_flat, live_out = runner.probe(
                "flatten", yarg, code_root=args.live_dir.resolve(), timeout=300
            )
            deploy_flat, deploy_out = runner.probe("flatten", yarg, timeout=300)
            if (
                live_flat is None
                or deploy_flat is None
                or "error" in (deploy_flat or {})
            ):
                results.append(
                    Result(
                        SKIP,
                        "config-diff",
                        "could not flatten the config on both checkouts",
                        _tail(live_out if live_flat is None else deploy_out, 4),
                    )
                )
            elif "error" in live_flat:
                results.append(
                    Result(
                        WARN,
                        "config-diff",
                        "live code refuses this YAML, so a rollback onto live code needs the original YAML",
                        [live_flat["error"]],
                    )
                )
            else:
                diff = diff_realized(live_flat["flat"], deploy_flat["flat"])
                results.append(
                    Result(
                        WARN if diff else PASS,
                        "config-diff",
                        "the restart changes these realized values"
                        if diff
                        else "the YAML realizes the same values on live code and on this checkout",
                        diff,
                    )
                )

        results.append(check_aot_dir(str(launch.get("aot_dir", "")), deploy))

        payload, out = runner.probe("shm", [])
        results += _probe_results(payload, out, "shm-attach")

        if args.checkpoint_dir is not None:
            ck = ["--checkpoint-dir", str(args.checkpoint_dir.resolve())]
            if args.trainer_pt:
                ck += ["--trainer-pt", str(args.trainer_pt.resolve())]
            if args.holdout_npz:
                ck += ["--holdout-npz", str(args.holdout_npz.resolve())]
            payload, out = runner.probe("checkpoint", yarg + ck)
            results += _probe_results(payload, out, "checkpoint")

            if args.skip_strict_resume:
                results.append(
                    Result(SKIP, "strict-resume", "left out (--skip-strict-resume)")
                )
            else:
                scratch = tmp / "ckpt"
                notes = build_scratch_checkpoint(
                    args.checkpoint_dir.resolve(),
                    scratch,
                    trainer_pt=args.trainer_pt,
                    holdout_npz=args.holdout_npz,
                )
                argv2 = [
                    str(deploy / "scripts" / "strict_resume.py"),
                    str(scratch),
                    str(yaml_copy),
                ]
                if args.replay_dir:
                    argv2 += ["--replay-dir", str(args.replay_dir.resolve())]
                try:
                    proc = runner.run(argv2, code_root=deploy, timeout=3600)
                    r = classify_strict_resume(proc.returncode, proc.stdout)
                except subprocess.TimeoutExpired:
                    r = Result(FAIL, "strict-resume", "timed out after 3600 s")
                r.details = notes + r.details
                results.append(r)
        else:
            results.append(
                Result(
                    SKIP,
                    "checkpoint",
                    "no --checkpoint-dir: holdout, PID and resume not checked",
                )
            )

        if args.bank_dir is not None:
            payload, out = runner.probe(
                "bank",
                [
                    "--bank-dir",
                    str(args.bank_dir.resolve()),
                    "--bank-max-age-min",
                    str(args.bank_max_age_min),
                ],
                timeout=300,
            )
            results += _probe_results(payload, out, "checkpoint-bank")
        else:
            results.append(
                Result(
                    SKIP,
                    "checkpoint-bank",
                    "no --bank-dir: the rolling checkpoint bank's freshness is not checked",
                )
            )

    results.append(check_processes())
    return _report(results, manual_checklist(launch.get("broker_enabled")))


if __name__ == "__main__":
    raise SystemExit(main())
