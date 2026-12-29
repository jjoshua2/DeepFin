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

With --live-dir, the live checkout's HEAD is read with read-only git commands
and its code is imported in a child process (working directory and work_dir
both temporary) to realize the same config there; nothing in it is built,
checked out or written.

Exit status: 0 when nothing failed, 1 when a check failed, 2 for bad arguments.

The heavy checks run in child processes with the GPU hidden
(CUDA_VISIBLE_DEVICES=), one CPU thread and ``nice -n 19``, so they can share
the machine with a training job. The strict resume loads trainer.pt on CPU and
needs roughly twice its size in memory; ``--skip-strict-resume`` leaves it out.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Write no .pyc anywhere: the helper this file loads from scripts/ would
# otherwise leave one in the checkout it may be refusing as the live one.
sys.dont_write_bytecode = True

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
C_CORE_REFUSAL_EXIT_CODE = 78  # ext_check.C_CORE_REFUSAL_EXIT_CODE

# The three layers of the realized config that the config diff compares: what
# run.py hands run_tune, the trial's typed view of it, and the Trainer's
# constructor arguments.
REALIZED_LAYERS = (
    ("base_config", "base config"),
    ("trial_config", "TrialConfig"),
    ("trainer_kwargs", "Trainer kwargs"),
)
# Keys whose value names this check's temporary files or this machine, not
# the run. Both checkouts realize the config with the same temporary paths, so
# these are excluded only to keep the listing to what a restart changes.
RUN_SPECIFIC_KEYS = frozenset(
    {"_yaml_config_path", "work_dir", "device", "config", "log_dir"}
)

# After-restart watch items tied to one PR: printed only when the deploy adds
# that PR (or, without --live-dir, labelled as conditional on it).
PR_WATCH_ITEMS: dict[int, str] = {
    1949: (
        "Selfplay polling back-off (#1949): workers waiting on the inference broker poll 1,000 times, "
        "then sleep 50 us for 100 polls, then 1 ms per poll, instead of spinning. Lower worker CPU is "
        "expected. In the workers' 'broker client stats' lines, a clear drop in pos_s or "
        "complete_pos_s, a rise in roundtrip_ms, or longer iterations points at the back-off."
    ),
    1951: (
        "Replay report (#1951): status.csv gains replay_rows_by_syzygy_outcome_mode. Shards that predate "
        "the outcome-mode field count as legacy_none; new rows should carry the configured mode."
    ),
    1947: (
        "Run record Confounds line (#1947): self-play and search end as dead draws the positions with "
        "only kings and bishops where every bishop stands on squares of one colour, whatever the number "
        "of bishops (after underpromotions). Before, only one bishop a side counted. A small "
        "data-affecting change."
    ),
    1948: (
        "Run record Confounds line (#1948): emergency easing changes only for PID settings unlike "
        "pbt2_small's (its PR shows no difference on pbt2_small's settings)."
    ),
    1954: (
        "UCI engine only (#1954), not the training loop: scripts/uci_prewarm.py now fails when the engine "
        "hangs on quit (30 s), stops early, exits with an error, reports degraded or fallback mode or "
        "returns no move. A prewarm failure is now a real engine problem to read, not noise. Run it only "
        "on an idle GPU."
    ),
}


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


def _holdout_after(*, restored: int, frozen: bool, gen: int, freeze_off: bool) -> str:
    """The ``[trial] holdout init`` values a restart logs
    (``holdout_state.restored_holdout_scalars`` and the unfreeze rule of
    ``trainable_init._restore_holdout_buffer``)."""
    if restored > 0:
        return f"restored_rows={restored} frozen={bool(frozen) and not freeze_off} generation={gen}"
    return f"restored_rows=0 frozen=False generation={gen + 1}"


def classify_holdout(
    *,
    meta: dict[str, Any] | None,
    file_exists: bool,
    rows: int | None,
    problem: str | None,
    discard: str | None = None,
    freeze_off: bool = False,
    holdout_capacity: int | None = None,
) -> Result:
    """What a restart onto this checkout does with the checkpoint's holdout.

    Mirrors ``trainable_init._restore_from_ray_checkpoint``,
    ``trainable_init._restore_holdout_buffer`` and ``holdout_state`` (#1950).
    ``problem`` is why the file could not be read or does not match the run
    (None when it read and matched). ``discard`` is set when the rows verify
    but the refill (``load_holdout_rows``) drops them because the run's input
    encoding differs from the one they were written with (a deliberate
    encoding migration): the resume succeeds with an empty holdout.
    ``freeze_off``: the config's ``freeze_holdout_at`` is 0 or less, so a
    restored frozen holdout is unfrozen. ``holdout_capacity``: the run's
    ``TrialConfig.holdout_capacity``; the refill's ``add_many_arrays`` keeps
    only the newest that many rows, so that is the most it can restore.

    ``holdout_sha256`` was added by #1950; ``holdout_rows_saved`` is older, so
    a checkpoint can record the row count without a digest, and then only the
    count and shape are verified. A checkpoint with neither (an older one
    still) never refuses on resume: a file it cannot use silently becomes an
    empty holdout. Whenever a resume restores no rows, it unfreezes the
    holdout and advances the generation (``restored_holdout_scalars``), so
    best-model selection moves to a new ruler. The unusable-file case is a
    FAIL here even though the launch would succeed. Each summary ends with the
    values the restart's ``holdout init`` line should show.

    ``holdout_generation`` goes through ``int()``, as
    ``_apply_restored_holdout_scalars`` does; a value it rejects crashes the
    resume after the refusal checks, so it is a FAIL unless one of those
    refuses first.
    """
    meta = meta or {}
    result = _classify_holdout(
        meta=meta,
        file_exists=file_exists,
        rows=rows,
        problem=problem,
        discard=discard,
        freeze_off=freeze_off,
        holdout_capacity=holdout_capacity,
    )
    if result.status != FAIL and _holdout_generation(meta) is None:
        return Result(
            FAIL,
            "holdout",
            "the resume crashes: holdout_generation="
            f"{meta.get('holdout_generation')!r} in trial_meta.json is not an integer "
            "(_apply_restored_holdout_scalars calls int() on it)",
        )
    return result


def _holdout_generation(meta: dict[str, Any]) -> int | None:
    """``int(meta.get("holdout_generation", 0))`` as the resume computes it,
    or None where that raises."""
    try:
        return int(meta.get("holdout_generation", 0))
    except (TypeError, ValueError, OverflowError):
        return None


def _classify_holdout(
    *,
    meta: dict[str, Any],
    file_exists: bool,
    rows: int | None,
    problem: str | None,
    discard: str | None,
    freeze_off: bool,
    holdout_capacity: int | None,
) -> Result:
    frozen = bool(meta.get("holdout_frozen", False))
    gen_raw = meta.get("holdout_generation", 0)
    gen = _holdout_generation(meta) or 0
    state = f"checkpoint: frozen={frozen} generation={gen_raw!r}"

    def after(restored: int) -> str:
        note = ""
        if holdout_capacity is not None and restored > max(holdout_capacity, 0):
            note = (
                f"; holdout_capacity={holdout_capacity} keeps the newest "
                f"{max(holdout_capacity, 0)} of the {restored} rows"
            )
            restored = max(holdout_capacity, 0)
        return (
            f"({state}{note}; the restart should log "
            f"{_holdout_after(restored=restored, frozen=frozen, gen=gen, freeze_off=freeze_off)})"
        )

    lost = (
        "the restart starts an empty holdout and advances the generation, so best-model "
        "comparisons restart on a new ruler"
    )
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
                "the checkpoint recorded an empty holdout, so no rows are lost; it refills after "
                f"the restart, which advances the generation as for any resume with no rows {after(0)}",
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
        if discard:
            return Result(
                WARN,
                "holdout",
                f"{rows} rows verify, but this run's encoding differs ({discard}): the refill "
                f"discards them and {lost} {after(0)}",
            )
        verified = (
            "against the recorded SHA-256 and row count"
            if "holdout_sha256" in meta
            else "against the recorded row count and the run's shapes; no SHA-256 "
            "recorded (written before #1950)"
        )
        return Result(
            PASS, "holdout", f"{rows} rows verified {verified} {after(rows or 0)}"
        )
    if "holdout_sha256" in meta:
        # trainable_init reads a missing count as 0, and a digest with 0 rows
        # is invalid metadata.
        return Result(
            FAIL,
            "holdout",
            "the resume refuses: trial_meta.json records holdout_sha256 but no "
            "holdout_rows_saved",
        )
    # An older checkpoint with no holdout marker: the tolerant path.
    if not file_exists:
        return Result(
            WARN,
            "holdout",
            f"no holdout.npz (an older checkpoint with no holdout marker): {lost} {after(0)}",
        )
    if problem:
        return Result(
            FAIL,
            "holdout",
            f"holdout.npz cannot be used ({problem}). The launch would NOT refuse: {lost} "
            f"{after(0)}",
        )
    if discard:
        return Result(
            WARN,
            "holdout",
            f"{rows} rows load, but this run's encoding differs ({discard}): the refill "
            f"discards them and {lost} {after(0)}",
        )
    return Result(
        PASS,
        "holdout",
        f"{rows} rows load (an older checkpoint with no holdout marker, so no row count "
        f"or digest to verify; the next checkpoint records both) {after(rows or 0)}",
    )


def override_mismatch(restart_path: Path, override: Path) -> str | None:
    """Why the file the restart reads (*restart_path*) is not the *override*
    the checks read, or None when they are the same file or the same bytes.
    Compares identity, then size, then SHA-256 with bounded reads."""
    import hashlib

    try:
        if os.path.samefile(restart_path, override):
            return None
        a, b = restart_path.stat().st_size, override.stat().st_size
        if a != b:
            return f"{restart_path} ({a:,} B) differs in size from {override} ({b:,} B)"
        digests = []
        for path in (restart_path, override):
            h = hashlib.sha256()
            with path.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
            digests.append(h.hexdigest())
    except OSError as exc:
        return f"cannot compare {restart_path} with {override}: {exc}"
    if digests[0] != digests[1]:
        return f"{restart_path} and {override} have the same size but different SHA-256"
    return None


# trainable_init._check_resume_load_report's line for a CPU resume of a
# checkpoint written on CUDA. strict_resume.py always restores on CPU, so a
# GPU run's checkpoint always prints it; the GPU restart restores those states.
CPU_RESUME_CUDA_SKIPPED = "the recorded CUDA generator states were skipped"


def classify_strict_resume(returncode: int, output: str) -> Result:
    """Map ``scripts/strict_resume.py``'s documented exit statuses."""
    lines = [line for line in output.strip().splitlines() if line.strip()]
    tail = lines[-12:]
    if returncode == 0:
        # A WARNING can come before the last lines (log records, replay notes).
        # The CPU-resume note is expected here, so it is kept but does not warn.
        warn = [line for line in lines if "WARNING" in line]
        real = [line for line in warn if CPU_RESUME_CUDA_SKIPPED not in line]
        status = WARN if real else PASS
        summary = "the checkpoint restores on this checkout" + (
            f" ({len(real)} warning line(s))" if real else ""
        )
        details = [line for line in warn if line not in tail][:20] + tail
        return Result(status, "strict-resume", summary, details)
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


def _canon(value: Any) -> str:
    """One comparable spelling of a JSON value (NaN equals NaN here)."""
    return json.dumps(value, sort_keys=True, default=repr)


def _short(value: Any, width: int = 100) -> str:
    text = _canon(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def diff_realized(
    live: dict[str, Any], deploy: dict[str, Any], *, limit: int = 25
) -> list[str]:
    """One layer of the realized config, live code against the deploy
    checkout, for the same YAML. Lists changed values, then keys only one side
    realizes, each with its value; run-specific keys are left out."""
    keys_live = set(live) - RUN_SPECIFIC_KEYS
    keys_deploy = set(deploy) - RUN_SPECIFIC_KEYS
    changed = sorted(
        k for k in keys_live & keys_deploy if _canon(live[k]) != _canon(deploy[k])
    )
    entries = [
        f"{k}: live={_short(live[k])} -> deploy={_short(deploy[k])}" for k in changed
    ]
    entries += [
        f"{k}: only the deploy realizes it (={_short(deploy[k])})"
        for k in sorted(keys_deploy - keys_live)
    ]
    entries += [
        f"{k}: only live code realizes it (={_short(live[k])})"
        for k in sorted(keys_live - keys_deploy)
    ]
    lines = entries[:limit]
    if len(entries) > limit:
        lines.append(f"... and {len(entries) - limit} more")
    return lines


def diff_realized_layers(
    live: dict[str, Any], deploy: dict[str, Any], *, limit: int = 25
) -> tuple[list[str], list[str]]:
    """Diff every layer in :data:`REALIZED_LAYERS`. Returns (differences,
    problems): a layer one side could not realize is a problem, not a diff."""
    lines: list[str] = []
    problems: list[str] = []
    for key, label in REALIZED_LAYERS:
        a, b = live.get(key), deploy.get(key)
        if not isinstance(a, dict) or not isinstance(b, dict):
            for side, layer, errors in (
                ("live code", a, live),
                ("the deploy", b, deploy),
            ):
                if not isinstance(layer, dict):
                    why = errors.get("errors", {}).get(key, "not realized")
                    problems.append(f"{label}: {side} could not realize it ({why})")
            continue
        lines += [f"[{label}] {line}" for line in diff_realized(a, b, limit=limit)]
    return lines, problems


def scan_aot_package(path: Path) -> bool | None:
    """True when a .pt2 package carries the #1949 shape metadata, False when it
    does not, None when it cannot be read as a zip (a corrupt member, an
    unsupported compression method or an encrypted member included)."""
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
    except (
        OSError,
        zipfile.BadZipFile,
        zlib.error,
        NotImplementedError,
        RuntimeError,
    ):
        return None
    return False


# The two AOT routes (distributed_runtime._AOT_DIR_KEYS): the broker's and the
# workers' own (``worker --aot-dir``), with who refuses when packages are missing.
AOT_DIR_KEYS = (
    ("distributed_inference_aot_dir", "the broker"),
    ("distributed_worker_aot_dir", "the workers"),
)


def check_aot_dir(
    aot_dir: str | None,
    deploy_dir: Path,
    *,
    key: str = "distributed_inference_aot_dir",
    who: str = "the broker",
) -> Result:
    if aot_dir is None:
        return Result(
            SKIP,
            "aot-packages",
            "not known: the launch check did not complete, so the config's AOT setting was not read",
        )
    if not aot_dir:
        return Result(
            SKIP,
            "aot-packages",
            f"AOT inference is off in this config ({key} is empty)",
        )
    root = Path(aot_dir) if Path(aot_dir).is_absolute() else deploy_dir / aot_dir
    # inference.load_aot_packages loads only chess_b{N}.pt2 (aot_package_filename).
    pkgs = sorted(root.glob("chess_b*.pt2")) if root.is_dir() else []
    if not pkgs:
        return Result(
            FAIL,
            "aot-packages",
            f"{key} is set but {root} holds no chess_b*.pt2 packages ({who} would refuse to start)",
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
            f"{key}: cannot read {len(unreadable)} package(s) as zip files",
            unreadable[:10],
        )
    if legacy:
        return Result(
            WARN,
            "aot-packages",
            f"{key}: {len(legacy)} of {len(pkgs)} packages predate #1949 (no shape metadata). They "
            "still load, with a 'lack compiled shapes' warning; rebuild with "
            "scripts/build_aot_packages.py to check shapes on the first bind",
            legacy[:10],
        )
    return Result(
        PASS, "aot-packages", f"{key}: all {len(pkgs)} packages carry shape metadata"
    )


def check_aot_dirs(
    aot_dirs: Mapping[str, str] | None,
    deploy_dir: Path,
    *,
    worker_threaded: bool,
    broker_enabled: bool | None = None,
) -> list[Result]:
    """:func:`check_aot_dir` for each AOT route the config turns on. A worker
    AOT dir is ignored when the workers run threaded (distributed_runtime
    drops it with a warning), and unused when the broker is on (a worker with
    a broker client builds no local evaluator), so it is not checked then. The
    broker's dir is
    read only by ``distributed_runtime._launch_inference_broker``, so it is
    not checked when the broker is known to be off (``broker_enabled`` False;
    None, unknown, checks it)."""
    if aot_dirs is None:
        return [check_aot_dir(None, deploy_dir)]
    configured = {k: str(aot_dirs.get(k) or "").strip() for k, _ in AOT_DIR_KEYS}
    if not any(configured.values()):
        return [
            Result(
                SKIP,
                "aot-packages",
                "AOT inference is off in this config ("
                + " and ".join(k for k, _ in AOT_DIR_KEYS)
                + " are empty)",
            )
        ]
    results = []
    for key, who in AOT_DIR_KEYS:
        if not configured[key]:
            continue
        if key == "distributed_inference_aot_dir" and broker_enabled is False:
            results.append(
                Result(
                    SKIP,
                    "aot-packages",
                    f"{key} is set but unused: distributed_inference_broker_enabled is off, "
                    "and only the broker reads it",
                )
            )
            continue
        if key == "distributed_worker_aot_dir" and worker_threaded:
            results.append(
                Result(
                    SKIP,
                    "aot-packages",
                    f"{key} is set but ignored: distributed_worker_threaded is on",
                )
            )
            continue
        if key == "distributed_worker_aot_dir" and broker_enabled is True:
            results.append(
                Result(
                    SKIP,
                    "aot-packages",
                    f"{key} is set but unused: distributed_inference_broker_enabled is on, so "
                    "the workers infer through broker slots and build no local evaluator",
                )
            )
            continue
        results.append(check_aot_dir(configured[key], deploy_dir, key=key, who=who))
    return results


class LiveCheckHelperError(RuntimeError):
    """scripts/check_c_extensions_fresh.py is missing or does not load."""


def is_live_checkout(root: Path, live_dir: Path | None) -> bool:
    """check_c_extensions_fresh.is_live_checkout, plus the --live-dir given here.
    Raises LiveCheckHelperError when that script is missing or does not load."""
    if live_dir is not None:
        try:
            if root.resolve() == live_dir.resolve():
                return True
        except OSError:
            pass
    helper = THIS_FILE.parent / "check_c_extensions_fresh.py"
    name = "_predeploy_ext_fresh"
    try:
        spec = importlib.util.spec_from_file_location(name, helper)
        if spec is None or spec.loader is None:
            raise ImportError("no module loader for it")
        mod = importlib.util.module_from_spec(spec)
        # Its dataclasses resolve annotations through sys.modules.
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        helper_fn = mod.is_live_checkout
    except Exception as exc:
        sys.modules.pop(name, None)
        raise LiveCheckHelperError(f"{helper}: {type(exc).__name__}: {exc}") from exc
    return bool(helper_fn(root, live_dir))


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


def _jsonable(value: Any) -> Any:
    """A JSON-safe copy of a realized config value (repr for anything else)."""
    import dataclasses
    import enum

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(v) for v in value), key=repr)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    return repr(value)


class _LaunchCaptured(BaseException):
    """Raised by the stand-in for run_tune. A BaseException, so no ``except
    Exception`` in run.main can swallow it and carry on past run_tune."""


def launch_argv(yaml_copy: str, work_dir: str) -> list[str]:
    """run.py's arguments for a restart: train.sh passes ``--config <yaml>
    --mode tune`` and adds ``--resume`` when tune state exists. The work dir
    is a temporary one, so nothing run.py derives from it lands in the run."""
    return [
        "chess_anti_engine.run",
        "--config",
        yaml_copy,
        "--mode",
        "tune",
        "--resume",
        "--work-dir",
        work_dir,
    ]


@contextlib.contextmanager
def _ray_blocked() -> Generator[None]:
    """Make ``import ray`` fail for the duration, unless Ray is already
    imported. Nothing on run.main()'s path to run_tune imports Ray (harness
    imports it inside functions), so this only matters if a later revision adds
    such an import: no Ray session can then start here. The block is lifted
    afterwards for an in-process caller (the tests). Nests safely."""
    modules: dict[str, Any] = sys.modules  # None is import's own "blocked" mark
    blocked = "ray" not in modules
    if blocked:
        modules["ray"] = None
    try:
        yield
    finally:
        if blocked and "ray" in modules and modules["ray"] is None:
            del modules["ray"]


def _capture_launch(
    yaml_copy: str, work_dir: str | None
) -> tuple[dict | None, str | None]:
    """:func:`_capture_launch_in` with Ray blocked, and with a temporary work
    dir when none is given: run.py must never be pointed at the YAML's own
    (live) work_dir here."""
    with _ray_blocked():
        if work_dir:
            return _capture_launch_in(yaml_copy, work_dir)
        with tempfile.TemporaryDirectory(prefix="predeploy_work_") as tmp:
            return _capture_launch_in(yaml_copy, str(Path(tmp) / "work"))


def _capture_launch_in(yaml_copy: str, work_dir: str) -> tuple[dict | None, str | None]:
    """run.main() up to run_tune. Returns (base_config, None) or (None, why).

    run_tune is replaced (in the harness and, if run.py holds its own
    reference, there too) by a capture that raises, so no server, broker,
    worker, Ray session or trial starts and nothing after run_tune runs.
    """
    import chess_anti_engine.tune.harness as harness
    from chess_anti_engine import run as run_mod

    try:
        from chess_anti_engine.ext_check import C_CORE_REFUSAL_EXIT_CODE as c_core_exit
    except ImportError:  # older code: the value it has always had
        c_core_exit = C_CORE_REFUSAL_EXIT_CODE
    captured: dict[str, Any] = {}

    def _capture(*, base_config: dict, **_kw: Any) -> None:
        captured.update(base_config)
        raise _LaunchCaptured

    targets = [m for m in (harness, run_mod) if hasattr(m, "run_tune")]
    saved = [(m, m.run_tune) for m in targets]
    for m in targets:
        setattr(m, "run_tune", _capture)
    argv = sys.argv
    sys.argv = launch_argv(yaml_copy, work_dir)
    why: str | None = None
    try:
        run_mod.main()
    except _LaunchCaptured:
        pass
    except SystemExit as exc:
        if exc.code == c_core_exit:
            why = (
                f"the C-core gate refuses (exit {exc.code}): the native extensions this code "
                "imports are missing, stale or partial; the config was not the reason"
            )
        else:
            why = f"the launch refuses this config: {exc.code}"
    except ImportError as exc:
        if (exc.name or "").split(".")[0] == "ray":
            why = (
                "this code imports Ray before run_tune, which the launch check blocks so that "
                "nothing can start; the launch was not judged (not a config refusal)"
            )
        else:
            why = f"the launch refuses this config: {type(exc).__name__}: {exc}"
    except Exception as exc:
        why = f"the launch refuses this config: {type(exc).__name__}: {exc}"
    finally:
        sys.argv = argv
        for m, fn in saved:
            setattr(m, "run_tune", fn)
    if not captured:
        return None, why or "run.main() returned without reaching run_tune"
    return captured, None


def _realize(base: dict) -> dict[str, Any]:
    """The three layers of :data:`REALIZED_LAYERS`, JSON-safe, with the error
    of any layer this code cannot build."""
    out: dict[str, Any] = {"base_config": _jsonable(base), "errors": {}}
    try:
        from chess_anti_engine.tune.trial_config import TrialConfig

        # Every field, as dataclasses.asdict gives it, without asdict's deepcopy.
        out["trial_config"] = _jsonable(TrialConfig.from_dict(base))
    except Exception as exc:
        out["errors"]["trial_config"] = f"{type(exc).__name__}: {exc}"
    try:
        from chess_anti_engine.train.trainer import trainer_kwargs_from_config

        out["trainer_kwargs"] = _jsonable(trainer_kwargs_from_config(base))
    except Exception as exc:
        out["errors"]["trainer_kwargs"] = f"{type(exc).__name__}: {exc}"
    return out


def probe_launch(args: argparse.Namespace) -> None:
    """run.main() up to run_tune, then the trial's own config checks.

    Covers the loader (category (a)), run.py's validate_config and transport
    checks, the C-core gate and TrialConfig.from_dict (category (b)). A
    retired key is not a failure: the loader drops it with a warning. Also
    returns the realized config at three layers for the live/deploy diff.
    """
    # _capture_launch blocks Ray itself; the block here also covers the
    # config checks that follow it.
    with _ray_blocked():
        _probe_launch(args)


def _probe_launch(args: argparse.Namespace) -> None:
    results: list[Result] = []
    base, why = _capture_launch(args.yaml_copy, args.work_dir)
    if base is None:
        _emit([Result(FAIL, "config-launch", str(why))])
        return
    results.append(
        Result(
            PASS,
            "config-launch",
            "the YAML passes the loader, run.py's validation and the C-core gate (as a --resume launch)",
        )
    )
    realized = _realize(base)
    trial_error = realized["errors"].get("trial_config")
    results.append(
        Result(
            FAIL if trial_error else PASS,
            "config-trial",
            f"the trial would die at start: {trial_error}"
            if trial_error
            else "TrialConfig.from_dict accepts the realized config",
        )
    )
    _emit(
        {
            "results": [r.as_dict() for r in results],
            "aot_dirs": {k: str(base.get(k) or "") for k, _ in AOT_DIR_KEYS},
            "worker_threaded": bool(base.get("distributed_worker_threaded", False)),
            "broker_enabled": bool(
                base.get("distributed_inference_broker_enabled", False)
            ),
            "realized": realized,
        }
    )


def _peek_arch(trainer_pt: Path) -> dict | None:
    """trainable_init.peek_checkpoint_arch on *trainer_pt*, through a
    temporary folder that links to it (the function takes a Ray checkpoint)."""
    from types import SimpleNamespace

    from chess_anti_engine.tune.trainable_init import peek_checkpoint_arch

    if not trainer_pt.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="predeploy_arch_") as tmp:
        (Path(tmp) / "trainer.pt").symlink_to(trainer_pt.resolve())
        return peek_checkpoint_arch(SimpleNamespace(to_directory=lambda: tmp))


def _checkpoint_file_problems(
    ckpt: Path, trainer_pt: Path, args: argparse.Namespace
) -> list[str]:
    """The required-file refusals of ``trainable_init._restore_from_ray_checkpoint``
    for a same-trial resume, plus the files an override stood in for."""
    from chess_anti_engine.tune._utils import load_optional_json
    from chess_anti_engine.tune.trainable_init import RESUME_REQUIRED_META_KEYS

    problems: list[str] = []
    for flag, name, given in (
        ("--trainer-pt", "trainer.pt", args.trainer_pt),
        ("--holdout-npz", "holdout.npz", args.holdout_npz),
    ):
        if not given:
            continue
        if not (ckpt / name).is_file():
            problems.append(
                f"{ckpt / name} is not a file. The restart reads that path, not {flag} "
                f"{given}: put the file back there before restarting"
            )
        elif why := override_mismatch(ckpt / name, Path(given)):
            problems.append(
                f"the restart reads {ckpt / name}, which is not the {flag} file these checks "
                f"read: {why}"
            )
    if not trainer_pt.is_file():
        problems.append(
            f"{trainer_pt} (model, optimizer, scheduler, step, ZClip) is missing"
        )
    meta_path = ckpt / "trial_meta.json"
    meta = load_optional_json(meta_path) if meta_path.exists() else None
    if not meta_path.exists():
        problems.append("trial_meta.json is missing")
    elif meta is None:
        problems.append("trial_meta.json exists but is unreadable")
    else:
        absent = [k for k in RESUME_REQUIRED_META_KEYS if k not in meta]
        if absent:
            problems.append(f"trial_meta.json lacks {absent}")
        if "replay_fingerprint" in meta:
            ident_path = ckpt / "replay_identity.json"
            ident = load_optional_json(ident_path) if ident_path.exists() else None
            if not ident_path.exists():
                problems.append(
                    "replay_identity.json is missing, but trial_meta.json records a replay_fingerprint"
                )
            elif ident is None:
                problems.append("replay_identity.json exists but is unreadable")
            elif ident.get("fingerprint") != meta["replay_fingerprint"]:
                problems.append(
                    "replay_identity.json does not match the replay fingerprint trial_meta.json recorded"
                )
    rng_path = ckpt / "rng_state.json"
    if not rng_path.exists():
        problems.append("rng_state.json is missing")
    elif load_optional_json(rng_path) is None:
        problems.append("rng_state.json exists but is unreadable")
    return problems


def probe_checkpoint(args: argparse.Namespace) -> None:
    """Sidecars, holdout (#1950) and PID state (#1955) of the checkpoint,
    judged against the config the launch realizes."""
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.moves.encode import policy_size_for_encoding
    from chess_anti_engine.tune._utils import load_optional_json
    from chess_anti_engine.tune.holdout_state import read_holdout_arrays
    from chess_anti_engine.tune.trainable import _init_pid
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import (
        flatten_run_config_defaults,
        load_yaml_file,
    )

    ckpt = Path(args.checkpoint_dir)
    results: list[Result] = []
    config, _ = _capture_launch(args.yaml_copy, args.work_dir)
    if config is None:
        # Reported by config-launch; judge the checkpoint by the YAML alone.
        config = flatten_run_config_defaults(load_yaml_file(args.yaml_copy))
    tc = TrialConfig.from_dict(config)

    trainer_pt = Path(args.trainer_pt) if args.trainer_pt else ckpt / "trainer.pt"
    problems = _checkpoint_file_problems(ckpt, trainer_pt, args)
    if problems:
        results.append(
            Result(
                FAIL, "checkpoint-files", "the resume refuses this checkpoint", problems
            )
        )
    else:
        results.append(
            Result(
                PASS,
                "checkpoint-files",
                f"trainer.pt ({trainer_pt.stat().st_size:,} B) and the required sidecars are present",
            )
        )

    meta = load_optional_json(ckpt / "trial_meta.json")
    holdout = Path(args.holdout_npz) if args.holdout_npz else ckpt / "holdout.npz"
    rows, problem, discard = None, None, None
    if holdout.is_file():
        try:
            arrs = read_holdout_arrays(holdout, meta or {})
            rows = int(arrs["x"].shape[0])
            # A marked checkpoint's resume verifies planes against the
            # checkpoint's own encoding (a deliberate migration changes the
            # config's) and the policy width against the run's. The refill
            # (load_holdout_rows) then compares both with the RUN's encoding
            # and drops rows that differ. An unmarked one only has the refill.
            arch = _peek_arch(trainer_pt)
            encoding = (arch or {}).get("input_extra_features", tc.input_extra_features)
            planes, width = int(arrs["x"].shape[1]), int(arrs["policy_target"].shape[1])
            ckpt_planes = input_plane_count(encoding)
            run_planes = input_plane_count(tc.input_extra_features)
            want_width = policy_size_for_encoding(tc.policy_encoding)
            marked = "holdout_rows_saved" in (meta or {})
            if width != want_width or (
                planes != ckpt_planes and (marked or planes != run_planes)
            ):
                problem = (
                    f"{planes} planes / policy {width}, but the checkpoint's encoding needs "
                    f"{ckpt_planes} planes, the run's {run_planes}, and the run policy {want_width}"
                )
            elif planes != run_planes:
                discard = (
                    f"the rows have the checkpoint's {planes} input planes, this run uses "
                    f"{run_planes}"
                )
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
    results.append(
        classify_holdout(
            meta=meta,
            file_exists=holdout.is_file(),
            rows=rows,
            problem=problem,
            discard=discard,
            freeze_off=tc.freeze_holdout_at <= 0,
            holdout_capacity=tc.holdout_capacity,
        )
    )

    pid_path = ckpt / "pid_state.json"
    if not tc.sf_pid_enabled:
        results.append(Result(SKIP, "pid-state", "the PID is off in this config"))
    else:
        state = load_optional_json(pid_path) if pid_path.exists() else None
        try:
            # The resume's own PID restore, with no Stockfish to sync.
            pid = _init_pid(tc, config, state, None, require_complete=True)
        except Exception as exc:
            where = "missing" if not pid_path.exists() else "present"
            results.append(
                Result(
                    FAIL,
                    "pid-state",
                    f"the resume refuses this PID state (pid_state.json {where})",
                    [f"{type(exc).__name__}: {exc}"],
                )
            )
        else:
            # The strict restore accepts intentional bounds changes. Compare
            # with the actual controller, including the unrounded budget used
            # by its next step even when Stockfish sees the same ceiling.
            assert pid is not None
            assert state is not None
            effective = {"nodes": pid.nodes, "wdl_regret": pid.wdl_regret}
            if "nodes_lever_value" in state:
                effective["nodes_lever_value"] = pid.nodes_lever.value
            changes = [
                f"{key} {state[key]} -> {value}"
                for key, value in effective.items()
                if float(state[key]) != value
            ]
            if changes:
                detail = "Check the launch configuration's node and regret bounds before comparing scores."
                if int(state["nodes"]) == pid.nodes and float(state["wdl_regret"]) == pid.wdl_regret:
                    detail = "Stockfish keeps the same budget. The next adjustment starts from a different value."
                results.append(
                    Result(
                        WARN,
                        "pid-state",
                        "with the launch config, PID state changes (saved -> restored): " + ", ".join(changes),
                        [detail],
                    )
                )
            else:
                results.append(
                    Result(
                        PASS,
                        "pid-state",
                        f"with the launch config, PID restore preserves difficulty: nodes={pid.nodes} "
                        f"wdl_regret={pid.wdl_regret} ema_winrate={pid.ema_winrate}",
                    )
                )
    _emit(results)


def probe_shm(_args: argparse.Namespace) -> None:
    """The #1949 broker-slot attach on this interpreter: a client's attach and
    close must not touch the resource tracker (it keeps a set, so a client's
    unregister drops the broker's entry) and must leave the segment in place."""
    from multiprocessing import resource_tracker
    from multiprocessing.shared_memory import SharedMemory

    from chess_anti_engine.inference import _attach_slot

    name = f"deepfin_predeploy_{os.getpid()}"
    owner = SharedMemory(name=name, create=True, size=4096)
    calls: list[str] = []
    try:
        owner_buf = owner.buf
        assert owner_buf is not None
        owner_buf[0] = 42
        real = resource_tracker.register, resource_tracker.unregister
        setattr(resource_tracker, "register", lambda *a: calls.append(f"register{a}"))
        setattr(
            resource_tracker, "unregister", lambda *a: calls.append(f"unregister{a}")
        )
        try:
            client = _attach_slot(name=name)
            client_buf = client.buf
            assert client_buf is not None
            seen = client_buf[0]
            client.close()
        finally:
            setattr(resource_tracker, "register", real[0])
            setattr(resource_tracker, "unregister", real[1])
        again = SharedMemory(name=name, create=False)
        again_buf = again.buf
        assert again_buf is not None
        survived = again_buf[0] == 42
        again.close()
        path = (
            "track=False" if sys.version_info >= (3, 13) else "untracked POSIX mapping"
        )
        problems = []
        if seen != 42:
            problems.append("the client did not read the slot")
        if calls:
            problems.append(
                "the client's attach or close called the resource tracker (the old tracked attach): "
                + "; ".join(calls[:4])
            )
        if not survived:
            problems.append("the segment did not survive the client's close")
        _emit(
            [
                Result(
                    FAIL if problems else PASS,
                    "shm-attach",
                    f"Python {platform.python_version()}: a client attach ({path}) "
                    + (
                        "reads the slot, leaves the resource tracker alone, and its close "
                        "leaves the segment in place"
                        if not problems
                        else "does not behave as the broker needs"
                    ),
                    problems,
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
        self,
        argv: Sequence[str],
        *,
        code_root: Path,
        timeout: float,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.cmd(argv),
            cwd=cwd or code_root,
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
        cwd: Path | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        root = code_root or self.deploy_dir
        argv = [str(THIS_FILE), "--probe", name, "--code-root", str(root), *extra]
        try:
            proc = self.run(argv, code_root=root, timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            return None, f"timed out after {timeout:.0f} s"
        except OSError as exc:
            return None, f"could not start: {exc}"
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(RESULT_MARKER):
                return json.loads(line[len(RESULT_MARKER) :]), proc.stdout
        return None, proc.stdout


def _tail(text: str, n: int = 8) -> list[str]:
    return [
        line
        for line in text.strip().splitlines()
        if line.strip() and not line.startswith(RESULT_MARKER)
    ][-n:]


def _probe_results(
    payload: dict[str, Any] | None, output: str, name: str
) -> list[Result]:
    if payload is None or "results" not in payload:
        return [
            Result(FAIL, name, "the check could not run (output below)", _tail(output))
        ]
    results = [Result.from_dict(d) for d in payload["results"]]
    # A refusal's reason is often only in the output (an argparse error goes
    # to stderr and leaves just its exit status in the exception).
    tail = [f"output: {line}" for line in _tail(output, 6)]
    for r in results:
        if r.status == FAIL:
            r.details += tail
    return results


def _git_run(repo: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """One git command. ``--no-optional-locks`` keeps even ``status`` from
    refreshing the index, so a read never writes into a checkout."""
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), *args],
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _git(repo: Path, *args: str) -> str | None:
    out = _git_run(repo, *args)
    return out.stdout.strip() if out is not None and out.returncode == 0 else None


def _git_is_ancestor(repo: Path, commit: str, of: str) -> bool | None:
    out = _git_run(repo, "merge-base", "--is-ancestor", commit, of)
    if out is None or out.returncode not in (0, 1):
        return None
    return out.returncode == 0


def pr_inclusion(deploy: Path, live_head: str | None) -> dict[int, bool | None]:
    """For each PR in :data:`PR_WATCH_ITEMS`: True when this checkout's HEAD has
    its merge commit and the live revision does not, False when the deploy
    does not add it, None when that cannot be told (no live revision here)."""
    out: dict[int, bool | None] = {}
    for pr in PR_WATCH_ITEMS:
        if live_head is None:
            out[pr] = None
            continue
        merge = _git(
            deploy,
            "log",
            "-1",
            "--format=%H",
            "--fixed-strings",
            f"--grep=Merge pull request #{pr} from",
            "HEAD",
        )
        if not merge:
            out[pr] = False  # not on this checkout at all
            continue
        on_live = _git_is_ancestor(deploy, merge, live_head)
        out[pr] = None if on_live is None else not on_live
    return out


def live_head_in(deploy: Path, live: Path | None) -> str | None:
    """The live checkout's HEAD when this checkout has that commit, else None."""
    if live is None:
        return None
    head = _git(live, "rev-parse", "HEAD")  # read-only; no index refresh there
    if head is None or _git(deploy, "cat-file", "-e", f"{head}^{{commit}}") is None:
        return None
    return head


def check_checkout(deploy: Path, live: Path | None) -> list[Result]:
    results: list[Result] = []
    try:
        live_here = is_live_checkout(deploy, live)
    except LiveCheckHelperError as exc:
        return [
            Result(
                FAIL,
                "checkout",
                "cannot tell whether this is the live checkout: the live-checkout test in "
                "scripts/check_c_extensions_fresh.py is missing or does not load, so this is "
                "not a usable main checkout",
                [str(exc)],
            )
        ]
    if live_here:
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
    if live is None:
        return results
    live_head = _git(live, "rev-parse", "HEAD")
    if live_head is None:
        results.append(
            Result(
                WARN,
                "live-revision",
                f"cannot read the live checkout's HEAD at {live}",
            )
        )
        return results
    if live_head_in(deploy, live) is None:
        results.append(
            Result(
                WARN,
                "live-revision",
                f"live runs {live_head[:12]}, which this checkout does not have: cannot list what "
                "the deploy adds or drops (fetch the live branch into this checkout)",
            )
        )
        return results
    prs = (
        _git(deploy, "log", "--first-parent", "--format=%s", f"{live_head}..HEAD") or ""
    )
    merged = sum(1 for s in prs.splitlines() if s.startswith("Merge pull request"))
    files = (
        _git(deploy, "diff", "--name-only", live_head, "HEAD", "--", *PRODUCTION_PATHS)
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
    dropped = (
        _git(deploy, "log", "--format=%h %s", f"HEAD..{live_head}") or ""
    ).splitlines()
    if dropped:
        results.append(
            Result(
                WARN,
                "live-only-commits",
                f"live has {len(dropped)} commit(s) this checkout lacks; the deploy would drop them "
                "(merge them to main first, or confirm they are not needed)",
                dropped[:30]
                + ([f"... and {len(dropped) - 30} more"] if len(dropped) > 30 else []),
            )
        )
    return results


def check_extensions(runner: Runner) -> Result:
    script = runner.deploy_dir / "scripts" / "check_c_extensions_fresh.py"
    try:
        proc = runner.run(
            [str(script), "--root", str(runner.deploy_dir), *EXTENSION_GATE_FLAGS],
            code_root=runner.deploy_dir,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return Result(FAIL, "extensions", "the extension gate timed out after 600 s")
    except OSError as exc:
        return Result(FAIL, "extensions", f"the extension gate could not start: {exc}")
    if proc.returncode == 0:
        return Result(
            PASS,
            "extensions",
            "native extensions are built here, current, and pass train.sh's gate",
        )
    return Result(
        FAIL,
        "extensions",
        "train.sh would refuse to start: the native extensions here are missing, stale or fail "
        "its gate. Build in THIS checkout: python3 scripts/build_production_extensions.py",
        _tail(proc.stdout, 12),
    )


def check_processes(proc: Path = Path("/proc")) -> Result:
    """Which checkout each training-related process runs from (read-only /proc
    scan). A process whose cwd cannot be read (another user's, or one that
    exits mid-scan) is listed with ``cwd=?``; one whose command line cannot be
    read is dropped, because it cannot be matched."""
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
        except OSError:
            continue
        hit = next((p for p in patterns if p in cmdline), None)
        if hit:
            try:
                cwd = os.readlink(d / "cwd")
            except OSError:
                cwd = "?"
            found.append(f"pid {d.name} {hit} cwd={cwd}")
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


def manual_checklist(
    broker_enabled: bool | None,
    included: Mapping[int, bool | None] | None = None,
    *,
    worker_threaded: bool | None = None,
) -> list[str]:
    """What can only be watched after the restart. PR-specific items appear
    only when the deploy adds that PR, or, when that is not known, labelled as
    conditional on it."""
    items: list[str] = []
    # worker.py logs one line a minute per worker: 'broker client stats' when
    # it is a broker client, 'dispatcher live stats' only when it runs its own
    # ThreadedDispatcher (threaded self-play with the broker off).
    broker_line = "the workers' 'broker client stats' lines (pos_s, complete_pos_s, wait_ms, roundtrip_ms)"
    dispatcher_line = (
        "the workers' 'dispatcher live stats' lines (leaf_per_s, complete_pos_s, avg_wait_ms; "
        "logged only by threaded self-play)"
    )
    if broker_enabled is True:
        where = broker_line
    elif broker_enabled is False and worker_threaded is False:
        where = "the trial's positions per iteration (no worker logs a per-minute stats line here)"
    elif broker_enabled is False:
        where = dispatcher_line
    else:
        where = f"with the broker on, {broker_line}; with it off, {dispatcher_line}"
    items.append(
        f"Selfplay throughput: over the first few iterations compare {where}, and the iteration "
        "wall time, with the last iterations before the deploy."
    )
    items += [
        (
            "Restart order (docs/operations.md): restart watchdog_loop.sh before ratchet_loop.sh, between "
            "ratchet polls, and prove each from its own log line, not its pid."
        ),
        (
            "Holdout: the trial log's '[trial] holdout init: restored_rows=N ... frozen=F "
            "generation=G' line should show the values the holdout check above predicted (a restart "
            "that restores no rows advances the generation by one)."
        ),
        (
            "Extensions: after launch, every training pid's /proc/<pid>/maps should name this checkout's "
            "_mcts_tree .so, not the live checkout's."
        ),
    ]
    for pr, text in PR_WATCH_ITEMS.items():
        state = (included or {}).get(pr)
        if state is False:
            continue
        if pr == 1949 and broker_enabled is False:
            text += " (This config has the broker off, so the change does not apply.)"
        items.append(text if state else f"If this deploy includes #{pr}: {text}")
    return items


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


_FILE_ARGS = frozenset({"config", "trainer_pt", "holdout_npz"})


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
        help="the checkpoint folder the restart resumes from: the trial's newest (Ray resumes "
        "from it); re-run after stopping the run if it writes a newer one",
    )
    p.add_argument(
        "--trainer-pt",
        type=Path,
        help="read trainer.pt from here; the checkpoint folder's own must be the same file",
    )
    p.add_argument(
        "--holdout-npz",
        type=Path,
        help="read holdout.npz from here; the checkpoint folder's own must be the same file",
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
    p.add_argument("--work-dir", help=argparse.SUPPRESS)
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
            flag = f"--{opt.replace('_', '-')}"
            if val is None:
                continue
            if not val.exists():
                p.error(f"{flag} {val} does not exist")
            if opt in _FILE_ARGS and not val.is_file():
                p.error(f"{flag} {val} is not a file")
            if opt not in _FILE_ARGS and not val.is_dir():
                p.error(f"{flag} {val} is not a directory")
        if args.checkpoint_dir is None and (
            args.trainer_pt or args.holdout_npz or args.replay_dir
        ):
            p.error(
                "--trainer-pt, --holdout-npz and --replay-dir need --checkpoint-dir"
            )
    return args


# Why a base-config default difference may not reach a resumed trial
# (harness._patch_experiment_state_for_resume keeps a saved key unless it is a
# topology or RESUME_FOLLOW_LAUNCH_KEYS key; the YAML reload overlays only the
# keys the YAML sets).
RESUME_DEFAULTS_CAVEAT = (
    "On --resume the trial keeps its saved experiment_state value for a key the YAML does not "
    "set (topology and follow-the-launch keys excepted), so a changed run.py default for such "
    "a key does not reach it; keys the saved config lacks, and TrialConfig and Trainer "
    "defaults for them, do"
)


def _config_diff(
    live: dict[str, Any] | None, live_out: str, deploy: dict[str, Any]
) -> Result:
    """Compare the realized config of live code and the deploy checkout."""
    if "realized" not in deploy:
        return Result(
            SKIP,
            "config-diff",
            "not compared: the launch check did not complete on this checkout",
        )
    if live is None or "results" not in live:
        return Result(
            SKIP,
            "config-diff",
            "could not run the launch on live code (output below)",
            _tail(live_out, 4),
        )
    if "realized" not in live:
        why = [
            str(d.get("summary")) for d in live["results"] if d.get("status") == FAIL
        ]
        return Result(
            WARN,
            "config-diff",
            "not compared: live code could not realize this YAML (cause below). If that is a "
            "config refusal, a rollback onto live code needs the YAML it ran with",
            why or ["no reason was reported"],
        )
    lines, problems = diff_realized_layers(live["realized"], deploy["realized"])
    if problems or lines:
        return Result(
            WARN,
            "config-diff",
            "the YAML realizes these values differently on live code and on this checkout "
            "(base config, TrialConfig, Trainer kwargs; run-specific keys excluded). Read each",
            problems + lines + [RESUME_DEFAULTS_CAVEAT],
        )
    return Result(
        PASS,
        "config-diff",
        "the YAML realizes the same base config, TrialConfig and Trainer kwargs on live code and "
        "on this checkout, defaults included (run-specific keys excluded)",
    )


def _strict_resume(
    runner: Runner,
    args: argparse.Namespace,
    deploy: Path,
    scratch: Path,
    yaml_copy: Path,
) -> Result:
    """strict_resume.py on a scratch copy of the checkpoint folder."""
    try:
        notes = build_scratch_checkpoint(
            args.checkpoint_dir.resolve(),
            scratch,
            trainer_pt=args.trainer_pt,
            holdout_npz=args.holdout_npz,
        )
    except OSError as exc:
        return Result(
            FAIL,
            "strict-resume",
            f"could not make the scratch copy of the checkpoint folder: {exc}",
        )
    argv = [str(deploy / "scripts" / "strict_resume.py"), str(scratch), str(yaml_copy)]
    if args.replay_dir:
        argv += ["--replay-dir", str(args.replay_dir.resolve())]
    try:
        proc = runner.run(argv, code_root=deploy, timeout=3600)
        r = classify_strict_resume(proc.returncode, proc.stdout)
    except subprocess.TimeoutExpired:
        r = Result(FAIL, "strict-resume", "timed out after 3600 s")
    except OSError as exc:
        r = Result(FAIL, "strict-resume", f"could not start: {exc}")
    r.details = notes + r.details
    return r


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
    live_head = live_head_in(deploy, args.live_dir)

    with tempfile.TemporaryDirectory(prefix="predeploy_") as tmp_s:
        tmp = Path(tmp_s)
        yaml_copy = tmp / "config.yaml"
        shutil.copyfile(args.config, yaml_copy)
        # Both checkouts realize the config with the same yaml path and the
        # same (temporary, never created) work dir, so derived paths agree.
        yarg = ["--yaml-copy", str(yaml_copy), "--work-dir", str(tmp / "work")]

        payload, out = runner.probe("import-path", [])
        results += _probe_results(payload, out, "import-path")
        results.append(check_extensions(runner))

        payload, out = runner.probe("launch", yarg)
        results += _probe_results(payload, out, "config-launch")
        launch = payload or {}

        if args.live_dir is not None:
            # Live code runs with its working directory in the temporary
            # folder, so nothing it might write lands in the live checkout.
            live_payload, live_out = runner.probe(
                "launch", yarg, code_root=args.live_dir.resolve(), cwd=tmp, timeout=600
            )
            results.append(_config_diff(live_payload, live_out, launch))

        results += check_aot_dirs(
            launch.get("aot_dirs"),
            deploy,
            worker_threaded=bool(launch.get("worker_threaded", False)),
            broker_enabled=launch.get("broker_enabled"),
        )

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
                results.append(
                    _strict_resume(runner, args, deploy, tmp / "ckpt", yaml_copy)
                )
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
    return _report(
        results,
        manual_checklist(
            launch.get("broker_enabled"),
            pr_inclusion(deploy, live_head),
            worker_threaded=launch.get("worker_threaded"),
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
