"""Manifests, hashing and stage bookkeeping shared by every simple-RL stage."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NoReturn

MANIFEST = "manifest.json"
GENERATION_DIR = re.compile("gen_[0-9]{4,}")  # four digits at least: five from generation 10000 on
# Run-level cache of file sha256s keyed by (size, mtime_ns, inode); read and
# written by simple_rl.lineage, seeded here at every manifest write.
SHA_CACHE = "lineage_sha_cache.json"
STOP_FILE = "STOP"
PAUSE_FILE = "PAUSE"
REPO_ROOT = Path(__file__).resolve().parents[2]

SF_OPPONENT_PID_TUNING_DEFAULTS = {
    "sf_opponent_pid_max_step": 0.01,
    "sf_opponent_pid_ema_alpha": 0.03,
    "sf_opponent_pid_emergency_ease_step": 0.01,
}

# Collect settings added after collects were sealed, with the value every older
# collect implicitly ran at (a manifest without the key ran at it). The ONE such
# table for collect manifests: union pooling (union.py) and --collect-from
# (reference.py) both read it, and scripts/simple_rl_loop.ADDED_SINCE_PINNING
# (run_config pinning) must give every collect setting it lists the same value
# (tests/test_simple_rl_union.py). Execution-only keys are listed too: the
# readers skip them, and one table cannot drift.
COLLECT_SETTINGS_ADDED_SINCE: dict[str, Any] = {
    "collect_procs": 1,
    "sf_opponent_regret": None,
    "sf_opponent_one_in": None, "sf_opponent_no_train_rows": False,
    "sf_opponent_multipv": 4, "sf_opponent_workers": 1, "sf_opponent_sha256": None,
    "sf_opponent_nodes": 5000, "sf_opponent_value_rows": False,
    "sf_opponent_pid": False, "sf_opponent_pid_target": 0.50,
    "sf_opponent_pid_nodes": False, "sf_opponent_block_games": 120,
    **SF_OPPONENT_PID_TUNING_DEFAULTS,
    "eval_chunk_rows": None,
    "search_heads_only": False,
    "root_full_width": False,
    # #1581: before the key every collect searched under the any-twofold rule.
    "repetition_draw": "any_twofold",
    # #1582: before the key the completed-Q spread epsilon was the fixed 1e-8
    # (mcts/gumbel.py: "1e-8 is the legacy epsilon (bit-identical)").
    "q_spread_floor": 1e-8,
    # Before the keys no collect resigned (selfplay/resign.py).
    "resign_threshold": None, "resign_consecutive": 1, "resign_min_ply": 0, "resign_playthrough": 0.1,
    "resign_false_max": 0.05,
    # Before the key no collect stored short-term value targets (utils/short_value.py).
    "short_value_horizons": "",
    # Before the key every collect searched with the C default batch (SearchConfig.gumbel_target_batch 0).
    "gumbel_target_batch": 0,
    # Before the keys every collect descended below the root by the Gumbel rule from the running mean; c_puct and
    # fpu_reduction are GumbelConfig's own defaults, which nothing read while full_tree was True.
    "interior_raw_value": False, "full_tree": True, "c_puct": 2.5, "fpu_reduction": 1.2,
    # Before the key every collect shared each halving round across its boards (SearchConfig.gumbel_per_board_rounds).
    "gumbel_per_board_rounds": False,
    # Before the key no collect kept a cross-ply leaf cache (mcts/leaf_cache.py).
    "gumbel_leaf_cache_entries": 0,
    # Before the key every collect played its games to their end.
    "carry_games": False,
    # Before the keys every game began from the opening book (simple_rl/start_lines.py).
    "start_lines": "", "start_share": 0.0,
    # Before the key every collect made a P1 Stockfish label query on every network-turn record.
    "sf_labels": True,
    # Before the keys every collect process ran its own evaluator (simple_rl/shared_evaluator.py).
    "collect_evaluator": "per-process", "collect_coalesce_rows": 0, "collect_coalesce_wait_ms": 1.0,
    # Before the key every collect ran the loaded net as it is (simple_rl/compiled_forward.py).
    "forward_form": "module",
    # Before the key torch started its compile helpers beside every collect process of a compiled net.
    "forward_helpers": True,
    # Before the key every collect did the work of play that nothing reads.
    "drop_unread": False,
    # Before the key every collect sent its nets planes of floats (encoding/packed_row.py).
    "packed_input": False,
}

# What a NEW run collects with when it names no --q-spread-floor (the driver's resolve_recorded_search): the completed Q
# is divided by a fixed 2.0, not by its own spread. Run VO's line F read CLEAR GAIN with it. It is not the default of
# CollectSettings: a settings object rebuilt from a record without the key must get the legacy value above.
NEW_RUN_Q_SPREAD_FLOOR = 2.0


def refuse_legacy_stockfish_mix(manifest: dict[str, Any]) -> None:
    settings = manifest.get("config", {}).get("settings", {})
    if settings.get("sf_opponent_half"):
        raise ValueError("old half-share Stockfish collect used different opponent move rules")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _raise(exc: OSError) -> None:
    raise exc


def _tree_files(root: Path, *, reject_dir_links: bool = False) -> Iterator[tuple[Path, str]]:
    files = []
    for directory, dirs, names in os.walk(root, onerror=_raise):
        if reject_dir_links:
            for name in dirs:
                if (Path(directory) / name).is_symlink():
                    raise ValueError(f"unhashed directory link in shards: {Path(directory) / name}")
        files.extend(p for name in names if (p := Path(directory) / name).is_file())
    for child in sorted(files):
        yield child.relative_to(root), sha256_file(child)


def _tree_digest(entries: Iterable[tuple[Path, str]]) -> str:
    h = hashlib.sha256()
    for relative, digest in entries:
        h.update(str(relative).encode())
        h.update(b"\0")
        h.update(digest.encode())
        h.update(b"\n")
    return h.hexdigest()


def sha256_tree(path: Path) -> str:
    """Digest of every regular file under ``path`` (relative names + bytes). A directory that cannot be read
    raises (``os.walk`` with errors reported; ``Path.rglob`` silently skipped it, shortening the digest).
    Symlinked directories are not descended, as with ``rglob``; a missing ``path`` digests as empty."""
    root = Path(path)
    if root.is_file():
        return sha256_file(root)
    return _tree_digest(_tree_files(root) if root.exists() else ())


def verified_shard_refs(store: Path, manifest: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Derive the collect digest and per-shard reference hashes from the same bytes."""
    root = store / "shards"
    expected = manifest.get("outputs", {}).get("shards", {}).get("sha256")
    if not expected or not root.is_dir():
        raise ValueError(f"{store}: missing shards or sealed shards digest")
    hashes: dict[Path, str] = {}

    def entries() -> Iterator[tuple[Path, str]]:
        # Sorted Path order groups all the files of each Zarr store
        # together. Retain only one store's file digests at a time.
        for path in sorted(root.iterdir()):
            child = Path(path.name)
            if path.is_file():
                hashes[child] = sha256_file(path)
                yield child, hashes[child]
            elif path.is_symlink():
                raise ValueError(f"unhashed directory link in shards: {path}")
            elif path.is_dir():
                files = list(_tree_files(path, reject_dir_links=True))
                if not files:
                    raise ValueError(f"empty shard directory: {path}")
                hashes[child] = _tree_digest(files)
                for relative, digest in files:
                    yield child / relative, digest

    if _tree_digest(entries()) != expected or not hashes:
        raise ValueError(f"{root} no longer matches the sha256 its manifest sealed")
    if {root / child for child in hashes} != set(root.iterdir()):
        raise ValueError(f"{root}: missing or unrecorded shard entries")
    return {f"source_shard_{child}": {"path": str(root / child), "sha256": digest}
            for child, digest in hashes.items()}


# Digests input_ref computed for regular files in this process, keyed by
# resolved path: (size, mtime_ns, inode) taken BEFORE hashing, sha256.
# write_manifest seeds the run's lineage sha cache from them.
_HASHED: dict[str, tuple[list[int], str]] = {}


def stat_stamp(st: os.stat_result) -> list[int]:
    """The identity a cached sha256 is valid for: (size, mtime_ns, inode)."""
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def input_ref(path: Path) -> dict[str, Any]:
    p = Path(path)
    if p.is_file():
        stamp = stat_stamp(p.stat())
        digest = sha256_file(p)
        _HASHED[str(p.resolve())] = (stamp, digest)
        return {"path": str(p), "sha256": digest}
    return {"path": str(p), "sha256": sha256_tree(p)}


def _refs_hashed(refs: dict[str, Any]) -> dict[str, tuple[list[int], str]]:
    out = {}
    for ref in refs.values():
        if isinstance(ref, dict) and "path" in ref and "sha256" in ref:
            key = str(Path(ref["path"]).resolve())
            hit = _HASHED.get(key)
            if hit is not None and hit[1] == ref["sha256"]:
                out[key] = hit
    return out


def git_identity() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            out = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", *args], cwd=REPO_ROOT,
                capture_output=True, text=True, check=True, timeout=30,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return out.stdout.strip()

    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def runtime_identity() -> dict[str, Any]:
    import numpy as np
    import torch

    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "argv": list(sys.argv)}


def write_json_atomic(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with tmp.open("w") as fh:
        json.dump(value, fh, indent=1, sort_keys=True, default=_json_default)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_file_system(path: Path) -> None:
    """Everything that was written to the file system of ``path`` is on the disk when this returns. For many small files at once: 1,400 of them took
    12 s with an fsync each."""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        if libc.syncfs(fd) != 0:
            raise OSError(ctypes.get_errno(), "syncfs", str(path))
    finally:
        os.close(fd)


def append_jsonl(path: Path, value: Any) -> None:
    """Append one line and hand it to the kernel: a kill of this process does not lose it. It is NOT synced, so a crash of
    the machine can: whoever writes a record that vouches for the file syncs the file first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(value, sort_keys=True, default=_json_default) + "\n")


def exit_after_durable_outputs(code: int = 0) -> NoReturn:
    """End a process whose every output its parent or supervisor reads is already written and synced, skipping the
    interpreter's finalization.

    A normal exit then spends about a second (VO's generation job: 1.1 s from its receipt to its reap; the last
    collect child: 0.9 s) freeing modules and objects -- torch, the CUDA context's owners, gigabytes of arrays --
    which writes nothing anyone reads. This runs every part of an exit that can write, in the order this process's
    own exit would run them:

    - in a multiprocessing child (``multiprocessing.parent_process()`` set), multiprocessing's exit function first
      (its ``Finalize`` callbacks by priority, then the end of daemonic children), as ``Process._bootstrap`` runs it
      before threading's shutdown -- a non-daemon thread that only such a finalizer releases would otherwise be
      joined for ever;
    - threading's shutdown (its exit callbacks, e.g. ``concurrent.futures``', then the join of every non-daemon
      thread);
    - the ``atexit`` handlers (``logging.shutdown``, multiprocessing's exit function -- a no-op once run --,
      ``weakref.finalize`` callbacks kept for exit, torch's hooks, this package's trace flushes);
    - the flush of both standard streams; then ``os._exit(code)``.

    A failure in a step is reported and the exit goes on. A standard stream that cannot be flushed at the end makes
    the status 120, as CPython's own exit does. What is skipped: object destructors run by finalization and module
    teardown."""
    import atexit
    import multiprocessing
    import threading
    import traceback
    from multiprocessing import util

    def flush() -> bool:
        ok = True
        for stream in (sys.stdout, sys.stderr):
            if stream is None or getattr(stream, "closed", False):
                continue
            try:
                stream.flush()
            except Exception:
                ok = False
        return ok

    flush()
    steps = [getattr(threading, "_shutdown", None), getattr(atexit, "_run_exitfuncs", None)]
    if multiprocessing.parent_process() is not None:
        steps.insert(0, getattr(util, "_exit_function", None))
    for step in steps:
        if callable(step):
            try:
                step()
            except BaseException:
                traceback.print_exc()
    if not flush():
        try:
            os.write(2, b"exit_after_durable_outputs: a standard stream could not be flushed; exit status 120\n")
        except OSError:
            pass
        code = 120
    os._exit(code)


def _json_default(value: Any) -> Any:
    import numpy as np

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def read_source_manifest(store: Path) -> tuple[dict[str, Any], str]:
    """Parse and fingerprint exactly the same source manifest bytes."""
    path = store / MANIFEST
    if not path.is_file():
        raise ValueError(f"{store} is not sealed (no manifest.json)")
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def read_manifest(stage_dir: Path) -> dict[str, Any] | None:
    path = Path(stage_dir) / MANIFEST
    if not path.is_file():
        return None
    return json.loads(path.read_text())


# Key of a collect manifest that REFERENCES another run's sealed collect
# (simple_rl.reference) instead of holding rows of its own.
COLLECT_REFERENCE = "collect_reference"

# Key of a collect manifest whose rows pool several sealed collects (simple_rl.union), carried into every
# reference collect of it, so a derived run's manifest still says its rows are pooled.
UNION = "union"


def refuse_mixed_rule_collect(manifest: dict[str, Any], *, where: str) -> None:
    """Raise unless the collect's rows were all played under ONE draw-rule set.

    A union of collects made under different ``repetition_draw`` / ``draw_rule``
    sets has no single rule: its ``config.settings`` are the first source's, so a
    reader that takes one rule from them would apply that rule to every row,
    silently. Every such single-rule reader calls this first."""
    rules = list((manifest.get(UNION) or {}).get("accepted_rule_sets") or [])
    if len(rules) > 1:
        raise ValueError(f"{where}: this collect pools rows played under several draw-rule sets {rules} (a union "
                         "collect, or a reference to one); it has no single repetition_draw / draw_rule, and this "
                         "reader applies one rule to every row")


def resolve_collect_dir(collect_dir: Path) -> Path:
    """The directory holding a collect's rows: its own, or -- for a sealed
    reference collect -- the source run's collect it points at. Every reader of
    shards / games.jsonl goes through this; lineage.verify_stage re-checks the
    source's recorded sha256s before a stage is built on it."""
    manifest = read_manifest(collect_dir)
    ref = (manifest or {}).get(COLLECT_REFERENCE)
    return Path(ref["source_collect_dir"]) if ref else Path(collect_dir)


def stage_done(stage_dir: Path) -> bool:
    return (Path(stage_dir) / MANIFEST).is_file()


def write_manifest(stage_dir: Path, *, stage: str, config: dict[str, Any], inputs: dict[str, Any],
                   outputs: dict[str, Any], counts: dict[str, Any], seeds: dict[str, Any],
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the stage's completion record. Always the LAST write of a stage."""
    manifest = {
        "schema": "SIMPLE_RL_STAGE_V1", "stage": stage, "written_unix": time.time(),
        "config": config, "inputs": inputs, "outputs": outputs, "counts": counts,
        "seeds": seeds, "git": git_identity(), "runtime": runtime_identity(),
        **(extra or {}),
    }
    write_json_atomic(Path(stage_dir) / MANIFEST, manifest)
    seed_sha_cache(Path(stage_dir), {**_refs_hashed(inputs), **_refs_hashed(outputs)})
    return manifest


def run_dir_of(stage_dir: Path) -> Path | None:
    """The run dir that owns ``stage_dir`` (``<run>/gen_NNNN[/<stage>]``), or None."""
    for d in (Path(stage_dir), *Path(stage_dir).parents):
        if GENERATION_DIR.fullmatch(d.name):
            return d.parent
    return None


def generation_dirs(run_dir: Path) -> list[Path]:
    """The run's ``gen_NNNN`` dirs in the order of their numbers. As text ``gen_10000`` comes before ``gen_9999``."""
    return sorted((d for d in Path(run_dir).glob("gen_*") if GENERATION_DIR.fullmatch(d.name)), key=lambda d: int(d.name[4:]))


def newest_sealed(run_dir: Path, stage: str) -> Path | None:
    """The manifest of the newest generation whose ``stage`` is sealed, or None."""
    return next((d / stage / MANIFEST for d in reversed(generation_dirs(run_dir)) if stage_done(d / stage)), None)


def seed_sha_cache(stage_dir: Path, hashed: dict[str, tuple[list[int], str]]) -> None:
    """Record the digests a stage just computed for its manifest (resolved path ->
    (stamp taken before hashing, sha256)) in the run's sha cache, so the first
    resume does not re-read every model. A file whose stamp moved since it was
    hashed is skipped; a later change is caught by the stamp on lookup."""
    run_dir = run_dir_of(stage_dir)
    if run_dir is None or not hashed:
        return
    path = run_dir / SHA_CACHE
    try:
        data: dict[str, Any] = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    changed = False
    for key, (stamp, digest) in hashed.items():
        p = Path(key)
        if p.is_file() and stat_stamp(p.stat()) == stamp:
            data[key] = {"stamp": stamp, "sha256": digest}
            changed = True
    if changed:
        write_json_atomic(path, data)


def blocking_markers(run_dir: Path, extra_markers: list[Path] | tuple[Path, ...] = ()) -> list[str]:
    """Markers that forbid STARTING another stage, each with a reason.

    ``<run>/STOP`` stops the loop at the next boundary; ``<run>/PAUSE`` and any
    operator-named marker (``--pause-marker``, e.g. a GPU-window marker) refuse
    to start a stage while present. A dangling symlink counts as present.
    """
    found: list[str] = []
    for name, reason in ((STOP_FILE, "run STOP file"), (PAUSE_FILE, "run PAUSE file")):
        p = Path(run_dir) / name
        if p.exists() or p.is_symlink():
            found.append(f"{reason}: {p}")
    for marker in extra_markers:
        p = Path(marker).expanduser()
        if p.exists() or p.is_symlink():
            found.append(f"operator pause marker: {p}")
    return found


def seed_for(base: int, *parts: object) -> int:
    """Deterministic 63-bit seed derived from a base seed and stage labels."""
    h = hashlib.sha256(repr((int(base), *parts)).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def is_holdout_game(game_id: int, frac: float) -> bool:
    """The learner's hold-out split: a game is held out when sha256("holdout:<id>")
    falls below ``frac`` (re-exported by ``simple_rl.learn``; the sibling
    materialiser flags pairs with the same function)."""
    h = hashlib.sha256(f"holdout:{int(game_id)}".encode()).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64) < float(frac)
