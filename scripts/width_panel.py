"""Frozen request panel and private one-shot permit checks. No model imports."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

PIN = "99065c272caf0302ce3d005fbd71e33c3a9913e2"
SEAL = "2c59a787483d6892ce2a96f0c731c73846f37de33a69abe726f25319c63362a3"
END = 1797476400
REPS = 3
MODES = ("short", "split", "concat", "route")
PATHS = ("collect", "odds")
# Waves have a barrier after all their slots are submitted. All real rows.
CALLS = {
    "collect": [("root_sync", [128]), ("leaf", [384]), ("leaf", [1024])],
    "odds": [("root", [100]), ("leaf", [680, 680]), ("root", [12]), ("leaf", [64])],
}


def capacity(n: int) -> int:
    return n if n < 64 else (n + 1) // 2


def waves(path: str) -> list[list[dict[str, Any]]]:
    out, offset = [], 0
    for kind, rows in CALLS[path]:
        wave = []
        for slot, n in enumerate(rows):
            chunks = [min(n - i, 512) for i in range(0, n, 512)]
            wave.append(
                {
                    "kind": kind,
                    "slot": slot,
                    "start": offset,
                    "n": n,
                    "chunks": chunks,
                    "capacity": list(map(capacity, chunks)),
                }
            )
            offset += n
        out.append(wave)
    if offset != 1536:
        raise ValueError("panel size mismatch")
    return out


def plan() -> dict[str, Any]:
    # Rotate first position and mirror each series. Alternate path order.
    work = []
    for i in range(12):
        for j in range(2):
            path = PATHS[(i + j) % 2]
            start = (i + 2 * PATHS.index(path)) % 4
            seq = [MODES[(start + k) % 4] for k in [0, 1, 3, 2]]
            for mode in seq + seq[::-1]:
                work.append(
                    {
                        "id": len(work),
                        "block": i,
                        "g": 204 + i // 2,
                        "row": 1536 * (i % 2),
                        "path": path,
                        "mode": mode,
                        "repeats": REPS,
                    }
                )
    return {"seal": SEAL, "source": PIN, "paths": {p: waves(p) for p in PATHS}, "slots": work}


def digest() -> str:
    return hashlib.sha256(json.dumps(plan(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def calc(data: dict[str, Any]) -> dict[str, Any]:
    # Conditional on independently verified audit and time envelope.
    if set(data) != {"plan_sha", "slots"} or data["plan_sha"] != digest():
        raise ValueError("schedule mismatch")
    times = {}
    end = 0
    for expected, slot in zip(plan()["slots"], data["slots"], strict=True):
        if set(slot) != {"id", "start_ns", "end_ns"} or any(type(n) is not int for n in slot.values()):
            raise ValueError("invalid slot fields")
        a, b = slot["start_ns"], slot["end_ns"]
        if slot["id"] != expected["id"] or not end <= a < b:
            raise ValueError("invalid slot order or interval")
        end = b
        key = expected["path"], expected["block"], expected["mode"]
        times[key] = times.get(key, 0) + b - a
    ratios = []
    for i in range(12):
        path_ratios = []
        for p in PATHS:
            c = min(times[p, i, "split"], times[p, i, "concat"])
            path_ratios.append(Fraction(times[p, i, "route"], c))
        ratios.append(max(path_ratios))
    q = sorted(ratios)[9]
    return {
        "score_fraction": str(q),
        "score": float(q),
        "worst_by_block": list(map(float, ratios)),
        "conditional": "FAST_PATH" if q <= Fraction(99, 100) else "NO_SCREEN_PASS",
    }


def _regular(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path.name}")


def file_sha(path: Path) -> str:
    _regular(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path, expected: str) -> bytes:
    _regular(path)
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(f"wrong digest: {path.name}")
    return b


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate fields")
    return data


def _inventory(study: Path) -> dict[str, str]:
    if study.is_symlink() or not study.is_dir():
        raise ValueError("invalid study root")
    data = _read(study / "SHA256SUMS", SEAL)
    files: dict[str, str] = {}
    for row in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_][-A-Za-z0-9_.]*)", row)
        if not match or match[2] in files:
            raise ValueError("invalid study inventory")
        files[match[2]] = match[1]
    if {f.name for f in study.iterdir()} != {*files, "SHA256SUMS"}:
        raise ValueError("study membership changed")
    return files


def check_study(study: Path) -> None:
    """Verify the externally pinned inventory, including opaque files."""
    for name, expected in _inventory(study).items():
        if file_sha(study / name) != expected:
            raise ValueError(f"changed study file: {name}")


def _blocks(
    g: int, x: np.ndarray, mask: np.ndarray, records: list[dict[str, Any]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    import numpy as np

    if (
        x.dtype != np.float16
        or x.shape != (3072, 175, 8, 8)
        or not np.isfinite(x).all()
        or mask.shape != (len(x), 1858)
        or not np.isin(mask, (0, 1)).all()
        or (mask.sum(1) < 2).any()
    ):
        raise ValueError("unexpected panel")
    for board, row in zip(x, records, strict=True):
        raw = board.tobytes(order="C")
        h = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
        if (
            row["generation"] != g
            or row["sha256"] != hashlib.sha256(raw).hexdigest()
            or row["x_hash"] != str(h)
        ):
            raise ValueError("selection mismatch")
    return [
        (
            np.ascontiguousarray(x[i : i + 1536], np.float32),
            np.ascontiguousarray(mask[i : i + 1536], np.bool_),
        )
        for i in (0, 1536)
    ]


def load_inputs(study: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any], dict[str, Any]]:
    """Read only the two input arrays, identities and frozen score. Hash all files first."""
    import io

    import numpy as np

    check_study(study)
    files = _inventory(study)

    def data(name: str) -> bytes:
        return _read(study / name, files[name])

    fit = json.loads(data("fit.json"))
    cut = json.loads(data("cut.json"))
    beta = np.asarray(fit["beta"], dtype=np.float64)
    if (
        beta.shape != (256,)
        or not np.isfinite(beta).all()
        or not math.isfinite(fit["offset"])
        or not math.isfinite(cut["threshold"])
    ):
        raise ValueError("invalid coefficients")
    blocks = []
    for g in range(204, 210):
        records = json.loads(data(f"selection{g}.json"))["records"]
        with np.load(io.BytesIO(data(f"panel{g}.npz")), allow_pickle=False) as z:
            blocks.extend(_blocks(g, z["x"], z["legal_mask"], records))
    return blocks, fit, cut


SOFT = 1080
TOTAL = 1200
ENTRY = "scripts/bench_optional_width.py"
SUPERVISOR = "width_supervisor.py"


def check_flags(stop_all: Path, pause: Path) -> None:
    if stop_all.name != "STOP_ALL" or pause != stop_all.parent / "run_VH/loop/PAUSE":
        raise ValueError("wrong control paths")
    for path in stop_all, pause:
        if path.parent.resolve(strict=True) != path.parent or not path.parent.is_dir():
            raise ValueError("missing control directory or alias")
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise ValueError(f"control marker present: {path.name}")


def authorization(permit: Path, sha: str, supervisor: Path) -> dict[str, Any]:
    """Validate the externally approved bytes. An operator signs off the evidence."""
    if (
        any(k in os.environ for k in ("CAE_ALLOW_BUSY_GPU", "CAE_GPU_GATE_PASSED", "CAE_GPU_GATE_TEST"))
        or os.getenv("CUDA_VISIBLE_DEVICES") == ""
    ):
        raise ValueError("gate override, marker or hidden device")
    if (
        permit.resolve(strict=True) != permit
        or supervisor.name != SUPERVISOR
        or supervisor.resolve(strict=True) != supervisor
    ):
        raise ValueError("invalid permit or supervisor path")
    if any(os.environ.get(k) for k in ("CAE_BATCH_TRACE", "CAE_BUCKET_HIST", "CAE_ARRIVAL_TRACE",
                                       "CAE_NEURAL_WORK", "CUDA_LAUNCH_BLOCKING")):
        raise ValueError("instrumentation or forced synchronization")
    a = json.loads(_read(permit, sha), object_pairs_hook=_unique)
    if (
        a["approved"] is not True
        or a["waiters_exited"] is not True
        or a["study_sha256"] != SEAL
        or a["plan_sha"] != digest()
        or file_sha(supervisor) != a["supervisor_sha256"]
        or not re.fullmatch("[0-9a-f]{40}", a["revision"])
    ):
        raise ValueError("missing approval or wrong pin")
    root, study, out, py = (Path(a[k]) for k in ("root", "study", "out", "python"))
    bank = Path(a["stop_all"]).parent
    check_flags(Path(a["stop_all"]), Path(a["pause"]))
    if (
        root.resolve(strict=True) != root
        or study.resolve(strict=True) != study
        or not study.is_dir()
        or out.parent.resolve(strict=True) != out.parent
        or not out.parent.is_dir()
        or not out.name
        or any(out.is_relative_to(p) for p in (root, study, bank))
        or not py.is_absolute()
        or not py.name.startswith("python")
        or not py.is_file()
        or not os.access(py, os.X_OK)
    ):
        raise ValueError("invalid worktree, study, output or interpreter")
    if os.path.lexists(out):
        raise ValueError("output path already exists")
    expected = {
        "width": {"NOMINATE_TIMING_ONLY"},
        "VLR": {"AUDITED"},
        "VHD": {"AUDITED"},
        "VCP": {"AUDITED", "INADMISSIBLE"},
    }
    if a["evidence"].keys() != expected.keys():
        raise ValueError("incomplete evidence")
    for k, statuses in expected.items():
        e = a["evidence"][k]
        path = Path(e["path"])
        if e["status"] not in statuses or path.resolve(strict=True) != path or file_sha(path) != e["sha256"]:
            raise ValueError(f"unverified prerequisite: {k}")
    return a


def child_argv(a: dict[str, Any], permit: Path, until: int) -> list[str]:
    return [
        a["python"],
        "-IB",
        str(Path(a["root"]) / ENTRY),
        "--study",
        a["study"],
        "--out",
        a["out"],
        "--stop-all",
        a["stop_all"],
        "--pause",
        a["pause"],
        "--revision",
        a["revision"],
        "--until",
        str(until),
        "--permit",
        str(permit),
    ]


def _cmdline(pid: int) -> list[str]:
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")


def require_permit(
    permit: Path, study: Path, out: Path, stop_all: Path, pause: Path, revision: str, until: int
) -> None:
    """Before the gate, bind the direct parent, exact child argv, one-use claim and deadline."""
    import time

    pid = os.getppid()
    argv = _cmdline(pid)
    if len(argv) != 7 or argv[1] != "-IB" or argv[3:6] != ["--permit", str(permit), "--sha256"]:
        raise ValueError("missing private supervisor")
    a = authorization(permit, argv[6], Path(argv[2]))
    claim = out.with_name(out.name + ".claim.json")
    _regular(claim)
    c = json.loads(claim.read_bytes(), object_pairs_hook=_unique)
    root = Path(a["root"])
    if (
        Path(__file__).resolve() != root / "scripts/width_panel.py"
        or Path.cwd() != root
        or [str(study), str(out), str(stop_all), str(pause), revision]
        != [a[k] for k in ("study", "out", "stop_all", "pause", "revision")]
        or _cmdline(os.getpid()) != child_argv(a, permit, int(until))
        or c["pid"] != pid
        or c["argv"] != child_argv(a, permit, int(until))
        or c["permit_sha256"] != argv[6]
        or os.getppid() != pid
    ):
        raise ValueError("supervisor or job mismatch")
    t0 = c["start_ns"] // 10**9
    if (
        t0 + TOTAL > END
        or t0 + SOFT != until
        or not t0 <= time.time() < until
        or not 0 <= time.monotonic_ns() - c["mono_ns"] < SOFT * 10**9
    ):
        raise ValueError("invalid start or deadline")


if __name__ == "__main__":
    if sys.argv[1:] == ["schedule"]:
        print(json.dumps({"plan_sha": digest(), "plan": plan()}, sort_keys=True, indent=2))
    elif sys.argv[1:2] == ["score"] and len(sys.argv) == 3:
        data = json.loads(Path(sys.argv[2]).read_bytes(), object_pairs_hook=_unique)
        print(json.dumps(calc(data), sort_keys=True, indent=2))
    else:
        raise SystemExit("width_panel.py schedule | width_panel.py score intervals.json")
