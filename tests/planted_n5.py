"""Side branch only. The new test file against main's two modules, then with one fault planted at a time."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

NEW = "tests/test_shard_small_field_chunks.py"
S, D = Path("chess_anti_engine/replay/shard.py"), Path("chess_anti_engine/replay/dataset.py")
CHUNK = "return (rows if row_bytes < 512 else min(rows, 512), *arr.shape[1:])"
TYPE = 'if name in arrs and checked(name) and _dtype_of(arrs[name]).kind == "f":'
FAULTS: dict[str, list[tuple[Path, str, str]]] = {
    "every field in 512-row chunks": [(S, CHUNK, "return (min(rows, 512), *arr.shape[1:])")],
    "every field in one chunk": [(S, CHUNK, "return (rows, *arr.shape[1:])")],
    "limit counts elements, not bytes": [(S, "int(arr.dtype.itemsize) * math.prod", "math.prod")],
    "limit at 256 bytes": [(S, "row_bytes < 512 else", "row_bytes < 256 else")],
    "missing tag stored as 0": [(S, """            arrs[spec.arr] = zeros_for_storage_field(
                spec.arr, n=n, x_planes=x_planes, policy_size=policy_size,
            )""", """            arrs[spec.arr] = np.zeros_like(zeros_for_storage_field(
                spec.arr, n=n, x_planes=x_planes, policy_size=policy_size,
            ))""")],
    "missing tag flagged as present": [(S, """            v = getattr(s, src, None)
            if v is not None:
                arrs[target][i] = cast(v)  # pyright: ignore[reportCallIssue]
                arrs[has][i] = 1""", """            v = getattr(s, src, None)
            if v is not None:
                arrs[target][i] = cast(v)  # pyright: ignore[reportCallIssue]
            if v is not None or src == "is_network_turn" and target in arrs:
                arrs[has][i] = 1""")],
    "missing tag collated as 0": [(D, '"is_network_turn": np.ones((n,), dtype=np.bool_)',
                                   '"is_network_turn": np.zeros((n,), dtype=np.bool_)')],
    "no type check": [(S, TYPE, "if False:")],
    "type check refuses every float": [(S, "if not (np.isfinite(value) & (value == np.trunc(value))).all():", "if True:")],
    "type check lets NaN and Inf through": [(S, "np.isfinite(value) & (value == np.trunc(value))",
                                             "~np.isfinite(value) | (value == np.trunc(value))")],
    "type check on fields nobody asked for": [(S, TYPE, TYPE.replace(" and checked(name)", ""))],
    "type check forgets the flags": [(S, "    *(s.flag for s in _OPTIONAL_FIELD_SPECS),\n)\n", ")\n")],
    "type check forgets the values": [(S, '    *(s.arr for s in _OPTIONAL_FIELD_SPECS if s.dtype.kind in "iu"),\n', "")],
}


def run(name: str, *, expect_failure: bool) -> bool:
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", NEW],
                          capture_output=True, text=True, check=False)
    failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    tail = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr[-500:]
    good = (done.returncode == 1 and bool(failed)) if expect_failure else done.returncode == 0
    print(f"\n### {name}: {'as wanted' if good else 'NOT AS WANTED'} | {tail}")
    for line in failed:
        print("   ", line[:230])
    if not good and not expect_failure:
        print(done.stdout[-6000:])
    return good


def main() -> None:
    kept = {p: p.read_text() for p in (S, D)}
    ok = run("unchanged", expect_failure=False)
    for path in kept:
        path.write_text(subprocess.run(["git", "show", f"{os.environ.get('N5_BASE', 'main-ref')}:{path}"], capture_output=True, text=True,
                                       check=True).stdout)
    ok &= run("main's two modules", expect_failure=True)
    for name, edits in FAULTS.items():
        for path, text in kept.items():
            path.write_text(text)
        for path, old, new in edits:
            text = path.read_text()
            if text.count(old) != 1:
                raise SystemExit(f"{name}: {text.count(old)} places for the fault")
            path.write_text(text.replace(old, new))
        ok &= run(name, expect_failure=True)
    for path, text in kept.items():
        path.write_text(text)
    print("\nALL AS WANTED" if ok else "\nNOT ALL AS WANTED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
