"""Planted faults, one at a time: the new tests have to see each."""
import subprocess
import sys
from pathlib import Path

M = Path("chess_anti_engine/selfplay/manager.py")
C = Path("chess_anti_engine/mcts/_mcts_tree.c")
NAME = "chess-anti-engine"
TEST = "tests/test_selfplay_tree_reset_memory.py"
FAULTS = [
    ("main's own manager.py", M, None, Path("checks_n6/manager_main.txt").read_text()),
    ("always gives the memory back", M, "    if tree.footprint_bytes() > _TREE_KEEP_BYTES:", "    if True:"),
    ("never gives it back", M, "    if tree.footprint_bytes() > _TREE_KEEP_BYTES:", "    if False:"),
    ("the comparison turned round", M, "    if tree.footprint_bytes() > _TREE_KEEP_BYTES:",
     "    if tree.footprint_bytes() < _TREE_KEEP_BYTES:"),
    ("limit off by one", M, "    if tree.footprint_bytes() > _TREE_KEEP_BYTES:",
     "    if tree.footprint_bytes() >= _TREE_KEEP_BYTES:"),
    ("the kept tree is not emptied", M, "        tree.reset()\n", "        pass\n"),
    ("C: reset leaves the transposition table", C,
     "        memset(self->tree.hash_table, -1, self->tree.ht_cap * sizeof(int32_t));\n    Py_RETURN_NONE;",
     "        (void)0;\n    Py_RETURN_NONE;"),
    ("C: reset leaves the board slots", C,
     "        memset(self->tree.cb_slot, -1, (size_t)self->tree.cb_slot_cap * sizeof(int32_t));\n    self->tree.cb_pool_count = 0;",
     "        (void)0;\n    self->tree.cb_pool_count = 0;"),
    ("C: a reused node keeps its solved state", C, "    t->solved[id] = SOLVED_UNKNOWN;\n", ""),
    ("C: a reused node keeps the mark of a solved child", C, "    t->has_solved_child[id] = 0;\n", ""),
    ("C: a reused node keeps its visits", C, "    __atomic_store_n(&t->N[id], 0, __ATOMIC_RELAXED);\n", ""),
]


def build() -> None:
    subprocess.run(["uv", "sync", "--locked", "--extra", "dev", "--extra", "cpu", "--reinstall-package", NAME], check=True)


missed = 0
for name, path, old, new in FAULTS:
    text = path.read_text()
    if old is not None:
        assert text.count(old) == 1, (name, text.count(old))
    path.write_text(new if old is None else text.replace(old, new))
    try:
        if path is C:
            build()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST], text=True, capture_output=True, check=False)
        failed = [x.split(" - ")[0] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]
        print("SEEN  " if r.returncode == 1 and failed else "MISSED", name, r.returncode, failed, flush=True)
        missed += not (r.returncode == 1 and failed)
    finally:
        path.write_text(text)
build()
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST], text=True, capture_output=True, check=False)
print("clean code again:", r.returncode, r.stdout[-300:])
print("missed", missed)
sys.exit(bool(missed or r.returncode))
