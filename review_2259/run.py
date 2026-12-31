"""The reviewer's checks of #2259, one part a job."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

M = Path("chess_anti_engine/selfplay/manager.py")
C = Path("chess_anti_engine/mcts/_mcts_tree.c")
NEW = "tests/test_selfplay_tree_reset_memory.py"
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0", "PYTHONPATH": "."}

RESET_END = "        memset(self->tree.hash_table, -1, self->tree.ht_cap * sizeof(int32_t));\n    Py_RETURN_NONE;"
# With REVIEW_POISON set, a reset fills every buffer that it keeps with rubbish. Whatever a search still reads of an
# earlier node then changes the games or crashes. The board index and the table keep what the reset itself wrote.
POISON = """        memset(self->tree.hash_table, -1, self->tree.ht_cap * sizeof(int32_t));
    if (getenv("REVIEW_POISON")) {
        TreeData *t = &self->tree;
        size_t n = (size_t)t->node_cap, c = (size_t)t->child_cap, b = (size_t)t->cb_pool_cap;
        memset(t->N, 0x5B, n * 4); memset(t->W, 0x5B, n * 8); memset(t->prior, 0x5B, n * 8);
        memset(t->expanded, 0x5B, n); memset(t->parent, 0x5B, n * 4); memset(t->action_from_parent, 0x5B, n * 4);
        memset(t->num_children, 0x5B, n * 4); memset(t->children_offset, 0x5B, n * 4);
        memset(t->virtual_loss, 0x5B, n * 4); memset(t->solved, 1, n); memset(t->has_solved_child, 1, n);
        memset(t->node_hash, 0x5B, n * 8); memset(t->child_action, 0x5B, c * 4); memset(t->child_node, 0x5B, c * 4);
        if (b) { memset(t->cb_pool, 0x5B, b * sizeof(CBoard)); memset(t->cb_raw, 0x5B, b * 8); }
    }
    Py_RETURN_NONE;"""
GSS = ("static PyObject *MCTSTree_reset(MCTSTreeObject *self, PyObject *Py_UNUSED(args)) {\n"
       "    /* Pending batches contain node ids from the discarded tree. Reject\n"
       "     * their continuation before those ids can be allocated again. */\n")
# name, file, old, new
FAULTS = [
    ("a reused node keeps its virtual loss", C, "    __atomic_store_n(&t->virtual_loss[id], 0, __ATOMIC_RELAXED);\n", ""),
    ("a reused node keeps its value sum", C, "    atomic_store_double(&t->W[id], 0.0);\n", ""),
    ("a reused node stays expanded", C, "    t->expanded[id] = 0;\n", ""),
    ("a reused node keeps its children", C, "    t->num_children[id] = 0;\n", ""),
    ("a reused node keeps its prior", C, "    t->prior[id] = prior_val;\n", "    if (id < 0) t->prior[id] = prior_val;\n"),
    ("a reused node keeps the mark of a solved child", C, "    t->has_solved_child[id] = 0;\n", ""),
    ("a reused board slot keeps its raw value", C, "        t->cb_raw[slot] = NAN;\n", ""),
    ("the reset keeps the child count", C, "    self->tree.child_count = 0;\n", ""),
    ("the reset keeps the board count", C, "    self->tree.cb_pool_count = 0;\n", ""),
    ("the reset keeps a pending search", C, GSS + "    gss_free(&self->gsim);\n", GSS),
    ("the limit is 0", M, "_TREE_KEEP_BYTES = 256 * 1024 * 1024\n", "_TREE_KEEP_BYTES = 0\n"),
    ("the limit is never reached", M, "_TREE_KEEP_BYTES = 256 * 1024 * 1024\n", "_TREE_KEEP_BYTES = 1 << 50\n"),
    ("the reset comes at 5,000,000 nodes", M, "_TREE_RESET_NODES = 500_000\n", "_TREE_RESET_NODES = 5_000_000\n"),
    ("the roots outlive the reset", M, "state.root_ids[_i] = -1\n                if on_timing", "pass\n                if on_timing"),
]


def build() -> None:
    subprocess.run(["uv", "sync", "--locked", "--extra", "dev", "--extra", "cpu", "--reinstall-package", "chess-anti-engine"], check=True,
                   capture_output=True)


def change(path: Path, old: str, new: str) -> str:
    text = path.read_text()
    assert text.count(old) == 1, (path, old, text.count(old))
    path.write_text(text.replace(old, new))
    return text


def pytest(*args: str, env: dict[str, str] = ENV, quiet: bool = True) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], text=True, capture_output=quiet, check=False, env=env)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def tests() -> int:
    return pytest(NEW, "tests/test_c_core_required.py", "tests/test_required_methods.py", "tests/test_mcts_c_tree_reset_lifecycle.py",
                  "tests/test_mcts_c_tree.py", "tests/test_mcts_transposition_census.py", "tests/test_drop_unread.py", "tests/test_players_stay.py",
                  "tests/test_simple_rl_carry.py", quiet=False)[0]


def collects() -> int:
    bad, _ = pytest("-s", "tests/test_review_2259_collects.py", quiet=False)
    text = change(C, RESET_END, POISON)
    build()
    print("== the same, with every kept buffer filled with rubbish at the reset", flush=True)
    bad += pytest("-s", "tests/test_review_2259_collects.py", env={**ENV, "REVIEW_BUILD": "yes"}, quiet=False)[0]
    bad += pytest(NEW, "tests/test_mcts_c_tree_reset_lifecycle.py", "tests/test_mcts_c_tree.py", env={**ENV, "REVIEW_POISON": "1"}, quiet=False)[0]
    # Is the rubbish really there? A node that keeps it has to be seen.
    before = change(C, FAULTS[2][2], "")
    build()
    code, out = pytest(NEW, env={**ENV, "REVIEW_POISON": "1"})
    print("rubbish and a reused node that stays expanded:", "SEEN" if code else "NOT SEEN", code, out[-400:], flush=True)
    bad += code == 0
    C.write_text(before)
    C.write_text(text)
    return int(bad)


def tables() -> int:
    """The strict tablebase cases, one process each: the tables are loaded once a process."""
    bad = 0
    for build_ in ("no", "yes"):
        if build_ == "yes":
            change(C, RESET_END, POISON)
            build()
        for case in ("strict tables", "strict tables, moves drawn"):
            for drop in ("all", "drop"):
                for cache in ("no cache", "cache"):
                    node = f"tests/test_review_2259_collects.py::test_equal[{case}-{drop}-{cache}]"
                    code, out = pytest("-s", node, env={**ENV, "REVIEW_BUILD": build_})
                    print("PASSED" if code == 0 else "FAILED", *[x for x in out.splitlines() if "resets" in x and "rows" in x][:1], out[-900:] if code else "", flush=True)
                    bad += code != 0
    return bad


def replay(only: str = "") -> int:
    """At full size, with the real limits: main's manager, this one, and this one with rubbish in every kept buffer."""
    head, main = M.read_text(), Path("review_2259/manager_main.txt").read_text()
    assert head != main
    change(C, RESET_END, POISON)
    build()
    bad = 0
    next_pin = '{"gumbel_leaf_cache_entries": 16384, "drop_unread": true}'
    for name, extra, args, plies in (("as the line plays now", "{}", ["256"], "450"), ("as the next pin may play", next_pin, ["256"], "450"),
                                     ("trees carried, any twofold", '{"tree_reuse": true, "repetition_draw": "any_twofold"}', ["128"], "200"),
                                     ("800 simulations a ply", "{}", ["128", "800", "800"], "22")):
        if only not in name:
            continue
        print("==", name, flush=True)
        seen = set()
        for arm in ("main", "head", "rubbish"):
            M.write_text(main if arm == "main" else head)
            env = {**ENV, "REPLAY_EXTRA": extra, "REPLAY_PLIES": plies, **({"REVIEW_POISON": "1"} if arm == "rubbish" else {})}
            r = subprocess.run([sys.executable, "-B", "review_2259/replay.py", arm, *args], env=env, text=True, capture_output=True, check=False)
            print("\n".join(x for x in r.stdout.splitlines() if "digest" in x or "at a reset" in x), r.stderr[-2500:] if r.returncode else "", flush=True)
            bad += r.returncode != 0
            seen.add(r.stdout.split("digest ")[1].split()[0] if r.returncode == 0 else f"failed {arm}")
        M.write_text(head)
        print("EQUAL GAMES AND ROWS" if len(seen) == 1 else f"DIFFERENT: {seen}", flush=True)
        bad += len(seen) != 1
    return int(bad)


def faults(only: Path | None = None) -> int:
    for name, path, old, new in FAULTS:
        if only not in (None, path):
            continue
        text = change(path, old, new)
        try:
            if path is C:
                build()
            code, out = pytest(NEW)
            failed = [x.split(" - ")[0] for x in out.splitlines() if x.startswith(("FAILED", "ERROR"))]
            print("SEEN  " if code else "MISSED", name, code, failed or out[-200:], flush=True)
        finally:
            path.write_text(text)
    build()
    code, out = pytest(NEW)
    print("clean code again:", code, out[-200:])
    return code


if __name__ == "__main__":
    sys.exit(bool({"tests": tests, "collects": collects, "replay": replay, "faults": faults, "python": lambda: faults(M), "tables": tables, "carried": lambda: replay("carried")}[sys.argv[1]]()))
