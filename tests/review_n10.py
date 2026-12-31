"""A reviewer's faults for #2254: does the new file see what the old one saw? Review branch only."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "chess_anti_engine/uci/engine.py"
POOL = ROOT / "chess_anti_engine/uci/multi_gpu_pucv_pool.py"
OLD_F, NEW_F, NEXT_F = "tests/test_old_forfeits.py", "tests/test_uci_time_forfeits.py", "tests/test_uci_time_followups.py"
OLD_C, NEW_C = "tests/test_old_compact.py", "tests/test_pucv_pool_compact_forward.py"

MOVE = "            enc_view[:m] = enc_view[eval_rows]\n"
DUP_W = "        wdl[dup_rows] = wdl[dup_first]\n"
DUP_P = "        pol[dup_rows] = pol[dup_first]\n"
READ = '    dup_rows, dup_first = b["dup_rows"], b["dup_first"]\n'
# Named by the author but with no old-file result in his logs.
AUTHORS = [
    ("A: a duplicate gets the policy only", DUP_W, ""),
    ("A: a duplicate gets the value only", DUP_P, ""),
    ("A: the last duplicate is forgotten", DUP_P, "        pol[dup_rows[:-1]] = pol[dup_first[:-1]]\n"),
    ("A: the inputs are not moved together", MOVE, ""),
]
MINE = [
    ("dup_first is a place among the live rows", "    first_row = live[first_pos]\n", "    first_row = first_pos.astype(np.int32)\n"),
    ("dup_rows are places among the live rows", "    return eval_rows, live[~keep], first_row", "    return eval_rows, np.flatnonzero(~keep).astype(np.int32), first_row"),
    ("eval_rows are places among the live rows", "    eval_rows = live[keep]\n", "    eval_rows = np.flatnonzero(keep).astype(np.int32)\n"),
    ("inputs stay when only terminals went out", MOVE, '            if b["dup_rows"].size:\n                enc_view[:m] = enc_view[eval_rows]\n'),
    ("inputs stay when both kinds went out", MOVE, '            if not (b["dup_rows"].size and n_term):\n                enc_view[:m] = enc_view[eval_rows]\n'),
    ("only the first duplicate gets its value", DUP_W, "        wdl[dup_rows[:1]] = wdl[dup_first[:1]]\n"),
    ("the last duplicate gets no value", DUP_W, "        wdl[dup_rows[:-1]] = wdl[dup_first[:-1]]\n"),
    ("a duplicate gets the value of the row above", DUP_W, "        wdl[dup_rows] = wdl[dup_rows - 1]\n"),
    ("the duplicates of the batch prepared last are used", READ,
     '    dup_rows, dup_first = _LAST[0]\n    keep_in = dup_rows < n\n    dup_rows, dup_first = dup_rows[keep_in], dup_first[keep_in]\n'),
    ("no compaction with duplicates alone", "        if cache is None and eval_rows.size < n:\n", "        if cache is None and n_term and eval_rows.size < n:\n"),
    ("no compaction with terminals alone", "        if cache is None and eval_rows.size < n:\n", '        if cache is None and b["dup_rows"].size:\n'),
    ("the compacted forward goes to slot 0", "                handle = submit_async(evaluator, m, slot=slot)\n", "                handle = submit_async(evaluator, m, slot=0)\n"),
    ("one row too few is forwarded and the last repeated", "                handle = submit_async(evaluator, m, slot=slot)\n",
     "                enc_view[m - 1] = enc_view[max(0, m - 2)]\n                handle = submit_async(evaluator, m, slot=slot)\n"),
    ("the count of forwarded rows is the batch's", "        return len(pending[3])\n    return 0\n", "        return int(pending[2])\n    return 0\n"),
]
LATE_THREAD = ("no fault, the eval's thread 60 ms late",
               "        def run() -> None:\n            try:\n                box[\"move\"] = self._worker.fresh_root_policy_bestmove(\n",
               "        def run() -> None:\n            time.sleep(0.06)\n            try:\n                box[\"move\"] = self._worker.fresh_root_policy_bestmove(\n")
PAUSE = ("no fault, the process pauses 60 ms",
         "        move, source = self._clock_exhausted_move(\n",
         "        time.sleep(0.06)\n        move, source = self._clock_exhausted_move(\n")
WAIT = "        timeout = _FRESH_EVAL_TIMEOUT_S if budget_s is None else min(_FRESH_EVAL_TIMEOUT_S, budget_s)\n"
ENGINE_FAULTS = [
    LATE_THREAD, PAUSE,
    ("A: no eval at all", "            if budget_s < _CLOCK_EXHAUSTED_MIN_EVAL_S:\n", "            if True:\n"),
    ("A: the eval's answer is dropped", '        move = box.get("move")\n        return move if isinstance(move, str) else None\n', "        return None\n"),
    ("A: the root's prior is not asked", '            ("root_policy", "root_policy_bestmove", {}),\n', ""),
    ("A: the wait does not heed its budget", WAIT, "        timeout = _FRESH_EVAL_TIMEOUT_S\n"),
    ("A: the budget is read as milliseconds", "min(_FRESH_EVAL_TIMEOUT_S, budget_s)\n", "min(_FRESH_EVAL_TIMEOUT_S, budget_s / 1000)\n"),
    ("the wait is always nought", WAIT, "        timeout = 0.0\n"),
    ("an eval needs 30 ms at least", "_CLOCK_EXHAUSTED_MIN_EVAL_S = 0.005\n", "_CLOCK_EXHAUSTED_MIN_EVAL_S = 0.03\n"),
    ("the whole clock for the eval", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.05\n", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 1.0\n"),
    ("the budget is taken in milliseconds", "            return self._bounded_fresh_eval(root, searchmoves, budget_s)\n\n        return self._unsearched_move(",
     "            return self._bounded_fresh_eval(root, searchmoves, budget_s * 1000)\n\n        return self._unsearched_move("),
    ("the previous tree is asked after the prior", '            ("prev_tree", "reply_book_bestmove", {}),\n            ("root_policy", "root_policy_bestmove", {}),\n',
     '            ("root_policy", "root_policy_bestmove", {}),\n            ("prev_tree", "reply_book_bestmove", {}),\n'),
]


def failed(test: str, *more: str, limit_s: float = 900) -> tuple[list[str], float]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    with (ROOT / "out.log").open("w") as log:
        try:
            subprocess.run([sys.executable, "-u", "-m", "pytest", "-q", "-s", "--tb=line", f"--junitxml={out}", *more, test],
                           cwd=ROOT, check=False, stdout=log, stderr=log, timeout=limit_s, env=env)
        except subprocess.TimeoutExpired:  # subprocess.run has ended it
            return ["HANGS"], limit_s
    took = round(time.monotonic() - began, 1)
    if not out.exists():
        return ["NO REPORT " + (ROOT / "out.log").read_text()[-1500:]], took
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) >= 9, (ROOT / "out.log").read_text()[-3000:]
    return sorted(str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None), took


def planted(path: Path, fault: tuple[str, str, str], tests: list[str]) -> None:
    name, there, instead = fault
    text = path.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    changed = text.replace(there, instead)
    if "_LAST[0]" in instead:  # the pool remembers the last prepared batch's duplicates
        call = "        cache = self._cache\n        if cache is None and eval_rows.size < n:\n"
        assert changed.count(call) == 1
        changed = changed.replace(call, '        _LAST[0] = (b["dup_rows"], b["dup_first"])\n' + call)
        changed = changed.replace("_NO_ROWS = np.empty(0, dtype=np.int32)\n", "_NO_ROWS = np.empty(0, dtype=np.int32)\n_LAST = [(_NO_ROWS, _NO_ROWS)]\n", 1)
    path.write_text(changed)
    try:
        for test in tests:
            seen, took = failed(test)
            short = [s.replace("test_compacted_forward_builds_the_identical_tree", "tree") for s in seen]
            print(f"{'SEEN  ' if seen else 'MISSED'} | {name} | {test} | {took} s | {short}", flush=True)
    finally:
        path.write_text(text)


part = sys.argv[1]
if part == "new":
    for test in (NEW_C, OLD_C):
        seen, took = failed(test, "-p", "review_cover")
        print(f"NO FAULT | {test} | {took} s | {seen}", flush=True)
        print("\n".join(line for line in (ROOT / "out.log").read_text().splitlines() if "COVER |" in line), flush=True)
    for f in [*AUTHORS, *MINE]:
        planted(POOL, f, [NEW_C])
    for f in ENGINE_FAULTS:
        planted(ENGINE, f, [OLD_F, NEW_F, NEXT_F])
elif part.startswith("old-"):
    for f in [*AUTHORS, *MINE][int(part[-1]) - 1::2]:
        planted(POOL, f, [OLD_C])
elif part == "extra":
    late = (LATE_THREAD[0].replace("60", "200"), LATE_THREAD[1], LATE_THREAD[2].replace("0.06", "0.2"))
    early = ("A: the eval comes before the known moves", "        for source, name, extra in tiers:\n            reader = getattr(self._worker, name, None)\n",
             "        if fresh_eval is not None and isinstance(early := fresh_eval(), str):\n            return early, \"fresh_root_eval\"\n        for source, name, extra in tiers:\n            reader = getattr(self._worker, name, None)\n")
    planted(ENGINE, early, [OLD_F, NEW_F, NEXT_F])
    nought = next(f for f in ENGINE_FAULTS if f[0] == "the wait is always nought")
    for f in (late, nought):
        for _ in range(3):
            planted(ENGINE, f, [NEW_F])
            print("\n".join(line[:300] for line in (ROOT / "out.log").read_text().splitlines() if "Error" in line or line.startswith("FAILED")), flush=True)
    load = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4 * (os.cpu_count() or 1))]
    try:
        for k in range(8):
            seen, took = failed(NEW_F)
            print(f"BUSY | {k} | {took} s | {seen}", flush=True)
            print("\n".join(line[:300] for line in (ROOT / "out.log").read_text().splitlines() if line.startswith("FAILED")), flush=True)
    finally:
        for p in load:
            p.kill()
else:
    raise SystemExit(part)
print("DONE", part)
