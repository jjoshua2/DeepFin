"""Faults planted in the engine and in the PUCT pool; the old and the new tests must see the same ones. This branch only."""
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

LATE_THREAD = ("a busy machine starts the eval's thread 60 ms late",
               "        def run() -> None:\n            try:\n                box[\"move\"] = self._worker.fresh_root_policy_bestmove(\n",
               "        def run() -> None:\n            time.sleep(0.06)\n            try:\n                box[\"move\"] = self._worker.fresh_root_policy_bestmove(\n")
PAUSE = ("the process pauses 60 ms before the answer is chosen",
         "        move, source = self._clock_exhausted_move(\n",
         "        time.sleep(0.06)\n        move, source = self._clock_exhausted_move(\n")
ENGINE_FAULTS = [
    ("twice the share of the clock", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.05\n", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.10\n"),
    ("a share a little too large", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.05\n", "_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.051\n"),
    ("the time already spent is not taken off", "min_eval_s, answer_by_ms / 1000.0 - (self._clock() - go_received_at),", "min_eval_s, answer_by_ms / 1000.0,"),
    ("no budget is handed on", "            return self._bounded_fresh_eval(root, searchmoves, budget_s)\n\n        return self._unsearched_move(",
     "            return self._bounded_fresh_eval(root, searchmoves, None)\n\n        return self._unsearched_move("),
    ("no eval at all", "            if budget_s < _CLOCK_EXHAUSTED_MIN_EVAL_S:\n", "            if True:\n"),
    ("the eval's answer is dropped", '        move = box.get("move")\n        return move if isinstance(move, str) else None\n', "        return None\n"),
    ("the eval comes before the known moves", "        for source, name, extra in tiers:\n            reader = getattr(self._worker, name, None)\n",
     "        if fresh_eval is not None and isinstance(early := fresh_eval(), str):\n            return early, \"fresh_root_eval\"\n        for source, name, extra in tiers:\n            reader = getattr(self._worker, name, None)\n"),
    ("the root's prior is not asked", '            ("root_policy", "root_policy_bestmove", {}),\n', ""),
    ("the wait does not heed its budget", "        timeout = _FRESH_EVAL_TIMEOUT_S if budget_s is None else min(_FRESH_EVAL_TIMEOUT_S, budget_s)\n", "        timeout = _FRESH_EVAL_TIMEOUT_S\n"),
    ("the wait takes its budget for milliseconds", "min(_FRESH_EVAL_TIMEOUT_S, budget_s)\n", "min(_FRESH_EVAL_TIMEOUT_S, budget_s / 1000)\n"),
]
POOL_FAULTS = [
    ("a duplicate gets the first row's output", "first_row[inverse[~keep]].astype(np.int32)", "np.full(int((~keep).sum()), live[0], np.int32)"),
    ("a duplicate gets nothing", "    if dup_rows.size:\n", "    if False:\n"),
    ("a duplicate gets the policy only", "        wdl[dup_rows] = wdl[dup_first]\n", ""),
    ("a duplicate gets the value only", "        pol[dup_rows] = pol[dup_first]\n", ""),
    ("the last duplicate is forgotten", "        pol[dup_rows] = pol[dup_first]\n", "        pol[dup_rows[:-1]] = pol[dup_first[:-1]]\n"),
    ("policies one row off", "        pol[eval_idx] = eval_outputs[0][:m]\n", "        pol[eval_idx] = np.roll(eval_outputs[0][:m], 1, axis=0)\n"),
    ("values one row off", "        wdl[eval_idx] = eval_outputs[1][:m]\n", "        wdl[eval_idx] = np.roll(eval_outputs[1][:m], 1, axis=0)\n"),
    ("the last two policies change places", "        pol[eval_idx] = eval_outputs[0][:m]\n",
     "        pol[eval_idx] = eval_outputs[0][:m]\n        pol[eval_idx[-2:]] = pol[eval_idx[-2:][::-1]].copy()\n"),
    ("the inputs are not moved together", "            enc_view[:m] = enc_view[eval_rows]\n", ""),
    ("the inputs are not moved together when there are duplicates", "            enc_view[:m] = enc_view[eval_rows]\n", "            if not b[\"dup_rows\"].size:\n                enc_view[:m] = enc_view[eval_rows]\n"),
    ("one input of the last row is wrong", "            enc_view[:m] = enc_view[eval_rows]\n", "            enc_view[:m] = enc_view[eval_rows]\n            enc_view[m - 1, 0, 0, 0] += 1.0\n"),
    ("the last input of the last row is wrong", "            enc_view[:m] = enc_view[eval_rows]\n", "            enc_view[:m] = enc_view[eval_rows]\n            enc_view[m - 1, -1, -1, -1] += 1.0\n"),
    ("terminal rows go to the device", "    live = np.flatnonzero(is_term[:n] == 0).astype(np.int32)\n", "    live = np.arange(n, dtype=np.int32)\n"),
    ("duplicates go to the device", "    if first_pos.size == live.size:\n", "    if True:\n"),
    ("rows in the order of the leaf ids", "    eval_rows = live[keep]\n", "    eval_rows = first_row\n"),
]


def failed(tests: list[str], limit_s: float = 900) -> tuple[list[str], float]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    with (ROOT / "out.log").open("w") as log:
        try:
            subprocess.run([sys.executable, "-u", "-m", "pytest", "-q", "--tb=line", "--durations=8", f"--junitxml={out}", *tests],
                           cwd=ROOT, check=False, stdout=log, timeout=limit_s)
        except subprocess.TimeoutExpired:  # subprocess.run has ended it
            return ["HANGS"], limit_s
    took = round(time.monotonic() - began, 1)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) >= 9, (ROOT / "out.log").read_text()[-3000:]
    return sorted(str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None), took


def planted(path: Path, fault: tuple[str, str, str], tests: list[str]) -> None:
    name, there, instead = fault
    text = path.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    path.write_text(text.replace(there, instead))
    try:
        for test in tests:
            seen, took = failed([test])
            print(f"{'SEEN  ' if seen else 'PASSED'} | {name} | {test} | {took} s | {seen}", flush=True)
    finally:
        path.write_text(text)


def clean(tests: list[str]) -> None:
    for test in tests:
        seen, took = failed([test])
        print(f"NO FAULT | {test} | {took} s | {seen}", flush=True)
        print("\n".join(line for line in (ROOT / "out.log").read_text().splitlines() if " call " in line or " passed" in line), flush=True)


def busy() -> None:
    """Both files' at-once tests, 40 times each, beside four busy programs a processor."""
    load = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(4 * (os.cpu_count() or 1))]
    pick = "with_nothing_known or spends_only_a_small_share or sources_are_tried_in_order"
    try:
        for test in (OLD_F, NEW_F):
            red: dict[str, int] = {}
            for _ in range(40):
                out = ROOT / "out.xml"
                out.unlink(missing_ok=True)
                subprocess.run([sys.executable, "-m", "pytest", "-q", "-k", pick, f"--junitxml={out}", test], cwd=ROOT, check=False, stdout=subprocess.DEVNULL)
                cases = list(ET.parse(out).getroot().iter("testcase"))
                assert len(cases) == 3, len(cases)
                for c in cases:
                    red[str(c.get("name"))] = red.get(str(c.get("name")), 0) + (c.find("failure") is not None)
            print("BUSY | 40 runs |", test, "| failures", red, flush=True)
    finally:
        for p in load:
            p.kill()


def stats() -> None:
    """How many rows of each kind the old and the new stand-in's searches meet, and whether equal rows give equal bits."""
    import numpy as np
    import pytest

    import tests.test_old_compact as old
    import tests.test_pucv_pool_compact_forward as new

    for module in (old, new):
        with pytest.MonkeyPatch.context() as mp:
            for name in sorted(module._POSITIONS):
                board = module._board(*module._POSITIONS[name])
                _, s, ev = module._search(board, sims=600, gather=32, compact=True, monkeypatch=mp)
                pol, _, _ = ev.evaluate_inplace_async(0) if not ev.forwarded else (np.stack([ev.forwarded[-1][0] @ ev._w_pol]) if module is old else np.stack([ev.forwarded[-1][0] @ ev._w_mid @ ev._w_pol]), None, None)
                print(f"ROWS | {module.__name__} | {name} | leaves {s.leaves} evaluated {s.evaluated_rows} terminal {s.terminal_leaves} "
                      f"duplicate {s.duplicate_leaves} | logits' spread {pol.std():.2f}", flush=True)
    ev = new._RowwiseEvaluator(max_batch=64)
    rng = np.random.default_rng(5)
    row = (rng.random(new._PLANES * 64) < 0.07).astype(np.float32)
    want, differ, keep = None, 0, []
    for k in range(4000):
        keep.append(np.empty(1 + 13 * (k % 97), np.uint8))
        n = 1 + k % 64
        ev._bufs[0][:n] = 0
        ev._bufs[0][k % n] = row.reshape(new._PLANES, 8, 8)
        ev.forwarded.clear()
        pol, wdl, _ = ev.evaluate_inplace_async(n)
        got = pol[k % n].tobytes() + wdl[k % n].tobytes()
        want = got if want is None else want
        differ += got != want
    print("BITS | the same row 4000 times in batches of 1 to 64, at every place | other bits:", differ, flush=True)
    for k in range(10):
        seen, took = failed([NEW_C])
        print("AGAIN", k, took, seen, flush=True)


part = sys.argv[1]
if part == "forfeits":
    clean([OLD_F, NEW_F, NEXT_F])
    for f in (LATE_THREAD, PAUSE):
        planted(ENGINE, f, [OLD_F, NEW_F])
    for f in ENGINE_FAULTS:
        planted(ENGINE, f, [OLD_F, NEW_F, NEXT_F])
elif part == "busy":
    busy()
elif part == "compact-new":
    clean([NEW_C])
    for f in POOL_FAULTS:
        planted(POOL, f, [NEW_C])
elif part.startswith("compact-old-"):
    # Seen on another machine already: the old file under these four.
    done = {"a duplicate gets the policy only", "a duplicate gets the value only", "the last duplicate is forgotten", "the inputs are not moved together"}
    for f in [f for f in POOL_FAULTS if f[0] not in done][int(part[-1]) - 1::2]:
        planted(POOL, f, [OLD_C])
elif part == "compact-stats":
    stats()
else:
    raise SystemExit(part)
print("DONE", part)
