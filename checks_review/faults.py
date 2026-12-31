"""A reviewer's planted faults for #2263, one at a time: which do the two new test files see?"""
import subprocess
import sys
from pathlib import Path

S = Path("chess_anti_engine/uci/search.py")
TESTS = ["tests/test_uci_narrow_last_chunk.py", "tests/test_uci_unused_move_time.py"]
MAIN = Path("checks_review/search_main.txt").read_text()
HOLD = """            if held is not None and self._survivor_was_not_ranked(held):
                self._last_gumbel_action_idx, last_value = held[0], held_value
            else:
                survivor_width = chunk_width
"""
FAULTS = [
    ("main's own file", None, MAIN),
    ("never held", "if held is not None and self._survivor_was_not_ranked(held):", "if False:"),
    ("held although ranked", "if held is not None and self._survivor_was_not_ranked(held):", "if held is not None:"),
    ("a held tail counts as the chunk that chose", HOLD, HOLD.replace("            else:\n    ", "")),
    ("the width only grows", "                survivor_width = chunk_width\n", "                survivor_width = max(survivor_width, chunk_width)\n"),
    ("the width is never kept", "                survivor_width = chunk_width\n", "                pass\n"),
    ("held also by an equal chunk", "if chunk_width < survivor_width else None", "if chunk_width <= survivor_width else None"),
    ("half the width", "chunk_width = min((int(chunk) + 1) // 2,", "chunk_width = min((int(chunk) + 1) // 4,"),
    ("the width is the simulations", "chunk_width = min((int(chunk) + 1) // 2,", "chunk_width = min(int(chunk),"),
    ("the tail's score", "self._last_gumbel_action_idx, last_value = held[0], held_value", "self._last_gumbel_action_idx = held[0]"),
    ("the full-width chunk is asked too", "gi is None or int(chunk) >= self._full_width_chunk_sims()", "gi is None"),
    ("any growth of the root counts as ranked", "if int(now[actions == action].sum()) != visits:", "if int(now.sum()) != visits:"),
    ("held over a proof", " or int(tree.get_solved_status(root_id)) != 0:\n            return False\n        actions, now", ":\n            return False\n        actions, now"),
    ("held though lost", "return int(tree.get_solved_status(tree.find_child(root_id, action))) != 1", "return True"),
    ("the wrong sign of a proof", "return int(tree.get_solved_status(tree.find_child(root_id, action))) != 1", "return int(tree.get_solved_status(tree.find_child(root_id, action))) != -1"),
    ("the old stop margin", "smallest = self._min_chunk_limit_ms()", "smallest = self._predict_chunk_ms(_MIN_TIME_CAPPED_CHUNK)"),
    ("once the price", "return min(predicted, _DEFAULT_CHUNK_OVERRUN * known)", "return min(predicted, known)"),
    ("no price at all", "return min(predicted, _DEFAULT_CHUNK_OVERRUN * known)", "return 0.0"),
    ("no upper limit", "return min(predicted, _DEFAULT_CHUNK_OVERRUN * known)", "return _DEFAULT_CHUNK_OVERRUN * known"),
    ("without the timed ones", "known = max(known, statistics.median_high(timed))", "pass"),
    ("the cheapest timed one", "statistics.median_high(timed)", "min(timed)"),
    ("another topology", 'or known is None or getattr(self, "_cm_last_fixed", None) is None:', "or known is None:"),
    ("no reserve", "margin = smallest * self._chunk_overrun_hi() + _stop_reserve_ms(deadline)", "margin = smallest * self._chunk_overrun_hi()"),
    ("no overrun bound in the margin", "margin = smallest * self._chunk_overrun_hi() + _stop_reserve_ms(deadline)", "margin = smallest + _stop_reserve_ms(deadline)"),
    ("the small chunk is not learned from", "        self._cm_n += 1\n", "        self._cm_n += 1\n        if completed <= 32 and self._cm_n > 5:\n            return\n"),
]
part, parts = (int(x) for x in sys.argv[1].split("/"))
text = S.read_text()
missed = []


def tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS], text=True, capture_output=True, check=False)
    failed = [x.split(" - ")[0].split("::")[-1] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]
    return r.returncode, failed, r.stdout


code, failed, out = tests()
print("clean code:", code, out.strip().splitlines()[-1], flush=True)
assert code == 0, out[-3000:]
for name, before, after in FAULTS[part::parts]:
    if before is not None:
        assert text.count(before) == 1, (name, text.count(before))
    changed = after if before is None else text.replace(before, after)
    assert changed != text
    compile(changed, str(S), "exec")
    S.write_text(changed)
    try:
        code, failed, out = tests()
    finally:
        S.write_text(text)
    seen = code == 1 and bool(failed)
    print("SEEN  " if seen else "MISSED", name, code, len(failed), failed[:4], flush=True)
    if not seen:
        missed.append(name)
print("missed", missed)
