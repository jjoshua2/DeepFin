"""Planted faults, one at a time: the new tests have to see each."""
import subprocess
import sys
from pathlib import Path

S = Path("chess_anti_engine/uci/search.py")
NARROW, UNUSED = "tests/test_uci_narrow_last_chunk.py", "tests/test_uci_unused_move_time.py"
HELD = "            if held is not None and self._survivor_was_not_ranked(held):\n"
FAULTS = [
    ("main's own search.py", None, Path("checks_n2/search_main.txt").read_text()),
    ("the first repair alone", None, Path("checks_n2/search_a_only.txt").read_text()),
    ("the wide chunk's move is never held", HELD, "            if False:\n"),
    ("held although the small chunk ranked it", HELD, "            if held is not None:\n"),
    ("held also after an equal chunk", "if chunk_width < survivor_width else None", "if chunk_width <= survivor_width else None"),
    ("a full-width chunk is asked too", "gi is None or int(chunk) >= self._full_width_chunk_sims()", "gi is None"),
    ("the width ignores the allowed moves", "min((int(chunk) + 1) // 2, _root_move_count(root, allowed_root_indices))", "(int(chunk) + 1) // 2"),
    ("the tail's score stays", "self._last_gumbel_action_idx, last_value = held[0], held_value", "self._last_gumbel_action_idx = held[0]"),
    ("held over a proven root", " or int(tree.get_solved_status(root_id)) != 0:\n            return False\n        actions, now", ":\n            return False\n        actions, now"),
    ("held although proven lost", "return int(tree.get_solved_status(tree.find_child(root_id, action))) != 1", "return True"),
    ("an unvisited move is held", "if mine.size and mine[0] > 0 else None", "if mine.size else None"),
    ("the price once, not twice", "return min(predicted, _DEFAULT_CHUNK_OVERRUN * known)", "return min(predicted, known)"),
    ("dearer than the whole chunk", "return min(predicted, _DEFAULT_CHUNK_OVERRUN * known)", "return _DEFAULT_CHUNK_OVERRUN * known"),
    ("the timed minimal chunks are ignored", "known = max(known, statistics.median_high(timed))", "pass"),
    ("the last fit is ignored", "known = max(known, statistics.median_high(timed))", "known = statistics.median_high(timed)"),
    ("the cheaper of two timed chunks", "statistics.median_high(timed)", "statistics.median_low(timed)"),
    ("another topology's fixed cost", 'or known is None or getattr(self, "_cm_last_fixed", None) is None:', "or known is None:"),
    ("a fitted model is doubled too", "if m is None or m[0] or predicted is None", "if m is None or predicted is None"),
    ("the stop margin is as before", "smallest = self._min_chunk_limit_ms()", "smallest = self._predict_chunk_ms(_MIN_TIME_CAPPED_CHUNK)"),
    ("no reserve and no bound in the margin", "margin = smallest * self._chunk_overrun_hi() + _stop_reserve_ms(deadline)", "margin = smallest"),
    ("the last chunk fills twice what is left", "time_cap = self._sims_for_ms(usable_ms / self._chunk_overrun_hi())", "time_cap = self._sims_for_ms(2.0 * usable_ms)"),
]


def tests() -> tuple[int, list[str], str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", NARROW, UNUSED],
                       text=True, capture_output=True, check=False)
    return r.returncode, [x.split(" - ")[0].split("::")[-1] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))], r.stdout


missed = 0
text = S.read_text()
for name, old, new in FAULTS:
    if old is not None:
        assert text.count(old) == 1, (name, text.count(old))
    S.write_text(new if old is None else text.replace(old, new))
    try:
        code, failed, _ = tests()
    finally:
        S.write_text(text)
    seen = code == 1 and bool(failed)
    print("SEEN  " if seen else "MISSED", name, code, failed, flush=True)
    missed += not seen
code, failed, out = tests()
print("clean code again:", code, out[-300:])
print("missed", missed)
sys.exit(bool(missed or code))
