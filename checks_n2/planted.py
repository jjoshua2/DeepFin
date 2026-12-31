"""Planted faults, one at a time: the new tests have to see each."""
import subprocess
import sys
from pathlib import Path

S = Path("chess_anti_engine/uci/search.py")
NARROW, UNUSED = "tests/test_uci_narrow_last_chunk.py", "tests/test_uci_unused_move_time.py"
HELD = "            if held is not None and self._survivor_was_not_ranked(held):\n"
KNOWN = "        known = max(float(last_fixed), statistics.median_high(timed)) if timed else float(last_fixed)\n"
FAULTS = [
    ("main's own search.py", None, Path("checks_n2/search_main.txt").read_text()),
    ("the first repair alone", None, Path("checks_n2/search_a_only.txt").read_text()),
    ("the wide chunk's move is never held", HELD, "            if False:\n"),
    ("held although the small chunk ranked it", HELD, "            if held is not None:\n"),
    ("held also after an equal chunk", "if chunk_width < survivor_width else None", "if chunk_width <= survivor_width else None"),
    ("a full-width chunk counts as narrower", "chunk_width = min(int(chunk), self._full_width_chunk_sims())", "chunk_width = int(chunk)"),
    ("the tail's score stays", "self._last_gumbel_action_idx, last_value = held[0], held_value", "self._last_gumbel_action_idx = held[0]"),
    ("held over a proven root", " or int(tree.get_solved_status(root_id)) != 0:\n            return False\n        actions, now", ":\n            return False\n        actions, now"),
    ("held although proven lost", "return int(tree.get_solved_status(tree.find_child(root_id, action))) != 1", "return True"),
    ("an unvisited move is held", "if mine.size and mine[0] > 0 else None", "if mine.size else None"),
    ("the fixed cost once, not twice", "return min(m[4], _DEFAULT_CHUNK_OVERRUN * known)", "return min(m[4], known)"),
    ("dearer than the mean chunk", "return min(m[4], _DEFAULT_CHUNK_OVERRUN * known)", "return _DEFAULT_CHUNK_OVERRUN * known"),
    ("the timed minimal chunks are ignored", KNOWN, "        known = float(last_fixed) if timed is not None else 0.0\n"),
    ("the last fit is ignored", KNOWN, "        known = statistics.median_high(timed) if timed else float(last_fixed)\n"),
    ("the cheaper of two timed chunks", "statistics.median_high(timed)", "statistics.median_low(timed)"),
    ("another topology's fixed cost", 'last_fixed = getattr(self, "_cm_last_fixed", None)\n        if m is None',
     'last_fixed = getattr(self, "_cm_last_fixed", None) or getattr(self, "_cm_prior_fixed", None)\n        if m is None'),
    ("the last chunk is sized as before", "self._sims_for_price(usable_ms", "self._sims_for_ms(usable_ms"),
    ("the stop margin is as before", "smallest = self._price_chunk_ms(_MIN_TIME_CAPPED_CHUNK)", "smallest = self._predict_chunk_ms(_MIN_TIME_CAPPED_CHUNK)"),
    ("judged by a whole chunk's price", "pred = self._price_chunk_ms(completed)", "pred = self._predict_chunk_ms(completed)"),
    ("no reserve and no bound in the margin", "margin = smallest * self._chunk_overrun_hi() + _stop_reserve_ms(deadline)", "margin = smallest"),
    ("the last chunk fills all that is left", "time_cap = self._sims_for_price(usable_ms / self._chunk_overrun_hi())", "time_cap = self._sims_for_price(2.0 * usable_ms)"),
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
