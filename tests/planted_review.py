"""The four faults of the review of #2232 that its tests let pass, and the guard for three presentations, planted anew by the reviewer: which tests of the file fail now, and
at which line with which words. Then the changed test as it was before, with the same fault. This branch only."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = "tests/test_presentation_ledger.py"
LEDGER, AHEAD = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("presentation_ledger", "read_ahead"))
OLD = ("            ledger = presentation_ledger.counted(self.run_dir, self.generation, self.settings)\n", "            ledger = self._given\n")
# name, file, (what stands there, the fault)s, a word of each test that has to fail
FAULTS: list[tuple[str, str, list[tuple[str, str]], list[str]]] = [
    ("1 the files are looked at after they were read", LEDGER,
     [("    seen = look()\n    must((train / MANIFEST).is_file()", "    must((train / MANIFEST).is_file()"), ('"manifest": sealed}}, look, seen)', '"manifest": sealed}}, look, look())')],
     ["right_after_it_was_read"]),
    ("2 a changed list of presented rows is not seen", LEDGER,
     [("return _stamps([_train(run_dir, before) / MANIFEST, _train(run_dir, before) / learn.PRESENTED, *older,", "return _stamps([_train(run_dir, before) / MANIFEST, *older,")],
     ["no_longer_current", "right_after_it_was_read"]),
    ("3 a changed collect manifest is not seen", LEDGER, [("*older, *(_collect(run_dir, g) / MANIFEST for g in window),", "*older,")], ["no_longer_current"]),
    ("4 what was changed during the learn step is not counted anew", AHEAD, [OLD], ["during_the_learn_step"]),
    ("5 three presentations are carried", LEDGER, [("    if settings.presentations > 2:", "    if settings.presentations > 3:")], ["counts_of_two_generations"])]


def plays(*only: str) -> list[tuple[str, str]]:
    """(test, where and why) of each that failed."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "", "--tb=short", P, *only], cwd=ROOT, capture_output=True, text=True, check=False)
    found, name = [], None
    for x in r.stdout.splitlines():
        if (m := re.match(r"_{3,} (test_\S+.*?) _{3,}$", x)) is not None:
            name = m[1]
        elif name is not None and x.startswith(("E  ", f"{P}:")):
            found.append((name, x[:210]))
    if r.returncode not in (0, 1) or bool(found) is not (r.returncode == 1):
        raise SystemExit(f"no answer ({r.returncode}): {r.stdout[-1500:]}")
    return found


def main() -> int:
    bad = []
    print("without a fault:", plays() or "all pass", flush=True)
    for name, file, changes, must in FAULTS:
        path = ROOT / file
        text = new = path.read_text()
        for there, fault in changes:
            assert text.count(there) == 1, name
            new = new.replace(there, fault)
        path.write_text(new)
        try:
            found = plays()
        finally:
            path.write_text(text)
        print(f"\n{name}: {len({t for t, _ in found})} tests fail", flush=True)
        last, said = None, 0
        for t, why in found:
            said = 0 if t != last else said + 1
            if t != last:
                print("  ", t)
            if said < 4:
                print("       ", why)
            last = t
        bad += [f"{name}: {m}" for m in must if not any(m in t for t, _ in found)]
        bad += [f"{name}: also {t}" for t in sorted({t for t, _ in found}) if not any(m in t for m in must)]
    # The changed test: without its new line it is the one before, which let fault 4 pass.
    tests, ahead = ROOT / P, ROOT / AHEAD
    whole, code = tests.read_text(), ahead.read_text()
    edit = '    _edit(run, lambda m: m["summary"]["presentation_histograms"]["2"].update(histogram={"1": 18}))\n    want, ahead ='
    assert whole.count(edit) == 1
    try:
        tests.write_text(whole.replace(edit, "    want, ahead ="))
        ahead.write_text(code.replace(*OLD))
        print("\nthe changed test without its new line, with fault 4:", plays("-k", "during_the_learn_step") or "passes", flush=True)
    finally:
        tests.write_text(whole)
        ahead.write_text(code)
    print("\nnot as expected:", bad)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
