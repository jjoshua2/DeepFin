"""Reviewer's faults for #2232, one at a time, on this side branch only. None of them is in the author's list. ``must``: the tests ought to see it. Else it is asked only
whether they do.

    python -u tests/planted_review.py <group>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, O = "tests/test_presentation_ledger.py", "tests/test_run_older_net.py"
LEDGER, AHEAD, LEARN = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("presentation_ledger", "read_ahead", "learn"))
PHASE = "scripts/rl_vn_phase.py"
LINE, NEVER = f"{O}::test_early_play_makes_the_bits_that_play_in_its_turn_makes", f"{O}::test_players_that_never_hear_of_the_trainer_play_in_their_jobs_turn"
CARRIES = "        try:\n            return carried(run_dir, generation, settings, sealed)\n"
SAMPLER = "        sampler = ScheduledSampler(train_rows, batches, rng=np.random.default_rng(seed ^ 0x5A5A), sl_rows=sl_rows,"
PLAN = "            rng=np.random.default_rng(seed), sl_start=sl_cursor, accum_steps=int(settings.accum_steps))\n        sampler = ScheduledSampler("
IS = "getattr(getattr(ahead, '_given', None), 'carried', False)"


def but(change: str) -> str:
    """The carried answer is changed after all its own checks, and only where it is used: the comparison of a block's first generation sees the right one."""
    return f"        try:\n            x = carried(run_dir, generation, settings, sealed)\n            {change}\n            return x\n"


# name, file, what stands there, what stands there with the fault, the tests, whether they must see it
FAULTS: dict[str, list[tuple[str, str, str, str, list[str], bool]]] = {
    "line": [
        ("a carried histogram of an old generation is wrong where it is used", LEDGER, CARRIES, but("x.histograms[1]['holdout_presented'] += 1"), [LINE], True),
        ("the carried cursor is wrong where it is used", LEDGER, CARRIES, but("x = Ledger(x.counts, x.sl_cursor + 1, x.histograms, x.said, x.look, x.seen)"), [LINE], True),
        ("the carried counts are zeros where they are used", LEDGER, CARRIES, but("x.counts[generation - 1][:] = 0"), [LINE], True),
        ("the rows of a carried generation come in another order", LEARN, PLAN, PLAN.replace("default_rng(seed)", f"default_rng(seed + {IS})"), [LINE], True),
        ("a carried generation mirrors other rows", LEARN, SAMPLER, SAMPLER.replace("seed ^ 0x5A5A", f"(seed ^ 0x5A5A) + {IS}"), [LINE], True),
        ("players that have only loaded count as players that played", PHASE, "carry=_plays_already(crew))", "carry=crew is not None)", [NEVER], True),
        ("the claim vouches for every generation", PHASE, '    if phase.g - 1 > phase.start["base"]:\n', "    if False:\n", [LINE], True),
        ("the record vouches for itself", PHASE, 'return json.loads((phase.prev / "phase.json").read_bytes())["train_sha"]', 'return sha(phase.prev / "train/manifest.json")', [LINE], False),
    ],
    "unit": [
        ("the files are looked at after they were read", LEDGER, "    seen = look()\n    must((train / MANIFEST).is_file()", "    must((train / MANIFEST).is_file()", [P], False),
        ("a changed list of presented rows is not seen", LEDGER, "return _stamps([_train(run_dir, before) / MANIFEST, _train(run_dir, before) / learn.PRESENTED, *older,",
         "return _stamps([_train(run_dir, before) / MANIFEST, *older,", [P], False),
        ("changed row headers are not seen", LEDGER, "                    *_sidecars(run_dir, before)])", "                    ])", [P], True),
        ("a changed collect manifest is not seen", LEDGER, "*older, *(_collect(run_dir, g) / MANIFEST for g in window),", "*older,", [P], False),
        ("what was changed during the learn step is not counted anew", AHEAD, "            ledger = presentation_ledger.counted(self.run_dir, self.generation, self.settings)\n",
         "            ledger = self._given\n", [P], False),
        ("histograms of generations that the phase presented are handed out too", AHEAD, "for g, h in ledger.histograms.items() if g not in presented}", "for g, h in ledger.histograms.items()}", [P], True),
        ("the comparison forgets the newest generation's histogram", LEDGER, "for g in sorted({*all_records.histograms, *one.histograms}) if", "for g in sorted({*all_records.histograms, *one.histograms})[:-1] if", [P], True),
        ("the carried histograms go only to the generation before the last", LEDGER, "for g in range(1, before + 1)}\n\n    data", "for g in range(1, before)}\n    histograms[before] = held[str(before - 1)] if before > 1 else {}\n\n    data", [P], True),
    ],
}


def plays(test: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    why = [x[:300] for x in r.stdout.splitlines() if x.startswith(("E  ", "FAILED", "ERROR")) or "Error" in x[:120]]  # a line can be very long
    return r.returncode, "\n".join(why[:12]) + "\n" + r.stdout[-2500:] + r.stderr[-500:]


def main() -> int:
    chosen, bad = FAULTS[sys.argv[1]], []
    only = sys.argv[2:]  # one fault by its place, whose tests were seen to pass without it
    chosen = [chosen[int(i)] for i in only] or chosen
    for test in sorted({t for *_, tests, _ in chosen for t in tests}) if not only else ():
        code, said = plays(test)
        print(f"without a fault: {'passes' if code == 0 else f'NO PASS ({code})'}  {test}", flush=True)
        if code != 0:
            print(said)
            return 2
    for name, file, there, fault, tests, must in chosen:
        path, begun = ROOT / file, time.monotonic()
        text = path.read_text()
        planted = text.replace(there, fault)
        if name.startswith("the files are looked at after"):  # looked at where the ledger is made
            planted = planted.replace('"manifest": sealed}}, look, seen)', '"manifest": sealed}}, look, look())')
        if text.count(there) != 1 or planted == text:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad.append(name)
            continue
        path.write_text(planted)
        try:
            for test in tests:
                code, said = plays(test)
                last = [x for x in said.splitlines() if x.startswith(("FAILED", "ERROR", "E  ")) or "Error" in x[:120]][:8]
                print(f"{'seen' if code == 1 else f'NOT SEEN ({code})'}{'' if must else ' [asked only]'}: {name}: {test.rpartition('::')[2]} ({time.monotonic() - begun:.0f} s)", flush=True)
                for x in last:
                    print("      ", x[:260], flush=True)
                if must and code != 1:
                    bad.append(name)
                    print(said)
        finally:
            path.write_text(text)
    print(f"{len(chosen)} faults; to be seen and not seen, or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
