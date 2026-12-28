"""Faults planted one at a time in the carried presentation ledger; the tests named beside each must fail. This branch only.

    python -u tests/planted_ledger.py <group>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P, O, B = "tests/test_presentation_ledger.py", "tests/test_run_older_net.py", "tests/test_simple_rl_bookkeeping.py"
LEDGER, AHEAD, LEARN = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("presentation_ledger", "read_ahead", "learn"))
PHASE = "scripts/rl_vn_phase.py"
SAME, ONE, OTHER, CHANGED, NONE, ROWS, STOPS, EITHER, DURING, BEFORE, HOLDS = (f"{P}::{x}" for x in (
    "test_the_carried_answer_is_the_counted_one", "test_a_carried_answer_reads_no_older_record", "test_a_record_that_is_not_this_ones_leads_to_the_count_and_says_so",
    "test_a_record_that_is_changed_missing_or_vouched_for_by_nobody_leads_to_the_count", "test_what_has_no_carried_answer_is_counted",
    "test_presented_rows_that_are_not_the_sealed_ones_are_refused_as_before", "test_a_difference_stops_the_learn_step", "test_the_learn_step_seals_the_same_either_way",
    "test_a_file_that_changes_during_the_learn_step_costs_a_carried_ledger_the_count", "test_a_file_that_changes_before_the_learn_step_asks_is_read_again",
    "test_carried_counts_are_not_used_for_a_generation_that_they_do_not_hold"))
FILE, READ, COUNT, THREE = (f"{P}::{x}" for x in (
    "test_a_carried_ledger_is_no_longer_current_once_a_file_that_it_was_read_from_changes", "test_a_file_that_changes_right_after_it_was_read_makes_the_carried_ledger_old",
    "test_a_file_that_changes_right_after_the_count_makes_the_counted_ledger_old", "test_where_the_learn_step_needs_the_counts_of_two_generations_they_are_counted"))
LINE, LINKS = f"{O}::test_early_play_makes_the_bits_that_play_in_its_turn_makes", f"{O}::test_a_line_takes_the_set_at_a_change_of_link_goes_on_with_it_and_goes_back"

# name, file, what stands there, what stands there with the fault, the tests that must fail (each of them)
FAULTS: dict[str, list[tuple[str, str, str, str, list[str]]]] = {
    "ledger": [
        ("nothing is ever carried", LEDGER, "    if carry:\n        try:", "    if False:\n        try:", [SAME, ONE, EITHER]),
        ("everything is carried", LEDGER, "    if carry:\n        try:", "    if True:\n        try:", [SAME, STOPS, EITHER]),
        ("a difference passes", LEDGER, "    if other := _differences(full, one, before):", "    if other := []:", [STOPS]),
        ("the histograms are not compared", LEDGER, "if all_records.histograms.get(g) != one.histograms.get(g)]", "if False]", [STOPS]),
        ("the cursor is not compared", LEDGER, "if all_records.sl_cursor != one.sl_cursor:", "if False:", [STOPS]),
        ("the rows' counts are not compared", LEDGER, "if not np.array_equal(all_records.counts.get(before, np.zeros(0)), one.counts.get(before, np.zeros(0))):", "if False:", [STOPS]),
        ("the manifest's digest is not asked", LEDGER, "must(hashlib.sha256(data).hexdigest() == sealed,", "must(True,", [CHANGED]),
        ("nobody has to vouch for it", LEDGER, "    if sealed is None:\n", "    if False:\n", [CHANGED]),
        ("another generation's record", LEDGER, '(manifest["stage"], manifest["generation"]) == ("train", before)', "True", [OTHER]),
        ("another collect", LEDGER, 'must(manifest["inputs"][f"gen_{g:04d}"]["sha256"] == sha256_file(_collect(run_dir, g) / MANIFEST),', "must(True,", [OTHER]),
        ("another net", LEDGER, 'must(parent is not None and manifest["inputs"]["init_checkpoint"]["sha256"] == parent["outputs"]["model"]["sha256"],', "must(True,", [OTHER]),
        ("other settings", LEDGER, "must(not other, f\"it had", "must(True, f\"it had", [OTHER]),
        ("an older format", LEDGER, 'set(h) == {*FIELDS, "lifetime_complete"}', "True", [OTHER]),
        ("a generation without a histogram", LEDGER, "must(set(held) == {str(g) for g in range(1, before + 1)},", "must(True,", [OTHER]),
        ("two cursors in one record", LEDGER, 'must(summary["sl_cursor"][1] == cursor,', "must(True,", [OTHER]),
        ("its rows and its histogram are not compared", LEDGER, "    must(histograms[before] == learn.presentation_histogram(run_dir, before, counts, holdout_frac=settings.holdout_frac),",
         "    must(True,", [OTHER]),
        ("the list of presented rows is not checked", LEDGER, 'must(hashlib.sha256(data).hexdigest() == manifest["outputs"]["presented"]["sha256"],', "must(True,", [ROWS]),
        ("the rows are not counted", LEDGER, "        np.add.at(counts[before], row[gen == before], 1)\n", "", [SAME, EITHER]),
        ("the rows of the older generation are counted for it", LEDGER, "row[gen == before], 1)", "row[: int((gen == before).sum())], 1)", [SAME]),
        ("the record does not say why it counted", LEDGER, "        full.said.update(not_carried=why)\n", "", [OTHER, CHANGED, NONE]),
        ("nor why it did not compare", LEDGER, "        full.said.update(not_compared=str(exc))\n", "", [OTHER]),
        ("nor with what it agreed", LEDGER, '    full.said.update(equals=one.said["from"])\n', "", [SAME, LINE]),
        ("sampling with replacement is carried", LEDGER, "    if settings.sample_with_replacement:\n", "    if False:\n", [NONE]),
        ("a changed file is not seen", LEDGER, "return self.seen == self.look()", "return True", [DURING, BEFORE]),
        ("what is missing of a carried ledger is not counted", AHEAD, "            if self._given is None or not self._given.carried:\n", "            if True:\n", [DURING]),
        ("counts that were not given are used", AHEAD, "        if self._given is not None and self._given.carried and not presented <=", "        if False and not presented <=", [HOLDS]),
        ("the log does not say the way", AHEAD, '                f"ledger {json.dumps(self.ledger_record(), sort_keys=True)}")', '                f"")', [EITHER, LINE]),
        ("a read that failed is not repeated", AHEAD, "        if ledger is None:  # the same again, here: it raises what the thread could only report\n",
         "        if ledger is None and self._thread is not None:\n            ledger = self._ledger = presentation_ledger.read(self.run_dir, self.generation, self.settings, sealed=self.sealed, carry=True)\n"
         "        if ledger is None:\n", [STOPS]),
    ],
    "gaps": [
        ("the files' state is taken after the read", LEDGER, '"manifest": sealed}}, look, seen)', '"manifest": sealed}}, look, look())', [READ]),
        ("the files' state is taken after the manifest's read", LEDGER, """    seen = look()
    must((train / MANIFEST).is_file(), "there is none")
    data = (train / MANIFEST).read_bytes()
""", """    must((train / MANIFEST).is_file(), "there is none")
    data = (train / MANIFEST).read_bytes()
    seen = look()
""", [f"{READ}[manifest.json]"]),
        ("the files' state is taken after the count", LEDGER, '{"way": "counted"}, look, seen)', '{"way": "counted"}, look, look())', [COUNT]),
        ("no state of the list of presented rows", LEDGER, "_train(run_dir, before) / learn.PRESENTED, *older,", "*older,", [f"{FILE}[gen_0005/train/presented.npz]", f"{READ}[presented.npz]"]),
        ("no state of the window's collect manifests", LEDGER, "*(_collect(run_dir, g) / MANIFEST for g in window),", "", [f"{FILE}[gen_0005/collect/manifest.json]", f"{FILE}[gen_0004/collect/manifest.json]"]),
        ("only of the newest collect's manifest", LEDGER, "for g in window),", "for g in window[-1:]),", [f"{FILE}[gen_0004/collect/manifest.json]"]),
        ("no state of the older net's manifest", LEDGER, "learn.PRESENTED, *older,", "learn.PRESENTED,", [f"{FILE}[gen_0004/train/manifest.json]"]),
        ("no state of the shards", LEDGER, "                    *_sidecars(run_dir, before)])", "                    ])", [f"{FILE}[gen_0005/collect/shards/shard_00000.meta.npz]", f"{FILE}[gen_0005/collect/shards/shard_00001.meta.npz]", DURING]),
        ("the old histograms are used again, and the record says that it was counted", AHEAD,
         "            ledger = presentation_ledger.counted(self.run_dir, self.generation, self.settings)\n", "            ledger = self._given\n", [DURING]),
        ("three presentations are carried", LEDGER, "    if settings.presentations > 2:", "    if False:", [THREE]),
        ("only four are not", LEDGER, "    if settings.presentations > 2:", "    if settings.presentations > 3:", [THREE]),
        ("two are not carried either", LEDGER, "    if settings.presentations > 2:", "    if settings.presentations > 1:", [SAME, ONE, EITHER]),
    ],
    "line": [
        ("the job never asks to carry", PHASE, "carry=_plays_already(crew))", "carry=False)", [LINE]),
        ("the first generation of a block carries too", PHASE, "carry=_plays_already(crew))", "carry=True)", [LINE]),
        ("the job names no digest", PHASE, "sealed=sealed_before(phase), ", "", [LINE]),
        ("the first generation of a link has no digest", PHASE, '    return phase.start["parent"]["lines"][phase.line]["train_manifest"]\n', "    return None  # pyright: ignore\n", [LINE]),
        ("the way does not reach the thread", AHEAD, "        self.sealed, self.carry = sealed, carry\n", "        self.sealed, self.carry = sealed, False\n", [LINE]),
        ("the manifest does not say the way", LEARN, '**({"ledger_read": said()} if (said := getattr(ahead, "ledger_record", None)) else {})', "", [LINE]),
        ("a wrong digest for the first generation of a link", PHASE, '["train_manifest"]\n', '["collect_manifest"]\n', [LINKS]),
    ],
}


def plays(test: str) -> tuple[int, str]:
    """pytest's exit code: 0 all passed, 1 a test failed, and anything else is no answer (5: no such test ran)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.returncode, r.stdout[-1500:] + r.stderr[-500:]


def main() -> int:
    chosen, bad = FAULTS[sys.argv[1]], []
    for test in sorted({t for *_, tests in chosen for t in tests}):
        code, said = plays(test)
        print(f"without a fault: {'passes' if code == 0 else f'NO PASS ({code})'}  {test}", flush=True)
        if code != 0:
            print(said)
            return 2
    for name, file, there, fault, tests in chosen:
        path, begun = ROOT / file, time.monotonic()
        text = path.read_text()
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad.append(name)
            continue
        path.write_text(text.replace(there, fault))
        try:
            for test in tests:
                code, said = plays(test)
                failed = code == 1
                last = next((x for x in reversed(said.splitlines()) if x.startswith(("FAILED", "ERROR"))), "")[:230]
                print(f"{'seen' if failed else 'NOT SEEN'}: {name}: {test.rpartition('::')[2]} ({time.monotonic() - begun:.0f} s) {last}", flush=True)
                if not failed:
                    bad.append(f"{name}: {test}")
                    print(said)
        finally:
            path.write_text(text)
    print(f"{len(chosen)} faults, not seen or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
