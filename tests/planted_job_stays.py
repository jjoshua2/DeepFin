"""Faults planted one at a time in the job that stays for its block; every test named beside one must fail. This branch only.

    python -u tests/planted_job_stays.py <group>        (``plants``: only whether each finds its place)
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, J = "tests/test_run_stays.py::", "tests/test_job_stays.py::"
CONDUCTOR, JOB, BLOCK, CONTROL, CHECKS, TABLE = (f"scripts/{x}.py" for x in ("rl_run_block", "rl_run_phase", "run_block", "run_control", "run_checks", "run_table"))
HELD, PLAYERS = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("held_memory", "players_ahead"))
WHOLE, HOLD, MEMORY, LATE, LOST, FOREIGN, THREE, ONLY, WORDS, BECOMES, LATER, GROWN, TOGETHER, PLACE, WHY, KILLED, LOG = (R + x for x in (
    "test_one_job_makes_the_block_and_every_generation_has_a_log_of_its_own", "test_a_hold_ends_the_players_and_lets_the_trainer_come_to_its_end",
    "test_too_little_memory_ends_the_players_before_it_can_stop_the_supervisor", "test_a_trainer_that_is_late_after_the_last_record_loses_its_players_and_not_its_generation",
    "test_a_player_that_is_lost_beside_the_trainer_ends_the_block_after_its_generation", "test_a_foreign_job_between_two_generations_ends_the_block",
    "test_three_blocks_in_a_row_that_end_at_a_memory_limit_are_said_loudly_and_stop_nothing", "test_only_players_of_this_job_are_ended",
    "test_the_words_on_a_socket_come_one_by_one_and_its_end_is_seen", "test_a_job_becomes_only_the_next_generations_of_its_own_command",
    "test_a_trainer_of_a_later_step_counts_its_requests_from_its_beginning", "test_what_the_job_and_its_players_may_grow_by",
    "test_players_together_have_a_limit_of_their_own_and_nothing_is_compared_with_nothing", "test_the_log_the_collect_and_the_place_in_the_block_say_the_same_of_the_players",
    "test_why_a_block_ended_early_goes_into_the_end_record_also_when_the_next_job_made_nothing", "test_whatever_ends_the_job_ends_its_players",
    "test_a_log_has_the_players_words_also_when_the_job_is_killed_before_it_brings_them"))
LEAVE = f"{R}test_players_get_no_leave_to_play_when_it_is_forbidden_or_the_room_is_missing"
NEXT = f"{R}test_a_job_that_does_not_go_on_leaves_the_generation_to_the_next_block"
NOT_ASKED = f"{R}test_a_table_may_not_ask_for_it_without_what_it_needs"
FIRST = f"{R}test_the_first_play_out_of_turn_waits_for_the_first_update_and_the_later_ones_as_the_table_says"
SEAL = f"{R}test_players_that_may_not_go_on_are_ended_at_the_seal"
TRAINER, MADE = f"{R}test_what_the_trainer_holds_is_judged_at_the_next_seal", f"{R}test_a_player_that_is_lost_beside_the_trainer_is_found_when_the_generation_is_made"
BITS = f"{J}test_one_job_makes_the_bits_that_a_job_for_each_generation_makes"
REPLACED, PAUSED = f"{J}test_players_that_are_lost_beside_the_trainer_or_at_the_turn_are_replaced_by_new_ones", f"{J}test_a_hold_and_a_pause_during_the_play_beside_the_trainer"
STAGE = f"{J}test_a_loss_at_every_stage"
AUDIT = "tests/test_trainer_holds.py::test_the_audit_wants_the_count_of_the_whole_learn_step_from_the_second_one_of_a_job_on"

TOLD, C, TOOL = f"{J}test_a_loss_between_the_turn_and_the_gate_is_a_pause", "tests/test_job_stays_card_test.py::", "docs/experiments/source/2026-12-28-job-stays/staystest.py.txt"
GATE = "            gate(run, \"--own-gpu\" not in sys.argv, again=True)  # before the players' moves: a log with moves and without this is a loss that no resume takes\n"
WORDS_ON = "            words.passes_on(whole=False)\n"
UNMARK = "            (run / line / f\"loop/gen_{g:04d}\" / run_block.EARLY).unlink()  # from here on it is the folder of a job at its turn"

# name, file, [(what stands there, what stands there with the fault)], the tests that must fail (each of them)
Fault = tuple[str, str, list[tuple[str, str]], list[str]]
FAULTS: dict[str, list[Fault]] = {
    "conductor": [
        ("a hold is not looked at while they play", CONDUCTOR, [("        why = forbidden(self.next[\"unless\"], self.supervisor)\n        if why is None and run_block.played_out", "        why = None\n        if why is None and run_block.played_out")], [HOLD, MEMORY, PAUSED]),
        ("a trainer that is late is waited for", CONDUCTOR, [("            if time.monotonic() - self.over >= run_block.TRAINER_LATE_S:\n", "            if False:\n")], [LATE]),
        ("the players are ended at their last record", CONDUCTOR, [("            if time.monotonic() - self.over >= run_block.TRAINER_LATE_S:\n", "            if True:\n")], [LATE]),
        ("any process with that number is ended", CONDUCTOR, [("                if pid in table and table[pid][1] == self.process.pid:", "                if True:")], [ONLY]),
        ("they may always begin", CONDUCTOR, [("            self.why = forbidden(self.next[\"unless\"], self.supervisor) or (f\"{free} GiB of the machine's memory are free, and {wants} are wanted\" if free < wants else None)\n", "            self.why = None\n")], [f"{LEAVE}[hold]", f"{LEAVE}[memory]"]),
        ("the room beside them is not asked for", CONDUCTOR, [(" if free < wants else None)", " if False else None)")], [f"{LEAVE}[memory]"]),
        ("a job goes on with whatever is asked", CONDUCTOR, [("        if self.next is None or any(self.next[k] != job[k] for k in (\"label\", \"argv\")):\n", "        if self.next is None:\n")], [f"{NEXT}[other]"]),
        ("the job's answer is not heard", CONDUCTOR, [("                    return word[\"fits\"] and (self.why or word[\"fits\"])\n", "                    return None\n")], [f"{NEXT}[fits]"]),
        ("a foreign job between two generations is let be", CONDUCTOR, [("                if (over := over or kept.does_not_fit(job)) is not None:\n", "                if (over := kept.does_not_fit(job)) is not None:\n")], [FOREIGN]),
        ("the words of a killed job are lost", CONDUCTOR, [("out, has = b\"\" if self.said is None else os.pread(self.said.fileno(), 1 << 20, self.passed), ", "out, has = b\"\", ")], [LOG]),
        ("the block has no end", CONDUCTOR, [("            kept.turn(job[\"log\"], job[\"next\"] if made + 1 < start[\"block\"][\"generations\"] and status == \"OK\" else None)\n", "            kept.turn(job[\"log\"], job[\"next\"])\n")], [WHOLE]),
        ("what is left of a word is lost", BLOCK, [("        self.heard = rest\n", "        self.heard = b\"\"\n")], [WORDS]),
    ],
    "supervisor": [
        ("the end record does not say what was cut", CONTROL, [("            self.trace[-1] |= {k: said[k] for k in (\"cut\", \"no_players\") if k in said}", "            self.trace[-1] |= {}")], [WHY]),
        ("the reason is not handed on", CONTROL, [("        if self.cut is not None:\n", "        if False:\n")], [HOLD, REPLACED]),
        ("limits are not counted", CONTROL, [("                    self.limited = self.limited + 1 if why.startswith(run_block.LIMIT) else 0\n", "                    self.limited = 0\n")], [THREE]),
        ("every early end counts as a limit", CONTROL, [("if why.startswith(run_block.LIMIT) else 0\n", "if self.cut else 0\n")], [THREE]),
        ("the place in the block is not compared", CONTROL, [("        check(plays == at[\"index\"] + 1 if why is None else plays is None and at[\"index\"] == 0,", "        check(True,")], [PLACE]),
        ("log and collect are not compared", CONTROL, [("        check((None if stays is None else stays[\"plays\"]) == plays,", "        check(True,")], [PLACE]),
        ("one player may grow", BLOCK, [("PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 2048, 2048", "PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1 << 20, 2048, 2048")], [GROWN, f"{SEAL}[grown]"]),
        ("all of them may", BLOCK, [("PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 2048, 2048", "PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 1 << 20, 2048")], [TOGETHER]),
        ("the trainer may", BLOCK, [("PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 2048, 2048", "PLAYER_MORE_MIB, PLAYERS_MORE_MIB, TRAINER_MORE_MIB = 1024, 2048, 1 << 20")], [GROWN, TRAINER]),
        ("the card's memory is not looked at", BLOCK, [("    for kind, where in ((\"anon_mib\", \"of the machine's memory\"), (\"card_mib\", \"of the card's\")):\n", "    for kind, where in ((\"anon_mib\", \"of the machine's memory\"),):\n")], [GROWN]),
        ("a table without a trainer that holds its memory", TABLE, [("            check(out.get(\"trainer_holds\", False), \"block.stays needs", "            check(True, \"block.stays needs")], [NOT_ASKED]),
        ("a table that seals after the players' end", TABLE, [("            check(self.seal_beside_ends, \"block.stays", "            check(True, \"block.stays")], [NOT_ASKED]),
        ("a table with a leaf cache", TABLE, [("            check(all(x.settings[\"gumbel_leaf_cache_entries\"] == 0 for x in self.lines.values()),\n                  \"block.stays", "            check(True,\n                  \"block.stays")], [NOT_ASKED]),
        ("the audit does not ask for the count of a later step", CHECKS, [("        require(counts(whole) if again else whole is None,", "        require(True,")], [AUDIT]),
    ],
    "job": [
        ("the first play out of turn begins at the seal", JOB, [("        if self.at_seal and self.holds.taken is not None:", "        if self.at_seal:")], [f"{FIRST}[at_seal]", f"{BITS}[at_seal]"]),
        ("the order of the table is not read", JOB, [("        self.link, self.at_seal = link, order == \"at_seal\"\n", "        self.link, self.at_seal = link, True\n")], [f"{FIRST}[after_first_update]", f"{BITS}[after_first_update]"]),
        ("the conductor is not asked", JOB, [("            why = _hears(self.link)[\"why\"]\n", "            why = (_hears(self.link), None)[1]\n")], [f"{SEAL}[conductor]"]),
        ("nobody looks what they hold", JOB, [("        self.ends = crew.unfit() or run_block.grown(", "        self.ends = crew.unfit() or None and run_block.grown(")], [f"{SEAL}[grown]", TRAINER]),
        ("the last players of a block stay", JOB, [("            if crew is not None:\n                crew.end()\n            return\n        now = ", "            return\n        now = ")], [f"{SEAL}[last]"]),
        ("a lost player is not found at the end of the generation", JOB, [("            self.ends = self.ends or (self.crew.lost() if self.next is not None else None)\n", "            pass\n")], [MADE]),
        ("any command will do", JOB, [("    if argv != [*sys.orig_argv[:at], str(g), *sys.orig_argv[at + 1:]]:\n", "    if False:\n")], [BECOMES]),
        ("multiprocessing's helper writes into the first log", JOB, [("        _helper_keeps_no_log()\n", "        pass\n")], [f"{BITS}[at_seal]"]),
        ("requests are counted from the first update only", HELD, [("            out[\"asked_in_step\"] = {k: now[k] - self._begun[k] for k in now}\n", "            out[\"asked_in_step\"] = out[\"asked_since\"]\n")], [LATER]),
        ("the job outlives its conductor", JOB, [("    _child_reap_guard(int(os.environ[ENV_PASSED].partition(\":\")[0]))  # whatever ends the conductor ends this process\n    link = socket.socket(fileno=fd)\n    link.set_inheritable(False)\n    said = {k: sys.argv[sys.argv.index(k) + 1] for k in (\"--start-sha\", \"--line\", \"--generation\")}\n    start, line, g",
                                                  "    link = socket.socket(fileno=fd)\n    link.set_inheritable(False)\n    said = {k: sys.argv[sys.argv.index(k) + 1] for k in (\"--start-sha\", \"--line\", \"--generation\")}\n    start, line, g")], ["tests/test_run_stays.py::test_the_job_is_bound_to_its_conductor_before_anything_else"]),
    ],
    "turn": [
        ("the players' words before the gate", JOB, [(GATE + WORDS_ON, WORDS_ON + GATE)], [f"{TOLD}[job]", f"{TOLD}[conductor]"]),
        ("the gate after the mark is gone", JOB, [(GATE, ""), (UNMARK, UNMARK + "\n            __import__('time').sleep(3)\n" + GATE.rstrip("\n"))], [f"{TOLD}[job]"]),
        ("what a job was not let in for is not quoted", CONDUCTOR, [("            out = quoted(out)\n", "            pass\n")], [LOG, f"{TOLD}[job]"]),
        ("all that a lost job has not brought is quoted", CONDUCTOR, [("        if \"RUN_ADMITTED\" not in has.splitlines():\n", "        if True:\n")], [LOG]),
        ("a file error at the beginning of early play goes up", JOB, [("            except (OSError, RuntimeError, ValueError) as exc:", "            except RuntimeError as exc:")],
         [f"{R}test_an_error_at_the_beginning_of_early_play_ends_the_players_and_not_the_generation_that_learns"]),
        ("players play on beside a foreign job", CONDUCTOR, [(" and status == \"OK\" else None)", " else None)")], [f"{R}test_nobody_plays_on_beside_a_foreign_job"]),
        ("players that stay are charged again", CHECKS, [("(0 if there else k * PLAYER_HOST_GIB)", "k * PLAYER_HOST_GIB")], ["tests/test_run_older_net.py::test_the_claim_refuses_games_that_could_not_begin_early"]),
        ("the job goes on with players that play by another plan", JOB, [("why = _becomes(after[\"argv\"], g) or _goes_on_with(checks.phase(run, line, g), crew)", "why = _becomes(after[\"argv\"], g)")],
         [f"{J}test_players_that_were_told_another_plan_are_not_gone_on_with"]),
    ],
    "tool": [
        ("the end of a play by the job's stamp", TOOL, [("""round(max(p["started_at"] + p["wall_seconds"] for p in stats["procs"]) - clock, 1)""", """round(max(stamps["collect_played"]), 1)""")], [f"{C}test_from_the_claim_to_the_word"]),
        ("the stamps' clock for that of the records", TOOL, [("            clock = (s.wall_ns - s.mono_ns) / 1e9", "            clock = 0.0")], [f"{C}test_from_the_claim_to_the_word"]),
    ],
}
# A fault that must change nothing
NOTHING: set[str] = set()


def fails(test: str) -> tuple[bool, str]:
    """Whether the test fails, or hangs. One that is not found, or cannot be collected, is an error of this file or a fault too coarse to say anything."""
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False, timeout=420)
    except subprocess.TimeoutExpired:
        return True, "FAILED: it hangs"
    return r.returncode == 1, r.stdout


def main() -> int:
    chosen, bad = [f for k, group in FAULTS.items() for f in group if sys.argv[1] in (k, "plants", f[0])], []
    for name, file, edits, _ in chosen:
        text = (ROOT / file).read_text()
        if any(text.count(there) != 1 or there == fault for there, fault in edits):
            print(f"NOT PLANTED ({[text.count(there) for there, _ in edits]} places): {name}")
            bad.append(name)
    if bad or sys.argv[1] == "plants":
        print(f"{len(chosen)} faults, without a place: {bad}")
        return int(bool(bad))
    for test in sorted({t for *_, tests in chosen for t in tests}):
        failed, said = fails(test)
        print(f"without a fault: {'FAILS' if failed or '100%' not in said else 'passes'}  {test}", flush=True)
        if failed or "100%" not in said:
            print(said[-6000:])
            bad.append(f"without a fault: {test}")
    for name, file, edits, tests in chosen if not bad else ():
        path, begun = ROOT / file, time.monotonic()
        text = planted = path.read_text()
        for there, fault in edits:
            planted = planted.replace(there, fault)
        path.write_text(planted)
        try:
            for test in tests:
                failed, said = fails(test)
                lines = said.splitlines()
                if failed and any(x.startswith("ERROR ") for x in lines):
                    failed, name = False, f"{name} (it breaks the setup)"
                errors = [x[1:].strip()[:260] for x in lines if x.startswith("E  ")]
                at = [x[:150] for x in lines if x.startswith("> ")]
                inside = [x[:260] for x in lines if re.match(r"[\w.]*(Error|NotCompiled): ", x)]  # what ended a player
                why = " | ".join([*at[-1:], *errors[:2], *inside[-1:]]) or next((x[:260] for x in reversed(lines) if x.startswith(("FAILED", "ERROR"))), "no reason found")
                word = ("changes nothing, as it must" if not failed else "IT DOES CHANGE SOMETHING") if name in NOTHING else "seen" if failed else "NOT SEEN"
                print(f"{word}: {name}: {test.rpartition('::')[2]} ({time.monotonic() - begun:.0f} s) {why if failed else ''}", flush=True)
                if failed == (name in NOTHING):
                    bad.append(f"{name}: {test}")
                    print(said[-3000:])
        finally:
            path.write_text(text)
    print(f"{len(chosen)} faults, not seen or not planted: {bad}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
