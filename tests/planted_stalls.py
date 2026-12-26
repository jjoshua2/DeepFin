"""Faults planted one at a time in the changes of pull requests 2224, 2226 and 2227; the tests named beside each must fail. This branch only.

    python -u tests/planted_stalls.py <group>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
O, B, C, S = "tests/test_run_older_net.py", "tests/test_run_block.py", "tests/test_collect_compiled_forward.py", "tests/test_seal_beside_ends.py"
JOB, CONDUCTOR, PHASE = "scripts/rl_run_phase.py", "scripts/rl_run_block.py", "scripts/rl_vn_phase.py"
CHECKS, BLOCK, CONTROL, TABLE = "scripts/run_checks.py", "scripts/run_block.py", "scripts/run_control.py", "scripts/run_table.py"
COLLECT, FORWARD, LEARN = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("collect", "compiled_forward", "learn"))
PASSES = f"{O}::test_a_job_without_players_passes_over_the_word_to_begin"
DEAF = f"{O}::test_players_that_never_hear_of_the_trainer_play_in_their_jobs_turn"
LOST = f"{O}::test_a_player_that_is_lost_while_it_loads_costs_only_the_early_play"
WAITS = f"{O}::test_players_that_wait_for_the_trainer_beside_them_make_the_same_bits"
WHY, MARK = f"{B}::test_why_no_player_had_begun_before_a_turn", f"{B}::test_players_play_already_when_their_mark_lies_in_their_folder"
ASKS = f"{B}::test_a_conductor_does_not_ask_the_card_while_its_players_play"
HEARS = f"{B}::test_players_hear_once_that_the_trainer_beside_them_has_made_its_first_update"
SAYS = f"{O}::test_a_generation_without_early_play_must_say_why"
MISSING = f"{C}::test_a_process_without_helpers_ends_when_a_program_is_not_on_disk"
AGAIN = f"{C}::test_a_collect_without_its_programs_stops_and_the_next_try_makes_them"
BEFORE = f"{C}::test_helpers_are_looked_for_before_the_first_game_too"
SEALED, BACK = f"{S}::test_the_collect_is_sealed_before_its_processes_have_ended", f"{S}::test_an_error_after_the_last_record_takes_the_seal_back"
LEAVES, WRITTEN = f"{S}::test_an_exception_of_the_caller_leaves_no_process", f"{S}::test_a_process_is_left_only_when_it_has_written_everything"
ORDER, LEARNS = f"{S}::test_the_job_waits_between_its_checks_and_the_trainer", f"{S}::test_the_learn_step_asks_before_it_makes_anything"
LINE, ASKED, OTHERS = (f"{S}::{x}" for x in ("test_a_line_that_seals_beside_the_ends_makes_the_same_bits", "test_a_table_asks_for_it_only_without_helpers", "test_other_collects_are_refused"))

# name, file, what stands there, what stands there with the fault, the tests that must fail (each of them)
FAULTS: dict[str, list[tuple[str, str, str, str, list[str]]]] = {
    "words": [
        ("the word to begin is taken for the turn", JOB, 'while (log := _hears(link, crew).get("log")) is None:\n        pass\n    return log', 'return _hears(link, crew)["log"]', [PASSES, LOST]),
        ("no reason for a turn that came first", JOB, "**({} if late is None else {run_block.NOT_EARLY: late})", "", [DEAF]),
        ("players begin without the word", JOB, "if run_block.trainer_first(start):", "if False:", [DEAF]),
        ("the word is never sent", CONDUCTOR, "self.tells(begin=True)", "pass", [HEARS]),
        ("the word is sent at once", CONDUCTOR, "elif self.waits and self.learns():", "elif self.waits:", [HEARS]),
        ("quoted words of others count", CONDUCTOR, 'rb"^\\[simple_rl\\] stamp first_update .*\\n"', 'rb"stamp first_update .*\\n"', [HEARS]),
    ],
    "looks": [
        ("the card is not asked while a crew waits", CONDUCTOR, "    if playing:\n", "    if waits:\n", [ASKS]),
        ("the card is asked while players play", CONDUCTOR, "    if playing:\n", "    if False:\n", [ASKS]),
        ("every crew that waits passes for one that plays", CONDUCTOR, "waited is not None and plays_already(job))", "waited is not None)", [DEAF]),
        ("no crew ever plays", CONDUCTOR, 'return "folder" in job and run_block.only_early(Path(job["folder"]))', "return False", [MARK]),
        ("a generation that begins its block is counted", BLOCK, '(place(log, tag) or {"index": 0})["index"] == 0 or ', "", [WHY]),
        ("thrown away play is counted twice", BLOCK, ' or said.get("thrown_away"):\n        return None\n    return said.get("why")', ':\n        return None\n    return said.get("why")', [WHY]),
        ("a log without a reason passes the audit", CONTROL, 'check(why != "", f"no player had begun', 'check(True, f"no player had begun', [SAYS]),
        ("the end record does not count it", CONTROL, "for r in self.trace if run_block.NOT_EARLY in r]", "for r in self.trace if False]", [DEAF]),
    ],
    "programs": [
        ("a missing graph passes", FORWARD, 'if got["from_disk"] >= got["programs"] and not new:', "if not new:", [MISSING, AGAIN]),
        ("a missing kernel passes", FORWARD, 'if got["from_disk"] >= got["programs"] and not new:', 'if got["from_disk"] >= got["programs"]:', [MISSING]),
        ("the folder still counts as filled", FORWARD, "    (folder / FILLED).unlink(missing_ok=True)\n", "", [MISSING, AGAIN]),
        ("the filling process may make none either", COLLECT, "not (fills or settings.forward_helpers)", "not settings.forward_helpers", [AGAIN, BEFORE]),
        ("players with helpers are refused too", COLLECT, "not (fills or settings.forward_helpers)", "not fills", [f"{C}::test_a_collect_plays_with_the_compiled_net_and_a_new_net_finds_the_programs"]),
        ("players without helpers make what is missing", COLLECT, "exact, folder if alone else None)", "exact, None)", [AGAIN, BEFORE]),
        ("nobody looks for helpers before the first game", COLLECT, "    if alone:\n        _demand_no_helpers()\n", "", [BEFORE]),
    ],
    "ends": [
        ("the players' ends are waited for before the seal", COLLECT, "if leaving is not None and all(code == 0 or", "if False and all(code == 0 or", [SEALED]),
        ("a player without its last record is left", COLLECT, "return (spec.proc_dir / PROC_DONE).is_file() and (spec.proc_dir / ROW_STATS).is_file()", "return (spec.proc_dir / ROW_STATS).is_file()", [WRITTEN]),
        ("a player without its statistics is left", COLLECT, "return (spec.proc_dir / PROC_DONE).is_file() and (spec.proc_dir / ROW_STATS).is_file()", "return (spec.proc_dir / PROC_DONE).is_file()", [WRITTEN]),
        ("an exit code other than 0 passes", COLLECT, "for p, code in codes.items() if code != 0]:", "for p, code in codes.items() if False]:", [BACK]),
        ("the seal stays after such an end", COLLECT, '                os.replace(gen_dir / "manifest.json", gen_dir / PLAYERS_FAILED)\n', "                pass\n", [BACK]),
        ("nobody asks when the caller forgets", COLLECT, "        if kind is None:\n            self.gone()\n        elif", "        if kind is None:\n            pass\n        elif", [BACK]),
        ("a caller that fails leaves its players", COLLECT, "        elif self.since is not None:\n            _stop_children(self.children)\n", "        elif self.since is not None:\n", [LEAVES]),
        ("a look waits", COLLECT, "        if all(c.exitcode is not None for c in self.children):\n            self.gone()\n", "        self.gone()\n", [SEALED]),
        ("a collect with Stockfish's games is let in", COLLECT, 'settings.sf_opponent_one_in or settings.collect_evaluator == "shared"', 'settings.collect_evaluator == "shared"', [OTHERS]),
        ("the learn step does not ask", LEARN, "    if before_trainer is not None:\n        before_trainer()\n", "", [LEARNS]),
        ("the learn step asks after the build", LEARN, '    if before_trainer is not None:\n        before_trainer()\n    stamp("trainer_build_started", generation=generation)\n    trainer = build_trainer(model_config, settings, log_dir=None,\n                            phase_updates=planned if settings.lr_schedule != "flat" else None)\n',
         '    stamp("trainer_build_started", generation=generation)\n    trainer = build_trainer(model_config, settings, log_dir=None,\n                            phase_updates=planned if settings.lr_schedule != "flat" else None)\n    if before_trainer is not None:\n        before_trainer()\n', [LEARNS]),
        ("the job does not give the wait on", PHASE, '{} if leaving is None else {"before_trainer": leaving.gone}', "{}", [ORDER]),
        ("every job seals beside the ends", PHASE, "Leaving() if beside else contextlib.nullcontext()", "Leaving()", [ORDER]),
    ],
    "line": [
        ("the audit does not want the players' ends", CHECKS, "if run_block.seals_beside_ends(self.start):", "if False:", [LINE]),
        ("a player is missing from the ends", CHECKS, "require(codes == {str(p): 0 for p in range(self.PROCS)},", "require(not any(codes.values()),", [LINE]),
        ("the table's word does not reach the run", CONTROL, "        if checks.t.seal_beside_ends:\n", "        if False:\n", [LINE]),
        ("helpers and the overlap together", TABLE, "check(not self.seal_beside_ends or", "check(True or", [ASKED]),
        ("the trainer's crew never waits", CONDUCTOR, "run_block.trainer_first(start)  # whether", "False  # whether", [WAITS]),
    ],
}


def fails(test: str) -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.returncode == 1, r.stdout[-1500:]


def main() -> int:
    chosen, bad = FAULTS[sys.argv[1]], []
    for test in sorted({t for *_, tests in chosen for t in tests}):
        failed, said = fails(test)
        print(f"without a fault: {'FAILS' if failed or ' passed' not in said else 'passes'}  {test}", flush=True)
        if failed or " passed" not in said:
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
                failed, said = fails(test)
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
