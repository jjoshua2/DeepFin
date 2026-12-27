"""Faults planted one at a time in the changes of pull requests 2224, 2226, 2227 and 2228, and in the tool that times them together; the tests named beside each must fail. This branch only.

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
LINE, ASKED, OTHERS = (f"{S}::{x}" for x in ("test_a_line_that_seals_beside_the_ends_makes_the_same_bits", "test_a_table_asks_for_it_only_without_helpers_and_for_players_that_end", "test_other_collects_are_refused"))
STOPS, NAMES = f"{S}::test_an_error_is_told_while_another_process_still_ends", f"{S}::test_it_names_whom_it_still_waits_for"
SINGLE, NEXT = f"{S}::test_a_single_player_with_the_loaded_net_is_refused_before_any_work", f"{B}::test_the_supervisor_names_the_job_after_this_one_and_what_forbids_it"
CREW = "tests/test_players_ahead.py::test_a_crew_that_misses_a_program_is_lost_and_its_collect_makes_all_of_them_anew"
SYNCED = f"{C}::test_a_folder_counts_as_filled_only_when_its_files_are_on_the_disk"
LAST = f"{S}::test_the_last_words_of_players_that_were_started_ahead_are_passed_on_when_all_have_ended"

T, WHOLE = "tests/test_beside_play_tool.py", "docs/experiments/source/2026-12-26-beside-play-whole-set/"
TOOL, KNOWN, NEW, SMALLER = f"{WHOLE}besideplay.py.txt", f"{WHOLE}known.py.txt", "scripts/runs/bw.py", "scripts/runs/bv.py"
WAITED, TOOK, WORD, PAIRS = (f"{T}::{x}" for x in ("test_a_generation_says_why_its_players_waited", "test_how_long_the_players_took_to_end", "test_the_rule_of_the_word", "test_two_pairs_and_a_card_that_answers_late"))
WAY, FOUND, ANSWER, COPY, SET = (f"{T}::{x}" for x in ("test_what_is_in_the_way_of_a_launch", "test_the_parent_and_its_programs_are_found_without_a_name", "test_only_the_known_games_played_as_asked_are_the_same",
                                                      "test_the_known_games_are_played_from_a_copy_of_new_programs", "test_the_two_settings_differ_in_the_set_only"))

RISES, PRICED, ACTED, LOOKED, TIMED, SMALL, THRICE = (f"{T}::{x}" for x in (
    "test_the_level_rises_with_the_ends_that_the_overlap_hides", "test_the_reading_says_up_to_which_price_the_older_net_pays", "test_early_play_has_to_have_acted",
    "test_others_memory_is_read_when_players_can_be_refused", "test_each_run_is_timed_by_its_own_words", "test_the_set_without_the_older_net_by_the_same_tool",
    "test_other_games_are_an_answer_only_after_three_makings"))
PARTS, RISING = f"{T}::test_without_the_older_net_both_settings_play_with_the_same_net", f"{T}::test_a_smaller_set_does_not_pass_beside_a_load_that_rises"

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
        ("only the names of the kernels' files are compared", FORWARD, "found.add((path, at.st_ino, at.st_mtime_ns))", "found.add((path, 0, 0))", [MISSING]),
        ("nothing is synced before the folder counts", FORWARD, "    sync_file_system(folder)\n", "", [SYNCED]),
        ("a sync that fails passes", "chess_anti_engine/simple_rl/common.py", "if libc.syncfs(fd) != 0:", "if libc.syncfs(fd) and False:", [SYNCED]),
        ("the folder still counts as filled", FORWARD, "    (folder / FILLED).unlink(missing_ok=True)\n", "", [MISSING, AGAIN, CREW]),
        ("the filling process may make none either", COLLECT, "not (fills or settings.forward_helpers)", "not settings.forward_helpers", [AGAIN, BEFORE]),
        ("players with helpers are refused too", COLLECT, "not (fills or settings.forward_helpers)", "not fills", [BEFORE]),
        ("players without helpers make what is missing", COLLECT, "exact, folder if alone else None)", "exact, None)", [AGAIN, BEFORE]),
        ("nobody looks for helpers before the first game", COLLECT, "    if alone:\n        _demand_no_helpers()\n", "", [BEFORE]),
    ],
    "ends": [
        ("the players' ends are waited for before the seal", COLLECT, "if leaving is not None and all(code == 0 or", "if False and all(code == 0 or", [SEALED]),
        ("a player without its last record is left", COLLECT, "return (spec.proc_dir / PROC_DONE).is_file() and (spec.proc_dir / ROW_STATS).is_file()", "return (spec.proc_dir / ROW_STATS).is_file()", [WRITTEN]),
        ("a player without its statistics is left", COLLECT, "return (spec.proc_dir / PROC_DONE).is_file() and (spec.proc_dir / ROW_STATS).is_file()", "return (spec.proc_dir / PROC_DONE).is_file()", [WRITTEN]),
        ("an exit code other than 0 passes", COLLECT, "bad = [(int(p), code) for p, code in codes.items() if code]", "bad = []", [BACK]),
        ("a bad end is told only after the last one", COLLECT, "if any(codes.values()) or not late:", "if not late:", [STOPS]),
        ("the others are left when one ends badly", COLLECT, "            _stop_children(self.children)\n        self._over()\n        if bad:\n", "        self._over()\n        if bad:\n", [STOPS]),
        ("a bad end is not said before the stop", COLLECT, 'print(f"[simple_rl] generation {self.specs[0].generation}: collect process(es) failed', '(lambda *_, **__: None)(f"[simple_rl] generation {self.specs[0].generation}: collect process(es) failed', [STOPS]),
        ("nobody hears who is waited for", COLLECT, "if wait([c.sentinel for c in late], timeout=SAYS_EVERY_S):", "if wait([c.sentinel for c in late]):", [NAMES]),
        ("a single player with the loaded net is let in", COLLECT, "if leaving is not None and crew is None and settings.forward_form == compiled_forward.MODULE", "if False and settings.forward_form == compiled_forward.MODULE", [SINGLE]),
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
        ("helpers and the overlap together", TABLE, "check(not self.seal_beside_ends or self.run_change.get(\"forward_form\", \"module\") == ", "check(True or self.run_change.get(\"forward_form\", \"module\") == ", [ASKED]),
        ("a table with a single player and the overlap", TABLE, "check(not self.seal_beside_ends or self.run_change.get(\"forward_form\", \"module\") != ", "check(True or self.run_change.get(\"forward_form\", \"module\") != ", [ASKED]),
        ("the next crew may load at the seal", CONTROL, "run_block.PLAYERS_ENDED if run_block.seals_beside_ends(", "run_block.PLAYERS_ENDED if False and run_block.seals_beside_ends(", [NEXT]),
        ("the ended players do not pass on what is due", COLLECT, "None if crew is None else crew.passes_on)", "None)", [LAST]),
        ("the trainer's crew never waits", CONDUCTOR, "run_block.trainer_first(start)  # whether", "False  # whether", [WAITS]),
    ],
    "whole": [
        ("nobody reads why players waited for the trainer", TOOL, ' or ahead.get("not_early"),', ",", [WAITED]),
        ("a late trainer is a failure", TOOL, ' or LATE_TRAINER in x["why"])]', ")]", [WORD]),
        ("the level of the test before", TOOL, '"mark": 1.10, "least": 1.09,', '"mark": 1.10, "least": 1.084,', [RISES]),
        ("the level does not ask for the players' ends", TOOL, 'round(max(kind["least"], alone / (1 - PRICE)), 4)', 'kind["least"]', [RISES]),
        ("the older net is free in the level", TOOL, "alone / (1 - PRICE)", "alone", [RISES]),
        ("the overlap is said to hide more than the job's work", TOOL, 'min(end["seconds"], stamps["trainer_build_started"][-1] - clock["played"])', 'end["seconds"]', [TOOK]),
        ("a ratio below the level is not refused", TOOL, "if bounds[1] < asked:", "if bounds[1] < mark:", [RISES]),
        ("a pass without early play", TOOL, "if 2 * sum(did) <= len(did):", "if False:", [WORD]),
        ("a pass does not say what was lost", TOOL, "*([lack] if kept else []), *full.values()", "*full.values()", [WORD]),
        ("a wrong price", TOOL, '"pays_up_to": round(1 - alone / middle, 4)', '"pays_up_to": round(1 - 1 / middle, 4)', [PRICED, PAIRS]),
        ("nobody asks whether trainer_first acted", TOOL, "if row[\"early_s\"] is not None and (late := not_behind_the_trainer(row, before)):", "if (late := None):", [PAIRS]),
        ("a missing stamp passes for trainer_first", TOOL, "    if moved is None or trained is None:\n", "    if moved is None or trained is None:\n        return None\n    if False:\n", [ACTED]),
        ("others' memory is looked up at the seal", TOOL, "sealed + ends + ADMISSION_S", "sealed + ADMISSION_S", [LOOKED]),
        ("nobody says when the players had ended", TOOL, 'ends = ((before or {}).get("ends") or {}).get("seconds", 0.0)', "ends = 0.0", [TIMED]),
        ("the smaller set is asked for early play", TOOL, '"early_s" if kind["older_net"] else "loading_s"', '"early_s"', [WAITED, SMALL]),
        ("the smaller set is due to the older net", TOOL, "2 if older else 1", "2", [SMALL]),
        ("another net in the smaller set is not said", TOOL, "if g not in same and (g == first or not older)]", "if g not in same and g == first]", [PARTS]),
        ("another net is excused though today's setting plays the line's games", TOOL, "if g != first and other and other[0] <= g]", "if g != first]", [PARTS]),
        ("any other game of today's setting excuses another net", TOOL, "if g != first and other and other[0] <= g]", "if g != first and other]", [PARTS]),
        ("the smaller set passes beside a load that rises", TOOL, 'if kind["slower"] is not None and (', "if False and (", [RISING]),
        ("a load that falls ends a pass", TOOL, 'out["trend"] > kind["slower"]', 'abs(out["trend"]) > kind["slower"]', [RISING]),
        ("the trend of the whole time counts for one pair", TOOL, '(1 / (today[-1]["pair"] - today[0]["pair"]))', "1", [RISING]),
        ("a negative price", TOOL, 'if s > 0 else "at no price"', 'if s > -9 else "at no price"', [TIMED]),
        ("nobody hears of the makings with other games", TOOL, 'if before := known.get("other_games_before"):', "if before := None:", [WAY]),
        ("only the first generation is compared", TOOL, "    for g in same:\n", "    for g in same[:1]:\n", [SMALL]),
        ("the line's first generation may be missing", TOOL, 'if rows["today"][0] and rows["today"][0] not in there:', "if False:", [PAIRS]),
        ("an unsealed generation of the line counts", TOOL, "/ f\"gen_{r['generation']:04d}/phase.json\").exists()]", "/ f\"gen_{r['generation']:04d}/collect/manifest.json\").exists()]", [PAIRS]),
        ("the players' ends are not kept", TOOL, 'd / "collect/players_ended.json", d / "train', 'd / "train', [PAIRS]),
        ("the first player's end stands for the last one's", TOOL, "played[-1] - max(lasts)", "played[-1] - min(lasts)", [TOOK]),
        ("a launch without the known games at this pin", TOOL, 'if known.get("pin") != env["PIN_SHA"]:', "if False:", [WAY]),
        ("a launch after other known games", TOOL, 'elif known.get("same") is not True:', "elif False:", [WAY]),
        ("changed programs", TOOL, 'or tree(bank / "inputs/programs") != env.get("PROGRAMS_TREE"):', "or False:", [WAY]),
        ("programs of a link from another end of the parent", TOOL, ' and given.get("end_sha256") == sha(old / "end.json")', "", [FOUND]),
        ("any sealed link is the parent", TOOL, 'if p.name.rpartition("-")[0] in due and (p', "if (p", [FOUND]),
        ("a refusal leaves the parent of before named", TOOL, "    sums.unlink(missing_ok=True)", "    sums.exists()", [FOUND]),
        ("two claims with room for one", TOOL, "COPIES_GIB if newest(bank) is None and not a.launch else REST_GIB", "REST_GIB", [WAY]),
        ("a launch of links that were made for the other set", TOOL, 'if made.get("set") != env.get("SET"):', "if False:", [WAY]),
        ("programs before the first seal", TOOL, 'if not (loop / f"gen_{base + 1:04d}/phase.json").exists():', "if False:", [FOUND]),
        ("the known games with helpers", KNOWN, "forward_helpers=False)", "forward_helpers=True)", [COPY]),
        ("known games that were played otherwise", KNOWN, " and as_asked and whole,", " and whole,", [ANSWER]),
        ("known games with programs that were made anew", KNOWN, " and as_asked and whole,", " and as_asked,", [ANSWER]),
        ("other games are an answer at once", KNOWN, "MAKINGS = 3 ", "MAKINGS = 1 ", [THRICE]),
        ("the same programs play again", KNOWN, 'for name in ("F", "K"):', 'for name in ("K",):', [THRICE]),
        ("the driver keeps the making before", KNOWN, 'for name in ("fill.json", "known.json"):', 'for name in ("known.json",):', [THRICE]),
        ("a making with other games is not kept", KNOWN, 'ct.say("other games: this making lies in", puts_away(d.out))', "pass", [THRICE]),
        ("games that were not played as asked are tried again", KNOWN, 'not said["same"] and said["as_asked"] and said["programs_from_disk_and_players_ended"]', 'not said["same"]', [THRICE]),
        ("the smaller set with the older net", SMALLER, '"players_ahead": True}', '"players_ahead": True, "older_net": True}', [SET]),
        ("the set without the wait for the trainer", NEW, ', "trainer_first": True', "", [SET]),
        ("the set with helpers", NEW, '"forward_helpers": False', '"forward_helpers": True', [SET]),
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
