"""Faults planted one at a time in the tool of the test on the card; the tests named beside each must fail. This branch only.

    python -u tests/planted_beside_play.py <group>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = "tests/test_beside_play_tool.py"
FOLDER = "docs/experiments/source/2026-12-26-beside-play-on-the-card"
TOOL, LAUNCH, PREPARE = f"{FOLDER}/besideplay.py.txt", f"{FOLDER}/launch.sh.txt", f"{FOLDER}/prepare.sh.txt"
WORD, GATE, WAY = f"{T}::test_the_rule_of_the_word", f"{T}::test_what_the_gate_says_ends_a_launch_only_for_another_job", f"{T}::test_what_is_in_the_way_of_a_launch"
OWN, LEFT = f"{T}::test_each_run_is_timed_by_its_own_words", f"{T}::test_what_does_not_end_is_named_and_nothing_is_given_back"
WHOLE, FREE = f"{T}::test_two_pairs_and_a_card_that_answers_late", f"{T}::test_the_card_is_free_at_once"
KILLED, KIT = f"{T}::test_another_job_the_time_and_a_driver_that_is_killed", f"{T}::test_the_banks_own_commands"
O = "tests/test_run_older_net.py"
CONDUCTOR, BLOCK, CHECKS, CONTROL, JOB = (f"scripts/{x}.py" for x in ("rl_run_block", "run_block", "run_checks", "run_control", "rl_run_phase"))
LOOK, AUDIT = f"{O}::test_a_job_that_is_lost_while_the_conductor_looks_at_the_card", f"{O}::test_the_audit_refuses_every_net_but_the_one_that_was_due"
CLAIM, MADE = f"{O}::test_the_claim_refuses_games_that_could_not_begin_early", f"{O}::test_early_play_is_never_without_its_mark"
ASKED, ONCE = (f"tests/test_run_block.py::{x}" for x in ("test_a_card_that_does_not_answer_is_asked_three_times", "test_the_room_is_looked_for_once_when_the_collect_is_sealed"))
GONE, WHO = f"{T}::test_from_which_loading_time_on_the_gain_is_gone", f"{T}::test_the_machine_is_watched_by_who_uses_it"
BROKE, NAMES = f"{T}::test_a_block_that_broke_off_ends_a_launch_only_for_another_job", f"{T}::test_a_generation_was_beside_another_job_only_if_somebody_is_named"
THINNED = f"{T}::test_no_launch_from_a_parent_that_the_packer_has_thinned"
PARENT, OUT = f"{FOLDER}/parent.sh.txt", f"{T}::test_a_pair_without_memory_for_other_jobs_sake_is_left_out"
NEAR, FULL, TWELVE = f"{T}::test_a_pair_is_judged_by_its_neighbours", f"{T}::test_a_card_that_was_full_once_is_named_and_twice_is_a_word", f"{T}::test_the_ratio_is_that_of_a_block_of_twelve"
CLOCK, ADDS, THEIRS = f"{T}::test_the_plan_ends_when_it_can_no_longer_end_in_time", f"{T}::test_the_driver_stops_and_adds_pairs_by_that_clock", f"{T}::test_memory_in_other_jobs_hands_is_no_word_about_the_setting"
SILENT = f"{T}::test_a_card_that_never_answers_is_written_down_and_stops_nothing"
TABLES = f"{T}::test_the_two_settings_differ_in_the_block_only"

# name, file, what stands there, what stands there with the fault, the tests that must fail (each of them)
FAULTS: dict[str, list[tuple[str, str, str, str, list[str]]]] = {
    "review": [
        ("no second look", CONDUCTOR, "                    left = not cleared(job, None)\n", "                    pass\n", [LOOK]),
        ("one that was lost during the look goes on", CONDUCTOR, "(waited := its_own(job, now)) is None:", "its_own(job, now) is None:", [LOOK]),
        ("a recovered generation's early play is lost", CONTROL, 'if r["code"] == 0 or r["recovered"] is not None}', 'if r["code"] == 0}', [f"{O}::test_early_play_that_came_to_a_generation_after_all_is_not_lost"]),
        ("a recount takes any output for early play", CONTROL, "or not self.occupied(left))", "or True)", [f"{O}::test_a_recount_takes_only_early_play_for_nothing"]),
        ("the audit lets early play into any run", CHECKS, 'require(("played_ahead" in stats) <= bool(older and ahead),', "require(True,", [AUDIT]),
        ("into a run without the flag", CHECKS, "<= bool(older and ahead),", "<= bool(ahead),", [AUDIT]),
        ("of players that had not loaded ahead", CHECKS, "<= bool(older and ahead),", "<= bool(older),", [AUDIT]),
        ("the mark goes before the log says so", JOB, "            print(f\"RUN_AHEAD {json.dumps({'why': why, **more} if crew is None else crew.says(log), sort_keys=True)}\", flush=True)\n            if crew is not None:\n                (phase.d / run_block.EARLY).unlink()",
         "            if crew is not None:\n                (phase.d / run_block.EARLY).unlink()\n            print(f\"RUN_AHEAD {json.dumps({'why': why, **more} if crew is None else crew.says(log), sort_keys=True)}\", flush=True)\n            if False:\n                pass",
         [f"{O}::test_a_job_that_is_lost_when_the_mark_goes_has_said_that_it_goes_on"]),
        ("the hidden folder stays", BLOCK, "    _unmade(folder)\n    if not", "    if not", [MADE]),
        ("the old reserve", CHECKS, " + older * EARLY_PLAY_HOST_GIB}", "}", [CLAIM]),
        ("the new reserve in every run", CHECKS, " + older * EARLY_PLAY_HOST_GIB}", " + EARLY_PLAY_HOST_GIB}", [CLAIM]),
    ],
    "repair": [
        ("nobody named ends the launch", TOOL, 'if (x in why or ": note: shared with: " in x) and another_job(x)]', 'if ": OK shared" in x or another_job(x)]', [GATE]),
        ("somebody named ends nothing", TOOL, '(x in why or ": note: shared with: " in x)', "(x in why)", [GATE]),
        ("nobody named is not written down", TOOL, 'if any(x.endswith(": OK shared") for x in new):', "if False:", [GATE]),
        ("a bare nvidia-smi is another job", TOOL, 'return holder is not None and holder[1].rpartition("/")[2] == "nvidia-smi"', "return False", [GATE, BROKE, WORD, NAMES]),
        ("any program with that word in it", TOOL, 'holder[1].rpartition("/")[2] == "nvidia-smi"', '"nvidia-smi" in words', [GATE]),
        ("a block that broke off is not looked at", TOOL, 'if line.startswith("the block is over") and another_job(line):', "if False:", [BROKE]),
        ("the block of one makes it unread", TOOL, 'NOBODY in x["why"] or ', "", [WORD]),
        ("a record without a name is trouble", TOOL, 'if gpu.get("status") in ("OK", "OK shared") else', 'if gpu.get("status") == "OK" else', [NAMES]),
        ("a record with a name is none", TOOL, "    return named or (", "    return (", [NAMES]),
        ("the parent's files are not looked for", TOOL, "if gone := [name for size, name in due if not same_size(parent / name, int(size))]:", "if gone := []:", [THINNED]),
        ("another size is the same file", TOOL, "return path.stat().st_size == size", "return path.stat().st_size >= 0", [THINNED]),
        ("no list is no matter", TOOL, "    if not due:\n        wrong.append", "    if not due:\n        waits.append", [THINNED]),
        ("the list forgets the earlier generations", TOOL, "(*vn_checks.inventory(loop, last), ", '(*(y for y in vn_checks.inventory(loop, last) if f"gen_{last:04d}" in y), ', [KIT]),
    ],
    "morning": [
        ("a silent card is asked once", CONDUCTOR, "NO_ANSWER_TRIES = 3 ", "NO_ANSWER_TRIES = 1 ", [ASKED]),
        ("a silent card is asked for ever", CONDUCTOR, "                self.tries -= 1\n", "", [ASKED]),
        ("no room is asked again", CONDUCTOR, "                    self.tries = 0\n", "", [ONCE]),
        ("a silent card ends the early play for good", CONDUCTOR, "except subprocess.TimeoutExpired as exc:  # nobody", "except ZeroDivisionError as exc:  # nobody", [ASKED]),
        ("first moves of the first crew only", TOOL, "max(stamps[key]) for name, key", "stamps[key][0] for name, key", [OWN]),
        ("the limit forgets the block's first", TOOL, "round(now + share(r) * today - new, 1)", "round(now + today / r - new, 1)", [GONE]),
        ("the limit is counted from the seal", TOOL, "round(now + share(r)", "round(share(r)", [GONE]),
        ("crews that did not begin early count", TOOL, ' and r["early_s"] is not None]\n    if not moves', "]\n    if not moves", [GONE]),
        ("our own work is everybody's", TOOL, "    ours, more = {os.getpid()}, True\n", "    ours, more = {os.getpid()}, False\n", [WHO]),
        ("cells without a reading have one", TOOL, "        if mine:\n            names", "        if True:\n            names", [WHO]),
        ("the machine is not watched", TOOL, "        self.machine.thread.start()\n", "", [WHOLE]),
    ],
    "rules": [
        ("another mark", TOOL, "MARK, LEVEL = 1.10, 1.084", "MARK, LEVEL = 1.09, 1.084", [WORD]),
        ("another level", TOOL, "MARK, LEVEL = 1.10, 1.084", "MARK, LEVEL = 1.10, 1.0", [WORD]),
        ("a higher level", TOOL, "MARK, LEVEL = 1.10, 1.084", "MARK, LEVEL = 1.10, 1.0999", [WORD]),
        ("another limit of the card", TOOL, "CARD_LIMIT_MIB = 24 * 1024", "CARD_LIMIT_MIB = 25 * 1024", [FULL]),
        ("a stopped launch has a word", TOOL, '*([f["stopped"]] if f["stopped"] and not enough else []), ', "", [WORD]),
        ("the clock takes three whole pairs away", TOOL, 'if f["stopped"] and not enough else', 'if f["stopped"] else', [WORD]),
        ("pairs may be missing", TOOL, "    if len(pairs) < f[\"least\"]:\n", "    if False:\n", [WORD, OUT]),
        ("a failed job is no matter", TOOL, ', *f["trouble"],', ",", [WORD]),
        ("a late answer makes it unread", TOOL, 'if not (SLOW.search(x["why"]) or NOBODY', "if not (NOBODY", [WORD]),
        ("a lost player is no matter", TOOL, "    if unread or middle is None", "    if (unread and not odd) or middle is None", [WORD]),
        ("another net is only unread", TOOL, "    if other:\n", "    if other and not f['stopped']:\n", [WORD]),
        ("few readings are not named", TOOL, "< FEW_READINGS", "< 0", [f"{T}::test_a_memory_that_was_hardly_read_is_named"]),
        ("a late answer ends the launch", TOOL, "if odd := [x for x in why if not SLOW.search(x)]:", "if odd := why:", [GATE]),
        ("another job ends nothing", TOOL, 'if theirs := [x for x in new if (x in why or ": note: shared with: " in x) and another_job(x)]:', "if theirs := []:", [GATE]),
        ("odd refusals go on for ever", TOOL, "ODD_REFUSALS = 4 ", "ODD_REFUSALS = 40 ", [GATE]),
        ("half a line is read", TOOL, '    more = more[:more.rfind(b"\\n") + 1]\n', "", [GATE]),
        ("a card without an answer ends the thread", TOOL, "        except Exception as exc:\n            self.failed += 1", "        except ValueError as exc:\n            self.failed += 1",
         [f"{T}::test_a_card_that_never_answers_is_written_down_and_stops_nothing"]),
        ("the cells in another order", TOOL, 'NAMES = {"new": "BR", "today": "TR"}', 'NAMES = {"today": "TR", "new": "BR"}', [f"{T}::test_the_order_of_the_cells"]),
        ("a job with a record still works", TOOL, ' if not p.with_suffix(".json").exists())', ")", [f"{T}::test_a_retry_after_a_late_answer_gives_the_hold_away_again"]),
        ("a refused job has begun", TOOL, '"\\nRUN_ADMITTED\\n" in p.read_text', '"" in p.read_text', [f"{T}::test_a_retry_after_a_late_answer_gives_the_hold_away_again"]),
        ("why a block broke is not looked up", TOOL, 'if row["not_early"] == BEGINS:', "if False:", [f"{T}::test_where_a_broken_block_says_why"]),
        ("half a line of the card's file", TOOL, 'rpartition("\\n")[0].splitlines()', "splitlines()", [f"{T}::test_half_a_line_of_a_killed_driver_is_left_out"]),
        ("a pin with other code", TOOL, "    if code:\n", "    if False:\n", [WAY]),
        ("a pin with changes", TOOL, ' or git("status", "--porcelain"):', ":", [WAY]),
        ("a changed file of the bank", TOOL, 'check=False, capture_output=True).returncode]\n', 'check=False, capture_output=True).returncode < 0]\n', [WAY, THINNED]),
        ("a parent without a seal", TOOL, '    if not (bank / "PARENT-SUMS").exists():\n', "    if False:\n", [THINNED]),
        ("HOLD is not looked at", TOOL, 'if (bank / "HOLD").exists():', "if False:", [WAY]),
        ("a pair is used twice", TOOL, ' and not (found[-1] / "began").exists()', "", [WAY]),
        ("another job of ours", TOOL, "if others.returncode:", "if False:", [WAY]),
        ("any nice", TOOL, "        if os.nice(0):\n", "        if False:\n", [WAY]),
        ("today's setting has a block", "scripts/runs/tr.py", 'again-today.md")', 'again-today.md", block={"generations": 3, "lanes": 1})', [TABLES]),
        ("the new setting lacks the older net", "scripts/runs/br.py", ', "older_net": True', "", [f"{T}::test_the_two_settings_differ_in_the_block_only"]),
        ("a resume's second word counts", TOOL, '"validated": seen[0]', '"validated": seen[-1]', [OWN]),
        ("the other run's words count", TOOL, 'if e.get("side") == name]', "if True]", [OWN]),
        ("a refusal before the first job is free", TOOL, 'asked = min(r["begin"] for _, r in records) / 1e9', "asked = begin", [OWN]),
        ("git cannot fail", TOOL, "        if done.returncode:\n            wrong", "        if False:\n            wrong", [WAY]),
        ("the card is given back too early", TOOL, "    if left:\n        back = [", "    if False:\n        back = [", [LEFT]),
        ("no kill", TOOL, "for stop in (None, signal.SIGTERM, signal.SIGKILL):", "for stop in (None, signal.SIGTERM):", [LEFT]),
    ],
    "pairs": [
        ("the ratio is that of a block of three", TOOL, "BLOCK = 12  #", "BLOCK = 3  #", [TWELVE]),
        ("the bounds are half as wide", TOOL, "3: 1.886, 4: 1.638}", "3: 0.943, 4: 0.819}", [TWELVE, WORD]),
        ("the bounds change places", TOOL, "for x in (half, -half)]", "for x in (-half, half)]", [TWELVE]),
        ("only the cell after it is a neighbour", TOOL, 'for k in ((i - 1, "today"), (i, "today")) if', 'for k in ((i, "today"),) if', [NEAR]),
        ("a pair left out counts", TOOL, "for c in cells} - dropped):", "for c in cells}):", [NEAR, OUT]),
        ("load is not told apart", TOOL, "beside_ > OTHERS_MOST}", "beside_ > 100}", [NEAR]),
        ("one full cell is a word", TOOL, "| set(full)) > 1:", "| set(full)) > (not full):", [FULL]),
        ("the two kinds of want are counted apart", TOOL, 'len({x["pair"] for x in room} | set(full)) > 1', 'max(len({x["pair"] for x in room}), len(full)) > 1', [FULL]),
        ("two pairs are enough for want of room", TOOL, "    if not unread and len({x", '    if (not unread or len(pairs) < f["least"]) and len({x', [WORD]),
        ("a reading without the runs", TOOL, 'if not Path(side["run"]).is_dir()]:', "if False]:", [OUT]),
        ("what has ended is not ours", TOOL, 'sum(now["jobs"][p][4] for p in ours', 'sum(now["jobs"][p][1] for p in ours', [WHO]),
        ("today's full cells count", TOOL, 'if c["side"] == "new" and (c["card_peak_mib"]', 'if (c["card_peak_mib"]', [FULL]),
        ("a full card is not named", TOOL, "                                                                     *full.values(), *([", "                                                                     *([", [FULL]),
        ("one refusal for room is a word", TOOL, 'len({x["pair"] for x in room} | set(full)) > 1', "len(room) > 0", [WORD]),
        ("others' memory counts against the setting", TOOL, "NO_ROOM.search(x[\"why\"]) and not of_the_machine(x)]", "NO_ROOM.search(x[\"why\"])]", [WORD]),
        ("our own memory does not", TOOL, '(x["others_gib"] or 0) > OTHERS_GIB', "True", [THEIRS, WORD]),
        ("the card's memory is the machine's", TOOL, 'MACHINE_FULL.search(x["why"]) is not None', "True", [THEIRS]),
        ("the present step does not count", TOOL, 'slower = max(pace(plan["quiet"], done), since / now)', 'slower = pace(plan["quiet"], done)', [CLOCK, ADDS]),
        ("the first steps count for ever", TOOL, "last = done[-2:]", "last = done", [CLOCK]),
        ("a start costs nothing", TOOL, 'return quiet["start"] + quiet[kind]', "return quiet[kind]", [CLOCK]),
        ("a hopeless plan goes on", TOOL, "if needs is not None and time.monotonic() + needs > self.until:", "if False:", [ADDS]),
        ("a fourth pair is begun at any time", TOOL, 'if k >= self.plan["least"] and time.monotonic() + another > self.until:', "if False:", [ADDS]),
        ("no fourth pair", TOOL, 'if k >= self.plan["least"] and time.monotonic() + another > self.until:', 'if k >= self.plan["least"]:', [ADDS, f"{T}::test_the_order_of_the_cells"]),
        ("a cell's time is that of its first generation too", TOOL, 'if side == "new" else each', "if False else each", [WHOLE]),
        ("others' processors are no matter", TOOL, 'if load_["others"] > OTHERS_MOST:', "if False:", [WAY]),
        ("others' memory is no matter", TOOL, "if free_mib() < FREE_LEAST_GIB * 1024:", "if False:", [WAY]),
        ("others' memory is ours", TOOL, "theirs += 0 if p in ours else pages", "theirs += 0", [WHO]),
        ("a silent card is not summed up", TOOL, "if r[3] >= SLOW_S) / (c", "if r[3] < 0) / (c", [f"{T}::test_half_a_line_of_a_killed_driver_is_left_out"]),
        ("the parent's list is not sealed", PARENT, "sha256sum parent.env inputs/parent-files.txt >", "sha256sum parent.env > /dev/null; echo >", [KIT]),
        ("the copies are not named at the end", TOOL, "the copies must go: rm -r {out}/links", "the copies must go", [KIT]),
    ],
    "walk": [
        ("no HOLD at the end of a cell", TOOL, "                side.hold.touch()  # no further job of the run begins from now on\n", "                pass\n", [WHOLE]),
        ("the programs keep the line's paths", TOOL, "str(listing.with_name(name)) for name in", 'load(listing)["child_paths"][name] for name in', [WHOLE]),
        ("a slow reading ends the launch", TOOL, "        if now - before >= SLOW_S:\n", "        if now - before >= SLOW_S:\n            os.kill(os.getpid(), signal.SIGTERM)\n", [WHOLE]),
        ("other games in the first generation", TOOL, '(content_digest(games(x, first))["content_sha256"], sha(games(x, first) / "games.jsonl")) for x', 'content_digest(games(x, first))["content_sha256"] for x', [WHOLE]),
        ("other rows in the first generation", TOOL, '(content_digest(games(x, first))["content_sha256"], sha(games(x, first) / "games.jsonl")) for x', 'sha(games(x, first) / "games.jsonl") for x', [WHOLE]),
        ("the line's games are not compared", TOOL, "        if first in other:\n", "        if False:\n", [WHOLE]),
        ("the identity checks are left out", TOOL, '            self.step(name, "I", 0)\n', "            pass\n", [WHOLE]),
    ],
    "stops": [
        ("play.sh is not seen", TOOL, "        if touched > self.since:\n", "        if False:\n", [FREE + "[_takes_the_card-play.sh]"]),
        ("the end of the gap is not seen", TOOL, '            raise Stopped(f"{hold.name} is gone: the line has the card back") from None\n', "            return\n",
         [FREE + "[_gives_it_back-the line has the card back]"]),
        ("HOLD in the bank is not seen", TOOL, 'if os.path.lexists(self.plan["bank_hold"]):', "if False:", [FREE + "[_holds_the_bank-HOLD was laid]"]),
        ("the driver leaves its supervisor", TOOL, "        finally:\n            self.ends()\n", "        finally:\n", [FREE + "[_takes_the_card-play.sh]"]),
    ],
    "others": [
        ("the time does not end it", TOOL, "if time.monotonic() > self.until:", "if False:", [ADDS]),
        ("a hopeless plan goes on in a real launch", TOOL, "if needs is not None and time.monotonic() + needs > self.until:", "if False:", [KILLED]),
        ("a folder is used twice", TOOL, '(out / "began").open("x")', '(out / "began").open("w")', [KILLED]),
        ("what a killed driver leaves goes on", TOOL, "    (Path(side[\"run\"]) / \"PAUSE\").touch()\n    left = works_in(side)\n", "    left = works_in(side)\n", [KILLED]),
        ("a supervisor without a job is not found", TOOL, 'names = [], (str(side["run"]).encode(), str(side["permit"]).encode())', 'names = [], (str(side["run"]).encode(),)', [KILLED]),
        ("the lock is not asked for", LAUNCH, "flock -n 9 ||", "true ||", [KIT]),
        ("DRY launches", LAUNCH, 'if [ "$DRY" = 1 ]; then say "DRY: launches nothing.', 'if [ "$DRY" = 2 ]; then say "DRY: launches nothing.', [KIT]),
        ("a second pair is made", PREPARE, 'if [ -e "$B/run-$last/plan.json" ]', 'if false && [ -e "$B/run-$last/plan.json" ]', [KIT]),
    ],
}


def fails(test: str) -> tuple[bool, str]:
    """Whether the test fails. A test that is not found, or cannot be collected, is an error of this file or a fault too coarse to say anything."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", test], cwd=ROOT, capture_output=True, text=True, check=False)
    if r.returncode not in (0, 1) or " error in " in r.stdout or "\nERROR " in r.stdout:
        return "PLANTED" in r.stdout, r.stdout[-1500:]
    return r.returncode == 1, r.stdout[-1500:]


def main() -> int:
    chosen, bad = FAULTS[sys.argv[1]], []
    for test in sorted({t for *_, tests in chosen for t in tests}):
        failed, said = fails(test)
        print(f"without a fault: {'FAILS' if failed or '100%' not in said else 'passes'}  {test}", flush=True)
        if failed or "100%" not in said:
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
