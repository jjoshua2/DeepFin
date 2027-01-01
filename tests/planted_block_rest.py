"""Faults planted in the card's rest (block.rest_s); the tests must see each. This branch only."""
from __future__ import annotations

import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG, LIMIT_S = ROOT / "out.log", 900
REST, LEARN, VN, PHASE, BLOCK, CHECKS, TABLE = ("chess_anti_engine/simple_rl/card_rest.py", "chess_anti_engine/simple_rl/learn.py", "scripts/rl_vn_phase.py", "scripts/rl_run_phase.py", "scripts/run_block.py",
                                                "scripts/run_checks.py", "scripts/run_table.py")
FAULTS = [
    # the wait
    ("nobody waits", REST, "        time.sleep(more)\n", "        break\n"),
    ("no limit when the clock is set back", REST, "min(at - time.time(), begun + 2 * most - time.monotonic())", "at - time.time()"),
    ("a small step back of the clock ends the wait", REST, "begun + 2 * most", "begun + most"),
    ("a wait serves two learn steps", REST, "        self._last = None  # of this learn step alone\n", ""),
    ("what was asked is said, not what was", REST, '"trainer_began": began,', '"trainer_began": self._last + self.seconds + self.later,'),
    ("the trainer says that it left when it began", REST, '"trainer_left": time.time()}', '"trainer_left": self._said["trainer_began"]}'),
    ("the trainer waits no longer than the players", REST, "        if self.later:\n", "        if False:\n"),
    ("the longer wait counts from the rest though the players came later", REST, "            self._told = over = time.time()\n", "            self._told = time.time()\n"),
    ("the longer wait counts from now though nobody began", REST, "_until(over + self.later, self.later)", "_until((self._told or time.time()) + self.later, self.later)"),
    ("the players wait as long as the trainer", REST, "        over = last_work + self.seconds\n", "        over = last_work + self.seconds + self.later\n"),
    ("nobody learns when the players were told", REST, '"players_told": self._told,', '"players_told": None,'),
    ("what was told before one learn step is said of the next", REST, "self._last, self._told, self._said = last_work, None, None", "self._last, self._said = last_work, None"),
    ("the longer wait is not counted", REST, "            self._waited += _until(", "            _until("),
    # the learn step and the job
    ("the trainer is made first", LEARN, "    if rest is not None:\n        rest.ends()\n", ""),
    ("the record does not say it", LEARN, '        **({} if rest is None else {"card_rest": rest.says()}),\n', ""),
    ("a reference may run during the rest", LEARN, "    if rest is not None and float(settings.policy_prior_mix) < 1.0", "    if False and float(settings.policy_prior_mix) < 1.0"),
    ("the rest is not read", BLOCK, 'return (start.get("block") or {}).get("rest_s", 0)', "return 0"),
    ("the longer wait is not read", BLOCK, 'return (start.get("block") or {}).get("trainer_later_s", 0)', "return 0"),
    ("the job waits for nothing", VN, "                block.rests(phase)\n", ""),
    ("any job may be asked", VN, "            if block is None or leaving is None:\n", "            if False:\n"),
    ("the block forgets the longer wait", PHASE, "CardRest(rest_s, trainer_later_s) if rest_s", "CardRest(rest_s) if rest_s"),
    ("the job does not hand the longer wait on", PHASE, "run_block.rest_s(start), run_block.trainer_later_s(start))", "run_block.rest_s(start))"),
    ("the players begin at the seal all the same", PHASE, "        if self.rest is None:\n            self._begins_at_once()\n", "        self._begins_at_once()\n"),
    ("the players begin before the rest", PHASE, "        self.rest.waits(phase.last_work(), self._begins_at_once)\n", "        told = self._begins_at_once()\n        self.rest.waits(phase.last_work(), lambda: told)\n"),
    ("the players begin only after the first update", PHASE, "self.rest.waits(phase.last_work(), self._begins_at_once)", "self.rest.waits(phase.last_work(), lambda: False)"),
    ("the players were given nothing, and it is said that they were", PHASE, "        return self.words is not None\n", "        return True\n"),
    ("the players were given it, and it is said that they were not", PHASE, "        return self.words is not None\n", "        return False\n"),
    # the audit
    ("the rest counts from the first player to end", CHECKS, "return max([run_block.ended(p)", "return min([run_block.ended(p)"),
    ("the rest counts from the beginning of the play", BLOCK, 'return player["started_at"] + player["wall_seconds"]', 'return player["started_at"]'),
    ("the audit forgets the learn step before", CHECKS, '([] if before is None else [before["trainer_left"]])', "[]"),
    ("the audit lets a missing record pass", CHECKS, '        require(said.get("asked_s") == asked and', '        if not said:\n            return None\n        require(said.get("asked_s") == asked and'),
    ("the audit lets another rest pass", CHECKS, 'require(said.get("asked_s") == asked and said.get("trainer_later_s") == later,', 'require(said.get("trainer_later_s") == later,'),
    ("the audit lets another longer wait pass", CHECKS, 'require(said.get("asked_s") == asked and said.get("trainer_later_s") == later,', 'require(said.get("asked_s") == asked,'),
    ("the audit believes the last work", CHECKS, '        require(abs(said["last_work"] - last) < 1e-3, ', '        last = said["last_work"]\n        require(True, '),
    ("the audit lets a short rest of the trainer pass", CHECKS, "require(after >= asked + later - run_block.REST_CLOCK_S,", "require(after >= 0,"),
    ("the audit forgets the longer wait after the last work", CHECKS, "require(after >= asked + later - run_block.REST_CLOCK_S,", "require(after >= asked - run_block.REST_CLOCK_S,"),
    ("the audit forgets the longer wait after the players", CHECKS, 'require(told is None or said["trainer_began"] - told >= later - run_block.REST_CLOCK_S,', "require(True,"),
    ("the audit lets a short rest of the players pass", CHECKS, 'require(after >= before["asked_s"] - run_block.REST_CLOCK_S,', "require(after >= 0,"),
    ("the audit lets a trainer pass that knew of no player", CHECKS, 'require(ahead <= run_block.REST_CLOCK_S or before["players_told"] is not None,', "require(True,"),
    ("the audit does not look at the players", CHECKS, "        self.players_rested(stats)\n", ""),
    ("the audit allows no second", BLOCK, "REST_CLOCK_S = 1.0", "REST_CLOCK_S = 0.0"),
    ("the audit allows five seconds", BLOCK, "REST_CLOCK_S = 1.0", "REST_CLOCK_S = 5.0"),
    ("the row does not say it of the trainer", CHECKS, '            out["lever"]["card_rest"] = rest\n', "            pass\n"),
    ("the row does not say by how much the trainer came later", CHECKS, '**({"trainer_after_players_s": round(ahead, 1)} if ahead > 0 else {})', ""),
    ("a rest that nobody asked for passes", CHECKS, '            require(not said, f"line {self.line}: the card rested', '            require(True, f"line {self.line}: the card rested'),
    ("a generation without a record before it passes", CHECKS, "        require(said is not None or not here, ", "        require(True, "),
    # the table
    ("the table takes any number", TABLE, "of=lambda x: _whole(1)(x) and x <= run_block.REST_MOST_S)", "of=lambda x: True)"),
    ("the table takes a rest without a job that stays", TABLE, 'check("stays" in out, ', "check(True, "),
    ("the table takes a longer wait without a rest", TABLE, 'check("rest_s" in out and out.get("stays") == "at_seal",', 'check(out.get("stays") == "at_seal",'),
    ("the table takes a longer wait in the other order", TABLE, 'check("rest_s" in out and out.get("stays") == "at_seal",', 'check("rest_s" in out,'),
    ("the table drops the longer wait", TABLE, 'for k in ("rest_s", "trainer_later_s"):', 'for k in ("rest_s",):'),
    ("the table drops the rest", TABLE, 'for k in ("rest_s", "trainer_later_s"):', 'for k in ("trainer_later_s",):'),
]


def failed() -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "pytest", "-v", "--tb=line", "-m", "not slow", f"--junitxml={out}", "tests/test_card_rest.py"], cwd=ROOT, check=False, stdout=LOG.open("w"), timeout=LIMIT_S)
    except subprocess.TimeoutExpired:
        return {f"HANGS for {LIMIT_S} s in " + LOG.read_text().splitlines()[-1]}
    print("seconds", round(time.monotonic() - began, 1), flush=True)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) > 30, len(cases)
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


part, parts = int(sys.argv[1]), int(sys.argv[2])
assert not (bad := failed()), (bad, LOG.read_text()[-6000:])
missed = []
mine = [x for x in FAULTS if "said of the next" in x[0] or "serves two" in x[0]][part::parts]
assert mine
for name, file, there, instead in mine:
    at = ROOT / file
    text = at.read_text()
    assert text.count(there) == 1, (name, text.count(there))
    at.write_text(text.replace(there, instead))
    seen = failed()
    at.write_text(text)
    print("SEEN" if seen else "MISSED", name, sorted(seen), flush=True)
    missed += [] if seen else [name]
print("FAULTS", len(mine), "MISSED", missed)
raise SystemExit(bool(missed))
