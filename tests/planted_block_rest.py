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
    ("nobody waits", REST, "            time.sleep(more)\n", "            break\n"),
    ("the learn step before is forgotten", REST, "played if self._left is None else max(played, self._left), None", "played, None"),
    ("no limit when the clock is set back", REST, "min(self._last + self.seconds - time.time(), begun + self.seconds - time.monotonic())", "self._last + self.seconds - time.time()"),
    ("a wait serves two learn steps", REST, "        self._last = None  # of this learn step alone\n", ""),
    ("what was asked is said, not what was", REST, '"trainer_began": began,', '"trainer_began": self._last + self.seconds,'),
    ("nobody learns when the trainer left", REST, "        self._left = time.time()\n        return {**self._said, \"trainer_left\": self._left}", "        return {**self._said, \"trainer_left\": time.time()}"),
    ("the trainer is made first", LEARN, "    if rest is not None:\n        rest.ends()\n", ""),
    ("the record does not say it", LEARN, '        **({} if rest is None else {"card_rest": rest.says()}),\n', ""),
    ("a reference may run during the rest", LEARN, "    if rest is not None and float(settings.policy_prior_mix) < 1.0", "    if False and float(settings.policy_prior_mix) < 1.0"),
    ("the setting is not read", BLOCK, 'return (start.get("block") or {}).get("rest_s", 0)', "return 0"),
    ("the job waits for nothing", VN, "                block.rests(phase)\n", ""),
    ("any job may be asked", VN, '            require(block is not None and leaving is not None, "only a job that stays for its block lets the card rest")\n', ""),
    ("the players begin at the seal all the same", PHASE, "        if self.rest is None:\n            self._begins_at_once()\n", "        self._begins_at_once()\n"),
    ("the players begin before the rest", PHASE, "        self.rest.waits(max(run_block.ended(p) for p in procs))\n        self._begins_at_once()\n", "        self._begins_at_once()\n        self.rest.waits(max(run_block.ended(p) for p in procs))\n"),
    ("the players begin only after the first update", PHASE, "for p in procs))\n        self._begins_at_once()\n", "for p in procs))\n"),
    ("the rest counts from the first player to end", PHASE, "waits(max(run_block.ended(p)", "waits(min(run_block.ended(p)"),
    ("the rest counts from the beginning of the play", BLOCK, 'return player["started_at"] + player["wall_seconds"]', 'return player["started_at"]'),
    ("the audit lets a missing record pass", CHECKS, '        require(said is not None and said["asked_s"] == asked,', '        if said is None:\n            return None\n        require(said["asked_s"] == asked,'),
    ("the audit lets another length pass", CHECKS, 'require(said is not None and said["asked_s"] == asked,', "require(said is not None,"),
    ("the audit believes the last work", CHECKS, '        require(abs(said["last_work"] - last) < 1e-3, ', '        last = said["last_work"]\n        require(True, '),
    ("the audit forgets the learn step before", CHECKS, 'last = last if before is None else max(last, before["trainer_left"])', "last = last if before is None else max(last, 0)"),
    ("the audit lets a short rest of the trainer pass", CHECKS, "require(rested >= asked - run_block.REST_CLOCK_S,", "require(rested >= 0,"),
    ("the audit lets a short rest of the players pass", CHECKS, 'require(after >= before["asked_s"] - run_block.REST_CLOCK_S,', "require(after >= 0,"),
    ("the audit does not look at the players", CHECKS, "        self.players_rested(stats)\n", ""),
    ("the audit allows no second", BLOCK, "REST_CLOCK_S = 1.0", "REST_CLOCK_S = 0.0"),
    ("the audit allows five seconds", BLOCK, "REST_CLOCK_S = 1.0", "REST_CLOCK_S = 5.0"),
    ("the row does not say it", CHECKS, '            out["lever"]["card_rest"] = rest\n', "            pass\n"),
    ("a rest that nobody asked for passes", CHECKS, '            require(said is None, f"line {self.line}: the card rested', '            require(True, f"line {self.line}: the card rested'),
    ("a generation without a record before it passes", CHECKS, "        require(said is not None or not here, ", "        require(True, "),
    ("the table takes any number", TABLE, 'of=lambda x: _whole(1)(x) and x <= run_block.REST_MOST_S)', "of=lambda x: True)"),
    ("the table takes it without a job that stays", TABLE, 'check("stays" in out, ', "check(True, "),
    ("the table drops it", TABLE, 'out["rest_s"] = r.take(', "_ = r.take("),
]


def failed() -> set[str]:
    out = ROOT / "out.xml"
    out.unlink(missing_ok=True)
    began = time.monotonic()
    try:
        subprocess.run([sys.executable, "-u", "-m", "pytest", "-v", "--tb=line", f"--junitxml={out}", "tests/test_card_rest.py"], cwd=ROOT, check=False, stdout=LOG.open("w"), timeout=LIMIT_S)
    except subprocess.TimeoutExpired:
        return {f"HANGS for {LIMIT_S} s in " + LOG.read_text().splitlines()[-1]}
    print("seconds", round(time.monotonic() - began, 1), flush=True)
    cases = list(ET.parse(out).getroot().iter("testcase"))
    assert len(cases) > 30, len(cases)
    return {str(c.get("name")) for c in cases if c.find("failure") is not None or c.find("error") is not None}


part, parts = int(sys.argv[1]), int(sys.argv[2])
assert not (bad := failed()), (bad, LOG.read_text()[-6000:])
missed = []
mine = FAULTS[part::parts]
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
