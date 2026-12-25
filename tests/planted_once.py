"""For one run of the checks only: each fault is planted in a copy of this commit, and the tests beside it must see it. A later commit takes these files away."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
AH, CF, CO = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("players_ahead", "compiled_forward", "collect"))
BL, PH, CK, CT = "scripts/rl_run_block.py", "scripts/rl_run_phase.py", "scripts/run_checks.py", "scripts/run_control.py"
PLAYERS = ["tests/test_players_ahead.py", "-k", "not lean16_compiled and not running_net and not programs_were_not_made"]
WEIGHTS = ["tests/test_players_ahead.py", "-k", "lean16_compiled or running_net or programs_were_not_made"]
BLOCK = ["tests/test_run_block.py", "-k", "job or hold or ahead or ends"]
RUN = ["tests/test_run_players.py", "-k", "claim or audit"]
LINE = ["tests/test_run_block_line.py", "-k", "load_ahead_play"]

FAULTS = {
    "players": (PLAYERS, [
        ("the digest of the net's file is not looked at", AH, "    if sha256_file(Path(mine.checkpoint)) != sha256:\n", "    if False:\n"),
        ("other settings are not refused by the crew", AH, "if why is None and [loaded_by", "if False and [loaded_by"),
        ("the net that was loaded ahead is played, and nobody looks", AH, "    collect._play_proc(mine,", "    import dataclasses\n    mine = dataclasses.replace(mine, checkpoint=spec.checkpoint)\n    collect._play_proc(mine,"),
        ("the seed of the generation before", AH, "    collect._play_proc(mine,", "    import dataclasses\n    mine = dataclasses.replace(mine, seed=spec.seed)\n    collect._play_proc(mine,"),
        ("the openings of the generation before", AH, "    collect._play_proc(mine,", "    import dataclasses\n    mine = dataclasses.replace(mine, openings=spec.openings)\n    collect._play_proc(mine,"),
        ("a lost process is not seen", AH, "        return f\"collect process(es) ended while they waited (process, exit code): {gone}\" if gone else None\n", "        return None\n"),
        ("a process that ended while it loaded is not seen", AH, "                return f\"collect process {spec.proc} ended while it loaded (exit code {child.exitcode})\"\n", "                return None\n"),
        ("the end of a crew leaves its processes", AH, "        collect._stop_children(self.children)\n", "        pass\n"),
        ("the processes write where they loaded", AH, "    if output is not None:\n        writes_to(output)\n", ""),
        ("nobody is told that they loaded ahead", CO, "        stats[\"loaded_ahead\"] = ahead ", "        ahead = ahead "),
        ("a loaded crew is charged twice", CO, "            else check_vram(settings, checkpoint, loaded=True))\n", "            else check_vram(settings, checkpoint))\n"),
        ("the margin is not asked for", CO, "            detail[\"need_gib\"] *= 1 - 1 / _COMPILED_PLAYER_MARGIN\n", "            detail[\"need_gib\"] = 0.0\n")]),
    "weights": (WEIGHTS, [
        ("the weights are not written, and nobody compares", CF, "            t.copy_(new[k])\n    if other := [k for k, t in old.items() if not torch.equal(t, new[k])]:\n", "            pass\n    if other := []:\n"),
        ("weights that did not arrive are not seen", CF, "    if other := [k for k, t in old.items() if not torch.equal(t, new[k])]:\n", "    if other := []:\n"),
        ("the replays go on from the net before", CF, "        graphs.replays = 0\n", "        pass\n"),
        ("a net of another design is taken", CF, "    if design != wanted or kinds != new_kinds:\n", "    if False:\n"),
        ("the programs' folder is made anew under players that have loaded from it", CO, "            if crew is None and settings.forward_form != compiled_forward.MODULE", "            if settings.forward_form != compiled_forward.MODULE"),
        ("the players keep the net that they loaded with, and nobody compares", CO, "        compiled_forward.takes(running, model)\n", "        pass\n")]),
    "block": (BLOCK, [
        ("a HOLD is not seen", BL, "        if os.path.lexists(self.job[\"unless\"]):\n", "        if False:\n"),
        ("a HOLD does not end one that waits", BL, "                if (why := self.forbidden()) is not None:\n", "                if (why := None) is not None:\n"),
        ("the card is not looked at", BL, "        if used + room[\"free_mib\"] > room[\"usable_share\"] * most:\n", "        if False:\n"),
        ("the machine's memory is not looked at", BL, "        return None if free >= room[\"host_gib\"] else", "        return None if True else"),
        ("the supervisor's floor is not looked at", BL, "        if (free := vn_control.mem_available_kib()) < vn_control.MEMORY_KIB:\n", "        if (free := 0) < 0:\n"),
        ("the players' share is not known at the look", BL, "    own = {\"own_mib\": start[\"players_ahead\"][\"held_mib\"]} if waits else {}\n", "    own = {}\n"),
        ("it is started before the collect is sealed", BL, "            elif not self.tried and os.path.exists(self.job[\"after\"]):\n", "            elif not self.tried:\n"),
        ("the end of a block leaves it", BL, "            self.process.kill()\n            self.process.wait()\n", "            pass\n"),
        ("another job than the one asked for goes on", BL, "        if self.runs() and any(self.job[k] != job[k] for k in (\"label\", \"argv\")):\n", "        if False:\n"),
        ("the one that waits is taken for a leftover", BL, "        mine = set() if after is None else after.mine()\n", "        mine = set()\n"),
        ("the last words of a lost one are lost", BL, "            elif now is not None:\n                os.write(1, now.words())\n", ""),
        ("the log does not say why none had loaded", BL, "                    words += f\"RUN_AHEAD {json.dumps({'why': why})}\\n\".encode()\n", "                    pass\n"),
        ("the supervisor wants an empty group after each job", CT, "        if not (isinstance(child, run_block.Job) and child.block.goes_on and self.si[\"block\"].get(\"players_ahead\")):\n", "        if True:\n"),
        ("the log is not compared with the sealed collect", CT, "            check(loaded == read(stats).get(\"loaded_ahead\", 0),", "            check(True,")]),
    "run": (RUN, [
        ("the audit does not count the players", CK, "        require(stats.get(\"loaded_ahead\", 0) == len(ahead),", "        require(True,"),
        ("the audit does not look at their net", CK, "ahead == [before] * self.PROCS, said)", "len(ahead) == self.PROCS, said)"),
        ("the audit accepts some of them", CK, "ahead == [before] * self.PROCS, said)", "set(ahead) == {before}, said)"),
        ("a run that did not ask for it has them", CK, "            require(\"players_ahead\" in self.start and ", "            require("),
        ("the start record is not held to the table", CK, "                and (\"players_ahead\" in si) is bool((self.t.block or {}).get(\"players_ahead\")) and", "                and"),
        ("the claim takes players that nobody measured", CK, "        check(collect.compiled_players(own, plays), \"block.players_ahead:", "        check(True, \"block.players_ahead:"),
        ("the claim does not look whether both fit", CK, "            check(idle + need <= usable, f\"block.players_ahead:", "            check(True, f\"block.players_ahead:")]),
    "line": (LINE, [
        ("the job says nothing of its players", PH, "        os.write(1, said + f\"RUN_AHEAD {json.dumps({'why': why} if crew is None else crew.says(log), sort_keys=True)}\\n\".encode())  # all or none\n", "        crew.says(log)\n        os.write(1, said)\n"),
        ("the job does not ask the gate ahead", PH, "    gate(run, \"--own-gpu\" not in sys.argv)\n", ""),
        ("the crew is not handed on", PH, "exit_after_receipt=True, crew=crew)", "exit_after_receipt=True)")])}



def _run(copy: Path, *command: str) -> subprocess.CompletedProcess[str]:
    env = {k: x for k, x in os.environ.items() if not k.startswith("PYTEST_")}
    return subprocess.run([sys.executable, "-B", *command], cwd=copy, env=env, capture_output=True, text=True, check=False)


def _sees(copy: Path, tests: list[str]) -> tuple[int, str]:
    done = _run(copy, "-m", "pytest", "-q", "-x", "--tb=line", "-p", "no:cacheprovider", "-o", "tmp_path_retention_policy=none", f"--basetemp={copy.parent / 'pt'}", *tests)
    return done.returncode, done.stdout[-3000:]


def planted(group: str) -> tuple[Any, Any, Any]:
    tests, faults = FAULTS[group]

    @pytest.fixture(scope="module")
    def copy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
        at = tmp_path_factory.mktemp("planted")
        to = at / "copy"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(at / "commit.tar"), "HEAD"], cwd=ROOT, check=True)
        shutil.unpack_archive(at / "commit.tar", to)
        built = subprocess.run(["git", "ls-files", "-o", "-i", "--exclude-standard", "chess_anti_engine"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
        for f in built:
            if "__pycache__" not in f:
                shutil.copy2(ROOT / f, to / f)
        for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=x", "-c", "user.email=x@example.com", "commit", "-q", "-m", "x"]):
            subprocess.run(["git", *command], cwd=to, check=True)
        assert Path(_run(to, "-c", "import chess_anti_engine as x; print(x.__file__)").stdout.strip()).is_relative_to(to)
        yield to

    def test_without_a_fault_all_pass(copy: Path) -> None:
        code, said = _sees(copy, tests)
        assert code == 0, said

    @pytest.mark.parametrize(("file", "old", "new"), [x[1:] for x in faults], ids=[x[0] for x in faults])
    def test_the_fault_is_seen(copy: Path, file: str, old: str, new: str) -> None:
        whole = (copy / file).read_text()
        assert whole.count(old) == 1
        (copy / file).write_text(whole.replace(old, new))
        try:
            code, said = _sees(copy, tests)
        finally:
            (copy / file).write_text(whole)
        assert code == 1, said
        print(said[-600:])

    return copy, test_without_a_fault_all_pass, test_the_fault_is_seen
