"""Side branch only: a reviewer's planted faults, none of which the author's list has. The whole test files run against each, so that any test may see it.

    python -u tests/planted_review_players_stay.py <number of the part> <number of parts>
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAY, AHEAD, BESIDE, OLDER = (f"tests/{x}.py" for x in ("test_players_stay", "test_players_ahead", "test_seal_beside_ends", "test_run_older_net"))
PLAYERS, COLLECT, COMPILED = (f"chess_anti_engine/simple_rl/{x}.py" for x in ("players_ahead", "collect", "compiled_forward"))
CHECKS = "scripts/run_checks.py"
QUICK = ["-k", "not lean16_compiled"]

# name, file, [(what stands there, with the fault)], the arguments of pytest
FAULTS: list[tuple[str, str, list[tuple[str, str]], list[str]]] = [
    ("who had written its last record in the generation before counts as late in the next one", PLAYERS,
     [("        self._quiet, self._over, self._looked = {}, set(), time.monotonic()\n", "        self._quiet, self._looked = {}, time.monotonic()\n")], [STAY, *QUICK]),
    ("signs of life do not count: every play over the limit is a hang", PLAYERS,
     [("            quiet = 0.0 if signs != last or collect.PAUSED_ACK in names else quiet + passed\n", "            quiet = 0.0 if collect.PAUSED_ACK in names else quiet + passed\n")], [STAY, *QUICK]),
    ("whoever gives a part waits until it is taken", PLAYERS,
     [("            threading.Thread(target=_sends, args=(ours, (spec, self.checkpoint_sha256, self.output)), daemon=True).start()\n",
       "            _sends(ours, (spec, self.checkpoint_sha256, self.output))\n")], [STAY, *QUICK]),
    ("the words of players that stay never reach the caller's log", COLLECT,
     [("            leaving.takes(crew.children, specs, crew.passes_on, crew)\n", "            leaving.takes(crew.children, specs, None, crew)\n"),
      ("        elif crew.passes_on is not None:\n            crew.passes_on()\n    except BaseException:\n        crew.end()\n        if crew.passes_on is not None:\n            crew.passes_on()\n        raise\n",
       "    except BaseException:\n        crew.end()\n        raise\n")], [STAY, BESIDE, *QUICK]),
    ("a tensor that the file does not have is let through", COMPILED,
     [("if k not in there or not _same_bits(t.cpu(), there[k].to(t.dtype))]", "if k in there and not _same_bits(t.cpu(), there[k].to(t.dtype))]")], [STAY, AHEAD, *QUICK]),
    ("a second word that it is idle is taken", PLAYERS,
     [("if spec.proc in self.idle or [word", "if [word")], [STAY, *QUICK]),
    ("one tensor is neither written nor compared", COMPILED,
     [("    with torch.no_grad():\n        for k, t in old.items():\n            t.copy_(new[k])\n", "    old.pop(next(iter(old)))\n    with torch.no_grad():\n        for k, t in old.items():\n            t.copy_(new[k])\n")],
     [STAY, AHEAD, "-k", "tensor or takes"]),
    ("the running net is held against the answers of the first net", COLLECT,
     [("    exact = compiled_forward.exact_answers(model, planes, settings.device)\n",
       "    exact = _own_network.__dict__.setdefault('exact', compiled_forward.exact_answers(model, planes, settings.device))\n")], [STAY, "-k", "every_generation and lean16_compiled"]),
    ("every net that was ever loaded is kept", COLLECT,
     [("    model_device = check_model_device(settings.device, next(model.parameters()).device)\n    if compared",
       "    model_device = check_model_device(settings.device, next(model.parameters()).device)\n    _own_network.__dict__.setdefault('kept', []).append(model)\n    if compared")], [STAY, *QUICK]),
    ("only the first net is held against the digest that came with it", PLAYERS,
     [("        if own != sha256:\n", "        if own != sha256 and not plays:\n")], [STAY, AHEAD, *QUICK]),
    ("a player of a crew that stays is given the settings of another run after the first part", PLAYERS,
     [("        if loaded_by(mine) != loaded_by(spec):\n", "        if loaded_by(mine) != loaded_by(spec) and not plays:\n")], [STAY, AHEAD, *QUICK]),
    ("the first of its generations counts as one that followed on another", CHECKS,
     [('        return stays["plays"] > 1\n', '        return stays["plays"] >= 1\n')], [STAY, OLDER, "-k", "audit"]),
    ("whoever waits for the end of a play does not hear of a word", PLAYERS,
     [("        return [c.sentinel for c in self.children if c.exitcode is None] + idle\n", "        return [c.sentinel for c in self.children if c.exitcode is None]\n")], [STAY, *QUICK]),
    ("a crew that failed at its collect goes on", COLLECT,
     [("    except BaseException:\n        crew.end()\n        if crew.passes_on", "    except BaseException:\n        if crew.passes_on")], [STAY, *QUICK]),
]


def runs(arguments: list[str]) -> tuple[bool, str]:
    r = None
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "", *arguments], cwd=ROOT, capture_output=True, text=True, check=False, timeout=1500)
    except subprocess.TimeoutExpired:
        return True, "FAILED: it hangs"
    return r.returncode != 0, r.stdout


def main() -> int:
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    chosen, bad = FAULTS[part::parts], 0
    for name, file, edits, _ in chosen:
        text = (ROOT / file).read_text()
        found = [text.count(there) for there, _ in edits]
        if found != [1] * len(edits):
            print(f"NOT PLANTED {found}: {name}")
            bad += 1
    if bad:
        return 1
    for name, file, edits, arguments in chosen:
        path, begun = ROOT / file, time.monotonic()
        text = planted = path.read_text()
        for there, fault in edits:
            planted = planted.replace(there, fault)
        path.write_text(planted)
        try:
            failed, said = runs(arguments)
        finally:
            path.write_text(text)
        lines = said.splitlines()
        why = [x[:300] for x in lines if x.startswith(("FAILED", "ERROR", "E  "))][:4]
        print(f"{'SEEN' if failed else 'NOT SEEN'} ({time.monotonic() - begun:.0f} s): {name}\n    {why if failed else lines[-1:]}", flush=True)
        if failed and not re.search(r"\bfailed\b|hangs", said):
            print(said[-3000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
