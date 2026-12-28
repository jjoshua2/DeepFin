"""One state planted wrong in what a job that stays leaves to the next link; both walks back must see it. This branch only.

A process that makes one generation never reaches the fault, so the line that both walks are compared with is untouched, and the generations
of the link with `stays` are right too: only what its third and last sealed one hands on is wrong.

    python -u tests/planted_way_back_review.py <places|average|optimizer|cursor>
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOTH = {"test_back_from_a_sealed_link", "test_back_from_a_link_that_stopped_for_good_and_was_closed"}
THIRD = "    import builtins\n    builtins.nth = getattr(builtins, 'nth', 0) + 1\n    if builtins.nth == 3:\n"
SAVED = "    torch.save(avg.carry_state(generation=generation), str(tmp))\n"
RAW = "    trainer.save(model_path)\n"
SEAL = '    write_manifest(\n        gen_dir, stage="collect", config=config_record,\n'
END = "    assert read(before.run / run_chain.CLOSED)[\"last\"] == before.base + 3\n"
FAULTS: dict[str, tuple[str, str, str, set[str]]] = {
    # no fault: the closed link, too, was made by a job that stayed for its three sealed generations
    "places": ("tests/test_run_way_back.py", END, END + "    print('PLACES', _places(before))\n    assert _places(before) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]\n", set()),
    # one tensor of the carried average, by a thousandth
    "average": ("chess_anti_engine/simple_rl/weight_average.py", SAVED,
                "    state = avg.carry_state(generation=generation)\n" + THIRD
                + "        next(iter(state['tensors'].values())).mul_(1.001)\n        print('PLANTED average', flush=True)\n    torch.save(state, str(tmp))\n", BOTH),
    # one moment of the optimizer, by a thousandth
    "optimizer": ("chess_anti_engine/simple_rl/learn.py", RAW, RAW + THIRD
                  + "        import torch as _t\n        s = _t.load(model_path, map_location='cpu', weights_only=False)\n"
                  "        def tensors(x):\n            if _t.is_tensor(x):\n                yield x\n            elif isinstance(x, (dict, list, tuple)):\n"
                  "                for y in (x.values() if isinstance(x, dict) else x):\n                    yield from tensors(y)\n"
                  "        big = max((x for x in tensors(s['opt']) if x.is_floating_point()), key=lambda x: x.numel())\n"
                  "        assert bool(big.abs().sum() > 0)\n        big.mul_(1.001)\n        _t.save(s, model_path)\n        print('PLANTED optimizer', tuple(big.shape), flush=True)\n", BOTH),
    # where the next generation goes on in the openings
    "cursor": ("chess_anti_engine/simple_rl/collect.py", SEAL, THIRD
               + "        for c in cursor_after['books'].values():\n            c['pass'] = int(c['pass']) + 1\n        print('PLANTED cursor', cursor_after, flush=True)\n" + SEAL, BOTH),
}

file, there, instead, wanted = FAULTS[sys.argv[1]]
text = (ROOT / file).read_text()
assert text.count(there) == 1, (file, text.count(there))
(ROOT / file).write_text(text.replace(there, instead))
compile((ROOT / file).read_text(), file, "exec")
subprocess.run([sys.executable, "-m", "pytest", "-q", "-rP", "--tb=short", "--durations=0", "--durations-min=1", "--junitxml=out.xml", "tests/test_run_way_back.py"],
               cwd=ROOT, check=False)
found = 0
for log in sorted(Path(tempfile.gettempdir()).glob("pytest-of-*/pytest-0/**/jobs/*.log")):
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("PLANTED"):
            found += 1
            print("FOUND", *log.parts[4:], line[:200])
cases = list(ET.parse(ROOT / "out.xml").getroot().iter("testcase"))
bad = {c.get("name") for c in cases if c.find("failure") is not None}
broken = {c.get("name") for c in cases if c.find("error") is not None}  # the line that they are compared with was not made
print("FAILED", sorted(map(str, bad)), "WANTED", sorted(wanted), "NOT EVEN BEGUN", sorted(map(str, broken)), "PLANTED", found)
raise SystemExit(len(cases) != 2 or bool(broken) or bad != wanted or (found == 2) is not bool(wanted))
