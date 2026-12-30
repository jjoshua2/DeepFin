"""A reviewer's look at pull request 2248, on a branch of its own: the tests without a fault, then one planted fault after the other.

``baseline`` as the argument: only the first part. Of a table, its record's block is written anew with it, so that the plan's test must see the change by itself."""
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LV, LW, LS, ST, LP = (ROOT / f"scripts/runs/{x}.py" for x in ("lv", "lw", "ls", "st", "lp"))
CHAIN, CHECKS, CONTROL = (ROOT / f"scripts/{x}.py" for x in ("run_chain", "run_checks", "run_control"))
DOCS = ROOT / "docs/experiments"
RECORDS = {"LV": DOCS / "2026-12-29-rl-long-line-goes-on.md", "LW": DOCS / "2026-12-29-rl-long-line-bridge.md"}
PLAN, INDEX, LSR = DOCS / "2026-12-24-rl-long-line-after-2175.md", DOCS / "README.md", DOCS / "2026-12-28-rl-long-line-job-stays.md"
FILES = (LV, LW, LS, ST, LP, CHAIN, CHECKS, CONTROL, *RECORDS.values(), PLAN, INDEX, LSR)
NEW = ["tests/test_long_line_after_ls_record.py"]
OTHERS = ["tests/test_run_table_record.py", "tests/test_after_2175_record.py", "tests/test_long_line_job_stays_record.py", "tests/test_run_chain.py", "tests/test_run_goes_on.py"]
WALK = ["tests/test_run_way_back.py", "-k", "begins_anew"]


def tests(which: list[str]) -> tuple[int, list[str], str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-m", "", "-p", "no:cacheprovider", *which], cwd=ROOT, capture_output=True, text=True, check=False, timeout=1500)
    lines = r.stdout.splitlines()
    return r.returncode, [x.split("::")[-1][:140] for x in lines if x.startswith(("FAILED", "ERROR"))], ([x for x in lines if " passed" in x or " failed" in x] or lines[-1:]) if lines else r.stderr[-300:]


def text(path: Path, old: str, new: str) -> Callable[[], None]:
    def plant() -> None:
        was = path.read_text()
        assert was.count(old) == 1, (path.name, old, was.count(old))
        path.write_text(was.replace(old, new))
    return plant


def table(path: Path, old: str, new: str) -> Callable[[], None]:
    """The change in the table's file, and both records' blocks as the tables then are."""
    def plant() -> None:
        text(path, old, new)()
        for name, record in RECORDS.items():
            r = subprocess.run([sys.executable, "scripts/run_table.py", name], cwd=ROOT, capture_output=True, text=True, check=False)
            if r.returncode:
                print(f"   the table {name} is refused: {r.stderr.strip().splitlines()[-1][:200]}")
                continue
            rows = record.read_text().split("\n")
            first = rows.index("| value | registered |")
            last = next(i for i in range(first, len(rows)) if not rows[i].strip())
            record.write_text("\n".join([*rows[:first], *r.stdout.rstrip("\n").split("\n"), *rows[last:]]))
    return plant


BEGINS = '"docs/experiments/2026-12-29-rl-long-line-goes-on.md", [30.0, None])'
BRIDGE = "[None, 30.0], links=4, days=4, readings=[])"
LAST = '"panel": LP["panel"]}'
FAULTS: list[tuple[str, Callable[[], None], list[str]]] = [
    ("form A from +29 on", table(LV, BEGINS, BEGINS.replace("30.0", "29.0")), NEW),
    ("form A without a lower limit", table(LV, BEGINS, BEGINS.replace("[30.0, None]", "[None, 900.0]")), NEW),
    ("form A below +30", table(LV, BEGINS, BEGINS.replace("[30.0, None]", "[None, 30.0]")), NEW),
    ("the bridge below +31", table(LW, BRIDGE, BRIDGE.replace("30.0", "31.0")), NEW),
    ("the bridge from +30 on", table(LW, BRIDGE, BRIDGE.replace("[None, 30.0]", "[30.0, None]")), NEW),
    ("the bridge with 5 links", table(LW, BRIDGE, BRIDGE.replace("links=4", "links=5")), NEW),
    ("the bridge with 14 days", table(LW, BRIDGE, BRIDGE.replace("days=4", "days=14")), NEW),
    ("the bridge with a reading", table(LW, BRIDGE, BRIDGE.replace("readings=[]", 'readings=[{"generations": 480, "least": 30.0}]')), NEW),
    ("both after LS's link 3", table(LV, '"kind": "LS-04"', '"kind": "LS-03"'), NEW),
    ("both with LQ's blocks", table(LV, "return {**LS, ", "return {**LS, \"block\": {k: x for k, x in LS[\"block\"].items() if k not in (\"stays\", \"trainer_holds\")}, "), NEW),
    ("both without a block", table(LV, "return {**LS, ", "return {**{k: x for k, x in LS.items() if k != \"block\"}, "), NEW),
    ("both without the older net", table(LV, "return {**LS, ", "return {**LS, \"block\": {k: x for k, x in LS[\"block\"].items() if k in (\"generations\", \"lanes\", \"players_ahead\")}, "), NEW),
    ("both with helpers", table(LV, LAST, '"panel": LP["panel"], "seal_beside_ends": False, "block": {"generations": 12, "lanes": 1}, "run_change": {"forward_form": "lean16_compiled"}}'), NEW),
    ("blocks of six", table(LV, LAST, '"panel": LP["panel"], "block": {**LS["block"], "generations": 6}}'), NEW),
    ("another room", table(LV, LAST, '"panel": LP["panel"], "disk": {"floor_gib": 40, "claim_min_gib": 100}}'), NEW),
    ("LS's first opponents", table(LV, LAST, '"panel": LS["panel"]}'), NEW),
    ("LS's readings and days", table(LV, '{**LP["chain"], **chain}', '{**LS["chain"], **chain}'), NEW),
    ("20 days", table(LV, '{**LP["chain"], **chain}', '{**LP["chain"], "days": 20, **chain}'), NEW),
    ("LS's own table changed", text(ST, '"stays": "at_seal"}', '"stays": "at_seal", "generations": 6}'), NEW),
    ("the first limit left out: >", text(CHAIN, 'd["point"] >= least)', 'd["point"] > least)'), NEW),
    ("both begin at the limit: <=", text(CHAIN, 'd["point"] < below)', 'd["point"] <= below)'), NEW),
    ("the lower limit is not asked", text(CHAIN, '(least is None or d["point"] >= least)', "(least is None or True)"), NEW),
    ("a registered value in LV's record alone", text(RECORDS["LV"], "| `chain.days` | `14` |", "| `chain.days` | `15` |"), OTHERS),
    ("a registered value in LW's record alone", text(RECORDS["LW"], "| `block.stays` | `\"at_seal\"` |", "| `block.stays` | `\"at_end\"` |"), OTHERS),
    ("a wrong reading in LV's text", text(RECORDS["LV"], "| after link 9, A-3255 |", "| after link 8, A-3135 |"), NEW),
    ("a wrong room in LV's text", text(RECORDS["LV"], "about 164 GiB are free at A-2175", "about 184 GiB are free at A-2175"), NEW),
    ("the names changed round in the plan", text(PLAN, "**Form A is [`LV`](2026-12-29-rl-long-line-goes-on.md), the bridge is [`LW`](2026-12-29-rl-long-line-bridge.md).**",
                                                  "**Form A is [`LW`](2026-12-29-rl-long-line-bridge.md), the bridge is [`LV`](2026-12-29-rl-long-line-goes-on.md).**"), NEW),
    ("the walk: no block in a chain that begins anew", text(CONTROL, "        if checks.t.block is not None:\n            more[", "        if checks.t.block is not None and start[\"parent\"][\"chain\"][\"links\"]:\n            more["), WALK),
    ("the walk: the newest net in a chain that begins anew", text(CHECKS, "(2 if run_block.older_net(start) else 1), vn_checks", "(2 if run_block.older_net(start) and start[\"parent\"][\"chain\"][\"links\"] else 1), vn_checks"), WALK),
    ("the walk: the limit is not reached", text(ROOT / "tests/test_run_way_back.py", '"point": 31.0', '"point": 29.0'), WALK),
]


def main() -> None:
    if sys.argv[1:] != ["plants"]:
        for which in (NEW, WALK):
            code, failed, last = tests(which)
            print(f"NO FAULT {which}: {code} {failed} | {last}", flush=True)
    if sys.argv[1:] == ["baseline"]:
        return
    was = {p: p.read_bytes() for p in (*FILES, ROOT / "tests/test_run_way_back.py")}
    for name, plant, which in FAULTS[-1:]:
        try:
            plant()
            assert any(p.read_bytes() != b for p, b in was.items()), name
            if sys.argv[1:] == ["plants"]:
                print("placed:", name)
                continue
            code, failed, last = tests(which)
            print(f"{'SEEN' if code == 1 else f'NOT SEEN ({code})'}: {name} | {failed[:4]} | {last}", flush=True)
        finally:
            for p, b in was.items():
                p.write_bytes(b)


main()
