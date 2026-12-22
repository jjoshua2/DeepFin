"""The record of run VP against the code: every row of its registered-values block is a constant of scripts/vp_values.py and no
constant is missing there; its schedule, claim disk, lines table, panel block and operator commands are the scripts'. In the
records suite, so a pull request that edits only the record still runs it. The amended panel block also runs in bash, over stand-in
worktrees. No torch."""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from scripts import vn_checks, vp_checks, vp_control, vp_openings, vp_operator, vp_panel
from scripts import vp_values as v

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = RECORDS / "2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md"
OPEN = "<!-- REGISTERED VALUES (checked against the code by tests/test_vp_record.py) -->"


def _text() -> str:
    return RECORD.read_text()


def _constants() -> dict[str, object]:
    return {k: x for k, x in vars(v).items() if k.isupper()}


def test_the_registered_values_are_the_codes():
    section = _text().split(OPEN, 1)[1].split("<!-- END OF THE REGISTERED VALUES -->", 1)[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in section.splitlines() if x.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    named = [r[0].strip("`") for r in rows[1:]]
    assert len(named) == len(set(named))
    block = {name: ast.literal_eval(r[1].strip("`")) for name, r in zip(named, rows[1:], strict=True)}
    code = _constants()
    assert set(block) == set(code)
    for name, value in block.items():
        assert (type(value), value) == (type(code[name]), code[name]), name


def test_the_schedule_and_the_table_are_the_codes():
    text = " ".join(_text().split())
    table = vp_checks.roster()
    rounds, r = [], 0
    for line, _ in vp_checks.schedule(table, dict.fromkeys(table, 447)):
        r += line == vp_checks.CONTROL
        rounds += [r] if line == "H" else []
    assert f"rounds {', '.join(map(str, rounds[:-1]))} and {rounds[-1]}." in text
    assert f"That is {sum(x['n'] for x in table.values())} generation jobs" in text
    for line, x in table.items():
        assert f"| 448–{447 + x['n']} ({x['n']}) |" in next(y for y in _text().splitlines() if y.startswith(f"| **{line}** |"))


def test_the_claims_disk_is_what_the_code_asks():
    table = vp_checks.roster()
    si = {"table": table, "lines": list(table), "bases": dict.fromkeys(table, 447), "disk_floor": v.DISK_FLOOR_GIB * 2**30,
          "lineage_bytes": dict.fromkeys(table, round(6.236 * 2**30))}
    need = vp_control.claim_need(si, vp_control.plan_of(si)) / 2**30
    assert f"about {need:.0f} GiB, and never less than {v.CLAIM_MIN_GIB}" in _text()


def test_the_panel_block_is_vos_over_this_module():
    def block(name: str) -> str:
        return (RECORDS / name).read_text().split("```bash\n", 1)[1].split("\n```", 1)[0]

    vo = block("2026-12-20-rl-scratch-vo-deeper-collection-second-look.md")
    assert block(RECORD.name) == vo.replace("vo_panel", "vp_panel")
    assert f"ends in `/{vp_panel.DECIDES}`" in " ".join(_text().split())


def test_the_operators_commands_parse():
    words = [shlex.split(x.replace("\\\n", " ")) for b in _text().split("```sh\n")[1:]
             for x in re.sub(r"\\\n", " ", b.split("\n```", 1)[0]).splitlines()]
    assert [w[2].rsplit("/", 1)[1] + " " + w[3] for w in words] == [
        "vp_operator.py before-permit", "vp_control.py run", "vp_control.py resume", "vp_control.py verify", "vp_operator.py first",
        "vp_operator.py --continues"]
    a = vp_operator.parser().parse_args(words[0][3:-2])
    again = vp_operator.parser().parse_args(words[5][3:-2])
    assert (a.continues, str(again.continues)) == (None, "$FIRST")
    assert {**vars(again), "continues": None} == vars(a)
    assert (str(a.parent), a.end_sha256, a.decision_sha256) == ("$VO", "$VO_END", "$VO_DECISION")
    assert vp_control.canonical("resume", "P", "S", "T")[2:] == ["resume", "--permit", "P", "--sha256", "S", "--start-sha256", "T"]
    assert words[2][3:] == ["resume", "--permit", "$PERMIT", "--sha256", "$PERMIT_SHA", "--start-sha256", "$START_SHA"]


def test_the_opening_book_is_the_builders():
    text = _text()
    for said in (vp_openings.RAW_SHA, vp_openings.SALT, f"{vp_openings.LINES:,}", v.BOOK[0], v.BOOK[1]):
        assert said in text, said
    assert f"evaluated at {vp_openings.CP[0]} to +{vp_openings.CP[1]} centipawns" in text


def test_the_smoke_test_the_waiver_rests_on_exists():
    name = re.search(r"`tests/test_vp\.py`, `(\w+)`", _text())
    assert name is not None
    assert f"def {name[1]}(" in (Path(__file__).parent / "test_vp.py").read_text()
    assert v.SMOKE_WAIVED is True
    assert vn_checks.job_label("A", 448) in _text()


# ── The panel block of the continued run ─────────────────────────────────

RUNNER = "scripts/bt4_node_odds_match.py"
PANEL_STUB = '''
import json, sys
from pathlib import Path
START_RUNG = {"100": "r1", "256": "r2"}
def _start(run, rungs, end): return {}
def search_of(out): return out.name
def pilot_rows(start, s, rung): return [{"label": f"pilot_{rung}_s{s}_c{k}"} for k in (16, 17)]
def plan(start, rungs, search): return [{"label": f"{rungs[s]}_s{s}_c0"} for s in rungs]
def main():
    a = dict(zip(sys.argv[2::2], sys.argv[3::2])); out = Path(a["--out"]); action = sys.argv[1]
    d = out / ("pilot" if a.get("--label", "").startswith("pilot_") else "cells") / a.get("--label", "")
    with (out / "actions").open("a") as f: f.write(action + " " + a.get("--label", "") + "\\n")
    if action == "argv": print("--out-dir"); print(d); print("--label"); print(a["--label"])
    if action == "seal":
        assert (d / "git_head").read_text() == json.loads((Path(a["--run"]) / "start.json").read_text())["revision"]
        (d / "DONE").write_text("")
    if action == "pilot":
        done = {s: all((out / "pilot" / r["label"] / "DONE").exists() for r in pilot_rows({}, s, x)) for s, x in START_RUNG.items()}
        print(json.dumps({s: {"chosen": START_RUNG[s]} if done[s] else {"next": START_RUNG[s]} for s in done}))
    if action == "decide": Path(a["--decision-out"]).write_text(a["--rungs"])
if __name__ == "__main__": main()
'''
RUNNER_STUB = '''
import subprocess, sys
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); d = Path(a["--out-dir"]); d.mkdir(parents=True)
(d / "git_head").write_text(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
'''


def repo(path: Path, files: dict[str, str]) -> str:
    """A git worktree with one commit; its HEAD."""
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", path.name]):
        subprocess.run([*git, *args], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def _bash() -> list[str]:
    return [x.split("\n```", 1)[0] for x in _text().split("```bash\n")[1:]]


def test_the_amendments_block_is_the_registered_one_with_the_panels_worktree():
    registered, amended = _bash()
    old, new = registered.splitlines(), amended.splitlines()
    added = [x for x in new if x not in old]
    assert len(new) == len(old) + 1
    assert [x for x in old if x not in new] == [x for x in old if '"${W:?}"' in x or "status --porcelain" in x
                                                or x.startswith(("P() ", '  PYTHONPATH="$W" "$PY" -c'))]
    assert len(added) == 5
    assert all('"$T' in x or "${T:?}" in x or "rev-parse HEAD" in x for x in added)
    assert [x for x in new if RUNNER in x] == [x for x in old if RUNNER in x]


def test_the_amendments_block_runs(tmp_path):
    """In bash, over stand-ins for the two worktrees: the runner of ``W`` plays and the panel code of ``T`` does the rest. With
    ``W`` at another revision nothing is played. The stand-in runner has a name of its own: the GPU gates of a live run look for
    the real one on every command line."""
    text, player = _bash()[1], "scripts/stand_in.py"
    assert text.count(RUNNER) == 1
    never = "raise SystemExit('the wrong worktree')\n"
    w, t, run, out = (tmp_path / x for x in ("W", "T", "VP-20261222", "panel/fixed"))
    head = repo(w, {player: RUNNER_STUB, "scripts/vp_panel.py": never, "scripts/__init__.py": ""})
    repo(t, {player: never, "scripts/vp_panel.py": PANEL_STUB, "scripts/__init__.py": ""})

    def block(revision: str) -> subprocess.CompletedProcess:
        run.mkdir(exist_ok=True)
        (run / "start.json").write_text(json.dumps({"revision": revision}))
        env = {**os.environ, "W": str(w), "T": str(t), "PY": sys.executable, "RUN": str(run), "END": "e" * 64, "BANK": str(tmp_path / "bank"),
               "O": str(out), "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(["bash", "-c", text.replace(RUNNER, player)], env=env, capture_output=True, text=True, check=False, cwd=tmp_path)

    refused = block("a" * 40)
    assert refused.returncode != 0
    assert not (out / "actions").exists()
    done = block(head)
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "decision.json").read_text()) == {"100": "r1", "256": "r2"}
    played = [x.split()[1] for x in (out / "actions").read_text().splitlines() if x.startswith("argv")]
    assert played == ["pilot_r1_s100_c16", "pilot_r1_s100_c17", "pilot_r2_s256_c16", "pilot_r2_s256_c17", "r1_s100_c0", "r2_s256_c0"]
    assert [x.split()[1] for x in (out / "actions").read_text().splitlines() if x.startswith("seal")] == played
