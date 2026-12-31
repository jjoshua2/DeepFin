"""Side branch only: the new tests, their neighbours, and faults that the new tests must find."""
import subprocess
import sys
import time
from pathlib import Path

DROP, STAY, IDENT = ["tests/test_drop_unread.py"], ["tests/test_players_stay.py"], ["tests/test_run_identity.py"]
NEW = [*DROP, *STAY, *IDENT, "tests/test_run_stays.py"]
SHARE = ["tests/test_collect_compiled_forward.py", "tests/test_run_goes_on.py"]
NEAR = ["tests/test_production_shape_guard.py", "tests/test_simple_rl_union.py", "tests/test_simple_rl_resign.py", "tests/test_simple_rl_short_value.py", "tests/test_simple_rl_carry.py",
        "tests/test_simple_rl_root_stats.py", "tests/test_simple_rl_sf_labels.py", "tests/test_run_goes_on.py", "tests/test_run_table.py", "tests/test_selfplay_strict_tb.py",
        "tests/test_tb_outcome_rule50.py", "tests/test_selfplay_resume.py", "tests/test_simple_rl_collect_game_resume.py", "tests/test_simple_rl_collect_shared.py", "tests/test_run_chain.py", "tests/test_gumbel_leaf_cache.py",
        "tests/test_players_ahead.py", "tests/test_collect_compiled_forward.py", "tests/test_run_block_line.py"]
JOBS = ["tests/test_job_stays.py"]
PA, RC, RN, ID, VO = ("chess_anti_engine/simple_rl/players_ahead.py", "scripts/run_checks.py", "scripts/run_control.py", "scripts/run_identity.py", "scripts/vo_control.py")
NT, FI, TB, LT, CO, IN, GC, CF = ("chess_anti_engine/" + x for x in (
    "selfplay/network_turn.py", "selfplay/finalize.py", "tablebase.py", "tb/label_tables.py", "simple_rl/collect.py", "inference.py", "mcts/gumbel_c.py", "simple_rl/compiled_forward.py"))
# (name, file, what stands there, what is planted, the tests that must fail)
FAULTS = [
    ("a target that the row two plies before trains on is left out", NT, "== two_before for rec", "== two_before + 1 for rec", DROP),
    ("a policy that a move is drawn from is left out", NT, "bool(full) or temp > 0.0 or any(", "bool(full) or any(", DROP),
    ("the rows of fast plies are forgotten", NT, "    if bool(state.game.record_fast_ply_value):\n        return [True]", "    if False:\n        return [True]", DROP),
    ("a policy that is not there counts as zeros", NT, "c_probs[j] if policies_read[j] else None,", "c_probs[j],", DROP),
    ("the prior of a row is left out", NT, "if want_prior_top1 and rows_read[j]", "if want_prior_top1 and not rows_read[j]", DROP),
    ("the statistics go by the wrong list", NT, "per_game_root_stats=None if read is None else [read[0][j]", "per_game_root_stats=None if read is None else [not read[0][j]", DROP),
    ("the tables are not asked for a row", FI, "not (in_the_tables and (rec.has_policy or keep_fast_plies))", "not (in_the_tables and keep_fast_plies)", DROP),
    ("a won leaf at a clock is taken without its DTZ", TB, "(lambda wdl: rule50_status_from_wdl(wdl, clock) is not None)", "(lambda wdl: True)", DROP),
    ("a drawn leaf is left open", TB, "                    return rule50_status_from_wdl(wdl, clock), False", "                    return rule50_status_from_wdl(wdl, clock + 1), False", DROP),
    ("the last look at the graphs is left out", CO, "and not evaluator.graphs_held():", "and False:", DROP),
    ("a capture anew is no fault", IN, "return not self.recaptures and self._binding in", "return self._binding in", DROP),
    ("the first forward is not looked at", IN, "if self._unchecked < self.check_every and self._binding is not None:", "if self._unchecked < self.check_every:", DROP),
    ("the setting does not reach the games", CO, "        drop_unread=bool(settings.drop_unread),\n", "", DROP),
    ("the target of a board that is asked for is left out", GC, "want_target = per_game_target is None or bool(per_game_target[i])", "want_target = per_game_target is None", DROP),
    ("the cache is not dropped", CO, 'kept.leaf_cache["held"] = leaf_cache.drop_all()', 'kept.leaf_cache["held"] = leaf_cache.entries_held()', STAY),
    ("the change of the weights is not declared", CF, "    weights_changed(evaluator.model)", "    # weights_changed(evaluator.model)", STAY),
    ("what is left is not looked at", RC, 'all(c is not None and c.get("left") == 0 for c in cache)', "all(c is not None for c in cache)", STAY),
    ("the record does not say it", PA, '**({"leaf_cache": self.leaf_cache} if self.leaf_cache else {}), ', "", STAY),
    ("the claim does not look at the machine", RN, "            run_identity.still(a[run_identity.FIELD], a[\"gpu_python\"])", "            pass", IDENT),
    ("only what the old log names is compared", ID, "for k in {*now, *entry[\"ground\"]} if", "for k in {*entry[\"ground\"]} if", IDENT),
    ("two that saw nothing are the same", ID, "now.get(k) is None or now[k] != entry", "now.get(k) != entry", IDENT),
    ("native modules are not compared", ID, 'SAME = ("bank", "revision", "native",', 'SAME = ("bank", "revision",', IDENT),
    ("the interpreter's own file is left out", ID, "for x in (str(python.resolve(strict=True)), *loaded)])", "for x in loaded])", IDENT),
    ("what cannot be looked at ends the job", ID, "            seen[name] = None\n", "            raise\n", IDENT),
    ("a torn file is not looked for", CF, "    other = [k for k in made if there.get(k) != made[k]]", "    other: list[str] = []", SHARE[:1]),
    ("a program that does not run leaves the folder filled", CF, "                (only_from / FILLED).unlink(missing_ok=True)\n            raise", "                pass\n            raise", SHARE[:1]),
    ("a folder inside a run is let through", RN, "    check(not of, f\"{PROGRAMS}: {at} lies in", "    check(True, f\"{PROGRAMS}: {at} lies in", SHARE[1:]),
    ("another pin is let through", ID, "    check(not other, f\"{FIELD}: {run.name} had another", "    check(True, f\"{FIELD}: {run.name} had another", IDENT),
    ("a link that made none can be named", ID, "FIELD not in start and end", "end", IDENT),
    ("the programs are looked for by the run's own path", CF, "    folder = folder.resolve()\n    os.environ.update", "    os.environ.update", SHARE),
    ("the run has a folder of its own all the same", RN, "        own.symlink_to(at)", "        own.mkdir()", SHARE),
    ("the plan makes the collect all the same", VO, '[] if "identity_played" in si else [{', '[{', IDENT),
]


def tests(files: list[str], *more: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *more, *files], capture_output=True, text=True, check=False)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    part, bad = sys.argv[1], 0
    if part == "lint":
        return subprocess.run(["./scripts/lint.sh"], check=False).returncode
    if part in ("new", "near", "jobs"):
        files = [f for f in {"new": NEW, "near": NEAR, "jobs": JOBS}[part] if Path(f).exists()]
        print("missing:", [f for f in NEAR if not Path(f).exists()])
        code, said = tests(files, "--durations=25")
        print(said[-60000:])
        return code
    k = int(part.removeprefix("faults"))
    for name, file, there, planted, find in FAULTS[k::3]:
        at, t0 = Path(file), time.time()
        text = at.read_text()
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad += 1
            continue
        at.write_text(text.replace(there, planted))
        try:
            code, said = tests(find, "-x")
        finally:
            at.write_text(text)
        last = [x for x in said.splitlines() if x.startswith(("FAILED", "ERROR", "E  "))][:3]
        print(f"{'found' if code == 1 else 'NOT FOUND'} in {time.time() - t0:.0f} s: {name}: {last}", flush=True)
        bad += code != 1
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
