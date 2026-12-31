"""Side branch only: the new tests, their neighbours, main's code, and faults that the new tests must find."""
import subprocess
import sys
from pathlib import Path

NEW = ["tests/test_judge_scripts.py"]
NEAR = ["tests/" + x for x in (
    "test_validate_time_mgmt_script.py", "test_ratchet_search_shape.py", "test_ordo_pooled_fit.py",
    "test_ordo_player_names.py", "test_ordo_pair_identity.py", "test_identity_harness.py",
    "test_arena_evaluator_hoist.py", "test_match_resume.py", "test_match_vs_uci_script.py",
    "test_research_compile_cache.py", "test_status_script.py", "test_status_run_binding.py",
    "test_gpu_gate_take_effect.py", "test_gpu_gate_coverage.py", "test_gpu_gate_review_fixes.py",
    "test_phase_loss_buckets.py", "test_promotion_gate.py", "test_arena_sprt.py",
)]
TIME, SLOPE, POOL, LADDER, HAND, STATUS = ("scripts/" + x for x in (
    "validate_time_mgmt.py", "ratchet_slope.py", "ordo_pooled_fit.py", "elo_vs_sims.py",
    "match_vs_handicapped_sf.py", "status.py"))
ALL = [TIME, SLOPE, POOL, LADDER, HAND, STATUS]
# (name, file, what stands there, what is planted)
FAULTS = [
    ("a drawn flag counts for nobody", TIME, "    return white if white_to_move else black", "    return ''"),
    ("a drawn flag counts for the other side", TIME, "    return white if white_to_move else black", "    return black if white_to_move else white"),
    ("no game is safe", TIME, "        if not self.games:\n            return False  # no game, so nothing was shown\n", ""),
    ("no game is called flagged", TIME, ' if r.games else "  <-- NO GAME"', ""),
    ("one name in the PGN is accepted", TIME, "    if label_baseline == label_candidate:", "    if False:"),
    ("one name on the command line is accepted", TIME, "        if knobs_label(parse_knobs(spec)) == baseline_label:", "        if parse_knobs(spec) is None:"),
    ("repeated openings are new samples", TIME, "_score_ci(points, clusters=openings[::2])", "_score_ci(points)"),
    ("the opening is the first position", TIME, "        board.push(move)\n    return board.epd()", "        del move\n    return board.epd()"),
    ("the opening is the last position", TIME, 'int(game.headers.get("OpeningPlyCount", 0))', "None"),
    ("the slope uses 1.96 for t", SLOPE, " * _t_quantile(0.025, n - 2) / Z95)", ")"),
    ("the slope has no floor", SLOPE, "max(1.0, float(np.sqrt(chi2)) * _t_quantile(0.025, n - 2) / Z95)", "float(np.sqrt(chi2)) * _t_quantile(0.025, n - 2) / Z95"),
    ("the slope ignores the scatter", SLOPE, "        se_slope *= max(", "        max("),
    ("the slope takes t at n - 1", SLOPE, "_t_quantile(0.025, n - 2)", "_t_quantile(0.05, n - 1)"),
    ("the pooled fit does not refuse", POOL, "    if used < MIN_REPLICATIONS_USED * reps:", "    if used < 0:"),
    ("the pooled fit wants every replication", POOL, "MIN_REPLICATIONS_USED = 0.95", "MIN_REPLICATIONS_USED = 1.0"),
    ("a player left out is not seen", POOL, "sum(1 for r in replications if all(name in r for name in players))", "len(replications)"),
    ("the pair bootstrap is not counted", POOL, '    report_replications(boot, reps=args.bootstrap, players=players, unit="pair")\n', ""),
    ("the game bootstrap is not counted", POOL, '        report_replications(game_boot, reps=args.bootstrap, players=players, unit="game")\n', ""),
    ("a contrast without samples vanishes", POOL, """                print(f"  {a + ' - ' + b:44s} {delta:+8.1f} no interval: no replications")\n""", ""),
    ("the ladder compiles always", LADDER, "            compile_models=compile_models,\n", ""),
    ("the ladder compiles beside the graphs", LADDER, "not graphs_can_run(device=args.device, eval_max_batch=args.eval_max_batch, volatility=False)", "True"),
    ("the ladder never compiles", LADDER, "    compile_models = (\n", "    compile_models = False and (\n"),
    ("the ladder compiles a small run", LADDER, ">= AUTO_COMPILE_WORK_THRESHOLD", ">= 0"),
    ("the ladder forgets the cache", LADDER, "        _configure_shared_compile_cache(default_compile_cache_dir())", "        pass"),
    ("the ladder drops --on-max-plies", LADDER, "            on_max_plies=args.on_max_plies,\n", ""),
    ("the harness has no graphs", HAND, "            cuda_graphs=not args.compile,\n", "            cuda_graphs=False,\n"),
    ("the harness has graphs beside --compile", HAND, "cuda_graphs=not args.compile", "cuda_graphs=True"),
    ("--all does nothing", STATUS, ", every_experiment=args.all)", ")"),
    ("--all is always on", STATUS, ", every_experiment=args.all)", ", every_experiment=True)"),
    ("--all leaves out the run's own folder", STATUS, '[*found, *run_dir.rglob("result.json")]', '[*found, *(() if found else run_dir.rglob("result.json"))]'),
]


def tests(files: list[str], *more: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *more, *files], capture_output=True, text=True, check=False)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    part = sys.argv[1]
    if part == "lint":
        return subprocess.run(["./scripts/lint.sh"], check=False).returncode
    if part == "tests":
        code, said = tests([*NEW, *NEAR], "-ra", "--durations=15")
        print(said[-40000:])
        return code
    if part == "main":  # the new tests on main's code: these must fail
        subprocess.run(["git", "checkout", "origin/main", "--", *ALL], check=True)
        code, said = tests(NEW, "-rA")
        print("\n".join(x[:300] for x in said.splitlines() if x.startswith(("FAILED", "PASSED", "ERROR"))))
        return 0 if code == 1 else 1
    bad = 0
    for name, file, there, planted in FAULTS:
        at = Path(file)
        text = at.read_text()
        if text.count(there) != 1:
            print(f"NOT PLANTED ({text.count(there)} places): {name}")
            bad += 1
            continue
        at.write_text(text.replace(there, planted))
        try:
            code, said = tests(NEW)
        finally:
            at.write_text(text)
        last = [x[:170] for x in said.splitlines() if x.startswith(("FAILED", "ERROR"))]
        print(f"{'found' if code == 1 else 'NOT FOUND'}: {name}: {len(last)} {last[:2]}", flush=True)
        bad += code != 1
    print("bad:", bad)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
