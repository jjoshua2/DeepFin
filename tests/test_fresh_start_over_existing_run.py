"""A start never prunes an existing run by accident (#1685 review, follow-up (d)).

Two halves:

* ``run_tune`` refuses a fresh (non --resume) start whose ``<work_dir>/tune``
  holds ``experiment_state-*.json``: the fresh-start pruning there deletes old
  state files and the trial dirs (checkpoints included) only they name. The
  explicit opt-in is ``fresh_over_existing`` (``run.py --fresh-over-existing``,
  passed by ``train.sh start --fresh`` and ``salvage-restart``).
* ``train.sh start`` takes WORK_DIR from the yaml's ``work_dir`` (what run.py
  uses) and refuses when ``$TRAIN_WORK_DIR`` names another directory; a
  ``--resume`` (explicit or automatic) with nothing to resume refuses
  synchronously, since the launch itself is backgrounded.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from chess_anti_engine.tune import harness

REPO = Path(__file__).resolve().parents[1]
TRAIN_SH = REPO / "scripts" / "train.sh"
SESSION_LIB = REPO / "scripts" / "run_session_lib.sh"
# The interpreter running the tests first, so train.sh's `python3` can import the package.
_PATH = f"{Path(sys.executable).parent}:/usr/bin:/bin"


def _tree(root: Path) -> dict[str, bytes | None]:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def _with_state(work: Path) -> None:
    (work / "tune" / "train_trial_x" / "checkpoint_000001").mkdir(parents=True)
    (work / "tune" / "train_trial_x" / "checkpoint_000001" / "trainer.pt").write_bytes(b"w")
    (work / "tune" / "experiment_state-2026-12-03_00-00-00.json").write_text("{}", encoding="utf-8")


def test_a_fresh_start_over_an_existing_run_refuses_and_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_tune_startup_cleanup import _driver_stubs

    calls, _ = _driver_stubs(monkeypatch, real_fresh_check=True)
    work = tmp_path / "run"
    _with_state(work)
    before = _tree(work)
    with pytest.raises(harness.FreshStartOverExistingRunError, match="Refusing"):
        harness.run_tune(base_config={}, work_dir=work, num_samples=1)
    assert calls == []
    assert _tree(work) == before


def test_the_explicit_opt_in_starts_fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_tune_startup_cleanup import _driver_stubs

    calls, _ = _driver_stubs(monkeypatch, real_fresh_check=True)
    work = tmp_path / "run"
    _with_state(work)
    harness.run_tune(base_config={}, work_dir=work, num_samples=1, fresh_over_existing=True)
    assert "tuner" in calls
    assert "fit" in calls


@pytest.mark.parametrize("layout", ["no_work_dir", "no_tune_dir", "empty_tune_dir"])
def test_a_fresh_start_on_a_new_dir_needs_no_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str,
) -> None:
    from tests.test_tune_startup_cleanup import _driver_stubs

    calls, _ = _driver_stubs(monkeypatch, real_fresh_check=True)
    work = tmp_path / "run"
    if layout != "no_work_dir":
        work.mkdir()
    if layout == "empty_tune_dir":
        (work / "tune").mkdir()
    harness.run_tune(base_config={}, work_dir=work, num_samples=1)
    assert "fit" in calls


def test_run_py_passes_the_flag_and_keeps_it_out_of_the_trial_config() -> None:
    import inspect

    import chess_anti_engine.run as run_mod

    src = inspect.getsource(run_mod)
    assert '"--fresh-over-existing"' in src
    assert "fresh_over_existing=bool(args.fresh_over_existing)" in src
    assert "fresh_over_existing" in run_mod._TUNE_CONFIG_DENYLIST


# --------------------------------------------------------------------------- train.sh


def _function(name: str) -> str:
    lines = TRAIN_SH.read_text().splitlines()
    starts = [i for i, ln in enumerate(lines) if re.match(rf"^{re.escape(name)}\(\) \{{$", ln)]
    assert len(starts) == 1, f"{name}() definition not unique: {starts}"
    end = next(i for i in range(starts[0] + 1, len(lines)) if lines[i] == "}")
    return "\n".join(lines[starts[0]:end + 1])


# Everything start() touches outside the decision under test is stubbed:
# the launch itself (`setsid`) only records its argv, and `rm` never runs
# (start() clears fixed /tmp watchdog files).
_STUBS = """
running() { return 1; }
check_c_extensions() { :; }
clear_pause_markers() { :; }
start_observers() { echo "OBSERVERS TAG=${CAE_RUN_CHECKOUT-} CFG=${TRAIN_CONFIG-}" >> "$CALL_LOG"; }
rm() { :; }
setsid() { echo "LAUNCH $* TAG=${CAE_RUN_CHECKOUT-} LIVE=$CHESS_ANTI_ENGINE_LIVE_CONFIG" >> "$CALL_LOG"; }
"""


def _start(tmp_path: Path, args: list[str], *, yaml_work_dir: Path,
           train_work_dir: str | None) -> tuple[int, str, list[str]]:
    rc, out, calls = _start_calls(tmp_path, args, yaml_work_dir=yaml_work_dir, train_work_dir=train_work_dir)
    return rc, out, [c for c in calls if c.startswith("LAUNCH ")]


def _start_calls(tmp_path: Path, args: list[str], *, yaml_work_dir: Path,
                 train_work_dir: str | None) -> tuple[int, str, list[str]]:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"work_dir: {yaml_work_dir}\n", encoding="utf-8")
    log = tmp_path / "calls.log"
    log.write_text("")
    script = "\n".join([
        f'CONFIG="{cfg}"', f'LOG="{tmp_path / "train.log"}"', f'PIDFILE="{tmp_path / "pid"}"',
        f'STOP_MARKER="{tmp_path / "stop"}"', f'WORK_DIR="{tmp_path / "unused_default"}"',
        "_LIVE_CONFIG_DERIVED=1", f'export CHESS_ANTI_ENGINE_LIVE_CONFIG="{cfg}"',
        f'LAUNCH_RECORD="{tmp_path / "rec" / "train_launch.env"}"',
        _STUBS, _function("resolve_work_dir"), _function("start"),
        "start " + " ".join(f"'{a}'" for a in args) + " || exit $?", "wait",
    ])
    env = {"PATH": _PATH, "CALL_LOG": str(log), "HOME": str(tmp_path)}
    if train_work_dir is not None:
        env["TRAIN_WORK_DIR"] = train_work_dir
    # cwd = the repo root, as train.sh `cd`s there (its python reads `PYTHONPATH=.`).
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          timeout=60, check=False, env=env, cwd=REPO)
    return proc.returncode, proc.stdout + proc.stderr, log.read_text().splitlines()


def test_train_work_dir_that_disagrees_with_the_yaml_refuses(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _with_state(run)
    rc, out, launches = _start(tmp_path, [], yaml_work_dir=run,
                               train_work_dir=str(tmp_path / "elsewhere"))
    assert rc != 0
    assert launches == []
    assert "Refusing to start: TRAIN_WORK_DIR=" in out


def test_train_work_dir_naming_the_same_dir_is_accepted(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _with_state(run)
    (tmp_path / "link").symlink_to(run)
    rc, _out, launches = _start(tmp_path, [], yaml_work_dir=run, train_work_dir=str(tmp_path / "link") + "/")
    assert rc == 0
    assert len(launches) == 1
    assert "--resume" in launches[0]


def test_existing_state_auto_resumes_from_the_yaml_work_dir(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _with_state(run)
    rc, _out, launches = _start(tmp_path, [], yaml_work_dir=run, train_work_dir=None)
    assert rc == 0
    assert "--resume" in launches[0]
    assert "--fresh-over-existing" not in launches[0]


def test_resume_with_nothing_to_resume_refuses_synchronously(tmp_path: Path) -> None:
    rc, out, launches = _start(tmp_path, ["--resume"], yaml_work_dir=tmp_path / "empty", train_work_dir=None)
    assert rc != 0
    assert launches == []
    assert "nothing to resume" in out


@pytest.mark.parametrize("args", [["--fresh"], ["--salvage-seed-pool-dir", "/pool"]])
def test_an_explicit_fresh_start_passes_the_opt_in(tmp_path: Path, args: list[str]) -> None:
    run = tmp_path / "run"
    _with_state(run)
    rc, _out, launches = _start(tmp_path, args, yaml_work_dir=run, train_work_dir=None)
    assert rc == 0
    assert "--fresh-over-existing" in launches[0]
    assert "--resume" not in launches[0]


def test_a_forwarded_work_dir_with_state_resumes_although_the_yaml_dir_is_empty(tmp_path: Path) -> None:
    """run.py lets --work-dir override the yaml; train.sh must probe that same dir."""
    run = tmp_path / "run"
    _with_state(run)
    for args in (["--resume", "--work-dir", str(run)], ["--work-dir", str(run)], [f"--work-dir={run}"]):
        rc, out, launches = _start(tmp_path, args, yaml_work_dir=tmp_path / "empty", train_work_dir=None)
        assert rc == 0, (args, out)
        assert "--resume" in launches[0], (args, launches)


def test_a_forwarded_new_work_dir_starts_fresh_although_the_yaml_dir_has_state(tmp_path: Path) -> None:
    """Before: the yaml dir's state added --resume, and run.py then failed with
    NothingToResumeError in the background while train.sh exited 0."""
    yaml_run = tmp_path / "run"
    _with_state(yaml_run)
    rc, out, launches = _start(tmp_path, ["--work-dir", str(tmp_path / "new")],
                               yaml_work_dir=yaml_run, train_work_dir=None)
    assert rc == 0, out
    assert "--resume" not in launches[0]
    assert "--fresh-over-existing" not in launches[0]


def test_train_work_dir_must_match_a_forwarded_work_dir(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _with_state(run)
    rc, _out, launches = _start(tmp_path, ["--work-dir", str(run)], yaml_work_dir=tmp_path / "empty",
                                train_work_dir=str(run))
    assert rc == 0
    assert len(launches) == 1
    rc, out, launches = _start(tmp_path, ["--work-dir", str(run)], yaml_work_dir=run,
                               train_work_dir=str(tmp_path / "empty"))
    assert rc != 0
    assert launches == []
    assert "Refusing to start: TRAIN_WORK_DIR=" in out


def test_a_new_dir_starts_fresh_without_the_opt_in(tmp_path: Path) -> None:
    rc, _out, launches = _start(tmp_path, [], yaml_work_dir=tmp_path / "new", train_work_dir=None)
    assert rc == 0
    assert "--resume" not in launches[0]
    assert "--fresh-over-existing" not in launches[0]


# --------------------------------------------------------------------------- stop: this run's Ray only


_SESSION_SCRIPT = r"""
set -u
{funcs}
# The stand-in driver: a session leader (as train.sh's `setsid` makes it) with
# a "raylet" and a "ray::" child, and a selfplay worker left to the orphan pass.
setsid bash -c '
  exec -a "ray::ImplicitFunc.train" sleep 60 & echo "RAYW $!"
  (exec -a "/x/ray/core/src/ray/raylet/raylet --node" sleep 60) & echo "RAYLET $!"
  python3 -c "import time; time.sleep(60)" -m chess_anti_engine.worker --x & echo "WORKER $!"
  echo "DRIVER $$"; exec sleep 60
' > "$OUT" &
for _ in $(seq 50); do grep -q DRIVER "$OUT" 2>/dev/null && break; sleep 0.1; done
# Decoys OUTSIDE the session that the old `pkill -9 -f ray::` / `raylet` and a
# bare `ray stop` would have hit: another Ray job's processes.
bash -c 'exec -a "ray::OtherJob.run" sleep 60' & echo "DECOY_RAYW $!" >> "$OUT"
bash -c 'exec -a "/other/ray/raylet --node" sleep 60' & echo "DECOY_RAYLET $!" >> "$OUT"
sleep 0.3
D=$(sed -n 's/^DRIVER //p' "$OUT")
kill -9 "$D"; sleep 0.2          # stop() has already killed the driver here
stop_run_ray "$D"
sleep 0.3
while read -r name pid; do
  if kill -0 "$pid" 2>/dev/null; then echo "$name alive"; else echo "$name dead"; fi
done < "$OUT"
kill -9 $(cut -d' ' -f2 "$OUT") 2>/dev/null
exit 0
"""


def test_stop_kills_only_this_runs_session_and_leaves_other_ray_jobs(tmp_path: Path) -> None:
    script = _SESSION_SCRIPT.replace(
        "{funcs}", f'. "{SESSION_LIB}"\n' + _function("stop_run_ray"))
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                          check=False, env={"PATH": "/usr/bin:/bin", "OUT": str(tmp_path / "pids")})
    states = dict(ln.split() for ln in proc.stdout.splitlines() if ln.endswith(("alive", "dead")))
    assert states == {
        "RAYW": "dead", "RAYLET": "dead",            # this run's Ray, in the driver's session
        "WORKER": "alive",                            # left to the orphan pass's SIGTERM grace
        "DRIVER": "dead",
        "DECOY_RAYW": "alive", "DECOY_RAYLET": "alive",  # another Ray job on the host
    }, proc.stdout + proc.stderr


def test_stop_no_longer_calls_a_host_wide_ray_kill() -> None:
    body = "\n".join(ln for ln in _function("stop").splitlines() if not ln.lstrip().startswith("#"))
    assert '    stop_run_ray "$pid"' in body.splitlines()
    for host_wide in ("ray stop", "pkill -9 -f 'ray::'", "pkill -9 -f 'raylet'"):
        assert host_wide not in body


# --------------------------------------------------------------------------- stop: only this checkout's driver


def _stop_with_pid_of(tmp_path: Path, driver_cwd: Path, argv: list[str],
                      *, leader: bool = True) -> tuple[int, str, bool]:
    """Run the real stop() against a stand-in driver; report rc, output, and whether it survived.

    Everything after the identity check is stubbed out by making the stand-in
    the ONLY thing stop() could reach: `touch` of the stop marker goes to
    tmp_path, and the drain/ray steps are replaced (see the stubs).
    """
    checkout = tmp_path / "checkout"
    checkout.mkdir(exist_ok=True)
    driver = subprocess.Popen(argv, cwd=driver_cwd, start_new_session=leader)
    try:
        script = "\n".join([
            f'cd "{checkout}"', f'PIDFILE="{tmp_path / "pid"}"', f'STOP_MARKER="{tmp_path / "stop"}"',
            f'echo {driver.pid} > "$PIDFILE"',
            "running() { kill -0 \"$(cat \"$PIDFILE\")\" 2>/dev/null; }",
            f'. "{SESSION_LIB}"',
            # Past the identity check, record and kill only the stand-in, then stop.
            'stop_after_identity() { echo PAST_IDENTITY; kill -9 "$(cat "$PIDFILE")"; }',
            _function("stop").replace('    touch "$STOP_MARKER"\n', '    stop_after_identity; return 0\n', 1),
            "stop",
        ])
        proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                              check=False, env={"PATH": "/usr/bin:/bin"})
        try:  # a SIGKILLed stand-in needs a moment to be reaped; a survivor just times out
            driver.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        return proc.returncode, proc.stdout + proc.stderr, driver.returncode is None
    finally:
        if driver.poll() is None:
            driver.kill()
        driver.wait()


_DRIVER = ["python3", "-c", "import time; time.sleep(60)", "-m", "chess_anti_engine.run", "--config", "c.yaml"]


def test_stop_refuses_another_checkouts_driver_named_by_the_shared_pid_file(tmp_path: Path) -> None:
    other = tmp_path / "other_checkout"
    other.mkdir()
    rc, out, alive = _stop_with_pid_of(tmp_path, other, _DRIVER)
    assert rc != 0
    assert "Refusing to stop PID" in out
    assert "PAST_IDENTITY" not in out
    assert alive


def test_stop_refuses_a_non_driver_in_this_checkout(tmp_path: Path) -> None:
    (tmp_path / "checkout").mkdir()
    rc, out, alive = _stop_with_pid_of(tmp_path, tmp_path / "checkout", ["sleep", "60"])
    assert rc != 0
    assert "PAST_IDENTITY" not in out
    assert alive


def test_stop_proceeds_for_this_checkouts_driver(tmp_path: Path) -> None:
    (tmp_path / "checkout").mkdir()
    rc, out, alive = _stop_with_pid_of(tmp_path, tmp_path / "checkout", _DRIVER)
    assert rc == 0, out
    assert "PAST_IDENTITY" in out
    assert not alive


def test_stop_warns_when_the_driver_is_not_a_session_leader(tmp_path: Path) -> None:
    """Started without train.sh's setsid, the driver's sid != pid, so stop_run_ray
    would silently reach none of its Ray processes: say so."""
    (tmp_path / "checkout").mkdir()
    rc, out, _alive = _stop_with_pid_of(tmp_path, tmp_path / "checkout", _DRIVER, leader=False)
    assert rc == 0, out
    assert "is not a session leader" in out
    rc, out, _alive = _stop_with_pid_of(tmp_path, tmp_path / "checkout", _DRIVER, leader=True)
    assert "is not a session leader" not in out


@pytest.mark.parametrize("spelling", ["--work", "--work-d", "--wor=/x"])
def test_an_abbreviated_work_dir_option_is_refused(tmp_path: Path, spelling: str) -> None:
    """run.py's argparse accepts the abbreviation as --work-dir; train.sh's own parser
    must not silently probe a different directory."""
    args = [spelling, str(tmp_path / "run")] if "=" not in spelling else [spelling]
    rc, out, launches = _start(tmp_path, args, yaml_work_dir=tmp_path / "yaml_run", train_work_dir=None)
    assert rc != 0
    assert launches == []
    assert "spell the work dir option out as --work-dir" in out


def _override_yaml(tmp_path: Path, work_dir: Path) -> Path:
    cfg = tmp_path / "override.yaml"
    cfg.write_text(f"work_dir: {work_dir}\n", encoding="utf-8")
    return cfg


@pytest.mark.parametrize("form", ["split", "equals"])
def test_a_forwarded_config_with_state_resumes(tmp_path: Path, form: str) -> None:
    """REVIEW REPRO (#1690, Codex 4780126866): run.py loads the LAST --config, so a
    forwarded one decides the work dir. `start --resume --config <override with
    state>` was refused because train.sh probed its own yaml's (empty) dir."""
    run = tmp_path / "run"
    _with_state(run)
    ov = _override_yaml(tmp_path, run)
    cfg_args = ["--config", str(ov)] if form == "split" else [f"--config={ov}"]
    for args in (["--resume", *cfg_args], cfg_args):
        rc, out, launches = _start(tmp_path, args, yaml_work_dir=tmp_path / "empty", train_work_dir=None)
        assert rc == 0, (args, out)
        assert "--resume" in launches[0], (args, launches)
        # run.py gets that yaml, once, and the instruments follow it.
        assert launches[0].count("--config") == 1, launches
        assert f"--config {ov} " in launches[0], launches
        assert f"LIVE={ov}" in launches[0], launches


def test_a_forwarded_config_naming_a_new_dir_starts_fresh(tmp_path: Path) -> None:
    """REVIEW REPRO: `start --config <override, new dir>` with state in the default
    yaml's dir added --resume, and run.py then failed in the background while
    train.sh exited 0."""
    yaml_run = tmp_path / "run"
    _with_state(yaml_run)
    ov = _override_yaml(tmp_path, tmp_path / "new")
    rc, out, launches = _start(tmp_path, ["--config", str(ov)], yaml_work_dir=yaml_run, train_work_dir=None)
    assert rc == 0, out
    assert "--resume" not in launches[0], launches
    rc, out, launches = _start(tmp_path, ["--resume", "--config", str(ov)], yaml_work_dir=yaml_run,
                               train_work_dir=None)
    assert rc != 0, (rc, out)
    assert launches == []
    assert "nothing to resume" in out, out


@pytest.mark.parametrize("spelling", ["--conf", "--c", "--confi=/x.yaml"])
def test_an_abbreviated_config_option_is_refused(tmp_path: Path, spelling: str) -> None:
    args = [spelling, str(tmp_path / "x.yaml")] if "=" not in spelling else [spelling]
    rc, out, launches = _start(tmp_path, args, yaml_work_dir=tmp_path / "yaml_run", train_work_dir=None)
    assert rc != 0
    assert launches == []
    assert "spell the config option out as --config" in out


def test_only_the_driver_carries_the_run_tag(tmp_path: Path) -> None:
    """recover_stall.sh finds a dead driver's orphans by CAE_RUN_CHECKOUT: the
    driver gets this checkout's root; the observers (whose watchdog runs
    recovery) must not, and train.sh drops one inherited from its caller."""
    rc, out, calls = _start_calls(tmp_path, [], yaml_work_dir=tmp_path / "new", train_work_dir=None)
    assert rc == 0, out
    launch = next(c for c in calls if c.startswith("LAUNCH "))
    assert f"TAG={REPO.resolve()} " in launch, launch
    assert any(c.startswith("OBSERVERS TAG= CFG=") for c in calls), calls
    assert "OBSERVERS TAG=/" not in "\n".join(calls), calls
    assert re.search(r"^unset CAE_RUN_CHECKOUT$", TRAIN_SH.read_text(), re.M)


@pytest.mark.parametrize("args", [["--config"], ["--work-dir"], ["--resume", "--config"]])
def test_a_trailing_option_with_no_value_is_refused(tmp_path: Path, args: list[str]) -> None:
    """A trailing `--config`/`--work-dir` would reach run.py's argparse and fail
    in the background while train.sh exited 0: refuse it synchronously."""
    rc, out, launches = _start(tmp_path, args, yaml_work_dir=tmp_path / "yaml_run", train_work_dir=None)
    assert rc != 0, out
    assert launches == []
    assert "needs a value" in out


def test_the_launch_is_recorded_for_recovery(tmp_path: Path) -> None:
    """recover_stall.sh restarts with exactly what the run was launched with
    (Codex 4781065645): the config and a forwarded --work-dir are written to this
    checkout's launch record, and TRAIN_CONFIG is exported to the observers."""
    run = tmp_path / "run"
    ov = _override_yaml(tmp_path, tmp_path / "unused")
    rc, out, calls = _start_calls(tmp_path, ["--config", str(ov), "--work-dir", str(run)],
                                  yaml_work_dir=tmp_path / "yaml_run", train_work_dir=None)
    assert rc == 0, out
    rec = (tmp_path / "rec" / "train_launch.env").read_text()
    assert rec == f"config={ov}\nwork_dir_arg={run}\n", rec
    assert any(c.endswith(f"CFG={ov}") for c in calls if c.startswith("OBSERVERS")), calls
    rc, out, _calls = _start_calls(tmp_path, [], yaml_work_dir=tmp_path / "yaml_run", train_work_dir=None)
    assert rc == 0, out
    assert (tmp_path / "rec" / "train_launch.env").read_text() == f"config={tmp_path / 'cfg.yaml'}\nwork_dir_arg=\n"
