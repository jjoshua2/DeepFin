"""Every path that can (re)START training must consult the intentional-stop marker.

`train.sh stop` touches `/tmp/chess_training.intentional_stop` BEFORE it kills,
so nothing in the stack resurrects a run the operator stopped on purpose. That
contract lived in the CALLER: `watchdog_loop.sh` tests the marker before it
invokes `recover_stall.sh`, which covered the watchdog route and left the
BY-HAND route — `./scripts/recover_stall.sh`, the mode that script's own header
invites — with no check at all. `scripts/watchdog_pbt.sh` had none on either
side: nothing calls it, so there was no caller to hold one, and its restart
branch launches `chess_anti_engine.run` directly.

The guard now lives in `scripts/intentional_stop_guard.sh` and is called by the
operation itself, so a future caller cannot be written without it.

Four properties beyond "a marker refuses", each from a review finding, each with
its own mutant:

* THE PAUSE SET IS NOT ONE FILE. `_resolve_pause_marker_paths` honours
  `tc.pause_file` and per-trial `trial_dir/pause.txt`; `find_pause_txt` walks the
  tune dir recursively. A guard that read only the root marker let a per-trial
  pause through and recovery SIGKILLed a deliberately parked run.
* A REFUSAL MUST NOT BURN THE COOLDOWN. `watchdog_loop.sh` stamps before it
  calls, so an exit-7 refusal used to suppress recovery for two hours with no
  recovery having happened.
* AN OVERRIDE IS ONE RESTART, NOT A SESSION. `watchdog_pbt.sh` polls for days.
* `[ -e ]` IS FALSE FOR A DANGLING SYMLINK, so such a marker silently permitted
  recovery while the comment above it claimed fail-closed.

⚑ Every test here drives the REAL scripts inside a sandbox where the restart
path is harmless by construction: `pkill` / `nvidia-smi` / `pgrep` / `python3`
resolve to PATH shims, the pidfile names a sacrificial `sleep`, and
`./scripts/train.sh` is a recording stub. The PROCEED-path tests exist precisely
so the refusal tests' "nothing was killed / nothing was launched" assertions are
non-vacuous — the same harness demonstrably kills and launches when the guard
lets it through.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests._child_env import gpu_free_env
from tests.script_loading import load_script_module

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
GUARD_SH = SCRIPTS / "intentional_stop_guard.sh"
RECOVER_SH = SCRIPTS / "recover_stall.sh"
SESSION_LIB_SH = SCRIPTS / "run_session_lib.sh"
WATCHDOG_PBT_SH = SCRIPTS / "watchdog_pbt.sh"
WATCHDOG_LOOP_SH = SCRIPTS / "watchdog_loop.sh"
WATCHDOG_PY = SCRIPTS / "train_watchdog.py"

# The refusal status. Distinct from 1 (generic), 2 (usage) and the watchdog's
# own 3/5/6, so a caller can tell "refused on a marker" from any other failure.
REFUSE_EXIT = 7
# recover_stall.sh's refusal when another checkout's run is in its way.
NOT_THIS_RUN_EXIT = 8
# recover_stall.sh's status when its `train.sh start` refuses or fails.
RESTART_FAILED_EXIT = 9
# The restart with no launch record: the config train.sh would use anyway.
DEFAULT_START = "start --config configs/pbt2_small.yaml"


def _stub(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


# ── recover_stall.sh ────────────────────────────────────────────────────────


class _RecoverSandbox:
    """A throwaway repo root holding the real recover_stall.sh + the guard lib."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "repo"
        (self.root / "scripts").mkdir(parents=True)
        for src in (RECOVER_SH, GUARD_SH, SESSION_LIB_SH):
            (self.root / "scripts" / src.name).write_text(src.read_text())

        _stub(
            self.root / "scripts" / "train.sh",
            '#!/bin/bash\necho "$@" >> train_sh_invoked\nexit 0\n',
        )

        shim_bin = tmp_path / "bin"
        shim_bin.mkdir()
        # `exit 1` mirrors real pkill's "no process matched", so the production
        # `pkill ... && log` chain takes the same branch it does live.
        _stub(shim_bin / "pkill", '#!/bin/bash\necho "$@" >> pkill_invoked\nexit 1\n')
        _stub(shim_bin / "nvidia-smi", "#!/bin/bash\nexit 0\n")

        # A real tune tree: the root marker and a per-trial one live here, and
        # the script scans it recursively the way find_pause_txt does.
        self.tune_dir = self.root / "runs" / "pbt2_small" / "tune"
        self.trial_dir = self.tune_dir / "train_trial_a_00000"
        self.trial_dir.mkdir(parents=True)
        self.root_pause = self.tune_dir / "pause.txt"
        self.trial_pause = self.trial_dir / "pause.txt"

        self.server_root = (self.root / "runs" / "pbt2_small" / "server").resolve()
        self.stop_marker = tmp_path / "intentional_stop"
        self.pause_file = tmp_path / "configured_pause"
        self.pidfile = tmp_path / "trainer.pid"
        # A stand-in DRIVER of this checkout: `-m chess_anti_engine.run`, cwd = the
        # sandbox root, a session leader (as train.sh's setsid makes it) with a
        # child in its session. recover_stall.sh kills only a driver it can
        # identify, and then its whole session.
        self.sacrifice = subprocess.Popen(
            [sys.executable, "-c",
             "import subprocess, time; subprocess.Popen(['sleep', '600']); time.sleep(600)",
             "-m", "chess_anti_engine.run", "--config", "x.yaml"],
            cwd=str(self.root), start_new_session=True,
        )
        self.pidfile.write_text(f"{self.sacrifice.pid}\n")
        self.env = {
            "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
            "RECOVER_ROOT": str(self.root),
            "RECOVER_STOP_MARKER": str(self.stop_marker),
            "RECOVER_TUNE_DIR": str(self.tune_dir),
            # Set (to empty) by default: that skips the yaml read, so the tests
            # never depend on a config file existing in the sandbox. The
            # pause_file wiring gets its own test, which sets it non-empty.
            "RECOVER_PAUSE_FILE": "",
            "RECOVER_PIDFILE": str(self.pidfile),
            # The server root whose server/broker/workers count as this run's
            # (parsed argv); set so the tests never read a yaml.
            "RECOVER_SERVER_ROOT": str(self.server_root),
        }

    def run(self, *args: str, **env_extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "scripts/recover_stall.sh", *args],
            cwd=str(self.root), env={**self.env, **env_extra},
            capture_output=True, text=True, check=False, timeout=60,
        )

    def sacrifice_alive(self) -> bool:
        # A killed child is a zombie until reaped; poll() reaps and reports.
        time.sleep(0.2)
        return self.sacrifice.poll() is None

    def session_members(self) -> list[int]:
        out = subprocess.run(["ps", "-o", "pid=", "-s", str(self.sacrifice.pid)],
                             capture_output=True, text=True, check=False).stdout
        return [int(x) for x in out.split()]

    def cleanup(self) -> None:
        # The stand-in leads its own session AND process group (start_new_session):
        # one killpg reaches a child it forked a moment ago, which a listing of
        # the session taken first could miss (5 leaked `sleep 600`s, #1690 review).
        try:
            os.killpg(self.sacrifice.pid, 9)
        except OSError:
            pass
        for pid in self.session_members():
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        self.sacrifice.wait()

    @property
    def log(self) -> str:
        f = self.root / "scratchpad" / "recover_stall.log"
        return f.read_text() if f.exists() else ""

    def teardown_ran(self) -> bool:
        return (self.root / "pkill_invoked").exists() or (
            self.root / "train_sh_invoked"
        ).exists() or "killed" in self.log


@pytest.fixture
def recover(tmp_path: Path):
    sb = _RecoverSandbox(tmp_path)
    try:
        yield sb
    finally:
        sb.cleanup()


def test_the_by_hand_path_refuses_on_an_intentional_stop_marker(recover) -> None:
    """⚑ THE REGRESSION. `./scripts/recover_stall.sh` with no arguments IS the
    by-hand path, and it used to go straight to the SIGKILLs and `train.sh
    start` — undoing a stop an operator asked for. The refusal must NAME THE
    MARKER PATH, because "refused" without "which file" leaves the operator
    guessing what to remove.
    """
    recover.stop_marker.write_text("stopped for the lc0 control window\n")
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "REFUSING" in recover.log, recover.log
    assert str(recover.stop_marker) in recover.log, (
        f"the refusal did not name the marker path:\n{recover.log}"
    )
    assert "--ignore-intentional-stop" in recover.log, (
        f"the refusal did not say how to override deliberately:\n{recover.log}"
    )
    assert not recover.teardown_ran(), "the teardown ran despite the stop marker"
    assert recover.sacrifice_alive(), "the guarded path killed the trainer pid"
    assert recover.stop_marker.exists(), "the refusal path removed the marker"


def test_the_by_hand_path_refuses_on_the_root_pause_marker(recover) -> None:
    """The 2026-08-20 incident's marker: a held pause.txt means an operator
    parked the stack on purpose, and the refusal must precede any kill."""
    recover.root_pause.write_text("pause_window.sh pid=12345 started=x\n")
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert str(recover.root_pause) in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()
    assert recover.root_pause.exists(), "the refusal path removed the marker"


def test_a_PER_TRIAL_pause_marker_refuses_recovery(recover) -> None:
    """⚑ REVIEW FINDING P1-1. The guard passed only the ROOT pause.txt, but
    `_resolve_pause_marker_paths` also honours `trial_dir/pause.txt` and
    `find_pause_txt` walks the tune dir RECURSIVELY. With the root marker absent
    and a per-trial one held, the old guard saw nothing and recovery SIGKILLed a
    deliberately parked run.
    """
    assert not recover.root_pause.exists(), "the root marker must be ABSENT here"
    recover.trial_pause.write_text("pause_window.sh pid=999 started=x\n")
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert str(recover.trial_pause) in recover.log, (
        f"the refusal did not name the per-trial marker:\n{recover.log}"
    )
    assert not recover.teardown_ran(), "a per-trial pause did not stop the teardown"
    assert recover.sacrifice_alive()
    assert recover.trial_pause.exists()


def test_a_CONFIGURED_pause_file_refuses_recovery(recover) -> None:
    """⚑ REVIEW FINDING P1-1, the half a filesystem scan cannot reach.
    `pause_file` is a live-yaml key `_resolve_pause_marker_paths` honours
    wherever it points — outside the tune dir included."""
    recover.pause_file.write_text("graceful restart in progress\n")
    r = recover.run(RECOVER_PAUSE_FILE=str(recover.pause_file))
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert str(recover.pause_file) in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_TILDE_pause_file_is_expanded_like_the_trainer(recover, tmp_path) -> None:
    """`TrialConfig` expands `~` with `os.path.expanduser`; a guard that kept it
    literal would look under `$TUNE_DIR/~/...` and let the real marker through."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "p.txt").write_text("parked\n")
    r = recover.run(RECOVER_PAUSE_FILE="~/p.txt", HOME=str(home))
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert str(home / "p.txt") in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_RELATIVE_pause_file_is_checked_conservatively_and_warned(recover) -> None:
    """The trainer refuses a relative `pause_file` at launch; the guard still
    checks it under the tune dir (it can only refuse more) and says so."""
    (recover.tune_dir / "rel_pause.txt").write_text("parked\n")
    r = recover.run(RECOVER_PAUSE_FILE="rel_pause.txt")
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "refuses relative paths" in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_TILDE_pause_file_with_HOME_unset_refuses_with_a_reason(recover) -> None:
    """`set -u` used to abort on `$HOME` with an opaque "unbound variable"."""
    assert "HOME" not in recover.env
    r = recover.run(RECOVER_PAUSE_FILE="~/p.txt")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "HOME is unset" in recover.log, recover.log
    assert "unbound variable" not in r.stderr, r.stderr
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_TILDE_USER_pause_file_on_the_env_route_refuses_loudly(recover) -> None:
    """The yaml route expands `~user`; the env route cannot, so it refuses
    rather than watching a literal `$TUNE_DIR/~root/x`."""
    r = recover.run(RECOVER_PAUSE_FILE="~root/x")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "'~user' form" in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_DIRECTORY_pause_file_refuses_and_says_why(recover, tmp_path) -> None:
    d = tmp_path / "a_dir"
    d.mkdir()
    r = recover.run(RECOVER_PAUSE_FILE=str(d))
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "is a directory" in recover.log, recover.log
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_DANGLING_SYMLINK_marker_refuses_recovery(recover) -> None:
    """⚑ REVIEW FINDING P2-5. `[ -e ]` FOLLOWS the link and is FALSE when the
    target is gone, so a dangling-symlink marker read as "no marker" and
    silently permitted recovery — while the comment above it claimed
    fail-closed. `-L` is the half that sees the link itself.
    """
    recover.stop_marker.symlink_to(recover.root / "no" / "such" / "target")
    assert not recover.stop_marker.exists(), "the fixture is not dangling"
    assert recover.stop_marker.is_symlink()
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert str(recover.stop_marker) in recover.log, recover.log
    assert "dangling symlink" in recover.log, (
        f"the refusal did not say the marker was dangling:\n{recover.log}"
    )
    assert not recover.teardown_ran()
    assert recover.sacrifice_alive()


def test_a_DIRECTORY_marker_refuses_recovery(recover) -> None:
    """The other odd shape `-e` does cover. Pinned so the `-L` fix above cannot
    be "simplified" into dropping it."""
    recover.stop_marker.mkdir()
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "a directory" in recover.log, recover.log
    assert not recover.teardown_ran()


def test_the_override_proceeds_and_clears_the_WHOLE_pause_set(recover) -> None:
    """The override is explicit, loud, and names each marker AND its contents —
    a line an operator can paste into an incident note. ⚑ It must clear EVERY
    pause marker, not just the root one: leaving the per-trial marker would park
    the restarted trial while the log claimed a successful recovery."""
    recover.stop_marker.write_text("")
    recover.root_pause.write_text("pause_window.sh pid=12345 started=x\n")
    recover.trial_pause.write_text("pause_window.sh pid=999 started=y\n")
    r = recover.run("--ignore-intentional-stop")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "OVERRIDE" in recover.log, recover.log
    assert str(recover.stop_marker) in recover.log, recover.log
    assert "pid=12345" in recover.log, (
        f"the override did not report what the marker HELD:\n{recover.log}"
    )
    assert "REFUSING" not in recover.log, recover.log
    assert (recover.root / "train_sh_invoked").read_text().strip() == DEFAULT_START
    assert not recover.sacrifice_alive(), "the override did not tear the stack down"
    assert not recover.root_pause.exists(), "the root pause marker survived"
    assert not recover.trial_pause.exists(), (
        "the PER-TRIAL pause marker survived the override — the restarted trial "
        "parks on it while the log says recovery succeeded"
    )


def test_no_marker_is_unchanged_and_the_harness_really_tears_down(recover) -> None:
    """The sanctioned wedge path (STALLED: no markers) must be untouched — and
    this is the proof the refusal tests' negatives CAN fail: the same sandbox
    kills the pidfile's driver and its session, and restarts via train.sh."""
    r = recover.run()
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "REFUSING" not in recover.log, recover.log
    assert "OVERRIDE" not in recover.log, recover.log
    assert not (recover.root / "pkill_invoked").exists(), "a host-wide pkill ran"
    assert "killed this run's processes" in recover.log, recover.log
    assert (recover.root / "train_sh_invoked").read_text().strip() == DEFAULT_START
    assert not recover.sacrifice_alive(), "the pidfile pid survived the teardown"
    assert not recover.pidfile.exists(), "the pidfile survived"


def _stop_during_the_gpu_wait(recover) -> None:
    """nvidia-smi shim that touches the stop marker: a stop issued mid-recovery."""
    shim = Path(recover.env["PATH"].split(":")[0]) / "nvidia-smi"
    _stub(shim, f'#!/bin/bash\nsleep 0.05; touch "{recover.stop_marker}"\nexit 0\n')


def test_a_stop_issued_during_the_gpu_wait_is_honoured_before_the_restart(recover) -> None:
    """The guard runs once, before a GPU wait of up to ~5 min. A stop that lands
    in that wait (train.sh stop / the deploy stop block touch the marker) must
    stop the restart -- it used to be ignored and the run relaunched."""
    _stop_during_the_gpu_wait(recover)
    r = recover.run()
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "appeared or changed during recovery" in recover.log, recover.log
    assert not (recover.root / "train_sh_invoked").exists(), "train.sh start ran after the stop"


def test_the_override_does_not_cover_a_stop_issued_during_the_wait(recover) -> None:
    recover.stop_marker.write_text("")
    time.sleep(0.05)
    _stop_during_the_gpu_wait(recover)  # re-touches the existing marker mid-wait
    r = recover.run("--ignore-intentional-stop")
    assert r.returncode == REFUSE_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert not (recover.root / "train_sh_invoked").exists()


def test_the_teardown_spares_other_runs_and_other_ray_jobs(recover, tmp_path) -> None:
    """Decoys the old `pkill -9 -f chess_anti_engine.run|raylet|gcs_server` killed:
    another checkout's driver and another Ray job's daemons. They must survive;
    this run's driver and its session child must not."""
    other = tmp_path / "other_checkout"
    other.mkdir()
    decoys = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)",
                          "-m", "chess_anti_engine.run"], cwd=str(other), start_new_session=True),
        subprocess.Popen(["bash", "-c", "exec -a '/other/ray/raylet --node' sleep 600"], start_new_session=True),
        subprocess.Popen(["bash", "-c", "exec -a '/other/ray/core/src/ray/gcs/gcs_server' sleep 600"],
                         start_new_session=True),
    ]
    try:
        time.sleep(0.3)
        child = [p for p in recover.session_members() if p != recover.sacrifice.pid]
        assert child, "the stand-in driver has no session child"
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert not recover.sacrifice_alive()
        assert recover.session_members() == [], "this run's session survived"
        assert all(d.poll() is None for d in decoys), "a decoy of another run / Ray job was killed"
    finally:
        for d in decoys:
            d.kill()
            d.wait()


def test_the_pid_file_naming_another_checkouts_driver_is_refused(recover, tmp_path) -> None:
    other = tmp_path / "other_checkout"
    other.mkdir()
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)",
                                "-m", "chess_anti_engine.run"], cwd=str(other), start_new_session=True)
    try:
        recover.pidfile.write_text(f"{foreign.pid}\n")
        r = recover.run()
        assert r.returncode == NOT_THIS_RUN_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
        assert "is a chess_anti_engine.run driver of another checkout" in recover.log, recover.log
        assert foreign.poll() is None, "another checkout's driver was killed"
        assert not (recover.root / "train_sh_invoked").exists()
    finally:
        foreign.kill()
        foreign.wait()


def _session(sid: int) -> list[str]:
    return subprocess.run(["ps", "-o", "pid=", "-s", str(sid)], capture_output=True, text=True,
                          check=False).stdout.split()


def _worker(root: Path, *, cwd: Path) -> subprocess.Popen:
    """A stand-in selfplay worker of the run whose server root is `root` (parsed argv)."""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)", "-m", "chess_anti_engine.worker",
         "--password-file", str(root / "worker.password")],
        cwd=str(cwd), start_new_session=True,
    )


def _env(**kv: str | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "CAE_RUN_CHECKOUT"}
    env.update({k: v for k, v in kv.items() if v is not None})
    return env


def _kill_all(pids) -> None:
    for p in pids:
        subprocess.run(["kill", "-9", str(p)], check=False, capture_output=True)


def _alive(pid: int | str) -> bool:
    """Alive and not a zombie (a killed process re-parented to init is reaped late)."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return st.rsplit(")", 1)[1].split()[0] != "Z"


def _cmd_pids(sid: int, needle: str) -> list[str]:
    out = []
    for p in _session(sid):
        try:
            if needle in Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode():
                out.append(p)
        except OSError:
            pass
    return out


def test_a_dead_drivers_orphans_are_killed_by_the_run_tag(recover) -> None:
    """The driver was SIGKILLed and left its session behind: a selfplay worker and a
    Ray daemon, both carrying the CAE_RUN_CHECKOUT tag train.sh puts on the driver.
    They die. An UNTAGGED process in that same session is not individually this
    run's (the session id of a dead leader proves nothing) and survives."""
    tag = str(recover.root.resolve())
    driver = subprocess.Popen(
        ["bash", "-c",
         f"{sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.worker & "
         "(exec -a '/x/ray/raylet --node' sleep 900) & "
         "(env -u CAE_RUN_CHECKOUT bash -c 'exec -a unrelated-job sleep 900') & "
         f"exec {sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.run"],
        cwd=str(recover.root), start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=tag)),
    )
    try:
        time.sleep(0.5)
        assert len(_session(driver.pid)) == 4, _session(driver.pid)
        unrelated = _cmd_pids(driver.pid, "unrelated-job")
        assert len(unrelated) == 1, _session(driver.pid)
        recover.pidfile.write_text(f"{driver.pid}\n")
        driver.kill()
        driver.wait()
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert [p for p in _session(driver.pid) if _alive(p)] == unrelated, (
            f"a tagged orphan survived, or the untagged job died\n{recover.log}")
        assert "left alone" in recover.log, recover.log
    finally:
        _kill_all(_session(driver.pid))


def test_a_dead_terminals_session_is_not_swept(recover) -> None:
    """REVIEW REPRO (#1690): an orphaned worker of this run lives in a dead
    terminal's session (leader reaped) beside an unrelated job. The worker
    (argv names this run's server root, cwd = this checkout) dies; the unrelated
    job does not -- a session id is not ownership once its leader is gone."""
    worker = (f"{sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.worker "
              f"--password-file {recover.server_root / 'worker.password'}")
    term = subprocess.Popen(
        ["bash", "-c", f"({worker}) & (exec -a unrelated-job sleep 900) & exec sleep 900"],
        cwd=str(recover.root), start_new_session=True, env=gpu_free_env(_env()),
    )
    try:
        time.sleep(0.5)
        w = _cmd_pids(term.pid, "chess_anti_engine.worker")
        job = _cmd_pids(term.pid, "unrelated-job")
        assert len(w) == 1, _session(term.pid)
        assert len(job) == 1, _session(term.pid)
        term.kill()
        term.wait()
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert not _alive(w[0]), f"this run's orphaned worker survived\n{recover.log}"
        assert _alive(job[0]), f"an unrelated job in a dead terminal's session was killed\n{recover.log}"
    finally:
        _kill_all(_session(term.pid))


def test_a_live_terminals_session_is_not_swept(recover) -> None:
    """The same worker in a LIVE terminal's session: only the worker dies; the
    terminal and its other job survive."""
    worker = (f"{sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.worker "
              f"--password-file {recover.server_root / 'worker.password'}")
    term = subprocess.Popen(
        ["bash", "-c", f"({worker}) & (exec -a unrelated-job sleep 900) & exec sleep 900"],
        cwd=str(recover.root), start_new_session=True, env=gpu_free_env(_env()),
    )
    try:
        time.sleep(0.5)
        w = _cmd_pids(term.pid, "chess_anti_engine.worker")
        job = _cmd_pids(term.pid, "unrelated-job")
        assert len(w) == 1, _session(term.pid)
        assert len(job) == 1, _session(term.pid)
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert not _alive(w[0]), f"this run's worker survived\n{recover.log}"
        assert term.poll() is None, f"the live terminal was killed\n{recover.log}"
        assert _alive(job[0]), f"the live terminal's other job was killed\n{recover.log}"
    finally:
        _kill_all(_session(term.pid))
        term.wait()


def test_the_run_tag_claims_only_this_checkout(recover, tmp_path) -> None:
    """A re-parented Ray daemon tagged with THIS checkout dies wherever it lives;
    one tagged with another checkout, and an untagged one, survive."""
    ours = subprocess.Popen(["bash", "-c", "exec -a '/x/ray/raylet --node' sleep 900"],
                            start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=str(recover.root.resolve()))))
    theirs = subprocess.Popen(["bash", "-c", "exec -a '/x/ray/raylet --node' sleep 900"],
                              start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=str(tmp_path / "other"))))
    plain = subprocess.Popen(["bash", "-c", "exec -a '/x/ray/raylet --node' sleep 900"],
                             start_new_session=True, env=gpu_free_env(_env()))
    # A tag that merely starts with this checkout's path is another checkout's.
    prefix = subprocess.Popen(["bash", "-c", "exec -a '/x/ray/raylet --node' sleep 900"],
                              start_new_session=True,
                              env=gpu_free_env(_env(CAE_RUN_CHECKOUT=f"{recover.root.resolve()}-2")))
    # On the server root, the tag decides even when the cwd is elsewhere.
    tagged_worker = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(900)", "-m", "chess_anti_engine.worker",
         "--password-file", str(recover.server_root / "worker.password")],
        cwd=str(tmp_path), start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=str(recover.root.resolve()))),
    )
    try:
        time.sleep(0.3)
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert ours.poll() is not None, f"this run's tagged daemon survived\n{recover.log}"
        assert tagged_worker.poll() is not None, f"this run's tagged worker survived\n{recover.log}"
        assert theirs.poll() is None, "another checkout's tagged daemon was killed"
        assert plain.poll() is None, "an untagged daemon was killed"
        assert prefix.poll() is None, "a daemon tagged <checkout>-2 was killed"
    finally:
        for p in (ours, theirs, plain, tagged_worker, prefix):
            if p.poll() is None:
                p.kill()
            p.wait()


def _foreign_run(other: Path, server_root: Path, *, tag: str | None, driver_alive: bool = True):
    """Another checkout's run whose yaml points at THIS run's server root (a
    shared absolute distributed_server_root_override): its driver (cwd = the
    other checkout, a session leader) with a server and a worker in its session."""
    pw = server_root / "worker.password"
    srv = (f"{sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.server.run_server "
           f"--server-root {server_root}")
    wrk = (f"{sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.worker "
           f"--password-file {pw}")
    drv = subprocess.Popen(
        ["bash", "-c", f"({srv}) & ({wrk}) & "
         f"exec {sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.run"],
        cwd=str(other), start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=tag)),
    )
    time.sleep(0.5)
    members = _session(drv.pid)
    assert len(members) == 3, members
    if not driver_alive:
        drv.kill()
        drv.wait()
    return drv, [m for m in members if m != str(drv.pid)]


@pytest.mark.parametrize("tag", [None, "other"])
def test_another_checkouts_run_on_a_shared_server_root_is_refused(recover, tmp_path, tag) -> None:
    """REVIEW REPRO (#1690): no pid file, and another checkout's live run uses the
    SAME server root (main's yaml carries an absolute override). Its server and
    workers match "argv names the server root", but they are not this run's:
    recovery refuses (exit 8) before any kill, and restarts nothing. Legacy
    (untagged: caught by the live foreign driver leading their session) and
    tagged runs both."""
    other = tmp_path / "other_checkout"
    other.mkdir()
    recover.cleanup()
    recover.pidfile.unlink()
    ours = _worker(recover.server_root, cwd=recover.root)
    drv, theirs = _foreign_run(other, recover.server_root,
                               tag=None if tag is None else str(other.resolve()))
    try:
        r = recover.run()
        assert r.returncode == NOT_THIS_RUN_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
        assert "belong to another checkout" in recover.log, recover.log
        time.sleep(0.3)
        assert drv.poll() is None, "another checkout's driver was killed"
        assert all(_alive(p) for p in theirs), f"another checkout's server/worker was killed\n{recover.log}"
        assert ours.poll() is None, "a refusal still killed something"
        assert not (recover.root / "train_sh_invoked").exists(), "it restarted beside the other run"
    finally:
        _kill_all(_session(drv.pid))
        drv.wait()
        ours.kill()
        ours.wait()


def test_a_shared_root_with_the_other_driver_gone_is_still_refused(recover, tmp_path) -> None:
    """The other checkout's driver is dead too and its untagged server/worker are
    re-parented: their cwd (the other checkout) still says they are not this
    run's. Refuse rather than guess."""
    other = tmp_path / "other_checkout"
    other.mkdir()
    drv, theirs = _foreign_run(other, recover.server_root, tag=None, driver_alive=False)
    try:
        r = recover.run()
        assert r.returncode == NOT_THIS_RUN_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert all(_alive(p) for p in theirs), recover.log
        assert recover.sacrifice_alive(), "a refusal still killed this checkout's driver"
    finally:
        _kill_all(_session(drv.pid))


def test_a_foreign_live_driver_owns_its_session_whatever_the_cwd(recover, tmp_path) -> None:
    """Another checkout's live driver leads a session holding an untagged worker
    on this run's server root whose cwd is THIS checkout (the code was imported
    from here). The live foreign leader says whose it is: refused, not killed."""
    other = tmp_path / "other_checkout"
    other.mkdir()
    wrk = (f"cd {recover.root} && exec {sys.executable} -c 'import time; time.sleep(900)' "
           f"-m chess_anti_engine.worker --password-file {recover.server_root / 'worker.password'}")
    drv = subprocess.Popen(
        ["bash", "-c", f"(bash -c \"{wrk}\") & "
         f"exec {sys.executable} -c 'import time; time.sleep(900)' -m chess_anti_engine.run"],
        cwd=str(other), start_new_session=True, env=gpu_free_env(_env()),
    )
    try:
        time.sleep(0.5)
        w = _cmd_pids(drv.pid, "chess_anti_engine.worker")
        assert len(w) == 1, _session(drv.pid)
        assert os.readlink(f"/proc/{w[0]}/cwd") == str(recover.root.resolve())
        r = recover.run()
        assert r.returncode == NOT_THIS_RUN_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
        assert "is a driver in" in recover.log, recover.log
        assert _alive(w[0]), recover.log
        assert drv.poll() is None, recover.log
    finally:
        _kill_all(_session(drv.pid))
        drv.wait()


def test_a_tag_beats_cwd_on_a_shared_root(recover, tmp_path) -> None:
    """Another checkout's tagged worker whose cwd is THIS checkout (it imported
    the code from here) is still another checkout's: refused, not killed."""
    other = tmp_path / "other_checkout"
    other.mkdir()
    w = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(900)", "-m", "chess_anti_engine.worker",
         "--password-file", str(recover.server_root / "worker.password")],
        cwd=str(recover.root), start_new_session=True, env=gpu_free_env(_env(CAE_RUN_CHECKOUT=str(other.resolve()))),
    )
    try:
        time.sleep(0.3)
        r = recover.run()
        assert r.returncode == NOT_THIS_RUN_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
        assert w.poll() is None, recover.log
    finally:
        w.kill()
        w.wait()


def test_with_no_pid_file_this_runs_orphans_are_still_found(recover, tmp_path) -> None:
    """No pid file (a crash after train.sh removed it, or a manual launch): the old
    pkill still cleaned up. Now this run's worker (parsed argv naming its server
    root) dies; another run's worker and a mention-only decoy survive."""
    recover.pidfile.unlink()
    ours = _worker(recover.server_root, cwd=recover.root)
    theirs = _worker(tmp_path / "other_run" / "server", cwd=tmp_path)
    mention = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)",
                                "tail", "-f", str(recover.server_root / "server.log")], start_new_session=True)
    try:
        time.sleep(0.3)
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        assert ours.poll() is not None, f"this run's orphaned worker survived\n{recover.log}"
        assert theirs.poll() is None, "another run's worker was killed"
        assert mention.poll() is None, "a process that only mentions the server root was killed"
    finally:
        for p in (ours, theirs, mention):
            if p.poll() is None:
                p.kill()
            p.wait()


def test_a_stale_pid_file_with_a_reused_pid_does_not_block_recovery(recover) -> None:
    """The pid file names a live process that is no driver (the PID was reused):
    recovery logs it as stale, leaves that process alone, and still recovers."""
    recover.cleanup()   # no driver of this checkout is alive
    reused = subprocess.Popen(["sleep", "600"])
    try:
        recover.pidfile.write_text(f"{reused.pid}\n")
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        assert "stale pid file" in recover.log, recover.log
        assert reused.poll() is None, "the unrelated process behind a reused PID was killed"
        assert (recover.root / "train_sh_invoked").read_text().strip() == DEFAULT_START
    finally:
        reused.kill()
        reused.wait()


def test_a_driver_the_pid_file_does_not_name_is_still_killed(recover) -> None:
    """A stale pid file must not hide this checkout's live driver."""
    reused = subprocess.Popen(["sleep", "600"])
    try:
        recover.pidfile.write_text(f"{reused.pid}\n")
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        assert not recover.sacrifice_alive(), "this checkout's driver survived behind a stale pid file"
        assert reused.poll() is None
    finally:
        reused.kill()
        reused.wait()


def test_the_override_flag_with_no_marker_does_not_claim_an_override(recover) -> None:
    """A run that passed the flag and met no marker did not restart "against a
    deliberate stop"; logging that it did would put a false incident line in the
    operator's record."""
    r = recover.run("--force")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "OVERRIDE" not in recover.log, recover.log
    assert (recover.root / "train_sh_invoked").exists()


def test_an_unknown_argument_is_rejected_rather_than_ignored(recover) -> None:
    """⚑ THE REPO'S SIGNATURE DEFECT, applied to argv. A typo'd override
    (`--ignore-intentional_stop`) that fell through to the default would read to
    the operator as "the guard did not fire" while the script recorded "no
    override was requested". Reject it, and reject it BEFORE the teardown."""
    r = recover.run("--ignore-intentional_stop")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "unknown argument" in r.stderr, r.stderr
    assert not recover.teardown_ran(), "a bad argv still tore the stack down"
    assert recover.sacrifice_alive()


def test_the_force_alias_is_accepted(recover) -> None:
    """`--force` is the spelling the live branch shipped (42e72d6cb). It is kept
    as an alias so an operator's muscle memory does not hit a usage error mid
    incident — and it must be as loud as the canonical spelling."""
    recover.stop_marker.write_text("stopped on purpose\n")
    r = recover.run("--force")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "OVERRIDE" in recover.log, recover.log
    assert str(recover.stop_marker) in recover.log, recover.log


def test_the_restart_repeats_the_launch_record(recover) -> None:
    """REVIEW REPRO (#1690, Codex 4781065645): after `start --config X --work-dir Y`
    a bare `train.sh start` resolved the default yaml and refused on the
    TRAIN_WORK_DIR the watchdog inherited. Recovery now restarts with exactly what
    the launch recorded."""
    (recover.root / "scratchpad").mkdir(exist_ok=True)
    (recover.root / "scratchpad" / "train_launch.env").write_text(
        "config=configs/override.yaml\nwork_dir_arg=/runs/other\n")
    r = recover.run()
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
    assert (recover.root / "train_sh_invoked").read_text().strip() == (
        "start --config configs/override.yaml --work-dir /runs/other")


def test_a_restart_that_fails_is_not_reported_as_success(recover) -> None:
    """REVIEW REPRO: `train.sh start` refused after the teardown and recovery
    still exited 0, so the watchdog armed its cooldown as if it had recovered."""
    _stub(recover.root / "scripts" / "train.sh",
          '#!/bin/bash\necho "$@" >> train_sh_invoked\necho "Refusing to start: TRAIN_WORK_DIR=x" >&2\nexit 1\n')
    r = recover.run()
    assert r.returncode == RESTART_FAILED_EXIT, (r.returncode, r.stdout, r.stderr, recover.log)
    assert "FAILED (exit 9): train.sh start" in recover.log, recover.log
    assert "training is DOWN" in recover.log


def test_a_tagged_process_forked_after_the_scan_is_killed_by_a_rescan(recover, tmp_path) -> None:
    """A tagged parent that keeps forking tagged children: children born after
    the tag scan are caught by the bounded rescans, so none is left alive."""
    script = tmp_path / "forker.sh"
    script.write_text("while :; do sleep 900 & sleep 0.005; done\n")
    forker = subprocess.Popen(["bash", str(script)], start_new_session=True,
                              env=gpu_free_env(_env(CAE_RUN_CHECKOUT=str(recover.root.resolve()))))
    try:
        time.sleep(0.5)
        r = recover.run()
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        time.sleep(0.3)
        left = [p for p in _session(forker.pid) if _alive(p)]
        assert left == [], f"tagged processes survived the rescans: {left}\n{recover.log}"
    finally:
        _kill_all(_session(forker.pid))
        forker.wait()


def test_the_server_root_follows_the_recorded_work_dir(recover) -> None:
    """No RECOVER_SERVER_ROOT pin: the real reader resolves the server root from
    the recorded `--work-dir`, not the yaml's. The orphan on `<record wd>/server`
    dies; the one on `<yaml wd>/server` (not this run's root) is spared."""
    recover.env.pop("RECOVER_SERVER_ROOT")
    root = recover.root.resolve()
    (recover.root / "chess_anti_engine").symlink_to(REPO / "chess_anti_engine")
    shim = Path(recover.env["PATH"].split(":")[0]) / "python3"
    _stub(shim, f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (recover.root / "configs").mkdir()
    (recover.root / "configs" / "pbt2_small.yaml").write_text("work_dir: runs/yaml_wd\n")
    (recover.root / "scratchpad").mkdir(exist_ok=True)
    (recover.root / "scratchpad" / "train_launch.env").write_text(
        "config=configs/pbt2_small.yaml\nwork_dir_arg=runs/rec_wd\n")
    ours = _worker(root / "runs" / "rec_wd" / "server", cwd=recover.root)
    yaml_root = _worker(root / "runs" / "yaml_wd" / "server", cwd=recover.root)
    try:
        time.sleep(0.3)
        r = recover.run(CUDA_VISIBLE_DEVICES="", PYTORCH_NVML_BASED_CUDA_CHECK="1")
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, recover.log)
        assert "could not read the server root" not in recover.log, recover.log
        time.sleep(0.3)
        assert ours.poll() is not None, f"the orphan on the recorded work dir's root survived\n{recover.log}"
        assert yaml_root.poll() is None, f"the orphan on the yaml work dir's root was killed\n{recover.log}"
    finally:
        for p in (ours, yaml_root):
            if p.poll() is None:
                p.kill()
            p.wait()


def _kill_same_harness(stand_in: int, recorded_start: str) -> subprocess.CompletedProcess[str]:
    """recover_stall.sh's own kill_same(), run against ONE stand-in this test
    started, with the start time it was "identified" with."""
    text = RECOVER_SH.read_text()
    body = text[text.index("kill_same() {"):]
    body = body[:body.index("\n}\n") + 3]
    script = "\n".join([
        f'. "{SESSION_LIB_SH}"', 'log() { echo "LOG $*"; }',
        f"declare -A START=([{stand_in}]={recorded_start})", "declare -A CAE_SNAP_START=()",
        'KILLED=""', body, f"kill_same {stand_in}", 'echo "KILLED=[$KILLED]"',
    ])
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, check=False)


def test_a_victim_whose_start_time_changed_is_spared_and_logged(tmp_path) -> None:
    """A PID reused between identification and the kill has another start time:
    kill_same spares it and says so. The control (matching start time) kills."""
    stand_in = subprocess.Popen(["sleep", "900"], cwd=str(tmp_path), start_new_session=True)
    try:
        real = Path(f"/proc/{stand_in.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        r = _kill_same_harness(stand_in.pid, str(int(real) - 1))
        assert r.returncode == 0, r.stderr
        assert f"not killed (PID now names another process): pids=[{stand_in.pid}]" in r.stdout, r.stdout
        assert "KILLED=[]" in r.stdout, r.stdout
        assert stand_in.poll() is None, "a PID with a changed start time was killed"
        r = _kill_same_harness(stand_in.pid, real)
        assert f"KILLED=[ {stand_in.pid}]" in r.stdout, (r.stdout, r.stderr)
        stand_in.wait(timeout=5)
    finally:
        if stand_in.poll() is None:
            stand_in.kill()
        stand_in.wait()


@pytest.fixture(autouse=True, scope="module")
def _no_stand_in_outlives_the_module(tmp_path_factory):
    """Every stand-in here runs with a cwd under the pytest basetemp; any process
    still there after the module is a leak onto a shared host (what #1690 is
    about). Fail, after killing it."""
    yield
    base = str(tmp_path_factory.getbasetemp().resolve())
    deadline = time.monotonic() + 3
    while True:
        leaked = []
        for d in Path("/proc").iterdir():
            if not d.name.isdigit() or not _alive(d.name):
                continue
            try:
                cwd = os.readlink(d / "cwd")
            except OSError:
                continue
            if cwd == base or cwd.startswith(base + "/"):
                leaked.append(d.name)
        if not leaked or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    _kill_all(leaked)
    assert not leaked, f"stand-in processes outlived their tests (cwd under {base}): {leaked}"


# ── the enumeration shares the pause machinery's own instrument ─────────────


def test_the_bash_enumeration_covers_what_find_pause_txt_finds(tmp_path: Path) -> None:
    """⚑ A GUARD MUST SHARE THE CRITERION'S INSTRUMENT. `find_pause_txt` is what
    produces the PAUSED-HELD/STALLED verdict; the guard's own scan must never be
    narrower than it, or the verdict says "paused" while the guard says "go".

    Superset, not equality: the guard deliberately also counts a dangling
    symlink and a directory, which `find_pause_txt`'s `is_file()` rejects.
    Stricter is the safe direction — a guard can only ever refuse more.
    """
    wd = load_script_module("train_watchdog.py", "train_watchdog")

    tune = tmp_path / "tune"
    (tune / "train_trial_a_00000").mkdir(parents=True)
    (tune / "train_trial_b_00001" / "nested").mkdir(parents=True)

    for present in (
        [tune / "pause.txt"],
        [tune / "train_trial_a_00000" / "pause.txt"],
        [tune / "train_trial_b_00001" / "nested" / "pause.txt"],
        [tune / "pause.txt", tune / "train_trial_a_00000" / "pause.txt"],
    ):
        for p in tune.rglob("pause.txt"):
            p.unlink()
        for p in present:
            p.write_text("held\n")

        found = wd.find_pause_txt(tune)
        assert found is not None, f"fixture broken for {present}"

        out = subprocess.run(
            ["bash", "-c", f'. "{GUARD_SH}"; cae_pause_markers "{tune}" ""'],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.split()
        assert str(found) in out, (
            f"find_pause_txt saw {found} and the guard's enumeration did not: {out}"
        )
        assert {str(p) for p in present} <= set(out), (present, out)


# ── watchdog_pbt.sh: the THIRD route, which has no caller to guard it ────────


class _PbtSandbox:
    """watchdog_pbt.sh restarts by launching `chess_anti_engine.run` directly,
    so the observable is a python3 shim's recording, not a train.sh stub."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "repo"
        (self.root / "scripts").mkdir(parents=True)
        for src in (WATCHDOG_PBT_SH, GUARD_SH):
            (self.root / "scripts" / src.name).write_text(src.read_text())
        _stub(self.root / "scripts" / "monitor_pbt.sh", "#!/bin/bash\nexit 0\n")

        shim_bin = tmp_path / "bin"
        shim_bin.mkdir()
        self.launched = self.root / "run_launched"
        # No training is running, so the restart branch is the one under test.
        _stub(shim_bin / "pgrep", "#!/bin/bash\nexit 1\n")
        _stub(
            shim_bin / "python3",
            f'#!/bin/bash\necho "$@" >> {self.launched}\nexit 0\n',
        )

        self.tune_dir = self.root / "runs" / "pbt2_small" / "tune"
        self.trial_dir = self.tune_dir / "train_trial_a_00000"
        self.trial_dir.mkdir(parents=True)
        self.root_pause = self.tune_dir / "pause.txt"
        self.trial_pause = self.trial_dir / "pause.txt"

        self.stop_marker = tmp_path / "intentional_stop"
        self.log = tmp_path / "monitor.log"
        self.env = {
            "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
            "CHESS_ROOT": str(self.root),
            "TRAIN_MONITOR_LOG": str(self.log),
            "WATCHDOG_PBT_STOP_MARKER": str(self.stop_marker),
            "WATCHDOG_PBT_TUNE_DIR": str(self.tune_dir),
            "WATCHDOG_PBT_MAX_ITERS": "1",
            "WATCHDOG_PBT_RESTART_SETTLE": "0",
            "WATCHDOG_INTERVAL_SECONDS": "0",
        }

    def run(self, *args: str, **env_extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "scripts/watchdog_pbt.sh", *args],
            cwd=str(self.root), env={**self.env, **env_extra},
            capture_output=True, text=True, check=False, timeout=60,
        )

    @property
    def text(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def launches(self, *, expect: int = 0) -> int:
        """Recorded launches. watchdog_pbt.sh starts the run in the BACKGROUND
        (`... &`) and can exit before the shim has written, so a caller that
        expects `expect` launches waits (up to 10 s) for that many to land, and
        one that expects none waits 1 s for a late launch to show up."""
        deadline = time.monotonic() + (10 if expect else 1)
        while True:
            n = 0
            if self.launched.exists():
                n = len([ln for ln in self.launched.read_text().splitlines() if ln.strip()])
            if (expect and n >= expect) or time.monotonic() > deadline:
                return n
            time.sleep(0.05)


def test_watchdog_pbt_refuses_to_resurrect_a_deliberately_stopped_run(
    tmp_path: Path,
) -> None:
    """⚑ THE THIRD ROUTE. Nothing invokes this script, so there was never a
    caller holding the check — it launched `chess_anti_engine.run` on its own
    authority at the next poll, whatever the operator had asked for."""
    sb = _PbtSandbox(tmp_path)
    sb.stop_marker.write_text("stopped for the nightly audit\n")
    r = sb.run()
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text
    assert "REFUSING" in out, out
    assert str(sb.stop_marker) in out, f"the refusal did not name the marker:\n{out}"
    assert sb.launches() == 0, "it started training against the stop marker"


def test_watchdog_pbt_refuses_a_PER_TRIAL_pause_too(tmp_path: Path) -> None:
    """⚑ REVIEW FINDING P1-1 on the third route: the same recursive set."""
    sb = _PbtSandbox(tmp_path)
    sb.trial_pause.write_text("pause_window.sh pid=999 started=x\n")
    r = sb.run()
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text
    assert str(sb.trial_pause) in out, out
    assert sb.launches() == 0


def test_watchdog_pbt_override_does_NOT_override_a_pause(tmp_path: Path) -> None:
    """⚑ REVIEW FINDING P1-2, and the deliberate asymmetry with
    recover_stall.sh. This branch routes through neither recover_stall's
    teardown nor `train.sh start`, so it cannot clear a pause marker correctly.
    Overriding one would launch a trial that parks at its own pause check within
    seconds while the log said "Restarted with PID N" — a SILENT WEDGE, and a
    worse outcome than refusing, because the log asserts the opposite of what
    happened. So the override reaches the STOP marker only, and says why.
    """
    sb = _PbtSandbox(tmp_path)
    sb.stop_marker.write_text("stopped on purpose\n")
    sb.root_pause.write_text("pause_window.sh pid=12345 started=x\n")
    r = sb.run("--ignore-intentional-stop")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text
    assert "REFUSING" in out, out
    assert "does NOT override a PAUSE" in out, (
        f"it refused without explaining that the override does not reach a pause:\n{out}"
    )
    assert sb.launches() == 0, "it launched a trial that would park on the pause marker"
    assert sb.root_pause.exists(), "it deleted a pause marker it cannot clear safely"


def test_watchdog_pbt_override_of_a_STOP_marker_proceeds(tmp_path: Path) -> None:
    sb = _PbtSandbox(tmp_path)
    sb.stop_marker.write_text("stopped for the nightly audit\n")
    r = sb.run("--ignore-intentional-stop")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text
    assert "OVERRIDE" in out, out
    assert str(sb.stop_marker) in out, out
    assert sb.launches(expect=1) == 1, "the override did not restart training"
    assert "--mode tune --resume" in sb.launched.read_text()


def test_watchdog_pbt_override_is_consumed_after_one_restart(tmp_path: Path) -> None:
    """⚑ REVIEW FINDING P1-4. This loop runs for DAYS in a tmux pane. A flag
    parsed once at launch and left set turns a single "yes, bring it back up"
    into standing permission to override every LATER operator stop — the flag
    outliving the intent that justified it. Two polls: the first overrides and
    launches, the operator stops again, and the second must REFUSE.
    """
    sb = _PbtSandbox(tmp_path)
    sb.stop_marker.write_text("first stop\n")
    r = sb.run("--ignore-intentional-stop", WATCHDOG_PBT_MAX_ITERS="2")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text

    assert "OVERRIDE" in out, out
    assert "override consumed" in out, (
        f"the authorization was never consumed:\n{out}"
    )
    assert "REFUSING" in out, (
        "the SECOND poll honoured the same one-shot authorization — a launch-time "
        f"flag became permanent license:\n{out}"
    )
    assert sb.launches(expect=1) == 1, (
        f"expected exactly one authorized restart, got {sb.launches()}:\n{out}"
    )


def test_watchdog_pbt_with_no_marker_is_unchanged(tmp_path: Path) -> None:
    """The non-vacuity control for the refusals above: the same sandbox launches
    when no marker is present."""
    sb = _PbtSandbox(tmp_path)
    r = sb.run()
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr, sb.text)
    out = r.stdout + sb.text
    assert "REFUSING" not in out, out
    assert "OVERRIDE" not in out, out
    assert sb.launches(expect=1) == 1, "the unguarded case stopped restarting"


# ── watchdog_loop.sh: a refusal must not burn the anti-flap cooldown ─────────


def _loop_sandbox(tmp_path: Path):
    """A STALLED verdict driving the REAL loop against the REAL recover_stall.

    The marker that makes recover_stall refuse is a `pause_file` OUTSIDE the
    tune dir: `find_pause_txt` cannot see it, so the watchdog still returns
    STALLED (exit 3) and the loop still fires — which is exactly the race that
    makes rc=7 reachable on the watchdog route at all.
    """
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    for src in (WATCHDOG_LOOP_SH, WATCHDOG_PY, RECOVER_SH, GUARD_SH, SESSION_LIB_SH):
        (root / "scripts" / src.name).write_text(src.read_text())
    _stub(root / "scripts" / "train.sh",
          '#!/bin/bash\necho "$@" >> train_sh_invoked\nexit 0\n')

    shim_bin = tmp_path / "bin"
    shim_bin.mkdir()
    _stub(shim_bin / "pkill", '#!/bin/bash\necho "$@" >> pkill_invoked\nexit 1\n')
    _stub(shim_bin / "nvidia-smi", "#!/bin/bash\nexit 0\n")

    tune = root / "runs" / "pbt2_small" / "tune"
    (tune / "train_trial_a_00000").mkdir(parents=True)
    (tune / "train_trial_a_00000" / "progress.csv").write_text("h\n1\n2\n")
    return root, tune, shim_bin


def _run_loop(root: Path, tmp_path: Path, shim_bin: Path, **env_extra: str) -> str:
    """One pass against a PRE-SEEDED flatness clock.

    STALLED needs `minutes_flat > 90`, which two back-to-back passes cannot
    produce. The state file is the watchdog's own cross-invocation memory
    (`rows` + `wall_time` of last growth), so seeding it with the trial's
    current row count and a `wall_time` 100 minutes ago is exactly "this trial
    has been flat for 100 minutes" — no clock mocking, no sleeping.
    """
    import json

    # A stand-in driver of this checkout (recover_stall.sh kills only one it can
    # identify: `-m chess_anti_engine.run` with cwd = the checkout root).
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)",
                              "-m", "chess_anti_engine.run"], cwd=str(root), start_new_session=True)
    pidfile = root / "trainer.pid"
    pidfile.write_text(f"{alive.pid}\n")
    logf = tmp_path / "watchdog.log"
    alertf = tmp_path / "watchdog_alerts.log"
    statef = tmp_path / "wd_state.json"
    statef.write_text(json.dumps({"rows": 2, "wall_time": time.time() - 100 * 60}))
    env = {
        "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
        "WATCHDOG_ROOT": str(root),
        "WATCHDOG_MAX_ITERS": "1",
        "WATCHDOG_EVERY": "1",
        "WATCHDOG_STATEF": str(tmp_path / "wd_state.json"),
        "WATCHDOG_MARKER": str(tmp_path / "no_such_stop_marker"),
        "WATCHDOG_LOGF": str(logf),
        "WATCHDOG_ALERTF": str(alertf),
        "WATCHDOG_LAST_ALERT_F": str(tmp_path / "last_alert"),
        "WATCHDOG_LAST_ESCALATE_F": str(tmp_path / "last_escalate"),
        "WATCHDOG_RECOVER_STAMP": str(tmp_path / "recover_stamp"),
        "TRAIN_PIDFILE": str(pidfile),
        "RECOVER_ROOT": str(root),
        "RECOVER_STOP_MARKER": str(tmp_path / "no_such_stop_marker"),
        "RECOVER_TUNE_DIR": str(root / "runs" / "pbt2_small" / "tune"),
        "RECOVER_PAUSE_FILE": "",
        "RECOVER_PIDFILE": str(pidfile),
        "RECOVER_SERVER_ROOT": str(root / "runs" / "pbt2_small" / "server"),
        "PYTHONDONTWRITEBYTECODE": "1",
        **env_extra,
    }
    try:
        r = subprocess.run(
            ["bash", "scripts/watchdog_loop.sh"],
            cwd=str(root), capture_output=True, text=True,
            check=False, timeout=180, env=env,
        )
        out = r.stdout + r.stderr
    finally:
        if alive.poll() is None:
            alive.terminate()
        alive.wait()
    return (
        out
        + (logf.read_text() if logf.exists() else "")
        + (alertf.read_text() if alertf.exists() else "")
    )


def test_a_refused_recovery_does_not_burn_the_cooldown_stamp(tmp_path: Path) -> None:
    """⚑ REVIEW FINDING P1-3. `watchdog_loop.sh` writes RECOVER_STAMP BEFORE it
    calls recover_stall (deliberately: if the loop dies mid-recovery the
    anti-flap bound must already be armed). A guard refusal then cost a full
    RECOVER_COOLDOWN_S of suppression for a recovery that NEVER HAPPENED — the
    next two hours of genuine stalls would report "SUPPRESSED (re-stall within
    cooldown of last recovery)" with no last recovery to speak of.
    """
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    blocker = tmp_path / "configured_pause"
    blocker.write_text("pause_window.sh pid=4242 started=x\n")
    stamp = tmp_path / "recover_stamp"

    out = _run_loop(root, tmp_path, shim_bin, RECOVER_PAUSE_FILE=str(blocker))

    assert "AUTO-RECOVER FIRING" in out, f"the stall path never fired:\n{out}"
    assert "REFUSED" in out, f"recover_stall did not refuse:\n{out}"
    assert "cooldown stamp rolled back" in out, out
    assert not stamp.exists(), (
        "a refusal armed the 2h anti-flap cooldown for a recovery that never "
        f"happened:\n{out}"
    )
    assert not (root / "train_sh_invoked").exists(), "it restarted anyway"


def test_a_refused_recovery_restores_a_PREVIOUS_stamp_exactly(tmp_path: Path) -> None:
    """The rollback is an undo, not a delete: a stamp from a real earlier
    recovery must survive a later refusal untouched."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    blocker = tmp_path / "configured_pause"
    blocker.write_text("held\n")
    stamp = tmp_path / "recover_stamp"
    # Older than the 2h cooldown, so the loop still reaches the FIRING branch.
    previous = str(int(time.time()) - 99_999)
    stamp.write_text(previous)

    out = _run_loop(root, tmp_path, shim_bin, RECOVER_PAUSE_FILE=str(blocker))

    assert "REFUSED" in out, out
    assert stamp.read_text().strip() == previous, (
        f"the rollback rewrote an unrelated earlier stamp: {stamp.read_text()!r}"
    )


def test_the_loop_still_recovers_when_nothing_refuses(tmp_path: Path) -> None:
    """⚑ THE NON-VACUITY CONTROL for both cooldown tests: with no blocking
    marker the same sandbox fires, recovers, and DOES arm the cooldown."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    stamp = tmp_path / "recover_stamp"

    out = _run_loop(root, tmp_path, shim_bin)

    assert "AUTO-RECOVER FIRING" in out, out
    assert "REFUSED" not in out, out
    assert (root / "train_sh_invoked").exists(), f"recovery never restarted:\n{out}"
    assert stamp.exists(), "a successful recovery did not arm the cooldown"


# ── the guard is defined ONCE, and every copy of the path agrees ─────────────


def test_neither_script_redefines_the_guard_locally() -> None:
    """A private copy of the refusal is a copy that drifts. `ratchet_common.sh`
    exists for the same reason, and `tests/test_ratchet_search_shape.py` pins
    the same property for the ratchet pair."""
    for script in (RECOVER_SH, WATCHDOG_PBT_SH):
        text = script.read_text()
        assert "intentional_stop_guard.sh" in text, (
            f"{script.name} no longer sources the shared guard"
        )
        assert not re.search(r"^intentional_stop_guard\s*\(\)", text, re.M), (
            f"{script.name} defines its own copy of the guard"
        )


def test_every_copy_of_the_stop_marker_path_agrees() -> None:
    """Four files carry the marker literal for reasons of their own. A path edit
    that lands in one and not the others silently disarms a guard, so pin them
    equal here rather than discovering it during an incident.
    """
    guard = re.search(
        r'^CAE_STOP_MARKER_DEFAULT="([^"]+)"$', GUARD_SH.read_text(), re.M
    )
    assert guard is not None, "the shared default is no longer a plain literal"
    canonical = guard.group(1)

    found = {"scripts/intentional_stop_guard.sh": canonical}
    for rel, pattern in (
        ("scripts/train.sh", r'^STOP_MARKER="([^"$]+)"$'),
        ("scripts/watchdog_loop.sh", r'^MARKER="\$\{WATCHDOG_MARKER:-([^}]+)\}"$'),
        ("scripts/train_watchdog.py", r'^DEFAULT_STOP_MARKER = Path\("([^"]+)"\)$'),
    ):
        m = re.search(pattern, (REPO / rel).read_text(), re.M)
        assert m is not None, f"{rel}: could not read its stop-marker literal"
        found[rel] = m.group(1)

    assert len(set(found.values())) == 1, f"stop-marker path drifted: {found}"


def test_the_refusal_status_agrees_between_the_guard_and_the_loop() -> None:
    """⚑ `watchdog_loop.sh` rolls its cooldown stamp back on EXACTLY this
    status. It deliberately does not source the guard library — a long-running
    loop must not gain a new way to die at startup — so the two constants are
    pinned here instead. Drift means the rollback silently stops firing and
    every refusal burns two hours of suppression again.
    """
    a = re.search(r"^INTENTIONAL_STOP_EXIT=(\d+)$", GUARD_SH.read_text(), re.M)
    b = re.search(r"^EXIT_RECOVER_REFUSED=(\d+)$", WATCHDOG_LOOP_SH.read_text(), re.M)
    assert a is not None, "the guard no longer defines INTENTIONAL_STOP_EXIT"
    assert b is not None, "the loop no longer defines EXIT_RECOVER_REFUSED"
    assert a.group(1) == b.group(1), (
        f"refusal status drifted: guard={a.group(1)} loop={b.group(1)}"
    )


def test_the_not_this_run_status_agrees_between_the_lib_and_the_loop() -> None:
    a = re.search(r"^CAE_NOT_THIS_RUN_EXIT=(\d+)$", SESSION_LIB_SH.read_text(), re.M)
    b = re.search(r"^EXIT_RECOVER_NOT_THIS_RUN=(\d+)$", WATCHDOG_LOOP_SH.read_text(), re.M)
    c = re.search(r"^INTENTIONAL_STOP_EXIT=(\d+)$", GUARD_SH.read_text(), re.M)
    assert a is not None
    assert b is not None
    assert c is not None
    assert a.group(1) == b.group(1) == str(NOT_THIS_RUN_EXIT)
    assert a.group(1) != c.group(1)


def test_the_restart_failed_status_agrees_between_recover_and_the_loop() -> None:
    a = re.search(r"^EXIT_RESTART_FAILED=(\d+)$", RECOVER_SH.read_text(), re.M)
    b = re.search(r"^EXIT_RECOVER_RESTART_FAILED=(\d+)$", WATCHDOG_LOOP_SH.read_text(), re.M)
    assert a is not None
    assert b is not None
    assert a.group(1) == b.group(1) == str(RESTART_FAILED_EXIT)


def test_the_loop_names_a_not_this_run_refusal(tmp_path: Path) -> None:
    """The watchdog log and alert say WHY recovery did nothing when another
    checkout's driver holds the shared pid file (and keep the cooldown armed)."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    other = tmp_path / "other_checkout"
    other.mkdir()
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(900)",
                                "-m", "chess_anti_engine.run"], cwd=str(other), start_new_session=True)
    pidfile = tmp_path / "foreign.pid"
    pidfile.write_text(f"{foreign.pid}\n")
    try:
        out = _run_loop(root, tmp_path, shim_bin, RECOVER_PIDFILE=str(pidfile))
        assert "AUTO-RECOVER FIRING" in out, out
        assert "REFUSED (rc=8)" in out, out
        assert "another checkout" in out, out
        assert foreign.poll() is None
        assert not (root / "train_sh_invoked").exists()
        assert (tmp_path / "recover_stamp").exists(), "a not-this-run refusal rolled the cooldown back"
    finally:
        foreign.kill()
        foreign.wait()


def test_a_not_this_run_refusal_alerts_once_per_incident(tmp_path: Path) -> None:
    """The cooldown after an rc=8 refusal is not "a re-stall after a recovery":
    the next poll must not say SUPPRESSED, and it must not alert again (it
    shares the refusal's dedupe key). A successful recovery later clears that."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    other = tmp_path / "other_checkout"
    other.mkdir()
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(900)",
                                "-m", "chess_anti_engine.run"], cwd=str(other), start_new_session=True)
    pidfile = tmp_path / "foreign.pid"
    pidfile.write_text(f"{foreign.pid}\n")
    alertf = tmp_path / "watchdog_alerts.log"
    try:
        _run_loop(root, tmp_path, shim_bin, RECOVER_PIDFILE=str(pidfile))
        first = alertf.read_text()
        assert first.count("AUTO-RECOVER REFUSED") == 1, first
        out = _run_loop(root, tmp_path, shim_bin, RECOVER_PIDFILE=str(pidfile))
        assert "re-stall within cooldown" not in out, out
        assert alertf.read_text().count("AUTO-RECOVER REFUSED") == 1, alertf.read_text()
        assert (tmp_path / "recover_stamp.last_refusal").exists()
    finally:
        foreign.kill()
        foreign.wait()
    # Cooldown over, nothing in the way: it recovers, and the marker is gone.
    (tmp_path / "recover_stamp").write_text(str(int(time.time()) - 99_999))
    out = _run_loop(root, tmp_path, shim_bin, RECOVER_PIDFILE=str(pidfile))
    assert (root / "train_sh_invoked").exists(), out
    assert not (tmp_path / "recover_stamp.last_refusal").exists()
    # The retry after the refusal is logged, not alerted: one FIRING alert in all.
    assert alertf.read_text().count("AUTO-RECOVER FIRING") == 1, alertf.read_text()


def test_the_loop_reports_a_failed_restart(tmp_path: Path) -> None:
    """recover_stall's rc=9 (restart refused after the teardown) is reported as
    a failure, alerted once, and never as a successful recovery."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    _stub(root / "scripts" / "train.sh", '#!/bin/bash\necho "$@" >> train_sh_invoked\nexit 1\n')
    out = _run_loop(root, tmp_path, shim_bin)
    assert "recover_stall.sh FAILED (rc=9)" in out, out
    assert "AUTO-RECOVER FAILED" in out, out
    assert (tmp_path / "recover_stamp.last_refusal").read_text().strip() == "9"


def test_a_successful_recovery_resets_the_refusal_alert(tmp_path: Path) -> None:
    """rc=9, then a successful recovery, then rc=9 again with no OK poll between:
    the second failure is news and must alert, not be deduped by the first's key."""
    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    alertf = tmp_path / "watchdog_alerts.log"
    stamp = tmp_path / "recover_stamp"
    fail = '#!/bin/bash\necho "$@" >> train_sh_invoked\nexit 1\n'
    ok = '#!/bin/bash\necho "$@" >> train_sh_invoked\nexit 0\n'
    for body in (fail, ok, fail):
        _stub(root / "scripts" / "train.sh", body)
        if stamp.exists():   # each attempt past the cooldown
            stamp.write_text(str(int(time.time()) - 99_999))
        _run_loop(root, tmp_path, shim_bin)
    assert alertf.read_text().count("AUTO-RECOVER FAILED") == 2, alertf.read_text()


def test_an_ok_poll_clears_a_refusal_and_its_stamp(tmp_path: Path) -> None:
    """After a refusal, an OK poll means it was fixed by other means: the marker
    and the stamp go, so a later stall is not "SUPPRESSED ... of last recovery"
    (no recovery happened) and recovers at once."""
    import json

    root, _tune, shim_bin = _loop_sandbox(tmp_path)
    (tmp_path / "recover_stamp").write_text(str(int(time.time())))
    (tmp_path / "recover_stamp.last_refusal").write_text("8\n")
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(900)",
                              "-m", "chess_anti_engine.run"], cwd=str(root), start_new_session=True)
    pidfile = root / "trainer.pid"
    pidfile.write_text(f"{alive.pid}\n")
    # Rows grew since the last observation: an OK verdict.
    (tmp_path / "wd_state.json").write_text(json.dumps({"rows": 1, "wall_time": time.time()}))
    env = {
        "PATH": f"{shim_bin}:{os.environ.get('PATH', '')}",
        "WATCHDOG_ROOT": str(root), "WATCHDOG_MAX_ITERS": "1", "WATCHDOG_EVERY": "1",
        "WATCHDOG_STATEF": str(tmp_path / "wd_state.json"),
        "WATCHDOG_MARKER": str(tmp_path / "no_such_stop_marker"),
        "WATCHDOG_LOGF": str(tmp_path / "watchdog.log"),
        "WATCHDOG_ALERTF": str(tmp_path / "watchdog_alerts.log"),
        "WATCHDOG_LAST_ALERT_F": str(tmp_path / "last_alert"),
        "WATCHDOG_LAST_ESCALATE_F": str(tmp_path / "last_escalate"),
        "WATCHDOG_RECOVER_STAMP": str(tmp_path / "recover_stamp"),
        "TRAIN_PIDFILE": str(pidfile), "PYTHONDONTWRITEBYTECODE": "1",
    }
    try:
        r = subprocess.run(["bash", "scripts/watchdog_loop.sh"], cwd=str(root), capture_output=True,
                           text=True, check=False, timeout=180, env=env)
    finally:
        alive.kill()
        alive.wait()
    log = (tmp_path / "watchdog.log").read_text() if (tmp_path / "watchdog.log").exists() else ""
    assert "OK" in r.stdout + r.stderr + log, (r.stdout, r.stderr, log)
    assert not (tmp_path / "recover_stamp.last_refusal").exists(), log
    assert not (tmp_path / "recover_stamp").exists(), log


def test_recover_yaml_reader_expands_tilde(tmp_path) -> None:
    """The REAL `_read_pause_file` snippet from recover_stall.sh, run with the
    real interpreter (the sandbox above shims python3, so it cannot reach it)."""
    text = RECOVER_SH.read_text()
    snippet = text.split("_read_pause_file='", 1)[1].split("\n'\n", 1)[0]
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("pause_file: '  ~/p.txt  '\n")
    home = tmp_path / "home"
    r = subprocess.run(
        [sys.executable, "-c", snippet, str(cfg)],
        env={**os.environ, "HOME": str(home), "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(home / "p.txt"), r.stdout


@pytest.mark.parametrize(("override", "expect"), [
    ("", "{wd}/server"),
    ("/mnt/c/chess_active/pbt2_small/server", "{wd}_server"),
    ("{tmp}/shared_root", "{tmp}/shared_root"),
])
def test_recover_server_root_matches_the_launch(tmp_path, override, expect) -> None:
    """The REAL `_read_server_root` snippet resolves the server root the way the
    launch does (harness._launch_distributed_server), including the
    `/mnt/c/chess_active/` mapping to `<work_dir>_server` (Codex #1690)."""
    from chess_anti_engine.tune._utils import resolve_local_override_root

    snippet = RECOVER_SH.read_text().split("_read_server_root='", 1)[1].split("\n'\n", 1)[0]
    wd = tmp_path / "runs" / "pbt2_small"
    cfg = tmp_path / "cfg.yaml"
    ov = override.format(tmp=tmp_path)
    cfg.write_text(f"work_dir: runs/pbt2_small\ndistributed_server_root_override: '{ov}'\n")
    r = subprocess.run(
        [sys.executable, "-c", snippet, str(cfg)], cwd=str(tmp_path),
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expect.format(wd=wd, tmp=tmp_path), r.stdout
    if ov:   # and it is the launch's own helper's answer
        assert r.stdout.strip() == str(resolve_local_override_root(
            raw_root=ov, tune_work_dir=wd / "tune", suffix="server"))
