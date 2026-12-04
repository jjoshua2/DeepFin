"""Disposable command spies only; no project imports or operational launches."""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1]


class PbtStrictCleanup(unittest.TestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        self.root = Path()
        self.bin = Path()
        self.config = Path()
        self.log = Path()
        self.env: dict[str, str] = {}
        self.release_on_kill = False

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.root / "scripts").mkdir()
        (self.root / "configs").mkdir()
        self.config = self.root / "configs/fixture.yaml"
        self.config.write_text(
            "distributed_inference_use_compile: true\n"
            "distributed_worker_use_compile: true\n"
            "distributed_inference_batch_wait_ms: 0.0\n", encoding="utf-8",
        )
        self.log = self.root / "calls"
        self.env = {
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "CHESS_ROOT": str(self.root), "TMPDIR": str(self.root),
            "SPY_LOG": str(self.log), "BENCH_BATCH_WAIT_CONFIG": str(self.config),
            "BENCH_BATCH_WAIT_BROKER_LOG": str(self.root / "absent-broker.log"),
            "TRAIN_MONITOR_LOG": str(self.root / "monitor.log"),
            "TRAIN_WORK_DIR": str(self.root / "run"),
            "WATCHDOG_PBT_MAX_ITERS": "2", "WATCHDOG_INTERVAL_SECONDS": "0",
        }
        # Records its PID, logs its argv and keeps the config it was given (the bench's temp yaml).
        self.spy("python3", 'echo "$$" >> "$SPY_LOG.pids"\n'
                 'printf "python %s\\n" "$*" >> "$SPY_LOG"\n'
                 'while [ $# -gt 0 ]; do [ "$1" = --config ] && cp "$2" "$SPY_LOG.cfg"; shift; done\n')
        self.spy("ray", 'printf "ray %s\\n" "$*" >> "$SPY_LOG"\n')
        # ⚑ The child must be GONE (exited and reaped) before cleanup looks (#1716): the
        # sleeps are spied, so cleanup runs milliseconds after `setsid python3 &`, and a
        # child still in its session then (a stalled runner) gets a TERM the tests do not
        # expect. `sleep 15` is the bench's first call after each spawn: it waits until
        # that spawn's child has recorded its PID and /proc/<pid> is gone (the bench shell
        # reaps it while it waits on this spy), and logs `exited <pid>`, which
        # assert_cleanup counts, so a script that stops calling it fails loudly. Each wait
        # is bounded at 5 s; the fixture's 10 s timeout catches anything longer.
        self.spy("sleep", '[ "${1:-}" = 15 ] || exit 0\n'
                 'echo >> "$SPY_LOG.spawns"; n=$(wc -l < "$SPY_LOG.spawns")\n'
                 'for _ in $(seq 500); do [ "$(wc -l < "$SPY_LOG.pids" 2>/dev/null || echo 0)" -ge "$n" ] && break; '
                 '/bin/sleep 0.01; done\n'
                 'pid=$(sed -n "${n}p" "$SPY_LOG.pids" 2>/dev/null)\n'
                 '[ -n "$pid" ] || exit 0\n'
                 'for _ in $(seq 500); do [ -e "/proc/$pid" ] || break; /bin/sleep 0.01; done\n'
                 '[ -e "/proc/$pid" ] || printf "exited %s\\n" "$pid" >> "$SPY_LOG"\n')
        self.spy("pgrep", "exit 0\n")  # Always take the monitoring branch.
        self.spy("tail", 'exit "${TAIL_STATUS:-0}"\n')

    def spy(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def run_fixture(self, name: str) -> subprocess.CompletedProcess[str]:
        path = self.root / "scripts" / name
        source = SOURCE / "scripts" / name
        if name == "watchdog_pbt.sh" and os.environ.get("PBT_WATCHDOG_SOURCE"):
            source = Path(os.environ["PBT_WATCHDOG_SOURCE"])
        shutil.copyfile(source, path)
        # bench_batch_wait.sh sources the shared session helpers next to it.
        shutil.copyfile(SOURCE / "scripts" / "run_session_lib.sh", self.root / "scripts" / "run_session_lib.sh")
        # The GPU launch gate is stubbed: it logs and passes (prints no marker), so the benchmark's
        # own children stay the only python3 calls. The real gate is tested in tests/test_gpu_gate*.py.
        gate = self.root / "scripts" / "gpu_gate.sh"
        gate.write_text('#!/bin/bash\nprintf "gate %s\\n" "$*" >> "$SPY_LOG"\n', encoding="utf-8")
        # The copied benchmark owns only an inert python3 spy. Observe kill
        # without signalling; wait reaps that spy in its owning fixture shell.
        release = ' : > "$SPY_LOG.released";' if self.release_on_kill else ""
        body = (
            'kill() { printf "kill %s\\n" "$*" >> "$SPY_LOG";' + release + ' }\n'
            'wait() { builtin wait "$@"; local rc=$?; '
            'printf "wait %s\\n" "$*" >> "$SPY_LOG"; return "$rc"; }\n'
            'export -f kill wait\nexec bash "$1"\n'
        )
        return subprocess.run(
            ["bash", "-c", body, "inert-pbt-fixture", str(path)],
            cwd=self.root, env=self.env, capture_output=True, text=True,
            check=False, timeout=10,
        )

    def calls(self, prefix: str) -> list[str]:
        return [line for line in self.log.read_text().splitlines() if line.startswith(prefix)]

    def assert_cleanup(self, count: int, *, lingering: bool = False) -> None:
        waited = [line.removeprefix("wait ") for line in self.calls("wait ")]
        assert len(waited) == count
        assert all(pid.isdecimal() and int(pid) > 0 for pid in waited)
        # Only the child's own session is signalled (the spy is its session's only
        # member); never a host-wide `ray stop --force`.
        killed = [line.removeprefix("kill ") for line in self.calls("kill ")]
        if lingering:
            # TERM by PID; a KILL follows only if the child is still there at the re-check.
            assert killed in ([f"-TERM {waited[0]}"], [f"-TERM {waited[0]}", f"-9 {waited[0]}"]), killed
        else:
            assert killed == [], killed  # the spy already exited: nothing left in its session
            # ... and that was waited for, not assumed: one `exited` per child, before cleanup.
            assert len(self.calls("exited ")) == count, self.calls("exited ")
        assert self.calls("ray ") == []
        assert len(self.calls("python")) == count
        # gated once, before the first child
        assert self.log.read_text().splitlines()[0].startswith("gate --tool bench_batch_wait --for-pid ")
        assert len(self.calls("gate ")) == 1
        assert list(self.root.glob("bench_batch_wait.*.yaml")) == []
        assert "use_compile: true" in self.config.read_text()

    def test_failed_log_reaps_child_and_preserves_failure(self) -> None:
        self.env["TAIL_STATUS"] = "17"
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode == 17, result.stderr
        self.assert_cleanup(1)

    def test_cleanup_signals_only_the_childs_session(self) -> None:
        # The child lingers until the cleanup signals it, so its session is
        # non-empty at cleanup: it gets TERM by PID (then KILL if still there), and
        # nothing else is signalled. The kill spy does not actually signal; it
        # releases the child through a marker file instead. ⚑ Not a wall-clock
        # linger: a real 2 s sleep here was gone before cleanup on a stalled CI
        # runner (#1716), and the test then saw no kill. The 30 s cap only bounds
        # a leak when the cleanup never signals; the fixture's 10 s timeout fails
        # that case first.
        # `exec` keeps the session to this one process, as the old `exec sleep` did.
        poll = ("import os, sys, time\n"
                "for _ in range(600):\n"
                "    if os.path.exists(sys.argv[1]):\n"
                "        break\n"
                "    time.sleep(0.05)\n")
        self.spy("python3", 'printf "python\\n" >> "$SPY_LOG"\n'
                 f'exec {shlex.quote(sys.executable)} -c {shlex.quote(poll)} "$SPY_LOG.released"\n')
        self.release_on_kill = True
        self.spy("sleep", ":\n")  # this child lingers on purpose: do not wait for it to exit
        # ⚑ And it must be IN its session before cleanup looks (#1716 again, CI on #1724):
        # the sleeps are spied, so the fixture reaches cleanup within milliseconds of
        # `setsid python3 &`, and a runner that had not yet scheduled the child to call
        # setsid() showed cleanup an empty session -- no TERM, and `wait` then blocked
        # (TimeoutExpired; `[]` with the old 2 s sleep). The `tail` whose failure starts
        # cleanup therefore waits until the child has logged, which it does only after
        # setsid(). Bounded at 5 s, so a child that never starts still fails cleanly.
        self.spy("tail", 'for _ in $(seq 500); do grep -q "^python" "$SPY_LOG" 2>/dev/null && break; '
                 '/bin/sleep 0.01; done\nexit "${TAIL_STATUS:-0}"\n')
        self.env["TAIL_STATUS"] = "17"
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode == 17, result.stderr
        self.assert_cleanup(1, lingering=True)

    def test_normal_benchmark_cleans_each_child_once(self) -> None:
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode == 0, result.stderr
        assert "Done." in result.stdout
        self.assert_cleanup(6)

    def test_failure_before_child_does_not_stop_ray(self) -> None:
        self.env["BENCH_BATCH_WAIT_CONFIG"] = str(self.root / "missing.yaml")
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode != 0
        # nothing but the (stubbed) GPU launch gate ran: no python child, no ray stop, no kill.
        # The header is printed before the first spawn, synchronously: its absence proves no
        # child was started (a child's own log line could still be on its way).
        assert "wait_ms" not in result.stdout, result.stdout
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        assert all(line.startswith("gate ") for line in lines), lines
        assert list(self.root.glob("bench_batch_wait.*.yaml")) == []

    def monitor_fixture(self, status: int) -> subprocess.CompletedProcess[str]:
        # The real monitor, guard and train script never enter this fixture.
        (self.root / "scripts/intentional_stop_guard.sh").write_text(
            'CAE_STOP_MARKER_DEFAULT="$CHESS_ROOT/stop"\n'
            'CAE_TUNE_DIR_DEFAULT="runs/fixture/tune"\n',
        )
        (self.root / "scripts/monitor_pbt.sh").write_text(
            'printf "monitor\\n" >> "$SPY_LOG"\nexit ' + str(status) + "\n",
        )
        (self.root / "scripts/train.sh").write_text(
            '[ "$#" -eq 1 ] && [ "$1" = owned-status ] || exit 99\n'
            'printf "owned-status\\n" >> "$SPY_LOG"\n',
        )
        return self.run_fixture("watchdog_pbt.sh")

    def test_monitor_status_one_continues(self) -> None:
        result = self.monitor_fixture(1)
        assert result.returncode == 0, result.stderr
        assert self.calls("monitor") == ["monitor", "monitor"]
        assert self.calls("python") == []
        # Synchronous proof no restart was launched (its python child is backgrounded).
        assert "Restarting" not in result.stdout, result.stdout

    def test_monitor_success_continues(self) -> None:
        result = self.monitor_fixture(0)
        assert result.returncode == 0, result.stderr
        assert self.calls("monitor") == ["monitor", "monitor"]

    def test_unexpected_monitor_status_is_fatal(self) -> None:
        result = self.monitor_fixture(2)
        assert result.returncode == 2, result.stderr
        assert self.calls("monitor") == ["monitor"]


if __name__ == "__main__":
    unittest.main()


class BenchStaysInItsScratchDir(PbtStrictCleanup):
    """bench_batch_wait.sh must write nothing outside its scratch dir (#1690 review)."""

    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        self.prod = Path()

    def prod_tree(self) -> dict[str, bytes]:
        return {str(p.relative_to(self.prod)): p.read_bytes() for p in sorted(self.prod.rglob("*")) if p.is_file()}

    def setUp(self) -> None:
        super().setUp()
        # A fake production tree, and a config that points every write key into it,
        # in a section and at top level, as the production yaml does.
        self.prod = self.root / "prod"
        for f in ("runs/pbt2_small/server/inbox/u", "runs/pbt2_small/replay/r", "data/harvest/blindspot_live.txt",
                  "runs/pbt2_small/server/worker_cache/c", "data/books/book.pgn"):
            (self.prod / f).parent.mkdir(parents=True, exist_ok=True)
            (self.prod / f).write_text("frozen\n", encoding="utf-8")
        self.config.write_text(
            "distributed_inference_use_compile: true\n"
            "distributed_worker_use_compile: true\n"
            "distributed_inference_batch_wait_ms: 0.0\n"
            f"work_dir: {self.prod}/runs/pbt2_small\n"
            "selfplay:\n"
            f"  blindspot_harvest_out_path: {self.prod}/data/harvest/blindspot_live.txt\n"
            f"  opening_book_path: {self.prod}/data/books/book.pgn\n"
            "distributed:\n"
            f"  distributed_server_root_override: {self.prod}/runs/pbt2_small/server\n"
            f"  tune_replay_root_override: {self.prod}/runs/pbt2_small/replay\n"
            f"  distributed_worker_shared_cache_dir: {self.prod}/runs/pbt2_small/server/worker_cache\n",
            encoding="utf-8",
        )

    def scratch(self) -> Path:
        dirs = [p for p in self.root.glob("bench_batch_wait.*") if p.is_dir()]
        assert len(dirs) == 1, dirs
        return dirs[0]

    def test_every_write_path_and_the_work_dir_are_in_scratch_and_production_is_untouched(self) -> None:
        before = self.prod_tree()
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode == 0, result.stderr
        scratch = str(self.scratch())
        runs = self.calls("python")
        assert len(runs) == 6
        for line in runs:
            work = line.split("--work-dir ", 1)[1].split()[0]
            assert work.startswith(scratch + "/run_"), line
        cfg = (self.log.parent / (self.log.name + ".cfg")).read_text(encoding="utf-8")
        for key in ("work_dir", "blindspot_harvest_out_path", "distributed_server_root_override",
                    "tune_replay_root_override", "distributed_worker_shared_cache_dir"):
            value = next(ln.split(":", 1)[1].strip() for ln in cfg.splitlines() if ln.strip().startswith(key + ":"))
            assert value.startswith(scratch + "/"), (key, value)
        assert f"opening_book_path: {self.prod}/data/books/book.pgn" in cfg   # a read-only input stays
        assert self.prod_tree() == before

    def test_an_unreviewed_path_key_outside_scratch_refuses_before_any_run(self) -> None:
        with self.config.open("a", encoding="utf-8") as fh:
            fh.write(f"  some_new_output_path: {self.prod}/runs/pbt2_small/new.log\n")
        result = self.run_fixture("bench_batch_wait.sh")
        assert result.returncode == 3, result.stderr
        assert "some_new_output_path" in result.stderr
        assert self.calls("python") == []
        assert "wait_ms" not in result.stdout, result.stdout  # refused before the first spawn
