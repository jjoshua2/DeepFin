from __future__ import annotations
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

SPEC = importlib.util.spec_from_file_location(
    "combined", Path(__file__).parents[1] / "scripts/factorial_prepare_and_train.py"
)
assert SPEC
assert SPEC.loader
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def wait_file(path):
    deadline = time.monotonic() + 8
    while not path.exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.parametrize("failed_role", ["preparation", "training"])
def test_either_failure_cleans_new_session_worker(tmp_path, failed_role):
    pid_file = tmp_path / "worker.pid"
    code = "import subprocess,sys,time; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)'],start_new_session=True);Path(sys.argv[1]).write_text(str(p.pid));time.sleep(120)"
    running = subprocess.Popen(
        [sys.executable, "-c", code, str(pid_file)], start_new_session=True
    )
    failed = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    try:
        wait_file(pid_file)
        assert failed.wait() == 7
        roles = {
            failed_role: failed,
            ("training" if failed_role == "preparation" else "preparation"): running,
        }
        module.cleanup(list(roles.values()), grace=0.1)
        ref = module.proc_ref(int(pid_file.read_text()))
        assert ref is None or not module.process_running(ref)
    finally:
        module.cleanup([running, failed], grace=0.1)


def test_inherited_ownership_survives_supervisor_sigkill(tmp_path):
    lock = tmp_path / "owner.lock"
    pid_file = tmp_path / "worker.pid"
    code = """import subprocess,sys,fcntl,time
from pathlib import Path
f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX)
p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)'],start_new_session=True,pass_fds=(f.fileno(),))
Path(sys.argv[2]).write_text(str(p.pid));time.sleep(120)
"""
    parent = subprocess.Popen([sys.executable, "-c", code, str(lock), str(pid_file)])
    try:
        wait_file(pid_file)
        parent.kill()
        parent.wait()
        with lock.open("a") as f, pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_publish_never_overwrites_existing_receipt(tmp_path):
    path = tmp_path / "receipt.json"
    module.publish(path, {"original": True})
    with pytest.raises(FileExistsError):
        module.publish(path, {"original": False})
    assert json.loads(path.read_text()) == {"original": True}


def test_subreaper_cleans_worker_after_child_supervisor_sigkill(tmp_path):
    source = Path(__file__).parents[1] / "scripts/factorial_prepare_and_train.py"
    script = tmp_path / "subreaper.py"
    script.write_text("""import ctypes,importlib.util,subprocess,sys,time,os
from pathlib import Path
spec=importlib.util.spec_from_file_location('coordinator',sys.argv[1]);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
assert ctypes.CDLL(None).prctl(36,1,0,0,0)==0
pidfile=Path(sys.argv[2])
code="import subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)'],start_new_session=True);Path(sys.argv[1]).write_text(str(p.pid));time.sleep(120)"
p=subprocess.Popen([sys.executable,'-c',code,str(pidfile)],start_new_session=True)
while not pidfile.exists():time.sleep(.01)
p.kill();p.wait()
time.sleep(.05)
m.cleanup([p],grace=.1,adopted=True)
worker=m.proc_ref(int(pidfile.read_text()))
assert worker is None or not m.process_running(worker)
""")
    result = subprocess.run(
        [sys.executable, str(script), str(source), str(tmp_path / "pid")],
        timeout=10,
        check=False,
    )
    assert result.returncode == 0
