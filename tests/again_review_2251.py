"""A reviewer's second look at pull request 2251, on GitHub's machines only: one look against two in a row that agree, on real processes; and a few faults in what is new. /dev/null plays the card.
Every process is a child made here and is ended by its Popen object."""
from __future__ import annotations

import collections
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from chess_anti_engine.utils import gpu_gate as g

ROOT = Path(__file__).resolve().parents[1]


def one_look(pdir: Path) -> bool:
    """``_in_its_end`` as it was at 5b1f676f."""
    def ending(task: Path) -> bool:
        fields = (task / "stat").read_text().rpartition(")")[2].split()
        return fields[0] in g._DEAD_STATES or bool(int(fields[6]) & g._PF_EXITING)
    try:
        tasks = list((pdir / "task").iterdir())
        return bool(tasks) and all(ending(t) for t in tasks)
    except (OSError, IndexError, ValueError):
        return False


VICTIM = ("import sys,threading,time;f=open('/dev/null');b=bytearray(int(sys.argv[1])<<20);b[::4096]=b'x'*len(b[::4096]);"
          "[threading.Thread(target=time.sleep,args=(600,)).start() for _ in range(int(sys.argv[2]))];print('up',flush=True);time.sleep(600)")
print("kernel", os.uname().release)
for mib, threads in ((300, 12), (1500, 12), (1500, 60)):
    n: collections.Counter[str] = collections.Counter()
    for _ in range(20):
        p = subprocess.Popen([sys.executable, "-c", VICTIM, str(mib), str(threads)], stdout=subprocess.PIPE)
        assert p.stdout is not None
        p.stdout.readline()
        d = Path(f"/proc/{p.pid}")
        p.kill()
        while not g._is_zombie(d):
            try:
                list((d / "fd").iterdir())
                continue
            except OSError:
                pass
            one, two = one_look(d), g._in_its_end(d)
            if not g._is_zombie(d):
                n["asked"] += 1
                n["one look said no"] += not one
                n["two that agree said no"] += not two
        p.wait()
    print(f"ending, {mib} MiB, {threads} threads more: {dict(n)}", flush=True)

C = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/syscall.h>
static int us;
static void *relay(void *x) {
    pthread_attr_t a; pthread_t t;
    pthread_attr_init(&a); pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
    if (us) usleep(us);
    while (pthread_create(&t, &a, relay, 0)) usleep(100);
    return 0;
}
int main(int n, char **v) {
    us = atoi(v[1]);
    open("/dev/null", O_RDONLY);
    relay(0);
    syscall(SYS_exit, 0);
}
"""
folder = Path(tempfile.mkdtemp())
(folder / "relay.c").write_text(C)
subprocess.run(["gcc", "-O1", "-pthread", "-o", str(folder / "relay"), str(folder / "relay.c")], check=True)
for us in (0, 100, 5000):
    p = subprocess.Popen([str(folder / "relay"), str(us)])
    time.sleep(0.3)
    d, N = Path(f"/proc/{p.pid}"), 60000
    one = two = 0
    for _ in range(N):
        one += one_look(d)
        two += g._in_its_end(d)
    print(f"alive ({p.poll() is None}), hands on every {us} us, {N} times: one look wrongly said 'in its end' {one}, two that agree {two}", flush=True)
    p.kill()
    p.wait()

GATE = ROOT / "chess_anti_engine/utils/gpu_gate.py"
LOOP = "    before = look()\n    for _ in range(5):\n        now = look()\n        if now == before:\n            return now\n        before = now\n    return False\n"
FAULTS = [
    ("one look decides", LOOP, "    return look()\n"),
    ("the second look decides", LOOP, "    look()\n    return look()\n"),
    ("either look is enough", "        if now == before:\n            return now\n", "        if now or before:\n            return True\n"),
    ("without agreement it is an end", LOOP, LOOP.replace("    return False\n", "    return True\n")),
    ("only two looks at the most", "    for _ in range(5):\n        now = look()", "    for _ in range(1):\n        now = look()"),
    ("ten times the wait", "LOOK_AGAIN_S = 3.0", "LOOK_AGAIN_S = 30.0"),
    ("two seconds", "LOOK_AGAIN_S = 3.0", "LOOK_AGAIN_S = 2.0"),
]
was = GATE.read_text()


def tests() -> tuple[int, list[str]]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "-p", "no:cacheprovider", "tests/test_gpu_gate_zombie.py"], cwd=ROOT, capture_output=True, text=True, check=False, timeout=300)
    return r.returncode, [x.split("::")[-1][:120] for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]


print("NO FAULT", tests(), flush=True)
for name, old, new in FAULTS:
    try:
        assert was.count(old) == 1, (name, was.count(old))
        GATE.write_text(was.replace(old, new))
        code, failed = tests()
        print(f"{'SEEN' if code == 1 else f'NOT SEEN ({code})'}: {name} | {failed[:3]}", flush=True)
    finally:
        GATE.write_text(was)
