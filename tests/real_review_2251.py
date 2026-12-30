"""A reviewer's look at pull request 2251 with real processes, on GitHub's machines only. /dev/null plays the card. Every process is a child made here and is ended by its Popen object."""
from __future__ import annotations

import collections
import contextlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from chess_anti_engine.utils import gpu_gate as g

NULL = os.stat("/dev/null").st_rdev
SELF = 4_000_000


def seams(*pids: int, slept: list[float] | None = None) -> g.Seams:
    root = Path(tempfile.mkdtemp()) / "proc"
    d = root / str(SELF)
    d.mkdir(parents=True)
    uid = os.getuid()
    (d / "status").write_text(f"Name:\tx\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nPPid:\t1\n")
    (d / "cmdline").write_bytes(b"python3\0")
    for p in pids:
        (root / str(p)).symlink_to(f"/proc/{p}")

    def sleep(s: float) -> None:
        if slept is not None:
            slept.append(s)
        time.sleep(s)
    return g.Seams(proc_root=root, uid=uid, pid=SELF, sleep=sleep, gpu_rdevs=lambda: {NULL})


def look(*pids: int) -> tuple[str | None, list[str], float]:
    named: list[str] = []
    t = time.monotonic()
    return g.still_alone(seams(*pids), asks=False, queries=named)[0], named, round(time.monotonic() - t, 2)


VICTIM = ("import sys,threading,time;f=open('/dev/null');b=bytearray(int(sys.argv[1])<<20);b[::4096]=b'x'*len(b[::4096]);"
          "[threading.Thread(target=time.sleep,args=(600,)).start() for _ in range(int(sys.argv[2]))];print('up',flush=True);time.sleep(600)")


def victim(mib: int, threads: int) -> subprocess.Popen:
    p = subprocess.Popen([sys.executable, "-c", VICTIM, str(mib), str(threads)], stdout=subprocess.PIPE)
    assert p.stdout is not None
    p.stdout.readline()
    return p


print("kernel", os.uname().release, "python", sys.version.split()[0])

# A. From the kill to the zombie: is there a moment with unreadable fds in which the process is no zombie and not in its end?
for mib, threads in ((300, 0), (300, 12), (1500, 12)):
    seen: collections.Counter[tuple] = collections.Counter()
    window = []
    for _ in range(12):
        p = victim(mib, threads)
        d = Path(f"/proc/{p.pid}")
        p.kill()
        first = last = None
        while True:
            try:
                list((d / "fd").iterdir())
                fds = "readable"
            except PermissionError:
                fds = "denied"
            except OSError as exc:
                fds = type(exc).__name__
            end, dead, state = g._in_its_end(d), g._is_zombie(d), g._proc_state(d)
            now = time.monotonic()
            if fds == "denied" and not dead:
                first, last = first or now, now
            seen[fds, f"state {state}", f"in its end {end}", f"dead {dead}"] += 1
            if dead:
                break
        window.append(0.0 if first is None or last is None else round(1000 * (last - first), 1))
        p.wait()
    print(f"A. {mib} MiB, {threads} threads more: ms of unreadable fds before the zombie {window}")
    for k, n in sorted(seen.items(), key=str):
        print("     ", n, k)

# B. The third row with a real process: a long end, and a wait made short
was = g.LOOK_AGAIN_S
g.LOOK_AGAIN_S = 0.2
for mib in (5000, 5000, 5000):
    p = victim(mib, 4)
    p.kill()
    d = Path(f"/proc/{p.pid}")
    while not g._in_its_end(d):
        pass
    print("B. a real process in a long end, wait of 0.2 s:", look(p.pid), "| dead right after:", g._is_zombie(d))
    p.wait()
g.LOOK_AGAIN_S = was

# C. One that lives and may not be looked into, holding the card
p = subprocess.Popen([sys.executable, "-c", "import ctypes,time;f=open('/dev/null');ctypes.CDLL(None).prctl(4,0,0,0,0);print('up',flush=True);time.sleep(600)"], stdout=subprocess.PIPE)
assert p.stdout is not None
p.stdout.readline()
print("C. lives, not dumpable, holds the card:", look(p.pid))
t = time.monotonic()
print("   the full check's scan:", g.probe_processes(seams(p.pid), SELF, os.getuid())[0], round(time.monotonic() - t, 2), "s")
p.kill()
p.wait()

# D. A dead main thread and a living one that holds the card
p = subprocess.Popen([sys.executable, "-c", ("import ctypes,threading,time;f=open('/dev/null');threading.Thread(target=time.sleep,args=(600,)).start();time.sleep(0.1);"
                                              "ctypes.CDLL(None).syscall(60,0)")])
while g._proc_state(Path(f"/proc/{p.pid}")) != "Z":
    time.sleep(0.01)
print("D. dead main thread, a living one holds the card:", look(p.pid))
p.kill()
p.wait()

# E. The worst that I can think of: a dead main thread, and threads that hand on to a new one and end at once. Nothing but the race of the reads could let it pass
C = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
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
(folder / "relay.c").write_text(C.replace("#include <stdio.h>", "#include <stdio.h>\n#include <stdlib.h>"))
subprocess.run(["gcc", "-O1", "-pthread", "-o", str(folder / "relay"), str(folder / "relay.c")], check=True)
for us in (0, 100, 5000):
    p = subprocess.Popen([str(folder / "relay"), str(us)])
    time.sleep(0.3)
    d = Path(f"/proc/{p.pid}")
    n = 20000
    dead = sum(g._is_zombie(d) for _ in range(n))
    end = sum(g._in_its_end(d) for _ in range(n))
    looks = collections.Counter(str(look(p.pid)[0])[:60] for _ in range(6))
    print(f"E. threads that hand on every {us} us, alive: {p.poll() is None}; of {n} looks each said wrongly 'dead' {dead} (that function is older than this change), 'in its end' {end}; six whole looks: {dict(looks)}")
    with contextlib.suppress(ProcessLookupError):
        p.kill()
    p.wait()

# F. Many at once
ps = [victim(1200, 2) for _ in range(6)]
for p in ps:
    p.kill()
g.LOOK_AGAIN_S = 0.2
print("F. six processes killed at once, wait of 0.2 s each:", look(*[p.pid for p in ps]))
g.LOOK_AGAIN_S = was
for p in ps:
    p.wait()
