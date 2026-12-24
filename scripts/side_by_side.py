"""side_by_side.py: one run trains one to four nets at the same time, each in a process of its own.

A trainer keeps one Python thread busy and leaves most of the card idle, so the nets of an experiment can train beside each other.
They stay ONE run: this program passes the GPU gate once and starts the trainers as its children, which pass by its pid
("OK inherited", :mod:`chess_anti_engine.utils.gpu_gate`). Every other launch is refused as long as one of them lives.

    <python> -IBu scripts/side_by_side.py --net ours_2=7000 --net bt6_1=9000 -- <tool.py> train --arm {net} --device cuda ...

``{net}`` in the tool's arguments becomes each net's name. The number is the GPU memory (MiB) that torch may reserve in that
trainer; ``CONTEXT_MIB`` a trainer comes on top. The tool needs no change: its process sets the limit, then runs it as ``__main__``.

* **Memory.** The run does not start unless the card's free memory covers all limits, the contexts and ``--reserve-mib``. A trainer
  that asks for more than its limit gets torch's out-of-memory error itself, long before the card is full.
* **A trainer that fails does not stop the others.** They train to their end, and the exit code says that one failed.
* **TERM or INT** goes to all trainers; what is left after ``STOP_SECONDS`` is killed. A log that can no longer be written ends the run
  in the same way. A trainer dies with this program, also when this program is killed outright: none stays on the GPU without an owner.
* **One log.** Every line of a trainer comes out here with its name before it, ``ours_2| ...``. Its last line says how much memory torch
  reserved at the most.

Exit codes: 0 every trainer returned 0; 8 the GPU gate refused; 9 none failed and at least one returned 9 (stopped by HOLD or STOP);
2 usage; 1 anything else.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import runpy
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.gpu_gate import EXIT_REFUSED, require_gpu_idle

ROOT = str(Path(__file__).resolve().parents[1])
# Without gate and limit a tool must not find the card; torch looks for one through the driver unless the second name is set.
NO_CARD = {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_NVML_BASED_CUDA_CHECK": "1"}
MAX_NETS = 4
CONTEXT_MIB = 1024     # a CUDA process outside torch's allocator: context, kernels, handles
RESERVE_MIB = 2048     # stays free for the desktop
STOP_SECONDS = 45      # the drivers kill what is left 60 s after their own TERM
EXIT_STOPPED = 9
CARD_EVERY = 30.0      # seconds between two readings of the card's memory
PR_SET_PDEATHSIG = 1
ONE_LINE = threading.Lock()
LOST: list[str] = []


def write_line(line: str) -> None:
    """One write a line, and one at a time: the log is read line by line, and every trainer's lines come from a thread of their own.
    A log that cannot be written (full disk, closed pipe) raises nothing here: ``LOST`` says so, and the owner ends the run."""
    with ONE_LINE:
        if LOST:
            return
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except (OSError, ValueError) as exc:
            LOST.append(repr(exc))
            sys.stdout = Path(os.devnull).open("w")  # noqa: SIM115 - else Python tries the lost one again at its end and changes the exit code


def say(**record: Any) -> None:
    write_line(json.dumps({"at": time.strftime("%F %T"), "side_by_side": record.pop("event"), **record}))


def card_mib(field: str) -> int:
    """``memory.free`` or ``memory.used`` of the card in MiB."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         timeout=20, check=True).stdout.split()
    if len(out) != 1:
        raise RuntimeError(f"nvidia-smi names {len(out)} cards; this program knows one")
    return int(out[0])


def refuse_overdraft(limits: dict[str, int], reserve: int, free: int) -> int:
    """The memory that the run may take; SystemExit when the card does not have it free."""
    need = sum(limits.values()) + CONTEXT_MIB * len(limits)
    if need + reserve > free:
        raise SystemExit(f"side_by_side: {len(limits)} nets may take {need} MiB and {reserve} MiB must stay free, "
                         f"but only {free} MiB of the card are free: not started")
    return need


# ---------------------------------------------------------------- a trainer's own process


def die_with(parent: int) -> None:
    """Have the kernel kill this process when ``parent`` dies."""
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
    if os.getppid() != parent:     # it died before the call
        raise SystemExit("side_by_side: the owner of this run is gone")


def limit_memory(limit_mib: int) -> None:
    """torch refuses this process more than ``limit_mib``; read back from torch, so that a limit it did not take is no silent one."""
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    want = limit_mib * 2**20 / total
    torch.cuda.set_per_process_memory_fraction(want, 0)
    got = torch.cuda.get_per_process_memory_fraction(0)
    if abs(got - want) > 1e-6:
        raise SystemExit(f"side_by_side: torch keeps to a memory share of {got}, not {want}")
    say(event="limit", pid=os.getpid(), limit_mib=round(got * total / 2**20), card_mib=round(total / 2**20))


def child(parent: int, limit_mib: int, device: str, command: list[str]) -> None:
    die_with(parent)
    if device != "cpu":
        passed = require_gpu_idle("side_by_side", device=device).status
        if passed != "OK inherited":
            raise SystemExit(f"side_by_side: the gate says {passed!r}: this process was not started by the owner of the run")
        limit_memory(limit_mib)
    as_started_by_itself(command)
    try:
        runpy.run_path(command[0], run_name="__main__")
    finally:
        if device != "cpu":     # what the next run's limit can be read from
            say(event="peak", reserved_mib=round(sys.modules["torch"].cuda.max_memory_reserved(0) / 2**20), limit_mib=limit_mib)


def as_started_by_itself(command: list[str]) -> None:
    """Take this program's own imports and paths away: a tool that brings its package from another checkout must get that one."""
    for name in [m for m in sys.modules if m.partition(".")[0] == "chess_anti_engine"]:
        del sys.modules[name]
    if __package__ in (None, ""):
        sys.path.remove(ROOT)
        if not sys.flags.isolated:
            sys.path[0] = str(Path(command[0]).resolve().parent)
    sys.argv = command


# ---------------------------------------------------------------- the owner


class Trainer:
    def __init__(self, net: str, limit_mib: int, device: str, command: list[str]) -> None:
        self.net, self.started, self.ended = net, time.monotonic(), None
        flags = ["-u", *(["-I"] if sys.flags.isolated else []), *(["-B"] if sys.flags.dont_write_bytecode else [])]
        # From the main thread only: the kernel's "parent" of PR_SET_PDEATHSIG is the thread that started the process.
        self.process = subprocess.Popen(
            [sys.executable, *flags, str(Path(__file__).resolve()), "--child", str(os.getpid()), "--net", f"{net}={limit_mib}",
             "--device", device, "--", *command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, **NO_CARD} if device == "cpu" else None)
        self._lines = threading.Thread(target=self._pass_on, daemon=True)
        self._lines.start()

    def _pass_on(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:      # to its end, also when the log is lost: a full pipe would hold the trainer on the card
            write_line(f"{self.net}| {line.decode(errors='replace').rstrip()}")

    def finished(self) -> bool:
        """Whether it has ended; its end is said once, after its last lines."""
        if self.ended is None and (rc := self.process.poll()) is not None:
            self._lines.join(timeout=5)      # not for ever: a process that it left behind may hold the pipe
            self.ended = rc
            say(event="ended", net=self.net, rc=rc, wall_seconds=round(time.monotonic() - self.started, 1))
        return self.ended is not None


def own(limits: dict[str, int], reserve: int, device: str, command: list[str]) -> int:
    allowed = peak = None
    if device != "cpu":
        # A pass that this process inherited or that was forced says nothing about who else is on the card.
        gate = require_gpu_idle("side_by_side", device=device)
        if gate.status != "OK":
            print(f"side_by_side: the gate says {gate.status!r}, and this run needs a plain OK of its own", file=sys.stderr, flush=True)
            return EXIT_REFUSED
        allowed = refuse_overdraft(limits, reserve, card_mib("memory.free"))
    stop: list[int] = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda number, _frame: stop.append(number))
    trainers: list[Trainer] = []
    for net, limit in limits.items():
        if not stop:
            trainers.append(Trainer(net, limit, device, [a.replace("{net}", net) for a in command]))
            say(event="started", net=net, pid=trainers[-1].process.pid, limit_mib=limit)
    told = read = 0.0
    while [t for t in trainers if not t.finished()]:     # a list: every one that has ended says so
        now = time.monotonic()
        if LOST and not stop:
            stop.append(signal.SIGTERM)      # nobody would see how it went
        if stop and not told:
            told = now
            say(event="stopping", signal=stop[0])
            for t in trainers:
                t.process.terminate()
        if told and now - told > STOP_SECONDS:
            for t in trainers:
                t.process.kill()
        if device != "cpu" and now - read > CARD_EVERY:
            read = now
            try:
                peak = max(peak or 0, card_mib("memory.used"))
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                say(event="card", unread=str(exc)[:200])
        time.sleep(0.2)
    codes = {t.net: t.ended for t in trainers}
    failed = stop or any(rc not in (0, EXIT_STOPPED) for rc in codes.values())
    rc = 1 if failed else max(rc or 0 for rc in codes.values())
    say(event="done", rc=rc, nets=codes, allowed_mib=allowed, card_used_peak_mib=peak)
    return rc


def net_and_limit(text: str) -> tuple[str, int]:
    if not (m := re.fullmatch(r"([A-Za-z0-9][\w.-]*)=([1-9][0-9]{2,5})", text)):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=MIB")
    return m[1], int(m[2])


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="side_by_side.py", description=(__doc__ or "").split("\n", 1)[0])
    p.add_argument("--net", action="append", required=True, type=net_and_limit, metavar="NAME=MIB",
                   help=f"a net and the GPU memory torch may reserve for it; one to {MAX_NETS} times")
    p.add_argument("--reserve-mib", type=int, default=RESERVE_MIB, help="GPU memory that must stay free (default %(default)s)")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: no gate, no memory limit, and the tools see no card (tests)")
    p.add_argument("--child", type=int, metavar="PID", help=argparse.SUPPRESS)
    own_args, command = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    a = p.parse_args(own_args)
    limits = dict(a.net)
    if not command or not Path(command[0]).is_file():
        p.error("the tool that trains a net must follow --")
    if a.child is not None:
        child(a.child, a.net[0][1], a.device, command)
        return 0
    if len(limits) != len(a.net) or len(limits) > MAX_NETS:
        p.error(f"one to {MAX_NETS} nets of different names")
    if not any("{net}" in x for x in command[1:]):
        p.error("no {net} in the tool's arguments: all trainers would train the same net")
    if a.reserve_mib < 0:
        p.error("--reserve-mib must not be negative")
    if a.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        # The gate of another launch reads the environment that a process was started with: start once more, with the card hidden.
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], {**os.environ, **NO_CARD})
    return own(limits, a.reserve_mib, a.device, command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
