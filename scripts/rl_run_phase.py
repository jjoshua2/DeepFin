"""One admitted, supervised GPU job of a run that is described by a table: the identity collect or one generation of one line.

Started only by scripts/run_control.py. VN's child (scripts/rl_vn_phase.py) with the checks and the audit of the run's table: each
invocation passes a fresh full GPU gate before torch is imported, and a generation whose own settings, collect or train check
rejects its output writes ``invalid.json`` and exits 12. In a run whose table has a ``block``, the block's conductor
(scripts/rl_run_block.py) starts the generations for the supervisor, and they inherit its pass.

As VP's child it may start beside foreign GPU processes while the owner allows it (``OK shared``, chess_anti_engine/utils/gpu_gate.py),
and with ``--own-gpu`` it does not ask to. The memory it asks for is the start record's. The ``RUN_GPU`` line says what the gate saw.

With ``block.players_ahead`` the conductor starts it while the generation before it still learns (``goes_ahead``). Then it passes the gate, loads the
processes of its collect and waits. Its turn comes when that generation is sealed and checked: from there on it is the job that it would be if it
started then, with the same checks in the same order, and its collect hands the net to processes that have loaded in place of starting them.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import os
import socket
import sys
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.gpu_gate import (
    ENV_ALLOW,
    ENV_PASSED,
    ENV_TEST,
    require_gpu_idle,
)
from scripts import rl_vn_phase, run_block, run_checks
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read, sha

if TYPE_CHECKING:
    from chess_anti_engine.simple_rl.players_ahead import Crew


def gate(run: Path, share: bool = True, identity: bool = False) -> None:
    """VP's admission under this tool's name and markers. ``share``: False asks for the card alone. ``identity``: for the identity collect,
    which may need more memory than the run's own generations. A generation inside a block (scripts/run_block.py) inherits the pass of its
    parent, the block's conductor, which has written what was seen of the card."""
    require("torch" not in sys.modules, "torch already imported")
    start, passed = read(run / "start.json"), os.environ.get(ENV_PASSED)
    inside = "block" in start and passed is not None and not identity
    require(not {ENV_ALLOW, ENV_TEST}.intersection(os.environ) and (passed is None or inside), "fresh GPU check required")
    need = start["shared_need_mib"] if share else None
    if need is not None and identity:
        need = max(need, run_checks.IDENTITY_NEED_MIB)
    try:
        result = require_gpu_idle("rl_run_phase", device="cuda", shared_need_mib=need)
    except SystemExit as exc:
        if exc.code == 8:
            print("RUN_GATE_REFUSED", flush=True)
        raise
    if passed is not None:
        require(result.status == "OK inherited" and passed.split(":")[:2] == [str(os.getppid()), run_block.TOOL], "not the pass of the block's conductor")
    else:
        require(result.status in run_checks.Checks.GATE_PASSES, "fresh GPU admission required")
        print("RUN_GPU " + json.dumps({"status": result.status, **result.readings}, sort_keys=True), flush=True)
    print("RUN_ADMITTED", flush=True)


def its_turn(link: socket.socket) -> str:
    """The log in which a job that was started ahead goes on, when its conductor says so. The end of the link is the end of the job."""
    said = b""
    while not said.endswith(b"\n"):
        more = link.recv(4096)
        if not more:
            raise SystemExit("the conductor has ended the block")
        said += more
    return json.loads(said)["log"]


@contextlib.contextmanager
def goes_ahead(run: Path, checks: run_checks.Checks, fd: int) -> Generator[Crew | None]:
    """The part of a job before its turn, when it was started ahead; ``fd``: its link to the conductor. It gives the processes of the job's collect, which have
    loaded, or None, and the log says why.

    It reads nothing of the generation before its own but the sealed collect, whose settings, positions and net the processes load with. None of the job's
    checks is made here, and none is left out later."""
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(int(os.environ[ENV_PASSED].partition(":")[0]))  # whatever ends the conductor ends this process
    link = socket.socket(fileno=fd)
    link.set_inheritable(False)
    said = {k: sys.argv[sys.argv.index(k) + 1] for k in ("--start-sha", "--line", "--generation")}
    require(sha(run / "start.json") == said["--start-sha"] and "players_ahead" in read(run / "start.json"), "this run lets no players load ahead")
    gate(run, "--own-gpu" not in sys.argv)
    from chess_anti_engine.simple_rl import compiled_forward
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from chess_anti_engine.simple_rl.players_ahead import Crew, writes_to

    before = checks.phase(run, said["--line"], int(said["--generation"]) - 1)
    settings, crew, why = CollectSettings(**before.collect), None, None
    if settings.forward_form != compiled_forward.MODULE:  # its programs' folder is emptied only by a collect of which nobody has loaded them
        why = compiled_forward.why_fill(before.loop / compiled_forward.CACHE)
    if why is None:
        crew = Crew.of(before.d / "collect", before.g, before.prev / "train/model_avg.pt", settings)
    with crew or contextlib.nullcontext():
        for name in ("learn", "read_ahead"):  # what the job itself will need
            importlib.import_module(f"chess_anti_engine.simple_rl.{name}")
        log = its_turn(link)
        if crew is None:
            why = f"the compiled programs are due to be made anew: {why}"
        elif (why := crew.lost()) is not None:
            crew.end()
            crew = None
        sys.stdout.flush()
        said = os.pread(1, 1 << 20, 0)  # what it and its players said before its turn, in the conductor's file
        writes_to(log)
        os.write(1, said + f"RUN_AHEAD {json.dumps({'why': why} if crew is None else crew.says(log), sort_keys=True)}\n".encode())  # all or none
        yield crew


def main() -> int:
    require("--run" in sys.argv[:-1], "no --run")
    run = Path(sys.argv[sys.argv.index("--run") + 1])
    checks, fd = run_checks.of_run(run), os.environ.pop(run_block.LINK, None)
    if fd is not None:
        with goes_ahead(run, checks, int(fd)) as crew:
            return rl_vn_phase.main(checks, checks.phase, lambda share=True: None, __doc__, exit_after_receipt=True, crew=crew)
    admit = functools.partial(gate, run, **({"identity": True} if "identity" in sys.argv[1:] else {}))
    return rl_vn_phase.main(checks, checks.phase, admit, __doc__, exit_after_receipt=True)


if __name__ == "__main__":
    sys.exit(main())
