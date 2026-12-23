"""The parallel audit of a resume (scripts/run_ahead.py): the tiny run of a table (tests/run_tiny.py), audited by real processes. Each process
enters the tiny run's replacements by itself, from the file that ``RUN_TINY`` names. No GPU, and no signal but to a process that a test started."""

from __future__ import annotations

import contextlib
import gc
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator, Iterator
from concurrent.futures import Future
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import run_ahead, run_checks, run_close, run_control, run_table, vm_control, vn_control, vo_search, vp_control, vp_proofs
from scripts import vp_values as v
from scripts.tied_prepare import read, sha, write
from scripts.vm_control import EXIT_PAUSED, Interrupted
from tests import run_tiny as rt
from tests import vp_tiny

ROOT = Path(__file__).resolve().parents[1]
AUDIT, VALUES = run_ahead.audit, run_ahead.values


# ── What the processes run ─────────────────────────────────────────────────


@contextlib.contextmanager
def tiny(told: dict) -> Generator[None]:
    with vp_tiny.replaced(), patch.object(v, "DRIFT_PROBE", told["probe"]), patch.object(run_table, "N_MIN", 1), \
            patch.object(run_table, "load", lambda _name: told["table"]):
        yield


def _told() -> dict:
    return json.loads(Path(os.environ["RUN_TINY"]).read_text())


def audit(run: Path, line: str, g: int) -> dict:
    told, label = _told(), f"{line}-{g}"
    seen = Path(told["seen"])
    seen.joinpath(label).write_text(str(os.getpid()))
    if told.get("dies") == label:
        os._exit(7)
    if label in told.get("after", {}):  # answers later than that one
        until = time.monotonic() + 120
        while not (seen / f"answered {told['after'][label]}").exists():
            assert time.monotonic() < until, "the other did not answer"
            time.sleep(0.05)
    try:
        with tiny(told):
            return AUDIT(run, line, g)
    finally:
        seen.joinpath(f"answered {label}").touch()


def values(run: Path, line: str, g: int) -> Any:
    told = _told()
    Path(told["seen"]).joinpath(f"values {line}-{g}").write_text(str(os.getpid()))
    with tiny(told):
        return VALUES(run, line, g)


def surroundings(_run: Path, _line: str, g: int) -> tuple:
    time.sleep(0.2 * g)
    return os.environ["CUDA_VISIBLE_DEVICES"], os.getpid()


def threads(_run: Path, _line: str, _g: int) -> tuple:
    import torch

    return torch.get_num_threads(), os.environ["OPENBLAS_NUM_THREADS"], signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def holds_a_device(_run: Path, _line: str, _g: int) -> None:
    run_ahead.DEVICES = ("/dev/null",)
    os.open("/dev/null", os.O_RDONLY)


class TwoWords(ValueError):
    """An exception that cannot be made again from its text, as a process hands it over."""

    def __init__(self, one: str, two: str) -> None:
        super().__init__(f"{one} {two}")


def raises(_run: Path, line: str, _g: int) -> None:
    raise {"A": ValueError("a refusal"), "B": TwoWords("a", "refusal"), "C": KeyError("lost")}[line]


# ── The tiny run ───────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def vp(tmp_path_factory) -> Iterator[SimpleNamespace]:
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as made:
        yield made


def _asks(root: Path, vp: SimpleNamespace, table: dict, mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the processes of a run of this table are told, and two of them."""
    told = {"table": table, "probe": vp.probe, "seen": str(root / "seen")}
    (root / "seen").mkdir()
    (root / "told.json").write_text(json.dumps(told))
    mp.setenv("RUN_TINY", str(root / "told.json"))
    mp.setenv(run_ahead.SETTING, "2")
    return told


@pytest.fixture(scope="module")
def sealed(vp, tmp_path_factory) -> Iterator[SimpleNamespace]:
    """A run after VP's line A, whose supervisor is lost in E-5: C-5, C-6 and D-5 are sealed."""
    root = tmp_path_factory.mktemp("ahead").resolve()
    with pytest.MonkeyPatch.context() as mp:
        told = _asks(root, vp, rt.after_a(vp.probe, n=(2, 1, 1)), mp)
        with tiny(told), rt.Walk(root / "run", told["table"], vp.run, lost=("E-5",)) as run, pytest.raises(vp_tiny.SupervisorLost):
            run.start()
        assert run.launched == ["I", "C-5", "C-6", "D-5", "E-5"]
        yield SimpleNamespace(walk=run, run=run.run, told=told, file=root / "told.json", seen=root / "seen")


@pytest.fixture
def tells(sealed, monkeypatch) -> Iterator[Any]:
    """The processes run this file's functions. Returns a way to tell them more."""
    monkeypatch.setattr(run_ahead, "audit", audit)
    monkeypatch.setattr(run_ahead, "values", values)
    for q in sealed.seen.iterdir():
        q.unlink()

    def tell(**more: Any) -> None:
        sealed.file.write_text(json.dumps({**sealed.told, **more}))

    with tiny(sealed.told), sealed.walk:
        yield tell
    tell()


def _walk(sealed: SimpleNamespace, *, parallel: bool, pause: str = "a job would start") -> tuple[str, list[str]]:
    """The walk over what is sealed, up to the first job that would start or another ``pause``: (the rows and the drift readings, the order of
    the reports)."""
    said: list[str] = []
    results: dict[str, list[dict]] = {x: [] for x in sealed.told["table"]["lines"]}

    class Look(sealed.walk.command.Run):
        def parallel(self) -> bool:
            return parallel

        def begun(self) -> dict[str, list[dict]]:
            return results

        def job(self, index: int) -> int | None:
            if self.plan[index]["label"] == "E-5":
                self.end_ahead()
                raise Interrupted("a job would start")
            return super().job(index)

        def report(self, spec: dict, out: dict) -> None:
            said.append(spec["label"] + " rejected" * ("rejected" in out))

    run = Look(read(sealed.run / "start.json"), True)
    with pytest.raises(Interrupted, match=pause):
        run.finish()
    return json.dumps([results, run.drift]), said


# ── The walk ───────────────────────────────────────────────────────────────


@pytest.mark.usefixtures("tells")
def test_the_rows_and_their_order_are_those_of_the_walk_by_itself(sealed, capsys, monkeypatch):
    own: list[str] = []  # what the walk's own process works out
    for name in ("audit", "values"):
        monkeypatch.setattr(vp_control.Run, name, lambda self, *a, name=name, real=getattr(vp_control.Run, name): own.append(name) or real(self, *a))
    alone = _walk(sealed, parallel=False)
    assert (own.count("audit"), own.count("values")) == (3, 3)
    own.clear()
    assert not list(sealed.seen.iterdir())
    assert "sealed generations with" not in capsys.readouterr().out
    assert _walk(sealed, parallel=True) == alone
    assert own == []
    assert alone[1] == ["I", "C-5", "C-6", "D-5"]
    # every row, and every net of the control whose value drift is read, its fork's too
    made = {q.name: q.read_text() for q in sealed.seen.iterdir() if not q.name.startswith("answered")}
    assert made.keys() == {"C-5", "C-6", "D-5", "values C-4", "values C-5", "values C-6"}
    assert str(os.getpid()) not in made.values()  # all of it came from the processes
    said = capsys.readouterr().out
    assert "auditing 3 sealed generations with 2 processes" in said
    assert "all its processes have ended" in said


@pytest.mark.usefixtures("tells")
@pytest.mark.parametrize("label", ["C-6", "D-5"])
def test_a_damaged_generation_is_refused_as_the_walk_by_itself_refuses_it(sealed, label):
    line, _, g = label.partition("-")
    path = sealed.run / line / f"loop/gen_{int(g):04d}/collect/games.jsonl"
    held, why = path.read_bytes(), []
    path.write_bytes(held + b"\n")
    try:
        for parallel in (False, True):
            with pytest.raises(vm_control.Stopped) as exc:
                _walk(sealed, parallel=parallel)
            why.append(str(exc.value))
    finally:
        path.write_bytes(held)
    assert why[0] == why[1]
    assert why[0].startswith(f"{label}: ")


def test_of_two_damaged_generations_the_first_of_the_plan_is_refused_also_when_the_later_one_answers_first(sealed, tells):
    tells(after={"C-6": "D-5"})
    paths = [sealed.run / x / "collect/games.jsonl" for x in ("C/loop/gen_0006", "D/loop/gen_0005")]
    held, why = [p.read_bytes() for p in paths], []
    for p, x in zip(paths, held, strict=True):
        p.write_bytes(x + b"\n")
    try:
        for parallel in (False, True):
            with pytest.raises(vm_control.Stopped) as exc:
                _walk(sealed, parallel=parallel)
            why.append(str(exc.value))
    finally:
        for p, x in zip(paths, held, strict=True):
            p.write_bytes(x)
    assert why[0] == why[1]
    assert why[0].startswith("C-6: ")
    assert (sealed.seen / "answered D-5").exists()
    assert not multiprocessing.active_children()


@pytest.mark.usefixtures("tells")
@pytest.mark.parametrize("why", ["signal", "marker"])
def test_a_signal_or_a_marker_pauses_the_walk_while_it_waits(sealed, monkeypatch, why):
    if why == "signal":
        monkeypatch.setattr(vn_control, "_signals", [15])
    else:
        (sealed.run / "PAUSE").touch()
    try:
        assert _walk(sealed, parallel=True, pause=f"^{why}, during the parallel audit$")[1] == ["I"]
    finally:
        (sealed.run / "PAUSE").unlink(missing_ok=True)
    assert not multiprocessing.active_children()


@pytest.mark.usefixtures("tells")
def test_with_too_little_memory_for_a_job_the_walk_audits_by_itself(sealed, monkeypatch, capsys):
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: vn_control.MEMORY_KIB - 1)
    monkeypatch.setattr(run_ahead, "Ahead", lambda *a: pytest.fail("a process was started"))
    assert _walk(sealed, parallel=True)[1] == ["I", "C-5", "C-6", "D-5"]
    assert "too little memory for a parallel audit" in capsys.readouterr().out


@pytest.mark.usefixtures("tells")
def test_the_work_is_queued_in_the_order_in_which_the_walk_asks_for_it(sealed, monkeypatch):
    asked: list[str] = []

    def ahead(_run: Path, work: list, _count: int, _stop: Any) -> None:
        asked.extend(f"{f.__name__} {line}-{g}" for f, line, g in work)
        raise Interrupted("seen")

    monkeypatch.setattr(run_ahead, "Ahead", ahead)
    _walk(sealed, parallel=True, pause="seen")
    assert asked == ["audit C-5", "values C-4", "values C-5", "audit C-6", "values C-6", "audit D-5"]


def test_a_process_that_dies_refuses_the_resume_and_skips_nothing(sealed, tells, capsys):
    tells(dies="C-6")
    before, launched = len(vm_control.attempts(sealed.run)), list(sealed.walk.launched)
    assert sealed.walk.resume() == EXIT_PAUSED
    assert "a process of the parallel audit died" in capsys.readouterr().out
    assert sealed.walk.launched == launched
    assert not (sealed.run / "stopped.json").exists()
    assert len(vm_control.attempts(sealed.run)) == before + 1
    assert not multiprocessing.active_children()
    gc.collect()  # the refusal's traceback holds this supervisor's lock file open: here the next one lives in the same process


@pytest.mark.usefixtures("tells")
def test_with_one_process_the_walk_audits_by_itself(sealed, monkeypatch):
    monkeypatch.setenv(run_ahead.SETTING, "1")
    monkeypatch.setattr(run_ahead, "Ahead", lambda *a: pytest.fail("a process was started"))
    assert _walk(sealed, parallel=True)[1] == ["I", "C-5", "C-6", "D-5"]


def test_the_two_proofs_that_need_the_visits_read_them_once(sealed, monkeypatch):
    reads: list[Path] = []
    real = vo_search._visits
    monkeypatch.setattr(vo_search, "_visits", lambda shard: reads.append(shard) or real(shard))
    collect = sealed.run / "C/loop/gen_0005/collect"
    with tiny(sealed.told):
        run_checks.of_run(sealed.run).check_generation(sealed.run, "C", 5)
    assert sorted(reads) == vp_proofs._shards(collect)
    roots = [real(x) for x in vp_proofs._shards(collect)]
    lax: Any = SimpleNamespace(FULL_VISITS_MIN=0.0)
    assert vp_proofs.visits_shown("C", collect, 100, lax, roots) == vp_proofs.visits_shown("C", collect, 100, lax)


@pytest.mark.usefixtures("tells")
def test_a_resume_ends_every_process_before_its_first_job(sealed, monkeypatch):
    """The last test over this run: it goes on to its end. Only the start of a child below the table's own ``launch`` is replaced."""
    pools: list[run_ahead.Ahead] = []
    seen: list[tuple] = []
    real, start = run_ahead.Ahead, sealed.walk.launch
    monkeypatch.setattr(run_ahead, "Ahead", lambda *a: pools.append(real(*a)) or pools[-1])

    def launch(si: dict, request: dict, *a: Any) -> dict:
        seen.append((request["label"], multiprocessing.active_children(), [p for p in pools[0].pids if Path(f"/proc/{p}").exists()]))
        return start(si, request, *a)

    monkeypatch.setattr(sealed.walk, "launch", launch)
    assert sealed.walk.resume() == 0
    assert seen == [("E-5", [], [])]
    assert len(pools) == 1
    assert len(pools[0].pids) == 2
    monkeypatch.setattr(run_ahead, "Ahead", lambda *a: pytest.fail("the offline recount is the walk by itself"))
    assert sealed.walk.recount()["continue_from"].keys() == {"C", "D", "E"}


def test_a_link_is_audited_by_the_processes_waits_without_them_and_keeps_the_entry_of_its_close(vp, tmp_path, monkeypatch, capsys):
    """A link of a chain with A-5 and A-6 sealed: both resumes work these out in the processes. The first one meets the line's HOLD, and
    waits with none of them left. A-7 fails twice, the link is closed, and its end record says so."""
    root, seen, held = tmp_path.resolve(), tmp_path / "seen", []
    own: list[str] = []  # what the walk audits itself
    alone = vp_control.Run.audit
    monkeypatch.setattr(vp_control.Run, "audit", lambda self, spec: own.append(spec["label"]) or alone(self, spec))
    told = _asks(root, vp, rt.a_chain(vp.probe, n=3), monkeypatch)
    monkeypatch.setattr(run_ahead, "audit", audit)
    monkeypatch.setattr(run_ahead, "values", values)

    def child(run: Path, line: str, g: int) -> tuple[int, str]:
        if g < 7:
            return vp_tiny.produce(run, line, g, rt._child, run_control.PHASE)
        (run / line / "loop/gen_0007/collect").mkdir(parents=True)
        return 1, "[simple_rl] stamp collect_first_move generation=7 mono_ns=1 wall_ns=1 pid=1 proc=0/1\nRuntimeError: made up\n"

    def says(_self: Any, _ns: int, _first: bool, text: str) -> None:
        held.append((text, multiprocessing.active_children()))
        marker.unlink()

    with tiny(told), rt.Walk(root, told["table"], vp.run, lost=("A-7",), child=child, link=1) as w:
        marker = root / f"{told['table']['name']}-HOLD"
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        gc.collect()  # the lost supervisor's lock file
        assert own == ["A-5", "A-6"]  # as they were made
        assert not list(seen.iterdir())
        marker.touch()
        with patch.object(run_control.Run, "says", says):
            assert w.resume() == EXIT_PAUSED
        assert held == [(f"{marker.name} lies beside the run; A-7 starts when it is gone", [])]
        pids = {q.name: q.read_text() for q in seen.iterdir() if q.name in ("A-5", "A-6")}
        assert pids.keys() == {"A-5", "A-6"}
        assert str(os.getpid()) not in pids.values()
        assert w.resume() == vm_control.EXIT_STOPPED
        assert capsys.readouterr().out.count("auditing 2 sealed generations with 2 processes") == 2
        assert own == ["A-5", "A-6"]  # and by neither resume
        permit, stop = root / "close.json", w.run / "stopped.json"
        write(permit, {"run": str(w.run), "cause": "failures", "stopped_sha256": sha(stop), "revision": "f" * 40, "amendment": None})
        assert run_close.close(w.a, sha(w.run / "start.json"), permit, sha(permit), w.command.Run) == 0
    end = read(w.run / "end.json")
    assert [r["generation"] for r in end["generations"]["A"]] == [5, 6]
    assert (end["closed"]["last"], end["closed"]["cause"]) == (6, "failures")
    assert not multiprocessing.active_children()


# ── The processes ──────────────────────────────────────────────────────────


def test_the_processes_see_no_gpu_and_are_others(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    pool = run_ahead.Ahead(tmp_path, [(surroundings, "A", g) for g in (1, 2, 3)], 2)
    seen = [pool.take(surroundings, "A", g) for g in (3, 1, 2)]
    assert {x[0] for x in seen} == {""}
    assert {x[1] for x in seen} <= set(pool.pids)
    assert os.getpid() not in pool.pids
    pool.close()
    assert not [p for p in pool.pids if Path(f"/proc/{p}").exists()]


def test_what_a_process_raises_is_raised_in_the_walk(tmp_path):
    pool = run_ahead.Ahead(tmp_path, [(raises, x, 1) for x in "ABC"], 1)
    for line, kind, text in (("A", ValueError, "a refusal"), ("B", ValueError, "a refusal"), ("C", KeyError, "'lost'")):
        with pytest.raises(kind) as exc:
            pool.take(raises, line, 1)
        assert str(exc.value) == text
    pool.close()


def test_a_process_computes_with_one_thread_and_leaves_an_interrupt_to_the_supervisor(tmp_path, monkeypatch):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # torch follows the last before the first
        monkeypatch.setenv(name, "3")
    pool = run_ahead.Ahead(tmp_path, [(threads, "A", 1)], 1)
    assert pool.take(threads, "A", 1) == (1, "1", True)
    pool.close()


def test_a_process_that_cannot_start_is_a_pause_and_leaves_none_behind(tmp_path, monkeypatch):
    real, started = BaseProcess.start, []

    def start(process: Any) -> None:
        if started:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        real(process)
        started.append(process.pid)

    monkeypatch.setattr(BaseProcess, "start", start)
    began = time.monotonic()
    with pytest.raises(Interrupted, match=r"a process of the parallel audit cannot be started \(\[Errno 11\] Resource temporarily unavailable\)"):
        run_ahead.Ahead(tmp_path, [(surroundings, "A", g) for g in (600, 601, 602)], 2)
    assert len(started) == 1
    assert not multiprocessing.active_children()
    assert not Path(f"/proc/{started[0]}").exists()
    assert time.monotonic() - began < 60


def test_a_process_that_hangs_is_a_pause_that_names_its_work(tmp_path, monkeypatch):
    pool = run_ahead.Ahead(tmp_path, [(surroundings, "A", g) for g in (0, 600)], 1)
    assert pool.take(surroundings, "A", 0)
    assert pool.heard > pool.began  # the time counts from the last answer
    monkeypatch.setattr(run_ahead, "SILENT_S", 0.5)
    with pytest.raises(Interrupted, match=r"no answer from the parallel audit for .* at work on A-600: "):
        pool.take(surroundings, "A", 600)
    pool.close()
    assert not [p for p in pool.pids if Path(f"/proc/{p}").exists()]


def test_a_process_reports_the_devices_that_it_has_open(tmp_path):
    """/dev/null stands for a GPU here, in the process that opens it."""
    pool = run_ahead.Ahead(tmp_path, [(holds_a_device, "A", 1)], 1)
    with pytest.raises(Interrupted, match=r"^A-1: a process of the parallel audit holds \['/dev/null'\]$"):
        pool.take(holds_a_device, "A", 1)
    pool.close()


def test_an_open_gpu_device_or_a_process_that_stays_starts_no_job(tmp_path, monkeypatch):
    """Both are pauses: they say nothing about the run."""
    (tmp_path / "fd").mkdir()
    for i, target in enumerate(("/dev/null", "/dev/dxg", "/dev/nvidia0", "/dev/nvidia0", "/tmp/dev/dxg")):
        (tmp_path / f"fd/{i}").symlink_to(target)
    assert run_ahead.held(tmp_path / "fd") == ["/dev/dxg", "/dev/nvidia0"]
    pool = run_ahead.Ahead(tmp_path, [(surroundings, "A", 0)], 1)
    pool.asked[surroundings, "A", 0] = done = Future()
    done.set_result((True, {}, ["/dev/dxg"]))
    with pytest.raises(Interrupted, match=r"holds \['/dev/dxg'\]"):
        pool.take(surroundings, "A", 0)
    pool.pids.append(os.getpid())  # one that has not ended
    monkeypatch.setattr(run_ahead, "END_S", 0.5)
    with pytest.raises(Interrupted, match="are still there: no job starts beside them"):
        pool.close()


@pytest.mark.parametrize(("said", "count"), [(None, 8), ("8", 8), ("1", 1), ("9", None), ("0", None), ("-1", None), ("two", None), ("", None)])
def test_the_number_of_processes_is_a_setting_with_a_ceiling(sealed, monkeypatch, said, count):
    if said is None:
        monkeypatch.delenv(run_ahead.SETTING)
    else:
        monkeypatch.setenv(run_ahead.SETTING, said)
    if count is not None:
        assert run_ahead.processes() == count
        return
    with pytest.raises(ValueError, match=r"RUN_AUDIT_PROCESSES is '.*', and must be 1 to 8"), tiny(sealed.told), sealed.walk:
        pytest.fail("the authorization took it")


def test_the_processes_end_with_a_supervisor_that_is_killed(tmp_path):
    """The supervisor here is a small program that this test starts, and kills by its own handle. It finds the code as the real one does: in
    isolated mode, by a path that only its main module adds."""
    path = tmp_path / "small.py"
    path.write_text(
        f"import sys\nimport time\nfrom pathlib import Path\nif __name__ == '__main__':\n    sys.path.insert(0, {str(ROOT)!r})\n"
        "from scripts import run_ahead\nfrom tests.test_run_ahead import surroundings\n"
        "if __name__ == '__main__':\n    pool = run_ahead.Ahead(Path('.'), [(surroundings, 'A', g) for g in (0, 1, 600, 601)], 2)\n"
        "    pool.take(surroundings, 'A', 1)\n    print(*pool.pids, flush=True)\n    time.sleep(600)\n")
    with subprocess.Popen([sys.executable, "-IB", str(path)], stdout=subprocess.PIPE, text=True) as parent:
        try:
            assert parent.stdout is not None
            pids = [int(x) for x in parent.stdout.readline().split()]
            assert len(pids) == 2
            assert all(map(_runs, pids))
        finally:
            parent.kill()
    until = time.monotonic() + 20
    while (left := [p for p in pids if _runs(p)]) and time.monotonic() < until:
        time.sleep(0.1)
    assert not left


def _runs(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False
