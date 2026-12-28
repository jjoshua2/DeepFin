"""Phase stamps in the generation job's log (``simple_rl/phase_stamps.py``): the exact line, where the loop writes each
one and what it means, and a parser that gives a table adding up to the job's own total or refuses."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import learn, phase_stamps
from chess_anti_engine.simple_rl.phase_stamps import (
    COLLECT_PHASES, JOB_PHASES, PHASES, PREFIX, Stamp, StampError, format_stamp, parse_line, parse_stamps, phase_tables,
)
from scripts import rl_vn_phase

S = 1_000_000_000
DRIVER, ONE, TWO = 10, 11, 12
# A generation of two collect processes, seconds on the monotonic clock. Process 1 moves before process 0 is ready.
STAMPS: list[tuple[str, float, int, int | None]] = [
    ("gate_passed", 6, DRIVER, None), ("validation_passed", 8, DRIVER, None), ("collect_started", 9, DRIVER, None), ("collect_net_ready", 12, TWO, 1),
    ("collect_first_move", 13, TWO, 1), ("collect_net_ready", 14, ONE, 0), ("collect_first_move", 16, ONE, 0),
    ("collect_played", 269, DRIVER, None), ("collect_sealed", 271, DRIVER, None),
    ("trainer_build_started", 276, DRIVER, None), ("trainer_built", 278, DRIVER, None),
    ("updates_started", 282, DRIVER, None), ("first_update", 282.5, DRIVER, None), ("last_update", 313, DRIVER, None),
    ("post_train_readings", 317, DRIVER, None), ("receipt_written", 318.5, DRIVER, None)]


def _line(phase: str, t: float, pid: int, proc: int | None, g: int = 448) -> str:
    return format_stamp(Stamp(phase, g, int(t * S), 1_700_000_000 * S + int(t * S), pid, proc,
                              None if proc is None else 2))


def _log(rows: list[tuple[str, float, int, int | None]], g: int = 448) -> str:
    return "gpu_gate: rl_vn_phase: OK\nVN_ADMITTED\n" + "".join(f"{_line(*r, g)}\nother text\n" for r in rows)


def _record(log: str, begin: Any = 0, end: Any = 319 * S, label: str = "M-448") -> dict[str, Any]:
    return {"request": {"label": label}, "begin": begin, "end": end, "log": hashlib.sha256(log.encode()).hexdigest()}


def test_the_line_is_exact_and_reads_back() -> None:
    s = Stamp("collect_first_move", 12, 123_456_789, 1_766_000_000_123_456_789, 77, 3, 6)
    line = format_stamp(s)
    assert line == ("[simple_rl] stamp collect_first_move generation=12 mono_ns=123456789 "
                    "wall_ns=1766000000123456789 pid=77 proc=3/6")
    assert parse_line(line) == s
    base = "[simple_rl] stamp trainer_built generation=12 mono_ns=5 wall_ns=6"
    assert parse_line(base + " pid=7") == Stamp("trainer_built", 12, 5, 6, 7)
    assert parse_line("[simple_rl] generation 12: window rows: 4 shards") is None
    for bad in (base, base.replace("trainer_built", "lunch") + " pid=7", base + " pid=7 proc=1/2",
                base.replace("trainer_built", "collect_net_ready") + " pid=7",
                base.replace("trainer_built", "collect_net_ready") + " pid=7 proc=2/2",
                base.replace("mono_ns=5", "mono_ns=5.0") + " pid=7"):
        with pytest.raises(StampError, match="malformed"):
            parse_line(bad)
    with pytest.raises(StampError, match="does not start its line"):
        parse_line('{"glued": 1}' + line)


def test_the_table_is_a_partition_of_the_job() -> None:
    log = _log(STAMPS)
    (t,) = phase_tables(log.encode(), _record(log))
    assert [(a, b, ns / S) for a, b, ns in t.rows] == [
        ("job begin", "gate_passed", 6), ("gate_passed", "validation_passed", 2),
        ("validation_passed", "collect_started", 1),
        ("collect_started", "collect_net_ready", 3), ("collect_net_ready", "collect_first_move", 1),
        ("collect_first_move", "collect_played", 256), ("collect_played", "collect_sealed", 2),
        ("collect_sealed", "trainer_build_started", 5), ("trainer_build_started", "trainer_built", 2),
        ("trainer_built", "updates_started", 4), ("updates_started", "first_update", 0.5),
        ("first_update", "last_update", 30.5), ("last_update", "post_train_readings", 4),
        ("post_train_readings", "receipt_written", 1.5), ("receipt_written", "job end", 0.5)]
    assert (t.total_ns, t.remainder_ns) == (319 * S, 0)
    assert (t.collect_ns, t.updates_ns, t.outside_ns) == (260 * S, 31 * S, 28 * S)
    assert t.procs == ((5 * S, 7 * S), (3 * S, 4 * S))  # each process's own two stamps, paired
    # Without a record nothing outside the stamps is claimed, and the text says so.
    (bare,) = phase_tables(log.encode())
    assert (bare.total_ns, bare.remainder_ns, bare.job) == (int(312.5 * S), 0, None)
    assert "is NOT in it" in phase_stamps.format_table(bare)
    # A log of several unsupervised generations: one table each, neither expecting the supervised job's own stamps.
    run = [r for r in STAMPS if r[0] not in JOB_PHASES]
    two = _log(run, 1) + _log([(p, x + 400, pid, k) for p, x, pid, k in run], 2)
    with pytest.raises(StampError, match="no stamp for gate_passed, validation_passed, receipt_written"):  # a supervised child's log
        phase_tables(two.encode())
    two = two.replace("VN_ADMITTED\n", "")
    assert [x.generation for x in phase_tables(two.encode())] == [1, 2]


def test_players_that_began_before_the_jobs_turn_do_not_divide_it() -> None:
    """Only where the log says so (rl_run_phase.goes_ahead). They come from before the job's begin; one is slow and moves after the collect was asked for."""
    early = [(p, t - 9 if k == 1 else t - 4 if p == "collect_net_ready" else t, pid, k) for p, t, pid, k in STAMPS]  # process 1: 3 and 4 s, process 0: 10 and 12 s
    said = 'RUN_AHEAD {"loading_seconds": 9.0, "played_seconds": 4.5, "players": 2}\n'
    log = said + _log(early)
    (t,) = phase_tables(log.encode(), _record(log, begin=5 * S))
    assert [(a, b, ns / S) for a, b, ns in t.rows][:5] == [
        ("job begin", "gate_passed", 1), ("gate_passed", "validation_passed", 2), ("validation_passed", "collect_started", 1),
        ("collect_started", "collect_played", 260), ("collect_played", "collect_sealed", 2)]
    assert (t.total_ns, t.remainder_ns, t.collect_ns) == (314 * S, 0, 260 * S)
    assert t.procs == ((1 * S, 7 * S), (-6 * S, -5 * S))
    assert "its players had begun before that" in phase_stamps.format_table(t)
    assert "its players had begun before that" not in phase_stamps.format_table(phase_tables(_log(STAMPS).encode())[0])
    for other in ("", 'RUN_AHEAD {"loading_seconds": 9.0, "players": 2}\n', 'RUN_AHEAD {"why": "it begins a block"}\n', "ahead: " + said):
        with pytest.raises(StampError, match="collect_net_ready is stamped before collect_started"):
            phase_tables((other + _log(early)).encode())
    with pytest.raises(StampError, match="collect_played is stamped before collect_first_move"):
        phase_tables((said + _log([(p, 270 if (p, k) == ("collect_first_move", 1) else t, pid, k) for p, t, pid, k in early])).encode())


def test_a_stamp_that_a_log_only_quotes_is_no_stamp_of_it() -> None:
    quoted = "".join(f"ahead: {x}\n" for x in _log(STAMPS).splitlines())
    assert phase_tables((quoted + _log(STAMPS)).encode()) == phase_tables(_log(STAMPS).encode())


def _without(*names: str) -> list[tuple[str, float, int, int | None]]:
    return [r for r in STAMPS if r[0] not in names]


@pytest.mark.parametrize("phase", PHASES)
def test_a_missing_stamp_is_named(phase: str) -> None:
    with pytest.raises(StampError, match=f"no stamp for .*{phase}"):
        phase_tables(_log(_without(phase)).encode())


@pytest.mark.parametrize("n", range(1, len(STAMPS)))
def test_a_log_cut_between_stamps_is_refused(n: int) -> None:
    with pytest.raises(StampError, match="no stamp for"):
        phase_tables(_log(STAMPS[:n]).encode())


def test_two_attempts_and_other_wrong_logs_are_refused() -> None:
    def refused(match: str, log: str, record: dict[str, Any] | None = None) -> None:
        with pytest.raises(StampError, match=match):
            phase_tables(log.encode(), record)

    later = [(p, t + 1000, pid + 10, k) for p, t, pid, k in STAMPS]
    refused("stamped twice", _log(STAMPS) + _log(later))
    refused("stamped twice by process 1", _log([*STAMPS[:5], ("collect_first_move", 15, TWO, 1), *STAMPS[5:]]))
    # An attempt that ended after its collect, and one that did the rest: every stamp is there exactly once.
    refused("come from 2 processes", _log(STAMPS[:9] + later[9:]))
    refused("before", _log([(p, t - 200 if p == "updates_started" else t, pid, k) for p, t, pid, k in STAMPS]))
    refused("collect_net_ready is stamped before collect_started",  # process 0 kept from an earlier attempt
            _log([(p, 5.5 if (p, k) == ("collect_net_ready", 0) else t, pid, k) for p, t, pid, k in STAMPS]))
    refused("collect_net_ready of process 1, collect_first_move of process 1", _log([r for r in STAMPS if r[3] != 1]))
    refused("two processes",
            _log([(p, t, 99 if (p, k) == ("collect_first_move", 0) else pid, k) for p, t, pid, k in STAMPS]))
    refused("does not start its line", _log(STAMPS).replace(f"{PREFIX}trainer_built", f"x{PREFIX}trainer_built"))
    refused("ends inside a stamp", _log(STAMPS)[:-len("0\nother text\n")])
    refused("no phase stamps in this log", "gpu_gate: rl_vn_phase: OK\nVN_ADMITTED\n[simple_rl] generation 5: rows\n")
    log = _log(STAMPS)
    refused("another digest", log + "more\n", _record(log))
    refused("a recovered job", log, _record(log, begin=None))
    refused("stamps of generation", log, _record(log, label="M-447"))
    refused("outside the job record's begin and end", log, _record(log, begin=7 * S))
    refused("outside the job record's begin and end", log, _record(log, end=318 * S))


def test_the_command_finds_the_record_and_fails_without_a_table(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "M-448_a00_0.log"
    log.write_text(_log(STAMPS))
    log.with_suffix(".json").write_text(json.dumps(_record(_log(STAMPS))))
    assert phase_stamps.main([str(log)]) == 0
    out = capsys.readouterr().out
    lines = {line.split("  ")[0]: line for line in out.splitlines()}
    assert "generation 448, job M-448, 2 collect process(es)" in out
    assert lines["total"].split()[1] == "319.000"
    assert lines["remainder"].split()[1] == "0.000"
    assert lines["outside collect and updates"].split()[4] == "28.000"
    old = tmp_path / "old.log"
    old.write_text("VN_ADMITTED\n")
    assert phase_stamps.main([str(old), str(log)]) == 1  # the good log is still printed
    out = capsys.readouterr().out
    assert "no table: no phase stamps in this log" in out
    assert "remainder" in out


def test_a_stamp_is_one_line_on_standard_error_with_both_clocks(capfd: pytest.CaptureFixture[str]) -> None:
    before = time.monotonic_ns(), time.time_ns()
    phase_stamps.stamp("collect_net_ready", generation=9, proc=2, procs=4)
    after = time.monotonic_ns(), time.time_ns()
    out, err = capfd.readouterr()
    assert out == ""
    assert err.count("\n") == 1
    (s,) = parse_stamps(err)
    assert (s.phase, s.generation, s.proc, s.procs, s.pid) == ("collect_net_ready", 9, 2, 4, os.getpid())
    assert before[0] <= s.mono_ns <= after[0]
    assert before[1] <= s.wall_ns <= after[1]


class _Broken:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def write(self, _text: str) -> int:
        raise self.error

    def flush(self) -> None:
        raise self.error


@pytest.mark.parametrize("stream", [_Broken(OSError(28, "No space left on device")), _Broken(BrokenPipeError()),
                                    _Broken(ValueError("I/O operation on closed file")), None])
def test_a_failed_stamp_write_does_not_fail_the_optimizer_step(monkeypatch: pytest.MonkeyPatch, stream: Any) -> None:
    weight = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.SGD([weight], lr=0.5)
    hook = learn.FirstUpdateStamp(opt, 7, "cpu")
    weight.sum().backward()
    with monkeypatch.context() as m:
        m.setattr(sys, "stderr", stream)
        opt.step()
    assert hook.fired
    assert weight.tolist() == [0.5] * 3


def test_the_first_update_stamp_fires_once_after_the_first_step_and_leaves_the_steps_alone(
        capfd: pytest.CaptureFixture[str]) -> None:
    def run(hooked: bool) -> tuple[torch.Tensor, list[list[str]]]:
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        hook = learn.FirstUpdateStamp(opt, 7, "cpu") if hooked else None
        capfd.readouterr()
        seen = []
        for i in range(3):
            opt.zero_grad()
            model(torch.ones(3, 4) * i).square().sum().backward()
            opt.step()
            seen.append([s.phase for s in parse_stamps(capfd.readouterr().err)])
        if hook is not None:
            hook.remove()
            assert not opt._optimizer_step_post_hooks
        return model.weight.detach().clone(), seen

    plain, unhooked = run(False)
    hooked_w, hooked = run(True)
    assert unhooked == [[], [], []]
    assert hooked == [["first_update"], [], []]
    assert torch.equal(plain, hooked_w)


@pytest.mark.parametrize("capturing", [False, True])
def test_the_first_update_waits_for_the_trainers_device_not_the_current_one(
        monkeypatch: pytest.MonkeyPatch, capturing: bool) -> None:
    current, seen = ["cuda:0"], []

    class Device:
        def __init__(self, device: str) -> None:
            self.device, self.before = device, ""

        def __enter__(self) -> None:
            self.before, current[0] = current[0], self.device

        def __exit__(self, *_exc: Any) -> None:
            current[0] = self.before

    monkeypatch.setattr(torch.cuda, "device", Device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing",
                        lambda: seen.append(("ask", current[0])) or capturing)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: seen.append(("wait", device or current[0])))
    monkeypatch.setattr(learn, "stamp", lambda phase, **kw: seen.append((phase, current[0])))
    weight = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([weight], lr=0.5)
    learn.FirstUpdateStamp(opt, 7, "cuda:1")
    weight.sum().backward()
    opt.step()
    assert seen == [("ask", "cuda:1"), *([] if capturing else [("wait", "cuda:1")]), ("first_update", "cuda:0")]


def test_the_receipt_stamp_follows_the_synced_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "gen_0005"
    seen: list[Any] = []

    def train(**_kw: Any) -> None:
        seen.append("train")
        (d / "train").mkdir()

    monkeypatch.setattr(rl_vn_phase, "settings", lambda phase: (SimpleNamespace(collect_procs=6), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda run, label: None)
    monkeypatch.setattr(rl_vn_phase, "stamp",
                        lambda phase, **kw: seen.append((phase, kw, (d / "phase.json").is_file())))
    monkeypatch.setattr(collect_mod, "collect_generation", lambda **kw: None)
    monkeypatch.setattr(learn, "train_generation", train)
    phase = SimpleNamespace(run=tmp_path, loop=tmp_path, d=d, prev=tmp_path / "gen_0004", g=5, line="M",
                            start={"train_jsonl": "/t", "pause": "/p", "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}},
                            collect_check=dict, actor=lambda: {"path": "/n"}, resume_files=True,
                            train_check=lambda games: seen.append("checked") or {"ok": 1},
                            receipt=lambda gate: {"sealed": 5})
    assert rl_vn_phase.produce(phase, "M-5") == {"ok": 1}  # pyright: ignore[reportArgumentType]
    assert seen == ["train", "checked", ("receipt_written", {"generation": 5}, True)]


def test_each_stamp_stands_at_the_event_it_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One generation in this process (one collect process), with the loop's own calls recorded beside the stamps."""
    from chess_anti_engine import selfplay
    from chess_anti_engine.train.trainer import Trainer
    from chess_anti_engine.uci import model_loader
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv, _setup

    openings, config = _setup(tmp_path, monkeypatch)
    seen: list[str] = []

    def after(owner: Any, name: str) -> None:
        """Record the call's end (and its start, as ``<name>(``)."""
        real = getattr(owner, name)

        def call(*args: Any, **kw: Any) -> Any:
            seen.append(f"{name}(")
            result = real(*args, **kw)
            seen.append(name)
            return result

        monkeypatch.setattr(owner, name, call)

    real_play = selfplay.play_batch

    def play_batch(*args: Any, on_timing: Any, **kw: Any) -> Any:
        def timing(key: str, seconds: float) -> None:
            seen.append(f"timing {key}")
            on_timing(key, seconds)

        return real_play(*args, on_timing=timing, **kw)

    monkeypatch.setattr(selfplay, "play_batch", play_batch)
    for owner, name in ((model_loader, "load_model_from_checkpoint"), (collect_mod, "_evaluator"),
                        (collect_mod, "_run_procs"), (collect_mod, "write_manifest"), (learn, "load_window"),
                        (learn, "build_trainer"), (Trainer, "train_steps")):
        after(owner, name)
    for module in (collect_mod, learn):
        monkeypatch.setattr(module, "stamp", lambda phase, **_kw: seen.append(f"stamp {phase}"))
    assert simple_rl_loop.main([*_argv(tmp_path / "run", openings, config), "--generations", "1"]) == 0

    seen = seen[seen.index("stamp collect_started"):]  # the run's random initial net is built before it

    def at(event: str) -> int:
        assert event in seen, event
        return seen.index(event)

    assert at("stamp collect_started") + 1 == at("_run_procs(")
    assert at("load_model_from_checkpoint") < at("_evaluator") == at("stamp collect_net_ready") - 1
    first = at("timing network")  # the first network turn, which other timing reports precede
    assert any(e.startswith("timing ") for e in seen[:first])
    assert at("stamp collect_first_move") == first + 1
    assert at("stamp collect_played") == at("_run_procs") + 1
    assert at("write_manifest") < at("stamp collect_sealed") < at("load_window(")
    assert at("load_window") < at("stamp trainer_build_started") == at("build_trainer(") - 1
    assert at("stamp trainer_built") == at("build_trainer") + 1
    assert at("stamp updates_started") == at("train_steps(") - 1
    assert at("train_steps(") < at("stamp first_update") < at("train_steps") == at("stamp last_update") - 1
    stamps = [e.removeprefix("stamp ") for e in seen if e.startswith("stamp ")]
    assert stamps == [p for p in PHASES if p not in JOB_PHASES]


def test_a_supervised_tiny_job_gives_a_table_that_adds_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    """The real child command, started and recorded by the supervisor's own ``launch``: two spawned collect processes
    and a learn step on the CPU. The parser gets the log and the job record as a run leaves them."""
    from scripts import vn_control
    from scripts.tied_prepare import sha, write
    from tests.simple_rl_helpers import save_tiny_checkpoint
    from tests.test_simple_rl_collect_procs import _LINES

    run = tmp_path.resolve() / "TINY"
    prev = run / "M/loop/gen_0000/train"
    prev.mkdir(parents=True)
    (run / "jobs").mkdir()
    for name in ("model.pt", "model_avg.pt"):
        save_tiny_checkpoint(prev / name)
    fens = "".join(json.dumps({"id": f"o{i}", "book": 1, "line": line}) + "\n" for i, line in enumerate(_LINES * 2))
    (run / "train.jsonl").write_text(fens)
    write(run / "start.json", {"revision": "tiny", "bases": {"M": 0}})
    monkeypatch.setattr(vn_control, "stop_reason", lambda *_a: None)
    job = Path(__file__).with_name("phase_stamp_job.py")
    request = {"label": "M-1", "attempt": 0, "argv": [sys.executable, "-u", str(job), "generation", "--run", str(run),
                                                     "--start-sha", sha(run / "start.json"), "--line", "M",
                                                     "--generation", "1"]}
    log = run / "jobs/M-1_a00_0.log"
    supervisor = SimpleNamespace(run=run, si={}, att={}, pending=None, outcome=lambda _why: None)
    supervisor.meanwhile = lambda label: None
    supervisor.puts_away = lambda child: vn_control.Run.puts_away(supervisor, child)  # pyright: ignore[reportArgumentType]
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")  # numpy's default: the supervisor's word has to replace it
    rec = vn_control.Run.launch(supervisor, request, log, 0, 0)  # pyright: ignore[reportArgumentType]
    assert rec["code"] == 0, log.read_text()
    write(log.with_suffix(".json"), rec)
    text = log.read_text()
    # The job and both of its collect processes loaded a numpy that asks the kernel for no 2 MiB pages.
    said = re.findall(r"^numpy_asks_for_large_pages=(\w+) pid=(\d+)$", text, re.MULTILINE)
    assert [word for word, _ in said] == ["False"] * 3
    assert len({pid for _, pid in said}) == 3
    assert vn_control.admitted("gpu_gate: rl_vn_phase: OK\n" + text)  # the stamps do not disturb the admission check
    assert json.loads(text.splitlines()[-1]) == {"ok": 1}  # the result is still the log's last line

    (t,) = phase_tables(log.read_bytes(), rec)
    assert [b for _, b, _ in t.rows] == [*PHASES, "job end"]
    assert all(ns >= 0 for _, _, ns in t.rows)
    assert (t.total_ns, t.remainder_ns) == (rec["end"] - rec["begin"], 0)
    assert len(t.procs) == 2
    stamps = parse_stamps(text)
    assert len({s.pid for s in stamps if s.phase in COLLECT_PHASES}) == 2
    # The two clocks of the loop itself: the collect's and the updates' own wall_seconds.
    gen = run / "M/loop/gen_0001"
    wall = json.loads((gen / "collect/stats.json").read_text())["wall_seconds"]
    learned = json.loads((gen / "train/metrics.json").read_text())["summary"]["wall_seconds"]
    assert t.collect_ns / S == pytest.approx(wall, abs=0.05)
    assert t.updates_ns / S == pytest.approx(learned, abs=0.05)
    assert phase_stamps.main([str(log)]) == 0
    with capsys.disabled():
        if os.environ.get("SHOW_PHASE_TABLE"):
            print("\n" + phase_stamps.format_table(t))
    # Nothing the job wrote holds a stamp but its log: the sealed files are what they were.
    for path in run.rglob("*"):
        assert path == log or not path.is_file() or PREFIX.encode() not in path.read_bytes(), path
