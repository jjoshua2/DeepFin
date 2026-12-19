"""``match_vs_uci``: what a crash/hang IS scored as, PV substitution, node accounting.

Driven against the scripted UCI subprocess ``tests/_fake_uci_engine.py``.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import chess
import chess.engine
import pytest

from tests.script_loading import load_script_module

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "_fake_uci_engine.py"
E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _module():
    return load_script_module("match_vs_uci.py", "match_vs_uci_aborts_and_nodes_test")


def _spec(*args: str) -> str:
    return " ".join([sys.executable, str(FAKE), *args, "--device", "cpu"])


def _engine(module, *args: str) -> chess.engine.SimpleEngine:
    return module._open_engine(_spec(*args), timeout_s=20.0)


def _game(module, white_args, black_args, **kwargs: Any):
    white, black = _engine(module, *white_args), _engine(module, *black_args)
    try:
        return module.play_one_game(white, black, game=1, **{
            "limit_w": chess.engine.Limit(nodes=10), "limit_b": chess.engine.Limit(nodes=10),
            "enforce_nodes_w": False, "enforce_nodes_b": False, "max_plies": 20, **kwargs,
        })
    finally:
        for eng in (white, black):
            module._release_engine(eng, wedged=True)


def test_a_crash_is_not_scored_it_aborts_with_the_state_a_policy_needs() -> None:
    """Black's process exits on its first go: no result, an abort event."""
    module = _module()
    with pytest.raises(module.MatchAborted) as caught:
        _game(module, [], ["--crash-at", "1"])
    event = caught.value.event
    assert event["kind"] == "engine_terminated"
    assert event["policy_applied"] == "abort_unscored"
    assert (event["mover_color"], event["ply"], event["moves_uci"]) == ("B", 2, ["a2a3"])
    assert chess.Board(event["fen"]).turn == chess.BLACK
    assert event["result_if_mover_forfeits"] == "1-0"   # recorded, NOT applied


def test_a_hang_under_native_go_nodes_is_bounded() -> None:
    """White's SECOND move never comes: judged by the per-move bound alone."""
    module = _module()
    started = time.monotonic()
    with pytest.raises(module.MatchAborted) as caught:
        _game(module, ["--hang-at", "2"], [], move_timeout_s=1.0)
    assert time.monotonic() - started < 15.0   # was: forever
    event = caught.value.event
    assert event["kind"] == "no_bestmove_before_deadline"
    assert (event["mover_color"], event["ply"], event["deadline_s"]) == ("W", 3, 1.0)


def test_a_hang_on_the_clock_is_bounded_and_records_the_clocks() -> None:
    module = _module()
    started = time.monotonic()
    with pytest.raises(module.MatchAborted) as caught:
        _game(module, [], ["--hang-at", "1"], clock_base_w_ms=1000, clock_base_b_ms=1000,
              clock_grace_ms=100, move_timeout_margin_s=0.5, first_move_allowance_s=0.0)
    assert time.monotonic() - started < 15.0
    event = caught.value.event
    assert event["kind"] == "no_bestmove_before_deadline"
    assert event["mover_color"] == "B"
    assert event["black_clock_before_s"] == pytest.approx(1.0)
    assert event["deadline_s"] == pytest.approx(1.0 + 0.1 + 0.5, abs=1e-3)
    # A time forfeit by the clock rule, if a policy ever applies it.
    assert event["result_if_mover_forfeits"] == "1-0"


class _Py310AsyncioTimeout(Exception):
    """``asyncio.TimeoutError`` as 3.10 defines it: not a builtin ``TimeoutError``."""


class _Py310FuturesTimeout(Exception):
    """``concurrent.futures.TimeoutError`` as 3.10 defines it."""


def _module_with_310_timeouts(monkeypatch: pytest.MonkeyPatch):
    """The script loaded under 3.10's timeout classes, on any interpreter.

    On 3.10 (production, and the repo's py310 CI job) asyncio's and
    concurrent.futures' ``TimeoutError`` are distinct classes; from 3.11 both
    are the builtin, so a test on the running interpreter cannot tell
    ``(TimeoutError,)`` from the full tuple. The stand-ins are in place only
    while the module loads, which is when ``_TIMEOUT_ERRORS`` is built.
    """
    name = "match_vs_uci_py310_timeouts_test"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))   # removed at teardown
    with monkeypatch.context() as patched:
        patched.setattr(asyncio, "TimeoutError", _Py310AsyncioTimeout)
        patched.setattr(concurrent.futures, "TimeoutError", _Py310FuturesTimeout)
        return load_script_module("match_vs_uci.py", name)


def test_the_timeout_classes_include_asyncio_and_futures_by_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every class a timed-out python-chess command can raise, by identity."""
    under_310 = _module_with_310_timeouts(monkeypatch)._TIMEOUT_ERRORS
    for cls in (TimeoutError, _Py310AsyncioTimeout, _Py310FuturesTimeout):
        assert any(c is cls for c in under_310), cls
    running = _module()._TIMEOUT_ERRORS
    for cls in (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError):
        assert any(c is cls for c in running), cls


@pytest.mark.parametrize("raised", [_Py310AsyncioTimeout, _Py310FuturesTimeout],
                         ids=["asyncio", "futures"])
def test_a_python_chess_movetime_timeout_aborts_unscored_under_310_classes(
    monkeypatch: pytest.MonkeyPatch, raised: type[Exception],
) -> None:
    """``go movetime`` is bounded by python-chess itself (command timeout +
    movetime), which raises ``asyncio.TimeoutError``. ``play_one_game`` caught
    only the builtin, so on 3.10 the hang escaped: no event row, the engine
    never marked wedged, and ``quit()`` then waited out the 300 s backstop."""
    module = _module_with_310_timeouts(monkeypatch)

    class Plays:
        def play(self, board: chess.Board, _limit: chess.engine.Limit, **_kw: Any):
            return chess.engine.PlayResult(next(iter(board.legal_moves)), None)

    class TimesOut:   # what SimpleEngine.play raises once its own deadline passes
        def play(self, _board: chess.Board, limit: chess.engine.Limit, **_kw: Any):
            assert (limit.time, limit.nodes) == (0.05, None)   # a go movetime move
            raise raised()

    with pytest.raises(module.MatchAborted) as caught:
        module.play_one_game(
            Plays(), TimesOut(), game=1, limit_w=chess.engine.Limit(time=0.05),
            limit_b=chess.engine.Limit(time=0.05), enforce_nodes_w=False,
            enforce_nodes_b=False, max_plies=10,
        )
    event = caught.value.event
    assert isinstance(caught.value.__cause__, raised)
    assert (event["kind"], event["mover_color"], event["ply"], event["deadline_s"]) == (
        "timeout", "B", 2, None,
    )


def test_a_movetime_hang_is_bounded_by_python_chess_and_aborts_unscored() -> None:
    """The real path on this interpreter: White's second ``go movetime`` never
    answers; python-chess's own deadline (command timeout + movetime) fires."""
    module = _module()
    white, black = _engine(module, "--hang-at", "2"), _engine(module)
    white.timeout = 2.0
    try:
        started = time.monotonic()
        with pytest.raises(module.MatchAborted) as caught:
            module.play_one_game(
                white, black, game=1, limit_w=chess.engine.Limit(time=0.05),
                limit_b=chess.engine.Limit(time=0.05), enforce_nodes_w=False,
                enforce_nodes_b=False, max_plies=20,
            )
        assert time.monotonic() - started < 15.0
    finally:
        for eng in (white, black):
            module._release_engine(eng, wedged=True)
    event = caught.value.event
    assert (event["kind"], event["mover_color"], event["ply"], event["deadline_s"]) == (
        "timeout", "W", 3, None,
    )


class _EngineStarted(Exception):
    """Raised by a stand-in ``_open_engine``: ``main`` got past argument checks."""


@pytest.mark.parametrize(("flags", "refused"), [
    (("--move-timeout-s", "0.2"), "--move-timeout-s"),
    (("--move-timeout-margin-s", "60"), "--move-timeout-margin-s"),
    (("--move-timeout-s", "0.2", "--move-timeout-margin-s", "5"),
     "--move-timeout-s and --move-timeout-margin-s"),
    ((), None),                                                     # movetime, defaults
    (("--nodes-a", "10", "--move-timeout-s", "0.2"), None),        # applies to A
    (("--clock-base-ms", "1000", "--move-timeout-margin-s", "5"), None),
], ids=["timeout", "margin", "both", "movetime-defaults", "one-seat-nodes", "clock"])
def test_move_timeout_flags_are_refused_when_both_seats_play_movetime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flags: tuple[str, ...], refused: str | None,
) -> None:
    """On go movetime the flags were accepted and written into the log's bounds
    (header and every game row) but never applied: python-chess bounds that
    move itself. Refused before any engine starts; where a seat has a clock or
    go nodes they apply, and are accepted."""
    module = _module()

    def open_engine(*_a: Any, **_kw: Any):
        raise _EngineStarted

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "_open_engine", open_engine)
    monkeypatch.setattr(sys, "argv", [
        "match_vs_uci.py",
        "--engine-a", "engine-a --device cpu", "--engine-b", "engine-b --device cpu",
        "--time-ms", "50", "--games-out", str(tmp_path / "m.games.jsonl"), *flags,
    ])
    if refused is None:
        with pytest.raises(_EngineStarted):
            module.main()
        return
    with pytest.raises(SystemExit) as caught:
        module.main()
    message = str(caught.value.code)
    assert message.startswith(f"{refused} bound a move under a clock or go nodes")
    assert "neither engine has one" in message
    assert list(tmp_path.iterdir()) == []


def test_a_null_bestmove_after_a_legal_pv_forfeits_under_enforced_nodes_too() -> None:
    """The enforced path used to play the last PV move for ``bestmove 0000``."""
    module = _module()
    record = _game(module, ["--null-at", "2"], [],
                   limit_w=chess.engine.Limit(nodes=300), enforce_nodes_w=True)
    assert (record.result, record.termination, record.plies) == ("0-1", "illegal_or_null", 2)
    assert record.move_records[-1].move == "0000"


def test_duplicate_and_transposed_openings_are_one_cluster() -> None:
    module = _module()

    def line(*ucis: str) -> chess.Board:
        board = chess.Board()
        for uci in ucis:
            board.push_uci(uci)
        return board

    openings = [
        line("e2e4", "e7e5", "g1f3"),
        line("g1f3", "e7e5", "e2e4"),   # same position, other move order
        line("e2e4", "e7e5", "g1f3"),   # duplicate row
        line("d2d4"),
    ]
    keys = module._pair_cluster_keys(openings, games=8)
    assert keys[0] == keys[1] == keys[2] != keys[3]
    points = [1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.5, 0.5]
    # Two clusters, not four: wider than the per-pair interval.
    clustered = module._score_ci(points, clusters=keys)
    naive = module._score_ci(points)
    assert clustered is not None
    assert naive is not None
    assert clustered[1] - clustered[0] > naive[1] - naive[0]


def test_a_resumed_moves_csv_from_the_old_accounting_is_refused(tmp_path: Path) -> None:
    module = _module()
    old = tmp_path / "moves.csv"
    with old.open("w", newline="") as fh:
        csv.writer(fh).writerow([f for f in module.MOVE_LOG_FIELDS if f != "node_accounting"])
    with pytest.raises(SystemExit, match="node_accounting"):
        module._refuse_mixed_move_log(old, resuming=True)
    module._refuse_mixed_move_log(old, resuming=False)   # a fresh run overwrites it


def _run_main(tmp_path: Path, *extra: str, engine_b: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    openings = tmp_path / "openings.epd"
    if not openings.exists():
        openings.write_text(E4 + "\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "match_vs_uci.py"),
         "--engine-a", _spec("--mode", "greedy"),
         "--engine-b", _spec("--mode", "greedy", "--seed", "1", *engine_b),
         "--games", "2", "--max-plies", "16", "--openings", str(openings),
         "--games-out", str(tmp_path / "m.games.jsonl"),
         "--move-log-out", str(tmp_path / "m.moves.csv"), *extra],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240, check=False,
    )


def _game_rows(path: Path) -> list[dict[str, Any]]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if "game_index" in r]


def test_realised_nodes_reach_the_game_log_the_csv_and_the_summary(tmp_path: Path) -> None:
    """B is stopped externally at 1,000 nodes and searches 5,000 more each move."""
    proc = _run_main(tmp_path, "--nodes", "1000", "--enforce-nodes-b",
                     engine_b=("--stop-lag-nodes", "5000"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = _game_rows(tmp_path / "m.games.jsonl")
    assert len(rows) == 2
    for row in rows:
        assert row["nodes_b"]
        assert min(row["nodes_b"]) >= 6000
        assert (row["node_accounting_a"], row["node_accounting_b"]) == ("engine_reported", "post_stop_v1")
    header = json.loads((tmp_path / "m.games.jsonl").read_text().splitlines()[0])
    assert json.dumps(header).count("post_stop_v1") == 1   # the settings marker
    with (tmp_path / "m.moves.csv").open(newline="") as fh:
        moves = list(csv.DictReader(fh))
    by_engine = {m["engine"]: m["node_accounting"] for m in moves}
    assert by_engine == {"A": "engine_reported", "B": "post_stop_v1"}
    assert "Realised nodes B (B): median" in proc.stdout
    assert "(declared 1000, x6." in proc.stdout
    assert "ENFORCED externally" in proc.stdout


@pytest.mark.parametrize("enforced", [False, True])
def test_the_info_log_holds_each_moves_last_info_string(tmp_path: Path, enforced: bool) -> None:
    """Only B sends info strings: one as its go starts, one just before its bestmove.

    Under --enforce-nodes the second arrives after the harness's own ``stop``.
    """
    out = tmp_path / "m.info.jsonl"
    out.write_text('{"stale": 1}\n')
    proc = _run_main(tmp_path, "--nodes", "300", "--info-log-out", str(out),
                     *(["--enforce-nodes-b"] if enforced else []),
                     engine_b=("--info-string", "counts"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    with (tmp_path / "m.moves.csv").open(newline="") as fh:
        moves = [m for m in csv.DictReader(fh) if m["engine"] == "B"]
    assert moves
    assert [(r["game"], r["ply"], r["engine"]) for r in rows] == [
        (int(m["game"]), int(m["ply"]), "B") for m in moves]
    assert [r["string"] for r in rows] == [f"counts {i + 1}" for i in range(len(moves))]


def test_a_resume_keeps_the_info_log_of_the_games_already_played(tmp_path: Path) -> None:
    """B never answers its 3rd go, once ever. The rows of the moves before it stay;
    the replayed game adds its own, so a reader takes the last row of a game and ply."""
    out = tmp_path / "m.info.jsonl"
    args = ("--nodes", "10", "--move-timeout-s", "1", "--engine-start-timeout-s", "10",
            "--info-log-out", str(out))
    engine_b = ("--info-string", "counts", "--hang-at", "3",
                "--hang-once-file", str(tmp_path / "hung_once"))
    first = _run_main(tmp_path, *args, engine_b=engine_b)
    assert first.returncode != 0
    before = out.read_text().splitlines()
    assert [json.loads(line)["string"] for line in before] == ["counts 1", "counts 2"]
    resumed = _run_main(tmp_path, *args, "--resume", engine_b=engine_b)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    after = out.read_text().splitlines()
    assert after[:2] == before
    keys = [(json.loads(line)["game"], json.loads(line)["ply"]) for line in after]
    assert keys[2:4] == keys[:2]   # the replayed plies
    assert len(set(keys)) == len(keys) - 2


def test_main_records_an_abort_event_and_scores_nothing(tmp_path: Path) -> None:
    """B crashes on its second go (game 1): no game row, an event row, exit != 0."""
    proc = _run_main(tmp_path, "--nodes", "10", engine_b=("--crash-at", "2"))
    assert proc.returncode != 0
    assert "ABORTED UNSCORED" in proc.stderr
    assert "A score" not in proc.stdout
    assert _game_rows(tmp_path / "m.games.jsonl") == []
    events = (tmp_path / "m.games.jsonl.events.jsonl").read_text().splitlines()
    assert len(events) == 1
    event = json.loads(events[0])
    assert (event["kind"], event["offender"], event["offender_seat"]) == ("engine_terminated", "B", "B")
    assert (event["game_index"], event["a_is_white"], event["policy_applied"]) == (0, True, "abort_unscored")


def test_a_first_move_that_compiles_is_not_judged_by_the_per_move_bound(tmp_path: Path) -> None:
    """B's first search takes 3 s against a 1 s per-move bound: the start
    allowance covers each engine's first move of a game, so it plays on."""
    proc = _run_main(tmp_path, "--nodes", "10", "--move-timeout-s", "1",
                     "--engine-start-timeout-s", "10", engine_b=("--sleep-at", "1:3"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_game_rows(tmp_path / "m.games.jsonl")) == 2
    header = json.loads((tmp_path / "m.games.jsonl").read_text().splitlines()[0])
    assert header["info"]["bounds"] == {
        "engine_start_timeout_s": 10.0, "move_timeout_s": 1.0, "move_timeout_margin_s": 60.0,
    }


def test_an_engine_that_takes_35s_to_become_ready_plays_normally(tmp_path: Path) -> None:
    """Default bounds; B answers its first isready after 35 s (a cold model load).

    The isready ping at open absorbs it under --engine-start-timeout-s; before,
    the first isready went out inside the first move's 30 s wait and aborted.
    """
    proc = _run_main(tmp_path, "--nodes", "10", engine_b=("--slow-ready", "35"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ready after 35." in proc.stdout
    assert len(_game_rows(tmp_path / "m.games.jsonl")) == 2


def test_an_engine_that_never_becomes_ready_fails_at_the_start_bound(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """B answers its first isready only after 30 s; the start bound is 2 s.

    The ping times out at 2 s and the engine is closed (its process killed), so
    the failure is reported then. Before, cleanup restored the 300 s backstop
    and quit() waited for an engine that was not reading its input: here until
    its readyok at 30 s, and the full 300 s for one that never answers.
    """
    module = _module()
    real_open = module._open_engine
    opened: list[tuple[chess.engine.SimpleEngine, float]] = []

    def open_engine(spec: str, cwd: str | None = None, *, timeout_s: float = 0.0):
        # The handshake gets the helper's 20 s, so a slow CI box cannot time out
        # there; the isready ping then runs under the start bound, as in main.
        eng = real_open(spec, cwd, timeout_s=20.0)
        eng.timeout = timeout_s
        opened.append((eng, time.monotonic()))
        return eng

    monkeypatch.setattr(module, "_open_engine", open_engine)
    try:
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            module._open_warm_engine(
                _spec("--slow-ready", "30"), {}, nodes=None, label="B",
                warmup_timeout_s=1.0, start_timeout_s=2.0,
            )
        failed_at = time.monotonic()
        assert len(opened) == 1
        eng, opened_at = opened[0]
        assert failed_at - opened_at < 10.0   # was: 30 s here, 300 s for a wedged engine
        # Closed, not quit: killed by the transport, not exited on ``quit`` (code 0).
        assert eng.returncode.result(timeout=10.0) != 0
        # The timeout itself carries no message; the flag that bounds it is named.
        assert "no answer within --engine-start-timeout-s (2s)" in capsys.readouterr().err
    finally:
        for eng, _ in opened:
            eng.close()


def test_a_hang_aborts_unscored_and_the_resume_completes_without_looping(tmp_path: Path) -> None:
    """B (slow to start every time) never answers its 3rd go, once ever.

    First run: abort, no game row, one event. The resume restarts B (slow again,
    absorbed by the start bound), replays the game and finishes the match.
    """
    marker = tmp_path / "hung_once"
    args = ("--nodes", "10", "--move-timeout-s", "1", "--engine-start-timeout-s", "10")
    engine_b = ("--slow-ready", "2", "--hang-at", "3", "--hang-once-file", str(marker))
    first = _run_main(tmp_path, *args, engine_b=engine_b)
    assert first.returncode != 0
    assert marker.exists()
    assert _game_rows(tmp_path / "m.games.jsonl") == []
    events = tmp_path / "m.games.jsonl.events.jsonl"
    event = json.loads(events.read_text())
    assert (event["kind"], event["offender"], event["deadline_s"]) == ("no_bestmove_before_deadline", "B", 1.0)

    # The resume also raises the per-move bound: allowed (not fingerprinted),
    # and recorded, since the header is not rewritten on resume.
    longer = ("--nodes", "10", "--move-timeout-s", "2", "--engine-start-timeout-s", "10")
    resumed = _run_main(tmp_path, *longer, "--resume", engine_b=engine_b)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    rows = _game_rows(tmp_path / "m.games.jsonl")
    assert [r["game_index"] for r in rows] == [0, 1]
    assert {r["bounds"]["move_timeout_s"] for r in rows} == {2.0}
    assert "A score" in resumed.stdout
    lines = [json.loads(x) for x in events.read_text().splitlines()]
    assert [e["kind"] for e in lines] == ["no_bestmove_before_deadline", "bounds_changed"]
    changed = lines[1]
    assert (changed["old"]["move_timeout_s"], changed["new"]["move_timeout_s"]) == (1.0, 2.0)
    assert (changed["games_finished"], changed["first_game_index"]) == (0, 0)

    # Resuming again at the same bounds records nothing new.
    again = _run_main(tmp_path, *longer, "--resume", engine_b=engine_b)
    assert again.returncode == 0, again.stdout + again.stderr
    assert len(events.read_text().splitlines()) == 2


def test_a_hang_under_enforced_nodes_uses_the_budget_rule_not_a_30s_floor() -> None:
    """The enforced path used a fixed max(30 s, nodes/10k) floor; now the same
    budget + margin rule (or --move-timeout-s) as native nodes."""
    module = _module()
    started = time.monotonic()
    with pytest.raises(module.MatchAborted) as caught:
        _game(module, ["--hang-at", "2"], [], limit_w=chess.engine.Limit(nodes=300),
              enforce_nodes_w=True, move_timeout_s=1.0)
    assert time.monotonic() - started < 15.0   # was: 30 s
    event = caught.value.event
    assert (event["kind"], event["mover_color"], event["deadline_s"]) == ("timeout", "W", 1.0)
    derived = module._move_deadline_s(
        limit=chess.engine.Limit(nodes=5000), clock_mode=False, own_clock_s=0.0,
        clock_grace_s=0.0, enforce_nodes=True, move_timeout_s=None, margin_s=60.0,
        first_move_allowance_s=0.0,
    )
    assert derived == pytest.approx(5000 / module._SLOWEST_NODES_PER_S + 60.0)


def test_an_enforced_log_from_before_the_node_accounting_change_says_start_a_new_log(
    tmp_path: Path,
) -> None:
    from chess_anti_engine.utils.game_log import settings_fingerprint

    args = ("--nodes", "10", "--enforce-nodes-b")
    first = _run_main(tmp_path, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    log = tmp_path / "m.games.jsonl"
    lines = log.read_text().splitlines()
    header = json.loads(lines[0])
    del header["settings"]["node_accounting"]   # as a pre-#1611 enforced log was written
    header["fingerprint"] = settings_fingerprint(header["settings"])
    log.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    (tmp_path / "m.moves.csv").unlink()

    resumed = _run_main(tmp_path, *args, "--resume")
    assert resumed.returncode != 0
    assert "This version cannot continue that log. Start a new log" in resumed.stderr
    assert "Re-run without the changes" not in resumed.stderr


def test_a_clock_log_from_before_the_off_clock_reset_says_start_a_new_log(
    tmp_path: Path,
) -> None:
    """The per-game reset (ucinewgame + isready) used to be charged to the
    mover's clock and is now off it, so a clock log written before scored its
    games under another time rule: a resume is refused, not silently mixed.
    Matches without a clock keep their fingerprints (no marker)."""
    import argparse

    from chess_anti_engine.utils.game_log import settings_fingerprint

    module = _module()
    ns = argparse.Namespace(
        engine_a="a", engine_b="b", label_a="A", label_b="B", games=2, clock_grace_ms=0,
        max_plies=100, openings=None, openings_limit=None, openings_offset=0,
        syzygy_adjudicate_path="", syzygy_adjudicate_max_pieces=6,
        draw_rule="claimable",   # the legacy rule: no draw_rule key, as in a log before #1604
    )

    def settings(clock_base_ms: int | None, nodes: int | None) -> dict[str, Any]:
        return module.match_game_log_settings(
            ns, time_ms_a=0, time_ms_b=0, nodes_a=nodes, nodes_b=nodes,
            clock_base_a=clock_base_ms, clock_base_b=clock_base_ms, clock_inc_a=0,
            clock_inc_b=0, enforce_nodes_a=False, enforce_nodes_b=nodes is not None,
            warmup_nodes_a=None, warmup_nodes_b=None, opts_a={}, opts_b={},
            openings=[chess.Board()],
        )

    assert "clock_accounting" not in settings(None, None)
    assert "clock_accounting" not in settings(None, 10)
    assert settings(1000, None)["clock_accounting"] == "reset_off_clock_v1"

    args = ("--clock-base-ms", "60000", "--clock-inc-ms", "100")
    first = _run_main(tmp_path, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    log = tmp_path / "m.games.jsonl"
    lines = log.read_text().splitlines()
    header = json.loads(lines[0])
    assert header["settings"]["clock_accounting"] == "reset_off_clock_v1"
    del header["settings"]["clock_accounting"]   # as a clock log before #1637 was written
    header["fingerprint"] = settings_fingerprint(header["settings"])
    log.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")

    resumed = _run_main(tmp_path, *args, "--resume")
    assert resumed.returncode != 0
    assert "before the per-game reset moved off the clock" in resumed.stderr
    assert "This version cannot continue that log. Start a new log" in resumed.stderr
    assert "Re-run without the changes" not in resumed.stderr


@pytest.mark.parametrize("draw_rule", [None, "threefold"])
def test_game_rule_options_pass_through_only_when_the_cli_defines_them(
    monkeypatch: pytest.MonkeyPatch, draw_rule: str | None,
) -> None:
    """Both shapes of the CLI: without ``--draw-rule`` nothing extra reaches
    ``play_one_game``; with it, the value arrives unchanged."""
    import argparse

    module = _module()
    ns = argparse.Namespace() if draw_rule is None else argparse.Namespace(draw_rule=draw_rule)
    kwargs = module._game_rule_kwargs(ns)
    assert kwargs == ({} if draw_rule is None else {"draw_rule": draw_rule})

    seen: dict[str, Any] = {}
    monkeypatch.setattr(module, "play_one_game", lambda *a, **kw: seen.update(kw))
    side = module.EngineSide(
        label="X", engine=object(), time_ms=0, nodes=10, clock_base_ms=None,
        clock_inc_ms=0, enforce_nodes=False,
    )
    module._play_one_pairing(
        white=side, black=side, max_plies=4, start_board=chess.Board(),
        move_callback=None, syzygy_adjudicator=None, syzygy_adjudicate_max_pieces=6,
        **kwargs,
    )
    assert ("draw_rule" in seen) == (draw_rule is not None)
    if draw_rule is not None:
        assert seen["draw_rule"] == draw_rule



_RESET_BOUND_S = 2.0
_EPS_S = 0.6


@pytest.mark.parametrize("seat", ["enforced_nodes", "clock"])
@pytest.mark.parametrize("over", [False, True])
def test_a_slow_per_game_reset_is_bounded_by_the_start_bound_not_the_move(
    seat: str, over: bool,
) -> None:
    """Black answers the isready after ucinewgame in (bound -+ eps).

    Under the bound the game plays normally (and, on a clock, the reset is not
    charged: no time loss with a 1 s clock and a 1.4 s reset). Over it the
    match aborts unscored as an ENGINE START failure, never a time loss. Before,
    the reset ran under the 300 s backstop on both seats.
    """
    module = _module()
    delay = _RESET_BOUND_S + (_EPS_S if over else -_EPS_S)
    kwargs: dict[str, Any] = {"reset_timeout_s": _RESET_BOUND_S, "first_move_allowance_s": 0.0}
    if seat == "enforced_nodes":
        kwargs |= {"limit_b": chess.engine.Limit(nodes=300), "enforce_nodes_b": True,
                   "move_timeout_s": 1.0}
    else:
        kwargs |= {"clock_base_w_ms": 1000, "clock_base_b_ms": 1000, "clock_grace_ms": 100,
                   "move_timeout_margin_s": 0.5}
    started = time.monotonic()
    if not over:
        record = _game(module, [], ["--newgame-ready-delay", str(delay)], **kwargs)
        assert record.termination != "time"
        assert record.plies >= 2
        return
    with pytest.raises(module.MatchAborted) as caught:
        _game(module, [], ["--newgame-ready-delay", str(delay)], **kwargs)
    assert time.monotonic() - started < _RESET_BOUND_S + 10.0
    event = caught.value.event
    assert (event["kind"], event["failure_phase"], event["policy_applied"]) == (
        "engine_start_timeout", "engine_start", "abort_unscored",
    )
    assert (event["mover_color"], event["ply"], event["deadline_s"]) == ("B", 2, _RESET_BOUND_S)
    assert event["elapsed_s"] == pytest.approx(_RESET_BOUND_S, abs=1.0)
    # Never scored as a clock flag: a forfeit policy would score a plain loss.
    assert event["result_if_mover_forfeits"] == "1-0"


@pytest.mark.parametrize("over", [False, True])
def test_the_start_bound_is_one_wall_clock_budget_not_one_per_command(over: bool) -> None:
    """``uciok`` and the first ``readyok`` each take d s against a 2 s bound.

    Under (2 x 0.6 s) the engine starts. Over (2 x 1.3 s = 2.6 s) it is a start
    failure at the 2 s budget; before, each command got the full bound and the
    engine started after 2.6 s.
    """
    module = _module()
    delay = "1.3" if over else "0.6"
    spec = _spec("--slow-uciok", delay, "--slow-ready", delay)
    started = time.monotonic()
    if not over:
        eng = module._open_warm_engine(
            spec, {}, nodes=None, label="B", warmup_timeout_s=10.0, start_timeout_s=2.0,
        )
        module._release_engine(eng, wedged=False)
        return
    try:
        eng = module._open_warm_engine(
            spec, {}, nodes=None, label="B", warmup_timeout_s=10.0, start_timeout_s=2.0,
        )
    except module._TIMEOUT_ERRORS:
        assert time.monotonic() - started < 2.45
    else:
        module._release_engine(eng, wedged=False)   # never leave a live engine behind
        pytest.fail(f"started after {time.monotonic() - started:.1f}s against a 2 s start budget")


@pytest.mark.parametrize(("now", "expected"), [
    (90.0, 10.0),     # budget left: returned as is
    (99.999, 0.001),  # the last sliver is still budget
    (100.0, None),    # exactly at the deadline: spent
    (100.5, None),    # past it: spent
])
def test_the_start_budget_helper_returns_what_is_left_or_raises_once_spent(
    monkeypatch: pytest.MonkeyPatch, now: float, expected: float | None,
) -> None:
    """Deadline 100 s on the monotonic clock. A spent budget must RAISE (the
    start-failure path), never return a non-positive or None timeout that
    python-chess would treat as "no limit"."""
    module = _module()
    monkeypatch.setattr(module.time, "monotonic", lambda: now)
    if expected is not None:
        assert module._start_budget_left_s(100.0, 2.0) == pytest.approx(expected)
        return
    with pytest.raises(TimeoutError, match=r"whole 2\.0s budget"):
        module._start_budget_left_s(100.0, 2.0)
