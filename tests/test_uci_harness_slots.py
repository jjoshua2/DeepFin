"""``--slots`` and ``--wall-limit-s`` of the UCI-vs-UCI harness, on real games between scripted engine processes.

The scripted engine's move is a function of the position alone, so a match has one right set of files. With several
slots the games finish in another order; everything the harness writes must still be what one slot writes.

Where a test needs games to overlap in one way, the engines wait for each other (``_gates``); it never relies on one game
being faster than another.

No process started here names the harness on its command line (``_run_from_file.py``), and the scripted engine runs from
a copy with a plain name, so these tests may run beside a live GPU run.
"""
from __future__ import annotations

import contextlib
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import pytest

from tests.script_loading import load_script_module

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "_fake_uci_engine.py"
HARNESS = ROOT / "scripts" / "match_vs_uci.py"
RUNNER = ROOT / "tests" / "_run_from_file.py"
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
TIMES = ("elapsed_s", "engine_time_s")
# Runs the harness with tables that need no files: a side with more material wins, else the position is drawn. Like
# _run_from_file.py it takes the harness's arguments from a file.
WITH_TABLES = f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
from tests.script_loading import load_script_module
harness = load_script_module({HARNESS.name!r}, "harness_with_tables")

class Tables:
    wdl = dtz = {{"KQvKR": None}}

    def probe_wdl(self, board):
        count = [sum(len(board.pieces(kind, side)) * worth for kind, worth in ((1, 1), (2, 3), (3, 3), (4, 5), (5, 9)))
                 for side in (board.turn, not board.turn)]
        return 2 * ((count[0] > count[1]) - (count[0] < count[1]))

    probe_dtz = probe_wdl

    def close(self):
        pass

harness._open_syzygy_tablebase = lambda path: Tables() if path else None
harness.main()
'''


def _module() -> Any:
    return load_script_module("match_vs_uci.py", "uci_harness_slots_test")


def _roots(n: int) -> list[str]:
    """The FENs after the first ``n`` of White's twenty opening moves: ``n`` distinct openings."""
    out = []
    for move in sorted(chess.Board().legal_moves, key=chess.Move.uci)[:n]:
        board = chess.Board()
        board.push(move)
        out.append(board.fen())
    return out


def _spec(folder: Path, *args: str) -> str:
    player = folder / "player.py"
    if not player.exists():
        shutil.copyfile(FAKE, player)
    return " ".join([sys.executable, str(player), *args, "--device", "cpu"])


def _harness(out: Path, arguments: list[str], script: Path = HARNESS) -> list[str]:
    """The command that runs the harness with these arguments."""
    listed = out / "arguments.json"
    listed.write_text(json.dumps([str(script), *arguments]))
    return [sys.executable, "-u", str(RUNNER), str(listed)]


def _slow(roots: list[str], seconds: dict[int, float]) -> list[str]:
    return [x for k, s in seconds.items() for x in ("--slow-root", f"{roots[k].split()[0]}:{s}")]


def _gates(folder: Path, roots: list[str], *, mark: list[int], hold: dict[int, tuple[int, float]]) -> dict[str, str]:
    """The environment in which pair ``k`` of ``hold`` begins no game before pair ``j`` of ``mark`` has been under way for
    ``s`` seconds, ``hold[k]`` being ``(j, s)``. A pair that is not marked never comes."""
    folder.mkdir(parents=True, exist_ok=True)

    def file(k: int) -> str:
        return str(folder / f"pair_{k}_has_begun")

    names = [root.split()[0] for root in roots]
    return {"FAKE_UCI_GATES": json.dumps({"mark": {names[k]: file(k) for k in mark},
                                          "hold": {names[k]: [file(j), s] for k, (j, s) in hold.items()}})}


def _command(
    out: Path, pairs: int, *extra: str, a: list[str] | None = None, b: list[str] | None = None, max_plies: int = 120,
    roots: list[str] | None = None, script: Path = HARNESS,
) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    book = out.parent / f"book_{pairs}.epd"
    book.write_text("\n".join(roots or _roots(pairs)) + "\n")
    return _harness(out, [
        "--engine-a", _spec(out.parent, "--mode", "greedy", "--seed", "0", "--info-string", "a", *(a or [])),
        "--engine-b", _spec(out.parent, "--mode", "greedy", "--seed", "1", "--info-string", "b", *(b or [])),
        "--label-a", "red", "--label-b", "blue", "--games", str(2 * pairs), "--nodes", "10",
        "--max-plies", str(max_plies), "--openings", str(book), "--games-out", str(out / "games.jsonl"),
        "--pgn-out", str(out / "match.pgn"), "--move-log-out", str(out / "moves.csv"),
        "--info-log-out", str(out / "info.jsonl"), *extra,
    ], script)


def _run(command: list[str], out: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run the harness with its output in ``out/match.log``, both streams, as the launchers do."""
    with (out / "match.log").open("a") as log:
        return subprocess.run(command, cwd=out, env={**ENV, **env}, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=240,
                              check=False)


def _log(out: Path) -> str:
    return (out / "match.log").read_text()


def _games(out: Path) -> list[dict[str, Any]]:
    return [r for r in map(json.loads, (out / "games.jsonl").read_text().splitlines()) if r["kind"] == "game"]


def _header(out: Path) -> dict[str, Any]:
    return json.loads((out / "games.jsonl").read_text().splitlines()[0])


def _content(out: Path) -> dict[str, Any]:
    """Everything the match wrote, without what names a time, a process or a slot."""
    with (out / "moves.csv").open(newline="") as fh:
        moves = [{k: v for k, v in r.items() if k not in TIMES} for r in csv.DictReader(fh)]
    info = [json.loads(x) for x in (out / "info.jsonl").read_text().splitlines()]
    text = _log(out)
    lines = [re.sub(r"\s+\(\d+s\)$", "", x) for x in text.splitlines() if x.startswith("[game ")]
    summary = text[text.index("[match] red (A) vs blue (B):"):] if "[match] red (A)" in text else ""
    return {
        "pgn": (out / "match.pgn").read_text(),
        "moves": moves,
        # The string ends with the process's own go count, which depends on the games it played before.
        "info": [{**r, "string": r["string"].rsplit(" ", 1)[0]} for r in info],
        "games": [{k: v for k, v in g.items() if k not in ("ts", "duration_s", "slot")} for g in _games(out)],
        "game_lines": lines,
        "summary": summary,
    }


def _pids(out: Path) -> list[int]:
    return [int(x) for x in re.findall(r"^\[match\] slot \d+ [AB] pid (\d+)$", _log(out), re.MULTILINE)]


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


def _group_is_there(group: int) -> bool:
    """Is there a process of this group that has not ended?"""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError):
            state, _, of = stat.read_text().rsplit(")", 1)[1].split()[:3]
            if int(of) == group and state != "Z":
                return True
    return False


def _all_gone(pids: list[int], timeout_s: float = 20.0) -> bool:
    end = time.monotonic() + timeout_s
    while any(map(_alive, pids)):
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)
    return True


def test_slots_write_what_one_slot_writes_although_the_games_end_in_another_order(tmp_path: Path) -> None:
    pairs = 7
    # Pair 0 is still in its first game when pair 5 begins, so four later pairs end before it and wait for it. Pair 1 waits
    # for pair 2 to begin, which the third slot must have taken by then.
    gates = _gates(tmp_path / "gates", _roots(pairs), mark=[2, 5], hold={0: (5, 0), 1: (2, 0)})
    one, many = tmp_path / "one", tmp_path / "many"
    assert _run(_command(one, pairs), one).returncode == 0, _log(one)
    assert _run(_command(many, pairs, "--slots", "3"), many, **gates).returncode == 0, _log(many)

    want, got = _content(one), _content(many)
    assert [g["game_index"] for g in want["games"]] == list(range(2 * pairs))
    assert len({m["move"] for m in want["moves"]}) > 20, "the games must differ for this to say anything"
    for part in want:
        assert got[part] == want[part], part
    assert re.search(r"Score 95% CI: \[0", want["summary"]), "the results must differ too"

    games = _games(many)
    slot_of = [g["slot"] for g in games]
    assert slot_of[::2] == slot_of[1::2], "a pair is played in one slot"
    assert set(slot_of) == {1, 2, 3}
    assert slot_of[0] not in slot_of[2:12], "pair 0 was still being played: the next five pairs had the other two slots"
    pids = _pids(many)
    assert len(pids) == len(set(pids)) == 6
    assert _all_gone(pids)

    # One slot says nothing about slots: its log, header and rows are what they were before the option existed.
    assert "[match] slot" not in _log(one)
    assert "slots" not in _header(one)["settings"]
    assert all("slot" not in g for g in _games(one))
    assert _header(many)["settings"]["slots"] == 3
    assert {k: v for k, v in _header(many)["settings"].items() if k != "slots"} == _header(one)["settings"]


# Endgames of five and six men. Between these two players some lose material until the four-man tables decide, and others
# shuffle until the draw rule does: the fourth opening's first game after 15 plies by a claim, or 16 by the repetition itself.
ENDGAMES = ["4k3/2pp4/8/8/8/8/2PP4/4K3 w - - 0 1", "2b1k3/8/8/8/8/8/3P4/2B1K3 w - - 0 1", "3rk3/3p4/8/8/8/8/3P4/3RK3 w - - 0 1",
            "4k3/8/8/3r4/8/8/3RPP2/4K3 w - - 0 1", "4k2r/7p/8/8/8/8/P7/R3K3 w - - 0 1", "1n2k3/8/8/8/8/8/8/1N1NK3 w - - 0 1"]


@pytest.mark.parametrize(("draw_rule", "plies"), [("claimable", 15), ("threefold", 16)])
def test_tables_and_the_draw_rule_end_the_same_games_in_several_slots(tmp_path: Path, draw_rule: str, plies: int) -> None:
    script = tmp_path / "with_tables.py"
    script.write_text(WITH_TABLES)
    extra = ("--draw-rule", draw_rule, "--syzygy-adjudicate-path", "tables", "--syzygy-adjudicate-max-pieces", "4")
    contents = []
    for name, slots in (("one", "1"), ("many", "3")):
        out = tmp_path / name
        command = _command(out, len(ENDGAMES), *extra, "--slots", slots, roots=ENDGAMES, script=script)
        assert _run(command, out).returncode == 0, _log(out)
        contents.append(_content(out))
    one, many = contents
    assert {g["termination"] for g in one["games"]} == {"rules", "syzygy"}
    assert {g["score_a"] for g in one["games"] if g["termination"] == "syzygy"} == {0.0, 0.5, 1.0}
    assert (one["games"][6]["termination"], one["games"][6]["plies"]) == ("rules", plies)
    for part in one:
        assert many[part] == one[part], part


def test_a_one_slot_log_is_not_continued_by_several_slots(tmp_path: Path) -> None:
    out = tmp_path / "one"
    assert _run(_command(out, 2), out).returncode == 0
    before = (out / "games.jsonl").read_bytes()
    assert _run(_command(out, 2, "--slots", "2", "--resume"), out).returncode != 0
    assert "slots" in _log(out)
    assert (out / "games.jsonl").read_bytes() == before


@pytest.mark.parametrize(("budget", "reason"), [
    (["--clock-base-ms", "1000"], "fixed nodes for BOTH seats"),
    (["--time-ms", "50"], "fixed nodes for BOTH seats"),
    (["--nodes-a", "10"], "fixed nodes for BOTH seats"),
    (["--nodes-b", "10", "--time-ms-a", "50"], "fixed nodes for BOTH seats"),
    (["--nodes", "10", "--enforce-nodes"], "--enforce-nodes"),
    (["--nodes", "10", "--enforce-nodes-b"], "--enforce-nodes"),
    (["--nodes", "10", "--slots", "5"], "more than the 4 opening pair(s)"),
])
def test_slots_are_refused_where_a_move_depends_on_time(tmp_path: Path, budget: list[str], reason: str) -> None:
    command = _harness(tmp_path, [
        "--engine-a", _spec(tmp_path), "--engine-b", _spec(tmp_path), "--games", "8",
        "--games-out", str(tmp_path / "games.jsonl"), "--slots", "2", *budget,
    ])
    done = subprocess.run(command, cwd=tmp_path, env=ENV, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 1
    assert reason in done.stderr
    assert "opening A" not in done.stdout
    assert not (tmp_path / "games.jsonl").exists()


@pytest.mark.parametrize(("slots", "pairs"), [(1, 4), (3, 12)])
def test_at_the_wall_limit_the_started_pairs_are_finished_however_long_they_are(
    tmp_path: Path, slots: int, pairs: int,
) -> None:
    """The longest pair is under way when the limit passes. It counts, and so does every pair before the last one started."""
    limit = 5.0
    # Every pair from the seventh on outlasts the limit, which counts from before the first move. Pair 0's first game lasts
    # longer still: the other slots have finished and been refused a pair when its second game begins.
    held = dict.fromkeys(range(6, pairs), (0, limit + 0.1))
    gates = _gates(tmp_path / "gates", _roots(pairs), mark=[0], hold={0: (0, limit + 2.0), **held})
    out = tmp_path / "limited"
    command = _command(out, pairs, "--slots", str(slots), "--wall-limit-s", str(limit))
    done = _run(command, out, **gates)
    module = _module()
    assert done.returncode == module.WALL_LIMIT_RC == 3, _log(out)

    games = _games(out)
    played = len(games) // 2
    assert [g["game_index"] for g in games] == list(range(2 * played))
    assert 0 < played < pairs
    # The limit passes in the first pair's first game, so its second game is started after the limit.
    assert games[0]["duration_s"] > limit
    if slots > 1:
        assert played > slots, "short pairs must have been finished beside it"
    assert f"[match] WALL LIMIT of 5s reached: {played} of {pairs} opening pairs played." in _log(out)

    # The figures are those of the pairs played, as a reader of the game log computes them.
    points = [g["score_a"] for g in games]
    assert f"  A score  : {sum(points) / len(points):.3f}" in _log(out)
    printed = re.findall(r"Score 95% CI: (.*)", _log(out))
    interval = module._score_ci(points)
    if slots > 1:
        assert interval is not None
        assert printed == [f"[{interval[0]:.3f}, {interval[1]:.3f}]"]
    assert _header(out)["info"]["wall_limit_s"] == limit

    # The rest can be played later, and the whole is the match without a limit.
    whole = tmp_path / "whole"
    assert _run(_command(out, pairs, "--slots", str(slots), "--resume"), out).returncode == 0
    assert _run(_command(whole, pairs, "--slots", "4"), whole).returncode == 0
    assert _content(out)["pgn"] == _content(whole)["pgn"]


@pytest.mark.parametrize("slots", [1, 3])
def test_a_limit_that_passes_before_the_first_pair_exits_like_any_other(tmp_path: Path, slots: int) -> None:
    out = tmp_path / "at_once"
    done = _run(_command(out, 4, "--slots", str(slots), "--wall-limit-s", "0.000001"), out)
    assert done.returncode == 3, _log(out)
    assert "[match] no games completed." in _log(out)
    assert "[match] WALL LIMIT of 1e-06s reached: 0 of 4 opening pairs played." in _log(out)
    assert _games(out) == []


@pytest.mark.parametrize("slots", [1, 2])
def test_a_resume_finishes_the_pair_already_begun_and_says_that_its_limit_counts_from_zero(tmp_path: Path, slots: int) -> None:
    """Three games are on file: the second pair was begun before the resume, so the limit cannot withhold its second game."""
    pairs = 4
    out, whole = tmp_path / "resumed", tmp_path / "whole"
    command = _command(whole, pairs, "--slots", str(slots), "--wall-limit-s", "1000", max_plies=24)
    assert _run(command, whole).returncode == 0
    assert "counts from now" not in _log(whole)
    assert not (whole / "games.jsonl.events.jsonl").exists()
    out.mkdir()
    (out / "games.jsonl").write_text("".join((whole / "games.jsonl").read_text().splitlines(keepends=True)[:4]))

    extra = ("--slots", str(slots), "--resume", "--wall-limit-s")
    assert _run(_command(out, pairs, *extra, "0.000001", max_plies=24), out).returncode == 3, _log(out)
    assert [g["game_index"] for g in _games(out)] == [0, 1, 2, 3]
    assert "[match] WALL LIMIT of 1e-06s reached: 2 of 4 opening pairs played." in _log(out)
    assert "It counts from now: the time before the resume is not in it" in _log(out)
    assert _run(_command(out, pairs, *extra, "900", max_plies=24), out).returncode == 0, _log(out)
    assert _content(out)["games"] == _content(whole)["games"]

    # The header keeps the first process's limit; the sidecar has each later one.
    assert _header(out)["info"]["wall_limit_s"] == 1000
    events = [json.loads(x) for x in (out / "games.jsonl.events.jsonl").read_text().splitlines()]
    assert [(e["kind"], e["wall_limit_s"], e["header_wall_limit_s"], e["games_finished"]) for e in events] == [
        ("wall_limit_restarted", 1e-06, 1000, 3), ("wall_limit_restarted", 900, 1000, 4)]


def test_a_limit_that_withholds_nothing_changes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "late"
    # Both pairs have started by the time the limit passes, and both outlast it.
    gates = _gates(tmp_path / "gates", _roots(2), mark=[0], hold={0: (0, 1.6), 1: (0, 1.6)})
    command = _command(out, 2, "--slots", "2", "--wall-limit-s", "1.5", max_plies=24)
    assert _run(command, out, **gates).returncode == 0
    assert min(g["duration_s"] for g in _games(out)[::2]) > 1.5
    assert "WALL LIMIT" not in _log(out)
    assert len(_games(out)) == 4


def test_the_queue_decides_on_a_pair_before_its_first_move_only() -> None:
    now = [0.0]
    pairs = _module().PairQueue(range(5), limit_s=10.0, clock=lambda: now[0])
    assert [pairs.take(), pairs.take()] == [0, 1]
    now[0] = 9.999
    assert pairs.take() == 2
    now[0] = 10.0
    assert pairs.take() is None
    assert pairs.limited
    now[0] = 0.0
    assert pairs.take() == 3, "nothing but the clock withholds a pair"

    empty = _module().PairQueue([], limit_s=0.0, clock=lambda: 5.0)
    assert empty.take() is None
    assert not empty.limited

    resumed = _module().PairQueue([2, 3], limit_s=0.0, begun=[0, 1, 2], clock=lambda: 5.0)
    assert [resumed.take(), resumed.take()] == [2, None], "a pair with a game on file is finished, whatever the clock says"
    assert resumed.limited


def test_a_failing_slot_closes_the_engines_of_every_other_slot_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four slots, all in a game. The third fails; the others wait for a bestmove, which only closing their engine ends."""
    module = _module()
    slots = [module.Slot(n, *(SimpleNamespace(engine=SimpleNamespace(closed=threading.Event())) for _ in "AB"))
             for n in range(1, 5)]
    all_playing = threading.Barrier(len(slots))
    waited_in_vain: list[int] = []

    def close(engine: Any, *, wedged: bool) -> None:
        assert wedged, "an engine in the middle of a search is closed, not asked to quit"
        engine.closed.set()

    def play(index: int, slot: Any) -> Any:
        all_playing.wait(timeout=30)
        if slot.number == 3:
            raise RuntimeError(f"no answer in game {index}")
        waiting_for = slot.side_b if slot.number == 4 else slot.side_a
        if not waiting_for.engine.closed.wait(timeout=15):
            waited_in_vain.append(slot.number)
        raise RuntimeError("closed")

    monkeypatch.setattr(module, "_release_engine", close)
    with pytest.raises(module.SlotFailure, match=r"^slot 3, game \d"):
        module._play_in_slots(slots, module.PairQueue(range(4)), range(8), play=play, commit=lambda game: None)
    assert waited_in_vain == []
    assert all(side.engine.closed.is_set() for slot in slots for side in (slot.side_a, slot.side_b))


@pytest.mark.parametrize("fault", ["crash", "hang"])
def test_one_slot_s_fault_stops_every_slot_unscored_and_resume_replays_the_rest(tmp_path: Path, fault: str) -> None:
    pairs = 6
    roots = _roots(pairs)
    # Pair 0's first game does not get past its first move. Pair 1 begins once pair 3 has, so pair 2 is finished and not yet
    # logged when pair 1's engine fails.
    gates = _gates(tmp_path / "gates", roots, mark=[3], hold={0: (99, 0), 1: (3, 0)})
    fault_args = ["--fault-root", f"{roots[1].split()[0]}:{fault}", "--fault-once-file", str(tmp_path / "faulted")]
    extra = ("--slots", "3", "--move-timeout-s", "3", "--engine-start-timeout-s", "100")
    out = tmp_path / "faulty"
    command = _command(out, pairs, *extra, b=fault_args, max_plies=24)
    started = time.monotonic()
    done = _run(command, out, **gates)
    # The harness gives the threads of the other slots 30 s to end. Pair 0's waits for a bestmove, so if its engine were not
    # closed first, all of them would pass; with it closed the whole run takes a few seconds.
    assert time.monotonic() - started < 30
    assert done.returncode == 1
    text = _log(out)
    assert text.count("[match] ABORTED UNSCORED in game") == 1
    # What is reported last is the failure itself, not what closing the engines after it raised. (A slot that asked for its
    # next move just then may leave a warning about it.)
    reported = [x for x in text.splitlines() if re.match(r"[\w.]+(Error|Aborted|Failure|Exit)\b.*: ", x)]
    assert re.match(r"SlotFailure: slot \d, game 3: ", reported[-1]), text[-2000:]
    assert _all_gone(_pids(out)), "an engine of another slot was left running"

    event = json.loads((out / "games.jsonl.events.jsonl").read_text().splitlines()[0])
    assert event["kind"] == ("engine_terminated" if fault == "crash" else "no_bestmove_before_deadline")
    assert (event["game_index"], event["offender"], event["offender_seat"]) == (2, "blue", "B")
    assert event["slot"] in (1, 2, 3)
    # Only the first games of the schedule are ever in the log, and here the first one was never finished.
    assert _games(out) == []
    assert "finished game(s) waited for an earlier one" in text
    assert "Score 95% CI" not in text

    assert _run(_command(out, pairs, *extra, "--resume", b=fault_args, max_plies=24), out).returncode == 0, _log(out)
    whole = tmp_path / "whole"
    assert _run(_command(whole, pairs, max_plies=24), whole).returncode == 0
    assert _content(out)["pgn"] == _content(whole)["pgn"]
    assert _content(out)["games"] == [
        {**g, "bounds": _games(out)[0]["bounds"]} for g in _content(whole)["games"]
    ]


@pytest.mark.parametrize("how", ["group", "interrupt"])
def test_a_stop_leaves_no_engine_of_any_slot(tmp_path: Path, how: str) -> None:
    """TERM to the harness's process group, as `timeout` and the launchers send it, and an interrupt to the harness alone."""
    pairs = 6
    out = tmp_path / "stopped"
    command = _command(out, pairs, "--slots", "3", a=_slow(_roots(pairs), dict.fromkeys(range(pairs), 0.1)))
    # A shell's background job ignores the interrupt, and so would every process under it.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with (out / "match.log").open("a") as log:
            proc = subprocess.Popen(command, cwd=out, env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        signal.signal(signal.SIGINT, before)
    try:
        end = time.monotonic() + 120
        while (out / "moves.csv").exists() is False or "game log ->" not in _log(out):
            assert proc.poll() is None, _log(out)
            assert time.monotonic() < end
            time.sleep(0.05)
        time.sleep(1.0)
        pids = _pids(out)
        assert len(pids) == 6
        assert all(map(_alive, pids))
        assert {os.getpgid(p) for p in pids} == {proc.pid}, "an engine outside the group outlives a stop of the group"
        if how == "group":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            os.kill(proc.pid, signal.SIGINT)
        assert proc.wait(timeout=60) != 0
        assert _all_gone(pids)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
    assert "Score 95% CI" not in _log(out)


def test_an_interrupt_while_the_engines_start_opens_no_more_and_waits_for_none(tmp_path: Path) -> None:
    """Every A engine loads for 25 s when the interrupt comes. Waiting for them, and then for the B engines, would take 50 s."""
    out = tmp_path / "starting"
    command = _command(out, 4, "--slots", "3", "--engine-start-timeout-s", "100", a=["--slow-ready", "25"], b=["--slow-ready", "25"])
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with (out / "match.log").open("a") as log:
            proc = subprocess.Popen(command, cwd=out, env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        signal.signal(signal.SIGINT, before)
    try:
        end = time.monotonic() + 60
        while len(re.findall(r"^\[match\] slot \d A   id=", _log(out), re.MULTILINE)) < 3:
            assert proc.poll() is None, _log(out)
            assert time.monotonic() < end
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGINT)
        started = time.monotonic()
        assert proc.wait(timeout=90) != 0
        assert time.monotonic() - started < 20
        assert " B " not in _log(out), "a second engine was opened after the interrupt"
        # The engines are in the harness's process group, which now has nobody left in it.
        end = time.monotonic() + 20
        while _group_is_there(proc.pid):
            assert time.monotonic() < end, "an engine was left running"
            time.sleep(0.05)
    finally:
        if _group_is_there(proc.pid):
            os.killpg(proc.pid, signal.SIGKILL)


def test_one_engine_that_fails_to_start_stops_the_start_of_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pool's third thread fails while the second one's engine loads and the first one's has not answered ``uci`` yet."""
    module = _module()
    under_way = threading.Barrier(3)
    engines = [SimpleNamespace(closed=threading.Event()) for _ in range(3)]
    asked: list[str] = []
    went_on: list[int] = []

    def close(engine: Any, *, wedged: bool) -> None:
        assert wedged
        engine.closed.set()

    def open_seat(seat: str, _say: Any, on_process: Any) -> Any:
        asked.append(seat)
        k = int(threading.current_thread().name[-1])
        if k > 0:
            on_process(engines[k])
        under_way.wait(timeout=30)
        if k == 2:
            raise RuntimeError("no net")
        if not engines[1].closed.wait(timeout=15):
            went_on.append(k)
        if k == 0:
            on_process(engines[0])   # refused: the start was stopped meanwhile
            went_on.append(k)
        raise RuntimeError("closed while loading")

    monkeypatch.setattr(module, "_release_engine", close)
    opened: list[Any] = []
    wedged: set[int] = set()
    with pytest.raises(RuntimeError, match="no net"):
        module._open_slots(3, open_seat, opened=opened, wedged=wedged)
    assert went_on == []
    assert asked == ["A", "A", "A"]
    assert all(engine.closed.is_set() for engine in engines)
    assert wedged == {id(engine) for engine in engines[1:]}
    assert opened == []


def test_an_engine_that_cannot_start_leaves_no_other_slot_behind(tmp_path: Path) -> None:
    out = tmp_path / "start"
    command = _command(out, 4, "--slots", "3", "--engine-start-timeout-s", "8", b=["--slow-ready", "30"])
    assert _run(command, out).returncode == 1
    pids = [int(x) for x in re.findall(r"slot \d+ A pid (\d+)", _log(out))]
    assert len(pids) == 3
    assert _all_gone(pids)
    assert "--engine-start-timeout-s" in _log(out)
