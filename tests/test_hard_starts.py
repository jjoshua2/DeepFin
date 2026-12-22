"""A training line with hard starts (scripts/hard_starts.py, scripts/start_proofs.py, the lever of scripts/run_table.py), on the CPU.

The rule is held against run HS's own finds; the finder's processes against a killed parent and an open device; and the line itself
is walked by the table's supervisor on a tiny net from a sealed tiny VP run, with a stub in place of Stockfish (tests/uci_stub.py)
and twelve games in place of 3,840. Nothing that the tests did not start is signalled."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.selfplay.opening import _fen_reject_reason
from chess_anti_engine.simple_rl import learn
from scripts import hard_starts as hs
from scripts import run_checks, run_table, start_proofs, tied_phase_checks, vm_checks, vp_proofs
from scripts import vp_values as v
from scripts.run_checks import Checks
from scripts.tied_prepare import read, sha
from tests import run_tiny as rt
from tests import uci_stub, vp_tiny
from tests.run_tiny import changed

GAMES, WANTED = 12, 3  # a share of a quarter
STARTS = {"start_share": 0.25}


@pytest.fixture(autouse=True)
def few(monkeypatch):
    """Twelve games a generation, and fewer generations than the panel needs."""
    monkeypatch.setattr(run_table, "N_MIN", 1)
    for module in (run_table, start_proofs):
        monkeypatch.setattr(module, "GAMES", GAMES)


# ── The rule ───────────────────────────────────────────────────────────────

HS = json.loads((Path(__file__).parent / "data/hard_starts_hs_games.json").read_text())["games"]


@pytest.mark.parametrize("game", HS, ids=[g["why"].replace(" ", "-") for g in HS])
def test_the_mistakes_are_the_ones_that_run_hs_found(game):
    """From the scores that Stockfish gave, HS's own picks of the same game, field for field."""
    row = {"gen": game["task"]["gen"], "gi": game["task"]["gi"], **{k: game[k] for k in ("plies", "picks", "scan", "check", "first")}}
    assert hs.mistakes(game["task"], hs.banked(row)) == row


def _scored(line: str, start: int, values: dict[int, tuple[int, str]], calls: list[tuple[int, int]] | None = None,
            root: str = chess.STARTING_FEN) -> dict[str, Any]:
    """The mistakes of a game in which every move is Stockfish's and the score is level, but for ``values``: ply -> (score, move)."""
    moves = line.split()

    def look(_board: Any, x: int, nodes: int) -> tuple[int, str]:
        if calls is not None:
            calls.append((x, nodes))
        return values.get(x, (0, moves[x]))

    return hs.mistakes({"gen": 5, "gi": 7, "game_id": 1, "start_ply": start, "line": f"{root} | {line}"}, look)


LONG = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c8b7 d2d4 f8e8"


def test_a_mistake_loses_a_tenth_and_two_of_a_game_lie_apart():
    """White's move at ply x loses what the score before it and the score after it (Black's view) add up to."""
    assert [p["ply"] for p in _scored(LONG, 4, {8: (120, "d2d4")})["picks"]] == [8]
    assert _scored(LONG, 4, {8: (100, "d2d4")})["picks"] == []  # 0.091 of a point
    assert _scored(LONG, 4, {8: (300, "e1g1")})["picks"] == []  # Stockfish would play it too
    assert _scored(LONG, 10, {8: (300, "d2d4")})["picks"] == []  # a move of the opening
    assert [p["ply"] for p in _scored(LONG, 4, dict.fromkeys((6, 12, 14, 18), (300, "d2d4")))["picks"]] == [6, 14]
    calls: list[tuple[int, int]] = []
    _scored(LONG, 4, {8: (300, "d2d4")}, calls)
    # The score before White's mistake makes Black's move at 7 look like one too; Stockfish would have played that. Nothing is asked twice.
    assert [c for c in calls if c[1] == hs.CHECK_NODES] == [(7, 20_000), (8, 20_000), (9, 20_000)]
    assert [x for x, nodes in calls if nodes == hs.SCAN_NODES] == list(range(4, 20))


def test_a_start_is_one_that_the_collect_accepts():
    """The finder's own test of a position says what the collect's does, whose import would load torch into the finder."""
    fens = ["7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "k7/8/1K6/8/8/8/8/7R b - - 0 1", "k7/8/8/8/8/8/8/K6R w - - 0 1",
            "k7/8/8/8/8/8/8/K6R w - - 100 80", chess.STARTING_FEN, "8/8/8/8/8/8/8/K6R w - - 0 1", "R3k3/8/8/8/8/8/8/4K3 b - - 0 1"]
    assert [hs._unplayable(chess.Board(f)) for f in fens] == [_fen_reject_reason(f) is not None for f in fens]
    assert {hs._unplayable(chess.Board(f)) for f in fens} == {True, False}
    threefold = chess.Board()
    for u in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        threefold.push_uci(u)
    assert hs._unplayable(threefold)
    line = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 h7h6 e2e4"  # after another f6g8 the position stood there three times: no start
    assert _scored(line, 4, {7: (400, "e7e5")})["picks"] != [] == _scored(line, 4, {7: (400, "f6g8")})["picks"]


def test_positions_with_few_men_are_left_out():
    """Neither searched, nor given to a list: the better move here would take the seventh man, or leaves all seven."""
    line, root = "h2h3 h7h6 a1a5 g7g6 h3h4", "7k/6pp/8/p7/8/8/7P/R3K3 w - - 0 1"
    row = _scored(line, 0, {0: (300, "h2h4")}, root=root)
    assert (row["plies"], [p["men"] for p in row["picks"]]) == (3, [7])
    assert _scored(line, 0, {0: (300, "a1a5")}, root=root)["picks"] == []


def _picks(n: int) -> list[dict[str, Any]]:
    return [{"id": f"m{i}", "line": f"line {i}", "sf": 0.6} for i in range(n)]


def test_the_list_holds_the_first_ones_that_the_net_rates_too_low():
    asked: list[list[str]] = []

    def rate(lines: list[str]) -> list[float]:
        asked.append(lines)
        return [0.45 if int(x.split()[1]) % 2 else 0.55 for x in lines]  # the odd ones pass: 0.15 below Stockfish

    raw: dict[str, float] = {}
    picks = _picks(600)
    got, read_ = hs.choose([picks[0], *picks], 200, {"line 3"}, raw, rate)
    assert [p["id"] for p in got] == [f"m{i}" for i in range(1, 402, 2) if i != 3][:200]
    assert got[0] == {**picks[1], "raw": 0.45}
    assert len(asked) == 2
    assert sorted(len(a) for a in asked) == [256, 256]
    assert len(raw) == 512
    assert read_ == int(got[-1]["id"][1:])  # one line used before is not asked for, and one that comes twice is asked for once
    again, _ = hs.choose([picks[0], *picks], 200, {"line 3"}, raw, lambda lines: pytest.fail("every value is there"))
    assert again == got
    assert len(hs.choose(picks, 400, set(), {}, rate)[0]) == 300
    edge = [{"id": "a", "line": "a", "sf": 0.6}, {"id": "b", "line": "b", "sf": 0.6}]
    assert [p["id"] for p in hs.choose(edge, 2, set(), {}, lambda lines: [0.4999, 0.5001])[0]] == ["a"]


# ── The finder's processes ─────────────────────────────────────────────────


def _tasks(n: int) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        rng, board = np.random.default_rng(i), chess.Board()
        while len(board.move_stack) < 30 and not board.is_game_over():
            board.push(list(board.legal_moves)[int(rng.integers(board.legal_moves.count()))])
        out.append({"gen": 1, "gi": i, "game_id": i, "start_ply": 4, "line": f"{chess.STARTING_FEN} | {' '.join(m.uci() for m in board.move_stack)}"})
    return out


@pytest.fixture(scope="module")
def stub(tmp_path_factory) -> str:
    return str(uci_stub.write(tmp_path_factory.mktemp("engine") / "stockfish"))


def test_the_finds_do_not_depend_on_the_number_of_processes(stub, tmp_path):
    tasks = _tasks(7)
    found = []
    for procs in (1, 3, 16):
        with hs.Search(tasks, stub, "", procs, tmp_path) as search:
            assert len(search.running) == min(procs, 7)
            found.append(search.rows())
    assert found[0] == found[1] == found[2]
    assert [r["gi"] for r in found[0]] == list(range(7))
    assert sum(len(r["picks"]) for r in found[0]) > 7
    assert all(hs.mistakes(t, hs.banked(r)) == r for t, r in zip(tasks, found[0], strict=True))


def test_a_game_on_which_the_engine_dies_is_left_out_and_said(stub, tmp_path, monkeypatch):
    tasks = _tasks(3)
    board = chess.Board()
    for u in tasks[1]["line"].partition(" | ")[2].split()[:10]:
        board.push_uci(u)
    with hs.Search(tasks, stub, "", 1, tmp_path) as search:
        whole = search.rows()
    monkeypatch.setenv("CAE_STUB_DIES", board.board_fen())
    with hs.Search(tasks, stub, "", 1, tmp_path) as search, pytest.raises(RuntimeError, match="failed twice on 1 of 3 games"):
        search.rows()
    monkeypatch.setattr(hs, "FAILED_MAX", 0.5)
    with hs.Search(tasks, stub, "", 1, tmp_path) as search:
        rows = search.rows()
    assert "EngineTerminatedError" in rows[1].pop("failed")
    assert rows == [whole[0], {"gen": 1, "gi": 1, "plies": 0, "picks": []}, whole[2]]


def test_a_search_that_hangs_or_dies_is_not_taken_for_one_that_ended(stub, tmp_path, monkeypatch):
    with hs.Search(_tasks(2), str(tmp_path / "no engine"), "", 2, tmp_path) as search, pytest.raises(RuntimeError, match="ended with 1"):
        search.rows()
    monkeypatch.setattr(hs, "SEARCH_LIMIT_S", 0.0)
    with hs.Search(_tasks(2), stub, "", 2, tmp_path) as search:
        held = [child for child, _, _ in search.running]
        with pytest.raises(RuntimeError, match="did not end within 0 s"):
            search.rows()
    assert all(child.returncode is not None for child in held)


def _family(pid: int) -> list[int]:
    """The processes that this one started, and theirs."""
    out: list[int] = []
    for q in Path("/proc").iterdir():
        if q.name.isdigit():
            try:
                parent = int((q / "stat").read_text().rpartition(")")[2].split()[1])
            except (OSError, ValueError):
                continue
            if parent == pid:
                out += [int(q.name), *_family(int(q.name))]
    return out


def _waited(ready: Any, seconds: float = 20.0) -> Any:
    end = time.monotonic() + seconds
    while not (out := ready()) and time.monotonic() < end:
        time.sleep(0.05)
    return out


SLOW = """import sys, time
for x in sys.stdin:
    w = x.split()
    if w and w[0] == 'uci':
        print('option name Threads type spin default 1 min 1 max 8')
        print('option name Hash type spin default 16 min 1 max 64')
        print('option name SyzygyPath type string default <empty>')
        print('uciok', flush=True)
    elif w and w[0] == 'isready':
        print('readyok', flush=True)
    elif w and w[0] == 'go':
        time.sleep(120)
"""


def _slow(tmp: Path) -> str:
    """An engine that never answers a search, nor reads its input meanwhile: a closed pipe does not end it."""
    body, path = tmp / "slow.py", tmp / "slow"
    body.write_text(SLOW)
    path.write_text(f"#!/bin/sh\nexec '{sys.executable}' -I '{body}'\n")
    path.chmod(0o755)
    return str(path)


def _open_files(pid: int) -> set[str]:
    out = set()
    for p in Path(f"/proc/{pid}/fd").iterdir():
        with contextlib.suppress(FileNotFoundError):  # of this process: the folder that is being read
            out.add(os.readlink(p))
    return out


def test_the_finder_and_its_engine_hold_no_device_and_no_torch(tmp_path, monkeypatch):
    """A file that this process holds open and would pass on, in place of the GPU device: neither the finder nor its engine has it."""
    device = tmp_path / "device"
    fd = os.open(device, os.O_RDWR | os.O_CREAT)
    os.set_inheritable(fd, True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # as in a training job; the finder is told that there is none
    try:
        with hs.Search(_tasks(2), _slow(tmp_path), "", 2, tmp_path / "gen_0007/starts") as search:
            both = [_waited(lambda c=c: len(_family(c.pid)) == 1 and [c.pid, *_family(c.pid)]) for c, _, _ in search.running]
            time.sleep(0.3)
            for finder, engine in both:
                assert str(device) in _open_files(os.getpid())
                assert not {str(device)} & (_open_files(finder) | _open_files(engine))
                mapped = {x.split()[-1] for x in Path(f"/proc/{finder}/maps").read_text().splitlines()}
                assert [x for x in mapped if "torch" in x or "cuda" in x] == []
                assert os.getpriority(os.PRIO_PROCESS, finder) == os.getpriority(os.PRIO_PROCESS, engine) == min(19, os.getpriority(os.PRIO_PROCESS, 0) + 15)
                assert Path(f"/proc/{finder}/environ").read_bytes().split(b"\0").count(b"CUDA_VISIBLE_DEVICES=") == 1
                assert str(tmp_path / "gen_0007/starts") in Path(f"/proc/{finder}/cmdline").read_text()  # so a resume finds it by its run
    finally:
        os.close(fd)
    assert _waited(lambda: not any(Path(f"/proc/{pid}/exe").exists() for pair in both for pid in pair), 5.0)


def test_the_finder_and_its_engine_end_with_the_job_that_is_killed(tmp_path):
    """A job of its own, killed without a chance to clean up while the engines are at work."""
    script = tmp_path / "job.py"
    script.write_text(f"import json, sys, time\nsys.path.insert(0, {str(run_table.ROOT)!r})\nfrom pathlib import Path\nfrom scripts import hard_starts as hs\n"
                      f"with hs.Search(json.loads({json.dumps(json.dumps(_tasks(2)))}), {_slow(tmp_path)!r}, '', 2, Path({str(tmp_path)!r})):\n    print('up', flush=True)\n    time.sleep(120)\n")
    job = subprocess.Popen([sys.executable, "-IB", str(script)], stdout=subprocess.PIPE)
    try:
        assert job.stdout is not None
        assert job.stdout.readline() == b"up\n"
        family = _waited(lambda: len(_family(job.pid)) == 4 and _family(job.pid))
        assert family
    finally:
        job.kill()
        job.wait()
        assert job.stdout is not None
        job.stdout.close()
    assert _waited(lambda: not any(Path(f"/proc/{pid}/exe").exists() for pid in family), 5.0)


def _by_hand(tmp: Path, engine: str, wanted: int) -> hs.Lists:
    """The files of a line's generation 1, of which four games in twelve began from its list, and the net of generation 2."""
    games = _tasks(12)
    root = f"{chess.STARTING_FEN} | "
    (tmp / "book.jsonl").write_text(hs.text_of([{"id": f"o{i}", "book": 1, "line": root + " ".join(t["line"].removeprefix(root).split()[:4])}
                                                for i, t in enumerate(games) if i % 3]))
    (tmp / "gen_0001/collect").mkdir(parents=True)
    (tmp / "gen_0001/collect/games.jsonl").write_text(hs.text_of(
        [{"game_id": 100 + i, "book": 1 if i % 3 else 0, "opening_id": f"o{i}" if i % 3 else f"m{i}", "start_ply": 4,
          "uci": t["line"].removeprefix(root).split()[4:]} for i, t in enumerate(games)]))
    (tmp / "gen_0002/train").mkdir(parents=True)
    (tmp / "gen_0002/train/model_avg.pt").write_bytes(b"net")
    return hs.Lists(loop=tmp, book=tmp / "book.jsonl", engine=engine, engine_sha256=sha(Path(engine)), syzygy="", wanted=wanted, games=4, procs=2)


def test_the_games_that_began_from_a_list_are_not_searched(stub, tmp_path):
    """The line's own games from its third generation on: the eight of the book, each whole, in an order of their own."""
    tasks = _by_hand(tmp_path, stub, 1).tasks(1)
    order = [t["gi"] for t in tasks]
    assert sorted(order) == [1, 2, 4, 5, 7, 8, 10, 11] != order
    assert [(t["gen"], t["game_id"], t["start_ply"], t["line"]) for t in tasks] == [(1, 100 + i, 4, _tasks(12)[i]["line"]) for i in order]


@pytest.mark.parametrize("failures", [1, 2])
def test_a_search_before_the_collect_that_fails_twice_ends_the_line_and_not_the_run(stub, tmp_path, monkeypatch, failures):
    """The phase takes a ValueError for a rejection of this line, and every other error for a job that crashed."""
    lists, real, calls = _by_hand(tmp_path, stub, 3), hs.Search.rows, []
    (tmp_path / "gen_0003").mkdir()  # by the phase, before it asks for the list

    def rows(self: Any) -> Any:
        calls.append(len(self.tasks))
        if len(calls) <= failures:
            raise RuntimeError("Stockfish failed twice on 3 of 4 games")
        return real(self)

    monkeypatch.setattr(hs.Search, "rows", rows)
    if failures == 2:
        with pytest.raises(ValueError, match="before generation 3 failed twice: Stockfish failed twice on 3 of 4 games"):
            lists.make(3, lambda net: lambda lines: [0.0] * len(lines))
        assert calls == [4, 4]
        assert not (lists.folder(3) / hs.LIST).exists()
    else:
        record = lists.make(3, lambda net: lambda lines: [0.0] * len(lines))
        assert (record["taken"], record["games_beside"], calls[:2]) == (3, 0, [4, 4])


def test_the_value_is_that_of_the_side_that_made_the_move(tmp_path, monkeypatch):
    """The net rates the position for the side to move, which is the opponent: its sure win is the mover's 0, its sure loss 1. It sees
    the position with the moves that led to it, as in the game: without them its values are others, and hardly a start would pass."""
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.encoding.cboard_encode import encode_cboard
    from tests.simple_rl_helpers import save_tiny_checkpoint

    said = np.log(np.array([[1, 1e-9, 1e-9], [1e-9, 1, 1e-9], [1e-9, 1e-9, 1], [0.5, 0.3, 0.2]]))  # win, draw, loss
    seen: list[Any] = []

    class Net:
        def eval(self) -> None:
            pass

        def __call__(self, x: Any) -> dict[str, Any]:
            seen.append(x)
            return {"policy": torch.zeros((len(x), 1)), "wdl": torch.from_numpy(said + 3.0)}

    net = save_tiny_checkpoint(tmp_path / "net.pt")
    monkeypatch.setattr("chess_anti_engine.uci.model_loader.load_model_from_checkpoint", lambda path, device: Net())
    lines = [t["line"] for t in _tasks(4)]
    values = hs.raw_values(net)(lines)
    assert values == pytest.approx([0.0, 0.5, 1.0, 0.35], abs=1e-6)
    assert [tuple(x.shape) for x in seen] == [(4, 175, 8, 8)]
    arch = torch.load(net, weights_only=True)["arch"]
    for line, planes in zip(lines, seen[0].numpy(), strict=True):
        root, _, moves = line.partition(" | ")
        board = chess.Board(root)
        for u in moves.split():
            board.push_uci(u)
        alone = np.asarray(encode_cboard(CBoard.from_board(chess.Board(board.fen())), input_history_encoding=arch["input_history_encoding"],
                                         input_extra_features=arch["input_extra_features"]))
        assert np.array_equal(planes[:12], alone[:12])  # the pieces of the last position
        assert not np.array_equal(planes[13:104], alone[13:104])  # the seven positions before it


def test_the_finder_starts_from_the_main_thread_only(stub, tmp_path):
    """The guard that ends a finder follows the thread that started it."""
    said: list[str] = []

    def other() -> None:
        try:
            hs.Search(_tasks(1), stub, "", 1, tmp_path).__enter__()
        except RuntimeError as exc:
            said.append(str(exc))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert said == ["the finder's processes must be started from the main thread"]


# ── The line, from the real phase code ─────────────────────────────────────


def _table(probe: str = "", n: tuple[int, int] = (2, 2), base: dict | None = None, line: str = "A", **starts: Any) -> dict:
    base = base or rt.BASE_A
    drift = {"stops_control": False} if base["value_search_weight"] else None
    out = rt.table("WS", line, base, {"C": rt._line(base, {}, n[0], (0.8, 1.25), control=True), "S": rt._line(base, STARTS, n[1], (0.8, 1.25))}, drift, probe)
    return {**out, "hard_starts": {"games": 4, "processes": 2, **starts}}


@pytest.fixture(scope="module")
def vp(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """The sealed tiny VP run."""
    root = tmp_path_factory.mktemp("vp").resolve()
    with vp_tiny.replaced(), pytest.MonkeyPatch.context() as mp:
        loop, train_jsonl = vp_tiny.parent(root, mp)
        with vp_tiny.Walk(root / "walk", vp_tiny.boundary(loop, train_jsonl)) as w:
            assert w.start() == 0
        yield SimpleNamespace(run=w.run, probe=sha(w.run / "A/loop/probe.npz"), engine=sha(root / "stockfish"))


class _around:
    """vp_tiny's replacements, twelve games, and the stub as the registered engine."""

    def __init__(self, vp: SimpleNamespace, **more: Any) -> None:
        self.held: list[Any] = [vp_tiny.replaced(), patch.object(v, "DRIFT_PROBE", vp.probe), patch.object(run_checks, "SF_SHA", vp.engine),
                                patch.object(run_table, "N_MIN", 1), *(patch.object(m, "GAMES", GAMES) for m in (run_table, start_proofs)),
                                *(patch.object(hs, k, x) for k, x in {"TOP_UP": 3, "SAMPLE_GAMES": 2, **more}.items())]

    def __enter__(self) -> None:
        for x in self.held:
            x.__enter__()

    def __exit__(self, *exc: Any) -> None:
        for x in reversed(self.held):
            x.__exit__(*exc)


def _walk(vp: SimpleNamespace, tmp: Path, table: dict) -> SimpleNamespace:
    with rt.Walk(tmp, table, vp.run) as w:
        code = w.start()
        said = {k: read(w.run / f"{k}.json") if (w.run / f"{k}.json").exists() else {} for k in ("end", "stopped")}
        again: list[int] = []
        real = hs.Lists.audit

        def audit(self: hs.Lists, g: int, *, full: bool = False) -> dict[str, Any]:
            again.extend([g] if full else [])
            return real(self, g, full=full)

        with patch.object(hs.Lists, "audit", audit):
            recount = w.recount() if code == 0 else None
        return SimpleNamespace(run=w.run, code=code, table=table, start=dict(w.a), recount=recount, again=again, **said)


@pytest.fixture(scope="module")
def walked(vp, tmp_path_factory) -> SimpleNamespace:
    with _around(vp):
        out = _walk(vp, tmp_path_factory.mktemp("ws"), _table(vp.probe))
    assert out.code == 0, out.stopped
    return out


def test_a_line_plays_its_own_mistakes_and_shows_it(walked):
    base = walked.start["bases"]["S"]
    rows = {r["generation"]: r["lever"]["collect"]["starts"] for r in walked.end["generations"]["S"]}
    assert list(rows) == walked.again == [base + 1, base + 2]  # and the offline recount found every mistake again
    for g, shown in rows.items():
        gen = walked.run / f"S/loop/gen_{g:04d}"
        games, book = hs.rows_of(gen / "collect/games.jsonl"), hs.rows_of(walked.run / f"C/loop/gen_{g:04d}/collect/games.jsonl")
        listed = hs.rows_of(gen / "starts/list.jsonl")
        assert (shown["taken"], shown["share_of_games"], len(listed), sum(x["start_source"] == "list" for x in games)) == (3, 0.25, 3, 3)
        assert {x["opening_id"] for x in games if x["start_source"] == "list"} == {p["id"] for p in listed}
        assert {p["gen"] for p in listed} == {g - 2}
        assert all(p["sf"] - p["raw"] >= hs.VET and p["loss"] >= hs.LOSS for p in listed)
        # The judge is the net that plays the generation, and no other net of the line has its digest.
        nets = [sha(gen.with_name(f"gen_{h:04d}") / "train/model_avg.pt") for h in (g - 2, g - 1, g)]
        assert (read(gen / "starts/list.json")["net_sha256"], len(set(nets))) == (nets[1], 3)
        # Every other game has the control's opening, at the control's place.
        theirs = {x["dole_index"]: x["opening_id"] for x in book}
        assert {x["dole_index"]: x["opening_id"] for x in games if x["start_source"] == "book"}.items() < theirs.items()
        assert 0 < shown["share_of_rows"] < 1
        assert 0 < shown["share_of_value_loss"] < 1
        assert shown["list"]["rows"] + shown["book"]["rows"] == sum(x["rows"] for x in games)
    first, second = rows.values()
    assert (first["made"]["games_beside"], second["made"]["games_beside"]) == (0, 4)
    assert first["made"]["games_before"] >= 4
    assert first["searched_beside"]["games"] == 4
    assert "searched_beside" not in second
    lines = [p["line"] for g in rows for p in hs.rows_of(walked.run / f"S/loop/gen_{g:04d}/starts/list.jsonl")]
    assert len(set(lines)) == 6
    assert "starts" not in walked.end["generations"]["C"][0]["lever"]["collect"]
    assert not list((walked.run / "C").rglob("starts"))


def test_the_settings_name_the_list_by_the_run_folder(walked):
    """The recorded settings are equal in every generation and hold no path of the host; the record beside them has the file."""
    base = walked.start["bases"]["S"]
    for g in (base + 1, base + 2):
        c = read(walked.run / f"S/loop/gen_{g:04d}/collect/manifest.json")
        assert (c["config"]["settings"]["start_share"], c["config"]["settings"]["start_lines"]) == (0.25, "{run_dir}/gen_{generation}/starts/list.jsonl")
        assert c["start_lines"]["path"] == str(walked.run / f"S/loop/gen_{g:04d}/starts/list.jsonl")
        assert not {"start_share", "start_lines"} & set(read(walked.run / f"C/loop/gen_{g:04d}/collect/manifest.json")["config"]["settings"])


@pytest.fixture
def copied(walked, vp, tmp_path) -> Iterator[Any]:
    """Line S's second generation on a copy of the run, for a test to spoil: (run, its folder, what the audit says). The copy is made
    of links, for a run is large, and is gone after the test; ``_put`` is the only way to write in it."""
    run = tmp_path / walked.run.name
    shutil.copytree(walked.run, run, copy_function=os.link)
    for p in run.rglob("*.json*"):
        text = p.read_text()
        if str(walked.run) in text:
            _put(p, text.replace(str(walked.run), str(run)))
    checks = Checks(walked.table)
    g = walked.start["bases"]["S"] + 2
    with _around(vp), patch.object(Checks, "registered", lambda *a: True):
        def shown(line: str = "S", at: int = g) -> dict:
            phase = checks.phase(run, line, at)
            assert phase.lists is not None
            return start_proofs.starts_shown(line, phase.lists, at, run / f"C/loop/gen_{at:04d}/collect", weighting="sqrt", holdout_frac=0.25)

        assert shown()["taken"] == WANTED
        yield SimpleNamespace(run=run, gen=run / f"S/loop/gen_{g:04d}", control=run / f"C/loop/gen_{g:04d}", g=g, shown=shown, checks=checks)
    shutil.rmtree(run)


def _put(path: Path, text: str) -> None:
    """A new file in place of the old one, whose text the run itself still has."""
    path.unlink(missing_ok=True)
    path.write_text(text)


def _rewrite(path: Path, change: Any) -> None:
    _put(path, json.dumps(change(read(path))) if path.suffix == ".json" else change(path.read_text()))


def _lines(change: Any) -> Any:
    return lambda text: "".join(x + "\n" for x in change(text.splitlines()))


def _recorded(**said: Any) -> Any:
    return lambda m: {**m, "start_lines": {**m["start_lines"], **said}}


SPOILED = {
    "one start fewer than wanted": ("collect/manifest.json", _recorded(taken=2), "the collect recorded"),
    "a list used before": ("collect/manifest.json", _recorded(cursor_before=3), "the collect recorded"),
    "another file": ("collect/manifest.json", _recorded(sha256="0" * 64), "the collect recorded"),
    "rows that the collect changed": ("collect/start_lines.jsonl", _lines(lambda x: x[::-1]), "are not the list"),
    "the list": ("starts/list.jsonl", _lines(lambda x: x[::-1]), "the list is not the choice"),
    "a value of the net": ("starts/vet.jsonl", _lines(lambda x: [json.dumps({**json.loads(r), "raw": 0.0}) for r in x]), "the list is not the choice|its record"),
    "a missing value": ("starts/vet.jsonl", _lines(lambda x: x[1:]), "a value of the net is missing"),
    "the record of the list": ("starts/list.json", lambda r: {**r, "taken": 2}, "its record says otherwise"),
    "a game that is not where it was dealt": ("collect/starts.txt", _lines(lambda x: x[::-1]), "a start is not at its place"),
    "a game counted to the wrong source": ("collect/games.jsonl", lambda t: t.replace('"start_source": "book"', '"start_source": "list"', 1), "games from the list and the book")}


@pytest.mark.parametrize("what", SPOILED)
def test_the_proof_refuses(copied, what):
    name, change, why = SPOILED[what]
    _rewrite(copied.gen / name, change)
    with pytest.raises(ValueError, match=why):
        copied.shown()


def test_the_proof_refuses_other_rows_under_a_seal_of_their_own(copied):
    """The rows that the collect kept are compared with the list itself, not only with the collect's own digest of them."""
    used, manifest = copied.gen / "collect/start_lines.jsonl", copied.gen / "collect/manifest.json"
    _rewrite(used, _lines(lambda x: x[::-1]))
    _rewrite(manifest, lambda m: {**m, "outputs": {**m["outputs"], "start_lines": {"path": str(used), "sha256": sha(used)}}})
    with pytest.raises(ValueError, match="are not the list"):
        copied.shown()


def test_the_proof_refuses_another_opening_beside_the_list(copied):
    """A game that is not of the list and has not the control's opening."""
    listed = set(start_proofs.places(read(copied.gen / "collect/manifest.json")))
    at = next(i for i in range(GAMES) if i not in listed)
    _rewrite(copied.control / "collect/starts.txt", _lines(lambda x: [*x[:at], f"{x[at]} a2a3", *x[at + 1:]]))
    with pytest.raises(ValueError, match="1 games beside the list have another opening than the control's"):
        copied.shown()
    _rewrite(copied.control / "collect/starts.txt", _lines(lambda x: [*x[:at], x[at].removesuffix(" a2a3"), *x[at + 1:]]))
    _rewrite(copied.control / "collect/starts.txt", _lines(lambda x: [f"{r} a2a3" if i in listed else r for i, r in enumerate(x)]))
    copied.shown()  # the listed games' places are the list's


def test_the_audit_refuses_a_search_that_was_not_the_planned_one(copied):
    """The search beside the generation before: other games, a mistake that the scores do not show, or one of another list."""
    path = copied.gen.with_name(f"gen_{copied.g - 1:04d}") / "starts/next.jsonl"
    whole, said = path.read_text(), path.with_name("next.json").read_text()

    def spoil(change: Any, **more: Any) -> None:
        _put(path, whole)
        _rewrite(path, _lines(lambda x: [json.dumps(r) for r in change([json.loads(y) for y in x])]))
        _put(path.with_name("next.json"), json.dumps({**json.loads(said), "sha256": sha(path), **more}))

    listed = {(p["gi"], p["ply"]) for p in hs.rows_of(copied.gen / "starts/list.jsonl")}
    spoil(lambda rows: rows[1:])
    with pytest.raises(ValueError, match="the games searched"):
        copied.shown()
    spoil(lambda rows: [{**r, "check": {k: [0, m] for k, (_, m) in r["check"].items()}} for r in rows])
    with pytest.raises(ValueError, match="is no mistake of its game"):
        copied.shown()
    spoil(lambda rows: rows, **{"for": copied.g + 1})
    with pytest.raises(ValueError, match=f"not the search for the list of generation {copied.g}"):
        copied.shown()
    _put(path, f"{whole}\n")
    with pytest.raises(ValueError, match=f"not the search for the list of generation {copied.g}"):
        copied.shown()
    _put(path, whole)
    _put(path.with_name("next.json"), said)
    assert listed
    assert copied.shown()


def test_no_list_repeats_a_line_of_an_earlier_one(copied):
    """What the choice leaves out is every line from which this line's earlier generations began a game."""
    lists = copied.checks.phase(copied.run, "S", copied.g).lists
    assert lists is not None
    first, second = ({p["line"] for p in hs.rows_of(lists.folder(g) / hs.LIST)} for g in (copied.g - 1, copied.g))
    assert lists.used(copied.g - 1) == set()
    assert lists.used(copied.g) == first
    assert lists.used(copied.g + 1) == first | second
    with patch.object(hs.Lists, "used", lambda self, g: {min(second)}), pytest.raises(ValueError, match=r"the list is not the choice|a value of the net is missing"):
        copied.shown()  # a start that an earlier list had


def test_the_next_list_would_come_from_the_book_games_that_the_line_played(copied):
    """No tiny run is long enough to play it: the games that the finder would read for the line's fourth list."""
    lists = copied.checks.phase(copied.run, "S", copied.g).lists
    assert lists is not None
    games = hs.rows_of(copied.gen / "collect/games.jsonl")
    assert sorted(t["gi"] for t in lists.tasks(copied.g)) == [i for i, x in enumerate(games) if x["start_source"] == "book"]
    assert len(lists.tasks(copied.g)) == GAMES - WANTED


def test_a_recount_finds_the_mistakes_again(copied, monkeypatch):
    """Offline: from the sealed scores, from the engine on a sample of games, and from the net on a sample of values."""
    lists = copied.checks.phase(copied.run, "S", copied.g).lists
    assert lists is not None
    lists.audit(copied.g, full=True)
    with monkeypatch.context() as m:
        m.setattr(hs, "raw_values", lambda net: lambda lines: [0.99] * len(lines))
        with pytest.raises(ValueError, match="the net's values"):
            lists.audit(copied.g, full=True)
    with monkeypatch.context() as m:
        real = hs.find
        m.setattr(hs, "find", lambda *a: ({**r, "plies": 0} for r in real(*a)))
        with pytest.raises(ValueError, match="Stockfish reads game"):
            lists.audit(copied.g, full=True)
    for gap, why in ((100, "the mistakes of game"), (2, "the mistakes of game|no score of ply")):  # another rule than the finder's
        with monkeypatch.context() as m:
            m.setattr(hs, "GAP", gap)
            with pytest.raises(ValueError, match=why):
                lists.audit(copied.g, full=True)
    with monkeypatch.context() as m:
        m.setattr(run_checks, "SF_SHA", "0" * 64)
        other = copied.checks.phase(copied.run, "S", copied.g).lists
        assert other is not None
        with pytest.raises(ValueError, match="its record says otherwise"):
            other.audit(copied.g)
        with pytest.raises(ValueError, match="not the registered binary"):
            other.make(copied.g)


def test_the_receipt_seals_what_the_next_list_is_made_from(copied):
    gen = copied.gen.with_name(f"gen_{copied.g - 1:04d}")
    phase = copied.checks.phase(copied.run, "S", copied.g - 1)
    assert set(phase.receipt(None)["starts"]) == {"list.jsonl", "list.json", "vet.jsonl", "searched.jsonl", "next.jsonl", "next.json"}
    assert "starts" not in copied.checks.phase(copied.run, "C", copied.g).receipt(None)
    following = copied.checks.phase(copied.run, "S", copied.g)
    with patch.object(run_checks.VpPhase, "check_parent", lambda self: None):
        following.check_parent()
        _rewrite(gen / "starts/next.jsonl", lambda t: f"{t}\n")
        with pytest.raises(ValueError, match="previous starts seal"):
            following.check_parent()


# ── A list that cannot be made, and a search that failed ───────────────────


def test_a_line_without_enough_starts_ends_alone(vp, tmp_path, capsys):
    """No mistake is one that the net rates too low: every game of the generation was searched, and the control goes on."""
    with _around(vp, VET=1.5):
        out = _walk(vp, tmp_path, _table(vp.probe))
    base = out.start["bases"]["S"]
    assert out.code == 0 or (out.run / "PAUSE").exists()
    said = read(out.run / f"S/loop/gen_{base + 1:04d}/invalid.json")
    assert (said["stage"], said["reason"]) == ("settings", f"ValueError: too few hard starts: 0 of 3 in all 12 book games of generation {base - 1}")
    assert len(hs.rows_of(out.run / f"S/loop/gen_{base + 1:04d}/starts/searched.jsonl")) == GAMES
    assert not (out.run / f"S/loop/gen_{base + 1:04d}/collect").exists()
    assert "PAUSE" in capsys.readouterr().out  # the first rounds' restart rule, as for every rejection


def test_a_search_that_failed_beside_the_collect_is_made_up_by_the_next_job(vp, tmp_path, monkeypatch):
    real, calls = hs.Search.rows, []

    def rows(self: Any) -> Any:
        calls.append(len(self.tasks))
        if len(calls) == 2:
            raise RuntimeError("a finder process was killed")
        return real(self)

    monkeypatch.setattr(hs.Search, "rows", rows)
    with _around(vp):
        out = _walk(vp, tmp_path, _table(vp.probe))
    assert out.code == 0, out.stopped
    base = out.start["bases"]["S"]
    first, second = (r["lever"]["collect"]["starts"] for r in out.end["generations"]["S"])
    assert "searched_beside" not in first
    assert (second["made"]["games_beside"], second["made"]["games_before"]) == (0, 4 + 3 * ((second["made"]["games_before"] - 4) // 3))
    log = (out.run.parent / f"S-{base + 1}.child.log").read_text()
    assert f"the search beside generation {base + 1} failed, the next job searches before its collect: a finder process was killed" in log


# ── What the learn step makes of the listed games ──────────────────────────


def test_the_held_out_reading_is_of_book_games_only(walked):
    g = walked.start["bases"]["S"] + 1
    loop = walked.run / "S/loop"
    t = read(loop / f"gen_{g:04d}/train/manifest.json")
    games = hs.rows_of(loop / f"gen_{g:04d}/collect/games.jsonl")
    held = [x for x in games if learn.is_holdout_game(x["game_id"], 0.25)]
    rows = {s: sum(x["rows"] for x in held if x["start_source"] == s) for s in ("list", "book")}
    assert (t["summary"]["holdout_rows"], t["summary"]["holdout_start_rows"]) == (rows["book"], rows["list"])
    settings = learn.TrainSettings(**t["config"]["settings"])
    ids = {x["game_id"] for x in games if x["start_source"] == "list"}
    train, holdout, _, row_ids = learn.load_window(loop, g, settings)
    every = {h: learn._generation_meta(loop, h)["game_id"] for h in (g - 1, g)}
    trained = np.concatenate([every[h][row_ids[row_ids[:, 0] == h, 1]] for h in (g - 1, g)])
    assert not any(learn.is_holdout_game(int(x), 0.25) for x in np.unique(trained))
    assert len(train["x"]) == len(trained)
    assert len(holdout["x"]) == rows["book"]
    # With every game held out nothing hides behind the ids that this seed drew: the listed games' rows are the ones left out.
    with patch.object(learn, "is_holdout_game", lambda gid, frac: True):
        _, holdout, _, _ = learn.load_window(loop, g, settings)
        assert len(holdout["x"]) == sum(x["rows"] for x in games if x["game_id"] not in ids) < len(every[g])
        assert learn.held_out_start_rows(loop, g, settings) == sum(x["rows"] for x in games if x["game_id"] in ids) > 0
    assert learn.held_out_start_rows(walked.run / "C/loop", g, settings) is None
    # A hold-out that took listed games only leaves nothing to read, and says so before the phase trains.
    with patch.object(learn, "holdout_mask", lambda meta, frac: np.isin(meta["game_id"], sorted(ids))):
        said = learn.check_holdout_split(loop, g, settings)
        assert said is not None
        assert "no book game was held out" in said
        assert "neither trained on nor read" in said
        said = learn.check_holdout_split(walked.run / "C/loop", g, settings)  # the control has none of those games
        assert said is not None
        assert "no game was held out" in said
    with patch.object(learn, "holdout_mask", lambda meta, frac: np.isin(meta["game_id"], [x["game_id"] for x in games[:4]])):
        assert learn.check_holdout_split(loop, g, settings) is None  # of four games one is not the list's
    assert "holdout_start_rows" not in read(walked.run / f"C/loop/gen_{g:04d}/train/manifest.json")["summary"]


def test_the_oldest_audit_counts_the_same_rows(tmp_path, monkeypatch):
    """scripts/tied_phase_checks.py: the held-out rows that are read, and beside them those of listed games; without a list its
    row is the one it always was."""
    def game(i: int, source: str | None) -> dict:
        return {"game_id": i, "dole_index": i, "rows": 1 + i % 3, "total_plies": 16 + 4 * (1 + i % 3), "start_ply": 16, "resolution": "natural", "result": "1-0",
                "resign": {"value": -0.95, "side": "black", "played_out": i % 10 == 0, "wrong": False} if i % 2 == 0 else None,
                **({} if source is None else {"start_source": source})}

    def counted(source: Any) -> dict:
        games = [game(i, source(i)) for i in range(3840)]
        for x in games:
            if x["resign"] is not None:
                x["resolution"] = "natural" if x["resign"]["played_out"] else "resign"
        path = tmp_path / "games.jsonl"
        path.write_text(hs.text_of(games))
        rows, plies = sum(x["rows"] for x in games), sum(x["total_plies"] - x["start_ply"] for x in games)
        played = sum(x["resign"] is not None and x["resign"]["played_out"] for x in games)
        stats = {"games": 3840, "rows": rows, "policy_rows": rows, "rows_by_search_budget": {"100": rows}, "mean_plies_after_book": plies / 3840, "wall_seconds": 1.0,
                 "resign": {"consecutive": 1, "false_max": 0.05, "min_ply": 0, "games": 3840, "triggered": 1920, "played_out": played, "played_out_wrong": 0,
                            "resigned": 1920 - played, "threshold": -0.9, "playthrough": 0.1, "counts_plies": "full_search_only"}}
        return tied_phase_checks.game_counts(path, stats)

    monkeypatch.setattr(tied_phase_checks, "require", lambda ok, what: ok or what == "resignation share or playthrough rate" or pytest.fail(what))
    plain, listed = counted(lambda i: None), counted(lambda i: "list" if i % 4 == 0 else "book")
    held = [i for i in range(3840) if learn.is_holdout_game(i, 0.05)]
    assert "holdout_starts" not in plain
    assert plain["holdout"] == sum(1 + i % 3 for i in held)
    assert listed == {**plain, "holdout": sum(1 + i % 3 for i in held if i % 4), "holdout_starts": sum(1 + i % 3 for i in held if i % 4 == 0)}
    assert listed["holdout_starts"] > 0


@pytest.fixture(scope="module")
def blended(vp, tmp_path_factory) -> SimpleNamespace:
    """The same lever after line B, whose value target is half the search's: the listed games learn from the result alone."""
    with _around(vp):
        out = _walk(vp, tmp_path_factory.mktemp("blend"), _table(vp.probe, base=rt.BASE_B, line="B"))
    assert out.code == 0, out.stopped
    return out


def test_after_a_blend_the_listed_games_learn_from_the_result_alone(blended):
    base = blended.start["bases"]["S"]
    for r in blended.end["generations"]["S"]:
        t = read(blended.run / f"S/loop/gen_{r['generation']:04d}/train/manifest.json")
        assert t["config"]["settings"]["start_rows_result_only"] is True
        target, counts = r["lever"]["value_target"], t["summary"]["targets"]
        assert target["mix"] == 0.5
        assert target["result_only_rows"] == counts["value_start_rows_result_only"] > 0
        assert target["effective"] == pytest.approx(1 - target["result_only_rows"] / target["rows"], abs=0.02)
        assert target["effective"] < 0.98
    assert "start_rows_result_only" not in read(blended.run / f"C/loop/gen_{base + 1:04d}/train/manifest.json")["config"]["settings"]
    assert "result_only_rows" not in blended.end["generations"]["C"][0]["lever"]["value_target"]


def test_the_rows_of_listed_games_are_the_ones_that_lose_the_search(blended):
    """Row for row: the target that is trained, against the games' own records."""
    g, loop = blended.start["bases"]["S"] + 2, blended.run / "S/loop"
    settings = learn.TrainSettings(**read(loop / f"gen_{g:04d}/train/manifest.json")["config"]["settings"])
    rows, _, _, row_ids = learn.load_window(loop, g, settings)
    rows, _ = learn.prepare_targets(rows, settings)
    before = {k: np.array(x) for k, x in rows.items()}
    n = learn.result_only_start_rows(loop, row_ids, rows)
    ids = {h: learn._generation_meta(loop, h)["game_id"] for h in (g - 1, g)}
    listed = {h: {x["game_id"] for x in hs.rows_of(loop / f"gen_{h:04d}/collect/games.jsonl") if x.get("start_source") == "list"} for h in ids}
    mine = np.asarray([int(ids[h][i]) in listed[h] for h, i in row_ids.tolist()])
    assert mine.any()
    assert not mine.all()
    assert n == int(before["has_search_wdl"][mine].astype(bool).sum())
    assert not rows["has_search_wdl"][mine].any()
    assert np.array_equal(rows["has_search_wdl"][~mine], before["has_search_wdl"][~mine])
    assert all(np.array_equal(rows[k], before[k]) for k in before if k != "has_search_wdl")
    control = blended.run / "C/loop"
    theirs, _, _, their_ids = learn.load_window(control, g, settings)
    with pytest.raises(ValueError, match="no row of this phase comes from a game of a start list"):
        learn.result_only_start_rows(control, their_ids, theirs)
    with pytest.raises(ValueError, match="would change nothing"):
        dataclasses.replace(settings, value_search_weight=0.0).validate()


@pytest.mark.parametrize(("said", "why"), [
    ({"realised_search_wdl_effective_frac": 1.0}, "proof of the listed games' target"),
    ({"targets": {"value_start_rows_result_only": 0}}, "proof of the value target's sources"),
    ({"targets": {"value_start_rows_result_only": None}}, "proof of the value target's sources")])
def test_the_proof_of_the_target_refuses_listed_rows_that_kept_the_search(blended, said, why):
    g, loop = blended.start["bases"]["S"] + 1, blended.run / "S/loop"
    t = read(loop / f"gen_{g:04d}/train/manifest.json")
    limits = Checks(blended.table).t.lines["S"].limits
    window = [loop / f"gen_{h:04d}/collect" for h in (g - 1, g)]
    frac = t["config"]["settings"]["holdout_frac"]
    assert vp_proofs.value_mix_shown("S", 0.5, t["summary"], window, frac, limits, result_only=True)["result_only_rows"] > 0
    summary = {**t["summary"], **said, "targets": {**t["summary"]["targets"], **said.get("targets", {})}}
    if summary["targets"]["value_start_rows_result_only"] is None:
        del summary["targets"]["value_start_rows_result_only"]
    with pytest.raises(ValueError, match=why):
        vp_proofs.value_mix_shown("S", 0.5, summary, window, frac, limits, result_only=True)
    with pytest.raises(ValueError, match="proof of the value"):  # and a line that should not have done it is refused too
        vp_proofs.value_mix_shown("S", 0.5, t["summary"], window, frac, limits)


# ── The table ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("path", "value", "why"), [
    (("hard_starts",), None, "a table must say how the lists are made"),
    (("hard_starts", "games"), 2, "hard_starts.games: 2 is no value"),
    (("hard_starts", "games"), 13, "hard_starts.games: 13 is no value"),
    (("hard_starts", "processes"), 0, "hard_starts.processes: 0 is no value"),
    (("hard_starts", "processes"), 17, "hard_starts.processes: 17 is no value"),
    (("hard_starts", "vet"), 0.1, "nothing reads hard_starts.vet"),
    (("lines", "S", "change", "start_share"), 0.2, "0.2 is no value"),
    (("lines", "S", "change", "start_share"), 0.75, "0.75 is no value"),
    (("lines", "S", "change", "start_share"), 0.0, "that is the base line's own is no change"),
    (("lines", "S", "change", "value_search_weight"), 1.0, "every other line one lever"),
    (("lines", "S", "limits", "measured_at", "line", "start_share"), 0.0, "limits were measured at other settings")])
def test_a_table_with_hard_starts_that_cannot_be_run_or_proved_is_refused(path, value, why):
    run_table.Table(_table())
    with pytest.raises(ValueError, match=why):
        run_table.Table(changed(_table(), path, value))


def test_a_table_without_hard_starts_says_so():
    table = rt.after_a()
    assert run_table.Table(table).hard_starts is None
    with pytest.raises(ValueError, match="null when none has"):
        run_table.Table({**table, "hard_starts": {"games": 12, "processes": 5}})


def test_a_line_can_continue_a_line_that_has_hard_starts():
    """The control inherits the share, its list and, beside a blend, the target; a line can take them away again."""
    base = {**rt.BASE_B, **STARTS}
    out = rt.table("WT", "S", base, {"C": rt._line(base, {}, 1, (0.8, 1.25), control=True), "D": rt._line(base, {"start_share": 0.0}, 1, (0.8, 1.25)),
                                     "E": rt._line(base, {"value_search_weight": 0.0}, 1, (0.8, 1.25))}, {"stops_control": False})
    checks = Checks({**out, "hard_starts": {"games": 4, "processes": 2}})
    assert {x: line.starts for x, line in checks.t.lines.items()} == {"C": 3, "D": 0, "E": 3}
    roster, recorded = checks.roster(), {"start_share": 0.25, "start_lines": hs.TEMPLATE}
    learned = {"value_search_weight": 1.0, "start_rows_result_only": True}
    assert checks.line_settings(roster["C"], recorded, learned) == (recorded, learned)
    assert checks.line_settings(roster["D"], recorded, learned) == ({}, {"value_search_weight": 1.0})
    assert checks.line_settings(roster["E"], recorded, learned) == (recorded, {"value_search_weight": 0.0})


def test_a_fork_takes_the_rows_of_the_lists_along(copied, monkeypatch):
    """scripts/vm_checks.py's inventory, which the tiny runs replace: a collect that began games from a list seals one output more,
    and the last generation's folder of its list stays behind."""
    loop, b = copied.gen.parent, copied.g
    monkeypatch.setattr(vm_checks, "TRAIN", {k: x for k, x in vm_checks.TRAIN.items() if not k.startswith("snapshot")})
    for g in range(1, b + 1):  # the tiny runs have no snapshot at step 125, and no seal of the two generations before them
        manifest = loop / f"gen_{g:04d}/train/manifest.json"
        _rewrite(manifest, lambda m: {**m, "git": {**m["git"], "dirty": False}, "outputs": {k: x for k, x in m["outputs"].items() if not k.startswith("snapshot")}})
        collected = loop / f"gen_{g:04d}/collect/manifest.json"
        _rewrite(collected, lambda m: {**m, "git": {**m["git"], "dirty": False}})
    last = loop / f"gen_{b:04d}/train/snapshots/step_125/snapshot.json"
    last.parent.mkdir(parents=True, exist_ok=True)
    _put(last, "{}")
    for q in (last.parents[1]).rglob("*"):
        if q.is_file() and q != last:
            q.unlink()
    items = vm_checks.inventory(loop, b)
    assert {x for x in items if x.endswith("start_lines.jsonl")} == {f"gen_{g:04d}/collect/start_lines.jsonl" for g in (b - 1, b)}
    assert not any("/starts/" in x for x in items)
    _rewrite(copied.gen / "collect/start_lines.jsonl", lambda t: f"{t}\n")
    with pytest.raises(ValueError, match="seal differs"):
        vm_checks.inventory(loop, b)
    _rewrite(copied.gen / "collect/start_lines.jsonl", lambda t: t[:-1])
    _rewrite(copied.gen / "collect/manifest.json", lambda m: {k: x for k, x in m.items() if k != "start_lines"})
    with pytest.raises(ValueError, match="unexpected outputs"):
        vm_checks.inventory(loop, b)


def test_a_job_without_the_lever_does_what_it_did(walked):
    """The control's hooks do nothing: no list, no process, no file, no word in its log."""
    phase = Checks(walked.table)
    base = walked.start["bases"]["C"]
    with patch.object(Checks, "registered", lambda *a: True), patch.object(hs.Search, "__enter__", lambda self: pytest.fail("a finder was started")):
        control = phase.phase(walked.run, "C", base + 1)
        control.before_collect()
        with control.beside_collect():
            pass
    assert control.lists is None
    assert "hard starts" not in (walked.run.parent / f"C-{base + 1}.child.log").read_text()
    said = (walked.run.parent / f"S-{base + 1}.child.log").read_text()
    assert said.count("hard starts {") == 1
    assert '"taken": 3' in said


def test_the_example_table_is_not_changed_by_its_use():
    table = _table()
    held = copy.deepcopy(table)
    Checks(table).roster()
    assert table == held
