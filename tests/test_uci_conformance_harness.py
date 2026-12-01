"""Scripted-stdin UCI conformance harness: the real engine subprocess, a tiny
deterministic CPU net, and the protocol invariants a match depends on.

Every test drives ``python -m chess_anti_engine.uci`` through its stdin exactly
as a GUI (python-chess in ``scripts/match_vs_uci.py``, cutechess) would, and
checks what comes back on stdout:

* the handshake: ``id``, every ``option`` line well formed, ``uciok``;
  ``isready`` answered at any time, including mid-search;
* ``ucinewgame`` resets the search (same position, same answer);
* ``position``: castling in both spellings, en passant, under-promotion,
  repetition / 50-move roots, and rejected input that must not desync;
* ``go``: each kind answered by exactly ONE legal ``bestmove``; every ``info``
  line well formed with a PV legal from the root; ``stop`` / ``quit`` / EOF
  while searching;
* time management: a long think must not lock the sudden-death at-once rule,
  and a ``go`` naming only the opponent's clock must still answer;
* tablebases: a TB root plays a DTZ-optimal move on the committed 3-man
  fixture; a missing SyzygyPath is a clean refusal.

The net is ``ModelConfig(kind="tiny")`` with a fixed seed and the classic
single-walker Gumbel search (no root noise), so a search is reproducible.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import chess
import chess.syzygy
import pytest
import torch

from chess_anti_engine.model import ModelConfig, build_model
from tests._child_env import gpu_free_env

REPO_ROOT = Path(__file__).resolve().parents[1]
TB_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "syzygy_3man"

_OPTION_TYPES = {"check", "spin", "combo", "button", "string"}
_INFO_KEYS_WITH_INT = {
    "depth", "seldepth", "multipv", "nodes", "nps", "time", "hashfull", "tbhits",
}


def _write_checkpoint(root: Path) -> Path:
    import json

    ckpt = root / "checkpoint_000001"
    ckpt.mkdir(parents=True)
    torch.manual_seed(0)
    model = build_model(ModelConfig(kind="tiny"))
    torch.save({"model": model.state_dict(), "step": 0}, ckpt / "trainer.pt")
    (root / "params.json").write_text(
        json.dumps({"model": "tiny", "input_extra_features": "v2_threats"}),
    )
    return ckpt


class UciProc:
    """One engine subprocess. stdout lines are timestamped on arrival by a
    reader thread; stderr goes to a file (the engine logs there)."""

    def __init__(self, checkpoint: Path, log_dir: Path, *extra: str) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        self._stderr = (log_dir / f"stderr_{time.monotonic_ns()}.log").open("w")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "chess_anti_engine.uci",
             "--checkpoint", str(checkpoint), "--device", "cpu", "--no-compile", *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            text=True, bufsize=1, env=gpu_free_env(env), cwd=REPO_ROOT,
        )
        self._q: queue.Queue[tuple[float, str | None]] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in iter(self.proc.stdout.readline, ""):
            self._q.put((time.monotonic(), line.rstrip("\n")))
        self._q.put((time.monotonic(), None))

    def send(self, line: str) -> float:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return time.monotonic()

    def read_until(self, token: str, timeout_s: float = 60.0) -> list[tuple[float, str]]:
        """Lines up to and including the first whose first word is ``token``."""
        out: list[tuple[float, str]] = []
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no {token!r} within {timeout_s} s; got {out[-10:]}")
            try:
                at, line = self._q.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError(f"engine exited before {token!r}; got {out[-10:]}")
            out.append((at, line))
            if line.split(" ", 1)[0] == token:
                return out

    def drain(self, settle_s: float = 0.3) -> list[str]:
        time.sleep(settle_s)
        out: list[str] = []
        while True:
            try:
                _, line = self._q.get_nowait()
            except queue.Empty:
                return out
            if line is not None:
                out.append(line)

    def handshake(self, *setoptions: str) -> list[str]:
        self.send("uci")
        lines = [line for _, line in self.read_until("uciok")]
        for opt in setoptions:
            self.send(opt)
        self.send("isready")
        lines += [line for _, line in self.read_until("readyok", timeout_s=180.0)]
        return lines

    def go(self, position: str, go: str, timeout_s: float = 60.0) -> tuple[list[str], float]:
        """Send ``position`` + ``go``; the lines through ``bestmove`` and the
        ms from sending the go to the bestmove line."""
        self.send(position)
        sent = self.send(go)
        got = self.read_until("bestmove", timeout_s)
        return [line for _, line in got], (got[-1][0] - sent) * 1000.0

    def close(self) -> int | None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=20)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._stderr.close()
        return self.proc.returncode


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_checkpoint(tmp_path_factory.mktemp("uci_harness_ckpt"))


@pytest.fixture(scope="module")
def engine(checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[UciProc]:
    """One engine for the stateless checks (each sends its own position)."""
    proc = UciProc(checkpoint, tmp_path_factory.mktemp("uci_harness_logs"))
    proc.handshake()
    try:
        yield proc
    finally:
        proc.close()


def _board(position: str) -> chess.Board:
    tokens = position.split()
    assert tokens[0] == "position"
    if tokens[1] == "startpos":
        board, rest = chess.Board(), tokens[2:]
    else:
        end = tokens.index("moves") if "moves" in tokens else len(tokens)
        board, rest = chess.Board(" ".join(tokens[2:end])), tokens[end:]
    for uci in rest[1:] if rest and rest[0] == "moves" else ():
        board.push(board.parse_uci(uci))
    return board


def _info_problems(board: chess.Board, line: str) -> list[str]:
    """Why ``line`` is not a well-formed ``info`` line for ``board`` (empty: it is)."""
    if line.startswith("info string "):
        return []
    tokens = line.split()
    problems: list[str] = []
    i = 1
    while i < len(tokens):
        key = tokens[i]
        if key in _INFO_KEYS_WITH_INT:
            if i + 1 >= len(tokens) or not re.fullmatch(r"-?\d+", tokens[i + 1]):
                problems.append(f"{key} without an integer")
            elif key != "time" and int(tokens[i + 1]) < 0 and key not in ("depth",):
                problems.append(f"negative {key}")
            i += 2
        elif key == "score":
            kind = tokens[i + 1] if i + 1 < len(tokens) else ""
            if kind not in ("cp", "mate") or not re.fullmatch(r"-?\d+", tokens[i + 2]):
                problems.append(f"bad score {tokens[i:i + 3]}")
            i += 3
            while i < len(tokens) and tokens[i] in ("lowerbound", "upperbound"):
                i += 1
        elif key == "wdl":
            nums = tokens[i + 1:i + 4]
            if len(nums) != 3 or not all(n.isdigit() for n in nums):
                problems.append(f"bad wdl {nums}")
            i += 4
        elif key == "pv":
            pv_board = board.copy()
            for uci in tokens[i + 1:]:
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    problems.append(f"pv token {uci!r} is not a move")
                    break
                if move not in pv_board.legal_moves:
                    problems.append(f"pv move {uci} illegal in {pv_board.fen()}")
                    break
                pv_board.push(move)
            if "mate" in tokens:
                n = int(tokens[tokens.index("mate") + 1])
                plies = len(tokens) - i - 1
                if n > 0 and plies == 2 * n - 1 and not pv_board.is_checkmate():
                    problems.append(f"score mate {n} but the {plies}-ply pv does not mate")
            break
        else:
            problems.append(f"unknown info key {key!r}")
            break
    return problems


def _check_answer(
    board: chess.Board, lines: list[str], *, allow_null: bool = False, check_info: bool = True,
) -> str:
    """Exactly one legal ``bestmove`` (and a legal ``ponder``), every ``info``
    line well formed. Returns the move."""
    best = [line for line in lines if line.startswith("bestmove")]
    assert len(best) == 1, lines
    tokens = best[0].split()
    move = tokens[1]
    if move == "0000":
        assert allow_null, lines
    else:
        assert chess.Move.from_uci(move) in board.legal_moves, (board.fen(), best[0])
    if len(tokens) > 2:
        assert tokens[2] == "ponder", best[0]
        assert len(tokens) == 4, best[0]
        after = board.copy()
        after.push_uci(move)
        assert chess.Move.from_uci(tokens[3]) in after.legal_moves, best[0]
    for line in lines if check_info else ():
        if line.startswith("info"):
            assert not _info_problems(board, line), (line, _info_problems(board, line))
    return move


# -- handshake ----------------------------------------------------------------


def test_handshake_advertises_well_formed_options(engine: UciProc) -> None:
    engine.send("uci")
    lines = [line for _, line in engine.read_until("uciok")]
    assert lines[-1] == "uciok"
    assert any(line.startswith("id name ") for line in lines)
    assert any(line.startswith("id author ") for line in lines)
    options = [line for line in lines if line.startswith("option ")]
    assert options
    names: set[str] = set()
    for line in options:
        m = re.fullmatch(r"option name (.+?) type (\w+)(.*)", line)
        assert m, line
        name, kind, rest = m.group(1), m.group(2), m.group(3)
        assert kind in _OPTION_TYPES, line
        assert name not in names, f"duplicate option {name}"
        names.add(name)
        if kind == "spin":
            sm = re.fullmatch(r" default (-?\d+) min (-?\d+) max (-?\d+)", rest)
            assert sm, line
            default, lo, hi = (int(v) for v in sm.groups())
            assert lo <= default <= hi, line
        elif kind == "check":
            assert rest in (" default true", " default false"), line
        elif kind == "combo":
            cm = re.fullmatch(r" default (\S+)((?: var \S+)+)", rest)
            assert cm, line
            assert cm.group(1) in cm.group(2).split()[1::2], line
        elif kind == "string":
            assert rest.startswith(" default "), line
    # Every advertised option accepts its own default without a refusal.
    for line in options:
        m = re.fullmatch(r"option name (.+?) type (\w+)(?: default (.*?))?(?: min .*| var .*)?", line)
        assert m
        if m.group(2) == "button":
            continue
        default = m.group(3) or ""
        engine.send(f"setoption name {m.group(1)} value {'' if default == '<empty>' else default}")
    engine.send("isready")
    replies = [line for _, line in engine.read_until("readyok", timeout_s=120.0)]
    refused = [r for r in replies if re.search(r"unknown option|not an integer|ignored|REFUSED", r)]
    assert not refused, refused


def test_isready_is_answered_during_a_search(engine: UciProc) -> None:
    engine.send("ucinewgame")
    engine.send("position startpos")
    engine.send("go infinite")
    time.sleep(0.5)
    sent = engine.send("isready")
    got = engine.read_until("readyok", timeout_s=10.0)
    assert (got[-1][0] - sent) < 2.0
    assert not [line for _, line in got if line.startswith("bestmove")]  # infinite: only on stop
    engine.send("stop")
    lines = [line for _, line in engine.read_until("bestmove", timeout_s=30.0)]
    _check_answer(chess.Board(), lines)
    assert not [line for line in engine.drain() if line.startswith("bestmove")]


def test_ucinewgame_resets_the_search(engine: UciProc) -> None:
    pos = "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"

    def signature() -> tuple[str, str]:
        engine.send("ucinewgame")
        lines, _ = engine.go(pos, "go nodes 300")
        _check_answer(_board(pos), lines)
        last = [line for line in lines if line.startswith("info depth")][-1]
        return lines[-1], re.sub(r" (nps|time) \d+", "", last)

    first = signature()
    engine.go("position startpos moves e2e4", "go nodes 200")  # leave a different tree behind
    assert signature() == first


# -- position -----------------------------------------------------------------


@pytest.mark.parametrize("position", [
    "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1",
    # King-takes-rook spelling of the same castle.
    "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1",
    "position startpos moves e2e4 a7a6 e4e5 d7d5 e5d6",
    "position fen 8/P6k/8/8/8/8/8/K7 w - - 0 1 moves a7a8q",
    "position fen 8/P6k/8/8/8/8/8/K7 w - - 0 1 moves a7a8n",
    "position fen rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
    "position fen 4k3/8/8/8/8/8/R7/4K3 w - - 99 80",
    "position fen 4k3/8/8/8/8/8/R7/4K3 w - - 100 80",
    "position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8",
    "position fen 4k3/8/8/8/8/8/8/4K2R b K -",  # 4-field FEN
])
def test_positions_are_played_legally(engine: UciProc, position: str) -> None:
    lines, _ = engine.go(position, "go nodes 64")
    _check_answer(_board(position), lines)


@pytest.mark.parametrize(("position", "mated"), [
    ("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", False),
    ("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", True),
])
def test_a_root_with_no_legal_move_answers_the_null_move(
    engine: UciProc, position: str, mated: bool,
) -> None:
    lines, _ = engine.go(position, "go nodes 64")
    _check_answer(_board(position), lines, allow_null=True)
    assert lines[-1] == "bestmove 0000"
    scores = [line for line in lines if " score " in line]
    assert scores
    assert (" score mate 0" in scores[-1]) == mated


@pytest.mark.parametrize("bad", [
    "position startpos moves e2e5",
    "position startpos moves xyz",
    "position fen 8/P6k/8/8/8/8/8/K7 w - - 0 1 moves a7a8",
    "position fen garbage w - - 0 1",
    "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
    "position",
])
def test_a_rejected_position_does_not_desync(engine: UciProc, bad: str) -> None:
    lines, _ = engine.go(bad, "go nodes 32")
    assert lines[-1] == "bestmove 0000"
    assert any("rejected" in line for line in lines), lines
    # The next valid position is searched normally.
    good = "position startpos moves d2d4"
    lines, _ = engine.go(good, "go nodes 32")
    _check_answer(_board(good), lines)


# -- go -----------------------------------------------------------------------


@pytest.mark.parametrize("go", [
    "go nodes 1",
    "go nodes 200",
    "go movetime 300",
    "go depth 2",
    "go wtime 3000 btime 3000",
    "go wtime 3000 btime 3000 winc 100 binc 100",
    "go wtime 3000 btime 3000 movestogo 1",
    "go wtime 100 btime 100",
    "go wtime 0 btime 1000 winc 50 binc 50",
    "go wtime -50 btime 1000 winc 50 binc 50",
    "go movetime 0",
    "go nodes 0",
    "go mate 1 nodes 200",
    "go searchmoves a2a3 h2h4 nodes 100",
    "go movetime abc nodes 50",
])
def test_every_go_is_answered_once_and_legally(engine: UciProc, go: str) -> None:
    position = "position startpos moves e2e4 e7e5"
    lines, elapsed_ms = engine.go(position, go)
    move = _check_answer(_board(position), lines)
    if "searchmoves" in go:
        assert move in ("a2a3", "h2h4")
    if go.startswith("go movetime 300"):
        assert elapsed_ms < 300 + 250  # the deadline, plus pipe and host jitter
    assert not [line for line in engine.drain() if line.startswith("bestmove")]


def test_go_depth_stops_near_its_depth(engine: UciProc) -> None:
    """The PV length is checked between chunks: a first chunk of ChunkSims
    (2048) answered `go depth 3` with a depth-5 PV, and `go depth 0` searched.
    Now `go depth 0` does not search (and says so, without the declined-root
    line), and the chunks are 16, 16, 32, 64, ...: the total is 16 * 2**k, so
    the search stops within 2x the nodes the depth needed."""
    nodes = {}
    for depth in (0, 2, 4):
        engine.send("ucinewgame")
        lines, _ = engine.go("position startpos", f"go depth {depth}", timeout_s=120.0)
        _check_answer(chess.Board(), lines)
        last = [line for line in lines if line.startswith("info depth")][-1]
        nodes[depth] = int(last.split(" nodes ")[1].split()[0])
        reached = int(last.split()[2])
        if depth > 0:
            assert reached >= depth, last
        else:
            assert any("search skipped reason=go_depth_0" in line for line in lines), lines
            assert not any("prior_only_root" in line for line in lines), lines
    assert nodes[0] == 0, nodes  # no search at all
    for depth in (2, 4):
        n = nodes[depth]
        assert n >= 16, nodes
        assert n % 16 == 0, nodes
        assert (n // 16) & (n // 16 - 1) == 0, nodes  # 16 * 2**k
    assert nodes[2] <= 32, nodes  # a 2-ply PV needs at most two minimal chunks here
    assert nodes[2] <= nodes[4], nodes


def test_go_mate_finds_and_scores_a_mate(engine: UciProc) -> None:
    position = "position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
    lines, _ = engine.go(position, "go mate 1")
    assert _check_answer(_board(position), lines) == "a1a8"
    assert any(" score mate 1 " in line for line in lines)


def test_mated_side_reports_a_negative_mate(engine: UciProc) -> None:
    position = "position fen 7k/8/6K1/8/8/8/8/R7 b - - 0 1"
    lines, _ = engine.go(position, "go nodes 200")
    assert _check_answer(_board(position), lines) == "h8g8"
    assert " score mate -1" in [line for line in lines if " score " in line][-1]


def test_stop_answers_an_infinite_search_promptly(engine: UciProc) -> None:
    engine.send("position startpos")
    engine.send("go infinite")
    time.sleep(0.5)
    sent = engine.send("stop")
    got = engine.read_until("bestmove", timeout_s=30.0)
    # One uninterruptible chunk (2048 sims) on a CPU runner; a hang or a
    # missed stop is tens of seconds.
    assert got[-1][0] - sent < 5.0
    _check_answer(chess.Board(), [line for _, line in got])


def test_ponderhit_and_ponder_miss_each_answer_once(engine: UciProc) -> None:
    position = "position startpos moves e2e4 e7e5 g1f3"
    engine.send(position)
    engine.send("go ponder wtime 2000 btime 2000")
    time.sleep(0.3)
    engine.send("ponderhit")
    lines = [line for _, line in engine.read_until("bestmove", timeout_s=30.0)]
    # Info lines are not checked: the ponder phase searches the board BEFORE
    # the predicted reply and prints its lines for that board (reported, not
    # fixed here).
    _check_answer(_board(position), lines, check_info=False)
    engine.send(position)
    engine.send("go ponder wtime 2000 btime 2000")
    time.sleep(0.3)
    engine.send("stop")
    lines = [line for _, line in engine.read_until("bestmove", timeout_s=30.0)]
    # A ponder miss still answers for the position the GUI sent.
    _check_answer(_board(position), lines, check_info=False)
    assert not [line for line in engine.drain() if line.startswith("bestmove")]


def test_a_go_with_only_the_opponents_clock_answers(engine: UciProc) -> None:
    """``go wtime 5000 winc 100`` with Black to move named no bound for Black:
    the search ran open-ended and never answered (a loss on time)."""
    position = "position startpos moves e2e4"
    lines, elapsed_ms = engine.go(position, "go wtime 5000 winc 100", timeout_s=10.0)
    _check_answer(_board(position), lines)
    assert any("no btime for the side to move" in line for line in lines), lines
    assert elapsed_ms < 2000


def test_a_go_with_neither_clock_still_waits_for_stop(engine: UciProc) -> None:
    engine.send("position startpos")
    engine.send("go winc 100 binc 100")  # untimed, like a bare go
    assert not [line for line in engine.drain(1.0) if line.startswith("bestmove")]
    engine.send("stop")
    _check_answer(chess.Board(), [line for _, line in engine.read_until("bestmove", 30.0)])


# -- time management ----------------------------------------------------------


def test_a_long_think_does_not_lock_the_sudden_death_at_once_rule(
    checkpoint: Path, tmp_path: Path,
) -> None:
    """A think of many equal chunks collapses the chunk-time model's spread;
    the sudden-death at-once rule then priced a 16-sim search as one whole
    ChunkSims chunk and answered every later move unsearched -- for the rest
    of the game, since an unsearched move times no chunk. The clock is set
    between the old price and the real one, from the engine's own nps."""
    chunk = 1024
    proc = UciProc(checkpoint, tmp_path, "--chunk-sims", str(chunk))
    try:
        proc.handshake()
        lines, _ = proc.go("position startpos", f"go nodes {chunk * 12}", timeout_s=240.0)
        last = [line for line in lines if line.startswith("info depth")][-1]
        nps = int(last.split(" nps ")[1].split()[0])
        chunk_ms = chunk * 1000.0 / max(1, nps)
        # The at-once threshold is 20 minimal searches of (20 + chunk + 8) ms;
        # half a ChunkSims chunk is far above a real 16-sim chunk.
        clock = int(20 * (28 + 0.5 * chunk_ms)) + 30
        for ply, position in enumerate((
            "position startpos moves e2e4",
            "position startpos moves e2e4 e7e5",
            "position startpos moves e2e4 e7e5 g1f3",
        )):
            lines, _ = proc.go(position, f"go wtime {clock} btime {clock}", timeout_s=60.0)
            _check_answer(_board(position), lines)
            assert not any("answering at once" in line for line in lines), (ply, clock, lines)
            assert any(line.startswith("info depth") for line in lines), lines
    finally:
        proc.close()


# -- quit / EOF ---------------------------------------------------------------


@pytest.mark.parametrize("ending", ["quit", "eof", "quit_ponder"])
def test_the_engine_exits_cleanly_mid_search(
    checkpoint: Path, tmp_path: Path, ending: str,
) -> None:
    proc = UciProc(checkpoint, tmp_path)
    try:
        proc.handshake()
        proc.send("position startpos moves e2e4")
        proc.send("go ponder wtime 1000 btime 1000" if ending == "quit_ponder" else "go infinite")
        time.sleep(0.5)
        if ending == "eof":
            assert proc.proc.stdin is not None
            proc.proc.stdin.close()
        else:
            proc.send("quit")
        assert proc.proc.wait(timeout=30) == 0
    finally:
        proc.close()


# -- tablebases ---------------------------------------------------------------


@pytest.fixture(scope="module")
def tb_engine(checkpoint: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[UciProc]:
    proc = UciProc(checkpoint, tmp_path_factory.mktemp("uci_harness_tb_logs"))
    replies = proc.handshake(f"setoption name SyzygyPath value {TB_FIXTURE}")
    assert any("SyzygyPath loaded" in line for line in replies), replies
    try:
        yield proc
    finally:
        proc.close()


@pytest.mark.parametrize("fen", [
    "8/8/8/8/8/2k5/8/K2Q4 w - - 0 1",
    "8/8/8/4k3/8/8/3K4/3R4 w - - 0 1",
    "8/8/8/8/8/2k5/8/K2Q4 b - - 0 1",
    "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1",
])
def test_a_tablebase_root_plays_a_dtz_optimal_move(tb_engine: UciProc, fen: str) -> None:
    position = f"position fen {fen}"
    tb_engine.send("ucinewgame")
    lines, _ = tb_engine.go(position, "go nodes 200")
    board = _board(position)
    move = chess.Move.from_uci(_check_answer(board, lines))
    with chess.syzygy.open_tablebase(str(TB_FIXTURE)) as tb:
        wdl = tb.probe_wdl(board)
        board.push(move)
        assert -tb.probe_wdl(board) == wdl
        if wdl > 0:  # the win is made progress on: DTZ falls by one
            assert abs(tb.probe_dtz(board)) == abs(tb.probe_dtz(_board(position))) - 1
    last = [line for line in lines if " score " in line][-1]
    assert " tbhits " in last, last
    assert " tbhits 0 " not in last, last
    cp = int(last.split(" score cp ")[1].split()[0])
    assert (cp > 10_000) if wdl > 0 else (cp < -10_000) if wdl < 0 else cp == 0


def test_a_missing_syzygy_path_is_refused_cleanly(checkpoint: Path, tmp_path: Path) -> None:
    proc = UciProc(checkpoint, tmp_path)
    try:
        replies = proc.handshake(f"setoption name SyzygyPath value {tmp_path / 'no_such_dir'}")
        assert any("REFUSED" in line for line in replies), replies
        position = "position fen 8/8/8/8/8/2k5/8/K2Q4 w - - 0 1"
        lines, _ = proc.go(position, "go nodes 64")
        _check_answer(_board(position), lines)
    finally:
        proc.close()
