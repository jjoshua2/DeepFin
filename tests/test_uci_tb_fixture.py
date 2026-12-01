"""Real-table tests that run in CI: the committed 3-man Syzygy fixture.

CI ships no tablebases, so every other real-table test of the C prober SKIPs
there. ``tests/fixtures/syzygy_3man/`` holds ten standard table files
(the complete 3-man set; 25,824 bytes; README beside them), enough for CI to see a
wrong VALUE from the C batch path, not just wiring:

* known W/D/L codes from ``probe_wdl_batch`` (both colours, mate, stalemate,
  a draw by capture into KvK);
* ``CLeafProbe.apply`` == ``SyzygyProbe.apply`` (python-chess) over sampled
  KQvK / KRvK / KPvK leaves and their children, both ``Syzygy50MoveRule``
  settings;
* the C root shortcut == ``tablebase.try_tb_root_move`` on the same roots;
* a real ``SyzygyPath`` engine subprocess on the fixture.

Nothing here reads a path outside the repository.
"""
from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import chess
import numpy as np
import pytest

import chess_anti_engine.tablebase as tbmod
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.tb_leaf import CLeafProbe
from tests.test_uci_tb_leaf_c import _LAUNCHER, _apply_both
from tests.test_uci_tb_root_c import _read_until

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "syzygy_3man"
STEMS = ("KQvK", "KRvK", "KPvK", "KBvK", "KNvK")
SAMPLED = ("KQvK", "KRvK", "KPvK")
MANIFEST = REPO_ROOT / "chess_anti_engine" / "tb" / "syzygy_standard_3-4-5-6.md5"


@pytest.fixture(autouse=True)
def _no_c_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


def test_fixture_is_the_standard_tables_and_small() -> None:
    files = sorted(p.name for p in FIXTURE.iterdir() if p.suffix in (".rtbw", ".rtbz"))
    assert files == sorted(f"{s}{e}" for s in STEMS for e in (".rtbw", ".rtbz"))
    manifest = {}
    for line in MANIFEST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split()[:2]
            manifest[name.lstrip("*").rsplit("/", 1)[-1]] = digest
    total = 0
    for name in files:
        data = (FIXTURE / name).read_bytes()
        total += len(data)
        assert hashlib.md5(data).hexdigest() == manifest[name], name
    assert total < 64_000, total


# (fen, WDL from the side to move) -- checked against python-chess too.
KNOWN = [
    ("8/8/8/4k3/8/8/8/KQ6 w - - 0 1", 2),       # KQvK, White to move wins
    ("8/8/8/4k3/8/8/8/KQ6 b - - 0 1", -2),      # same board, Black to move loses
    ("kq6/8/8/8/4K3/8/8/8 b - - 0 1", 2),       # colours swapped
    ("kq6/8/8/8/4K3/8/8/8 w - - 0 1", -2),
    ("8/8/8/4k3/8/8/8/KR6 w - - 0 1", 2),       # KRvK
    ("7k/8/8/8/8/8/8/KR6 b - - 0 1", -2),
    ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", 2),     # KPvK win
    ("k7/8/8/8/8/8/P7/K7 w - - 0 1", 0),        # rook-pawn draw, both sides to move
    ("k7/8/8/8/8/8/P7/K7 b - - 0 1", 0),
    ("k7/2Q5/1K6/8/8/8/8/8 b - - 0 1", 0),      # stalemate
    ("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1", -2),     # checkmated side to move
    ("8/8/8/8/8/8/1q6/K6k w - - 0 1", 0),       # Kxb2 into KvK: draw
]


def test_probe_wdl_batch_known_values_on_the_fixture() -> None:
    import chess.syzygy

    _tb_ext.init(str(FIXTURE))
    try:
        gen = _tb_ext.generation()
        boards = [chess.Board(fen) for fen, _ in KNOWN]
        for board in boards:
            assert board.is_valid(), board.fen()
        codes = _tb_ext.probe_wdl_batch([CBoard.from_board(b) for b in boards], gen)
        assert codes is not None
        got = [c - 2 for c in codes]
        assert got == [w for _, w in KNOWN], list(zip([f for f, _ in KNOWN], got, strict=True))
        with chess.syzygy.open_tablebase(str(FIXTURE)) as tb:
            assert [tb.probe_wdl(b) for b in boards] == got
    finally:
        _tb_ext.free()


def _sample_boards(seed: int, per_class: int) -> list[chess.Board]:
    from scripts.tb_prober_equivalence import gen_random

    rng = random.Random(seed)
    out: list[chess.Board] = []
    for cls in SAMPLED:
        got = 0
        while got < per_class:
            b = gen_random(rng, cls)
            if b is None:
                continue
            b.halfmove_clock = rng.choice((0, 0, 50, 95, 99, 100))
            out.append(b)
            got += 1
    return out


def test_leaf_differential_c_vs_python_chess_on_the_fixture() -> None:
    """Every sampled KQvK / KRvK / KPvK leaf and its C-pushed children
    (captures into KvK, promotions into KQvK..KNvK): identical
    rows, solved statuses, hits and probes."""
    tables = tb_root.load(str(FIXTURE))
    leaves: list[CBoard] = []
    rng = random.Random(7)
    for b in _sample_boards(20261115, 400):
        cb = CBoard.from_board(b)
        leaves.append(cb)
        moves = list(cb.legal_move_indices())
        rng.shuffle(moves)
        for idx in moves[:2]:
            child = cb.copy()
            child.push_index(int(idx))
            leaves.append(child)
    for rule50 in (True, False):
        py = tbmod.SyzygyProbe(str(FIXTURE), cursed_as_draw=rule50)
        c = CLeafProbe(tables, cursed_as_draw=rule50)
        assert py.max_pieces == c.max_pieces == 3
        solved_kinds: set[int] = set()
        for k in range(0, len(leaves), 64):
            batch = leaves[k:k + 64]
            for with_idx in (False, True):
                if with_idx:
                    batch = [cb for cb in batch
                             if (cb.occ_white | cb.occ_black).bit_count() <= 3]
                (pw, ps, ph), (cw, cs, ch) = _apply_both(py, c, batch, with_indices=with_idx,
                                                         seed=k)
                assert np.array_equal(ps, cs), [batch[j].fen() for j in np.flatnonzero(ps != cs)]
                assert np.array_equal(pw, cw)
                assert ph == ch
                solved_kinds |= set(np.unique(cs).tolist())
        assert (py.hits, py.probes) == (c.hits, c.probes)
        assert {1, -1, 2} <= solved_kinds, solved_kinds  # wins, losses and draws seen
        assert c.hits > 1000  # complete 3-man set: every eligible leaf is answered


def test_root_shortcut_differential_on_the_fixture() -> None:
    tables = tb_root.load(str(FIXTURE))
    roots = _sample_boards(99, 120)
    answered = 0
    for rule50 in (True, False):
        handle = tb_root.RootTablebase(tables, rule50=rule50)
        for board in roots:
            want = tbmod.try_tb_root_move(board, str(FIXTURE), rule50=rule50)
            got = handle.root_move(board)
            assert got == want, (board.fen(), rule50, got, want)
            answered += got is not None
    assert answered > 500


def test_engine_subprocess_on_the_fixture(tmp_path: Path) -> None:
    """The real entry point with ``SyzygyPath`` = the fixture: the load line
    counts its 5 tables, a ``searchmoves`` search reports leaf tbhits, the
    root shortcut answers KRvK, and no python-chess Syzygy entry point runs."""
    from chess_anti_engine.uci.selfcheck import _write_tiny_checkpoint

    ckpt = _write_tiny_checkpoint(tmp_path)
    launcher = tmp_path / "launch_engine.py"
    launcher.write_text(_LAUNCHER, encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
    cmd = [sys.executable, "-u", str(launcher), "--checkpoint", str(ckpt), "--no-compile",
           "--device", "cpu", "--compile-cache-dir", str(tmp_path / "cache")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    lines: list[str] = []
    try:
        assert proc.stdin is not None
        proc.stdin.write("uci\n")
        proc.stdin.flush()
        _read_until(proc, lines, "uciok", 180)
        proc.stdin.write(f"setoption name SyzygyPath value {FIXTURE}\nisready\n")
        proc.stdin.flush()
        _read_until(proc, lines, "readyok", 180)
        for fen, go in (("8/8/8/4k3/8/8/8/KQ6 w - - 0 1", "go nodes 200 searchmoves b1b5 b1e1"),
                        ("8/8/8/4k3/8/8/8/KR6 w - - 0 1", "go nodes 64")):
            proc.stdin.write(f"position fen {fen}\n{go}\n")
            proc.stdin.flush()
            _read_until(proc, lines, "bestmove", 180)
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
        assert proc.stdout is not None
        lines += proc.stdout.read().splitlines()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    load = [ln for ln in lines if ln.startswith("info string SyzygyPath loaded from")]
    assert load, lines[-30:]
    assert "5 WDL + 5 DTZ tables, up to 3-piece positions; leaf prober: C Fathom" in load[0]
    assert not [ln for ln in lines if "PYCHESS_SYZYGY" in ln], lines[-30:]
    stats = [ln for ln in lines if ln.startswith("LEAFSTATS ")]
    assert stats, lines[-30:]
    assert int(dict(kv.split("=") for kv in stats[-1].split()[1:])["batches"]) > 0
    infos = [ln for ln in lines if ln.startswith("info depth") and " tbhits " in ln]
    tbhits = [int(ln.split(" tbhits ")[1].split()[0]) for ln in infos]
    assert max(tbhits) > 1, tbhits
    best = [ln.split()[1] for ln in lines if ln.startswith("bestmove ")]
    assert best[0] in ("b1b5", "b1e1"), best
    want = tbmod.try_tb_root_move(chess.Board("8/8/8/4k3/8/8/8/KR6 w - - 0 1"), str(FIXTURE))
    assert want is not None
    assert best[1] == want[0].uci(), best


# -- the halfmove clock: a positive-clock win/loss is decided by its DTZ ---------

_KRK_D23 = "8/8/8/4k3/8/8/3K4/3R4 {stm} - - {clock} 100"  # KRvK: White DTZ 23, Black DTZ -28


def _leaf_status(probe: CLeafProbe, fen: str, *, with_indices: bool) -> int:
    net = np.full((1, 3), 0.25, dtype=np.float32)
    solved = np.zeros(1, dtype=np.int8)
    idx = np.zeros(1, dtype=np.int32) if with_indices else None
    probe.apply([CBoard.from_board(chess.Board(fen))], net, indices=idx, solved_out=solved)
    if solved[0] == 0:
        assert np.array_equal(net, np.full((1, 3), 0.25, dtype=np.float32))  # net's WDL kept
    return int(solved[0])


def _wdl_only(tmp_path: Path, stems: tuple[str, ...]) -> str:
    """A copy of the fixture's WDL files for ``stems`` with no DTZ files."""
    out = tmp_path / "wdl_only"
    out.mkdir()
    for stem in stems:
        (out / f"{stem}.rtbw").write_bytes((FIXTURE / f"{stem}.rtbw").read_bytes())
    return str(out)


@pytest.mark.parametrize("with_indices", [False, True])
def test_a_positive_clock_leaf_win_is_decided_by_its_dtz(with_indices: bool) -> None:
    """KRvK, White to move, DTZ 23: under the 50-move rule a win while
    23 + clock <= 100, a 50-move draw after (it was SOLVED_WIN at any clock,
    then -- #1589 -- no TB answer at every positive clock). Black's DTZ -28:
    a loss through clock 72, a draw (blessed by the clock) from 73."""
    tables = tb_root.load(str(FIXTURE))
    assert tables.n_dtz > 0
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    white = {clock: _leaf_status(rule50, _KRK_D23.format(stm="w", clock=clock),
                                 with_indices=with_indices) for clock in (0, 1, 77, 78, 80)}
    assert white == {0: 1, 1: 1, 77: 1, 78: 2, 80: 2}
    black = {clock: _leaf_status(rule50, _KRK_D23.format(stm="b", clock=clock),
                                 with_indices=with_indices) for clock in (0, 72, 73)}
    assert black == {0: -1, 72: -1, 73: 2}
    # A draw is a draw at any clock.
    drawn = "8/8/8/8/4k3/8/4P3/4K3 w - - 60 1"
    assert _leaf_status(rule50, drawn, with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes) == (9, 9)
    assert rule50.dtz_probes == 6  # clock 0 and the draw need none
    # Without the 50-move rule the clock decides nothing.
    no_rule = CLeafProbe(tables, cursed_as_draw=False)
    assert _leaf_status(no_rule, _KRK_D23.format(stm="w", clock=80), with_indices=with_indices) == 1
    assert no_rule.dtz_probes == 0


@pytest.mark.parametrize("with_indices", [False, True])
def test_without_a_dtz_table_a_positive_clock_win_is_no_tb_answer(
    tmp_path: Path, with_indices: bool,
) -> None:
    """WDL present, DTZ absent: the clock-0 rule (#1589) -- decisive only at a
    reset clock, no TB answer at a positive one; a draw stays a draw."""
    tables = tb_root.load(_wdl_only(tmp_path, ("KRvK", "KPvK")))
    assert tables.n_dtz == 0
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    assert _leaf_status(rule50, _KRK_D23.format(stm="w", clock=0), with_indices=with_indices) == 1
    assert _leaf_status(rule50, _KRK_D23.format(stm="w", clock=1), with_indices=with_indices) == 0
    assert _leaf_status(rule50, _KRK_D23.format(stm="b", clock=80), with_indices=with_indices) == 0
    assert _leaf_status(rule50, "8/8/8/8/4k3/8/4P3/4K3 w - - 60 1", with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (2, 4, 0)


def test_a_batch_whose_dtz_answers_may_be_from_a_replaced_set_is_refused(monkeypatch) -> None:
    """``probe_dtz`` takes no generation: when the set changed during a batch
    that used it, the whole batch is refused like a stale WDL batch (no
    answers, all probes, one stale batch); a batch with no DTZ probe stands."""
    tables = tb_root.load(str(FIXTURE))
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    monkeypatch.setattr(rule50, "is_current", lambda: False)
    leaves = [CBoard.from_board(chess.Board(_KRK_D23.format(stm="w", clock=c))) for c in (0, 40, 80)]
    net = np.full((3, 3), 0.25, dtype=np.float32)
    solved = np.zeros(3, dtype=np.int8)
    assert rule50.apply(leaves, net, solved_out=solved) == 0
    assert solved.tolist() == [0, 0, 0]
    assert np.array_equal(net, np.full((3, 3), 0.25, dtype=np.float32))
    assert (rule50.hits, rule50.probes, rule50.stale_batches) == (0, 3, 1)
    assert rule50.apply(leaves[:1], net, solved_out=solved) == 1  # clock 0: no DTZ used


def test_a_searched_tb_root_is_a_proven_win_only_while_the_clock_allows(tmp_path: Path) -> None:
    """Production path: `searchmoves` bypasses the root shortcut, so the
    classic Gumbel search's leaf probe decides the score. Every child of the
    root has a positive clock, so its leaf answers are DTZ-decided: at clock 40
    the DTZ-23 win is the TB-proven win score again (the clock-0 rule gave no
    leaf answer, so the net's guess); at clock 80 it is a 50-move draw (it was
    cp 41890 before #1589)."""
    from chess_anti_engine.uci.subprocess_client import LineReader
    from chess_anti_engine.uci.subprocess_client import send_line as send
    from tests.test_uci_smoke import _make_tiny_checkpoint, _spawn_engine

    proc = _spawn_engine(_make_tiny_checkpoint(tmp_path))
    reader = LineReader(proc)
    try:
        send(proc, "uci")
        reader.read_until("uciok")
        send(proc, f"setoption name SyzygyPath value {FIXTURE}")
        send(proc, "isready")
        reader.read_until("readyok", timeout_s=120.0)
        scores = {}
        for clock in (40, 80):
            fen = _KRK_D23.format(stm="w", clock=clock)
            moves = " ".join(m.uci() for m in chess.Board(fen).legal_moves)
            send(proc, "ucinewgame")
            send(proc, f"position fen {fen}")
            send(proc, f"go searchmoves {moves} nodes 2000")
            lines = reader.read_until("bestmove", timeout_s=120.0)
            last = [line for line in lines if " score cp " in line][-1]
            scores[clock] = int(last.split(" score cp ")[1].split()[0])
        assert scores[40] > 10_000, scores
        assert scores[80] < 10_000, scores
        send(proc, "quit")
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
