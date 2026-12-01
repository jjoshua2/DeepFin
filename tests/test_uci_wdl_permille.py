"""``UCI_ShowWDL``: the printed ``wdl W D L`` always sums to exactly 1000.

Rounding each share on its own printed ``wdl 330 337 334`` (1001) and
``wdl 318 336 346`` (1000 only by luck) on the tiny net; lc0's convention, and
the GUIs that draw WDL bars from it, assume 1000.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from chess_anti_engine.uci.search import _q_to_wdl_permille
from chess_anti_engine.uci.subprocess_client import LineReader
from chess_anti_engine.uci.subprocess_client import send_line as send
from tests.test_uci_smoke import _make_tiny_checkpoint, _spawn_engine


def test_the_shares_sum_to_1000_and_keep_q() -> None:
    for q in np.linspace(-1.0, 1.0, 2001):
        for draw_rate in (0.0, 0.1234, 0.337, 0.5, 0.9, 1.0):
            w, d, l = _q_to_wdl_permille(float(q), draw_rate)
            assert w + d + l == 1000, (q, draw_rate, (w, d, l))
            assert min(w, d, l) >= 0
            assert abs((w - l) - 1000.0 * q) <= 1.0 + 1e-9, (q, draw_rate, (w, d, l))
            # Each share is within one permille of its exact value: the
            # residue is not dumped on one share (e.g. always on draws).
            d_exact = max(0.0, min(1.0 - abs(float(q)), draw_rate))
            w_exact = (float(q) + 1.0 - d_exact) / 2.0
            exact = (w_exact, d_exact, max(0.0, 1.0 - w_exact - d_exact))
            for got, want in zip((w, d, l), exact, strict=True):
                assert abs(got - 1000.0 * want) < 1.0, (q, draw_rate, (w, d, l), exact)
    assert _q_to_wdl_permille(1.0, 0.3) == (1000, 0, 0)
    assert _q_to_wdl_permille(-1.0, 0.3) == (0, 0, 1000)
    assert _q_to_wdl_permille(0.0, 0.0) == (500, 0, 500)


def test_printed_wdl_lines_sum_to_1000(tmp_path: Path) -> None:
    proc = _spawn_engine(_make_tiny_checkpoint(tmp_path))
    reader = LineReader(proc)
    try:
        send(proc, "uci")
        reader.read_until("uciok")
        send(proc, "setoption name UCI_ShowWDL value true")
        send(proc, "setoption name MultiPV value 3")
        send(proc, "isready")
        reader.read_until("readyok", timeout_s=120.0)
        wdls: list[tuple[int, int, int]] = []
        for position in (
            "position startpos",
            "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "position fen 8/8/8/4k3/8/8/3K4/3R4 w - - 0 1",
        ):
            send(proc, position)
            send(proc, "go nodes 400")
            for line in reader.read_until("bestmove", timeout_s=60.0):
                m = re.search(r" wdl (\d+) (\d+) (\d+)", line)
                if m:
                    wdls.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        assert len(wdls) >= 3, wdls
        assert all(sum(t) == 1000 for t in wdls), wdls
        send(proc, "quit")
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
