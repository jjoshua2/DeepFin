"""Run UQ (docs/experiments/2026-12-23-uci-search-switches.md): its engine seat, its reader's refusals and its rule."""
from __future__ import annotations

import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import chess
import chess.pgn
import pytest
import torch

from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "docs/experiments/source/2026-12-23-uci-search-switches"
FIELDS = ("game", "ply", "move", "nodes", "score_cp_white")


@pytest.fixture
def reader() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("uq_read", str(SOURCE / "uq_read.py.txt"))
    spec = importlib.util.spec_from_loader("uq_read", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# --- the seat is the engine ------------------------------------------------------------------------------------------


def _answers(command: list[str], options: dict[str, str], env: dict[str, str]) -> list[list[str]]:
    """What an engine says to three searches, without times."""
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         bufsize=1, env=env, cwd=REPO)
    said = LineReader(p)
    try:
        send_line(p, "uci")
        said.read_until("uciok", timeout_s=120)
        for name, value in options.items():
            send_line(p, f"setoption name {name} value {value}")
        send_line(p, "isready")
        said.read_until("readyok", timeout_s=120)
        out = []
        for position in ("startpos moves e2e4 e7e5", "startpos moves e2e4 e7e5 g1f3",
                         "fen 6k1/5p1p/6p1/8/8/8/1Q3PPP/R5K1 w - - 0 1"):
            send_line(p, f"position {position}")
            send_line(p, "go nodes 64")
            lines = said.read_until("bestmove", timeout_s=120)
            out.append([re.sub(r" (time|nps|hashfull) \d+", "", x.strip()) for x in lines if x.startswith(("info depth", "bestmove"))])
        send_line(p, "quit")
        assert p.wait(30) == 0
        return out
    finally:
        p.kill()
        p.wait()


def test_a_seat_answers_as_the_engine_does_and_the_switches_change_its_answers(tmp_path: Path, reader: ModuleType) -> None:
    torch.manual_seed(7)
    net = tmp_path / "net.pt"
    torch.save({"model": build_model(ModelConfig(kind="tiny")).state_dict(), "step": 0}, net)
    (tmp_path / "params.json").write_text(json.dumps({"model": "tiny", "input_extra_features": "v2_threats"}))
    env = gpu_free_env({"PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"})
    tool, sock = str(SOURCE / "uq_net.py.txt"), tmp_path / "s"
    owner = subprocess.Popen([sys.executable, tool, "owner", "--socket", str(sock), "--engines", "3", "--checkpoint", str(net),
                              "--device", "cpu", "--coalesce-rows", "0", "--out", str(tmp_path / "owner.json")],
                             stdout=subprocess.PIPE, text=True, env=env)
    try:
        assert owner.stdout is not None
        while "ready for 3 engines" not in (line := owner.stdout.readline()):
            assert line, "the network process ended before it was ready"
        got = {}
        seat = [sys.executable, tool, "seat", "--socket", str(sock), "--device", "cpu"]
        for name, options in (("default", {}), ("L", reader.CANDIDATES["L"])):
            got[name] = _answers(seat, options, env)
            alone = _answers([sys.executable, "-m", "chess_anti_engine.uci", "--checkpoint", str(net), "--device", "cpu",
                              "--no-compile"], options, env)
            assert got[name] == alone
        assert got["default"] != got["L"]
        # Setting an option changes nothing by itself: at today's values the answers are today's.
        today = {"QSpreadFloor": "1e-8", "RepetitionDraw": "any_twofold", "CScale": "0.025", "CScaleRoot": "7", "CVisitRoot": "900",
                 "QVisitExpRoot": "-1"}
        assert set(today) == set(reader.CANDIDATES["L"])
        assert got["default"] == _answers(seat, today, env)
        assert owner.wait(60) == 0      # it leaves by itself after its last engine
    finally:
        owner.kill()
        owner.wait()
    record = json.loads((tmp_path / "owner.json").read_text())
    assert record["net_sha256"] == hashlib.sha256(net.read_bytes()).hexdigest()
    assert record["rows"] > 0


# --- the reader ------------------------------------------------------------------------------------------------------


def _cell(root: Path, reader: ModuleType) -> Path:
    """A cell of two opening pairs as the harness writes it: engine A gets candidate S's options."""
    d = root / "cells" / "64__S"
    d.mkdir(parents=True)
    (root / "net.json").write_text('{"sha256": "abc"}')
    tables = {"SyzygyPath": "/tb"}
    settings: dict[str, Any] = {
        "engine_a": "python uq_net.py seat --socket s", "engine_b": "python uq_net.py seat --socket s", "nodes_a": 64, "nodes_b": 64,
        "games": 4, "max_plies": 600, "draw_rule": "threefold", "syzygy_adjudication_rule": "rule50_match_v1",
        "syzygy_adjudicate_path": "/tb", "enforce_nodes_a": False, "enforce_nodes_b": False,
        "options_a": {**reader.CANDIDATES["S"], **tables}, "options_b": tables}
    # Two openings; White mates in the first pair, Black in the second, and one game of each pair takes a detour.
    lines = ["e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7", "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7",
             "f2f3 e7e5 g2g4 d8h4", "f2f3 e7e6 g2g4 d8h4"]
    rows, games, pgn = [], [], []
    for i, line in enumerate(lines):
        white, result = i % 2 == 0, "1-0" if i < 2 else "0-1"
        game = chess.pgn.Game()
        game.headers["Round"], node = str(i + 1), game
        moves = line.split()
        for ply, move in enumerate(moves, 1):
            node = node.add_variation(chess.Move.from_uci(move))
            rows.append({"game": i + 1, "ply": ply, "move": move, "nodes": 1 if ply == len(moves) else 64, "score_cp_white": 10})
        pgn.append(str(game))
        games.append({"kind": "game", "game_index": i, "opening_index": i // 2, "opening_fen": f"opening {i // 2}", "a_is_white": white,
                      "result": result, "score_a": float((result == "1-0") == white), "plies": len(moves), "termination": "rules"})
    (d / "match.pgn").write_text("\n\n".join(pgn) + "\n")
    (d / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ({"kind": "header", "settings": settings}, *games)))
    with (d / "moves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    says = "<UciProtocol (pid={})>: Unexpected engine output: 'info string {}'"
    (d / "match.log").write_text("\n".join([
        "[match] slot 1 A pid 11", "[match] slot 1 B pid 12", says.format(11, "QSpreadFloor set to 2.0"),
        says.format(11, "RepetitionDraw set to in_tree_twofold"),
        *(says.format(p, "SyzygyPath loaded from /tb") for p in (11, 12))]) + "\n")
    (d / "match.rc").write_text("0 0\n")
    (d / "owner.json").write_text(json.dumps({"engines": 2, "net_sha256": "abc"}))
    return d


def _read(reader: ModuleType, d: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setitem(reader.CELLS, "64", (64, 2, 1, 600))
    code = reader.cell(str(d), "64__S", 1)
    out = json.loads(capsys.readouterr().out)
    assert code == (out["verdict"] != "READ")
    return out


def test_the_reader_reads_a_clean_cell(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    out = _read(reader, _cell(tmp_path, reader), capsys, monkeypatch)
    assert out["invalid"] == []
    assert (out["pairs"], out["score"], out["wdl"], out["pair_scores"]) == (2, 0.5, [2, 0, 2], "0.5 0.5")


@pytest.mark.parametrize(("name", "old", "new", "why"), [
    ("games.jsonl", '"options_b": {', '"options_b": {"QSpreadFloor": "2.0", ', "default seat was given"),
    ("games.jsonl", '"QSpreadFloor": "2.0", ', "", "candidate's seat was given"),
    ("games.jsonl", '"nodes_b": 64', '"nodes_b": 128', "budgets"),
    ("match.log", "'info string RepetitionDraw set to in_tree_twofold'", "'info string RepetitionDraw: bad value'", "engine 11 (A) answered"),
    ("match.log", "pid=12)>: Unexpected engine output: 'info string SyzygyPath", "pid=12)>: Unexpected engine output: 'info string CScale set to 1.0'\nx", "engine 12 (B)"),
    ("match.log", "[match] slot 1 B pid 12", "[match] slot 1 B pid 12\n<UciProtocol (pid=12)>: stderr >> ERROR search failed", "engine 12 (B)"),
    ("match.rc", "0 0", "0 70", "exit codes"),
    ("match.rc", "0 0", "124 0", "exit codes"),
    ("moves.csv", "1,1,e2e4,64", "1,1,e2e4,65", "node counts of seat A"),
    ("moves.csv", "1,1,e2e4,64", "1,1,d2d4,64", "disagree"),
    ("owner.json", "abc", "abd", "network process's record"),
])
def test_the_reader_refuses(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
                            name: str, old: str, new: str, why: str) -> None:
    d = _cell(tmp_path, reader)
    text = (d / name).read_text()
    assert old in text
    (d / name).write_text(text.replace(old, new, 1))
    out = _read(reader, d, capsys, monkeypatch)
    assert any(why in x for x in out["invalid"]), out["invalid"]
    assert "elo" not in out


# --- the rule --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("cells", "following", "verdict"), [
    ({}, "64__S", "NOT FINISHED"),
    ({"64__S": 20}, "64__L", "NOT FINISHED"),
    ({"64__S": 1, "64__L": 1}, "decide", "THE DEFAULT STAYS"),
    ({"64__S": 1, "64__L": 30}, "256__L", "NOT FINISHED"),
    ({"64__S": 30, "64__L": 30, "256__S": 30, "256__L": 40}, "2048__L", "NOT FINISHED"),
    ({"64__S": 30, "64__L": 30, "256__S": 30, "256__L": 40, "2048__L": -20}, "decide", "CHANGE THE DEFAULT TO L"),
    ({"64__S": 30, "64__L": 30, "256__S": 30, "256__L": 40, "2048__L": -30}, "2048__S", "NOT FINISHED"),
    ({"64__S": 30, "64__L": 30, "256__S": 30, "256__L": 40, "2048__L": -30, "2048__S": 5}, "decide", "CHANGE THE DEFAULT TO S"),
    ({"64__S": 30, "64__L": 1, "256__S": 10}, "decide", "THE DEFAULT STAYS"),
    ({"64__S": None, "64__L": 1}, "decide", "UNREAD"),
])
def test_the_rule(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str], cells: dict[str, float | None],
                  following: str, verdict: str) -> None:
    for name, elo in cells.items():       # each interval is the estimate +- 19 Elo; None is an UNREAD cell
        reading = {"verdict": "UNREAD", "pairs": 0} if elo is None else {
            "verdict": "READ", "pairs": 400, "elo": [elo, elo - 19, elo + 19], "score": 0.5 + elo / 1000}
        (tmp_path / f"{name}.json").write_text(json.dumps(reading))
    assert (reader.state(str(tmp_path))[1] or "decide") == following
    reader.decide(str(tmp_path))
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict


def test_no_opening_is_in_two_books(tmp_path: Path, reader: ModuleType) -> None:
    source = tmp_path / "eval.jsonl"
    source.write_text("".join(json.dumps({"line": f"opening {i}"}) + "\n" for i in range(1200)))
    reader.books(str(source), str(tmp_path))
    books = {name: (tmp_path / f"book_{name}.txt").read_text().splitlines() for name, _ in reader.BOOKS}
    assert {name: len(x) for name, x in books.items()} == dict(reader.BOOKS)
    assert len({x for b in books.values() for x in b}) == sum(n for _, n in reader.BOOKS)
    for name, (_, pairs, _, _) in reader.CELLS.items():
        assert len(books[name]) == pairs
