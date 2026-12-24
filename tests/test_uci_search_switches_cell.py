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
CHILD = {"PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}


@pytest.fixture
def reader() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("uq_read", str(SOURCE / "uq_read.py.txt"))
    spec = importlib.util.spec_from_loader("uq_read", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


# --- the seat is the engine ------------------------------------------------------------------------------------------


def _answers(command: list[str], options: dict[str, str]) -> list[list[str]]:
    """What an engine says to three searches, without times."""
    p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         bufsize=1, env=gpu_free_env(CHILD), cwd=REPO)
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
    tool, sock = str(SOURCE / "uq_net.py.txt"), tmp_path / "s"
    owner = subprocess.Popen([sys.executable, tool, "owner", "--socket", str(sock), "--engines", "3", "--checkpoint", str(net),
                              "--device", "cpu", "--coalesce-rows", "0", "--out", str(tmp_path / "owner.json")],
                             stdout=subprocess.PIPE, text=True, env=gpu_free_env(CHILD))
    try:
        assert owner.stdout is not None
        while "ready for 3 engines" not in (line := owner.stdout.readline()):
            assert line, "the network process ended before it was ready"
        got = {}
        seat = [sys.executable, tool, "seat", "--socket", str(sock), "--device", "cpu"]
        for name, options in (("default", {}), ("T", reader.CANDIDATES["T"])):
            got[name] = _answers(seat, options)
            alone = _answers([sys.executable, "-m", "chess_anti_engine.uci", "--checkpoint", str(net), "--device", "cpu",
                              "--no-compile"], options)
            assert got[name] == alone
        assert got["default"] != got["T"]
        # Setting an option changes nothing by itself: at today's values the answers are today's. (The run was played before
        # `in_tree_twofold` became the default; then the default seat had `any_twofold`.)
        today = {"QSpreadFloor": "1e-8", "RepetitionDraw": "in_tree_twofold", "CScale": "0.025", "CScaleRoot": "7"}
        assert set(today) == set(reader.CANDIDATES["T"])
        assert got["default"] == _answers(seat, today)
        assert owner.wait(60) == 0      # it leaves by itself after its last engine
    finally:
        owner.kill()
        owner.wait()
    record = json.loads((tmp_path / "owner.json").read_text())
    assert record["net_sha256"] == hashlib.sha256(net.read_bytes()).hexdigest()
    assert record["rows"] > 0


# --- the reader ------------------------------------------------------------------------------------------------------


# A is White in the first game of a pair. It wins one game of the first pair and both of the second.
LINES = ("e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7", "e2e4 e7e5 f1c4 b8c6 d1h5 g8f6 h5f7", "e2e4 f7f6 d2d4 g7g5 d1h5", "f2f3 e7e6 g2g4 d8h4")
RESULTS = ("1-0", "1-0", "1-0", "0-1")


def _cell(root: Path, reader: ModuleType, lines: tuple[str, ...] = LINES, nodes: int = 64, score: int = 10) -> Path:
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
    rows, games, pgn = [], [], []
    for i, (line, result) in enumerate(zip(lines, RESULTS, strict=True)):
        white = i % 2 == 0
        game = chess.pgn.Game()
        game.headers["Round"], node = str(i + 1), game
        moves = line.split()
        for ply, move in enumerate(moves, 1):
            node = node.add_variation(chess.Move.from_uci(move))
            rows.append({"game": i + 1, "ply": ply, "move": move, "nodes": 1 if ply == len(moves) else nodes, "score_cp_white": score})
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


def _read(reader: ModuleType, d: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
          pairs: int = 2, floor: int = 1) -> dict[str, Any]:
    monkeypatch.setitem(reader.CELLS, "64", (64, pairs, floor, 600))
    code = reader.cell(str(d), "64__S", 1)
    out = json.loads(capsys.readouterr().out)
    assert code == (out["verdict"] != "READ")
    return out


def test_the_reader_reads_a_clean_cell(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    out = _read(reader, _cell(tmp_path, reader), capsys, monkeypatch)
    assert out["invalid"] == []
    assert (out["pairs"], out["score"], out["wdl"], out["pair_scores"]) == (2, 0.75, [3, 0, 1], "0.5 1.0")


def test_the_estimate_is_the_mean_over_pairs_and_its_interval(reader: ModuleType) -> None:
    # 30 pairs at 0.75 and 10 at 0.25: mean 0.625, spread 0.21926, so 0.625 +- 1.96 * 0.21926 / sqrt(40) = 0.55705 to 0.69295
    got = reader.estimate([0.75] * 30 + [0.25] * 10)
    assert got == {"score": 0.625, "pair_sd": 0.2193, "elo": [88.7, 39.8, 141.4]}


@pytest.mark.parametrize(("floor", "verdict"), [(2, "READ"), (3, "UNREAD")])
def test_a_match_cut_at_the_wall_limit_is_read_from_its_floor_on(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str],
                                                                 monkeypatch: pytest.MonkeyPatch, floor: int, verdict: str) -> None:
    d = _cell(tmp_path, reader)
    (d / "match.rc").write_text("3 0\n")
    (d / "games.jsonl").write_text((d / "games.jsonl").read_text().replace('"games": 4', '"games": 8'))
    out = _read(reader, d, capsys, monkeypatch, pairs=4, floor=floor)
    assert out["verdict"] == verdict
    assert out["invalid"] == ([] if verdict == "READ" else ["4 of 8 games"])


@pytest.mark.parametrize(("change", "why"), [
    ({"lines": (LINES[0], LINES[0], LINES[2], LINES[2])}, "the same game twice"),
    ({"nodes": 5, "score": 0}, "node counts of seat A"),      # each has a known reason, but no search ran in full
])
def test_the_reader_refuses_games_that_show_nothing(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str],
                                                    monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], why: str) -> None:
    out = _read(reader, _cell(tmp_path, reader, **change), capsys, monkeypatch)
    assert any(why in x for x in out["invalid"]), out["invalid"]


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
    ("owner.json", '"engines": 2', '"engines": 3', "network process's record"),
    ("games.jsonl", '"engine_b": "python', '"engine_b": "python3', "engine commands differ"),
    ("games.jsonl", '"termination": "rules"', '"termination": "max_plies"', "terminations"),
    ("moves.csv", "1,1,e2e4,64", "1,1,e2e4,5", "without a reason"),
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


BOTH = {"64__T": 30, "64__S": 30, "64__R": 0, "256__T": 30, "256__S": 40}      # S is the finalist


@pytest.mark.parametrize(("cells", "run", "final", "verdict"), [
    ({}, "64__T", "decide", "NOT FINISHED"),
    ({"64__T": 20}, "64__S", "decide", "NOT FINISHED"),
    ({"64__T": 1, "64__S": 1}, "64__R", "decide", "NOT FINISHED"),
    ({"64__T": 1, "64__S": 1, "64__R": 0}, "decide", "decide", "THE DEFAULT STAYS"),
    ({"64__T": 30, "64__S": 1, "64__R": 0}, "256__T", "decide", "NOT FINISHED"),
    ({"64__T": 30, "64__S": 1, "64__R": 0, "256__T": 10}, "decide", "decide", "THE DEFAULT STAYS"),
    (BOTH, "decide", "final1__S", "FINALIST S: PLAY THE FINAL"),
    ({**BOTH, "256__T": 50}, "decide", "final1__T", "FINALIST T: PLAY THE FINAL"),
    ({**BOTH, "final1__S": 90, "final2__S": 90}, "decide", "final3__S", "FINALIST S: PLAY THE FINAL"),
    ({**BOTH, "final1__S": -40, "final2__S": 30, "final3__S": 20}, "decide", "decide", "CHANGE THE DEFAULT TO S"),
    ({**BOTH, "final1__S": -60, "final2__S": 30, "final3__S": 20}, "decide", "decide", "THE DEFAULT STAYS"),
    # An UNREAD cell of a candidate holds the verdict back, whatever the other one shows; the repetition rule's cell does not.
    ({**BOTH, "64__S": None}, "decide", "decide", "UNREAD"),
    ({"64__T": None, "64__S": 30, "64__R": 0}, "256__S", "decide", "NOT FINISHED"),      # and it gets no cell at 256 nodes
    ({**BOTH, "final1__S": None}, "decide", "decide", "UNREAD"),
    ({**BOTH, "64__R": None}, "decide", "final1__S", "FINALIST S: PLAY THE FINAL"),
])
def test_the_rule(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str], cells: dict[str, float | None],
                  run: str, final: str, verdict: str) -> None:
    _readings(tmp_path, cells)
    assert (reader.following(str(tmp_path), "run"), reader.following(str(tmp_path), "final")) == (run, final)
    reader.decide(str(tmp_path), "run")
    assert json.loads(capsys.readouterr().out)["verdict"] == verdict


def _readings(d: Path, cells: dict[str, float | None]) -> None:
    """Each interval is the estimate +- 19 Elo, and a pair scores 1/2 + Elo/1000 on average; None is an UNREAD cell."""
    for name, elo in cells.items():
        score = 0.5 + (elo or 0) / 1000
        reading = {"verdict": "UNREAD", "pairs": 0} if elo is None else {
            "verdict": "READ", "pairs": 2, "elo": [elo, elo - 19, elo + 19], "score": score, "pair_scores": f"{score - 0.1} {score + 0.1}"}
        (d / f"{name}.json").write_text(json.dumps(reading))


@pytest.mark.parametrize(("elo", "verdict"), [(0, "NOT WORSE"), (-18, "NOT WORSE"), (-20, "WORSE"), (None, "UNREAD")])
def test_the_repetition_rule_alone_is_only_checked_for_harm(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str],
                                                            elo: float | None, verdict: str) -> None:
    _readings(tmp_path, {"64__T": 1, "64__S": 1, "64__R": elo})
    assert reader.decide(str(tmp_path), "run") == (elo is None)
    assert json.loads(capsys.readouterr().out)["repetition_rule_alone"] == verdict
    assert reader.decide(str(tmp_path), "final") == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["verdict"], out["repetition_rule_alone"]) == ("THE DEFAULT STAYS", verdict)


def test_the_options_are_those_of_the_record(reader: ModuleType) -> None:
    rule = {"RepetitionDraw": "in_tree_twofold"}
    record = {"R": rule, "S": {**rule, "QSpreadFloor": "2.0"},
              "T": {**rule, "QSpreadFloor": "2.0", "CScale": "0.087", "CScaleRoot": "13"}}
    assert record == reader.OPTIONS
    assert set(reader.CANDIDATES) == {"S", "T"}


def test_no_opening_is_in_two_books(tmp_path: Path, reader: ModuleType) -> None:
    source = tmp_path / "eval.jsonl"
    source.write_text("".join(json.dumps({"line": f"opening {i}"}) + "\n" for i in range(1100)))
    reader.books(str(source), str(tmp_path))
    books = {name: (tmp_path / f"book_{name}.txt").read_text().splitlines() for name, _ in reader.BOOKS}
    assert {name: len(x) for name, x in books.items()} == dict(reader.BOOKS)
    assert len({x for b in books.values() for x in b}) == sum(n for _, n in reader.BOOKS)
    for name, (_, pairs, _, _) in reader.CELLS.items():
        assert len(books[name]) == pairs


def test_the_verdict_follows_from_the_published_readings(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    readings: dict[str, Any] = json.loads((SOURCE / "readings.json").read_text())
    text = (REPO / "docs/experiments/2026-12-23-uci-search-switches.md").read_text().replace("−", "-").replace("+", "")
    for name, r in readings.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
        got = reader.estimate([float(x) for x in r["pair_scores"].split()])
        assert {k: r[k] for k in got} == got
        wins, draws, losses = r["wdl"]
        assert (wins + draws + losses, wins + draws / 2) == (2 * r["pairs"], pytest.approx(2 * r["pairs"] * r["score"], abs=0.01))
        elo, low, high = r["elo"]
        row = next(x for x in text.splitlines() if x.startswith(f"| **{name[-1]}**, ") and f"| {r['pairs']} |" in x)
        assert f"| {wins}, {draws}, {losses} | {elo} [{low}, {high}] |" in row
    assert reader.decide(str(tmp_path), "run") == 0
    assert json.loads(capsys.readouterr().out) == json.loads((SOURCE / "decision.json").read_text())
    runs = json.loads((SOURCE / "identities.json").read_text())["run"]
    for name in ("uq_net.py", "uq_read.py"):       # the scripts of the source folder are the ones that played
        assert hashlib.sha256((SOURCE / f"{name}.txt").read_bytes()).hexdigest() == runs[name]
