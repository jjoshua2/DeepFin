"""The panel of a run in two parts, from the first cell to the decision, with three revisions in play: the first part's, the
second part's (which plays the games) and the panel code's own. The nets' manifests are synthetic and no GPU is used. One cell
is played for real by the games runner on the panel's own arguments, with a scripted engine and a scripted player; the record's
command block runs in bash over stand-in worktrees."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from scripts import bt4_node_odds_match as runner
from scripts import vp_checks
from scripts import vp_panel as op
from scripts import vp_values as v
from scripts.tied_prepare import sha
from tests.test_vp_panel import _end, _play, _start_record

FIRST, PARENT = "a" * 40, "c" * 40
SEAM = {"A": 471, "B": 471, "H": 461}
# White's king takes the last pawn: a game is over after one ply, whoever plays White.
OPENING = "7k/8/8/8/8/p7/8/K7 b - - 0 1 | a3a2"
ENGINE = """#!{python}
import sys, chess
board = chess.Board()
for line in sys.stdin:
    line = line.strip()
    if line == "uci":
        print("id name Stockfish dev-20260420-ed651aab")
        for x in ("Threads type spin default 1 min 1 max 8", "Hash type spin default 16 min 1 max 64", "SyzygyPath type string default <empty>",
                  "UCI_LimitStrength type check default false"):
            print("option name " + x)
        print("uciok", flush=True)
    elif line == "isready":
        print("info string Found 510 WDL and 510 DTZ tablebase files (up to 6-man).")
        print("readyok", flush=True)
    elif line.startswith("position fen "):
        fen, _, moves = line[len("position fen "):].partition(" moves ")
        board = chess.Board(fen)
        for m in moves.split():
            board.push_uci(m)
    elif line.startswith("go nodes "):
        move = min(board.legal_moves, key=lambda m: not board.is_capture(m)).uci()
        print(f"info depth 1 nodes {{line.split()[2]}} pv {{move}}")
        print("bestmove " + move, flush=True)
    elif line == "quit":
        break
"""


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _repo(path: Path, files: dict[str, str]) -> str:
    """A git worktree with one commit; its HEAD."""
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", path.name]):
        subprocess.run([*git, *args], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def _net(run: Path, line: str, g: int, revision: str) -> str:
    """A net, its manifest and its receipt, as a generation leaves them; the receipt's digest."""
    gen = run / line / f"loop/gen_{g:04d}"
    model = gen / "train/model_avg.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(f"{line}{g}".encode())
    average = {"sha256": sha(model)}
    _write(gen / "train/manifest.json", {
        "schema": "SIMPLE_RL_STAGE_V1", "stage": "train", "generation": g, "git": {"sha": revision, "dirty": False},
        "config": {"arch": {"_schema_version": 20, "num_layers": 8, "embed_dim": 256, "qkv_projection": "split"},
                   "realised": {"device": "cuda", "weight_average": average}},
        "outputs": {"model_avg": {"path": str(model), **average}}, "summary": {"weight_average": average},
        "runtime": {"torch": torch.__version__}})
    _write(gen / "phase.json", {"train_sha": sha(gen / "train/manifest.json")})
    return sha(gen / "phase.json")


@pytest.fixture
def panel(tmp_path, monkeypatch) -> SimpleNamespace:
    """A sealed run in two parts whose B was rejected in generation 474: its four (470-473) lie in both parts."""
    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    player = tmp_path / "player"
    second = _repo(player, {"x": "the run's pin"})
    vo, first, run, bank = (tmp_path / x for x in ("VO", "VP-20261221", "VP-20261222", "bank"))
    end = _end({"B": 26}, ("B",))
    for line, rows in end["generations"].items():
        for r in rows:
            g = r["generation"]
            r["seal"] = _net(*((first, line, g, FIRST) if g <= SEAM[line] else (run, line, g, second)))
    seals = [{"generation": g, "seal": _net(vo, "F", g, PARENT)} for g in (400, 444, 445, 446, 447)]
    _write(vo / "start.json", {"bases": {"F": 399}})
    _write(vo / "end.json", {"generations": {"F": seals}})
    # the second part's directory holds the first part's last manifests as copies, and the fork's next generation
    for line in SEAM:
        copy = run / line / "loop/gen_0448/train/manifest.json"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text((first / line / "loop/gen_0448/train/manifest.json").read_text())
    _write(first / "start.json", {"first": 1})
    start = _start_record()
    start["parent"].update(run=str(vo), end_sha256=sha(vo / "end.json"), revision=PARENT)
    start.update(run=str(run), revision=second, predecessor={
        "run": str(first), "start_sha256": sha(first / "start.json"), "records_sha256": v.CONTINUES["records_sha256"], "revision": FIRST,
        "lines": {x: {"base": g} for x, g in SEAM.items()}, "failed": {"label": "A-472"}})
    _write(run / "start.json", start)
    _write(run / "end.json", end)

    engine = bank / op.tm.SF
    engine.parent.mkdir(parents=True)
    engine.write_text(ENGINE.format(python=sys.executable))
    engine.chmod(0o755)
    book = "openings/new.jsonl"
    (bank / book).parent.mkdir(parents=True, exist_ok=True)
    (bank / book).write_text("".join(json.dumps({"id": f"o{i}", "line": OPENING}) + "\n" for i in range(1800)))
    search = resolve_search_shape("training")
    _write(bank / op.tm.REF, {"search_candidate": apply_search_overrides(search, spec=op.tm.GUMBEL).as_record()})
    monkeypatch.setattr(op.tm, "SF_SHA", sha(engine))
    monkeypatch.setattr(op.tm, "REF_SHA", sha(bank / op.tm.REF))
    monkeypatch.setattr(v, "BOOK", (book, sha(bank / book)))
    monkeypatch.setattr(v, "CONTINUES", {**v.CONTINUES, "start_sha256": sha(first / "start.json")})
    assert vp_checks.registered(start)
    return SimpleNamespace(run=run, bank=bank, out=tmp_path / "fixed", end=sha(run / "end.json"), player=player, second=second,
                           search=search)


def _command(monkeypatch, capsys, p: SimpleNamespace, *action: str) -> tuple[int, str]:
    """``P`` of the record's block."""
    monkeypatch.setattr("sys.argv", ["vp_panel.py", action[0], "--run", str(p.run), "--bank", str(p.bank), "--out", str(p.out),
                                     "--end-sha256", p.end, *action[1:]])
    code = op.main()
    return code, capsys.readouterr().out


def test_from_the_first_cell_to_the_decision(panel, monkeypatch, capsys):
    """Pilot, panel, decision and recount, each cell with the arguments the panel gives. The games' revision is the run's, whatever
    the panel code's is; a cell that another revision played is refused before it is sealed."""
    def play(label: str, *rungs: str, revision: str = panel.second) -> None:
        code, said = _command(monkeypatch, capsys, panel, "argv", "--label", label, *rungs)
        assert code == 0
        _play(panel.bank, said.splitlines(), v.BOOK[0], revision=revision, torch=torch.__version__, base=panel.search)

    start = op._start(panel.run, dict(op.START_RUNG), panel.end)
    pilots = [r["label"] for s in ("100", "256") for r in op.pilot_rows(start, s, op.START_RUNG[s])]
    assert {x.split("_")[2] for x in pilots} == {"A-495", "B-473", "H-476"}
    tool = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(op.__file__).parent, capture_output=True, text=True, check=False).stdout.strip()
    for other in {FIRST, PARENT, tool or "e" * 40}:
        play(pilots[0], revision=other)
        with pytest.raises(ValueError, match="match producer"):
            _command(monkeypatch, capsys, panel, "seal", "--label", pilots[0])
    for label in pilots:
        play(label)
        assert _command(monkeypatch, capsys, panel, "seal", "--label", label)[0] == 0
    code, said = _command(monkeypatch, capsys, panel, "pilot")
    assert code == 0
    chosen = {s: x["chosen"] for s, x in json.loads(said).items()}
    assert chosen == dict(op.START_RUNG)
    rungs = ("--rungs", json.dumps(chosen))
    start = op._start(panel.run, chosen, panel.end)
    rows = op.plan(start, chosen)
    made = {(r["line"], r["generation"]): str(op._inputs(panel.run, panel.bank, start, op._cell(r))[0]) for r in rows}
    assert {g for x, g in made if x == "B"} == {470, 471, 472, 473}
    for (line, g), net in made.items():
        home = "VO" if line == "F" else "VP-20261221" if g <= SEAM[line] else "VP-20261222"
        assert f"/{home}/{line}/loop/gen_{g:04d}/" in net
    for r in rows:
        _play(panel.bank, op.argv(panel.run, panel.bank, panel.out, start, r), v.BOOK[0], revision=panel.second,
              torch=torch.__version__, base=panel.search)
        op._audit(panel.run, panel.bank, panel.out, start, r, commit=True)
    tail = (*rungs, "--decision-out", str(panel.out / "decision.json"))
    assert _command(monkeypatch, capsys, panel, "decide", *tail)[0] == 0
    data = json.loads((panel.out / "decision.json").read_text())
    assert data["played_at"] == panel.second
    assert data["arms"]["B"]["generations"]["B"] == [470, 471, 472, 473]
    assert _command(monkeypatch, capsys, panel, "check", *tail)[0] == 0
    (panel.out / "decision.json").write_text(json.dumps({**data, "played_at": FIRST}))
    with pytest.raises(ValueError, match="does not recount"):
        _command(monkeypatch, capsys, panel, "check", *tail)
    # the same for a cell whose files change after the seal
    settings = panel.out / "cells" / rows[0]["label"] / f"settings_{rows[0]['label']}.json"
    settings.write_text(settings.read_text().replace(panel.second, FIRST))
    with pytest.raises(ValueError, match="match producer"):
        _command(monkeypatch, capsys, panel, "decide", *tail)


@pytest.mark.parametrize("line", ["B-473", "A-495"])
def test_the_runner_plays_the_panels_own_arguments(panel, monkeypatch, capsys, line):
    """A cell of 200 games by the real runner in a worktree at the run's revision: the panel seals it. Played from another
    worktree, such as the panel code's, it is refused. The gate is asked for the card alone."""
    import chess

    import chess_anti_engine.selfplay.match as selfplay_match
    import chess_anti_engine.tablebase as tablebase
    from chess_anti_engine.moves.encode import move_to_index
    from chess_anti_engine.uci import model_loader
    from chess_anti_engine.utils import gpu_gate
    from scripts import arena_standard

    asked: list[dict] = []

    def gate(_tool: str, **kw: Any) -> gpu_gate.GateDecision:
        asked.append(kw)
        return gpu_gate.GateDecision(0, "OK", marker="1:x", readings={"foreign": []})

    def pick(_model: object, boards: list[chess.Board], **_kw: Any) -> list[int]:
        def capture(b: chess.Board) -> chess.Move:
            return min(b.legal_moves, key=lambda m: not b.is_capture(m))
        time.sleep(0.1)  # a cell without search time is refused
        return [move_to_index(capture(b), b) for b in boards]

    monkeypatch.setattr(gpu_gate, "require_gpu_idle", gate)
    monkeypatch.setattr(selfplay_match, "pick_moves_for_boards", pick)
    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", lambda *_a, **_k: object())
    monkeypatch.setattr(arena_standard, "build_arena_evaluator", lambda *_a, **_k: None)
    monkeypatch.setattr(tablebase, "open_strict_match_tablebase", lambda *_a, **_k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(tablebase, "SyzygyProbe", lambda *_a, **_k: None)
    monkeypatch.setattr(tablebase, "rule50_match_result", lambda *_a, **_k: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    label = f"pilot_{op.START_RUNG['100']}_{line}_s100_c16"
    cell = panel.out / "pilot" / label
    other = panel.player.with_name("other")
    _repo(other, {"x": "the panel code's worktree"})
    try:
        for worktree in (other, panel.player):
            code, said = _command(monkeypatch, capsys, panel, "argv", "--label", label)
            assert code == 0
            monkeypatch.chdir(worktree)
            assert runner.main(said.splitlines()) == 0
            capsys.readouterr()
            if worktree is other:
                with pytest.raises(ValueError, match="match producer"):
                    _command(monkeypatch, capsys, panel, "seal", "--label", label)
                assert not (cell / "DONE").exists()
                cell.rename(panel.out / "refused")
    finally:
        for s, h in saved.items():
            signal.signal(s, h)
    assert _command(monkeypatch, capsys, panel, "seal", "--label", label)[0] == 0
    assert (cell / "DONE").exists()
    summary = json.loads((cell / f"summary_{label}.json").read_text())
    assert (summary["games"], summary["D"]) == (200, 200)
    assert [kw["device"] for kw in asked] == ["cuda", "cuda"]
    assert all(kw.get("shared_need_mib") is None for kw in asked)


# ── The record's command block ─────────────────────────────────────────────

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md"
PANEL_STUB = '''
import json, sys
from pathlib import Path
START_RUNG = {"100": "r1", "256": "r2"}
def _start(run, rungs, end): return {}
def search_of(out): return out.name
def pilot_rows(start, s, rung): return [{"label": f"pilot_{rung}_s{s}_c{k}"} for k in (16, 17)]
def plan(start, rungs, search): return [{"label": f"{rungs[s]}_s{s}_c0"} for s in rungs]
def main():
    a = dict(zip(sys.argv[2::2], sys.argv[3::2])); out = Path(a["--out"]); action = sys.argv[1]
    d = out / ("pilot" if a.get("--label", "").startswith("pilot_") else "cells") / a.get("--label", "")
    with (out / "actions").open("a") as f: f.write(action + " " + a.get("--label", "") + "\\n")
    if action == "argv": print("--out-dir"); print(d); print("--label"); print(a["--label"])
    if action == "seal":
        assert (d / "git_head").read_text() == json.loads((Path(a["--run"]) / "start.json").read_text())["revision"]
        (d / "DONE").write_text("")
    if action == "pilot":
        done = {s: all((out / "pilot" / r["label"] / "DONE").exists() for r in pilot_rows({}, s, x)) for s, x in START_RUNG.items()}
        print(json.dumps({s: {"chosen": START_RUNG[s]} if done[s] else {"next": START_RUNG[s]} for s in done}))
    if action == "decide": Path(a["--decision-out"]).write_text(a["--rungs"])
if __name__ == "__main__": main()
'''
RUNNER_STUB = '''
import subprocess, sys
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); d = Path(a["--out-dir"]); d.mkdir(parents=True)
(d / "git_head").write_text(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
'''


def _blocks() -> list[str]:
    return [x.split("\n```", 1)[0] for x in RECORD.read_text().split("```bash\n")[1:]]


def test_the_amendments_block_is_the_registered_one_with_the_panels_worktree():
    registered, amended = _blocks()
    old, new = registered.splitlines(), amended.splitlines()
    added = [x for x in new if x not in old]
    assert len(new) == len(old) + 1
    assert [x for x in old if x not in new] == [x for x in old if '"${W:?}"' in x or "status --porcelain" in x
                                                or x.startswith(("P() ", '  PYTHONPATH="$W" "$PY" -c'))]
    assert len(added) == 5
    assert all('"$T' in x or "${T:?}" in x or "rev-parse HEAD" in x for x in added)
    assert [x for x in new if "scripts/" + Path(runner.__file__).name in x] == [x for x in old if "scripts/" + Path(runner.__file__).name in x]


def test_the_amendments_block_runs(tmp_path):
    """In bash, over stand-ins for the two worktrees: the runner of ``W`` plays and the panel code of ``T`` does the rest. With
    ``W`` at another revision nothing is played."""
    name = "scripts/" + Path(runner.__file__).name
    never = "raise SystemExit('the wrong worktree')\n"
    w, t, run, out = (tmp_path / x for x in ("W", "T", "VP-20261222", "panel/fixed"))
    head = _repo(w, {name: RUNNER_STUB, "scripts/vp_panel.py": never, "scripts/__init__.py": ""})
    _repo(t, {name: never, "scripts/vp_panel.py": PANEL_STUB, "scripts/__init__.py": ""})

    def block(revision: str) -> subprocess.CompletedProcess:
        _write(run / "start.json", {"revision": revision})
        env = {**os.environ, "W": str(w), "T": str(t), "PY": sys.executable, "RUN": str(run), "END": "e" * 64, "BANK": str(tmp_path / "bank"),
               "O": str(out), "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(["bash", "-c", _blocks()[1]], env=env, capture_output=True, text=True, check=False, cwd=tmp_path)

    refused = block(FIRST)
    assert refused.returncode != 0
    assert not (out / "actions").exists()
    done = block(head)
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "decision.json").read_text()) == {"100": "r1", "256": "r2"}
    played = [x.split()[1] for x in (out / "actions").read_text().splitlines() if x.startswith("argv")]
    assert played == ["pilot_r1_s100_c16", "pilot_r1_s100_c17", "pilot_r2_s256_c16", "pilot_r2_s256_c17", "r1_s100_c0", "r2_s256_c0"]
    assert [x.split()[1] for x in (out / "actions").read_text().splitlines() if x.startswith("seal")] == played
