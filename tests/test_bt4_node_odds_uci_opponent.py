"""bt4_node_odds_match.py against a generic UCI opponent: --gumbel and --engine-option reach their consumers.

CPU only. The opponent is a stub UCI engine (python-chess picks its first legal move) that logs every line it
receives; our side's ``pick_moves_for_boards`` is replaced by a recorder, so the test reads the search knobs from
the CONSUMER's own keyword arguments and the engine options from what the engine was actually sent.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import signal
import sys
from pathlib import Path
from typing import Any

import chess
import pytest

from scripts import bt4_node_odds_match as match

STUB = r'''
import sys
import chess
log = open(sys.argv[1], "a", encoding="utf-8")
board = chess.Board()
for line in sys.stdin:
    line = line.strip()
    log.write(line + "\n"); log.flush()
    if line == "uci":
        print("id name StubFish 1")
        print("id author test")
        for opt in ("Threads type spin default 1 min 1 max 1", "Hash type spin default 16 min 1 max 64",
                    "SyzygyPath type string default <empty>", "Skill Level type spin default 20 min 0 max 20"):
            print("option name " + opt)
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position fen "):
        fen, _, moves = line[len("position fen "):].partition(" moves ")
        board = chess.Board(fen)
        for m in moves.split():
            board.push_uci(m)
    elif line == "position startpos":
        board = chess.Board()
    elif line.startswith("go"):
        move = next(iter(board.legal_moves))
        print("info depth 1 nodes 7 pv " + move.uci())
        print("bestmove " + move.uci(), flush=True)
    elif line == "quit":
        break
'''


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Everything main() needs, stubbed off the GPU and off the tablebases; returns a runner."""
    import chess_anti_engine.selfplay.match as selfplay_match
    import chess_anti_engine.tablebase as tablebase
    import chess_anti_engine.uci.model_loader as model_loader
    from chess_anti_engine.moves.encode import move_to_index
    from chess_anti_engine.utils import gpu_gate
    from scripts import arena_standard

    gates: list[str] = []
    calls: list[dict[str, Any]] = []

    def fake_gate(_tool: str, *, allow_reason: str | None = None, device: str = "cuda") -> None:
        del allow_reason
        gates.append(device)

    def fake_pick(_model: object, boards: list[chess.Board], **kw: Any) -> list[int]:
        calls.append(kw)
        return [move_to_index(next(iter(b.legal_moves)), b) for b in boards]

    class _TB:
        def close(self) -> None:
            pass

    monkeypatch.setattr(gpu_gate, "require_gpu_idle", fake_gate)
    monkeypatch.setattr(selfplay_match, "pick_moves_for_boards", fake_pick)
    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", lambda *_a, **_k: object())
    monkeypatch.setattr(arena_standard, "build_arena_evaluator", lambda *_a, **_k: None)
    monkeypatch.setattr(tablebase, "open_strict_match_tablebase", lambda *_a, **_k: _TB())
    monkeypatch.setattr(tablebase, "SyzygyProbe", lambda *_a, **_k: None)
    monkeypatch.setattr(tablebase, "rule50_match_result", lambda *_a, **_k: None)
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}

    stub = tmp_path / "stub_uci.py"
    stub.write_text(STUB, encoding="utf-8")
    engine_log = tmp_path / "engine.log"
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"not a real checkpoint")
    openings = tmp_path / "eval.jsonl"
    openings.write_text(json.dumps({"id": "o0", "line": f"{chess.STARTING_FEN} | e2e4 e7e5"}) + "\n", encoding="utf-8")

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def run(*extra: str, label: str = "L") -> dict[str, Any]:
        argv = ["--checkpoint", str(ckpt), "--checkpoint-sha256", sha(ckpt), "--openings", str(openings),
                "--openings-sha256", sha(openings), "--pair-offset", "0", "--pairs", "1", "--seed", "1",
                "--device", "cpu", "--max-plies", "4", "--lc0-procs", "1", "--syzygy", "unused",
                "--lc0-cmd", f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))} {shlex.quote(str(engine_log))}",
                "--out-dir", str(tmp_path / "out"), "--label", label, *extra]
        rc = match.main(argv)
        assert rc == 0
        out = tmp_path / "out"
        return {
            "settings": json.loads((out / f"settings_{label}.json").read_text(encoding="utf-8")),
            "games": [json.loads(x) for x in (out / f"games_{label}.jsonl").read_text(encoding="utf-8").splitlines()],
            "pgn": (out / f"{label}.pgn").read_text(encoding="utf-8"),
            "sent": engine_log.read_text(encoding="utf-8").splitlines(),
        }

    yield run, calls, gates
    for s, h in saved.items():
        signal.signal(s, h)


SF_OPTS = ("--engine-option", "Threads=1", "--engine-option", "Hash=16", "--engine-option", "SyzygyPath=/tb/a:/tb/b")
SPEC = "c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold"


def test_gumbel_overrides_and_engine_options_reach_their_consumers(harness) -> None:
    run, calls, gates = harness
    got = run(*SF_OPTS, "--gumbel", SPEC, "--opponent-name", "SF_n64", "--pgn-event", "scratch-anchor")
    # our side: every search call received the overridden knobs (read off the consumer's own kwargs)
    assert calls, "our side never searched"
    for kw in calls:
        g = kw["gumbel_overrides"]
        assert (g["c_scale"], g["c_visit"], g["topk"], g["policy_temp"], g["repetition_draw"]) == \
            (1.0, 50, 16, 1.0, "in_tree_twofold")
        assert kw["temperature"] == match.TEMPERATURE
        assert kw["gumbel_add_noise"] is False
    # the opponent: exactly the requested options were sent, none of lc0's defaults
    sent = got["sent"]
    assert "setoption name Hash value 16" in sent
    assert "setoption name SyzygyPath value /tb/a:/tb/b" in sent
    assert "setoption name Threads value 1" in sent
    assert not [ln for ln in sent if "NNCacheSize" in ln or "Backend" in ln]
    assert any(ln.startswith("go nodes 1") for ln in sent)
    # the settings file banks the realised search and the opponent's identity
    s = got["settings"]
    assert s["ours"]["gumbel_spec"] == SPEC
    assert s["ours"]["search"]["gumbel"]["c_scale"] == 1.0
    assert s["ours"]["gumbel"]["c_visit"] == 50
    assert s["lc0"]["options"] == [["Threads", "1"], ["Hash", "16"], ["SyzygyPath", "/tb/a:/tb/b"]]
    assert s["lc0"]["options_source"] == "--engine-option"
    assert s["lc0"]["id"] == ["id name StubFish 1", "id author test"]
    assert s["lc0"]["weights"] is None
    assert s["lc0"]["binary"] == str(Path(sys.executable).resolve())
    assert s["lc0"]["binary_sha256"] is not None
    assert s["lc0"]["name"] == "SF_n64"
    assert '[Black "SF_n64"]' in got["pgn"]
    assert '[Event "scratch-anchor L"]' in got["pgn"]
    assert len(got["games"]) == 2
    assert {g["we_are_white"] for g in got["games"]} == {True, False}
    assert gates == ["cuda"]   # an engine of unknown device counts as a GPU user


def test_without_gumbel_our_side_is_the_plain_training_shape(harness) -> None:
    from scripts.arena_standard import overrides_with_volatility, resolve_search_shape

    run, calls, _ = harness
    got = run(*SF_OPTS)
    base = overrides_with_volatility(resolve_search_shape("training"), {})
    assert calls
    assert all(kw["gumbel_overrides"] == base for kw in calls)
    assert got["settings"]["ours"]["gumbel_spec"] is None
    assert '[Black "BT4_n1"]' in got["pgn"]


def test_an_option_the_engine_does_not_advertise_is_refused(harness) -> None:
    run, calls, _ = harness
    with pytest.raises(RuntimeError, match=r"does not advertise option\(s\) \['NNCacheSize'\]"):
        run("--engine-option", "Hash=16", "--engine-option", "NNCacheSize=0")
    assert not calls


def test_lc0_backend_is_refused_when_engine_options_replace_the_defaults(harness) -> None:
    run, _, gates = harness
    with pytest.raises(SystemExit, match="--lc0-backend is not applied"):
        run("--engine-option", "Hash=16", "--lc0-backend", "eigen")
    assert gates == []


@pytest.mark.parametrize(("extra", "device", "gated"), [
    (["--engine-option", "Backend=eigen"], "cpu", "cpu"),
    (["--engine-option", "Backend=cuda-auto"], "cpu", "cuda"),
    (["--engine-option", "Hash=16"], "cpu", "cuda"),
    (["--engine-option", "Backend=eigen"], "cuda", "cuda"),
])
def test_gate_device_with_engine_options(extra: list[str], device: str, gated: str) -> None:
    args = match.parse_args(["--checkpoint", "x", "--checkpoint-sha256", "0", "--openings", "x",
                             "--openings-sha256", "0", "--pair-offset", "0", "--pairs", "1", "--seed", "1",
                             "--device", device, "--lc0-cmd", "e", "--syzygy", "s", "--out-dir", "o",
                             "--label", "L", *extra])
    _, gpu = match.opponent_options(args)
    assert ("cuda" if gpu else args.device) == gated


def test_lc0_defaults_are_unchanged_without_engine_options() -> None:
    args = match.parse_args(["--checkpoint", "x", "--checkpoint-sha256", "0", "--openings", "x",
                             "--openings-sha256", "0", "--pair-offset", "0", "--pairs", "1", "--seed", "1",
                             "--lc0-cmd", "e", "--syzygy", "s", "--out-dir", "o", "--label", "L"])
    assert match.opponent_options(args) == ([("Threads", "1"), ("NNCacheSize", "0"), ("Backend", "cuda-auto")], True)


def test_uci_option_names_with_spaces_are_parsed() -> None:
    lines = ["id name X", "option name Skill Level type spin default 20 min 0 max 20",
             "option name SyzygyPath type string default <empty>", "uciok"]
    assert match.advertised_options(lines) == {"skill level", "syzygypath"}
    assert match.parse_engine_options(["Skill Level=3", "SyzygyPath="]) == [("Skill Level", "3"), ("SyzygyPath", "")]
    with pytest.raises(SystemExit, match="Name=Value"):
        match.parse_engine_options(["Hash"])
