"""bt4_node_odds_match.py against a generic UCI opponent: --gumbel and --engine-option reach their consumers.

CPU only. The opponent is a stub UCI engine (python-chess picks its first legal move) that logs every line it
receives; our side's ``pick_moves_for_boards`` is replaced by a recorder, so the test reads the search knobs from
the CONSUMER's own keyword arguments and the engine options from what the engine was actually sent.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import sys
import threading
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from scripts import bt4_node_odds_match as match

STUB = r'''
import os
import sys
import chess
log = open(sys.argv[1], "a", encoding="utf-8")
board = chess.Board()
for line in sys.stdin:
    line = line.strip()
    log.write(f"{os.getpid()}\t{line}\n"); log.flush()
    if line == "uci":
        print("id name StubFish 1")
        print("id author test")
        for opt in ("Threads type spin default 1 min 1 max 1", "Hash type spin default 16 min 1 max 64",
                    "SyzygyPath type string default <empty>", "Skill Level type spin default 20 min 0 max 20",
                    "UCI_LimitStrength type check default false", "Backend type combo default cpu var cpu var cuda"):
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

    def run(*extra: str, label: str = "L", procs: int = 1, cmd: str | None = None) -> dict[str, Any]:
        lc0_cmd = cmd or f"{shlex.quote(sys.executable)} {shlex.quote(str(stub))} {shlex.quote(str(engine_log))}"
        argv = ["--checkpoint", str(ckpt), "--checkpoint-sha256", sha(ckpt), "--openings", str(openings),
                "--openings-sha256", sha(openings), "--pair-offset", "0", "--pairs", "1", "--seed", "1",
                "--device", "cpu", "--max-plies", "4", "--lc0-procs", str(procs), "--syzygy", "unused",
                "--lc0-cmd", lc0_cmd, "--out-dir", str(tmp_path / "out"), "--label", label, *extra]
        rc = match.main(argv)
        assert rc == 0
        out = tmp_path / "out"
        raw = engine_log.read_text(encoding="utf-8").splitlines()
        streams: dict[str, list[str]] = {}
        for ln in raw:
            pid, _, cmd_line = ln.partition("\t")
            streams.setdefault(pid, []).append(cmd_line)
        return {
            "settings": json.loads((out / f"settings_{label}.json").read_text(encoding="utf-8")),
            "games": [json.loads(x) for x in (out / f"games_{label}.jsonl").read_text(encoding="utf-8").splitlines()],
            "pgn": (out / f"{label}.pgn").read_text(encoding="utf-8"),
            "sent": [ln.partition("\t")[2] for ln in raw],
            "streams": streams,
        }

    yield run, calls, gates, stub, engine_log
    for s, h in saved.items():
        signal.signal(s, h)


SF_OPTS = ("--engine-option", "Threads=1", "--engine-option", "Hash=16", "--engine-option", "SyzygyPath=/tb/a:/tb/b")
SPEC = "c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold"


def test_gumbel_overrides_and_engine_options_reach_their_consumers(harness) -> None:
    run, calls, gates, *_ = harness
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

    run, calls, *_ = harness
    got = run(*SF_OPTS)
    base = overrides_with_volatility(resolve_search_shape("training"), {})
    assert calls
    assert all(kw["gumbel_overrides"] == base for kw in calls)
    assert got["settings"]["ours"]["gumbel_spec"] is None
    assert '[Black "BT4_n1"]' in got["pgn"]


def test_an_option_the_engine_does_not_advertise_is_refused(harness) -> None:
    run, calls, *_ = harness
    with pytest.raises(RuntimeError, match=r"does not advertise option\(s\) \['NNCacheSize'\]"):
        run("--engine-option", "Hash=16", "--engine-option", "NNCacheSize=0")
    assert not calls


def test_lc0_backend_is_refused_when_engine_options_replace_the_defaults(harness) -> None:
    run, _, gates, *_ = harness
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


def test_engine_command_stream_order_and_a_cold_search_every_move(harness) -> None:
    """Per engine process: uci, then each setoption exactly once, then the first isready; every search is
    ucinewgame + isready + position + `go nodes N` (the record's "a cold search per move")."""
    run, *_ = harness
    got = run(*SF_OPTS, "--lc0-nodes", "4096", procs=2)
    assert len(got["streams"]) == 2
    for stream in got["streams"].values():
        sets = [i for i, c in enumerate(stream) if c.startswith("setoption ")]
        assert stream[0] == "uci"
        assert [stream[i] for i in sets] == ["setoption name Threads value 1", "setoption name Hash value 16",
                                             "setoption name SyzygyPath value /tb/a:/tb/b"]
        first_ready = stream.index("isready")
        assert max(sets) < first_ready
        gos = [i for i, c in enumerate(stream) if c.startswith("go")]
        assert gos
        for k, i in enumerate(gos):
            assert stream[i] == "go nodes 4096"
            prev = gos[k - 1] if k else first_ready
            window = stream[prev + 1:i]
            assert window[:2] == ["ucinewgame", "isready"]
            assert window[-1].startswith("position ")


def test_a_duplicate_option_name_is_refused_case_insensitively() -> None:
    base = ["--checkpoint", "x", "--checkpoint-sha256", "0", "--openings", "x", "--openings-sha256", "0",
            "--pair-offset", "0", "--pairs", "1", "--seed", "1", "--device", "cpu", "--lc0-cmd", "e",
            "--syzygy", "s", "--out-dir", "o", "--label", "L"]
    for second in ("Backend=cuda-auto", "backend=cuda"):
        args = match.parse_args([*base, "--engine-option", "Backend=eigen", "--engine-option", second])
        with pytest.raises(SystemExit, match="more than once"):
            match.opponent_options(args)


@pytest.mark.parametrize("key", ["simulations=256", "temperature=1.0", "add_noise=1", "gumbel_scale=0.5",
                                 "policy_encoding=lc0_1858"])
def test_gumbel_may_not_set_what_the_match_or_checkpoint_owns(harness, key: str) -> None:
    run, calls, *_ = harness
    with pytest.raises(SystemExit, match="may not set"):
        run(*SF_OPTS, "--gumbel", f"c_scale=1.0,{key}")
    assert not calls


def test_a_bare_engine_name_is_found_on_path_and_its_binary_recorded(
    harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _, _, stub, engine_log = harness
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "stubfish"
    exe.write_text(f"#!{sys.executable}\n" + stub.read_text(encoding="utf-8"), encoding="utf-8")
    exe.chmod(0o755)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)                       # no 'stubfish' here: only PATH can find it
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    got = run(*SF_OPTS, cmd=f"stubfish {shlex.quote(str(engine_log))}")
    assert got["settings"]["lc0"]["binary"] == str(exe.resolve())
    assert got["settings"]["lc0"]["binary_sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest()


@pytest.mark.parametrize(("opt", "why"), [
    ("Hash=1000", "outside the advertised"), ("Skill Level=-1", "outside the advertised"),
    ("Hash=big", "not an integer"), ("UCI_LimitStrength=yes", "true or false"), ("Backend=eigen", "advertised values"),
    ("UCI_LimitStrength=TRUE", "spelled exactly"), ("Backend=CUDA", "advertised values"),
])
def test_an_option_value_the_engine_would_clamp_or_ignore_is_refused(harness, opt: str, why: str) -> None:
    run, calls, *_ = harness
    with pytest.raises(RuntimeError, match=why):
        run("--engine-option", "Threads=1", "--engine-option", opt)
    assert not calls


PIPE = ("--scheduler", "pipeline", "--coalesce-ms", "0")


def test_pipeline_matches_deterministic_control(harness, tmp_path: Path) -> None:
    run, calls, gates, *_ = harness
    # Uneven book lengths, a black-to-move opening, and a pre-existing mate.
    book = tmp_path / "eval.jsonl"
    book.write_text("".join(json.dumps({"id": str(i), "line": f"{chess.STARTING_FEN} | {line}"}) + "\n"
                            for i, line in enumerate(("", "e2e4", "e2e4 e7e5", "f2f3 e7e5 g2g4 d8h4"))),
                    encoding="utf-8")
    common = (*SF_OPTS, "--gumbel", SPEC, "--pairs", "3", "--pair-offset", "1", "--sims", "256",
              "--lc0-nodes", "7", "--max-plies", "5")
    control = run(*common, label="control", procs=2)
    assert all("per_game_rng" not in kw for kw in calls)
    calls.clear()
    test = run(*common, *PIPE, "--eval-max-batch", "1", label="candidate", procs=2)
    assert gates == ["cuda", "cuda"]  # generic UCI devices retain the stricter gate
    assert len(calls) == 10
    assert all(kw["mcts_simulations"] == 256 and kw["temperature"] == 0.1 and
               len(kw["per_game_rng"]) == 1 for kw in calls)
    assert test["settings"]["ours"]["rng"] == "default_rng([seed, absolute_pair_id, half])"
    assert test["settings"]["lc0"]["go"] == "go nodes 7"

    def normalized(data):
        return sorted(({k: v for k, v in row.items() if k not in ("label", "t")} for row in data["games"]),
                      key=lambda row: (row["pair_id"], row["half"]))

    assert normalized(test) == normalized(control)
    assert test["pgn"].replace("candidate", "control") == control["pgn"]
    summary = json.loads((tmp_path / "out" / "summary_candidate.json").read_text())
    assert summary["terminations"] == {"rules": 2, "max_plies": 4}
    assert summary["pipeline"]["root_batch_histogram"] == {"1": 10}
    assert summary["pipeline"]["plies"] == 20
    assert summary["pipeline"]["opponent_worker_s"] >= summary["pipeline"]["opponent_any_busy_s"] > 0
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run(*common, *PIPE, label="candidate")


def test_pipeline_does_not_wait_for_slowest_game(harness, monkeypatch: pytest.MonkeyPatch) -> None:
    run, *_ = harness
    from chess_anti_engine.selfplay import match as play

    progress = threading.Event()
    original = match.Lc0.search
    pick = play.pick_moves_for_boards
    draws = []

    def blocked(engine, position, nodes):
        # Stall the half where the opponent starts. Its partner should reach
        # our second turn even though this game has not played a single move.
        if position.endswith("moves e2e4 e7e5"):
            assert progress.wait(timeout=5), "a global barrier would stall here"
        return original(engine, position, nodes)

    def observe(model, boards, **kwargs):
        for board, stream in zip(boards, kwargs["per_game_rng"], strict=True):
            if len(board.move_stack) in (2, 4):
                draws.append(stream.random())
            if len(board.move_stack) == 4:
                progress.set()
        return pick(model, boards, **kwargs)

    monkeypatch.setattr(match.Lc0, "search", blocked)
    monkeypatch.setattr(play, "pick_moves_for_boards", observe)
    data = run(*SF_OPTS, *PIPE, procs=2)
    assert len(data["games"]) == 2
    assert draws == list(np.random.default_rng([1, 0, 0]).random(2))


def test_pipeline_failure_does_not_publish_summary(harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run, *_ = harness
    original = match.Lc0.search

    def bad(engine, position, nodes):
        if position != "position startpos":
            return "e2e4", None  # e2 is already empty after the opening
        return original(engine, position, nodes)

    monkeypatch.setattr(match.Lc0, "search", bad)
    with pytest.raises(RuntimeError, match="illegal opponent move"):
        run(*SF_OPTS, *PIPE)
    assert not (tmp_path / "out" / "summary_L.json").exists()
    assert all(child.poll() is not None for child in match._CHILDREN)


def test_pipeline_replays_across_batch_width_and_thread_count(harness, monkeypatch: pytest.MonkeyPatch,
                                                               tmp_path: Path) -> None:
    from chess_anti_engine.moves.encode import move_to_index
    from chess_anti_engine.selfplay import match as play

    run, *_ = harness
    book = tmp_path / "eval.jsonl"
    book.write_text("".join(json.dumps({"id": str(i), "line": f"{chess.STARTING_FEN} | "}) + "\n"
                            for i in range(4)), encoding="utf-8")

    def sampled(_model, boards, **kwargs):
        choices = []
        for board, stream in zip(boards, kwargs["per_game_rng"], strict=True):
            moves = list(board.legal_moves)
            choices.append(move_to_index(moves[stream.integers(len(moves))], board))
        return choices

    monkeypatch.setattr(play, "pick_moves_for_boards", sampled)
    common = (*SF_OPTS, "--scheduler", "pipeline", "--max-plies", "9")
    wide = run(*common, "--pairs", "4", procs=3, label="wide")
    narrow = run(*common, "--pairs", "2", "--pair-offset", "2", "--eval-max-batch", "1", label="narrow")

    def recorded(rows):
        return {(r["pair_id"], r["half"]): r["moves"] for r in rows if r["pair_id"] >= 2}

    assert len(recorded(wide["games"])) == 4
    assert recorded(wide["games"]) == recorded(narrow["games"])


def test_pipeline_syzygy_takes_precedence_over_ply_limit(harness, monkeypatch: pytest.MonkeyPatch) -> None:
    import chess_anti_engine.tablebase as tb

    run, calls, *_ = harness
    monkeypatch.setattr(tb, "rule50_match_result", lambda *_args, **_kwargs: "1-0")
    result = run(*SF_OPTS, *PIPE, "--max-plies", "0")
    assert [row["termination"] for row in result["games"]] == ["syzygy", "syzygy"]
    assert [row["our_score"] for row in result["games"]] == [1.0, 0.0]
    assert not calls
