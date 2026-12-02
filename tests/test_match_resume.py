"""Crash-resilient per-game persistence + --resume for the two match drivers.

The failure these exist for (2026-08-21): a 128-game compiled arena died of
CUDA OOM at ply 20 with ZERO games persisted, and the relaunch lost its first
minutes the same way. Hours of GPU time, nothing scoreable, because the only
durable artifact was written after the last game.

The load-bearing property is not "a file appears". It is that a run which
crashed and was resumed produces THE SAME NUMBER as one that never crashed —
same pentanomial, same Elo, same CI — and that a resume onto different settings
is refused instead of silently averaging two populations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import chess.pgn
import pytest

from chess_anti_engine.utils.game_log import (
    GameLogWriter,
    fingerprint_differences,
    latest_rows_by_key,
    read_game_log,
    settings_fingerprint,
    take_over_header_only_log,
)
from tests.script_loading import load_script_module

# Four openings = four pairs = eight games. The per-pair candidate scores are
# chosen so that BOTH plausible ways of botching the half-pair filter change
# the answer: pair 2 is (1.0, 0.0), so counting its orphan half twice gives 2.0
# and imputing the missing half as a draw gives 1.5, against a true 1.0.
_OPENING_FENS = (
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/5N2/8/8/PPPPPPPP/RNBQKB1R b KQkq - 1 1",
)
_PAIR_PLAN: dict[int, tuple[float, float]] = {
    0: (1.0, 1.0),   # WW
    1: (0.5, 0.0),   # LD_DL
    2: (1.0, 0.0),   # DD_WL  <- the pair the simulated crash cuts in half
    3: (0.0, 0.0),   # LL
}
_EXPECTED_PENTANOMIAL = {"WW": 1, "WD_DW": 0, "DD_WL": 1, "LD_DL": 1, "LL": 1}


class _SimulatedCrash(RuntimeError):
    """Stands in for the CUDA OOM that started all this."""


def _result_for(score: float, *, a_is_white: bool) -> str:
    """PGN result string (White POV) giving the candidate ``score``."""
    if score == 0.5:
        return "1/2-1/2"
    return "1-0" if ((score == 1.0) == a_is_white) else "0-1"


def _openings_file(tmp_path: Path, n: int = 4) -> Path:
    path = tmp_path / "openings.fen"
    path.write_text("\n".join(_OPENING_FENS[:n]) + "\n")
    return path


# ---------------------------------------------------------------------------
# game_log module
# ---------------------------------------------------------------------------

def test_fingerprint_is_order_independent_and_value_sensitive() -> None:
    a = settings_fingerprint({"seed": 42, "sims": 64})
    b = settings_fingerprint({"sims": 64, "seed": 42})
    c = settings_fingerprint({"seed": 42, "sims": 65})
    assert a == b, "key order must not change the fingerprint"
    assert a != c


def test_fingerprint_refuses_a_value_json_cannot_serialize() -> None:
    # With ``default=str`` this would hash a repr carrying a memory address, so
    # the same invocation would fingerprint differently every run and --resume
    # would refuse a log it wrote itself. Fail loudly instead.
    with pytest.raises(TypeError):
        settings_fingerprint({"board": chess.Board()})


def test_read_game_log_tolerates_a_truncated_tail_but_not_a_middle_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.games.jsonl"
    with GameLogWriter(path, driver="t", settings={"k": 1}) as log:
        log.write_game({"game_index": 0})
        log.write_game({"game_index": 1})
    # A crash mid-write leaves exactly this: a half-written FINAL line.
    with path.open("a") as fh:
        fh.write('{"kind": "game", "game_ind')
    parsed = read_game_log(path)
    assert [row["game_index"] for row in parsed.games] == [0, 1]
    assert parsed.truncated_tail is True

    corrupt = tmp_path / "b.games.jsonl"
    corrupt.write_text(
        json.dumps({"kind": "header", "settings": {}, "fingerprint": "x"}) + "\n"
        + "{not json}\n"
        + json.dumps({"kind": "game", "game_index": 0}) + "\n"
    )
    with pytest.raises(ValueError, match="corrupt"):
        read_game_log(corrupt)


def test_writer_flushes_every_game_before_the_next_one(tmp_path: Path) -> None:
    """The whole point: a game is on disk before the next one starts."""
    path = tmp_path / "flush.games.jsonl"
    log = GameLogWriter(path, driver="t", settings={"k": 1})
    log.write_game({"game_index": 0})
    # Read with a SEPARATE handle while the writer is still open, exactly as a
    # post-mortem would after the process was killed.
    assert len(read_game_log(path).games) == 1
    log.write_game({"game_index": 1})
    assert len(read_game_log(path).games) == 2
    log.close()


def test_latest_rows_by_key_keeps_the_last_write() -> None:
    rows = [
        {"game_index": 0, "result": "1-0"},
        {"game_index": 1, "result": "0-1"},
        {"game_index": 1, "result": "1/2-1/2"},  # replayed after a crash
    ]
    out = latest_rows_by_key(rows, key=lambda r: int(r["game_index"]))
    assert out[1]["result"] == "1/2-1/2"


def test_fingerprint_differences_names_added_and_removed_keys() -> None:
    diffs = fingerprint_differences({"seed": 1, "gone": 2}, {"seed": 2, "new": 3})
    joined = "\n".join(diffs)
    assert "seed" in joined, joined
    assert "gone" in joined, "a key the log HAS and this run lacks must be named"
    assert "new" in joined, "a key this run HAS and the log lacks must be named"



def test_no_header_is_refused_rather_than_guessed(tmp_path: Path) -> None:
    path = tmp_path / "headerless.jsonl"
    path.write_text(json.dumps({"kind": "game", "game_index": 0}) + "\n")
    with pytest.raises(ValueError, match="no header row"):
        read_game_log(path)


# ---------------------------------------------------------------------------
# scripts/arena_standard.py
# ---------------------------------------------------------------------------

def _fake_matched_time(
    *, crash_after: int | None = None, on_crash: Any = None,
):
    """Stand-in for the UCI play loop: deterministic, and emits per game.

    Deliberately NOT a stub that only returns pair scores: the property under
    test is that each FINISHED game reaches the sink (and therefore the disk)
    while the loop is still running, so the fake emits and only then keeps
    playing — and, when asked, dies mid-pair like the real OOM did.
    """
    # Counted across CALLS, not within one: the chunked arena loop calls the
    # play function once per chunk, so a per-call counter would never reach a
    # crash threshold that spans chunks.
    emitted = 0

    def _play(
        _cand: str, _ref: str, openings: list[chess.Board], *,
        pgn_sink: Any = None, pair_ids: list[int] | None = None, **_kw: Any,
    ) -> list[float]:
        nonlocal emitted
        ids = list(range(len(openings))) if pair_ids is None else list(pair_ids)
        pair_scores: list[float] = []
        for k, opening in enumerate(openings):
            scores: list[float] = []
            for half, a_is_white in ((0, True), (1, False)):
                score = _PAIR_PLAN[ids[k]][half]
                if pgn_sink is not None:
                    pgn_sink(
                        pair_id=ids[k], half=half, a_is_white=a_is_white,
                        start_fen=opening.fen(), moves=(),
                        result=_result_for(score, a_is_white=a_is_white),
                        termination="rules", plies=10 + ids[k],
                        duration_s=0.5, chunk=None, loop="matched_time",
                    )
                emitted += 1
                scores.append(score)
                if crash_after is not None and emitted >= crash_after:
                    if on_crash is not None:
                        # Snapshot the log from INSIDE the doomed process: after
                        # the exception unwinds, garbage collection closes the
                        # writer and flushes it, which would hide a missing
                        # per-game flush from every in-process assertion.
                        on_crash()
                    raise _SimulatedCrash("simulated CUDA OOM")
            pair_scores.append(scores[0] + scores[1])
        return pair_scores
    return _play


def _run_arena(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    log_path: Path,
    crash_after: int | None = None,
    on_crash: Any = None,
    resume: bool = False,
    seed: int = 7,
    n_openings: int = 4,
    candidate: str = "cand.pt",
    reference: str = "ref.pt",
    pgn_out: Path | None = None,
    openings_file: Path | None = None,
    stub_play: bool = True,
) -> dict:
    import scripts.arena_standard as arena

    if stub_play:
        monkeypatch.setattr(
            arena, "play_paired_games_matched_time",
            _fake_matched_time(crash_after=crash_after, on_crash=on_crash),
        )
    fen_file = (
        openings_file if openings_file is not None
        else _openings_file(tmp_path, n_openings)
    )
    return arena.run_arena(
        candidate=candidate, reference=reference,
        games=2 * n_openings,
        openings_path=None, openings_fen=fen_file,
        opening_plies=16, mode="matched_time",
        sims_candidate=32, sims_reference=32,
        ms_per_move=100, max_plies=300, temperature=0.1,
        gumbel_add_noise=True, device="cpu", seed=seed, out_path=None,
        game_log_path=log_path, resume=resume, pgn_out=pgn_out,
    )


def _knight_cycle(first: str) -> chess.Board:
    board = chess.Board()
    ucis = (("g1f3", "g8f6", "f3g1", "f6g8") if first == "g"
            else ("b1c3", "b8c6", "c3b1", "c6b8"))
    for uci in ucis:
        board.push_uci(uci)
    return board


def test_resume_rejects_same_fen_different_opening_stack(tmp_path: Path) -> None:
    import scripts.arena_standard as arena

    scheduled = _knight_cycle("g")
    other = _knight_cycle("b")
    assert scheduled.fen() == other.fen()
    path = tmp_path / "transposition.games.jsonl"
    settings = {"seed": 7}
    with GameLogWriter(path, driver="arena_standard", settings=settings) as log:
        log.write_game({
            "pair_id": 0, "half": 0, "a_is_white": True,
            "opening_fen": scheduled.fen(), "start_fen": scheduled.fen(),
            "opening_root_fen": other.root().fen(),
            "opening_uci": [move.uci() for move in other.move_stack],
            "result": "1/2-1/2",
        })
    with pytest.raises(SystemExit, match="opening root/stack differs"):
        arena.load_arena_resume(path, settings=settings, openings=[scheduled])


@pytest.mark.parametrize("present", ["opening_root_fen", "opening_uci"])
def test_resume_refuses_partial_opening_history(tmp_path: Path, present: str) -> None:
    import scripts.arena_standard as arena

    opening = _knight_cycle("g")
    path = tmp_path / f"partial-{present}.games.jsonl"
    settings = {"seed": 7}
    row: dict[str, Any] = {
        "pair_id": 0, "half": 0, "a_is_white": True,
        "opening_fen": opening.fen(), "start_fen": opening.fen(),
        "result": "1/2-1/2",
    }
    row[present] = (opening.root().fen() if present == "opening_root_fen"
                    else [move.uci() for move in opening.move_stack])
    with GameLogWriter(path, driver="arena_standard", settings=settings) as log:
        log.write_game(row)
    with pytest.raises(SystemExit, match="incomplete opening history"):
        arena.load_arena_resume(path, settings=settings, openings=[opening])


@pytest.mark.parametrize("fields", ["both", "root", "stack"])
def test_matched_time_resume_and_readback_refuse_claimed_history(
    tmp_path: Path, fields: str,
) -> None:
    import scripts.arena_standard as arena

    opening = _knight_cycle("g")
    settings = {"seed": 7, "mode": "matched_time"}
    path = tmp_path / f"matched-time-{fields}.games.jsonl"
    history = {
        "opening_root_fen": opening.root().fen(),
        "opening_uci": [move.uci() for move in opening.move_stack],
    }
    if fields == "root":
        history.pop("opening_uci")
    elif fields == "stack":
        history.pop("opening_root_fen")
    with GameLogWriter(path, driver="arena_standard", settings=settings) as log:
        for half in (0, 1):
            log.write_game({
                "pair_id": 0, "half": half, "a_is_white": half == 0,
                "opening_fen": opening.fen(), "start_fen": opening.fen(),
                "result": "1/2-1/2", "loop": "matched_sims",
                **history,
            })
    with pytest.raises(SystemExit, match="claims opening history in matched_time"):
        arena.load_arena_resume(path, settings=settings, openings=[opening])
    agrees, reason = arena.verify_game_log_on_disk(
        path, settings=settings, openings=[opening],
        expected_pair_scores=[1.0], expected_pair_ids=[0],
    )
    assert agrees is False
    assert "claims opening history in matched_time" in reason


def test_real_matched_time_loop_leaves_unpreserved_history_unclaimed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import scripts.arena_standard as arena
    import scripts.match_vs_uci as uci_mod

    opening = _knight_cycle("g")
    monkeypatch.setattr(arena, "load_fen_openings", lambda *_a, **_kw: [opening.copy()])
    monkeypatch.setattr(
        uci_mod, "_open_engine",
        lambda *_a, **_kw: SimpleNamespace(quit=lambda: None),
    )

    def fake_game(*_a: Any, start_board: chess.Board, **_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            start_board=start_board.copy(stack=False), moves=(),
            result="1/2-1/2", termination="max_plies", plies=0,
        )

    monkeypatch.setattr(uci_mod, "play_one_game", fake_game)
    log_path = tmp_path / "history.games.jsonl"
    pgn_path = tmp_path / "history.pgn"
    _run_arena(
        monkeypatch, tmp_path, log_path=log_path, n_openings=1,
        pgn_out=pgn_path, stub_play=False,
    )
    rows = read_game_log(log_path).games
    assert len(rows) == 2
    for row in rows:
        assert row["start_fen"] == opening.fen()
        assert "opening_root_fen" not in row
        assert "opening_uci" not in row
        assert "played_uci_sha256" not in row
    with pgn_path.open() as stream:
        games = [chess.pgn.read_game(stream) for _ in range(2)]
        assert chess.pgn.read_game(stream) is None
    for game in games:
        assert game is not None
        assert "OpeningRootFEN" not in game.headers
        assert "OpeningUCI" not in game.headers
        assert "PlayedUCISHA256" not in game.headers
        assert game.board().fen() == opening.fen()


def test_matched_sims_binds_played_moves_in_log_and_pgn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The persisted digest covers played moves, excluding the opening stack."""
    import scripts.arena_standard as arena

    side = arena.SideSearch(shape="test", source="test", gumbel={},
                            vloss_weight=0, target_batch=0)
    monkeypatch.setattr(
        "chess_anti_engine.uci.model_loader.load_model_from_checkpoint",
        lambda *_a, **_kw: object(),
    )
    opening = chess.Board()
    for uci in ("f2f3", "e7e5"):
        opening.push_uci(uci)
    monkeypatch.setattr(arena, "load_fen_openings", lambda *_a, **_kw: [opening.copy()])
    played = tuple(chess.Move.from_uci(uci) for uci in ("g2g4", "d8h4"))

    def play(_candidate: object, _reference: object,
             openings: list[chess.Board], *, pgn_sink: Any,
             pair_ids: list[int], **_kw: Any) -> list[float]:
        assert len(openings) == 1
        assert pair_ids == [0]
        for half in (0, 1):
            pgn_sink(
                pair_id=0, half=half, a_is_white=(half == 0),
                start_fen=opening.fen(), opening_root_fen=opening.root().fen(),
                opening_uci=[move.uci() for move in opening.move_stack],
                moves=played, result="0-1", termination="rules", plies=2,
                duration_s=0.01, chunk=None, loop="rolling",
            )
        return [1.0]

    monkeypatch.setattr(arena, "play_paired_games_matched_sims_rolling", play)
    log_path = tmp_path / "digest.games.jsonl"
    pgn_path = tmp_path / "digest.pgn"
    arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=2,
        openings_path=None, openings_fen=_openings_file(tmp_path, 1),
        opening_plies=16, mode="matched_sims",
        sims_candidate=8, sims_reference=8, ms_per_move=0, max_plies=40,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=None, game_log_path=log_path, pgn_out=pgn_path,
        compile_models=False, rolling=True, max_concurrent_games=2,
        search_candidate=side, search_reference=side,
    )
    expected = hashlib.sha256(
        b"arena-played-uci-v1\0" + b'["g2g4","d8h4"]'
    ).hexdigest()
    rows = read_game_log(log_path).games
    with pgn_path.open() as stream:
        games = [chess.pgn.read_game(stream) for _ in range(2)]
        assert chess.pgn.read_game(stream) is None
    assert len(rows) == len(games) == 2
    for row, game in zip(rows, games):
        assert game is not None
        assert row["opening_uci"] == ["f2f3", "e7e5"]
        assert row["played_uci_sha256"] == expected
        assert game.headers["PlayedUCISHA256"] == expected
        parsed = [move.uci() for move in game.mainline_moves()]
        assert parsed == ["g2g4", "d8h4"]
        assert hashlib.sha256(
            b"arena-played-uci-v1\0"
            + json.dumps(parsed, separators=(",", ":")).encode("ascii")
        ).hexdigest() == expected


@pytest.mark.parametrize("loop_label", ["matched_time", "matched_sims", "rolling", None])
def test_matched_time_sink_refuses_an_invented_opening_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loop_label: str | None,
) -> None:
    import scripts.arena_standard as arena

    def emit_false_history(
        _candidate: str, _reference: str, openings: list[chess.Board], *,
        pgn_sink: Any, pair_ids: list[int], **_kwargs: Any,
    ) -> list[float]:
        opening = openings[0]
        loop_kw = {} if loop_label is None else {"loop": loop_label}
        pgn_sink(
            pair_id=pair_ids[0], half=0, a_is_white=True,
            start_fen=opening.fen(),
            opening_root_fen=opening.root().fen(),
            opening_uci=[move.uci() for move in opening.move_stack],
            moves=(), result="1/2-1/2", termination="rules",
            plies=0, duration_s=0.0, chunk=None, **loop_kw,
        )
        return [1.0]

    monkeypatch.setattr(arena, "play_paired_games_matched_time", emit_false_history)
    with pytest.raises(ValueError, match="opening stack was not preserved"):
        _run_arena(
            monkeypatch, tmp_path, log_path=tmp_path / "false-history.games.jsonl",
            n_openings=1, stub_play=False,
        )


def test_every_finished_game_is_on_disk_when_the_run_dies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The motivating failure, inverted: a crash must leave the finished games."""
    log_path = tmp_path / "crash.games.jsonl"
    at_crash: list[int] = []
    with pytest.raises(_SimulatedCrash):
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, crash_after=5,
            on_crash=lambda: at_crash.append(len(read_game_log(log_path).games)),
        )
    assert at_crash == [5], (
        "the finished games must already be readable from another handle "
        "WHILE the doomed process is still running — a buffered write that "
        f"only lands on close is exactly the 128-game loss; saw {at_crash}"
    )

    parsed = read_game_log(log_path)
    assert len(parsed.games) == 5, (
        "the five games that finished before the crash must be on disk; the "
        f"log holds {len(parsed.games)}"
    )
    row = parsed.games[0]
    # Everything a later reader (or a resume) needs about ONE game.
    for key in (
        "pair_id", "half", "opening_index", "opening_fen", "a_is_white",
        "result", "score_candidate", "plies", "termination", "seed", "chunk",
        "loop",
    ):
        assert key in row, f"game row is missing {key!r}"
    assert row["seed"] == 7
    assert row["opening_fen"] == _OPENING_FENS[0]
    assert row["loop"] == "matched_time"


def test_resumed_arena_equals_an_uninterrupted_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """THE test: crash mid-pair, resume, get the uninterrupted answer.

    The interrupted run dies after five games, i.e. two complete pairs plus one
    ORPHAN half. The resume must keep the two pairs, discard and replay the
    orphan, play the untouched pair, and score all four as one pentanomial.
    """
    clean = _run_arena(
        monkeypatch, tmp_path, log_path=tmp_path / "clean.games.jsonl",
    )
    assert clean["pentanomial"] == _EXPECTED_PENTANOMIAL, "fixture drifted"

    log_path = tmp_path / "resumed.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena(monkeypatch, tmp_path, log_path=log_path, crash_after=5)
    resumed = _run_arena(monkeypatch, tmp_path, log_path=log_path, resume=True)

    assert resumed["pentanomial"] == clean["pentanomial"]
    assert resumed["pairs"] == clean["pairs"] == 4
    assert resumed["games"] == clean["games"] == 8
    assert resumed["elo"] == clean["elo"]
    assert resumed["elo_ci95"] == clean["elo_ci95"]
    assert resumed["score"] == clean["score"]
    assert resumed["truncated"] is False
    # Provenance: the row must SAY it is a splice of two processes.
    assert resumed["resumed_pairs"] == 2
    assert resumed["resumed_orphan_pairs"] == 1
    assert clean["resumed_pairs"] == 0
    assert resumed["game_log_agrees"] is True

    # 5 crashed rows + 4 replayed/new rows, collapsing to the 8 real games.
    parsed = read_game_log(log_path)
    assert len(parsed.games) == 9
    unique = latest_rows_by_key(
        parsed.games, key=lambda r: (int(r["pair_id"]), int(r["half"])),
    )
    assert len(unique) == 8


def test_resume_with_nothing_left_to_play_scores_the_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A complete log + --resume must not replay a single game."""
    log_path = tmp_path / "done.games.jsonl"
    clean = _run_arena(monkeypatch, tmp_path, log_path=log_path)

    def _must_not_run(*_a: object, **_kw: object) -> list[float]:
        raise AssertionError("a fully-resumed run played a game")

    import scripts.arena_standard as arena
    monkeypatch.setattr(arena, "play_paired_games_matched_time", _must_not_run)
    again = arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=8,
        openings_path=None, openings_fen=_openings_file(tmp_path),
        opening_plies=16, mode="matched_time",
        sims_candidate=32, sims_reference=32, ms_per_move=100, max_plies=300,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=None, game_log_path=log_path, resume=True,
    )
    assert again["pentanomial"] == clean["pentanomial"]
    assert again["resumed_pairs"] == 4


def test_existing_game_log_without_resume_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    log_path = tmp_path / "twice.games.jsonl"
    _run_arena(monkeypatch, tmp_path, log_path=log_path)
    with pytest.raises(SystemExit) as exc:
        _run_arena(monkeypatch, tmp_path, log_path=log_path)
    message = str(exc.value)
    # The refusal must name BOTH ways out, or the next person deletes the file
    # to get past it.
    assert "--resume" in message, message
    assert "--games-out" in message, message


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"seed": 8}, "seed"),
        ({"candidate": "a_different_net.pt"}, "candidate"),
        ({"n_openings": 3}, "games"),
    ],
)
def test_resume_refuses_when_a_recorded_setting_moved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    kwargs: dict[str, Any], expected: str,
) -> None:
    """A resume onto different settings would average two populations."""
    log_path = tmp_path / "mismatch.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena(monkeypatch, tmp_path, log_path=log_path, crash_after=3)
    with pytest.raises(SystemExit) as exc:
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, resume=True, **kwargs,
        )
    assert expected in str(exc.value)


def test_resume_refuses_when_the_schedule_does_not_reproduce(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The run-time proof that resume rests on a reproducible schedule.

    Same settings fingerprint (the openings PATH is unchanged), but the file
    behind it now holds different positions. Nothing about the fingerprint can
    see that. A log that records provenance is refused earlier, on the openings
    sha256 (``test_arena_provenance.py::
    test_a_resume_onto_rewritten_openings_is_refused_by_their_sha256``); this
    test strips the header's provenance, as in a log written before it existed,
    so the per-pair ``opening_fen`` check -- the only guard such a log has -- is
    still exercised.
    """
    log_path = tmp_path / "swapped.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena(monkeypatch, tmp_path, log_path=log_path, crash_after=3)
    lines = log_path.read_text().splitlines()
    header = json.loads(lines[0])
    header.pop("info", None)
    log_path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    swapped = list(_OPENING_FENS[:4])
    swapped[0], swapped[1] = swapped[1], swapped[0]
    # Same PATH (so the fingerprint is unchanged), different contents. The
    # cache_clear stands in for the fresh PROCESS a real resume runs in —
    # `_load_fen_list` is lru_cached per path, so without it this test would
    # re-read its own first load and the guard would never be reached.
    from chess_anti_engine.selfplay.opening import _load_fen_list

    (tmp_path / "openings.fen").write_text("\n".join(swapped) + "\n")
    _load_fen_list.cache_clear()
    with pytest.raises(SystemExit, match="NOT reproducible"):
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, resume=True,
            openings_file=tmp_path / "openings.fen",
        )


def test_arena_opening_schedule_is_a_pure_function_of_seed_and_book(
    tmp_path: Path,
) -> None:
    """Both opening paths must regenerate identically for a fixed seed."""
    import numpy as np

    from scripts.arena_standard import load_fen_openings

    fen_file = _openings_file(tmp_path)
    first = [b.fen() for b in load_fen_openings(
        fen_file, n_pairs=3, rng=np.random.default_rng(11))]
    second = [b.fen() for b in load_fen_openings(
        fen_file, n_pairs=3, rng=np.random.default_rng(11))]
    other = [b.fen() for b in load_fen_openings(
        fen_file, n_pairs=3, rng=np.random.default_rng(12))]
    assert first == second, "same seed must give the same subsample"
    assert len(first) == 3
    # Not asserting first != other: a 3-of-4 subsample can legitimately repeat.
    assert sorted(other) == sorted(set(other))


def test_resumed_pgn_tags_the_replayed_pair(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The orphan game cannot be unwritten, so mark its replacements.

    The PGN is append-only and already holds the discarded half-game. A pooled
    fit that block-bootstraps on PairId would otherwise see a three-game pair
    with no way to tell which game is the stale one. Rule: for any PairId
    carrying ``ResumeReplay``, the games WITHOUT the tag are the orphans.
    """
    log_path = tmp_path / "pgn.games.jsonl"
    pgn = tmp_path / "match.pgn"
    with pytest.raises(_SimulatedCrash):
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, crash_after=5, pgn_out=pgn,
        )
    _run_arena(
        monkeypatch, tmp_path, log_path=log_path, resume=True, pgn_out=pgn,
    )
    text = pgn.read_text()
    assert text.count('[PairId "2"]') == 3, "the orphan half is still on file"
    assert text.count('[ResumeReplay "1"]') == 2, (
        "both replayed halves of the orphan pair must be tagged"
    )
    # The untouched pair is present and carries no replay tag.
    assert '[PairId "3"]' in text
    assert '[ResumeReplay "1"]' not in text.split('[PairId "3"]')[1]


# ---------------------------------------------------------------------------
# scripts/match_vs_uci.py
# ---------------------------------------------------------------------------

_MATCH_RESULTS = ("1-0", "1/2-1/2", "0-1", "1-0", "1/2-1/2", "0-1", "1-0", "1-0")
_SUMMARY_PREFIXES = (
    "  A wins", "  draws", "  A losses", "  A score", "  A as W/B",
    "  Score 95% CI", "  Elo",
)


def _load_match_module():
    return load_script_module("match_vs_uci.py", "match_vs_uci_resume_module")


class _FakeEngine:
    def quit(self) -> None:
        return None

    def close(self) -> None:
        return None


def _drive_match(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    argv: list[str],
    *,
    crash_after: int | None = None,
    score_by_index: dict[int, float] | None = None,
) -> list[int]:
    """Run ``main()`` against fake engines; return the game indices PLAYED."""
    played: list[int] = []

    def _fake_pairing(*, start_board: chess.Board, game: object, **_kw: Any):
        index = int(str(game)) - 1
        played.append(index)
        if crash_after is not None and len(played) > crash_after:
            raise _SimulatedCrash("simulated engine death")
        score = None if score_by_index is None else score_by_index.get(index)
        a_is_white = index % 2 == 0
        return module.GameRecord(
            result=(
                _MATCH_RESULTS[index]
                if score is None else _result_for(score, a_is_white=a_is_white)
            ),
            plies=20 + index,
            start_board=start_board.copy(stack=False),
            moves=(),
            move_records=(),
            termination="rules",
        )

    monkeypatch.setattr(
        module, "_open_warm_engine", lambda *_a, **_kw: _FakeEngine(),
    )
    monkeypatch.setattr(module, "_play_one_pairing", _fake_pairing)
    monkeypatch.setattr("sys.argv", ["match_vs_uci.py", *argv])
    module.main()
    return played


def _match_argv(tmp_path: Path, log_path: Path, *, extra: list[str]) -> list[str]:
    return [
        "--engine-a", "engine-a", "--engine-b", "engine-b",
        "--label-a", "A", "--label-b", "B",
        "--games", "8", "--nodes", "100",
        "--openings", str(_openings_file(tmp_path)),
        "--games-out", str(log_path),
        *extra,
    ]


def _summary(capsys: pytest.CaptureFixture[str]) -> list[str]:
    out = capsys.readouterr().out
    return [
        line for line in out.splitlines()
        if line.startswith(_SUMMARY_PREFIXES)
    ]


def test_resumed_match_equals_an_uninterrupted_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Same tabulation — W/D/L, score, colour balance, CI — across a crash."""
    module = _load_match_module()
    clean_log = tmp_path / "clean.games.jsonl"
    _drive_match(monkeypatch, module, _match_argv(tmp_path, clean_log, extra=[]))
    clean = _summary(capsys)
    assert clean, "the match printed no summary"

    log_path = tmp_path / "resumed.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _drive_match(
            monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]),
            crash_after=5,
        )
    capsys.readouterr()
    assert len(read_game_log(log_path).games) == 5, (
        "the games finished before the crash must be on disk"
    )
    _drive_match(
        monkeypatch, module,
        _match_argv(tmp_path, log_path, extra=["--resume"]),
    )
    assert _summary(capsys) == clean


def test_resumed_match_replays_only_the_unfinished_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    module = _load_match_module()
    log_path = tmp_path / "partial.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _drive_match(
            monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]),
            crash_after=5,
        )
    played = _drive_match(
        monkeypatch, module,
        _match_argv(tmp_path, log_path, extra=["--resume"]),
    )
    assert played == [5, 6, 7], (
        f"only the unfinished games may be replayed; played {played}"
    )
    rows = latest_rows_by_key(
        read_game_log(log_path).games, key=lambda r: int(r["game_index"]),
    )
    assert sorted(rows) == list(range(8))
    assert len(read_game_log(log_path).games) == 8


def test_match_pgn_and_move_log_survive_a_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A resume must APPEND to the PGN, not truncate away the crashed games."""
    module = _load_match_module()
    log_path = tmp_path / "pgn.games.jsonl"
    pgn = tmp_path / "out.pgn"
    with pytest.raises(_SimulatedCrash):
        _drive_match(
            monkeypatch, module,
            _match_argv(tmp_path, log_path, extra=["--pgn-out", str(pgn)]),
            crash_after=5,
        )
    assert pgn.read_text().count("[Event ") == 5
    _drive_match(
        monkeypatch, module,
        _match_argv(tmp_path, log_path, extra=["--pgn-out", str(pgn), "--resume"]),
    )
    assert pgn.read_text().count("[Event ") == 8


def test_match_existing_log_without_resume_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    module = _load_match_module()
    log_path = tmp_path / "twice.games.jsonl"
    _drive_match(monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]))
    with pytest.raises(SystemExit) as exc:
        _drive_match(monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]))
    assert "--resume" in str(exc.value)


def test_match_resume_refuses_when_the_opponent_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The refusal that matters most: same schedule, different opponent."""
    module = _load_match_module()
    log_path = tmp_path / "opponent.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _drive_match(
            monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]),
            crash_after=4,
        )
    argv = _match_argv(tmp_path, log_path, extra=["--resume"])
    argv[argv.index("--engine-b") + 1] = "a-different-engine"
    with pytest.raises(SystemExit) as exc:
        _drive_match(monkeypatch, module, argv)
    assert "engine_b" in str(exc.value)


def test_match_schedule_is_a_pure_function_of_the_game_index() -> None:
    """No RNG anywhere in this driver: index -> (colour, opening) and nothing else."""
    module = _load_match_module()
    openings = [chess.Board(fen) for fen in _OPENING_FENS]
    schedule = [module._game_schedule(i, openings) for i in range(8)]
    assert schedule == [
        (True, 0), (False, 0), (True, 1), (False, 1),
        (True, 2), (False, 2), (True, 3), (False, 3),
    ]


def test_match_score_ci_uses_color_swapped_pairs() -> None:
    module = _load_match_module()
    # Perfectly balanced mirrored pairs have no between-opening variance.
    assert module._score_ci([1.0, 0.0, 1.0, 0.0]) is None
    # A decisive win/loss pair gives the full pair-level uncertainty.
    lo, hi = module._score_ci([1.0, 1.0, 0.0, 0.0])
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(1.0)
    assert module._score_ci([1.0, 0.0]) is None  # variance needs two pairs
    with pytest.raises(ValueError, match="even number"):
        module._score_ci([1.0])


def test_resumed_match_ci_uses_global_game_index_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_match_module()
    log_path = tmp_path / "interleaved.games.jsonl"
    scores = {i: (1.0 if i % 2 == 0 else 0.0) for i in range(8)}
    _drive_match(
        monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]),
        score_by_index=scores,
    )

    # Keep only completed games 0 and 2 in the interrupted log. Resuming plays
    # indices 1, 3, 4, 5, 6 and 7, so the production main path must reconstruct
    # global game order rather than append new scores after reloaded scores.
    complete = read_game_log(log_path)
    rows = [r for r in complete.games if r["game_index"] in (0, 2)]
    log_path.unlink()
    with GameLogWriter(
        log_path, driver=complete.header["driver"], settings=complete.settings,
    ) as writer:
        for row in rows:
            writer.write_game(row)

    seen: list[list[float]] = []
    original = module._score_ci

    def capture(points: list[float], *, z: float = 1.96, clusters=None):
        seen.append(list(points))
        return original(points, z=z, clusters=clusters)

    monkeypatch.setattr(module, "_score_ci", capture)
    played = _drive_match(
        monkeypatch, module,
        _match_argv(tmp_path, log_path, extra=["--resume"]),
        score_by_index=scores,
    )
    assert played == [1, 3, 4, 5, 6, 7]
    assert seen == [[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]]
    assert (
        "Score 95% CI: unavailable (zero observed between-opening variance)"
        in capsys.readouterr().out
    )


def test_match_rejects_odd_game_count_before_starting_engines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    module = _load_match_module()
    opened: list[str] = []
    monkeypatch.setattr(module, "_open_warm_engine", lambda *a, **k: opened.append("open"))
    log_path = tmp_path / "odd.games.jsonl"
    argv = _match_argv(tmp_path, log_path, extra=[])
    argv[argv.index("--games") + 1] = "7"
    monkeypatch.setattr("sys.argv", ["match_vs_uci.py", *argv])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert opened == []


@pytest.mark.parametrize("rolling", [True, False])
def test_resume_reaches_the_matched_sims_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rolling: bool,
) -> None:
    """The path the OOM actually crashed: matched_sims, rolling and chunked.

    Every other arena test here drives matched_time, which is the cheap loop to
    stub — and a resume that reached only THAT loop would be a knob accepted and
    then ignored on the production path. This asserts the play function receives
    the REMAINING openings and their GLOBAL pair ids, and that both loops still
    produce the uninterrupted pentanomial.
    """
    import scripts.arena_standard as arena

    log_path = tmp_path / f"sims_{rolling}.games.jsonl"
    side = arena.resolve_search_shape("training")
    monkeypatch.setattr(
        "chess_anti_engine.uci.model_loader.load_model_from_checkpoint",
        lambda *_a, **_kw: object(),
    )
    seen: list[dict[str, Any]] = []

    def _install(crash_after: int | None) -> None:
        play = _fake_matched_time(crash_after=crash_after)

        def _spy(model_c: object, model_r: object, openings: list[chess.Board],
                 **kw: Any) -> list[float]:
            seen.append({
                "n_openings": len(openings),
                "pair_ids": list(kw.get("pair_ids") or []),
                "chunk": kw.get("chunk"),
                "prior": list(kw.get("prior_pair_scores") or []),
            })
            return play(model_c, model_r, openings, **kw)  # pyright: ignore[reportArgumentType]

        for name in (
            "play_paired_games_matched_sims",
            "play_paired_games_matched_sims_rolling",
        ):
            monkeypatch.setattr(arena, name, _spy)

    def _run(*, crash_after: int | None, resume: bool) -> dict:
        _install(crash_after)
        return arena.run_arena(
            candidate="cand.pt", reference="ref.pt", games=8,
            openings_path=None, openings_fen=_openings_file(tmp_path),
            opening_plies=16, mode="matched_sims",
            sims_candidate=8, sims_reference=8, ms_per_move=0, max_plies=40,
            temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
            out_path=None, game_log_path=log_path, resume=resume,
            compile_models=False, rolling=rolling, max_concurrent_games=2,
            search_candidate=side, search_reference=side,
        )

    with pytest.raises(_SimulatedCrash):
        _run(crash_after=5, resume=False)
    seen.clear()
    record = _run(crash_after=None, resume=True)

    assert seen, "the resumed run never called a matched_sims play loop"
    played_ids = [pid for call in seen for pid in call["pair_ids"]]
    assert played_ids == [2, 3], (
        "the resumed run must replay the orphan pair and the untouched one, "
        f"with their GLOBAL ids; got {played_ids}"
    )
    assert sum(call["n_openings"] for call in seen) == 2
    if rolling:
        assert seen[0]["prior"] == [2.0, 0.5], (
            "the rolling RUNNING-Elo block must count the resumed pairs"
        )
    else:
        assert [call["chunk"] for call in seen] == [0, 1]
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL
    assert record["resumed_pairs"] == 2


# ---------------------------------------------------------------------------
# What a resume is allowed to MIX, and what it must say about it
# ---------------------------------------------------------------------------

def _run_arena_matched_sims(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    log_path: Path,
    compile_models: bool,
    crash_after: int | None = None,
    resume: bool = False,
    out_path: Path | None = None,
) -> dict:
    """matched_sims with the two checkpoint loads and torch.compile stubbed.

    The compile-mix tests have to run THIS path: ``compile_models`` reaches
    nothing on the matched_time loop (UCI subprocesses build their own engine),
    which is exactly why a matched_time row records ``"n/a"``.
    """
    import scripts.arena_standard as arena

    side = arena.resolve_search_shape("training")
    monkeypatch.setattr(
        "chess_anti_engine.uci.model_loader.load_model_from_checkpoint",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr("torch.compile", lambda model, **_kw: model)
    play = _fake_matched_time(crash_after=crash_after)
    for name in (
        "play_paired_games_matched_sims",
        "play_paired_games_matched_sims_rolling",
    ):
        monkeypatch.setattr(arena, name, play)
    return arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=8,
        openings_path=None, openings_fen=_openings_file(tmp_path),
        opening_plies=16, mode="matched_sims",
        sims_candidate=8, sims_reference=8, ms_per_move=0, max_plies=40,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=out_path, game_log_path=log_path, resume=resume,
        compile_models=compile_models, rolling=True, max_concurrent_games=2,
        search_candidate=side, search_reference=side,
    )


def test_a_resume_across_a_compile_change_is_recorded_as_mixed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """daily_gate_ratchet.sh's retry, exactly: compiled attempt, eager retry.

    The ratchet re-derives ``--compile on|off`` from free VRAM on EVERY attempt
    and always passes --resume, so the two halves of one reported Elo can come
    from two different inference paths. compile is deliberately NOT in the
    resume fingerprint (refusing that retry is worse), so the whole guard is
    that the mix is SAID rather than swallowed.
    """
    log_path = tmp_path / "mix.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena_matched_sims(
            monkeypatch, tmp_path, log_path=log_path, compile_models=True,
            crash_after=4,
        )
    assert [row["compile"] for row in read_game_log(log_path).games] == ["on"] * 4
    capsys.readouterr()

    record = _run_arena_matched_sims(
        monkeypatch, tmp_path, log_path=log_path, compile_models=False,
        resume=True,
    )
    err = capsys.readouterr().err
    assert "ABOUT TO MIX torch.compile" in err, err
    assert record["mixed_compile"] is True
    assert record["compile_values"] == ["off", "on"], record["compile_values"]
    assert record["compile"] == "off", "`compile` is what THIS process ran"
    # The mix is real and per-game, not a whole-file property.
    tags = [row["compile"] for row in read_game_log(log_path).games]
    assert tags == ["on"] * 4 + ["off"] * 4


def test_an_unmixed_resume_is_not_flagged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The flag must be silent on the ordinary retry, or it means nothing."""
    log_path = tmp_path / "same.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena_matched_sims(
            monkeypatch, tmp_path, log_path=log_path, compile_models=False,
            crash_after=4,
        )
    capsys.readouterr()
    record = _run_arena_matched_sims(
        monkeypatch, tmp_path, log_path=log_path, compile_models=False,
        resume=True,
    )
    assert "ABOUT TO MIX torch.compile" not in capsys.readouterr().err
    assert record["mixed_compile"] is False
    assert record["compile_values"] == ["off"]


def test_matched_time_rows_do_not_invent_a_compile_mix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """compile never reaches a UCI subprocess, so it cannot differ between two.

    ``compile_models`` still arrives at run_arena on this path (main() resolves
    it from free VRAM before it knows the mode), so recording the raw flag
    would report a mix between two attempts that played identically.
    """
    log_path = tmp_path / "uci.games.jsonl"
    record = _run_arena(monkeypatch, tmp_path, log_path=log_path)
    assert [row["compile"] for row in read_game_log(log_path).games] == ["n/a"] * 8
    assert record["mixed_compile"] is False
    assert record["compile_values"] == ["n/a"]


def test_rows_written_before_the_compile_field_existed_read_as_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An older log must resume, and must still say its provenance is unknown."""
    log_path = tmp_path / "legacy.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena_matched_sims(
            monkeypatch, tmp_path, log_path=log_path, compile_models=True,
            crash_after=4,
        )
    # Strip the field the way a log written before it existed would look.
    kept: list[str] = []
    for line in log_path.read_text().splitlines():
        row = json.loads(line)
        row.pop("compile", None)
        kept.append(json.dumps(row, separators=(",", ":")))
    log_path.write_text("\n".join(kept) + "\n")
    capsys.readouterr()

    record = _run_arena_matched_sims(
        monkeypatch, tmp_path, log_path=log_path, compile_models=True,
        resume=True,
    )
    err = capsys.readouterr().err
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL, "the resume must work"
    assert record["mixed_compile"] is True
    assert record["compile_values"] == ["on", "unknown"]
    assert err.count("ABOUT TO MIX torch.compile") == 1, (
        f"one warning per resume, not one per legacy row; got\n{err}"
    )


# ---------------------------------------------------------------------------
# Write ordering: the JSONL is the commit record
# ---------------------------------------------------------------------------

def test_a_pgn_write_that_dies_leaves_no_jsonl_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A crash BETWEEN the two writes must cost a replay, not a lost game.

    With the JSONL written first, a death in that window leaves a game the
    resume reads as complete and never replays, so the PGN is permanently one
    game short and nothing anywhere can detect it. Writing the JSONL LAST makes
    it the commit record: the window costs a duplicated PGN game (tagged
    ResumeReplay), which is visible and recoverable.
    """
    from chess_anti_engine.eval.arena_pgn import ArenaPgnWriter

    log_path = tmp_path / "order.games.jsonl"
    pgn = tmp_path / "order.pgn"
    real_write = ArenaPgnWriter.write_game
    calls = {"n": 0}

    def _dies_on_the_third(self: ArenaPgnWriter, game: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise _SimulatedCrash("the PGN write died")
        real_write(self, game)

    monkeypatch.setattr(ArenaPgnWriter, "write_game", _dies_on_the_third)
    with pytest.raises(_SimulatedCrash):
        _run_arena(monkeypatch, tmp_path, log_path=log_path, pgn_out=pgn)

    rows = read_game_log(log_path).games
    keys = [(int(r["pair_id"]), int(r["half"])) for r in rows]
    assert keys == [(0, 0), (0, 1)], (
        "the game whose PGN write died must NOT be in the JSONL — the JSONL is "
        f"the commit record and anything in it is never replayed; got {keys}"
    )
    assert pgn.read_text().count("[Event ") == 2

    # And therefore the pair genuinely replays.
    monkeypatch.setattr(ArenaPgnWriter, "write_game", real_write)
    record = _run_arena(
        monkeypatch, tmp_path, log_path=log_path, resume=True, pgn_out=pgn,
    )
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL
    assert record["resumed_pairs"] == 1
    assert pgn.read_text().count("[Event ") == 8


# ---------------------------------------------------------------------------
# game_log_agrees, read off the DISK
# ---------------------------------------------------------------------------

def test_game_log_agrees_sees_a_row_that_never_reached_the_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check must touch the file, or it cannot fail for its own reason.

    Comparing two in-memory tallies built at the same call site agrees with
    itself no matter what the disk holds — a guard that cannot fire, wearing
    the name of the thing it does not do.
    """
    import scripts.arena_standard as arena

    log_path = tmp_path / "shortened.games.jsonl"
    play = _fake_matched_time()

    def _play_then_lose_the_last_row(*args: Any, **kwargs: Any) -> list[float]:
        scores = play(*args, **kwargs)
        lines = log_path.read_text().splitlines(keepends=True)
        log_path.write_text("".join(lines[:-1]))
        return scores

    monkeypatch.setattr(
        arena, "play_paired_games_matched_time", _play_then_lose_the_last_row,
    )
    record = arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=8,
        openings_path=None, openings_fen=_openings_file(tmp_path),
        opening_plies=16, mode="matched_time",
        sims_candidate=32, sims_reference=32, ms_per_move=100, max_plies=300,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=None, game_log_path=log_path, resume=False,
    )
    assert record["game_log_agrees"] is False, (
        "the log is one game short on disk; the in-memory tally cannot see that"
    )
    err = capsys.readouterr().err
    assert "does not hold what this run scored" in err, err
    assert "pair ids scored but NOT complete on disk: [3]" in err, (
        "counts alone are silent when two lists differ by VALUE at equal "
        f"length; the diagnostic must name the pair:\n{err}"
    )
    # The played result still stands — the games happened.
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL


def test_game_log_agrees_is_true_on_a_clean_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The other half of the guard: it must not fire on a healthy run."""
    record = _run_arena(
        monkeypatch, tmp_path, log_path=tmp_path / "clean_agrees.games.jsonl",
    )
    assert record["game_log_agrees"] is True


# ---------------------------------------------------------------------------
# A no-op resume must not double-count in the shared aggregate
# ---------------------------------------------------------------------------

def test_a_fully_complete_resume_does_not_re_append_the_aggregate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--out is shared and append-only; a replayed no-op would double-count.

    The ratchet passes --resume unconditionally, so re-running a finished
    series is the ordinary case, not an odd one.
    """
    import scripts.arena_standard as arena

    log_path = tmp_path / "aggregate.games.jsonl"
    aggregate = tmp_path / "arena_results.jsonl"
    kwargs: dict[str, Any] = {
        "candidate": "cand.pt", "reference": "ref.pt", "games": 8,
        "openings_path": None, "openings_fen": _openings_file(tmp_path),
        "opening_plies": 16, "mode": "matched_time",
        "sims_candidate": 32, "sims_reference": 32, "ms_per_move": 100,
        "max_plies": 300, "temperature": 0.1, "gumbel_add_noise": True,
        "device": "cpu", "seed": 7,
        "out_path": aggregate, "game_log_path": log_path,
    }
    monkeypatch.setattr(
        arena, "play_paired_games_matched_time", _fake_matched_time(),
    )
    first = arena.run_arena(resume=False, **kwargs)
    assert len(aggregate.read_text().splitlines()) == 1

    def _must_not_run(*_a: object, **_kw: object) -> list[float]:
        raise AssertionError("a fully-resumed run played a game")

    monkeypatch.setattr(arena, "play_paired_games_matched_time", _must_not_run)
    capsys.readouterr()
    again = arena.run_arena(resume=True, **kwargs)
    out = capsys.readouterr().out

    assert len(aggregate.read_text().splitlines()) == 1, (
        "a resume that played zero games appended a second row for one arena"
    )
    # fa41c3523 reworded the operator line from "games" to "pairs" (the resume
    # unit really is opening PAIRS); the guarded behaviour is unchanged and is
    # asserted above by the aggregate staying one row.
    assert "played ZERO new pairs" in out, out
    assert "did NOT read" in out, (
        "the note must not assert the earlier row IS in the aggregate — "
        f"nothing here read it:\n{out}"
    )
    assert "[arena] Elo:" in out, "the recomputed summary must still print"
    assert again["pentanomial"] == first["pentanomial"]


# ---------------------------------------------------------------------------
# A header-only log does not establish that its writer has stopped
# ---------------------------------------------------------------------------

def test_a_header_only_log_requires_explicit_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A known stopped fixture can resume, but no fresh run may erase it."""
    import scripts.arena_standard as arena

    log_path = tmp_path / "headeronly.games.jsonl"

    def _dies_before_any_game(*_a: object, **_kw: object) -> list[float]:
        raise _SimulatedCrash("died loading the checkpoint")

    monkeypatch.setattr(
        arena, "play_paired_games_matched_time", _dies_before_any_game,
    )
    with pytest.raises(_SimulatedCrash):
        arena.run_arena(
            candidate="cand.pt", reference="ref.pt", games=8,
            openings_path=None, openings_fen=_openings_file(tmp_path),
            opening_plies=16, mode="matched_time",
            sims_candidate=32, sims_reference=32, ms_per_move=100,
            max_plies=300, temperature=0.1, gumbel_add_noise=True,
            device="cpu", seed=7, out_path=None, game_log_path=log_path,
            resume=False,
        )
    parsed = read_game_log(log_path)
    assert parsed.games == [], "fixture: the log must hold a header and no games"

    original = log_path.read_bytes()
    with pytest.raises(SystemExit, match="prior writer may still be active"):
        _run_arena(monkeypatch, tmp_path, log_path=log_path)
    assert log_path.read_bytes() == original
    record = _run_arena(monkeypatch, tmp_path, log_path=log_path, resume=True)
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL
    assert record["resumed_pairs"] == 0
    assert len(read_game_log(log_path).games) == 8
    assert log_path.read_bytes().startswith(original)


def test_a_header_only_log_from_another_run_is_still_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Zero games is not a licence to take over someone else's file."""
    log_path = tmp_path / "foreign.games.jsonl"
    log_path.write_text(
        json.dumps({
            "kind": "header", "version": 1, "driver": "arena_standard",
            "fingerprint": "0123456789ab", "settings": {"mode": "something"},
        }) + "\n"
    )
    with pytest.raises(SystemExit) as exc:
        _run_arena(monkeypatch, tmp_path, log_path=log_path)
    message = str(exc.value)
    assert "ZERO games" in message, message
    assert "0123456789ab" in message, message
    assert log_path.read_text(), "a refused run must not have cleared the file"


# ---------------------------------------------------------------------------
# The refusal must only claim what it measured
# ---------------------------------------------------------------------------

def test_the_collision_refusal_does_not_claim_an_unmeasured_fingerprint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """--games-out was compared against nothing before this refusal fired."""
    log_path = tmp_path / "explicit.games.jsonl"
    _run_arena(monkeypatch, tmp_path, log_path=log_path)
    with pytest.raises(SystemExit) as exc:
        _run_arena(monkeypatch, tmp_path, log_path=log_path)
    message = str(exc.value)
    assert "given explicitly" in message, message
    assert "fingerprint matches" not in message, (
        "nothing compared this path's settings to the invocation's; claiming a "
        f"match sends the reader hunting a difference never measured:\n{message}"
    )
    assert "--resume" in message, message
    assert "--games-out" in message, message


def test_the_default_path_refusal_does_claim_the_fingerprint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """On the DEFAULT path the claim is true: the name is built from the hash."""
    import scripts.arena_standard as arena

    monkeypatch.setattr(arena, "DEFAULT_GAME_LOG_DIR", tmp_path / "arena_games")
    kwargs: dict[str, Any] = {
        "candidate": "cand.pt", "reference": "ref.pt", "games": 8,
        "openings_path": None, "openings_fen": _openings_file(tmp_path),
        "opening_plies": 16, "mode": "matched_time",
        "sims_candidate": 32, "sims_reference": 32, "ms_per_move": 100,
        "max_plies": 300, "temperature": 0.1, "gumbel_add_noise": True,
        "device": "cpu", "seed": 7,
        "out_path": None, "game_log_path": None, "label": "ladder",
    }
    monkeypatch.setattr(
        arena, "play_paired_games_matched_time", _fake_matched_time(),
    )
    arena.run_arena(resume=False, **kwargs)
    with pytest.raises(SystemExit) as exc:
        arena.run_arena(resume=False, **kwargs)
    message = str(exc.value)
    assert "keyed on this invocation's settings fingerprint" in message, message


# ---------------------------------------------------------------------------
# A PGN that cannot hold the whole match
# ---------------------------------------------------------------------------

def test_arena_warns_when_the_resumed_pgn_lost_the_earlier_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Appending to a missing PGN yields a partial file nothing can detect."""
    log_path = tmp_path / "lostpgn.games.jsonl"
    pgn = tmp_path / "lost.pgn"
    with pytest.raises(_SimulatedCrash):
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, crash_after=5, pgn_out=pgn,
        )
    pgn.unlink()
    capsys.readouterr()
    _run_arena(
        monkeypatch, tmp_path, log_path=log_path, resume=True, pgn_out=pgn,
    )
    err = capsys.readouterr().err
    assert "missing or empty" in err, err
    assert str(pgn) in err
    # A warning, not a refusal: the run still produces its games.
    assert pgn.read_text().count("[Event ") == 4


def test_arena_does_not_warn_when_the_pgn_carries_the_earlier_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_path = tmp_path / "keptpgn.games.jsonl"
    pgn = tmp_path / "kept.pgn"
    with pytest.raises(_SimulatedCrash):
        _run_arena(
            monkeypatch, tmp_path, log_path=log_path, crash_after=5, pgn_out=pgn,
        )
    capsys.readouterr()
    _run_arena(
        monkeypatch, tmp_path, log_path=log_path, resume=True, pgn_out=pgn,
    )
    assert "missing or empty" not in capsys.readouterr().err


def test_match_warns_when_the_resumed_pgn_lost_the_earlier_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_match_module()
    log_path = tmp_path / "matchpgn.games.jsonl"
    pgn = tmp_path / "match_lost.pgn"
    with pytest.raises(_SimulatedCrash):
        _drive_match(
            monkeypatch, module,
            _match_argv(tmp_path, log_path, extra=["--pgn-out", str(pgn)]),
            crash_after=5,
        )
    pgn.unlink()
    capsys.readouterr()
    _drive_match(
        monkeypatch, module,
        _match_argv(tmp_path, log_path, extra=["--pgn-out", str(pgn), "--resume"]),
    )
    err = capsys.readouterr().err
    assert "missing or empty" in err, err
    assert pgn.read_text().count("[Event ") == 3


def test_match_header_only_log_requires_explicit_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    module = _load_match_module()
    log_path = tmp_path / "match_headeronly.games.jsonl"

    def _dies_before_any_game(**_kw: Any) -> object:
        raise _SimulatedCrash("engine died during warmup")

    monkeypatch.setattr(module, "_open_warm_engine", lambda *_a, **_kw: _FakeEngine())
    monkeypatch.setattr(module, "_play_one_pairing", _dies_before_any_game)
    monkeypatch.setattr(
        "sys.argv", ["match_vs_uci.py", *_match_argv(tmp_path, log_path, extra=[])],
    )
    with pytest.raises(_SimulatedCrash):
        module.main()
    assert read_game_log(log_path).games == []

    original = log_path.read_bytes()
    with pytest.raises(SystemExit, match="prior writer may still be active"):
        _drive_match(monkeypatch, module, _match_argv(tmp_path, log_path, extra=[]))
    assert log_path.read_bytes() == original
    played = _drive_match(
        monkeypatch, module, _match_argv(tmp_path, log_path, extra=["--resume"]),
    )
    assert played == list(range(8))
    assert log_path.read_bytes().startswith(original)


# ---------------------------------------------------------------------------
# elo_vs_sims: a deliberate repeat of the same ladder
# ---------------------------------------------------------------------------

def _ladder_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, extra: list[str],
) -> list[str]:
    import scripts.elo_vs_sims as ladder

    seen: list[str] = []

    def _spy(**kwargs: Any) -> dict[str, Any]:
        seen.append(str(kwargs["label"]))
        return {"elo": 1.0, "elo_ci95": [0.0, 2.0], "pairs": 4}

    monkeypatch.setattr(ladder, "run_arena", _spy)
    monkeypatch.setattr("sys.argv", [
        "elo_vs_sims.py", "--checkpoint", "ck.pt",
        "--search-shape", "training", "--sims", "32,64",
        "--openings", str(_openings_file(tmp_path)),
        *extra,
    ])
    ladder.main()
    return seen


def test_elo_vs_sims_label_suffixes_every_rung(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Without this a repeat ladder can only start by deleting the first one's logs.

    Each rung's game log is named from its label, so two ladders with identical
    settings collide by construction — and elo_vs_sims exposed neither
    --games-out nor --label to break the tie.
    """
    assert _ladder_labels(monkeypatch, tmp_path, extra=[]) == ["elo_vs_sims:64v32"]
    assert _ladder_labels(
        monkeypatch, tmp_path, extra=["--label", "repeat2"],
    ) == ["elo_vs_sims:64v32:repeat2"]


# ---------------------------------------------------------------------------
# Appending after a crash-truncated tail
# ---------------------------------------------------------------------------

def test_a_resume_repairs_a_half_written_final_line(tmp_path: Path) -> None:
    """Appending onto a partial line would fuse two records into a corrupt one.

    read_game_log tolerates a truncated FINAL line and refuses a corrupt MIDDLE
    one, so an append that fuses them turns "lose the game in flight" into
    "lose the whole log" — on exactly the crash the resume exists for.
    """
    path = tmp_path / "partial.games.jsonl"
    with GameLogWriter(path, driver="t", settings={"k": 1}) as log:
        log.write_game({"game_index": 0})
    with path.open("a") as fh:
        fh.write('{"kind": "game", "game_ind')

    with GameLogWriter(
        path, driver="t", settings={"k": 1}, resuming=True,
    ) as log:
        assert log.repaired_truncated_tail is True
        log.write_game({"game_index": 1})

    parsed = read_game_log(path)
    assert [row["game_index"] for row in parsed.games] == [0, 1]
    assert parsed.truncated_tail is False


def test_a_complete_log_is_not_touched_by_the_repair(tmp_path: Path) -> None:
    path = tmp_path / "whole.games.jsonl"
    with GameLogWriter(path, driver="t", settings={"k": 1}) as log:
        log.write_game({"game_index": 0})
    before = path.read_bytes()
    with GameLogWriter(
        path, driver="t", settings={"k": 1}, resuming=True,
    ) as log:
        assert log.repaired_truncated_tail is False
    assert path.read_bytes() == before


def test_a_complete_final_line_without_its_newline_is_a_committed_game(
    tmp_path: Path,
) -> None:
    """"No trailing newline" is not "half written", and the gap is a whole game.

    read_game_log PARSES before it judges, so a complete JSON row missing only
    its newline is returned as a FINISHED game — and both drivers load their
    resume state from that read BEFORE the writer is constructed. The pair is
    therefore already marked done and will never be replayed, so a repair that
    truncated on the byte alone would delete a game nothing puts back.
    """
    path = tmp_path / "committed.games.jsonl"
    header = {
        "kind": "header", "version": 1, "driver": "arena_standard",
        "fingerprint": "abc123abc123", "settings": {"k": 1},
    }
    game = {"kind": "game", "pair_id": 0, "half": 0, "result": "1-0"}
    path.write_bytes(
        (json.dumps(header) + "\n" + json.dumps(game)).encode("utf-8")
    )
    assert len(read_game_log(path).games) == 1, "fixture: a resume counts it"

    with GameLogWriter(
        path, driver="arena_standard", settings={"k": 1}, resuming=True,
    ) as log:
        assert log.repaired_truncated_tail is False, (
            "nothing may be dropped: this row parses, so it is committed"
        )
        log.write_game({"pair_id": 0, "half": 1, "result": "0-1"})

    parsed = read_game_log(path)
    assert [(r["pair_id"], r["half"]) for r in parsed.games] == [(0, 0), (0, 1)], (
        "the committed game must survive AND the next write must not fuse "
        f"onto it; got {parsed.games}"
    )
    assert parsed.truncated_tail is False


def test_game_log_agrees_survives_a_row_the_loader_cannot_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A malformed row is the input this check exists to survive, not to die on.

    ``load_arena_resume`` keys rows by ``row["pair_id"]``, so a row without one
    raises KeyError straight out of the verification — after every game has
    been played. Reporting beats losing the summary to a bookkeeping fault.
    """
    import scripts.arena_standard as arena

    log_path = tmp_path / "unkeyable.games.jsonl"
    play = _fake_matched_time()

    def _play_then_append_a_bad_row(*args: Any, **kwargs: Any) -> list[float]:
        scores = play(*args, **kwargs)
        with log_path.open("a") as fh:
            fh.write(json.dumps({
                "kind": "game", "half": 0, "a_is_white": True,
                "result": "1-0", "opening_fen": _OPENING_FENS[0],
            }) + "\n")
        return scores

    monkeypatch.setattr(
        arena, "play_paired_games_matched_time", _play_then_append_a_bad_row,
    )
    record = arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=8,
        openings_path=None, openings_fen=_openings_file(tmp_path),
        opening_plies=16, mode="matched_time",
        sims_candidate=32, sims_reference=32, ms_per_move=100, max_plies=300,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=None, game_log_path=log_path, resume=False,
    )
    assert record["game_log_agrees"] is False
    err = capsys.readouterr().err
    assert "KeyError" in err, err
    assert record["pentanomial"] == _EXPECTED_PENTANOMIAL, (
        "the games were played; a malformed row must not cost the summary"
    )


def test_a_resume_that_scores_no_new_pair_mixes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """mixed_compile must follow the games SCORED, not the games scheduled.

    A --max-seconds deadline that lands before the first pair finishes adds
    nothing to the pentanomial, so the eager retry contributed no game and the
    Elo spans one inference path, not two.
    """
    import scripts.arena_standard as arena

    log_path = tmp_path / "deadline.games.jsonl"
    with pytest.raises(_SimulatedCrash):
        _run_arena_matched_sims(
            monkeypatch, tmp_path, log_path=log_path, compile_models=True,
            crash_after=4,
        )

    def _deadline_hits_first(*_a: object, **_kw: object) -> list[float]:
        return []

    side = arena.resolve_search_shape("training")
    monkeypatch.setattr(
        "chess_anti_engine.uci.model_loader.load_model_from_checkpoint",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr("torch.compile", lambda model, **_kw: model)
    for name in (
        "play_paired_games_matched_sims",
        "play_paired_games_matched_sims_rolling",
    ):
        monkeypatch.setattr(arena, name, _deadline_hits_first)
    record = arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=8,
        openings_path=None, openings_fen=_openings_file(tmp_path),
        opening_plies=16, mode="matched_sims",
        sims_candidate=8, sims_reference=8, ms_per_move=0, max_plies=40,
        temperature=0.1, gumbel_add_noise=True, device="cpu", seed=7,
        out_path=None, game_log_path=log_path, resume=True,
        compile_models=False, rolling=True, max_concurrent_games=2,
        search_candidate=side, search_reference=side,
    )
    assert record["truncated"] is True, "fixture: this run scored no new pair"
    assert record["mixed_compile"] is False, (
        "the eager process contributed zero games; the score is all compiled"
    )
    assert record["compile_values"] == ["on"]
    assert record["game_log_agrees"] is True, (
        "a truncated run does not know which pair ids it scored, so the id "
        "check must not fire on it"
    )


@pytest.mark.parametrize("half", [0, 1])
@pytest.mark.parametrize("corruption", ["result", "score", "boolean_score", "string_score"])
def test_arena_resume_refuses_corrupt_result_or_candidate_score(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, half: int, corruption: str,
) -> None:
    """The production resume path must refuse before dispatch or publication."""
    log_path = tmp_path / "corrupt.games.jsonl"
    _run_arena(monkeypatch, tmp_path, log_path=log_path)
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    row = next(row for row in rows if row.get("kind") == "game"
               and row["pair_id"] == 0 and row["half"] == half)
    if corruption == "result":
        row["result"] = "malformed-result"
    elif corruption == "score":
        row["score_candidate"] = 0.0  # Pair zero is a candidate win in both colors.
    elif corruption == "boolean_score":
        row["score_candidate"] = True
    else:
        row["score_candidate"] = "1.0"
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = log_path.read_bytes()
    import scripts.arena_standard as arena

    def must_not_play(*_a: object, **_kw: object) -> list[float]:
        raise AssertionError("corrupt resume dispatched games")

    monkeypatch.setattr(arena, "play_paired_games_matched_time", must_not_play)
    with pytest.raises(SystemExit, match=r"invalid result|score_candidate"):
        _run_arena(monkeypatch, tmp_path, log_path=log_path,
                   resume=True, stub_play=False)
    assert log_path.read_bytes() == original


@pytest.mark.parametrize("legacy", [False, True])
def test_arena_resume_preserves_valid_results_and_legacy_draw(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy: bool,
) -> None:
    log_path = tmp_path / "valid.games.jsonl"
    clean = _run_arena(monkeypatch, tmp_path, log_path=log_path)
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    for row in rows:
        if row.get("kind") != "game":
            continue
        if row["result"] == "1/2-1/2":
            row["result"] = "*"  # Generic compatibility, not a strict-panel result.
        if legacy:
            row.pop("score_candidate", None)
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    resumed = _run_arena(monkeypatch, tmp_path, log_path=log_path, resume=True)
    assert resumed["resumed_pairs"] == 4
    assert resumed["pentanomial"] == clean["pentanomial"]


@pytest.mark.parametrize("games_before", [0, 1])
def test_automatic_takeover_preserves_active_writer(tmp_path: Path, games_before: int) -> None:
    path = tmp_path / "active.games.jsonl"
    with GameLogWriter(path, driver="fixture", settings={"seed": 7}) as writer:
        for i in range(games_before):
            writer.write_game({"game_index": i, "result": "1-0"})
        original = path.read_bytes()
        taken_over, note = take_over_header_only_log(path, fingerprint=writer.fingerprint)
        assert not taken_over
        assert path.read_bytes() == original
        if games_before == 0:
            assert "prior writer may still be active" in note
            assert "authorized" in note
        writer.write_game({"game_index": games_before, "result": "0-1"})
        parsed = read_game_log(path)
        assert parsed.fingerprint == writer.fingerprint
        assert len(parsed.games) == games_before + 1
        assert path.read_bytes().startswith(original)


def test_automatic_takeover_preserves_game_finished_after_inspection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.utils import game_log

    path = tmp_path / "interleaved.games.jsonl"
    with GameLogWriter(path, driver="fixture", settings={"seed": 7}) as writer:
        original_reader = game_log.read_game_log

        def inspected_then_finished(p: str | Path) -> Any:
            inspected = original_reader(p)
            writer.write_game({"game_index": 0, "result": "1-0"})
            return inspected

        monkeypatch.setattr(game_log, "read_game_log", inspected_then_finished)
        taken_over, _ = take_over_header_only_log(path, fingerprint=writer.fingerprint)
        assert not taken_over
        parsed = original_reader(path)
        assert parsed.fingerprint == writer.fingerprint
        assert len(parsed.games) == 1


@pytest.mark.parametrize("contents", ["", "not-json\n", '{"kind":"game","result":"1-0"}\n'])
def test_automatic_takeover_does_not_change_unparseable_logs(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "unparseable.games.jsonl"
    path.write_text(contents, encoding="utf-8")
    original = path.read_bytes()
    assert take_over_header_only_log(path, fingerprint="fixture") == (False, "")
    assert path.read_bytes() == original
