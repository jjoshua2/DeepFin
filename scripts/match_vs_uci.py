#!/usr/bin/env python3
"""UCI-vs-UCI match driver.

Pits two UCI engines against each other. Used to benchmark our model's UCI
engine against pinned external references like rofChade/Stockfish/lc0.
Results describe the declared engines and conditions, not an absolute Elo rating.

Each side plays White and Black equally. Per-move budget can be fixed time
(``--time-ms``), fixed nodes (``--nodes-a`` / ``--nodes-b``), or a game clock
(``--clock-base-ms`` + ``--clock-inc-ms``). A game ends at mate, stalemate or
insufficient material, and by ``--draw-rule`` (#1604): ``threefold`` (default,
TCEC/cutechess) draws a position that has occurred three times or reached
clock 100; ``claimable`` (legacy) draws as soon as the side to move could claim
(``is_game_over(claim_draw=True)``). Adjudicates after ``--max-plies``.

An illegal or null ``bestmove`` loses the game for its sender (native and
``--enforce-nodes`` alike; no PV move is substituted). An engine that crashes,
or sends no ``bestmove`` before the harness's per-move bound (``--move-timeout-s``;
default the move's budget + a margin; each engine's first move of a game gets
``--engine-start-timeout-s`` on top, as does the isready ping at open, so a slow
load or first compile never trips it), stops the match UNSCORED: the
game is not logged, ``--resume`` replays it, and the event (who was to move,
the position, the clocks, what a forfeit would have scored) is appended to
``<games-out>.events.jsonl``. Forfeit-vs-replay for those is the owner's call.

``--slots N`` plays N opening pairs at a time, each slot with its own two engine
processes, for matches in which BOTH seats have native fixed nodes; any other
budget is refused. Files, log lines and results come out in schedule order, as
with one slot. ``--wall-limit-s S`` stops handing out opening pairs after S
seconds, finishes the pairs already started, reports on them and exits 3.

Result tabulation prints:
- A wins / draws / A losses
- A score (winrate including half-credit for draws)
- Crude Elo estimate from winrate (saturates near 0/1)

Usage::

    python scripts/match_vs_uci.py \\
        --engine-a "python -m chess_anti_engine.uci --checkpoint <path> --device cpu" \\
        --engine-b /path/to/rofChadeAVX2 \\
        --games 50 --time-ms 200

    python scripts/match_vs_uci.py \\
        --engine-a "python -m chess_anti_engine.uci --checkpoint <path>" \\
        --engine-b /path/to/rofChadeBMI2AVX2 \\
        --games 50 --nodes-a 1000 --nodes-b 640000 --enforce-nodes-b

    python scripts/match_vs_uci.py \\
        --engine-a "python -m chess_anti_engine.uci --checkpoint <path>" \\
        --engine-b /path/to/rofChadeBMI2AVX2 \\
        --games 20 --clock-base-ms 30000 --clock-inc-ms 500

    python scripts/match_vs_uci.py \\
        --engine-a "python -m chess_anti_engine.uci --checkpoint <path>" \\
        --engine-b "python -m chess_anti_engine.uci --checkpoint <path>" \\
        --games 400 --nodes 100 --slots 8 --wall-limit-s 28800
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import queue
import re
import shlex
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import chess.syzygy
import contextlib

from chess_anti_engine.utils.claimable_outcome import (
    DEFAULT_DRAW_RULE,
    DRAW_RULES,
    LEGACY_DRAW_RULE,
    is_game_over_for_rule,
    result_for_rule,
    validate_draw_rule,
)
from chess_anti_engine.utils.game_log import (
    GameLogWriter,
    default_game_log_path,
    fingerprint_differences,
    latest_rows_by_key,
    read_game_log,
    refuse_existing_log_message,
    refuse_settings_mismatch_message,
    settings_fingerprint,
    take_over_header_only_log,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
# Per-run game logs, used when neither --games-out nor --pgn-out says where.
# The settings fingerprint is in the name so two runs that differ in any
# resume-critical setting cannot land in the same file.
DEFAULT_GAME_LOG_DIR = REPO_ROOT / "runs" / "match_games"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0 or not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite value > 0")
    return parsed


def _side_limit(*, time_ms: int, nodes: int | None) -> chess.engine.Limit:
    if nodes is not None:
        return chess.engine.Limit(nodes=nodes)
    return chess.engine.Limit(time=time_ms / 1000.0)


def _budget_label(*, time_ms: int, nodes: int | None) -> str:
    if nodes is not None:
        return f"{nodes} nodes"
    return f"{time_ms}ms/move"


def _clock_label(*, base_ms: int | None, inc_ms: int) -> str | None:
    if base_ms is None:
        return None
    return f"{base_ms / 1000.0:g}+{inc_ms / 1000.0:g}s"


def _elo_from_score(score: float) -> float | None:
    if not 0.0 < score < 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0)


def _score_ci(
    points: list[float],
    *,
    z: float = 1.96,
    clusters: Sequence[object] | None = None,
) -> tuple[float, float] | None:
    """Normal CI over paired, color-swapped opening scores.

    ``clusters[k]`` names the opening of pair ``k``. Pairs that share an
    opening are not independent samples (two engines without an RNG replay the
    same pair move for move), so the variance is the cluster-robust one over
    openings. With every opening played once this is exactly the plain
    per-pair variance, so a match without repeated openings reads the same
    interval as before. ``None`` (no names) treats every pair as its own
    opening.
    """
    if len(points) % 2:
        raise ValueError("paired match score needs an even number of games")
    pair_scores = [(points[i] + points[i + 1]) / 2 for i in range(0, len(points), 2)]
    n = len(pair_scores)
    keys: list[object] = list(range(n)) if clusters is None else list(clusters)
    if len(keys) != n:
        raise ValueError(f"{len(keys)} cluster names for {n} opening pairs")
    sums: dict[object, float] = {}
    counts: dict[object, int] = {}
    for key, score in zip(keys, pair_scores):
        sums[key] = sums.get(key, 0.0) + score
        counts[key] = counts.get(key, 0) + 1
    g = len(sums)
    if g < 2:
        return None
    mean = sum(pair_scores) / n
    # Cluster-robust (CR1) variance of the mean; equals s^2 / n when g == n.
    var_mean = (
        g / (g - 1)
        * sum((sums[k] - counts[k] * mean) ** 2 for k in sums)
        / (n * n)
    )
    if var_mean == 0.0:
        return None
    half = z * math.sqrt(var_mean)
    return max(0.0, mean - half), min(1.0, mean + half)


def _pair_cluster_keys(openings: Sequence[chess.Board], games: int) -> list[str]:
    """The opening each colour-swapped pair starts from, as a position key.

    Keyed on the start POSITION (``epd``: placement, side to move, castling,
    en passant), so a panel row repeated by wrap-around, a duplicate row and a
    transposed row all land in one cluster.
    """
    return [
        openings[_game_schedule(2 * k, openings)[1]].epd()
        for k in range(games // 2)
    ]


def _parse_opening_line(line: str) -> chess.Board | None:
    stripped = line.partition("#")[0].strip()
    if not stripped:
        return None
    fen_part, separator, moves_part = stripped.partition("|")
    fields = fen_part.split()
    if len(fields) >= 6 and fields[4].isdigit() and fields[5].isdigit():
        fen = " ".join(fields[:6])
    elif len(fields) >= 4:
        fen = " ".join([*fields[:4], "0", "1"])
    else:
        return None
    try:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("illegal opening position")
        for token in moves_part.split():
            move = chess.Move.from_uci(token)
            if move not in board.legal_moves:
                raise ValueError(f"illegal opening move {token!r}")
            board.push(move)
        return board
    except ValueError as exc:
        if separator:
            raise ValueError("invalid opening history") from exc
        return None


def _load_openings(path: Path, *, limit: int | None = None, offset: int = 0) -> list[chess.Board]:
    boards: list[chess.Board] = []
    skipped = 0
    with path.open() as f:
        for number, line in enumerate(f, 1):
            try:
                board = _parse_opening_line(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if board is None:
                if line.partition("#")[0].strip():
                    raise ValueError(f"{path}:{number}: invalid opening FEN/EPD")
                continue
            if skipped < offset:
                skipped += 1
                continue
            boards.append(board)
            if limit is not None and len(boards) >= limit:
                break
    if not boards:
        raise ValueError(f"no valid opening FEN/EPD rows found in {path}")
    return boards


def _opening_identity(board: chess.Board) -> tuple[str, list[str]]:
    return board.root().fen(), [move.uci() for move in board.move_stack]


def _opening_panel_digest(openings: Sequence[chess.Board]) -> str:
    rows = [(*_opening_identity(board), board.fen()) for board in openings]
    encoded = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b"uci-opening-panel-v1\0" + encoded).hexdigest()


@dataclass(frozen=True)
class GameRecord:
    result: str
    plies: int
    start_board: chess.Board
    moves: tuple[chess.Move, ...]
    move_records: tuple[MoveRecord, ...]
    termination: str = "rules"


@dataclass(frozen=True)
class MoveRecord:
    ply: int
    color: str
    move: str
    elapsed_s: float
    nodes: int | None
    engine_time_s: float | None
    score_cp: int | None
    white_clock_before_s: float | None
    black_clock_before_s: float | None
    white_clock_after_s: float | None
    black_clock_after_s: float | None
    # The last ``info string`` the engine sent before this bestmove.
    info_string: str | None = None


@dataclass(frozen=True)
class MoveResult:
    move: chess.Move | None
    info: dict[str, Any]


@dataclass(frozen=True)
class EngineSide:
    label: str
    engine: chess.engine.SimpleEngine
    time_ms: int
    nodes: int | None
    clock_base_ms: int | None
    clock_inc_ms: int
    enforce_nodes: bool


def _play_label(
    *,
    time_ms: int,
    nodes: int | None,
    clock_base_ms: int | None,
    clock_inc_ms: int,
) -> str:
    clock = _clock_label(base_ms=clock_base_ms, inc_ms=clock_inc_ms)
    if clock is not None:
        return clock
    return _budget_label(time_ms=time_ms, nodes=nodes)


def _side_limit_for(side: EngineSide) -> chess.engine.Limit:
    return _side_limit(time_ms=side.time_ms, nodes=side.nodes)


def _game_sides(
    side_a: EngineSide,
    side_b: EngineSide,
    *,
    a_is_white: bool,
) -> tuple[EngineSide, EngineSide]:
    return (side_a, side_b) if a_is_white else (side_b, side_a)


def _score_for_a(result: str, *, a_is_white: bool) -> float:
    if result == "1/2-1/2":
        return 0.5
    a_win_result = "1-0" if a_is_white else "0-1"
    return 1.0 if result == a_win_result else 0.0


def _clock_limit(
    *,
    white_clock_s: float,
    black_clock_s: float,
    white_inc_s: float,
    black_inc_s: float,
) -> chess.engine.Limit:
    return chess.engine.Limit(
        white_clock=max(0.0, white_clock_s),
        black_clock=max(0.0, black_clock_s),
        white_inc=max(0.0, white_inc_s),
        black_inc=max(0.0, black_inc_s),
    )


def _node_timeout_s(nodes: int) -> float:
    # RofChade on this workstation is ~1M nps/thread, while DeepFin can be far
    # lower depending on device and contention. Keep the timeout generous enough
    # for slow neural searches, but finite so a non-reporting engine cannot hang.
    return max(30.0, min(600.0, nodes / 10_000.0))


# Off-clock warmup deadline (--warmup-timeout-s): bounds the warmup SEARCH, i.e.
# the time to reach the warmup's node budget. An engine that compiles on its
# first search pays that compile here. One that loads and compiles before it
# answers ``readyok`` (DeepFin does) pays it at open, under
# ``_ENGINE_START_TIMEOUT_S`` (--engine-start-timeout-s), never under this.
_WARMUP_TIMEOUT_S = 300.0

# ⚑ python-chess's PER-COMMAND deadline (``SimpleEngine.timeout``): the backstop for
# every command once an engine has started, and the floor of the warmup's per-command
# deadline, max(this, --warmup-timeout-s). That max bounds the warmup's
# ``eng.analysis()``; --warmup-timeout-s itself bounds the node-counting loop that
# runs after ``analysis()`` returns.
# It no longer bounds a compile that happens before ``readyok``: the handshake, the
# options and an ``isready`` ping at open run under --engine-start-timeout-s, and
# that ping is where such an engine compiles. (Before #1637 the first ``isready`` went
# out inside the warmup's ``analysis()``, under max(this, --warmup-timeout-s); the
# flag alone could not extend the compile window then -- measured 2026-08-11: a
# 60-game Cheese block died at exactly 300s of warmup under --warmup-timeout-s 1800.)
_ENGINE_COMMAND_TIMEOUT_S = 300.0

# How long an externally stopped engine may take between our ``stop`` and its
# ``bestmove``, on top of whatever is left of the node deadline. A chunked
# neural search finishes its current chunk first (measured 100-700 ms).
_BESTMOVE_AFTER_STOP_S = 30.0

# Per-move bound when no --move-timeout-s is given: the move's own budget plus
# --move-timeout-margin-s. Clock: own clock + grace (any move returned after
# that is already a time forfeit, so the margin only bounds never-answers).
# Native ``go nodes``: nodes at this deliberately slow rate (a CPU neural search).
_MOVE_TIMEOUT_MARGIN_S = 60.0
_SLOWEST_NODES_PER_S = 1000.0
# Three bounds share this value (--engine-start-timeout-s):
# - engine start: the handshake, the options and an ``isready`` ping at open,
#   where a neural engine that compiles before ``readyok`` does so;
# - the per-game reset: ``ucinewgame`` + ``isready``, which the harness sends
#   itself, off the clock, before each engine's first move (``_reset_for_game``);
# - the allowance added to EACH engine's first move of every game: a neural
#   engine may still compile on its first search, so that move is never judged
#   by the steady-state bound.
_ENGINE_START_TIMEOUT_S = 600.0

# What a timed-out ``SimpleEngine`` command raises: ``asyncio.TimeoutError`` is
# a distinct class from the builtin on 3.10 (one class from 3.11).
_TIMEOUT_ERRORS = (TimeoutError, asyncio.TimeoutError, concurrent.futures.TimeoutError)


def _move_deadline_s(
    *,
    limit: chess.engine.Limit,
    clock_mode: bool,
    own_clock_s: float,
    clock_grace_s: float,
    enforce_nodes: bool,
    move_timeout_s: float | None,
    margin_s: float,
    first_move_allowance_s: float,
) -> float | None:
    """The harness's wait for one ``bestmove``, or None where another bound applies.

    The same budget + margin rule for native and externally enforced nodes
    (enforced: the time to reach the budget, counted from the search start;
    the post-``stop`` bestmove wait adds ``_BESTMOVE_AFTER_STOP_S``). None only
    for ``movetime``, which python-chess bounds itself (command timeout + time),
    so ``move_timeout_s`` / ``margin_s`` never reach a movetime seat; ``main``
    refuses them when both seats are on movetime. ``enforce_nodes`` is kept
    for the call site's symmetry; it no longer changes the bound (the enforced
    path's fixed 30 s floor is gone).
    """
    del enforce_nodes
    if clock_mode:
        base = max(0.0, own_clock_s) + clock_grace_s + margin_s
    elif limit.nodes is not None:
        base = int(limit.nodes) / _SLOWEST_NODES_PER_S + margin_s
    else:
        return None
    if move_timeout_s is not None:
        base = float(move_timeout_s)
    return base + first_move_allowance_s


def _info_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _info_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _score_cp(value: Any) -> int | None:
    try:
        score_obj = value.white() if hasattr(value, "white") else value
        if hasattr(score_obj, "score"):
            return score_obj.score(mate_score=100_000)
        return None if score_obj is None else int(score_obj)
    except (AttributeError, TypeError, ValueError):
        return None


def _open_engine(
    spec: str,
    cwd: str | None = None,
    *,
    timeout_s: float = _ENGINE_COMMAND_TIMEOUT_S,
) -> chess.engine.SimpleEngine:
    """``spec`` is either a single binary path or a shell-style command.

    For single-binary specs, defaults to spawning with cwd set to the
    binary's directory — many engines (rofChade, Stockfish with NNUE
    sidecar) look for net/data files relative to cwd.

    ``timeout_s`` is python-chess's PER-COMMAND deadline. It bounds the ``uci``
    handshake here and every later command until the caller changes it;
    ``_open_warm_engine`` passes the START bound (--engine-start-timeout-s).
    """
    parts = shlex.split(spec)
    if not parts:
        raise ValueError(f"empty engine spec: {spec!r}")
    # Generous per-command timeout: a neural engine may load and compile (cold
    # torch.compile, max-autotune, minutes) before it answers its first isready.
    # python-chess defaults to 10s, which aborts mid-compile. The default is a
    # finite backstop that still catches a genuinely hung engine; main passes
    # --engine-start-timeout-s.
    if len(parts) == 1 and Path(parts[0]).is_file():
        binary = Path(parts[0]).resolve()
        return chess.engine.SimpleEngine.popen_uci(
            str(binary), cwd=cwd or str(binary.parent), timeout=timeout_s,
        )
    return chess.engine.SimpleEngine.popen_uci(parts, cwd=cwd, timeout=timeout_s)


def _open_warm_engine(
    spec: str,
    opts: dict[str, str],
    *,
    nodes: int | None,
    label: str,
    warmup_timeout_s: float,
    start_timeout_s: float = _ENGINE_COMMAND_TIMEOUT_S,
    say: Callable[..., None] = print,
    on_process: Callable[[chess.engine.SimpleEngine], None] | None = None,
) -> chess.engine.SimpleEngine:
    """Open an engine, warm it off-clock, and hand back a engine on the plain backstop.

    ``say`` prints the progress lines; slots pass one that names the slot. ``on_process``
    gets the engine once it has answered ``uci``, before its options, load and warmup, so
    that another thread can close it meanwhile.

    ``start_timeout_s`` bounds the START: the ``uci`` handshake, the options and
    an ``isready`` ping (``eng.ping()``), which returns only once the engine
    says it is ready -- a neural engine's model load, and any compile it does
    before ``readyok``, lands here, never on a move's bound. It is deliberately
    separate from the per-move bound. A startup timeout prints which bound fired
    and its flag, then re-raises the original exception.

    ⚑ The relaxed deadline MUST NOT outlive the warmup. ``SimpleEngine.timeout`` is set
    once at popen and re-read by EVERY later command, so leaving it raised would give the
    whole match -- every per-game ``analysis()``, every ``configure()``, and the ``quit()``
    calls in the teardown -- a multi-minute deadline instead of the finite backstop that
    exists to catch a wedged engine (a real failure mode on this box: WSL2 vmbus GPU
    wedges). So the timeout is raised ONLY across the warmup and restored immediately.

    An engine given no warmup never leaves the backstop at all.
    """
    # Each phase gets exactly its own bound (Codex on #1637): the start bound
    # covers the handshake, options and isready ping; the warmup bound only the
    # warmup; the backstop everything after.
    start_s = float(start_timeout_s)
    warm_s = max(_ENGINE_COMMAND_TIMEOUT_S, warmup_timeout_s) if nodes is not None else None
    say(f"[match]   command timeout: {start_s:.0f}s start"
        + (f", {warm_s:.0f}s warmup" if warm_s is not None else "")
        + f", {_ENGINE_COMMAND_TIMEOUT_S:.0f}s thereafter")
    phase = "start"
    # ONE wall-clock budget for the whole start: python-chess's timeout is per
    # command, so the handshake and the isready ping could each take the full
    # bound (a 2 s bound passed an engine that took 3 s). The isready ping gets
    # only what the handshake left (``configure`` waits for no answer).
    start_deadline = time.monotonic() + start_s
    try:
        eng = _open_engine(spec, timeout_s=start_s)
        try:
            try:
                if on_process is not None:
                    on_process(eng)
                _set_options(eng, opts)
                say(f"[match]   id={eng.id.get('name', '?')!r}")
                ping = getattr(eng, "ping", None)
                if callable(ping):  # a test double may not speak isready
                    started = time.monotonic()
                    eng.timeout = _start_budget_left_s(start_deadline, start_s)
                    ping()
                    say(f"[match]   ready after {time.monotonic() - started:.1f}s", flush=True)
                if warm_s is not None:
                    eng.timeout = warm_s
                    phase = "warmup"
                _warmup_engine(eng, nodes=nodes, label=label, timeout_s=warmup_timeout_s)
            finally:
                eng.timeout = _ENGINE_COMMAND_TIMEOUT_S
        except BaseException as exc:
            # Ownership transfers only on return; failed startup is ours to close.
            # A timed-out engine (the ping, the options or the warmup) is closed,
            # not quit: quit() would first wait out the 300 s backstop restored
            # above, so even a 1 s start bound took ~300 s to fail (Codex on #1637).
            with contextlib.suppress(Exception):
                _release_engine(eng, wedged=isinstance(exc, _TIMEOUT_ERRORS))
            raise
    except _TIMEOUT_ERRORS:
        # A python-chess timeout carries no message: name the bound and its flag.
        # The exception itself is re-raised unchanged.
        if phase == "start":
            hint = (f"no answer within --engine-start-timeout-s ({start_s:.0f}s) while "
                    "starting (uci handshake, options, isready ping; a neural engine "
                    "loads and compiles here before readyok). Raise "
                    "--engine-start-timeout-s for a slow cold start.")
        else:
            hint = (f"the off-clock warmup timed out (--warmup-timeout-s "
                    f"{float(warmup_timeout_s):.0f}s for the search, {warm_s:.0f}s per "
                    "command). Raise --warmup-timeout-s for an engine that compiles "
                    "on its first search.")
        print(f"[match] {label}: {hint}", file=sys.stderr, flush=True)
        raise
    return eng


def _start_budget_left_s(deadline: float, start_s: float) -> float:
    """What remains of the engine-start budget; a TimeoutError once it is spent."""
    left = deadline - time.monotonic()
    if left <= 0.0:
        raise TimeoutError(f"engine start used its whole {start_s:.1f}s budget")
    return left


def _quit_engine(eng: chess.engine.SimpleEngine) -> None:
    try:
        eng.quit()
    finally:
        # Force transport closure even when the graceful quit timed out.
        eng.close()


def _release_engine(eng: chess.engine.SimpleEngine, *, wedged: bool) -> None:
    """Quit a healthy engine; close (kill the transport of) one that stopped answering."""
    if wedged:
        with contextlib.suppress(Exception):
            eng.close()
        return
    _quit_engine(eng)


def _release_engines(engines: Sequence[chess.engine.SimpleEngine], *, wedged: set[int]) -> None:
    """Release every engine, in order, the later ones also when an earlier one's quit raises.

    ``wedged`` holds the ``id()`` of each engine that must be closed, never quit."""
    if not engines:
        return
    try:
        _release_engine(engines[0], wedged=id(engines[0]) in wedged)
    finally:
        _release_engines(engines[1:], wedged=wedged)


def match_events_path(game_log_path: Path) -> Path:
    """Sidecar of the game log for moves that ended a match unscored."""
    return game_log_path.with_name(game_log_path.name + ".events.jsonl")


def _append_event(path: Path, event: Mapping[str, Any]) -> None:
    from chess_anti_engine.utils.game_log import repair_truncated_tail

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        repair_truncated_tail(path)  # a torn line from a killed write must not fuse with this one
    with path.open("a") as fh:
        fh.write(json.dumps(dict(event), sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _recorded_bounds(game_log_path: Path) -> dict[str, Any] | None:
    """The execution bounds an existing log last ran under, or None if it never said.

    The header holds the first run's bounds and is not rewritten on resume, so a
    later ``bounds_changed`` event in the sidecar supersedes it.
    """
    bounds = read_game_log(game_log_path).info.get("bounds")
    events = match_events_path(game_log_path)
    if events.exists():
        for line in events.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                row = json.loads(line)
                if isinstance(row, dict) and row.get("kind") == "bounds_changed":
                    bounds = row.get("new")
    return dict(bounds) if isinstance(bounds, dict) else None


def _set_options(eng: chess.engine.SimpleEngine, opts: dict[str, str]) -> None:
    configured: dict[str, str | int | bool] = {}
    for k, v in opts.items():
        if k not in eng.options:
            raise ValueError(f"engine does not advertise requested UCI option {k!r}")
        option = eng.options[k]
        if option.type == "spin":
            configured[k] = int(v)
        elif option.type == "check":
            value = str(v).lower()
            if value not in ("1", "true", "yes", "0", "false", "no"):
                raise ValueError(f"invalid boolean UCI option {k}={v!r}")
            configured[k] = value in ("1", "true", "yes")
        else:
            configured[k] = v
    if configured:
        # Configuration errors abort startup; the caller closes the failed owner.
        eng.configure(configured)


def _open_syzygy_tablebase(path: str) -> chess.syzygy.Tablebase | None:
    dirs = [p.strip() for p in path.split(os.pathsep) if p.strip()]
    if not dirs:
        return None
    # Shared no-eviction constructor (see its docstring for the deadlock);
    # imported here so the script's import stays free of the compiled extension.
    from chess_anti_engine.tablebase import new_tablebase

    tablebase = new_tablebase()
    added = 0
    for directory in dirs:
        try:
            tablebase.add_directory(directory)
            added += 1
        except OSError:
            continue
    if added == 0:
        tablebase.close()
        return None
    return tablebase


def _syzygy_table_counts(tablebase: Any | None) -> tuple[int, int]:
    if tablebase is None:
        return 0, 0
    # python-chess exposes loaded Syzygy files through these table dictionaries;
    # there is no public coverage API, so validation depends on this layout.
    return len(getattr(tablebase, "wdl", ())), len(getattr(tablebase, "dtz", ()))


def _syzygy_max_pieces(tablebase: Any | None, kind: str) -> int:
    if tablebase is None:
        return 0
    tables = getattr(tablebase, kind, {})
    return max((len(str(material).replace("v", "")) for material in tables), default=0)


def _validate_syzygy_adjudicator(
    path: str,
    tablebase: Any | None,
    *,
    max_pieces: int,
) -> tuple[int, int, int, int]:
    if path and tablebase is None:
        raise SystemExit(f"could not open any Syzygy directories from {path!r}")
    wdl_count, dtz_count = _syzygy_table_counts(tablebase)
    if path and wdl_count == 0:
        raise SystemExit(
            f"Syzygy adjudication path {path!r} opened {dtz_count} DTZ tables "
            "but 0 WDL tables; adjudication requires WDL"
        )
    wdl_max = _syzygy_max_pieces(tablebase, "wdl")
    dtz_max = _syzygy_max_pieces(tablebase, "dtz")
    if path and wdl_max < max_pieces:
        raise SystemExit(
            f"Syzygy adjudication path {path!r} only has WDL up to {wdl_max} pieces; "
            f"requested adjudication up to {max_pieces}"
        )
    return wdl_count, dtz_count, wdl_max, dtz_max


#: The adjudication rule this driver applies, recorded in every game log's
#: settings (``match_game_log_settings``) so a ``--resume`` or a comparison can
#: never mix two rules. ``"none"`` when no adjudication path is set.
SYZYGY_ADJUDICATION_RULE = "rule50_match_v1"
#: What a log written before the key existed was adjudicated with: theoretical
#: WDL (cursed wins / blessed losses decisive, the halfmove clock ignored).
LEGACY_SYZYGY_ADJUDICATION_RULE = "theoretical_wdl"


def syzygy_adjudication_rule(adjudicate_path: str) -> str:
    return SYZYGY_ADJUDICATION_RULE if adjudicate_path else "none"


def _tb_adjudicate_result(
    board: chess.Board,
    tablebase: Any | None,
    *,
    max_pieces: int,
    draw_rule: str,
) -> str | None:
    """Tablebase result for a covered position under the 50-move rule, or None.

    ``draw_rule`` is the game's draw rule (#1604): the position's natural
    outcome under it takes precedence, so under ``threefold`` a merely
    claimable repetition is NOT adjudicated a draw. Required, so no caller can
    fall back to the claimable default silently.

    The ONE strict rule (``tablebase.rule50_match_status``, also used by
    ``arena_standard.py`` and strict selfplay), not a copy: a cursed win or
    blessed loss (WDL +-1) is a draw; a win or loss (WDL +-2) is decisive only
    at a reset halfmove clock -- at a positive clock even a short DTZ cannot
    rule out a threefold claim against earlier history, so the game plays on.
    Where the strict rule raises (a missing WDL or DTZ table, or WDL and DTZ
    that disagree) this returns None and the game plays on: no result is ever
    taken from a probe the strict rule refuses.
    """
    if tablebase is None:
        return None
    if chess.popcount(board.occupied) > max_pieces or board.castling_rights:
        return None
    # Imported only past the guards: with adjudication off this helper still
    # runs every ply, and the tablebase module loads native extensions.
    from chess_anti_engine.tablebase import MatchTablebaseError, rule50_match_status

    try:
        status = rule50_match_status(board, tablebase, max_pieces=max_pieces, draw_rule=draw_rule)
    except MatchTablebaseError:
        return None
    if status is None:
        return None
    if status == 2:
        return "1/2-1/2"
    white_wins = (status == 1) == (board.turn == chess.WHITE)
    return "1-0" if white_wins else "0-1"


def _warmup_engine(
    eng: chess.engine.SimpleEngine,
    *,
    nodes: int | None,
    label: str,
    timeout_s: float = _WARMUP_TIMEOUT_S,
) -> None:
    if nodes is None:
        return
    print(f"[match] warming {label}: {nodes} nodes (off-clock)", flush=True)
    started = time.monotonic()
    # Generous timeout: an engine that compiles on its first search (max-autotune;
    # the 512x16 net compiles in >300s cold) pays it here, so the deadline is a
    # flag — the node-derived deadline would cancel the compile and crash. An
    # engine that compiles before readyok (DeepFin) already did so at open.
    result = _play_node_limited(eng, chess.Board(), nodes=nodes, timeout_s=timeout_s)
    elapsed = time.monotonic() - started
    info = result.info
    if "illegal_bestmove" in info:
        # Off the board: nobody forfeits a warmup, so it stays a startup failure.
        raise chess.engine.EngineError(
            f"{label} warmup answered an illegal bestmove {info['illegal_bestmove']!r}"
        )
    nodes_seen = _info_int(info.get("nodes"))
    print(
        f"[match] warmed {label}: move={result.move} elapsed={elapsed:.1f}s "
        f"nodes={nodes_seen if nodes_seen is not None else '?'}",
        flush=True,
    )


def _play_node_limited(
    eng: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    nodes: int,
    game: object = None,
    timeout_s: float | None = None,
) -> MoveResult:
    # timeout_s overrides the node-derived deadline — used by the off-clock warmup,
    # whose first search may pay a long one-time torch.compile that the default
    # _node_timeout_s(nodes) would prematurely cancel (then crash on the late readyok).
    eff_timeout = _node_timeout_s(nodes) if timeout_s is None else float(timeout_s)
    with _refused_bestmoves(eng) as refused:
        return _play_node_limited_inner(
            eng, board, nodes=nodes, game=game, eff_timeout=eff_timeout, refused=refused,
        )


@contextlib.contextmanager
def _refused_bestmoves(eng: Any):
    """Collect the bestmoves python-chess refuses during one analysis.

    ⚑ In ANALYSIS mode python-chess parses ``bestmove`` before it finishes the
    analysis handle, so an illegal one raises inside the protocol, is handed to
    the event loop's exception handler, and the handle is never finished:
    ``analysis.wait()`` blocks forever. The refusal is only observable at the
    loop's exception handler, so it is captured there for the duration of the
    search. A test double without a python-chess event loop yields a list that
    stays empty.
    """
    refused: list[chess.engine.EngineError] = []
    loop = getattr(getattr(eng, "protocol", None), "loop", None)
    if loop is None:
        yield refused
        return
    previous = loop.get_exception_handler()

    def capture(lp: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, chess.engine.EngineError) and _illegal_bestmove(exc) is not None:
            refused.append(exc)
            return
        if previous is not None:
            previous(lp, context)
        else:
            lp.default_exception_handler(context)

    loop.set_exception_handler(capture)
    try:
        yield refused
    finally:
        loop.set_exception_handler(previous)


def _await_bestmove(
    eng: Any,
    analysis: Any,
    *,
    refused: list[chess.engine.EngineError],
    timeout_s: float,
) -> Any:
    """``analysis.wait()`` that returns a refused bestmove instead of hanging."""
    inner = getattr(analysis, "inner", None)
    loop = getattr(getattr(eng, "protocol", None), "loop", None)
    if inner is None or loop is None:
        return analysis.wait()
    future = asyncio.run_coroutine_threadsafe(inner.wait(), loop)
    end = time.monotonic() + timeout_s
    while True:
        try:
            return future.result(timeout=0.02)
        except concurrent.futures.TimeoutError:
            if refused:
                future.cancel()
                raise refused[0] from None
            if time.monotonic() >= end:
                future.cancel()
                raise TimeoutError(
                    f"engine sent no bestmove within {timeout_s:.1f}s of stop"
                ) from None


def _take_last_string(analysis: Any, info: dict[str, Any]) -> None:
    """Put the last ``info string`` of a finished analysis into ``info``."""
    string = getattr(analysis, "info", {}).get("string")
    if string is not None:
        info["string"] = string


def _play_node_limited_inner(
    eng: chess.engine.SimpleEngine,
    board: chess.Board,
    *,
    nodes: int,
    game: object,
    eff_timeout: float,
    refused: list[chess.engine.EngineError],
) -> MoveResult:
    analysis = eng.analysis(board, chess.engine.Limit(), game=game, info=chess.engine.INFO_ALL)
    deadline = time.monotonic() + eff_timeout
    latest_info: dict[str, Any] = {}
    nodes_seen = 0
    try:
        while True:
            if refused:
                # The engine answered on its own, illegally; nothing more comes.
                break
            if not analysis.would_block():
                try:
                    info = analysis.get()
                except chess.engine.AnalysisComplete:
                    break
                latest_info.update(info)
                with contextlib.suppress(TypeError, ValueError):
                    nodes_seen = max(nodes_seen, int(info.get("nodes", 0)))
                if nodes_seen >= nodes:
                    analysis.stop()
                    break
            elif time.monotonic() >= deadline:
                analysis.stop()
                raise TimeoutError(
                    f"engine did not report {nodes} nodes within {eff_timeout:.1f}s "
                    f"while externally enforcing nodes (last nodes={nodes_seen}); "
                    "use native go nodes or a smaller enforced budget for slow engines"
                )
            else:
                time.sleep(0.005)
        try:
            best: Any = _await_bestmove(
                eng, analysis, refused=refused,
                timeout_s=max(0.0, deadline - time.monotonic()) + _BESTMOVE_AFTER_STOP_S,
            )
        except chess.engine.EngineError as exc:
            illegal = _illegal_bestmove(exc)
            if illegal is None:
                raise
            _take_last_string(analysis, latest_info)
            return MoveResult(None, {**latest_info, "illegal_bestmove": illegal})
        # ⚑ The engine keeps searching between our ``stop`` and its
        # ``bestmove`` (a chunked neural search finishes its chunk; an
        # alpha-beta engine only reports nodes at iteration boundaries), and
        # the info lines it sends in that window never pass through the loop
        # above. ``analysis.info`` aggregates every line up to ``bestmove``,
        # so the recorded count is what the move actually searched, not the
        # first report that crossed the budget; the same holds for the last
        # ``info string``, which an engine may send just before ``bestmove``.
        with contextlib.suppress(TypeError, ValueError):
            nodes_seen = max(nodes_seen, int(getattr(analysis, "info", {}).get("nodes", 0)))
        _take_last_string(analysis, latest_info)
    finally:
        with contextlib.suppress(chess.engine.EngineError):
            analysis.stop()
    if nodes_seen:
        latest_info["nodes"] = nodes_seen
    # ``bestmove (none)`` / ``0000`` is the engine's answer and forfeits, as it
    # does under native ``go``; the last PV move is NOT substituted for it.
    return MoveResult(best.move, latest_info)


def _illegal_bestmove(exc: chess.engine.EngineError) -> str | None:
    """The offending token when ``exc`` is python-chess refusing a bestmove.

    python-chess parses ``bestmove`` with ``board.push_uci`` and re-raises the
    resulting ``IllegalMoveError`` / ``InvalidMoveError`` (both ``ValueError``)
    as ``EngineError(err)``. Every other ``EngineError`` (a dead pipe, a
    protocol state error) is not the engine choosing a move, and returns None.
    """
    cause = exc.args[0] if exc.args else None
    if not isinstance(cause, ValueError):
        return None
    match = re.search(r"'([^']*)'", str(cause))
    return match.group(1) if match else str(cause)


class EngineNoBestmove(TimeoutError):
    """An engine sent no ``bestmove`` before the harness's deadline."""


class EngineResetTimeout(TimeoutError):
    """An engine did not answer ``isready`` after ``ucinewgame`` in time: a START
    failure (it never got to search), not a move-time loss."""

    def __init__(self, message: str, *, elapsed_s: float) -> None:
        super().__init__(message)
        self.elapsed_s = elapsed_s


def _reset_for_game(eng: Any, game: object, *, timeout_s: float) -> bool:
    """Send python-chess's per-game reset ourselves, under the START bound.

    python-chess sends ``ucinewgame`` + ``isready`` inside the first ``play`` /
    ``analysis`` of a new ``game``, under ``SimpleEngine.timeout`` (the 300 s
    backstop) and before the enforced-nodes deadline starts, so a slow reset
    was bounded by neither ``--engine-start-timeout-s`` nor the move's bound.
    Same condition and the same two commands, here; python-chess then sees the
    game as current and sends neither again. Off the clock: the reset is not
    charged to the mover. Returns True when a reset was sent; False for an
    unchanged game or a test double without a python-chess UCI protocol.
    """
    protocol = getattr(eng, "protocol", None)
    if not isinstance(protocol, chess.engine.UciProtocol):
        return False
    if not (protocol.first_game or protocol.game != game):
        return False

    async def reset() -> None:
        protocol.game = game
        protocol._ucinewgame()
        await protocol.ping()

    started = time.monotonic()
    future = asyncio.run_coroutine_threadsafe(
        asyncio.wait_for(reset(), timeout_s), protocol.loop,
    )
    try:
        future.result()
    except (asyncio.TimeoutError, concurrent.futures.TimeoutError):
        raise EngineResetTimeout(
            f"engine did not answer isready within {timeout_s:.1f}s of ucinewgame",
            elapsed_s=time.monotonic() - started,
        ) from None
    except chess.engine.EngineTerminatedError as exc:
        exc.elapsed_s = time.monotonic() - started  # pyright: ignore[reportAttributeAccessIssue]
        raise
    return True


def _play_bounded(
    eng: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    *,
    game: object,
    deadline_s: float,
) -> chess.engine.PlayResult:
    """``eng.play`` with a deadline python-chess does not apply itself.

    ⚑ ``SimpleEngine.play`` times out only when ``limit.time`` is set
    (``_timeout_for``); a clock or ``go nodes`` move waits for ``bestmove``
    forever, so one hung engine blocked a match indefinitely. Same coroutine,
    same event loop, with ``asyncio.wait_for`` bounding it.
    """
    protocol = getattr(eng, "protocol", None)
    if protocol is None:  # a test double without a python-chess transport
        return eng.play(board, limit, game=game, info=chess.engine.INFO_ALL)
    coro = asyncio.wait_for(
        protocol.play(board, limit, game=game, info=chess.engine.INFO_ALL), deadline_s,
    )
    future = asyncio.run_coroutine_threadsafe(coro, protocol.loop)
    try:
        return future.result()
    except asyncio.TimeoutError as exc:  # distinct from TimeoutError on 3.10
        raise EngineNoBestmove(
            f"engine sent no bestmove within {deadline_s:.1f}s"
        ) from exc


def _play_move(
    eng: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    *,
    enforce_nodes: bool,
    game: object = None,
    deadline_s: float | None = None,
) -> MoveResult:
    if enforce_nodes and limit.nodes is not None:
        return _play_node_limited(
            eng, board, nodes=int(limit.nodes), game=game, timeout_s=deadline_s,
        )
    try:
        if deadline_s is None:
            result = eng.play(board, limit, game=game, info=chess.engine.INFO_ALL)
        else:
            result = _play_bounded(eng, board, limit, game=game, deadline_s=deadline_s)
    except chess.engine.EngineError as exc:
        # An illegal bestmove is the engine's move, and it loses the game
        # (``play_one_game``'s illegal_or_null branch). Raising instead aborted
        # the whole match and left the game to be replayed on --resume, which
        # erases the forfeit whenever the replay happens not to repeat it.
        illegal = _illegal_bestmove(exc)
        if illegal is None:
            raise
        return MoveResult(None, {"illegal_bestmove": illegal})
    return MoveResult(result.move, dict(result.info))


class MatchAborted(RuntimeError):
    """A move ended without a usable answer; the match stops UNSCORED.

    ``event`` carries the state either policy needs later (forfeit for the
    engine to move, or replay of the game): who was to move, the position
    with its history, the clocks and the deadline. Which policy applies is the
    owner's decision; this harness applies neither and scores nothing, as it
    always has. A GPU wedge on our side must not be silently scored as a loss.
    """

    def __init__(self, event: dict[str, Any]) -> None:
        super().__init__(f"{event['kind']}: {event['error']}")
        self.event = event


def _abort_event(
    exc: BaseException,
    *,
    board: chess.Board,
    initial: chess.Board,
    moves: Sequence[chess.Move],
    elapsed_s: float,
    deadline_s: float | None,
    clock_mode: bool,
    white_clock_s: float | None,
    black_clock_s: float | None,
) -> dict[str, Any]:
    if isinstance(exc, chess.engine.EngineTerminatedError):
        kind = "engine_terminated"
    elif isinstance(exc, EngineResetTimeout):
        kind = "engine_start_timeout"
    elif isinstance(exc, EngineNoBestmove):
        kind = "no_bestmove_before_deadline"
    else:
        kind = "timeout"
    mover_white = board.turn == chess.WHITE
    root_fen, opening_uci = _opening_identity(initial)
    return {
        "kind": kind,
        "error": str(exc) or type(exc).__name__,
        "policy_applied": "abort_unscored",
        "mover_color": "W" if mover_white else "B",
        "ply": len(moves) + 1,
        "fen": board.fen(),
        "opening_root_fen": root_fen,
        "opening_uci": opening_uci,
        "moves_uci": [m.uci() for m in moves],
        "elapsed_s": round(elapsed_s, 3),
        "deadline_s": None if deadline_s is None else round(deadline_s, 3),
        "white_clock_before_s": white_clock_s,
        "black_clock_before_s": black_clock_s,
        # What a forfeit policy WOULD score, so it can be applied later without
        # replaying anything. Not applied here.
        # A START failure is never a time loss: the engine never got the move.
        "failure_phase": "engine_start" if kind == "engine_start_timeout" else "move",
        "result_if_mover_forfeits": (
            _clock_forfeit_result(board) if clock_mode and kind != "engine_start_timeout"
            else ("0-1" if mover_white else "1-0")
        ),
    }


def _clock_forfeit_result(board: chess.Board) -> str:
    """Adjudicate a flag on the pre-move board using conservative material rules."""
    if board.has_insufficient_material(not board.turn):
        return "1/2-1/2"
    return "0-1" if board.turn == chess.WHITE else "1-0"


def play_one_game(
    eng_w: chess.engine.SimpleEngine,
    eng_b: chess.engine.SimpleEngine,
    *,
    limit_w: chess.engine.Limit,
    limit_b: chess.engine.Limit,
    enforce_nodes_w: bool,
    enforce_nodes_b: bool,
    clock_base_w_ms: int | None = None,
    clock_base_b_ms: int | None = None,
    clock_inc_w_ms: int = 0,
    clock_inc_b_ms: int = 0,
    clock_grace_ms: int = 0,
    max_plies: int,
    start_board: chess.Board | None = None,
    preserve_opening_history: bool = False,
    move_callback: Callable[[MoveRecord], None] | None = None,
    syzygy_adjudicator: Any | None = None,
    syzygy_adjudicate_max_pieces: int = 7,
    game: object = None,
    draw_rule: str = DEFAULT_DRAW_RULE,
    move_timeout_s: float | None = None,
    move_timeout_margin_s: float = _MOVE_TIMEOUT_MARGIN_S,
    first_move_allowance_s: float = _ENGINE_START_TIMEOUT_S,
    reset_timeout_s: float = _ENGINE_START_TIMEOUT_S,
) -> GameRecord:
    """Play one game. Result string is in {"1-0","0-1","1/2-1/2"}.

    ``draw_rule`` is the game-end draw rule (``DRAW_RULES``; #1604).

    ``game`` is the python-chess game identifier: a new value triggers
    ``ucinewgame`` on both engines, so hash/tree state doesn't leak between
    games of a match.
    """
    # External matches opt in below. Legacy arena matched_time records remain
    # FEN-only until their separate resume/readout contract supports histories.
    draw_rule = validate_draw_rule(draw_rule)
    board = chess.Board() if start_board is None else start_board.copy(stack=preserve_opening_history)
    initial = board.copy(stack=preserve_opening_history)
    clock_mode = clock_base_w_ms is not None or clock_base_b_ms is not None
    if clock_mode and (clock_base_w_ms is None or clock_base_b_ms is None):
        raise ValueError("clock mode requires both white and black base times")
    white_clock_s = 0.0 if clock_base_w_ms is None else clock_base_w_ms / 1000.0
    black_clock_s = 0.0 if clock_base_b_ms is None else clock_base_b_ms / 1000.0
    white_inc_s = max(0, int(clock_inc_w_ms)) / 1000.0
    black_inc_s = max(0, int(clock_inc_b_ms)) / 1000.0
    # Grace buffer: tolerate a small per-move overrun (e.g. GPU/IPC jitter) instead
    # of forfeiting the instant the clock dips below zero. The overrun is NOT
    # forgiven — the clock is left negative and the increment is added on top, so
    # the debt carries into (is subtracted from) the next move. Forfeit only if a
    # move drives the clock past -grace.
    clock_grace_s = max(0, int(clock_grace_ms)) / 1000.0
    plies = 0
    moves: list[chess.Move] = []
    move_records: list[MoveRecord] = []
    moved: set[chess.Color] = set()  # colours whose engine has had its first move
    while not is_game_over_for_rule(board, draw_rule) and plies < max_plies:
        tb_result = _tb_adjudicate_result(
            board,
            syzygy_adjudicator,
            max_pieces=syzygy_adjudicate_max_pieces,
            draw_rule=draw_rule,
        )
        if tb_result is not None:
            return GameRecord(tb_result, plies, initial, tuple(moves), tuple(move_records), "syzygy")
        white_to_move = board.turn == chess.WHITE
        eng = eng_w if white_to_move else eng_b
        white_before = white_clock_s if clock_mode else None
        black_before = black_clock_s if clock_mode else None
        if clock_mode:
            limit = _clock_limit(
                white_clock_s=white_clock_s,
                black_clock_s=black_clock_s,
                white_inc_s=white_inc_s,
                black_inc_s=black_inc_s,
            )
            enforce_nodes = False
        else:
            limit = limit_w if white_to_move else limit_b
            enforce_nodes = enforce_nodes_w if white_to_move else enforce_nodes_b
        first_move = board.turn not in moved
        deadline_s = _move_deadline_s(
            limit=limit, clock_mode=clock_mode,
            own_clock_s=white_clock_s if white_to_move else black_clock_s,
            clock_grace_s=clock_grace_s, enforce_nodes=enforce_nodes,
            move_timeout_s=move_timeout_s, margin_s=move_timeout_margin_s,
            first_move_allowance_s=first_move_allowance_s if first_move else 0.0,
        )
        moved.add(board.turn)
        if first_move:
            # No clock read unless a reset is actually sent (off the clock).
            try:
                _reset_for_game(eng, game, timeout_s=reset_timeout_s)
            except (*_TIMEOUT_ERRORS, chess.engine.EngineTerminatedError) as exc:
                raise MatchAborted(_abort_event(
                    exc, board=board, initial=initial, moves=moves,
                    elapsed_s=float(getattr(exc, "elapsed_s", 0.0)), deadline_s=reset_timeout_s,
                    clock_mode=clock_mode,
                    white_clock_s=white_clock_s if clock_mode else None,
                    black_clock_s=black_clock_s if clock_mode else None,
                )) from exc
        started = time.monotonic()
        try:
            move_result = _play_move(
                eng, board, limit, enforce_nodes=enforce_nodes, game=game,
                deadline_s=deadline_s,
            )
        # _TIMEOUT_ERRORS, not the builtin alone: a movetime move is bounded by
        # python-chess itself, whose timeout is asyncio.TimeoutError -- its own
        # class on 3.10, so it escaped the abort handling there.
        except (*_TIMEOUT_ERRORS, chess.engine.EngineTerminatedError) as exc:
            raise MatchAborted(_abort_event(
                exc, board=board, initial=initial, moves=moves,
                elapsed_s=time.monotonic() - started, deadline_s=deadline_s,
                clock_mode=clock_mode,
                white_clock_s=white_clock_s if clock_mode else None,
                black_clock_s=black_clock_s if clock_mode else None,
            )) from exc
        elapsed_s = time.monotonic() - started
        move = move_result.move
        info = move_result.info

        def append_move_record(
            move_uci: str,
            *,
            white_after_s: float | None,
            black_after_s: float | None,
            # loop values bound at definition time (called same-iteration only;
            # defaults make that explicit and B023-safe)
            _ply: int = plies + 1,
            _color: str = "W" if white_to_move else "B",
            _elapsed_s: float = elapsed_s,
            _info: dict = info,
            _white_before: float | None = white_before,
            _black_before: float | None = black_before,
        ) -> None:
            move_record = MoveRecord(
                ply=_ply,
                color=_color,
                move=move_uci,
                elapsed_s=_elapsed_s,
                nodes=_info_int(_info.get("nodes")),
                engine_time_s=_info_float(_info.get("time")),
                score_cp=_score_cp(_info.get("score")),
                white_clock_before_s=_white_before,
                black_clock_before_s=_black_before,
                white_clock_after_s=white_after_s,
                black_clock_after_s=black_after_s,
                info_string=None if _info.get("string") is None else str(_info["string"]),
            )
            move_records.append(move_record)
            if move_callback is not None:
                move_callback(move_record)

        if move is None or move not in board.legal_moves:
            append_move_record(
                str(info.get("illegal_bestmove", "0000")) if move is None else move.uci(),
                white_after_s=white_clock_s if clock_mode else None,
                black_after_s=black_clock_s if clock_mode else None,
            )
            return GameRecord(
                result="0-1" if white_to_move else "1-0",
                plies=plies,
                start_board=initial,
                moves=tuple(moves),
                move_records=tuple(move_records),
                termination="illegal_or_null",
            )
        if clock_mode:
            if white_to_move:
                white_clock_s -= elapsed_s
                if white_clock_s < -clock_grace_s:
                    append_move_record(
                        move.uci(),
                        white_after_s=white_clock_s,
                        black_after_s=black_clock_s,
                    )
                    return GameRecord(
                        _clock_forfeit_result(board), plies, initial, tuple(moves), tuple(move_records), "time"
                    )
                white_clock_s += white_inc_s
            else:
                black_clock_s -= elapsed_s
                if black_clock_s < -clock_grace_s:
                    append_move_record(
                        move.uci(),
                        white_after_s=white_clock_s,
                        black_after_s=black_clock_s,
                    )
                    return GameRecord(
                        _clock_forfeit_result(board), plies, initial, tuple(moves), tuple(move_records), "time"
                    )
                black_clock_s += black_inc_s
        append_move_record(
            move.uci(),
            white_after_s=white_clock_s if clock_mode else None,
            black_after_s=black_clock_s if clock_mode else None,
        )
        moves.append(move)
        board.push(move)
        plies += 1
    if is_game_over_for_rule(board, draw_rule):
        return GameRecord(result_for_rule(board, draw_rule), plies, initial, tuple(moves), tuple(move_records))
    return GameRecord("1/2-1/2", plies, initial, tuple(moves), tuple(move_records), "max_plies")


def _play_one_pairing(
    *,
    white: EngineSide,
    black: EngineSide,
    max_plies: int,
    start_board: chess.Board,
    move_callback: Callable[[MoveRecord], None] | None,
    syzygy_adjudicator: Any | None,
    syzygy_adjudicate_max_pieces: int,
    clock_grace_ms: int = 0,
    game: object = None,
    move_timeout_s: float | None = None,
    move_timeout_margin_s: float = _MOVE_TIMEOUT_MARGIN_S,
    first_move_allowance_s: float = _ENGINE_START_TIMEOUT_S,
    reset_timeout_s: float = _ENGINE_START_TIMEOUT_S,
    **rule_kwargs: Any,
) -> GameRecord:
    """``rule_kwargs`` reach ``play_one_game`` unchanged (e.g. a game-end
    ``draw_rule`` where this version's ``play_one_game`` takes one)."""
    return play_one_game(
        white.engine,
        black.engine,
        limit_w=_side_limit_for(white),
        limit_b=_side_limit_for(black),
        enforce_nodes_w=white.enforce_nodes,
        enforce_nodes_b=black.enforce_nodes,
        clock_base_w_ms=white.clock_base_ms,
        clock_base_b_ms=black.clock_base_ms,
        clock_inc_w_ms=white.clock_inc_ms,
        clock_inc_b_ms=black.clock_inc_ms,
        clock_grace_ms=clock_grace_ms,
        max_plies=max_plies,
        start_board=start_board,
        preserve_opening_history=True,
        move_callback=move_callback,
        syzygy_adjudicator=syzygy_adjudicator,
        syzygy_adjudicate_max_pieces=syzygy_adjudicate_max_pieces,
        game=game,
        move_timeout_s=move_timeout_s,
        move_timeout_margin_s=move_timeout_margin_s,
        first_move_allowance_s=first_move_allowance_s,
        reset_timeout_s=reset_timeout_s,
        **rule_kwargs,
    )


def _game_rule_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Game-rule options the CLI defines, passed through only when present."""
    return {k: getattr(args, k) for k in ("draw_rule",) if hasattr(args, k)}


def _write_pgn_game(
    fh,
    *,
    record: GameRecord,
    event: str,
    white_name: str,
    black_name: str,
    round_name: str,
    draw_rule: str,
) -> None:
    """One game as PGN. ``draw_rule`` is the game-end rule it was played under
    (#1604): tagged ``DrawRule`` when not the legacy rule, as ``arena_standard``
    tags its PGNs, so a pooled reader (``ordo_pooled_fit``, which reads an
    absent tag as ``claimable``) never mixes a threefold match with banked
    claimable games. Required, so no caller can write an untagged threefold game."""
    draw_rule = validate_draw_rule(draw_rule)
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["Round"] = round_name
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = record.result
    game.headers["Termination"] = record.termination
    if draw_rule != LEGACY_DRAW_RULE:
        game.headers["DrawRule"] = draw_rule
    root = record.start_board.root()
    if root.fen() != chess.Board().fen():
        game.setup(root)
    if record.start_board.move_stack:
        game.headers["OpeningPlyCount"] = str(len(record.start_board.move_stack))
    node = game
    for move in (*record.start_board.move_stack, *record.moves):
        node = node.add_variation(move)
    print(game, file=fh, end="\n\n")


# What a recorded node count means. Under --enforce-nodes it is everything the
# engine searched up to its bestmove, INCLUDING the search between our ``stop``
# and its answer (before this marker: the first report that crossed the budget).
# Under native ``go nodes`` it is the engine's own last report. Stamped on every
# moves-CSV row, in each game-log row, and (with enforcement) in the settings
# fingerprint, so a resume cannot mix the two meanings unnoticed.
NODE_ACCOUNTING_ENFORCED = "post_stop_v1"
NODE_ACCOUNTING_NATIVE = "engine_reported"

# How a clock match charges time. Since this marker the per-game reset
# (``ucinewgame`` + ``isready``, ``_reset_for_game``) runs OFF the clock under
# the start bound; before it, python-chess sent the reset inside the first
# move and the mover's clock paid for it, so a slow reset could flag. Stamped
# in the settings fingerprint of clock matches only, so a resume cannot mix
# games scored under the two rules (Codex on #1637).
CLOCK_ACCOUNTING = "reset_off_clock_v1"

MOVE_LOG_FIELDS = (
    "game", "opening", "ply", "color", "engine", "move", "elapsed_s", "nodes",
    "node_accounting", "engine_time_s", "score_cp_white",
    "white_clock_before_s", "black_clock_before_s",
    "white_clock_after_s", "black_clock_after_s",
)


def _node_accounting(enforced: bool) -> str:
    return NODE_ACCOUNTING_ENFORCED if enforced else NODE_ACCOUNTING_NATIVE


def _refuse_mixed_move_log(path: Path | None, *, resuming: bool) -> None:
    """A resumed moves CSV must carry this version's columns, or rows of two
    node-accounting meanings (and two column sets) would share one file."""
    if path is None or not resuming or not path.exists() or path.stat().st_size == 0:
        return
    with path.open(newline="") as fh:
        header = next(csv.reader(fh), [])
    if tuple(header) != MOVE_LOG_FIELDS:
        raise SystemExit(
            f"--resume: {path} has columns {header}, not this version's "
            f"{list(MOVE_LOG_FIELDS)} (node counts before `node_accounting` "
            "stopped at the budget report under --enforce-nodes). Point "
            "--move-log-out at a new file."
        )


def _seat_nodes(record: GameRecord, *, a_is_white: bool) -> tuple[list[int | None], list[int | None]]:
    """Realised nodes per move for seat A and seat B, in move order."""
    nodes_a: list[int | None] = []
    nodes_b: list[int | None] = []
    for move in record.move_records:
        (nodes_a if (move.color == "W") == a_is_white else nodes_b).append(move.nodes)
    return nodes_a, nodes_b


def _realised_nodes_line(
    seat: str, label: str, nodes: Sequence[int], *, declared: int | None, enforced: bool,
) -> str | None:
    if not nodes:
        return None
    ordered = sorted(nodes)
    median = ordered[len(ordered) // 2] if len(ordered) % 2 else (
        (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2
    )
    line = (
        f"  Realised nodes {seat} ({label}): median {median:.0f} mean "
        f"{sum(ordered) / len(ordered):.0f} max {ordered[-1]} over {len(ordered)} moves"
    )
    if declared is not None:
        line += f" (declared {declared}, x{median / declared:.2f}"
        line += ", ENFORCED externally: searched past the budget)" if enforced else ", native)"
    return line


def _write_move_record(
    writer: csv.DictWriter,
    *,
    game_index: int,
    a_is_white: bool,
    label_a: str,
    label_b: str,
    opening_index: int,
    move: MoveRecord,
    enforced_a: bool = False,
    enforced_b: bool = False,
) -> None:
    mover_is_a = (move.color == "W") == a_is_white
    engine = label_a if mover_is_a else label_b
    writer.writerow({
        "game": game_index,
        "opening": opening_index,
        "ply": move.ply,
        "color": move.color,
        "engine": engine,
        "move": move.move,
        "elapsed_s": f"{move.elapsed_s:.6f}",
        "nodes": "" if move.nodes is None else move.nodes,
        "node_accounting": _node_accounting(enforced_a if mover_is_a else enforced_b),
        "engine_time_s": "" if move.engine_time_s is None else f"{move.engine_time_s:.6f}",
        "score_cp_white": "" if move.score_cp is None else move.score_cp,
        "white_clock_before_s": "" if move.white_clock_before_s is None else f"{move.white_clock_before_s:.6f}",
        "black_clock_before_s": "" if move.black_clock_before_s is None else f"{move.black_clock_before_s:.6f}",
        "white_clock_after_s": "" if move.white_clock_after_s is None else f"{move.white_clock_after_s:.6f}",
        "black_clock_after_s": "" if move.black_clock_after_s is None else f"{move.black_clock_after_s:.6f}",
    })


# ---------------------------------------------------------------------------
# Crash-resilient game log + resume
# ---------------------------------------------------------------------------
#
# One flushed JSONL record per FINISHED game, so a crash (CUDA OOM, an engine
# dying, `timeout -k`) loses at most the game in flight instead of the whole
# match, and --resume replays only what did not finish.
#
# The schedule needs no seed to be reproducible: game ``i`` is played by
# ``a_is_white = (i % 2 == 0)`` from ``openings[(i // 2) % len(openings)]``,
# both pure functions of ``i`` and the opening file. There is no RNG in this
# driver at all, so "same settings" is the whole of "same schedule" — and
# ``load_match_resume`` re-derives the colour and the opening for every
# recorded game and refuses if either disagrees, rather than trusting that.


def _game_schedule(index: int, openings: Sequence[chess.Board]) -> tuple[bool, int]:
    """``(a_is_white, opening_index)`` for game ``index`` — the whole schedule."""
    return (index % 2 == 0), (index // 2) % len(openings)


def match_game_log_settings(
    args: argparse.Namespace,
    *,
    time_ms_a: int,
    time_ms_b: int,
    nodes_a: int | None,
    nodes_b: int | None,
    clock_base_a: int | None,
    clock_base_b: int | None,
    clock_inc_a: int,
    clock_inc_b: int,
    enforce_nodes_a: bool,
    enforce_nodes_b: bool,
    warmup_nodes_a: int | None,
    warmup_nodes_b: int | None,
    opts_a: dict[str, str],
    opts_b: dict[str, str],
    openings: Sequence[chess.Board],
) -> dict[str, Any]:
    """The settings a --resume must MATCH: both engines and both budgets.

    Everything here changes what the games ARE. ``--pgn-out`` /
    ``--move-log-out`` / ``--games-out`` are output paths and are excluded.
    """
    settings: dict[str, Any] = {
        "engine_a": args.engine_a,
        "engine_b": args.engine_b,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "games": int(args.games),
        "time_ms_a": int(time_ms_a),
        "time_ms_b": int(time_ms_b),
        "nodes_a": None if nodes_a is None else int(nodes_a),
        "nodes_b": None if nodes_b is None else int(nodes_b),
        "clock_base_ms_a": None if clock_base_a is None else int(clock_base_a),
        "clock_base_ms_b": None if clock_base_b is None else int(clock_base_b),
        "clock_inc_ms_a": int(clock_inc_a),
        "clock_inc_ms_b": int(clock_inc_b),
        "clock_grace_ms": int(args.clock_grace_ms),
        "enforce_nodes_a": bool(enforce_nodes_a),
        "enforce_nodes_b": bool(enforce_nodes_b),
        "warmup_nodes_a": None if warmup_nodes_a is None else int(warmup_nodes_a),
        "warmup_nodes_b": None if warmup_nodes_b is None else int(warmup_nodes_b),
        "max_plies": int(args.max_plies),
        "openings": "" if args.openings is None else str(args.openings),
        "openings_limit": (
            None if args.openings_limit is None else int(args.openings_limit)
        ),
        "openings_offset": int(args.openings_offset),
        "opening_history_version": 1,
        "opening_panel_sha256": _opening_panel_digest(openings),
        "options_a": dict(opts_a),
        "options_b": dict(opts_b),
        "syzygy_adjudicate_path": args.syzygy_adjudicate_path,
        "syzygy_adjudicate_max_pieces": int(args.syzygy_adjudicate_max_pieces),
        # The rule, not just the tables: a log adjudicated under another rule
        # must not be resumed or compared as the same match.
        "syzygy_adjudication_rule": syzygy_adjudication_rule(args.syzygy_adjudicate_path),
        # Added only when not the legacy rule, so a log written before the
        # field (= claimable) resumes under --draw-rule claimable unchanged and
        # is refused under any other rule (#1604).
        **({} if args.draw_rule == LEGACY_DRAW_RULE else {"draw_rule": args.draw_rule}),
    }
    if enforce_nodes_a or enforce_nodes_b:
        # Only with enforcement, so a native-budget match keeps its fingerprint;
        # an enforced log from before the post-stop accounting cannot resume.
        settings["node_accounting"] = NODE_ACCOUNTING_ENFORCED
    if clock_base_a is not None or clock_base_b is not None:
        # Only on a clock, so every other match keeps its fingerprint; a clock
        # log from before the off-clock reset cannot resume.
        settings["clock_accounting"] = CLOCK_ACCOUNTING
    if getattr(args, "slots", 1) > 1:
        # Only with several slots, so every one-slot log keeps its fingerprint. The
        # moves do not depend on it; the log's reader has 2N engines to check.
        settings["slots"] = int(args.slots)
    return settings


def resolve_game_log_path(args: argparse.Namespace, *, fingerprint: str) -> Path:
    """Where this match's per-game log lives.

    ``--games-out`` wins. Otherwise it rides ``--pgn-out``, which is already a
    per-run path (it is opened ``"w"``, i.e. every caller gives each match its
    own). With neither, fall back to a fingerprinted name under
    ``runs/match_games/`` so two different matches cannot share a log.
    """
    if args.games_out is not None:
        return Path(args.games_out)
    if args.pgn_out is not None:
        pgn = Path(args.pgn_out)
        return pgn.with_name(pgn.stem + ".games.jsonl")
    return default_game_log_path(
        DEFAULT_GAME_LOG_DIR,
        label=f"{args.label_a}_vs_{args.label_b}",
        fingerprint=fingerprint,
    )


@dataclass(frozen=True)
class MatchResume:
    """Finished games reloaded from a game log."""

    rows: dict[int, dict[str, Any]]   # game index -> last recorded row
    truncated_tail: bool


_OPENING_IDENTITY_KEYS = ("opening_history_version", "opening_panel_sha256")


def _with_legacy_adjudication_rule(recorded: Mapping[str, Any]) -> dict[str, Any]:
    """A log written before ``syzygy_adjudication_rule`` existed reads as the
    rule it was adjudicated with: theoretical WDL when it had an adjudication
    path, none otherwise (so a log without tablebases stays resumable)."""
    out = dict(recorded)
    if "syzygy_adjudication_rule" not in out and "syzygy_adjudicate_path" in out:
        out["syzygy_adjudication_rule"] = (
            LEGACY_SYZYGY_ADJUDICATION_RULE if out["syzygy_adjudicate_path"] else "none"
        )
    return out


def load_match_resume(
    path: Path, *, settings: Mapping[str, Any], openings: Sequence[chess.Board],
) -> MatchResume:
    """Reload finished games, refusing anything that is not the same match."""
    log = read_game_log(path)
    diffs = fingerprint_differences(_with_legacy_adjudication_rule(log.settings), settings)
    missing_identity = [k for k in _OPENING_IDENTITY_KEYS if k not in log.settings]
    if diffs and missing_identity:
        # Still refused; "re-run without the changes" is impossible here.
        raise SystemExit(
            f"--resume: {path} predates opening-history identity (no "
            f"{', '.join(missing_identity)} in its settings), so it cannot prove "
            f"which opening history its games were played from:\n"
            + "\n".join(diffs)
            + "\n  This log cannot be continued; restart the match in a new log."
        )
    # "Re-run without the changes" is impossible for a code-version marker:
    # the change is this code.
    start_a_new_log = (
        "\n  This version cannot continue that log. Start a new log (a new "
        "--games-out, or drop --resume after moving the old one aside); the old "
        "log stays readable as it is."
    )
    if diffs and settings.get("node_accounting") and "node_accounting" not in log.settings:
        raise SystemExit(
            f"--resume: {path} was written before per-move node accounting changed "
            f"(enforced nodes are now counted to bestmove, {settings['node_accounting']}), "
            "so its enforced-node games measured a different budget:\n"
            + "\n".join(diffs)
            + start_a_new_log
        )
    if diffs and settings.get("clock_accounting") and "clock_accounting" not in log.settings:
        raise SystemExit(
            f"--resume: {path} was written before the per-game reset moved off the "
            "clock (ucinewgame + isready are no longer charged to the mover, "
            f"{settings['clock_accounting']}), so its clock games were scored under "
            "a different time rule:\n"
            + "\n".join(diffs)
            + start_a_new_log
        )
    if diffs:
        raise SystemExit(refuse_settings_mismatch_message(
            path, differences=diffs, resume_flag="--resume",
        ))
    rows = latest_rows_by_key(log.games, key=lambda r: int(r["game_index"]))
    out: dict[int, dict[str, Any]] = {}
    for index, row in rows.items():
        if not 0 <= index < int(settings["games"]):
            raise SystemExit(
                f"--resume: {path} records game_index {index}, outside the "
                f"{settings['games']} games this invocation plays"
            )
        a_is_white, opening_index = _game_schedule(index, openings)
        if bool(row["a_is_white"]) != a_is_white:
            raise SystemExit(
                f"--resume: {path} game {index} was played with "
                f"a_is_white={row['a_is_white']}, but the schedule gives "
                f"{a_is_white}. The log does not describe this match."
            )
        if int(row["opening_index"]) != opening_index or (
            str(row.get("opening_fen", "")) != openings[opening_index].fen()
        ):
            raise SystemExit(
                f"--resume: {path} game {index} was played from opening "
                f"{row['opening_index']} ({row.get('opening_fen', '')!r}), but "
                f"the schedule gives opening {opening_index} "
                f"({openings[opening_index].fen()!r}). The opening list has "
                "changed under the log; refusing to mix two populations."
            )
        root_fen, opening_uci = _opening_identity(openings[opening_index])
        if (opening_uci or "opening_root_fen" in row or "opening_uci" in row) and (
            row.get("opening_root_fen") != root_fen or row.get("opening_uci") != opening_uci
        ):
            raise SystemExit(f"--resume: {path} game {index} opening history differs")
        result = row.get("result")
        score = row.get("score_a")
        if (
            result not in ("1-0", "0-1", "1/2-1/2")
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or score != _score_for_a(result, a_is_white=a_is_white)
        ):
            raise SystemExit(
                f"--resume: {path} game {index} has invalid result/score "
                f"identity: result={result!r}, score_a={score!r}, "
                f"a_is_white={a_is_white}. Refusing inconsistent finished games."
            )
        out[index] = row
    return MatchResume(rows=out, truncated_tail=log.truncated_tail)


# ---------------------------------------------------------------------------
# Several games at a time (--slots) and the harness's own wall limit
# ---------------------------------------------------------------------------

# Exit code of a match that --wall-limit-s ended. Not `timeout`'s 124: that one cuts
# games off, this one never does, and a reader must be able to tell them apart.
WALL_LIMIT_RC = 3


class PairQueue:
    """The opening pairs still to play, handed out in schedule order until the wall limit.

    ⚑ Whether a pair counts is decided HERE, before its first move, from the clock
    alone, and a pair once handed out is always finished. So the pairs of a match that
    reached its limit are the first K of the schedule, and no pair is in or out because
    of its own length. Counting the pairs that had FINISHED at the limit instead would
    favour short games, the more the more slots there are: up to N long pairs would be
    dropped, and the short ones started after them kept.

    ``begun`` names pairs with a game already on file (a resumed match): they were
    started before this queue existed, so they too are finished whatever the clock says.
    """

    def __init__(
        self,
        pairs: Iterable[int],
        *,
        limit_s: float | None = None,
        begun: Iterable[int] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pairs = deque(pairs)
        self._begun = frozenset(begun)
        self._clock = clock
        self._deadline = None if limit_s is None else clock() + limit_s
        self._lock = threading.Lock()
        self.limited = False  # the limit withheld at least one pair

    def take(self) -> int | None:
        """The next pair, or None when there is none left or the limit has passed."""
        with self._lock:
            if not self._pairs:
                return None
            if (self._deadline is not None and self._pairs[0] not in self._begun
                    and self._clock() >= self._deadline):
                self.limited = True
                return None
            return self._pairs.popleft()


@dataclass(frozen=True)
class PlayedGame:
    index: int
    record: GameRecord
    duration_s: float
    slot: int | None = None  # None: the match has one slot


@dataclass(frozen=True)
class Slot:
    """One board of the match: its own engine process for each seat."""

    number: int  # 1-based, as printed
    side_a: EngineSide
    side_b: EngineSide


def _slot_say(slot: int, seat: str) -> Callable[..., None]:
    """A ``print`` for one engine of one slot: names both, and writes the line whole,
    since the slots open their engines at the same time."""
    def say(line: str, *, flush: bool = True) -> None:
        sys.stdout.write(line.replace("[match]", f"[match] slot {slot} {seat}", 1) + "\n")
        if flush:
            sys.stdout.flush()

    return say


def _open_slots(
    n: int,
    open_seat: Callable[[str, Callable[..., None], Callable[[chess.engine.SimpleEngine], None]], EngineSide],
    *,
    opened: list[chess.engine.SimpleEngine],
    wedged: set[int],
) -> list[Slot]:
    """Open N slots' engines, the slots at the same time, A before B in each.

    Every engine is in ``opened`` (the caller's to release) as soon as it is open, so a
    slot that fails to start leaves none behind. Each engine's process id is printed:
    python-chess tags what an engine says with it, which is how a reader of the log
    tells the slots apart.

    The first failure, or an interrupt, opens no further engine and closes the started
    ones at once, those that still load or warm up too (``wedged``: not to be asked to quit).
    """
    stop = threading.Event()
    started: list[chess.engine.SimpleEngine] = []

    def begin(engine: chess.engine.SimpleEngine | None = None) -> None:
        # Listed before the look at ``stop``, so either this thread closes it or the one below does.
        if engine is not None:
            started.append(engine)
        if stop.is_set():
            if engine is not None:
                _release_engine(engine, wedged=True)
            raise RuntimeError("the start of the slots was stopped")

    def open_slot(number: int) -> Slot:
        sides = []
        for seat in ("A", "B"):
            begin()
            say = _slot_say(number, seat)
            side = open_seat(seat, say, begin)
            opened.append(side.engine)
            say(f"[match] pid {side.engine.transport.get_pid()}")
            sides.append(side)
        return Slot(number, *sides)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        jobs = [pool.submit(open_slot, number) for number in range(1, n + 1)]
        try:
            for job in concurrent.futures.as_completed(jobs):
                job.result()
        except BaseException:
            stop.set()
            for engine in started:
                wedged.add(id(engine))
                _release_engine(engine, wedged=True)
            raise
        return [job.result() for job in jobs]


class SlotFailure(Exception):
    """What ended a slot's game: the error, for the thread that owns the match."""

    def __init__(self, slot: Slot, index: int, error: BaseException) -> None:
        super().__init__(f"slot {slot.number}, game {index + 1}: {error}")
        self.slot = slot
        self.index = index
        self.error = error


def _play_in_slots(
    slots: Sequence[Slot],
    pairs: PairQueue,
    pending: Sequence[int],
    *,
    play: Callable[[int, Slot], PlayedGame],
    commit: Callable[[PlayedGame], None],
) -> None:
    """Play the queue's pairs, one slot a thread, and ``commit`` each game in schedule order.

    Both games of a pair are played in the slot that took it, one after the other.
    ``pending`` lists the game indices still to play, in order: a finished game waits
    until every earlier one is committed, so the match's files are at every moment what
    one slot would have written: the first games of the schedule, whole. ``commit`` runs
    in the calling thread only.

    The first failure stops the match: the engines of every slot are closed at once
    (their games are abandoned) and a ``SlotFailure`` is raised.
    """
    finished: queue.SimpleQueue[PlayedGame | SlotFailure | None] = queue.SimpleQueue()
    stop = threading.Event()
    wanted = frozenset(pending)

    def run(slot: Slot) -> None:
        index = -1
        try:
            while not stop.is_set() and (pair := pairs.take()) is not None:
                for index in (2 * pair, 2 * pair + 1):
                    if index in wanted and not stop.is_set():
                        finished.put(play(index, slot))
        except BaseException as exc:
            finished.put(SlotFailure(slot, index, exc))
        finally:
            finished.put(None)

    threads = [
        threading.Thread(target=run, args=(slot,), name=f"slot-{slot.number}", daemon=True)
        for slot in slots
    ]
    due = deque(pending)
    waiting: dict[int, PlayedGame] = {}
    running = len(threads)
    try:
        for thread in threads:
            thread.start()
        while running:
            item = finished.get()
            if item is None:
                running -= 1
                continue
            if isinstance(item, SlotFailure):
                if waiting:
                    print(
                        f"[match] {len(waiting)} finished game(s) waited for an earlier one "
                        "and are not in the game log; --resume replays them",
                        file=sys.stderr, flush=True,
                    )
                raise item from item.error
            waiting[item.index] = item
            while due and due[0] in waiting:
                commit(waiting.pop(due.popleft()))
        if waiting:
            raise RuntimeError(f"games {sorted(waiting)} were played but never became due")
    finally:
        stop.set()
        if running:
            # A thread may be waiting for a bestmove: closing the engines ends the wait.
            for slot in slots:
                for side in (slot.side_a, slot.side_b):
                    _release_engine(side.engine, wedged=True)
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=30.0)


def engine_may_use_gpu(command: str) -> bool:
    """False only for an engine that cannot touch the GPU: a Stockfish binary, or a command whose
    EFFECTIVE device is cpu: ``--device cpu`` and no ``--devices`` list (``--devices`` overrides
    ``--device`` in chess_anti_engine.uci). Anything else (DeepFin on a GPU, lc0, Ceres, an
    unknown binary) counts as GPU."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return True
    if not tokens:
        return True
    if os.path.basename(tokens[0]).lower().startswith("stockfish"):
        return False
    device = devices = None
    for i, tok in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok.startswith("--device="):
            device = tok.split("=", 1)[1]
        elif tok == "--device":
            device = nxt
        elif tok.startswith("--devices="):
            devices = tok.split("=", 1)[1]
        elif tok == "--devices":
            devices = nxt
    if devices is not None:  # overrides --device
        return any(d.strip() != "cpu" for d in devices.split(","))
    return device != "cpu"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine-a", required=True, help="UCI engine A (binary path or shell command)")
    p.add_argument("--engine-b", required=True, help="UCI engine B (binary path or shell command)")
    p.add_argument("--label-a", default="A")
    p.add_argument("--label-b", default="B")
    p.add_argument("--games", type=_positive_int, default=20,
                   help="total games; must be even (color-swapped opening pairs)")
    p.add_argument("--time-ms", type=_positive_int, default=200, help="fallback per-move time budget (ms)")
    p.add_argument("--time-ms-a", type=_positive_int, default=None, help="A per-move time budget (ms)")
    p.add_argument("--time-ms-b", type=_positive_int, default=None, help="B per-move time budget (ms)")
    p.add_argument("--nodes", type=_positive_int, default=None, help="fixed nodes per move for both engines")
    p.add_argument("--nodes-a", type=_positive_int, default=None, help="fixed nodes per move for engine A")
    p.add_argument("--nodes-b", type=_positive_int, default=None, help="fixed nodes per move for engine B")
    p.add_argument("--clock-base-ms", type=_positive_int, default=None, help="base clock for both engines (ms)")
    p.add_argument("--clock-base-ms-a", type=_positive_int, default=None, help="base clock for engine A (ms)")
    p.add_argument("--clock-base-ms-b", type=_positive_int, default=None, help="base clock for engine B (ms)")
    p.add_argument("--clock-inc-ms", type=int, default=0, help="increment for both engines (ms)")
    p.add_argument("--clock-inc-ms-a", type=int, default=None, help="increment for engine A (ms)")
    p.add_argument("--clock-inc-ms-b", type=int, default=None, help="increment for engine B (ms)")
    p.add_argument("--clock-grace-ms", type=int, default=0,
                   help="clock mode: tolerate up to this per-move overrun instead of "
                        "forfeiting the instant the clock hits 0 (the overrun carries "
                        "as debt into the next move). Absorbs GPU/IPC jitter. Default 0 "
                        "(strict). E.g. 100 for a 100ms grace.")
    p.add_argument(
        "--enforce-nodes",
        action="store_true",
        help="externally stop both engines after their reported node budget; use for engines that ignore 'go nodes'",
    )
    p.add_argument("--enforce-nodes-a", action="store_true", help="externally stop engine A at --nodes-a/--nodes")
    p.add_argument("--enforce-nodes-b", action="store_true", help="externally stop engine B at --nodes-b/--nodes")
    p.add_argument("--slots", type=_positive_int, default=1,
                   help="opening pairs played at a time (default 1). Each slot has its own two "
                        "engine processes, so N slots need 2N times one engine's memory. Only for "
                        "matches in which both seats have native fixed nodes (--nodes, without "
                        "--enforce-nodes): there a move does not depend on how long it takes. "
                        "REFUSED for a clock, a per-move time or externally enforced nodes, whose "
                        "searches the other slots would change. Games are logged in schedule order")
    p.add_argument("--wall-limit-s", type=_positive_float, default=None,
                   help="start no new opening pair once this many seconds have passed since this "
                        "process began to play (a resume counts from zero again; it says so and "
                        "records it). Pairs already started are finished, so which pairs count "
                        "never depends on their own length; the match is then reported on the pairs "
                        f"played and exits {WALL_LIMIT_RC}. A `timeout` around the harness cuts games off "
                        "instead: keep one only as a backstop, well past this limit")
    p.add_argument("--max-plies", type=_positive_int, default=300)
    p.add_argument("--draw-rule", choices=DRAW_RULES, default=DEFAULT_DRAW_RULE,
                   help="game-end draw rule (#1604): threefold (default; TCEC/cutechess) draws a position that "
                        "has occurred three times or reached clock 100; claimable (legacy) draws as soon as the "
                        "side to move could claim. Recorded in every game-log row; part of the resume identity")
    p.add_argument("--openings", type=Path, default=None, help="FEN/EPD or 'root FEN | UCI moves' file; paired with swapped colors")
    p.add_argument("--openings-limit", type=_positive_int, default=None, help="maximum opening rows to load")
    p.add_argument("--openings-offset", type=int, default=0, help="skip this many valid opening rows before loading")
    p.add_argument("--pgn-out", type=Path, default=None, help="write completed games to a PGN file")
    p.add_argument("--games-out", type=Path, default=None,
                   help="per-game JSONL written AS EACH GAME FINISHES (and read "
                        "back by --resume). Default: <--pgn-out stem>.games.jsonl, "
                        f"or {DEFAULT_GAME_LOG_DIR}/<labels>.<settings-fingerprint>"
                        ".games.jsonl when no PGN is requested.")
    p.add_argument("--resume", action="store_true",
                   help="skip the games already recorded in the game log and "
                        "fold their results into the final tabulation, as if "
                        "the match had run once. REFUSES if the log's engines, "
                        "budgets, openings or any other recorded setting differ "
                        "from this invocation. Without this flag an existing "
                        "log is an error, so two matches can never be mixed. "
                        "A resumed match is statistically valid under those "
                        "settings but is NOT bit-identical to an uninterrupted "
                        "one: both engines are restarted, so hash tables, "
                        "learned time control state and any internal RNG begin "
                        "fresh at the resume point. The fingerprint also stores "
                        "engine COMMANDS and checkpoint paths, not content "
                        "hashes — replacing a binary or a weights file in place "
                        "between segments is undetectable here, so don't.")
    p.add_argument("--move-log-out", type=Path, default=None, help="write per-move timing/search stats to CSV")
    p.add_argument("--info-log-out", type=Path, default=None,
                   help=(
                       "write, as one JSON line per move, the last `info string` the engine "
                       "sent before its bestmove (python-chess keeps only the last one); "
                       "moves without one are not written. DeepFin's VLStopAtPending "
                       "prints its batch counts there"
                   ))
    p.add_argument("--warmup-nodes", type=_positive_int, default=None, help="run an unrated warmup search for both engines")
    p.add_argument("--warmup-nodes-a", type=_positive_int, default=None, help="run an unrated warmup search for engine A")
    p.add_argument("--warmup-nodes-b", type=_positive_int, default=None, help="run an unrated warmup search for engine B")
    p.add_argument("--warmup-timeout-s", type=_positive_float, default=_WARMUP_TIMEOUT_S,
                   help=(
                       "off-clock warmup deadline (only with --warmup-nodes): bounds the warmup "
                       "SEARCH, so it must exceed a compile that an engine pays on its first "
                       "search. The per-command deadline during the warmup is "
                       f"max(this, {_ENGINE_COMMAND_TIMEOUT_S:.0f}s). It does NOT bound a load "
                       "or compile that happens before the engine answers isready (DeepFin "
                       "compiles before readyok): that is the isready ping at open, under "
                       "--engine-start-timeout-s"
                   ))
    p.add_argument("--engine-start-timeout-s", type=_positive_float, default=_ENGINE_START_TIMEOUT_S,
                   help="bound on each engine's START (uci handshake, options and an isready "
                        "ping at open; a neural engine loads and compiles here before "
                        "readyok, so this must exceed a cold compile), on each per-game reset "
                        "(ucinewgame + isready, sent off the clock; a timeout there is a start "
                        "failure, never a time loss), and the allowance ADDED to each "
                        "engine's first move of every game (a first search that may "
                        "compile). Separate from the per-move bound.")
    # Default None (resolved after parsing) so an explicit value can be told from
    # the default: both flags are refused when no seat has a clock or go nodes.
    p.add_argument("--move-timeout-s", type=_positive_float, default=None,
                   help="per-move bound for a bestmove under a clock or go nodes (native or enforced) "
                        "(default: the move's budget + --move-timeout-margin-s: own clock + "
                        f"grace, or nodes / {_SLOWEST_NODES_PER_S:.0f} per s). Past it the match "
                        "stops UNSCORED and the event is logged. A go movetime seat is bounded "
                        "by python-chess instead (its command backstop + the movetime), so "
                        "this is REFUSED when neither seat has a clock or go nodes.")
    p.add_argument("--move-timeout-margin-s", type=_positive_float, default=None,
                   help="margin added to the derived per-move bound (default "
                        f"{_MOVE_TIMEOUT_MARGIN_S:.0f}); refused, like --move-timeout-s, when "
                        "neither seat has a clock or go nodes")
    p.add_argument("--option-a", action="append", default=[], help="Set UCI option on A (Name=Value)")
    p.add_argument("--option-b", action="append", default=[], help="Set UCI option on B (Name=Value)")
    p.add_argument(
        "--syzygy-adjudicate-path",
        default="",
        help="adjudicate covered tablebase positions under the 50-move rule "
             "(tablebase.rule50_match_status: cursed wins / blessed losses are draws, "
             "wins/losses only at a reset halfmove clock; needs WDL and DTZ)",
    )
    p.add_argument(
        "--syzygy-adjudicate-max-pieces",
        type=_positive_int,
        default=6,
        help="maximum material count to probe for --syzygy-adjudicate-path",
    )
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle
    add_allow_busy_gpu_argument(p)
    args = p.parse_args()
    # GPU launch gate (docs/operations.md): gate the HARNESS once, before either engine starts; the
    # engines inherit CAE_GPU_GATE_PASSED. The engine (chess_anti_engine.uci / deepfin) is never gated.
    gpu_engines = [c for c in (args.engine_a, args.engine_b) if engine_may_use_gpu(c)]
    require_gpu_idle("match_vs_uci", allow_reason=args.allow_busy_gpu, device=None if gpu_engines else "cpu")
    if args.games % 2:
        p.error("--games must be even (color-swapped opening pairs)")

    def _parse_opts(specs: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for spec in specs:
            if "=" not in spec:
                raise SystemExit(f"--option must be Name=Value, got {spec!r}")
            k, v = spec.split("=", 1)
            out[k.strip()] = v.strip()
        return out

    opts_a = _parse_opts(args.option_a)
    opts_b = _parse_opts(args.option_b)
    time_ms_a = int(args.time_ms_a if args.time_ms_a is not None else args.time_ms)
    time_ms_b = int(args.time_ms_b if args.time_ms_b is not None else args.time_ms)
    nodes_a = args.nodes_a if args.nodes_a is not None else args.nodes
    nodes_b = args.nodes_b if args.nodes_b is not None else args.nodes
    clock_base_a = args.clock_base_ms_a if args.clock_base_ms_a is not None else args.clock_base_ms
    clock_base_b = args.clock_base_ms_b if args.clock_base_ms_b is not None else args.clock_base_ms
    clock_inc_a = args.clock_inc_ms_a if args.clock_inc_ms_a is not None else args.clock_inc_ms
    clock_inc_b = args.clock_inc_ms_b if args.clock_inc_ms_b is not None else args.clock_inc_ms
    warmup_nodes_a = args.warmup_nodes_a if args.warmup_nodes_a is not None else args.warmup_nodes
    warmup_nodes_b = args.warmup_nodes_b if args.warmup_nodes_b is not None else args.warmup_nodes
    if clock_inc_a < 0 or clock_inc_b < 0:
        raise SystemExit("--clock-inc-ms values must be >= 0")
    if clock_base_a is not None and nodes_a is not None:
        raise SystemExit("engine A cannot combine clock and fixed nodes")
    if clock_base_b is not None and nodes_b is not None:
        raise SystemExit("engine B cannot combine clock and fixed nodes")
    if (clock_base_a is None) != (clock_base_b is None):
        raise SystemExit("clock mode requires a base time for both engines")
    explicit_bounds = [
        flag for flag, value in (
            ("--move-timeout-s", args.move_timeout_s),
            ("--move-timeout-margin-s", args.move_timeout_margin_s),
        ) if value is not None
    ]
    if explicit_bounds and clock_base_a is None and nodes_a is None and nodes_b is None:
        # Both seats play go movetime, which python-chess bounds itself (command
        # backstop + movetime); the flags would be written into the log's bounds
        # without ever applying.
        raise SystemExit(
            f"{' and '.join(explicit_bounds)} bound a move under a clock or go nodes, but "
            "neither engine has one: both play go movetime, which python-chess bounds "
            f"itself ({_ENGINE_COMMAND_TIMEOUT_S:.0f}s command backstop + the movetime). "
            "The value would be recorded in the game log without taking effect. Drop "
            "it, or give a seat --nodes or a clock."
        )
    move_timeout_margin_s = (
        _MOVE_TIMEOUT_MARGIN_S if args.move_timeout_margin_s is None
        else float(args.move_timeout_margin_s)
    )
    if args.openings_offset < 0:
        raise SystemExit("--openings-offset must be >= 0")
    if args.slots > 1:
        if clock_base_a is not None or nodes_a is None or nodes_b is None:
            raise SystemExit(
                f"--slots {args.slots} needs fixed nodes for BOTH seats: on a clock or a per-move "
                "time every search would get less done beside the other slots, so the match "
                "would measure the machine's load. Give both seats --nodes, or drop --slots."
            )
        if args.enforce_nodes or args.enforce_nodes_a or args.enforce_nodes_b:
            raise SystemExit(
                f"--slots {args.slots} cannot be combined with --enforce-nodes: what an engine "
                "searches between the harness's stop and its bestmove depends on the machine's "
                "load, so its real node count would too. Use native go nodes, or drop --slots."
            )
        if args.slots > args.games // 2:
            raise SystemExit(
                f"--slots {args.slots} is more than the {args.games // 2} opening pair(s) of "
                f"--games {args.games}: the extra engines would never play"
            )
    tb_adjudicator = _open_syzygy_tablebase(args.syzygy_adjudicate_path)
    wedged: set[int] = set()
    engines: list[chess.engine.SimpleEngine] = []
    try:
        tb_wdl_count, tb_dtz_count, tb_wdl_max, tb_dtz_max = _validate_syzygy_adjudicator(
            args.syzygy_adjudicate_path,
            tb_adjudicator,
            max_pieces=args.syzygy_adjudicate_max_pieces,
        )

        enforce_nodes_a = bool(args.enforce_nodes or args.enforce_nodes_a)
        enforce_nodes_b = bool(args.enforce_nodes or args.enforce_nodes_b)
        openings = (
            _load_openings(args.openings, limit=args.openings_limit, offset=args.openings_offset)
            if args.openings is not None
            else [chess.Board()]
        )
        log_settings = match_game_log_settings(
            args,
            time_ms_a=time_ms_a, time_ms_b=time_ms_b,
            nodes_a=nodes_a, nodes_b=nodes_b,
            clock_base_a=clock_base_a, clock_base_b=clock_base_b,
            clock_inc_a=clock_inc_a, clock_inc_b=clock_inc_b,
            enforce_nodes_a=enforce_nodes_a, enforce_nodes_b=enforce_nodes_b,
            warmup_nodes_a=warmup_nodes_a, warmup_nodes_b=warmup_nodes_b,
            opts_a=opts_a, opts_b=opts_b,
            openings=openings,
        )
        fingerprint = settings_fingerprint(log_settings)
        game_log_path = resolve_game_log_path(args, fingerprint=fingerprint)
        had_log = game_log_path.exists() and game_log_path.stat().st_size > 0
        # Decided BEFORE the engines are started: a refusal must not leave two
        # UCI subprocesses (and a compiled net) behind.
        if had_log and not args.resume:
            # Zero finished games can mean an active writer is still warming
            # up. Matching settings do not authorize clearing its header.
            taken_over, note = take_over_header_only_log(
                game_log_path, fingerprint=fingerprint,
            )
            if taken_over:
                print(f"[match] {note}", flush=True)
                had_log = False
            else:
                message = refuse_existing_log_message(
                    game_log_path, resume_flag="--resume",
                    out_flag="--games-out",
                    # The default path carries the fingerprint; --games-out and
                    # --pgn-out are given by hand and compared against nothing.
                    fingerprint_keyed=(
                        args.games_out is None and args.pgn_out is None
                    ),
                )
                raise SystemExit(message + ("\n" + note if note else ""))
        resumed = (
            load_match_resume(
                game_log_path, settings=log_settings, openings=openings,
            )
            if had_log else None
        )
        done_games: dict[int, dict[str, Any]] = {} if resumed is None else resumed.rows
        if args.wall_limit_s is not None and sorted(done_games) != list(range(len(done_games))):
            raise SystemExit(
                f"--wall-limit-s: {game_log_path} does not hold the first {len(done_games)} games "
                "of the schedule, so the pairs played by the limit would not be its first pairs"
            )
        if resumed is not None:
            print(
                f"[match] RESUMED {len(done_games)}/{args.games} finished games "
                f"from {game_log_path}",
                flush=True,
            )
            if resumed.truncated_tail:
                print(
                    "[match] resume: the log's last line was truncated mid-write; "
                    "that game is replayed",
                    flush=True,
                )
        elif args.resume:
            print(
                f"[match] WARNING --resume: no game log at {game_log_path} — "
                f"starting from scratch (settings fingerprint {fingerprint})",
                flush=True,
            )
        if args.pgn_out is not None:
            args.pgn_out.parent.mkdir(parents=True, exist_ok=True)
            if done_games and not (
                args.pgn_out.exists() and args.pgn_out.stat().st_size > 0
            ):
                # The PGN is opened in APPEND mode on a resume, so this process
                # writes only the games it plays. With the earlier segment's
                # PGN missing (or never requested), the file that appears is a
                # partial record of a match whose JSONL log is complete, and
                # nothing downstream can tell.
                print(
                    f"[match] WARNING: --pgn-out {args.pgn_out} is missing or "
                    f"empty, but {game_log_path} already holds "
                    f"{len(done_games)} finished game(s). The PGN will contain "
                    f"ONLY the games this process plays, not the whole match "
                    f"the summary reports. Point --pgn-out at the earlier "
                    f"segment's file, or treat this one as a partial record.",
                    file=sys.stderr, flush=True,
                )
        if args.move_log_out is not None:
            _refuse_mixed_move_log(args.move_log_out, resuming=resumed is not None)
            args.move_log_out.parent.mkdir(parents=True, exist_ok=True)
        if args.info_log_out is not None:
            args.info_log_out.parent.mkdir(parents=True, exist_ok=True)
            if resumed is None:
                args.info_log_out.write_text("", encoding="utf-8")

        def open_seat(
            seat: str, say: Callable[..., None] | None = None,
            on_process: Callable[[chess.engine.SimpleEngine], None] | None = None,
        ) -> EngineSide:
            a = seat == "A"
            spec = args.engine_a if a else args.engine_b
            (say or print)(f"[match] opening {seat}: {spec}")
            label = args.label_a if a else args.label_b
            of_a_slot: dict[str, Any] = {} if say is None else {"say": say, "on_process": on_process}
            engine = _open_warm_engine(
                spec, opts_a if a else opts_b, nodes=warmup_nodes_a if a else warmup_nodes_b, label=label,
                warmup_timeout_s=float(args.warmup_timeout_s),
                start_timeout_s=float(args.engine_start_timeout_s),
                **of_a_slot,
            )
            return EngineSide(
                label=label,
                engine=engine,
                time_ms=time_ms_a if a else time_ms_b,
                nodes=nodes_a if a else nodes_b,
                clock_base_ms=clock_base_a if a else clock_base_b,
                clock_inc_ms=clock_inc_a if a else clock_inc_b,
                enforce_nodes=enforce_nodes_a if a else enforce_nodes_b,
            )

        slots: list[Slot] = []
        if args.slots > 1:
            slots = _open_slots(args.slots, open_seat, opened=engines, wedged=wedged)
            side_a, side_b = slots[0].side_a, slots[0].side_b
        else:
            side_a = open_seat("A")
            engines.append(side_a.engine)
            side_b = open_seat("B")
            engines.append(side_b.engine)

        # Keep scores indexed by global game number so both halves of each
        # color-swapped opening pair stay adjacent across a resume.
        a_wins = a_draws = a_losses = 0
        a_white_count = 0
        a_black_count = 0
        total_plies = 0
        points: dict[int, float] = {}
        realised_nodes: dict[str, list[int]] = {"A": [], "B": []}
        for _idx in sorted(done_games):
            _row = done_games[_idx]
            _point = float(_row["score_a"])
            points[_idx] = _point
            if _point == 1.0:
                a_wins += 1
            elif _point == 0.0:
                a_losses += 1
            else:
                a_draws += 1
            if bool(_row["a_is_white"]):
                a_white_count += 1
            else:
                a_black_count += 1
            total_plies += int(_row["plies"])
            for _seat in ("A", "B"):
                realised_nodes[_seat].extend(
                    int(n) for n in (_row.get(f"nodes_{_seat.lower()}") or []) if n is not None
                )
        resumed_games = len(done_games)
        t0 = time.time()
        pending = [g for g in range(args.games) if g not in done_games]
        pairs = PairQueue(
            sorted({g // 2 for g in pending}), limit_s=args.wall_limit_s,
            begun={g // 2 for g in done_games},
        )
        print(
            f"[match] playing {args.games} games, "
            f"A budget={_play_label(time_ms=time_ms_a, nodes=nodes_a, clock_base_ms=clock_base_a, clock_inc_ms=clock_inc_a)}, "
            f"B budget={_play_label(time_ms=time_ms_b, nodes=nodes_b, clock_base_ms=clock_base_b, clock_inc_ms=clock_inc_b)}, "
            f"max_plies={args.max_plies}, draw_rule={args.draw_rule}, "
            f"enforce_nodes=A:{enforce_nodes_a} B:{enforce_nodes_b}, "
            f"openings={len(openings)}"
        )
        if slots:
            print(f"[match] slots: {len(slots)} opening pairs at a time, each slot with its own two "
                  "engines; games are logged in schedule order", flush=True)
        if args.wall_limit_s is not None:
            print(f"[match] wall limit: no opening pair is started after {args.wall_limit_s:g}s; "
                  "every started pair is finished"
                  + ("" if resumed is None else
                     ". It counts from now: the time before the resume is not in it"), flush=True)
        if tb_adjudicator is not None:
            print(
                f"[match] Syzygy adjudication: path={args.syzygy_adjudicate_path!r} "
                f"max_pieces={args.syzygy_adjudicate_max_pieces} "
                f"tables={tb_wdl_count} WDL/{tb_dtz_count} DTZ "
                f"coverage={tb_wdl_max} WDL/{tb_dtz_max} DTZ",
                flush=True,
            )

        # Append when resuming: the games already on file must not be erased by
        # the run that continues them. (Without --resume these keep truncating,
        # which is the behaviour every caller has today.)
        pgn_mode = "a" if resumed is not None else "w"
        move_mode = "a" if resumed is not None else "w"
        move_log_had_rows = (
            args.move_log_out is not None
            and resumed is not None
            and args.move_log_out.exists()
            and args.move_log_out.stat().st_size > 0
        )
        pgn_fh = args.pgn_out.open(pgn_mode) if args.pgn_out is not None else None
        try:
            move_fh = (
                args.move_log_out.open(move_mode, newline="")
                if args.move_log_out is not None else None
            )
        except Exception:
            if pgn_fh is not None:
                pgn_fh.close()
            raise
        move_writer: csv.DictWriter | None = None
        if move_fh is not None:
            move_writer = csv.DictWriter(move_fh, fieldnames=list(MOVE_LOG_FIELDS))
            if not move_log_had_rows:
                # A resumed CSV already carries its header; a second one mid-file
                # would be parsed as a data row by every reader of it.
                move_writer.writeheader()

        def live_move_callback(
            *,
            game_index: int,
            a_is_white: bool,
            opening_index: int,
        ) -> Callable[[MoveRecord], None] | None:
            writer = move_writer
            fh = move_fh
            info_path = args.info_log_out
            if info_path is None and (writer is None or fh is None):
                return None

            def _write_live(move: MoveRecord) -> None:
                if info_path is not None and move.info_string is not None:
                    mover_is_a = (move.color == "W") == a_is_white
                    with info_path.open("a", encoding="utf-8") as info_fh:
                        info_fh.write(json.dumps({
                            "game": game_index, "ply": move.ply,
                            "engine": args.label_a if mover_is_a else args.label_b,
                            "string": move.info_string,
                        }) + "\n")
                if writer is None or fh is None:
                    return
                _write_move_record(
                    writer,
                    game_index=game_index,
                    a_is_white=a_is_white,
                    label_a=args.label_a,
                    label_b=args.label_b,
                    opening_index=opening_index,
                    move=move,
                    enforced_a=enforce_nodes_a,
                    enforced_b=enforce_nodes_b,
                )
                fh.flush()

            return _write_live

        # Execution bounds: recorded in the header, NOT fingerprinted -- a resume
        # at a longer bound is the remedy for an engine that started slowly.
        bounds = {
            "engine_start_timeout_s": float(args.engine_start_timeout_s),
            "move_timeout_s": args.move_timeout_s,
            "move_timeout_margin_s": move_timeout_margin_s,
        }
        print(f"[match] bounds: {bounds}", flush=True)
        if had_log:
            # Not fingerprinted, so a resume may change them; the header is not
            # rewritten, so the change goes to the sidecar with the game it
            # takes effect from (every game row also carries its own bounds).
            previous = _recorded_bounds(game_log_path)
            if previous != bounds:
                _append_event(match_events_path(game_log_path), {
                    "kind": "bounds_changed",
                    "old": previous,
                    "new": bounds,
                    "games_finished": len(done_games),
                    "first_game_index": pending[0] if pending else None,
                    "fingerprint": fingerprint,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                print(f"[match] bounds changed on resume: {previous} -> {bounds} "
                      f"(recorded in {match_events_path(game_log_path)})", flush=True)
            first_limit = read_game_log(game_log_path).info.get("wall_limit_s")
            if args.wall_limit_s is not None or first_limit is not None:
                # Every process counts its own limit from zero, and the header keeps the
                # first one's: without this a match of several limits looks like one.
                _append_event(match_events_path(game_log_path), {
                    "kind": "wall_limit_restarted",
                    "wall_limit_s": args.wall_limit_s,  # null: this process has none
                    "header_wall_limit_s": first_limit,
                    "games_finished": len(done_games),
                    "fingerprint": fingerprint,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
        game_log = GameLogWriter(
            game_log_path, driver="match_vs_uci", settings=log_settings,
            resuming=had_log,
            info={"bounds": bounds,
                  **({} if args.wall_limit_s is None else {"wall_limit_s": args.wall_limit_s})},
        )
        print(f"[match] game log -> {game_log_path} (fingerprint {fingerprint})",
              flush=True)
        try:
            def play(
                i: int, seat_a: EngineSide, seat_b: EngineSide, *,
                slot: int | None = None, live: bool = True,
            ) -> PlayedGame:
                """Play game ``i`` of the schedule; ``live``: write each move as it is made."""
                a_white, opening_idx = _game_schedule(i, openings)
                white, black = _game_sides(seat_a, seat_b, a_is_white=a_white)
                started = time.time()
                record = _play_one_pairing(
                    white=white,
                    black=black,
                    max_plies=args.max_plies,
                    start_board=openings[opening_idx],
                    move_callback=live_move_callback(
                        game_index=i + 1,
                        a_is_white=a_white,
                        opening_index=opening_idx + 1,
                    ) if live else None,
                    syzygy_adjudicator=tb_adjudicator,
                    syzygy_adjudicate_max_pieces=args.syzygy_adjudicate_max_pieces,
                    clock_grace_ms=args.clock_grace_ms,
                    game=i + 1,
                    move_timeout_s=args.move_timeout_s,
                    move_timeout_margin_s=move_timeout_margin_s,
                    first_move_allowance_s=args.engine_start_timeout_s,
                    reset_timeout_s=args.engine_start_timeout_s,
                    **_game_rule_kwargs(args),
                )
                return PlayedGame(i, record, time.time() - started, slot)

            def record_abort(
                i: int, seat_a: EngineSide, seat_b: EngineSide, aborted: MatchAborted, *,
                slot: int | None = None,
            ) -> None:
                a_white, opening_idx = _game_schedule(i, openings)
                offender = seat_a if (aborted.event["mover_color"] == "W") == a_white else seat_b
                # Never `quit` an engine that stopped answering: the graceful
                # quit would wait out the command backstop first.
                wedged.add(id(offender.engine))
                event = {
                    **aborted.event,
                    "game_index": i,
                    "game_number": i + 1,
                    "opening_index": opening_idx,
                    "a_is_white": bool(a_white),
                    "offender": offender.label,
                    "offender_seat": "A" if offender is seat_a else "B",
                    "fingerprint": fingerprint,
                    **({} if slot is None else {"slot": slot}),
                }
                events_path = match_events_path(game_log_path)
                _append_event(events_path, event)
                print(
                    f"[match] ABORTED UNSCORED in game {i + 1}: {event['kind']} by "
                    f"{offender.label} ({event['mover_color']}) at ply {event['ply']}; "
                    f"the game is NOT in {game_log_path} and --resume replays it. "
                    f"Event recorded in {events_path}.",
                    file=sys.stderr, flush=True,
                )

            def commit(played: PlayedGame) -> None:
                """Count a finished game and write it; the game log's row comes last."""
                nonlocal a_wins, a_draws, a_losses, a_white_count, a_black_count, total_plies
                i, record = played.index, played.record
                a_white, opening_idx = _game_schedule(i, openings)
                white, black = _game_sides(side_a, side_b, a_is_white=a_white)
                start_board = openings[opening_idx]
                if a_white:
                    a_white_count += 1
                else:
                    a_black_count += 1
                if (record.start_board.fen() != start_board.fen()
                        or _opening_identity(record.start_board) != _opening_identity(start_board)):
                    raise ValueError("play record did not preserve the declared opening history")
                opening_root_fen, opening_uci = _opening_identity(record.start_board)
                game_nodes_a, game_nodes_b = _seat_nodes(record, a_is_white=a_white)
                realised_nodes["A"].extend(n for n in game_nodes_a if n is not None)
                realised_nodes["B"].extend(n for n in game_nodes_b if n is not None)
                write_move = None if played.slot is None else live_move_callback(
                    game_index=i + 1, a_is_white=a_white, opening_index=opening_idx + 1,
                )
                if write_move is not None:
                    # Several slots: the moves were not written while they were played.
                    for move in record.move_records:
                        write_move(move)
                result = record.result
                plies = record.plies
                point = _score_for_a(result, a_is_white=a_white)
                points[i] = point
                if point == 1.0:
                    a_wins += 1
                elif point == 0.0:
                    a_losses += 1
                else:
                    a_draws += 1
                if pgn_fh is not None:
                    _write_pgn_game(
                        pgn_fh,
                        record=record,
                        event=f"{args.label_a} vs {args.label_b}",
                        white_name=white.label,
                        black_name=black.label,
                        round_name=str(i + 1),
                        draw_rule=args.draw_rule,
                    )
                if pgn_fh is not None:
                    pgn_fh.flush()
                if move_fh is not None:
                    move_fh.flush()
                # Durable BEFORE the next game starts: this is the record that
                # makes a crashed match resumable rather than lost. It is also
                # written LAST on purpose — JSONL is the commit record, and
                # anything not in it is replayed on resume. A crash between the
                # PGN write above and this one therefore costs a duplicated PGN
                # game, not a silently missing one.
                game_log.write_game({
                    "game_index": i,          # 0-based schedule index
                    "game_number": i + 1,     # what the console and the CSV show
                    "opening_index": opening_idx,
                    "opening_fen": openings[opening_idx].fen(),
                    "opening_root_fen": opening_root_fen,
                    "opening_uci": opening_uci,
                    "a_is_white": bool(a_white),
                    "white": white.label,
                    "black": black.label,
                    "result": result,
                    "score_a": point,
                    "plies": int(plies),
                    "termination": record.termination,
                    "draw_rule": args.draw_rule,
                    "duration_s": round(played.duration_s, 2),
                    "bounds": bounds,
                    "nodes_a": game_nodes_a,
                    "nodes_b": game_nodes_b,
                    "node_accounting_a": _node_accounting(enforce_nodes_a),
                    "node_accounting_b": _node_accounting(enforce_nodes_b),
                    **({} if played.slot is None else {"slot": played.slot}),
                })
                total_plies += plies
                elapsed = time.time() - t0
                total = a_wins + a_draws + a_losses
                score = (a_wins + 0.5 * a_draws) / max(1, total)
                print(
                    f"[game {i+1:>3}/{args.games}] {args.label_a}={'W' if a_white else 'B'} "
                    f"opening={opening_idx + 1}/{len(openings)} result={result} "
                    f"termination={record.termination} plies={plies}  "
                    f"running A: {a_wins}W-{a_draws}D-{a_losses}L "
                    f"score={score:.3f}  ({elapsed:.0f}s)",
                    flush=True,
                )

            if slots:
                try:
                    _play_in_slots(
                        slots, pairs, pending, commit=commit,
                        play=lambda i, slot: play(
                            i, slot.side_a, slot.side_b, slot=slot.number, live=False,
                        ),
                    )
                except BaseException as failure:
                    # Every slot's engines are closed already: nothing is left to quit.
                    wedged.update(map(id, engines))
                    if isinstance(failure, SlotFailure) and isinstance(failure.error, MatchAborted):
                        record_abort(
                            failure.index, failure.slot.side_a, failure.slot.side_b,
                            failure.error, slot=failure.slot.number,
                        )
                    raise
            else:
                while (pair := pairs.take()) is not None:
                    for i in (2 * pair, 2 * pair + 1):
                        if i in done_games:
                            continue
                        try:
                            played_game = play(i, side_a, side_b)
                        except MatchAborted as aborted:
                            record_abort(i, side_a, side_b, aborted)
                            raise
                        commit(played_game)
        finally:
            game_log.close()
            if pgn_fh is not None:
                pgn_fh.close()
            if move_fh is not None:
                move_fh.close()
    finally:
        try:
            if tb_adjudicator is not None:
                tb_adjudicator.close()
        finally:
            _release_engines(engines, wedged=wedged)

    total = a_wins + a_draws + a_losses
    limit_line = (
        f"[match] WALL LIMIT of {args.wall_limit_s:g}s reached: {total // 2} of {args.games // 2} "
        "opening pairs played. No pair was started after the limit and every started pair "
        "was finished; the figures cover those pairs"
    ) if pairs.limited else None
    if total == 0:
        print("[match] no games completed.")
        if limit_line is not None:
            print(limit_line)
            raise SystemExit(WALL_LIMIT_RC)
        return
    score = (a_wins + 0.5 * a_draws) / total
    dt = time.time() - t0
    played = total - resumed_games
    print()
    if resumed_games:
        print(
            f"[match] RESUMED run: {resumed_games} games reloaded from "
            f"{game_log_path}, {played} played in this process — the "
            f"tabulation below covers all {total}, the timing only this process"
        )
    per_game = dt / played if played else float("nan")
    print(f"[match] {total} games in {dt:.0f}s ({per_game:.1f}s/game, avg {total_plies/total:.0f} plies/game)")
    print(f"[match] {args.label_a} (A) vs {args.label_b} (B):")
    print(f"  A wins   : {a_wins}")
    print(f"  draws    : {a_draws}")
    print(f"  A losses : {a_losses}")
    print(f"  A score  : {score:.3f}  (incl. half for draws)")
    print(f"  A as W/B : {a_white_count}/{a_black_count}")
    print(f"  draw rule: {args.draw_rule}")
    if limit_line is not None:
        # The pairs handed out are the first of the schedule and all finished, so the
        # games played are exactly the first ``total``.
        assert sorted(points) == list(range(total))
        print(limit_line)
    pair_keys = _pair_cluster_keys(openings, total)
    n_openings = len(set(pair_keys))
    if n_openings < len(pair_keys):
        print(
            f"  ⚑ {len(pair_keys)} opening pairs from only {n_openings} distinct "
            f"start position(s): repeated openings are not independent, so the "
            f"interval below is clustered by opening (effective n = {n_openings})"
        )
    ci = _score_ci([points[i] for i in range(total)], clusters=pair_keys)
    if ci is not None:
        lo, hi = ci
        elo_lo = _elo_from_score(lo)
        elo_hi = _elo_from_score(hi)
        print(f"  Score 95% CI: [{lo:.3f}, {hi:.3f}]")
        if elo_lo is not None and elo_hi is not None:
            print(f"  Elo 95% CI  : [{elo_lo:+.0f}, {elo_hi:+.0f}]")
    else:
        pair_points = [
            (points[i] + points[i + 1]) / 2
            for i in range(0, total, 2)
        ]
        reason = (
            "fewer than two distinct openings"
            if n_openings < 2
            else "zero observed between-opening variance"
            if len(pair_points) >= 2
            else "fewer than two complete opening pairs"
        )
        print(f"  Score 95% CI: unavailable ({reason})")
    elo = _elo_from_score(score)
    if elo is not None:
        print(f"  Elo (A - B) ≈ {elo:+.0f}")
    for seat, label, declared, enforced in (
        ("A", args.label_a, nodes_a, enforce_nodes_a),
        ("B", args.label_b, nodes_b, enforce_nodes_b),
    ):
        line = _realised_nodes_line(
            seat, label, realised_nodes[seat], declared=declared, enforced=enforced,
        )
        if line is not None:
            print(line)
    if limit_line is not None:
        raise SystemExit(WALL_LIMIT_RC)


if __name__ == "__main__":
    main()
