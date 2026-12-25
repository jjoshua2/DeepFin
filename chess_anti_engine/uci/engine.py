"""Engine — holds board state, a SearchWorker, and the command dispatch.

Command handlers are called from the main UCI loop in response to parsed
commands. ``go`` kicks off a background thread that runs the search, so
the main loop can stay responsive for ``stop`` / ``ponderhit``.

v1 scope: no pondering yet. Implements the ``go`` / ``stop`` / ``quit``
path end-to-end so we can play a game.
"""
from __future__ import annotations

import gc
import logging
import math
import os
import re
import sys
import threading
import time
import weakref
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, TypeVar, cast
from collections.abc import Callable


from chess_anti_engine.bounded_stderr import stderr_line
from chess_anti_engine.inference import set_cold_shape_hook
from chess_anti_engine.mcts.solved_root import SolvedRootWitnessUnavailable
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.position import (
    STARTING_FEN,
    FenError,
    IllegalMoveError,
    MalformedMoveError,
    Position,
    PositionError,
    Status,
    from_fen,
    square_name,
    startpos,
)
from chess_anti_engine.position import (
    castling_as_two_square_move as _castling_as_two_square_move,
)
from chess_anti_engine.mcts.search_options import (
    branch_note,
    OPTIONS_BY_NAME,
    PATH_DESCRIPTIONS,
    SEARCH_OPTIONS,
    SearchOption,
    SearchValue,
    default_repetition_draw,
    inert_reason,
    realized_rows,
    scope_note,
)
from chess_anti_engine.uci import gc_policy, pychess_oracle, tb_leaf, tb_root, wedge
from chess_anti_engine.uci.tb_probe_gate import TbProbeGate
from chess_anti_engine.utils.gil_probe import GilContentionProbe
from chess_anti_engine.utils.thread_join import (
    OS_EXIT_WAIT_S,
    JoinStats,
    await_os_thread_exit,
    join_thread,
    note_started,
    task_start_time,
)

from .protocol import (
    CmdDebug,
    CmdGo,
    CmdIsReady,
    CmdPonderHit,
    CmdPosition,
    CmdQuit,
    CmdSearchConfig,
    CmdSetOption,
    CmdStop,
    CmdUci,
    CmdUciNewGame,
    Command,
    GoArgs,
    InfoFields,
    format_bestmove,
    format_id_lines,
    format_info,
    format_readyok,
    format_uciok,
    set_uci_debug,
    uci_debug_enabled,
)
from .search import (
    _TREE_ANSWER_MIN_VISITS,
    DEFAULT_LEAF_GATHER,
    GO_DEPTH_ZERO,
    SearchResult,
    SearchWorker,
    _stderr_line_bounded,
    unsearched_mate_in_one,
)
from .time_manager import (
    GO_IMPLICIT_CAP_MS,
    _DEFAULT_MOVES_REMAINING,
    _MIN_DEADLINE_MS,
    _OPTIMUM_FRACTION,
    Deadline,
    SearchLimits,
    fill_missing_own_clock,
    limits_from_go,
    unmeasured_min_chunk_ms,
)

if TYPE_CHECKING:
    import chess
# python-chess's constants as plain ints: the castling corners and the
# unreachable-root oracle's board reading (`_py_board_state`). The oracle
# itself is `pychess_oracle`, resolved off the clock; nothing here imports it.
from chess_anti_engine.utils import chess_ints as _ints

_log = logging.getLogger(__name__)

_ENGINE_NAME = "DeepFin"
_ENGINE_AUTHOR = "jjosh"

if TYPE_CHECKING:
    from chess_anti_engine.encoding._lc0_ext import CBoard as _CBoard
    from chess_anti_engine.inference import BatchEvaluator


class _DeepFinLogFileHandler(logging.FileHandler):
    """Marker subclass so repeat setoption can find and replace our handler.

    A record it cannot write (``ENOSPC``, ``EIO``, a closed stream) is counted
    and reported through the bounded writer, never by
    ``Handler.handleError``, which prints ``--- Logging error ---`` and a
    traceback straight to ``sys.stderr``: on a full stderr pipe that blocked
    the logging thread -- the command thread -- with no bound (#1774 review).
    The first failure, and then every power of two, is one ``stderr_line``;
    the total is in `failed_records`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.failed_records = 0

    def handleError(self, record: logging.LogRecord) -> None:
        self.failed_records += 1
        n = self.failed_records
        if n & (n - 1):
            return  # not the first failure nor a power of two: counted only
        exc = sys.exc_info()[1]
        stderr_line(
            f"deepfin: LogFile {self.baseFilename!r} could not write a log record "
            f"({record.levelname} {record.name}: "
            f"{_one_line(exc, limit=200) if exc is not None else 'unknown error'}); "
            f"{n} record(s) missing from the log file so far"
        )


def _attach_log_file(path: str) -> None:
    """Tee stderr-bound logs into ``path``. Empty path is a no-op (any
    existing FileHandler stays attached — UCI spec has no 'clear' command
    for string options, so we treat empty as 'leave as-is'). Non-empty
    replaces any prior DeepFin file handler."""
    root = logging.getLogger()
  # Our handlers are the marker subclass so repeat setoption doesn't stack duplicates.
    for h in list(root.handlers):
        if isinstance(h, _DeepFinLogFileHandler):
            root.removeHandler(h)
            try:
                h.close()
            except OSError:
                pass  # log file already closed / gone
    if not path:
        return
    try:
        fh = _DeepFinLogFileHandler(path, mode="a")
    except OSError as exc:
        _println(f"info string LogFile could not open {path!r}: {exc!r}")
        return
    fh.setFormatter(logging.Formatter(
        "%(asctime)s %(name)s %(levelname)s %(message)s"
    ))
    root.addHandler(fh)
    _println(f"info string LogFile attached: {path!r}")


def emit_handshake(options: EngineOptions) -> None:
    """Print the UCI `uci` response — id, options, uciok — using ``options``
    defaults. Kept out of the Engine class so ``__main__`` can reply to the
    GUI before model load finishes (standard Lc0 pattern: the handshake is
    static, ``readyok`` still waits for real readiness)."""
    for line in format_id_lines(_ENGINE_NAME, _ENGINE_AUTHOR):
        _println(line)
    _println(
        f"option name Hash type spin default {options.hash_mb} {_spin_range('Hash')}"
    )
    _println(f"option name Threads type spin default {options.threads} {_spin_range('Threads')}")
    _println(
        f"option name SearchWalkers type spin default {options.search_walkers} "
        f"{_spin_range('SearchWalkers')}"
    )
    _println(
        f"option name LeafGather type spin default {options.leaf_gather} "
        f"{_spin_range('LeafGather')}"
    )
    _println(f"option name UseVL type check default {'true' if options.use_vl else 'false'}")
    _println(
        "option name UseMultiGpuPUCV type check default "
        f"{'true' if options.use_multi_gpu_pucv else 'false'}"
    )
    _println(
        "option name PUCVPendingMode type combo default "
        f"{options.pucv_pending_mode} var legacy var virtual-mean"
    )
    _println(
        "option name SearchParallel type combo default "
        f"{options.search_parallel} var pucv var gumbel"
    )
    # Root-parallel Gumbel multi-GPU schedule (ignored unless SearchParallel=gumbel).
    # -1 = auto (open/min_vpa→VLGather, min_keep→#devices); 0 = off; >0 = fixed.
    _println(
        f"option name RPGOpenVPA type spin default {options.rpg_open_vpa} "
        f"{_spin_range('RPGOpenVPA')}"
    )
    _println(
        f"option name RPGMinVPA type spin default {options.rpg_min_vpa} "
        f"{_spin_range('RPGMinVPA')}"
    )
    _println(
        f"option name RPGMinKeep type spin default {options.rpg_min_keep} "
        f"{_spin_range('RPGMinKeep')}"
    )
    _println(
        "option name RPGOpenBudgetFrac type string default "
        f"{options.rpg_open_budget_frac}"
    )
    _println(f"option name VLGather type spin default {options.vl_gather} {_spin_range('VLGather')}")
    _println(
        "option name VLStopAtPending type check default "
        f"{'true' if options.vl_stop_at_pending else 'false'}"
    )
    _println(f"option name MaxBatch type spin default {options.max_batch} {_spin_range('MaxBatch')}")
    _println(
        f"option name EvalCacheEntries type spin default {options.eval_cache_entries} "
        f"{_spin_range('EvalCacheEntries')}"
    )
    _println(
        f"option name GumbelLeafCache type spin default {options.gumbel_leaf_cache} "
        f"{_spin_range('GumbelLeafCache')}"
    )
    _println(f"option name MultiPV type spin default {options.multi_pv} {_spin_range('MultiPV')}")
    _println(f"option name UCI_ShowWDL type check default {'true' if options.show_wdl else 'false'}")
    _println(
        f"option name MoveOverheadMs type spin default {options.move_overhead_ms} "
        f"{_spin_range('MoveOverheadMs')}"
    )
    _println(
        "option name ClockBatchMarginSigmas type string default "
        f"{options.clock_batch_margin_sigmas}",
    )
    _println("option name SyzygyPath type string default <empty>")
    _println(f"option name Syzygy50MoveRule type check default {'true' if options.syzygy_50_move_rule else 'false'}")
    _println("option name LogFile type string default <empty>")
    _println(f"option name Ponder type check default {'true' if options.ponder else 'false'}")
  # Search-parameter surface (mcts/search_options.py). Declared from the ONE
  # registry so the advertised name/type/default cannot drift from the handler
  # that parses it or from the `searchconfig` readback that reports it.
  # MinibatchSize / CPuct / CPuctFactor / CPuctBase are declared there too, so
  # they are deliberately absent from the hand-written block above.
    for opt in SEARCH_OPTIONS:
        _println(opt.declaration(options.search_value(opt.field)))
    _println(format_uciok())

# Tight (e.g. 5s) timeouts let a slow stop orphan a thread that emits a
# stale bestmove against the next board — a cold CUDA-graph compile on
# the first search is ~3-4s on its own.
_JOIN_TIMEOUT_S = 30.0
# `debug on` (#1787): stop arrival times kept for the last this-many search
# generations (a parked search outlives later ones; see `_stop_seen`).
_STOP_SEEN_KEEP_GENS = 8
# A `go` waits for the worker at most this fraction of its own hard deadline
# (clamped to [_GO_WAIT_MIN_S, _JOIN_TIMEOUT_S]), or _GO_WAIT_NO_CLOCK_S with no
# clock, then answers from the busy-worker fallback. Normally the previous
# search has already exited and the wait is zero. On a very short clock the
# floor itself shrinks to _GO_WAIT_MAX_SHARE of the deadline, so the wait plus
# a fallback's fresh eval (<= a tenth of what is left) stays inside the clock.
_GO_WAIT_FRACTION = 0.1
_GO_WAIT_MIN_S = 0.1
_GO_WAIT_MAX_SHARE = 0.25
_GO_WAIT_NO_CLOCK_S = 1.0
# The wait above is sized from what is LEFT of the deadline once the `go`'s age
# (queued behind earlier commands) is taken off, never less than this: a
# healthy search stops within its current chunk. With less than this left, a
# live search is parked at once (no wait) and the `go` answered from the
# busy-worker fallback.
_GO_WAIT_STOP_FLOOR_S = 0.01
# A `go` whose worker is held only by something ALREADY answered -- a search the
# deadline watchdog answered (#1726), a parked orphan, a fresh-eval helper that
# overran -- waits for it up to what is left of its deadline less this reply
# reserve, not just the share above (#1756). Such an owner ends after its
# current network batch or eval; nothing of this go's own search is at stake by
# waiting, and the busy-worker fallback it would otherwise get reads no
# evaluator (C on #1763: the NEXT go was answered busy first-legal whenever it
# came within about 0.5 s of a go that reached the watchdog). Joined, the go
# searches what is left or answers at once from the free worker. The reserve
# covers that answer's fresh eval (`_AT_ONCE_MOVETIME_EVAL_S`) or the busy
# fallback's bounded table probe (`_FALLBACK_TB_TIMEOUT_S`).
_ANSWERED_OWNER_RESERVE_S = 0.03
# ... and never longer than the leftover can be expected to take (review E on
# #1775, F-1): `_ANSWERED_OWNER_CHUNKS` x the measured smallest chunk, at most
# `_ANSWERED_OWNER_WAIT_CAP_S` (also the bound with no measurement). A wedged
# owner never ends: waiting it out to the deadline cost every move its hard
# deadline (1.4x the soft budget at 60+1) and held stop / quit for up to 30 s.
_ANSWERED_OWNER_CHUNKS = 4.0
_ANSWERED_OWNER_WAIT_CAP_S = 1.0
# While a go waits for an answered owner it looks this often for a waiting
# stdin line (`Engine.input_waiting`) and gives way to it at once: `stop`,
# `quit`, `isready` or a new position are read, not held behind the wait.
_GO_WAIT_INPUT_POLL_S = 0.01
# The one fresh root eval a fallback may run: at most this long (and at most a
# tenth of the remaining clock), then first-legal. A hung evaluator must not
# withhold the bestmove.
_FRESH_EVAL_TIMEOUT_S = 0.15
# Its helper thread's name: an orphaned one is named as such in a rejection.
_FRESH_EVAL_THREAD_NAME = "uci-fresh-eval"
# The first isready after `ucinewgame` times the minimal chunk again when its
# price is high (`_retime_min_chunks`); `readyok` waits for that at most this
# long (one such chunk took 320-410 ms on a loaded CPU, #1763).
_RETIME_WAIT_S = 1.0
_RETIME_THREAD_NAME = "uci-retime"
# A no-time-to-search answer (`_answer_clock_exhausted`) tries a fresh root eval
# only when at least this much of the clock is left for it; below that the eval
# helper would be abandoned mid-call and hold the worker into the next move.
_CLOCK_EXHAUSTED_MIN_EVAL_S = 0.005
# ... and spends on it at most this share of the clock left after MoveOverheadMs
# (never less than `_CLOCK_EXHAUSTED_EVAL_FLOOR_S`): in sudden death every
# remaining move may be answered this way, and an eval at the 150 ms fallback cap
# (a slow device) would drain a 900 ms clock in six moves.
_CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE = 0.05
_CLOCK_EXHAUSTED_EVAL_FLOOR_S = 0.01
# ... except when a ``movetime`` is what binds (no side clock tighter than it):
# then the one fresh eval always gets at least this long, even past the
# movetime's last moment. That answer is either a `go` that queued until its
# movetime was gone or a movetime too short to search; without the eval it was
# the FIRST legal move (it played g1h1 with Ra8# on the board, and walked a king
# away from an attacked queen). A movetime has no flag to fall, so a bounded
# 30 ms overrun (the default MoveOverheadMs) buys the net's move; an eval that
# has not finished by then still falls back to the first legal move. A clock
# that binds keeps the share above: there an overrun loses the game.
_AT_ONCE_MOVETIME_EVAL_S = 0.03
# The queued-go gate (#1779): a `go` that waited is answered at once when less
# than a minimal search is left of its deadline. A minimal search costs the
# worker's measured price (`SearchWorker.fastest_min_chunk_ms`, one 16-sim
# chunk at the fastest this process has timed) plus this much to finish (the
# info line and bestmove); never more than the fixed `_MIN_DEADLINE_MS` it
# replaces. On the GPU a 16-sim chunk costs a few ms, so a 20 ms deadline that
# waited 1-2 ms (a thread join) is searched instead of answered unsearched.
_QUEUED_GATE_FINISH_MS = 8.0
# The board-only tiers every unsearched answer starts with: a search's own first
# two answers, in its order (#1749): a mate in one, then the root tablebase's
# exact move. They read only the board (and the tables), so the busy-worker /
# failed-search fallback runs them too (#1756) -- it answered a non-mating move
# with a mate on the board, and a non-table move on a table root.
_BOARD_TIERS: tuple[tuple[str, str], ...] = (
    ("mate_in_one", "mate_in_one_bestmove"),
    ("tablebase", "tablebase_root_bestmove"),
)
# The fallback route's tablebase probe is bounded (the at-once gate's, with the
# worker free, is not): a table's first touch took 2.8-25.5 ms on CPU (warm
# 0.7-1.7 ms), and the C root probe serialises behind a search's own. With a
# clocked budget: at most this long (and at most that budget). With no budget
# and no fresh eval allowed -- the watchdog, which answers 8 ms before the
# flag, a parked search, a ponder miss -- only a warm probe fits.
_FALLBACK_TB_TIMEOUT_S = 0.03
_FALLBACK_TB_WARM_S = 0.003
_TB_PROBE_THREAD_NAME = "uci-tb-fallback"
# Deadline watchdog (see `_DeadlineWatchdog`): it answers a clocked `go` the
# search is not going to answer in time, and leaves a search that is making
# progress alone. Two thresholds, both from the moment the clock started:
#   EARLY (needs no progress): past the search's own hard deadline AND no chunk
#     completed for S = clamp(K x chunk_ms, S_FLOOR, S_CEIL) ms. chunk_ms is the
#     slowest chunk this search has completed (inter-chunk wall time); before
#     its second chunk, recent healthy searches' slowest chunk; before its
#     FIRST chunk, recent healthy searches' phase-start-to-first-chunk time
#     (root eval, tree setup and compaction included, typically 2-4x a chunk).
#     "Recent" is a running max that decays x0.9 per search, so
#     one quick search does not shrink the scale. With no previous search,
#     S = _WATCHDOG_STALL_NO_ESTIMATE_MS. A
#     search the watchdog answered (silenced) never sets these. A healthy search
#     completes a chunk every ~chunk_ms and stops at the first chunk boundary
#     after the deadline, so it is at most one chunk from a heartbeat when it
#     answers.
#   LAST MOMENT (unconditional): the move's real budget (movetime, or the
#     remaining clock) minus M = _WATCHDOG_LAST_MOMENT_MS, never before the
#     search's own deadline. M is the watchdog's wake-up latency plus its
#     answer: wake latency measured during real CPU searches is p99 0.37 /
#     max 0.73 ms, p99 2.2 ms beside a Python thread holding the GIL half the
#     time, and up to one 5 ms GIL switch interval beside one that never yields;
#     on a loaded host under injected search stalls one answer came 4.4 ms
#     after its 3 ms mark, past the hard limit, so M is 3 ms + one switch
#     interval. The answer (snapshot or cached-prior read, two lines) is under
#     0.5 ms. A search that has not answered by then would answer in the last
#     M ms of its budget at best, and the watchdog's answer is out no later.
#     A hang is normally caught much earlier, by the EARLY rule.
_WATCHDOG_STALL_CHUNKS = 4.0
_WATCHDOG_STALL_FLOOR_MS = 300.0
_WATCHDOG_STALL_CEIL_MS = 2000.0
_WATCHDOG_STALL_NO_ESTIMATE_MS = 1000.0
_WATCHDOG_SCALE_DECAY = 0.9
_WATCHDOG_LAST_MOMENT_MS = 8.0
# Watchdog answers that are a searched move (not counted in
# `bestmove_fallback_used`), by source, with the words its line uses.
_WATCHDOG_SEARCHED_SOURCES = {
    "ponder_tree": "from the ponder tree",
    "last_pv": "from the search's last chunk",
}
# A ponder phase's chunks are capped at this share of the clock (less
# MoveOverheadMs) of the move ponderhit starts (`_ponder_chunk_cap_ms`).
_PONDER_CHUNK_BUDGET_FRACTION = 0.25
# A `movetime` search's deadline sits at least this far before the watchdog's
# last moment (`_fit_movetime_limits`), the movetime analogue of the clock's
# `_CLOCK_SEARCH_SLACK_MS`: a search answers up to one small chunk plus its
# result build after its deadline. With the deadline AT the last moment
# (`go movetime 28`, 20 ms deadline) the watchdog answered 10-12 of 12 moves on
# a loaded CPU, each one a counted fallback; 12 ms of slack (`movetime 40`) still
# lost 2 of 12; at 22 ms (`movetime 50`) none in any mode. Below 48 ms there is
# no room for a 20 ms search and this slack, and the move is answered at once.
_MOVETIME_FINISH_SLACK_MS = 20.0
# `close()` waits this long for a search / helper; a thread still alive after
# that is left to `__main__`, which hard-exits instead of finalizing under it.
_SHUTDOWN_JOIN_S = 3.0

# After a device fault every rebuilt pool leaves its old worker
# threads parked with their evaluators (``uci.wedge``): about one thread per
# device and ~30 MB RSS per rebuild on CPU, and the old evaluators' device
# memory on GPU. Option changes that rebuild are refused (announced) once this
# many threads are parked; a restart frees them.
_PARKED_REBUILD_CAP = 16


# (options snapshot, `SearchWorker.search_state()` or None for a test double)
_SetoptionSnapshot = tuple["EngineOptions", object]

# Consecutive fallback moves that mark the engine unhealthy (see
# `_note_fallback_phase`). Every published unsearched move counts: a raised
# search, a solved root without a witness, a ponder transition past its
# deadline, a reply-only answer for a `go` whose handler raised, and a
# busy-worker answer. Nothing is rebuilt mid-game; an unhealthy engine keeps
# answering every `go` and is rebuilt and re-checked at the next game boundary.
_UNHEALTHY_FALLBACK_STREAK = 3


class SearchNotQuiescent(TimeoutError):
    """The search still owns the worker; mutation and teardown must wait."""


#: An ``info string`` SyzygyPath refusal is not cut before this: it names every
#: stray file the operator must remove or rename.
_TB_REFUSAL_LIMIT = 8000

#: How long `setoption SyzygyPath` waits for an in-flight root tablebase probe
#: before re-initialising (or freeing) the C table set, whose write lock waits
#: for that probe (#1781). A cold 6-man root probe takes hundreds of ms; a probe
#: still running after this is stuck, and the change is refused, not left to
#: block the command thread (`_await_tb_probe_for_path_change`).
_SYZYGY_PATH_PROBE_WAIT_S = 2.0
#: The wait above checks for a queued `quit` at least this often.
_SYZYGY_PATH_WAIT_SLICE_S = 0.05


def _one_line(exc: BaseException, limit: int = 300) -> str:
    """``Type: message`` on one line, for an ``info string``.

    A GUI parses stdout line by line; a multi-line exception message (torch's
    are) would put free text on lines that do not start with a UCI keyword.
    """
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= limit else text[: limit - 3] + "..."

# Status flags of an UNREACHABLE but playable position: legal moves exist and
# the king predicate holds, but the C move generator's assumptions are not
# guaranteed, so `_validated_position` accepts these only when the C board and
# python-chess agree on the legal-move set (`_movegen_disagreement`).
# `position.Status` carries python-chess's flag NAMES but not its integer
# values, so flags are only ever handled through this module's `Status`.
_TOLERATED_STATUS = (
    Status.TOO_MANY_WHITE_PAWNS
    | Status.TOO_MANY_BLACK_PAWNS
    | Status.TOO_MANY_WHITE_PIECES
    | Status.TOO_MANY_BLACK_PIECES
    | Status.IMPOSSIBLE_CHECK
    | Status.TOO_MANY_CHECKERS
)

# The order `_status_names` lists flags in: python-chess's `Status` member
# order, so a rejection reads exactly as it did when python-chess admitted
# positions.
_STATUS_ORDER: tuple[Status, ...] = (
    Status.NO_WHITE_KING, Status.NO_BLACK_KING, Status.TOO_MANY_KINGS,
    Status.TOO_MANY_WHITE_PAWNS, Status.TOO_MANY_BLACK_PAWNS, Status.PAWNS_ON_BACKRANK,
    Status.TOO_MANY_WHITE_PIECES, Status.TOO_MANY_BLACK_PIECES, Status.BAD_CASTLING_RIGHTS,
    Status.INVALID_EP_SQUARE, Status.OPPOSITE_CHECK, Status.EMPTY,
    Status.TOO_MANY_CHECKERS, Status.IMPOSSIBLE_CHECK,
)


def _combo_refusal(option: str, value: str, choices: tuple[str, ...], current: str) -> str:
    """The `info string` for a combo value the option does not have."""
    return (f"info string {option}: {value.strip()!r} is not one of "
            f"{' / '.join(choices)}; keeping {current}")


def _status_names(status: Status) -> str:
    return ", ".join(
        str(flag.name).lower().replace("_", " ")
        for flag in _STATUS_ORDER
        if flag & status
    )


_CASTLING_BITS = ((1, _ints.H1), (2, _ints.A1), (4, _ints.H8), (8, _ints.A8))  # C: K Q k q


def _py_board_state(board: chess.Board) -> tuple[int | bool | None, ...]:
    """Everything the C board holds about a position, read from python-chess."""
    rights = board.clean_castling_rights()
    return (
        int(board.occupied_co[_ints.WHITE]), int(board.occupied_co[_ints.BLACK]),
        int(board.pawns), int(board.knights), int(board.bishops), int(board.rooks),
        int(board.queens), int(board.kings), board.ep_square,
        sum(bit for bit, sq in _CASTLING_BITS if rights & _ints.BB_SQUARES[sq]),
        bool(board.turn),
    )


def _c_board_state(cb: _CBoard) -> tuple[int | bool | None, ...]:
    """The same fields as `_py_board_state`, read from a ``CBoard``."""
    ep = cb.ep_square
    return (
        int(cb.occ_white), int(cb.occ_black), int(cb.pawns), int(cb.knights),
        int(cb.bishops), int(cb.rooks), int(cb.queens), int(cb.kings),
        None if ep is None else int(ep), int(cb.castling), bool(cb.turn),
    )


def _movegen_disagreement(board: chess.Board) -> str | None:
    """None when ``CBoard`` and python-chess hold the same position for
    ``board``, generate the same legal moves (as 4672 action ids), and reach
    the same position after every one of them (all six piece bitboards, both
    colour masks, en-passant square, castling rights, side to move); else a
    one-line description of the first difference."""
    from chess_anti_engine.encoding._lc0_ext import CBoard

    try:
        cb = CBoard.from_board(board)
        c_ids = {int(i) for i in cb.legal_move_indices()}
    except Exception as exc:
        return f"the C board cannot load it ({_one_line(exc)})"
    if _c_board_state(cb) != _py_board_state(board):
        return "the C board disagrees with python-chess on the position itself"
    py_ids = {move_to_index(mv, board) for mv in board.legal_moves}
    if c_ids != py_ids:
        return (
            f"the C move generator disagrees with python-chess "
            f"({len(c_ids)} vs {len(py_ids)} legal moves)"
        )
    for move in board.legal_moves:
        after = board.copy(stack=False)
        after.push(move)
        c_after = cb.copy()
        c_after.push_index(move_to_index(move, board))
        if _c_board_state(c_after) != _py_board_state(after):
            return f"the C board disagrees with python-chess on {move.uci()}'s result"
    return None


def _ep_square_is_real(position: Position) -> bool:
    """The en-passant square is one a double push COULD have left: on the
    right rank, the enemy pawn that pushed stands behind it, and a capture on
    it is legal. Only the squares the push passed over can be wrong (occupied
    start square), which python-chess and the C board both ignore."""
    ep = position.ep_square
    if ep is None:
        return False
    white = position.turn
    if ep // 8 != (5 if white else 2):
        return False
    behind = ep - 8 if white else ep + 8
    # A legal capture on it is exactly what makes the legal-mode FEN print it.
    return (position.piece_at(behind) == ("p" if white else "P")
            and position.fen().split()[3] != "-")


def _illegal_searchmoves(position: Position, searchmoves: tuple[str, ...]) -> list[str]:
    """The ``go searchmoves`` entries that are not a legal move of
    ``position``, in their order (#1831 slice 4: read on `Position`, as
    python-chess's ``Move.from_uci(uci) in board.legal_moves`` read them --
    king-takes-own-rook castling counts as the castle)."""
    legal = set(position.legal_moves())
    return [uci for uci in searchmoves
            if uci not in legal and _castling_as_two_square_move(position, uci) not in legal]


# The castling field, read by one rule (#1831 slice 3): each letter names one
# standard right -- K / Q / k / q, or the Shredder / X-FEN file letter of the
# standard rook, H / A / h / a -- and a field naming each right at most once,
# White's letters before Black's (the shape python-chess's FEN reader
# required), is accepted in any order and style and printed as its ``KQkq``
# subsequence, with a note when that changed it. Order and letter style carry
# no meaning, so a field python-chess accepted that way is not refused here.
# Refused, each with its own message: a right named twice (``KK``, ``HK``:
# python-chess guessed one right, the producer meant something else), Black's
# letters first (``hA``, ``kqKQ``: python-chess refused those too), and a B-G
# file letter (an inner rook: Chess960 only).
_STANDARD_RIGHT = {"K": "K", "Q": "Q", "k": "k", "q": "q", "H": "K", "A": "Q", "h": "k", "a": "q"}
_CASTLING_LETTER = re.compile(r"[KQkqA-Ha-h]+")


def _castling_field_as_kqkq(fen: str) -> tuple[str, str] | str | None:
    """The FEN's castling field read by the rule above: None when it is
    ``-``, already a ``KQkq`` subsequence, or not made of castling letters at
    all (`from_fen` then names it); ``(the FEN with the field in KQkq
    letters, the note)`` when it was respelled; else the refusal's reason. A
    right whose king or rook has left is dropped afterwards, with a note, by
    the same normalisation as a stale ``KQkq`` right."""
    fields = fen.split()
    if len(fields) < 3:
        return None
    field = fields[2]
    if field == "-" or _CASTLING_LETTER.fullmatch(field) is None:
        return None
    inner = sorted({ch for ch in field if ch not in _STANDARD_RIGHT})
    if inner:
        return (f"castling field {field!r}: file letter {inner[0]!r} names an inner rook; "
                "Shredder file letters are read only for the a/h rooks (H/A/h/a) and "
                "Chess960 is not supported")
    first_black = next((i for i, ch in enumerate(field) if ch.islower()), len(field))
    if any(ch.isupper() for ch in field[first_black:]):
        return f"castling field {field!r}: White's letters must come before Black's"
    rights = [_STANDARD_RIGHT[ch] for ch in field]
    twice = sorted({r for r in rights if rights.count(r) > 1}, key="KQkq".index)
    if twice:
        return f"castling field {field!r} names the {twice[0]} right twice"
    normalised = "".join(ch for ch in "KQkq" if ch in rights)
    if normalised == field:
        return None
    fields[2] = normalised
    style = "Shredder castling field" if any(ch in "HAha" for ch in field) else "castling field order"
    return " ".join(fields), f"normalised {style} {field} -> {normalised}"


_UCI_SQUARES = frozenset(f + r for f in "abcdefgh" for r in "12345678")


def _uci_is_well_formed(uci: str) -> bool:
    """Whether ``uci`` is a UCI move string at all, by python-chess's
    ``Move.from_uci`` rule (the null move, drops and king/pawn promotions
    included: those are well formed, merely never legal here). Keeps the two
    rejection texts -- "not valid UCI" and "illegal in <fen>" -- where they
    were."""
    if uci == "0000":
        return True
    if len(uci) == 4 and uci[1] == "@":
        return uci[0].lower() in "pnbrqk" and uci[2:] in _UCI_SQUARES
    if len(uci) not in (4, 5):
        return False
    if uci[0:2] not in _UCI_SQUARES or uci[2:4] not in _UCI_SQUARES or uci[0:2] == uci[2:4]:
        return False
    return len(uci) == 4 or uci[4] in "pnbrqk"


def _king_count_reason(position: Position) -> str | None:
    """`unsearchable_king_reason` for a `Position`: exactly one king per side.
    (`Position` refuses python-chess's ``~`` promoted marker at parse, so the
    other half of that predicate cannot arise.)"""
    for n_kings, name in zip(position.king_counts(), ("white", "black"), strict=True):
        if n_kings != 1:
            return f"{name} has {n_kings} kings, need exactly 1"
    return None


# Advertised (and now enforced) floor for the `Hash` UCI option, in MB. Keep this
# in step with the `min` field `emit_handshake` prints — the two disagreeing is
# exactly the defect this constant closes.
_MIN_HASH_MB = 1024

# The ONE table of hand-written spin-option bounds. `emit_handshake` prints these
# numbers as `min`/`max` and every setoption handler clamps to them, so what a GUI
# is told and what the engine accepts cannot drift. The maxima used to be printed
# and never enforced: `MaxBatch 50000000` reached the evaluator factory, tried to
# allocate 2.2 TB of pinned input and killed the process. Registry search options
# (mcts/search_options.py) carry their own lo/hi and are range-checked by
# `_parse_search_value`; they are deliberately not repeated here.
_SPIN_BOUNDS: dict[str, tuple[int, int]] = {
    "Hash": (_MIN_HASH_MB, 524288),
    "Threads": (1, 64),
    "SearchWalkers": (1, 64),
    "LeafGather": (1, 64),
    "RPGOpenVPA": (-1, 4096),
    "RPGMinVPA": (-1, 4096),
    "RPGMinKeep": (-1, 64),
    "VLGather": (32, 4096),
    "MaxBatch": (64, 8192),
    "EvalCacheEntries": (0, 1048576),
    "GumbelLeafCache": (0, 1048576),
    "MultiPV": (1, 256),
    "MoveOverheadMs": (0, 5000),
}


def _spin_range(name: str) -> str:
    lo, hi = _SPIN_BOUNDS[name]
    return f"min {lo} max {hi}"

# The one registry field whose EngineOptions attribute does not match its name:
# `CPuct` predates the registry and stores into `cpuct`. Renaming the attribute
# would churn `__main__` and three tests for nothing.
_SEARCH_ATTR: dict[str, str] = {"c_puct": "cpuct"}


def _search_default(field: str) -> float:
    """The registry's default for ``field``, as an EngineOptions field default.

    Sourced rather than retyped on purpose: a retyped default silently drifts
    from the code default, and then the handshake advertises a number the
    engine is not running.
    """
    for opt in SEARCH_OPTIONS:
        if opt.field == field:
            return float(opt.default)
    raise KeyError(field)


def _search_default_str(field: str) -> str:
    """``_search_default`` for a ``combo`` option, whose values are strings."""
    for opt in SEARCH_OPTIONS:
        if opt.field == field:
            return str(opt.default)
    raise KeyError(field)


@dataclass
class EngineOptions:
  # Soft cap on MCTS tree memory in MB. Allocated lazily — the tree only
  # grows to what a search actually needs, so this is a ceiling, not a
  # reservation. Tree reuse refuses to extend a tree past half this value
  # (see ``advance_root``), rebuilding fresh instead, so memory stays
  # bounded without the mid-game search collapse that hitting the hard cap
  # would cause. It is NOT a bounded transposition table; we rebuild rather
  # than evict.
    hash_mb: int = 16384
  # The GUI-facing UCI `Threads` value. Stored and echoed, NEVER read by the
  # search: a GUI sends it from its own CPU-thread setting, and letting it pick
  # the search algorithm moved tournament play off the validated Gumbel path.
    threads: int = 1
  # `SearchWalkers` / `--walkers`: advertised and accepted for existing GUIs
  # and configs, always 1. The PUCT walker pool a value above 1 selected is
  # deleted (#1786); a request above 1 is announced and runs as 1. Anything
  # else is refused at construction (`__post_init__`).
    search_walkers: int = 1
  # `LeafGather` / `--walker-gather`: advertised, accepted and echoed; no
  # effect (it sized the deleted walker pool's batch, #1786), said so when set.
    leaf_gather: int = DEFAULT_LEAF_GATHER
  # Single-thread async-pipeline batched-VL PUCT. Active only with a 2-slot
  # inplace-async evaluator. Bench: +112% over sync classic Gumbel (54k vs 26k
  # nps on a 10-layer model). Set via UCI `UseVL`.
    use_vl: bool = False
  # Multi-GPU shared-tree PUCT. Active only when the executable supplied
  # per-device evaluator factories; otherwise the option is accepted but
  # cannot install a pool. Set via UCI `UseMultiGpuPUCV`.
    use_multi_gpu_pucv: bool = False
  # Pending accounting for batched PUCV paths. `legacy` keeps the existing
  # absolute virtual-loss scoring; `virtual-mean` treats in-flight leaves as
  # virtual-mean samples. Set via UCI `PUCVPendingMode`.
    pucv_pending_mode: str = "legacy"
  # Which multi-GPU search mode drives multi-device searches: `pucv` =
  # shared-tree PUCT+virtual-loss pool (throughput baseline), `gumbel` =
  # root-parallel Gumbel over evaluator groups (quality-preserving; the
  # validated sequential-halving root semantics). Requires >= 2 devices;
  # single-device configs always run the classic paths. Set via UCI
  # `SearchParallel`.
    search_parallel: str = "pucv"
  # Root-parallel Gumbel multi-GPU util schedule (SearchParallel=gumbel only).
  # UCI: RPGOpenVPA / RPGMinVPA / RPGMinKeep / RPGOpenBudgetFrac.
  # -1 = auto (open & min_vpa → VLGather, min_keep → n_groups); 0 = off;
  # >0 = fixed. Fat auto defaults close ~20% of the RPG↔PUCV nps gap vs thin SH.
    rpg_open_vpa: int = -1
    rpg_min_vpa: int = -1
    rpg_min_keep: int = -1
    rpg_open_budget_frac: float = 0.50
  # Lc0-style Cpuct scaling (PUCT descent). factor<=0 → fixed cpuct.
  # Live via UCI CPuct / CPuctFactor / CPuctBase; also set on SearchWorker._cfg.
    # Lc0 classic defaults (play).
    cpuct: float = 1.75
    cpuct_factor: float = 3.89
    cpuct_base: float = 38739.0
  # Sims per pipeline submit when `UseVL=true`. Sweet spot 384-768 for
  # the 384-dim 10-layer model on RTX 5090. Set via UCI `VLGather`.
    vl_gather: int = 512
  # `UseVL` on one device: keep one batch in flight and end it at the first
  # leaf already waiting in it, instead of evaluating and counting that leaf
  # again. Slower per node, near-sequential PUCT. Set via UCI `VLStopAtPending`.
    vl_stop_at_pending: bool = False
  # Hardware-side max batch: the largest leaf-batch shape the evaluator
  # allocates buffers + CUDA-graph captures for. Changing it rebuilds
  # the evaluator + re-warmup (5-10s stall). Set via UCI `MaxBatch`.
    max_batch: int = 1024
  # Encoded eval-cache size. 0 = disabled. Covers plain evaluate_encoded
  # and the single-thread PUCV in-place path.
    eval_cache_entries: int = 0
  # Cross-ply leaf cache of the classic Gumbel path (mcts/leaf_cache.py), in
  # entries; 0 = off. Execution-only: the same search with fewer rows sent to
  # the network. Kept per network and bound to its identity on every chunk.
  # Read on the next chunk; set via UCI `GumbelLeafCache`.
    gumbel_leaf_cache: int = 0
  # Minibatch target the C gumbel state machine aims for before flushing
  # leaves to GPU eval. 0 = C-side default (GSS_GPU_BATCH = 1024). Live
  # update; takes effect on the next chunk.
    minibatch_size: int = 0
  # Number of top-ranked lines to emit per info tick. 1 = classic single
  # PV (no `multipv` field). >1 emits N lines each tagged `multipv k`.
    multi_pv: int = 1
  # Emit a `wdl W D L` field (per-mille) on each info line. Derived
  # per-line from that line's Q plus a shared draw-rate estimate from
  # the root NN evaluation. Off by default to keep info strings compact.
    show_wdl: bool = False
  # Milliseconds reserved per move for UCI/GUI overhead. Subtracted from
  # the computed deadline before search starts; keeps us off the clock
  # in fast games.
    move_overhead_ms: int = 30
  # Batch-time-variance clock margin, in std-devs of measured chunk wall-time.
  # A chunk (GPU batch) can't be stopped mid-flight, so a slow one can overrun a
  # tight deadline; the search reserves mean + this*std of chunk time before the
  # hard deadline on clock games. 0 disables (restores the pre-margin behavior).
  # See chess_anti_engine/uci/search.py:_BATCH_MARGIN_SIGMAS.
    clock_batch_margin_sigmas: float = 2.0
  # Syzygy semantics: when true, cursed-win/blessed-loss count as draws
  # (matches 50-move-rule play). When false, treat them as decisive
  # (theoretical result — useful for correspondence / analysis).
    syzygy_50_move_rule: bool = True
  # Optional log-file path. When set, stderr logs are mirrored to this
  # file so Windows GUIs (which swallow stderr) can surface diagnostics.
    log_file: str = ""
  # Syzygy tablebase directory path(s). Multiple paths separated by
  # OS-conventional separators (';' on Windows, ':' elsewhere) per the
  # de-facto UCI convention. Empty means disabled.
    syzygy_path: str = ""
  # Ponder gates whether we compute/emit a `ponder` suffix in `bestmove`.
  # If a GUI sends `go ponder` anyway, the engine still honors the command;
  # this option controls advertised ponder metadata, not command parsing.
  # Default off — safer for fixed-time match play.
    ponder: bool = False
  # Visit-margin early-abort aggressiveness (Lc0 smart-pruning factor). 1.0 is
  # the ~provable bound (stop only when the runner-up cannot catch up given
  # every remaining sim); < 1.0 stops earlier on the bet that it won't, banking
  # time. The clock backstop (deadline) is unaffected. Tuning knob — sweep it.
    abort_factor: float = 1.0
  # Per-move time-budget multiplier. > 1.0 schedules more time per move, relying
  # on the abort to bank it back on easy moves; the 50%-of-remaining ceiling
  # still caps each move. 1.0 keeps the conservative allocation. Off by default
  # until validated by a real time-control gauntlet.
    time_budget_scale: float = 1.0
  # Soft-target fraction of the hard clock budget at which a settled move banks
  # the rest (Lc0 optimum-time). 0.7 is the validated default; 0 turns the
  # visit-margin abort fully off (spend the whole deadline — the pre-time-mgmt
  # baseline). Clamped to (0, 1]. Tuning knob — sweep alongside abort_factor.
    optimum_fraction: float = _OPTIMUM_FRACTION
  # Upper cap on the pieces-driven moves estimate (conservatism guard; the
  # estimate tops out near 30, so this normally does not bind). Ignored when the
  # GUI sends movestogo. The allocation itself is driven by material, not this.
    moves_horizon: int = _DEFAULT_MOVES_REMAINING

  # ── search-parameter surface (mcts/search_options.py) ────────────────────
  # One attribute per registry entry, named after `SearchOption.field`, so the
  # handshake / handler / readback all address the same store. Defaults are
  # taken from the registry rather than retyped: a retyped default that drifts
  # from the code default is a handshake that lies about what the engine runs,
  # and `test_advertised_defaults_match_the_live_worker` fails on it.
  # `c_puct` maps to the pre-existing `cpuct` attribute (see _SEARCH_ATTR).
    policy_temp: float = _search_default("policy_temp")
    c_scale: float = _search_default("c_scale")
    c_visit: float = _search_default("c_visit")
    c_scale_root: float = _search_default("c_scale_root")
    c_visit_root: float = _search_default("c_visit_root")
    q_visit_exp_root: float = _search_default("q_visit_exp_root")
    halving_div: int = int(_search_default("halving_div"))
    topk: int = int(_search_default("topk"))
    root_noise_scale: float = _search_default("root_noise_scale")
    chunk_sims: int = int(_search_default("chunk_sims"))
    vloss_weight: int = int(_search_default("vloss_weight"))
    fpu_reduction: float = _search_default("fpu_reduction")
    repetition_draw: str = _search_default_str("repetition_draw")
    q_spread_floor: float = _search_default("q_spread_floor")
    interior_raw_value: bool = bool(_search_default("interior_raw_value"))
    history_fill: bool = bool(_search_default("history_fill"))

    def __post_init__(self) -> None:
        if int(self.search_walkers) != 1:
            raise ValueError(
                f"EngineOptions(search_walkers={self.search_walkers}): the walker pool is "
                "deleted (#1786); SearchWalkers runs as 1 -- map the request first "
                "(`setoption SearchWalkers` / `--walkers` announce and do that)"
            )

    def search_value(self, field: str) -> SearchValue:
        """The configured value of one registry field."""
        return getattr(self, _SEARCH_ATTR.get(field, field))

    def set_search_value(self, field: str, value: SearchValue) -> None:
        setattr(self, _SEARCH_ATTR.get(field, field), value)


class RebuildEvaluator(Protocol):
    """Evaluator factory: a fresh, warmed primary at ``max_batch`` rows."""

    def __call__(self, max_batch: int, eval_cache_entries: int = 0, /) -> BatchEvaluator: ...


class Engine:
    def __init__(
        self,
        worker: SearchWorker,
        *,
        rebuild_evaluator: RebuildEvaluator | None = None,
        rebuild_multi_gpu_pucv_factories: (
            Callable[[int, int], list[Callable[[], BatchEvaluator]]] | None
        ) = None,
        search_devices: tuple[str, ...] | None = None,
        options: EngineOptions | None = None,
        gil_profile: bool = False,
        verify_evaluator: Callable[[Any], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # python-chess, the unreachable-root cross-check, resolved NOW: in the
        # engine process this runs on the build thread before `ready_at`, so no
        # `go` clock is running yet (`pychess_oracle`; #1889 review). Once per
        # process; either outcome is cached, so no later command imports it.
        pychess_oracle.resolve()
        self._worker = worker
  # The clock a `go`'s receipt, wait and at-once rule read (#1645). Production
  # passes nothing; a test passes a fake that advances only when told, ANCHORED
  # to `time.monotonic()`: the go's origin is handed on to the search thread
  # and the watchdog, which read the real clock.
        self._clock = clock
  # The health re-check's evaluator check (``__main__.health_check_evaluator``),
  # given the worker: empties its eval caches and reruns every compiled batch
  # shape on the evaluator it holds NOW.
        self._verify_evaluator = verify_evaluator
  # A compiled evaluator that meets a batch shape its warmup did not run
  # compiles / captures on the clock; say so (once per shape and device).
        set_cold_shape_hook(_report_cold_shape)
  # Where the multi-GPU pool's degrade-path announcements go (a dropped
  # device), and the device names they use; every later pool install reuses it.
        configure_notes = getattr(worker, "configure_device_notes", None)
        if callable(configure_notes):
            configure_notes(emit_info_string_unless_silenced, tuple(search_devices or ()))
  # Factory that takes a max_batch and returns a warmed-up evaluator
  # (model + devices are captured at construction).
  # When None, the MaxBatch setoption silently no-ops.
        self._rebuild_evaluator = rebuild_evaluator
        self._rebuild_multi_gpu_pucv_factories = rebuild_multi_gpu_pucv_factories
  # Device list backing the per-device factories, threaded through to the
  # root-parallel Gumbel pool so each group thread can set_device before
  # its factory compiles (cudagraph TLS). None when unknown (single device).
        self._search_devices = search_devices
        self._options = options if options is not None else EngineOptions()
        self._gil_probe = GilContentionProbe(interval_s=0.010) if gil_profile else None
        self._worker.set_max_tree_mb(self._options.hash_mb)
        self._leaf_tb_noted: str | None = None
        self._rule_noted: str | None = None
  # The C table-set generation this engine loaded (``tb_root``), released on
  # clear/close only while it is still the loaded one; and the refusal line
  # of a SyzygyPath the C prober refused, repeated on every isready.
        self._tb_generation: int | None = None
        self._tb_refusal: str | None = None
  # A `SyzygyPath` change refused because a probe did not return in time
  # (#1781): repeated once before the next `readyok`, then dropped.
        self._tb_path_change_refused: str | None = None
  # Set by setoption handlers that reshape the search path / evaluator
  # (UseVL/UseMultiGpuPUCV/VLGather/MaxBatch/
  # EvalCacheEntries). The build-time ``warmup_search`` runs BEFORE any
  # setoption is applied, so such a change leaves its cudagraph stale;
  # ``_handle_isready`` re-warms the configured path before ``readyok``
  # so the first real ``go`` never pays cold capture on the clock.
        self._warmup_dirty = False
  # Search-phase exceptions that selected a bestmove fallback. A ponder
  # fallback may be replaced after ponderhit; its fault still counts. Every
  # increment emits its phase; see the `bestmove_fallback_used` property.
        self._bestmove_fallback_used = 0
  # Times the C search DECLINED the root and the move came from the raw prior
  # with no simulation. Deliberately separate from the fault counter above —
  # see `_report_declined_root`.
        self._prior_only_roots = 0
  # Search phases in a row that published a fallback move (reset by any phase
  # that returns a searched result). See `_note_fallback_phase`.
        self._consecutive_search_failures = 0
  # Moves in a row the deadline watchdog answered, from any source (reset by a
  # phase that returns a searched result, `_note_searched_phase`). Separate from
  # the fallback streak: a `last_pv` / `ponder_tree` answer is a searched move,
  # not a fallback, but a move that runs to within 8 ms of its budget every
  # time is still the case the game-boundary re-check exists for (#1912 review).
        self._consecutive_watchdog_answers = 0
  # Solved roots whose proof named no move (`SolvedRootWitnessUnavailable`):
  # counted here, NOT in the streak above -- a property of the position.
        self._witness_unavailable_roots = 0
  # A ponder phase that fell back has not published anything yet: ponderhit
  # hands the move to a real phase, which then decides the streak. Only a
  # ponder reply that IS published (stop) counts. See `_run_search`.
        self._ponder_fallback_pending = False
  # Likewise a ponder phase that SEARCHED decides neither streak by itself: on
  # ponderhit the real phase answers the move, and only a searched answer may
  # reset the streaks -- else every ponderhit reset them before a real phase
  # the watchdog (or a fallback) answered, and with pondering on they never
  # reached the threshold (#1912 review 2a, Codex P2). On `stop` the ponder
  # result IS the published move; `_run_search` then applies the reset.
        self._ponder_searched_pending = False
  # Why the engine is unhealthy (None = healthy). Set after
  # `_UNHEALTHY_FALLBACK_STREAK` fallbacks in a row; cleared only by passing the
  # strict warmup at the next game boundary, after a synchronous evaluator
  # rebuild there. A failed re-check sets ``_exit_code`` and requests quit;
  # `__main__` exits with that code.
        self._unhealthy: str | None = None
        self._exit_code = 0
  # True from the first `go` until the next game boundary: `ucinewgame`, or a
  # `position` that starts a game (see `_handle_position`). The health re-check
  # and the exit it can trigger run only while this is False; the plain
  # re-warm after an option rebuild runs on ANY isready while the worker is free.
        self._in_game = False
  # Set by `ucinewgame`: the next free isready before a `go` may time the
  # minimal chunk again (`_retime_min_chunks`).
        self._retime_due = False
  # The GUI's position. `_position` is the single source of truth: admission
  # (`_validate_position`), move legality and the engine's own queries (side to
  # move, the game-boundary test) read it, and the search, its fallback and
  # watchdog tiers read a copy of it taken at each go (#1831 slice 7). There is
  # no python-chess projection of it any more (#1831 slice 8).
        self._position: Position = startpos()
  # Why the last `position` was rejected, or None. While set, every `go` answers
  # `bestmove 0000` (see `_handle_position`).
        self._position_error: str | None = None
        # The last accepted `position` (`_validate_position`'s prefix).
        self._last_validated: _ValidatedPosition | None = None
        self._search_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ponderhit_at: float | None = None
        self._ponderhit_event = threading.Event()
  # Set only by a GUI command that ends ponder (stop, ponderhit, quit,
  # or a command that waits out the search). A pool fault sets
  # ``_stop_event`` and then raises; that is not one of those commands.
        self._ponder_release = threading.Event()
  # While the current search is a `go ponder`, hold the "real" limits
  # here so ponderhit can swap them in.
        self._pending_real_limits: SearchLimits | None = None
        self._quit_requested = False
        self._closed = False
  # Monotonic counter bumped on every new `go`. Stored on the search
  # thread's frame to guard result publication. Worker writes are protected
  # by quiescence before any command changes the worker or starts another go.
        self._search_gen = 0
        self._state_lock = threading.Lock()
        self._warmup_done = threading.Event()
        self._warmup_done.set()
  # Called after every successful search-path warmup (startup and the isready
  # re-warm): the UCI entry point re-routes the stderr loggers a compile or a
  # lazily imported module installed meanwhile (#1774 review). Never raises
  # into the warmup.
        self.after_warmup: Callable[[], object] | None = None
  # `position` commands go here; the tree isn't advanced until `go` so
  # ponder mode can choose to back off one ply (see _handle_go).
        self._pending_fen: str | None = None
        self._pending_moves: list[str] = []  # UCI, as `_position` played them
  # What we actually descended the tree through. On the next `position`+
  # `go` pair, if pending-moves extend applied-moves we descend the
  # extras instead of rebuilding. On ponder, applied-moves is one ply
  # short of pending-moves.
        self._applied_fen: str | None = None
        self._applied_moves: tuple[str, ...] = ()
  # Set on `go ponder`: the last move of the position command, which
  # the opponent will play if we predicted correctly. On ponderhit, the
  # search thread advances the tree root by this move before switching
  # to time-bounded search.
        self._popped_ponder_move: str | None = None
  # The reply-only thread `_answer_failed_go` starts, while it is the current
  # search thread; ponderhit releases it like stop.
        self._fallback_reply_thread: threading.Thread | None = None
  # Search threads that outlived their join timeout and were superseded by a
  # fallback reply. They may still own the worker, so the quiescence barrier
  # waits for them too.
        self._orphan_threads: list[threading.Thread] = []
        # Owners that outlasted a whole go wait (`_owners_waited_out`).
        self._waited_out_owners: set[threading.Thread] = set()
        # Set by `__main__`: True while a stdin line waits unread. A go's wait
        # for an answered owner gives way to it (`_GO_WAIT_INPUT_POLL_S`).
        self.input_waiting: Callable[[], bool] | None = None
  # Set by the UCI main loop: a `quit` has been read and is queued behind the
  # command being handled. A bounded wait (`SyzygyPath` behind a tablebase
  # look-up, #1781) gives way to it instead of stacking before the exit.
        self.quit_waiting: Callable[[], bool] | None = None
        # The last `_wait_for_search` gave way to waiting input.
        self._wait_yielded = False
        # One root table probe in flight per engine (`tb_probe_gate`): the
        # fallback's bounded probe (`_bounded_tb_probe`) and the search's root
        # shortcut (handed the same gate) reserve through it (#1781).
        self._tb_gate = TbProbeGate()
        set_gate = getattr(worker, "set_tb_probe_gate", None)
        if callable(set_gate):
            set_gate(self._tb_gate)
  # Fresh-eval helpers that returned within their budget while their OS thread
  # was still in its thread-local (torch) teardown: the at-once answer does not
  # wait for that, so they are waited for at the next `_wait_for_search` (quit
  # and every evaluator-closing path) and keep `_search_free_locked` false.
        # (thread, native id, task start time) -- see `_ExitingHelper`.
        self._exiting_helpers: list[_ExitingHelper] = []
  # (board, searchmoves) of the `go` the current search thread answers, so a
  # search parked as an orphan by `_wait_for_search` still gets its one bestmove.
        self._live_go: _LiveGo | None = None
        self._go_received_at: float | None = None
        # `debug on` (#1787): search generation -> `time.monotonic()` of the
        # first `stop` handled for it, until that search's chunk line takes it.
        # Per generation: a search parked past its join outlives the next
        # go's `stop` (Codex on #1801). Bounded to the last
        # `_STOP_SEEN_KEEP_GENS` generations.
        self._stop_seen: dict[int, float] = {}
  # Who answers a go: the generation whose bestmove has been printed. Every
  # bestmove writer (the search's emit, the reply-only thread, the parked-search
  # answer at `stop`, the deadline watchdog) claims it under `_state_lock`
  # first (`_claim_answer`), so a go is answered exactly once under any
  # interleaving.
        self._claimed_gen = 0
  # Generations parked WITHOUT an answer (`_park_search_thread(answer=False)`:
  # a later go or other command superseded them). A search that had already
  # claimed such a go's answer and sits between its claim and its print must
  # not print it: the GUI has moved on, and a late bestmove is read as the
  # reply to its NEXT go -- for the wrong board. Checked under `_PRINT_LOCK`.
        self._superseded_through_gen = 0
  # The search's latest best move, published by the search thread as ONE
  # immutable ``(fen, uci)`` tuple swapped atomically; the watchdog reads it
  # from its own thread and uses it only for the position it is keyed to.
        self._pv_snapshot: tuple[str, str] | None = None
  # The snapshot a ponderhit seeded from the finished ponder tree (the tuple
  # object itself): while `_pv_snapshot` is still this object, the watchdog's
  # answer comes from the ponder tree -- a searched move, reported as
  # ``source=ponder_tree`` and not counted as a fallback. The real phase's first
  # PV publish replaces `_pv_snapshot`, and each `go` clears both.
        self._ponder_seed: tuple[str, str] | None = None
        # (go generation, first move) of the last `info ... pv` line actually
        # printed with `multipv` 1 or absent; `_publish_bestmove` reads it.
        self._pv_line_head: tuple[int, str] | None = None
        self._watchdog_fires = 0
        self._watchdog = _DeadlineWatchdog(self._watchdog_poll)
  # Search heartbeat: ``(gen, monotonic time of the last completed chunk,
  # slowest inter-chunk time in ms or None)``, one tuple swapped by a single
  # assignment from the search thread's per-chunk callback; read lock-free by
  # the watchdog, which uses it only when ``gen`` is the armed go's.
        self._heartbeat: tuple[int, float, float | None] | None = None
  # The slowest chunk of the last search that completed normally: the stall
  # scale before the current search has timed a chunk of its own.
        self._prev_chunk_ms: float | None = None
  # The same for the stretch from phase start to the first chunk, which also
  # holds the root eval, tree setup and any compaction: the stall scale while
  # the current search has not completed a chunk at all.
        self._prev_first_chunk_ms: float | None = None
  # The real budget of the pending ponder go (movetime or remaining clock).
        self._pending_real_budget_ms: int | None = None
  # Set by `position` / `ucinewgame` when the tree must not be reused; consumed by
  # `_sync_tree_root` at the next `go`, when the worker is free. `position` never
  # touches the worker itself.
        self._force_tree_reset = False

  # -- main-thread command dispatch -----------------------------------------

    def dispatch(self, cmd: Command) -> None:
        if self._quit_requested or self._closed:
            _println("info string command rejected: engine is shutting down")
            return
        # A setoption is a transaction over BOTH the options and the worker-side
        # search state (`set_gumbel_field` writes `_cfg` before a helper rebuild
        # that can fail). On a raise both are restored and the matching path
        # reinstalled; on success OR rollback the realized path must be the one
        # the options name. See `_restore_after_failed_setoption`.
        snapshot: _SetoptionSnapshot | None = None
        if isinstance(cmd, CmdSetOption):
            snapshot = (replace(self._options), self._worker_search_state())
        try:
            if isinstance(cmd, CmdGo):
                # Before every route that answers it (the search, the at-once
                # and failed-go answers, the watchdog, ponder): one spelling.
                # Inside the try, so a fault here still answers the go (from
                # the strings as sent) through the handlers below.
                cmd = self._with_castles_spelled(cmd)
            self._dispatch(cmd)
            if snapshot is not None:
                self._enforce_path_invariant(after="setoption")
        except SearchNotQuiescent as exc:
            _println(f"info string command rejected ({type(cmd).__name__}): {exc}")
            if isinstance(cmd, CmdGo):
  # The previous search did not stop within the wait budget and still owns the
  # worker. This `go` must still be answered exactly once, from a fallback that
  # does not touch the busy worker's evaluator.
                self._answer_failed_go(cmd, worker_busy=True)
                if not self._wait_yielded:
                    self._remember_waited_out_owners()
        except Exception as exc:
  # A handler bug or a resource failure must never end the process: a dead
  # engine forfeits every remaining game, a lost option costs nothing. One
  # line on stdout for the GUI, the traceback to stderr / LogFile for the
  # operator. KeyboardInterrupt / SystemExit are not Exceptions and still exit.
            _log.error("UCI command %r failed", cmd, exc_info=True)
            _println(
                f"info string error handling {type(cmd).__name__}: "
                f"{_one_line(exc)}; engine continues"
            )
            if isinstance(cmd, CmdGo):
                self._answer_failed_go(cmd)
            elif isinstance(cmd, CmdIsReady):
  # `readyok` is the handler's last statement, so it was not printed. A GUI
  # blocks on it; the engine is alive and answers `go`, so say ready.
                _println(format_readyok())
            elif snapshot is not None:
                self._restore_after_failed_setoption(snapshot)

    def _with_castles_spelled(self, cmd: CmdGo) -> CmdGo:
        """``cmd`` with each king-takes-own-rook ``searchmoves`` entry
        (``e1h1``) spelled as the standard castle (``e1g1``) on the GUI's
        position -- the one place a GUI's searchmoves are normalised, so the
        search filter, every fallback tier, the reply book and the ponder
        tiers see standard strings. python-chess accepted ``e1h1`` as legal,
        but its `move_to_index` is a three-square king move, not the castle:
        unspelled, the search's filter named no legal move (``bestmove 0000``)
        and the fallback tiers' string compares rejected their own ``e1g1``."""
        moves = tuple(cmd.args.searchmoves)
        if not moves:
            return cmd
        try:
            legal = set(self._position.legal_moves())
            castles = {uci: _castling_as_two_square_move(self._position, uci) for uci in moves}
            # Only a castle that is legal here: an illegal one keeps the GUI's
            # spelling, so the "not legal here" note names what was sent.
            spelled = tuple(c if (c := castles[uci]) in legal else uci for uci in moves)
        except Exception:  # never a reason to drop the go: the strings stand as sent
            return cmd
        if spelled == moves:
            return cmd
        return replace(cmd, args=replace(cmd.args, searchmoves=spelled))

    def _worker_search_state(self) -> object:
        snap = getattr(self._worker, "search_state", None)
        return snap() if callable(snap) else None

    def _restore_after_failed_setoption(
        self, snapshot: _SetoptionSnapshot, *, what: str = "setoption",
    ) -> None:
        """Put the engine back on a working configuration that matches its options.

        Preferred: the configuration before the failed setoption -- options AND
        worker-side search state from ``snapshot``, with the matching path
        reinstalled if the failure tore it down or the restored state no longer
        matches the installed helpers. If that cannot be done, or the realized
        path still disagrees with the options, fall back to the last-resort
        single-evaluator classic Gumbel path and make the options SAY so.
        One info string names the outcome and the realized path.
        """
        options, worker_state = snapshot
        for f in fields(EngineOptions):
            setattr(self._options, f.name, getattr(options, f.name))
        try:
            restore = getattr(self._worker, "restore_search_state", None)
            changed = bool(restore(worker_state)) if callable(restore) else False
            self._ensure_configured_path_installed(force=changed)
            mismatch = self._path_mismatch()
            if mismatch is not None:
                raise RuntimeError(mismatch)
            outcome = "previous configuration kept"
        except Exception as exc:
            _log.error("restoring the previous configuration failed", exc_info=True)
            outcome = (
                f"previous configuration could not be restored ({_one_line(exc)}); "
                + self._fall_back_to_single_evaluator_gumbel()
            )
        self._warmup_dirty = True
        _println(
            f"info string {what} failed; {outcome}: "
            f"path={self._worker.realized_search_path()}"
        )

    def _path_mismatch(self) -> str | None:
        """Why the realized search path is not the one the options name, or None.

        ``UseVL`` may legitimately realize classic Gumbel (an evaluator without
        the slot API); every other combination names exactly one path.
        """
        realized = getattr(self._worker, "realized_search_path")()
        if not isinstance(realized, str):  # a test double without a real worker
            return None
        allowed = self._paths_named_by(self._options)
        if realized in allowed:
            return None
        return f"realized path={realized} but the options name {'/'.join(allowed)}"

    def _paths_named_by(self, o: EngineOptions) -> tuple[str, ...]:
        """The realized search path(s) a set of options names."""
        if o.search_parallel == "gumbel":
            allowed: tuple[str, ...] = ("rpg",)
        elif o.use_multi_gpu_pucv:
            allowed = ("pucv_pool",)
        elif o.use_vl:
            allowed = ("pucv", "gumbel")
        else:
            allowed = ("gumbel",)
        return allowed

    def _enforce_path_invariant(self, *, after: str) -> None:
        mismatch = self._path_mismatch()
        if mismatch is None:
            return
        _log.error("%s left an inconsistent search path: %s", after, mismatch)
        outcome = self._fall_back_to_single_evaluator_gumbel()
        self._warmup_dirty = True
        _println(
            f"info string {after}: {mismatch}; {outcome}: "
            f"path={self._worker.realized_search_path()}"
        )

    def _fall_back_to_single_evaluator_gumbel(self) -> str:
        """Last resort: classic Gumbel on the current primary, options to match.

        Builds nothing: it only tears pools and helpers DOWN, so it cannot fail
        for lack of memory.
        """
        # Each option is written right AFTER the teardown it describes, so at
        # every point -- including after a raise part-way -- the options name
        # what is actually installed.
        o = self._options
        try:
            worker = self._worker
            worker.clear_root_parallel_gumbel()
            o.search_parallel = "pucv"
            worker.clear_multi_gpu_pucv(restore_fallback=False)
            o.use_multi_gpu_pucv = False
            worker.set_use_pucv(False)
            o.use_vl = False
        except Exception as exc:
            _log.error("single-evaluator fallback failed", exc_info=True)
            return (
                f"no working search path could be installed ({_one_line(exc)}); "
                "moves will be unsearched fallbacks"
            )
        return ("fell back to the single-evaluator classic Gumbel path "
                "(multi-GPU pools OFF, UseVL off)")

    def _ensure_configured_path_installed(self, *, force: bool = False) -> None:
        """Install the path the options name if it is missing (or ``force``).

        ``force``: the worker-side search state was rolled back, so helpers
        built from the failed state must be rebuilt from the restored one.
        Raises if impossible.
        """
        worker = self._worker
        rpg = getattr(worker, "_rpg_pool", None)
        pucv_pool = getattr(worker, "_pucv_pool", None)
        if self._options.search_parallel == "gumbel":
            if (rpg is None or force) and not self._try_install_root_parallel_gumbel():
                raise RuntimeError("root-parallel Gumbel pool could not be reinstalled")
        elif self._options.use_multi_gpu_pucv:
            if (pucv_pool is None or force) and self._install_multi_gpu_pucv_pool() is None:
                raise RuntimeError("multi-GPU PUCV pool could not be reinstalled")
        else:
            # A pool install tears the PUCV chunker down before it builds; if it
            # then failed, the classic helper is missing (`classic_helpers_missing`).
            missing = getattr(worker, "classic_helpers_missing", None)
            helpers_missing = bool(missing()) if callable(missing) else False
            if rpg is not None or pucv_pool is not None or helpers_missing or force:
                worker.clear_root_parallel_gumbel()
                worker.clear_multi_gpu_pucv(restore_fallback=False)
                worker.restore_classic_search_path()

    def _answer_failed_go(self, cmd: CmdGo, *, worker_busy: bool = False) -> None:
        """Guarantee exactly one bestmove for a ``go`` whose handler raised.

        If the handler got as far as starting the search thread, that thread owns
        the reply (and the generation gate already keeps it to one). Otherwise
        nothing would ever answer and the GUI would flag us on time, so start a
        reply-only thread under a NEW generation: it obeys the same UCI rules as a
        real search -- a ponder reply waits for ``ponderhit``/``stop``, an
        open-ended one for ``stop`` -- and the same gate drops it if a newer
        ``go`` or ``quit`` supersedes it.

        ``worker_busy``: the go was rejected because the PREVIOUS search did not
        stop. That thread is parked as an orphan (every later command still
        waits for it -- see `_wait_for_search`), the new generation silences its
        stale result, and the fallback reads only the cached prior, never the
        evaluator the orphan is still using.
        """
        thread = self._search_thread
        if worker_busy:
            if thread is not None and thread.is_alive():
                self._park_search_thread(thread, answer=False)
            self._search_thread = None
        elif thread is not None and thread.ident is not None:
            return
        if self._position_error is not None:
            # No fallback move either: it would be for a board the GUI did not send.
            self._refuse_go_for_rejected_position(cmd.args)
            return
        args = cmd.args
        try:
            open_ended = limits_from_go(
                args, side_to_move_is_white=self._position.turn,
            ).is_open_ended()
        except Exception:
            open_ended = args.infinite or args.ponder
        # The engine's `Position`: a copy, the reply thread's own (its lazily
        # built tables must not be shared with this thread, #1831 slice 6).
        root = self._position.copy()
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ponderhit_at = None
        self._ponderhit_event = threading.Event()
        self._ponder_release = threading.Event()
        self._pending_real_limits = None
        self._popped_ponder_move = None
        with self._state_lock:
            self._search_gen += 1
            gen = self._search_gen
        # Recorded like a search's, so a `stop` that has to park this thread
        # (stalled before it could answer) answers its go from the main thread.
        self._live_go = _LiveGo(root.copy(), tuple(args.searchmoves))
        self._bestmove_fallback_used += 1
        self._note_unsearched_reply()
        fresh_budget_s = self._failed_go_fresh_eval_budget_s(cmd)
        # Not wrapped in ``wedge.parking``: per-go threads end after every
        # move by design (parking them would leak one thread per move), and
        # the reviewer's loops measured per-go threads ending every move after
        # a device fault with 0 crashes when the persistent workers parked.
        reply = threading.Thread(
            target=self._run_failed_go_reply,
            args=(gen, root, args.searchmoves, args.ponder, open_ended, not worker_busy,
                  fresh_budget_s),
            kwargs={"cancel_event": self._cancel_event, "ponder_release": self._ponder_release},
            daemon=True,
        )
        self._search_thread = reply
        self._fallback_reply_thread = reply
        try:
            reply.start()
        except Exception:
  # No thread to wait for UCI's permission: answer now rather than never.
            self._search_thread = None
            self._fallback_reply_thread = None
            self._run_failed_go_reply(
                gen, root, args.searchmoves, False, False, not worker_busy, fresh_budget_s,
            )

    def _run_failed_go_reply(
        self, gen: int, root: Position, searchmoves: tuple[str, ...],
        ponder: bool, open_ended: bool, allow_fresh_eval: bool = True,
        fresh_budget_s: float | None = None,
        *, cancel_event: threading.Event | None = None,
        ponder_release: threading.Event | None = None,
    ) -> None:
        # Wait on THIS go's events, handed over at thread creation: `self._...`
        # is replaced by every later go, and a superseded thread waiting on the
        # new, never-set event would hold the worker forever.
        if ponder:
            (ponder_release or self._ponder_release).wait()
        elif open_ended:
            (cancel_event or self._cancel_event).wait()
        with self._state_lock:
            if gen != self._search_gen or self._quit_requested:
                return
        # The worker free (not the busy route): nothing writes its tree.
        move, source = self._bestmove_fallback(
            root, searchmoves, allow_fresh_eval=allow_fresh_eval, budget_s=fresh_budget_s,
            live_tree=allow_fresh_eval,
        )
        # Claimed only once the move is in hand: if this thread stalls inside
        # the fallback and `stop` parks it, park answers the go instead.
        if not self._claim_answer(gen):
            return
        with _answer_owner():
            _println(
                f"info string search not started; bestmove_fallback_used="
                f"{self._bestmove_fallback_used} source={source} move={move}"
            )
            self._publish_bestmove(gen, move)

    def _dispatch(self, cmd: Command) -> None:
        if isinstance(cmd, CmdUci):
            self._handle_uci()
        elif isinstance(cmd, CmdIsReady):
            self._handle_isready()
        elif isinstance(cmd, CmdUciNewGame):
            self._handle_newgame()
        elif isinstance(cmd, CmdPosition):
            self._handle_position(cmd)
        elif isinstance(cmd, CmdGo):
            self._handle_go(cmd)
        elif isinstance(cmd, CmdStop):
            self._handle_stop()
        elif isinstance(cmd, CmdPonderHit):
            self._handle_ponderhit(cmd)
        elif isinstance(cmd, CmdSetOption):
            self._handle_setoption(cmd)
        elif isinstance(cmd, CmdSearchConfig):
            self._handle_searchconfig()
        elif isinstance(cmd, CmdQuit):
            self._quit_requested = True
            self._handle_stop()
        elif isinstance(cmd, CmdDebug):
            if cmd.on is None:
                _println(f"info string debug: {cmd.raw!r} is not 'on' or 'off'; ignored")
            else:
                set_uci_debug(cmd.on)
        else:  # CmdUnknown
            head = cmd.raw.split()[0] if cmd.raw.split() else ""
            if head == "register":
  # A UCI spec command this engine does not implement. Unknown commands stay
  # silent (the spec says to ignore them, and a blank line is one).
                _println(f"info string {head}: not implemented by this engine; ignored")

    @property
    def quit_requested(self) -> bool:
        return self._quit_requested

  # -- handlers -------------------------------------------------------------

    def _handle_uci(self) -> None:
        emit_handshake(self._options)

    def _handle_isready(self) -> None:
  # A setoption that reshaped the search path / evaluator since the last warmup
  # left its cudagraph stale. Re-warm the CONFIGURED path here, BEFORE readyok, so
  # the first real ``go`` (the clock starts after readyok in the standard handshake)
  # never pays cold capture. ONLY when idle: warmup_search drives self._worker.run,
  # so re-warming while a ponder search is live on the same worker would race the
  # shared tree / eval caches. On an isready mid-ponder, leave _warmup_dirty set and
  # re-warm on the next idle isready rather than corrupting the live search.
  # Idempotent: the flag is cleared so we don't warm again until the next reshape.
        # Not free (a search or an orphan still inside the worker): answer at once
        # and touch nothing. Free: re-warm a dirty path on ANY isready, mid-game
        # too (no clock runs between `bestmove` and the next `go`). The health
        # re-check and the exit it can trigger run only at a game boundary.
        if self.worker_is_free():
            if not self._in_game and not _on_short_lived_thread(self._game_boundary_checks):
                return  # exiting non-zero; no readyok over a broken search
            if self._warmup_dirty:
                try:
                    _on_short_lived_thread(self.warmup_search)
                except Exception as exc:
                    # The path stays dirty (the next free isready retries) and
                    # the next game boundary rebuilds and strictly re-checks.
                    _log.error("search-path re-warm failed", exc_info=True)
                    _println(
                        f"info string search-path re-warm failed ({_one_line(exc)}); "
                        "the engine still answers every go"
                    )
                    self._mark_unhealthy("the search-path re-warm at isready failed")
                else:
                    self._warmup_dirty = False
                    self._retime_due = False  # the re-warm timed them just now
            # The engine process's off-clock collection (`gc_policy`): here,
            # with the worker free, before `readyok` -- no clock runs until the
            # GUI has read it. Never at `ucinewgame` (a `go` may follow at once).
            # Opportunistic: the raised automatic threshold is the bound.
            collected = gc_policy.collect_off_clock()
            if collected is not None and uci_debug_enabled():
                _println(f"info string gc: isready collected {collected[0]} objects "
                         f"in {collected[1]:.1f} ms")
            if self._retime_due and not self._in_game:
                self._retime_due = False
                self._retime_min_chunks()
        # A degraded multi-GPU pool is reported, never treated as unhealthy:
        # the engine keeps playing on the devices it has.
        degraded = self._pool_degraded_summary()
        if degraded is not None:
            _println(f"info string {degraded}")
        # A refused SyzygyPath means NO tablebases: say so on every isready.
        refusal = self._tb_refusal
        if refusal is not None:
            _println(refusal)
        change_refused, self._tb_path_change_refused = self._tb_path_change_refused, None
        if change_refused is not None:
            _println(change_refused)
        _println(format_readyok())

    def _retime_min_chunks(self) -> None:
        """Between games, worker free: let the worker time the minimal chunk
        again (`SearchWorker.retime_min_chunks`) when its price is above what
        an engine that has timed nothing assumes. A startup on a busy machine
        leaves such a price, and with a short clock it kept a whole game
        unsearched, and every game after it (#1765).

        On isready, because no clock runs before `readyok`; never at
        `ucinewgame`, which a `go` may follow at once. A normal GPU price is
        below the bound, so nothing runs there. `readyok` waits at most
        `_RETIME_WAIT_S`, and gives way to a waiting line within one
        `_GO_WAIT_INPUT_POLL_S`: nothing starts when one waits already. A
        timing still inside the evaluator then is parked with the orphans, as
        a fresh eval is (`_bounded_fresh_eval`): it ends after its network
        batch, and a `go` waits for it only as for any answered owner."""
        price = self._measured_min_chunk_ms()
        retime = getattr(self._worker, "retime_min_chunks", None)
        probe = self.input_waiting
        if (price is None or price <= unmeasured_min_chunk_ms() or not callable(retime)
                or (probe is not None and _input_is_waiting(probe))):
            return
        stop, done = threading.Event(), threading.Event()

        def run() -> None:
            try:
                retime(stop, abort_factor=self._options.abort_factor)
            except Exception:  # the old price stands; the next search meets the fault
                _log.warning("timing the minimal chunk again failed", exc_info=True)
            finally:
                done.set()

        # One thread a game, ending with its timing: not wrapped in
        # ``wedge.parking`` (as `_bounded_fresh_eval`'s helper).
        helper = threading.Thread(target=run, daemon=True, name=_RETIME_THREAD_NAME)
        helper.start()
        exiting = _ExitingHelper.of(helper)  # read while it runs, as there
        end = time.monotonic() + _RETIME_WAIT_S
        while not (finished := done.wait(_GO_WAIT_INPUT_POLL_S)):
            if time.monotonic() >= end or (probe is not None and _input_is_waiting(probe)):
                stop.set()
                finished = done.is_set()
                break
        with self._state_lock:
            if not finished:
                self._orphan_threads.append(helper)
                _SILENCED_THREADS.add(helper)
            elif exiting.still_exiting():
                self._exiting_helpers.append(exiting)
        if uci_debug_enabled():
            after = self._measured_min_chunk_ms()
            _println(f"info string debug: minimal chunk timed again: price {price:.1f} -> "
                     f"{'none' if after is None else f'{after:.1f}'} ms"
                     f"{'' if finished else ' (gave way)'}")

    def _pool_degraded_summary(self) -> str | None:
        """The worker's multi-GPU degraded line, or None (healthy / no pool /
        a test double that does not implement it)."""
        get = getattr(self._worker, "pool_degraded_summary", None)
        if not callable(get):
            return None
        try:
            text = get()
        except Exception:
            _log.debug("pool_degraded_summary raised", exc_info=True)
            return None
        return text if isinstance(text, str) else None

    def _handle_newgame(self) -> None:
        self._in_game = False
        self._retime_due = True
        # A new game never adopts or reuses a root probe given up in the last
        # one (#1795). Safe with a search still running: it only bumps the
        # epoch its key holds and drops the reference.
        self._worker.drop_tb_answers()
        try:
            self._wait_for_search()
        except SearchNotQuiescent as exc:
            # The Python-side game state still resets; the tree resets at the
            # first `go` that gets the worker.
            _println(f"info string ucinewgame: {exc}; tree reset deferred")
            self._force_tree_reset = True
        else:
            # Only opens the boundary: the health rebuild / re-check runs at the
            # next free isready, never here -- a GUI may send `position` + `go`
            # right after `ucinewgame` and would not see an exit until it wrote.
            self._worker.reset_tree()
        self._position = startpos()
        self._position_error = None
        self._last_validated = None
        self._pending_fen = None
        self._pending_moves = []
        self._applied_fen = None
        self._applied_moves = ()
        self._popped_ponder_move = None

    def _handle_position(self, cmd: CmdPosition) -> None:
  # Records Python-side board state only: never waits on, rejects for, or touches
  # the worker. The board every later reply is for is therefore always the latest
  # one the GUI sent, even while an orphaned search is still inside the worker.
  #
  # A `position` the engine cannot take EXACTLY as sent is rejected as a whole
  # (see `_validated_position`). The previous position is KEPT -- no state
  # changes -- and every `go` until the next valid `position` / `ucinewgame`
  # answers `bestmove 0000` with an `info string` naming the rejection
  # (`_refuse_go_for_rejected_position`). Never a move for a board the GUI did
  # not send: the old behaviour (the start position for a bad FEN, the legal
  # prefix for a bad move list) answered confidently for a different board.
        try:
            validated = self._validate_position(cmd, prefix=self._last_validated)
        except Exception as exc:  # admission's own refusals are strings; this is a fault
            # Refused like any other bad `position`, never left to `dispatch`'s
            # catch-all: that kept the previous position WITHOUT the refusal
            # flag, so the next `go` searched a board the GUI had replaced.
            # Logged with its traceback: a bug here must not pass for a bad FEN.
            _log.error("position admission failed for %r", cmd, exc_info=True)
            validated = f"internal error while validating it ({_one_line(exc)})"
        if isinstance(validated, str):
            self._position_error = validated
            _println(
                f"info string position: rejected ({validated}); keeping the previous "
                "position; go answers bestmove 0000 until a valid position arrives"
            )
            return
        self._last_validated = validated
        parsed, root_fen, notes = list(validated.parsed), validated.root_fen, validated.notes
        for note in notes:
            _println(f"info string position: {note}")
        self._position_error = None
        # Shared, not copied: a validated `Position` is never pushed again (a
        # later `position` extending it pushes onto a copy).
        self._position = validated.position
  # Game boundary for a GUI that never sends `ucinewgame`: the standard start
  # position with NO moves. Inside a game every `position` carries the moves
  # played so far, so this is never sent mid-game -- not after a ponder miss
  # (same move count), a takeback or an analysis jump (each still carries its
  # moves), nor a per-move `position fen <current>` (not the start position);
  # the one exception, a takeback all the way to the initial position, IS a
  # game start. It only opens the boundary: the checks run at the next free
  # isready, never here, because a `go` (and our clock) may follow at once.
        if not cmd.moves and self._position.fen() == STARTING_FEN:
            self._in_game = False
  # Record intent; the tree is advanced in _handle_go so ponder mode
  # can choose to stop one ply short.
        self._pending_fen = root_fen
        self._pending_moves = parsed
  # `_popped_ponder_move` is left alone: a live ponder search reads it at
  # ponderhit, and every `go` sets it afresh.

    @staticmethod
    def _validated_position(
        cmd: CmdPosition,
    ) -> tuple[Position, list[str], str | None, tuple[str, ...]] | str:
        """``(position, moves, root_fen, notes)`` for a `position` the engine
        can answer, else the reason it cannot: `_validate_position`'s full
        path. ``moves`` are UCI strings as the position played them."""
        validated = Engine._validate_position(cmd)
        return validated if isinstance(validated, str) else validated.as_tuple()

    @staticmethod
    def _validate_position(
        cmd: CmdPosition, *, prefix: _ValidatedPosition | None = None,
    ) -> _ValidatedPosition | str:
        """The validated `position` (position, moves, root_fen, notes) the
        engine can answer, else the reason it cannot.

        Admission runs on `chess_anti_engine.position.Position` (the C move
        generator, exact counters, python-chess's `status()` flag names).
        python-chess is only the independent oracle of the tolerated path
        (`_movegen_disagreement`): a board is built for a tolerated root
        alone, and no projection is kept (#1831 slice 8).

        ``prefix``: the last validated `position`. When ``cmd`` extends it --
        the same root FEN as sent, its moves a prefix of ``cmd.moves``, and a
        root that needed no tolerance -- only the new moves are checked, from
        a copy of its position (history included). Validation is a
        pure function of (FEN, moves), so the result is the full path's; the
        full replay cost about 1 ms per 100 plies on every `position` of a
        game, which a following `go` waited behind (#1779).

        ``root_fen`` is the FEN every later rebuild of the root uses (tree sync,
        the ponder board, and through them the C board and the net's planes):
        ``cmd.fen`` unchanged for a `status()`-VALID root, the NORMALISED FEN
        otherwise, so the position, the C board and the planes all see the
        same castling rights and en-passant square. ``notes`` names each
        normalisation, for one `info string` apiece.

        Normalised (a legal answer exists; the move generator already ignores
        these): castling rights without the king and rook on their squares ->
        the clean rights; an "impossible" en-passant square -> none, unless
        `_ep_square_is_real`. King-takes-own-rook castling in the move list
        (``e1h1``, which python-chess accepted) is played as the standard
        two-square move (``e1g1``) when the king and that rook stand on their
        home squares (`_castling_as_two_square_move`); the parsed moves then
        hold ``e1g1``.

        An impossible en-passant square that is real in every other respect
        (right rank, the enemy pawn that double-pushed behind it, a capture on
        it legal; only the push's start square is occupied, as in
        ``4k3/8/8/8/3pP3/8/4P3/4K3 b - e3``) is KEPT, so ``moves d4e3`` plays
        on; the root is then tolerated, below. Every other impossible square
        is dropped with a note, never rejected: python-chess also allows a
        "capture" on an empty square with nothing, or a non-pawn, behind it
        (``4k3/8/8/8/3pN3/8/8/4K3 b - e3``), and the C board resolves that
        capture differently.

        Rejected (no answer exists, or the C board cannot search it): a
        malformed command (``cmd.error``); a FEN `Position` cannot parse --
        including, by design, the forms python-chess read loosely: counters
        that are not plain ASCII digits (``+1``, ``1_0``), a castling field
        that is not ``KQkq`` in that order, the ``~`` promoted marker and
        non-ASCII piece letters (the `info string` names the reason; no other
        position is substituted); missing / extra kings, an empty board, pawns
        on the back rank, the side NOT to move in check; any status flag this
        method does not know; and any move in ``moves`` that is not legal
        where it is played.

        Tolerated only when the C board agrees (too many pieces / pawns, an
        impossible check, too many checkers, a kept impossible-but-capturable
        ep square -- legal moves exist, but the position is unreachable, so the
        C move generator's assumptions are not guaranteed): accepted iff
        ``CBoard`` and python-chess produce the same legal-move set, and the
        same board after every en-passant capture, on the root and on every
        board the move list reaches (`_movegen_disagreement`), else rejected
        with that reason. Deeper in the search tree nothing re-checks: the C
        generator caps a node at ``CBOARD_MAX_LEGAL_MOVES`` (256) and truncates
        silently past it, which only an unreachable root can reach; the played
        move is still always from an agreeing root's set.
        """
        if cmd.error is not None:
            return cmd.error
        if (prefix is not None and not prefix.tolerated and prefix.fen == cmd.fen
                and len(cmd.moves) >= len(prefix.moves)
                and tuple(cmd.moves[:len(prefix.moves)]) == prefix.moves):
            # The new moves go onto a copy of the prefix's position (the
            # prefix is never pushed again), so a rejected extension leaves it
            # as it was.
            if len(cmd.moves) == len(prefix.moves):
                return prefix
            return _validate_moves(
                prefix.position.copy(), None, cmd, start_ply=len(prefix.moves),
                parsed=list(prefix.parsed), root_fen=prefix.root_fen,
                notes=prefix.notes, tolerated=False,
            )
        notes: list[str] = []
        root_fen: str | None = cmd.fen
        tolerated = False
        if cmd.fen is None:
            start = startpos()
        else:
            fen_text = cmd.fen
            castling = _castling_field_as_kqkq(fen_text)
            if isinstance(castling, str):
                # Faults are named in field order, as `from_fen` names every
                # other one: a bad placement or side to move (the fields before
                # castling) is reported first. python-chess checked the
                # castling field before the placement; `Position` does not.
                head = " ".join(fen_text.split()[:2])
                try:
                    from_fen(head)
                except FenError as exc:
                    return f"FEN {cmd.fen!r}: {str(exc).removesuffix(f': {head!r}')}: {fen_text!r}"
                return f"FEN {cmd.fen!r}: {castling}"
            if castling is not None:
                fen_text, note = castling
                root_fen = fen_text
                notes.append(note)
            try:
                start = from_fen(fen_text)
            except FenError as exc:
                return f"FEN {cmd.fen!r}: {exc}"
            status = start.status()
            if status != Status.VALID:
                fields = start.fen(en_passant="fen").split()
                if status & Status.BAD_CASTLING_RIGHTS:
                    # The FEN's own field; `fen()` already prints the cleaned
                    # rights, which the re-parse below makes the stored ones.
                    sent = cmd.fen.split()  # the field as the GUI sent it
                    before = sent[2] if len(sent) > 2 else "?"
                    notes.append(
                        f"normalised castling rights {before} -> {fields[2]} "
                        "(a right without its king/rook on the home square)"
                    )
                tolerable = _TOLERATED_STATUS
                if status & Status.INVALID_EP_SQUARE and start.ep_square is not None:
                    square = square_name(start.ep_square)
                    if _ep_square_is_real(start):
                        # Only the push's start square is occupied: the capture
                        # is a real one, so keep the square (behind the movegen
                        # gate) rather than reject a move list playing it.
                        tolerable |= Status.INVALID_EP_SQUARE
                        notes.append(
                            f"kept en-passant square {square}: unreachable by a double "
                            "push, but the pushed pawn is behind it and a capture on it "
                            "is legal"
                        )
                    else:
                        notes.append(f"normalised en-passant square {square} is impossible -> none")
                        fields[3] = "-"
                root_fen = " ".join(fields)
                try:
                    start = from_fen(root_fen)
                except FenError as exc:  # never seen: it re-reads `fen()`'s own output
                    return f"FEN {cmd.fen!r} could not be normalised: {exc}"
                status = start.status()
                hard = status & ~tolerable
                if hard:
                    return f"FEN {cmd.fen!r} is not a legal position: {_status_names(hard)}"
                tolerated = bool(status)
            king = _king_count_reason(start)
            if king is not None:
                return f"FEN {cmd.fen!r}: {king}"
        board: chess.Board | None = None
        if tolerated:
            # The independent oracle of an unreachable root: python-chess,
            # here only (`_movegen_disagreement`), as `Engine.__init__`
            # resolved it off the clock (`pychess_oracle`) -- never imported
            # here, inside the next `go`'s clock. Without it the root cannot
            # be cross-checked, so it is refused, never accepted unchecked.
            oracle = pychess_oracle.board_oracle()
            if isinstance(oracle, str):
                return (
                    f"FEN {cmd.fen!r} is unreachable ({_status_names(start.status())}) "
                    f"and cannot be cross-checked: {oracle}"
                )
            try:
                checked: chess.Board = oracle.Board() if root_fen is None else oracle.Board(root_fen)
            except ValueError as exc:  # never seen: python-chess reads every FEN `Position` does
                return f"FEN {cmd.fen!r}: {exc}"
            board = checked
            disagreement = _movegen_disagreement(checked)
            if disagreement is not None:
                return (
                    f"FEN {cmd.fen!r} is unreachable ({_status_names(start.status())}) "
                    f"and {disagreement}"
                )
        return _validate_moves(start, board, cmd, start_ply=0, parsed=[], root_fen=root_fen,
                               notes=tuple(notes), tolerated=tolerated)

    def _sync_tree_root(self, target_moves: list[str]) -> None:
        """Descend (or reset) the worker's tree so its root matches
        ``self._pending_fen`` plus ``target_moves``. Updates ``_applied_*`` to
        reflect the post-sync state."""
        reused = (
            not self._force_tree_reset
            and self._applied_fen == self._pending_fen
            and len(target_moves) >= len(self._applied_moves)
            and tuple(target_moves[:len(self._applied_moves)]) == self._applied_moves
        )
        if reused:
            # The tree's root on `Position` (#1831 slice 5): the engine's
            # position (the root FEN plus every parsed move) with the moves
            # past the applied prefix popped; the extras are its own moves.
            root = self._position.copy()
            played = root.move_history()
            for _ in range(len(played) - len(self._applied_moves)):
                root.pop()
            extras = played[len(self._applied_moves):len(target_moves)]
            reused = self._worker.advance_root(root, extras)
        if not reused:
            self._worker.reset_tree()
        self._force_tree_reset = False
        self._applied_fen = self._pending_fen
        self._applied_moves = tuple(target_moves)

    def _handle_go(self, cmd: CmdGo) -> None:
        # First, before anything that can raise: every route that answers a
        # `go` -- a search, the reply-only answer for a handler fault, the
        # busy-worker answer when the wait below raises -- is a move of a game,
        # so a later isready must not run the boundary checks.
        self._in_game = True
        # The move clock starts when the `go` arrived on stdin (`_receipt_time`):
        # any wait behind earlier commands, the bounded wait for a live search, tree sync (including any
        # reuse work) and thread start-up below are all charged to this move's
        # deadline.
        go_received_at = _receipt_time(cmd.received_at, self._clock())
        self._go_received_at = go_received_at
        # Receipt to this handler (`debug on`, #1779): the time the go spent
        # queued behind earlier commands and the stdin hand-off, before any
        # wait for the previous search.
        entry_ms = (self._clock() - go_received_at) * 1000.0
        # Only the opponent's clock sent: the side to move's reads as 0 ms
        # rather than leaving a clocked `go` with no bound (it never answered).
        # `self._position` is the GUI's position, whose side to move is ours for a
        # `go ponder` too. Named on an `info string` below, after the wait.
        filled_args, clock_note = fill_missing_own_clock(
            cmd.args, side_to_move_is_white=self._position.turn,
        )
        if clock_note is not None:
            cmd = replace(cmd, args=filled_args)
        # A timeout cannot transfer ownership of the still-live worker; it is
        # bounded by what is left of this move's clock after its age, then
        # `dispatch` answers from the busy-worker fallback for the latest board
        # (the parked search is silenced: its bestmove is never this go's).
        # `debug on`: where the wait went -- `Thread.join`, then the OS-thread
        # exit poll (`utils/thread_join`) -- for the gate's debug line (#1779).
        join_stats = JoinStats() if uci_debug_enabled() else None
        self._wait_for_search(
            timeout_s=self._go_wait_budget_s(cmd, age_s=self._clock() - go_received_at),
            tolerate_exiting_helpers=True,
            yield_to_input=self._worker_owner_answered(),
            join_stats=join_stats,
        )
        # How long the `go` had waited before this handler's own work: behind
        # earlier commands, then for the previous search. Whole milliseconds,
        # the UCI clock's resolution: with no real wait, the handler's own
        # setup must not tip a deadline sitting exactly at the minimum search.
        waited_ms = int((self._clock() - go_received_at) * 1000.0)
        if self._position_error is not None:
            self._refuse_go_for_rejected_position(cmd.args)
            return
        if clock_note is not None:
            _println(f"info string {clock_note}")
        self._report_go_args(cmd)
  # Ponder mode: search at the position BEFORE opponent's predicted
  # reply. That node's root expansion creates a child for every legal
  # opponent move, so whichever one they play — predicted or not — we
  # already have sims proportional to the Gumbel prior. Ponder-hit
  # advances the root by one ply; ponder-miss advances by the actually-
  # played move, which is still a root child, so it descends cleanly.
        if cmd.args.ponder and len(self._pending_moves) >= 1:
            target_moves = self._pending_moves[:-1]
            self._popped_ponder_move = self._pending_moves[-1]
            # The ponder phase searches the position before the predicted
            # reply: the engine's position with that move popped (#1831 slice
            # 4), taken here, as below; the phase after a ponderhit searches
            # the engine's position.
            search_root = self._position.copy()
            search_root.pop()
            ponderhit_root: Position | None = self._position.copy()
        else:
            target_moves = self._pending_moves
            self._popped_ponder_move = None
            # The engine root's `Position` (#1831 slices 3-7), taken HERE, on
            # the command thread: `position` stores `_position` on this thread
            # too, so the search thread never reads `_position`. A copy: the
            # search thread's own (a `Position` fills its tables lazily, so two
            # threads must not share one). It is everything the search and
            # its fallbacks read of the position.
            search_root = self._position.copy()
            # A ponder go with no predicted reply (bare FEN/startpos) already
            # names the real board: its ponderhit phase searches the same one.
            ponderhit_root = search_root if cmd.args.ponder else None
        self._note_leaf_tb_inactive()
        self._note_repetition_rule()
        self._sync_tree_root(target_moves)
        overhead = self._options.move_overhead_ms
        limits = self._effective_go_limits(cmd.args, search_root.cboard())
        # Re-sampled after the join and the tree sync: everything spent so far.
        queued_ms = int((self._clock() - go_received_at) * 1000.0)
        gate_ms, price_ms = self._queued_gate_ms(cmd.args)

        def gate_debug(gate: str) -> str | None:
            if join_stats is None:
                return None
            # The clock rule's own price of a minimal chunk; `price_ms` is the
            # queued gate's (#1765).
            clock_chunk_ms = self._measured_min_chunk_ms(cmd.args)
            return (f"info string debug: go gate={gate} threshold_ms={gate_ms:.1f} "
                    f"price_ms={'none' if price_ms is None else f'{price_ms:.1f}'} "
                    f"deadline_ms={limits.deadline_ms} entry_ms={entry_ms:.3f} waited_ms={waited_ms} "
                    f"queued_ms={queued_ms} "
                    f"join_ms={join_stats.join_s * 1000.0:.3f} "
                    f"os_exit_ms={join_stats.poll_s * 1000.0:.3f} polls={join_stats.polls} "
                    f"clock_chunk_ms={'none' if clock_chunk_ms is None else f'{clock_chunk_ms:.1f}'}")

        if (not limits.clock_exhausted and not limits.ponder and not limits.infinite
                and not limits.implicit_cap
                and limits.deadline_ms is not None
                and limits.deadline_ms >= _MIN_DEADLINE_MS
                and waited_ms >= 1
                and limits.deadline_ms - queued_ms < gate_ms):
            # The `go` waited (behind earlier commands, for the previous search)
            # until less than the minimum search is left of a deadline that had
            # room for one: answer at once, as for a clock that cannot pay for
            # a search, rather than start a search already past its deadline
            # (which the watchdog then answered unsearched). A deadline under
            # the minimum from the start (an explicit work bound, the priced
            # sudden-death rule) keeps its own handling, and so does a `go`
            # that did not wait at all.
            limits = replace(limits, clock_exhausted=True)
            self._answer_clock_exhausted(cmd.args, search_root, limits, go_received_at,
                                         queued_ms=queued_ms, queued_gate_ms=gate_ms,
                                         debug_line=gate_debug("queued"))
            return
        if limits.clock_exhausted:
            self._answer_clock_exhausted(cmd.args, search_root, limits, go_received_at,
                                         debug_line=gate_debug("time_rule"))
            return
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ponderhit_at = None
        self._ponderhit_event = threading.Event()
        self._ponder_release = threading.Event()
  # For `go ponder`, the ponder phase runs open-ended; ponderhit
  # converts to a real-deadline phase using the SAME underlying clock
  # args. We re-derive the "real" limits here by synthesizing a
  # non-ponder copy of the args — but the side-to-move must be
  # derived from the REAL-phase position (after the opponent's predicted
  # move was pushed), not search_root (which is their side). Using
  # search_root.turn here picks the opponent's wtime/btime and
  # causes the real phase to flag or undersearch at asymmetric
  # clocks. (Codex adversarial review.)
        if cmd.args.ponder:
            # The real board is the engine's position (the predicted reply
            # played, or a bare FEN/startpos that already names it); it still
            # needs a clocked handoff on ponderhit without any root advancement.
            real_args = replace(cmd.args, ponder=False)
            self._pending_real_limits = _fit_movetime_limits(real_args, limits_from_go(
                real_args,
                side_to_move_is_white=self._position.turn,
                move_overhead_ms=overhead,
                time_budget_scale=self._options.time_budget_scale,
                optimum_fraction=self._options.optimum_fraction,
                moves_horizon=self._options.moves_horizon,
                pieces=tb_root.men(self._position),
                min_chunk_ms=self._measured_min_chunk_ms(real_args),
            ))
        else:
            self._pending_real_limits = None
        self._pending_real_budget_ms = (
            self._move_budget_ms(replace(cmd.args, ponder=False),
                                 white_to_move=self._position.turn)
            if cmd.args.ponder else None
        )
        with self._state_lock:
            self._search_gen += 1
            gen = self._search_gen
        self._pv_snapshot = None  # only this go's search may publish one
        self._ponder_seed = None
        self._live_go = _LiveGo(self._position.copy(), tuple(cmd.args.searchmoves))
        # Per-go search thread: not wrapped in ``wedge.parking`` (it ends after
        # every move by design; see ``_run_failed_go_reply``'s note).
        self._search_thread = threading.Thread(
            target=self._run_search,
            args=(limits, gen, go_received_at),
            kwargs={"cancel_event": self._cancel_event, "ponder_release": self._ponder_release,
                    "root": search_root, "ponderhit_root": ponderhit_root},
            daemon=True,
        )
        if not cmd.args.ponder and not limits.is_open_ended():
            # Armed before the thread starts, so the search's disarm can never
            # precede it. Ponder arms at ponderhit, with the real limits; pure
            # `go nodes` / `go depth` have no deadline and are not armed.
            self._arm_watchdog(
                gen, started_at=go_received_at, deadline_ms=limits.deadline_ms,
                budget_ms=self._move_budget_ms(
                    cmd.args, white_to_move=self._position.turn,
                ),
                root=self._position, searchmoves=tuple(cmd.args.searchmoves),
                thread=self._search_thread, stops=(self._stop_event, self._cancel_event),
            )
        # Before the search starts: a search that answers at once (the root
        # tablebase shortcut, a few ms) printed its bestmove first, and the
        # line read as the NEXT go's (GPU spot-check, #1779 cell).
        debug_line = gate_debug("none")
        if debug_line is not None:
            _println(debug_line)
        self._search_thread.start()
        # Its task start time, for the OS-thread wait once it has ended
        # (``_wait_for_search``): a reused tid then costs nothing.
        note_started(self._search_thread)

    def _queued_gate_ms(self, args: GoArgs) -> tuple[float, float | None]:
        """``(threshold_ms, price_ms)`` of the queued-go gate: a minimal
        search's measured price plus `_QUEUED_GATE_FINISH_MS`, at most the
        fixed `_MIN_DEADLINE_MS`; that fixed minimum while there is no price
        (none timed yet, or a worker without one). A price can only lower the
        threshold, so a stale-high one (timed under contention) is today's
        20 ms, never a latch."""
        if args.searchmoves and self._worker.realized_search_path() != "gumbel":
            # No classic sample for this go yet. A pool's price cannot lower
            # the threshold for a search that won't run on the pool.
            return float(_MIN_DEADLINE_MS), None
        get = getattr(self._worker, "fastest_min_chunk_ms", None)
        try:
            price = get() if callable(get) else None
        except Exception:
            price = None
        if not isinstance(price, (int, float)) or isinstance(price, bool) or not price > 0.0:
            return float(_MIN_DEADLINE_MS), None
        return min(float(_MIN_DEADLINE_MS), float(price) + _QUEUED_GATE_FINISH_MS), float(price)

    def _refuse_go_for_rejected_position(self, args: GoArgs) -> None:
        """Answer this `go` with ``bestmove 0000``: the last `position` was
        rejected, and any move would be for a board the GUI did not send.

        Why not answer for the previous valid position instead: that board is
        the one BEFORE the GUI's current one (usually the opponent's turn or an
        earlier move), so its move is illegal in the real game -- or, worse,
        legal and silently wrong. ``0000`` is UCI's null move: the GUI rejects it
        at once and the game log shows the `info string` naming the rejection,
        rather than the engine flagging on time or playing an unrelated move.

        Timing obeys UCI like any search: `go ponder` holds the answer until
        ``ponderhit`` / ``stop``, `go infinite` until ``stop`` (a reply-only
        thread, released by the same events as `_run_failed_go_reply`); every
        other `go` answers at once. One writer, through the usual claim."""
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ponderhit_at = None
        self._ponderhit_event = threading.Event()
        self._ponder_release = threading.Event()
        self._pending_real_limits = None
        self._popped_ponder_move = None
        with self._state_lock:
            self._search_gen += 1
            gen = self._search_gen
        self._live_go = None  # nothing to fall back to: no move is legal to send
        reason = self._position_error
        _println(
            f"info string go refused: the last position command was rejected "
            f"({reason}); send a valid position"
        )
        if not (args.ponder or args.infinite):
            self._print_refusal(gen)
            return
        hold = self._ponder_release if args.ponder else self._cancel_event
        reply = threading.Thread(  # runs no evaluator work: not parked
            target=self._held_refusal, args=(gen, hold), daemon=True,
        )
        self._search_thread = reply
        self._fallback_reply_thread = reply
        try:
            reply.start()
        except Exception:
            self._search_thread = None
            self._fallback_reply_thread = None
            self._print_refusal(gen)

    def _answer_clock_exhausted(
        self, args: GoArgs, root: Position, limits: SearchLimits,
        go_received_at: float, *, queued_ms: float | None = None,
        queued_gate_ms: float = float(_MIN_DEADLINE_MS), debug_line: str | None = None,
    ) -> None:
        """Answer a clocked `go` at once, without a search: the side to move's
        clock less ``MoveOverheadMs`` and the search slack leaves less than the
        minimum search time (`SearchLimits.clock_exhausted`). Searching for the
        old 20 ms floor answered `go wtime 1` at ~21 ms and `go wtime 22` at 22.8 ms.
        A ``movetime`` too short for the minimum search plus its finishing slack
        before the watchdog's last moment (`_fit_movetime_limits`, under 48 ms)
        is answered here too: searched, ``go movetime 5`` and ``10`` answered
        10-17 ms past their limit, and from 20 to 47 ms the search raced the
        watchdog (each lost race a counted fallback).

        The move is the best thing already known, cheapest first: a mate in
        one, then the root tablebase's move -- a search's own first two
        answers, in its order (#1749) -- the reused tree's most-visited move at this
        position, the previous tree's choice
        (`reply_book_bestmove`), the cached root prior, one fresh root eval if
        what is left of the clock allows it, and only then the first legal move.
        Not a fault: it neither counts in ``bestmove_fallback_used`` nor extends
        the unhealthy streak. One writer, through the usual claim."""
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ponderhit_at = None
        self._ponderhit_event = threading.Event()
        self._ponder_release = threading.Event()
        self._pending_real_limits = None
        self._popped_ponder_move = None
        with self._state_lock:
            self._search_gen += 1
            gen = self._search_gen
        self._live_go = None
        white = root.turn
        clock_ms = args.wtime_ms if white else args.btime_ms
        clock_left_ms = self._move_budget_ms(args, white_to_move=white) or 0
        # The latest the answer may be written (less the watchdog's own margin),
        # and no more than a small share of what is left for the moves after it.
        answer_by_ms = _at_once_answer_by_ms(
            clock_left_ms, (self._clock() - go_received_at) * 1000.0,
        )
        # The go's own deadline is the clock's allowance for this move (too
        # short to search, not too short to evaluate): the eval may use all of
        # it when that is more than the share above -- under CPU load one root
        # eval outran a 10 ms share and the go played its first legal move
        # with 236 ms on the clock (#1732). Never past that deadline, nor past
        # the watchdog's last moment.
        if limits.deadline_ms is not None:
            answer_by_ms = max(answer_by_ms, min(float(limits.deadline_ms),
                                                 clock_left_ms - _WATCHDOG_LAST_MOMENT_MS))
        searchmoves = tuple(args.searchmoves)
        # A movetime binds when no side clock (less MoveOverheadMs) is at or
        # below it: only then may the eval run past the movetime's last moment
        # -- and never past the side clock's: the floor is capped at what is
        # LEFT of that clock now (less MoveOverheadMs and the watchdog's own
        # margin), since the go may already have spent most of it queued.
        overhead_ms = max(0, int(self._options.move_overhead_ms))
        movetime_binds = args.movetime_ms is not None and (
            clock_ms is None or int(clock_ms) - overhead_ms > int(args.movetime_ms)
        )
        min_eval_s = _AT_ONCE_MOVETIME_EVAL_S if movetime_binds else 0.0
        if movetime_binds and clock_ms is not None:
            clock_left_now_ms = (int(clock_ms) - overhead_ms - _WATCHDOG_LAST_MOMENT_MS
                                 - (self._clock() - go_received_at) * 1000.0)
            min_eval_s = max(0.0, min(min_eval_s, clock_left_now_ms / 1000.0))
        move, source = self._clock_exhausted_move(
            root, searchmoves, answer_by_ms, go_received_at, min_eval_s=min_eval_s,
        )
        if not self._claim_answer(gen):
            return
        with _answer_owner():
            if debug_line is not None:
                _println(debug_line)
            # Blame the movetime only when it alone leaves no room to search
            # (`_fit_movetime_limits`); otherwise the clock (its cap or its
            # funding rule) is what answered at once.
            movetime_alone_too_short = args.movetime_ms is not None and (
                args.movetime_ms - _WATCHDOG_LAST_MOMENT_MS - _MOVETIME_FINISH_SLACK_MS
                < _MIN_DEADLINE_MS
            )
            clock_binds = clock_ms is not None and (
                args.movetime_ms is None
                or not movetime_alone_too_short
                or int(clock_ms) - max(0, int(self._options.move_overhead_ms)) < args.movetime_ms
            )
            if queued_ms is not None:
                _println(
                    f"info string go waited {int(queued_ms)} ms behind earlier commands: its "
                    f"{max(0, int(limits.deadline_ms or 0))} ms deadline leaves under the "
                    f"{queued_gate_ms:.0f} ms a minimal search needs; answering at once "
                    f"source={source} move={move}"
                )
            elif not clock_binds:
                _println(
                    f"info string movetime too short to search: movetime {args.movetime_ms} "
                    f"ms leaves a {max(0, int(limits.deadline_ms or 0))} ms deadline, under "
                    f"the {_MIN_DEADLINE_MS} ms minimum search; answering at once "
                    f"source={source} move={move}"
                )
            else:
                _println(
                    f"info string clock too short to search: {clock_ms} ms on the clock, "
                    f"MoveOverheadMs {self._options.move_overhead_ms}, deadline "
                    f"{max(0, int(limits.deadline_ms or 0))} ms; answering at once "
                    f"source={source} move={move}"
                )
            # Through the bestmove guard like every other answer: this go
            # printed no PV, so it adds no line, but it stays the one exit.
            self._publish_bestmove(gen, move)

    def _clock_exhausted_move(
        self, root: Position, searchmoves: tuple[str, ...],
        answer_by_ms: float, go_received_at: float, *, min_eval_s: float = 0.0,
    ) -> tuple[str, str]:
        """``(uci, source)`` for `_answer_clock_exhausted` (worker free).
        ``root``: the go's `Position`, which every tier reads and the tiers'
        choices are checked on (`_unsearched_move`).
        ``answer_by_ms``: when, after ``go_received_at``, the answer must be out;
        ``min_eval_s``: the fresh eval's budget is never less than this
        (`_AT_ONCE_MOVETIME_EVAL_S` when a movetime binds)."""
        # The worker is free here: the live tree is read, and the table probe
        # is not bounded (#1749) -- skipped while an abandoned bounded probe
        # still holds the C root-probe mutex (`_tb_probe_pending`).

        def fresh_eval() -> str | None:
            # Its budget is what is left once the earlier tiers ran.
            budget_s = max(
                min_eval_s, answer_by_ms / 1000.0 - (self._clock() - go_received_at),
            )
            if budget_s < _CLOCK_EXHAUSTED_MIN_EVAL_S:
                return None
            return self._bounded_fresh_eval(root, searchmoves, budget_s)

        return self._unsearched_move(
            root, searchmoves, tb_timeout_s=None, live_tree=True, fresh_eval=fresh_eval,
        )

    def _unsearched_move(
        self, root: Position, searchmoves: tuple[str, ...], *,
        tb_timeout_s: float | None, live_tree: bool,
        fresh_eval: Callable[[], str | None] | None,
    ) -> tuple[str, str]:
        """``(uci, source)`` for every answer no search of THIS go produced:
        the at-once gate (`_clock_exhausted_move`) and the busy-worker /
        failed-search fallback (`_bestmove_fallback`) -- one order (#1756):

        mate in one -> tablebase -> tree -> previous tree -> root policy ->
        fresh eval -> first legal.

        The first two are a search's own first answers, in its order (#1749):
        without them a tablebase root was answered from a tree, a prior or a
        fresh eval, and the table before the mate played a slower win (review
        E, F-1). The table's move is `RootTablebase.pick`'s, threefold-safe
        (#1748). Then a searched tree is never overridden by its own prior.

        ``tb_timeout_s``: None probes the table inline (worker free; skipped
        while an abandoned bounded probe is pending); a number bounds it
        (`_bounded_tb_probe`). ``live_tree``: read the live tree's
        root (`tree_root_bestmove`); False -- a search may still be writing
        that tree, or one just raised mid-chunk -- reads the previous tree's
        between-chunk snapshot of this root instead (``source=prev_tree``).
        ``fresh_eval``: runs the one bounded fresh eval, or None when another
        thread may own the evaluator.

        ``root``: the position's `Position` (#1831 slices 6-7). Every
        worker reader reads it, every tier's choice is checked for legality
        and ``searchmoves`` on it, and the last resort is its first legal
        move."""
        first = self._board_tier_move(root, searchmoves, tb_timeout_s=tb_timeout_s)
        if first is not None:
            self._note_tb_screen(root, first[1], first[0])  # exact answers: noted, not narrowed
            return first
        tiers: list[tuple[str, str, dict[str, object]]] = [
            ("tree", "tree_root_bestmove", {}) if live_tree
            else ("prev_tree", "reply_book_bestmove", {"root_only": True}),
            ("prev_tree", "reply_book_bestmove", {}),
            ("root_policy", "root_policy_bestmove", {}),
            # No cached prior for this root: a move the give-up screen has
            # shown to keep its tablebase class beats a fresh eval's or a
            # square-order move (#1795).
            ("tb_screen", "tb_screen_bestmove", {}),
        ]
        for source, name, extra in tiers:
            reader = getattr(self._worker, name, None)
            if not callable(reader):
                continue
            try:
                candidate = reader(root, searchmoves=searchmoves, **extra)
            except Exception as exc:
                if source == "root_policy":
                    _println(f"info string root-policy fallback unavailable: {exc!r}")
                candidate = None
            if isinstance(candidate, str) and _is_playable_fallback(root, candidate, searchmoves):
                if source not in ("root_policy", "tb_screen") and self._tb_screen_refutes(root, candidate):
                    continue  # a tree move the give-up screen shows dropping the class (#1795)
                self._note_tb_screen(root, source, candidate)
                return candidate, source
        # One forward pass on THIS board, no search, beats a square-order move.
        # Neither it nor the square-order move may play what the give-up
        # screen refuted while an unrefuted move remains (#1795, review E F1).
        unrefuted = self._tb_screen_unrefuted(root, searchmoves)
        if fresh_eval is not None:
            fresh = fresh_eval()
            if (isinstance(fresh, str) and _is_playable_fallback(root, fresh, searchmoves)
                    and (not unrefuted or fresh in unrefuted)):
                self._note_tb_screen(root, "fresh_root_eval", fresh)
                return fresh, "fresh_root_eval"
        move = _legal_fallback_move(root, searchmoves, prefer=unrefuted)
        self._note_tb_screen(root, "first_legal", move)
        return move, "first_legal"

    def _tb_screen_unrefuted(
        self, root: Position, searchmoves: tuple[str, ...],
    ) -> list[str]:
        """The legal moves (inside ``searchmoves`` when given) the give-up
        screen has not refuted, in ``root``'s legal-move order -- empty when it has
        refuted none of them (nothing to steer) or all of them (its knowledge
        cannot keep the class: the tiers answer as without a screen)."""
        refuted_of = getattr(self._worker, "tb_screen_refuted", None)
        if not callable(refuted_of):
            return []
        try:
            # One call per answer (#1825: one per legal move cost a 20-call
            # loop on every unsearched answer, screened root or not).
            refuted = refuted_of(root)
        except Exception:
            return []
        if not isinstance(refuted, frozenset) or not refuted:
            return []
        wanted = set(searchmoves)
        legal = [m for m in root.legal_moves() if not wanted or m in wanted]
        rest = [m for m in legal if m not in refuted]
        return rest if 0 < len(rest) < len(legal) else []

    def _tb_screen_refutes(self, root: Position, move: str) -> bool:
        """True when the worker's give-up screen (`tb_screen`, #1795) has
        shown ``move`` to drop ``root``'s tablebase class."""
        refutes = getattr(self._worker, "tb_screen_refutes", None)
        if not callable(refutes):
            return False
        try:
            return refutes(root, move) is True
        except Exception:
            return False

    def _note_tb_screen(self, root: Position, source: str, move: str) -> None:
        """Under `debug on`, the give-up screen's state beside an unsearched
        answer it could have shaped (`SearchWorker.tb_screen_note`)."""
        if not uci_debug_enabled():
            return
        note = getattr(self._worker, "tb_screen_note", None)
        if not callable(note):
            return
        try:
            text = note(root)
        except Exception:
            return
        if isinstance(text, str):
            _println(f"info string debug: tb_screen {text} source={source} move={move}")

    def _board_tier_move(
        self, root: Position, searchmoves: tuple[str, ...], *,
        tb_timeout_s: float | None,
    ) -> tuple[str, str] | None:
        """``(uci, source)`` from the first `_BOARD_TIERS` tier with a playable
        move, else None. ``tb_timeout_s``: None probes the table inline (the
        worker is free) unless an abandoned bounded probe is still running
        (`_tb_probe_pending`: the tier is skipped); a number bounds the probe
        (`_bounded_tb_probe`)."""
        for source, name in _BOARD_TIERS:
            reader = getattr(self._worker, name, None)
            if not callable(reader):
                continue
            if source == "tablebase" and tb_timeout_s is not None:
                candidate = self._bounded_tb_probe(reader, root, searchmoves, tb_timeout_s)
            elif source == "tablebase":
                # Reserved like a helper's probe (`_reserve_tb_probe`): while
                # another probe holds the C root-probe mutex an inline probe
                # would wait behind it, unbounded, with stop / quit unread
                # (review E / Codex P2 on #1775) -- skipped, the next tier
                # answers; and no helper starts while this one runs.
                done = self._reserve_tb_probe()
                if done is None:
                    continue
                try:
                    candidate = reader(root, searchmoves=searchmoves)
                except Exception:
                    candidate = None
                finally:
                    done.set()
            else:
                try:
                    candidate = reader(root, searchmoves=searchmoves)
                except Exception:
                    candidate = None
            if isinstance(candidate, str) and _is_playable_fallback(root, candidate, searchmoves):
                return candidate, source
        return None

    @property
    def _tb_probe_done(self) -> threading.Event | None:
        """The last reserved table probe's "returned" event (`TbProbeGate.done`)."""
        return self._tb_gate.done

    @_tb_probe_done.setter
    def _tb_probe_done(self, done: threading.Event | None) -> None:
        self._tb_gate.done = done

    def _tb_probe_pending(self) -> bool:
        """The last table probe -- the fallback's or the search shortcut's --
        has not returned (it may hold the C root-probe mutex)."""
        return self._tb_gate.pending()

    def _reserve_tb_probe(self) -> threading.Event | None:
        """`TbProbeGate.reserve`: None while a probe is pending, else a fresh
        unset event the caller sets once its probe has returned (or failed to
        start). Atomic: two fallbacks racing (a parked search's exception
        fallback beside the next busy reply) cannot both start a helper
        (Codex P2 on #1775), nor a fallback beside the search's shortcut."""
        return self._tb_gate.reserve()

    def _bounded_tb_probe(
        self, reader: Callable[..., object], root: Position,
        searchmoves: tuple[str, ...], timeout_s: float,
    ) -> object:
        """``reader(root copy, searchmoves=...)`` on a daemon helper, waited
        at most ``timeout_s``; None on a timeout or a raise.

        The helper gets its own copy of ``root``: a `Position` fills its tables
        lazily, and the caller goes on reading ``root``. One that outlives its wait is
        abandoned: it holds no evaluator and no engine lock, only (possibly)
        the C root-probe mutex, and ends when its probe returns. At most ONE
        is probing: while the last one has not returned the tier is skipped,
        no second helper is started, so helpers cannot pile up across gos.
        "Returned" is its own event, not `is_alive()`: a helper that answered
        is still alive for a moment while its thread exits, and a fallback
        right behind it skipped the table for that."""
        if timeout_s <= 0.0:
            return None
        done = self._reserve_tb_probe()
        if done is None:
            return None
        box: dict[str, object] = {}
        try:
            probe_root = root.copy()
        except BaseException:
            done.set()
            raise

        def run() -> None:
            try:
                box["move"] = reader(probe_root, searchmoves=searchmoves)
            except Exception:
                box["move"] = None
            finally:
                done.set()

        try:
            helper = threading.Thread(target=run, daemon=True, name=_TB_PROBE_THREAD_NAME)
            helper.start()
        except Exception:  # no thread to be had: no table answer, not a raise
            done.set()  # release the reservation: the next probe may run
            return None
        except BaseException:  # KeyboardInterrupt and the like: released, re-raised
            done.set()
            raise
        if not done.wait(timeout_s):
            return None
        return box.get("move")

    def _held_refusal(self, gen: int, hold: threading.Event) -> None:
        hold.wait()
        self._print_refusal(gen)

    def _print_refusal(self, gen: int) -> None:
        with self._state_lock:
            if gen != self._search_gen or self._quit_requested:
                return
        if not self._claim_answer(gen):
            return
        with _answer_owner():
            _println(format_bestmove("0000"))

    def _report_go_args(self, cmd: CmdGo) -> None:
        """Name every part of this `go` that will not be honoured as sent."""
        args = cmd.args
        if args.errors:
            _println(
                "info string go: ignored unusable value(s) "
                + ", ".join(repr(e) for e in args.errors)
                + (" (mate needs N >= 1)" if any(e.startswith("mate ") for e in args.errors) else "")
            )
        if args.truncated:
            _println(
                "info string go: non-integer value(s) rounded toward zero: "
                + ", ".join(args.truncated)
            )
        if args.searchmoves:
            illegal = _illegal_searchmoves(self._position, args.searchmoves)
            if illegal:
                kept = len(args.searchmoves) - len(illegal)
                _println(
                    f"info string go: searchmoves {' '.join(illegal)} not legal here, "
                    f"ignored ({kept} of {len(args.searchmoves)} kept"
                    + ("; nothing left to search, answering bestmove 0000)" if kept == 0 else ")")
                )
        if args.ponder or args.infinite:
            if args.mate is not None and args.infinite:
                _println(
                    f"info string go: mate {args.mate} with infinite: the mate stop is "
                    "not applied; searching until stop"
                )
            elif args.mate is not None:
                _println(
                    f"info string go: mate {args.mate} with ponder: pondering until "
                    f"ponderhit / stop; after ponderhit the search stops once a mate in "
                    f"<= {args.mate} is proven"
                )
            return
        try:
            limits = limits_from_go(
                args, side_to_move_is_white=self._position.turn,
                move_overhead_ms=self._options.move_overhead_ms,
            )
        except Exception:
            return
        if limits.implicit_cap:
            what = (
                f"mate {args.mate} with no other bound" if args.mate is not None
                else "every time/node bound was unparseable"
            )
            _println(
                f"info string go: {what} -- searching at most "
                f"{GO_IMPLICIT_CAP_MS} ms"
                + (", stopping as soon as a mate in <= "
                   f"{args.mate} is proven" if limits.mate_moves is not None else "")
            )

    def _measured_min_chunk_ms(self, args: GoArgs | None = None) -> float | None:
        """The worker's predicted wall time of its smallest chunk, or None (not
        yet measured, or a worker double without one)."""
        if args is not None and args.searchmoves and self._worker.realized_search_path() != "gumbel":
            return None
        get = getattr(self._worker, "measured_min_chunk_ms", None)
        try:
            ms = get() if callable(get) else None
        except Exception:
            return None
        return float(ms) if isinstance(ms, (int, float)) and ms > 0 else None

    def _move_budget_ms(self, args: GoArgs, *, white_to_move: bool) -> int | None:
        """The latest moment (ms after the clock started) this move's answer may
        be written: ``movetime``; else the side to move's remaining clock less
        ``MoveOverheadMs`` (the GUI's pipe and bookkeeping latency, which the
        clock is charged for too: a last-moment answer timed to the raw clock
        landed 0.2 ms and once 31 ms past it); else None (no clock: no
        last-moment threshold). With both, the earlier of the two: a ``movetime``
        longer than the clock must not let the watchdog answer after the flag.
        The watchdog answers its own margin before it."""
        remaining = args.wtime_ms if white_to_move else args.btime_ms
        clock = (
            None if remaining is None
            else max(0, int(remaining) - max(0, int(self._options.move_overhead_ms)))
        )
        if args.movetime_ms is not None:
            return int(args.movetime_ms) if clock is None else min(int(args.movetime_ms), clock)
        return clock

    def _go_wait_budget_s(self, cmd: CmdGo, age_s: float = 0.0) -> float:
        """How long `go` waits for a live search: a share of what is left of its
        deadline after ``age_s`` (the time since the `go` arrived), never less
        than `_GO_WAIT_STOP_FLOOR_S` (capped at the share a fresh `go` would
        wait); 0 (park at once) when no more than that is left. No clock:
        `_GO_WAIT_NO_CLOCK_S`.

        A live search whose go is already answered (#1726) is usually only
        exiting, with no stop latency to cover; one the watchdog answered may
        still be inside a chunk, which the bound below covers too. An aged go
        too short to search after a stop-floor join still waits for it, up to
        what is left of its deadline less the stop floor, kept for the reply. Joined, the
        worker is free and the go answers at once from the tree, the prior or
        a fresh eval (`_answer_clock_exhausted`), not the busy-worker
        fallback's first legal move.

        Sized from the go's own effective limits (`_effective_go_limits`:
        every time option, the piece count, the chunk price), the ones its
        search runs under -- a bare clock split waited past the real hard
        deadline under TimeBudgetScale (review E / Codex on #1775, F-2)."""
        try:
            limits = self._effective_go_limits(cmd.args, self._position.cboard())
        except Exception:
            return _GO_WAIT_NO_CLOCK_S
        if cmd.args.ponder or limits.deadline_ms is None:
            return _GO_WAIT_NO_CLOCK_S
        if limits.implicit_cap:
            # `GO_IMPLICIT_CAP_MS` (a bare `go mate N`) is a safety cap, not a
            # GUI clock: the go's age does not eat into it.
            age_s = 0.0
        deadline_s = max(0.0, limits.deadline_ms / 1000.0)
        left_s = max(0.0, deadline_s - max(0.0, age_s))
        # The stop floor, itself no more than the share a fresh `go` of this
        # deadline would wait: with no age the budget is exactly the old one.
        stop_floor_s = min(_GO_WAIT_STOP_FLOOR_S, _GO_WAIT_MAX_SHARE * deadline_s)
        if age_s > 0.0 and left_s - stop_floor_s < _MIN_DEADLINE_MS / 1000.0:
            # Exactly main. Behind an answered orphan there is no wait: this
            # branch leaves under 30 ms, the reply reserve -- be8114f18 waited
            # to the stop floor there, answering every move of a wedge 1-5 ms
            # before the hard deadline at 2 s + 20 ms (review E, F-5).
            if self._live_search_answered():
                return max(0.0, left_s - stop_floor_s)
            # Even a join of the stop floor would leave less than the minimum
            # search: park the live search now (silenced, never answered for
            # this `go`) and answer from the busy-worker fallback at once.
            return 0.0
        if left_s <= stop_floor_s:
            return 0.0
        floor_s = min(_GO_WAIT_MIN_S, _GO_WAIT_MAX_SHARE * left_s)
        budget = min(_JOIN_TIMEOUT_S, max(floor_s, _GO_WAIT_FRACTION * left_s))
        # With an age, the branch above leaves left_s - 20 ms >= the stop
        # floor, and the share is at most a quarter of left_s (<= left_s - 20 ms
        # from 26.7 ms up): the join always ends with a minimum search left.
        budget = max(stop_floor_s, budget)
        if self._worker_owner_answered() and not self._owners_waited_out():
            budget = max(budget, min(_JOIN_TIMEOUT_S, left_s - _ANSWERED_OWNER_RESERVE_S,
                                     self._expected_leftover_s()))
        return budget

    def _expected_leftover_s(self) -> float:
        """How long an answered owner's leftover -- one network batch or eval
        -- can be expected to take: `_ANSWERED_OWNER_CHUNKS` x the measured
        smallest chunk, at most `_ANSWERED_OWNER_WAIT_CAP_S` (that cap alone
        before any chunk is measured)."""
        min_chunk_ms = self._measured_min_chunk_ms()
        if min_chunk_ms is None:
            return _ANSWERED_OWNER_WAIT_CAP_S
        return min(_ANSWERED_OWNER_WAIT_CAP_S, _ANSWERED_OWNER_CHUNKS * min_chunk_ms / 1000.0)

    def _worker_owners(self) -> list[threading.Thread]:
        """The live threads holding the worker: the search thread, orphans."""
        with self._state_lock:
            owners = [t for t in self._orphan_threads if t.is_alive()]
        thread = self._search_thread
        if thread is not None and thread.is_alive():
            owners.append(thread)
        return owners

    def _owners_waited_out(self) -> bool:
        """Every thread holding the worker already outlasted one go's wait
        that ended in a busy answer (`_waited_out_owners`): a wedge, most
        likely. A go behind it waits only the share, as on main, instead of
        the expected leftover again on every move (review E, F-1)."""
        owners = self._worker_owners()
        return bool(owners) and all(t in self._waited_out_owners for t in owners)

    def _remember_waited_out_owners(self) -> None:
        """A go's full wait ended in a busy answer: remember who held the
        worker (and forget threads that have ended)."""
        self._waited_out_owners = {t for t in self._waited_out_owners if t.is_alive()}
        self._waited_out_owners.update(self._worker_owners())

    def _effective_go_limits(self, args: GoArgs, root: _CBoard) -> SearchLimits:
        """The limits a search of ``root`` (the searched position's native
        board, #1831 slice 4) for ``args`` runs under: every time option
        (MoveOverheadMs, TimeBudgetScale, the optimum fraction, the moves
        horizon), the side to move's clock, the piece count and the measured
        chunk price, movetime-fitted. `_handle_go` and the answered-owner wait
        both read it."""
        return _fit_movetime_limits(args, limits_from_go(
            args,
            side_to_move_is_white=bool(root.turn),
            move_overhead_ms=self._options.move_overhead_ms,
            time_budget_scale=self._options.time_budget_scale,
            optimum_fraction=self._options.optimum_fraction,
            moves_horizon=self._options.moves_horizon,
            pieces=tb_root.men(root),
            min_chunk_ms=self._measured_min_chunk_ms(args),
        ))

    def _worker_owner_answered(self) -> bool:
        """Whatever holds the worker owes no bestmove any more: a live search
        whose go is claimed (`_live_search_answered`), or -- no live search --
        only orphans (each parked answered or silenced) and fresh-eval helpers.
        False with the worker free: there is nothing to wait for."""
        if self._live_search_answered():
            return True
        thread = self._search_thread
        if thread is not None and thread.is_alive():
            return False
        with self._state_lock:
            return any(t.is_alive() for t in self._orphan_threads)

    def _live_search_answered(self) -> bool:
        """The search thread is alive and its go's bestmove is claimed: by the
        thread itself (printing it, or past it and exiting) or by the watchdog."""
        thread = self._search_thread
        with self._state_lock:
            return (thread is not None and thread.is_alive()
                    and self._claimed_gen == self._search_gen)

    def _failed_go_fresh_eval_budget_s(self, cmd: CmdGo) -> float | None:
        """A tenth of what is left of this `go`'s clock since receipt (None: no clock).

        The reply for a `go` whose handler raised runs after the bounded wait;
        its fresh eval must fit in what remains, not take a fixed 150 ms."""
        received = self._go_received_at
        if received is None or cmd.args.ponder:
            return None
        try:
            limits = limits_from_go(
                cmd.args, side_to_move_is_white=self._position.turn,
                move_overhead_ms=self._options.move_overhead_ms,
            )
        except Exception:
            return None
        if limits.deadline_ms is None:
            return None
        remaining_s = limits.deadline_ms / 1000.0 - (self._clock() - received)
        return max(0.0, remaining_s) * 0.1

    def _handle_stop(self) -> None:
        if uci_debug_enabled():
            # When this handler took the `stop` (the GUI's line plus the stdin
            # hand-off before it), for the live search's chunk line.
            gen = self._search_gen
            self._stop_seen.setdefault(gen, time.monotonic())
            for old in [g for g in list(self._stop_seen) if g <= gen - _STOP_SEEN_KEEP_GENS]:
                self._stop_seen.pop(old, None)
        try:
            # The GUI is waiting for this bestmove: a search that has not stopped
            # within a second is parked and answered from the fallback.
            self._wait_for_search(
                timeout_s=min(_JOIN_TIMEOUT_S, _GO_WAIT_NO_CLOCK_S), answer_parked=True,
            )
        except SearchNotQuiescent as exc:
            # Stop remains requested. Keep the owner available for a later join.
            # Under `quit` the line is bounded: the search that did not stop may
            # be a writer blocked on a stdout the GUI no longer drains.
            (_println_bounded if self._quit_requested else _println)(f"info string {exc}")

    def _handle_ponderhit(self, cmd: CmdPonderHit | None = None) -> None:
        """Opponent played our predicted move. Convert open-ended ponder
        search into a time-bounded real search, keeping the MCTS tree.
        """
        if self._search_thread is None or not self._search_thread.is_alive():
            return
        if self._search_thread is self._fallback_reply_thread:
            # A failed `go ponder` is answered by a reply-only thread; ponderhit
            # releases it exactly as `stop` would.
            self._ponder_release.set()
            return
        if self._pending_real_limits is None:
            return
  # Signal the search loop: next iteration, swap ponder-deadline
  # for real-deadline.
        with self._state_lock:
            if self._ponderhit_at is not None:
                return
            ponder_stop = self._stop_event
            # The real phase's clock started when the ponderhit arrived on
            # stdin, not when this handler got the GIL.
            self._ponderhit_at = _receipt_time(None if cmd is None else cmd.received_at)
            self._ponderhit_event.set()
            gen = self._search_gen
        real = self._pending_real_limits
        if not real.is_open_ended():
            # The real phase's clock starts at ponderhit; its stop event is the
            # go's cancel event (see `_run_search`).
            live = self._live_go
            self._arm_watchdog(
                gen, started_at=self._ponderhit_at, deadline_ms=real.deadline_ms,
                budget_ms=self._pending_real_budget_ms,
                root=self._position,
                searchmoves=live.searchmoves if live is not None else (),
                thread=self._search_thread, stops=(self._cancel_event,),
            )
        ponder_stop.set()
        self._ponder_release.set()

    def _handle_setoption(self, cmd: CmdSetOption) -> None:
  # Same barrier as _handle_position / _handle_newgame / _handle_isready:
  # options must not mutate while a search thread is still reading them.
  # In particular SyzygyPath swaps the shared tablebase cache, which the
  # search thread probes through on every leaf batch.
        name = cmd.name.lower()
        try:
            self._wait_for_search()
        except SearchNotQuiescent:
  # A stuck search (orphan) still holds the worker. Reporting-only options write
  # one plain field the next info emission reads (no evaluator, tree or pool),
  # and the orphan's own output is silenced, so they apply now. Everything else
  # -- Hash resizes the growth step of the C tree the orphan is still searching
  # -- stays rejected (the previous value stays in force).
            if name not in self._REPORTING_ONLY_OPTIONS:
                raise
            _println(
                f"info string setoption {cmd.name}: applied while a stuck search still "
                "holds the worker (reporting option only)"
            )
  # A building option mid-game is applied here, synchronously, inside the
  # setoption transaction of `dispatch` (rolled back on failure). Nothing is
  # deferred: no background build exists that it could race.
  # SyzygyPath is special: empty value is meaningful (sentinel for unset),
  # all others bail when value is None.
        if name == "syzygypath":
            self._set_syzygy_path(cmd.value)
            return
        handler = self._SETOPTION_HANDLERS.get(name)
        search_opt = OPTIONS_BY_NAME.get(name)
        if handler is None and search_opt is None:
  # UCI says to ignore an unknown option; ignoring it SILENTLY is how a typo in
  # a tournament config (`Syzygy50MoveRul`) goes unnoticed for a whole event.
            _println(f"info string setoption {cmd.name!r}: unknown option, ignored")
            return
        if cmd.value is None:
            _println(f"info string setoption {cmd.name}: no value given, ignored")
            return
        if handler is not None:
            handler(self, cmd.value)
            return
        assert search_opt is not None
        self._set_search_option(search_opt, cmd.value)

  # ─── search-parameter options ─────────────────────────────────────────────

    def _set_search_option(self, opt: SearchOption, raw: str) -> None:
        """Parse, range-check, apply, and report one registry option.

        The reporting is the load-bearing half. UCI gives a GUI no way to see a
        rejected option, so a bad value that is quietly dropped and an inert
        option that is quietly accepted look identical to an operator: the
        engine plays on and the number in their config file never mattered.
        Every branch here says what happened on an `info string`.
        """
        parsed = self._parse_search_value(opt, raw)
        if parsed is None:
            return
        if (opt.field in self._REBUILDING_SEARCH_FIELDS
                and parsed == self._options.search_value(opt.field)):
            self._unchanged(opt.name, parsed)
            return
        if (opt.field in self._REBUILDING_SEARCH_FIELDS
                and self._rebuild_refused_after_fault(opt.name)):
            return
        self._options.set_search_value(opt.field, parsed)
        self._apply_search_option(opt, parsed)
        path = self._worker.realized_search_path()
        values = self._worker.realized_search_values()
        why = inert_reason(opt, path, values)
        if why is None:
  # Reaches the search. It may still be pinned inside a branch whose members
  # are all equivalent — say so, but do NOT say "no effect": this setoption may
  # have just CROSSED a branch boundary and changed the played move. Claiming
  # otherwise is the same defect as a silently-ignored knob, sign-flipped.
            note = branch_note(opt, path, values)
            scope = scope_note(opt, path)
            if note is not None:
                _println(
                    f"info string {opt.name} set to {parsed} — reaches the live "
                    f"search; {note}. Use `searchconfig` to see every realized "
                    "value."
                )
            elif scope is not None:
                _println(
                    f"info string {opt.name} set to {parsed} — reaches only part "
                    f"of the live search: {scope}. Use `searchconfig` to see "
                    "every realized value."
                )
            else:
                _println(f"info string {opt.name} set to {parsed}")
            return
  # Accepted (a GUI must not see an error for a legal option) but never
  # silent: this is the exact shape of the c_puct-under-Gumbel defect.
        _println(
            f"info string {opt.name} set to {parsed} — NO EFFECT on the live "
            f"search: {why}. Use `searchconfig` to see every realized value."
        )

    def _parse_search_value(
        self, opt: SearchOption, raw: str,
    ) -> SearchValue | None:
        """Value for ``opt`` from a UCI token, or None (with a reason printed).

        Floats ride `type string` because UCI has no float type — lc0's
        PolicyTemperature convention — so parsing and range-checking are the
        engine's job, and an unchecked one would accept `PolicyTemperature 0`
        and divide the logits by zero.
        """
        text = raw.strip()
        if opt.kind == "check":
            lowered = text.lower()
            if lowered not in ("true", "false"):
                _println(
                    f"info string {opt.name}: expected true/false, got {text!r}; "
                    f"keeping {self._options.search_value(opt.field)}"
                )
                return None
            return lowered == "true"
        if opt.kind == "combo":
            if text not in opt.choices:
                _println(_combo_refusal(
                    opt.name, text, opt.choices, str(self._options.search_value(opt.field)),
                ))
                return None
            return text
        try:
            value: float | int = (
                int(text) if opt.kind == "spin" else float(text)
            )
        except ValueError:
            _println(
                f"info string {opt.name}: {text!r} is not "
                f"{'an integer' if opt.kind == 'spin' else 'a number'}; "
                f"keeping {self._options.search_value(opt.field)}"
            )
            return None
        lo, hi = opt.lo, opt.hi
      # ⚑ The finiteness clause is load-bearing, not belt-and-braces. Every
      # comparison against `nan` is False, so the range pair alone waved
      # `PolicyTemperature nan` through: it was stored, `searchconfig` reported
      # it LIVE, and the search ran UNTEMPERED because `policy_temp_active(nan)`
      # is False. The startup half of this same guard
      # (`__main__._refuse_out_of_range_startup_value`) writes the range as the
      # chained `lo <= v <= hi`, which refuses nan -- two halves of one guard,
      # sharing bounds and disagreeing on the one value that is silently
      # dropped rather than loudly wrong.
        # Python integers are finite; converting a large spin to float can overflow.
        if (isinstance(value, float) and not math.isfinite(value)) or (
            (lo is not None and value < lo) or (hi is not None and value > hi)
        ):
            _println(
                f"info string {opt.name}: {value} is out of range "
                f"[{lo}, {hi}]; keeping {self._options.search_value(opt.field)}"
            )
            return None
        return value

    # Search options whose apply reinstalls a pool / PUCT helper
    # (``_apply_search_option``): an unchanged value must not rebuild.
    _REBUILDING_SEARCH_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"vloss_weight", "c_puct", "cpuct_factor", "cpuct_base", "fpu_reduction"})

    def _apply_search_option(
        self, opt: SearchOption, value: SearchValue,
    ) -> None:
        """Push one option into the object the search actually reads.

        The three worker-level fields do not live on GumbelConfig at all, and
        the PUCT knobs are copied into the PucvChunker / pool configs
        at CONSTRUCTION time — so for those, assigning the config field is
        precisely the "accepted then ignored" failure, and the reinstall is the
        part that makes the option real.
        """
        field = opt.field
        if field == "chunk_sims":
            self._worker.set_chunk_sims(int(value))
            return
        if field == "vloss_weight":
            self._worker.set_vloss_weight(int(value))
            self._reinstall_configured_search_path()
            return
        if field == "minibatch_size":
            self._worker.set_minibatch_size(int(value))
            self._warmup_dirty = True
            return
        if field == "root_noise_scale":
            self._worker.set_root_noise_scale(float(value))
            return
        if field == "history_fill":
            self._worker.set_history_fill(bool(value))
            return
        self._worker.set_gumbel_field(field, value)
        if field in ("c_puct", "cpuct_factor", "cpuct_base", "fpu_reduction"):
  # `_sync_cpuct_to_worker` already owns the rebuild-the-PUCT-helpers dance
  # (live tree scaling + whichever pool cached the value at install).
            self._sync_cpuct_to_worker()

    def _handle_searchconfig(self) -> None:
        """`searchconfig`: dump every realized search parameter, LIVE or INERT.

        Not in the UCI spec — no GUI sends it — which is the point: it is for
        the operator setting up a TCEC/cutechess config, who needs to prove the
        engine used what the config said. Values are read off the live worker,
        so `UseVL=true` on an evaluator that cannot support it reports the path
        that actually ran rather than the one that was asked for.
        """
        self._wait_for_search()
        path = self._worker.realized_search_path()
        values = self._worker.realized_search_values()
        _println(
            f"info string searchconfig path={path} "
            f"({PATH_DESCRIPTIONS.get(path, path)}) {self._searchconfig_devices(path)}"
        )
        failed = getattr(self._worker, "failed_pool_devices", None)
        failed_devices = failed() if callable(failed) else ()
        if isinstance(failed_devices, tuple) and failed_devices:
            _println(
                f"info string searchconfig {self._pool_degraded_summary() or 'multi-GPU degraded'}"
            )
        for name, value, status, why in realized_rows(path, values):
            suffix = f" — {why}" if why else ""
            _println(f"info string searchconfig {name} = {value} [{status}]{suffix}")
        rows = realized_rows(path, values)
        inert = sum(1 for _, _, s, _ in rows if s == "INERT")
  # `BRANCH` is counted apart from `INERT` on purpose: an operator proving
  # their config must not read "this parameter is not reaching the search"
  # (CPuct under Gumbel) off the same number as "you cannot vary it without
  # crossing its branch boundary" (QVisitExpRoot at its shipped -1.0).
        branch = sum(1 for _, _, s, _ in rows if s == "BRANCH")
        _println(
            f"info string searchconfig {len(rows) - inert - branch} live, "
            f"{branch} branch-pinned, {inert} inert on path={path}"
        )

    def _searchconfig_devices(self, path: str) -> str:
        """``devices=N`` for the searchconfig path line: the devices the search
        evaluates on, read off the engine rather than implied by the path name.
        Several devices on a non-pool path are the routing dispatcher, which
        runs them one call at a time; say so."""
        n = max(1, len(self._search_devices or ()))
        if n > 1 and path not in ("pucv_pool", "rpg"):
            return f"devices={n} (routing dispatcher: one device call at a time)"
        return f"devices={n}"

  # ─── setoption handlers ────────────────────────────────────────────────────
  # Each takes the raw value string and is responsible for parsing + clamping.
  # Non-int values keep the prior value, and say so.
    @staticmethod
    def _parse_clamped_int(value: str, name: str) -> int | None:
        """Parse hand-written spin option ``name`` and clamp it to ``_SPIN_BOUNDS``.

        CLAMP, not reject, at both ends: clamping is what this engine always did
        at the low end (``Hash 256`` -> 1024 is pinned by a test), and a GUI that
        sends ``Threads 128`` or ``MaxBatch 50000000`` means "as much as you
        allow", which the advertised maximum answers. Every clamp is announced on
        an ``info string`` -- a silently moved value is this repo's signature
        defect. Registry search options keep their own reject-with-reason rule
        (``_parse_search_value``).
        """
        try:
            requested = int(value.strip())
        except ValueError:
            _println(f"info string {name}: {value.strip()!r} is not an integer; ignored")
            return None
        lo, hi = _SPIN_BOUNDS[name]
        n = min(hi, max(lo, requested))
        if requested < lo:
            _println(
                f"info string {name} {requested} is below the advertised minimum "
                f"{lo}; using {n}"
            )
        elif requested > hi:
            _println(
                f"info string {name} {requested} is above the advertised maximum "
                f"{hi}; using {n}"
            )
        return n

    @staticmethod
    def _parse_check(value: str, name: str, current: bool) -> bool | None:
        """``true`` / ``false`` (any case) for a check option, else None with an
        `info string`: anything else used to read as false, silently."""
        text = value.strip().lower()
        if text in ("true", "false"):
            return text == "true"
        _println(
            f"info string {name}: expected true/false, got {value.strip()!r}; "
            f"keeping {'true' if current else 'false'}"
        )
        return None

    def _path_note(self, applies_on: tuple[str, ...], when: str) -> str:
        """`` -- NO EFFECT ...`` when the live search path is not one of
        ``applies_on``; empty when the value reaches the live search."""
        path = self._worker.realized_search_path()
        if path in applies_on:
            return ""
        return f" — NO EFFECT on the live search (path={path}); used {when}"

    def _set_hash(self, value: str) -> None:
  # The handshake advertises `min 1024` but enforcement used to floor at 1, so a
  # GUI's conventional `Hash 256` was accepted and then quietly crippled the
  # engine: `advance_root` refuses cross-move reuse once the tree passes
  # `max_tree_bytes // 2`, and the initial reserve alone is ~8.6 MB — so any
  # Hash below ~17 MB kills reuse from move one and throttles every chunk.
  # Advertisement and enforcement now agree, and a clamp is announced.
        n = self._parse_clamped_int(value, "Hash")
        if n is None:
            return
        self._options.hash_mb = n
        self._worker.set_max_tree_mb(n)

    def _set_ponder(self, value: str) -> None:
        enabled = self._parse_check(value, "Ponder", self._options.ponder)
        if enabled is None:
            return
        self._options.ponder = enabled

    def _multi_gpu_path_active(self) -> bool:
        """True when a multi-GPU pool (RPG or PUCV) owns search dispatch."""
        return (
            self._options.search_parallel == "gumbel"
            or self._options.use_multi_gpu_pucv
        )

    def _set_threads(self, value: str) -> None:
        """`Threads`: accepted (GUIs send it) and reported as having no effect.

        DeepFin is a GPU engine; CPU threads are not its scaling axis, and the
        search algorithm must not follow a GUI's generic concurrency setting.
        Stored so the handshake echoes it back, and said out loud -- an accepted
        and silently ignored value is this repo's signature defect.
        """
        n = self._parse_clamped_int(value, "Threads")
        if n is None:
            return
        self._options.threads = n
        _println(
            f"info string Threads set to {n} — NO EFFECT on the search: the "
            f"search path is path={self._worker.realized_search_path()} "
            "(one walker; SearchWalkers above 1 also runs as 1, #1786)"
        )

    @staticmethod
    def _unchanged(name: str, value: object) -> None:
        """A rebuilding option set to the value already in force: nothing is
        rebuilt. GUIs resend every option at each engine start or game, and a
        rebuild after a device fault leaves the old workers parked (``wedge``)
        -- so a resend must never be a rebuild. Said out loud, not dropped."""
        _println(f"info string {name} already {value}; nothing rebuilt")

    @staticmethod
    def _rebuild_refused_after_fault(name: str) -> bool:
        """True (and announced) when a rebuilding option change must be
        refused: a device fault this session has already left
        ``_PARKED_REBUILD_CAP`` worker threads parked. The current value
        stays in force."""
        fault = wedge.device_fault()
        if fault is None:
            return False
        parked = len(wedge.parked_threads())
        if parked < _PARKED_REBUILD_CAP:
            return False
        _println(
            f"info string WARNING {name} not changed: {parked} worker threads are "
            f"parked after a device fault this session ({fault}), the limit is "
            f"{_PARKED_REBUILD_CAP} (each rebuild parks more and keeps their evaluators); "
            "restart the engine to change it"
        )
        return True

    def _set_search_walkers(self, value: str) -> None:
        """`SearchWalkers`: accepted for GUIs and configs that send it; any value
        runs as 1 walker (#1786).

        The PUCT walker pool a value above 1 selected was 16-24x slower than one
        walker on a GPU, a re-tuned pool would still be a slower twin of `UseVL`
        (the batched PUCT path), and it is deleted. A request above 1 is said
        once, naming the path that really runs: an accepted and silently ignored
        value is this repo's signature defect.
        """
        n = self._parse_clamped_int(value, "SearchWalkers")
        if n is None:
            return
        if n > 1:
            _println(walkers_retired_note(n, "SearchWalkers", self._worker.realized_search_path()))
            return
        self._unchanged("SearchWalkers", n)

    def _set_leaf_gather(self, value: str) -> None:
        """`LeafGather`: accepted and echoed in the handshake; no effect (it sized
        the walker pool's batch, which is deleted, #1786), said so."""
        n = self._parse_clamped_int(value, "LeafGather")
        if n is None:
            return
        if n == self._options.leaf_gather:
            self._unchanged("LeafGather", n)
            return
        self._options.leaf_gather = n
        _println(
            f"info string LeafGather set to {n} — NO EFFECT on any search path: it sized "
            "the walker pool's batch, which is deleted (#1786)"
        )

    def _set_use_vl(self, value: str) -> None:
        parsed = self._parse_check(value, "UseVL", self._options.use_vl)
        if parsed is None:
            return
        enabled = parsed
        if enabled == self._options.use_vl:
            self._unchanged("UseVL", "on" if enabled else "off")
            return
        self._options.use_vl = enabled
        self._worker.set_use_pucv(enabled, gather=self._options.vl_gather)
        if self._multi_gpu_path_active():
            mode = (
                "SearchParallel=gumbel"
                if self._options.search_parallel == "gumbel"
                else "UseMultiGpuPUCV"
            )
            _println(
                f"info string UseVL {'on' if enabled else 'off'} "
                f"(deferred — {mode} is active; "
                f"gather={self._options.vl_gather})",
            )
            return
        self._warmup_dirty = True
        _println(
            f"info string UseVL {'on' if enabled else 'off'} "
            f"(gather={self._options.vl_gather}; "
            f"requires a 2-slot async evaluator)"
        )

    def _set_use_multi_gpu_pucv(self, value: str) -> None:
        parsed = self._parse_check(value, "UseMultiGpuPUCV", self._options.use_multi_gpu_pucv)
        if parsed is None:
            return
        enabled = parsed
        pool_live = getattr(self._worker, "_pucv_pool", None) is not None
        if enabled == self._options.use_multi_gpu_pucv and (
                not enabled or (self._options.search_parallel != "gumbel" and pool_live)):
            # "on" is a resend only while the pool is installed: on while
            # SearchParallel=gumbel switches pools, and leaving gumbel calls
            # this to reinstall the pool the RPG install tore down.
            self._unchanged("UseMultiGpuPUCV", "on" if enabled else "off")
            return
        if self._rebuild_refused_after_fault("UseMultiGpuPUCV"):
            return
        if not enabled:
            had_pool = getattr(self._worker, "_pucv_pool", None) is not None
            # Size the primary for the remaining path: RPG still needs only
            # device 0; the routing path uses all devices.
            # Build the replacement primary BEFORE tearing the pool down: a
            # failed build leaves pool, primary and options exactly as they were.
            new_eval = None
            if (
                self._rebuild_evaluator is not None
                and self._rebuild_multi_gpu_pucv_factories is not None
            ):
                previous = self._options.use_multi_gpu_pucv
                self._options.use_multi_gpu_pucv = False
                try:
                    new_eval = self._rebuild_or_keep(
                        "UseMultiGpuPUCV off", self._options.max_batch,
                        self._options.eval_cache_entries,
                    )
                finally:
                    self._options.use_multi_gpu_pucv = previous
                if new_eval is None:
                    return
            self._options.use_multi_gpu_pucv = False
            self._worker.clear_multi_gpu_pucv()
            if new_eval is not None:
                self._worker.set_evaluator(new_eval)
            self._warmup_dirty = True
            _println("info string UseMultiGpuPUCV off")
            # If SearchParallel still advertises gumbel, reinstall it — the
            # PUCV install tore the RPG pool down, and leaving search_parallel
            # sticky without a live pool would fall through to classic.
            if self._options.search_parallel == "gumbel":
                self._try_install_root_parallel_gumbel()
            elif had_pool:
                # install_multi_gpu_pucv tears down UseVL; restore it the same
                # way leave-Gumbel does. Without this, gumbel → UseMultiGpuPUCV
                # on (forces sp=pucv) → off leaves the UseVL flag set but no
                # live path materialised.
                self._reinstall_configured_search_path(after_leaving_gumbel=True)
            return
        n_devices = self._install_multi_gpu_pucv_pool(rebuild_primary=True)
        if n_devices is None:
            return
        # Mutual exclusion with SearchParallel=gumbel: the pool install clears
        # RPG, so the advertised mode must follow or the next MaxBatch
        # reinstall (which prefers search_parallel) would silently flip back.
        self._options.use_multi_gpu_pucv = True
        self._options.search_parallel = "pucv"
        self._warmup_dirty = True
        gather = min(self._options.vl_gather, self._options.max_batch)
        _println(
            f"info string UseMultiGpuPUCV on "
            f"(devices={n_devices} gather={gather})"
        )
        # The pool selects with plain PUCT and never reads c_scale/c_visit, so the
        # tuned Gumbel values silently stop applying while it is installed.
        _println(
            "info string note: c_scale/c_visit are inactive on the multi-GPU "
            "PUCV pool (plain PUCT); a single device restores "
            "the c_scale-tuned classic Gumbel path"
        )

    def _install_multi_gpu_pucv_pool(self, *, rebuild_primary: bool = False) -> int | None:
        """Install/reinstall the multi-GPU pool from current options.

        Returns device count on success, or None (and leaves
        ``use_multi_gpu_pucv`` False) when factories are missing or fewer
        than two devices. ``rebuild_primary`` stages a single-device primary
        after checking factory availability. Other reinstalls retain theirs.
        """
        if self._rebuild_multi_gpu_pucv_factories is None:
            self._options.use_multi_gpu_pucv = False
            _println("info string UseMultiGpuPUCV unavailable — no per-device factories wired")
            return None
        gather = min(self._options.vl_gather, self._options.max_batch)
        factories = self._rebuild_multi_gpu_pucv_factories(
            self._options.max_batch, gather,
        )
        if len(factories) < 2:
            self._options.use_multi_gpu_pucv = False
            _println("info string UseMultiGpuPUCV unavailable — need at least two devices")
            return None
        new_eval = None
        if rebuild_primary and self._rebuild_evaluator is not None:
            # The entry factory closes over these shared options. Construction
            # must see the intended topology, including when leaving RPG.
            # The setoption search barrier excludes readers; restore before
            # installing so only a successful transition commits the options.
            previous = self._options.use_multi_gpu_pucv, self._options.search_parallel
            self._options.use_multi_gpu_pucv = True
            self._options.search_parallel = "pucv"
            try:
                new_eval = self._rebuild_evaluator(
                    self._options.max_batch, self._options.eval_cache_entries,
                )
            finally:
                self._options.use_multi_gpu_pucv, self._options.search_parallel = previous
        # Pool first, primary swap last: if the pool install raises, the old
        # primary is still installed and the new one is retired here.
        try:
            self._worker.install_multi_gpu_pucv(
                factories, gather=gather, as_factories=True,
            )
        except BaseException:
            _close_quietly(new_eval)
            raise
        if new_eval is not None:
            self._worker.set_evaluator(new_eval, keep_pools=True)
        warm = getattr(self._worker, "warm_primary_runner", None)
        if callable(warm):
            warm()  # the (possibly new) primary's guarded thread, before readyok
        return len(factories)

    def _set_pucv_pending_mode(self, value: str) -> None:
        normalized = value.strip().lower().replace("_", "-")
        if normalized not in ("legacy", "virtual-mean"):
            _println(_combo_refusal("PUCVPendingMode", value, ("legacy", "virtual-mean"),
                                    self._options.pucv_pending_mode))
            return
        if normalized == self._options.pucv_pending_mode:
            self._unchanged("PUCVPendingMode", normalized)
            return
        if self._rebuild_refused_after_fault("PUCVPendingMode"):
            return
        self._options.pucv_pending_mode = normalized
        self._worker.set_pucv_vloss_mode(1 if normalized == "virtual-mean" else 0)
        if self._options.search_parallel == "gumbel":
            # set_pucv_vloss_mode re-points the live RPG chunkers, so no
            # reinstall is needed — but don't let a stale use_multi_gpu_pucv
            # flag replace the Gumbel pool either. Report what the descent
            # will actually use, not what was requested.
            realized = self._worker.realized_rpg_vloss_mode()
            if realized is not None:
                _println(f"info string RPG vloss_mode={realized}")
        elif self._options.use_multi_gpu_pucv:
            # Pool config changed (vloss_mode); reinstall only — primary stays.
            self._install_multi_gpu_pucv_pool()
        _println(
            f"info string PUCVPendingMode set to {normalized}"
            + self._path_note(
                ("pucv", "pucv_pool", "rpg"),
                "by UseVL / UseMultiGpuPUCV / SearchParallel=gumbel",
            )
        )

    def _set_search_parallel(self, value: str) -> None:
        """Switch the multi-GPU search mode: ``gumbel`` installs the
        root-parallel Gumbel pool (>= 2 device factories required, else the
        option reverts to ``pucv``); ``pucv`` tears it down and restores the
        UseMultiGpuPUCV / UseVL routing. Single-device configs never
        construct the new module — dispatch falls through to the classic
        paths untouched."""
        normalized = value.strip().lower()
        if normalized not in ("pucv", "gumbel"):
            _println(_combo_refusal("SearchParallel", value, ("pucv", "gumbel"),
                                    self._options.search_parallel))
            return
        if normalized == self._options.search_parallel and (
                normalized == "pucv" or getattr(self._worker, "_rpg_pool", None) is not None):
            # "gumbel" is a resend only while the root-parallel pool is live
            # (after a retirement it rebuilds the pool, as documented).
            self._unchanged("SearchParallel", normalized)
            return
        if self._rebuild_refused_after_fault("SearchParallel"):
            return
        if normalized == "gumbel":
            if not self._try_install_root_parallel_gumbel(
                rebuild_primary=self._options.search_parallel != "gumbel",
            ):
                return
            return
        was_gumbel = self._options.search_parallel == "gumbel"
        # Build the replacement primary BEFORE clearing the RPG pool, under the
        # target topology: a failed build leaves the pool and options as they were.
        new_eval = None
        if (was_gumbel and not self._options.use_multi_gpu_pucv
                and self._rebuild_evaluator is not None):
            previous = self._options.search_parallel
            self._options.search_parallel = "pucv"
            try:
                new_eval = self._rebuild_or_keep(
                    "SearchParallel pucv", self._options.max_batch,
                    self._options.eval_cache_entries,
                )
            finally:
                self._options.search_parallel = previous
            if new_eval is None:
                return
        self._options.search_parallel = "pucv"
        self._worker.clear_root_parallel_gumbel()
        if new_eval is not None:
            self._worker.set_evaluator(new_eval)
        self._warmup_dirty = True
        _println("info string SearchParallel pucv")
        # Restore whichever non-RPG path is configured. install_root_parallel
        # gumbel cleared single-thread PUCV, so leaving only
        # clear_root_parallel_gumbel would fall through to single-thread
        # classic Gumbel even with UseVL / PUCV on.
        self._reinstall_configured_search_path(after_leaving_gumbel=True)

    def _try_install_root_parallel_gumbel(self, *, rebuild_primary: bool = False) -> bool:
        """Install the RPG pool from current MaxBatch/VLGather. On success
        sets ``search_parallel=gumbel`` and suppresses the PUCV auto-enable
        flag so later MaxBatch rebuilds reinstall Gumbel, not PUCV. Returns
        False (and reverts the option to pucv) when factories are missing
        or fewer than two devices are available."""
        if self._rebuild_multi_gpu_pucv_factories is None:
            self._options.search_parallel = "pucv"
            _println(
                "info string SearchParallel gumbel unavailable — "
                "no per-device factories wired",
            )
            return False
        gather = min(self._options.vl_gather, self._options.max_batch)
        factories = self._rebuild_multi_gpu_pucv_factories(
            self._options.max_batch, gather,
        )
        if len(factories) < 2:
            self._options.search_parallel = "pucv"
            _println(
                "info string SearchParallel gumbel unavailable — "
                "need at least two devices",
            )
            return False
        new_eval = None
        if rebuild_primary and self._rebuild_evaluator is not None:
            # Preflight factories first, then let the primary factory observe
            # the intended topology, as in the multi-GPU PUCV transition.
            previous = self._options.search_parallel
            self._options.search_parallel = "gumbel"
            try:
                new_eval = self._rebuild_evaluator(
                    self._options.max_batch, self._options.eval_cache_entries,
                )
            finally:
                self._options.search_parallel = previous
        previous_mode = self._options.search_parallel
        self._options.search_parallel = "gumbel"
        # search_parallel is the source of truth while Gumbel is selected:
        # _reinstall_configured_search_path prefers it over use_multi_gpu_pucv
        # so MaxBatch/EvalCache/VLGather rebuilds reinstall RPG, not PUCV.
        # The use_multi_gpu_pucv flag is left intact so switching back to
        # SearchParallel=pucv can restore the multi-GPU PUCV pool.
        # Pool first, primary swap last (see _install_multi_gpu_pucv_pool).
        try:
            self._worker.install_root_parallel_gumbel(
                factories, gather=gather, as_factories=True,
                devices=list(self._search_devices) if self._search_devices else None,
                info_string_cb=_emit_info_string,
                open_vpa=int(self._options.rpg_open_vpa),
                min_vpa=int(self._options.rpg_min_vpa),
                min_keep=int(self._options.rpg_min_keep),
                open_budget_frac=float(self._options.rpg_open_budget_frac),
            )
        except BaseException:
            self._options.search_parallel = previous_mode
            _close_quietly(new_eval)
            raise
        if new_eval is not None:
            self._worker.set_evaluator(new_eval, keep_pools=True)
        warm = getattr(self._worker, "warm_primary_runner", None)
        if callable(warm):
            warm()  # the (possibly new) primary's guarded thread, before readyok
        self._warmup_dirty = True
        _println(
            f"info string SearchParallel gumbel on "
            f"(groups={len(factories)} gather={gather} "
            f"open_vpa={self._options.rpg_open_vpa} "
            f"min_vpa={self._options.rpg_min_vpa} "
            f"min_keep={self._options.rpg_min_keep} "
            f"vloss_mode={self._worker.realized_rpg_vloss_mode()})",
        )
        return True

    def _reinstall_rpg_if_active(self, *, reason: str) -> None:
        """Re-apply root-parallel Gumbel when schedule knobs change mid-run."""
        if self._options.search_parallel != "gumbel":
            return
        if not self._try_install_root_parallel_gumbel():
            return
        _println(f"info string RPG reinstalled after {reason}")

    def _set_rpg_open_vpa(self, value: str) -> None:
        n = self._parse_clamped_int(value, "RPGOpenVPA")
        if n is None:
            return
        if n == self._options.rpg_open_vpa:
            self._unchanged("RPGOpenVPA", n)
            return
        if self._rebuild_refused_after_fault("RPGOpenVPA"):
            return
        self._options.rpg_open_vpa = n
        _println(
            f"info string RPGOpenVPA set to {self._options.rpg_open_vpa}"
            + self._path_note(("rpg",), "when SearchParallel=gumbel installs the root-parallel pool")
        )
        self._reinstall_rpg_if_active(reason="RPGOpenVPA")

    def _set_rpg_min_vpa(self, value: str) -> None:
        n = self._parse_clamped_int(value, "RPGMinVPA")
        if n is None:
            return
        if n == self._options.rpg_min_vpa:
            self._unchanged("RPGMinVPA", n)
            return
        if self._rebuild_refused_after_fault("RPGMinVPA"):
            return
        self._options.rpg_min_vpa = n
        _println(
            f"info string RPGMinVPA set to {self._options.rpg_min_vpa}"
            + self._path_note(("rpg",), "when SearchParallel=gumbel installs the root-parallel pool")
        )
        self._reinstall_rpg_if_active(reason="RPGMinVPA")

    def _set_rpg_min_keep(self, value: str) -> None:
        n = self._parse_clamped_int(value, "RPGMinKeep")
        if n is None:
            return
        if n == self._options.rpg_min_keep:
            self._unchanged("RPGMinKeep", n)
            return
        if self._rebuild_refused_after_fault("RPGMinKeep"):
            return
        self._options.rpg_min_keep = n
        _println(
            f"info string RPGMinKeep set to {self._options.rpg_min_keep}"
            + self._path_note(("rpg",), "when SearchParallel=gumbel installs the root-parallel pool")
        )
        self._reinstall_rpg_if_active(reason="RPGMinKeep")

    def _set_rpg_open_budget_frac(self, value: str) -> None:
        try:
            frac = float(value.strip())
        except ValueError:
            frac = math.nan
        if not (0.0 < frac <= 1.0):
            _println(
                f"info string RPGOpenBudgetFrac: {value.strip()!r} is not a number in "
                f"(0, 1]; keeping {self._options.rpg_open_budget_frac}"
            )
            return
        if frac == self._options.rpg_open_budget_frac:
            self._unchanged("RPGOpenBudgetFrac", frac)
            return
        if self._rebuild_refused_after_fault("RPGOpenBudgetFrac"):
            return
        self._options.rpg_open_budget_frac = frac
        _println(
            f"info string RPGOpenBudgetFrac set to {frac}"
            + self._path_note(("rpg",), "when SearchParallel=gumbel installs the root-parallel pool")
        )
        self._reinstall_rpg_if_active(reason="RPGOpenBudgetFrac")

    def _sync_cpuct_to_worker(self) -> None:
        """Push CPuct* options into SearchWorker GumbelConfig + live tree."""
        cfg = self._worker._cfg
        cfg.c_puct = float(self._options.cpuct)
        cfg.cpuct_factor = float(self._options.cpuct_factor)
        cfg.cpuct_base = float(self._options.cpuct_base)
        tree = getattr(self._worker, "_tree", None)
        if tree is not None:
            tree.set_cpuct_scaling(cfg.cpuct_factor, cfg.cpuct_base)
        # Rebuild every helper that CACHES the family at construction time.
        # One branch per realized path, in `realized_search_path()` order, so a
        # path cannot be reported [LIVE] with nothing here to make it so. The
        # single-thread PucvChunker used to fall off the end of this chain --
        # `set_use_pucv(True)` early-returns when pucv is already on -- so four
        # options `searchconfig` certifies as [LIVE] could not be moved by a
        # `setoption`.
        if self._options.search_parallel == "gumbel":
            self._reinstall_rpg_if_active(reason="CPuct")
        elif self._options.use_multi_gpu_pucv:
            self._install_multi_gpu_pucv_pool()
        else:
            self._worker.rebuild_puct_helpers()

    def _reinstall_configured_search_path(
        self, *, after_leaving_gumbel: bool = False,
    ) -> None:
        """Reinstall the search path that ``search_parallel`` / multi-GPU /
        UseVL currently advertise.

        Used after evaluator rebuilds (MaxBatch, EvalCacheEntries) and after
        VLGather reshape so Gumbel mode is not silently dropped when
        ``set_evaluator`` clears ``_rpg_pool``. Also used when leaving Gumbel
        so PUCV comes back when multi-GPU PUCV is off.
        """
        if self._options.search_parallel == "gumbel":
            if not self._try_install_root_parallel_gumbel():
                # Install failed (e.g. factories went away) — fall through to
                # whatever non-Gumbel path is still configured.
                self._reinstall_configured_search_path(after_leaving_gumbel=True)
            return
        if self._options.use_multi_gpu_pucv:
            if after_leaving_gumbel:
                # Full enable (may shrink primary to device 0) when returning
                # from Gumbel to the multi-GPU PUCV pool.
                self._set_use_multi_gpu_pucv("true")
            else:
                # MaxBatch/VLGather already rebuilt the primary; reinstall pool only.
                self._install_multi_gpu_pucv_pool()
            return
        if after_leaving_gumbel:
            # Rebuild single-thread PUCV from the options that
            # install_root_parallel_gumbel tore down (the _use_pucv flag
            # survives install; only the live chunker was cleared).
            self._worker.restore_classic_search_path()
            if self._options.use_vl:
                # Toggle so gather is applied even if _use_pucv was already True
                # (set_use_pucv early-returns when the chunker is non-None).
                self._worker.set_use_pucv(False)
                self._worker.set_use_pucv(True, gather=self._options.vl_gather)

    def _set_vl_gather(self, value: str) -> None:
        n = self._parse_clamped_int(value, "VLGather")
        if n is None:
            return
        if n == self._options.vl_gather:
            self._unchanged("VLGather", n)
            return
        if self._rebuild_refused_after_fault("VLGather"):
            return
        self._options.vl_gather = n
        if self._options.search_parallel == "gumbel":
            self._reinstall_configured_search_path()
        else:
            if self._options.use_vl:
                self._worker.set_use_pucv(True, gather=n)
            if self._options.use_multi_gpu_pucv:
                # gather is a pool-construction param; reinstall without primary rebuild.
                self._install_multi_gpu_pucv_pool()
        # VLGather reshapes the pucv / multi-GPU / RPG per-worker batch --
        # re-warm the path.
        self._warmup_dirty = True
        _println(
            f"info string VLGather set to {n}"
            + self._path_note(
                ("pucv", "pucv_pool", "rpg"),
                "by UseVL / UseMultiGpuPUCV / SearchParallel=gumbel",
            )
        )

    def _set_vl_stop_at_pending(self, value: str) -> None:
        enabled = self._parse_check(value, "VLStopAtPending", self._options.vl_stop_at_pending)
        if enabled is None:
            return
        shown = "true" if enabled else "false"
        if enabled == self._options.vl_stop_at_pending:
            self._unchanged("VLStopAtPending", shown)
            return
        if self._rebuild_refused_after_fault("VLStopAtPending"):
            return
        self._options.vl_stop_at_pending = enabled
        self._worker.set_pucv_stop_at_pending(enabled)
        # A new chunker with other batch shapes: re-warm it at the next isready.
        self._warmup_dirty = True
        _println(
            f"info string VLStopAtPending set to {shown}"
            + self._path_note(("pucv",), "by UseVL on one device")
        )

    def _set_multi_pv(self, value: str) -> None:
        n = self._parse_clamped_int(value, "MultiPV")
        if n is None:
            return
        self._options.multi_pv = n
        self._worker.set_multi_pv(n)

    def _set_show_wdl(self, value: str) -> None:
        enabled = self._parse_check(value, "UCI_ShowWDL", self._options.show_wdl)
        if enabled is None:
            return
        self._options.show_wdl = enabled
        self._worker.set_show_wdl(self._options.show_wdl)

    def _set_move_overhead_ms(self, value: str) -> None:
        n = self._parse_clamped_int(value, "MoveOverheadMs")
        if n is None:
            return
        self._options.move_overhead_ms = n

    def _set_gumbel_leaf_cache(self, value: str) -> None:
        n = self._parse_clamped_int(value, "GumbelLeafCache")
        if n is None:
            return
        self._options.gumbel_leaf_cache = n
        self._worker.set_gumbel_leaf_cache_entries(n)
        if n > 0 and not self._worker.leaf_cache_identifiable():
            _println(
                "info string GumbelLeafCache: the current evaluator's network cannot be identified "
                "(multi-GPU, failover or AOT evaluator); searching without the cache"
            )

    def _set_clock_batch_margin_sigmas(self, value: str) -> None:
        try:
            s = float(value.strip())
        except ValueError:
            s = math.nan
        if not math.isfinite(s):
            _println(
                f"info string ClockBatchMarginSigmas: {value.strip()!r} is not a number; "
                f"keeping {self._options.clock_batch_margin_sigmas}"
            )
            return
        if s < 0.0:
            _println(f"info string ClockBatchMarginSigmas {s} is below 0; using 0.0")
        s = max(0.0, s)
        self._options.clock_batch_margin_sigmas = s
        self._worker.set_batch_margin_sigmas(s)

    def _set_syzygy_50_move_rule(self, value: str) -> None:
        enabled = self._parse_check(
            value, "Syzygy50MoveRule", self._options.syzygy_50_move_rule,
        )
        if enabled is None:
            return
        self._options.syzygy_50_move_rule = enabled
  # Re-install probe so the new semantics take effect for the
  # next search. Cheap — just wraps the same path with different
  # cursed/blessed handling. The probe carries the rule to BOTH tablebase
  # paths: the leaf probes and the root DTZ shortcut (`cursed_as_draw`).
        if self._options.syzygy_path:
            self._install_tablebase(self._options.syzygy_path)
        _println(
            f"info string Syzygy50MoveRule set to {'true' if enabled else 'false'}"
            + ("" if self._options.syzygy_path else "; takes effect once SyzygyPath is set")
        )

    def _set_log_file(self, value: str) -> None:
        path = value.strip()
        self._options.log_file = path
        _attach_log_file(path)

    def _set_max_batch(self, value: str) -> None:
        mb = self._parse_clamped_int(value, "MaxBatch")
        if mb is None:
            return
        if self._rebuild_evaluator is None:
            _println("info string MaxBatch ignored — no evaluator factory wired")
            return
        if mb == self._options.max_batch:
            return
        if self._rebuild_refused_after_fault("MaxBatch"):
            return
  # Rebuild is 5-10s (CUDA graph recapture on first forward).
  # User sees the stall only if they poll isready soon after.
        _println(f"info string MaxBatch rebuilding evaluator at {mb}…")
        new_eval = self._rebuild_or_keep(
            f"MaxBatch {mb}", mb, self._options.eval_cache_entries,
        )
        if new_eval is None:
            return
        self._install_rebuilt_primary(new_eval, max_batch=mb)
        # The rebuilt evaluator's raw forward is warmed, but the SEARCH-path
        # cudagraph is captured separately — re-warm it before the clock.
        self._warmup_dirty = True
        _println(f"info string MaxBatch set to {mb}; evaluator rebuilt + warmed")

    def _set_eval_cache_entries(self, value: str) -> None:
        n = self._parse_clamped_int(value, "EvalCacheEntries")
        if n is None:
            return
        if n == self._options.eval_cache_entries:
            return
        if self._rebuild_refused_after_fault("EvalCacheEntries"):
            return
        if self._rebuild_evaluator is None:
            _println("info string EvalCacheEntries ignored — no evaluator factory wired")
            return
        _println(f"info string EvalCacheEntries rebuilding evaluator at {n}")
        new_eval = self._rebuild_or_keep(
            f"EvalCacheEntries {n}", self._options.max_batch, n,
        )
        if new_eval is None:
            return
        previous = self._options.eval_cache_entries
        self._worker.set_eval_cache_entries(n)
        try:
            self._install_rebuilt_primary(new_eval, eval_cache_entries=n)
        except BaseException:
            self._worker.set_eval_cache_entries(previous)
            raise
        # Same as MaxBatch: evaluator rebuilt cold, so the search-path
        # cudagraph must be re-warmed before the first real ``go``.
        self._warmup_dirty = True
        _println(f"info string EvalCacheEntries set to {n}; evaluator rebuilt + warmed")

    def _install_rebuilt_primary(self, new_eval: BatchEvaluator, **option_updates: int) -> None:
        """Commit ``option_updates`` and make ``new_eval`` the primary, all or nothing.

        Classic path: ``set_evaluator`` builds the PUCV helper before
        it swaps, so a raise leaves the old evaluator live. Multi-GPU path: the
        pool is rebuilt from the new options FIRST and the primary swapped in
        last with the pool kept; if the pool rebuild raises, the old primary is
        still installed and the setoption transaction in `dispatch` reinstalls
        the previous pool. Options are restored here on any raise.
        """
        previous = {k: getattr(self._options, k) for k in option_updates}
        for key, value in option_updates.items():
            setattr(self._options, key, value)
        handed_over = False
        try:
            if self._multi_gpu_path_active():
                self._reinstall_configured_search_path()
                handed_over = True
                self._worker.set_evaluator(new_eval, keep_pools=True)
            else:
                handed_over = True
                self._worker.set_evaluator(new_eval)
        except BaseException:
            for key, value in previous.items():
                setattr(self._options, key, value)
            if not handed_over:
                _close_quietly(new_eval)
            raise

    def _rebuild_or_keep(
        self, what: str, max_batch: int, eval_cache_entries: int,
    ) -> BatchEvaluator | None:
        """A replacement evaluator, or ``None`` with the current one kept.

        Every caller builds BEFORE it changes an option or calls
        ``set_evaluator``, so on failure the worker still holds the previous,
        working evaluator and every setting still describes it. A raise here
        used to escape the handler: the process died (``MaxBatch`` OOM) or, once
        dispatch is guarded, the options would claim a batch size nothing was
        built for. Say so instead and keep playing on the last good setup.
        """
        rebuild = self._rebuild_evaluator
        assert rebuild is not None
        try:
            # Off the main thread like every other torch call here (see
            # `_on_short_lived_thread`): the factory's warm forward would give
            # the main thread a torch worker-thread team for the process's life.
            return _on_short_lived_thread(lambda: rebuild(max_batch, eval_cache_entries))
        except NameError:
            # A code defect, never a device or memory failure: keeping the last
            # good setup here would hide it as an ordinary refused rebuild.
            raise
        except Exception as exc:
            _log.error("evaluator rebuild for %s failed (%s)", what, type(exc).__name__,
                       exc_info=True)
            reason = _one_line(exc)
        # Outside the except block, so the traceback (and the half-built
        # evaluator's buffers it references) is already released.
        gc.collect()
        _println(
            f"info string {what}: evaluator rebuild failed ({reason}); "
            "keeping the previous evaluator and settings"
        )
        return None

    def _set_syzygy_path(self, value: str | None) -> None:
        v = (value or "").strip()
  # Conventional UCI sentinel for "unset".
        if v.lower() in ("", "<empty>"):
            v = ""
        # Any newer SyzygyPath setoption supersedes an earlier refusal: its
        # repeat before `readyok` must not report a change that was since
        # applied (#1838 review).
        self._tb_path_change_refused = None
        # Only a change that takes the C write lock (a new set, or freeing
        # this engine's) can wait on a probe; the same path again keeps the
        # loaded set (`tb_root.load`'s fast path) and returns at once.
        takes_lock = (self._tb_generation is not None) if not v else tb_root.changes_tables(v)
        if not takes_lock:
            self._options.syzygy_path = v
            self._install_tablebase(v)
            return
        previous = self._tb_gate.done
        held = self._await_tb_probe_for_path_change(v)
        if held is None:
            return  # refused, said so; the previous tables stay in use
        try:
            self._options.syzygy_path = v
            self._install_tablebase(v)
        finally:
            self._tb_gate.withdraw(held, previous)

    def _await_tb_probe_for_path_change(self, path: str) -> threading.Event | None:
        """Make the C table set quiet for a `SyzygyPath` change, within one
        budget of `_SYZYGY_PATH_PROBE_WAIT_S` (#1781).

        Loading or freeing the set takes its write lock, which waits for every
        reader still inside C: a root probe the busy / watchdog answer or the
        search's shortcut gave up on (its helper runs on), and the give-up
        screen's WDL look-ups (`tb_screen`, #1795; its own helper, which
        outlives the search). On the command thread that wait had no bound.

        First the engine's probe gate is reserved, so no new root probe can
        start; then the worker's screens are cancelled and waited for
        (`quiesce_tb_screens`), so none is mid look-up. Returns the
        reservation (the caller withdraws it once the change is done), or None
        -- the change REFUSED with an ``info string error`` line, also repeated
        before the next ``readyok``, the previous tables and value kept --
        when a look-up outlived the budget, or a `quit` arrived meanwhile
        (it is not kept waiting). Refused rather than applied later: a look-up
        running that long is stuck in C, and applying the change at any later
        point would block on the same lock; the GUI can send the option again."""
        t0 = time.monotonic()
        deadline = t0 + _SYZYGY_PATH_PROBE_WAIT_S
        announced = False

        def announce() -> None:
            nonlocal announced
            if not announced:
                announced = True
                _println(
                    f"info string SyzygyPath: waiting up to "
                    f"{round(_SYZYGY_PATH_PROBE_WAIT_S * 1000)} ms for an in-flight tablebase "
                    "look-up (a root probe or the give-up screen) to return before changing "
                    "the tables"
                )

        def quit_pending() -> bool:
            probe = self.quit_waiting
            if probe is None:
                return False
            try:
                return bool(probe())
            except Exception:
                return False

        held = self._tb_gate.reserve()
        while held is None:
            announce()
            if quit_pending():
                return self._refuse_path_change(path, t0, "quit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._refuse_path_change(path, t0, "a root tablebase probe")
            done = self._tb_gate.done
            if done is not None:
                done.wait(min(remaining, _SYZYGY_PATH_WAIT_SLICE_S))
            held = self._tb_gate.reserve()
        previous = self._tb_gate.done
        quiesce = getattr(self._worker, "quiesce_tb_screens", None)
        if not callable(quiesce) or quiesce(0.0) is not False:
            return held
        announce()
        while True:
            if quit_pending():
                self._tb_gate.withdraw(held, previous)
                return self._refuse_path_change(path, t0, "quit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._tb_gate.withdraw(held, previous)
                return self._refuse_path_change(path, t0, "a tablebase screen look-up")
            if quiesce(min(remaining, _SYZYGY_PATH_WAIT_SLICE_S)) is not False:
                return held

    def _refuse_path_change(self, path: str, t0: float, what: str) -> None:
        """Refuse a `SyzygyPath` change (`_await_tb_probe_for_path_change`):
        one ``info string error`` line now, repeated before the next
        ``readyok``. Returns None, the refusal."""
        waited_ms = int((time.monotonic() - t0) * 1000)
        previous = self._options.syzygy_path
        if what == "quit":
            why = f"a quit arrived while it waited {waited_ms} ms for a tablebase look-up"
        else:
            why = (f"{what} has not returned after {waited_ms} ms, and changing the tables "
                   "would block this engine behind it")
        self._tb_path_change_refused = (
            f"info string error: SyzygyPath {path!r} NOT applied: {why}; still using "
            f"{previous or '<empty>'!r} -- send the setoption again"
        )
        _println(self._tb_path_change_refused)
        return None

    # Options whose handler writes only a reporting field read at the next info
    # emission; safe to apply while an orphan is still inside the worker. They
    # still pass through the setoption transaction (snapshot, restore on
    # failure), which is safe beside a live orphan only because these handlers
    # cannot raise and never change the search path. A handler that can raise
    # or rebuild anything must NOT be added here.
    _REPORTING_ONLY_OPTIONS: ClassVar[frozenset[str]] = frozenset({"multipv", "uci_showwdl"})

    _SETOPTION_HANDLERS: ClassVar[dict[str, Callable[[Engine, str], None]]] = {
        "hash": _set_hash,
        "ponder": _set_ponder,
        "threads": _set_threads,
        "searchwalkers": _set_search_walkers,
        "leafgather": _set_leaf_gather,
        "usevl": _set_use_vl,
        "usemultigpupucv": _set_use_multi_gpu_pucv,
        "pucvpendingmode": _set_pucv_pending_mode,
        "searchparallel": _set_search_parallel,
        "rpgopenvpa": _set_rpg_open_vpa,
        "rpgminvpa": _set_rpg_min_vpa,
        "rpgminkeep": _set_rpg_min_keep,
        "rpgopenbudgetfrac": _set_rpg_open_budget_frac,
        "vlgather": _set_vl_gather,
        "vlstopatpending": _set_vl_stop_at_pending,
        "multipv": _set_multi_pv,
        "uci_showwdl": _set_show_wdl,
        "moveoverheadms": _set_move_overhead_ms,
        "clockbatchmarginsigmas": _set_clock_batch_margin_sigmas,
        "syzygy50moverule": _set_syzygy_50_move_rule,
        "logfile": _set_log_file,
        "maxbatch": _set_max_batch,
        "evalcacheentries": _set_eval_cache_entries,
        "gumbelleafcache": _set_gumbel_leaf_cache,
    }

    def _clear_tablebases(self) -> None:
        """Tablebases off everywhere: leaf probe, root shortcut, and the C
        table set if this engine loaded the current one (another engine in
        the process may own a later one; ``tb_root.unload`` checks)."""
        self._worker.set_tb_probe(None)
        self._worker.set_tb_root(None)
        generation = self._tb_generation
        if generation is not None:
            tb_root.unload(generation, owner=self)
        self._tb_generation = None

    def _install_tablebase(self, path: str) -> None:
        """Load ``path`` into BOTH tablebase consumers, or into neither.

        * Root DTZ shortcut: the C prober (vendored Fathom, ``uci/tb_root.py``),
          a process-wide table set this (re)initialises. Loaded first: a path
          it refuses (a component that is not a readable directory, or no table
          at all) turns tablebases OFF with an ``info string error`` line,
          rather than playing on with the root shortcut silently missing.
        * Leaf and root-eval WDL overrides: ``tb_leaf.CLeafProbe``, the same
          C table set (python-chess's ``SyzygyProbe`` interface; selfplay keeps
          the python-chess implementation). No python-chess table is opened.

        Re-running it for the same path (``Syzygy50MoveRule``) keeps the open
        C tables and rebuilds both consumers with the new rule.
        """
        self._tb_refusal = None
        if not path:
            self._clear_tablebases()
            _println("info string SyzygyPath cleared; tablebase probing disabled")
            return
        try:
            tables = tb_root.load(path, owner=self)
        except tb_root.RootTablebaseError as exc:
            self._clear_tablebases()
            # Printed here AND before every `readyok` while this path stays
            # configured, so a GUI's first `isready` after `setoption` shows it
            # twice. Deliberate: some GUIs log only the isready exchange. Never
            # a third time per isready (tests/test_uci_tb_root_c.py pins 2).
            # The limit keeps every named stray file (tb_root.validate_loaded).
            self._tb_refusal = (
                f"info string error: SyzygyPath {path!r} REFUSED by the C tablebase prober "
                f"({_one_line(exc, limit=_TB_REFUSAL_LIMIT)}); tablebase probing disabled"
            )
            _println(self._tb_refusal)
            return
        rule50 = self._options.syzygy_50_move_rule
        probe = tb_leaf.CLeafProbe(tables, cursed_as_draw=rule50)
        self._worker.set_tb_probe(probe)
        self._worker.set_tb_root(tb_root.RootTablebase(tables, rule50=rule50), notice=_println)
        self._tb_generation = tables.generation
        _println(
            f"info string SyzygyPath loaded from {path!r}: "
            f"{probe.n_wdl} WDL + {probe.n_dtz} DTZ tables, "
            f"up to {probe.max_pieces}-piece positions; leaf prober: {probe.prober}"
        )
        _println(f"info string Syzygy root prober: {tables.describe()}")
        if tables.n_dtz < tables.n_wdl:
            _println(
                f"info string warning: {tables.n_wdl - tables.n_dtz} of {tables.n_wdl} WDL tables "
                "have no DTZ table in SyzygyPath; the root DTZ shortcut cannot answer those "
                "materials and they are searched instead (give every directory, e.g. both "
                "halves of a split 6-man set)"
            )
        self._leaf_tb_noted = None
        self._note_leaf_tb_inactive()

    def _note_leaf_tb_inactive(self) -> None:
        """Say once per mode that the active search path ignores SyzygyPath at leaves."""
        mode = self._worker.leaf_tb_inactive_mode()
        if mode is not None and mode != self._leaf_tb_noted:
            _println(
                f"info string note: leaf tablebase probing is inactive on search path {mode}; "
                "SyzygyPath reaches only the root move shortcut and root eval on this path"
            )
        self._leaf_tb_noted = mode

    def _note_repetition_rule(self) -> None:
        """Say once per path that its descent does not run the
        `in_tree_twofold` that the options name: `UseVL` or a pool switched on
        after the start leaves the option where it was."""
        path = self._worker.realized_search_path()
        if path != self._rule_noted:
            self._rule_noted = path
            if path != "gumbel":
                self.announce_inert_startup_options(("repetition_draw",), when="")

    def announce_inert_startup_options(self, fields: tuple[str, ...], *, when: str = " at startup") -> None:
        """Startup twin of the `setoption` NO EFFECT / part-of-the-search
        notices, for ``fields`` whose startup value is off the default of the
        realized path: a startup flag the realized search path cannot read, or reads
        in only part of the search, is reported, not silently run."""
        path = self._worker.realized_search_path()
        values = self._worker.realized_search_values()
        if "repetition_draw" in fields:
            self._rule_noted = path
        for opt in SEARCH_OPTIONS:
            value = self._options.search_value(opt.field)
            default = (default_repetition_draw(classic=path == "gumbel")
                       if opt.field == "repetition_draw" else opt.default)
            if opt.field not in fields or value == default:
                continue
            why = inert_reason(opt, path, values)
            scope = scope_note(opt, path)
            if why is not None:
                _println(
                    f"info string {opt.name} is {value}{when} — NO EFFECT on the "
                    f"live search: {why}. Use `searchconfig` to see every realized value."
                )
            elif scope is not None:
                _println(
                    f"info string {opt.name} is {value}{when} — reaches only part "
                    f"of the live search: {scope}. Use `searchconfig` to see every "
                    "realized value."
                )

  # -- search thread body ---------------------------------------------------

    def warmup_search(self) -> None:
        """Keep public warmup custody separate from the background go thread."""
        with self._state_lock:
            if self._quit_requested or self._closed:
                return
            if not self._warmup_done.is_set():
                raise SearchNotQuiescent("warmup already owns the worker")
            if not self._search_free_locked():
                raise SearchNotQuiescent("a search owns the worker; warmup deferred")
            self._warmup_done.clear()
        try:
            self._warmup_search_owned()
            hook = self.after_warmup
            if hook is not None:
                try:
                    hook()
                except Exception:
                    _log.exception("after-warmup hook failed")
        finally:
            self._warmup_done.set()

    def _warmup_search_owned(self) -> None:
        """Run one tiny real search on the start position at startup so the first
        actual ``go`` doesn't pay torch.compile + cudagraph capture mid-move.

        The forward warmup (``_warmup_evaluator``) only exercises the raw
        evaluator at batches {1, 128}; the gumbel *search* path submits evals
        through a different entry, so its cudagraph is captured on the first real
        search (~3-4s). At a short first-move budget that overruns the clock — a
        move-1 time forfeit (a real TCEC game's long base time would otherwise
        hide it). This runs through the same worker + dispatcher a real ``go``
        uses, so the search-path graphs are captured on the dispatcher's
        persistent submitter thread and every later move just replays them.
        One full chunk (the configured ``chunk_sims``) covers the real batch
        shapes. STRICT on every path: a failure raises. A best-effort warmup
        used to answer ``readyok`` over a broken search, and every move after
        that was the unsearched root-policy fallback.

        Multi-GPU PUCV caveat: that pool fans a single ``run`` budget across
        every GPU worker through one shared semaphore (each greedily grabs up
        to ``gather`` tokens). A lone ``max(256, chunk)`` chunk can drain
        before the later workers grab anything, so they never capture their
        own search-path cudagraph and the first real ``go`` pays cold capture
        on those devices. When the pool is active, size the warmup to the same
        per-device budget the real search uses (``search.py:_chunk_budget``:
        ``max(chunk, gather)`` per device) so every worker gets a full batch.

        Root-parallel Gumbel: work units are *candidates*, not sim tokens, so
        raising max_nodes cannot create more first-phase jobs than
        ``min(topk, n_legal)`` (20 on the start position). Production configs
        (topk≥16, ≤8 devices) fill every group on startpos; when groups outrun
        first-phase candidates some stay cold (factory-level
        ``_warmup_pucv_evaluator`` still covers raw eval shapes). We still size
        the budget so each active group can complete a full expand + gather
        batch during the first phase."""
        chunk = int(getattr(self._worker, "_chunk_sims", 512))
        max_nodes = max(256, chunk)
        pucv_pool = getattr(self._worker, "_pucv_pool", None)
        if pucv_pool is not None:
            n_devices = getattr(pucv_pool, "n_devices", None)
            gather = getattr(pucv_pool, "gather", None)
            if n_devices and gather:
                per_device = max(chunk, int(gather))
                max_nodes = max(max_nodes, per_device * int(n_devices))
        rpg_pool = getattr(self._worker, "_rpg_pool", None)
        if rpg_pool is not None:
            n_groups = int(getattr(rpg_pool, "n_groups", 0) or 0)
            rpg_cfg = getattr(rpg_pool, "_cfg", None)
            gather = int(getattr(rpg_cfg, "gather", 0) or 0)
            if n_groups > 0 and gather > 0:
                # Enough sims that first-phase vpa can cover expand + one
                # 2×gather batch for every candidate that gets a group.
                per_group = max(chunk, 1 + 2 * gather)
                max_nodes = max(max_nodes, per_group * n_groups)
        try:
            self._worker.run(
                startpos(),
                stop_event=threading.Event(),
                deadline=Deadline(deadline_ms=None),
                max_nodes=max_nodes,
                optimum_ms=None,
                abort_factor=self._options.abort_factor,
            )
            self._calibrate_chunk_model()
        finally:
            self._worker.reset_tree()

    def _calibrate_chunk_model(self) -> None:
        """Let the worker time a few small chunks after the warmup (see
        `SearchWorker.calibrate_chunk_model`); a worker without it is skipped."""
        calibrate = getattr(self._worker, "calibrate_chunk_model", None)
        if callable(calibrate):
            calibrate(abort_factor=self._options.abort_factor)

    def _run_search(
        self, limits: SearchLimits, gen: int,
        go_received_at: float | None = None,
        *, root: Position,
        cancel_event: threading.Event | None = None,
        ponder_release: threading.Event | None = None,
        ponderhit_root: Position | None = None,
    ) -> None:
        """One go's search, on its own thread. ``root``: the position the
        first phase searches (for a ponder go with a predicted reply, the
        position BEFORE it); ``ponderhit_root``: the GUI's position, which the
        phase after a ponderhit searches (None: the reply is pushed onto a
        copy of ``root``). Both are this thread's own copies."""
  # THIS go's events, handed over at thread creation. Every later `go` replaces
  # `self._cancel_event` / `self._ponder_release`; a search parked after `stop`
  # that returned later and then waited on the NEW, never-set event would stay
  # an orphan for good -- every later move a busy-worker fallback.
        cancel = cancel_event if cancel_event is not None else self._cancel_event
        release = ponder_release if ponder_release is not None else self._ponder_release
        faults_before = self._bestmove_fallback_used
        # The predicted reply this ponder search stopped one ply short of; read
        # now, before ponderhit's handoff clears it.
        popped_at_start = self._popped_ponder_move if limits.ponder else None
  # Ponder search: no deadline yet; runs until ponderhit or stop.
  # A ponder phase one ply short of the GUI's position (a predicted reply was
  # popped) searches the position BEFORE that reply, whose moves are the
  # opponent's. The go's searchmoves name OUR replies (moves of the GUI's
  # position) and filter nothing there: handed them, the phase matched no
  # root move, returned at once with nothing searched, and the whole ponder
  # was wasted. It searches unrestricted; the searchmoves restrict the
  # answer -- the phase after ponderhit, and the ponder tiers on the reply's
  # subtree. A ponder with no predicted reply searches the GUI's position
  # itself, under its searchmoves.
        phase_limits = (replace(limits, searchmoves=())
                        if limits.ponder and popped_at_start is not None and limits.searchmoves
                        else limits)
        if self._counts_for_streak():
            # Every live go starts with neither pending flag: a ponder search
            # parked between setting one and resolving it must not leave it for
            # this go to consume (a reset after a fallback, or the reverse).
            self._ponder_searched_pending = False
            self._ponder_fallback_pending = False
        result = self._run_one_phase(
            phase_limits, is_ponder=limits.ponder, root=root, clock_started_at=go_received_at,
            gen=gen,
        )
  # The worker can return before the GUI does. A mated root, a tablebase
  # hit, a declined draw, a full hash, or a search exception is not a
  # ponder release: this phase is still the position *before* the predicted
  # reply, and its bestmove belongs to the opponent. UCI stays in ponder
  # until ``stop`` or ``ponderhit``. Those commands set ``_ponder_release``.
  # ``_stop_event`` does not: a pool fault sets it and then raises, and
  # treating that as a release publishes the pre-reply fallback.
        if limits.ponder and not release.is_set():
            release.wait()
        ponderhit = self._ponderhit_event.is_set() and self._pending_real_limits is not None
        if self._ponder_searched_pending and self._counts_for_streak():
            self._ponder_searched_pending = False
            if not ponderhit:  # stop: the ponder phase's searched result IS the published move
                self._note_searched_phase()
        if self._ponder_fallback_pending and self._counts_for_streak():
            # Gated like the streak: a parked ponder search must neither print
            # this warning nor consume the flag the live search owns.
            self._ponder_fallback_pending = False
            if not ponderhit:  # stop: the ponder fallback IS the published move
                self._note_fallback_phase()
                _println(
                    "info string WARNING search failed on "
                    f"{self._consecutive_search_failures} consecutive move(s); this move "
                    "is UNSEARCHED (fallback)"
                )
        if ponderhit and self._pending_real_limits is not None:
  # Ponderhit: opponent played our predicted move. Advance root by
  # one ply (the popped move) so the real phase searches at the
  # actual current position, reusing sims the ponder accumulated
  # below that child.
            # Ponderhit stops the first phase; GUI cancellation survives the
            # phase switch through a separate event which is never cleared.
            self._stop_event = self._cancel_event
            started_at = self._ponderhit_at
            if started_at is None:
                started_at = time.monotonic()
            real_limits = self._pending_real_limits
            self._pending_real_limits = None
            self._ponderhit_event.clear()
            popped = self._popped_ponder_move
            self._popped_ponder_move = None
            real_root = ponderhit_root
            if real_root is None:
                real_root = root.copy()
                if popped is not None:
                    real_root.push(popped)
            transition_deadline = Deadline(real_limits.deadline_ms, now=started_at)
            # No time left to search after the hit (an exhausted clock, or the
            # ponder chunk in flight outlasted it): the ponder tree's answer at
            # the hit position, which `_run_one_phase` would otherwise replace
            # with the cached prior of the PRE-hit board, i.e. first legal.
            # Read BEFORE `advance_root`: the tree is still rooted at the
            # ponder board, which `child_bestmove` requires.
            quick = (
                self._ponderhit_tree_answer(root, popped, tuple(real_limits.searchmoves))
                if popped is not None and not self._cancel_event.is_set()
                and (real_limits.clock_exhausted or transition_deadline.expired())
                else None
            )
            # (`gen` check: a parked search that wakes into the NEXT go's
            # ponderhit must not overwrite that go's snapshot.)
            if popped is not None and quick is None and gen == self._search_gen:
                # Seed the watchdog's answer while the tree is still the
                # finished ponder tree (nothing runs on it until `advance_root`
                # below): should the real phase stall past its deadline, the
                # watchdog answers this searched move instead of an unsearched
                # one, without ever reading the tree itself.
                self._seed_ponder_answer(root, popped, real_root, tuple(real_limits.searchmoves))
            if (popped is not None and not self._cancel_event.is_set()
                    and not transition_deadline.expired()):
                if not self._worker.advance_root(root, [popped]):
  # The popped child exists (ponder-at-M root-expanded it), but
  # `advance_root` refuses one that is unexpanded or carries an
  # unsupported proof -- e.g. a reply repeating a game position,
  # a never-expanded twofold DRAW. Reset rather than search it.
                    self._worker.reset_tree()
                self._applied_moves = (*self._applied_moves, popped)
            if quick is not None:
                result = quick
                # The ponder tree's searched move answers the move with no
                # phase run, so nothing else resets the streaks (Codex P2).
                self._note_searched_phase()
            else:
                result = self._run_one_phase(
                    real_limits, is_ponder=False, root=real_root, started_at=started_at,
                    gen=gen,
                )
            limits = real_limits
        elif limits.ponder and popped_at_start is not None and gen == self._search_gen:
            # (A superseded search -- parked, or a newer go owns the worker --
            # must not read the worker's tree; its answer is dropped anyway.)
            # `stop` during ponder (a ponder miss): the search ran on the board
            # BEFORE the predicted reply, so its move is the opponent's. UCI
            # still owes a bestmove for the GUI's position (that board plus the
            # predicted reply) -- a GUI may check it is legal before discarding it.
            result = self._ponder_miss_result(
                result, root, popped_at_start, tuple(limits.searchmoves),
            )
        # A completed infinite search is still owned by the GUI until stop.
        # Pool failures can set _stop_event without cancelling that ownership.
        # After ponderhit, use the real phase's limits so finite searches emit.
        if not limits.ponder and limits.is_open_ended():
            cancel.wait()
        # `debug on` (#1787): taken by every search that ends here (a
        # superseded one's is dropped with its answer), printed just before
        # the bestmove it explains.
        chunk_line = self._take_chunk_debug_line(gen) if uci_debug_enabled() else None
        # What the PUCV batches of this search did (`VLStopAtPending` or debug).
        # Withheld from an answer the search did not finish: a match harness
        # keeps the last info string, which must then be the fault's own.
        take_counts = getattr(self._worker, "take_pucv_counts_line", None)
        counts_line = take_counts() if callable(take_counts) else None
        if (self._bestmove_fallback_used != faults_before
                or getattr(result, "search_incomplete", None) is not None):
            counts_line = None
  # Gate the emit: if a newer `go` has started, our result is stale
  # and the new search owns bestmove. Silently drop.
        if not self._claim_answer(gen):
            # A newer go, quit, `stop`'s parked answer or the watchdog owns it.
            # The chunk line still matters (the watchdog's gos are the tail
            # #1787 measures): stderr, marked late, never after the bestmove
            # on stdout (review C on #1801, as #1792's shortcut line).
            # The marker goes up front: the helper truncates long lines.
            if chunk_line is not None:
                _stderr_line_bounded(chunk_line.replace(
                    "chunks ",
                    f"chunks late=1 gen={gen} mono_ms={time.monotonic() * 1000.0:.3f} ", 1,
                ))
            return
        self._watchdog.disarm(gen)
        with _answer_owner():
            if chunk_line is not None:
                _println(chunk_line)
            if isinstance(counts_line, str):
                _println(counts_line)
            self._emit_bestmove(result, gen=gen)

    def _take_chunk_debug_line(self, gen: int) -> str | None:
        """The worker's chunk line for search ``gen``, with the time its `stop`
        arrived if it had one (`SearchWorker.take_chunk_debug_line`)."""
        take = getattr(self._worker, "take_chunk_debug_line", None)
        if not callable(take):
            return None
        line = take(stop_at=self._stop_seen.pop(gen, None))
        return line if isinstance(line, str) else None

  # -- unhealthy engine: streak, boundary rebuild, strict re-check ------------
  #
  # A search phase that cannot produce a searched move plays the fallback (never
  # lose on time) and extends the streak. Nothing is rebuilt mid-game: a rebuild
  # beside a live search would double VRAM exactly when the fault may have been an
  # OOM, and its safety rests on GPU behaviour no CPU test can check. After
  # `_UNHEALTHY_FALLBACK_STREAK` fallbacks in a row the engine is marked unhealthy
  # (one WARNING); at the next game boundary -- worker free, no clock running --
  # it rebuilds the evaluator synchronously and reruns the strict startup check,
  # exiting 1 only if that check fails.

    def _mark_unhealthy(self, reason: str) -> None:
        with self._state_lock:
            first = self._unhealthy is None
            if first:
                self._unhealthy = reason
        if first:
            _println(
                f"info string WARNING engine unhealthy: {reason}; every go is still "
                "answered; at the next game boundary the evaluator is rebuilt and the "
                "strict startup check rerun, and the engine exits if it fails"
            )

    def _game_boundary_checks(self) -> bool:
        """Between games, worker free. Unhealthy: rebuild, then strict re-check.

        Returns False when the re-check failed and the engine is exiting.
        """
        if self._unhealthy is None:
            return True
        reason = self._unhealthy
        _println(
            f"info string engine unhealthy ({reason}): rebuilding the evaluator and "
            "rerunning the strict startup check before the next game"
        )
        named_before = self._paths_named_by(replace(self._options))
        try:
            self._rebuild_for_health_check()
        except Exception as exc:
            # One outcome, reported once: the strict re-check below still decides.
            _log.error("health rebuild raised", exc_info=True)
            _println(f"info string health rebuild raised ({_one_line(exc)}); "
                     "the strict re-check decides")
        try:
            realized = self._worker.realized_search_path()
        except Exception:
            realized = None
        degraded = None
        if isinstance(realized, str) and realized not in named_before:
            degraded = (f"realized path={realized} but the options named "
                        f"{'/'.join(named_before)} before the rebuild")
        return self._recheck_health(degraded=degraded)

    def _rebuild_for_health_check(self) -> None:
        """Build a fresh evaluator for the configured path and install it.

        Build-then-swap: a failed build or install keeps the current evaluator,
        and the strict re-check that follows decides. The path invariant runs
        afterwards exactly as after a setoption.
        """
        if self._rebuild_evaluator is None:
            _println("info string health rebuild skipped: no evaluator factory wired")
            return
        new_eval = self._rebuild_or_keep(
            "health rebuild", self._options.max_batch, self._options.eval_cache_entries,
        )
        if new_eval is None:
            return
        # Transactional like a setoption: a failed install (which on a multi-GPU
        # path may already have torn the pool down) restores the previous
        # options, worker search state and pool via the same restore.
        snapshot = (replace(self._options), self._worker_search_state())
        try:
            self._install_rebuilt_primary(new_eval)
        except Exception as exc:
            _log.error("installing the health-rebuild evaluator failed", exc_info=True)
            _println(f"info string health rebuild: install failed ({_one_line(exc)})")
            self._restore_after_failed_setoption(snapshot, what="health rebuild")
            return
        self._enforce_path_invariant(after="health rebuild")
        self._warmup_dirty = True
        _println("info string health rebuild: evaluator rebuilt")

    def _note_unsearched_reply(self) -> None:
        # A reply-only or busy-worker fallback is a published unsearched move: it
        # extends the streak, so a `go` that always fails still goes unhealthy.
        self._note_fallback_phase()

    def _recheck_health(self, *, degraded: str | None = None) -> bool:
        """Rerun the strict startup warmup; False = failed, engine is exiting.

        Called only from `_game_boundary_checks` (worker free, between games).
        """
        reason = self._unhealthy
        try:
            # Every compiled batch shape first, on the evaluator kept or just
            # installed: the real search below reaches only the shapes its
            # budget happens to touch, and a broken shape it misses passed this
            # check while every longer `go` raised (real-GPU run 2026-11-18).
            # The eval caches are emptied too: a search answered from cached
            # evals proves nothing about the evaluator.
            if self._verify_evaluator is not None:
                self._verify_evaluator(self._worker)
            self.warmup_search()
        except Exception as exc:
            _log.error("health re-check failed", exc_info=True)
            text = " ".join(f"{type(exc).__name__}: {exc}".split())[:500]
            _println(f"info string engine health check failed ({reason}): {text}; exiting")
            # Bounded: a full stderr must not hold the exit that follows (#1774).
            stderr_line(f"deepfin: engine health check failed: {text}", limit_s=0.25)
            self._exit_code = 1
            with self._state_lock:
                self._quit_requested = True
                self._search_gen += 1
            return False
        self._warmup_dirty = False
        self._unhealthy = None
        self._consecutive_search_failures = 0
        self._consecutive_watchdog_answers = 0
        if degraded is not None:
            _println(
                f"info string WARNING engine health check passed on a DEGRADED path "
                f"({degraded}); unhealthy state cleared"
            )
        else:
            _println("info string engine health check passed; unhealthy state cleared")
        return True

    @property
    def exit_code(self) -> int:
        """Process exit code the UCI loop should use (1 after a failed health re-check)."""
        return self._exit_code

    def _claim_answer(self, gen: int) -> bool:
        """Become the one writer of generation ``gen``'s bestmove, or False.

        The winner prints its bestmove inside `_answer_owner()`: a thread parked
        between its claim and its print is silenced, but the answer it owns
        must still reach the GUI, since nobody else will answer that go."""
        with self._state_lock:
            if self._quit_requested or gen != self._search_gen or self._claimed_gen == gen:
                return False
            self._claimed_gen = gen
            return True

    @staticmethod
    def _watchdog_last_moment_ms() -> float:
        return _WATCHDOG_LAST_MOMENT_MS

    def _arm_watchdog(
        self, gen: int, *, started_at: float, deadline_ms: int | None,
        budget_ms: int | None,
        root: Position, searchmoves: tuple[str, ...],
        thread: threading.Thread | None, stops: tuple[threading.Event, ...],
    ) -> None:
        """Arm for a clocked phase; an unclocked one (infinite, ponder, nodes,
        depth: ``deadline_ms is None``) gets no watchdog. ``root``: the
        phase's `Position` (copied: the watchdog thread's own)."""
        if deadline_ms is None or thread is None:
            return
        deadline_at = started_at + float(deadline_ms) / 1000.0
        last_moment_at = None
        if budget_ms is not None:
            last_moment_at = max(
                deadline_at,
                started_at + (float(budget_ms) - self._watchdog_last_moment_ms()) / 1000.0,
            )
        self._watchdog.arm(_WatchdogEntry(
            gen=gen, check_at=deadline_at, deadline_at=deadline_at,
            last_moment_at=last_moment_at, budget_ms=budget_ms,
            root=root.copy(), searchmoves=searchmoves,
            thread=thread, stops=stops, started_at=started_at,
        ))

    def _watchdog_stall_ms(self, chunk_ms: float | None, *, any_chunk: bool) -> float:
        """How long without a completed chunk counts as a stall."""
        if chunk_ms is None:
            chunk_ms = self._prev_chunk_ms if any_chunk else self._prev_first_chunk_ms
        if chunk_ms is None:
            return _WATCHDOG_STALL_NO_ESTIMATE_MS
        return min(_WATCHDOG_STALL_CEIL_MS,
                   max(_WATCHDOG_STALL_FLOOR_MS, _WATCHDOG_STALL_CHUNKS * chunk_ms))

    def _watchdog_poll(self, entry: _WatchdogEntry) -> float | None:
        """Runs on the watchdog thread at ``entry.check_at``. Answers the go
        now (returns None), or returns when to look again."""
        with self._state_lock:
            if (self._quit_requested or entry.gen != self._search_gen
                    or self._claimed_gen == entry.gen):
                return None  # answered, superseded or quitting: drop the entry
        now = time.monotonic()
        if entry.last_moment_at is not None and now >= entry.last_moment_at:
            self._watchdog_fire(entry, f"no bestmove {self._watchdog_last_moment_ms():.0f} ms "
                                       f"before the {entry.budget_ms} ms budget")
            return None
        last_at, chunk_ms, any_chunk = entry.started_at, None, False
        beat = self._heartbeat
        if beat is not None and beat[0] == entry.gen and beat[1] >= entry.started_at:
            last_at, chunk_ms, any_chunk = beat[1], beat[2], True
        stall_s = self._watchdog_stall_ms(chunk_ms, any_chunk=any_chunk) / 1000.0
        if now >= entry.deadline_at and now - last_at >= stall_s:
            self._watchdog_fire(
                entry, f"no search progress for {int((now - last_at) * 1000)} ms "
                       f"(stall limit {int(stall_s * 1000)} ms) past the deadline",
            )
            return None
        next_at = max(entry.deadline_at, last_at + stall_s)
        if entry.last_moment_at is not None:
            next_at = min(next_at, entry.last_moment_at)
        return next_at

    def _watchdog_fire(self, entry: _WatchdogEntry, reason: str = "stalled") -> None:
        """Answer ``entry``'s go. Never touches the worker's evaluator."""
        if not self._claim_answer(entry.gen):
            return  # already answered (the search won, `stop`, a newer go, quit)
        # The stuck search's later output and streak bookkeeping are dropped;
        # the next command that needs the worker parks it (`_wait_for_search`).
        _SILENCED_THREADS.add(entry.thread)
        for stop in entry.stops:
            stop.set()
        snap = self._pv_snapshot
        if (snap is not None and snap[0] == entry.root.fen()
                and _is_playable_fallback(entry.root, snap[1], entry.searchmoves)
                and not self._tb_screen_refutes(entry.root, snap[1])):
            # A searched move, not a fallback: the ponderhit's seed (still
            # unreplaced by the real phase) is the finished ponder tree's
            # answer, and `last_pv` is the move this go's search would play
            # after its last completed chunk (published after every chunk,
            # `_phase_on_best_move`), at most one chunk stale. A move the
            # give-up screen refuted gives way to the tiers (#1795), which
            # apply the screen.
            move, source = snap[1], ("ponder_tree" if snap is self._ponder_seed else "last_pv")
            self._note_tb_screen(entry.root, source, move)
        else:
            move, source = self._bestmove_fallback(
                entry.root, entry.searchmoves, allow_fresh_eval=False,
            )
        self._watchdog_fires += 1
        searched = source in _WATCHDOG_SEARCHED_SOURCES
        if not searched:
            self._bestmove_fallback_used += 1
            self._note_unsearched_reply()
        self._note_watchdog_answer()
        elapsed_ms = int((time.monotonic() - entry.started_at) * 1000)
        with _answer_owner():
            self._publish_bestmove(entry.gen, move, prelude=(
                f"info string WARNING search stalled: {reason}; {elapsed_ms} ms into a "
                f"clocked move; deadline watchdog answers "
                f"{_WATCHDOG_SEARCHED_SOURCES[source] if searched else 'unsearched'} "
                f"source={source} "
                f"move={move} bestmove_fallback_used={self._bestmove_fallback_used} "
                f"watchdog_answers={self._watchdog_fires}"
            ))

    def _counts_for_streak(self) -> bool:
        """False on a parked search, or one the deadline watchdog answered: its
        result was discarded, so it says nothing about the moves actually played."""
        current = threading.current_thread()
        if current in _SILENCED_THREADS:
            return False
        with self._state_lock:
            return current not in self._orphan_threads

    def _note_watchdog_answer(self) -> None:
        """Count a move the deadline watchdog answered (any source): at
        `_UNHEALTHY_FALLBACK_STREAK` in a row the engine is marked unhealthy,
        as for fallbacks. Runs on the watchdog thread; the answered search's
        thread is silenced, so it neither resets nor extends this streak."""
        self._consecutive_watchdog_answers += 1
        if self._consecutive_watchdog_answers >= _UNHEALTHY_FALLBACK_STREAK:
            self._mark_unhealthy(
                f"{self._consecutive_watchdog_answers} consecutive moves were answered "
                f"by the deadline watchdog"
            )

    def _note_searched_phase(self, *, is_ponder: bool = False) -> None:
        """A phase returned a searched result. It resets both streaks only
        when it answers the move: a ponder phase's result is held as pending
        (`_ponder_searched_pending`) until `_run_search` knows whether it is
        published (stop) or superseded by the real phase (ponderhit)."""
        if not self._counts_for_streak():
            return
        if is_ponder:
            self._ponder_searched_pending = True
            return
        self._consecutive_search_failures = 0
        self._consecutive_watchdog_answers = 0
        self._ponder_fallback_pending = False

    def _note_fallback_phase(self, *, is_ponder: bool = False) -> None:
        """Count a fallback move.

        Every published fallback extends the streak (an unsearched move is an
        unsearched move, whatever produced it). A ponder phase's fallback is held
        as pending until `_run_search` knows whether it is published (stop) or
        superseded (ponderhit). A parked search's result is not counted.
        """
        if not self._counts_for_streak():
            return
        if is_ponder:
            self._ponder_fallback_pending = True
            return
        self._consecutive_search_failures += 1
        if self._consecutive_search_failures >= _UNHEALTHY_FALLBACK_STREAK:
            self._mark_unhealthy(
                f"{self._consecutive_search_failures} consecutive moves were fallbacks"
            )

    def _run_one_phase(
        self, limits: SearchLimits, *, is_ponder: bool, root: Position,
        started_at: float | None = None,
        clock_started_at: float | None = None,
        gen: int | None = None,
    ) -> SearchResult:
        """``gen``: the go this phase belongs to (`_run_search` passes its own,
        as it does its events); it stamps the watchdog heartbeat. Direct callers
        with no go of their own (warmup, tests) get the current generation.
        ``root``: the position this phase searches, taken by `_handle_go` on
        the command thread for every phase it starts -- the go's own, a ponder
        phase's and the phase after its ponderhit -- this thread's own copy.
        It is the search's root (`SearchWorker.run`, #1831 slice 7) and what
        every fallback of the phase reads and checks its choices on."""
        deadline_ms = None if is_ponder else limits.deadline_ms
        max_nodes = None if is_ponder else limits.max_nodes
        max_depth = None if is_ponder else limits.max_depth
        optimum_ms = None if is_ponder else limits.optimum_ms
        deadline = Deadline(
            deadline_ms=deadline_ms,
            now=started_at if started_at is not None else clock_started_at,
        )
        if started_at is not None and (self._stop_event.is_set() or deadline.expired()):
            reason = ("ponder_transition_cancelled" if self._stop_event.is_set()
                      else "ponder_transition_deadline")
            move, source = self._bestmove_fallback(
                root, limits.searchmoves, budget_s=_fresh_eval_budget_s(deadline),
            )
            _println(f"info string search incomplete reason={reason} move={move} source={source}")
            self._note_fallback_phase()
            return SearchResult(
                bestmove_uci=move, ponder_uci=None, nodes=0, pv=(), score_cp=0,
                search_incomplete=reason,
            )
        # First move of this phase's last rank-1 `info ... pv` line (None: none).
        phase_pv_head: list[str | None] = [None]
        phase_nodes = [-1]  # node count of this phase's last info line
        profile_start = time.perf_counter()
        if self._gil_probe is not None:
            self._gil_probe.reset()

        board_fen = root.fen()
        beat_gen = self._search_gen if gen is None else gen
        # A ponder phase searches the board BEFORE the predicted reply, but its
        # info lines are read against the GUI's position (that board plus the
        # reply): print them from the reply's side (`_ponder_line_for_gui`).
        popped = self._popped_ponder_move if is_ponder else None
        gui_ponder_move = popped
        # ... and a ponderhit / stop must not wait on a chunk much longer than
        # the move it ends is allowed to take (`_ponder_chunk_cap_ms`).
        chunk_ms_cap = (
            _ponder_chunk_cap_ms(self._pending_real_limits, self._pending_real_budget_ms)
            if is_ponder else None
        )
        # [last chunk end, chunks completed, slowest inter-chunk ms, phase start
        # to first chunk ms]. The first chunk's time includes root eval / tree
        # setup / compaction, so it is a heartbeat and its own sample, not a
        # chunk-time sample. Both samples are committed to the next search's
        # scale only when this phase finishes un-silenced (below).
        beat: list[float] = [time.monotonic(), 0.0, 0.0, 0.0]

        def _phase_on_chunk(_total_nodes: int) -> None:
            now = time.monotonic()
            if beat[1] >= 1.0:
                beat[2] = max(beat[2], (now - beat[0]) * 1000.0)
            else:
                beat[3] = (now - beat[0]) * 1000.0
            beat[0] = now
            beat[1] += 1.0
            # One tuple, one assignment: the watchdog reads it lock-free.
            self._heartbeat = (beat_gen, now, beat[2] if beat[1] >= 2.0 else None)

        def _phase_on_best_move(move: str) -> None:
            # After every chunk (`SearchWorker.run`'s ``on_best_move``): the
            # watchdog's answer is then at most one chunk stale. The 1 Hz info
            # line alone left none before 1 s into the move, so one stall in
            # the last chunk of a short move threw its whole search away
            # (#1911 review). One tuple, one assignment: no lock.
            if threading.current_thread() not in _SILENCED_THREADS:
                self._pv_snapshot = (board_fen, move)

        def _phase_info_cb(
            *,
            nodes: int,
            elapsed_ms: int,
            score_cp: int,
            pv: tuple[str, ...],
            tbhits: int,
            score_mate: int | None,
            multipv: int | None,
            wdl: tuple[int, int, int] | None,
            string: str | None = None,
            hashfull: int | None = None,
            seldepth: int | None = None,
        ) -> None:
            phase_nodes[0] = int(nodes)
            if pv and multipv in (None, 1):
                phase_pv_head[0] = pv[0]
                if threading.current_thread() not in _SILENCED_THREADS:
                    # Keyed by the board this phase searches: a ponder phase's PV
                    # starts with the opponent's move and must not answer after
                    # ponderhit. One tuple, swapped by a single assignment.
                    self._pv_snapshot = (board_fen, pv[0])
            if gui_ponder_move is not None:
                gui = _ponder_line_for_gui(
                    gui_ponder_move, pv=pv, score_cp=score_cp, score_mate=score_mate,
                    wdl=wdl, seldepth=seldepth,
                )
                if gui is None:
                    # A line for another reply says nothing about this position.
                    # It still counts as this go's last PV line for the bestmove
                    # guard (`_publish_bestmove`), as it did when it was printed:
                    # a ponder miss then ends on a line led by its own move.
                    if pv and multipv in (None, 1) and threading.current_thread() not in _SILENCED_THREADS:
                        with _PRINT_LOCK:
                            self._pv_line_head = (beat_gen, "")
                    return
                pv, score_cp, score_mate, wdl, seldepth = gui
                # Ranked among the opponent's replies; it is the one line left.
                multipv = None if multipv is None else 1
            self._emit_info(
                nodes=nodes,
                elapsed_ms=elapsed_ms,
                score_cp=score_cp,
                pv=pv,
                tbhits=tbhits,
                score_mate=score_mate,
                multipv=multipv,
                wdl=wdl,
                string=string,
                hashfull=hashfull,
                seldepth=seldepth,
                gen=beat_gen,
            )

        # Pools poll this event between batches, whereas their caller only
        # checks Deadline between whole chunks. A slow model can take longer
        # than the entire clock to finish one chunk. Wake cooperative workers
        # at the actual deadline, without relying on a bootstrap nodes/s guess.
        # Capture this phase's event: a later go/ponder phase owns another one.
        phase_stop = self._stop_event
        deadline_timer: threading.Timer | None = None
        remaining_ms = deadline.remaining_ms()
        if remaining_ms is not None:
            deadline_timer = threading.Timer(remaining_ms / 1000.0, phase_stop.set)
            deadline_timer.name = "uci-phase-deadline"
            deadline_timer.daemon = True
            deadline_timer.start()
        try:
            result = self._worker.run(
                root,
                stop_event=phase_stop,
                deadline=deadline,
                max_nodes=max_nodes,
                max_depth=max_depth,
                optimum_ms=optimum_ms,
                abort_factor=self._options.abort_factor,
                root_moves=limits.searchmoves,
                info_cb=_phase_info_cb,
                include_ponder=self._options.ponder,
                allow_terminal_shortcuts=not is_ponder and not limits.is_open_ended(),
                stop_sensitive=is_ponder or limits.infinite,
                on_chunk=_phase_on_chunk,
                # `movetime`: stop one measured chunk before the deadline, as
                # clock games already do, instead of overrunning it by a chunk.
                fixed_time_margin=not is_ponder and limits.fixed_time,
                # `go mate N`: stop once a mate in <= N is proven at the root.
                mate_moves=None if is_ponder else limits.mate_moves,
                # The search's last info lines lead with the move it returns.
                final_info=not is_ponder,
                chunk_ms_cap=chunk_ms_cap,
                info_lead_move=gui_ponder_move,
                # A ponder phase searches the board before the predicted reply;
                # its moves can never answer the real go (keyed by board).
                on_best_move=None if is_ponder else _phase_on_best_move,
            )
            if threading.current_thread() not in _SILENCED_THREADS:
                # The next search's stall scale -- never from a search the
                # watchdog answered: its stall would be learned as a chunk.
                if beat[1] >= 1.0:
                    self._prev_first_chunk_ms = _decayed_max(self._prev_first_chunk_ms, beat[3])
                if beat[1] >= 2.0:
                    self._prev_chunk_ms = _decayed_max(self._prev_chunk_ms, beat[2])
            # A searched root already ended on lines led by the played move at
            # the final node count (`final_info`). This line is for answers that
            # bypassed the tree (mate in one, declined root, mated / stalemated
            # root) and, defensively, a worker whose last line is stale.
            if not is_ponder and (phase_pv_head[0] != result.bestmove_uci
                                  or phase_nodes[0] != result.nodes):
                self._emit_info(
                    nodes=result.nodes,
                    elapsed_ms=deadline.elapsed_ms(),
                    score_cp=result.score_cp,
                    pv=result.pv,
                    tbhits=result.tbhits,
                    score_mate=result.score_mate,
                    multipv=1 if self._options.multi_pv > 1 and result.pv else None,
                    wdl=None,
                    gen=beat_gen,
                )
            self._emit_gil_profile(
                nodes=result.nodes,
                elapsed_s=time.perf_counter() - profile_start,
                is_ponder=is_ponder,
            )
            self._note_searched_phase(is_ponder=is_ponder)
            return result
        except SolvedRootWitnessUnavailable as exc:
            candidate = exc.fallback_actions.get(0)
            move = (root.uci(int(candidate))
                    if candidate is not None and int(candidate) in root.legal_actions() else None)
            if move is not None and _is_playable_fallback(root, move, limits.searchmoves):
                source = "unknown_root_child"
            else:
                move, source = self._bestmove_fallback(
                    root, limits.searchmoves, budget_s=_fresh_eval_budget_s(deadline),
                )
            self._bestmove_fallback_used += 1
            self._witness_unavailable_roots += 1
            reason = "solved_root_without_move_witness"
            _println(
                f"info string search incomplete reason={reason} root_status={exc.outcomes.get(0)} "
                f"child_checks={exc.child_checks.get(0, 0)} move={move} "
                f"outcome_preserved=UNVERIFIED source={source} "
                f"bestmove_fallback_used={self._bestmove_fallback_used} "
                f"witness_unavailable_roots={self._witness_unavailable_roots}"
            )
  # A property of the POSITION (the root is proved solved, the proof names no
  # move), not of the engine: an evaluator or search fault raises a different
  # exception. It neither extends nor resets the unhealthy streak.
            return SearchResult(
                bestmove_uci=move, ponder_uci=None, nodes=0, pv=(), score_cp=0,
                search_incomplete=reason,
            )
        except Exception as exc:  # pragma: no cover — UCI crash-safety
            self._emit_gil_profile(
                nodes=0,
                elapsed_s=time.perf_counter() - profile_start,
                is_ponder=is_ponder,
            )
            _println(f"info string search error: {exc!r}")
            _log.error("search failed; playing the fallback move", exc_info=True)
            fallback, source = self._bestmove_fallback(
                root, limits.searchmoves, budget_s=_fresh_eval_budget_s(deadline),
            )
            self._bestmove_fallback_used += 1
            self._note_fallback_phase(is_ponder=is_ponder)
            _println(
                f"info string bestmove_fallback_used={self._bestmove_fallback_used} "
                f"source={source} move={fallback} exception={type(exc).__name__} "
                f"phase={'ponder' if is_ponder else 'main'}"
            )
            if is_ponder:
                _println(
                    "info string WARNING ponder search failed; the reply is UNSEARCHED "
                    "(fallback) unless the search after ponderhit succeeds"
                )
            else:
                _println(
                    "info string WARNING search failed on "
                    f"{self._consecutive_search_failures} consecutive move(s); this move "
                    "is UNSEARCHED (fallback)"
                )
            return SearchResult(
                bestmove_uci=fallback, ponder_uci=None, nodes=0, pv=(), score_cp=0, tbhits=0,
            )
        finally:
            # Join even after cancellation: an already-running callback must
            # finish before another search can reuse an event or the tree.
            if deadline_timer is not None:
                deadline_timer.cancel()
                deadline_timer.join()

    def _report_declined_root(self, result: SearchResult) -> None:
        """Announce and count a published bestmove the search REFUSED to produce.

        Distinct from `bestmove_fallback_used` on purpose. A raise is a *fault*
        — evaluator, pool, CUDA, OOM — and `bestmove_fallback_used` is a
        health signal whose only acceptable value is 0. A declined root is not a
        fault: `CBoard.is_game_over()` legitimately refuses claimable draws, and
        threefold is reached through the move stack, so in real match play this
        fires every time we shuffle into a repetition. Folding the two together
        would make the fault counter tick during ordinary play and destroy the
        one thing it is for. Two counters; both emit an `info string`, and both
        return `nodes=0` so the behavioural proxy sees either.
        """
        live = self._live_go
        if live is not None and getattr(result, "search_incomplete", None) == GO_DEPTH_ZERO:
            self._note_tb_screen(live.root, GO_DEPTH_ZERO, result.bestmove_uci)
        elif live is not None and isinstance(getattr(result, "root_declined", None), str):
            self._note_tb_screen(live.root, "prior_only", result.bestmove_uci)
        if getattr(result, "search_incomplete", None) == GO_DEPTH_ZERO:
            # Asked for, not refused: its own line, and no prior_only_root count.
            _println(
                f"info string search skipped reason={GO_DEPTH_ZERO} move={result.bestmove_uci} "
                "nodes=0 (go depth 0 asks for no search; move is the raw policy prior)"
            )
            return
        reason = getattr(result, "root_declined", None)
        if not isinstance(reason, str):
            return
        self._prior_only_roots += 1
        _println(
            f"info string prior_only_root={self._prior_only_roots} reason={reason} "
            f"move={result.bestmove_uci} nodes=0 "
            "(the C search declined this root; move is the raw policy prior, "
            "NOT searched)"
        )

    @property
    def prior_only_roots(self) -> int:
        """How many `go`s this process answered from an unsearched root prior.

        Session total, like `bestmove_fallback_used`. Unlike it, a non-zero
        value is not automatically a defect — it is the count of plies played
        without search, which is what an operator needs to know when the engine
        is shuffling in a repetition.
        """
        return self._prior_only_roots

    def _bestmove_fallback(
        self, root: Position, searchmoves: tuple[str, ...],
        *, allow_fresh_eval: bool = True, budget_s: float | None = None,
        live_tree: bool = False,
    ) -> tuple[str, str]:
        """``(uci, source)`` for a bestmove the search could not produce.

        ``SearchWorker`` caches the root NN eval before the first chunk runs, so
        on essentially every in-search failure the net's own prior over root
        moves is already in memory and free to read. Prefer its argmax; the
        first legal move (in ``root``'s action order) is effectively a random
        move (the measured case, in python-chess order, hung a knight), and it is
        the terminal handler for a claimable-draw root, a search raise, a
        transient CUDA fault and an OOM alike.

        The worker's answer is re-validated here rather than trusted: a fallback
        that is illegal in the real position is a forfeit, which is strictly
        worse than the random move it replaces.

        The tiers and their order are the at-once gate's (`_unsearched_move`,
        #1756), with the table probe bounded (`_FALLBACK_TB_*`). ``live_tree``
        only where no thread can be writing the tree and no search just raised
        in it (a failed go with the worker free); elsewhere the previous tree's
        snapshot of this root answers in its place. No fresh eval while
        another thread may own the evaluator (``allow_fresh_eval``).
        ``root``: the position's `Position`, which every tier reads and every
        choice is checked on.
        """
        if budget_s is not None:
            tb_timeout_s = min(_FALLBACK_TB_TIMEOUT_S, max(0.0, budget_s))
        else:
            tb_timeout_s = _FALLBACK_TB_TIMEOUT_S if allow_fresh_eval else _FALLBACK_TB_WARM_S
        return self._unsearched_move(
            root, searchmoves, tb_timeout_s=tb_timeout_s, live_tree=live_tree,
            fresh_eval=(lambda: self._bounded_fresh_eval(root, searchmoves, budget_s))
            if allow_fresh_eval else None,
        )

    @property
    def bestmove_fallback_used(self) -> int:
        """How many search-phase exceptions selected a bestmove fallback.

        Monotonic for the life of the engine (a GUI plays many games in one
        process), so it is a session total, not a per-game one. Zero is the only
        healthy value. Each diagnostic identifies the phase: a ponder fallback
        may be replaced by a successful main phase after ponderhit, but that
        earlier search fault still counts.
        """
        return self._bestmove_fallback_used

    def _emit_gil_profile(self, *, nodes: int, elapsed_s: float, is_ponder: bool) -> None:
        probe = self._gil_probe
        if probe is None:
            return
        stats = probe.read_and_reset()
        mode, threads = self._worker.concurrency_profile()
        devices = max(1, len(self._search_devices or ()))
        _println(
            "info string gil_profile "
            f"phase={'ponder' if is_ponder else 'main'} mode={mode} "
            f"threads={threads} devices={devices} nodes={int(nodes)} "
            f"elapsed_ms={float(elapsed_s) * 1000.0:.1f} "
            f"samples={stats.samples} rate={stats.sample_rate:.1f}/s "
            f"delay_mean={stats.mean_ms:.3f}ms "
            f"p50<={stats.p50_ms:.2f}ms p95<={stats.p95_ms:.2f}ms "
            f"p99<={stats.p99_ms:.2f}ms max={stats.max_ms:.2f}ms "
            f"over1ms={stats.over_1ms_pct:.1f}% over5ms={stats.over_5ms_pct:.1f}%"
        )

    def _emit_info(
        self, *,
        nodes: int, elapsed_ms: int, score_cp: int, pv: tuple[str, ...],
        tbhits: int, score_mate: int | None, multipv: int | None,
        wdl: tuple[int, int, int] | None, string: str | None = None,
        hashfull: int | None = None, seldepth: int | None = None,
        gen: int | None = None,
    ) -> None:
        nps = int(nodes * 1000 / max(1, elapsed_ms))
        line = format_info(InfoFields(
            depth=len(pv),
            seldepth=seldepth,
            multipv=multipv,
            nodes=nodes,
            nps=nps,
            time_ms=elapsed_ms,
            score_cp=score_cp,
            score_mate=score_mate,
            pv=pv,
            hashfull_per_mille=hashfull,
            tbhits=tbhits,
            wdl=wdl,
            string=string,
        ))
        # Print and record under one lock hold, from `_println`'s own answer,
        # so `_publish_bestmove` never reads a head that was not on stdout.
        with _PRINT_LOCK:
            printed = _println(line)
            if printed and gen is not None and pv and multipv in (None, 1):
                self._pv_line_head = (gen, pv[0])

    def _publish_bestmove(
        self, gen: int | None, move: str, ponder: str | None = None,
        *, pv: tuple[str, ...] = (), prelude: str | None = None,
    ) -> None:
        """Print ``bestmove``; first, if go ``gen``'s last printed PV line led
        with another move, print a line for ``move`` so it is the last PV.

        A searched answer already ended on lines led by its move (the search's
        `final_info`, `_run_one_phase`), so this prints only when an answer
        replaced the searched one: the deadline watchdog, a parked search, a
        fault fallback, a stop during ponder. Such a move has no searched
        score or node count for this root, so the line carries neither: just
        ``depth``, ``multipv 1`` under MultiPV, and ``pv`` -- ``pv`` itself
        when it starts with ``move`` (a ponder-tree continuation), else
        ``move`` alone.

        ``prelude`` (a line to print first, e.g. the watchdog's warning) and
        all of the above go out in ONE write and flush: between separate writes
        the printing thread must re-take the GIL, and beside a busy search
        thread each re-take can wait a whole switch interval (5 ms) -- a
        last-moment answer measured 5.6 ms from its first line to its bestmove."""
        with _PRINT_LOCK:
            if gen is not None and gen <= self._superseded_through_gen:
                # Claimed before a park that superseded it (see
                # `_superseded_through_gen`): the go it answers is gone, and
                # the go that replaced it answers once, for the new board.
                return
            lines = [] if prelude is None else [prelude]
            head = self._pv_line_head
            guard = (gen is not None and head is not None and head[0] == gen
                     and head[1] != move and move != "0000")
            if guard:
                line_pv = pv if pv and pv[0] == move else (move,)
                multipv = 1 if self._options.multi_pv > 1 else None
                lines.append(format_info(InfoFields(
                    depth=len(line_pv), multipv=multipv, pv=line_pv,
                )))
            lines.append(format_bestmove(move, ponder=ponder))
            if _println("\n".join(lines)) and guard and gen is not None:
                self._pv_line_head = (gen, move)

    def _seed_ponder_answer(
        self, ponder_root: Position, popped: str, real_root: Position,
        searchmoves: tuple[str, ...],
    ) -> None:
        """Publish the ponder tree's answer to the played reply as this go's
        `_pv_snapshot` (see `_ponder_seed`). Only a child with at least
        `_TREE_ANSWER_MIN_VISITS` visits seeds it: the watchdog reports the seed
        as a searched move, and below that the tree is the engine's own
        definition of noise (`SearchWorker.tree_root_bestmove`)."""
        child = getattr(self._worker, "child_bestmove", None)
        try:
            move = (
                child(ponder_root, popped, searchmoves=searchmoves,
                      min_visits=_TREE_ANSWER_MIN_VISITS)
                if callable(child) else None
            )
        except Exception:
            move = None
        # Not re-validated here: the watchdog checks the move against its root
        # and the go's searchmoves before it answers with it.
        if isinstance(move, str):
            seed = (real_root.fen(), move)
            self._ponder_seed = seed
            self._pv_snapshot = seed

    def _ponderhit_tree_answer(
        self, ponder_root: Position, popped: str, searchmoves: tuple[str, ...],
    ) -> SearchResult | None:
        """The ponder tree's most-visited answer to the predicted (and played)
        reply, or None. ``ponder_root`` is the ponder root (before the
        reply): the tree is read on it (#1831 slice 5) and the answer checked
        on it plus the reply (slice 6)."""
        child = getattr(self._worker, "child_bestmove", None)
        try:
            move = child(ponder_root, popped, searchmoves=searchmoves) if callable(child) else None
        except Exception:
            move = None
        real = ponder_root.copy(history=False)
        real.push(popped)
        if not (isinstance(move, str) and _is_playable_fallback(real, move, searchmoves)):
            return None
        _println(f"info string ponderhit with no time left to search; answering "
                 f"source=ponder_tree move={move}")
        return SearchResult(move, None, 0, (move,), 0)

    def _ponder_miss_result(
        self, result: SearchResult, ponder_root: Position,
        popped: str, searchmoves: tuple[str, ...] = (),
    ) -> SearchResult:
        """``result`` re-targeted to the GUI's board after a `stop` in ponder.

        Our reply, in order: from the ponder PV when it starts with the
        predicted move; else the most-visited move below the predicted move in
        the ponder tree (`SearchWorker.child_bestmove`, visit counts only);
        else the usual fallback with no fresh eval -- whose cached root prior
        belongs to the PONDER root, so in practice that last resort is the
        first legal move. No new evaluation on this path: the GUI discards this
        move, so no time is spent on it. The
        ponder root's `root_declined` is not carried over: the published move is
        not that root's raw prior, so it must not count as a prior-only root.
        ``searchmoves`` (the go's own, which name moves of the GUI's position)
        restrict it exactly as they restrict a searched answer. The tree is
        read on ``ponder_root`` (#1831 slice 5); every choice is checked on it
        plus the reply (slice 6), the position the fallback tiers read
        (slice 7)."""
        real = ponder_root.copy()
        real.push(popped)
        pv = tuple(result.pv or ())
        new_pv: tuple[str, ...] = ()
        if (len(pv) >= 2 and pv[0] == popped
                and _is_playable_fallback(real, pv[1], searchmoves)):
            move, source, new_pv = pv[1], "ponder_pv", pv[1:]
        else:
            child = getattr(self._worker, "child_bestmove", None)
            try:
                below = (
                    child(ponder_root, popped, searchmoves=searchmoves)
                    if callable(child) else None
                )
            except Exception:
                below = None
            if isinstance(below, str) and _is_playable_fallback(real, below, searchmoves):
                move, source = below, "ponder_tree"
            else:
                move, source = self._bestmove_fallback(
                    real, searchmoves, allow_fresh_eval=False,
                )
        _println(
            f"info string ponder miss: stop before ponderhit; the ponder search was for "
            f"the position before {popped}, so bestmove is for the GUI's position "
            f"(source={source} move={move})"
        )
        return replace(
            result, bestmove_uci=move, ponder_uci=None, pv=new_pv, root_declined=None,
        )

    def _emit_bestmove(self, result: SearchResult, *, gen: int | None = None) -> None:
        self._report_declined_root(result)
        ponder = result.ponder_uci if self._options.ponder else None
        self._publish_bestmove(gen, result.bestmove_uci, ponder, pv=tuple(result.pv or ()))

    def close(self) -> None:
        """Stop any running search and release the worker's evaluator. Call
        from the UCI main loop's finally block so ``CUDAOwnerDispatcher``
        (if active) drains its owner thread before the interpreter
        tears down torch's CUDA context. A surviving search raises
        ``SearchNotQuiescent`` and retains worker ownership for a later join."""
        if self._closed:
            return
        # Record terminal intent before a bounded join can fail or emit.
        with self._state_lock:
            self._quit_requested = True
            self._search_gen += 1
        self._watchdog.close()
        self._wait_for_search(timeout_s=min(_SHUTDOWN_JOIN_S, _JOIN_TIMEOUT_S))
        if self._gil_probe is not None:
            self._gil_probe.close()
        self._worker.close()
        generation = self._tb_generation
        if generation is not None:
            # Only if it is still this engine's table set and no other engine
            # in the process still holds it (tb_root owner refcount).
            tb_root.unload(generation, owner=self)
        self._closed = True

    def quiesce_for_exit(self) -> None:
        """The search-stopping half of ``close`` without releasing the worker
        or its evaluators: the exit after a device fault (``uci.wedge``)
        leaves those to the process exit. Raises ``SearchNotQuiescent`` as
        ``close`` would, so the exit status is the same."""
        if self._closed:
            return
        with self._state_lock:
            self._quit_requested = True
            self._search_gen += 1
        self._watchdog.close()
        self._wait_for_search(timeout_s=min(_SHUTDOWN_JOIN_S, _JOIN_TIMEOUT_S))

  # -- helpers --------------------------------------------------------------

    def worker_is_free(self) -> bool:
        """No search thread, no live orphan, no warmup: the worker is ours.

        The single predicate every path that touches the worker, tree or
        evaluator outside a search uses (re-warm, the boundary
        health rebuild and re-check; setoption rebuilds go through `_wait_for_search`,
        which raises on the same condition).
        """
        with self._state_lock:
            return self._search_free_locked() and self._warmup_done.is_set()

    def _search_free_locked(self) -> bool:
        self._orphan_threads = [t for t in self._orphan_threads if t.is_alive()]
        # One /proc look each, no wait: a helper still exiting keeps the worker
        # and evaluators off limits (a rebuild or exit would race its teardown).
        self._exiting_helpers = [h for h in self._exiting_helpers if h.still_exiting()]
        thread = self._search_thread
        return ((thread is None or not thread.is_alive()) and not self._orphan_threads
                and not self._exiting_helpers)

    def has_live_threads(self) -> bool:
        """A search, orphan or fallback helper is still running (e.g. in torch).

        `__main__` hard-exits after `close()` when this is True rather than
        finalizing the interpreter under a live thread.
        """
        with self._state_lock:
            if not self._search_free_locked():
                return True
        # A multi-GPU pool worker left inside a device call by a dropped
        # (wedged) device: finalizing under it can abort the process too.
        wedged = getattr(self._worker, "has_wedged_device_threads", None)
        return callable(wedged) and wedged() is True

    def only_wedged_device_threads(self) -> bool:
        """The only live threads are pool workers wedged in a device call."""
        with self._state_lock:
            if not self._search_free_locked():
                return False
        wedged = getattr(self._worker, "has_wedged_device_threads", None)
        return callable(wedged) and wedged() is True

    def _wait_for_search(
        self, *, timeout_s: float | None = None, answer_parked: bool = False,
        tolerate_exiting_helpers: bool = False, yield_to_input: bool = False,
        join_stats: JoinStats | None = None,
    ) -> None:
        """Stop the current search and make sure nothing else owns the worker.

        Waits at most ``timeout_s`` (default `_JOIN_TIMEOUT_S`) IN TOTAL. A
        search that does not stop in time is parked as an orphan, ONCE, and its
        late result is silenced by a generation bump. Later commands only POLL
        orphans (no join on every command); `go` passes its clock-bounded budget.
        ``answer_parked`` (only `stop`, whose GUI is waiting for exactly that
        bestmove): answer the parked search's `go` from the fallback now. Any
        other command must NOT: a late bestmove after the GUI has moved on is
        read as the reply to its NEXT `go`, for the wrong board.
        Raises `SearchNotQuiescent` while anything still owns the worker,
        including a fallback eval helper whose thread has not exited by the end
        of the budget -- unless ``tolerate_exiting_helpers`` (only `go`): the
        helper then stays recorded and keeps the worker non-free for every
        evaluator-closing path. ``yield_to_input`` (only `go`, behind an
        answered owner): the joins give way as soon as a stdin line waits
        (`input_waiting`), as if the budget had run out. ``join_stats``: the
        search and orphan joins add their `Thread.join` and OS-exit poll time
        there (`go` under `debug on`, #1779).
        """
        self._wait_yielded = False
        probe = self.input_waiting if yield_to_input else None
        budget = _JOIN_TIMEOUT_S if timeout_s is None else max(0.0, timeout_s)
        end = time.monotonic() + budget
        thread = self._search_thread
        if thread is not None and thread.is_alive():
            self._cancel_event.set()
            self._stop_event.set()
            self._ponder_release.set()
            # OS-thread wait (utils/thread_join): the search ran evaluator work and
            # ``quit`` closes the evaluators next.
            if _join_until(thread, end, probe, join_stats):
                self._wait_yielded = True
            if thread.is_alive():
                self._park_search_thread(thread, answer=answer_parked)
                if budget <= 0.0:
                    raise SearchNotQuiescent(
                        "no time left on this go's clock to wait for the live search; "
                        "parked at once; worker unchanged"
                    )
                raise SearchNotQuiescent(
                    f"search did not stop within {budget:.3f}s; parked; worker unchanged"
                )
        elif thread is not None:
            # Ended on its own (``quit`` right after its ``bestmove``): its OS
            # thread may still be in torch's thread-local teardown. Reached on
            # every go/stop/setoption too, so bounded by this call's budget and
            # checked against the start time noted at its start (a reused tid
            # costs nothing). Only ``go`` passes a budget below the 1 s cap (its
            # clock share, ~0 for ``go movetime 1``); running out there is
            # harmless: the go path closes no evaluator -- the next search
            # reuses them -- and the lingering thread is only finishing its own
            # thread-local teardown. The paths that close evaluators (setoption
            # rebuilds, ucinewgame, quit) wait with budgets of 1 s or more.
            await_os_thread_exit(thread, cap_s=max(0.0, end - time.monotonic()), stats=join_stats)
        if not self._warmup_done.wait(timeout=max(0.0, end - time.monotonic())):
            raise SearchNotQuiescent("warmup stop timed out; worker unchanged")
        for orphan in list(self._orphan_threads):
            if timeout_s is None:
                join_thread(orphan, 0.0, deadline=end)
            elif _join_until(orphan, end, probe, join_stats):
                self._wait_yielded = True
            if orphan.is_alive():
                raise SearchNotQuiescent(
                    "a fresh root-eval fallback that overran its budget still owns the worker"
                    if orphan.name == _FRESH_EVAL_THREAD_NAME else
                    "the timing of a minimal chunk at isready still owns the worker"
                    if orphan.name == _RETIME_THREAD_NAME else
                    "an earlier search that missed its stop deadline still owns the worker"
                )
            with self._state_lock:
                if orphan in self._orphan_threads:
                    self._orphan_threads.remove(orphan)
        # Fresh-eval helpers that answered but had not fully exited: polled (by
        # /proc, never through the Thread, so the budget holds on 3.13 too) until
        # gone or this call's budget ends. One still exiting then owns the
        # worker like an orphan, except for `go` (``tolerate_exiting_helpers``),
        # which closes no evaluator and must not answer from a fallback over a
        # thread-local teardown.
        # A default-budget call (setoption, ucinewgame, searchconfig: 30 s) waits
        # for them at most `OS_EXIT_WAIT_S` in total, and only ONCE per helper:
        # a helper that outlived that cap is afterwards only polled, as orphans
        # are, so a wedged teardown cannot stall every later command.
        helpers_end = end if timeout_s is not None else min(
            end, time.monotonic() + OS_EXIT_WAIT_S)
        for helper in list(self._exiting_helpers):
            capped_out = timeout_s is None and helper.capped_out
            if helper.wait_exited(time.monotonic() if capped_out else helpers_end):
                with self._state_lock:
                    if helper in self._exiting_helpers:
                        self._exiting_helpers.remove(helper)
                continue
            if timeout_s is None:
                helper.capped_out = True
            if not tolerate_exiting_helpers:
                raise SearchNotQuiescent(
                    "a fallback eval helper is still exiting the evaluator"
                )
        self._search_thread = None
        self._live_go = None

    def _park_search_thread(self, thread: threading.Thread, *, answer: bool) -> None:
        """Retire a search that missed its stop: orphan it, silence it, answer it.

        The reply-only thread is answered the same way: its go was already
        counted when the thread was started, so it is not counted again."""
        with self._state_lock:
            # Answer only a go nobody has claimed yet (the thread may have
            # claimed and be about to print; then it prints, as the owner; or the
            # deadline watchdog may already have answered).
            claim = answer and not self._quit_requested and self._claimed_gen != self._search_gen
            if claim:
                self._claimed_gen = self._search_gen
            parked_gen = self._search_gen
            self._search_gen += 1
            if not answer:
                self._superseded_through_gen = max(self._superseded_through_gen, parked_gen)
        if thread not in self._orphan_threads:
            self._orphan_threads.append(thread)
        _SILENCED_THREADS.add(thread)  # its later info lines must not reach stdout
        self._search_thread = None
        live, self._live_go = self._live_go, None
        if not claim or live is None:
            return
        move, source = self._bestmove_fallback(
            live.root, live.searchmoves, allow_fresh_eval=False)
        if thread is not self._fallback_reply_thread:
            self._bestmove_fallback_used += 1
            self._note_unsearched_reply()
        _println(
            "info string search did not stop in time; answering unsearched "
            f"bestmove_fallback_used={self._bestmove_fallback_used} source={source} move={move}"
        )
        self._publish_bestmove(parked_gen, move)

    def _bounded_fresh_eval(
        self, root: Position, searchmoves: tuple[str, ...], budget_s: float | None,
    ) -> str | None:
        """One fresh root eval of ``root`` on a helper thread, time-bounded.
        The helper reads its own copy (a `Position` fills its tables lazily).

        A helper still running after the budget is still inside the evaluator, so
        it is parked with the orphans: nothing reuses the worker until it ends.
        """
        timeout = _FRESH_EVAL_TIMEOUT_S if budget_s is None else min(_FRESH_EVAL_TIMEOUT_S, budget_s)
        box: dict[str, object] = {}
        done = threading.Event()
        helper_root = root.copy()

        def run() -> None:
            try:
                box["move"] = self._worker.fresh_root_policy_bestmove(
                    helper_root, searchmoves=searchmoves,
                )
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

        # One evaluator call per fallback reply, ending after it like a per-go
        # thread: not wrapped in ``wedge.parking`` (one parked thread per
        # fallback would grow without bound).
        helper = threading.Thread(target=run, daemon=True, name=_FRESH_EVAL_THREAD_NAME)
        # Wait for the eval itself, never for the thread's exit: an at-once
        # answer to `go movetime 20` waited out a torch thread-local teardown,
        # and from CPython 3.13 `Thread.join(timeout)` on a thread whose Python
        # part has ended blocks until the OS thread exits, ignoring the timeout.
        # A helper that answered but has not fully exited is recorded and joined
        # by the next `_wait_for_search`, before anything closes an evaluator.
        helper.start()
        # Read now, while the helper runs: on 3.13 even `is_alive()` blocks
        # through the exit window, so the later checks look only at /proc.
        exiting = _ExitingHelper.of(helper)
        # ONE read of the event decides both branches: a helper finishing
        # between two reads would be neither recorded nor orphaned.
        finished = done.wait(max(0.0, timeout))
        if finished and exiting.still_exiting():
            with self._state_lock:
                self._exiting_helpers.append(exiting)
        if not finished:
            with self._state_lock:
                self._orphan_threads.append(helper)
            _SILENCED_THREADS.add(helper)
            _println(
                f"info string fresh root-eval fallback timed out after {timeout * 1000:.0f} ms; "
                "using the first legal move"
            )
            return None
        error = box.get("error")
        if isinstance(error, BaseException):
            _println(f"info string fresh root-eval fallback unavailable: {_one_line(error)}")
            return None
        move = box.get("move")
        return move if isinstance(move, str) else None


@dataclass
class _ExitingHelper:
    """A helper thread and its task identity, read while it ran.

    ``still_exiting`` never calls into the ``Thread``: from CPython 3.13 both
    ``join(timeout)`` and ``is_alive()`` on a thread whose Python part has
    ended block until its OS thread exits. It reads ``/proc`` once: the task
    with this tid and start time still exists. Without ``/proc`` (not Linux) it
    falls back to ``is_alive()``.
    """

    thread: threading.Thread
    tid: int | None
    start_time: int | None
    # A default-budget `_wait_for_search` already spent its `OS_EXIT_WAIT_S`
    # cap on this helper: later default-budget calls only poll it.
    capped_out: bool = False

    @classmethod
    def of(cls, thread: threading.Thread) -> _ExitingHelper:
        tid = thread.native_id
        return cls(thread, tid, task_start_time(tid) if tid is not None else None)

    def still_exiting(self) -> bool:
        if not _HAS_PROC_TASKS:
            return self.thread.is_alive()
        if self.tid is None or self.start_time is None:
            return False
        return task_start_time(self.tid) == self.start_time

    def wait_exited(self, deadline: float) -> bool:
        """Poll ``still_exiting`` until the task is gone (True) or
        ``deadline`` (``time.monotonic()``) passes (False). Without ``/proc``
        it joins the Thread instead (bounded there before 3.13)."""
        if not _HAS_PROC_TASKS:
            join_thread(self.thread, max(0.0, deadline - time.monotonic()), deadline=deadline)
            return not self.thread.is_alive()
        while self.still_exiting():
            if time.monotonic() >= deadline:
                return False
            time.sleep(_EXIT_POLL_S)
        return True


_HAS_PROC_TASKS = os.path.isdir("/proc/self/task")
_EXIT_POLL_S = 0.0005


def _ponder_chunk_cap_ms(real: SearchLimits | None, budget_ms: int | None) -> float | None:
    """Wall-time cap for a ponder phase's chunks (`SearchWorker.run`'s
    ``chunk_ms_cap``), or None (no clock to come: ``go ponder nodes`` /
    ``infinite``, or no real phase).

    A ``ponderhit`` / ``stop`` landing mid-chunk waits for the chunk on a
    running clock; uncapped, one 2048-sim chunk (~550 ms on CPU) could outlast
    the whole clock. The cap is the move's own deadline, and never more than
    `_PONDER_CHUNK_BUDGET_FRACTION` of its budget (its clock less
    MoveOverheadMs, else its movetime). A quarter of the clock alone let a
    low-clock move overspend its deadline: at 1000 ms on the clock the move
    may take ~20 ms, the cap was 250 ms. The deadline alone once left the
    predicted reply's subtree without an answer -- 16-sim chunks rank only 8
    root candidates -- which `SearchWorker._latency_capped_chunk`'s full-width
    floor (2 * topk - 1 sims) now prevents; the wait is then at most one such
    chunk. At ordinary clocks the cap exceeds a ChunkSims chunk and changes
    nothing."""
    if real is None or real.deadline_ms is None:
        return None
    if budget_ms is None:
        return float(real.deadline_ms)
    return min(float(real.deadline_ms), _PONDER_CHUNK_BUDGET_FRACTION * max(0, int(budget_ms)))


def _ponder_line_for_gui(
    ponder_move: str, *, pv: tuple[str, ...], score_cp: int, score_mate: int | None,
    wdl: tuple[int, int, int] | None, seldepth: int | None,
) -> tuple[tuple[str, ...], int, int | None, tuple[int, int, int] | None, int | None] | None:
    """A ponder-phase info line re-expressed for the GUI's position, or None.

    The ponder search's root is the board before the predicted reply
    ``ponder_move``, so its lines are the OPPONENT's: the PV starts with their
    move (illegal in the GUI's position, where it has been played) and the
    score is from their side. A line led by ``ponder_move`` becomes its
    continuation, from our side: the reply stripped, cp and W/L negated, and
    ``mate N`` (they mate in N, the reply being the first move) becomes
    ``mate -(N-1)``, ``mate -N`` becomes ``mate N``. The ponder phase ranks the
    reply's line first (`SearchWorker.run`'s ``info_lead_move``), so it is
    printed while the search prefers another reply. A line led by another
    reply (the reply unexpanded, or ranks 2..N) is about a position the GUI
    did not send, and a line that is the reply alone has no continuation:
    None (not printed)."""
    if len(pv) < 2 or pv[0] != ponder_move:
        return None
    mate: int | None = None
    if score_mate is not None:
        mate = -(score_mate - 1) if score_mate > 0 else -score_mate
    flipped_wdl = None if wdl is None else (wdl[2], wdl[1], wdl[0])
    depth_sel = None if seldepth is None else max(0, seldepth - 1)
    return pv[1:], -int(score_cp), mate, flipped_wdl, depth_sel


def _join_until(
    thread: threading.Thread, end: float, probe: Callable[[], bool] | None,
    stats: JoinStats | None = None,
) -> bool:
    """`join_thread` until ``end``; True when it gave way to waiting input.
    With ``probe`` (a go behind an answered owner, `Engine.input_waiting`):
    in slices of `_GO_WAIT_INPUT_POLL_S`, stopping early once ``probe()``
    says a stdin line waits. A thread that ended gets the rest of the budget
    for its OS-thread exit, as one join would give it. ``stats``: as
    `join_thread`'s."""
    if probe is None:
        join_thread(thread, max(0.0, end - time.monotonic()), deadline=end, stats=stats)
        return False
    while thread.is_alive():
        left = end - time.monotonic()
        if left <= 0.0:
            return False
        if _input_is_waiting(probe):
            return True
        step = min(_GO_WAIT_INPUT_POLL_S, left)
        join_thread(thread, step, deadline=time.monotonic() + step, stats=stats)
    join_thread(thread, 0.0, deadline=end, stats=stats)
    return False


def _input_is_waiting(probe: Callable[[], bool]) -> bool:
    """``probe()``; a probe that raises reads as no input."""
    try:
        return bool(probe())
    except Exception:
        return False


def _at_once_answer_by_ms(clock_left_ms: float, elapsed_ms: float) -> float:
    """When (ms after the clock started) an at-once answer must be written,
    ``elapsed_ms`` into a move whose real budget is ``clock_left_ms``: no later
    than the watchdog's last moment (the budget less `_WATCHDOG_LAST_MOMENT_MS`),
    and spending at most a small share of the clock (never less than the floor)
    on the eval that may produce it."""
    return min(
        clock_left_ms - _WATCHDOG_LAST_MOMENT_MS,
        elapsed_ms + max(_CLOCK_EXHAUSTED_EVAL_FLOOR_S * 1000.0,
                         _CLOCK_EXHAUSTED_EVAL_CLOCK_SHARE * clock_left_ms),
    )


def _receipt_time(received_at: float | None, now: float | None = None) -> float:
    """The clock origin of a `go` / `ponderhit`: the command's ``received_at``,
    never later than now; now when unstamped. ``received_at`` is when the line
    arrived on stdin (`__main__._StdinFeed`'s reader thread), or when the engine
    became ready for a line that arrived before that (`__main__._clock_origin`).
    Time the line spent waiting behind an earlier command IS counted: the GUI's
    clock was running. A `go` whose wait leaves less than the minimum search is
    answered at once (`_handle_go`). ``now``: the reading of the caller's
    clock (`Engine._clock` for a `go`); `time.monotonic()` when omitted."""
    now = time.monotonic() if now is None else now
    return now if received_at is None else min(float(received_at), now)


@dataclass(frozen=True)
class _ValidatedPosition:
    """One accepted `position` (`Engine._validate_position`): the command's
    FEN and moves AS SENT (the key a later `position` extends), the
    `Position` they reach -- the engine's single source of truth for the
    root, never pushed again once validated -- the parsed moves (UCI, as
    the position played them: normalised), the root FEN the tree is
    rebuilt from, the normalisation notes, and whether the root needed
    tolerance (then every later `position` takes the full path: tolerance
    re-checks every board)."""

    fen: str | None
    moves: tuple[str, ...]
    position: Position
    parsed: tuple[str, ...]
    root_fen: str | None
    notes: tuple[str, ...]
    tolerated: bool

    def as_tuple(self) -> tuple[Position, list[str], str | None, tuple[str, ...]]:
        """``(position, moves, root_fen, notes)``: `Engine._validated_position`'s."""
        return self.position, list(self.parsed), self.root_fen, self.notes


def _validate_moves(
    position: Position, board: chess.Board | None, cmd: CmdPosition, *, start_ply: int,
    parsed: list[str], root_fen: str | None, notes: tuple[str, ...], tolerated: bool,
) -> _ValidatedPosition | str:
    """`Engine._validate_position`'s move check: ``cmd.moves`` from index
    ``start_ply`` on, played on ``position`` (which already holds the earlier
    ones, and is consumed). ``board``: a tolerated root's python-chess
    oracle, mirrored move by move for `_movegen_disagreement`; None for any
    other root."""
    for ply, uci in enumerate(cmd.moves[start_ply:], start=start_ply + 1):
        if not _uci_is_well_formed(uci):
            return f"move {ply} {uci!r} is not valid UCI"
        played = _castling_as_two_square_move(position, uci)
        try:
            position.push(played)
        except (MalformedMoveError, IllegalMoveError, PositionError):
            return f"move {ply} {uci!r} is illegal in {position.fen()}"
        if board is not None:
            # The board exists only when the oracle was resolved (never imported here).
            oracle = pychess_oracle.board_oracle()
            assert not isinstance(oracle, str), oracle
            board.push(oracle.Move.from_uci(played))
  # Defence in depth. python-chess's legal_moves included CAPTURING THE ENEMY
  # KING when the side not to move was already in check, which walked a legal-
  # looking FEN + move list into a kingless board (measured:
  # 4k2r/8/8/8/3p4/8/2P5/4R1K1 w - - 0 1 moves e1e8 h8h7 c2c4 gave a board the
  # Python and C halves disagree about -- the key-MERGING divergence
  # _cboard_impl.h's precondition (i) is about). OPPOSITE_CHECK roots are
  # rejected by `Engine._validate_position`, and legal play from a VALID
  # position cannot reach one; this stays because that argument is a property
  # of the current rules, and an unreachable (tolerated) root weakens it.
        post_reason = _king_count_reason(position)
        if post_reason is not None:
            return f"move {ply} {uci!r} leaves an unsearchable position ({post_reason})"
        if board is not None:
            disagreement = _movegen_disagreement(board)
            if disagreement is not None:
                return f"after move {ply} {uci!r}: {disagreement}"
        parsed.append(played)
    return _ValidatedPosition(
        fen=cmd.fen, moves=tuple(cmd.moves), position=position,
        parsed=tuple(parsed), root_fen=root_fen, notes=notes, tolerated=tolerated,
    )


def _fit_movetime_limits(args: GoArgs, limits: SearchLimits) -> SearchLimits:
    """``go movetime N``: the search's hard deadline is never later than
    ``N - _WATCHDOG_LAST_MOMENT_MS - _MOVETIME_FINISH_SLACK_MS``: the watchdog's
    last moment less the time a search takes to finish after its deadline (a
    deadline past the last moment made that moment the deadline itself, and the
    answer came after ``N``). A movetime that leaves less than the
    `_MIN_DEADLINE_MS` minimum search before that is `clock_exhausted`: answered
    at once, like a clock that cannot pay for a search. Other limits are
    returned unchanged."""
    if (args.movetime_ms is None or limits.ponder or limits.infinite
            or limits.deadline_ms is None):
        return limits
    latest = math.floor(
        args.movetime_ms - _WATCHDOG_LAST_MOMENT_MS - _MOVETIME_FINISH_SLACK_MS,
    )
    if latest < _MIN_DEADLINE_MS:
        return replace(limits, deadline_ms=max(0, latest), clock_exhausted=True)
    if limits.deadline_ms > latest:
        return replace(limits, deadline_ms=latest)
    return limits


def walkers_retired_note(n: int, name: str, path: str | None = None) -> str:
    """The one line said when `SearchWalkers` / `--walkers` asks for more than
    one walker (#1786): accepted, run as 1. ``path`` is the search path that
    really runs (`realized_search_path()`); None before the engine exists."""
    where = f"path={path}" if path is not None else "no walker pool"
    return (
        f"info string {name} {n} accepted; running 1 walker ({where}): the "
        "multi-walker pool is retired on one GPU (16-24x slower than 1 walker, "
        "#1786); UseVL is the batched-PUCT path"
    )


def _fresh_eval_budget_s(deadline: Deadline) -> float | None:
    """A tenth of what is left of this phase's clock (None: no clock)."""
    remaining = deadline.remaining_ms()
    return None if remaining is None else max(0.0, remaining / 1000.0) * 0.1



_T = TypeVar("_T")


def _on_short_lived_thread(fn: Callable[[], _T]) -> _T:
    """Run ``fn`` on a fresh thread, wait for it AND its OS thread to end, and
    return its result (or re-raise its exception) on the caller's thread.

    For torch work the main (UCI command) thread would otherwise do itself:
    the health rebuild and strict re-check at a game boundary, the search-path
    re-warm at isready, an evaluator rebuild for a setoption. The first
    parallel CPU op a thread runs gives that thread its own torch/OpenMP
    worker team (``OMP_NUM_THREADS - 1`` threads) that lives as long as the
    thread does -- for the main thread, the whole process: the first health
    rebuild took the engine from 3 to 4 threads at ``OMP_NUM_THREADS=2`` and
    from 4 to 8 at 4, for good. A thread that ends takes its team with it
    (per-go search threads already do). The caller blocks exactly as long as
    it did when it ran ``fn`` itself."""
    box: dict[str, object] = {}

    def run() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # handed back to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True, name="uci-main-offload")
    worker.start()
    join_thread(worker)
    error = box.get("error")
    if isinstance(error, BaseException):
        raise error
    return cast("_T", box.get("result"))


def _close_quietly(evaluator: object) -> None:
    """Retire an evaluator that was built but never installed."""
    close = getattr(evaluator, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            _log.warning("closing an uninstalled evaluator failed", exc_info=True)


def _is_playable_fallback(
    position: Position, uci: str, searchmoves: tuple[str, ...],
) -> bool:
    """True when ``uci`` is legal in ``position`` and honours a ``searchmoves``
    filter. Read on `Position` (#1831 slice 6) as python-chess's
    ``Move.from_uci(uci) in board.legal_moves`` read it: king-takes-own-rook
    castling counts as the castle."""
    if not _uci_is_well_formed(uci):
        return False
    legal = position.legal_moves()
    if uci not in legal and _castling_as_two_square_move(position, uci) not in legal:
        return False
    return not searchmoves or uci in searchmoves


def _legal_fallback_move(
    position: Position, searchmoves: tuple[str, ...], *, prefer: list[str] | None = None,
) -> str:
    """Return a legal fallback that respects UCI ``searchmoves`` constraints:
    a move that mates at once if there is one (`unsearched_mate_in_one`, the
    value-free part of the unsearched root answer), else the first of
    ``prefer`` that is legal there (the give-up screen's unrefuted moves,
    #1795), else the first legal one -- in `Position`'s action order (#1831
    slice 6; python-chess's square order before)."""
    try:
        mate = unsearched_mate_in_one(position, searchmoves)
    except Exception:
        mate = None
    if mate is not None:
        return mate
    for uci in prefer or ():
        if _is_playable_fallback(position, uci, searchmoves):
            return uci
    if searchmoves:
        for uci in searchmoves:
            if _is_playable_fallback(position, uci, ()):
                return uci
        return "0000"
    legal = position.legal_moves()
    return legal[0] if legal else "0000"


# UCI stdout is written from several threads: the main loop (handshake,
# readyok, bestmove), the background model-load thread in __main__ (startup
# `info string`s), and the search thread (`info` lines). A bare `print()`
# emits text and newline as separate writes, so without serialization a
# concurrent line can be spliced mid-line into another — observed as a startup
# `info string` swallowing the `id name` handshake line and breaking the UCI
# handshake. Hold a lock across the write+flush so every logical line is atomic
# on stdout; all UCI output (including __main__'s startup prints) routes here.
# Re-entrant: a bestmove is printed with the lock held across the alignment
# check, the aligned `info` line and the `bestmove` line (`_publish_bestmove`).
_PRINT_LOCK = threading.RLock()


def _decayed_max(previous: float | None, sample: float) -> float:
    """A running maximum that forgets slowly (x0.9 per search): one fast
    search must not shrink the stall scale below what recent searches needed."""
    return sample if previous is None else max(sample, _WATCHDOG_SCALE_DECAY * previous)


class _LiveGo(NamedTuple):
    """The live go's position, for an answer the main thread gives when the
    search cannot (`_park_search`): the GUI's `Position` (the search thread's
    root is a copy of its own; for a ponder go, the position BEFORE the
    predicted reply, which this is not) and the go's searchmoves."""

    root: Position
    searchmoves: tuple[str, ...]


@dataclass(frozen=True)
class _WatchdogEntry:
    gen: int
    check_at: float  # when the watchdog next looks (see `Engine._watchdog_poll`)
    deadline_at: float  # the search's own hard deadline
    last_moment_at: float | None  # budget minus the answer margin; None: no clock
    budget_ms: int | None  # the move's real budget (movetime or remaining clock)
    root: Position  # the phase's position: the fallback reads it and checks its choices on it
    searchmoves: tuple[str, ...]
    thread: threading.Thread
    stops: tuple[threading.Event, ...]
    started_at: float


class _DeadlineWatchdog:
    """One long-lived daemon thread per engine, started at the first arm.

    Holds at most ONE armed entry (the current go's clocked phase; arming
    replaces it) and calls ``poll(entry)`` at ``entry.check_at``; ``poll``
    answers the go (returns None) or returns the next time to look. A timed
    wait on a Condition, not a thread per go: arming and disarming are
    notifications.
    ``close()`` stops and joins it; nothing else holds a reference.
    """

    def __init__(self, poll: Callable[[_WatchdogEntry], float | None]) -> None:
        self._poll = poll
        self._cond = threading.Condition()
        self._entry: _WatchdogEntry | None = None
        self._closed = False
        self._thread: threading.Thread | None = None

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    @property
    def armed(self) -> _WatchdogEntry | None:
        return self._entry

    def arm(self, entry: _WatchdogEntry) -> None:
        with self._cond:
            if self._closed:
                return
            self._entry = entry
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._loop, name="uci-deadline-watchdog", daemon=True,
                )
                self._thread.start()
            self._cond.notify()

    def disarm(self, gen: int) -> None:
        with self._cond:
            if self._entry is not None and self._entry.gen == gen:
                self._entry = None
                self._cond.notify()

    def close(self, timeout_s: float = 1.0) -> None:
        with self._cond:
            self._closed = True
            self._entry = None
            self._cond.notify()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            join_thread(thread, timeout_s)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed:
                    entry = self._entry
                    if entry is None:
                        self._cond.wait()
                        continue
                    remaining = entry.check_at - time.monotonic()
                    if remaining > 0:
                        self._cond.wait(remaining)
                        continue
                    self._entry = None
                    break
                else:
                    return
            try:
                next_at = self._poll(entry)
            except Exception:
                _log.error("deadline watchdog failed", exc_info=True)
                next_at = None
            if next_at is not None:
                with self._cond:
                    if self._entry is None and not self._closed:  # not re-armed meanwhile
                        self._entry = replace(entry, check_at=next_at)


# Threads parked as orphans (a search that missed its stop, a hung fresh-eval
# helper). Once parked, their `go` has been answered (or will be by a fallback),
# so anything they print -- info lines, warnings -- would land in the middle of
# another move. `_println` drops it; logging to stderr is unaffected.
_SILENCED_THREADS: weakref.WeakSet[threading.Thread] = weakref.WeakSet()


# Set on a thread while it prints a bestmove it has claimed (`_claim_answer`).
_ANSWER_OWNER = threading.local()


class _answer_owner:  # lowercase: used like a function, `with _answer_owner():`
    def __enter__(self) -> None:
        _ANSWER_OWNER.active = True

    def __exit__(self, *_exc: object) -> None:
        _ANSWER_OWNER.active = False


def _silenced() -> bool:
    return (threading.current_thread() in _SILENCED_THREADS
            and not getattr(_ANSWER_OWNER, "active", False))


def _println(s: str) -> bool:
    """Write one UCI line; False when this thread is silenced (nothing written).

    The silence check is inside the lock: a thread silenced while another
    holds it (the watchdog printing a bestmove) cannot print after that line."""
    with _PRINT_LOCK:
        if _silenced():
            return False
        sys.stdout.write(s + "\n")
        sys.stdout.flush()
        global _PRINTS_DONE
        _PRINTS_DONE += 1
        return True


# The quit / exit path writes through `_println_bounded`: a GUI that has
# stopped draining our stdout leaves a writer blocked inside `write` holding
# `_PRINT_LOCK`, and an unbounded print there kept `quit` from ever exiting.
# `stdout_stuck` says the latest bounded print found the lock stuck (cleared by
# the next one that gets it); `_hard_exit` then skips its stdout flush. The
# `__main__` quit guard watches `stdout_progress` and `print_lock_held`.
_QUIT_PRINT_WAIT_S = 0.25
_STDOUT_STUCK = threading.Event()
_PRINTS_DONE = 0


def stdout_stuck() -> bool:
    """The latest quit/exit-path print found the print lock held past its wait."""
    return _STDOUT_STUCK.is_set()


def stdout_progress() -> int:
    """How many UCI lines have been written (a writer blocked in `write` stops it)."""
    return _PRINTS_DONE


def print_lock_held() -> bool:
    """Some thread holds the print lock right now (is writing, or blocked in
    `write`). The caller must not hold it itself."""
    if _PRINT_LOCK.acquire(blocking=False):
        _PRINT_LOCK.release()
        return False
    return True


def _println_bounded(s: str, timeout_s: float = _QUIT_PRINT_WAIT_S) -> bool:
    """`_println` for the quit / exit path only: skip the line (False) rather
    than wait more than ``timeout_s`` for the print lock -- held by a writer
    stuck in `write` -- and set `stdout_stuck`; a print that gets the lock
    clears it. Otherwise it is `_println` (the same bytes)."""
    if not _PRINT_LOCK.acquire(timeout=max(0.0, timeout_s)):
        _STDOUT_STUCK.set()
        return False
    try:
        _STDOUT_STUCK.clear()
        return _println(s)
    finally:
        _PRINT_LOCK.release()


def _emit_info_string(s: str) -> None:
    """`info string` emitter handed to search pools (root-parallel Gumbel
    per-phase lines). Runs on the search thread at phase barriers, protected
    by the same stdout lock as every other UCI line."""
    _println(f"info string {s}")


def _report_cold_shape(label: str, entry: str, rows: int) -> None:
    """`ShapeLedger` hook: a compiled batch shape first seen after warmup."""
    _println(
        f"info string WARNING first-seen batch shape after warmup: device={label} "
        f"entry={entry} batch={rows}; its compile / CUDA-graph capture ran on the "
        "search clock (please report: the warm set missed a reachable shape)"
    )


def emit_info_string_unless_silenced(s: str) -> bool:
    """Like `_emit_info_string`, but report whether the line went out.

    A parked or watchdog-answered search thread is silenced; a one-time
    announcement (a dropped GPU) from such a thread must wait for the next
    search rather than vanish."""
    if (threading.current_thread() in _SILENCED_THREADS
            and not getattr(_ANSWER_OWNER, "active", False)):
        return False
    _println(f"info string {s}")
    return True
