from __future__ import annotations

import ctypes
import os
import pty
import re
import select
import signal
import subprocess
import termios
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from typing import cast

import numpy as np

from chess_anti_engine import position as _position
from chess_anti_engine.position import Position, castling_as_two_square_move
from chess_anti_engine.stockfish.wdl import mate_to_effective_cp


# Default deadline for any single readline waiting on Stockfish stdout.
# 60s is generous enough for the slowest realistic search (~5k nodes per
# our PID config completes in <100ms; even 1M-node deep searches finish
# well under this). The ceiling exists to break a stalled subprocess /
# protocol deadlock that would otherwise hang selfplay/arena while
# holding the lock (F004).
_DEFAULT_READ_TIMEOUT_S = 60.0


def _retention_flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("retain_syzygy_on_new_game must be a bool")
    return value


def _stockfish_child_nice(current_nice: int, configured_nice: int) -> int:
    """Return the absolute child nice value without raising process priority."""
    target_nice = min(19, max(0, int(configured_nice)))
    return max(int(current_nice), target_nice)


class StockfishTimeoutError(RuntimeError):
    """Raised when Stockfish stdout doesn't deliver a line within the deadline."""


class StockfishDesyncError(RuntimeError):
    """Raised when a protocol section was abandoned and the stream is unsafe.

    A search that raises part-way (deadline expiry is the realistic one) leaves
    the engine still calculating: its ``info``/``bestmove`` lines arrive AFTER
    we stopped reading and sit in the pty buffer. The next ``search`` sends its
    own ``position``/``go`` and then reads — and the first ``bestmove`` it sees
    is the ABANDONED query's. The engine is silently one search behind from
    then on, permanently, and every result it returns is a real Stockfish
    search of the WRONG position. That failure is invisible downstream: the
    label's own legality mask, node count and depth are all computed by the
    caller or by the engine's genuine work, so it reads as a sane label.

    So an abandoned protocol section poisons the engine: every later protocol
    call raises this instead of returning a stale result. Callers must replace
    the engine (``StockfishPool`` does this automatically). Wrong-and-silent is
    downgraded to absent-and-loud, which is the only safe direction here.
    """


# ── audit R2: making an engine reapable ──────────────────────────────────────
#
# A Stockfish child used to be unfindable once orphaned. It is spawned without a
# process group, so a group kill could not reach it; its cmdline is the bare
# binary path (`/…/publish/stockfish` — no module name, no `--trial-id`), so
# `terminate_matching_processes` could never match it whatever `reap_terms` it
# was given; and the only thing that closed it was `_cleanup`, reachable solely
# through a `finally` that `os._exit` and SIGKILL both skip. An orphan therefore
# survived until reboot holding ~2.6 GB RSS, 8 per worker.

#: Environment stamped on every engine so an orphan is identifiable.
#: ⚑ ENV, NOT ANCESTRY. The case that matters is precisely the one where the
#: parent is gone — an orphan is reparented to init, so ppid/pgid tell you
#: nothing, while `/proc/<pid>/environ` is fixed at exec and survives. Same
#: reason the cmdline cannot be used: it is the engine binary's, not ours.
CAE_ENGINE_MARKER_ENV = "CAE_ENGINE_OWNER"


def _child_env() -> dict[str, str]:
    """Engine environment: inherit ours, plus the ownership marker.

    The marker value identifies the OWNING PROCESS, not the trial: a box can run
    several trials and several workers, and a reaper must be able to clean up
    after one dead worker without killing a live worker's engines.
    """
    env = dict(os.environ)
    env[CAE_ENGINE_MARKER_ENV] = f"{os.getpid()}"
    return env


def _load_prctl() -> Callable[..., int] | None:
    """Resolve ``prctl`` at IMPORT time — the LIBRARY *and* the SYMBOL.

    ⚑ `_child_reap_guard` runs after `fork()` in a process that may have been
    multi-threaded a moment earlier, where only async-signal-safe work is
    legal. Loader work is not: `dlopen`/`dlsym` take the loader lock, and a lock
    held by another thread at the instant of the fork is inherited HELD by a
    child that can never release it — the spawn then hangs forever, a worse
    failure than the orphan this is all for.

    Loading the library is only half of that. `ctypes.CDLL.__getattr__` resolves
    a symbol LAZILY on first attribute access and caches it on the instance, so
    reaching for `libc.prctl` inside the guard would do the `dlsym` in the child
    — and
    because the cache then lives in the child, the parent's copy never warms and
    it would happen on EVERY spawn, forever. Touching the attribute here binds
    it in the parent once; the guard is then a call through a resolved pointer.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None  # not glibc, or not Linux; the guard degrades to a no-op
    try:
        return libc.prctl  # the dlsym happens HERE, pre-fork
    except AttributeError:
        return None


_PRCTL = _load_prctl()


def _child_reap_guard(expected_parent: int) -> None:
    """Run IN THE CHILD between fork and exec: die when the parent dies.

    ``PR_SET_PDEATHSIG`` (Linux, prctl option 1) asks the kernel to signal this
    process when its parent goes away. That is what covers the exits no
    ``finally`` can: SIGKILL, and the ``os._exit`` both hang watchdogs use.

    ⚑ PDEATHSIG IS THREAD-SCOPED. It fires when the parent *thread* that forked
    exits, not when the parent process does. `StockfishPool._replace_engine`
    can spawn from a `ThreadPoolExecutor` thread, so this would be a live hazard
    — an engine killed mid-run — if those threads were short-lived. They are
    not: `ThreadPoolExecutor` does not retire idle workers, so a pool thread
    lives until `close()`, by which point the engine is being torn down anyway.
    Recorded rather than left implicit, because a future switch to an executor
    with an idle timeout would turn this into a mysterious mid-run engine death.

    ``expected_parent`` is the spawning process's pid, captured BEFORE the fork,
    and the re-check compares against it. Comparing against a `getppid()` read
    inside the child instead would close only half the race: if the parent died
    before that first read, the value is already 1, the comparison can never
    differ, and the child happily arms PDEATHSIG against init and lives forever
    — the exact orphan this exists to prevent.

    Best-effort by design: raising here fails the spawn, so nothing in this
    function may throw. A platform without prctl simply keeps the pre-existing
    behaviour, and the env marker still makes the child findable.
    """
    if _PRCTL is None:
        return
    try:
        _PRCTL(1, signal.SIGKILL, 0, 0, 0)  # 1 == PR_SET_PDEATHSIG
        if os.getppid() != expected_parent:
            # Reparented already: PDEATHSIG was armed against the wrong parent
            # and will never fire. Exit rather than become the orphan.
            os._exit(0)
    except Exception:
        pass


@dataclass
class StockfishPV:
    move_uci: str
    wdl: np.ndarray | None  # (3,) float32 or None
    cp: int | None = None    # raw centipawn score (None if mate-only / unknown)
    mate: int | None = None  # raw mate-in-N (None if cp / unknown)
    # ``depth`` of the info line this row's score was read from. Rows of one
    # search can differ: a node-limited search that stops inside an iteration
    # reports the lines it has not yet re-searched at the previous depth, with
    # their previous score.
    depth: int | None = None


@dataclass
class StockfishResult:
    bestmove_uci: str
    wdl: np.ndarray | None  # (3,) float32 or None (PV1)
    pvs: list[StockfishPV]
    cp: int | None = None    # PV1 raw centipawn score
    mate: int | None = None  # PV1 raw mate-in-N
    # ``nodes`` of the LAST info line printed, a lower bound on the nodes
    # searched: Stockfish does not print its final info line after an aborted
    # search whose best score is a mate or tablebase loss, so the count stops
    # at the last line it did print.
    nodes: int | None = None
    depth: int | None = None  # deepest ``depth`` printed


def _normalize_wdl_counts(counts: tuple[int, int, int] | None) -> np.ndarray | None:
    if counts is None:
        return None
    vec = np.asarray(counts, dtype=np.float32)
    total = float(vec.sum())
    return vec / total if total > 0.0 else None


def _parse_info_fields(
    parts: list[str],
) -> tuple[
    int | None,
    int | None,
    int | None,
    int | None,
    int | None,
    tuple[int, int, int] | None,
    str | None,
]:
    """Parse the UCI fields selfplay retains with one token scan.

    WDL stays as integer permille counts. Search normalizes only the final
    retained line for each MultiPV rank instead of allocating a NumPy vector
    at every intermediate depth.
    """
    mpv = nodes = depth = cp = mate = None
    wdl_counts: tuple[int, int, int] | None = None
    pv_move = None
    idx = 0
    n_parts = len(parts)
    while idx < n_parts:
        token = parts[idx]
        if token == "string":
            break
        try:
            if token == "multipv" and idx + 1 < n_parts:
                mpv = int(parts[idx + 1])
                idx += 2
                continue
            if token == "nodes" and idx + 1 < n_parts:
                nodes = int(parts[idx + 1])
                idx += 2
                continue
            if token == "depth" and idx + 1 < n_parts:
                depth = int(parts[idx + 1])
                idx += 2
                continue
            if token == "score" and idx + 2 < n_parts:
                score_kind = parts[idx + 1]
                score_arg = int(parts[idx + 2])
                if score_kind == "cp":
                    cp = score_arg
                elif score_kind == "mate":
                    mate = score_arg
                idx += 3
                continue
            if token == "wdl" and idx + 3 < n_parts:
                wdl_counts = (
                    int(parts[idx + 1]),
                    int(parts[idx + 2]),
                    int(parts[idx + 3]),
                )
                idx += 4
                continue
            if token == "pv" and idx + 1 < n_parts:
                pv_move = parts[idx + 1]
                break
        except ValueError:
            # Preserve the tolerant legacy parser: one malformed optional
            # field does not discard other usable fields on the info line.
            pass
        idx += 1
    return mpv, nodes, depth, cp, mate, wdl_counts, pv_move


@dataclass
class _SearchInfoAccumulator:
    """Latest UCI search fields, retaining raw WDL until final materialization."""

    wdl_pv1_counts: tuple[int, int, int] | None = None
    cp_pv1: int | None = None
    mate_pv1: int | None = None
    nodes_seen: int | None = None
    depth_seen: int | None = None
    pvs: dict[
        int,
        tuple[str, tuple[int, int, int] | None, int | None, int | None],
    ] = field(default_factory=dict)
    # Rank is mutable between snapshots; exact evidence belongs to the move.
    _exact_pvs: dict[
        str,
        tuple[str, tuple[int, int, int] | None, int | None, int | None],
    ] = field(default_factory=dict, init=False, repr=False)
    # The depth of the line each ``_exact_pvs`` entry was read from.
    _exact_depth: dict[str, int | None] = field(default_factory=dict, init=False, repr=False)
    # The exact tuple the scalar (cp_pv1/mate_pv1) was read from. Its row is
    # never clamped below, so a healthy row 0 keeps matching the scalar that
    # the value label and the eval/PV orphan detector read.
    _scalar_exact: (
        tuple[str, tuple[int, int, int] | None, int | None, int | None] | None
    ) = field(default=None, init=False, repr=False)

    def _clamp_to_bound(
        self, move: str, kind: str,
        bound: tuple[str, tuple[int, int, int] | None, int | None, int | None],
        depth: int | None,
    ) -> None:
        """Project ``move``'s kept exact score onto a newer contradicting bound.

        ``upperbound v`` says the move is now at most v; ``lowerbound v`` at
        least v. A kept exact score on the wrong side of v is stale evidence
        the deeper search has already ruled out, so it is replaced by the
        bound line itself (v and that line's WDL): the closest value that is
        consistent with both. Dropping the move instead would give a fail-high
        move, often SF's new best, zero policy mass and lose it from the
        max-based sf_p0_regret vector. The row the scalar came from is left
        alone (see ``_scalar_exact``); a move with no exact evidence is not
        emitted at all, as before.
        """
        previous = self._exact_pvs.get(move)
        if previous is None or previous == self._scalar_exact:
            return
        if bound[2] is None and bound[3] is None:
            return
        if previous[2] is None and previous[3] is None:
            return

        def rank(entry: tuple[str, tuple[int, int, int] | None, int | None, int | None]) -> float:
            mate = entry[3]
            return mate_to_effective_cp(mate) if mate is not None else float(entry[2] or 0)

        kept, edge = rank(previous), rank(bound)
        if (kind == "upperbound" and kept > edge) or (kind == "lowerbound" and kept < edge):
            self._exact_pvs[move] = bound
            self._exact_depth[move] = depth

    def consume(self, parts: list[str]) -> None:
        # The string field consumes the rest of the line as opaque debug text.
        try:
            string_index = parts.index("string")
        except ValueError:
            pass
        else:
            parts = parts[:string_index]
        mpv_val, nodes, depth, cp, mate, wdl_counts, pv_move = _parse_info_fields(parts)
        mpv = mpv_val or 1
        if nodes is not None:
            self.nodes_seen = nodes
        if depth is not None:
            self.depth_seen = max(self.depth_seen or 0, depth)
        # `score cp|mate N lowerbound|upperbound` is the aspiration window
        # edge, not an exact value. A node-limited search can end on that
        # line; keeping it would replace the last exact snapshot the logistic
        # value and policy targets read. Nodes and depth still advance.
        if "lowerbound" in parts or "upperbound" in parts:
            if pv_move is not None:
                # A reranked bound must not leave the previous move at this
                # rank. Reuse only this move's own earlier exact evidence,
                # clamped to the bound when the two contradict.
                self.pvs.pop(mpv, None)
                self._clamp_to_bound(
                    pv_move, "lowerbound" if "lowerbound" in parts else "upperbound",
                    (pv_move, wdl_counts, cp, mate), depth,
                )
                previous = self._exact_pvs.get(pv_move)
                if previous is not None:
                    self.pvs[mpv] = previous
            return
        if mpv == 1:
            if wdl_counts is not None:
                self.wdl_pv1_counts = wdl_counts
            if cp is not None:
                self.cp_pv1 = cp
                self.mate_pv1 = None
            if mate is not None:
                self.mate_pv1 = mate
                self.cp_pv1 = None
        if pv_move is not None:
            exact = (pv_move, wdl_counts, cp, mate)
            self.pvs[mpv] = exact
            self._exact_pvs[pv_move] = exact
            self._exact_depth[pv_move] = depth
            if mpv == 1:
                self._scalar_exact = exact

    def result(self, bestmove: str | None) -> StockfishResult:
        pv_list = []
        seen = set()
        for k in sorted(self.pvs):
            move = self.pvs[k][0]
            if move in seen:
                continue
            seen.add(move)
            exact = self._exact_pvs.get(move, self.pvs[k])
            pv_list.append(StockfishPV(
                move_uci=move,
                wdl=_normalize_wdl_counts(exact[1]),
                cp=exact[2],
                mate=exact[3],
                depth=self._exact_depth.get(move),
            ))
        return StockfishResult(
            bestmove_uci=bestmove or "0000",
            wdl=_normalize_wdl_counts(self.wdl_pv1_counts),
            pvs=pv_list,
            cp=self.cp_pv1,
            mate=self.mate_pv1,
            nodes=self.nodes_seen,
            depth=self.depth_seen,
        )


#: One UCI long-algebraic move: from-square, to-square, optional promotion.
#: Deliberately does NOT admit the null move ``0000``. "Search only the null
#: move" is not a meaningful restriction, and ``0000`` is exactly what
#: ``StockfishResult.bestmove_uci`` falls back to when a search produced no
#: move — so a caller feeding one search's bestmove into the next search's
#: ``searchmoves`` would otherwise turn a missing move into a silent
#: full-width search.
# ⚑ `\Z`, NOT `$`. In Python `$` also matches immediately BEFORE a trailing
# newline, so `"e2e4\n"` would pass this gate and reach `_send` — which appends
# its own newline, splitting one command into two and desyncing the engine. That
# raise happens INSIDE `_protocol_section`, which poisons the process and makes
# StockfishPool throw it away: exactly the restart this validation exists to
# prevent. `\Z` matches only at the true end of the string.
_UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?\Z")


# ── The FEN and move reading these checks share ─────────────────────────────
#
# Both checks read the position with the engine's own `Position` (native move
# generator, no python-chess). They used to read it with python-chess's
# ``Board(fen)``, and `_pychess_fen` first rewrites the spellings python-chess
# took that `Position.from_fen` refuses, so both checks accept, refuse and
# print what they did before (tests/test_stockfish_uci_native_check.py keeps
# the python-chess definitions as its oracle):
#
# * the castling field: python-chess took up to two White then up to two Black
#   letters from ``KQA-H`` / ``kqa-h`` in any order and repeated (``QK``,
#   ``KK``, Shredder ``HAha``). In standard chess only a corner rook's right
#   ever counts, and a right whose king and corner rook are not both at home is
#   printed nowhere and makes the position invalid (BAD_CASTLING_RIGHTS).
#   K / Q / k / q keep `Position`'s reading, which is python-chess's; H / A /
#   h / a are their corner's right when that rook and the king are home, else
#   an invalid right; a B-G file letter is always an invalid right.
# * the two counters: python-chess read them with ``int()``, so ``+1``, ``1_0``
#   and non-ASCII digits count; they are written back as plain digits.
# * the placement: the crazyhouse promoted-piece marker ``~`` after a piece
#   other than a king (which changes nothing in standard chess) is dropped, and
#   a non-ASCII letter python-chess read as a piece (U+212A KELVIN SIGN, a
#   king) becomes that piece's letter.
#
# * en passant: python-chess generated a capture onto a FEN's empty
#   en-passant square whatever stood behind it (no pawn, a piece, a king) and
#   judged it with its own rules there; every en-passant capture is decided by
#   `_pychess_ep_captures`, which repeats those rules, and both checks print
#   the en-passant square as python-chess did (`_pychess_printed_fen`).
#
# What still differs: a king marked promoted (``K~``) is refused as an
# unreadable FEN (python-chess then stopped treating that king as the king);
# the searchmoves legality check is skipped, as for an unreadable FEN, when a
# side does not have exactly one king (python-chess then checked the moves
# without the king-safety rule); and on positions python-chess itself called
# invalid -- a pawn on its own back rank, the side not to move in check -- the
# moves its generator still allowed there (that pawn's double push, capturing
# the king) are refused as illegal. Minor: a string is the only FEN type
# taken (python-chess read ``None`` as an empty board); a same-square token
# raises a plain ``ValueError`` with python-chess's text, not its
# ``InvalidMoveError`` subclass; and with the interpreter's integer-digit limit
# raised, a counter longer than 4,300 digits is refused here.

_PYCHESS_CASTLING_RE = re.compile(r"(?:-|[KQA-H]{0,2}[kqa-h]{0,2})\Z")
# File letter -> (right letter, rook corner square, king home square).
_FILE_RIGHT = {"H": ("K", 7, 4), "A": ("Q", 0, 4), "h": ("k", 63, 60), "a": ("q", 56, 60)}


def _pychess_counter(text: str) -> str:
    """A clock field as python-chess's ``int()`` read it, in plain digits."""
    value = int(text)  # ValueError: python-chess refused it too
    if value < 0:
        raise ValueError(f"negative counter {text!r}")
    return str(value)


def _pychess_placement(placement: str) -> str:
    """The placement field with python-chess's ``~`` markers dropped and its
    non-ASCII piece letters made ASCII (see the block above)."""
    out: list[str] = []
    after_piece = ""  # the piece letter just read, until anything else follows
    for ch in placement:
        if ch == "~":
            if after_piece not in ("P", "N", "B", "R", "Q", "p", "n", "b", "r", "q"):
                # After a king: python-chess's promoted king (unsupported
                # here); after no piece: python-chess refused it too.
                raise ValueError(f"unsupported '~' marker in placement {placement!r}")
            after_piece = ""
            continue
        if not ch.isascii() and ch.lower() in ("p", "n", "b", "r", "q", "k"):
            ch = ch.lower().upper() if ch.isupper() else ch.lower()
        after_piece = ch if ch.lower() in ("p", "n", "b", "r", "q", "k") else ""
        out.append(ch)
    return "".join(out)


def _pychess_fen(fen: str) -> tuple[Position, bool]:
    """``fen`` read as python-chess's ``Board(fen)`` read it: the position, and
    whether its castling field named a right python-chess stored as invalid
    (see the block above). Raises ``ValueError`` where python-chess raised, and
    on the one spelling python-chess took that this reader does not."""
    fields = fen.split()
    bad_right = False
    if not fields:
        raise ValueError("empty fen")
    if len(fields) > 6:
        raise ValueError(f"fen has more than six fields: {fen!r}")
    fields[0] = _pychess_placement(fields[0])
    for i in (4, 5):
        if len(fields) > i:
            fields[i] = _pychess_counter(fields[i])
    if len(fields) > 2 and fields[2] != "-":
        field = fields[2]
        if _PYCHESS_CASTLING_RE.match(field) is None:
            raise ValueError(f"invalid castling field in fen: {fen!r}")
        placement = _position.from_fen(" ".join(fields[:2]))
        rights: set[str] = set()
        for letter in field:
            if letter in "KQkq":
                rights.add(letter)
            elif letter in _FILE_RIGHT:
                right, rook_square, king_square = _FILE_RIGHT[letter]
                rook, king = ("R", "K") if letter.isupper() else ("r", "k")
                if placement.piece_at(rook_square) == rook and placement.piece_at(king_square) == king:
                    rights.add(right)
                else:
                    bad_right = True
            else:  # B-G / b-g: an inner file, never a standard right
                bad_right = True
        fields[2] = "".join(r for r in "KQkq" if r in rights) or "-"
    return _position.from_fen(" ".join(fields)), bad_right


_SQUARE_INDEX = {f + r: (int(r) - 1) * 8 + "abcdefgh".index(f) for f in "abcdefgh" for r in "12345678"}
_KNIGHT_STEPS = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
_KING_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_ROOK_STEPS = _KING_STEPS[:4]
_BISHOP_STEPS = _KING_STEPS[4:]


def _on_board(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def _between(a: int, b: int) -> set[int]:
    """The squares strictly between two squares on one line (python-chess's
    ``between``); empty when they share no line."""
    df, dr = b % 8 - a % 8, b // 8 - a // 8
    if not (df == 0 or dr == 0 or abs(df) == abs(dr)):
        return set()
    step_f, step_r = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
    out: set[int] = set()
    file, rank = a % 8 + step_f, a // 8 + step_r
    while (file, rank) != (b % 8, b // 8):
        out.add(rank * 8 + file)
        file, rank = file + step_f, rank + step_r
    return out


def _pychess_checkers(position: Position, king: int, theirs: Callable[[str | None], bool]) -> list[int]:
    """python-chess's ``attackers_mask(not turn, king)``: the opposing pieces
    attacking ``king`` with the board's real occupancy."""
    kf, kr = king % 8, king // 8
    out: list[int] = []
    for steps, kinds in ((_ROOK_STEPS, "rq"), (_BISHOP_STEPS, "bq")):
        for df, dr in steps:
            file, rank = kf + df, kr + dr
            while _on_board(file, rank):
                piece = position.piece_at(rank * 8 + file)
                if piece is not None:
                    if theirs(piece) and piece.lower() in kinds:
                        out.append(rank * 8 + file)
                    break
                file, rank = file + df, rank + dr
    pawn_dr = 1 if position.turn else -1  # an opposing pawn attacks from ahead
    for steps, kind in ((_KNIGHT_STEPS, "n"), (_KING_STEPS, "k"), (((-1, pawn_dr), (1, pawn_dr)), "p")):
        for df, dr in steps:
            if _on_board(kf + df, kr + dr):
                piece = position.piece_at((kr + dr) * 8 + kf + df)
                if piece is not None and theirs(piece) and piece.lower() == kind:
                    out.append((kr + dr) * 8 + kf + df)
    return out


def _pychess_ep_legal(position: Position, capturer: int) -> bool:
    """python-chess's ``not board.is_into_check(move)`` for the en-passant
    capture from ``capturer``, read from the native board's pieces.

    python-chess decided this for an en-passant square with no pawn behind
    it too, where the native generator has no capture to test, and its
    reading there depends on whatever does stand behind it (an opposing
    slider there still counts as giving check across the rank). So every
    en-passant capture is decided here, the python-chess way:

    * the king is the highest-numbered own king; with none the move is legal;
    * in check from two pieces it is illegal; from one, legal only when the
      en-passant square is between that piece and the king or the piece
      stands behind the en-passant square (``_generate_evasions``);
    * the capturer, when pinned on the first line it shares with the king,
      must land on the pinning line (``pin_mask``);
    * and with the captured square and the capturer emptied and the
      en-passant square filled, no opposing rook or queen may see the king
      along its rank, nor bishop or queen along a diagonal, counting one that
      stands on the emptied square (``_ep_skewered``)."""
    white = position.turn
    own_king = "K" if white else "k"
    kings = [sq for sq in range(64) if position.piece_at(sq) == own_king]
    if not kings:
        return True
    king = max(kings)

    def theirs(piece: str | None) -> bool:
        return piece is not None and (piece.islower() if white else piece.isupper())

    ep = cast("int", position.ep_square)
    landing = ep - 8 if white else ep + 8
    checkers = _pychess_checkers(position, king, theirs)
    if len(checkers) > 1:
        return False
    if checkers and not (ep in _between(king, checkers[0]) or checkers[0] == landing):
        return False
    kf, kr, cf, cr = king % 8, king // 8, capturer % 8, capturer // 8
    if (kf == cf or kr == cr or abs(kf - cf) == abs(kr - cr)) and all(
        position.piece_at(sq) is None for sq in _between(king, capturer)
    ):
        # Pinned: the first piece past the capturer, on its line from the
        # king, is an opposing slider moving along that line.
        kinds = "rq" if kf == cf or kr == cr else "bq"
        step_f, step_r = (cf > kf) - (cf < kf), (cr > kr) - (cr < kr)
        file, rank = cf + step_f, cr + step_r
        while _on_board(file, rank):
            piece = position.piece_at(rank * 8 + file)
            if piece is not None:
                ef, er = ep % 8, ep // 8
                off_line = (cf - kf) * (er - kr) != (cr - kr) * (ef - kf)
                if theirs(piece) and piece.lower() in kinds and off_line:
                    return False
                break
            file, rank = file + step_f, rank + step_r
    for steps, kinds in ((_ROOK_STEPS[:2], "rq"), (_BISHOP_STEPS, "bq")):
        for df, dr in steps:
            file, rank = kf + df, kr + dr
            while _on_board(file, rank):
                square = rank * 8 + file
                piece = position.piece_at(square)
                if theirs(piece) and cast("str", piece).lower() in kinds:
                    return False
                if square == ep or (piece is not None and square not in (landing, capturer)):
                    break
                file, rank = file + df, rank + dr
    return True


def _pychess_ep_captures(position: Position) -> list[str]:
    """The en-passant captures python-chess allowed (``generate_legal_ep``):
    from each own pawn on the capturing rank beside a set, empty en-passant
    square, whatever stands behind it, legal by `_pychess_ep_legal`."""
    ep = position.ep_square
    if not ep or position.piece_at(ep) is not None:
        return []
    white = position.turn
    rank = ep // 8 - (1 if white else -1)
    if rank != (4 if white else 3):
        return []
    pawn = "P" if white else "p"
    target = _position.square_name(ep)
    return [_position.square_name(rank * 8 + f) + target for f in (ep % 8 - 1, ep % 8 + 1)
            if 0 <= f < 8 and position.piece_at(rank * 8 + f) == pawn
            and _pychess_ep_legal(position, rank * 8 + f)]


def _pychess_printed_fen(position: Position) -> str:
    """``position`` as python-chess's ``Board.fen()`` printed it: the
    en-passant square only when a capture onto it is legal there by
    `_pychess_ep_captures`."""
    fields = position.fen(en_passant="fen").split()
    if fields[3] != "-" and not _pychess_ep_captures(position):
        fields[3] = "-"
    return " ".join(fields)


def _legal_uci(position: Position, token: str) -> str | None:
    """``token`` as the legal move python-chess's ``board.is_legal(Move.from_uci(
    token))`` accepted -- king-takes-own-rook castling (``e1h1``) as the
    castle, an en-passant capture as `_pychess_ep_captures` decides it -- or
    None when it is not legal here. ``token`` has passed ``_UCI_MOVE_RE``; one
    naming the same square twice raises ``ValueError`` with python-chess's
    ``Move.from_uci`` text."""
    if token[0:2] == token[2:4]:
        raise ValueError(f"invalid uci (use 0000 for null moves): {token!r}")
    ep = position.ep_square
    if ep and token[2:4] == _position.square_name(ep) and len(token) == 4:
        captures = _pychess_ep_captures(position)
        if token in captures:
            return token
        pawn = "P" if position.turn else "p"
        diagonal = abs(ord(token[0]) - ord(token[2])) == 1
        if diagonal and position.piece_at(ep) is None and position.piece_at(_SQUARE_INDEX[token[0:2]]) == pawn:
            return None  # a pawn's diagonal step onto an empty square: only en passant
    legal = position.legal_moves()
    if token in legal:
        return token
    castle = castling_as_two_square_move(position, token)
    if castle in legal:
        return castle
    return None


def _validated_searchmoves(fen: str, searchmoves: Sequence[str]) -> list[str]:
    """Return ``searchmoves`` as UCI tokens, or raise ``ValueError``.

    Two checks, and they are deliberately not the same kind of check:

    * **Syntax — always runs.** A token that is not well-formed UCI long
      algebraic is rejected. This is protocol safety rather than chess: the
      tokens are concatenated into the ``go`` line, so anything else could
      inject a UCI keyword (or, without the anchored regex, a newline) into a
      command the engine then misreads.
    * **Legality against ``fen`` — runs when the FEN is readable.** This one is
      a judgement call, so: we DO check it. Stockfish silently ignores a root
      move that is not legal in the position, and a ``searchmoves`` list whose
      entries are ALL ignored widens the search back to every root move with no
      error anywhere — the caller gets a full-width search and believes it got a
      restricted one. That is precisely the "accepted and then silently ignored"
      failure this driver must not have, and it is the same reason we refuse to
      drop malformed tokens. The cost is one `Position` plus a legality
      test per move, paid only on the restricted path; a search is orders of
      magnitude more expensive, and the default path pays nothing because this
      function is never called for it.

    ⚑ The legality half is SKIPPED when the FEN cannot be read (`_pychess_fen`).
    ``search`` passes the FEN to the engine verbatim and the ENGINE is its
    authority: the two parsers genuinely disagree — python-chess (whose reading
    `_pychess_fen` keeps) raises on a non-numeric move clock where Stockfish's
    stream extraction leaves it at 0 and searches the position anyway — and
    making those FENs newly unsearchable the moment a caller restricts the root
    would invent a failure mode that has nothing to do with move legality.
    Syntax still holds in that case, so the ``go`` line is still well formed.
    Legality is also skipped when a side does not have exactly one king, which
    the move generator needs (python-chess checked those without king safety).

    ⚑ Standard chess only. Under ``UCI_Chess960`` a castling move is encoded
    king-takes-rook (``e1h1``); here that string means the standard castle,
    as it did to python-chess in standard mode. The driver never sets that
    option, so no legitimate caller can hit it today.
    """
    tokens = [str(move) for move in searchmoves]
    for token in tokens:
        if not _UCI_MOVE_RE.match(token):
            raise ValueError(
                f"searchmoves contains a malformed UCI move: {token!r} "
                "(expected long algebraic, e.g. 'e2e4' or 'e7e8q')",
            )
    try:
        position, _bad_right = _pychess_fen(fen)
    except ValueError:
        return tokens
    if position.king_counts() != (1, 1):
        for token in tokens:  # python-chess's `Move.from_uci` still ran
            if token[0:2] == token[2:4]:
                raise ValueError(f"invalid uci (use 0000 for null moves): {token!r}")
        return tokens
    for token in tokens:
        if _legal_uci(position, token) is None:
            raise ValueError(
                f"searchmoves contains a move that is not legal in this "
                f"position: {token!r} (fen {fen!r})",
            )
    return tokens


def _validated_position_history(
    fen: str, *, root_fen: object, root_moves: object,
) -> tuple[str, tuple[str, ...]] | None:
    """Snapshot an optional legal history before queueing or protocol I/O.

    The legacy bare-FEN path deliberately does not parse or rewrite ``fen``.
    History callers must supply BOTH fields, including an explicit empty move
    sequence when the requested position is the root itself.
    """
    if root_fen is None and root_moves is None:
        return None
    if root_fen is None or root_moves is None:
        raise ValueError("history requires both root_fen and root_moves")
    if (
        not isinstance(root_fen, str)
        or not isinstance(root_moves, Sequence)
        or isinstance(root_moves, (str, bytes))
    ):
        raise ValueError("history requires a FEN string and a sequence of UCI strings")
    snapshot = tuple(root_moves)
    # Non-string tokens are refused by the loop below, in order, exactly as
    # before; they only must not reach the cache key (a list is unhashable).
    cacheable = all(isinstance(token, str) for token in snapshot)
    try:
        requested, _requested_bad_right = _pychess_fen(fen)
        cached = _validated_prefix(root_fen, cast("tuple[str, ...]", snapshot)) if cacheable else None
        if cached is None:
            board, root_bad_right = _pychess_fen(root_fen)
        else:
            board, root_bad_right = cached[1], False
    except ValueError as exc:
        raise ValueError("history requires valid root and requested FENs") from exc
    if cached is None:
        if root_bad_right or not board.is_valid():
            raise ValueError("history root is not a valid standard-chess position")
        # Canonicalize the root so whitespace cannot inject protocol commands;
        # retain even a non-capturable EP square when the root explicitly has one.
        root = board.fen(en_passant="fen")
        done = 0
    else:
        root, _board, done = cached
    for token in snapshot[done:]:
        if not isinstance(token, str) or not _UCI_MOVE_RE.fullmatch(token):
            raise ValueError(f"history contains a malformed UCI move: {token!r}")
        move = _legal_uci(board, token)
        if move is None:
            raise ValueError(f"history contains an illegal move: {token!r}")
        board.push(move)
    validated = cast("tuple[str, ...]", snapshot)  # every token passed the loop
    _remember_validated_prefix(root_fen, validated, root, board)
    # Include both clocks, castling, turn and legal EP state. Match the same
    # canonical FEN convention used by live Board.fen() callers; an EP square
    # omitted by that convention does not discard the supplied history.
    # Both sides as python-chess printed them: an en-passant square only when
    # a capture onto it is legal by python-chess's rules (`_pychess_ep_captures`).
    if _pychess_printed_fen(board) != _pychess_printed_fen(requested):
        raise ValueError("history does not reproduce the requested final FEN")
    return root, validated


# Successfully validated (root_fen, moves) prefixes -> (canonical root, board).
# The same game history is validated twice per Stockfish query (pool.submit on
# the caller's thread, then StockfishUCI.search on the engine's thread), and
# every later query of that game extends it by a ply or two; each validation
# used to replay the whole game with legality checks. Only
# histories whose every move already passed the checks above are stored, and a
# hit resumes those exact checks at the first move it does not cover, so the
# accepted set and every error are unchanged. Bounded LRU, shared by threads.
# Cached positions are copied WITHOUT their history: validation only needs the
# current position (legality, push, and the final FEN with its clocks, castling,
# turn and EP square, all position state), never pop() or repetition, and a
# history copy is O(game length) per label.
_PREFIX_CACHE_MAX = 1024
_PREFIX_LOOKBACK = 8
_prefix_cache: OrderedDict[tuple[str, tuple[str, ...]], tuple[str, Position]] = OrderedDict()
_prefix_lock = threading.Lock()


def _validated_prefix(
    root_fen: str, moves: tuple[str, ...],
) -> tuple[str, Position, int] | None:
    """Longest cached validated prefix of ``moves`` (within the look-back)."""
    with _prefix_lock:
        for n in range(len(moves), max(-1, len(moves) - _PREFIX_LOOKBACK - 1), -1):
            key = (root_fen, moves[:n])
            hit = _prefix_cache.get(key)
            if hit is not None:
                _prefix_cache.move_to_end(key)
                root, board = hit
                return root, board.copy(history=False), n
    return None


def _remember_validated_prefix(
    root_fen: str, moves: tuple[str, ...], root: str, board: Position,
) -> None:
    key = (root_fen, moves)
    with _prefix_lock:
        _prefix_cache[key] = (root, board.copy(history=False))
        _prefix_cache.move_to_end(key)
        while len(_prefix_cache) > _PREFIX_CACHE_MAX:
            _prefix_cache.popitem(last=False)


class StockfishUCI:
    # Class-level default so the guard holds for an instance built without
    # __init__ (tests drive the parser through object.__new__).
    #
    # This one default FAILS OPEN, which is the inverse of the absent-and-loud
    # principle the rest of this class is built on, and that asymmetry is worth
    # stating rather than hiding. It is safe only because of what "unknown
    # state" can mean HERE: __init__ sets the instance attribute before the
    # process is spawned, so any object still reading the class default has
    # never owned a Stockfish process and therefore has no abandoned output to
    # inherit. Failing closed would not protect a real engine; it would only
    # make every test double permanently unusable. If a future change can leave
    # a LIVE engine on the class default, this must flip to True.
    _desynced: bool = False

    def __init__(
        self,
        path: str,
        *,
        nodes: int = 2000,
        multipv: int = 1,
        hash_mb: int | None = None,
        syzygy_path: str | None = None,
        syzygy_50_move_rule: bool | None = None,
        syzygy_probe_limit: int | None = None,
        nice: int = 0,
        threads: int = 1,
        # ⚑ `None` MEANS "the default", so a caller holding an OPTIONAL timeout
        # can pass it straight through instead of assembling a `**kwargs` dict.
        # That dict was `dict[str, float]` unpacked into a constructor whose
        # other keyword parameters are `int`, which type-checks only for as long
        # as no `int` parameter is left unfilled -- and `threads` is one. The
        # value is unchanged either way; what changes is that the call site can
        # be written with named arguments.
        read_timeout_s: float | None = None,
        retain_syzygy_on_new_game: bool = False,
    ):
        self.retain_syzygy_on_new_game = _retention_flag(retain_syzygy_on_new_game)
        self.retain_syzygy_option_sent = False
        self.path = path
        self.nodes = int(nodes)
        self.multipv = int(multipv)
        self.hash_mb = None if hash_mb is None else max(1, int(hash_mb))
        # ⚑ THE DEFAULT REPRODUCES THE PREVIOUS LITERAL EXACTLY. This class
        # always sent `setoption name Threads value 1`; the parameter only makes
        # that number nameable, and at the default the byte sequence written to
        # the engine is unchanged. Every production caller (selfplay labels, the
        # arena, the deep-SF tools) therefore keeps the engine it had.
        #
        # ⚑ AND `Threads` IS NOT A FREE KNOB ON A NODE-LIMITED SEARCH: above 1
        # the search becomes non-deterministic at a fixed `go nodes N`, because
        # the helper threads' work is not reproducible. A caller that raises it
        # is trading label reproducibility for wall time and must say so in its
        # own artifact.
        self.threads = max(1, int(threads))
        self.syzygy_path = syzygy_path or None
        if (syzygy_50_move_rule is None) != (syzygy_probe_limit is None):
            raise ValueError("Syzygy50MoveRule and SyzygyProbeLimit must be requested together")
        if syzygy_probe_limit is not None and type(syzygy_probe_limit) is not int:
            raise ValueError("SyzygyProbeLimit must be an integer")
        if syzygy_50_move_rule is not None and not self.syzygy_path:
            raise ValueError("explicit Syzygy rules require SyzygyPath")
        self.syzygy_50_move_rule = syzygy_50_move_rule
        self.syzygy_probe_limit = syzygy_probe_limit
        self.syzygy_option_capabilities: dict[str, str] = {}
        self.syzygy_ready_after_requests = False
        self.nice = min(19, max(0, int(nice)))
        self.read_timeout_s = (
            _DEFAULT_READ_TIMEOUT_S if read_timeout_s is None else float(read_timeout_s)
        )
        self._lock = threading.Lock()
        # Set by _protocol_section when a command was sent but its terminating
        # token was never consumed. Read without the lock (a single bool store)
        # so a poisoned engine is reported even while another thread holds it.
        self._desynced = False

  # Stockfish's stdout switches to block-buffered when stdin is a pipe,
  # which causes the `uci` response (~1.5 KB) to never reach us — the
  # buffer never fills, so we hang at "id name" and time out at 60s. A
  # pty makes Stockfish's stdout line-buffered like a terminal and avoids
  # the deadlock. Disable ECHO on the slave so input commands don't get
  # echoed back into our read stream.
        master_fd, slave_fd = pty.openpty()
        self._tty_fd = master_fd
        self._read_buf = b""
        try:
            try:
                attrs = termios.tcgetattr(slave_fd)
                attrs[3] &= ~termios.ECHO
                termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
                self.proc = subprocess.Popen(  # process outlives __init__ (closed in .close())
                    [self.path],
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=subprocess.DEVNULL,
                    # ⚑ AUDIT R2: BOTH of these, and neither replaces the other.
                    #
                    # `start_new_session` puts the engine in its own process group, so
                    # `close()` can kill the GROUP -- a group of one today, but the kill
                    # is then correct by construction rather than by the assumption that
                    # Stockfish never forks.
                    #
                    # It also detaches the engine from the worker's process group, which
                    # on its own would be a REGRESSION: a supervisor doing
                    # `kill -- -<worker pgid>` used to take the engines with it. The
                    # PDEATHSIG in `_child_reap_guard` is what replaces that, and it is
                    # strictly stronger -- the kernel kills the child when the parent
                    # dies for ANY reason, including SIGKILL and the `os._exit` the hang
                    # watchdogs use, neither of which runs a `finally`.
                    start_new_session=True,
                    preexec_fn=partial(  # noqa: PLW1509 - see _child_reap_guard
                        _child_reap_guard, os.getpid(),
                    ),
                    env=_child_env(),
                )
                # ⚑ Recorded now, never looked up later. `start_new_session=True` makes
                # the child a group leader, so its pgid IS its pid -- and asking
                # `os.getpgid` at close time would be asking about a pid that may have
                # been reaped and recycled. See `close()`.
                #
                # Record ownership before priority setup or the handshake can fail;
                # construction cleanup uses this same spawn-time group identity.
                self._pgid = self.proc.pid
                if self.nice > 0:
                    current_nice = os.getpriority(os.PRIO_PROCESS, self.proc.pid)
                    target_nice = _stockfish_child_nice(current_nice, self.nice)
                    if target_nice > current_nice:
                        os.setpriority(os.PRIO_PROCESS, self.proc.pid, target_nice)
            finally:
                # The parent never retains the slave, including failed spawn.
                with suppress(OSError):
                    os.close(slave_fd)
            self._send("uci")
            self._read_uci_capabilities()
            self._send("setoption name UCI_ShowWDL value true")
            self._send(f"setoption name Threads value {self.threads}")
            if self.hash_mb is not None:
                self._send(f"setoption name Hash value {self.hash_mb}")
            if self.syzygy_path:
                self._send(f"setoption name SyzygyPath value {self.syzygy_path}")
            if self.syzygy_50_move_rule is not None:
                self._send(
                    "setoption name Syzygy50MoveRule value "
                    + ("true" if self.syzygy_50_move_rule else "false")
                )
                self._send(f"setoption name SyzygyProbeLimit value {self.syzygy_probe_limit}")
            if self.multipv > 1:
                self._send(f"setoption name MultiPV value {self.multipv}")
            if self.retain_syzygy_on_new_game:
                self._send("setoption name SyzygyRetainOnNewGame value true")
                self.retain_syzygy_option_sent = True
            self._send("isready")
            self._wait_for("readyok")
            self.syzygy_ready_after_requests = self.syzygy_50_move_rule is not None
        except BaseException:
            # Construction owns every acquired resource until it returns.
            with suppress(Exception):
                if getattr(self, "proc", None) is not None:
                    self._pgid = self.proc.pid
                    self.close()
                else:
                    os.close(master_fd)
            raise

    def close(self) -> None:
        with self._lock:
            # Retire ownership before closing: the OS may immediately reuse
            # this descriptor, and a repeated close must leave its new owner alone.
            tty_fd, self._tty_fd = self._tty_fd, -1
            if tty_fd >= 0:
                try:
                    os.write(tty_fd, b"quit\n")
                except (BrokenPipeError, OSError):
                    pass  # stockfish already exited
                try:
                    os.close(tty_fd)
                except OSError:
                    pass  # already closed
            # Kill the GROUP, not just the pid: `start_new_session=True` gave
            # this engine its own group, so this cannot reach the worker or its
            # siblings, and it does reach anything the engine might have
            # spawned.
            #
            # ⚑ ONLY WHILE THE PROCESS IS UNREAPED, and using the pgid recorded
            # at SPAWN. `close()` is re-entrant by construction --
            # `StockfishPool._replace_engine`'s already-swapped branch closes an
            # engine a previous call already closed -- and `Popen.kill()`, which
            # this replaced, was unconditionally safe on a reaped process.
            # Signalling a reaped pid is not: the kernel may have recycled it,
            # so `os.getpgid(self.proc.pid)` can return a LIVE STRANGER's group
            # and the next line SIGKILLs it, as our uid, with the trainer and
            # the server in range. `poll()` is the same guard `send_signal`
            # applies, and the recorded pgid means no lookup happens at all.
            if self.proc.poll() is None:
                try:
                    os.killpg(self._pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        self.proc.kill()
                    except ProcessLookupError:
                        pass  # already exited
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass  # kill didn't finish before timeout — leave the zombie

    @property
    def desynced(self) -> bool:
        """Whether a protocol exchange was abandoned and the stream is unsafe."""
        return self._desynced

    @contextmanager
    def _protocol_section(self) -> Generator[None]:
        """Guard one send-then-read-to-terminator exchange.

        Refuses to start on a poisoned engine, and poisons the engine if the
        exchange is abandoned part-way — see ``StockfishDesyncError``.

        ``BaseException``, not ``Exception``: a ``CancelledError`` (Python 3.8+
        derives it from ``BaseException``) or a ``KeyboardInterrupt`` leaves the
        very same unread ``bestmove`` behind as a deadline expiry does.

        A raise before the first byte is written (a malformed FEN rejected by
        ``_send``) also poisons, which is stricter than strictly necessary. That
        direction is deliberate: the cost is one engine restart, and the
        alternative is reasoning per call site about how far the exchange got.
        """
        if self._desynced:
            raise StockfishDesyncError(
                "this engine abandoned an earlier protocol exchange and is one "
                "search behind; replace the process instead of reusing it",
            )
        try:
            yield
        except BaseException:
            self._desynced = True
            raise

    def set_nodes(self, nodes: int) -> None:
  # nodes are passed via `go nodes X`, so changing the attribute is sufficient.
        with self._lock:
            self.nodes = int(nodes)

    def new_game(self) -> None:
        """Clear the transposition table (`ucinewgame`) so the next search is a
        COLD, independent search — needed when re-evaluating one position at
        several node budgets, else the earlier search's hash warm-starts the
        later ones and overstates their agreement (Codex #125)."""
        with self._lock, self._protocol_section():
            self._new_game_locked()

    def _new_game_locked(self) -> None:
        """`ucinewgame` + readyok handshake; caller must hold ``self._lock``."""
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def _set_syzygy_path_locked(self, syzygy_path: str) -> None:
        if str(syzygy_path) == str(self.syzygy_path or ""):
            return
        self._send(f"setoption name SyzygyPath value {syzygy_path}")
        self._send("isready")
        self._wait_for("readyok")
        self.syzygy_path = str(syzygy_path)

    def _send(self, cmd: str) -> None:
        if "\n" in cmd or "\r" in cmd:
            # A stray newline (e.g. from a corrupted FEN) would silently
            # desync the UCI session; fail loud instead.
            raise ValueError(f"UCI command contains a newline: {cmd!r}")
        os.write(self._tty_fd, (cmd + "\n").encode("utf-8"))

    def _readline_with_deadline(self, deadline: float) -> str:
        """Blocking readline that respects ``deadline`` (monotonic seconds).

        Raises ``StockfishTimeoutError`` if no line arrives in time and
        ``RuntimeError`` if the process closed stdout. Reads from the pty
        master fd, accumulating bytes until a newline appears or the
        deadline expires (F004).
        """
        while b"\n" not in self._read_buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StockfishTimeoutError("Stockfish read deadline expired before select")
            ready, _, _ = select.select([self._tty_fd], [], [], remaining)
            if not ready:
                raise StockfishTimeoutError(
                    f"Stockfish stdout silent for {self.read_timeout_s:.1f}s"
                )
            try:
                chunk = os.read(self._tty_fd, 4096)
            except OSError as exc:
                raise RuntimeError("Stockfish process exited") from exc
            if not chunk:
                raise RuntimeError("Stockfish process exited")
            self._read_buf += chunk
        nl = self._read_buf.index(b"\n")
        line = self._read_buf[: nl + 1].decode("utf-8", errors="replace")
        self._read_buf = self._read_buf[nl + 1 :]
        return line.replace("\r\n", "\n")

    def _wait_for(self, token: str) -> None:
        deadline = time.monotonic() + self.read_timeout_s
        while True:
            line = self._readline_with_deadline(deadline)
            # uciok/readyok are standalone engine->GUI messages in the UCI
            # protocol, so require the whole line: an `info string` line that
            # merely mentions the token must not satisfy the handshake.
            if line.strip() == token:
                return

    def _read_uci_capabilities(self) -> None:
        """Read the UCI handshake and validate explicitly requested Syzygy knobs.

        An advertised option and a later ``readyok`` show capability and a
        processing barrier after our request. UCI offers no effective-value
        readback or per-option acknowledgement.
        """
        deadline = time.monotonic() + self.read_timeout_s
        found: dict[str, str] = {}
        while True:
            line = self._readline_with_deadline(deadline).strip()
            if line == "uciok":
                break
            for name in (
                "SyzygyPath", "Syzygy50MoveRule", "SyzygyProbeLimit",
                "SyzygyRetainOnNewGame",
            ):
                if line.startswith(f"option name {name} "):
                    if name in found and self.syzygy_50_move_rule is not None:
                        raise RuntimeError(f"duplicate UCI {name} option")
                    found[name] = line
        self.syzygy_option_capabilities = found
        if self.retain_syzygy_on_new_game:
            retain = found.get("SyzygyRetainOnNewGame", "")
            if re.fullmatch(
                r"option name SyzygyRetainOnNewGame type check default (?:true|false)",
                retain,
            ) is None:
                raise ValueError(
                    "engine does not advertise SyzygyRetainOnNewGame as a check option"
                )
        if self.syzygy_50_move_rule is None:
            return
        path = found.get("SyzygyPath", "")
        rule = found.get("Syzygy50MoveRule", "")
        limit = found.get("SyzygyProbeLimit", "")
        if re.fullmatch(r"option name SyzygyPath type string default .+", path) is None:
            raise RuntimeError("Stockfish does not advertise a compatible SyzygyPath")
        if re.fullmatch(r"option name Syzygy50MoveRule type check default (true|false)", rule) is None:
            raise RuntimeError("Stockfish does not advertise a compatible Syzygy50MoveRule")
        bounds = re.fullmatch(
            r"option name SyzygyProbeLimit type spin default (-?\d+) min (-?\d+) max (-?\d+)",
            limit,
        )
        requested_limit = self.syzygy_probe_limit
        if (
            bounds is None or requested_limit is None
            or not int(bounds[2]) <= requested_limit <= int(bounds[3])
        ):
            raise RuntimeError("Stockfish does not advertise SyzygyProbeLimit=6 capability")

    def search(
        self, fen: str, *, nodes: int | None = None,
        depth: int | None = None,
        syzygy_path: str | None = None,
        fresh: bool = False,
        searchmoves: Sequence[str] | None = None,
        root_fen: str | None = None,
        root_moves: Sequence[str] | None = None,
    ) -> StockfishResult:
        """Node-limited search from FEN, or DEPTH-limited when ``depth`` is given.

        Optional ``root_fen`` + ``root_moves`` sends the legal history through
        ``position fen <root> moves ...`` so Stockfish can see repetitions.
        Both are required together; an empty sequence means the root itself.
        Replay must match ``fen`` (including clocks) before any engine I/O.
        Omitting both preserves the existing bare-FEN command verbatim. This
        supplies history, not a teacher-quality or cold-TT guarantee; ``fresh``
        still separately controls the latter.

        If MultiPV>1 is enabled, we attempt to collect (move, wdl) pairs for the
        top lines so the caller can build a soft "SF policy" target distribution.

        ⚑ ``depth`` DEFAULTS TO ``None`` AND THE DEFAULT PATH IS BYTE-IDENTICAL.
        Every production caller (selfplay labels, the arena, the deep-SF tools)
        names ``nodes`` or nothing at all, and those calls still emit exactly
        ``go nodes N`` — the same trade ``threads=`` made at the constructor.
        ``depth`` emits ``go depth D`` INSTEAD, never as well: the two limits
        both terminate a search, so ``go nodes 512 depth 9`` stops at whichever
        comes first and the caller cannot tell which arm it measured. Passing
        both is therefore refused rather than silently ordered, and so is a
        non-positive depth — Stockfish clamps ``go depth 0`` up to a real
        iteration, which is a limit accepted and then quietly replaced.

        ``fresh`` clears the transposition table (``ucinewgame``) first so this
        is a COLD, independent search. Required when re-querying a position the
        engine may have just searched at a shallower budget (label escalation):
        a warm TT would let the shallow pass steer the deep one and overstate
        their agreement — the same hygiene scripts/blindspot_deepsf_gate.py
        applies between admission verdicts.

        ``searchmoves`` restricts the ROOT to those moves (UCI long algebraic,
        e.g. ``["e2e4", "d2d4"]``), so the engine spends its whole node budget
        comparing them instead of the full move list. Every token is validated —
        see ``_validated_searchmoves``; a bad one raises ``ValueError`` and is
        never dropped. With MultiPV > 1 the engine then returns at most
        ``len(searchmoves)`` PV lines, which the parser handles: it keys PVs by
        the rank the engine reports and never assumes MultiPV of them arrive.

        ⚑ ``None`` and ``[]`` both mean "no restriction" and emit exactly the
        ``go`` line this method emitted before ``searchmoves`` existed. ``[]``
        is the one soft edge here: a caller that computes a filtered move list
        which comes out empty gets a FULL-WIDTH search rather than an error.
        That is the documented contract (the production selfplay label path
        calls this method with no ``searchmoves`` on every label, and must stay
        byte-identical), so a caller that can produce an empty list is
        responsible for deciding what an empty list means before calling.
        """
        # Validate BEFORE the protocol section. `_protocol_section` poisons the
        # engine on ANY raise, including one that happens before a byte is
        # written, and `StockfishPool` then throws the process away. A caller's
        # typo must not cost a Stockfish restart, and nothing has been sent yet
        # at this point, so there is nothing to desync.
        history = _validated_position_history(
            fen, root_fen=root_fen, root_moves=root_moves,
        )
        if depth is not None:
            if nodes is not None:
                raise ValueError(
                    f"search() was given both nodes={nodes!r} and "
                    f"depth={depth!r}; a search has ONE limit, and sending both "
                    "would stop at whichever fired first with no way to tell "
                    "which one the result was measured under",
                )
            if int(depth) <= 0:
                raise ValueError(
                    f"search() was given depth={depth!r}; a depth limit must be "
                    "positive, and Stockfish silently searches a real iteration "
                    "for a non-positive one",
                )
        move_tokens = (
            _validated_searchmoves(fen, searchmoves) if searchmoves else []
        )
        with self._lock, self._protocol_section():
            if fresh:
                self._new_game_locked()
            if syzygy_path is not None:
                self._set_syzygy_path_locked(str(syzygy_path))
            if history is None:
                self._send(f"position fen {fen}")
            else:
                root, moves = history
                suffix = f" moves {' '.join(moves)}" if moves else ""
                self._send(f"position fen {root}{suffix}")
            if depth is None:
                n = int(self.nodes) if nodes is None else int(nodes)
                go_cmd = f"go nodes {n}"
            else:
                # ⚑ `self.nodes` is NOT consulted here. It is the default for a
                # node-limited search, and folding it in as a second `go`
                # parameter would silently cap a depth-limited caller at a
                # budget it never asked for.
                go_cmd = f"go depth {int(depth)}"
            if move_tokens:
                # ⚑⚑ `searchmoves` MUST BE THE LAST PARAMETER ON THIS LINE.
                # Per the UCI spec it consumes every remaining token, so
                # anything appended after it is swallowed as a move:
                # `go nodes 1000 searchmoves e2e4 movetime 50` restricts the
                # root to {e2e4, movetime, 50} — the two junk moves are
                # ignored by the engine and the time limit silently vanishes.
                # A future `go` parameter goes in the line ABOVE, never here.
                go_cmd = f"{go_cmd} searchmoves {' '.join(move_tokens)}"
            self._send(go_cmd)

            bestmove = None
            info = _SearchInfoAccumulator()
            deadline = time.monotonic() + self.read_timeout_s

            while True:
                line = self._readline_with_deadline(deadline).strip()

                if line.startswith("info"):
                    info.consume(line.split())

                if line.startswith("bestmove"):
                    toks = line.split()
                    bestmove = toks[1] if len(toks) > 1 else None
                    break

            return info.result(bestmove)
