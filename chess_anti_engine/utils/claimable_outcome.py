"""The game-end draw rules, and ``board.outcome(claim_draw=True)`` without
python-chess's legal-move sweep.

Two named rules decide when a game ends drawn (``DRAW_RULES``, see the block
above ``outcome_for_rule``): ``claimable`` (legacy) and ``threefold`` (the
default for new launches). What follows describes the claimable fast path.

python-chess decides a claimable threefold by popping back to the last
irreversible move to count position keys, and then -- whether or not any
position has repeated -- pushing and popping EVERY legal move to see whether
one of them would make a third occurrence. That sweep is most of the cost of
``outcome(claim_draw=True)``, and selfplay/arena call it for every live game on
every ply, some of them twice (game-over test, then the rule-50 TB status).

A claim needs some position key to occur at least twice in the reversible
window already: the current position three times, or a reachable position
that is already there twice. So when no key repeats in the window, the
threefold claim is impossible and the answer is the claim-free outcome plus the
fifty-move claim; when one does, the library itself decides. The window
scanned here runs back to the last ZEROING move, which never stops earlier
than python-chess's last IRREVERSIBLE move (every zeroing move is
irreversible), so it can only see more repeats, never fewer: a missed repeat
would change an answer, an extra one only costs the library call. The result
is therefore identical to ``board.outcome(claim_draw=True)`` by construction;
``tests/test_claimable_outcome.py`` checks it position by position.

The board is temporarily popped and restored, exactly as python-chess's own
claim check does; callers must not share it with another thread meanwhile.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import chess
else:  # python-chess only when a chess.<name> is first used (utils/lazy_chess)
    from chess_anti_engine.utils import lazy_chess as chess



def _reversible_window_repeats(board: chess.Board) -> bool:
    """Whether any position key occurs twice back to the last zeroing move."""
    seen = {board._transposition_key()}
    switchyard: list[chess.Move] = []
    try:
        while board.move_stack:
            move = board.pop()
            switchyard.append(move)
            if board.is_zeroing(move):
                return False
            key = board._transposition_key()
            if key in seen:
                return True
            seen.add(key)
        return False
    finally:
        while switchyard:
            board.push(switchyard.pop())


def outcome_claim_draw(board: chess.Board) -> chess.Outcome | None:
    """Same value as ``board.outcome(claim_draw=True)``, usually much faster."""
    if _reversible_window_repeats(board):
        return board.outcome(claim_draw=True)
    natural = board.outcome(claim_draw=False)
    if natural is not None:
        return natural
    if board.can_claim_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


def is_game_over_claim_draw(board: chess.Board) -> bool:
    """Same value as ``board.is_game_over(claim_draw=True)``."""
    return outcome_claim_draw(board) is not None


def result_claim_draw(board: chess.Board) -> str:
    """Same value as ``board.result(claim_draw=True)``."""
    outcome = outcome_claim_draw(board)
    return outcome.result() if outcome is not None else "*"


# ---------------------------------------------------------------------------
# The game-end draw rule (issue #1604).
#
# "claimable" (legacy): the game ends as soon as the side to move COULD claim a
#   draw -- python-chess ``outcome(claim_draw=True)``: the position occurred a
#   third time, OR some legal move would make a position occur a third time, OR
#   the clock is 100, OR the clock is 99 and some non-zeroing move exists. The
#   side to move claims automatically, even when it is winning.
# "threefold" (TCEC / lc0 / cutechess, and the production C self-play path): the
#   game is drawn only when the position HAS occurred three times, or at clock
#   100 (a mate delivered on that move is still mate). Nobody claims; a side that
#   is winning must actually win rather than be drawn by a repetition it could
#   have avoided.
#
# The threefold count is the C board's own (``cboard_is_threefold_repetition``,
# _cboard_impl.h), which the production self-play already ends games on: the
# same legal-ep repetition key, the same window back to the last pawn move or
# capture. python-chess ``Board.is_repetition(3)`` keys positions the same way
# (``_transposition_key`` counts the ep square only when an ep capture is legal)
# and walks the same window; tests/test_draw_rule.py pins the two equal,
# including the ep-pseudo-legal case where a raw ep square would split them.
# ---------------------------------------------------------------------------

DRAW_RULE_CLAIMABLE = "claimable"
DRAW_RULE_THREEFOLD = "threefold"
DRAW_RULES = (DRAW_RULE_CLAIMABLE, DRAW_RULE_THREEFOLD)
# The rule a NEW launch uses. A record written before the rule existed is read as
# LEGACY_DRAW_RULE (that is what produced it).
DEFAULT_DRAW_RULE = DRAW_RULE_THREEFOLD
LEGACY_DRAW_RULE = DRAW_RULE_CLAIMABLE


def validate_draw_rule(rule: object) -> str:
    """Return ``rule`` if it names a draw rule, else raise ValueError."""
    if rule not in DRAW_RULES:
        raise ValueError(f"draw_rule must be one of {DRAW_RULES}, got {rule!r}")
    return str(rule)


def recorded_draw_rule(record: Mapping[str, object] | None) -> str:
    """The draw rule a settings/result record was produced under.

    A record without the field predates it and was played under the legacy
    claimable rule; an unknown value is refused rather than guessed."""
    rule = LEGACY_DRAW_RULE if record is None else record.get("draw_rule", LEGACY_DRAW_RULE)
    return validate_draw_rule(rule)


def pgn_draw_rule(headers: Mapping[str, str]) -> str:
    """The draw rule a PGN game was played under: its ``DrawRule`` tag.

    arena_standard writes the tag only when the rule is not the legacy one, so
    an absent (or blank) tag reads as ``claimable``; an unknown value is refused."""
    return validate_draw_rule((headers.get("DrawRule") or "").strip() or LEGACY_DRAW_RULE)


class MixedDrawRulesError(ValueError):
    """Inputs played under different game-end draw rules were pooled or compared."""


def require_single_draw_rule(inputs: Iterable[tuple[str, str]]) -> str:
    """The one draw rule every input was played under, or MixedDrawRulesError.

    ``inputs`` are ``(input name, rule)`` pairs -- a file, a run, a cell -- with
    the rule already read by ``recorded_draw_rule`` / ``pgn_draw_rule`` (so a
    record without the field counts as ``claimable``). Every reader that pools
    or compares games across inputs calls this before it fits anything: one
    rating across two rules measures two different games (#1604). The error
    names each rule and the inputs played under it."""
    by_rule: dict[str, set[str]] = {}
    for name, rule in inputs:
        by_rule.setdefault(validate_draw_rule(rule), set()).add(str(name))
    if not by_rule:
        raise ValueError("require_single_draw_rule: no inputs")
    if len(by_rule) > 1:
        detail = "; ".join(f"{rule}: {', '.join(sorted(names))}" for rule, names in sorted(by_rule.items()))
        raise MixedDrawRulesError(
            f"inputs were played under different draw rules ({detail}). A record without a draw rule "
            "predates #1604 and was played under claimable. Pool or compare only inputs of one rule.")
    return next(iter(by_rule))


def recorded_collect_draw_rule(settings: Mapping[str, object]) -> str:
    """The draw rule a selfplay collect's settings record was played under.

    Unlike an arena or match record, a collect written before the field did not
    always play the claimable rule: only the strict route (``syzygy`` set) did;
    the native route ends games on the C board, i.e. the genuine threefold."""
    if "draw_rule" in settings:
        return validate_draw_rule(settings["draw_rule"])
    return DRAW_RULE_CLAIMABLE if settings.get("syzygy") else DRAW_RULE_THREEFOLD


def recorded_eval_draw_rule(settings: Mapping[str, object]) -> str:
    """The draw rule a simple_rl run's evaluation arenas were played under.

    Not always the collect's rule: before #1604 the arena ended every game on a
    claim (``claimable``) on either route, while a native-route collect already
    played the genuine threefold. A run pinned before ``draw_rule`` therefore
    reads as ``claimable`` here; one pinned with ``draw_rule`` but without
    ``eval_draw_rule`` evaluated under its ``draw_rule``."""
    rule = settings.get("eval_draw_rule")
    if rule is not None:
        return validate_draw_rule(rule)
    if "draw_rule" in settings:
        return validate_draw_rule(settings["draw_rule"])
    return DRAW_RULE_CLAIMABLE


def is_genuine_threefold(board: chess.Board) -> bool:
    """Whether the current position has occurred three times (no claim-by-move).

    Decided by the C board (``CBoard.from_board`` rebuilds the repetition stack
    from the move stack), behind a cheap python prefilter: without a repeated
    key in the reversible window no threefold exists."""
    if not _reversible_window_repeats(board):
        return False
    from chess_anti_engine.encoding._lc0_ext import CBoard

    return bool(CBoard.from_board(board).is_threefold_repetition())


def outcome_threefold(board: chess.Board) -> chess.Outcome | None:
    """The game's outcome under the genuine-threefold rule, or None (play on).

    Checkmate, stalemate and insufficient material come first (python-chess
    ``outcome(claim_draw=False)``, which also covers the automatic 75-move and
    fivefold rules), so a mate on the 100th ply is a mate."""
    natural = board.outcome(claim_draw=False)
    if natural is not None:
        return natural
    if is_genuine_threefold(board):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.halfmove_clock >= 100:
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


def outcome_for_rule(board: chess.Board, rule: str) -> chess.Outcome | None:
    """The game's outcome under ``rule`` (``DRAW_RULES``), or None (play on)."""
    if rule == DRAW_RULE_THREEFOLD:
        return outcome_threefold(board)
    if rule == DRAW_RULE_CLAIMABLE:
        return outcome_claim_draw(board)
    raise ValueError(f"draw_rule must be one of {DRAW_RULES}, got {rule!r}")


def is_game_over_for_rule(board: chess.Board, rule: str) -> bool:
    return outcome_for_rule(board, rule) is not None


def result_for_rule(board: chess.Board, rule: str) -> str:
    """``board.result(claim_draw=...)`` under ``rule``: "1-0" / "0-1" / "1/2-1/2" / "*"."""
    outcome = outcome_for_rule(board, rule)
    return outcome.result() if outcome is not None else "*"
