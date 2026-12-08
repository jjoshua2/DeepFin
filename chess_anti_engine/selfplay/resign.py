"""Calibrated resignation for finite self-play (lc0-style threshold + playthrough).

Opt-in, default off (``GameConfig.resign_threshold is None``). The earlier
distributed loop never ended a game early: its only "resign" is the KataGo-style
SOFT resign in ``network_turn._compute_resign_weights`` (``SOFT_RESIGN_THRESHOLD``
on the raw net win probability for ``SOFT_RESIGN_CONSECUTIVE`` plies scales the
row's sample weight and plays on). This module is the hard resign lc0 runs,
measured the way lc0 measures it: a share of the games that reach the resign
condition (``resign_playthrough``) ignore it and are played to their real end,
and those games say how often the resign would have been wrong.

Semantics (one rule, in one place, read by ``run_network_turn`` and finalize):

* **Value.** The value the search returns for the root (``values_list`` in
  ``run_network_turn``; ``gumbel_c`` ``values_out``): the completed Q of the
  sequential-halving survivor when it was visited, else the raw network value,
  and the root-node Q on a proven loss. It is from the SIDE TO MOVE's point of
  view, on the [-1, 1] W-L scale, AFTER the ply's search.
* **Which plies count.** Only FULL-search plies (the playout cap's ``is_full``).
  A fast-search ply (``SearchConfig.playout_cap_fraction < 1``) neither counts
  toward the streak nor resets it; neither does a single-legal-move ply (it is
  not searched) or a ply whose search was replaced by a tablebase proof. Cost:
  at full fraction f a side reaches N counted plies after about N/f of its own
  moves, so resigns come later and save fewer plies than a rule over every ply.
* **Streak.** Per side: consecutive counted plies of THAT side with value <=
  ``resign_threshold``; a counted ply above it resets that side's streak.
* **Trigger.** The streak reaches ``resign_consecutive`` at a ply at least
  ``resign_min_ply`` plies after the game's starting position (the ``max_plies``
  clock), and the position after the ply's move is not one the game's own
  tablebases can probe (at most ``max_pieces`` men, no castling rights) -- that
  route already ends or labels those games, so they never resign. Only the
  first trigger of a game is recorded.
* **Effect.** The ply's row is kept and its move is played (the trigger value
  is the survivor's Q, i.e. the value of that move); the game then ends, scored
  a LOSS for the side that triggered, and every stored row of the game carries
  that result as its outcome label. A game that rolled playthrough records the
  trigger and plays on.
* **Playthrough roll.** Decided per game from (``game_rng_base``, dole index)
  with its own ``SeedSequence`` -- never from the game's move stream, so turning
  resign on does not perturb any game before its resign point, and a resumed
  collect replays exactly the same playthrough decisions whatever finished first.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RESIGN_PLAYTHROUGH_SPAWN_KEY = 0x52455347  # "RESG": the playthrough roll's own stream per game
RESIGN_COUNTS_PLIES = "full_search_only"
# Defaults of the opt-in options; with resign off every option must equal its default.
DEFAULT_RESIGN_CONSECUTIVE = 1
DEFAULT_RESIGN_MIN_PLY = 0
DEFAULT_RESIGN_PLAYTHROUGH = 0.1
DEFAULT_RESIGN_FALSE_MAX = 0.05


@dataclass(frozen=True)
class ResignConfig:
    threshold: float
    consecutive: int = DEFAULT_RESIGN_CONSECUTIVE
    min_ply: int = DEFAULT_RESIGN_MIN_PLY
    playthrough: float = DEFAULT_RESIGN_PLAYTHROUGH


def validate_resign_options(*, threshold: float | None, consecutive: int, min_ply: int,
                            playthrough: float) -> None:
    """Refuse a resign option that would not be used as written.

    Off (``threshold`` None) with any other option away from its default is an
    accepted-then-ignored value and is refused."""
    if threshold is None:
        if (int(consecutive) != DEFAULT_RESIGN_CONSECUTIVE or int(min_ply) != DEFAULT_RESIGN_MIN_PLY
                or float(playthrough) != DEFAULT_RESIGN_PLAYTHROUGH):
            raise ValueError("resign_consecutive / resign_min_ply / resign_playthrough are set but resign is off "
                             "(resign_threshold is None): they would be ignored")
        return
    t = float(threshold)
    if isinstance(threshold, bool) or not math.isfinite(t) or not -1.0 <= t < 0.0:
        raise ValueError(f"resign_threshold must be in [-1, 0) (the side to move's search value, W-L), got "
                         f"{threshold!r}")
    if isinstance(consecutive, bool) or int(consecutive) != consecutive or int(consecutive) < 1:
        raise ValueError(f"resign_consecutive must be an integer >= 1, got {consecutive!r}")
    if isinstance(min_ply, bool) or int(min_ply) != min_ply or int(min_ply) < 0:
        raise ValueError(f"resign_min_ply must be an integer >= 0, got {min_ply!r}")
    p = float(playthrough)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"resign_playthrough must be in [0, 1], got {playthrough!r}")


def resign_config_from_game(game: Any) -> ResignConfig | None:
    """The resign rule a ``GameConfig`` asks for, or None when off."""
    threshold = getattr(game, "resign_threshold", None)
    if threshold is None:
        return None
    return ResignConfig(threshold=float(threshold), consecutive=int(game.resign_consecutive),
                        min_ply=int(game.resign_min_ply), playthrough=float(game.resign_playthrough))


def resign_playthrough_roll(game_rng_base: int, dole_index: int, fraction: float) -> bool:
    """Whether the game keyed by (``game_rng_base``, ``dole_index``) ignores the resign
    condition and plays on. Deterministic per key; independent of the game's move stream."""
    f = float(fraction)
    if f <= 0.0:
        return False
    if f >= 1.0:
        return True
    seq = np.random.SeedSequence(int(game_rng_base), spawn_key=(int(dole_index), RESIGN_PLAYTHROUGH_SPAWN_KEY))
    return bool(np.random.default_rng(seq).random() < f)


@dataclass(frozen=True)
class ResignTrigger:
    """The first ply at which a game met the resign condition."""

    ply: int  # absolute board ply of the searched position (the row's ply_index)
    plies_played: int  # plies from the game's starting position to that ply
    value: float  # the search value that completed the streak (side-to-move POV)
    white: bool  # the side that met the condition (would resign / did resign)
    played_out: bool  # True: the game ignored it and played on (playthrough roll)

    @property
    def result(self) -> str:
        """The result of resigning here: a loss for the triggering side."""
        return "0-1" if self.white else "1-0"

    def to_json(self) -> dict[str, Any]:
        return {"ply": int(self.ply), "plies_played": int(self.plies_played), "value": float(self.value),
                "side": "white" if self.white else "black", "played_out": bool(self.played_out)}


def resign_was_wrong(trigger: ResignTrigger, result: str) -> bool:
    """A resign is wrong when the resigning side did not lose the game as played out.
    An unresolved game ("*") counts as wrong: the side survived it."""
    return result != trigger.result


@dataclass
class ResignTracker:
    """Per-slot resign state of one ``play_batch`` call."""

    config: ResignConfig
    batch_size: int
    game_rng_base: int
    streak: list[list[int]] = field(default_factory=list)  # [slot][0 = black, 1 = white]
    playthrough: list[bool] = field(default_factory=list)
    trigger: list[ResignTrigger | None] = field(default_factory=list)
    resigned: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = int(self.batch_size)
        self.streak = [[0, 0] for _ in range(n)]
        self.playthrough = [False] * n
        self.trigger = [None] * n
        self.resigned = [False] * n

    def start_game(self, slot: int, dole_index: int) -> None:
        """Reset slot ``slot`` for the game of ``dole_index`` and roll its playthrough."""
        self.streak[slot] = [0, 0]
        self.trigger[slot] = None
        self.resigned[slot] = False
        self.playthrough[slot] = resign_playthrough_roll(self.game_rng_base, dole_index, self.config.playthrough)

    def observe(self, slot: int, *, white: bool, ply: int, plies_played: int, value: float | None,
                full: bool, blocked: Callable[[], bool]) -> bool:
        """Account one searched ply of slot ``slot``; True when the game resigns now.
        ``blocked`` is asked only when the streak would otherwise trigger: True when the
        position is in tablebase reach or already decided by the game's rules, where the
        game ends by that route and never by resign (no trigger is recorded)."""
        if self.trigger[slot] is not None or value is None or not full:
            return False
        v = float(value)
        side = 1 if white else 0
        self.streak[slot][side] = self.streak[slot][side] + 1 if v <= self.config.threshold else 0
        if (self.streak[slot][side] < self.config.consecutive or int(plies_played) < self.config.min_ply
                or blocked()):
            return False
        played_out = bool(self.playthrough[slot])
        self.trigger[slot] = ResignTrigger(ply=int(ply), plies_played=int(plies_played), value=v,
                                           white=bool(white), played_out=played_out)
        self.resigned[slot] = not played_out
        return not played_out


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (0, 1) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # exact at the ends (the formula leaves floating-point dust there)
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def resign_generation_stats(games: list[dict[str, Any]], *, threshold: float, consecutive: int, min_ply: int,
                            playthrough: float, false_max: float) -> dict[str, Any]:
    """Per-generation resign accounting from games.jsonl rows (each with a ``resign`` entry).

    ``plies_saved_estimate`` = resigned games x the mean plies the played-out
    triggered games went on for after their trigger ply's move (None without
    any played-out game). ``warning`` is set when the false-resign rate's Wilson
    upper bound exceeds ``false_max`` (with no played-out game the interval is
    (0, 1), so the rate counts as unmeasured and warns)."""
    n = len(games)
    resigned = [g for g in games if g.get("resolution") == "resign"]
    triggered = [g for g in games if g.get("resign") is not None]
    played_out = [g for g in triggered if g["resign"]["played_out"]]
    wrong = [g for g in played_out if g["resign"].get("wrong")]
    lo, hi = wilson_interval(len(wrong), len(played_out))
    plies_played = int(sum(int(g["total_plies"]) - int(g["start_ply"]) for g in games))
    remaining = [int(g["total_plies"]) - (int(g["resign"]["ply"]) + 1) for g in played_out]
    saved = None if not remaining else float(len(resigned) * (sum(remaining) / len(remaining)))
    warning = None
    if (resigned or played_out) and hi > float(false_max):
        warning = (f"resign false-resign rate {len(wrong)}/{len(played_out)} played-out games, Wilson 95% upper "
                   f"bound {hi:.4f} > resign_false_max {float(false_max):.4f}"
                   + (" (no played-out game: the rate is unmeasured)" if not played_out else ""))
    return {
        "threshold": float(threshold), "consecutive": int(consecutive), "min_ply": int(min_ply),
        "playthrough": float(playthrough), "false_max": float(false_max), "counts_plies": RESIGN_COUNTS_PLIES,
        "games": n, "resigned": len(resigned), "resigned_share": len(resigned) / max(1, n),
        "triggered": len(triggered), "played_out": len(played_out), "played_out_wrong": len(wrong),
        "false_resign_rate": (len(wrong) / len(played_out)) if played_out else None,
        "false_resign_wilson95": [lo, hi],
        "plies_played": plies_played, "plies_saved_estimate": saved,
        "plies_saved_share": None if saved is None else saved / max(1.0, plies_played + saved),
        "warning": warning,
    }
