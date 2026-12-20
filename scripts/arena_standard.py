#!/usr/bin/env python3
"""Standardized paired-opening arena for strength measurement.

This is THE script every architecture / training-target candidate is judged
with (see docs/eval_protocol.md). It plays a candidate checkpoint against a
reference checkpoint over paired openings — each opening is played twice with
colors swapped, and the PAIR (not the game) is the unit of analysis. Results
are summarized as pentanomial counts with an Elo estimate and 95% CI computed
from the pentanomial variance (paired games are correlated, so the trinomial
W/D/L variance would understate the CI), then appended as one JSON line to
``runs/arena_results.jsonl``.

Two budget modes:

- ``matched_sims``: in-process batched MCTS via the same gumbel path as
  selfplay matches (``chess_anti_engine/selfplay/match.py``). Isolates policy
  /value quality at a fixed search budget — model latency does not matter.
- ``matched_time``: each side runs as a real UCI engine subprocess
  (``python -m chess_anti_engine.uci``), i.e. the same batched-inference path
  the engine ships with, at a fixed per-move wall clock. Model latency
  differences ARE part of the result.

Usage::

    PYTHONPATH=. python3 scripts/arena_standard.py \\
        --candidate runs/candidate/trainer.pt --reference runs/ref/trainer.pt \\
        --games 1000 --mode matched_sims --sims 64

    PYTHONPATH=. python3 scripts/arena_standard.py \\
        --candidate ... --reference ... --mode matched_time --ms-per-move 100

Fixed-N and final-only is the DEFAULT and stays that way: reading a rolling
arena and stopping when it looked good manufactured +112 Elo out of a true null.
``--sprt`` is the opt-in alternative — a pentanomial GSPRT against a boundary
declared before the first game, where ``--games`` becomes a hard cap and the
deliverable is an H1/H0/INCONCLUSIVE verdict::

    PYTHONPATH=. python3 scripts/arena_standard.py \\
        --candidate ... --reference ... --games 1000 \\
        --sprt 'elo0=0,elo1=5,alpha=0.05,beta=0.05'
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import chess
import numpy as np

if TYPE_CHECKING:
    from chess.syzygy import Tablebase
    from chess_anti_engine.eval.production_shape import LiveConfig
    from chess_anti_engine.tablebase import SyzygyProbe

from chess_anti_engine.eval.arena_options import (
    ARENA_OWNED_GUMBEL_FIELDS,
    CHECKPOINT_OWNED_GUMBEL_FIELDS,
    RESERVED_GUMBEL_FIELDS,
)
from chess_anti_engine.eval.arena_pgn import (
    ArenaGame,
    ArenaPgnWriter,
    engine_name_from_checkpoint,
)
from chess_anti_engine.eval.arena_durable import (
    DurablePairReceipts,
    ValidatedSourceSeal,
    file_span,
    validate_source_seal,
)
from chess_anti_engine.eval.seat_value import SeatValue, parse_recal
from chess_anti_engine.eval.sprt import SprtMonitor, SprtSpec
from chess_anti_engine.moves import ActionDecodeError
from chess_anti_engine.utils.claimable_outcome import (
    DEFAULT_DRAW_RULE,
    DRAW_RULES,
    LEGACY_DRAW_RULE,
    is_game_over_for_rule,
    outcome_for_rule,
    result_for_rule,
    validate_draw_rule,
)
from chess_anti_engine.eval.device_identity import bind_current_device, device_identity, identity_digest
from chess_anti_engine.eval.model_provenance import (
    ProvenanceError,
    openings_sha256,
    seat_provenance,
)
from chess_anti_engine.utils.game_log import (
    GameLogWriter,
    default_game_log_path,
    fingerprint_differences,
    latest_rows_by_key,
    read_game_log,
    refuse_existing_log_message,
    repair_truncated_tail,
    refuse_settings_mismatch_message,
    settings_fingerprint,
    take_over_header_only_log,
)
from chess_anti_engine.utils.seat_tt_stats import SeatTTStats

# Called once per FINISHED game. Keyword-only so the three play loops (rolling /
# chunked / matched_time) cannot silently pass these positionally in different
# orders. It used to be installed only for --pgn-out; it is now ALWAYS
# installed, because the per-game JSONL that makes a crashed arena resumable
# rides the same hook.
PgnSink = Callable[..., None]

# What a strict-Syzygy matched_sims arena does with a game that reaches
# --max-plies neither over nor tablebase-resolved. "abort" (the default since
# #854) refuses to score it; "draw" scores it 0.5. Either way the choice is
# named in advance: "draw" is bound into the settings fingerprint, stamped in
# the PGN and the result row, and every such game is counted.
ON_MAX_PLIES_ABORT = "abort"
ON_MAX_PLIES_DRAW = "draw"
ON_MAX_PLIES_CHOICES = (ON_MAX_PLIES_ABORT, ON_MAX_PLIES_DRAW)


def _bank_unresolved(sink: PgnSink | None, **game: Any) -> None:
    """Hand the game an abort is about to discard to ``sink`` BEFORE raising.

    Without it the offending game's moves die with the process, and the one
    piece of evidence about why the run stopped is lost.
    """
    if sink is not None:
        sink(**game)


def _opening_history(board: chess.Board) -> tuple[str, tuple[str, ...]]:
    """Record the pre-play root and ordered book moves, not just their final FEN."""
    return board.root().fen(), tuple(move.uci() for move in board.move_stack)


class _ArenaPause:
    """Cooperative pause: ``--pause-marker PATH`` (repeatable).

    While any marker exists the arena plays no ply (matched_sims: checked before
    every ply of both loops; matched_time: before every game, since a UCI game
    keeps its own clocks) and sleeps, holding every in-flight game, its boards
    and evaluator memory; it continues exactly where it stopped once the markers
    are gone. ``_arena_clock`` excludes paused time, so ``--max-seconds``
    budgets and per-game ``duration_s`` count only time spent playing; the
    result record carries ``paused_seconds`` / ``pause_intervals`` and
    ``timing_independent`` (False once paused).
    """

    def __init__(self) -> None:
        self.paths: list[Path] = []
        self.intervals: list[tuple[float, float]] = []
        self.total = 0.0

    def configure(self, paths: Sequence[str | Path]) -> None:
        self.paths = [Path(p).expanduser() for p in paths]

    def _held(self) -> bool:
        return any(p.exists() or p.is_symlink() for p in self.paths)

    def hold(self) -> None:
        if not self.paths or not self._held():
            return
        start = time.time()
        print(f"[arena] paused by {[str(p) for p in self.paths if p.exists() or p.is_symlink()]}", flush=True)
        while self._held():
            time.sleep(0.5)
        end = time.time()
        self.intervals.append((start, end))
        self.total += end - start
        print(f"[arena] resumed after {end - start:.0f}s paused", flush=True)


_PAUSE = _ArenaPause()


def _pause_record() -> dict[str, Any]:
    """The result record's pause fields: a paused run's timing is not independent."""
    return {"paused_seconds": _PAUSE.total, "pause_intervals": list(_PAUSE.intervals),
            "timing_independent": not _PAUSE.intervals}


def _arena_clock() -> float:
    """Wall-clock seconds minus time spent paused (``_ArenaPause``)."""
    return time.time() - _PAUSE.total


def _played_uci_sha256(moves: Sequence[chess.Move]) -> str:
    """Bind one arena attempt's actual play to its JSONL row and PGN game."""
    played = json.dumps(
        [move.uci() for move in moves], separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(b"arena-played-uci-v1\0" + played).hexdigest()


def _is_runtime_str(value: object) -> bool:
    """Validate dynamic sink/log values even when the caller has a str annotation."""
    return isinstance(value, str)


def _check_opening_history(
    root_fen: str, opening_uci: Sequence[str], start_fen: str,
) -> None:
    """Require the recorded book to reconstruct the actual play position."""
    try:
        board = chess.Board(root_fen)
        for uci in opening_uci:
            if not _is_runtime_str(uci):
                raise ValueError("opening UCI is not a string")
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError("opening UCI is illegal")
            board.push(move)
    except (ValueError, AssertionError) as exc:
        raise ValueError("opening history cannot be replayed") from exc
    if board.fen() != start_fen:
        raise ValueError("opening history does not reach start FEN")

REPO_ROOT = Path(__file__).resolve().parent.parent


# The FALLBACK file, not the answer. `production_config()` below is the single
# resolution; this is only what it lands on when the live config cannot be
# resolved. Named for what it is so no caller mistakes it for "the production
# config" and reads it directly — that mistake is the whole finding.
IN_TREE_CONFIG = REPO_ROOT / "configs" / "pbt2_small.yaml"

# GumbelConfig fields on which an ARENA legitimately differs from production
# selfplay. Reasons, not just names — an undocumented deviation has nowhere to
# go. The two target_* knobs are the interesting entries: they shape the
# STORED TRAINING TARGET only and have no effect on which move is played, so
# an arena that omits them is still measuring production's PLAY behaviour.
# (`scripts/audit_targets.py` scores the target itself, and there they are
# mandatory — same knobs, opposite verdicts, because the instruments measure
# different objects.)
ARENA_SHAPE_DEVIATIONS: dict[str, str] = {
    "simulations": "the arena's own budget (--sims / matched_time), not the yaml's",
    "temperature": "arena move selection, not selfplay's stored-target temperature",
  # ⚑ THE REASON THAT USED TO SIT HERE WAS FALSE, and the falsehood was the
  # load-bearing part: it read "no root Gumbel noise: an arena must be
  # deterministic per seed" while the CLI passes
  # `gumbel_add_noise=not args.no_gumbel_noise`, i.e. noise is ON by default.
  # Worse, the arena's scale is the `GumbelConfig` default 1.0, while
  # production runs 0.75 selfplay / 0.25 curriculum and DECAYS both to 0 after
  # move 12 — a per-ply schedule (`network_turn._scheduled_gumbel_scale`)
  # applied outside `build_selfplay_gumbel_config`, so no field comparison can
  # express it and this guard cannot see it. An exemption whose reason is
  # wrong is worse than no exemption: it answers the question a reader would
  # otherwise ask.
  #
  # Kept as an exemption rather than a refusal because the arena genuinely
  # cannot reproduce a per-ply schedule through a flat override dict, and
  # refusing would take `--search-shape training` away entirely. What changed
  # is that `_warn_noise_schedule_deviation` now PRINTS the divergence with
  # production's actual numbers on every noisy training arena. The JSONL record
  # already banks `gumbel_add_noise` (`_result_record`), so the artifact carries
  # which of the two regimes a row was measured in.
    "add_noise": (
        "arena-level flag (--no-gumbel-noise), not the yaml's. Production "
        "selfplay always enables noise and modulates it through the per-ply "
        "gumbel_scale schedule instead"
    ),
    "gumbel_scale": (
        "production's scale is a per-PLY schedule (0.75 selfplay / 0.25 "
        "curriculum, decaying to 0 after move 12) that a flat override dict "
        "cannot express; the arena runs the flat GumbelConfig default. "
        "Reported by _warn_noise_schedule_deviation rather than hidden here"
    ),
    "target_max_visit_cap": (
        "TARGET-only knob — shapes the stored policy target, never the played "
        "move, and an arena stores no targets"
    ),
    "target_untempered_prior": (
        "TARGET-only knob — undoes policy_temp on the stored target's prior "
        "term only, so it cannot change which move the arena plays"
    ),
    "input_history_encoding": "read off the loaded checkpoint, not the yaml",
    "input_extra_features": "read off the loaded checkpoint, not the yaml",
    "policy_encoding": "read off the loaded checkpoint, not the yaml",
    "compute_relations": "read off the loaded checkpoint, not the yaml",
}
DEFAULT_RESULTS_PATH = REPO_ROOT / "runs" / "arena_results.jsonl"
# Per-run game logs. NOT derived from --out: that is a shared, append-only
# aggregate (every arena ever run appends to runs/arena_results.jsonl, and the
# ratchet never passes --out at all), so `<out stem>.games.jsonl` would be ONE
# file for every arena in history — which either mixes every run's games or
# makes the "already exists" guard fire on every run. The default log name
# carries the settings fingerprint instead; see default_game_log_path.
DEFAULT_GAME_LOG_DIR = REPO_ROOT / "runs" / "arena_games"

# matched_sims --compile=auto threshold: compile only when the run does enough
# inference work to amortize the ~2-4 min torch.compile cost. games*sims is a
# proxy for total forward passes; 12800 ~= 50 games at 256 sims. Below this the
# compile overhead dwarfs the per-call speedup, so eager is faster wall-clock.
AUTO_COMPILE_WORK_THRESHOLD = 12800

# Pentanomial bins from the candidate's point of view, by pair score
# (candidate points over the two games of one opening pair).
PAIR_SCORES = (2.0, 1.5, 1.0, 0.5, 0.0)
PAIR_LABELS = ("WW", "WD_DW", "DD_WL", "LD_DL", "LL")
SYZYGY_MATCH_PROTOCOL = "rule50-aware-root-leaf-and-adjudication-v1"
# Under --syzygy and a non-legacy --draw-rule, the strict search probe values a
# positive-clock +-2 leaf whose |dtz| + clock >= 101 as a draw (a value, never a
# solved status: tablebase.rule50_match_status_and_dtz_draw). #1622's merge
# (fd27265ab) searched those leaves without it; this names the change in the
# settings fingerprint and the result row. Not used under claimable.
SYZYGY_LEAF_DTZ_DRAW = "draw-value-v1"


# ---------------------------------------------------------------------------
# Search shape — WHICH search this arena measures
# ---------------------------------------------------------------------------
#
# There are two real search shapes in this repo and they are deliberately
# different (mcts/gumbel.py, tests/test_selfplay_gumbel_c_scale.py):
#
#   play      the tuned UCI/match shape — c_scale 0.025, topk 32, LOG root
#             (c_scale_root 7 / q_visit_exp_root -1), vloss_weight 3. These are
#             constants in mcts/gumbel.py, so they are safe to quote here.
#   training  what production selfplay actually runs. NOT quoted here on
#             purpose: every value is READ FROM `production_config()` at call
#             time (see `resolve_search_shape`), so it tracks the yaml. Fixed
#             is the LINEAR root — the training shape leaves the root-transform
#             sentinels at their GumbelConfig defaults and never takes play's
#             log root. Run `--search-shape training` and read the realized
#             values the script prints if you need today's numbers.
#
# An earlier revision of this comment quoted "c_scale 0.1, topk 16". Commit
# ed9de8ee9 (2026-08-06) moved production selfplay to topk 32 and the comment
# silently became false. The shape logic never did — it reads the yaml. Do not
# reintroduce literals for the training shape.
#
# Until 2026-07-29 this script picked `play` for every run and never said so:
# `_parse_gumbel_overrides` seeded itself from PLAY_SEARCH_DEFAULTS even with no
# flag, and vloss_weight/target_batch were passed nowhere at all so both sat at
# 0 (the pre-C17 duplicate-leaf search) with no way to reach them from the CLI.
# So every Elo in docs/experiment_ledger.md was measured on a search selfplay
# does not run, and a sims ladder run that way was invalidated outright (ledger
# 2026-07-28: the "-52.5 Elo, 256 v 32" rung became +5.8 under the training
# shape). The shape is now an explicit REQUIRED choice, realized values are
# printed at startup and stored in the JSONL record, and there is no default.

# The training shape used to RESTATE three knobs by hand (`c_scale`, `topk`,
# `policy_temp`). Restating is why it drifted: `c62eb8ff2` (2026-08-10 23:28)
# promoted `gumbel_target_max_visit_cap: 5` and
# `gumbel_target_untempered_prior: true` into the production yaml, the hand-written
# list did not grow, and `--search-shape training` went on announcing itself as
# production's search while running a GumbelConfig production does not build.
# The designed guard
# (`tests/test_arena_search_shape_plumbing.py::test_every_config_driven_knob_...`)
# detected it on the first run after the promotion and nobody read the failure.
#
# So the training shape is no longer a list of knobs to remember. It is the
# COMPLEMENT of two small, explicitly justified sets: every GumbelConfig field
# that is not owned by the arena and not owned by the checkpoint is read straight
# off the GumbelConfig `build_selfplay_gumbel_config` — the production mapping
# itself — returns. A newly promoted knob is therefore carried with no edit here,
# and a new GumbelConfig FIELD fails the partition pin in the test by name until
# somebody classifies it.

SEARCH_SHAPES = ("play", "training")

_GUMBEL_INT_KEYS = {"topk", "halving_div", "simulations"}
# String-valued `--*-gumbel` fields and the values each accepts.
_GUMBEL_STR_CHOICES: dict[str, tuple[str, ...]] = {
    "repetition_draw": ("any_twofold", "in_tree_twofold"),
}

# Spellings a `--*-gumbel` BOOL field accepts. Anything else is refused: the
# number parser used to turn `target_untempered_prior=0.5` into 0.5, which every
# consumer's `bool(...)` reads as True while the record banks 0.5.
_GUMBEL_BOOL_SPELLINGS = {"1": True, "true": True, "0": False, "false": False}


def _parse_gumbel_bool(k: str, v: str) -> bool:
    try:
        return _GUMBEL_BOOL_SPELLINGS[v.strip().lower()]
    except KeyError:
        raise SystemExit(
            f"--*-gumbel: {k}={v!r} is a bool field; pass one of 0, 1, true, false"
        ) from None


def training_shape_carried_fields() -> tuple[str, ...]:
    """GumbelConfig fields the ``training`` shape must carry from production.

    The complement, computed — never a hand-maintained list. A field added to
    ``GumbelConfig`` lands here automatically, so the arena cannot silently fail
    to carry it; the test pins this tuple by NAME so the addition still has to be
    looked at.
    """
    import dataclasses as _dc

    from chess_anti_engine.mcts.gumbel import GumbelConfig

    excluded = ARENA_OWNED_GUMBEL_FIELDS | CHECKPOINT_OWNED_GUMBEL_FIELDS
    return tuple(f.name for f in _dc.fields(GumbelConfig) if f.name not in excluded)


@dataclass(frozen=True)
class SideSearch:
    """The complete realized search configuration for ONE side of the arena.

    ``gumbel`` are GumbelConfig field overrides (applied by
    ``dataclasses.replace``); ``vloss_weight`` / ``target_batch`` are the two
    C-path controls that are function arguments rather than GumbelConfig
    fields, which is exactly why an override surface built on
    ``dataclasses.replace`` could never reach them.
    """

    shape: str
    source: str
    gumbel: dict[str, float | str]
    vloss_weight: int
    target_batch: int
  # Whether the search tree is carried across plies. EVERY arena move is a
  # COLD search: `selfplay/match.pick_moves_for_boards` -- the only entry point
  # this script and `chess_anti_engine/arena.py` use -- passes neither `tree`
  # nor `root_node_ids`, while production selfplay
  # (`selfplay/network_turn.py:799-801`) passes both and advances the root with
  # `find_child` after each ply. Measured (play-path audit 2026-08-03 F1,
  # `scratchpad/code_audit_20260803/repro_tree_reuse.py`, 256 nominal sims):
  # cold roots see 256 visits / max_visit 60 on every ply, warm ones 315-363 /
  # 77-108, i.e. the root value-transform scale q_scale=c_scale*(c_visit+
  # max_visit) is up to +44% sharper in production than in any arena. So
  # `matched_sims` matches the nominal budget, NOT the visit counts the policy
  # is built from. Recorded rather than fixed: giving `pick_moves_for_boards` a
  # tree carry changes arena behaviour and needs its own pre-registered
  # readout. Constant today; a field so the JSONL record dates from before the
  # fix rather than being silent about it.
  #
  # ⚑ ABSENT != "cold". Every JSONL row written before 2026-08-03 lacks this
  # key. A reader must treat a missing `tree_reuse` as UNKNOWN, never default
  # it to "cold" -- those rows were cold in fact, but a default that silently
  # answers for rows the field never covered is the `reco_diff misses absent
  # keys` failure mode, and it would keep answering after tree carry lands.
    tree_reuse: str = "cold"
  # ``(c_puct, fpu_reduction)`` when this side descends by PUCT BELOW the root
  # (``GumbelConfig.full_tree`` off); None = the Gumbel interior. The root stays
  # Gumbel. A field of its own because ``gumbel`` refuses the three knobs one by
  # one: either constant alone is inert, and the switch alone would run at the
  # untuned dataclass constants. Set through ``--*-interior-puct`` only.
    interior_puct: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Refuse a side carrying a knob value the search will not run.

        Here rather than in ``apply_search_overrides`` because EVERY side is
        built through this constructor -- the resolved shape, the CLI overrides
        layered on top of it, and any programmatic caller (``elo_vs_sims.py``)
        -- so "a SideSearch that exists is one the search will actually run" is
        structural instead of being true of the two call sites someone
        remembered. It still fires minutes early: ``main()`` resolves both sides
        before any checkpoint is loaded or compiled.

        The check itself is ``mcts.gumbel.validate_gumbel_config``, the ONE
        home of the bands, applied to the config exactly as ``match.py`` will
        (``dataclasses.replace`` onto a ``GumbelConfig``) so the guard shares
        the criterion's instrument.

        The hole it closes: ``--cand-gumbel policy_temp=1e300`` reached
        ``dataclasses.replace`` without passing the yaml loader's validator, so
        the search ran UNTEMPERED (``policy_temp_active(1e300)`` is False) while
        ``realized_gumbel`` banked 1e300 into the JSONL as this side's realized
        setting. A sweep over out-of-band temperatures is then a set of
        IDENTICAL arms recorded as different ones -- the c_puct Swiss (audit
        2026-08-03 F2) with a live knob instead of a dead one.

        ⚑ ``frozen=True`` freezes the ATTRIBUTES, not the ``gumbel`` dict they
        point at: ``side.gumbel["policy_temp"] = 1e300`` after construction
        mutates in place and never re-enters this check. Nothing in this script
        does that (every layer builds a new ``SideSearch``), and copying the
        dict would only move the hole one alias further out, so this is recorded
        rather than defended against -- but a future in-place edit is the way
        past the guard, and it should build a new side instead.
        """
        import dataclasses as _dc

        from chess_anti_engine.mcts.gumbel import GumbelConfig, validate_gumbel_config

        # match.pick_moves_for_boards applies this dict last. Overriding
        # these fields would play a different match than the record names.
        conflicts = RESERVED_GUMBEL_FIELDS.intersection(self.gumbel)
        if conflicts:
            raise SystemExit(f"[shape] {self.source}: per-side Gumbel overrides cannot replace "
                             f"arena or checkpoint fields {sorted(conflicts)}")
        try:
            validate_gumbel_config(
                _dc.replace(GumbelConfig(), **self.gumbel), where=f"[shape] {self.source}",
            )
        except ValueError as exc:
            raise SystemExit(
                f"{exc}. Refusing rather than dropping it is deliberate: the "
                "value does reach GumbelConfig, so nothing downstream would "
                "notice, and realized_gumbel() would bank it as this side's "
                "realized search."
            ) from exc
        if self.interior_puct is not None and not (
            len(self.interior_puct) == 2 and all(math.isfinite(v) and v >= 0 for v in self.interior_puct)
            and self.interior_puct[0] > 0
        ):
            raise SystemExit(f"[shape] {self.source}: interior_puct={self.interior_puct!r} must be "
                             "(c_puct > 0, fpu_reduction >= 0)")
        if self.interior_puct is not None and self.gumbel.get("interior_raw_value"):
            raise SystemExit(f"[shape] {self.source}: interior_raw_value acts on the Gumbel descent, which "
                             "interior_puct replaces; the side would record it as on and never read it")

    def search_overrides(self) -> dict[str, float | str]:
        """The ``GumbelConfig`` overrides this side searches with, the interior rule included."""
        if self.interior_puct is None:
            return dict(self.gumbel)
        c_puct, fpu = self.interior_puct
        return {**self.gumbel, "full_tree": False, "c_puct": c_puct, "fpu_reduction": fpu}

    def realized_gumbel(self) -> dict[str, float | int | str]:
        """Every shape-defining knob's REALIZED value, overrides or not.

        Keys not overridden fall back to the GumbelConfig dataclass default,
        which is the selfplay/training shape by construction. Printing this
        rather than the sparse override dict is the point: a `training` run
        must be able to show that it is NOT running c_scale 0.025.

        Knobs in ``INERT_GUMBEL_KNOBS`` are excluded unconditionally: printing
        a value the search cannot act on as "realized" is what made a c_puct
        Swiss look like a measurement (audit 2026-08-03, F2).
        """
        from chess_anti_engine.mcts.gumbel import (
            INERT_GUMBEL_KNOBS,
            PLAY_SEARCH_DEFAULTS,
            GumbelConfig,
        )

        base = GumbelConfig()
        out: dict[str, float | int | str] = {}
        overrides = self.search_overrides()
        keys = (set(PLAY_SEARCH_DEFAULTS) | set(overrides)) - INERT_GUMBEL_KNOBS
        for key in sorted(keys):
            value = overrides[key] if key in overrides else getattr(base, key, None)
            if key in _GUMBEL_STR_CHOICES and isinstance(value, str):
                out[key] = value
                continue
            if not isinstance(value, (int, float)):
                raise SystemExit(
                    f"gumbel knob {key!r} is not a numeric GumbelConfig field "
                    f"(got {value!r}); --*-gumbel keys must be replaceable fields. "
                    "If this is a NEW GumbelConfig field, the training shape "
                    "carries it by default (the complement rule) and a "
                    "non-numeric one has to be classified into "
                    "CHECKPOINT_OWNED_GUMBEL_FIELDS or ARENA_OWNED_GUMBEL_FIELDS "
                    "first. Refusing rather than dropping it is deliberate."
                )
            out[key] = value
        return out

    def as_record(self) -> dict:
        return {
            "shape": self.shape,
            "source": self.source,
            "gumbel": dict(self.realized_gumbel()),
            "vloss_weight": self.vloss_weight,
            "target_batch": self.target_batch,
            "tree_reuse": self.tree_reuse,
            # Only when set, so every other side's record and log fingerprint is unchanged.
            **({} if self.interior_puct is None else {
                "interior_puct": {"c_puct": self.interior_puct[0], "fpu_reduction": self.interior_puct[1]}}),
        }

    def describe(self) -> str:
        knobs = " ".join(f"{k}={v}" for k, v in self.realized_gumbel().items())
        return (
            f"shape={self.shape} vloss_weight={self.vloss_weight} "
            f"target_batch={self.target_batch} tree_reuse={self.tree_reuse} "
            + ("" if self.interior_puct is None else "interior_puct=c_puct:{},fpu_reduction:{} ".format(*self.interior_puct))
            + f"{knobs} [{self.source}]"
        )


def production_config() -> LiveConfig:
    """THE resolution. Every consumer in this file goes through it.

    ⚑ There used to be two: a module constant ``PRODUCTION_CONFIG`` resolved at
    IMPORT time, which backed the openings default, the banked config digest
    and every provenance string, and a separate call-time
    ``load_live_config()`` that backed the search shape. The commit that
    introduced the second one claimed it had removed the first. It had not, and
    a divergence between them is not cosmetic: the arena would have banked a
    digest of file A into a result record describing a search built from file
    B, and the record is the artifact every later reading is joined against.

    So the constant is gone. What remains is this function, resolved at CALL
    time from ``$CHESS_ANTI_ENGINE_LIVE_CONFIG`` with the in-tree copy as a
    reported, NON-authoritative fallback. Call time rather than import time
    because the env var is the mechanism production actually uses (see
    ``scripts/train.sh``) and an import-time read is decided by whichever
    module happened to import first. It is deliberately NOT memoized either:
    a cache is a second source of truth with extra steps, and the resolution
    is a `stat` plus a yaml parse.
    """
    from chess_anti_engine.eval.production_shape import (
        load_config_file,
        load_live_config_or_reason,
    )

    live, reason = load_live_config_or_reason()
    if live is not None:
        return live
    fallback, fallback_reason = load_config_file(
        IN_TREE_CONFIG,
        provenance=f"in-tree fallback; the live config is unavailable ({reason})",
        authoritative=False,
    )
    if fallback is None:
        raise SystemExit(
            f"[shape] no production config could be read: {reason}; "
            f"{fallback_reason}"
        )
    return fallback


def production_config_path() -> Path:
    """The file ``production_config()`` resolved. Same resolution, path only."""
    return production_config().path


def production_config_flat() -> tuple[dict, Path, bool]:
    """``(flat config, path it came from, is it the LIVE file)``."""
    cfg = production_config()
    return cfg.flat, cfg.path, cfg.authoritative


def production_selfplay_configs(flat: dict | None = None) -> dict:
    """The selfplay config bundle a distributed worker actually builds.

    Runs the whole real channel — yaml -> live-yaml validator ->
    ``build_recommended_worker`` (the ONLY way a knob reaches a worker) ->
    ``WorkerSession._build_selfplay_configs`` — instead of reading yaml keys
    directly, so the arena's training shape cannot drift from the search
    production runs. A knob the reco does not publish resolves to the worker's
    own default HERE TOO, which is the honest answer: an unpublished knob is
    not what production runs, whatever the yaml says.

    Reads the config in THIS tree; run the arena from the live tree to price
    the live run. NOT the ``TrialConfig``/``_play_batch_kwargs`` path: that one
    silently drops ``gumbel_vloss_weight`` (no such TrialConfig field), which
    is the in-process-selfplay half of the same defect family.
    """
    import logging
    import threading
    from types import SimpleNamespace

    from chess_anti_engine.model import ModelConfig
    from chess_anti_engine.tune.distributed_runtime import build_recommended_worker
    from chess_anti_engine.worker import WorkerSession

    if flat is None:
        flat, _path, _live = production_config_flat()
    # sf_nodes / mcts_simulations are supplied by the publisher (PID budget and
    # sim ramp), not read from the config; mirror the config's own values so
    # nothing here depends on the live controller state.
    reco = build_recommended_worker(
        config=flat,
        model_cfg=ModelConfig(),
        sf_nodes=int(flat.get("sf_nodes", 5000) or 5000),
        mcts_simulations=int(flat.get("mcts_simulations", 32) or 32),
    )
    # `_build_selfplay_configs` reads only these session fields (see
    # tests/test_selfplay_gumbel_c_scale.py); a full session would need a
    # broker, a model and a Stockfish binary.
    session = object.__new__(WorkerSession)
    session.log = logging.getLogger("arena.production_search_config")
    session.args = SimpleNamespace()
    session.opening_book_path = None
    session.opening_book_path_2 = None
    session.opening_fen_list_path = None
    session._dole_lock = threading.Lock()
    cfgs, _sf_args = WorkerSession._build_selfplay_configs(session, reco)
    return cfgs


def production_selfplay_search_config(flat: dict | None = None):
    """The selfplay ``SearchConfig`` half of :func:`production_selfplay_configs`.

    ⚑ Takes ``flat`` so a caller that already resolved the config does not
    resolve it a second time -- ``production_config()`` is deliberately not
    memoized, so calling the no-arg form twice is two stats and two yaml parses
    of a file that can change between them.
    """
    return production_selfplay_configs(flat)["search"]


def production_selfplay_gumbel_config(cfgs: dict | None = None):
    """The ``GumbelConfig`` production selfplay actually searches with.

    Built by ``selfplay.network_turn.build_selfplay_gumbel_config`` — THE
    mapping the production path calls, not a re-implementation of it. This is
    the whole structural fix: the arena's training shape is now read off this
    object, so "which knobs does production set" stopped being a question the
    arena answers from memory. ``simulations`` is arena-owned and passed here
    only because the mapping requires it; it is excluded from what is carried.

    ``cfgs`` lets a caller that already built the bundle pass it in rather than
    re-running the yaml -> reco -> worker channel, which is not cheap.
    """
    from chess_anti_engine.selfplay.network_turn import build_selfplay_gumbel_config

    if cfgs is None:
        cfgs = production_selfplay_configs()
    return build_selfplay_gumbel_config(
        search=cfgs["search"], game=cfgs["game"], simulations=1,
    )


def _assert_training_shape_is_production(
    gumbel: dict[str, float | str],
    flat: dict,
    cfg: LiveConfig | None = None,
    *,
    vloss_weight: int,
    target_batch: int,
) -> None:
    """Prove `--search-shape training` reproduces production selfplay's search.

    ``flat`` is the config the arena ITSELF read — passed in rather than
    re-resolved, so the guard cannot end up checking against a different file
    than the shape was built from.

    Note the guard deliberately crosses production paths: the arena builds its
    shape through the DISTRIBUTED worker channel (``build_recommended_worker``
    -> ``WorkerSession._build_selfplay_configs``), while the reference comes
    from the in-process channel (``TrialConfig`` -> ``_play_batch_kwargs`` ->
    ``build_selfplay_gumbel_config``). Both are production; a knob published by
    one and dropped by the other shows up here as a diff, which is a defect
    worth stopping on rather than a false alarm to suppress.

    The instrument being shared with the criterion is the point: ``gumbel`` is
    the dict ``match.py`` will ``dataclasses.replace`` onto a ``GumbelConfig``,
    so this applies it to a ``GumbelConfig`` exactly as the arena will and
    compares the RESULT against the config production's own builder produces.
    It never asks "is this key present" — presence proved nothing when the
    value was a stale literal.

    ``vloss_weight`` / ``target_batch`` are required keyword arguments rather
    than optional extras: they reach the C runner as function arguments, they
    have no ``GumbelConfig`` field, and a guard that compared only the dict
    would be blind to exactly the pair this arena has always carried and the
    audit did not. Making them mandatory means a caller cannot half-check.

    The failing input is easy to name: set any move-affecting search key in the
    live yaml that this dict does not carry (or leave one stale), and the diff
    is non-empty. ``tests/test_production_shape_guard.py`` produces exactly
    that.
    """
    import dataclasses as _dc

    from chess_anti_engine.eval.production_shape import (
        assert_matches_production,
        format_shape_table,
        production_search_shape,
    )
    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.selfplay.network_turn import SelfplaySearchShape

  # `cfg` is the resolution the CALLER already made, so the header names the
  # file `flat` came out of. Falling back to `production_config()` when a test
  # drives the guard directly is safe for the same reason the constant was not:
  # it is the same resolver, so it cannot land on a different file.
    resolved = cfg if cfg is not None else production_config()
    print(resolved.header(), flush=True)
    if not resolved.authoritative:
        print(
            "[shape] WARNING: the config above is NOT the live one "
            f"({resolved.provenance}); it is stale by construction outside the "
            "live working tree, so the comparison below proves only that this "
            "arena agrees with THAT file.",
            flush=True,
        )
    prod = production_search_shape(
        flat, simulations=int(GumbelConfig().simulations),
    )
    realized = SelfplaySearchShape(
        cfg=_dc.replace(GumbelConfig(), **gumbel),
        vloss_weight=int(vloss_weight),
        target_batch=int(target_batch),
    )
    print(
        "[shape] --search-shape training: realized vs production selfplay\n"
        + format_shape_table(realized, prod, exempt=ARENA_SHAPE_DEVIATIONS),
        flush=True,
    )
    assert_matches_production(
        realized, prod, exempt=ARENA_SHAPE_DEVIATIONS,
        where="--search-shape training",
    )


def _warn_noise_schedule_deviation(base: SideSearch, *, add_noise: bool) -> None:
    """Say what a training arena does about production's per-ply noise schedule.

    ⚑ THE ONE THING THE FIELD DIFF STRUCTURALLY CANNOT CHECK. Production's root
    noise is ``_scheduled_gumbel_scale``: 0.75 for selfplay, 0.25 for
    curriculum, decaying to ``gumbel_scale_after`` over
    ``gumbel_scale_decay_moves`` from ``gumbel_scale_decay_start_move``. It is
    applied as a per-GAME, per-PLY ``per_game_gumbel_scale`` list OUTSIDE
    ``build_selfplay_gumbel_config``, so ``GumbelConfig.gumbel_scale`` — the
    only thing a shape diff can see — is the flat literal 1.0 on both sides
    and the comparison passes while the arena perturbs roots on nearly every
    move at a scale production only uses before move 12.

    This does not refuse. A flat override dict cannot express a schedule, so
    refusing would remove ``--search-shape training`` rather than fix it, and
    ``value_regret.py`` sets the precedent for reporting an unrepresentable
    divergence instead of pretending it is absent. What it must not do is stay
    silent, which is what an exemption reason reading "an arena must be
    deterministic per seed" achieved while noise was on by default.
    """
    from chess_anti_engine.mcts.gumbel import GumbelConfig

    if base.shape != "training":
        return
    flat, _path, _live = production_config_flat()
    search = production_selfplay_search_config(flat)
    if not add_noise:
        print(
            "[shape] --search-shape training with --no-gumbel-noise: root "
            "noise OFF, production runs it ON (selfplay scale "
            f"{float(search.gumbel_scale)}, curriculum "
            f"{float(search.curriculum_gumbel_scale)}). DELIBERATE deviation "
            "— a deterministic-per-seed arena. Not production play behaviour.",
            flush=True,
        )
        return
    print(
        "[shape] ⚑ --search-shape training with root noise ON: the arena uses "
        f"the FLAT GumbelConfig scale {float(GumbelConfig().gumbel_scale)} on "
        "every ply, while production uses a per-ply SCHEDULE it cannot "
        f"express — selfplay {float(search.gumbel_scale)} -> "
        f"{float(search.gumbel_scale_after)} over "
        f"{int(search.gumbel_scale_decay_moves)} moves from move "
        f"{int(search.gumbel_scale_decay_start_move)}, curriculum "
        f"{float(search.curriculum_gumbel_scale)} -> "
        f"{float(search.curriculum_gumbel_scale_after)}. The shape table above "
        "CANNOT check this: the schedule is applied outside "
        "build_selfplay_gumbel_config, so no GumbelConfig field carries it. "
        "This run's root perturbations differ from production's on nearly "
        "every move. Pass --no-gumbel-noise for a deterministic arena, or read "
        "the result as 'the training shape with unscheduled root noise'.",
        flush=True,
    )


def resolve_search_shape(shape: str) -> SideSearch:
    """Turn ``play``/``training`` into the concrete knobs each one means."""
    from chess_anti_engine.mcts.gumbel import (
        PLAY_SEARCH_DEFAULTS,
        PLAY_SEARCH_TARGET_BATCH,
        PLAY_SEARCH_VLOSS_WEIGHT,
    )

    if shape == "play":
        return SideSearch(
            shape="play",
            source="mcts.gumbel PLAY_SEARCH_DEFAULTS + PLAY_SEARCH_VLOSS_WEIGHT",
            gumbel={
                k: (int(v) if k in _GUMBEL_INT_KEYS else float(v))
                for k, v in PLAY_SEARCH_DEFAULTS.items()
            },
            vloss_weight=int(PLAY_SEARCH_VLOSS_WEIGHT),
            target_batch=int(PLAY_SEARCH_TARGET_BATCH),
        )
    if shape == "training":
      # ⚑ ONE resolution and ONE bundle build, shared by the shape, by the
      # `search` half and by the guard that checks them. Both halves used to be
      # taken through their no-arg forms, which re-`stat`ed and re-parsed the
      # yaml and re-ran the (not cheap) yaml -> reco -> worker channel a second
      # time -- so the dict the arena SEARCHES with came from a different read
      # of the file than the digest, header and `search` it is reported under.
      # A yaml edited between the two reads makes the guard refuse a shape that
      # was never inconsistent. `production_selfplay_search_config`'s own
      # docstring states the rule; this is the call site that broke it.
        cfg = production_config()
        flat, config_path = cfg.flat, cfg.path
        cfgs = production_selfplay_configs(flat)
        search = cfgs["search"]
        # DERIVED, never restated. Every GumbelConfig field that is neither
        # arena-owned nor checkpoint-owned is copied from the config production
        # itself builds, so a knob promoted into the yaml reaches the arena with
        # no edit here.
        #
        # ⚑⚑ A HAND-WRITTEN LIST HERE IS CONFIG-DEPENDENT, AND THAT IS WHY IT
        # CANNOT SHIP ON THIS BRANCH. The six-key literal this replaces is
        # correct only while every OTHER carried field already equals production
        # at its `GumbelConfig` default. That holds on main's yaml and is FALSE
        # on the live one: production here sets `target_max_visit_cap` 5 (default
        # 0) and `target_untempered_prior` True (default False), so the literal
        # would run `--search-shape training` at 0/False and measure a search
        # production does not run. Restating knobs by hand is exactly what let
        # those two drift for five days already.
        prod = production_selfplay_gumbel_config(cfgs)
        gumbel = {
            name: getattr(prod, name) for name in training_shape_carried_fields()
        }
        _assert_training_shape_is_production(
            gumbel, flat, cfg,
            vloss_weight=int(search.gumbel_vloss_weight),
            target_batch=int(search.gumbel_target_batch),
        )
        return SideSearch(
            shape="training",
            source=f"{config_path.name} -> reco -> worker SearchConfig",
          # The SAME object the guard above checked. It was briefly a second
          # copy of the literal, which meant the guard verified a dict the
          # arena did not use — this repo's signature defect, reintroduced by
          # the commit that was fixing it.
            gumbel=gumbel,
            vloss_weight=int(search.gumbel_vloss_weight),
            target_batch=int(search.gumbel_target_batch),
        )
    raise SystemExit(f"--search-shape must be one of {SEARCH_SHAPES}, got {shape!r}")



def overrides_with_volatility(
    side: SideSearch, vol: dict[str, float] | None,
) -> dict[str, float | str]:
    """The shape's knobs with an EXPLICIT ``--volatility-*`` request layered ON TOP.

    ⚑ Precedence, and it is not academic. ``pick_moves_for_boards`` builds its
    ``GumbelConfig`` from the dedicated volatility ARGUMENTS first and applies
    ``gumbel_overrides`` afterwards via ``dataclasses.replace``, so the override
    dict WINS. While the training shape carried three knobs that was harmless.
    The moment it became exhaustive it started carrying
    ``volatility_q_scale`` / ``volatility_fpu`` / ``volatility_anchor`` at
    production's values (0.0 today), which would silently reset an explicit
    ``--volatility-q-scale 0.5`` back to zero, keep the run on the C path, and
    report a volatility arena that never ran a volatility search.

    That is the accepted-then-ignored defect this file exists to prevent,
    reintroduced by the fix for a different instance of it. So the two are merged
    in ONE place, explicit request last, and both play loops call this rather
    than passing the shape and the flags down separate parameters where only
    their arrival order decides the winner.
    """
    return {**side.search_overrides(), **(vol or {})}


def apply_search_overrides(
    base: SideSearch,
    *,
    spec: str | None = None,
    vloss_weight: int | None = None,
    target_batch: int | None = None,
    interior_puct: str | None = None,
) -> SideSearch:
    """Layer per-side CLI overrides on top of a resolved shape."""
    import dataclasses

    from chess_anti_engine.mcts.gumbel import INERT_GUMBEL_KNOBS, GumbelConfig

    fields = {f.name for f in dataclasses.fields(GumbelConfig)}
    bool_fields = {f.name for f in dataclasses.fields(GumbelConfig) if isinstance(f.default, bool)}
    gumbel = dict(base.gumbel)
    extra: list[str] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--*-gumbel: expected k=v pairs, got {part!r}")
        k, v = part.split("=", 1)
        k = k.strip()
        if k not in fields:
            # Caught here rather than by `dataclasses.replace` several minutes
            # into the run, after both checkpoints have loaded and compiled.
            raise SystemExit(
                f"--*-gumbel: {k!r} is not a GumbelConfig field. Valid keys: "
                f"{', '.join(sorted(fields))}"
            )
        if k in INERT_GUMBEL_KNOBS:
            # Accepting it would produce a perfectly reproducible null that
            # reads as a measurement: the PUCT descent these drive is
            # unreachable while full_tree is True (audit 2026-08-03, F2).
            raise SystemExit(
                f"--*-gumbel: {k!r} cannot affect a Gumbel search and is refused. "
                "It drives the PUCT descent, which GumbelConfig.full_tree=True "
                "makes unreachable (play-path audit 2026-08-03 F2; repro "
                "scratchpad/code_audit_20260803/repro_inert_knobs.py). A Swiss "
                "over it would return a flat null and read as a measurement."
            )
        if k in bool_fields:
            gumbel[k] = _parse_gumbel_bool(k, v)
            extra.append(part)
            continue
        if k in _GUMBEL_STR_CHOICES:
            v = v.strip()
            if v not in _GUMBEL_STR_CHOICES[k]:
                raise SystemExit(
                    f"--*-gumbel: {k}={v!r}; pass one of {', '.join(_GUMBEL_STR_CHOICES[k])}"
                )
            gumbel[k] = v
            extra.append(part)
            continue
        try:
            gumbel[k] = int(v) if k in _GUMBEL_INT_KEYS else float(v)
        except ValueError:
            # `int("2.5")` and `float("abc")` both land here. Refused in this
            # function's own style rather than as a raw traceback: an int knob
            # given 2.5 would otherwise have been truncated to 2 by the
            # consumer if it parsed, which is the same silent-value defect.
            raise SystemExit(
                f"--*-gumbel: {k}={v!r} is not "
                f"{'an integer' if k in _GUMBEL_INT_KEYS else 'a number'}"
            ) from None
        extra.append(part)
    if vloss_weight is not None:
        extra.append(f"vloss_weight={int(vloss_weight)}")
    if target_batch is not None:
        extra.append(f"target_batch={int(target_batch)}")
    interior = base.interior_puct
    if interior_puct is not None:
        try:
            c_puct, fpu = (float(x) for x in interior_puct.split(","))
        except ValueError:
            raise SystemExit(f"--*-interior-puct: expected C_PUCT,FPU_REDUCTION, got {interior_puct!r}") from None
        interior = (c_puct, fpu)
        extra.append(f"interior_puct={interior_puct}")
    source = base.source if not extra else f"{base.source} + CLI({','.join(extra)})"
    return SideSearch(
        shape=base.shape,
        source=source,
        gumbel=gumbel,
        vloss_weight=base.vloss_weight if vloss_weight is None else int(vloss_weight),
        target_batch=base.target_batch if target_batch is None else int(target_batch),
        tree_reuse=base.tree_reuse,
        interior_puct=interior,
    )


# ---------------------------------------------------------------------------
# Pentanomial bookkeeping + Elo math
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PentanomialSummary:
    """Pentanomial match summary from the candidate's point of view."""

    counts: tuple[int, int, int, int, int]  # WW, WD/DW, DD+WL, LD/DL, LL
    pairs: int
    games: int
    score: float           # mean per-game score in [0, 1]
    score_se: float | None  # None when fewer than two pairs
    interval_status: str
    elo: float | None
    elo_ci95: tuple[float | None, float | None]


def game_scores_to_pair_scores(game_scores: list[float]) -> list[float]:
    """Collapse per-game candidate scores (1/0.5/0) into per-pair scores.

    Games must be ordered so that ``game_scores[2*i]`` and
    ``game_scores[2*i + 1]`` are the two colorings of opening pair ``i``.
    """
    if len(game_scores) % 2 != 0:
        raise ValueError(f"need an even number of games, got {len(game_scores)}")
    for s in game_scores:
        if s not in (0.0, 0.5, 1.0):
            raise ValueError(f"per-game score must be 0, 0.5 or 1, got {s}")
    return [
        game_scores[i] + game_scores[i + 1]
        for i in range(0, len(game_scores), 2)
    ]


def complete_pair_scores(game_scores: list[float | None]) -> list[float]:
    """Pair scores for the openings where BOTH colorings finished.

    ``None`` means "this game did not finish" — an unstarted queue entry or a
    game still in flight when a ``--max-seconds`` deadline stopped the loop.
    Such a pair is DROPPED, never imputed: scoring an unfinished game as a draw
    would let a truncated run claim pairs it never played, which is precisely
    the "a number that does not mean what its name says" defect the arena's own
    games column exists to avoid.
    """
    out: list[float] = []
    for i in range(0, len(game_scores) - len(game_scores) % 2, 2):
        w, b = game_scores[i], game_scores[i + 1]
        if w is not None and b is not None:
            out.append(w + b)
    return out


def pentanomial_counts(pair_scores: list[float]) -> tuple[int, int, int, int, int]:
    """Bin pair scores into (WW, WD/DW, DD+WL, LD/DL, LL) counts."""
    counts = [0, 0, 0, 0, 0]
    for s in pair_scores:
        try:
            counts[PAIR_SCORES.index(s)] += 1
        except ValueError:
            raise ValueError(f"pair score must be one of {PAIR_SCORES}, got {s}") from None
    return (counts[0], counts[1], counts[2], counts[3], counts[4])


def _elo_from_score(score: float) -> float | None:
    if not 0.0 < score < 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0) + 0.0  # +0.0 normalizes -0.0


def summarize_pentanomial(
    counts: tuple[int, int, int, int, int], *, z: float = 1.96,
) -> PentanomialSummary:
    """Elo point estimate + CI from pentanomial pair counts.

    The pair is the sampling unit: per-pair normalized scores are
    x in {1, 0.75, 0.5, 0.25, 0} and the normal-approximation interval uses
    the empirical variance of x across pairs. This accounts for within-pair
    correlation that a per-game variance would miss. The interval is
    unavailable when fewer than two pairs or zero empirical variance leaves no
    evidence about between-pair uncertainty.
    """
    n = sum(counts)
    if n <= 0:
        raise ValueError("no pairs")
    xs = tuple(s / 2.0 for s in PAIR_SCORES)
    mu = sum(c * x for c, x in zip(counts, xs)) / n
    if n > 1:
        var = sum(c * (x - mu) ** 2 for c, x in zip(counts, xs)) / (n - 1)
        se = math.sqrt(var / n)
        if var > 0.0:
            lo, hi = mu - z * se, mu + z * se
            elo_ci95 = (_elo_from_score(lo), _elo_from_score(hi))
            interval_status = "available_normal_approximation"
        else:
            elo_ci95 = (None, None)
            interval_status = "unavailable_zero_empirical_variance"
    else:
        # A single pair has no empirical variance estimate. Reporting zero
        # would turn an uninformative sample into a point-width CI.
        se = None
        elo_ci95 = (None, None)
        interval_status = "unavailable_insufficient_pairs"
    return PentanomialSummary(
        counts=counts,
        pairs=n,
        games=2 * n,
        score=mu,
        score_se=se,
        interval_status=interval_status,
        elo=_elo_from_score(mu),
        elo_ci95=elo_ci95,
    )


# ---------------------------------------------------------------------------
# Optional GSPRT early stop
# ---------------------------------------------------------------------------
#
# OFF unless --sprt is given, and off means OFF: no monitor is built, no play
# loop takes a different branch, and the JSONL record grows no key. This is a
# standing instrument with banked readings, so the fixed-N default has to stay
# byte-comparable with every row already in runs/arena_results.jsonl.
#
# The math lives in chess_anti_engine/eval/sprt.py (Van den Bergh's pentanomial
# GSPRT, the formulation fishtest uses); what lives HERE is only the wiring —
# WHERE the boundary is checked, and what is printed and banked when it fires.
#
# All loops submit completed observations with canonical pair IDs. The monitor
# buffers gaps and checks each declared prefix look in order. A chunk/rolling
# reap can release several looks; the first crossing owns the scored prefix.
# Already finished or in-flight suffix games remain separately accounted for.
SPRT_GRANULARITY_PAIR = "pair"
SPRT_GRANULARITY_CHUNK = "chunk"


def sprt_should_stop(
    sprt: SprtMonitor | None, new_pair_scores: Sequence[float], *, where: str,
    pair_ids: Sequence[int] | None = None,
) -> bool:
    """Fold ``new_pair_scores`` into the running GSPRT; True means stop now.

    ``new_pair_scores`` is what THIS invocation has completed; the monitor holds
    the resumed pairs and re-fits the statistic over the union, so a resumed run
    decides on the whole match rather than on its own tail.
    """
    if sprt is None:
        return False
    if sprt.update(new_pair_scores, pair_ids=pair_ids) is None:
        return False
    print(
        f"[arena] SPRT boundary CROSSED in the {where} loop after "
        f"{sprt.pairs} complete pair(s): LLR {sprt.llr:+.4f} "
        f"(H0 <= {sprt.spec.bound_h0:+.4f}, H1 >= {sprt.spec.bound_h1:+.4f}) "
        f"-> {sprt.verdict}. Stopping; remaining pairs are NOT played.",
        flush=True,
    )
    return True


def announce_sprt_armed(sprt: SprtMonitor | None, *, where: str) -> None:
    """Print the boundary the LOOP received, from the loop's own object.

    Read off the monitor the play loop was handed rather than off the CLI
    string, so a --sprt that never reached the consumer cannot print as though
    it had. That distinction is this repo's signature defect, and a flag that is
    accepted, echoed at startup and then never consulted would look identical
    from the console without this line.
    """
    if sprt is None:
        return
    print(
        f"[arena] SPRT ARMED in the {where} loop "
        f"(checked at {sprt.granularity} granularity, "
        f"{sprt.pairs} pair(s) already banked): {sprt.spec.describe()}",
        flush=True,
    )


# Keep the stopping specification beside the game settings so fixed-N headers
# and fingerprints remain unchanged. Resume validates the specification exactly.
SPRT_LOG_INFO_KEY = "sprt"
# The game-log header's NON-fingerprinted record of which bytes were played:
# sha256 of both seats (every file a seat is made of) and of the openings
# source. Outside ``settings`` so a log written before it existed still resumes;
# checked on resume whenever the log carries it.
PROVENANCE_LOG_INFO_KEY = "provenance"


def hybrid_engine_name(name: str, seat: SeatValue | None) -> str:
    """A default PGN engine name that cannot collide with the plain seat's.

    Two players with one name are ONE player in a pooled Ordo fit, so a hybrid
    seat without an explicit ``--pgn-*-name`` gets a suffix naming its value.
    """
    if seat is None or not seat.active:
        return name
    suffix = ""
    if seat.value_from is not None:
        suffix += "+V" + engine_name_from_checkpoint(seat.value_from, fallback="value")
    if seat.recal is not None:
        suffix += f"+recal({seat.recal[0]:g},{seat.recal[1]:g})"
    return name + suffix


def seat_value_pgn_tags(provenance: Mapping[str, Any]) -> dict[str, str]:
    """PGN tags naming each hybrid seat's value-from checkpoint, its sha256 and [T, b]."""
    tags: dict[str, str] = {}
    for role, prefix in (("candidate", "Candidate"), ("reference", "Reference")):
        block = (provenance.get(role) or {}).get("value")
        if not block:
            continue
        tags[f"{prefix}SHA256"] = str((provenance.get(role) or {}).get("sha256"))
        vf = block.get("value_from")
        if vf is not None:
            tags[f"{prefix}ValueFrom"] = str(vf.get("path"))
            tags[f"{prefix}ValueFromSHA256"] = str(vf.get("sha256"))
        if block.get("recal") is not None:
            t, b = block["recal"]
            tags[f"{prefix}ValueRecal"] = f"T={float(t)!r},b={float(b)!r}"
    return tags


def _path_provenance(path: str, flag: str) -> dict[str, Any]:
    try:
        return seat_provenance(path)
    except ProvenanceError as exc:
        if Path(path).exists():
            raise SystemExit(f"[arena] {flag}: {exc}") from exc
        return {"path": str(path), "sha256": None, "files": []}


def seat_value_provenance(seat: SeatValue, *, role: str) -> dict[str, Any]:
    """A hybrid seat's value block: the value-from checkpoint's sha256 and the recalibration."""
    return {
        "value_from": (None if seat.value_from is None
                       else _path_provenance(seat.value_from, f"--{role}-value-from")),
        "recal": None if seat.recal is None else [float(seat.recal[0]), float(seat.recal[1])],
    }


def arena_provenance(
    candidate: str, reference: str, openings_source: str | None, *,
    value_candidate: SeatValue | None = None, value_reference: SeatValue | None = None,
) -> dict[str, Any]:
    """sha256 of what each seat loads and of the openings source, computed once per run.

    A seat path that does not exist is recorded with ``sha256: null`` (the
    loader then fails on it in a real run; the test doubles never load it). A
    seat that exists but cannot be hashed consistently -- a JSON spec whose
    recorded ``<key>_sha256`` disagrees with the file it names -- is refused:
    the spec would otherwise claim nets it does not load.

    A seat whose value is not its own (``--<role>-value-from`` /
    ``--<role>-value-recal``) also carries a ``value`` block: the value-from
    checkpoint's provenance and ``[T, b]``. A plain seat has no ``value`` key,
    so a plain log's header is unchanged.
    """
    out: dict[str, Any] = {}
    for role, path, seat in (("candidate", candidate, value_candidate),
                             ("reference", reference, value_reference)):
        out[role] = _path_provenance(path, f"--{role}")
        if seat is not None and seat.active:
            out[role]["value"] = seat_value_provenance(seat, role=role)
    out["openings_sha256"] = openings_sha256(openings_source)
    return out


def _value_signature(block: Mapping[str, Any] | None) -> tuple[Any, Any] | None:
    if not block:
        return None
    vf = block.get("value_from")
    return ((None if vf is None else vf.get("sha256")), block.get("recal"))


def provenance_differences(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """The provenance fields a resume would silently change, as readable lines."""
    diffs = []
    for role in ("candidate", "reference"):
        was = (recorded.get(role) or {}).get("sha256")
        now = (current.get(role) or {}).get("sha256")
        if was != now:
            diffs.append(f"{role} sha256 {was} -> {now}")
        was_files = [(f.get("role"), f.get("sha256")) for f in (recorded.get(role) or {}).get("files") or []]
        now_files = [(f.get("role"), f.get("sha256")) for f in (current.get(role) or {}).get("files") or []]
        if was == now and was_files != now_files:
            diffs.append(f"{role} member files {was_files} -> {now_files}")
        was_value = _value_signature((recorded.get(role) or {}).get("value"))
        now_value = _value_signature((current.get(role) or {}).get("value"))
        if was_value != now_value:
            diffs.append(f"{role} value (value-from sha256, recal) {was_value} -> {now_value}")
    if recorded.get("openings_sha256") != current.get("openings_sha256"):
        diffs.append(f"openings sha256 {recorded.get('openings_sha256')} -> {current.get('openings_sha256')}")
    return diffs


SPRT_SPEC_FIELDS = ("elo0", "elo1", "alpha", "beta")


def _is_the_number(recorded: object, want: float) -> bool:
    """``recorded`` IS the number ``want``.

    A missing key, a null, or a string that happens to spell the number are all
    DIFFERENCES: a header can be hand-edited, and coercing whatever it holds into
    a float here would let a malformed spec read as a match. Bools are excluded
    because ``True == 1.0`` in Python and a boolean elo is not a match either.
    """
    if isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
        return False
    return float(recorded) == float(want)


def require_same_sprt_spec(
    recorded: Mapping[str, Any] | None, current: SprtSpec | None,
) -> None:
    """A resume continues the same stopping rule, never a new interpretation."""
    if recorded is None and current is None:
        return
    if recorded is not None and current is not None:
        want = current.as_record()
        numeric = (*SPRT_SPEC_FIELDS, "first_pairs", "step_pairs")
        if (recorded.get("sampling") == want["sampling"]
                and all(_is_the_number(recorded.get(k), want[k]) for k in numeric)):
            return
    raise SystemExit(
        "--resume: SPRT specification or canonical-prefix protocol differs; "
        "fixed-N/sequential conversion and changed hypotheses/look schedules "
        "are not resumable. Preserve the original bank and start a new test."
    )


# ---------------------------------------------------------------------------
# Crash-resilient game log + resume
# ---------------------------------------------------------------------------
#
# Every FINISHED game is appended to a JSONL log and flushed before the next
# ply is played, so a crash loses only the games still in flight. 2026-08-21: a
# 128-game compiled arena OOMed at ply 20 with ZERO games persisted, and the
# relaunch lost its first minutes the same way — the run's only durable output
# was written after the last game.
#
# --resume replays nothing that finished. The unit it keeps is the PAIR, not
# the game: pentanomial scoring is pair-based, so a pair with only one coloring
# played is DISCARDED and replayed in full. Keeping the orphan half would fold
# a single-color result into a pair-score bin and quietly bias the very
# color-balance the paired design exists to remove.

def score_from_result(result: str, *, a_is_white: bool) -> float:
    """Candidate-POV score from a PGN result string.

    ``"*"`` maps to 0.5 to match the play loops, which score an unfinished
    max-plies game as a draw and WRITE it as ``1/2-1/2`` (Ordo discards ``*``,
    which would give the pooled fit a different population than the
    pentanomial).
    """
    if result not in ("1-0", "0-1", "1/2-1/2", "*"):
        raise ValueError(f"invalid result {result!r}")
    if result in ("1/2-1/2", "*"):
        return 0.5
    win = "1-0" if a_is_white else "0-1"
    return 1.0 if result == win else 0.0


COMPILE_UNKNOWN = "unknown"
HOIST_UNKNOWN = "unknown"


def graphs_can_run(*, device: str, eval_max_batch: int, volatility: bool) -> bool:
    """Whether a matched_sims arena gets a hoisted evaluator the eager-forward
    CUDA graphs can serve: CUDA, the hoist on (``--eval-max-batch`` > 0) and no
    ``--volatility-*`` (that side searches on the Python path, unhoisted).
    torch.compile is the remaining exclusion, applied by the callers."""
    return bool(str(device).startswith("cuda") and int(eval_max_batch) > 0 and not volatility)


def compile_tag(compile_models: bool, *, mode: str) -> str:
    """What a game row records about the invocation's ``torch.compile`` state.

    ``matched_time`` plays through UCI subprocesses that build their own
    engine, so ``compile_models`` never reaches those games: it records
    ``"n/a"`` rather than the resolved flag, which would otherwise flip with
    free VRAM between two attempts and report a mix that cannot exist.
    """
    if mode != "matched_sims":
        return "n/a"
    return "on" if compile_models else "off"


def row_compile_tag(row: Mapping[str, Any]) -> str:
    """The compile tag of one game row; ``"unknown"`` for pre-2026-08 logs."""
    value = row.get("compile", COMPILE_UNKNOWN)
    return COMPILE_UNKNOWN if value is None else str(value)


def hoist_tag(
    eval_max_batch: int, *, mode: str, no_hoist: str | None, uncapped_leaf_rows: int,
) -> str:
    """What a game row records about the invocation's evaluator hoist.

    Recorded for the same reason ``compile`` is: it is deliberately OUTSIDE the
    resume fingerprint (a pre-hoist log must stay resumable under post-hoist
    code), and it can change the arithmetic that plays the games. Unlike
    compile, it can change the SEARCH: below the uncapped leaf-buffer size the
    C tree flushes and re-batches (ABI >= 11; older builds backed surplus
    leaves up with the root's Q instead of evaluating them).

    So the tag is the effective configuration, not the raw flag:
    ``"n/a"`` off the matched_sims path, ``"off"`` when no evaluator is hoisted,
    ``"4096"`` when the cap cannot bind, and ``"128<4096"`` when it does — the
    one form that has to be distinguishable in a log years later.
    """
    if mode != "matched_sims":
        return "n/a"
    if no_hoist is not None:
        return "off"
    cap = int(eval_max_batch)
    if cap < int(uncapped_leaf_rows):
        return f"{cap}<{int(uncapped_leaf_rows)}"
    return str(cap)


def row_hoist_tag(row: Mapping[str, Any]) -> str:
    """The hoist tag of one game row; ``"unknown"`` for rows written before it.

    A missing key is UNKNOWN, never "off": those games were pre-hoist in fact,
    but a default that answers for rows the field never covered is how a
    resumed splice stops being visible. Unknown joining a real tag is a mix,
    which is the honest reading.
    """
    value = row.get("eval_hoist", HOIST_UNKNOWN)
    return HOIST_UNKNOWN if value is None else str(value)


def arena_game_log_settings(
    *,
    mode: str,
    candidate: str,
    reference: str,
    games: int,
    seed: int,
    openings_path: str,
    openings_kind: str,
    opening_plies: int | None,
    sims_candidate: int | None,
    sims_reference: int | None,
    ms_per_move: int | None,
    max_plies: int,
    temperature: float,
    gumbel_add_noise: bool,
    search_candidate: SideSearch | None,
    search_reference: SideSearch | None,
    volatility_candidate: dict[str, float] | None,
    uci_args: str,
    syzygy_path: str | None,
    tb_max_pieces: int,
) -> dict:
    """The settings a resume must MATCH — the population and the ruler.

    Deliberately EXCLUDED: ``max_concurrent_games``, ``rolling``, ``compile``,
    ``device``, ``max_seconds``, ``report_every``, ``label``, ``out``. The
    reason is NOT that all of them are outcome-neutral — ``compile`` and
    ``device`` change the arithmetic that plays the games, and a compiled
    segment and an eager one are not bit-identical. It is that the motivating
    crash was an OOM, whose whole remedy is to retry at a lower
    ``--max-concurrent-games`` or without compile: a fingerprint covering them
    would refuse the one resume this was built for. ``daily_gate_ratchet.sh``
    re-derives ``--compile on|off`` from free VRAM on EVERY attempt while
    always passing ``--resume``, so that mix is routine rather than
    hypothetical. It is not hidden: every game row records the compile setting
    it was played under, and a resume that spans two of them prints a warning
    and sets ``mixed_compile`` in the result record.
    """
    return {
        "mode": mode,
        "candidate": candidate,
        "reference": reference,
        "games": int(games),
        "seed": int(seed),
        "openings": openings_path,
        "openings_kind": openings_kind,
        "opening_plies": None if opening_plies is None else int(opening_plies),
        "sims_candidate": None if sims_candidate is None else int(sims_candidate),
        "sims_reference": None if sims_reference is None else int(sims_reference),
        "ms_per_move": None if ms_per_move is None else int(ms_per_move),
        "max_plies": int(max_plies),
        "temperature": float(temperature),
        "gumbel_add_noise": bool(gumbel_add_noise),
        "search_candidate": None if search_candidate is None else search_candidate.as_record(),
        "search_reference": None if search_reference is None else search_reference.as_record(),
        "volatility_candidate": volatility_candidate,
        "uci_args": uci_args,
        "syzygy": syzygy_path or "",
        "syzygy_max_pieces": int(tb_max_pieces),
        **({"syzygy_protocol": SYZYGY_MATCH_PROTOCOL}
           if syzygy_path is not None else {}),
    }


def draw_rule_log_settings(draw_rule: str, *, strict: bool) -> dict[str, str]:
    """What the game-end draw rule adds to the game-log settings (fingerprint).

    The rule changes which games are draws (#1604): bound in so runs under
    different rules never resume into or pool as each other (the seat-balanced
    pool compares header settings key by key). Added only when not the legacy
    rule, so a log written before the field -- played under ``claimable`` --
    keeps its fingerprint byte for byte. Under ``--syzygy`` the strict search
    changed with the rule too (``SYZYGY_LEAF_DTZ_DRAW``), so a log written under
    ``threefold`` at #1622's merge, before the bound's draw value, does not
    resume into or pool as one written after it; claimable and non-strict
    fingerprints are unchanged."""
    if draw_rule == LEGACY_DRAW_RULE:
        return {}
    added = {"draw_rule": draw_rule}
    if strict:
        added["syzygy_leaf_dtz_draw"] = SYZYGY_LEAF_DTZ_DRAW
    return added


@dataclass(frozen=True)
class ArenaResume:
    """What a game log contributes to a resumed arena."""

    path: Path
    pair_scores: list[float]          # COMPLETE pairs only, by pair id
    complete_pair_ids: list[int]
    orphan_pair_ids: list[int]        # one coloring played: discarded, replayed
    games_loaded: int
    truncated_tail: bool
    # Distinct compile tags of the games this resume KEEPS (orphan halves are
    # replayed, so their tag never reaches the score). "unknown" for rows from
    # a log written before the field existed.
    compile_tags: list[str] = field(default_factory=list)
    # Same contract as compile_tags, for the evaluator hoist.
    hoist_tags: list[str] = field(default_factory=list)
    # The SPRT spec the log's header records, or None when it records none —
    # a fixed-N run. Kept outside the fingerprint but checked strictly on resume.
    sprt_spec: dict[str, Any] | None = None
    # "recorded": the header's provenance matched this invocation's; "absent":
    # a log written before provenance was recorded (resumed, unverifiable);
    # "unchecked": the caller passed no provenance.
    log_provenance: str = "unchecked"


def load_arena_resume(
    path: Path, *, settings: dict, openings: list[chess.Board],
    provenance: Mapping[str, Any] | None = None,
) -> ArenaResume:
    """Load finished pairs from ``path``, refusing anything that does not match.

    Three refusals, all loud, because each one would otherwise produce a number
    that reads as a clean arena result:

    * settings fingerprint differs -> two populations averaged into one Elo;
    * a recorded ``opening_fen`` differs from the opening the schedule
      regenerated at that pair id -> the schedule is not reproducible from the
      seed, so the pairs cannot be matched up at all;
    * ``half`` disagrees with ``a_is_white`` -> the file is not what it says.

    The second is the one that matters most: it verifies AT RUN TIME the
    property resume rests on (openings are a pure function of seed + book +
    games) rather than assuming it.
    """
    log = read_game_log(path)
    recorded_sprt = log.info.get(SPRT_LOG_INFO_KEY)
    if recorded_sprt is not None and not isinstance(recorded_sprt, dict):
        raise SystemExit("--resume: malformed SPRT specification in game log")
    diffs = fingerprint_differences(log.settings, settings)
    if diffs:
        raise SystemExit(refuse_settings_mismatch_message(
            path, differences=diffs, resume_flag="--resume",
        ))
    log_provenance = "unchecked"
    if provenance is not None:
        recorded_provenance = log.info.get(PROVENANCE_LOG_INFO_KEY)
        if recorded_provenance is None:
            log_provenance = "absent"
        elif not isinstance(recorded_provenance, dict):
            raise SystemExit("--resume: malformed provenance block in game log")
        else:
            moved = provenance_differences(recorded_provenance, provenance)
            if moved:
                raise SystemExit(
                    f"--resume: {path} was played with different bytes than this invocation loads "
                    f"(same paths, so the settings fingerprint cannot see it): " + "; ".join(moved)
                    + ". Resuming would splice two populations' games into one Elo. Restore the original "
                    "files or start a new log with --games-out."
                )
            log_provenance = "recorded"
    rows = latest_rows_by_key(
        log.games, key=lambda r: (int(r["pair_id"]), int(r["half"])),
    )
    halves: dict[int, dict[int, float]] = {}
    tags: dict[int, set[str]] = {}
    htags: dict[int, set[str]] = {}
    for (pair_id, half), row in sorted(rows.items()):
        if not 0 <= pair_id < len(openings):
            raise SystemExit(
                f"--resume: {path} has pair_id {pair_id}, but this invocation "
                f"schedules only {len(openings)} pairs"
            )
        a_is_white = bool(row["a_is_white"])
        if a_is_white != (half == 0):
            raise SystemExit(
                f"--resume: {path} pair {pair_id} half {half} records "
                f"a_is_white={a_is_white}; half 0 is always the candidate as "
                "White. The log does not describe the schedule it claims to."
            )
        want = openings[pair_id].fen()
        got = str(row.get("opening_fen", ""))
        if got != want:
            raise SystemExit(
                f"--resume: {path} pair {pair_id} was played from\n"
                f"    {got}\n  but this invocation's schedule regenerates\n"
                f"    {want}\n  The opening schedule is NOT reproducible from "
                "the recorded settings, so resumed and replayed pairs would be "
                "different openings. Refusing."
            )
        has_root = "opening_root_fen" in row
        has_stack = "opening_uci" in row
        if settings.get("mode") == "matched_time" and (has_root or has_stack):
            raise SystemExit(
                f"--resume: {path} pair {pair_id} half {half} claims opening "
                "history in matched_time, but UCI play did not preserve the "
                "pre-play move stack. Refusing."
            )
        if has_root != has_stack:
            raise SystemExit(
                f"--resume: {path} pair {pair_id} half {half} has incomplete "
                "opening history; root FEN and UCI stack must occur together"
            )
        if has_root:
            root_fen, stack = _opening_history(openings[pair_id])
            recorded_stack = row["opening_uci"]
            if (row["opening_root_fen"] != root_fen
                    or not isinstance(recorded_stack, list)
                    or not all(isinstance(uci, str) for uci in recorded_stack)
                    or recorded_stack != list(stack)
                    or row.get("start_fen") != want):
                raise SystemExit(
                    f"--resume: {path} pair {pair_id} half {half} opening "
                    "root/stack differs from regenerated schedule. Refusing."
                )
            try:
                _check_opening_history(root_fen, recorded_stack, want)
            except ValueError as exc:
                raise SystemExit(
                    f"--resume: {path} pair {pair_id} half {half} has invalid "
                    "opening history. Refusing."
                ) from exc
        result = row.get("result")
        try:
            if not isinstance(result, str):
                raise ValueError(f"invalid result {result!r}")
            score = score_from_result(result, a_is_white=a_is_white)
        except ValueError as exc:
            raise SystemExit(
                f"--resume: {path} pair {pair_id} half {half}: {exc}"
            ) from exc
        if "score_candidate" in row:
            declared = row["score_candidate"]
            if type(declared) not in (int, float) or declared != score:
                raise SystemExit(
                    f"--resume: {path} pair {pair_id} half {half} records "
                    f"score_candidate={declared!r}, but result {result!r} "
                    f"with a_is_white={a_is_white} requires {score}"
                )
        halves.setdefault(pair_id, {})[half] = score
        tags.setdefault(pair_id, set()).add(row_compile_tag(row))
        htags.setdefault(pair_id, set()).add(row_hoist_tag(row))
    complete: list[int] = []
    orphans: list[int] = []
    scores: list[float] = []
    kept_tags: set[str] = set()
    kept_htags: set[str] = set()
    for pair_id in sorted(halves):
        by_half = halves[pair_id]
        if 0 in by_half and 1 in by_half:
            complete.append(pair_id)
            scores.append(by_half[0] + by_half[1])
            kept_tags |= tags[pair_id]
            kept_htags |= htags[pair_id]
        else:
            orphans.append(pair_id)
    return ArenaResume(
        path=path,
        pair_scores=scores,
        complete_pair_ids=complete,
        orphan_pair_ids=orphans,
        games_loaded=len(rows),
        truncated_tail=log.truncated_tail,
        compile_tags=sorted(kept_tags),
        hoist_tags=sorted(kept_htags),
        sprt_spec=dict(recorded_sprt) if isinstance(recorded_sprt, dict) else None,
        log_provenance=log_provenance,
    )


def _first_few(values: Sequence[object], limit: int = 8) -> str:
    """``[a, b, c] (+N more)`` — a diagnostic that stays readable at 500 pairs."""
    head = ", ".join(repr(v) for v in values[:limit])
    extra = len(values) - limit
    return f"[{head}]" + (f" (+{extra} more)" if extra > 0 else "")


def verify_game_log_on_disk(
    path: Path, *, settings: dict, openings: list[chess.Board],
    expected_pair_scores: Sequence[float],
    expected_pair_ids: Sequence[int] | None = None,
    expected_all_pairs: Mapping[int, float] | None = None,
) -> tuple[bool, str]:
    """Re-READ the finished log and check it holds what was just scored.

    This has to touch the disk to mean anything. The check it replaced compared
    two tallies built at the same call site, so a write that never reached the
    file agreed with it perfectly — a guard that cannot fail, which is this
    repo's signature defect wearing the name of the thing it does not do.

    Deliberately routed through ``load_arena_resume``, the loader ``--resume``
    itself uses, so the check also answers the question the field exists for:
    is this log resumable, or has the run left something a later resume will
    reject?

    ``expected_pair_ids`` is passed only when the run KNOWS which pairs it
    scored — a wall-clock-truncated run does not, because the play loops return
    scores rather than ids, and inventing the set there would make this fire on
    a healthy run.

    Every failure is reported, never raised — including a malformed row, which
    is precisely the input this exists to survive: the games have already been
    played, and losing the summary to a bookkeeping fault would be a worse
    outcome than a flagged record. ``KeyError``/``TypeError`` are in the catch
    because a row missing ``pair_id``, or holding a string where an int
    belongs, reaches the loader as an unhandled exception rather than a
    refusal.
    """
    try:
        reloaded = load_arena_resume(path, settings=settings, openings=openings)
    except (SystemExit, ValueError, TypeError, KeyError, OSError) as exc:
        return False, (
            f"the log cannot be re-read as a resumable arena: "
            f"{type(exc).__name__}: {exc}"
        )
    on_disk_ids = sorted(reloaded.complete_pair_ids)
    on_disk = sorted(reloaded.pair_scores)
    if expected_all_pairs is not None:
        observed = dict(zip(reloaded.complete_pair_ids, reloaded.pair_scores))
        if observed != dict(expected_all_pairs):
            return False, "SPRT complete on-disk observations differ from observed pairs"
        ids = list(expected_pair_ids or ())
        if ids != list(range(len(expected_pair_scores))) or any(i not in observed for i in ids):
            return False, "SPRT scoring must use the complete canonical pair prefix"
        if [observed[i] for i in ids] != list(expected_pair_scores):
            return False, "SPRT canonical prefix scores differ from disk"
        return True, ""

    expected = sorted(expected_pair_scores)
    ids_agree = (
        expected_pair_ids is None or on_disk_ids == sorted(expected_pair_ids)
    )
    if on_disk == expected and ids_agree:
        return True, ""
    parts = [
        f"the log holds {len(on_disk)} complete pairs on disk, this run scored "
        f"{len(expected)}"
    ]
    if expected_pair_ids is not None:
        wanted = set(expected_pair_ids)
        missing = sorted(wanted - set(on_disk_ids))
        extra = sorted(set(on_disk_ids) - wanted)
        if missing:
            parts.append(
                f"pair ids scored but NOT complete on disk: {_first_few(missing)}"
            )
        if extra:
            parts.append(
                f"pair ids complete on disk but not scored: {_first_few(extra)}"
            )
    if on_disk != expected:
        # Counts alone are silent when the two differ by VALUE at equal length.
        parts.append(
            f"pair scores on disk {_first_few(on_disk)} vs scored "
            f"{_first_few(expected)}"
        )
    return False, "; ".join(parts)


# ---------------------------------------------------------------------------
# Openings
# ---------------------------------------------------------------------------

DEFAULT_EVAL_MAX_BATCH = 4096
"""Forward-batch cap for the hoisted arena evaluators; 0 disables the hoist.

4096 is what production selfplay runs (``worker.py`` builds its
``DirectGPUEvaluator`` with ``max_batch=4096, n_slots=2``), and at the default
``--max-concurrent-games 128`` it is at or above every batch the C search
already builds, so the cap does not reshape the search at the default settings
-- it only binds once concurrency is raised past that. Raising concurrency
without raising this is what the cap exists to stop.
"""


def build_arena_evaluator(
    model: Any, *, device: str, max_batch: int, n_slots: int = 2, cuda_graphs: bool = False,
    cuda_graph_max_rows: int = 512,
) -> Any:
    """One LONG-LIVED evaluator for one arena side.

    Without this, ``pick_moves_for_boards`` passes no evaluator and every C
    search entry point builds a THROWAWAY ``LocalModelEvaluator`` per call --
    per side, per ply. Each one lazily creates its own CUDA stream on first use;
    torch hands streams out of a fixed round-robin pool of 32 per device and the
    caching allocator partitions its segments BY STREAM, so a two-model arena
    cycles the entire pool in 16 plies and every stream ends up retaining a full
    forward's working set. Reserved VRAM inflates by up to the pool size and
    OOMs a 32G card well before the game count does.

    ``DirectGPUEvaluator`` (not ``LocalModelEvaluator``) for two reasons beyond
    lifetime: it implements the pinned slot API, so ``supports_inplace_api`` is
    true and the C search writes encodes straight into reused pinned buffers
    instead of allocating a fresh numpy batch per rep; and it carries
    ``_max_batch``, which is the ONLY thing that caps the leaf batch --
    ``mcts/gumbel_c.py`` mins its leaf cap against ``getattr(eval_impl,
    "_max_batch", <uncapped>)``, so a ``LocalModelEvaluator`` leaves the forward
    batch growing with concurrency without bound.

    ``n_slots=2`` because the C search's 2-group eval pipeline (any call with
    >= 64 boards) needs two independent output slots; with one slot it silently
    falls back off the in-place path.

    ``legal_bf16=False`` deliberately. It defaults True, and turning it on would
    switch the non-pipelined leaf transport to compact BF16 logits softmaxed in
    C -- a real numerics change against every arena already in the ledger.
    ``LocalModelEvaluator`` has no ``evaluate_legal_bf16`` at all, so today's
    arena runs dense float32; keeping it dense is what makes this change a
    memory fix rather than a new instrument.
    """
    from chess_anti_engine.inference import DirectGPUEvaluator

    return DirectGPUEvaluator(
        model,
        device=str(device),
        max_batch=int(max_batch),
        n_slots=int(n_slots),
        legal_bf16=False,
        # Replays CUDA graphs of the same eager forward: outputs measured
        # bitwise identical to eager (PR #1414), without the per-call launch
        # overhead that dominates the forward at the batch sizes the search
        # submits (on wherever it can run; see run_arena).
        cuda_graphs=bool(cuda_graphs),
        cuda_graph_max_rows=int(cuda_graph_max_rows),
    )


def realized_topk(side: SideSearch) -> int:
    """The ``topk`` this side's search will actually run.

    Mirrors how ``pick_moves_for_boards`` builds its config: the GumbelConfig
    default unless the side overrides it. Read through ``.gumbel`` rather than
    ``realized_gumbel()`` because that one filters to the printable knob set.
    """
    from chess_anti_engine.mcts.gumbel import GumbelConfig

    return int(side.gumbel.get("topk", GumbelConfig().topk))


def arena_pool_size(*, max_concurrent_games: int, n_pairs: int) -> int:
    """Concurrent games this arena can ACTUALLY have in flight.

    ``--max-concurrent-games`` is a CEILING, not the pool. Both matched_sims
    loops feed from a queue of ``2 * n_pairs`` games — the rolling loop refills
    to ``pool_size`` only while the queue lasts, and the chunked loop plays
    ``2 * len(chunk)`` — so a 2-game smoke arena at the default concurrency 128
    never has more than 2 boards alive, and neither does a 400-game run whose
    ``--openings-fen`` file yielded 2 usable rows.

    ⚑ This is the number the leaf-buffer bound and the root-submit refusal have
    to be computed from, and taking the ceiling instead is not merely
    conservative. At mcg 128 / topk 32 the ceiling claims 4096 leaf rows for a
    2-game arena whose search asks for 512: ``--eval-max-batch 512`` then draws
    the "NOT COMPARABLE" warning, is recorded as ``eval_leaf_cap_bound=true``,
    and smaller caps are refused against a root submit that carries two boards.
    A provenance field that is wrong in the safe direction is still wrong.

    ⚑ Derived from the LOADED openings, not from ``--games``: the two differ
    exactly when a FEN list is short, which is the case the ``--games`` figure
    cannot see. A resumed run plays a subset of those pairs and is therefore
    still bounded from above by this — the recorded fields then describe the
    match's schedule rather than one process's tail, which is the same scope the
    pentanomial summary is computed over.
    """
    return max(1, min(int(max_concurrent_games), 2 * max(0, int(n_pairs))))


def arena_uncapped_leaf_rows(
    *, max_concurrent_games: int, sides: Sequence[SideSearch | None],
    relations: Sequence[bool] | None = None,
) -> int:
    """Largest leaf buffer this arena's search will ask for, before any cap.

    ⚑ The number ``--eval-max-batch`` has to be compared against, and the reason
    that flag is a SEARCH-SHAPE knob rather than a memory one: ``gumbel_c`` mins
    its leaf buffer against the evaluator's ``_max_batch``, and when the buffer
    fills the C tree flushes the batch and resumes (ABI >= 11; counted in
    ``gumbel_c.buffer_full_flushes()``). Below this value the search is
    re-batched and moves can change; before ABI 11 the leaf was backed up with
    the ROOT's Q instead of being evaluated.

    Computed from ``mcts/gumbel_c.leaf_buffer_rows`` -- the search's own
    expression -- over every board count either loop can hand one side (1 ..
    ``max_concurrent_games``; rolling passes up to ``pool_size``, chunked up to
    ``2 * chunk_pairs``, and either can put every active game on one side at a
    ply). Both regimes are checked because they are not ordered in ``n``: the
    single-buffer path applies below 64 boards and at topk 32 wants 4032 rows at
    63 boards, more than the pipelined path's 2048 at 64.

    ``relations[i]`` says whether side ``i``'s MODEL computes dynamic relations
    (``use_dynamic_relations``, default
    off). It is per side because the two sides are different checkpoints and
    only one of them may have it. Relations force ``_use_pipeline`` False at
    every board count, so the single-buffer path then runs at the REAL n rather
    than only below 64 -- which is larger: at mcg 128 / topk 32 it is 8192
    against the 4096 a relations-off model asks for.

    ⚑ Omitting ``relations`` assumes OFF and therefore returns a FLOOR, not the
    exact figure. That is deliberate for the launch-time check, which runs
    before the checkpoints are loaded so a refusal beats a multi-minute compile
    and cannot read the flag. The caller must re-derive with the real flags once
    the models exist -- otherwise a relations-on model with a cap in
    [4096, 8192) is bound in fact while every recorded field says it is not.

    ⚑ ``max_concurrent_games`` is the top of the board-count RANGE ONE SEARCH
    CALL CAN BE HANDED, which is not the same quantity for every caller and is
    deliberately not renamed:

    * an ARENA hands one call a whole side of its pool, so it passes the pool
      the schedule can actually fill (``arena_pool_size``) — NOT the raw
      ``--max-concurrent-games`` ceiling, since bounding a range the search can
      never enter reports an inert cap as binding;
    * a SEQUENTIAL match hands one call a single board, so it passes 1 —
      ``scripts/match_vs_handicapped_sf.py``'s ``resolve_eval_leaf_cap`` does
      exactly that, and takes no concurrency argument at all, because nothing
      about its cap depends on how many games are in flight.

    Either way the rule is the same: pass what ONE call can carry, never a
    ceiling that no call reaches.
    """
    from chess_anti_engine.mcts.gumbel_c import leaf_buffer_rows

    n_max = max(1, int(max_concurrent_games))
    rels = list(relations) if relations is not None else [False] * len(sides)
    if len(rels) != len(sides):
        raise ValueError(
            f"relations has {len(rels)} entries for {len(sides)} sides"
        )
    rows = 0
    for side, rel in zip(sides, rels, strict=True):
        if side is None:
            continue
        topk = realized_topk(side)
        if rel:
            # Pipeline unreachable: the single path runs at every n, and it is
            # monotone, so its value at the top of the range subsumes the <64
            # term below.
            rows = max(rows, leaf_buffer_rows(n_max, topk=topk, pipelined=False))
            continue
        rows = max(rows, leaf_buffer_rows(min(63, n_max), topk=topk, pipelined=False))
        if n_max >= 64:
            rows = max(rows, leaf_buffer_rows(n_max, topk=topk, pipelined=True))
    return rows


def no_hoist_reason(
    *, mode: str, device: str, eval_max_batch: int,
    volatility_candidate: dict[str, float] | None,
) -> str | None:
    """Why this invocation builds no hoisted evaluator, or None if it does.

    ONE source of truth, because three separate things key off it: whether the
    launch-time cap checks apply at all (they are meaningless on a path that
    never builds an evaluator -- matched_time runs UCI subprocesses and a CPU
    arena is excluded by design), what the console prints, and what the result
    record and every game row store.
    """
    if mode != "matched_sims":
        return f"--mode {mode} builds no in-process evaluator"
    if not eval_max_batch:
        return "--eval-max-batch 0"
    if volatility_candidate is not None:
        return "--volatility-* on the candidate"
    if not str(device).startswith("cuda"):
        return f"device={device} is not CUDA"
    return None


def _warn_leaf_cap_binds(
    eval_max_batch: int, uncapped_leaf_rows: int, *, late: bool,
) -> None:
    """The one warning text, printed from both the pre-load and post-load checks.

    Shared rather than duplicated because the post-load check exists precisely
    to catch what the pre-load floor missed, and two copies of a warning that
    must say the same thing is how one of them ends up saying less.
    """
    when = (
        "after loading the checkpoints (a dynamic-relations model routes every "
        "call to the single-buffer path, which the pre-load estimate could not "
        "know): "
        if late else ""
    )
    print(
        f"[arena] ⚑ WARNING: {when}--eval-max-batch {eval_max_batch} is BELOW "
        f"this arena's uncapped leaf-buffer size {uncapped_leaf_rows}, so it is "
        f"acting as a SEARCH-SHAPE knob, not a memory knob. gumbel_c mins its "
        f"leaf buffer against the evaluator's cap, and when that buffer fills "
        f"the C tree flushes the batch and resumes at the leaf that did not fit "
        f"(every leaf is still evaluated, but later leaves see a fresher tree, "
        f"as with a smaller target_batch). THIS ARENA'S SEARCH IS NOT COMPARABLE "
        f"(BYTE FOR BYTE) TO AN UNCAPPED ONE. Pass --eval-max-batch "
        f"{uncapped_leaf_rows} (or 0) if that was not intended; the result "
        f"record stores the cap and the realised buffer_full_flushes count, and "
        f"every game row stores the cap.",
        file=sys.stderr, flush=True,
    )


def _uci_device_override(uci_args: str) -> str | None:
    """The first ``--uci-args`` token that sets the UCI engine's device (``--device``,
    ``--devices``, ``=`` forms and argparse abbreviations), or None."""
    for tok in shlex.split(uci_args or ""):
        key = tok.split("=", 1)[0]
        if key.startswith("--dev") and "--devices".startswith(key):
            return tok
    return None


def _observed_device(requested: str, model: Any) -> str:
    """The device a loaded seat model's weights are on, refused unless it is ``requested``
    (``simple_rl.collect.check_model_device``). Every real checkpoint load returns a
    ``torch.nn.Module``; only a test double without weights has nothing to observe, and
    then the requested device stands."""
    import torch

    from chess_anti_engine.simple_rl.collect import check_model_device

    weights = next(iter(model.parameters()), None) if isinstance(model, torch.nn.Module) else None
    if weights is None:
        return str(requested)
    return check_model_device(requested, weights.device)


def _searches_on_python_path(gumbel_overrides: Mapping[str, Any] | None) -> bool:
    """True when ``pick_moves_for_boards`` will run this call on the Python Gumbel search.

    It does so exactly when ``volatility_search_enabled`` holds: a nonzero
    ``volatility_q_scale`` or ``volatility_fpu``. ``pick_moves_for_boards`` gets
    neither as an argument here; both play loops pass every knob, an explicit
    ``--volatility-*`` included, in ``gumbel_overrides``
    (``overrides_with_volatility``), and those overrides win. The Python search
    has no transposition table.
    """
    overrides = gumbel_overrides or {}
    return (float(overrides.get("volatility_q_scale", 0.0)) != 0.0
            or float(overrides.get("volatility_fpu", 0.0)) != 0.0)


def _seat_search(tt_tally: SeatTTStats | None, seat: str,
                 pick: Callable[..., list[int]]) -> Callable[..., list[int]]:
    """``pick`` itself, or ``pick`` with its transposition-table counter delta banked for ``seat``.

    Both play loops search the seats one after the other, one call per seat per
    step, so the ``tt_stats()`` delta across a call is that seat's. Banking only
    READS the counters around the call (no reset, no RNG draw, the arguments and
    the return value passed through untouched), so it cannot change a move. A
    call on the Python search (``_searches_on_python_path``) has no
    transposition table, so its seat banks null counters rather than zeros. See
    ``chess_anti_engine.utils.seat_tt_stats``.
    """
    if tt_tally is None:
        return pick
    tally: SeatTTStats = tt_tally

    def banked(model: Any, sub_boards: list[chess.Board], /, **kwargs: Any) -> list[int]:
        if _searches_on_python_path(kwargs.get("gumbel_overrides")):
            tally.without_counters(seat)
        return tally.call(seat, pick, model, sub_boards, **kwargs)

    return banked


def _free_cached_vram(device: str) -> None:
    """Return the caching allocator's idle segments to the driver. No-op off CUDA.

    Cheap insurance at the two points where the batch shape shrinks for good
    (a finished chunk, the rolling pool's drain): the segments cached for the
    wide shape are dead weight against the next arena stage or a concurrent
    trainer, and nothing else in this process will reclaim them.
    """
    if not str(device).startswith("cuda"):
        return
    import torch

    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()


def default_openings_path() -> Path:
    """The 8-move UHO book from the production config (opening_book_path_2)."""
    import yaml

    path = production_config_path()
    cfg = yaml.safe_load(path.read_text())
    selfplay = cfg.get("selfplay", {}) if isinstance(cfg, dict) else {}
    book = selfplay.get("opening_book_path_2") or selfplay.get("opening_book_path")
    if not book:
        raise SystemExit(
            f"no opening_book_path(_2) in {path}; pass --openings"
        )
    return Path(str(book))


def _find_nested(cfg: object, key: str) -> object | None:
    """Return the first value of ``key`` anywhere in a nested dict, else None."""
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg[key]
        for v in cfg.values():
            found = _find_nested(v, key)
            if found is not None:
                return found
    return None


# Research entry points (arena, match scripts) keep their torch.compile cache
# OUTSIDE every checkout: resolving the production worker cache put it inside
# the live tree (runs/pbt2_small/server/worker_cache), and research compiles
# wrote there. The distributed worker keeps its own shared cache, untouched.
RESEARCH_COMPILE_CACHE_ENV = "CAE_RESEARCH_COMPILE_CACHE_DIR"
RESEARCH_COMPILE_CACHE_DEFAULT = "~/chess-artifacts/caches/research-compile"


def default_compile_cache_dir() -> Path:
    """The torch.compile/triton cache root research entry points use by default.

    ``$CAE_RESEARCH_COMPILE_CACHE_DIR`` when set, else
    ``~/chess-artifacts/caches/research-compile`` -- never a path inside a
    checkout. ``--compile-cache-dir`` overrides both. The cost: no reuse of the
    kernels the training workers baked, so a first compile is cold. Always
    returns an absolute path.
    """
    raw = os.environ.get(RESEARCH_COMPILE_CACHE_ENV, "").strip() or RESEARCH_COMPILE_CACHE_DEFAULT
    return Path(raw).expanduser().resolve()


def _configure_shared_compile_cache(cache_dir: Path) -> None:
    """Point TorchInductor/Triton at ``cache_dir`` for cross-run kernel reuse.

    Same on-disk layout as ``worker._configure_shared_compile_cache`` (the
    directory differs: see ``default_compile_cache_dir``). Uses
    ``os.environ.setdefault`` so an explicitly-exported env var still wins, and
    must be called BEFORE any ``torch.compile`` (i.e. before run_arena loads
    torch). Creating the dirs is harmless when they don't exist yet.
    """
    import os

    compile_cache_root = cache_dir / "compile_cache"
    inductor_dir = compile_cache_root / "torchinductor"
    triton_dir = compile_cache_root / "triton"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
    os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    # The same C++ compiler rule as the engine and the selfplay worker.
    from chess_anti_engine.compile_cache import pin_compatible_cxx

    print(f"[arena] compile: {pin_compatible_cxx()}", flush=True)
    print(
        f"[arena] compile cache: {inductor_dir}",
        flush=True,
    )


def load_paired_openings(
    path: Path, *, n_pairs: int, max_plies: int, rng: np.random.Generator,
) -> list[chess.Board]:
    """Sample ``n_pairs`` opening boards from a PGN(.zip)/Polyglot book.

    Sampling is weighted by book frequency (same as selfplay) and seeded, so
    a fixed --seed reproduces the exact opening set. Duplicate positions are
    rejected until the book runs out of variety.
    """
    from chess_anti_engine.selfplay.opening import OpeningConfig, sample_starting_board

    cfg = OpeningConfig(
        opening_book_path=str(path),
        opening_book_max_plies=int(max_plies),
        opening_book_prob=1.0,
    )
    boards: list[chess.Board] = []
    seen: set[str] = set()
    attempts = 0
    duplicates = 0
    max_attempts = max(1000, 50 * n_pairs)
    while len(boards) < n_pairs:
        board = sample_starting_board(rng=rng, cfg=cfg).board
        attempts += 1
        key = board.epd()
        if key in seen:
            if attempts < max_attempts:
                continue
            duplicates += 1
        seen.add(key)
        boards.append(board)
    if duplicates:
        print(
            f"[arena] WARNING: opening book ran out of unique openings; "
            f"{duplicates}/{n_pairs} pairs reuse an opening. Duplicate pairs "
            f"are correlated samples, so the reported CI is overconfident."
        )
    return boards


def _load_unique_fen_boards(path: Path) -> list[chess.Board]:
    """Validated, deduplicated seed boards from a seed list.

    Reuses selfplay's ``_load_fen_list`` + ``seed_board_from_line`` (the two
    consume the SAME seed files): illegal/terminal/forced seeds are SKIPPED with
    a logged warning — not played as phantom draws or crashed on mid-arena — and
    a zero-usable-seed file fails fast (its ValueError is surfaced as a clean
    SystemExit here, so both this and the compile-heuristic count path exit
    cleanly). ``<start_fen> | <moves>`` lines replay to the terminal seed with
    real history. Dedup is on the python-chess NORMALIZED terminal FEN, so two
    equivalent spellings (e.g. a redundant en-passant square that normalizes
    away) collapse to one board while rows that genuinely differ in
    halfmove/fullmove counters are both kept.
    """
    from chess_anti_engine.selfplay.opening import _load_fen_list, seed_board_from_line

    try:
        fens = _load_fen_list(str(path))
    except ValueError as exc:  # zero usable seeds
        raise SystemExit(f"[arena] {exc}") from exc
    seen: set[tuple[str, tuple[str, ...]]] = set()
    boards: list[chess.Board] = []
    for f in fens:
        board = seed_board_from_line(f)  # already validated by _load_fen_list
        # Key on the normalized terminal FEN AND the replayed history: two seeds
        # with the SAME terminal but DIFFERENT preceding plies are distinct model
        # inputs (the encoder consumes move_stack), so dedup must not collapse
        # them; ep-equivalent same-history spellings still merge (Codex review).
        key = (board.fen(), tuple(m.uci() for m in board.move_stack))
        if key not in seen:
            seen.add(key)
            boards.append(board)
    return boards


def load_fen_seed_count(path: Path) -> int:
    """Deduplicated usable-seed count (matches what the arena actually plays)."""
    return len(_load_unique_fen_boards(path))


def load_fen_openings(
    path: Path, *, n_pairs: int, rng: np.random.Generator,
) -> list[chess.Board]:
    """Load opening boards from FEN or full-history rows (``#`` comments).

    Each row is played as a color-swapped pair. Full-history rows preserve
    their root FEN and ordered legal UCI moves; bare FEN rows have no preceding
    move stack. If the file holds more usable rows than ``n_pairs``, a seeded
    subsample is drawn (reproducible via --seed) and the drop is logged. If
    fewer, ALL rows are used and the arena shrinks to ``2 * len(rows)`` games.
    Validation and history-aware dedup live in ``_load_unique_fen_boards``.
    """
    boards = _load_unique_fen_boards(path)
    n_usable = len(boards)
    if n_usable > n_pairs:
        idx = rng.choice(n_usable, size=n_pairs, replace=False)
        boards = [boards[int(i)] for i in sorted(idx)]
        print(
            f"[arena] WARNING: FEN list has {n_usable} usable rows > {n_pairs} "
            f"requested pairs; seeded-subsampling to {n_pairs} and DROPPING "
            f"{n_usable - n_pairs} curated seeds — raise --games to 2x the row "
            f"count for full coverage"
        )
    elif n_usable < n_pairs:
        print(
            f"[arena] FEN list has {len(boards)} usable rows < {n_pairs} requested "
            f"pairs; using all rows ({2 * len(boards)} games)"
        )
    return boards


# ---------------------------------------------------------------------------
# Game play — matched sims (in-process batched MCTS)
# ---------------------------------------------------------------------------

def play_paired_games_matched_sims(
    model_candidate,
    model_reference,
    openings: list[chess.Board],
    *,
    device: str,
    rng: np.random.Generator,
    sims_candidate: int,
    sims_reference: int,
    max_plies: int,
    temperature: float,
    gumbel_add_noise: bool,
    search_candidate: SideSearch,
    search_reference: SideSearch,
    volatility_candidate: dict[str, float] | None = None,
    syzygy_tablebase: Tablebase | None = None,
    tb_probe: SyzygyProbe | None = None,
    tb_max_pieces: int = 6,
    pgn_sink: PgnSink | None = None,
    pair_ids: Sequence[int] | None = None,
    chunk: int | None = None,
    evaluator_candidate: Any = None,
    evaluator_reference: Any = None,
    on_max_plies: str = ON_MAX_PLIES_ABORT,
    unresolved_sink: PgnSink | None = None,
    tt_tally: SeatTTStats | None = None,
    draw_rule: str = DEFAULT_DRAW_RULE,
) -> list[float]:
    """Play each opening twice (colors swapped) and return per-pair scores.

    ``pair_ids[k]`` is the GLOBAL pair id of ``openings[k]`` (default: ``k``).
    It replaced a plain ``pair_id_offset`` because a resumed run plays a
    NON-CONTIGUOUS subset of the schedule — the pairs the crash left unfinished
    — and an offset can only describe a contiguous slice. The ids are what the
    game log and the PGN's ``PairId`` are keyed on, so getting them wrong
    merges unrelated pairs into one block.

    ``search_candidate`` / ``search_reference`` are REQUIRED and carry the full
    realized search shape per side (see ``SideSearch``). There is deliberately
    no default: a silent default is what made every arena in the ledger measure
    the UCI/play search instead of the training search.

    ``volatility_candidate`` (volatility_q_scale / volatility_fpu /
    volatility_anchor) is kept so callers still bind. Volatility-aware search
    was removed with the pure-Python search route (restore commit 1eb529ca),
    so the CLI refuses non-zero flags and a non-``None`` value here reaches
    the C runner, which refuses it too.

    ``evaluator_candidate`` / ``evaluator_reference`` are the per-side
    long-lived evaluators (``build_arena_evaluator``). ``None`` on both is
    today's behaviour: each search call then builds its own throwaway
    ``LocalModelEvaluator`` and its own CUDA stream. They are per SIDE, not
    shared -- an evaluator is bound to one model, and handing the candidate's
    evaluator to the reference would silently play the candidate's weights for
    both sides.

    ``tt_tally`` (default None: nothing is read) banks each seat's
    ``tt_stats()`` delta across its own ``pick_moves_for_boards`` calls, with the
    boards it searched (``_seat_search``). It only reads the counters, so the
    games are the same with or without it. The rolling loop takes it too.

    Reuses the selfplay match helpers so search behavior (gumbel MCTS, the
    model's own input_history_encoding / policy_encoding, including the
    compact lc0_1858 path) is identical to ``play_match_batch``; this loop
    only differs in pinning the starting boards and keeping per-game results.
    """
    from chess_anti_engine.selfplay.match import (
        apply_actions_to_boards,
        pick_moves_for_boards,
        result_from_a_pov,
        split_active_by_side_to_move,
    )
    from scripts.match_vs_uci import _tb_adjudicate_result
    from chess_anti_engine.tablebase import rule50_match_result

    ids = list(range(len(openings))) if pair_ids is None else list(pair_ids)
    if len(ids) != len(openings):
        raise ValueError(
            f"pair_ids has {len(ids)} entries for {len(openings)} openings"
        )
    boards: list[chess.Board] = []
    a_plays_white: list[bool] = []
    start_fens: list[str] = []
    opening_roots: list[str] = []
    opening_stacks: list[tuple[str, ...]] = []
    start_offsets: list[int] = []
    for opening in openings:
        for a_white in (True, False):
            boards.append(opening.copy())
            a_plays_white.append(a_white)
            # Captured BEFORE play so the PGN can replay from the book position
            # rather than from the standard start: move_stack carries the book's
            # own moves too, and slicing at this offset is what separates them.
            start_fens.append(opening.fen())
            root_fen, opening_uci = _opening_history(boards[-1])
            opening_roots.append(root_fen)
            opening_stacks.append(opening_uci)
            start_offsets.append(len(opening.move_stack))

    g = len(boards)
    done = [False] * g
    adjudicated: list[str | None] = [None] * g  # Syzygy-adjudicated result per game
    emitted = [False] * g
    t0 = _arena_clock()

    def _emit(i: int, termination: str, result_override: str | None = None) -> None:
        if pgn_sink is None or emitted[i]:
            return
        emitted[i] = True
        res = result_override or adjudicated[i] or result_for_rule(boards[i], draw_rule)
        mv = tuple(boards[i].move_stack[start_offsets[i]:])
        pgn_sink(
            pair_id=ids[i // 2],
            half=i % 2,
            a_is_white=bool(a_plays_white[i]),
            start_fen=start_fens[i],
            opening_root_fen=opening_roots[i],
            opening_uci=opening_stacks[i],
            moves=mv,
            result=res,
            termination=termination,
            plies=len(mv),
            duration_s=_arena_clock() - t0,
            chunk=chunk,
            loop="chunked",
        )
    for ply in range(int(max_plies)):
        _PAUSE.hold()
        for i in range(g):
            if done[i]:
                continue
            if is_game_over_for_rule(boards[i], draw_rule):
                done[i] = True
                _emit(i, "rules")
            elif syzygy_tablebase is not None:
                # Adjudicate the instant a game reaches a covered (<=N-man) position
                # — kills long endgame tails. Strict runs use the same rule-aware
                # contract as the in-search probe; legacy callers keep their
                # historical adjudication behavior.
                _tb = (
                    rule50_match_result(boards[i], syzygy_tablebase, max_pieces=tb_max_pieces,
                                        draw_rule=draw_rule)
                    if tb_probe is not None else
                    _tb_adjudicate_result(boards[i], syzygy_tablebase, max_pieces=tb_max_pieces,
                                          draw_rule=draw_rule)
                )
                if _tb is not None:
                    adjudicated[i] = _tb
                    done[i] = True
                    _emit(i, "syzygy")
        active = [i for i in range(g) if not done[i]]
        if not active:
            break
        if ply and ply % 20 == 0:
            print(
                f"[arena] ply {ply}: {g - len(active)}/{g} games finished "
                f"({_arena_clock() - t0:.0f}s)",
                flush=True,
            )
        a_to_move, b_to_move = split_active_by_side_to_move(
            active, boards, a_plays_white,
        )
        vol_kwargs = dict(volatility_candidate or {})
        for seat, model, idxs, sims, extra, side, ev in (
            ("candidate", model_candidate, a_to_move, sims_candidate, vol_kwargs, search_candidate,
             evaluator_candidate),
            ("reference", model_reference, b_to_move, sims_reference, {}, search_reference,
             evaluator_reference),
        ):
            if not idxs:
                continue
            actions = _seat_search(tt_tally, seat, pick_moves_for_boards)(
                model, [boards[i] for i in idxs],
                device=device, rng=rng,
                mcts_type="gumbel", mcts_simulations=int(sims),
                temperature=float(temperature),
                gumbel_add_noise=bool(gumbel_add_noise),
                gumbel_overrides=overrides_with_volatility(side, extra),
                gumbel_vloss_weight=side.vloss_weight,
                gumbel_target_batch=side.target_batch,
                evaluator=ev,
                tb_probe=tb_probe,
            )
            # strict: this is the deciding Elo instrument. Substituting a legal
            # move for an id that decoded to nothing would keep the arena
            # scoring games under a broken action space.
            apply_actions_to_boards(boards, idxs, actions, strict=True)

    # The final permitted move may itself enter tablebase range. Reap it
    # before classifying an unresolved max-ply game, just as the rolling loop
    # does at the start of its next pass.
    if tb_probe is not None and syzygy_tablebase is not None:
        for i in range(g):
            if done[i]:
                continue
            if is_game_over_for_rule(boards[i], draw_rule):
                done[i] = True
                _emit(i, "rules")
                continue
            _tb = rule50_match_result(boards[i], syzygy_tablebase, max_pieces=tb_max_pieces,
                                      draw_rule=draw_rule)
            if _tb is not None:
                adjudicated[i] = _tb
                done[i] = True
                _emit(i, "syzygy")

    if tb_probe is not None and on_max_plies == ON_MAX_PLIES_ABORT:
        unresolved = [i for i in range(g)
                      if (adjudicated[i] or result_for_rule(boards[i], draw_rule)) == "*"]
        if unresolved:
            # Every game that DID finish is already written: in this strict
            # branch the reap above emitted each game that is over (including
            # one decided on the very last ply) or TB-resolved, before this
            # point. EVERY unresolved game is banked, not just the first.
            for i in unresolved:
                _bank_unresolved(
                    unresolved_sink, pair_id=ids[i // 2], half=i % 2,
                    a_is_white=bool(a_plays_white[i]), start_fen=start_fens[i],
                    moves=tuple(boards[i].move_stack[start_offsets[i]:]),
                    duration_s=_arena_clock() - t0, loop="chunked",
                )
            first = unresolved[0]
            raise RuntimeError(
                f"strict Syzygy arena reached max_plies with {len(unresolved)} unresolved game(s), first "
                f"pair={ids[first // 2]} half={first % 2}; refusing a fabricated draw "
                f"(--on-max-plies abort)"
            )

    def _game_score(i: int) -> float:
        res = adjudicated[i] or result_for_rule(boards[i], draw_rule)
        if res == "*":  # unfinished at max_plies, not TB-covered
            # --on-max-plies draw, or a non-Syzygy arena: scored and WRITTEN
            # as a draw with termination "max_plies" (see the sweep below),
            # and counted in the result row's max_plies_unresolved.
            return 0.5
        return {1: 1.0, 0: 0.5, -1: 0.0}[
            result_from_a_pov(res, a_is_white=bool(a_plays_white[i]))
        ]

    game_scores = [_game_score(i) for i in range(g)]
    # Sweep up whatever the ply loop did not already emit. Two DIFFERENT cases
    # live here and conflating them corrupts the file:
    #
    #  * genuinely unfinished ("*"): SCORED 0.5 above, so it must be WRITTEN as
    #    a draw. Emitting "*" would be silently lossy — Ordo maps it to DISCARD
    #    (pgnget.c) and drops the game, so the pooled fit would run on a
    #    different population than the pentanomial summary it is compared to.
    #  * DECISIVE on the very last ply: the loop tests for game-over at the TOP
    #    of each iteration, so a game that ends on the move played at ply
    #    max_plies-1 is never re-tested and reaches here undelivered. It has a
    #    real result and `_game_score` already counted it as a win/loss —
    #    blanket-overriding it to a draw made the PGN disagree with the
    #    pentanomial, which is the exact cross-check the agreement claim rests
    #    on. Rolling never had this because it reaps before refilling.
    #
    # `adjudicated[i]` is ALWAYS None here, so "rules" is accurate and there is
    # deliberately no "syzygy" branch: adjudication sets `adjudicated[i]` and
    # calls `_emit(i, "syzygy")` in the same block above, so such a game is
    # already emitted and `_emit`'s `emitted[i]` guard makes this a no-op for
    # it. A `"syzygy" if adjudicated[i] else "rules"` here would be a branch
    # that cannot be reached or tested. A position that only becomes TB-covered
    # on the FINAL ply is never probed (the loop exits first) and lands in the
    # "*" case, scored 0.5 by `_game_score` and written as a draw — the two
    # still agree, which is the property that matters.
    for i in range(g):
        res = adjudicated[i] or result_for_rule(boards[i], draw_rule)
        if res == "*":
            _emit(i, "max_plies", result_override="1/2-1/2")
        else:
            _emit(i, "rules")
    return game_scores_to_pair_scores(game_scores)


def play_paired_games_matched_sims_rolling(
    model_candidate,
    model_reference,
    openings: list[chess.Board],
    *,
    device: str,
    rng: np.random.Generator,
    sims_candidate: int,
    sims_reference: int,
    max_plies: int,
    temperature: float,
    gumbel_add_noise: bool,
    search_candidate: SideSearch,
    search_reference: SideSearch,
    volatility_candidate: dict[str, float] | None = None,
    syzygy_tablebase: Tablebase | None = None,
    tb_probe: SyzygyProbe | None = None,
    tb_max_pieces: int = 6,
    pool_size: int = 256,
    report_every: int = 64,
    deadline: float | None = None,
    pgn_sink: PgnSink | None = None,
    pair_ids: Sequence[int] | None = None,
    prior_pair_scores: Sequence[float] | None = None,
    sprt: SprtMonitor | None = None,
    sprt_lookahead_pairs: int | None = None,
    evaluator_candidate: Any = None,
    evaluator_reference: Any = None,
    free_cached_vram: bool = True,
    on_max_plies: str = ON_MAX_PLIES_ABORT,
    unresolved_sink: PgnSink | None = None,
    tt_tally: SeatTTStats | None = None,
    draw_rule: str = DEFAULT_DRAW_RULE,
) -> list[float]:
    """Rolling-pool variant: keep ``pool_size`` games active at all times, starting
    a fresh game the instant one finishes (like production selfplay), instead of
    playing fixed chunks to completion.

    Two wins over the chunked path: (1) the GPU never drains until the very end
    (no per-chunk tail), and (2) the active-game count — hence the batched-inference
    shape — stays FIXED at ``pool_size`` while the queue lasts, so torch.compile
    compiles once and reuses it (no per-shape recompile thrash). Only the final
    drain (last ~pool_size games) has shrinking shapes.

    Each opening is still played twice (colors swapped) and scored as a pair;
    game_id ``2k``/``2k+1`` are the white/black halves of opening ``k``, so the
    flat ``game_scores`` reassemble into the same pairs as the lockstep path.

    ``deadline`` (``_arena_clock()`` seconds: wall clock minus paused time) stops the loop between plies
    and returns whatever COMPLETE pairs exist. Only complete pairs are ever
    returned: a half-played game contributes nothing, because filling it in as
    a draw would let a truncated run report pairs it never finished.

    ``sprt`` (default None = today's fixed-N behaviour) adds a GSPRT boundary
    check after every reap, on a canonical prefix of complete pairs. The loop
    returns all finished pairs for execution accounting; run_arena scores only
    the monitor's prefix and preserves speculative suffix rows separately.

    ``sprt_lookahead_pairs`` optionally bounds newly admitted pair IDs below
    the next declared look plus this allowance (and the overall cap). Both
    colors start together; waiting for an early pair can drain the pool. None
    preserves the existing refill, including odd-pool behavior. This changes
    batching/shared RNG consumption, not the statistical look schedule.

    ``evaluator_candidate`` / ``evaluator_reference`` are the per-side
    long-lived evaluators (``build_arena_evaluator``). ``None`` on both is
    today's behaviour: each search call then builds its own throwaway
    ``LocalModelEvaluator`` and its own CUDA stream. They are per SIDE, not
    shared -- an evaluator is bound to one model, and handing the candidate's
    evaluator to the reference would silently play the candidate's weights for
    both sides.
    """
    from chess_anti_engine.selfplay.match import (
        apply_actions_to_boards,
        pick_moves_for_boards,
        result_from_a_pov,
        split_active_by_side_to_move,
    )
    from scripts.match_vs_uci import _tb_adjudicate_result
    from chess_anti_engine.tablebase import rule50_match_result

    # ``pair_ids[k]`` is the GLOBAL pair id of ``openings[k]`` (default: k) —
    # a resumed run plays a non-contiguous subset of the schedule, and the
    # PairId in the game log / PGN must stay the schedule's own numbering.
    # ``gids`` remain LOCAL (2k / 2k+1) because they index ``game_scores``.
    ids = list(range(len(openings))) if pair_ids is None else list(pair_ids)
    if len(ids) != len(openings):
        raise ValueError(
            f"pair_ids has {len(ids)} entries for {len(openings)} openings"
        )
    if sprt_lookahead_pairs is not None:
        if type(sprt_lookahead_pairs) is not int or sprt_lookahead_pairs < 0:
            raise ValueError("SPRT look-ahead must be a nonnegative integer")
        if sprt is None or pool_size < 2:
            raise ValueError("SPRT look-ahead requires a monitor and at least two game slots")
        completed = set(sprt.complete_pairs)
        if (ids != sorted(set(ids)) or completed.intersection(ids)
                or completed.union(ids) != set(range(sprt.pairs_cap))):
            raise ValueError("SPRT look-ahead requires the complete canonical remaining schedule")
    queue: list[tuple[int, chess.Board, bool]] = []
    for k, opening in enumerate(openings):
        queue.append((2 * k, opening, True))
        queue.append((2 * k + 1, opening, False))
    n_games = len(queue)
    queue.reverse()  # pop() from the end
    game_scores: list[float | None] = [None] * n_games

    boards: list[chess.Board] = []
    gids: list[int] = []
    awhite: list[bool] = []
    gplies: list[int] = []
    gfens: list[str] = []
    groots: list[str] = []
    gstacks: list[tuple[str, ...]] = []
    goffs: list[int] = []
    gt0: list[float] = []

    def _refill() -> None:
        while len(boards) < pool_size and queue:
            if sprt_lookahead_pairs is not None:
                assert sprt is not None
                horizon = min(sprt.pairs_cap, sprt.next_look_pairs + sprt_lookahead_pairs)
                next_gid = queue[-1][0]
                if sprt.crossed() or ids[next_gid // 2] >= horizon:
                    break
                # Start both colors together. An odd pool may leave one slot
                # unused; never admit a new pair on just one available slot.
                if next_gid % 2 == 0 and pool_size - len(boards) < 2:
                    break
            gid, opening, aw = queue.pop()
            boards.append(opening.copy())
            gids.append(gid)
            awhite.append(aw)
            gplies.append(0)
            # Book position + how many of move_stack belongs to the book, so the
            # PGN starts where PLAY started rather than replaying the opening.
            gfens.append(opening.fen())
            root_fen, opening_uci = _opening_history(boards[-1])
            groots.append(root_fen)
            gstacks.append(opening_uci)
            goffs.append(len(opening.move_stack))
            gt0.append(_arena_clock())

    def _record(j: int, res: str, termination: str) -> None:
        if res == "*":
            game_scores[gids[j]] = 0.5
        else:
            game_scores[gids[j]] = {1: 1.0, 0: 0.5, -1: 0.0}[
                result_from_a_pov(res, a_is_white=bool(awhite[j]))
            ]
        if pgn_sink is not None:
            # "*" is SCORED 0.5, so it is WRITTEN as a draw: Ordo drops "*"
            # (pgnget.c DISCARD), which would make the pooled fit and the
            # pentanomial summary disagree about which games exist.
            mv = tuple(boards[j].move_stack[goffs[j]:])
            pgn_sink(
                pair_id=ids[gids[j] // 2],
                half=gids[j] % 2,
                a_is_white=bool(awhite[j]),
                start_fen=gfens[j],
                opening_root_fen=groots[j],
                opening_uci=gstacks[j],
                moves=mv,
                result="1/2-1/2" if res == "*" else res,
                termination=termination,
                plies=len(mv),
                duration_s=_arena_clock() - gt0[j],
                chunk=None,
                loop="rolling",
            )

    t0 = _arena_clock()
    done = 0
    last_report = 0
    drain_freed = False
    checked = 0
    announce_sprt_armed(sprt, where="rolling")
    while queue or boards:
        _PAUSE.hold()
        # Stop on our OWN clock rather than waiting to be SIGKILLed by the
        # caller's `timeout`. A killed process returns nothing at all; stopping
        # here returns every pair that finished and lets run_arena print the
        # final summary and append the JSONL record like any other run.
        _refill()
        # Reap finished / adjudicated / over-cap games, compacting the pool.
        kb: list[chess.Board] = []
        kg: list[int] = []
        ka: list[bool] = []
        kp: list[int] = []
        kf: list[str] = []
        kr: list[str] = []
        ks: list[tuple[str, ...]] = []
        ko: list[int] = []
        kt: list[float] = []
        unresolved_js: list[int] = []
        for j in range(checked, len(boards)):
            b = boards[j]
            res: str | None = None
            termination = "rules"
            outcome = outcome_for_rule(b, draw_rule)
            if outcome is not None:
                res = outcome.result()
            elif syzygy_tablebase is not None:
                res = (
                    rule50_match_result(b, syzygy_tablebase, max_pieces=tb_max_pieces, draw_rule=draw_rule)
                    if tb_probe is not None else
                    _tb_adjudicate_result(b, syzygy_tablebase, max_pieces=tb_max_pieces, draw_rule=draw_rule)
                )
                if res is not None:
                    termination = "syzygy"
            if res is None and gplies[j] >= int(max_plies):
                if tb_probe is not None and on_max_plies == ON_MAX_PLIES_ABORT:
                    # Finish the pass first: the games it reaps are recorded,
                    # then EVERY unresolved game is banked and the run raises.
                    unresolved_js.append(j)
                    continue
                # Not naturally decided and not TB-covered: under
                # --on-max-plies draw (or without Syzygy) scored as a draw,
                # termination "max_plies", counted in max_plies_unresolved.
                res = "*"
                termination = "max_plies"
            if res is not None:
                _record(j, res, termination)
                done += 1
            else:
                kb.append(b)
                kg.append(gids[j])
                ka.append(awhite[j])
                kp.append(gplies[j])
                kf.append(gfens[j])
                kr.append(groots[j])
                ks.append(gstacks[j])
                ko.append(goffs[j])
                kt.append(gt0[j])
        if unresolved_js:
            for j in unresolved_js:
                _bank_unresolved(
                    unresolved_sink, pair_id=ids[gids[j] // 2], half=gids[j] % 2,
                    a_is_white=bool(awhite[j]), start_fen=gfens[j],
                    moves=tuple(boards[j].move_stack[goffs[j]:]),
                    duration_s=_arena_clock() - gt0[j], loop="rolling",
                )
            first = unresolved_js[0]
            raise RuntimeError(
                f"strict Syzygy arena reached max_plies with {len(unresolved_js)} unresolved game(s), first "
                f"pair={ids[gids[first] // 2]} half={gids[first] % 2}; "
                "refusing a fabricated draw (--on-max-plies abort)"
            )
        boards[checked:], gids[checked:], awhite[checked:], gplies[checked:] = kb, kg, ka, kp
        gfens[checked:], goffs[checked:], gt0[checked:] = kf, ko, kt
        groots[checked:], gstacks[checked:] = kr, ks
        # Submit full pair IDs after reap. The monitor buffers faster suffix
        # completions until all earlier pairs are complete; no missing-pair
        # imputation or completion-order selection enters the LLR.
        if sprt is not None:
            complete_ids = [ids[k] for k in range(len(ids))
                            if game_scores[2*k] is not None and game_scores[2*k+1] is not None]
            if sprt_should_stop(
                sprt, complete_pair_scores(game_scores), pair_ids=complete_ids, where="rolling",
            ):
                break
        # Deadline check goes AFTER the reap, not before it. Checking first
        # discarded every game that had finished on the ply we just played —
        # up to pool_size of them, and measurably: the 2026-07-31 proof run
        # banked 100 games but scored 96, and 118 but scored 114. Reaping first
        # costs nothing (no ply is played below this point) and cannot fabricate
        # anything, because `_record` still only runs for a game with a result.
        if deadline is not None and _arena_clock() >= deadline:
            print(
                f"[arena] max-seconds reached after {_arena_clock() - t0:.0f}s: "
                f"stopping with {done}/{n_games} games finished — "
                f"scoring COMPLETE PAIRS only",
                flush=True,
            )
            break
        # Replacement openings need the same rules and tablebase checks as
        # the initial pool before either seat searches. Only reap the new
        # suffix until the pool is stable, leaving live games untouched.
        checked = len(boards)
        _refill()
        if len(boards) > checked:
            continue
        checked = 0
        if free_cached_vram and not drain_freed and not queue and len(boards) < pool_size:
            # Drain has begun: the queue is empty, so the pool only shrinks from
            # here and the allocator's full-width segments will never be reused.
            # Freed ONCE, at the transition — doing it per ply would sync the
            # device on each of the last ~pool_size plies for no further gain.
            _free_cached_vram(device)
            drain_freed = True
        if not boards:
            if queue and sprt_lookahead_pairs is not None:
                raise RuntimeError("SPRT admission stalled before the next canonical look")
            break
        if done - last_report >= report_every:
            print(
                f"[arena] rolling: {done}/{n_games} games done, "
                f"{len(boards)} active ({_arena_clock() - t0:.0f}s)",
                flush=True,
            )
            # Running Elo over the pairs that have BOTH colorings finished so far,
            # so the standings stream in instead of only printing at the end.
            # Resumed pairs are part of the sample, so the RUNNING block must
            # count them: a run killed again would otherwise be read off a
            # block that understates its own n (the ratchet reads these blocks
            # when the process does not survive to the final summary).
            ready = list(prior_pair_scores or []) + complete_pair_scores(game_scores)
            if ready:
                print(f"[arena] RUNNING Elo after {len(ready)} complete pairs:", flush=True)
                print_summary(summarize_pentanomial(pentanomial_counts(ready)))
            last_report = done
        active = list(range(len(boards)))
        a_to_move, b_to_move = split_active_by_side_to_move(active, boards, awhite)
        for seat, model, idxs, sims, extra, side, ev in (
            ("candidate", model_candidate, a_to_move, sims_candidate,
             dict(volatility_candidate or {}), search_candidate, evaluator_candidate),
            ("reference", model_reference, b_to_move, sims_reference, {}, search_reference,
             evaluator_reference),
        ):
            if not idxs:
                continue
            actions = _seat_search(tt_tally, seat, pick_moves_for_boards)(
                model, [boards[i] for i in idxs],
                device=device, rng=rng,
                mcts_type="gumbel", mcts_simulations=int(sims),
                temperature=float(temperature),
                gumbel_add_noise=bool(gumbel_add_noise),
                gumbel_overrides=overrides_with_volatility(side, extra),
                gumbel_vloss_weight=side.vloss_weight,
                gumbel_target_batch=side.target_batch,
                evaluator=ev,
                tb_probe=tb_probe,
            )
            # strict: same instrument as the chunked path above.
            apply_actions_to_boards(boards, idxs, actions, strict=True)
        for i in active:
            gplies[i] += 1

    if free_cached_vram:
        _free_cached_vram(device)
    if sprt is not None:
        sprt.inflight_games = sorted((ids[gid // 2], gid % 2) for gid in gids)
        sprt.not_started_games = len(queue)
    return complete_pair_scores(game_scores)


# ---------------------------------------------------------------------------
# Game play — matched time (real UCI engine subprocesses)
# ---------------------------------------------------------------------------

def play_paired_games_matched_time(
    candidate_ckpt: str,
    reference_ckpt: str,
    openings: list[chess.Board],
    *,
    device: str,
    ms_per_move: int,
    max_plies: int,
    uci_args: str,
    deadline: float | None = None,
    pgn_sink: PgnSink | None = None,
    pair_ids: Sequence[int] | None = None,
    sprt: SprtMonitor | None = None,
    draw_rule: str = DEFAULT_DRAW_RULE,
) -> list[float]:
    """Pair-by-pair UCI match using the production engine inference path.

    ``deadline`` stops between PAIRS. A wall-clock budget is not a search knob
    — it changes nothing about the ruler — so unlike ``--search-shape`` and the
    vloss/target-batch family it is honoured here rather than refused. Pair
    granularity is the natural unit: this loop only ever appends a score once
    both colorings of an opening are played, so a truncated run drops the
    in-progress pair by construction.

    ``sprt`` (default None = today's fixed-N behaviour) looks at that same pair
    boundary, immediately after each pair's score is appended.
    """
    import chess.engine

    from scripts.match_vs_uci import _open_engine, _score_for_a, play_one_game

    limit = chess.engine.Limit(time=float(ms_per_move) / 1000.0)
    # Global pair ids (see the chunked loop): a resumed run plays a
    # non-contiguous subset of the schedule.
    ids = list(range(len(openings))) if pair_ids is None else list(pair_ids)
    if len(ids) != len(openings):
        raise ValueError(
            f"pair_ids has {len(ids)} entries for {len(openings)} openings"
        )

    def engine_cmd(ckpt: str) -> str:
  # _open_engine shlex-splits the command, so quote anything path-like.
        cmd = (
            f"{shlex.quote(sys.executable)} -m chess_anti_engine.uci "
            f"--checkpoint {shlex.quote(ckpt)} --device {shlex.quote(device)}"
        )
        if uci_args:
            cmd = f"{cmd} {uci_args}"
        return cmd

    eng_a = eng_b = None
    pair_scores: list[float] = []
    announce_sprt_armed(sprt, where="matched_time")
    try:
        print(f"[arena] starting candidate engine: {engine_cmd(candidate_ckpt)}")
        eng_a = _open_engine(engine_cmd(candidate_ckpt), cwd=str(REPO_ROOT))
        print(f"[arena] starting reference engine: {engine_cmd(reference_ckpt)}")
        eng_b = _open_engine(engine_cmd(reference_ckpt), cwd=str(REPO_ROOT))
        for pair_idx, opening in enumerate(openings):
            if deadline is not None and _arena_clock() >= deadline:
                print(
                    f"[arena] max-seconds reached: stopping before pair "
                    f"{pair_idx + 1}/{len(openings)} with {len(pair_scores)} "
                    f"pairs complete",
                    flush=True,
                )
                break
            scores: list[float] = []
            for a_is_white in (True, False):
                _PAUSE.hold()
                eng_w, eng_b_side = (eng_a, eng_b) if a_is_white else (eng_b, eng_a)
                _g_t0 = _arena_clock()
                record = play_one_game(
                    eng_w, eng_b_side,
                    limit_w=limit, limit_b=limit,
                    enforce_nodes_w=False, enforce_nodes_b=False,
                    max_plies=int(max_plies),
                    start_board=opening,
                    game=(pair_idx, a_is_white),
                    draw_rule=draw_rule,
                )
                scores.append(_score_for_a(record.result, a_is_white=a_is_white))
                if pgn_sink is not None:
                    pgn_sink(
                        pair_id=ids[pair_idx],
                        half=0 if a_is_white else 1,
                        a_is_white=a_is_white,
                        start_fen=record.start_board.fen(),
                        moves=tuple(record.moves),
                        result=record.result,
                        termination=record.termination,
                        plies=record.plies,
                        duration_s=_arena_clock() - _g_t0,
                        chunk=None,
                        loop="matched_time",
                    )
            pair_scores.append(scores[0] + scores[1])
            print(
                f"[arena] pair {pair_idx + 1}/{len(openings)}: "
                f"pair_score={pair_scores[-1]:.1f} "
                f"running_score={sum(pair_scores) / (2 * len(pair_scores)):.3f}",
                flush=True,
            )
            if sprt_should_stop(sprt, pair_scores, pair_ids=ids[:len(pair_scores)], where="matched_time"):
                break
    finally:
        for eng in (eng_a, eng_b):
            if eng is not None:
                try:
                    eng.quit()
                except chess.engine.EngineError:
                    pass  # already dead (e.g. crashed mid-match); keep closing the other
    return pair_scores


# ---------------------------------------------------------------------------
# Result record + JSONL log
# ---------------------------------------------------------------------------

def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def production_config_record() -> dict:
    """The banked IDENTITY of the config this run's search shape came from.

    One resolution, three fields, written together. A bare digest was enough
    while the config was a fixed in-tree path; it is not now that the file can
    be either the live yaml or the in-tree fallback, because a reader joining
    two rows cannot tell an unrecognised digest ("a config I have not seen")
    from a non-authoritative one ("a config that was never production's").
    ``config_authoritative`` is the field that answers the second question, and
    it is the one that decides whether the row belongs in a table at all.
    """
    try:
        cfg = production_config()
    except (OSError, SystemExit):
        return {
            "config_hash": "unknown",
            "config_name": "unknown",
            "config_authoritative": False,
        }
    return {
        "config_hash": cfg.sha256[:12],
        "config_name": cfg.path.name,
        "config_authoritative": bool(cfg.authoritative),
    }


def build_result_record(
    summary: PentanomialSummary,
    *,
    mode: str,
    candidate: str,
    reference: str,
    openings_path: str,
    opening_plies: int | None,
    sims_candidate: int | None,
    sims_reference: int | None,
    ms_per_move: int | None,
    temperature: float,
    gumbel_add_noise: bool,
    max_plies: int,
    seed: int,
    device: str,
    duration_s: float,
    openings_kind: str = "book",
    label: str | None = None,
    volatility_candidate: dict[str, float] | None = None,
    search_candidate: SideSearch | None = None,
    search_reference: SideSearch | None = None,
    games_requested: int | None = None,
    max_seconds: float | None = None,
    truncated: bool = False,
    game_log: str | None = None,
    game_log_fingerprint: str | None = None,
    game_log_agrees: bool = True,
    resumed_pairs: int = 0,
    resumed_orphan_pairs: int = 0,
    compile_setting: str = COMPILE_UNKNOWN,
    compile_values: Sequence[str] = (),
    hoist_setting: str = HOIST_UNKNOWN,
    hoist_values: Sequence[str] = (),
    eval_max_batch: int | None = None,
    eval_leaf_cap_uncapped: int | None = None,
    eval_leaf_cap_bound: bool = False,
    max_concurrent_games: int | None = None,
    arena_pool: int | None = None,
    sprt: dict[str, Any] | None = None,
    eval_cuda_graphs: bool | None = None,
    eval_cuda_graph_stats: dict[str, Any] | None = None,
) -> dict:
    elo_lo, elo_hi = summary.elo_ci95
    return {
        # WHICH search produced this Elo. Rows without these keys predate
        # 2026-07-29 and were all measured on the play shape at vloss_weight=0
        # regardless of what their argv suggests.
        "search_candidate": None if search_candidate is None else search_candidate.as_record(),
        "search_reference": None if search_reference is None else search_reference.as_record(),
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        **production_config_record(),
        "mode": mode,
        "label": label,
        "volatility_candidate": volatility_candidate,
        "candidate": candidate,
        "reference": reference,
        # `games`/`pairs` are what was PLAYED AND SCORED. `games_requested` and
        # `truncated` are what makes a wall-clock-capped row readable: a 40-game
        # row that asked for 200 is a valid small sample, not a 200-game claim.
        "games": summary.games,
        "pairs": summary.pairs,
        "games_requested": games_requested,
        "max_seconds": max_seconds,
        "truncated": bool(truncated),
        # Crash-resilience / resume provenance. `resumed_pairs` > 0 means this
        # row is a SPLICE of two processes' games — same schedule and same
        # settings (the fingerprint is checked before a single pair is
        # reused), but not one continuous run.
        "game_log": game_log,
        "game_log_fingerprint": game_log_fingerprint,
        "game_log_agrees": bool(game_log_agrees),
        "resumed_pairs": int(resumed_pairs),
        "resumed_orphan_pairs": int(resumed_orphan_pairs),
        # torch.compile is NOT in the resume fingerprint (see
        # arena_game_log_settings), so a resumed row can span a compiled
        # segment and an eager one — daily_gate_ratchet.sh re-derives the flag
        # from free VRAM on every retry. `compile` is what THIS process ran;
        # `compile_values` is every setting the scored games were played under,
        # and `mixed_compile` says they are not all the same.
        "compile": compile_setting,
        "compile_values": list(compile_values) or [compile_setting],
        "mixed_compile": len(set(compile_values)) > 1,
        # The evaluator hoist, recorded exactly like compile and for the same
        # reason: outside the resume fingerprint, and able to change the
        # arithmetic. `eval_leaf_cap_bound` is the field that makes a shrunken
        # search identifiable afterwards -- `eval_max_batch` alone cannot say
        # whether it bound, because that depends on topk, concurrency AND
        # whether a side's model computes dynamic relations.
        #
        # ⚑ These two are POST-LOAD EXACT, not the launch-time floor: run_arena
        # re-derives them once the checkpoints are in hand and can be asked for
        # `use_dynamic_relations`. The launch check necessarily runs earlier
        # (its refusal has to beat the compile) and under-reports for a
        # relations-on model, so a record written from that estimate would say
        # bound=False about a search that was bound.
        "eval_hoist": hoist_setting,
        "eval_hoist_values": list(hoist_values) or [hoist_setting],
        "mixed_eval_hoist": len(set(hoist_values)) > 1,
        "eval_max_batch": eval_max_batch,
        # Realized off the evaluator objects (None: no hoisted evaluator).
        # Outcome-neutral (measured bitwise-identical forwards), so it is
        # recorded, not fingerprinted -- like `compile`, minus the numerics.
        "eval_cuda_graphs": eval_cuda_graphs,
        # Per side: graph replays vs dense forwards that ran eager, and why --
        # the evidence that "graphs on" took effect (None when graphs are off).
        "eval_cuda_graph_stats": eval_cuda_graph_stats,
        "eval_leaf_cap_uncapped": eval_leaf_cap_uncapped,
        "eval_leaf_cap_bound": bool(eval_leaf_cap_bound),
        # ⚑ THE INPUTS the two fields above are a FUNCTION OF, banked so a row
        # can be re-derived instead of only read. `eval_leaf_cap_uncapped` is
        # computed from the POOL — the concurrency ceiling capped by the loaded
        # opening pairs (`arena_pool_size`) — and at mcg 128 / topk 32 that is
        # 4096 rows over a full schedule, 2560 over 40 games and 512 over 2. A
        # row that banked only the answer would be unreproducible from its own
        # fields, and `games` cannot substitute: a short --openings-fen list
        # shrinks the pool below what --games asked for.
        #
        # `arena_pool` is what the bound was ACTUALLY taken over;
        # `max_concurrent_games` is the ceiling the operator asked for, kept
        # separately because the gap between them is the thing worth seeing.
        # Both null on rows written before this field existed — never 0, which
        # would be a claim about a run the field never covered.
        "max_concurrent_games": max_concurrent_games,
        "arena_pool_size": arena_pool,
        "openings": openings_path,
        "openings_kind": openings_kind,
        "opening_plies": opening_plies,
        "sims_candidate": sims_candidate,
        "sims_reference": sims_reference,
        "ms_per_move": ms_per_move,
        "temperature": temperature,
        "gumbel_add_noise": gumbel_add_noise,
        "max_plies": max_plies,
        "seed": seed,
        "device": device,
        "pentanomial": dict(zip(PAIR_LABELS, summary.counts)),
        "score": round(summary.score, 5),
        "score_se": None if summary.score_se is None else round(summary.score_se, 5),
        "interval_status": summary.interval_status,
        "elo": None if summary.elo is None else round(summary.elo, 2),
        "elo_ci95": [
            None if elo_lo is None else round(elo_lo, 2),
            None if elo_hi is None else round(elo_hi, 2),
        ],
        # ⚑ ABSENT, not null, on a run without --sprt. runs/arena_results.jsonl
        # is a shared append-only aggregate with years of rows in it, and the
        # fixed-N default has to keep producing byte-identical records; a
        # `"sprt": null` on every row would be a schema change bought for
        # nothing. Present means the run was sequential, and then `elo`/`elo_ci95`
        # ABOVE are conditioned on a stopping rule (see the record's `caveat`)
        # rather than being fixed-N estimates.
        **({"sprt": sprt} if sprt is not None else {}),
        "duration_s": round(duration_s, 1),
        "argv": sys.argv,
    }


def append_result(record: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def _abort_void(exc: ActionDecodeError, *, completed_pairs: int) -> NoReturn:
    """End the run VOID: named line on stderr, non-zero exit, no result row.

    A corrupted instrument must not bank a reading — `append_result` is never
    reached, so the JSONL keeps no row for this arena and no downstream fit can
    pick one up. The pairs that DID complete are named rather than left as a
    bare traceback: the operator needs to know how much of the budget burned.
    ``completed_pairs`` is what the driver had banked, so the rolling path
    reports 0 (it returns only on success) while the chunked path reports the
    chunks that finished.
    """
    print(
        f"[arena] VOID — action id {exc.index} decoded to no legal move "
        f"({exc.detail}); side to move {'white' if exc.turn else 'black'}, "
        f"fen {exc.fen!r}. {completed_pairs} complete pair(s) had been banked "
        "by the driver; NO result row was written. The action space and the "
        "checkpoints disagree, so every game in this run is unscorable — "
        "rerun after fixing the encoding, do not salvage the partial score.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(2)


def print_summary(summary: PentanomialSummary) -> None:
    counts = dict(zip(PAIR_LABELS, summary.counts))
    elo_lo, elo_hi = summary.elo_ci95

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:+.1f}"

    print()
    print(f"[arena] {summary.games} games ({summary.pairs} opening pairs)")
    print(f"[arena] pentanomial (candidate POV): {counts}")
    se_text = "n/a" if summary.score_se is None else f"{summary.score_se:.4f}"
    print(f"[arena] score: {summary.score:.4f} +/- {se_text} (SE)")
    if summary.interval_status != "available_normal_approximation":
        print(f"[arena] score 95% CI: n/a ({summary.interval_status})")
    # flush is LOAD-BEARING, not cosmetic, and this ONE line is by itself the
    # whole fix for the 2026-07-30/31 ratchet outage. Every caller redirects
    # stdout to a file, so it is block-buffered, and the ratchet runs this
    # script under `timeout -k 20` — SIGKILL discards the buffer.
    #
    # Buffering is not all-or-nothing: each flush=True print pushes everything
    # written before it, so the loss is always exactly the LAST block. The
    # RUNNING-Elo header above each block flushed while these five lines did
    # not, so the block was only ever saved by the NEXT header. A run that
    # printed several blocks kept all but the last (2026-07-28/29 recorded rows
    # this way); a run slow enough to print only one lost everything, and its
    # log ends EXACTLY at
    #   [arena] RUNNING Elo after 6 complete pairs:
    # so daily_gate_ratchet.sh's `grep '^\[arena\] Elo:'` found nothing and
    # wrote no CSV row. See data/ratchet/arena_2026-07-3*_vs_prev.log
    # .broken_flush_evidence, whose last byte is that header.
    print(f"[arena] Elo: {fmt(summary.elo)}  95% CI: [{fmt(elo_lo)}, {fmt(elo_hi)}]",
          flush=True)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def unresolved_games_path(log_path: Path) -> Path:
    """Sidecar that banks games an --on-max-plies abort refused to score."""
    return log_path.with_name(log_path.name + ".unresolved.jsonl")


def count_max_plies_games(log_path: Path) -> tuple[int | None, int]:
    """(scored games that reached --max-plies unresolved, rows that could not be keyed).

    Read from the game log's latest row per (pair_id, half), so a resumed run
    counts its kept games as well as this process's. It runs AFTER every game
    is played, so it must never raise: a row without an integer pair_id / half
    is skipped and counted, and an unreadable log gives None.
    """
    try:
        log = read_game_log(log_path)
    except (OSError, ValueError):
        return None, 0
    keyed: list[dict[str, Any]] = []
    unkeyable = 0
    for r in log.games:
        try:
            keyed.append({**r, "_key": (int(r["pair_id"]), int(r["half"]))})
        except (KeyError, TypeError, ValueError):
            unkeyable += 1
    rows = latest_rows_by_key(keyed, lambda r: r["_key"])
    return sum(1 for r in rows.values() if r.get("termination") == "max_plies"), unkeyable


def count_banked_aborts(path: Path) -> int:
    """Games banked by earlier --on-max-plies aborts of this log (a resumed run's evidence)."""
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            n += json.loads(line).get("kind") == "unresolved_at_max_plies"
        except (json.JSONDecodeError, AttributeError):
            continue
    return n


def run_arena(
    *,
    candidate: str,
    reference: str,
    games: int,
    openings_path: Path | None,
    opening_plies: int,
    openings_fen: Path | None = None,
    mode: str,
    sims_candidate: int,
    sims_reference: int,
    ms_per_move: int,
    max_plies: int,
    temperature: float,
    gumbel_add_noise: bool,
    device: str,
    seed: int,
    out_path: Path | None,
    uci_args: str = "",
    label: str | None = None,
    volatility_candidate: dict[str, float] | None = None,
    max_concurrent_games: int = 128,
    report_every: int = 64,
    max_seconds: float | None = None,
    syzygy_path: str | None = None,
    tb_max_pieces: int = 6,
    on_max_plies: str = ON_MAX_PLIES_ABORT,
    draw_rule: str = DEFAULT_DRAW_RULE,
    compile_models: bool = True,
    rolling: bool = True,
    search_candidate: SideSearch | None = None,
    search_reference: SideSearch | None = None,
    pgn_out: Path | None = None,
    pgn_candidate_name: str | None = None,
    pgn_reference_name: str | None = None,
    resume: bool = False,
    game_log_path: Path | None = None,
    eval_max_batch: int = DEFAULT_EVAL_MAX_BATCH,
    sprt: SprtSpec | None = None,
    sprt_lookahead_pairs: int | None = None,
    durable_source_seal: ValidatedSourceSeal | None = None,
    durable_source_seal_sha256: str | None = None,
    pair_receipts_dir: Path | None = None,
    value_candidate: SeatValue | None = None,
    value_reference: SeatValue | None = None,
) -> dict:
    """Run one standardized arena and return (and optionally log) the record.

    ``search_candidate`` / ``search_reference`` are mandatory for
    ``matched_sims`` — this is the single funnel every arena entry point goes
    through (arena_standard, elo_vs_sims, anything future), so refusing to run
    without an explicit shape here is what makes "which search did I measure?"
    unanswerable-by-omission impossible. ``matched_time`` runs real UCI
    subprocesses, which carry their own play shape; pass search knobs there via
    ``--uci-args`` instead.

    ``sprt`` (default None) turns the run into a sequential test against a
    PREREGISTERED boundary: ``--games`` becomes a hard CAP rather than the sample
    size, and the deliverable is the H1/H0/INCONCLUSIVE verdict. None leaves
    every byte of the fixed-N path, and of its JSONL record, unchanged.
    """
    if durable_source_seal_sha256 is not None:
        raise SystemExit(
            "bare durable_source_seal_sha256 is refused; pass a ValidatedSourceSeal "
            "returned by validate_source_seal"
        )
    if durable_source_seal is not None and type(durable_source_seal) is not ValidatedSourceSeal:
        raise SystemExit("durable_source_seal must come from validate_source_seal")
    durable = durable_source_seal is not None
    durable_source_seal_sha256 = (
        durable_source_seal.sha256 if durable_source_seal is not None else None
    )
    if (durable and (pair_receipts_dir is None or pgn_out is None
                     or game_log_path is None or sprt is not None
                     or sprt_lookahead_pairs is not None
                     or mode != "matched_sims" or games != 1152
                     or syzygy_path is None or tb_max_pieces != 6
                     or max_seconds is None or not 0 < max_seconds <= 3200)):
        raise SystemExit(
            "durable paired arena requires fixed 1152-game matched_sims, "
            "six-man Syzygy, PGN, explicit game log/receipts, no SPRT, "
            "and --max-seconds in (0, 3200]"
        )
    if sprt_lookahead_pairs is not None:
        if type(sprt_lookahead_pairs) is not int or sprt_lookahead_pairs < 0:
            raise SystemExit("--sprt-lookahead-pairs must be a nonnegative integer")
        if sprt is None or mode != "matched_sims" or not rolling or max_concurrent_games < 2:
            raise SystemExit("--sprt-lookahead-pairs requires rolling matched_sims SPRT and >= 2 game slots")
    if syzygy_path is not None:
        if mode != "matched_sims":
            raise SystemExit("--syzygy is supported only in matched_sims")
        if type(syzygy_path) is not str or not syzygy_path.strip():
            raise SystemExit("--syzygy requires a nonempty tablebase path")
        if type(tb_max_pieces) is not int or not 3 <= tb_max_pieces <= 7:
            raise SystemExit("--syzygy-max-pieces must be an integer from 3 through 7")
        if volatility_candidate is not None:
            raise SystemExit("--syzygy cannot use candidate volatility search (Python Gumbel path)")
        if pgn_out is None:
            raise SystemExit("--syzygy requires --pgn-out to bank auditable game moves")
        from chess_anti_engine.selfplay import match as match_helpers
        if not match_helpers._HAS_GUMBEL_C:
            raise SystemExit("--syzygy requires compiled Gumbel search")
    if games < 2 or games % 2 != 0:
        raise SystemExit("--games must be even and >= 2 (paired openings)")
    if max_plies < 1:
        raise SystemExit("--max-plies must be positive (otherwise games can score without a move)")
    if openings_path is not None and opening_plies < 1:
        raise SystemExit("--opening-plies must be positive for an opening book")
    if seed < 0:
        raise SystemExit("--seed must be nonnegative")
    if mode == "matched_sims":
        if max_concurrent_games < 1:
            raise SystemExit("--max-concurrent-games must be positive")
        if sims_candidate < 1 or sims_reference < 1:
            raise SystemExit("--sims must be positive for both seats (check --sims-candidate and --sims-reference)")
    value_candidate = value_candidate if value_candidate is not None and value_candidate.active else None
    value_reference = value_reference if value_reference is not None and value_reference.active else None
    hybrid_seats = [role for role, seat in (("candidate", value_candidate),
                                            ("reference", value_reference)) if seat is not None]
    if hybrid_seats:
        if mode != "matched_sims":
            raise SystemExit("--<seat>-value-from / --<seat>-value-recal need matched_sims: matched_time "
                             "plays UCI subprocesses that load their own nets")
        if volatility_candidate is not None:
            raise SystemExit("--<seat>-value-from / --<seat>-value-recal cannot combine with --volatility-*: "
                             "that search runs the Python path and reads the volatility head, which the "
                             "hybrid does not define")
        if compile_models:
            raise SystemExit(
                "--compile on is refused with --<seat>-value-from / --<seat>-value-recal: the hybrid "
                "forward is untested under torch.compile. Run --compile off (or auto, which resolves to "
                "off): on CUDA the evaluator's graphs capture the hybrid's eager forward, both nets in "
                "one graph per batch shape")
    if eval_max_batch < 0:
        raise SystemExit("--eval-max-batch must be >= 0 (0 disables the hoist)")
    # CUDA graphs of the hoisted evaluator's eager dense forward are the ONE
    # fast path (outputs measured bitwise identical to eager, PR #1414) and are
    # used wherever they can run: matched_sims with a hoisted evaluator on CUDA,
    # eager models. They cannot run (and the eager forward is used) on CPU,
    # with --eval-max-batch 0 or --volatility-* (no hoisted evaluator), in
    # matched_time (the engines own their evaluators), or under torch.compile
    # (the graphs capture the EAGER forward; only an explicit --compile on
    # compiles where graphs could run). The realised mode is recorded.
    eval_cuda_graphs = bool(
        mode == "matched_sims" and not compile_models
        and graphs_can_run(device=device, eval_max_batch=eval_max_batch,
                           volatility=volatility_candidate is not None)
    )
    # What the hoisted evaluators REALIZED, read back off them once built;
    # None when no evaluator was hoisted (matched_time, CPU, --eval-max-batch 0).
    _realized_eval_cuda_graphs: bool | None = None
    _graph_evaluators: tuple[Any, Any] | None = None
    if mode == "matched_sims" and (search_candidate is None or search_reference is None):
        raise SystemExit(
            "matched_sims needs an explicit search shape: pass --search-shape "
            f"{{{'|'.join(SEARCH_SHAPES)}}}. 'training' is what production selfplay "
            f"runs, read from {production_config_path().name} at run time (linear root; "
            "c_scale/topk/vloss_weight/target_batch all come from that yaml, so "
            "they are not quoted here); 'play' is the tuned UCI/match shape "
            "(c_scale 0.025, topk 32, log root, vloss_weight 3). There is no "
            "default because the silent one was wrong for every arena in "
            "docs/experiment_ledger.md."
        )
    if mode == "matched_time" and (search_candidate is not None or search_reference is not None):
        raise SystemExit(
            "matched_time plays through UCI engine subprocesses, which use their "
            "own play shape; --search-shape cannot apply. Use --uci-args."
        )
    if mode == "matched_time" and (moved := _uci_device_override(uci_args)) is not None:
        # The engines would play on another card than the one this run identifies (the UCI
        # engine's --devices overrides --device), so the recorded provenance would be false.
        raise SystemExit(
            f"matched_time: --uci-args sets the engine device ({moved!r}); pass the card with "
            "--device so the arena identifies the card the games play on"
        )
    n_pairs = games // 2
    rng = np.random.default_rng(seed)
    # Anchored HERE, not at the play loop, so opening sampling and the two
    # ~700MB checkpoint loads are inside the budget the caller granted — they
    # are what the caller's `timeout` counts, and on a contended box they are
    # not small (data/ratchet/arena_2026-07-31_vs_boot512.log spent its whole
    # 880s window before the play loop started).
    deadline = None if max_seconds is None else _arena_clock() + float(max_seconds)

    if (openings_path is None) == (openings_fen is None):
        raise SystemExit("exactly one of openings_path / openings_fen is required")
    if openings_fen is not None:
        print(f"[arena] loading FEN openings from {openings_fen} (seed={seed})")
        openings = load_fen_openings(openings_fen, n_pairs=n_pairs, rng=rng)
    else:
        assert openings_path is not None
        print(f"[arena] sampling {n_pairs} openings from {openings_path} (seed={seed})")
        openings = load_paired_openings(
            openings_path, n_pairs=n_pairs, max_plies=opening_plies, rng=rng,
        )
    if durable and len(openings) != 576:
        raise SystemExit("durable arena requires exactly 576 frozen opening pairs")

    # ---- evaluator cap checks --------------------------------------------
    # These live HERE: after the shape refusals (so both sides' topk are
    # resolved), after the openings are loaded (so the POOL the schedule can
    # fill is known, which `--games` alone cannot say for a short FEN list),
    # and still before any checkpoint load or compile — a refusal must beat a
    # multi-minute compile, and opening sampling creates no files, so nothing
    # is left behind. ONLY on a path that will actually build an evaluator:
    # matched_time plays through UCI subprocesses and a CPU arena is excluded
    # by design, so a cap that can never bind must not refuse either of them.
    _no_hoist = no_hoist_reason(
        mode=mode, device=device, eval_max_batch=eval_max_batch,
        volatility_candidate=volatility_candidate,
    )
    pool_size = arena_pool_size(
        max_concurrent_games=max_concurrent_games, n_pairs=len(openings),
    )
    uncapped_leaf_rows = (
        arena_uncapped_leaf_rows(
            max_concurrent_games=pool_size,
            sides=(search_candidate, search_reference),
        )
        if _no_hoist is None else 0
    )
    leaf_cap_bound = _no_hoist is None and eval_max_batch < uncapped_leaf_rows
    if _no_hoist is None and eval_max_batch < pool_size:
        # Refused HERE, not on the ply that trips it. The C gumbel ROOT submit
        # is handed every board on one side at once and is NOT bucketed against
        # the evaluator's cap, so `get_input_buffer` would raise `batch N > max
        # M` mid-arena -- after the checkpoint load and a multi-minute compile,
        # and after the PGN/game log already exist.
        #
        # ⚑ Compared against the POOL, not --max-concurrent-games: the root
        # submit carries one side of the games actually in flight, so a 2-game
        # arena at mcg 128 can only ever hand it two boards and refusing a cap
        # of 32 there would reject a configuration the search can serve.
        #
        # ⚑ The remedy deliberately does NOT say "raise it to the pool size".
        # That is the value at which the ROOT submit stops raising and the LEAF
        # cap binds HARDEST: at a pool of 128 the search asks for 4096 leaf
        # rows, so a cap of 128 would run and flush ~32 times per halving rep. Naming
        # the bare minimum would trade a loud crash for a quiet search change.
        raise SystemExit(
            f"--eval-max-batch {eval_max_batch} is below this arena's pool of "
            f"{pool_size} concurrent game(s) (--max-concurrent-games "
            f"{max_concurrent_games} against {len(openings)} loaded opening "
            f"pair(s)): the search's root batch is up to one whole side of the "
            f"pool and the hoisted evaluator would refuse it.\n"
            f"  Use --eval-max-batch {uncapped_leaf_rows} — this arena's uncapped "
            f"leaf-buffer size, at which the search runs unchanged — or "
            f"--eval-max-batch 0 to keep the per-call evaluators.\n"
            f"  Anything between {pool_size} and {uncapped_leaf_rows} "
            f"runs, but SHRINKS THE SEARCH rather than just the memory."
        )
    if leaf_cap_bound:
        # Allowed, warned, and recorded — the way compile is. It changes the
        # arithmetic, there are legitimate reasons to want it (a smaller card),
        # and refusing would take the option away. What is not allowed is it
        # being quiet.
        _warn_leaf_cap_binds(eval_max_batch, uncapped_leaf_rows, late=False)

    # ---- crash-resilient game log + resume -------------------------------
    # Decided before any file is created and before either checkpoint is
    # loaded: a refusal here must not leave a stray PGN behind, and a
    # fully-resumed schedule must not pay for two ~700MB loads and a 4-minute
    # compile to play zero games.
    openings_source = str(openings_fen if openings_fen is not None else openings_path)
    openings_kind = "fen" if openings_fen is not None else "book"
    # Hashed ONCE, before any resume decision: a resume onto rewritten files is
    # refused, and every result row carries what was actually played.
    provenance = arena_provenance(candidate, reference, openings_source,
                                  value_candidate=value_candidate, value_reference=value_reference)
    log_settings = arena_game_log_settings(
        mode=mode,
        candidate=candidate,
        reference=reference,
        games=games,
        seed=seed,
        openings_path=openings_source,
        openings_kind=openings_kind,
        opening_plies=None if openings_fen is not None else opening_plies,
        sims_candidate=sims_candidate if mode == "matched_sims" else None,
        sims_reference=sims_reference if mode == "matched_sims" else None,
        ms_per_move=ms_per_move if mode == "matched_time" else None,
        max_plies=max_plies,
        temperature=temperature,
        gumbel_add_noise=gumbel_add_noise,
        search_candidate=search_candidate,
        search_reference=search_reference,
        volatility_candidate=volatility_candidate,
        uci_args=uci_args,
        syzygy_path=syzygy_path,
        tb_max_pieces=tb_max_pieces,
    )
    if sprt_lookahead_pairs is not None:
        # Enabled admission changes batching/RNG consumption. Bind it on resume;
        # omission preserves historical settings fingerprints byte for byte.
        log_settings["sprt_lookahead_pairs"] = sprt_lookahead_pairs
    if durable:
        log_settings["durable_source_seal_sha256"] = durable_source_seal_sha256
    # A hybrid seat plays a different evaluator from the plain checkpoint of
    # the same path, so its settings (value-from path, [T, b]) are bound into
    # the fingerprint: a hybrid run keys its own game log and can never resume
    # into, or pool as, a plain run. Added only when set, so every plain
    # fingerprint is unchanged byte for byte.
    if on_max_plies not in ON_MAX_PLIES_CHOICES:
        raise SystemExit(f"--on-max-plies must be one of {ON_MAX_PLIES_CHOICES}, got {on_max_plies!r}")
    if on_max_plies == ON_MAX_PLIES_DRAW and syzygy_path is None:
        raise SystemExit("--on-max-plies draw applies only with --syzygy: without it every game reaching "
                         "--max-plies is already scored a draw, so the flag would change nothing but the fingerprint")
    if on_max_plies != ON_MAX_PLIES_ABORT:
        # A run that scores max-plies games as draws is a different ruler from
        # one that refuses them; bound in so the two never resume into or pool
        # as each other. Added only when not the default, so every existing
        # fingerprint is unchanged byte for byte.
        log_settings["on_max_plies"] = on_max_plies
    draw_rule = validate_draw_rule(draw_rule)
    log_settings.update(draw_rule_log_settings(draw_rule, strict=syzygy_path is not None))
    # A legacy rolling refill could search an already decided opening.
    # Rolling and chunked runs can resume each other, so version both, but
    # preserve ordinary logs whose openings cannot be adjudicated at entry.
    if mode == "matched_sims" and any(
        outcome_for_rule(b, draw_rule) is not None
        or (syzygy_path is not None and not b.castling_rights and chess.popcount(b.occupied) <= tb_max_pieces)
        for b in openings
    ):
        log_settings["adjudicate_before_first_move"] = True
    if value_candidate is not None:
        log_settings["value_candidate"] = value_candidate.settings_record()
    if value_reference is not None:
        log_settings["value_reference"] = value_reference.settings_record()
    fingerprint = settings_fingerprint(log_settings)
    log_path = (
        Path(game_log_path) if game_log_path is not None
        else default_game_log_path(
            DEFAULT_GAME_LOG_DIR, label=label, fingerprint=fingerprint,
        )
    )
    had_log = log_path.exists() and log_path.stat().st_size > 0
    resumed: ArenaResume | None = None
    if had_log and not resume:
        # A header-only log may belong to an active loading/compiling writer.
        # Matching settings are not evidence that automatic takeover is safe.
        taken_over, note = take_over_header_only_log(
            log_path, fingerprint=fingerprint,
        )
        if taken_over:
            print(f"[arena] {note}", flush=True)
            had_log = False
        else:
            message = refuse_existing_log_message(
                log_path, resume_flag="--resume", out_flag="--games-out",
                fingerprint_keyed=game_log_path is None,
            )
            raise SystemExit(message + ("\n" + note if note else ""))
    if had_log:
        resumed = load_arena_resume(
            log_path, settings=log_settings, openings=openings, provenance=provenance,
        )
        if resumed.log_provenance == "absent":
            print(f"[arena] --resume: {log_path} predates recorded provenance; its earlier games' "
                  "nets cannot be checked against this invocation's sha256", flush=True)
    elif resume:
        # Not an error: wrappers pass --resume unconditionally (the ratchet
        # does, so its retries continue rather than abort). Never silent
        # either — the default log name is keyed on --label and on the settings
        # fingerprint, so a person who expected to continue a specific crashed
        # run needs to see WHICH path was looked for before watching it replay
        # from zero.
        print(
            f"[arena] --resume: no game log at {log_path} — nothing to resume, "
            f"this run starts from scratch. That path is keyed on --label and "
            f"on the settings fingerprint ({fingerprint}); if the crashed run "
            f"used a different label or any different setting, point "
            f"--games-out at its log.",
            flush=True,
        )
    if sprt is not None and sprt.first_pairs > len(openings):
        raise SystemExit("SPRT first_pairs exceeds the opening-pair cap")
    done_pair_ids = set(resumed.complete_pair_ids) if resumed is not None else set()
    orphan_pair_ids = set(resumed.orphan_pair_ids) if resumed is not None else set()
    loaded_pair_scores = list(resumed.pair_scores) if resumed is not None else []
    receipts = (
        DurablePairReceipts(
            pair_receipts_dir, seal_sha256=durable_source_seal.sha256,
            log=log_path, pgn=pgn_out,
        ) if durable_source_seal is not None and pair_receipts_dir is not None
        and pgn_out is not None
        else None
    )
    if receipts is not None:
        if resumed is not None:
            receipts.recover_and_verify(resumed.complete_pair_ids)
        elif any(receipts.directory.glob("pair_*.json")):
            raise SystemExit("durable pair receipts exist without their game log")
    remaining_ids = [i for i in range(len(openings)) if i not in done_pair_ids]
    openings_to_play = [openings[i] for i in remaining_ids]
    if resumed is not None:
        print(
            f"[arena] RESUMED {len(resumed.complete_pair_ids)} complete pairs "
            f"({resumed.games_loaded} games on file) from {log_path}; "
            f"{len(remaining_ids)}/{len(openings)} pairs left to play",
            flush=True,
        )
        if resumed.truncated_tail:
            print(
                "[arena] resume: the log's last line was truncated (the crash "
                "caught a write mid-flight); that game is replayed",
                flush=True,
            )
        if orphan_pair_ids:
            print(
                f"[arena] resume: {len(orphan_pair_ids)} pair(s) had only ONE "
                f"coloring played and are DISCARDED and replayed in full "
                f"(pentanomial scoring is pair-based): "
                f"{sorted(orphan_pair_ids)}",
                flush=True,
            )
    # `compile` is excluded from the resume fingerprint on purpose (a ratchet
    # retry at a lower concurrency or without compile must stay resumable), so
    # the mix it permits is surfaced here instead of being refused.
    this_compile = compile_tag(compile_models, mode=mode)
    this_hoist = hoist_tag(
        eval_max_batch, mode=mode, no_hoist=_no_hoist,
        uncapped_leaf_rows=uncapped_leaf_rows,
    )
    kept_hoist_tags = sorted(resumed.hoist_tags) if resumed is not None else []
    scored_hoist_tags = set(kept_hoist_tags)
    predicted_hoist_tags = scored_hoist_tags | (
        {this_hoist} if remaining_ids else set()
    )
    if len(predicted_hoist_tags) > 1:
        # Same forecast/fact split as the compile warning below: printed before
        # play where it can still change an operator's mind, while
        # `mixed_eval_hoist` in the record is what actually happened. "unknown"
        # here means the kept rows predate the field, so sameness cannot be
        # shown — which is a mix, not a match.
        print(
            f"[arena] WARNING: this resume is ABOUT TO MIX evaluator-hoist "
            f"settings. The pairs kept from {log_path} were played under "
            f"{kept_hoist_tags} and this process plays the remaining "
            f"{len(remaining_ids)} pair(s) under {this_hoist!r}. A tag of the "
            f"form 'N<M' means the leaf buffer was CAPPED BELOW what the search "
            f"asked for, so those games ran a different search, not merely a "
            f"different memory budget. eval_max_batch is deliberately outside "
            f"the resume fingerprint so a pre-hoist log stays resumable; the "
            f"result record's mixed_eval_hoist says whether the mix happened.",
            file=sys.stderr, flush=True,
        )
    kept_compile_tags = sorted(resumed.compile_tags) if resumed is not None else []
    # The tags of the games that end up SCORED. `this_compile` joins it after
    # the play loop, once it is known that this process scored a pair at all.
    scored_compile_tags = set(kept_compile_tags)
    predicted_tags = scored_compile_tags | (
        {this_compile} if remaining_ids else set()
    )
    if len(predicted_tags) > 1:
        # Printed BEFORE play, where it can still change an operator's mind, so
        # it is a forecast: `mixed_compile` in the result record is the fact.
        print(
            f"[arena] WARNING: this resume is ABOUT TO MIX torch.compile. The "
            f"pairs kept from {log_path} were played under "
            f"{kept_compile_tags} and this process plays the remaining "
            f"{len(remaining_ids)} pair(s) under {this_compile!r}. compile is "
            f"deliberately outside the resume fingerprint "
            f"(daily_gate_ratchet.sh re-derives it from free VRAM on every "
            f"retry), so this is allowed and the pooled Elo will span two "
            f"inference paths. The result record's mixed_compile says whether "
            f"it did: a run that scores no new pair mixes nothing.",
            file=sys.stderr, flush=True,
        )
    if resumed is not None:
        # Check before writers/checkpoint loads; changed stopping rules cannot
        # acquire a prospective interpretation by resuming an old bank.
        require_same_sprt_spec(resumed.sprt_spec, sprt)
    if (
        resumed is not None
        and resumed.games_loaded > 0
        and pgn_out is not None
        and not (pgn_out.exists() and pgn_out.stat().st_size > 0)
    ):
        # The PGN is opened in APPEND mode, so a resume writes only the games
        # this process plays. When the earlier segment's PGN is gone (or was
        # never asked for), the file that appears is a partial record of a run
        # whose JSONL is complete — and nothing downstream can tell.
        print(
            f"[arena] WARNING: --pgn-out {pgn_out} is missing or empty, but "
            f"{log_path} already holds {resumed.games_loaded} finished game(s). "
            f"The PGN will contain ONLY the games this process plays, not the "
            f"whole match the summary scores. Point --pgn-out at the earlier "
            f"segment's file, or treat this one as a partial record.",
            file=sys.stderr, flush=True,
        )
    pgn_writer: ArenaPgnWriter | None = None
    pgn_sink: PgnSink | None = None
    cand_name = ref_name = ""
    cand_search = ref_search = ""
    if pgn_out is not None:
        # An explicit name gets the hybrid suffix too: a hybrid seat must never share a
        # pooled-fit player name with the plain seat of the same checkpoint.
        cand_name = hybrid_engine_name(
            pgn_candidate_name or engine_name_from_checkpoint(candidate, fallback="candidate"), value_candidate)
        ref_name = hybrid_engine_name(
            pgn_reference_name or engine_name_from_checkpoint(reference, fallback="reference"), value_reference)
        if cand_name == ref_name:
            # Two players that share a name become ONE player in a pooled fit,
            # and the resulting rating is a silent average of both. Refuse
            # rather than emit a PGN that fits cleanly and means nothing.
            raise SystemExit(
                f"--pgn-out: candidate and reference both resolve to the engine "
                f"name {cand_name!r}. Pass --pgn-candidate-name / "
                f"--pgn-reference-name to distinguish them."
            )
        no_shape = "n/a (matched_time: UCI subprocess play shape)"
        cand_search = no_shape if search_candidate is None else search_candidate.describe()
        ref_search = no_shape if search_reference is None else search_reference.describe()
        base_tags = {
            "ConfigHash": production_config_record()["config_hash"],
            "GitSha": git_sha(),
            "ArenaMode": mode,
        }
        if syzygy_path is not None:
            base_tags["SyzygyProtocol"] = SYZYGY_MATCH_PROTOCOL
            base_tags["SyzygyMaxPieces"] = str(tb_max_pieces)
            base_tags["OnMaxPlies"] = on_max_plies
        if draw_rule != LEGACY_DRAW_RULE:
            base_tags["DrawRule"] = draw_rule
        if label:
            base_tags["ArenaLabel"] = label
        base_tags.update(seat_value_pgn_tags(provenance))
        pgn_writer = ArenaPgnWriter(
            pgn_out, event=label or "arena", base_tags=base_tags,
            durable=durable,
        )
        print(f"[arena] PGN output -> {pgn_out} "
              f"(White/Black = {cand_name} / {ref_name})", flush=True)

    # Created LAST, after every check that can still raise (--pgn-out's engine
    # name collision is one), because creating it writes the header: a run that
    # aborts after this point leaves a log behind, and the fixed re-run would
    # then hit the "log already exists" refusal for a reason unrelated to it.
    game_log = GameLogWriter(
        log_path, driver="arena_standard", settings=log_settings,
        resuming=had_log,
        durable=durable,
        # Recorded, NOT fingerprinted: a log has to say which hypothesis its
        # games were collected under — a verdict is unreadable a month later
        # without it. Resume compares this specification separately from game
        # settings. None on a fixed-N run,
        # and then the header keeps its pre-branch shape exactly.
        info={
            PROVENANCE_LOG_INFO_KEY: provenance,
            **({} if sprt is None else {SPRT_LOG_INFO_KEY: sprt.as_record()}),
        },
    )
    print(f"[arena] game log -> {log_path} (fingerprint {fingerprint})", flush=True)

    def _on_game(
        *,
        pair_id: int,
        half: int,
        a_is_white: bool,
        start_fen: str,
        opening_root_fen: str | None = None,
        opening_uci: Sequence[str] | None = None,
        moves: tuple[chess.Move, ...],
        result: str,
        termination: str,
        plies: int,
        duration_s: float,
        chunk: int | None = None,
        loop: str | None = None,
    ) -> None:
        """Persist ONE finished game. Called by all three play loops.

        WRITE ORDER IS THE INVARIANT: JSONL is written LAST; it is the commit
        record — anything not in it is replayed on resume. So the PGN (and its
        flush) goes first, and a crash in the window between the two costs a
        DUPLICATE PGN game tagged ``ResumeReplay`` on the next resume, which is
        visible and recoverable. The other order loses the PGN game outright
        with nothing to detect it: the resume reads a complete pair in the
        JSONL and never replays it. match_vs_uci.py orders its writes the same
        way.
        """
        if (opening_root_fen is None) != (opening_uci is None):
            raise ValueError("opening root FEN and UCI stack must occur together")
        has_history = opening_root_fen is not None
        if mode == "matched_time" and has_history:
            raise ValueError("matched_time opening stack was not preserved by UCI play")
        if has_history:
            if (not _is_runtime_str(opening_root_fen)
                    or not isinstance(opening_uci, (tuple, list))
                    or not all(_is_runtime_str(uci) for uci in opening_uci)):
                raise ValueError("opening history has invalid types")
            want_root, want_stack = _opening_history(openings[int(pair_id)])
            if (opening_root_fen != want_root or tuple(opening_uci) != want_stack
                    or start_fen != openings[int(pair_id)].fen()):
                raise ValueError("opening history differs from scheduled board")
            _check_opening_history(opening_root_fen, opening_uci, start_fen)
        played_uci_sha256 = _played_uci_sha256(moves)
        score = score_from_result(result, a_is_white=a_is_white)
        pgn_offset = pgn_out.stat().st_size if durable and pgn_out is not None else 0
        if pgn_writer is not None:
            extra = {
                "WhiteSearch": cand_search if a_is_white else ref_search,
                "BlackSearch": ref_search if a_is_white else cand_search,
                "Termination": termination,
                # For the informative-missingness check: if pairs complete
                # at different rates across matchups, the pairs a partial
                # run HAS from a slow matchup are its FAST ones, which are
                # systematically more decisive. No bootstrap fixes that, so
                # the evidence to detect it has to be IN the file.
                "Plies": str(int(plies)),
                "GameDurationSec": f"{float(duration_s):.2f}",
                # Provenance for a POOLED fit. Two runs with the same engine
                # names, ConfigHash, GitSha and SideSearch but different
                # evaluator caps played DIFFERENT searches -- a binding cap
                # makes the C tree re-batch the search (flush-and-resume) --
                # and Ordo would fit them as ONE player. The value is the
                # effective hoist state ("4096", "512<4032", "off", "n/a"),
                # the same string the game-log row carries, and its ABSENCE
                # identifies a PGN written by pre-hoist code: that is what makes
                # a banked file attributable without git archaeology.
                #
                # ⚑ Read from `this_hoist` HERE rather than declared in
                # `base_tags`: the writer is built before the checkpoints load,
                # so a base tag would freeze the pre-load FLOOR and a
                # relations-on side would stamp every game "4096" for a search
                # that was bound against 8192. Same by-reference closure the
                # game-log row's `eval_hoist` relies on.
                "EvaluatorHoist": this_hoist,
            }
            if opening_root_fen is not None and opening_uci is not None:
                extra["OpeningRootFEN"] = opening_root_fen
                extra["OpeningUCI"] = json.dumps(list(opening_uci), separators=(",", ":"))
                extra["PlayedUCISHA256"] = played_uci_sha256
            if int(pair_id) in orphan_pair_ids:
                # This pair is being REPLAYED because the crash left it half
                # played, and the PGN already holds that orphan game
                # (append-only: it cannot be unwritten). Tag the replacements
                # so a pooled fit can drop the stale row — for any PairId
                # carrying ResumeReplay, the games WITHOUT the tag are the
                # discarded orphans.
                extra["ResumeReplay"] = "1"
            pgn_writer.write_game(ArenaGame(
                white=cand_name if a_is_white else ref_name,
                black=ref_name if a_is_white else cand_name,
                result=result,
                moves=moves,
                start_fen=start_fen,
                pair_id=pair_id,
                pair_half=half,
                extra=extra,
            ))
        pgn_span = (
            file_span(pgn_out, pgn_offset, pgn_out.stat().st_size - pgn_offset)
            if durable and pgn_out is not None else None
        )
        row: dict[str, Any] = {
            "pair_id": int(pair_id),
            "half": int(half),
            "opening_index": int(pair_id),
            # The SCHEDULE's opening, which is what a resume matches against;
            # `start_fen` is what the loop actually played from, kept as
            # evidence that the two agree.
            "opening_fen": openings[int(pair_id)].fen(),
            "start_fen": start_fen,
            "a_is_white": bool(a_is_white),
            "result": result,
            "score_candidate": score,
            "plies": int(plies),
            "termination": termination,
            "seed": int(seed),
            # What played THIS game. compile is outside the resume
            # fingerprint, so a resumed log can hold both values.
            "compile": this_compile,
            "eval_hoist": this_hoist,
            # The card / stack that played THIS game (device_identity.identity_digest of
            # the result row's device_identity); device is outside the fingerprint too.
            "device_identity_sha256": played_on_sha256,
            "chunk": None if chunk is None else int(chunk),
            "loop": loop,
            "duration_s": round(float(duration_s), 2),
        }
        if opening_root_fen is not None and opening_uci is not None:
            row["opening_root_fen"] = opening_root_fen
            row["opening_uci"] = list(opening_uci)
            row["played_uci_sha256"] = played_uci_sha256
        if pgn_span is not None:
            row["durable_pgn_span"] = pgn_span
        log_offset = log_path.stat().st_size if durable else 0
        game_log.write_game(row)
        if receipts is not None and pgn_span is not None:
            log_span = file_span(
                log_path, log_offset, log_path.stat().st_size - log_offset,
            )
            receipts.record_game(
                int(pair_id), int(half), jsonl_span=log_span,
                pgn_span=pgn_span,
            )

    pgn_sink = _on_game
    unresolved_path = unresolved_games_path(log_path)

    def unresolved_sink(
        *, pair_id: int, half: int, a_is_white: bool, start_fen: str,
        moves: tuple[chess.Move, ...], duration_s: float, loop: str,
    ) -> None:
        """Bank the game an --on-max-plies abort discards.

        NOT written to the game log or the match PGN: the game log is the
        resume's commit record (a row there is a FINISHED game), and a ``*``
        PGN game is dropped by Ordo. A sidecar beside the log keeps it apart
        from every scored population while preserving its moves.
        """
        board = chess.Board(start_fen)
        san: list[str] = []
        for m in moves:
            san.append(board.san(m))
            board.push(m)
        row = {
            "kind": "unresolved_at_max_plies",
            "game_log": str(log_path),
            "fingerprint": fingerprint,
            "pair_id": int(pair_id),
            "half": int(half),
            "a_is_white": bool(a_is_white),
            "start_fen": start_fen,
            "final_fen": board.fen(),
            "moves_uci": [m.uci() for m in moves],
            "moves_san": san,
            "plies": len(moves),
            "max_plies": int(max_plies),
            "result": "*",
            "on_max_plies": on_max_plies,
            "draw_rule": draw_rule,
            "loop": loop,
            "duration_s": round(float(duration_s), 2),
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        repair_truncated_tail(unresolved_path)   # a torn line from a killed write must not fuse with this one
        with open(unresolved_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"[arena] unresolved max-plies game banked -> {unresolved_path}", flush=True)

    # ---- optional GSPRT early stop --------------------------------------
    # Built AFTER the resume load, and seeded with the resumed pairs: the
    # statistic is a function of the whole match, so an SPRT arena that crashed
    # and was resumed must decide on loaded + new, never on its own tail alone.
    # Built BEFORE play so its `pairs` count and boundary are printed by every
    # play loop that receives it.
    sprt_monitor: SprtMonitor | None = None
    if sprt is not None:
        sprt_monitor = SprtMonitor(
            sprt,
            prior_pair_scores=loaded_pair_scores,
            prior_pair_ids=sorted(done_pair_ids),
            pairs_cap=len(openings),
            granularity=(
                SPRT_GRANULARITY_CHUNK
                if mode == "matched_sims" and not rolling
                else SPRT_GRANULARITY_PAIR
            ),
        )
        sprt_monitor.not_started_games = 2 * len(remaining_ids)
        print(
            f"[arena] SPRT ON — --games {games} is now a HARD CAP "
            f"({len(openings)} pairs), not the sample size. "
            f"{sprt_monitor.spec.describe()}",
            flush=True,
        )

    # A no-op resume never constructs a probe. Keep telemetry explicitly
    # scoped to this process rather than implying resumed games were reprobed.
    tb_probe: SyzygyProbe | None = None
    t0 = _arena_clock()
    # Before any model is loaded or engine started: an arena launched under a
    # pause marker puts nothing on the GPU until the marker is gone.
    _PAUSE.hold()
    # The card this run plays on (after the hold: binding or probing it opens a CUDA context): made current (no stray context on cuda:0 from a
    # seat meant for cuda:1) and identified, so a seat-balanced pool can tell
    # legs played on two cards of one model from legs that are not comparable.
    bind_current_device(device)
    # Re-read off the card the weights are OBSERVED on once the models are loaded (matched_sims);
    # matched_time plays in UCI subprocesses, which keep the requested device's identity.
    played_on = device_identity(device)
    played_on_sha256 = identity_digest(played_on)   # on every game row: a resume across cards shows per game
    from chess_anti_engine.mcts.gumbel_c import buffer_full_flushes
    buffer_full_before = buffer_full_flushes()
    # Per-seat transposition-table counters (record R2d, #1581): read around each
    # seat's search call, never reset. matched_time searches in UCI subprocesses,
    # whose counters this process cannot see, so it banks none.
    tt_tally = SeatTTStats.from_native() if mode == "matched_sims" else None
    eval_max_batch_realised: int | None = None  # read off the hoisted evaluators below
    if not openings_to_play:
        print(
            f"[arena] resume: all {len(openings)} pairs are already complete "
            f"in {log_path} — nothing left to play, scoring the log",
            flush=True,
        )
        pair_scores: list[float] = []
    elif sprt_monitor is not None and sprt_monitor.crossed():
        # The resumed pairs alone already decide it. Playing the remainder
        # would spend GPU hours to answer a question that is closed, and would
        # push the sample past the stopping time the error rates are defined
        # at — a sequential test that keeps going after it crosses is not the
        # test whose alpha was preregistered.
        print(
            f"[arena] SPRT: the boundary was ALREADY crossed by the "
            f"{len(loaded_pair_scores)} resumed pair(s) (LLR "
            f"{sprt_monitor.llr:+.4f} -> {sprt_monitor.verdict}); this "
            f"invocation plays ZERO games and scores the log",
            flush=True,
        )
        pair_scores = []
    elif mode == "matched_sims":
        from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

  # `require_complete` is left at its auto default, which is per-side, not
  # blanket: a side whose checkpoint embeds its own `arch` must load exactly
  # or raise here, so a partially fresh-initialised net cannot quietly produce
  # a lopsided Elo. A side WITHOUT embedded arch (older checkpoints, resolved
  # via params.json) still loads tolerantly -- the arch is a guess there, and
  # demanding exactness would break legitimate reads of the pre-`arch` era. So
  # this enforces audit method rule 7 in code for arch-bearing checkpoints and
  # leaves it a human habit for the rest; check for a `Tolerant load` line on
  # the console before believing a lopsided result off an old checkpoint.
        assert search_candidate is not None
        assert search_reference is not None
        print(f"[arena] SEARCH candidate: {search_candidate.describe()}", flush=True)
        print(f"[arena] SEARCH reference: {search_reference.describe()}", flush=True)
        # Flushed, and timed. data/ratchet/arena_2026-07-31_vs_boot512.log spent
        # its entire 880s window somewhere in here and the log could not say
        # whether loading had even started, because these two lines were
        # buffered behind the next flushed print. A load that takes minutes is a
        # real signal (GPU/disk contention) and has to be visible while it is
        # happening, not only if the process survives to the next flush.
        print(f"[arena] loading candidate: {candidate}", flush=True)
        _t_load = time.time()
        model_candidate = load_model_from_checkpoint(candidate, device=device)
        print(f"[arena] loading reference: {reference} "
              f"(candidate loaded in {time.time() - _t_load:.0f}s)", flush=True)
        _t_load = time.time()
        model_reference = load_model_from_checkpoint(reference, device=device)
        print(f"[arena] both checkpoints loaded "
              f"(reference in {time.time() - _t_load:.0f}s)", flush=True)
        if hybrid_seats:
            from chess_anti_engine.eval.hybrid_value import build_seat_model

            for role, seat in (("candidate", value_candidate), ("reference", value_reference)):
                if seat is None:
                    continue
                print(f"[arena] {role} value: {seat.describe()}", flush=True)
                plain = model_candidate if role == "candidate" else model_reference
                built = build_seat_model(plain, seat, device=device, load=load_model_from_checkpoint)
                if role == "candidate":
                    model_candidate = built
                else:
                    model_reference = built
                # Read back off the BUILT module (the consumer), not the CLI.
                print(
                    f"[arena] {role} HYBRID built: value_net="
                    f"{'own' if getattr(built, 'value_net', None) is None else 'loaded'} "
                    f"recal_T={getattr(built, 'recal_t', None)} "
                    f"recal_bias={[float(v) for v in getattr(built, 'recal_bias').tolist()]}",
                    flush=True,
                )
        # The card the weights are ON (review of #1590): refused unless it is the requested device
        # (collect's check_model_device), and the identity the result row and every game row carry
        # is read off that observed card -- a seat that asked for cuda:1 but loaded on cuda:0 must
        # not be certified as cuda:1.
        observed = {_observed_device(device, m) for m in (model_candidate, model_reference)}
        if len(observed) != 1:
            raise SystemExit(f"[arena] the two seats loaded on different devices {sorted(observed)}")
        played_on = device_identity(observed.pop())
        played_on_sha256 = identity_digest(played_on)
  # RE-DERIVE the uncapped leaf size now that the checkpoints exist. The launch
  # check had to run before this point so a refusal beats a multi-minute
  # compile, and there it could only assume relations OFF -- a FLOOR. A model
  # with `use_dynamic_relations` (default
  # off) forces `_use_pipeline` False at every board count, so the
  # single-buffer path runs at the real n and asks for 8192 rows at mcg 128 /
  # topk 32 where the floor said 4096. Without this, a cap in [4096, 8192) is
  # bound IN FACT while nothing warns and every recorded field says
  # bound=False -- a value accepted and then silently misreported, which is the
  # defect class this whole branch is about.
  #
  # Still BEFORE torch.compile, so a late warning can still change an
  # operator's mind rather than only explaining the number afterwards.
        if _no_hoist is None:
            _pre_load_leaf_rows = uncapped_leaf_rows
            uncapped_leaf_rows = arena_uncapped_leaf_rows(
                # The same pool the launch check used: only `relations` is new
                # here, so a difference between the two figures can only ever
                # be the flag this re-derivation exists to read.
                max_concurrent_games=pool_size,
                sides=(search_candidate, search_reference),
                relations=(
                    bool(getattr(model_candidate, "use_dynamic_relations", False)),
                    bool(getattr(model_reference, "use_dynamic_relations", False)),
                ),
            )
            _was_bound, leaf_cap_bound = (
                leaf_cap_bound, eval_max_batch < uncapped_leaf_rows,
            )
  # `this_hoist` is read by `_on_game` (defined above, called during play), so
  # reassigning it here is what puts the corrected tag on every game ROW too --
  # the same by-reference closure the neighbouring `this_compile` relies on.
            this_hoist = hoist_tag(
                eval_max_batch, mode=mode, no_hoist=_no_hoist,
                uncapped_leaf_rows=uncapped_leaf_rows,
            )
            if uncapped_leaf_rows != _pre_load_leaf_rows:
                print(
                    f"[arena] uncapped leaf-buffer size re-derived after load: "
                    f"{_pre_load_leaf_rows} -> {uncapped_leaf_rows} "
                    f"(dynamic relations on a side disable the eval pipeline)",
                    flush=True,
                )
            if leaf_cap_bound and not _was_bound:
                _warn_leaf_cap_binds(eval_max_batch, uncapped_leaf_rows, late=True)
  # Search reads exactly two heads -- `policy_own` (the prior) and `wdl` --
  # while `ChessNet.forward` otherwise computes ten. Its `_inference_only`
  # branch returns those two from the SAME expressions the full branch uses
  # (`policy_own(_policy_tokens(t), ft_bias=...)`, and `value_wdl(t)`, which is
  # what the coupled branch's `head_from_hidden(hidden(t))` evaluates to), so
  # this drops work without moving a number the search reads. Set BEFORE
  # torch.compile -- the same point worker.py and SlotBroker set it -- because
  # after compile it is a guard change on an already-traced graph.
  #
  # ⚑ NOT under --volatility-* (refused at the CLI since the Python search was
  # removed, 2026-12-16; run_arena still takes the argument). That search read
  # the `volatility` head through `evaluate_encoded_with_volatility` (removed),
  # which substituted ZEROS when the key was absent rather than raising. Setting
  # `_inference_only` there would leave a volatility arena searching with vol=0
  # on every node and reporting it as a volatility result -- a value accepted
  # and then silently ignored, which is the defect class this change removes.
  # ⚑ ALSO gated on --eval-max-batch: 0 is documented as restoring the
  # pre-hoist arena, and a 2-head forward is not what a pre-hoist arena ran.
  # Under torch.compile the two-head branch is a DIFFERENT traced graph, so
  # "bit-identical in eager" does not carry to a compiled run -- which makes 0
  # a real escape hatch only if it turns this off as well.
        _full_heads = volatility_candidate is not None or not eval_max_batch
        if not _full_heads:
            for _m in (model_candidate, model_reference):
                if hasattr(_m, "_inference_only"):
                    setattr(_m, "_inference_only", True)
  # Read BACK off the models rather than echoing the intent: `hasattr` is the
  # gate above, so a model that never had the attribute must show as absent
  # here instead of being reported as configured.
        print(
            "[arena] inference-only heads: candidate={} reference={}{}".format(
                getattr(model_candidate, "_inference_only", "absent"),
                getattr(model_reference, "_inference_only", "absent"),
                (
                    " (forced full: --volatility-* needs the volatility head)"
                    if volatility_candidate is not None
                    else " (forced full: --eval-max-batch 0 restores the "
                         "pre-hoist 10-head forward)"
                    if not eval_max_batch
                    else " (policy_own + wdl only)"
                ),
            ),
            flush=True,
        )
        if compile_models:
            import torch
            # Plain inductor compile (NOT reduce-overhead/cudagraphs, which recompile
            # per batch shape and OOM'd us). Auto-dynamic batch: a couple of warmup
            # recompiles in chunk 1, then cached + reused across the shrinking batch
            # sizes and into chunk 2.
            model_candidate = torch.compile(model_candidate)
            model_reference = torch.compile(model_reference)
            print("[arena] torch.compile ON (inductor, auto-dynamic batch)", flush=True)
  # ONE evaluator per side for the whole run, built AFTER compile so it holds
  # the module the forwards actually go through. See `build_arena_evaluator`
  # for what the per-call evaluators cost. Three conditions, each PRINTED when
  # it turns the hoist off, because a knob that silently does nothing is the
  # defect this whole change is about:
  #  * CUDA only. The defect is the CUDA stream pool and the VRAM the allocator
  #    strands per stream; a CPU arena has neither, and would pay ~1.05 GB of
  #    host buffers at the default cap for nothing (262 MB per slot x 2 slots
  #    x 2 sides; page-locked on CUDA).
  #  * not under --volatility-*. That side searches on the PYTHON path, whose
  #    leaf batches are not sized against any evaluator cap, and hoisting only
  #    the side that stayed on the C path would put the two halves of the A/B
  #    on different transports.
  #  * --eval-max-batch 0, the same opt-out by hand, for reproducing a
  #    pre-hoist arena exactly.
        evaluator_candidate = None
        evaluator_reference = None
        if _no_hoist is None:
            from chess_anti_engine.inference_dispatcher import supports_inplace_api

            evaluator_candidate = build_arena_evaluator(
                model_candidate, device=device, max_batch=eval_max_batch,
                cuda_graphs=eval_cuda_graphs,
            )
            evaluator_reference = build_arena_evaluator(
                model_reference, device=device, max_batch=eval_max_batch,
                cuda_graphs=eval_cuda_graphs,
            )
            # The cap the SEARCH reads (gumbel_c: getattr(eval_impl,
            # "_max_batch", ...)), read back off the built objects rather than
            # trusted from the request; the bound is re-derived from it.
            eval_max_batch_realised = min(
                int(getattr(e, "_max_batch", eval_max_batch))
                for e in (evaluator_candidate, evaluator_reference)
            )
            if eval_max_batch_realised != eval_max_batch:
                print(f"[arena] evaluator realised max_batch {eval_max_batch_realised} != requested "
                      f"{eval_max_batch}", file=sys.stderr, flush=True)
            _was_bound = leaf_cap_bound
            leaf_cap_bound = eval_max_batch_realised < uncapped_leaf_rows
            if leaf_cap_bound and not _was_bound:
                _warn_leaf_cap_binds(eval_max_batch_realised, uncapped_leaf_rows, late=True)
            # Read off the objects: an evaluator without the attribute (any
            # non-DirectGPUEvaluator) is not replaying graphs, whatever was asked.
            graphs_candidate = bool(getattr(evaluator_candidate, "cuda_graphs", False))
            graphs_reference = bool(getattr(evaluator_reference, "cuda_graphs", False))
            _realized_eval_cuda_graphs = graphs_candidate and graphs_reference
            _graph_evaluators = (evaluator_candidate, evaluator_reference)
            print(
                "[arena] eval CUDA graphs (eager-forward replay): "
                f"candidate={graphs_candidate} reference={graphs_reference}",
                flush=True,
            )
  # Announced off the OBJECTS, through the very expressions mcts/gumbel_c.py
  # uses to read them (`getattr(eval_impl, "_max_batch", ...)`,
  # `supports_inplace_api`), so a hoist that produced an evaluator the search
  # would not actually use in-place cannot print as if it had. The two ids
  # differ iff the sides really got separate evaluators.
            print(
                "[arena] evaluator HOISTED (one per side, whole run): "
                f"{type(evaluator_candidate).__name__} "
                f"max_batch={getattr(evaluator_candidate, '_max_batch', 'absent')} "
                f"n_slots={getattr(evaluator_candidate, 'n_slots', 'absent')} "
                f"inplace={supports_inplace_api(evaluator_candidate)} "
                f"cand=0x{id(evaluator_candidate):x} ref=0x{id(evaluator_reference):x}",
                flush=True,
            )
        else:
            print(
                f"[arena] evaluator hoist OFF ({_no_hoist}): every search call "
                "builds its own LocalModelEvaluator, and on CUDA its own stream",
                flush=True,
            )
        print(
            f"[arena] matched_sims: candidate={sims_candidate} sims/move, "
            f"reference={sims_reference} sims/move, temp={temperature}, "
            f"noise={gumbel_add_noise}"
        )
        # One caller-owned handle feeds BOTH root/leaf search and full-board
        # adjudication. A bad component or a missing eligible material must
        # abort this match, never switch tablebase support off mid-run.
        syzygy_tb = None
        if syzygy_path is not None:
            from chess_anti_engine.tablebase import SyzygyProbe, open_strict_match_tablebase
            syzygy_tb = open_strict_match_tablebase(syzygy_path, max_pieces=tb_max_pieces)
            try:
                tb_probe = SyzygyProbe(
                    syzygy_path, max_pieces=tb_max_pieces,
                    rule50_aware=True, tablebase=syzygy_tb,
                    draw_rule=draw_rule,  # the search's leaf check follows the game's rule (#1604)
                )
            except BaseException:
                syzygy_tb.close()
                raise
            print(
                f"[arena] Syzygy {SYZYGY_MATCH_PROTOCOL} ON "
                f"(<={tb_max_pieces}-man, {syzygy_path})",
                flush=True,
            )
        pair_scores = []
        try:
            if rolling:
                # Rolling pool: fixed active-game count => fixed batch shape => compile
                # reuses one graph (no per-shape thrash), and the GPU never drains until
                # the very end (no per-chunk tail).
                #
                # ⚑ The POOL, not --max-concurrent-games. `_refill` tops the
                # board list up to its `pool_size` argument only WHILE THE
                # QUEUE LASTS, so what the loop can actually keep active is
                # bounded by the pairs still to play. Announcing the ceiling is
                # the same falsehood the leaf-row bound used to be built on:
                # "keep 128 games active" over a 2-game arena.
                #
                # ⚑ THREE different quantities are called some form of "pool"
                # in this neighbourhood and they are not interchangeable:
                #   * `rolling_pool` here — bounded by the REMAINDER this
                #     invocation plays, which is what this banner describes;
                #   * the `pool_size` local from the cap checks — bounded by
                #     the whole loaded SCHEDULE, because it scopes the recorded
                #     leaf-cap fields and those describe the MATCH, resumed
                #     pairs included. The two coincide except on a resume;
                #   * the callee's `pool_size=` parameter below, left as the
                #     raw ceiling on purpose — the loop's own refill is already
                #     capped by the queue length, so lowering it would change
                #     nothing except when the drain-time cache free fires.
                rolling_pool = arena_pool_size(
                    max_concurrent_games=max_concurrent_games,
                    n_pairs=len(openings_to_play),
                )
                print(
                    f"[arena] ROLLING pool: keep {rolling_pool} games active, "
                    f"start a fresh one as each finishes",
                    flush=True,
                )
                pair_scores = play_paired_games_matched_sims_rolling(
                    model_candidate, model_reference, openings_to_play,
                    device=device, rng=rng,
                    sims_candidate=sims_candidate, sims_reference=sims_reference,
                    max_plies=max_plies, temperature=temperature,
                    gumbel_add_noise=gumbel_add_noise,
                    volatility_candidate=volatility_candidate,
                    syzygy_tablebase=syzygy_tb, tb_max_pieces=tb_max_pieces,
                    tb_probe=tb_probe,
                    pool_size=int(max_concurrent_games),
                    search_candidate=search_candidate, search_reference=search_reference,
                    report_every=int(report_every),
                    deadline=deadline,
                    pgn_sink=pgn_sink,
                    pair_ids=remaining_ids,
                    prior_pair_scores=loaded_pair_scores,
                    sprt=sprt_monitor,
                    sprt_lookahead_pairs=sprt_lookahead_pairs,
                    evaluator_candidate=evaluator_candidate,
                    evaluator_reference=evaluator_reference,
                    free_cached_vram=bool(eval_max_batch),
                    on_max_plies=on_max_plies,
                    unresolved_sink=unresolved_sink,
                    tt_tally=tt_tally,
                    draw_rule=draw_rule,
                )
            else:
                # Chunked: plays each chunk of `max_concurrent_games` to completion
                # (drains per chunk). Numerically identical (pair scores concatenate).
                chunk_pairs = max(1, int(max_concurrent_games) // 2)
                n_chunks = (len(openings_to_play) + chunk_pairs - 1) // chunk_pairs
                # The chunked SPRT look lives HERE rather than inside
                # `play_paired_games_matched_sims`: that function scores a chunk
                # only once every game in it is over, so stopping inside it would
                # mean imputing the unfinished games as draws. A chunk boundary
                # is a set of complete pairs; see SPRT_GRANULARITY_CHUNK.
                announce_sprt_armed(sprt_monitor, where="chunked")
                for ci in range(0, len(openings_to_play), chunk_pairs):
                    # Chunk granularity: a chunk plays to completion, so this stops
                    # BEFORE starting one that would run past the budget rather
                    # than mid-chunk. Rolling (the default, and what the ratchet
                    # runs) stops per ply.
                    if deadline is not None and _arena_clock() >= deadline:
                        print(
                            f"[arena] max-seconds reached: stopping before chunk "
                            f"{ci // chunk_pairs + 1}/{n_chunks} with "
                            f"{len(pair_scores)} pairs complete",
                            flush=True,
                        )
                        break
                    sub = openings_to_play[ci:ci + chunk_pairs]
                    print(
                        f"[arena] matched_sims chunk {ci // chunk_pairs + 1}/{n_chunks}: "
                        f"{len(sub)} pairs ({2 * len(sub)} games)",
                        flush=True,
                    )
                    pair_scores.extend(play_paired_games_matched_sims(
                        model_candidate, model_reference, sub,
                        device=device, rng=rng,
                        sims_candidate=sims_candidate, sims_reference=sims_reference,
                        max_plies=max_plies, temperature=temperature,
                        gumbel_add_noise=gumbel_add_noise,
                        volatility_candidate=volatility_candidate,
                        syzygy_tablebase=syzygy_tb, tb_max_pieces=tb_max_pieces,
                        tb_probe=tb_probe,
                        search_candidate=search_candidate,
                        search_reference=search_reference,
                        pgn_sink=pgn_sink,
                        pair_ids=remaining_ids[ci:ci + chunk_pairs],
                        chunk=ci // chunk_pairs,
                        evaluator_candidate=evaluator_candidate,
                        evaluator_reference=evaluator_reference,
                        on_max_plies=on_max_plies,
                        unresolved_sink=unresolved_sink,
                        tt_tally=tt_tally,
                        draw_rule=draw_rule,
                    ))
                    # The chunk has drained; its widest batch shapes are gone for
                    # good until the next chunk rebuilds them. Skipped under
                    # --eval-max-batch 0, which restores the pre-hoist arena whole.
                    if eval_max_batch:
                        _free_cached_vram(device)
                  # ⚑ loaded + played, not played alone. On a resumed run the
                  # running line is the only Elo an operator sees until the end,
                  # and printing just this invocation's pairs reports a number
                  # for a fraction of the match under a header that does not say
                  # so. The final fold at the bottom already works this way.
                    _so_far = loaded_pair_scores + pair_scores
                    print(
                        f"[arena] RUNNING Elo after {2 * len(_so_far)} games:",
                        flush=True,
                    )
                    print_summary(summarize_pentanomial(pentanomial_counts(_so_far)))
                    if sprt_should_stop(sprt_monitor, pair_scores,
                                        pair_ids=remaining_ids[:len(pair_scores)], where="chunked"):
                        break
        except ActionDecodeError as exc:
            _abort_void(exc, completed_pairs=len(pair_scores))
        finally:
            if syzygy_tb is not None:
                syzygy_tb.close()
    elif mode == "matched_time":
        print(f"[arena] matched_time: {ms_per_move}ms/move per side")
        pair_scores = play_paired_games_matched_time(
            candidate, reference, openings_to_play,
            device=device, ms_per_move=ms_per_move, max_plies=max_plies,
            uci_args=uci_args, deadline=deadline, pgn_sink=pgn_sink,
            pair_ids=remaining_ids, sprt=sprt_monitor, draw_rule=draw_rule,
        )
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    duration_s = _arena_clock() - t0  # paused time excluded (paused_seconds)
    # Fixed-N folds every completed pair. Sequential scoring uses only the
    # monitor's canonical prefix, even if more games completed speculatively.
    played_pair_scores = list(pair_scores)
    if sprt_monitor is not None and (mode != "matched_sims" or not rolling):
        sprt_monitor.not_started_games = 2 * (len(remaining_ids) - len(played_pair_scores))
    pair_scores = (loaded_pair_scores + played_pair_scores if sprt_monitor is None
                   else sprt_monitor.pair_scores)
    # What this invocation's compile setting ACTUALLY contributed. Gated on
    # pairs scored, not on pairs scheduled: a --max-seconds deadline that lands
    # before the first pair finishes adds no games, so flagging a mix there
    # would report a splice that never happened.
    if played_pair_scores:
        scored_compile_tags.add(this_compile)
        scored_hoist_tags.add(this_hoist)
    # Which pair ids the log must hold complete — knowable only when every
    # scheduled pair finished, since the play loops return scores, not ids.
    expected_pair_ids = (
        sorted(done_pair_ids | set(remaining_ids))
        if len(played_pair_scores) == len(remaining_ids) else None
    )
    if sprt_monitor is not None:
        expected_pair_ids = list(range(sprt_monitor.pairs))
    # Did what we PERSISTED match what we SCORED? Answered off the DISK, after
    # the writer is closed: a game log that disagrees with the summary is not a
    # cosmetic bug — every future resume is built on it, and it would look
    # perfectly healthy right up to the wrong Elo.
    game_log.close()
    game_log_agrees, disagreement = verify_game_log_on_disk(
        log_path, settings=log_settings, openings=openings,
        expected_pair_scores=pair_scores,
        expected_pair_ids=expected_pair_ids,
        expected_all_pairs=None if sprt_monitor is None else sprt_monitor.complete_pairs,
    )
    if not game_log_agrees:
        if durable:
            raise SystemExit(
                f"durable arena log failed on-disk pair readback: {disagreement}"
            )
        print(
            f"[arena] WARNING: {log_path} does not hold what this run scored: "
            f"{disagreement}. The summary below uses the play loop; do NOT "
            f"--resume that log until this is understood.",
            file=sys.stderr, flush=True,
        )
    if pgn_writer is not None:
        # Every game was already flushed as it finished, so a crash before this
        # point still leaves a complete, parseable PGN of the games that ended —
        # closing here just releases the handle on the normal path.
        n_written = pgn_writer.games_written
        pgn_writer.close()
        print(f"[arena] wrote {n_written} games to {pgn_out}", flush=True)
    if receipts is not None:
        sealed = load_arena_resume(log_path, settings=log_settings, openings=openings)
        receipts.recover_and_verify(sealed.complete_pair_ids)
        if len(sealed.complete_pair_ids) != len(pair_scores):
            raise SystemExit("durable pair receipts do not cover the scored union")
        receipts.close()

    # Against the openings ACTUALLY loaded, not the requested `n_pairs`:
    # load_fen_openings uses every row of a short FEN file rather than padding
    # to games//2, so comparing with n_pairs stamped truncated=True on every
    # complete --openings-fen run with a small seed list.
    truncated = bool(len(pair_scores) < len(openings))
    if not pair_scores:
        # Nothing finished. Say so on stdout and exit non-zero instead of
        # letting summarize_pentanomial raise "no pairs" from deep in the
        # stack: the caller (daily_gate_ratchet.sh) distinguishes "ran and
        # found nothing" from "crashed" only by what reaches the log.
        print(
            f"[arena] NO COMPLETE PAIRS in {duration_s:.0f}s — nothing to score. "
            f"Raise --max-seconds, lower --games/--sims, or check GPU contention.",
            flush=True,
        )
        raise SystemExit(3)
    if truncated:
        print(
            f"[arena] TRUNCATED: {len(pair_scores)}/{len(openings)} opening pairs "
            f"completed in {duration_s:.0f}s — "
            + (
                "the SPRT boundary was crossed, so this is a COMPLETED "
                "sequential test, not a short run; `--resume` would replay "
                "nothing and stop again on the same verdict"
                if sprt_monitor is not None and sprt_monitor.crossed()
                else "`--resume` with the same settings plays only the remainder"
            )
            + f" ({log_path})",
            flush=True,
        )
    summary = summarize_pentanomial(pentanomial_counts(pair_scores))
    print_summary(summary)
    sprt_record: dict[str, Any] | None = None
    if sprt_monitor is not None:
        # Settle the verdict against the pre-committed rule. `finalize` only
        # writes when no boundary was crossed, so an uncrossed run lands on
        # INCONCLUSIVE and is REPORTED as such — never quietly re-read as a
        # fixed-N result, which is the optional-stopping fallacy running in
        # reverse.
        sprt_monitor.finalize(
            stop_reason=(
                "max_seconds"
                if deadline is not None and _arena_clock() >= deadline
                else "cap" if len(pair_scores) >= len(openings)
                else "incomplete"
            ),
        )
        sprt_record = sprt_monitor.as_record()
        print(f"[arena] {sprt_monitor.verdict_line()}", flush=True)

    record = build_result_record(
        summary,
        mode=mode,
        candidate=candidate,
        reference=reference,
        # Keep openings_path a real filesystem path; record the source kind in
        # its own field so downstream readers can tell FEN-list runs from book
        # runs without the path string changing shape. opening_plies is a book
        # concept, so it is null on the FEN path (it is never applied there).
        openings_path=openings_source,
        openings_kind=openings_kind,
        opening_plies=None if openings_fen is not None else opening_plies,
        sims_candidate=sims_candidate if mode == "matched_sims" else None,
        sims_reference=sims_reference if mode == "matched_sims" else None,
        ms_per_move=ms_per_move if mode == "matched_time" else None,
        temperature=temperature,
        gumbel_add_noise=gumbel_add_noise,
        max_plies=max_plies,
        seed=seed,
        device=device,
        duration_s=duration_s,
        label=label,
        volatility_candidate=volatility_candidate,
        search_candidate=search_candidate,
        search_reference=search_reference,
        games_requested=games,
        max_seconds=None if max_seconds is None else float(max_seconds),
        truncated=truncated,
        game_log=str(log_path),
        game_log_fingerprint=fingerprint,
        game_log_agrees=game_log_agrees,
        resumed_pairs=len(loaded_pair_scores),
        resumed_orphan_pairs=len(orphan_pair_ids),
        compile_setting=this_compile,
        compile_values=sorted(scored_compile_tags),
        hoist_setting=this_hoist,
        hoist_values=sorted(scored_hoist_tags),
        eval_max_batch=int(eval_max_batch),
        eval_cuda_graphs=_realized_eval_cuda_graphs,
        eval_cuda_graph_stats=(
            {"candidate": getattr(_graph_evaluators[0], "cuda_graph_stats", None),
             "reference": getattr(_graph_evaluators[1], "cuda_graph_stats", None)}
            if _realized_eval_cuda_graphs and _graph_evaluators is not None else None
        ),
        eval_leaf_cap_uncapped=(uncapped_leaf_rows or None),
        eval_leaf_cap_bound=leaf_cap_bound,
        # Banked UNCONDITIONALLY, unlike the leaf-cap fields above: those are
        # meaningless off the hoisted path and go null there, but the pool is a
        # property of the schedule and is just as true for a matched_time or
        # CPU row. Making it conditional would mean a null that says "not
        # applicable" on some rows and "written before the field" on others.
        max_concurrent_games=int(max_concurrent_games),
        arena_pool=int(pool_size),
        sprt=sprt_record,
    )
    # The policy actually APPLIED: without --syzygy the arena is not strict and
    # a capped game is always scored a draw, whatever the (default) flag says.
    # Read at the start of the run (above). `device` alone cannot say whether two
    # rows ran on comparable cards; arena_seat_balanced_pool compares this.
    record["device_identity"] = played_on
    record["on_max_plies"] = on_max_plies if syzygy_path is not None else "draw_non_strict"
    record["draw_rule"] = draw_rule  # every result row; a row without it predates #1604 = claimable
    record["max_plies_unresolved"], record["max_plies_unkeyable_rows"] = count_max_plies_games(log_path)
    record["max_plies_aborts_banked"] = count_banked_aborts(unresolved_path)
    if syzygy_path is not None:
        record["syzygy_protocol"] = SYZYGY_MATCH_PROTOCOL
        # Null under claimable (the probe never applies it); absent on a row
        # written before the field.
        record["syzygy_leaf_dtz_draw"] = SYZYGY_LEAF_DTZ_DRAW if draw_rule != LEGACY_DRAW_RULE else None
        record["syzygy_path"] = syzygy_path
        record["syzygy_max_pieces"] = tb_max_pieces
        record["syzygy_this_invocation"] = (
            None if tb_probe is None else {
                "wdl_tables_open": tb_probe.n_wdl,
                "dtz_tables_open": tb_probe.n_dtz,
                "search_probes": tb_probe.probes,
                "search_hits": tb_probe.hits,
                "pairs_completed": len(played_pair_scores),
            }
        )
    if sprt_lookahead_pairs is not None:
        record["sprt_lookahead_pairs"] = sprt_lookahead_pairs
    # The OBSERVATION behind eval_leaf_cap_bound (a configuration-derived
    # prediction): buffer-full flushes the C searches of this invocation
    # actually took, read off gumbel_c's process counter. Kept as a recorded
    # count, not a refusal: since ABI 11 a binding cap re-batches the search
    # (every leaf evaluated) instead of fabricating leaf values, so the games
    # are valid searches at a different batching -- the same class of change
    # as a smaller target_batch, which the arena also only records. Readers
    # comparing arenas compare this field.
    record.update(_pause_record())
    record["buffer_full_flushes"] = int(buffer_full_flushes() - buffer_full_before)
    # Per seat (candidate / reference): search calls, searched moves (boards passed
    # to pick_moves_for_boards) and the summed tt_stats() deltas of THIS process's
    # play. A resumed process banks only its own share. The field is null under
    # matched_time; a seat's counters are null on the Python search (--volatility-*).
    record["tt_stats_per_seat"] = None if tt_tally is None else tt_tally.as_record()
    # Per seat, this process only: searched moves, wall seconds in its searches,
    # evaluator calls and live rows. Equal node settings are not equal rows or time.
    record["search_cost_per_seat"] = None if tt_tally is None else tt_tally.cost_record()
    record["eval_max_batch_realised"] = eval_max_batch_realised
    # Which BYTES were played (paths alone cannot say): sha256 computed once at
    # the start of this invocation; a resume refuses a log whose header records
    # other sha256s. "absent" = resumed a log written before this was recorded.
    record["candidate_sha256"] = provenance["candidate"]["sha256"]
    record["reference_sha256"] = provenance["reference"]["sha256"]
    record["openings_sha256"] = provenance["openings_sha256"]
    record["candidate_files"] = provenance["candidate"]["files"]
    record["reference_files"] = provenance["reference"]["files"]
    # Present only for a hybrid seat: the value-from checkpoint's sha256 and [T, b].
    for role in ("candidate", "reference"):
        if "value" in provenance[role]:
            record[f"{role}_value"] = provenance[role]["value"]
    record["game_log_provenance"] = (
        "this_run" if resumed is None else resumed.log_provenance
    )
    if record["buffer_full_flushes"] > 0:
        print(f"[arena] ⚑ buffer_full_flushes={record['buffer_full_flushes']}: the evaluator cap re-batched "
              "this arena's searches (see the --eval-max-batch warning).", file=sys.stderr, flush=True)
    if receipts is not None:
        record["durable_source_seal_sha256"] = durable_source_seal_sha256
        record["pair_receipts_dir"] = str(receipts.directory)
        record["complete_pair_receipts"] = len(pair_scores)
    if out_path is not None:
        if resumed is not None and not played_pair_scores:
            # A no-op resume recomputes and prints the same summary the
            # finished run already appended. Appending it again would put TWO
            # rows for one arena in a shared aggregate that other tools
            # average over — and the ratchet passes --resume unconditionally,
            # so re-running a completed series does exactly this. Gated on
            # pairs PLAYED, not on openings scheduled: an SPRT log whose
            # resumed pairs already crossed the boundary plays zero games
            # while openings_to_play still holds the unplayed remainder, and
            # that resume must not append a second row either.
            print(
                f"[arena] resume played ZERO new pairs "
                f"({len(loaded_pair_scores)} already in {log_path}), so "
                f"nothing is appended to {out_path} — a second row for one "
                f"arena would double-count it in a shared aggregate. This "
                f"process did NOT read {out_path}: confirm it holds the "
                f"earlier run's row (a crash between the last game and that "
                f"append would have left none).",
                flush=True,
            )
        else:
            append_result(record, out_path)
            print(f"[arena] result appended to {out_path}")
    return record


def add_common_args(p: argparse.ArgumentParser) -> None:
    """Arena knobs shared with scripts/elo_vs_sims.py."""
    # ⚑ In the SHARED set, unlike --sprt (declared in main(), for the reason
    # stated there): scripts/elo_vs_sims.py FORWARDS this one into every
    # run_arena call it makes, so the flag it advertises takes effect. Without
    # it a sims ladder was pinned to the default cap — no way to pick a smaller
    # one on a constrained card, and no way to use the documented 0 escape
    # hatch to reproduce a pre-hoist rung.
    #
    # ⚑ THE RULE FOR THIS FUNCTION IS "FORWARDED OR REFUSED", NEVER SILENTLY
    # DROPPED — and it is a rule about BOTH callers, not just this file. A knob
    # that only one of them can honour either stays out of the shared set
    # (--sprt) or is rejected by the script that cannot honour it: `--games` is
    # declared below and elo_vs_sims sizes its rungs from --games-per-rung, so
    # it refuses an explicit --games rather than accept a number it will not
    # read. Before adding anything here, check what the OTHER script does with
    # it.
    p.add_argument("--eval-max-batch", type=int, default=DEFAULT_EVAL_MAX_BATCH,
                   help="matched_sims: forward-batch cap for the ONE long-lived "
                        f"evaluator built per side (default: {DEFAULT_EVAL_MAX_BATCH}, "
                        "which is what production selfplay runs, and at the "
                        "default --max-concurrent-games is at or above every "
                        "batch the search asks for). ⚑ BELOW that it is a "
                        "SEARCH-SHAPE knob, not a memory knob: gumbel_c mins its "
                        "leaf buffer against this, and a full buffer makes the C "
                        "tree flush and re-batch the search (counted as "
                        "buffer_full_flushes), so the moves can change. Values "
                        "below the arena's POOL SIZE (--max-concurrent-games "
                        "capped by the loaded opening pairs; elo_vs_sims runs "
                        "the 128 default) are refused — the root submit would "
                        "raise; values between that and the "
                        "uncapped leaf-buffer size run but print a loud warning "
                        "and are recorded in the result record and every game "
                        "row. 0 disables the hoist and restores the pre-hoist "
                        "arena exactly — per-call evaluators, 10-head forward, "
                        "no cache frees — for reproduction, not normal use.")
    # No default, on purpose. The silent default (`play`) is what made every
    # arena Elo in the ledger a measurement of a search selfplay never runs;
    # run_arena refuses matched_sims without it.
    p.add_argument("--search-shape", choices=SEARCH_SHAPES, default=None,
                   help="REQUIRED for matched_sims: which search to measure. "
                        "'training' = what production selfplay runs: linear root, "
                        "with c_scale/topk/vloss_weight/target_batch read from "
                        f"{production_config_path().name} at run time (deliberately not "
                        "quoted here — they change with the config; the realized "
                        "values are printed at startup and stored in the result "
                        "record). 'play' = the tuned UCI/match shape (c_scale "
                        "0.025, topk 32, log root, vloss_weight 3). Use 'training' "
                        "to judge anything about the training loop.")
    p.add_argument("--games", type=int, default=1000,
                   help="total games; must be even — games/2 opening pairs (default: 1000)")
    p.add_argument("--openings", type=Path, default=None,
                   help="PGN(.zip)/Polyglot opening book "
                   "(default: the 8-move UHO book from configs/pbt2_small.yaml)")
    p.add_argument("--opening-plies", type=int, default=16,
                   help="book plies to apply per opening (default: 16 = 8 moves)")
    p.add_argument("--max-plies", type=int, default=300,
                   help="ply cap (default: 300). Without --syzygy a game reaching it is "
                   "scored a draw; with --syzygy see --on-max-plies")
    p.add_argument("--draw-rule", choices=DRAW_RULES, default=DEFAULT_DRAW_RULE,
                   help="game-end draw rule (#1604): threefold (default; TCEC/cutechess) draws a position that "
                   "has occurred three times or reached clock 100; claimable (legacy, every arena before the "
                   "flag) draws as soon as the side to move could claim. Recorded in the result row, the game "
                   "log and (when not claimable) the fingerprint and PGN tags, so runs under different rules "
                   "never resume into or pool as each other")
    p.add_argument("--on-max-plies", choices=ON_MAX_PLIES_CHOICES, default=ON_MAX_PLIES_ABORT,
                   help="strict-Syzygy matched_sims: what a game that reaches --max-plies "
                   "neither over nor TB-resolved does. abort (default) banks the game to "
                   "<games-log>.unresolved.jsonl and refuses to score it; draw scores it 0.5 "
                   "(fingerprinted, PGN-tagged, counted as max_plies_unresolved)")
    p.add_argument("--temperature", type=float, default=0.1,
                   help="move-selection temperature for matched_sims (default: 0.1)")
    p.add_argument("--no-gumbel-noise", action="store_true",
                   help="disable root Gumbel noise in matched_sims (fully deterministic; "
                   "self-play pairs then carry zero information)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=DEFAULT_RESULTS_PATH,
                   help=f"JSONL results log (default: {DEFAULT_RESULTS_PATH})")
    p.add_argument("--resume", action="store_true",
                   help="continue the run recorded in this invocation's game "
                        "log: its COMPLETE pairs are kept and only the "
                        "remaining pairs are played, then everything is scored "
                        "as one pentanomial. A pair with only one coloring "
                        "played is discarded and replayed (pair-based "
                        "scoring). REFUSES if the log's recorded settings "
                        "(nets, seed, games, mode, sims, openings, search "
                        "shape, ...) differ from this invocation. Without this "
                        "flag an existing log for the same settings is an "
                        "error, so two runs can never be mixed by accident. "
                        "A resumed run is statistically valid under those "
                        "settings but is NOT bit-identical to an uninterrupted "
                        "one: the post-opening RNG stream restarts for the "
                        "remainder pairs, so the individual games differ even "
                        "though the population does not. The fingerprint also "
                        "stores checkpoint PATHS, not content hashes — "
                        "overwriting a weights file in place between segments "
                        "is undetectable here, so don't.")


def resolve_sides_from_args(args) -> tuple[SideSearch, SideSearch]:
    """The complete ``matched_sims`` search resolution, exactly as ``main()`` does it.

    Module-level rather than a block inside ``main()`` so the ORDER below is
    drivable by a test: shape -> per-side overrides -> refuse the flags the run
    would discard -> print. A guard whose invocation only ``main()`` performs is
    a guard nothing can prove runs, which is the defect this whole change is
    about; ``main()`` needs two checkpoints, so nothing was ever going to drive
    it there.

    Resolves BEFORE any model load, so a bad shape or an unrunnable knob costs a
    second rather than a four-minute compile.
    """
    if args.search_shape is None:
        raise SystemExit(
            "--search-shape is required for matched_sims "
            f"({'|'.join(SEARCH_SHAPES)}); see the flag help. Use 'training' "
            "for anything judging the training loop."
        )
    base = resolve_search_shape(args.search_shape)
    side_candidate = apply_search_overrides(
        base, spec=args.cand_gumbel,
        vloss_weight=args.cand_vloss_weight,
        target_batch=args.cand_target_batch,
        interior_puct=args.cand_interior_puct,
    )
    side_reference = apply_search_overrides(
        base, spec=args.ref_gumbel,
        vloss_weight=args.ref_vloss_weight,
        target_batch=args.ref_target_batch,
        interior_puct=args.ref_interior_puct,
    )
    refuse_flags_the_arena_would_discard(base, args)
  # AFTER the overrides, and after the shape is final: the sides are what will
  # actually be searched with. `describe()` therefore reports the realized
  # values including every CLI override, which is what makes the printed record
  # downstream of every override application site.
    for label, side in (("candidate", side_candidate), ("reference", side_reference)):
        print(f"[shape] {label}: {side.describe()}", flush=True)
    _warn_noise_schedule_deviation(base, add_noise=not args.no_gumbel_noise)
    return side_candidate, side_reference


def refuse_flags_the_arena_would_discard(base: SideSearch, args) -> None:
    """Refuse flags this run would accept, print, bank -- and then not use.

    Both cases below are the PR's own defect one level out: the value is not
    out of band, it is perfectly legal, and the arena simply never applies it.

    1. ``--volatility-*`` (any shape): volatility-aware search was removed
       with the Python search route, so ``_volatility_kwargs_from_args``
       refuses any non-zero value rather than banking a search that never ran.
    2. A non-finite ``--temperature``. ``sample_action_with_temperature`` gates
       on ``temperature > 0``, which is False for ``nan``, so the arena plays
       pure argmax while the JSONL records ``temperature: nan``.
    """
    del base
    _volatility_kwargs_from_args(args)
    temperature = float(args.temperature)
    if not math.isfinite(temperature):
        raise SystemExit(
            f"--temperature {temperature!r}: sample_action_with_temperature "
            "gates on `temperature > 0`, which is False for a non-finite value, "
            "so the arena would play pure argmax and record your value as the "
            "temperature it played at."
        )


def _volatility_kwargs_from_args(args) -> dict[str, float] | None:
    """None when every ``--volatility-*`` flag is off; otherwise SystemExit.

    Volatility-aware search existed only in the pure-Python Gumbel search,
    which was removed with the Python search route on 2026-12-16 (restore
    commit 1eb529ca, docs/archive/python_reference_route.md). The flags stay
    so an old command line gets this refusal rather than an argparse error;
    a non-zero value is refused, never dropped. ``volatility_anchor`` alone
    switches nothing on (the predicate ``volatility_search_enabled`` asks), so
    it is accepted and unread, as before.
    """
    if float(args.volatility_q_scale) == 0.0 and float(args.volatility_fpu) == 0.0:
        return None
    raise SystemExit(
        f"--volatility-q-scale {args.volatility_q_scale!r} / --volatility-fpu "
        f"{args.volatility_fpu!r}: volatility-aware search (volatility_q_scale, "
        "volatility_fpu) was removed with the pure-Python Gumbel search route "
        "(restore commit 1eb529ca, docs/archive/python_reference_route.md); "
        "the compiled search has no code for it. Drop the flags."
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--candidate", required=True, help="candidate checkpoint (trainer.pt or dir)")
    p.add_argument("--reference", required=True, help="reference checkpoint (trainer.pt or dir)")
    p.add_argument("--pgn-out", type=Path, default=None,
                   help="ALSO append every finished game to this PGN, for a "
                        "pooled multi-player rating fit (Ordo/BayesElo). Default "
                        "OFF; when unset nothing about the run changes. Games are "
                        "flushed as they finish, so a killed run still leaves a "
                        "valid PGN. Tags carry the engine names, ConfigHash, "
                        "GitSha, BOTH sides' realized search shape and the "
                        "effective EvaluatorHoist state, plus "
                        "PairId/PairHalf so a pair-level block bootstrap can "
                        "recover the pairing Ordo itself ignores.")
    p.add_argument("--pgn-candidate-name", default=None,
                   help="stable engine identity for the candidate in --pgn-out "
                        "(default: last two checkpoint path components, "
                        "sanitized). Set it explicitly when pooling across runs "
                        "— two arms that share a name become ONE player.")
    p.add_argument("--pgn-reference-name", default=None,
                   help="stable engine identity for the reference in --pgn-out")
    for seat in ("candidate", "reference"):
        p.add_argument(f"--{seat}-value-from", default=None, metavar="CKPT",
                       help=f"the {seat} plays its own checkpoint's POLICY with the WDL of CKPT: both "
                            "nets run a full forward on every batch (about 2x the evaluation cost; the "
                            "checkpoints have separate trunks, so one forward cannot serve both). "
                            "CKPT's sha256 goes into the provenance, the result row and the PGN tags")
        p.add_argument(f"--{seat}-value-recal", default=None, metavar="T,b",
                       help=f"the {seat}'s WDL logits (W,D,L, side-to-move) become logits/T + [0,b,0] "
                            "at every forward, root and leaves (applied to --"
                            f"{seat}-value-from's net when both are given). Fit T and b with "
                            "scripts/fit_value_recal.py on rows disjoint from the match openings")
    p.add_argument("--mode", choices=["matched_sims", "matched_time"],
                   default="matched_sims")
    p.add_argument("--sims", type=int, default=64,
                   help="MCTS sims/move for both sides in matched_sims (default: 64)")
    p.add_argument("--sims-candidate", type=int, default=None,
                   help="override candidate sims/move (defaults to --sims)")
    p.add_argument("--sims-reference", type=int, default=None,
                   help="override reference sims/move (defaults to --sims)")
    p.add_argument("--max-concurrent-games", type=int, default=128,
                   help="matched_sims: cap simultaneous games per batch to bound "
                        "GPU memory; total --games still played in chunks "
                        "(default: 128). Lower if you OOM on a small card.")
    p.add_argument("--report-every", type=int, default=64,
                   help="rolling mode: print a RUNNING Elo block every N finished "
                        "games (default: 64). Lower it when the run is under a "
                        "wall-clock cap — a capped run that never reaches the "
                        "first report yields NO reading at all and the GPU time "
                        "is simply lost. 2026-07-26: a 32-sim rung was stopped at "
                        "18 min having printed nothing, because the first block "
                        "only lands at 64 games.")
    p.add_argument("--pause-marker", action="append", default=[], metavar="PATH",
                   help="cooperative pause: while PATH exists the arena plays no ply (matched_time: no "
                        "new game) and holds every in-flight game; it continues when PATH is removed. "
                        "Paused time is excluded from --max-seconds and per-game durations and recorded "
                        "as paused_seconds. Repeatable")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="stop after this many wall-clock seconds and score the "
                        "COMPLETE PAIRS finished so far, printing the summary and "
                        "writing the JSONL record normally. Use this instead of "
                        "relying on an external `timeout`: a SIGKILLed arena "
                        "returns NOTHING (the ratchet lost every reading it "
                        "computed on 2026-07-30/31 that way). The budget covers "
                        "opening sampling and checkpoint loading too.")
    p.add_argument("--syzygy", default=None,
                   help="matched_sims: colon-separated Syzygy dir(s) for strict "
                        "root/leaf search and rule-aware game adjudication; "
                        "requires complete WDL+DTZ coverage and --pgn-out. "
                        "Unresolved max-ply games invalidate the match.")
    p.add_argument("--syzygy-max-pieces", type=int, default=6,
                   help="strict root/leaf search and adjudication through this "
                        "many men (default: 6)")
    p.add_argument("--compile", choices=["auto", "on", "off"], default="auto",
                   help="matched_sims torch.compile policy (default: auto). "
                        "on=always compile (and no CUDA graphs); off=eager; "
                        "auto=eager wherever the eager-forward CUDA graphs can run "
                        "(CUDA, --eval-max-batch > 0, no --volatility-*: they are "
                        "faster than compile), else compile only when "
                        f"games*sims >= {AUTO_COMPILE_WORK_THRESHOLD} (else the "
                        "~2-4 min compile cost isn't worth it for a quick run). "
                        "Off and auto replay CUDA graphs wherever they can run.")
    p.add_argument("--no-compile", action="store_true",
                   help="matched_sims: back-compat alias for --compile off "
                        "(disables torch.compile regardless of --compile).")
    p.add_argument("--compile-cache-dir", type=Path, default=None,
                   help="matched_sims: torch.compile/triton cache root (default: "
                        f"${RESEARCH_COMPILE_CACHE_ENV}, else "
                        f"{RESEARCH_COMPILE_CACHE_DEFAULT} -- outside every "
                        "checkout; it no longer reuses the training workers' "
                        "cache, which lives in the live tree).")
    p.add_argument("--no-rolling", action="store_true",
                   help="matched_sims: disable the rolling pool and use fixed chunks "
                        "instead. Rolling (on by default) keeps a fixed pool of "
                        "--max-concurrent-games active, starting a fresh game as each "
                        "finishes => fixed batch shape so compile reuses one graph + "
                        "no per-chunk drain tail.")
    p.add_argument("--ms-per-move", type=int, default=100,
                   help="per-move wall clock for matched_time (default: 100)")
    p.add_argument("--uci-args", default="",
                   help="extra args appended to both UCI engine commands in matched_time "
                   "(e.g. '--no-compile')")
    p.add_argument("--label", default=None, help="free-form tag stored in the JSONL record")
    p.add_argument("--games-out", type=Path, default=None,
                   help="per-game JSONL written AS EACH GAME FINISHES (and read "
                        "back by --resume). Default: "
                        f"{DEFAULT_GAME_LOG_DIR}/<label>.<settings-fingerprint>"
                        ".games.jsonl. It is NOT derived from --out, which is a "
                        "shared append-only aggregate every arena writes to; "
                        "the fingerprint in the name is what keeps two "
                        "different runs out of one file. Pass this to resume a "
                        "log whose label has changed.")
    p.add_argument("--durable-seal", type=Path, default=None,
                   help="opt-in fixed 576-pair arena: frozen source/model/profile manifest")
    p.add_argument("--durable-seal-sha256", default=None,
                   help="expected SHA256 of --durable-seal; both flags are required")
    p.add_argument("--pair-receipts-dir", type=Path, default=None,
                   help="atomic receipt directory for both committed colorings")
    p.add_argument("--openings-fen", type=Path, default=None,
                   help="plain FEN file (one per line, # comments) used as paired "
                        "openings instead of a PGN/Polyglot book — for blind-spot "
                        "seed-list play-outs; mutually exclusive with --openings")
    p.add_argument("--volatility-q-scale", type=float, default=0.0,
                   help="REMOVED with the Python search route: any non-zero "
                        "value is refused")
    p.add_argument("--volatility-fpu", type=float, default=0.0,
                   help="REMOVED with the Python search route: any non-zero "
                        "value is refused")
    p.add_argument("--volatility-anchor", type=float, default=None,
                   help="REMOVED with the Python search route (inert)")
    p.add_argument("--cand-gumbel", default=None,
                   help="candidate gumbel knob overrides as k=v,k=v "
                        "(c_scale,c_visit,c_visit_root,c_scale_root,topk,halving_div,"
                        "policy_temp). Match and checkpoint fields are reserved. "
                        "Use the SAME checkpoint for "
                        "--candidate/--reference + differing gumbel here = a pure "
                        "search-config Swiss (matched_sims). c_puct/fpu_reduction/"
                        "cpuct_factor/cpuct_base are REJECTED: they cannot affect a "
                        "Gumbel search (audit 2026-08-03 F2).")
    p.add_argument("--ref-gumbel", default=None,
                   help="reference gumbel knob overrides (same k=v,k=v format as --cand-gumbel)")
    p.add_argument("--cand-vloss-weight", type=int, default=None,
                   help="candidate virtual-loss weight override (C path). NOT a "
                        "GumbelConfig field, so --cand-gumbel cannot carry it; "
                        "defaults to the --search-shape value.")
    p.add_argument("--ref-vloss-weight", type=int, default=None,
                   help="reference virtual-loss weight override (see --cand-vloss-weight)")
    p.add_argument("--cand-target-batch", type=int, default=None,
                   help="candidate leaf-accumulation target override (C path); "
                        "defaults to the --search-shape value")
    p.add_argument("--ref-target-batch", type=int, default=None,
                   help="reference leaf-accumulation target override (see --cand-target-batch)")
    p.add_argument("--cand-interior-puct", default=None, metavar="C_PUCT,FPU",
                   help="candidate: PUCT descent below the root (GumbelConfig.full_tree off) at these "
                        "constants, e.g. 1.75,0.33; the root stays Gumbel. Default: the Gumbel interior")
    p.add_argument("--ref-interior-puct", default=None, metavar="C_PUCT,FPU",
                   help="reference: PUCT descent below the root (see --cand-interior-puct)")
    # ⚑ Declared HERE and not in add_common_args, which scripts/elo_vs_sims.py
    # also calls: that script builds its own run_arena calls and would not pass
    # the flag on, so sharing it would produce a --sprt that parses, prints and
    # then decides nothing. A knob offered on a path that ignores it is this
    # repo's signature defect; the fix is to not offer it there.
    p.add_argument("--sprt-lookahead-pairs", type=int, default=None, metavar="N",
                   help="rolling SPRT only: admit paired openings through the next "
                        "declared look plus N pairs (e.g. 64), bounded by --games. "
                        "Default disabled; may reduce occupancy and changes RNG consumption.")
    p.add_argument("--sprt", default=None, metavar="elo0=E,elo1=E,alpha=A,beta=B[,first_pairs=N,step_pairs=N]",
                   help="OPT-IN sequential test (pentanomial GSPRT, fishtest's "
                        "stop rule). Default OFF, and off changes nothing: no "
                        "stop check runs and the JSONL record is byte-identical "
                        "to today's. When given, ALL FOUR of elo0, elo1, alpha, "
                        "beta are REQUIRED (no defaults — an unstated hypothesis "
                        "is not a hypothesis), e.g. "
                        "--sprt 'elo0=0,elo1=5,alpha=0.05,beta=0.05'. The LLR is "
                        "evaluated only on canonical opening-pair prefixes, with "
                        "optional first_pairs/step_pairs (both default1). Each "
                        "declared look is checked in order; completed speculative "
                        "suffix pairs are banked separately. Resume requires the "
                        "same hypothesis and look schedule. --games is a HARD CAP: reaching it "
                        "without crossing is INCONCLUSIVE and is reported as "
                        "that, never as a fixed-N verdict. ⚑ The VERDICT is the "
                        "deliverable — a sequentially stopped Elo point estimate "
                        "is biased away from zero and its CI has no nominal "
                        "coverage; both are printed and banked as descriptive "
                        "only. This exists because ad-hoc peeking at a rolling "
                        "arena manufactured +112 Elo from a true null; a "
                        "preregistered boundary is the principled alternative to "
                        "'never look'.")
    add_common_args(p)
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle
    add_allow_busy_gpu_argument(p)
    args = p.parse_args()
    # GPU launch gate (docs/operations.md): refuse beside a running GPU job unless --allow-busy-gpu.
    require_gpu_idle("arena_standard", allow_reason=args.allow_busy_gpu, device=args.device)
    _PAUSE.configure(args.pause_marker)

    validated_durable_seal: ValidatedSourceSeal | None = None
    durable_args = (
        args.durable_seal, args.durable_seal_sha256, args.pair_receipts_dir,
    )
    if any(value is not None for value in durable_args):
        if not all(value is not None for value in durable_args):
            raise SystemExit("durable arena needs seal path, SHA256 and pair receipts directory")
        if (args.openings_fen is None or args.games_out is None
                or args.pgn_out is None or args.syzygy is None
                or not args.resume or args.sprt is not None
                or args.games != 1152 or args.syzygy_max_pieces != 6
                or args.max_seconds is None or not 0 < args.max_seconds <= 3200):
            raise SystemExit(
                "durable arena requires explicit FEN, JSONL and PGN paths, "
                "--resume, --games 1152, six-man Syzygy, no SPRT, "
                "and --max-seconds <= 3200"
            )
        excluded = {"--durable-seal", "--durable-seal-sha256"}
        frozen_argv: list[str] = []
        skip_next = False
        for arg in sys.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if arg in excluded:
                skip_next = True
            elif not any(arg.startswith(flag + "=") for flag in excluded):
                frozen_argv.append(arg)
        if skip_next:
            raise SystemExit("durable seal option lacks a value")
        try:
            validated_durable_seal = validate_source_seal(
                args.durable_seal, args.durable_seal_sha256,
                argv=frozen_argv, candidate=args.candidate,
                reference=args.reference, openings=args.openings_fen,
                config=production_config_path(), syzygy_path=args.syzygy,
            )
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise SystemExit(f"durable source seal rejected: {exc}") from exc

    sprt_spec: SprtSpec | None = None
    if args.sprt is not None:
        try:
            sprt_spec = SprtSpec.from_cli(args.sprt)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    if args.openings_fen is not None and args.openings is not None:
        raise SystemExit("--openings-fen and --openings are mutually exclusive")
    openings_path = (
        None if args.openings_fen is not None
        else (args.openings if args.openings is not None else default_openings_path())
    )
    # Detect an EXPLICIT --opening-plies (any value, incl. the default 16) via
    # argv, since comparing to the default can't tell "passed 16" from "unset".
    opening_plies_passed = any(
        a == "--opening-plies" or a.startswith("--opening-plies=") for a in sys.argv[1:]
    )
    if args.openings_fen is not None and opening_plies_passed:
        raise SystemExit(
            "--opening-plies has no effect with --openings-fen (FEN seeds are "
            "whole positions, not book truncations); drop it")

    # The FEN path caps the game count at 2*usable_rows, which main() must know
    # for the compile heuristic below — a small seed file over-triggers compile
    # if we size the work off the requested --games. _load_fen_list is cached,
    # so run_arena's later load reuses this read.
    effective_games = int(args.games)
    if args.openings_fen is not None:
        effective_games = min(effective_games, 2 * load_fen_seed_count(args.openings_fen))

    # Resolve the matched_sims torch.compile decision (matched_time is a UCI
    # subprocess and unaffected). --no-compile is the back-compat "off" alias and
    # wins over --compile. auto never compiles where the CUDA graphs can run
    # (they are faster); elsewhere it compiles only when the run does enough
    # inference work to amortize the ~2-4 min compile cost.
    sims_cand = int(args.sims if args.sims_candidate is None else args.sims_candidate)
    sims_ref = int(args.sims if args.sims_reference is None else args.sims_reference)
    effective_sims = max(sims_cand, sims_ref)
    try:
        value_candidate = SeatValue(
            value_from=args.candidate_value_from,
            recal=None if args.candidate_value_recal is None else parse_recal(args.candidate_value_recal))
        value_reference = SeatValue(
            value_from=args.reference_value_from,
            recal=None if args.reference_value_recal is None else parse_recal(args.reference_value_recal))
    except ValueError as exc:
        raise SystemExit(f"[arena] {exc}") from None
    compile_mode = "off" if args.no_compile else args.compile
    if compile_mode == "auto" and (value_candidate.active or value_reference.active):
        # The hybrid forward is not compiled (run_arena refuses --compile on);
        # auto resolves to the eager forward, which CUDA graphs capture.
        compile_mode = "off"
        print("[arena] compile=auto -> off (a hybrid value seat is never compiled)", flush=True)
    if compile_mode == "off":
        compile_models = False
        if args.mode == "matched_sims":
            print("[arena] compile=off -> EAGER", flush=True)
    elif compile_mode == "on":
        compile_models = True
        if args.mode == "matched_sims":
            print("[arena] compile=on -> COMPILE", flush=True)
    elif args.mode == "matched_sims" and graphs_can_run(
        device=args.device, eval_max_batch=int(args.eval_max_batch),
        volatility=_volatility_kwargs_from_args(args) is not None,
    ):
        # auto, where the eager-forward CUDA graphs can run: they are the one
        # fast path. Measured faster than compile at every size tried (256-game
        # SL-base self-match, 64 sims: 0.65 vs 0.76 s/game in steady state, and
        # no 2-4 min compile), so auto no longer compiles here.
        compile_models = False
        print("[arena] compile=auto -> EAGER + CUDA graphs (the one fast path)", flush=True)
    else:  # auto, where graphs cannot run
        work = int(effective_games) * int(effective_sims)
        compile_models = work >= AUTO_COMPILE_WORK_THRESHOLD
        if args.mode == "matched_sims":
            if compile_models:
                print(
                    f"[arena] compile=auto -> COMPILE "
                    f"(games*sims={work} >= {AUTO_COMPILE_WORK_THRESHOLD})",
                    flush=True,
                )
            else:
                print(
                    f"[arena] compile=auto -> EAGER (games*sims={work} < "
                    f"{AUTO_COMPILE_WORK_THRESHOLD}; compile overhead not worth it)",
                    flush=True,
                )

    # Point inductor/triton at the shared training cache BEFORE torch is imported
    # in run_arena, so the compile (when on) reuses already-baked kernels.
    if compile_models and args.mode == "matched_sims":
        cache_dir = (
            args.compile_cache_dir.expanduser().resolve()
            if args.compile_cache_dir is not None
            else default_compile_cache_dir()
        )
        _configure_shared_compile_cache(cache_dir)

    # Resolve the search shape BEFORE any model load, so a missing/bad
    # --search-shape fails in a second rather than after a 4-minute compile.
    # matched_time carries no in-process search: leave both sides None and let
    # run_arena reject the combination.
    side_candidate = side_reference = None
    if args.mode == "matched_sims":
        side_candidate, side_reference = resolve_sides_from_args(args)
    else:
        # matched_time launches UCI subprocesses, which carry their own search.
        # EVERY in-process search flag is inert here, not just --search-shape:
        # accepting `--cand-vloss-weight 5` and running something else is the
        # exact accepted-then-ignored defect this script was just fixed for, and
        # it would be newly introduced by the fix. Refuse the whole family.
        inert = [
            flag for flag, value in (
                ("--search-shape", args.search_shape),
                ("--cand-gumbel", args.cand_gumbel),
                ("--ref-gumbel", args.ref_gumbel),
                ("--cand-vloss-weight", args.cand_vloss_weight),
                ("--ref-vloss-weight", args.ref_vloss_weight),
                ("--cand-target-batch", args.cand_target_batch),
                ("--ref-target-batch", args.ref_target_batch),
                ("--cand-interior-puct", args.cand_interior_puct),
                ("--ref-interior-puct", args.ref_interior_puct),
            ) if value is not None
        ]
        if inert:
            raise SystemExit(
                f"{', '.join(inert)} cannot apply to matched_time: it plays through "
                "UCI engine subprocesses, which build their own search from their "
                "own flags. Pass engine search settings via --uci-args, or use "
                "--mode matched_sims."
            )

    run_arena(
        candidate=args.candidate,
        reference=args.reference,
        games=args.games,
        max_concurrent_games=args.max_concurrent_games,
        eval_max_batch=args.eval_max_batch,
        report_every=args.report_every,
        max_seconds=args.max_seconds,
        syzygy_path=args.syzygy,
        tb_max_pieces=args.syzygy_max_pieces,
        on_max_plies=args.on_max_plies,
        draw_rule=args.draw_rule,
        compile_models=compile_models,
        rolling=not args.no_rolling,
        openings_path=openings_path,
        openings_fen=args.openings_fen,
        opening_plies=args.opening_plies,
        mode=args.mode,
        sims_candidate=sims_cand,
        sims_reference=sims_ref,
        ms_per_move=args.ms_per_move,
        max_plies=args.max_plies,
        temperature=args.temperature,
        gumbel_add_noise=not args.no_gumbel_noise,
        device=args.device,
        seed=args.seed,
        out_path=args.out,
        pgn_out=args.pgn_out,
        pgn_candidate_name=args.pgn_candidate_name,
        pgn_reference_name=args.pgn_reference_name,
        resume=bool(args.resume),
        game_log_path=args.games_out,
        uci_args=args.uci_args,
        label=args.label,
        volatility_candidate=_volatility_kwargs_from_args(args),
        search_candidate=side_candidate,
        search_reference=side_reference,
        sprt=sprt_spec,
        sprt_lookahead_pairs=args.sprt_lookahead_pairs,
        durable_source_seal=validated_durable_seal,
        pair_receipts_dir=args.pair_receipts_dir,
        value_candidate=value_candidate,
        value_reference=value_reference,
    )


if __name__ == "__main__":
    main()
