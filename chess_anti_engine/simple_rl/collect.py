"""One generation of self-play (optionally mixed with CPU Stockfish) through the real finite ``play_batch``.

By default both seats are the same net, so no Stockfish move is played.
The opt-in mixed arm uses CPU Stockfish for one seat in half the games and
writes outcome-only rows for that seat. Pure self-play still requires a
Stockfish handle: every network turn submits a P1 label query (``manager._run_step``) and
the strict rule50 tablebase route refuses a handle without the explicit TB
contract (``strict_tb.validate_stockfish_contract``). The pure-self-play
collector runs the lightest valid engine -- a
one-worker pool at ``--sf-nodes`` (default 1) with MultiPV 1 -- and nothing
downstream reads what it writes: the trainer here runs with every SF loss
weight and the SF value fraction at 0. ``sf_labels=False`` (``--no-sf-labels``)
keeps the handle but makes no label query at all.

Rows: every search-backed ply (``policy_row_retention='all_eligible'``,
playout cap off, diff-focus off; single-legal-move plies are skipped by the
search path as everywhere else), with ``GameConfig.record_root_stats`` on so
each row also carries the log prior, completed Q, visits, root value,
halving survivor and played move its target came from.
"""
from __future__ import annotations

import errno
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import chess
import numpy as np

from chess_anti_engine.encoding.packed_row import takes_packed_rows
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.simple_rl import compiled_forward
from chess_anti_engine.simple_rl.common import (
    COLLECT_SETTINGS_ADDED_SINCE,
    SF_OPPONENT_PID_TUNING_DEFAULTS,
    UNION,
    append_jsonl,
    fsync_path,
    input_ref,
    resolve_collect_dir,
    seed_for,
    sha256_file,
    sha256_tree,
    write_json_atomic,
    write_manifest,
)
from chess_anti_engine.simple_rl.dup_sketch import sketch_path
from chess_anti_engine.simple_rl.openings import load_lines
from chess_anti_engine.simple_rl.phase_stamps import stamp
from chess_anti_engine.simple_rl.start_lines import (
    START_LINES,
    STARTS_USED,
    draw_start_lines,
    realised,
    source_of,
    validate_start_settings,
)
from chess_anti_engine.simple_rl.stockfish_opponent import (
    DEFAULT_BLOCK_GAMES,
    SUMMARY,
    restore_controller,
    score_block,
    stockfish_summary,
)
from chess_anti_engine.stockfish.pid import DifficultyPID
from chess_anti_engine.utils.short_value import (
    SHORT_VALUE_FLAG,
    SHORT_VALUE_GAP_CAUSES,
    parse_short_value_horizons,
)
from chess_anti_engine.utils.claimable_outcome import (
    DEFAULT_DRAW_RULE,
    DRAW_RULE_THREEFOLD,
    recorded_collect_draw_rule,
    validate_draw_rule,
)

# The row fields a P1 Stockfish label sets (selfplay/stockfish_turn._attach_sf_target_to_record) or finalize derives
# from one, and their shard flags: absent / 0 on every row a collect with sf_labels off searched. The sf_played_*
# fields are not here: the mixed arm's Stockfish MOVE query sets them, with or without labels.
SF_LABEL_FIELDS = ("sf_wdl", "sf_move_index", "sf_policy_target", "sf_multipv_raw", "sf_label_meta", "sf_legal_mask",
                   "sf_volatility_target", "priority_sf_search_gap")
SF_LABEL_FLAGS = ("has_sf_wdl", "has_sf_move", "has_sf_policy", "has_sf_multipv_raw", "has_sf_label_meta",
                  "has_sf_legal_mask", "has_sf_volatility", "has_priority_sf_search_gap")


def sample_has_sf_label(sample: Any) -> bool:
    """Whether a ReplaySample carries any field a Stockfish label made."""
    return any(getattr(sample, k, None) is not None for k in SF_LABEL_FIELDS)


ROW_META = "row_meta.npz"
GAMES = "games.jsonl"
STATS = "stats.json"


@dataclass(frozen=True)
class CollectSettings:
    games: int
    concurrency: int = 32
    sims: int = 64
    # Playout cap randomisation (KataGo): with probability full_prob a ply
    # searches `sims` and stores a policy row; otherwise it searches
    # `fast_sims`, is played, and stores no policy target (a value-only row
    # when fast_value_rows, else no row). full_prob 1.0 = off.
    full_prob: float = 1.0
    fast_sims: int = 16
    fast_value_rows: bool = False
    tree_reuse: bool = True
    topk: int = 16
    c_scale: float = 0.1
    c_visit: float = 50.0
    target_q_rescale: bool = True
    policy_temp: float = 1.0
    target_untempered_prior: bool = False
    root_full_width: bool = False
    # Search-time twofold rule (#1581), GumbelConfig.repetition_draw.
    repetition_draw: str = "any_twofold"
    # Floor on the completed-Q spread (#1582), GumbelConfig.q_spread_floor. The default is what a record without the
    # key ran at (COLLECT_SETTINGS_ADDED_SINCE), not what a new run gets: the driver gives a new run that names none
    # common.NEW_RUN_Q_SPREAD_FLOOR (2.0, a fixed scale).
    q_spread_floor: float = 1e-8
    vloss_weight: int = 1
    temp_start: float = 0.5
    temp_floor: float = 0.1
    temp_decay_plies: int = 10
    root_noise_scale: float = 1.0
    root_noise_after: float = 0.5
    root_noise_decay_start_move: int = 12
    root_noise_decay_moves: int = 3
    max_plies: int = 450
    # Game-end draw rule (utils/claimable_outcome.DRAW_RULES, #1604): "threefold"
    # (default for new launches) draws only a position that has occurred three
    # times, or clock 100; "claimable" is the legacy rule every collect before
    # the field played (drawn as soon as the side to move could claim). The
    # strict route (--syzygy) reads it; without --syzygy only "threefold" exists.
    draw_rule: str = DEFAULT_DRAW_RULE
    # Calibrated hard resign (chess_anti_engine/selfplay/resign.py), default off.
    # resign_threshold None = off (every other resign_* must stay at its default).
    # Else a game resigns once its side to move's FULL-search root value (the
    # survivor's completed Q, side-to-move POV) is <= the threshold on
    # resign_consecutive consecutive full plies of that side, at least
    # resign_min_ply plies after the start, outside tablebase reach; a
    # resign_playthrough share of the games that meet it (rolled per game from
    # the process seed and dole index) play on and measure the false-resign
    # rate. resign_false_max only sets the stats.json WARNING (Wilson 95% upper
    # bound of that rate above it); it changes no game.
    resign_threshold: float | None = None
    resign_consecutive: int = 1
    resign_min_ply: int = 0
    resign_playthrough: float = 0.1
    resign_false_max: float = 0.05
    syzygy: str | None = None
    sf_path: str = ""
    sf_nodes: int = 1
    sf_hash_mb: int = 16
    sf_timeout_s: float = 30.0
    sf_opponent_one_in: int | None = None
    sf_opponent_no_train_rows: bool = False
    sf_opponent_nodes: int = 5000
    sf_opponent_value_rows: bool = False
    sf_opponent_pid: bool = False
    sf_opponent_pid_target: float = 0.50
    sf_opponent_pid_max_step: float = SF_OPPONENT_PID_TUNING_DEFAULTS["sf_opponent_pid_max_step"]
    sf_opponent_pid_ema_alpha: float = SF_OPPONENT_PID_TUNING_DEFAULTS["sf_opponent_pid_ema_alpha"]
    sf_opponent_pid_emergency_ease_step: float = SF_OPPONENT_PID_TUNING_DEFAULTS["sf_opponent_pid_emergency_ease_step"]
    sf_opponent_pid_nodes: bool = False
    sf_opponent_block_games: int = DEFAULT_BLOCK_GAMES
    sf_opponent_regret: float | None = None
    sf_opponent_multipv: int = 4
    sf_opponent_workers: int = 1
    sf_opponent_sha256: str | None = None
    book_mix: tuple[float, ...] = (0.95, 0.05)
    # "cycle" (default): one seeded permutation per book per pass, walked by a
    # cursor carried from generation to generation, so no TRAIN line is reused
    # before its book is used up. "independent": a fresh draw every generation
    # (without replacement only WITHIN the generation).
    opening_sampling: str = "cycle"
    # Cross-generation duplicate rate: constant-memory threshold-sampling
    # estimate (dup_sketch.py) with this many stored hashes; the exact set
    # computation over every earlier row is opt-in for small runs.
    dup_sketch_budget: int = 4_000_000
    exact_repeat_vs_previous: bool = False
    rows_per_shard: int = 20000
    device: str = "cpu"
    # Forward-batch cap of the CUDA evaluator. None (default) = the search's own
    # leaf-buffer size at this concurrency and topk (required_leaf_rows). It is a
    # SEARCH-SHAPE knob, not a memory one: gumbel_c caps its leaf buffer at the
    # evaluator's max batch. Before ABI 11 a leaf that found the buffer full was
    # NOT evaluated -- it was backed up with the ROOT's Q; since ABI 11 the batch
    # is flushed and resumed (counted, and a collect with flushes is refused
    # unsealed). At 64 sims / topk 16 / 128 games and the old
    # fixed 512 that hit most first-round children and corrupted the reply
    # side's targets (docs/simple_rl_loop.md, "Evaluator batch cap"). An explicit
    # value below required_leaf_rows is refused.
    eval_max_batch: int | None = None
    # Rows per network forward of the CUDA evaluator (``forward_chunk_rows``).
    # None (default) = COLLECT_CUDA_GRAPH_MAX_ROWS, the largest batch the
    # evaluator captures as a CUDA graph, so every forward replays one. It
    # bounds peak memory (memory follows the rows of the largest forward, not
    # the leaf buffer) and leaves the search unchanged: the C search hands the
    # same leaves, a larger call is forwarded in row-ordered chunks. Results
    # are equal up to bf16 batch-size effects. Execution-only.
    eval_chunk_rows: int | None = None
    # Collect processes sharing the device (collect_generation). PINNED: each
    # process plays its own disjoint opening slice with its own seed, so K sets
    # the RNG streams and the batch composition. The driver defaults it to 3 on
    # CUDA (measured fast setting) and 1 on CPU; 1 is the same code path.
    collect_procs: int = 1
    seed: int = 0
    # Devices the collect processes play on (``--collect-devices``): process k
    # uses ``collect_devices[k % len]`` (``proc_device``). Empty (default) =
    # every process on ``device``. Placement only: the seeds, opening slices and
    # per-game streams are those of ``collect_procs``, so a game is the same
    # game on any device up to the floating point of that device's forward.
    collect_devices: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    search_heads_only: bool = False
    # Short-term value targets (utils/short_value.py). "" (default) = off: finalize builds nothing, the rows
    # and every record are what they were. Otherwise registered horizons (mean plies; SHORT_VALUE_HORIZONS),
    # increasing and comma-separated ("8", "4,8"; a string so the recorded value round-trips through JSON
    # unchanged): each written row whose remaining plies all have a known value (a search, or one legal move)
    # stores, per horizon, the exponentially weighted average of the search root values (W, D, L) from its own
    # ply on, filled with the game's outcome past the last ply (row field ``short_value_target``). The games are
    # the same games: the setting changes what a row stores, never a search or a move. Trained only by learn's
    # ``w_short_value``.
    short_value_horizons: str = ""
    # Leaves one search call gathers before they are evaluated (SearchConfig.gumbel_target_batch), counted over ALL
    # boards of the call, not per game. 0 (default) = the C search's GSS_GPU_BATCH (1,024), which spans several visits
    # of a halving round: with 32 full-search boards about 32 leaves a board are chosen before any result returns.
    # A smaller value flushes earlier (1 = after every visit of a round), so later visits see a fresher tree, at the
    # price of more and smaller network calls. It moves neither the leaf buffer (``required_leaf_rows``) nor the VRAM
    # charge: both follow the largest single request, boards x topk, which is the same at every value.
    gumbel_target_batch: int = 0
    # The rule below the root (SearchConfig.gumbel_interior_raw_value / gumbel_full_tree / gumbel_c_puct /
    # gumbel_fpu_reduction). Defaults = off, the search of every earlier collect; a setting at its off value is left
    # out of the recorded settings and dataclasses. interior_raw_value: the Gumbel descent completes unvisited
    # children from the network value of the node (as mctx) instead of the running mean. full_tree False: PUCT below
    # the root at c_puct / fpu_reduction, the root stays Gumbel. c_puct and fpu_reduction are refused off their
    # defaults unless full_tree is False (nothing would read them), and interior_raw_value is refused with it (the PUCT
    # descent never reads it). stats.json banks the C search's own count of each rule's steps (``interior_stats``).
    interior_raw_value: bool = False
    full_tree: bool = True
    c_puct: float = GumbelConfig.c_puct
    fpu_reduction: float = GumbelConfig.fpu_reduction
    # Per-board halving rounds (SearchConfig.gumbel_per_board_rounds; needs gumbel_target_batch 1). False (default) =
    # the boards of a search call share each halving round, so every board waits at a round boundary for the board
    # with the most visits per candidate in that round. True: each board starts its next round as soon as its own
    # visits are back, and the call takes fewer, fuller network calls (stats ``gumbel_leaf_batches`` /
    # ``gumbel_search_calls``). Each board's search is the one it gets alone only under repetition_draw
    # "in_tree_twofold": under the default "any_twofold" two boards holding the same position and history can take
    # transpositions from each other's trees, and then the timing matters. Identical rows on vs off also need an
    # evaluator whose answer for a row ignores its batch-mates, which a GPU evaluator does not promise.
    gumbel_per_board_rounds: bool = False
    # Cross-ply leaf cache (mcts/leaf_cache.py; SearchConfig.gumbel_leaf_cache_entries): entries kept per collect
    # process, 0 (default) = off. > 0: a leaf whose encoded input this process's network evaluated in an earlier
    # search is answered from the cache instead of the network. EXECUTION-ONLY: a hit keeps its place in its batch and
    # only loses its row, so the searches, games and rows are the ones the cache-off collect makes (with a forward that
    # gives a row the same output in any batch). How many fewer rows the network sees depends on tree_reuse and
    # repetition_draw: with tree_reuse off and "in_tree_twofold" (VO) the cache gets the cross-ply repeats; under
    # "any_twofold" the persistent tree's transposition table answers most of them first (docs/simple_rl_loop.md,
    # "Leaf cache"). The cache is bound to the network's identity on every search and emptied when it changes.
    # leaf_cache.DEFAULT_CAPACITY (16,384, ~9.4 MB) holds about two plies of a 128-board process. Banked per process
    # as ``leaf_cache`` (counter deltas, zero when off); stats.json lists ``leaf_cache_never_hit`` processes.
    gumbel_leaf_cache_entries: int = 0
    # Games that outlive a generation (selfplay/carry.py). False (default) = off: a collect deals ``games`` openings and
    # plays every one to its end, the last ones on emptying boards. True: every board stays occupied until ``games``
    # games have finished; the unfinished ones go to ``carried/`` and the next collect plays them on with its net. No
    # game is dropped. The first collect after an empty start deals collect_procs x concurrency openings more than it
    # finishes, and its finished games are the shorter ones (docs/simple_rl_loop.md).
    carry_games: bool = False
    # P1 Stockfish label queries (GameConfig.sf_labels). True (default) = every collect before the key: each network
    # turn's record gets a --sf-nodes Stockfish label. False: no label query is made and the rows' SF label fields are
    # absent (a shard stores neither them nor their has_ flags; readers zero-fill the flags). Caveat: at an on -> off
    # switch under carry_games, the off collect's rows of carried plies an earlier labelled collect searched keep their
    # labels (the row check exempts them). --sf-nodes must stay 1 when off (validate_settings). Nothing here reads a
    # label: the trainer's SF weights and SF value fraction are 0 (learn.trainer_kwargs), the row keys it loads hold no
    # SF field (learn.window_keys), and resign, adjudication and search never read one. The games and every other row
    # field are the ones the labelled collect makes. The Stockfish handle is still opened: play_batch, the strict
    # tablebase contract and the non-strict ply-cap terminal query need it.
    sf_labels: bool = True
    # Who runs the network (simple_rl/shared_evaluator.py). "per-process" (default): every collect process loads the
    # model and runs its own evaluator, as every earlier collect. "shared": the processes search on the CPU only (no
    # CUDA context) and ONE owner process holds the model on ``device`` and serves every process's requests through
    # shared memory: one CUDA context and one set of evaluator buffers instead of collect_procs. Without coalescing
    # each request is forwarded alone with its own rows and chunk spans, the per-process forwards, so the games and
    # rows are the per-process collect's (verified on CPU; on CUDA the same graphs run the same rows, not measured).
    collect_evaluator: str = "per-process"
    # Shared owner only: the most rows of one forward batch merged from several processes' requests. 0 (default) =
    # off: every request is forwarded alone. -1 = auto: the largest multiple of the forward chunk within the
    # evaluator's capacity (``realised_collect_coalesce_rows``). Which rows share a bf16 forward can change their
    # outputs, so coalescing is a pinned setting that can change the games (not execution-only).
    collect_coalesce_rows: int = 0
    # Shared owner with coalescing only: how long the oldest queued request may wait for other processes' requests
    # before its batch goes (ms, from its submission). A batch also goes once every process has a request queued or
    # the rows reach collect_coalesce_rows. Refused off its default without coalescing (nothing would read it).
    collect_coalesce_wait_ms: float = 1.0
    # A second source of starts (simple_rl/start_lines.py): ``start_share`` of the generation's games begin at the end of
    # a line of the list ``start_lines`` (a path; ``{generation}`` in it is the generation, e.g. 0007) in place of their
    # book line. Each needs the other.
    start_lines: str = ""
    start_share: float = 0.0
    # How a collect process runs its network (simple_rl/compiled_forward.py). "module" (default) = the loaded net under
    # bf16 autocast, as every earlier collect. "lean16_compiled" = the same net rewritten in fp16 and compiled by torch,
    # one program per batch size, kept in <run>/forward-cache. The same network, closer to its exact answers than the
    # default, but with other rounding: the games differ, so it is pinned. A process starts about 14 s later. It needs
    # search_heads_only, per-process evaluators and the design of model/fast_forward.py; a fault in compiling ends the
    # collect. Realised: ``forward_form_realised`` and ``compiled_forward`` in done.json and stats.json.
    forward_form: str = compiled_forward.MODULE
    # Whether torch may start its compile helpers beside each collect process of a compiled net: 33 processes each on a machine with
    # 32 processors, and one of them stays to the end of play and holds the card's device. A collect fills forward-cache before it
    # plays, so they have nothing to compile. False: only the process that fills it has them. The programs and the games are the same.
    # Realised: ``forward_helpers_realised`` in done.json and stats.json.
    forward_helpers: bool = True
    # Leave out the work of play that no game and no row reads (GameConfig.drop_unread names it). EXECUTION-ONLY: the games and
    # the rows are the same, byte for byte (tests/test_drop_unread.py). On a card a process also checks what its graphs are bound
    # to at every GRAPH_CHECK_EVERY-th forward only, and once more after its last game. Not with carry_games, which saves the
    # records whole. Realised: ``unread_dropped``, what each process left out, in done.json and stats.json.
    drop_unread: bool = False
    # Send the net its positions as packed rows, 166 64-bit words in place of 175 planes of floats, and unpack them inside the compiled
    # forward (model/packed_forward.py). The same input, bit for bit, so the same searches as far as the compiled programs of the two
    # forms round alike: pinned. The training rows are encoded as before. Needs a compiled forward_form and a net that reads
    # lc0_root_legacy_meta + v2_threats. Realised: ``packed_input_realised`` and ``packed_rows_run``, the rows that went to the net
    # packed while the process played, in done.json and stats.json.
    packed_input: bool = False

    def recorded_settings(self) -> dict[str, Any]:
        """Keep default collect plans and manifest settings compatible with older readers."""
        out = asdict(self)
        if not self.search_heads_only:
            del out["search_heads_only"]
        if not self.short_value_horizons:
            del out["short_value_horizons"]
        if not self.gumbel_target_batch:
            del out["gumbel_target_batch"]
        if not self.interior_raw_value:
            del out["interior_raw_value"]
        if self.full_tree:      # c_puct and fpu_reduction are then at their defaults (validate_settings)
            for key in INTERIOR_PUCT_SETTINGS:
                del out[key]
        if not self.gumbel_per_board_rounds:
            del out["gumbel_per_board_rounds"]
        if not self.gumbel_leaf_cache_entries:
            del out["gumbel_leaf_cache_entries"]
        if not self.carry_games:
            del out["carry_games"]
        if self.sf_labels:
            del out["sf_labels"]
        for key in (*SHARED_EVALUATOR_SETTINGS, *START_SETTINGS, "forward_form", "forward_helpers", "drop_unread", "packed_input"):
            if out[key] == COLLECT_OFF_SETTINGS[key]:
                del out[key]
        return out


# The shared owner's settings, each left out of the recorded settings at its "off" value.
SHARED_EVALUATOR_SETTINGS = ("collect_evaluator", "collect_coalesce_rows", "collect_coalesce_wait_ms")
# The second source of starts, on the same terms.
START_SETTINGS = ("start_lines", "start_share")
# CollectSettings fields added after collects were sealed that ``recorded_settings`` leaves out at their "off" value
# (beside search_heads_only, which the older readers handle by name): ``asdict`` of a default-built settings object
# equals a manifest's recorded settings plus these.
COLLECT_OFF_SETTINGS: dict[str, Any] = {"short_value_horizons": "", "gumbel_target_batch": 0,
                                       "interior_raw_value": False, "full_tree": True,
                                       "c_puct": GumbelConfig.c_puct, "fpu_reduction": GumbelConfig.fpu_reduction,
                                       "gumbel_per_board_rounds": False, "gumbel_leaf_cache_entries": 0, "carry_games": False,
                                       "sf_labels": True,
                                       "collect_evaluator": "per-process", "collect_coalesce_rows": 0,
                                       "collect_coalesce_wait_ms": 1.0,
                                       "start_lines": "", "start_share": 0.0,
                                       "forward_form": compiled_forward.MODULE, "forward_helpers": True,
                                       "drop_unread": False, "packed_input": False}
COLLECT_EVALUATORS = ("per-process", "shared")
# The settings of a PUCT descent below the root: recorded only when full_tree is False.
INTERIOR_PUCT_SETTINGS = ("full_tree", "c_puct", "fpu_reduction")
# Their SearchConfig fields, left out of the recorded dataclasses on the same terms.
INTERIOR_PUCT_FIELDS = ("gumbel_full_tree", "gumbel_c_puct", "gumbel_fpu_reduction")
# The largest ``gumbel_target_batch``: the C search's own default batch (_mcts_tree.c GSS_GPU_BATCH). A larger one
# would gather more leaves than any collect has run with.
MAX_GUMBEL_TARGET_BATCH = 1024
# The largest leaf cache a collect process may keep: 262,144 entries are ~150 MB per process.
MAX_GUMBEL_LEAF_CACHE_ENTRIES = 262_144
# With drop_unread: forwards for each check of what a process's graphs are bound to.
GRAPH_CHECK_EVERY = 64


def recorded_dataclasses(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{name: asdict(dataclass)}`` of ``build_configs``' result as the collect manifest records it: a GameConfig
    field added since collects were sealed is left out at its "off" value (``short_value_horizons`` empty), so a
    default collect's manifest is unchanged and a manifest sealed before the field existed still compares equal. The
    same for the SearchConfig field ``gumbel_per_board_rounds`` (False)."""
    out = {k: asdict(v) for k, v in cfg.items()}
    if "game" in out and not out["game"].get("short_value_horizons"):
        out["game"].pop("short_value_horizons", None)
    if "search" in out:     # the rule below the root, as CollectSettings.recorded_settings leaves it out
        if not out["search"].get("gumbel_interior_raw_value", False):
            out["search"].pop("gumbel_interior_raw_value", None)
        if out["search"].get("gumbel_full_tree", True):
            for key in INTERIOR_PUCT_FIELDS:
                out["search"].pop(key, None)
    if "search" in out and not out["search"].get("gumbel_per_board_rounds"):
        out["search"].pop("gumbel_per_board_rounds", None)
    if "search" in out and not out["search"].get("gumbel_leaf_cache_entries"):
        out["search"].pop("gumbel_leaf_cache_entries", None)
    if "game" in out and out["game"].get("sf_labels", True):
        out["game"].pop("sf_labels", None)
    if "game" in out and not out["game"].get("drop_unread"):
        out["game"].pop("drop_unread", None)
    return out


def _arch(checkpoint: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    arch = payload.get("arch") if isinstance(payload, dict) else None
    if not isinstance(arch, dict):
        raise ValueError(f"{checkpoint} has no embedded arch")
    return dict(arch)


def build_configs(settings: CollectSettings, arch: dict[str, Any], starts_path: Path) -> dict[str, Any]:
    """The exact six dataclasses handed to ``play_batch`` (kwargs by group)."""
    from chess_anti_engine.selfplay.config import (
        DiffFocusConfig,
        GameConfig,
        OpponentConfig,
        SearchConfig,
        TemperatureConfig,
    )
    from chess_anti_engine.selfplay.opening import OpeningConfig

    strict = settings.syzygy is not None
    game = GameConfig(
        max_plies=int(settings.max_plies),
        selfplay_fraction=1.0,
        doled_stockfish_one_in=settings.sf_opponent_one_in,
        doled_stockfish_value_rows=settings.sf_opponent_value_rows,
        sf_move_nodes=settings.sf_opponent_nodes if settings.sf_opponent_one_in else 0,
        policy_row_retention="all_eligible",
        record_fast_ply_value=bool(settings.fast_value_rows),
        record_dense_sf_policy=False,
        record_prior_top1=True,
        record_root_stats=True,
        # Strict route: a game reaching the cap is UNRESOLVED and keeps no rows
        # (finalize), so Stockfish never decides an outcome. Without tablebases
        # the cap is scored a draw: no SF probability can exceed 1.0.
        timeout_adjudication_threshold=0.99 if strict else 1.0,
        policy_encoding=str(arch.get("policy_encoding", "lc0_1858")),
        input_history_encoding=str(arch["input_history_encoding"]),
        input_extra_features=str(arch["input_extra_features"]),
        history_rep_fix=bool(arch.get("history_rep_fix", False)),
        # The F12 collection's tablebase route: strict rule50 TB in search,
        # adjudication of every TB-eligible game, TB-correct policy rescoring.
        syzygy_outcome_mode="rule50_match_v1" if strict else "theoretical_wdl",
        syzygy_path=settings.syzygy,
        stockfish_syzygy_path=settings.syzygy,
        syzygy_rescore_policy=strict,
        syzygy_adjudicate=strict,
        syzygy_adjudicate_fraction=1.0,
        syzygy_in_search=strict,
        draw_rule=str(settings.draw_rule),
        resign_threshold=None if settings.resign_threshold is None else float(settings.resign_threshold),
        resign_consecutive=int(settings.resign_consecutive),
        resign_min_ply=int(settings.resign_min_ply),
        resign_playthrough=float(settings.resign_playthrough),
        short_value_horizons=settings.short_value_horizons,
        sf_labels=bool(settings.sf_labels),
        drop_unread=bool(settings.drop_unread),
    )
    search = SearchConfig(
        simulations=int(settings.sims),
        fast_simulations=int(settings.fast_sims) if float(settings.full_prob) < 1.0 else int(settings.sims),
        playout_cap_fraction=float(settings.full_prob),
        gumbel_tree_reuse=bool(settings.tree_reuse),
        mcts_type="gumbel",
        gumbel_topk=int(settings.topk),
        gumbel_c_scale=float(settings.c_scale),
        gumbel_c_visit=float(settings.c_visit),
        gumbel_target_q_rescale=bool(settings.target_q_rescale),
        gumbel_policy_temp=float(settings.policy_temp),
        gumbel_target_untempered_prior=bool(settings.target_untempered_prior),
        gumbel_root_full_width=bool(settings.root_full_width),
        gumbel_repetition_draw=str(settings.repetition_draw),
        gumbel_q_spread_floor=float(settings.q_spread_floor),
        gumbel_vloss_weight=int(settings.vloss_weight),
        gumbel_target_batch=int(settings.gumbel_target_batch),
        gumbel_interior_raw_value=bool(settings.interior_raw_value),
        gumbel_full_tree=bool(settings.full_tree),
        gumbel_c_puct=float(settings.c_puct),
        gumbel_fpu_reduction=float(settings.fpu_reduction),
        gumbel_per_board_rounds=bool(settings.gumbel_per_board_rounds),
        gumbel_leaf_cache_entries=int(settings.gumbel_leaf_cache_entries),
        gumbel_scale=float(settings.root_noise_scale),
        gumbel_scale_after=float(settings.root_noise_after),
        gumbel_scale_decay_start_move=int(settings.root_noise_decay_start_move),
        gumbel_scale_decay_moves=int(settings.root_noise_decay_moves),
    )
    temp = TemperatureConfig(
        temperature=float(settings.temp_start), selfplay_temperature=float(settings.temp_start),
        decay_start_move=0, selfplay_decay_start_move=0,
        decay_moves=int(settings.temp_decay_plies), selfplay_decay_moves=int(settings.temp_decay_plies),
        endgame=float(settings.temp_floor), selfplay_endgame=float(settings.temp_floor),
        after=float(settings.temp_floor), schedule_plies_from_start=True,
    )
    opening = OpeningConfig(
        opening_book_path=None, opening_book_prob=0.0, random_start_plies=0,
        opening_fen_list_path=str(starts_path), opening_fen_prob=0.0,
        opening_fen_dole_per_iter=1, opening_fen_selfplay_only=True,
    )
    return {"game": game, "search": search, "temp": temp, "opening": opening,
            "opponent": OpponentConfig(wdl_regret_limit=settings.sf_opponent_regret),
            "diff_focus": DiffFocusConfig(enabled=False)}


def _validate_interior_rule(settings: CollectSettings) -> None:
    """The rule below the root: two bools, and a PUCT descent's constants only where one runs."""
    for key in ("interior_raw_value", "full_tree"):
        if type(getattr(settings, key)) is not bool:
            raise ValueError(f"{key} must be a bool, got {getattr(settings, key)!r}")
    for key in ("c_puct", "fpu_reduction"):
        value = getattr(settings, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number, got {value!r}")
    if settings.full_tree:
        moved = [k for k in ("c_puct", "fpu_reduction") if float(getattr(settings, k)) != COLLECT_OFF_SETTINGS[k]]
        if moved:
            raise ValueError(f"{', '.join(moved)} set without full_tree False: the Gumbel descent never reads them")
        return
    if not (settings.c_puct > 0 and settings.fpu_reduction >= 0):
        raise ValueError(f"a PUCT descent needs c_puct > 0 and fpu_reduction >= 0, got {settings.c_puct!r} and "
                         f"{settings.fpu_reduction!r}")
    if settings.interior_raw_value:
        raise ValueError("interior_raw_value acts on the Gumbel descent only, and full_tree False descends by PUCT, "
                         "which never reads it")


def _validate_book_mix(book_mix: tuple[float, ...]) -> None:
    if (not all(math.isfinite(w) and w >= 0 for w in book_mix)
            or not 0 < sum(book_mix) < math.inf):
        raise ValueError("--book-mix needs nonnegative finite weights with a positive finite sum")


def _book_weights(books: list[int], book_mix: tuple[float, ...]) -> np.ndarray:
    _validate_book_mix(book_mix)
    if not books or books[0] < 1:
        raise ValueError("TRAIN openings need at least one line and positive book numbers")
    weights = np.asarray([book_mix[b - 1] if b <= len(book_mix) else 0.0 for b in books], dtype=np.float64)
    if weights.sum() <= 0:
        raise ValueError(f"--book-mix gives every available TRAIN book weight 0: {books}")
    return weights


def sample_openings(train_jsonl: Path, *, games: int, book_mix: tuple[float, ...], seed: int,
                    exclude_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """``games`` TRAIN lines, without replacement within the generation.

    Each game first draws its book by ``book_mix`` and then an unused line of
    that book; a book that runs dry falls back to the others.
    """
    by_book = _books(train_jsonl, exclude_ids)
    rng = np.random.default_rng(seed)
    for book in by_book:
        order = rng.permutation(len(by_book[book]))
        by_book[book] = [by_book[book][int(i)] for i in order]
    books = sorted(by_book)
    weights = _book_weights(books, book_mix)
    if games > sum(len(v) for v in by_book.values()):
        raise ValueError(f"{games} games requested but only {sum(len(v) for v in by_book.values())} TRAIN lines")
    picked: list[dict[str, Any]] = []
    cursor = dict.fromkeys(books, 0)
    for _ in range(games):
        avail = np.asarray([cursor[b] < len(by_book[b]) for b in books])
        w = np.where(avail, weights, 0.0)
        if w.sum() <= 0:
            w = avail.astype(np.float64)
        book = books[int(rng.choice(len(books), p=w / w.sum()))]
        picked.append(by_book[book][cursor[book]])
        cursor[book] += 1
    return picked


OPENING_SAMPLING = ("cycle", "independent")


def _books(train_jsonl: Path, exclude_ids: set[str] | None = None) -> dict[int, list[dict[str, Any]]]:
    by_book: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(load_lines(train_jsonl), 1):
        if (not isinstance(row.get("id"), str) or not row["id"].strip()
                or not isinstance(row.get("line"), str) or not row["line"].strip()
                or "\n" in row["line"] or "\r" in row["line"]):
            raise ValueError(f"{train_jsonl}: opening {index} needs an id and a single nonempty line")
        book = row.get("book")
        if type(book) is not int and not (isinstance(book, str) and book.isdecimal()):
            raise ValueError(f"{train_jsonl}: opening {index} needs a positive integer book number")
        if not exclude_ids or row["id"] not in exclude_ids:
            by_book.setdefault(int(book), []).append(row)
    return by_book


def _cycle_permutation(base_seed: int, book: int, n_pass: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed_for(base_seed, "opening-cycle", book, n_pass)).permutation(n)


def cycle_openings(train_jsonl: Path, *, games: int, book_mix: tuple[float, ...], base_seed: int, generation: int,
                   start: dict[str, Any] | None) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """``games`` TRAIN lines from a cursor that walks the whole book before
    reusing any line.

    Each book has one seeded permutation per PASS (``seed_for(base, book,
    pass)``); the cursor ``{book: {pass, pos}}`` is carried from the previous
    generation's collect manifest (``start``; None = a fresh run at pass 1).
    Each game draws its book by ``book_mix`` and takes that book's next line;
    an exhausted book starts its next pass (logged). Returns (lines, cursor
    after this generation, log lines).
    """
    by_book = _books(train_jsonl)
    books = sorted(by_book)
    sha = sha256_file(train_jsonl)
    if start is not None and start.get("train_sha256") != sha:
        raise ValueError("the TRAIN openings changed since the previous generation's cursor "
                         f"({start.get('train_sha256')} -> {sha}); a cursor over another book is meaningless")
    cursor = {b: {"pass": 1, "pos": 0, "lines": len(by_book[b])} for b in books}
    seeds = {str(b): base_seed for b in books}
    if start is not None:
        saved, previous_seeds = start.get("books"), start.get("pass_seeds")
        if (not isinstance(saved, dict) or set(saved) != set(seeds)
                or not isinstance(previous_seeds, dict) or set(previous_seeds) != set(seeds)):
            raise ValueError("opening cursor does not cover the TRAIN books and their pass seeds")
        for b in books:
            state = saved[str(b)]
            seed = previous_seeds[str(b)]
            if isinstance(state, dict):
                # Older cursors carry no line count; the sha check above pins the book.
                state = {"lines": len(by_book[b]), **state}
            if (not isinstance(state, dict) or type(seed) is not int
                    or type(state.get("lines")) is not int or state["lines"] != len(by_book[b])
                    or type(state.get("pass")) is not int or state["pass"] < 1
                    or type(state.get("pos")) is not int or not 0 <= state["pos"] <= len(by_book[b])):
                raise ValueError(f"invalid opening cursor for book {b}")
            cursor[b] = dict(state)
            # A cursor is an offset in a specific permutation. A seed change
            # applies to the next pass of each book, including an untouched book.
            if state["pos"]:
                seeds[str(b)] = seed
    perms = {b: _cycle_permutation(seeds[str(b)], b, cursor[b]["pass"], len(by_book[b])) for b in books}
    weights = _book_weights(books, book_mix)
    rng = np.random.default_rng(seed_for(base_seed, "openings", generation))
    picked: list[dict[str, Any]] = []
    log: list[str] = []
    for _ in range(int(games)):
        b = books[int(rng.choice(len(books), p=weights / weights.sum()))]
        c = cursor[b]
        if int(c["pos"]) >= len(by_book[b]):
            c["pass"], c["pos"] = int(c["pass"]) + 1, 0
            seeds[str(b)] = base_seed
            perms[b] = _cycle_permutation(base_seed, b, c["pass"], len(by_book[b]))
            log.append(f"generation {generation}: book {b} exhausted; starting pass {c['pass']}")
        picked.append(by_book[b][int(perms[b][int(c["pos"])])])
        c["pos"] = int(c["pos"]) + 1
    after = {"train_sha256": sha, "pass_seeds": seeds, "books": {str(b): cursor[b] for b in books}}
    return picked, after, log


def previous_cursor(gen_dir: Path, generation: int) -> dict[str, Any] | None:
    """The opening cursor the previous generation's (sealed) collect left."""
    if generation <= 1:
        return None
    from chess_anti_engine.simple_rl.common import read_manifest

    prev = read_manifest(Path(gen_dir).parent.parent / f"gen_{generation - 1:04d}" / "collect")
    if prev is None:
        raise ValueError(f"generation {generation - 1} collect is not sealed; its opening cursor is unknown")
    cursor = prev.get("opening_cursor")
    settings = prev.get("config", {}).get("settings", {})
    if cursor is None and (settings.get("opening_sampling") != "cycle" or UNION in prev):
        return None  # independent sampling or a union has no single cursor
    if not isinstance(cursor, dict) or not isinstance(cursor.get("books"), dict):
        raise ValueError(f"generation {generation - 1} has no valid opening cursor")
    if "pass_seeds" not in cursor:
        # Before per-book seeds, every generation rebuilt every permutation
        # from its own seed. Use the sealed collect, never the current run config.
        seed = prev.get("seeds", {}).get("base", settings.get("seed"))
        if type(seed) is not int:
            raise ValueError(f"generation {generation - 1} has no base seed for its opening cursor")
        cursor = {**cursor, "pass_seeds": dict.fromkeys(cursor["books"], seed)}
    return cursor


# What a game carries into the next collect must be played on under the rules it was played under, and its stored
# rows (inputs encoded by the previous net's arch) must mean what the next generation's rows mean. ``syzygy`` names the
# tablebase route (strict or not) that ends and scores the game.
CARRY_RULES = ("max_plies", "draw_rule", "resign_threshold", "resign_consecutive", "resign_min_ply",
               "resign_playthrough", "collect_procs", "syzygy")
# The arch fields that decide how a position is encoded and a policy indexed, with the value an arch without one means.
CARRY_ARCH = {"input_history_encoding": None, "input_extra_features": None, "history_rep_fix": False,
              "policy_encoding": "lc0_1858"}


def games_carried_in(gen_dir: Path, generation: int, settings: CollectSettings,
                     arch: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The unfinished games the previous generation's sealed collect left, per collect process: ``{"path", "sha256",
    "openings"}`` each, [] when it left none (a generation played without ``carry_games``, or the first one).

    Refused: games that this collect would drop (``carry_games`` off) or could not play on as they were played
    (with ``arch``, the net's: also a changed input encoding)."""
    from chess_anti_engine.simple_rl.common import read_manifest

    previous = Path(gen_dir).parent.parent / f"gen_{int(generation) - 1:04d}" / "collect"
    manifest = read_manifest(previous) or {}
    # Files are found beside the manifest, not by a recorded path: a fork of the run carries its own copy.
    carried = [{**c, "path": str(previous / CARRIED / f"{p:02d}.npz")}
               for p, c in enumerate(manifest.get("carried_games") or [])]
    if not carried:
        return []
    where = f"generation {generation - 1} left {sum(len(c['openings']) for c in carried)} unfinished games"
    if not settings.carry_games:
        raise ValueError(f"{where}: without carry_games they would be dropped, which favours short games")
    played = {**COLLECT_SETTINGS_ADDED_SINCE, **manifest["config"]["settings"]}
    changed = [k for k in CARRY_RULES if played[k] != getattr(settings, k)]
    if arch is not None:
        before = manifest["config"].get("arch") or {}
        changed += [f"arch {k}" for k, default in CARRY_ARCH.items() if before.get(k, default) != arch.get(k, default)]
    if changed:
        raise ValueError(f"{where} under other rules ({', '.join(changed)} changed): they cannot be played on")
    if max(len(c["openings"]) for c in carried) > int(settings.concurrency):
        raise ValueError(f"{where}, more than --concurrency {settings.concurrency} boards a process can take")
    return carried


def games_to_deal(gen_dir: Path, generation: int, settings: CollectSettings) -> int:
    """The new openings a collect needs: ``games``, plus with ``carry_games`` one for every board that starts empty."""
    if not settings.carry_games:
        games_carried_in(gen_dir, generation, settings)  # refuses to drop any
        return int(settings.games)
    taken = sum(len(c["openings"]) for c in games_carried_in(gen_dir, generation, settings))
    return int(settings.games) + int(settings.collect_procs) * int(settings.concurrency) - taken


def draw_openings(gen_dir: Path, generation: int, train_jsonl: Path, settings: CollectSettings) -> tuple[
        list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Draw without advancing any on-disk state, including during redo preflight."""
    return _draw_starts(gen_dir, generation, train_jsonl, settings)[0]


def _draw_starts(gen_dir: Path, generation: int, train_jsonl: Path, settings: CollectSettings) -> tuple[
        tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None, list[str]],
        dict[str, Any] | None, list[str]]:
    """(``draw_openings``, the ``start_lines`` record, the list rows used): the book's draw, with the list's rows in
    place of the openings at the indices they were given."""
    # The list first: it names an earlier collect that does not read, which the book's draw does not.
    starts, record, used = draw_start_lines(gen_dir, generation, settings, train_jsonl)
    games = games_to_deal(gen_dir, generation, settings)
    openings, before, after, log = _draw_book(gen_dir, generation, train_jsonl, settings, games)
    return ([starts.get(i, row) for i, row in enumerate(openings)], before, after, log), record, used


def _draw_book(gen_dir: Path, generation: int, train_jsonl: Path, settings: CollectSettings, games: int) -> tuple[
        list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    if settings.opening_sampling == "cycle":
        before = previous_cursor(gen_dir, generation)
        openings, after, log = cycle_openings(train_jsonl, games=games, book_mix=settings.book_mix,
                                              base_seed=settings.seed, generation=generation, start=before)
        return openings, before, after, log
    openings = sample_openings(train_jsonl, games=games, book_mix=settings.book_mix,
                               seed=seed_for(settings.seed, "openings", generation))
    return openings, None, None, []


def x_hash(x: np.ndarray) -> np.uint64:
    """Identity of an encoded input (position AND its history planes)."""
    digest = hashlib.blake2b(np.ascontiguousarray(x, dtype=np.float16).tobytes(), digest_size=8).digest()
    return np.uint64(int.from_bytes(digest, "little"))


def _open_stockfish(settings: CollectSettings, *, opponent: bool = False) -> Any:
    from chess_anti_engine.selfplay.strict_tb import validate_stockfish_contract
    from chess_anti_engine.stockfish.pool import StockfishPool

    if not settings.sf_path:
        raise ValueError("--sf-path is required: play_batch cannot run without a Stockfish handle "
                         "(see chess_anti_engine/simple_rl/collect.py)")
    strict = settings.syzygy is not None
    _verify_opponent_binary(settings)
    pool = StockfishPool(
        path=settings.sf_path, nodes=settings.sf_opponent_nodes if opponent else int(settings.sf_nodes),
        num_workers=settings.sf_opponent_workers if opponent else 1,
        multipv=settings.sf_opponent_multipv if opponent else 1,
        hash_mb=int(settings.sf_hash_mb), syzygy_path=settings.syzygy,
        syzygy_50_move_rule=True if strict else None, syzygy_probe_limit=6 if strict else None,
        read_timeout_s=float(settings.sf_timeout_s),
    )
    if strict:
        assert settings.syzygy is not None
        try:
            validate_stockfish_contract(pool, settings.syzygy)
        except BaseException:
            pool.close()
            raise
    return pool


def required_leaf_rows(settings: CollectSettings) -> int:
    """The leaf buffer one collect search call asks for, before any evaluator cap.

    Every network turn hands ``run_gumbel_root_many_c`` up to ``concurrency``
    boards together with the persistent game tree, and a supplied tree turns
    the 2-group pipeline off at every board count, so the single-buffer
    expression applies at the full concurrency.
    """
    from chess_anti_engine.mcts.gumbel_c import leaf_buffer_rows

    boards = max(1, min(int(settings.concurrency), int(settings.games)))
    return int(leaf_buffer_rows(boards, topk=int(settings.topk), pipelined=False))


# The fixed DirectGPUEvaluator cap every CUDA collect used before
# --eval-max-batch existed (2026-11-20); old manifests do not record it.
LEGACY_EVAL_MAX_BATCH = 512


def capped_collect_record(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Non-None when a SEALED collect ran at an evaluator cap that could absorb leaves.

    ``_mcts_tree.c`` (before the buffer-full fix) backs a leaf that finds the
    buffer full with the root's Q instead of evaluating it -- wrong-signed at
    every odd depth and fabricated at every even one. A search call asks for at
    most boards x topk leaves in one rep (the accumulate guard keeps later reps
    inside the buffer), so a cap below that could bind. This is the PRECISE
    could-bind bound, unlike the collect-time refusal, which conservatively
    compares against the 2x buffer. Read from the manifest's own config, so it
    works on old-format collects that predate the stats fields; the realised cap
    comes from stats when recorded, else the setting, else the legacy fixed 512.

    A union collect (and every reference to one, which carries the union record)
    is capped iff one of its SOURCES is, each on its own settings and realised
    cap; the record names the first such source (``union_source``).
    """
    settings = dict(manifest.get("config", {}).get("settings", {}))
    union = manifest.get("union") or {}
    sources = union.get("sources") or []
    if not sources:
        return _capped_record(settings, manifest.get("stats") or {})
    # A union (simple_rl.union): ``config`` is the PRIMARY's and the pooled stats keep the smallest cap, so one request
    # against the pooled cap reads a small safe source listed after a large one as capped (games may differ). Each
    # source is judged on its OWN settings and cap instead -- the pair union._check_source verified before pooling it.
    # Its settings are the primary's with the union's recorded per-source differences (``settings_differ``; a key the
    # source's manifest lacked is dropped, so the same defaults apply as on its own manifest).
    differ = union.get("settings_differ") or {}
    for i, src in enumerate(sources):
        own = dict(settings)
        for key, values in differ.items():
            if not isinstance(values, list) or len(values) != len(sources):
                raise ValueError(f"union record: settings_differ[{key!r}] does not hold one value per source")
            if values[i] is None:
                own.pop(key, None)
            else:
                own[key] = values[i]
        rec = _capped_record(own, {"eval_max_batch_realised": src.get("eval_max_batch_realised")})
        if rec is not None:
            return {**rec, "union_source": i}
    return None


def _capped_record(settings: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any] | None:
    """One collect's could-bind test (``capped_collect_record``), on its own settings and stats."""
    if not str(settings.get("device", "cpu")).startswith("cuda"):
        return None
    realised = stats.get("eval_max_batch_realised")
    source = "stats"
    if realised is None:
        realised, source = settings.get("eval_max_batch"), "settings"
    if realised is None:
        realised, source = LEGACY_EVAL_MAX_BATCH, "legacy_fixed_512"
    boards = max(1, min(int(settings.get("concurrency", 32)), int(settings.get("games", 1))))
    request = boards * int(settings.get("topk", 16))
    if int(realised) >= request:
        return None
    return {"eval_max_batch": int(realised), "eval_max_batch_source": source, "boards": boards,
            "topk": int(settings.get("topk", 16)), "leaf_request_per_rep": request}


def realised_eval_max_batch(settings: CollectSettings) -> int:
    """``eval_max_batch``, defaulted to ``required_leaf_rows``; a smaller explicit
    value is refused, because it would silently drop leaf evaluations."""
    need = required_leaf_rows(settings)
    if settings.eval_max_batch is None:
        return need
    if int(settings.eval_max_batch) < need:
        # Conservative: `need` is the 2x leaf BUFFER, while one rep requests at
        # most boards x topk leaves, so a value between the two would not
        # actually bind (e.g. 512 at 17-32 games, topk 16) and is refused anyway.
        raise ValueError(
            f"--eval-max-batch {settings.eval_max_batch} is below the {need} leaf rows one search call asks for "
            f"at --concurrency {settings.concurrency} / --topk {settings.topk}: the C search would have to "
            "re-batch (flush) its leaf buffer, a different search than the pinned settings describe (before "
            "ABI 11 it backed those leaves up with the root's Q). Omit --eval-max-batch (auto) or pass at least "
            f"{need}, or lower --concurrency")
    return int(settings.eval_max_batch)


# The collect evaluator's CUDA-graph row cap (DirectGPUEvaluator's
# ``cuda_graph_max_rows`` default): batches above it would run eager.
COLLECT_CUDA_GRAPH_MAX_ROWS = 512


# The largest forward the memory check has a measured chunked point for: 2,048 rows (3 x 128 at 64 sims,
# 6,474 MiB per process knob off, 5,838 at topk 32: chunk_meas2_20261122). Above it the only points are
# unchunked (4,096 rows 9,061 MiB per process; a 5,300-row forward went over the card at 3 x 128), so a
# larger bound is refused rather than charged until a chunked point above 2,048 is measured.
COLLECT_MAX_EVAL_CHUNK_ROWS = 2048


def realised_eval_chunk_rows(settings: CollectSettings) -> int:
    """Rows per network forward of the collect's CUDA evaluator (forwards above the graph cap run eager)."""
    if settings.eval_chunk_rows is None:
        return COLLECT_CUDA_GRAPH_MAX_ROWS
    if not 1 <= int(settings.eval_chunk_rows) <= COLLECT_MAX_EVAL_CHUNK_ROWS:
        raise ValueError(
            f"--eval-chunk-rows must be between 1 and {COLLECT_MAX_EVAL_CHUNK_ROWS}, got {settings.eval_chunk_rows}: "
            "above that the GPU memory check has no measured chunked point (a 5,300-row forward went over "
            "the card at 3 x 128)")
    return int(settings.eval_chunk_rows)


def shared_evaluator_capacity(settings: CollectSettings) -> int:
    """Rows of one shared-owner slot: the largest request one search process makes, which is the per-process
    evaluator's cap on CUDA (``realised_eval_max_batch``) and the search's own leaf buffer on the CPU."""
    return realised_eval_max_batch(settings) if str(settings.device).startswith("cuda") else required_leaf_rows(settings)


def realised_collect_coalesce_rows(settings: CollectSettings) -> int:
    """``collect_coalesce_rows`` as the owner runs it: 0 (off), the explicit value, or auto (-1) = the largest
    multiple of the forward chunk within one slot's capacity (the capacity itself when it is below a chunk)."""
    rows = int(settings.collect_coalesce_rows)
    if not rows:
        return 0
    cap = shared_evaluator_capacity(settings)
    if rows == -1:
        chunk = realised_eval_chunk_rows(settings) if str(settings.device).startswith("cuda") else cap
        return cap // chunk * chunk or cap
    if not 1 <= rows <= cap:
        raise ValueError(f"--collect-coalesce-rows must be 0 (off), auto (-1) or 1..{cap} (the evaluator's "
                         f"capacity at these settings), got {rows}")
    return rows


def _validate_shared_evaluator(settings: CollectSettings) -> None:
    if settings.collect_evaluator not in COLLECT_EVALUATORS:
        raise ValueError(f"collect_evaluator must be one of {COLLECT_EVALUATORS}, got {settings.collect_evaluator!r}")
    rows, wait_ms = settings.collect_coalesce_rows, settings.collect_coalesce_wait_ms
    if type(rows) is not int:
        raise ValueError(f"collect_coalesce_rows must be an integer, got {rows!r}")
    if type(wait_ms) not in (int, float) or not math.isfinite(wait_ms) or wait_ms < 0:
        raise ValueError(f"collect_coalesce_wait_ms must be a finite number >= 0, got {wait_ms!r}")
    if rows and settings.collect_evaluator != "shared":
        raise ValueError("--collect-coalesce-rows needs --collect-evaluator shared (only the shared owner sees "
                         "several processes' requests)")
    if not rows and float(wait_ms) != COLLECT_OFF_SETTINGS["collect_coalesce_wait_ms"]:
        raise ValueError("--collect-coalesce-wait-ms needs --collect-coalesce-rows: without coalescing nothing waits")
    if settings.collect_evaluator != "shared":
        return
    if settings.collect_devices and len(settings.collect_devices) > 1:
        raise ValueError("--collect-evaluator shared runs one owner on one device: pass at most one --collect-devices")
    if settings.sf_opponent_one_in is not None:
        raise ValueError("--collect-evaluator shared does not run the Stockfish-opponent blocks yet; use per-process")
    if rows and int(settings.collect_procs) < 2:
        raise ValueError("--collect-coalesce-rows needs --collect-procs 2 or more: one search process has at most one "
                         "request outstanding, so there is nothing to merge")
    realised_collect_coalesce_rows(settings)


def _validate_drop_unread(settings: CollectSettings) -> None:
    if type(settings.drop_unread) is not bool:
        raise ValueError(f"drop_unread must be true or false, got {settings.drop_unread!r}")
    if settings.drop_unread and settings.carry_games:
        raise ValueError("--drop-unread with --carry-games is refused: a carried game is saved with every ply's record whole")
    if settings.drop_unread and settings.collect_evaluator != "per-process":
        raise ValueError("--drop-unread has only been tried with --collect-evaluator per-process")


def _validate_forward_form(settings: CollectSettings) -> None:
    if settings.forward_form not in compiled_forward.FORMS:
        raise ValueError(f"forward_form must be one of {compiled_forward.FORMS}, got {settings.forward_form!r}")
    if type(settings.forward_helpers) is not bool:
        raise ValueError(f"forward_helpers must be true or false, got {settings.forward_helpers!r}")
    if type(settings.packed_input) is not bool:
        raise ValueError(f"packed_input must be true or false, got {settings.packed_input!r}")
    if settings.forward_form == compiled_forward.MODULE:
        if settings.packed_input:
            raise ValueError("--packed-input is unpacked inside the compiled forward: it needs a compiled --forward-form")
        if not settings.forward_helpers:
            raise ValueError("--no-forward-helpers is about the helpers that compile: it needs a compiled --forward-form")
        return
    form = f"--forward-form {settings.forward_form}"
    if not settings.search_heads_only:
        raise ValueError(f"{form} computes the two outputs a search reads: it needs --search-heads-only")
    if settings.collect_evaluator != "per-process":
        raise ValueError(f"{form} has only been measured with --collect-evaluator per-process")
    if realised_eval_chunk_rows(settings) > compiled_forward.SIZES[-1]:
        raise ValueError(f"{form} has programs for up to {compiled_forward.SIZES[-1]} rows, --eval-chunk-rows asks for "
                         f"{settings.eval_chunk_rows}")


def forward_sizes(settings: CollectSettings) -> tuple[int, ...]:
    """The batch sizes that the compiled forward needs at these settings."""
    return compiled_forward.sizes_for(min(realised_eval_chunk_rows(settings), realised_eval_max_batch(settings)))


def _verify_opponent_binary(settings: CollectSettings) -> None:
    if settings.sf_opponent_one_in:
        path = shutil.which(settings.sf_path)
        if path is None or sha256_file(Path(path)) != settings.sf_opponent_sha256:
            raise ValueError("mixed Stockfish binary missing, not executable, or SHA-256 mismatch")


def validate_settings(settings: CollectSettings) -> None:
    """Every refusal a collect would raise from its settings alone, raised up front.

    The loop driver calls this BEFORE pinning run_config.json, so a refused
    setting is never pinned (dropping it again would need --allow-config-change).
    """
    one_in = settings.sf_opponent_one_in
    if not settings.sf_labels and int(settings.sf_nodes) != 1:
        # With no label, --sf-nodes only sizes the ply-cap terminal query (5x), whose threshold no answer can pass:
        # a value other than the default would be recorded and pinned and change nothing.
        raise ValueError(f"--sf-nodes {settings.sf_nodes} with --no-sf-labels is refused: without labels the node "
                         "budget reaches nothing that changes a game or a row")
    if parse_short_value_horizons(settings.short_value_horizons) and one_in == 1:
        raise ValueError("short_value_horizons with --sf-opponent-one-in 1 is refused: every game has Stockfish "
                         "plies, which carry no search value, so no row would get a short-term value target")
    if one_in is not None:
        if type(one_in) is not int or one_in < 1:
            raise ValueError("--sf-opponent-one-in must be an integer >= 1")
        if not settings.syzygy:
            raise ValueError("Stockfish opponent mode requires Syzygy")
        group = 2 * one_in
        if settings.collect_procs < 1 or settings.games < 1 or settings.games % (group * settings.collect_procs):
            raise ValueError(f"Stockfish opponent mode requires a positive multiple of {group} games per collect "
                             f"process (2N for N={one_in}), got {settings.games} games / {settings.collect_procs} processes")
        regret = settings.sf_opponent_regret
        if regret is None or not math.isfinite(regret) or not 0.0 <= regret <= 1.0:
            raise ValueError("Stockfish opponent mode requires --sf-opponent-regret in [0, 1]")
        if settings.sf_opponent_nodes <= 1 or settings.sf_opponent_multipv < 2 or settings.sf_opponent_workers < 1:
            raise ValueError("mixed Stockfish requires >1 node, >=2 MultiPV and >=1 CPU worker")
        if settings.sf_opponent_block_games < 2 or settings.sf_opponent_block_games % 2:
            raise ValueError("--sf-opponent-block-games must be positive and even (paired Stockfish colors)")
        if settings.sf_opponent_no_train_rows and settings.sf_opponent_value_rows:
            raise ValueError("--sf-opponent-no-train-rows and --sf-opponent-value-rows are mutually exclusive")
        _verify_opponent_binary(settings)
    elif (settings.sf_opponent_regret is not None or settings.sf_opponent_sha256 is not None
          or settings.sf_opponent_multipv != 4 or settings.sf_opponent_workers != 1
          or settings.sf_opponent_nodes != 5000 or settings.sf_opponent_value_rows or settings.sf_opponent_no_train_rows
          or settings.sf_opponent_pid or settings.sf_opponent_block_games != DEFAULT_BLOCK_GAMES):
        raise ValueError("Stockfish opponent settings require --sf-opponent-one-in or --sf-opponent-half")
    if not 0.0 < settings.sf_opponent_pid_target < 1.0:
        raise ValueError("--sf-opponent-pid-target must be in (0, 1)")
    if not 0.0 < settings.sf_opponent_pid_max_step <= 0.2:
        raise ValueError("--sf-opponent-pid-max-step must be in (0, 0.2]")
    if not 0.0 < settings.sf_opponent_pid_ema_alpha <= 1.0:
        raise ValueError("--sf-opponent-pid-ema-alpha must be in (0, 1]")
    if not 0.0 < settings.sf_opponent_pid_emergency_ease_step <= 0.2:
        raise ValueError("--sf-opponent-pid-emergency-ease-step must be in (0, 0.2]")
    if not settings.sf_opponent_pid and (
        settings.sf_opponent_pid_nodes or settings.sf_opponent_pid_target != 0.50
        or any(getattr(settings, key) != default for key, default in SF_OPPONENT_PID_TUNING_DEFAULTS.items())
    ):
        raise ValueError("Stockfish PID settings require --sf-opponent-pid")
    _validate_book_mix(settings.book_mix)
    if settings.opening_sampling not in OPENING_SAMPLING:
        raise ValueError(f"opening_sampling must be one of {OPENING_SAMPLING}")
    validate_draw_rule(settings.draw_rule)
    if settings.draw_rule != DRAW_RULE_THREEFOLD and settings.syzygy is None:
        raise ValueError(f"--draw-rule {settings.draw_rule} needs --syzygy (the strict route): without it the "
                         "native board ends games on the genuine threefold / clock-100 rule only")
    if settings.repetition_draw not in ("any_twofold", "in_tree_twofold"):
        raise ValueError(f"repetition_draw must be any_twofold or in_tree_twofold, got {settings.repetition_draw!r}")
    if not 0.0 < float(settings.q_spread_floor) <= 2.0:
        raise ValueError(f"q_spread_floor must be in (0, 2], got {settings.q_spread_floor!r}")
    if type(settings.gumbel_target_batch) is not int or not 0 <= settings.gumbel_target_batch <= MAX_GUMBEL_TARGET_BATCH:
        raise ValueError(f"gumbel_target_batch must be an integer in 0..{MAX_GUMBEL_TARGET_BATCH}, got "
                         f"{settings.gumbel_target_batch!r}")
    _validate_interior_rule(settings)
    _validate_drop_unread(settings)
    if type(settings.gumbel_per_board_rounds) is not bool:
        raise ValueError(f"gumbel_per_board_rounds must be a bool, got {settings.gumbel_per_board_rounds!r}")
    if settings.gumbel_per_board_rounds and settings.gumbel_target_batch != 1:
        raise ValueError("gumbel_per_board_rounds needs gumbel_target_batch 1 (a board's rounds advance after every "
                         f"evaluated visit), got {settings.gumbel_target_batch!r}")
    if (type(settings.gumbel_leaf_cache_entries) is not int
            or not 0 <= settings.gumbel_leaf_cache_entries <= MAX_GUMBEL_LEAF_CACHE_ENTRIES):
        raise ValueError(f"gumbel_leaf_cache_entries must be an integer in 0..{MAX_GUMBEL_LEAF_CACHE_ENTRIES}, got "
                         f"{settings.gumbel_leaf_cache_entries!r}")
    from chess_anti_engine.selfplay.resign import DEFAULT_RESIGN_FALSE_MAX, validate_resign_options

    validate_resign_options(threshold=settings.resign_threshold, consecutive=settings.resign_consecutive,
                            min_ply=settings.resign_min_ply, playthrough=settings.resign_playthrough)
    false_max = float(settings.resign_false_max)
    if settings.resign_threshold is None and false_max != DEFAULT_RESIGN_FALSE_MAX:
        raise ValueError("resign_false_max is set but resign is off (resign_threshold is None): it would be ignored")
    if not (math.isfinite(false_max) and 0.0 < false_max <= 1.0):
        raise ValueError(f"resign_false_max must be in (0, 1], got {settings.resign_false_max!r}")
    if settings.carry_games:
        if settings.tree_reuse or one_in is not None:
            raise ValueError("carry_games needs tree_reuse off (a search tree is not carried) and no Stockfish opponent")
        if int(settings.games) % max(1, int(settings.collect_procs)):
            raise ValueError(f"carry_games needs the same number of games in each collect process: {settings.games} "
                             f"games / {settings.collect_procs} processes")
    validate_start_settings(settings)
    if not 1 <= int(settings.collect_procs) <= int(settings.games):
        raise ValueError(f"--collect-procs {settings.collect_procs} must be between 1 and --games {settings.games}")
    if str(settings.device).startswith("cuda"):
        realised_eval_max_batch(settings)  # a leaf-dropping evaluator cap
        realised_eval_chunk_rows(settings)
    validate_collect_devices(settings)
    _validate_shared_evaluator(settings)
    _validate_forward_form(settings)


def validate_collect_devices(settings: CollectSettings) -> None:
    """Refuse a ``--collect-devices`` list that would not be used exactly as written.

    Every entry must parse as a torch device of ``device``'s type (``device``
    decides bf16 autocast for the whole run, so a CPU run cannot collect on a
    GPU or the reverse), a CUDA entry must name its index (``cuda`` alone is
    whatever device a process happens to make current), a CPU entry is exactly
    ``cpu`` (so a CPU list is at most that one entry), no entry may repeat,
    and every listed device must receive at least one process (K >= devices):
    a listed device that plays nothing would be accepted and silently unused."""
    devices = tuple(settings.collect_devices)
    if not devices:
        return
    import torch

    want = str(settings.device).split(":", 1)[0]
    for d in devices:
        try:
            parsed = torch.device(d)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"--collect-devices: {d!r} is not a device ({exc})") from None
        if parsed.type != want:
            raise ValueError(f"--collect-devices: {d!r} is not a {want!r} device like --device {settings.device!r} "
                             "(--device decides bf16 autocast for collect and train)")
        index = cast("int | None", parsed.index)  # typed int by torch's stubs; None when unindexed
        if parsed.type == "cuda" and index is None:
            raise ValueError(f"--collect-devices: {d!r} must name its index (cuda:N)")
        if parsed.type == "cpu" and index is not None:
            # torch.load cannot restore a checkpoint to "cpu:N"; the process would die loading its model.
            raise ValueError(f"--collect-devices: {d!r}: the CPU is the one device 'cpu'")
    if len(set(devices)) != len(devices):
        raise ValueError(f"--collect-devices {','.join(devices)} lists a device twice")
    if int(settings.collect_procs) < len(devices):
        raise ValueError(f"--collect-procs {settings.collect_procs} is below the {len(devices)} --collect-devices: "
                         "a listed device would play nothing")


def proc_device(settings: CollectSettings, proc: int) -> str:
    """The device collect process ``proc`` plays on: round-robin over
    ``collect_devices``, else ``device``."""
    devices = tuple(settings.collect_devices)
    return str(devices[int(proc) % len(devices)]) if devices else str(settings.device)


def procs_per_device(settings: CollectSettings) -> dict[str, int]:
    """{device: number of collect processes on it}, in first-use order."""
    return dict(Counter(proc_device(settings, p) for p in range(int(settings.collect_procs))))


def _evaluator(model: Any, settings: CollectSettings) -> Any:
    """The collect's evaluator. On CUDA it always replays CUDA graphs of its own
    eager dense forward (the one fast path; outputs measured bitwise identical
    to the eager forward, PR #1414). Off CUDA graphs cannot run: play_batch
    builds an eager LocalModelEvaluator. Either way the realised mode is
    recorded (``evaluator_graph_record``). A compiled net is given its batch
    sizes: its graphs record the compiled programs, and off CUDA it needs this
    evaluator too, because only it rounds a batch up to one of them."""
    cuda = str(settings.device).startswith("cuda")
    sizes = None if settings.forward_form == compiled_forward.MODULE else forward_sizes(settings)
    if not cuda and sizes is None:
        return None  # play_batch builds an eager LocalModelEvaluator on CPU
    from chess_anti_engine.inference import DirectGPUEvaluator

    evaluator = DirectGPUEvaluator(model, device=settings.device, max_batch=realised_eval_max_batch(settings),
                                   use_amp=True, amp_dtype="bfloat16", n_slots=1, input_bf16=False,
                                   legal_bf16=False, pad_to_compiled_buckets=False,
                                   cuda_graphs=cuda, cuda_graph_max_rows=COLLECT_CUDA_GRAPH_MAX_ROWS, compiled_sizes=sizes,
                                   forward_chunk_rows=realised_eval_chunk_rows(settings) if sizes is None
                                   else min(realised_eval_chunk_rows(settings), sizes[-1]))
    if settings.drop_unread:
        evaluator.check_graphs_every(GRAPH_CHECK_EVERY)
    return evaluator


def evaluator_graph_record(evaluator: Any) -> dict[str, Any]:
    """What the evaluator REALISED: graphs on/off and its replay/fallback counters."""
    max_batch = getattr(evaluator, "_max_batch", None)
    graphs = bool(getattr(evaluator, "cuda_graphs", False))
    return {"cuda_graphs": graphs,
            # realised evaluator mode: graphs on CUDA; eager only where graphs cannot run (CPU)
            "evaluator_mode": "cuda_graphs" if graphs else ("eager_cpu" if evaluator is None else "eager"),
            "cuda_graph_stats": getattr(evaluator, "cuda_graph_stats", None),
            # read off the evaluator the search consumed (None on CPU: no cap)
            "eval_max_batch_realised": None if max_batch is None else int(max_batch),
            # read off the same evaluator: its forward bound (no network forward ran more rows; None = unbounded)
            "eval_chunk_rows_realised": getattr(evaluator, "forward_chunk_rows", None)}


PLAN = "plan.json"
PROCS_DIR = "procs"
PROC_DONE = "done.json"
PAUSED_ACK = "PAUSED"
# A finished process's statistics of its own shards (_bank_row_stats). Only a saved computation: never required.
ROW_STATS = "row_stats.json"
#: Beside the manifest of a collect that was sealed while its processes were still ending (``Leaving``): the exit code of each, 0 without exception. Until it is there the collect is
#: not to be used by anybody else, and the processes may still hold the card.
PLAYERS_ENDED = "players_ended.json"
#: The same of processes that stay for the next generation (players_ahead.Crew): what each held when it said that it is idle. They are there after that and hold the card, so
#: this is another file: nobody who waits for the others' ends may take it for that.
PLAYERS_IDLE = "players_idle.json"
#: The manifest of such a collect, when a process ended with an error after all: it is no seal any more, and nothing asks for it to be put back.
PLAYERS_FAILED = "manifest.players_failed.json"
#: How often a job that waits for its players' ends names those that it still waits for.
SAYS_EVERY_S = 60.0
# The unfinished games a collect process leaves (carry_games), and where the seal links them: CARRIED/<process>.npz.
CARRIED_GAMES = "carried.npz"
CARRIED = "carried"
RESUMES = "resumes.json"
# Per process: one line per network turn, written BEFORE that turn's moves are
# applied, listing every moving game's (dole index, ply, move, full flag, stream
# state before / after). Compacted to the uncommitted games at every shard
# commit; on a resume it forces the in-flight games' journaled plies.
JOURNAL = "journal.jsonl"
# Written instead of done.json by a process that drained on <run>/STOP.
DRAINED = "drained.json"
# In procs/, written by a shared collect's evaluator owner whose network changed while it served: no row of that
# attempt may be kept (_set_changed_network_aside). It moves aside with the rows, in the same rename.
NETWORK_CHANGED = "network_changed.json"
# In a collect started whole by --redo over an attempt a resume could not replay:
# where that attempt was moved (a dated sibling of the collect dir) and why.
MOVED_ASIDE = "moved_aside.json"
# A sealed collect redone by the stage's --redo keeps its manifest under this name in the copy moved aside.
UNSEALED_MANIFEST = "manifest.unsealed.json"
# <collect>.<kind><UTC>: game data set aside, never deleted -- an attempt --redo moved (damaged, replaced),
# a damaged process directory moved whole (discarded_<UTC>_pNN), an attempt refused at the seal (refused).
ASIDE_KINDS = ("damaged_", "replaced_", "discarded_", "refused_")
ASIDE_NOTE = "aside.json"  # inside an aside the collect wrote during an attempt: its reason


class CollectUnreplayable(ValueError):
    """An unsealed collect attempt holds damage a resume cannot replay; the
    message names the file and the command that collects the generation whole."""


class CollectUnreadable(CollectUnreplayable):
    """A file of an unsealed attempt exists but cannot be read (permissions, an I/O error): not damage, so the
    resume refuses with nothing touched; the message names the file and the error."""


# A path that is not there is damage (replayed); any other read error refuses (``_read_damage``).
_MISSING = (FileNotFoundError, NotADirectoryError, IsADirectoryError)
_MISSING_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EISDIR})
# Errors of the code, not of a file: they propagate, so a bug never moves a healthy process aside to be replayed.
# Content that has the wrong shape must raise TypeError / KeyError / ValueError, never one of these: the sites
# check a record's kind (``_as``) before calling a method of it. The one exception is a LOADER parsing a shard's
# bytes (``np.load`` of a meta file, the legacy ``open_shard_arrays`` validation): fed malformed bytes it may
# raise any type (zarr raises AttributeError for a ``.zarray`` that is not an object), so at those calls
# (``loader=True``) every error but a read error is damage.
_PROGRAMMING_ERRORS = (NameError, AttributeError, ImportError, AssertionError)  # UnboundLocalError is a NameError
# What a refusal says about the attempt, by where it is raised (``_read_damage``'s ``refused``).
REFUSED_BEFORE_PLAY = ("nothing was moved, deleted or replayed. Fix its cause (permissions, the disk) and rerun "
                       "the same command")
REFUSED_AT_SEAL = ("every process finished and its output was merged, but the generation is NOT sealed (no "
                   "manifest.json); nothing was moved or deleted. Fix its cause (permissions, the disk) and rerun the "
                   "same command: the finished processes are kept and the collect seals")


def _read_damage(exc: BaseException, path: Path, failed: str = "does not load", *,
                 refused: str = REFUSED_BEFORE_PLAY, loader: bool = False) -> str:
    """THE rule for any exception raised while reading, parsing or verifying a file of an unsealed attempt; every
    such site catches ``Exception`` and hands it here, never a narrower ``except`` of its own.

    ``exc`` and its whole ``__cause__`` / ``__context__`` chain are walked: a link that is an ``OSError`` with an
    errno other than a missing path's (ENOENT, ENOTDIR, EISDIR) -- EACCES, EIO, EMFILE, ENOMEM, also when a
    library re-raised it as its own error -- says nothing about the bytes, so ``CollectUnreadable`` is raised
    before anything is moved or replayed. Anything else is DAMAGE and its reason, naming the file, is returned:
    a missing path, an errno-less ``OSError``, ``ValueError`` (``UnicodeDecodeError``, ``JSONDecodeError``),
    ``KeyError``, ``TypeError``, ``EOFError``, ``zipfile.BadZipFile``, any library error. That is safe because
    damage is a rename and a replay, never a delete. A ``CollectUnreadable`` already raised by an inner site,
    ``MemoryError`` and programming errors (``_PROGRAMMING_ERRORS``: ``NameError``, ``UnboundLocalError``,
    ``AttributeError``, ``ImportError``, ``AssertionError``) propagate untouched; ``KeyboardInterrupt`` /
    ``SystemExit`` are not ``Exception``s and are never caught -- except at a loader call (``loader=True``), where
    a programming-error type is the loader's verdict on malformed bytes and is damage. ``refused`` says what the
    refusal leaves behind (``REFUSED_BEFORE_PLAY``, or ``REFUSED_AT_SEAL`` from the seal's readers)."""
    if (isinstance(exc, (CollectUnreadable, MemoryError)) or not isinstance(exc, Exception)
            or (not loader and isinstance(exc, _PROGRAMMING_ERRORS))):
        raise exc
    seen: set[int] = set()
    chain: list[BaseException | None] = [exc]
    while chain:
        link = chain.pop()
        if link is None or id(link) in seen:
            continue
        seen.add(id(link))
        if isinstance(link, OSError) and link.errno is not None and link.errno not in _MISSING_ERRNOS:
            code = errno.errorcode.get(link.errno, str(link.errno))
            raise CollectUnreadable(
                f"{link.filename or path}: cannot be read ({code}: {link.strerror or link}). A read error is not "
                f"damage: {refused}") from exc
        chain += [link.__cause__, link.__context__]
    if isinstance(exc, OSError):
        where = exc.filename or path
        if isinstance(exc, _MISSING) or exc.errno in _MISSING_ERRNOS:
            return f"{where}: missing ({type(exc).__name__})"
        return f"{where}: does not load ({type(exc).__name__}: {exc})"
    return f"{path}: {failed} ({type(exc).__name__}: {exc})"


class CollectDrained(Exception):
    """The collect stopped dealing on ``<run>/STOP``, let its in-flight games
    finish and exited unsealed; a rerun continues at the next dole index."""
# Peak VRAM per collect process (MiB), refit after forward chunking (PR #1511).
#
# CHUNKED FIT (the measured domain): K = 3 processes x 128 games, 64 sims, chunked forwards of
# N = 512 / 1024 / 2048 rows; per process = (peak - idle) / 3 from the operator's nvidia-smi sampler,
# the largest arm at each N (operator banks chunk_meas_20261122, chunk_meas2_20261122):
#   N =  512: knob off 2,622, full-width topk 16 2,560, topk 32 2,684 (all three at head 1e3a537f6);
#             topk 32 again 2,638 at 4943adea2                                      -> 2,684
#   N = 1024: topk 32 4,291, knob off 3,867 (4943adea2)                              -> 4,291
#   N = 2048: topk 32 5,838, knob off 6,474 (4943adea2)                              -> 6,474
#   (unchunked off at fd8c0ce08, 2,048-row eager forwards: 6,476, the same point)
# Beyond 2,048 rows (model level only: --eval-chunk-rows refuses them) the knots are the unchunked
# eager points: 4,096-row forwards 9,061 (topk 16, 3 x 128, fd8c0ce08), 16,384-row forwards 28,515
# (64 sims, 1 x 512). Between knots the charge is linear; below 512 rows (graph replays) it is the
# 512 knot. The leaf-buffer reservation adds 0.02 MiB a row above the largest measured one (8,192
# rows at topk 32): one dense fp32 policy row is 4,672 x 4 B = 0.018 MiB.
#
# OUTSIDE the domain (other sims or games per process) the chunked charge is scaled by the
# unchunked line's ratio to its own value at 64 sims x 128 games (line = 48 MiB per sim + 35.52 MiB
# per board, fitted on the 2026-11-20 unchunked peaks: 16 sims x 64 / 96 / 128 = 2858 / 4321 / 4806,
# 32 sims x 128 = 6553, 64 sims x 128 / 256 = 7368 / 12085, within -8% / +9%); below that point
# (ratio < 1) the line itself is a floor, because its unchunked measurements bound a chunked run
# from above and the chunked fit was never measured there (16-sim shapes keep their measured
# charge: 8 x 64 fits, 8 x 96 is refused). Every shape outside the domain, every N between the
# knots, and any K other than 3 is marked ``extrapolated`` in the record. x 1.10 safety.
# Residuals at the fitted points (predicted / measured, safety included): 1.10-1.15 at N = 512,
# 1.10-1.23 at 1024 (1.2206 knob off), 1.10-1.23 at 2048 (1.2198 topk 32): never below 1 (the largest arm sets each knot).
_VRAM_CHUNK_KNOTS: tuple[tuple[int, float], ...] = (
    (512, 2684.0), (1024, 4291.0), (2048, 6474.0), (4096, 9061.0), (16384, 28515.0))
_VRAM_FIT_SIMS = 64
_VRAM_FIT_BOARDS = 128
_VRAM_FIT_PROCS = 3
_VRAM_FIT_ROWS = (512, 1024, 2048)  # chunk sizes measured at the fit shape
_VRAM_FIT_MAX_LEAF_ROWS = 8192      # largest measured leaf-buffer reservation (topk 32 x 2 x 128)
# (topk, root full width) of the measured arms: knob off, full width at topk 16, full width at topk 32
_VRAM_FIT_ARMS = ((16, False), (16, True), (32, True))
_VRAM_MIB_PER_RESERVED_ROW = 0.02
_VRAM_MIB_PER_SIM = 48.0
_VRAM_MIB_PER_BOARD = 35.52
_VRAM_SAFETY = 1.10
# Usable fraction of the card's memory: 8 x 96 at 16 sims peaked at 31,048 MiB
# (95% of the 5090) and ran 22% slower than 6 x 96 at 25,926 MiB (80%), which ran
# at full speed. Refuse above 83% of total (27.0 GiB on the 5090), never at 100%.
VRAM_USABLE_FRACTION = 0.83

# One player of the scratch line with the compiled forward, a second measured domain beside the fit above, which
# charges it about three times what it takes. Measured in the clock of 2026-12-24 (docs/experiments/2026-12-24-player-count.md):
# five whole collects of 6 players x 128 games at 100 / 16 searches with lean16_compiled. nvidia-smi's memory.used of the
# whole card, read every 2.1 s (92 to 116 readings a collect), peaked at 9,809 MiB, 3,425 with no player: 1,064 a
# player. A peak between two readings is not seen and the allocator's own was not recorded, hence x 1.5. The programs are
# compiled before the players start, by one process (1,184 MiB above the idle card). Every limit below is one of that
# measurement, and one step outside any of them has the charge above; only the players may be up to 8, marked extrapolated.
_COMPILED_PLAYER_MIB = 1064.0
_COMPILED_PLAYER_MARGIN = 1.5
_COMPILED_PLAYER_PROCS = 6          # measured
_COMPILED_PLAYER_MAX_PROCS = 8
_COMPILED_PLAYER_SIMS = 100
_COMPILED_PLAYER_BOARDS = 128
_COMPILED_PLAYER_FORWARD_ROWS = 512
_COMPILED_PLAYER_LEAF_ROWS = 4096
_COMPILED_PLAYER_PARAMETERS = 16_001_237  # s256x8, by unique storage
_COMPILED_PLAYER_ARCH: dict[str, Any] = {
    "kind": "transformer", "embed_dim": 256, "embed_dim_by_layer": None, "num_layers": 8, "num_heads": 8, "ffn_mult": 1.5,
    "ffn_mult_by_layer": None, "use_smolgen": True, "smolgen_mode": "per_layer", "policy_encoding": "lc0_1858",
    "input_extra_features": "v2_threats"}

# Default (collect processes, games per process) on CUDA when neither flag is
# given, by --sims: the first row whose max_sims >= sims. Measured 2026-11-20
# (docs/simple_rl_loop.md, "Collect processes"): at 16 sims 8 x 64 forwards
# 9,689 rows/s (0.88 of the ~11k forward ceiling, 1.85M training rows/h, 22.9 GB)
# against 7,113 (0.65) at 3 x 128; at 64 sims 3 x 128 reaches 9,487 (0.86, 22.1
# GB). 32 sims has no K >= 6 measurement yet, so it keeps 3 x 128 (8,679, 0.79).
# Both values are pinned in run_config like explicit flags.
CUDA_COLLECT_SHAPES: tuple[tuple[int | None, int, int], ...] = (
    (16, 8, 64),
    (None, 3, 128),
)
CPU_COLLECT_SHAPE = (1, 64)  # one process, the long-standing --concurrency default


class PauseGate:
    """Cooperative pause of one collect process: ``play_batch``'s ``pause_fn``.

    True while ``<run>/PAUSE`` or any ``--pause-marker`` exists. ``play_batch``
    checks it once per step (one network turn of every in-flight game) and,
    while it holds, schedules no search, forward or Stockfish work and keeps
    every in-flight game in memory; it continues exactly where it stopped once
    the marker is gone. Nothing on that path has a wall-clock deadline (the
    engine read timeout applies only inside a search, and searches already
    submitted finish on the pool's own threads), so a pause may last any time.
    While holding, ``<proc_dir>/PAUSED`` exists (the acknowledgement), and every
    interval is recorded so throughput can exclude it. ``STOP`` is not a pause:
    the driver honours it at the next stage boundary.
    """

    def __init__(self, run_dir: Path, markers: tuple[str, ...], ack: Path,
                 check_owner: Callable[[], None] | None = None) -> None:
        from chess_anti_engine.simple_rl.common import PAUSE_FILE

        self._paths = [Path(run_dir) / PAUSE_FILE, *(Path(m).expanduser() for m in markers)]
        self._ack = ack
        # A shared collect's worker: raises once its evaluator owner has gone (also while paused).
        self._check_owner = check_owner
        self._since: float | None = None
        self.intervals: list[tuple[float, float]] = []

    def __call__(self) -> bool:
        if self._check_owner is not None:
            self._check_owner()
        held = any(p.exists() or p.is_symlink() for p in self._paths)
        now = time.time()
        if held and self._since is None:
            self._since = now
            self._ack.write_text(f"{now}\n")
        elif not held and self._since is not None:
            self.intervals.append((self._since, now))
            self._since = None
            self._ack.unlink(missing_ok=True)
        return held

    def wait(self) -> None:
        """Hold before any GPU work starts (model load, graph capture)."""
        while self():
            time.sleep(0.25)

    @property
    def paused_seconds(self) -> float:
        return float(sum(b - a for a, b in self.intervals))


def default_collect_shape(device: str, sims: int) -> tuple[int, int]:
    """(collect processes, games per process) when the flags are not given."""
    if not str(device).startswith("cuda"):
        return CPU_COLLECT_SHAPE
    for max_sims, procs, games in CUDA_COLLECT_SHAPES:
        if max_sims is None or int(sims) <= max_sims:
            return procs, games
    raise AssertionError("CUDA_COLLECT_SHAPES must end with a catch-all row")


def proc_seed(settings: CollectSettings, generation: int, proc: int) -> int:
    """Seed of collect process ``proc``. K = 1 keeps the one-process seed every
    earlier collect used, so a K = 1 collect is byte-identical to one made before
    collect processes existed."""
    if int(settings.collect_procs) == 1:
        return seed_for(settings.seed, "collect", generation)
    return seed_for(settings.seed, "collect", generation, "proc", int(proc), "of", int(settings.collect_procs))


def proc_openings(openings: list[dict[str, Any]], proc: int, procs: int) -> list[dict[str, Any]]:
    """Process ``proc``'s disjoint share of the generation's opening list."""
    return openings[int(proc)::int(procs)]


def _chunk_mib(forward_rows: int) -> float:
    """Per-process MiB at the fit shape for forwards of ``forward_rows`` rows (linear between knots)."""
    knots = _VRAM_CHUNK_KNOTS
    r = max(int(forward_rows), knots[0][0])
    for (r0, m0), (r1, m1) in itertools.pairwise(knots):
        if r <= r1:
            return m0 + (m1 - m0) * (r - r0) / (r1 - r0)
    (r0, m0), (r1, m1) = knots[-2], knots[-1]
    return m1 + (m1 - m0) * (r - r1) / (r1 - r0)


def vram_detail(sims: int, boards: int, forward_rows: int, leaf_rows: int) -> dict[str, Any]:
    """Every term of ONE collect process's charge (MiB, before the safety factor), and why it is
    outside the measured fit. Takes the forward rows directly so shapes that ``--eval-chunk-rows`` no
    longer allows can still be checked against the model (the refit's must-refuse cases)."""
    line = _VRAM_MIB_PER_SIM * int(sims) + _VRAM_MIB_PER_BOARD * int(boards)
    ratio = line / (_VRAM_MIB_PER_SIM * _VRAM_FIT_SIMS + _VRAM_MIB_PER_BOARD * _VRAM_FIT_BOARDS)
    knot = _chunk_mib(forward_rows)
    reserved = _VRAM_MIB_PER_RESERVED_ROW * max(0, int(leaf_rows) - _VRAM_FIT_MAX_LEAF_ROWS)
    mib = knot * ratio + reserved
    if ratio < 1:
        mib = max(mib, line)
    why = []
    if (int(sims), int(boards)) != (_VRAM_FIT_SIMS, _VRAM_FIT_BOARDS):
        why.append(f"{sims} sims x {boards} games per process (fit: {_VRAM_FIT_SIMS} x {_VRAM_FIT_BOARDS})")
    if int(forward_rows) not in _VRAM_FIT_ROWS:
        why.append(f"forwards of {forward_rows} rows (measured: {', '.join(map(str, _VRAM_FIT_ROWS))})")
    if int(leaf_rows) > _VRAM_FIT_MAX_LEAF_ROWS:
        why.append(f"a {leaf_rows}-row leaf buffer (measured up to {_VRAM_FIT_MAX_LEAF_ROWS})")
    return {"knot_mib": knot, "line_mib": line, "line_ratio": ratio, "line_floor_applied": ratio < 1 and line > knot * ratio + reserved,
            "forward_rows": int(forward_rows), "leaf_rows": int(leaf_rows), "reserved_row_mib": reserved,
            "per_proc_mib": mib, "safety": _VRAM_SAFETY, "why": why}


def vram_per_proc_mib(sims: int, boards: int, forward_rows: int, leaf_rows: int) -> tuple[float, list[str]]:
    """(charged MiB of ONE collect process before the safety factor, why it is outside the fit)."""
    d = vram_detail(sims, boards, forward_rows, leaf_rows)
    return d["per_proc_mib"], d["why"]


def vram_settings_detail(settings: CollectSettings) -> dict[str, Any]:
    """``vram_detail`` at these settings, plus the K and arm checks and the total (GiB, safety included)."""
    boards = max(1, min(int(settings.concurrency), int(settings.games)))
    leaf_rows = realised_eval_max_batch(settings)
    forward_rows = min(leaf_rows, realised_eval_chunk_rows(settings))
    d = vram_detail(int(settings.sims), boards, forward_rows, leaf_rows)
    arm = (int(settings.topk), bool(settings.root_full_width))
    if arm not in _VRAM_FIT_ARMS:
        d["why"].append(f"topk {arm[0]}{' full width' if arm[1] else ''} (measured arms: topk 16 off, topk 16 and 32 "
                        "full width)")
    if int(settings.collect_procs) != _VRAM_FIT_PROCS:
        d["why"].append(f"--collect-procs {settings.collect_procs} (fit: {_VRAM_FIT_PROCS})")
    d["need_gib"] = _VRAM_SAFETY * d["per_proc_mib"] * int(settings.collect_procs) / 1024.0
    return d


def vram_charge(settings: CollectSettings) -> tuple[float, list[str]]:
    """(conservative peak VRAM of ``collect_procs`` processes in GiB, why it is extrapolated)."""
    d = vram_settings_detail(settings)
    return d["need_gib"], d["why"]


def _parameters(state: dict[str, Any]) -> int:
    """How many parameters a checkpoint's model has: tensors that share their storage (the tied Smolgen weight) count once."""
    return sum({t.untyped_storage().data_ptr(): int(t.numel()) for t in state.values()}.values())


def compiled_players(settings: CollectSettings, checkpoint: Path) -> bool:
    """Whether these are the players whose memory was measured with the compiled forward (``_COMPILED_PLAYER_MIB``): the
    same net by shape and parameter count, forward, chunks and search arm, and no more games, searches or players."""
    if not (settings.forward_form == "lean16_compiled" and settings.collect_evaluator == "per-process" and not settings.collect_devices
            and settings.search_heads_only and (int(settings.topk), bool(settings.root_full_width)) == (16, False)
            and max(int(settings.sims), int(settings.fast_sims)) <= _COMPILED_PLAYER_SIMS
            and int(settings.concurrency) <= _COMPILED_PLAYER_BOARDS
            and int(settings.collect_procs) <= _COMPILED_PLAYER_MAX_PROCS
            and realised_eval_chunk_rows(settings) == _COMPILED_PLAYER_FORWARD_ROWS
            and realised_eval_max_batch(settings) <= _COMPILED_PLAYER_LEAF_ROWS):
        return False
    import torch

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    arch = payload.get("arch") or {}
    return ({k: arch.get(k, "absent") for k in _COMPILED_PLAYER_ARCH} == _COMPILED_PLAYER_ARCH
            and _parameters(payload["model"]) == _COMPILED_PLAYER_PARAMETERS)


def vram_need_gib(settings: CollectSettings) -> float:
    """Conservative peak VRAM of ``collect_procs`` processes at these settings (GiB)."""
    return vram_charge(settings)[0]


def _nvidia_smi_target(index: int) -> str | None:
    """The nvidia-smi selector (an index or a ``GPU-`` UUID) for torch's ``cuda:index``,
    or None when it cannot be named unambiguously.

    torch numbers the devices ``CUDA_VISIBLE_DEVICES`` leaves visible, in
    ``CUDA_DEVICE_ORDER`` (default FASTEST_FIRST); nvidia-smi numbers every card
    in PCI bus order. A visible-devices entry is mapped through; a MIG or
    otherwise unrecognised entry is not."""
    import os

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(index)
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if index >= len(entries):
        return None
    entry = entries[index]
    return entry if entry.isdigit() or entry.startswith("GPU-") else None


def _gpu_memory(settings: CollectSettings, *, in_driver: bool | None = None) -> tuple[int, int, str]:
    """(free, total) bytes of the collect's device, and which instrument read them.

    With K > 1 the driver plays nothing on the GPU, so it asks nvidia-smi rather
    than ``torch.cuda.mem_get_info``: that call would create a CUDA context in
    the DRIVER that lives for the whole collect, outside the VRAM model. K = 1
    plays in the driver, which needs the context anyway. nvidia-smi is used only
    when it can name torch's device unambiguously (a UUID, a single card, or
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``); otherwise, and when it fails, torch reads
    it and the source says so. ``in_driver`` (default: K == 1) says whether the
    collect plays in the driver; a per-device check of a multi-device collect
    passes False, since its processes are children even where one device
    carries a single process."""
    import os

    import torch

    device = torch.device(settings.device)
    if in_driver is None:
        in_driver = int(settings.collect_procs) == 1
    if not in_driver:
        import subprocess

        target = _nvidia_smi_target(device.index or 0)  # "cuda" alone means the current (first) device
        try:
            if target is None:
                raise ValueError("device not nameable for nvidia-smi")
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 check=True, timeout=30).stdout
            cards = [[c.strip() for c in ln.split(",")] for ln in out.strip().splitlines() if ln.strip()]
            pci_order = os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
            if target.startswith("GPU-"):
                (card,) = [c for c in cards if c[1] == target]
            elif len(cards) == 1 or pci_order:
                (card,) = [c for c in cards if c[0] == target]
            else:
                raise ValueError("several cards and torch's order is not PCI bus order")
            return int(float(card[2]) * 2**20), int(float(card[3]) * 2**20), "nvidia-smi"
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass  # no usable nvidia-smi reading: fall back to torch (and its context)
    free, total = torch.cuda.mem_get_info(device)
    return int(free), int(total), "torch"


def _compiled_charge(settings: CollectSettings) -> dict[str, float]:
    """What ``compiled_players`` are charged: MiB a player, the margin, and GiB for all of them."""
    return {"per_proc_mib": _COMPILED_PLAYER_MIB, "safety": _COMPILED_PLAYER_MARGIN,
            "need_gib": _COMPILED_PLAYER_MARGIN * _COMPILED_PLAYER_MIB * int(settings.collect_procs) / 1024.0}


def players_charge(settings: CollectSettings, checkpoint: Path) -> dict[str, float]:
    """What ``check_vram`` charges these players of this net, for a caller that has no card to read: ``per_proc_mib`` a player, the
    margin on it (``safety``), and ``need_gib`` for all of them with the margin."""
    d = (_compiled_charge if compiled_players(settings, checkpoint) else vram_settings_detail)(settings)
    return {k: float(d[k]) for k in ("per_proc_mib", "safety", "need_gib")}


def players_need_gib(settings: CollectSettings, checkpoint: Path) -> float:
    """The GPU memory that ``check_vram`` asks for these players of this net, for a caller that has no card to read."""
    return players_charge(settings, checkpoint)["need_gib"]


def check_vram(settings: CollectSettings, checkpoint: Path | None = None, *, loaded: bool = False,
               playing: bool = False) -> dict[str, Any] | None:
    """Refuse before any work when K processes would not fit in usable GPU memory.

    Usable = min(free, VRAM_USABLE_FRACTION x total): past ~83% of the card the
    collect slows down instead of failing (measured). K is pinned (it sets every
    process's RNG stream), so it is never stepped down silently: the refusal names
    the value that would fit.

    ``checkpoint``: the net the players will load. Where it and the settings are the measured ones
    (``compiled_players``), each player is charged what was measured, with a margin, on top of what the card
    holds at this moment, whoever holds it. ``loaded``: these players are on the card already (players_ahead.py), so only
    the margin is asked for. ``playing``: they compute already. Then there is nothing to refuse, and the card is not
    asked: at work it may answer only when they have ended.

    With ``collect_devices`` each listed device is checked for the processes
    ``proc_device`` puts on it, and the record is ``{"devices": {device:
    record}}``; without it the record is the one-device record unchanged."""
    if not str(settings.device).startswith("cuda"):
        return None
    if playing:
        return {"loaded": True, "not_asked": "these players play already"}
    if settings.collect_devices:
        k = int(settings.collect_procs)
        return {"devices": {
            d: _check_vram_one(replace(settings, device=d, collect_procs=n, collect_devices=()),
                               in_driver=k == 1, device_note=f" on {d} ({n} of {k} processes)")
            for d, n in procs_per_device(settings).items()}}
    return _check_vram_one(settings, compiled=checkpoint is not None and compiled_players(settings, checkpoint), loaded=loaded)


def _check_vram_one(settings: CollectSettings, *, in_driver: bool | None = None,
                    device_note: str = "", compiled: bool = False, loaded: bool = False) -> dict[str, Any]:
    """``check_vram`` for the ``collect_procs`` processes sharing ``device``."""
    free, total, source = _gpu_memory(settings, in_driver=in_driver)
    usable = min(free, VRAM_USABLE_FRACTION * total) / 2**30
    detail = vram_settings_detail(settings)
    fit, charge = "chunked fit (3 x 128 games, 64 sims, 512 / 1024 / 2048-row forwards)", {}
    if compiled:
        # what is on the card now stays there beside the players, so it comes off the usable part and not off the whole card
        usable = (VRAM_USABLE_FRACTION * total - (total - free)) / 2**30
        k = int(settings.collect_procs)
        fit = f"compiled players ({_COMPILED_PLAYER_PROCS} x {_COMPILED_PLAYER_BOARDS} games, {_COMPILED_PLAYER_SIMS} sims)"
        detail.update(_compiled_charge(settings),
                      why=[f"--collect-procs {k} (measured: {_COMPILED_PLAYER_PROCS})"] if k != _COMPILED_PLAYER_PROCS else [])
        charge = {"charge": "compiled_players", "used_gib": (total - free) / 2**30}
        if loaded:  # what was measured is in use, by them
            detail["need_gib"] *= 1 - 1 / _COMPILED_PLAYER_MARGIN
            charge["loaded"] = True
    need, why = detail["need_gib"], detail["why"]
    extrapolated = bool(why)
    record = {"free_gib": free / 2**30, "total_gib": total / 2**30, "usable_gib": usable, "need_gib": need,
              "collect_procs": int(settings.collect_procs), "source": source, "extrapolated": extrapolated,
              "extrapolated_because": why,
              # every term of the per-process charge (MiB, before the x safety factor), for the manifest
              **{k: detail[k] for k in ("knot_mib", "line_mib", "line_ratio", "line_floor_applied", "forward_rows",
                                        "leaf_rows", "reserved_row_mib", "per_proc_mib", "safety")},
              **charge}
    if extrapolated:
        print(f"[simple_rl] GPU memory check: {need:.1f} GiB is EXTRAPOLATED, outside the measured {fit}: {'; '.join(why)}",
              flush=True)
    if need > usable:
        per = need / int(settings.collect_procs)
        fit = int(usable // per)
        what = f"--collect-procs {fit}" if not device_note else f"a --collect-procs that puts at most {fit} on each device"
        advice = (f"pass {what} explicitly (a pinned run also needs --allow-config-change: K "
                  "sets the RNG streams)" if fit >= 1 else
                  f"no process count fits at --concurrency {settings.concurrency}: lower --concurrency")
        raise ValueError(
            f"--collect-procs {settings.collect_procs}{device_note} x --concurrency {settings.concurrency} at --sims "
            f"{settings.sims} needs about {need:.1f} GiB of GPU memory ({per:.1f} GiB per process, fitted peak x "
            f"{detail['safety']}{', extrapolated' if extrapolated else ''}), but only {usable:.1f} GiB is usable: {free / 2**30:.1f} of {total / 2**30:.1f} GiB "
            f"free, and the measured usable limit is ~{VRAM_USABLE_FRACTION:.0%} of the card (31.0 GB of 32 ran "
            f"22% slower than 25.9 GB). Free the GPU, lower --concurrency, or {advice}")
    return record


def check_shared_vram(settings: CollectSettings) -> dict[str, Any] | None:
    """``check_vram`` for a shared collect: ONE evaluator process (the owner) on the device, whatever
    ``collect_procs``; the search workers hold no CUDA context. Read with nvidia-smi where it can name the device,
    so the driver opens no context either."""
    if not str(settings.device).startswith("cuda"):
        return None
    owner = replace(settings, device=proc_device(settings, 0), collect_procs=1, collect_devices=())
    return {**_check_vram_one(owner, in_driver=False, device_note=" (the shared collect owner)"),
            "collect_evaluator": "shared", "search_processes": int(settings.collect_procs)}


@dataclass(frozen=True)
class ProcSpec:
    """Everything one collect process needs; picklable for a spawned child."""

    proc: int
    gen_dir: str
    generation: int
    checkpoint: str
    starts_path: str
    settings: CollectSettings
    openings: tuple[dict[str, Any], ...]
    seed: int
    sf_factory: Any
    torch_threads: int
    run_dir: str
    pause_markers: tuple[str, ...]
    parent_pid: int
    block: int | None = None
    game_indices: tuple[int, ...] = ()
    game_rng_offset: int = 0
    # carry_games: how many games this process finishes, and the unfinished ones it starts with (a
    # ``games_carried_in`` entry; None: none).
    finish: int | None = None
    carried_in: dict[str, Any] | None = None

    @property
    def proc_dir(self) -> Path:
        root = Path(self.gen_dir) / PROCS_DIR
        if self.block is not None:
            root = root / f"block_{self.block:04d}"
        return root / f"{self.proc:02d}"


def code_identity() -> dict[str, Any]:
    """The code a collect runs: the git commit plus a digest of every source and
    compiled-extension file of the package (which also covers an uncommitted
    edit or a rebuilt .so that the commit alone would not show)."""
    import chess_anti_engine
    from chess_anti_engine.simple_rl.common import git_identity

    root = Path(chess_anti_engine.__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".so", ".c", ".h") and p.is_file()):
        h.update(str(path.relative_to(root)).encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return {"git_sha": git_identity()["sha"], "package_sha256": h.hexdigest()}


# Settings that say where the processes run, not which games they play.
PLAN_EXEMPT_SETTINGS = frozenset({"collect_devices",
                                  # stats.json's false-resign WARNING bound only.
                                  "resign_false_max"})


def _plan(settings: CollectSettings, generation: int, checkpoint: Path, openings: list[dict[str, Any]],
          cursor_before: dict[str, Any] | None) -> dict[str, Any]:
    """What an interrupted collect must match for its finished processes (and a
    killed process's committed games) to be kept. The code identity is part of
    it: a deploy between a kill and its resume redoes the collect whole instead
    of mixing games played by two versions. ``collect_devices`` is NOT part of it:
    placement does not change which games a process plays, so a resume on
    another device list keeps every finished game and runs the rest on the new
    assignment (each process records where it ran)."""
    k = int(settings.collect_procs)
    identity = {key: v for key, v in settings.recorded_settings().items() if key not in PLAN_EXEMPT_SETTINGS}
    return {"generation": int(generation), "collect_procs": k, "checkpoint_sha256": sha256_file(checkpoint),
            "code": code_identity(),
            "settings": json.loads(json.dumps(identity, default=str)),
            "opening_cursor_before": cursor_before,
            "procs": [{"proc": p, "seed": proc_seed(settings, generation, p),
                       "opening_ids": [row["id"] for row in proc_openings(openings, p, k)]} for p in range(k)]}


def refuse_draw_rule_change(old_plan: dict[str, Any], settings: CollectSettings) -> None:
    """Refuse to resume an interrupted collect under a different game-end rule.

    Any differing plan is refused without --redo; this names the remedy for the
    draw rule specifically, since a resume that silently picked up the new
    default must neither mix rules nor discard the games already played. A plan written
    before the field played the claimable rule on the strict route and the
    genuine threefold on the native one (``recorded_collect_draw_rule``)."""
    was = recorded_collect_draw_rule(old_plan.get("settings") or {})
    if was != settings.draw_rule:
        raise ValueError(f"the interrupted collect was played under --draw-rule {was}, this resume asks for "
                         f"--draw-rule {settings.draw_rule}: pass --draw-rule {was} to finish it, or collect it anew "
                         "under the new rule with the collect stage's --redo")


def _proc_done(spec: ProcSpec) -> dict[str, Any] | None:
    """The finished record of a process whose output is all on disk and verified (``_proc_state``)."""
    return _spec_state(spec)[1]


def _spec_state(spec: ProcSpec, cached: tuple[str, dict[str, Any] | None, str | None] | None = None,
                ) -> tuple[str, dict[str, Any] | None, str | None]:
    """Check a verified record against its worker assignment before deciding to keep it."""
    state = _proc_state(spec.proc_dir) if cached is None else cached
    _, done, _ = state
    if done is not None and done.get("search_heads_only_realised", False) is not spec.settings.search_heads_only:
        return "damaged", None, f"{spec.proc_dir / PROC_DONE}: disagrees with --search-heads-only"
    if done is not None and done.get("forward_form_realised", compiled_forward.MODULE) != spec.settings.forward_form:
        return "damaged", None, f"{spec.proc_dir / PROC_DONE}: disagrees with --forward-form"
    if done is not None and done.get("forward_helpers_realised", True) is not spec.settings.forward_helpers:
        return "damaged", None, f"{spec.proc_dir / PROC_DONE}: disagrees with --no-forward-helpers"
    if done is not None and done.get("packed_input_realised", False) is not spec.settings.packed_input:
        return "damaged", None, f"{spec.proc_dir / PROC_DONE}: disagrees with --packed-input"
    if done is not None and ("unread_dropped" in done) is not spec.settings.drop_unread:
        return "damaged", None, f"{spec.proc_dir / PROC_DONE}: disagrees with --drop-unread"
    if spec.settings.carry_games:
        if state[0] == "ordinary":  # it keeps no journal: which games finish depends on every ply before
            return "damaged", None, f"{spec.proc_dir}: killed while carrying games, so it is played again whole"
        if done is not None:
            try:
                same = sha256_file(spec.proc_dir / CARRIED_GAMES) == done["carried"]["left_sha256"]
            except Exception as exc:  # missing: damage, played again whole; unreadable: refused (_read_damage)
                return "damaged", None, _read_damage(exc, spec.proc_dir / CARRIED_GAMES)
            if not same:
                return "damaged", None, f"{spec.proc_dir / CARRIED_GAMES}: sha256 differs from done.json's"
    return state


def _proc_state(proc_dir: Path) -> tuple[str, dict[str, Any] | None, str | None]:
    """THE predicate separating the process directories a resume can find: (state, done record, damage).

    - ``"absent"``: no directory; the process starts fresh.
    - ``"finished"``: done.json parses, games.jsonl hashes to its digest, every shard is committed and verifies
      against its commit record (``_committed_shards``), and any games.jsonl line after the last record is a
      game that kept no row. Kept whole, not played again.
    - ``"ordinary"``: an ordinary killed (or drained) process: no done.json, and every commit record from
      shard 0 up to the highest one present exists and verifies. What follows the last record is the kill's
      uncommitted tail (shard files with no record above it, games.jsonl lines past it): the repair deletes it,
      exactly as before this check existed, and the journal replays those games.
    - ``"damaged"``: anything else -- a commit record that does not verify (a missing, zero-length or changed
      file under it), a missing record below the highest one present, a done.json that does not parse or
      disagrees with the disk. ``collect_generation`` moves the directory aside whole (``_rename_aside``) and
      the process is played again whole from its openings; nothing in it is repaired, classified or deleted.

    Every read is classified by ``_read_damage``: a file that exists but cannot be read raises
    ``CollectUnreadable``; any other failure is damage."""
    try:  # an unreadable procs/ raises EACCES here: it refuses like any other read error
        if not proc_dir.exists():
            return "absent", None, None
    except Exception as exc:
        return "damaged", None, _read_damage(exc, proc_dir)
    shards = proc_dir / "shards"
    kept, kept_lines, lines, damage = _committed_shards(proc_dir)
    if damage is not None:
        return "damaged", None, damage
    try:
        records = sorted(int(p.name.split(".")[0].split("_")[1]) for p in shards.glob("shard_*.commit.json"))
    except Exception as exc:
        return "damaged", None, _read_damage(exc, shards, "holds a commit record whose name does not parse")
    if records and records[-1] >= kept:  # a record above a missing one: the prefix has a hole
        return "damaged", None, (f"{_commit_path(shards, kept)}: missing, below the commit record of shard "
                                 f"{records[-1]}")
    path = proc_dir / PROC_DONE
    if not path.is_file():
        return "ordinary", None, None
    try:
        done = json.loads(path.read_text())
        n_shards, games_sha = int(done["shards"]), str(done["games_sha256"])
    except Exception as exc:
        return "damaged", None, _read_damage(exc, path, "does not parse")
    on_disk = len(list(shards.glob("shard_*.zarr")))
    if on_disk != n_shards or kept != n_shards:
        return "damaged", None, (f"{path}: records {n_shards} shard(s); {on_disk} on disk, {kept} committed "
                                 "and verified")
    try:
        games_ok = sha256_file(proc_dir / GAMES) == games_sha
    except Exception as exc:
        return "damaged", None, _read_damage(exc, proc_dir / GAMES)
    if not games_ok:
        return "damaged", None, f"{proc_dir / GAMES}: sha256 differs from done.json's"
    # Lines after the last commit are games that kept no row (a flush with nothing
    # buffered writes no shard); done.json's games digest covers them.
    try:
        late = [ln for ln in lines[kept_lines:] if int(_as(dict, json.loads(ln)).get("rows", 0))]
    except Exception as exc:  # covered by done.json's digest, yet not a game
        return "damaged", None, _read_damage(exc, proc_dir / GAMES,
                                             "a line after the last commit record does not parse")
    if late:
        return "damaged", None, (f"{proc_dir / GAMES}: {len(late)} game(s) with rows after the last commit "
                                 f"record (line {kept_lines + 1} on)")
    try:
        _kept_record_check(done, int(proc_dir.name))
    except Exception as exc:
        return "damaged", None, _read_damage(exc, path, "does not hold what the seal reads")
    # Its counts against what the directory holds (games.jsonl, which done.json's digest covers): a wrong value
    # of the right kind made the seal fail "incomplete generation" on every rerun, or went silently into the
    # manifest. Damage: the replay plays the same games (each draws from its own (seed, dole index) stream).
    try:
        held_rows = sum(int(_as(dict, json.loads(ln)).get("rows", 0)) for ln in lines)
    except Exception as exc:
        return "damaged", None, _read_damage(exc, proc_dir / GAMES, "has a line that does not parse")
    try:
        games, rows = int(done["games"]), int(done["rows"])
    except Exception as exc:
        return "damaged", None, _read_damage(exc, path, "does not parse")
    if games != len(lines) or rows != held_rows:
        return "damaged", None, (f"{path}: records {games} game(s) and {rows} row(s); "
                                 f"{proc_dir / GAMES} holds {len(lines)} and {held_rows}")
    return "finished", done, None


def _commit_path(shards: Path, index: int) -> Path:
    return shards / f"shard_{index:05d}.commit.json"


def _shard_meta_path(shards: Path, index: int) -> Path:
    return shards / f"shard_{index:05d}.meta.npz"


def _holds(kind: type) -> Callable[[Any], None]:
    def check(value: Any) -> None:
        if not isinstance(value, kind):
            raise TypeError(f"holds a {type(value).__name__}, not a {kind.__name__}")
    return check


def _as(kind: type, value: Any) -> Any:
    """``value`` if it is a ``kind``, else a TypeError (damage): content of the wrong kind must never reach a method
    call, whose AttributeError is a programming error (``_PROGRAMMING_ERRORS``)."""
    _holds(kind)(value)
    return value


def _plan_shape(plan: Any) -> None:
    """A plan the resume can compare and whose draw rule it can read (``refuse_draw_rule_change``)."""
    settings = _as(dict, plan).get("settings")
    if settings is not None:
        recorded_collect_draw_rule(_as(dict, settings))


# What each JSON record's reader takes from it (``_record_damage``): a record that parses but lacks it is damage.
_RECORD_SHAPE: dict[str, Callable[[Any], object]] = {
    "plan.json": _plan_shape, "moved_aside.json": lambda m: [_move_entry(x) for x in _as(list, m)],
    # the child copies it into done.json's "resumes", whose kept_games the seal reads (_records_tally)
    "resumes.json": lambda r: [int(_as(dict, x)["kept_games"]) for x in _as(list, r)],
    "drained.json": lambda d: int(d["dealt"]),  # _repair_proc_dir: drained["dealt"]
}


def _record_damage(path: Path) -> str | None:
    """Why a JSON record an interrupted collect cannot rebuild does not read, parse or hold what its reader takes
    from it (``_RECORD_SHAPE``), or None. Classified by ``_read_damage``: an unreadable file refuses."""
    try:
        value = json.loads(path.read_text())
        _RECORD_SHAPE.get(path.name, lambda _v: None)(value)
    except Exception as exc:
        return _read_damage(exc, path, "does not parse")
    return None


def _unreplayable(gen_dir: Path,
                  states: dict[Path, tuple[str, dict[str, Any] | None, str | None]] | None = None) -> str | None:
    """The first damage in an unsealed attempt that a resume cannot replay, naming the file, or None: an
    unparsable ``plan.json``, and in every ORDINARY killed process directory (``_proc_state``; a damaged one is
    moved aside and played again whole, so its records are not read), an unparsable resume history or drain
    record, or a complete journal line that does not parse (the journal forces the moves of the games in
    flight at a kill; a torn LAST line is the normal end of a kill and is not read). Every process's state is
    stored in ``states`` so the caller does not verify it twice."""
    try:  # an unreadable collect directory raises EACCES at the first probe: it refuses
        has_plan = (gen_dir / PLAN).is_file()
    except Exception as exc:
        return _read_damage(exc, gen_dir / PLAN)
    if has_plan and (why := _record_damage(gen_dir / PLAN)):
        return why
    procs = gen_dir / PROCS_DIR
    try:  # listed, not globbed: a glob of an unreadable procs/ is silently empty
        names = sorted(n for n in os.listdir(procs) if len(n) == 2 and n.isdigit()) if procs.is_dir() else []
    except Exception as exc:
        return _read_damage(exc, procs)
    for proc_dir in (procs / n for n in names):
        state = _proc_state(proc_dir)
        if states is not None:
            states[proc_dir] = state
        if state[0] != "ordinary":
            continue
        for name in (RESUMES, DRAINED):
            if (proc_dir / name).is_file() and (why := _record_damage(proc_dir / name)):
                return why
        try:
            _read_journal(proc_dir / JOURNAL)
        except Exception as exc:
            return (f"{_read_damage(exc, proc_dir / JOURNAL, 'does not parse')} (the games in flight at the kill "
                    f"cannot be replayed as they were played; removing {JOURNAL} makes a resume replay them from "
                    "their openings instead)")
    return None


def _seed_mismatch(gen_dir: Path, states: dict[Path, tuple[str, dict[str, Any] | None, str | None]]) -> str | None:
    """A finished process whose done.json records another seed than its attempt's plan.json gives it, naming the
    file, or None. (Against the attempt's OWN plan: a plan that differs from this collect's is the plan check's
    business.) Its games may not be the plan's sample, and which side is wrong cannot be told from the disk: a
    replay would silently change the sample, so it is refused like damage a resume cannot replay (``--redo``
    collects the generation whole)."""
    plan_path = gen_dir / PLAN
    try:
        plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
        seeds = {int(e["proc"]): int(e["seed"]) for e in _as(dict, plan).get("procs", [])}
    except Exception as exc:
        return _read_damage(exc, plan_path, "does not parse")
    for proc_dir, (state, record, _) in sorted(states.items()):
        p = int(proc_dir.name)
        if state == "finished" and record is not None and p in seeds and int(record["seed"]) != seeds[p]:
            return (f"{proc_dir / PROC_DONE}: records seed {record['seed']!r}, but {PLAN} gives collect process {p} "
                    f"seed {seeds[p]}; its games may not be the plan's sample")
    return None


def _utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _aside_dir(gen_dir: Path, kind: str) -> tuple[Path, str]:
    """A new dated sibling ``<collect>.<kind>_<UTC>[-N]`` (not yet created) and its stamp."""
    stamp = _utc_stamp()
    dst = next(d for n in itertools.count()
               if not (d := gen_dir.with_name(f"{gen_dir.name}.{kind}_{stamp}" + (f"-{n}" if n else ""))).exists())
    return dst, stamp


def _earlier_moves(gen_dir: Path, refused: str = REFUSED_BEFORE_PLAY) -> list[dict[str, Any]]:
    """The moves recorded by an attempt (its ``moved_aside.json``, or a sealed collect's manifest), read
    tolerantly: a damaged record is itself recorded, never a reason to leave the attempt in place. A record that
    cannot be read refuses (``_read_damage``), before anything is moved."""
    for name, pick in ((MOVED_ASIDE, lambda x: x), (UNSEALED_MANIFEST, lambda x: _as(dict, x).get("moved_aside", []))):
        path = gen_dir / name
        if path.is_file():
            try:
                return [_move_entry(m) for m in pick(json.loads(path.read_text()))]
            except Exception as exc:
                return [{"earlier_record_unreadable": name,
                         "why": _read_damage(exc, path, "does not parse", refused=refused)}]
    return []


def _move_entry(m: Any) -> dict[str, Any]:
    """One recorded move; its ``moved_to`` (a directory name the seal matches against the asides) must be a
    string -- a list there crashed the seal's sweep (``_unrecorded_asides``) on every rerun."""
    entry = dict(m)
    if "moved_to" in entry:
        _as(str, entry["moved_to"])
    return entry


def _move_aside(gen_dir: Path, reason: str, kind: str) -> dict[str, Any]:
    """Move an unsealed attempt (or a sealed collect being redone) to a new dated sibling
    ``<collect>.<kind>_<UTC>[-N]`` -- never deleted -- and return the record of it, with the moved attempt's
    own earlier moves first (``_earlier_moves``)."""
    dst, stamp = _aside_dir(gen_dir, kind)
    earlier = _earlier_moves(gen_dir)
    gen_dir.rename(dst)
    fsync_path(dst.parent)
    return {"moved_aside": [*earlier, {"moved_to": dst.name, "reason": reason, "utc": stamp}]}


def _rename_aside(src: Path, gen_dir: Path, kind: str, reason: str, tag: str = "") -> str:
    """Move ``src`` (a process directory, or ``procs/``) whole to a new sibling of the collect,
    ``<collect>.<kind>_<UTC><tag>[-N]``, in ONE rename on one filesystem -- never deleted -- and only then
    write the reason into it (``aside.json``; the seal lists an aside without one as ``unrecorded``). A kill
    before the rename leaves ``src`` untouched; after it, the aside is whole. Returns the aside's name."""
    stamp = _utc_stamp()
    dst = gen_dir.with_name(f"{gen_dir.name}.{kind}_{stamp}{tag}")
    for n in itertools.count(1):
        if not dst.exists():
            try:
                os.rename(src, dst)
                break
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):  # else taken since the check: next suffix
                    raise
        dst = gen_dir.with_name(f"{gen_dir.name}.{kind}_{stamp}{tag}-{n}")
    fsync_path(dst.parent)
    fsync_path(src.parent)
    write_json_atomic(dst / ASIDE_NOTE, {"reason": reason, "utc": stamp, "from": str(src.relative_to(gen_dir))})
    return dst.name


def _set_changed_network_aside(gen_dir: Path, generation: int, *, detected: bool = False) -> str | None:
    """Move ``procs/`` whole to a refused aside when its shared evaluator owner found that its network had changed
    while it served (``detected``: the driver saw the owner's exit code; else the owner's NETWORK_CHANGED record,
    which outlives a killed driver). Leaf caches bound to the old network answered rows of every process, finished
    ones included, and no reader could tell which: the generation is played again whole. None: nothing to refuse."""
    procs = gen_dir / PROCS_DIR
    if not procs.is_dir() or not (detected or (procs / NETWORK_CHANGED).is_file()):
        return None
    return _rename_aside(procs, gen_dir, "refused", f"generation {generation}: the shared evaluator owner's network "
                                                    "changed while it served")


def _unrecorded_asides(gen_dir: Path, recorded: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Asides beside ``gen_dir`` that its record lacks: directories moved aside during the attempt (their reason
    is in their ``aside.json``), or one whose record a crash lost (a kill between the rename and the record)."""
    names = {r.get("moved_to") for r in recorded}
    out = []
    for d in sorted(gen_dir.parent.glob(f"{gen_dir.name}.*_*")):
        if not d.is_dir() or d.name in names or not d.name.split(".", 1)[1].startswith(ASIDE_KINDS):
            continue
        try:
            note = json.loads((d / ASIDE_NOTE).read_text())
            out.append({"moved_to": d.name, "reason": str(note["reason"]), "utc": note.get("utc")})
        except Exception as exc:  # damage: listed as unrecorded; an unreadable note refuses (_read_damage)
            why = _read_damage(exc, d / ASIDE_NOTE, "does not parse", refused=REFUSED_AT_SEAL)
            out.append({"moved_to": d.name, "reason": f"unrecorded: a crash between the move and its record ({why})",
                        "utc": None})
    return out


def _write_shard_meta(path: Path, arrays: dict[str, Any]) -> None:
    np.savez(path, **arrays)  # not atomic: a torn file has no commit record and is discarded on resume


def _make_durable(root: Path, paths: Sequence[Path]) -> str:
    """Put every byte of ``paths`` (files or directory trees) and their directory
    entries on disk before a record that commits them is written.

    A shard's commit record is fsynced (write_json_atomic); its zarr store and
    meta file were not, so a machine hang could keep the record and lose what it
    commits (2026-12-07: every file of a committed shard zero-length). One
    ``syncfs`` of the filesystem holding ``root`` does it in one journal commit
    (Linux; measured 0.2-0.3 s for a production 2,973-file / 31 MB shard).
    Elsewhere every file and directory is fsynced (31 s for the same shard).
    Returns which was used."""
    import ctypes

    try:
        syncfs = ctypes.CDLL(None, use_errno=True).syncfs
    except (OSError, AttributeError):
        syncfs = None
    if syncfs is not None:
        fd = os.open(root, os.O_RDONLY)
        try:
            rc = syncfs(fd)
        finally:
            os.close(fd)
        if rc == 0:
            return "syncfs"
    dirs: set[Path] = set()
    for path in paths:
        tree = [path] if path.is_file() else [*path.rglob("*"), path]
        for q in tree:
            fsync_path(q)
            dirs.add(q.parent)
    for d in dirs:
        fsync_path(d)
    return "fsync"


def _shard_damage(shards: Path, index: int, rec: dict[str, Any]) -> str | None:
    """Why committed shard ``index`` does not verify against its commit record, or None.

    A record written by the current writer carries the sha256 of the zarr store
    (``sha256_tree``) and of the meta file, taken by the writer before the record
    made them durable: both must match. An older record has no digest; its store
    must then load with full content validation (``open_shard_arrays``, eager:
    the producer seal plus every chunk decoded), the strongest check that record
    allows."""
    zarr_path = shards / f"shard_{index:05d}.zarr"
    meta_path = _shard_meta_path(shards, index)
    if "zarr_sha256" in rec or "meta_sha256" in rec:
        try:
            meta_ok = sha256_file(meta_path) == rec.get("meta_sha256")
        except Exception as exc:
            return _read_damage(exc, meta_path)
        if not meta_ok:
            return f"{meta_path}: sha256 differs from its commit record"
        try:
            zarr_ok = sha256_tree(zarr_path) == rec.get("zarr_sha256")
        except Exception as exc:
            return _read_damage(exc, zarr_path)
        if not zarr_ok:
            empty = sorted(str(q.relative_to(zarr_path)) for q in zarr_path.rglob("*")
                           if q.is_file() and q.stat().st_size == 0)
            return (f"{zarr_path}: content sha256 differs from its commit record"
                    + (f" ({len(empty)} zero-length file(s), e.g. {empty[:3]})" if empty else ""))
        return None
    from chess_anti_engine.replay.shard import open_shard_arrays

    try:
        with np.load(meta_path) as meta:  # every member: a stored zip's CRC is checked only on a full read
            for name in meta.files:
                meta[name]
    except Exception as exc:  # damage (replayed) unless a read error is in the chain (refuses)
        return _read_damage(exc, meta_path, loader=True)
    try:
        with open_shard_arrays(zarr_path, lazy=False, validate=True):
            pass
    except Exception as exc:  # the producer seal re-raises an unreadable .zattrs as ValueError: the chain decides
        return _read_damage(exc, zarr_path, loader=True)
    return None


def _committed_prefix(proc_dir: Path) -> tuple[int, int, list[str]]:
    """The shards and games.jsonl lines a killed process may keep (``_committed_shards``)."""
    kept_shards, kept_lines, lines, _ = _committed_shards(proc_dir)
    return kept_shards, kept_lines, lines[:kept_lines]


def _committed_shards(proc_dir: Path) -> tuple[int, int, list[str], str | None]:
    """The shards and games.jsonl lines a killed process may keep.

    A shard is committed once its ``.commit.json`` (written atomically, LAST,
    after the zarr store and the meta file are durable) exists and still agrees
    with the disk: it parses, the meta file loads with the recorded row count,
    the first ``games_lines`` lines of games.jsonl hash to the recorded digest,
    and the shard's content verifies (``_shard_damage``). Shards hold whole
    games and games.jsonl lines are written before the flush that commits their
    rows, so the committed lines are exactly the games whose rows are all in
    committed shards. Committed shards are a contiguous prefix; the first that
    fails ends it. Returns (shards kept, lines kept, every complete games.jsonl
    line, None) -- or, when the prefix ended at a commit record that does not
    verify, the reason naming the file as the last element."""
    shards = proc_dir / "shards"
    games = proc_dir / GAMES
    try:
        raw = games.read_bytes() if games.is_file() else b""
    except Exception as exc:
        return 0, 0, [], _read_damage(exc, games)
    complete = raw[: raw.rfind(b"\n") + 1]  # a torn last line is never committed
    lines = complete.decode(errors="replace").splitlines(keepends=True)
    kept_shards, kept_lines = 0, 0
    while True:
        try:  # the record's existence too: an unreadable shards/ must refuse, not escape
            if not (commit := _commit_path(shards, kept_shards)).is_file():
                break
            damage = _commit_damage(shards, kept_shards, commit, games, lines, kept_lines)
        except Exception as exc:  # a missing file of the shard ends the prefix; any other read error refuses
            damage = _read_damage(exc, shards / f"shard_{kept_shards:05d}")
        if isinstance(damage, str):
            return kept_shards, kept_lines, lines, damage
        kept_shards, kept_lines = kept_shards + 1, damage
    return kept_shards, kept_lines, lines, None


def _commit_damage(shards: Path, index: int, commit: Path, games: Path, lines: list[str],
                   kept_lines: int) -> str | int:
    """Why shard ``index``'s commit record does not verify (naming the file), else the games.jsonl line count
    it commits. See ``_committed_shards``."""
    meta_path = _shard_meta_path(shards, index)
    try:
        rec = json.loads(commit.read_text())
        n, want_rows, want_sha = int(rec["games_lines"]), int(rec["rows"]), str(rec["games_sha256"])
    except Exception as exc:
        return _read_damage(exc, commit, "does not parse")
    try:
        with np.load(meta_path) as meta:
            rows = len(meta["game_id"])
    except Exception as exc:
        return _read_damage(exc, meta_path, loader=True)
    prefix = "".join(lines[:n]).encode()
    if rows != want_rows:
        return f"{meta_path}: {rows} rows, its commit record says {want_rows}"
    if n > len(lines) or n < kept_lines or hashlib.sha256(prefix).hexdigest() != want_sha:
        return f"{games}: its first {n} lines differ from {commit.name}'s digest"
    if not (shards / f"shard_{index:05d}.zarr").is_dir():
        return f"{shards / f'shard_{index:05d}.zarr'}: missing"
    return _shard_damage(shards, index, rec) or n


def _read_journal(path: Path) -> list[dict[str, Any]]:
    """Every entry of the complete journal lines (a torn last line, the only
    damage a kill leaves on an append-only file, is not read). A complete line
    that does not parse, or an entry without the game, ply and move its readers
    take, is an error (raised from the original, so ``_read_damage`` can see a
    read error in the chain)."""
    raw = path.read_bytes() if path.is_file() else b""
    out: list[dict[str, Any]] = []
    for n, line in enumerate(raw[: raw.rfind(b"\n") + 1].decode().splitlines()):
        try:
            entries = json.loads(line)
            _ = [int(e[key]) for e in entries for key in ("i", "p", "m")]
        except Exception as exc:
            raise ValueError(f"{path}: journal line {n + 1} is corrupt ({type(exc).__name__}: {exc})") from exc
        out.extend(entries)
    return out


def _uci_moves(start_fen: str, actions: Any, final_fen: str) -> list[str]:
    """A game's played moves as UCI, replayed from its start position (the
    write-only move-list record: games.jsonl keeps both this and the action ids).
    Refuses a list that does not reach the game's final position."""
    from chess_anti_engine.moves.encode import (
        ActionDecodeError,
        checked_action_id,
        index_to_move_strict,
        move_to_index,
    )

    board = chess.Board(start_fen)
    out = []
    for k, a in enumerate(actions):
        where = f"move {k} (ply {board.ply()})"
        try:
            index = checked_action_id(a)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"played action {a!r} at {where}: {exc}") from exc
        try:
            move = index_to_move_strict(index, board)
        except ActionDecodeError as exc:
            raise ValueError(f"played action id {index} at {where} does not decode: {exc}") from exc
        # python-chess also accepts king-to-rook castling aliases (e1h1 for
        # e1g1); those decode and re-encode to themselves, so only comparing
        # against the board's canonical UCI catches them.
        if board.uci(move) != move.uci() or move_to_index(move, board) != index:
            raise ValueError(f"played action id {index} at {where} is noncanonical for {move.uci()}")
        out.append(move.uci())
        board.push(move)
    # Compare python-chess's normal form on both sides: the C board writes an en
    # passant square whenever a capture is pseudo-legal, python-chess only when it
    # is legal (a pinned or checked capturer), so the raw strings can differ.
    if board.fen() != chess.Board(final_fen).fen():
        raise ValueError(f"played moves from {start_fen!r} reach {board.fen()!r}, not the final {final_fen!r}")
    return out


class _Journal:
    """Append-only journal writer: one line per network turn, flushed to the
    kernel before the turn's moves are applied (a SIGKILL loses no applied
    move; not fsynced, so a power loss can)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fh = path.open("a")

    def write(self, entries: list[dict[str, Any]]) -> None:
        if entries:
            self.fh.write(json.dumps(entries, separators=(",", ":")) + "\n")
            self.fh.flush()

    def flush(self) -> None:
        self.fh.flush()

    def reopen(self) -> None:
        self.fh.close()
        self.fh = self.path.open("a")

    def close(self) -> None:
        self.fh.close()


def _write_journal(path: Path, entries: list[dict[str, Any]]) -> None:
    """Replace the journal atomically with ``entries`` (one line)."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(entries, separators=(",", ":")) + "\n" if entries else "")
    tmp.replace(path)


def _repair_journal(proc_dir: Path, kept: list[dict[str, Any]], replay: set[int],
                    proc: int) -> dict[int, list[dict[str, Any]]]:
    """Check the journal against the committed games, keep only the replayed
    games' entries (rewritten atomically, so a torn tail is gone before anything
    is appended), and return them as forced prefixes by dole index.

    A journal entry of a committed game must be that game's move at that ply:
    any disagreement means the journal and the shards are not of the same games,
    and is refused rather than resolved either way."""
    path = proc_dir / JOURNAL
    entries = _read_journal(path)
    committed = {int(g["dole_index"]): g for g in kept}
    prefixes: dict[int, dict[int, dict[str, Any]]] = {}
    for e in entries:
        i, ply = int(e["i"]), int(e["p"])
        if i in committed:
            g = committed[i]
            k = ply - int(g["start_ply"])
            if not 0 <= k < len(g["moves"]) or int(g["moves"][k]) != int(e["m"]):
                raise ValueError(f"collect process {proc}: journal entry (game {i}, ply {ply}, move {e['m']}) "
                                 f"disagrees with committed game {g['game_id']}")
        elif i in replay:
            prefixes.setdefault(i, {})[ply] = e  # a later attempt's replay of the same ply wins (it is the same)
        else:
            raise ValueError(f"collect process {proc}: journal entry for game {i}, which is not one of its games")
    out = {i: [plies[p] for p in sorted(plies)] for i, plies in prefixes.items()}
    _write_journal(path, [e for i in sorted(out) for e in out[i]])
    return out


def _repair_proc_dir(spec: ProcSpec) -> dict[str, Any] | None:
    """Make a killed process's directory resumable at game granularity, ON DISK,
    before anything is appended to it.

    Keeps the committed prefix (``_committed_prefix``) and deletes everything
    else: uncommitted or torn shards, temporary zarr stores, orphaned meta or
    commit files, a stale done.json, and games.jsonl lines whose rows were never
    flushed (rewritten atomically). Returns the resume record (kept vs replayed
    openings and dole indices, the replayed share), or None for a fresh start. Idempotent: a kill
    during or after the repair repairs to the same state next time."""
    proc_dir = spec.proc_dir
    shards = proc_dir / "shards"
    if not proc_dir.exists():
        return None
    (proc_dir / PROC_DONE).unlink(missing_ok=True)  # _proc_done already refused it
    drained = json.loads((proc_dir / DRAINED).read_text()) if (proc_dir / DRAINED).is_file() else None
    (proc_dir / PAUSED_ACK).unlink(missing_ok=True)
    kept_shards, _, lines = _committed_prefix(proc_dir)
    shards.mkdir(parents=True, exist_ok=True)
    keep = {f"shard_{i:05d}{ext}" for i in range(kept_shards) for ext in (".zarr", ".meta.npz", ".commit.json")}
    discarded = sorted(p.name for p in shards.iterdir() if p.name not in keep)
    for p in shards.iterdir():
        if p.name not in keep:
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    tmp = proc_dir / f".{GAMES}.repair"
    tmp.write_text("".join(lines))
    tmp.replace(proc_dir / GAMES)
    previous = json.loads((proc_dir / RESUMES).read_text()) if (proc_dir / RESUMES).is_file() else []
    kept = [json.loads(ln) for ln in lines]
    kept_indices: set[int] = set()
    for g in kept:
        i = int(g["dole_index"])
        if not 0 <= i < len(spec.openings) or i in kept_indices or spec.openings[i]["id"] != g["opening_id"]:
            raise ValueError(f"collect process {spec.proc}: kept game {g['game_id']} claims doled opening #{i} "
                             f"({g['opening_id']!r}), which is not (or no longer) its, or is claimed twice")
        kept_indices.add(i)
    replay = [i for i in range(len(spec.openings)) if i not in kept_indices]
    prefixes = _repair_journal(proc_dir, kept, set(replay), spec.proc)
    attempt = len(previous) + 1
    # Every game draws from its own stream keyed by (process seed, dole index),
    # so a replayed opening plays the game it would have played uninterrupted
    # (up to floating-point differences of batched network outputs): which games
    # finished before the kill does not select which games the collect holds.
    record = {"attempt": attempt, "kept_games": len(kept), "kept_shards": kept_shards,
              "kept_rows": int(sum(int(g["rows"]) for g in kept)),
              "kept_opening_ids": [g["opening_id"] for g in kept],
              "replayed_opening_ids": [spec.openings[i]["id"] for i in replay],
              "replayed_dole_indices": replay, "replayed_share": len(replay) / max(len(spec.openings), 1),
              # Games in flight at the kill: their journaled plies are replayed forced.
              "journaled_games": len(prefixes), "journaled_plies": sum(len(v) for v in prefixes.values()),
              "discarded": discarded, "game_streams": "per game: (process seed, dole index)",
              # How the previous attempt ended: drained on STOP (with how many games it
              # had dealt), or killed.
              "previous_stop": "drain" if drained is not None else "kill",
              "dealt_before": None if drained is None else int(drained["dealt"])}
    write_json_atomic(proc_dir / RESUMES, [*previous, record])
    (proc_dir / DRAINED).unlink(missing_ok=True)
    return record


def _tt_counters() -> dict[str, int] | None:
    """The C search's process-cumulative transposition counters, read without a reset."""
    try:
        from chess_anti_engine.mcts import _mcts_tree
    except ImportError:
        return None
    reader = getattr(_mcts_tree, "tt_stats", None)
    return None if reader is None else {k: int(v) for k, v in reader().items()}


def _interior_counters() -> dict[str, int]:
    """The C search's process-cumulative counts of descent steps by interior rule, read without a reset
    (``_mcts_tree.interior_stats``; ext_check refuses a build without it)."""
    from chess_anti_engine.mcts import _mcts_tree

    return {k: int(v) for k, v in _mcts_tree.interior_stats().items()}
def _leaf_cache_counters() -> dict[str, int]:
    """The C search's process-cumulative leaf-cache counters (all zero while the cache is off)."""
    from chess_anti_engine.mcts.leaf_cache import counters

    return counters()


def leaf_cache_never_hit(counters: dict[str, int] | None) -> bool:
    """A process whose leaf cache was emptied more than once and never answered a leaf: the network token
    changed on (nearly) every search, typically an evaluator counter not listed in LEAF_CACHE_VOLATILE_ATTRS
    (mcts/leaf_cache.py). The cache then costs its lookups and saves nothing, without serving anything stale."""
    return bool(counters) and int(counters.get("hits", 0)) == 0 and int(counters.get("clears", 0)) > 1


def _counter_delta(before: dict[str, int] | None, after: dict[str, int] | None) -> dict[str, int] | None:
    """``after - before`` per key; null when either side is null; refused if the keys changed."""
    if before is None or after is None:
        return None
    if before.keys() != after.keys():
        raise RuntimeError(f"counter keys changed during the collect: {sorted(before)} -> {sorted(after)}")
    return {k: int(after[k]) - int(before[k]) for k in before}


def _sum_counter_records(records: list[dict[str, Any]], key: str) -> dict[str, int] | None:
    """Per-key sum of each process record's ``key``; null unless every record has it with the same keys."""
    values: list[dict[str, int]] = []
    for r in records:
        v = r.get(key)
        if v is None:
            return None
        values.append(_as(dict, v))
    if not values or len({tuple(sorted(v)) for v in values}) != 1:
        return None
    return {k: int(sum(int(v[k]) for v in values)) for k in values[0]}


def _sum_int_records(records: list[dict[str, Any]], key: str) -> int | None:
    """Sum of each process record's integer ``key``; null unless every record has it."""
    if not records or any(r.get(key) is None for r in records):
        return None
    return int(sum(int(r[key]) for r in records))


def _start_positions(openings: Sequence[dict[str, Any]]) -> list[chess.Board]:
    """The first positions of the process's own games, for the compiled forward's check."""
    from chess_anti_engine.selfplay.opening import seed_board_from_line

    boards = (seed_board_from_line(str(row["line"])) for row in openings)
    return list(itertools.islice((b for b in boards if any(b.legal_moves)), compiled_forward.CHECK_POSITIONS))


def _demand_no_helpers() -> None:
    if compiled_forward.helpers_started():
        raise compiled_forward.NotCompiled("torch has started compile helpers beside this process, against --no-forward-helpers")


def _own_network(spec: ProcSpec, search: Any, running: Any = None, fills: bool = False,
                 compared: dict[str, int] | None = None) -> tuple[Any, Any, str, dict[str, Any] | None]:
    """(the net that is searched with, its evaluator, the device its weights are on, the compiled forward's record or
    None) of a process that runs its own evaluator. A compiled forward has run at every size when this returns.
    ``running``: the evaluator of a process that has loaded ahead (players_ahead.py), whose compiled net takes this one's weights. ``fills``: this
    process makes the compiled forward's programs. Every other one that has no compile helpers ends when a program is not on disk.
    ``compared``: of a process that stays for several generations. It takes how many tensors were found to be the checkpoint's, bit by bit."""
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    settings = spec.settings
    model = load_model_from_checkpoint(Path(spec.checkpoint), device=settings.device).eval()
    model_device = check_model_device(settings.device, next(model.parameters()).device)
    if compared is not None:
        compared["file"] = compiled_forward.as_in_the_file(model, Path(spec.checkpoint))
    if settings.search_heads_only:
        from chess_anti_engine.uci.model_loader import enable_search_heads_only

        enable_search_heads_only(model, volatility=bool(search.volatility_q_scale or search.volatility_fpu))
    if settings.forward_form == compiled_forward.MODULE:
        return model, _evaluator(model, settings), model_device, None
    from chess_anti_engine.encoding.model_inputs import encode_positions_batch_for_model

    boards = _start_positions(spec.openings)
    planes = encode_positions_batch_for_model(model, boards)
    exact = compiled_forward.exact_answers(model, planes, settings.device)
    folder, alone = Path(spec.run_dir) / compiled_forward.CACHE, not (fills or settings.forward_helpers)
    if running is None:
        evaluator = _evaluator(compiled_forward.compiled(model, folder, settings.packed_input), settings)
    else:
        took = compiled_forward.takes(running, model)
        if compared is not None:
            compared["programs"] = took
            compiled_forward.counts_anew(running)
        evaluator = running
    record = compiled_forward.start(evaluator, forward_sizes(settings), boards, planes, exact, folder if alone else None)
    if alone:
        _demand_no_helpers()
    return evaluator.model, evaluator, model_device, record


def _play_proc(spec: ProcSpec, *, shared: Any = None, arch: dict[str, Any] | None = None,
               checkpoint_sha256: str | None = None, ahead: Any = None) -> dict[str, Any]:
    """Play one process's share of the generation into its own directory.

    The same code for every K: K = 1 runs it in the driver's process, K > 1 in
    spawned children. Writes ``shards/``, ``games.jsonl`` and, last,
    ``done.json`` (its counts, evaluator record and flush count).

    ``shared``: a shared collect's evaluator client (``shared_evaluator``), in a worker with no CUDA context;
    the model lives in the owner, so none is loaded here. ``arch`` and ``checkpoint_sha256`` are the driver's
    readings of the checkpoint (None: read them here). ``ahead``: what a process that started before its net existed has
    loaded (players_ahead.Loaded)."""
    import torch

    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.replay.shard import ShardMeta, samples_to_arrays, save_local_shard_arrays
    from chess_anti_engine.selfplay import play_batch

    settings = spec.settings
    proc_dir = spec.proc_dir
    # A killed process keeps its committed games and replays only the rest of
    # its openings. Each game draws from its own RNG stream keyed by (process
    # seed, dole index), so a replayed game is the one an unkilled process would
    # have played, up to floating-point differences of batched network outputs.
    resume = _repair_proc_dir(spec)
    (proc_dir / "shards").mkdir(parents=True, exist_ok=True)
    carry = _take_carried(spec) if settings.carry_games else None
    if carry is not None:  # the games it starts with take the first boards, in order: their openings lead its list
        spec = replace(spec, openings=(*(g["opening"] for g in carry.taken), *spec.openings))
    resumes = json.loads((proc_dir / RESUMES).read_text()) if resume is not None else []
    seed = spec.seed
    # (dole index, opening) of the games to play now, in doled order.
    doled = list(range(len(spec.openings))) if resume is None else [int(i) for i in resume["replayed_dole_indices"]]
    openings = [spec.openings[i] for i in doled]
    game_indices = [spec.game_indices[i] for i in doled] if spec.game_indices else doled
    rng_indices = [spec.game_rng_offset + i for i in doled]
    # The in-flight games of a killed attempt: replayed with their journaled plies forced.
    forced: dict[int, list[dict[str, Any]]] = {}
    for e in _read_journal(proc_dir / JOURNAL) if resume is not None and not settings.sf_opponent_one_in else []:
        forced.setdefault(int(e["i"]), []).append(e)
    if resume is None:
        (proc_dir / JOURNAL).unlink(missing_ok=True)
    finished: set[int] = set()
    gate = PauseGate(Path(spec.run_dir), spec.pause_markers, proc_dir / PAUSED_ACK,
                     check_owner=None if shared is None else shared.check_owner)
    # The process clock starts BEFORE the pre-load hold, so wall_seconds contains
    # every pause interval it records and active = wall - paused stays >= 0.
    t0, started_at = time.perf_counter(), time.time()
    gate.wait()
    checkpoint = Path(spec.checkpoint)
    if arch is None:
        arch = _arch(checkpoint)
    cfg = build_configs(settings, arch, Path(spec.starts_path))
    by_line = {row["line"]: row for row in spec.openings}
    generation = spec.generation

    model: Any = None
    compiled_record: dict[str, Any] | None = None
    torch.manual_seed(seed & 0xFFFFFFFF)  # seeded on both paths, as before (the shared path loads no model)
    if shared is None:
        from chess_anti_engine.mcts import leaf_cache

        stays: dict[str, Any] = {"compared": ahead.compared} if ahead is not None and ahead.plays else {}
        kept = ahead if stays and settings.gumbel_leaf_cache_entries else None
        if kept is not None:  # the answers of the net before: a process that starts now would have none
            kept.leaf_cache["held"] = leaf_cache.drop_all()
        model, evaluator, model_device, compiled_record = _own_network(spec, cfg["search"], None if ahead is None else ahead.evaluator, **stays)
        if kept is not None:
            kept.leaf_cache["left"] = leaf_cache.entries_held()
    else:
        model_device = shared.prepare().model_device  # the owner loads the model on the first worker's call
        evaluator = shared
    if takes_packed_rows(evaluator) is not settings.packed_input:  # before the first game: a later try would keep what this one played, and seal it
        raise ValueError(f"collect process {spec.proc}: --packed-input is {settings.packed_input}, but its net {'does not take' if settings.packed_input else 'takes'} them")
    stamp("collect_net_ready", generation=generation, proc=spec.proc, procs=settings.collect_procs)

    pending: dict[int, list[Any]] = {}
    buffered: list[Any] = []
    buffered_meta: list[tuple[int, int, str, bool, np.uint64]] = []
    buffered_sf_seats: list[bool] = []
    shard_index = int(resume["kept_shards"]) if resume is not None else 0
    games_kept = int(resume["kept_games"]) if resume is not None else 0
    rows_kept = int(resume["kept_rows"]) if resume is not None else 0
    games_done, rows_done = games_kept, rows_kept
    rows_by_net: dict[int, int] = {}  # carry_games: rows by the generation whose collect searched them
    from chess_anti_engine.mcts.gumbel_c import buffer_full_flushes, leaf_batch_counts, repetition_reuse_counts
    from chess_anti_engine.selfplay.network_turn import unread_counts

    unread_before = unread_counts()
    flushes_before = buffer_full_flushes()
    searches_before, leaf_batches_before = leaf_batch_counts()
    rep_before, tt_before = repetition_reuse_counts(), _tt_counters()
    interior_before = _interior_counters()
    leaf_cache_before = _leaf_cache_counters()
    packed_before = getattr(evaluator, "packed_rows_run", 0)  # the check before the first game ran some
    model_sha = checkpoint_sha256 or sha256_file(checkpoint)
    journal = _Journal(proc_dir / JOURNAL)
    from chess_anti_engine.simple_rl.common import STOP_FILE

    # This attempt's shard statistics, from the arrays as written (never read back): a shard written during play is
    # counted at once; the last one's statistics-field arrays are held and counted after done.json (_bank_row_stats).
    written_stats: dict[int, dict[str, Any] | None] = {}
    held_last: dict[int, dict[str, np.ndarray]] = {}

    # <run>/STOP during a collect = drain: deal nothing new, finish what is in flight.
    stop_file = Path(spec.run_dir) / STOP_FILE

    def flush(*, last: bool = False) -> None:
        nonlocal buffered, buffered_meta, shard_index
        if not buffered:
            return
        arrays = samples_to_arrays(buffered)
        meta = ShardMeta(run_id=f"simple_rl_gen{generation:04d}", generated_at_unix=int(time.time()),
                         model_sha256=model_sha, games=None, positions=len(buffered),
                         input_history_encoding=cfg["game"].input_history_encoding,
                         history_rep_fix=bool(cfg["game"].history_rep_fix),
                         policy_encoding=cfg["game"].policy_encoding, sf_nodes=int(settings.sf_nodes))
        shards = proc_dir / "shards"
        save_local_shard_arrays(shards / f"shard_{shard_index:05d}.zarr", arrs=arrays, meta=meta)
        _write_shard_meta(_shard_meta_path(shards, shard_index), {
            "game_id": np.asarray([m[0] for m in buffered_meta], dtype=np.int64),
            "ply_index": np.asarray([m[1] for m in buffered_meta], dtype=np.int32),
            "opening_id": np.asarray([m[2] for m in buffered_meta]),
            "tb_policy_override": np.asarray([m[3] for m in buffered_meta], dtype=np.bool_),
            "x_hash": np.asarray([m[4] for m in buffered_meta], dtype=np.uint64),
            **({"played_by_stockfish": np.asarray(buffered_sf_seats, dtype=np.bool_)}
               if settings.sf_opponent_one_in else {})})
        # Last: the commit record that lets a resume keep this shard and the
        # games.jsonl lines written so far. It records the digests of the store
        # and meta file as written, and is written only once they (and the
        # games.jsonl lines) are durable (_make_durable), so a record that
        # survives a hang never commits bytes that did not (resume verifies them).
        zarr_path, meta_path = shards / f"shard_{shard_index:05d}.zarr", _shard_meta_path(shards, shard_index)
        digests = {"zarr_sha256": sha256_tree(zarr_path), "meta_sha256": sha256_file(meta_path)}
        _make_durable(shards, [zarr_path, meta_path, proc_dir / GAMES])
        games_bytes = (proc_dir / GAMES).read_bytes()
        write_json_atomic(_commit_path(shards, shard_index), {
            "rows": len(buffered), "games_lines": games_bytes.count(b"\n"),
            "games_sha256": hashlib.sha256(games_bytes).hexdigest(), **digests})
        fsync_path(shards)  # the record's directory entry
        stats_arrays = {k: arrays[k] for k in GENERATION_STATS_KEYS if k in arrays}
        if last:
            held_last[shard_index] = stats_arrays
        else:
            written_stats[shard_index] = _written_row_stats_or_none(str(spec.proc), zarr_path, stats_arrays)
        del arrays, stats_arrays
        shard_index += 1
        # Compact the journal to the games not committed yet (atomic; a kill
        # before it leaves committed games' entries, which the repair checks and drops).
        journal.flush()
        _write_journal(proc_dir / JOURNAL, [e for e in _read_journal(proc_dir / JOURNAL)
                                            if int(e["i"]) not in finished])
        journal.reopen()
        buffered, buffered_meta = [], []
        buffered_sf_seats.clear()

    def on_samples(batch: Any) -> None:
        if not batch.samples:
            return
        pending[int(batch.samples[0].game_id)] = list(batch.samples)

    resign_on = settings.resign_threshold is not None
    one_in = settings.sf_opponent_one_in
    # Observed in THIS process, from the play_batch state itself (the consumer):
    # the resign rule its tracker holds, and what the finished games did.
    resign_seen: dict[str, Any] = {"tracker_config": None, "resigned": 0, "triggered": 0, "played_out": 0}
    playing_state: list[Any] = [None]
    first_move = [False]

    def on_timing(key: str, _seconds: float) -> None:
        # play_batch reports "network" after each network turn: the first one stamps this process's first move.
        if key == "network" and not first_move[0]:
            first_move[0] = True
            stamp("collect_first_move", generation=generation, proc=spec.proc, procs=settings.collect_procs)

    def on_state_ready(state: Any) -> None:
        tracker = getattr(state, "resign", None)
        playing_state[0] = state
        resign_seen["tracker_config"] = None if tracker is None else asdict(tracker.config)

    def on_game(audit: Any) -> None:
        nonlocal games_done, rows_done
        # The game's resign trigger, read before its slot is recycled (the provenance
        # callback runs inside finalize; the next game's start_game resets the slot).
        state = playing_state[0]
        tracker = state.resign if resign_on else None
        trigger = tracker.trigger[int(audit.start.slot)] if tracker is not None else None
        samples = pending.pop(int(audit.game_id), [])
        if len(samples) != int(audit.retained_samples):
            raise ValueError("sample callback and provenance disagree on retained rows")
        # Finalize records the coverage whenever it builds a game's rows, so a game without a record built none (the
        # strict route censors a game undecided at the ply cap). Rows without a record are a fault, never a null.
        coverage = state.short_value_coverage.get(int(audit.start.slot)) if settings.short_value_horizons else None
        if settings.short_value_horizons and samples and coverage is None:
            raise ValueError(f"collect process {spec.proc}: game {int(audit.game_id)} has {len(samples)} rows but "
                             "finalize recorded no short-term value coverage for it")
        line = audit.start.root_fen + " | " + " ".join(audit.start.opening_moves)
        ordinal = int(audit.start.start_ordinal)
        dole_index = doled[ordinal]  # every game of the call takes the next doled opening
        game_index = game_indices[ordinal]
        row = spec.openings[dole_index]
        if by_line.get(line.rstrip()) is None or row["line"].rstrip() != line.rstrip():
            raise ValueError(f"game {audit.start.start_ordinal} of process {spec.proc} started from {line!r}, "
                             f"not its doled opening #{dole_index} ({row['line']!r})")
        if one_in is not None and (
            bool(audit.start.is_selfplay) != (game_index % (2 * one_in) < 2 * one_in - 2)
            or bool(audit.start.net_color) != (game_index % 2 == 0)
        ):
            raise ValueError(f"wrong opponent or color for process {spec.proc}, dole {dole_index}")
        if settings.sf_opponent_no_train_rows and not audit.start.is_selfplay:
            samples.clear()
        tb_plies = {int(p) for p in audit.tablebase_policy_applied_plies}
        final = chess.Board(audit.final_fen)
        try:
            uci = _uci_moves(audit.start.start_fen, audit.played_move_indices, audit.final_fen)
        except ValueError as exc:  # name the game: a long collect must be diagnosable from this line
            raise ValueError(f"collect process {spec.proc}: game {int(audit.game_id)} (dole index {dole_index}, "
                             f"opening {row['id']}) refused: {exc}") from exc
        for s in samples:
            buffered.append(s)
            if settings.sf_opponent_one_in:
                buffered_sf_seats.append(s.played_by_stockfish)
            buffered_meta.append((int(audit.game_id), int(s.ply_index), row["id"],
                                  int(s.ply_index) in tb_plies, x_hash(s.x)))
        origin: dict[str, Any] = {}
        if carry is not None:
            origin = _game_origin(spec, carry, dole_index, int(audit.start.start_ply))
            for s in samples:
                net = max((n for n in origin["nets"] if n[0] <= int(s.ply_index)), key=lambda n: n[0])[1]
                rows_by_net[net] = rows_by_net.get(net, 0) + 1
        if not settings.sf_labels:
            # The setting's observable, read off the rows this process searched (a carried game's earlier plies were
            # searched, and may have been labelled, by an earlier collect): a label on one means a query ran here.
            here = (int(audit.start.start_ply) if carry is None
                    else min((int(n[0]) for n in origin["nets"] if int(n[1]) == generation), default=None))
            labelled = [int(s.ply_index) for s in samples
                        if here is not None and int(s.ply_index) >= here and sample_has_sf_label(s)]
            if labelled:
                raise ValueError(f"collect process {spec.proc}: game {int(audit.game_id)} has Stockfish labels on "
                                 f"plies {labelled[:8]} although sf_labels is off")
        append_jsonl(proc_dir / GAMES, {
            "game_id": int(audit.game_id), "opening_id": row["id"], "dole_index": int(dole_index),
            "book": int(row["book"]), "moves": [int(m) for m in audit.played_move_indices], "uci": uci,
            "result": audit.result, "resolution": audit.resolution,
            "total_plies": int(audit.total_plies), "start_ply": int(audit.start.start_ply),
            "rows": len(samples), "mate": bool(final.is_checkmate()), "final_fen": final.fen(),
            "tb_policy_rows": sum(1 for s in samples if int(s.ply_index) in tb_plies),
            "cap_reached": bool(audit.cap_reached),
            **({"stockfish_opponent": not bool(audit.start.is_selfplay),
                "deepfin_color": ("white" if audit.start.net_color else "black") if not audit.start.is_selfplay else None,
                "opening_source": audit.start.opening_source,
                # The roster and opening checks above establish a scheduled
                # game. A backed/refute source remains ineligible.
                "pid_eligible": not audit.start.is_selfplay and audit.start.opening_source == "fenlist",
                "game_index": game_index, "handicap_nodes": settings.sf_opponent_nodes,
                "handicap_regret": settings.sf_opponent_regret,
                "stockfish_moves": [asdict(m) for m in state.sf_move_observations.get(audit.start.slot, ())],
                } if settings.sf_opponent_one_in else {}),
            # Only with resign on, so a collect without it writes the same bytes.
            **({"resign": _resign_record(trigger, str(audit.result))} if resign_on else {}),
            # Likewise: how far the game's short-term value targets reach (finalize._short_value_coverage); null for
            # a game that built no rows.
            **({"short_value": coverage} if settings.short_value_horizons else {}),
            **({"start_source": source_of(row)} if settings.start_share else {}),
            # Only with carry_games: where the game began, and [first ply, generation of the net] for each net it had.
            **origin,
        })
        if trigger is not None:
            resign_seen["triggered"] += 1
            resign_seen["played_out"] += int(bool(trigger.played_out))
            resign_seen["resigned"] += int(audit.resolution == "resign")
        games_done += 1
        rows_done += len(samples)
        finished.add(int(dole_index))
        if len(buffered) >= int(settings.rows_per_shard):
            flush()

    queue = [row["line"] for row in openings]
    n_games = len(spec.openings) if carry is None else int(_as(int, spec.finish))
    played_games = 0
    if openings:
        from contextlib import ExitStack

        pool = spec.sf_factory(settings)
        with ExitStack() as engines:
            engines.callback(pool.close)
            opponent_pool = None
            if settings.sf_opponent_one_in:
                opponent_pool = spec.sf_factory(settings, opponent=True)
                engines.callback(opponent_pool.close)
            _, batch_stats = play_batch(
                # A shared worker hands the search its client and never touches a device itself.
                model, device=settings.device if shared is None else "cpu",
                rng=np.random.default_rng(seed), stockfish=pool,
                evaluator=evaluator, games=min(int(settings.concurrency), len(openings)),
                curriculum_stockfish=opponent_pool, carry=carry,
                target_games=len(openings) if carry is None else n_games, on_game_complete=on_samples, on_game_provenance=on_game,
                fen_dole_queue=queue, pause_fn=gate, game_rng_base=seed, doled_game_indices=rng_indices,
                on_timing=on_timing,
                game_journal=None if settings.sf_opponent_one_in or carry is not None else journal.write,
                forced_prefixes=forced,
                # With carried games the play never drains: <run>/STOP acts once this generation is finished.
                deal_fn=None if carry is not None else lambda: not stop_file.exists(), retain_samples=False,
                on_state_ready=(on_state_ready if resign_on or settings.sf_opponent_one_in
                                or settings.short_value_horizons else None), **cfg,
            )
        played_games = int(batch_stats.games)
    flush(last=True)
    journal.close()
    if shared is not None:
        # Before any record of success: the worker ran its whole share without opening the GPU.
        if torch.cuda.is_initialized():
            raise RuntimeError(f"shared collect worker {spec.proc} initialized CUDA")
        _assert_no_gpu_fds(Path("/proc/self/fd"))
    wall = time.perf_counter() - t0
    if games_done != n_games and not pending and stop_file.exists() and len(queue) == n_games - games_done:
        # Drained: every dealt game finished and is committed; nothing in flight.
        record = {"proc": spec.proc, "dealt": n_games - len(queue), "games": games_done, "of": n_games,
                  "stopped_at": time.time(), "wall_seconds": wall}
        write_json_atomic(proc_dir / DRAINED, record)
        return {**record, "drained": True}
    if games_done != n_games or queue or pending:
        raise ValueError(f"incomplete collect process {spec.proc}: {games_done}/{n_games} games, "
                         f"{len(queue)} undoled openings, {len(pending)} pending")
    played = [json.loads(r) for r in (proc_dir / GAMES).read_text().splitlines() if r]
    left = [] if carry is None else [(int(g["index"]), spec.openings[int(g["index"])]["id"]) for g in carry.left]
    played_ids = Counter([*(g["opening_id"] for g in played), *(i for _, i in left)])
    if played_ids != Counter(row["id"] for row in spec.openings) or sorted(
            [*(int(g["dole_index"]) for g in played), *(i for i, _ in left)]) != list(range(len(spec.openings))):
        raise ValueError(f"collect process {spec.proc}: the games played (kept + replayed) and left are not exactly "
                         "its doled openings, each once")
    if not (proc_dir / GAMES).exists():
        (proc_dir / GAMES).write_text("")
    active = max(wall - gate.paused_seconds, 1e-9)
    if shared is None:
        # Read back the actual evaluator model (CPU play_batch receives model directly).
        evaluated = model if evaluator is None else evaluator.model
        heads_only = getattr(evaluated, "_inference_only", False)
        form = compiled_forward.realised_form(evaluated)
    else:
        heads_only = shared.hello.heads_only  # read in the owner, off the model it serves
        form = compiled_forward.MODULE        # the owner serves no other (_validate_forward_form)
    if form != settings.forward_form:
        raise ValueError(f"the collect process ran the forward {form!r}, --forward-form is {settings.forward_form!r}")
    if compiled_record is not None:
        compiled_forward.finish(evaluator, compiled_record["sizes"])
        if not settings.forward_helpers:
            _demand_no_helpers()
    if heads_only is not settings.search_heads_only:
        raise ValueError("collect model disagrees with --search-heads-only")
    # Read off the evaluator that the searches used: whether its net takes packed rows, and how many it was given during play.
    packed = takes_packed_rows(evaluator)
    packed_run = getattr(evaluator, "packed_rows_run", 0) - packed_before
    if packed is not settings.packed_input or (played_games and (packed_run > 0) is not packed):
        raise ValueError(f"collect process {spec.proc}: --packed-input is {settings.packed_input}, but its net {'takes' if packed else 'does not take'} "
                         f"them and was given {packed_run}")
    unread = _counter_delta(unread_before, unread_counts())
    if settings.drop_unread:
        if isinstance(evaluator, DirectGPUEvaluator) and not evaluator.graphs_held():
            raise RuntimeError(f"collect process {spec.proc}: the net's weights moved while it played, and with --drop-unread that is "
                               "looked at only now and then: some forwards may have read the old place")
        if played_games and not (unread or {}).get("turns"):
            raise ValueError(f"collect process {spec.proc}: --drop-unread left nothing out")
    done = {"proc": spec.proc, "seed": spec.seed, "games": games_done, "rows": rows_done, "shards": shard_index,
            "play_batch_games": played_games + games_kept, "wall_seconds": wall,
            "started_at": started_at, "paused_seconds": gate.paused_seconds, "pause_intervals": gate.intervals,
            # Game-granularity resumes of this process (kept vs replayed openings,
            # the replayed share); empty when it ran uninterrupted.
            "resumes": resumes, "games_this_attempt": games_done - games_kept,
            "rows_this_attempt": rows_done - rows_kept,
            # Throughput over the time the process was not paused, games of THIS attempt.
            "games_per_hour": 3600.0 * (games_done - games_kept) / active,
            "games_sha256": sha256_file(proc_dir / GAMES),
            # Observed in THIS process (gumbel_c's counter is per process).
            "buffer_full_flushes": int(buffer_full_flushes() - flushes_before),
            # The C search's leaf batches (one network call each; the root batch is not one) and the search calls
            # that made them, over THIS process's play: their ratio is the network calls a ply's search costs.
            "gumbel_search_calls": int(leaf_batch_counts()[0] - searches_before),
            "gumbel_leaf_batches": int(leaf_batch_counts()[1] - leaf_batches_before),
            # The in-tree twofold rule on carried trees (#1581) and the C search's
            # transposition counters, as deltas over THIS process's play (both are
            # process-cumulative). tt_stats is null on a build without tt_stats().
            "repetition_reuse": _counter_delta(rep_before, repetition_reuse_counts()),
            "tt_stats": _counter_delta(tt_before, _tt_counters()),
            # Descent steps by interior rule (the C search's own counts, process-cumulative): uses of the network
            # value under interior_raw_value, and PUCT steps under full_tree False. Both 0 when their option is off.
            "interior_stats": _counter_delta(interior_before, _interior_counters()),
            # The cross-ply leaf cache's counters over THIS process's play (zero when it is off): hits are the
            # leaf rows the network did not see, hits / leaves the share saved (mcts/leaf_cache.py).
            "leaf_cache": _counter_delta(leaf_cache_before, _leaf_cache_counters()),
            "leaf_rows_required": required_leaf_rows(settings),
            # A shared worker's client reports the owner's graphs and the per-process cap; the collect's own
            # record is the owner's evaluator (stats.json shared_owner).
            **evaluator_graph_record(evaluator if shared is None or shared.cuda_graphs else None),
            **({"search_heads_only_realised": True} if heads_only else {}),
            # Read off the evaluator's net and torch's counters; absent for the loaded net as it is.
            **({"forward_form_realised": form, "compiled_forward": compiled_record} if compiled_record is not None else {}),
            **({} if settings.forward_helpers else {"forward_helpers_realised": False}),  # looked up in torch above
            **({"packed_input_realised": True, "packed_rows_run": packed_run} if packed else {}),
            # Counted where it was left out, over THIS process's play (selfplay/network_turn.unread_counts).
            **({"unread_dropped": unread} if settings.drop_unread else {}),
            # Only of a process that loaded before its net existed: the net that it loaded with, and the seconds.
            **({"loaded_ahead": ahead.record} if ahead is not None else {}),
            # Only of a process that stays for several generations: which of them this is, what was compared, and what it holds.
            **({"stays": ahead.stays()} if ahead is not None and ahead.plays else {}),
            # Where it played: the device it was assigned (proc_device) and the one its
            # model's weights were observed on (torch reports any CPU device as "cpu").
            "device": str(settings.device), "model_device": model_device}
    if shared is not None:
        done.update(evaluator="shared", search_device="cpu", evaluator_requests=shared.stats())
    if carry is not None:
        done["carried"] = {**_leave_carried(spec, carry), "rows_by_net": {str(g): n for g, n in sorted(rows_by_net.items())}}
    if resign_on:
        # Games of THIS attempt only (kept games of a resumed process are not re-counted).
        done["resign"] = resign_seen
    fsync_path(proc_dir / GAMES)  # done.json vouches for all its lines: a game that kept no row can follow the last commit
    write_json_atomic(proc_dir / PROC_DONE, done)
    try:
        _bank_row_stats(proc_dir, shard_index, written_stats, held_last)
    except Exception as exc:  # a saved computation only: it must never fail a finished process
        print(f"[simple_rl] collect process {spec.proc}: its shard statistics were not saved ({type(exc).__name__}: "
              f"{exc}); the seal reads its shards itself", file=sys.stderr, flush=True)
    return done


def _take_carried(spec: ProcSpec) -> Any:
    """The games this process starts with, read from the previous collect's sealed file."""
    from chess_anti_engine.selfplay.carry import CarryOver, read_games

    if spec.game_rng_offset or spec.game_indices:  # a game's index in play_batch is its place in spec.openings
        raise ValueError("carried games need a collect process whose openings are its own list (no Stockfish blocks)")
    if spec.carried_in is None:
        return CarryOver()
    path = Path(spec.carried_in["path"])
    if sha256_file(path) != spec.carried_in["sha256"]:
        raise ValueError(f"{path}: sha256 differs from the one the previous collect sealed")
    taken = read_games(path)
    if [g["opening"]["id"] for g in taken] != spec.carried_in["openings"]:
        raise ValueError(f"{path}: its games are not the ones the previous collect recorded")
    return CarryOver(taken=taken)


def _game_origin(spec: ProcSpec, carry: Any, index: int, start_ply: int) -> dict[str, Any]:
    """``began`` and ``nets`` of the ``index``-th game of this process's list, this generation's net included."""
    if index >= len(carry.taken):
        return {"began": {"generation": spec.generation, "proc": spec.proc, "dole_index": index},
                "nets": [[start_ply, spec.generation]]}
    g = carry.taken[index]
    ply = start_ply + len(g["moves"])
    nets = [n for n in g["nets"] if n[0] < ply]
    return {"began": g["began"], "nets": nets if g["done"] else [*nets, [ply, spec.generation]]}


def _leave_carried(spec: ProcSpec, carry: Any) -> dict[str, Any]:
    """Write the games still on the boards, and return the record of what came in and what is left."""
    from chess_anti_engine.selfplay.carry import write_games

    path, t0 = spec.proc_dir / CARRIED_GAMES, time.perf_counter()
    write_games(path, [{**g, "opening": spec.openings[g["index"]],
                        **_game_origin(spec, carry, g["index"], g["start_ply"])} for g in carry.left])
    _make_durable(spec.proc_dir, [path])
    return {"taken": [g["opening"]["id"] for g in carry.taken], "taken_plies": sum(len(g["moves"]) for g in carry.taken),
            "left": [spec.openings[g["index"]]["id"] for g in carry.left], "left_sha256": sha256_file(path),
            "left_plies": sum(len(g["moves"]) for g in carry.left), "save_seconds": time.perf_counter() - t0}


def _written_row_stats_or_none(proc: str, shard: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any] | None:
    """:func:`written_row_stats`, or None (reported) if it fails: a saved computation must never fail the process."""
    try:
        return written_row_stats(shard, arrays)
    except Exception as exc:
        print(f"[simple_rl] collect process {proc}: the statistics of {shard.name} from memory failed "
              f"({type(exc).__name__}: {exc}); it is read back instead", file=sys.stderr, flush=True)
        return None


def _bank_row_stats(proc_dir: Path, shards: int, written: Mapping[int, dict[str, Any] | None] | None = None,
                    held: Mapping[int, Mapping[str, np.ndarray]] | None = None) -> None:
    """Write ``row_stats.json``: the statistics of each of this process's shards.

    ``written``: the records already computed from the arrays this attempt wrote, by shard index; ``held``: the
    statistics-field arrays of a shard this attempt wrote, counted here. Any other shard (kept from an interrupted
    attempt, or one whose count from memory failed) is read back from disk. Every path is the same
    :func:`row_stats_record` over the same values.

    The processes do this side by side; the seal then folds the records instead of reading every shard itself, one
    after another, with the GPU idle. Each record names the shard's committed digest, and done.json is already
    written: a process killed here, or failing here (the caller only reports it), is finished, and the seal computes
    what is missing (``_banked_row_stats``)."""
    written, held = written or {}, held or {}
    records = []
    for i in range(shards):
        shard = proc_dir / "shards" / f"shard_{i:05d}.zarr"
        commit = json.loads(_commit_path(proc_dir / "shards", i).read_text())
        record = written.get(i)
        if record is None and i in held:
            record = _written_row_stats_or_none(proc_dir.name, shard, held[i])
        if record is None:
            record = shard_row_stats(shard, _stats_fields(shard))
        records.append({"zarr_sha256": commit.get("zarr_sha256"), **record})
    write_json_atomic(proc_dir / ROW_STATS, records)


def _banked_row_stats(proc_dirs: Sequence[Path]) -> list[dict[str, Any] | None]:
    """The processes' shard statistics in ``_merge_procs`` order; None for a shard whose process banked none (it was
    killed before it could, or ran before they existed) or banked them for other bytes than its commit record's."""
    out: list[dict[str, Any] | None] = []
    for pdir in proc_dirs:
        n = len(list((pdir / "shards").glob("shard_*.zarr")))
        try:
            banked = {r["zarr_sha256"]: r for r in json.loads((pdir / ROW_STATS).read_text())}
            committed = [json.loads(_commit_path(pdir / "shards", i).read_text()).get("zarr_sha256") for i in range(n)]
        except (OSError, ValueError):
            banked, committed = {}, [None] * n
        out += [banked.get(digest) if digest else None for digest in committed]  # no digest: a pre-2026-12-07 record
    return out


def _resign_record(trigger: Any, result: str) -> dict[str, Any] | None:
    """games.jsonl's ``resign`` entry: the first ply the game met the resign
    condition (None if never), and for a played-out game whether resigning there
    would have been WRONG (the resigning side did not lose; None for a game that
    did resign, whose real end is unknown)."""
    from chess_anti_engine.selfplay.resign import resign_was_wrong

    if trigger is None:
        return None
    return {**trigger.to_json(), "wrong": resign_was_wrong(trigger, result) if trigger.played_out else None}


def _enter_proc(spec: ProcSpec, fills: bool = False) -> None:
    """What every spawned process with its own network does first. ``fills``: it makes the compiled forward's programs, and has torch's helpers for it."""
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    # Die with the driver however it exits (SIGKILL included); the engines this
    # process starts carry the same guard against THIS process.
    _child_reap_guard(spec.parent_pid)
    os.environ["SIMPLE_RL_COLLECT_PROC"] = str(spec.proc)  # findable, and readable by an engine factory
    if spec.settings.forward_form != compiled_forward.MODULE:
        compiled_forward.use_cache(Path(spec.run_dir) / compiled_forward.CACHE, helpers=fills or spec.settings.forward_helpers)  # before the card is opened
    import torch

    torch.set_num_threads(max(1, int(spec.torch_threads)))
    bind_current_cuda_device(spec.settings.device)


def _fill_main(spec: ProcSpec) -> None:
    """Entry point of the process that makes the compiled forward's programs, so that the collect processes find them.
    It starts the network exactly as they do, plays nothing and writes nothing else."""
    _enter_proc(spec, fills=True)
    _own_network(spec, build_configs(spec.settings, _arch(Path(spec.checkpoint)), Path(spec.starts_path))["search"], fills=True)
    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    exit_after_durable_outputs(0)  # every program has run, so its files are written: no teardown, as _proc_main


def _fill_forward_cache(spec: ProcSpec) -> dict[str, Any] | None:
    """Have the programs of the compiled forward on disk before the collect's clock and its processes start
    (``compiled_forward`` says when they are made anew). One process makes them; six at once would each start torch's
    compile workers. Returns what stats.json says of it, None if they were there."""
    import multiprocessing as mp

    folder = Path(spec.run_dir) / compiled_forward.CACHE
    why = compiled_forward.why_fill(folder, spec.settings.packed_input)
    if why is None:
        return None
    print(f"[simple_rl] generation {spec.generation}: compiling the forward into {folder} ({why})", flush=True)
    compiled_forward.empty_cache(folder, spec.settings.packed_input)
    gate = PauseGate(Path(spec.run_dir), spec.pause_markers, folder / PAUSED_ACK)
    gate.wait()
    t0 = time.monotonic()
    child = mp.get_context("spawn").Process(target=_fill_main, args=(spec,), name="simple_rl_collect_fill")
    try:
        child.start()
        child.join()
    finally:
        _stop_children([child])
    if child.exitcode != 0:
        raise RuntimeError(f"generation {spec.generation}: --forward-form {spec.settings.forward_form} did not compile (exit "
                           f"code {child.exitcode}, its error is above). Nothing was played, and nothing falls back to the "
                           "uncompiled forward")
    seconds = time.monotonic() - t0
    compiled_forward.mark_filled(folder, why, seconds, spec.settings.packed_input)
    return {"why": why, "seconds": round(seconds, 1), "paused_seconds": round(gate.paused_seconds, 1)}


def _proc_main(spec: ProcSpec) -> None:
    """Entry point of a spawned collect process."""
    _enter_proc(spec)
    _play_proc(spec)
    # Everything the driver reads is durable now: the shards and games.jsonl (made durable at each commit and by done.json), and
    # done.json with row_stats.json, or (a drained process, which banks no statistics) drained.json -- each written
    # and fsynced. Leave without the interpreter's teardown; a failure above raises as before and exits non-zero.
    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    exit_after_durable_outputs(0)


def check_model_device(assigned: str, observed: Any) -> str:
    """The device the model's weights are on, refused unless it is the assigned
    one: the same type and, when the assignment names an index, that index (a
    bare ``cuda`` means whichever card is current)."""
    import torch

    want, got = torch.device(assigned), torch.device(observed)
    want_index = cast("int | None", want.index)
    if got.type != want.type or (want_index is not None and got.index != want_index):
        raise RuntimeError(f"collect process assigned {assigned!r} loaded its model on {str(got)!r}")
    return str(got)


def bind_current_cuda_device(device: str) -> None:
    """Make a spawned collect process's CURRENT CUDA device its assigned one.

    The collect passes its device explicitly to the model, evaluator and
    play_batch, but any call that takes the current device implicitly (a bare
    ``torch.cuda`` query, a library default) would otherwise open a context on
    ``cuda:0`` beside a process meant for ``cuda:1``. No-op off CUDA."""
    import torch

    parsed = torch.device(device)
    index = cast("int | None", parsed.index)  # typed int by torch's stubs; None for a bare "cuda"
    if parsed.type == "cuda" and index is not None:
        torch.cuda.set_device(index)


def _stop_children(children: list[Any], grace_s: float = 10.0) -> None:
    children = [c for c in children if c.pid is not None]  # never started: nothing to stop
    for c in children:
        if c.is_alive():
            c.terminate()
    deadline = time.monotonic() + grace_s
    for c in children:
        c.join(max(0.0, deadline - time.monotonic()))
        if c.is_alive():
            c.kill()
            c.join()


class Leaving:
    """The processes of a collect that have written all that the seal reads, and may still be ending. ``with Leaving() as leaving:
    collect_generation(..., leaving=leaving); ...; leaving.gone()``.

    The end of a process that holds the card can take as long as the driver likes (half a minute a generation on 2026-12-26), and what comes next needs
    neither the card nor the process. So the caller goes on: the seal, its checks, the rows. **Before anything is made on the card, or of the collect by
    somebody else, ``gone`` has to return.** It waits for every process, without a limit as ``_run_procs`` does, but names each minute whom it waits for. An exit code other
    than 0 is treated as there: the others are stopped, and it raises. It also takes the seal back. An end of the block without ``gone`` calls it, and an exception in the block stops the processes."""

    def __init__(self) -> None:
        self.children: list[Any] = []
        self.specs: list[ProcSpec] = []
        self.passes_on: Callable[[], None] | None = None  # what is due when they have ended (players_ahead.Crew)
        self.since: float | None = None  # when they had written everything (time.monotonic); None: nobody is waited for
        self.crew: Any = None  # of processes that stay: theirs. They do not end, and are waited for until they are idle

    def takes(self, children: list[Any], specs: list[ProcSpec], passes_on: Callable[[], None] | None, crew: Any = None) -> None:
        self.children, self.specs, self.passes_on, self.crew, self.since = children, specs, passes_on, crew, time.monotonic()

    def looks(self) -> None:
        """``gone``, if every process has ended already. Whoever waits for ``PLAYERS_ENDED`` to start the next processes then has not to wait for this job to need the card."""
        if self.crew is not None:
            if self.since is not None and (self.crew.lost() is not None or self.crew.at_rest):
                self.gone()
        elif all(c.exitcode is not None for c in self.children):
            self.gone()

    def gone(self) -> None:
        if self.since is None:
            return
        if self.crew is not None:
            self._idle(self.since)
            return
        from multiprocessing.connection import wait

        since, asked, gen_dir = self.since, time.monotonic(), self.specs[0].proc_dir.parents[1]
        while True:
            codes = {str(s.proc): c.exitcode for s, c in zip(self.specs, self.children, strict=True)}
            late = [c for c, code in zip(self.children, codes.values(), strict=True) if code is None]
            if any(codes.values()) or not late:
                break
            if wait([c.sentinel for c in late], timeout=SAYS_EVERY_S):
                time.sleep(0.01)  # as in _run_procs
            else:
                print(f"[simple_rl] generation {self.specs[0].generation}: still waits for the end of player(s) {[int(p) for p, code in codes.items() if code is None]}, "
                      f"{time.monotonic() - since:.0f} s after their last record", flush=True)
        now = time.monotonic()
        bad = [(int(p), code) for p, code in codes.items() if code]
        if bad:  # said first: a process that hangs in the driver does not end by a signal either, and the stop waits for it
            print(f"[simple_rl] generation {self.specs[0].generation}: collect process(es) failed (proc, exit code): {bad}, {now - since:.0f} s after their last record. The others are stopped",
                  flush=True)
            _stop_children(self.children)
        self._over()
        if bad:
            if (gen_dir / "manifest.json").is_file():
                os.replace(gen_dir / "manifest.json", gen_dir / PLAYERS_FAILED)
            raise RuntimeError(f"collect process(es) failed (proc, exit code): {bad}, after their last record. The seal of this collect is taken back "
                               f"({PLAYERS_FAILED})")
        write_json_atomic(gen_dir / PLAYERS_ENDED, {"exit_codes": codes, "seconds": round(now - since, 3), "waited_seconds": round(now - asked, 3)})
        print(f"[simple_rl] generation {self.specs[0].generation}: its players were seen to be gone {now - since:.1f} s after their last record. The job waited {now - asked:.1f} s "
              "for that", flush=True)

    def _idle(self, since: float) -> None:
        """``gone``, of processes that stay: each has said that it is idle. They can be given the next generation then, and still hold the card. One that does not say it is
        treated as one that ends with an error: the crew is ended, and the seal taken back."""
        asked, gen_dir = time.monotonic(), self.specs[0].proc_dir.parents[1]
        why, now = self.crew.rests(), time.monotonic()
        if why is not None:  # said first, as above
            print(f"[simple_rl] generation {self.specs[0].generation}: {why}, {now - since:.0f} s after the last record of all. The players are stopped", flush=True)
            self.crew.end()
        self._over()
        if why is not None:
            if (gen_dir / "manifest.json").is_file():
                os.replace(gen_dir / "manifest.json", gen_dir / PLAYERS_FAILED)
            raise RuntimeError(f"{why}, after the last record of all. The seal of this collect is taken back ({PLAYERS_FAILED})")
        write_json_atomic(gen_dir / PLAYERS_IDLE, {"idle": {str(p): word for p, word in sorted(self.crew.idle.items())}, "seconds": round(now - since, 3),
                                                   "waited_seconds": round(now - asked, 3)})
        print(f"[simple_rl] generation {self.specs[0].generation}: its players were seen to be idle {now - since:.1f} s after their last record. The job waited {now - asked:.1f} s "
              "for that", flush=True)

    def _over(self) -> None:
        self.since = None
        if self.passes_on is not None:
            self.passes_on()

    def __enter__(self) -> Leaving:
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        if kind is None:
            self.gone()
        elif self.since is not None:
            _stop_children(self.children)
            self._over()


def _all_written(spec: ProcSpec) -> bool:
    """Whether this process has written all that the seal reads. A drained one, and one whose shard statistics were not saved, is waited for until it has ended."""
    return (spec.proc_dir / PROC_DONE).is_file() and (spec.proc_dir / ROW_STATS).is_file()


def _run_procs(specs: list[ProcSpec], crew: Any = None, leaving: Leaving | None = None) -> list[dict[str, Any]]:
    """Run the unfinished processes: in this process for one, spawned children for more.

    Children die with the driver: a ``finally`` stops them on any exception or
    Ctrl-C, and each child's parent-death signal covers a driver SIGKILL/SIGTERM.
    The compiled forward always runs in a spawned child: it sets torch's compiler
    up for the whole process, and the CUDA driver reads its cache folder once.
    ``crew``: children that this process started earlier (players_ahead.Crew), which have loaded and wait for these specs.
    ``leaving`` takes the children over when each has written everything, though some have not ended yet."""
    if crew is not None and crew.stays:
        return _run_staying(specs, crew, leaving)
    if (crew is None and specs[0].settings.forward_form == compiled_forward.MODULE and len(specs) == 1
            and int(specs[0].settings.collect_procs) == 1):
        return [_play_proc(specs[0])]
    import multiprocessing as mp
    from multiprocessing.connection import wait

    ctx = mp.get_context("spawn")  # never fork a process that may hold CUDA or engine threads
    children = ([ctx.Process(target=_proc_main, args=(s,), name=f"simple_rl_collect_{s.proc:02d}") for s in specs]
                if crew is None else crew.children)
    left = False
    try:
        if crew is None:
            for c in children:
                c.start()
        elif crew.part is None:  # else they have theirs
            crew.plays(specs)
        while True:
            codes = [c.exitcode for c in children]
            bad = [(s.proc, code) for s, code in zip(specs, codes, strict=True) if code not in (None, 0)]
            if bad:
                _stop_children(children)
                raise RuntimeError(f"collect process(es) failed (proc, exit code): {bad}; the finished ones are "
                                   "kept and the rest restart on the next attempt")
            if leaving is not None and all(code == 0 or _all_written(s) for s, code in zip(specs, codes, strict=True)):
                leaving.takes(children, specs, None if crew is None else crew.passes_on)
                left = True
                break
            if all(code == 0 for code in codes):
                break
            # Only the children seen running ABOVE: asking for the exit codes again here could find the last one
            # ended in between, and waiting on an empty list sleeps the whole timeout.
            if wait([c.sentinel for c, code in zip(children, codes, strict=True) if code is None], timeout=5.0 if leaving is None else 0.2):
                time.sleep(0.01)  # a sentinel closes just before its process can be reaped: do not spin until then
    finally:
        if not left:
            _stop_children(children)
            if crew is not None and crew.passes_on is not None:
                crew.passes_on()
    return _proc_records(specs)


def _run_staying(specs: list[ProcSpec], crew: Any, leaving: Leaving | None) -> list[dict[str, Any]]:
    """``_run_procs`` with processes that stay for the next generation (players_ahead.Crew): each has done its part when it says that it is idle. One that ends, hangs or is
    late ends the crew."""
    from multiprocessing.connection import wait

    try:
        if crew.part is None:  # else they have theirs
            crew.plays(specs)
        while (why := crew.lost()) is None and not crew.at_rest and not (leaving is not None and all(s.proc in crew.idle or _all_written(s) for s in specs)):
            wait(crew.at_play(), timeout=5.0 if leaving is None else 0.2)
        if why is None and leaving is not None:
            leaving.takes(crew.children, specs, crew.passes_on, crew)
        elif why is not None or (why := crew.rests()) is not None:
            print(f"[simple_rl] generation {specs[0].generation}: {why}. The players are stopped", flush=True)  # said first: the stop waits for one that hangs in the driver
            raise RuntimeError(f"{why}; the finished ones are kept and the rest restart on the next attempt")
        elif crew.passes_on is not None:
            crew.passes_on()
    except BaseException:
        crew.end()
        if crew.passes_on is not None:
            crew.passes_on()
        raise
    return _proc_records(specs)


def _proc_records(specs: list[ProcSpec]) -> list[dict[str, Any]]:
    return [json.loads((s.proc_dir / PROC_DONE).read_text()) if (s.proc_dir / PROC_DONE).is_file()
            else {**json.loads((s.proc_dir / DRAINED).read_text()), "drained": True} for s in specs]


# ---------------------------------------------------------------------------------------------------------------
# --collect-evaluator shared: one owner process with the model, CPU-only search workers (simple_rl/shared_evaluator)
# ---------------------------------------------------------------------------------------------------------------

# A shared collect worker's exit code when its evaluator owner went away (SharedEvaluatorOwnerDied).
_OWNER_LOST_EXIT = 70
# The owner's exit code when its network changed while it served (SharedEvaluatorNetworkChanged).
_NETWORK_CHANGED_EXIT = 71
# How long the driver waits for the owner's record once every worker has finished.
_OWNER_RECORD_TIMEOUT_S = 120.0


def _assert_no_gpu_fds(fd_dir: Path) -> None:
    """Refuse a shared collect worker that holds a GPU device open: its contract is CUDA hidden, and a GPU gate
    would count it as GPU work."""
    for fd in fd_dir.iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue  # the scan's own descriptor can close under it
        if target == "/dev/dxg" or target.startswith("/dev/nvidia"):
            raise RuntimeError(f"shared collect worker opened GPU device {target} (fd {fd.name})")


def _shared_search_main(spec: ProcSpec, arch: dict[str, Any], checkpoint_sha256: str, layout: Any, name: str,
                        pipe: Any) -> None:
    """Entry point of a shared collect's search worker: CUDA hidden, its evaluator is the owner."""
    import contextlib

    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(spec.parent_pid)
    os.environ["SIMPLE_RL_COLLECT_PROC"] = str(spec.proc)  # findable, and readable by an engine factory
    import torch

    from chess_anti_engine.inference import _attach_slot, _InferenceSlot
    from chess_anti_engine.simple_rl.shared_evaluator import (
        SharedCudaEvaluatorClient,
        SharedEvaluatorClient,
        SharedEvaluatorOwnerDied,
        owner_timeout_s,
    )

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        raise RuntimeError("a shared collect worker needs CUDA hidden (CUDA_VISIBLE_DEVICES empty) and no context")
    torch.set_num_threads(max(1, int(spec.torch_threads)))
    shm = _attach_slot(name=name)
    try:
        slot = _InferenceSlot(shm, layout)
        timeout = owner_timeout_s()
        client = (SharedCudaEvaluatorClient(slot, pipe, layout.max_batch, realised_eval_chunk_rows(spec.settings),
                                            timeout_s=timeout)
                  if str(spec.settings.device).startswith("cuda")
                  else SharedEvaluatorClient(slot, pipe, layout.max_batch, timeout_s=timeout))
        try:
            _play_proc(spec, shared=client, arch=arch, checkpoint_sha256=checkpoint_sha256)
        except SharedEvaluatorOwnerDied as exc:
            print(f"SharedEvaluatorOwnerDied: collect worker {spec.proc}: {exc}", flush=True)
            raise SystemExit(_OWNER_LOST_EXIT) from exc
    finally:
        pipe.close()
        with contextlib.suppress(BufferError):
            shm.close()
    # As _proc_main: everything the driver reads is durable, so leave without the interpreter's teardown.
    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

    exit_after_durable_outputs(0)


def _shared_owner_main(spec: ProcSpec, arch: dict[str, Any], checkpoint_sha256: str, layout: Any,
                       endpoints: list[tuple[int, str, Any]], result: Any, trace: str | None) -> None:
    """Entry point of a shared collect's evaluator owner: the only process that loads the model or opens the
    device. It inherits the driver's GPU gate pass, as the per-process collect processes do."""
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(spec.parent_pid)
    import torch

    from chess_anti_engine.inference import LocalModelEvaluator
    from chess_anti_engine.simple_rl.common import exit_after_durable_outputs
    from chess_anti_engine.simple_rl.shared_evaluator import (
        OwnerHello,
        SharedEvaluatorNetworkChanged,
        owner_network_identity,
        serve_requests,
    )
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    settings = spec.settings
    cuda = str(settings.device).startswith("cuda")
    loaded: dict[str, Any] = {}

    def load() -> tuple[Any, OwnerHello]:
        # On the first worker's prepare: the workers' pre-load PAUSE holds this too.
        bind_current_cuda_device(settings.device)
        torch.set_num_threads(max(1, int(spec.torch_threads)))
        torch.manual_seed(spec.seed & 0xFFFFFFFF)
        model = load_model_from_checkpoint(Path(spec.checkpoint), device=settings.device).eval()
        model_device = check_model_device(settings.device, next(model.parameters()).device)
        if settings.search_heads_only:
            from chess_anti_engine.uci.model_loader import enable_search_heads_only

            search = build_configs(settings, arch, Path(spec.starts_path))["search"]
            enable_search_heads_only(model, volatility=bool(search.volatility_q_scale or search.volatility_fpu))
        evaluator = _evaluator(model, settings) if cuda else LocalModelEvaluator(model, device=settings.device)
        network = f"{checkpoint_sha256}:unchecked"
        if settings.gumbel_leaf_cache_entries:
            # The workers' leaf caches bind to this; the owner re-reads it while it serves (a change fails).
            loaded["identity"] = owner_network_identity(evaluator, checkpoint_sha256)
            network = loaded["identity"]()
        loaded.update(model_device=model_device, heads_only=bool(getattr(model, "_inference_only", False)),
                      network=network)
        return evaluator, OwnerHello(model_device=model_device, cuda_graphs=bool(getattr(evaluator, "cuda_graphs", False)),
                                     heads_only=loaded["heads_only"], network=network)

    def identity() -> str:
        return loaded["identity"]()  # set by load()

    coalesce_rows = realised_collect_coalesce_rows(settings)
    with result:
        try:
            evaluator, record = serve_requests(
                layout, endpoints, load, cuda=cuda, chunk=realised_eval_chunk_rows(settings) if cuda else None,
                coalesce_rows=coalesce_rows, coalesce_wait_ms=float(settings.collect_coalesce_wait_ms),
                trace=None if trace is None else Path(trace),
                identity=identity if settings.gumbel_leaf_cache_entries else None)
        except SharedEvaluatorNetworkChanged as exc:
            print(f"SharedEvaluatorNetworkChanged: {exc}", flush=True)
            try:  # on disk before this exit: a driver killed before it reads the exit code must not lose it
                write_json_atomic(Path(spec.gen_dir) / PROCS_DIR / NETWORK_CHANGED, {"reason": str(exc)})
            finally:
                raise SystemExit(_NETWORK_CHANGED_EXIT) from exc
        result.send({"pid": os.getpid(), "device": str(settings.device), "model_device": loaded.get("model_device"),
                     "search_heads_only_realised": loaded.get("heads_only"), "network": loaded.get("network"),
                     "evaluator": evaluator_graph_record(evaluator if cuda else None), **record,
                     **({"trace": trace} if trace is not None else {})})
    # The record is sent and nothing is written after it: leave without the interpreter's teardown (as _proc_main).
    exit_after_durable_outputs(0)


def _run_shared(specs: list[ProcSpec], arch: dict[str, Any], checkpoint_sha256: str,
                owner_trace: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the unfinished processes of a shared collect: one owner, one search worker per spec, all spawned.

    The driver owns every child, pipe and segment of the attempt; nothing outlives it. A worker that fails stops
    the attempt as in ``_run_procs`` (the finished processes are kept). An owner that exits early makes its workers
    exit (``_OWNER_LOST_EXIT``) and the attempt fails resumable, except one whose network changed
    (``SharedEvaluatorNetworkChanged``: the caller keeps nothing). SIGTERM stops the attempt the same way. Every child
    carries the parent-death signal, and the segments are unlinked on any exit (the resource tracker covers a
    SIGKILL of the driver). Returns (the processes' records, the owner's record)."""
    import multiprocessing as mp
    import signal
    import threading
    from contextlib import ExitStack, closing
    from multiprocessing.connection import wait
    from multiprocessing.shared_memory import SharedMemory

    from chess_anti_engine.encoding import input_plane_count
    from chess_anti_engine.inference import _InferenceSlot, _SlotLayout
    from chess_anti_engine.simple_rl.shared_evaluator import (
        SharedEvaluatorNetworkChanged,
        SharedEvaluatorOwnerDied,
        SharedEvaluatorOwnerHung,
    )

    first = specs[0]
    settings = first.settings
    layout = _SlotLayout.compute(shared_evaluator_capacity(settings), input_plane_count(arch["input_extra_features"]))
    needed = len(specs) * layout.total_bytes
    free = shutil.disk_usage("/dev/shm").free
    if needed > free:
        raise ValueError(f"--collect-evaluator shared needs {needed:,} bytes of /dev/shm for {len(specs)} worker "
                         f"slots of {layout.max_batch} rows; {free:,} are free")
    ctx = mp.get_context("spawn")  # never fork a process that may hold CUDA or engine threads
    terminated = False

    def on_term(_signum: int, _frame: Any) -> None:
        nonlocal terminated
        terminated = True

    def check_term() -> None:
        if terminated:
            raise SystemExit(128 + signal.SIGTERM)

    with ExitStack() as stack:
        if threading.current_thread() is threading.main_thread():
            stack.callback(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, on_term))
        endpoints, workers = [], []
        for s in specs:
            shm = stack.enter_context(closing(SharedMemory(create=True, size=layout.total_bytes)))
            stack.callback(shm.unlink)
            _InferenceSlot(shm, layout).write_protocol_header()
            server, client = ctx.Pipe()
            stack.enter_context(server)
            stack.enter_context(client)
            endpoints.append((s.proc, shm.name, server))
            workers.append((ctx.Process(target=_shared_search_main, name=f"simple_rl_collect_{s.proc:02d}",
                                        args=(s, arch, checkpoint_sha256, layout, shm.name, client)), client))
        receive, send = ctx.Pipe(duplex=False)
        stack.enter_context(receive)
        stack.enter_context(send)
        owner = ctx.Process(target=_shared_owner_main, name="simple_rl_collect_owner",
                            args=(first, arch, checkpoint_sha256, layout, endpoints, send,
                                  None if owner_trace is None else str(owner_trace)))
        children = [owner, *(w for w, _ in workers)]
        for child in children:
            stack.callback(child.close)
        stack.callback(_stop_children, children)  # LIFO: runs first, before the closes and the unlinks
        check_term()
        owner.start()
        send.close()
        for _, _, server in endpoints:
            server.close()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the spawned workers inherit it: no CUDA in a search worker
        try:
            for worker, pipe in workers:
                check_term()
                worker.start()
                pipe.close()
        finally:
            if visible is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible

        def supervise() -> dict[str, Any]:
            """Wait for every worker, then for the owner's record and its exit."""
            while True:
                check_term()
                codes = [w.exitcode for w, _ in workers]
                bad = [(s.proc, code) for s, code in zip(specs, codes, strict=True) if code not in (None, 0)]
                if owner.exitcode not in (None, 0) or any(code == _OWNER_LOST_EXIT for _, code in bad):
                    # Give the workers a moment to see the closed pipes and leave a clean commit point.
                    deadline = time.monotonic() + 5.0
                    for child in children:
                        child.join(max(0.0, deadline - time.monotonic()))
                    ended = owner.exitcode  # its own; the stop below would show as the driver's signal
                    _stop_children(children)
                    what = (f"exited with code {ended}" if ended is not None else
                            "was still running after a worker gave up on it (no reply in time: its own message names "
                            "the limit) and was stopped")
                    raise (SharedEvaluatorOwnerHung if ended is None else SharedEvaluatorOwnerDied)(
                        f"collect evaluator owner {what} (workers: {bad or 'stopped'}); the "
                        "finished processes are kept and the unsealed collect resumes the rest")
                if bad:
                    _stop_children(children)
                    raise RuntimeError(f"collect process(es) failed (proc, exit code): {bad}; the finished ones are "
                                       "kept and the rest restart on the next attempt")
                if all(code == 0 for code in codes):
                    break
                if wait([w.sentinel for (w, _), code in zip(workers, codes, strict=True) if code is None]
                        + ([owner.sentinel] if owner.exitcode is None else []), timeout=1.0):
                    time.sleep(0.01)  # a sentinel closes just before its process can be reaped
            # Every worker is done: the owner has seen every pipe close and sends its record, then exits.
            record: dict[str, Any] | None = None
            deadline = time.monotonic() + _OWNER_RECORD_TIMEOUT_S
            while record is None and time.monotonic() < deadline:
                check_term()
                if receive.poll(0.25):
                    try:
                        record = receive.recv()
                    except EOFError:
                        break  # the owner closed its end without a record
                elif owner.exitcode is not None:
                    break
            while owner.exitcode is None and time.monotonic() < deadline:
                check_term()
                owner.join(0.25)
            if record is None or owner.exitcode != 0:
                raise RuntimeError(f"collect evaluator owner ended with code {owner.exitcode} and "
                                   f"{'no' if record is None else 'a'} record after every worker finished; the "
                                   "finished processes are kept")
            return record

        try:
            owner_record = supervise()
        except Exception as exc:
            _stop_children(children)
            if owner.exitcode == _NETWORK_CHANGED_EXIT:
                raise SharedEvaluatorNetworkChanged(
                    "the collect evaluator owner's network changed while it served (its message names both)") from exc
            raise
    check_term()  # a SIGTERM since the last check: the handler that took it is gone, and nothing is sealed yet
    return _proc_records(specs), owner_record


def _merge_procs(gen_dir: Path, procs: int | Sequence[Path]) -> int:
    """Hard-link every process's shards into ``gen_dir/shards`` (renumbered, in
    process order) and concatenate their games.jsonl. Idempotent: the process
    directories stay intact until the manifest seals the collect, so a kill here
    is redone from them."""
    import os

    out = gen_dir / "shards"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    index = 0
    proc_dirs = (gen_dir / PROCS_DIR / f"{p:02d}" for p in range(procs)) if isinstance(procs, int) else procs
    with (gen_dir / f".{GAMES}.tmp").open("w") as games:
        for pdir in proc_dirs:
            for shard in sorted((pdir / "shards").glob("shard_*.zarr")):
                shutil.copytree(shard, out / f"shard_{index:05d}.zarr", copy_function=os.link)
                os.link(shard.with_name(shard.name.replace(".zarr", ".meta.npz")), out / f"shard_{index:05d}.meta.npz")
                index += 1
            games.write((pdir / GAMES).read_text())
    (gen_dir / f".{GAMES}.tmp").replace(gen_dir / GAMES)
    return index


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def _sum_graph_stats(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    raw = [r.get("cuda_graph_stats") for r in records]
    stats: list[dict[str, Any]] = [_as(dict, s) for s in raw if s is not None]
    if len(stats) != len(raw) or not stats:
        return None
    out: dict[str, Any] = {}
    for key in stats[0]:
        values = [s.get(key) for s in stats]
        numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if key in ("max_rows", "graphs"):  # per-process settings / captured-shape counts: never summed
            out[key] = values[0] if len({json.dumps(v) for v in values}) == 1 else values
        elif len(numbers) == len(values):
            out[key] = sum(numbers)
        else:
            out[key] = values
    return out


def _combined_evaluator_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The collect-level evaluator fields the gates read, from every process's record.

    A field the processes disagree on is None ("mixed" for the mode), which fails
    its gate rather than reporting one process's value for all of them."""
    def common(key: str) -> Any:
        values = {json.dumps(r.get(key)) for r in records}
        return records[0].get(key) if len(values) == 1 else None

    modes = {r.get("evaluator_mode") for r in records}
    return {"cuda_graphs": all(bool(r.get("cuda_graphs")) for r in records),
            "evaluator_mode": records[0].get("evaluator_mode") if len(modes) == 1 else "mixed",
            "cuda_graph_stats": _sum_graph_stats(records),
            "eval_max_batch_realised": common("eval_max_batch_realised"),
            "eval_chunk_rows_realised": common("eval_chunk_rows_realised"),
            **({"search_heads_only_realised": common("search_heads_only_realised")}
               if any("search_heads_only_realised" in r for r in records) else {}),
            **{k: common(k) for k in ("forward_form_realised", "forward_helpers_realised", "packed_input_realised") if any(k in r for r in records)},
            **({"packed_rows_run": _sum_int_records(records, "packed_rows_run")} if any("packed_rows_run" in r for r in records) else {}),
            **({"unread_dropped": _sum_counter_records(records, "unread_dropped")} if any("unread_dropped" in r for r in records) else {})}


def _records_tally(records: list[dict[str, Any]], fresh: set[int]) -> dict[str, Any]:
    """Every value the seal derives from the process records (each process's done.json; ``fresh`` = the processes
    this attempt played): the ONE place the seal dereferences their fields, so ``_proc_state`` verifies a kept
    record by running it (``_kept_record_check``, with ``_drain_tally``) -- before any play, instead of a crash
    at the seal after it.
    A new field the seal reads belongs here."""
    fresh_records = [r for r in records if int(r["proc"]) in fresh]
    slowest = max(records, key=lambda r: float(r["wall_seconds"])) if records else None
    return {
        "games": sum(int(r["games"]) for r in records),
        "paused": _union_seconds([tuple(i) for r in fresh_records for i in r.get("pause_intervals", [])]),
        "resumed_games": {int(r["proc"]): k for r in records
                          if (k := max((int(_as(dict, x)["kept_games"]) for x in r.get("resumes", [])),
                                       default=0)) > 0},
        "games_now": sum(int(r["games_this_attempt"]) for r in fresh_records),
        "rows_now": sum(int(r["rows_this_attempt"]) for r in fresh_records),
        "slowest_wall": None if slowest is None else float(slowest["wall_seconds"]),
        "slowest_active": (None if slowest is None else
                           float(slowest["wall_seconds"]) - float(slowest["paused_seconds"])),
        "evaluator": _combined_evaluator_record(records),
        "buffer_full_flushes": int(sum(int(r["buffer_full_flushes"]) for r in records)),
        "gumbel_search_calls": _sum_int_records(records, "gumbel_search_calls"),
        "gumbel_leaf_batches": _sum_int_records(records, "gumbel_leaf_batches"),
        "repetition_reuse": _sum_counter_records(records, "repetition_reuse"),
        "tt_stats": _sum_counter_records(records, "tt_stats"),
        "interior_stats": _sum_counter_records(records, "interior_stats"),
        "leaf_cache": _sum_counter_records(records, "leaf_cache"),
        "leaf_cache_never_hit": sorted(int(r["proc"]) for r in records if leaf_cache_never_hit(r.get("leaf_cache"))),
        "stays": [int(_as(dict, r["stays"])["plays"]) for r in records if "stays" in r],
        "play_batch_games": sum(int(r["play_batch_games"]) for r in records),
        "seeds": [int(r["seed"]) for r in records],
        "game_resumes": {str(r["proc"]): r.get("resumes", []) for r in records if r.get("resumes")},
    }


def _drain_tally(records: list[dict[str, Any]]) -> int | None:
    """The games dealt when any process drained on STOP (the seal then stops unsealed), else None."""
    drained = [r for r in records if r.get("drained")]
    if not drained:
        return None
    return sum(int(r["dealt"]) for r in drained) + sum(int(r["games"]) for r in records if not r.get("drained"))


def _kept_record_check(done: Any, proc: int) -> None:
    """Raise (damage) unless a finished process's done.json is a record the seal can use: an object of THIS
    process, not a drain record, whose every field the seal reads has a usable kind (``_records_tally``)."""
    if int(_as(dict, done)["proc"]) != proc:
        raise ValueError(f"records process {done['proc']!r}, not {proc}")
    if _drain_tally([done]) is not None:
        raise ValueError("a finished record claims the process drained")
    _records_tally([done], set())


def build_stockfish_controller(settings: CollectSettings) -> DifficultyPID | None:
    if not settings.sf_opponent_pid:
        return None
    assert settings.sf_opponent_regret is not None
    # Keep the fixed-rung start even when its regret is below production's
    # floor. The optional node stage takes over at zero regret.
    sample_floor = max(2, settings.sf_opponent_block_games // 2)
    return DifficultyPID(
        initial_nodes=settings.sf_opponent_nodes, initial_wdl_regret=settings.sf_opponent_regret,
        target_winrate=settings.sf_opponent_pid_target, wdl_regret_min=0.0,
        wdl_regret_stage_end=0.0 if settings.sf_opponent_pid_nodes else -1.0,
        min_nodes=min(1000, settings.sf_opponent_nodes), max_nodes=max(50000, settings.sf_opponent_nodes),
        regret_safety_floor=settings.sf_opponent_pid_target,
        regret_max_step=settings.sf_opponent_pid_max_step, ema_alpha=settings.sf_opponent_pid_ema_alpha,
        regret_emergency_ease_step=settings.sf_opponent_pid_emergency_ease_step,
        min_games_between_adjust=sample_floor, min_games_for_adjust=sample_floor,
    )


def _play_stockfish_blocks(
    specs: list[ProcSpec], pid: DifficultyPID | None,
) -> tuple[dict[int, dict[str, Any]], set[int], list[Path], list[dict[str, Any]]]:
    """Fix each block's handicap before any worker can start it.

    Interleave each worker's consecutive 2N-game roster groups to assign
    generation indices. A full block of B Stockfish games covers B*N
    indices. Even B keeps every group intact, including in the final block.
    Retry an incomplete worker's whole block to preserve its search batches.
    """
    first = specs[0]
    gen_dir = Path(first.gen_dir)
    settings = first.settings
    one_in = settings.sf_opponent_one_in
    assert one_in is not None
    group = 2 * one_in
    block_size = one_in * settings.sf_opponent_block_games
    k = len(specs)
    records: dict[int, dict[str, Any]] = {}
    fresh: set[int] = set()
    directories: list[Path] = []
    trajectory = []
    for block, low in enumerate(range(0, settings.games, block_size)):
        high = min(low + block_size, settings.games)
        nodes = pid.nodes if pid is not None else settings.sf_opponent_nodes
        regret = pid.wdl_regret if pid is not None else settings.sf_opponent_regret
        handicap = {"nodes": nodes, "regret": regret}
        block_dir = gen_dir / PROCS_DIR / f"block_{block:04d}"
        identity = block_dir / "handicap.json"
        if block_dir.exists():
            try:
                saved = json.loads(identity.read_text())
            except (FileNotFoundError, ValueError):
                saved = None
            if saved != handicap:
                _rename_aside(block_dir, gen_dir, "discarded", f"Stockfish block {block} handicap missing or changed")
        if not identity.is_file():
            write_json_atomic(identity, handicap)
        block_specs = []
        done = {}
        todo = []
        for spec in specs:
            indices = [group * (i // group * k + spec.proc) + i % group for i in range(len(spec.openings))]
            assigned = [(i, idx, spec.openings[i]) for i, idx in enumerate(indices) if low <= idx < high]
            if not assigned:
                continue
            child = replace(spec, block=block, openings=tuple(row for _, _, row in assigned),
                            game_indices=tuple(idx for _, idx, _ in assigned), game_rng_offset=assigned[0][0],
                            settings=replace(spec.settings, sf_opponent_nodes=nodes, sf_opponent_regret=regret))
            block_specs.append(child)
            state, record, why = _spec_state(child)
            if state == "finished":
                assert record is not None
                if record["seed"] != child.seed:
                    raise ValueError(f"wrong seed in Stockfish block {block}, process {child.proc}")
                done[child.proc] = record
                continue
            if state != "absent":
                _rename_aside(child.proc_dir, gen_dir, "discarded",
                              why or f"replaying incomplete Stockfish block {block}, process {child.proc}")
            todo.append(child)
        if todo and (Path(first.run_dir) / "STOP").exists():
            raise CollectDrained(f"collect stopped before Stockfish block {block}")
        for record in _run_procs(todo) if todo else ():
            done[int(record["proc"])] = record
        if _drain_tally(list(done.values())) is not None:
            raise CollectDrained(f"collect drained during Stockfish block {block}; resume will replay unfinished workers")

        block_games = []
        ran = {s.proc for s in todo}
        for child in block_specs:
            games = [json.loads(line) for line in (child.proc_dir / GAMES).read_text().splitlines()]
            expected = dict(zip(child.game_indices, (r["id"] for r in child.openings), strict=True))
            actual = {g["game_index"]: g["opening_id"] for g in games}
            if actual != expected or len(games) != len(expected) or any(
                (g["handicap_nodes"], g["handicap_regret"]) != (nodes, regret) for g in games
            ):
                raise ValueError(f"Stockfish block {block}, process {child.proc} receipt does not match its assignment")
            block_games.extend(games)
            directories.append(child.proc_dir)
            task = block * k + child.proc
            records[task] = {**done[child.proc], "proc": task, "collect_proc": child.proc, "block": block}
            if child.proc in ran:
                fresh.add(task)
        block_games.sort(key=lambda g: g["game_index"])
        block_record = {"block": block, "first_game_index": low, "end_game_index_exclusive": high,
                        **handicap, "multipv": settings.sf_opponent_multipv,
                        **score_block(block_games, settings.sf_opponent_block_games, pid, one_in=one_in),
                        "meter": stockfish_summary(block_games, assigned=(high - low) // one_in)}
        trajectory.append(block_record)
    return records, fresh, directories, trajectory


def proc_specs(settings: CollectSettings, *, gen_dir: Path, generation: int, checkpoint: Path, openings: list[dict[str, Any]],
               pause_markers: Sequence[Path] = (), carried_in: Sequence[dict[str, Any]] = ()) -> list[ProcSpec]:
    """One for each process of a collect. Each process's settings name ITS device (``proc_device``), so its model,
    evaluator and play_batch all run there; everything else is shared."""
    import torch

    k_procs = int(settings.collect_procs)
    return [ProcSpec(proc=p, gen_dir=str(gen_dir), generation=int(generation), checkpoint=str(checkpoint),
                     starts_path=str(gen_dir / "starts.txt"), settings=replace(settings, device=proc_device(settings, p)),
                     openings=tuple(proc_openings(openings, p, k_procs)),
                     seed=proc_seed(settings, generation, p), sf_factory=_open_stockfish,
                     torch_threads=int(torch.get_num_threads()), run_dir=str(gen_dir.parent.parent),
                     pause_markers=tuple(str(m) for m in pause_markers), parent_pid=os.getpid(),
                     finish=settings.games // k_procs if settings.carry_games else None,
                     carried_in=carried_in[p] if carried_in else None)
            for p in range(k_procs)]


def collect_generation(*, gen_dir: Path, generation: int, checkpoint: Path, train_jsonl: Path,
                       settings: CollectSettings, pause_markers: tuple[Path, ...] = (),
                       redo: bool = False, redo_command: str | None = None,
                       owner_trace: Path | None = None, crew: Any = None, leaving: Leaving | None = None) -> dict[str, Any]:
    """Play one generation into ``gen_dir`` with ``settings.collect_procs`` processes.

    The opening list is drawn exactly as for one process (the cursor advances by
    ``games``); process k plays the disjoint slice ``openings[k::K]`` with its own
    seed (``proc_seed``) into ``gen_dir/procs/k``. The merge links their shards
    into ``gen_dir/shards`` in process order and concatenates games.jsonl, and ONE
    manifest seals the collect with every process's seed and evaluator record.
    An interrupted collect whose plan (K, seeds, openings, checkpoint, settings)
    is unchanged keeps its finished processes, resumes the ordinary killed ones and
    moves each DAMAGED process directory aside whole, playing it again whole
    (``_proc_state`` is the predicate). Any other
    existing attempt is moved aside (``<collect>.replaced_<UTC>``) and redone whole
    ONLY with ``redo`` (the stage's ``--redo``); without it the collect refuses and
    nothing is moved. An unsealed attempt with damage a resume cannot replay
    (``_unreplayable``) is refused, naming the file and ``redo_command`` (the
    command that works); with ``redo`` it is moved aside (``<collect>.damaged_<UTC>``).
    ``redo`` never deletes game data: every move is recorded in ``moved_aside.json``
    and the sealed manifest, and the generation is collected whole.

    ``owner_trace`` (a shared collect only; benchmarks): the owner writes one JSON line per forward batch there,
    after a first line with its pid and transport.

    ``crew``: collect processes that the caller started before ``checkpoint`` existed, or that have played the generation before (players_ahead.Crew). They play in place of
    processes started here, with the same specs. A crew that has lost a process or loaded for other settings is refused. One that
    plays already (``Crew.begins``) goes on, if all that is drawn here is what it was given; else it is refused, and nothing is sealed.

    ``leaving``: seal as soon as every process has written its last record, and leave the wait for their ends to the caller (``Leaving.gone``), who must not
    use the card or let anybody else use this collect before."""
    validate_settings(settings)  # refuse before any work (incl. a leaf-dropping cap)
    if leaving is not None and (settings.sf_opponent_one_in or settings.collect_evaluator == "shared"):
        raise ValueError("leaving: only processes with their own evaluators, that play one block of games, are left to their ends")
    if leaving is not None and crew is None and settings.forward_form == compiled_forward.MODULE and int(settings.collect_procs) == 1:
        raise ValueError("leaving: a single process with the loaded net is this one (_run_procs), and its end cannot be waited for")
    shared = settings.collect_evaluator == "shared"
    if shared:  # the owner's environment knobs, refused here instead of in a spawned process
        from chess_anti_engine.simple_rl.shared_evaluator import owner_timeout_s, owner_transport

        owner_transport(cuda=str(settings.device).startswith("cuda"))
        owner_timeout_s()
    elif owner_trace is not None:
        raise ValueError("owner_trace needs collect_evaluator 'shared': a per-process collect has no owner to write it")
    vram = (check_shared_vram(settings) if shared else check_vram(settings, checkpoint) if crew is None
            else check_vram(settings, checkpoint, loaded=True, playing=crew.part is not None))
    gen_dir = Path(gen_dir)
    run_dir = gen_dir.parent.parent
    k_procs = int(settings.collect_procs)
    early = crew if crew is not None and crew.part is not None else None
    playing = early is not None  # then nothing below looks into the folder that it writes in, or writes there itself
    (openings, cursor_before, cursor_after, cycle_log), start_record, starts_used = _draw_starts(
        gen_dir, generation, train_jsonl, settings)
    for line in cycle_log:
        print(f"[simple_rl] {line}", flush=True)
    plan = _plan(settings, generation, checkpoint, openings, cursor_before)
    arch = _arch(checkpoint)
    carried_in = games_carried_in(gen_dir, generation, settings, arch)
    if settings.carry_games and settings.repetition_draw == "any_twofold":
        print(f"[simple_rl] WARNING generation {generation}: carry_games under --repetition-draw any_twofold: a "
              "search may reuse an equal position's value from the last plies' tree, which a generation boundary "
              "empties, so a game played across it is not exactly the game one long collect would play "
              "(in_tree_twofold: exact)", flush=True)
    if settings.carry_games:
        plan["carried_in"] = [c["sha256"] for c in carried_in]
    if start_record is not None:
        plan[START_LINES] = start_record  # the list's sha256: a resume with a changed list is refused
        if start_record["taken"] < start_record["wanted"]:
            print(f"[simple_rl] WARNING generation {generation}: {start_record['path']} had {start_record['taken']} rows "
                  f"left for the {start_record['wanted']} games wanted from it; the rest start from the book", flush=True)
    pid = build_stockfish_controller(settings)
    controller_input = {}
    if pid is not None:
        parent = restore_controller(pid, gen_dir, generation, enable_nodes=settings.sf_opponent_pid_nodes)
        if parent is not None:
            controller_input["stockfish_controller_parent"] = parent
        plan["stockfish_controller_start"] = pid.state_dict()
    moved: dict[str, Any] | None = None
    states: dict[Path, tuple[str, dict[str, Any] | None, str | None]] = {}  # each process verified once
    if not playing and gen_dir.exists() and (damage := _unreplayable(gen_dir, states) or _seed_mismatch(gen_dir, states)) is not None:
        if not redo:
            raise CollectUnreplayable(
                f"generation {generation}: {damage}. A resume cannot replay past it; nothing was moved or deleted. "
                f"To move this attempt aside (to {gen_dir.name}.damaged_<UTC>/ beside it, never deleted) and collect "
                "the generation whole, re-apply the launch environment (variables such as CUDA_VISIBLE_DEVICES "
                "are not carried) and run: " + (redo_command or "this collect command again with --redo added"))
        moved = _move_aside(gen_dir, damage, "damaged")
        print(f"[simple_rl] WARNING generation {generation}: --redo: {damage}; moved the attempt aside to "
              f"{moved['moved_aside'][-1]['moved_to']} and collecting the generation whole", flush=True)
    if not playing and gen_dir.exists():
        old = json.loads((gen_dir / PLAN).read_text()) if (gen_dir / PLAN).is_file() else None
        if old is not None and not redo:
            refuse_draw_rule_change(old, settings)
        # A dir holding only moved_aside.json is the start of an attempt killed before its plan.json.
        if old != plan and (old is not None or any(p.name != MOVED_ASIDE for p in gen_dir.iterdir())):
            what = ("no plan.json" if old is None else
                    "its plan differs in " + ", ".join(k for k in sorted(set(old) | set(plan)) if old.get(k) != plan.get(k)))
            if not redo:
                raise RuntimeError(
                    f"generation {generation}: {gen_dir} holds an earlier collect attempt ({what}); nothing was "
                    "deleted or moved. Resume it with its own settings, or move it aside and collect anew with the "
                    f"collect stage's --redo (simple_rl_loop.py collect --generation {generation} --redo)"
                    + (f"; renaming {UNSEALED_MANIFEST} back to manifest.json restores the sealed collect"
                       if (gen_dir / UNSEALED_MANIFEST).is_file() else ""))
            moved = _move_aside(gen_dir, what, "replaced")  # only on --redo; never deleted
            print(f"[simple_rl] generation {generation}: --redo: moved the earlier attempt ({what}) aside to "
                  f"{moved['moved_aside'][-1]['moved_to']} and collecting it whole", flush=True)
    if not playing and (refused_to := _set_changed_network_aside(gen_dir, generation)) is not None:
        states.clear()
        print(f"[simple_rl] WARNING generation {generation}: the earlier attempt's shared evaluator owner recorded that "
              f"its network changed while it served; its process output was moved to {refused_to} (never deleted) and "
              "the generation is played again whole", flush=True)
    if moved is not None:
        states.clear()  # they were of the attempt moved aside
    elif (gen_dir / MOVED_ASIDE).is_file() and (why := _record_damage(gen_dir / MOVED_ASIDE)):
        # Bookkeeping only: the seal records it as unreadable (``_earlier_moves``) and lists the asides anyway.
        print(f"[simple_rl] WARNING generation {generation}: {why}; the sealed manifest records it as "
              "unreadable and the file is kept", flush=True)
    gen_dir.mkdir(parents=True, exist_ok=True)
    if moved is not None:
        write_json_atomic(gen_dir / MOVED_ASIDE, moved["moved_aside"])  # before plan.json; the seal sweeps the rest
    starts_path, starts = gen_dir / "starts.txt", "".join(row["line"] + "\n" for row in openings)
    if not playing:
        write_json_atomic(gen_dir / PLAN, plan)
        starts_path.write_text(starts)
    if start_record is not None:
        (gen_dir / STARTS_USED).write_text("".join(row + "\n" for row in starts_used))
    cfg = build_configs(settings, arch, starts_path)

    if settings.collect_devices:
        print(f"[simple_rl] generation {generation}: collect processes per device {procs_per_device(settings)}",
              flush=True)
    specs = proc_specs(settings, gen_dir=gen_dir, generation=generation, checkpoint=checkpoint, openings=openings,
                       pause_markers=pause_markers, carried_in=carried_in)
    if early is not None and (why := early.other(plan, starts, specs)) is not None:
        raise RuntimeError(f"generation {generation}: {why}")
    done: dict[int, dict[str, Any]] = {}
    for s in specs if not playing else ():
        state, record, damage = _spec_state(s, states.get(s.proc_dir))
        if state == "finished":
            assert record is not None
            done[s.proc] = record
        elif state == "damaged":  # moved aside whole, before any process starts; played again whole
            aside = _rename_aside(s.proc_dir, gen_dir, "discarded", f"collect process {s.proc}: {damage}",
                                  tag=f"_p{s.proc:02d}")
            print(f"[simple_rl] WARNING generation {generation} collect process {s.proc}: {damage}; its directory "
                  f"was moved whole to {aside} (never deleted) and the process is played again whole from its "
                  "openings", flush=True)
    if done:
        print(f"[simple_rl] generation {generation}: keeping finished collect process(es) {sorted(done)}", flush=True)
    if crew is not None:
        crew.fits([s for s in specs if s.proc not in done], plan["checkpoint_sha256"])
    # A crew has its programs, and nobody may empty their folder under it: the next collect without one does what is due.
    fill = (_fill_forward_cache(specs[0])
            if crew is None and settings.forward_form != compiled_forward.MODULE and len(done) < len(specs) else None)
    stamp("collect_started", generation=generation)
    t0 = time.perf_counter() if early is None else early.began
    trajectory = []
    owner_record: dict[str, Any] | None = None
    if settings.sf_opponent_one_in:
        done, fresh, proc_dirs, trajectory = _play_stockfish_blocks(specs, pid)
    else:
        todo = [s for s in specs if s.proc not in done]
        if todo:
            if shared:
                from chess_anti_engine.simple_rl.shared_evaluator import SharedEvaluatorNetworkChanged

                try:
                    ran, owner_record = _run_shared(todo, arch, plan["checkpoint_sha256"], owner_trace)
                except Exception as exc:
                    refused_to = _set_changed_network_aside(
                        gen_dir, generation, detected=isinstance(exc, SharedEvaluatorNetworkChanged))
                    if refused_to is None:
                        raise
                    raise RuntimeError(
                        f"collect generation {generation}: the shared evaluator owner's network changed while it "
                        "served, so none of the attempt's rows can be kept: its process output was moved to "
                        f"{refused_to}, and a rerun plays the generation again whole ({exc})") from exc
            else:
                more: dict[str, Any] = {} if leaving is None else {"leaving": leaving}
                ran = _run_procs(todo, **more) if crew is None else _run_procs(todo, crew, **more)
            for rec in ran:
                done[int(rec["proc"])] = rec
        fresh = {s.proc for s in todo}
        proc_dirs = [s.proc_dir for s in specs]
    if (dealt := _drain_tally(list(done.values()))) is not None:
        raise CollectDrained(
            f"generation {generation}: drained on {Path(run_dir) / 'STOP'}: {dealt} of {settings.games} games "
            "dealt, every dealt game finished and committed; remove STOP and rerun to continue at the next "
            "dole index (the collect is not sealed)")
    wall = time.perf_counter() - t0
    stamp("collect_played", generation=generation)
    records = [done[p] for p in sorted(done)]
    # Include finished processes kept on resume. A missing legacy field means full heads.
    if any(r.get("search_heads_only_realised", False) is not settings.search_heads_only for r in records):
        raise ValueError("collect process disagrees with --search-heads-only, redo the collect")
    if any(r.get("forward_form_realised", compiled_forward.MODULE) != settings.forward_form for r in records):
        raise ValueError("collect process disagrees with --forward-form, redo the collect")
    if any(r.get("forward_helpers_realised", True) is not settings.forward_helpers for r in records):
        raise ValueError("collect process disagrees with --no-forward-helpers, redo the collect")
    if any(r.get("packed_input_realised", False) is not settings.packed_input for r in records):
        raise ValueError("collect process disagrees with --packed-input, redo the collect")
    if any(("unread_dropped" in r) is not settings.drop_unread for r in records):
        raise ValueError("collect process disagrees with --drop-unread, redo the collect")
    shard_count = _merge_procs(gen_dir, proc_dirs)
    tally = _records_tally(records, fresh)
    games_done = tally["games"]
    played = Counter(json.loads(r)["opening_id"] for r in (gen_dir / GAMES).read_text().splitlines() if r.strip())
    # With carry_games: what came in and what was drawn is what finished and what is left, each game once.
    carried_out = [{"openings": r["carried"]["left"], "sha256": r["carried"]["left_sha256"]}
                   for _, r in sorted(done.items()) if "carried" in r]
    played.update(i for c in carried_out for i in c["openings"])
    if games_done != settings.games or played != Counter(
            [*(row["id"] for row in openings), *(i for c in carried_in for i in c["openings"])]):
        raise ValueError(f"incomplete generation: {games_done}/{settings.games} games, or the openings played "
                         "differ from the ones drawn")
    summary_outputs = {}
    if start_record is not None:
        start_record = {**start_record, **realised(
            [json.loads(r) for r in (gen_dir / GAMES).read_text().splitlines() if r.strip()])}
        summary_outputs[START_LINES] = input_ref(gen_dir / STARTS_USED)
    if settings.carry_games:
        shutil.rmtree(gen_dir / CARRIED, ignore_errors=True)
        (gen_dir / CARRIED).mkdir()
        for p, pdir in enumerate(proc_dirs):
            os.link(pdir / CARRIED_GAMES, gen_dir / CARRIED / f"{p:02d}.npz")
        summary_outputs["carried_games"] = input_ref(gen_dir / CARRIED)
    if (one_in := settings.sf_opponent_one_in) is not None:
        game_receipts = [json.loads(line) for line in (gen_dir / GAMES).read_text().splitlines()]
        summary = stockfish_summary(game_receipts, assigned=settings.games // one_in)
        del game_receipts
        summary["blocks"] = trajectory
        distinct = dict.fromkeys((b["nodes"], b["regret"], b["multipv"]) for b in trajectory)
        summary["handicaps"] = [
            {"nodes": nodes, "regret": regret, "multipv": multipv} for nodes, regret, multipv in distinct
        ]
        if pid is not None:
            summary["controller"] = {"target_score": pid.target, "node_lever": settings.sf_opponent_pid_nodes,
                                     "start_state": plan["stockfish_controller_start"], "state": pid.state_dict(),
                                     "regret_max_step": pid.regret_lever.max_step, "ema_alpha": pid.alpha,
                                     "regret_emergency_ease_step": pid.regret_lever.emergency_ease_step}
        write_json_atomic(gen_dir / SUMMARY, summary)
        summary_outputs["stockfish_opponent"] = input_ref(gen_dir / SUMMARY)
    banked = _banked_row_stats(proc_dirs)
    if missing := sum(r is None for r in banked):
        print(f"[simple_rl] generation {generation}: the seal reads the statistics of {missing} of {len(banked)} "
              "shard(s) itself: their processes banked none", flush=True)
    stats = generation_stats(gen_dir, previous=[p for p in sorted(run_dir.glob("gen_*/collect"))
                                                if p != gen_dir and _gen_number(p) < generation],
                             generation=generation, settings=settings, banked=banked)
    stats["opening_sampling"] = settings.opening_sampling
    if fill is not None:
        stats["forward_fill"] = fill        # before this collect's clock: no part of wall_seconds or paused_seconds
    if ahead := sum("loaded_ahead" in r for r in records):
        stats["loaded_ahead"] = ahead       # so many of the processes had loaded before the net existed
    if early is not None:
        stats["played_ahead"] = {"seconds": early.played_seconds}  # of wall_seconds: before this collect was asked for
    if stayed := tally["stays"]:            # how many of the processes stay for the next generation, and which of theirs this one is
        stats["stays"] = {"players": len(stayed), "plays": max(stayed)}
    if slow := [r["proc"] for r in records if (c := r.get("compiled_forward")) and c["from_disk"] < c["programs"]]:
        print(f"[simple_rl] WARNING generation {generation}: collect process(es) {slow} did not find all programs of the "
              f"compiled forward in {run_dir / compiled_forward.CACHE} and compiled them anew: the games are right, their "
              "start was slow", file=sys.stderr, flush=True)
    resign_warning = (stats.get("resign") or {}).get("warning")
    if resign_warning:
        print(f"[simple_rl] WARNING generation {generation}: {resign_warning}", file=sys.stderr, flush=True)
    if cursor_after is not None:
        start_books = (cursor_before or {}).get("books", {})
        stats["book_pass"] = {b: {"start": int(start_books.get(b, {"pass": 1})["pass"]), "end": int(c["pass"])}
                              for b, c in cursor_after["books"].items()}
    # Paused time = the union of this attempt's processes' pause intervals (they
    # pause together); throughput is over the rest. A paused collect's timing is
    # not an independent measurement and says so.
    # Rates count only the games and rows THIS attempt's processes played: a
    # process kept from an interrupted attempt adds games but none of this wall.
    # None when no process ran (a resume that only merged and sealed).
    paused = tally["paused"]
    active = max(wall - paused, 1e-9)
    resumed_games = tally["resumed_games"]
    games_now, rows_now = tally["games_now"], tally["rows_now"]
    # `wall_seconds` / `paused_seconds` / `active_seconds` are the ORCHESTRATOR's clock
    # for THIS attempt. A merge-only attempt (every process kept from an earlier one,
    # e.g. a reseal after the seal step died) times nothing but the merge -- it was once
    # banked as 2.3e-06 s -- so they are None there.
    # The per-process fields below are always written (kept processes included) and
    # describe each process's FINAL attempt only: the process with the largest wall,
    # its wall (pauses INCLUDED) and its wall minus its pauses (pauses EXCLUDED).
    # Earlier attempts of a game-resumed process are NOT counted: a killed attempt
    # leaves no clock behind, so a cumulative figure could only be approximated.
    stats["slowest_process_wall_seconds"] = tally["slowest_wall"]
    stats["slowest_process_active_seconds"] = tally["slowest_active"]
    stats.update(wall_seconds=wall if fresh else None, paused_seconds=paused if fresh else None,
                 active_seconds=active if fresh else None,
                 timing_independent=bool(fresh) and paused == 0.0 and not (set(done) - fresh) and not resumed_games,
                 games_per_hour=3600.0 * games_now / active if fresh else None,
                 # Processes resumed at game granularity: their kept games came from an
                 # earlier attempt and the rest were replayed on their own per-game
                 # streams. Shard order and batched-network floating point differ from an
                 # uninterrupted run, so this collect is not digest-identical to one.
                 procs_game_resumed=resumed_games,
                 rows_per_second=rows_now / active if fresh else None, sf_nodes=int(settings.sf_nodes),
                 leaf_rows_required=required_leaf_rows(settings), collect_procs=k_procs,
                 procs_resumed=sorted(p for p in done if p not in fresh),
                 **tally["evaluator"])
    if shared:
        # The evaluator that ran is the owner's: its graphs, counters and caps (None when no process ran).
        if owner_record is not None:
            stats.update(owner_record["evaluator"])
        stats["shared_owner"] = owner_record
    stats["procs"] = records
    if settings.carry_games:
        by_net = Counter()
        for r in records:
            by_net.update(r["carried"]["rows_by_net"])
        stats["carried"] = {"games_in": sum(len(c["openings"]) for c in carried_in), "games_dealt": len(openings),
                            "games_left": sum(len(c["openings"]) for c in carried_out),
                            # Plies played in this generation = the finished games' plies - plies_in + plies_left.
                            "plies_in": sum(r["carried"]["taken_plies"] for r in records),
                            "plies_left": sum(r["carried"]["left_plies"] for r in records),
                            # Its finished games are the shorter ones: leave it out of length, draw and resign readings.
                            "first_after_empty_start": not carried_in,
                            "rows_by_net": dict(sorted(by_net.items(), key=lambda kv: int(kv[0])))}
    stats["gpu_memory_check"] = vram
    stats["duplicate_game_ids"] = int(sum(n - 1 for n in Counter(
        json.loads(r)["game_id"] for r in (gen_dir / GAMES).read_text().splitlines() if r.strip()).values() if n > 1))
    # Observed, not predicted: buffer-full flushes the generation's searches
    # took (gumbel_c's per-process counter, read around each process's play and
    # summed). > 0 means the evaluator cap re-batched the searches, i.e. the rows
    # were made by a different search than the pinned settings describe; written
    # to stats.json, and the generation is refused unsealed (redone whole).
    stats["buffer_full_flushes"] = tally["buffer_full_flushes"]
    # The network calls the searches took (gumbel_c.leaf_batch_counts, read around each process's play and summed):
    # leaf batches over search calls is the calls one search costs, the number per-board halving rounds cut.
    stats["gumbel_search_calls"] = tally["gumbel_search_calls"]
    stats["gumbel_leaf_batches"] = tally["gumbel_leaf_batches"]
    # Summed over the processes; null when any process record lacks them (kept
    # from an attempt made before they were banked, or no tt_stats()).
    stats["repetition_reuse"] = tally["repetition_reuse"]
    stats["tt_stats"] = tally["tt_stats"]
    # The proof that the rule below the root ran (or did not): null only when a process record predates the counters.
    stats["interior_stats"] = tally["interior_stats"]
    stats["leaf_cache"] = tally["leaf_cache"]
    if settings.gumbel_leaf_cache_entries:
        # The processes whose cache never hit although it was emptied more than once (leaf_cache_never_hit):
        # [] when the cache worked; absent while it is off. Flagged here, not only in a process log line.
        stats["leaf_cache_never_hit"] = tally["leaf_cache_never_hit"]
        if stats["leaf_cache_never_hit"]:
            print(f"[simple_rl] WARNING generation {generation}: the leaf cache never hit in process(es) "
                  f"{stats['leaf_cache_never_hit']} although it was emptied more than once: an evaluator attribute "
                  "changes the network token on every search (the process log names it: 'changed between two "
                  "searches'; mcts/leaf_cache.py)", file=sys.stderr, flush=True)
    write_json_atomic(gen_dir / STATS, stats)
    if stats["buffer_full_flushes"] > 0:
        why = (f"{stats['buffer_full_flushes']} buffer-full flush(es) -- the evaluator's max batch is below the "
               "leaves the search asks for, so its searches were re-batched (see gumbel_c.leaf_buffer_rows)")
        # Nothing of this attempt may be kept: its process output is set aside (never deleted), and a rerun
        # plays every process fresh.
        refused_to = _rename_aside(gen_dir / PROCS_DIR, gen_dir, "refused", f"generation {generation}: {why}")
        raise RuntimeError(
            f"collect generation {generation}: {why}. stats.json records the count; the generation is not sealed "
            f"and its process output was moved to {refused_to}. Raise the evaluator cap or lower --concurrency "
            "and redo it")
    config_record = {"settings": settings.recorded_settings(),
                     "dataclasses": recorded_dataclasses(cfg), "arch": arch}
    recorded = _earlier_moves(gen_dir, REFUSED_AT_SEAL)  # tolerant: damage must not fail the seal after all play
    moved_aside = [*recorded, *_unrecorded_asides(gen_dir, recorded)] or None
    # The manifest is the generation's commit record: what it digests (the merged
    # games.jsonl, the new shard links, stats.json) is made durable first, and the
    # manifest's own directory entry after it (write_json_atomic fsyncs the file).
    _make_durable(gen_dir, [gen_dir / "shards", gen_dir / GAMES, gen_dir / STATS, starts_path,
                           *(Path(ref["path"]) for ref in summary_outputs.values())])
    write_manifest(
        gen_dir, stage="collect", config=config_record,
        inputs={"checkpoint": input_ref(checkpoint), "train_openings": input_ref(train_jsonl), **controller_input,
                **({"carried_games": input_ref(Path(carried_in[0]["path"]).parent)} if carried_in else {})},
        outputs={"shards": input_ref(gen_dir / "shards"), "games": input_ref(gen_dir / GAMES),
                 "starts": input_ref(starts_path), **summary_outputs},
        counts={"games": games_done, "rows": stats["rows"], "shards": shard_count,
                "play_batch_games": tally["play_batch_games"]},
        seeds={"collect": proc_seed(settings, generation, 0) if k_procs == 1 else None,
               "collect_procs": [s.seed for s in specs],
               "openings": seed_for(settings.seed, "openings", generation), "base": settings.seed},
        extra={"generation": generation, "stats": stats, "opening_cursor": cursor_after,
               "opening_cursor_before": cursor_before, "collect_procs": k_procs,
               # The unfinished games, per process: the next collect's ``games_carried_in``.
               **({"carried_games": carried_out} if settings.carry_games else {}),
               # What came from the list of starts and how those games went: the next collect's place in the list.
               **({START_LINES: start_record} if start_record is not None else {}),
               # Every game-granularity resume per process (kept vs replayed
               # openings and the replayed share, discarded torn files). A collect
               # with a resume that kept games is not digest-identical to an
               # unkilled one (shard order, batched floating point).
               "game_resumes": tally["game_resumes"],
               # Game data set aside beside the collect, never deleted, and why (only when there is any):
               # earlier attempts --redo moved (damaged_, replaced_), damaged process directories moved
               # whole and played again (discarded_), attempts refused at the seal (refused_).
               **({"moved_aside": moved_aside} if moved_aside else {}),
               # Derived and rebuildable from the sealed collects; pruned after
               # two generations. A later collect uses one only if it matches.
               "diagnostics_files": {
                   "dup_sketch": input_ref(sketch_path(run_dir, generation)),
                   "openings_seen": input_ref(_seen_path(run_dir, generation))}},
    )
    fsync_path(gen_dir)
    # Sealed: the process directories only duplicate (hard links to) the merged shards.
    shutil.rmtree(gen_dir / PROCS_DIR, ignore_errors=True)
    (gen_dir / PLAN).unlink(missing_ok=True)
    # Recorded in the manifest -- unless it was damaged: then the manifest holds only why, so the record stays.
    if not any(m.get("earlier_record_unreadable") == MOVED_ASIDE for m in recorded):
        (gen_dir / MOVED_ASIDE).unlink(missing_ok=True)
    stamp("collect_sealed", generation=generation)
    return stats


def _gen_number(collect_dir: Path) -> int:
    return int(Path(collect_dir).parent.name.split("_")[1])


def generation_shards(collect_dir: Path, *, allow_empty: bool = False) -> list[Path]:
    """One generation's shard stores in load order."""
    shards = sorted((resolve_collect_dir(collect_dir) / "shards").glob("shard_*.zarr"))
    if not shards and not allow_empty:
        raise ValueError(f"no shards in {resolve_collect_dir(collect_dir) / 'shards'}")
    return shards


def shard_row_meta(shard: Path) -> dict[str, np.ndarray]:
    """A shard's row-meta sidecar (game id, ply, opening, x hash, ...)."""
    with np.load(shard.with_name(shard.name.replace(".zarr", ".meta.npz"))) as z:
        return {k: z[k] for k in z.files}


def _declare(arrs: dict[str, Any], keys: tuple[str, ...] | None) -> dict[str, Any]:
    """Row count, dtypes and row shapes of the opened shard ``arrs``' ``keys`` (None: every field)."""
    wanted = (lambda k: True) if keys is None else (lambda k: k in keys or str(k).startswith("_"))
    return {"n": int(arrs["x"].shape[0]), "x_planes": int(arrs["x"].shape[1]),
            "policy_size": int(arrs["policy_target"].shape[1]),
            "fields": {k: (np.dtype(v.dtype), tuple(int(d) for d in v.shape[1:]))
                       for k, v in arrs.items() if wanted(k) and not str(k).startswith("_")},
            "metadata": {k: np.asarray(v) for k, v in arrs.items() if wanted(k) and str(k).startswith("_")},
            "order": [k for k in arrs if wanted(k)]}


def _shard_declaration(shard: Path, keys: tuple[str, ...] | None) -> dict[str, Any]:
    """Row count, dtypes and row shapes of a shard's ``keys`` (None: every field), without reading its rows."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        return _declare(arrs, keys)


class DecodeScratch:
    """One reader thread's reusable decode buffer for :func:`read_shard_fields`.

    A shard's fields are decoded straight into views of one byte buffer that is kept from shard to shard, so its pages
    are faulted in once per thread instead of once per shard (a fresh 250 MB ``x`` per shard is most of a decode).
    The arrays it hands out are valid until its next use: only for a caller that copies them out at once."""

    def __init__(self) -> None:
        self._buf = np.empty(0, dtype=np.uint8)

    def views(self, specs: Sequence[tuple[np.dtype, tuple[int, ...]]]) -> list[np.ndarray]:
        sizes = [-(-int(dt.itemsize * math.prod(shape)) // 64) * 64 for dt, shape in specs]
        if self._buf.size < sum(sizes):
            self._buf = np.empty(0, dtype=np.uint8)   # the old pages go before the new ones arrive
            self._buf = np.empty(sum(sizes), dtype=np.uint8)
        out, at = [], 0
        for (dt, shape), size in zip(specs, sizes, strict=True):
            nbytes = int(dt.itemsize * math.prod(shape))
            out.append(self._buf[at:at + nbytes].view(dt).reshape(shape))
            at += size
        return out


def _decode_fields(arrs: dict[str, Any], keys: tuple[str, ...] | None,
                   scratch: DecodeScratch | None = None) -> dict[str, np.ndarray]:
    """The opened shard's ``keys`` (None: every field) that it holds, decoded and content-validated.

    Only these fields are decoded; ``validate_arrays`` then runs every content check that reads one of them (with the
    flags those checks need) and only the declaration checks on the rest, which stay undecoded. The codec guard, the
    producer seal and the declaration checks of the lazy open run before, as on every shard read. The other fields'
    bytes were validated in full by the writer (``prune_storage_arrays`` runs ``validate_arrays`` before a shard is
    written), and the generation's sealed digest proves they have not changed since, wherever a reader checks it (the
    window and the read-ahead do: ``learn.verify_window_shards`` / ``ReadAhead._read_rows``). With ``scratch`` the fields are decoded
    into its buffer (same bytes: zarr decodes each whole chunk straight into the destination either way)."""
    from chess_anti_engine.replay.shard import validate_arrays

    names = [k for k in arrs if not str(k).startswith("_") and (keys is None or k in keys)]
    mixed = dict(arrs)
    # Into the reused buffer only where every element is written: zarr leaves a missing chunk untouched when the
    # array has no fill value, which there would show the previous shard's bytes.
    direct = [k for k in names if scratch is not None and getattr(arrs[k], "order", None) == "C"
              and hasattr(arrs[k], "get_basic_selection") and getattr(arrs[k], "fill_value", None) is not None]
    views = scratch.views([(np.dtype(arrs[k].dtype), tuple(int(d) for d in arrs[k].shape)) for k in direct]) \
        if scratch is not None else []
    for k, view in zip(direct, views, strict=True):
        arrs[k].get_basic_selection(Ellipsis, out=view)
        mixed[k] = view
    for k in names:
        if k not in direct:
            mixed[k] = np.asarray(arrs[k])
    # The requested keys, not only the ones present: a requested value the shard lacks must still meet the
    # orphan-flag scan (its flag set, the value missing), even when the flag itself is not requested.
    validate_arrays(mixed, content=None if keys is None else keys)
    return {k: mixed[k] for k in names}


def read_shard_fields(shard: Path, keys: tuple[str, ...] | None,
                      scratch: DecodeScratch | None = None) -> dict[str, np.ndarray]:
    """:func:`_decode_fields` of ``shard`` (the lean read :func:`gather_rows` and :func:`load_shard` use)."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        return _decode_fields(arrs, keys, scratch)


@dataclass(frozen=True)
class LoadedShard:
    """A shard read ahead of :func:`gather_rows`: exactly what it would read itself for ``keys``."""

    keys: tuple[str, ...] | None
    meta: dict[str, np.ndarray]
    declaration: dict[str, Any]
    arrays: dict[str, np.ndarray]


def load_shard(shard: Path, keys: tuple[str, ...] | None) -> LoadedShard:
    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        declaration = _declare(arrs, keys)
        arrays = _decode_fields(arrs, keys)
    return LoadedShard(keys, shard_row_meta(shard), declaration, arrays)


SHARD_READ_THREADS_ENV = "CAE_SHARD_READ_THREADS"
# Shards :func:`gather_rows` reads at once (decode, validate, copy); 1 reads them in order on the calling thread.
# Serial is the measured best on the production host: a 12-shard, 137k-row window (13 fields) took a median 4.9 s on
# 1 thread, 5.5 s on 2, 6.4 s on 3 and 7.9 s on 4. numcodecs' Blosc does release the GIL, but off the main thread it
# decodes on one internal thread instead of eight, and the rest is first-touch page faults of the window, which do
# not scale across threads here. Kept as a knob for hosts where that differs. Each extra thread holds its own decode
# buffer (one shard's requested fields: ~0.26 GB of peak memory per thread on a VO window), so 3+ threads exceed the
# old path's peak. Read from the process environment: a change needs the learn process started with it.
DEFAULT_SHARD_READ_THREADS = 1


def shard_read_threads(threads: int | None = None) -> int:
    """``threads``, else ``$CAE_SHARD_READ_THREADS``, else :data:`DEFAULT_SHARD_READ_THREADS`; at least 1."""
    if threads is None:
        raw = os.environ.get(SHARD_READ_THREADS_ENV, "").strip()
        if raw:
            if not (raw.isascii() and raw.isdigit()):
                raise ValueError(f"{SHARD_READ_THREADS_ENV}={raw!r} is not a plain positive integer")
            threads = int(raw)
        else:
            threads = DEFAULT_SHARD_READ_THREADS
    if int(threads) < 1:
        raise ValueError(f"shard read threads must be >= 1, got {threads}")
    return int(threads)


def _copy_rows(dst: np.ndarray, offset: int, src: np.ndarray, idx: np.ndarray | None) -> None:
    """``dst[offset:offset + k] = src if idx is None else src[idx]``, without the intermediate ``src[idx]``."""
    k = int(src.shape[0]) if idx is None else int(idx.size)
    view = dst[offset:offset + k]
    if idx is None:
        view[...] = src
    elif src.dtype == dst.dtype and src.shape[1:] == dst.shape[1:]:
        # Same bytes as the assignment of ``src[idx]`` (a pure copy, no cast). ``mode="clip"`` only so numpy
        # writes straight into ``out`` instead of buffering it: ``idx`` is in range (the caller checks the row count).
        np.take(src, idx, axis=0, out=view, mode="clip")
    else:
        view[...] = src[idx]


def gather_rows(groups: Sequence[Sequence[tuple[Path, np.ndarray | None]]], *,
                keys: tuple[str, ...] | None = None, pack: Sequence[bool] | None = None,
                loaded: dict[Path, LoadedShard] | None = None, threads: int | None = None,
                timing: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Fill each group's row arrays straight from its shards, in order.

    A group is a list of (shard, row mask or None for every row); the result is
    exactly what concatenating the masked per-shard arrays would give
    (``concat_arrays``: same keys and order, ``np.concatenate`` dtypes, absent
    fields zero-filled with the schema default, metadata keys equal across the
    group's shards), but the per-shard arrays never coexist with the full copy.
    ``pack[i]`` stores group i's ``x`` and ``legal_mask`` bit-packed
    (``packed_rows``: every row verified, exact rebuild per batch).
    A first pass reads only shard declarations (row count, dtype, shape) to
    preallocate; the second reads each shard once -- only the ``keys`` fields,
    with every content check of ``validate_arrays`` that reads them
    (:func:`read_shard_fields`) -- copies the wanted rows into every group that
    uses it, and drops it. Shards are read on ``threads`` threads
    (:func:`shard_read_threads`); each writes only its own rows of the
    preallocated arrays, so the result does not depend on the thread count, and
    an error is the first failing shard's in plan order. Peak memory is the
    output plus one shard's ``keys`` fields per thread. A shard in ``loaded``
    (read ahead for the same ``keys``) is taken from there, and removed from it,
    instead of being read. ``timing``, if given, receives the realised thread
    count, the shards copied (``read_ahead`` of them taken from ``loaded``) and
    the seconds of the second pass."""
    from concurrent.futures import ThreadPoolExecutor

    from chess_anti_engine.replay.shard import zeros_for_storage_field
    from chess_anti_engine.simple_rl.packed_rows import PACKED_TYPES, PackedMask, PackedPlanes, PackedRowsRefused

    if pack is not None and len(pack) != len(groups):
        raise ValueError(f"pack has {len(pack)} entries for {len(groups)} groups")
    n_threads = shard_read_threads(threads)

    loaded = {} if loaded is None else loaded
    if any(ready.keys != keys for ready in loaded.values()):
        raise ValueError("a shard was read ahead for other fields than the ones gathered")
    decl: dict[Path, dict[str, Any]] = {}
    for group in groups:
        for shard, _ in group:
            if shard not in decl:
                decl[shard] = loaded[shard].declaration if shard in loaded else _shard_declaration(shard, keys)
    outs: list[dict[str, np.ndarray]] = []
    plan: dict[Path, list[tuple[int, np.ndarray | None, int]]] = {}
    for gi, group in enumerate(groups):
        if not group:
            raise ValueError("a row group needs at least one shard")
        first = decl[group[0][0]]
        order: list[str] = []
        for shard, _ in group:
            order += [k for k in decl[shard]["order"] if k not in order]
        counts = [decl[s]["n"] if m is None else int(np.count_nonzero(m)) for s, m in group]
        for (shard, mask), _c in zip(group, counts, strict=True):
            if mask is not None and mask.shape != (decl[shard]["n"],):
                raise ValueError(f"row mask for {shard} has shape {mask.shape}, the shard has {decl[shard]['n']} rows")
        out: dict[str, Any] = {}
        packing = bool(pack[gi]) if pack is not None else False
        for k in order:
            if str(k).startswith("_"):
                values = {str(decl[s]["metadata"][k].tolist()) for s, _ in group if k in decl[s]["metadata"]}
                if len(values) != 1 or any(k not in decl[s]["metadata"] for s, _ in group):
                    raise ValueError(f"metadata {k} differs across shards: {sorted(values)}")
                out[k] = decl[group[0][0]]["metadata"][k]
                continue
            specs = []
            for s, _ in group:
                if k in decl[s]["fields"]:
                    specs.append(decl[s]["fields"][k])
                else:
                    z = zeros_for_storage_field(k, n=0, x_planes=first["x_planes"], policy_size=first["policy_size"])
                    specs.append((z.dtype, tuple(z.shape[1:])))
            if len({sh for _, sh in specs}) != 1:
                raise ValueError(f"field {k} has different row shapes across shards: {sorted({sh for _, sh in specs})}")
            if packing and k in ("x", "legal_mask"):
                if k == "x":
                    encs = {str(np.asarray(decl[s]["metadata"].get("_input_history_encoding"))) for s, _ in group}
                    if len(encs) != 1 or any("_input_history_encoding" not in decl[s]["metadata"] for s, _ in group):
                        raise PackedRowsRefused(f"packing x needs one _input_history_encoding across the group's "
                                                f"shards, got {sorted(encs)}")
                    out[k] = PackedPlanes(sum(counts), int(specs[0][1][0]), encs.pop())
                else:
                    out[k] = PackedMask(sum(counts), int(specs[0][1][0]))
                continue
            out[k] = np.empty((sum(counts), *specs[0][1]), dtype=np.result_type(*[dt for dt, _ in specs]))
        outs.append(out)
        offset = 0
        for (shard, mask), c in zip(group, counts, strict=True):
            plan.setdefault(shard, []).append((gi, mask, offset))
            offset += c
    # Taken from ``loaded`` here, on the calling thread; each reader pops its own, so a copied shard is dropped.
    ready = {shard: loaded.pop(shard).arrays for shard in plan if shard in loaded}
    read_ahead = len(ready)
    local = threading.local()   # each reader thread's DecodeScratch, dropped with this call

    def fill(shard: Path) -> None:
        arrays = ready.pop(shard, None)
        if arrays is None:
            if not hasattr(local, "scratch"):
                local.scratch = DecodeScratch()
            arrays = read_shard_fields(shard, keys, local.scratch)   # copied out below, before its next use
        n = decl[shard]["n"]
        for k, v in arrays.items():
            if int(v.shape[0]) != n:
                raise ValueError(f"{shard}: field {k} has {v.shape[0]} rows, its declaration {n}")
        for gi, mask, offset in plan[shard]:
            out: dict[str, Any] = outs[gi]
            first = decl[groups[gi][0][0]]
            idx = None if mask is None else np.flatnonzero(mask)
            for k, dst in out.items():
                if str(k).startswith("_"):
                    continue
                src = arrays[k] if k in arrays else zeros_for_storage_field(
                    k, n=n, x_planes=first["x_planes"], policy_size=first["policy_size"])
                if isinstance(dst, PACKED_TYPES):
                    dst.put(offset, src if idx is None else src[idx], where=str(shard), src_rows=idx)
                    continue
                _copy_rows(dst, offset, src, idx)
        del arrays

    t0 = time.perf_counter()
    used = min(n_threads, len(plan))
    if used <= 1:
        for shard in plan:
            fill(shard)
    else:
        with ThreadPoolExecutor(max_workers=used, thread_name_prefix="gather_rows") as pool:
            futures = [pool.submit(fill, shard) for shard in plan]
            try:
                for future in futures:   # in plan order: the error raised is the first failing shard's
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    if timing is not None:
        timing.update(threads=max(used, 1), shards=len(plan), read_ahead=read_ahead, seconds=time.perf_counter() - t0)
    return outs


def load_generation_rows(collect_dir: Path, *, keys: tuple[str, ...] | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """All shards of one generation as one set of row arrays, plus the row-meta sidecar."""
    shards = generation_shards(collect_dir)
    metas = [shard_row_meta(s) for s in shards]
    (arrays,) = gather_rows([[(s, None) for s in shards]], keys=keys)
    return arrays, {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}


def load_generation_rows_where(collect_dir: Path, select: Any, *, keys: tuple[str, ...] | None = None,
                               ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The rows ``select(shard_row_meta) -> bool mask`` keeps, from every shard of
    one generation, plus their row meta: exactly ``load_generation_rows`` followed
    by the concatenated mask, but only the selected rows are ever held (one shard
    at a time), so a 5% hold-out of a large generation costs 5% of it."""
    shards = generation_shards(collect_dir)
    metas = [shard_row_meta(s) for s in shards]
    masks = [np.asarray(select(m), dtype=bool) for m in metas]
    (arrays,) = gather_rows([list(zip(shards, masks, strict=True))], keys=keys)
    return arrays, {k: np.concatenate([m[k][mk] for m, mk in zip(metas, masks, strict=True)]) for k in metas[0]}


def concat_arrays(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Row-concatenate shard arrays; a field absent from a part is zero-filled
    with the schema's own default (flag 0), metadata keys must agree."""
    from chess_anti_engine.replay.shard import zeros_for_storage_field

    keys: list[str] = []
    for part in parts:
        for k in part:
            if k not in keys:
                keys.append(k)
    out: dict[str, np.ndarray] = {}
    x_planes = int(parts[0]["x"].shape[1])
    policy_size = int(parts[0]["policy_target"].shape[1])
    for k in keys:
        if str(k).startswith("_"):
            values = {str(np.asarray(p[k]).tolist()) for p in parts if k in p}
            if len(values) != 1 or any(k not in p for p in parts):
                raise ValueError(f"metadata {k} differs across shards: {sorted(values)}")
            out[k] = np.asarray(parts[0][k])
            continue
        cols = []
        for p in parts:
            n = int(p["x"].shape[0])
            cols.append(np.asarray(p[k]) if k in p else zeros_for_storage_field(
                k, n=n, x_planes=x_planes, policy_size=policy_size))
        out[k] = np.concatenate(cols, axis=0)
    return out


def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=-1)


def _nonzero(a: np.ndarray) -> np.ndarray:
    """``a != 0``; for float16 read off the bits (numpy compares float16 in software): every bit but the sign's."""
    if a.dtype == np.float16:
        return (a.view(np.uint16) & np.uint16(0x7FFF)) != 0
    return a != 0


def _support_cells(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Every True cell of the boolean (n, P) ``mask`` as (row, slot, column), row-major, so a row's columns keep their
    order along its slots, and the slot count of the widest row (at least 1: a row with no cell still has a slot)."""
    rows, cols = np.nonzero(mask)
    counts = np.bincount(rows, minlength=mask.shape[0])
    slots = np.arange(rows.size) - (np.cumsum(counts) - counts)[rows]
    return rows, slots, cols, max(1, int(counts.max(initial=0)))


def _dense_top1(target: np.ndarray, log_prior: np.ndarray, visits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The argmax columns of the target and of the prior over all P columns: :meth:`PolicyStatsAccumulator.add`'s
    reading for the rare rows whose maximum is not a positive number inside their support (no positive target, or
    no prior), where the first column of the maximum may lie outside it."""
    t = np.asarray(target, dtype=np.float64)
    t = t / np.maximum(t.sum(axis=1, keepdims=True), 1e-30)
    support = np.asarray(visits) >= 0
    logp = np.where(support, np.asarray(log_prior, dtype=np.float64), -np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        logp = logp - logp.max(axis=1, keepdims=True)
        prior = np.where(support, np.exp(logp), 0.0)
        prior /= prior.sum(axis=1, keepdims=True)
    return t.argmax(axis=1), prior.argmax(axis=1)


class PolicyStatsAccumulator:
    """Pooled running sums for :func:`policy_stats`, fed one row chunk at a time.

    Every output is a pooled mean, share or count over the generation's rows
    (sums and counts are accumulated; nothing is a mean of chunk means), so the
    result equals ``policy_stats`` on the concatenated rows up to float summation
    order, while memory is bounded by the chunk. A key is "present" if any chunk
    carried it (the concatenated arrays zero-fill a field a shard lacks)."""

    _VALUE_KEYS = ("root_net_value", "root_survivor_q", "root_node_q")

    def __init__(self) -> None:
        self.n_policy = 0
        self.target_entropy_sum = 0.0
        self.n_root = 0
        self.n_rows = 0
        self.present: set[str] = set()
        self.value_sum = dict.fromkeys((*self._VALUE_KEYS, "gap"), 0.0)
        self.value_n = dict.fromkeys((*self._VALUE_KEYS, "gap"), 0)
        self.sv_sum = 0.0
        self.sv_reused = 0
        self.n_width = 0
        self.support_sum = 0
        self.visited_sum = 0
        self.n_prelude = 0
        self.prelude_sum = 0
        self.n_pol_root = 0
        self.prior_entropy_sum = 0.0
        self.kl_sum = 0.0
        self.top1 = 0

    def add(self, arrays: dict[str, np.ndarray]) -> None:
        """Add one chunk of rows.

        The policy statistics are taken over each row's support only, never over all P columns: the target's nonzero
        entries, and for KL / prior entropy / top-1 also the prior's support (``root_child_visits >= 0``). Every
        column left out is one where the target is zero and the prior is zero (or -inf before the softmax), which adds
        exactly zero to every sum and cannot be a row's maximum. The values are the dense formula's; only the order of
        the additions inside a row differs, so a mean may move in its last bit or two."""
        raw_target = np.asarray(arrays["policy_target"])
        n = len(raw_target)
        self.n_rows += n
        self.present.update(k for k in (*self._VALUE_KEYS, "root_start_visits") if k in arrays)
        policy_rows = np.asarray(arrays.get("has_policy", np.ones(n)), dtype=bool)
        # Each policy row's nonzero target entries, left-aligned in an (n, width) block (zeros after them).
        nonzero = _nonzero(raw_target) & policy_rows[:, None]
        rows, slots, cols, width = _support_cells(nonzero)
        target = np.zeros((n, width))
        target[rows, slots] = raw_target[rows, cols]
        denom = np.maximum(target.sum(axis=1, keepdims=True), 1e-30)
        target /= denom
        if policy_rows.any():
            self.target_entropy_sum += float(_entropy(target[policy_rows]).sum())
        self.n_policy += int(policy_rows.sum())
        has = np.asarray(arrays.get("has_root_log_prior", np.zeros(n)), dtype=bool)
        self.n_root += int(has.sum())
        if not has.any():
            return
        for name in self._VALUE_KEYS:
            if name in arrays:
                vals = np.asarray(arrays[name], dtype=np.float64)[has]
                ok = ~np.isnan(vals)
                self.value_sum[name] += float(vals[ok].sum())
                self.value_n[name] += int(ok.sum())
        if "root_survivor_q" in arrays and "root_node_q" in arrays:
            gap = (np.asarray(arrays["root_survivor_q"], np.float64)[has]
                   - np.asarray(arrays["root_node_q"], np.float64)[has])
            ok = ~np.isnan(gap)
            self.value_sum["gap"] += float(gap[ok].sum())
            self.value_n["gap"] += int(ok.sum())
        if "root_start_visits" in arrays:
            sv = np.asarray(arrays["root_start_visits"], dtype=np.float64)[has]
            self.sv_sum += float(sv.sum())
            self.sv_reused += int((sv > 0).sum())
        legal: np.ndarray | None = None
        if "root_child_visits" in arrays:
            # Root width over FULL rows, the observation `root_full_width` must
            # move: with it on every searched child has a visit (visited ==
            # support). Fast plies skip round 0, so they are left out.
            full = has & policy_rows
            rcv = np.asarray(arrays["root_child_visits"])
            legal = rcv >= 0
            self.n_width += int(full.sum())
            self.support_sum += int(np.count_nonzero(legal, axis=1)[full].sum())
            self.visited_sum += int(np.count_nonzero(rcv > 0, axis=1)[full].sum())
        if "root_prelude_visits" in arrays:
            # root_full_width's round 0, over FULL rows (fast plies skip it).
            pre = has & policy_rows & np.asarray(arrays.get("has_root_prelude_visits", np.ones(n)), dtype=bool)
            self.n_prelude += int(pre.sum())
            self.prelude_sum += int(np.asarray(arrays["root_prelude_visits"])[pre].sum())
        has &= policy_rows
        if not has.any():
            return
        # The searched policy rows' cells where the prior has support or the target is nonzero, in a (rows, width)
        # block: off support the prior is -inf before the softmax and 0 after it, as in the dense formula.
        visits = np.asarray(arrays["root_child_visits"])
        log_prior = np.asarray(arrays["root_log_prior"])
        cells = ((visits >= 0 if legal is None else legal) | nonzero) & has[:, None]
        rows, slots, cols, width = _support_cells(cells)
        searched = np.flatnonzero(has)
        block = (np.cumsum(has) - 1)[rows]  # each cell's row in the block
        shape = (len(searched), width)
        support = np.zeros(shape, dtype=bool)
        support[block, slots] = visits[rows, cols] >= 0
        logp = np.full(shape, -np.inf)
        logp[block, slots] = np.where(support[block, slots], log_prior[rows, cols].astype(np.float64), -np.inf)
        t = np.zeros(shape)
        t[block, slots] = raw_target[rows, cols].astype(np.float64) / denom[rows, 0]
        column = np.zeros(shape, dtype=np.intp)
        column[block, slots] = cols
        logp = logp - logp.max(axis=1, keepdims=True)
        prior = np.where(support, np.exp(logp), 0.0)
        prior /= prior.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(t > 0, t * (np.log(np.where(t > 0, t, 1.0)) - np.log(np.where(prior > 0, prior, 1e-300))), 0.0).sum(axis=1)
        self.n_pol_root += int(has.sum())
        self.prior_entropy_sum += float(_entropy(prior).sum())
        self.kl_sum += float(kl.sum())
        # A row's first maximal column lies in its cells when that maximum is positive; otherwise (no positive
        # target, or no prior: NaN) it is read over all P columns, as the dense formula reads it.
        index = np.arange(len(searched))
        t_top, p_top = column[index, t.argmax(axis=1)], column[index, prior.argmax(axis=1)]
        odd = ~((t.max(axis=1) > 0) & (prior.max(axis=1) > 0))
        if odd.any():
            r = searched[odd]
            t_top[odd], p_top[odd] = _dense_top1(raw_target[r], log_prior[r], visits[r])
        self.top1 += int((t_top == p_top).sum())

    def state(self) -> dict[str, Any]:
        """Every running sum, as JSON keeps it (a Python float survives JSON bit for bit)."""
        return {k: sorted(v) if isinstance(v, set) else v for k, v in vars(self).items()}

    def merge(self, state: dict[str, Any]) -> None:
        """Add another accumulator's ``state``. Merging chunks' states in order gives the very bits that adding the
        chunks in order gives: ``add`` adds one number to each sum, and a chunk's own sum is that number."""
        for k, v in vars(self).items():
            if isinstance(v, set):
                v.update(state[k])
            elif isinstance(v, dict):
                for name in v:
                    v[name] += state[k][name]
            else:
                setattr(self, k, v + state[k])

    def result(self) -> dict[str, float]:
        out: dict[str, float] = {
            "target_entropy": self.target_entropy_sum / self.n_policy if self.n_policy else math.nan,
            "policy_rows": self.n_policy,
            "root_stats_rows": self.n_root,
            # Exact root shortcuts (solved / tablebase / single-move / #1410's pruned-draw
            # fallback) carry no statistics; their value target falls back (learn.py).
            "rows_without_root_stats": self.n_rows - self.n_root,
        }
        # Value diagnostics over every searched row; policy diagnostics (below)
        # over policy rows only -- a fast ply's stored target is masked.
        if not self.n_root:
            return out
        for name in self._VALUE_KEYS:
            if name in self.present:    # nanmean: the mean of the non-NaN values, NaN if none
                out[f"mean_{name}"] = self.value_sum[name] / self.value_n[name] if self.value_n[name] else math.nan
        if {"root_survivor_q", "root_node_q"} <= self.present:
            out["mean_survivor_minus_node_q"] = (self.value_sum["gap"] / self.value_n["gap"]
                                                 if self.value_n["gap"] else math.nan)
        if "root_start_visits" in self.present:
            out.update(mean_root_start_visits=self.sv_sum / self.n_root, reused_root_share=self.sv_reused / self.n_root)
        if self.n_width:
            out.update(mean_root_support_children=self.support_sum / self.n_width,
                       mean_root_visited_children=self.visited_sum / self.n_width)
        if self.n_prelude:
            out["mean_root_prelude_visits"] = self.prelude_sum / self.n_prelude
        if not self.n_pol_root:
            return out
        out.update(prior_entropy=self.prior_entropy_sum / self.n_pol_root, kl_target_prior=self.kl_sum / self.n_pol_root,
                   top1_agreement=self.top1 / self.n_pol_root)
        return out


STATS_CHUNK_ROWS = 8192   # float64 N x 1858 temporaries: ~120 MiB each at this size


def policy_stats(arrays: dict[str, np.ndarray], *, chunk_rows: int = STATS_CHUNK_ROWS) -> dict[str, float]:
    """Target/prior entropy, KL(target||prior) and top-1 agreement, from root stats
    (pooled over ``chunk_rows``-row chunks; see :class:`PolicyStatsAccumulator`)."""
    acc = PolicyStatsAccumulator()
    n = len(arrays["policy_target"])
    for a in range(0, n, max(1, int(chunk_rows))):
        acc.add({k: (v if str(k).startswith("_") else v[a:a + chunk_rows]) for k, v in arrays.items()})
    if n == 0:
        acc.add(arrays)
    return acc.result()


GENERATION_STATS_KEYS = ("policy_target", "wdl_target", "has_policy", "root_log_prior", "has_root_log_prior",
                         "root_child_visits", "has_root_child_visits", "root_net_value", "root_survivor_q",
                         "root_node_q", "root_start_visits", "search_budget", "has_search_budget",
                         "root_prelude_visits", "has_root_prelude_visits",
                         # present only in a collect with short_value_horizons (the flag alone is read)
                         SHORT_VALUE_FLAG)


def _stats_fields(shard: Path) -> list[str]:
    """The statistics keys ``shard`` carries."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        return [k for k in GENERATION_STATS_KEYS if k in arrs]


def shard_row_stats(shard: Path, fields: Sequence[str], *, chunk_rows: int = STATS_CHUNK_ROWS) -> dict[str, Any]:
    """One shard's part of :func:`stream_generation_row_stats`, over ``fields`` (one it lacks reads as zeros).

    The chunks' sums are kept apart, not added up: floating-point addition depends on its order, and the generation's
    sums must have the same bits whoever read the shard."""
    (arrays,) = gather_rows([[(shard, None)]], keys=tuple(fields))
    return row_stats_record(arrays, fields, chunk_rows=chunk_rows)


def written_row_stats(shard: Path, arrays: Mapping[str, np.ndarray], *,
                      chunk_rows: int = STATS_CHUNK_ROWS) -> dict[str, Any]:
    """``shard_row_stats(shard, _stats_fields(shard))``, from ``arrays``: the arrays this process has just written to
    ``shard``, held in memory instead of read back. The fields are the ones the shard on disk carries (the writer
    drops an optional field no row has), and each must have the declared shape and dtype; the store keeps the values
    as given, so the record is the one a read-back gives, bit for bit."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _meta):
        fields = [k for k in GENERATION_STATS_KEYS if k in arrs]
        declared = {k: (tuple(arrs[k].shape), np.dtype(arrs[k].dtype)) for k in fields}
    held = {k: np.asarray(arrays[k]) for k in fields}
    if wrong := [k for k, v in held.items() if (v.shape, v.dtype) != declared[k]]:
        raise ValueError(f"{shard}: the arrays held for {wrong} are not the ones written")
    return row_stats_record(held, fields, chunk_rows=chunk_rows)


def row_stats_record(arrays: Mapping[str, np.ndarray], fields: Sequence[str], *,
                     chunk_rows: int = STATS_CHUNK_ROWS) -> dict[str, Any]:
    """The record of :func:`shard_row_stats` from one shard's arrays (a field of ``fields`` they lack reads as
    zeros; keys starting with ``_`` are metadata and are skipped)."""
    from chess_anti_engine.replay.shard import zeros_for_storage_field

    arrays = dict(arrays)
    rows = int(arrays["policy_target"].shape[0])
    for k in fields:
        if k not in arrays:
            arrays[k] = zeros_for_storage_field(k, n=rows, x_planes=1, policy_size=int(arrays["policy_target"].shape[1]))
    chunks = []
    for a in range(0, rows, max(1, int(chunk_rows))):
        acc = PolicyStatsAccumulator()
        acc.add({k: v[a:a + chunk_rows] for k, v in arrays.items() if not str(k).startswith("_")})
        chunks.append(acc.state())
    budgets: dict[str, int] = {}
    if "search_budget" in arrays:
        b = np.asarray(arrays["search_budget"])[np.asarray(arrays["has_search_budget"], dtype=bool)]
        budgets = {str(int(v)): int(c) for v, c in zip(*np.unique(b, return_counts=True), strict=True)}
    return {"rows": rows, "fields": list(fields), "chunk_rows": int(chunk_rows), "chunks": chunks, "budgets": budgets,
            "short_value_rows": (int(np.count_nonzero(np.asarray(arrays[SHORT_VALUE_FLAG])))
                                 if SHORT_VALUE_FLAG in arrays else 0)}


def stream_generation_row_stats(collect_dir: Path, *, chunk_rows: int = STATS_CHUNK_ROWS, allow_empty: bool = False,
                                banked: Sequence[dict[str, Any] | None] = (),
                                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """``policy_stats`` plus the search-budget row counts and the row count over
    one generation, ONE SHARD AT A TIME (never ``x``, never the whole
    generation): peak memory is one shard's stats keys plus one chunk's
    float64 temporaries. Also returns the concatenated row-meta sidecar.

    ``banked``: each shard's ``shard_row_stats`` in load order, None where there is none. A shard is read here when it
    has no record, or when its record covers other fields than the generation's shards carry together."""
    shards = generation_shards(collect_dir, allow_empty=allow_empty)
    if banked and len(banked) != len(shards):
        raise ValueError(f"{collect_dir}: {len(banked)} banked shard statistics for {len(shards)} shards")
    if not shards:
        return {"rows": 0, "policy": PolicyStatsAccumulator().result()}, {
            "game_id": np.empty(0, dtype=np.int64), "ply_index": np.empty(0, dtype=np.int32),
            "x_hash": np.empty(0, dtype=np.uint64), "tb_policy_override": np.empty(0, dtype=np.bool_),
        }
    records = [r if r is not None and r["chunk_rows"] == int(chunk_rows) else None for r in banked or [None] * len(shards)]
    present: list[str] = []
    for s, r in zip(shards, records, strict=True):  # union of fields, as the concatenated arrays would carry them
        present += [k for k in (_stats_fields(s) if r is None else r["fields"]) if k not in present]
    acc = PolicyStatsAccumulator()
    budgets: dict[int, int] = {}
    metas: list[dict[str, np.ndarray]] = []
    n = 0
    short_value_rows = 0
    for s, r in zip(shards, records, strict=True):
        meta = shard_row_meta(s)
        if r is None or set(r["fields"]) != set(present):
            r = shard_row_stats(s, present, chunk_rows=chunk_rows)
        rows = int(r["rows"])
        if len(meta["x_hash"]) != rows:
            raise ValueError(f"{s}: {rows} rows but its meta sidecar has {len(meta['x_hash'])}")
        for chunk in r["chunks"]:
            acc.merge(chunk)
        for v, c in r["budgets"].items():
            budgets[int(v)] = budgets.get(int(v), 0) + int(c)
        short_value_rows += int(r["short_value_rows"])
        metas.append(meta)
        n += rows
    out: dict[str, Any] = {"rows": n, "policy": acc.result()}
    if "search_budget" in present:
        out["rows_by_search_budget"] = {str(v): budgets[v] for v in sorted(budgets)}
    if SHORT_VALUE_FLAG in present:
        out["short_value_rows"] = short_value_rows
    return out, {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}


OPENINGS_SEEN_DIR = "openings_seen"


def _diagnostic_ok(run_dir: Path, generation: int, name: str, path: Path) -> bool:
    """A run-level diagnostics file (duplicate sketch, openings seen) is used
    only if the sealed collect of ``generation`` recorded exactly this file;
    otherwise (a superseded or interrupted collect wrote it) it is rebuilt
    from the sealed collects."""
    from chess_anti_engine.simple_rl.common import read_manifest

    manifest = read_manifest(Path(run_dir) / f"gen_{generation:04d}" / "collect")
    ref = ((manifest or {}).get("diagnostics_files") or {}).get(name)
    return bool(ref) and sha256_file(path) == ref["sha256"]


def _seen_path(run_dir: Path, generation: int) -> Path:
    return Path(run_dir) / OPENINGS_SEEN_DIR / f"through_gen_{generation:04d}.npy"


def openings_seen_before(run_dir: Path, generation: int, previous: list[Path]) -> np.ndarray:
    """Sorted unique opening ids played in generations < g (bounded by the
    book size). Read from the file generation g-1 wrote, else rebuilt."""
    path = _seen_path(run_dir, generation - 1)
    if generation > 1 and path.is_file() and _diagnostic_ok(run_dir, generation - 1, "openings_seen", path):
        return np.load(path, allow_pickle=False)
    ids: set[str] = set()
    for p in previous:
        for r in (resolve_collect_dir(p) / GAMES).read_text().splitlines():
            if r.strip():
                ids.add(json.loads(r)["opening_id"])
    return np.asarray(sorted(ids), dtype=str)


def dup_sketch_before(run_dir: Path, generation: int, previous: list[Path], budget: int) -> Any:
    from chess_anti_engine.simple_rl.dup_sketch import DupSketch

    path = sketch_path(run_dir, generation - 1)
    if generation > 1 and path.is_file() and _diagnostic_ok(run_dir, generation - 1, "dup_sketch", path):
        return DupSketch.load(path, budget=budget)
    sketch = DupSketch(budget=budget)
    for p in sorted(previous, key=_gen_number):
        for m in sorted((resolve_collect_dir(p) / "shards").glob("shard_*.meta.npz")):
            with np.load(m) as z:
                sketch.add(z["x_hash"])
    return sketch


def generation_stats(collect_dir: Path, *, previous: list[Path], generation: int | None = None,
                     settings: CollectSettings | None = None,
                     banked: Sequence[dict[str, Any] | None] = ()) -> dict[str, Any]:
    collect_dir = Path(collect_dir)
    games = [json.loads(r) for r in (collect_dir / GAMES).read_text().splitlines() if r.strip()]
    # Streamed shard by shard: memory independent of the generation's size (the
    # whole-generation load OOM-killed the pilot's 762k-row seal at ~84 GB RSS).
    allow_empty = bool(settings is not None and settings.sf_opponent_no_train_rows and all(g["rows"] == 0 for g in games))
    row_stats, meta = stream_generation_row_stats(collect_dir, allow_empty=allow_empty, banked=banked)
    n = int(row_stats["rows"])
    results = [g["result"] for g in games]
    w, d, l_ = results.count("1-0"), results.count("1/2-1/2"), results.count("0-1")
    hashes = np.asarray(meta["x_hash"], dtype=np.uint64)
    from chess_anti_engine.simple_rl.dup_sketch import prune

    generation = _gen_number(collect_dir) if generation is None else int(generation)
    run_dir = collect_dir.parent.parent
    budget = int(settings.dup_sketch_budget) if settings is not None else 4_000_000
    start_ply = {int(g["game_id"]): int(g["start_ply"]) for g in games}
    ply_after_book = np.asarray([int(p) - start_ply[int(gid)] for gid, p in zip(meta["game_id"], meta["ply_index"],
                                                                                 strict=True)], dtype=np.int64)
    sketch = dup_sketch_before(run_dir, generation, previous, budget)
    dup = sketch.estimate(hashes, ply_after_book)
    sketch.add(hashes)
    sketch.save(sketch_path(run_dir, generation))
    prune(run_dir, keep_from=generation - 1)
    seen = openings_seen_before(run_dir, generation, previous)
    ids = np.asarray([g["opening_id"] for g in games], dtype=str)
    earlier = np.isin(ids, seen)
    seen_after = np.union1d(seen, ids)
    _seen_path(run_dir, generation).parent.mkdir(parents=True, exist_ok=True)
    np.save(_seen_path(run_dir, generation), seen_after, allow_pickle=False)
    for old in (run_dir / OPENINGS_SEEN_DIR).glob("through_gen_*.npy"):
        if int(old.stem.rsplit("_", 1)[1]) < generation - 1:
            old.unlink(missing_ok=True)
    exact = bool(settings is not None and settings.exact_repeat_vs_previous)
    exact_rate = None
    if exact:
        prev: set[int] = set()
        for p in previous:
            for m in sorted((resolve_collect_dir(p) / "shards").glob("shard_*.meta.npz")):
                with np.load(m) as z:
                    prev.update(int(h) for h in z["x_hash"])
        exact_rate = (sum(1 for h in hashes if int(h) in prev) / max(1, n)) if previous else 0.0
    stats: dict[str, Any] = {
        "games": len(games), "rows": n,
        "white_wins": w, "draws": d, "black_wins": l_,
        "decisive_rate": (w + l_) / max(1, len(games)),
        "draw_rate": d / max(1, len(games)),
        "mean_game_plies": float(np.mean([g["total_plies"] for g in games])) if games else math.nan,
        "mean_plies_after_book": float(np.mean([g["total_plies"] - g["start_ply"] for g in games])) if games else math.nan,
        "mate_count": sum(1 for g in games if g["mate"]),
        "tb_adjudicated_share": sum(1 for g in games if g["resolution"] == "tablebase_adjudication") / max(1, len(games)),
        "cap_reached_games": sum(1 for g in games if g["cap_reached"]),
        "unresolved_games": sum(1 for g in games if g["resolution"] == "unresolved"),
        "tb_policy_override_rows": int(np.asarray(meta["tb_policy_override"]).sum()),
        "repeat_rate_within": 1.0 - len({int(h) for h in hashes}) / n if n else 0.0,
        # Constant-memory estimate (dup_sketch.py) unless the exact set is asked for.
        "repeat_rate_vs_previous": (exact_rate if exact_rate is not None
                                    else (dup["rate"] if previous else 0.0)),
        "repeat_rate_vs_previous_method": "exact" if exact else "threshold_sample",
        "repeat_rate_vs_previous_estimate": dup,
        "repeat_rate_vs_previous_exact": exact_rate,
        "openings_played_in_earlier_generation_share": float(earlier.mean()) if ids.size else math.nan,
        "distinct_openings_played_so_far": int(seen_after.size),
        "previous_generations_compared": len(previous),
        "unique_openings": len({g["opening_id"] for g in games}),
    }
    stats.update(row_stats["policy"])
    if settings is not None and settings.resign_threshold is not None:
        from chess_anti_engine.selfplay.resign import resign_generation_stats

        stats["resign"] = resign_generation_stats(
            games, threshold=float(settings.resign_threshold), consecutive=int(settings.resign_consecutive),
            min_ply=int(settings.resign_min_ply), playthrough=float(settings.resign_playthrough),
            false_max=float(settings.resign_false_max))
    if "rows_by_search_budget" in row_stats:
        stats["rows_by_search_budget"] = row_stats["rows_by_search_budget"]
    if settings is not None and settings.short_value_horizons:
        # Counted off the written rows' own flag (0 when no shard carries the field), never off the setting.
        flagged = int(row_stats.get("short_value_rows", 0))
        # Per game, what finalize found (games.jsonl). A null is a game that built no rows: counted in none of these.
        if any("short_value" not in g or (g["short_value"] is None and g["rows"]) for g in games):
            raise ValueError("short_value_horizons is on but a game records no short-term value coverage: redo the "
                             "collect")
        covered = [g["short_value"] for g in games if g["short_value"] is not None]
        gaps = dict.fromkeys(SHORT_VALUE_GAP_CAUSES, 0)
        for c in covered:
            if c["gap_cause"] is not None:
                gaps[c["gap_cause"]] += 1
        stats["short_value"] = {"horizons": list(parse_short_value_horizons(settings.short_value_horizons)),
                                "rows": flagged, "of_rows": n, "rows_without_target": n - flagged,
                                "games_with_gap": gaps,
                                "single_reply_plies": sum(c["single_reply_plies"] for c in covered)}
    return stats
