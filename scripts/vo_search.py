"""What one sealed collect's own rows and counters show about the search that played it: the Q scale, the batch, the
width and the rule below the root.

A setting in a manifest proves nothing about the search, so run VO reads two things that only the search can have left
(docs/experiments, the VO record, "The live proof"). Used by scripts/vo_checks.py. CPU only: the engine's search module
imports torch, nothing here puts anything on a device.

The Q scale (GumbelConfig.q_spread_floor, the least spread of the completed Q that the rescale divides by). Every full
row stores its root: log prior, child visits and Q, the net's value, the move the halving kept, and the policy target.
  - the stored target: rebuilt from the stored root at the registered floor it must come out equal, and on many rows
    it must differ from the target of the other scale (the legacy 1e-8, or 2.0 for a line at 1e-8);
  - the halving in the C search: the kept move's score is never far below its last rival's under the rule the search
    ran (only their Gumbel noise lies between; for two given moves a difference above 8 has a chance of 1 in 3,000). Scored by the
    legacy rule, a fixed-scale search keeps such a move often and a legacy search never.

The batch (SearchConfig.gumbel_target_batch): evaluator calls per ply, against the same number at the line's fork. The
fixed scale alone raises them too, so a smaller batch must show more than the scale can.

The width (CollectSettings.topk, the root moves the halving starts with), read only in a run where a line changes it: a
search at topk k considers min(k, legal) root moves and at 100 searches visits every one of them, so a full row of it
shows at most k visited root children, and a line at M's 16 must show more than 8 on nearly every row with 9 or more
legal moves.

The rule below the root (CollectSettings.interior_raw_value, or full_tree False with c_puct and fpu_reduction: PUCT
below the Gumbel root), read only in a run where a line changes it: the C search counts every selection step it takes
below a root by the rule that took it (``_mcts_tree.interior_stats``), and each collect process banks its own counts in
``stats.json``. A line on a rule must show its steps in every process, at least ``STEPS_A_ROW_MIN`` per stored row, and
none of the other rule; a line on neither shows none of either. The counts tell which rule ran, not its constants:
the collector's tests prove that c_puct and fpu_reduction reach the search.

Only these collect changes can be proven here; ``tellable`` refuses any other.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

from scripts.carry_checks import plies_played
from scripts.tied_phase_checks import require

LEGACY_FLOOR, FIXED_SCALE = 1e-8, 2.0
FLOOR_MIN = 1.0  # a floor below this moves too few targets to be told from the legacy one by a wide margin
BLOCK = 512  # rows read of each shard, one stored chunk near its middle; every collect process writes its own shards
# Below this spread of the visited children's Q the legacy target is the rounding noise of the stored float32 Q (decided
# positions, about 1% of VN's rows): such a row rebuilds at no floor and is left out.
SPREAD_MIN = 1e-3
SAME, APART = 0.01, 0.05  # largest difference of one move's probability (targets are stored as float16)
SAME_MIN, TELLING_MIN = 0.99, 0.10  # shares of the rows read
BEHIND = 8.0  # logits
BEHIND_OWN_MAX, BEHIND_LEGACY_MIN = 0.002, 0.004  # measured: the record's "live proof"
# Calls per ply against the fork's. VN's generations lie within 0.97 to 1.06 of their line's last. At the default batch the
# fixed scale alone raised them by 10 to 28% (the review of #2060, real net), so a line on it has more room upwards, and a
# line with a batch must show more than that: the two ranges do not overlap. At 256 or less at least 1.5 is expected (1.7
# simulated with every board live); a larger batch is not registrable here.
CALLS_SAME, CALLS_SAME_FIXED, CALLS_MORE, BATCH_MAX = (0.8, 1.25), (0.8, 1.4), 1.4, 256
# The same three for a generation with carried games against a fork without them: no board drains, so the drain tail's
# small batches, which the bands above include on both sides, fall away on one. Set from the carry reference cell
# (two carried generations after a closed one, design section 6 item 4) in a commit before a claim; until then None, and
# a run with carried games is refused at its claim (vo_control.registered_start).
CARRY_BANDS: tuple[tuple[float, float], tuple[float, float], float] | None = None  # (same, same_fixed, more)
# The width. M's topk, and the narrower ones the proof can tell from it: at most 8, so that M's more than 8 visited root
# children on rows with 9 or more legal moves cannot pass for them. On VN's M and H every full row read (32,488, from 12
# sealed generations) showed exactly min(16, legal) visited children: 100% of those with 9+ legal moves showed more than 8.
M_TOPK, TOPK_RANGE, WIDE_LEGAL = 16, (2, 8), 9
WIDE_MIN = 0.9  # least share of a topk-16 line's rows with 9+ legal moves that show more than 8 visited children
NARROW_ROWS_MIN = 0.5  # least share of a narrower line's rows with more legal moves than its topk: the cap must bind
EXACT_MIN = 0.9  # least share of the rows with more legal moves than topk that show exactly topk visited root children
# The rule below the root: the collect settings of a PUCT descent (all three are changed together), and the C search's
# counts of the selection steps each rule took (CollectSettings' off values: interior_raw_value False, full_tree True).
INTERIOR_PUCT = ("full_tree", "c_puct", "fpu_reduction")
INTERIOR = ("interior_raw_value", *INTERIOR_PUCT)
INTERIOR_COUNTS = ("raw_value_selections", "puct_selections")
# A search of 100 at topk 16 takes at least 100 - 2 x 16 = 68 counted steps below the root wherever no root move ends the
# game: a root move's first visit evaluates it, its second takes a frontier pick (every reply unvisited: the highest
# prior, which no rule chooses and nothing counts), and each later visit at least one counted step. On the tiny net, 100 /
# 16 searches at a quarter full, the network value's took 99 a stored (full) row and the PUCT descent's 102. The least
# leaves room for rows whose root moves end games or are solved by tablebases.
STEPS_A_ROW_MIN = 20.0
PROVABLE = frozenset({"q_spread_floor", "gumbel_target_batch", "topk", *INTERIOR})  # the collect changes these proofs tell


def _interior_tellable(changed: dict) -> bool:
    """A rule below the root the counters can tell: the network value on (never set off, which is no change), or a
    PUCT descent with all three of its settings and constants the collect accepts, and never the two together."""
    raw = "interior_raw_value" in changed
    puct = {k: changed[k] for k in INTERIOR_PUCT if k in changed}
    if raw and puct:
        return False
    if raw:
        return changed["interior_raw_value"] is True
    if puct:
        c, f = puct.get("c_puct"), puct.get("fpu_reduction")
        return (set(puct) == set(INTERIOR_PUCT) and puct["full_tree"] is False
                and type(c) is float and math.isfinite(c) and c > 0
                and type(f) is float and math.isfinite(f) and f >= 0)
    return True


def tellable(changed: dict) -> bool:
    """Whether the proofs below can tell a line with these collect changes from M's search: a floor that moves enough
    targets, a batch that moves the evaluator's calls by more than generations differ, a topk narrow enough for the
    visited root children to show it, and a rule below the root the search's own counts show. Any other collect change
    is refused: nothing here would prove it acted."""
    floor, batch = changed.get("q_spread_floor", FIXED_SCALE), changed.get("gumbel_target_batch", 1)
    topk = changed.get("topk", TOPK_RANGE[1])
    return (set(changed) <= PROVABLE and type(floor) is float and FLOOR_MIN <= floor <= FIXED_SCALE
            and type(batch) is int and 1 <= batch <= BATCH_MAX
            and type(topk) is int and TOPK_RANGE[0] <= topk <= TOPK_RANGE[1]
            and _interior_tellable(changed))


def topk_told(table: dict[str, dict]) -> bool:
    """Whether the width is read in a run of this table: only when one of its lines changes topk."""
    return any("topk" in v["collect"] for v in table.values())


def interior_told(table: dict[str, dict]) -> bool:
    """Whether the rule below the root is read in a run of this table: only when one of its lines changes it."""
    return any(set(INTERIOR) & set(v["collect"]) for v in table.values())


def interior_rule(collect: dict) -> str | None:
    """The count a line's collect settings must show steps of: ``raw_value_selections`` with the network value on,
    ``puct_selections`` under a PUCT descent, None under the Gumbel rule with the running mean (M's)."""
    if collect.get("interior_raw_value", False):
        return "raw_value_selections"
    if collect.get("full_tree", True) is False:
        return "puct_selections"
    return None


def _rows(shard: Path) -> dict:
    """The rows of one block of the shard whose target is the search's own (no solved root, no tablebase override)."""
    import numpy as np

    from chess_anti_engine.replay.shard import open_shard_arrays

    names = ("policy_target", "has_policy", "has_root_log_prior", "root_log_prior", "root_child_q", "root_child_visits",
             "root_net_value", "root_survivor_index")
    with np.load(shard.with_name(shard.name.replace(".zarr", ".meta.npz"))) as z:
        override = z["tb_policy_override"].astype(bool)
    lo = len(override) // 2 // BLOCK * BLOCK
    with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _):
        block = {k: np.asarray(arrays[k][lo:lo + BLOCK]) for k in names}
    own = block["has_policy"].astype(bool) & block["has_root_log_prior"].astype(bool) & ~override[lo:lo + BLOCK]
    return {k: v[own] for k, v in block.items()}


def scale_shown(line: str, collect: Path, floor: float) -> dict:
    """Prove from the sealed shards that ``line``'s targets and its search used ``floor`` and no other scale."""
    import numpy as np

    from chess_anti_engine.mcts.gumbel import _completed_q_transform
    from chess_anti_engine.simple_rl.retarget import gumbel_cfg_for, rebuild_rows

    manifest = json.loads((collect / "manifest.json").read_bytes())
    cfg = gumbel_cfg_for(manifest, target_q_rescale=manifest["config"]["settings"]["target_q_rescale"])
    other = FIXED_SCALE if floor == LEGACY_FLOOR else LEGACY_FLOOR
    rules = {f: replace(cfg, q_spread_floor=f) for f in (floor, other)}
    off, apart, behind = [], [], {LEGACY_FLOOR: [], floor: []}
    for shard in sorted((collect / "shards").glob("shard_*.zarr")):
        a = _rows(shard)
        rebuilt = {f: rebuild_rows(a, {}, rule)[0].astype(np.float64) for f, rule in rules.items()}
        stored = a["policy_target"].astype(np.float64)
        for i in range(len(stored)):
            on = np.flatnonzero(a["root_child_visits"][i] >= 0)
            visits, q = a["root_child_visits"][i][on], a["root_child_q"][i][on].astype(np.float64)
            if np.ptp(q[visits > 0]) < SPREAD_MIN:
                continue
            off.append(np.abs(stored[i] - rebuilt[floor][i]).max())
            apart.append(np.abs(rebuilt[other][i] - rebuilt[floor][i]).max())
            kept = np.flatnonzero(on == a["root_survivor_index"][i])
            if not len(kept):
                continue
            rival = int(np.argmax(np.where(np.arange(len(on)) == kept[0], -1, visits)))
            log_prior = a["root_log_prior"][i][on].astype(np.float64)
            for f in behind:
                score = log_prior + _completed_q_transform(
                    actions=on, priors=np.exp(log_prior), visits=visits, qvalues=q, root=True,
                    raw_value=float(a["root_net_value"][i]), cfg=replace(cfg, q_spread_floor=f))
                behind[f].append(score[rival] - score[kept[0]])
    require(len(off) > 0, f"{line}: no full row to read the Q scale from")
    out = {"floor": floor, "rows_read": len(off), "target_is_this_floors": float(np.mean(np.array(off) <= SAME)),
           "target_tells_from_other": float(np.mean(np.array(apart) > APART)), "other_floor": other,
           "kept_move_far_behind": float(np.mean(np.array(behind[floor]) > BEHIND)),
           "kept_move_far_behind_by_legacy": float(np.mean(np.array(behind[LEGACY_FLOOR]) > BEHIND))}
    require(out["target_is_this_floors"] >= SAME_MIN, f"{line}: the stored policy targets are not those of floor {floor}: {out}")
    require(out["target_tells_from_other"] >= TELLING_MIN, f"{line}: the rows do not tell floor {floor} from {other}: {out}")
    require(out["kept_move_far_behind"] <= BEHIND_OWN_MAX
            and (floor == LEGACY_FLOOR or out["kept_move_far_behind_by_legacy"] >= BEHIND_LEGACY_MIN),
            f"{line}: the halving did not score on floor {floor}: {out}")
    return out


def _visits(shard: Path):
    """Root child visits (-1 on an illegal move) of every row of the shard whose target is the search's own."""
    import numpy as np

    from chess_anti_engine.replay.shard import open_shard_arrays

    with np.load(shard.with_name(shard.name.replace(".zarr", ".meta.npz"))) as z:
        override = z["tb_policy_override"].astype(bool)
    with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _):
        own = (np.asarray(arrays["has_policy"]).astype(bool) & np.asarray(arrays["has_root_log_prior"]).astype(bool)
               & ~override)
        return np.asarray(arrays["root_child_visits"])[own]


def width_shown(line: str, collect: Path, topk: int, roots: list | None = None) -> dict:
    """Prove from the stored roots of every full row of the sealed shards that ``line`` searched at ``topk`` root moves:
    never more visited root children than that, exactly that many on nearly every row with more legal moves, and for M's
    16 more than 8 wherever 9 or more moves were legal. (A generation's rows read in about a second.) ``roots``: ``_visits``
    of every shard, when the caller has read them."""
    import numpy as np

    visited, legal = [], []
    for visits in (_visits(x) for x in sorted((collect / "shards").glob("shard_*.zarr"))) if roots is None else roots:
        visited.append((visits > 0).sum(axis=1))
        legal.append((visits >= 0).sum(axis=1))
    require(len(visited) > 0, f"{line}: no full row to read the width from")
    v, n = np.concatenate(visited), np.concatenate(legal)
    wide = n >= WIDE_LEGAL
    out = {"topk": topk, "rows_read": len(v), "most_visited": int(v.max()) if len(v) else 0,
           "rows_with_more_legal_than_topk": float(np.mean(n > topk)) if len(v) else 0.0,
           "more_than_8_visited_where_9_legal": float(np.mean(v[wide] > WIDE_LEGAL - 1)) if wide.any() else 0.0}
    more = n > topk
    out["exactly_topk_where_more_legal"] = float(np.mean(v[more] == topk)) if more.any() else 0.0
    require(len(v) > 0 and out["most_visited"] <= topk, f"{line}: more root children visited than topk {topk}: {out}")
    if topk == M_TOPK:
        require(out["more_than_8_visited_where_9_legal"] >= WIDE_MIN, f"{line}: the roots do not show topk {topk}: {out}")
    else:
        require(TOPK_RANGE[0] <= topk <= TOPK_RANGE[1] and out["rows_with_more_legal_than_topk"] >= NARROW_ROWS_MIN,
                f"{line}: too few rows to show topk {topk}: {out}")
    # the width exactly, whatever the capacity check says: a search at 100 visits every one of its topk candidates
    require(out["exactly_topk_where_more_legal"] >= EXACT_MIN,
            f"{line}: too few rows with more legal moves than topk {topk} show exactly that many visited: {out}")
    return out


def interior_shown(line: str, stats: dict, collect: dict) -> dict:
    """Prove from the C search's own counts, banked per process in the sealed ``stats.json``, which rule chose the moves
    below the root in ``line``'s collect: the one its settings ``collect`` name, in every process and at least
    ``STEPS_A_ROW_MIN`` steps per stored row, and never the other; on neither, no step of either."""
    rule = interior_rule(collect)
    banked, per = stats.get("interior_stats"), [p.get("interior_stats") for p in stats.get("procs") or []]
    require(isinstance(banked, dict) and set(banked) == set(INTERIOR_COUNTS) and len(per) > 0
            and all(isinstance(p, dict) and set(p) == set(INTERIOR_COUNTS) for p in per),
            f"{line}: the collect banked no counts of the rule below the root")
    total: dict[str, int] = dict(banked or {})
    each: list[dict[str, int]] = [dict(p or {}) for p in per]
    require(total == {k: sum(p[k] for p in each) for k in INTERIOR_COUNTS},
            f"{line}: the processes' counts of the rule below the root do not sum to the collect's")
    rows = int(stats["rows"])
    steps = total[rule] / rows if rule and rows else 0.0
    out = {"rule": rule or "gumbel", **total, "processes": [p[rule] for p in each] if rule else [], "steps_a_row": steps}
    for count in INTERIOR_COUNTS:
        if count != rule:
            require(total[count] == 0, f"{line}: steps of a rule below the root it is not set to ({count}): {out}")
    if rule:
        require(rows > 0 and all(p[rule] > 0 for p in each) and steps >= STEPS_A_ROW_MIN,
                f"{line}: too few steps of the rule below the root it is set to ({rule}): {out}")
    return out


def calls_a_ply(stats: dict) -> float:
    """Evaluator calls of one collect per ply it played (a call above the chunk size runs as several forwards)."""
    c = stats["cuda_graph_stats"]
    calls = (c["replays"] + c["eager_over_max_rows"] + c["eager_over_max_graphs"] + c["eager_relations"]
             - c["forward_chunks"] + c["chunked_forwards"])
    return calls / plies_played(stats)


def batch_shown(line: str, stats: dict, fork_stats: dict, batch: int, floor: float) -> dict:
    """Prove from the evaluator's own counters that ``line`` was evaluated in batches smaller than the default (``batch``
    0), which the fork generation ran, or that it was not. Which smaller batch it was, the counters do not tell apart."""
    now, fork = calls_a_ply(stats), calls_a_ply(fork_stats)
    ratio = now / fork
    out: dict = {"batch": batch, "calls_a_ply": now, "at_the_fork": fork, "ratio": ratio}
    same, same_fixed, more = CALLS_SAME, CALLS_SAME_FIXED, CALLS_MORE
    if "carried" in stats and "carried" not in fork_stats:
        if CARRY_BANDS is None:
            raise ValueError(f"{line}: no bands for a generation with carried games (vo_search.CARRY_BANDS)")
        (same, same_fixed, more), out["bands"] = CARRY_BANDS, "carried games against a closed fork"
    low, high = same if floor == LEGACY_FLOOR else same_fixed
    require(ratio > more if batch else low <= ratio <= high,
            f"{line}: the evaluator's calls per ply do not show a target batch of {batch}: {out}")
    return out
