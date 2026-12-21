"""What one sealed collect's own rows and counters show about the search that played it: the Q scale and the batch.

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
"""

from __future__ import annotations

import json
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


def tellable(changed: dict) -> bool:
    """Whether the proofs below can tell a line with these collect changes from M's search: a floor that moves enough
    targets, and a batch that moves the evaluator's calls by more than generations differ."""
    floor, batch = changed.get("q_spread_floor", FIXED_SCALE), changed.get("gumbel_target_batch", 1)
    return type(floor) is float and FLOOR_MIN <= floor <= FIXED_SCALE and type(batch) is int and 1 <= batch <= BATCH_MAX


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
