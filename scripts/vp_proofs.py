"""What the sealed files of one generation of run VP show of its line's own lever: the value target, the searches, the
evaluator's calls and the leaf cache; and the reading of B's drift stop. Used by scripts/vp_checks.py and
scripts/vp_control.py. The registered limits are scripts/vp_values.py's. CPU only.

The value target (B; ``value_mix_shown``). Four things must agree:
  - the fraction the trainer's loss was called with, read off the trainer (``realised_search_wdl_frac``);
  - the loss's own count of the rows that had a search value (``realised_search_wdl_effective_frac``): batches without that
    column train on the outcome whatever the fraction says;
  - the learn step's own counts of where each training row's search value came from, equal to a recount made here from the
    sealed rows of both window generations;
  - the target itself, rebuilt here from those rows, which must differ from the game's outcome on most of them: a lever
    whose target were the outcome again would pass the first three.
A and H must show the outcome alone: fraction 0 and none of those counts. In B's first generation, which trains on A's own
games from A's own net, the value loss must also differ from A's (``differs_from_control``).

The searches (``visits_shown``). A collect stores its full rows only, each with its root's child visits. A search that ran
to its end put exactly the line's full count there, and none can hold more; a solved root holds fewer. The fast searches
leave no row and are not proven here: the record says so. What H's deeper searches must also show is more evaluator calls
a ply than the fork's (``calls_shown``); A and B, which search as the fork did, must show the same.

``limits``: the registered limits a proof is judged by, under the names of scripts/vp_values.py, which are the default. A later
run passes its own (scripts/run_checks.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts import vo_search
from scripts import vp_values as v
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read, sha

VALUE_KEYS = ("search_wdl", "has_search_wdl", "root_survivor_q", "has_root_survivor_q", "root_net_wdl", "has_root_net_wdl",
              "wdl_target")
RESULT_ONLY = "value_start_rows_result_only"  # the learn step's count of listed games' rows whose search value it took away
COUNTS = ("value_from_survivor_q", "value_proven_draw_kept", "value_fallback_stored_search_wdl", "value_without_search_target")


def _shards(collect: Path) -> list[Path]:
    found = sorted((collect / "shards").glob("shard_*.zarr"))
    require(len(found) > 0, f"no shards in {collect.parent.name}")
    return found


# ── The value target ───────────────────────────────────────────────────────


def training_rows(collects: list[Path], holdout_frac: float) -> dict:
    """The value fields of every row the learn step trains on: the rows of ``collects`` outside the held-out games. ``from_list``:
    its game began from a start list."""
    import numpy as np

    from chess_anti_engine.replay.shard import open_shard_arrays
    from chess_anti_engine.simple_rl.collect import shard_row_meta
    from chess_anti_engine.simple_rl.learn import holdout_mask
    from chess_anti_engine.simple_rl.start_lines import list_games

    out: dict[str, list] = {k: [] for k in (*VALUE_KEYS, "from_list")}
    for collect in collects:
        listed = list_games(collect)
        for shard in _shards(collect):
            meta = shard_row_meta(shard)
            train = ~holdout_mask(meta, holdout_frac)
            out["from_list"].append(np.isin(np.asarray(meta["game_id"])[train], listed))
            with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _):
                require(all(k in arrays for k in VALUE_KEYS), f"{shard.name} stores no survivor value")
                for k in VALUE_KEYS:
                    out[k].append(np.asarray(arrays[k])[train])
    return {k: np.concatenate(x) for k, x in out.items()}


def rebuilt_target(rows: dict, mix: float, result_only: bool = False) -> tuple[dict[str, int], object, object]:
    """(the four counts, the blended target, the outcome) of ``rows``, written out here and not taken from the learn step:
    the survivor's Q with the net's draw share cut to 1 - |Q|; a proven draw keeps its stored (0, 1, 0); a row without a
    survivor or a net value keeps its stored search value; one with neither keeps the outcome. ``result_only``: so does every row of
    a game from a start list, and the counts say how many lost a search value by it."""
    import numpy as np

    q = rows["root_survivor_q"].astype(np.float64)
    survivor = rows["has_root_survivor_q"].astype(bool)
    stored, flagged = rows["search_wdl"].astype(np.float64), rows["has_search_wdl"].astype(bool)
    proven = flagged & (stored == (0.0, 1.0, 0.0)).all(axis=1) & (~survivor | (q == 0.0))
    usable = survivor & np.isfinite(q) & rows["has_root_net_wdl"].astype(bool)
    ours = usable & ~proven
    q = np.clip(np.where(usable, q, 0.0), -1.0, 1.0)
    draw = np.minimum(np.clip(rows["root_net_wdl"].astype(np.float64)[:, 1], 0.0, 1.0), 1.0 - np.abs(q))
    search = np.where(ours[:, None], np.stack([(1.0 - draw + q) / 2.0, draw, (1.0 - draw - q) / 2.0], axis=1), stored)
    outcome = np.eye(3)[rows["wdl_target"].astype(int)]
    has = usable | flagged
    counts: dict[str, int] = dict(zip(COUNTS, (int(ours.sum()), int(proven.sum()), int((~usable & flagged).sum()), int((~has).sum())),
                      strict=True))
    if result_only:
        counts[RESULT_ONLY] = int((has & rows["from_list"]).sum())
        has = has & ~rows["from_list"]
    return counts, np.where(has[:, None], (1.0 - mix) * outcome + mix * search, outcome), outcome


def value_mix_shown(line: str, mix: float, summary: dict, collects: list[Path], holdout_frac: float, limits: Any = v,
                    result_only: bool = False) -> dict:
    """Prove from one sealed train summary and its window's sealed rows that ``line`` trained its value head on ``mix`` of
    the search's value and the rest of the outcome (``mix`` 0: on the outcome alone). ``result_only``: and the rows of games from a
    start list on the outcome alone."""
    import numpy as np

    realised, targets = summary["realised_search_wdl_frac"], summary["targets"]
    require(type(realised) is float and realised == mix,
            f"{line}: proof of the value mix: the loss was called with {realised} of the search value, registered {mix}")
    if mix == 0:
        require(not set(COUNTS) & set(targets), f"{line}: proof of the value mix: a target built from the search: {targets}")
        return {"mix": realised}
    effective = summary.get("realised_search_wdl_effective_frac", 0.0)
    require(isinstance(effective, float) and (result_only or limits.SEARCH_SEEN_MIN <= effective <= 1 + 1e-6),
            f"{line}: proof of the value mix: by the loss's own count {effective} of its rows had the search's value")
    rows = training_rows(collects, holdout_frac)
    counts, target, outcome = rebuilt_target(rows, mix, result_only)
    n = len(rows["wdl_target"])
    require(n > 0 and targets.get("rows") == n and {k: targets.get(k) for k in (*COUNTS, RESULT_ONLY) if k in (*counts, *targets)} == counts,
            f"{line}: proof of the value target's sources: the learn step counted {targets}, the sealed rows give {n} rows "
            f"and {counts}")
    alone = rows["from_list"] if result_only else np.zeros(n, dtype=bool)  # the rows that learn from the outcome alone
    if result_only:
        without = counts[RESULT_ONLY] / n
        require(without > 0 and abs(effective + without - 1) <= 1 - limits.SEARCH_SEEN_MIN,
                f"{line}: proof of the listed games' target: {without} of the rows lost their search value, and by the loss's own count "
                f"{effective} of its rows had one")
    apart = float(np.mean((np.abs(np.asarray(target) - np.asarray(outcome)).max(axis=1) > limits.TARGET_APART)[~alone]))
    out = {"mix": realised, "effective": effective, "rows": n, "survivor_share": counts[COUNTS[0]] / n, "fallback_share": counts[COUNTS[2]] / n,
           "proven_draws": counts[COUNTS[1]], "apart_from_outcome": apart, **({"result_only_rows": counts[RESULT_ONLY]} if result_only else {})}
    require(out["survivor_share"] >= limits.SURVIVOR_MIN and out["fallback_share"] <= limits.FALLBACK_MAX and counts[COUNTS[3]] == 0,
            f"{line}: proof of the value target's sources: too few rows carry the survivor's value: {out}, {counts}")
    require(apart >= limits.TARGET_APART_MIN, f"{line}: proof that the target moved: it is the outcome's on too many rows: {out}")
    return out


def differs_from_control(line: str, gen: Path, control: Path, limits: Any = v) -> dict:
    """In the first generation the line and the control train the same net, on the same games when their two collects gave
    the same ones: then another target is another value loss. With other games there is nothing to compare."""
    if sha(gen / "collect/games.jsonl") != sha(control / "collect/games.jsonl"):
        return {"control_value_loss": "not compared: the two collects differ"}
    own, other = (float(read(x / "train/manifest.json")["summary"]["losses"]["wdl_loss"]) for x in (gen, control))
    require(abs(own - other) > limits.LOSS_APART, f"{line}: proof that the target moved: its value loss {own} is the control's {other}, "
            f"within {limits.LOSS_APART}, on the same games")
    return {"value_loss": own, "control_value_loss": other}


# ── The searches ───────────────────────────────────────────────────────────


def visits_shown(line: str, collect: Path, sims: int, limits: Any = v) -> dict:
    """Prove from every stored root that ``line``'s full searches had ``sims`` visits."""
    import numpy as np

    totals = np.concatenate([np.where((x := vo_search._visits(shard)) > 0, x, 0).sum(axis=1) for shard in _shards(collect)])
    require(len(totals) > 0, f"{line}: no full row to read the visits from")
    out = {"searches": sims, "rows_read": len(totals), "exactly": float(np.mean(totals == sims)), "most": int(totals.max())}
    require(out["most"] <= sims and out["exactly"] >= limits.FULL_VISITS_MIN,
            f"{line}: proof of the visits, full searches of {sims}: {out}")
    return out


def calls_shown(line: str, stats: dict, fork_stats: dict, visits: dict, *, deeper: bool, band: tuple[float, float] | None = None) -> dict:
    """The evaluator's calls a ply against the fork generation's, which searched as A and B do. ``visits``: what
    ``visits_shown`` found, kept in the refusal: a miss of this bound alone, with the visits right, is another fault.
    ``band``: the least and the most of the ratio for this line, both ends included, in place of VP's two rules."""
    now, fork = vo_search.calls_a_ply(stats), vo_search.calls_a_ply(fork_stats)
    out: dict = {"calls_a_ply": now, "at_the_fork": fork, "ratio": now / fork, "deeper": deeper}
    low, high = band or v.CALLS_SAME
    if band is not None:
        out["band"] = [low, high]
    require(out["ratio"] > v.CALLS_MORE if deeper and band is None else low <= out["ratio"] <= high,
            f"{line}: proof of the evaluator's calls a ply: {out}; proof of the visits passed: {visits}")
    return out


def cache_shown(line: str, stats: dict, entries: int) -> dict:
    """The leaf cache's counters: hits in every process with it on, none of any kind with it off."""
    per = [p.get("leaf_cache") for p in stats["procs"]]
    require(len(per) > 0 and all(isinstance(p, dict) for p in per), f"{line}: no leaf cache counters")
    hits = [int((p or {}).get("hits", 0)) for p in per]
    require(all(h > 0 for h in hits) if entries else not any(x for p in per for x in (p or {}).values()),
            f"{line}: proof of the leaf cache: it was set to {entries} entries and its counters read {per}")
    return {"entries": entries, "hits": hits}


# ── The drift reading ──────────────────────────────────────────────────────


def values(net: Path, probe: Path, limits: Any = v) -> Any:
    """P(win) - P(loss), for the side to move, of the net at ``net`` on each of the probe's first positions."""
    import numpy as np
    import torch

    from chess_anti_engine.simple_rl.learn import _forward
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    require(torch.version.cuda is None and torch.version.hip is None, "the drift reading needs a CPU build of PyTorch")
    require(sha(probe) == limits.DRIFT_PROBE, "the probe is not the registered file")
    with np.load(probe) as z:
        x = z["x"][:limits.DRIFT_POSITIONS]
    require(len(x) == limits.DRIFT_POSITIONS, "the probe has too few positions")
    logits = _forward(load_model_from_checkpoint(net, device="cpu"), x, "cpu")[1].astype(np.float64)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    out = p[:, 0] - p[:, 2]
    require(bool(np.isfinite(out).all()), f"{net.parent.parent.name}: the averaged net's value is not a number")
    return out
