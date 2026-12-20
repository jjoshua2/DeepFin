"""Run VO's live proofs of a line's search (scripts/vo_search.py) on real collects of a tiny net: the stored targets and
the halving of a fixed-scale collect pass for the fixed scale and for nothing else, and the evaluator's calls for the batch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import vo_checks, vo_search
from tests import test_simple_rl_root_stats as rs

LEGACY, FIXED = vo_search.LEGACY_FLOOR, vo_search.FIXED_SCALE
SHAPE = {"games": 12, "concurrency": 12, "sims": 100, "fast_sims": 16, "full_prob": 0.5, "topk": 16, "c_scale": 1.0,
         "max_plies": 30, "tree_reuse": False, "temp_start": 0.0, "temp_floor": 0.0}


@pytest.fixture(scope="module")
def collects(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("collects")
    with pytest.MonkeyPatch.context() as mp:
        return {"legacy": rs._collect(tmp, "legacy", mp, **SHAPE),
                "fixed": rs._collect(tmp, "fixed", mp, **SHAPE, q_spread_floor=FIXED, gumbel_target_batch=16)}


def test_each_collect_passes_for_its_own_scale(collects):
    legacy = vo_search.scale_shown("M", collects["legacy"], LEGACY)
    fixed = vo_search.scale_shown("F", collects["fixed"], FIXED)
    for shown, other in ((legacy, FIXED), (fixed, LEGACY)):
        assert shown["rows_read"] > 50
        assert shown["target_is_this_floors"] == 1.0
        assert shown["other_floor"] == other
        assert shown["target_tells_from_other"] > 0.3
        assert shown["kept_move_far_behind"] == 0.0
    assert legacy["kept_move_far_behind_by_legacy"] == 0.0
    assert fixed["kept_move_far_behind_by_legacy"] > 0.05


@pytest.mark.parametrize(("name", "floor"), [("legacy", FIXED), ("fixed", LEGACY), ("fixed", 1.0), ("legacy", 1.0)])
def test_a_collect_does_not_pass_for_another_scale(collects, name, floor):
    """The setting was registered and did not act, or acted where it was not registered."""
    with pytest.raises(ValueError, match="the stored policy targets are not those of floor"):
        vo_search.scale_shown("F", collects[name], floor)


def test_a_manifest_that_names_the_floor_proves_nothing(collects, tmp_path):
    """The signature defect: the setting is recorded everywhere and the search ran on the old rule."""
    d = tmp_path / "collect"
    d.mkdir()
    (d / "shards").symlink_to(collects["legacy"] / "shards")
    m = json.loads((collects["legacy"] / "manifest.json").read_text())
    m["config"]["settings"]["q_spread_floor"] = m["config"]["dataclasses"]["search"]["gumbel_q_spread_floor"] = FIXED
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="the stored policy targets are not those of floor"):
        vo_search.scale_shown("F", d, FIXED)


def test_a_floor_in_the_target_alone_is_refused_by_the_halving(collects, monkeypatch):
    """The target rebuilt on the fixed scale while the C search halved by the old rule: the old rule's kept move is then
    never far behind by that rule. Made here by giving the legacy collect's rows the fixed scale's targets."""
    from chess_anti_engine.simple_rl import retarget

    rows, rebuild = vo_search._rows, retarget.rebuild_rows
    cfg = retarget.gumbel_cfg_for(json.loads((collects["fixed"] / "manifest.json").read_text()), target_q_rescale=True)

    def retargeted(shard: Path) -> dict:
        a = rows(shard)
        return {**a, "policy_target": rebuild(a, {}, cfg)[0].astype(np.float16)}

    monkeypatch.setattr(vo_search, "_rows", retargeted)
    with pytest.raises(ValueError, match=r"the halving did not score on floor 2\.0"):
        vo_search.scale_shown("F", collects["legacy"], FIXED)
    # and the mirror case: the fixed scale in the search, the old rule's targets
    cfg = retarget.gumbel_cfg_for(json.loads((collects["legacy"] / "manifest.json").read_text()), target_q_rescale=True)
    with pytest.raises(ValueError, match="the halving did not score on floor 1e-08"):
        vo_search.scale_shown("M", collects["fixed"], LEGACY)


def test_rows_without_a_search_of_their_own_are_not_read(collects):
    for shard in (collects["fixed"] / "shards").glob("shard_*.zarr"):
        a = vo_search._rows(shard)
        assert a["has_policy"].all()
        assert a["has_root_log_prior"].all()
        assert len(a["policy_target"]) <= vo_search.BLOCK


# ── The batch ──────────────────────────────────────────────────────────────


def _stats(replays: int, chunks: int = 0, chunked: int = 0, **extra: int) -> dict:
    return {"games": 3840, "mean_plies_after_book": 100.0, "cuda_graph_stats": {
        "replays": replays, "forward_chunks": chunks, "chunked_forwards": chunked, "eager_over_max_rows": 0,
        "eager_over_max_graphs": 0, "eager_relations": 0, **extra}}


def test_calls_are_counted_once_however_many_forwards_they_ran_as():
    assert vo_search.calls_a_ply(_stats(38_400)) == pytest.approx(0.1)
    # 1,000 calls above the chunk size ran as 4,000 of the forwards
    assert vo_search.calls_a_ply(_stats(38_400, chunks=4_000, chunked=1_000)) == pytest.approx(35_400 / 384_000)
    assert vo_search.calls_a_ply(_stats(38_000, eager_relations=400)) == pytest.approx(0.1)


@pytest.mark.parametrize(("floor", "batch", "replays", "passes"), [
    (LEGACY, 0, 38_400, True), (LEGACY, 0, 40_500, True), (LEGACY, 0, 50_000, False), (LEGACY, 0, 25_000, False),
    # the fixed scale alone: up to 28% more calls, times what generations differ by
    (FIXED, 0, 38_400, True), (FIXED, 0, 52_000, True), (FIXED, 0, 54_000, False), (FIXED, 0, 25_000, False),
    (FIXED, 64, 100_000, True), (FIXED, 64, 56_000, True), (LEGACY, 64, 56_000, True), (FIXED, 64, 38_400, False),
    (FIXED, 64, 52_000, False)])  # what the fixed scale can do alone is no sign of a batch
def test_the_batch_shows_in_the_calls_against_the_forks(floor, batch, replays, passes):
    """A line with a batch must call oftener than its fork by more than the fixed scale explains; one without must not
    have moved, or on the fixed scale only by as much as that does."""
    fork = _stats(38_400)
    if passes:
        out = vo_search.batch_shown("F", _stats(replays), fork, batch, floor)
        assert (out["batch"], out["ratio"]) == (batch, pytest.approx(replays / 38_400))
    else:
        with pytest.raises(ValueError, match=f"do not show a target batch of {batch}"):
            vo_search.batch_shown("F", _stats(replays), fork, batch, floor)


def test_no_ratio_passes_for_both_a_batch_and_none():
    assert vo_search.CALLS_SAME[1] < vo_search.CALLS_SAME_FIXED[1] <= vo_search.CALLS_MORE


def test_the_registered_change_is_one_the_proofs_can_tell():
    assert vo_search.tellable(vo_checks.TABLE["F"]["collect"])
    assert vo_search.tellable({})  # nothing changed, nothing to tell
    for x in ({"q_spread_floor": 0.5}, {"q_spread_floor": 2.5}, {"q_spread_floor": 2}, {"gumbel_target_batch": 257},
              {"gumbel_target_batch": 0}, {"gumbel_target_batch": True}):
        assert not vo_search.tellable(x), x
