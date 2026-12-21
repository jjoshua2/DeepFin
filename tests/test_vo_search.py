"""Run VO's live proofs of a line's search (scripts/vo_search.py) on real collects of a tiny net: the stored targets and
the halving of a fixed-scale collect pass for the fixed scale and for nothing else, the evaluator's calls for the batch,
and the search's own counts for the rule below the root."""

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
    assert vo_search.tellable({"q_spread_floor": 2.0, "gumbel_target_batch": 64, "topk": 8})
    assert vo_search.tellable({"topk": 2})
    for x in ({"q_spread_floor": 0.5}, {"q_spread_floor": 2.5}, {"q_spread_floor": 2}, {"gumbel_target_batch": 257},
              {"gumbel_target_batch": 0}, {"gumbel_target_batch": True}, {"topk": 9}, {"topk": 16}, {"topk": 1},
              {"topk": 8.0}, {"topk": True},
              {"target_q_rescale": False}, {"q_spread_floor": 2.0, "sims": 200}):  # nothing here proves these acted
        assert not vo_search.tellable(x), x


def test_the_width_is_read_only_where_a_line_changes_it():
    assert not vo_search.topk_told({"M": vo_checks.row("M", 4), "F": vo_checks.row("M", 4, **vo_checks.search_change(2.0, 64))})
    assert vo_search.topk_told({"M": vo_checks.row("M", 4), "F": vo_checks.row("M", 4, **vo_checks.search_change(2.0, 64, 8))})
    assert not vo_search.topk_told(vo_checks.TABLE) or vo_checks.F_TOPK != vo_search.M_TOPK


def _roots(visited: list[int], legal: list[int]) -> np.ndarray:
    """Stored roots: on each row ``visited`` children with visits, the rest of its ``legal`` moves at 0, illegal -1."""
    visits = np.full((len(visited), 1858), -1.0, dtype=np.float32)
    for i, (v, n) in enumerate(zip(visited, legal, strict=True)):
        visits[i, :n] = 0.0
        visits[i, :v] = 3.0
    return visits


@pytest.mark.parametrize(("topk", "visited", "legal", "message"), [
    (16, [16, 16, 9, 5], [30, 20, 9, 5], None),
    (16, [8, 8, 8, 5], [30, 20, 9, 5], "do not show topk 16"),     # M's line searched at 8
    (8, [8, 8, 8, 5], [30, 20, 9, 5], None),
    (8, [16, 16, 9, 5], [30, 20, 9, 5], "more root children visited than topk 8"),  # F's line searched at 16
    (8, [5, 5, 4, 3], [5, 5, 4, 3], "too few rows to show topk 8"),  # the cap never bound
    (8, [7, 7, 7, 5], [30, 20, 9, 5], "show exactly that many visited"),  # a search at 7 is not one at 8
    (16, [16, 16, 9, 5, 15, 15], [30, 20, 9, 5, 20, 20], "show exactly that many visited"),  # half the rows at 15
])
def test_the_width_from_the_stored_roots(monkeypatch, tmp_path, topk, visited, legal, message):
    (tmp_path / "shards/shard_0.zarr").mkdir(parents=True)
    monkeypatch.setattr(vo_search, "_visits", lambda shard: _roots(visited, legal))
    if message is None:
        out = vo_search.width_shown("F", tmp_path, topk)
        assert (out["topk"], out["rows_read"], out["most_visited"]) == (topk, 4, max(visited))
    else:
        with pytest.raises(ValueError, match=message):
            vo_search.width_shown("F", tmp_path, topk)


def test_a_narrow_collect_passes_for_its_own_width_and_not_for_ms(collects, tmp_path_factory):
    """Real collects of the tiny net: the topk-16 one shows its width, a topk-4 one shows 4 and fails as 16."""
    with pytest.MonkeyPatch.context() as mp:
        narrow = rs._collect(tmp_path_factory.mktemp("narrow"), "narrow", mp, **{**SHAPE, "topk": 4})
    wide = vo_search.width_shown("M", collects["legacy"], 16)
    assert wide["most_visited"] == 16
    assert wide["more_than_8_visited_where_9_legal"] >= vo_search.WIDE_MIN
    assert vo_search.width_shown("F", narrow, 4)["most_visited"] == 4
    with pytest.raises(ValueError, match="do not show topk 16"):
        vo_search.width_shown("M", narrow, 16)
    with pytest.raises(ValueError, match="more root children visited than topk 4"):
        vo_search.width_shown("F", collects["legacy"], 4)


RAW = {"interior_raw_value": True}
PUCT = {"full_tree": False, "c_puct": 1.75, "fpu_reduction": 0.33}


def test_a_rule_below_the_root_is_tellable_only_as_the_collect_accepts_it():
    for line in ("E", "D"):
        assert vo_search.tellable(vo_checks.TABLE[line]["collect"]), line
    for x in (RAW, PUCT, {**PUCT, "c_puct": 2.5, "fpu_reduction": 0.0}, {**PUCT, "c_puct": 2.5, "fpu_reduction": 1.2},
              {"topk": 8, **RAW}):
        assert vo_search.tellable(x), x
    for x in ({"interior_raw_value": False}, {"interior_raw_value": 1}, {**RAW, **PUCT},   # off is no change; both at once
              {"full_tree": False}, {"c_puct": 1.75}, {"full_tree": False, "c_puct": 1.75},  # all three or none
              {"c_puct": 1.75, "fpu_reduction": 0.33},
              {**PUCT, "full_tree": True}, {**PUCT, "full_tree": 0}, {**PUCT, "c_puct": 0.0}, {**PUCT, "c_puct": 2},
              {**PUCT, "c_puct": float("nan")}, {**PUCT, "fpu_reduction": -0.1}, {**PUCT, "fpu_reduction": float("inf")}):
        assert not vo_search.tellable(x), x


def test_the_rule_below_the_root_is_read_only_where_a_line_changes_it():
    f = vo_checks.row("M", 4, **vo_checks.search_change(2.0, 64))
    assert not vo_search.interior_told({"M": vo_checks.row("M", 4), "F": f})
    assert not vo_search.interior_told(vo_checks.roster()) or set(vo_checks.ON) & {"E", "D"}
    for change in (vo_checks.search_change(2.0, 64, interior_raw_value=True),
                   vo_checks.search_change(2.0, 64, interior_puct=(1.75, 0.33))):
        assert vo_search.interior_told({"M": vo_checks.row("M", 4), "F": f, "E": vo_checks.row("M", 4, **change)})
    assert [vo_search.interior_rule(x) for x in ({}, RAW, PUCT, vo_checks.TABLE["F"]["collect"])] == [
        None, "raw_value_selections", "puct_selections", None]


def _counts(raw: list[int], puct: list[int], rows: int = 100) -> dict:
    """A collect's stats as the collect banks the rule's counts: per process, and their sum."""
    per = [{"raw_value_selections": r, "puct_selections": p} for r, p in zip(raw, puct, strict=True)]
    return {"rows": rows, "procs": [{"interior_stats": p} for p in per],
            "interior_stats": {k: sum(p[k] for p in per) for k in vo_search.INTERIOR_COUNTS}}


@pytest.mark.parametrize(("collect", "stats", "message"), [
    (RAW, _counts([5000, 4000], [0, 0]), None),
    (PUCT, _counts([0, 0], [5000, 4000]), None),
    (PUCT, _counts([0, 0], [1000, 1000]), None),                         # the least: 20 steps a stored row
    ({}, _counts([0, 0], [0, 0]), None),                                  # M: neither rule
    (RAW, _counts([0, 0], [5000, 4000]), "not set to \\(puct_selections\\)"),  # the other rule ran
    (PUCT, _counts([5000, 4000], [0, 0]), "not set to \\(raw_value_selections\\)"),
    ({}, _counts([3, 0], [0, 0]), "not set to \\(raw_value_selections\\)"),      # M with a step of the network value
    (RAW, _counts([0, 0], [0, 0]), "too few steps"),                        # the setting reached no search
    (RAW, _counts([9000, 0], [0, 0]), "too few steps"),                     # nor one of the processes
    (PUCT, _counts([0, 0], [1000, 999]), "too few steps"),                  # below the least per stored row
    (RAW, {"rows": 100, "procs": [{}], "cuda_graph_stats": {}}, "banked no counts"),  # a collect before the counters
    (RAW, {**_counts([5000, 4000], [0, 0]), "interior_stats": {"raw_value_selections": 9001, "puct_selections": 0}},
     "do not sum"),
])
def test_the_rule_below_the_root_from_the_searchs_own_counts(collect, stats, message):
    if message is None:
        out = vo_search.interior_shown("E", stats, collect)
        rule = vo_search.interior_rule(collect)
        assert out["rule"] == (rule or "gumbel")
        assert out["processes"] == ([p["interior_stats"][rule] for p in stats["procs"]] if rule else [])
        assert out["steps_a_row"] == (stats["interior_stats"][rule] / stats["rows"] if rule else 0.0)
    else:
        with pytest.raises(ValueError, match=message):
            vo_search.interior_shown("E", stats, collect)


def test_a_collect_on_a_rule_below_the_root_passes_for_it_and_for_nothing_else(collects, tmp_path_factory):
    """Real collects of the tiny net: the network value's and the PUCT descent's pass for their own rule and fail for
    the other and for M's; M's own (``collects``) passes for M's and for neither rule. The Q scale's proof, which
    rebuilds targets from the recorded search, still reads both."""
    shape = {**SHAPE, "games": 4, "concurrency": 4, "q_spread_floor": FIXED, "gumbel_target_batch": 16}
    stats = {"M": json.loads((collects["legacy"] / "stats.json").read_text())}
    with pytest.MonkeyPatch.context() as mp:
        for line, change in (("E", RAW), ("D", PUCT)):
            d = rs._collect(tmp_path_factory.mktemp(line), line, mp, **shape, **change)
            stats[line] = json.loads((d / "stats.json").read_text())
            assert vo_search.scale_shown(line, d, FIXED)["rows_read"] > 0
    settings = {"M": {}, "E": RAW, "D": PUCT}
    for line, s in stats.items():
        for other, collect in settings.items():
            if other == line:
                out = vo_search.interior_shown(line, s, collect)
                assert out["steps_a_row"] >= vo_search.STEPS_A_ROW_MIN or line == "M"
            else:
                with pytest.raises(ValueError, match="rule below the root"):
                    vo_search.interior_shown(line, s, collect)
