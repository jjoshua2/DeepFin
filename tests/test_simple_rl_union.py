"""simple_rl union (union.py): one sealed collect over two sealed collects, and an arm that trains on it."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
from chess_anti_engine.simple_rl.common import read_manifest, sha256_file
from chess_anti_engine.simple_rl.union import UNION, union_collects
from scripts import simple_rl_loop
from tests.test_simple_rl_resume import _argv, _setup

RULES = "in_tree_twofold+threefold,any_twofold+threefold"


def _one_gen(argv: list[str], extra: list[str]) -> list[str]:
    argv = list(argv)
    argv[argv.index("--generations") + 1] = "1"
    return argv + extra


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("union")
    mp = pytest.MonkeyPatch()
    try:
        openings, model_config = _setup(tmp, mp)
        out = {"openings": openings, "model_config": model_config}
        for name, extra in (("a", ["--repetition-draw", "in_tree_twofold", "--draw-rule", "threefold"]),
                            ("b", ["--repetition-draw", "any_twofold", "--draw-rule", "threefold"])):
            run = tmp / name
            assert simple_rl_loop.main(_one_gen(_argv(run, openings, model_config), extra)) == 0
            out[name] = run
        # a third source from another start model (another --seed draws another random init)
        other = tmp / "other_init"
        argv = _one_gen(_argv(other, openings, model_config), ["--repetition-draw", "any_twofold"])
        argv[argv.index("--seed") + 1] = "78"
        assert simple_rl_loop.main(argv) == 0
        out["other_init"] = other
        for name in ("a", "b"):   # the production shape: each pool is a no-rescale retarget of its collect
            rt = tmp / f"rt_{name}"
            assert simple_rl_loop.main(["retarget", "--source-run-dir", str(out[name]), "--generation", "1",
                                        "--out-run-dir", str(rt), "--no-target-q-rescale"]) == 0
            out[f"rt_{name}"] = rt
    finally:
        mp.undo()
    return out


def _union(sources: dict[str, Path], tmp: Path, names: tuple[str, ...] = ("a", "b"), rules: str = RULES) -> Path:
    out = tmp / "u"
    union_collects(source_run_dirs=[sources[n] for n in names], generation=1, out_run_dir=out, accept_rules=rules)
    return out


def test_the_union_holds_every_source_row_and_game_unchanged(sources: dict[str, Path], tmp_path: Path) -> None:
    u = tmp_path / "u"   # through the CLI, as a bank launcher calls it
    assert simple_rl_loop.main(["union", "--source-run-dir", str(sources["a"]), "--source-run-dir", str(sources["b"]),
                                "--generation", "1", "--out-run-dir", str(u), "--accept-collect-rules", RULES]) == 0
    m = read_manifest(u / "gen_0001" / "collect")
    assert m is not None
    rec = m[UNION]
    assert rec["accepted_rule_sets"] == ["in_tree_twofold+threefold", "any_twofold+threefold"]
    assert [s["rule_set"] for s in rec["sources"]] == ["in_tree_twofold+threefold", "any_twofold+threefold"]
    assert rec["settings_differ"]["repetition_draw"] == ["in_tree_twofold", "any_twofold"]
    shards = generation_shards(u / "gen_0001" / "collect")
    src_shards = [*generation_shards(sources["a"] / "gen_0001" / "collect"),
                  *generation_shards(sources["b"] / "gen_0001" / "collect")]
    assert len(shards) == len(src_shards) == m["counts"]["shards"]
    for got, want in zip(shards, src_shards, strict=True):
        gm, wm = shard_row_meta(got), shard_row_meta(want)
        assert sorted(gm) == sorted(wm)
        for k in gm:   # game ids NOT remapped: the sidecar is the source's, byte for byte
            assert gm[k].tobytes() == wm[k].tobytes(), k
        # held-out split: the same games as in the source's own generation
        assert np.array_equal(learn.holdout_mask(gm, 0.25), learn.holdout_mask(wm, 0.25))
    games = (u / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines()
    want = [*(sources["a"] / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines(),
            *(sources["b"] / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines()]
    assert games == want
    ids = [{int(g) for s in generation_shards(sources[n] / "gen_0001" / "collect")
            for g in shard_row_meta(s)["game_id"]} for n in ("a", "b")]
    assert rec["game_ids_shared_across_sources"] == len(ids[0] & ids[1])
    assert sha256_file(u / "gen_0000" / "model.pt") == sha256_file(sources["a"] / "gen_0000" / "model.pt")


@pytest.mark.parametrize("pools", [("a", "b"), ("rt_a", "rt_b")], ids=["collects", "retargets"])
def test_load_window_on_an_arm_of_the_union_is_both_windows(sources: dict[str, Path], tmp_path: Path,
                                                             pools: tuple[str, str]) -> None:
    """e2e: an arm references the union and trains one exact-once phase over every row of both sources."""
    u = _union(sources, tmp_path, names=pools)
    extra = ["--no-target-q-rescale"] if pools[0].startswith("rt_") else []
    arm = tmp_path / "arm"
    mp = pytest.MonkeyPatch()
    try:
        (tmp_path / "setup").mkdir()
        _setup(tmp_path / "setup", mp)   # the collect's Stockfish stub (the arm references; nothing is played)
        argv = _one_gen(_argv(arm, sources["openings"], sources["model_config"]),
                        ["--repetition-draw", "in_tree_twofold", "--draw-rule", "threefold", "--collect-from", str(u),
                         "--presentations", "1", *extra])
        argv[argv.index("--presentations") + 1] = "1"
        argv[argv.index("--optimizer-state") + 1] = "fresh"
        with pytest.raises(SystemExit, match="--eval-repetition-draw"):
            simple_rl_loop.main([arg for arg in argv if arg != "--no-eval"])
        assert not (arm / "run_config.json").exists()
        assert simple_rl_loop.main(argv) == 0
        assert json.loads((arm / "run_config.json").read_text())["settings"]["eval_repetition_draw"] is None
        assert simple_rl_loop.main(argv) == 0  # resuming a training-only arm still works
        pinned = (arm / "run_config.json").read_bytes()
        for stage in ("collect", "train"):
            command = [stage, *argv[1:]]
            command[command.index("--generations")] = "--generation"
            assert simple_rl_loop.main(command) == 0
        assert (arm / "run_config.json").read_bytes() == pinned
        with pytest.raises(SystemExit, match="--eval-repetition-draw"):
            simple_rl_loop.main(["evaluate", "--run-dir", str(arm), "--openings-dir", str(sources["openings"]),
                                 "--device", "cpu", "--generation", "1"])
    finally:
        mp.undo()
    ref = read_manifest(arm / "gen_0001" / "collect")
    assert ref is not None
    assert ref["collect_reference"]["source_run_dir"] == str(u.resolve())
    um = read_manifest(u / "gen_0001" / "collect")
    assert um is not None
    assert ref[UNION] == um[UNION]   # the arm's own manifest still says its rows are pooled
    settings = learn.TrainSettings(presentations=1, holdout_frac=0.25)
    rows = learn.phase_train_rows(arm, 1, settings)
    want = sum(int((~learn.holdout_mask(shard_row_meta(s), 0.25)).sum())
               for n in pools for s in generation_shards(sources[n] / "gen_0001" / "collect"))
    assert rows == want
    metrics = json.loads((arm / "gen_0001" / "train" / "metrics.json").read_text())["summary"]
    assert metrics["window_rows"] == want


def test_the_accepted_rule_sets_must_be_named_exactly(sources: dict[str, Path], tmp_path: Path) -> None:
    for rules in ("in_tree_twofold+threefold", "any_twofold+threefold",
                  "in_tree_twofold+threefold,any_twofold+threefold,any_twofold+claimable"):
        with pytest.raises(ValueError, match="must name exactly the sets pooled"):
            _union(sources, tmp_path, rules=rules)
    for rules in ("", "all", "in_tree_twofold+sometimes", "in_tree_twofold+threefold,in_tree_twofold+threefold"):
        with pytest.raises(ValueError, match=r"union|draw_rule"):
            _union(sources, tmp_path, rules=rules)
    with pytest.raises(ValueError, match="repeats a rule set"):
        _union(sources, tmp_path, rules=RULES + ",in_tree_twofold+threefold")
    assert not (tmp_path / "u").exists()


def test_the_production_rule_string_parses() -> None:
    from chess_anti_engine.simple_rl.union import parse_accept_rules

    assert parse_accept_rules("any_twofold+claimable,in_tree_twofold+threefold") == [
        "any_twofold+claimable", "in_tree_twofold+threefold"]


def test_sources_from_another_start_model_are_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="generation-0 models differ"):
        _union(sources, tmp_path, names=("b", "other_init"), rules="any_twofold+threefold")


def test_a_setting_outside_the_allowed_differences_is_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    b2 = tmp_path / "b2"
    shutil.copytree(sources["b"], b2)
    mp = b2 / "gen_0001" / "collect" / "manifest.json"
    m = json.loads(mp.read_text())
    m["config"]["settings"]["sims"] = int(m["config"]["settings"]["sims"]) + 1
    mp.write_text(json.dumps(m))
    with pytest.raises(ValueError, match=r"differ in \['sims'\]"):
        union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=tmp_path / "u",
                       accept_rules=RULES)


def test_a_reference_a_union_or_a_tampered_source_is_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    u = _union(sources, tmp_path)
    with pytest.raises(ValueError, match="is itself a union"):
        union_collects(source_run_dirs=[u, sources["a"]], generation=1, out_run_dir=tmp_path / "u2",
                       accept_rules=RULES)
    t = tmp_path / "tampered"
    shutil.copytree(sources["b"], t)
    (t / "gen_0001" / "collect" / "games.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="no longer matches its sealed sha256"):
        union_collects(source_run_dirs=[sources["a"], t], generation=1, out_run_dir=tmp_path / "u3",
                       accept_rules=RULES)


def test_an_arm_value_outside_the_sources_values_is_refused() -> None:
    import dataclasses

    from chess_anti_engine.simple_rl.reference import settings_diff

    @dataclasses.dataclass
    class Arm:
        repetition_draw: str
        sims: int = 8

    src = {"config": {"settings": {"repetition_draw": "in_tree_twofold", "sims": 8, "draw_rule": "threefold"}}}
    union = {**src, UNION: {"settings_differ": {"repetition_draw": ["in_tree_twofold", "any_twofold"]}}}
    assert settings_diff(union, Arm("any_twofold")) == {}
    assert settings_diff(union, Arm("in_tree_twofold")) == {}
    assert "repetition_draw" in settings_diff(src, Arm("any_twofold"))        # a plain source: reported
    assert "repetition_draw" in settings_diff(union, Arm("bogus"))            # not one of the sources' values
    assert "sims" in settings_diff(union, Arm("any_twofold", sims=16))        # an unrecorded key: reported


def _edited_copy(src: Path, dst: Path, edit: Any) -> Path:
    """A copy of a source run whose generation-1 collect manifest is edited (outputs untouched, so it stays 'sealed')."""
    shutil.copytree(src, dst)
    mp = dst / "gen_0001" / "collect" / "manifest.json"
    m = json.loads(mp.read_text())
    edit(m)
    mp.write_text(json.dumps(m))
    return dst


def test_only_generation_1_is_pooled(sources: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="generation 2 refused"):
        union_collects(source_run_dirs=[sources["a"], sources["b"]], generation=2, out_run_dir=tmp_path / "u",
                       accept_rules=RULES)


def test_sources_played_by_different_actors_are_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    def other_actor(m: dict) -> None:
        m["inputs"]["checkpoint"]["sha256"] = "0" * 64

    b2 = _edited_copy(sources["b"], tmp_path / "b2", other_actor)
    with pytest.raises(ValueError, match="played by different models"):
        union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=tmp_path / "u",
                       accept_rules=RULES)
    a2 = _edited_copy(sources["a"], tmp_path / "a2", other_actor)
    with pytest.raises(ValueError, match="not played by their generation-0 model"):
        union_collects(source_run_dirs=[a2, b2], generation=1, out_run_dir=tmp_path / "u2", accept_rules=RULES)


def test_q_spread_floor_must_match_and_an_absent_key_is_the_legacy_epsilon(sources: dict[str, Path],
                                                                         tmp_path: Path) -> None:
    def floor(v: float | None) -> Any:
        def edit(m: dict) -> None:
            if v is None:
                m["config"]["settings"].pop("q_spread_floor", None)
                m["config"]["dataclasses"]["search"].pop("gumbel_q_spread_floor", None)
            else:
                m["config"]["settings"]["q_spread_floor"] = v
                m["config"]["dataclasses"]["search"]["gumbel_q_spread_floor"] = v
        return edit

    legacy = _edited_copy(sources["b"], tmp_path / "legacy", floor(None))
    named = _edited_copy(sources["a"], tmp_path / "named", floor(1e-8))
    union_collects(source_run_dirs=[named, legacy], generation=1, out_run_dir=tmp_path / "u",
                   accept_rules=RULES)   # absent = 1e-8 (#1582's legacy epsilon)
    m = read_manifest(tmp_path / "u" / "gen_0001" / "collect")
    assert m is not None
    assert "q_spread_floor" not in m[UNION]["settings_differ"]
    other = _edited_copy(sources["b"], tmp_path / "other", floor(1e-6))
    # sources["a"] named no scale, so it collected at a new run's 2.0: it does not pool with an old collect
    for i, pair in enumerate(([named, other], [sources["a"], legacy])):
        with pytest.raises(ValueError, match=r"differ in \['q_spread_floor'\]"):
            union_collects(source_run_dirs=pair, generation=1, out_run_dir=tmp_path / f"refused{i}",
                           accept_rules=RULES)



def test_a_collect_sealed_before_the_resign_keys_pools_with_a_resign_off_collect(sources: dict[str, Path],
                                                                                 tmp_path: Path) -> None:
    """Both sources here were sealed with the resign keys at their off defaults; stripping them from one
    makes it a pre-resign collect, which played every game to its end, i.e. the same rows."""
    keys = ("resign_threshold", "resign_consecutive", "resign_min_ply", "resign_playthrough", "resign_false_max")
    sealed = read_manifest(sources["a"] / "gen_0001" / "collect")
    assert sealed is not None
    assert all(k in sealed["config"]["settings"] for k in keys)

    def strip(m: dict) -> None:
        for k in keys:
            m["config"]["settings"].pop(k)
            m["config"]["dataclasses"]["game"].pop(k, None)

    legacy = _edited_copy(sources["b"], tmp_path / "legacy", strip)
    union_collects(source_run_dirs=[sources["a"], legacy], generation=1, out_run_dir=tmp_path / "u",
                   accept_rules=RULES)
    m = read_manifest(tmp_path / "u" / "gen_0001" / "collect")
    assert m is not None
    assert not any(k.startswith("resign") for k in m[UNION]["settings_differ"])

    def resign_on(m: dict) -> None:
        m["config"]["settings"]["resign_threshold"] = -0.95
        m["config"]["dataclasses"]["game"]["resign_threshold"] = -0.95

    on = _edited_copy(sources["b"], tmp_path / "on", resign_on)
    with pytest.raises(ValueError, match=r"differ in \['resign_threshold'\]"):
        union_collects(source_run_dirs=[sources["a"], on], generation=1, out_run_dir=tmp_path / "u2",
                       accept_rules=RULES)


def test_every_added_since_table_agrees_on_every_collect_setting(tmp_path: Path) -> None:
    """A key added to one legacy-default table and not another refuses old collects on the path that lacks it
    (union pooled no pre-resign collect: #1851's review). One table serves union and --collect-from; the
    run_config pinning table must list every collect setting of it at the same value and no other, and every
    such setting realised as a dataclass field (``k`` or ``gumbel_k``) needs its DATACLASS_ADDED_SINCE entry."""
    import dataclasses

    from chess_anti_engine.simple_rl import reference, union
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs
    from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE as table

    assert union.SETTINGS_ADDED_SINCE is table
    assert reference.SETTINGS_ADDED_SINCE is table
    settings = {f.name: f for f in dataclasses.fields(CollectSettings)}
    assert set(table) <= set(settings)
    pinned = {k: v for k, v in simple_rl_loop.ADDED_SINCE_PINNING.items() if k in settings}
    assert pinned == table
    # Pinned keys that are not collect settings belong to the train phase (e.g. --weight-average, #1849): no
    # collect manifest records them, so no collect-side legacy table can need them.
    assert not {"weight_average", "weight_average_tail_start", "weight_average_decay"} & set(settings)
    assert {"weight_average", "weight_average_tail_start", "weight_average_decay"} <= set(
        simple_rl_loop.ADDED_SINCE_PINNING)
    # the legacy value is the default: an older collect ran exactly what an off flag runs now
    assert {k: settings[k].default for k in table} == table
    cfg = build_configs(CollectSettings(games=1), {"input_history_encoding": "lc0_root_legacy_meta",
                                            "input_extra_features": "v2_threats"}, tmp_path / "s.txt")
    realised = {}
    for k, legacy in table.items():
        for cls, dc in cfg.items():
            names = {f.name for f in dataclasses.fields(dc)}
            for name in (k, f"gumbel_{k}"):
                if name in names:
                    realised[(cls, name)] = legacy
    assert set(realised) >= {("game", "resign_threshold"), ("search", "gumbel_q_spread_floor")}
    assert {key: union.DATACLASS_ADDED_SINCE.get(key, "<missing>") for key in realised} == realised

@pytest.mark.parametrize(("cls", "field", "value", "accepted"), [
    ("game", "syzygy_rescore_mode", "rule_aware", False),     # changes outcome labels
    ("game", "syzygy_rescore_mode", None, True),              # absent = last_wdl, the pre-#1596 behaviour
    ("search", "gumbel_c_scale", 0.2, False),
    ("game", "max_plies", 31, False),
    ("opening", "opening_fen_list_path", "/elsewhere/starts.txt", True),   # each source's own starts.txt
    ("game", "draw_rule", "claimable", True),                 # a rule mirror: refused or accepted by the rule sets
])
def test_dataclass_differences_outside_the_rule_mirrors_are_refused(
        sources: dict[str, Path], tmp_path: Path, cls: str, field: str, value: Any, accepted: bool) -> None:
    def edit(m: dict) -> None:
        if value is None:
            m["config"]["dataclasses"][cls].pop(field, None)
        else:
            m["config"]["dataclasses"][cls][field] = value

    b2 = _edited_copy(sources["b"], tmp_path / "b2", edit)
    if accepted:
        union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=tmp_path / "u",
                       accept_rules=RULES)
    else:
        with pytest.raises(ValueError, match=rf"dataclasses differ in \['{cls}\.{field}'\]"):
            union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=tmp_path / "u",
                           accept_rules=RULES)


def test_stats_are_pooled_and_games_lines_recorded(sources: dict[str, Path], tmp_path: Path) -> None:
    def other_counts(m: dict) -> None:   # rates that differ, so the pooled rate must be recomputed from the counts
        # 10 games: 7 draws, 2 decisive, 1 unresolved (neither): decisive_rate is wins / games, not 1 - draw_rate
        m["stats"].update(games=10, draws=7, white_wins=1, black_wins=1, unresolved_games=1, draw_rate=0.7,
                          decisive_rate=0.2, games_per_hour=123.0)

    b2 = _edited_copy(sources["b"], tmp_path / "b2", other_counts)
    u = tmp_path / "u"
    union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=u, accept_rules=RULES)
    m = read_manifest(u / "gen_0001" / "collect")
    assert m is not None
    ma, mb = (read_manifest(r / "gen_0001" / "collect") for r in (sources["a"], b2))
    assert ma is not None
    assert mb is not None
    sa, sb = ma["stats"], mb["stats"]
    assert sa["draw_rate"] != sb["draw_rate"]
    st = m["stats"]
    assert st["games"] == sa["games"] + sb["games"]
    assert st["draws"] == sa["draws"] + sb["draws"]
    assert st["draw_rate"] == pytest.approx((sa["draws"] + sb["draws"]) / (sa["games"] + sb["games"]))
    wins = sa["white_wins"] + sa["black_wins"] + sb["white_wins"] + sb["black_wins"]
    assert st["decisive_rate"] == pytest.approx(wins / (sa["games"] + sb["games"]))
    assert st["decisive_rate"] + st["draw_rate"] < 1.0   # the unresolved game is in neither
    assert "games_per_hour" not in st      # a per-source rate: only in union_source_stats
    assert m["union_source_stats"][1]["games_per_hour"] == 123.0
    na = len((sources["a"] / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines())
    nb = len((b2 / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines())
    assert [s["games_lines"] for s in m[UNION]["sources"]] == [[0, na - 1], [na, na + nb - 1]]


def test_single_rule_readers_refuse_a_mixed_rule_union_and_its_references(sources: dict[str, Path],
                                                                           tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.common import refuse_mixed_rule_collect
    from chess_anti_engine.simple_rl.retarget import retarget_collect
    from chess_anti_engine.simple_rl.sibling import open_collect
    from scripts.simple_rl_collect_gates import collect_gates
    from scripts.tb_rescore_games import check_collect_draw_rule

    u = _union(sources, tmp_path)
    uc = u / "gen_0001" / "collect"
    with pytest.raises(ValueError, match="several draw-rule sets"):
        open_collect(uc)
    with pytest.raises(ValueError, match="several draw-rule sets"):
        check_collect_draw_rule(uc / "manifest.json", "threefold")
    with pytest.raises(ValueError, match="several draw-rule sets"):
        collect_gates(uc, sample=8, seed=1, temps=[1.0])
    with pytest.raises(ValueError, match="is a union collect"):
        retarget_collect(source_run_dir=u, generation=1, out_run_dir=tmp_path / "rt")
    # a single-rule union passes, and so does an ordinary collect
    refuse_mixed_rule_collect({UNION: {"accepted_rule_sets": ["in_tree_twofold+threefold"]}}, where="t")
    refuse_mixed_rule_collect({}, where="t")


def test_reference_legacy_defaults_match_the_union() -> None:
    import dataclasses

    from chess_anti_engine.simple_rl.reference import settings_diff

    @dataclasses.dataclass
    class Arm:
        repetition_draw: str = "any_twofold"
        q_spread_floor: float = 1e-8

    legacy = {"config": {"settings": {"draw_rule": "threefold"}}}   # sealed before both keys existed
    assert settings_diff(legacy, Arm()) == {}
    assert "repetition_draw" in settings_diff(legacy, Arm(repetition_draw="in_tree_twofold"))
    assert "q_spread_floor" in settings_diff(legacy, Arm(q_spread_floor=1e-6))


@pytest.mark.parametrize("caps", [(1024, 1024), (1024, 2048), (2048, 1024)])
def test_sources_with_differing_realised_caps_keep_the_binding_cap(sources: dict[str, Path], tmp_path: Path,
                                                                   caps: tuple[int, int]) -> None:
    """Each source is verified uncapped on its own; the union keeps min(cap) / max(request), never drops the cap (a
    dropped cap reads as the legacy fixed 512 in capped_collect_record and would refuse verified-safe rows)."""
    from chess_anti_engine.simple_rl.collect import capped_collect_record

    def gpu_collect(cap: int, leaf_rows: int) -> Any:
        def edit(m: dict) -> None:   # a cuda collect whose one search rep asks for 64 boards x 16 = 1024 leaves
            m["config"]["settings"].update(device="cuda", concurrency=64, topk=16, games=1000)
            m["stats"].update(eval_max_batch_realised=cap, leaf_rows_required=leaf_rows)
        return edit

    a2 = _edited_copy(sources["a"], tmp_path / "a2", gpu_collect(caps[0], 1024))
    b2 = _edited_copy(sources["b"], tmp_path / "b2", gpu_collect(caps[1], 512))   # the union keeps the larger request
    union_collects(source_run_dirs=[a2, b2], generation=1, out_run_dir=tmp_path / "u", accept_rules=RULES)
    m = read_manifest(tmp_path / "u" / "gen_0001" / "collect")
    assert m is not None
    assert m["stats"]["eval_max_batch_realised"] == min(caps)
    assert m["stats"]["leaf_rows_required"] == 1024
    assert [s["eval_max_batch_realised"] for s in m[UNION]["sources"]] == list(caps)
    assert capped_collect_record(m) is None


def test_a_capped_source_is_refused(sources: dict[str, Path], tmp_path: Path) -> None:
    def capped(m: dict) -> None:
        m["config"]["settings"].update(device="cuda", concurrency=64, topk=16, games=1000)
        m["stats"].update(eval_max_batch_realised=512, leaf_rows_required=1024)

    b2 = _edited_copy(sources["b"], tmp_path / "b2", capped)
    with pytest.raises(ValueError, match="evaluator cap that could absorb leaves"):
        union_collects(source_run_dirs=[sources["a"], b2], generation=1, out_run_dir=tmp_path / "u",
                       accept_rules=RULES)


def _gpu_source(games: int, cap: int) -> Any:
    def edit(m: dict) -> None:   # a cuda collect whose one search rep asks for min(64, games) boards x 16 leaves
        m["config"]["settings"].update(device="cuda", concurrency=64, topk=16, games=games)
        m["stats"].update(eval_max_batch_realised=cap, leaf_rows_required=2 * min(64, games) * 16)
    return edit


@pytest.mark.parametrize("small_first", [True, False])
def test_a_small_safe_source_does_not_make_the_union_read_as_capped(sources: dict[str, Path], tmp_path: Path,
                                                                    small_first: bool) -> None:
    """Games may differ between sources. A small source (8 games: request 128, cap 256) and a large one (1000 games:
    request 1024, cap 1024) are each safe; the union's config is the PRIMARY's and its pooled cap is the smallest, so
    with the large source first one request (1024) against the pooled cap (256) would read verified-safe rows as
    capped. The check judges each source on its own recorded cap and settings, in either order."""
    from chess_anti_engine.simple_rl.collect import capped_collect_record

    small = _edited_copy(sources["a"], tmp_path / "small", _gpu_source(8, 256))
    big = _edited_copy(sources["b"], tmp_path / "big", _gpu_source(1000, 1024))
    order = [small, big] if small_first else [big, small]
    union_collects(source_run_dirs=order, generation=1, out_run_dir=tmp_path / "u", accept_rules=RULES)
    m = read_manifest(tmp_path / "u" / "gen_0001" / "collect")
    assert m is not None
    assert m["stats"]["eval_max_batch_realised"] == 256            # the pooled pair is still the binding record
    assert m["config"]["settings"]["games"] == (8 if small_first else 1000)
    assert m[UNION]["settings_differ"]["games"] == ([8, 1000] if small_first else [1000, 8])
    assert capped_collect_record(m) is None
    assert learn.capped_collects(tmp_path / "u", [1]) == {}       # the reader the trainer's refusal goes through


def test_a_union_source_below_its_own_request_still_reads_as_capped(sources: dict[str, Path], tmp_path: Path) -> None:
    """The per-source check never accepts a source capped below its OWN request, whatever the other sources or the
    pooled stats say: the recorded cap of either source, lowered by one below that source's request, reads as capped
    and names the source."""
    import copy

    from chess_anti_engine.simple_rl.collect import capped_collect_record

    big = _edited_copy(sources["a"], tmp_path / "big", _gpu_source(1000, 4096))
    small = _edited_copy(sources["b"], tmp_path / "small", _gpu_source(8, 4096))
    union_collects(source_run_dirs=[big, small], generation=1, out_run_dir=tmp_path / "u", accept_rules=RULES)
    m = read_manifest(tmp_path / "u" / "gen_0001" / "collect")
    assert m is not None
    assert capped_collect_record(m) is None
    for i, request in ((0, 1024), (1, 128)):
        bad = copy.deepcopy(m)
        bad[UNION]["sources"][i]["eval_max_batch_realised"] = request - 1   # the pooled stats stay 4096 / safe
        rec = capped_collect_record(bad)
        assert rec is not None
        assert (rec["union_source"], rec["leaf_request_per_rep"], rec["eval_max_batch"]) == (i, request, request - 1)
        ok = copy.deepcopy(m)
        ok[UNION]["sources"][i]["eval_max_batch_realised"] = request        # exactly the request: not capped
        assert capped_collect_record(ok) is None
    broken = copy.deepcopy(m)
    broken[UNION]["settings_differ"]["games"] = [1000]                      # not one value per source
    with pytest.raises(ValueError, match="one value per source"):
        capped_collect_record(broken)
