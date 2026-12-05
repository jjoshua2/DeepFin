"""simple_rl union (union.py): one sealed collect over two sealed collects, and an arm that trains on it."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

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
        assert simple_rl_loop.main(argv) == 0
    finally:
        mp.undo()
    ref = read_manifest(arm / "gen_0001" / "collect")
    assert ref is not None
    assert ref["collect_reference"]["source_run_dir"] == str(u.resolve())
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
