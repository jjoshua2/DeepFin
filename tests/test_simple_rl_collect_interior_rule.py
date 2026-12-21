"""The rule below the root in a simple-RL collect: ``interior_raw_value`` and a PUCT descent (``full_tree`` False at
``c_puct`` / ``fpu_reduction``).

* each setting reaches the compiled search through the collector's own mapping and changes the stored targets;
* the C search counts the steps of each rule (``_mcts_tree.interior_stats``), only of the rule that is on, and a real
  collect banks the counts per process and summed in ``stats.json``: the proof that the rule ran, 0 when it is off;
* off, a setting is in no record (settings, dataclasses), so an off collect records what every earlier one did;
* a value nothing would read is refused, and so are the two rules together;
* the loop's flags set them and pin them.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree, interior_stats
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
from chess_anti_engine.selfplay.network_turn import build_selfplay_search_shape
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import (
    COLLECT_OFF_SETTINGS,
    CollectSettings,
    build_configs,
    recorded_dataclasses,
    validate_settings,
)
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint, tiny_model

_ARCH = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
_FENS = [
    chess.STARTING_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2NBBN2/PP3PPP/R2Q1RK1 w - - 0 11",
]
RAW = {"interior_raw_value": True}
PUCT = {"full_tree": False, "c_puct": 1.75, "fpu_reduction": 0.33}
ZERO = {"raw_value_selections": 0, "puct_selections": 0}
_MODEL: dict[str, Any] = {}


def _search(settings: CollectSettings, tmp_path: Path) -> tuple[list[np.ndarray], dict[str, int], Any]:
    """The stored targets of one production search with the collector's ``settings``, the C search's counts of its
    descent steps by rule, and the GumbelConfig it ran."""
    if "m" not in _MODEL:
        _MODEL["m"] = tiny_model(seed=3)
    search = build_configs(settings, _ARCH, tmp_path / "starts.txt")["search"]
    shape = build_selfplay_search_shape(search=search, game=GameConfig(), simulations=int(search.simulations))
    before = interior_stats()
    out = run_gumbel_root_many_c(_MODEL["m"], [chess.Board(f) for f in _FENS], device="cpu",
                                 rng=np.random.default_rng(11), tree=MCTSTree(), per_game_add_noise=[False] * len(_FENS),
                                 **shape.runner_kwargs())
    after = interior_stats()
    return list(out[0]), {k: after[k] - before[k] for k in before}, shape.cfg


@pytest.mark.parametrize(("change", "counted"), [(RAW, "raw_value_selections"), (PUCT, "puct_selections")],
                         ids=["raw value", "puct"])
def test_each_rule_reaches_the_search_and_counts_only_its_own_steps(
        change: dict[str, Any], counted: str, tmp_path: Path) -> None:
    base = CollectSettings(games=1, sims=64, topk=4)
    plain, off_counts, off_cfg = _search(base, tmp_path)
    again, _, _ = _search(base, tmp_path)
    probs, counts, cfg = _search(replace(base, **change), tmp_path)
    assert off_counts == ZERO
    assert counts[counted] > 0
    assert {k: v for k, v in counts.items() if k != counted} == {k: 0 for k in ZERO if k != counted}
    want = {"interior_raw_value": True} if change is RAW else {"full_tree": False, "c_puct": 1.75, "fpu_reduction": 0.33}
    assert {k: getattr(cfg, k) for k in want} == want
    assert {k: getattr(off_cfg, k) for k in want} == {k: COLLECT_OFF_SETTINGS[k] for k in want}
    for x, y in zip(plain, again, strict=True):
        np.testing.assert_array_equal(x, y)
    moved = [float(np.abs(p - b).max()) for p, b in zip(probs, plain, strict=True)]
    assert max(moved) > 1e-4, f"{change} left every stored target unchanged: {moved}"


def test_the_search_config_defaults_are_the_collect_off_values() -> None:
    s = SearchConfig()
    assert (s.gumbel_interior_raw_value, s.gumbel_full_tree, s.gumbel_c_puct, s.gumbel_fpu_reduction) == tuple(
        COLLECT_OFF_SETTINGS[k] for k in ("interior_raw_value", "full_tree", "c_puct", "fpu_reduction"))


def test_an_off_rule_is_in_no_record_and_an_on_one_is(tmp_path: Path) -> None:
    base = CollectSettings(games=1)
    names = ("interior_raw_value", "full_tree", "c_puct", "fpu_reduction")
    fields = ("gumbel_interior_raw_value", "gumbel_full_tree", "gumbel_c_puct", "gumbel_fpu_reduction")
    assert not set(names) & set(base.recorded_settings())
    off = recorded_dataclasses(build_configs(base, _ARCH, tmp_path / "s.txt"))
    assert not set(fields) & set(off["search"])
    raw = replace(base, **RAW)
    assert raw.recorded_settings()["interior_raw_value"] is True
    assert not set(names[1:]) & set(raw.recorded_settings())
    rec = recorded_dataclasses(build_configs(raw, _ARCH, tmp_path / "s.txt"))["search"]
    assert rec["gumbel_interior_raw_value"] is True
    assert not set(fields[1:]) & set(rec)
    puct = replace(base, **PUCT)
    assert {k: puct.recorded_settings()[k] for k in names[1:]} == PUCT
    assert "interior_raw_value" not in puct.recorded_settings()
    rec = recorded_dataclasses(build_configs(puct, _ARCH, tmp_path / "s.txt"))["search"]
    assert {k: rec[k] for k in fields[1:]} == {"gumbel_full_tree": False, "gumbel_c_puct": 1.75,
                                               "gumbel_fpu_reduction": 0.33}
    assert "gumbel_interior_raw_value" not in rec


def test_a_puct_descent_at_the_default_constants_is_recorded_whole(tmp_path: Path) -> None:
    """full_tree False at c_puct 2.5 / fpu_reduction 1.2: the constants equal the off values, but the PUCT rule now reads
    them, so the collect accepts the setting and records all three, in its settings and its dataclasses."""
    s = CollectSettings(games=1, full_tree=False)
    validate_settings(s)
    assert {k: s.recorded_settings()[k] for k in PUCT} == {"full_tree": False, "c_puct": 2.5, "fpu_reduction": 1.2}
    rec = recorded_dataclasses(build_configs(s, _ARCH, tmp_path / "s.txt"))["search"]
    assert {k: rec[k] for k in ("gumbel_full_tree", "gumbel_c_puct", "gumbel_fpu_reduction")} == {
        "gumbel_full_tree": False, "gumbel_c_puct": 2.5, "gumbel_fpu_reduction": 1.2}


@pytest.mark.parametrize(("change", "match"), [
    ({"c_puct": 1.75}, "c_puct set without"),
    ({"fpu_reduction": 0.33}, "fpu_reduction set without"),
    ({**PUCT, **RAW}, "never reads it"),
    ({**PUCT, "c_puct": 0.0}, "c_puct > 0"),
    ({**PUCT, "fpu_reduction": -0.1}, "fpu_reduction >= 0"),
    ({**PUCT, "c_puct": float("nan")}, "finite"),
    ({"interior_raw_value": 1}, "must be a bool"),
    ({"full_tree": 0}, "must be a bool"),
    ({**PUCT, "c_puct": True}, "finite number"),
])
def test_a_value_nothing_would_read_is_refused(change: dict[str, Any], match: str) -> None:
    validate_settings(replace(CollectSettings(games=1), **RAW))
    validate_settings(replace(CollectSettings(games=1), **PUCT))
    with pytest.raises(ValueError, match=match):
        validate_settings(replace(CollectSettings(games=1), **change))


_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | b1c3 b8c6",
]


def _collect(tmp_path: Path, name: str, procs: int, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    settings = CollectSettings(games=2, concurrency=1, sims=32, topk=4, max_plies=30, rows_per_shard=50,
                               book_mix=(1.0,), collect_procs=procs, seed=5, **kw)
    gen = tmp_path / f"{name}_{procs}" / "gen_0001" / "collect"
    collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt, train_jsonl=book, settings=settings)
    return json.loads((gen / collect_mod.STATS).read_text()), json.loads((gen / "manifest.json").read_text())


@pytest.mark.parametrize("procs", [1, 2])
def test_a_collect_banks_the_steps_of_the_rule_it_ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      procs: int) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    seen = {}
    for name, change in (("off", {}), ("raw", RAW), ("puct", PUCT)):
        stats, manifest = _collect(tmp_path, name, procs, **change)
        per_proc = [p["interior_stats"] for p in stats["procs"]]
        assert len(per_proc) == procs
        assert all(set(p) == set(ZERO) for p in per_proc)
        assert stats["interior_stats"] == {k: sum(p[k] for p in per_proc) for k in ZERO}
        assert manifest["stats"]["interior_stats"] == stats["interior_stats"]
        settings, search = manifest["config"]["settings"], manifest["config"]["dataclasses"]["search"]
        assert {k: settings[k] for k in change} == change
        assert not {"interior_raw_value", "full_tree", "c_puct", "fpu_reduction"} - set(change) & set(settings)
        assert ("gumbel_interior_raw_value" in search) is (change is RAW)
        assert ("gumbel_full_tree" in search) is (change is PUCT)
        seen[name] = stats["interior_stats"]
    assert seen["off"] == ZERO
    assert seen["raw"]["raw_value_selections"] > 0
    assert seen["raw"]["puct_selections"] == 0
    assert seen["puct"]["puct_selections"] > 0
    assert seen["puct"]["raw_value_selections"] == 0


def _loop_argv(tmp_path: Path, *flags: str) -> tuple[Any, Path, list[str]]:
    from scripts import simple_rl_loop as loop

    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return loop, run, ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path), "--generations", "1",
                       "--random-init", *flags]


def test_the_loop_flags_set_the_rule_and_pin_it(tmp_path: Path) -> None:
    loop, run, argv = _loop_argv(tmp_path)
    off = loop.collect_settings(loop.parser().parse_args(argv))
    assert {k: getattr(off, k) for k in PUCT} == {k: COLLECT_OFF_SETTINGS[k] for k in PUCT}
    assert off.interior_raw_value is False
    raw = loop.collect_settings(loop.parser().parse_args([*argv, "--interior-raw-value"]))
    assert raw.interior_raw_value is True
    assert raw.full_tree is True
    puct = loop.collect_settings(loop.parser().parse_args([*argv, "--interior-puct", "1.75,0.33"]))
    assert {k: getattr(puct, k) for k in PUCT} == PUCT
    assert puct.interior_raw_value is False
    for bad in ("1.75", "a,b", "1,2,3"):
        with pytest.raises(SystemExit, match="interior-puct"):
            loop.collect_settings(loop.parser().parse_args([*argv, "--interior-puct", bad]))
    # pinned at the first run; a run pinned before the flags resumes at their defaults, and turning one on is a change
    loop.check_run_config(loop.parser().parse_args(argv), run)
    stored = json.loads((run / "run_config.json").read_text())
    assert (stored["settings"]["interior_raw_value"], stored["settings"]["interior_puct"]) == (False, None)
    for key in ("interior_raw_value", "interior_puct"):
        assert loop.ADDED_SINCE_PINNING[key] == stored["settings"].pop(key)
    (run / "run_config.json").write_text(json.dumps(stored))
    loop.check_run_config(loop.parser().parse_args(argv), run)
    for flags in (["--interior-raw-value"], ["--interior-puct", "1.75,0.33"]):
        with pytest.raises(SystemExit, match="run settings differ"):
            loop.check_run_config(loop.parser().parse_args([*argv, *flags]), run)
