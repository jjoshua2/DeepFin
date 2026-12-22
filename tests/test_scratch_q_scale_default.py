"""The scratch loop's Q scale (``q_spread_floor``): a new run that names none collects and is evaluated at the fixed 2.0,
a run on record keeps the scale it ran at (1e-8 where the record predates the key), a panel names its search or is
refused, and production keeps 1e-8."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import evaluate as ev
from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE, NEW_RUN_Q_SPREAD_FLOOR
from scripts import simple_rl_loop as loop
from scripts import tied_matches as tm
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish

LEGACY = 1e-8
_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.fixture
def reached(monkeypatch: pytest.MonkeyPatch) -> set[float]:
    """Every floor handed to the C search (the positional argument itself, not the config it is built from)."""
    seen: set[float] = set()
    real = gumbel_c._start_gumbel_trailing_args

    def spy(**kw: Any) -> Any:
        args = real(**kw)
        seen.add(args[-6])  # tests/test_q_spread_floor.py pins the slot
        return args

    monkeypatch.setattr(gumbel_c, "_start_gumbel_trailing_args", spy)
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    return seen


def _argv(tmp_path: Path, run: Path, *extra: str, command: str = "collect") -> list[str]:
    openings, model = tmp_path / "openings", tmp_path / "tiny.json"
    openings.mkdir(exist_ok=True)
    (openings / "train.jsonl").write_text("".join(
        json.dumps({"id": f"o{i}", "book": 1, "line": f"{_START} | {m}"}) + "\n"
        for i, m in enumerate(("e2e4 e7e5", "d2d4 d7d5", "c2c4 e7e5"))))
    model.write_text(json.dumps(TINY_ARCH))
    count = ["--generation", "1"] if command == "collect" else ["--generations", "0"]
    init = [] if "--init-checkpoint" in extra else ["--random-init", "--model-config", str(model)]
    return [command, "--run-dir", str(run), "--openings-dir", str(openings), *count, *init, "--games", "2",
            "--concurrency", "2", "--sims", "8", "--max-plies", "10", "--book-mix", "1.0", "--no-eval", "--seed", "7",
            *extra]


def _manifest(run: Path) -> Path:
    return run / "gen_0001" / "collect" / "manifest.json"


def _recorded(run: Path) -> tuple[float, float]:
    config = json.loads(_manifest(run).read_text())["config"]
    return config["settings"]["q_spread_floor"], config["dataclasses"]["search"]["gumbel_q_spread_floor"]


def _forget(run: Path) -> None:
    """The collect manifest as one sealed before the key existed."""
    m = json.loads(_manifest(run).read_text())
    del m["config"]["settings"]["q_spread_floor"], m["config"]["dataclasses"]["search"]["gumbel_q_spread_floor"]
    _manifest(run).write_text(json.dumps(m))


def test_a_new_run_that_names_no_scale_collects_at_the_fixed_one(
        tmp_path: Path, reached: set[float], capsys: pytest.CaptureFixture[str]) -> None:
    assert loop.main(_argv(tmp_path, tmp_path / "new")) == 0
    assert reached == {2.0}
    assert _recorded(tmp_path / "new") == (2.0, 2.0)
    # The batch VO changed with the scale has no new default: the launch says what it plays.
    said = capsys.readouterr().err
    assert "q_spread_floor 2 (the default of a new run" in said
    assert "gumbel_target_batch 0 (the default of a new run; the C search's 1,024 leaves" in said


@pytest.mark.parametrize(("record", "scale"), [(None, LEGACY), (LEGACY, LEGACY), (0.5, 0.5)])
def test_a_pinned_run_plays_on_at_its_own_scale(tmp_path: Path, reached: set[float], record: float | None,
                                                scale: float) -> None:
    """``record`` None: a run_config.json written before the flag."""
    run = tmp_path / "old"
    named = ["--q-spread-floor", repr(scale)]
    assert loop.main(_argv(tmp_path, run, *named, command="run")) == 0  # pins, plays nothing
    pinned = run / "run_config.json"
    stored = json.loads(pinned.read_text())
    if record is None:
        del stored["settings"]["q_spread_floor"], stored["settings"]["eval_q_spread_floor"]
    pinned.write_text(json.dumps(stored))
    assert loop.main(_argv(tmp_path, run)) == 0
    assert reached == {scale}
    assert _recorded(run) == (scale, scale)
    assert json.loads(pinned.read_text()) == stored  # no change to record
    with pytest.raises(SystemExit, match="q_spread_floor"):
        loop.main(_argv(tmp_path, run, "--q-spread-floor", "2.0", command="run"))


def test_a_sealed_collect_without_the_key_is_redone_and_referenced_at_the_legacy_scale(
        tmp_path: Path, reached: set[float], capsys: pytest.CaptureFixture[str]) -> None:
    """A run made with the standalone stages has no run_config.json: its sealed collect is the record."""
    run = tmp_path / "src"
    assert loop.main(_argv(tmp_path, run, "--q-spread-floor", "1e-8")) == 0
    _forget(run)
    arm = ["--init-checkpoint", str(run / "gen_0000" / "model.pt"), "--collect-from", str(run)]
    capsys.readouterr()
    assert loop.main(_argv(tmp_path, tmp_path / "arm", *arm)) == 0
    assert "q_spread_floor 1e-08 (the --collect-from run's record; " in capsys.readouterr().err
    with pytest.raises(SystemExit, match="q_spread_floor"):
        loop.main(_argv(tmp_path, tmp_path / "arm2", *arm, "--q-spread-floor", "2.0"))
    reached.clear()
    assert loop.main(_argv(tmp_path, run, "--redo")) == 0
    assert reached == {LEGACY}
    assert _recorded(run) == (LEGACY, LEGACY)


def test_a_supervised_line_whose_config_was_inherited_is_refused_until_its_search_is_named(
        tmp_path: Path, reached: set[float]) -> None:
    """The shape of run VO's line F: run_config.json copied from the parent line (1e-8 and the default batch, the
    batch's key not even there), the collects played at 2.0 and 64."""
    run = tmp_path / "F"
    played = ["--q-spread-floor", "2.0", "--gumbel-target-batch", "64"]
    assert loop.main(_argv(tmp_path, run, *played)) == 0
    assert loop.main(_argv(tmp_path, run, "--q-spread-floor", "1e-8", "--gumbel-target-batch", "0", command="run")) == 0
    config = run / "run_config.json"
    stored = json.loads(config.read_text())
    del stored["settings"]["gumbel_target_batch"], stored["settings"]["eval_q_spread_floor"]
    config.write_text(json.dumps(stored))
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    reached.clear()

    both = (r"run_config\.json: q_spread_floor 1e-08, gumbel_target_batch 0; gen_0001/collect/manifest\.json: "
            r"q_spread_floor 2\.0, gumbel_target_batch 64\. Pass --q-spread-floor and --gumbel-target-batch\. .*"
            r"played with: --q-spread-floor 2\.0 --gumbel-target-batch 64")
    source = ["--init-checkpoint", str(run / "gen_0000" / "model.pt"), "--collect-from", str(run)]
    for argv, message in (
            (_argv(tmp_path, run, "--redo"), both + r" .*--allow-config-change"),
            (_argv(tmp_path, run, command="run"), both),
            (_argv(tmp_path, tmp_path / "arm", *source), both + "$"),
            # what the docs once said a run that continues F must pass
            (_argv(tmp_path, run, "--redo", "--gumbel-target-batch", "64", "--allow-config-change"),
             r"q_spread_floor 1e-08; .*q_spread_floor 2\.0\. Pass --q-spread-floor\. ")):
        with pytest.raises(SystemExit, match=message):
            loop.main(argv)
    assert not reached
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before

    assert loop.main(_argv(tmp_path, tmp_path / "arm", *source, *played)) == 0
    assert loop.main(_argv(tmp_path, run, "--redo", "--allow-config-change", *played)) == 0
    assert reached == {2.0}
    assert _recorded(run) == (2.0, 2.0)
    assert json.loads(_manifest(run).read_text())["config"]["settings"]["gumbel_target_batch"] == 64
    # The file now says what is played, so the next launch needs no flag.
    a = loop.parser().parse_args(_argv(tmp_path, run))
    assert loop.resolve_recorded_search(a) == {"q_spread_floor": (2.0, "this run's record"),
                                               "gumbel_target_batch": (64, "this run's record")}
    # ... and what it prints is what it plays.
    assert loop.main(_argv(tmp_path, run, "--redo")) == 0
    config = json.loads(_manifest(run).read_text())["config"]
    assert config["settings"]["gumbel_target_batch"] == config["dataclasses"]["search"]["gumbel_target_batch"] == 64
    assert _recorded(run) == (2.0, 2.0)


def _put(run: Path, name: str, floor: float | None, batch: int | None = None) -> None:
    """A record with only the settings the resolver reads (None: a key the record predates)."""
    settings = {k: v for k, v in (("q_spread_floor", floor), ("gumbel_target_batch", batch)) if v is not None}
    path = run / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": {"settings": settings}} if "manifest" in path.name else {"settings": settings}))


def _search_line(tmp_path: Path, *extra: str) -> str:
    return loop.collect_search_line(loop.parser().parse_args(_argv(tmp_path, tmp_path / "run", *extra)))


SEALED, PLAN, UNSEALED = "collect/manifest.json", "collect/plan.json", "collect/manifest.unsealed.json"
ASIDE = "collect.replaced_20261221T000000Z/"


@pytest.mark.parametrize(("records", "scale", "batch"), [
    ({"run_config.json": (0.5, 32)}, "0.5", 32),
    ({"run_config.json": (None, None)}, "1e-08", 0),
    # the newest sealed collect, not the first
    ({f"gen_0001/{SEALED}": (None, None), f"gen_0002/{SEALED}": (0.5, 32)}, "0.5", 32),
    ({"run_config.json": (0.5, 32), f"gen_0001/{SEALED}": (None, None), f"gen_0002/{SEALED}": (0.5, 32)}, "0.5", 32),
    # a collect killed before its seal, or in the middle of its redo, is no new run
    ({f"gen_0001/{PLAN}": (None, None)}, "1e-08", 0),
    ({f"gen_0001/{UNSEALED}": (None, None)}, "1e-08", 0),
    ({f"gen_0001/{ASIDE}manifest.unsealed.json": (None, None)}, "1e-08", 0),
    ({f"gen_0001/{ASIDE}plan.json": (0.5, 32)}, "0.5", 32),
    # a plan no later than the newest sealed collect says nothing
    ({f"gen_0001/{PLAN}": (None, None), f"gen_0002/{SEALED}": (0.5, 32), f"gen_0002/{PLAN}": (0.25, 16)}, "0.5", 32),
])
def test_every_record_of_a_run_is_read_and_the_launch_line_says_so(
        tmp_path: Path, records: dict[str, tuple[Any, Any]], scale: str, batch: int) -> None:
    for name, values in records.items():
        _put(tmp_path / "run", name, *values)
        _put(tmp_path / "source", name, *values)
    line = _search_line(tmp_path)
    assert f"q_spread_floor {scale} (this run's record; " in line
    assert f"gumbel_target_batch {batch} (this run's record; " in line
    for path in sorted((tmp_path / "run").rglob("*"), reverse=True):  # an arm that has no record of its own yet
        path.unlink() if path.is_file() else path.rmdir()
    line = _search_line(tmp_path, "--collect-from", str(tmp_path / "source"))
    assert f"q_spread_floor {scale} (the --collect-from run's record; " in line
    assert f"gumbel_target_batch {batch} (the --collect-from run's record; " in line
    line = _search_line(tmp_path, "--collect-from", str(tmp_path / "source"), "--q-spread-floor", "1",
                        "--gumbel-target-batch", "8")
    assert "q_spread_floor 1 (named; " in line
    assert "gumbel_target_batch 8 (named; " in line


@pytest.mark.parametrize("records", [
    {"run_config.json": (2.0, 64), f"gen_0001/{SEALED}": (2.0, 64), f"gen_0002/{SEALED}": (2.0, None)},   # the batch alone
    {f"gen_0001/{SEALED}": (None, 64), f"gen_0002/{PLAN}": (2.0, 64)},           # interrupted after a change
    {"run_config.json": (None, None), f"gen_0001/{UNSEALED}": (2.0, 64)},
])
def test_records_that_disagree_are_refused(tmp_path: Path, records: dict[str, tuple[Any, Any]]) -> None:
    for name, values in records.items():
        _put(tmp_path / "run", name, *values)
    with pytest.raises(SystemExit, match="records of this run disagree"):
        _search_line(tmp_path)


def test_a_damaged_leftover_is_not_a_new_run(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _put(run, f"gen_0001/{PLAN}", 0.5)
    (run / "gen_0001" / PLAN).write_text("{")
    with pytest.raises(SystemExit, match=r"plan\.json: the only record .* does not read"):
        _search_line(tmp_path)
    assert "(named; " in _search_line(tmp_path, "--q-spread-floor", "1e-8", "--gumbel-target-batch", "0")
    _put(run, f"gen_0001/{UNSEALED}", 0.5)
    assert "q_spread_floor 0.5 (this run's record; " in _search_line(tmp_path)


def test_a_redo_killed_before_its_seal_is_redone_at_the_scale_it_had(tmp_path: Path, reached: set[float]) -> None:
    run = tmp_path / "old"
    assert loop.main(_argv(tmp_path, run, "--q-spread-floor", "1e-8")) == 0
    _forget(run)
    _manifest(run).rename(run / "gen_0001" / UNSEALED)  # what the driver does first (a sealed collect has no plan)
    reached.clear()
    assert loop.main(_argv(tmp_path, run, "--redo")) == 0
    assert reached == {LEGACY}
    assert _recorded(run) == (LEGACY, LEGACY)


def test_a_settings_object_built_from_an_old_record_gets_the_legacy_scale() -> None:
    """The supervised phases rebuild CollectSettings from a manifest's settings: a key it lacks is the legacy value."""
    assert collect_mod.CollectSettings(games=1).q_spread_floor == COLLECT_SETTINGS_ADDED_SINCE["q_spread_floor"] == LEGACY
    assert loop.ADDED_SINCE_PINNING["q_spread_floor"] == loop.ADDED_SINCE_PINNING["eval_q_spread_floor"] == LEGACY
    assert NEW_RUN_Q_SPREAD_FLOOR == 2.0


# --- the matches a run is read by ----------------------------------------------------


def _eval_floor(tmp_path: Path, run: Path, *extra: str) -> float:
    argv = _argv(tmp_path, run, "--eval-opening-plies", "4", *extra)
    return loop.eval_settings(loop.parser().parse_args(argv)).q_spread_floor


def test_the_loops_arena_follows_a_new_run_and_keeps_an_old_one(tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert _eval_floor(tmp_path, run) == 2.0
    assert _eval_floor(tmp_path, run, "--q-spread-floor", "0.5") == 0.5
    assert _eval_floor(tmp_path, run, "--eval-q-spread-floor", "1e-8") == LEGACY
    with pytest.raises(ValueError, match="--eval-q-spread-floor must be in"):
        _eval_floor(tmp_path, run, "--eval-q-spread-floor", "3")
    # A run that already collected at 2.0 before the flag existed was evaluated at 1e-8 all the same.
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps({"settings": {"q_spread_floor": 2.0}, "changes": []}))
    assert _eval_floor(tmp_path, run) == LEGACY


def test_a_run_of_standalone_stages_is_evaluated_on_as_it_was(tmp_path: Path) -> None:
    """It has no run_config.json: its newest sealed evaluation says what scale its matches are played at."""
    run = tmp_path / "run"
    _put(run, f"gen_0001/{SEALED}", 2.0)
    assert _eval_floor(tmp_path, run) == 2.0                      # not evaluated yet: as it collects
    _put(run, "gen_0001/eval/manifest.json", None)                # sealed before the flag existed
    assert _eval_floor(tmp_path, run) == LEGACY
    _put(run, "gen_0002/eval/manifest.json", 0.5)
    assert _eval_floor(tmp_path, run) == 0.5
    assert _eval_floor(tmp_path, run, "--eval-q-spread-floor", "1") == 1.0
    _put(run, "run_config.json", 2.0)                             # a pinned file still decides
    assert _eval_floor(tmp_path, run) == LEGACY


@pytest.mark.parametrize(("extra", "cand", "ref"), [
    ((), {"q_spread_floor": 2.0}, {"q_spread_floor": 2.0}),
    (("--cand-gumbel=topk=8",), {"q_spread_floor": 2.0, "topk": 8}, {"q_spread_floor": 2.0}),
    (("--ref-gum", "topk=8", "--temperature=0.2"), {"q_spread_floor": 2.0}, {"q_spread_floor": 2.0, "topk": 8}),
    (("--cand-gumbel", "topk=4", "--cand-gumbel", "topk=8"), {"q_spread_floor": 2.0, "topk": 8}, {"q_spread_floor": 2.0}),
    (("--cand-gumbel=q_spread_floor=1e-8",), {"q_spread_floor": LEGACY}, {"q_spread_floor": 2.0}),
])
def test_both_seats_play_the_named_scale_beside_the_callers_own_tuning(
        tmp_path: Path, extra: tuple[str, ...], cand: dict[str, float], ref: dict[str, float]) -> None:
    """Parsed as the arena parses it: a prefix is accepted, the last spec of a seat wins, a later key wins in it."""
    import argparse

    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    cmd = ev.arena_command(candidate=tmp_path / "a.pt", reference=tmp_path / "b.pt", openings_pgn=tmp_path / "o.pgn",
                           out=tmp_path / "out.jsonl", label="t", settings=ev.EvalSettings(extra_args=extra))
    p = argparse.ArgumentParser()
    p.add_argument("--cand-gumbel")
    p.add_argument("--ref-gumbel")
    seats = p.parse_known_args(cmd[3:])[0]
    base = resolve_search_shape("training")
    for spec, want in ((seats.cand_gumbel, cand), (seats.ref_gumbel, ref)):
        realised = apply_search_overrides(base, spec=spec).realized_gumbel()
        assert {k: realised[k] for k in want} == want
        assert {k: v for k, v in realised.items() if k not in want} == {
            k: v for k, v in base.realized_gumbel().items() if k not in want}


def _cell(tmp_path: Path, **search: Any) -> str:
    row = {"label": "x", "rung": "n768", "chunk": 0, "sims": 256, **search}
    argv = tm.match_argv(tmp_path, tmp_path, row, Path("/m.pt"), "e" * 64, "/tb/a:/tb/b", "ev")
    return argv[argv.index("--gumbel") + 1]


def test_a_new_panel_names_its_search_or_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import vk_panel, vm_panel, vn_panel

    with pytest.raises(ValueError, match="names no search"):
        _cell(tmp_path)
    assert _cell(tmp_path, gumbel={"q_spread_floor": 2.0}) == f"{tm.GUMBEL},q_spread_floor=2.0"
    assert _cell(tmp_path, gumbel=tm.STOCK) == tm.GUMBEL
    # The panels before VO recorded none: their cells are still launched, and read, as the stock search.
    row = {"label": "x", "rung": "n768", "chunk": 0, "sims": 256}
    assert tm._spec(row) == tm.GUMBEL
    source = (Path("/m.pt"), "e" * 64, Path("/m.json"), "t")
    for panel in (vm_panel, vk_panel):
        monkeypatch.setattr(panel, "_inputs", lambda *_a: source)
    for panel in (vm_panel, vk_panel, vn_panel):
        argv = panel.argv(tmp_path, tmp_path, tmp_path, {"syzygy": "/tb/a:/tb/b"}, dict(row))
        assert argv[argv.index("--gumbel") + 1] == tm.GUMBEL
    monkeypatch.setattr(tm, "_inputs", lambda *_a: ({"syzygy": "/tb/a:/tb/b"}, source))
    argv = tm.argv(tmp_path, tmp_path, dict(row))
    assert argv[argv.index("--gumbel") + 1] == tm.GUMBEL


def test_the_slp_recipe_names_its_old_scale(tmp_path: Path) -> None:
    """Its flags start NEW run dirs of a registered recipe, so they must not take the new default."""
    from scripts import slp_checks

    flags = slp_checks.loop_flags(sl_base="b.pt", openings_dir="o", syzygy="/tb", sf_path="sf",
                                  w_wdl=slp_checks.W_WDL_CHOICES[0], procs=1, concurrency=8, device="cpu")
    a = loop.parser().parse_args(["run", "--run-dir", str(tmp_path / "slp"), "--generations", "1", *flags])
    assert loop.collect_settings(a).q_spread_floor == LEGACY


def test_production_keeps_the_legacy_scale() -> None:
    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.mcts.search_options import DEFAULT_Q_SPREAD_FLOOR
    from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
    from chess_anti_engine.selfplay.network_turn import build_selfplay_gumbel_config
    from scripts.arena_standard import resolve_search_shape

    assert GumbelConfig().q_spread_floor == SearchConfig().gumbel_q_spread_floor == DEFAULT_Q_SPREAD_FLOOR == LEGACY
    assert build_selfplay_gumbel_config(search=SearchConfig(), game=GameConfig(), simulations=64).q_spread_floor == LEGACY
    assert resolve_search_shape("training").realized_gumbel()["q_spread_floor"] == LEGACY
    for name in ("pbt2_small.yaml", "default.yaml"):
        assert "q_spread" not in (Path(__file__).resolve().parents[1] / "configs" / name).read_text()
