"""simple_rl ``--value-game-weighting``: per-game weights on the WDL term, through the real train phase, the driver
and the replay (``--init-checkpoint``), and the offline screen script. The numpy core is pinned in
tests/test_value_game_weighting_core.py.

Pinned here: the loss receives each value row's n ** -alpha weight with mean 1 over the phase (n = the game's value
rows in its whole collect); the default ("position") attaches no weight and writes no new record key; a game table
that does not match games.jsonl is refused before any update; the flag is pinned and an old run resumes as
"position"; a replay starts every arm from one checkpoint (and its optimizer state); and the screen script reads the
same held-out games for every model.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import game_weighting as gw
from chess_anti_engine.simple_rl.learn import TrainSettings, recorded_settings, train_generation
from tests.simple_rl_helpers import save_tiny_checkpoint
from tests.test_simple_rl_learn import _write_generation

LENGTHS = [2, 2, 2, 2, 8, 8, 8, 8]  # 40 rows: four short games, four long


def _settings(**kw: Any) -> TrainSettings:
    base: dict[str, Any] = {"device": "cpu", "batch_size": 10, "holdout_frac": 0.0, "seed": 7, "lr": 1e-3,
                            "mirror_prob": 0.0}
    return TrainSettings(**{**base, **kw})


def _relabel(collect: Path, game_ids: np.ndarray, *, jsonl_rows: dict[int, int] | None = None) -> None:
    meta_path = collect / "shards" / "shard_00000.meta.npz"
    with np.load(meta_path) as z:
        meta = {k: z[k] for k in z.files}
    meta["game_id"] = game_ids.astype(np.int64)
    meta["ply_index"] = np.concatenate([np.arange(int((game_ids == g).sum())) for g in np.unique(game_ids)]
                                       ).astype(np.int32)
    np.savez(meta_path, **meta)
    ids, counts = np.unique(game_ids, return_counts=True)
    rows = dict(zip(ids.tolist(), counts.tolist(), strict=True)) if jsonl_rows is None else jsonl_rows
    (collect / "games.jsonl").write_text("".join(json.dumps({"game_id": int(g), "rows": int(r), "result": "1-0"})
                                                 + "\n" for g, r in rows.items()))


def _run(tmp_path: Path, **kw: Any) -> Path:
    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    _write_generation(run, 1, sum(LENGTHS))
    _relabel(run / "gen_0001" / "collect", 5000 + np.repeat(np.arange(len(LENGTHS)), LENGTHS), **kw)
    return run


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from chess_anti_engine.train import trainer as trainer_mod

    seen: list[dict[str, Any]] = []
    real = trainer_mod.compute_loss

    def spy(*args: Any, **kwargs: Any) -> Any:
        batch = kwargs["batch"] if "batch" in kwargs else next(a for a in args if isinstance(a, dict) and "wdl_t" in a)
        seen.append(dict(batch))
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "compute_loss", spy)
    return seen


@pytest.mark.parametrize(("scheme", "short", "long"), [("game", 2.5, 0.625), ("sqrt", 5 / 3, 5 / 6)])
def test_the_loss_receives_each_rows_per_game_weight_with_mean_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str, short: float, long: float) -> None:
    seen = _spy(monkeypatch)
    run = _run(tmp_path)
    summary = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                               prev_trainer_checkpoint=None, settings=_settings(value_game_weighting=scheme))
    w = torch.cat([b["value_row_weight"].detach().cpu() for b in seen[:4]])  # the phase's 4 batches of 10
    assert w.numel() == 40
    # game: each game's total weight is 40 / 8 = 5 (2.5 per short row, 0.625 per long row);
    # sqrt: a row weighs c / sqrt(n), c = 40 / (8 / sqrt 2 + 32 / sqrt 8) = 40 / (12 sqrt 2): 5/3 short, 5/6 long
    assert int(torch.isclose(w, torch.tensor(short), rtol=1e-5).sum()) == 8
    assert int(torch.isclose(w, torch.tensor(long), rtol=1e-5).sum()) == 32
    assert float(w.double().mean()) == pytest.approx(1.0, rel=1e-5)
    rec = summary["value_game_weighting"]
    assert rec["scheme"] == scheme
    assert rec["games"] == 8
    assert rec["value_rows"] == 40
    assert rec["value_rows_per_game"] == {"min": 2, "median": 5.0, "max": 8}
    assert rec["verification"]["1"]["games_jsonl"] == "rows match"
    assert rec["report"]["by"]["length"]["1-40"]["weight_share"]["game"] == pytest.approx(1.0)
    manifest = json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())
    assert manifest["config"]["settings"]["value_game_weighting"] == scheme


def test_the_default_attaches_no_weight_and_records_nothing_new(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    run = _run(tmp_path)
    summary = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                               prev_trainer_checkpoint=None, settings=_settings())
    assert all("value_row_weight" not in b for b in seen)
    assert "value_game_weighting" not in summary
    assert "value_game_weighting" not in recorded_settings(_settings())
    manifest = json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())
    assert "value_game_weighting" not in manifest["config"]["settings"]


def test_a_game_table_that_disagrees_with_games_jsonl_is_refused_before_any_update(tmp_path: Path) -> None:
    run = _run(tmp_path, jsonl_rows={5000 + i: n for i, n in enumerate(LENGTHS)} | {5000: 3})
    with pytest.raises(gw.GameTableRefused, match="disagree"):
        train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None, settings=_settings(value_game_weighting="game"))
    assert not (run / "gen_0001" / "train" / "manifest.json").exists()


@pytest.mark.parametrize("copied", [False, True])
def test_a_short_game_that_two_generations_played_alike_keeps_a_weight_in_each(tmp_path: Path, copied: bool) -> None:
    """Game 9 ends generation 1 with 2 rows and begins generation 2 with 3, as in run VP's generations 471 and 472."""
    run = _run(tmp_path)
    _write_generation(run, 2, 11)
    for gen, games in ((1, [7] * 38 + [9] * 2), (2, [9] * 3 + [8] * 8)):
        collect = run / f"gen_{gen:04d}" / "collect"
        _relabel(collect, np.array(games))
        lines = [json.loads(s) for s in (collect / "games.jsonl").read_text().splitlines()]
        (collect / "games.jsonl").write_text("".join(json.dumps(
            {**g, "dole_index": 0 if copied else 251 * gen}) + "\n" for g in lines))
    row_ids = np.array([(1, i) for i in range(40)] + [(2, i) for i in range(11)])
    rows = {"wdl_target": np.zeros(51, dtype=np.int8)}
    if copied:
        with pytest.raises(gw.GameTableRefused, match=r"game 9 in \['gen_0001', 'gen_0002'\]"):
            gw.train_game_weights(run, row_ids, rows, "game")
        return
    w, rec = gw.train_game_weights(run, row_ids, rows, "game")
    # four games in 51 rows: each game's weights add up to 51 / 4
    assert w == pytest.approx(np.repeat([12.75 / n for n in (38, 2, 3, 8)], (38, 2, 3, 8)), rel=1e-6)
    assert (rec["games"], rec["value_rows_per_game"]["min"]) == (4, 2)
    assert rec["played_again"] == [{"game_id": 9, "collects": ["gen_0001", "gen_0002"], "dole_index": [251, 502]}]
    w, rec = gw.train_game_weights(run, row_ids[:40], {"wdl_target": rows["wdl_target"][:40]}, "game")
    assert rec["games"] == 2
    assert "played_again" not in rec


def _with_a_game_played_again(src: Path, out: Path, *, place: int, own_shard: bool, game_id: int | None = None) -> int:
    """A copy of ``src``'s generation 1 in which its last game was played once more, with one searched row fewer: a new
    line at ``place`` in the deal, and its rows after all others. Returns the game's id; ``game_id``: the copy's."""
    from chess_anti_engine.replay.shard import load_shard_arrays, save_local_shard_arrays
    from chess_anti_engine.simple_rl.collect import generation_shards

    for part in ("gen_0000", "gen_0001/collect"):
        shutil.copytree(src / part, out / part)
    collect = out / "gen_0001" / "collect"
    lines = (collect / "games.jsonl").read_text().splitlines()
    game = json.loads(lines[-1])
    n = int(game["rows"]) - 1
    lines.append(json.dumps({**game, "rows": n, "dole_index": place, "game_id": game_id or game["game_id"]}))
    (collect / "games.jsonl").write_text("\n".join(lines) + "\n")
    shard = generation_shards(collect)[-1]
    arrays, attrs = load_shard_arrays(shard)
    with np.load(shard.with_name(shard.name.replace(".zarr", ".meta.npz"))) as z:
        meta = {k: z[k] for k in z.files}
    size = len(meta["game_id"])
    take = np.arange(size - n, size) if own_shard else np.r_[:size, size - n:size]
    meta = {k: v[take] for k, v in meta.items()}
    meta["game_id"][-n:] = game_id or game["game_id"]
    if own_shard:
        shard = shard.with_name(f"shard_{int(shard.stem[-5:]) + 1:05d}.zarr")
    save_local_shard_arrays(shard, arrs={k: v if k.startswith("_") else v[take] for k, v in arrays.items()}, meta=attrs)
    np.savez(shard.with_name(shard.name.replace(".zarr", ".meta.npz")), **meta)
    (collect / "manifest.json").write_text("{}")
    return int(game["game_id"])


@pytest.mark.parametrize("own_shard", [False, True])
def test_a_game_played_twice_in_one_collect_trains_as_two_games(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_shard: bool) -> None:
    """On the loop's own collect. The control is the same collect with another id for the second game."""
    from chess_anti_engine.simple_rl.collect import generation_shards
    from scripts import simple_rl_loop
    from scripts import value_game_weighting_screen as screen
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    openings, model_config = _setup(tmp_path, monkeypatch)
    src = tmp_path / "src"
    assert simple_rl_loop.main(_argv(src, openings, model_config)) == 0

    def train(name: str, **kw: Any) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
        out = tmp_path / name
        game = _with_a_game_played_again(src, out, own_shard=own_shard, **kw)
        gen0 = out / "gen_0000" / "model.pt"
        summary = train_generation(run_dir=out, generation=1, init_checkpoint=gen0, prev_trainer_checkpoint=None,
                                   settings=_settings(value_game_weighting="sqrt"))
        return summary["value_game_weighting"], torch.load(out / "gen_0001" / "train" / "model.pt", map_location="cpu",
                                                           weights_only=True)["model"], game

    control, control_model, game = train("control", place=77, game_id=12345)
    twice, model, _ = train("twice", place=77)
    first = json.loads((src / "gen_0001" / "collect" / "games.jsonl").read_text().splitlines()[-1])["dole_index"]
    # keys sort before ids, so the second game (negative) comes first
    assert twice.pop("played_again") == [
        {"game_id": game, "collects": ["gen_0001", "gen_0001"], "dole_index": [77, first]}]
    assert control["games"] == 5
    assert twice == control
    assert model.keys() == control_model.keys()
    assert all(torch.equal(model[k], control_model[k]) for k in model)
    collect = tmp_path / "twice" / "gen_0001" / "collect"  # the offline screen reads the same five games
    table = gw.collect_games(collect)
    source = {"index": 0, "label": "twice", "table": table, "shards": generation_shards(collect),
              "held": np.zeros(table.game_id.size, dtype=bool)}
    rows = screen._load(source, held=False, keys=screen.VALUE_KEYS)
    combined = screen._combine([source], [rows])
    assert (combined["n"] > 0).sum() == 5
    assert sorted(combined["game_ids"]) == sorted([*np.unique(table.game_id), game])  # saved by its id, not its key
    with pytest.raises(gw.GameTableRefused, match="doubled record"):
        train("doubled", place=first)
    assert not (tmp_path / "doubled" / "gen_0001" / "train" / "manifest.json").exists()


def test_the_screen_tells_a_game_played_alike_from_a_copy() -> None:
    from scripts import value_game_weighting_screen as screen

    def combine(places: tuple[int, int]) -> dict[str, Any]:
        gid, zeros = np.array([9, 9]), np.zeros(2, dtype=np.int64)
        srcs = [{"index": i, "label": f"source {i}", "table": gw.CollectGames(
            game_id=gid, key=gid, ply=np.arange(2), shard=zeros,
            games_jsonl={9: {"rows": 2, "dole_index": place}}, record={})} for i, place in enumerate(places)]
        return screen._combine(srcs, [{"_game_id": gid, "is_network_turn": np.ones(2), "wdl_target": zeros}] * 2)

    assert combine((251, 625))["n"].tolist() == [2, 2]
    with pytest.raises(gw.GameTableRefused, match="another place"):
        combine((251, 251))


def test_settings_refuse_what_the_weighting_cannot_honour() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        _settings(value_game_weighting="linear").validate()
    with pytest.raises(ValueError, match="value_rows_per_game"):
        _settings(value_game_weighting="game", value_rows_per_game=2).validate()
    with pytest.raises(ValueError, match="sl_mix_frac"):
        _settings(value_game_weighting="sqrt", sl_mix_frac=0.1, sl_mix_dir="x").validate()
    with pytest.raises(ValueError, match="w_wdl 0"):
        _settings(value_game_weighting="game", w_wdl=0.0).validate()
    _settings(value_game_weighting="game").validate()


def test_driver_flag_is_pinned_and_an_old_run_resumes_as_position(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "vg"
    argv = _argv(run, openings, model_config, "--value-game-weighting", "sqrt")
    assert simple_rl_loop.main(argv) == 0
    assert json.loads((run / "run_config.json").read_text())["settings"]["value_game_weighting"] == "sqrt"
    summary = json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())["summary"]
    rec = summary["value_game_weighting"]  # read off the phase that ran, on the loop's own collect
    assert rec["scheme"] == "sqrt"
    assert rec["verification"]["1"]["games_jsonl"] == "rows match"
    more = list(argv)
    more[more.index("--generations") + 1] = "2"
    more[more.index("--value-game-weighting") + 1] = "game"
    with pytest.raises(SystemExit, match="value_game_weighting"):
        simple_rl_loop.main(more)
    old = tmp_path / "old"
    old_argv = _argv(old, openings, model_config)
    assert simple_rl_loop.main(old_argv) == 0
    cfg_path = old / "run_config.json"
    cfg = json.loads(cfg_path.read_text())
    assert "value_game_weighting" in cfg["settings"]
    del cfg["settings"]["value_game_weighting"]  # a run pinned before the flag
    cfg_path.write_text(json.dumps(cfg))
    assert simple_rl_loop.main(old_argv) == 0  # the default reads as position


def test_train_flags_rebuild_a_runs_pinned_train_recipe_without_the_arm_flags(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    from scripts import simple_rl_loop
    from scripts import value_game_weighting_screen as screen
    from tests.test_simple_rl_resume import _setup
    from tests.test_simple_rl_snapshots_arms import _argv

    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "src"
    assert simple_rl_loop.main(_argv(run, openings, model_config, "--value-game-weighting", "sqrt",
                                     "--value-head-lr-mult", "0.25")) == 0
    cfg = json.loads((run / "run_config.json").read_text())
    out = tmp_path / "flags.txt"
    assert screen.main(["train-flags", "--run-config", str(run / "run_config.json"), "--out", str(out)]) == 0
    flags = out.read_text().splitlines()
    for own in ("--value-game-weighting", "--init-optimizer-state", "--warmup-steps"):
        assert own not in flags
    assert flags[flags.index("--value-head-lr-mult") + 1] == "0.25"
    # An execution-only train flag is not in run_config.json (so not in ADDED_SINCE_PINNING either): left out.
    assert "pack_window_rows" not in cfg["settings"]
    assert "pack_window_rows" in simple_rl_loop.RUN_CONFIG_EXEMPT
    assert "--pack-window-rows" not in flags
    p = argparse.ArgumentParser()
    simple_rl_loop._train_args(p)
    back = vars(p.parse_args(flags))
    pinned = {**simple_rl_loop.ADDED_SINCE_PINNING, **cfg["settings"]}
    skip = set(screen.ARM_SET_TRAIN_FLAGS) | set(simple_rl_loop.RUN_CONFIG_EXEMPT)
    assert {d: v for d, v in back.items() if d not in skip} == {d: pinned[d] for d in back if d not in skip}
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps({**cfg, "changes": [{"diff": {"lr": {"was": 1e-3, "now": 5e-4}}, "argv": []}]}))
    with pytest.raises(SystemExit, match="touch train flag"):
        screen.main(["train-flags", "--run-config", str(changed), "--out", str(out)])
    with pytest.raises(SystemExit, match="--registered-sources"):
        screen.main(["train-flags", "--run-config", str(changed), "--accept-changes", "--out", str(out)])


def test_train_recipe_checks_each_source_and_the_initial_optimizer(tmp_path: Path) -> None:
    from scripts import value_game_weighting_screen as screen

    stores = [tmp_path / f"gen_{g:04d}" / "collect" for g in range(51, 61)]
    expected = {"snapshot_updates": [125], "weight_average": "tail", "value_head_lr_mult": 0.25, "w_wdl": 0.25}
    for g, d in enumerate(stores, 51):
        p = d.parent / "train" / "manifest.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"generation": g, "stage": "train", "config": {"settings": expected},
                                 "inputs": {k: {"sha256": "start"} for k in ("init_checkpoint", "prev_trainer_checkpoint")}}))
    screen._check_train_seals(stores, expected, "start")
    with pytest.raises(SystemExit, match="51 through 60"):
        screen._check_train_seals(stores[:-1], expected, "start")
    for i in (0, 4, 9):
        p = stores[i].parent / "train" / "manifest.json"
        saved = p.read_text()
        obj = json.loads(saved)
        obj["config"]["settings"]["w_wdl"] = 1.0
        p.write_text(json.dumps(obj))
        with pytest.raises(SystemExit, match="train settings disagree"):
            screen._check_train_seals(stores, expected, "start")
        p.write_text(saved)
    p = stores[0].parent / "train" / "manifest.json"
    obj = json.loads(p.read_text())
    obj["inputs"]["prev_trainer_checkpoint"]["sha256"] = "other"
    p.write_text(json.dumps(obj))
    with pytest.raises(SystemExit, match="VA50"):
        screen._check_train_seals(stores, expected, "start")


def test_registered_eval_refuses_missing_or_duplicate_arms_before_loading(tmp_path: Path) -> None:
    from scripts import value_game_weighting_screen as screen

    args = ["eval", "--sources-file", "absent", "--control", "position", "--registered", "average",
            "--model", "position=a", "--model", "sqrt=b", "--out", str(tmp_path / "eval")]
    with pytest.raises(SystemExit, match="registered screen"):
        screen.main(args)
    with pytest.raises(SystemExit, match="unique"):
        screen.main([*args, "--model", "sqrt=c"])
    with pytest.raises(SystemExit, match="registered screen"):
        screen.main([*args, "--model", "game=c", "--model", "cap3=d"])
    with pytest.raises(SystemExit, match="0 or 8"):
        screen.main(["weights", "--registered", "--value-rows-per-game", "3", "--sources-file", "absent",
                     "--out", str(tmp_path / "eval")])
    assert not (tmp_path / "eval").exists()


# --- replay from one checkpoint, and the screen script --------------------------------------------------------------

def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def arms(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Two replay arms (position, game) from ONE starting checkpoint over ONE 3-source replay."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_replay import VA_TRAIN, _source_run, _sources_file

    root = tmp_path_factory.mktemp("vgw")
    src = _source_run(root, 3)
    for g in (1, 2, 3):  # whole games of 2..8 rows, games.jsonl counts to match
        n = int(np.load(src / f"gen_{g:04d}" / "collect" / "shards" / "shard_00000.meta.npz")["game_id"].size)
        lengths = np.resize(np.array([2, 8, 4, 6]), n)
        ids = np.repeat(np.arange(n), lengths)[:n]
        _relabel(src / f"gen_{g:04d}" / "collect", 1000 * g + ids)
        manifest_path = src / f"gen_{g:04d}" / "collect" / "manifest.json"
        m = json.loads(manifest_path.read_text())
        from chess_anti_engine.simple_rl.common import sha256_tree

        m["outputs"]["shards"]["sha256"] = sha256_tree(src / f"gen_{g:04d}" / "collect" / "shards")
        m["outputs"]["games"]["sha256"] = sha256_tree(src / f"gen_{g:04d}" / "collect" / "games.jsonl")
        m["counts"]["games"] = int(np.unique(ids).size)
        manifest_path.write_text(json.dumps(m))
    sources = _sources_file(root, src, [1, 2, 3])
    start = root / "start.pt"
    save_tiny_checkpoint(start)
    out = {}
    for scheme in ("position", "game"):
        o = root / f"out_{scheme}"
        argv = ["replay", "--out-dir", str(o), "--sources-file", str(sources), "--init-checkpoint", str(start),
                "--seed", "5", "--device", "cpu", *VA_TRAIN, "--value-game-weighting", scheme]
        assert simple_rl_loop.main(argv) == 0
        out[scheme] = o
    return {"root": root, "src": src, "sources": sources, "start": start, "out": out}


def test_replay_arms_start_from_one_checkpoint_and_differ_only_in_the_value_weight(arms: dict[str, Any]) -> None:
    from chess_anti_engine.simple_rl import replay as rp

    m = {s: json.loads((o / rp.REPLAY_MANIFEST).read_text()) for s, o in arms["out"].items()}
    for s in m:
        assert m[s]["init_model_sha256"] == _sha(arms["start"])
        assert m[s]["flags"]["init_checkpoint"]["realised"]["sha256"] == _sha(arms["start"])
        assert m[s]["flags"]["model_config"]["realised"] is None
        assert "--init-checkpoint" in m[s]["weights"]["trains_from"]
    assert m["game"]["flags"]["value_game_weighting"]["requested"] == "game"
    a, b = (dict(m[s]["settings_requested"]) for s in ("position", "game"))
    assert b.pop("value_game_weighting") == "game"
    assert a == b  # every other train setting matched
    assert [w["updates"] for w in m["position"]["windows"]] == [w["updates"] for w in m["game"]["windows"]]
    run = arms["out"]["game"] / rp.REPLAY_RUN
    rec = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())["summary"]["value_game_weighting"]
    assert set(rec["verification"]) == {"1", "2"}  # the window's two sources, each verified
    assert _sha(arms["out"]["position"] / "model.pt") != _sha(arms["out"]["game"] / "model.pt")


def test_replay_from_a_checkpoint_can_start_from_its_optimizer_state(arms: dict[str, Any], tmp_path: Path) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_replay import VA_TRAIN

    va = list(VA_TRAIN)
    va[va.index("--init-optimizer-state") + 1] = "checkpoint"
    o = tmp_path / "out_opt"
    argv = ["replay", "--out-dir", str(o), "--sources-file", str(arms["sources"]), "--init-checkpoint",
            str(arms["out"]["position"] / "model.pt"), "--seed", "5", "--device", "cpu", *va]
    assert simple_rl_loop.main(argv) == 0
    first = json.loads((o / "run" / "gen_0001" / "train" / "manifest.json").read_text())["summary"]
    assert first["optimizer_from_init_checkpoint"]["state_entries"] > 0


def test_replay_needs_exactly_one_of_model_config_and_init_checkpoint(arms: dict[str, Any], tmp_path: Path) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_replay import VA_TRAIN, _model_config

    base = ["replay", "--sources-file", str(arms["sources"]), "--seed", "5", "--device", "cpu", *VA_TRAIN]
    with pytest.raises(SystemExit, match="exactly one of --model-config"):
        simple_rl_loop.main([*base, "--out-dir", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="exactly one of --model-config"):
        simple_rl_loop.main([*base, "--out-dir", str(tmp_path / "b"), "--init-checkpoint", str(arms["start"]),
                             "--model-config", str(_model_config(tmp_path))])
    assert not (tmp_path / "a").exists()
    assert not (tmp_path / "b").exists()


def test_the_screen_script_reports_weights_and_compares_arms_on_the_same_held_out_games(
        arms: dict[str, Any], tmp_path: Path) -> None:
    from scripts import value_game_weighting_screen as screen

    w = tmp_path / "weights.json"
    assert screen.main(["weights", "--sources-file", str(arms["sources"]), "--value-rows-per-game", "3",
                        "--out", str(w)]) == 0
    rep = json.loads(w.read_text())
    assert rep["report"]["schemes"] == ["position", "sqrt", "game", "cap3"]
    cap = rep["value_rows_per_game_cap"]
    assert 0 < cap["chosen_value_rows"] < cap["value_rows"]  # games of 4-8 rows keep 3
    assert len(rep["sources"]) == 3
    assert all(s["verification"]["games_jsonl"] == "rows match" for s in rep["sources"])
    assert rep["normalisers"]["position"] == pytest.approx(1.0)
    for groups in rep["report"]["by"].values():
        for scheme in ("game", "cap3"):
            assert sum(g["weight_share"][scheme] for g in groups.values()) == pytest.approx(1.0)
    e = tmp_path / "eval.json"
    assert screen.main(["eval", "--sources-file", str(arms["sources"]), "--control", "position",
                        "--model", f"position={arms['out']['position'] / 'model.pt'}",
                        "--model", f"game={arms['out']['game'] / 'model.pt'}",
                        "--model", f"twin={arms['out']['position'] / 'model.pt'}",
                        "--bootstrap", "50", "--out", str(e)]) == 0
    ev = json.loads(e.read_text())
    assert ev["heldout_games"] > 0
    assert ev["metrics"]["all"]["game"]["row"]["rows"] == ev["heldout_value_rows"]
    twin = ev["paired_vs_control"]["twin"]["all"]["nll"]
    assert twin["row_weighted"] == {"diff": 0.0, "ci95": [0.0, 0.0]}
    assert "screen_verdict" not in ev
    assert "custody" not in ev
    assert ev["exploratory_verdict"]["twin"] == "NEUTRAL"
    assert ev["exploratory_verdict"]["game"] in ("PROMISING", "NEUTRAL", "HARMFUL")
    assert any(k.startswith("short") for k in ev["metrics"])
    assert any(k.startswith("long") for k in ev["metrics"])


def test_registered_eval_checks_the_recipe_before_loading_a_model(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import weighting_custody
    from chess_anti_engine.uci import model_loader
    from scripts import value_game_weighting_screen as screen

    sources = tmp_path / "sources"
    sources.write_text("example\n")
    report = tmp_path / "result.json"
    args = ["eval", "--sources-file", str(sources), "--registered", "average", "--control", "position",
            "--model", "position=a", "--model", "sqrt=b", "--model", "game=c", "--out", str(report)]
    monkeypatch.setattr(screen, "_source_tables", lambda _: [])
    monkeypatch.setattr(screen, "_registered_recipe", lambda *_: ([], {"w_wdl": 0.25}))
    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", lambda *_a, **_kw: pytest.fail("premature load"))

    def verify(srcs: list, models: dict, *, control: str, role: str) -> dict:
        assert srcs == []
        assert models == {"position": "a", "sqrt": "b", "game": "c"}
        assert control == "position"
        assert role == "average"
        return {"settings": {"w_wdl": 1.0}}

    monkeypatch.setattr(weighting_custody, "verify_replays", verify)
    with pytest.raises(SystemExit, match="settings differ"):
        screen.main(args)
    assert not report.exists()


def test_registered_evaluator_matches_clean_producer(monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import common
    from scripts import value_game_weighting_screen as screen

    args = screen.parser().parse_args(["eval", "--model", "position=a", "--control", "position",
                                       "--sources-file", "s", "--out", "o", "--device", "cuda"])
    pin = {"sha": "a" * 40, "dirty": False}
    monkeypatch.setattr(common, "git_identity", lambda: dict(pin))
    assert screen._registered_evaluator(args, pin) == {
        "git": pin, "device": "cuda", "batch": 1024, "seed": 0, "bootstrap": 2000}
    with pytest.raises(SystemExit, match="revision"):
        screen._registered_evaluator(args, {**pin, "sha": "b" * 40})
    for key, value in [("device", "cpu"), ("batch", 16), ("allow_busy_gpu", "override")]:
        with monkeypatch.context() as patch:
            patch.setattr(args, key, value)
            with pytest.raises(SystemExit, match="registered screen"):
                screen._registered_evaluator(args, pin)
    pin["dirty"] = True
    with pytest.raises(SystemExit, match="revision"):
        screen._registered_evaluator(args, pin)



def test_registered_logits_retain_source_order_masks_and_plies(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from scripts import value_game_weighting_screen as screen

    srcs = [{"table": SimpleNamespace(ply=np.array([5, 8, 17])), "held": np.array([True, False, True])},
            {"table": SimpleNamespace(ply=np.array([21])), "held": np.array([True])}]
    combined = {"game": np.array([1, 1, 0]), "game_source": np.array([1, 0]), "game_ids": np.array([17, 31]),
                "value": np.array([True, False, True]), "target": np.array([1, 0, 2])}
    logits = {name: np.arange(9, dtype=np.float32).reshape(3, 3) + i
              for i, name in enumerate(("position", "sqrt", "game"))}
    path = tmp_path / "eval_avg.npz"
    assert screen._save_logits(path, srcs, combined, logits) == _sha(path)
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays["source"].tolist() == [0, 0, 1]
        assert arrays["game_id"].tolist() == [31, 31, 17]
        assert arrays["ply"].tolist() == [5, 17, 21]
        for name in ("value", "target"):
            np.testing.assert_array_equal(arrays[name], combined[name])
        for name in logits:
            np.testing.assert_array_equal(arrays[name], logits[name])
    with pytest.raises(FileExistsError):
        screen._save_logits(path, srcs, combined, logits)
