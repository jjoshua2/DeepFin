"""``--no-sf-labels`` / ``CollectSettings.sf_labels`` / ``GameConfig.sf_labels``: no P1 Stockfish label query.

The setting must (a) reach ``play_batch`` (the engine sees no label query), (b) change nothing but the label fields
of the rows (games, moves, results and every other row field byte-equal), (c) leave rows every reader takes, and
(d) be refused with every GameConfig option that reads a label.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.stockfish.pool import StockfishPool
from chess_anti_engine.stockfish.uci import StockfishPV, StockfishResult

_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 d7d5",
]
_ARCH = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}


class _CountingPool(StockfishPool):
    """The collect's label pool (the async production route), answered at once on the CPU; every query is kept."""

    def __init__(self) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.nodes = 1
        self.syzygy_path = None
        self.queries: list[str] = []

    def submit(self, fen: str, **_kwargs: Any) -> Future:
        self.queries.append(fen)
        moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
        pvs = [StockfishPV(m, np.array([0.3, 0.4, 0.3]), cp=10 * i) for i, m in enumerate(moves[:3])]
        done: Future = Future()
        done.set_result(StockfishResult(bestmove_uci=moves[0], wdl=np.array([0.3, 0.4, 0.3]), pvs=pvs, nodes=1))
        return done

    def close(self) -> None:
        pass


def _collect(tmp_path: Path, name: str, engine: str, monkeypatch: pytest.MonkeyPatch,
             **kw: Any) -> tuple[Path, list[str]]:
    """Play a tiny CPU collect; ``(gen dir, the FENs the label engine was asked)``."""
    from chess_anti_engine.simple_rl import collect as collect_mod
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from tests.simple_rl_helpers import QuietStockfish, save_tiny_checkpoint

    asked: list[str] = []

    def factory(_settings: Any, **_kw: Any) -> Any:
        if engine == "pool":
            pool = _CountingPool()
            pool.queries = asked
            return pool

        class _Sync(QuietStockfish):
            def search(self, fen: str, **kwargs: Any) -> Any:
                asked.append(fen)
                return super().search(fen, **kwargs)
        return _Sync([0.3, 0.4, 0.3])

    monkeypatch.setattr(collect_mod, "_open_stockfish", factory)
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    book = tmp_path / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    settings = CollectSettings(games=3, concurrency=3, sims=16, max_plies=30, rows_per_shard=100, book_mix=(1.0,),
                               seed=5, tree_reuse=False, **kw)
    gen = tmp_path / name / "gen_0001" / "collect"
    collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt, train_jsonl=book, settings=settings)
    return gen, asked


def _shard_arrays(gen: Path) -> dict[str, np.ndarray]:
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.collect import generation_shards

    shards = generation_shards(gen)
    assert shards
    parts = [load_shard_arrays(s, lazy=False, validate=True)[0] for s in shards]
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) if np.asarray(parts[0][k]).ndim else parts[0][k]
            for k in parts[0] if all(k in p for p in parts)}


def _digest(path: Path) -> str:
    with np.load(path) as z:
        h = hashlib.sha256()
        for k in sorted(z.files):
            h.update(k.encode() + np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("engine", ["pool", "sync"])
def test_labels_off_changes_only_the_label_fields(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    """The same collect with labels on and off: the engine is asked nothing when off; the games, the row meta and
    every non-label row field are byte-equal; the label fields are present when on and absent (flag 0, no dense
    array) when off."""
    from chess_anti_engine.simple_rl.collect import SF_LABEL_FIELDS, SF_LABEL_FLAGS

    on, asked_on = _collect(tmp_path, "on", engine, monkeypatch)
    off, asked_off = _collect(tmp_path, "off", engine, monkeypatch, sf_labels=False)
    # Without tablebases a ply-cap game's result is one terminal query of its final position (not a label; it
    # stays): the unlabelled collect asks exactly those, the labelled one those and a label per network turn.
    games = [json.loads(x) for x in (on / "games.jsonl").read_text().splitlines()]
    terminal = sorted(g["final_fen"] for g in games if g["cap_reached"])
    assert sorted(asked_off) == terminal
    assert len(asked_on) > len(terminal) + 10, "the labelled collect asked for no labels: the comparison is vacuous"

    assert (on / "games.jsonl").read_bytes() == (off / "games.jsonl").read_bytes()
    metas_on = sorted(p.relative_to(on) for p in on.rglob("*.npz"))
    assert metas_on
    assert metas_on == sorted(p.relative_to(off) for p in off.rglob("*.npz"))
    assert [_digest(on / p) for p in metas_on] == [_digest(off / p) for p in metas_on]

    a_on, a_off = _shard_arrays(on), _shard_arrays(off)
    label_keys = set(SF_LABEL_FIELDS) | set(SF_LABEL_FLAGS)
    # Labelled: every label field the engine's answer supports (the sync fake returns no PV lines, so no MultiPV).
    want = label_keys - ({"sf_policy_target", "has_sf_policy"}      # record_dense_sf_policy is off in the collect
                         | (set() if engine == "pool" else {"sf_multipv_raw", "has_sf_multipv_raw"}))
    assert want <= set(a_on)
    assert all(int(a_on[k].sum()) > 0 for k in want if k.startswith("has_"))
    # Unlabelled: none of them is stored, flag or array (the writer prunes a field no row carries; a reader
    # zero-fills the flag), and every other key and byte is the labelled collect's.
    assert not label_keys & set(a_off)
    assert set(a_on) - set(a_off) == want
    for k in sorted(a_off):
        assert np.array_equal(np.asarray(a_on[k]), np.asarray(a_off[k])), k

    cfg_on = json.loads((on / "manifest.json").read_text())["config"]
    cfg_off = json.loads((off / "manifest.json").read_text())["config"]
    assert "sf_labels" not in cfg_on["settings"]
    assert "sf_labels" not in cfg_on["dataclasses"]["game"]
    assert cfg_off["settings"]["sf_labels"] is False
    assert cfg_off["dataclasses"]["game"]["sf_labels"] is False


def test_every_reader_takes_unlabelled_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """validate_arrays, the server's arrays_to_samples, the collect's validating load_shard with the trainer's
    keys, and a window that mixes labelled and unlabelled shards."""
    from chess_anti_engine.replay.shard import arrays_to_samples, load_shard_arrays, validate_arrays
    from chess_anti_engine.simple_rl import learn
    from chess_anti_engine.simple_rl.collect import gather_rows, generation_shards, load_shard

    on, _ = _collect(tmp_path, "on", "pool", monkeypatch)
    off, _ = _collect(tmp_path, "off", "pool", monkeypatch, sf_labels=False)
    keys = learn.window_keys(learn.TrainSettings(device="cpu"))
    for shard in generation_shards(off):
        arrs, _meta = load_shard_arrays(shard, lazy=False, validate=True)
        validate_arrays(arrs)
        samples = arrays_to_samples(arrs)
        assert samples
        assert all(s.sf_wdl is None and s.sf_move_index is None for s in samples)
        assert set(keys) <= set(load_shard(shard, keys).arrays)
    both = [(s, None) for s in (*generation_shards(on), *generation_shards(off))]
    (mixed,) = gather_rows([both], keys=None)
    n_on = sum(len(load_shard(s, None).meta["game_id"]) for s in generation_shards(on))
    assert mixed["has_sf_wdl"][:n_on].any()
    assert not mixed["has_sf_wdl"][n_on:].any()
    (trained,) = gather_rows([both], keys=keys)
    assert {k for k in trained if not k.startswith("_")} == set(keys)
    assert not {k for k in trained if "sf" in k}


def test_a_label_on_a_row_of_an_unlabelled_collect_fails_the_collect(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The collect's own check: a play_batch that labels although the setting is off fails the process."""
    from dataclasses import replace

    from chess_anti_engine.simple_rl import collect as collect_mod

    real = collect_mod.build_configs

    def labelling(settings: Any, arch: Any, starts: Any) -> Any:
        cfg = real(settings, arch, starts)
        return {**cfg, "game": replace(cfg["game"], sf_labels=True)}

    monkeypatch.setattr(collect_mod, "build_configs", labelling)
    with pytest.raises(ValueError, match="Stockfish labels on plies"):
        _collect(tmp_path, "off", "pool", monkeypatch, sf_labels=False)


@pytest.mark.parametrize("reader", [
    {"record_sf_p0_policy": True}, {"record_sf_p0_regret": True}, {"sf_label_escalate_q_gap": 0.3},
    {"categorical_blend_frac": 0.5}, {"blindspot_harvest_out_path": "harvest.jsonl"},
])
def test_game_config_refuses_a_label_reader_without_labels(reader: dict[str, Any]) -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    GameConfig(**reader)                              # accepted with labels on
    with pytest.raises(ValueError, match="sf_labels=False with " + next(iter(reader))):
        GameConfig(sf_labels=False, **reader)


def test_the_loop_flag_reaches_the_game_config(tmp_path: Path) -> None:
    """``--no-sf-labels`` -> CollectSettings -> GameConfig; on by default, and pinned on for runs pinned before."""
    from scripts import simple_rl_loop as loop

    from chess_anti_engine.simple_rl.collect import build_configs, validate_settings

    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    for argv, want in ((base, True), ([*base, "--no-sf-labels"], False)):
        settings = loop.collect_settings(loop.parser().parse_args(argv))
        validate_settings(settings)
        assert settings.sf_labels is want
        assert build_configs(settings, _ARCH, tmp_path / "s.txt")["game"].sf_labels is want
        assert ("sf_labels" in settings.recorded_settings()) is (not want)
    assert loop.ADDED_SINCE_PINNING["sf_labels"] is True


def test_switching_labels_off_under_carried_games_keeps_only_the_earlier_labels(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generation 1 labelled, generations 2 and 3 not, games carried across. Generation 2's collect passes its own
    row check although it stores labels: every one is on a ply an earlier, labelled generation searched (before the
    game's first generation-2 ply). Generation 3, whose carried plies were all searched unlabelled, stores none."""
    from dataclasses import replace

    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl import collect as collect_mod
    from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_simple_rl_carry import SETTINGS, _collect as carry_collect

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    root = tmp_path / "run"
    carry_collect(root, 1)
    off = replace(SETTINGS, sf_labels=False)
    labelled: dict[int, list[tuple[int, int]]] = {}
    unlabelled: dict[int, int] = {}
    for g in (2, 3):
        gen = carry_collect(root, g, settings=off)
        nets = {int(x["game_id"]): x["nets"] for x in map(json.loads, (gen / "games.jsonl").read_text().splitlines())}
        labelled[g], unlabelled[g] = [], 0
        for shard in generation_shards(gen):
            arrs, _ = load_shard_arrays(shard, lazy=False, validate=True)
            meta = shard_row_meta(shard)
            flags = np.asarray(arrs.get("has_sf_wdl", np.zeros(len(meta["game_id"]), dtype=np.uint8)), dtype=bool)
            for gid, ply, flag in zip(meta["game_id"], meta["ply_index"], flags, strict=True):
                game_nets = nets[int(gid)]
                if not flag:
                    unlabelled[g] += 1
                    continue
                here = min((int(p) for p, n in game_nets if int(n) == g), default=None)
                assert here is not None, (g, int(gid), game_nets)
                assert int(ply) < here, (g, int(gid), int(ply), game_nets)
                assert any(int(n) == 1 for _p, n in game_nets), (g, int(gid), game_nets)
                labelled[g].append((int(gid), int(ply)))
    assert labelled[2], "no carried labelled ply reached generation 2: the exemption was never exercised"
    assert unlabelled[2] > 0
    assert labelled[3] == []
    assert unlabelled[3] > 0


def test_the_row_check_covers_every_ply_a_carry_run_searched_itself(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The other side of the carried-game exemption: only plies an EARLIER generation searched are exempt. An unlabelled
    generation 2 looks at every row from each game's first generation-2 ply on, that ply included, and at no other;
    a label on that very ply of a carried game refuses the collect."""
    from dataclasses import replace

    from chess_anti_engine.simple_rl import collect as collect_mod
    from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_simple_rl_carry import SETTINGS, _collect as carry_collect

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    one = replace(SETTINGS, collect_procs=1)       # plays in this process, where the patched predicate is seen
    off = replace(one, sf_labels=False)
    looked: set[tuple[int, int]] = set()
    planted: set[tuple[int, int]] = set()

    def has_label(sample: Any) -> bool:
        row = (int(sample.game_id), int(sample.ply_index))
        looked.add(row)
        return row in planted

    monkeypatch.setattr(collect_mod, "sample_has_sf_label", has_label)
    carry_collect(tmp_path / "clean", 1, settings=one)
    assert not looked, "a labelled collect ran the unlabelled collect's row check"
    gen = carry_collect(tmp_path / "clean", 2, settings=off)
    games = [json.loads(x) for x in (gen / "games.jsonl").read_text().splitlines()]
    first = {int(g["game_id"]): min((int(p) for p, n in g["nets"] if int(n) == 2), default=None) for g in games}
    rows: set[tuple[int, int]] = set()
    for shard in generation_shards(gen):
        meta = shard_row_meta(shard)
        rows |= {(int(g), int(p)) for g, p in zip(meta["game_id"], meta["ply_index"], strict=True)}
    searched_here = {(g, p) for g, p in rows if (start := first[g]) is not None and p >= start}
    assert looked == searched_here

    # A carried game with rows on both sides of the boundary, one of them on the boundary ply itself.
    carried = {g for g, _p in rows - searched_here}
    boundary = sorted((g, p) for g, p in searched_here if g in carried and p == first[g])
    assert boundary, "no carried game has a row on its first generation-2 ply: nothing to plant a label on"
    planted.add(boundary[0])
    carry_collect(tmp_path / "planted", 1, settings=one)
    with pytest.raises(ValueError, match=rf"game {boundary[0][0]} has Stockfish labels on plies \[{boundary[0][1]}\]"):
        carry_collect(tmp_path / "planted", 2, settings=off)


@pytest.mark.parametrize(("labels", "nodes", "refused"), [
    (False, 2, True), (False, 1, False), (True, 2, False), (True, 1, False),
])
def test_sf_nodes_other_than_one_is_refused_without_labels(labels: bool, nodes: int, refused: bool) -> None:
    """Without labels the node budget only sizes the ply-cap terminal query, which cannot change a result: a value
    that would be recorded, pinned and ignored is refused before anything is pinned."""
    from chess_anti_engine.simple_rl.collect import CollectSettings, validate_settings

    settings = CollectSettings(games=2, sf_labels=labels, sf_nodes=nodes)
    if refused:
        with pytest.raises(ValueError, match="--sf-nodes 2 with --no-sf-labels"):
            validate_settings(settings)
    else:
        validate_settings(settings)


def test_the_loop_refuses_sf_nodes_without_labels(tmp_path: Path) -> None:
    from scripts import simple_rl_loop as loop

    from chess_anti_engine.simple_rl.collect import validate_settings

    argv = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1",
            "--no-sf-labels", "--sf-nodes", "2"]
    with pytest.raises(ValueError, match="with --no-sf-labels"):
        validate_settings(loop.collect_settings(loop.parser().parse_args(argv)))
