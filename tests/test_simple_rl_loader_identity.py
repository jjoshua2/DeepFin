"""The streaming row loader is value- and dtype-identical to the concatenating one.

``collect.gather_rows`` / ``learn.load_window`` replaced "load every shard, then
concatenate" (peak about twice the output, plus every target-source key). The
frozen copies below ARE that old loader; each target configuration -- stored
search WDL, survivor Q with the net's or a zero draw, the actor prior mix, and
a retargeted (no-rescale) collect -- must give the same training rows after
``prepare_targets``, the same held-out rows and the same presentation ids, on a
real two-generation multi-shard collect.
"""
from __future__ import annotations

import dataclasses
import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.collect import (
    concat_arrays,
    generation_shards,
    load_generation_rows,
    resolve_collect_dir,
    shard_row_meta,
)
from chess_anti_engine.simple_rl.learn import TARGET_SOURCE_KEYS, TRAIN_KEYS, TrainSettings
from chess_anti_engine.simple_rl.retarget import retarget_collect
from scripts import simple_rl_loop
from tests.test_simple_rl_resume import _argv, _setup


# ---- the pre-change loader, frozen -------------------------------------------------------------
def _old_load_generation_rows(collect_dir: Path, *, keys: tuple[str, ...] | None = None) -> tuple[
        dict[str, np.ndarray], dict[str, np.ndarray]]:
    from chess_anti_engine.replay.shard import load_shard_arrays

    shard_dir = resolve_collect_dir(collect_dir) / "shards"
    parts, metas = [], []
    for shard in sorted(shard_dir.glob("shard_*.zarr")):
        arrays, _ = load_shard_arrays(shard, lazy=False, validate=True)
        if keys is not None:
            arrays = {k: v for k, v in arrays.items() if k in keys or str(k).startswith("_")}
        parts.append(arrays)
        with np.load(shard.with_name(shard.name.replace(".zarr", ".meta.npz"))) as z:
            metas.append({k: z[k] for k in z.files})
    return concat_arrays(parts), {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}


def _old_load_window(run_dir: Path, generation: int, settings: TrainSettings) -> tuple[Any, ...]:
    gens = learn.phase_generations(generation, settings)
    train_parts, ids, holdout = [], [], None
    for g in gens:
        arrays, meta = _old_load_generation_rows(Path(run_dir) / f"gen_{g:04d}" / "collect",
                                                 keys=(*TRAIN_KEYS, *TARGET_SOURCE_KEYS))
        held = learn.holdout_mask(meta, settings.holdout_frac)
        train_parts.append(learn._select(arrays, ~held))
        rows = np.flatnonzero(~held)
        ids.append(np.stack([np.full(rows.size, g, dtype=np.int64), rows.astype(np.int64)], axis=1))
        if g == generation:
            holdout = learn._select(arrays, held)
    assert holdout is not None
    return concat_arrays(train_parts), holdout, gens, np.concatenate(ids, axis=0)
# -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp_path = tmp_path_factory.mktemp("loader")
    mp = pytest.MonkeyPatch()
    try:
        openings, model_config = _setup(tmp_path, mp)
        run = tmp_path / "run"  # 2 generations x 4 games of 30 rows, two games per shard
        argv = _argv(run, openings, model_config)
        argv[argv.index("--rows-per-shard") + 1] = "50"
        assert simple_rl_loop.main(argv) == 0
        out = tmp_path / "retargeted"
        retarget_collect(source_run_dir=run, generation=1, out_run_dir=out)
    finally:
        mp.undo()
    return run, out


def _same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    assert list(a) == list(b)
    for k in a:
        va, vb = np.asarray(a[k]), np.asarray(b[k])
        assert va.dtype == vb.dtype, k
        assert va.shape == vb.shape, k
        assert np.array_equal(va, vb, equal_nan=va.dtype.kind == "f"), k


def _holdout_u(game_id: int) -> float:
    import hashlib

    h = hashlib.sha256(f"holdout:{int(game_id)}".encode()).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64)


def _split_frac(shards: list[Path]) -> float:
    """A holdout fraction holding out the lowest-hash game of a multi-game shard
    and every game with a lower hash (none of which fills a shard alone)."""
    games = [sorted({int(g) for g in shard_row_meta(s)["game_id"]}, key=_holdout_u) for s in shards]
    us = sorted(_holdout_u(g) for gs in games for g in gs)
    for u in us:
        held = [[g for g in gs if _holdout_u(g) <= u] for gs in games]
        if any(0 < len(h) < len(gs) for h, gs in zip(held, games, strict=True)):
            return u + 1e-12
    raise AssertionError("no holdout fraction splits a shard")


SETTINGS = {
    "stored_search_wdl": TrainSettings(presentations=2, holdout_frac=0.25, value_search_weight=0.5,
                                       value_search_source="stored_search_wdl"),
    "survivor_q_net_draw": TrainSettings(presentations=2, holdout_frac=0.25, value_search_weight=0.5,
                                         value_search_source="survivor_q", value_draw_source="net"),
    "survivor_q_zero_draw": TrainSettings(presentations=2, holdout_frac=0.25, value_search_weight=0.5,
                                          value_search_source="survivor_q", value_draw_source="zero"),
    "actor_prior_mix": TrainSettings(presentations=2, holdout_frac=0.25, policy_prior_mix=0.6,
                                     prior_mix_source="actor"),
    "defaults": TrainSettings(presentations=2, holdout_frac=0.25),
}


@pytest.mark.parametrize("source", sorted(SETTINGS))
def test_the_streaming_window_equals_the_concatenating_one(runs: tuple[Path, Path], source: str) -> None:
    run, _ = runs
    shards = generation_shards(run / "gen_0002" / "collect")
    assert len(shards) > 1  # several shards per generation
    # Hold out exactly the games of one shard-sharing game's hash or below, so a
    # shard is split between train and held-out rows whatever games were played.
    settings = dataclasses.replace(SETTINGS[source], holdout_frac=_split_frac(shards))
    held = [learn.holdout_mask(shard_row_meta(s), settings.holdout_frac) for s in shards]
    assert any(0 < h.sum() < h.size for h in held)  # a shard split between train and held-out rows
    old = _old_load_window(run, 2, settings)
    new = learn.load_window(run, 2, settings)
    assert old[2] == new[2] == [1, 2]
    assert np.array_equal(old[3], new[3])
    old_train, old_info = learn.prepare_targets(old[0], settings)
    new_train, new_info = learn.prepare_targets(new[0], settings)
    assert old_info == new_info
    _same(old_train, new_train)
    _same({k: v for k, v in old[1].items() if k not in TARGET_SOURCE_KEYS},
          {k: v for k, v in new[1].items() if k not in TARGET_SOURCE_KEYS})
    if source == "survivor_q_net_draw":
        assert new_info["value_from_survivor_q"] > 0  # the source keys really were loaded and used
    if source == "actor_prior_mix":
        assert new_info["prior_mixed_rows"] > 0


def test_a_retargeted_collect_loads_identically(runs: tuple[Path, Path]) -> None:
    _, retargeted = runs
    for settings in (TrainSettings(presentations=1, holdout_frac=0.25),
                     TrainSettings(presentations=1, holdout_frac=0.25, value_search_weight=0.5)):
        old = _old_load_window(retargeted, 1, settings)
        new = learn.load_window(retargeted, 1, settings)
        assert np.array_equal(old[3], new[3])
        _same(learn.prepare_targets(old[0], settings)[0], learn.prepare_targets(new[0], settings)[0])
        _same({k: v for k, v in old[1].items() if k not in TARGET_SOURCE_KEYS},
              {k: v for k, v in new[1].items() if k not in TARGET_SOURCE_KEYS})


@pytest.mark.parametrize("keys", [None, TRAIN_KEYS], ids=["all_keys", "train_keys"])
def test_load_generation_rows_equals_the_concatenating_one(runs: tuple[Path, Path], keys: Any) -> None:
    run, _ = runs
    old_rows, old_meta = _old_load_generation_rows(run / "gen_0001" / "collect", keys=keys)
    new_rows, new_meta = load_generation_rows(run / "gen_0001" / "collect", keys=keys)
    _same(old_rows, new_rows)
    _same(old_meta, new_meta)


def test_only_the_configured_target_source_keys_are_loaded() -> None:
    assert learn.target_source_keys(TrainSettings()) == ()
    assert learn.target_source_keys(SETTINGS["stored_search_wdl"]) == ()
    assert set(learn.target_source_keys(SETTINGS["survivor_q_net_draw"])) == {
        "root_survivor_q", "has_root_survivor_q", "root_net_wdl", "has_root_net_wdl"}
    assert set(learn.target_source_keys(SETTINGS["survivor_q_zero_draw"])) == {
        "root_survivor_q", "has_root_survivor_q"}
    assert set(learn.target_source_keys(SETTINGS["actor_prior_mix"])) == {
        "has_root_log_prior", "root_log_prior", "root_child_visits"}


def test_a_field_missing_from_one_shard_is_zero_filled_as_before(runs: tuple[Path, Path], tmp_path: Path) -> None:
    """Mixed-schema shards: concat_arrays zero-fills an absent field with the schema default."""
    import shutil

    from chess_anti_engine.replay.shard import load_shard_arrays, save_local_shard_arrays

    run, _ = runs
    src = generation_shards(run / "gen_0001" / "collect")[:2]
    out = tmp_path / "gen_0001" / "collect" / "shards"
    out.mkdir(parents=True)
    for i, shard in enumerate(src):
        arrays, meta = load_shard_arrays(shard, lazy=False, validate=True)
        if i == 1:  # the second shard lacks an optional field pair
            arrays = {k: v for k, v in arrays.items() if k not in ("search_wdl", "has_search_wdl")}
        save_local_shard_arrays(out / shard.name, arrs={k: v for k, v in arrays.items()
                                                        if not str(k).startswith("_")}, meta=meta)
        meta_npz = shard.with_name(shard.name.replace(".zarr", ".meta.npz"))
        shutil.copy2(meta_npz, out / meta_npz.name)
    collect = tmp_path / "gen_0001" / "collect"
    old_rows, _ = _old_load_generation_rows(collect, keys=TRAIN_KEYS)
    new_rows, _ = load_generation_rows(collect, keys=TRAIN_KEYS)
    assert "search_wdl" in new_rows
    _same(old_rows, new_rows)


@pytest.mark.parametrize("source", ["actor", "reference"])
def test_the_chunked_prior_mix_equals_the_whole_window_one(runs: tuple[Path, Path], source: str,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare_targets' prior mix runs in row chunks; a chunk larger than the window
    is the pre-change whole-window computation, and every row is row-local."""
    run, _ = runs
    settings = TrainSettings(presentations=2, holdout_frac=0.25, policy_prior_mix=0.6, prior_mix_source=source)
    rows = learn.load_window(run, 2, settings)[0]
    if source == "reference":
        rows = {**rows, **_old_load_window(run, 2, settings)[0]}

    def reference(x: np.ndarray, legal: np.ndarray) -> np.ndarray:  # a deterministic row-local prior
        w = np.abs(np.asarray(x, dtype=np.float64).reshape(len(x), -1)[:, :1858]) + 1.0
        return np.where(legal, w, 0.0)

    ref = reference if source == "reference" else None
    monkeypatch.setattr(learn, "PRIOR_MIX_CHUNK_ROWS", 10**9)
    whole, whole_info = learn.prepare_targets(rows, settings, ref)
    monkeypatch.setattr(learn, "PRIOR_MIX_CHUNK_ROWS", 7)
    chunked, chunked_info = learn.prepare_targets(rows, settings, ref)
    assert whole_info == chunked_info
    assert whole_info["prior_mixed_rows"] > 7  # several chunks really ran
    _same(whole, chunked)


def test_gather_rows_fills_every_group_at_its_own_offsets(runs: tuple[Path, Path]) -> None:
    """Two groups drawing interleaved, partial row masks from the same shards each
    equal the concatenation of their masked per-shard arrays."""
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.collect import gather_rows

    run, _ = runs
    shards = [*generation_shards(run / "gen_0001" / "collect"), *generation_shards(run / "gen_0002" / "collect")]
    loaded = [load_shard_arrays(s, lazy=False, validate=True)[0] for s in shards]
    rng = np.random.default_rng(0)
    masks = [rng.random(int(a["x"].shape[0])) < 0.5 for a in loaded]
    groups = [[(s, m) for s, m in zip(shards, masks, strict=True)],
              [(s, ~m) for s, m in zip(shards, masks, strict=True)][::-1]]
    got = gather_rows(groups, keys=TRAIN_KEYS)
    for group, out in zip(groups, got, strict=True):
        parts = [learn._select({k: v for k, v in loaded[shards.index(s)].items()
                                if k in TRAIN_KEYS or str(k).startswith("_")}, m) for s, m in group]
        _same(concat_arrays(parts), out)


# ---- the bit-packed window (packed_rows, --pack-window-rows) ----------------------------------
def _epoch_identical(shards: list[Path], held: list[np.ndarray], seed: int = 7, batch: int = 64) -> tuple[int, dict]:
    """Build the unpacked and the packed window over ``shards`` (with ``held`` out) and compare every
    served batch of a fixed-seed epoch, then every mirrored batch under BOTH mirror rules, byte for byte
    (dtype, shape, layout, values); then the held-out rows; then every row's x / legal_mask."""
    from chess_anti_engine.replay.augment import (
        MIRROR_RULE_ALL,
        MIRROR_RULE_NO_CASTLING_RIGHTS,
        maybe_mirror_batch_arrays,
    )
    from chess_anti_engine.simple_rl.collect import gather_rows
    from chess_anti_engine.simple_rl.packed_rows import PackedMask, PackedPlanes

    keys = (*TRAIN_KEYS, "_input_history_encoding")
    groups = [[(s, ~h) for s, h in zip(shards, held, strict=True)], [(s, h) for s, h in zip(shards, held, strict=True)]]
    dense, dense_h = gather_rows(groups, keys=keys)
    packed, packed_h = gather_rows(groups, keys=keys, pack=[True, False])
    assert isinstance(packed["x"], PackedPlanes)
    assert isinstance(packed["legal_mask"], PackedMask)
    assert list(dense_h) == list(packed_h)
    for k in dense_h:
        assert np.asarray(dense_h[k]).tobytes() == np.asarray(packed_h[k]).tobytes(), k
    n = int(dense["x"].shape[0])
    assert packed["x"].shape == dense["x"].shape
    assert packed["legal_mask"].shape == dense["legal_mask"].shape
    enc = str(np.asarray(dense["_input_history_encoding"]))
    served, mirrored_by_rule = 0, {}
    for rule in (MIRROR_RULE_ALL, MIRROR_RULE_NO_CASTLING_RIGHTS):
        batches, _ = learn.plan_batches(n, batch_size=batch, sl_frac=0.0, sl_available=0,
                                        rng=np.random.default_rng(seed))
        a = learn.ScheduledSampler(dense, batches, rng=np.random.default_rng(seed), mirror_rule=rule)
        b = learn.ScheduledSampler(packed, batches, rng=np.random.default_rng(seed), mirror_rule=rule)
        ra, rb = np.random.default_rng(seed + 1), np.random.default_rng(seed + 1)
        mirrored = 0
        for _ in batches:
            ba, bb = a.sample_batch_arrays(batch), b.sample_batch_arrays(batch)
            assert list(ba) == list(bb)
            for k in ba:
                va, vb = np.asarray(ba[k]), np.asarray(bb[k])
                assert (va.dtype, va.shape, va.flags.c_contiguous) == (vb.dtype, vb.shape, vb.flags.c_contiguous), k
                assert va.tobytes() == vb.tobytes(), k
            ma = maybe_mirror_batch_arrays(dict(ba), rng=ra, prob=0.5, input_history_encoding=enc)
            mb = maybe_mirror_batch_arrays(dict(bb), rng=rb, prob=0.5, input_history_encoding=enc)
            assert list(ma) == list(mb)
            for k in ma:
                assert np.asarray(ma[k]).tobytes() == np.asarray(mb[k]).tobytes(), (rule, k)
            mirrored += int(np.asarray(ma["x"]).tobytes() != np.asarray(ba["x"]).tobytes())
            served += int(np.asarray(ba["x"]).shape[0])
        mirrored_by_rule[rule] = mirrored
    assert served == 2 * n
    for start in range(0, n, 4096):   # the full plane check: every row, every plane
        idx = np.arange(start, min(n, start + 4096))
        assert packed["x"].take_rows(idx).tobytes() == np.asarray(dense["x"])[idx].tobytes()
        assert packed["legal_mask"].take_rows(idx).tobytes() == np.asarray(dense["legal_mask"])[idx].tobytes()
    return n, mirrored_by_rule


@pytest.fixture(scope="module")
def root_runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The ``runs`` collect under production's input encoding (lc0_root_legacy_meta + v2_threats)."""
    import json

    tmp_path = tmp_path_factory.mktemp("loader_root")
    mp = pytest.MonkeyPatch()
    try:
        openings, model_config = _setup(tmp_path, mp)
        cfg = json.loads(model_config.read_text())
        cfg.update(input_history_encoding="lc0_root_legacy_meta", input_extra_features="v2_threats")
        model_config.write_text(json.dumps(cfg))
        run = tmp_path / "run"
        argv = _argv(run, openings, model_config)
        argv[argv.index("--rows-per-shard") + 1] = "50"
        assert simple_rl_loop.main(argv) == 0
        out = tmp_path / "retargeted"
        retarget_collect(source_run_dir=run, generation=1, out_run_dir=out)
    finally:
        mp.undo()
    return run, out


def test_the_legacy_encoding_is_refused_not_packed(runs: tuple[Path, Path]) -> None:
    from chess_anti_engine.simple_rl.packed_rows import PackedRowsRefused

    run, _ = runs
    with pytest.raises(PackedRowsRefused, match="no declared non-binary plane set"):
        learn.load_window(run, 2, TrainSettings(presentations=2, holdout_frac=0.25, pack_window=True))


def test_a_packed_epoch_serves_the_unpacked_batches_byte_for_byte(root_runs: tuple[Path, Path]) -> None:
    from chess_anti_engine.replay.augment import MIRROR_RULE_ALL

    run, rt = root_runs
    for collect in (run / "gen_0001" / "collect", run / "gen_0002" / "collect", rt / "gen_0001" / "collect"):
        shards = generation_shards(collect)
        held = [learn.holdout_mask(shard_row_meta(s), 0.25) for s in shards]
        assert any(h.any() for h in held)
        assert any((~h).any() for h in held)
        n, mirrored = _epoch_identical(shards, held, batch=16)
        assert n > 30
        assert mirrored[MIRROR_RULE_ALL] > 0


def test_load_window_packed_equals_unpacked(root_runs: tuple[Path, Path]) -> None:
    run, _ = root_runs
    settings = TrainSettings(presentations=2, holdout_frac=0.25)
    plain = learn.load_window(run, 2, settings)
    packed = learn.load_window(run, 2, dataclasses.replace(settings, pack_window=True))
    assert type(packed[0]["x"]).__name__ == "PackedPlanes"
    assert type(packed[1]["x"]).__name__ == "ndarray"
    assert plain[2] == packed[2]
    assert np.array_equal(plain[3], packed[3])
    idx = np.arange(int(plain[0]["x"].shape[0]))
    for k in plain[0]:
        got = packed[0][k] if str(k).startswith("_") else learn.take(packed[0][k], idx)
        assert np.asarray(plain[0][k]).tobytes() == np.asarray(got).tobytes(), k
    for k in plain[1]:
        assert np.asarray(plain[1][k]).tobytes() == np.asarray(packed[1][k]).tobytes(), k


REAL = os.environ.get("SIMPLE_RL_PACKED_REAL_SHARDS")


@pytest.mark.skipif(not REAL, reason="SIMPLE_RL_PACKED_REAL_SHARDS not set (banked pools; run by hand)")
@pytest.mark.parametrize("pattern", (REAL or "-").split(":"))
def test_real_shards_epoch_byte_identity(pattern: str) -> None:
    """Two shards of each ``:``-separated glob (full rows), held out at the production 0.05."""
    shards = [Path(p) for p in sorted(glob.glob(pattern))[:2]]
    assert shards, pattern
    held = [learn.holdout_mask(shard_row_meta(s), 0.05) for s in shards]
    n, mirrored = _epoch_identical(shards, held, batch=512)
    assert all(v > 0 for v in mirrored.values()), mirrored
    print(f"REAL {pattern}: {n} train rows + {int(sum(h.sum() for h in held))} held out: byte-identical "
          f"over a fixed-seed epoch under both mirror rules (batches with mirrored rows: {mirrored})")

