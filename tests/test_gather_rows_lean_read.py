"""The lean, threaded shard read of ``collect.gather_rows`` / ``collect.load_shard`` is byte-identical to the old one.

The old path decoded and content-validated EVERY array of a shard (``load_shard_arrays(lazy=False, validate=True)``),
then copied the masked rows of the wanted fields through a temporary. The new one decodes only the wanted fields,
runs every content check of ``validate_arrays`` that reads them, copies the masked rows straight into the window and
reads several shards at once. The frozen copies below ARE the old path. Shards are written with the repo's own writer
(``samples_to_arrays`` + ``save_local_shard_arrays``, the producer seal included).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from chess_anti_engine.moves import COMPACT_POLICY_SIZE
from chess_anti_engine.replay.sample import ReplaySample
from chess_anti_engine.replay.shard import samples_to_arrays, save_local_shard_arrays
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl.collect import LoadedShard, gather_rows, load_shard

PLANES = 120


# ---- the pre-change reader, frozen ---------------------------------------------------------------
def _old_load_shard(shard: Path, keys: tuple[str, ...] | None) -> LoadedShard:
    from chess_anti_engine.replay.shard import load_shard_arrays

    declaration = collect._shard_declaration(shard, keys)
    arrays, _ = load_shard_arrays(shard, lazy=False, validate=True)
    return LoadedShard(keys, collect.shard_row_meta(shard), declaration,
                       {k: v for k, v in arrays.items() if k in declaration["fields"]})


def _old_gather_rows(groups: Any, *, keys: tuple[str, ...] | None = None,
                     loaded: dict[Path, LoadedShard] | None = None) -> list[dict[str, Any]]:
    from chess_anti_engine.replay.shard import load_shard_arrays, zeros_for_storage_field

    loaded = {} if loaded is None else loaded
    decl: dict[Path, dict[str, Any]] = {}
    for group in groups:
        for shard, _ in group:
            if shard not in decl:
                decl[shard] = loaded[shard].declaration if shard in loaded else collect._shard_declaration(shard, keys)
    outs: list[dict[str, Any]] = []
    plan: dict[Path, list[tuple[int, np.ndarray | None, int]]] = {}
    for gi, group in enumerate(groups):
        first = decl[group[0][0]]
        order: list[str] = []
        for shard, _ in group:
            order += [k for k in decl[shard]["order"] if k not in order]
        counts = [decl[s]["n"] if m is None else int(np.count_nonzero(m)) for s, m in group]
        out: dict[str, Any] = {}
        for k in order:
            if str(k).startswith("_"):
                out[k] = decl[group[0][0]]["metadata"][k]
                continue
            specs = []
            for s, _ in group:
                if k in decl[s]["fields"]:
                    specs.append(decl[s]["fields"][k])
                else:
                    z = zeros_for_storage_field(k, n=0, x_planes=first["x_planes"], policy_size=first["policy_size"])
                    specs.append((z.dtype, tuple(z.shape[1:])))
            out[k] = np.empty((sum(counts), *specs[0][1]), dtype=np.result_type(*[dt for dt, _ in specs]))
        outs.append(out)
        offset = 0
        for (shard, mask), c in zip(group, counts, strict=True):
            plan.setdefault(shard, []).append((gi, mask, offset))
            offset += c
    for shard, uses in plan.items():
        arrays = (loaded.pop(shard).arrays if shard in loaded
                  else load_shard_arrays(shard, lazy=False, validate=True)[0])
        n = decl[shard]["n"]
        for gi, mask, offset in uses:
            out = outs[gi]
            first = decl[groups[gi][0][0]]
            for k, dst in out.items():
                if str(k).startswith("_"):
                    continue
                src = arrays[k] if k in arrays else zeros_for_storage_field(
                    k, n=n, x_planes=first["x_planes"], policy_size=first["policy_size"])
                rows = src if mask is None else np.asarray(src)[mask]
                dst[offset:offset + rows.shape[0]] = rows
        del arrays
    return outs
# ---------------------------------------------------------------------------------------------------


def _samples(rng: np.random.Generator, n: int, *, with_search_wdl: bool) -> list[ReplaySample]:
    out = []
    for i in range(n):
        policy = rng.random(COMPACT_POLICY_SIZE).astype(np.float32)
        legal = (rng.random(COMPACT_POLICY_SIZE) < 0.05).astype(np.uint8)
        visits = np.where(legal, rng.integers(0, 50, COMPACT_POLICY_SIZE), -1).astype(np.float32)
        out.append(ReplaySample(
            x=rng.standard_normal((PLANES, 8, 8)).astype(np.float32),
            policy_target=policy / policy.sum(),
            wdl_target=int(rng.integers(0, 3)),
            priority=float(rng.random()),
            game_id=int(i // 7),
            ply_index=int(i % 7),
            sf_wdl=rng.dirichlet(np.ones(3)).astype(np.float32) if i % 3 else None,
            sf_move_index=int(rng.integers(0, COMPACT_POLICY_SIZE)) if i % 2 else None,
            prior_top1_index=int(rng.integers(0, COMPACT_POLICY_SIZE)),
            search_wdl=rng.dirichlet(np.ones(3)).astype(np.float32) if with_search_wdl else None,
            is_network_turn=bool(i % 2),
            legal_mask=legal,
            root_child_visits=visits,
            root_log_prior=np.log(policy / policy.sum()).astype(np.float32),
            root_survivor_q=float(rng.uniform(-1, 1)) if i % 4 else None,
        ))
    return out


def _write(path: Path, samples: list[ReplaySample]) -> Path:
    save_local_shard_arrays(path, arrs=samples_to_arrays(samples), meta={"positions": len(samples)})
    np.savez(path.with_name(path.name.replace(".zarr", ".meta.npz")),
             game_id=np.array([s.game_id for s in samples], dtype=np.int64))
    return path


@pytest.fixture(scope="module")
def shards(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    root = tmp_path_factory.mktemp("lean_read")
    rng = np.random.default_rng(20261221)
    # Different row counts; the third shard never sets search_wdl (flag only: the field is zero-filled from it).
    return [_write(root / f"shard_{i:05d}.zarr", _samples(rng, n, with_search_wdl=i != 2))
            for i, n in enumerate((37, 52, 29, 44))]


def _masks(shards: list[Path], seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.random(collect._shard_declaration(s, None)["n"]) < 0.7 for s in shards]


KEYS = ("x", "policy_target", "wdl_target", "priority", "has_policy", "legal_mask", "has_legal_mask",
        "search_wdl", "has_search_wdl", "is_network_turn", "has_is_network_turn", "root_survivor_q",
        "has_root_survivor_q", "sf_move_index", "has_sf_move", "root_child_visits")


def _groups(shards: list[Path]) -> list[list[tuple[Path, np.ndarray | None]]]:
    held = _masks(shards, 7)
    # Like load_window: train (~held), held-out (held, newest shards only), a sampled group reusing a shard.
    return [[(s, ~h) for s, h in zip(shards, held, strict=True)],
            [(s, h) for s, h in zip(shards[2:], held[2:], strict=True)],
            [(shards[1], None), (shards[3], held[3])]]


def _assert_identical(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> None:
    assert len(old) == len(new)
    for a, b in zip(old, new, strict=True):
        assert list(a) == list(b)  # same keys, same order
        for k in a:
            va, vb = np.asarray(a[k]), np.asarray(b[k])
            assert va.dtype == vb.dtype, k
            assert va.shape == vb.shape, k
            assert va.tobytes() == vb.tobytes(), k


@pytest.mark.parametrize("keys", [KEYS, None, ("x", "policy_target", "wdl_target"),
                                  ("policy_target", "root_child_visits", "has_root_child_visits", "search_wdl")])
@pytest.mark.parametrize("threads", [1, 3])
def test_lean_gather_equals_the_old_one(shards: list[Path], keys: tuple[str, ...] | None, threads: int) -> None:
    groups = _groups(shards)
    _assert_identical(_old_gather_rows(groups, keys=keys), gather_rows(groups, keys=keys, threads=threads))


@pytest.mark.parametrize("threads", [1, 4])
def test_lean_gather_with_read_ahead_equals_the_old_one(shards: list[Path], threads: int) -> None:
    groups = _groups(shards)
    old_loaded = {s: _old_load_shard(s, KEYS) for s in shards[:2]}
    new_loaded = {s: load_shard(s, KEYS) for s in shards[:2]}
    for s in shards[:2]:
        a, b = old_loaded[s], new_loaded[s]
        assert a.keys == b.keys
        assert list(a.arrays) == list(b.arrays)
        assert all(a.arrays[k].dtype == b.arrays[k].dtype and a.arrays[k].tobytes() == b.arrays[k].tobytes()
                   for k in a.arrays)
        assert a.meta.keys() == b.meta.keys()
        assert all(np.array_equal(a.meta[k], b.meta[k]) for k in a.meta)
        assert a.declaration["order"] == b.declaration["order"]
        assert a.declaration["n"] == b.declaration["n"]
        assert a.declaration["fields"] == b.declaration["fields"]
    timing: dict[str, Any] = {}
    new = gather_rows(groups, keys=KEYS, loaded=new_loaded, threads=threads, timing=timing)
    _assert_identical(_old_gather_rows(groups, keys=KEYS, loaded=old_loaded), new)
    assert new_loaded == {}   # taken, as before
    assert timing["read_ahead"] == 2
    assert timing["shards"] == 4


def test_load_shard_decodes_only_the_requested_fields(shards: list[Path]) -> None:
    keys = ("x", "wdl_target", "no_such_field")
    assert sorted(load_shard(shards[0], keys).arrays) == ["wdl_target", "x"]


def _corrupt(tmp_path: Path, shards: list[Path], i: int, field: str, value: float, row: int = 3) -> list[Path]:
    """Copies of ``shards`` with one value of shard ``i``'s ``field`` overwritten in place (its chunk rewritten)."""
    import shutil

    out = []
    for j, s in enumerate(shards):
        dst = tmp_path / s.name
        shutil.copytree(s, dst)
        meta = s.with_name(s.name.replace(".zarr", ".meta.npz"))
        shutil.copy(meta, tmp_path / meta.name)
        if j == i:
            arr = zarr.open_array(str(dst / field), mode="r+")
            arr[row] = value
        out.append(dst)
    return out


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize(("field", "value", "message"), [
    ("x", np.nan, "x contains NaN/Inf"),
    ("policy_target", -1.0, "policy_target contains negative values"),
    ("sf_move_index", COMPACT_POLICY_SIZE + 5, "sf_move_index active rows out of range"),
    ("search_wdl", np.inf, "search_wdl contains NaN/Inf"),
])
def test_a_corrupted_requested_field_is_refused(shards: list[Path], tmp_path: Path, threads: int,
                                                field: str, value: float, message: str) -> None:
    bad = _corrupt(tmp_path, shards, 1, field, value, row=1)   # row 1: has_sf_move is set there
    groups = [[(s, None) for s in bad]]
    with pytest.raises(ValueError, match=message):
        _old_gather_rows(groups, keys=KEYS)   # the old path refused it too
    with pytest.raises(ValueError, match=message):
        gather_rows(groups, keys=KEYS, threads=threads)
    with pytest.raises(ValueError, match=message):
        load_shard(bad[1], KEYS)


def test_an_unrequested_corrupted_field_is_not_decoded(shards: list[Path], tmp_path: Path) -> None:
    # The documented narrowing: content checks cover the fields read. sf_wdl is not in KEYS.
    bad = _corrupt(tmp_path, shards, 0, "sf_wdl", np.nan, row=1)
    groups = [[(s, None) for s in bad]]
    with pytest.raises(ValueError, match="sf_wdl contains NaN/Inf"):
        _old_gather_rows(groups, keys=KEYS)
    _assert_identical(_old_gather_rows([[(s, None) for s in shards]], keys=KEYS), gather_rows(groups, keys=KEYS))
    with pytest.raises(ValueError, match="sf_wdl contains NaN/Inf"):
        gather_rows(groups, keys=None)   # asked for: refused


def test_the_first_failing_shard_in_order_is_reported(shards: list[Path], tmp_path: Path) -> None:
    bad = _corrupt(tmp_path, shards, 1, "x", np.nan)
    zarr.open_array(str(bad[3] / "policy_target"), mode="r+")[2] = -1.0
    with pytest.raises(ValueError, match="x contains NaN/Inf"):
        gather_rows([[(s, None) for s in bad]], keys=KEYS, threads=4)


def test_the_thread_count_reaches_the_reader(shards: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    seen: set[str] = set()
    real = collect.read_shard_fields

    def spy(shard: Path, keys: tuple[str, ...] | None, scratch: Any = None) -> dict[str, np.ndarray]:
        seen.add(threading.current_thread().name)
        return real(shard, keys, scratch)

    monkeypatch.setattr(collect, "read_shard_fields", spy)
    groups = [[(s, None) for s in shards]]
    timing: dict[str, Any] = {}
    gather_rows(groups, keys=KEYS, threads=1, timing=timing)
    assert timing["threads"] == 1
    assert seen == {threading.current_thread().name}
    seen.clear()
    monkeypatch.setenv(collect.SHARD_READ_THREADS_ENV, "3")
    gather_rows(groups, keys=KEYS, timing=timing)
    assert timing["threads"] == 3
    assert seen
    assert all(t.startswith("gather_rows") for t in seen)
    monkeypatch.setenv(collect.SHARD_READ_THREADS_ENV, "0")
    with pytest.raises(ValueError, match=">= 1"):
        gather_rows(groups, keys=KEYS)
    monkeypatch.delenv(collect.SHARD_READ_THREADS_ENV)
    assert collect.shard_read_threads() == collect.DEFAULT_SHARD_READ_THREADS


def test_the_float16_finite_scan_equals_isfinite() -> None:
    from chess_anti_engine.replay import shard as shard_mod

    every = np.arange(1 << 16, dtype=np.uint16).view(np.float16)   # every float16 bit pattern
    for v in every[~np.isfinite(every)][:: 97]:
        a = np.zeros(3 * shard_mod._FINITE_SCAN + 5, dtype=np.float16)
        a[-1] = v   # in the last, partial slice
        assert shard_mod.all_finite(a) is False
    finite = every[np.isfinite(every)]
    assert shard_mod.all_finite(finite[: finite.size // 7 * 7].reshape(-1, 7)[:, ::2]) is True   # non-contiguous
    for i, v in enumerate(every):
        assert shard_mod.all_finite(np.array([0, v], dtype=np.float16)) is bool(np.isfinite(v)), hex(i)
    assert shard_mod.all_finite(np.array([1.0, np.nan], dtype=np.float32)) is False


def _unsealed(tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch, n: int = 40) -> Path:
    """A shard written like the production writer but without the producer seal (a legacy / pre-seal store), so its
    arrays can be edited afterwards without the seal refusing the open first."""
    from chess_anti_engine.replay import shard as shard_mod

    with monkeypatch.context() as m:
        m.setattr(shard_mod, "write_directory_producer_seal", lambda _g: None)
        return _write(tmp_path / name, _samples(np.random.default_rng(5), n, with_search_wdl=True))


@pytest.mark.parametrize("threads", [1, 2])
def test_a_requested_value_whose_flag_promises_it_is_refused_when_missing(
        shards: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int) -> None:
    import shutil

    bad = _unsealed(tmp_path, "shard_00009.zarr", monkeypatch)
    shutil.rmtree(bad / "root_child_visits")   # has_root_child_visits stays set on every row
    message = "has_root_child_visits is set but root_child_visits is missing"
    # The value alone, as SURPRISE_SOURCE_KEYS asks for it (its flag is not requested).
    keys = ("x", "policy_target", "wdl_target", "root_child_visits")
    groups = [[(shards[0], None), (bad, None)]]
    with pytest.raises(ValueError, match=message):
        _old_gather_rows(groups, keys=keys)
    with pytest.raises(ValueError, match=message):
        gather_rows(groups, keys=keys, threads=threads)
    with pytest.raises(ValueError, match=message):
        load_shard(bad, keys)
    with pytest.raises(ValueError, match=message):
        gather_rows(groups, keys=(*keys, "has_root_child_visits"), threads=threads)


@pytest.mark.parametrize("threads", [1, 2])
def test_a_field_shorter_than_its_declaration_is_refused(
        shards: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int) -> None:
    bad = _unsealed(tmp_path, "shard_00009.zarr", monkeypatch)
    group = zarr.open_group(str(bad), mode="r+")
    group.create_dataset("priority", data=np.asarray(group["priority"][:30]), overwrite=True)
    mask = np.ones(40, dtype=bool)
    mask[::3] = False
    for m in (None, mask):
        with pytest.raises(ValueError, match="field priority has 30 rows, its declaration 40"):
            gather_rows([[(shards[0], None), (bad, m)]], keys=KEYS, threads=threads)


def test_a_field_without_a_fill_value_is_not_decoded_into_the_reused_buffer(
        shards: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    bad = _unsealed(tmp_path, "shard_00009.zarr", monkeypatch)
    meta = bad / "wdl_target" / ".zarray"
    spec = json.loads(meta.read_text())
    spec["fill_value"] = None
    meta.write_text(json.dumps(spec))
    scratch = collect.DecodeScratch()
    keys = ("x", "wdl_target", "priority")
    collect.read_shard_fields(shards[0], keys, scratch)   # the buffer now holds another shard's bytes
    got = collect.read_shard_fields(bad, keys, scratch)
    assert not np.shares_memory(got["wdl_target"], scratch._buf)   # a fresh decode, never the stale buffer
    assert np.shares_memory(got["x"], scratch._buf)                # the others still use it
    fresh = collect.read_shard_fields(bad, keys)
    assert got["wdl_target"].tobytes() == fresh["wdl_target"].tobytes()


def test_the_float16_finite_scan_checks_every_slice_boundary() -> None:
    from chess_anti_engine.replay import shard as shard_mod

    step = shard_mod._FINITE_SCAN
    for at in (0, step - 1, step, 2 * step - 1, 2 * step, 3 * step - 1):
        for bad in (np.inf, -np.inf, np.nan):
            a = np.zeros(3 * step, dtype=np.float16)
            a[at] = bad
            assert shard_mod.all_finite(a) is False, (at, bad)
    assert shard_mod.all_finite(np.zeros(3 * step, dtype=np.float16)) is True


@pytest.mark.parametrize("raw", ["1_0", "١", " 2x", "1.5", "-1"])
def test_a_thread_count_that_is_not_a_plain_integer_is_refused(raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(collect.SHARD_READ_THREADS_ENV, raw)
    with pytest.raises(ValueError, match="plain positive integer"):
        collect.shard_read_threads()
