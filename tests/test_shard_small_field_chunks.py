"""One stored chunk for each small shard field; an untagged row stays a network turn; integer fields hold whole numbers.

The old writer cut every field into 512-row chunks. ``_old_chunks`` is a frozen copy of its rule, so the tests write
the same rows in both layouts and compare what the readers get.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.moves import COMPACT_POLICY_SIZE
from chess_anti_engine.replay import shard as shard_mod
from chess_anti_engine.replay.dataset import collate, collate_arrays
from chess_anti_engine.replay.sample import ReplaySample
from chess_anti_engine.replay.shard import (
    arrays_to_samples,
    load_shard_arrays,
    open_shard_arrays,
    samples_to_arrays,
    save_local_shard_arrays,
    validate_arrays,
    zeros_for_storage_field,
)
from chess_anti_engine.simple_rl.collect import gather_rows
from chess_anti_engine.simple_rl.common import sha256_tree
from chess_anti_engine.simple_rl.learn import TrainSettings, verify_window_shards

PLANES = 112
ROWS = 1100  # three 512-row chunks


def _old_chunks(arr: np.ndarray) -> tuple[int, ...]:
    n = int(arr.shape[0])
    lead = min(max(1, n), 512)
    if arr.ndim == 1:
        return (lead,)
    return (lead, *arr.shape[1:])


def _all_fields(n: int = ROWS) -> dict[str, np.ndarray]:
    """Rows with every stored field set, except the two wide inputs the collect does not write."""
    rng = np.random.default_rng(20261230)
    policy = np.zeros((n, COMPACT_POLICY_SIZE), dtype=np.float16)
    policy[np.arange(n), rng.integers(0, COMPACT_POLICY_SIZE, n)] = 1.0
    arrs = {
        "x": rng.integers(0, 2, (n, PLANES, 8, 8)).astype(np.float16),
        "policy_target": policy,
        "wdl_target": rng.integers(0, 3, n).astype(np.int8),
        "priority": rng.random(n).astype(np.float32),
        "has_policy": np.ones(n, dtype=np.uint8),
    }
    for spec in shard_mod._OPTIONAL_FIELD_SPECS:
        if spec.arr in ("x_lc0_root", "relations"):
            continue
        shape = zeros_for_storage_field(spec.arr, n=n, x_planes=PLANES, policy_size=COMPACT_POLICY_SIZE).shape
        # 0 or 1 is legal in every field (an index, a count, a flag); a distribution needs a positive sum.
        value = rng.integers(0, 2, shape).astype(spec.dtype)
        if spec.arr in shard_mod._OPTIONAL_DISTRIBUTION_FIELDS:
            value.reshape(n, -1)[:, 0] = 1
        arrs[spec.arr] = value
        arrs[spec.flag] = np.ones(n, dtype=np.uint8)
    return arrs


def _row_bytes(arr: np.ndarray) -> int:
    return arr.nbytes // arr.shape[0]


def _row_digests(arrs: Mapping[str, Any]) -> dict[str, str]:
    out = {}
    for name, value in arrs.items():
        a = np.ascontiguousarray(value)
        out[name] = hashlib.sha256(f"{a.dtype.str}{np.shape(value)}".encode() + a.tobytes()).hexdigest()
    return out


def _files(shard: Path) -> int:
    return sum(p.is_file() for p in shard.rglob("*"))


@pytest.fixture(scope="module")
def layouts(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, np.ndarray], Path, Path]:
    """(the rows, the shard in the old layout, the shard as the writer makes it now)."""
    root, arrs = tmp_path_factory.mktemp("layouts"), _all_fields()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shard_mod, "_local_chunks", _old_chunks)
        old = save_local_shard_arrays(root / "shard_00000.zarr", arrs=arrs)
    return arrs, old, save_local_shard_arrays(root / "shard_00001.zarr", arrs=arrs)


def test_a_small_field_is_one_file_and_a_wide_one_keeps_512_rows(
    layouts: tuple[dict[str, np.ndarray], Path, Path],
) -> None:
    arrs, old, new = layouts
    small = [k for k, v in arrs.items() if _row_bytes(v) < 512]
    wide = [k for k in arrs if k not in small]
    assert {"wdl_target", "has_policy", "game_id", "sf_multipv_raw", "categorical_target"} <= set(small)
    assert {"x", "policy_target", "legal_mask", "root_child_q"} <= set(wide)
    with open_shard_arrays(new, lazy=True) as (stored, _):
        assert {k: stored[k].chunks[0] for k in arrs} == {k: ROWS if k in small else 512 for k in arrs}
    # .zgroup, .zattrs and the seal; .zarray and .zattrs of each field; its chunks.
    assert _files(new) == 3 + 2 * len(arrs) + len(small) + 3 * len(wide)
    assert _files(old) == 3 + 2 * len(arrs) + 3 * len(small) + 3 * len(wide)


@pytest.mark.parametrize(("shape", "dtype", "chunks"), [
    ((ROWS, 511), np.uint8, (ROWS, 511)),
    ((ROWS, 512), np.uint8, (512, 512)),
    ((ROWS, 255), np.float16, (ROWS, 255)),
    ((ROWS, 16, 16), np.float16, (512, 16, 16)),
    ((40, 512), np.uint8, (40, 512)),
    ((0,), np.uint8, (1,)),
    ((0, 512), np.uint8, (1, 512)),
])
def test_the_limit_is_512_bytes_a_row(shape: tuple[int, ...], dtype: type, chunks: tuple[int, ...]) -> None:
    assert shard_mod._local_chunks(np.zeros(shape, dtype=dtype)) == chunks


@pytest.mark.parametrize("lazy", [False, True])
def test_both_layouts_give_the_rows_that_were_written(
    layouts: tuple[dict[str, np.ndarray], Path, Path], lazy: bool,
) -> None:
    arrs, old, new = layouts
    want = _row_digests(arrs)
    for path in (old, new):
        with open_shard_arrays(path, lazy=lazy) as (stored, _):
            assert _row_digests({k: np.asarray(stored[k]) for k in arrs}) == want
            assert {k for k in stored if not k.startswith("_")} == set(arrs)
    assert load_shard_arrays(old)[1] == load_shard_arrays(new)[1]


def test_the_learn_steps_reader_takes_both_layouts_in_one_window(
    layouts: tuple[dict[str, np.ndarray], Path, Path],
) -> None:
    arrs, old, new = layouts
    keep = np.random.default_rng(1).random(ROWS) < 0.5
    (from_old,), (from_new,) = gather_rows([[(old, keep)]]), gather_rows([[(new, keep)]])
    assert _row_digests(from_old) == _row_digests(from_new)
    (mixed,) = gather_rows([[(old, keep), (new, ~keep)]])
    want = {k: np.concatenate([v[keep], v[~keep]]) for k, v in arrs.items()}
    assert _row_digests({k: mixed[k] for k in arrs}) == _row_digests(want)


def test_a_lost_chunk_of_a_small_field_is_refused(
    layouts: tuple[dict[str, np.ndarray], Path, Path], tmp_path: Path,
) -> None:
    arrs, _, new = layouts
    few = save_local_shard_arrays(tmp_path / "shard_00000.zarr", arrs={k: v[:600] for k, v in arrs.items()})
    before = sha256_tree(few)
    (few / "wdl_target" / "0").unlink()
    assert sha256_tree(few) != before
    with pytest.raises(ValueError, match="stored chunk 'wdl_target/0'"):
        load_shard_arrays(few)
    assert (new / "wdl_target" / "0").is_file()


def _damage_a_chunk(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 1
    path.write_bytes(raw)


def _damage_the_fill_value(path: Path) -> None:
    raw = path.read_bytes()
    assert raw.count(b'"fill_value": 0') == 1
    path.write_bytes(raw.replace(b'"fill_value": 0', b'"fill_value": 1'))


@pytest.mark.parametrize(("file", "damage", "shard_seal_says"), [
    ("wdl_target/0", Path.unlink, "stored chunk 'wdl_target/0'"),
    ("x/1.0.0.0", Path.unlink, "stored chunk 'x/1.0.0.0'"),
    ("wdl_target/.zarray", _damage_the_fill_value, "declaration for 'wdl_target'"),
    ("wdl_target/0", _damage_a_chunk, None),
    ("x/1.0.0.0", _damage_a_chunk, None),
])
def test_the_seals_refuse_a_damaged_byte_and_a_missing_file(
    layouts: tuple[dict[str, np.ndarray], Path, Path], tmp_path: Path,
    file: str, damage: Callable[[Path], None], shard_seal_says: str | None,
) -> None:
    """A generation's seal is a digest of every byte of its shards; the learn step checks it before it reads a row.

    A shard's own seal binds the declarations and the list of chunk files. By its contract it does not read what is
    in a chunk, so there a damaged byte is left to the generation's seal (None).
    """
    arrs, _, _ = layouts
    collect = tmp_path / "gen_0001" / "collect"
    names = ("x", "policy_target", "wdl_target", "priority", "has_policy")
    (collect / "shards").mkdir(parents=True)
    shard = save_local_shard_arrays(collect / "shards" / "shard_00000.zarr", arrs={k: arrs[k][:600] for k in names})
    sealed = {"stage": "collect", "outputs": {"shards": {"sha256": sha256_tree(collect / "shards")}}}
    (collect / "manifest.json").write_text(json.dumps(sealed))
    # The new layout: 600 rows are one chunk of the small field and two of the wide one.
    assert {p.name for p in (shard / "wdl_target").iterdir()} == {".zarray", ".zattrs", "0"}
    assert {p.name for p in (shard / "x").iterdir()} == {".zarray", ".zattrs", "0.0.0.0", "1.0.0.0"}
    verify_window_shards(tmp_path, 1, TrainSettings())
    load_shard_arrays(shard)
    damage(shard / file)
    with pytest.raises(ValueError, match="does not match the sealed collect"):
        verify_window_shards(tmp_path, 1, TrainSettings())
    if shard_seal_says is not None:
        for lazy in (True, False):
            with pytest.raises(ValueError, match=re.escape(shard_seal_says)):
                load_shard_arrays(shard, lazy=lazy)


def _sample(tag: bool | None) -> ReplaySample:
    policy = np.zeros(COMPACT_POLICY_SIZE, dtype=np.float32)
    policy[0] = 1.0
    return ReplaySample(x=np.zeros((PLANES, 8, 8), dtype=np.float32), policy_target=policy, wdl_target=1,
                        is_network_turn=tag)


@pytest.mark.parametrize("tags", [(None, True, False), (None, False), (None, None)])
def test_a_missing_turn_tag_is_stored_as_missing(tags: tuple[bool | None, ...], tmp_path: Path) -> None:
    samples = [_sample(tag) for tag in tags]
    shard = save_local_shard_arrays(tmp_path / "shard_00000.zarr", arrs=samples_to_arrays(samples))
    stored, _ = load_shard_arrays(shard)
    if any(tag is not None for tag in tags):
        assert stored["has_is_network_turn"].tolist() == [tag is not None for tag in tags]
        # The losses read the value and not the flag: an untagged row counts, as it does where no row has a tag.
        assert stored["is_network_turn"].tolist() == [tag is not False for tag in tags]
    else:
        assert "is_network_turn" not in stored
        assert "has_is_network_turn" not in stored
    assert [s.is_network_turn for s in arrays_to_samples(stored)] == list(tags)


def test_the_list_path_and_the_array_path_count_the_same_rows() -> None:
    samples = [_sample(None), _sample(True), _sample(False)]
    listed = collate(samples, device="cpu")["is_network_turn"]
    assert listed.tolist() == [True, True, False]
    assert listed.tolist() == collate_arrays(samples_to_arrays(samples), device="cpu")["is_network_turn"].tolist()
    assert collate([_sample(None)], device="cpu")["is_network_turn"].tolist() == [True]


@pytest.mark.parametrize(("field", "value"), [
    ("wdl_target", [0.9, 1.9]),
    ("wdl_target", [np.nan, 1.0]),
    ("ply_index", [np.inf, 1.0]),
    ("has_policy", [0.5, 1.0]),
    ("game_id", [7.5, 8.0]),
    ("has_game_id", [0.5, 1.0]),
])
def test_a_value_that_an_integer_cast_would_change_is_refused(field: str, value: list[float], tmp_path: Path) -> None:
    arrs = {**samples_to_arrays([_sample(True), _sample(True)]), "game_id": np.array([7, 8]),
            "has_game_id": np.ones(2, dtype=np.uint8)}
    validate_arrays(arrs)
    arrs[field] = np.array(value, dtype=np.float32)
    message = f"^{field} must hold whole numbers; got other float32 values$"
    with pytest.raises(ValueError, match=message):
        validate_arrays(arrs)
    with pytest.raises(ValueError, match=message):
        validate_arrays(arrs, content=(field,))
    validate_arrays(arrs, content=("x",))  # a caller that does not read the field
    # The refusal comes before a shard is written.
    with pytest.raises(ValueError, match=message):
        save_local_shard_arrays(tmp_path / "shard_00000.zarr", arrs=arrs)
    assert list(tmp_path.iterdir()) == []


def test_every_type_that_reads_as_the_same_number_stays_legal() -> None:
    arrs = samples_to_arrays([_sample(True), _sample(False)])
    for dtype in (np.int64, np.uint8, np.int32, np.float32):
        validate_arrays({**arrs, "wdl_target": np.array([0, 2], dtype=dtype)})
    validate_arrays({**arrs, "is_network_turn": np.array([True, False]), "has_policy": np.array([True, True])})


def test_every_integer_field_of_the_schema_is_checked() -> None:
    defaults = {name: zeros_for_storage_field(name, n=1, x_planes=PLANES) for name in shard_mod._SHARD_FIELDS}
    integers = {name for name, value in defaults.items() if value.dtype.kind in "iu"}
    assert set(shard_mod._INTEGER_STORAGE_FIELDS) == integers
