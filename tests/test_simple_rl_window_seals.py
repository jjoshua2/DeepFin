"""Sealed rows and previous presentation counts must match what training reads."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.simple_rl.common import input_ref
from chess_anti_engine.simple_rl.learn import TrainSettings, load_window, presentation_counts
from scripts import simple_rl_loop
from tests.test_simple_rl_learn import _write_generation
from tests.test_simple_rl_resume import _setup
from tests.test_simple_rl_snapshots_arms import _argv, _stage


def _seal_rows(run: Path, g: int) -> Path:
    _write_generation(run, g, 8)
    collect = run / f"gen_{g:04d}" / "collect"
    shards = collect / "shards"
    (collect / "manifest.json").write_text(json.dumps(
        {"stage": "collect", "outputs": {"shards": input_ref(shards)}}))
    return shards


def _duplicate_shard(shards: Path) -> None:
    shutil.copytree(shards / "shard_00000.zarr", shards / "shard_99999.zarr")
    shutil.copy2(shards / "shard_00000.meta.npz", shards / "shard_99999.meta.npz")


@pytest.mark.parametrize("change", ["extra", "meta"])
def test_old_rows_in_the_active_window_are_still_sealed(tmp_path: Path, change: str) -> None:
    shards = _seal_rows(tmp_path, 1)
    _seal_rows(tmp_path, 2)
    settings = TrainSettings(presentations=2, holdout_frac=0)
    assert len(load_window(tmp_path, 2, settings)[3]) == 16
    if change == "extra":
        _duplicate_shard(shards)
    else:
        sidecar = shards / "shard_00000.meta.npz"
        with np.load(sidecar) as z:
            data = dict(z)
        data["game_id"][0] += 1
        np.savez(sidecar, **data)
    with pytest.raises(ValueError, match=r"gen_0001.*shards"):
        load_window(tmp_path, 2, settings)
    # P=1 no longer reads generation one's shards.
    assert len(load_window(tmp_path, 2, TrainSettings(holdout_frac=0))[3]) == 8


def test_presentation_cursor_cannot_be_rewound_in_place(tmp_path: Path) -> None:
    train = tmp_path / "gen_0001" / "train"
    train.mkdir(parents=True)
    record = train / "presented.npz"
    np.savez(record, gen=[], row=[], sl_end=42)
    (train / "manifest.json").write_text(json.dumps(
        {"stage": "train", "outputs": {"presented": input_ref(record)}}))
    assert presentation_counts(tmp_path, before_generation=2)[1] == 42
    np.savez(record, gen=[], row=[], sl_end=0)
    with pytest.raises(ValueError, match=r"presented\.npz"):
        presentation_counts(tmp_path, before_generation=2)


def test_redo_refuses_extra_shards_before_replacing_a_trained_phase(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openings, config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    argv = _argv(run, openings, config)
    assert simple_rl_loop.main(argv) == 0
    seal = run / "gen_0001" / "train" / "manifest.json"
    before = seal.read_bytes()
    _duplicate_shard(run / "gen_0001" / "collect" / "shards")
    with pytest.raises(SystemExit, match=r"gen_0001.*shards"):
        simple_rl_loop.main(_stage(argv, "train", "--redo"))
    assert seal.read_bytes() == before
    assert (run / "probe.npz").exists()


@pytest.mark.parametrize("change", ["extra", "redirect"])
def test_reference_rejects_an_unrecorded_source_even_if_every_recorded_file_matches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    openings, config = _setup(tmp_path, monkeypatch)
    source, arm = tmp_path / "source", tmp_path / "arm"
    assert simple_rl_loop.main(_stage(_argv(source, openings, config), "collect")) == 0
    argv = _argv(arm, openings, config, "--collect-from", str(source), init=source / "gen_0000" / "model.pt")
    assert simple_rl_loop.main(_stage(argv, "collect")) == 0
    if change == "extra":
        _duplicate_shard(source / "gen_0001" / "collect" / "shards")
    else:
        redirected = tmp_path / "other"
        shutil.copytree(source / "gen_0001" / "collect" / "shards", redirected / "shards")
        path = arm / "gen_0001" / "collect" / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["collect_reference"]["source_collect_dir"] = str(redirected)
        path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="source collect this arm references changed"):
        load_window(arm, 1, TrainSettings())


def test_old_reference_cannot_override_the_original_collect_digest(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl import replay
    from tests.test_simple_rl_replay import HOLDOUT, _arch, _source_run

    store = _source_run(tmp_path, 1) / "gen_0001" / "collect"
    arm = tmp_path / "arm"
    record, _ = replay.check_source(store, arch=_arch(), holdout_frac=HOLDOUT)
    replay.write_replay_reference(run_dir=arm, index=1, store=store, record=record)
    # Simulate a pre-fix reference that saw a different sidecar on its
    # second pass. Every individual input now matches the bytes on disk.
    meta = store / "shards" / "shard_00000.meta.npz"
    with np.load(meta) as z:
        arrays = dict(z)
    arrays["game_id"] = arrays["game_id"][::-1]
    np.savez(meta, **arrays)
    seal = arm / "gen_0001" / "collect" / "manifest.json"
    manifest = json.loads(seal.read_text())
    manifest["inputs"][f"source_shard_{meta.name}"] = input_ref(meta)
    seal.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="source_shards"):
        load_window(arm, 1, TrainSettings(holdout_frac=HOLDOUT))


def test_reference_hashes_match_independent_digests_with_one_read_per_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import common

    shards = _seal_rows(tmp_path, 1)
    _duplicate_shard(shards)
    expected = {f"source_shard_{p.name}": input_ref(p) for p in shards.iterdir()}
    manifest = {"outputs": {"shards": input_ref(shards)}}
    reads: list[Path] = []
    original = common.sha256_file

    def counting(path: Path) -> str:
        reads.append(path)
        return original(path)

    monkeypatch.setattr(common, "sha256_file", counting)
    assert common.verified_shard_refs(shards.parent, manifest) == expected
    assert sorted(reads) == sorted(p for p in shards.rglob("*") if p.is_file())
    # A linked store is visible to the loader but absent from os.walk's digest.
    (shards / "shard_99998.zarr").symlink_to(shards / "shard_00000.zarr", target_is_directory=True)
    with pytest.raises(ValueError, match="directory link"):
        common.verified_shard_refs(shards.parent, manifest)
