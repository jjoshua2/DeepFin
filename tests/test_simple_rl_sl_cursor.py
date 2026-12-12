"""The exact-once supervised cursor must still point into the same shuffle."""
from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.replay.shard import samples_to_arrays, save_local_shard_arrays
from chess_anti_engine.simple_rl import learn
from scripts import simple_rl_loop
from tests.simple_rl_helpers import save_tiny_checkpoint
from tests.test_simple_rl_learn import _rows, _write_generation
from tests.test_simple_rl_resume import _argv, _setup
from tests.test_simple_rl_snapshots_arms import _stage


def _shard(path: Path, seed: int) -> None:
    samples, _ = _rows(24, marker=0, seed=seed)
    for i, sample in enumerate(samples):
        sample.x[0, 0, 0] = seed * 24 + i
    save_local_shard_arrays(path, arrs=samples_to_arrays(samples))


def test_a_new_shard_cannot_reshuffle_an_active_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus"
    run = tmp_path / "run"
    _shard(corpus / "a.zarr", 0)
    for g in (1, 2, 3):
        _write_generation(run, g, 8)
    initial = save_tiny_checkpoint(tmp_path / "init.pt")
    settings = learn.TrainSettings(batch_size=8, holdout_frac=0, seed=2, sl_mix_dir=str(corpus), sl_mix_frac=0.5)
    served: list[int] = []
    real = learn.ScheduledSampler.sample_batch_arrays

    def track(self: learn.ScheduledSampler, batch_size: int) -> dict[str, np.ndarray]:
        batch = real(self, batch_size)
        if self.served_sl[-1].size:
            served.extend(batch["x"][-4:, 0, 0, 0].astype(int).tolist())
        return batch

    monkeypatch.setattr(learn.ScheduledSampler, "sample_batch_arrays", track)
    learn.train_generation(run_dir=run, generation=1, init_checkpoint=initial,
                           prev_trainer_checkpoint=None, settings=settings)
    assert len(set(served)) == len(served) == 8
    checkpoint = run / "gen_0001" / "train" / "model.pt"
    first = learn.read_manifest(checkpoint.parent)
    assert first is not None
    with pytest.raises(ValueError, match="SL cursor"):
        learn._check_sl_cursor(run, 2, settings, 0, first["inputs"])
    learn._check_sl_cursor(run, 2, replace(settings, sample_with_replacement=True), 8, {})
    _shard(corpus / "b.zarr", 1)
    with pytest.raises(ValueError, match="SL cursor"):
        learn.train_generation(run_dir=run, generation=2, init_checkpoint=checkpoint,
                               prev_trainer_checkpoint=None, settings=settings)
    assert len(served) == 8
    assert not (run / "gen_0002" / "train" / "manifest.json").exists()
    # A phase with the mix off neither needs the corpus nor loses its position.
    paused = learn.train_generation(run_dir=run, generation=2, init_checkpoint=checkpoint,
                                    prev_trainer_checkpoint=None, settings=replace(settings, sl_mix_frac=0))
    assert paused["sl_cursor"] == [8, 8]
    assert len(served) == 8
    checkpoint = run / "gen_0002" / "train" / "model.pt"
    (corpus / "b.zarr").rename(corpus / "b.saved")
    for changed in (replace(settings, seed=3), replace(settings, sl_mix_max_rows=16)):
        with pytest.raises(ValueError, match="SL cursor"):
            learn.train_generation(run_dir=run, generation=3, init_checkpoint=checkpoint,
                                   prev_trainer_checkpoint=None, settings=changed)
    # A restored corpus can continue the original shuffle without replay.
    result = learn.train_generation(run_dir=run, generation=3, init_checkpoint=checkpoint,
                                    prev_trainer_checkpoint=None, settings=settings)
    assert result["sl_cursor"] == [8, 16]
    assert len(set(served)) == len(served) == 16
    # A direct retry must leave the previous trained phase sealed on refusal.
    seal = run / "gen_0003" / "train" / "manifest.json"
    before = seal.read_bytes()
    with pytest.raises(ValueError, match="SL cursor"):
        learn.train_generation(run_dir=run, generation=3, init_checkpoint=checkpoint,
                               prev_trainer_checkpoint=None, settings=replace(settings, seed=3))
    assert seal.read_bytes() == before


def test_refused_sl_redo_preserves_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openings, config = _setup(tmp_path, monkeypatch)
    run, corpus = tmp_path / "run", tmp_path / "sl"
    argv = [*_argv(run, openings, config), "--sl-mix-dir", str(corpus), "--sl-mix-frac", "0.0625"]
    assert simple_rl_loop.main(_stage(argv, "collect")) == 0
    shards = sorted((run / "gen_0001" / "collect" / "shards").glob("*.zarr"))
    for shard in shards[:-1]:
        shutil.copytree(shard, corpus / shard.name)
    assert simple_rl_loop.main(argv) == 0
    files = [run / learn.LEDGER, run / simple_rl_loop.RUN_CONFIG,
             *(run / f"gen_{g:04d}" / "train" / "manifest.json" for g in (1, 2))]
    saved = [p.read_bytes() for p in files]
    redo = _stage(argv, "train", "--redo", "--redo-downstream", "--allow-config-change")
    # A larger mix would exhaust this corpus and move the next generation aside.
    with pytest.raises(SystemExit, match="SL corpus exhausted"):
        simple_rl_loop.main([*redo, "--sl-mix-frac", "0.75"])
    assert [p.read_bytes() for p in files] == saved
    shutil.copytree(shards[-1], corpus / shards[-1].name)
    redo[redo.index("--generation") + 1] = "2"
    with pytest.raises(SystemExit, match="SL cursor"):
        simple_rl_loop.main(redo)
    assert [p.read_bytes() for p in files] == saved
    assert not (run / "superseded").exists()


def test_a_mixed_shard_needs_search_labels_on_every_selected_row(tmp_path: Path) -> None:
    samples, _ = _rows(5, marker=0, seed=1)
    samples[-1] = replace(samples[-1], search_wdl=None)
    save_local_shard_arrays(tmp_path / "mixed.zarr", arrs=samples_to_arrays(samples))
    with pytest.raises(ValueError, match="search_wdl"):
        learn.load_sl_corpus(tmp_path, max_rows=5, seed=0, need_search=True)
    assert len(learn.load_sl_corpus(tmp_path, max_rows=4, seed=0, need_search=True)["x"]) == 4
    assert len(learn.load_sl_corpus(tmp_path, max_rows=5, seed=0, need_search=False)["x"]) == 5
