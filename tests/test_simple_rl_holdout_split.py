"""A collect that lies wholly on one side of the hold-out: with every game held out the phase is refused before it loads
or writes anything (it used to crash in the first update); with none held out it trains and says what is missing."""
from __future__ import annotations

from itertools import count, islice
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.common import is_holdout_game
from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
from scripts import simple_rl_loop as loop
from tests.simple_rl_helpers import save_tiny_checkpoint
from tests.test_simple_rl_learn import _write_generation
from tests.test_simple_rl_resume import _setup
from tests.test_simple_rl_snapshots_arms import _argv, _stage

FRAC = 0.5


def _collect(run: Path, g: int, *, held: int, trained: int) -> None:
    """A sealed collect of 4-row games, ``held`` of them in the hold-out at FRAC and ``trained`` outside it."""
    _write_generation(run, g, 4 * (held + trained))
    ids = [i for side, n in ((True, held), (False, trained))
           for i in islice((i for i in count(1000 * g) if is_holdout_game(i, FRAC) is side), n)]
    meta = run / f"gen_{g:04d}" / "collect" / "shards" / "shard_00000.meta.npz"
    with np.load(meta) as z:
        fields: dict[str, Any] = dict(z)
    fields["game_id"] = np.repeat(np.asarray(ids, dtype=np.int64), 4)
    np.savez(meta, **fields)


@pytest.fixture
def run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    return run


def _train(run: Path, g: int = 1, **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": FRAC, "seed": 3, "lr": 1e-3}
    return train_generation(run_dir=run, generation=g, init_checkpoint=run / "gen_0000" / "model.pt",
                            prev_trainer_checkpoint=None, settings=TrainSettings(**{**base, **kw}))


def _files(run: Path) -> dict[str, bytes]:
    return {str(p.relative_to(run)): p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file()}


@pytest.mark.parametrize(("g", "kw", "lower_frac_helps"), [
    (1, {}, True),
    (1, {"snapshot_updates": (1,)}, True),       # not the snapshot plan's "past the phase's 0 updates"
    (1, {"sample_with_replacement": True, "updates": 2}, True),
    (2, {}, True),
    (2, {"presentations": 2}, False),            # the older generation has rows, this one adds none
])
def test_a_collect_that_is_wholly_held_out_is_refused_before_anything_is_spent(
        run: Path, monkeypatch: pytest.MonkeyPatch, g: int, kw: dict[str, Any], lower_frac_helps: bool) -> None:
    def spent(*_a: Any, **_k: Any) -> NoReturn:
        raise AssertionError("the phase went on")

    if g == 2:
        _collect(run, 1, held=1, trained=3)
    _collect(run, g, held=4, trained=0)
    before = _files(run)
    for name in ("load_window", "build_trainer"):
        monkeypatch.setattr(learn, name, spent)
    with pytest.raises(ValueError, match=rf"generation {g}: nothing to train on\. Its collect has 4 game\(s\) with 16 "
                                         r"rows, and holdout_frac 0\.5 holds out every one") as refused:
        _train(run, g, **kw)
    assert "--games" in str(refused.value)
    assert ("lower --holdout-frac" in str(refused.value)) is lower_frac_helps
    assert _files(run) == before


def test_the_advice_not_to_lower_the_fraction_is_true(run: Path) -> None:
    """With two presentations, a lower fraction lets rows into the phase that the previous phase never presented."""
    _collect(run, 1, held=1, trained=3)
    _train(run, 1, presentations=2)
    _collect(run, 2, held=4, trained=0)
    with pytest.raises(RuntimeError, match="presentation ledger: generation 1 rows have counts"):
        _train(run, 2, presentations=2, holdout_frac=0.0)


@pytest.mark.parametrize(("held", "frac", "said"), [(0, FRAC, True), (1, FRAC, False), (0, 0.0, False)])
def test_a_collect_with_no_held_out_game_trains_and_says_so(
        run: Path, capsys: pytest.CaptureFixture[str], held: int, frac: float, said: bool) -> None:
    """A fraction of 0 asked for it: nothing to say."""
    _collect(run, 1, held=held, trained=3)
    summary = _train(run, holdout_frac=frac)
    assert (summary["updates"], summary["holdout_rows"]) == (2, 4 * held)
    err = capsys.readouterr().err
    assert ("generation 1: no game was held out. Its collect has 3 game(s) with 12 rows, and holdout_frac 0.5" in err) \
        is said
    assert ("no game was held out" in err) is said
    # what the notice says of the readings
    assert (summary["heldout_after"] == {"rows": 0}) is (held == 0)
    with np.load(run / "probe.npz") as probe:
        assert str(probe["source"]) == ("holdout" if held else "train")


def test_a_redo_that_would_hold_everything_out_leaves_the_sealed_phase(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver's own check, before it pins the setting and unseals the phase it is about to replace."""
    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    argv = _argv(run, openings, model_config)
    argv[argv.index("--holdout-frac") + 1] = "0"
    assert loop.main(argv) == 0
    before = _files(run)
    argv[argv.index("--holdout-frac") + 1] = "0.999999999"
    with pytest.raises(SystemExit, match=r"generation 1: nothing to train on\. Its collect has 4 game\(s\) with \d+ rows, "
                                         r"and holdout_frac 0\.999999999 holds out"):
        loop.main(_stage(argv, "train", "--redo", "--allow-config-change"))
    assert _files(run) == before
