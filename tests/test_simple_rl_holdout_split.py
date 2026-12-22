"""A collect that lies wholly on one side of the hold-out. A phase without any row to train on is refused before it loads
or writes anything (it used to crash in the first update); one that still has older rows, or has no held-out game, trains
and says what is missing."""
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
REPLACEMENT: dict[str, Any] = {"sample_with_replacement": True, "updates": 2}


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


# ``games`` below: (held out, trained) game counts of generation 1, 2, ...
@pytest.mark.parametrize(("games", "kw", "others"), [
    ([(4, 0)], {}, ""),
    ([(4, 0)], {"snapshot_updates": (1,)}, ""),  # not the snapshot plan's "past the phase's 0 updates"
    ([(4, 0)], REPLACEMENT, ""),
    ([(1, 3), (4, 0)], {}, ""),                  # generation 1 has rows, but this phase does not present them
    ([(1, 0), (4, 0)], {"presentations": 2}, r", and generation\(s\) 1 in this phase add no row"),
    ([(1, 0), (4, 0)], {**REPLACEMENT, "window": 2}, r", and generation\(s\) 1 in this phase add no row"),
])
def test_a_phase_with_every_game_held_out_is_refused_before_anything_is_spent(
        run: Path, monkeypatch: pytest.MonkeyPatch, games: list[tuple[int, int]], kw: dict[str, Any],
        others: str) -> None:
    def spent(*_a: Any, **_k: Any) -> NoReturn:
        raise AssertionError("the phase went on")

    for g, (held, trained) in enumerate(games, start=1):
        _collect(run, g, held=held, trained=trained)
    before = _files(run)
    for name in ("load_window", "build_trainer"):
        monkeypatch.setattr(learn, name, spent)
    with pytest.raises(ValueError, match=rf"generation {len(games)}: nothing to train on\. Its collect has 4 game\(s\) "
                                         rf"with 16 rows, and holdout_frac 0\.5 holds out every one of them{others}\. A "
                                         r"game's side .*more games \(--games\)"):
        _train(run, len(games), **kw)
    assert _files(run) == before


@pytest.mark.parametrize("kw", [{"presentations": 2}, {**REPLACEMENT, "window": 2}])
def test_a_wholly_held_out_collect_beside_older_rows_trains_on_those_and_says_so(
        run: Path, capsys: pytest.CaptureFixture[str], kw: dict[str, Any]) -> None:
    _collect(run, 1, held=1, trained=3)
    _train(run, 1, **kw)
    assert "none of its own rows" not in capsys.readouterr().err
    _collect(run, 2, held=4, trained=0)
    summary = _train(run, 2, **kw)
    assert (summary["updates"], summary["window_rows"], summary["holdout_rows"]) == (2, 12, 16)
    assert ("generation 2: none of its own rows is trained. Its collect has 4 game(s) with 16 rows, and holdout_frac 0.5 "
            "holds out every one of them, so the phase trains only on the older rows that are due, of generation(s) 1.") \
        in capsys.readouterr().err


@pytest.mark.parametrize(("games", "kw", "fails"), [
    ([(4, 0)], {}, None),
    ([(1, 3), (4, 0)], {**REPLACEMENT, "window": 1}, None),
    ([(1, 3), (4, 0)], {}, "generation 1 ended its lifetime with"),  # only after the last update
    ([(1, 3), (4, 0), (4, 0)], {"presentations": 2}, "generation 2 rows have counts"),
])
def test_lowering_the_fraction_is_advised_only_where_it_works(run: Path, games: list[tuple[int, int]],
                                                              kw: dict[str, Any], fails: str | None) -> None:
    """Follow the advice: the exact-once ledger refuses a new split once a generation with held-out games is trained."""
    last = len(games)
    for g, (held, trained) in enumerate(games, start=1):
        _collect(run, g, held=held, trained=trained)
        if g < last:
            _train(run, g, **kw)
    with pytest.raises(ValueError, match="nothing to train on") as refused:
        _train(run, last, **kw)
    assert ("lower --holdout-frac" in str(refused.value)) is (fails is None)
    if fails is None:
        assert _train(run, last, **kw, holdout_frac=0.0)["updates"] == 2
    else:
        with pytest.raises(RuntimeError, match=f"presentation ledger: {fails}"):
            _train(run, last, **kw, holdout_frac=0.0)


def test_an_unsealed_or_empty_collect_is_left_to_the_code_that_reads_it(run: Path) -> None:
    settings = TrainSettings(holdout_frac=FRAC, presentations=2)
    _collect(run, 1, held=1, trained=0)
    _collect(run, 2, held=4, trained=0)
    with pytest.raises(ValueError, match="nothing to train on"):
        learn.check_holdout_split(run, 2, settings)
    (run / "gen_0001" / "collect" / "manifest.json").unlink()
    assert learn.check_holdout_split(run, 2, settings) is None
    (run / "gen_0003" / "collect" / "shards").mkdir(parents=True)
    (run / "gen_0003" / "collect" / "manifest.json").write_text("{}")
    assert learn.check_holdout_split(run, 3, settings) is None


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


@pytest.mark.parametrize("command", ["redo", "run"])
def test_the_driver_refuses_before_it_pins_the_fraction_or_unseals_a_phase(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """``train --redo`` of a sealed phase, and a plain ``run`` that finds the collect sealed and the phase to train."""
    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    argv = _argv(run, openings, model_config)
    argv[argv.index("--holdout-frac") + 1] = "0"
    if command == "run":
        def killed(*_a: Any, **_k: Any) -> NoReturn:
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(loop, "do_train", killed)
            with pytest.raises(KeyboardInterrupt):
                loop.main(argv)
        assert not (run / "gen_0001" / "train").exists()
    else:
        assert loop.main(argv) == 0
    before = _files(run)
    argv[argv.index("--holdout-frac") + 1] = "0.999999999"
    again = _stage(argv, "train", "--redo") if command == "redo" else argv
    with pytest.raises(SystemExit, match=r"generation 1: nothing to train on\. Its collect has 4 game\(s\) with \d+ rows, "
                                         r"and holdout_frac 0\.999999999 holds out"):
        loop.main([*again, "--allow-config-change"])
    assert _files(run) == before
