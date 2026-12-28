"""The ledger that a learn step needs is the same whether it is counted from all sealed records or carried on from the last one, and where they differ nothing
goes on (chess_anti_engine/simple_rl/presentation_ledger.py). Which way the jobs of a line take is tested in tests/test_run_older_net.py."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl import presentation_ledger as pl
from chess_anti_engine.simple_rl.common import input_ref, sha256_file
from chess_anti_engine.simple_rl.learn import TrainSettings
from chess_anti_engine.simple_rl.read_ahead import ReadAhead

SETTINGS = TrainSettings(presentations=2, holdout_frac=0.25)
LAST = 5  # the last trained generation; the step to come is of the next one
ALL_HELD = 3  # a generation of which no row is trained


def _games(g: int) -> np.ndarray:
    """Eight games of three rows; of ``ALL_HELD`` only held-out ones. The held-out ones lie at other places in every generation, so that rows of one that are
    counted for another are seen."""
    ids = np.arange(1000 * g, 1000 * g + 500)
    held = learn.holdout_mask({"game_id": ids}, SETTINGS.holdout_frac)
    few = ids[held][:8] if g == ALL_HELD else np.concatenate([ids[held][:2], ids[~held][:6]])
    return np.repeat(np.roll(few, g), 3)


def _train(run: Path, g: int) -> Path:
    return run / f"gen_{g:04d}/train"


def _seal_collect(run: Path, g: int) -> None:
    shards = run / f"gen_{g:04d}/collect/shards"
    shards.mkdir(parents=True)
    for i, part in enumerate(np.array_split(_games(g), 2)):
        np.savez(shards / f"shard_{i:05d}.meta.npz", game_id=part)
    (shards.parent / "manifest.json").write_text(json.dumps({"stage": "collect", "generation": g, "outputs": {"shards": input_ref(shards)}}))


def _seal_train(run: Path, g: int, settings: TrainSettings = SETTINGS) -> None:
    """What ``learn.train_generation`` seals of a phase that presented the trained rows of ``g`` and of the generation before."""
    train = _train(run, g)
    train.mkdir()
    window = learn.phase_generations(g, settings)
    ids = np.asarray([(pg, r) for pg in window for r in np.flatnonzero(~learn.holdout_mask({"game_id": _games(pg)}, SETTINGS.holdout_frac))])
    np.savez(train / learn.PRESENTED, gen=ids[:, 0], row=ids[:, 1], sl_start=np.asarray(10 * (g - 1)), sl_end=np.asarray(10 * g))
    counts, _ = learn.presentation_counts(run, before_generation=g)
    for pg in window:
        counts.setdefault(pg, np.zeros(_games(pg).size, dtype=np.int64))
        np.add.at(counts[pg], ids[ids[:, 0] == pg, 1], 1)
    histograms = learn.presentation_histograms(run, counts, holdout_frac=SETTINGS.holdout_frac, through_generation=g, presentations=settings.presentations)
    (train / "manifest.json").write_text(json.dumps({
        "stage": "train", "generation": g, "config": {"settings": learn.recorded_settings(settings)},
        "inputs": {"init_checkpoint": {"sha256": f"net {g - 1}"}, **{f"gen_{pg:04d}": input_ref(run / f"gen_{pg:04d}/collect/manifest.json") for pg in window}},
        "outputs": {"model": {"sha256": f"net {g}"}, "presented": input_ref(train / learn.PRESENTED)},
        "summary": {"presentation_histograms": histograms, "sl_cursor": [10 * (g - 1), 10 * g]}}, sort_keys=True))


@pytest.fixture
def run(tmp_path: Path) -> Path:
    for g in range(1, LAST + 2):
        _seal_collect(tmp_path, g)
        if g <= LAST:
            _seal_train(tmp_path, g)
    return tmp_path


def _sealed(run: Path, g: int = LAST) -> str:
    return sha256_file(_train(run, g) / "manifest.json")


def _edit(run: Path, change: Callable[[dict[str, Any]], Any], g: int = LAST) -> str:
    """The record of generation ``g`` changed and sealed again: its new digest."""
    path = _train(run, g) / "manifest.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))
    return _sealed(run, g)


def _represent(run: Path, g: int, **arrays: Any) -> None:
    """Another list of presented rows in the record of generation ``g``, sealed again."""
    path = _train(run, g) / learn.PRESENTED
    with np.load(path) as z:
        np.savez(path, **{**z, **arrays})
    _edit(run, lambda m: m["outputs"].update(presented=input_ref(path)), g)


def _same(a: pl.Ledger, b: pl.Ledger, own: int) -> None:
    """The same answer: all histograms, the cursor, and row by row the counts of generation ``own``, the only ones that are used again."""
    assert json.dumps(a.histograms) == json.dumps(b.histograms)
    assert a.sl_cursor == b.sl_cursor
    assert (own in a.counts) == (own in b.counts)
    if own in a.counts:
        assert (a.counts[own].dtype, a.counts[own].tolist()) == (b.counts[own].dtype, b.counts[own].tolist())


@pytest.mark.parametrize("g", range(2, LAST + 2))
def test_the_carried_answer_is_the_counted_one(run: Path, g: int) -> None:
    """Also after a generation of which no row was trained."""
    full, one = pl.counted(run, g, SETTINGS), pl.read(run, g, SETTINGS, sealed=_sealed(run, g - 1), carry=True)
    assert one.said == {"way": "carried", "from": {"generation": g - 1, "manifest": _sealed(run, g - 1)}}
    _same(full, one, g - 1)
    assert set(one.counts) == (set() if g - 1 == ALL_HELD else {g - 1})
    assert sorted(full.histograms) == list(range(1, g))
    both = pl.read(run, g, SETTINGS, sealed=_sealed(run, g - 1))
    assert both.said == {"way": "counted", "equals": one.said["from"]}
    _same(full, both, g - 1)


def test_a_carried_answer_reads_no_older_record(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("presentation_counts", "verified_presentation_records"):
        monkeypatch.setattr(learn, name, lambda *_a, **_k: pytest.fail("it counted from all records"))
    assert pl.read(run, LAST + 1, SETTINGS, sealed=_sealed(run), carry=True).carried


def _drop(path: str) -> Callable[[dict[str, Any]], Any]:
    *folders, name = path.split("/")

    def change(m: dict[str, Any]) -> None:
        for k in folders:
            m = m[k]
        del m[name]

    return change


OTHERS: dict[str, tuple[Callable[[dict[str, Any]], Any], str]] = {
    "another generation's": (lambda m: m.update(generation=LAST - 1), "it is of train 4"),
    "another stage's": (lambda m: m.update(stage="eval"), "it is of eval 5"),
    "trained on another collect": (lambda m: m["inputs"][f"gen_{LAST:04d}"].update(sha256="0" * 64), "another collect of generation 5"),
    "trained on another older collect": (lambda m: m["inputs"][f"gen_{LAST - 1:04d}"].update(sha256="0" * 64), "another collect of generation 4"),
    "another net's": (lambda m: m["inputs"]["init_checkpoint"].update(sha256="net 9"), "did not go on from the net of generation 4"),
    "another hold-out": (lambda m: m["config"]["settings"].update(holdout_frac=0.5), "other settings: {'holdout_frac': 0.5}"),
    "another schedule": (lambda m: m["config"]["settings"].update(presentations=1), "other settings: {'presentations': 1}"),
    "no histograms": (_drop("summary/presentation_histograms"), "older format"),
    "histograms of another form": (_drop("summary/presentation_histograms/2/holdout_presented"), "older format"),
    "one histogram is missing": (_drop("summary/presentation_histograms/2"), "holds 4 histograms and not one of every generation"),
    "no summary": (_drop("summary"), "cannot be read (KeyError: 'summary')"),
    "another cursor": (lambda m: m["summary"].update(sl_cursor=[0, 1]), "two supervised cursors differ"),
    "another histogram of its own": (lambda m: m["summary"]["presentation_histograms"][str(LAST)].update(histogram={"2": 18}), "its list of presented rows differ")}


@pytest.mark.parametrize("other", OTHERS)
def test_a_record_that_is_not_this_ones_leads_to_the_count_and_says_so(run: Path, other: str, capsys: pytest.CaptureFixture[str]) -> None:
    full = pl.counted(run, LAST + 1, SETTINGS)
    change, why = OTHERS[other]
    sealed = _edit(run, change)
    got = pl.read(run, LAST + 1, SETTINGS, sealed=sealed, carry=True)
    assert (got.said["way"], got.carried) == ("counted", False)
    assert why in got.said["not_carried"]
    assert why in capsys.readouterr().err
    _same(full, got, LAST)
    got = pl.read(run, LAST + 1, SETTINGS, sealed=sealed)  # and where it is counted anyway, there is nothing to compare with
    assert why in got.said["not_compared"]
    assert "equals" not in got.said
    _same(full, got, LAST)


def test_a_record_that_is_changed_missing_or_vouched_for_by_nobody_leads_to_the_count(run: Path) -> None:
    sealed, full = _sealed(run), pl.counted(run, LAST + 1, SETTINGS)
    got = pl.read(run, LAST + 1, SETTINGS, carry=True)
    assert got.said == {"way": "counted", "not_carried": "nobody vouches for the record of generation 5"}
    _same(full, got, LAST)
    _edit(run, lambda m: m.update(note="written later"))
    got = pl.read(run, LAST + 1, SETTINGS, sealed=sealed, carry=True)
    assert "it is not the manifest that was sealed" in got.said["not_carried"]
    _same(full, got, LAST)
    (_train(run, LAST) / "manifest.json").unlink()  # an unsealed phase counts for nothing, as before
    got = pl.read(run, LAST + 1, SETTINGS, sealed=sealed, carry=True)
    assert "there is none" in got.said["not_carried"]
    assert got.sl_cursor == 10 * (LAST - 1)
    assert got.histograms[LAST]["histogram"] == {"0": 18}


def test_what_has_no_carried_answer_is_counted(run: Path) -> None:
    assert "no phase came before" in pl.read(run, 1, SETTINGS, sealed="x", carry=True).said["not_carried"]
    drawn = TrainSettings(presentations=1, holdout_frac=0.25, sample_with_replacement=True)
    assert "drawn with replacement" in pl.read(run, LAST + 1, drawn, sealed=_sealed(run), carry=True).said["not_carried"]


def test_where_the_learn_step_needs_the_counts_of_two_generations_they_are_counted(tmp_path: Path) -> None:
    """With three presentations it adds to those of the last two, and a record gives only its own. ``TrainSettings.validate`` refuses three today."""
    three = replace(SETTINGS, presentations=3)
    for g in range(1, LAST + 2):
        _seal_collect(tmp_path, g)
        if g <= LAST:
            _seal_train(tmp_path, g, three)
    got = pl.read(tmp_path, LAST + 1, three, sealed=_sealed(tmp_path), carry=True)
    assert got.said["way"] == "counted"
    assert "with 3 presentations" in got.said["not_carried"]
    assert [int(got.counts[g].max()) for g in (LAST - 1, LAST)] == [2, 1]
    got = pl.read(tmp_path, LAST + 1, three, sealed=_sealed(tmp_path))
    assert "with 3 presentations" in got.said["not_compared"]


def test_presented_rows_that_are_not_the_sealed_ones_are_refused_as_before(run: Path) -> None:
    """Also a list that says the same in another order, which only its digest shows."""
    path = _train(run, LAST) / learn.PRESENTED
    with np.load(path) as z:
        np.savez(path, **{**z, "gen": z["gen"][::-1], "row": z["row"][::-1]})
    for carry in (True, False):
        with pytest.raises(ValueError, match=r"gen_0005.*does not match the sealed training phase"):
            pl.read(run, LAST + 1, SETTINGS, sealed=_sealed(run), carry=carry)


# ── Where the two differ ───────────────────────────────────────────────────


def _rows_of(run: Path, g: int, presented: int) -> dict[str, np.ndarray]:
    """The record of ``g`` with three rows more: of generation ``presented``."""
    with np.load(_train(run, g) / learn.PRESENTED) as z:
        return {"gen": np.append(z["gen"], [presented] * 3), "row": np.append(z["row"], np.flatnonzero(~learn.holdout_mask({"game_id": _games(presented)}, 0.25))[:3])}


DIFFER: dict[str, tuple[Callable[[Path], Any], str]] = {
    "a wrong histogram was carried": (lambda r: _edit(r, lambda m: m["summary"]["presentation_histograms"]["2"].update(histogram={"1": 18})), "the histogram of generation 2"),
    "an older record has another cursor": (lambda r: _represent(r, 2, sl_end=np.asarray(999)), r"the supervised cursor \(999, carried 50\)"),
    "an older record has presented the newest rows": (lambda r: _represent(r, 2, **_rows_of(r, 2, LAST)), "the histogram of generation 5, the counts of the rows of generation 5"),
    "an older record has presented others": (lambda r: _represent(r, 4, **_rows_of(r, 4, 1)), "the histogram of generation 1")}


@pytest.mark.parametrize("fault", DIFFER)
def test_a_difference_stops_the_learn_step(run: Path, fault: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Nothing but the comparison sees these: each record matches its seal, and the last one agrees with itself. So the carried way takes its answer."""
    change, why = DIFFER[fault]
    change(run)
    assert pl.read(run, LAST + 1, SETTINGS, sealed=_sealed(run), carry=True).carried
    with pytest.raises(RuntimeError, match=f"before generation 6 the record of generation 5 says otherwise .*{why}"):
        pl.read(run, LAST + 1, SETTINGS, sealed=_sealed(run))
    with ReadAhead(run, LAST + 1, SETTINGS, sealed=_sealed(run)) as ahead:
        ahead._read_rows = lambda: None  # these collects have no rows
        ahead.start()
        ahead._wait()
        assert "read_ledger ahead failed (RuntimeError: presentation ledger" in capsys.readouterr().err
        with pytest.raises(RuntimeError, match=why):
            ahead.presentation_counts()


# ── In the learn step's hands ──────────────────────────────────────────────


def _ahead(run: Path, carry: bool) -> ReadAhead:
    ahead = ReadAhead(run, LAST + 1, SETTINGS, sealed=_sealed(run), carry=carry)
    ahead._read_rows = lambda: None
    ahead.start()
    ahead._wait()
    return ahead


def _sealed_by(run: Path, ahead: ReadAhead | None, between: Callable[[], Any] = lambda: None) -> tuple[str, int]:
    """What ``learn.train_generation`` makes of it: the histograms after a phase that presents the last two generations, and the cursor."""
    counts, cursor = learn.presentation_counts(run, before_generation=LAST + 1) if ahead is None else ahead.presentation_counts()
    counts = {g: c.copy() for g, c in counts.items()}
    between()
    for g in (LAST, LAST + 1):
        counts.setdefault(g, np.zeros(_games(g).size, dtype=np.int64))[~learn.holdout_mask({"game_id": _games(g)}, 0.25)] += 1
    return json.dumps(learn.presentation_histograms(run, counts, holdout_frac=0.25, through_generation=LAST + 1, presentations=2,
                                                    known=None if ahead is None else ahead.histograms({LAST, LAST + 1}))), cursor


def test_the_learn_step_seals_the_same_either_way(run: Path) -> None:
    want = _sealed_by(run, None)
    for carry, way in ((True, "carried"), (False, "counted")):
        ahead = _ahead(run, carry)
        assert _sealed_by(run, ahead) == want
        assert (ahead.ledger_record() or {})["way"] == way
        assert f'"way": "{way}"' in ahead.report()
        assert "ledger used;" in ahead.report()


def test_a_file_that_changes_during_the_learn_step_costs_a_carried_ledger_the_count(run: Path) -> None:
    """The step was given the counts of one generation, so it cannot make the other histograms from them. What it was given before is not used again either: here
    that has a wrong histogram, and the count does not."""
    _edit(run, lambda m: m["summary"]["presentation_histograms"]["2"].update(histogram={"1": 18}))
    want, ahead = _sealed_by(run, None), _ahead(run, True)
    sidecar = sorted((run / f"gen_{LAST:04d}/collect/shards").glob("shard_*.meta.npz"))[0]
    assert _sealed_by(run, ahead, lambda: os.utime(sidecar, ns=(1, 1))) == want
    record = ahead.ledger_record() or {}
    assert (record["way"], record["counted_at_the_end"]) == ("carried", True)
    assert "ledger read again;" in ahead.report()


def test_a_file_that_changes_before_the_learn_step_asks_is_read_again(run: Path) -> None:
    want, ahead = _sealed_by(run, None), _ahead(run, True)
    os.utime(_train(run, LAST) / "manifest.json", ns=(1, 1))
    assert _sealed_by(run, ahead) == want
    assert (ahead.ledger_record() or {})["way"] == "carried"
    assert "ledger read again;" in ahead.report()


@pytest.mark.parametrize("file", [
    f"gen_{LAST:04d}/train/manifest.json", f"gen_{LAST:04d}/train/{learn.PRESENTED}", f"gen_{LAST - 1:04d}/train/manifest.json", f"gen_{LAST:04d}/collect/manifest.json",
    f"gen_{LAST - 1:04d}/collect/manifest.json", f"gen_{LAST:04d}/collect/shards/shard_00000.meta.npz", f"gen_{LAST:04d}/collect/shards/shard_00001.meta.npz"])
def test_a_carried_ledger_is_no_longer_current_once_a_file_that_it_was_read_from_changes(run: Path, file: str) -> None:
    one = pl.read(run, LAST + 1, SETTINGS, sealed=_sealed(run), carry=True)
    assert (one.carried, one.current()) == (True, True)
    os.utime(run / file, ns=(1, 1))
    assert not one.current()


@pytest.mark.parametrize("file", ["manifest.json", learn.PRESENTED])
def test_a_file_that_changes_right_after_it_was_read_makes_the_carried_ledger_old(run: Path, file: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """So the files' state is taken before the first is read. Taken later it would be the new file's, with the answer of the old one."""
    path, sealed, whole = _train(run, LAST) / file, _sealed(run), Path.read_bytes

    def read_bytes(p: Path) -> bytes:
        data = whole(p)
        if p == path:
            os.utime(path, ns=(1, 1))
        return data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    one = pl.read(run, LAST + 1, SETTINGS, sealed=sealed, carry=True)
    assert (one.carried, one.current()) == (True, False)


def test_a_file_that_changes_right_after_the_count_makes_the_counted_ledger_old(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    count = learn.presentation_counts

    def counts(*a: Any, **k: Any) -> Any:
        out = count(*a, **k)
        os.utime(_train(run, 1) / learn.PRESENTED, ns=(1, 1))
        return out

    monkeypatch.setattr(learn, "presentation_counts", counts)
    assert not pl.counted(run, LAST + 1, SETTINGS).current()


def test_carried_counts_are_not_used_for_a_generation_that_they_do_not_hold(run: Path) -> None:
    ahead = _ahead(run, True)
    ahead.presentation_counts()
    with pytest.raises(RuntimeError, match=r"presented rows of \[2, 6\], and was given the counts of \[5\]"):
        ahead.histograms({2, LAST + 1})
