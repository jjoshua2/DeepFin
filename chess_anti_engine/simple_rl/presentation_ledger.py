"""How often every row was presented before a learn step, and how far the supervised rows were used.

There are two ways to the same answer:

- :func:`counted` counts it from the record of every sealed phase, and checks the digest of each on the way. It takes longer with every generation
  (22 s of one thread at generation 1390 of the long line).
- :func:`carried` takes it from the record of the phase before alone. That phase sealed the histogram of every generation up to its own
  (``presentation_histograms`` in its manifest), and only its own generation's rows are presented again, so only their counts are needed row by row.

:func:`read` chooses. Where something hides the count, it counts, and refuses to go on if the carried answer is another one. Where a learn step would wait
for it, it carries, and counts if that record does not allow it: missing, changed since it was sealed, of another run or schedule, or of an older format.
``Ledger.said`` says which way was taken and why; it goes into the train manifest (``ledger_read``) and the log.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.common import MANIFEST, read_manifest, resolve_collect_dir, sha256_file, stat_stamp

FIELDS = ("trainable_rows", "holdout_rows", "holdout_presented", "histogram")
SCHEDULE = ("holdout_frac", "presentations", "sample_with_replacement")  # the settings that the histograms depend on


class NotCarried(Exception):
    """Why the record of the phase before does not give the answer. The count from all records then does."""


@dataclass(frozen=True)
class Ledger:
    """What :func:`read` found before ``generation``."""

    counts: dict[int, np.ndarray]  # how often each row was presented. Carried: of the generation before alone
    sl_cursor: int
    histograms: dict[int, dict[str, Any]]  # of every earlier generation
    said: dict[str, Any]
    look: Callable[[], list[Any]] = field(repr=False)  # the state of the files that it is read from, now
    seen: list[Any] = field(repr=False)  # and before they were read

    def current(self) -> bool:
        """None of those files has changed since."""
        return self.seen == self.look()

    @property
    def carried(self) -> bool:
        return self.said["way"] == "carried"


def _stamps(files: list[Path]) -> list[Any]:
    """Size, time and inode of each."""
    return [(str(p), stat_stamp(p.stat()) if p.is_file() else None) for p in files]


def _train(run_dir: Path, g: int) -> Path:
    return run_dir / f"gen_{g:04d}" / "train"


def _collect(run_dir: Path, g: int) -> Path:
    return run_dir / f"gen_{g:04d}" / "collect"


def _sidecars(run_dir: Path, g: int) -> list[Path]:
    return sorted((resolve_collect_dir(_collect(run_dir, g)) / "shards").glob("shard_*.meta.npz"))


def _files_of_all(run_dir: Path, generation: int) -> list[Any]:
    return _stamps([p for g in range(1, generation) for p in (_train(run_dir, g) / MANIFEST, _train(run_dir, g) / learn.PRESENTED, *_sidecars(run_dir, g))])


def _files_of_one(run_dir: Path, before: int, window: list[int]) -> list[Any]:
    older = [_train(run_dir, before - 1) / MANIFEST] if before > 1 else []
    return _stamps([_train(run_dir, before) / MANIFEST, _train(run_dir, before) / learn.PRESENTED, *older, *(_collect(run_dir, g) / MANIFEST for g in window),
                    *_sidecars(run_dir, before)])


def counted(run_dir: Path, generation: int, settings: learn.TrainSettings) -> Ledger:
    """From all records."""
    look = functools.partial(_files_of_all, run_dir, generation)
    seen = look()
    counts, cursor = learn.presentation_counts(run_dir, before_generation=generation)
    histograms = {g: learn.presentation_histogram(run_dir, g, counts, holdout_frac=settings.holdout_frac) for g in range(1, generation)}
    return Ledger(counts, cursor, histograms, {"way": "counted"}, look, seen)


def carried(run_dir: Path, generation: int, settings: learn.TrainSettings, sealed: str | None) -> Ledger:
    """From the record of the phase before. ``sealed``: the digest of its manifest as somebody else holds it (its receipt, or the claim that copied it).
    Raises NotCarried where that record does not give the answer, whatever is wrong with it."""
    before = generation - 1
    if before < 1:
        raise NotCarried("no phase came before")
    if settings.sample_with_replacement:
        raise NotCarried("rows are drawn with replacement, and no presentation is counted")
    if settings.presentations > 2:  # TrainSettings.validate allows no more than two today
        raise NotCarried(f"with {settings.presentations} presentations the learn step goes on from the counts of more than one earlier generation, and the record "
                         f"of generation {before} gives its own alone")
    if sealed is None:
        raise NotCarried(f"nobody vouches for the record of generation {before}")
    try:
        return _carried(run_dir, before, settings, sealed)
    except NotCarried:
        raise
    except Exception as exc:  # the count from all records reads the same files again, and raises what is a fault for it too
        raise NotCarried(f"the record of generation {before} cannot be read ({type(exc).__name__}: {exc})") from exc


def _carried(run_dir: Path, before: int, settings: learn.TrainSettings, sealed: str) -> Ledger:
    def must(holds: bool, why: str) -> None:
        if not holds:
            raise NotCarried(f"the record of generation {before}: {why}")

    train, window = _train(run_dir, before), learn.phase_generations(before, settings)
    look = functools.partial(_files_of_one, run_dir, before, window)
    seen = look()
    must((train / MANIFEST).is_file(), "there is none")
    data = (train / MANIFEST).read_bytes()
    must(hashlib.sha256(data).hexdigest() == sealed, "it is not the manifest that was sealed")
    manifest = json.loads(data)
    must((manifest["stage"], manifest["generation"]) == ("train", before), f"it is of {manifest['stage']} {manifest['generation']}")
    # Of this run: it was trained on the collects that lie here, from the net of the generation before it.
    for g in window:
        must(manifest["inputs"][f"gen_{g:04d}"]["sha256"] == sha256_file(_collect(run_dir, g) / MANIFEST), f"it was trained on another collect of generation {g}")
    if before > 1:
        parent = read_manifest(_train(run_dir, before - 1))
        must(parent is not None and manifest["inputs"]["init_checkpoint"]["sha256"] == parent["outputs"]["model"]["sha256"],
             f"it did not go on from the net of generation {before - 1} that lies here")
    was = manifest["config"]["settings"]
    other = {k: was.get(k) for k in SCHEDULE if was.get(k) != getattr(settings, k)}
    must(not other, f"it had other settings: {other}")

    summary = manifest["summary"]
    held = summary.get("presentation_histograms")
    must(isinstance(held, dict) and all(isinstance(h, dict) and set(h) == {*FIELDS, "lifetime_complete"} for h in held.values()), "it is of an older format")
    must(set(held) == {str(g) for g in range(1, before + 1)}, f"it holds {len(held)} histograms and not one of every generation")
    histograms = {g: {k: held[str(g)][k] for k in FIELDS} for g in range(1, before + 1)}

    data = (train / learn.PRESENTED).read_bytes()
    must(hashlib.sha256(data).hexdigest() == manifest["outputs"]["presented"]["sha256"], "its list of presented rows is not the one that was sealed")
    with np.load(io.BytesIO(data)) as z:
        gen, row, cursor = z["gen"], z["row"], int(z["sl_end"])
    must(summary["sl_cursor"][1] == cursor, "its two supervised cursors differ")
    counts = {}
    if (gen == before).any():  # its own rows were presented by no phase but it
        counts[before] = np.zeros(len(learn._generation_meta(run_dir, before)["game_id"]), dtype=np.int64)
        np.add.at(counts[before], row[gen == before], 1)
    must(histograms[before] == learn.presentation_histogram(run_dir, before, counts, holdout_frac=settings.holdout_frac),
         "its histogram of its own generation and its list of presented rows differ")
    return Ledger(counts, cursor, histograms, {"way": "carried", "from": {"generation": before, "manifest": sealed}}, look, seen)


def _differences(all_records: Ledger, one: Ledger, before: int) -> list[str]:
    """What the two ways say differently."""
    out = [f"the histogram of generation {g}" for g in sorted({*all_records.histograms, *one.histograms}) if all_records.histograms.get(g) != one.histograms.get(g)]
    if all_records.sl_cursor != one.sl_cursor:
        out.append(f"the supervised cursor ({all_records.sl_cursor}, carried {one.sl_cursor})")
    if not np.array_equal(all_records.counts.get(before, np.zeros(0)), one.counts.get(before, np.zeros(0))):
        out.append(f"the counts of the rows of generation {before}")
    return out


def read(run_dir: Path, generation: int, settings: learn.TrainSettings, *, sealed: str | None = None, carry: bool = False) -> Ledger:
    """The ledger before ``generation``. ``carry``: a learn step would wait for the count, so take the carried answer if that record gives it. Else it is
    counted and compared with the carried one, and a difference is an error: one of the sealed records is wrong, or this code is."""
    before = generation - 1
    if carry:
        try:
            return carried(run_dir, generation, settings, sealed)
        except NotCarried as exc:
            why = str(exc)
            print(f"[simple_rl] generation {generation}: the presentation ledger is counted from all records and not carried: {why}", file=sys.stderr, flush=True)
        full = counted(run_dir, generation, settings)
        full.said.update(not_carried=why)
        return full
    full = counted(run_dir, generation, settings)
    try:
        one = carried(run_dir, generation, settings, sealed)
    except NotCarried as exc:
        full.said.update(not_compared=str(exc))
        return full
    if other := _differences(full, one, before):
        raise RuntimeError(f"presentation ledger: before generation {generation} the record of generation {before} says otherwise than the count from all "
                           f"records, about {len(other)} thing(s): {', '.join(other[:5])}. No step may carry it on; look into these records first")
    full.said.update(equals=one.said["from"])
    return full
