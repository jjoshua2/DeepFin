"""Read the learn step's OLD inputs while the new generation is being played.

A learn step reads its window (the new generation and the one before) and every earlier phase's presentation record. All
of that but the new generation is sealed before the collect starts, and during play the driver only waits for its
collect processes. Read afterwards it costs about 20 s a generation with the GPU idle (133k-row window, generation 399).

:class:`ReadAhead` reads it on one thread during the collect. It changes when bytes are read, never which bytes are
used: each generation's shards are checked against its sealed digest as they are read, and used only if the manifest
still names that digest when the learn step starts; the ledger is used only if none of its files changed since. Anything
else, an error included, is left to the learn step, which then reads it itself exactly as it does without this class,
and raises what it would have raised. It writes nothing and draws no random number, so a kill or a resume leaves
nothing behind.

The ledger is counted from the records of all earlier phases. That is hidden while the games are played. Where they were
played before (``carry``), the learn step would wait for it, and it is taken from the record of the phase before instead
(``presentation_ledger``).

Memory: the older generations' training fields, dense, for the length of the collect (1.9 GB for 66k rows). They move
into the window as it is filled, so the learn step's own peak does not grow. With ``pack_window`` (the low-memory
setting) the rows are not read ahead, only the ledger.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl import learn, presentation_ledger
from chess_anti_engine.simple_rl.collect import LoadedShard, generation_shards, load_shard
from chess_anti_engine.simple_rl.common import (
    COLLECT_REFERENCE,
    read_manifest,
    sha256_tree,
)


class _Stopped(Exception):
    """The collect ended without a learn step to read for."""


class ReadAhead:
    """``with ReadAhead(run_dir, g, settings) as ahead: ahead.start(); collect; train_generation(..., ahead=ahead)``.

    Leaving the block stops the thread and waits for it (at most one shard or the ledger). ``sealed`` and ``carry`` are
    ``presentation_ledger.read``'s: the digest of the train manifest of the generation before, and whether nothing hides a
    count of the ledger from all records."""

    def __init__(self, run_dir: Path, generation: int, settings: learn.TrainSettings, *, sealed: str | None = None,
                 carry: bool = False) -> None:
        self.run_dir, self.generation, self.settings = Path(run_dir), int(generation), settings
        self.sealed, self.carry = sealed, carry
        self.seconds = 0.0  # what the thread read for, i.e. what the learn step did not have to wait for
        # What the learn step took (``report``): generations whose rows it used and dropped, and the ledger.
        self.rows_used: list[int] = []
        self.rows_dropped: list[int] = []
        self.ledger_used: bool | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rows: dict[int, tuple[str, dict[Path, LoadedShard]]] = {}
        self._ledger: presentation_ledger.Ledger | None = None
        self._given: presentation_ledger.Ledger | None = None  # the one whose counts the learn step has

    def __enter__(self) -> ReadAhead:
        return self

    def __exit__(self, _t: type[BaseException] | None, _e: BaseException | None, _b: TracebackType | None) -> None:
        self._stop.set()
        self._wait()
        self._rows.clear()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="simple_rl_read_ahead")
            self._thread.start()

    def _wait(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        t0 = time.perf_counter()
        for read in (self._read_rows, self._read_ledger):
            try:
                read()
            except _Stopped:
                return
            except Exception as exc:  # not lost: the learn step repeats the read and raises it there
                print(f"[simple_rl] generation {self.generation}: {read.__name__.strip('_')} ahead failed "
                      f"({type(exc).__name__}: {exc}); the learn step reads it itself", file=sys.stderr, flush=True)
        self.seconds = time.perf_counter() - t0

    def _collect(self, g: int) -> Path:
        return self.run_dir / f"gen_{g:04d}" / "collect"

    def _sealed_digest(self, g: int) -> str | None:
        """Generation ``g``'s sealed shards digest; None where the learn step has its own check (a reference)."""
        manifest = read_manifest(self._collect(g))
        if manifest is None or manifest.get(COLLECT_REFERENCE):
            return None
        return manifest.get("outputs", {}).get("shards", {}).get("sha256")

    def _read_rows(self) -> None:
        if self.settings.pack_window:
            return
        keys = learn.window_keys(self.settings)
        for g in learn.phase_generations(self.generation, self.settings):
            if g >= self.generation or (digest := self._sealed_digest(g)) is None:
                continue
            if sha256_tree(self._collect(g) / "shards") != digest:
                continue  # the learn step refuses it, with its own message
            shards: dict[Path, LoadedShard] = {}
            for shard in generation_shards(self._collect(g)):
                if self._stop.is_set():
                    raise _Stopped
                shards[shard] = load_shard(shard, keys)
            self._rows[g] = (digest, shards)

    def _read_ledger(self) -> None:
        if self._stop.is_set():
            raise _Stopped
        self._ledger = presentation_ledger.read(self.run_dir, self.generation, self.settings, sealed=self.sealed,
                                                carry=self.carry)

    def check(self, run_dir: Path, generation: int, settings: learn.TrainSettings) -> None:
        """Refuse a learn step this was not started for."""
        if (self.run_dir, self.generation, self.settings) != (Path(run_dir), int(generation), settings):
            raise ValueError(f"read ahead for generation {self.generation} of {self.run_dir}, not for this learn step")

    def take_rows(self) -> dict[int, dict[Path, LoadedShard]]:
        """The generations read whole whose manifest still names the digest they were checked against. Given once."""
        self._wait()
        rows, self._rows = self._rows, {}
        taken = {g: shards for g, (digest, shards) in rows.items() if self._sealed_digest(g) == digest}
        self.rows_used, self.rows_dropped = sorted(taken), sorted(set(rows) - set(taken))
        return taken

    def _current_ledger(self) -> presentation_ledger.Ledger | None:
        self._wait()
        if self._ledger is None or not self._ledger.current():
            self.ledger_used = False
            return None
        self.ledger_used = self.ledger_used is not False  # once read again, the report says so
        return self._ledger

    def report(self) -> str:
        """One line for the learn step's log: what it took from the reading, which proves the reading acted."""
        dropped = f" (read again: {self.rows_dropped})" if self.rows_dropped else ""
        ledger = {True: "used", False: "read again", None: "not asked for"}[self.ledger_used]
        return (f"[simple_rl] generation {self.generation}: read during the collect: rows of generations "
                f"{self.rows_used}{dropped}, ledger {ledger}; {self.seconds:.1f} s on its thread; "
                f"ledger {json.dumps(self.ledger_record(), sort_keys=True)}")

    def ledger_record(self) -> dict[str, Any] | None:
        """Which way the ledger was read that the learn step used, and why, for its manifest. None: it asked for none."""
        return None if self._given is None else self._given.said

    def presentation_counts(self) -> tuple[dict[int, np.ndarray], int]:
        ledger = self._current_ledger()
        if ledger is None:  # the same again, here: it raises what the thread could only report
            ledger = self._ledger = presentation_ledger.read(self.run_dir, self.generation, self.settings,
                                                             sealed=self.sealed, carry=self.carry)
        self._given = ledger
        return ledger.counts, ledger.sl_cursor

    def histograms(self, presented: set[int]) -> dict[int, dict[str, Any]]:
        """The histograms of the generations this phase did NOT present: their counts are what they were before it. What is
        missing here the learn step makes from the counts that it was given, so of carried counts nothing may be missing."""
        ledger = self._current_ledger()
        if ledger is None:
            if self._given is None or not self._given.carried:
                return {}
            ledger = presentation_ledger.counted(self.run_dir, self.generation, self.settings)
            self._given.said["counted_at_the_end"] = True
        if self._given is not None and self._given.carried and not presented <= {*self._given.counts, self.generation}:
            raise RuntimeError(f"presentation ledger: generation {self.generation} presented rows of {sorted(presented)}, and "
                               f"was given the counts of {sorted(self._given.counts)}")
        return {g: h for g, h in ledger.histograms.items() if g not in presented}
