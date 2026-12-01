"""Plan-ordered compressed sibling store: the sibling term's pairs for ONE exact-once phase, in the order the
trainer reads them.

**Why it exists.** The raw pair sidecar (``sibling.materialise``) stores every pair of every row as float16 ``.npy``,
about 42 KB a pair, so a 2.49M-row generation needs about 206 GB. The term reads much less: the pairs of the first
``sibling_rows`` pair-carrying rows of each batch, each once, in the exact-once plan's order. The builder computes
that plan with the same ``learn.plan_batches`` call and seed as ``train_generation``. It keeps exactly the pairs the
term will read and writes their children in that order: one Blosc blob (zstd, bitshuffle, the collect shards' codec)
per update, then one blob for the fixed hold-out probe. The reader maps update i to blob i, so it reads sequentially
and decompresses once per update. A resume needs nothing extra, because the term's own row ranges index the store.

**Same children, same order.** The pair choice and the game rebuild are the materialiser's own (``_plan_shard``:
every game is rebuilt and every root hash checked, with the same ``choose_pairs`` RNG). Each child is encoded by the
same ``encode`` on a board replayed from the same move list as ``_write_shard``. The builder is
``sibling_store_build.build_plan_store``; this module is the reader, which the trainer imports. The pair table is indexed as
``load_sidecars`` indexes it (row key, stable order). Each update's pairs are the ones ``SiblingTerm._batch_pairs``
selects. Tests pin the store byte-equal to the raw sidecar step by step through the real trainer.

**Refusals (the accepted-then-ignored defect class).** A store is built for ONE plan. The trainer refuses it unless
all of these hold:
- the digest of its OWN realised plan (``plan_digest`` of ``sampler.batches`` over its row ids) equals the store's;
- the collect, the hold-out split, ``sibling_rows`` and the unit match;
- the store is complete and every file's sha256 matches.

Then the trainer re-derives every update's pair range from its own batches and refuses any difference. At run time,
a call whose pairs span two updates is refused.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl.common import resolve_collect_dir, sha256_file
from chess_anti_engine.simple_rl.sibling import SIDECAR_MANIFEST

PLAN_STORE_KIND = "simple_rl_sibling_plan_store"
PLAN_STORE_VERSION = 1
BLOBS = "children.blosc"
# Per-pair arrays, one .npy each (np.save is byte-deterministic; an .npz carries zip timestamps).
PAIR_ARRAYS = ("chunk_start", "blob_offsets", "row_key", "train_row", "game_id", "ply_index", "action_a", "action_b",
               "dq", "min_visits", "holdout")
CODEC = {"id": "blosc", "cname": "zstd", "clevel": 2, "shuffle": "bitshuffle"}   # the collect shards' codec
PLANES = (175, 8, 8)
_PLAN_DIGEST_TAG = b"simple_rl exact-once plan v1"


def _codec() -> Any:
    from numcodecs import Blosc

    return Blosc(cname=CODEC["cname"], clevel=int(CODEC["clevel"]), shuffle=Blosc.BITSHUFFLE)


def plan_digest(row_ids: np.ndarray, batches: list[tuple[np.ndarray, np.ndarray]]) -> str:
    """sha256 of an exact-once plan. For each batch, in order: its row count and SL count, its own rows'
    ``(generation, row)`` keys in served order, and its SL row indices."""
    h = hashlib.sha256(_PLAN_DIGEST_TAG)
    ids = np.asarray(row_ids, np.int64)
    for own, sl in batches:
        own = np.asarray(own, np.int64)
        sl = np.asarray(sl, np.int64)
        h.update(np.asarray([own.size, sl.size], "<i8").tobytes())
        h.update(np.ascontiguousarray(ids[own], dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(sl, dtype="<i8").tobytes())
    return h.hexdigest()


def step_pairs(own: np.ndarray, row_start: np.ndarray, row_count: np.ndarray, rows: int) -> np.ndarray:
    """The pair ids one step presents. This is ``SiblingTerm._batch_pairs``' selection: all pairs of the first
    ``rows`` rows of ``own`` that carry any, in batch order."""
    own = np.asarray(own, np.int64)
    have = own[row_count[own] > 0][: int(rows)]
    if not have.size:
        return np.zeros(0, np.int64)
    return np.concatenate([np.arange(row_start[r], row_start[r] + row_count[r]) for r in have]).astype(np.int64)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


@dataclass
class PlanStorePairs:
    """``SidecarPairs``' interface over a plan store. Pair ids run in plan order: update i's pairs are
    ``chunk_start[i]:chunk_start[i + 1]``, and the probe's pairs come last. ``row_count`` is non-zero only on the rows
    whose pairs the term presents, so the term's own selection returns exactly update i's range (checked at load)."""
    blobs: Path
    chunk_start: np.ndarray
    blob_offsets: np.ndarray
    dq: np.ndarray
    min_visits: np.ndarray
    holdout: np.ndarray
    gen: np.ndarray
    row_start: np.ndarray
    row_count: np.ndarray
    probe: np.ndarray
    record: dict[str, Any]
    train_rows_with_pairs: int   # window rows carrying any pair (the raw path's ``row_count > 0`` count)
    _cached: int = -1
    _x: np.ndarray | None = None

    def _chunk(self, c: int) -> np.ndarray:
        if c != self._cached or self._x is None:
            a, b = int(self.blob_offsets[c]), int(self.blob_offsets[c + 1])
            with self.blobs.open("rb") as fh:
                fh.seek(a)
                buf = fh.read(b - a)
            n = int(self.chunk_start[c + 1] - self.chunk_start[c])
            x = np.empty((2 * n, *PLANES), dtype=np.float16)
            _codec().decode(buf, out=x)
            self._x, self._cached = x, c
        return self._x

    def child_inputs(self, pair_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(pair_ids, np.int64)
        if not ids.size:
            empty = np.zeros((0, *PLANES), np.float16)
            return empty, empty.copy()
        c = np.searchsorted(self.chunk_start, ids, side="right") - 1
        if bool((c != c[0]).any()):
            raise RuntimeError(f"plan store: one call's pairs span store updates {sorted(set(c.tolist()))[:4]}; the "
                               "term is not reading the plan the store was built for")
        x = self._chunk(int(c[0]))
        n = int(self.chunk_start[c[0] + 1] - self.chunk_start[c[0]])
        local = ids - self.chunk_start[c[0]]
        return x[local], x[n + local]


def is_plan_store(sidecar_root: Path, generation: int) -> bool:
    mpath = Path(sidecar_root) / f"gen_{int(generation):04d}" / SIDECAR_MANIFEST
    return mpath.is_file() and json.loads(mpath.read_text()).get("kind") == PLAN_STORE_KIND


def load_plan_store(sidecar_root: Path, *, run_dir: Path, gens: list[int], generation: int, row_ids: np.ndarray,
                    batches: list[tuple[np.ndarray, np.ndarray]], holdout_frac: float, rows: int,
                    unit: str) -> PlanStorePairs:
    """Open ``sidecar_root/gen_<generation>/`` as a plan store for the phase the caller REALISED (its ``row_ids``
    and ``batches``). Refuses anything but the plan, collect, split, unit and ``rows`` it was built for."""
    sdir = Path(sidecar_root) / f"gen_{int(generation):04d}"
    mpath = sdir / SIDECAR_MANIFEST
    man = json.loads(mpath.read_text())
    if man.get("kind") != PLAN_STORE_KIND or man.get("version") != PLAN_STORE_VERSION:
        raise ValueError(f"{mpath}: not a version-{PLAN_STORE_VERSION} {PLAN_STORE_KIND}")
    plan = man["plan"]
    if unit != plan["unit"]:
        raise ValueError(f"{mpath}: a plan store of unit {plan['unit']!r}; the phase trains --sibling-unit {unit!r}")
    if [int(x) for x in gens] != [int(generation)] or int(man["generation"]) != int(generation):
        raise ValueError(f"{mpath}: a plan store serves one generation's phase (built for {man['generation']}); "
                         f"this phase trains generations {list(gens)}")
    collect = resolve_collect_dir(Path(run_dir) / f"gen_{int(generation):04d}" / "collect")
    if man["collect_manifest_sha256"] != sha256_file(collect / "manifest.json"):
        raise ValueError(f"{mpath}: built from another collect than generation {generation}'s ({collect})")
    if not man.get("complete"):
        raise ValueError(f"{mpath}: partial store ({plan['updates_written']} of {plan['updates']} updates); "
                         "training needs all")
    if float(man["config"]["holdout_frac"]) != float(holdout_frac):
        raise ValueError(f"{mpath}: hold-out split {man['config']['holdout_frac']} != the learner's {holdout_frac}")
    if int(plan["sibling_rows"]) != int(rows):
        raise ValueError(f"{mpath}: built for --sibling-rows {plan['sibling_rows']}; the phase runs {rows}")
    stamp = man.get("history_rep_fix") or {}
    if len({stamp.get("collect_declared"), stamp.get("shards_declared"), stamp.get("process_realised")}) != 1:
        raise ValueError(f"{mpath}: history_rep_fix stamp disagrees ({stamp})")
    for name, want in man["files"].items():
        if sha256_file(sdir / name) != want:
            raise ValueError(f"{sdir / name}: sha256 differs from the store manifest")
    realised = plan_digest(row_ids, batches)
    if realised != plan["digest"]:
        raise ValueError(f"{mpath}: built for plan {plan['digest'][:12]} (run seed {plan['run_seed']}, batch "
                         f"{plan['batch_size']}, {plan['window_rows']} rows, {plan['updates']} updates); this phase "
                         f"realised plan {realised[:12]} ({row_ids.shape[0]} rows, {len(batches)} updates)")
    if set(man["files"]) != {BLOBS, *(f"{n}.npy" for n in PAIR_ARRAYS)}:
        raise ValueError(f"{mpath}: lists files {sorted(man['files'])}, not this version's")
    arr = {name: np.load(sdir / f"{name}.npy") for name in PAIR_ARRAYS}
    cs = arr["chunk_start"].astype(np.int64)
    n_up = len(batches)
    if cs.size != n_up + 2:
        raise ValueError(f"{mpath}: {cs.size - 2} update blobs for a plan of {n_up} updates")
    n_train = int(cs[n_up])
    train_row = arr["train_row"].astype(np.int64)
    ids = np.asarray(row_ids, np.int64)
    keys = (ids[train_row[:n_train], 0] << 32) | ids[train_row[:n_train], 1]
    if not np.array_equal(keys, arr["row_key"][:n_train].astype(np.int64)):
        raise ValueError(f"{mpath}: a stored pair's row key differs from the learner's row at its position")
    row_start = np.zeros(ids.shape[0], np.int64)
    row_count = np.zeros(ids.shape[0], np.int64)
    if n_train:
        first = np.flatnonzero(np.r_[True, train_row[1:n_train] != train_row[: n_train - 1]])
        runs = train_row[first]
        if np.unique(runs).size != runs.size:
            raise ValueError(f"{mpath}: a row's pairs are not contiguous in the store")
        row_start[runs] = first
        row_count[runs] = np.diff(np.r_[first, n_train])
    for i, (own, _sl) in enumerate(batches):   # the term's own selection must return exactly update i's range
        if not np.array_equal(step_pairs(own, row_start, row_count, int(rows)), np.arange(cs[i], cs[i + 1])):
            raise ValueError(f"{mpath}: update {i}'s pairs differ from the term's selection on this phase's batch")
    holdout = arr["holdout"].astype(bool)
    if bool(holdout[:n_train].any()) or not bool(holdout[n_train:].all()):
        raise ValueError(f"{mpath}: hold-out flags misplaced (a trained pair is hold-out or a probe pair is not)")
    record = {"source": PLAN_STORE_KIND,
              "generations": {str(generation): {"sidecar_dir": str(sdir), "manifest_sha256": sha256_file(mpath),
                                                "config": man["config"], "totals": man["totals"], "plan": plan,
                                                "files": dict(man["files"]), "history_rep_fix": stamp}}}
    return PlanStorePairs(blobs=sdir / BLOBS, chunk_start=cs, blob_offsets=arr["blob_offsets"].astype(np.int64),
                          dq=arr["dq"].astype(np.float32), min_visits=arr["min_visits"].astype(np.float32),
                          holdout=holdout, gen=np.full(holdout.size, int(generation), np.int32), row_start=row_start,
                          row_count=row_count, probe=np.arange(n_train, int(cs[-1]), dtype=np.int64), record=record,
                          train_rows_with_pairs=int(man["totals"]["train_rows_with_pairs"]))
