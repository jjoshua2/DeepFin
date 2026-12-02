"""The replay window's identity, banked with each trial checkpoint.

A trial checkpoint restores model, optimizer, RNG, sampler window and PID, but
the replay rows the sampler draws from live in a separate directory
(``replay_exchange._trial_replay_shard_dir``). Without a record of which rows
were in the window at save time, a resume against an emptied, swapped or
partially deleted replay directory trains on different data under the old
run's identity, and nothing notices.

At save time ``replay_identity(buf)`` records every tracked shard's name and
row count (oldest first) plus a SHA-256 over that list -- a cheap fingerprint
that never reads row content. A strict same-trial resume checks the directory
against it (``verify_replay_identity``) BEFORE the buffer opens (opening
enforces the window, which deletes shards).

What an ordinary resume legitimately sees, and what refuses. The invariant is
the SHAPE of what survives, not how much was trimmed, because the window can
shrink without new data arriving (a lowered ``replay_window_max`` takes effect
mid-run through ``enforce_window`` and at the next open):

* **Newer shards** (index above the newest recorded one) are normal: the trial
  kept ingesting after the checkpoint and died before the next one.
* **Trimming oldest-first to any window** is normal: the surviving recorded
  shards are a contiguous NEWEST-side suffix of the record, with unchanged row
  counts. Any number of oldest shards may be gone, with or without newer data.
* **A crash during a trim** leaves exactly one partly deleted shard -- the
  oldest survivor (``shutil.rmtree`` is not atomic). Losing some of its files
  makes the producer seal or the group unreadable, so it reads 0 rows; it
  never reads a smaller nonzero count, because the count is the sealed (or
  declared) shape, not the chunks still present. A linked seed shard is
  evicted by an atomic unlink and is never left partly deleted. So the oldest
  survivor alone may read 0 rows when it is a real directory, every newer one
  is intact AND some other shard -- a later recorded survivor or a newer
  shard -- still holds rows, so finishing it off can never empty the window.
  When nothing else is refused, the resume path finishes its deletion before
  the buffer opens (``half_deleted``); under an accepted
  ``CAE_RESUME_ACCEPT_REPLAY`` it deletes nothing and the buffer's own window
  rule trims the shard. (One narrow crash ordering -- the seal file and every
  remaining array's seal attribute gone, ``.zgroup`` and ``x/.zarray`` left --
  reads the full declared count; that shard passes as intact.)
* **No recorded shard left intact** while newer shards exist passes on index
  order alone (``no_overlap``): a full rollover since the checkpoint (a
  checkpoint older than one window) looks the same as a different directory
  whose indices are all higher. The resume reports ``verified_no_overlap``
  with a WARNING rather than ``verified``.
* Refused: a recorded shard missing while a newer recorded shard survives (a
  hole); any other surviving recorded shard whose row count changed (at the
  oldest position too, when it reads a smaller nonzero count or is a link);
  a shard that is not in the record at or below the newest recorded index
  (foreign or replaced data); every recorded shard gone with no newer shard
  holding rows (an emptied or wrong directory); a short oldest survivor that
  holds the only rows left (the same, with a damaged last shard); a record
  that does not hash to its own fingerprint.

An understood refusal is accepted with ``CAE_RESUME_ACCEPT_REPLAY=<fingerprint
of the directory as it is now>`` (``directory_fingerprint``, printed in the
refusal): an exact match only, so a stale value cannot pass a later state.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from chess_anti_engine.replay.shard import iter_shard_paths, shard_index, shard_positions

SIDECAR_REPLAY_IDENTITY = "replay_identity.json"
REPLAY_IDENTITY_VERSION = 1


def _fingerprint(shards: list[tuple[str, int]]) -> str:
    h = hashlib.sha256()
    for name, rows in shards:
        h.update(f"{name}:{int(rows)}\n".encode())
    return h.hexdigest()


def replay_identity(buf: Any) -> dict[str, Any] | None:
    """The record for ``buf``'s window, or None for a buffer with no shards
    on disk (an in-memory buffer cannot be checked)."""
    inventory = getattr(buf, "shard_inventory", None)
    if not callable(inventory):
        return None
    listed = cast("list[tuple[str, int]]", inventory())
    shards = [(str(n), int(r)) for n, r in listed]
    return {
        "version": REPLAY_IDENTITY_VERSION,
        "shards": [[n, r] for n, r in shards],
        "rows": sum(r for _, r in shards),
        "fingerprint": _fingerprint(shards),
    }


@dataclass(frozen=True)
class ReplayCheck:
    """What a resume found in the replay directory against the record."""

    trimmed: int = 0  # recorded oldest shards gone (window trimming)
    newer: int = 0  # shards written after the checkpoint
    rows_now: int = 0
    half_deleted: str | None = None  # the oldest survivor a crashed trim left short
    # True when newer shards exist but no recorded shard survives with its
    # recorded row count: nothing ties the directory to the record.
    no_overlap: bool = False


def directory_fingerprint(shard_dir: Path) -> str:
    """The fingerprint of the replay directory as it is NOW (names and sealed
    row counts) -- the value ``CAE_RESUME_ACCEPT_REPLAY`` must name."""
    return _fingerprint([(p.name, shard_positions(p)) for p in iter_shard_paths(shard_dir)])


def _left_by_a_crashed_trim(path: Path, rows: int, recorded: int) -> bool:
    """Whether a recorded shard reads the way a kill during its trim leaves it:
    a real directory reading 0 of its recorded rows (see the module docstring).
    A smaller nonzero count, or a link reading 0, is a changed shard."""
    return rows == 0 < recorded and not path.is_symlink()


def verify_replay_identity(shard_dir: Path, record: Any) -> tuple[ReplayCheck, list[str]]:
    """Check ``shard_dir`` against a banked record; returns ``(check, problems)``.

    Read-only: reads shard names and their sealed row counts
    (``shard_positions``, the same read ``DiskReplayBuffer`` does when it
    opens) and changes nothing, so it is the call for checking a live
    directory. The resume step ``trainable_init._check_replay_identity`` may
    delete the ``half_deleted`` shard.
    """
    try:
        shards = [(str(n), int(r)) for n, r in record["shards"]]
        recorded_rows = int(record["rows"])
        fingerprint = str(record["fingerprint"])
    except (KeyError, TypeError, ValueError):
        return ReplayCheck(), [f"{SIDECAR_REPLAY_IDENTITY} is malformed"]
    if _fingerprint(shards) != fingerprint or sum(r for _, r in shards) != recorded_rows:
        return ReplayCheck(), [
            f"{SIDECAR_REPLAY_IDENTITY} does not match its own fingerprint (damaged record)"
        ]
    problems: list[str] = []
    present = {p.name: p for p in iter_shard_paths(shard_dir)}
    names = [n for n, _ in shards]
    recorded = dict(shards)
    first_alive = next((i for i, n in enumerate(names) if n in present), len(names))
    holes = [n for n in names[first_alive:] if n not in present]
    if holes:
        problems.append(
            f"{len(holes)} recorded replay shard(s) are missing while newer recorded "
            f"shards remain -- not window trimming: {holes[:5]}"
        )
    newest = shard_index(names[-1]) if names else -1
    unrecorded = [n for n in present if n not in recorded]
    foreign = sorted(n for n in unrecorded if shard_index(n) <= newest)
    newer = sorted(n for n in unrecorded if shard_index(n) > newest)
    if foreign:
        problems.append(
            f"{len(foreign)} replay shard(s) not in the checkpoint's window sit at or "
            f"below its newest index (replaced or foreign data): {foreign[:5]}"
        )
    survivors = [n for n in names[first_alive:] if n in present]
    rows = {n: shard_positions(present[n]) for n in survivors}
    newer_rows = sum(shard_positions(present[n]) for n in newer)
    half_deleted: str | None = None
    lone_short: str | None = None
    oldest = survivors[0] if survivors else None
    if oldest is not None and _left_by_a_crashed_trim(
        present[oldest], rows[oldest], recorded[oldest],
    ):
        # The oldest survivor alone may be short: the shard a crashed trim was
        # deleting. Everything newer must still be intact (checked below), and
        # some other shard must still hold rows, because the resume path
        # finishes the deletion: it must never empty the window. A short shard
        # holding the last rows is far likelier a damaged shard than a trim
        # (which reaches the last shard only below one shard's rows).
        if sum(rows[n] for n in survivors[1:]) + newer_rows > 0:
            half_deleted = oldest
        else:
            lone_short = oldest
    changed = [
        f"{n} ({recorded[n]} -> {rows[n]} rows)"
        for n in survivors if n not in (half_deleted, lone_short) and rows[n] != recorded[n]
    ]
    if changed:
        problems.append(f"recorded replay shard(s) changed row count: {changed[:5]}")
    if names and not survivors and newer_rows == 0:
        # Rows, not shards: a stray or damaged newer shard reading 0 rows does
        # not stand in for the window the record names.
        empty_newer = f" ({len(newer)} newer shard(s) read 0 rows)" if newer else ""
        problems.append(
            f"none of the {len(names)} recorded replay shards remains and no newer "
            f"shard holds rows{empty_newer} (an emptied or different replay directory)"
        )
    if lone_short is not None:
        problems.append(
            f"the oldest surviving recorded replay shard {lone_short} reads "
            f"{rows[lone_short]} of its {recorded[lone_short]} recorded rows and no "
            "other recorded or newer shard holds rows -- finishing its deletion would "
            "empty the window (an emptied or damaged replay directory)"
        )
    rows_now = sum(r for n, r in rows.items() if n != half_deleted) + newer_rows
    trimmed = first_alive + (1 if half_deleted else 0)
    intact = [
        n for n in survivors if n not in (half_deleted, lone_short) and rows[n] == recorded[n]
    ]
    return ReplayCheck(
        trimmed=trimmed, newer=len(newer), rows_now=rows_now, half_deleted=half_deleted,
        no_overlap=bool(newer) and not intact,
    ), problems


def write_replay_identity(ckpt_dir: Path, record: dict[str, Any]) -> None:
    from chess_anti_engine.utils.atomic import atomic_write_text

    atomic_write_text(ckpt_dir / SIDECAR_REPLAY_IDENTITY, json.dumps(record, sort_keys=True))
