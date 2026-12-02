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

What an ordinary resume legitimately sees, and what refuses:

* **Newer shards** (index above the newest recorded one) are normal: the trial
  kept ingesting after the checkpoint and died before the next one.
* **Trimmed oldest shards** are normal only as window trimming produces them:
  a PREFIX of the recorded list (oldest first), only when newer shards exist
  (``DiskReplayBuffer._enforce_window`` deletes only after an add), and never
  more rows lost than trimming can explain -- the trim stops as soon as the
  total fits, so the total afterwards is above ``recorded rows - largest
  trimmed shard``.
* Refused: a recorded shard missing while a newer recorded shard survives (a
  hole, not a trim); a surviving recorded shard whose row count changed; a shard
  that is not in the record at or below the newest recorded index (foreign or
  replaced data); trimmed shards with no newer data; fewer rows than trimming
  can explain; a sidecar whose list does not hash to its own fingerprint.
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

    trimmed: int = 0  # recorded oldest shards gone through window trimming
    newer: int = 0  # shards written after the checkpoint
    rows_now: int = 0


def verify_replay_identity(shard_dir: Path, record: Any) -> tuple[ReplayCheck, list[str]]:
    """Check ``shard_dir`` against a banked record; returns ``(check, problems)``.

    Reads only shard names and their sealed row counts (``shard_positions``,
    the same read ``DiskReplayBuffer`` does when it opens).
    """
    problems: list[str] = []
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
    present = {p.name: p for p in iter_shard_paths(shard_dir)}
    names = [n for n, _ in shards]
    recorded = dict(shards)
    first_alive = next((i for i, n in enumerate(names) if n in present), len(names))
    trimmed = names[:first_alive]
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
    rows_now = 0
    changed: list[str] = []
    for n in names[first_alive:]:
        if n in present:
            got = shard_positions(present[n])
            rows_now += got
            if got != recorded[n]:
                changed.append(f"{n} ({recorded[n]} -> {got} rows)")
    if changed:
        problems.append(f"recorded replay shard(s) changed row count: {changed[:5]}")
    rows_now += sum(shard_positions(present[n]) for n in newer)
    if trimmed and not newer:
        problems.append(
            f"the oldest {len(trimmed)} recorded replay shard(s) are gone but no newer "
            "shard exists; window trimming only deletes after newer rows arrive"
        )
    elif trimmed:
        slack = max(recorded[n] for n in trimmed)
        if rows_now < recorded_rows - slack:
            problems.append(
                f"the replay directory holds {rows_now} rows against {recorded_rows} "
                f"recorded; window trimming can explain at most {slack} fewer"
            )
    return ReplayCheck(trimmed=len(trimmed), newer=len(newer), rows_now=rows_now), problems


def write_replay_identity(ckpt_dir: Path, record: dict[str, Any]) -> None:
    from chess_anti_engine.utils.atomic import atomic_write_text

    atomic_write_text(ckpt_dir / SIDECAR_REPLAY_IDENTITY, json.dumps(record, sort_keys=True))
