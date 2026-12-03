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
  declared) shape, not the chunks still present. Three orderings read the
  full declared count instead and pass as intact: the seal file and every
  remaining array's seal attribute gone with ``.zgroup`` and ``x/.zarray``
  left; only the window-optional ``priority/`` gone (its rows stay
  readable); and only the shard's root ``.zattrs`` gone, which the seal does
  not cover (the shard then loads without its encoding markers, which live
  only there: see ``shard._attach_identity_meta_arrays``). So the oldest survivor
  alone may read 0 rows when it is a real directory with some of its files
  provably gone (``_files_gone``: a stat finds a file a complete shard holds
  absent), every newer one is intact AND
  some other shard -- a later recorded survivor or a newer shard -- still
  holds rows, so finishing it off can never empty the window. A shard with
  no file provably missing -- every file present, or a stat that failed with
  anything but ENOENT, which proves nothing -- reads 0 for another reason (an
  I/O or permission error, damage) and refuses: it is kept. (So does a kill
  that landed inside ``priority/`` with every other file intact: ``priority``
  files prove nothing. Accept it by fingerprint.) Two assumptions: ENOENT is
  trusted (production replay is on local disk; a filesystem that reports a
  failed lookup as ENOENT, such as some network FUSE mounts, could lose its
  oldest shard this way), and real damage that removes a required file is
  finished off like a trim (bounded to the oldest survivor, which would read
  0 for good). When nothing else is refused AND a recorded shard survives
  intact (not ``no_overlap``), the resume path finishes its deletion before
  the buffer opens (``half_deleted``); otherwise -- under an accepted
  ``CAE_RESUME_ACCEPT_REPLAY``, or with no overlap -- it deletes nothing and
  the buffer's own window rule trims it.
* **Links.** This trial's own trim unlinks a link atomically, so its trim
  never leaves one partly deleted. A link's TARGET lives elsewhere (a salvage
  pool, or a PBT exploit donor's live window, see ``replay_exchange``). A
  recorded link whose target does not exist (``_dangling_link``) refuses,
  naming it (its raw text and the path it resolves to): its owner may have
  deleted the target, but an unmounted, moved, archived or repointed pool
  gives the same ENOENT, and dropping those links would train on a different
  window under a ``verified`` label. Restore what they point into, or accept
  the directory by fingerprint: the links stay and the buffer tracks them at
  0 rows, so the next checkpoint records them at 0. A dangling link RECORDED
  at 0 rows is therefore not refused again (``dangling_at_zero``, a WARNING):
  it held nothing at the checkpoint, and refusing it would make every later
  restart refuse until the buffer trims it. If the pool comes back, such a
  link reads its rows again and refuses as a changed count. A link whose
  target exists but reads a changed count, 0 included, refuses too: its owner
  may be deleting it, or it is damaged. The resume never removes a link.
* **Newer shards reading 0 rows.** The buffer writes a shard whole under a
  temporary name, with at least one row, and renames it into place. The one
  shard written at 0 rows on purpose is a **zero-row index reservation**:
  ``scripts/quarantine_desync_shards.py --apply`` installs one at the top
  quarantined index so the buffer's next shard id stays above the moved
  shards. It opens and declares 0 rows without an error
  (``shard_positions_strict``), holds nothing and leaves nothing unread, so
  it passes (``newer_reservations``, a WARNING naming it). A newer shard that
  reads 0 because its read fails or files are gone (or a link whose target
  is gone) refuses: it is unreadable or damaged. The one exception is the
  oldest newer shard after a full rollover (no recorded shard left), when it
  is a real directory, a stat shows files gone and other newer shards hold
  rows: a trim killed there (``newer_half_deleted``, a WARNING; nothing is
  removed, since there is no overlap, and the buffer's window rule trims it
  first).
* **An entry that cannot be examined** (``lstat`` fails with anything but
  ENOENT, as in a replay directory that can be listed but not searched)
  refuses, and so does a replay directory that cannot be listed (named as
  such, not only as an emptied directory).
* **No recorded shard left intact** while newer shards exist passes on index
  order alone (``no_overlap``): a full rollover since the checkpoint (a
  checkpoint older than one window) looks the same as a different directory
  whose indices are all higher. The resume reports ``verified_no_overlap``
  with a WARNING rather than ``verified``, and removes nothing. A record of
  an empty window followed by any shards is reported the same way. Only a
  shard recorded with rows that still reads them counts as intact. Anything
  else refused still refuses: recorded links whose targets do not exist are
  survivors, not trimmed shards, so an all-links window never passes this way.
* Refused: a recorded shard missing while a newer recorded shard survives (a
  hole); any other surviving recorded shard whose row count changed (at the
  oldest position too, when it reads a smaller nonzero count, is a link
  whose target exists, or reads 0 with no file provably missing); a recorded
  link whose target does not exist, recorded with rows; a newer shard reading
  0 rows that is not a zero-row reservation (but the rollover exception); an
  entry that cannot be examined; a
  shard that is not in the record at or below the newest recorded index
  (foreign or replaced data); every recorded shard gone, or holding no rows,
  with no newer shard holding rows (an emptied or wrong directory); a short
  oldest survivor that holds the only rows left (the same, with a damaged
  last shard); a record that does not hash to its own fingerprint.

An understood refusal is accepted with ``CAE_RESUME_ACCEPT_REPLAY=<fingerprint
of the directory as it is now>`` (``directory_fingerprint``, printed in the
refusal): an exact match only, so a stale value cannot pass a later state.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from chess_anti_engine.replay.directory_seal import (
    _WINDOW_OPTIONAL_ARRAYS,
    SEAL_ATTR,
    SEAL_FILENAME,
)
from chess_anti_engine.replay.shard import (
    iter_shard_paths,
    shard_index,
    shard_positions,
    shard_positions_strict,
)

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
    half_deleted_recorded_rows: int = 0  # its recorded row count (it now reads 0)
    # True when newer shards exist but no recorded shard survives with its
    # recorded row count: nothing ties the directory to the record.
    no_overlap: bool = False
    recorded_shards: int = 0  # shards in the record (0: an empty window was saved)
    # The oldest shard written after the checkpoint, left half-deleted by a
    # trim killed after a full rollover (no recorded shard left): not removed
    # here (no overlap); the buffer's window rule trims it.
    newer_half_deleted: str | None = None
    # Recorded links whose targets do not exist, recorded at 0 rows (as after
    # a loss accepted at an earlier resume): not refused, they held nothing.
    dangling_at_zero: tuple[str, ...] = ()
    # Shards written after the checkpoint that open and declare 0 rows without
    # an error: zero-row index reservations (scripts/quarantine_desync_shards.py
    # --apply). Not refused: they hold nothing and nothing in them went unread.
    newer_reservations: tuple[str, ...] = ()


def directory_fingerprint(shard_dir: Path) -> str:
    """The fingerprint of the replay directory as it is NOW (names and sealed
    row counts) -- the value ``CAE_RESUME_ACCEPT_REPLAY`` must name."""
    return _fingerprint([(p.name, shard_positions(p)) for p in iter_shard_paths(shard_dir)])


def _absent(path: Path) -> bool:
    """True only when ``path`` provably does not exist (``FileNotFoundError``,
    a missing parent directory included). Any other error proves nothing."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _link_status(path: Path) -> tuple[bool | None, str]:
    """``(is it a symlink, why that is unknown)``. ``None`` when ``lstat``
    fails with anything but ENOENT -- a replay directory that can be listed
    but not searched, EIO: the entry cannot be examined, and Python 3.13's
    ``Path.is_symlink`` would raise. A name gone since the listing (ENOENT)
    is not a link."""
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode), ""
    except FileNotFoundError:
        return False, ""
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc.strerror or exc}"


def _reservation(path: Path) -> bool:
    """True when ``path`` opens and declares 0 rows without an error: a shard
    written at 0 rows on purpose (the index reservation
    ``scripts/quarantine_desync_shards.py --apply`` installs), not one that
    reads 0 because its read failed (``shard_positions`` says 0 for both)."""
    try:
        return shard_positions_strict(path) == 0
    except Exception:
        return False


def _dangling_link(path: Path) -> bool:
    """A symlink whose target does not exist (``FileNotFoundError``). That is
    not proof the target was deleted: an unmounted, moved or repointed pool
    gives the same error, so the check refuses rather than treat it as a trim.
    A target that cannot be stat'ed for another reason (permissions, a loop)
    is not dangling; the link then reads 0 and refuses as a changed count."""
    if _link_status(path)[0] is not True:
        return False
    try:
        os.stat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _describe(path: Path, is_link: bool | None) -> str:
    """A shard's name; for a link, also its raw text and the path the kernel
    resolves it to (``realpath``: symlinks in the replay directory's own path
    included, which a lexical join would miss)."""
    if not is_link:
        return path.name
    try:
        raw = os.readlink(path)
    except OSError as exc:
        return f"{path.name} -> (link unreadable: {exc.strerror or exc})"
    return f"{path.name} -> {raw} (resolves to {os.path.realpath(path)})"


def _named(paths: list[Path], is_link: dict[str, bool | None]) -> str:
    """Up to five shards described, then how many more; for links, every
    folder their targets resolve into."""
    shown = "; ".join(_describe(p, is_link[p.name]) for p in paths[:5])
    if len(paths) > 5:
        shown += f"; and {len(paths) - 5} more"
    folders = sorted({
        os.path.dirname(os.path.realpath(p)) for p in paths if is_link[p.name]
    })
    if folders:
        shown += f"; targets in {', '.join(folders[:3])}"
        if len(folders) > 3:
            shown += f" and {len(folders) - 3} more folder(s)"
    return shown


def _binds_the_seal(zattrs: Path) -> bool:
    try:
        attrs = json.loads(zattrs.read_bytes())
    except (OSError, ValueError):
        return False
    return isinstance(attrs, dict) and SEAL_ATTR in attrs


def _files_gone(shard: Path) -> bool:
    """Stat-level evidence that a shard directory lost files, as a killed
    ``rmtree`` leaves it: True only when a file every complete shard holds is
    provably absent. Checked: ``.zgroup`` and ``x/.zarray``; with the producer
    seal file present, every declared array's ``.zarray``, ``.zattrs`` and
    sealed chunk keys, except window-optional ``priority`` (which may be
    stripped legitimately, see ``directory_seal``); with it absent, an array
    ``.zattrs`` that still binds the seal (the writer binds every array, so
    the file was removed). An unreadable seal file proves nothing.

    ENOENT is trusted: on a filesystem that reports a failed lookup as ENOENT
    (some network FUSE mounts) an intact oldest shard could be finished off.
    Production replay is on local disk. A shard that real damage left without
    a required file is finished off like a trim; both are bounded to the
    oldest survivor, with other shards still holding rows."""
    if _absent(shard / ".zgroup") or _absent(shard / "x" / ".zarray"):
        return True
    try:
        doc = json.loads((shard / SEAL_FILENAME).read_bytes())
    except FileNotFoundError:
        try:
            with os.scandir(shard) as entries:
                arrays = [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
        except OSError:
            return False
        return any(_binds_the_seal(a / ".zattrs") for a in arrays)
    except (OSError, ValueError):
        return False
    declared = doc.get("arrays") if isinstance(doc, dict) else None
    if not isinstance(declared, dict):
        return False
    for name, spec in declared.items():
        if (
            not isinstance(name, str) or not name or name.startswith(".")
            or "/" in name or "\\" in name or name in _WINDOW_OPTIONAL_ARRAYS
        ):
            continue
        stored = spec.get("stored") if isinstance(spec, dict) else None
        keys = [f"{name}/.zarray", f"{name}/.zattrs"]
        if isinstance(stored, list):
            keys += [
                k for k in stored
                if isinstance(k, str) and k.startswith(f"{name}/") and ".." not in k.split("/")
            ]
        if any(_absent(shard / k) for k in keys):
            return True
    return False


def _left_by_a_crashed_trim(path: Path, rows: int, recorded: int, *, is_link: bool | None) -> bool:
    """Whether a recorded shard reads the way a kill during its trim leaves it:
    a real directory reading 0 of its recorded rows with some of its files
    provably gone (see the module docstring). A smaller nonzero count, a
    link, an entry that cannot be examined, or a 0 read with no file provably
    missing is a changed shard."""
    return rows == 0 < recorded and is_link is False and _files_gone(path)


def verify_replay_identity(shard_dir: Path, record: Any) -> tuple[ReplayCheck, list[str]]:
    """Check ``shard_dir`` against a banked record; returns ``(check, problems)``.

    Read-only: reads shard names and their sealed row counts
    (``shard_positions``, the same read ``DiskReplayBuffer`` does when it
    opens) plus stats, and changes nothing, so it is the call for checking a
    live directory. The resume step ``trainable_init._check_replay_identity``
    may delete the ``half_deleted`` shard.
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
    try:  # the listing below reads an unlistable directory as empty
        with os.scandir(shard_dir):
            pass
    except FileNotFoundError:
        pass  # absent: the window rules below decide (an emptied directory)
    except OSError as exc:
        problems.append(
            f"the replay directory cannot be listed ({type(exc).__name__}: "
            f"{exc.strerror or exc}), so none of its shards can be checked"
        )
    names = [n for n, _ in shards]
    recorded = dict(shards)
    present = {p.name: p for p in iter_shard_paths(shard_dir)}
    is_link: dict[str, bool | None] = {}
    unexamined: list[str] = []
    why = ""
    for n, p in present.items():
        is_link[n], err = _link_status(p)
        if is_link[n] is None:
            unexamined.append(n)
            why = why or err
    if unexamined:
        problems.append(
            f"{len(unexamined)} replay shard(s) cannot be examined ({why}; a replay "
            f"directory that can be listed but not searched looks like this): {unexamined[:5]}"
        )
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
    newer_read = {n: shard_positions(present[n]) for n in newer}
    newer_rows = sum(newer_read.values())
    # Never a trim: ENOENT through a link does not say whether its owner
    # deleted the target or the pool is unmounted, moved or repointed. A link
    # RECORDED at 0 rows held nothing at the checkpoint (as after a loss
    # accepted by fingerprint at an earlier resume: the buffer then tracked it
    # at 0), so the window lost nothing since; it is not refused again, and the
    # buffer's window rule trims it.
    gone_links = [n for n in survivors if is_link[n] and _dangling_link(present[n])]
    lost_links = [n for n in gone_links if recorded[n] > 0]
    if lost_links:
        problems.append(
            f"{len(lost_links)} recorded replay shard(s) are links whose targets do not "
            f"exist ({_named([present[n] for n in lost_links], is_link)}) -- an "
            "unmounted, moved, archived or repointed pool looks the same as targets "
            "their owner deleted; restore what they point into"
        )
    # The buffer writes a shard whole under a temporary name, with at least
    # one row, and renames it into place, so a shard written after the
    # checkpoint reads 0 legitimately only as a zero-row index reservation
    # (the quarantine tool's), which declares 0 rows and reads without an
    # error. A 0 from a failed read or missing files is damage. One exception:
    # after a full rollover (no recorded shard left) the buffer's trim reaches
    # newer shards, so a kill there leaves the oldest newer shard half-deleted
    # -- a real directory with files provably gone, while other newer shards
    # still hold rows.
    newer_empty = [n for n in newer if newer_read[n] == 0]
    reservations = [n for n in newer_empty if _reservation(present[n])]
    newer_half_deleted: str | None = None
    if (
        newer_empty and not survivors and newer_empty[0] == newer[0] and newer_rows > 0
        and is_link[newer[0]] is False and _files_gone(present[newer[0]])
    ):
        newer_half_deleted = newer[0]
    unreadable_newer = [
        n for n in newer_empty if n != newer_half_deleted and n not in reservations
    ]
    if unreadable_newer:
        problems.append(
            f"{len(unreadable_newer)} replay shard(s) written after the checkpoint read "
            f"0 rows ({_named([present[n] for n in unreadable_newer], is_link)}) -- the "
            "buffer renames a shard into place whole, with its rows, and a zero-row "
            "index reservation reads 0 without an error, so these are unreadable or "
            "damaged"
        )
    half_deleted: str | None = None
    lone_short: str | None = None
    oldest = survivors[0] if survivors else None
    if oldest is not None and _left_by_a_crashed_trim(
        present[oldest], rows[oldest], recorded[oldest], is_link=is_link[oldest],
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

    def _changed(n: str) -> str:
        note = ""
        if n == oldest and rows[n] == 0 and is_link[n] is False:
            note = (
                ", no file provably missing (a read or stat error proves nothing): "
                "not shown to be an unfinished trim"
            )
        return f"{n} ({recorded[n]} -> {rows[n]} rows{note})"

    changed = [
        _changed(n)
        for n in survivors
        if n not in (half_deleted, lone_short) and n not in gone_links and rows[n] != recorded[n]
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
    elif recorded_rows > 0 and survivors and lone_short is None and sum(rows.values()) + newer_rows == 0:
        # The same with only entries left that hold nothing (links recorded at
        # 0 rows whose targets are gone, or 0-row shards): nothing to train on.
        problems.append(
            f"the {len(survivors)} recorded replay shard(s) that remain hold no rows and "
            "no newer shard holds rows (an emptied or unreadable replay directory)"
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
    # Only a shard that held rows at the checkpoint and still reads them ties
    # the directory to the record; an entry recorded at 0 rows proves nothing.
    intact = [
        n for n in survivors
        if n not in (half_deleted, lone_short) and recorded[n] > 0 and rows[n] == recorded[n]
    ]
    return ReplayCheck(
        trimmed=trimmed, newer=len(newer), rows_now=rows_now, half_deleted=half_deleted,
        half_deleted_recorded_rows=recorded[half_deleted] if half_deleted else 0,
        no_overlap=bool(newer) and not intact,
        recorded_shards=len(names),
        newer_half_deleted=newer_half_deleted,
        dangling_at_zero=tuple(n for n in gone_links if recorded[n] == 0),
        newer_reservations=tuple(reservations),
    ), problems


def write_replay_identity(ckpt_dir: Path, record: dict[str, Any]) -> None:
    from chess_anti_engine.utils.atomic import atomic_write_text

    atomic_write_text(ckpt_dir / SIDECAR_REPLAY_IDENTITY, json.dumps(record, sort_keys=True))
