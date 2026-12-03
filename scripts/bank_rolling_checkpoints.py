"""One identity-aware rolling-bank pass; the shell entrypoint owns polling.

A bank is a first copy of an immutable checkpoint location, not a live mirror.
Source stat signatures detect ordinary rewrites, not identical-stat content
mutation or symlink-target rewrites. trainer.pt must be a regular, non-symlink
file; optional sidecar links retain copy semantics, not independent snapshots.
Retention uses captured SOURCE directory mtime, not independent trial
indices or copy time. It is source-clock ordering, not proof of training progress.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import sys
import tempfile
from dataclasses import dataclass

_PROVENANCE = ".bank-provenance.json"
# A stage's provenance while its copy is unverified: the full metadata plus the
# source's payload digests, written before the copy starts. Renamed atomically
# to _PROVENANCE once the copy is verified (the stage's last write), and renamed
# back before any removal, so a damaged stage never looks complete.
_PENDING = ".bank-provenance.pending.json"
_MARKERS = frozenset({_PROVENANCE, _PENDING})
# A pinned stage's cached digest MISMATCH, keyed by the (size, mtime_ns) of every payload
# file, so a stage pinned for a mismatch is not re-hashed on every pass. Only a mismatch is
# cached: a cached verdict can only keep a stage pinned, never publish or remove it.
_VERDICT = ".bank-verdict.json"
# A trim's intent, written into a committed entry before the trim changes anything
# and deleted last. Only a dir carrying it may be finished by a later pass: a pending
# marker alone (e.g. a stage renamed into the bank by hand) never authorises deletion.
_TRIM = ".bank-trim.json"
# A stage removal's intent, written into the stage before the removal changes anything and
# deleted last (_remove_stage). A stage cut short mid-removal no longer verifies; carrying
# this, it is finished by the next pass instead of pinned for good (stage_fate).
_REMOVAL = ".bank-remove.json"
_NOT_PAYLOAD = _MARKERS | {_VERDICT, _TRIM, _REMOVAL}
# The temp files _write_reserved creates before os.replace. A kill between the two
# leaves one behind; it is bank metadata, never payload, and never evidence.
_RESERVED_TEMP = re.compile(r"(?:" + "|".join(re.escape(name) for name in (_VERDICT, _TRIM, _REMOVAL))
                            + r")\.tmp-\d+\Z")


def _metadata(rel: str) -> bool:
    """Whether a (relative) name under an entry or stage is bank metadata, not payload."""
    return rel in _NOT_PAYLOAD or _RESERVED_TEMP.fullmatch(rel) is not None
# mkdtemp prefix of a pass's private copy. A stage dir exists only inside one
# pass, which holds the exclusive bank lock from discovery to cleanup.
_STAGE_PREFIX = ".bank-stage-"
# The exact names mkdtemp gives it (8 chars of tempfile's name alphabet). Any
# other `.bank-stage-*` name was not made by a pass and stays a pinned legacy slot.
_STAGE_NAME = re.compile(re.escape(_STAGE_PREFIX) + r"[a-z0-9_]{8}\Z")
# The exact names Entry.name gives a committed entry. Only an EMPTY dir with such a name
# is removed as a trim's leftover (_resolve_interrupted_trims); any other bank_* name stays pinned.
_ENTRY_NAME = re.compile(r"bank_([0-9a-f]{64})__checkpoint_[0-9]{6,}\Z")  # group 1: the identity
_CHECKPOINT = re.compile(r"checkpoint_(\d+)\Z")
# The last line's floor for a trim: deleting an intact or undeterminable ranked-out entry
# needs this many OTHER verified-intact entries (fewer only when capacity is smaller).
# KEEP is a retention target, not a safety floor: requiring KEEP others let one unverifiable
# kept entry refuse every trim, and hashed the whole bank on every trimming pass.
_LAST_LINE_FLOOR = 2
# Growth bound (see bank_once). Only an entry that can be neither verified nor proven
# damaged (UNKNOWN) can stay over budget for good: a PARTIAL one is always trimmable, an
# INTACT one is refused only while fewer than the floor verify, and digest-less (pre-#1640)
# entries are finite, since every new copy records digests. So a pass refuses to publish
# only while an entry already over budget cannot be trimmed AND none of this many most
# recently PUBLISHED copies this daemon made (digest-bearing entries) verifies AND at least
# one of them cannot be read (UNKNOWN): new copies are not verifying, so publishing more
# would only pile up UNKNOWN ones. Recency is the publishing pass recorded in each copy
# (bank_pass), not the source clock: a readable copy whose source clock is ahead of later
# checkpoints ranked among the newest for good, so its INTACT verdict kept publication going
# while every later copy stayed UNKNOWN and every trim was refused, and the bank grew without
# bound (Codex on #1652, 4772937165). Such a pass FAILS (the daemon exits) rather than
# banking nothing on every pass with exit 0, which stopped banking for good, unseen, while the
# fault persisted. Healthy data never trips this (every new copy verifies), so a lowered KEEP
# or a new legacy slot cannot stop banking. Newest copies that are all PARTIAL do not trip it
# either: they never become INTACT, so a one-off rot would stop banking for good, and a
# PARTIAL copy cannot pile up.
_UNVERIFIABLE_COPIES = 2


class TransientSourceError(RuntimeError):
    """A new source was incomplete/unstable before any bank publication."""


@dataclass(frozen=True)
class Entry:
    identity: str
    index: int
    source: Path
    source_mtime_ns: int
    signature: str

    @property
    def name(self) -> str:
        return f"bank_{self.identity}__checkpoint_{self.index:06d}"

    def metadata(self) -> dict:
        return {"format_version": 1, "source_path": str(self.source),
                "checkpoint_index": self.index, "source_mtime_ns": self.source_mtime_ns,
                "source_signature": self.signature}


def _identity(source: Path) -> str:
    return hashlib.sha256(os.fsencode(source)).hexdigest()


def _signature(source: Path) -> str:
    """Bound ordinary local source changes without rereading large weights."""
    records = []
    for path in [source, *sorted(source.rglob("*"))]:
        s = path.lstat()
        records.append((str(path.relative_to(source)), s.st_mode, s.st_dev, s.st_ino,
                        s.st_size, s.st_mtime_ns, s.st_ctime_ns,
                        os.readlink(path) if stat.S_ISLNK(s.st_mode) else None))
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def _managed(path: Path, *, strict: bool = False) -> Entry | None:
    """The Entry ``path`` is a valid committed copy of, or None. ``strict``: see _complete_copy."""
    if not path.name.startswith("bank_"):
        return None
    entry = _complete_copy(path, strict=strict)
    return entry if entry is not None and entry.name == path.name else None


def _lstat_mode(path: Path) -> int | None:
    """``path``'s lstat mode, or None if nothing is there. Any other OSError (EIO, EACCES) is
    raised: it means what is there cannot be determined, never that nothing is."""
    try:
        return path.lstat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return None


def _complete_copy(path: Path, *, strict: bool = False) -> Entry | None:
    """The Entry a directory is a complete, provenance-validated copy of, whatever its name.

    ``strict``: an OSError while reading what decides this (the dir's, trainer.pt's or the
    provenance's lstat, or the provenance's contents) is raised instead of read as "not a valid
    copy". bank_once's classification needs that: a misread valid entry counted as a legacy slot
    lowered capacity, so the ranking trimmed an entry the policy keeps (#1652 review m4)."""
    try:
        mode = _lstat_mode(path)
        weights = _lstat_mode(path / "trainer.pt") if mode is not None and stat.S_ISDIR(mode) else None
        if weights is None or not stat.S_ISREG(weights):
            return None
        read = _read_provenance(path / _PROVENANCE, strict=True)
    except OSError:
        if strict:
            raise
        return None
    return None if read is None else read[0]


def _walk(root: Path) -> list[tuple[str, Path, os.stat_result]]:
    """(relative path, path, lstat) of everything under ``root``, sorted by relative path.

    ⚑ Not Path.rglob: rglob silently SKIPS a directory it cannot list (chmod 000,
    or one that vanishes mid-walk), so a short listing of an intact entry read as
    a proven digest mismatch, which finished a trim and deleted the entry. Here
    any error anywhere (an unlistable or vanished directory, a failed lstat)
    raises OSError, which every caller treats as "cannot be determined".
    """
    found: list[tuple[str, Path, os.stat_result]] = []
    directories = [root]
    while directories:
        with os.scandir(directories.pop()) as listing:
            entries = list(listing)
        for item in entries:
            path = Path(item.path)
            st = item.stat(follow_symlinks=False)
            found.append((path.relative_to(root).as_posix(), path, st))
            if stat.S_ISDIR(st.st_mode):
                directories.append(path)
    return sorted(found, key=lambda row: row[0])


def _payload(root: Path) -> dict[str, list]:
    """Every file, link and directory under ``root`` except top-level markers, with content digests.

    Raises OSError if any of it cannot be listed or read (see ``_walk``)."""
    records: dict[str, list] = {}
    for rel, path, s in _walk(root):
        if _metadata(rel):
            continue
        if stat.S_ISLNK(s.st_mode):
            records[rel] = ["l", os.readlink(path)]
        elif stat.S_ISDIR(s.st_mode):
            records[rel] = ["d"]
        elif stat.S_ISREG(s.st_mode):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            records[rel] = ["f", s.st_size, digest.hexdigest()]
        else:
            raise ValueError(f"unsupported file type in checkpoint payload: {path}")
    return records


def _read_provenance(provenance: Path, *, strict: bool = False) -> tuple[Entry, dict | None] | None:
    """(Entry, payload digests or None for a provenance written before digests were recorded).

    None if it is not a regular file or does not validate. ``strict``: an OSError while
    checking or reading the file is raised instead of read as None."""
    try:
        mode = _lstat_mode(provenance)
        if mode is None or not stat.S_ISREG(mode):
            return None
        text = provenance.read_text(encoding="utf-8")
    except OSError:
        if strict:
            raise
        return None
    except ValueError:  # undecodable: its bytes were read, and they are not a provenance
        return None
    try:
        m = json.loads(text)
        if not isinstance(m, dict) or type(m.get("format_version")) is not int or m["format_version"] != 1:
            return None
        source = Path(m["source_path"])
        index, clock, signature = m["checkpoint_index"], m["source_mtime_ns"], m["source_signature"]
        if (not source.is_absolute() or type(index) is not int or index < 0
                or type(clock) is not int or not isinstance(signature, str)
                or re.fullmatch(r"[0-9a-f]{64}", signature) is None):
            return None
        source_name = _CHECKPOINT.fullmatch(source.name)
        if source_name is None or int(source_name[1]) != index:
            return None
        payload = m.get("payload")
        # A recorded payload must hold trainer.pt as a regular file, so a digest
        # match proves trainer.pt is present and intact.
        if payload is not None and (not isinstance(payload, dict) or not isinstance(payload.get("trainer.pt"), list)
                                    or payload["trainer.pt"][:1] != ["f"]):
            return None
        return Entry(_identity(source), index, source, clock, signature), payload
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _sources(tune: Path, every: int, known: set[str]) -> dict[str, Entry]:
    """The source checkpoints to bank, by identity. ``known``: the identities a bank dir
    already exists for, so a source of theirs that lost trainer.pt is an error (or, once
    pruned, skipped), never a new source still being written."""
    entries: dict[str, Entry] = {}
    for trial in sorted(tune.glob("train_trial_*")):
        if not trial.is_dir():
            continue
        for checkpoint in sorted(trial.glob("checkpoint_0*")):
            match = _CHECKPOINT.fullmatch(checkpoint.name)
            if not checkpoint.is_dir() or match is None:
                continue
            index = int(match[1])
            if index % every:
                continue
            # A source can be pruned between is_dir and resolve. Keep its
            # canonical identity without requiring every component to survive.
            source = checkpoint.resolve()
            identity = _identity(source)
            source_name = _CHECKPOINT.fullmatch(source.name)
            if source_name is None or int(source_name[1]) != index:
                raise ValueError(f"ambiguous checkpoint-directory alias: {checkpoint}")
            try:
                # The whole metadata namespace, reserved temps included: a payload file with a
                # metadata name would be left out of the digests and dropped as bank metadata.
                if any(_metadata(child.name) for child in source.iterdir()):
                    raise ValueError(f"reserved bank metadata in source checkpoint: {source}")
                weights = source / "trainer.pt"
                if not weights.exists() and not weights.is_symlink():
                    if identity not in known:
                        raise TransientSourceError(f"new source checkpoint is incomplete or disappeared: {source}")
                    if not source.exists():
                        continue  # Already-banked, now pruned: retain its bank.
                    raise ValueError(f"already-banked source lost trainer.pt: {source}")
                if weights.is_symlink() or not weights.is_file():
                    raise ValueError(f"source checkpoint requires regular non-symlink trainer.pt: {source}")
                signature = _signature(source)
                entry = Entry(identity, index, source, source.stat().st_mtime_ns, signature)
            except FileNotFoundError as exc:
                if identity not in known:
                    raise TransientSourceError(f"new source disappeared during discovery: {source}") from exc
                if not source.exists():
                    continue
                raise ValueError(f"already-banked source changed during discovery: {source}") from exc
            if entry.identity in entries and entries[entry.identity] != entry:
                raise ValueError(f"ambiguous source checkpoint aliases: {source}")
            entries[entry.identity] = entry
    return entries


def _destination_outside_sources(tune: Path, destination: Path) -> Path:
    """Resolve aliases before creating even the destination or lock file."""
    protected = [tune.resolve(strict=True)]
    for trial in tune.glob("train_trial_*"):
        if trial.is_dir():
            protected.append(trial.resolve())
            protected.extend(checkpoint.resolve()
                             for checkpoint in trial.glob("checkpoint_0*")
                             if checkpoint.is_dir())
    resolved = destination.resolve()
    if any(resolved.is_relative_to(root) for root in protected):
        raise ValueError(f"BANK_DIR must be outside source tune/trial/checkpoint roots: {destination}")
    return resolved


def _copy_checkpoint(source: Path, stage: Path) -> None:
    """Copy ``source`` into the stage ``stage``, its top-level trainer.pt LAST.

    Each file is read through an open handle, and on Linux an unlinked file stays readable while
    open, so when Ray prunes the source mid-copy, the file being copied is finished whole and
    every file after it fails to open. In listing order (hash order on ext4, where trainer.pt can
    come before most sidecars), that left a whole trainer.pt with sidecars missing: a copy that
    may hold the only copy of those weights, so it was pinned, a legacy slot for good, and the
    ranking trimmed an entry the policy keeps (follow-up review r3 of #1692, MINOR 1). With
    trainer.pt last, a copy cut by a prune, a kill or an error holds no trainer.pt or a shorter
    one, which _cut_copy shows, or it holds everything and verifies against the digests recorded
    before the copy started. copy2 is what copytree uses for each file; follow_symlinks=False
    never follows a link there, as symlinks=True never does for the rest."""
    top = os.fspath(source)
    shutil.copytree(source, stage, dirs_exist_ok=True, symlinks=True,
                    ignore=lambda directory, _names: ("trainer.pt",) if os.fspath(directory) == top else ())
    shutil.copy2(source / "trainer.pt", stage / "trainer.pt", follow_symlinks=False)


def _require_unchanged_new_source(entry: Entry) -> None:
    try:
        signature = _signature(entry.source)
    except FileNotFoundError as exc:
        raise TransientSourceError(f"new source disappeared during checkpoint copy: {entry.source}") from exc
    if signature != entry.signature:
        raise TransientSourceError(f"new source changed during checkpoint copy: {entry.source}")


def _source_holds_checkpoint(entry: Entry) -> bool:
    """Whether the source still holds trainer.pt as a regular file. An lstat error other than
    nothing being there (EIO, EACCES) is raised: whether it does cannot be determined."""
    mode = _lstat_mode(entry.source / "trainer.pt")
    return mode is not None and stat.S_ISREG(mode)


_BY_HAND = ("there is no supported way to publish or repair it by hand: to keep its bytes, move it "
            "OUT of BANK_DIR (never rename it to a bank_* name inside the bank)")


def _pin(path: Path, why: str) -> None:
    print(f"[bank] WARNING: keeping {path.name} as a pinned legacy slot (counts against KEEP): {why}; "
          f"{_BY_HAND}", file=sys.stderr, flush=True)


def _keep_unreadable(path: Path, why: str, unreadable: dict[str, str], *, failed: str = "read") -> None:
    """Record a bank dir that an I/O error kept this pass from reading (a dead pass's stage
    included), or (``failed="removed"``) an empty husk whose removal failed (see bank_once)."""
    unreadable[path.name] = why
    if path.name.startswith(_STAGE_PREFIX):  # a stage is published or removed, never trimmed
        unknown = "What it holds is unknown, so this pass neither publishes nor removes it, and counts"
    else:
        unknown = ("Whether it is a valid entry, and where it ranks, is unknown, so this pass never trims it "
                   "and counts")
    print(f"[bank] WARNING: keeping {path.name}, which could not be {failed}: {why}. {unknown} it as a KEEP "
          f"slot of unknown rank; the next pass tries to {'remove' if failed == 'removed' else 'read'} it again",
          file=sys.stderr, flush=True)


def _payload_key(stage: Path) -> list:
    """(path, size, mtime_ns, ctime_ns) per payload file. ctime cannot be set by hand, so a
    repair that restores a file's bytes AND its size and mtime still invalidates the cache."""
    return [[rel, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
            for rel, _path, st in _walk(stage) if not _metadata(rel)]


MATCH, MISMATCH, UNKNOWN = "match", "mismatch", "unknown"


def _write_reserved(directory: Path, name: str, text: str) -> None:
    """Write bank metadata ``name`` inside ``directory`` without following any link:
    a temp file created O_EXCL | O_NOFOLLOW (a stale temp, even a symlink, is
    unlinked first), then os.replace over the name, which replaces a link rather
    than writing through it. Callers check what is already at ``name``."""
    temp = directory / f"{name}.tmp-{os.getpid()}"
    if temp.is_symlink() or temp.exists():
        temp.unlink()
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temp, directory / name)


def _write_verdict(stage: Path, record: dict) -> None:
    """Cache a mismatch. An existing cache name that is not a regular file (a
    symlink or sidecar an older writer left) is not ours: it is left alone and
    nothing is cached."""
    try:
        if not stat.S_ISREG((stage / _VERDICT).lstat().st_mode):
            return
    except FileNotFoundError:
        pass
    _write_reserved(stage, _VERDICT, json.dumps(record))


def _verify(stage: Path, expected: dict | None, *, cache: bool = True,
            strict: bool = False) -> tuple[str, str]:
    """(MATCH | MISMATCH | UNKNOWN, why) for ``stage``'s payload against recorded digests.

    MISMATCH is only ever a PROVEN difference. Any error while reading (EIO, a
    permission, a file vanishing mid-hash, an unsupported file type) or anything
    that cannot be checked is UNKNOWN, which must never authorise a deletion.
    Only proven mismatches are cached, and only when ``cache`` is set.

    ``strict``: an OSError while listing or reading the payload is raised instead of read as
    UNKNOWN, so that stage_fate can tell a stage it could not read from one that cannot be
    verified whatever is read. (A failed read or write of the mismatch cache is still ignored.)
    """
    if expected is None:
        try:
            (stage / "trainer.pt").lstat()
        except FileNotFoundError:
            return MISMATCH, "no digests were recorded, but trainer.pt is gone"
        except OSError as exc:
            if strict:
                raise
            return UNKNOWN, f"could not check for trainer.pt ({exc})"
        return UNKNOWN, "no digests were recorded to verify its payload against"
    reserved = sorted(set(expected) & _NOT_PAYLOAD)
    if reserved:
        return UNKNOWN, f"its recorded payload holds names now reserved for bank metadata: {reserved}"
    try:
        key = _payload_key(stage)
        if cache:
            verdict = stage / _VERDICT
            try:
                if stat.S_ISREG(verdict.lstat().st_mode) and json.loads(verdict.read_text(encoding="utf-8")) == {
                        "key": key, "expected": expected, "match": False}:
                    return MISMATCH, "the same files already failed verification"
            except (OSError, ValueError):
                pass
        actual = _payload(stage)
    except (OSError, ValueError) as exc:
        if strict and isinstance(exc, OSError):
            raise
        return UNKNOWN, f"its payload could not be read to verify it ({exc})"
    if actual == expected:
        return MATCH, "its payload matches the recorded digests"
    if cache:
        try:
            _write_verdict(stage, {"key": key, "expected": expected, "match": False})
        except OSError:
            pass  # only a cache
    return MISMATCH, "its payload does not match the recorded digests"


INTACT, PARTIAL = "intact", "partial"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _recorded_state(path: Path, expected: dict | None, *, strict: bool = False) -> tuple[str, str]:
    """(INTACT | PARTIAL | UNKNOWN, why): is every RECORDED payload item present and unchanged?

    The evidence rule for any deletion of a committed copy:
    - PARTIAL needs POSITIVE evidence: a recorded item missing, or present with
      another type, size, link target or digest, found by a complete, error-free
      enumeration and error-free reads.
    - EXTRA files (anything not in the record: a stale temp, an editor file, a stray)
      are evidence of nothing; with every recorded item intact the copy is INTACT.
    - Any error, or nothing recorded to compare with, is UNKNOWN. The one exception:
      with no digests recorded, a missing trainer.pt is still positive evidence, since
      every complete copy has one.

    ``strict``: an OSError is raised instead of read as UNKNOWN, so that the caller can tell a
    copy it could not read from one that cannot be verified whatever is read.
    """
    if expected is None:
        try:
            (path / "trainer.pt").lstat()
        except FileNotFoundError:
            return PARTIAL, "no digests were recorded, and trainer.pt is gone"
        except OSError as exc:
            if strict:
                raise
            return UNKNOWN, f"could not check for trainer.pt ({exc})"
        return UNKNOWN, "no digests were recorded to verify its payload against"
    reserved = sorted(rel for rel in expected if _metadata(rel))
    if reserved:
        return UNKNOWN, f"its recorded payload holds names now reserved for bank metadata: {reserved}"
    try:
        listing = {rel: (item, st) for rel, item, st in _walk(path)}
    except OSError as exc:
        if strict:
            raise
        return UNKNOWN, f"its payload could not be listed ({exc})"
    damaged: list[str] = []
    try:
        for rel, want in sorted(expected.items()):
            if rel not in listing:
                damaged.append(f"{rel} (missing)")
                continue
            item, st = listing[rel]
            kind = want[0] if isinstance(want, list) and want else None
            if kind == "d":
                same = stat.S_ISDIR(st.st_mode)
            elif kind == "l":
                same = stat.S_ISLNK(st.st_mode) and os.readlink(item) == want[1]
            elif kind == "f":
                same = stat.S_ISREG(st.st_mode) and st.st_size == want[1] and _sha256(item) == want[2]
            else:
                return UNKNOWN, f"its record of {rel} is not understood"
            if not same:
                damaged.append(rel)
    except (OSError, IndexError) as exc:
        if strict and isinstance(exc, OSError):
            raise
        return UNKNOWN, f"its payload could not be read to verify it ({exc})"
    if damaged:
        return PARTIAL, "recorded payload missing or changed: " + ", ".join(damaged)
    return INTACT, "every recorded payload item is present and unchanged"


Memo = dict[Path, tuple[str, str]]  # a pass's entry verdicts, (state, why), under the bank lock


def _entry_verdict(path: Path, memo: Memo) -> tuple[str, str]:
    """(INTACT / PARTIAL / UNKNOWN, why) for a bank_* dir, by whichever marker it carries."""
    if path not in memo:
        verdict = (UNKNOWN, "it is not a plain bank_* directory")
        if path.name.startswith("bank_") and not path.is_symlink() and path.is_dir():
            for marker in (_PROVENANCE, _PENDING):
                if (path / marker).is_file() and not (path / marker).is_symlink():
                    read = _read_provenance(path / marker)
                    verdict = ((UNKNOWN, f"its {marker} does not validate or names another entry")
                               if read is None or read[0].name != path.name else _recorded_state(path, read[1]))
                    break
            else:
                verdict = _recorded_state(path, None)
        memo[path] = verdict
    return memo[path]


def _entry_state(path: Path, memo: Memo) -> str:
    return _entry_verdict(path, memo)[0]


def _has_digests(path: Path) -> bool:
    """Whether a committed entry's provenance records payload digests (every copy this
    daemon has made since #1640 does; an entry banked before it does not)."""
    read = _read_provenance(path / _PROVENANCE)
    return read is not None and read[1] is not None


def _bank_pass(path: Path) -> int:
    """The publishing pass a committed entry's provenance records (``bank_pass``: 1 + the highest
    among the MANAGED entries read when it was copied), or 0 for a copy made before it was
    recorded, or whose provenance cannot be read. Pinned, legacy and unreadable dirs are not
    counted, so a copy that was unreadable at a publication can number as high as that
    publication's copies; the next publication numbers higher than both."""
    provenance = path / _PROVENANCE
    try:
        mode = _lstat_mode(provenance)
        if mode is None or not stat.S_ISREG(mode):
            return 0
        value = json.loads(provenance.read_text(encoding="utf-8")).get("bank_pass")
    except (OSError, ValueError, AttributeError):
        return 0
    return value if type(value) is int and value > 0 else 0


def _deletion_allowed(destination: Path, victim: Path, need: int, memo: Memo) -> tuple[bool, str]:
    """THE LAST LINE, independent of every rule that chose ``victim``.

    Deleting something that is provably not an intact committed copy (a stage, a
    partly deleted entry) cannot lower the number of intact copies, so it is allowed.
    Deleting an INTACT or undeterminable entry is allowed only if at least ``need``
    OTHER entries are verified intact (provenance valid, every recorded digest
    matching) after it is gone.

    Cost: other entries are verified newest first (the ranking's order), stopping at
    ``need``, and the victim is hashed only when that count falls short. The answer is
    the same as checking everything: allowed iff the victim is PARTIAL or ``need``
    others are INTACT."""
    if not victim.name.startswith("bank_"):
        return True, "a stage holds no committed copy"
    if victim in memo and memo[victim][0] == PARTIAL:  # already proven (an interrupted trim)
        return True, "it is provably not an intact copy"
    others = []
    for other in destination.iterdir():
        entry = _managed(other) if other != victim else None
        if entry is not None:
            others.append((entry.source_mtime_ns, entry.identity, other))
    intact = 0
    unverified: list[str] = []
    for _clock, _identity, other in sorted(others, reverse=True):
        state, why = _entry_verdict(other, memo)
        if state == INTACT:
            intact += 1
            if intact >= need:
                return True, f"{intact} other verified-intact entries remain"
        else:
            unverified.append(f"{other.name} ({state}: {why})")
    if _entry_state(victim, memo) == PARTIAL:
        return True, "it is provably not an intact copy"
    because = (f"only {intact} other verified-intact entr{'y' if intact == 1 else 'ies'} would remain, "
               f"fewer than {need}")
    if unverified:
        because += "; entries not verified intact: " + "; ".join(unverified)
    return False, because


PUBLISH, REMOVE, PIN, UNREAD = "publish", "remove", "pin", "unread"


def stage_fate(stage: Path) -> tuple[str, Entry | None, str]:
    """What happens to an unpublished stage: (PUBLISH, entry, why) | (REMOVE, None, why) |
    (PIN, entry or None, why) | (UNREAD, entry or None, why).

    The ONE decision for a stage, used by a pass's own cleanup and by the next
    pass's recovery, always under the bank lock. Write order of a stage:
    _PENDING (metadata + the source's payload digests), the copy, the source
    check, os.replace(_PENDING -> _PROVENANCE), the rename to its entry name.
    Removal writes its intent (_REMOVAL) first and deletes it last, and renames _PROVENANCE
    back to _PENDING before deleting any payload (_remove_stage).

    PIN is for a stage that cannot be classified whatever is read. UNREAD is for one that an
    I/O error kept from being classified: its listing, a marker's lstat or read, the source's
    trainer.pt lstat, or the listing or hashing of its payload. It is never removed, published
    or pinned: bank_once counts it as a slot of unknown rank, like an unreadable bank dir, and
    the next pass classifies it again. Pinned, it was a legacy slot that lowered capacity, so
    the ranking trimmed an entry the policy keeps (review of #1692). The entry it is a copy of
    is given when its marker was read, else None.

    A stage that would be PIN but carries a removal intent naming it (_REMOVAL) is REMOVE: a
    removal this daemon started, under the last line, was cut short, so its payload is partly
    gone. Pinned, it was a legacy slot for good once its source was pruned (follow-up review of
    #1692, m1). Only PIN is overridden: a stage cut short before it lost any payload still
    verifies, and is classified as if no removal had started.

    An unverified (pending) copy of a pruned source is REMOVE when its trainer.pt shows that the
    copy was cut short, gone or shorter than recorded (_cut_copy): it holds no checkpoint, and
    pinned, it was a legacy slot for good (follow-up review r2 of #1692, pre-existing). One that
    does not match otherwise is PIN: with its trainer.pt whole, it may hold the only copy of those
    weights. A complete stage that does not verify is PIN whatever it holds: this daemon never
    damages one, short of a removal, which writes its intent first.
    """
    fate, record, why = _stage_fate(stage)
    return fate, None if record is None else record[0], why


Record = tuple[Entry, dict | None]  # a marker's provenance: the entry, and its payload digests or None


def _stage_fate(stage: Path) -> tuple[str, Record | None, str]:
    """stage_fate, with the marker's whole record in place of the entry: _recover_stages compares
    its digests with those of the copy that holds the entry's name."""
    try:
        names = {child.name for child in stage.iterdir()}
    except OSError as exc:
        return UNREAD, None, f"its contents could not be listed ({exc})"
    if all(_metadata(name) for name in names):
        return REMOVE, None, "it holds no checkpoint payload, only metadata"
    fate, record, why = _classify_stage(stage, names)
    if fate != PIN or _REMOVAL not in names:
        return fate, record, why
    try:
        started = _removal_started(stage)
    except OSError as exc:
        return UNREAD, record, f"{why}, and whether a removal of it was started could not be read ({exc})"
    if started:
        return REMOVE, None, f"a removal of it was cut short ({why})"
    return fate, record, why


def _removal_started(stage: Path) -> bool:
    """Whether ``stage`` carries a removal intent naming it. An OSError while checking or reading
    it is raised: an intent that cannot be read is not the same as no intent."""
    intent = stage / _REMOVAL
    mode = _lstat_mode(intent)
    if mode is None or not stat.S_ISREG(mode):
        return False
    try:
        data = json.loads(intent.read_text(encoding="utf-8"))
    except ValueError:  # its bytes were read, and they are not an intent
        return False
    if not isinstance(data, dict) or data.get("stage") != stage.name:
        return False
    version = data.get("stage_removal")
    return type(version) is int and version == 1


def _classify_stage(stage: Path, names: set[str]) -> tuple[str, Record | None, str]:
    """_stage_fate for a stage that holds payload, before a removal intent is considered."""
    if _PROVENANCE in names:
        try:
            read = _read_provenance(stage / _PROVENANCE, strict=True)
        except OSError as exc:
            return UNREAD, None, f"its completion marker could not be read ({exc})"
        if read is None:
            return PIN, None, "its completion marker does not validate"
        try:
            verdict, detail = _verify(stage, read[1], strict=True)
        except OSError as exc:
            return UNREAD, read, (f"it is marked as a complete copy of {read[0].source}, but its payload could "
                                  f"not be read to verify it ({exc})")
        if verdict != MATCH:
            return PIN, read, f"it is marked complete but {detail}"
        return PUBLISH, read, "a verified complete copy"
    try:
        read = _read_provenance(stage / _PENDING, strict=True) if _PENDING in names else None
    except OSError as exc:
        return UNREAD, None, f"its pending marker could not be read ({exc})"
    if read is None:
        return PIN, None, "it holds payload but no readable pending marker, so it cannot be verified"
    entry, expected = read
    try:
        if _source_holds_checkpoint(entry):
            return REMOVE, None, f"an unverified copy; {entry.source} still holds the checkpoint"
    except OSError as exc:
        return UNREAD, read, (f"an unverified copy; whether {entry.source} still holds the checkpoint "
                              f"could not be read ({exc})")
    try:
        cut, weights = _cut_copy(stage, expected)
    except OSError as exc:
        return UNREAD, read, (f"an unverified copy of pruned {entry.source}, whose trainer.pt could not be "
                              f"read to check it ({exc})")
    if cut:
        return REMOVE, None, (f"an unverified copy of pruned {entry.source} that was cut short: {weights}, "
                              "so it holds no checkpoint")
    try:
        verdict, detail = _verify(stage, expected, strict=True)
    except OSError as exc:
        return UNREAD, read, (f"an unverified copy of pruned {entry.source}, whose payload could not be "
                              f"read to verify it ({exc})")
    if verdict == MATCH:
        return PUBLISH, read, f"an unverified copy of pruned {entry.source} that matches its recorded digests"
    return PIN, read, f"an unverified copy of pruned {entry.source}: {detail}" + (f", but {weights}" if weights else "")


def _cut_copy(stage: Path, expected: dict | None) -> tuple[bool, str]:
    """(whether ``stage``'s trainer.pt shows, by ONE lstat, that its copy was cut short, what it
    shows, or "" for nothing worth saying).

    A pass copies trainer.pt last and front to back (_copy_checkpoint), so a copy cut before it
    finished trainer.pt holds none, or a regular file shorter than recorded, and a copy cut after
    is complete. A prune leaves no short trainer.pt: the copy reads it through an open handle,
    which keeps an unlinked file readable on Linux, so a prune while it is copied leaves it whole
    with every other file already there, and a prune before leaves none. Such a cut copy holds no checkpoint, and once its
    source is pruned it can never be published, so stage_fate removes it: pinned, it was a legacy
    slot for good (follow-up review r2 of #1692, pre-existing). Nothing else counts, since a cut
    never leaves it: not a trainer.pt of the recorded size with other bytes, or a longer one
    (damage after the copy, or a source that changed), nor a link or a dir there. A whole
    trainer.pt beside a missing sidecar is what a version that copied in listing order left when
    its source was pruned mid-copy (follow-up review r3 of #1692, MINOR 1), or damage. Each of
    these stays pinned: it may hold the only copy of those weights. With no digests recorded,
    only a missing trainer.pt counts. An OSError other than nothing being there is raised: what is
    there cannot be determined, which is never "it is gone"."""
    try:
        st = (stage / "trainer.pt").lstat()
    except FileNotFoundError:
        return True, "its trainer.pt is gone"
    want = None if expected is None else expected["trainer.pt"]  # _read_provenance: ["f", size, digest]
    if want is None or not stat.S_ISREG(st.st_mode) or len(want) < 2 or type(want[1]) is not int:
        return False, ""
    if st.st_size < want[1]:
        return True, f"its trainer.pt holds only {st.st_size} of the {want[1]} bytes recorded"
    if st.st_size == want[1]:
        return False, "its trainer.pt has its recorded size, so it may be the only copy of those weights"
    return False, ""


def _holds_verified_copy(target: Path, record: Record, memo: Memo) -> tuple[bool, str]:
    """Whether the committed entry ``target`` holds everything a stage with marker ``record``
    could: a copy of exactly that entry (the same provenance) that records the same payload
    digests, with every recorded payload item verified. The digests are compared because a
    source signature misses an identical-stat content change, so two copies of one entry could
    differ, and this is the only guard on the stage's deletion (the last line allows any stage).
    An OSError while reading ``target`` is raised: whether it does cannot be determined, which is
    never "it does not"."""
    entry, expected = record
    if _managed(target, strict=True) != entry:
        return False, "it is not a valid committed copy of the same checkpoint"
    read = _read_provenance(target / _PROVENANCE, strict=True)
    if read is None:  # it validated just above, under the lock
        return False, "its provenance does not validate"
    if expected is None or read[1] != expected:
        return False, "it records other payload digests than the stage does"
    memo[target] = _recorded_state(target, read[1], strict=True)
    state, why = memo[target]
    return state == INTACT, why


def _remove_stage(stage: Path) -> None:
    """Delete a stage so that an interruption never leaves one that looks complete, or one that
    is pinned for good.

    Order: the removal intent (naming this stage), the completion marker renamed to _PENDING,
    the payload, _PENDING, then the intent last, then the dir. A dir cut short anywhere in
    between no longer looks complete; once it has lost payload it no longer verifies either,
    and its intent makes the next pass finish the removal (stage_fate) instead of pinning it,
    a legacy slot that lowered capacity, for good (follow-up review of #1692, m1)."""
    intent = stage / _REMOVAL
    mode = _lstat_mode(intent)
    if mode is not None and not stat.S_ISREG(mode):
        _delete(intent)  # not ours (os.replace cannot replace a dir); the stage goes anyway
    _write_reserved(stage, _REMOVAL, json.dumps({"stage_removal": 1, "stage": stage.name}) + "\n")
    if (stage / _PROVENANCE).exists():
        os.replace(stage / _PROVENANCE, stage / _PENDING)  # invalidate the completion marker first
    for child in sorted(stage.iterdir()):
        if child.name not in (_PENDING, _REMOVAL):
            _delete(child)
    if (stage / _PENDING).exists():
        (stage / _PENDING).unlink()
    intent.unlink()  # the intent goes last
    stage.rmdir()


def _delete(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _publish_stage(stage: Path, entry: Entry, destination: Path) -> bool:
    target = destination / entry.name
    if target.exists() or target.is_symlink():
        return False
    _drop_metadata_files(stage)  # a stale mismatch cache from before a repair, stale temps
    if not (stage / _PROVENANCE).exists():
        os.replace(stage / _PENDING, stage / _PROVENANCE)  # verified against the recorded digests
    stage.rename(target)
    return True


def _trim_entry(path: Path, keep: int) -> None:
    """Trim a committed entry so that a kill at any point is recognisable and recoverable.

    Order: the trim intent (version 2, naming this entry and the KEEP it acted under),
    then the completion marker renamed to _PENDING, then trainer.pt, then the rest of the
    payload, then _PENDING, then the intent last, then the dir.

    trainer.pt goes first so that, under a version-2 intent, trainer.pt still being there
    proves the trim deleted nothing. That is the only evidence an entry without digests
    (banked before #1640) can give, so its interrupted trim is restored or finished
    instead of left as a pinned husk (_resolve_interrupted_trims). A kill between the
    intent's unlink and the rmdir (here or in _finish_trim) leaves an empty dir, which the
    next pass removes."""
    if (path / _TRIM).exists() or (path / _TRIM).is_symlink():
        # Any intent this daemon wrote was resolved before ranking, so this is a file
        # from before the name was reserved (possibly a link out of the bank). bank_once
        # pins such an entry before ranking; this refusal is the backstop.
        raise ValueError(f"{path.name} holds {_TRIM} that this daemon did not write; refusing to trim it "
                         "(nothing was changed or deleted)")
    _write_reserved(path, _TRIM, json.dumps({"trim_intent": 2, "entry": path.name, "keep": keep}) + "\n")
    os.replace(path / _PROVENANCE, path / _PENDING)
    if (path / "trainer.pt").exists() or (path / "trainer.pt").is_symlink():
        _delete(path / "trainer.pt")
    for child in sorted(path.iterdir()):
        if child.name not in (_PENDING, _TRIM):
            _delete(child)
    (path / _PENDING).unlink()
    (path / _TRIM).unlink()
    path.rmdir()


def _drop_metadata_files(path: Path) -> None:
    """Remove the mismatch cache, a stage removal's intent and any stale _write_reserved temps
    in ``path`` (owned by this code). A file or a link is unlinked (a link itself, never its
    target). A dir at one of these names, which this code never makes, is removed while empty:
    unlinked, it raised, so every pass that published the stage or restored the entry holding it
    exited 1 (follow-up review r2 of #1692, n2).

    A dir that holds anything is left as it is, with a WARNING: those files are in no record, so
    nothing shows that they are not someone's. Only a restored trim gets here with one (every name
    in such a dir counts as payload, so a stage holding one never verifies and is never
    published), and an entry's extra files are evidence of nothing, so the entry is restored with
    it. Raising stopped the daemon for good, though the same dir goes with the entry when a trim
    finishes or ranks it out, as every file in an entry does (follow-up review r3 of #1692, n2)."""
    for child in path.iterdir():
        if not (child.name in (_VERDICT, _REMOVAL) or _RESERVED_TEMP.fullmatch(child.name)):
            continue
        if not stat.S_ISDIR(child.lstat().st_mode):
            child.unlink()
        elif _is_empty_dir(child):
            child.rmdir()
        else:
            print(f"[bank] WARNING: left {child.name} in {path.name} as it is: a dir at a name reserved for "
                  "bank metadata, which this code never makes, holding files that are in no record; it "
                  f"is deleted only with {path.name}", file=sys.stderr, flush=True)


def _trim_intent(path: Path) -> int:
    """The version of a valid trim intent naming ``path`` (1, or 2 for a trim that deletes
    trainer.pt first), or 0 if there is none. An OSError while checking or reading it is
    raised: an intent that cannot be read is not the same as no intent."""
    intent = path / _TRIM
    mode = _lstat_mode(intent)
    if mode is None or not stat.S_ISREG(mode):
        return 0
    try:
        data = json.loads(intent.read_text(encoding="utf-8"))
    except ValueError:  # its bytes were read, and they are not an intent
        return 0
    if not isinstance(data, dict) or data.get("entry") != path.name:
        return 0
    version = data.get("trim_intent")
    return version if type(version) is int and version in (1, 2) else 0


def _is_empty_dir(path: Path) -> bool:
    """Whether the directory ``path`` lists nothing at all. An OSError is raised: emptiness
    that cannot be determined is never assumed, and neither is the opposite."""
    with os.scandir(path) as listing:
        return next(listing, None) is None


def _restore(path: Path, memo: Memo, why: str, expected: dict | None) -> None:
    """Undo an interrupted trim that deleted nothing: the marker renamed back, the intent last.

    Stale metadata files (the mismatch cache, a removal intent, _write_reserved temps) are
    dropped only when ``expected``, the entry's recorded digests, proves that none of them is
    payload: digests recorded, and no recorded name reserved for bank metadata. An entry banked
    before #1640 has no record, so a payload file of its own with a metadata name could not be
    told apart: it keeps every file, and a stale temp is an extra file, evidence of nothing."""
    if expected is not None and not any(_metadata(rel) for rel in expected):
        _drop_metadata_files(path)
    os.replace(path / _PENDING, path / _PROVENANCE)
    (path / _TRIM).unlink()
    memo.pop(path, None)
    print(f"[bank] restoring {path.name}: its trim was interrupted and {why}", flush=True)


def _resolve_interrupted_trims(destination: Path, keep: int = 1, memo: Memo | None = None, *,
                               unremoved: set[str] | None = None) -> dict[str, str]:
    """Restore or finish trims a dead pass started. Call ONLY while holding the bank lock.

    Only a ``bank_*`` dir carrying a trim intent that names it is touched:
    - its final marker is still there: the trim deleted nothing, so the intent is
      dropped and the entry is ranked again by this pass;
    - its payload still matches the digests in its pending marker: restored (marker
      renamed back), then ranked by this pass, which trims it again only if the
      CURRENT policy does;
    - it has no digests (banked before #1640), its intent is version 2 and its trainer.pt
      is still there: a version-2 trim deletes trainer.pt first, so nothing was deleted,
      and it is restored the same way (with trainer.pt gone it is PARTIAL, below);
    - nothing of its payload is left, or it PROVABLY differs from its digests (the
      trim already deleted some of it): the trim is finished, as the dead pass would have;
    - anything that cannot be determined whatever is read (a missing, invalid or foreign
      pending marker, no digests): pinned with a WARNING, never deleted, and tried again by
      the next pass;
    - anything an I/O error kept from being read (below): kept with a WARNING, never
      deleted, reported to bank_once, and tried again by the next pass.

    One case carries no intent: an EMPTY dir with an entry's exact name. A trim (and a
    finish) unlinks its intent and then rmdirs the dir, so a kill between the two leaves
    exactly that, which used to stay pinned for good, costing a KEEP slot and blocking its
    source's recopy (#1652 review m1). It holds nothing, so removing it loses nothing, and
    rmdir refuses a dir that is not empty; it still goes through the last line (PARTIAL:
    no trainer.pt). Anything else without an intent is left to classification, which pins it.

    Returns the bank_* dirs an I/O error kept from being determined (name -> why): the dir's
    lstat, its intent's lstat or read, the listing that decides whether it is an empty husk,
    an interrupted trim's listing, its markers' or its trainer.pt's lstat, the pending marker's
    read, or the hashing of its payload; and an empty husk whose rmdir failed, whose name is
    also added to ``unremoved`` when that set is given.
    Nothing is done to them, and bank_once counts them as unreadable, never as legacy slots.
    Read as "no intent", an unreadable intent made a partly trimmed entry look like an invalid
    one, a legacy slot that lowered capacity, so the ranking trimmed an intact entry the policy
    keeps; raised, it failed the pass before classification (follow-up review of #1652, m1).
    """
    memo = {} if memo is None else memo
    unreadable: dict[str, str] = {}
    for path in sorted(destination.iterdir()):
        if not path.name.startswith("bank_"):
            continue
        try:
            mode = _lstat_mode(path)
            is_dir = mode is not None and stat.S_ISDIR(mode)
            version = _trim_intent(path) if is_dir else 0
            empty = (is_dir and not version and _ENTRY_NAME.fullmatch(path.name) is not None
                     and _is_empty_dir(path))
        except OSError as exc:
            _keep_unreadable(path, f"whether it is an interrupted trim or an empty dir could not be "
                             f"determined ({exc})", unreadable)
            continue
        if empty:
            why = "it is empty, as a trim killed between deleting its intent and the dir leaves it"
            # The listing just made is the evidence (no trainer.pt, which every complete copy has),
            # memoised so the last line reads nothing more (follow-up review r2 of #1652, n1).
            memo[path] = (PARTIAL, "it is empty, so it holds no trainer.pt, which every complete copy has")
            try:
                if delete_under_invariant(destination, path, "empty", need=max(1, keep), memo=memo, why=why):
                    print(f"[bank] removing {path.name}: {why} (done)", flush=True)
            except OSError as exc:
                # Pinned, it was a legacy slot that lowered capacity, so this pass trimmed an entry
                # the policy keeps (follow-up review r3 of #1652, m1). After a failed rmdir what is
                # there is not known, so it is a slot of unknown rank, like a dir that cannot be read.
                _keep_unreadable(path, f"{why} ({exc})", unreadable, failed="removed")
                if unremoved is not None:
                    unremoved.add(path.name)
            continue
        if not version:
            continue
        try:
            marker = _lstat_mode(path / _PROVENANCE)
            committed = marker is not None and stat.S_ISREG(marker)
            left = set() if committed else {child.name for child in path.iterdir() if not _metadata(child.name)}
            read = _read_provenance(path / _PENDING, strict=True) if left else None
            # Strict, like every read here: read as "not a regular file", a one-off read error
            # left a restorable entry pinned, a legacy slot, so the ranking trimmed an entry the
            # policy keeps (follow-up review r2 of #1652, m1).
            weights = _lstat_mode(path / "trainer.pt") if left else None
        except OSError as exc:
            _keep_unreadable(path, f"its trim was interrupted, and its contents or pending marker could not "
                             f"be read ({exc})", unreadable)
            continue
        if committed:
            (path / _TRIM).unlink()
            print(f"[bank] restoring {path.name}: its trim was interrupted before deleting anything", flush=True)
            continue
        if left:
            if read is None or read[0].name != path.name:
                _pin(path, "its trim was interrupted and its pending marker is missing, unreadable or names "
                     "another entry, so whether its payload is intact cannot be determined")
                continue
            if read[1] is None and version >= 2 and weights is not None and stat.S_ISREG(weights):
                _restore(path, memo, "its trainer.pt, which a trim deletes first, is still there, so nothing "
                         "was deleted", read[1])
                continue
            # Re-hashed, never read from the mismatch cache: this verdict can delete.
            try:
                state, detail = _recorded_state(path, read[1], strict=True)
            except OSError as exc:
                _keep_unreadable(path, f"its trim was interrupted, and its payload could not be read to verify "
                                 f"it ({exc})", unreadable)
                continue
            memo[path] = (state, detail)
            if state == INTACT:
                _restore(path, memo, "its payload is intact", read[1])
                continue
            if state != PARTIAL:
                _pin(path, f"its trim was interrupted and {detail}; retried on the next pass")
                continue
            why = f"its payload was already partly deleted ({detail})"
        else:
            why = "nothing of its payload is left"
            # As for an empty dir: the complete listing above found no trainer.pt, positive evidence
            # whatever its markers say, so nothing more is read outside the try above.
            memo[path] = (PARTIAL, "it holds no trainer.pt, which every complete copy has")
        if delete_under_invariant(destination, path, "finish", need=max(1, keep), memo=memo, why=why):
            print(f"[bank] finishing an interrupted trim of {path.name}: {why} (done)", flush=True)
    return unreadable


def _finish_trim(path: Path) -> None:
    for child in sorted(path.iterdir()):
        if child.name not in (_PENDING, _TRIM):
            _delete(child)
    if (path / _PENDING).exists():
        (path / _PENDING).unlink()
    (path / _TRIM).unlink()
    path.rmdir()


def delete_under_invariant(destination: Path, victim: Path, kind: str, *, need: int, memo: Memo,
                           why: str, keep: int | None = None) -> bool:
    """EVERY deletion of a stage or entry dir goes through here (kind: stage / trim /
    finish / empty). The last-line invariant is consulted first; a refusal pins the victim
    with a WARNING and deletes nothing."""
    allowed, because = _deletion_allowed(destination, victim, need, memo)
    if not allowed:
        _pin(victim, f"NOT deleted ({kind}: {why}) by the last-line invariant: {because}")
        return False
    if kind == "stage":
        _remove_stage(victim)
    elif kind == "trim":
        assert keep is not None
        _trim_entry(victim, keep)
    elif kind == "finish":
        _finish_trim(victim)
    elif kind == "empty":
        victim.rmdir()  # the OS refuses a dir that is not empty
    else:
        raise ValueError(f"unknown deletion kind {kind!r}")
    memo.pop(victim, None)
    return True


def _recover_stages(destination: Path, keep: int = 1, memo: Memo | None = None) -> dict[str, str]:
    """Resolve stage dirs a dead pass left behind. Call ONLY while holding the bank lock.

    A pass creates, publishes and cleans up its stages while it holds the
    exclusive bank lock, so a stage seen under the lock has no live owner: the
    pass was killed (SIGKILL, OOM) or crashed before its cleanup. Left alone
    it counted as a legacy entry, lowering KEEP capacity for good.

    A stage that its fate neither publishes nor removes (a verified one whose entry name is
    taken, or a PIN one whose marker was read) is removed when that name holds a verified copy
    of the same checkpoint recording the same payload digests (_holds_verified_copy): it holds
    nothing that copy does not. Pinned, it was a legacy slot for good. Such a copy exists when a
    pass published one from the source while the stage could not be read (review of #1692); a
    removal of that stage cut short leaves it PIN, not verified (follow-up review of #1692, m1).

    Returns the stages an I/O error kept from being classified (name -> why): stage_fate's
    UNREAD, a failed lstat of the stage, or a failed read of the copy that holds its entry
    name. Nothing is done to them, and bank_once counts them as unreadable, never as legacy
    slots (review of #1692). Their sources are copied as usual (see bank_once).
    """
    memo = {} if memo is None else memo
    unreadable: dict[str, str] = {}
    for path in sorted(destination.iterdir()):
        if _STAGE_NAME.fullmatch(path.name) is None:
            continue
        try:
            mode = _lstat_mode(path)
        except OSError as exc:
            _keep_unreadable(path, f"whether it is a plain directory could not be determined ({exc})", unreadable)
            continue
        if mode is None or not stat.S_ISDIR(mode):
            raise ValueError(f"reserved stage name is not a plain directory: {path}")
        fate, record, why = _stage_fate(path)
        if fate == UNREAD:
            _keep_unreadable(path, why, unreadable)
            continue
        if fate == REMOVE:
            if delete_under_invariant(destination, path, "stage", need=max(1, keep), memo=memo, why=why):
                print(f"[bank] removing orphaned stage {path.name}: {why} (done)", flush=True)
            continue
        if fate == PUBLISH:
            assert record is not None
            if _publish_stage(path, record[0], destination):
                print(f"[bank] finished publishing a dead pass's stage {path.name} -> {record[0].name}: {why}",
                      flush=True)
                continue
        if record is None:  # PIN, and its marker was not read
            _pin(path, why)
            continue
        name = record[0].name  # PUBLISH, its entry name taken; or PIN
        try:
            same, detail = _holds_verified_copy(destination / name, record, memo)
        except OSError as exc:
            _keep_unreadable(path, f"{why}, and whether {name}, its entry name, holds a verified copy of it "
                             f"could not be read ({exc})", unreadable)
            continue
        if not same:
            _pin(path, why if fate == PIN else f"{why}, but its entry name {name} is already taken ({detail})")
        elif delete_under_invariant(destination, path, "stage", need=max(1, keep), memo=memo,
                                    why=f"{why}, and {name} already holds a verified copy of it"):
            print(f"[bank] removing stage {path.name}: {why}, and {name} already holds a verified copy of it "
                  "(done)", flush=True)
    return unreadable


def bank_once(tune: Path, destination: Path, *, every: int, keep: int) -> None:
    """Rank before copying; trim only format/provenance-validated bank entries."""
    if every <= 0 or keep <= 0:
        raise ValueError("EVERY and KEEP must be positive integers")
    if not tune.is_dir():
        raise ValueError(f"no tune dir at {tune}")
    destination = _destination_outside_sources(tune, destination)
    destination.mkdir(parents=True, exist_ok=True)
    # All cooperating new writers serialize discovery, publication and trim.
    # Old versions ignore this lock and must not run against the same bank.
    lock = destination / ".bank.lock"
    if lock.exists() and not stat.S_ISREG(lock.lstat().st_mode):
        raise ValueError("reserved .bank.lock must be a regular file")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("reserved .bank.lock must be a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.fstat(fd).st_size:
            raise ValueError("nonempty reserved .bank.lock; refusing to treat it as bank control state")
        memo: Memo = {}  # entry verdicts for this pass, under the lock
        # Dirs an I/O error kept from being classified, read or removed: name -> why (see
        # `publish_capacity` below): dead passes' stages, then bank_* dirs. `unremoved`: the
        # empty husks among the bank_* dirs whose rmdir failed.
        unremoved: set[str] = set()
        unreadable = _recover_stages(destination, keep, memo)
        unreadable.update(_resolve_interrupted_trims(destination, keep, memo, unremoved=unremoved))
        managed: dict[str, Entry] = {}
        pinned: dict[str, Entry] = {}  # valid entries that are never trimmed (and never recopied)
        legacy: list[Path] = []
        for path in destination.iterdir():
            if path.name == ".bank.lock" or path.name in unreadable:
                continue
            try:
                entry = _managed(path, strict=True)
                foreign_intent = entry is not None and _lstat_mode(path / _TRIM) is not None
            except OSError as exc:
                _keep_unreadable(path, str(exc), unreadable)
                continue
            if entry is None:
                if path.name.startswith("bank_"):
                    # Not a trim this daemon started (those were resolved above), so not removed.
                    print(f"[bank] WARNING: {path.name} has a bank entry's name but is not a valid entry; "
                          f"pinned as legacy (counts against KEEP); {_BY_HAND}", file=sys.stderr, flush=True)
                legacy.append(path)
            elif foreign_intent:
                # Every intent this daemon wrote was resolved above, so this predates the name's
                # reservation (possibly a link out of the bank). A trim would have to write over
                # it, so the entry is pinned, never trimmed, and the pass goes on.
                _pin(path, f"it holds a {_TRIM} that this daemon did not write, so it is never trimmed")
                legacy.append(path)
                pinned[entry.identity] = entry
            else:
                managed[entry.identity] = entry
        capacity = keep - len(legacy)
        if capacity <= 0:
            raise ValueError(
                f"{len(legacy)} unidentified legacy entries consume KEEP={keep}; "
                "no capacity for managed copies (existing bank may be over budget). "
                "Legacy entries were not validated, migrated or deleted; choose BANK_DIR "
                "or explicitly resolve the legacy bank."
            )
        # An unreadable dir (#1652 review m4 and its follow-up M1; here that includes an empty husk
        # whose rmdir failed, after which what is there is not known: follow-up review r3, m1; and a
        # dead pass's stage that an I/O error kept from being classified, which may be a complete
        # copy of any source: review of #1692) may be a valid entry of any rank, or not a valid
        # entry at all (a legacy slot). Counted as a legacy slot, it lowered capacity, so the
        # ranking trimmed an entry the policy keeps;
        # pausing the pass instead stopped banking for good while a read or removal error
        # persisted. So it is a slot of unknown rank:
        # - never trimmed, and never a witness of the last line unless it verifies;
        # - it holds a slot for PUBLICATION: a new copy is published only if it ranks in the top
        #   `publish_capacity` = capacity - (unreadable dirs), so it is selected whatever they are;
        # - TRIMMING ranks managed and just-published entries against `capacity`, the dirs counted
        #   as nothing: an entry ranked out without them is ranked out whatever they turn out to be
        #   (a newer entry only pushes it further down; an older one changes nothing; an invalid one
        #   lowers capacity). With nothing unreadable, both are the old ranking.
        # So banking goes on, nothing the policy keeps is trimmed, and the bank holds at most one
        # extra entry per unreadable dir. A pass that could publish nothing at all fails loudly.
        publish_capacity = capacity - len(unreadable)
        if unreadable:
            print(f"[bank] WARNING: {len(unreadable)} bank dir{'' if len(unreadable) == 1 else 's'} could not be "
                  f"read or removed ({', '.join(sorted(unreadable))}): kept, never trimmed, and each counted as a KEEP slot "
                  f"of unknown rank, so this pass publishes into at most {max(0, publish_capacity)} of {capacity} "
                  "slots", file=sys.stderr, flush=True)
        if publish_capacity <= 0:
            raise ValueError(
                f"{len(unreadable)} bank dir{'' if len(unreadable) == 1 else 's'} that could not be read or removed "
                f"and {len(legacy)} legacy entries leave no slot to publish into under KEEP={keep}, so this pass "
                "stops here: it copies no new checkpoint and trims no ranked-out entry (recovery of a dead "
                "pass's stages and trims, logged above, may already have run). Fix the read or removal errors "
                "above (or move those dirs OUT of BANK_DIR) and restart"
            )
        need = min(_LAST_LINE_FLOOR, capacity)  # the last line's floor for a trim
        new: dict[str, Entry] = {}
        # An unreadable dir with an entry's exact name was published for that source, so the
        # source is not new: read as new, a source of it that lost trainer.pt made every pass
        # exit 75, retried without a word (follow-up review r2 of #1652, n2).
        # An empty husk whose rmdir failed is left out: it was listed empty, so it holds no copy,
        # and its source reads as after a clean removal (skipped below while complete, since
        # the husk holds its name; new, so exit 75, while it has no trainer.pt). Read as banked,
        # that source made the pass exit 1 and stopped the daemon (follow-up review r4 of
        # #1652, n1). Either way nothing is published or trimmed for it.
        # An unread stage has no entry name, so it adds nothing here, and a source it may be a
        # copy of is copied as if it were not there. The stage holds a slot of unknown rank, so
        # that is at most one extra copy, and once the stage reads, the copy holding its entry
        # name removes it (_recover_stages). Skipped while the stage stayed unread, that source
        # was never copied under a lasting read error, and once Ray pruned it the checkpoint
        # existed only in a stage that could not be read (follow-up review of #1692, m2).
        named = (_ENTRY_NAME.fullmatch(name) for name in unreadable if name not in unremoved)
        known = {*managed, *pinned, *(match[1] for match in named if match is not None)}
        for identity, entry in _sources(tune, every, known).items():
            previous = managed.get(identity, pinned.get(identity))
            if previous is not None and previous != entry:
                raise ValueError(f"source signature/provenance changed for already banked {entry.source}; "
                                 "immutable checkpoint-location contract violated")
            if previous is None and entry.name in unreadable:
                continue  # it may already be this source's copy; the next pass that can read it decides
            if previous is None and ((destination / entry.name).exists() or (destination / entry.name).is_symlink()):
                raise ValueError(f"untrusted existing bank entry blocks {entry.name}")
            if previous is None:
                new[identity] = entry

        def ranked(entries: list[Entry]) -> list[Entry]:
            return sorted(entries, key=lambda e: (e.source_mtime_ns, e.identity), reverse=True)

        # The growth bound (_UNVERIFIABLE_COPIES). Over KEEP, a bank holds only refused trims:
        # at most `need` INTACT entries (refused only while fewer than that many others
        # verify), the digest-less entries banked before #1640 (a fixed set of D; none is
        # ever added), and UNKNOWN copies, which stop accumulating because a pass fails once
        # none of the most recently published copies verifies and one cannot be read. So a bank
        # holds at most about KEEP + D + need + the copies of the last one or two publishing
        # passes. Measured with one new checkpoint per pass: KEEP + 1 when reads stop verifying
        # in a healthy bank; 2 more than was already over budget for a digest-less bank whose
        # reads fail (it fails after two publishing passes); KEEP + 2 when the only copy that
        # verifies has a source clock ahead of the later ones; and KEEP + D (2 x KEEP for a full
        # pre-#1640 bank) when every new copy is damaged, since the KEEP newest (damaged)
        # copies are kept and nothing verifies to trim the D. Never more than that, plus one per
        # unreadable dir (see `publish_capacity`).
        # This only evaluates the last line; nothing is deleted here.
        stuck = [e.name for e in ranked(list(managed.values()))[capacity:]
                 if not _deletion_allowed(destination, destination / e.name, need, memo)[0]]
        if stuck:
            # Most recently published first; within one pass (and among copies made before
            # bank_pass was recorded), the ranking's order.
            copies = sorted((e for e in managed.values() if _has_digests(destination / e.name)),
                            key=lambda e: (_bank_pass(destination / e.name), e.source_mtime_ns, e.identity),
                            reverse=True)
            verdicts = [(e.name, *_entry_verdict(destination / e.name, memo)) for e in copies[:_UNVERIFIABLE_COPIES]]
            states = {state for _, state, _ in verdicts}
            if len(verdicts) == _UNVERIFIABLE_COPIES and INTACT not in states and UNKNOWN in states:
                raise ValueError(
                    f"{len(stuck)} entr{'y' if len(stuck) == 1 else 'ies'} already over KEEP cannot be trimmed "
                    f"({', '.join(stuck)}), and none of the {_UNVERIFIABLE_COPIES} most recently published copies "
                    f"verifies: {'; '.join(f'{name} ({why})' for name, _, why in verdicts)}. More copies would "
                    "only pile up unverified, so this pass stops here: it copies no new checkpoint and trims no "
                    "ranked-out entry (recovery of a dead pass's stages and trims, logged above, may already have "
                    "run). Check the bank's storage, then restart"
                )
        candidates = {**managed, **new}  # Retain provenance even after source pruning.
        selected = ranked(list(candidates.values()))[:publish_capacity]
        staged: list[tuple[Path, Entry]] = []
        published: list[Entry] = []
        # This pass's number, recorded in every copy it makes (see _bank_pass): later than all.
        bank_pass = 1 + max((_bank_pass(destination / e.name) for e in managed.values()), default=0)
        try:
            # Stage only ranked winners. A failed copy cannot trigger eviction.
            for entry in selected:
                if entry.identity in managed:
                    continue
                try:
                    payload = _payload(entry.source)
                except FileNotFoundError as exc:
                    raise TransientSourceError(f"new source disappeared before checkpoint copy: {entry.source}") from exc
                temp = Path(tempfile.mkdtemp(prefix=_STAGE_PREFIX, dir=destination))
                staged.append((temp, entry))
                (temp / _PENDING).write_text(json.dumps({**entry.metadata(), "payload": payload,
                                                         "bank_pass": bank_pass}, sort_keys=True)
                                             + "\n", encoding="utf-8")
                try:
                    _copy_checkpoint(entry.source, temp)
                except OSError:
                    # Do not turn arbitrary destination/permission errors into
                    # retries. Only a proven source change is transient here.
                    _require_unchanged_new_source(entry)
                    raise
                _require_unchanged_new_source(entry)
                os.replace(temp / _PENDING, temp / _PROVENANCE)  # last write: the copy is complete
            for temp, entry in staged:
                target = destination / entry.name
                if target.exists() or target.is_symlink():
                    raise ValueError(f"bank target appeared during publication: {target}")
                temp.rename(target)
                published.append(entry)
                print(f"[bank] banked checkpoint_{entry.index:06d} from {entry.source} -> {target.name}", flush=True)
            refused = []
            # Ranked after publishing, against `capacity` with the unreadable dirs counted as nothing.
            kept = {entry.identity for entry in ranked([*managed.values(), *published])[:capacity]}
            for identity, entry in managed.items():
                if identity not in kept:
                    print(f"[bank] trimming managed {entry.name}", flush=True)
                    if not delete_under_invariant(destination, destination / entry.name, "trim",
                                                  need=need, memo=memo,
                                                  why="ranked out by KEEP", keep=keep):
                        refused.append(entry.name)
            if refused:
                # A refusal slows trimming down; it does not stop banking. The entries stay
                # (over KEEP) and every pass tries again until the last line allows it.
                print(f"[bank] WARNING: global KEEP not realized this pass: the last-line invariant kept "
                      f"{', '.join(refused)} (see the WARNINGs above); nothing was deleted for them, and "
                      "the next pass tries again", file=sys.stderr, flush=True)
            # No claim that failures/temporary staging also obey this final cap.
            if len(list(destination.iterdir())) - 1 > keep + len(refused) + len(unreadable):
                raise ValueError("bank contents changed concurrently; global KEEP was not realized")
        except BaseException:
            if published:
                print("[bank] ERROR: pass failed after publishing valid copies; "
                      "copies retained, global KEEP not confirmed; no rollback", file=sys.stderr)
            raise
        finally:
            for temp, _entry in staged:
                if not temp.exists():
                    continue
                fate, _fate_entry, why = stage_fate(temp)
                if fate == REMOVE:
                    delete_under_invariant(destination, temp, "stage", need=max(1, keep), memo={}, why=why)
                elif fate == PUBLISH:
                    print(f"[bank] left {temp.name} for the next pass to publish: {why}", file=sys.stderr, flush=True)
                elif fate == UNREAD:
                    print(f"[bank] WARNING: left {temp.name} for the next pass to classify: {why}", file=sys.stderr,
                          flush=True)
                else:
                    _pin(temp, why)
    finally:
        os.close(fd)


def _terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--every", type=int, required=True)
    parser.add_argument("--keep", type=int, required=True)
    args = parser.parse_args()
    # SIGTERM's default action ends the process without running `finally`, so
    # a stopped daemon left its stage dir behind. As an exception it unwinds
    # through bank_once's cleanup instead; SIGKILL is covered by the sweep.
    signal.signal(signal.SIGTERM, _terminate)
    try:
        bank_once(args.tune_dir, args.destination, every=args.every, keep=args.keep)
    except TransientSourceError as exc:
        # bank_once's finally blocks must finish successfully to reach this.
        print(f"[bank] TEMPORARY SOURCE: {exc}; no new copies published", file=sys.stderr)
        raise SystemExit(75) from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[bank] ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
