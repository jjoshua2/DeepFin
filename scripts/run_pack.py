"""Pack the generations of a long line to an external drive, and thin its sealed links (scripts/run_chain.py).

A generation is 0.58 GB in 13,000 to 14,000 files, or in about 2,900 [calculated] when its pin writes a small field of a shard as one chunk
(#2262). 13 MB of it is all that later runs ever read of an old one. This program packs each
generation, in full, while its files are still in memory, and deletes the rest of them here once nothing can ask for them.

  packed        one tar a generation, written straight to the drive when the next generation is sealed. Every file is checked against the
                *sealed* digests of the generation's manifests as it is read here, and again as it is read back from the drive.
  read again    three hours later at the least, with the file's pages dropped from memory first: an early word on a tar that is not whole,
                while the generation still is.
  first thinning   of a link that is verified, once the next link has its copy of the lineage: the large files of all generations
                but the last two. Every resume and verify of the next link reads those two again.
  second thinning  once the next link is sealed AND verified: the last two, and the link's own copy of the lineage. The averaged nets of
                the last sixteen generations stay, about 1 GB a link: a reading plays four, and a later one may take eight, every second one.

Nothing is deleted before the file ``--allow`` lies there with a line in it, which a person writes. It is asked for before every single file.
Right before a generation's files go, its tar is read in full from the drive once more, also when a deletion that was broken off goes on.
A copy of the lineage goes only when each of its files is the same as the original: in the folder of the link that made it, or in
that one's tar, which is then read in full; or in the fork's folder, whose last generation must be whole as it was sealed.

Every net that a reading of the line plays or has played stays: a link's last four in its own folder, and the fork's four in the fork's,
which is no link and never deleted from. So do the readings' cells, which lie in no link.

What stays: every manifest, receipt, statistics file, game record, start list, presentation ledger and row header. After the second
thinning a ``verify`` of that link needs ``restore --run-name`` first. It puts back everything that was thinned in the link and in the one
before it, which that ``verify`` reads too: about 70 GB for each.

Deleting keeps a journal: ``thin-<what>.json`` with the list and its grounds, then the files go, then it is named ``thinned-<what>.json``.
A list that still has its first name is finished at the next start. What is thinned once is not looked at again, also after ``restore``:
to have it thinned again, take its ``thinned-<what>.json`` away. Only after that ``restore`` ended without an error: of a copy of the
lineage, this file is the only list of what belongs to it.

A tar that is missing or not whole ends the program, and nothing of its generation goes. While the generation is whole here, take its book
``<line>-<g>.json`` and ``names/<line>-<g>.json`` out of B: it is packed anew. A link's last generation may be thinned here while the
next link's copy still has all of it: then put the missing files back from there first.

The drive must be there: its mount must be of the type ``--fstype``, and the file DRIVE-ID in the archive must hold the id that was given
to it, before every write, read and deletion. A request that fails for want of memory or with an I/O error is made again from the same
place, for a minute; then this program waits and says so, and begins that tar again. A tar gets its name only when all of it was synced
and read back. A write to a drive that went away may hang. So this is a process of its own, holds no lock of the line, and nothing waits
for it.

Packing, deletions and second readings take turns, one generation each, so a drive that is full stops the packing alone. All of it works
only while the line does not suffer: when the last five jobs took 3 % longer than the link's median, it pauses for five jobs, and then
works for at least five before it judges again. So a line that grows slower by itself delays the packing and never ends it. It also pauses
while ``<NAME>-HOLD`` lies beside the links.

    python scripts/run_pack.py ACTION --links DIR --name LL --archive A --books B --verified V [--allow FILE] [--fstype 9p]
        id          once: writes DRIVE-ID on the drive and in B
        once        does the next piece of work, prints it; exit 0 when there was one, 3 when there is none now
        keep        the same for ever, and says what it does
        status      what is packed, read again, thinned
        restore --run-name R                    puts back what was thinned in the link R and in the link before it
        restore --run-name R --generation G     one generation of R, its own or one of its copy of the lineage

``--rows-from G``: the training rows of generation G and later stay when their generation is thinned, because another run still reads them. To let
them go afterwards, take the ``thinned-<line>-<g>.json`` of these generations out of B and start it without the option.

A line that goes on under another table has two names: ``--name LL,LM``, in the order of the alphabet, with the archive and the books of the first.

``B`` holds this disk's own list of every pack; ``V`` the results of ``verify``, <link>.json. CPU only; run it with ``nice``. (An I/O
priority does nothing where the disks use the scheduler ``none``.)
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import fcntl
import hashlib
import io
import json
import mmap
import os
import secrets
import statistics
import sys
import tarfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_chain
from scripts.tied_prepare import check, files, read, sha, tree

T = TypeVar("T")
HOURS_BETWEEN_READS = 3
SLOWER, LAST_JOBS = 1.03, 5
NETS_KEPT = 16  # the averaged nets of a link's last generations: a reading's four, or eight of every second generation
BLOCK = 1 << 20
PIECE = 128 << 10  # one request to the drive. Each needs contiguous memory of the kernel, and after days of work the large pieces are rare
PAUSES_S = (0.5, 1, 2, 4, 8, 16, 30)  # before a request that failed is made again
PASSING = {errno.ENOMEM, errno.EIO}
WAITS = "waits: the drive: "


class DriveGone(Exception):
    """The archive's drive is not mounted, or is another one, or goes on failing. Nothing was written, trusted or deleted on its word."""


# ── What stays of an old generation ────────────────────────────────────────


def stays(rel: str) -> bool:
    """Whether a file of a generation belongs to the 13 MB that every later copy of the lineage holds (vm_checks.inventory)."""
    folder, _, name = rel.rpartition("/")
    if rel == "phase.json":
        return True
    if folder == "collect/shards":
        return name.endswith(".meta.npz")
    return rel in {"collect/manifest.json", "collect/stats.json", "collect/games.jsonl", "collect/starts.txt",
                   "train/manifest.json", "train/metrics.json", "train/presented.npz"}


def sealed_digests(gen: Path) -> dict[str, Any]:
    """The digests that the generation's receipt vouches for: the receipt's own file, then by path, a folder's as a tree."""
    phase = read(gen / "phase.json")
    out: dict[str, Any] = {}
    for stage in ("collect", "train"):
        manifest = gen / stage / "manifest.json"
        check(sha(manifest) == phase[f"{stage}_sha"], f"{gen.name}: the receipt does not name this {stage} manifest")
        out[f"{stage}/manifest.json"] = phase[f"{stage}_sha"]
        for ref in read(manifest)["outputs"].values():
            out[str(Path(ref["path"]).relative_to(gen))] = ref["sha256"]
    return out


def agrees(gen: str, sealed: dict[str, Any], digests: dict[str, str]) -> None:
    """Every sealed file and folder is there with its sealed digest. ``digests``: path in the generation -> digest."""
    for name, digest in sealed.items():
        inside = {k[len(name) + 1:]: x for k, x in digests.items() if k.startswith(name + "/")}
        found = tree(inside) if inside else digests.get(name)
        check(found == digest, f"{gen}: {name} is not as it was sealed")


# ── The drive ──────────────────────────────────────────────────────────────


class Drive:
    def __init__(self, archive: Path, books: Path, fstype: str, mounts: Path = Path("/proc/mounts")) -> None:
        self.archive, self.books, self.fstype, self.mounts = archive, books, fstype, mounts

    def mount(self) -> tuple[str, str]:
        """(mount point, type) under which the archive lies."""
        rows = [x.split()[1:3] for x in self.mounts.read_text().splitlines()]
        inside = [(p, t) for p, t in ((p.replace("\\040", " "), t) for p, t in rows) if self.archive == Path(p) or self.archive.is_relative_to(p)]
        return max(reversed(inside), key=lambda x: len(x[0]), default=("/", "none"))  # of two on one point the later one is seen

    def there(self) -> None:
        """A mount that is gone leaves a plain folder on this disk, which takes files and gives them back."""
        point, kind = self.mount()
        if kind != self.fstype or point == "/":
            raise DriveGone(f"{self.archive} lies on {point} ({kind}), not on a mount of type {self.fstype}")
        if self.archive.resolve() != self.archive:
            raise DriveGone(f"{self.archive} leads through a link to {self.archive.resolve()}")
        try:
            same = (self.archive / "DRIVE-ID").read_text() == (self.books / "DRIVE-ID").read_text()
        except OSError as exc:
            raise DriveGone(f"the drive's id cannot be read: {exc}") from exc
        if not same:
            raise DriveGone("this is another drive: DRIVE-ID differs")

    def mark(self) -> None:
        point, kind = self.mount()
        if kind != self.fstype or point == "/":
            raise DriveGone(f"{self.archive} lies on {point} ({kind})")
        self.archive.mkdir(parents=True, exist_ok=True)
        name = secrets.token_hex(16) + "\n"
        for folder in (self.books, self.archive):
            with (folder / "DRIVE-ID").open("x") as f:
                f.write(name)
                f.flush()
                os.fsync(f.fileno())


def patiently(name: str, request: Callable[[], T], pauses: tuple[float, ...] | None = None) -> T:
    """One request to the drive. ENOMEM and EIO may pass, so the same request is made again after each pause, and then the drive counts as
    gone. So it does at once with every other error but a missing file, which is no matter of waiting."""
    for pause in (*(PAUSES_S if pauses is None else pauses), None):
        try:
            return request()
        except FileNotFoundError:
            raise
        except OSError as exc:
            if pause is None or exc.errno not in PASSING:
                raise DriveGone(f"{name}: {exc.strerror}") from exc
        time.sleep(pause)
    raise AssertionError


class OnDrive:
    """A file on the drive, read or written in pieces at offsets of its own, so that a piece that failed is asked for again and never
    skipped or doubled. It hashes what passes through."""

    def __init__(self, path: Path, new: bool = False) -> None:
        self.name, self.h, self.n, self.gone = path.name, hashlib.sha256(), 0, False
        self.fd = self.ask(lambda: os.open(path, (os.O_RDWR | os.O_CREAT | os.O_TRUNC if new else os.O_RDONLY) | os.O_CLOEXEC, 0o644))

    def ask(self, request: Callable[[], T], pauses: tuple[float, ...] | None = None) -> T:
        try:
            return patiently(self.name, request, () if self.gone else pauses)
        except DriveGone:
            self.gone = True  # a tar that is closed after an error writes its last piece: no second round of pauses for it
            raise

    def write(self, data: bytes) -> int:
        rest = memoryview(data)
        while rest:
            done = self.ask(lambda rest=rest: os.pwrite(self.fd, rest[:PIECE], self.n))
            self.h.update(rest[:done])
            self.n, rest = self.n + done, rest[done:]
        return len(data)

    def read(self, n: int) -> bytes:
        data = self.ask(lambda: os.pread(self.fd, min(n, PIECE), self.n))
        self.h.update(data)
        self.n += len(data)
        return data

    def sync(self) -> None:
        """Once only: a second try says that all is well, also when the first one lost what was to be written."""
        self.ask(lambda: os.fsync(self.fd), ())
        check(os.fstat(self.fd).st_size == self.n, f"{self.name} is not as long as what was written")

    def __enter__(self) -> OnDrive:
        return self

    def __exit__(self, *exc: object) -> None:
        with contextlib.suppress(OSError):  # what was written is synced, or not used
            os.close(self.fd)


def dropped(path: Path) -> float:
    """Drop the file's pages from this machine's memory; the share that is still there."""
    with path.open("rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        libc, size = ctypes.CDLL(None, use_errno=True), os.fstat(f.fileno()).st_size
        pages = -(-size // mmap.PAGESIZE)
        state = (ctypes.c_ubyte * pages)()
        with mmap.mmap(f.fileno(), size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as m:
            at = np.frombuffer(m, dtype=np.uint8)
            failed = libc.mincore(ctypes.c_void_p(at.ctypes.data), ctypes.c_size_t(size), state)
            del at
        check(not failed, "mincore")
        return sum(x & 1 for x in state) / pages


def read_back(tar: Path, book: dict, names: dict[str, list]) -> None:
    """The tar on the drive holds every file of the list with its digest, and nothing else; the tar's own digest too."""
    with OnDrive(tar) as through:
        with tarfile.open(fileobj=cast(Any, through), mode="r|", bufsize=PIECE) as t:
            found = {}
            for m in t:
                body = t.extractfile(m)
                check(m.isreg() and body is not None, f"{tar.name}: {m.name} is no file")
                assert body is not None
                h = hashlib.sha256()
                for block in iter(lambda body=body: body.read(BLOCK), b""):
                    h.update(block)
                found[m.name] = [m.size, h.hexdigest()]
        while through.read(PIECE):
            pass
    check(found == names, f"{tar.name}: the drive gives back other files")
    check(through.h.hexdigest() == book["sha256"] and through.n == book["bytes"], f"{tar.name}: the drive gives back another file")


# ── The work ───────────────────────────────────────────────────────────────


def settled(path: Path) -> Any:
    """A record that another process writes in its place: it may be half there, for a moment. One that stays so is an error."""
    for _ in range(10):
        try:
            return read(path)
        except json.JSONDecodeError:
            time.sleep(1)
    return read(path)


def put(path: Path, data: dict) -> None:
    """Whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Packer:
    def __init__(self, links: Path, name: str, books: Path, verified: Path, drive: Drive, now: Callable[[], float] = time.time,
                 allow: Path | None = None, rows_from: int | None = None) -> None:
        self.links, self.name, self.books, self.verified, self.drive, self.now, self.allow = links, name, books, verified, drive, now, allow
        self.rows_from = rows_from
        self.turns: list[Callable[[], str | None]] = [self.pack_next, self.delete_next, self.again_next]

    # What the files say
    def runs(self) -> list[Path]:
        """The links that were claimed, in order."""
        found = [d for d in self.links.iterdir() if run_chain.named(d.name)[0] in self.name.split(",") and run_chain.named(d.name)[1] is not None]
        return sorted(d for d in found if os.path.lexists(d / "start.json"))

    @staticmethod
    def line(run: Path) -> tuple[str, int]:
        """(the line's letter, the link's base)."""
        si = settled(run / "start.json")
        return si["lines"][0], si["bases"][si["lines"][0]]

    def own(self, run: Path) -> list[int]:
        """The generations that the link made and sealed, in order."""
        line, base = self.line(run)
        found = [int(p.parent.name[4:]) for p in (run / line / "loop").glob("gen_*/phase.json")]
        return sorted(g for g in found if g > base)

    def book(self, run: Path, g: int) -> Path:
        return self.books / run.name / f"{self.line(run)[0]}-{g}.json"

    def names(self, run: Path, g: int) -> Path:
        """The pack's file list, thousands of names: a file of its own, because the books are read at every look."""
        return self.books / run.name / f"names/{self.line(run)[0]}-{g}.json"

    def held(self, run: Path, book: dict) -> dict[str, list]:
        path = self.names(run, book["generation"])
        check(sha(path) == book["names"], f"{path.name}: another file list than the book's")
        return read(path)

    def next_link(self, run: Path) -> list[Path]:
        """The links that continue this one: one, or more when the first of them was skipped."""
        return [x for x in self.runs() if settled(x / "start.json")["parent"]["run"] == str(run)]

    def is_verified(self, run: Path) -> bool:
        result = self.verified / f"{run.name}.json"
        return os.path.lexists(run / "end.json") and os.path.lexists(result) and settled(result)["seal"] == sha(run / "end.json")

    def allowed(self) -> str:
        """The line that a person wrote into the file that allows deletions, or nothing."""
        try:
            return self.allow.read_text().strip() if self.allow is not None else ""
        except OSError:
            return ""

    def original(self, run: Path, g: int) -> tuple[Path, Path | None]:
        """(the folder with the original of the copy that ``run`` holds of generation g, the link that made it). None: it is the fork's."""
        while True:
            line, base = self.line(run)
            if g > base:
                return run / line / f"loop/gen_{g:04d}", run
            parent = settled(run / "start.json")["parent"]
            if Path(parent["run"]) not in self.runs():
                return Path(parent["lines"][line]["loop"]) / f"gen_{g:04d}", None
            run = Path(parent["run"])

    def slowed(self) -> str | None:
        """Why the packer pauses now: the newest link's last jobs were slower than its median."""
        runs = self.runs()
        if not runs or os.path.lexists(runs[-1] / "end.json"):
            return None
        done = sorted((r["done"], r["end"] - r["begin"]) for p in (runs[-1] / "jobs").glob("[A-HJ-Z]-*_a*.json") if (r := settled(p))["code"] == 0)
        state = self.books / "pause.json"
        pause = read(state) if os.path.lexists(state) else {}
        since = len(done) - pause["at"] if pause.get("run") == runs[-1].name else 2 * LAST_JOBS
        if since < LAST_JOBS:
            return pause["why"]
        if len(done) < 2 * LAST_JOBS or since < 2 * LAST_JOBS:
            return None
        took = [ns for _, ns in done]
        last, usual = statistics.median(took[-LAST_JOBS:]), statistics.median(took)
        if last <= SLOWER * usual:
            return None
        why = f"the last {LAST_JOBS} jobs took {last / usual - 1:.1%} longer than usual; for {LAST_JOBS} jobs nothing is done here"
        put(state, {"run": runs[-1].name, "at": len(done), "why": why})
        return why

    # Packing
    def pack(self, run: Path, g: int) -> str:
        line, _ = self.line(run)
        gen = run / line / f"loop/gen_{g:04d}"
        sealed, rels = sealed_digests(gen), sorted(str(p.relative_to(gen)) for p in files(gen))
        tar = self.tar(run, g)
        self.drive.there()
        patiently(run.name, lambda: tar.parent.mkdir(exist_ok=True))
        part, held = tar.with_name(tar.name + ".part"), {}
        with OnDrive(part, new=True) as through:
            with tarfile.open(fileobj=cast(Any, through), mode="w|", bufsize=PIECE) as t:
                for rel in rels:
                    data = (gen / rel).read_bytes()
                    held[rel] = [len(data), hashlib.sha256(data).hexdigest()]
                    m = tarfile.TarInfo(rel)
                    m.size, m.mtime = len(data), int((gen / rel).stat().st_mtime)
                    t.addfile(m, io.BytesIO(data))
            through.sync()
        agrees(f"{run.name} {gen.name}", sealed, {k: x[1] for k, x in held.items()})
        book = {"run": str(run), "line": line, "generation": g, "tar": str(tar), "bytes": through.n, "sha256": through.h.hexdigest(),
                "receipt": sha(gen / "phase.json"), "packed": self.now(), "read_again": None}
        patiently(part.name, lambda: dropped(part))  # else this machine's memory would answer for the drive. The second reading insists on it
        read_back(part, book, held)
        self.drive.there()
        patiently(tar.name, lambda: os.replace(part, tar), ())
        put(self.names(run, g), held)
        put(self.book(run, g), {**book, "names": sha(self.names(run, g))})
        return f"packed {run.name} {line}-{g}, {through.n / 1e6:.0f} MB"

    def tar(self, run: Path, g: int) -> Path:
        return self.drive.archive / run.name / f"{self.line(run)[0]}-{g}.tar"

    def whole(self, run: Path, g: int) -> dict[str, list]:
        """The generation's tar was read in full from the drive just now and is as it was packed. Returns its file list."""
        path, tar = self.book(run, g), self.tar(run, g)
        try:
            book = read(path)
            names = self.held(run, book)
            check(book["receipt"] == sha(run / self.line(run)[0] / f"loop/gen_{g:04d}/phase.json"), "the generation here has another receipt")
            self.drive.there()
            left = patiently(tar.name, lambda: dropped(tar))
            check(left < 0.01, f"{left:.0%} of it is still in memory, so it would not be read from the drive")
            read_back(tar, book, names)
        except (ValueError, FileNotFoundError, tarfile.TarError) as exc:
            raise ValueError(f"{run.name} {path.stem}: its pack is not as it should be ({exc}). Nothing of it is deleted now. While the generation is "
                             f"whole here, take {path} and {self.names(run, g)} away: it is packed anew. If it was thinned here and the next link's "
                             "copy still has all of it, put the missing files back from there first") from exc
        return names

    def again(self, run: Path, g: int) -> str:
        self.whole(run, g)
        path = self.book(run, g)
        put(path, {**read(path), "read_again": self.now()})
        return f"read again {run.name} {path.stem}"

    # Thinning
    def thinned(self, run: Path, what: str) -> bool:
        return os.path.lexists(self.books / run.name / f"thinned-{what}.json")

    def thinning(self, run: Path) -> Iterator[tuple[str, list[Path], str]]:
        """(name, files, grounds) of every deletion that is allowed for the link now, first or second."""
        own, (line, base) = self.own(run), self.line(run)
        loop = run / line / "loop"
        if not own or not self.is_verified(run):
            return
        followers = self.next_link(run)
        copied = [x for x in followers if os.path.lexists(x / "prepared.json")]
        if not copied:
            return
        sealed = [x for x in copied if self.is_verified(x)]
        ready = own if sealed else own[:-2]
        why = f"{run.name} is verified, and {(sealed or copied)[-1].name} " + ("is sealed and verified" if sealed else "has its copy")
        for g in ready:
            gen = loop / f"gen_{g:04d}"
            kept = {"train/model_avg.pt"} if g in own[-NETS_KEPT:] else set()
            rows = self.rows_from is not None and g >= self.rows_from
            if self.thinned(run, f"{line}-{g}") or not (os.path.lexists(book := self.book(run, g)) and read(book)["read_again"]):
                continue  # asked before thousands of files are listed
            large = [p for p in files(gen) if not stays(rel := str(p.relative_to(gen))) and rel not in kept
                     and not (rows and rel.startswith("collect/shards/"))]
            if large:
                yield f"{line}-{g}", large, why
        if sealed:
            for g in range(base + 1):
                if not self.thinned(run, f"copy-{g}") and (gen := loop / f"gen_{g:04d}").is_dir() and (copy := files(gen)):
                    yield f"copy-{g}", copy, f"the copy of an earlier generation; {sealed[-1].name} is sealed and verified"

    def compared(self, run: Path, g: int, listed: list[str]) -> dict[str, str]:
        """The digests of a copy's files, each of which was just found unchanged in the original."""
        (source, maker), gen = self.original(run, g), run / self.line(run)[0] / f"loop/gen_{g:04d}"
        out, packed = {}, None
        if maker is None and g == self.line(run)[1]:  # the fork's last generation, which no drive holds
            agrees(f"the fork's {source}", sealed_digests(source), {str(p.relative_to(source)): sha(p) for p in files(source)})
        for rel in listed:
            if not os.path.lexists(run / rel):
                continue  # a list that was broken off
            name, out[rel] = str((run / rel).relative_to(gen)), sha(run / rel)
            if os.path.lexists(source / name):
                original = sha(source / name)
            else:
                check(maker is not None, f"{run.name}: the original of the copy {rel} is not in {source}")
                assert maker is not None
                packed = packed or self.whole(maker, g)
                original = packed.get(name, [0, None])[1]
            check(original == out[rel], f"{run.name}: the copy {rel} is not the same as the original in {source}")
        return out

    def delete(self, run: Path, what: str, large: list[Path] | None = None, grounds: str = "") -> str:
        """The one place that deletes. ``large``: the files, or None for a list that was broken off. Before anything goes, also before the
        rest of such a list, the generation's tar is read in full, or the copy is compared with the original."""
        journal = self.books / run.name / f"thin-{what}.json"
        kind, _, number = what.partition("-")
        g, gen = int(number), run / self.line(run)[0] / f"loop/gen_{int(number):04d}"
        j: dict[str, Any] = read(journal) if large is None else {"files": [str(p.relative_to(run)) for p in large], "grounds": grounds, "begun": self.now()}
        for rel in j["files"]:
            p = run / rel
            check(in_a_generation(rel) and p.is_relative_to(gen) and p.resolve().is_relative_to(run.resolve()), f"{rel} is no file of the generation {what}")
        if kind == "copy":
            self.drive.there()
            j["sha256"] = {**self.compared(run, g, j["files"]), **j.get("sha256", {})}
        else:
            check({str((run / rel).relative_to(gen)) for rel in j["files"]} <= set(self.whole(run, g)), f"{run.name} {what}: a file that is in no pack")
        put(journal, {**j, "allowed": self.allowed(), "proved": self.now()})
        n = 0
        for rel in j["files"]:
            if not self.allowed():
                return f"broke off the thinning of {run.name} {what}: {self.allow} is gone"
            p = run / rel
            if os.path.lexists(p):
                n += p.stat().st_size
                p.unlink()
        for q in sorted({(run / rel).parent for rel in j["files"]}, key=lambda q: -len(q.parts)):
            while not q.name.startswith("gen_") and q.is_dir() and not any(q.iterdir()):
                q.rmdir()  # an empty folder inside the generation; the generation's own stays
                q = q.parent
        put(journal, {**read(journal), "done": self.now()})
        os.replace(journal, journal.with_name(journal.name.replace("thin-", "thinned-", 1)))
        return f"thinned {run.name} {what}, {n / 1e6:.0f} MB: {j['grounds']}"

    # The next piece of work
    def pack_next(self) -> str | None:
        for run in reversed(self.runs()):  # the newest first: it is still in memory
            own = self.own(run)
            for g in reversed(own if os.path.lexists(run / "end.json") else own[:-1]):
                if not os.path.lexists(self.book(run, g)):
                    return self.pack(run, g)
        return None

    def again_next(self) -> str | None:
        for run in self.runs():
            for path in sorted((self.books / run.name).glob("[A-Z]-*.json")):
                if (b := read(path))["read_again"] is None and self.now() - b["packed"] >= HOURS_BETWEEN_READS * 3600:
                    return self.again(run, b["generation"])
        return None

    def may_go(self) -> Iterator[tuple[Path, str, list[Path], str]]:
        for run in self.runs():
            for what, large, grounds in self.thinning(run):
                yield run, what, large, grounds

    def delete_next(self) -> str | None:
        if not self.allowed():
            return None
        for run in self.runs():
            for journal in sorted((self.books / run.name).glob("thin-*.json")):  # what a stop broke off comes first
                return self.delete(run, journal.stem[5:])
        return next((self.delete(*x) for x in self.may_go()), None)

    def work(self) -> str | None:
        if any(os.path.lexists(self.links / f"{x}-HOLD") for x in self.name.split(",")):
            return "waits: the computer is lent to a game"
        if why := self.slowed():
            return f"waits: {why}"
        for turn in tuple(self.turns):
            self.turns = [*self.turns[1:], self.turns[0]]  # also when it fails: a full drive stops the packing, and not the deletions
            if done := turn():
                return done
        if not self.allowed() and (x := next(self.may_go(), None)):
            return f"waits: {x[0].name} {x[1]} could go, and nothing is deleted before {self.allow} is there"
        return None

    # The way back
    def place(self, p: Path, data: bytes, digest: str, mtime: float) -> None:
        """A file that is here stays and must be the same. One that is not is written beside its place and named when it is whole."""
        check(hashlib.sha256(data).hexdigest() == digest, f"{p} differs from its book")
        if os.path.lexists(p):
            check(sha(p) == digest, f"{p} is here and differs")
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_name(p.name + ".restoring")
        part.write_bytes(data)
        os.utime(part, (mtime, mtime))
        os.replace(part, p)

    def unpack(self, maker: Path, g: int, gen: Path, wanted: set[str] | None = None) -> None:
        """The generation's files, or the ``wanted`` ones, from the tar into the folder ``gen``."""
        names = self.held(maker, read(self.book(maker, g)))
        check(wanted is None or wanted <= set(names), f"{maker.name} {g}: a file that is in no pack")
        self.drive.there()
        with OnDrive(self.tar(maker, g)) as raw, tarfile.open(fileobj=cast(Any, raw), mode="r|", bufsize=PIECE) as t:
            for m in t:
                body = t.extractfile(m)
                assert body is not None
                if wanted is None or m.name in wanted:
                    self.place(gen / m.name, body.read(), names[m.name][1], m.mtime)
        check(all(os.path.lexists(gen / x) for x in wanted or names), f"{gen} is not whole")

    def restore(self, name: str, g: int) -> str:
        """Put a thinned generation of the link back: its own from its tar; one of its copy of the lineage from the original, or from that one's."""
        run = self.links / name
        line, base = self.line(run)
        gen = run / line / f"loop/gen_{g:04d}"
        if g > base:
            self.unpack(run, g, gen)
            check({str(p.relative_to(gen)) for p in files(gen)} == set(self.held(run, read(self.book(run, g)))), f"{gen.name} is not whole")
            return f"restored {name} {line}-{g}"
        (source, maker), lost = self.original(run, g), set()
        digests = read(self.books / name / f"thinned-copy-{g}.json")["sha256"]
        for rel, digest in digests.items():
            inner = str((run / rel).relative_to(gen))
            if os.path.lexists(q := source / inner):
                self.place(run / rel, q.read_bytes(), digest, q.stat().st_mtime)
            else:
                lost.add(inner)
        if lost:
            check(maker is not None, f"the originals of {sorted(lost)[:3]} are not in {source}")
            assert maker is not None
            self.unpack(maker, g, gen, lost)
            check(all(sha(run / rel) == digest for rel, digest in digests.items()), f"{gen} is not as it was")
        return f"restored {name} copy-{g}"

    def restore_all(self, name: str) -> Iterator[str]:
        """Everything that was thinned in the link and in the one before it: what a ``verify`` of the link reads."""
        run = self.links / name
        before = Path(settled(run / "start.json")["parent"]["run"])
        for x in ([before] if before in self.runs() else []) + [run]:
            check(not list((self.books / x.name).glob("thin-*.json")), f"a deletion in {x.name} was broken off: let the packer finish it first")
            for g in sorted(int(p.stem.rpartition("-")[2]) for p in (self.books / x.name).glob("thinned-*.json")):
                yield self.restore(x.name, g)

    def status(self) -> dict:
        out: dict[str, Any] = {"deletions": self.allowed() or f"not allowed: {self.allow}"}
        for run in self.runs():
            books = [read(p) for p in (self.books / run.name).glob("[A-Z]-*.json")]
            thinned = list((self.books / run.name).glob("thinned-*.json"))
            out[run.name] = {"generations": len(self.own(run)), "packed": len(books), "read_again": sum(b["read_again"] is not None for b in books),
                             "thinned": len(thinned), "verified": self.is_verified(run)}
        return out


def in_a_generation(rel: str) -> bool:
    """A path inside one generation's folder of a line's loop."""
    parts = Path(rel).parts
    return len(parts) >= 4 and len(parts[0]) == 1 and parts[1] == "loop" and parts[2].startswith("gen_") and ".." not in parts


def keep(packer: Packer, *, once: bool) -> int:
    if not packer.allowed():
        print(time.strftime("%F %T"), f"packs, and deletes nothing before a person writes a line into {packer.allow}", flush=True)
    said = None
    while True:
        try:
            done = packer.work()
        except DriveGone as exc:
            done = WAITS + str(exc)
        if done is not None and done != said and not (done.startswith(WAITS) and str(said).startswith(WAITS)):
            print(time.strftime("%F %T"), done, flush=True)  # of a wait for the drive the first word only: its age is the wait's
        said = done
        if once:
            return 3 if done is None or done.startswith("waits: ") else 0
        if done is None or done.startswith("waits: "):
            time.sleep(60)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("action", choices=("id", "once", "keep", "status", "restore"))
    for name in ("links", "archive", "books", "verified"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--allow", type=Path)
    p.add_argument("--rows-from", type=int, metavar="G", help="the training rows of generation G and later stay here when their generation is thinned")
    p.add_argument("--fstype", default="9p")
    p.add_argument("--run-name")
    p.add_argument("--generation", type=int)
    a = p.parse_args()
    drive = Drive(a.archive, a.books, a.fstype)
    packer = Packer(a.links, a.name, a.books, a.verified, drive, allow=a.allow, rows_from=a.rows_from)
    if a.action == "id":
        a.books.mkdir(parents=True, exist_ok=True)
        drive.mark()
        return 0
    if a.action == "status":
        print(json.dumps(packer.status(), indent=1))
        return 0
    if a.action == "restore":
        if a.run_name is None:
            raise ValueError("restore needs --run-name")
        for said in packer.restore_all(a.run_name) if a.generation is None else [packer.restore(a.run_name, a.generation)]:
            print(said, flush=True)
        return 0
    with (a.books / "packer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another packer works with {a.books}") from exc
        return keep(packer, once=a.action == "once")


if __name__ == "__main__":
    sys.exit(main())
