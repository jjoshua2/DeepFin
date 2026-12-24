"""Packing and thinning a long line's links (scripts/run_pack.py): on made-up generations with real manifests, a folder that stands for the
drive, and a clock that the test moves; and on three real tiny links, which must resume and verify with what was left. CPU only."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import shutil
import sys
import tarfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import run_pack, run_table, vm_checks, vn_checks
from scripts.run_pack import DriveGone, Packer, stays
from scripts.tied_prepare import files, read, sha, tree, write
from scripts.vm_control import EXIT_PAUSED, NS
from tests import run_tiny as rt

HOUR = 3600.0
SMALL = {"collect/manifest.json", "collect/stats.json", "collect/games.jsonl", "collect/starts.txt", "collect/shards/shard_00000.meta.npz",
         "train/manifest.json", "train/metrics.json", "train/presented.npz", "phase.json"}


def _generation(gen: Path, g: int) -> None:
    """A sealed generation: every output in its manifest with its digest, and a receipt."""
    large = {"collect/shards/shard_00000.zarr/x/0": 900, "collect/shards/shard_00000.zarr/x/1": 900, "train/model.pt": 5000, "train/model_avg.pt": 2000,
             "train/weight_average_state.pt": 4000, "train/snapshots/step_125/model.pt": 2000, "train/snapshots/step_125/snapshot.json": 10}
    for name, n in {**dict.fromkeys(SMALL - {"phase.json", "collect/manifest.json", "train/manifest.json"}, 50), **large}.items():
        (gen / name).parent.mkdir(parents=True, exist_ok=True)
        (gen / name).write_bytes(f"{g} {name} ".encode() * n)
    shards = gen / "collect/shards"
    outputs = {"collect": {"games": "games.jsonl", "starts": "starts.txt"}, "train": {k: f"{k}.pt" for k in ("model", "model_avg", "weight_average_state")} | {"presented": "presented.npz"}}
    phase = {}
    for stage, named in outputs.items():
        refs = {k: {"path": str(gen / stage / v), "sha256": sha(gen / stage / v)} for k, v in named.items()}
        if stage == "collect":
            refs["shards"] = {"path": str(shards), "sha256": tree({str(p.relative_to(shards)): sha(p) for p in files(shards)})}
        write(gen / stage / "manifest.json", {"outputs": refs})
        phase[f"{stage}_sha"] = sha(gen / stage / "manifest.json")
    write(gen / "phase.json", phase)


class World:
    """A sealed fork of four generations and links of six after it, each with real copies of the lineage. ``clock``: hours. The fork lies among
    the links, sealed and verified, as tempting as can be."""

    def __init__(self, tmp: Path) -> None:
        self.links, self.books, self.verified, self.mount = (tmp / x for x in ("links", "books", "verified", "drive"))
        for d in (self.links, self.books, self.verified, self.mount):
            d.mkdir()
        self.mounts, self.clock, self.allow = tmp / "mounts", 0.0, tmp / "DELETE-ALLOWED"
        self.mounts.write_text(f"/dev/sdc / ext4 rw 0 0\nE:\\134 {self.mount} 9p rw 0 0\n")
        self.drive = run_pack.Drive(self.mount / "LL", self.books, "9p", self.mounts)
        self.drive.mark()
        self.allow.write_text("2026-12-24, a person\n")
        self.packer = Packer(self.links, "LL", self.books, self.verified, self.drive, lambda: self.clock * HOUR, self.allow)
        self.fork = self.links / "VP-20261222"
        for g in range(1, 5):
            _generation(self.fork / f"A/loop/gen_{g:04d}", g)
        write(self.fork / "start.json", {"lines": ["A"], "bases": {"A": 0}, "parent": {"run": "/x"}})
        write(self.fork / "end.json", {})
        write(self.fork / "prepared.json", {})
        self.verify(self.fork)

    def link(self, k: int, made: int = 6, sealed: bool = True, verified: bool = True) -> Path:
        run, before = self.links / f"LL-{k:02d}-20261231", self.fork if k == 1 else self.links / f"LL-{k - 1:02d}-20261231"
        base = 4 + 6 * (k - 1)
        run.mkdir()
        write(run / "start.json", {"lines": ["A"], "bases": {"A": base}, "parent": {"run": str(before), "lines": {"A": {"loop": str(before / "A/loop")}}}})
        (run / "jobs").mkdir()
        for g in range(1, base + 1):  # the copy: small files, and the whole last one
            source, gen = (x / f"A/loop/gen_{g:04d}" for x in (before, run))
            for p in files(source):
                if g == base or stays(str(p.relative_to(source))):
                    (gen / p.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, gen / p.relative_to(source))
        for g in range(base + 1, base + made + 1):
            _generation(run / f"A/loop/gen_{g:04d}", g)
        write(run / "prepared.json", {})
        if sealed:
            write(run / "end.json", {"k": k})
        if verified:
            self.verify(run)
        return run

    def read_twice(self) -> None:
        """Everything is packed and was read again, and nothing was deleted yet."""
        said = self.allow.read_text()
        self.allow.unlink()
        self.all()
        self.clock += 4
        self.all()
        self.allow.write_text(said)

    def verify(self, run: Path) -> None:
        run_pack.put(self.verified / f"{run.name}.json", {"seal": sha(run / "end.json")})

    def all(self) -> list[str]:
        out = []
        while (x := self.packer.work()) is not None and not x.startswith("waits: "):
            out.append(x)
            assert len(out) < 500, out[-3:]
        return out

    def left(self, run: Path, g: int) -> set[str]:
        gen = run / f"A/loop/gen_{g:04d}"
        return {str(p.relative_to(gen)) for p in files(gen)}


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    monkeypatch.setattr(run_pack, "dropped", lambda path: 0.0)
    monkeypatch.setattr(run_pack, "NETS_KEPT", 4)  # these links make six
    return World(tmp_path)


AVERAGE = "train/model_avg.pt"
KEPT = run_pack.NETS_KEPT


def _said(rows: list[str]) -> list[str]:
    return [x.partition(",")[0] for x in rows]


def test_a_generation_is_packed_when_the_next_one_is_sealed_the_newest_first(world):
    run = world.link(1, made=4, sealed=False, verified=False)
    assert _said(world.all()) == [f"packed {run.name} A-{g}" for g in (7, 6, 5)]
    _generation(run / "A/loop/gen_0009", 9)
    assert _said(world.all()) == [f"packed {run.name} A-8"]
    write(run / "end.json", {})
    assert _said(world.all()) == [f"packed {run.name} A-9"]
    assert all(len(world.left(run, g)) == len(SMALL) + 7 for g in range(5, 10))  # nothing is deleted


def test_the_two_stages_of_thinning(world):
    assert KEPT == 16  # what the module says; the world of this file sets 4
    one = world.link(1, verified=False)
    two = world.link(2, made=2, sealed=False, verified=False)
    world.all()
    world.clock = 4
    world.all()
    whole = world.left(one, 5)
    assert len(whole) == len(SMALL) + 7  # read twice, and still not verified
    write(world.verified / f"{one.name}.json", {"seal": "of an end record that was there before"})
    assert not world.all()
    world.verify(one)
    assert [x.partition(",")[0] for x in world.all()] == [f"thinned {one.name} A-{g}" for g in (5, 6, 7, 8)]
    assert [world.left(one, g) for g in (5, 6)] == [SMALL] * 2
    assert [world.left(one, g) for g in (7, 8)] == [SMALL | {AVERAGE}] * 2  # of the last four
    assert [world.left(one, g) for g in (9, 10)] == [whole] * 2  # every resume of the next link reads them
    assert world.left(one, 3) == SMALL
    write(two / "end.json", {})
    assert not [x for x in world.all() if x.startswith("thinned")]  # sealed, and not verified
    world.verify(two)
    done = [x for x in world.all() if x.startswith("thinned " + one.name)]
    assert [x.split()[2].rstrip(",") for x in done] == ["A-9", "A-10", "copy-1", "copy-2", "copy-3", "copy-4"]
    assert [world.left(one, g) for g in range(5, 11)] == [SMALL] * 2 + [SMALL | {AVERAGE}] * 4
    assert all(world.left(one, g) == set() for g in range(1, 5))
    assert world.left(two, 11) == whole  # nobody has a copy of the second link


def test_rows_that_another_run_reads_stay_until_the_option_goes(world):
    one = world.link(1)
    world.link(2, made=2, sealed=False, verified=False)
    world.packer.rows_from = 7
    whole = {g: world.left(one, g) for g in (5, 6, 7, 8)}
    world.read_twice()
    world.all()
    rows = {x for x in whole[7] if x.startswith("collect/shards/") and not stays(x)}
    assert rows
    assert [rows & world.left(one, g) for g in (5, 6, 7, 8)] == [set(), set(), rows, rows]
    assert all("train/model.pt" not in world.left(one, g) for g in (5, 6, 7, 8))
    world.packer.rows_from = None
    assert world.all() == []  # what was thinned is not looked at again by itself
    (world.books / one.name / "thinned-A-7.json").unlink()
    assert _said(world.all()) == [f"thinned {one.name} A-7"]
    assert not rows & world.left(one, 7)
    world.packer.restore(one.name, 7)
    assert world.left(one, 7) == whole[7]


def test_nothing_is_thinned_before_the_next_link_has_its_copy(world):
    one = world.link(1)
    world.all()
    world.clock = 4
    assert not [x for x in world.all() if x.startswith("thinned")]
    two = world.link(2, made=0, sealed=False, verified=False)
    (two / "prepared.json").unlink()
    assert not world.all()
    write(two / "prepared.json", {})
    assert len(world.all()) == 4
    assert world.packer.status()[one.name] == {"generations": 6, "packed": 6, "read_again": 6, "thinned": 4, "verified": True}


def test_a_pack_is_read_again_after_three_hours_and_only_from_the_drive(world, monkeypatch):
    world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    assert len(world.all()) == 6
    world.clock = 2.9
    assert not world.all()
    world.clock = 3.0
    monkeypatch.setattr(run_pack, "dropped", lambda path: 0.5)
    with pytest.raises(ValueError, match=r"50% of it is still in memory.*it is packed anew"):
        world.packer.work()
    monkeypatch.setattr(run_pack, "dropped", lambda path: 0.0)
    assert Counter(x[:10] for x in world.all()) == {"read again": 6, "thinned LL": 4}


@pytest.mark.parametrize("how", ["flip", "short", "gone"])
def test_a_drive_that_gives_back_something_else_lets_nothing_be_deleted(world, how):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    world.all()
    world.clock = 4
    tar = world.mount / f"LL/{run.name}/A-5.tar"
    data = bytearray(tar.read_bytes())
    data[len(data) // 2] ^= 1
    if how == "gone":
        tar.unlink()
    else:
        tar.write_bytes(data if how == "flip" else tar.read_bytes()[:-512])
    with pytest.raises((ValueError, OSError)):
        world.all()
    assert len(world.left(run, 5)) == len(SMALL) + 7


def test_a_file_that_is_not_as_it_was_sealed_is_not_packed(world):
    run = world.link(1)
    for name in ("train/weight_average_state.pt", "collect/shards/shard_00000.zarr/x/1"):
        p = run / "A/loop/gen_0010" / name
        good = p.read_bytes()
        p.write_bytes(good[:-1] + b"?")
        with pytest.raises(ValueError, match="is not as it was sealed"):
            world.packer.work()
        assert not (world.books / run.name / "A-10.json").exists()
        p.write_bytes(good)
    assert world.packer.work().startswith("packed")


@pytest.mark.parametrize(("mounts", "why"), [("/dev/sdc / ext4 rw 0 0\n", "not on a mount of type 9p"), ("/dev/sdc / ext4 rw 0 0\n/dev/sdd {mount} ext4 rw 0 0\n", "not on a mount of type 9p"),
                                             (None, "this is another drive"), ("", "not on a mount")])
def test_the_drive_must_be_there_before_every_write_read_and_deletion(world, mounts, why):
    """Without its mount the archive is a folder of this disk. A file written there reads back perfectly."""
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)

    def away() -> tuple[str, str]:
        before = world.mounts.read_text(), (world.mount / "LL/DRIVE-ID").read_text()
        if mounts is None:
            (world.mount / "LL/DRIVE-ID").write_text("another\n")
        else:
            world.mounts.write_text(mounts.format(mount=world.mount))
        with pytest.raises(DriveGone, match=why):
            world.packer.work()
        return before

    def back(before: tuple[str, str]) -> None:
        world.mounts.write_text(before[0])
        (world.mount / "LL/DRIVE-ID").write_text(before[1])

    held = away()
    assert not (world.books / run.name).exists()
    assert not (world.mount / "LL" / run.name).exists()  # nothing was written into the folder that stands where the drive was
    back(held)
    world.all()
    world.clock = 4
    back(away())  # before a second reading
    world.clock = 0
    world.read_twice()
    left = world.left(run, 5)
    back(away())  # before a deletion
    assert world.left(run, 5) == left
    assert _said([world.packer.work() or ""]) == [f"thinned {run.name} A-5"]


def test_of_two_mounts_on_one_point_the_later_one_counts(world):
    world.mounts.write_text(world.mounts.read_text() + f"/dev/sdd {world.mount} ext4 rw 0 0\n")
    with pytest.raises(DriveGone, match="ext4"):
        world.drive.there()


def test_an_archive_that_leads_elsewhere_is_no_archive(world, tmp_path):
    (world.mount / "LL").rename(tmp_path / "here")
    (world.mount / "LL").symlink_to(tmp_path / "here")
    with pytest.raises(DriveGone, match="leads through a link"):
        world.drive.there()


def test_a_drive_is_marked_once(world):
    with pytest.raises(FileExistsError):
        world.drive.mark()


def test_a_deletion_that_was_broken_off_is_finished_first(world, monkeypatch):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    world.read_twice()
    real, left = Path.unlink, [3]

    def unlink(self: Path, *a: Any, **kw: Any) -> None:
        if "gen_" in str(self):
            if not left[0]:
                raise KeyboardInterrupt
            left[0] -= 1
        real(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(KeyboardInterrupt):
        world.packer.work()
    monkeypatch.setattr(Path, "unlink", real)
    assert SMALL < world.left(run, 5) < set(read(world.books / run.name / "names/A-5.json"))
    assert world.packer.work().startswith(f"thinned {run.name} A-5, ")
    assert world.left(run, 5) == SMALL
    assert not (run / "A/loop/gen_0005/collect/shards/shard_00000.zarr").exists()


def test_the_fork_and_the_readings_are_never_touched(world):
    """A reading plays the fork's last nets, and those of the links' last generations, until the line ends."""
    cells = world.links / "readings/link-01/cells/A-4/games"
    cells.parent.mkdir(parents=True)
    cells.write_text("games")
    before = {p: sha(p) for p in (*files(world.fork), cells)}
    links = [world.link(1), world.link(2), world.link(3, made=0, sealed=False, verified=False)]
    world.read_twice()
    assert {f"thinned {links[0].name} copy-{g}" for g in range(1, 5)} <= set(_said(world.all()))  # both thinnings of link 1
    assert {p: sha(p) for p in (*files(world.fork), cells)} == before
    assert not (world.books / world.fork.name).exists()
    for run, base in zip(links[:2], (4, 10), strict=True):
        assert all((run / f"A/loop/gen_{g:04d}" / AVERAGE).exists() for g in range(base + 3, base + 7))


# ── Right before a deletion ────────────────────────────────────────────────


def test_nothing_is_deleted_before_a_person_allows_it(world, monkeypatch):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    whole = {p: sha(p) for p in files(run)}
    world.allow.write_text(" \n")  # nobody's word
    world.all()
    world.clock = 4
    assert len(world.all()) == 6  # the second readings go on
    assert world.packer.work() == f"waits: {run.name} A-5 could go, and nothing is deleted before {world.allow} is there"
    world.allow.unlink()
    assert world.packer.work().startswith("waits: ")
    assert world.packer.status()["deletions"] == f"not allowed: {world.allow}"
    assert {p: sha(p) for p in files(run)} == whole
    world.allow.write_text("2026-12-24, a person\n")
    left, real = [2], Path.unlink

    def unlink(self: Path, *a: Any, **kw: Any) -> None:
        real(self, *a, **kw)
        left[0] -= 1
        if not left[0]:
            real(world.allow)  # taken back in the middle

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", unlink)
        assert world.packer.work() == f"broke off the thinning of {run.name} A-5: {world.allow} is gone"
        assert world.packer.work().startswith("waits: ")
    assert len(whole) - len(files(run)) == 2
    world.allow.write_text("2026-12-25, a person\n")
    assert world.packer.work().startswith(f"thinned {run.name} A-5, ")
    assert read(world.books / run.name / "thinned-A-5.json")["allowed"] == "2026-12-25, a person"


def test_a_tar_that_was_written_wrong_is_seen_by_the_list(tmp_path):
    """Its own digest is that of what was written, right or wrong. Only the list knows what should be in it."""
    (tmp_path / "a").write_bytes(b"one")
    (tmp_path / "b").write_bytes(b"two")
    tar = tmp_path / "A-5.tar"
    with tarfile.open(tar, "w") as out:
        for name in "ab":
            out.add(tmp_path / name, name)
    book = {"sha256": sha(tar), "bytes": tar.stat().st_size}
    names = {n: [3, hashlib.sha256(d).hexdigest()] for n, d in (("a", b"one"), ("b", b"two"))}
    run_pack.read_back(tar, book, names)
    for wrong in ({**names, "b": names["a"]}, {"a": names["a"]}, {**names, "c": names["a"]}):
        with pytest.raises(ValueError, match="gives back other files"):
            run_pack.read_back(tar, book, wrong)


@pytest.mark.parametrize("begun", [False, True])
@pytest.mark.parametrize("how", ["gone", "short", "zeros", "flip"])
def test_a_tar_that_was_damaged_after_its_second_reading_lets_nothing_go(world, monkeypatch, how, begun):
    """Hours after that reading, or while a deletion was broken off before its first file."""
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    world.read_twice()
    if begun:
        with monkeypatch.context() as m:
            m.setattr(Path, "unlink", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
            with pytest.raises(KeyboardInterrupt):
                world.packer.work()
        assert (world.books / run.name / "thin-A-5.json").exists()
    tar, whole = world.mount / f"LL/{run.name}/A-5.tar", {p: sha(p) for p in files(run)}
    data = tar.read_bytes()
    if how == "gone":
        tar.unlink()
    else:
        tar.write_bytes({"short": data[:1000], "zeros": bytes(len(data)), "flip": data[:5000] + bytes([data[5000] ^ 1]) + data[5001:]}[how])
    for _ in range(3):
        with pytest.raises(ValueError, match=r"LL-01-20261231 A-5: its pack is not as it should be .* it is packed anew"):
            world.packer.delete_next()
    assert {p: sha(p) for p in files(run)} == whole
    for p in (world.packer.book(run, 5), world.packer.names(run, 5)):  # what the message says
        p.unlink()
    assert f"packed {run.name} A-5" in _said([world.packer.pack_next() or ""])
    assert world.packer.delete_next().startswith("thinned ") is True


@pytest.mark.parametrize(("spoil", "why"), [
    (lambda gen, out: (gen / "phase.json").write_text((gen / "phase.json").read_text() + " "), "the generation here has another receipt"),
    (lambda gen, out: (gen / "train/later.pt").write_text("x"), "a file that is in no pack"),
    (lambda gen, out: ((gen / "train/snapshots").rename(out / "snapshots"), (gen / "train/snapshots").symlink_to(out / "snapshots")), "linked|is no file of the generation")])
def test_what_is_not_the_packed_generation_does_not_go(world, tmp_path, spoil, why):
    run, out = world.link(1), tmp_path / "out"
    world.link(2, made=0, sealed=False, verified=False)
    world.read_twice()
    out.mkdir()
    spoil(run / "A/loop/gen_0005", out)
    whole = sorted(str(p) for x in (run, out) for p in x.rglob("*"))
    with pytest.raises(ValueError, match=why):
        world.packer.work()
    assert sorted(str(p) for x in (run, out) for p in x.rglob("*")) == whole


def test_a_list_cannot_lead_out_through_a_link(world, tmp_path):
    run, out = world.link(1), tmp_path / "out"
    world.read_twice()
    snapshots = run / "A/loop/gen_0005/train/snapshots"
    snapshots.rename(out)
    snapshots.symlink_to(out)
    run_pack.put(world.books / run.name / "thin-A-5.json", {"files": ["A/loop/gen_0005/train/snapshots/step_125/model.pt"], "grounds": "", "begun": 0})
    with pytest.raises(ValueError, match="is no file of the generation A-5"):
        world.packer.delete_next()
    assert (out / "step_125/model.pt").exists()


@pytest.mark.parametrize(("spoil", "why"), [
    (lambda x: x.rename(x.with_name("away")), "is not in"),  # the fork's folder was moved
    (lambda x: (x / "gen_0002/train/metrics.json").unlink(), "is not in"), (lambda x: (x / "gen_0002/train/metrics.json").write_text("other"), "is not the same as the original")])
def test_a_copy_does_not_go_without_its_original(world, spoil, why):
    run = world.link(1)
    world.link(2)
    world.read_twice()
    copies = {p: sha(p) for g in range(1, 5) for p in files(run / f"A/loop/gen_{g:04d}")}
    spoil(world.fork / "A/loop")
    with pytest.raises((ValueError, FileNotFoundError), match=why):
        world.all()
    assert all(p.exists() for p in copies if "gen_0001" not in str(p))


def test_a_copy_whose_deletion_was_broken_off_comes_back_whole(world, monkeypatch):
    """The digests of the files that went before the break are in the journal alone."""
    run = world.link(1)
    world.link(2)
    world.read_twice()
    gen = run / "A/loop/gen_0004"  # the copy of the fork's last generation, with its large files
    before, real, left = {str(p): sha(p) for p in files(gen)}, Path.unlink, [3]

    def unlink(self: Path, *a: Any, **kw: Any) -> None:
        if gen in self.parents:
            if not left[0]:
                raise KeyboardInterrupt
            left[0] -= 1
        real(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", unlink)
        with pytest.raises(KeyboardInterrupt):
            world.all()
    assert len(files(gen)) == len(before) - 3
    world.all()
    assert files(gen) == []
    assert world.packer.restore(run.name, 4) == f"restored {run.name} copy-4"
    assert {str(p): sha(p) for p in files(gen)} == before


def test_the_forks_last_generation_must_be_whole(world):
    """No drive holds it. The copy and the original with the same fault are no two copies."""
    run = world.link(1)
    world.link(2)
    world.read_twice()
    for x in (run, world.fork):
        (x / "A/loop/gen_0004/train/model.pt").write_text("other")
    with pytest.raises(ValueError, match=r"the fork's .*gen_0004: train/model\.pt is not as it was sealed"):
        world.all()
    assert (run / "A/loop/gen_0004/train/model.pt").exists()


def test_packing_deleting_and_second_readings_take_turns(world):
    one = world.link(1)
    world.read_twice()
    world.link(2)
    world.link(3, made=0, sealed=False, verified=False)
    kinds = [x.split()[0] for x in world.all()]
    assert kinds[:12] in (["packed", "thinned"] * 6, ["thinned", "packed"] * 6)
    assert set(kinds[12:]) == {"thinned"}
    world.clock += 4
    assert [x.split()[0] for x in world.all()][:8] in (["read", "thinned"] * 4, ["thinned", "read"] * 4)
    assert world.left(one, 5) == SMALL


def test_a_full_drive_stops_the_packing_alone(world, monkeypatch):
    run = world.link(1)
    world.read_twice()
    world.link(2, made=3, sealed=False, verified=False)
    Faults(monkeypatch, "pwrite", [errno.ENOSPC] * 99)
    said = []
    for _ in range(10):
        try:
            said.append((world.packer.work() or "").split(",")[0])
        except DriveGone as exc:
            said.append(str(exc))
    assert [x for x in said if x.startswith("thinned")] == [f"thinned {run.name} A-{g}" for g in range(5, 9)]
    assert "A-12.tar.part: No space left on device" in said


# ── The way back ───────────────────────────────────────────────────────────


def test_two_links_come_back_with_everything_that_a_verify_reads(world):
    one, two = world.link(1), world.link(2)
    world.link(3)
    whole = {p: sha(p) for x in (one, two) for p in files(x)}
    world.read_twice()
    world.all()
    assert world.left(two, 10) == set()  # a copy whose large originals are in link 1's tar alone
    assert world.left(one, 10) == SMALL | {AVERAGE}
    tar = world.mount / f"LL/{one.name}/A-10.tar"
    said = list(world.packer.restore_all(two.name))
    assert {p: sha(p) for x in (one, two) for p in files(x)} == whole
    assert len(said) == (4 + 6) + (10 + 6)
    assert not world.all()  # and stays
    for x in (one, two):
        (x / "A/loop/gen_0010/train/model.pt").unlink()
    data = tar.read_bytes()
    at = data.index(b"10 train/model.pt 10")
    tar.write_bytes(data[:at] + b"9" + data[at + 1:])
    with pytest.raises(ValueError, match="differs from its book"):
        world.packer.restore(two.name, 10)
    run_pack.put(world.books / one.name / "thin-A-5.json", {})
    with pytest.raises(ValueError, match="was broken off: let the packer finish it first"):
        list(world.packer.restore_all(two.name))


def test_a_copy_goes_only_when_the_tar_with_its_original_is_whole(world):
    one, two = world.link(1), world.link(2)
    world.link(3)
    world.read_twice()
    while not (world.books / one.name / "thinned-A-10.json").exists():
        world.packer.delete_next()
    tar = world.mount / f"LL/{one.name}/A-10.tar"
    tar.write_bytes(bytes(tar.stat().st_size))
    with pytest.raises(ValueError, match="LL-01-20261231 A-10: its pack is not as it should be"):
        world.all()
    assert (two / "A/loop/gen_0010/train/model.pt").exists()


# ── A drive that fails for a moment, or goes on failing ────────────────────


class Faults:
    """Requests of one kind that fail, ``errors`` one after the other (0: the request is served). ``half``: a write leaves half of its piece."""

    def __init__(self, monkeypatch, kind: str, errors: list[int], half: bool = False) -> None:
        self.errors, self.asked, self.slept, real = errors, [], [], getattr(os, kind)

        def request(*a: Any, **kw: Any) -> Any:
            self.asked.append(a)
            if errors and (e := errors.pop(0)):
                if half:
                    real(a[0], a[1][:len(a[1]) // 2], a[2])
                raise OSError(e, os.strerror(e))
            return real(*a, **kw)

        monkeypatch.setattr(os, kind, request)
        monkeypatch.setattr(run_pack.time, "sleep", self.slept.append)


@pytest.mark.parametrize("error", [errno.ENOMEM, errno.EIO])
@pytest.mark.parametrize("kind", ["pwrite", "pread"])
def test_a_request_that_failed_for_a_moment_is_made_again_from_the_same_place(world, monkeypatch, kind, error):
    run = world.link(1)
    world.packer.pack(run, 10)
    whole = (world.mount / f"LL/{run.name}/A-10.tar").read_bytes()
    monkeypatch.setattr(run_pack, "PIECE", 4096)
    x = Faults(monkeypatch, kind, [0, 0, error, error, error, 0, error], half=kind == "pwrite")
    assert world.packer.pack(run, 10).startswith("packed ")
    assert x.slept == [0.5, 1, 2, 0.5]
    assert [a[2] for a in x.asked[:8]] == [0, 4096, *[8192] * 4, 12288, 12288]  # neither skipped nor doubled
    assert (world.mount / f"LL/{run.name}/A-10.tar").read_bytes() == whole
    world.clock = 4
    x.errors += [error] * 7
    assert world.packer.again(run, 10).startswith("read again ")


@pytest.mark.parametrize(("kind", "errors", "tries"), [
    ("pwrite", [0, *[errno.ENOMEM] * 99], 8), ("pread", [0, *[errno.ENOMEM] * 99], 8), ("open", [errno.EIO] * 99, 8), ("pwrite", [0, *[errno.ENOSPC] * 99], 1),
    ("fsync", [errno.EIO], 1), ("replace", [errno.EIO], 1)])
def test_a_drive_that_goes_on_failing_leaves_no_tar_that_looks_whole(world, monkeypatch, kind, errors, tries):
    run, tar = world.link(1), world.mount / "LL/LL-01-20261231/A-10.tar"
    served = errors.count(0)
    with monkeypatch.context() as m:
        x = Faults(m, kind, errors)
        with pytest.raises(DriveGone, match=r"A-10\.tar(\.part)?: "):
            world.packer.work()
        assert len(x.slept) == tries - 1
        assert len(x.asked) in (served + tries, served + tries + 1)  # the tar that is closed then writes its last piece: once
    assert not tar.exists()
    assert not world.packer.book(run, 10).exists()
    assert world.packer.work().startswith(f"packed {run.name} A-10, ")  # from the beginning
    assert tar.stat().st_size == read(world.packer.book(run, 10))["bytes"]


def test_a_second_reading_that_the_drive_does_not_serve_counts_for_nothing(world, monkeypatch):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    world.all()
    world.clock = 4
    before = {str(p): sha(p) for p in files(run)}
    with monkeypatch.context() as m:
        Faults(m, "pread", [0, *[errno.ENOMEM] * 99])
        with pytest.raises(DriveGone, match="Cannot allocate memory"):
            world.packer.work()
    assert all(read(p)["read_again"] is None for p in (world.books / run.name).glob("A-*.json"))
    assert {str(p): sha(p) for p in files(run)} == before
    assert world.packer.work().startswith("read again ")


def test_the_first_reading_too_comes_from_the_drive(world, monkeypatch):
    run, did = world.link(1), []
    monkeypatch.setattr(run_pack, "dropped", lambda path: did.append(f"dropped {path.name}") or 1.0)  # one page kept back is no fault yet
    monkeypatch.setattr(run_pack, "read_back", lambda tar, *a, real=run_pack.read_back: did.append(f"read {tar.name}") or real(tar, *a))
    world.packer.pack(run, 10)
    assert did == ["dropped A-10.tar.part", "read A-10.tar.part"]


def test_a_wait_for_the_drive_is_said_once(world, monkeypatch, capsys):
    """The watcher takes the age of the log's last line for the length of the wait, and the reasons may change."""
    did = iter([DriveGone("no memory"), DriveGone("another drive"), DriveGone("no memory"), "packed 1", DriveGone("no memory"), "waits: a game", KeyboardInterrupt()])

    def work(_: Packer) -> str:
        if isinstance(x := next(did), BaseException):
            raise x
        return x

    slept: list[float] = []
    monkeypatch.setattr(Packer, "work", work)
    monkeypatch.setattr(run_pack.time, "sleep", slept.append)
    argv = ["x", "keep", "--name", "LL", *(y for k in ("links", "books", "verified", "allow") for y in (f"--{k}", str(getattr(world, k)))), "--archive", "/x"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(KeyboardInterrupt):
        run_pack.main()
    assert [x.split(" ", 2)[2] for x in capsys.readouterr().out.splitlines()] == ["waits: the drive: no memory", "packed 1", "waits: the drive: no memory", "waits: a game"]
    assert slept == [60] * 5
    did = iter([KeyboardInterrupt()])
    monkeypatch.setattr(sys, "argv", argv[:-4] + argv[-2:])  # no file that could allow it
    with pytest.raises(KeyboardInterrupt):
        run_pack.main()
    assert "packs, and deletes nothing before a person writes a line into None" in capsys.readouterr().out
    with (world.books / "packer.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="another packer works with"):
            run_pack.main()


def test_a_missing_tar_is_no_matter_of_waiting(world):
    run = world.link(1)
    world.all()
    world.clock = 4
    Path(read(world.packer.book(run, 5))["tar"]).unlink()
    with pytest.raises(ValueError, match="No such file"):
        world.packer.again(run, 5)


def test_no_request_is_larger_than_the_kernel_can_serve(world, monkeypatch):
    run = world.link(1)
    writes, reads = (Faults(monkeypatch, kind, []) for kind in ("pwrite", "pread"))
    world.packer.pack(run, 10)
    assert max(len(a[1]) for a in writes.asked) == max(a[1] for a in reads.asked) == run_pack.PIECE == 128 << 10
    with run_pack.OnDrive(world.mount / "x", new=True) as f:
        f.write(bytes(2 * run_pack.PIECE + 5))
    assert [len(a[1]) for a in writes.asked[-3:]] == [run_pack.PIECE, run_pack.PIECE, 5]


@pytest.mark.parametrize("what", ["A-5", "copy-1"])
def test_the_drive_must_be_there_also_for_a_deletion_that_was_broken_off_and_for_a_copy(world, monkeypatch, what):
    run = world.link(1)
    world.link(2, made=0 if what == "A-5" else 6, sealed=what != "A-5", verified=what != "A-5")
    world.read_twice()
    if what != "A-5":
        while not (world.books / run.name / "thinned-A-10.json").exists():
            world.packer.delete_next()
    with monkeypatch.context() as m:
        real, left = Path.unlink, [2 if what == "A-5" else 0]

        def unlink(self: Path, *a: Any, **kw: Any) -> None:
            if "gen_" in str(self):
                if not left[0]:
                    raise KeyboardInterrupt
                left[0] -= 1
            real(self, *a, **kw)

        m.setattr(Path, "unlink", unlink)
        with pytest.raises(KeyboardInterrupt):
            world.all()
    assert (world.books / run.name / f"thin-{what}.json").exists()
    before = {str(p) for p in files(run)}
    (world.mount / "LL/DRIVE-ID").write_text("another drive\n")
    with pytest.raises(DriveGone, match="another drive"):
        world.packer.work()
    assert {str(p) for p in files(run)} == before
    (world.mount / "LL/DRIVE-ID").write_text((world.books / "DRIVE-ID").read_text())
    assert world.packer.work().startswith(f"thinned {run.name} {what}, ")


def test_a_restore_that_was_broken_off_goes_on(world, monkeypatch):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    before = {str(p): sha(p) for p in files(run / "A/loop/gen_0005")}
    world.all()
    world.clock = 4
    world.all()

    def full(self: Path, data: bytes, real: Any = Path.write_bytes) -> int:
        real(self, data[:7])
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", full)
        with pytest.raises(OSError, match="No space left"):
            world.packer.restore(run.name, 5)
    assert world.packer.restore(run.name, 5) == f"restored {run.name} A-5"
    assert {str(p): sha(p) for p in files(run / "A/loop/gen_0005")} == before


def test_a_record_that_is_still_being_written_is_waited_for(world, monkeypatch):
    run = world.link(1, sealed=False, verified=False)
    job, whole = run / "jobs/A-5_a00_0.json", '{"code": 0, "done": 1, "begin": 0, "end": 1}'
    slept: list[float] = []
    for path, text in ((job, whole), (run / "start.json", (run / "start.json").read_text())):
        path.write_text(text[:9])
        monkeypatch.setattr(run_pack.time, "sleep", lambda s, path=path, text=text: (slept.append(s), len(slept) % 3 or path.write_text(text)))
        assert world.packer.work().startswith("packed ")
    assert slept == [1] * 6
    job.write_text("")
    monkeypatch.setattr(run_pack.time, "sleep", slept.append)
    with pytest.raises(ValueError, match="Expecting value"):
        world.packer.work()
    assert len(slept) == 16


def test_a_journal_cannot_reach_outside_a_generation(world):
    run = world.link(1)
    for rel in ("start.json", "A/loop/gen_0005/../../../../../x", "A/loop/probe.npz", "A/loop/gen_0006/train/model.pt"):
        journal = world.books / run.name / "thin-A-5.json"
        run_pack.put(journal, {"files": [rel], "grounds": "", "begun": 0})
        with pytest.raises(ValueError, match="is no file of the generation A-5"):
            world.packer.delete_next()


def test_it_pauses_while_the_line_is_slower_than_usual(world):
    run = world.link(1, sealed=False, verified=False)
    write(run / "jobs/I_a00_0.json", {"code": 0, "done": 0, "begin": 0, "end": 9000 * NS})
    for i in range(12):
        write(run / f"jobs/A-{5 + i}_a00_0.json", {"code": 0, "done": i, "begin": 0, "end": (350 if i < 9 else 361) * NS})
    why = "waits: the last 5 jobs took 3.1% longer than usual; for 5 jobs nothing is done here"
    assert world.packer.work() == why
    write(run / "jobs/A-20_a00_0.json", {"code": 8, "done": 99, "begin": 0, "end": 1})  # a refusal is no job time
    said = []
    for i in range(16):  # the line stays slow: the packer works for five jobs of every ten
        write(run / f"jobs/A-{30 + i}_a00_0.json", {"code": 0, "done": 20 + i, "begin": 0, "end": (361 + 11 * i) * NS})
        said.append((world.packer.slowed() or "")[:4])
    assert said == ["the "] * 4 + [""] * 5 + ["the "] * 5 + [""] * 2


def test_a_file_list_that_is_not_the_books_restores_and_deletes_nothing(world):
    run = world.link(1)
    world.all()
    names = world.books / run.name / "names/A-5.json"
    run_pack.put(names, {**read(names), "train/model.pt": [1, "0"]})
    with pytest.raises(ValueError, match="another file list"):
        world.packer.restore(run.name, 5)
    world.link(2, made=0, sealed=False, verified=False)
    world.clock = 4
    with pytest.raises(ValueError, match="another file list"):
        world.all()
    assert len(world.left(run, 5)) == len(SMALL) + 7


def test_a_tar_that_changed_after_its_second_reading_restores_nothing_wrong(world):
    run = world.link(1)
    world.all()
    gen, tar = run / "A/loop/gen_0005", world.mount / f"LL/{run.name}/A-5.tar"
    (gen / "train/model.pt").unlink()
    data = tar.read_bytes()
    at = data.index(b"5 train/model.pt 5")
    tar.write_bytes(data[:at] + b"6" + data[at + 1:])
    with pytest.raises(ValueError, match="differs from its book"):
        world.packer.restore(run.name, 5)
    assert not (gen / "train/model.pt").exists()


def test_it_does_nothing_during_a_game(world):
    world.link(1)
    (world.links / "LL-HOLD").touch()
    assert world.packer.work() == "waits: the computer is lent to a game"
    (world.links / "LL-HOLD").unlink()
    assert world.packer.work().startswith("packed")


def test_a_thinned_generation_can_be_put_back(world):
    run = world.link(1)
    world.link(2, made=0, sealed=False, verified=False)
    before = {str(p): sha(p) for p in files(run / "A/loop/gen_0005")}
    world.all()
    world.clock = 4
    world.all()
    assert world.left(run, 5) == SMALL
    assert world.packer.restore(run.name, 5) == f"restored {run.name} A-5"
    assert {str(p): sha(p) for p in files(run / "A/loop/gen_0005")} == before
    assert not world.all()  # it stays until a person takes the record of its thinning away
    (run / "A/loop/gen_0005/train/metrics.json").write_text("other")
    with pytest.raises(ValueError, match="is here and differs"):
        world.packer.restore(run.name, 5)


def test_the_pages_of_a_file_leave_memory(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(os.urandom(1 << 22))
    left = run_pack.dropped(path)
    if left == 1.0:
        pytest.skip("this file system keeps its files in memory")
    assert left < 0.01


# ── Real tiny links ────────────────────────────────────────────────────────


def _inventory(src: Path, b: int) -> dict[str, str]:
    """The real inventory (the tiny walks use one that asks for every file), without the 125-step snapshot that a tiny net has not."""
    snapshot = f"gen_{b:04d}/train/snapshots/step_125/snapshot.json"
    outputs = {k: v for k, v in vm_checks.TRAIN.items() if not k.startswith("snapshot")}
    with patch.object(vm_checks, "TRAIN", outputs), patch.object(vm_checks, "sha", lambda p: "" if str(p).endswith(snapshot) else sha(p)):
        items = vm_checks.inventory(src, b)
    del items[snapshot]
    return items


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """Link 1 made three generations and link 2 one of its three, when it was paused."""
    with rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as vp:
        tmp = tmp_path_factory.mktemp("line")
        table = rt.a_chain(vp.probe, n=3)

        def child(run: Path, line: str, g: int) -> tuple[int, str]:
            from tests import vp_tiny

            if g == 9 and not (tmp / "paused").exists():
                (tmp / "paused").touch()
                (run / line / f"loop/gen_{g:04d}").mkdir()
                return 1, "no device\n"
            return vp_tiny.produce(run, line, g, rt._child, vp_tiny.vp_control.PHASE.with_name("rl_run_phase.py"))

        with patch.object(run_table, "N_MIN", 1), rt.around(vp), patch.object(vn_checks, "inventory", _inventory):
            with rt.Walk(tmp, table, vp.run, link=1) as one:
                assert one.start() == 0
                said = one.recount()
            with rt.Walk(tmp, table, one.run, link=2, child=child) as two:
                assert two.start() == EXIT_PAUSED
                yield SimpleNamespace(tmp=tmp, one=one, two=two, seal=said["seal"])


def test_what_stays_is_what_every_copy_of_a_lineage_holds(tiny):
    loop = tiny.one.run / "A/loop"
    old = {k for k in _inventory(loop, 7) if k.startswith(("gen_0005", "gen_0006"))}
    ours = {str(p.relative_to(loop)) for g in (5, 6) for p in files(loop / f"gen_{g:04d}") if stays(str(p.relative_to(loop / f"gen_{g:04d}")))}
    assert ours - old == {"gen_0005/phase.json", "gen_0006/phase.json"}
    assert old <= ours


def test_a_thinned_link_carries_its_next_one_through_a_resume_and_a_verify(tiny, tmp_path, monkeypatch):
    """And with one generation more thinned the resume refuses. After the second thinning neither link verifies, and after a restore both do."""
    monkeypatch.setattr(run_pack, "NETS_KEPT", 1)
    world = World(tmp_path)
    world.packer.links = tiny.tmp
    write(world.verified / f"{tiny.one.run.name}.json", {"seal": tiny.seal})
    with patch.object(run_pack, "dropped", lambda path: 0.0):
        world.all()
        world.clock = 4
        done = [x for x in world.all() if x.startswith("thinned")]
    assert [x.partition(",")[0] for x in done] == [f"thinned {tiny.one.run.name} A-5"]
    loop = tiny.one.run / "A/loop"
    assert not (loop / "gen_0005/train/model.pt").exists()
    held = shutil.copytree(loop / "gen_0006", tmp_path / "held")
    (loop / "gen_0006/train/weight_average_state.pt").unlink()  # the last but one, which the audit of the last one reads
    with pytest.raises((ValueError, OSError)):
        tiny.two.command.authorization(tiny.two.permit, sha(tiny.two.permit))
    shutil.copy(held / "train/weight_average_state.pt", loop / "gen_0006/train/weight_average_state.pt")
    tiny.two.a = tiny.two.command.authorization(tiny.two.permit, sha(tiny.two.permit))
    assert tiny.two.resume() == 0
    said = tiny.one.recount, tiny.two.recount
    whole = said[1]()
    assert whole["generation"] == 10
    assert set(whole["chain"]["links"][0]) >= {"run", "end_sha256"}
    write(world.verified / f"{tiny.two.run.name}.json", {"seal": whole["seal"]})
    with patch.object(run_pack, "dropped", lambda path: 0.0):
        done = world.all()
        world.clock = 8
        done = [x for x in done + world.all() if x.startswith("thinned")]
        assert {x.partition(",")[0].rpartition(" ")[2] for x in done} == {"A-6", "A-7", *(f"copy-{g}" for g in range(5))}
        for recount in said:
            with pytest.raises((ValueError, OSError, KeyError)):
                recount()
        assert len(list(world.packer.restore_all(tiny.two.run.name))) == 3 + 5
    assert said[0]()["seal"] == tiny.seal
    assert said[1]() == whole
