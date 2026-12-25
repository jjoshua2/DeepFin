"""When games.jsonl reaches the disk. A resume deletes every line that no commit record covers, so a line needs no sync of
its own when its game ends: the file is synced before a record that vouches for it. The tests cut the file back to its last
synced length, as a crash of the machine can, and resume."""
from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import evaluate
from tests import test_simple_rl_collect_game_resume as resume
from tests.simple_rl_helpers import quiet_stockfish


class Disk:
    """What a crash of the machine leaves of a process's games.jsonl: its length at the last sync."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lines, self.synced, self.events = 0, 0, []
        self._patch(monkeypatch, "append_jsonl", self._after_line)
        self._patch(monkeypatch, "_make_durable", self._after_durable)
        self._patch(monkeypatch, "write_json_atomic", lambda path, *_: self.events.append(Path(path).name))
        real = os.fsync

        def fsync(fd: int) -> None:
            real(fd)
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if path.name == collect_mod.GAMES and path.parent.parent.name == collect_mod.PROCS_DIR:
                self.synced = path.stat().st_size
                self.events.append("sync")

        monkeypatch.setattr(os, "fsync", fsync)

    @staticmethod
    def _patch(monkeypatch: pytest.MonkeyPatch, name: str, after: Callable[..., None]) -> None:
        real = getattr(collect_mod, name)

        def call(*a: Any, **k: Any) -> Any:
            out = real(*a, **k)
            after(*a)
            return out

        monkeypatch.setattr(collect_mod, name, call)

    def _after_line(self, _path: Path, _value: Any) -> None:
        self.lines += 1
        self.events.append("line")

    def _after_durable(self, _root: Path, paths: Any) -> None:
        for path in paths:
            if Path(path).name == collect_mod.GAMES and Path(path).parent.parent.name == collect_mod.PROCS_DIR:
                self.synced = Path(path).stat().st_size


@pytest.fixture
def few_shards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Several games to a shard, so that some lines stand behind the last commit when a process dies."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(resume, "_settings", lambda s=resume._settings(): dataclasses.replace(s, rows_per_shard=40))


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="reads which file a sync is for in /proc")
@pytest.mark.usefixtures("few_shards")
def test_games_are_synced_once_before_the_record_that_vouches_for_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disk = Disk(monkeypatch)
    resume._collect(tmp_path, "r")
    assert disk.lines == resume.GAMES
    assert disk.events.count("sync") == 1  # not one a game
    done = disk.events.index(collect_mod.PROC_DONE)
    assert disk.events[done - 1] == "sync"
    assert "line" not in disk.events[done:]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="reads which file a sync is for in /proc")
@pytest.mark.usefixtures("few_shards")
@pytest.mark.parametrize(("kill", "lost"), [("last_line", True), ("flush_before_commit", False), ("before_done", False)])
def test_a_crash_that_loses_every_unsynced_line_loses_no_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              kill: str, lost: bool) -> None:
    _, plain = resume._collect(tmp_path, "plain")
    with monkeypatch.context() as mp:
        disk = Disk(mp)
        if kill == "last_line":
            mp.setattr(collect_mod, "append_jsonl", resume._nth(resume.GAMES, resume._torn_line, collect_mod.append_jsonl))
        elif kill == "flush_before_commit":
            mp.setattr(collect_mod, "write_json_atomic", resume._nth(
                2, resume._nothing, collect_mod.write_json_atomic, when=lambda p, *_a, **_k: str(p).endswith(".commit.json")))
        else:
            resume.KILLS[kill](mp)
        with pytest.raises(resume.Killed):
            resume._collect(tmp_path, "r")
    gen = tmp_path / "r" / "gen_0001" / "collect"
    games = gen / "procs" / "00" / "games.jsonl"
    written = games.read_bytes()
    assert (written.count(b"\n") > written[:disk.synced].count(b"\n")) is lost  # the crash takes whole lines, or none
    kept = resume._committed_lines(gen)
    assert len(kept) > 0
    games.write_bytes(written[:disk.synced])
    assert resume._committed_lines(gen) == kept  # every line a commit covers was on the disk
    stats, _ = resume._collect(tmp_path, "r")
    resume._check_resumed(gen, stats, kept, plain)


def test_the_match_ledger_is_synced_before_it_replaces_the_old_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, str, str]] = []
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"generation": 1, "n": "old"}) + "\n" + json.dumps({"generation": 2, "n": "stale"}) + "\n")
    real_sync, real_replace = evaluate.fsync_path, Path.replace

    def sync(p: Path) -> None:
        events.append(("sync", p.name, p.read_text()))
        real_sync(p)

    def replace(self: Path, target: Any) -> Path:
        events.append(("replace", self.name, self.read_text()))
        return real_replace(self, target)

    monkeypatch.setattr(evaluate, "fsync_path", sync)
    monkeypatch.setattr(Path, "replace", replace)
    evaluate.replace_ledger_rows(path, 2, [{"generation": 2, "n": "a"}, {"generation": 2, "n": "b"}])
    assert [json.loads(ln)["n"] for ln in path.read_text().splitlines()] == ["old", "a", "b"]
    assert [e[0] for e in events] == ["sync", "replace"]
    assert events[0][1:] == events[1][1:]  # the same file, whole at the sync
