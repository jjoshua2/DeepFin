"""A collect resumed over files a machine hang damaged (simple_rl/collect.py).

2026-12-07: a hang left every file of a committed shard zero-length (its zarr
store and meta file) while the shard's commit record and the process's done.json
survived. The resume kept the process as finished, replayed the others, and only
the generation's row statistics, after the GPU work, failed on the empty
``.zgroup``. Here a small collect (K = 1, CPU) is killed after its process
finished (or before it did), one file is damaged by hand, and the collect is
resumed: the process must not count as finished, the damaged shard and
everything after it must be replayed, the collect must seal the same games as an
uninterrupted one, and the WARNING and the sealed manifest must name the file.
Damage a resume cannot replay is refused, naming the file, before any process
starts. The writer makes a shard durable before the record that commits it.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect as collect_mod
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_simple_rl_collect_game_resume import KILLS, Killed, _collect, _same_games

_DAMAGED_SHARD = 1


def _zero(p: Path) -> None:
    p.write_bytes(b"")


def _half(p: Path) -> None:
    b = p.read_bytes()
    p.write_bytes(b[: len(b) // 2])


def _chunk(store: Path, array: str = "x") -> Path:
    return sorted(q for q in (store / array).iterdir() if not q.name.startswith("."))[0]


def _every_file_zero(store: Path) -> None:  # the 2026-12-07 shape: the store and its meta file all empty
    for q in store.rglob("*"):
        if q.is_file():
            _zero(q)
    _zero(store.with_name(store.name.replace(".zarr", ".meta.npz")))


def _store(shards: Path) -> Path:
    return shards / f"shard_{_DAMAGED_SHARD:05d}.zarr"


def _commit(shards: Path) -> Path:
    return shards / f"shard_{_DAMAGED_SHARD:05d}.commit.json"


def _meta(shards: Path) -> Path:
    return shards / f"shard_{_DAMAGED_SHARD:05d}.meta.npz"


# kind -> (damage, the file name the warning and the manifest must name)
DAMAGE: dict[str, tuple[Callable[[Path], None], str]] = {
    "commit_zero": (lambda s: _zero(_commit(s)), "shard_00001.commit.json"),
    "commit_truncated": (lambda s: _half(_commit(s)), "shard_00001.commit.json"),
    "seal_zero": (lambda s: _zero(_store(s) / "directory_producer_seal.json"), "shard_00001.zarr"),
    "zgroup_zero": (lambda s: _zero(_store(s) / ".zgroup"), "shard_00001.zarr"),
    "zattrs_zero": (lambda s: _zero(_store(s) / ".zattrs"), "shard_00001.zarr"),
    "zarray_zero": (lambda s: _zero(_store(s) / "x" / ".zarray"), "shard_00001.zarr"),
    "meta_zero": (lambda s: _zero(_meta(s)), "shard_00001.meta.npz"),
    "meta_truncated": (lambda s: _half(_meta(s)), "shard_00001.meta.npz"),
    "chunk_zero": (lambda s: _zero(_chunk(_store(s))), "shard_00001.zarr"),
    "chunk_truncated": (lambda s: _half(_chunk(_store(s))), "shard_00001.zarr"),
    "chunk_zero_label": (lambda s: _zero(_chunk(_store(s), "wdl_target")), "shard_00001.zarr"),
    "every_file_zero": (lambda s: _every_file_zero(_store(s)), "shard_00001.meta.npz"),
}


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The uninterrupted collect the resumed ones must equal."""
    tmp = tmp_path_factory.mktemp("plain")
    mp = pytest.MonkeyPatch()
    mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    try:
        return _collect(tmp, "plain")[1]
    finally:
        mp.undo()


def _kill_after_the_process_finished(mp: pytest.MonkeyPatch) -> None:
    """done.json is written; the driver dies in the merge (before anything is sealed)."""
    def die(*_a: Any, **_k: Any) -> int:
        raise Killed

    mp.setattr(collect_mod, "_merge_procs", die)


def _killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, finished: bool) -> Path:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    with monkeypatch.context() as mp:
        (_kill_after_the_process_finished if finished else KILLS["before_done"])(mp)
        with pytest.raises(Killed):
            _collect(tmp_path, "r")
    proc = tmp_path / "r" / "gen_0001" / "collect" / "procs" / "00"
    assert (proc / collect_mod.PROC_DONE).is_file() == finished
    assert len(list((proc / "shards").glob("shard_*.commit.json"))) > _DAMAGED_SHARD + 1
    return proc


def _resume_and_check(tmp_path: Path, plain: Path, capsys: pytest.CaptureFixture[str], name: str) -> dict[str, Any]:
    stats, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert "keeping finished collect process" not in out
    warning = [ln for ln in out.splitlines() if "WARNING" in ln and "collect process 0" in ln]
    assert warning, out[-2000:]
    assert name in warning[0]
    _same_games(gen, plain)
    rec = stats["procs"][0]["resumes"][-1]
    assert rec["kept_shards"] == _DAMAGED_SHARD  # the verified prefix is kept, the damaged shard on is replayed
    assert name in rec["damage"]
    manifest = json.loads((gen / "manifest.json").read_text())
    assert name in manifest["resume_damage"]["0"][-1]
    return stats


@pytest.mark.parametrize("kind", sorted(DAMAGE))
def test_a_damaged_file_under_a_finished_process_is_replayed_not_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        kind: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    damage, name = DAMAGE[kind]
    damage(proc / "shards")
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, name)


@pytest.mark.parametrize("kind", ["commit_zero", "meta_zero", "zgroup_zero", "chunk_zero", "every_file_zero"])
def test_a_damaged_file_in_a_killed_process_prefix_ends_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        kind: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=False)
    damage, name = DAMAGE[kind]
    damage(proc / "shards")
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, name)


def test_a_damaged_done_record_is_replayed_from_the_verified_shards(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    n = len(list((proc / "shards").glob("shard_*.commit.json")))
    _zero(proc / collect_mod.PROC_DONE)
    capsys.readouterr()
    stats, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert "keeping finished collect process" not in out
    assert any("WARNING" in ln and "done.json" in ln for ln in out.splitlines())
    _same_games(gen, plain)
    rec = stats["procs"][0]["resumes"][-1]
    assert rec["kept_shards"] == n  # every shard verified: only the record was lost
    assert "done.json" in json.loads((gen / "manifest.json").read_text())["resume_damage"]["0"][-1]


@pytest.mark.parametrize("victim", ["resumes", "drained", "journal", "plan"])
def test_damage_a_resume_cannot_replay_is_refused_before_any_process_starts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=False)
    gen = proc.parent.parent
    path = {"resumes": proc / collect_mod.RESUMES, "drained": proc / collect_mod.DRAINED,
            "journal": proc / collect_mod.JOURNAL, "plan": gen / collect_mod.PLAN}[victim]
    if victim == "journal":
        path.write_text('[{"i": 0, "p": 0}]\n' + "\0" * 40 + "\n")  # a complete line of NULs (a hang's hole)
    else:
        path.write_bytes(b"")
    started: list[Any] = []
    monkeypatch.setattr(collect_mod, "_run_procs", lambda todo: started.append(todo) or [])
    with pytest.raises(ValueError, match=str(path)):
        _collect(tmp_path, "r")
    assert not started  # refused before any process ran (no GPU work)


def test_a_shard_is_durable_before_the_record_that_commits_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: Path) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    calls: list[tuple[str, ...]] = []
    real = collect_mod._make_durable

    def spy(root: Path, paths: Any) -> str:
        names = tuple(sorted(Path(p).name for p in paths))
        store = next(Path(p) for p in paths if Path(p).name.endswith(".zarr"))
        assert not store.with_name(store.name.replace(".zarr", ".commit.json")).exists()  # not yet committed
        calls.append(names)
        return real(root, paths)

    monkeypatch.setattr(collect_mod, "_make_durable", spy)
    _, gen = _collect(tmp_path, "d")
    manifest = json.loads((gen / "manifest.json").read_text())
    assert len(calls) == manifest["counts"]["shards"]
    assert calls[0] == ("games.jsonl", "shard_00000.meta.npz", "shard_00000.zarr")
    _same_games(gen, plain)


def test_the_commit_record_carries_the_digests_resume_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    from chess_anti_engine.simple_rl.common import sha256_file, sha256_tree

    shards = proc / "shards"
    rec = json.loads((shards / "shard_00000.commit.json").read_text())
    assert rec["zarr_sha256"] == sha256_tree(shards / "shard_00000.zarr")
    assert rec["meta_sha256"] == sha256_file(shards / "shard_00000.meta.npz")
    spec = collect_mod.ProcSpec(**_spec_kwargs(proc))
    assert collect_mod._proc_status(spec) == (collect_mod._proc_done(spec), None)
    assert collect_mod._proc_done(spec) is not None
    # an older record (no digests) falls back to the validated eager load, which still catches the damage
    for p in shards.glob("shard_*.commit.json"):
        old = json.loads(p.read_text())
        p.write_text(json.dumps({k: old[k] for k in ("rows", "games_lines", "games_sha256")}))
    assert collect_mod._proc_done(spec) is not None
    _zero(_chunk(_store(shards)))
    record, why = collect_mod._proc_status(spec)
    assert record is None
    assert why is not None
    assert "shard_00001.zarr" in why
    assert "does not load" in why
    shutil.rmtree(proc.parent.parent)


def _spec_kwargs(proc: Path) -> dict[str, Any]:
    """A ProcSpec for the killed collect's process 0 (only proc_dir is read by the status check)."""
    from tests.test_simple_rl_collect_game_resume import _settings

    return {"proc": 0, "gen_dir": str(proc.parent.parent), "generation": 1, "checkpoint": "", "starts_path": "",
            "settings": _settings(), "openings": (), "seed": 0, "sf_factory": None, "torch_threads": 1,
            "run_dir": str(proc.parent.parent.parent.parent), "pause_markers": (), "parent_pid": 0}


def test_games_after_the_last_commit_are_kept_only_if_they_kept_no_row(tmp_path: Path) -> None:
    """A flush with nothing buffered writes no shard, so a finished process can end with games that kept no row
    (e.g. strict-route games left unresolved) after its last commit record: done.json's digest covers them. A game
    WITH rows there means its shard is missing: not finished."""
    from chess_anti_engine.simple_rl.common import sha256_file

    proc = tmp_path / "gen_0001" / "collect" / "procs" / "00"
    (proc / "shards").mkdir(parents=True)
    spec = collect_mod.ProcSpec(**_spec_kwargs(proc))

    def finished_with(rows: int) -> tuple[dict[str, Any] | None, str | None]:
        (proc / "games.jsonl").write_text(json.dumps({"game_id": 1, "rows": rows}) + "\n")
        (proc / collect_mod.PROC_DONE).write_text(json.dumps(
            {"proc": 0, "shards": 0, "games_sha256": sha256_file(proc / "games.jsonl")}))
        return collect_mod._proc_status(spec)

    record, why = finished_with(0)
    assert record is not None
    assert why is None
    record, why = finished_with(3)
    assert record is None
    assert why is not None
    assert "after the last commit record" in why
