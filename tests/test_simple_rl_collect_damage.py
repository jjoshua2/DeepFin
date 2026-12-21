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

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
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


# kind -> (damage, the file name the warning and the aside record must name). One kind per detection path:
# the commit record, the store's digest (a header and a chunk), the meta file (zero, torn, gone), the
# incident's shape, and a hole in the commit records.
DAMAGE: dict[str, tuple[Callable[[Path], None], str]] = {
    "commit_zero": (lambda s: _zero(_commit(s)), "shard_00001.commit.json"),
    "commit_missing_middle": (lambda s: _commit(s).unlink(), "shard_00001.commit.json"),
    "zgroup_zero": (lambda s: _zero(_store(s) / ".zgroup"), "shard_00001.zarr"),
    "chunk_zero": (lambda s: _zero(_chunk(_store(s))), "shard_00001.zarr"),
    "meta_zero": (lambda s: _zero(_meta(s)), "shard_00001.meta.npz"),
    "meta_truncated": (lambda s: _half(_meta(s)), "shard_00001.meta.npz"),
    "meta_missing": (lambda s: _meta(s).unlink(), "shard_00001.meta.npz"),
    "every_file_zero": (lambda s: _every_file_zero(_store(s)), "shard_00001.meta.npz"),
}


def _inventory(root: Path) -> dict[str, tuple[int, int, str]]:
    """Every file under ``root``: (inode, size, sha256)."""
    from chess_anti_engine.simple_rl.common import sha256_file

    return {str(p.relative_to(root)): (p.stat().st_ino, p.stat().st_size, sha256_file(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def _assert_kept(before: dict[str, tuple[int, int, str]], gen_parent: Path) -> None:
    """Every inventoried file is still somewhere under ``gen_NNNN/`` -- in place or in an aside -- as the SAME
    file (inode) with the same bytes: nothing was deleted, truncated or rewritten."""
    from chess_anti_engine.simple_rl.common import sha256_file

    now = {p.stat().st_ino: p for p in gen_parent.rglob("*") if p.is_file()}
    lost = [name for name, (ino, size, sha) in before.items()
            if ino not in now or now[ino].stat().st_size != size or sha256_file(now[ino]) != sha]
    assert not lost, f"{len(lost)} of {len(before)} files lost or changed, e.g. {lost[:3]}"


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


@functools.cache
def _killed_template(finished: bool) -> tempfile.TemporaryDirectory[str]:
    """A run killed at that point, played once per session: ``_killed`` hands out copies and nothing writes here.
    (A killed run names no path of its own, so a copy resumes like the original.)"""
    made = tempfile.TemporaryDirectory(prefix="killed-collect-")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
        (_kill_after_the_process_finished if finished else KILLS["before_done"])(mp)
        with pytest.raises(Killed):
            _collect(Path(made.name), "r")
    return made


def _killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, finished: bool) -> Path:
    """The test's own copy of a killed run (checkpoint and openings included), and the engine its resume uses."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    shutil.copytree(_killed_template(finished).name, tmp_path, dirs_exist_ok=True)
    proc = tmp_path / "r" / "gen_0001" / "collect" / "procs" / "00"
    assert (proc / collect_mod.PROC_DONE).is_file() == finished
    assert len(list((proc / "shards").glob("shard_*.commit.json"))) > _DAMAGED_SHARD + 1
    return proc


def _resume_and_check(tmp_path: Path, plain: Path, capsys: pytest.CaptureFixture[str], name: str,
                      before: dict[str, tuple[int, int, str]]) -> dict[str, Any]:
    """The damaged process directory is moved aside WHOLE (every file kept, same inode and bytes) and the
    process is played again whole: the collect seals the uninterrupted collect's games."""
    stats, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert "keeping finished collect process" not in out
    warning = [ln for ln in out.splitlines() if "WARNING" in ln and "collect process 0" in ln]
    assert warning, out[-2000:]
    assert name in warning[0]
    assert "moved whole to collect.discarded_" in warning[0]
    _same_games(gen, plain)
    assert not stats["procs"][0].get("resumes")  # played again whole, not resumed from the damaged directory
    manifest = json.loads((gen / "manifest.json").read_text())
    [aside] = manifest["moved_aside"]
    assert aside["moved_to"].startswith("collect.discarded_")
    assert aside["moved_to"].split("_")[-1].startswith("p00")
    assert name in aside["reason"]
    _assert_kept(before, gen.parent)
    return stats


@pytest.mark.parametrize("kind", sorted(DAMAGE))
def test_a_damaged_file_under_a_finished_process_is_replayed_not_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        kind: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    damage, name = DAMAGE[kind]
    damage(proc / "shards")
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, name, _inventory(proc))


@pytest.mark.parametrize("kind", ["commit_zero", "commit_missing_middle", "chunk_zero", "meta_missing"])
def test_a_damaged_file_in_a_killed_process_moves_it_aside_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        kind: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=False)
    damage, name = DAMAGE[kind]
    damage(proc / "shards")
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, name, _inventory(proc))


def test_the_predicate_a_missing_last_record_is_the_kill_tail_a_missing_middle_one_is_damage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=False)
    shards = proc / "shards"
    assert collect_mod._proc_state(proc) == ("ordinary", None, None)
    last = sorted(shards.glob("shard_*.commit.json"))[-1]
    record = last.read_bytes()
    last.unlink()  # a kill between the last flush's data and its record: the uncommitted tail
    assert collect_mod._proc_state(proc) == ("ordinary", None, None)
    last.write_bytes(record)
    _commit(shards).unlink()  # a hole below a record that exists: damage, never a leftover to delete
    state, _, why = collect_mod._proc_state(proc)
    assert state == "damaged"
    assert why is not None
    assert "shard_00001.commit.json" in why


def test_a_damaged_done_record_moves_the_process_aside_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    _zero(proc / collect_mod.PROC_DONE)
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, "done.json", _inventory(proc))


def _damage_unreplayable(victim: str, proc: Path) -> Path:
    gen = proc.parent.parent
    path = {"resumes": proc / collect_mod.RESUMES, "drained": proc / collect_mod.DRAINED,
            "journal": proc / collect_mod.JOURNAL, "plan": gen / collect_mod.PLAN}[victim]
    if victim == "journal":
        path.write_text('[{"i": 0, "p": 0}]\n' + "\0" * 40 + "\n")  # a complete line of NULs (a hang's hole)
    else:
        path.write_bytes(b"")
    return path


@pytest.mark.parametrize("victim", ["resumes", "drained", "journal", "plan"])
def test_damage_a_resume_cannot_replay_is_refused_and_the_named_command_collects_it_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    """End to end through the loop's CLI: a run killed inside its first collect; one file a resume cannot replay
    is damaged; the rerun refuses BEFORE any process starts, naming the file and a command; that exact command
    moves the attempt aside (nothing deleted) and seals the generation, recording the move."""
    import shlex

    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv, _setup

    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    argv = _argv(run, openings, model_config)
    argv[argv.index("--generations") + 1] = "1"
    with monkeypatch.context() as mp:
        KILLS["before_done"](mp)
        with pytest.raises(Killed):
            simple_rl_loop.main(argv)
    gen = run / "gen_0001" / "collect"
    proc = gen / "procs" / "00"
    path = _damage_unreplayable(victim, proc)
    games_before = (proc / "games.jsonl").read_bytes()
    started: list[Any] = []
    real_run_procs = collect_mod._run_procs
    monkeypatch.setattr(collect_mod, "_run_procs", lambda todo: started.append(todo) or real_run_procs(todo))
    with pytest.raises(SystemExit) as refused:
        simple_rl_loop.main(argv)
    message = str(refused.value)
    assert str(path) in message
    assert not started  # refused before any process ran (no GPU work)
    assert path.exists()
    assert (proc / "games.jsonl").read_bytes() == games_before  # nothing moved or deleted by the refusal
    if victim == "journal":  # the cheaper remedy is offered beside --redo
        assert "removing journal.jsonl makes a resume replay them from their openings" in message
    assert "CUDA_VISIBLE_DEVICES" in message  # the launch environment is not carried: re-apply it
    command = message.split("run: ", 1)[1]
    tokens = shlex.split(command)
    assert tokens[:3] == ["cd", str(Path.cwd()), "&&"]  # the original working directory
    tokens = tokens[3:]
    assert tokens[:2] == [sys.executable, str(Path(simple_rl_loop.__file__).resolve())]  # this venv, this checkout
    assert tokens[2] == "collect"
    assert tokens[-1] == "--redo"
    out = _run_as_printed(command, tmp_path)  # exactly as printed, from another directory
    manifest = json.loads((gen / "manifest.json").read_text())
    assert manifest["counts"]["games"] == 4
    moved = manifest["moved_aside"][-1]
    assert moved["moved_to"].startswith("collect.damaged_")
    assert str(path) in moved["reason"]
    aside = gen.with_name(moved["moved_to"])
    # the damaged attempt is kept whole beside the new collect, its games included
    assert (aside / "procs" / "00" / "games.jsonl").read_bytes() == games_before
    assert (aside / path.relative_to(gen)).exists()
    assert not (gen / collect_mod.MOVED_ASIDE).exists()  # sealed: the record lives in the manifest
    assert "moved the attempt aside" in out


def _run_as_printed(command: str, tmp_path: Path) -> str:
    """Run a printed shell command in a fresh interpreter, from a directory other than the checkout, with the
    tests' fixed-answer Stockfish (a sitecustomize; the command line itself is untouched) and CPU only."""
    site = tmp_path / "site"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(
        "from chess_anti_engine.simple_rl import collect\n"
        "from tests.simple_rl_helpers import quiet_stockfish\n"
        "collect._open_stockfish = quiet_stockfish\n")
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(repo)]), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    cwd = tmp_path / "elsewhere"
    cwd.mkdir(exist_ok=True)
    done = subprocess.run(command, shell=True, cwd=cwd, env=env, capture_output=True, text=True, timeout=900,
                          check=False)
    assert done.returncode == 0, (done.stdout[-3000:], done.stderr[-3000:])
    return done.stdout


def test_a_shard_is_durable_before_the_record_that_commits_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: Path) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    calls: list[tuple[str, ...]] = []
    real = collect_mod._make_durable

    def spy(root: Path, paths: Any) -> str:
        if Path(root).name == "shards":  # a flush (the seal's own call is the seal test's)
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
    assert collect_mod._proc_state(proc) == ("finished", collect_mod._proc_done(spec), None)
    assert collect_mod._proc_done(spec) is not None
    # an older record (no digests) falls back to the validated eager load, which still catches the damage
    for p in shards.glob("shard_*.commit.json"):
        old = json.loads(p.read_text())
        p.write_text(json.dumps({k: old[k] for k in ("rows", "games_lines", "games_sha256")}))
    assert collect_mod._proc_done(spec) is not None
    # a byte flipped inside a stored member other than game_id: only a full read checks its CRC
    meta = _meta(shards)
    before = meta.read_bytes()
    _flip_last_payload_byte(meta, "x_hash.npy")
    state, _, why = collect_mod._proc_state(proc)
    assert state == "damaged"
    assert why is not None
    assert "shard_00001.meta.npz" in why
    meta.write_bytes(before)
    assert collect_mod._proc_done(spec) is not None
    _zero(_chunk(_store(shards)))
    state, _, why = collect_mod._proc_state(proc)
    assert state == "damaged"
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


def _done(shards: int, games: Path, **fields: Any) -> str:
    """A finished record the seal can use (every field ``_records_tally`` reads), for a synthetic process."""
    from chess_anti_engine.simple_rl.common import sha256_file

    return json.dumps({"proc": 0, "seed": 0, "games": 1, "rows": 0, "shards": shards, "play_batch_games": 1,
                       "wall_seconds": 1.0, "paused_seconds": 0.0, "buffer_full_flushes": 0,
                       "games_sha256": sha256_file(games), **fields})


def test_games_after_the_last_commit_are_kept_only_if_they_kept_no_row(tmp_path: Path) -> None:
    """A flush with nothing buffered writes no shard, so a finished process can end with games that kept no row
    (e.g. strict-route games left unresolved) after its last commit record: done.json's digest covers them. A game
    WITH rows there means its shard is missing: not finished."""
    proc = tmp_path / "gen_0001" / "collect" / "procs" / "00"
    (proc / "shards").mkdir(parents=True)

    def finished_with(rows: int) -> tuple[str, dict[str, Any] | None, str | None]:
        (proc / "games.jsonl").write_text(json.dumps({"game_id": 1, "rows": rows}) + "\n")
        (proc / collect_mod.PROC_DONE).write_text(_done(0, proc / "games.jsonl"))
        return collect_mod._proc_state(proc)

    state, record, why = finished_with(0)
    assert state == "finished"
    assert record is not None
    assert why is None
    state, record, why = finished_with(3)
    assert state == "damaged"
    assert why is not None
    assert "after the last commit record" in why
    (proc / "games.jsonl").write_text("not a game\n")  # covered by done.json's digest, yet not JSON
    (proc / collect_mod.PROC_DONE).write_text(_done(0, proc / "games.jsonl"))
    state, record, why = collect_mod._proc_state(proc)
    assert state == "damaged"
    assert why is not None
    assert "does not parse" in why


def _flip_last_payload_byte(npz: Path, member: str) -> None:
    import zipfile

    with zipfile.ZipFile(npz) as z:
        info = z.getinfo(member)
    raw = bytearray(npz.read_bytes())
    name_len, extra_len = int.from_bytes(raw[info.header_offset + 26:info.header_offset + 28], "little"), \
        int.from_bytes(raw[info.header_offset + 28:info.header_offset + 30], "little")
    at = info.header_offset + 30 + name_len + extra_len + info.compress_size - 1
    raw[at] ^= 0xFF
    npz.write_bytes(bytes(raw))
    import numpy as np

    with np.load(npz) as z:
        z["game_id"]  # still loads: the damage is invisible to a game_id-only check


def test_the_seal_makes_what_it_vouches_for_durable_before_the_manifest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    events: list[tuple[str, str]] = []
    real_durable, real_manifest, real_fsync = collect_mod._make_durable, collect_mod.write_manifest, collect_mod._fsync_path

    def durable(root: Path, paths: Any) -> str:
        events.append(("durable", Path(root).name + ":" + ",".join(sorted(Path(p).name for p in paths))))
        return real_durable(root, paths)

    def manifest(stage_dir: Path, **k: Any) -> Any:
        events.append(("manifest", Path(stage_dir).name))
        return real_manifest(stage_dir, **k)

    def fsync(path: Path) -> None:
        events.append(("fsync", Path(path).name))
        real_fsync(path)

    monkeypatch.setattr(collect_mod, "_make_durable", durable)
    monkeypatch.setattr(collect_mod, "write_manifest", manifest)
    monkeypatch.setattr(collect_mod, "_fsync_path", fsync)
    _collect(tmp_path, "s")
    at = events.index(("manifest", "collect"))
    assert events[at - 1] == ("durable", "collect:games.jsonl,shards,starts.txt,stats.json")
    assert events[at + 1] == ("fsync", "collect")


def _collect_with(tmp_path: Path, run: str, *, redo: bool = False, **changes: Any) -> tuple[dict[str, Any], Path]:
    """``_collect`` with changed settings (a different plan, or K processes) and the stage's ``redo``."""
    from dataclasses import replace

    from tests.test_simple_rl_collect_game_resume import _LINES, _settings
    from tests.simple_rl_helpers import save_tiny_checkpoint

    if not (tmp_path / "gen0.pt").exists():
        save_tiny_checkpoint(tmp_path / "gen0.pt")
    (tmp_path / "train.jsonl").write_text("".join(
        json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    gen = tmp_path / run / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=tmp_path / "gen0.pt",
                                           train_jsonl=tmp_path / "train.jsonl",
                                           settings=replace(_settings(), **changes), redo=redo)
    return stats, gen


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_finished_process_whose_games_file_is_gone_is_moved_aside_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """A missing file is damage like any other (Codex P2 on #1859: the pre-check raised FileNotFoundError)."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    (proc / "games.jsonl").unlink()
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, "games.jsonl", _inventory(proc))


def test_an_errno_less_read_error_is_damage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """An OSError without an errno is a library's content error (a torn archive), not an I/O error: damage."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    store = _store(proc / "shards")
    before = _inventory(proc)
    real, fired = collect_mod.sha256_tree, []

    def content_error(path: Path, *a: Any, **k: Any) -> Any:
        if Path(path) == store and not fired:  # once: the replay writes a new store at the same path
            fired.append(path)
            raise OSError("simulated content error")
        return real(path, *a, **k)

    monkeypatch.setattr(collect_mod, "sha256_tree", content_error)
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, "shard_00001", before)


class _OsWithRename:
    """``os`` with ``rename`` replaced (the collect module's view only)."""

    def __init__(self, rename: Callable[..., None]) -> None:
        self.rename = rename

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)


@pytest.mark.parametrize("at", ["before_the_rename", "after_the_rename", "before_the_record"])
def test_a_kill_at_the_move_aside_loses_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        at: str) -> None:
    """The move aside is ONE rename; its record is written after it. A kill on either side of the rename, or
    between it and the record, leaves every file whole, and the rerun seals the uninterrupted games."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    DAMAGE["chunk_zero"][0](proc / "shards")
    before = _inventory(proc)
    with monkeypatch.context() as mp:
        if at == "before_the_record":
            real_write = collect_mod.write_json_atomic

            def die_on_note(path: Path, *a: Any, **k: Any) -> Any:
                if Path(path).name == collect_mod.ASIDE_NOTE:
                    raise Killed
                return real_write(path, *a, **k)

            mp.setattr(collect_mod, "write_json_atomic", die_on_note)
        else:
            def rename(src: Any, dst: Any) -> None:
                if at == "after_the_rename":
                    os.rename(src, dst)
                raise Killed

            mp.setattr(collect_mod, "os", _OsWithRename(rename))
        with pytest.raises(Killed):
            _collect(tmp_path, "r")
    asides = sorted(proc.parent.parent.parent.glob("collect.discarded_*"))
    if at == "before_the_rename":
        assert not asides
        assert _inventory(proc) == before  # untouched
    else:
        assert not proc.exists()
        assert len(asides) == 1
        assert not (asides[0] / collect_mod.ASIDE_NOTE).exists()
    _assert_kept(before, proc.parent.parent.parent)
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    _same_games(gen, plain)
    _assert_kept(before, gen.parent)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    if at == "before_the_rename":
        assert "shard_00001.zarr" in moved["reason"]
    else:  # the directory is whole; only its reason was lost, and the seal says so
        assert moved["reason"].startswith("unrecorded")


def test_two_processes_damaged_in_the_same_second_are_each_moved_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    with monkeypatch.context() as mp:
        _kill_after_the_process_finished(mp)
        with pytest.raises(Killed):
            _collect_with(tmp_path, "r", collect_procs=2)
    procs = tmp_path / "r" / "gen_0001" / "collect" / "procs"
    before = {}
    for proc in (procs / "00", procs / "01"):
        _zero(_chunk(proc / "shards" / "shard_00000.zarr"))
        before.update({f"{proc.name}/{k}": v for k, v in _inventory(proc).items()})
    monkeypatch.setattr(collect_mod, "_utc_stamp", lambda: "20261208T000000Z")
    taken = procs.parent.with_name("collect.discarded_20261208T000000Z_p00")
    taken.mkdir()  # an EMPTY directory with process 0's name: a rename onto it would replace it
    stats, gen = _collect_with(tmp_path, "r", collect_procs=2)
    assert stats["games"] == len(_games_of(gen))
    names = sorted(m["moved_to"] for m in json.loads((gen / "manifest.json").read_text())["moved_aside"])
    assert names == [taken.name, f"{taken.name}-1", "collect.discarded_20261208T000000Z_p01"]
    assert taken.is_dir()
    _assert_kept(before, gen.parent)


def _games_of(gen: Path) -> list[str]:
    return [ln for ln in (gen / "games.jsonl").read_text().splitlines() if ln.strip()]


def test_an_unparsable_move_record_warns_and_the_seal_records_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=False)
    (proc.parent.parent / collect_mod.MOVED_ASIDE).write_bytes(b"")
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    assert any("WARNING" in ln and collect_mod.MOVED_ASIDE in ln for ln in capsys.readouterr().out.splitlines())
    _same_games(gen, plain)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved["earlier_record_unreadable"] == collect_mod.MOVED_ASIDE
    assert (gen / collect_mod.MOVED_ASIDE).read_bytes() == b""  # damaged: the seal keeps it (only why is recorded)


@pytest.mark.parametrize("attempt", ["healthy", "games_missing"])
def test_redo_with_a_changed_plan_moves_the_attempt_aside_never_deletes_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attempt: str) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=attempt == "games_missing")
    if attempt == "games_missing":
        (proc / "games.jsonl").unlink()
    gen = proc.parent.parent
    before = _tree(gen)
    with pytest.raises(RuntimeError, match="nothing was deleted or moved"):
        _collect_with(tmp_path, "r", sims=9)
    assert _tree(gen) == before
    stats, gen = _collect_with(tmp_path, "r", redo=True, sims=9)
    assert stats["games"] > 0
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert len(moved) == 1
    assert moved[0]["moved_to"].startswith("collect.replaced_")
    assert moved[0]["reason"] == "its plan differs in settings"
    assert _tree(gen.with_name(moved[0]["moved_to"])) == before  # moved whole, byte for byte


def test_redo_of_a_sealed_collect_moves_it_aside_with_its_manifest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shlex

    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv, _setup

    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    argv = _argv(run, openings, model_config)
    argv[argv.index("--generations") + 1] = "1"

    def die_in_train(*_a: Any, **_k: Any) -> None:
        raise Killed

    with monkeypatch.context() as mp:
        mp.setattr(simple_rl_loop, "do_train", die_in_train)
        with pytest.raises(Killed):
            simple_rl_loop.main(argv)
    gen = run / "gen_0001" / "collect"
    assert (gen / "manifest.json").is_file()  # sealed; its train is not
    expected = _tree(gen)
    expected[collect_mod.UNSEALED_MANIFEST] = expected.pop("manifest.json")
    command = simple_rl_loop.collect_redo_command(argv, 1)
    assert command is not None
    assert simple_rl_loop.main(shlex.split(command)[2:]) == 0
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert len(moved) == 1
    assert moved[0]["moved_to"].startswith("collect.replaced_")
    assert _tree(gen.with_name(moved[0]["moved_to"])) == expected  # the sealed collect whole, its manifest kept


def test_a_move_aside_survives_a_crash_before_the_new_plan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The move's record is written before the new plan.json, and a dir holding only that record is the
    start of an attempt, resumed without --redo: a crash between the two keeps the record and its reason."""
    _killed(tmp_path, monkeypatch, finished=False)
    real = collect_mod.write_json_atomic

    def die_on_plan(path: Path, *a: Any, **k: Any) -> Any:
        if Path(path).name == collect_mod.PLAN:
            raise Killed
        return real(path, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(collect_mod, "write_json_atomic", die_on_plan)
        with pytest.raises(Killed):
            _collect_with(tmp_path, "r", redo=True, sims=9)
    gen = tmp_path / "r" / "gen_0001" / "collect"
    assert [p.name for p in gen.iterdir()] == [collect_mod.MOVED_ASIDE]
    _, gen = _collect_with(tmp_path, "r", sims=9)  # no --redo needed
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert len(moved) == 1
    assert "plan differs in" in moved[0]["reason"]


def test_the_seal_lists_an_attempt_moved_aside_whose_record_was_lost(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash between the move (a rename) and its record: the seal still lists the sibling."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    lost = tmp_path / "r" / "gen_0001" / "collect.damaged_20261207T000000Z"
    lost.mkdir(parents=True)
    (lost / "games.jsonl").write_text("")
    _, gen = _collect(tmp_path, "r")
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert [m["moved_to"] for m in moved] == [lost.name]
    assert moved[0]["reason"].startswith("unrecorded")


def test_each_process_is_verified_once_before_any_process_starts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: Path) -> None:
    proc = _killed(tmp_path, monkeypatch, finished=True)
    DAMAGE["chunk_zero"][0](proc / "shards")
    calls: list[str] = []
    real_state, real_run = collect_mod._proc_state, collect_mod._run_procs
    at_start: list[list[str]] = []
    monkeypatch.setattr(collect_mod, "_proc_state", lambda d: calls.append(Path(d).name) or real_state(d))
    monkeypatch.setattr(collect_mod, "_run_procs", lambda todo: at_start.append(list(calls)) or real_run(todo))
    _, gen = _collect(tmp_path, "r")
    assert at_start == [["00"]]  # the pre-check's verdict is reused by the main loop
    _same_games(gen, plain)


def test_the_redo_command_of_a_run_is_its_collect_stage_for_that_generation() -> None:
    import shlex

    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv

    base = _argv(Path("run dir"), Path("open ings"), Path("tiny.json"))
    gi = base.index("--generations")
    head, tail = base[:gi], base[gi + 2:]
    variants = [
        [*head, "--generations", "18", *tail, "--allow-busy-gpu", "arm VA is live; 'quoted' $x"],
        [*head, "--generations=18", *tail, "--allow-busy-gpu=a b"],
        [*head, "--gen", "18", *tail, "--allow-busy", "why"],  # argparse abbreviations a run accepts
    ]
    p = simple_rl_loop.parser()
    for argv in variants:
        ran = p.parse_args(argv)
        command = simple_rl_loop.collect_redo_command(argv, 7)
        assert command is not None
        tokens = shlex.split(command)
        assert tokens[:2] == [sys.executable, str(Path(simple_rl_loop.__file__).resolve())]
        redo = p.parse_args(tokens[2:])
        assert (redo.command, redo.generation, redo.redo) == ("collect", 7, True)
        same = {k: v for k, v in vars(ran).items() if k not in ("command", "generations", "allow_busy_gpu")}
        assert {k: getattr(redo, k) for k in same} == same
    command = simple_rl_loop.collect_redo_command(variants[0], 7, "/launch dir")
    assert command is not None
    assert shlex.split(command)[:4] == ["cd", "/launch dir", "&&", sys.executable]  # relative paths stay valid
    collect = ["collect", *head[1:], *tail, "--generation", "3"]
    for argv in (collect, [*collect, "--redo"]):
        command = simple_rl_loop.collect_redo_command(argv, 3)
        assert command is not None
        assert shlex.split(command)[2:] == [*collect, "--redo"]  # kept verbatim, --redo once


def _stat_tree(root: Path) -> dict[str, tuple[bool, int, int, int]]:
    """Every path under ``root`` with (is dir, size, mtime, inode): readable without reading a mode-000 file."""
    return {str(p.relative_to(root)): (p.is_dir(), (st := p.stat()).st_size, st.st_mtime_ns, st.st_ino)
            for p in sorted(root.rglob("*"))}


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("victim", ["games", "chunk", "array_dir", "store_dir", "shards_dir"])
def test_an_unreadable_file_refuses_with_nothing_touched(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    """A file or directory that exists but cannot be read says nothing about its bytes: not damage. The resume
    refuses, naming it and the errno, before anything is moved, deleted or replayed (round-3 review: treating
    it as damage discarded six intact shards; round 5: a directory was skipped by ``rglob``, which shortened
    the digest into "damage")."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    path = {"games": proc / "games.jsonl", "chunk": _chunk(_store(proc / "shards")),
            "array_dir": _store(proc / "shards") / "x", "store_dir": _store(proc / "shards"),
            "shards_dir": proc / "shards"}[victim]
    mode = path.stat().st_mode
    before = _stat_tree(tmp_path / "r")  # the whole generation, taken while every path is readable
    path.chmod(0)
    try:
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            _collect(tmp_path, "r")
    finally:
        path.chmod(mode)
    assert _stat_tree(tmp_path / "r") == before
    assert str(path) in str(refused.value)
    assert "EACCES" in str(refused.value)


def test_an_io_error_refuses_with_nothing_touched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno

    proc = _killed(tmp_path, monkeypatch, finished=True)
    store = _store(proc / "shards")
    real = collect_mod.sha256_tree

    def eio(path: Path, *a: Any, **k: Any) -> Any:
        if Path(path) == store:
            raise OSError(errno.EIO, "Input/output error", str(store / "x" / "0.0"))
        return real(path, *a, **k)

    monkeypatch.setattr(collect_mod, "sha256_tree", eio)
    before = _stat_tree(tmp_path / "r")
    with pytest.raises(collect_mod.CollectUnreadable) as refused:
        _collect(tmp_path, "r")
    assert _stat_tree(tmp_path / "r") == before
    assert "shard_00001.zarr" in str(refused.value)
    assert "EIO" in str(refused.value)


@pytest.fixture(scope="module")
def killed_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run killed inside its first collect before done.json (process 0 is ``ordinary``), built once; each
    read-site case works on its own copy."""
    tmp = tmp_path_factory.mktemp("killed")
    shutil.copytree(_killed_template(False).name, tmp, dirs_exist_ok=True)
    return tmp / "r"


_BAD_UTF8 = b'{"a": "\xff\xfe"}'


def _wrapped_eacces(path: Path) -> ValueError:
    """A read error re-raised by a library as its own error (the producer seal's ``ValueError ... from exc``)."""
    import errno

    try:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))
    except PermissionError as exc:
        try:
            raise ValueError(f"cannot read attributes of {path}") from exc
        except ValueError as wrapped:
            return wrapped


def _legacy_records(shards: Path) -> None:
    for p in shards.glob("shard_*.commit.json"):
        old = json.loads(p.read_text())
        p.write_text(json.dumps({k: old[k] for k in ("rows", "games_lines", "games_sha256")}))


def _fail_on(mp: pytest.MonkeyPatch, owner: Any, name: str, victim: Path, error: Callable[[Path], Exception]) -> str:
    real = getattr(owner, name)

    def fail(path: Any, *a: Any, **k: Any) -> Any:
        if Path(path) == victim:
            raise error(victim)
        return real(path, *a, **k)

    mp.setattr(owner, name, fail)
    return victim.name


# case -> (inject(gen dir, process dir, monkeypatch) -> the file the outcome must name, expected outcome).
# The rule (``_read_damage``): an OSError with a non-missing errno anywhere in the exception chain refuses;
# anything else is damage. Each site is reached through its real caller below.
READ_SITES: dict[str, tuple[Callable[[Path, Path, pytest.MonkeyPatch], str], str]] = {
    # invalid UTF-8 (UnicodeDecodeError, a ValueError raised by read_text) in every JSON record
    "plan_utf8": (lambda g, p, mp: _put(g / collect_mod.PLAN, _BAD_UTF8), "damage"),
    "resumes_utf8": (lambda g, p, mp: _put(p / collect_mod.RESUMES, _BAD_UTF8), "damage"),
    "drained_utf8": (lambda g, p, mp: _put(p / collect_mod.DRAINED, _BAD_UTF8), "damage"),
    "done_utf8": (lambda g, p, mp: _put(p / collect_mod.PROC_DONE, _BAD_UTF8), "damage"),
    "commit_utf8": (lambda g, p, mp: _put(_commit(p / "shards"), _BAD_UTF8), "damage"),
    "moved_aside_utf8": (lambda g, p, mp: _put(g / collect_mod.MOVED_ASIDE, _BAD_UTF8), "damage"),
    "journal_utf8": (lambda g, p, mp: _put(p / collect_mod.JOURNAL, b'[{"i": 0, "p": 0, "m": 1, "x": "\xff"}]\n'),
                     "damage"),
    "aside_note_utf8": (lambda g, p, mp: _aside_note(g, _BAD_UTF8), "damage"),
    # a record that parses but lacks a field its reader takes (a bare KeyError), or is the wrong kind
    "commit_no_rows": (lambda g, p, mp: _put(_commit(p / "shards"), json.dumps(
        {k: v for k, v in json.loads(_commit(p / "shards").read_text()).items() if k != "rows"}).encode()), "damage"),
    "done_no_digest": (lambda g, p, mp: _put(p / collect_mod.PROC_DONE, b'{"shards": 3}'), "damage"),
    "drained_no_dealt": (lambda g, p, mp: _put(p / collect_mod.DRAINED, b'{"proc": 0}'), "damage"),
    "journal_no_move": (lambda g, p, mp: _put(p / collect_mod.JOURNAL, b'[{"i": 0, "p": 0}]\n'), "damage"),
    "aside_note_no_reason": (lambda g, p, mp: _aside_note(g, b'{"utc": null}'), "damage"),
    "plan_not_a_dict": (lambda g, p, mp: _put(g / collect_mod.PLAN, b"[]"), "damage"),
    # EOFError from a truncated npz (injected: a real truncation raises BadZipFile, covered by meta_truncated)
    "meta_eof": (lambda g, p, mp: _fail_on(mp, collect_mod.np, "load", _meta(p / "shards"),
                                           lambda v: EOFError("truncated")), "damage"),
    # a read error wrapped in a library's ValueError: the chain decides -> refuse
    "meta_digest_wrapped_eacces": (lambda g, p, mp: _fail_on(mp, collect_mod, "sha256_file", _meta(p / "shards"),
                                                             _wrapped_eacces), "refuse"),
    "legacy_zattrs_wrapped_eacces": (lambda g, p, mp: _legacy_records(p / "shards") or _fail_on(
        mp, _shard_module(), "open_shard_arrays", _store(p / "shards"),
        lambda v: _wrapped_eacces(v / "x" / ".zattrs")), "refuse"),
    # content of the wrong kind where a method would be called: damage (a TypeError), never an AttributeError,
    # which is a programming error and propagates
    "late_line_not_an_object": (lambda g, p, mp: _finished_with_tail(p, b"[1]\n"), "damage"),
    "unsealed_manifest_not_an_object": (lambda g, p, mp: _put(g / collect_mod.UNSEALED_MANIFEST, b"[]"), "damage"),
    # a library parsing malformed content under a legacy record: damage whatever it raises
    "legacy_zarray_not_an_object": (lambda g, p, mp: _legacy_records(p / "shards") or _put(
        _store(p / "shards") / "x" / ".zarray", b"[]").replace(".zarray", "shard_00001.zarr"), "damage"),
    "legacy_zattrs_not_an_object": (lambda g, p, mp: _legacy_records(p / "shards") or _put(
        _store(p / "shards") / "x" / ".zattrs", b"[]").replace(".zattrs", "shard_00001.zarr"), "damage"),
    "plan_eio": (lambda g, p, mp: _fail_on(mp, type(g), "read_text", g / collect_mod.PLAN,
                                           lambda v: OSError(5, "Input/output error", str(v))), "refuse"),
}


def _finished_with_tail(proc: Path, tail: bytes) -> str:
    """Make the killed process finished (a done.json that agrees with the disk) with ``tail`` appended to games.jsonl
    after its last commit record: done.json's digest covers it, so only the tail-line parse can object."""
    games = proc / collect_mod.GAMES
    games.write_bytes(games.read_bytes() + tail)
    (proc / collect_mod.PROC_DONE).write_text(_done(len(list((proc / "shards").glob("shard_*.zarr"))), games))
    return games.name


def _put(path: Path, body: bytes) -> str:
    path.write_bytes(body)
    return path.name


def _shard_module() -> Any:
    from chess_anti_engine.replay import shard

    return shard


def _aside_note(gen: Path, body: bytes) -> str:
    aside = gen.with_name(f"{gen.name}.discarded_20261208T000000Z_p00")
    aside.mkdir()
    (aside / collect_mod.ASIDE_NOTE).write_bytes(body)
    return "aside.json"


def _outcome(gen: Path, proc: Path, case: str) -> str:
    """The real caller of the case's read site, and the reason it gives (raises ``CollectUnreadable``)."""
    if case.startswith("moved_aside"):
        why = collect_mod._record_damage(gen / collect_mod.MOVED_ASIDE)
        [earlier] = collect_mod._earlier_moves(gen)
        assert earlier["why"] == why
        return str(why)
    if case.startswith("unsealed_manifest"):
        [earlier] = collect_mod._earlier_moves(gen)
        return str(earlier["why"])
    if case.startswith("aside_note"):
        [aside] = collect_mod._unrecorded_asides(gen, [])
        assert aside["reason"].startswith("unrecorded")
        return str(aside["reason"])
    if case.startswith(("plan", "resumes", "drained", "journal")):
        assert collect_mod._proc_state(proc)[0] == "ordinary"
        return str(collect_mod._unreplayable(gen))
    state, _, why = collect_mod._proc_state(proc)
    assert state == "damaged"
    return str(why)


@pytest.mark.parametrize("case", sorted(READ_SITES))
def test_every_read_site_classifies_by_the_one_rule(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, killed_run: Path, case: str) -> None:
    """Any exception at any read site of the predicate, ``_unreplayable``, the seal's tolerant readers or the
    legacy-record path goes through ``_read_damage``: a read error anywhere in the exception chain refuses with
    nothing touched; anything else (invalid UTF-8, a missing field, EOFError, ...) is damage, naming the file.
    Three rounds leaked a new exception type past a narrower ``except``; this closes the class."""
    run = tmp_path / "r"
    shutil.copytree(killed_run, run, symlinks=True)
    gen = run / "gen_0001" / "collect"
    proc = gen / "procs" / "00"
    inject, expected = READ_SITES[case]
    name = inject(gen, proc, monkeypatch)
    before = _stat_tree(tmp_path)
    if expected == "refuse":
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            _outcome(gen, proc, case)
        assert name in str(refused.value)
        assert "EACCES" in str(refused.value) or "EIO" in str(refused.value)
    else:
        why = _outcome(gen, proc, case)
        assert name in why
    assert _stat_tree(tmp_path) == before  # the whole run: nothing moved, deleted or rewritten


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-000 file")
def test_an_unreadable_zattrs_under_a_legacy_record_refuses(
        tmp_path: Path, killed_run: Path) -> None:
    """Codex on #1859: the producer seal re-raises an unreadable ``.zattrs`` as ``ValueError``; the chain walk
    still finds the EACCES, so the resume refuses instead of calling the shard damaged. A real mode-000 file."""
    run = tmp_path / "r"
    shutil.copytree(killed_run, run, symlinks=True)
    proc = run / "gen_0001" / "collect" / "procs" / "00"
    _legacy_records(proc / "shards")
    zattrs = _store(proc / "shards") / "x" / ".zattrs"
    assert zattrs.is_file()
    before = _stat_tree(tmp_path)
    zattrs.chmod(0)
    try:
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            collect_mod._proc_state(proc)
    finally:
        zattrs.chmod(0o644)
    assert _stat_tree(tmp_path) == before
    assert "EACCES" in str(refused.value)
    assert ".zattrs" in str(refused.value)


def test_invalid_utf8_in_the_plan_refuses_and_redo_moves_the_attempt_aside(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex on #1859: a ``UnicodeDecodeError`` from plan.json crashed the collect and blocked the changed-plan
    ``--redo`` that ``main`` handled. It is damage a resume cannot replay: refused with nothing touched, and
    ``--redo`` moves the attempt aside whole and collects the generation."""
    proc = _killed(tmp_path, monkeypatch, finished=False)
    gen = proc.parent.parent
    (gen / collect_mod.PLAN).write_bytes(_BAD_UTF8)
    before = _tree(gen)
    with pytest.raises(collect_mod.CollectUnreplayable, match=r"plan\.json"):
        _collect_with(tmp_path, "r", sims=9)
    assert _tree(gen) == before
    stats, gen = _collect_with(tmp_path, "r", redo=True, sims=9)
    assert stats["games"] > 0
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved["moved_to"].startswith("collect.damaged_")
    assert "plan.json" in moved["reason"]
    assert _tree(gen.with_name(moved["moved_to"])) == before  # moved whole, byte for byte


def test_an_unreadable_earlier_record_does_not_block_the_move(tmp_path: Path) -> None:
    for name in (collect_mod.UNSEALED_MANIFEST, collect_mod.MOVED_ASIDE):
        gen = tmp_path / name / "collect"
        gen.mkdir(parents=True)
        (gen / name).write_bytes(b"")
        (gen / "games.jsonl").write_text("{}\n")
        record = collect_mod._move_aside(gen, "why", "replaced")["moved_aside"]
        assert not gen.exists()
        assert record[0]["earlier_record_unreadable"] == name
        aside = gen.with_name(record[-1]["moved_to"])
        assert (aside / name).read_bytes() == b""  # kept as it was
        assert (aside / "games.jsonl").read_text() == "{}\n"


def test_a_collect_refused_for_buffer_full_flushes_sets_its_output_aside(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import itertools

    from chess_anti_engine.mcts import gumbel_c

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    calls = itertools.count()
    monkeypatch.setattr(gumbel_c, "buffer_full_flushes", lambda: 3 * next(calls))  # 3 during the play
    with pytest.raises(RuntimeError, match="buffer-full") as refused:
        _collect(tmp_path, "b")
    gen = tmp_path / "b" / "gen_0001" / "collect"
    [aside] = sorted(gen.parent.glob("collect.refused_*"))
    assert aside.name in str(refused.value)
    assert not (gen / "procs").exists()
    assert (aside / "00" / "games.jsonl").stat().st_size > 0  # procs/ renamed whole, not deleted
    assert len(list((aside / "00" / "shards").glob("shard_*.commit.json"))) > 0
    monkeypatch.setattr(gumbel_c, "buffer_full_flushes", lambda: 0)  # the cap fixed: the rerun seals
    _, gen = _collect(tmp_path, "b")
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert [m["moved_to"] for m in moved] == [aside.name]
    assert "buffer-full" in moved[0]["reason"]


def test_the_printed_command_with_relative_paths_redoes_the_original_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run launched with relative paths; its printed redo command, run from another directory, must seal the
    ORIGINAL run (round-3 review: without the cd it sealed a brand-new run where it was pasted)."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv, _setup

    _setup(tmp_path, monkeypatch)
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.chdir(launch)
    argv = _argv(Path("run"), Path("../openings"), Path("../tiny.json"))
    argv[argv.index("--generations") + 1] = "1"
    with monkeypatch.context() as mp:
        KILLS["before_done"](mp)
        with pytest.raises(Killed):
            simple_rl_loop.main(argv)
    gen = launch / "run" / "gen_0001" / "collect"
    _damage_unreplayable("plan", gen / "procs" / "00")
    with pytest.raises(SystemExit) as refused:
        simple_rl_loop.main(argv)
    command = str(refused.value).split("run: ", 1)[1]
    _run_as_printed(command, tmp_path)  # from tmp_path/elsewhere
    assert (gen / "manifest.json").is_file()  # the original run is the one sealed
    assert not (tmp_path / "elsewhere" / "run").exists()  # and nothing was made where it was pasted


def test_a_launch_from_a_deleted_directory_still_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """``os.getcwd()`` raises in a deleted directory: the invocation runs, and a redo command is printed
    without the ``cd``."""
    from scripts import simple_rl_loop

    def gone() -> str:
        raise FileNotFoundError(2, "No such file or directory")

    seen: list[Any] = []
    monkeypatch.setattr(simple_rl_loop.os, "getcwd", gone)
    monkeypatch.setattr(simple_rl_loop, "cmd_split", lambda a: seen.append(a.cwd) or 0)
    assert simple_rl_loop.main(["split-openings", "--book", "book.txt:8", "--out", "out"]) == 0
    assert seen == [None]
    command = simple_rl_loop.collect_redo_command(["collect", "--generation", "1"], 1, None)
    assert command is not None
    assert not command.startswith("cd ")


@pytest.mark.parametrize("change", ["gained_a_line", "lost_a_line"])
def test_a_games_file_changed_after_done_json_is_damage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        change: str) -> None:
    """games.jsonl no longer what done.json digested. A gained zero-row line is caught only by that digest
    (every commit record still verifies); a lost line is caught by the last commit record's games digest."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    games = proc / "games.jsonl"
    lines = games.read_text().splitlines(keepends=True)
    games.write_text("".join(lines) + json.dumps({"game_id": 999999, "rows": 0}) + "\n"
                     if change == "gained_a_line" else "".join(lines[:-1]))
    capsys.readouterr()
    _resume_and_check(tmp_path, plain, capsys, "games.jsonl", _inventory(proc))


def test_the_tree_digest_is_unchanged_for_a_readable_tree(tmp_path: Path) -> None:
    """``sha256_tree`` walks with ``os.walk`` (errors reported) instead of ``Path.rglob``: for every readable
    tree the digest must be byte-identical to the ``rglob`` one -- nested files, several directories, an empty
    directory, a hidden file, and names whose order differs between path parts and plain strings."""
    import hashlib

    from chess_anti_engine.simple_rl.common import sha256_file, sha256_tree

    def rglob_digest(root: Path) -> str:  # the implementation before #1859
        h = hashlib.sha256()
        for child in sorted(p for p in root.rglob("*") if p.is_file()):
            h.update(str(child.relative_to(root)).encode())
            h.update(b"\0")
            h.update(sha256_file(child).encode())
            h.update(b"\n")
        return h.hexdigest()

    root = tmp_path / "tree"
    for rel, body in {"a/b": "1", "a-c": "2", "a/z/deep/f.bin": "3", ".hidden": "4", "x/.zarray": "5",
                      "x/0.0": "6", "x/0.1": "7", "y/sub/0": "", "top": "8"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)
    (root / "empty_dir").mkdir()
    (root / "a" / "empty_too").mkdir()
    assert sha256_tree(root) == rglob_digest(root)
    assert sha256_tree(tmp_path / "missing") == rglob_digest(tmp_path / "missing")
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        (root / "x").chmod(0)
        try:
            with pytest.raises(PermissionError):
                sha256_tree(root)
        finally:
            (root / "x").chmod(0o755)


@pytest.mark.parametrize("site", ["commit_damage", "record_damage"])
@pytest.mark.parametrize("error", [NameError, UnboundLocalError, AttributeError, ImportError, AssertionError])
def test_a_programming_error_propagates_and_touches_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, killed_run: Path, site: str, error: type[Exception]) -> None:
    """A bug is not damage: it must never move a healthy process aside to be replayed (review of #1859: an
    AttributeError injected into ``_commit_damage`` did). It propagates from the site, nothing touched."""
    run = tmp_path / "r"
    shutil.copytree(killed_run, run, symlinks=True)
    gen = run / "gen_0001" / "collect"

    def bug(*_a: Any, **_k: Any) -> Any:
        raise error("injected")

    if site == "commit_damage":  # called inside _commit_damage, under the commit loop's handler
        monkeypatch.setattr(collect_mod, "_shard_damage", bug)
    else:  # a record's shape check, under _record_damage's handler
        monkeypatch.setitem(collect_mod._RECORD_SHAPE, collect_mod.PLAN, bug)
    before = _stat_tree(tmp_path)
    with pytest.raises(error, match="injected"):
        collect_mod._unreplayable(gen)
    assert _stat_tree(tmp_path) == before


def test_a_programming_error_in_a_healthy_finished_process_moves_nothing_aside(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reviewer's case end to end: a healthy finished process, an AttributeError injected into
    ``_commit_damage``; the collect stops with it and the process directory is not moved or replayed."""
    proc = _killed(tmp_path, monkeypatch, finished=True)

    def bug(*_a: Any, **_k: Any) -> Any:
        raise AttributeError("injected")

    monkeypatch.setattr(collect_mod, "_shard_damage", bug)
    before = _stat_tree(tmp_path / "r")
    with pytest.raises(AttributeError, match="injected"):
        _collect(tmp_path, "r")
    assert _stat_tree(tmp_path / "r") == before
    assert not list(proc.parent.parent.parent.glob("collect.discarded_*"))


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-000 file")
def test_an_unreadable_aside_note_at_the_seal_says_the_play_happened(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """A read error at the SEAL (after every game is played) refuses with wording that says so -- not "nothing was
    replayed" -- and the same command, once the cause is fixed, keeps the finished processes and seals."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    gen = tmp_path / "r" / "gen_0001" / "collect"
    aside = gen.with_name("collect.discarded_20261208T000000Z_p00")
    aside.mkdir(parents=True)
    note = aside / collect_mod.ASIDE_NOTE
    note.write_text(json.dumps({"reason": "an earlier test aside", "utc": None}))
    note.chmod(0)
    try:
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            _collect(tmp_path, "r")
    finally:
        note.chmod(0o644)
    message = str(refused.value)
    assert "aside.json" in message
    assert "EACCES" in message
    assert "NOT sealed" in message
    assert "nothing was moved, deleted or replayed" not in message
    assert not (gen / "manifest.json").exists()
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    assert "keeping finished collect process" in capsys.readouterr().out  # not played again
    _same_games(gen, plain)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved == {"moved_to": aside.name, "reason": "an earlier test aside", "utc": None}


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("victim", ["procs_dir", "collect_dir"])
def test_an_unreadable_procs_or_collect_directory_refuses_with_nothing_touched(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    """Mode 000 on ``procs/`` (``Path.exists()`` raised EACCES outside any handler, and a glob of it is silently
    empty) or on the collect directory itself refuses before anything is written, with the before-play wording."""
    proc = _killed(tmp_path, monkeypatch, finished=False)
    path = proc.parent if victim == "procs_dir" else proc.parent.parent
    before = _stat_tree(tmp_path / "r")
    path.chmod(0)
    try:
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            _collect(tmp_path, "r")
        if victim == "procs_dir":  # the predicate on its own too
            with pytest.raises(collect_mod.CollectUnreadable):
                collect_mod._proc_state(proc)
    finally:
        path.chmod(0o755)
    assert _stat_tree(tmp_path / "r") == before
    assert str(path) in str(refused.value)
    assert "EACCES" in str(refused.value)
    assert "nothing was moved, deleted or replayed" in str(refused.value)


# The reviewer's fuzz of #1883, kept: every JSON kind at the top level and at every field the resume or the seal
# dereferences, of every record file they read.
_KINDS: dict[str, Any] = {"list": [1, 2], "empty_list": [], "dict": {"k": 1}, "int": 7, "float": 1.5, "null": None,
                          "string": "ab", "true": True, "list_of_strings": ["a", "b"], "nested_list": [[1]]}


def _substitute(doc: Any, path: tuple[Any, ...], value: Any) -> Any:
    """``doc`` with ``value`` at ``path`` (keys and list indices), creating what is missing on the way."""
    import copy
    import itertools

    if not path:
        return value
    doc = copy.deepcopy(doc)
    cur = doc
    for key, nxt in itertools.pairwise(path):
        if isinstance(cur, list):
            while len(cur) <= key:
                cur.append([] if isinstance(nxt, int) else {})
        elif not isinstance(cur.get(key), (dict, list)):
            cur[key] = [] if isinstance(nxt, int) else {}
        cur = cur[key]
    if isinstance(cur, list):
        while len(cur) <= path[-1]:
            cur.append(None)
    cur[path[-1]] = value
    return doc


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run whose process 0 finished (done.json written) and whose driver died in the merge, built once."""
    tmp = tmp_path_factory.mktemp("finished")
    shutil.copytree(_killed_template(True).name, tmp, dirs_exist_ok=True)
    return tmp / "r"


_ASIDE = "collect.discarded_20261208T000000Z_p00"
_MOVE = {"moved_to": "collect.replaced_20261208T000000Z", "reason": "r", "utc": "u"}


def _seal_readers(gen: Path) -> None:
    """What the seal does with the move records and the asides (after all play), and the pre-move read."""
    collect_mod._earlier_moves(gen)
    recorded = collect_mod._earlier_moves(gen, collect_mod.REFUSED_AT_SEAL)
    json.dumps([*recorded, *collect_mod._unrecorded_asides(gen, recorded)])  # the manifest's moved_aside


def _resume_readers(gen: Path, consume: Callable[[], object]) -> None:
    """``_unreplayable`` (the pre-play check); a record it accepts must then survive its consumer."""
    if collect_mod._unreplayable(gen) is None:
        consume()


def _plan_consumers(gen: Path, real: dict[str, Any]) -> None:
    from tests.test_simple_rl_collect_game_resume import _settings

    plan = json.loads((gen / collect_mod.PLAN).read_text())
    _ = [k for k in sorted(set(plan) | set(real)) if plan.get(k) != real.get(k)]  # the differing-plan message
    try:
        collect_mod.refuse_draw_rule_change(plan, _settings())
    except ValueError as exc:  # its own refusal (a different, valid rule) is a refusal
        if "was played under" not in str(exc):
            raise


def _seal_tally_of(record: Any) -> object:
    return collect_mod._records_tally([record], set())


def _kept_consumers(record: Any) -> None:
    """What the seal does with a kept process's record: its drain check, then its tally."""
    if collect_mod._drain_tally([record]) is not None:
        raise RuntimeError("a finished record the seal would treat as a drain (unsealed on every rerun)")
    _seal_tally_of(record)


# record -> (run, file(gen, proc), base(gen, proc) or None = the file as written, fields, readers(gen, proc, real))
_FUZZED: dict[str, tuple[str, Callable[[Path, Path], Path], Callable[[Path, Path], Any] | None,
                         Callable[[Any], list[tuple[Any, ...]]], Callable[[Path, Path, Any], object]]] = {
    "done": ("finished", lambda g, p: p / collect_mod.PROC_DONE, None,
             lambda d: [(), *[(k,) for k in sorted({*d, "drained", "resumes", "cuda_graph_stats"})],
                        ("resumes", 0), ("resumes", 0, "kept_games"), ("cuda_graph_stats", "k")],
             lambda g, p, real: (lambda st: st[0] != "finished" or _kept_consumers(st[1]))(collect_mod._proc_state(p))),
    "commit": ("finished", lambda g, p: _commit(p / "shards"), None, lambda d: [(), *[(k,) for k in sorted(d)]],
               lambda g, p, real: collect_mod._proc_state(p)),
    "plan": ("killed", lambda g, p: g / collect_mod.PLAN, None,
             lambda d: [(), ("settings",), ("settings", "draw_rule"), ("procs",), ("procs", 0), ("procs", 0, "proc"),
                        ("procs", 0, "seed")],
             lambda g, p, real: (_resume_readers(g, lambda: _plan_consumers(g, real)),
                                 collect_mod._seed_mismatch(g, {}))),
    "resumes": ("killed", lambda g, p: p / collect_mod.RESUMES, lambda g, p: [{"attempt": 1, "kept_games": 1}],
                lambda d: [(), (0,), (0, "kept_games")],
                lambda g, p, real: _resume_readers(g, lambda: _seal_tally_of(json.loads(_done(
                    0, p / "games.jsonl", resumes=[*json.loads((p / collect_mod.RESUMES).read_text()),
                                                   {"kept_games": 0}]))))),
    "drained": ("killed", lambda g, p: p / collect_mod.DRAINED, lambda g, p: {"proc": 0, "dealt": 3},
                lambda d: [(), ("dealt",)],
                lambda g, p, real: _resume_readers(g, lambda: int(json.loads(
                    (p / collect_mod.DRAINED).read_text())["dealt"]))),
    "moved_aside": ("killed", lambda g, p: g / collect_mod.MOVED_ASIDE, lambda g, p: [_MOVE],
                    lambda d: [(), (0,), (0, "moved_to"), (0, "reason"), (0, "utc")],
                    lambda g, p, real: (collect_mod._record_damage(g / collect_mod.MOVED_ASIDE), _seal_readers(g))),
    "unsealed_manifest": ("killed", lambda g, p: g / collect_mod.UNSEALED_MANIFEST,
                          lambda g, p: {"moved_aside": [_MOVE]},
                          lambda d: [(), ("moved_aside",), ("moved_aside", 0), ("moved_aside", 0, "moved_to")],
                          lambda g, p, real: _seal_readers(g)),
    "aside_note": ("killed", lambda g, p: g.with_name(_ASIDE) / collect_mod.ASIDE_NOTE,
                   lambda g, p: {"reason": "r", "utc": "u"}, lambda d: [(), ("reason",), ("utc",)],
                   lambda g, p, real: _seal_readers(g)),
}
# JSON-lines records: one line, substituted the same way
_FUZZED_LINES: dict[str, tuple[str, Callable[[Path, Path], Path], Any, list[tuple[Any, ...]]]] = {
    "games_tail_line": ("finished", lambda g, p: p / collect_mod.GAMES, {"game_id": 999999, "rows": 0},
                        [(), ("rows",)]),
    "journal_line": ("killed", lambda g, p: p / collect_mod.JOURNAL, [{"i": 0, "p": 0, "m": 1}],
                     [(), (0,), (0, "i"), (0, "p"), (0, "m")]),
}


def _inventory_ids(root: Path) -> dict[str, tuple[bool, int, int]]:
    return {str(p.relative_to(root)): (p.is_dir(), (st := p.stat()).st_size, st.st_ino) for p in sorted(root.rglob("*"))}


@pytest.mark.parametrize("record", sorted([*_FUZZED, *_FUZZED_LINES]))
def test_no_record_kind_escapes_the_rule(record: str, killed_run: Path, finished_run: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Each JSON kind at the top level and at each dereferenced field of each record file the resume or the seal
    reads gives damage, a refusal, or a value its consumer can use -- never an escaped exception, never a deletion
    (#1883's review: a list ``moved_to`` crashed the seal on every rerun; a wrong-kind plan ``settings`` crashed
    the draw-rule check). Runs in place on the shared runs, restoring the record after each case."""
    from chess_anti_engine.simple_rl.common import sha256_file

    lines = record in _FUZZED_LINES
    run_name, file_of, base_of, fields_of, readers = (
        (_FUZZED_LINES[record][0], _FUZZED_LINES[record][1], None, lambda _d: [], lambda _g, _p, _r: None)
        if lines else _FUZZED[record])
    run = finished_run if run_name == "finished" else killed_run
    gen = run / "gen_0001" / "collect"
    proc = gen / "procs" / "00"
    path = file_of(gen, proc)
    path.parent.mkdir(exist_ok=True)
    made_dir = record == "aside_note"
    done_path = proc / collect_mod.PROC_DONE
    saved = {q: q.read_bytes() if q.exists() else None for q in (path, done_path)}
    real_plan = json.loads((gen / collect_mod.PLAN).read_text())
    if lines:
        base, fields = _FUZZED_LINES[record][2], _FUZZED_LINES[record][3]
    else:
        base = base_of(gen, proc) if base_of else json.loads(path.read_text())
        fields = fields_of(base)
    before = _inventory_ids(run)
    # No case writes inside a shard store (the digest of each is taken once, not again for each of the hundreds of cases).
    monkeypatch.setattr(collect_mod, "sha256_tree", functools.cache(collect_mod.sha256_tree))
    escapes = []
    try:
        for field in fields:
            for kind, value in _KINDS.items():
                doc = _substitute(base, field, value)
                if lines:
                    path.write_bytes((saved[path] or b"") + json.dumps(doc).encode() + b"\n")
                    if record == "games_tail_line":  # done.json's digest covers the tail: only its parse objects
                        done = json.loads(saved[done_path] or b"{}")
                        done_path.write_text(json.dumps({**done, "games_sha256": sha256_file(path)}))
                else:
                    path.write_text(json.dumps(doc))
                try:
                    if record == "games_tail_line":
                        state = collect_mod._proc_state(proc)
                        if state[0] == "finished":
                            _kept_consumers(state[1])
                    elif record == "journal_line":
                        _resume_readers(gen, lambda: None)
                    else:
                        readers(gen, proc, real_plan)
                except collect_mod.CollectUnreplayable:  # a refusal (CollectUnreadable is one too)
                    pass
                except Exception as exc:
                    escapes.append(f"{record}{list(field)}={kind}: {type(exc).__name__}: {exc}")
                for q, data in saved.items():
                    if data is None:
                        q.unlink(missing_ok=True)
                    else:
                        q.write_bytes(data)
    finally:
        for q, data in saved.items():
            if data is None:
                q.unlink(missing_ok=True)
            else:
                q.write_bytes(data)
    assert _inventory_ids(run) == before  # no case deleted or replaced anything (a restore cannot undo that)
    if made_dir:
        path.parent.rmdir()
    assert not escapes, f"{len(escapes)} escaped: " + "; ".join(escapes[:8])


def test_a_list_moved_to_is_recorded_as_unreadable_and_the_collect_seals(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """End to end (#1883's review, escape 1): a ``moved_to`` that is not a string is damage of a bookkeeping
    record. At the seal -- after all play -- a refusal would block the seal on every rerun until a hand edit, so
    it is the seal's documented handling instead: the record is listed as unreadable, the asides are still found
    by the sweep, nothing is deleted and the finished process is kept."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    gen = proc.parent.parent
    (gen / collect_mod.MOVED_ASIDE).write_text(json.dumps([{**_MOVE, "moved_to": ["not", "a", "name"]}]))
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert any("WARNING" in ln and collect_mod.MOVED_ASIDE in ln for ln in out.splitlines())  # before any play
    assert "keeping finished collect process" in out
    _same_games(gen, plain)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved["earlier_record_unreadable"] == collect_mod.MOVED_ASIDE
    assert "moved_to" not in moved
    assert json.loads((gen / collect_mod.MOVED_ASIDE).read_text())[0]["moved_to"] == ["not", "a", "name"]  # kept


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads a mode-000 file")
def test_an_unreadable_move_record_at_the_seal_says_the_play_happened(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """``moved_aside.json`` readable before play but not at the seal (#1883's review, mutant Y2): the refusal
    says the processes finished and the generation is not sealed, and the same command, once fixed, seals."""
    proc = _killed(tmp_path, monkeypatch, finished=False)
    gen = proc.parent.parent
    record = gen / collect_mod.MOVED_ASIDE
    record.write_text(json.dumps([_MOVE]))
    real_merge = collect_mod._merge_procs

    def merge_then_lose_access(gen_dir: Path, procs: int) -> int:
        n = real_merge(gen_dir, procs)
        record.chmod(0)
        return n

    with monkeypatch.context() as mp:
        mp.setattr(collect_mod, "_merge_procs", merge_then_lose_access)
        try:
            with pytest.raises(collect_mod.CollectUnreadable) as refused:
                _collect(tmp_path, "r")
        finally:
            record.chmod(0o644)
    message = str(refused.value)
    assert collect_mod.MOVED_ASIDE in message
    assert "EACCES" in message
    assert "NOT sealed" in message
    assert "nothing was moved, deleted or replayed" not in message
    assert not (gen / "manifest.json").exists()
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    assert "keeping finished collect process" in capsys.readouterr().out
    _same_games(gen, plain)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved == _MOVE


# The done.json shapes every writer in collect.py's history produced (#1890's review): the check must keep them all.
_OPTIONAL_DONE_FIELDS = ("started_at", "pause_intervals", "resumes", "games_this_attempt", "rows_this_attempt",
                         "games_per_hour", "repetition_reuse", "tt_stats", "resign", "leaf_rows_required",
                         "cuda_graphs", "evaluator_mode", "cuda_graph_stats", "eval_max_batch_realised",
                         "eval_chunk_rows_realised", "device", "model_device", "gumbel_search_calls",
                         "gumbel_leaf_batches")
_HISTORICAL_DONE: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    # 80281ea (before #1859), #1859, #1883 and #1890 write the same record
    "current_and_1859_1883": lambda d: d,
    # the scratch-loop pin 5bc99931f: no optional resign
    "scratch_pin_no_resign": lambda d: {k: v for k, v in d.items() if k != "resign"},
    # a7146ec (#1671, where collect.py's history starts): no repetition_reuse / tt_stats either
    "pr1671_no_counters": lambda d: {k: v for k, v in d.items() if k not in ("resign", "repetition_reuse",
                                                                             "tt_stats")},
    # a build without tt_stats()
    "tt_stats_null": lambda d: {**d, "tt_stats": None},
    # a process resumed at game granularity before it finished
    "with_a_resumes_history": lambda d: {**d, "resumes": [
        {"attempt": 1, "kept_games": 2, "kept_shards": 1, "kept_rows": 10, "replayed_dole_indices": [2],
         "previous_stop": "kill"}]},
    # only what the predicate and the seal read: every optional field absent
    "every_optional_field_absent": lambda d: {k: v for k, v in d.items() if k not in _OPTIONAL_DONE_FIELDS},
}


@pytest.mark.parametrize("shape", sorted(_HISTORICAL_DONE))
def test_every_historical_done_record_shape_is_kept(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        shape: str) -> None:
    """A finished process whose done.json has the shape of any writer in the history is KEPT, not damage, and
    the collect seals with the uninterrupted collect's games: the kept-record check reads only what the seal
    reads, and every optional field through ``.get``. Pins acceptance explicitly, not through a helper's gaps."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    done_path = proc / collect_mod.PROC_DONE
    record = _HISTORICAL_DONE[shape](json.loads(done_path.read_text()))
    done_path.write_text(json.dumps(record))
    state, kept, why = collect_mod._proc_state(proc)
    assert (state, why) == ("finished", None)
    assert kept == record
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert "keeping finished collect process(es) [0]" in out
    assert "WARNING" not in out
    _same_games(gen, plain)
    assert not list(gen.parent.glob("collect.discarded_*"))


@pytest.mark.parametrize("field", ["games", "rows"])
def test_a_kept_record_whose_counts_disagree_with_its_games_file_is_damage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        field: str) -> None:
    """A wrong value of the right kind (#1890's review, NOTE 1): ``games: 7`` made the seal fail "incomplete
    generation" on every rerun; a wrong ``rows`` went silently into the manifest. Both are checked against
    games.jsonl (covered by done.json's digest) before play: damage, moved aside whole and replayed -- the replay
    plays the same games, each from its own stream."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    done_path = proc / collect_mod.PROC_DONE
    done = json.loads(done_path.read_text())
    done_path.write_text(json.dumps({**done, field: int(done[field]) + 1}))
    capsys.readouterr()
    stats = _resume_and_check(tmp_path, plain, capsys, "done.json", _inventory(proc))
    assert stats["games"] == len(_games_of(tmp_path / "r" / "gen_0001" / "collect"))


def test_a_kept_record_with_another_seed_is_refused_and_redo_collects_it_whole(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: Path) -> None:
    """A kept done.json whose seed is not the one the plan gives that process went silently into the manifest.
    Its games may not be the plan's sample and the disk cannot say which side is wrong, so a replay (which would
    silently change the sample) is not chosen: the resume refuses before play, nothing touched, and ``--redo``
    moves the attempt aside whole and collects the generation."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    gen = proc.parent.parent
    done_path = proc / collect_mod.PROC_DONE
    done = json.loads(done_path.read_text())
    done_path.write_text(json.dumps({**done, "seed": int(done["seed"]) + 1}))
    before = _tree(gen)
    with pytest.raises(collect_mod.CollectUnreplayable, match="records seed") as refused:
        _collect(tmp_path, "r")
    assert "done.json" in str(refused.value)
    assert "nothing was moved or deleted" in str(refused.value)
    assert _tree(gen) == before
    stats, gen = _collect_with(tmp_path, "r", redo=True)
    assert stats["games"] > 0
    _same_games(gen, plain)
    [moved] = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved["moved_to"].startswith("collect.damaged_")
    assert "records seed" in moved["reason"]
    assert _tree(gen.with_name(moved["moved_to"])) == before  # moved whole, byte for byte


def test_a_kept_record_claiming_buffer_full_flushes_is_refused_at_the_seal_and_the_rerun_plays_fresh(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plain: Path) -> None:
    """``buffer_full_flushes`` has no evidence on disk to check it against, so a kept record's value is believed:
    the seal's flush gate refuses and sets ``procs/`` aside (never deleted), and the rerun plays every process
    fresh and seals -- a refusal once, not on every rerun."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    gen = proc.parent.parent
    done_path = proc / collect_mod.PROC_DONE
    done_path.write_text(json.dumps({**json.loads(done_path.read_text()), "buffer_full_flushes": 7}))
    before = _inventory(proc)
    with pytest.raises(RuntimeError, match="buffer-full"):
        _collect(tmp_path, "r")
    [refused] = sorted(gen.parent.glob("collect.refused_*"))
    _assert_kept(before, gen.parent)
    _, gen = _collect(tmp_path, "r")
    _same_games(gen, plain)
    moved = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert [m["moved_to"] for m in moved] == [refused.name]


@pytest.mark.parametrize("tamper", ["healthy", "games", "rows"])
def test_a_kept_process_with_a_resume_history_is_count_checked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path,
        tamper: str) -> None:
    """A kept done.json WITH a resume history -- where ``games`` / ``rows`` combine the kept and the replayed
    games -- is count-checked like any other (#1893's review: a mutant skipping the check for a resumed record
    survived every suite). Healthy: kept. A wrong count: damage, moved aside whole, replayed, and the collect seals
    with the uninterrupted collect's games."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    with monkeypatch.context() as mp:  # killed mid-play, then resumed and killed again after it finished
        KILLS["flush_before_commit"](mp)
        with pytest.raises(Killed):
            _collect(tmp_path, "r")
    with monkeypatch.context() as mp:
        _kill_after_the_process_finished(mp)
        with pytest.raises(Killed):
            _collect(tmp_path, "r")
    proc = tmp_path / "r" / "gen_0001" / "collect" / "procs" / "00"
    done_path = proc / collect_mod.PROC_DONE
    done = json.loads(done_path.read_text())
    assert done["resumes"]  # a resumed process ...
    assert int(done["resumes"][0]["kept_games"]) > 0  # ... that kept games
    assert collect_mod._proc_state(proc)[0] == "finished"
    if tamper != "healthy":
        done_path.write_text(json.dumps({**done, tamper: int(done[tamper]) + 1}))
        state, _, why = collect_mod._proc_state(proc)
        assert state == "damaged"
        assert why is not None
        assert "done.json" in why
    before = _inventory(proc)
    capsys.readouterr()
    _, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    _same_games(gen, plain)
    if tamper == "healthy":
        assert "keeping finished collect process(es) [0]" in out
        assert not list(gen.parent.glob("collect.discarded_*"))
    else:
        assert "keeping finished collect process" not in out
        assert len(list(gen.parent.glob("collect.discarded_*"))) == 1
        _assert_kept(before, gen.parent)


def test_a_kept_record_without_rows_is_damage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On purpose, an ABSENT ``rows`` is damage, not accepted: every done.json writer since #1671 writes it, so a
    record without it is not one a healthy process wrote, and damage is the safe class (a replay plays the same
    games). Accepting it would leave the record's rows unverified and recorded as whatever the seal guesses."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    done_path = proc / collect_mod.PROC_DONE
    done = json.loads(done_path.read_text())
    assert collect_mod._proc_state(proc)[0] == "finished"
    done_path.write_text(json.dumps({k: v for k, v in done.items() if k != "rows"}))
    state, _, why = collect_mod._proc_state(proc)
    assert state == "damaged"
    assert why is not None
    assert "done.json" in why
    assert "rows" in why
