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
``test_simple_rl_collect_damage_records.py`` goes on with the move aside and the records.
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


def _play_plain(tmp: Path) -> Path:
    """The uninterrupted collect the resumed ones must equal."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
        return _collect(tmp, "plain")[1]


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _play_plain(tmp_path_factory.mktemp("plain"))


def _kill_after_the_process_finished(mp: pytest.MonkeyPatch) -> None:
    """done.json is written; the driver dies in the merge (before anything is sealed)."""
    def die(*_a: Any, **_k: Any) -> int:
        raise Killed

    mp.setattr(collect_mod, "_merge_procs", die)


def _play_killed(tmp: Path, finished: bool) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
        (_kill_after_the_process_finished if finished else KILLS["before_done"])(mp)
        with pytest.raises(Killed):
            _collect(tmp, "r")


@functools.cache
def _killed_template(finished: bool) -> tempfile.TemporaryDirectory[str]:
    """A run killed at that point, played once per session: ``_killed`` hands out copies and nothing writes here.
    (A killed run names no path of its own, so a copy resumes like the original.)"""
    made = tempfile.TemporaryDirectory(prefix="killed-collect-")
    _play_killed(Path(made.name), finished)
    return made


def _killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, finished: bool, in_place: bool = False) -> Path:
    """The test's own killed run (checkpoint and openings included), and the engine its resume uses: a copy, or
    with ``in_place`` one played here."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    if in_place:
        _play_killed(tmp_path, finished)
    else:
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
    # One kind damages the very files this process wrote and digested, so a digest remembered by path would show.
    proc = _killed(tmp_path, monkeypatch, finished=True, in_place=kind == "chunk_zero")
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
