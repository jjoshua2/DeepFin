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
import os
import shutil
import subprocess
import sys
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
    "meta_missing": (lambda s: _meta(s).unlink(), "shard_00001.meta.npz"),  # a genuinely missing file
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
    # The committed shards past the verified prefix and the original games.jsonl are set aside, not deleted.
    aside = [m for m in manifest["moved_aside"] if m["moved_to"].startswith("collect.discarded_")]
    assert len(aside) == 1
    assert name in aside[0]["reason"]
    assert rec["discarded_to"] == aside[0]["moved_to"]
    kept = gen.with_name(aside[0]["moved_to"])
    assert (kept / "shards" / f"shard_{_DAMAGED_SHARD + 1:05d}.commit.json").is_file()
    assert (kept / "shards" / f"shard_{_DAMAGED_SHARD + 1:05d}.zarr").is_dir()
    assert (kept / "games.jsonl").stat().st_size > 0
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


@pytest.mark.parametrize("kind", ["commit_zero", "meta_zero", "zgroup_zero", "chunk_zero", "every_file_zero",
                                  "meta_missing"])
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


def _damage_unreplayable(victim: str, proc: Path) -> Path:
    gen = proc.parent.parent
    path = {"resumes": proc / collect_mod.RESUMES, "drained": proc / collect_mod.DRAINED,
            "journal": proc / collect_mod.JOURNAL, "plan": gen / collect_mod.PLAN,
            "moved_aside": gen / collect_mod.MOVED_ASIDE}[victim]
    if victim == "journal":
        path.write_text('[{"i": 0, "p": 0}]\n' + "\0" * 40 + "\n")  # a complete line of NULs (a hang's hole)
    else:
        path.write_bytes(b"")
    return path


@pytest.mark.parametrize("victim", ["resumes", "drained", "journal", "plan", "moved_aside"])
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
    if victim == "moved_aside":  # the unreadable earlier record is recorded, not a reason to stay in place
        assert manifest["moved_aside"][0]["earlier_record_unreadable"] == collect_mod.MOVED_ASIDE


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
    assert collect_mod._proc_status(spec) == (collect_mod._proc_done(spec), None)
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
    record, why = collect_mod._proc_status(spec)
    assert record is None
    assert why is not None
    assert "shard_00001.meta.npz" in why
    meta.write_bytes(before)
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
    """``_collect`` with changed settings (a different plan) and the stage's ``redo``."""
    from dataclasses import replace

    from tests.test_simple_rl_collect_game_resume import _settings

    gen = tmp_path / run / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=tmp_path / "gen0.pt",
                                           train_jsonl=tmp_path / "train.jsonl",
                                           settings=replace(_settings(), **changes), redo=redo)
    return stats, gen


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_finished_process_whose_games_file_is_gone_is_replayed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], plain: Path) -> None:
    """Missing or unreadable process output is damage like any other: the process is replayed (Codex P2 on
    #1859: the pre-check raised FileNotFoundError before anything else could run)."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    (proc / "games.jsonl").unlink()
    capsys.readouterr()
    stats, gen = _collect(tmp_path, "r")
    out = capsys.readouterr().out
    assert "keeping finished collect process" not in out
    warning = [ln for ln in out.splitlines() if "WARNING" in ln and "collect process 0" in ln]
    assert warning, out[-2000:]
    assert "games.jsonl" in warning[0]
    _same_games(gen, plain)
    assert stats["procs"][0]["resumes"][-1]["kept_shards"] == 0  # no commit record verifies without its games
    manifest = json.loads((gen / "manifest.json").read_text())
    assert "games.jsonl" in manifest["resume_damage"]["0"][-1]
    [aside] = [m["moved_to"] for m in manifest["moved_aside"] if m["moved_to"].startswith("collect.discarded_")]
    assert (gen.with_name(aside) / "shards" / "shard_00000.commit.json").is_file()  # every committed shard kept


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
    real_status, real_run = collect_mod._proc_dir_status, collect_mod._run_procs
    at_start: list[list[str]] = []
    monkeypatch.setattr(collect_mod, "_proc_dir_status", lambda d: calls.append(Path(d).name) or real_status(d))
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
@pytest.mark.parametrize("victim", ["games", "chunk"])
def test_an_unreadable_file_refuses_with_nothing_touched(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, victim: str) -> None:
    """A file that exists but cannot be read says nothing about its bytes: not damage. The resume refuses,
    naming the file and the errno, before anything is moved, deleted or replayed (round-3 review: treating it
    as damage discarded six intact shards)."""
    proc = _killed(tmp_path, monkeypatch, finished=True)
    path = proc / "games.jsonl" if victim == "games" else _chunk(_store(proc / "shards"))
    path.chmod(0)
    before = _stat_tree(tmp_path / "r")
    try:
        with pytest.raises(collect_mod.CollectUnreadable) as refused:
            _collect(tmp_path, "r")
        assert _stat_tree(tmp_path / "r") == before
    finally:
        path.chmod(0o644)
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
    assert (aside / "procs" / "00" / "games.jsonl").stat().st_size > 0  # set aside, not deleted
    assert len(list((aside / "procs" / "00" / "shards").glob("shard_*.commit.json"))) > 0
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
