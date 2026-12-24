"""simple_rl collect with K processes (``--collect-procs``).

K processes each play a disjoint slice of the generation's openings with their
own seed and one manifest seals the merged collect. Covered here: the split and
seeds, a deterministic merged digest for a fixed (seed, K), resume after two
kills keeping finished processes, children (and the engines they start) dying
with the driver, the pause marker in every process, K pinned in run_config and
matched by arms, the VRAM refusal and the collect-level evaluator record.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish, save_tiny_checkpoint, scripted_stockfish

_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | c2c4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 c7c5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | b1c3 g8f6",
]
_REPO = Path(__file__).resolve().parents[1]


def _openings(tmp_path: Path) -> Path:
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    return path


def _settings(procs: int, games: int = 4) -> CollectSettings:
    return CollectSettings(games=games, concurrency=2, sims=8, max_plies=24, rows_per_shard=25, book_mix=(1.0,),
                           collect_procs=procs, seed=77)


def _collect(tmp_path: Path, run: str, procs: int, settings: CollectSettings | None = None,
             **kw: Any) -> tuple[dict[str, Any], Path]:
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    gen = tmp_path / run / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt,
                                           train_jsonl=_openings(tmp_path),
                                           settings=settings or _settings(procs), **kw)
    return stats, gen


def _games(gen: Path) -> list[dict[str, Any]]:
    return [json.loads(r) for r in (gen / "games.jsonl").read_text().splitlines() if r.strip()]


def test_split_is_disjoint_and_k1_keeps_the_one_process_seed() -> None:
    rows = [{"id": f"o{i}"} for i in range(10)]
    parts = [collect_mod.proc_openings(rows, k, 3) for k in range(3)]
    assert sorted(r["id"] for p in parts for r in p) == sorted(r["id"] for r in rows)
    assert all(not ({r["id"] for r in a} & {r["id"] for r in b}) for i, a in enumerate(parts) for b in parts[i + 1:])
    one = _settings(1)
    assert collect_mod.proc_seed(one, 5, 0) == collect_mod.seed_for(77, "collect", 5)
    three = _settings(3, games=6)
    seeds = {collect_mod.proc_seed(three, 5, k) for k in range(3)}
    assert len(seeds) == 3
    assert collect_mod.seed_for(77, "collect", 5) not in seeds


@pytest.mark.parametrize("procs", [0, 5])
def test_procs_outside_one_to_games_are_refused(procs: int) -> None:
    with pytest.raises(ValueError, match="--collect-procs"):
        collect_mod.validate_settings(_settings(procs))


def test_k2_collect_merges_deterministically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    a_stats, a = _collect(tmp_path, "a", 2)
    _, b = _collect(tmp_path, "b", 2)
    da, db = content_digest(a), content_digest(b)
    assert (da["content_sha256"], da["games_sha256"]) == (db["content_sha256"], db["games_sha256"])
    manifest = json.loads((a / "manifest.json").read_text())
    assert manifest["collect_procs"] == 2
    assert manifest["config"]["settings"]["collect_procs"] == 2
    assert manifest["seeds"]["collect_procs"] == [collect_mod.proc_seed(_settings(2), 1, k) for k in range(2)]
    assert [p["proc"] for p in a_stats["procs"]] == [0, 1]
    assert all(p["games"] == 2 and p["evaluator_mode"] == "eager_cpu" for p in a_stats["procs"])
    assert a_stats["buffer_full_flushes"] == 0
    assert a_stats["evaluator_mode"] == "eager_cpu"
    starts = (a / "starts.txt").read_text().splitlines()
    played = sorted(g["opening_id"] for g in _games(a))
    assert len(starts) == 4
    assert played == sorted(f"o{_LINES.index(ln)}" for ln in starts)
    assert len(set(played)) == 4  # no opening played twice across the processes
    assert not (a / "procs").exists()
    assert not (a / "plan.json").exists()
    # The cursor advances by --games exactly as for one process.
    assert manifest["opening_cursor"]["books"]["1"]["pos"] == 4
    # K = 1 is the same opening draw, a different RNG stream per game.
    _, one = _collect(tmp_path, "one", 1)
    assert (one / "starts.txt").read_text() == (a / "starts.txt").read_text()
    assert content_digest(one)["content_sha256"] != da["content_sha256"]


def test_a_killed_k2_collect_resumes_keeping_finished_processes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    _, straight = _collect(tmp_path, "straight", 2)

    monkeypatch.setattr(collect_mod, "_open_stockfish", scripted_stockfish)
    gen = tmp_path / "resumed" / "gen_0001" / "collect"
    done0 = gen / "procs" / "00" / "done.json"
    # Kill 1: process 1 dies once process 0 has finished.
    monkeypatch.setenv("SIMPLE_RL_TEST_SF_SCRIPT", json.dumps({"1": {"after": str(done0), "do": "die"}}))
    with pytest.raises(RuntimeError, match="collect process"):
        _collect(tmp_path, "resumed", 2)
    assert done0.is_file()
    assert not (gen / "procs" / "01" / "done.json").exists()
    kept = done0.read_text()
    # Kill 2: process 1 dies again at once; process 0 is not replayed.
    monkeypatch.setenv("SIMPLE_RL_TEST_SF_SCRIPT", json.dumps({"1": {"do": "die"}}))
    with pytest.raises(RuntimeError, match=r"\(1, 1\)"):
        _collect(tmp_path, "resumed", 2)
    assert done0.read_text() == kept
    # Kill 3: both processes finished, the parent dies before the manifest seals it.
    monkeypatch.delenv("SIMPLE_RL_TEST_SF_SCRIPT")
    real_manifest = collect_mod.write_manifest

    def die(*_a: Any, **_k: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(collect_mod, "write_manifest", die)
    with pytest.raises(KeyboardInterrupt):
        _collect(tmp_path, "resumed", 2)
    # That attempt kept process 0 and played only process 1: its stats (written
    # before the manifest) rate process 1's games over its own active time.
    partial = json.loads((gen / "stats.json").read_text())
    assert partial["procs_resumed"] == [0]
    fresh_games = partial["procs"][1]["games_this_attempt"]  # < 2 if kill 1 left committed games
    assert 0 < fresh_games <= 2
    assert partial["games_per_hour"] == pytest.approx(3600.0 * fresh_games / partial["active_seconds"])
    monkeypatch.setattr(collect_mod, "write_manifest", real_manifest)
    stats, _ = _collect(tmp_path, "resumed", 2)
    assert stats["procs_resumed"] == [0, 1]
    # no process played in this attempt: no rate to report (not games / merge time)
    assert stats["games_per_hour"] is None
    assert stats["rows_per_second"] is None
    assert stats["timing_independent"] is False
    # ...and no wall either: this attempt timed only the merge (the pilot's reseal
    # banked wall_seconds 2.3e-06). The play time is the slowest process's own wall.
    assert stats["wall_seconds"] is None
    assert stats["active_seconds"] is None
    assert stats["paused_seconds"] is None
    walls = [float(r["wall_seconds"]) for r in stats["procs"]]
    assert stats["slowest_process_wall_seconds"] == max(walls)
    assert stats["slowest_process_wall_seconds"] > 0.01
    if stats["procs_game_resumed"]:
        # Process 1 had committed games when it died: they were kept and the rest
        # replayed on a fresh seed (test_simple_rl_collect_game_resume), so only the
        # gates and the openings can match an uninterrupted collect.
        assert sorted(g["opening_id"] for g in _games(gen)) == sorted(g["opening_id"] for g in _games(straight))
    else:  # nothing kept: a plain restart on its own seed reproduces the rows
        assert content_digest(gen)["content_sha256"] == content_digest(straight)["content_sha256"]
        assert content_digest(gen)["games_sha256"] == content_digest(straight)["games_sha256"]


def test_a_changed_plan_is_refused_and_redone_whole_only_with_redo(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", scripted_stockfish)
    gen = tmp_path / "r" / "gen_0001" / "collect"
    done0 = gen / "procs" / "00" / "done.json"
    monkeypatch.setenv("SIMPLE_RL_TEST_SF_SCRIPT", json.dumps({"1": {"after": str(done0), "do": "die"}}))
    with pytest.raises(RuntimeError):
        _collect(tmp_path, "r", 2)
    monkeypatch.delenv("SIMPLE_RL_TEST_SF_SCRIPT")
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    kept = done0.read_bytes()
    # K changed: refused, naming what differs, and nothing of the K = 2 attempt is deleted.
    with pytest.raises(RuntimeError, match=r"plan differs in .*collect_procs.*nothing was deleted.*--redo"):
        _collect(tmp_path, "r", 1)
    assert done0.read_bytes() == kept
    stats, _ = _collect(tmp_path, "r", 1, redo=True)  # --redo: removed and collected whole
    assert stats["procs_resumed"] == []
    assert stats["collect_procs"] == 1


def _pause_once(gen: Path, procs: int, run_dir: Path, hold_s: float, log: dict[str, float]) -> threading.Thread:
    """Create <run>/PAUSE after the first finished game, wait until every process
    acknowledges (procs/<k>/PAUSED), hold ``hold_s``, then remove it."""
    def go() -> None:
        first = gen / "procs" / "00" / "games.jsonl"
        while not (first.exists() and first.read_text().strip()):
            time.sleep(0.02)
        (run_dir / "PAUSE").write_text("")
        acks = [gen / "procs" / f"{k:02d}" / "PAUSED" for k in range(procs)]
        while not all(a.exists() for a in acks):
            time.sleep(0.02)
        log["held"] = time.time()
        time.sleep(hold_s)
        log["released"] = time.time()
        (run_dir / "PAUSE").unlink()

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t


@pytest.mark.parametrize("procs", [1, 2])
def test_a_pause_holds_every_process_and_resumes_to_identical_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, procs: int) -> None:
    from chess_anti_engine.selfplay import network_turn

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    # Two waves or more per process, so games remain after the first ones end.
    settings = _settings(procs, games=8)
    _, plain = _collect(tmp_path, "plain", procs, settings)
    calls: list[float] = []
    real = network_turn._run_gumbel_root_many_c

    def counting(*a: Any, **k: Any) -> Any:
        calls.append(time.time())
        return real(*a, **k)

    monkeypatch.setattr(network_turn, "_run_gumbel_root_many_c", counting)  # seen in-process (K = 1)
    log: dict[str, float] = {}
    gen = tmp_path / "paused" / "gen_0001" / "collect"
    pauser = _pause_once(gen, procs, tmp_path / "paused", 2.0, log)
    stats, _ = _collect(tmp_path, "paused", procs, settings)
    pauser.join(5)
    assert content_digest(gen)["content_sha256"] == content_digest(plain)["content_sha256"]
    assert content_digest(gen)["games_sha256"] == content_digest(plain)["games_sha256"]
    assert stats["paused_seconds"] >= 2.0
    # the processes pause together: the union of their intervals, not the sum
    assert stats["paused_seconds"] < 2.0 + 1.5
    assert stats["timing_independent"] is False
    assert all(len(p["pause_intervals"]) == 1 for p in stats["procs"])
    assert stats["active_seconds"] <= stats["wall_seconds"] - 2.0
    # per-process clock of the final attempt: the wall includes the pause, the active field excludes it
    slowest = max(stats["procs"], key=lambda p: p["wall_seconds"])
    assert stats["slowest_process_wall_seconds"] == slowest["wall_seconds"]
    assert stats["slowest_process_active_seconds"] == pytest.approx(slowest["wall_seconds"] - slowest["paused_seconds"])
    assert stats["slowest_process_active_seconds"] <= stats["slowest_process_wall_seconds"] - 2.0
    if procs == 1:
        assert calls, "the counting search wrapper was not on the collect's path"
        assert not [c for c in calls if log["held"] <= c <= log["released"]], "a search ran during the pause"


def test_a_marker_present_at_start_holds_before_any_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    marker = tmp_path / "gpu_window"
    marker.write_text("")

    def release() -> None:
        ack = tmp_path / "p" / "gen_0001" / "collect" / "procs" / "00" / "PAUSED"
        while not ack.exists():
            time.sleep(0.02)
        time.sleep(1.0)
        marker.unlink()

    from chess_anti_engine.uci import model_loader

    loads: list[float] = []
    real_load = model_loader.load_model_from_checkpoint

    def recording_load(*a: Any, **k: Any) -> Any:
        loads.append(time.time())
        return real_load(*a, **k)

    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", recording_load)
    threading.Thread(target=release, daemon=True).start()
    stats, _ = _collect(tmp_path, "p", 1, pause_markers=(marker,))
    assert stats["paused_seconds"] >= 1.0
    assert stats["games"] == 4
    (proc,) = stats["procs"]
    (start, end), = proc["pause_intervals"]
    # the pre-load hold is inside the process clock, so its rate is not inflated
    assert proc["paused_seconds"] <= proc["wall_seconds"]
    assert start >= proc["started_at"]
    assert proc["games_per_hour"] < 3600.0 * 4 / 0.5
    assert loads, "the recording loader was not on the collect's path"
    assert min(loads) >= end, "the model was loaded (GPU work) before the pause ended"


_LAUNCHER = textwrap.dedent("""
    import sys
    from pathlib import Path
    sys.path.insert(0, {repo!r})
    from chess_anti_engine.simple_rl import collect as collect_mod
    from tests.simple_rl_helpers import save_tiny_checkpoint, scripted_stockfish


    def main() -> None:
        collect_mod._open_stockfish = scripted_stockfish
        tmp = Path({tmp!r})
        save_tiny_checkpoint(tmp / "gen0.pt")
        settings = collect_mod.CollectSettings(games=4, concurrency=2, sims=8, max_plies=24, rows_per_shard=25,
                                               book_mix=(1.0,), collect_procs=2, seed=77)
        collect_mod.collect_generation(gen_dir=tmp / "run" / "gen_0001" / "collect", generation=1,
                                       checkpoint=tmp / "gen0.pt", train_jsonl=tmp / "train.jsonl",
                                       settings=settings)


    if __name__ == "__main__":  # spawned children re-import this file as __mp_main__
        main()
""")


def _alive(pid: int) -> bool:
    """Running (not a zombie). A process can be reaped between any two of these
    steps: ``/proc/<pid>/stat`` then vanishes (FileNotFoundError), or reads as
    ESRCH once opened (ProcessLookupError, CI on PR #1587). Either means gone."""
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/<pid>/stat is Linux-only")
def test_alive_reads_a_process_reaped_mid_check_as_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The observer above must not raise when its target exits under it."""
    real_read_text = Path.read_text
    for error in (ProcessLookupError(3, "No such process"), FileNotFoundError(2, "gone")):
        def read_text(self: Path, *args: object, _error: OSError = error, **kwargs: object) -> str:
            if self == Path(f"/proc/{os.getpid()}/stat"):
                raise _error
            return real_read_text(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]

        monkeypatch.setattr(Path, "read_text", read_text)
        assert _alive(os.getpid()) is False
    monkeypatch.setattr(Path, "read_text", real_read_text)
    assert _alive(os.getpid()) is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent-death signal is Linux-only")
@pytest.mark.parametrize("how", ["SIGKILL", "SIGTERM", "child_fails"])
def test_no_collect_process_or_engine_outlives_the_driver(tmp_path: Path, how: str) -> None:
    _openings(tmp_path)
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    hang = {"do": "hang", "pid_dir": str(pid_dir)}
    script = {"0": hang, "1": ({"do": "die", "after": str(pid_dir / "go")} if how == "child_fails" else hang)}
    launcher = tmp_path / "launch.py"
    launcher.write_text(_LAUNCHER.format(repo=str(_REPO), tmp=str(tmp_path)))
    env = {**os.environ, "SIMPLE_RL_TEST_SF_SCRIPT": json.dumps(script), "PYTHONPATH": str(_REPO)}
    driver = subprocess.Popen([sys.executable, str(launcher)], env=env, cwd=str(_REPO))
    want = 1 if how == "child_fails" else 2
    deadline = time.monotonic() + 240
    while len(list(pid_dir.glob("sentinel_*"))) < want:
        assert driver.poll() is None, "the driver exited before its processes started"
        assert time.monotonic() < deadline, "collect processes never started their engines"
        time.sleep(0.2)
    pids = [int(p.read_text()) for p in pid_dir.iterdir() if p.name.startswith(("collect_", "sentinel_"))]
    assert all(_alive(p) for p in pids)
    if how == "child_fails":
        (pid_dir / "go").write_text("")
        assert driver.wait(timeout=120) != 0
    else:
        driver.send_signal(getattr(signal, how))
        driver.wait(timeout=60)
    deadline = time.monotonic() + 30
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.2)
    survivors = [p for p in pids if _alive(p)]
    for p in survivors:  # never leave them behind, even when failing
        with contextlib.suppress(ProcessLookupError):  # it may exit on its own meanwhile
            os.kill(p, signal.SIGKILL)
    assert not survivors, f"processes outlived the driver ({how}): {survivors}"


# --------------------------------------------------------------------------
# driver: default, pinning, arms; VRAM refusal; combined evaluator record
# --------------------------------------------------------------------------

def _driver_args(run_dir: Path, *extra: str, device: str = "cpu") -> Any:
    a = simple_rl_loop.parser().parse_args(["collect", "--run-dir", str(run_dir), "--openings-dir", "x",
                                            "--generation", "1", "--device", device, *extra])
    return a


def test_default_shape_follows_sims_and_a_pinned_value_wins(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    assert simple_rl_loop.resolve_collect_shape(_driver_args(run_dir)) == (1, 64)
    assert simple_rl_loop.resolve_collect_shape(_driver_args(run_dir, device="cuda")) == (3, 128)
    assert simple_rl_loop.resolve_collect_shape(_driver_args(run_dir, "--sims", "16", device="cuda")) == (8, 64)
    assert simple_rl_loop.resolve_collect_shape(
        _driver_args(run_dir, "--sims", "16", "--concurrency", "32", device="cuda")) == (8, 32)
    assert simple_rl_loop.resolve_collect_procs(_driver_args(run_dir, "--collect-procs", "2", device="cuda")) == 2
    run_dir.mkdir()
    # A run pinned before the flag existed resumes at the one process it ran with.
    (run_dir / simple_rl_loop.RUN_CONFIG).write_text(json.dumps({"settings": {"concurrency": 64}, "changes": []}))
    assert simple_rl_loop.resolve_collect_shape(_driver_args(run_dir, "--sims", "16", device="cuda")) == (1, 64)
    (run_dir / simple_rl_loop.RUN_CONFIG).write_text(json.dumps({"settings": {"collect_procs": 2}, "changes": []}))
    assert simple_rl_loop.resolve_collect_procs(_driver_args(run_dir, device="cuda")) == 2
    # An arm without the flag takes its source's value.
    source = tmp_path / "source"
    source.mkdir()
    (source / simple_rl_loop.RUN_CONFIG).write_text(json.dumps({"settings": {}, "changes": []}))
    arm = _driver_args(tmp_path / "arm", "--collect-from", str(source), device="cuda")
    assert simple_rl_loop.resolve_collect_procs(arm) == 1


def test_k_is_pinned_and_a_change_is_refused_on_resume(tmp_path: Path) -> None:
    openings = tmp_path / "openings"
    openings.mkdir()
    _openings(openings)
    model_config = tmp_path / "tiny.json"
    model_config.write_text(json.dumps(TINY_ARCH))
    run_dir = tmp_path / "run"
    argv = ["run", "--run-dir", str(run_dir), "--openings-dir", str(openings), "--random-init",
            "--model-config", str(model_config), "--generations", "0", "--games", "4", "--book-mix", "1.0",
            "--no-eval", "--seed", "77"]
    assert simple_rl_loop.main(argv) == 0
    assert json.loads((run_dir / "run_config.json").read_text())["settings"]["collect_procs"] == 1
    with pytest.raises(SystemExit, match="collect_procs"):
        simple_rl_loop.main([*argv, "--collect-procs", "2"])
    assert simple_rl_loop.main([*argv, "--collect-procs", "2", "--allow-config-change"]) == 0
    assert json.loads((run_dir / "run_config.json").read_text())["settings"]["collect_procs"] == 2
    assert simple_rl_loop.main(argv) == 0  # no flag: the pinned 2


def test_an_arm_must_match_the_source_k() -> None:
    from chess_anti_engine.simple_rl.reference import settings_diff

    old_source = {"config": {"settings": {k: v for k, v in collect_mod.asdict(_settings(1)).items()
                                          if k != "collect_procs"}}}
    old_source["config"]["settings"]["book_mix"] = [1.0]
    assert settings_diff(old_source, _settings(1)) == {}
    assert settings_diff(old_source, _settings(2)) == {"collect_procs": {"source": 1, "arm": 2}}


def test_vram_refusal_uses_free_memory_and_the_usable_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    gib = 2**30
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (5 * gib, 32 * gib, "nvidia-smi"))
    settings = replace(_settings(3, games=512), concurrency=128, sims=64, device="cuda")
    with pytest.raises(ValueError, match=r"--collect-procs 3 x --concurrency 128 .* pass --collect-procs 1 explicitly"):
        collect_mod.check_vram(settings)
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (31 * gib, 32 * gib, "torch"))
    record = collect_mod.check_vram(settings)  # Stage 3's driver shape: fits
    assert record is not None
    assert record["usable_gib"] == pytest.approx(0.83 * 32)
    assert record["source"] == "torch"  # the instrument that read the memory is on the record
    assert record["extrapolated"] is False  # 3 x 128 at 64 sims, 512-row forwards: a measured point
    assert record["extrapolated_because"] == []
    # 16 sims: the default 8 x 64 (measured 22.9 GB) fits; 8 x 96 (31.0 GB, ran
    # 22% slower) is past the usable limit although the card has 31 GiB free.
    eight = collect_mod.check_vram(replace(settings, collect_procs=8, concurrency=64, sims=16))
    assert eight is not None
    assert eight["extrapolated"] is True
    with pytest.raises(ValueError, match="usable limit"):
        collect_mod.check_vram(replace(settings, collect_procs=8, concurrency=96, sims=16))
    one = replace(settings, collect_procs=1)
    assert collect_mod.check_vram(replace(one, concurrency=256)) is not None
    with pytest.raises(ValueError, match="--eval-chunk-rows must be between 1 and 2048"):
        collect_mod.check_vram(replace(one, concurrency=512, eval_chunk_rows=16384))
    # A shape no process count fits is not told to use --collect-procs 1.
    with pytest.raises(ValueError, match="no process count fits at --concurrency 4096: lower") as err:
        collect_mod.check_vram(replace(one, concurrency=4096, games=8192))
    assert "pass --collect-procs" not in str(err.value)


def test_the_driver_of_k_processes_reads_gpu_memory_without_a_cuda_context(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    import torch

    def no_context(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("torch.cuda.mem_get_info would create a CUDA context in the driver")

    calls: list[list[str]] = []

    cards = "0, GPU-aaaa, 20480, 32607\n"

    def smi(cmd: list[str], **_k: Any) -> Any:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=cards, stderr="")

    monkeypatch.setattr(torch.cuda, "mem_get_info", no_context)
    monkeypatch.setattr(subprocess, "run", smi)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    settings = replace(_settings(3, games=512), device="cuda:0")
    assert collect_mod._gpu_memory(settings) == (20480 * 2**20, 32607 * 2**20, "nvidia-smi")
    assert calls
    assert calls[0][0] == "nvidia-smi"
    # K = 1 plays in the driver, which needs the context anyway
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (5, 9))
    assert collect_mod._gpu_memory(replace(settings, collect_procs=1)) == (5, 9, "torch")


def test_nvidia_smi_reads_the_card_torch_means_under_device_remapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch's cuda:N is the N-th CUDA_VISIBLE_DEVICES entry, in CUDA_DEVICE_ORDER;
    nvidia-smi numbers every card in PCI order. Read the right card or use torch."""
    import subprocess

    import torch

    cards = "0, GPU-aaaa, 1000, 24000\n1, GPU-bbbb, 2000, 32000\n2, GPU-cccc, 3000, 48000\n"
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_k: subprocess.CompletedProcess(cmd, 0, stdout=cards,
                                                                                           stderr=""))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (7, 8))
    settings = replace(_settings(3, games=512), device="cuda:1")

    def read() -> tuple[int, int, str]:
        return collect_mod._gpu_memory(settings)

    mib = 2**20
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert read() == (2000 * mib, 32000 * mib, "nvidia-smi")  # no remapping: cuda:1 is card 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert read() == (1000 * mib, 24000 * mib, "nvidia-smi")  # cuda:1 is the 2nd visible entry: card 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbb,GPU-cccc")
    monkeypatch.delenv("CUDA_DEVICE_ORDER")
    assert read() == (3000 * mib, 48000 * mib, "nvidia-smi")  # a UUID names the card in any order
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert read() == (7, 8, "torch")  # several cards in FASTEST_FIRST order: not nameable
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1234,MIG-5678")
    assert read() == (7, 8, "torch")  # a MIG slice: nvidia-smi cannot read it by --query-gpu
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert read() == (7, 8, "torch")  # cuda:1 is not visible at all


def test_default_shape_table_by_sims() -> None:
    assert collect_mod.default_collect_shape("cuda", 16) == (8, 64)
    assert collect_mod.default_collect_shape("cuda", 8) == (8, 64)
    assert collect_mod.default_collect_shape("cuda", 32) == (3, 128)
    assert collect_mod.default_collect_shape("cuda", 64) == (3, 128)
    assert collect_mod.default_collect_shape("cpu", 16) == (1, 64)


def test_combined_evaluator_record_fails_closed_on_disagreement() -> None:
    graph_stats = {"replays": 3, "eager_over_max_rows": 1, "max_rows": 512, "graphs": 2}
    base = {"cuda_graphs": True, "evaluator_mode": "cuda_graphs", "eval_max_batch_realised": 4096,
            "cuda_graph_stats": graph_stats}
    same = collect_mod._combined_evaluator_record([base, dict(base)])
    assert same["eval_max_batch_realised"] == 4096
    assert same["evaluator_mode"] == "cuda_graphs"
    # counters sum; the per-process captured-shape count does not
    assert same["cuda_graph_stats"] == {"replays": 6, "eager_over_max_rows": 2, "max_rows": 512, "graphs": 2}
    other = {**base, "cuda_graph_stats": {**graph_stats, "graphs": 3}}
    assert collect_mod._combined_evaluator_record([base, other])["cuda_graph_stats"]["graphs"] == [2, 3]
    odd = collect_mod._combined_evaluator_record([base, {**base, "eval_max_batch_realised": 2048,
                                                         "evaluator_mode": "eager", "cuda_graphs": False}])
    assert odd["eval_max_batch_realised"] is None
    assert odd["evaluator_mode"] == "mixed"
    assert not odd["cuda_graphs"]


def test_a_kept_process_is_reverified_by_its_games_digest(tmp_path: Path) -> None:
    spec = collect_mod.ProcSpec(
        proc=0, gen_dir=str(tmp_path), generation=1, checkpoint="", starts_path="", settings=_settings(1),
        openings=(), seed=0, sf_factory=None, torch_threads=1, run_dir=str(tmp_path), pause_markers=(),
        parent_pid=os.getpid())
    (spec.proc_dir / "shards").mkdir(parents=True)
    games = spec.proc_dir / "games.jsonl"
    games.write_text('{"game_id": 1}\n')
    (spec.proc_dir / "done.json").write_text(json.dumps(  # every field the seal reads of a kept process
        {"proc": 0, "seed": 0, "games": 1, "rows": 0, "shards": 0, "play_batch_games": 1, "wall_seconds": 1.0,
         "paused_seconds": 0.0, "buffer_full_flushes": 0, "games_sha256": collect_mod.sha256_file(games)}))
    assert collect_mod._proc_done(spec) is not None
    games.write_text('{"game_id": 1}\n{"game_id": 2}\n')  # tampered after done.json
    assert collect_mod._proc_done(spec) is None


def test_overlapping_or_missing_openings_across_processes_are_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    # Both processes get the first half: half the drawn openings twice, half never.
    monkeypatch.setattr(collect_mod, "proc_openings", lambda rows, _p, k: rows[:len(rows) // k])
    with pytest.raises(ValueError, match="openings played differ"):
        _collect(tmp_path, "overlap", 2)


def test_an_arm_of_a_source_without_run_config_takes_the_collect_manifest_shape(tmp_path: Path) -> None:
    """A retarget output has sealed collects but no run_config.json; its arm must
    not fall through to the default table (and then fail settings_diff)."""
    source = tmp_path / "retargeted"
    (source / "gen_0001" / "collect").mkdir(parents=True)
    (source / "gen_0001" / "collect" / "manifest.json").write_text(json.dumps(
        {"config": {"settings": {"collect_procs": 1, "concurrency": 96}}}))
    a = simple_rl_loop.parser().parse_args(
        ["train", "--run-dir", str(tmp_path / "arm"), "--openings-dir", str(tmp_path), "--generation", "1",
         "--collect-from", str(source), "--sims", "16", "--games", "512", "--device", "cuda"])
    assert simple_rl_loop.resolve_collect_shape(a) == (1, 96)
    # A later generation collected at another shape: the EARLIEST manifest wins
    # (generation 1's rows set the arm's shape), not the latest.
    (source / "gen_0002" / "collect").mkdir(parents=True)
    (source / "gen_0002" / "collect" / "manifest.json").write_text(json.dumps(
        {"config": {"settings": {"collect_procs": 3, "concurrency": 128}}}))
    assert simple_rl_loop.resolve_collect_shape(a) == (1, 96)
    legacy = tmp_path / "legacy"
    (legacy / "gen_0001" / "collect").mkdir(parents=True)
    (legacy / "gen_0001" / "collect" / "manifest.json").write_text(json.dumps({"config": {"settings": {}}}))
    a.collect_from = str(legacy)
    assert simple_rl_loop.resolve_collect_shape(a) == (1, 64)  # predates both keys


# Measured per-process peaks at the chunked fit shape (3 x 128 games, 64 sims; (peak - idle) / 3 from the
# operator's sampler): (topk, root full width, N) -> MiB. Banks chunk_meas_20261122 (N = 512, head 1e3a537f6)
# and chunk_meas2_20261122 (head 4943adea2).
_CHUNKED_PEAKS = {
    (16, False, 512): 2622, (16, True, 512): 2560, (32, True, 512): 2684,
    (32, True, 1024): 4291, (16, False, 1024): 3867,
    (32, True, 2048): 5838, (16, False, 2048): 6474,
}


def _fit_shape(topk: int, n: int, full_width: bool = False) -> CollectSettings:
    return replace(_settings(3, games=384), concurrency=128, sims=64, device="cuda", topk=topk, eval_chunk_rows=n,
                   root_full_width=full_width)


def test_vram_charge_covers_every_measured_chunked_peak_within_23_percent() -> None:
    """Predicted (x 1.10 safety) / measured is in [1.00, 1.23] at every measured chunked point, and the
    record is not extrapolated there: the refit is no longer ~3.2x conservative (8,381 MiB at N = 512)."""
    for (topk, full_width, n), measured in _CHUNKED_PEAKS.items():
        need, why = collect_mod.vram_charge(_fit_shape(topk, n, full_width))
        per = need / 3 * 1024
        assert measured <= per <= 1.23 * measured, (topk, n, per, measured)
        assert why == [], why
    # each RAW knot (before the x 1.10 safety factor) is at least the largest arm measured at its N, so the
    # safety factor never absorbs a knot set below a measurement
    for n in (512, 1024, 2048):
        top = max(m for (_t, _f, nn), m in _CHUNKED_PEAKS.items() if nn == n)
        assert collect_mod.vram_detail(64, 128, n, 4096)["knot_mib"] >= top, n
    # the charge follows the forward rows, not the topk's reservation (8,192 rows at topk 32 is measured)
    assert collect_mod.vram_need_gib(_fit_shape(32, 512)) == pytest.approx(collect_mod.vram_need_gib(_fit_shape(16, 512)))


def test_vram_marks_every_unmeasured_shape_extrapolated() -> None:
    fit = _fit_shape(16, 512)
    for other in (replace(fit, collect_procs=4),                   # 4 x 128: not measured yet
                  replace(fit, concurrency=192, games=576),        # 3 x 192: not measured yet
                  replace(fit, sims=16),
                  replace(fit, eval_chunk_rows=768),               # between the measured chunk sizes
                  replace(fit, topk=64),                           # a 16,384-row leaf reservation
                  replace(fit, topk=24, root_full_width=True),     # an arm not measured (rows as measured)
                  replace(fit, topk=32)):                          # topk 32 without full width: not measured
        need, why = collect_mod.vram_charge(other)
        assert why, other
        assert need >= collect_mod.vram_need_gib(fit) * (other.collect_procs / 3) - 1e-9
    # a reservation above the measured 8,192 rows is charged (0.02 MiB a row): topk 64 reserves 16,384
    assert collect_mod.vram_need_gib(replace(fit, topk=64)) == pytest.approx(
        collect_mod.vram_need_gib(fit) + 1.10 * 0.02 * (16384 - 8192) * 3 / 1024)


def test_the_memory_record_carries_every_term_of_the_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    gib = 2**30
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (31 * gib, 32 * gib, "torch"))
    rec = collect_mod.check_vram(_fit_shape(32, 1024, True))
    assert rec is not None
    assert (rec["knot_mib"], rec["line_ratio"], rec["forward_rows"], rec["leaf_rows"], rec["reserved_row_mib"]) == (
        pytest.approx(4291), pytest.approx(1.0), 1024, 8192, pytest.approx(0.0))
    assert rec["per_proc_mib"] == pytest.approx(4291)
    assert rec["need_gib"] == pytest.approx(rec["safety"] * rec["per_proc_mib"] * 3 / 1024)
    assert rec["line_floor_applied"] is False
    low = collect_mod.check_vram(replace(_fit_shape(16, 512), sims=16, collect_procs=8, concurrency=64))
    assert low is not None
    assert low["line_floor_applied"] is True
    assert low["per_proc_mib"] == pytest.approx(low["line_mib"])


def test_vram_model_refuses_the_shapes_that_went_over_the_card() -> None:
    """Model level (the forward rows these shapes ran are no longer configurable): each predicts more than
    the 5090's usable 26.43 GiB at its own K."""
    usable = 0.83 * 31.84

    def need(sims: int, boards: int, rows: int, leaf: int, k: int) -> float:
        return 1.10 * collect_mod.vram_per_proc_mib(sims, boards, rows, leaf)[0] * k / 1024
    assert need(64, 128, 16384, 16384, 1) > usable   # one process, 16,384-row eager forwards (28,515 MiB measured)
    assert need(41, 128, 5376, 5376, 3) > usable     # topk 21 at 41 sims, 3 x 128, 5,376-row forwards: aborted
    assert need(64, 128, 5300, 8192, 3) > usable     # topk 32 at 64 sims, 3 x 128, 5,300-row forwards: aborted
    # the unchunked eager points are the knots beyond 2,048 rows, charged as measured (fit shape, before x 1.10)
    assert collect_mod.vram_per_proc_mib(64, 128, 4096, 4096)[0] == pytest.approx(9061)
    assert collect_mod.vram_per_proc_mib(64, 128, 16384, 8192)[0] == pytest.approx(28515)
    assert need(16, 96, 512, 3072, 8) > usable       # 8 x 96 at 16 sims (31.0 GB, 22% slower)
    assert need(16, 64, 512, 2048, 8) <= usable      # 8 x 64 at 16 sims (22.9 GB): the 16-sim default
    for rows in (512, 1024, 2048):
        assert need(64, 128, rows, 8192, 3) <= usable  # Stage 3's driver shape at every measured N


# The scratch line's own settings and net, as the clock of 2026-12-24 measured them with six players and the compiled forward.
_PLAYERS = replace(_settings(6, games=3840), concurrency=128, sims=100, fast_sims=16, device="cuda", topk=16, search_heads_only=True,
                   eval_chunk_rows=512, forward_form="lean16_compiled")
_S256X8 = {"kind": "transformer", "embed_dim": 256, "embed_dim_by_layer": None, "num_layers": 8, "num_heads": 8, "ffn_mult": 1.5,
           "ffn_mult_by_layer": None, "use_smolgen": True, "smolgen_mode": "per_layer", "policy_encoding": "lc0_1858",
           "input_extra_features": "v2_threats"}


def _net(path: Path, *, parameters: int = 16_001_237, **arch: Any) -> Path:
    """A checkpoint of that many parameters which takes no room; one tensor stands in it twice, as the tied Smolgen weight does."""
    tied = torch.zeros(1000)
    torch.save({"model": {"a": torch.zeros(1).expand(parameters - 1000), "b": tied, "c": tied}, "arch": {**_S256X8, **arch}}, path)
    return path


def _card(monkeypatch: pytest.MonkeyPatch, used_gib: float) -> None:
    total = int(31.84 * 2**30)
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (total - int(used_gib * 2**30), total, "nvidia-smi"))


def test_eight_players_with_the_compiled_forward_are_charged_what_six_were_measured_at(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    net, eight = _net(tmp_path / "net.pt"), replace(_PLAYERS, collect_procs=8)
    _card(monkeypatch, 3.4)
    with pytest.raises(ValueError, match=r"needs about 28\.3 GiB"):       # no net named, or another one: the old charge
        collect_mod.check_vram(eight)
    six, more = collect_mod.check_vram(_PLAYERS, net), collect_mod.check_vram(eight, net)
    assert six is not None
    assert more is not None
    # five collects of six players peaked at 9,809 MiB on a card that held 3,425 without them
    measured = (9809 - 3425) / 6
    assert six["per_proc_mib"] == more["per_proc_mib"] == pytest.approx(measured, abs=0.1)
    assert more["safety"] >= 1.5
    assert more["need_gib"] == pytest.approx(8 * 1.5 * measured / 1024, rel=1e-3)
    assert (six["extrapolated"], more["extrapolated"]) == (False, True)
    assert more["extrapolated_because"] == ["--collect-procs 8 (measured: 6)"]
    assert more["charge"] == "compiled_players"
    # what a supervisor asks before it starts such a collect (run_checks.fits_the_card)
    assert [collect_mod.players_need_gib(x, net) for x in (_PLAYERS, eight)] == [six["need_gib"], more["need_gib"]]


def test_what_the_card_holds_already_counts_beside_the_compiled_players(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The players and whoever else is on the card stay together under the usable part of it; free memory alone would let them past."""
    net, eight = _net(tmp_path / "net.pt"), replace(_PLAYERS, collect_procs=8)
    _card(monkeypatch, 13.9)
    record = collect_mod.check_vram(eight, net)
    assert record is not None
    assert record["used_gib"] == pytest.approx(13.9)
    assert record["used_gib"] + record["need_gib"] <= 0.83 * 31.84
    _card(monkeypatch, 14.1)        # 17.7 GiB are free and 12.5 needed, but together they would pass the usable limit
    with pytest.raises(ValueError, match=r"needs about 12\.5 GiB"):
        collect_mod.check_vram(eight, net)


@pytest.mark.parametrize("change", [
    {"forward_form": "module"}, {"eval_chunk_rows": 1024}, {"eval_chunk_rows": 256}, {"concurrency": 129}, {"concurrency": 129, "games": 100}, {"sims": 101}, {"fast_sims": 101},
    {"collect_procs": 9}, {"topk": 32}, {"topk": 8}, {"root_full_width": True}, {"search_heads_only": False},
    {"eval_max_batch": 8192}], ids=str)
def test_one_step_outside_the_measured_players_has_the_old_charge(change: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    net = _net(tmp_path / "net.pt")
    assert collect_mod.compiled_players(replace(_PLAYERS, collect_procs=8), net)
    other = replace(_PLAYERS, **change)
    assert not collect_mod.compiled_players(other, net)
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (1000 * 2**30, 1000 * 2**30, "nvidia-smi"))
    old = collect_mod.check_vram(other)
    assert old is not None
    assert collect_mod.check_vram(other, net) == old
    assert collect_mod.players_need_gib(other, net) == old["need_gib"]


@pytest.mark.parametrize("change", [{"parameters": 16_001_238}, {"parameters": 16_002_237}, *({k: v} for k, v in {
    "kind": "other", "embed_dim": 384, "embed_dim_by_layer": [256] * 8, "num_layers": 12, "num_heads": 4, "ffn_mult": 4.0,
    "ffn_mult_by_layer": [1.5] * 8, "use_smolgen": False, "smolgen_mode": "shared", "policy_encoding": "lc0_4672",
    "input_extra_features": "none"}.items())], ids=str)
def test_another_net_has_the_old_charge(change: dict[str, Any], tmp_path: Path) -> None:
    assert not collect_mod.compiled_players(_PLAYERS, _net(tmp_path / "net.pt", **change))


def test_an_arch_key_that_is_absent_is_not_one_that_is_none(tmp_path: Path) -> None:
    net = _net(tmp_path / "net.pt")
    payload = torch.load(net, weights_only=True)
    assert payload["arch"].pop("embed_dim_by_layer") is None
    torch.save(payload, net)
    assert not collect_mod.compiled_players(_PLAYERS, net)


def test_a_refusal_names_the_factor_it_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    net, eight = _net(tmp_path / "net.pt"), replace(_PLAYERS, collect_procs=8)
    _card(monkeypatch, 20.0)
    with pytest.raises(ValueError, match=r"1\.6 GiB per process, fitted peak x 1\.5, extrapolated"):
        collect_mod.check_vram(eight, net)
    with pytest.raises(ValueError, match=r"3\.5 GiB per process, fitted peak x 1\.1, extrapolated"):
        collect_mod.check_vram(eight)


def test_a_shared_or_spread_collect_has_the_old_charge(tmp_path: Path) -> None:
    net = _net(tmp_path / "net.pt")
    assert not collect_mod.compiled_players(replace(_PLAYERS, collect_devices=("cuda:0", "cuda:1")), net)
    assert not collect_mod.compiled_players(replace(_PLAYERS, collect_evaluator="shared"), net)


def test_a_collect_names_its_net_to_the_memory_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The way there in a real collect: ``collect_generation`` hands the checkpoint on, or the new charge never applies."""
    seen: list[Any] = []

    def check(settings: CollectSettings, checkpoint: Path | None = None) -> None:
        seen.append((settings.collect_procs, checkpoint))
        raise KeyboardInterrupt
    monkeypatch.setattr(collect_mod, "check_vram", check)
    net = _net(tmp_path / "net.pt")
    with pytest.raises(KeyboardInterrupt):
        collect_mod.collect_generation(gen_dir=tmp_path / "run/gen_0001/collect", generation=1, checkpoint=net,
                                       train_jsonl=tmp_path / "none.jsonl", settings=replace(_settings(2), device="cpu"))
    assert seen == [(2, net)]


def test_eval_chunk_rows_above_the_measured_points_is_refused() -> None:
    wide = _fit_shape(32, 2048)
    for n in (2049, 4096, 5300, 8192):
        with pytest.raises(ValueError, match="--eval-chunk-rows must be between 1 and 2048"):
            collect_mod.vram_need_gib(replace(wide, eval_chunk_rows=n))
        with pytest.raises(ValueError, match="--eval-chunk-rows must be between 1 and 2048"):
            collect_mod.validate_settings(replace(wide, eval_chunk_rows=n))


def test_eval_chunk_rows_reaches_the_evaluator_and_its_record(monkeypatch: pytest.MonkeyPatch) -> None:
    import chess_anti_engine.inference as inference

    seen: dict[str, Any] = {}

    class Recorder:
        def __init__(self, _model: Any, **kw: Any) -> None:
            seen.update(kw)
            self.forward_chunk_rows = kw["forward_chunk_rows"]
            self._max_batch = kw["max_batch"]
            self.cuda_graphs = True
            self.cuda_graph_stats = {"replays": 1}

    monkeypatch.setattr(inference, "DirectGPUEvaluator", Recorder)
    settings = replace(_settings(1), device="cuda")
    ev = collect_mod._evaluator(object(), settings)
    assert (seen["forward_chunk_rows"], seen["cuda_graph_max_rows"]) == (512, 512)
    assert collect_mod.evaluator_graph_record(ev)["eval_chunk_rows_realised"] == 512
    ev = collect_mod._evaluator(object(), replace(settings, eval_chunk_rows=1024))
    assert seen["forward_chunk_rows"] == 1024
    assert collect_mod.evaluator_graph_record(ev)["eval_chunk_rows_realised"] == 1024
    with pytest.raises(ValueError, match="--eval-chunk-rows"):
        collect_mod.validate_settings(replace(settings, eval_chunk_rows=0))
    recs = [collect_mod.evaluator_graph_record(ev)] * 2
    assert collect_mod._combined_evaluator_record(recs)["eval_chunk_rows_realised"] == 1024


def test_the_cli_flag_reaches_collect_settings() -> None:
    a = simple_rl_loop.parser().parse_args(
        ["collect", "--run-dir", "x", "--generation", "1", "--openings-dir", "o", "--eval-chunk-rows", "2048"])
    assert simple_rl_loop.collect_settings(a).eval_chunk_rows == 2048


def test_search_heads_only_real_collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Observe actual CPU forwards and the evaluator construction boundary, then compare all games and rows."""
    from chess_anti_engine.model.transformer import ChessNet

    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    original = collect_mod._evaluator
    before: list[bool] = []
    seen: list[set[str]] = []

    def build(model: ChessNet, settings: CollectSettings) -> Any:
        before.append(model._inference_only)
        model.register_forward_hook(lambda _m, _x, out: seen.append(set(out)))
        return original(model, settings)

    monkeypatch.setattr(collect_mod, "_evaluator", build)
    full, a = _collect(tmp_path, "full", 1)
    assert seen
    assert all({"policy_own", "wdl", "policy_soft", "volatility"} <= keys for keys in seen)
    assert "search_heads_only_realised" not in full
    assert "search_heads_only" not in json.loads((a / "manifest.json").read_text())["config"]["settings"]
    seen.clear()
    two, b = _collect(tmp_path, "two", 1, replace(_settings(1), search_heads_only=True))
    assert before == [False, True]
    assert seen
    assert all(keys == {"policy_own", "wdl"} for keys in seen)
    assert two["search_heads_only_realised"] is True
    assert two["procs"][0]["search_heads_only_realised"] is True
    assert json.loads((b / "manifest.json").read_text())["config"]["settings"]["search_heads_only"] is True
    for key in ("content_sha256", "games_sha256"):
        assert content_digest(a)[key] == content_digest(b)[key]


def test_search_heads_only_identity(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.reference import settings_diff

    full = _driver_args(tmp_path)
    two = _driver_args(tmp_path, "--search-heads-only")
    assert not simple_rl_loop.collect_settings(full).search_heads_only
    assert simple_rl_loop.collect_settings(two).search_heads_only
    simple_rl_loop.check_run_config(full, tmp_path)
    path = tmp_path / simple_rl_loop.RUN_CONFIG
    assert "search_heads_only" not in json.loads(path.read_text())["settings"]
    simple_rl_loop.check_run_config(full, tmp_path)
    with pytest.raises(SystemExit, match="search_heads_only"):
        simple_rl_loop.check_run_config(two, tmp_path)
    two.allow_config_change = True
    simple_rl_loop.check_run_config(two, tmp_path)
    assert json.loads(path.read_text())["settings"]["search_heads_only"] is True
    with pytest.raises(SystemExit, match="search_heads_only"):
        simple_rl_loop.check_run_config(full, tmp_path)

    settings = _settings(1)
    opt = replace(settings, search_heads_only=True)
    old = collect_mod._plan(settings, 1, path, [], None)
    new = collect_mod._plan(opt, 1, path, [], None)
    assert "search_heads_only" not in old["settings"]
    assert new["settings"]["search_heads_only"] is True
    assert settings_diff({"config": old}, settings) == {}
    assert settings_diff({"config": old}, opt) == {"search_heads_only": {"source": False, "arm": True}}
    assert settings_diff({"config": new}, settings) == {"search_heads_only": {"source": True, "arm": False}}


def test_missing_heads_readback_cannot_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    run = collect_mod._run_procs

    def damaged(specs: list[collect_mod.ProcSpec]) -> list[dict[str, Any]]:
        records = run(specs)
        records[0].pop("search_heads_only_realised")
        return records

    monkeypatch.setattr(collect_mod, "_run_procs", damaged)
    with pytest.raises(ValueError, match="search-heads-only"):
        _collect(tmp_path, "two", 1, replace(_settings(1, games=2), search_heads_only=True))
    assert not (tmp_path / "two/gen_0001/collect/manifest.json").exists()


@pytest.mark.parametrize(("opt", "damage"), [(False, False), (False, True), (True, False), (True, True)])
def test_kept_head_mode_matches_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     opt: bool, damage: bool) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    settings = replace(_settings(1, games=2), search_heads_only=opt)
    run = collect_mod._run_procs
    saved = []

    def interrupt(specs: list[collect_mod.ProcSpec]) -> list[dict[str, Any]]:
        run(specs)
        saved.extend(specs)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(collect_mod, "_run_procs", interrupt)
        with pytest.raises(InterruptedError):
            _collect(tmp_path, "r", 1, settings)

    [spec] = saved
    path = spec.proc_dir / collect_mod.PROC_DONE
    record = json.loads(path.read_text())
    assert ("search_heads_only_realised" in record) is opt
    if damage:
        if opt:
            del record["search_heads_only_realised"]
        else:
            record["search_heads_only_realised"] = True
        path.write_text(json.dumps(record))
    assert (collect_mod._proc_done(spec) is None) is damage
    stats, _ = _collect(tmp_path, "r", 1, settings)
    assert stats["procs_resumed"] == ([] if damage else [0])
    assert stats.get("search_heads_only_realised", False) is opt
