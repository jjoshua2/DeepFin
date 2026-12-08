"""simple_rl collect on several devices (``--collect-devices``).

Process k of ``--collect-procs`` K plays on ``collect_devices[k % N]``; the
seeds, opening slices and per-game streams are those of K alone. Without GPUs
the driver is given two CUDA devices and its processes are redirected to the
CPU at the process boundary (``_two_gpu_stand_in``): every decision up to the
spawn is the real one, and the rows must be bit-identical to a one-device
collect. What only real GPUs can show (each process's context on its own card,
memory per card, bf16 numerics across card models) is not claimed here.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint, scripted_stockfish
from tests.test_simple_rl_collect_procs import _openings

TWO_GPUS = ("cuda:0", "cuda:1")


def _settings(procs: int, devices: tuple[str, ...] = (), games: int = 4, device: str = "cpu") -> CollectSettings:
    return CollectSettings(games=games, concurrency=2, sims=8, max_plies=24, rows_per_shard=25, book_mix=(1.0,),
                           collect_procs=procs, seed=77, device=device, collect_devices=devices)


def _collect(tmp_path: Path, run: str, settings: CollectSettings) -> tuple[dict[str, Any], Path]:
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    gen = tmp_path / run / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt,
                                           train_jsonl=_openings(tmp_path), settings=settings)
    return stats, gen


def _two_gpu_stand_in(monkeypatch: pytest.MonkeyPatch) -> list[list[tuple[int, str]]]:
    """Let a driver configured for CUDA devices run on the CPU: the memory check
    reads a fake free card and each spawned process's settings are pointed at
    the CPU just before ``_run_procs`` starts it. Returns, per attempt, the
    (process, device) pairs the driver assigned."""
    real = collect_mod._run_procs
    assigned: list[list[tuple[int, str]]] = []

    def run(specs: list[collect_mod.ProcSpec]) -> list[dict[str, Any]]:
        assigned.append([(s.proc, s.settings.device) for s in specs])
        return real([replace(s, settings=replace(s.settings, device="cpu")) for s in specs])

    monkeypatch.setattr(collect_mod, "_run_procs", run)
    monkeypatch.setattr(collect_mod, "_gpu_memory", lambda *_a, **_k: (31 * 2**30, 32 * 2**30, "stand-in"))
    return assigned


# --------------------------------------------------------------------------
# mapping and refusals
# --------------------------------------------------------------------------

def test_processes_go_round_robin_over_the_devices() -> None:
    s = _settings(5, games=6, devices=("cuda:0", "cuda:1"), device="cuda")
    assert [collect_mod.proc_device(s, k) for k in range(5)] == ["cuda:0", "cuda:1", "cuda:0", "cuda:1", "cuda:0"]
    assert collect_mod.procs_per_device(s) == {"cuda:0": 3, "cuda:1": 2}
    # No list: every process on --device, exactly as before the flag.
    plain = _settings(3, device="cuda:1")
    assert [collect_mod.proc_device(plain, k) for k in range(3)] == ["cuda:1"] * 3
    assert collect_mod.procs_per_device(plain) == {"cuda:1": 3}


@pytest.mark.parametrize(("settings", "match"), [
    (_settings(2, ("cuda:0", "cuda:1"), device="cpu"), "is not a 'cpu' device"),
    (_settings(2, ("cpu", "cuda:0"), device="cpu"), "is not a 'cpu' device"),
    (_settings(2, ("cuda", "cuda:1"), device="cuda"), r"must name its index \(cuda:N\)"),
    (_settings(2, ("cuda:0", "cuda:0"), device="cuda"), "lists a device twice"),
    (_settings(1, ("cuda:0", "cuda:1"), device="cuda"), "a listed device would play nothing"),
    (_settings(2, ("cuda:0", "gpu7"), device="cuda"), "is not a device"),
    (_settings(2, ("cpu", "cpu:0"), device="cpu"), "the CPU is the one device 'cpu'"),
])
def test_a_device_list_that_would_not_be_used_as_written_is_refused(settings: CollectSettings, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        collect_mod.validate_settings(settings)


def test_a_valid_device_list_passes_validation() -> None:
    collect_mod.validate_settings(_settings(2, ("cpu",)))
    collect_mod.validate_settings(_settings(3, ("cuda:0", "cuda:1"), device="cuda"))
    collect_mod.validate_settings(_settings(3, ("cuda:1",), device="cuda:0"))


# --------------------------------------------------------------------------
# the real collect: placement changes nothing but placement
# --------------------------------------------------------------------------

def test_listed_devices_play_the_same_rows_and_each_process_gets_its_device(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    plain_stats, plain = _collect(tmp_path, "plain", _settings(3, games=6))
    one_stats, one = _collect(tmp_path, "one", _settings(3, ("cpu",), games=6))
    assigned = _two_gpu_stand_in(monkeypatch)
    two_stats, two = _collect(tmp_path, "two", _settings(3, TWO_GPUS, games=6, device="cuda"))
    assert assigned == [[(0, "cuda:0"), (1, "cuda:1"), (2, "cuda:0")]]
    digests = [content_digest(g) for g in (plain, one, two)]
    # One listed device equal to --device is no change at all, and two devices change only where processes ran.
    assert len({(d["content_sha256"], d["games_sha256"]) for d in digests}) == 1
    assert [p["device"] for p in plain_stats["procs"]] == ["cpu"] * 3
    assert [p["device"] for p in one_stats["procs"]] == ["cpu"] * 3
    assert all(p["model_device"] == "cpu" for p in plain_stats["procs"])  # observed, not just assigned
    assert [p["seed"] for p in two_stats["procs"]] == [p["seed"] for p in plain_stats["procs"]]
    manifest = json.loads((two / "manifest.json").read_text())
    assert manifest["config"]["settings"]["collect_devices"] == list(TWO_GPUS)
    assert manifest["config"]["settings"]["device"] == "cuda"  # the run's --device is not rewritten
    assert set(manifest["stats"]["gpu_memory_check"]["devices"]) == set(TWO_GPUS)


def test_a_failing_device_fails_the_collect_and_is_not_replaced_by_another(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", scripted_stockfish)
    assigned = _two_gpu_stand_in(monkeypatch)
    settings = _settings(2, TWO_GPUS, device="cuda")
    gen = tmp_path / "r" / "gen_0001" / "collect"
    # Process 1 (cuda:1) dies on its first engine query.
    monkeypatch.setenv("SIMPLE_RL_TEST_SF_SCRIPT", json.dumps({"1": {"do": "die"}}))
    with pytest.raises(RuntimeError, match=r"collect process\(es\) failed .*\(1, 1\)"):
        _collect(tmp_path, "r", settings)
    assert not (gen / "manifest.json").exists()
    assert not (gen / "procs" / "01" / "done.json").exists()  # its openings were not played elsewhere
    # The next attempt replays the failed process on ITS device.
    monkeypatch.delenv("SIMPLE_RL_TEST_SF_SCRIPT")
    stats, _ = _collect(tmp_path, "r", settings)
    assert (1, "cuda:1") in assigned[-1]
    assert set(assigned[-1]) <= {(0, "cuda:0"), (1, "cuda:1")}
    assert sorted(p["proc"] for p in stats["procs"]) == [0, 1]


def test_a_resume_on_another_device_list_keeps_the_finished_games(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    _, straight = _collect(tmp_path, "straight", _settings(2))
    monkeypatch.setattr(collect_mod, "_open_stockfish", scripted_stockfish)
    assigned = _two_gpu_stand_in(monkeypatch)
    gen = tmp_path / "r" / "gen_0001" / "collect"
    done0 = gen / "procs" / "00" / "done.json"
    # Process 1 (cuda:1) dies on its first engine query, once process 0 (cuda:0) has finished.
    monkeypatch.setenv("SIMPLE_RL_TEST_SF_SCRIPT", json.dumps({"1": {"after": str(done0), "do": "die"}}))
    with pytest.raises(RuntimeError, match="collect process"):
        _collect(tmp_path, "r", _settings(2, TWO_GPUS, device="cuda"))
    kept = {p.relative_to(gen): p.read_bytes() for p in (gen / "procs" / "00").rglob("*") if p.is_file()}
    assert done0.relative_to(gen) in kept
    monkeypatch.delenv("SIMPLE_RL_TEST_SF_SCRIPT")
    # Resume on the reversed list: process 0 is kept as it is, process 1 runs on its new device.
    seen: list[dict[Any, bytes]] = []
    real_merge = collect_mod._merge_procs

    def merge(gen_dir: Path, procs: int) -> int:
        seen.append({p.relative_to(gen): p.read_bytes() for p in (gen / "procs" / "00").rglob("*") if p.is_file()})
        return real_merge(gen_dir, procs)

    monkeypatch.setattr(collect_mod, "_merge_procs", merge)
    stats, _ = _collect(tmp_path, "r", _settings(2, ("cuda:1", "cuda:0"), device="cuda"))
    assert assigned[-1] == [(1, "cuda:0")]
    assert stats["procs_resumed"] == [0]
    assert seen == [kept]                                  # nothing of process 0 removed or rewritten
    assert content_digest(gen)["content_sha256"] == content_digest(straight)["content_sha256"]
    assert content_digest(gen)["games_sha256"] == content_digest(straight)["games_sha256"]


def test_a_model_that_is_not_on_its_assigned_device_is_refused() -> None:
    assert collect_mod.check_model_device("cpu", "cpu") == "cpu"
    assert collect_mod.check_model_device("cuda:1", "cuda:1") == "cuda:1"
    assert collect_mod.check_model_device("cuda", "cuda:0") == "cuda:0"   # bare cuda: whichever card is current
    for assigned, observed in (("cuda:1", "cuda:0"), ("cuda:0", "cpu"), ("cpu", "cuda:0")):
        with pytest.raises(RuntimeError, match=f"assigned '{assigned}' loaded its model on '{observed}'"):
            collect_mod.check_model_device(assigned, observed)


def test_the_collect_stage_passes_redo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(**kw: Any) -> dict[str, Any]:
        seen.update(kw)
        raise SystemExit(0)

    monkeypatch.setattr(simple_rl_loop, "collect_generation", fake)
    monkeypatch.setattr(simple_rl_loop, "playing_model", lambda *_a: tmp_path / "m.pt")  # the collect's resolver
    for flags, want in (([], False), (["--redo"], True)):
        a = _driver_args(tmp_path / "run", *flags)
        with pytest.raises(SystemExit):
            simple_rl_loop.do_collect(a, tmp_path / "run", 1)
        assert seen["redo"] is want


# --------------------------------------------------------------------------
# GPU memory: each device checked for its own processes
# --------------------------------------------------------------------------

def test_each_device_is_memory_checked_for_its_own_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    gib = 2**30
    free = {"cuda:0": 31 * gib, "cuda:1": 31 * gib}
    seen: list[tuple[str, int, Any]] = []

    def fake(s: CollectSettings, *, in_driver: Any = None) -> tuple[int, int, str]:
        seen.append((s.device, s.collect_procs, in_driver))
        return free[s.device], 32 * gib, "nvidia-smi"

    monkeypatch.setattr(collect_mod, "_gpu_memory", fake)
    base = replace(_settings(5, ("cuda:0", "cuda:1"), games=640, device="cuda"), concurrency=128, sims=64)
    record = collect_mod.check_vram(base)
    assert record is not None
    assert set(record["devices"]) == {"cuda:0", "cuda:1"}
    assert record["devices"]["cuda:0"]["collect_procs"] == 3
    assert record["devices"]["cuda:1"]["collect_procs"] == 2
    # Children play on every device: the driver must not open a CUDA context to read memory.
    assert seen == [("cuda:0", 3, False), ("cuda:1", 2, False)]
    # 3 x 128 fits a free card; the same 3 on a card with 5 GiB free is refused, naming it.
    free["cuda:0"] = 5 * gib
    with pytest.raises(ValueError, match=r"--collect-procs 3 on cuda:0 \(3 of 5 processes\).*at most 1 on each device"):
        collect_mod.check_vram(base)
    # Without a list: the one-device record, keys unchanged, K processes on --device.
    seen.clear()
    free["cuda:0"] = 31 * gib
    plain = collect_mod.check_vram(replace(base, collect_procs=3, collect_devices=(), device="cuda:0"))
    assert plain is not None
    assert "devices" not in plain
    assert plain["collect_procs"] == 3
    assert seen == [("cuda:0", 3, None)]


def test_a_spawned_process_makes_its_device_current(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    collect_mod.bind_current_cuda_device("cuda:1")
    collect_mod.bind_current_cuda_device("cpu")
    collect_mod.bind_current_cuda_device("cpu:0")
    assert calls == [1]


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def _driver_args(run_dir: Path, *extra: str, device: str = "cpu") -> Any:
    return simple_rl_loop.parser().parse_args(["collect", "--run-dir", str(run_dir), "--openings-dir", "x",
                                               "--generation", "1", "--device", device, *extra])


def test_the_driver_passes_the_list_and_scales_the_default_k_per_device(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    a = _driver_args(run_dir, "--collect-devices", "cuda:0, cuda:1", "--games", "512", device="cuda")
    assert simple_rl_loop.collect_settings(a).collect_devices == ("cuda:0", "cuda:1")
    # The CUDA default (3 x 128 above 16 sims) is per device.
    assert simple_rl_loop.resolve_collect_shape(a) == (6, 128)
    assert simple_rl_loop.resolve_collect_shape(_driver_args(run_dir, "--games", "512", device="cuda")) == (3, 128)
    # An explicit K is kept as given.
    assert simple_rl_loop.resolve_collect_procs(
        _driver_args(run_dir, "--collect-devices", "cuda:0,cuda:1", "--collect-procs", "4", device="cuda")) == 4
    assert simple_rl_loop.collect_settings(_driver_args(run_dir)).collect_devices == ()


def test_the_device_list_is_placement_not_a_pinned_or_arm_setting() -> None:
    from chess_anti_engine.simple_rl.reference import settings_diff

    assert "collect_devices" in simple_rl_loop.RUN_CONFIG_EXEMPT
    assert "collect_procs" not in simple_rl_loop.RUN_CONFIG_EXEMPT
    source = {"config": {"settings": json.loads(json.dumps(collect_mod.asdict(_settings(2))))}}
    assert settings_diff(source, _settings(2, ("cpu",))) == {}
