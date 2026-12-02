"""One seat-balanced arena read split across devices: one seat process per card.

Without GPUs the two seats of a small real read (tiny nets, CPU) are played
(i) one after the other and (ii) at the same time in two independent processes,
as a caller launches one ``arena_standard.py --device cuda:N`` per card. Every
game must be identical. The result rows are then relabelled as the rows of
cuda:0 / cuda:1 of one card model -- ``device``, ``device_identity`` and the
``eval_max_batch_realised`` a hoisted CUDA run records, and each game row's
``device_identity_sha256`` to match; moves, scores and results are not touched --
and the pool must give the same contrast as the one-device read,
with the cross-device comparison recorded. What only two real cards can show
(bit-identity across cards of one model, contexts, memory) is not claimed here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import chess
import pytest

from chess_anti_engine.eval import device_identity as ident_mod
from scripts import arena_seat_balanced_pool as pool_mod
from tests.simple_rl_helpers import save_tiny_checkpoint

REPO = Path(__file__).resolve().parents[1]
GPU = {"type": "cuda", "torch": "2.10.0+cu128", "torch_cuda": "12.8", "name": "NVIDIA GeForce RTX 5090",
       "capability": [12, 0], "total_memory_mib": 32607, "multi_processor_count": 170, "cudnn": 91002,
       "driver_version": "581.57"}


def _inputs(tmp: Path) -> tuple[Path, Path, Path]:
    arm, base = tmp / "arm.pt", tmp / "base.pt"
    save_tiny_checkpoint(arm, seed=0)
    save_tiny_checkpoint(base, seed=1)
    fens = []
    for move in ("e2e4", "d2d4", "c2c4", "g1f3"):
        board = chess.Board()
        board.push_uci(move)
        fens.append(board.fen())
    openings = tmp / "fens.txt"
    openings.write_text("\n".join(fens) + "\n")
    return arm, base, openings


def _seat(tmp: Path, seat: str, arm: Path, base: Path, openings: Path) -> subprocess.Popen[bytes]:
    """One seat of the read as its own process (the caller's launch); A = arm candidate."""
    cand, ref = (arm, base) if seat == "A" else (base, arm)
    env = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    env.pop("CAE_GPU_GATE_TEST", None)
    argv = [sys.executable, "scripts/arena_standard.py", "--candidate", str(cand), "--reference", str(ref),
            "--mode", "matched_sims", "--sims", "4", "--games", "8", "--openings-fen", str(openings),
            "--device", "cpu", "--search-shape", "training", "--max-plies", "30", "--seed", "5",
            "--label", seat, "--games-out", str(tmp / f"{seat}.games.jsonl"), "--out", str(tmp / f"{seat}.jsonl")]
    return subprocess.Popen(argv, cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _wait(procs: list[subprocess.Popen[bytes]]) -> None:
    for p in procs:
        _, err = p.communicate(timeout=300)
        assert p.returncode == 0, err.decode()[-2000:]


def _games(path: Path) -> dict[tuple[int, int], tuple[Any, ...]]:
    out = {}
    for line in path.read_text().splitlines():
        d = json.loads(line)
        if d.get("kind") == "game":
            out[(d["pair_id"], d["half"])] = (d["played_uci_sha256"], d["score_candidate"], d["result"], d["plies"])
    return out


def _relabel(results: Path, games: Path, index: int) -> None:
    ident = {**GPU, "index": index, "uuid": f"GPU-{index}"}
    rows = [json.loads(r) for r in results.read_text().splitlines() if r.strip()]
    rows[-1].update(device=f"cuda:{index}", device_identity=ident, eval_max_batch_realised=rows[-1]["eval_max_batch"])
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines = [json.loads(r) for r in games.read_text().splitlines() if r.strip()]
    for line in lines:
        if line.get("kind") == "game":
            line["device_identity_sha256"] = ident_mod.identity_digest(ident)
    games.write_text("".join(json.dumps(r) + "\n" for r in lines))


def _pool(tmp: Path, arm: Path) -> dict[str, Any]:
    return pool_mod.run(tmp / "A.games.jsonl", tmp / "B.games.jsonl", tmp / "A.jsonl", tmp / "B.jsonl", arm=str(arm))


def test_seats_split_over_two_processes_play_the_same_games_and_pool_to_the_same_contrast(tmp_path: Path) -> None:
    one, two = tmp_path / "one_device", tmp_path / "two_devices"
    one.mkdir()
    two.mkdir()
    arm, base, openings = _inputs(tmp_path)
    for seat in ("A", "B"):                       # one device: the seats one after the other
        _wait([_seat(one, seat, arm, base, openings)])
    _wait([_seat(two, "A", arm, base, openings), _seat(two, "B", arm, base, openings)])   # one per device
    for seat in ("A", "B"):
        games = _games(one / f"{seat}.games.jsonl")
        assert len(games) == 8
        assert _games(two / f"{seat}.games.jsonl") == games
        row = json.loads((two / f"{seat}.jsonl").read_text().splitlines()[-1])
        assert row["device"] == "cpu"
        assert row["device_identity"]["type"] == "cpu"   # recorded by every run, read at its start
        tags = {json.loads(r).get("device_identity_sha256") for r in (two / f"{seat}.games.jsonl").read_text().splitlines()
                if json.loads(r).get("kind") == "game"}
        assert tags == {ident_mod.identity_digest(row["device_identity"])}   # every game names the card
    for d, seat, index in ((one, "A", 0), (one, "B", 0), (two, "A", 0), (two, "B", 1)):
        _relabel(d / f"{seat}.jsonl", d / f"{seat}.games.jsonl", index)
    single, split = _pool(one, arm), _pool(two, arm)
    assert split["result"] == single["result"]
    assert "device_check" not in single
    assert split["device_check"]["mode"] == "same_identity"
    assert split["device_check"]["devices"] == {"look 1 run A": "cuda:0", "look 1 run B": "cuda:1"}


def test_the_identity_names_the_card_and_its_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    class Props:
        name, major, minor, total_memory, multi_processor_count, uuid = "Card X", 12, 0, 32 * 2**30, 170, "GPU-abc"

    seen: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", "12.8")     # a CUDA build, also on CI's CPU-only torch
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: seen.append(i) or Props())
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91002)
    monkeypatch.setattr(ident_mod, "_nvidia_driver_version", lambda: "581.57")
    got = ident_mod.device_identity("cuda:1")
    assert seen == [1]
    assert (got["index"], got["uuid"]) == (1, "GPU-abc")
    assert (got["name"], got["capability"], got["total_memory_mib"]) == ("Card X", [12, 0], 32768)
    assert (got["driver_version"], got["cudnn"]) == ("581.57", 91002)
    assert ident_mod.comparable(got).keys() == got.keys() - {"index", "uuid"}
    # Codex on #1590: every field of a healthy card is read through an API this torch has, so two
    # cards of one model pass the pool's completeness rule without an override.
    assert None not in ident_mod.comparable(got).values()
    rows = [(f"run {i}", {"device": f"cuda:{i}", "device_identity": {**got, "index": i, "uuid": f"GPU-{i}"}})
            for i in (0, 1)]
    check = pool_mod.check_devices(rows)
    assert check is not None
    assert check["mode"] == "same_identity"
    # A usable card on a build that cannot name its CUDA version is refused, never recorded as None.
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(RuntimeError, match=r"no torch\.version\.cuda"):
        ident_mod.device_identity("cuda:1")
    cpu = ident_mod.device_identity("cpu")
    assert cpu["type"] == "cpu"
    assert "index" not in cpu


def test_a_seat_makes_its_card_current(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    for device in ("cuda:1", "cuda", "cpu"):
        ident_mod.bind_current_device(device)
    assert calls == [1]


def test_a_seat_is_identified_by_the_card_its_weights_are_on() -> None:
    """Review of #1590: the identity is the OBSERVED card, never only the requested one."""
    import torch

    from scripts import arena_standard as arena

    net = torch.nn.Linear(2, 2)
    assert arena._observed_device("cpu", net) == "cpu"
    with pytest.raises(RuntimeError, match="assigned 'cuda:1' loaded its model on 'cpu'"):
        arena._observed_device("cuda:1", net)        # asked for cuda:1, weights elsewhere: refused
    # Weightless test doubles (a stubbed loader) have nothing to observe; the request stands.
    assert arena._observed_device("cuda:1", torch.nn.Sequential()) == "cuda:1"
    assert arena._observed_device("cuda:1", object()) == "cuda:1"


def test_the_arena_checks_both_loaded_seats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import arena_standard as arena

    arm, base, openings = _inputs(tmp_path)
    seen: list[tuple[str, str]] = []
    real = arena._observed_device

    def spy(requested: str, model: Any) -> str:
        out = real(requested, model)
        seen.append((requested, out))
        return out

    monkeypatch.setattr(arena, "_observed_device", spy)
    monkeypatch.setenv("CAE_GPU_GATE_PASSED", "1:test")   # restored at teardown; the gate rewrites it
    monkeypatch.delenv("CAE_GPU_GATE_TEST", raising=False)
    out = tmp_path / "r.jsonl"
    monkeypatch.setattr(sys, "argv", ["arena_standard.py", "--candidate", str(arm), "--reference", str(base), "--mode", "matched_sims", "--sims", "2",
                "--games", "4", "--openings-fen", str(openings), "--device", "cpu", "--search-shape", "training",
                "--max-plies", "12", "--seed", "3", "--games-out", str(tmp_path / "g.jsonl"), "--out", str(out)])
    arena.main()
    assert seen == [("cpu", "cpu"), ("cpu", "cpu")]
    row = json.loads(out.read_text().splitlines()[-1])
    assert row["device_identity"] == ident_mod.device_identity("cpu")


@pytest.mark.parametrize("uci_args", ["--devices cuda:2", "--device=cuda:2", "--threads 1 --devices=cuda:0,cuda:1"])
def test_matched_time_refuses_uci_args_that_move_the_engine_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uci_args: str,
) -> None:
    """Codex on 02fccf0c1: the UCI engine's --devices overrides --device, so the identity
    recorded for --device would not describe the card the games played on."""
    from scripts import arena_standard as arena

    arm, base, openings = _inputs(tmp_path)
    monkeypatch.setenv("CAE_GPU_GATE_PASSED", "1:test")
    monkeypatch.delenv("CAE_GPU_GATE_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["arena_standard.py", "--candidate", str(arm), "--reference", str(base),
                "--mode", "matched_time", "--games", "2", "--openings-fen", str(openings),
                "--device", "cpu", f"--uci-args={uci_args}", "--out", str(tmp_path / "r.jsonl")])
    with pytest.raises(SystemExit, match="sets the engine device"):
        arena.main()


def test_uci_args_that_do_not_move_the_device_pass() -> None:
    from scripts import arena_standard as arena

    assert arena._uci_device_override("") is None
    assert arena._uci_device_override("--threads 2 --device-startup-timeout 30") is None
    assert arena._uci_device_override("--devices cuda:1") == "--devices"


def test_the_card_is_bound_and_probed_only_after_the_pause_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex on 8a9919ca7: binding or probing a CUDA card opens a context, so an arena launched
    under a pause marker must not do either before its pre-load hold."""
    from scripts import arena_standard as arena

    arm, base, openings = _inputs(tmp_path)
    events: list[str] = []
    real_bind, real_ident, real_hold = arena.bind_current_device, arena.device_identity, arena._PAUSE.hold

    def bind(device: str) -> None:
        events.append("bind")
        real_bind(device)

    def ident(device: str) -> dict[str, Any]:
        events.append("identify")
        return real_ident(device)

    def hold() -> None:
        events.append("hold")
        real_hold()

    monkeypatch.setattr(arena, "bind_current_device", bind)
    monkeypatch.setattr(arena, "device_identity", ident)
    monkeypatch.setattr(arena._PAUSE, "hold", hold)
    monkeypatch.setenv("CAE_GPU_GATE_PASSED", "1:test")
    monkeypatch.delenv("CAE_GPU_GATE_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["arena_standard.py", "--candidate", str(arm), "--reference", str(base), "--mode", "matched_sims", "--sims", "2",
                "--games", "2", "--openings-fen", str(openings), "--device", "cpu", "--search-shape", "training",
                "--max-plies", "4", "--seed", "3", "--out", str(tmp_path / "r.jsonl")])
    arena.main()
    # list.index raises if either call never happened
    assert events.index("hold") < events.index("bind")
    assert events.index("hold") < events.index("identify")
