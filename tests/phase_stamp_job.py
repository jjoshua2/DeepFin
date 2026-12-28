"""A supervised generation job on the CPU: the real child command (``rl_vn_phase.main``) with a tiny net, two spawned
collect processes and a small learn step. Replaced: the GPU gate, the supervisor check, and the run's own audits.
Started by tests/test_simple_rl_phase_stamps.py through the supervisor's own ``launch``."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def say_page_request() -> None:
    """Print whether numpy, as this process loaded it, asks the kernel for 2 MiB pages."""
    from numpy._core import multiarray

    asks = bool(multiarray._get_madvise_hugepage())  # pyright: ignore[reportAttributeAccessIssue]
    print(f"numpy_asks_for_large_pages={asks} pid={os.getpid()}", flush=True)


def stockfish(settings: Any) -> Any:
    from tests.simple_rl_helpers import quiet_stockfish

    say_page_request()  # in the collect process, which makes its engine itself
    return quiet_stockfish(settings)


class TinyPhase:
    SCHEMA = "TINY_PHASE_V1"
    resume_files = True

    def __init__(self, run: Path, line: str, generation: int) -> None:
        self.run, self.line, self.g, self.loop = run, line, generation, run / line / "loop"
        self.d, self.prev = (self.loop / f"gen_{g:04d}" for g in (generation, generation - 1))
        self.start = {"train_jsonl": str(run / "train.jsonl"), "pause": str(run / "PAUSE"), "base": 0,
                      "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}}

    def check_parent(self) -> None:
        pass

    def actor(self) -> dict:
        return {"path": str(self.prev / "train/model_avg.pt")}

    def collect_check(self) -> dict:
        return {}

    def train_check(self, games: dict) -> dict:
        return {"ok": 1, **games}

    def receipt(self, gate: None) -> dict:
        return {"generation": self.g, "gate": gate}


def settings(_phase: Any) -> tuple[Any, Any]:
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from chess_anti_engine.simple_rl.learn import TrainSettings

    return (CollectSettings(device="cpu", games=8, concurrency=2, sims=8, max_plies=30, rows_per_shard=100,
                            book_mix=(1.0,), collect_procs=2, seed=77),
            TrainSettings(device="cpu", batch_size=16, lr=1e-3, holdout_frac=0.25, seed=77, probe_rows=16,
                          optimizer_state="fresh"))


def main() -> int:
    from chess_anti_engine.simple_rl import collect, common
    from scripts import rl_vn_phase
    from tests.phase_stamp_job import stockfish as importable

    say_page_request()
    setattr(sys.implementation, "cache_tag", "cpython-310")  # the command's interpreter check
    common.git_identity = lambda: {"sha": "tiny", "dirty": False}
    collect._open_stockfish = importable  # by a name the spawned processes can import
    rl_vn_phase._controls = lambda run, label: None
    rl_vn_phase.check_carried_diagnostics = lambda run, line: None
    rl_vn_phase.settings = settings
    checks = SimpleNamespace(LINES=("M",), verify_prepared=lambda run, *, quick: None)
    return rl_vn_phase.main(checks, TinyPhase, lambda: print("VN_ADMITTED", flush=True),  # pyright: ignore[reportArgumentType]
                            exit_after_receipt=True)


if __name__ == "__main__":
    sys.exit(main())
