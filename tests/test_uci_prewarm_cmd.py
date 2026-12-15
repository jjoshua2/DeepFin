"""scripts/uci_prewarm.py must warm the engine configuration the operator registers.

It used to pass its own defaults (`--chunk-sims 512 --vl-gather 256`) where the
engine defaults to 2048 / 512, so a bare prewarm compiled and timed a search
shape the tournament engine never runs. Engine flags are now passed only when
given, and the engine's own defaults apply otherwise.
"""
from __future__ import annotations

import importlib.util
from itertools import pairwise
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]

_ENGINE_FLAGS = ("--chunk-sims", "--max-batch", "--walkers", "--vl-gather",
                 "--search-parallel", "--compile-mode", "--device", "--devices",
                 "--compile-cache-dir")


def _prewarm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("uci_prewarm", ROOT / "scripts" / "uci_prewarm.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cmd(argv: list[str]) -> list[str]:
    mod = _prewarm()
    a = mod.build_parser().parse_args(argv)
    return mod._engine_cmd(
        checkpoint=a.checkpoint, device=a.device, devices=a.devices,
        multi_gpu_pucv=bool(a.multi_gpu_pucv), search_parallel=a.search_parallel,
        compile_mode=a.compile_mode, no_compile=bool(a.no_compile), vl_gather=a.vl_gather,
        max_batch=a.max_batch, chunk_sims=a.chunk_sims, walkers=a.walkers,
        compile_cache_dir=a.compile_cache_dir,
    )


def test_a_bare_prewarm_passes_no_engine_search_flag() -> None:
    cmd = _cmd(["--checkpoint", "net.pt"])
    assert not set(cmd) & set(_ENGINE_FLAGS), cmd
    assert cmd[cmd.index("--checkpoint") + 1] == "net.pt"


def test_given_engine_flags_are_passed_through_unchanged() -> None:
    cmd = _cmd(["--checkpoint", "net.pt", "--chunk-sims", "2048", "--vl-gather", "512",
                "--max-batch", "4096", "--walkers", "1", "--search-parallel", "gumbel",
                "--compile-mode", "default", "--devices", "cuda:0,cuda:1"])
    pairs = dict(pairwise(cmd))
    assert pairs["--chunk-sims"] == "2048"
    assert pairs["--vl-gather"] == "512"
    assert pairs["--max-batch"] == "4096"
    assert pairs["--walkers"] == "1"
    assert pairs["--search-parallel"] == "gumbel"
    assert pairs["--compile-mode"] == "default"
    assert pairs["--devices"] == "cuda:0,cuda:1"


def test_device_and_compile_cache_dir_pass_through_only_when_given() -> None:
    pairs = dict(pairwise(_cmd(["--checkpoint", "net.pt", "--device", "cuda:1",
                                "--compile-cache-dir", "/srv/cache"])))
    assert pairs["--device"] == "cuda:1"
    assert pairs["--compile-cache-dir"] == "/srv/cache"


def test_the_engine_inherits_the_environment() -> None:
    """DEEPFIN_COMPILE_CACHE reaches the engine: it is started without env=."""
    import ast

    tree = ast.parse((ROOT / "scripts" / "uci_prewarm.py").read_text(encoding="utf-8"))
    popens = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "Popen"]
    assert popens
    assert all(kw.arg != "env" for call in popens for kw in call.keywords)


def test_cold_prewarm_allows_more_than_the_estimated_35_minutes() -> None:
    args = _prewarm().build_parser().parse_args(["--checkpoint", "net.pt"])
    assert args.ready_timeout_s > 35 * 60


def _fake_launch(body: str, **timeouts: float) -> tuple[float, float, float, str]:
    import sys

    opts = {"ready_timeout_s": 5.0, "search_timeout_s": 5.0, **timeouts}
    return _prewarm()._run_once(
        cmd=[sys.executable, "-u", "-c", "import time, sys\n" + body],
        nodes=16, **opts,
    )


def test_silent_prewarm_cannot_outlive_the_handshake_timeout() -> None:
    import pytest

    # The finite sleep also bounds this regression on the old blocking reader.
    with pytest.raises(TimeoutError, match="uciok"):
        _fake_launch("input(); time.sleep(1.5); print('uciok')", ready_timeout_s=0.1)


def test_prewarm_waits_for_real_readyok_and_reaps_silent_search() -> None:
    import pytest

    fake = """assert input() == 'uci'
print('uciok')
assert input() == 'isready'
print('info string waiting for readyok')
print('readyok')
assert input() == 'position startpos'
assert input() == 'go nodes 16'
"""
    with pytest.raises(TimeoutError, match="bestmove"):
        _fake_launch(fake + "time.sleep(1.5); print('bestmove e2e4')", search_timeout_s=0.1)
    with pytest.raises(RuntimeError, match="bestmove"):
        _fake_launch(fake + "sys.stdout.close()")
    with pytest.raises(RuntimeError, match="fallback"):
        _fake_launch(fake + "print('info string bestmove_fallback_used=1'); print('bestmove e2e4'); input()")
    with pytest.raises(RuntimeError, match="exit"):
        _fake_launch(fake + "print('bestmove e2e4'); input(); sys.exit(9)")
    launch_s, ready_s, _, best = _fake_launch(fake + "print('bestmove e2e4'); assert input() == 'quit'")
    assert best == "bestmove e2e4"
    assert launch_s >= ready_s > 0


def test_prewarm_rejects_invalid_timeouts() -> None:
    import pytest

    parser = _prewarm().build_parser()
    for option in ("--ready-timeout-s", "--search-timeout-s"):
        for value in ("inf", "nan", "-1", "0"):
            with pytest.raises(SystemExit):
                parser.parse_args(["--checkpoint", "net.pt", option, value])


def test_prewarm_does_not_treat_diagnostics_as_ready() -> None:
    import pytest

    with pytest.raises(TimeoutError, match="readyok"):
        _fake_launch(
            "input(); print('uciok'); input(); print('info string waiting for readyok'); time.sleep(2)",
            ready_timeout_s=0.5,
        )


def test_prewarm_refuses_degraded_engines_even_with_a_move() -> None:
    import pytest

    for diagnostic in (
        "WARNING multi-GPU DEGRADED: device cuda:1 left out",
        "engine startup failed: evaluator warmup",
        "WARNING search stalled: bestmove_fallback_used=1",
        "search incomplete reason=deadline",
        "WARNING first-seen batch shape after warmup: device=cuda:0 entry=x batch=48",
    ):
        with pytest.raises(RuntimeError, match="info string"):
            _fake_launch(
                "input(); print('uciok'); input(); "
                f"print('info string {diagnostic}'); print('readyok'); "
                "input(); input(); print('bestmove e2e4'); input()"
            )
