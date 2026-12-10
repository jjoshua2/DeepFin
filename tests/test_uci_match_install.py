"""The `match` install (core dependencies, no python-chess) runs `deepfin
--selfcheck` to a PASS (#1831).

Two environments run this file:

- the ordinary suite (python-chess installed, `dev`): every python-chess
  import in the self-check AND in every process it starts (the engine, the
  table validator) is refused by an import hook installed through
  ``sitecustomize`` on ``PYTHONPATH``, and recorded;
- CI's ``match-no-chess`` job (``DEEPFIN_EXPECT_NO_PYTHON_CHESS=1``), where
  python-chess is not installed at all, so the hook only records.

Either way the one recorded attempt allowed is the engine's off-clock
resolution of its unreachable-root oracle (`uci/pychess_oracle.py`), which
finds python-chess absent and so refuses unreachable roots.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from chess_anti_engine.uci import selfcheck as sc
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]
FIXTURE_TABLES = REPO / "tests" / "fixtures" / "syzygy_3man"
EXPECT_ABSENT = os.environ.get("DEEPFIN_EXPECT_NO_PYTHON_CHESS") == "1"

_SITECUSTOMIZE = textwrap.dedent('''
    import importlib.abc, os, sys, traceback
    _LOG = os.environ["NOCHESS_LOG"]
    class _RefuseChess(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "chess" or name.startswith("chess."):
                with open(_LOG, "a") as fh:
                    fh.write("== import " + name + " pid=" + str(os.getpid()) + "\\n"
                             + "".join(traceback.format_stack()[:-1]))
                raise ImportError("refused by the match-install test: " + name)
            return None
    sys.meta_path.insert(0, _RefuseChess())
''')


def _records(log: Path) -> list[tuple[str, str, str]]:
    """(module, pid, stack) per recorded python-chess import attempt."""
    if not log.exists():
        return []
    out = []
    for block in log.read_text().split("== import ")[1:]:
        head, _, stack = block.partition("\n")
        module, _, pid = head.partition(" pid=")
        out.append((module, pid, stack))
    return out


def test_python_chess_is_absent_in_the_match_job() -> None:
    if not EXPECT_ABSENT:
        pytest.skip("only CI's match-no-chess job promises python-chess is not installed")
    assert importlib.util.find_spec("chess") is None


def _selfcheck(tmp_path: Path, *flags: str) -> tuple[dict, list[tuple[str, str, str]]]:
    """``deepfin --selfcheck --json`` with every python-chess import refused,
    in the self-check and every process it starts; (report, import records)."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    log = tmp_path / "refused_imports.log"
    ckpt_root = tmp_path / "ckpt"
    ckpt_root.mkdir()
    ckpt = sc._write_tiny_checkpoint(ckpt_root)  # the checkpoint check runs too
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", NOCHESS_LOG=str(log))
    env["PYTHONPATH"] = os.pathsep.join([str(site), str(REPO), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-m", "chess_anti_engine.uci", "--selfcheck", "--json",
         "--device", "cpu", "--checkpoint", str(ckpt), "--syzygy", str(FIXTURE_TABLES),
         "--no-syzygy-checksums", *flags],
        capture_output=True, text=True, env=gpu_free_env(env), cwd=str(tmp_path),
        timeout=1800, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout)
    status = {r["name"]: r["status"] for r in report["results"]}
    for name in ("encoder", "movegen", "search", "checkpoint", "syzygy", "uci"):
        assert status.get(name) == "PASS", (name, report)
    assert "FAIL" not in status.values(), report
    return report, _records(log)


def _only_off_command_attempts(records: list[tuple[str, str, str]], *, compiled: bool) -> None:
    """The hook reached the processes the self-check started. Per process: the
    engine's oracle resolution at construction (`pychess_oracle.resolve` from
    `Engine.__init__`) and -- compiled only -- at most ONE `lazy_chess`
    attempt, from Inductor's cache-key pickling during the warm-up (its
    failure is cached, so later probes make none). Nothing on a command."""
    assert records, "the import hook never ran in the engine: the test proves nothing"
    lazy: dict[str, int] = {}
    for module, pid, stack in records:
        assert module == "chess", (module, stack)
        for on_a_command in ("in dispatch", "in _handle_"):
            assert on_a_command not in stack, (on_a_command, stack)
        if "pychess_oracle.py" in stack:
            for frame in ("in resolve", "uci/engine.py", "in __init__"):
                assert frame in stack, (frame, stack)
            continue
        assert compiled, stack
        assert "lazy_chess.py" in stack, stack
        assert "_inductor/codecache.py" in stack, stack  # (whichmodule is C: no frame)
        lazy[pid] = lazy.get(pid, 0) + 1
    assert all(n == 1 for n in lazy.values()), lazy


def test_the_selfcheck_passes_with_python_chess_refused_in_every_process(tmp_path: Path) -> None:
    _, records = _selfcheck(tmp_path, "--fast")
    _only_off_command_attempts(records, compiled=False)


def test_the_compiled_selfcheck_passes_with_python_chess_refused(tmp_path: Path) -> None:
    """The default play path, torch.compile on (#1901 review BLOCKER: Inductor's
    FX-graph cache key pickles the graph, `pickle.whichmodule` probed
    `utils.lazy_chess`, and its ModuleNotFoundError failed the engine's
    start-up on every search path in a match install). The compiled uci stage
    requires the bucket warm-up to be verified, so it fails unless every
    compile went through. ``--compile-mode default`` takes the same Inductor
    cache-key path as max-autotune, at CI cost."""
    report, records = _selfcheck(tmp_path, "--compile-mode", "default")
    uci = next(r for r in report["results"] if r["name"] == "uci")
    assert "bucket warm-up verified" in uci["detail"], uci
    _only_off_command_attempts(records, compiled=True)
