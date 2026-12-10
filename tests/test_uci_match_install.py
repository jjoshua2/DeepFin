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


def _records(log: Path) -> list[tuple[str, str]]:
    """(module, stack) per recorded python-chess import attempt."""
    if not log.exists():
        return []
    out = []
    for block in log.read_text().split("== import ")[1:]:
        head, _, stack = block.partition("\n")
        out.append((head.partition(" pid=")[0], stack))
    return out


def test_python_chess_is_absent_in_the_match_job() -> None:
    if not EXPECT_ABSENT:
        pytest.skip("only CI's match-no-chess job promises python-chess is not installed")
    assert importlib.util.find_spec("chess") is None


def test_the_selfcheck_passes_with_python_chess_refused_in_every_process(tmp_path: Path) -> None:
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
        [sys.executable, "-m", "chess_anti_engine.uci", "--selfcheck", "--json", "--fast",
         "--device", "cpu", "--checkpoint", str(ckpt), "--syzygy", str(FIXTURE_TABLES), "--no-syzygy-checksums"],
        capture_output=True, text=True, env=gpu_free_env(env), cwd=str(tmp_path),
        timeout=900, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads(done.stdout)
    status = {r["name"]: r["status"] for r in report["results"]}
    for name in ("encoder", "movegen", "search", "checkpoint", "syzygy", "uci"):
        assert status.get(name) == "PASS", (name, report)
    assert "FAIL" not in status.values(), report
    # The hook reached the processes the self-check started (the engine
    # attempts its oracle once, at construction); no other attempt anywhere.
    records = _records(log)
    assert records, "the import hook never ran in the engine: the test proves nothing"
    for module, stack in records:
        assert module == "chess", (module, stack)
        for frame in ("pychess_oracle.py", "in resolve", "uci/engine.py", "in __init__"):
            assert frame in stack, (frame, stack)
