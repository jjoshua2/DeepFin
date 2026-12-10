"""A table file the C prober did not load is judged by its NAME the same way
whether or not python-chess is installed (#1889 delta review).

Each case is the 3-man fixture plus one more file, loaded with the real C
prober (`tb_root.load`) in a child process -- once with python-chess
importable, once with every python-chess import refused. The verdict is
"OFF" plus the refusal (every stray file named; all tablebases off) or "ON".

Without python-chess, the orphan DTZ rows used to load ON: the orphan-DTZ
branch reports a file only when `_why_dropped` says "stray", and it could
say so only through python-chess's name helpers.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "syzygy_3man"

_CHILD = textwrap.dedent('''
    import importlib.abc, json, os, sys
    if os.environ.get("TB_BLOCK_CHESS") == "1":
        class _Refuse(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "chess" or name.startswith("chess."):
                    raise ImportError("python-chess refused by the test")
                return None
        sys.meta_path.insert(0, _Refuse())
    from chess_anti_engine.uci import tb_root
    class _Owner:  # weak-referenceable, as an Engine is
        pass
    out = {}
    for case, path in json.loads(sys.argv[1]).items():
        owner = _Owner()
        try:
            loaded = tb_root.load(path, owner=owner)
        except tb_root.RootTablebaseError as exc:
            out[case] = "OFF: " + str(exc)
        else:
            out[case] = "ON"
            tb_root.unload(loaded.generation, owner=owner)
    out["chess loaded"] = "chess" in sys.modules
    print(json.dumps(out))
''')

# case -> (extra file name, its bytes)
_CASES: dict[str, tuple[str, bytes]] = {
    "stray_wdl": ("junk.rtbw", b""),
    "stray_dtz_empty": ("junk.rtbz", b""),
    "stray_dtz_80b": ("junk.rtbz", b"\0" * 80),
    "mirrored_dtz": ("KvKP.rtbz", b"\0" * 80),
    "lowercase_dtz": ("kpvk.rtbz", b"\0" * 80),
    "mirrored_wdl": ("KvKP.rtbw", b"\0" * 80),
    # A VALID name whose WDL is absent: Fathom never opens a DTZ without its
    # WDL, so the loaded set is exactly the set without this file -- a table
    # that is not there, which a SyzygyPath may lack. The tables stay ON and
    # nothing is reported, with or without python-chess.
    "valid_orphan_dtz": ("KQvKR.rtbz", b"\0" * 80),
    "broken_link_dtz": ("KQvKR.rtbz", b""),  # written as a link to a missing file
}

_EXPECTED: dict[str, tuple[str, str]] = {
    "stray_wdl": ("OFF", "junk.rtbw (not a Syzygy table name)"),
    "stray_dtz_empty": ("OFF", "junk.rtbz (not a Syzygy table name)"),
    "stray_dtz_80b": ("OFF", "junk.rtbz (not a Syzygy table name)"),
    "mirrored_dtz": ("OFF", "KvKP.rtbz (mirrored name; the table is KPvK.rtbz)"),
    "lowercase_dtz": ("OFF", "kpvk.rtbz (not a Syzygy table name)"),
    "mirrored_wdl": ("OFF", "KvKP.rtbw (mirrored name; the table is KPvK.rtbw)"),
    "valid_orphan_dtz": ("ON", ""),
    "broken_link_dtz": ("OFF", "KQvKR.rtbz (broken symlink -> "),
}


@pytest.fixture(scope="module")
def case_dirs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("dropped")
    dirs = {}
    for case, (name, data) in _CASES.items():
        d = root / case
        d.mkdir()
        for f in FIXTURE.glob("*.rtb?"):
            (d / f.name).symlink_to(f)
        if case == "broken_link_dtz":
            (d / name).symlink_to(d / "gone" / name)
        else:
            (d / name).write_bytes(data)
        dirs[case] = str(d)
    return dirs


def _verdicts(case_dirs: dict[str, str], *, block: bool, tmp_path: Path) -> dict[str, object]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TB_BLOCK_CHESS="1" if block else "0")
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run([sys.executable, "-c", _CHILD, json.dumps(case_dirs)],
                          capture_output=True, text=True, env=gpu_free_env(env), cwd=str(tmp_path),
                          timeout=300, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("block", [False, True], ids=["chess_importable", "chess_blocked"])
def test_a_dropped_file_is_judged_by_name_alone(case_dirs: dict[str, str], tmp_path: Path, block: bool) -> None:
    got = _verdicts(case_dirs, block=block, tmp_path=tmp_path)
    assert got.pop("chess loaded") is False  # tb_root never imports python-chess
    for case, (state, named) in _EXPECTED.items():
        verdict = got[case]
        assert isinstance(verdict, str)
        assert verdict.split(":")[0] == state, (case, verdict)
        if state == "OFF":
            assert f"{case_dirs[case]}/{named}" in verdict, (case, verdict)
            assert "remove or rename each one" in verdict, (case, verdict)
