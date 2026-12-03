"""A resumed trial follows THIS launch's driver-written keys; --resume never starts fresh.

#1675 review (reviewer E), MAJOR 2: Ray's saved trial config froze
`distributed_server_root` (and the password file, the URL) at the previous
launch's values, and the resume patch never overwrote a saved key outside
`_TOPOLOGY_KEYS`. A resume from a copied run dir then ingested and published in
the OLD tree while the workers uploaded to the new server.

MEDIUM 3: `--resume` with no usable experiment state fell through to a fresh
Tuner, which with a salvage pool in the yaml seeds a new trial from it.
"""
from __future__ import annotations

import ast
import inspect
import json
import textwrap
from pathlib import Path

import pytest

from chess_anti_engine.tune import harness


def _launch(root: Path) -> dict[str, str]:
    return {
        "_yaml_config_path": str(root / "configs" / "pbt2_small.yaml"),
        "distributed_server_root": str(root / "server"),
        "distributed_server_url": "http://127.0.0.1:8000",
        "distributed_server_public_url": "http://127.0.0.1:8000",
        "distributed_worker_username": "<name>",
        "distributed_worker_password_file": str(root / "server" / "worker.password"),
    }


def _state(tmp_path: Path, cfg: dict) -> Path:
    exp = tmp_path / "tune"
    exp.mkdir(parents=True, exist_ok=True)
    trial = {"trial_id": "t0", "config": dict(cfg)}
    state = exp / "experiment_state-2026-12-03_00-00-00.json"
    state.write_text(json.dumps({"trial_data": [[json.dumps(trial), "{}"]]}), encoding="utf-8")
    return state


def _saved_cfg(state: Path) -> dict:
    entry = json.loads(state.read_text(encoding="utf-8"))["trial_data"][0]
    return json.loads(entry[0])["config"]


def test_the_follow_set_is_exactly_what_the_launch_writes() -> None:
    """A key added to the server launch's base_config.update must be classified here."""
    src = textwrap.dedent(inspect.getsource(harness._launch_distributed_server))
    written: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update" and node.args
                and isinstance(node.args[0], ast.Dict)):
            written |= {k.value for k in node.args[0].keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    assert written | {"_yaml_config_path"} == set(harness.RESUME_FOLLOW_LAUNCH_KEYS)
    import chess_anti_engine.run as run_mod
    assert 'base["_yaml_config_path"] = ' in inspect.getsource(run_mod)


def test_a_resume_under_a_new_root_follows_this_launch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    state = _state(tmp_path, {**_launch(old), "lr": 1e-4, "kept": 1})
    space = {**_launch(new), "lr": 1e-4, "kept": 1}
    space["distributed_server_url"] = "http://127.0.0.1:8001"
    out = harness._resolve_resume_param_space(
        param_space=space, valid_state_file=state, experiment_path=tmp_path / "tune",
    )
    cfg = _saved_cfg(state)
    for key in harness.RESUME_FOLLOW_LAUNCH_KEYS:
        assert cfg[key] == space[key], key
        assert out[key] == space[key], key
    printed = capsys.readouterr().out
    for key in ("distributed_server_root", "distributed_worker_password_file",
                "distributed_server_url", "_yaml_config_path"):
        assert sum(f"WARNING: resume: {key} follows this launch" in line
                   for line in printed.splitlines()) == 1, key
    assert "distributed_worker_username follows" not in printed  # unchanged: no line
    assert str(old / "server") in printed
    assert str(new / "server") in printed


def test_a_same_root_resume_leaves_the_state_file_byte_identical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "run"
    state = _state(tmp_path, {**_launch(root), "lr": 1e-4})
    before = state.read_bytes()
    harness._resolve_resume_param_space(
        param_space={**_launch(root), "lr": 1e-4}, valid_state_file=state,
        experiment_path=tmp_path / "tune",
    )
    assert state.read_bytes() == before
    assert "follows this launch" not in capsys.readouterr().out


def test_other_saved_keys_still_win_over_the_yaml(tmp_path: Path) -> None:
    """Only the launch keys (and topology) overlay; an ordinary saved key keeps its value."""
    state = _state(tmp_path, {**_launch(tmp_path / "old"), "lr": 1e-4})
    harness._resolve_resume_param_space(
        param_space={**_launch(tmp_path / "new"), "lr": 3e-4}, valid_state_file=state,
        experiment_path=tmp_path / "tune",
    )
    assert _saved_cfg(state)["lr"] == 1e-4


def _tree(root: Path) -> dict[str, bytes | None]:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


@pytest.mark.parametrize("layout", ["no_work_dir", "no_tune_dir", "empty_tune_dir", "all_corrupt"])
def test_resume_with_nothing_to_resume_refuses_before_anything_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str,
) -> None:
    from tests.test_tune_startup_cleanup import _driver_stubs

    calls, _ = _driver_stubs(monkeypatch, real_resume_check=True)
    work = tmp_path / "run"
    if layout != "no_work_dir":
        work.mkdir()
    if layout in ("empty_tune_dir", "all_corrupt"):
        (work / "tune").mkdir()
    if layout == "all_corrupt":
        (work / "tune" / "experiment_state-x.json").write_text("{", encoding="utf-8")
    before = _tree(work)
    with pytest.raises(harness.NothingToResumeError, match="Refusing to start a fresh trial"):
        harness.run_tune(base_config={}, work_dir=work, resume=True, num_samples=1)
    assert calls == []  # no server, broker, Ray, Tuner: nothing launched
    assert work.exists() is (layout != "no_work_dir")
    assert _tree(work) == before  # byte-identical; a corrupt state is not even renamed


def test_a_fresh_start_is_unaffected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_tune_startup_cleanup import _driver_stubs

    calls, _ = _driver_stubs(monkeypatch)
    harness.run_tune(base_config={}, work_dir=tmp_path, resume=False, num_samples=1)
    assert "tuner" in calls
    assert "fit" in calls


def test_the_trial_prints_which_yaml_it_rereads() -> None:
    """The deploy GO gate greps this line; it must stay and name the path."""
    from chess_anti_engine.tune import trainable

    src = inspect.getsource(trainable.train_trial)
    assert 'print(f"[trial] yaml: re-read every iteration from {_yaml_path}"' in src
    assert src.index("_yaml_path = tc._yaml_config_path") < src.index("[trial] yaml: re-read")
