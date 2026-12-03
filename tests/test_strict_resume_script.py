"""``scripts/strict_resume.py``: exit statuses, the ``--resave-dir`` guard, the
replay check's warnings and what it imports (#1664 review)."""
from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.replay.shard import delete_shard_path, iter_shard_paths
from chess_anti_engine.tune.startup_intent import StartupIntentError
from chess_anti_engine.tune.trainable_init import IncompleteResumeCheckpointError
from scripts import strict_resume
from tests.test_resume_replay_and_torch_rng import (
    _half_delete,
    _linked_window,
    _recorded_window,
    _write,
)


def _folders(tmp_path: Path) -> tuple[Path, Path]:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    yaml_copy = tmp_path / "run.yaml"
    yaml_copy.write_text("{}\n", encoding="utf-8")
    return ckpt, yaml_copy


# --- --resave-dir --------------------------------------------------------------

def test_resave_dir_must_be_a_new_or_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # #1664 review round 2, NIT 3: any non-empty folder refuses, not only one
    # already holding trainer.pt.
    ckpt, yaml_copy = _folders(tmp_path)
    used = tmp_path / "used"
    used.mkdir()
    (used / "trainer.pt").write_bytes(b"")
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("keep me\n", encoding="utf-8")
    a_file = tmp_path / "a_file"
    a_file.write_bytes(b"")
    alias = tmp_path / "alias"
    alias.symlink_to(ckpt, target_is_directory=True)
    nowhere = tmp_path / "nowhere"
    nowhere.symlink_to(tmp_path / "missing", target_is_directory=True)
    for resave, needle in (
        (ckpt, "is the checkpoint folder"),
        (alias, "is the checkpoint folder"),
        (used, "is not empty"),
        (other, "is not empty"),
        (a_file, "is not a folder"),
        (nowhere, "is a link to nothing"),
    ):
        with pytest.raises(SystemExit) as info:
            strict_resume._parse_args([str(ckpt), str(yaml_copy), "--resave-dir", str(resave)])
        assert info.value.code == 2
        assert needle in capsys.readouterr().err
    assert (other / "notes.txt").read_text(encoding="utf-8") == "keep me\n"
    empty = tmp_path / "empty"
    empty.mkdir()
    for resave in (tmp_path / "fresh", empty):
        args = strict_resume._parse_args([str(ckpt), str(yaml_copy), "--resave-dir", str(resave)])
        assert args.resave_dir == resave


# --- exit statuses (MINOR 4) ---------------------------------------------------

def _stub_until_the_restore(
    monkeypatch: pytest.MonkeyPatch, restore: Callable[..., Any],
) -> dict[str, Any]:
    """Replace everything before the restore, so only the script's own handling
    of the restore's outcome runs."""
    calls: dict[str, Any] = {}
    monkeypatch.setattr(strict_resume, "load_yaml_file", lambda path: {})
    monkeypatch.setattr(strict_resume, "flatten_run_config_defaults", lambda cfg: {})
    monkeypatch.setattr(strict_resume, "TrialConfig", SimpleNamespace(from_dict=lambda cfg: None))
    monkeypatch.setattr(strict_resume, "_build_trial_model_config", lambda tc: None)
    monkeypatch.setattr(strict_resume, "peek_checkpoint_arch", lambda ckpt: None)
    monkeypatch.setattr(strict_resume, "build_model", lambda cfg: None)
    monkeypatch.setattr(strict_resume, "trainer_kwargs_from_config", lambda *a, **k: {})
    monkeypatch.setattr(strict_resume, "Trainer", lambda *a, **k: SimpleNamespace())

    def recorded_restore(**kwargs: Any) -> Any:
        calls.update(kwargs)
        return restore(**kwargs)

    monkeypatch.setattr(strict_resume, "_restore_checkpoint_or_salvage", recorded_restore)
    return calls


@pytest.mark.parametrize("error", [
    IncompleteResumeCheckpointError("REFUSING to resume: trial_meta.json is missing"),
    ValueError("warm start from checkpoint would run a net converged at peak_lr 3e-05"),
    StartupIntentError("startup intent refused"),
    KeyError("owner_trial_id"),
])
def test_every_restore_refusal_exits_3_even_without_a_trial_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    ckpt, yaml_copy = _folders(tmp_path)  # no trial_meta.json: the restore refuses

    def refuse(**_: Any) -> Any:
        raise error

    calls = _stub_until_the_restore(monkeypatch, refuse)
    assert strict_resume.main([str(ckpt), str(yaml_copy)]) == strict_resume.EXIT_REFUSED == 3
    assert calls["trial_id"] == strict_resume._NO_OWNER
    assert f"REFUSED ({type(error).__name__}): {error}" in capsys.readouterr().out


@pytest.mark.parametrize(("meta", "owner"), [
    ({"owner_trial_id": "trial_abc"}, "trial_abc"),
    ({"global_iter": 7}, strict_resume._NO_OWNER),
    ("not json", strict_resume._NO_OWNER),
])
def test_the_owner_comes_from_trial_meta_when_it_names_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, meta: Any, owner: str,
) -> None:
    ckpt, yaml_copy = _folders(tmp_path)
    text = meta if isinstance(meta, str) else json.dumps(meta)
    (ckpt / "trial_meta.json").write_text(text, encoding="utf-8")

    def refuse(**_: Any) -> Any:
        raise IncompleteResumeCheckpointError("stop here")

    calls = _stub_until_the_restore(monkeypatch, refuse)
    assert strict_resume.main([str(ckpt), str(yaml_copy)]) == strict_resume.EXIT_REFUSED
    assert calls["trial_id"] == owner


# --- the replay check (exit 4, NIT 4 warnings) ---------------------------------

def test_replay_problems_exit_4(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    delete_shard_path(iter_shard_paths(shard_dir)[2])
    assert strict_resume._replay_check(shard_dir, record) == strict_resume.EXIT_REPLAY_PROBLEMS == 4
    assert "replay problem:" in capsys.readouterr().out


def test_the_replay_check_warns_about_a_half_deleted_shard_the_resume_leaves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    victim = iter_shard_paths(shard_dir)[0]
    _half_delete(victim)
    assert strict_resume._replay_check(shard_dir, record) == 0
    out = capsys.readouterr().out
    assert f"WARNING: {victim.name} reads 0 of its 10 recorded rows" in out
    assert "leaves it in place (it never deletes)" in out
    assert victim.exists()  # the script itself removes nothing


def test_a_dangling_recorded_link_exits_4_naming_its_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # #1664 review round 2, MAJOR: a dangling recorded link refuses (the pool
    # may be unmounted or moved); the resume never unlinks it.
    shard_dir, record, pool_shard, link = _linked_window(tmp_path, 0)
    delete_shard_path(pool_shard)
    assert strict_resume._replay_check(shard_dir, record) == strict_resume.EXIT_REPLAY_PROBLEMS
    out = capsys.readouterr().out
    assert (
        "replay problem: 1 recorded replay shard(s) are links whose targets do not "
        f"exist ({link.name} -> {pool_shard})"
    ) in out
    assert "UNLINK" not in out
    assert link.is_symlink()


def test_the_replay_check_warns_on_no_overlap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path, capacity=50)
    for _ in range(5):
        _write(buf, 10)  # the real window trims every recorded shard
    buf.close()
    assert strict_resume._replay_check(shard_dir, record) == 0
    out = capsys.readouterr().out
    assert "WARNING: no recorded replay shard survives intact" in out
    assert "reads 0 of its" not in out


# --- older checkouts (MINOR 5) ---------------------------------------------------

def test_the_script_imports_nothing_an_older_checkout_lacks() -> None:
    # The old-code half of a resave check runs this file against an older
    # checkout: `replay_identity` (440ebf1) and `IncompleteResumeCheckpointError`
    # (e366d39) must not be imported at module level, and report fields an
    # older `CheckpointLoadReport` lacks print as n/a.
    tree = ast.parse(Path(strict_resume.__file__).read_text(encoding="utf-8"))
    top = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert "chess_anti_engine.tune.replay_identity" not in {node.module for node in top}
    assert "IncompleteResumeCheckpointError" not in {a.name for node in top for a in node.names}
    assert strict_resume._field(SimpleNamespace(), "torch_rng_recorded") == "n/a"
