"""One-pass copied-script banking; all checkpoints are inert text markers."""
from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.script_loading import load_script_module

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _checkout(tmp: Path) -> tuple[Path, Path]:
    root = tmp / "fake checkout [bank]"
    (root / "scripts").mkdir(parents=True)
    for name in ("bank_rolling_checkpoints.sh", "bank_rolling_checkpoints.py"):
        if (SCRIPTS / name).exists():
            shutil.copy2(SCRIPTS / name, root / "scripts" / name)
    return root, root / "scripts/bank_rolling_checkpoints.sh"


def _checkpoint(tune: Path, trial: str, index: int, marker: str, clock: int = 100) -> Path:
    p = tune / trial / f"checkpoint_{index:06d}"
    p.mkdir(parents=True)
    (p / "trainer.pt").write_text(marker)
    os.utime(p, ns=(clock, clock))
    return p


def _run(script: Path, tune: Path, keep: int = 24, bank: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "ONCE": "1", "EVERY": "5", "KEEP": str(keep),
           "SLEEP": "600", "TUNE_DIR": str(tune)}
    if bank is not None:
        env["BANK_DIR"] = str(bank)
    return subprocess.run(["bash", str(script)], env=env, capture_output=True,
                          text=True, check=False, timeout=10)


def _bank(root: Path) -> Path:
    return root / "data/salvage/rolling"


def _markers(bank: Path) -> list[str]:
    return sorted(p.read_text() for p in bank.rglob("trainer.pt"))


def _committed_markers_while_live(bank: Path) -> list[str] | None:
    """Committed markers read beside a RUNNING daemon, or None if a pass moved under the scan.

    The daemon stages each copy in ``.bank-stage-*`` and renames it into place,
    then trims obsolete entries. A scan concurrent with that sees staged
    copies (not banked yet) and entries that are renamed or trimmed between
    ``rglob`` and the read. Staged copies are skipped; a vanished entry makes
    this reading void, and the caller polls again. ``_markers`` stays strict
    for a bank no daemon is touching.
    """
    try:
        return sorted(p.read_text() for p in bank.rglob("trainer.pt")
                      if not any(part.startswith(".bank-stage-") for part in p.relative_to(bank).parts))
    except FileNotFoundError:
        return None


def _snapshot(bank: Path) -> dict[str, bytes]:
    return {str(p.relative_to(bank)): p.read_bytes() for p in bank.rglob("*")
            if p.is_file() and not p.is_symlink() and p.name != ".bank.lock"}


def test_distinct_trials_same_index_are_both_banked(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "experiment A/tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    _checkpoint(tune, "train_trial_B", 5, "B")
    result = _run(script, tune)
    assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["A", "B"]


def test_distinct_experiments_same_trial_basename_are_both_banked(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    for experiment, marker in (("one", "A"), ("two", "B")):
        tune = tmp_path / experiment / "tune"
        _checkpoint(tune, "train_trial_same", 5, marker)
        result = _run(script, tune)
        assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["A", "B"]


def test_unchanged_rerun_and_symlink_alias_do_not_duplicate(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "original/tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    alias = tmp_path / "alias tune"
    alias.symlink_to(tune, target_is_directory=True)
    for source in (tune, tune, alias):
        result = _run(script, source)
        assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["A"]


def test_legacy_pinned_slots_consume_global_budget_without_suppressing_donor(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    legacy = _bank(root) / "checkpoint_000005"
    legacy.mkdir(parents=True)
    (legacy / "trainer.pt").write_text("legacy unknown")
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "old", 10)
    _checkpoint(tune, "train_trial_B", 5, "new", 20)
    result = _run(script, tune, keep=2)
    assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["legacy unknown", "new"]
    assert len([p for p in _bank(root).iterdir() if p.name != ".bank.lock"]) == 2


@pytest.mark.parametrize("count", [2, 3])
def test_legacy_at_or_over_capacity_refuses_without_mutation(tmp_path: Path, count: int) -> None:
    root, script = _checkout(tmp_path)
    for i in range(count):
        p = _bank(root) / f"checkpoint_{i:06d}"
        p.mkdir(parents=True)
        (p / "trainer.pt").write_text(f"legacy{i}")
    before = _snapshot(_bank(root))
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 20, "new")
    result = _run(script, tune, keep=2)
    assert result.returncode != 0
    assert "legacy" in result.stderr
    assert "KEEP=2" in result.stderr
    assert _snapshot(_bank(root)) == before


def test_rank_before_copy_skips_evicted_and_late_discovered_old_sources(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 500, "old high index", 10)
    _checkpoint(tune, "train_trial_B", 5, "new low index", 20)
    result = _run(script, tune, keep=1)
    assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["new low index"]
    assert "checkpoint_000500" not in result.stdout
    _checkpoint(tune, "train_trial_C", 1000, "late old", 5)
    result = _run(script, tune, keep=1)
    assert result.returncode == 0, result.stderr
    assert "banked" not in result.stdout
    assert _markers(_bank(root)) == ["new low index"]


def test_source_pruned_bank_remains_candidate_and_equal_clocks_are_deterministic(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "retained", 100)
    assert _run(script, tune, keep=1).returncode == 0
    shutil.rmtree(source)
    _checkpoint(tune, "train_trial_B", 10, "old", 50)
    assert _run(script, tune, keep=1).returncode == 0
    assert _markers(_bank(root)) == ["retained"]
    _checkpoint(tune, "train_trial_C", 15, "equal", 100)
    assert _run(script, tune, keep=1).returncode == 0
    before = _snapshot(_bank(root))
    result = _run(script, tune, keep=1)
    assert result.returncode == 0, result.stderr
    assert _snapshot(_bank(root)) == before
    assert "banked" not in result.stdout


@pytest.mark.parametrize("change", ["rewrite", "replace", "sidecar", "provenance"])
def test_changed_source_or_provenance_refuses_without_relabel_or_eviction(tmp_path: Path, change: str) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "original")
    assert _run(script, tune).returncode == 0
    if change == "provenance":
        metadata = next(_bank(root).glob("bank_*/.bank-provenance.json"))
        value = json.loads(metadata.read_text())
        value["source_path"] = str(tmp_path / "other/checkpoint_000005")
        metadata.write_text(json.dumps(value))
    elif change == "replace":
        (source / "trainer.pt").unlink()
        (source / "trainer.pt").write_text("replacement")
    elif change == "rewrite":
        (source / "trainer.pt").write_text("changed")
    else:
        (source / "extra.json").write_text("{}")
    before = _snapshot(_bank(root))
    result = _run(script, tune)
    assert result.returncode != 0
    assert _snapshot(_bank(root)) == before
    assert _markers(_bank(root)) == ["original"]


@pytest.mark.parametrize("fault", [OSError, KeyboardInterrupt])
def test_copy_failure_preserves_bank_and_cleans_only_own_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: type[BaseException]) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_failure")
    bank = tmp_path / "bank"
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "old", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    before = _snapshot(bank)
    _checkpoint(tune, "train_trial_B", 10, "new", 20)

    def fail_copy(_source: Path, dest: Path, **_kwargs: Any) -> None:
        (dest / "partial").write_text("partial")
        raise fault("injected copy interruption")

    monkeypatch.setattr(module.shutil, "copytree", fail_copy)
    with pytest.raises(fault, match="injected"):
        module.bank_once(tune, bank, every=5, keep=1)
    assert _snapshot(bank) == before
    assert not list(bank.glob(".bank-stage-*"))


def test_old_writer_mixed_bank_is_unidentified_pinned_not_managed(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "new-format")
    assert _run(script, tune, keep=1).returncode == 0
    legacy = _bank(root) / "checkpoint_000010"
    legacy.mkdir()
    (legacy / "trainer.pt").write_text("old-writer")
    before = _snapshot(_bank(root))
    result = _run(script, tune, keep=1)
    assert result.returncode != 0
    assert "legacy" in result.stderr
    assert "over budget" in result.stderr
    assert _snapshot(_bank(root)) == before


def test_bank_dir_override_is_real_and_unknown_symlink_is_not_followed_for_trim(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "new")
    selected = tmp_path / "explicit bank"
    selected.mkdir()
    protected = tmp_path / "protected fixture"
    protected.mkdir()
    (protected / "keep").write_text("untouched")
    (selected / "checkpoint_000001").symlink_to(protected, target_is_directory=True)
    result = _run(script, tune, keep=2, bank=selected)
    assert result.returncode == 0, result.stderr
    assert (protected / "keep").read_text() == "untouched"
    assert (selected / "checkpoint_000001").is_symlink()
    assert not _bank(root).exists()
    assert _markers(selected) == ["new"]


def test_every_filter_still_skips_nonmultiples(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "eligible")
    _checkpoint(tune, "train_trial_B", 6, "excluded")
    result = _run(script, tune)
    assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["eligible"]


def test_source_change_during_copy_is_not_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_changing_source")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    old = _checkpoint(tune, "train_trial_A", 5, "old", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    before = _snapshot(bank)
    new = _checkpoint(tune, "train_trial_B", 10, "new", 20)
    original = module.shutil.copytree

    def changing(source: Path, dest: Path, **kwargs: Any) -> Any:
        result = original(source, dest, **kwargs)
        (source / "trainer.pt").write_text("changed during copy")
        return result

    monkeypatch.setattr(module.shutil, "copytree", changing)
    with pytest.raises(module.TransientSourceError, match="source changed during"):
        module.bank_once(tune, bank, every=5, keep=1)
    assert _snapshot(bank) == before
    assert not list(bank.glob(".bank-stage-*"))
    assert (old / "trainer.pt").read_text() == "old"
    assert (new / "trainer.pt").read_text() == "changed during copy"


@pytest.mark.parametrize("step", ["pending_write", "final_rename"])
def test_provenance_write_failure_is_before_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        step: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_metadata_failure")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "old", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    before = _snapshot(bank)
    _checkpoint(tune, "train_trial_B", 10, "new", 20)
    if step == "pending_write":
        write = Path.write_text

        def fail_write(path: Path, *args: Any, **kwargs: Any) -> int:
            if path.name == ".bank-provenance.pending.json":
                raise OSError("injected provenance failure")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_write)
    else:
        replace = os.replace

        def fail_replace(src: Any, dst: Any) -> None:
            if Path(dst).name == ".bank-provenance.json":
                raise OSError("injected provenance failure")
            replace(src, dst)

        monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        module.bank_once(tune, bank, every=5, keep=1)
    assert _snapshot(bank) == before
    assert not list(bank.glob(".bank-stage-*"))


def test_partial_publication_failure_reports_unconfirmed_cap_and_retry_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_partial_publication")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "oldA", 10)
    _checkpoint(tune, "train_trial_B", 5, "oldB", 11)
    module.bank_once(tune, bank, every=5, keep=2)
    _checkpoint(tune, "train_trial_C", 5, "newC", 20)
    _checkpoint(tune, "train_trial_D", 5, "newD", 30)
    rename = Path.rename
    calls = 0

    def fail_second(path: Path, target: Path) -> Path:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected second publication failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_second)
    with pytest.raises(OSError, match="injected"):
        module.bank_once(tune, bank, every=5, keep=2)
    assert _committed(bank) == ["newD", "oldA", "oldB"]
    err = capsys.readouterr().err
    assert "global KEEP not confirmed" in err
    # C's copy was verified before its rename failed: a complete stage is left for the next pass.
    (stage,) = bank.glob(".bank-stage-*")
    assert (stage / "trainer.pt").read_text() == "newC"
    assert f"left {stage.name} for the next pass to publish" in err
    monkeypatch.setattr(Path, "rename", rename)
    module.bank_once(tune, bank, every=5, keep=2)
    assert _markers(bank) == ["newC", "newD"]


def test_trim_failure_is_not_reported_as_realized_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_trim_failure")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "old", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    old_bank = next(bank.glob("bank_*"))
    _checkpoint(tune, "train_trial_B", 5, "new", 20)
    remove = module._delete

    def fail(path: Path) -> None:
        if path.parent == old_bank:
            raise PermissionError("injected trim failure")
        remove(path)

    monkeypatch.setattr(module, "_delete", fail)
    with pytest.raises(PermissionError, match="injected"):
        module.bank_once(tune, bank, every=5, keep=1)
    assert _markers(bank) == ["new", "old"]
    assert "global KEEP not confirmed" in capsys.readouterr().err


def test_managed_looking_bank_symlink_is_pinned_not_followed(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "protected")
    assert _run(script, tune).returncode == 0
    path = next(_bank(root).glob("bank_*"))
    protected = tmp_path / "protected fixture"
    path.rename(protected)
    path.symlink_to(protected, target_is_directory=True)
    before = _snapshot(protected)
    result = _run(script, tune)
    assert result.returncode != 0
    assert _snapshot(protected) == before
    assert path.is_symlink()


def test_two_cooperative_writers_serialize_one_pass(tmp_path: Path) -> None:
    import sys
    import time

    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A")
    _checkpoint(tune, "train_trial_B", 5, "B")
    helper = SCRIPTS / "bank_rolling_checkpoints.py"
    ready, release, attempted, acquired = [tmp_path / name for name in ("ready", "release", "attempted", "acquired")]
    setup = f"import runpy,time; from pathlib import Path; m=runpy.run_path({str(helper)!r}); "
    first = setup + f'''
copy=m['shutil'].copytree
def blocking(src,dst,**kw):
 Path({str(ready)!r}).touch()
 deadline=time.monotonic()+15
 while not Path({str(release)!r}).exists():
  if time.monotonic()>deadline: raise TimeoutError('release deadline')
  time.sleep(.01)
 return copy(src,dst,**kw)
m['shutil'].copytree=blocking
m['bank_once'](Path({str(tune)!r}),Path({str(bank)!r}),every=5,keep=2)
'''
    second = setup + f'''
lock=m['fcntl'].flock
def observed(fd,operation):
 Path({str(attempted)!r}).touch()
 lock(fd,operation)
 Path({str(acquired)!r}).touch()
m['fcntl'].flock=observed
m['bank_once'](Path({str(tune)!r}),Path({str(bank)!r}),every=5,keep=2)
'''

    def wait_file(path: Path) -> None:
        deadline = time.monotonic() + 10
        while not path.exists():
            if time.monotonic() > deadline:
                raise AssertionError(f"missing subprocess boundary: {path.name}")
            time.sleep(.01)

    children: list[subprocess.Popen[str]] = []
    try:
        children.append(subprocess.Popen([sys.executable, "-c", first], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        wait_file(ready)
        children.append(subprocess.Popen([sys.executable, "-c", second], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        wait_file(attempted)
        assert not acquired.exists()  # First process is inside copy with lock held.
        release.touch()
        for child in children:
            out, err = child.communicate(timeout=15)
            assert child.returncode == 0, (out, err)
        assert acquired.exists()
        assert _markers(bank) == ["A", "B"]
        assert not list(bank.glob(".bank-stage-*"))
    finally:
        release.touch(exist_ok=True)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("keep", [0, -1])
def test_invalid_retention_cannot_delete_or_create_a_bank(tmp_path: Path, keep: int) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    result = _run(script, tune, keep=keep)
    assert result.returncode != 0
    assert "positive integers" in result.stderr
    assert not _bank(root).exists()


def test_unrecognized_files_and_abandoned_stages_are_pinned_slots(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    bank = _bank(root)
    bank.mkdir(parents=True)
    (bank / "operator-note").write_text("do not delete")
    stage = bank / ".bank-stage-abandoned"
    stage.mkdir()
    (stage / "partial").write_text("not automatically owned")
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    before = _snapshot(bank)
    result = _run(script, tune, keep=2)
    assert result.returncode != 0
    assert "2 unidentified legacy entries" in result.stderr
    assert _snapshot(bank) == before


def test_managed_metadata_without_weights_is_not_treated_as_completed_bank(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    assert _run(script, tune).returncode == 0
    weights = next(_bank(root).glob("bank_*/trainer.pt"))
    weights.unlink()
    before = _snapshot(_bank(root))
    result = _run(script, tune)
    assert result.returncode != 0
    assert "untrusted existing bank entry" in result.stderr
    assert _snapshot(_bank(root)) == before


@pytest.mark.parametrize("location", ["tune", "trial", "checkpoint", "nested", "bank_alias", "trial_alias", "checkpoint_alias"])
def test_destination_inside_source_is_rejected_before_any_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_containment")
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    if location == "trial_alias":
        external_trial = tmp_path / "external-trial"
        source.parent.rename(external_trial)
        (tune / "train_trial_A").symlink_to(external_trial, target_is_directory=True)
        source = external_trial / source.name
    elif location == "checkpoint_alias":
        external_source = tmp_path / "external" / source.name
        external_source.parent.mkdir()
        source.rename(external_source)
        source.symlink_to(external_source, target_is_directory=True)
        source = external_source
    destination = {"tune": tune, "trial": source.parent, "checkpoint": source}.get(location, source / "new-bank")
    if location == "bank_alias":
        alias = tmp_path / "bank-alias"
        alias.symlink_to(source, target_is_directory=True)
        destination = alias / "new-bank"
    before = module._signature(tune)
    source_before = module._signature(source)

    def no_copy(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("copy must not be reached")

    monkeypatch.setattr(module.shutil, "copytree", no_copy)
    with pytest.raises(ValueError, match="outside source tune/trial/checkpoint roots"):
        module.bank_once(tune, destination, every=5, keep=24)
    assert module._signature(tune) == before
    assert module._signature(source) == source_before
    assert not (destination / ".bank.lock").exists()


def test_sibling_bank_of_source_tune_is_supported(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "experiment/tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank = tune.parent / "bank"
    result = _run(script, tune, bank=bank)
    assert result.returncode == 0, result.stderr
    assert _markers(bank) == ["A"]
    assert not _bank(root).exists()


def test_symlink_source_weights_refused_without_following_target(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    target = tmp_path / "external-weights"
    target.write_text("external A")
    (source / "trainer.pt").unlink()
    (source / "trainer.pt").symlink_to(target)
    before = _snapshot(source)
    result = _run(script, tune)
    assert result.returncode != 0
    assert "regular non-symlink trainer.pt" in result.stderr
    assert not list(_bank(root).glob("bank_*"))
    assert _snapshot(source) == before
    assert target.read_text() == "external A"


def test_existing_linked_weights_are_pinned_not_deleted_or_migrated(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    assert _run(script, tune).returncode == 0
    weights = next(_bank(root).glob("bank_*/trainer.pt"))
    target = tmp_path / "external-weights"
    target.write_text("operator A")
    weights.unlink()
    weights.symlink_to(target)
    before = _snapshot(_bank(root))
    result = _run(script, tune)
    assert result.returncode != 0
    assert "untrusted existing bank entry" in result.stderr
    assert weights.is_symlink()
    assert _snapshot(_bank(root)) == before
    assert target.read_text() == "operator A"


def test_optional_sidecar_link_is_preserved_not_an_independent_snapshot(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    target = tmp_path / "external-sidecar"
    target.write_text("old external data")
    (source / "optional-sidecar").symlink_to(target)
    assert _run(script, tune).returncode == 0
    sidecar = next(_bank(root).glob("bank_*/optional-sidecar"))
    assert sidecar.is_symlink()
    target.write_text("changed external data")
    result = _run(script, tune)
    assert result.returncode == 0, result.stderr
    assert "banked" not in result.stdout  # Target content is not in the signature.
    assert sidecar.read_text() == "changed external data"


def test_dangling_reserved_provenance_link_cannot_redirect_metadata_write(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    target = tmp_path / "outside-bank.json"
    (source / ".bank-provenance.json").symlink_to(target)
    result = _run(script, tune)
    assert result.returncode != 0
    assert "reserved bank metadata" in result.stderr
    assert not target.exists()
    assert not list(_bank(root).glob("bank_*"))
    assert (source / ".bank-provenance.json").is_symlink()


def test_symlink_bank_provenance_is_pinned_without_following_or_migrating(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    assert _run(script, tune).returncode == 0
    provenance = next(_bank(root).glob("bank_*/.bank-provenance.json"))
    target = tmp_path / "operator-metadata.json"
    target.write_bytes(provenance.read_bytes())
    provenance.unlink()
    provenance.symlink_to(target)
    before = target.read_bytes()
    result = _run(script, tune)
    assert result.returncode != 0
    assert "untrusted existing bank entry" in result.stderr
    assert provenance.is_symlink()
    assert target.read_bytes() == before
    assert _markers(_bank(root)) == ["A"]


def test_fifo_provenance_is_pinned_without_opening_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fifo_metadata")
    bank = tmp_path / "bank_candidate"
    bank.mkdir()
    (bank / "trainer.pt").write_text("A")
    metadata = bank / ".bank-provenance.json"
    os.mkfifo(metadata)

    def no_read(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("unknown FIFO provenance must never be opened")

    monkeypatch.setattr(Path, "read_text", no_read)
    assert module._managed(bank) is None
    assert metadata.exists()


def test_fifo_reserved_lock_is_refused_before_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fifo_lock")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank.mkdir()
    lock = bank / ".bank.lock"
    os.mkfifo(lock)

    def no_open(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("known non-regular reserved lock must never be opened")

    monkeypatch.setattr(module.os, "open", no_open)
    with pytest.raises(ValueError, match="must be a regular file"):
        module.bank_once(tune, bank, every=5, keep=24)
    assert list(bank.iterdir()) == [lock]


def test_partial_trim_preserves_selected_new_and_the_next_pass_finishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A trim marks the entry mid-removal (provenance -> pending) before deleting anything,
    so a trim cut short is never a valid entry again; the next pass finishes it."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_partial_trim")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "obsolete A", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    obsolete = next(bank.glob("bank_*"))
    _checkpoint(tune, "train_trial_B", 5, "selected B", 20)
    real_delete = module._delete

    def partial_trim(path: Path) -> None:
        real_delete(path)
        if path.parent == obsolete:
            raise OSError("obsolete entry partially removed before trim fault")

    monkeypatch.setattr(module, "_delete", partial_trim)
    with pytest.raises(OSError, match="partially removed"):
        module.bank_once(tune, bank, every=5, keep=1)
    assert not (obsolete / "trainer.pt").exists()  # Old bank is NOT rolled back.
    assert not (obsolete / ".bank-provenance.json").exists()  # never a valid entry again
    assert (obsolete / ".bank-provenance.pending.json").is_file()
    assert _markers(bank) == ["selected B"]
    monkeypatch.setattr(module, "_delete", real_delete)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=1)
    assert f"finishing an interrupted trim of {obsolete.name}" in capsys.readouterr().out
    assert not obsolete.exists()
    assert _committed(bank) == ["selected B"]


def test_once_incomplete_source_reports_transient_failure_without_internal_retry(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = tune / "train_trial_A/checkpoint_000005"
    source.mkdir(parents=True)
    result = _run(script, tune)
    assert result.returncode != 0
    assert result.returncode == 75
    assert "TEMPORARY SOURCE" in result.stderr
    assert not list(_bank(root).glob("bank_*"))
    (source / "trainer.pt").write_text("completed A")
    result = _run(script, tune)  # Explicit restart, not an internal retry claim.
    assert result.returncode == 0, result.stderr
    assert _markers(_bank(root)) == ["completed A"]


@pytest.mark.parametrize("where", ["resolve", "signature", "copy"])
def test_new_source_disappearance_is_transient_without_bank_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_source_disappearance")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "retained A", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    before = _snapshot(bank)
    source = _checkpoint(tune, "train_trial_B", 5, "new B", 20)
    if where == "resolve":
        real_resolve = Path.resolve
        calls = 0

        def pruning_resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
            nonlocal calls
            if path == source:
                calls += 1
                if calls == 2:  # Discovery after the containment check.
                    shutil.rmtree(source)
            return real_resolve(path, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", pruning_resolve)
    elif where == "signature":
        real_signature = module._signature

        def pruning_signature(path: Path) -> str:
            if path == source:
                shutil.rmtree(source)
            return real_signature(path)

        monkeypatch.setattr(module, "_signature", pruning_signature)
    else:
        def pruning_copy(*_args: Any, **_kwargs: Any) -> None:
            shutil.rmtree(source)
            raise FileNotFoundError("source pruned during copy")

        monkeypatch.setattr(module.shutil, "copytree", pruning_copy)
    with pytest.raises(module.TransientSourceError):
        module.bank_once(tune, bank, every=5, keep=1)
    assert _snapshot(bank) == before
    assert not list(bank.glob(".bank-stage-*"))


def test_containment_resolve_tolerates_pruned_trial_without_writing_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_containment_prune")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    trial = source.parent
    real_resolve = Path.resolve

    def pruning_resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == trial and trial.exists():
            shutil.rmtree(trial)
        return real_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", pruning_resolve)
    module.bank_once(tune, bank, every=5, keep=1)
    assert not trial.exists()
    assert list(bank.iterdir()) == [bank / ".bank.lock"]


def test_missing_payload_in_still_present_banked_source_is_fatal(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    assert _run(script, tune).returncode == 0
    (source / "trainer.pt").unlink()
    before = _snapshot(_bank(root))
    result = _run(script, tune)
    assert result.returncode == 1
    assert "already-banked source lost trainer.pt" in result.stderr
    assert _snapshot(_bank(root)) == before


def _inject_helper(script: Path, code: str) -> None:
    helper = script.with_suffix(".py")
    text = helper.read_text()
    helper.write_text(text.replace('if __name__ == "__main__":', code + '\nif __name__ == "__main__":'))


def _sleep_gate(tmp_path: Path) -> tuple[Path, Path, Path]:
    tools = tmp_path / "fixture-bin"
    tools.mkdir()
    entered, release = tmp_path / "poll-sleep-entered", tmp_path / "poll-sleep-release"
    sleeper = tools / "sleep"
    sleeper.write_text(f'''#!/usr/bin/python3
from pathlib import Path
import time
Path({str(entered)!r}).touch()
deadline=time.monotonic()+10
while not Path({str(release)!r}).exists():
    if time.monotonic()>deadline: raise SystemExit(91)
    time.sleep(.01)
time.sleep(.02)
''')
    sleeper.chmod(0o755)
    return tools, entered, release


@pytest.mark.parametrize("race", ["incomplete", "changed_during_copy"])
def test_daemon_retries_only_precommit_source_race_at_next_poll(tmp_path: Path, race: str) -> None:
    import signal
    import time

    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "retained A", 10)
    assert _run(script, tune, keep=1).returncode == 0
    before = _snapshot(_bank(root))
    new = _checkpoint(tune, "train_trial_B", 5, "initial B", 20)
    if race == "incomplete":
        (new / "trainer.pt").unlink()
    else:
        flag = tmp_path / "mutated-once"
        _inject_helper(script, f'''
_real_copy = shutil.copytree
def _racing_copy(src, dst, **kwargs):
    result = _real_copy(src, dst, **kwargs)
    if not Path({str(flag)!r}).exists():
        (Path(src) / "trainer.pt").write_text("completed B")
        Path({str(flag)!r}).touch()
    return result
shutil.copytree = _racing_copy
''')
    tools, entered, release = _sleep_gate(tmp_path)
    env = {"PATH": f"{tools}:/usr/bin:/bin", "TUNE_DIR": str(tune), "KEEP": "1", "EVERY": "5", "SLEEP": "600"}
    output = tmp_path / "daemon-output"
    errors = tmp_path / "daemon-errors"
    with output.open("w") as out, errors.open("w") as err:
        child = subprocess.Popen(["bash", str(script)], env=env, stdout=out, stderr=err, text=True, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not entered.exists():
                assert child.poll() is None, errors.read_text()
                assert time.monotonic() < deadline, "missing controlled poll boundary"
                time.sleep(.01)
            assert "TEMPORARY SOURCE" in errors.read_text()
            assert _snapshot(_bank(root)) == before
            assert not list(_bank(root).glob(".bank-stage-*"))
            if race == "incomplete":
                (new / "trainer.pt").write_text("completed B")
                os.utime(new, ns=(20, 20))
            release.touch()
            deadline = time.monotonic() + 10
            while _committed_markers_while_live(_bank(root)) != ["completed B"]:
                assert child.poll() is None, errors.read_text()
                assert time.monotonic() < deadline, "source was not banked on a later poll"
                time.sleep(.01)
            assert child.poll() is None  # Continuous backup survived the race.
        finally:
            release.touch(exist_ok=True)
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=3)
    assert child.returncode is not None


def _gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def _committed(bank: Path) -> list[str]:
    return sorted(p.read_text() for p in bank.glob("bank_*/trainer.pt"))


_PARK = """
def _park():
    Path({entered!r}).write_text(str(os.getpid()))
    import time as _time
    _time.sleep(60)
"""
# Where a pass is killed, as code injected into the helper. Each parks the pass in that state.
_KILL_POINTS = {
    # pending provenance written, copy not started: metadata only
    "after_pending": """
_real_copy = shutil.copytree
def _parked_copy(src, dst, **kwargs):
    _park()
shutil.copytree = _parked_copy
""",
    # every sidecar copied, trainer.pt (copied last, by copy2) cut short
    "mid_copy": """
def _parked_copy2(src, dst, **kwargs):
    Path(dst).write_text("")
    _park()
shutil.copy2 = _parked_copy2
""",
    # trainer.pt copied whole, sidecar not yet copied. A copy never leaves this now, since
    # trainer.pt goes last; a version that copied in listing order did, and so does damage.
    "mid_copy_after_weights": """
_real_copy = shutil.copytree
def _parked_copy(src, dst, **kwargs):
    shutil.copy2(Path(src) / "trainer.pt", Path(dst) / "trainer.pt")
    _park()
shutil.copytree = _parked_copy
""",
    # whole payload copied, source check and final provenance not yet done
    "copied_unverified": """
_real_copy = _copy_checkpoint
def _copy_checkpoint(src, dst):
    _real_copy(src, dst)
    _park()
""",
    # final provenance written, rename to the entry name not yet done
    "verified_unpublished": """
_real_rename = Path.rename
def _parked_rename(self, target):
    if self.name.startswith(".bank-stage-"):
        _park()
    return _real_rename(self, target)
Path.rename = _parked_rename
""",
    # the pass failed after the copy (final marker write fails), and its cleanup is
    # killed after deleting the first payload file
    "mid_removal": """
_real_replace = os.replace
def _failing_replace(src, dst):
    if str(dst).endswith(".bank-provenance.json"):
        raise OSError("injected final-marker failure")
    return _real_replace(src, dst)
os.replace = _failing_replace
_real_delete = _delete
def _delete(path):
    _real_delete(path)
    _park()
""",
    # B published; the KEEP=1 trim of A has created its intent's temp file, not renamed it
    "trim_temp_written": """
_real_replace = os.replace
def _parked_replace(src, dst):
    if Path(src).name.startswith(".bank-trim.json.tmp-"):
        _park()
    return _real_replace(src, dst)
os.replace = _parked_replace
""",
    # B published; the KEEP=1 trim of A has written its intent, nothing else
    "trim_after_intent": """
_real_replace = os.replace
def _parked_replace(src, dst):
    if Path(src).name == ".bank-provenance.json" and Path(src).parent.name.startswith("bank_"):
        _park()
    return _real_replace(src, dst)
os.replace = _parked_replace
""",
    # B published; the trim of A has deleted its payload and pending marker, not its intent
    "trim_after_rmtree": """
_real_unlink = Path.unlink
def _parked_unlink(self, *args, **kwargs):
    if self.name == ".bank-trim.json" and self.parent.name.startswith("bank_"):
        _park()
    return _real_unlink(self, *args, **kwargs)
Path.unlink = _parked_unlink
""",
    # B published; the KEEP=1 trim of A has renamed A's marker but deleted nothing
    "trim_after_rename": """
_real_delete = _delete
def _delete(path):
    if Path(path).parent.name.startswith("bank_"):
        _park()
    _real_delete(path)
""",
    # B published; the KEEP=1 trim of A has deleted its first payload file (trainer.pt)
    "mid_trim": """
_real_delete = _delete
def _delete(path):
    _real_delete(path)
    if Path(path).parent.name.startswith("bank_"):
        _park()
""",
    # the first bank_* rmdir of the pass (a trim's or a finish's last step): everything in the
    # dir is deleted, its intent last, and the dir itself is not
    "before_entry_rmdir": """
_real_rmdir = Path.rmdir
def _parked_rmdir(self):
    if self.name.startswith("bank_"):
        _park()
    return _real_rmdir(self)
Path.rmdir = _parked_rmdir
""",
}


def _kill_a_parked_pass(tmp_path: Path, script: Path, tune: Path, point: str, how: str, keep: int,
                        before_signal=None) -> None:
    """Run one pass until it parks at ``point``, call ``before_signal``, signal its
    process group, and return once the helper has exited."""
    import signal
    import time

    entered = tmp_path / "parked"
    _inject_helper(script, (_PARK + _KILL_POINTS[point]).format(entered=str(entered)))
    env = {"PATH": "/usr/bin:/bin", "ONCE": "1", "EVERY": "5", "KEEP": str(keep), "SLEEP": "600",
           "TUNE_DIR": str(tune)}
    child = subprocess.Popen(["bash", str(script)], env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.monotonic() + 30
        while not (entered.exists() and entered.read_text()):
            assert child.poll() is None, "the pass ended before it parked"
            assert time.monotonic() < deadline, "the pass never parked"
            time.sleep(.01)
        helper_pid = int(entered.read_text())
        if before_signal is not None:
            before_signal()
        os.killpg(child.pid, getattr(signal, how))
        child.wait(timeout=10)
        deadline = time.monotonic() + 10
        while not _gone(helper_pid):
            assert time.monotonic() < deadline, "the bank pass outlived its signal"
            time.sleep(.01)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
    shutil.copy2(SCRIPTS / "bank_rolling_checkpoints.py", script.with_suffix(".py"))  # uninjected helper


def _two_sources_a_banked(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    bank = _bank(root)
    source_a = _checkpoint(tune, "train_trial_A", 5, "A", 10)
    (source_a / "pid_state.json").write_text('{"pid": "A"}')  # a sidecar: the payload is not one file
    os.utime(source_a, ns=(10, 10))
    assert _run(script, tune, keep=2).returncode == 0
    assert _committed(bank) == ["A"]
    source_b = _checkpoint(tune, "train_trial_B", 5, "B", 20)
    (source_b / "pid_state.json").write_text('{"pid": "B"}')  # a sidecar: the payload is not one file
    os.utime(source_b, ns=(20, 20))
    return script, tune, bank, source_b


# killed during A's KEEP=1 trim -> whether the next pass restores A (its payload intact)
_TRIM_KILLS = {"trim_after_intent": True, "trim_after_rename": True, "mid_trim": False, "trim_after_rmtree": False}
# killed at -> (stage left by the kill?, fate at the next pass, committed after it), per source state
_MATRIX = {
    ("after_pending", "kept"): (True, "remove", ["A", "B"]),
    ("after_pending", "pruned"): (True, "remove", ["A"]),
    ("mid_copy", "kept"): (True, "remove", ["A", "B"]),
    # Its trainer.pt shows the copy was cut. It was pinned for good: a legacy slot (follow-up review
    # r2 of #1692, pre-existing).
    ("mid_copy", "pruned"): (True, "remove", ["A"]),
    ("mid_copy_after_weights", "kept"): (True, "remove", ["A", "B"]),
    ("mid_copy_after_weights", "pruned"): (True, "pin", ["A"]),  # it may hold the only copy of B's weights
    ("copied_unverified", "kept"): (True, "remove", ["A", "B"]),
    ("copied_unverified", "pruned"): (True, "publish", ["A", "B"]),
    ("verified_unpublished", "kept"): (True, "publish", ["A", "B"]),
    ("verified_unpublished", "pruned"): (True, "publish", ["A", "B"]),
    ("mid_removal", "kept"): (True, "remove", ["A", "B"]),
    # Its removal intent finishes it. It was pinned for good: a legacy slot (follow-up review of #1692, m1).
    ("mid_removal", "pruned"): (True, "remove", ["A"]),
}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize(("point", "source"), sorted(_MATRIX))
def test_sigkill_at_every_step_loses_no_committed_entry_and_no_only_copy(tmp_path: Path, point: str,
                                                                         source: str) -> None:
    """KEEP=2 with A committed and B new (KEEP=1 for the trim step). The source is
    pruned, if at all, while the pass is parked, as Ray does without the bank lock."""
    leaves_stage, fate, committed = _MATRIX[point, source]
    script, tune, bank, source_b = _two_sources_a_banked(tmp_path)
    keep = 2
    intact_before = _intact_count(bank)

    _kill_a_parked_pass(tmp_path, script, tune, point, "SIGKILL", keep,
                        before_signal=(lambda: shutil.rmtree(source_b)) if source == "pruned" else None)

    staged = list(bank.glob(".bank-stage-*"))
    assert len(staged) == (1 if leaves_stage else 0)
    result = _run(script, tune, keep=keep)
    assert result.returncode == 0, result.stderr
    assert _committed(bank) == committed
    left = list(bank.glob(".bank-stage-*"))
    if fate == "pin":
        assert left == staged
        assert f"WARNING: keeping {staged[0].name} as a pinned legacy slot" in result.stderr
    else:
        assert left == []
    if fate == "publish":
        assert f"finished publishing a dead pass's stage {staged[0].name}" in result.stdout
        (published,) = [p for p in bank.glob("bank_*") if (p / "trainer.pt").read_text() == "B"]
        assert (published / "pid_state.json").read_text() == '{"pid": "B"}'
    if fate == "remove":
        assert f"removing orphaned stage {staged[0].name}" in result.stdout
    assert _intact_count(bank) >= min(keep, intact_before)


def _intact_count(bank: Path) -> int:
    """Committed entries whose every recorded payload item is present and unchanged."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_intact_count")
    count = 0
    for entry in bank.glob("bank_*"):
        read = module._read_provenance(entry / ".bank-provenance.json")
        if read is not None and module._managed(entry) is not None \
                and module._recorded_state(entry, read[1])[0] == module.INTACT:
            count += 1
    return count


def _every_committed_entry_matches_its_digests(bank: Path) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_integrity")
    for entry in bank.glob("bank_*"):
        read = module._read_provenance(entry / ".bank-provenance.json")
        assert read is not None, entry
        assert module._payload(entry) == read[1], entry


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize("point", sorted(_TRIM_KILLS))
@pytest.mark.parametrize("next_keep", [1, 3])
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_a_killed_trim_is_restored_while_intact_and_finished_only_when_not(
    tmp_path: Path, point: str, next_keep: int, source: str,
) -> None:
    """A KEEP=1 pass trims A for B and is killed; A's source is then kept or pruned;
    the next pass runs at the same KEEP or a raised one. An intact A is restored and
    ranked by the CURRENT policy (kept at KEEP=3, trimmed again at KEEP=1); a partly
    deleted A is finished (and recopied if its source is still there)."""
    script, tune, bank, _source_b = _two_sources_a_banked(tmp_path)
    source_a = tune / "train_trial_A/checkpoint_000005"
    intact_before = _intact_count(bank)

    _kill_a_parked_pass(tmp_path, script, tune, point, "SIGKILL", 1,
                        before_signal=(lambda: shutil.rmtree(source_a)) if source == "pruned" else None)

    (mid,) = [p for p in bank.glob("bank_*") if (p / ".bank-trim.json").exists()]
    result = _run(script, tune, keep=next_keep)
    assert result.returncode == 0, result.stderr
    restored = _TRIM_KILLS[point]
    if restored:
        assert f"restoring {mid.name}" in result.stdout
        expected = ["B"] if next_keep == 1 else ["A", "B"]
    else:
        assert f"finishing an interrupted trim of {mid.name}" in result.stdout
        expected = ["A", "B"] if next_keep == 3 and source == "kept" else ["B"]
    assert _committed(bank) == expected
    assert list(bank.glob("*/.bank-trim.json")) == []
    assert list(bank.glob(".bank-stage-*")) == []
    assert "WARNING" not in result.stderr
    _every_committed_entry_matches_its_digests(bank)
    assert _intact_count(bank) >= min(next_keep, intact_before)


@pytest.mark.parametrize("name", [".bank-provenance.json", ".bank-provenance.pending.json",
                                  ".bank-verdict.json", ".bank-trim.json", ".bank-remove.json",
                                  ".bank-trim.json.tmp-424242", ".bank-verdict.json.tmp-7",
                                  ".bank-remove.json.tmp-7"])
def test_a_source_holding_a_reserved_bank_name_is_refused(tmp_path: Path, name: str) -> None:
    """A reserved name in a source would be excluded from its digests (or read as bank
    state) and dropped from the copy without a trace: refuse it. That includes the reserved
    temp names (Codex P2 4765537104): a recovered publication drops them as bank metadata."""
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    source = _checkpoint(tune, "train_trial_A", 5, "A")
    (source / name).write_text("{}")
    result = _run(script, tune)
    assert result.returncode != 0
    assert "reserved bank metadata in source checkpoint" in result.stderr
    assert not list(_bank(root).glob("bank_*"))


def test_a_stage_renamed_into_the_bank_by_hand_is_pinned_never_deleted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """#1652 review: a pinned stage renamed to its entry name by hand looked like a
    trim to finish and was deleted, though it was the only copy. No trim intent: pinned."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_hand_published")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    shutil.rmtree(src)  # the stage holds the only copy
    fate, entry, _why = module.stage_fate(stage)
    assert fate == module.PUBLISH
    by_hand = stage.parent / entry.name
    stage.rename(by_hand)
    before = _snapshot(stage.parent)
    module.bank_once(tmp_path / "tune", stage.parent, every=5, keep=2)
    assert _snapshot(stage.parent) == before
    err = capsys.readouterr().err
    assert f"WARNING: {by_hand.name} has a bank entry's name but is not a valid entry" in err
    assert "no supported way to publish or repair it by hand" in err
    assert "resolve it by hand" not in err


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize("point", ["copied_unverified", "verified_unpublished"])
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_sigterm_cleanup_applies_the_same_stage_fate(tmp_path: Path, point: str, source: str) -> None:
    """SIGTERM runs the pass's own cleanup, which uses stage_fate: an unverified copy
    of a source that still holds B is removed; anything that may be the only copy
    is left for the next pass, which publishes it."""
    script, tune, bank, source_b = _two_sources_a_banked(tmp_path)

    _kill_a_parked_pass(tmp_path, script, tune, point, "SIGTERM", 2,
                        before_signal=(lambda: shutil.rmtree(source_b)) if source == "pruned" else None)

    staged = list(bank.glob(".bank-stage-*"))
    assert len(staged) == (0 if (point, source) == ("copied_unverified", "kept") else 1)
    assert _committed(bank) == ["A"]
    result = _run(script, tune, keep=2)
    assert result.returncode == 0, result.stderr
    assert list(bank.glob(".bank-stage-*")) == []
    assert _committed(bank) == ["A", "B"]


def test_a_copy_whose_source_is_pruned_mid_copy_is_not_deleted_by_the_failing_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review finding (R3): Ray prunes B while the bank copies it, the copy then errors.
    The pass's own cleanup used to delete the byte-complete stage, B's only copy."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_pruned_mid_copy")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    module.bank_once(tune, bank, every=5, keep=2)
    source_b = _checkpoint(tune, "train_trial_B", 5, "B", 20)
    real_copy = module._copy_checkpoint

    def copy_then_prune(src: Path, dst: Path) -> None:
        real_copy(src, dst)
        shutil.rmtree(source_b)
        raise OSError("injected copy error after the source was pruned")

    monkeypatch.setattr(module, "_copy_checkpoint", copy_then_prune)
    with pytest.raises(module.TransientSourceError):
        module.bank_once(tune, bank, every=5, keep=2)
    assert len(list(bank.glob(".bank-stage-*"))) == 1
    monkeypatch.setattr(module, "_copy_checkpoint", real_copy)
    module.bank_once(tune, bank, every=5, keep=2)
    assert list(bank.glob(".bank-stage-*")) == []
    assert _committed(bank) == ["A", "B"]


def _fate_stage(module: Any, tmp_path: Path, *, marker: str | None, digests: bool = True,
                payload: bool = True) -> tuple[Path, Path]:
    """A stage of source B with the given marker (pending/final/None), as the pass writes it."""
    source = _checkpoint(tmp_path / "tune", "train_trial_B", 5, "B", 20)
    (source / "pid_state.json").write_text("{}")
    entry = module.Entry(module._identity(source.resolve()), 5, source.resolve(), 20, module._signature(source))
    stage = tmp_path / "bank" / ".bank-stage-ab12cd34"
    stage.mkdir(parents=True)
    meta = entry.metadata()
    if digests:
        meta["payload"] = module._payload(source)
    if marker is not None:
        name = ".bank-provenance.json" if marker == "final" else ".bank-provenance.pending.json"
        (stage / name).write_text(json.dumps(meta))
    if payload:
        for name in ("trainer.pt", "pid_state.json"):
            shutil.copy2(source / name, stage / name)
    return stage, source


@pytest.mark.parametrize("marker", ["pending", "final", None])
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_stage_fate_rule_1_metadata_only_is_removed_whatever_the_source(tmp_path: Path, marker: str | None,
                                                                         source: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_1")
    stage, src = _fate_stage(module, tmp_path, marker=marker, payload=False)
    if source == "pruned":
        shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == module.REMOVE


@pytest.mark.parametrize(("source", "tamper", "fate"), [
    ("kept", None, "remove"),               # the source is the copy
    ("kept", "trainer", "remove"),
    ("pruned", None, "publish"),            # verified against the recorded digests
    ("pruned", "trainer", "pin"),           # damaged (the recorded size): never deleted, never published
    ("pruned", "missing_trainer", "remove"),  # a cut copy (follow-up review r2 of #1692, pre-existing)
    ("pruned", "truncated_trainer", "remove"),
    ("pruned", "longer_trainer", "pin"),    # not what a cut leaves
    ("pruned", "trainer_dir", "pin"),
    ("pruned", "missing_sidecar", "pin"),   # its trainer.pt may be the only copy of those weights
    ("pruned", "extra_file", "pin"),
    ("pruned", "no_digests", "pin"),        # nothing recorded to verify against
])
def test_stage_fate_rule_2_unverified_payload(tmp_path: Path, source: str, tamper: str | None, fate: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_2")
    stage, src = _fate_stage(module, tmp_path, marker="pending", digests=tamper != "no_digests")
    _tamper(stage, tamper)
    if source == "pruned":
        shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == fate


def _tamper(stage: Path, tamper: str | None) -> None:
    if tamper == "trainer":
        (stage / "trainer.pt").write_text("b")
    elif tamper == "missing_trainer":
        (stage / "trainer.pt").unlink()
    elif tamper == "truncated_trainer":
        (stage / "trainer.pt").write_text("")
    elif tamper == "longer_trainer":
        (stage / "trainer.pt").write_text("BB")
    elif tamper == "trainer_dir":
        (stage / "trainer.pt").unlink()
        (stage / "trainer.pt").mkdir()
    elif tamper == "missing_sidecar":
        (stage / "pid_state.json").unlink()
    elif tamper == "extra_file":
        (stage / "stray").write_text("x")


@pytest.mark.parametrize(("tamper", "fate"), [
    (None, "publish"),
    ("trainer", "pin"),            # trainer.pt re-checked against the digest at publish
    ("missing_trainer", "pin"),
    ("missing_sidecar", "pin"),
    ("no_digests", "pin"),         # e.g. an operator-renamed entry from before digests: kept, not guessed
])
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_stage_fate_rule_3_marked_complete(tmp_path: Path, tamper: str | None, fate: str, source: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_3")
    stage, src = _fate_stage(module, tmp_path, marker="final", digests=tamper != "no_digests")
    _tamper(stage, tamper)
    if source == "pruned":
        shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == fate


def test_a_complete_stage_whose_entry_name_is_taken_is_pinned_and_the_entry_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_taken")
    stage, _src = _fate_stage(module, tmp_path, marker="final")
    fate, entry, _why = module.stage_fate(stage)
    assert fate == module.PUBLISH
    taken = stage.parent / entry.name
    taken.mkdir()
    (taken / "trainer.pt").write_text("someone else's")
    module._recover_stages(stage.parent)
    assert (stage / "trainer.pt").read_text() == "B"
    assert (taken / "trainer.pt").read_text() == "someone else's"
    assert f"WARNING: keeping {stage.name} as a pinned legacy slot" in capsys.readouterr().err


@pytest.mark.parametrize("marker", ["pending", "final"])
def test_a_recorded_payload_whose_trainer_pt_is_not_a_regular_file_is_never_published(tmp_path: Path,
                                                                                      marker: str) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_link")
    stage, src = _fate_stage(module, tmp_path, marker=marker)
    name = ".bank-provenance.json" if marker == "final" else ".bank-provenance.pending.json"
    meta = json.loads((stage / name).read_text())
    (stage / "trainer.pt").unlink()
    (stage / "trainer.pt").symlink_to("elsewhere")
    meta["payload"]["trainer.pt"] = ["l", "elsewhere"]  # digests that would match the link
    (stage / name).write_text(json.dumps(meta))
    shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == module.PIN


def test_a_bank_dir_whose_pending_marker_names_another_entry_is_not_trimmed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Only a dir provably mid-trim (its pending marker names exactly this entry) is finished."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_foreign_pending")
    stage, _src = _fate_stage(module, tmp_path, marker="pending")
    foreign = stage.parent / ("bank_" + "0" * 64 + "__checkpoint_000005")
    stage.rename(foreign)
    before = _snapshot(foreign.parent)
    module._resolve_interrupted_trims(foreign.parent)
    assert _snapshot(foreign.parent) == before
    assert "finishing an interrupted trim" not in capsys.readouterr().out


def test_a_pinned_mismatch_is_hashed_once_until_its_files_change(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_verdict_cache")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    _tamper(stage, "trainer")
    shutil.rmtree(src)
    real_payload = module._payload
    hashed: list[Path] = []

    def counting(root: Path) -> dict:
        hashed.append(root)
        return real_payload(root)

    monkeypatch.setattr(module, "_payload", counting)
    assert module.stage_fate(stage)[0] == module.PIN
    assert hashed == [stage]
    assert (stage / ".bank-verdict.json").is_file()
    assert module.stage_fate(stage)[0] == module.PIN
    assert hashed == [stage]  # cached: the same files are not re-hashed
    (stage / "trainer.pt").write_text("bb")  # the files changed (longer, so not a cut): verified again
    assert module.stage_fate(stage)[0] == module.PIN
    assert hashed == [stage, stage]
    (stage / "trainer.pt").write_text("")  # shorter: a cut copy, told by its lstat alone
    assert module.stage_fate(stage)[0] == module.REMOVE
    assert hashed == [stage, stage]


def test_a_repair_with_the_same_size_and_mtime_is_still_verified_again(tmp_path: Path) -> None:
    """#1652 review nit: `cp -p` / `touch -r` can restore size and mtime; ctime cannot be set."""
    import time

    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_verdict_ctime")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    weights = stage / "trainer.pt"
    original = weights.read_bytes()
    weights.write_bytes(b"b" * len(original))  # damaged, same size
    shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == module.PIN  # mismatch cached
    damaged = weights.stat()
    time.sleep(0.01)
    weights.write_bytes(original)
    os.utime(weights, ns=(damaged.st_atime_ns, damaged.st_mtime_ns))  # same size and mtime as cached
    assert module.stage_fate(stage)[0] == module.PUBLISH


def test_a_match_is_never_cached_and_a_repaired_stage_publishes_without_the_cache(tmp_path: Path) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_verdict_repair")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    original = (stage / "trainer.pt").read_bytes()
    _tamper(stage, "trainer")
    shutil.rmtree(src)
    assert module.stage_fate(stage)[0] == module.PIN
    assert (stage / ".bank-verdict.json").is_file()
    (stage / "trainer.pt").write_bytes(original)  # repaired: new mtime, so the cache no longer applies
    os.utime(stage / "trainer.pt", ns=(1, 1))
    fate, entry, _why = module.stage_fate(stage)
    assert fate == module.PUBLISH
    assert json.loads((stage / ".bank-verdict.json").read_text())["match"] is False  # a match is never cached
    module._recover_stages(stage.parent)
    published = stage.parent / entry.name
    assert not (published / ".bank-verdict.json").exists()
    assert module._managed(published) == entry


def test_stage_fate_payload_without_a_readable_marker_is_pinned(tmp_path: Path) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_unmarked")
    stage, _src = _fate_stage(module, tmp_path, marker=None)
    assert module.stage_fate(stage)[0] == module.PIN


@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_an_interrupted_removal_never_leaves_a_stage_that_looks_complete(tmp_path: Path, source: str,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex P2: deleting a complete stage must invalidate its marker first, so a
    removal cut short after one sidecar is never published as complete. Its removal intent,
    written before anything else, makes the next pass finish it whatever the source: once the
    source was pruned it was PIN, a legacy slot for good (follow-up review of #1692, m1)."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_interrupted_removal")
    stage, src = _fate_stage(module, tmp_path, marker="final")
    assert module.stage_fate(stage)[0] == module.PUBLISH
    real_delete = module._delete

    def delete_one_then_die(path: Path) -> None:
        real_delete(path)
        raise KeyboardInterrupt  # stands in for the kill

    monkeypatch.setattr(module, "_delete", delete_one_then_die)
    with pytest.raises(KeyboardInterrupt):
        module._remove_stage(stage)
    assert not (stage / ".bank-provenance.json").exists()
    assert (stage / ".bank-provenance.pending.json").is_file()  # the marker goes last
    assert json.loads((stage / ".bank-remove.json").read_text()) == {"stage_removal": 1, "stage": stage.name}
    if source == "pruned":
        shutil.rmtree(src)
    fate, _entry, why = module.stage_fate(stage)
    assert fate == module.REMOVE
    assert why.startswith("a removal of it was cut short" if source == "pruned" else "an unverified copy;")


def _stage(bank: Path, files: dict[str, str]) -> Path:
    stage = bank / ".bank-stage-ab12cd34"
    stage.mkdir(parents=True)
    for name, text in files.items():
        (stage / name).write_text(text)
    return stage


@pytest.mark.parametrize("files", [{}, {".bank-provenance.pending.json": '{"format_ver'}])
def test_a_stage_whose_copy_never_started_is_removed(tmp_path: Path, files: dict[str, str]) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank = _bank(root)
    _stage(bank, files)

    result = _run(script, tune, keep=1)

    assert result.returncode == 0, result.stderr
    assert list(bank.glob(".bank-stage-*")) == []
    assert _committed(bank) == ["A"]


@pytest.mark.parametrize("files", [
    {"trainer.pt": "B"},  # the previous version wrote no pending marker
    {"trainer.pt": "B", ".bank-provenance.pending.json": '{"format_ver'},  # unreadable marker, copied bytes
    {"trainer.pt": "B", ".bank-provenance.json": "{}"},  # final provenance that does not validate
])
def test_a_stage_that_cannot_be_proven_incomplete_is_pinned(tmp_path: Path, files: dict[str, str]) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank = _bank(root)
    stage = _stage(bank, files)
    before = _snapshot(bank)

    result = _run(script, tune, keep=1)

    assert result.returncode != 0
    assert f"WARNING: keeping {stage.name} as a pinned legacy slot" in result.stderr
    assert "1 unidentified legacy entries consume KEEP=1" in result.stderr
    assert _snapshot(bank) == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/locks")
def test_stages_are_resolved_only_under_the_bank_lock(tmp_path: Path) -> None:
    """A stage seen while another pass holds the lock may be that pass's live
    copy: the resolution must wait for the lock."""
    import fcntl
    import time

    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank = _bank(root)
    stage = _stage(bank, {})  # a stage the next pass would remove
    lock = bank / ".bank.lock"
    lock.touch()
    env = {"PATH": "/usr/bin:/bin", "ONCE": "1", "EVERY": "5", "KEEP": "2", "SLEEP": "600", "TUNE_DIR": str(tune)}
    with open(lock, "rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        child = subprocess.Popen(["bash", str(script)], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        try:
            inode = os.stat(lock).st_ino
            deadline = time.monotonic() + 30
            while not any("->" in line and f":{inode} " in line
                          for line in Path("/proc/locks").read_text().splitlines()):
                assert child.poll() is None, child.communicate()
                assert time.monotonic() < deadline, "the pass never waited for the bank lock"
                time.sleep(.01)
            assert stage.is_dir()  # the waiting pass has not touched it
        finally:
            fcntl.flock(held, fcntl.LOCK_UN)
        _out, err = child.communicate(timeout=30)
    assert child.returncode == 0, err
    assert not stage.exists()
    assert _committed(bank) == ["A"]


def test_an_invalid_bank_entry_is_pinned_with_a_warning_not_removed(tmp_path: Path) -> None:
    """E.g. a trim killed mid-rmtree: nothing proves it incomplete, so it stays."""
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A")
    bank = _bank(root)
    husk = bank / ("bank_" + "0" * 64 + "__checkpoint_000005")
    husk.mkdir(parents=True)
    (husk / "trainer.pt").write_text("half")
    before = _snapshot(bank)

    result = _run(script, tune, keep=1)

    assert result.returncode != 0
    assert f"WARNING: {husk.name} has a bank entry's name but is not a valid entry" in result.stderr
    assert _snapshot(bank) == before


def test_the_sweep_recognises_exactly_the_names_mkdtemp_gives_a_stage(tmp_path: Path) -> None:
    """The sweep matches mkdtemp's name shape. If CPython changes it, the next
    pass would count a dead pass's stage as legacy again; fail here instead."""
    import tempfile

    helper = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_names")
    for _ in range(200):
        made = Path(tempfile.mkdtemp(prefix=helper._STAGE_PREFIX, dir=tmp_path))
        assert helper._STAGE_NAME.fullmatch(made.name), made.name
    for name in (".bank-stage-abandoned", ".bank-stage-", "bank_.bank-stage-abcdefgh", ".bank-stage-ABCDEFGH"):
        assert helper._STAGE_NAME.fullmatch(name) is None, name


def test_a_reserved_stage_name_that_is_not_a_plain_directory_is_refused_not_removed(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    bank = _bank(root)
    bank.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("not bank data")
    (bank / ".bank-stage-l1nk_abc").symlink_to(target)

    result = _run(script, tune)

    assert result.returncode != 0
    assert "reserved stage name is not a plain directory" in result.stderr
    assert (bank / ".bank-stage-l1nk_abc").is_symlink()
    assert (target / "keep.txt").read_text() == "not bank data"


@pytest.mark.parametrize("failure", ["unchanged_copy", "cleanup", "partial_trim", "banked_rewrite", "unsafe_destination"])
def test_daemon_does_not_retry_unsafe_or_uncertain_bank_failures(tmp_path: Path, failure: str) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    old = _checkpoint(tune, "train_trial_A", 5, "A", 10)
    assert _run(script, tune, keep=1).returncode == 0
    new = _checkpoint(tune, "train_trial_B", 5, "B", 20)
    tools, entered, _release = _sleep_gate(tmp_path)
    env = {"PATH": f"{tools}:/usr/bin:/bin", "TUNE_DIR": str(tune), "KEEP": "1", "EVERY": "5", "SLEEP": "600"}
    if failure == "unchanged_copy":
        _inject_helper(script, '''
def _failed_copy(*args, **kwargs):
    raise OSError("destination copy failure; source unchanged")
shutil.copytree = _failed_copy
''')
    elif failure == "cleanup":
        _inject_helper(script, '''
_real_copy = shutil.copytree
def _changing_copy(src, dst, **kwargs):
    result = _real_copy(src, dst, **kwargs)
    (Path(src) / "trainer.pt").write_text("source changed")
    return result
def _delete(*args, **kwargs):
    raise PermissionError("stage cleanup uncertain")
shutil.copytree = _changing_copy
''')
    elif failure == "partial_trim":
        _inject_helper(script, '''
_real_delete = _delete
def _delete(path):
    _real_delete(path)
    if Path(path).parent.name.startswith("bank_"):
        raise OSError("obsolete entry partially trimmed")
''')
    elif failure == "banked_rewrite":
        (old / "trainer.pt").write_text("already banked source changed")
    else:
        env["BANK_DIR"] = str(new / "unsafe-bank")
    result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=False, timeout=10)
    assert result.returncode == 1, result.stderr
    assert not entered.exists()  # No later poll after unsafe/uncertain outcome.
    assert "retrying at the next poll" not in result.stderr
    if failure == "partial_trim":
        assert _markers(_bank(root)) == ["B"]
        assert "global KEEP not confirmed" in result.stderr


_THREE_FILES = ("a_meta.json", "pid_state.json", "trainer.pt")  # sorted: first, middle, last


def _killed_trim_after_rename(module: Any, tmp_path: Path, *, intent_entry: str | None = None,
                              nested: bool = False, trial: str = "train_trial_B", digests: bool = True,
                              version: int = 1) -> Path:
    """A committed entry whose trim wrote its intent and renamed its marker, then died.
    ``digests=False``: an entry banked before #1640."""
    source = _checkpoint(tmp_path / "tune", trial, 5, "B", 20)
    for name in _THREE_FILES[:2]:
        (source / name).write_text(f"{name} of B")
    if nested:
        (source / "sub" / "deep").mkdir(parents=True)
        (source / "sub" / "inner.bin").write_text("inner of B")
        (source / "sub" / "deep" / "leaf.bin").write_text("leaf of B")
    entry = module.Entry(module._identity(source.resolve()), 5, source.resolve(), 20, module._signature(source))
    path = tmp_path / "bank" / entry.name
    path.mkdir(parents=True)
    meta = entry.metadata()
    if digests:
        meta["payload"] = module._payload(source)
    shutil.copytree(source, path, dirs_exist_ok=True)
    (path / ".bank-provenance.pending.json").write_text(json.dumps(meta))
    (path / ".bank-trim.json").write_text(json.dumps(
        {"trim_intent": version, "entry": intent_entry or entry.name, "keep": 1}))
    shutil.rmtree(source)  # the entry holds the only copy
    return path


@pytest.mark.parametrize("unreadable", _THREE_FILES)
def test_a_read_error_while_verifying_a_killed_trim_pins_it_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], unreadable: str,
) -> None:
    """Codex P2 4764479811: an I/O error while hashing an intact entry read as a
    mismatch and finished the trim, deleting the only copy. It must pin."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_eio_{unreadable}")
    path = _killed_trim_after_rename(module, tmp_path)
    before = _snapshot(path.parent)
    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == unreadable and self.parent == path:
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    module._resolve_interrupted_trims(path.parent)
    monkeypatch.setattr(Path, "open", real_open)
    assert _snapshot(path.parent) == before
    captured = capsys.readouterr()
    assert "finishing an interrupted trim" not in captured.out
    assert f"WARNING: keeping {path.name}" in captured.err
    assert "could not be read" in captured.err
    module._resolve_interrupted_trims(path.parent)  # the error cleared: the next pass restores it
    assert module._managed(path) is not None
    assert not (path / ".bank-trim.json").exists()


@pytest.mark.parametrize("damage", ["truncated_marker", "no_digests", "marker_names_another_entry",
                                    "recorded_reserved_name"])
def test_a_killed_trim_whose_payload_cannot_be_verified_is_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str,
) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_unverifiable_{damage}")
    path = _killed_trim_after_rename(module, tmp_path)
    marker = path / ".bank-provenance.pending.json"
    meta = json.loads(marker.read_text())
    if damage == "truncated_marker":
        marker.write_text(marker.read_text()[: len(marker.read_text()) // 2])
    elif damage == "no_digests":
        del meta["payload"]
        marker.write_text(json.dumps(meta))
    elif damage == "marker_names_another_entry":
        meta["checkpoint_index"], meta["source_path"] = 10, meta["source_path"].replace("_000005", "_000010")
        marker.write_text(json.dumps(meta))
    else:  # banked before the name was reserved: the sidecar is in its digests, but excluded now
        (path / ".bank-verdict.json").write_text("an old sidecar")
        meta["payload"][".bank-verdict.json"] = ["f", 14, "0" * 64]
        marker.write_text(json.dumps(meta))
    before = _snapshot(path.parent)
    module._resolve_interrupted_trims(path.parent)
    assert _snapshot(path.parent) == before
    captured = capsys.readouterr()
    assert "finishing an interrupted trim" not in captured.out
    assert f"WARNING: keeping {path.name}" in captured.err


@pytest.mark.parametrize("payload", ["intact", "partly_deleted"])
def test_an_intent_naming_another_entry_is_never_acted_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: str,
) -> None:
    """#1652 review mutant Mb: only an intent naming THIS dir authorises restore or finish."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_foreign_intent_{payload}")
    path = _killed_trim_after_rename(module, tmp_path, intent_entry="bank_" + "0" * 64 + "__checkpoint_000005")
    if payload == "partly_deleted":
        (path / _THREE_FILES[0]).unlink()
    before = _snapshot(path.parent)
    module._resolve_interrupted_trims(path.parent)
    assert _snapshot(path.parent) == before
    out = capsys.readouterr().out
    assert "finishing an interrupted trim" not in out
    assert "restoring" not in out


def test_the_verdict_cache_never_writes_through_a_symlink(tmp_path: Path) -> None:
    """Codex P2 4764479817: an older writer's `.bank-verdict.json` symlink in a stage
    must not redirect the cache write outside BANK_DIR."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_verdict_symlink")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    _tamper(stage, "trainer")
    shutil.rmtree(src)
    outside = tmp_path / "outside.txt"
    outside.write_text("not the bank's")
    (stage / ".bank-verdict.json").symlink_to(outside)
    assert module.stage_fate(stage)[0] == module.PIN
    assert outside.read_text() == "not the bank's"
    assert (stage / ".bank-verdict.json").is_symlink()
    assert not list(stage.glob(".bank-verdict.json.tmp-*"))
    (stage / ".bank-verdict.json").unlink()  # with no link there, the cache is a regular file
    assert module.stage_fate(stage)[0] == module.PIN
    verdict = stage / ".bank-verdict.json"
    assert verdict.is_file()
    assert not verdict.is_symlink()
    assert json.loads(verdict.read_text())["match"] is False


def test_a_read_error_while_verifying_a_stage_leaves_it_unread_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_fate fails closed on a read error (never REMOVE), says why and never caches the error
    as a mismatch. It is UNREAD, not PIN (review of #1692): a slot of unknown rank, not a legacy
    slot, and its marker was read, so its entry is known."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_eio")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    shutil.rmtree(src)
    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "trainer.pt" and self.parent == stage:
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    fate, entry, why = module.stage_fate(stage)
    assert fate == module.UNREAD
    assert entry is not None
    assert entry.source.parent.name == "train_trial_B"
    assert "could not be read" in why
    assert not (stage / ".bank-verdict.json").exists()
    monkeypatch.setattr(Path, "open", real_open)
    assert module.stage_fate(stage)[0] == module.PUBLISH


_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@pytest.mark.parametrize("how", ["chmod", "injected"])
@pytest.mark.parametrize("where", ["sub", "sub/deep", "sub/inner.bin", "vanished:sub/deep"])
def test_an_unreadable_or_vanishing_part_of_a_killed_trim_pins_it_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], how: str, where: str,
) -> None:
    """#1652 review round 3: Path.rglob silently skipped an unlistable directory, so an
    INTACT interrupted trim listed short, read as a proven mismatch and was finished
    (deleted). Any listing or read error anywhere under the entry must pin it."""
    vanished = where.startswith("vanished:")
    rel = where.split(":", 1)[-1]
    if how == "chmod" and vanished:
        pytest.skip("a vanishing directory is injected only")
    if how == "chmod" and _AS_ROOT:
        pytest.skip("root reads chmod-000 paths; the injected variant covers this run")
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_walk_{how}_{rel.replace('/', '_')}")
    path = _killed_trim_after_rename(module, tmp_path, nested=True)
    target = path / rel
    before = _snapshot(path.parent)
    if how == "chmod":
        mode = target.stat().st_mode
        target.chmod(0)
        try:
            module._resolve_interrupted_trims(path.parent)
        finally:
            target.chmod(mode)
    else:
        real_scandir, real_open = os.scandir, Path.open
        error = FileNotFoundError(errno.ENOENT, "No such file or directory", str(target)) if vanished \
            else PermissionError(errno.EACCES, "Permission denied", str(target))

        def failing_scandir(directory: Any = ".") -> Any:
            if Path(directory) == target:
                raise error
            return real_scandir(directory)

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == target:
                raise error
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(os, "scandir", failing_scandir)
        monkeypatch.setattr(Path, "open", failing_open)
        module._resolve_interrupted_trims(path.parent)
        monkeypatch.setattr(os, "scandir", real_scandir)
        monkeypatch.setattr(Path, "open", real_open)
    assert _snapshot(path.parent) == before
    captured = capsys.readouterr()
    assert "finishing an interrupted trim" not in captured.out
    assert f"WARNING: keeping {path.name}" in captured.err
    module._resolve_interrupted_trims(path.parent)  # readable again: restored
    assert module._managed(path) is not None


def _committed_entry(module: Any, tmp_path: Path, trial: str = "train_trial_B") -> Path:
    path = _killed_trim_after_rename(module, tmp_path, trial=trial)
    os.replace(path / ".bank-provenance.pending.json", path / ".bank-provenance.json")
    (path / ".bank-trim.json").unlink()
    assert module._managed(path) is not None
    return path


def test_a_symlink_planted_at_the_trim_intent_is_refused_and_never_written_through(tmp_path: Path) -> None:
    """Codex P2 on eae1ce417: an older writer's `.bank-trim.json` sidecar symlink in a
    committed entry; trimming it followed the link and overwrote the outside file."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_intent_symlink")
    path = _committed_entry(module, tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("not the bank's")
    (path / ".bank-trim.json").symlink_to(outside)
    before = _snapshot(path.parent)
    with pytest.raises(ValueError, match="did not write; refusing to trim it"):
        module._trim_entry(path, 1)
    assert outside.read_text() == "not the bank's"
    assert (path / ".bank-trim.json").is_symlink()
    assert _snapshot(path.parent) == before


def test_a_stale_temp_link_beside_the_trim_intent_is_replaced_not_followed(tmp_path: Path) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_intent_temp_symlink")
    path = _committed_entry(module, tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("not the bank's")
    (path / f".bank-trim.json.tmp-{os.getpid()}").symlink_to(outside)
    module._trim_entry(path, 1)
    assert outside.read_text() == "not the bank's"
    assert not path.exists()


def test_a_stage_whose_contents_cannot_be_listed_is_unread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_unlistable")
    stage, src = _fate_stage(module, tmp_path, marker="pending", payload=False)  # would be REMOVE
    real_iterdir = Path.iterdir

    def failing_iterdir(self: Path) -> Any:
        if self == stage:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", failing_iterdir)
    fate, entry, why = module.stage_fate(stage)
    assert fate == module.UNREAD  # never REMOVE, and never a legacy slot (review of #1692)
    assert entry is None
    assert "could not be listed" in why
    assert src.exists()


@pytest.mark.parametrize("function", ["_payload", "_payload_key"])
@pytest.mark.parametrize("where", ["sub", "sub/deep"])
def test_payload_listing_raises_instead_of_skipping_an_unlistable_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, function: str, where: str,
) -> None:
    """Each listing raises on its own (``_payload`` also records a SOURCE's digests at
    stage time, where no ``_payload_key`` runs first): a short listing is never a result."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_walk_unit_{function}")
    path = _killed_trim_after_rename(module, tmp_path, nested=True)
    target = path / where
    real_scandir = os.scandir

    def failing_scandir(directory: Any = ".") -> Any:
        if Path(directory) == target:
            raise PermissionError(errno.EACCES, "Permission denied", str(target))
        return real_scandir(directory)

    monkeypatch.setattr(os, "scandir", failing_scandir)
    with pytest.raises(PermissionError):
        getattr(module, function)(path)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
def test_two_kills_leave_a_stale_temp_in_an_intact_entry_and_it_is_restored_not_deleted(tmp_path: Path) -> None:
    """#1652 review round 4 repro (Codex P2 4765158694). Kill 1: a KEEP=1 trim of A has
    created its intent's temp but not renamed it. Kill 2: the next KEEP=1 trim of A (a
    new pid, so the first temp stays) has renamed A's marker. A's source is pruned and
    KEEP raised to 3: A is intact apart from the stray temp, so it is restored and kept."""
    script, tune, bank, _source_b = _two_sources_a_banked(tmp_path)
    source_a = tune / "train_trial_A/checkpoint_000005"
    _kill_a_parked_pass(tmp_path, script, tune, "trim_temp_written", "SIGKILL", 1)
    (tmp_path / "parked").unlink()
    (stale,) = bank.glob("bank_*/.bank-trim.json.tmp-*")
    _kill_a_parked_pass(tmp_path, script, tune, "trim_after_rename", "SIGKILL", 1,
                        before_signal=lambda: shutil.rmtree(source_a))
    assert stale.exists()
    (mid,) = [p for p in bank.glob("bank_*") if (p / ".bank-trim.json").exists()]
    result = _run(script, tune, keep=3)
    assert result.returncode == 0, result.stderr
    assert f"restoring {mid.name}" in result.stdout
    assert _committed(bank) == ["A", "B"]
    assert not list(bank.glob("bank_*/.bank-trim.json*"))
    _every_committed_entry_matches_its_digests(bank)


@pytest.mark.parametrize("extra", [".bank-trim.json.tmp-424242", ".bank-verdict.json.tmp-7", "notes.txt~",
                                   "sub/stray.bin", ".hidden"])
def test_an_extra_file_in_an_intact_killed_trim_is_evidence_of_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: str,
) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_extra_{abs(hash(extra))}")
    path = _killed_trim_after_rename(module, tmp_path)
    (path / extra).parent.mkdir(parents=True, exist_ok=True)
    (path / extra).write_text("not in the record")
    module._resolve_interrupted_trims(path.parent, 3)
    out = capsys.readouterr().out
    assert f"restoring {path.name}" in out
    assert "finishing" not in out
    assert module._managed(path) is not None
    assert not list(path.glob(".bank-trim.json*")), "the owned temps are cleaned up on restore"


def _bank_with_a_damaged_newer_entry(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A (older) and B (newer) committed and intact, then B's trainer.pt damaged in the bank."""
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    bank = _bank(root)
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_B", 5, "B", 15)
    assert _run(script, tune, keep=2).returncode == 0
    assert _committed(bank) == ["A", "B"]
    (damaged,) = [p for p in bank.glob("bank_*") if (p / "trainer.pt").read_text() == "B"]
    (damaged / "trainer.pt").write_text("X")  # same size, other bytes: bit rot
    assert _intact_count(bank) == 1
    return script, tune, bank


def test_the_last_line_keeps_the_only_intact_copy_when_the_ranked_winner_is_damaged(tmp_path: Path) -> None:
    """KEEP=1, B (newer) wins the ranking but is damaged: trimming A would leave no intact
    copy. Nothing is deleted, and the WARNING names the damaged entry; the pass succeeds,
    so the daemon keeps banking (#1652 round 5 FIX 1)."""
    script, tune, bank = _bank_with_a_damaged_newer_entry(tmp_path)
    (damaged,) = [p for p in bank.glob("bank_*") if (p / "trainer.pt").read_text() == "X"]
    before = _snapshot(bank)
    result = _run(script, tune, keep=1)
    assert result.returncode == 0, result.stderr
    assert "last-line invariant" in result.stderr
    assert f"{damaged.name} (partial: recorded payload missing or changed: trainer.pt)" in result.stderr
    assert _snapshot(bank) == before
    assert _intact_count(bank) == 1


def test_the_last_line_keeps_keep_intact_copies_when_a_ranked_entry_is_damaged(tmp_path: Path) -> None:
    """KEEP=2 with a new C: the ranking keeps C and damaged B and trims A, which would leave
    one intact copy where the floor (min(2, capacity) = 2 here) asks for two. A stays; C is
    still banked, and the pass succeeds."""
    script, tune, bank = _bank_with_a_damaged_newer_entry(tmp_path)
    _checkpoint(tune, "train_trial_C", 5, "C", 20)
    result = _run(script, tune, keep=2)
    assert result.returncode == 0, result.stderr
    assert "last-line invariant" in result.stderr
    assert "global KEEP not realized this pass" in result.stderr
    assert sorted(_committed(bank)) == ["A", "C", "X"]
    assert _intact_count(bank) == 2


def test_a_bank_of_intact_entries_trims_exactly_the_ranked_out_victim(tmp_path: Path) -> None:
    root, script = _checkout(tmp_path)
    tune = tmp_path / "tune"
    bank = _bank(root)
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_B", 5, "B", 15)
    assert _run(script, tune, keep=2).returncode == 0
    _checkpoint(tune, "train_trial_C", 5, "C", 20)
    result = _run(script, tune, keep=2)
    assert result.returncode == 0, result.stderr
    assert _committed(bank) == ["B", "C"]
    assert _intact_count(bank) == 2


@pytest.mark.parametrize("site", ["trim", "finish", "recovered_stage", "failed_pass_stage"])
def test_every_deletion_site_consults_the_last_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    site: str) -> None:
    """With the invariant refusing, each deletion site deletes nothing and says so."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_gate_{site}")
    asked: list[Path] = []

    def refusing(_destination: Path, victim: Path, _need: int, _memo: dict) -> tuple[bool, str]:
        asked.append(victim)
        return False, "refused by the test"

    monkeypatch.setattr(module, "_deletion_allowed", refusing)
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    if site == "finish":
        victim = _killed_trim_after_rename(module, tmp_path)
        (victim / _THREE_FILES[0]).unlink()  # provably partly deleted
        before = _snapshot(victim.parent)
        module._resolve_interrupted_trims(victim.parent, 1)
    elif site == "recovered_stage":
        victim, _src = _fate_stage(module, tmp_path, marker="pending", payload=False)
        before = _snapshot(victim.parent)
        module._recover_stages(victim.parent, 1)
    elif site == "trim":
        _checkpoint(tune, "train_trial_A", 5, "A", 10)
        module.bank_once(tune, bank, every=5, keep=1)
        _checkpoint(tune, "train_trial_B", 5, "B", 20)
        (victim,) = bank.glob("bank_*")
        before = _snapshot(victim)
        module.bank_once(tune, bank, every=5, keep=1)  # a refusal no longer fails the pass
        assert _snapshot(victim) == before
        before = None
    else:
        _checkpoint(tune, "train_trial_A", 5, "A", 10)

        def failing_copy(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("injected copy failure")

        monkeypatch.setattr(module.shutil, "copytree", failing_copy)
        with pytest.raises(OSError, match="injected copy failure"):
            module.bank_once(tune, bank, every=5, keep=1)
        (victim,) = bank.glob(".bank-stage-*")
        before = None
    assert victim in asked
    assert victim.exists()
    if before is not None:
        assert _snapshot(victim.parent) == before


def test_deleting_what_is_not_an_intact_copy_never_needs_other_intact_entries(tmp_path: Path) -> None:
    """A provably partly deleted entry, and an orphan stage, are removed even in a bank with
    no other intact entry: removing them cannot lower the intact count."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_gate_nonintact")
    partial = _killed_trim_after_rename(module, tmp_path)
    (partial / _THREE_FILES[0]).unlink()
    module._resolve_interrupted_trims(partial.parent, 3)
    assert not partial.exists()
    stage, _src = _fate_stage(module, tmp_path / "second", marker="pending", payload=False)
    module._recover_stages(stage.parent, 3)
    assert not stage.exists()


def test_the_evidence_rule_alone_pins_an_unverifiable_trim_when_the_last_line_would_allow_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Another intact entry exists, so the last line would allow deleting the victim: the
    EIO verdict alone (UNKNOWN, not PARTIAL) must keep it."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_evidence_alone")
    other = _committed_entry(module, tmp_path, trial="train_trial_C")
    victim = _killed_trim_after_rename(module, tmp_path)
    assert other.parent == victim.parent
    before = _snapshot(victim.parent)
    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.parent == victim and self.name == "trainer.pt":
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    module._resolve_interrupted_trims(victim.parent, 1)
    monkeypatch.setattr(Path, "open", real_open)
    assert _snapshot(victim.parent) == before
    assert "finishing" not in capsys.readouterr().out


def test_a_stage_with_a_stale_cache_temp_still_verifies_and_publishes(tmp_path: Path) -> None:
    """A kill inside the mismatch-cache write leaves `.bank-verdict.json.tmp-<pid>`: metadata,
    not payload, so an otherwise verified stage still publishes."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_temp")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    shutil.rmtree(src)
    (stage / ".bank-verdict.json.tmp-31337").write_text("{")
    assert module.stage_fate(stage)[0] == module.PUBLISH


# ---- #1652 review round 5: an unverifiable entry slows trimming down; it never stops banking ----


def _strip_digests(entry: Path) -> str:
    """Rewrite a committed entry's provenance without digests, as an entry banked before
    #1640 has it. Returns the original text."""
    provenance = entry / ".bank-provenance.json"
    original = provenance.read_text()
    meta = json.loads(original)
    del meta["payload"]
    provenance.write_text(json.dumps(meta))
    return original


def _entry_of(bank: Path, marker: str) -> Path:
    (entry,) = [p for p in bank.glob("bank_*") if (p / "trainer.pt").read_text() == marker]
    return entry


@pytest.mark.parametrize("why", ["no_digests", "unreadable"])
def test_an_unverifiable_kept_entry_is_not_counted_as_intact_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: str,
) -> None:
    """KEEP=2: U (kept, cannot be verified) and C (new, intact) are ranked in, A is ranked
    out. Trimming A would leave one verified-intact entry where the floor asks for two, so
    A stays. The refusal names U and why; the pass completes (no exception)."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_unknown_kept_{why}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_U", 5, "U", 15)
    module.bank_once(tune, bank, every=5, keep=2)
    victim, unknown = _entry_of(bank, "A"), _entry_of(bank, "U")
    if why == "no_digests":
        _strip_digests(unknown)
    else:
        real_open = Path.open

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self.parent == unknown and self.name == "trainer.pt":
                raise OSError(errno.EIO, "Input/output error", str(self))
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", failing_open)
    before = _snapshot(victim)
    _checkpoint(tune, "train_trial_C", 5, "C", 20)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=2)
    monkeypatch.undo()  # the checks below read U's trainer.pt
    err = capsys.readouterr().err
    assert _snapshot(victim) == before
    assert _committed(bank) == ["A", "C", "U"]
    assert f"keeping {victim.name} as a pinned legacy slot" in err
    assert f"{unknown.name} (unknown: " in err
    assert "global KEEP not realized this pass" in err


def test_a_digest_less_bank_keeps_banking_and_trims_once_two_entries_verify(tmp_path: Path) -> None:
    """The reviewer's (3a) probe through the daemon script, at KEEP=3: A, B, C carry no
    digests (banked before #1640). The pass that banks D refuses to trim A and still exits 0,
    so the daemon goes on; the pass that banks E has two verified entries (the floor) and
    trims A and B, though KEEP=3 other entries never verify."""
    root, script = _checkout(tmp_path)
    tune, bank = tmp_path / "tune", _bank(root)
    for trial, clock in (("A", 10), ("B", 11), ("C", 12)):
        _checkpoint(tune, f"train_trial_{trial}", 5, trial, clock)
    assert _run(script, tune, keep=3).returncode == 0
    for marker in ("A", "B", "C"):
        _strip_digests(_entry_of(bank, marker))
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    result = _run(script, tune, keep=3)
    assert result.returncode == 0, result.stderr
    assert "global KEEP not realized this pass" in result.stderr
    assert _committed(bank) == ["A", "B", "C", "D"]
    _checkpoint(tune, "train_trial_E", 5, "E", 30)
    result = _run(script, tune, keep=3)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert _committed(bank) == ["C", "D", "E"]


@pytest.mark.parametrize("drop", ["keep_lowered", "legacy_slot"])
def test_a_digest_less_bank_keeps_banking_when_its_capacity_drops(tmp_path: Path, drop: str) -> None:
    """#1652 round 2 M1 (the deploy state): a digest-less bank whose capacity drops before
    two copies verify. On 514b3c2 the second pass paused publication for good (exit 0,
    nothing banked again). Now each pass banks its new checkpoint, and once two copies
    verify the old entries are trimmed. The capacity drops by a lowered KEEP, or by a new
    legacy slot."""
    root, script = _checkout(tmp_path)
    tune, bank = tmp_path / "tune", _bank(root)
    for clock, marker in enumerate("ABCD", start=10):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    assert _run(script, tune, keep=4).returncode == 0
    for marker in "ABCD":
        _strip_digests(_entry_of(bank, marker))
    keep = 3
    if drop == "legacy_slot":
        keep = 4
        (bank / "checkpoint_000099").mkdir()
        (bank / "checkpoint_000099" / "trainer.pt").write_text("legacy")
    for n, clock in enumerate((100, 101)):
        _checkpoint(tune, f"train_trial_N{n}", 5, f"N{n}", clock)
        result = _run(script, tune, keep=keep)
        assert result.returncode == 0, result.stderr
        assert "most recently published copies" not in result.stderr
        assert f"N{n}" in _committed(bank)
    assert _committed(bank) == ["D", "N0", "N1"]


def test_a_digest_less_bank_of_24_at_keep_23_keeps_banking_through_the_daemon(tmp_path: Path) -> None:
    """The reviewer's M1 repro through the real `.sh`: 24 digest-less entries at KEEP=23.
    The first pass banks N0 and keeps every old entry (nothing verifies yet); the second
    banks N1 and, with two verified copies, trims down to KEEP."""
    root, script = _checkout(tmp_path)
    tune, bank = tmp_path / "tune", _bank(root)
    old = [f"O{i:02d}" for i in range(24)]
    for clock, marker in enumerate(old, start=10):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    assert _run(script, tune, keep=24).returncode == 0
    for marker in old:
        _strip_digests(_entry_of(bank, marker))
    _checkpoint(tune, "train_trial_N0", 5, "N0", 100)
    result = _run(script, tune, keep=23)
    assert result.returncode == 0, result.stderr
    assert _committed(bank) == sorted([*old, "N0"])
    _checkpoint(tune, "train_trial_N1", 5, "N1", 101)
    result = _run(script, tune, keep=23)
    assert result.returncode == 0, result.stderr
    assert "most recently published copies" not in result.stderr
    assert _committed(bank) == sorted([*old[3:], "N0", "N1"])


def _bank_with_two_failing_newest_copies(module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         damage: str, older: tuple[str, ...] = ("I1", "I2")) -> tuple[Path, Path]:
    """``older`` (intact; I1, I2 by default) and F1, F2 (the newest copies) banked, all kept; then
    F1 and F2 cannot be read (EIO on trainer.pt) or are bit-rotten, or (mixed) F1 is bit-rotten
    and F2 cannot be read. A new D waits in the tune dir."""
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    markers = [*((marker, clock) for clock, marker in enumerate(older, start=5)), ("F1", 20), ("F2", 21)]
    for marker, clock in markers:
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=len(markers))
    newest = {marker: _entry_of(bank, marker) for marker in ("F1", "F2")}
    unreadable = {"unreadable": {"F1", "F2"}, "mixed": {"F2"}, "damaged": set()}[damage]
    for marker in sorted(newest.keys() - unreadable):
        (newest[marker] / "trainer.pt").write_text("ZZ")
    if unreadable:
        failing = {newest[marker] for marker in unreadable}
        real_open = Path.open

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self.parent in failing and self.name == "trainer.pt":
                raise OSError(errno.EIO, "Input/output error", str(self))
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", failing_open)
    _checkpoint(tune, "train_trial_D", 5, "D", 30)
    return tune, bank


@pytest.mark.parametrize("damage", ["unreadable", "mixed"])
def test_a_pass_fails_loudly_while_the_most_recent_copies_cannot_be_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], damage: str,
) -> None:
    """KEEP=2, so the floor is 2: F1 and F2 (the ranked winners, and the most recently published
    copies) do not verify, so I1 and I2 (over budget, intact) each have one verified other and
    cannot be trimmed. Neither copy verifies and one cannot be read, so new copies would pile up
    unverified: D is not copied, nothing is deleted, and the pass raises (the daemon exits) instead
    of banking nothing on every pass with exit 0, which stopped banking for good, unseen, while the
    fault persisted. (Tripping only when BOTH are unreadable let copies that alternate unreadable /
    bit-rotten grow the bank without bound.) Once F2 (and F1) can be read again, the next pass
    banks D and trims to KEEP."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_stop_{damage}")
    tune, bank = _bank_with_two_failing_newest_copies(module, tmp_path, monkeypatch, damage)
    names = sorted(p.name for p in bank.iterdir())
    capsys.readouterr()
    with pytest.raises(ValueError, match="none of the 2 most recently published copies verifies") as failed:
        module.bank_once(tune, bank, every=5, keep=2)
    err = str(failed.value)
    monkeypatch.undo()  # the unreadable copies can be read again
    assert err.startswith("2 entries already over KEEP cannot be trimmed")
    assert f"{_entry_of(bank, 'F2').name} (its payload could not be read" in err
    f1, f1_why = ((_entry_of(bank, "F1"), "its payload could not be read") if damage == "unreadable"
                  else (_entry_of(bank, "ZZ"), "recorded payload missing or changed"))
    assert f"{f1.name} ({f1_why}" in err
    assert sorted(p.name for p in bank.iterdir()) == names  # nothing copied, nothing deleted
    assert _committed(bank) == (["F1", "F2", "I1", "I2"] if damage == "unreadable" else ["F2", "I1", "I2", "ZZ"])
    module.bank_once(tune, bank, every=5, keep=2)
    assert "WARNING" not in capsys.readouterr().err
    assert _committed(bank) == ["D", "F2"]


def test_damaged_newest_copies_never_stop_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same bank with F1 and F2 bit-rotten (PARTIAL), not unreadable. A PARTIAL entry is
    always trimmable once ranked out, so it cannot pile up, and failing the pass would let a
    one-off rot stop banking for good: the pass does not raise, and D is banked."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stop_damaged")
    tune, bank = _bank_with_two_failing_newest_copies(module, tmp_path, monkeypatch, "damaged")
    module.bank_once(tune, bank, every=5, keep=2)
    committed = _committed(bank)
    assert "D" in committed
    assert committed.count("Z" * 2) == 1  # F1 (ranked out by D) was trimmed; F2 is still a winner


@pytest.mark.parametrize("planted", ["symlink", "file"])
def test_an_entry_with_a_foreign_trim_intent_is_pinned_and_banking_continues(
    tmp_path: Path, planted: str,
) -> None:
    """#1652 round 4 LOW: a `.bank-trim.json` in a committed entry that this daemon did not
    write (from before the name was reserved) made the trim raise out of the whole pass,
    stopping the daemon. The entry is now pinned (a legacy slot counting against KEEP),
    never trimmed or written through, and the pass banks the new C."""
    probe = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_foreign_intent_{planted}")
    root, script = _checkout(tmp_path)
    tune, bank = tmp_path / "tune", _bank(root)
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_B", 5, "B", 15)
    assert _run(script, tune, keep=2).returncode == 0
    foreign = _entry_of(bank, "A")
    outside = tmp_path / "outside.txt"
    outside.write_text("not the bank's")
    if planted == "symlink":
        (foreign / ".bank-trim.json").symlink_to(outside)
    else:
        (foreign / ".bank-trim.json").write_text("{}")
    before = _snapshot(foreign)
    _checkpoint(tune, "train_trial_C", 5, "C", 20)
    for _ in range(2):  # and again: the pin is stable
        result = _run(script, tune, keep=2)
        assert result.returncode == 0, result.stderr
        assert f"keeping {foreign.name} as a pinned legacy slot" in result.stderr
        assert "did not write, so it is never trimmed" in result.stderr
        assert _committed(bank) == ["A", "C"]
        assert _snapshot(foreign) == before
        assert outside.read_text() == "not the bank's"
        assert (foreign / ".bank-trim.json").is_symlink() == (planted == "symlink")
        assert probe._managed(foreign) is not None  # still a valid, intact entry


def test_the_last_line_verifies_newest_first_and_stops_at_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 5 cost: a trimming pass hashed the victim and every other entry in name order.
    Now it verifies the newest entries first and stops at the floor (2): one trim at KEEP=5
    hashes exactly the new entry and the newest old one, never the victim. Clocks follow
    name order, so a name-order walk would hash the two OLDEST others instead."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_newest_first")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    sources = [_checkpoint(tune, f"train_trial_{marker}", 5, marker) for marker in "PQRST"]
    by_name = sorted(sources, key=lambda source: module._identity(source.resolve()))
    for clock, source in enumerate(by_name, start=10):
        os.utime(source, ns=(clock, clock))
    module.bank_once(tune, bank, every=5, keep=5)
    _checkpoint(tune, "train_trial_N", 5, "N", 100)
    verified: list[str] = []
    real = module._recorded_state

    def counting(path: Path, expected: Any) -> Any:
        verified.append((path / "trainer.pt").read_text())
        return real(path, expected)

    monkeypatch.setattr(module, "_recorded_state", counting)
    module.bank_once(tune, bank, every=5, keep=5)
    oldest, newest_old = by_name[0].joinpath("trainer.pt").read_text(), by_name[-1].joinpath("trainer.pt").read_text()
    assert sorted(verified) == sorted(["N", newest_old])
    assert oldest not in _committed(bank)
    assert len(_committed(bank)) == 5


def test_a_damaged_ranked_out_entry_is_trimmed_even_below_the_floor(tmp_path: Path) -> None:
    """KEEP=2: A (ranked out) is bit-rotten, U (kept) has no digests and C is new. Only one
    other entry verifies, below the floor, but A is provably not an intact copy, so trimming
    it cannot lower the intact count: it is trimmed, with no WARNING."""
    root, script = _checkout(tmp_path)
    tune, bank = tmp_path / "tune", _bank(root)
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_U", 5, "U", 15)
    assert _run(script, tune, keep=2).returncode == 0
    (_entry_of(bank, "A") / "trainer.pt").write_text("Z")  # same size, other bytes
    _strip_digests(_entry_of(bank, "U"))
    _checkpoint(tune, "train_trial_C", 5, "C", 20)
    result = _run(script, tune, keep=2)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert _committed(bank) == ["C", "U"]


# ---- #1652 round 2 m3: an interrupted trim of a digest-less entry leaves no husk ----


def test_a_trim_deletes_trainer_pt_first_under_a_version_2_intent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_trainer_first")
    path = _committed_entry(module, tmp_path)
    deleted: list[str] = []
    real_delete = module._delete

    def recording(child: Path) -> None:
        if not deleted:
            assert json.loads((path / ".bank-trim.json").read_text())["trim_intent"] == 2
        deleted.append(child.name)
        real_delete(child)

    monkeypatch.setattr(module, "_delete", recording)
    module._trim_entry(path, 1)
    assert deleted[0] == "trainer.pt"
    assert sorted(deleted) == sorted(_THREE_FILES)
    assert not path.exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize(("point", "restored"), [("trim_after_rename", True), ("mid_trim", False)])
def test_a_killed_trim_of_a_digest_less_entry_is_restored_or_finished_not_pinned(
    tmp_path: Path, point: str, restored: bool,
) -> None:
    """Round 2 m3 with real SIGKILLs: A carries no digests (banked before #1640); a KEEP=1
    pass trims A for B and is killed; A's source is pruned; the next pass runs at KEEP=3.
    Killed before any deletion, trainer.pt is still there, so A is restored. Killed after
    the first deletion (trainer.pt, by the version-2 order), A is PARTIAL and is finished.
    On 514b3c2 both were pinned husks for good."""
    script, tune, bank, _source_b = _two_sources_a_banked(tmp_path)
    _strip_digests(_entry_of(bank, "A"))
    source_a = tune / "train_trial_A/checkpoint_000005"
    _kill_a_parked_pass(tmp_path, script, tune, point, "SIGKILL", 1,
                        before_signal=lambda: shutil.rmtree(source_a))
    (mid,) = [p for p in bank.glob("bank_*") if (p / ".bank-trim.json").exists()]
    result = _run(script, tune, keep=3)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert list(bank.glob("*/.bank-trim.json")) == []
    if restored:
        assert f"restoring {mid.name}: its trim was interrupted and its trainer.pt" in result.stdout
        assert _committed(bank) == ["A", "B"]
        assert (mid / "pid_state.json").read_text() == '{"pid": "A"}'
    else:
        assert f"finishing an interrupted trim of {mid.name}" in result.stdout
        assert _committed(bank) == ["B"]
        assert not mid.exists()


def test_a_version_1_intent_on_a_digest_less_entry_is_still_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Only a version-2 trim deletes trainer.pt first. Under a version-1 intent trainer.pt
    being there proves nothing (the payload went in name order), so the entry stays pinned."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_v1_digestless")
    path = _killed_trim_after_rename(module, tmp_path, digests=False, version=1)
    (path / "a_meta.json").unlink()  # deleted first by a name-order trim
    before = _snapshot(path)
    module._resolve_interrupted_trims(path.parent, 3)
    captured = capsys.readouterr()
    assert f"keeping {path.name} as a pinned legacy slot" in captured.err
    assert "restoring" not in captured.out
    assert _snapshot(path) == before


@pytest.mark.parametrize("verified_copy", [True, False], ids=["beside_a_verified_copy", "the_only_copy"])
def test_one_unreadable_newest_copy_does_not_stop_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verified_copy: bool,
) -> None:
    """KEEP=2 over O1, O2 (digest-less), F1 (a verified copy; or none) and F2 (the newest
    copy, one EIO): O1 and O2 cannot be trimmed, but one failing copy is no evidence that
    new copies fail (and if that copy never reads again, failing on it would stop banking
    for good). The pass does not raise, and D is banked; with D and F1 verified the old entries go, and with D alone
    verified they stay until a second new copy verifies."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_one_unreadable_{verified_copy}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    markers = (("O1", 5), ("O2", 6), ("F1", 20), ("F2", 21)) if verified_copy else (("O1", 5), ("O2", 6), ("F2", 21))
    for marker, clock in markers:
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=len(markers))
    for marker in ("O1", "O2"):
        _strip_digests(_entry_of(bank, marker))
    unreadable = _entry_of(bank, "F2")
    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.parent == unreadable and self.name == "trainer.pt":
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    _checkpoint(tune, "train_trial_D", 5, "D", 30)
    module.bank_once(tune, bank, every=5, keep=2)
    monkeypatch.undo()
    committed = _committed(bank)
    assert "D" in committed
    assert ("O1" in committed) is not verified_copy
    assert ("O2" in committed) is not verified_copy


# ---- #1652 review round 2 follow-ups (m1, m4 and two NITs) ----


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize("step", ["trim", "finish"])
@pytest.mark.parametrize("next_keep", [1, 3])
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_a_trim_or_finish_killed_before_its_rmdir_leaves_no_husk(
    tmp_path: Path, step: str, next_keep: int, source: str,
) -> None:
    """m1 with real SIGKILLs. A KEEP=1 pass trims A for B. ``trim``: the trim is killed between
    unlinking A's intent and rmdir'ing A. ``finish``: the trim is killed after its first deletion,
    then the next pass's finish of it is killed at that same last step. Both leave an empty dir
    with A's name, which used to stay pinned for good: at KEEP=1 every later pass failed (a legacy
    slot consumes KEEP), and with A's source still there every pass failed ("untrusted existing
    bank entry blocks"). The next pass now removes it, so A's slot and name are free again."""
    script, tune, bank, _source_b = _two_sources_a_banked(tmp_path)
    source_a = tune / "train_trial_A/checkpoint_000005"
    prune = (lambda: shutil.rmtree(source_a)) if source == "pruned" else None
    if step == "finish":
        _kill_a_parked_pass(tmp_path, script, tune, "mid_trim", "SIGKILL", 1, before_signal=prune)
        (tmp_path / "parked").unlink()
        prune = None
        assert [p for p in bank.glob("bank_*") if (p / ".bank-trim.json").exists()]
    _kill_a_parked_pass(tmp_path, script, tune, "before_entry_rmdir", "SIGKILL", 1, before_signal=prune)
    (husk,) = [p for p in bank.glob("bank_*") if not any(p.iterdir())]
    result = _run(script, tune, keep=next_keep)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert f"removing {husk.name}: it is empty" in result.stdout
    assert _committed(bank) == (["A", "B"] if next_keep == 3 and source == "kept" else ["B"])
    _every_committed_entry_matches_its_digests(bank)  # every bank_* dir is a valid entry again


_AN_ENTRY_NAME = "bank_" + "a" * 64 + "__checkpoint_000005"


@pytest.mark.parametrize("what", ["empty_entry_name", "empty_other_bank_name", "a_stray_file",
                                  "a_reserved_temp", "a_link_to_an_empty_dir"])
def test_only_an_empty_dir_with_an_entry_name_is_removed_without_a_trim_intent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], what: str,
) -> None:
    """m1's boundary: only what a trim's last step leaves (a dir with an entry's exact name
    and nothing at all in it) is removed. A bank_* name made by hand, a dir holding anything,
    and a link are left alone (classification pins them)."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_empty_{what}")
    bank, outside = tmp_path / "bank", tmp_path / "outside"
    bank.mkdir()
    outside.mkdir()
    path = bank / ("bank_by_hand" if what == "empty_other_bank_name" else _AN_ENTRY_NAME)
    if what == "a_link_to_an_empty_dir":
        path.symlink_to(outside, target_is_directory=True)
    else:
        path.mkdir()
    if what == "a_stray_file":
        (path / "notes.txt").write_text("kept")
    elif what == "a_reserved_temp":
        (path / ".bank-trim.json.tmp-7").write_text("")
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert module._resolve_interrupted_trims(bank, 3) == {}
    captured = capsys.readouterr()
    assert captured.err == ""  # not even a refusal: a link is never taken for a dir (lstat)
    if what == "empty_entry_name":
        assert f"removing {path.name}: it is empty" in captured.out
        assert list(bank.iterdir()) == []
    else:
        assert "removing" not in captured.out
        assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before
        assert outside.is_dir()


_EIO_SITES = ("provenance_read", "provenance_stat", "weights_stat", "entry_stat", "intent_stat")


def _eio_target(entry: Path, site: str) -> Path:
    return {"provenance_read": entry / ".bank-provenance.json", "provenance_stat": entry / ".bank-provenance.json",
            "weights_stat": entry / "trainer.pt", "entry_stat": entry, "intent_stat": entry / ".bank-trim.json",
            "intent_read": entry / ".bank-trim.json", "pending_read": entry / ".bank-provenance.pending.json",
            "pending_stat": entry / ".bank-provenance.pending.json", "payload_read": entry / "extra.bin"}[site]


def _inject_eio(monkeypatch: pytest.MonkeyPatch, target: Path, site: str) -> None:
    """Every read (``*_read``) or every stat (``*_stat``) of ``target`` raises EIO until undone."""
    eio = OSError(errno.EIO, "Input/output error", str(target))
    if site.endswith("_read"):
        real_open = Path.open

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == target:
                raise eio
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", failing_open)
        return
    # Path.lstat, Path.is_symlink and Path.is_dir end in Path.stat (which on 3.10 calls an
    # os.stat bound at import), and the os.path checks in os.stat or os.lstat.
    for owner, name in ((os, "stat"), (os, "lstat"), (Path, "stat")):
        def failing(path: Any, *args: Any, _real: Any = getattr(owner, name), **kwargs: Any) -> Any:
            if isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(target):
                raise eio
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, failing)


@pytest.mark.parametrize("site", _EIO_SITES)
@pytest.mark.parametrize("source", ["kept", "pruned"])
def test_an_entry_that_cannot_be_read_holds_a_slot_of_unknown_rank_and_banking_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], site: str, source: str,
) -> None:
    """m4 and its follow-up review (M1, m1). A, B, C banked at KEEP=3 and D new; one I/O error
    while reading A. Reading A's provenance: A used to read as an invalid entry and count as a
    legacy slot, so capacity dropped to 2 and the ranking trimmed B, which the policy keeps; with
    A's source still there, the pass raised "untrusted existing bank entry blocks". An lstat of
    A's provenance, its trainer.pt, its trim intent or the dir: the pass raised. Pausing the
    whole pass instead stopped banking for good while the error persisted. Now A is a slot of
    unknown rank: kept, never trimmed, and D is published only into the slots left (2 of 3), and
    trimming counts A as nothing: B, C and D are ranked in, so nothing is trimmed. Once A reads
    again, the next pass trims it, as the policy says."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_eio_class_{site}_{source}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    sources = [_checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
               for marker, clock in (("A", 10), ("B", 11), ("C", 12))]
    module.bank_once(tune, bank, every=5, keep=3)
    if source == "pruned":
        for checkpoint in sources:
            shutil.rmtree(checkpoint)
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    victim = _entry_of(bank, "A")
    before = _snapshot(bank)
    _inject_eio(monkeypatch, _eio_target(victim, site), site)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert f"WARNING: keeping {victim.name}, which could not be read: " in captured.err
    assert "Input/output error" in captured.err
    assert "this pass publishes into at most 2 of 3 slots" in captured.err
    assert "trimming" not in captured.out
    assert _committed(bank) == ["A", "B", "C", "D"]  # D banked; A and B not trimmed
    assert {name: data for name, data in _snapshot(bank).items() if name in before} == before
    module.bank_once(tune, bank, every=5, keep=3)
    assert "WARNING" not in capsys.readouterr().err
    assert _committed(bank) == ["B", "C", "D"]


@pytest.mark.parametrize("site", ["provenance_read", "weights_stat", "intent_stat"])
def test_banking_goes_on_over_many_passes_while_an_entry_stays_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], site: str,
) -> None:
    """Follow-up review M1: one persistent read error (a bad sector under one old entry, a changed
    permission) used to stop all banking for good while every pass exited 0, so Ray pruned every
    checkpoint not banked meanwhile. KEEP=4, E0-E3 banked and their sources pruned, E1 unreadable
    for good, one new checkpoint per pass: every pass banks it and trims the oldest readable entry
    ranked out, E1 is kept, and the bank holds KEEP + 1. Once E1 reads again it is trimmed."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_persistent_eio_{site}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("E0", 10), ("E1", 11), ("E2", 12), ("E3", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=4)
    shutil.rmtree(tune)
    marker_of = {_entry_of(bank, marker).name: marker for marker in ("E0", "E1", "E2", "E3")}
    stuck = _entry_of(bank, "E1")

    def banked() -> list[str]:  # E1 is never read while it fails
        return sorted(marker_of.get(p.name) or (p / "trainer.pt").read_text() for p in bank.glob("bank_*"))

    _inject_eio(monkeypatch, _eio_target(stuck, site), site)
    expected = [["E0", "E1", "E2", "E3", "N0"], ["E1", "E2", "E3", "N0", "N1"], ["E1", "E3", "N0", "N1", "N2"],
                ["E1", "N0", "N1", "N2", "N3"], ["E1", "N1", "N2", "N3", "N4"]]
    for step, want in enumerate(expected):
        _checkpoint(tune, f"train_trial_N{step}", 5, f"N{step}", 20 + step)
        capsys.readouterr()
        module.bank_once(tune, bank, every=5, keep=4)
        captured = capsys.readouterr()
        assert f"from {tune / f'train_trial_N{step}' / 'checkpoint_000005'}" in captured.out
        assert f"WARNING: keeping {stuck.name}, which could not be read" in captured.err
        assert banked() == want, step
    monkeypatch.undo()
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=4)
    assert "WARNING" not in capsys.readouterr().err
    assert _committed(bank) == ["N1", "N2", "N3", "N4"]


def test_a_new_copy_is_published_only_if_it_ranks_in_whatever_the_unreadable_entry_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """KEEP=3 over A, B, C (C newest, unreadable) and D new, older than all of them. Among the
    readable entries D ranks third, but C may be a valid newer entry, under which D ranks out: it
    is not copied (published only into the 2 slots C leaves). Once C reads, D still ranks out."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_eio_publish_capacity")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 10), ("B", 11), ("C", 12)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    _checkpoint(tune, "train_trial_D", 5, "D", 5)
    victim = _entry_of(bank, "C")
    _inject_eio(monkeypatch, victim / "trainer.pt", "weights_stat")
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    out = capsys.readouterr().out
    assert "banked" not in out
    assert "trimming" not in out
    assert _committed(bank) == ["A", "B", "C"]
    module.bank_once(tune, bank, every=5, keep=3)
    assert _committed(bank) == ["A", "B", "C"]


def test_a_pass_with_no_slot_left_to_publish_into_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KEEP=1 and the one entry cannot be read: no new copy can be published without risking an
    entry the policy keeps, so the pass raises (the daemon exits) instead of silently banking
    nothing on every pass. Nothing is copied or deleted."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_eio_no_slot")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    module.bank_once(tune, bank, every=5, keep=1)
    _checkpoint(tune, "train_trial_B", 5, "B", 20)
    victim = _entry_of(bank, "A")
    before = _snapshot(bank)
    _inject_eio(monkeypatch, victim / ".bank-provenance.json", "provenance_read")
    with pytest.raises(ValueError, match="1 bank dir that could not be read or removed and 0 legacy entries "
                                         "leave no slot to publish into under KEEP=1"):
        module.bank_once(tune, bank, every=5, keep=1)
    monkeypatch.undo()
    assert _snapshot(bank) == before


@pytest.mark.parametrize("site", ["intent_stat", "intent_read", "pending_read", "payload_read"])
def test_an_interrupted_trim_that_cannot_be_read_is_not_counted_as_a_legacy_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], site: str,
) -> None:
    """Follow-up review m1. X, A, B, C banked (X oldest) and their sources pruned; a KEEP=3 trim of
    X was killed after deleting trainer.pt (intent, pending marker, the rest of its payload).
    Then an I/O error on X's intent. Its lstat used to fail the pass before classification; its
    read was taken as "no intent", so X (no trainer.pt) classified as an invalid entry, a legacy
    slot that lowered capacity to 2, and the ranking trimmed A, which the policy keeps (skipping
    X on the error does the same). An I/O error on its pending marker or while hashing its
    payload pinned X, and then classification counted it as that same legacy slot. X is now
    reported as unreadable: nothing is trimmed, and once X reads, the next pass finishes its
    trim and keeps A, B and C."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_intent_eio_{site}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("X", 10), ("A", 11), ("B", 12), ("C", 13)):
        (_checkpoint(tune, f"train_trial_{marker}", 5, marker, clock) / "extra.bin").write_text(f"extra of {marker}")
    module.bank_once(tune, bank, every=5, keep=4)
    shutil.rmtree(tune)
    tune.mkdir()
    x = _entry_of(bank, "X")
    (x / ".bank-trim.json").write_text(json.dumps({"trim_intent": 2, "entry": x.name, "keep": 3}) + "\n")
    os.replace(x / ".bank-provenance.json", x / ".bank-provenance.pending.json")
    (x / "trainer.pt").unlink()
    before = _snapshot(bank)
    _inject_eio(monkeypatch, _eio_target(x, site), site)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert f"WARNING: keeping {x.name}, which could not be read" in captured.err
    assert "trimming" not in captured.out
    assert "finishing" not in captured.out
    assert _snapshot(bank) == before  # X untouched, A not trimmed
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"finishing an interrupted trim of {x.name}" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["A", "B", "C"]
    assert not x.exists()


def test_a_husk_whose_emptiness_cannot_be_determined_is_not_counted_as_a_legacy_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A, B, C banked at KEEP=3 (sources pruned) beside H, an empty dir with an entry's name (a trim
    killed before its rmdir), whose listing fails. Read as "not empty", H classified as an invalid
    entry, a legacy slot that lowered capacity to 2, and the ranking trimmed A. Now H is reported
    as unreadable and nothing is trimmed; once it lists, the next pass removes it."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_husk_unlistable")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    husk = bank / _AN_ENTRY_NAME
    husk.mkdir()
    real_scandir = os.scandir

    def failing_scandir(directory: Any = ".") -> Any:
        if os.fspath(directory) == str(husk):
            raise OSError(errno.EIO, "Input/output error", str(husk))
        return real_scandir(directory)

    monkeypatch.setattr(os, "scandir", failing_scandir)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert f"WARNING: keeping {husk.name}, which could not be read" in captured.err
    assert "trimming" not in captured.out
    assert _committed(bank) == ["A", "B", "C"]
    assert husk.is_dir()
    module.bank_once(tune, bank, every=5, keep=3)
    assert f"removing {husk.name}: it is empty" in capsys.readouterr().out
    assert not husk.exists()
    assert _committed(bank) == ["A", "B", "C"]


def test_the_empty_kind_never_removes_a_dir_that_holds_anything(tmp_path: Path) -> None:
    """Follow-up review NIT: the removal of an empty husk relies on rmdir refusing a dir that is
    not empty, beside the resolver's own emptiness check. Called directly on a dir that holds a
    file (and memoised PARTIAL, so the last line allows it), it raises and the file stays."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_empty_kind_refuses")
    bank = tmp_path / "bank"
    path = bank / _AN_ENTRY_NAME
    path.mkdir(parents=True)
    (path / "trainer.pt").write_text("payload")
    with pytest.raises(OSError, match=_AN_ENTRY_NAME) as refused:
        module.delete_under_invariant(bank, path, "empty", need=1, memo={path: (module.PARTIAL, "a test")},
                                      why="a test")
    assert refused.value.errno in (errno.ENOTEMPTY, errno.EEXIST)
    assert (path / "trainer.pt").read_text() == "payload"


def test_the_stuck_check_uses_the_floor_not_keep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 2 NIT: the stuck check's ``need`` was pinned only from below (need=1 was caught,
    need=capacity was not). KEEP=4 over I1, I2, I3 (intact) and F1, F2 (the newest copies,
    unreadable): I1 is over budget, and I3 and I2 verify, which is the floor (2), so I1 can be
    trimmed and nothing is stuck. Evaluated at need=capacity (4), I1 would be stuck, and with
    both newest copies unreadable the pass would fail. It does not raise; D is banked and the
    two oldest are trimmed."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stuck_at_the_floor")
    tune, bank = _bank_with_two_failing_newest_copies(module, tmp_path, monkeypatch, "unreadable",
                                                      older=("I1", "I2", "I3"))
    module.bank_once(tune, bank, every=5, keep=4)
    monkeypatch.undo()  # the checks below read F1's and F2's trainer.pt
    assert _committed(bank) == ["D", "F1", "F2", "I3"]


@pytest.mark.parametrize("name", [".bank-verdict.json", ".bank-verdict.json.tmp-7", ".bank-trim.json.tmp-424242"])
def test_restoring_a_digest_less_entry_keeps_its_files_with_metadata_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str,
) -> None:
    """Round 2 NIT: _restore dropped metadata-named files with no reserved-name check. A
    digest-bearing entry is restored only when its record holds no reserved name, so such a
    file is provably not payload (and is dropped: test_an_extra_file_in_an_intact_killed_trim_
    is_evidence_of_nothing). An entry banked before #1640 has no record, so a payload file of its
    own with such a name cannot be told apart: it is kept. (Ray never writes these names.)"""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_restore_keeps_{abs(hash(name))}")
    path = _killed_trim_after_rename(module, tmp_path, digests=False, version=2)
    (path / name).write_text("payload of a copy banked before #1640")
    module._resolve_interrupted_trims(path.parent, 3)
    assert f"restoring {path.name}" in capsys.readouterr().out
    assert module._managed(path) is not None
    assert (path / name).read_text() == "payload of a copy banked before #1640"


def test_restore_keeps_metadata_names_that_the_record_holds(tmp_path: Path) -> None:
    """The check is in _restore itself, not only in its callers: a record that holds a reserved
    name does not prove a file with that name is metadata, so nothing is dropped."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_restore_record_reserved")
    path = _killed_trim_after_rename(module, tmp_path, version=2)
    (path / ".bank-verdict.json").write_text("recorded payload")
    expected = {**module._payload(path), ".bank-verdict.json": ["f", 16, "0" * 64]}
    module._restore(path, {}, "a test", expected)
    assert (path / ".bank-verdict.json").read_text() == "recorded payload"
    assert module._managed(path) is not None


# ---- Codex on merged #1652 (d63d7c9e5): 4772937151 and 4772937165 ----


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc-based exit wait")
@pytest.mark.parametrize("sidecar", [".bank-verdict.json", ".bank-verdict.json.tmp-7", ".bank-trim.json.tmp-7"])
def test_a_restored_digest_less_entry_keeps_a_sidecar_with_a_name_now_reserved(tmp_path: Path, sidecar: str) -> None:
    """Codex 4772937151, its scenario with a real SIGKILL. A is an entry banked before #1640 (no
    digests) and before these names were reserved, so ``sidecar`` is genuine payload of its own.
    A KEEP=1 pass trims A for B and is killed after the version-2 intent and the marker rename,
    before deleting trainer.pt; A's source is pruned, and the next pass runs at KEEP=3. Recovery
    restores A (trainer.pt is still there) and keeps both A and B. Main's _restore then dropped
    every file with a metadata name unconditionally, so A came back without its sidecar."""
    script, tune, bank, _source_b = _two_sources_a_banked(tmp_path)
    entry_a = _entry_of(bank, "A")
    _strip_digests(entry_a)
    (entry_a / sidecar).write_text("A's own sidecar, banked before the name was reserved")
    source_a = tune / "train_trial_A/checkpoint_000005"
    _kill_a_parked_pass(tmp_path, script, tune, "trim_after_rename", "SIGKILL", 1,
                        before_signal=lambda: shutil.rmtree(source_a))
    assert (entry_a / ".bank-trim.json").exists()
    assert (entry_a / "trainer.pt").read_text() == "A"
    result = _run(script, tune, keep=3)
    assert result.returncode == 0, result.stderr
    assert "WARNING" not in result.stderr
    assert f"restoring {entry_a.name}: its trim was interrupted and its trainer.pt" in result.stdout
    assert _committed(bank) == ["A", "B"]
    assert (entry_a / sidecar).read_text() == "A's own sidecar, banked before the name was reserved"
    assert (entry_a / "pid_state.json").read_text() == '{"pid": "A"}'


def test_a_copy_whose_source_clock_is_ahead_cannot_defeat_the_growth_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex 4772937165, its scenario. KEEP=2 over H (readable, its source clock ahead of every
    later checkpoint) and L0; every copy but H cannot be read, for good; one new checkpoint per
    pass. The guard looked at the two newest copies by SOURCE clock, which always included H
    (INTACT), so publication never paused, while the floor (two verified others) refused every
    trim: the bank grew by one entry per pass (2 to 7 in five passes) until the disk filled. It
    now looks at the two most recently PUBLISHED copies: once both are unreadable (the third
    pass), the pass copies and trims nothing and raises, so the bank stops at KEEP + 2, and H is
    kept throughout. Once the copies read again, the bank is trimmed back to KEEP."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_growth_by_publication")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_H", 5, "H", 1000)
    _checkpoint(tune, "train_trial_L0", 5, "L0", 10)
    module.bank_once(tune, bank, every=5, keep=2)
    readable = _entry_of(bank, "H")
    real_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "trainer.pt" and self.parent.parent == bank and self.parent != readable:
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    sizes = []
    for step in range(1, 6):
        _checkpoint(tune, f"train_trial_N{step}", 5, f"N{step}", 20 + step)
        capsys.readouterr()
        if step < 3:
            module.bank_once(tune, bank, every=5, keep=2)
            assert f"train_trial_N{step}" in capsys.readouterr().out
        else:
            with pytest.raises(ValueError, match="none of the 2 most recently published copies verifies"):
                module.bank_once(tune, bank, every=5, keep=2)
            assert "banked" not in capsys.readouterr().out
        sizes.append(len(list(bank.glob("bank_*"))))
        assert readable.is_dir()
    monkeypatch.undo()
    assert sizes == [3, 4, 4, 4, 4]
    assert _committed(bank) == ["H", "L0", "N1", "N2"]
    module.bank_once(tune, bank, every=5, keep=2)
    assert _committed(bank) == ["H", "N5"]


def test_every_copy_records_the_pass_that_published_it(tmp_path: Path) -> None:
    """bank_pass: one number per publishing pass, higher than every managed entry, and kept by
    the copy for good (a restore renames the marker back unchanged)."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_bank_pass")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    _checkpoint(tune, "train_trial_A", 5, "A", 10)
    _checkpoint(tune, "train_trial_B", 5, "B", 11)
    module.bank_once(tune, bank, every=5, keep=4)
    _checkpoint(tune, "train_trial_C", 5, "C", 5)
    module.bank_once(tune, bank, every=5, keep=4)
    passes = {marker: module._bank_pass(_entry_of(bank, marker)) for marker in "ABC"}
    assert passes == {"A": 1, "B": 1, "C": 2}
    assert module._bank_pass(tmp_path / "nowhere") == 0


# ---- #1652 follow-up review r2 (m1, n1, n2) ----


def _inject_eio_once(monkeypatch: pytest.MonkeyPatch, target: Path) -> list[str]:
    """Only the FIRST stat or lstat of ``target`` raises EIO, as a fault that clears between two
    adjacent reads (``_inject_eio`` never clears). Returns the faults fired (one at most)."""
    fired: list[str] = []
    eio = OSError(errno.EIO, "Input/output error", str(target))
    for owner, name in ((os, "stat"), (os, "lstat"), (Path, "stat")):
        def failing(path: Any, *args: Any, _real: Any = getattr(owner, name), _name: str = name,
                    **kwargs: Any) -> Any:
            if not fired and isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(target):
                fired.append(_name)
                raise eio
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, failing)
    return fired


def test_a_one_off_read_error_on_trainer_pt_never_trims_a_kept_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review r2 m1. X (no digests, banked before #1640), A, B and C banked, X oldest,
    their sources pruned; a KEEP=3 version-2 trim of X was killed after renaming its marker,
    before deleting anything. Then the first lstat of X's trainer.pt fails, once. Read as "not a
    regular file", X was not restored; the strict re-read that followed found trainer.pt and no
    digests, so X was pinned, counted as a legacy slot that lowered capacity to 2, and the
    ranking trimmed A, which the policy keeps. X is now reported as unreadable and nothing is
    trimmed; the next pass restores X, ranks it out and trims it, keeping A, B and C."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_weights_eio_once")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("X", 10), ("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=4)
    shutil.rmtree(tune)
    tune.mkdir()
    x = _entry_of(bank, "X")
    _strip_digests(x)
    (x / ".bank-trim.json").write_text(json.dumps({"trim_intent": 2, "entry": x.name, "keep": 3}) + "\n")
    os.replace(x / ".bank-provenance.json", x / ".bank-provenance.pending.json")
    before = _snapshot(bank)
    fired = _inject_eio_once(monkeypatch, x / "trainer.pt")
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert len(fired) == 1
    captured = capsys.readouterr()
    assert f"WARNING: keeping {x.name}, which could not be read" in captured.err
    assert "trimming" not in captured.out
    assert _snapshot(bank) == before  # X untouched, A not trimmed
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"restoring {x.name}: its trim was interrupted and its trainer.pt" in captured.out
    assert f"trimming managed {x.name}" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["A", "B", "C"]
    assert not x.exists()


@pytest.mark.parametrize(("shape", "site"), [("empty", "provenance_stat"), ("empty", "pending_stat"),
                                             ("empty", "weights_stat"), ("emptied_trim", "weights_stat")])
def test_a_dir_with_no_payload_is_removed_on_its_listing_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], shape: str, site: str,
) -> None:
    """Follow-up review r2 n1. A and B banked at KEEP=3 (sources pruned) beside a dir that holds
    no payload: an empty dir with an entry's name, or an entry banked before #1640 whose
    version-2 trim deleted its whole payload (its intent and pending marker left). The listing,
    made without error, is the evidence (no trainer.pt, which every complete copy has), so the
    dir is removed and nothing else in it is read. Its markers and trainer.pt used to be read
    again outside the resolver's error handling: an I/O error there failed the pass, or left the
    dir undeterminable, refused by the last line (2 other verified entries, fewer than KEEP) and
    kept as unreadable."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_no_payload_{shape}_{site}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("X", 10), ("A", 11), ("B", 12)) if shape == "emptied_trim" else (("A", 11), ("B", 12)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    if shape == "empty":
        husk = bank / _AN_ENTRY_NAME
        husk.mkdir()
    else:
        husk = _entry_of(bank, "X")
        _strip_digests(husk)
        (husk / ".bank-trim.json").write_text(json.dumps({"trim_intent": 2, "entry": husk.name, "keep": 2}) + "\n")
        os.replace(husk / ".bank-provenance.json", husk / ".bank-provenance.pending.json")
        (husk / "trainer.pt").unlink()
    _inject_eio(monkeypatch, _eio_target(husk, site), site)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert "WARNING" not in captured.err
    done = "removing" if shape == "empty" else "finishing an interrupted trim of"
    assert f"{done} {husk.name}" in captured.out
    assert not husk.exists()
    assert _committed(bank) == ["A", "B"]


@pytest.mark.parametrize("entry_is", ["unreadable", "pinned"])
def test_a_source_that_lost_trainer_pt_beside_its_unreadable_entry_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_is: str,
) -> None:
    """Follow-up review r2 n2. A and B banked; then A's entry cannot be read, and A's source
    checkpoint dir loses trainer.pt. The source was taken for a new one still being written
    (TransientSourceError, exit 75), so the daemon retried it every poll without a word, for as
    long as both lasted. A dir with an entry's exact name was published for that source, so the
    source is now an already-banked one that lost trainer.pt: the pass fails (exit 1), as it
    does when the entry reads, and nothing is copied or deleted. A pinned entry (one holding a
    trim intent this daemon did not write) counts as banked the same way."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_source_lost_weights_{entry_is}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    source = _checkpoint(tune, "train_trial_A", 5, "A", 11)
    _checkpoint(tune, "train_trial_B", 5, "B", 12)
    module.bank_once(tune, bank, every=5, keep=3)
    entry = _entry_of(bank, "A")
    (source / "trainer.pt").unlink()
    if entry_is == "pinned":
        (entry / ".bank-trim.json").write_text("{}")
    before = _snapshot(bank)
    if entry_is == "unreadable":
        _inject_eio(monkeypatch, _eio_target(entry, "provenance_read"), "provenance_read")
    with pytest.raises(ValueError, match=r"already-banked source lost trainer\.pt"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert _snapshot(bank) == before


# ---- #1652 follow-up review r3 (m1) ----


def test_a_husk_whose_removal_fails_once_never_trims_a_kept_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review r3 m1. A, B and C banked at KEEP=3, sources pruned, beside an empty husk
    (a trim killed before its rmdir), and a new checkpoint D. The husk's rmdir fails, once. Pinned,
    the husk was a legacy slot that lowered capacity to 2, so the pass kept only C and D and
    trimmed B, which the policy keeps. It is now a slot of unknown rank: D is published, only A
    is trimmed (as without the fault), and the next pass removes the husk."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_husk_rmdir_once")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    husk = bank / _AN_ENTRY_NAME
    husk.mkdir()
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    fired: list[str] = []
    eio = OSError(errno.EIO, "Input/output error", str(husk))
    # Path.rmdir ends in os.rmdir, except on 3.10, where it calls an os.rmdir bound at import.
    for owner in (os, Path):
        def failing(path: Any, *args: Any, _real: Any = owner.rmdir, **kwargs: Any) -> Any:
            if not fired and os.fspath(path) == str(husk):
                fired.append("rmdir")
                raise eio
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(owner, "rmdir", failing)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == ["rmdir"]
    assert _committed(bank) == ["B", "C", "D"]  # B is kept
    assert husk.is_dir()
    captured = capsys.readouterr()
    assert f"WARNING: keeping {husk.name}, which could not be removed: it is empty" in captured.err
    assert "pinned legacy slot" not in captured.err
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"removing {husk.name}: it is empty" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["B", "C", "D"]
    assert not husk.exists()


# ---- #1652 follow-up review r4 (n1) ----


@pytest.mark.parametrize("fault", ["rmdir", "listing"])
@pytest.mark.parametrize("x_source", ["complete", "without_trainer_pt"])
def test_a_husk_whose_removal_fails_does_not_count_its_source_as_banked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], x_source: str,
    fault: str,
) -> None:
    """Follow-up review r4 n1. A, B and C banked at KEEP=3, sources pruned; X, an older source still
    in the tune dir, beside X's husk (an empty dir with X's entry name: a trim killed before its
    rmdir); and a new checkpoint D. The husk's rmdir fails, once. It was listed empty, so it holds
    no copy of X, and X reads as it does after a clean removal. Complete, X is skipped (the husk
    holds its name): D is published and only A is trimmed. Without trainer.pt, X is a new source
    still being written (TransientSourceError, exit 75, retried); counted as banked through the
    husk's name it was an already-banked source that lost trainer.pt (exit 1), which stopped the
    daemon. Either way nothing the policy keeps is trimmed, and the next pass removes the husk.

    Review N4 of #1692: if instead the listing that decides whether the husk is empty fails, once,
    the dir was never listed empty and may hold a copy of X. So X still counts as banked: without
    trainer.pt it is an already-banked source that lost it (exit 1), as before r4 n1, and never a
    new source left to retry without a word."""
    module = load_script_module("bank_rolling_checkpoints.py",
                                f"bank_identity_husk_{fault}_source_{x_source}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    x = _checkpoint(tune, "train_trial_X", 5, "X", 5)
    husk = bank / f"bank_{module._identity(x.resolve())}__checkpoint_000005"
    husk.mkdir()
    if x_source == "without_trainer_pt":
        (x / "trainer.pt").unlink()
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    fired: list[str] = []
    eio = OSError(errno.EIO, "Input/output error", str(husk))
    if fault == "rmdir":
        # Path.rmdir ends in os.rmdir, except on 3.10, where it calls an os.rmdir bound at import.
        for owner in (os, Path):
            def failing(path: Any, *args: Any, _real: Any = owner.rmdir, **kwargs: Any) -> Any:
                if not fired and os.fspath(path) == str(husk):
                    fired.append("rmdir")
                    raise eio
                return _real(path, *args, **kwargs)

            monkeypatch.setattr(owner, "rmdir", failing)
    else:
        real_scandir = os.scandir

        def failing_scandir(directory: Any = ".") -> Any:
            if not fired and os.fspath(directory) == str(husk):
                fired.append("listing")
                raise eio
            return real_scandir(directory)

        monkeypatch.setattr(os, "scandir", failing_scandir)
    before = _snapshot(bank)
    capsys.readouterr()
    if x_source == "complete":
        module.bank_once(tune, bank, every=5, keep=3)
        assert _committed(bank) == ["B", "C", "D"]  # B, which the policy keeps, is not trimmed
    elif fault == "rmdir":
        with pytest.raises(module.TransientSourceError, match="new source checkpoint is incomplete"):
            module.bank_once(tune, bank, every=5, keep=3)
        assert _snapshot(bank) == before  # nothing copied or trimmed
    else:
        with pytest.raises(ValueError, match=r"already-banked source lost trainer\.pt"):
            module.bank_once(tune, bank, every=5, keep=3)
        assert _snapshot(bank) == before  # nothing copied or trimmed
    monkeypatch.undo()
    assert fired == [fault]
    assert husk.is_dir()
    warning = "which could not be removed: it is empty" if fault == "rmdir" else "which could not be read"
    assert f"WARNING: keeping {husk.name}, {warning}" in capsys.readouterr().err
    # The next pass removes the husk; X then reads the same way.
    if x_source == "complete":
        module.bank_once(tune, bank, every=5, keep=3)
        assert _committed(bank) == ["B", "C", "D"]  # X is older than every kept entry: not copied
    else:
        with pytest.raises(module.TransientSourceError, match="new source checkpoint is incomplete"):
            module.bank_once(tune, bank, every=5, keep=3)
        assert _committed(bank) == ["A", "B", "C"]
    captured = capsys.readouterr()
    assert f"removing {husk.name}: it is empty" in captured.out
    assert "WARNING" not in captured.err
    assert not husk.exists()


# ---- review of #1692: a dead pass's stage that one read error cannot classify (pre-existing) ----


def _bank_abc_and_leave_a_stage_of_d(module: Any, tune: Path, bank: Path,
                                     monkeypatch: pytest.MonkeyPatch, *, sidecar: bool = False) -> Path:
    """A, B and C banked at KEEP=3 and their sources pruned; D's source, and a complete stage of D
    that a pass whose publication failed (its rename, here) left for the next pass to publish.
    ``sidecar``: D's payload also holds pid_state.json, which sorts (and is deleted) before trainer.pt."""
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    d = _checkpoint(tune, "train_trial_D", 5, "D", 20)
    if sidecar:
        (d / "pid_state.json").write_text("{}")
        os.utime(d, ns=(20, 20))
    real_rename = Path.rename

    def failing_rename(self: Path, target: Any) -> Any:
        if self.name.startswith(".bank-stage-"):
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="Input/output error"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    [stage] = bank.glob(".bank-stage-*")
    assert module.stage_fate(stage)[0] == module.PUBLISH
    assert _committed(bank) == ["A", "B", "C"]
    return stage


def _fail_once(monkeypatch: pytest.MonkeyPatch, stage: Path, site: str) -> list[str]:
    """One EIO on the stage: its lstat, its listing, its completion marker's read or its payload's hash."""
    fired: list[str] = []
    if site == "lstat":
        real_lstat = Path.lstat

        def failing_lstat(self: Path) -> Any:
            if not fired and self == stage:
                fired.append(site)
                raise OSError(errno.EIO, "Input/output error", str(self))
            return real_lstat(self)

        monkeypatch.setattr(Path, "lstat", failing_lstat)
    elif site == "listing":
        real_iterdir = Path.iterdir

        def failing_iterdir(self: Path) -> Any:
            if not fired and self == stage:
                fired.append(site)
                raise OSError(errno.EIO, "Input/output error", str(self))
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", failing_iterdir)
    else:
        target = stage / (".bank-provenance.json" if site == "provenance" else "trainer.pt")
        real_open = Path.open

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if not fired and self == target:
                fired.append(site)
                raise OSError(errno.EIO, "Input/output error", str(self))
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", failing_open)
    return fired


@pytest.mark.parametrize("site", ["lstat", "listing", "provenance", "payload"])
def test_a_stage_that_one_read_error_cannot_classify_never_trims_a_kept_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], site: str,
) -> None:
    """Review of #1692 (pre-existing). One read error on a dead pass's complete stage of D made
    stage_fate PIN it: a legacy slot that lowered capacity to 2, so D was copied again from its
    source and B, which KEEP=3 keeps, was trimmed. Every later pass found the stage verified but
    its entry name taken, and pinned it for good. Now the stage is a slot of unknown rank, like an
    unreadable bank dir: nothing the policy keeps is trimmed, and D is copied from its source, at
    most one extra copy (follow-up review of #1692, m2: where the stage's marker was read, D was
    held back while the stage stayed unread). The next pass removes the stage, since a verified
    copy of the same checkpoint holds its name, and the bank ends where it does without the fault."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_stage_unread_{site}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    stage = _bank_abc_and_leave_a_stage_of_d(module, tune, bank, monkeypatch)
    fired = _fail_once(monkeypatch, stage, site)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == [site]
    assert _committed(bank) == ["B", "C", "D"]  # B, which KEEP=3 keeps, is never trimmed
    captured = capsys.readouterr()
    assert "pinned legacy slot" not in captured.err
    assert f"WARNING: keeping {stage.name}, which could not be read" in captured.err
    assert "so this pass neither publishes nor removes it, and counts it as a KEEP slot" in captured.err
    assert "never trims it" not in captured.err  # a stage is never trimmed
    assert stage.is_dir()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert "WARNING" not in captured.err
    assert f"removing stage {stage.name}" in captured.out  # D was copied meanwhile: it holds nothing more
    assert _committed(bank) == ["B", "C", "D"]
    assert list(bank.glob(".bank-stage-*")) == []


def _eio_on(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Every stat, lstat or open of ``target`` raises EIO, by whichever route (pathlib's own
    methods, or the os functions that os.path.isfile and friends call on 3.13)."""
    def check(path: Any) -> None:
        try:
            same = os.fspath(path) == str(target)
        except TypeError:  # a file descriptor
            same = False
        if same:
            raise OSError(errno.EIO, "Input/output error", str(target))

    for owner, name in ((Path, "lstat"), (Path, "stat"), (Path, "open"), (os, "stat"), (os, "lstat")):
        def failing(path: Any, *args: Any, _real: Any = getattr(owner, name), **kwargs: Any) -> Any:
            check(path)
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(owner, name, failing)


@pytest.mark.parametrize("where", ["pending_marker", "source_check", "no_digests_trainer_pt", "cut_check"])
def test_stage_fate_a_read_error_that_decides_a_stage_is_unread_never_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str,
) -> None:
    """Review of #1692. Each read that decides a stage's fate, failing, makes it UNREAD (a slot of
    unknown rank), never PIN (a legacy slot): the pending marker's read; the check whether the
    source still holds trainer.pt (it raised out of the pass); for a stage with no digests, the
    lstat of its trainer.pt; and the lstat of a pending stage's trainer.pt that would show its copy
    was cut, once its source is pruned (follow-up review r2 of #1692): never REMOVE either."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_fate_unread_{where}")
    stage, src = _fate_stage(module, tmp_path, marker="final" if where == "no_digests_trainer_pt" else "pending",
                             digests=where != "no_digests_trainer_pt")
    if where == "pending_marker":
        shutil.rmtree(src)
        clean, target, known = module.PUBLISH, stage / ".bank-provenance.pending.json", False
    elif where == "source_check":
        _tamper(stage, "trainer")  # cut short: it fails verification if the source reads as pruned
        clean, target, known = module.REMOVE, src.resolve() / "trainer.pt", True
    elif where == "cut_check":
        shutil.rmtree(src)
        _tamper(stage, "truncated_trainer")
        clean, target, known = module.REMOVE, stage / "trainer.pt", True
    else:
        clean, target, known = module.PIN, stage / "trainer.pt", True  # nothing to verify against
    _eio_on(monkeypatch, target)
    fate, entry, why = module.stage_fate(stage)
    monkeypatch.undo()
    assert fate == module.UNREAD, why
    assert (entry is not None) == known
    assert "could not be read" in why
    assert module.stage_fate(stage)[0] == clean


# The copy that holds the stage's entry name -> what becomes of the stage.
_HELD_BY = {
    "verified": "removed",
    "damaged": "pinned",
    "unreadable": "unread",
    "other_digests": "pinned",   # follow-up review of #1692, NIT 1
    "stage_damaged": "removed",  # the stage no longer verifies (PIN): follow-up review of #1692, m1
    # Follow-up review of #1692, m3: the holder's own reads, failing, never pin the stage.
    "unreadable_provenance": "unread",
    "unreadable_lstat": "unread",
    # Follow-up review r2 of #1692, NIT A: the second, strict read of its provenance, after the
    # read that found it a valid copy succeeded.
    "unreadable_provenance_reread": "unread",
    # Follow-up review r2 of #1692, NIT A: a pending (unverified) stage of a pruned source that no
    # longer verifies (PIN), so the holder check runs for it as for a complete one.
    "pending_stage_damaged": "removed",
    # Follow-up review of #1692, NIT 2.
    "other_entry": "pinned",     # the same name and digests, another provenance
    "unknown": "pinned",         # a holder that is neither intact nor proven damaged
}


@pytest.mark.parametrize("held_by", sorted(_HELD_BY))
def test_a_stage_whose_name_a_copy_of_the_same_checkpoint_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], held_by: str,
) -> None:
    """Review of #1692 and its follow-up. A stage whose entry name is held by a verified copy of the
    same checkpoint, recording the same payload digests, holds nothing more, so it is removed (it
    was pinned, a legacy slot, for good): a verified stage, and one whose marker was read but which
    no longer verifies (PIN), as a removal cut short leaves it (m1). One held by a damaged copy is
    still pinned, and so is one held by a verified copy that records other digests (NIT 1: a
    source signature misses an identical-stat content change, so two copies of one entry could
    differ), by a copy of another provenance under the same name, or by one that cannot be verified
    whatever is read. One held by a copy that cannot be read (its payload, its provenance or its
    own lstat) is unread, a slot of unknown rank, and nothing is deleted."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_stage_held_{held_by}")
    pending = held_by == "pending_stage_damaged"
    stage, src = _fate_stage(module, tmp_path, marker="pending" if pending else "final")
    if pending:
        shutil.rmtree(src)  # while its source holds the checkpoint, a pending stage is removed
    fate, entry, _why = module.stage_fate(stage)
    assert fate == module.PUBLISH
    target = stage.parent / entry.name
    shutil.copytree(stage, target)
    if pending:
        (target / ".bank-provenance.pending.json").rename(target / ".bank-provenance.json")
    weights = "B"
    if held_by == "damaged":
        weights = "b"
        (target / "trainer.pt").write_text(weights)
    elif held_by == "other_digests":
        weights = "B, rewritten"
        (target / "trainer.pt").write_text(weights)
        record = json.loads((target / ".bank-provenance.json").read_text())
        record["payload"] = module._payload(target)
        (target / ".bank-provenance.json").write_text(json.dumps(record))
        assert module._managed(target) == entry
        assert module._recorded_state(target, record["payload"])[0] == module.INTACT
    elif held_by in ("stage_damaged", "pending_stage_damaged"):
        (stage / "pid_state.json").unlink()
        assert module.stage_fate(stage)[0] == module.PIN
    elif held_by == "other_entry":
        record = json.loads((target / ".bank-provenance.json").read_text())
        record["source_signature"], record["source_mtime_ns"] = "0" * 64, record["source_mtime_ns"] + 1
        (target / ".bank-provenance.json").write_text(json.dumps(record))
        other = module._managed(target)
        assert other is not None
        assert other.name == entry.name
        assert other != entry
    elif held_by == "unknown":
        for marker in (stage / ".bank-provenance.json", target / ".bank-provenance.json"):
            record = json.loads(marker.read_text())
            record["payload"]["zz"] = ["x"]  # a record this daemon does not understand
            marker.write_text(json.dumps(record))
        (target / "zz").write_text("z")
        assert module.stage_fate(stage)[0] == module.PIN
        assert module._recorded_state(target, record["payload"])[0] == module.UNKNOWN
    elif held_by.startswith("unreadable"):
        method, failing_path = {"unreadable": ("open", target / "trainer.pt"),
                                "unreadable_provenance": ("open", target / ".bank-provenance.json"),
                                "unreadable_provenance_reread": ("open", target / ".bank-provenance.json"),
                                "unreadable_lstat": ("lstat", target)}[held_by]
        real = getattr(Path, method)
        spared = [failing_path] if held_by == "unreadable_provenance_reread" else []  # the first read

        def failing(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == failing_path:
                if spared:
                    spared.pop()
                else:
                    raise OSError(errno.EIO, "Input/output error", str(self))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, failing)
    unreadable = module._recover_stages(stage.parent, 3, {})
    monkeypatch.undo()
    captured = capsys.readouterr()
    assert (target / "trainer.pt").read_text() == weights
    outcome = _HELD_BY[held_by]
    if outcome == "removed":
        assert not stage.exists()
        assert f"removing stage {stage.name}" in captured.out
        assert unreadable == {}
        return
    assert (stage / "trainer.pt").read_text() == "B"
    if outcome == "pinned":
        assert f"WARNING: keeping {stage.name} as a pinned legacy slot" in captured.err
        assert unreadable == {}
    else:
        assert "pinned legacy slot" not in captured.err
        assert list(unreadable) == [stage.name]
        assert f"WARNING: keeping {stage.name}, which could not be read" in captured.err


def test_a_pending_stage_whose_source_cannot_be_checked_is_unread_and_its_source_is_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Review of #1692. A dead pass's unverified (pending) copy of D, whose source still holds
    D: one read error on the source's trainer.pt, checking whether the source still holds it,
    raised out of the pass. The stage is unread, a slot of unknown rank: D is copied from its
    source and nothing the policy keeps is trimmed. The next pass removes the stage (the source
    holds the checkpoint)."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_source_unread")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    d = _checkpoint(tune, "train_trial_D", 5, "D", 20)
    entry = module._sources(tune, 5, set())[module._identity(d.resolve())]
    stage = bank / ".bank-stage-ab12cd34"
    stage.mkdir()
    (stage / ".bank-provenance.pending.json").write_text(json.dumps({**entry.metadata(),
                                                                     "payload": module._payload(d)}))
    (stage / "trainer.pt").write_text("")  # the copy was cut short
    weights = d.resolve() / "trainer.pt"
    real_lstat = Path.lstat
    fired: list[str] = []

    def failing_lstat(self: Path) -> Any:
        if not fired and self == weights:
            fired.append("lstat")
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", failing_lstat)
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == ["lstat"]
    captured = capsys.readouterr()
    assert _committed(bank) == ["B", "C", "D"]
    assert f"WARNING: keeping {stage.name}, which could not be read" in captured.err
    assert "pinned legacy slot" not in captured.err
    assert stage.is_dir()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"removing orphaned stage {stage.name}" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["B", "C", "D"]
    assert list(bank.glob(".bank-stage-*")) == []


# ---- follow-up review of #1692: a stage whose removal was cut short ----


def _fail_unlink_once(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[str]:
    """One EIO on the unlink of ``path``: a write fault, or a kill, partway through a removal."""
    real_unlink = Path.unlink
    fired: list[str] = []

    def failing_unlink(self: Path, *args: Any, **kwargs: Any) -> Any:
        if not fired and self == path:
            fired.append("unlink")
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    return fired


def test_a_cut_short_removal_of_a_held_stage_is_finished_once_its_source_is_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review of #1692, m1, its scenario. KEEP=3: B, C and D banked, D copied from its
    source while a dead pass's complete stage of D could not be read; then Ray prunes D's source.
    The next pass removes the stage, since a verified copy of D holds its name, and one EIO on its
    trainer.pt, after its sidecar went, stops that (the pass exits 1). Cut short, the stage no
    longer verifies, and its source is gone: it was PIN, a legacy slot that lowered capacity, so
    B, which KEEP=3 keeps, was trimmed, and it stayed pinned for good. Now the pass after finishes
    the removal, and nothing the policy keeps is trimmed."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_held_stage_cut_short")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    stage = _bank_abc_and_leave_a_stage_of_d(module, tune, bank, monkeypatch, sidecar=True)
    _fail_once(monkeypatch, stage, "lstat")
    module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert _committed(bank) == ["B", "C", "D"]
    assert stage.is_dir()
    shutil.rmtree(tune / "train_trial_D")
    fired = _fail_unlink_once(monkeypatch, stage / "trainer.pt")
    with pytest.raises(OSError, match="Input/output error"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == ["unlink"]
    assert not (stage / "pid_state.json").exists()
    assert (stage / "trainer.pt").is_file()
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"stage {stage.name}: " in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["B", "C", "D"]
    assert list(bank.glob(".bank-stage-*")) == []


def test_a_cut_short_removal_of_an_orphaned_stage_is_finished_once_its_source_is_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review of #1692 (pre-existing). KEEP=3 over A, B and C. A dead pass's unverified
    (pending) copy of D is removed because D's source still holds the checkpoint; one EIO on its
    trainer.pt, after its sidecar went, stops that (the pass exits 1), and Ray then prunes D's
    source. The stage no longer verifies and nothing else holds its name: it was PIN, a legacy
    slot that lowered capacity, so A, which KEEP=3 keeps, was trimmed. Its removal intent now makes
    the next pass finish it."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_orphan_stage_cut_short")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    d = _checkpoint(tune, "train_trial_D", 5, "D", 20)
    (d / "pid_state.json").write_text("{}")
    os.utime(d, ns=(20, 20))
    entry = module._sources(tune, 5, set())[module._identity(d.resolve())]
    stage = bank / ".bank-stage-ab12cd34"
    stage.mkdir()
    (stage / ".bank-provenance.pending.json").write_text(json.dumps({**entry.metadata(),
                                                                     "payload": module._payload(d)}))
    for name in ("pid_state.json", "trainer.pt"):
        shutil.copy2(d / name, stage / name)
    fired = _fail_unlink_once(monkeypatch, stage / "trainer.pt")
    with pytest.raises(OSError, match="Input/output error"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == ["unlink"]
    assert not (stage / "pid_state.json").exists()
    shutil.rmtree(tune / "train_trial_D")
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"removing orphaned stage {stage.name}: a removal of it was cut short" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["A", "B", "C"]
    assert list(bank.glob(".bank-stage-*")) == []


@pytest.mark.parametrize(("intent", "tamper", "fate"), [
    ("names_it", "trainer", "remove"),
    ("names_it", None, "publish"),  # cut short before any payload went: it still verifies
    ("names_another_stage", "trainer", "pin"),
    ("another_version", "trainer", "pin"),
    ("not_an_intent", "trainer", "pin"),
    ("a_dir", "trainer", "pin"),
    # Follow-up review r2 of #1692, NIT A: a link is never followed, even to a valid intent.
    ("a_symlink", "trainer", "pin"),
    ("unreadable", "trainer", "unread"),
])
def test_stage_fate_a_removal_intent_finishes_only_a_stage_that_would_be_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intent: str, tamper: str | None, fate: str,
) -> None:
    """Follow-up review of #1692, m1. A removal intent naming the stage turns PIN into REMOVE, and
    nothing else: a stage cut short before it lost any payload still verifies and is published
    (it may be the only copy). A file that is not an intent, names another stage or is of a
    version this daemon does not write changes nothing, and so does a dir or a link (even one to a
    valid intent naming the stage) at its name; one that cannot be read is UNREAD, never PIN."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_fate_removal_{intent}_{tamper}")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    _tamper(stage, tamper)
    shutil.rmtree(src)
    path = stage / ".bank-remove.json"
    if intent == "a_dir":
        path.mkdir()
    elif intent == "a_symlink":
        outside = tmp_path / "intent.json"
        outside.write_text(json.dumps({"stage_removal": 1, "stage": stage.name}))
        path.symlink_to(outside)
    elif intent == "not_an_intent":
        path.write_text("not json")
    else:
        named = ".bank-stage-zz99zz99" if intent == "names_another_stage" else stage.name
        path.write_text(json.dumps({"stage_removal": 2 if intent == "another_version" else 1, "stage": named}))
    if intent == "unreadable":
        _eio_on(monkeypatch, path)
    got, _entry, why = module.stage_fate(stage)
    monkeypatch.undo()
    assert got == fate, why


def test_a_stage_whose_removal_was_cut_short_before_any_payload_went_is_published_without_its_intent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review of #1692. Such a stage, whose source has since been pruned and whose entry
    name is free, is published as if no removal had started, and its intent is dropped with the
    other bank metadata: no committed entry carries one."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_removal_cut_short_publish")
    stage, src = _fate_stage(module, tmp_path, marker="pending")
    (stage / ".bank-remove.json").write_text(json.dumps({"stage_removal": 1, "stage": stage.name}))
    shutil.rmtree(src)
    assert module._recover_stages(stage.parent, 3, {}) == {}
    assert f"finished publishing a dead pass's stage {stage.name}" in capsys.readouterr().out
    [published] = stage.parent.glob("bank_*")
    assert sorted(child.name for child in published.iterdir()) == [".bank-provenance.json", "pid_state.json",
                                                                   "trainer.pt"]
    assert module._managed(published) is not None


@pytest.mark.parametrize("held_as", ["dir", "symlink"])
def test_a_stage_removal_writes_its_intent_over_whatever_holds_the_name(tmp_path: Path, held_as: str) -> None:
    """Follow-up review of #1692. A stage being removed whose intent name holds something that is
    not a regular file (a dir os.replace cannot replace, or a link) is still removed, and a link's
    target outside the stage is never written through."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_removal_name_{held_as}")
    stage, src = _fate_stage(module, tmp_path, marker="pending")  # its source holds the checkpoint
    outside = tmp_path / "outside.json"
    outside.write_text("not the bank's")
    if held_as == "dir":
        (stage / ".bank-remove.json").mkdir()
        (stage / ".bank-remove.json" / "inner").write_text("x")
    else:
        (stage / ".bank-remove.json").symlink_to(outside)
    module._recover_stages(stage.parent, 3, {})
    assert not stage.exists()
    assert outside.read_text() == "not the bank's"
    assert src.is_dir()


def test_a_lasting_read_error_on_a_complete_stage_never_holds_its_source_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review of #1692, m2, its scenario. KEEP=3 over A, B and C; D's source is present,
    and a dead pass's complete stage of D fails to read its trainer.pt on every pass. Its marker
    was read, so D's source was skipped while the stage stayed unread: D was never copied from its
    healthy source, A, which the policy ranks out, was kept, and once Ray pruned D's source, D
    existed only in a stage that could not be read. Now D is copied (the stage holds a slot of
    unknown rank, so that is at most one extra copy), the WARNING names D's source, and once the
    stage reads it is removed, since the copy of D holds its name."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_lasting_read_error")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    stage = _bank_abc_and_leave_a_stage_of_d(module, tune, bank, monkeypatch)
    source = (tune / "train_trial_D" / "checkpoint_000005").resolve()
    _eio_on(monkeypatch, stage / "trainer.pt")
    for _ in range(2):
        capsys.readouterr()
        module.bank_once(tune, bank, every=5, keep=3)
        captured = capsys.readouterr()
        assert _committed(bank) == ["B", "C", "D"]
        warning = f"keeping {stage.name}, which could not be read: it is marked as a complete copy of {source},"
        assert warning in captured.err
        assert "pinned legacy slot" not in captured.err
        assert stage.is_dir()
    monkeypatch.undo()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    assert f"removing stage {stage.name}" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["B", "C", "D"]
    assert list(bank.glob(".bank-stage-*")) == []


# ---- follow-up review of #1692, NIT 2: branches no test reached ----


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_a_stage_whose_payload_holds_an_unsupported_file_type_is_pinned_not_raised(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A complete stage whose payload holds a file type a copy never has (a FIFO) cannot be
    verified whatever is read: PIN, as before. Reading strictly raises only an OSError, never the
    ValueError for the file type, which would have made the pass exit 1."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_fifo")
    stage, src = _fate_stage(module, tmp_path, marker="final")
    shutil.rmtree(src)
    os.mkfifo(stage / "a_pipe")
    fate, _entry, why = module.stage_fate(stage)
    assert fate == module.PIN, why
    assert module._recover_stages(stage.parent, 3, {}) == {}
    assert f"WARNING: keeping {stage.name} as a pinned legacy slot" in capsys.readouterr().err


def test_a_pass_whose_own_stage_cannot_be_classified_leaves_it_for_the_next_pass_not_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A pass that fails after staging classifies its own stage in its cleanup. One read error there
    (its listing) leaves the stage for the next pass to classify, with a WARNING that says so, never
    a pinned legacy slot; the next pass publishes it."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_cleanup_unread")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    real_rename, real_iterdir = Path.rename, Path.iterdir
    failed: list[Path] = []

    def failing_rename(self: Path, target: Any) -> Any:
        if self.name.startswith(".bank-stage-"):
            failed.append(self)
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_rename(self, target)

    def failing_iterdir(self: Path) -> Any:
        if len(failed) == 1 and self == failed[0]:  # the cleanup's listing, once
            failed.append(self)
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "rename", failing_rename)
    monkeypatch.setattr(Path, "iterdir", failing_iterdir)
    capsys.readouterr()
    with pytest.raises(OSError, match="Input/output error"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    [stage] = bank.glob(".bank-stage-*")
    assert failed == [stage, stage]
    captured = capsys.readouterr()
    assert f"WARNING: left {stage.name} for the next pass to classify: its contents could not be listed" \
        in captured.err
    assert "pinned legacy slot" not in captured.err
    assert _committed(bank) == ["A", "B", "C"]
    module.bank_once(tune, bank, every=5, keep=3)
    assert f"finished publishing a dead pass's stage {stage.name}" in capsys.readouterr().out
    assert _committed(bank) == ["B", "C", "D"]


def test_an_unread_stage_counts_against_publish_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """An unread stage is a slot of unknown rank, like an unreadable bank dir: it may be a complete
    copy of a checkpoint newer than any other. At KEEP=1 one leaves no slot to publish into, so the
    pass stops loudly and copies or trims nothing, rather than publish D and trim the entries over
    KEEP whatever the stage turns out to be."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_stage_publish_capacity")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    stage = _bank_abc_and_leave_a_stage_of_d(module, tune, bank, monkeypatch)
    before = _snapshot(bank)
    _eio_on(monkeypatch, stage / "trainer.pt")
    capsys.readouterr()
    with pytest.raises(ValueError, match="1 bank dir that could not be read or removed and 0 legacy entries "
                                         "leave no slot to publish into under KEEP=1"):
        module.bank_once(tune, bank, every=5, keep=1)
    monkeypatch.undo()
    assert _snapshot(bank) == before
    assert f"WARNING: keeping {stage.name}, which could not be read" in capsys.readouterr().err


def test_an_interrupted_trim_that_cannot_be_read_still_counts_its_source_as_banked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N4's sibling (review of #1692). A, B and C banked at KEEP=3; X's interrupted trim, whose
    pending marker read fails once; X's source, still in the tune dir, has lost trainer.pt. The dir
    may hold the only copy of X, so X still counts as banked: an already-banked source that lost
    trainer.pt (exit 1), never a new source retried without a word (exit 75). Only an empty husk
    whose rmdir failed is left out of the banked identities."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_trim_unread_source_banked")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    x = _checkpoint(tune, "train_trial_X", 5, "X", 5)
    entry = module.Entry(module._identity(x.resolve()), 5, x.resolve(), 5, module._signature(x))
    path = bank / entry.name
    shutil.copytree(x, path)
    (path / ".bank-provenance.pending.json").write_text(json.dumps({**entry.metadata(),
                                                                    "payload": module._payload(x)}))
    (path / ".bank-trim.json").write_text(json.dumps({"trim_intent": 2, "entry": entry.name, "keep": 3}))
    (x / "trainer.pt").unlink()
    _checkpoint(tune, "train_trial_D", 5, "D", 20)
    before = _snapshot(bank)
    pending = path / ".bank-provenance.pending.json"
    real_open = Path.open
    fired: list[str] = []

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if not fired and self == pending:
            fired.append("open")
            raise OSError(errno.EIO, "Input/output error", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(ValueError, match=r"already-banked source lost trainer\.pt"):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert fired == ["open"]
    assert _snapshot(bank) == before


# ---- follow-up review r2 of #1692: a dir at a reserved metadata name ----


@pytest.mark.parametrize("kind", ["empty_dir", "link_to_dir", "dangling_link"])
@pytest.mark.parametrize("name", [".bank-remove.json", ".bank-verdict.json", ".bank-verdict.json.tmp-7"])
def test_a_verified_stage_holding_an_empty_dir_or_a_link_at_a_reserved_name_is_published_without_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, kind: str,
) -> None:
    """Follow-up review r2 of #1692, n2. An empty dir made by hand at a bank metadata name inside a
    dead pass's verified stage is metadata, never payload, so the stage still verifies. Publishing
    unlinked it, which raised, so every pass exited 1. It is removed and the stage published. A
    link there is unlinked itself, never followed: read through it, a link to a dir that holds
    files was left in the entry, and a dangling one raised (follow-up review r3 of #1692, n1)."""
    module = load_script_module("bank_rolling_checkpoints.py",
                                f"bank_identity_reserved_dir_{abs(hash(name))}_{kind}")
    stage, _src = _fate_stage(module, tmp_path, marker="final")
    outside = tmp_path / "outside"
    if kind == "empty_dir":
        (stage / name).mkdir()
    elif kind == "link_to_dir":
        outside.mkdir()
        (outside / "keep.txt").write_text("not bank data")
        (stage / name).symlink_to(outside, target_is_directory=True)
    else:
        (stage / name).symlink_to(tmp_path / "nowhere")
    assert module.stage_fate(stage)[0] == module.PUBLISH
    assert module._recover_stages(stage.parent, 3, {}) == {}
    assert f"finished publishing a dead pass's stage {stage.name}" in capsys.readouterr().out
    [published] = stage.parent.glob("bank_*")
    assert sorted(child.name for child in published.iterdir()) == [".bank-provenance.json", "pid_state.json",
                                                                   "trainer.pt"]
    assert module._managed(published) is not None
    if kind == "link_to_dir":
        assert (outside / "keep.txt").read_text() == "not bank data"


@pytest.mark.parametrize("name", [".bank-remove.json", ".bank-verdict.json", ".bank-trim.json.tmp-7"])
def test_an_intact_killed_trim_holding_an_empty_dir_at_a_reserved_name_is_restored_without_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str,
) -> None:
    """Follow-up review r2 of #1692, n2: the same for an interrupted trim of an intact entry, whose
    restore drops the bank metadata in it."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_reserved_dir_trim_{abs(hash(name))}")
    path = _killed_trim_after_rename(module, tmp_path)
    (path / name).mkdir()
    module._resolve_interrupted_trims(path.parent, 3)
    assert f"restoring {path.name}" in capsys.readouterr().out
    assert module._managed(path) is not None
    assert not (path / name).exists()


def test_a_dir_at_a_reserved_name_that_holds_anything_is_never_deleted_with_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow-up review r2 of #1692, n2. A dir at a metadata name that holds files is never deleted
    by itself: those files are in no record, so nothing shows that they are not someone's. Its
    restore raised, which stopped the daemon for good, though the same dir goes with the entry when
    a trim finishes or ranks it out. An entry's extra files are evidence of nothing, so the trim is
    restored with the dir left in place and a WARNING; it goes only with the entry (follow-up
    review r3 of #1692, n2)."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_reserved_dir_not_empty")
    path = _killed_trim_after_rename(module, tmp_path)
    (path / ".bank-verdict.json").mkdir()
    (path / ".bank-verdict.json" / "notes.txt").write_text("someone's notes")
    capsys.readouterr()
    assert module._resolve_interrupted_trims(path.parent, 3) == {}
    captured = capsys.readouterr()
    assert f"restoring {path.name}" in captured.out
    assert f"WARNING: left .bank-verdict.json in {path.name} as it is" in captured.err
    assert module._managed(path) is not None
    assert not (path / ".bank-trim.json").exists()
    assert (path / ".bank-verdict.json" / "notes.txt").read_text() == "someone's notes"
    assert module._entry_state(path, {}) == module.INTACT
    module._trim_entry(path, 1)  # ranked out later: it goes with the entry, as every file in one does
    assert not path.exists()


@pytest.mark.parametrize("site", ["entry_listing", "lstat", "dir_listing", "rmdir"])
def test_a_read_error_at_a_reserved_name_during_a_restore_raises_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: str,
) -> None:
    """Follow-up review r4 of #1692. An I/O error while a restore drops the bank metadata in an
    interrupted trim (listing the entry, the lstat of a reserved name, the listing that tells an
    empty dir there, or its rmdir) is raised, so the pass fails, and nothing changes: the trim
    intent stays, the entry is still an interrupted trim, and the dir is as it was. Swallowed, the
    restore went on past what could not be read. Once the error is gone, the next pass restores."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_reserved_dir_eio_{site}")
    path = _killed_trim_after_rename(module, tmp_path)
    reserved = path / ".bank-verdict.json"
    reserved.mkdir()
    bank = path.parent

    def state() -> tuple[dict[str, bytes], list[tuple[str, bool]]]:
        return _snapshot(bank), sorted((str(item.relative_to(bank)), item.is_dir()) for item in bank.rglob("*"))

    before = state()
    dropping: list[Path] = []
    fired: list[str] = []
    real_drop = module._drop_metadata_files
    real_scandir, real_lstat, real_rmdir, real_iterdir = os.scandir, Path.lstat, Path.rmdir, Path.iterdir

    def fail(where: str, target: Any) -> None:
        if dropping and site == where:
            fired.append(where)
            raise OSError(errno.EIO, "injected I/O error", str(target))

    def tracked(entry: Path) -> None:  # faults fire only inside _drop_metadata_files
        dropping.append(entry)
        try:
            real_drop(entry)
        finally:
            dropping.pop()

    def scandir(target: Any = ".") -> Any:
        if not isinstance(target, int) and os.fspath(target) == str(reserved):
            fail("dir_listing", target)
        return real_scandir(target)

    def lstat(self: Path) -> os.stat_result:
        if self == reserved:
            fail("lstat", self)
        return real_lstat(self)

    def rmdir(self: Path) -> None:
        if self == reserved:
            fail("rmdir", self)
        real_rmdir(self)

    def iterdir(self: Path) -> Any:
        if self == path:
            fail("entry_listing", self)
        return real_iterdir(self)

    monkeypatch.setattr(module, "_drop_metadata_files", tracked)
    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "rmdir", rmdir)
    monkeypatch.setattr(Path, "iterdir", iterdir)
    with pytest.raises(OSError, match="injected I/O error"):
        module._resolve_interrupted_trims(bank, 3)
    monkeypatch.undo()
    assert fired == [site]
    assert state() == before
    assert (path / ".bank-trim.json").is_file()
    assert (path / ".bank-provenance.pending.json").is_file()
    assert not (path / ".bank-provenance.json").exists()
    assert reserved.is_dir()
    module._resolve_interrupted_trims(bank, 3)
    assert module._managed(path) is not None
    assert not reserved.exists()


# ---- follow-up review r2 of #1692: a dead pass's cut copy of a source pruned first (pre-existing) ----


@pytest.mark.parametrize("cut", ["truncated", "missing", "sidecar_only"])
def test_a_cut_copy_whose_source_was_pruned_first_is_removed_unless_its_weights_are_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], cut: str,
) -> None:
    """Follow-up review r2 of #1692 (pre-existing). KEEP=3 over A, B and C. A dead pass left an
    unverified (pending) copy of D cut short, and Ray pruned D's source before any pass handled it.
    The stage was PIN, a legacy slot for good, so A, which KEEP=3 keeps, was trimmed. A copy whose
    trainer.pt is gone or shorter than recorded holds no checkpoint: it is removed and nothing is
    trimmed. One whose trainer.pt is whole beside a missing sidecar may hold the only copy of D's
    weights: it stays pinned, with a WARNING that says so. A copy never leaves that now (trainer.pt
    goes last); a version that copied in listing order did, and so does damage."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_cut_copy_{cut}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    d = _checkpoint(tune, "train_trial_D", 5, "D", 20)
    (d / "pid_state.json").write_text("{}")
    os.utime(d, ns=(20, 20))
    entry = module._sources(tune, 5, set())[module._identity(d.resolve())]
    stage = bank / ".bank-stage-ab12cd34"
    stage.mkdir()
    (stage / ".bank-provenance.pending.json").write_text(json.dumps({**entry.metadata(),
                                                                     "payload": module._payload(d)}))
    if cut == "truncated":
        (stage / "trainer.pt").write_text("")
    elif cut == "sidecar_only":
        shutil.copy2(d / "trainer.pt", stage / "trainer.pt")
    else:
        (stage / "pid_state.json").write_text("{}")
    shutil.rmtree(tune / "train_trial_D")
    capsys.readouterr()
    module.bank_once(tune, bank, every=5, keep=3)
    captured = capsys.readouterr()
    if cut == "sidecar_only":
        assert f"WARNING: keeping {stage.name} as a pinned legacy slot" in captured.err
        assert "its trainer.pt has its recorded size, so it may be the only copy of those weights" in captured.err
        assert (stage / "trainer.pt").read_text() == "D"
        assert _committed(bank) == ["B", "C"]
        return
    assert f"removing orphaned stage {stage.name}: an unverified copy of pruned" in captured.out
    assert "that was cut short: its trainer.pt" in captured.out
    assert "so it holds no checkpoint" in captured.out
    assert "WARNING" not in captured.err
    assert _committed(bank) == ["A", "B", "C"]
    assert list(bank.glob(".bank-stage-*")) == []


# The order one ext4 host lists a production checkpoint's files in (hash order, the same for every
# checkpoint on one filesystem): trainer.pt second, before most sidecars.
_HOST_ORDER = ("rng_state.json", "trainer.pt", "holdout.npz", "trial_meta.json", "pid_state.json")


class _Listing:
    """What os.scandir returns, over a fixed list of entries."""

    def __init__(self, entries: list[os.DirEntry[str]]) -> None:
        self._entries = iter(entries)

    def __enter__(self) -> _Listing:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def __iter__(self) -> _Listing:
        return self

    def __next__(self) -> os.DirEntry[str]:
        return next(self._entries)

    def close(self) -> None:
        return None


@pytest.mark.parametrize("listing", [_HOST_ORDER, ("trainer.pt", *sorted(set(_HOST_ORDER) - {"trainer.pt"}))],
                         ids=["host_order", "trainer_pt_first"])
@pytest.mark.parametrize("pruned_during", ["trainer.pt", "rng_state.json", "holdout.npz"])
def test_a_source_pruned_mid_copy_is_published_whole_or_its_copy_removed_never_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    listing: tuple[str, ...], pruned_during: str,
) -> None:
    """Follow-up review r3 of #1692, MINOR 1. KEEP=3 over A, B and C, whose sources are pruned; D
    is new, with the production sidecars, listed in the given order. Ray prunes D while the bank
    copies one of its files. The copy reads through an open handle, and an unlinked file stays
    readable while open, so that file is copied whole and every later one fails to open. Copied in
    listing order, a prune during trainer.pt left it whole with sidecars missing: pinned for good
    (it may be the only copy of those weights), so the next pass trimmed A, which KEEP keeps.
    trainer.pt is now copied last: a prune during it leaves a complete copy, which the next pass
    publishes; a prune during a sidecar leaves no trainer.pt, and the failing pass removes it."""
    module = load_script_module("bank_rolling_checkpoints.py", f"bank_identity_prune_mid_copy_{pruned_during}")
    tune, bank = tmp_path / "tune", tmp_path / "bank"
    for marker, clock in (("A", 11), ("B", 12), ("C", 13)):
        _checkpoint(tune, f"train_trial_{marker}", 5, marker, clock)
    module.bank_once(tune, bank, every=5, keep=3)
    shutil.rmtree(tune)
    tune.mkdir()
    d = _checkpoint(tune, "train_trial_D", 5, "D", 20)
    for name in _HOST_ORDER:
        if name != "trainer.pt":
            (d / name).write_text(f"D {name}")
    os.utime(d, ns=(20, 20))
    real_scandir, real_copyfile = os.scandir, shutil.copyfile

    def listed(path: Any = ".") -> Any:
        if isinstance(path, int) or os.fspath(path) != os.fspath(d):  # rmtree lists by fd
            return real_scandir(path)
        with real_scandir(path) as entries:
            return _Listing(sorted(entries, key=lambda entry: listing.index(entry.name)))

    def pruning_copyfile(src: Any, dst: Any, *, follow_symlinks: bool = True) -> Any:
        if Path(src) != d / pruned_during:
            return real_copyfile(src, dst, follow_symlinks=follow_symlinks)
        with Path(src).open("rb") as reading:  # the copy's open handle
            shutil.rmtree(d)  # Ray prunes the checkpoint: every file unlinked, this one still readable
            with Path(dst).open("wb") as writing:
                shutil.copyfileobj(reading, writing)
        return dst

    monkeypatch.setattr(os, "scandir", listed)
    monkeypatch.setattr(shutil, "copyfile", pruning_copyfile)
    capsys.readouterr()
    with pytest.raises(module.TransientSourceError):
        module.bank_once(tune, bank, every=5, keep=3)
    monkeypatch.undo()
    assert not d.exists()
    captured = capsys.readouterr()
    assert "pinned legacy slot" not in captured.err
    stages = list(bank.glob(".bank-stage-*"))
    if pruned_during == "trainer.pt":
        [stage] = stages
        assert f"left {stage.name} for the next pass to publish" in captured.err
    else:
        assert stages == []  # no trainer.pt, so no checkpoint: the failing pass removed its copy
    module.bank_once(tune, bank, every=5, keep=3)
    assert list(bank.glob(".bank-stage-*")) == []
    if pruned_during == "trainer.pt":
        assert _committed(bank) == ["B", "C", "D"]
        [copy] = [path for path in bank.glob("bank_*") if (path / "trainer.pt").read_text() == "D"]
        assert sorted(child.name for child in copy.iterdir()) == sorted([*_HOST_ORDER, ".bank-provenance.json"])
        assert module._managed(copy) is not None
    else:
        assert _committed(bank) == ["A", "B", "C"]


def test_a_copy_takes_the_top_level_trainer_pt_last_and_nothing_else_out_of_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow-up review r3 of #1692, MINOR 1: trainer.pt is copied after everything else, so a copy
    cut anywhere before its end holds no trainer.pt or a short one. Only the top-level one waits:
    a file of that name in a subdir is payload like any other, copied in its turn."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_copy_order")
    source = _checkpoint(tmp_path / "tune", "train_trial_D", 5, "D")
    for name in _HOST_ORDER:
        if name != "trainer.pt":
            (source / name).write_text(name)
    (source / "sub").mkdir()
    (source / "sub" / "trainer.pt").write_text("nested")
    (source / "link").symlink_to("rng_state.json")
    stage = tmp_path / "stage"
    stage.mkdir()
    copied: list[str] = []
    real_copyfile = shutil.copyfile

    def recording(src: Any, dst: Any, *, follow_symlinks: bool = True) -> Any:
        copied.append(Path(src).relative_to(source).as_posix())
        return real_copyfile(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(shutil, "copyfile", recording)
    module._copy_checkpoint(source, stage)
    monkeypatch.undo()
    assert copied[-1] == "trainer.pt"
    assert copied.count("trainer.pt") == 1
    assert sorted(copied) == sorted([*_HOST_ORDER, "sub/trainer.pt"])
    assert (stage / "link").is_symlink()
    assert module._payload(stage) == module._payload(source)


def test_a_copy_keeps_a_link_at_trainer_pt_as_a_link_never_its_target(tmp_path: Path) -> None:
    """Follow-up review r4 of #1692. _copy_checkpoint copies trainer.pt without following a link
    there, as copytree (symlinks=True) copies every other file: the stage holds the link, never
    the bytes of what it points to. A source whose trainer.pt is a link is refused before a copy
    starts; one swapped in during the copy changes the source's signature, and the copy, holding a
    link, cannot verify as the regular file recorded, so it is pinned. Followed, the link left the
    target's bytes in the stage, which was published if they matched the digests: a different
    outcome that no test told apart."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_copy_link_weights")
    source = _checkpoint(tmp_path / "tune", "train_trial_D", 5, "D")
    (source / "trainer.pt").unlink()
    (tmp_path / "outside.pt").write_text("D")
    (source / "trainer.pt").symlink_to(tmp_path / "outside.pt")
    (source / "pid_state.json").write_text("{}")
    stage = tmp_path / "stage"
    stage.mkdir()
    module._copy_checkpoint(source, stage)
    assert (stage / "trainer.pt").is_symlink()
    assert os.readlink(stage / "trainer.pt") == os.readlink(source / "trainer.pt")
    assert (stage / "pid_state.json").read_text() == "{}"
    assert (tmp_path / "outside.pt").read_text() == "D"


def test_stage_fate_a_cut_copy_with_no_digests_is_removed_only_without_its_trainer_pt(tmp_path: Path) -> None:
    """Follow-up review r2 of #1692. A pending stage that records no digests (written before #1640)
    of a pruned source: with no size to compare, only a missing trainer.pt shows a cut copy."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_fate_cut_no_digests")
    stage, src = _fate_stage(module, tmp_path, marker="pending", digests=False)
    shutil.rmtree(src)
    (stage / "trainer.pt").write_text("")
    assert module.stage_fate(stage)[0] == module.PIN
    (stage / "trainer.pt").unlink()
    fate, _entry, why = module.stage_fate(stage)
    assert fate == module.REMOVE, why
    assert why.endswith("its trainer.pt is gone, so it holds no checkpoint")


@pytest.mark.parametrize(("weights", "recorded", "cut"), [
    (None, 4, True),         # gone
    (b"BB", 4, True),        # shorter: a copy cut while it copied trainer.pt
    (b"", 4, True),
    (b"BBBB", 4, False),     # the recorded size: it may be whole
    (b"BBBBB", 4, False),    # longer: not what a cut leaves
    ("link", 4, False),      # a link, whose lstat size (1) is shorter: not what a cut leaves
    ("dir", 10**9, False),   # a dir, whatever its lstat size
    (b"", None, False),      # no digests: only a missing trainer.pt counts
    (None, None, True),
    (b"", ["f"], False),     # a record whose size cannot be read: nothing to compare with
    (b"", ["f", "4", "0" * 64], False),
])
def test_only_a_missing_or_shorter_trainer_pt_shows_a_cut_copy(
    tmp_path: Path, weights: bytes | str | None, recorded: int | list | None, cut: bool,
) -> None:
    """Follow-up review r2 of #1692 (pre-existing): _cut_copy, by one lstat."""
    module = load_script_module("bank_rolling_checkpoints.py", "bank_identity_cut_copy_unit")
    stage = tmp_path / ".bank-stage-ab12cd34"
    stage.mkdir()
    if weights == "link":
        (stage / "trainer.pt").symlink_to("B")
    elif weights == "dir":
        (stage / "trainer.pt").mkdir()
    elif isinstance(weights, bytes):
        (stage / "trainer.pt").write_bytes(weights)
    record = recorded if isinstance(recorded, list) else ["f", recorded, "0" * 64]
    expected = None if recorded is None else {"trainer.pt": record}
    got, why = module._cut_copy(stage, expected)
    assert got == cut, why
    assert bool(why) == (cut or weights == b"BBBB")
