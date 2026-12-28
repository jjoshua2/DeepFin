"""A learn step without its mid-phase resume files (``train_generation(resume_files=False)``), for a supervisor that
never resumes a partial job: the snapshot keeps its weights and metrics, writes neither transient file, and its
``snapshot.json`` has no resume digests. The sealed-record check demands the digests unless the run says otherwise,
and the generation check takes that from the run's start record. The run-level switch and the child's flag are in
tests/test_vo.py."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl import learn
from chess_anti_engine.uci import model_loader
from scripts import rl_vn_phase
from scripts import tied_phase_checks as tpc
from tests.test_simple_rl_sibling import Killed, _fresh_run, _kill_after, _settings
from tests.test_simple_rl_sibling import run as run  # the module-scoped collect fixture

RESUME = sorted((learn.RESUME_TRAINER, learn.RESUME_STATE))
KEPT = sorted((learn.MODEL_FILE, "metrics.json", learn.SNAPSHOT_RECORD))


def _phase(run: dict[str, Path], name: str, monkeypatch: pytest.MonkeyPatch, *, resume_files: bool
           ) -> tuple[dict[str, Any], Path, list[list[str]]]:
    """One phase with a snapshot at update 3, mirroring drawn from the sampler's RNG and an EMA, as a run
    trains: (summary, run dir, the snapshot dir's files right after each write)."""
    d = _fresh_run(run, name)
    real = learn.write_snapshot
    seen: list[list[str]] = []

    def spy(**kw: Any) -> Any:
        rec = real(**kw)
        seen.append(sorted(p.name for p in learn.snapshot_dir(kw["out_dir"], kw["update"]).iterdir()))
        return rec

    monkeypatch.setattr(learn, "write_snapshot", spy)
    summary = learn.train_generation(run_dir=d, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                                     settings=_settings(run, snapshot_updates=(3,), mirror_prob=0.5,
                                                        weight_average="ema"),
                                     resume_files=resume_files)
    monkeypatch.setattr(learn, "write_snapshot", real)
    return summary, d, seen


def test_the_phase_without_resume_files_writes_none_and_trains_the_same(
        run: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    kept, kd, kseen = _phase(run, "kept", monkeypatch, resume_files=True)
    assert "no resume files" not in capsys.readouterr().out
    skipped, sd, sseen = _phase(run, "skipped", monkeypatch, resume_files=False)
    assert "[simple_rl] snapshot step_3: no resume files" in capsys.readouterr().out  # said by the writer itself
    assert kseen == [sorted(KEPT + RESUME)]  # the default: both transient files beside the kept ones
    assert sseen == [KEPT]  # never written, not only deleted at the seal
    snap = {name: d / "gen_0001" / "train" / learn.SNAPSHOTS / "step_3" for name, d in (("kept", kd), ("skipped", sd))}
    k, s = (json.loads((snap[n] / learn.SNAPSHOT_RECORD).read_text()) for n in ("kept", "skipped"))
    assert set(k) - set(s) == {"resume_format", "resume_sha256"}
    assert set(s) == {"update", "resume_key", "files", "record_sha256"}
    # the kept weights and metrics are the same bytes
    assert {n: ref["sha256"] for n, ref in k["files"].items()} == {n: ref["sha256"] for n, ref in s["files"].items()}
    assert k["resume_key"] == s["resume_key"]
    # The sealed record passes the check for how it was written, and only that.
    assert learn.check_sealed_snapshot_record(snap["kept"], resume_files=True) == k
    assert learn.check_sealed_snapshot_record(snap["skipped"], resume_files=False) == s
    with pytest.raises(ValueError, match="without its resume-file digests"):
        learn.check_sealed_snapshot_record(snap["skipped"], resume_files=True)
    with pytest.raises(ValueError, match="not to write"):
        learn.check_sealed_snapshot_record(snap["kept"], resume_files=False)
    # Training, its record and the seal do not change.
    wk, ws = (torch.load(d / "gen_0001" / "train" / learn.MODEL_FILE, weights_only=False)["model"] for d in (kd, sd))
    assert wk.keys() == ws.keys()
    assert all(torch.equal(wk[n], ws[n]) for n in wk)
    clock = {"wall_seconds", "updates_per_second"}
    assert {a: b for a, b in kept.items() if a not in clock} == {a: b for a, b in skipped.items() if a not in clock}
    mk, ms = (json.loads((d / "gen_0001" / "train" / "manifest.json").read_text()) for d in (kd, sd))
    assert {key: ref["sha256"] for key, ref in mk["outputs"].items()} == \
        {key: ref["sha256"] for key, ref in ms["outputs"].items()}
    assert mk["config"] == ms["config"]


def test_the_net_before_can_be_loaded_before_the_first_update(run: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """``previous_first``, for a learn step beside which others begin to compute then: the same training from the same random state, only the order is another."""
    loads, stamps, told, made = model_loader.load_model_from_checkpoint, learn.stamp, [], {}

    def load(*a: Any, **kw: Any) -> Any:
        told.append("loaded")
        return loads(*a, **kw)

    def stamp(phase: str, **kw: Any) -> None:
        told.append(phase)
        if phase == "updates_started":
            told.append(torch.random.get_rng_state().numpy().tobytes())
        stamps(phase, **kw)

    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", load)
    monkeypatch.setattr(learn, "stamp", stamp)
    for name, first in (("needed", False), ("first", True)):
        told.clear()
        d = _fresh_run(run, name)
        learn.train_generation(run_dir=d, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                               settings=_settings(run, snapshot_updates=(3,), mirror_prob=0.5, weight_average="ema"), previous_first=first)
        assert told.count("loaded") == 2  # and the net that comes out, at the end
        assert (told.index("loaded") < told.index("updates_started")) is first
        manifest = json.loads((d / "gen_0001/train/manifest.json").read_text())
        made[first] = (told[told.index("updates_started") + 1], manifest["config"], {k: ref["sha256"] for k, ref in manifest["outputs"].items()})
    assert made[True] == made[False]


def test_a_killed_phase_without_resume_files_starts_over(run: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    d = _fresh_run(run, "killed")
    s = _settings(run, snapshot_updates=(3,))
    real = _kill_after(monkeypatch, 3)
    with pytest.raises(Killed):
        learn.train_generation(run_dir=d, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                               settings=s, resume_files=False)
    monkeypatch.setattr(learn, "write_snapshot", real)
    snap = d / "gen_0001" / "train" / learn.SNAPSHOTS / "step_3"
    assert sorted(p.name for p in snap.iterdir()) == KEPT
    summary = learn.train_generation(run_dir=d, generation=1, init_checkpoint=run["ckpt"], prev_trainer_checkpoint=None,
                                     settings=s)
    assert summary["resumed_from_snapshot"] is None


def test_an_old_or_damaged_record_is_refused_either_way(tmp_path: Path) -> None:
    d = tmp_path / "step_125"
    d.mkdir()
    record: dict[str, Any] = {"update": 125, "resume_key": "k", "files": {}, "resume_format": "sha256-v1",
                              "resume_sha256": dict.fromkeys(RESUME, "0" * 64)}
    record["record_sha256"] = learn._snapshot_checksum(record)
    (d / learn.SNAPSHOT_RECORD).write_text(json.dumps(record))
    assert learn.check_sealed_snapshot_record(d, resume_files=True) == record
    (d / learn.RESUME_STATE).write_bytes(b"left over")
    with pytest.raises(ValueError, match="after the seal"):
        learn.check_sealed_snapshot_record(d, resume_files=True)
    (d / learn.RESUME_STATE).unlink()
    # Fields no other clause reads (the last two), so only the checksum comparison can see the change.
    for change in ({"update": 126}, {"resume_key": "another"}, {"files": {"model.pt": {"sha256": "1" * 64}}}):
        (d / learn.SNAPSHOT_RECORD).write_text(json.dumps({**record, **change}))
        with pytest.raises(ValueError, match="checksum"):
            learn.check_sealed_snapshot_record(d, resume_files=True)


class _Anything(dict):
    """Any value a stubbed manifest is asked for."""

    def __getitem__(self, key: Any) -> Any:
        return _Anything()

    def __add__(self, other: Any) -> Any:
        return 0

    def __gt__(self, other: Any) -> bool:
        return True

    def __abs__(self) -> int:
        return 0

    __radd__ = __sub__ = __rsub__ = __truediv__ = __rtruediv__ = __add__
    __lt__ = __ge__ = __le__ = __gt__


@pytest.mark.parametrize(("start", "resume_files"), [({}, True), ({"skip_resume_files": False}, True),
                                                      ({"skip_resume_files": True}, False)])
def test_the_generation_check_reads_the_switch_off_the_start_record(start: dict[str, Any], resume_files: bool) -> None:
    """Phase.train_check (the child's and the supervisor's generation check) checks the step-125 record as the run's
    start record says it was written: with its digests for every run that does not hold the switch."""
    seen: list[tuple[Path, dict[str, Any]]] = []
    phase: Any = object.__new__(tpc.Phase)
    phase.line, phase.g, phase.w_wdl, phase.train = "M", 5, 0.25, {"device": "cuda"}
    phase.d = phase.prev = phase.loop = Path("/nonexistent")
    phase.parents, phase.start = _Anything(), {"mult": 0.5, **start}
    phase.old = {"summary": {"holdout_rows": 0, "end_step": 0, "weight_average": {"total_updates": 0}}}
    phase.manifest = lambda stage: {k: _Anything() for k in ("summary", "inputs", "config", "seeds", "outputs")}
    phase.check_rates = lambda *a: None
    with patch.object(tpc, "expect", lambda obj, **w: None), patch.object(tpc, "read", lambda p: _Anything()), \
            patch.object(tpc, "sha", lambda p: "x"), patch.object(tpc, "require", lambda ok, why: None), \
            patch.object(tpc, "check_sealed_snapshot_record", lambda d, **kw: seen.append((d, kw))):
        phase.train_check({"rows": 0, "holdout": 0})
    assert seen == [(Path("/nonexistent/train/snapshots/step_125"), {"resume_files": resume_files})]


def test_the_switch_must_be_a_boolean() -> None:
    assert tpc.skips_resume_files({}) is False
    assert tpc.skips_resume_files({"skip_resume_files": True}) is True
    with pytest.raises(ValueError, match="skip_resume_files"):
        tpc.skips_resume_files({"skip_resume_files": "yes"})


@pytest.mark.parametrize("resume_files", [True, False])
def test_the_child_hands_its_phase_setting_to_the_learn_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_files: bool) -> None:
    got: list[Any] = []
    monkeypatch.setattr(rl_vn_phase, "settings", lambda phase: (SimpleNamespace(collect_procs=1), None))
    monkeypatch.setattr(rl_vn_phase, "_controls", lambda run, label: None)
    monkeypatch.setattr(collect_mod, "collect_generation", lambda **kw: None)
    monkeypatch.setattr(learn, "train_generation", lambda **kw: got.append(kw["resume_files"]))
    d = tmp_path / "gen_0005"
    phase = SimpleNamespace(run=tmp_path, loop=tmp_path, d=d, prev=tmp_path / "gen_0004", g=5, line="M",
                            start={"train_jsonl": "/t", "pause": "/p", "base": 4, "parent": {"lines": {"M": {"train_manifest": "0" * 64}}}},
                            collect_check=dict, resume_files=resume_files, actor=lambda: {"path": "/n"},
                            train_check=lambda games: {"ok": 1}, receipt=lambda gate: {"sealed": 5})
    assert rl_vn_phase.produce(phase, "M-5") == {"ok": 1}  # pyright: ignore[reportArgumentType]
    assert got == [resume_files]
