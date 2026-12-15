"""No GPU, gate probes or imports of model code."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any
import sys
from unittest.mock import patch

import numpy as np
import pytest

from scripts import width_panel as w

PLAN_SHA = "a635074e586dbca4f004d9ec6be89b4831c0249ce4d027720213e14d180f253b"


def _fixture(bad=0, other="split") -> dict[str, Any]:
    slots = []
    for slot in w.plan()["slots"]:
        d = 100 if slot["mode"] == other else 130
        if slot["mode"] == "route":
            d = 100 if slot["block"] < bad and slot["path"] == "odds" else 99
        a = slot["id"] * 200
        slots.append({"id": slot["id"], "start_ns": a, "end_ns": a + d})
    return {"plan_sha": PLAN_SHA, "slots": slots}


def test_width_schedule_and_joint_threshold():
    assert w.digest() == PLAN_SHA
    work = w.plan()
    assert len(work["slots"]) == 192
    assert sum(s["repeats"] * 1536 for s in work["slots"]) == 884736
    for path, expected in [("collect", (3, 4, 768)), ("odds", (5, 7, 774))]:
        calls = [c for wave in work["paths"][path] for c in wave]
        assert sum(c["n"] for c in calls) == 1536
        assert (
            len(calls),
            sum(len(c["chunks"]) for c in calls),
            sum(sum(c["capacity"]) for c in calls),
        ) == expected
    for ctrl in ("split", "concat"):
        assert w.calc(_fixture(2, ctrl))["conditional"] == "FAST_PATH"
        assert w.calc(_fixture(3, ctrl))["conditional"] == "NO_SCREEN_PASS"


def test_width_time_order():
    for bad in ({"id": 0}, {"start_ns": 1}, {"end_ns": 200}, {"end_ns": True}):
        data = _fixture()
        data["slots"][1].update(bad)
        with pytest.raises(ValueError, match="invalid slot"):
            w.calc(data)
    data = _fixture()
    data["slots"].pop()
    with pytest.raises(ValueError, match="shorter"):
        w.calc(data)


def _seal(root):
    paths = sorted(p for p in root.iterdir() if p.name != "SHA256SUMS")
    path = root / "SHA256SUMS"
    path.write_text("".join(f"{w.file_sha(p)}  {p.name}\n" for p in paths))
    return w.file_sha(path)


def test_inputs_only_and_custody(tmp_path):
    # Small substitute cohorts for the file reader. Each NPZ has just two keys.
    (tmp_path / "fit.json").write_text(json.dumps({"beta": [1.0] * 256, "offset": 0.1}))
    (tmp_path / "cut.json").write_text('{"threshold":1.0}')
    for g in range(204, 210):
        (tmp_path / f"selection{g}.json").write_text('{"records":[]}')
        np.savez(tmp_path / f"panel{g}.npz", x=np.array([g]), legal_mask=np.array([1]))
    with patch.object(w, "SEAL", _seal(tmp_path)):
        with patch.object(w, "_blocks", return_value=[("a", "b")] * 2) as records:
            assert len(w.load_inputs(tmp_path)[0]) == 12
            assert [args[0][1].item() for args in records.call_args_list] == list(range(204, 210))
        file = tmp_path / "selection204.json"
        file.write_text("changed")
        with pytest.raises(ValueError, match="changed study file"):
            w.check_study(tmp_path)
    with patch.object(w, "SEAL", _seal(tmp_path)):
        file.rename(tmp_path / "extra")
        file.symlink_to(tmp_path / "extra")
        with pytest.raises(ValueError, match="membership"):
            w.check_study(tmp_path)


def test_width_original_encoded_bytes():
    x = np.broadcast_to(np.float16(1), (3072, 175, 8, 8))
    legal = np.broadcast_to(np.uint8(1), (3072, 1858))
    raw = x[0].tobytes()
    hx = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
    row = {"generation": 204, "x_hash": str(hx), "sha256": hashlib.sha256(raw).hexdigest()}
    with pytest.raises(ValueError, match="selection mismatch"):
        w._blocks(205, x, legal, [row] * 3072)
    first, second = w._blocks(204, x, legal, [row] * 3072)
    for features, mask in first, second:
        assert features.shape == (1536, 175, 8, 8)
        assert features.dtype == np.float32
        assert mask.shape == (1536, 1858)
        assert mask.dtype == np.bool_


def _permit(tmp_path: Path):
    root = tmp_path / "pin"
    bank = tmp_path / "bank"
    pause = bank / "run_VH/loop/PAUSE"
    study = tmp_path / "study"
    for p in (root, study, pause.parent):
        p.mkdir(parents=True)
    script = tmp_path / w.SUPERVISOR
    script.write_bytes(b"fake")
    data: dict[str, Any] = {
        "root": str(root),
        "study": str(study),
        "out": str(tmp_path / "new"),
        "python": sys.executable,
        "revision": "a" * 40,
        "stop_all": str(bank / "STOP_ALL"),
        "pause": str(pause),
        "approved": True,
        "waiters_exited": True,
        "study_sha256": w.SEAL,
        "supervisor_sha256": w.file_sha(script),
        "plan_sha": PLAN_SHA,
        "evidence": {},
    }
    for k, v in [
        ("width", "NOMINATE_TIMING_ONLY"),
        ("VLR", "AUDITED"),
        ("VHD", "AUDITED"),
        ("VCP", "INADMISSIBLE"),
    ]:
        f = tmp_path / k
        f.write_text(k)
        data["evidence"][k] = {"path": str(f), "sha256": w.file_sha(f), "status": v}
    path = tmp_path / "permit.json"
    path.write_text(json.dumps(data))
    return path, w.file_sha(path), script


def test_width_prerequisites(tmp_path):
    argv = _permit(tmp_path)
    with patch.object(os, "environ", {}):
        data = w.authorization(*argv)
        with (
            patch.object(os, "environ", {"CAE_ALLOW_BUSY_GPU": "invalid"}),
            pytest.raises(ValueError, match="override"),
        ):
            w.authorization(*argv)
        for key in ("CAE_BATCH_TRACE", "CAE_BUCKET_HIST", "CAE_ARRIVAL_TRACE", "CAE_NEURAL_WORK",
                    "CUDA_LAUNCH_BLOCKING"):
            with patch.object(os, "environ", {key: "1"}), pytest.raises(ValueError, match="instrumentation"):
                w.authorization(*argv)
        for k in ("stop_all", "pause"):
            marker = Path(data[k])
            marker.symlink_to(tmp_path / "missing")
            with pytest.raises(ValueError, match="marker"):
                w.authorization(*argv)
            marker.unlink()
        (tmp_path / "VLR").write_text("corrupt")
        with pytest.raises(ValueError, match="prerequisite"):
            w.authorization(*argv)
