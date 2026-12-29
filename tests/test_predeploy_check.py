"""scripts/predeploy_check.py: the pre-deploy check stays read-only and says
what a restart onto the deploy checkout would do.

The decision helpers are tested without torch. The probes that import the
package (launch, holdout, PID state, shared-memory attach, bank freshness) run
in the same process here, against synthetic checkpoints in tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

import pytest

from scripts import predeploy_check as pc
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parent.parent


# --- holdout decision (#1950) -------------------------------------------------


@pytest.mark.parametrize(
    ("meta", "exists", "rows", "problem", "status"),
    [
        ({"holdout_rows_saved": 5, "holdout_sha256": "x"}, True, 5, None, pc.PASS),
        # A row count with no digest: written before #1950 added the digest.
        ({"holdout_rows_saved": 5}, True, 5, None, pc.PASS),
        ({"holdout_rows_saved": 5, "holdout_sha256": "x"}, False, None, None, pc.FAIL),
        (
            {"holdout_rows_saved": 5, "holdout_sha256": "x"},
            True,
            None,
            "SHA-256 mismatch",
            pc.FAIL,
        ),
        ({"holdout_rows_saved": 0}, False, None, None, pc.PASS),
        ({"holdout_rows_saved": 0, "holdout_sha256": "x"}, True, None, None, pc.FAIL),
        ({"holdout_rows_saved": "5"}, True, 5, None, pc.FAIL),
        ({"holdout_rows_saved": -1}, True, 5, None, pc.FAIL),
        # A digest with no row count: the resume reads the count as 0 and refuses.
        ({"holdout_sha256": "x"}, True, 5, None, pc.FAIL),
        ({"holdout_sha256": "x"}, False, None, None, pc.FAIL),
        # Written before #1950: the launch would not refuse, so an unusable
        # file is reported as a FAIL here, a missing one as a WARN.
        ({}, True, 7, None, pc.PASS),
        ({}, True, None, "BadZipFile", pc.FAIL),
        ({}, False, None, None, pc.WARN),
        (None, True, 7, None, pc.PASS),
    ],
)
def test_classify_holdout(meta, exists, rows, problem, status):
    r = pc.classify_holdout(meta=meta, file_exists=exists, rows=rows, problem=problem)
    assert r.status == status, r.summary
    assert r.name == "holdout"


def test_holdout_pass_names_a_sha256_only_when_one_was_recorded():
    with_digest = pc.classify_holdout(
        meta={"holdout_rows_saved": 5, "holdout_sha256": "x"},
        file_exists=True,
        rows=5,
        problem=None,
    )
    assert "SHA-256" in with_digest.summary
    count_only = pc.classify_holdout(
        meta={"holdout_rows_saved": 5}, file_exists=True, rows=5, problem=None
    )
    assert count_only.status == pc.PASS
    assert "no SHA-256 recorded" in count_only.summary
    assert "against the recorded SHA-256" not in count_only.summary


def test_legacy_unusable_holdout_says_the_launch_would_not_refuse():
    r = pc.classify_holdout(meta={}, file_exists=True, rows=None, problem="x")
    assert "would NOT refuse" in r.summary


@pytest.mark.parametrize("meta", [{"holdout_rows_saved": 5, "holdout_sha256": "x"}, {}])
def test_rows_the_refill_discards_are_a_warning_with_the_generation_advance(meta):
    """The resume verifies a marked holdout against the checkpoint's encoding,
    but load_holdout_rows compares it with the run's and drops it: the restart
    succeeds with an empty holdout and the next generation."""
    meta = {**meta, "holdout_frozen": True, "holdout_generation": 3}
    r = pc.classify_holdout(
        meta=meta, file_exists=True, rows=5, problem=None, discard="146 vs 175 planes"
    )
    assert r.status == pc.WARN
    assert "discards" in r.summary
    assert "restored_rows=0 frozen=False generation=4" in r.summary


@pytest.mark.parametrize(
    ("meta", "exists", "rows", "freeze_off", "logged"),
    [
        # Rows come back: frozen and generation are kept (unfrozen when the config is off).
        (
            {"holdout_rows_saved": 5, "holdout_frozen": True, "holdout_generation": 2},
            True,
            5,
            False,
            "restored_rows=5 frozen=True generation=2",
        ),
        (
            {"holdout_rows_saved": 5, "holdout_frozen": True, "holdout_generation": 2},
            True,
            5,
            True,
            "restored_rows=5 frozen=False generation=2",
        ),
        (
            {"holdout_frozen": True, "holdout_generation": 2},
            True,
            5,
            False,
            "restored_rows=5 frozen=True generation=2",
        ),
        # No rows come back: both the recorded-empty and the missing older file
        # advance the generation the same way.
        (
            {"holdout_rows_saved": 0, "holdout_generation": 2},
            False,
            None,
            False,
            "restored_rows=0 frozen=False generation=3",
        ),
        (
            {"holdout_generation": 2},
            False,
            None,
            False,
            "restored_rows=0 frozen=False generation=3",
        ),
    ],
)
def test_holdout_predicts_the_restart_log_line(meta, exists, rows, freeze_off, logged):
    r = pc.classify_holdout(
        meta=meta, file_exists=exists, rows=rows, problem=None, freeze_off=freeze_off
    )
    assert logged in r.summary, r.summary


def test_holdout_digest_without_row_count_names_the_refusal():
    r = pc.classify_holdout(
        meta={"holdout_sha256": "x"}, file_exists=True, rows=5, problem=None
    )
    assert "no holdout_rows_saved" in r.summary


@pytest.mark.parametrize(
    ("capacity", "logged"),
    [
        (3, "restored_rows=3 frozen=True generation=2"),
        (5, "restored_rows=5 frozen=True generation=2"),
        (50_000, "restored_rows=5 frozen=True generation=2"),
        # Nothing fits: no rows come back, so it unfreezes and advances.
        (0, "restored_rows=0 frozen=False generation=3"),
    ],
)
def test_holdout_prediction_is_capped_at_the_capacity(capacity, logged):
    """add_many_arrays keeps only the newest holdout_capacity rows."""
    r = pc.classify_holdout(
        meta={"holdout_rows_saved": 5, "holdout_frozen": True, "holdout_generation": 2},
        file_exists=True,
        rows=5,
        problem=None,
        holdout_capacity=capacity,
    )
    assert r.status == pc.PASS
    assert logged in r.summary, r.summary
    assert ("keeps the newest" in r.summary) == (capacity < 5)


@pytest.mark.parametrize(
    ("raw", "logged"),
    [
        ("2", "restored_rows=5 frozen=False generation=2"),
        (2.9, "restored_rows=5 frozen=False generation=2"),
        (True, "restored_rows=5 frozen=False generation=1"),
    ],
)
def test_holdout_generation_goes_through_int_as_the_resume_does(raw, logged):
    r = pc.classify_holdout(
        meta={"holdout_rows_saved": 5, "holdout_generation": raw},
        file_exists=True,
        rows=5,
        problem=None,
    )
    assert r.status == pc.PASS
    assert logged in r.summary, r.summary


@pytest.mark.parametrize("raw", ["x", None, [1], float("nan"), float("inf")])
def test_holdout_generation_int_rejects_is_a_crash(raw):
    for meta, exists, rows in (
        ({"holdout_rows_saved": 5, "holdout_generation": raw}, True, 5),
        ({"holdout_generation": raw}, False, None),
    ):
        r = pc.classify_holdout(meta=meta, file_exists=exists, rows=rows, problem=None)
        assert r.status == pc.FAIL
        assert "crashes" in r.summary
    # A refusal that comes first keeps its own reason.
    r = pc.classify_holdout(
        meta={"holdout_rows_saved": 5, "holdout_generation": raw},
        file_exists=False,
        rows=None,
        problem=None,
    )
    assert "holdout.npz is missing" in r.summary


# --- overrides must be the file the restart reads ---------------------------


def test_override_must_be_the_file_the_restart_reads(tmp_path):
    a = tmp_path / "ckpt_trainer.pt"
    a.write_bytes(b"weights-a")
    assert pc.override_mismatch(a, a) is None
    link = tmp_path / "link.pt"
    link.symlink_to(a)
    assert pc.override_mismatch(a, link) is None
    copy = tmp_path / "copy.pt"
    copy.write_bytes(b"weights-a")
    assert pc.override_mismatch(a, copy) is None  # same bytes
    other = tmp_path / "other.pt"
    other.write_bytes(b"weights-b")
    why = pc.override_mismatch(a, other)
    assert why is not None
    assert "SHA-256" in why
    longer = tmp_path / "longer.pt"
    longer.write_bytes(b"weights-a2")
    why = pc.override_mismatch(a, longer)
    assert why is not None
    assert "size" in why


# --- strict resume exit statuses ---------------------------------------------


@pytest.mark.parametrize(
    ("code", "out", "status"),
    [
        (0, "startup_source=checkpoint step=1\n", pc.PASS),
        (
            0,
            "startup_source=checkpoint\nWARNING: no recorded replay shard survives\n",
            pc.WARN,
        ),
        (3, "REFUSED (RuntimeError): x\n", pc.FAIL),
        (4, "replay refused\n", pc.FAIL),
        (1, "Traceback\n", pc.FAIL),
        (2, "usage\n", pc.FAIL),
        # A warning far above the last lines still counts.
        (
            0,
            "WARNING:chess_anti_engine.x:old checkpoint\n" + "line\n" * 30,
            pc.WARN,
        ),
    ],
)
def test_classify_strict_resume(code, out, status):
    assert pc.classify_strict_resume(code, out).status == status


def test_strict_resume_cpu_resume_note_is_kept_but_does_not_warn():
    note = (
        "[trial] WARNING: resume from /c: CPU resume -- torch's CPU generator was "
        "restored; the recorded CUDA generator states were skipped (no CUDA here; "
        "they drive nothing on CPU)"
    )
    out = note + "\nWARNING:chess_anti_engine.tune.trainable_init:" + note + "\n"
    r = pc.classify_strict_resume(0, out + "line\n" * 30)
    assert r.status == pc.PASS
    assert "warning" not in r.summary
    assert r.details[:2] == [
        note,
        "WARNING:chess_anti_engine.tune.trainable_init:" + note,
    ]
    # Any other warning beside it still warns, and is the one counted.
    r = pc.classify_strict_resume(0, out + "WARNING: other\n" + "line\n" * 30)
    assert r.status == pc.WARN
    assert "(1 warning line(s))" in r.summary


def test_strict_resume_keeps_an_early_warning_in_the_details():
    r = pc.classify_strict_resume(0, "WARNING: early\n" + "ok\n" * 30)
    assert r.details[0] == "WARNING: early"


# --- realized-config diff -----------------------------------------------------


def test_diff_realized_lists_changed_and_one_sided_keys_with_values():
    lines = pc.diff_realized({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 4})
    assert lines == [
        "b: live=2 -> deploy=5",
        "d: only the deploy realizes it (=4)",
        "c: only live code realizes it (=3)",
    ]
    assert pc.diff_realized({"a": 1}, {"a": 1}) == []


def test_diff_realized_leaves_out_run_specific_keys_and_matches_nan():
    live = {
        "work_dir": "/a",
        "_yaml_config_path": "/a.yaml",
        "device": "cpu",
        "x": float("nan"),
    }
    deploy = {
        "work_dir": "/b",
        "_yaml_config_path": "/b.yaml",
        "device": "cuda",
        "x": float("nan"),
    }
    assert pc.diff_realized(live, deploy) == []


def test_diff_realized_caps_its_listing():
    live = {f"k{i}": i for i in range(40)}
    deploy = {f"k{i}": i + 1 for i in range(40)}
    lines = pc.diff_realized(live, deploy, limit=5)
    assert len(lines) == 6
    assert lines[-1] == "... and 35 more"


def test_layer_diff_shows_a_changed_default_the_yaml_never_sets():
    # The 12-03 audit's case: the yaml does not set syzygy_outcome_mode, so it
    # is absent from the flattened yaml on both sides, but the TrialConfig
    # default changed, and a deploy-only key appears in the base config.
    live = {
        "base_config": {"lr": 3e-4},
        "trial_config": {"lr": 3e-4, "syzygy_outcome_mode": "theoretical_wdl"},
        "trainer_kwargs": {"lr": 3e-4},
        "errors": {},
    }
    deploy = {
        "base_config": {"lr": 3e-4, "syzygy_outcome_mode": "rule50_v1"},
        "trial_config": {"lr": 3e-4, "syzygy_outcome_mode": "rule50_v1"},
        "trainer_kwargs": {"lr": 3e-4},
        "errors": {},
    }
    lines, problems = pc.diff_realized_layers(live, deploy)
    assert problems == []
    assert lines == [
        '[base config] syzygy_outcome_mode: only the deploy realizes it (="rule50_v1")',
        '[TrialConfig] syzygy_outcome_mode: live="theoretical_wdl" -> deploy="rule50_v1"',
    ]
    r = pc._config_diff({"results": [], "realized": live}, "", {"realized": deploy})
    assert r.status == pc.WARN
    assert "differently on live code and on this checkout" in r.summary
    # The --resume caveat: a saved key the YAML does not set keeps its value.
    assert r.details == [*lines, pc.RESUME_DEFAULTS_CAVEAT]
    assert "--resume" in r.details[-1]


def test_layer_diff_reports_a_layer_one_side_cannot_build():
    live = {
        "base_config": {},
        "trainer_kwargs": {},
        "errors": {"trial_config": "ValueError: x"},
    }
    deploy = {"base_config": {}, "trial_config": {}, "trainer_kwargs": {}, "errors": {}}
    lines, problems = pc.diff_realized_layers(live, deploy)
    assert lines == []
    assert problems == ["TrialConfig: live code could not realize it (ValueError: x)"]


def test_config_diff_outcomes():
    same = {
        "base_config": {"a": 1},
        "trial_config": {},
        "trainer_kwargs": {},
        "errors": {},
    }
    assert (
        pc._config_diff(
            {"results": [], "realized": same}, "", {"realized": same}
        ).status
        == pc.PASS
    )
    refused = {
        "results": [{"status": pc.FAIL, "name": "config-launch", "summary": "no"}]
    }
    r = pc._config_diff(refused, "", {"realized": same})
    assert r.status == pc.WARN
    assert "could not realize" in r.summary
    assert r.details == ["no"]
    assert pc._config_diff(None, "boom", {"realized": same}).status == pc.SKIP
    assert pc._config_diff(refused, "", {"results": []}).status == pc.SKIP


def test_realized_values_travel_as_json():
    from dataclasses import dataclass

    @dataclass
    class Params:
        a: tuple = (1, 2)

    value = {"p": Params(), "s": {3, 1}, "path": Path("/x"), "o": object}
    got = pc._jsonable(value)
    assert got["p"] == {"a": [1, 2]}
    assert got["s"] == [1, 3]
    assert got["path"] == "/x"
    assert isinstance(got["o"], str)
    json.dumps(got)


def test_launch_argv_resumes_into_a_temporary_work_dir():
    argv = pc.launch_argv("/tmp/c.yaml", "/tmp/w")
    assert argv[1:] == [
        "--config",
        "/tmp/c.yaml",
        "--mode",
        "tune",
        "--resume",
        "--work-dir",
        "/tmp/w",
    ]


# --- AOT package metadata (#1949) --------------------------------------------


def _pt2(path: Path, payload: bytes) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "pkg/data/aotinductor/model/model.so", b"\0" * 5000 + payload + b"\0" * 10
        )
    return path


def test_aot_scan_finds_the_shape_key_compressed_or_split(tmp_path):
    assert pc.scan_aot_package(_pt2(tmp_path / "new.pt2", pc.AOT_SHAPES_KEY)) is True
    assert pc.scan_aot_package(_pt2(tmp_path / "old.pt2", b"other")) is False
    (tmp_path / "bad.pt2").write_bytes(b"not a zip")
    assert pc.scan_aot_package(tmp_path / "bad.pt2") is None


def test_aot_scan_finds_a_key_across_a_read_boundary(tmp_path):
    path = tmp_path / "edge.pt2"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("m.so", b"\0" * ((1 << 20) - 5) + pc.AOT_SHAPES_KEY)
    assert pc.scan_aot_package(path) is True


def test_check_aot_dir(tmp_path):
    assert pc.check_aot_dir("", tmp_path).status == pc.SKIP
    unknown = pc.check_aot_dir(None, tmp_path)
    assert unknown.status == pc.SKIP
    assert "not known" in unknown.summary
    (tmp_path / "aot").mkdir()
    assert pc.check_aot_dir("aot", tmp_path).status == pc.FAIL  # on, but no packages
    # A .pt2 that load_aot_packages would not load does not count.
    _pt2(tmp_path / "aot" / "other.pt2", pc.AOT_SHAPES_KEY)
    assert pc.check_aot_dir("aot", tmp_path).status == pc.FAIL
    _pt2(tmp_path / "aot" / "chess_b1.pt2", pc.AOT_SHAPES_KEY)
    assert pc.check_aot_dir("aot", tmp_path).status == pc.PASS
    _pt2(tmp_path / "aot" / "chess_b2.pt2", b"legacy")
    r = pc.check_aot_dir(str(tmp_path / "aot"), Path("/nonexistent"))
    assert r.status == pc.WARN
    assert r.details == ["chess_b2.pt2"]


@pytest.mark.parametrize(
    "exc",
    [
        zlib.error("invalid stored block lengths"),
        NotImplementedError("That compression method is not supported"),
        RuntimeError("File is encrypted, password required for extraction"),
    ],
)
def test_aot_scan_treats_an_undecodable_member_as_unreadable(
    tmp_path, monkeypatch, exc
):
    path = _pt2(tmp_path / "pkg.pt2", b"other")

    def boom(*_a, **_k):
        raise exc

    monkeypatch.setattr(zipfile.ZipFile, "open", boom)
    assert pc.scan_aot_package(path) is None
    (tmp_path / "aot").mkdir()
    shutil.copy(path, tmp_path / "aot" / "chess_b1.pt2")
    assert pc.check_aot_dir("aot", tmp_path).status == pc.FAIL


def test_aot_scan_reads_a_corrupt_deflate_stream_as_unreadable(tmp_path):
    path = tmp_path / "pkg.pt2"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("m.so", os.urandom(4000) * 4)
    data = bytearray(path.read_bytes())
    start = 30 + len("m.so")  # the first local header, then the deflate stream
    data[start : start + 64] = b"\xff" * 64
    path.write_bytes(bytes(data))
    assert pc.scan_aot_package(path) is None


def test_broker_aot_dir_is_skipped_when_the_broker_is_off(tmp_path):
    inference, worker = (k for k, _ in pc.AOT_DIR_KEYS)
    # An empty broker dir would FAIL with the broker on or unknown ...
    (tmp_path / "aot").mkdir()
    for enabled in (True, None):
        (r,) = pc.check_aot_dirs(
            {inference: "aot", worker: ""},
            tmp_path,
            worker_threaded=False,
            broker_enabled=enabled,
        )
        assert r.status == pc.FAIL
    # ... but only the broker reads it, so with the broker off it is unused.
    (r,) = pc.check_aot_dirs(
        {inference: "aot", worker: ""},
        tmp_path,
        worker_threaded=False,
        broker_enabled=False,
    )
    assert r.status == pc.SKIP
    assert "distributed_inference_broker_enabled is off" in r.summary
    # The worker route is still checked.
    (tmp_path / "waot").mkdir()
    got = pc.check_aot_dirs(
        {inference: "aot", worker: "waot"},
        tmp_path,
        worker_threaded=False,
        broker_enabled=False,
    )
    assert [r.status for r in got] == [pc.SKIP, pc.FAIL]


def test_check_aot_dirs_covers_the_worker_route(tmp_path):
    inference, worker = (k for k, _ in pc.AOT_DIR_KEYS)
    (off,) = pc.check_aot_dirs(
        {inference: "", worker: ""}, tmp_path, worker_threaded=False
    )
    assert off.status == pc.SKIP
    assert worker in off.summary
    (unknown,) = pc.check_aot_dirs(None, tmp_path, worker_threaded=False)
    assert "not known" in unknown.summary
    # Only the worker route on, and its folder is empty: the workers refuse.
    (tmp_path / "waot").mkdir()
    (r,) = pc.check_aot_dirs(
        {inference: "", worker: "waot"}, tmp_path, worker_threaded=False
    )
    assert r.status == pc.FAIL
    assert worker in r.summary
    assert "workers" in r.summary
    # Threaded workers ignore it (distributed_runtime drops it).
    (r,) = pc.check_aot_dirs(
        {inference: "", worker: "waot"}, tmp_path, worker_threaded=True
    )
    assert r.status == pc.SKIP
    # Both routes on: one line each.
    _pt2(tmp_path / "waot" / "chess_b1.pt2", pc.AOT_SHAPES_KEY)
    (tmp_path / "aot").mkdir()
    _pt2(tmp_path / "aot" / "chess_b1.pt2", b"legacy")
    got = pc.check_aot_dirs(
        {inference: "aot", worker: "waot"}, tmp_path, worker_threaded=False
    )
    assert [r.status for r in got] == [pc.WARN, pc.PASS]
    # With the broker on, workers infer through broker slots and build no
    # local evaluator, so their AOT folder is not read.
    got = pc.check_aot_dirs(
        {inference: "aot", worker: "waot"},
        tmp_path,
        worker_threaded=False,
        broker_enabled=True,
    )
    assert [r.status for r in got] == [pc.WARN, pc.SKIP]
    assert "distributed_inference_broker_enabled is on" in got[1].summary


def test_processes_lists_one_whose_cwd_cannot_be_read(tmp_path):
    def fake(pid: str, cmd: bytes, cwd: Path | None) -> None:
        d = tmp_path / pid
        d.mkdir()
        (d / "cmdline").write_bytes(cmd)
        if cwd is not None:
            (d / "cwd").symlink_to(cwd)

    fake("101", b"python\0-m\0chess_anti_engine.run\0", Path("/srv/live"))
    fake("102", b"python\0-m\0chess_anti_engine.worker\0", None)  # cwd unreadable
    fake("103", b"bash\0other.sh\0", Path("/x"))
    (tmp_path / "self").mkdir()
    r = pc.check_processes(tmp_path)
    assert r.status == pc.INFO
    assert r.details == [
        "pid 101 chess_anti_engine.run cwd=/srv/live",
        "pid 102 chess_anti_engine.worker cwd=?",
    ]
    assert pc.check_processes(tmp_path / "none").status == pc.SKIP


# --- read-only plumbing ---------------------------------------------------------


def _tree_state(root: Path) -> dict[str, tuple[int, int, bytes]]:
    return {
        str(p.relative_to(root)): (
            p.stat().st_size,
            p.stat().st_mtime_ns,
            p.read_bytes(),
        )
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_scratch_checkpoint_copies_sidecars_and_links_the_rest(tmp_path):
    src = tmp_path / "checkpoint_000001"
    src.mkdir()
    (src / "trial_meta.json").write_text('{"holdout_rows_saved": 0}')
    (src / "pid_state.json").write_text("{}")
    (src / "trainer.pt").write_bytes(b"weights")
    (src / "holdout.npz").write_bytes(b"rows")
    elsewhere = tmp_path / "archive_trainer.pt"
    elsewhere.write_bytes(b"archived weights")
    before = _tree_state(src)

    dest = tmp_path / "scratch"
    notes = pc.build_scratch_checkpoint(
        src, dest, trainer_pt=elsewhere, holdout_npz=None
    )

    assert not (dest / "trial_meta.json").is_symlink()
    assert (dest / "trial_meta.json").read_text() == '{"holdout_rows_saved": 0}'
    assert (dest / "holdout.npz").is_symlink()
    assert (dest / "trainer.pt").resolve() == elsewhere.resolve()
    assert notes == [f"trainer.pt from {elsewhere}"]
    # Writing through the scratch folder's copies cannot reach the source.
    (dest / "trial_meta.json").write_text("{}")
    assert _tree_state(src) == before


def test_live_checkout_is_refused_before_anything_runs(tmp_path, capsys):
    rc = pc.main(
        [
            "--config",
            str(REPO / "configs" / "pbt2_small.yaml"),
            "--deploy-dir",
            str(tmp_path),
            "--live-dir",
            str(tmp_path),
        ]
    )
    assert rc == 1
    assert "is the live checkout" in capsys.readouterr().out


def test_live_refusal_writes_no_bytecode_into_the_checkout(tmp_path):
    """Run from a checkout on an ops/live-* branch, the check refuses it and
    leaves no __pycache__ behind (the helper it loads would otherwise write one)."""
    live = tmp_path / "live"
    (live / "scripts").mkdir(parents=True)
    for name in ("predeploy_check.py", "check_c_extensions_fresh.py"):
        shutil.copy2(REPO / "scripts" / name, live / "scripts" / name)
    (live / ".git").mkdir()
    (live / ".git" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
    yaml = tmp_path / "c.yaml"
    yaml.write_text("{}")
    # Without PYTHONDONTWRITEBYTECODE, so only the script's own setting keeps
    # bytecode out of the checkout.
    env = gpu_free_env(
        {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(live / "scripts" / "predeploy_check.py"),
            "--config",
            str(yaml),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "is the live checkout" in proc.stdout
    assert not list(live.rglob("__pycache__"))
    assert not list(live.rglob("*.pyc"))


def test_ops_live_branch_counts_as_live(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
    assert pc.is_live_checkout(tmp_path, None) is True


def test_checkout_fails_when_the_live_test_helper_is_missing_or_broken(
    tmp_path, monkeypatch
):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    monkeypatch.setattr(pc, "THIS_FILE", scripts / "predeploy_check.py")
    (r,) = pc.check_checkout(tmp_path, None)  # no check_c_extensions_fresh.py
    assert r.status == pc.FAIL
    assert "not a usable main checkout" in r.summary
    assert "check_c_extensions_fresh.py" in r.details[0]
    (scripts / "check_c_extensions_fresh.py").write_text(
        "raise ImportError('broken')\n"
    )
    (r,) = pc.check_checkout(tmp_path, None)
    assert r.status == pc.FAIL
    assert "broken" in r.details[0]
    assert "_predeploy_ext_fresh" not in sys.modules


def test_arguments_are_checked(tmp_path):
    with pytest.raises(SystemExit) as exc:
        pc.main([])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        pc.main(["--config", str(tmp_path / "missing.yaml")])
    assert exc.value.code == 2
    yaml = tmp_path / "c.yaml"
    yaml.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        pc.main(["--config", str(yaml), "--holdout-npz", str(yaml)])
    assert exc.value.code == 2
    # A file where a folder belongs, and a folder where a file belongs, are
    # argument errors, not tracebacks later.
    for flag in (
        "--checkpoint-dir",
        "--replay-dir",
        "--live-dir",
        "--deploy-dir",
        "--bank-dir",
    ):
        with pytest.raises(SystemExit) as exc:
            pc.main(["--config", str(yaml), flag, str(yaml)])
        assert exc.value.code == 2, flag
    with pytest.raises(SystemExit) as exc:
        pc.main(["--config", str(tmp_path)])
    assert exc.value.code == 2
    for flag in ("--trainer-pt", "--holdout-npz"):
        with pytest.raises(SystemExit) as exc:
            pc.main(
                [
                    "--config",
                    str(yaml),
                    "--checkpoint-dir",
                    str(tmp_path),
                    flag,
                    str(tmp_path),
                ]
            )
        assert exc.value.code == 2, flag


def test_scratch_copy_failure_is_a_strict_resume_failure(tmp_path):
    import argparse

    src = tmp_path / "checkpoint_000001"
    src.mkdir()
    (src / "trial_meta.json").write_text("{}")
    blocker = tmp_path / "scratch"
    blocker.write_text("a file where the scratch folder goes")
    args = argparse.Namespace(
        checkpoint_dir=src, trainer_pt=None, holdout_npz=None, replay_dir=None
    )
    r = pc._strict_resume(
        pc.Runner("python3", REPO), args, REPO, blocker, tmp_path / "c.yaml"
    )
    assert r.status == pc.FAIL
    assert r.name == "strict-resume"
    assert "scratch copy" in r.summary


def test_probe_failure_carries_the_probe_output():
    payload = {
        "results": [{"status": pc.FAIL, "name": "config-launch", "summary": "exit 2"}]
    }
    out = (
        "usage: run.py [-h]\nrun.py: error: unrecognized arguments: --bogus\n"
        f"{pc.RESULT_MARKER}{json.dumps(payload)}\n"
    )
    (r,) = pc._probe_results(payload, out, "config-launch")
    assert any("unrecognized arguments" in d for d in r.details)
    assert not any(pc.RESULT_MARKER in d for d in r.details)
    passed = {"results": [{"status": pc.PASS, "name": "x", "summary": "ok"}]}
    (r,) = pc._probe_results(passed, "noise\n", "x")
    assert r.details == []


def test_child_environment_hides_the_gpu_and_stays_off_the_cpu():
    runner = pc.Runner("python3", REPO)
    env = runner.env(REPO)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPATH"] == str(REPO)
    if os.path.exists("/usr/bin/nice") or os.path.exists("/bin/nice"):
        assert runner.cmd(["x"])[:3] == ["nice", "-n", "19"]


def test_report_exit_status(capsys):
    assert (
        pc._report(
            [pc.Result(pc.PASS, "a", "ok"), pc.Result(pc.WARN, "b", "hm")], ["watch"]
        )
        == 0
    )
    assert pc._report([pc.Result(pc.FAIL, "a", "no")], []) == 1
    out = capsys.readouterr().out
    assert "NOT READY" in out
    assert "1. watch" in out


def test_manual_checklist_keeps_generic_items_and_gates_pr_items():
    generic = ("Restart order", "holdout init", "/proc/<pid>/maps")
    # Unknown deploy contents: every PR item, labelled as conditional.
    items = pc.manual_checklist(True)
    assert all(any(g in i for i in items) for g in generic)
    for pr in pc.PR_WATCH_ITEMS:
        assert any(i.startswith(f"If this deploy includes #{pr}:") for i in items)
    # Known: only the PRs the deploy adds, without the label.
    included = {pr: pr == 1954 for pr in pc.PR_WATCH_ITEMS}
    items = pc.manual_checklist(True, included)
    assert [i for i in items if "#" in i] == [pc.PR_WATCH_ITEMS[1954]]
    assert all(any(g in i for i in items) for g in generic)
    # Broker off: the back-off item says it does not apply.
    items = pc.manual_checklist(False, {1949: True})
    assert any("#1949" in i and "does not apply" in i for i in items)


def test_throughput_item_names_the_line_the_workers_log():
    """worker.py logs 'broker client stats' as a broker client and
    'dispatcher live stats' only from its own ThreadedDispatcher."""

    def throughput(*args, **kw):
        (item,) = [i for i in pc.manual_checklist(*args, **kw) if "throughput" in i]
        return item

    on = throughput(True, {})
    assert "broker client stats" in on
    assert "pos_s" in on
    assert "roundtrip_ms" in on
    assert "dispatcher live stats" not in on
    off = throughput(False, {}, worker_threaded=True)
    assert "dispatcher live stats" in off
    assert "leaf_per_s" in off
    assert "broker client stats" not in off
    neither = throughput(False, {}, worker_threaded=False)
    assert "stats'" not in neither
    assert "positions per iteration" in neither
    unknown = throughput(None, {})
    assert "broker client stats" in unknown
    assert "dispatcher live stats" in unknown
    # The #1949 item reads the broker client's fields, which a broker client logs.
    assert "broker client stats" in pc.PR_WATCH_ITEMS[1949]
    assert "leaf_per_s" not in pc.PR_WATCH_ITEMS[1949]


def test_watch_items_name_fields_the_worker_logs():
    source = (REPO / "chess_anti_engine" / "worker.py").read_text(encoding="utf-8")
    for line, fields in (
        (
            "broker client stats:",
            ("pos_s=", "complete_pos_s=", "wait_ms=", "roundtrip_ms="),
        ),
        ("dispatcher live stats:", ("leaf_per_s=", "complete_pos_s=", "avg_wait_ms=")),
    ):
        at = source.index(line)
        fmt = source[at : at + 1200]  # the format string that starts there
        for f in fields:
            assert f in fmt, (line, f)


def test_pr_inclusion_without_a_live_revision_is_unknown(tmp_path):
    assert set(pc.pr_inclusion(tmp_path, None).values()) == {None}


def test_pr_inclusion_reads_merge_commits(tmp_path):
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("needs git")

    def git(*args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "Merge pull request #1947 from a/b")
    live = git("rev-parse", "HEAD")
    git("commit", "-q", "--allow-empty", "-m", "Merge pull request #1954 from a/c")
    got = pc.pr_inclusion(tmp_path, live)
    assert got[1947] is False  # live already has it
    assert got[1954] is True  # the deploy adds it
    assert got[1951] is False  # not on this checkout at all


def test_live_only_commits_warn(tmp_path):
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("needs git")
    deploy, live = tmp_path / "deploy", tmp_path / "live"

    def git(repo, *args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    deploy.mkdir()
    git(deploy, "init", "-q")
    git(deploy, "commit", "-q", "--allow-empty", "-m", "base")
    git(deploy, "checkout", "-q", "-b", "hotfix")
    git(deploy, "commit", "-q", "--allow-empty", "-m", "urgent live fix")
    git(deploy, "checkout", "-q", "-")
    git(deploy, "commit", "-q", "--allow-empty", "-m", "main work")
    subprocess.run(
        ["git", "clone", "-q", "--shared", "-b", "hotfix", str(deploy), str(live)],
        check=True,
        capture_output=True,
    )
    got = {r.name: r for r in pc.check_checkout(deploy, live)}
    assert got["live-only-commits"].status == pc.WARN
    assert any("urgent live fix" in d for d in got["live-only-commits"].details)


def test_git_reads_take_no_optional_locks(monkeypatch, tmp_path):
    seen = []

    def fake_run(cmd, **_kw):
        seen.append(cmd)
        raise OSError("no git")

    monkeypatch.setattr(pc.subprocess, "run", fake_run)
    assert pc._git(tmp_path, "status") is None
    assert seen[0][:2] == ["git", "--no-optional-locks"]


def test_extension_gate_that_cannot_run_is_a_failure(monkeypatch):
    runner = pc.Runner("python3", REPO)

    def timeout(*_a, **_kw):
        raise pc.subprocess.TimeoutExpired("x", 600)

    monkeypatch.setattr(runner, "run", timeout)
    assert pc.check_extensions(runner).status == pc.FAIL

    def missing(*_a, **_kw):
        raise OSError("no interpreter")

    monkeypatch.setattr(runner, "run", missing)
    r = pc.check_extensions(runner)
    assert r.status == pc.FAIL
    assert "could not start" in r.summary


# --- probes that import the package -------------------------------------------


def _payload(capsys, name: str, *argv: str) -> dict:
    pc.main(["--probe", name, "--code-root", str(REPO), *argv])
    line = next(
        l
        for l in capsys.readouterr().out.splitlines()
        if l.startswith(pc.RESULT_MARKER)
    )
    return json.loads(line[len(pc.RESULT_MARKER) :])


def _probe(capsys, name: str, *argv: str) -> list[pc.Result]:
    return [pc.Result.from_dict(d) for d in _payload(capsys, name, *argv)["results"]]


@pytest.fixture
def launch_env(monkeypatch):
    """run.main() changes process-wide torch flags and one environment
    variable; restore them after an in-process launch probe."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    monkeypatch.setattr(
        torch.backends.cuda.matmul,
        "allow_tf32",
        torch.backends.cuda.matmul.allow_tf32,
    )
    monkeypatch.setattr(
        torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32
    )


def _checkpoint_args(tmp_path: Path, ckpt: Path, *extra: str) -> list[str]:
    return [
        "--yaml-copy",
        str(REPO / "configs" / "pbt2_small.yaml"),
        "--work-dir",
        str(tmp_path / "work"),
        "--checkpoint-dir",
        str(ckpt),
        *extra,
    ]


@pytest.mark.usefixtures("launch_env")
def test_launch_probe_accepts_the_production_template(tmp_path, capsys):
    import chess_anti_engine.tune.harness as harness

    real = harness.run_tune
    payload = _payload(
        capsys,
        "launch",
        "--yaml-copy",
        str(REPO / "configs" / "pbt2_small.yaml"),
        "--work-dir",
        str(tmp_path / "work"),
    )
    got = _by_name([pc.Result.from_dict(d) for d in payload["results"]])
    assert got["config-launch"].status == pc.PASS, got["config-launch"].summary
    assert "config-dead-keys" not in got  # retired keys warn in the loader, never fail
    realized = payload["realized"]
    assert realized["errors"] == {}
    assert set(realized) >= {"base_config", "trial_config", "trainer_kwargs"}
    # The capture used the temporary work dir, never the yaml's own.
    assert realized["base_config"]["work_dir"] == str(tmp_path / "work" / "tune")
    assert harness.run_tune is real
    assert not (tmp_path / "work").exists()
    # Ray was blocked during the probe and the block is lifted afterwards.
    assert sys.modules.get("ray", "absent") is not None


def _write_checkpoint(
    ckpt: Path,
    *,
    rows: int,
    marked: bool,
    pid: dict | None = None,
    encoding: str | None = None,
) -> None:
    np = pytest.importorskip("numpy")
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.moves.encode import policy_size_for_encoding
    from chess_anti_engine.replay.buffer import ArrayReplayBuffer
    from chess_anti_engine.tune.holdout_state import save_holdout_rows
    from chess_anti_engine.tune.trial_config import TrialConfig

    # The same realized config the probe judges the checkpoint against.
    base, why = pc._capture_launch(
        str(REPO / "configs" / "pbt2_small.yaml"), str(ckpt.parent / "fixture_work")
    )
    assert base is not None, why
    tc = TrialConfig.from_dict(base)
    planes, width = (
        input_plane_count(encoding or tc.input_extra_features),
        policy_size_for_encoding(tc.policy_encoding),
    )
    ckpt.mkdir()
    buf = ArrayReplayBuffer(rows, rng=np.random.default_rng(0))
    pol = np.zeros((rows, width), dtype=np.float32)
    pol[:, 0] = 1.0
    buf.add_many_arrays(
        {
            "x": np.zeros((rows, planes, 8, 8), dtype=np.float32),
            "policy_target": pol,
            "wdl_target": np.zeros((rows,), dtype=np.int8),
            "priority": np.ones((rows,), dtype=np.float32),
            "has_policy": np.ones((rows,), dtype=np.uint8),
        }
    )
    assert save_holdout_rows(ckpt_dir=ckpt, holdout_buf=buf) == rows
    meta: dict = {
        "owner_trial_id": "t",
        "global_iter": 7,
        "current_window": 1000,
        "holdout_frozen": True,
        "holdout_generation": 2,
    }
    if marked:
        meta["holdout_rows_saved"] = rows
        meta["holdout_sha256"] = hashlib.sha256(
            (ckpt / "holdout.npz").read_bytes()
        ).hexdigest()
    (ckpt / "trial_meta.json").write_text(json.dumps(meta))
    (ckpt / "rng_state.json").write_text("{}")
    # Not a torch file: the arch peek finds no arch and the config's encoding applies.
    (ckpt / "trainer.pt").write_bytes(b"not a torch checkpoint")
    state = (
        pid
        if pid is not None
        else {
            "nodes": 75000,
            "wdl_regret": 0.1,
            "ema_winrate": 0.5,
            "games_since_adjust": 3,
            "regret_history": [],
            "nodes_history": [],
        }
    )
    (ckpt / "pid_state.json").write_text(json.dumps(state))


def _by_name(results: list[pc.Result]) -> dict[str, pc.Result]:
    return {r.name: r for r in results}


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_verifies_a_marked_holdout_and_pid(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    before = _tree_state(ckpt)
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["checkpoint-files"].status == pc.PASS
    assert got["holdout"].status == pc.PASS
    assert "4 rows verified" in got["holdout"].summary
    assert got["pid-state"].status == pc.PASS
    assert _tree_state(ckpt) == before


@pytest.mark.usefixtures("launch_env")
@pytest.mark.parametrize(
    ("saved", "changes"),
    [
        ({"nodes": 5000, "wdl_regret": 0.0}, ["nodes 5000 -> 50000", "wdl_regret 0.0 -> 0.0075"]),
        ({"nodes": 1000001}, ["nodes 1000001 -> 1000000"]),
        ({"wdl_regret": 0.9}, ["wdl_regret 0.9 -> 0.7"]),
        ({"nodes": 50000, "nodes_lever_value": 49999.5}, ["nodes_lever_value 49999.5 -> 50000.0"]),
    ],
)
def test_checkpoint_probe_warns_when_resume_changes_difficulty(tmp_path, capsys, saved, changes):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    path = ckpt / "pid_state.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **saved}))
    before = _tree_state(ckpt)
    result = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))["pid-state"]
    assert result.status == pc.WARN, result
    for change in changes:
        assert change in result.summary
    if "nodes_lever_value" in saved:
        assert "same budget" in result.details[0]
    assert _tree_state(ckpt) == before


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_preserves_in_bounds_fractional_budget(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    path = ckpt / "pid_state.json"
    state = json.loads(path.read_text())
    state.update(nodes_lever_value=74999.5, wdl_regret="0.10")
    path.write_text(json.dumps(state))
    result = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))["pid-state"]
    assert result.status == pc.PASS
    assert "nodes=75000 wdl_regret=0.1 " in result.summary


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_fails_a_tampered_holdout_and_a_bad_pid(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(
        ckpt,
        rows=4,
        marked=True,
        pid={
            "nodes": 75000,
            "wdl_regret": 0.1,
            "ema_winrate": 0.5,
            "games_since_adjust": 3,
            "regret_history": [],
            "nodes_history": [],
            "held_wins": 9,
            "held_draws": 0,
            "held_losses": 0,
        },
    )
    meta = json.loads((ckpt / "trial_meta.json").read_text())
    meta["holdout_sha256"] = "0" * 64
    (ckpt / "trial_meta.json").write_text(json.dumps(meta))
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["holdout"].status == pc.FAIL
    assert "SHA-256" in got["holdout"].summary
    assert got["pid-state"].status == pc.FAIL
    assert any("exceed games_since_adjust" in d for d in got["pid-state"].details)


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_fails_an_unreadable_legacy_holdout(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=False)
    (ckpt / "holdout.npz").write_bytes(b"truncated")
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["holdout"].status == pc.FAIL
    assert "would NOT refuse" in got["holdout"].summary


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_refuses_missing_meta_keys_and_replay_identity(
    tmp_path, capsys
):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    meta = json.loads((ckpt / "trial_meta.json").read_text())
    del meta["global_iter"]
    meta["replay_fingerprint"] = "abc"
    (ckpt / "trial_meta.json").write_text(json.dumps(meta))
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    files = got["checkpoint-files"]
    assert files.status == pc.FAIL
    assert any("global_iter" in d for d in files.details)
    assert any("replay_identity.json is missing" in d for d in files.details)
    (ckpt / "replay_identity.json").write_text(json.dumps({"fingerprint": "abc"}))
    meta["global_iter"] = 7
    (ckpt / "trial_meta.json").write_text(json.dumps(meta))
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["checkpoint-files"].status == pc.PASS, got["checkpoint-files"].details


@pytest.mark.usefixtures("launch_env")
def test_checkpoint_probe_refuses_a_missing_pid_state(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    (ckpt / "pid_state.json").unlink()
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["pid-state"].status == pc.FAIL
    assert "missing" in got["pid-state"].summary


@pytest.mark.usefixtures("launch_env")
def test_overrides_fail_when_the_checkpoint_path_is_empty(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    archive = tmp_path / "archive"
    archive.mkdir()
    for name in ("trainer.pt", "holdout.npz"):
        (ckpt / name).rename(archive / name)
    args = _checkpoint_args(
        tmp_path,
        ckpt,
        "--trainer-pt",
        str(archive / "trainer.pt"),
        "--holdout-npz",
        str(archive / "holdout.npz"),
    )
    got = _by_name(_probe(capsys, "checkpoint", *args))
    files = got["checkpoint-files"]
    assert files.status == pc.FAIL
    assert any(
        "trainer.pt is not a file" in d and "put the file back" in d
        for d in files.details
    )
    assert any("holdout.npz is not a file" in d for d in files.details)
    assert got["holdout"].status == pc.PASS  # the override's rows verify


@pytest.mark.usefixtures("launch_env")
def test_an_override_that_is_not_the_checkpoint_file_fails(tmp_path, capsys):
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    elsewhere = tmp_path / "elsewhere.pt"
    elsewhere.write_bytes(b"a different trainer")
    same = tmp_path / "same_holdout.npz"
    shutil.copy2(ckpt / "holdout.npz", same)
    args = _checkpoint_args(
        tmp_path, ckpt, "--trainer-pt", str(elsewhere), "--holdout-npz", str(same)
    )
    files = _by_name(_probe(capsys, "checkpoint", *args))["checkpoint-files"]
    assert files.status == pc.FAIL
    assert any("--trainer-pt" in d and "differs in size" in d for d in files.details)
    assert not any("--holdout-npz" in d for d in files.details)  # same bytes


@pytest.mark.usefixtures("launch_env")
def test_holdout_of_another_encoding_is_reported_as_discarded(
    tmp_path, capsys, monkeypatch
):
    """A checkpoint whose network used v1 (146 planes) resumed by a v2_threats
    run: the resume verifies the rows against the checkpoint's encoding, then
    load_holdout_rows compares them with the run's and drops them."""
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True, encoding="v1")
    monkeypatch.setattr(pc, "_peek_arch", lambda _p: {"input_extra_features": "v1"})
    got = _by_name(_probe(capsys, "checkpoint", *_checkpoint_args(tmp_path, ckpt)))
    assert got["holdout"].status == pc.WARN, got["holdout"].summary
    assert "discards" in got["holdout"].summary
    assert "restored_rows=0 frozen=False generation=3" in got["holdout"].summary


def test_shm_probe_leaves_the_broker_segment(capsys):
    pytest.importorskip("torch")
    if not Path("/dev/shm").is_dir():
        pytest.skip("needs POSIX shared memory")
    (r,) = _probe(capsys, "shm")
    assert r.status == pc.PASS, r.summary


def test_shm_probe_fails_the_old_tracked_attach(capsys, monkeypatch):
    pytest.importorskip("torch")
    if not Path("/dev/shm").is_dir():
        pytest.skip("needs POSIX shared memory")
    from multiprocessing.shared_memory import SharedMemory

    import chess_anti_engine.inference as inf

    # The pre-#1949 attach: a plain SharedMemory, which registers with the
    # resource tracker on every Python version this repository supports.
    monkeypatch.setattr(
        inf, "_attach_slot", lambda *, name: SharedMemory(name=name, create=False)
    )
    (r,) = _probe(capsys, "shm")
    assert r.status == pc.FAIL
    assert any("resource tracker" in d for d in r.details)


def test_bank_probe(tmp_path, capsys):
    bank = tmp_path / "bank"
    bank.mkdir()
    (r,) = _probe(capsys, "bank", "--bank-dir", str(bank), "--bank-max-age-min", "60")
    assert r.status == pc.FAIL  # holds no copy
    copy = bank / "bank_000001"
    copy.mkdir()
    (copy / ".bank-provenance.json").write_text("{}")
    (r,) = _probe(capsys, "bank", "--bank-dir", str(bank), "--bank-max-age-min", "60")
    assert r.status == pc.PASS
    old = time.time() - 2 * 3600
    os.utime(copy / ".bank-provenance.json", (old, old))
    (r,) = _probe(capsys, "bank", "--bank-dir", str(bank), "--bank-max-age-min", "60")
    assert r.status == pc.FAIL
