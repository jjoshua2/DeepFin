"""scripts/predeploy_check.py: the pre-deploy check stays read-only and says
what a restart onto the deploy checkout would do.

The decision helpers are tested without torch. The probes that import the
package (holdout, PID state, shared-memory attach, bank freshness) run in the
same process here, against synthetic checkpoints in tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import pytest

from scripts import predeploy_check as pc

REPO = Path(__file__).resolve().parent.parent


# --- holdout decision (#1950) -------------------------------------------------


@pytest.mark.parametrize(
    ("meta", "exists", "rows", "problem", "status"),
    [
        ({"holdout_rows_saved": 5, "holdout_sha256": "x"}, True, 5, None, pc.PASS),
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


def test_legacy_unusable_holdout_says_the_launch_would_not_refuse():
    r = pc.classify_holdout(meta={}, file_exists=True, rows=None, problem="x")
    assert "would NOT refuse" in r.summary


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
    ],
)
def test_classify_strict_resume(code, out, status):
    assert pc.classify_strict_resume(code, out).status == status


# --- realized-config diff -----------------------------------------------------


def test_diff_realized_lists_changed_and_dropped_keys():
    lines = pc.diff_realized({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 5, "d": 4})
    assert lines[0] == "b: live=2 -> deploy=5"
    assert any("only live code realizes: c" in line for line in lines)
    assert pc.diff_realized({"a": 1}, {"a": 1}) == []


def test_diff_realized_caps_its_listing():
    live = {f"k{i}": i for i in range(40)}
    deploy = {f"k{i}": i + 1 for i in range(40)}
    lines = pc.diff_realized(live, deploy, limit=5)
    assert len(lines) == 6
    assert lines[-1] == "... and 35 more"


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
    (tmp_path / "aot").mkdir()
    assert pc.check_aot_dir("aot", tmp_path).status == pc.FAIL  # on, but no packages
    _pt2(tmp_path / "aot" / "b1.pt2", pc.AOT_SHAPES_KEY)
    assert pc.check_aot_dir("aot", tmp_path).status == pc.PASS
    _pt2(tmp_path / "aot" / "b2.pt2", b"legacy")
    r = pc.check_aot_dir(str(tmp_path / "aot"), Path("/nonexistent"))
    assert r.status == pc.WARN
    assert r.details == ["b2.pt2"]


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


def test_ops_live_branch_counts_as_live(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
    assert pc.is_live_checkout(tmp_path, None) is True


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


def test_manual_checklist_names_the_back_off_and_prewarm():
    items = pc.manual_checklist(True)
    assert any("#1949" in i and "leaf_per_s" in i for i in items)
    assert any("#1954" in i for i in items)
    assert "does not apply" in pc.manual_checklist(False)[0]


# --- probes that import the package -------------------------------------------


def _probe(capsys, name: str, *argv: str) -> list[pc.Result]:
    pc.main(["--probe", name, "--code-root", str(REPO), *argv])
    line = next(
        l
        for l in capsys.readouterr().out.splitlines()
        if l.startswith(pc.RESULT_MARKER)
    )
    return [
        pc.Result.from_dict(d)
        for d in json.loads(line[len(pc.RESULT_MARKER) :])["results"]
    ]


def _write_checkpoint(
    ckpt: Path, *, rows: int, marked: bool, pid: dict | None = None
) -> None:
    np = pytest.importorskip("numpy")
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.moves.encode import policy_size_for_encoding
    from chess_anti_engine.replay.buffer import ArrayReplayBuffer
    from chess_anti_engine.tune.holdout_state import save_holdout_rows
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import (
        flatten_run_config_defaults,
        load_yaml_file,
    )

    tc = TrialConfig.from_dict(
        flatten_run_config_defaults(
            load_yaml_file(REPO / "configs" / "pbt2_small.yaml")
        )
    )
    planes, width = (
        input_plane_count(tc.input_extra_features),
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
    (ckpt / "trainer.pt").write_bytes(b"not loaded by this probe")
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


def test_checkpoint_probe_verifies_a_marked_holdout_and_pid(tmp_path, capsys):
    pytest.importorskip("torch")
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=True)
    before = _tree_state(ckpt)
    got = _by_name(
        _probe(
            capsys,
            "checkpoint",
            "--yaml-copy",
            str(REPO / "configs" / "pbt2_small.yaml"),
            "--checkpoint-dir",
            str(ckpt),
        )
    )
    assert got["checkpoint-files"].status == pc.PASS
    assert got["holdout"].status == pc.PASS
    assert "4 rows verified" in got["holdout"].summary
    assert got["pid-state"].status == pc.PASS
    assert _tree_state(ckpt) == before


def test_checkpoint_probe_fails_a_tampered_holdout_and_a_bad_pid(tmp_path, capsys):
    pytest.importorskip("torch")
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
    got = _by_name(
        _probe(
            capsys,
            "checkpoint",
            "--yaml-copy",
            str(REPO / "configs" / "pbt2_small.yaml"),
            "--checkpoint-dir",
            str(ckpt),
        )
    )
    assert got["holdout"].status == pc.FAIL
    assert "SHA-256" in got["holdout"].summary
    assert got["pid-state"].status == pc.FAIL
    assert any("exceed games_since_adjust" in d for d in got["pid-state"].details)


def test_checkpoint_probe_fails_an_unreadable_legacy_holdout(tmp_path, capsys):
    pytest.importorskip("torch")
    ckpt = tmp_path / "checkpoint_000001"
    _write_checkpoint(ckpt, rows=4, marked=False)
    (ckpt / "holdout.npz").write_bytes(b"truncated")
    got = _by_name(
        _probe(
            capsys,
            "checkpoint",
            "--yaml-copy",
            str(REPO / "configs" / "pbt2_small.yaml"),
            "--checkpoint-dir",
            str(ckpt),
        )
    )
    assert got["holdout"].status == pc.FAIL
    assert "would NOT refuse" in got["holdout"].summary


def test_shm_probe_leaves_the_broker_segment(capsys):
    pytest.importorskip("torch")
    if not Path("/dev/shm").is_dir():
        pytest.skip("needs POSIX shared memory")
    (r,) = _probe(capsys, "shm")
    assert r.status == pc.PASS, r.summary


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
