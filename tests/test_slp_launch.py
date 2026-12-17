"""scripts/slp_launch.sh against neutrally named stubs: gates, bench retries, pause, the readout path.

The launcher is copied under a neutral name into a throwaway git repo, and every GPU entry point is a stub
(``SLP_TEST_STUBS``), so nothing here can reach the card or show a GPU entry point in its argv.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

GATE_SH = """#!/bin/bash
echo "gate cvd=${CUDA_VISIBLE_DEVICES-unset} $*" >> "$(dirname "$0")/calls.log"
rc=$(cat "$(dirname "$0")/gate_rc" 2>/dev/null || echo 0)
[ "$rc" = 0 ] || exit "$rc"
echo "CAE_GPU_GATE_PASSED=$PPID:slp_launch"
"""

LOOP_STUB = r'''
import hashlib, json, os, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
argv = sys.argv[1:]
def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default
with open(here / "calls.log", "a") as f:
    f.write(f"loop {argv[0]} gen={arg('--generations', arg('--generation'))} "
            f"marker={os.environ.get('CAE_GPU_GATE_PASSED', '-')} pause={arg('--pause-marker', '-')}\n")
run = Path(arg("--run-dir"))
if argv[0] == "collect":
    mode = (here / "bench_mode").read_text().strip() if (here / "bench_mode").exists() else "ok"
    k = int(arg("--collect-procs"))
    if mode == "fail":
        print("killed"); sys.exit(1)
    if mode == "oom_all" or (mode == "oom_k4" and k == 4):
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate"); sys.exit(1)
    d = run / "gen_0001" / "collect"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"stats": {"games_per_hour": 8000.0 - 100 * k}}))
    sys.exit(0)
g = int(arg("--generations"))
pause_gen = (here / "pause_once_gen").read_text().strip() if (here / "pause_once_gen").exists() else ""
if pause_gen == str(g) and not (here / "paused_once").exists():
    (here / "paused_once").write_text("1")
    (run / "PAUSE").write_text("")
    subprocess.Popen(["sh", "-c", f"sleep 2; rm -f '{run / 'PAUSE'}'"], start_new_session=True)
    sys.exit(4)
for gg in range(1, g + 1):
    c = run / f"gen_{gg:04d}" / "collect"
    t = run / f"gen_{gg:04d}" / "train"
    if (t / "manifest.json").exists():
        continue
    c.mkdir(parents=True, exist_ok=True)
    t.mkdir(parents=True, exist_ok=True)
    (c / "manifest.json").write_text(json.dumps({"stats": {"resign": {"played_out": 100, "played_out_wrong": 1}}}))
    (t / "model_avg.pt").write_text(f"ema{gg}")
    sha = hashlib.sha256(f"ema{gg}".encode()).hexdigest()
    (t / "manifest.json").write_text(json.dumps({"summary": {
        "heldout_before": {"value_nll": 0.80, "rows": 100}, "heldout_after": {"value_nll": 0.79, "rows": 100},
        "weight_average": {"sha256": sha, "heldout_average": {"value_nll": 0.78}}}}))
'''

PAIRS_STUB = r'''
import hashlib, json, os, sys
from pathlib import Path
here = Path(__file__).resolve().parent
argv = sys.argv[1:]
def arg(name):
    return argv[argv.index(name) + 1]
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with open(here / "calls.log", "a") as f:
    f.write(f"pairs sims={arg('--sims')} marker={os.environ.get('CAE_GPU_GATE_PASSED', '-')}\n")
games = int(arg("--games"))
capped = int((here / "capped").read_text()) if (here / "capped").exists() else 0
row = {"games": games, "pairs": games // 2, "truncated": False, "candidate_sha256": sha(arg("--candidate")),
       "reference_sha256": sha(arg("--reference")), "openings_sha256": sha(arg("--openings-fen")),
       "sims_candidate": int(arg("--sims")), "sims_reference": int(arg("--sims")), "draw_rule": arg("--draw-rule"),
       "max_plies": int(arg("--max-plies")), "on_max_plies": arg("--on-max-plies"), "max_plies_unresolved": capped,
       "syzygy_path": arg("--syzygy"), "search_candidate": {"gumbel": {"c_scale": 0.1}},
       "search_reference": {"gumbel": {"c_scale": 0.1}}, "elo": 25.0, "elo_ci95": [5.0, 45.0], "score": 0.54}
Path(arg("--out")).write_text(json.dumps(row) + "\n")
'''


@pytest.fixture
def rig(tmp_path):
    root = tmp_path / "root"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "slp_launch.sh", root / "scripts" / "launcher_under_test.sh")
    shutil.copy(REPO / "scripts" / "slp_checks.py", root / "scripts" / "slp_checks.py")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "rig"], check=True)
    pin = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "STUBS_ONLY").write_text("")
    sl = tmp_path / "sl_base.pt"
    sl.write_bytes(b"not a net")
    (stubs / "sl_sha").write_text(hashlib.sha256(b"not a net").hexdigest())
    for name, body in (("gpu_gate.sh", GATE_SH), ("smi_stub", "#!/bin/bash\necho 20000\n"),
                       ("loop_stub", f"#!{sys.executable}\n{LOOP_STUB}"),
                       ("pairs_stub", f"#!{sys.executable}\n{PAIRS_STUB}")):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    openings = tmp_path / "openings"
    openings.mkdir()
    (openings / "eval.jsonl").write_text("".join(json.dumps({"line": f"startpos | m{i % 7} x{i}"}) + "\n"
                                                 for i in range(1500)))
    env = {**os.environ, "SLP_ROOT": str(root), "SLP_PIN": pin, "SLP_RUN": str(tmp_path / "run"),
           "SLP_GPU_PY": sys.executable, "SLP_W_WDL": "0.25", "SLP_SL_BASE": str(sl), "SLP_OPENINGS": str(openings),
           "SLP_SYZYGY": "a:b", "SLP_SF": "sf", "SLP_TEST_STUBS": str(stubs), "SLP_PAUSE_POLL_S": "1",
           "CUDA_VISIBLE_DEVICES": "0"}  # what an operator's shell has; the stubs never touch a device

    def launch() -> int:
        return subprocess.run(["bash", str(root / "scripts" / "launcher_under_test.sh")], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=300, check=False).returncode

    return {"launch": launch, "stubs": stubs, "run": tmp_path / "run", "env": env}


def _calls(rig) -> list[str]:
    return (rig["stubs"] / "calls.log").read_text().splitlines()


def test_every_gpu_step_follows_a_visible_gate_and_one_generation_per_call(rig):
    assert rig["launch"]() == 0
    calls = _calls(rig)
    gpu = [i for i, c in enumerate(calls) if c.startswith(("loop", "pairs"))]
    assert len(gpu) == 3 + 8 + 3  # three bench shapes, eight generations, three matches
    for i in gpu:
        assert calls[i - 1].startswith("gate "), (i, calls[i - 1])
        # An empty CUDA_VISIBLE_DEVICES short-circuits the real gate to "OK cpu-only": it must see the card.
        assert calls[i - 1].startswith("gate cvd=0 "), calls[i - 1]
        assert ":slp_launch" in calls[i].split("marker=")[1], "the child must inherit the gate's pass marker"
    runs = [c.split()[2] for c in calls if c.startswith("loop run")]
    assert runs == [f"gen={g}" for g in range(1, 9)]
    benches = [c for c in calls if c.startswith("loop collect")]
    assert all(c.endswith(f"pause={rig['run'] / 'loop' / 'PAUSE'}") for c in benches)
    verdict = json.loads((rig["run"] / "verdict.json").read_text())
    assert verdict["verdict"] == "WORKS"


def test_a_gate_refusal_stops_before_any_gpu_work(rig):
    (rig["stubs"] / "gate_rc").write_text("8")
    assert rig["launch"]() == 8
    assert not [c for c in _calls(rig) if not c.startswith("gate ")]


def test_a_failed_bench_is_replayed_on_relaunch(rig):
    (rig["stubs"] / "bench_mode").write_text("fail")
    assert rig["launch"]() == 1
    assert not list((rig["run"] / "bench").glob("k*_c*/result.json"))
    (rig["stubs"] / "bench_mode").write_text("ok")
    assert rig["launch"]() == 0
    results = json.loads((rig["run"] / "bench" / "results.json").read_text())
    assert sorted((r["procs"], r["concurrency"], r["rc"]) for r in results) == [(3, 128, 0), (4, 96, 0), (4, 128, 0)]
    assert json.loads((rig["run"] / "shape.json").read_text())["shape"] == [3, 128]
    assert list((rig["run"] / "bench").glob("aborted_*"))


def test_out_of_memory_is_a_result_and_no_fit_has_its_own_exit(rig):
    (rig["stubs"] / "bench_mode").write_text("oom_k4")
    assert rig["launch"]() == 0
    results = {(r["procs"], r["concurrency"]): r for r in
               json.loads((rig["run"] / "bench" / "results.json").read_text())}
    assert results[(4, 96)]["oom"] is True
    assert results[(3, 128)]["oom"] is False


def test_no_shape_fits_exits_78_not_the_early_stop_code(rig):
    (rig["stubs"] / "bench_mode").write_text("oom_all")
    assert rig["launch"]() == 78
    assert len(json.loads((rig["run"] / "bench" / "results.json").read_text())) == 4  # incl. the 2 x 128 fallback


def test_pause_at_a_stage_boundary_waits_and_continues(rig):
    (rig["stubs"] / "pause_once_gen").write_text("2")
    assert rig["launch"]() == 0
    runs = [c.split()[2] for c in _calls(rig) if c.startswith("loop run")]
    assert runs == ["gen=1", "gen=2", "gen=2", *[f"gen={g}" for g in range(3, 9)]]
    assert "PAUSE before generation 2: waiting" in (rig["run"] / "timeline.txt").read_text()


def test_stop_and_relative_run_dir(rig):
    rig["env"]["SLP_RUN"] = "relative/run"
    assert rig["launch"]() == 95
    rig["env"]["SLP_RUN"] = str(rig["run"])
    (rig["run"] / "loop").mkdir(parents=True)
    (rig["run"] / "loop" / "STOP").write_text("")
    assert rig["launch"]() == 75


def test_capped_games_within_one_percent_still_read(rig):
    (rig["stubs"] / "capped").write_text("8")  # 1 % of the 800-game early match, 0.4 % of the final
    assert rig["launch"]() == 0
    (rig["stubs"] / "capped").write_text("21")
    shutil.rmtree(rig["run"] / "matches" / "final256")
    (rig["run"] / "verdict.json").unlink()
    assert rig["launch"]() == 1  # over 1 % of 2,000: the final reader refuses
    assert not (rig["run"] / "verdict.json").exists()
