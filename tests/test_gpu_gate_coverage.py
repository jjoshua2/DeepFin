"""Drift guard for the GPU launch gate: static (AST / text), no imports of the gated scripts.

* Every HIGH-risk agent tool gated in PR 1 still calls the gate, under its own tool name.
* Every gated tool is a listed GPU entry point (so a running copy is seen by other gates).
* Live-run infrastructure never calls the gate (the gate counts it as busy; it must not gate itself).
* Every script under scripts/ with a GPU signal is a listed entry point. A new GPU script that is not
  listed would be invisible to the argv clause while it loads.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from chess_anti_engine.utils.gpu_entry_points import GPU_ENTRY_POINT_NAMES
from tests.gpu_gate_ungated import UNGATED

REPO = Path(__file__).resolve().parents[1]

# HIGH-risk agent tools gated in PR 1: path -> True if it also exposes --allow-busy-gpu as a flag.
GATED_PY = {
    "scripts/arena_standard.py": True,
    "scripts/match_vs_uci.py": True,
    "scripts/match_checkpoints.py": True,
    "scripts/match_vs_handicapped_sf.py": True,
    "scripts/lc0_control_train.py": True,
    "scripts/bench_uci_engine.py": True,
    "scripts/uci_prewarm.py": True,
    "scripts/train_bootstrap.py": True,
    "scripts/e2e_strength_test.py": True,
    "scripts/bench_arena_identity.py": True,
    "scripts/bench_multi_worker.py": True,
    "scripts/bench_collect_owner.py": True,  # `collect` on its --device; `transport` uses none (cpu pass)
    "scripts/bench_production_sf_workers.py": True,
    "scripts/bench_selfplay_identity.py": True,
    "scripts/profile_training.py": True,
    "scripts/profile_worker_inference.py": True,
    "scripts/profile_distributed.py": True,
    "scripts/factorial_prepare_and_train.py": True,  # research launcher: startup + before training A
    "scripts/bench_optional_width.py": False,
    "scripts/rl_tied_phase.py": False,
    "scripts/rl_vlc_phase.py": False,
    "scripts/rl_vm_phase.py": False,
    "scripts/rl_vk_phase.py": False,
    "scripts/rl_vn_phase.py": False,
    "scripts/rl_vo_phase.py": False,
    "scripts/rl_vp_phase.py": False,
    "scripts/rl_run_phase.py": False,
    "scripts/rl_run_block.py": False,
    "scripts/head_timing.py": False,
    "scripts/early_nets.py": False,  # `play` on the card; its processes, one a cell, are below the one that passed
    "scripts/side_by_side.py": False,  # one run with several trainers; the trainers inherit its pass
    "scripts/bench_pipeline.py": False,  # no argparse: the override is CAE_ALLOW_BUSY_GPU only
    # Second review round (HIGH agent tools that were ungated with no reason):
    "scripts/build_aot_packages.py": True,
    "scripts/validate_time_mgmt.py": True,
    "scripts/simple_rl_loop.py": True,  # `run` only: it trains in-process, then starts the gated arena
    "scripts/sibling_store_probe.py": True,  # `steps` on the run's device; `share` refuses a visible GPU (cpu-only pass)
    "scripts/value_game_weighting_screen.py": True,  # eval only, including exploratory comparisons
    "scripts/input_encoding_screen.py": True,  # `run` on --device; an exact "cpu" passes without probing
    "scripts/search_stage_timing.py": True,  # `run` drives the engine on --device; "cpu" passes unprobed
}
# Package modules run with `python -m` (tool name = the module path).
GATED_MODULES = {"chess_anti_engine/arena.py": "chess_anti_engine.arena"}
GATED_SH = ["scripts/tcec_autotune.sh", "scripts/bench_batch_wait.sh"]

# Never gated: the live run and what it starts, and the match engine itself (GUIs / the owner launch it).
NEVER_GATED = [
    "scripts/train.sh", "scripts/watchdog_loop.sh", "scripts/watchdog_pbt.sh", "scripts/monitor_fen.sh",
    "scripts/recover_stall.sh", "scripts/graceful_restart.py", "scripts/ratchet_loop.sh",
    "scripts/daily_gate_ratchet.sh", "scripts/blindspot_panel.py", "scripts/blindspot_feed_step.py",
    "scripts/blindspot_retire_step.py", "chess_anti_engine/run.py", "chess_anti_engine/worker.py",
    "chess_anti_engine/worker_pool.py", "chess_anti_engine/inference.py",
    "chess_anti_engine/uci/__main__.py", "chess_anti_engine/uci/cli.py", "scripts/deepfin",
]

# Scripts that match the GPU signal below but cannot reach the GPU (reviewed by hand).
REVIEWED_NOT_GPU: frozenset[str] = frozenset({
    # The CUDA string checks the producer manifest. Both entry points require CPU torch.
    "convert_tied_checkpoint.py",
    "tied_matches.py",  # Verifies CUDA settings and returns argv. No execution.
    "vm_panel.py",  # VM's Stockfish panel: argv builder, pilot rule and audit. No execution.
    "vk_panel.py",  # VK's Stockfish panel: argv builder, pilot rule, audit and decision. No execution.
    "head_timing_games.py",  # Returns and checks match arguments. No execution.
    "head_timing_collect.py",  # Plans and checks self-play. No execution.
    "slp_checks.py",  # Returns the loop's argv (device cuda) and reads banked results. No execution, no torch.
})
GPU_SIGNAL = re.compile(
    r"""["']cuda(:\d*)?["']|torch\.cuda\.(is_available|set_device|synchronize)|CUDAExecutionProvider"""
    r"""|TensorrtExecutionProvider|--device[ =]cuda|-m chess_anti_engine\.(run|worker|uci|arena)\b"""
    r"""|DirectGPUEvaluator\(|\.cuda\("""
)


def _gate_calls(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == "require_gpu_idle"]


@pytest.mark.parametrize(("path", "flag"), sorted(GATED_PY.items()))
def test_gated_python_tool_calls_the_gate_under_its_own_name(path, flag):
    tree = ast.parse((REPO / path).read_text())
    calls = _gate_calls(tree)
    tool = Path(path).stem
    assert any(c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == tool for c in calls), (
        f"{path} no longer calls require_gpu_idle({tool!r})")
    if flag:
        names = {getattr(n.func, "id", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert "add_allow_busy_gpu_argument" in names, f"{path} lost its --allow-busy-gpu flag"
        assert any(any(k.arg == "allow_reason" for k in c.keywords) for c in calls), (
            f"{path}: the flag is parsed but not passed to the gate (accepted and ignored)")


@pytest.mark.parametrize(("path", "tool"), sorted(GATED_MODULES.items()))
def test_gated_module_calls_the_gate_under_its_module_name(path, tool):
    calls = _gate_calls(ast.parse((REPO / path).read_text()))
    assert any(c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == tool
               and any(k.arg == "allow_reason" for k in c.keywords) for c in calls), path


@pytest.mark.parametrize("path", GATED_SH)
def test_gated_shell_tool_calls_the_wrapper(path):
    text = (REPO / path).read_text()
    tool = Path(path).stem
    assert re.search(rf"gpu_gate\.sh\"? --tool {tool} --for-pid \$\$", text), path
    assert re.search(r"\|\| exit \$\?", text), f"{path} must stop on a refusal"
    assert "--allow-busy-gpu)" in text, f"{path} lost its --allow-busy-gpu flag"


@pytest.mark.parametrize("path", sorted(GATED_PY) + GATED_SH)
def test_gated_tools_are_listed_entry_points(path):
    assert Path(path).name in GPU_ENTRY_POINT_NAMES


def test_the_launchers_that_may_share_the_card_with_a_foreign_job():
    """A launch shares only when its own call states its need. Whoever is added here must work beside another job: no timing,
    no game on a clock, and a need that covers everything it puts on the card."""
    asks = {}
    for path in sorted((REPO / "scripts").rglob("*.py")) + sorted((REPO / "chess_anti_engine").rglob("*.py")):
        if "__pycache__" in path.parts or path.name == "gpu_gate.py":
            continue
        text = path.read_text()
        if "shared_need_mib" in text:
            asks[str(path.relative_to(REPO))] = re.findall(r"require_gpu_idle\((?:[^()]|\([^()]*\))*shared_need_mib=([\w.]+)", text)
    assert asks == {"scripts/rl_vp_phase.py": ["vp_checks.SHARED_NEED_MIB"], "scripts/bt4_node_odds_match.py": ["shared_need_mib"],
                    "scripts/rl_run_phase.py": ["need"], "scripts/rl_run_block.py": ["need"],
                    "scripts/early_nets.py": ["NEED_MIB"],  # PyTorch is held to a part of it in each process
                    "scripts/run_checks.py": [], "scripts/run_control.py": []}  # those two work it out
    flagged = [p.name for p in (REPO / "scripts").rglob("*") if p.suffix in (".py", ".sh") and "--share-gpu" in p.read_text()]
    # run_reading.py for a chain's readings, vp_panel.py for a run with a table, unit_link.py for the distance of the SL base (one net
    # of the size of which two were on the card when the need was measured): all play at fixed nodes. Not for VP.
    assert sorted(flagged) == ["bt4_node_odds_match.py", "run_reading.py", "unit_link.py", "vp_panel.py"]


def test_only_vps_child_and_the_tables_take_a_shared_card_of_those_that_ask_for_the_gates_word():
    """Every other supervised child, and the timing tools that read the decision's status, take a card of their own only."""
    asks = {Path(path).stem: re.findall(r"\b(?:result|gate)\.status (==|!=|in) ([\w.\"]+)", (REPO / path).read_text()) for path in GATED_PY}
    assert asks.pop("rl_vp_phase") == [("in", "vp_checks.GATE_PASSES")]
    assert asks.pop("rl_run_phase") == [("==", '"OK'), ("in", "run_checks.Checks.GATE_PASSES")]  # "OK inherited" from a block's conductor
    assert asks.pop("rl_run_block") == [("in", "vp_checks.GATE_PASSES")]
    children = {name for name in asks if re.fullmatch(r"rl_\w+_phase", name)}
    assert len(children) == 6
    assert {name for name, said in asks.items() if said} == children | {"head_timing", "side_by_side", "bench_optional_width", "value_game_weighting_screen"}
    assert {word for said in asks.values() for _, word in said} == {'"OK"'}


@pytest.mark.parametrize("path", NEVER_GATED)
def test_live_run_and_the_engine_never_call_the_gate(path):
    text = (REPO / path).read_text()
    assert "gpu_gate" not in text, path
    assert "require_gpu_idle" not in text, path


def test_every_script_with_a_gpu_signal_is_a_listed_entry_point():
    missing = []
    for p in sorted((REPO / "scripts").rglob("*")):
        if p.suffix not in (".py", ".sh") or "__pycache__" in p.parts or p.name == "gpu_gate.sh":
            continue
        if GPU_SIGNAL.search(p.read_text(errors="replace")) and p.name not in GPU_ENTRY_POINT_NAMES | REVIEWED_NOT_GPU:
            missing.append(str(p.relative_to(REPO)))
    assert not missing, (
        "GPU-signal scripts missing from chess_anti_engine/utils/gpu_entry_points.py "
        f"(add them, or to REVIEWED_NOT_GPU with a reason): {missing}")


def _calls_gate(text: str) -> bool:
    return "require_gpu_idle(" in text or bool(re.search(r"gpu_gate\.sh\"? --tool ", text))


def _gpu_scripts() -> list[Path]:
    out = []
    for p in sorted((REPO / "scripts").rglob("*")):
        if not p.is_file() or p.suffix not in (".py", ".sh", "") or "__pycache__" in p.parts or p.name == "gpu_gate.sh":
            continue
        if p.name in GPU_ENTRY_POINT_NAMES or GPU_SIGNAL.search(p.read_text(errors="replace")):
            out.append(p)
    return out


def test_every_gpu_script_is_gated_or_named_with_a_reason():
    """Review finding: listing a script is not gating it. Each GPU script under scripts/ (a GPU signal,
    or a listed entry point) calls the gate, or sits in tests/gpu_gate_ungated.py with a reason."""
    bare = []
    for p in _gpu_scripts():
        rel = str(p.relative_to(REPO))
        if _calls_gate(p.read_text(errors="replace")):
            assert rel not in UNGATED, f"{rel} calls the gate: drop its UNGATED entry"
        elif not UNGATED.get(rel, "").strip():
            bare.append(rel)
    assert not bare, f"GPU scripts that neither call the gate nor name a reason in tests/gpu_gate_ungated.py: {bare}"


def test_ungated_table_has_no_stale_rows():
    gpu = {str(p.relative_to(REPO)) for p in _gpu_scripts()}
    stale = sorted(set(UNGATED) - gpu)
    assert not stale, f"UNGATED rows that are not GPU scripts (or no longer exist): {stale}"


def test_signal_sees_a_dodging_new_tool():
    """The reviewer's dodge: no quoted bare "cuda" and no torch.cuda call."""
    dodge = 'dev = torch.device("cuda:" + str(0))\nDirectGPUEvaluator(net, device=str(dev), max_batch=8)\n'
    assert GPU_SIGNAL.search(dodge)
    assert GPU_SIGNAL.search("model.cuda()\n")
    assert GPU_SIGNAL.search('x = DirectGPUEvaluator(m, device=d)\n')
