"""One admitted, supervised VLC GPU job: the pre-entry identity collect or one generation.

Started only by scripts/vlc_control.py. Each invocation passes a fresh full GPU gate before
torch is imported. A partial job is never continued: the supervisor moves it aside.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils.gpu_gate import (
    ENV_ALLOW,
    ENV_PASSED,
    ENV_TEST,
    require_gpu_idle,
)
from scripts.tied_phase_checks import expect, require, sha
from scripts.vlc_checks import VlcPhase, verify_prepared


def gate() -> None:
    """VTP's admission (rl_tied_phase._gate) under this tool's name and markers."""
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    try:
        result = require_gpu_idle("rl_vlc_phase", device="cuda")
    except SystemExit as exc:
        if exc.code == 8:
            print("VLC_GATE_REFUSED", flush=True)
        raise
    require(result.status == "OK", "fresh GPU admission required")
    print("VLC_ADMITTED", flush=True)


def _controls(run: Path, label: str) -> None:
    from scripts.vlc_control import require_parent

    require_parent(run, label)


def settings(phase: VlcPhase) -> tuple[Any, Any]:
    """Build both settings objects and prove every VLC value reaches them unchanged."""
    from chess_anti_engine.simple_rl import collect, learn

    c = collect.CollectSettings(**phase.collect)
    t = learn.TrainSettings(**phase.train)
    collect.validate_settings(c)
    t.validate()
    require(c.search_heads_only is True and asdict(c) == phase.collect and c.recorded_settings() == phase.collect,
            "collect settings")
    require(t.lr == phase.lr and t.value_head_lr_mult == 0.5 and t.value_game_weighting == phase.weighting
            and t.reapply_optimizer_hparams is True and t.optimizer_state == "continue"
            and asdict(t) == dict(phase.train, value_game_weighting=phase.weighting)
            and learn.recorded_settings(t) == phase.train, "train settings")
    configs = collect.build_configs(c, phase.arch, phase.d / "collect/starts.txt")
    require(json.loads(json.dumps({k: asdict(v) for k, v in configs.items()})) == phase.dataclasses,
            "runtime search defaults drifted")
    return c, t


def produce(phase: VlcPhase, label: str) -> dict:
    from chess_anti_engine.simple_rl.collect import collect_generation
    from chess_anti_engine.simple_rl.learn import train_generation

    c, t = settings(phase)
    prev = phase.prev / "train"
    phase.d.mkdir()
    collect_generation(gen_dir=phase.d / "collect", generation=phase.g, checkpoint=prev / "model_avg.pt",
                       train_jsonl=Path(phase.start["train_jsonl"]), settings=c,
                       pause_markers=(Path(phase.start["pause"]),))
    _controls(phase.run, label)
    games = phase.collect_check()
    _controls(phase.run, label)
    train_generation(run_dir=phase.loop, generation=phase.g, init_checkpoint=prev / "model.pt",
                     prev_trainer_checkpoint=prev / "model.pt", settings=t)
    result = phase.train_check(games)
    _controls(phase.run, label)
    with (phase.d / "phase.json").open("x") as f:
        json.dump(phase.receipt(None), f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    return result


def identity(run: Path) -> int:
    from scripts import head_timing_collect
    from scripts.vlc_control import IDENTITY_INDEX, identity_dest

    s = json.loads((run / "start.json").read_bytes())
    dest = identity_dest(run)
    require(dest.parent.is_dir() and not os.path.lexists(dest), "occupied identity output")
    args = head_timing_collect.argv(Path(s["bank"]), dest, IDENTITY_INDEX, True)
    gate()
    _controls(run, "I")
    from scripts import simple_rl_loop

    return int(simple_rl_loop.main(args) or 0)


def main() -> int:
    require(sys.implementation.cache_tag == "cpython-310", "producer interpreter")
    from chess_anti_engine.simple_rl.common import git_identity

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("job", choices=("identity", "generation"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-sha", required=True)
    parser.add_argument("--line", choices=("M", "L"))
    parser.add_argument("--generation", type=int)
    args = parser.parse_args()
    run = args.run
    require(sha(run / "start.json") == args.start_sha, "unbound start")
    start = json.loads((run / "start.json").read_bytes())
    expect(git_identity(), sha=start["revision"], dirty=False)
    if args.job == "identity":
        require(args.line is None and args.generation is None, "identity arguments")
        _controls(run, "I")
        return identity(run)
    label = f"{args.line}{args.generation}"
    _controls(run, label)
    phase = VlcPhase(run, Path(start["bank"]), args.line, args.generation)
    require(not os.path.lexists(phase.d), "occupied generation")
    verify_prepared(run, Path(start["bank"]), quick=True)
    phase.check_parent()
    gate()
    _controls(run, label)
    print(json.dumps(produce(phase, label), sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
