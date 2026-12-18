"""One admitted, supervised VTP collect + train. A partial attempt is never resumed."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
from scripts.tied_phase_checks import Phase, _weights, expect, require, sha


def _gate() -> None:
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    try:
        result = require_gpu_idle("rl_tied_phase", device="cuda")
    except SystemExit as exc:
        if exc.code == 8:
            print("VTP_GATE_REFUSED", flush=True)
        raise
    require(result.status == "OK", "fresh GPU admission required")
    print("VTP_ADMITTED", flush=True)


def _controls(phase: Phase, bank: Path, start_sha: str) -> None:
    from scripts.tied_control import require_parent

    require_parent(phase.run, phase.line, phase.g)
    s = phase.start
    require(sha(phase.run / "start.json") == start_sha, "start changed")
    source = bank / s["source"] / "loop"
    expect(s, stop_all=str(bank / "STOP_ALL"), pause=str(source / "PAUSE"))
    paths = [bank / "STOP_ALL", *(p / marker for p in (source, phase.loop) for marker in ("STOP", "PAUSE"))]
    require(time.time() < s["deadline"] and not any(os.path.lexists(p) for p in paths), "deadline or stop marker")


def _settings(phase: Phase) -> tuple[Any, Any]:
    from chess_anti_engine.simple_rl import collect, learn

    c = collect.CollectSettings(**phase.collect)
    t = learn.TrainSettings(**phase.train)
    collect.validate_settings(c)
    t.validate()
    require(asdict(c) == {**collect.COLLECT_OFF_SETTINGS, **phase.collect, "search_heads_only": False}
            and c.recorded_settings() == phase.collect, "collect defaults drifted")
    require(asdict(t) == {**learn.LEVER_OFF_SETTINGS, **phase.train, "value_game_weighting": "position"} and learn.recorded_settings(t) == phase.train,
            "train defaults drifted")
    configs = collect.build_configs(c, phase.arch, phase.d / "collect/starts.txt")
    require(json.loads(json.dumps(collect.recorded_dataclasses(configs))) == phase.dataclasses,
            "runtime search defaults drifted")
    return c, t


def _produce(phase: Phase, bank: Path, start_sha: str) -> dict:
    from chess_anti_engine.simple_rl.collect import collect_generation
    from chess_anti_engine.simple_rl.learn import train_generation

    c, t = _settings(phase)
    prev = phase.prev / "train"
    phase.d.mkdir()
    collect_generation(gen_dir=phase.d / "collect", generation=phase.g, checkpoint=prev / "model_avg.pt",
                       train_jsonl=Path(phase.start["train_jsonl"]), settings=c,
                       pause_markers=(Path(phase.start["pause"]),))
    _controls(phase, bank, start_sha)
    games = phase.collect_check()
    _controls(phase, bank, start_sha)
    summary = train_generation(run_dir=phase.loop, generation=phase.g, init_checkpoint=prev / "model.pt",
                               prev_trainer_checkpoint=prev / "model.pt", settings=t)
    result = phase.train_check(games)
    gate = _weights(phase.d / "train", phase.arch, phase.g, summary, phase.base)
    _controls(phase, bank, start_sha)
    with (phase.d / "phase.json").open("x") as f:
        json.dump(phase.receipt(gate), f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    return dict(**result, gate=gate)


def main() -> None:
    require(sys.implementation.cache_tag == "cpython-310", "producer interpreter")
    from chess_anti_engine.simple_rl.common import git_identity
    from scripts.tied_prepare import verify

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--line", choices=("M", "T"), required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--start-sha", required=True)
    args = parser.parse_args()
    require(sha(args.run / "start.json") == args.start_sha, "unbound start")
    phase = Phase(args.run, args.bank, args.line, args.generation)
    _controls(phase, args.bank, args.start_sha)
    require(not os.path.lexists(phase.d), "occupied generation")
    expect(git_identity(), sha=phase.start["revision"], dirty=False)
    expect(verify(args.run, args.bank, quick=True), base=phase.start["base"], source=phase.start["source"])
    phase.check_parent()
    _gate()
    _controls(phase, args.bank, args.start_sha)
    print(json.dumps(_produce(phase, args.bank, args.start_sha), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
