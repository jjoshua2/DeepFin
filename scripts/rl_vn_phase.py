"""One admitted, supervised VN GPU job: the pre-entry identity collect or one generation of one line.

Started only by scripts/vn_control.py (rl_vk_phase.py's child with VN's per-line phase). Each invocation
passes a fresh full GPU gate before torch is imported. A partial job is never continued: the supervisor moves it aside. A generation
whose own settings, collect or train check rejects its output writes ``invalid.json`` and exits 12 (terminal).
The collect and train checks include the line's levers: a generation whose sealed records do not show them acting
(or show another line's) is rejected like any other invalid generation. In a run with overlapped validation (the
start record's ``overlap_validation``), a generation uses no parent net or row and writes nothing before the job
dispatched before it has passed the supervisor's validation (``validated_before_use``); its own start checks, which read
the parent's records and re-hash its sealed files (``check_parent``), run before that.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.simple_rl.phase_stamps import stamp
from chess_anti_engine.utils.gpu_gate import (
    ENV_ALLOW,
    ENV_PASSED,
    ENV_TEST,
    require_gpu_idle,
)
from scripts import run_block, vn_checks
from scripts.tied_phase_checks import expect, require, sha, skips_resume_files
from scripts.vn_checks import (
    DEEP,
    HORIZONS,
    PARENT_COLLECT,
    SHORT_COLLECT,
    VnPhase,
    check_carried_diagnostics,
    job_label,
    lever_values,
)
from scripts.vlc_checks import EXIT_INVALID, INVALID


def gate() -> None:
    """VTP's admission (rl_tied_phase._gate) under this tool's name and markers."""
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    try:
        result = require_gpu_idle("rl_vn_phase", device="cuda")
    except SystemExit as exc:
        if exc.code == 8:
            print("VN_GATE_REFUSED", flush=True)
        raise
    require(result.status == "OK", "fresh GPU admission required")
    print("VN_ADMITTED", flush=True)


def _controls(run: Path, label: str) -> None:
    from scripts.vn_control import require_parent

    require_parent(run, label)


def validated_before_use(run: Path, label: str, tag: str) -> str:
    """Overlapped validation (scripts/vn_control.py's module text): before this child uses its parent's net or rows,
    or writes anything, the job dispatched before it (the request's ``after``) must have passed the supervisor's
    validation. Waits for that pass's marker, which the supervisor writes only on a pass and in full, checks that it
    is this attempt's and holds that job's generation seal, and returns the log line naming the marker by digest. If
    the validation fails, no marker comes and the supervisor stops this child, which has then written nothing."""
    from scripts.vn_control import VALIDATION_TIMEOUT_S, marker_path

    request = json.loads((run / "active.json").read_bytes())
    after, k = request["after"], request["attempt"]
    seen = None
    if after is not None:
        path = marker_path(run, after, k)
        deadline = time.monotonic() + VALIDATION_TIMEOUT_S + 60  # the supervisor's own limit stops this child first
        while not os.path.lexists(path):
            require(time.monotonic() < deadline, f"no validation of {after}")
            time.sleep(0.2)
            _controls(run, label)  # still this supervisor's active job, and no stop
        m = vn_checks.LABEL.match(after)
        if m is None:
            raise ValueError(f"validated job {after!r}")
        got = json.loads(path.read_bytes())
        sealed = run / m["line"] / "loop" / f"gen_{int(m['g']):04d}" / "phase.json"
        require(isinstance(got, dict) and got.get("label") == after and got.get("attempt") == k
                and got.get("seal") == sha(sealed), f"validation marker of {after}")
        seen = sha(path)
    return f"{tag}_VALIDATED " + json.dumps({"after": after, "marker": seen}, sort_keys=True)


def train_settings(phase: VnPhase) -> Any:
    """Build the train settings object and prove every carried value, and the line's lever, reaches it unchanged."""
    from chess_anti_engine.simple_rl import learn

    t = learn.TrainSettings(**phase.train)
    t.validate()
    built = asdict(t)
    require(t.lr == phase.lr and t.w_wdl == phase.w_wdl and t.value_head_lr_mult == 0.5 and t.value_game_weighting == phase.weighting
            and t.reapply_optimizer_hparams is True and t.optimizer_state == "continue"
            and built == {**learn.LEVER_OFF_SETTINGS, **phase.train, "value_game_weighting": phase.weighting}
            and learn.recorded_settings(t) == phase.train, "train settings")
    # The settings object the trainer is built from holds the line's registered lever and no other.
    registered = lever_values(phase.line, phase.source)
    require(set(registered) == set(learn.LEVER_OFF_SETTINGS) and {k: built[k] for k in registered} == registered,
            f"lever settings of line {phase.line}")
    return t


def settings(phase: VnPhase) -> tuple[Any, Any]:
    """Build both settings objects and prove every carried value reaches them unchanged."""
    from chess_anti_engine.simple_rl import collect

    c = collect.CollectSettings(**phase.collect)
    collect.validate_settings(c)
    require(c.search_heads_only is True and asdict(c) == {**collect.COLLECT_OFF_SETTINGS, **phase.collect}
            and c.recorded_settings() == phase.collect, "collect settings")
    # The collect settings object holds the line's registered collect lever and no other.
    require({k: getattr(c, k) for k in DEEP} == (phase.shape or (DEEP if phase.line == "H" else PARENT_COLLECT))
            and getattr(c, SHORT_COLLECT) == (HORIZONS if phase.line == "T" else ""),
            f"collect lever settings of line {phase.line}")
    t = train_settings(phase)
    configs = collect.build_configs(c, phase.arch, phase.d / "collect/starts.txt")
    require(json.loads(json.dumps(collect.recorded_dataclasses(configs))) == phase.dataclasses,
            "runtime search defaults drifted")
    return c, t


def reject(phase: VnPhase, stage: str, exc: Exception) -> None:
    """The child's own check rejected a completed stage: mark it and exit with the validity code."""
    with (phase.d / INVALID).open("x") as f:
        json.dump({"stage": stage, "generation": phase.g, "line": phase.line, "reason": f"{type(exc).__name__}: {exc}"},
                  f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    print(f"{phase.SCHEMA.split('_')[0]}_INVALID {stage}: {exc}", flush=True)
    raise SystemExit(EXIT_INVALID)


def _plays_already(crew: Any) -> bool:
    """These processes began to play before this job's turn, in its generation's folder (players_ahead.Crew.begins)."""
    return crew is not None and crew.part is not None


def sealed_before(phase: VnPhase) -> str:
    """The digest of the train manifest of the generation before: its receipt names it, or, for the first one after the fork, the claim
    (the copy has no receipt). ``phase`` has compared both with the file, before this job's turn went on."""
    if phase.g - 1 > phase.start["base"]:
        return json.loads((phase.prev / "phase.json").read_bytes())["train_sha"]
    return phase.start["parent"]["lines"][phase.line]["train_manifest"]


def produce(phase: VnPhase, label: str, crew: Any = None, block: Any = None) -> dict:
    """``phase.resume_files`` (False only from ``--skip-resume-files``): whether the learn step keeps its mid-phase
    resume files. ``crew``: the processes that play, when they were started before this job's turn (``main``).
    ``block``: of a job that stays (rl_run_phase.Block)."""
    from chess_anti_engine.simple_rl.collect import Leaving, _make_durable, collect_generation
    from chess_anti_engine.simple_rl.held_memory import HeldMemory
    from chess_anti_engine.simple_rl.learn import train_generation
    from chess_anti_engine.simple_rl.read_ahead import ReadAhead

    prev = phase.prev / "train"
    phase.d.mkdir(exist_ok=_plays_already(crew))
    try:
        c, t = settings(phase)
    except Exception as exc:  # any failure of the check itself is a rejection, never a replay
        reject(phase, "settings", exc)
        raise
    beside = run_block.seals_beside_ends(phase.start)
    # The older half of the learn step's inputs is sealed already: read it while the games are played. When they were played before this
    # job's turn, nothing hides the count of all earlier presentations, and it is carried on from the generation before. The first
    # generation of a block has no such players: it counts, and compares (simple_rl/presentation_ledger.py).
    reads = ReadAhead(phase.loop, phase.g, t, sealed=sealed_before(phase), carry=_plays_already(crew))
    with reads as ahead, Leaving() if beside else contextlib.nullcontext() as leaving:
        left: dict[str, Any] = {} if leaving is None else {"leaving": leaving}
        waits: dict[str, Any] = {} if leaving is None else {"before_trainer": leaving.gone}
        if int(c.collect_procs) > 1:  # one collect process plays in this one, which a second thread would slow
            ahead.start()
        collect_generation(gen_dir=phase.d / "collect", generation=phase.g, checkpoint=Path(phase.actor()["path"]),
                           train_jsonl=Path(phase.start["train_jsonl"]), settings=c,
                           pause_markers=(Path(phase.start["pause"]),), crew=crew, **left)
        if block is not None and crew is not None and leaving is not None:
            leaving.gone()  # idle, and not ended
            block.sealed(phase)
        looks = (lambda: None) if leaving is None else leaving.looks
        looks()
        _controls(phase.run, label)
        try:
            games = phase.collect_check()
        except Exception as exc:  # any failure of the check itself is a rejection, never a replay
            reject(phase, "collect", exc)
            raise
        looks()
        _controls(phase.run, label)
        if run_block.rest_s(phase.start):
            if block is None or leaving is None:
                raise ValueError("only a job that stays for its block lets the card rest")

            def rested() -> None:
                leaving.gone()
                block.rests(phase)

            waits = {"before_trainer": rested, "rest": block.rest}
        train_generation(run_dir=phase.loop, generation=phase.g, init_checkpoint=prev / "model.pt",
                         prev_trainer_checkpoint=prev / "model.pt", settings=t, ahead=ahead,
                         resume_files=phase.resume_files, previous_first=run_block.trainer_first(phase.start),
                         holds=(HeldMemory() if block is None else block.holds) if run_block.trainer_holds(phase.start) else None, **waits)
    try:
        result = phase.train_check(games)  # includes vn_checks.lever_live: the levers must have acted
    except Exception as exc:  # any failure of the check itself is a rejection, never a replay
        reject(phase, "train", exc)
        raise
    _controls(phase.run, label)
    # The receipt is synced and a resume takes it for a finished job, so what it vouches for goes to the disk first: a
    # host crash must not keep the receipt and lose the nets. (One sync of the filesystem: the launch log's too.)
    _make_durable(phase.d, [phase.d])
    with (phase.d / "phase.json").open("x") as f:
        json.dump(phase.receipt(None), f, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    stamp("receipt_written", generation=phase.g)
    return result


def identity(run: Path, admit: Callable[[], None]) -> int:
    from scripts import head_timing_collect
    from scripts.vm_control import IDENTITY_INDEX, identity_dest

    s = json.loads((run / "start.json").read_bytes())
    dest = identity_dest(run)
    require(dest.parent.is_dir() and not os.path.lexists(dest), "occupied identity output")
    args = head_timing_collect.argv(Path(s["bank"]), dest, IDENTITY_INDEX, True)
    admit()
    _controls(run, "I")
    from scripts import simple_rl_loop

    return int(simple_rl_loop.main(args) or 0)


def main(checks: Any = vn_checks, phase_type: Callable[[Path, str, int], VnPhase] = VnPhase, admit: Callable[..., None] = gate,
         doc: str | None = __doc__, *, exit_after_receipt: bool = False, crew: Any = None, block: Any = None) -> int:
    """The child's command. A later run's child (scripts/rl_vo_phase.py) passes its own checks module, audit and
    gate, and shares everything else.

    ``exit_after_receipt`` (the command line's own call): once a generation's receipt is synced and its result
    printed, leave through ``exit_after_durable_outputs`` instead of the interpreter's teardown. Every other path,
    the identity job's included, returns as before.

    ``crew``: the processes of this generation's collect, when they were started ahead of it (scripts/rl_run_phase.py). ``block``: what
    a job that stays for further generations keeps (rl_run_phase.Block)."""
    require(sys.implementation.cache_tag == "cpython-310", "producer interpreter")
    from chess_anti_engine.simple_rl.common import git_identity

    parser = argparse.ArgumentParser(description=doc, allow_abbrev=False)
    parser.add_argument("job", choices=("identity", "generation"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-sha", required=True)
    parser.add_argument("--line", choices=checks.LINES)
    parser.add_argument("--generation", type=int)
    # Passed by the supervisor to a generation job of a run whose start record holds ``skip_resume_files``: such a
    # supervisor never resumes a partial job, so the learn step's mid-phase resume files would never be read.
    parser.add_argument("--skip-resume-files", action="store_true")
    # Passed by run VP's supervisor to a job that lost its memory to a foreign job too often: the gate is not asked to share.
    parser.add_argument("--own-gpu", action="store_true")
    args = parser.parse_args()
    if args.own_gpu:
        admit = functools.partial(admit, share=False)  # refused by a gate that never shares: its launches need no such word
    run = args.run
    require(sha(run / "start.json") == args.start_sha, "unbound start")
    start = json.loads((run / "start.json").read_bytes())
    expect(git_identity(), sha=start["revision"], dirty=False)
    if args.job == "identity":
        require(args.line is None and args.generation is None and not args.skip_resume_files, "identity arguments")
        _controls(run, "I")
        return identity(run, admit)
    line, generation = args.line, args.generation
    if line is None or generation is None:
        raise ValueError("generation arguments")
    label = job_label(line, generation)
    _controls(run, label)
    phase = phase_type(run, line, generation)
    require(args.skip_resume_files is skips_resume_files(start), "--skip-resume-files differs from the start record")
    phase.resume_files = not args.skip_resume_files
    require(_plays_already(crew) or not os.path.lexists(phase.d), "occupied generation")
    checks.verify_prepared(run, quick=True)
    if generation == vn_checks.seam(start, line) + 1:
        check_carried_diagnostics(run, line)
    phase.check_parent()
    admit()
    stamp("gate_passed", generation=generation)
    _controls(run, label)
    if start.get("overlap_validation") is True:
        print(validated_before_use(run, label, phase.SCHEMA.split("_")[0]), flush=True)
    stamp("validation_passed", generation=generation)
    print(json.dumps(produce(phase, label, crew, block), sort_keys=True, allow_nan=False), flush=True)
    if exit_after_receipt:  # produce synced the generation and its receipt; the trainer closed its event file
        from chess_anti_engine.simple_rl.common import exit_after_durable_outputs

        exit_after_durable_outputs(0)
    return 0


if __name__ == "__main__":
    sys.exit(main(exit_after_receipt=True))
