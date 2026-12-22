"""--weight-average: the averaged weights play, the raw weights train (simple_rl/weight_average.py).

Pinned here: the tail and EMA averages equal hand-computed averages of per-update weight copies (nadamw, muon, aurora);
off leaves every train output and record as it was, and on changes nothing but the added average and its record; two
generations through scripts/simple_rl_loop.py play generation 1's model_avg.pt in generation 2's collect and train
generation 2 from the raw model.pt, with the EMA carried (generation 2's average moves by exactly d^N x a shift of
generation 1's); a kill between train and the next collect, and a kill mid-phase after a snapshot, resume to the
straight run; the lineage check refuses a stage that consumed the wrong file; a model with batch-norm running
statistics is refused.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import weight_average as wavg
from chess_anti_engine.simple_rl.learn import UNRECORDED_OFF, TrainSettings, build_trainer, train_generation
from tests.simple_rl_helpers import save_tiny_checkpoint, tiny_model_config


def _scheduled(steps: int, batch: int = 8) -> Any:
    from tests.test_simple_rl_learn import _scheduled as scheduled

    return scheduled(batch * steps, [np.arange(batch * i, batch * (i + 1)) for i in range(steps)])


def _trainer(settings: TrainSettings, seed: int = 0) -> Any:
    torch.manual_seed(seed)
    return build_trainer(tiny_model_config(), settings, log_dir=None)


def _float_copies(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}


def _sha(path: Path) -> str:
    from chess_anti_engine.simple_rl.common import sha256_file

    return sha256_file(path)


# ---------------------------------------------------------------------------------------------------------------
# (a) the averages are the hand-computed averages of per-update weight copies
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("optimizer", ["nadamw", "muon", "aurora"])
@pytest.mark.parametrize("mode", ["tail", "ema"])
def test_six_update_phase_average_equals_the_hand_average_of_per_update_copies(optimizer: str, mode: str) -> None:
    settings = TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3, optimizer=optimizer)
    trainer = _trainer(settings)
    start = _float_copies(trainer.model)
    avg = wavg.WeightAverage(trainer.model, mode=mode, updates=6, tail_start=0.5, decay=0.7).attach(trainer.opt)
    copies: list[dict[str, torch.Tensor]] = []
    # Registered after the average's hook: records the weights every step left (the average must read the same).
    trainer.opt.register_step_post_hook(lambda *_: copies.append(_float_copies(trainer.model)))
    trainer.train_steps(_scheduled(6), batch_size=8, steps=6)
    assert len(copies) == 6
    assert avg.steps == 6
    assert not all(torch.equal(copies[0][k], copies[-1][k]) for k in start)  # the weights moved
    if mode == "tail":
        assert (avg.first, avg.points, avg.first_included, avg.last_included) == (3, 4, 3, 6)
        hand = {k: sum((c[k].double() for c in copies[2:]), torch.zeros_like(start[k], dtype=torch.float64)) / 4
                for k in start}
    else:
        assert (avg.points, avg.first_included, avg.last_included, avg.total) == (6, 1, 6, 6)
        # The exponential average of the six post-step weights ONLY: weights 0.3 * 0.7^(6-k), normalised to sum 1.
        # The phase-start weights carry no share (a start from them would keep 0.7^6 = 11.8 % of them).
        w = [0.3 * 0.7 ** (6 - k) for k in range(1, 7)]
        assert abs(sum(w) - (1 - 0.7 ** 6)) < 1e-15
        hand = {k: sum((wk * c[k].double() for wk, c in zip(w, copies, strict=True)),
                       torch.zeros_like(start[k], dtype=torch.float64)) / sum(w) for k in start}
        rec = avg.record()
        assert (rec["start_share"], rec["total_updates"], rec["initialised_from"]) == (0.0, 6, "zero_bias_corrected")
        assert rec["bias_correction"] == pytest.approx(1 - 0.7 ** 6, rel=1e-15)
    got = dict(zip(avg.keys, avg.averaged(), strict=True))
    sd = trainer.model.state_dict()
    tied = {k for k in sd if k not in got}
    for k in tied:  # every key not averaged under its own name is a tie of an averaged tensor (or non-float)
        assert not sd[k].is_floating_point() or any(sd[k].data_ptr() == sd[j].data_ptr() for j in got), k
    for k, h in hand.items():
        if k in got:
            assert torch.allclose(got[k], h, rtol=1e-12, atol=1e-12), k
    written = avg.state_dict(trainer.model)
    assert list(written) == list(sd)  # the model's own keys, in order: loadable strictly
    for k, h in hand.items():
        assert written[k].dtype == sd[k].dtype
        assert torch.equal(written[k], got[avg.aliases.get(k, k)].to(sd[k].dtype)), k  # the float64 average, cast once
        assert torch.allclose(written[k].double(), h, rtol=1e-6, atol=1e-9), k
    # The raw weights are untouched by the average: they are the last copy.
    assert all(torch.equal(sd[k], copies[-1][k]) for k in start)


class _Pair(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(3, 2)


def _set(m: torch.nn.Module, i: int) -> None:
    g = torch.Generator().manual_seed(100 + i)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g))


def test_a_carried_ema_is_exactly_the_exponential_average_over_every_update_since_it_began() -> None:
    """Phase A (3 updates, fresh) carried into phase B (3 updates) publishes the same average as one unbroken 6-update
    EMA, and both equal the hand formula sum_k (1-d) d^(n-k) w_k / (1 - d^n) over the six post-step weights."""
    d = 0.8
    m = _Pair()
    seq = []
    for i in range(6):
        _set(m, i)
        seq.append({k: v.detach().clone().double() for k, v in m.state_dict().items()})
    a = wavg.WeightAverage(m, mode="ema", updates=3, decay=d)
    for i in range(3):
        _set(m, i)
        a.update()
    carry = a.carry_state(generation=1)
    assert carry["total_updates"] == 3
    assert carry["accumulator"] == wavg.CARRY_FORMAT
    b = wavg.WeightAverage(m, mode="ema", updates=3, decay=d, start=carry["tensors"],
                           start_total=carry["total_updates"])
    for i in range(3, 6):
        _set(m, i)
        b.update()
    whole = wavg.WeightAverage(m, mode="ema", updates=6, decay=d)
    for i in range(6):
        _set(m, i)
        whole.update()
    assert (b.total, b.points, b.record()["initialised_from"]) == (6, 3, "carried_state")
    w = [(1 - d) * d ** (6 - k) for k in range(1, 7)]
    for k, got_b, got_whole in zip(b.keys, b.averaged(), whole.averaged(), strict=True):
        hand = sum((wk * x[k] for wk, x in zip(w, seq, strict=True)),
                   torch.zeros_like(seq[0][k])) / (1 - d ** 6)
        assert torch.allclose(got_b, hand, rtol=1e-12, atol=1e-14), k
        assert torch.allclose(got_b, got_whole, rtol=1e-12, atol=1e-14), k
    assert b.record()["effective_points"] == pytest.approx(
        sum(w) ** 2 / sum(x * x for x in w), rel=1e-12)


def test_an_ema_state_from_before_the_bias_correction_is_refused(tmp_path: Path) -> None:
    m = _Pair()
    a = wavg.WeightAverage(m, mode="ema", updates=1)
    a.update()
    old = {k: v for k, v in a.carry_state(generation=1).items() if k != "accumulator"}
    torch.save(old, tmp_path / "s.pt")
    with pytest.raises(ValueError, match="without the zero-start bias correction"):
        wavg.load_carry_state(tmp_path / "s.pt")


def test_tail_first_update_and_settings_validation() -> None:
    assert wavg.tail_first_update(0.5, 6) == 3
    assert wavg.tail_first_update(0.07, 100) == 7    # not 8 (0.07 * 100 = 7.000000000000001)
    assert wavg.tail_first_update(0.0, 320) == 1
    assert wavg.tail_first_update(0.5, 319) == 160
    assert wavg.tail_first_update(0.99, 1) == 1
    TrainSettings(device="cpu", weight_average="tail", weight_average_tail_start=0.25).validate()
    TrainSettings(device="cpu", weight_average="ema", weight_average_decay=0.999).validate()
    cases: list[tuple[dict[str, Any], str]] = [
                         ({"weight_average": "swa"}, "one of"),
                          ({"weight_average": "tail", "weight_average_tail_start": 1.0}, r"\[0, 1\)"),
                          ({"weight_average": "tail", "weight_average_tail_start": -0.1}, r"\[0, 1\)"),
                          ({"weight_average": "ema", "weight_average_decay": 1.0}, r"\(0, 1\)"),
                          ({"weight_average": "ema", "weight_average_decay": float("nan")}, "finite"),
                          ({"weight_average": "ema", "weight_average_decay": True}, "finite"),
                          ({"weight_average_tail_start": 0.3}, "ignored"),
                          ({"weight_average": "ema", "weight_average_tail_start": 0.3}, "ignored"),
                          ({"weight_average": "tail", "weight_average_decay": 0.9}, "ignored")]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            TrainSettings(device="cpu", **kwargs).validate()


# ---------------------------------------------------------------------------------------------------------------
# (b) off changes nothing; on changes nothing but the added average and its record
# ---------------------------------------------------------------------------------------------------------------

_VOLATILE = {"written_unix", "git", "runtime", "wall_seconds", "updates_per_second", "path"}


def _scrub(o: Any) -> Any:
    if isinstance(o, dict):
        # Wall-clock timings (trainer_metrics *_s) differ run to run whatever the code.
        return {k: _scrub(v) for k, v in o.items() if k not in _VOLATILE and not k.endswith("_s")}
    if isinstance(o, list):
        return [_scrub(v) for v in o]
    return o


def _contains_key(o: Any, key: str) -> bool:
    if isinstance(o, dict):
        return any(k == key or _contains_key(v, key) for k, v in o.items())
    if isinstance(o, list):
        return any(_contains_key(v, key) for v in o)
    return False


def _phase_run(root: Path) -> Path:
    from tests.test_simple_rl_learn import _write_generation

    run = root / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    for g in (1, 2):
        _write_generation(run, g, 40)
    return run


_COMMON: dict[str, Any] = {"device": "cpu", "batch_size": 8, "holdout_frac": 0.25, "seed": 1, "lr": 1e-3,
                           "optimizer_state": "continue"}


def test_off_is_unchanged_and_on_adds_only_the_average(tmp_path: Path) -> None:
    runs = {}
    arms: list[tuple[str, dict[str, Any]]] = [("off", {}), ("tail", {"weight_average": "tail"})]
    for name, extra in arms:
        run = _phase_run(tmp_path / name)
        train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None, settings=TrainSettings(**_COMMON, **extra))
        runs[name] = run / "gen_0001" / "train"
    off, on = runs["off"], runs["tail"]
    # Training is untouched by the average: the raw outputs are byte-identical.
    for name in ("model.pt", "presented.npz"):
        assert _sha(off / name) == _sha(on / name), name
    assert {p.name for p in off.iterdir()} == {"model.pt", "presented.npz", "metrics.json", "manifest.json"}
    assert {p.name for p in on.iterdir()} == {"model.pt", "presented.npz", "metrics.json", "manifest.json",
                                              wavg.AVERAGE_MODEL_FILE}
    om, nm = (json.loads((d / "manifest.json").read_text()) for d in (off, on))
    ox, nx = (json.loads((d / "metrics.json").read_text()) for d in (off, on))
    # Off: no trace of the feature anywhere, and the recorded settings are exactly the fields that predate it.
    for rec in (om, ox):
        assert not _contains_key(rec, "weight_average")
        assert not _contains_key(rec, wavg.AVERAGE_OUTPUT)
    # (value_game_weighting is likewise dropped at its default, "position".)
    assert set(om["config"]["settings"]) == ({f.name for f in dataclasses.fields(TrainSettings)}
                                             - set(wavg.OFF_SETTINGS) - {"value_game_weighting"}
                                             # each auxiliary / surprise lever, and the listed games' target, is
                                             # likewise dropped at its off value
                                             - set(UNRECORDED_OFF))
    # On: removing the added keys gives the off records exactly (same losses, held-out readings, inputs, seeds).
    nm_settings = nm["config"]["settings"]
    assert {k: nm_settings.pop(k) for k in wavg.OFF_SETTINGS} == {**wavg.OFF_SETTINGS, "weight_average": "tail"}
    # The default tail start (0) averages EVERY update of the phase, uniformly, the final included.
    n = nx["summary"]["updates"]
    wa = nx["summary"]["weight_average"]
    assert (wa["tail_start"], wa["first_update"], wa["last_update"], wa["points"], wa["steps_seen"]) == (0.0, 1, n, n, n)
    for rec in (nm["config"]["realised"], nm["summary"], nx["summary"]):
        assert rec.pop("weight_average")["mode"] == "tail"
    assert nm["outputs"].pop(wavg.AVERAGE_OUTPUT)["sha256"] == _sha(on / wavg.AVERAGE_MODEL_FILE)
    assert _scrub(nm) == _scrub(om)
    assert _scrub(nx) == _scrub(ox)


def test_the_average_is_recorded_and_loads_with_the_arena_loader(tmp_path: Path) -> None:
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    run = _phase_run(tmp_path)
    s = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                         prev_trainer_checkpoint=None,
                         settings=TrainSettings(**_COMMON, weight_average="tail", weight_average_tail_start=0.5))
    rec = s["weight_average"]
    train = run / "gen_0001" / "train"
    n = s["updates"]
    assert (rec["mode"], rec["planned_updates"], rec["steps_seen"]) == ("tail", n, n)
    assert rec["first_update"] == wavg.tail_first_update(0.5, n)
    assert rec["last_update"] == n
    assert rec["points"] == n - rec["first_update"] + 1
    assert rec["sha256"] == _sha(train / wavg.AVERAGE_MODEL_FILE)
    assert rec["running_statistics"] == []
    assert rec["heldout_raw"] == s["heldout_after"]
    assert rec["heldout_average"]["rows"] == s["heldout_after"]["rows"] > 0
    assert rec["heldout_average"]["value_nll"] != rec["heldout_raw"]["value_nll"]
    assert 0 < rec["l2_raw_to_average"] < rec["raw_l2_norm"]
    payload = torch.load(train / wavg.AVERAGE_MODEL_FILE, map_location="cpu", weights_only=True)
    raw = torch.load(train / "model.pt", map_location="cpu", weights_only=True)
    assert set(payload) == {"model", "arch"}
    assert payload["arch"] == raw["arch"]
    assert list(payload["model"]) == list(raw["model"])
    net = load_model_from_checkpoint(train / wavg.AVERAGE_MODEL_FILE, device="cpu")  # the arena's / collect's loader
    sd = net.state_dict()
    assert all(torch.equal(sd[k], payload["model"][k]) for k in payload["model"])
    manifest = json.loads((train / "manifest.json").read_text())
    assert manifest["config"]["realised"]["weight_average"] == json.loads(json.dumps(rec))
    assert manifest["config"]["settings"]["weight_average"] == "tail"


# ---------------------------------------------------------------------------------------------------------------
# (c) EMA carried across generations: generation 2's average moves by exactly d^N x a shift of generation 1's
# ---------------------------------------------------------------------------------------------------------------

def test_ema_is_carried_generation_two_average_depends_on_generation_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import learn

    settings = TrainSettings(**_COMMON, weight_average="ema", weight_average_decay=0.9)
    run = _phase_run(tmp_path / "a")
    s1 = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                          prev_trainer_checkpoint=None, settings=settings)
    assert s1["weight_average"]["initialised_from"] == "zero_bias_corrected"
    assert s1["weight_average"]["start_share"] == 0.0
    assert s1["weight_average"]["carried_from"] is None
    shifted = tmp_path / "b" / "run"
    shutil.copytree(run, shifted)
    raw1 = run / "gen_0001" / "train" / "model.pt"
    s2 = train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1,
                          settings=settings)
    rec = s2["weight_average"]
    state1 = run / "gen_0001" / "train" / wavg.AVERAGE_STATE_FILE
    assert rec["initialised_from"] == "carried_state"
    assert rec["carried_from"]["sha256"] == _sha(state1)
    assert rec["total_updates"] == s1["updates"] + s2["updates"]
    m2 = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())
    assert m2["inputs"][wavg.CARRIED_INPUT]["sha256"] == _sha(state1)
    assert m2["inputs"]["init_checkpoint"]["sha256"] == _sha(raw1)

    real = wavg.load_carry_state
    delta = 0.5

    def shifted_state(path: Path) -> dict[str, Any]:
        st = real(path)
        st["tensors"] = {k: v + delta for k, v in st["tensors"].items()}
        return st

    monkeypatch.setattr(learn.wavg, "load_carry_state", shifted_state)
    raw1b = shifted / "gen_0001" / "train" / "model.pt"
    train_generation(run_dir=shifted, generation=2, init_checkpoint=raw1b, prev_trainer_checkpoint=raw1b,
                     settings=settings)
    a, b = (run / "gen_0002" / "train", shifted / "gen_0002" / "train")
    assert _sha(a / "model.pt") == _sha(b / "model.pt")  # the carried average never touches training
    wa = torch.load(a / wavg.AVERAGE_MODEL_FILE, weights_only=True)["model"]
    wb = torch.load(b / wavg.AVERAGE_MODEL_FILE, weights_only=True)["model"]
    # The carried accumulator is uncorrected; shifting it by delta shifts the published average by
    # delta * d^N2 / (1 - d^(N1 + N2)).
    want = delta * 0.9 ** s2["updates"] / (1 - 0.9 ** (s1["updates"] + s2["updates"]))
    for k, v in wa.items():
        if v.is_floating_point():
            tol = 4 * torch.finfo(torch.float32).eps * (float(v.abs().max()) + want)
            assert torch.allclose(wb[k] - v, torch.full_like(v, want), rtol=0, atol=tol), k


def test_a_sealed_ema_without_its_state_output_cannot_silently_restart(tmp_path: Path) -> None:
    run = _phase_run(tmp_path)
    settings = TrainSettings(**_COMMON, weight_average="ema")
    train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                     prev_trainer_checkpoint=None, settings=settings)
    prev = run / "gen_0001" / "train"
    manifest = json.loads((prev / "manifest.json").read_text())
    del manifest["outputs"][wavg.AVERAGE_STATE_OUTPUT]
    (prev / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not seal weight_average_state"):
        train_generation(run_dir=run, generation=2, init_checkpoint=prev / "model.pt",
                         prev_trainer_checkpoint=prev / "model.pt", settings=settings)
    assert not (run / "gen_0002" / "train" / "manifest.json").exists()


@pytest.mark.parametrize("first", ["off", "tail"])
def test_a_mid_run_switch_to_ema_starts_a_fresh_ema_and_earlier_generations_keep_their_record(
        tmp_path: Path, first: str) -> None:
    """--allow-config-change between phases: the phase after the switch starts a fresh, bias-corrected EMA (the
    previous phase left no EMA state), and generation 1 keeps playing what its own record says."""
    run = _phase_run(tmp_path)
    (run / "gen_0000" / "manifest.json").write_text(json.dumps(
        {"outputs": {"model": {"path": "x", "sha256": _sha(run / "gen_0000" / "model.pt")}}}))
    g0 = run / "gen_0000" / "model.pt"
    train_generation(run_dir=run, generation=1, init_checkpoint=g0, prev_trainer_checkpoint=None,
                     settings=TrainSettings(**_COMMON, weight_average=first))
    raw1 = run / "gen_0001" / "train" / "model.pt"
    s2 = train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1,
                          settings=TrainSettings(**_COMMON, weight_average="ema"))
    assert s2["weight_average"]["initialised_from"] == "zero_bias_corrected"
    assert s2["weight_average"]["total_updates"] == s2["updates"]
    m2 = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())
    assert wavg.CARRIED_INPUT not in m2["inputs"]
    assert wavg.playing_output(run, 1)[0].name == ("model.pt" if first == "off" else wavg.AVERAGE_MODEL_FILE)
    assert wavg.playing_output(run, 2)[0].name == wavg.AVERAGE_MODEL_FILE


def test_a_decay_change_across_a_carry_is_refused_unless_adopted_then_the_ema_restarts(tmp_path: Path) -> None:
    run = _phase_run(tmp_path)
    s1 = train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                          prev_trainer_checkpoint=None,
                          settings=TrainSettings(**_COMMON, weight_average="ema", weight_average_decay=0.9))
    raw1 = run / "gen_0001" / "train" / "model.pt"
    changed = TrainSettings(**_COMMON, weight_average="ema", weight_average_decay=0.8)
    with pytest.raises(ValueError, match=r"made with decay 0\.9, this phase runs 0\.8"):
        train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1,
                         settings=changed)
    # The loop pins decay 0.9, refuses 0.8 without --allow-config-change, and with it records the change, which the
    # train phase reads as an adopted decay change.
    from scripts import simple_rl_loop

    p = simple_rl_loop.parser()
    common = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path / "o"), "--generations", "2",
              "--weight-average", "ema"]
    simple_rl_loop.check_run_config(p.parse_args([*common, "--weight-average-decay", "0.9"]), run)
    with pytest.raises(SystemExit, match="weight_average_decay"):
        simple_rl_loop.check_run_config(p.parse_args([*common, "--weight-average-decay", "0.8"]), run)
    with pytest.raises(ValueError, match=r"made with decay 0\.9, this phase runs 0\.8"):
        train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1,
                         settings=changed)
    simple_rl_loop.check_run_config(p.parse_args([*common, "--weight-average-decay", "0.8",
                                                  "--allow-config-change"]), run)
    s2 = train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1,
                          settings=changed)
    rec = s2["weight_average"]
    state1 = run / "gen_0001" / "train" / wavg.AVERAGE_STATE_FILE
    assert (rec["initialised_from"], rec["total_updates"], rec["carried_from"]) == ("zero_bias_corrected",
                                                                                 s2["updates"], None)
    assert rec["restarted_from"] == {"path": str(state1), "sha256": _sha(state1), "total_updates": s1["updates"],
                                     "decay": 0.9, "restarted": {"reason": "decay_changed", "decay": 0.8}}
    m2 = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())
    assert wavg.CARRIED_INPUT not in m2["inputs"]


def test_the_average_reads_the_weights_after_the_value_head_step_scale(tmp_path: Path) -> None:
    """With --value-head-lr-mult the head's post-step weights are set by the value-head post-hook; the average's
    post-hook must run after it. A tail of only the final update (tail start 0.99) must then equal the raw final
    weights exactly; with the hooks in the other order the value head would hold the unscaled step."""
    run = _phase_run(tmp_path)
    train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                     prev_trainer_checkpoint=None,
                     settings=TrainSettings(**_COMMON, value_head_lr_mult=0.25, weight_average="tail",
                                            weight_average_tail_start=0.99))
    train = run / "gen_0001" / "train"
    rec = json.loads((train / "metrics.json").read_text())["summary"]
    assert rec["weight_average"]["points"] == 1
    assert rec["value_head_lr"]["applied"] is True
    avg = torch.load(train / wavg.AVERAGE_MODEL_FILE, weights_only=True)["model"]
    raw = torch.load(train / "model.pt", weights_only=False)["model"]
    assert avg.keys() == raw.keys()
    differ = [k for k in avg if not torch.equal(avg[k], raw[k])]
    assert differ == []


# ---------------------------------------------------------------------------------------------------------------
# (c) + (d) through the driver: which file each consumer read, and a kill between train and the next collect
# ---------------------------------------------------------------------------------------------------------------

class _Killed(Exception):
    pass


def _loop_argv(run: Path, openings: Path, model_config: Path, *extra: str) -> list[str]:
    from tests.test_simple_rl_resume import _argv

    return [*_argv(run, openings, model_config), "--weight-average", "ema", "--weight-average-decay", "0.9", *extra]


def _manifest(run: Path, g: int, stage: str) -> dict[str, Any]:
    return json.loads((run / f"gen_{g:04d}" / stage / "manifest.json").read_text())


def test_driver_plays_the_average_trains_the_raw_and_resumes_after_a_kill_before_collect(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup

    openings, model_config = _setup(tmp_path, monkeypatch)
    straight = tmp_path / "straight"
    assert simple_rl_loop.main(_loop_argv(straight, openings, model_config)) == 0
    t1 = _manifest(straight, 1, "train")
    avg1, raw1 = t1["outputs"][wavg.AVERAGE_OUTPUT]["sha256"], t1["outputs"]["model"]["sha256"]
    assert avg1 != raw1
    c1, c2 = _manifest(straight, 1, "collect"), _manifest(straight, 2, "collect")
    assert c1["inputs"]["checkpoint"]["sha256"] == _manifest(straight, 0, "")["outputs"]["model"]["sha256"]
    # Generation 2's collect played generation 1's AVERAGE ...
    assert c2["inputs"]["checkpoint"]["sha256"] == avg1
    assert Path(c2["inputs"]["checkpoint"]["path"]).name == wavg.AVERAGE_MODEL_FILE
    # ... and generation 2's training restored generation 1's RAW weights and optimizer.
    t2 = _manifest(straight, 2, "train")
    assert t2["inputs"]["init_checkpoint"]["sha256"] == raw1
    assert t2["inputs"]["prev_trainer_checkpoint"]["sha256"] == raw1
    assert t2["inputs"][wavg.CARRIED_INPUT]["sha256"] == t1["outputs"][wavg.AVERAGE_STATE_OUTPUT]["sha256"]
    assert t2["summary"]["weight_average"]["initialised_from"] == "carried_state"
    assert simple_rl_loop.playing_model(straight, 2) == straight / "gen_0002" / "train" / wavg.AVERAGE_MODEL_FILE
    assert simple_rl_loop.sealed_model(straight, 2) == straight / "gen_0002" / "train" / "model.pt"

    killed = tmp_path / "killed"
    real = simple_rl_loop.do_collect

    def die_before_gen2(a: Any, run_dir: Path, g: int) -> None:
        if g == 2:
            raise _Killed
        real(a, run_dir, g)

    monkeypatch.setattr(simple_rl_loop, "do_collect", die_before_gen2)
    with pytest.raises(_Killed):
        simple_rl_loop.main(_loop_argv(killed, openings, model_config))
    monkeypatch.setattr(simple_rl_loop, "do_collect", real)
    assert (killed / "gen_0001" / "train" / "manifest.json").is_file()
    assert not (killed / "gen_0002" / "collect" / "manifest.json").exists()
    # The resume as a fresh process would run it: the driver module re-executed, so nothing the killed attempt held in
    # memory (which generation it trained, which file it meant to play) survives; only the sealed records do.
    simple_rl_loop = importlib.reload(simple_rl_loop)
    assert simple_rl_loop.main(_loop_argv(killed, openings, model_config)) == 0
    assert _manifest(killed, 2, "collect")["inputs"]["checkpoint"]["sha256"] == avg1
    for g in (1, 2):
        for name in ("model.pt", wavg.AVERAGE_MODEL_FILE, wavg.AVERAGE_STATE_FILE):
            a = torch.load(straight / f"gen_{g:04d}" / "train" / name, map_location="cpu", weights_only=False)
            b = torch.load(killed / f"gen_{g:04d}" / "train" / name, map_location="cpu", weights_only=False)
            sa, sb = (x.get("model", x.get("tensors")) for x in (a, b))
            assert sa.keys() == sb.keys()
            assert all(torch.equal(sa[k], sb[k]) for k in sa), (g, name)


def test_evaluate_plays_the_average_of_both_generations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop's arena: candidate = generation g's average, previous = generation g-1's (generation 0's init model
    for g = 1), read off the arguments evaluate_generation receives."""
    from scripts import simple_rl_loop

    run = _phase_run(tmp_path)
    (run / "gen_0000" / "manifest.json").write_text(json.dumps(
        {"outputs": {"model": {"path": "x", "sha256": _sha(run / "gen_0000" / "model.pt")}}}))
    settings = TrainSettings(**_COMMON, weight_average="tail")
    g0 = run / "gen_0000" / "model.pt"
    train_generation(run_dir=run, generation=1, init_checkpoint=g0, prev_trainer_checkpoint=None, settings=settings)
    raw1 = run / "gen_0001" / "train" / "model.pt"
    train_generation(run_dir=run, generation=2, init_checkpoint=raw1, prev_trainer_checkpoint=raw1, settings=settings)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(simple_rl_loop, "evaluate_generation", lambda **kw: seen.append(kw) or {})
    monkeypatch.setattr(simple_rl_loop, "eval_settings", lambda _a: None)
    a = simple_rl_loop.parser().parse_args(["evaluate", "--run-dir", str(run), "--openings-dir", str(tmp_path),
                                            "--generation", "2"])
    simple_rl_loop.do_evaluate(a, run, 2)
    simple_rl_loop.do_evaluate(a, run, 1)
    assert seen[0]["candidate"] == run / "gen_0002" / "train" / wavg.AVERAGE_MODEL_FILE
    assert seen[0]["previous"] == run / "gen_0001" / "train" / wavg.AVERAGE_MODEL_FILE
    assert seen[1]["candidate"] == run / "gen_0001" / "train" / wavg.AVERAGE_MODEL_FILE
    assert seen[1]["previous"] == g0


# ---------------------------------------------------------------------------------------------------------------
# a kill mid-phase after a snapshot: the running average is restored with the rest of the phase
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["tail", "ema"])
def test_a_phase_killed_after_a_snapshot_resumes_to_the_straight_average(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """A kill right after a mid-phase snapshot, resumed, ends equal to the straight run: raw weights and the average.
    ``tail``: the running sum and count are restored. ``ema``: the accumulator AND its update count -- without the count
    the resumed phase would divide by 1 - d^(updates since the resume) instead of 1 - d^(all updates), scaling every
    averaged weight up."""
    from chess_anti_engine.simple_rl import learn as learn_mod
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import Killed, _setup
    from tests.test_simple_rl_snapshots_arms import _argv, _same, _train, _weights

    openings, model_config = _setup(tmp_path, monkeypatch)
    flag = (("--weight-average", "tail", "--weight-average-tail-start", "0.25") if mode == "tail"
            else ("--weight-average", "ema", "--weight-average-decay", "0.9"))
    straight = tmp_path / "straight"
    assert simple_rl_loop.main(_argv(straight, openings, model_config, *flag)) == 0
    summary = json.loads((_train(straight) / "metrics.json").read_text())["summary"]
    n = summary["updates"]
    assert n >= 4
    # tail: a snapshot INSIDE the tail, so the running sum must be restored. ema: mid-phase.
    k1 = wavg.tail_first_update(0.25, n) + 1 if mode == "tail" else n // 2
    assert 1 < k1 < n
    argv = _argv(tmp_path / "killed", openings, model_config, *flag, "--snapshot-updates", str(k1))
    real = learn_mod.write_snapshot

    def die(**kw: Any) -> Any:
        real(**kw)
        raise Killed

    monkeypatch.setattr(learn_mod, "write_snapshot", die)
    with pytest.raises(Killed):
        simple_rl_loop.main(argv)
    monkeypatch.setattr(learn_mod, "write_snapshot", real)
    train = _train(tmp_path / "killed")
    snap = json.loads((train / "snapshots" / f"step_{k1}" / "metrics.json").read_text())["weight_average"]
    assert snap["steps_seen"] == k1
    assert snap["points"] == (2 if mode == "tail" else k1)
    if mode == "ema":
        assert snap["total_updates"] == k1
        assert summary["weight_average"]["total_updates"] == n
    assert simple_rl_loop.main(argv) == 0
    resumed = json.loads((train / "metrics.json").read_text())["summary"]
    assert resumed["resumed_from_snapshot"] == k1
    assert _same(_weights(train / "model.pt"), _weights(_train(straight) / "model.pt"))
    assert _same(_weights(train / wavg.AVERAGE_MODEL_FILE), _weights(_train(straight) / wavg.AVERAGE_MODEL_FILE))
    assert resumed["weight_average"]["points"] == summary["weight_average"]["points"]
    if mode == "ema":
        assert resumed["weight_average"]["total_updates"] == n
        assert resumed["weight_average"]["bias_correction"] == summary["weight_average"]["bias_correction"]


def test_ema_snapshot_count_must_include_the_carry_before_any_tensor_is_restored() -> None:
    model = _Pair()
    _set(model, 0)
    first = wavg.WeightAverage(model, mode="ema", updates=3, decay=0.9)
    for _ in range(3):
        first.update()
    carry = first.carry_state(generation=1)
    current = wavg.WeightAverage(model, mode="ema", updates=4, decay=0.9, start=carry["tensors"], start_total=3)
    _set(model, 1)
    current.update()
    current.update()
    snap = current.state()
    assert snap["total"] == 5
    fresh = wavg.WeightAverage(model, mode="ema", updates=4, decay=0.9, start=carry["tensors"], start_total=3)
    with pytest.raises(RuntimeError, match="snapshot steps 2, expected 3"):
        fresh.restore(snap, expected_steps=3)
    # Dividing by 1-d^2 instead of 1-d^5 inflates every published weight.
    with pytest.raises(RuntimeError, match="total"):
        fresh.restore({**snap, "total": 2})
    assert (fresh.total, fresh.steps) == (3, 0)
    assert all(torch.equal(a, carry["tensors"][k]) for k, a in zip(fresh.keys, fresh.acc, strict=True))
    fresh.restore(snap)
    assert fresh.total == 5
    assert all(torch.equal(a, b) for a, b in zip(fresh.averaged(), current.averaged(), strict=True))


@pytest.mark.parametrize("mode", ["tail", "ema"])
def test_snapshot_refuses_wrong_point_count_or_broadcast_accumulator(mode: str) -> None:
    model = _Pair()
    avg = wavg.WeightAverage(model, mode=mode, updates=4, tail_start=0.5)
    avg.update()
    avg.update()
    snap = avg.state()
    fresh = wavg.WeightAverage(model, mode=mode, updates=4, tail_start=0.5)
    with pytest.raises(RuntimeError, match="points"):
        fresh.restore({**snap, "points": snap["points"] + 1})
    # copy_ would broadcast a single value to the entire bias tensor.
    snap["acc"][-1] = snap["acc"][-1][:1]
    with pytest.raises(RuntimeError, match="accumulator"):
        fresh.restore(snap)
    assert fresh.steps == 0
    assert all(not bool(a.any()) for a in fresh.acc)


def test_an_ema_snapshot_state_from_before_the_bias_correction_is_refused_with_its_cause() -> None:
    """A mid-phase ema snapshot written by the pre-correction code has no update count: a stated refusal, not a bare
    KeyError, and nothing is restored."""
    m = _Pair()
    a = wavg.WeightAverage(m, mode="ema", updates=4, decay=0.9)
    for i in range(2):
        _set(m, i)
        a.update()
    old = {k: v for k, v in a.state().items() if k != "total"}
    fresh = wavg.WeightAverage(m, mode="ema", updates=4, decay=0.9)
    with pytest.raises(RuntimeError, match="written before the ema bias correction"):
        fresh.restore(old)
    assert (fresh.steps, fresh.points, fresh.total) == (0, 0, 0)
    assert all(not bool(acc.any()) for acc in fresh.acc)
    fresh.restore(a.state())  # the same state with its count resumes
    assert (fresh.steps, fresh.points, fresh.total) == (2, 2, 2)
    tail = wavg.WeightAverage(m, mode="tail", updates=4)
    tail.update()
    wavg.WeightAverage(m, mode="tail", updates=4).restore(tail.state())  # tail states never carried a count


# ---------------------------------------------------------------------------------------------------------------
# (e) the lineage check refuses a stage that consumed the wrong file
# ---------------------------------------------------------------------------------------------------------------

def test_a_collect_that_played_the_raw_file_while_averaging_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A consumer that silently kept reading model.pt (here: the collect patched to the raw resolver) seals; the next
    `run` refuses that generation instead of building on it."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup

    openings, model_config = _setup(tmp_path, monkeypatch)
    run = tmp_path / "run"
    with monkeypatch.context() as mp:
        mp.setattr(simple_rl_loop, "playing_model", simple_rl_loop.sealed_model)
        assert simple_rl_loop.main(_loop_argv(run, openings, model_config)) == 0
    with pytest.raises(SystemExit, match=r"gen 2 collect: consumed the wrong weights \(checkpoint .* is generation "
                                         r"1's raw model\.pt; generation 1's play weights are model_avg\.pt"):
        simple_rl_loop.main(_loop_argv(run, openings, model_config))


def _fake_producer(run: Path, g: int, *, average: bool) -> dict[str, str]:
    d = run / f"gen_{g:04d}" / ("" if g == 0 else "train")
    d.mkdir(parents=True, exist_ok=True)
    shas = {"raw": f"{g}raw" + "0" * 59, "average": f"{g}avg" + "0" * 59}
    outputs: dict[str, Any] = {"model": {"path": str(d / "model.pt"), "sha256": shas["raw"]}}
    settings: dict[str, Any] = {}
    if average:
        outputs[wavg.AVERAGE_OUTPUT] = {"path": str(d / wavg.AVERAGE_MODEL_FILE), "sha256": shas["average"]}
        settings["weight_average"] = "tail"
    (d / "manifest.json").write_text(json.dumps({"config": {"settings": settings}, "outputs": outputs}))
    return shas


@pytest.mark.parametrize("average", [True, False])
def test_weight_roles_refuse_the_other_file_in_both_directions(tmp_path: Path, average: bool) -> None:
    from chess_anti_engine.simple_rl.lineage import weight_role_errors

    run = tmp_path / "run"
    _fake_producer(run, 0, average=False)
    s1 = _fake_producer(run, 1, average=average)
    s2 = _fake_producer(run, 2, average=average)
    play1 = s1["average"] if average else s1["raw"]
    play2 = s2["average"] if average else s2["raw"]
    other1 = s1["raw"] if average else s1["average"]

    def errors(stage: str, g: int, **inputs: str) -> list[str]:
        return weight_role_errors(run, g, stage, {"inputs": {k: {"path": "p", "sha256": v} for k, v in inputs.items()}})

    assert errors("collect", 2, checkpoint=play1) == []
    assert errors("train", 2, init_checkpoint=s1["raw"], prev_trainer_checkpoint=s1["raw"]) == []
    assert errors("eval", 2, candidate=play2, previous=play1) == []
    bad = errors("collect", 2, checkpoint=other1)
    assert len(bad) == 1
    assert ("it averaged, so its average plays" if average else "it did not average, so model.pt plays") in bad[0]
    if average:
        assert "is generation 1's raw model.pt" in bad[0]
        # Training restores the raw weights: a train stage that restored the average is refused.
        assert "training restores the raw weights" in errors("train", 2, init_checkpoint=s1["average"])[0]
        assert len(errors("eval", 2, candidate=s2["raw"], previous=play1)) == 1
        assert len(errors("eval", 2, candidate=play2, previous=s1["raw"])) == 1
    else:
        assert "neither of its sealed files" in bad[0]
    # Generation 0 plays its init model; a producer not sealed in this run is not judged.
    assert errors("collect", 1, checkpoint=f"0raw{'0' * 59}") == []
    assert len(errors("collect", 1, checkpoint=s1["raw"])) == 1
    assert errors("collect", 4, checkpoint="anything") == []


def test_playing_output_reads_the_sealed_record(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _fake_producer(run, 0, average=False)
    _fake_producer(run, 1, average=True)
    _fake_producer(run, 2, average=False)
    assert wavg.playing_output(run, 0) == (run / "gen_0000" / "model.pt", "model")
    assert wavg.playing_output(run, 1) == (run / "gen_0001" / "train" / wavg.AVERAGE_MODEL_FILE, wavg.AVERAGE_OUTPUT)
    assert wavg.playing_output(run, 2) == (run / "gen_0002" / "train" / "model.pt", "model")
    assert wavg.raw_output(run, 1) == (run / "gen_0001" / "train" / "model.pt", "model")
    with pytest.raises(ValueError, match="not sealed"):
        wavg.playing_output(run, 3)
    # A leftover EMA seal cannot turn a tail into a carry.
    tail = _manifest(run, 1, "train")
    tail["outputs"][wavg.AVERAGE_STATE_OUTPUT] = {"sha256": "stale"}
    with pytest.raises(ValueError, match="seals weight_average_state"):
        wavg.recorded_mode(tail)
    # A record whose settings and outputs disagree is refused, never guessed.
    m = json.loads((run / "gen_0002" / "train" / "manifest.json").read_text())
    m["config"]["settings"]["weight_average"] = "ema"
    (run / "gen_0002" / "train" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="does not seal"):
        wavg.playing_output(run, 2)


# ---------------------------------------------------------------------------------------------------------------
# (f) batch-norm-style running statistics are refused, never silently averaged
# ---------------------------------------------------------------------------------------------------------------

class _RunningMeanNorm(torch.nn.Module):
    """A BatchNorm-like module that is not a torch BatchNorm: it keeps a running mean buffer."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.get_buffer("running_mean")


@pytest.mark.parametrize("extra", [lambda: torch.nn.BatchNorm1d(4), lambda: _RunningMeanNorm(4)])
def test_a_model_with_running_statistics_is_refused(extra: Any) -> None:
    trainer = _trainer(TrainSettings(device="cpu"))
    assert wavg.running_statistics(trainer.model) == []  # the simple loop's net keeps none
    trainer.model.add_module("norm_extra", extra())
    assert wavg.running_statistics(trainer.model)
    with pytest.raises(ValueError, match="running statistics"):
        wavg.WeightAverage(trainer.model, mode="tail", updates=6)


def test_production_and_scratch_configs_keep_no_running_statistics() -> None:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig, build_model
    from chess_anti_engine.uci.model_loader import model_config_from_arch
    from tests.test_simple_rl_value_head_lr import S256X8

    cfg = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **dataclasses.asdict(ModelConfig()),
                                  **S256X8})
    assert wavg.running_statistics(build_model(cfg)) == []


# ---------------------------------------------------------------------------------------------------------------
# pinning and the resume key
# ---------------------------------------------------------------------------------------------------------------

def test_cli_flags_reach_the_settings_and_are_pinned_with_legacy_defaults(tmp_path: Path) -> None:
    from scripts import simple_rl_loop

    for k, v in wavg.OFF_SETTINGS.items():
        assert simple_rl_loop.ADDED_SINCE_PINNING[k] == v
    run = tmp_path / "r"
    run.mkdir()
    common = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path / "o"), "--generations", "1"]
    p = simple_rl_loop.parser()
    off = p.parse_args(common)
    s = simple_rl_loop.train_settings(off, run)
    assert (s.weight_average, s.weight_average_tail_start, s.weight_average_decay) == ("off", 0.0, 0.99)
    on = p.parse_args([*common, "--weight-average", "ema", "--weight-average-decay", "0.995"])
    s = simple_rl_loop.train_settings(on, run)
    assert (s.weight_average, s.weight_average_decay) == ("ema", 0.995)
    simple_rl_loop.check_run_config(off, run)
    path = run / simple_rl_loop.RUN_CONFIG
    stored = json.loads(path.read_text())
    for k in wavg.OFF_SETTINGS:
        del stored["settings"][k]  # a run pinned by code that predates the flags
    path.write_text(json.dumps(stored))
    simple_rl_loop.check_run_config(off, run)  # resolves to off: not a change
    assert json.loads(path.read_text())["changes"] == []
    with pytest.raises(SystemExit, match="weight_average"):
        simple_rl_loop.check_run_config(on, run)
    allowed = p.parse_args([*common, "--weight-average", "ema", "--weight-average-decay", "0.995",
                            "--allow-config-change"])
    simple_rl_loop.check_run_config(allowed, run)
    diff = json.loads(path.read_text())["changes"][-1]["diff"]
    assert diff["weight_average"] == {"was": "off", "now": "ema"}
    assert diff["weight_average_decay"] == {"was": 0.99, "now": 0.995}


def test_resume_key_is_unchanged_with_averaging_off_and_keyed_otherwise(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl import learn

    (tmp_path / "init.pt").write_bytes(b"x")
    (tmp_path / "probe.npz").write_bytes(b"p")
    (tmp_path / "carried.pt").write_bytes(b"c")
    (tmp_path / "gen_0001" / "collect").mkdir(parents=True)
    (tmp_path / "gen_0001" / "collect" / "manifest.json").write_text("{}")

    def key(settings: TrainSettings, **kw: Any) -> str:
        return learn.snapshot_resume_key(settings=settings, generation=1, init_checkpoint=tmp_path / "init.pt",
                                         prev_trainer_checkpoint=None, run_dir=tmp_path, gens=[1],
                                         probe_path=tmp_path / "probe.npz",
                                         batches=[(np.arange(4), np.zeros(0, np.int64))], **kw)

    base = TrainSettings(device="cpu")
    real_asdict = learn.asdict

    def old_asdict(obj: Any) -> dict[str, Any]:  # the settings as code without the fields hashed them
        d = real_asdict(obj)
        for k in wavg.OFF_SETTINGS:
            del d[k]
        return d

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(learn, "asdict", old_asdict)
        before = key(base)
    assert key(base) == before
    tail = dataclasses.replace(base, weight_average="tail")
    assert key(tail) != before
    assert key(dataclasses.replace(tail, weight_average_tail_start=0.75)) != key(tail)
    ema = dataclasses.replace(base, weight_average="ema")
    assert key(ema, carried_average=tmp_path / "carried.pt") != key(ema)
