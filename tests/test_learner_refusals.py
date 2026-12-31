"""The learn step refuses a setting that nothing would read, or that only the Trainer would refuse after a whole collect;
its files are on the disk before the seal that vouches for them; and probe.npz is written whole or not at all."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.common import sha256_file
from chess_anti_engine.simple_rl.learn import TrainSettings
from scripts import simple_rl_loop
from tests.simple_rl_helpers import save_tiny_checkpoint, tiny_model_config
from tests.test_simple_rl_learn import _write_generation

NAN = float("nan")
# The settings that the self-play line trains with, as its sealed manifests hold them (generations 615 to 2404, the same in all).
LINE: dict[str, Any] = {
    "accum_steps": 1, "adopt_checkpoint_optimizer_hparams": False, "allow_capped_collect_rows": False,
    "aurora_polar_dtype": None, "aurora_polar_method": None, "aurora_polar_steps": None, "aurora_pp_beta": None,
    "aurora_pp_iterations": None, "aux_weight_decay": None, "batch_size": 512, "device": "cuda", "grad_clip": "zclip",
    "holdout_frac": 0.05, "init_optimizer_state": "fresh", "kl_policy": 0.0, "kl_reference": None, "kl_wdl": 0.0,
    "lr": 0.00025, "lr_floor": None, "lr_schedule": "flat", "matrix_lr_multiplier": None,
    "matrix_optimizer_scope": "default", "matrix_weight_decay": None, "mirror_prob": 0.5,
    "mirror_rule": "no_castling_rights", "optimizer": "nadamw", "optimizer_hparams_resolved": None,
    "optimizer_hparams_source": "trainer", "optimizer_state": "continue", "pack_window": False, "passes": None,
    "policy_prior_mix": 1.0, "policy_target_temp": 1.0, "presentations": 2, "prior_mix_reference": None,
    "prior_mix_source": "reference", "probe_rows": 2048, "reapply_optimizer_hparams": True,
    "sample_with_replacement": False, "seed": 2026120601, "sibling_chunk_pairs": 64, "sibling_dir": None,
    "sibling_loss": "diff", "sibling_order_margin": None, "sibling_order_min_dq": None, "sibling_rows": 128,
    "sibling_unit": "pairs", "sl_mix_dir": None, "sl_mix_frac": 0.0, "sl_mix_max_rows": 1000000, "snapshot_rows": [],
    "snapshot_updates": [125], "trunk_grad_probe": True, "updates": 0, "use_amp": True, "value_draw_source": "net",
    "value_game_weighting": "sqrt", "value_head_lr_mult": 0.5, "value_outcome_weight": 1.0, "value_rows_per_game": 0,
    "value_search_source": "survivor_q", "value_search_weight": 0.0, "w_policy": 1.0, "w_sibling": 0.0, "w_wdl": 0.25,
    "warmup_start": 0.0, "warmup_steps": 500, "weight_average": "ema", "weight_average_decay": 0.996,
    "weight_average_tail_start": 0.0, "weight_decay_mode": "weight_decay", "window": None, "zclip_max_norm": None,
}


def test_the_lines_settings_pass_and_reach_the_trainer_unchanged() -> None:
    settings = TrainSettings(**LINE)
    settings.validate()
    assert learn.recorded_settings(settings) == LINE
    made = learn.trainer_kwargs(settings)
    assert (made["lr"], made["lr_eta_min"], made["warmup_steps"], made["warmup_lr_start"], made["lr_T0"]) == (
        0.00025, 0.00025, 500, 0.0, 10**9)
    assert (made["optimizer"], made["policy_target_temp"], made["search_wdl_frac"]) == ("nadamw", 1.0, 0.0)


@pytest.mark.parametrize(("kwargs", "match"), [
    # nothing reads it
    ({"lr_floor": 1e-5}, "lr_floor 1e-05 with lr_schedule flat would be ignored"),
    ({"lr": 1e-5, "lr_floor": 3e-5}, "lr_floor 3e-05 with lr_schedule flat would be ignored"),
    ({"warmup_start": 1e-6}, "warmup_start 1e-06 is read only with warmup_steps > 0"),
    ({"value_search_source": "stored_search_wdl"}, "value_search_source 'stored_search_wdl' is read only with"),
    ({"value_draw_source": "zero"}, "value_draw_source 'zero' is read only with"),
    ({"value_draw_source": "zero", "value_search_weight": 1.0, "value_search_source": "stored_search_wdl"},
     "value_draw_source 'zero' is read only with"),
    ({"prior_mix_source": "actor"}, "prior_mix_source 'actor' is read only with"),
    ({"prior_mix_reference": "nowhere.pt"}, "prior_mix_reference 'nowhere.pt' is read only with"),
    ({"prior_mix_reference": "nowhere.pt", "prior_mix_source": "actor", "policy_prior_mix": 0.5},
     "prior_mix_reference 'nowhere.pt' is read only with"),
    ({"kl_reference": "nowhere.pt"}, "kl_reference 'nowhere.pt' is read only with"),
    # the Trainer refuses it, or trains with it, after a whole collect
    *(({name: bad}, f"{name} must be a finite number") for name in ("lr", "lr_floor", "warmup_start")
      for bad in (NAN, float("inf"), -1e-5)),
    *(({"optimizer": "aurora", name: bad}, f"{name} must be a finite number")
      for name in ("matrix_lr_multiplier", "matrix_weight_decay", "aux_weight_decay") for bad in (NAN, -1.0)),
    ({"lr": 0.0}, "lr must be a finite number > 0"),
    ({"optimizer": "aurora", "matrix_lr_multiplier": 0.0}, "matrix_lr_multiplier must be a finite number > 0"),
    ({"warmup_steps": -3}, "warmup_steps must be >= 0"),
    ({"optimizer": "nadmw"}, "optimizer must be one of"),
    ({"optimizer_state": "contniue"}, "optimizer_state must be one of"),
    ({"weight_decay_mode": "sode"}, "weight_decay_mode must be one of"),
    *(({"policy_target_temp": bad}, "policy_target_temp must be finite") for bad in (0.0, -1.0, 0.001, 15.0, NAN)),
])
def test_a_setting_that_does_nothing_or_fails_late_is_refused(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        TrainSettings(**kwargs).validate()


@pytest.mark.parametrize("kwargs", [
    {},
    {"lr": 3e-6, "lr_floor": 3e-6},  # as many recorded runs say it
    {"lr_floor": 0.0, "lr_schedule": "cosine-phase"},
    {"warmup_start": 1e-6, "warmup_steps": 10},
    {"value_search_source": "stored_search_wdl", "value_search_weight": 0.5},
    {"value_draw_source": "zero", "value_search_weight": 0.5},
    {"prior_mix_source": "actor", "policy_prior_mix": 0.5},
    {"prior_mix_reference": "net.pt", "policy_prior_mix": 0.5},
    {"kl_reference": "net.pt", "kl_policy": 0.1},
    {"kl_reference": "net.pt", "kl_wdl": 0.1},
    {"sl_mix_dir": "corpus"},  # a run may pause its mix (tests/test_simple_rl_sl_cursor.py)
    {"optimizer": "Aurora", "matrix_lr_multiplier": 20.0, "matrix_weight_decay": 0.0},
    {"weight_decay_mode": "soda"},
    {"policy_target_temp": 0.5}, {"policy_target_temp": 4.0},
])
def test_a_setting_that_is_read_passes(kwargs: dict[str, Any]) -> None:
    TrainSettings(**kwargs).validate()


@pytest.mark.parametrize(("flag", "value", "match"), [
    ("lr", "nan", "lr must be"), ("lr-floor", "1e-6", "lr_floor"), ("warmup-start", "1e-6", "warmup_start"),
    ("optimizer", "nadmw", "optimizer must be"), ("train-target-temp", "0", "policy_target_temp"),
    ("value-search-source", "stored_search_wdl", "value_search_source"), ("prior-mix-source", "actor", "prior_mix_source"),
    ("prior-mix-reference", "nowhere.pt", "prior_mix_reference"), ("kl-reference", "nowhere.pt", "kl_reference"),
])
def test_the_loop_refuses_it_before_the_run_is_pinned(tmp_path: Path, flag: str, value: str, match: str) -> None:
    run = tmp_path / "run"
    with pytest.raises(ValueError, match=match):
        simple_rl_loop.main(["run", "--run-dir", str(run), "--openings-dir", str(tmp_path), "--random-init", "--device",
                             "cpu", "--generations", "1", "--no-eval", "--batch-size", "8", f"--{flag}", value])
    assert not run.exists()


def test_the_names_of_the_optimizers_are_the_trainers() -> None:
    with pytest.raises(ValueError, match=re.escape(f"Supported: {', '.join(learn.OPTIMIZERS)}") + "$"):
        learn.build_trainer(tiny_model_config(), TrainSettings(device="cpu", optimizer="nadmw"), log_dir=None)


def _phase(tmp_path: Path) -> Callable[..., Path]:
    """A run whose first generation can be trained as the line trains, on a CPU and with small numbers."""
    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    net = save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    _write_generation(run, 1, 32)
    settings = replace(TrainSettings(**LINE), device="cpu", use_amp=False, batch_size=8, holdout_frac=0.25,
                       snapshot_updates=(2,), warmup_steps=2, value_game_weighting="position")  # no games.jsonl here

    def trains(**kw: Any) -> Path:
        learn.train_generation(run_dir=run, generation=1, init_checkpoint=net, prev_trainer_checkpoint=None,
                               settings=settings, **kw)
        return run
    return trains


@pytest.mark.parametrize("by_hand", [True, False])
def test_the_files_are_on_the_disk_before_the_seal_that_vouches_for_them(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_hand: bool) -> None:
    """Driven by hand the manifest is all there is. A supervisor that never resumes a partial phase syncs before its own
    receipt (tests/test_vo.py), so its learn step does no second sync."""
    synced: list[dict[str, str]] = []

    def durable(root: Path, paths: list[Path]) -> str:
        assert paths == [root]
        assert not (root / "manifest.json").exists()
        synced.append({str(p): sha256_file(p) for p in root.rglob("*") if p.is_file()})
        return "syncfs"

    monkeypatch.setattr(learn, "_make_durable", durable, raising=False)
    run = _phase(tmp_path)(**({} if by_hand else {"resume_files": False}))
    sealed = json.loads((run / "gen_0001/train/manifest.json").read_text())["outputs"]
    assert {"model", "presented", "model_avg", "snapshot_2_model"} <= set(sealed)
    if not by_hand:
        assert synced == []
        return
    [before] = synced
    assert {ref["path"]: before.get(ref["path"]) for ref in sealed.values()} == {
        ref["path"]: ref["sha256"] for ref in sealed.values()}


def test_a_kill_while_the_probe_is_written_leaves_no_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Killed(BaseException):
        pass

    def torn(target: Any, **_: Any) -> None:
        half = b"PK\x03\x04 half of it"
        if hasattr(target, "write"):
            target.write(half)
        else:
            Path(target).write_bytes(half)
        raise Killed

    trains = _phase(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(np, "savez", torn)
        with pytest.raises(Killed):
            trains()
    assert not (tmp_path / "run" / "probe.npz").exists()
    run = trains()  # and the next try makes it
    with np.load(run / "probe.npz") as z:
        assert (str(z["source"]), z["x"].shape[1:], z["x"].shape[0] == z["legal_mask"].shape[0] > 0) == (
            "holdout", (175, 8, 8), True)


def test_the_probe_has_the_bytes_that_it_always_had(tmp_path: Path) -> None:
    arrays: dict[str, Any] = {"x": np.arange(24, dtype=np.float32).reshape(2, 3, 4), "legal_mask": np.ones((2, 5), np.uint8),
              "source": np.asarray("holdout")}
    np.savez(tmp_path / "old.npz", **arrays)
    learn.write_probe(tmp_path / "probe.npz", **arrays)
    assert (tmp_path / "probe.npz").read_bytes() == (tmp_path / "old.npz").read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["old.npz", "probe.npz"]
