"""CPU-only checks. Both GPU consumers and the device probe are stubbed."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from chess_anti_engine.model import ModelConfig, TiedPassModelConfig, build_model, checkpoint_arch
from chess_anti_engine.simple_rl import collect, learn
from chess_anti_engine.simple_rl.weight_average import CARRY_FORMAT, WeightAverage
from scripts import rl_tied_phase as producer
from scripts import tied_phase_checks as audit


def _reject(call, message: str) -> None:
    try:
        call()
    except ValueError as error:
        if message not in str(error):
            raise
        return
    raise AssertionError(f"unexpected acceptance of {message}")


def test_only_a_fresh_positive_decision_admits() -> None:
    with (patch.object(producer, "require_gpu_idle") as gate,
          patch.object(producer, "sys", modules={}) as system,
          patch.object(producer, "os", environ={}) as env):
        for name in (producer.ENV_TEST, producer.ENV_PASSED, producer.ENV_ALLOW):
            env.environ = {name: ""}
            _reject(producer._gate, "fresh GPU check")
        env.environ = {}
        system.modules = {"torch": object()}
        _reject(producer._gate, "torch")
        gate.assert_not_called()
        system.modules = {}
        for decision in ("OK allowed", "OK cpu-only", "OK no-gpu", "OK inherited"):
            gate.return_value.status = decision
            _reject(producer._gate, "admission")
        gate.return_value.status = "OK"
        producer._gate()
        gate.assert_called_with("rl_tied_phase", device="cuda")
        gate.side_effect = SystemExit(8)
        try:
            producer._gate()
        except SystemExit as error:
            if error.code != 8:
                raise
            return
        raise AssertionError("lost refusal")


def test_fresh_phase_consumes_the_right_parent_files(tmp_path: Path) -> None:
    loop = tmp_path / "loop"
    loop.mkdir()
    prev = loop / "gen_0247"
    phase = Mock(g=248, loop=loop, prev=prev, d=loop / "gen_0248",
                 start={"train_jsonl": str(tmp_path / "train.jsonl"), "pause": str(tmp_path / "pause")})
    phase.train_check.return_value = {"updates": 256}
    phase.receipt.return_value = {"gate": 0.25}
    with (patch.object(producer, "_settings", return_value=("collect", "train")),
          patch.object(producer, "_controls"), patch.object(producer, "_weights", return_value=0.25),
          patch.object(collect, "collect_generation", autospec=True) as c,
          patch.object(learn, "train_generation", autospec=True) as t):
        assert producer._produce(phase, tmp_path, "test") == {"updates": 256, "gate": 0.25}
        c.assert_called_once_with(gen_dir=phase.d / "collect", generation=248, checkpoint=prev / "train/model_avg.pt",
                                  train_jsonl=tmp_path / "train.jsonl", pause_markers=(tmp_path / "pause",),
                                  settings="collect")
        t.assert_called_once_with(run_dir=loop, generation=248, init_checkpoint=prev / "train/model.pt",
                                  prev_trainer_checkpoint=prev / "train/model.pt", settings="train")
        assert audit.read(phase.d / "phase.json") == {"gate": 0.25}
        try:
            producer._produce(phase, tmp_path, "test")
        except FileExistsError:
            assert c.call_count == t.call_count == 1
            return
        raise AssertionError("replayed occupied generation")


def test_tied_gate_and_true_ema(tmp_path: Path) -> None:
    base = ModelConfig(embed_dim=16, num_layers=8, num_heads=2, smolgen_hidden_channels=4,
                       smolgen_hidden_sz=16, smolgen_gen_sz=16)
    cfg = TiedPassModelConfig(**asdict(base), loop_start=2, loop_length=4, loop_passes=2)
    model = build_model(cfg)
    weights = model.state_dict()
    weights["loop_gates"].fill_(0.25)
    keys = WeightAverage(model, mode="ema", updates=1).keys
    carry = {"mode": "ema", "accumulator": CARRY_FORMAT, "generation": 248, "decay": 0.996,
             "total_updates": 1, "tensors": {k: weights[k].double() * (1 - 0.996) for k in keys}}
    payload = {"arch": checkpoint_arch(cfg), "model": weights}
    torch.save(payload, tmp_path / "model_avg.pt")
    slot = {"step": torch.tensor(1), "exp_avg_sq": torch.tensor([0.01]),
            "exp_avg": torch.tensor([0.001]), "mu_product": torch.tensor(0.3)}
    torch.save({**payload, "step": 123, "opt_param_names": ["loop_gates"], "opt": {"state": {0: slot}}},
               tmp_path / "model.pt")
    torch.save(carry, tmp_path / "weight_average_state.pt")
    arch = json.loads(json.dumps(payload["arch"]))
    summary = {"end_step": 123, "updates": 1, "weight_average": {"total_updates": 1}}

    (tmp_path / "train").mkdir()
    (tmp_path / "train/manifest.json").write_text(json.dumps({"summary": {"weight_average": {"total_updates": 0}}}))

    def observed() -> float | None:
        return producer._weights(tmp_path, arch, 248, summary, tmp_path)

    assert observed() == 0.25
    raw_path = tmp_path / "model.pt"
    good = raw_path.read_bytes()
    for value in (0, float("nan"), float("inf")):
        changed = torch.load(raw_path, map_location="cpu", weights_only=True)
        changed["model"]["loop_gates"].fill_(value)
        torch.save(changed, raw_path)
        _reject(observed, "inactive raw gate")
        raw_path.write_bytes(good)
    for key, value in (("step", 2), ("step", float("inf")), ("exp_avg_sq", 0), ("exp_avg_sq", float("inf")),
                       ("exp_avg", float("nan")), ("mu_product", -0.1)):
        changed = torch.load(raw_path, map_location="cpu", weights_only=True)
        changed["opt"]["state"][0][key] = torch.tensor(value)
        torch.save(changed, raw_path)
        _reject(observed, "missing gate updates")
        raw_path.write_bytes(good)
    weights["loop_gates"].zero_()
    torch.save(payload, tmp_path / "model_avg.pt")
    _reject(observed, "bad EMA loop_gates")


def test_audit_refuses_mislabeled_playthroughs_and_duplicate_games(tmp_path: Path) -> None:
    path = tmp_path / "games.jsonl"
    rs = {"side": "white", "played_out": True, "wrong": False, "value": -0.92}
    game = {"rows": 3, "total_plies": 44, "start_ply": 4, "game_id": 1, "resign": rs,
            "resolution": "mate", "result": "1-0"}
    path.write_text(json.dumps(game))
    _reject(lambda: audit.game_counts(path, {}), "adjudication")
    rs["wrong"] = True
    path.write_text((json.dumps(game) + "\n") * 2)
    _reject(lambda: audit.game_counts(path, {}), "duplicate game")
    for places in ((5, 5), (5, None), (None, 5)):
        path.write_text("".join(json.dumps({**game, "dole_index": i}) + "\n" for i in places))
        _reject(lambda: audit.game_counts(path, {}), "duplicate game")
    path.write_text("".join(json.dumps({**game, "dole_index": i}) + "\n" for i in (5, 6)))
    _reject(lambda: audit.game_counts(path, {}), "game or row count")  # two games, but not 3,840
    for gate in (0.0, None, float("nan")):
        _reject(lambda value=gate: audit.Phase.receipt(Mock(line="T", TIED_LINE="T"), value), "unlearned")


def test_opening_allocation_uses_worker_stride():
    openings = [{"id": str(i), "book": i % 2 + 1} for i in range(3840)]
    rows = [json.dumps({"dole_index": i, "opening_id": str(6*i+1), "book": 2}).encode() for i in reversed(range(640))]
    audit.check_openings(openings, rows, 1)
    _reject(lambda: audit.check_openings(openings, rows, 0), "opening_id")
    _reject(lambda: audit.check_openings(openings, rows[1:], 1), "missing opening")
    _reject(lambda: audit.check_openings(openings, [rows[1], *rows[1:]], 1), "opening allocation")
