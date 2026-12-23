"""The trunk's links through the code that a run uses: random init, shared collect, replay training, collect again.

``test_trunk_parts.py`` tests the module. This file tests that the links reach the network of a real collect (spawned
search workers, one evaluator owner) and of the ``replay`` command. The probe is a second net with the SAME weights
whose board channels read zero (``blank_board``): as long as the links' tables are zero both must play the same games,
and once they are trained they must not.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.encoding.lc0 import LC0_HISTORY_ROOT_LEGACY_META
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.utils.architecture import TrunkParts
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish
from tests.test_simple_rl_collect_procs import _openings, _settings
from tests.test_simple_rl_replay import HOLDOUT, _argv, _sources_file

PARTS = TrunkParts(pair_links=True, pair_channels=4, link_query_key=True, policy_link=True, edge_channels=4,
                   edge_sites=(0,), edge_hidden=8, output_gate=True, gated_ffn=True, pre_norm=True)
# Both forms without the policy link, so that only the links in the attention can make the games differ.
IN_ATTENTION = replace(PARTS, policy_link=False)
MIXED = replace(IN_ATTENTION, edge_channels=0, edge_sites=(), edge_hidden=0, mixed_only=True, raw_by_constants=True)
BT6 = replace(MIXED, mixed_only=False, raw_by_constants=False, weight_board_only=True, head_scale=True, input_norm=True)


def _shared_collect(run: Path, checkpoint: Path, openings: Path) -> dict[str, Any]:
    gen = run / "gen_0001" / "collect"
    settings = replace(_settings(2), collect_evaluator="shared", collect_coalesce_rows=-1, max_plies=10)
    collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint, train_jsonl=openings, settings=settings)
    manifest = json.loads((gen / "manifest.json").read_text())
    return {"dir": gen, "parts": manifest["config"]["arch"]["trunk_parts"],
            "content": content_digest(gen)["content_sha256"], "stats": manifest["stats"]}


def _blank_twin(checkpoint: Path, target: Path) -> Path:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["arch"]["trunk_parts"]["blank_board"] = True
    torch.save(payload, target)
    return target


@pytest.mark.parametrize("parts", [PARTS, IN_ATTENTION, MIXED, BT6], ids=["E6", "E6 without the policy link", "mixed+raw", "BT6"])
def test_links_work_in_the_shared_collect_and_in_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: TrunkParts) -> None:
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    openings = _openings(tmp_path)
    config = tmp_path / "links.json"
    config.write_text(json.dumps({**TINY_ARCH, "num_layers": 2, "use_smolgen": False, "trunk_parts": parts.payload(),
                                  "input_history_encoding": LC0_HISTORY_ROOT_LEGACY_META}))

    run = tmp_path / "source"
    first = simple_rl_loop.init_run(run, init_checkpoint=None, random_init=True, model_config=str(config),
                                    arch_from=None, seed=4)
    fresh = torch.load(first, map_location="cpu", weights_only=True)
    assert fresh["arch"]["_schema_version"] == 22
    tables = ("const", "query", "key", *(("policy",) if parts.policy_link else ()),
              *(("raw",) if parts.raw_by_constants else ("sites.0.read.weight", "sites.0.down.weight") if parts.edge_sites else ()))
    assert not any(fresh["model"][f"pair_links.{t}"].any() for t in tables)

    # New net: the links are there and still say nothing, so the blank twin plays the same games.
    source = _shared_collect(run, first, openings)
    assert source["parts"]["pair_links"] is True
    twin = _shared_collect(tmp_path / "twin", _blank_twin(first, tmp_path / "blank0.pt"), openings)
    assert twin["parts"]["blank_board"] is True
    assert twin["content"] == source["content"]

    # The replay command trains every table on the collected rows.
    (run / "run_config.json").write_text(json.dumps({"settings": {"holdout_frac": HOLDOUT}}))
    out = tmp_path / "out"
    assert simple_rl_loop.main(_argv(out, _sources_file(tmp_path, run, [1]), config, "--lr", "1e-2")) == 0
    trained = simple_rl_loop.playing_model(out / "run", 1)
    after = torch.load(trained, map_location="cpu", weights_only=True)
    for table in tables:
        assert after["model"][f"pair_links.{table}"].any(), f"{table} is still zero after the replay"

    # Trained net: the games now depend on the board channels, through the shared collect's own evaluator.
    played = _shared_collect(tmp_path / "trained", trained, openings)
    blank = _shared_collect(tmp_path / "trained_blank", _blank_twin(trained, tmp_path / "blank1.pt"), openings)
    assert played["content"] != blank["content"]
