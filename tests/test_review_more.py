"""Side branch only: more of a reviewer's questions about the players that stay."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.simple_rl import compiled_forward as cf
from tests import test_players_stay as t
from tests.test_collect_compiled_forward import _net, _wrapped
from tests.test_players_ahead import seen as seen
from tests.test_players_stay import before as before
from tests.test_players_stay import sealed as sealed


@t.loaded_net
def test_what_is_due_after_a_play_is_done_once(before: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    at, said = t._copy(before, tmp_path / "at"), []
    with t._crew(before, at) as crew:
        assert crew.unfit() is None
        for g in (2, 3, 4):
            log = tmp_path / f"{g}.log"
            log.touch()
            crew.begins(t._drawn(before, at, g), str(log))
            crew.passes_on = lambda g=g: said.append((g, crew.at_rest))
            crew.says(str(log))
            t._collects(before, at, g, crew, beside=g != 3)
    with capsys.disabled():
        print("\nSAW passes_on called for (generation, all idle by then):", said)
    assert said == [(2, True), (3, True), (4, True)]


def test_a_net_with_a_weight_that_is_no_number(seen: list[int], capsys: pytest.CaptureFixture[str]) -> None:
    running = DirectGPUEvaluator(_wrapped(FastForward(_net(5)), seen), device="cpu", max_batch=8, use_amp=False, legal_bf16=False, compiled_sizes=(4, 8))
    net: Any = _net(6)
    with torch.no_grad():
        net.policy_own.underpromo.bias[0] = float("nan")
    refused = None
    try:
        cf.takes(running, net)
    except cf.NotCompiled as exc:
        refused = str(exc)
    with capsys.disabled():
        print("\nSAW takes() of a net with one NaN in the underpromotions refused:", refused)
    if refused is None:
        from chess_anti_engine.encoding.model_inputs import encode_positions_batch_for_model
        from chess_anti_engine.simple_rl import collect
        from tests.test_collect_compiled_forward import LINES
        import chess
        import numpy as np

        boards = collect._start_positions([{"line": x} for x in LINES])
        planes = encode_positions_batch_for_model(net, boards)
        try:
            says = str(cf.start(running, (4, 8), boards, planes, cf.exact_answers(net, planes, "cpu", chunk=4)))
        except cf.NotCompiled as exc:
            says = f"REFUSED {exc}"
        promotes = [chess.Board("7k/P7/8/8/8/8/8/K7 w - - 0 1")]
        x = encode_positions_batch_for_model(net, promotes)
        rows, moves = cf.legal_moves(promotes)
        policy = running.evaluate_encoded(x)[0]
        with capsys.disabled():
            print("SAW start() with it:", says)
            print("SAW moves that are no number where a pawn can promote:", int(np.isnan(policy[rows, moves]).sum()), "of", len(moves))
