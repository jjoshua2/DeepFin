from __future__ import annotations

from tests.script_loading import load_script_module


def _load_match_module():
    return load_script_module("match_checkpoints.py", "match_checkpoints_test_module")


def test_safe_log_label_removes_path_separators() -> None:
    module = _load_match_module()

    assert module._safe_log_label("../best model/a") == "best_model_a"
    assert module._safe_log_label("...") == "model"


import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402


@pytest.mark.parametrize(("extra", "rule"), [([], "threefold"), (["--draw-rule", "claimable"], "claimable")])
def test_the_draw_rule_reaches_the_match_and_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], rule: str,
) -> None:
    """#1604: the rule is passed to play_match_batch and written into the result log."""
    import chess_anti_engine.utils.gpu_gate as gate
    from chess_anti_engine.selfplay.match import MatchStats

    module = _load_match_module()
    seen: dict[str, object] = {}

    def fake_play(*_a: object, **kw: object) -> MatchStats:
        seen.update(kw)
        return MatchStats(games=2, max_plies=300, a_win=1, a_draw=0, a_loss=1, a_as_white=1, a_as_black=1,
                          draw_rule=str(kw["draw_rule"]))

    monkeypatch.setattr(gate, "require_gpu_idle", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "load_model_from_checkpoint", lambda *_a, **_k: object())
    monkeypatch.setattr(module, "play_match_batch", fake_play)
    monkeypatch.setattr("sys.argv", ["match_checkpoints.py", "--a", "a.pt", "--b", "b.pt", "--games", "2",
                                     "--device", "cpu", "--log-dir", str(tmp_path), *extra])
    module.main()
    assert seen["draw_rule"] == rule
    (log,) = tmp_path.glob("*.json")
    assert json.loads(log.read_text())["draw_rule"] == rule
