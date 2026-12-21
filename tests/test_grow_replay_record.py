"""Run GR's reader (docs/experiments/2026-12-21-grow-12-blocks-replay.md): the rule's three outcomes at their edges, the
contrast and its interval on planted differences, and the record's figures against the tool's constants. Numpy only."""

from __future__ import annotations

import importlib.util
import math
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
SLUG = "2026-12-21-grow-12-blocks-replay"


@pytest.fixture(scope="module")
def tool() -> Any:
    loader = SourceFileLoader("gr_tool", str(RECORDS / "source" / SLUG / "gr_tool.py.txt"))
    spec = importlib.util.spec_from_loader("gr_tool", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _losses(tool: Any, shift: dict[str, float], games: int = 400, rows: int = 20) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """One loss per row and arm: a shared part, noise per game and arm, and each arm's planted shift (exact in the mean)."""
    rng = np.random.default_rng(0)
    inverse = np.repeat(np.arange(games), rows)
    shared = rng.normal(1.2, 0.5, inverse.size)
    out = {}
    for arm in tool.ARMS:
        noise = np.repeat(rng.normal(0, 0.05, games), rows)
        out[f"{arm}_w24"] = shared + noise - noise.mean() + shift[arm]
    return out, inverse


def test_the_contrast_reads_the_planted_difference_and_the_scatter_between_repeats(tool: Any) -> None:
    loss, inverse = _losses(tool, {"small_1": 0.0, "grown_1": -0.030, "small_2": 0.004, "grown_2": -0.020})
    c = tool.contrast(loss, 24, inverse, 400)
    assert c["difference"] == pytest.approx(((-0.030 - 0.0) + (-0.020 - 0.004)) / 2, abs=1e-9)
    assert (c["seed_1"], c["seed_2"]) == (pytest.approx(-0.030, abs=1e-9), pytest.approx(-0.024, abs=1e-9))
    assert c["run_scatter"] == pytest.approx(math.sqrt((0.004**2 + 0.010**2) / 4), abs=1e-9)
    # Four independent game-level noises of 0.05, two of them in each half of D: 0.05 a game, over 400 games.
    assert c["games_standard_error"] == pytest.approx(0.05 / math.sqrt(400), rel=0.15)
    half = math.sqrt((1.96 * c["games_standard_error"]) ** 2 + (4.303 * c["run_scatter"]) ** 2)
    assert (c["low"], c["high"]) == (pytest.approx(c["difference"] - half), pytest.approx(c["difference"] + half))


@pytest.mark.parametrize(("low", "high", "word"), [
    (-0.030, -0.010, "WORTH ITS COST"), (-0.030, -0.0099, "UNRESOLVED"), (-0.010, 0.020, "UNRESOLVED"),
    (-0.0099, 0.020, "NOT WORTH ITS COST"), (0.001, 0.020, "NOT WORTH ITS COST")])
def test_the_rule_at_its_edges(tool: Any, low: float, high: float, word: str) -> None:
    assert tool.verdict(low, high) == word


def test_the_record_states_the_tools_constants(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    plan = tool.REGISTERED
    assert "**Threshold: −0.010 nats.**" in text
    assert "4.303 times the scatter" in text
    assert (tool.THRESHOLD, tool.T_2DF) == (0.010, 4.303)
    assert plan["generations"] == list(range(424, 448))
    assert plan["score_windows"][-1] == 24
    for seed in plan["seeds"].values():
        assert str(seed) in text
    flags = dict(zip(*[iter([f for f in plan["train_flags"] if f != "--reapply-optimizer-hparams"])] * 2, strict=True))
    assert (flags["--lr"], flags["--batch-size"], flags["--init-optimizer-state"]) == ("0.00025", "512", "fresh")
    assert set(tool.MAY_DIFFER) == {"seed", "snapshot_updates", "trunk_grad_probe"}
