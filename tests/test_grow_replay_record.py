"""Run GR's reader (docs/experiments/2026-12-21-grow-12-blocks-replay.md) on a synthetic run directory: the difference and its
interval, the rows that decide, the third seed pair, the rule at its edges, and one planted failure for every check that makes
the run INVALID. Numpy only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from collections.abc import Callable
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
SLUG = "2026-12-21-grow-12-blocks-replay"
WINDOWS = 24
GAMES, PLIES = 40, 5  # held-out games a generation, rows a game
QUIET = {"small_1": 0.0, "grown_1": -0.0300, "small_2": 0.0010, "grown_2": -0.0300}  # scatter 0.0005: two pairs decide
LOUD = {"small_1": 0.0, "grown_1": -0.0300, "small_2": 0.0030, "grown_2": -0.0270}  # scatter 0.0021: the third is owed


@pytest.fixture(scope="module")
def tool() -> Any:
    loader = SourceFileLoader("gr_tool", str(RECORDS / "source" / SLUG / "gr_tool.py.txt"))
    spec = importlib.util.spec_from_loader("gr_tool", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    vars(module)["BOOT"] = 1000  # the interval's games error needs no more here
    return module


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


class Run:
    """The files that the reader opens, as a finished run leaves them: every window sealed, every net scored."""

    def __init__(self, tool: Any, root: Path, shift: dict[str, float], old_rows: float = 0.0) -> None:
        self.tool, self.inputs, self.run = tool, root / "inputs", root / "run"
        self.inputs.mkdir()
        (self.run / "scores").mkdir(parents=True)
        sources = self.inputs / "sources.json"
        sources.write_text("[]")
        digest = hashlib.sha256(sources.read_bytes()).hexdigest()
        (self.inputs / "plan.json").write_text(json.dumps({**tool.REGISTERED, "sources_sha256": digest}))
        rng = np.random.default_rng(0)
        generation = np.repeat(np.arange(424, 448), GAMES * PLIES)
        self.shared, self.old = rng.normal(1.2, 0.5, generation.size), generation < 440
        self.old_rows = old_rows
        np.savez(self.run / "scores" / "rows.npz", generation=generation, has_policy=np.ones(generation.size, dtype=bool),
                 game_id=np.repeat(np.arange(24 * GAMES), PLIES), target_entropy=np.full(generation.size, 0.4))
        for name, level in (("F423", 0.054), ("F447", 0.0)):
            self.score(name, level)
        (self.run / "scores" / "checks.json").write_text("{}")
        for arm, value in shift.items():
            self.arm(arm, value)

    def score(self, name: str, level: float) -> None:
        loss = self.shared + level + np.where(self.old, self.old_rows if name.startswith("grown") else 0.0, 0.0)
        np.savez(self.run / "scores" / f"{name}.npz", ce=loss, nll=loss)

    def arm(self, arm: str, level: float) -> None:
        for window in (12, 18, 24):
            self.score(f"{arm}_w{window}", level)
        _edit(self.run / "scores" / "checks.json", lambda c: c.update({f"{arm}_w24": {
            "policy_ce": 1.2, "loop_policy_ce": 1.2, "value_nll": 0.8, "loop_value_nll": 0.8}}))
        seed = int(arm[-1])
        for window in range(1, WINDOWS + 1):
            self.serve(arm, window, np.random.default_rng([seed, window]).permutation(30))
            (self.train(arm, window) / "manifest.json").write_text(json.dumps({"summary": {
                "updates": 260, "optimizer_continued": window > 1, "heldout_before": {"policy_ce": 1.25, "value_nll": 0.82}}}))
        (self.run / arm / "arm.json").write_text(json.dumps({"windows": [{"updates": 260}] * WINDOWS}))
        (self.run / arm / "run" / "presentation_ledger.json").write_text(json.dumps({"generations": {
            str(k): {"holdout_presented": 0} for k in range(1, WINDOWS + 1)}}))

    def train(self, arm: str, window: int) -> Path:
        path = self.run / arm / "run" / f"gen_{window:04d}" / "train"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def serve(self, arm: str, window: int, rows: np.ndarray) -> None:
        np.savez(self.train(arm, window) / "presented.npz", gen=np.full(rows.size, window), row=rows)

    def summary(self, arm: str, window: int, **values: Any) -> None:
        _edit(self.train(arm, window) / "manifest.json", lambda m: m["summary"].update(values))

    def scatter(self) -> int:
        return self.tool.cmd_scatter(self.tool.argparse.Namespace(run=str(self.run), inputs=str(self.inputs)))

    def read(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        self.tool.cmd_read(self.tool.argparse.Namespace(run=str(self.run), inputs=str(self.inputs), out=str(out)))
        return json.loads(out.read_text())


def test_two_pairs_decide_on_the_newest_rows_and_the_older_rows_are_only_reported(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, QUIET, old_rows=0.0300)  # on the older rows the grown nets give all of it back
    assert run.scatter() == 0
    got = run.read()
    d = got["deciding"]
    assert (got["problems"], got["registered_plan"], d["pairs"], d["quantile"]) == ([], True, 2, 4.303)
    assert d["difference"] == pytest.approx(-0.0305, abs=1e-9)
    assert d["by_seed"] == {"1": pytest.approx(-0.030, abs=1e-9), "2": pytest.approx(-0.031, abs=1e-9)}
    assert (d["rows"], d["games"]) == (8 * GAMES * PLIES, 8 * GAMES)
    assert d["run_scatter"] == pytest.approx(math.sqrt((0.001**2 + 0.0) / 4), abs=1e-9)
    half = 4.303 * d["run_scatter"]
    assert (d["low"], d["high"]) == (pytest.approx(d["difference"] - half), pytest.approx(d["difference"] + half))
    assert got["verdict"] == "WORTH ITS COST"
    every = got["by_window"]["policy_loss_all_rows_reported_only"][-1]
    assert every["difference"] == pytest.approx(-0.0305 + 0.0300 * 16 / 24, abs=1e-9)


def test_a_large_scatter_asks_for_the_third_pair_without_showing_the_difference(
        tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = Run(tool, tmp_path, LOUD)
    assert run.scatter() == 10
    shown = capsys.readouterr().out + (run.run / "scatter.json").read_text()
    asked = json.loads((run.run / "scatter.json").read_text())
    assert asked == {"run_scatter": pytest.approx(math.sqrt(2 * 0.003**2 / 4)), "limit": 0.002, "third_pair": True}
    assert "0.030" not in shown
    assert "-0" not in shown
    run.arm("small_3", 0.0015)
    run.arm("grown_3", -0.0285)
    d = run.read()["deciding"]  # the scatter of all three pairs is below the limit; the first two still decide on the third
    assert (d["pairs"], d["quantile"], d["difference"]) == (3, 3.6, pytest.approx(-0.030, abs=1e-9))
    assert d["run_scatter"] == pytest.approx(0.0015, abs=1e-9)
    assert d["half_width"] == pytest.approx(3.6 * 0.0015 * math.sqrt(2 / 3), abs=1e-9)


def test_the_third_pair_is_neither_trained_nor_left_out_against_the_rule(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, LOUD)
    assert tool.pairs_played(run.run) == ("1", "2")
    skipped = run.read()  # the scatter asks for a third pair and nobody ran `scatter`
    assert skipped["verdict"] == "INVALID"
    assert skipped["problems"] == ["the number of seed pairs is not the one that the scatter of the first two asks for"]
    (run.run / "scatter.json").write_text(json.dumps({"third_pair": True}))
    assert tool.pairs_played(run.run) == ("1", "2", "3")


def test_an_unfinished_third_pair_is_not_scored_and_an_unfinished_first_pair_is_refused(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, LOUD)
    plan = {**tool.REGISTERED, "files": dict.fromkeys(tool.REFERENCES.values(), "x")}
    for arm in LOUD:
        for window in (12, 18, 24):
            _edit(run.train(arm, window) / "manifest.json", lambda m: m.update(outputs={"model_avg": {"sha256": "y"}}))
    assert run.scatter() == 10
    run.train("small_3", 12)  # cut in the third pair: a relaunch scores the first two again and goes on training
    names = [*tool.REFERENCES, *(f"{arm}_w{k}" for arm in LOUD for k in (12, 18, 24))]
    assert sorted(tool.net_files(plan, run.inputs, run.run)) == sorted(names)
    (run.train("grown_2", 24) / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="grown_2"):
        tool.net_files(plan, run.inputs, run.run)


def _no_updates_planned(run: Run) -> None:
    run.summary("grown_2", 5, updates=259)


def _unequal_updates(run: Run) -> None:
    run.summary("grown_2", 5, updates=259)
    _edit(run.run / "grown_2" / "arm.json", lambda a: a["windows"].__setitem__(4, {"updates": 259}))


def _other_rows(run: Run) -> None:
    for arm in ("small_2", "grown_2"):
        run.serve(arm, 9, np.random.default_rng([2, 9]).permutation(31))


def _one_order(run: Run) -> None:
    for arm in ("small_2", "grown_2"):
        for window in range(1, WINDOWS + 1):
            run.serve(arm, window, np.random.default_rng([1, window]).permutation(30))


def _scorer(key: str) -> Callable[[Run], None]:
    return lambda run: _edit(run.run / "scores" / "checks.json", lambda c: c["grown_1_w24"].update({key: 1.5}))


def _control(level: float) -> Callable[[Run], None]:
    def plant(run: Run) -> None:
        for arm in ("small_1", "small_2"):
            run.score(f"{arm}_w24", level)
    return plant


@pytest.mark.parametrize(("plant", "problem"), [
    (lambda run: (run.train("grown_1", 7) / "manifest.json").unlink(), "grown_1: window 7 is not sealed"),
    (_no_updates_planned, "grown_2: window 5 made 259 updates, not the planned number"),
    (_unequal_updates, "the arms did not make equal updates"),
    (lambda run: run.summary("small_1", 3, optimizer_continued=False), "small_1: window 3 did not carry the optimizer as planned"),
    (lambda run: run.summary("small_1", 1, optimizer_continued=True), "small_1: window 1 did not carry the optimizer as planned"),
    (lambda run: _edit(run.run / "small_2" / "run" / "presentation_ledger.json",
                       lambda x: x["generations"]["4"].update(holdout_presented=1)), "small_2: a held-out row was presented"),
    (_other_rows, "the arms did not see the same rows"),
    (lambda run: run.summary("grown_1", 1, heldout_before={"policy_ce": 1.252, "value_nll": 0.82}),
     "grown_1 did not start at the control's held-out loss"),
    (lambda run: run.summary("grown_2", 1, heldout_before={"policy_ce": 1.25, "value_nll": 0.822}),
     "grown_2 did not start at the control's held-out loss"),
    (lambda run: run.serve("grown_2", 6, np.arange(30)), "seed 2: the two nets did not see the rows in the same order"),
    (_one_order, "two seeds served the rows in one order"),
    (_scorer("policy_ce"), "grown_1_w24: this scorer and the loop's own held-out reading differ"),
    (_scorer("value_nll"), "grown_1_w24: this scorer and the loop's own held-out reading differ"),
    (_control(0.0280), "the control did not learn as the main line did"),
    (lambda run: run.score("F447", 0.06), "the control did not learn as the main line did"),
])
def test_each_failed_check_makes_the_run_invalid_and_hides_the_difference(
        tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], plant: Callable[[Run], None], problem: str) -> None:
    run = Run(tool, tmp_path, QUIET)
    plant(run)
    got = run.read()
    assert got["verdict"] == "INVALID"
    assert problem in got["problems"]
    assert not {"deciding", "by_window", "policy_loss_level", "policy_loss_level_all_rows"} & set(got)
    assert capsys.readouterr().out.startswith("INVALID: no reading")
    assert run.scatter() == 1  # and it asks for no third pair
    assert not (run.run / "scatter.json").exists()


def test_a_control_that_covers_half_of_the_way_has_learned(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, QUIET)
    _control(0.0260)(run)
    assert run.read()["problems"] == []


def test_the_games_error_is_the_standard_error_over_whole_games(tool: Any) -> None:
    rng = np.random.default_rng(0)
    game = np.repeat(np.arange(400), 20)
    loss = {f"{arm}_w24": np.repeat(rng.normal(0, 0.05, 400), 20) for arm in QUIET}
    c = tool.contrast(loss, 24, game, ("1", "2"))
    # Four independent noises of 0.05 a game, halved in D: 0.05 a game, over 400 games.
    assert c["games_standard_error"] == pytest.approx(0.05 / math.sqrt(400), rel=0.15)
    assert c["half_width"] == pytest.approx(math.hypot(1.96 * c["games_standard_error"], 4.303 * c["run_scatter"]))


@pytest.mark.parametrize(("low", "high", "word"), [
    (-3.0, -1.0, "WORTH ITS COST"), (-3.0, -0.99, "UNRESOLVED"), (-1.0, 2.0, "UNRESOLVED"),
    (-0.99, 2.0, "NOT WORTH ITS COST"), (0.1, 2.0, "NOT WORTH ITS COST")])
def test_the_rule_at_its_edges_in_units_of_the_threshold(tool: Any, low: float, high: float, word: str) -> None:
    assert tool.verdict(low * tool.THRESHOLD, high * tool.THRESHOLD) == word


def test_the_record_states_the_tools_constants(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    plan = tool.REGISTERED
    assert f"**Threshold: −{tool.THRESHOLD:.3f} nats.**" in text
    assert "generations 440 to 447" in text
    assert plan["deciding_generations"] == list(range(440, 448))
    assert "scatter is above 0.002" in text
    assert plan["third_pair_scatter"] == 0.002
    assert tool.QUANTILE == {2: 4.303, 3: 3.6}
    assert "4.303" in text
    assert "3.6" in text
    assert plan["generations"] == list(range(424, 448))
    assert plan["score_windows"][-1] == WINDOWS
    for seed in plan["seeds"].values():
        assert str(seed) in text
    flags = dict(zip(*[iter([f for f in plan["train_flags"] if f != "--reapply-optimizer-hparams"])] * 2, strict=True))
    assert (flags["--lr"], flags["--batch-size"], flags["--init-optimizer-state"]) == ("0.00025", "512", "fresh")
    assert set(tool.MAY_DIFFER) == {"seed", "snapshot_updates", "trunk_grad_probe"}


def test_the_verdict_agrees_with_the_published_evidence(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    source = RECORDS / "source" / SLUG
    raw = (source / "decision.json").read_bytes()
    decision, identity = json.loads(raw), json.loads((source / "identity.json").read_text())
    files, arms = identity["files_sha256"], identity["arms"]
    assert files["run/decision.json"] == hashlib.sha256(raw).hexdigest()
    assert files["scripts/gr_tool.py"] == hashlib.sha256((source / "gr_tool.py.txt").read_bytes()).hexdigest()

    d, levels = decision["deciding"], decision["policy_loss_level"]
    assert decision["registered_plan"] is True
    assert decision["problems"] == []
    assert decision["threshold_nats"] == -tool.THRESHOLD
    assert decision["verdict"] == tool.verdict(d["low"], d["high"]) == "NOT WORTH ITS COST"
    assert f"**{decision['verdict']}:**" in text
    assert d == decision["by_window"]["policy_loss"][-1]
    assert (d["window"], d["pairs"], d["quantile"]) == (WINDOWS, 2, tool.QUANTILE[2])
    assert d["run_scatter"] <= tool.REGISTERED["third_pair_scatter"]
    assert d["low"] > 0  # the text says that the whole interval lies above zero

    def number(x: float) -> str:
        return f"{x:+.4f}".replace("-", "\N{MINUS SIGN}")

    def interval(r: dict[str, Any]) -> str:
        return f"{number(r['difference'])} [{number(r['low'])}, {number(r['high'])}]"

    assert set(decision["by_window"]) == {"policy_loss", "policy_loss_all_rows_reported_only", "value_loss_reported_only",
                                          "value_loss_all_rows_reported_only"}
    for name, readings in decision["by_window"].items():
        assert "| " + " | ".join(interval(r) for r in readings) + " |" in text, name
    assert f"| {number(d['by_seed']['1'])} | {number(d['by_seed']['2'])} | **{interval(d)}** |" in text
    for net, blocks in (("small", 8), ("grown", 12)):
        one, two = (levels[f"{net}_{r}_w{WINDOWS}"] for r in tool.FIRST_PAIRS)
        assert f"| `{net}`, {blocks} blocks | {one:.4f} | {two:.4f} | {(one + two) / 2:.4f} |" in text
        way = (levels["F423"] - (one + two) / 2) / (levels["F423"] - levels["F447"])
        assert f"covers {way:.0%} of the way" in text or f"`{net}` covers {way:.0%} |" in text
    assert f"reads {levels['F423']:.4f}, and F-447 reads {levels['F447']:.4f}" in text
    assert f"NOT WORTH ITS COST.** The gain is smaller than {tool.THRESHOLD} nats." in text  # the head of the record
    assert f"Grown minus small is {interval(d)} nats" in text
    assert f"D, grown − small after window {WINDOWS}, is {interval(d)} nats" in text
    assert f"The scatter of one run is {d['run_scatter']:.4f}," in text
    before, last = (sum(levels[f"small_{r}_w{k}"] for r in tool.FIRST_PAIRS) / 2 for k in (18, WINDOWS))
    assert f"rose by {last - before:.4f} over the last six windows, from {before:.4f} to\n  {last:.4f}." in text
    assert last - before == pytest.approx(-6 * decision["control_nats_per_window_reported_only"])
    for start in decision["heldout_before_first_update"].values():
        assert f"policy {start['policy_ce']:.4f} and value {start['value_nll']:.4f} in all four" in text
    index = next(line for line in (RECORDS / "README.md").read_text().splitlines() if f"({SLUG}.md" in line)
    assert f"**{decision['verdict']} (" in index
    assert f"Grown − small is {interval(d)} nats" in index

    assert {arm: run["updates"] for arm, run in arms.items()} == decision["updates_per_arm"]
    assert {(run["updates"], run["windows"], run["optimizer_carried_windows"], run["held_out_rows_presented"]) for run in arms.values()} == {
        (6214, WINDOWS, WINDOWS - 1, 0)}
    assert len({run["served_rows_sha256"] for run in arms.values()}) == 1
    order = {arm: run["served_order_sha256"] for arm, run in arms.items()}
    assert order["small_1"] == order["grown_1"] != order["small_2"] == order["grown_2"]
    plan_nets, scored = identity["nets_sha256_from_the_plan"], identity["scored_nets_sha256"]
    assert (scored["F423"], scored["F447"]) == (plan_nets["f423_model_avg.pt"], plan_nets["f447_model_avg.pt"])
    for arm, run in arms.items():
        assert run["start_net_sha256"] == plan_nets["f423_model.pt" if arm.startswith("small") else f"grown_s{arm[-1]}/model.pt"]
    checks = identity["scorer_against_the_loop"]
    assert set(checks) == set(scored) - {"F423", "F447"}
    assert max(abs(c[key] - c[f"loop_{key}"]) for c in checks.values() for key in ("policy_ce", "value_nll")) < 8e-8
    trained = identity["training_policy_loss"]
    for r in tool.FIRST_PAIRS:
        apart = np.subtract(trained[f"grown_{r}"], trained[f"small_{r}"])
        assert apart.shape == (WINDOWS,)
        assert (apart[8:] < 0).all()  # "in every window from 9 on"
        cells = [*apart.reshape(3, 8).mean(axis=1), apart[-1]]
        assert f"| Seed {r} | " + " | ".join(number(x) for x in cells) + " |" in text
    for arm, run in arms.items():  # what was scored a day later is what the training had sealed
        assert run["last_net_sha256"] == scored[f"{arm}_w{WINDOWS}"]
        assert run["seed"] == tool.REGISTERED["seeds"][arm[-1]]
    # The seals, the plan and the score files lie in the bank alone; the record pins the list of their hashes as a whole.
    assert f"`{hashlib.sha256((source / 'identity.json').read_bytes()).hexdigest()}`" in text
