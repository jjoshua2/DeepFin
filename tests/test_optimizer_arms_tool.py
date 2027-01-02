"""Run OA's tool (docs/experiments/2027-01-01-optimizer-arms.md). Its order of steps and its rule are walked through on made-up scores; then a
tiny net goes the whole way, against a bank that run BN's own tool made, and one fault is planted for each check."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.test_catch_up_record import _load

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT = DOCS.parents[1]
RECORD = DOCS / "2027-01-01-optimizer-arms.md"
TOOL = DOCS / "source/2027-01-01-optimizer-arms/oa_tool.py.txt"
EXTRA = TOOL.with_name("oa_extra.py.txt")
SIBLINGS = {"gr_tool": DOCS / "source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt",
            "bn_tool": DOCS / "source/2026-12-23-bigger-net-stage1/bn_tool.py.txt"}
HOLDOUT, GAMES = 0.25, 400


def _tool(patch: pytest.MonkeyPatch) -> Any:
    for name, path in SIBLINGS.items():        # as they lie beside the tool in a bank
        patch.setitem(sys.modules, name, _load(name, path))
    vars(sys.modules["gr_tool"])["BOOT"] = 500
    oa = _load("oa_tool", TOOL)
    patch.setattr(oa, "card_build", lambda: None)      # whatever torch runs these tests
    return oa


@pytest.fixture
def oa(monkeypatch: pytest.MonkeyPatch) -> Any:
    return _tool(monkeypatch)


def _give(oa: Any, *argv: object) -> int:
    old, sys.argv = sys.argv, ["oa_tool.py", *map(str, argv)]
    try:
        return oa.main()
    finally:
        sys.argv = old


# ---------------------------------------------------------------- the order of the steps and the rule, on made-up scores

class World:
    """A run whose arms have the given mean losses: policy, and value where it is not 0.89. ``noise`` is the spread of a game's own lead."""

    def __init__(self, oa: Any, run: Path, policy: dict[str, float], value: dict[str, float] | None = None, *, equal: bool = True,
                 longer: dict[str, float] | None = None, broken: dict[str, int] | None = None, noise: float = 0.02) -> None:
        self.oa, self.run, self.equal, self.noise, self.broken = oa, run, equal, noise, broken or {}
        self.plan = dict(oa.REGISTERED)
        self.value = {k: value or {} for k in (18, 36)}
        self.policy = {18: policy, 36: {**policy, **(longer or {})}}
        self.steps: list[str] = []
        (run / "scores").mkdir(parents=True)
        np.savez(run / "scores/rows.npz", game_id=np.repeat(np.arange(GAMES), 2), has_policy=np.tile([True, False], GAMES))

    def _score(self, arm: str, window: int) -> None:
        rng = np.random.default_rng(len(arm) + window)
        spread = np.repeat(rng.normal(0, self.noise, GAMES), 2)
        spread -= spread.mean()
        np.savez(self.oa.score_file(self.run, arm, window), ce=self.policy[window].get(arm, 1.9) + spread,
                 nll=np.full(2 * GAMES, self.value[window].get(arm, 0.89)))

    def walk(self) -> list[dict[str, Any]]:
        """Do each step that is due until the reading; the readings made on the way."""
        oa, run = self.oa, self.run
        for _ in range(40):
            command, arm, window = oa.due(run, self.plan)
            self.steps.append(" ".join(str(x) for x in (command, arm, window) if x))
            if command == "read":
                return oa.path_of(run, self.plan)[0]
            if command == "identity":
                oa.write_json(run / "identity.json", {"equal": self.equal})
            elif command == "train":
                if self.broken.get(arm, 99) <= window:
                    (run / arm).mkdir(exist_ok=True)
                    oa.write_json(run / arm / "failed.json", {"window": self.broken[arm]})
                else:
                    train = run / arm / "run" / f"gen_{window:04d}" / "train"
                    train.mkdir(parents=True)
                    (train / "manifest.json").write_text("{}")
            else:
                for name in oa.ARMS:
                    if oa.trained(run, name, window) and not oa.failed(run, name, window) and not oa.score_file(run, name, window).exists():
                        self._score(name, window)
        raise AssertionError(f"no end: {self.steps}")

    @property
    def trains(self) -> list[str]:
        return [x.removeprefix("train ") for x in self.steps if x.startswith("train")]


#: The form of run BN's small net: it decides how many matrices there are. Two blocks for the tiny net.
ARCH = {"num_layers": 2, "ffn_mult": 1.5, "qkv_projection": "split", "smolgen_mode": "per_layer", "smolgen_pooling": "flatten",
        "smolgen_relation_basis": True}

FIRST = ("muon_5e-3", "muon_2.5e-3")
BASE = {"nadamw_1e-3": 1.68, "nadamw_2e-3": 1.70, "nadamw_5e-4": 1.72, "muon_5e-3": 1.64, "muon_2.5e-3": 1.66, "muon_1e-2": 1.67,
        "aurora_5e-3": 1.65}
#: What always runs, when Muon's best rate is the middle one.
ALWAYS = ["muon_5e-3 18", "muon_2.5e-3 18", "muon_1e-2 18", "aurora_5e-3 18"]
NADAMW_2 = ["nadamw_2e-3 18", "nadamw_5e-4 18"]


def test_a_clear_lead_passes_after_every_optimizer_had_its_rates(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, BASE)
    (only,) = world.walk()
    assert world.steps == [
        "identity nadamw_1e-3 1", "train muon_5e-3 18", "train muon_2.5e-3 18", "score 18", "train muon_1e-2 18", "score 18",
        "train aurora_5e-3 18", "score 18", "train nadamw_2e-3 18", "score 18", "train nadamw_5e-4 18", "score 18", "read"]
    assert (only["matrix_arm"], only["nadamw_arm"], only["word"]) == ("muon_5e-3", "nadamw_1e-3", "PASS")
    assert only["policy"]["lead"] == pytest.approx(0.04)
    assert only["policy"]["low"] < 0.04 < only["policy"]["high"]


def test_the_control_is_trained_again_when_its_first_window_is_not_the_banked_one(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, BASE, equal=False)
    world.walk()
    assert world.trains[0] == "nadamw_1e-3 18"


@pytest.mark.parametrize(("muon", "aurora", "more", "word"), [
    (1.720, 1.640, NADAMW_2, "PASS"),                   # Muon far behind: Aurora has its own run all the same, and passes alone
    (1.720, 1.710, [], "STOP"),                         # both clearly behind
    (1.696, 1.720, [], "STOP"),                         # 0.016 behind
    (1.694, 1.720, ["muon_3.5e-3 18"], "STOP"),         # 0.014 behind: one further rate for the better of the two
    (1.666, 1.720, ["muon_3.5e-3 18"], "STOP"),         # 0.014 ahead
    (1.700, 1.694, ["aurora_2.5e-3 18"], "STOP"),       # the same for Aurora
    (1.700, 1.666, ["aurora_2.5e-3 18"], "STOP"),
])
def test_aurora_always_runs_and_a_close_one_gets_a_further_rate(oa: Any, tmp_path: Path, muon: float, aurora: float, more: list[str],
                                                                word: str) -> None:
    world = World(oa, tmp_path, {**BASE, "muon_5e-3": muon, "muon_2.5e-3": 1.73, "muon_1e-2": 1.74, "aurora_5e-3": aurora})
    assert [r["word"] for r in world.walk()] == [word]
    assert world.trains == [*ALWAYS, *more]


@pytest.mark.parametrize(("muon", "taken", "muons", "auroras"), [
    ({"5e-3": 1.67, "2.5e-3": 1.68, "1e-2": 1.69}, "5e-3", "3.5e-3", "2.5e-3"),             # between two others: to Muon's better side
    ({"5e-3": 1.67, "2.5e-3": 1.69, "1e-2": 1.68}, "5e-3", "7e-3", "1e-2"),
    ({"5e-3": 1.68, "2.5e-3": 1.67, "1.25e-3": 1.69}, "2.5e-3", "3.5e-3", "5e-3"),
    ({"5e-3": 1.69, "2.5e-3": 1.67, "1.25e-3": 1.68}, "2.5e-3", "1.8e-3", "1.25e-3"),
    ({"5e-3": 1.68, "2.5e-3": 1.69, "1e-2": 1.67}, "1e-2", "2e-2", "2e-2"),                 # at an end: further out
    ({"5e-3": 1.69, "2.5e-3": 1.68, "1.25e-3": 1.67}, "1.25e-3", "6.25e-4", "6.25e-4"),
])
def test_aurora_takes_muons_best_rate_and_the_further_rate_lies_on_the_better_side(
    oa: Any, tmp_path: Path, muon: dict[str, float], taken: str, muons: str, auroras: str,
) -> None:
    scores = {"nadamw_1e-3": 1.68, **{f"muon_{rate}": x for rate, x in muon.items()}}
    for aurora, further in ((1.70, f"muon_{muons}"), (1.666, f"aurora_{auroras}")):
        world = World(oa, tmp_path / further, {**scores, f"aurora_{taken}": aurora})
        world.walk()
        assert world.trains[3:] == [f"aurora_{taken} 18", f"{further} 18"]
        assert set(world.trains[:3]) == {f"muon_{rate} 18" for rate in muon}


def test_a_best_rate_at_an_end_is_followed_also_from_far_behind(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, {"nadamw_1e-3": 1.68, "muon_5e-3": 1.80, "muon_2.5e-3": 1.85, "muon_1e-2": 1.75, "aurora_1e-2": 1.76, "muon_2e-2": 1.74})
    assert [r["word"] for r in world.walk()] == ["STOP"]
    assert world.trains[3:] == ["aurora_1e-2 18", "muon_2e-2 18"]


def test_the_further_rate_can_win_and_then_nadamw_gets_its_rates_too(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, {**BASE, "muon_5e-3": 1.68, "muon_2.5e-3": 1.69, "muon_1e-2": 1.70, "aurora_5e-3": 1.67, "aurora_2.5e-3": 1.64})
    (only,) = world.walk()
    assert world.trains == [*ALWAYS, "aurora_2.5e-3 18", *NADAMW_2]
    assert (only["matrix_arm"], only["word"]) == ("aurora_2.5e-3", "PASS")


def test_a_lead_that_a_better_nadamw_takes_away_earns_the_further_rate_too(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, {**BASE, "nadamw_2e-3": 1.66, "nadamw_4e-3": 1.642})
    (only,) = world.walk()
    assert world.trains == [*ALWAYS, "nadamw_2e-3 18", "nadamw_4e-3 18", "muon_3.5e-3 18"]       # NAdamW is followed on its better side
    assert (only["nadamw_arm"], only["word"]) == ("nadamw_4e-3", "STOP")                          # 1.64 against 1.642


@pytest.mark.parametrize(("lead", "longer", "words"), [
    (0.0149, None, ["STOP"]), (-0.05, None, ["STOP"]), (0.0301, None, ["PASS"]),
    (0.0151, 0.0201, ["LONGER", "PASS"]), (0.0299, 0.0199, ["LONGER", "STOP"]),
])
def test_the_rule_has_its_registered_limits(oa: Any, tmp_path: Path, lead: float, longer: float | None, words: list[str]) -> None:
    only = {"muon_2.5e-3": 1.8, "muon_1e-2": 1.8, "aurora_5e-3": 1.8, "muon_5e-3": 1.68 - lead}
    world = World(oa, tmp_path, {**BASE, **only}, longer={} if longer is None else {"muon_5e-3": 1.68 - longer}, noise=0.01)
    assert [r["word"] for r in world.walk()] == words
    if longer is not None:      # the banked control needs no training, also for the second reading
        assert world.steps[-5:] == ["train nadamw_5e-4 18", "score 18", "train muon_5e-3 36", "score 36", "read"]


def test_both_go_on_when_the_best_nadamw_is_not_the_banked_one(oa: Any, tmp_path: Path) -> None:
    world = World(oa, tmp_path, {**BASE, "nadamw_2e-3": 1.66, "nadamw_4e-3": 1.67})
    world.walk()
    assert world.trains[-2:] == ["nadamw_2e-3 36", "muon_5e-3 36"]


def test_a_wide_interval_or_a_worse_value_is_no_pass_at_once(oa: Any, tmp_path: Path) -> None:
    wide = World(oa, tmp_path / "wide", {**BASE, "muon_5e-3": 1.648}, noise=0.15).walk()
    assert wide[0]["policy"]["low"] < oa.RULE["pass_low"]
    assert wide[0]["word"] == "LONGER"
    for worse, words in ((0.0039, ["PASS"]), (0.0041, ["LONGER", "STOP"])):
        world = World(oa, tmp_path / str(worse), BASE, {"muon_5e-3": 0.89 + worse})
        assert [r["word"] for r in world.walk()] == words


def test_an_arm_that_breaks_has_lost_and_the_rest_goes_on(oa: Any, tmp_path: Path) -> None:
    (only,) = World(oa, tmp_path / "one", BASE, broken={"muon_1e-2": 3}).walk()
    assert (only["matrix_arm"], only["word"]) == ("muon_5e-3", "PASS")
    world = World(oa, tmp_path / "high", {**BASE, "muon_1.25e-3": 1.645}, broken={"muon_5e-3": 2, "muon_2.5e-3": 9})
    (only,) = world.walk()                              # both first rates broke: on to the lower one
    assert (world.trains[2], only["matrix_arm"], only["word"]) == ("muon_1.25e-3 18", "muon_1.25e-3", "PASS")
    # Muon broke at all three rates: Aurora runs at the lowest of them, and can still win, or earn the rate below.
    for aurora, more, word in ((1.64, NADAMW_2, "PASS"), (1.67, ["aurora_6.25e-4 18"], "STOP")):
        world = World(oa, tmp_path / word, {**BASE, "aurora_1.25e-3": aurora}, broken=dict.fromkeys(oa.MUON, 2))
        assert [r["word"] for r in world.walk()] == [word]
        assert world.trains[3:] == ["aurora_1.25e-3 18", *more]
    world = World(oa, tmp_path / "all", BASE, broken=dict.fromkeys((*oa.MUON, *oa.AURORA), 2))
    assert [r["word"] for r in world.walk()] == ["STOP"]
    assert len(world.trains) == 4
    # Broken between the two readings: the first reading stays what it was, the second says STOP.
    world = World(oa, tmp_path / "late", {**BASE, "muon_5e-3": 1.66, "muon_2.5e-3": 1.67, "aurora_5e-3": 1.67}, broken={"muon_5e-3": 25})
    assert [(r["matrix_arm"], r["word"]) for r in world.walk()] == [("muon_5e-3", "LONGER"), ("muon_5e-3", "STOP")]


def test_leaving_out_rates_of_nadamw_never_changes_the_first_word(oa: Any, tmp_path: Path) -> None:
    """On 60 drawn worlds, whatever the losses are: the word is the one that the matrix arms which ran give against all three rates of NAdamW.
    Aurora always runs, and at most one further matrix rate does."""
    rng, seen, left_out = np.random.default_rng(3), set(), 0
    for i in range(60):
        behind = rng.uniform(-0.02, 0.05)               # from clearly ahead to clearly behind
        scores = {arm: 1.68 + behind + rng.uniform(-0.04, 0.03) for arm in (*oa.MUON, *oa.AURORA)}
        scores |= {arm: 1.68 + rng.uniform(-0.015, 0.03) for arm in oa.NADAMW[1:]} | {oa.CONTROL: 1.68}
        world = World(oa, tmp_path / str(i), scores, noise=1e-5)
        word = world.walk()[0]["word"]
        ran = [x.split()[0] for x in world.trains if x.endswith(" 18")]
        matrix = [arm for arm in ran if not arm.startswith("nadamw")]
        assert any(arm.startswith("aurora") for arm in matrix)
        assert len(matrix) in (4, 5)
        third = "nadamw_5e-4" if scores[oa.CONTROL] <= scores["nadamw_2e-3"] else "nadamw_4e-3"
        lead = min(scores[arm] for arm in (oa.CONTROL, "nadamw_2e-3", third)) - min(scores[arm] for arm in matrix)
        assert word == ("STOP" if lead < 0.015 else "PASS" if lead >= 0.030 else "LONGER"), (i, lead)
        seen.add(word)
        left_out += len(ran) - len(matrix) == 0
    assert seen == {"STOP", "LONGER", "PASS"}
    assert left_out > 5


# ---------------------------------------------------------------- the registered plan

def test_the_registered_flags_are_the_banks_own(oa: Any) -> None:
    theirs = list(oa.bn.REGISTERED["train_flags"])
    i = theirs.index("--optimizer")
    assert theirs[i:i + 2] == ["--optimizer", "nadamw"]
    assert oa.REGISTERED["train_flags"] == theirs[:i] + theirs[i + 2:]
    assert (oa.REGISTERED["seed"], oa.REGISTERED["lr"]) == (oa.bn.REGISTERED["seed"], oa.bn.REGISTERED["lr"])
    assert oa.REGISTERED["deciding_generations"] == oa.bn.REGISTERED["deciding_generations"]
    assert {oa.REGISTERED["first"], oa.REGISTERED["longer"]} <= set(oa.bn.REGISTERED["score_windows"])


def test_the_registered_net_has_the_matrices_that_the_plan_counts(oa: Any) -> None:
    import torch

    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig, build_model
    from chess_anti_engine.train.trainer import _matrix_optimizer_filter
    from chess_anti_engine.uci.model_loader import model_config_from_arch
    from dataclasses import asdict

    with torch.device("meta"):
        net = build_model(model_config_from_arch({**asdict(ModelConfig()), "_schema_version": ARCH_SCHEMA_VERSION, "embed_dim": 256,
                                                  "num_heads": 8, **ARCH, "num_layers": 8}))
    keep = _matrix_optimizer_filter("block_all_smolgen", include_embed_default=False)
    names = [n for n, p in net.named_parameters() if keep(n, p)]
    assert sum(n.startswith("blocks.") for n in names) == 48
    assert len(names) == oa.REGISTERED["matrix_tensors"]


@pytest.mark.parametrize("arm", ["nadamw_2e-3", "muon_2.5e-3", "muon_1e-2", "muon_6.25e-4", "aurora_1e-2", "muon098_7e-3"])
def test_an_arms_flags_make_its_rates_and_change_nothing_else(oa: Any, tmp_path: Path, arm: str) -> None:
    from chess_anti_engine.simple_rl.learn import recorded_settings
    from scripts import simple_rl_loop

    def settings(name: str) -> dict[str, Any]:
        flags = ["replay", "--out-dir", str(tmp_path / "o"), "--sources-file", "s", "--model-config", "m", "--device", "cpu", "--seed", "7",
                 *oa.REGISTERED["train_flags"], *oa.arm_flags(oa.REGISTERED, name)]
        return recorded_settings(simple_rl_loop.train_settings(simple_rl_loop.parser().parse_args(flags), tmp_path))

    mine, control = settings(arm), settings(oa.CONTROL)
    assert {k for k in {**mine, **control} if mine.get(k) != control.get(k)} == oa.DIFFERS[oa.kind_of(arm)]
    rate = mine["lr"] * (mine["matrix_lr_multiplier"] or 1.0)
    assert rate == pytest.approx(oa.rate_of(arm), rel=1e-12)
    if not arm.startswith("nadamw"):
        assert mine["lr"] == control["lr"] == 1e-3


# ---------------------------------------------------------------- a tiny net the whole way


def _bank(oa: Any, root: Path) -> Path:
    """A tiny bank in run BN's form: made by its own setup and training, of five generations."""
    from tests.simple_rl_helpers import TINY_ARCH
    from tests.test_simple_rl_replay import _source_run

    bn, gr, bank = oa.bn, oa.gr, root / "bank"
    (bank / "inputs").mkdir(parents=True)
    source = _source_run(root, 5)
    stores = [source / f"gen_{g:04d}" / "collect" for g in range(1, 6)]
    (bank / "inputs/small.json").write_text(json.dumps({**TINY_ARCH, **ARCH}))
    oa.write_json(bank / "inputs/sources.json", [bn.sealed_record(s) for s in stores])
    (bank / "inputs/sources.txt").write_text("".join(f"{s}\n" for s in stores))
    oa.write_json(bank / "inputs/plan.json", {
        **bn.REGISTERED, "seed": 7, "lr": 1e-3, "last_windows": 1, "generations": [1, 2, 3, 4, 5], "score_windows": [2, 3, 5],
        "deciding_generations": [4, 5], "train_flags": [*_flags(oa), "--optimizer", "nadamw"],
        "files": {"small.json": oa.sha(bank / "inputs/small.json")}, "sources_sha256": oa.sha(bank / "inputs/sources.json")})
    a = SimpleNamespace(pin=str(ROOT), inputs=str(bank / "inputs"), run=str(bank / "run"), device="cpu", arm="small", threads=0, stop_after=0)
    assert bn.cmd_setup(a) == 0
    assert bn.cmd_train(a) == 0
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    (bank / "run/scores").mkdir()
    for window in (2, 3):
        model = load_model_from_checkpoint(bank / f"run/small/run/gen_{window:04d}/train/model_avg.pt", device="cpu")
        parts = [gr.row_losses(model, gr.heldout_rows(s, HOLDOUT)[0], "cpu") for s in stores[3:]]
        scores = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez(bank / f"run/scores/small_w{window:02d}.npz", **scores)  # pyright: ignore[reportArgumentType]
    return bank


def _flags(oa: Any) -> list[str]:
    flags = list(oa.REGISTERED["train_flags"])
    for flag, value in (("--batch-size", "8"), ("--warmup-steps", "6"), ("--holdout-frac", str(HOLDOUT))):
        flags[flags.index(flag) + 1] = value
    return flags


class Run:
    def __init__(self, oa: Any, root: Path) -> None:
        self.oa, self.root, self.inputs, self.run = oa, root, root / "inputs", root / "run"
        self.card = ("--pin", ROOT, "--inputs", self.inputs, "--run", self.run, "--device", "cpu")

    def give(self, command: str, *more: object) -> int:
        return _give(self.oa, command, *self.card, *more)

    def read(self, name: str = "again.json") -> dict[str, Any]:
        assert _give(self.oa, "read", "--run", self.run, "--inputs", self.inputs, "--out", self.run / name) == 0
        return json.loads((self.run / name).read_text())


def _plan(oa: Any, bank: Path) -> dict[str, Any]:
    def sealed(window: int) -> str:
        return json.loads((bank / f"run/small/run/gen_{window:04d}/train/manifest.json").read_text())["outputs"]["model_avg"]["sha256"]

    # A tiny net of two blocks: 2 x 6 matrices in the blocks, 2 x 4 in the generators and the one that they share.
    return {**oa.REGISTERED, "bank_plan_sha256": oa.sha(bank / "inputs/plan.json"), "control_nets": {"2": sealed(2), "3": sealed(3)}, "first": 2,
            "longer": 3, "deciding_generations": [4, 5], "seed": 7, "matrix_tensors": 21, "train_flags": _flags(oa)}


def _steps_in_this_process(patch: pytest.MonkeyPatch, *tools: Any) -> None:
    """`session` and `run` start their tool anew for each step; here they call it. Every other program stays one of its own."""
    real = subprocess.run

    def run(argv: list[str], **how: Any) -> Any:
        tool = next((t for t in tools if Path(str(argv[2])) == Path(t.__file__).resolve()), None) if len(argv) > 3 else None
        return real(argv, **how) if tool is None else SimpleNamespace(returncode=_give(tool, *argv[3:]))

    patch.setattr(subprocess, "run", run)


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tool's own way from the bank to the decision, once, with the steps of `session` in this process."""
    root = tmp_path_factory.mktemp("arms")
    with pytest.MonkeyPatch.context() as patch:
        oa = _tool(patch)
        bank = _bank(oa, root)
        r = Run(oa, root / "oa")
        oa.write_json(root / "core.json", _plan(oa, bank))
        assert _give(oa, "plan", "--pin", ROOT, "--inputs", r.inputs, "--bank", bank, "--plan-core", root / "core.json") == 0
        assert _give(oa, "sources", "--pin", ROOT, "--inputs", r.inputs) == 0
        for arm in FIRST:
            assert r.give("setup", "--arm", arm) == 0
        _steps_in_this_process(patch, oa)
        seen = []
        while (rc := r.give("session", "--arms", 1)) == 9:     # split after every training; each time it goes on where it was
            seen.append([arm for arm in oa.ARMS if (r.run / arm / "run/gen_0002/train/manifest.json").exists()])
            scored = [arm for arm in oa.ARMS if oa.score_file(r.run, arm, 2).exists()]
            assert len(seen[-1]) == len(seen)                   # one more training each time
            assert len(seen) == 1 or set(seen[-1]) <= set(scored)
        assert (rc, len(seen) >= 2) == (0, True)
    return root


@pytest.fixture
def copied(oa: Any, done: Path, tmp_path: Path) -> Run:
    shutil.copytree(done / "oa", tmp_path / "oa")
    return Run(oa, tmp_path / "oa")


def test_the_tiny_run_goes_the_whole_way_and_its_control_is_the_banked_net(oa: Any, done: Path, copied: Run) -> None:
    assert json.loads((copied.run / "identity.json").read_text()) == {"equal": True, "differences": []}
    decision = json.loads((copied.run / "decision.json").read_text())
    assert decision["problems"] == []
    assert decision["control"] == "banked"
    assert decision["registered_plan"] is False
    assert decision["verdict"] in ("PASS", "STOP")
    assert {oa.CONTROL, *FIRST} < set(decision["levels"])
    assert any(arm.startswith("aurora") for arm in decision["levels"])
    assert copied.read() == decision                                        # a second reading says the same
    for arm in FIRST:
        kept = sorted(p.name for p in (copied.run / arm / "run/gen_0001/train").glob("*.pt"))
        assert kept == []                                                   # no later window reads them
        table = json.loads((copied.run / arm / "run/gen_0002/train/manifest.json").read_text())["config"]["realised"]["optimizer"]["param_group_table"]
        assert (table[0]["class"], table[0]["params"], table[2]["class"]) == ("muon", 21, "nadamw")
    plan = json.loads((copied.inputs / "plan.json").read_text())
    assert Path(plan["bank"]) == done / "bank"


def test_only_the_step_that_is_due_is_done(oa: Any, copied: Run) -> None:
    for argv in (("train", "--arm", "muon098_7e-3"), ("score",), ("identity",)):
        with pytest.raises(SystemExit, match="is not due"):
            copied.give(*argv)
    decision = json.loads((copied.run / "decision.json").read_text())
    oa.write_json(copied.run / "decision.json", {**decision, "verdict": "STOP"})
    with pytest.raises(SystemExit, match="is not due"):
        copied.give("train", "--arm", oa.GO_LOG)
    (copied.run / "STOP").write_text("")
    for argv in (("score",), ("identity",), ("train", "--arm", oa.GO_LOG)):
        with pytest.raises(SystemExit) as stop:
            copied.give(*argv)
        assert stop.value.code == 9


def test_the_arm_after_a_pass_changes_no_verdict(oa: Any, copied: Run) -> None:
    before = json.loads((copied.run / "decision.json").read_text())
    oa.write_json(copied.run / "decision.json", {**before, "verdict": "STOP"})
    assert oa.reported(copied.run) == ()                # no PASS, no such arm
    oa.write_json(copied.run / "decision.json", {**before, "verdict": "PASS"})
    assert oa.reported(copied.run) == (oa.GO_LOG,)
    assert copied.give("train", "--arm", oa.GO_LOG) == 0
    (copied.run / "HOLD").write_text("")                # a pause holds this arm too
    with pytest.raises(SystemExit) as stop:
        copied.give("score")
    assert stop.value.code == 9
    (copied.run / "HOLD").unlink()
    assert copied.give("score") == 0
    after = copied.read()
    assert {arm: x["problems"] for arm, x in after.pop("reported_only").items()} == {oa.GO_LOG: []}
    assert after == before


def _passed(oa: Any, copied: Run) -> None:
    """Say PASS, so that one more arm may be trained by name."""
    decision = json.loads((copied.run / "decision.json").read_text())
    oa.write_json(copied.run / "decision.json", {**decision, "verdict": "PASS"})


def _sealed(run: Run, arm: str) -> list[int]:
    return [k for k in (1, 2, 3) if (run.run / arm / f"run/gen_{k:04d}/train/manifest.json").exists()]


def test_nothing_is_trained_or_scored_when_the_gate_refuses(oa: Any, copied: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def refuse(device: str) -> None:
        asked.append(device)
        raise SystemExit(8)

    monkeypatch.setattr(oa.bn, "gate", refuse)
    _passed(oa, copied)
    score = oa.score_file(copied.run, "muon_5e-3", 2)
    score.unlink()
    for argv in (("train", "--arm", oa.GO_LOG), ("score",)):
        with pytest.raises(SystemExit) as stop:
            copied.give(*argv)
        assert stop.value.code == 8
    assert asked == ["cpu", "cpu"]
    assert not (copied.run / oa.GO_LOG).exists()        # not even set up: that opens the card's device too
    assert not score.exists()


def test_hold_ends_an_arm_between_two_windows_and_it_goes_on_there(oa: Any, copied: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    said, hold = oa.say, copied.run / "HOLD"

    def say(**what: object) -> None:
        said(**what)
        if what["stage"] == "window":
            hold.write_text("")

    monkeypatch.setattr(oa, "say", say)
    _passed(oa, copied)
    assert copied.give("train", "--arm", oa.GO_LOG) == 9
    assert _sealed(copied, oa.GO_LOG) == [1]
    hold.unlink()
    assert copied.give("train", "--arm", oa.GO_LOG) == 0
    assert _sealed(copied, oa.GO_LOG) == [1, 2]


def test_a_control_whose_first_window_is_another_is_found_and_trained_anew(oa: Any, copied: Run, done: Path, tmp_path: Path) -> None:
    bank = tmp_path / "bank"
    shutil.copytree(done / "bank", bank)
    oa.write_json(copied.inputs / "plan.json", {**json.loads((copied.inputs / "plan.json").read_text()), "bank": str(bank)})
    path = bank / "run/small/run/gen_0001/train/manifest.json"
    value = json.loads(path.read_text())
    losses = value["summary"]["losses"]
    name = next(k for k, v in losses.items() if isinstance(v, float) and v > 0)
    losses[name] = math.nextafter(losses[name], math.inf)                       # the last digit of one loss
    path.write_text(json.dumps(value))
    (copied.run / "identity.json").unlink()
    shutil.rmtree(copied.run / oa.CONTROL)
    assert copied.give("identity") == 0
    said = json.loads((copied.run / "identity.json").read_text())
    assert said["equal"] is False
    assert [x.split(":")[0] for x in said["differences"]] == [f"window 1.losses.{name}"]
    assert oa.due(copied.run, oa.load_plan(copied.inputs)) == ("train", oa.CONTROL, 2)


def test_a_session_ends_at_a_step_that_failed(oa: Any, copied: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    oa.score_file(copied.run, "muon_5e-3", 2).unlink()
    calls = []

    def run(argv: list[str], **_how: Any) -> Any:
        calls.append(argv[3])
        return SimpleNamespace(returncode=8)

    monkeypatch.setattr(oa.subprocess, "run", run)
    assert copied.give("session") == 8
    assert calls == ["score"]


def test_setup_refuses_a_torch_that_was_built_for_the_card(oa: Any, copied: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    assert _load("oa_tool", TOOL).card_build() == torch.version.cuda
    monkeypatch.setattr(oa, "card_build", lambda: "12.8")
    with pytest.raises(SystemExit, match="needs the processor's build of torch"):
        copied.give("setup", "--arm", oa.GO_LOG)
    assert not (copied.run / oa.GO_LOG).exists()


def test_other_first_weights_and_the_scores_of_another_net_are_noticed(oa: Any, copied: Run) -> None:
    seal = copied.run / "muon_5e-3/arm.json"
    oa.write_json(seal, {**json.loads(seal.read_text()), "starts_from_the_banked_weights": False})
    score = oa.score_file(copied.run, "muon_2.5e-3", 2)
    with np.load(score) as z:
        losses = {k: z[k] for k in z.files}
    train = copied.run / "muon_2.5e-3/run/gen_0002/train"
    assert str(losses["net_sha256"]) == json.loads((train / "manifest.json").read_text())["outputs"]["model_avg"]["sha256"]
    losses["net_sha256"] = np.asarray("0" * 64)
    np.savez(score, **losses)
    out = copied.read()
    assert out["verdict"] == "INVALID"
    assert out["problems"] == ["muon_5e-3: it did not start from the banked weights", "muon_2.5e-3: the scores of window 2 are those of another net"]


def _manifest(run: Run, arm: str, window: int, change: Callable[[dict[str, Any]], object]) -> None:
    path = run.run / arm / f"run/gen_{window:04d}/train/manifest.json"
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def _table(m: dict[str, Any]) -> list[dict[str, Any]]:
    return m["config"]["realised"]["optimizer"]["param_group_table"]


FAULTS: dict[str, tuple[str, Callable[[dict[str, Any]], object]]] = {
    "momentum": ("muon_momentum 0.9, not 0.95", lambda m: m["config"]["realised"]["optimizer"]["groups"][0].update(muon_momentum=0.9)),
    "scope": ("params 12, not 21", lambda m: _table(m)[0].update(params=12)),
    "the other tensors' rule": ("class adamw, not nadamw", lambda m: _table(m)[2].update({"class": "adamw"})),
    "matrix rate": ("rate 0.02, not", lambda m: _table(m)[0].update(lr=0.02)),
    "base rate": ("rate 0.005, not", lambda m: _table(m)[3].update(lr=0.005)),
    "updates": ("did not make the planned updates", lambda m: m["summary"].update(updates=1)),
    "state": ("did not carry the optimizer", lambda m: m["summary"].update(optimizer_continued=False)),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_makes_the_run_invalid(copied: Run, fault: str) -> None:
    message, change = FAULTS[fault]
    _manifest(copied, "muon_5e-3", 2, change)
    out = copied.read()
    assert out["verdict"] == "INVALID"
    assert any(message in x and x.startswith("muon_5e-3: window 2") for x in out["problems"]), out["problems"]
    assert "readings" not in out


@pytest.mark.parametrize(("key", "other"), [("aurora_polar_dtype", "auto"), ("aurora_wide_polar", False), ("aurora_momentum", 0.9)])
def test_an_aurora_that_did_not_run_as_published_makes_the_run_invalid(copied: Run, key: str, other: object) -> None:
    decision = json.loads((copied.run / "decision.json").read_text())
    arm = next(x for x in decision["levels"] if x.startswith("aurora"))

    def change(m: dict[str, Any]) -> None:
        for table in (_table(m), m["config"]["realised"]["optimizer"]["groups"]):
            if key in table[0]:
                table[0][key] = other

    _manifest(copied, arm, 2, change)
    out = copied.read()
    assert out["verdict"] == "INVALID"
    assert any(x.startswith(f"{arm}: window 2") and f"{key} {other}, not" in x for x in out["problems"]), out["problems"]


def test_other_rows_a_held_out_row_and_another_scorer_are_noticed(oa: Any, copied: Run) -> None:
    presented = copied.run / "muon_5e-3/run/gen_0002/train/presented.npz"
    with np.load(presented) as z:
        rows = {k: z[k] for k in z.files}
    np.savez(presented, **{k: v[::-1] if v.ndim else v for k, v in rows.items()})
    ledger = copied.run / "muon_2.5e-3/run/presentation_ledger.json"
    value = json.loads(ledger.read_text())
    next(iter(value["generations"].values()))["holdout_presented"] = 1
    ledger.write_text(json.dumps(value))
    score = oa.score_file(copied.run, oa.CONTROL, 2)
    with np.load(score) as z:
        losses = {k: z[k] for k in z.files}
    np.savez(score, **{**losses, "nll": losses["nll"] + 0.01})      # of the value, so that the order of the steps stays the same
    found = copied.read()["problems"]
    assert [x for x in found if "rows in their order" in x]
    assert [x for x in found if "a held-out row was presented" in x]
    assert [x for x in found if "does not give the banked scores" in x]


def test_an_altered_control_or_plan_is_refused(oa: Any, copied: Run, done: Path, tmp_path: Path) -> None:
    bank = tmp_path / "bank"
    shutil.copytree(done / "bank", bank)
    plan = json.loads((copied.inputs / "plan.json").read_text())
    oa.write_json(copied.inputs / "plan.json", {**plan, "bank": str(bank)})
    arm = json.loads((bank / "run/small/arm.json").read_text())
    arm["settings"]["0.001"]["w_wdl"] = 0.5
    oa.write_json(bank / "run/small/arm.json", arm)
    with pytest.raises(SystemExit, match=r"not those of the banked net: \['w_wdl'\]"):
        copied.give("setup", "--arm", "muon098_7e-3")
    oa.write_json(copied.inputs / "plan.json", {**plan, "tool_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="another version of this tool"):
        copied.read()


def test_a_window_that_differs_in_the_last_digit_is_not_the_banked_one(oa: Any, done: Path) -> None:
    record = oa.window_record(done / "bank/run/small/run/gen_0001/train")
    assert oa.unlike(record, json.loads(json.dumps(record)), "w") == []
    other = json.loads(json.dumps(record))
    other["raw_l2_norm"] = math.nextafter(other["raw_l2_norm"], math.inf)
    other["losses"]["a loss of newer code"] = 1.0
    assert len(oa.unlike(record, other, "w")) == 1


def test_an_arm_whose_gradient_is_not_finite_has_lost(oa: Any, copied: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def breaks(_args: Any, _run: Path, _k: int) -> None:
        raise RuntimeError("non-finite gradient")

    args = SimpleNamespace(pin=str(ROOT), inputs=str(copied.inputs), run=str(copied.run), device="cpu")
    c = oa.arm_context(args, oa.GO_LOG)
    monkeypatch.setattr(c["loop"], "do_train", breaks)
    assert oa.train_to(c, 2, "cpu") == 0
    assert oa.failed(copied.run, c["arm"], 1)
    assert oa.level(copied.run, c["arm"], 2)["policy"] == math.inf


# ---------------------------------------------------------------- the further rates of Aurora after the session, report only

@pytest.fixture
def extra(oa: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setitem(sys.modules, "oa_tool", oa)
    return _load("oa_extra", EXTRA)


def _ended(world: World) -> tuple[Path, dict[str, Any]]:
    readings = world.walk()
    world.oa.write_json(world.run / "decision.json", {"verdict": readings[-1]["word"], "readings": readings})
    return world.run, world.plan


FAR = {"muon_5e-3": 1.72, "muon_2.5e-3": 1.73, "muon_1e-2": 1.74, "aurora_5e-3": 1.75}
CLOSE = {"muon_5e-3": 1.66, "muon_2.5e-3": 1.67, "muon_1e-2": 1.67, "aurora_5e-3": 1.67}


@pytest.mark.parametrize(("scores", "longer", "words", "arms"), [
    (FAR, {}, ["STOP"], ("aurora_2.5e-3", "aurora_1e-2")),                                              # half the rate first
    ({**FAR, "aurora_5e-3": 1.71}, {}, ["STOP"], ("aurora_2.5e-3", "aurora_1e-2")),                     # Aurora better, but far behind
    ({**FAR, "aurora_5e-3": 1.675}, {}, ["STOP"], ("aurora_1e-2",)),                                    # it had its further rate, 2.5e-3
    ({**FAR, "muon_1e-2": 1.70, "aurora_1e-2": 1.75}, {}, ["STOP"], ("aurora_5e-3", "aurora_2e-2")),    # the borrowed rate is another
    (CLOSE, {"muon_5e-3": 1.65}, ["LONGER", "PASS"], ("aurora_2.5e-3", "aurora_1e-2")),
    (CLOSE, {"muon_5e-3": 1.67}, ["LONGER", "STOP"], ("aurora_2.5e-3", "aurora_1e-2")),
])
def test_half_and_twice_the_borrowed_rate_are_owed(extra: Any, oa: Any, tmp_path: Path, scores: dict[str, float], longer: dict[str, float],
                                                   words: list[str], arms: tuple[str, ...]) -> None:
    world = World(oa, tmp_path, {**BASE, **scores}, longer=longer, noise=0.01)
    run, plan = _ended(world)
    assert [r["word"] for r in json.loads((run / "decision.json").read_text())["readings"]] == words
    assert extra.owed(run, plan) == arms
    assert extra.step_of(run, plan, arms) == ("train", arms[0])


def test_no_further_rate_without_the_registered_end(extra: Any, oa: Any, tmp_path: Path) -> None:
    run, plan = _ended(World(oa, tmp_path / "pass", BASE))                                                   # PASS at once
    with pytest.raises(SystemExit, match="no further rate is owed"):
        extra.owed(run, plan)
    better = {**CLOSE, "muon_5e-3": 1.665, "aurora_5e-3": 1.66}
    run, plan = _ended(World(oa, tmp_path / "aurora", {**BASE, **better}, longer={"aurora_5e-3": 1.65}, noise=0.01))   # Aurora passed by itself
    assert json.loads((run / "decision.json").read_text())["verdict"] == "PASS"
    with pytest.raises(SystemExit, match="no further rate is owed"):
        extra.owed(run, plan)
    run, plan = _ended(World(oa, tmp_path / "far", {**BASE, **FAR}))
    decision = json.loads((run / "decision.json").read_text())
    for other in ({**decision, "verdict": "INVALID"}, {**decision, "readings": []}):
        oa.write_json(run / "decision.json", other)
        with pytest.raises(SystemExit, match="no further rate is run"):
            extra.owed(run, plan)
    oa.score_file(run, "aurora_5e-3", 18).unlink()
    with pytest.raises(SystemExit, match="the session has not ended; its next step is score"):
        extra.owed(run, plan)


def _files(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_the_further_rates_are_trained_and_reported_and_touch_nothing_of_the_session(
    extra: Any, oa: Any, copied: Run, done: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _steps_in_this_process(monkeypatch, oa, extra)
    # A bank whose control is far better, so that the session ends with STOP.
    bank = tmp_path / "bank"
    shutil.copytree(done / "bank", bank)
    oa.write_json(copied.inputs / "plan.json", {**json.loads((copied.inputs / "plan.json").read_text()), "bank": str(bank)})
    for path in (bank / "run/scores/small_w02.npz", oa.score_file(copied.run, oa.CONTROL, 2)):
        with np.load(path) as z:
            scores = {k: z[k] for k in z.files}
        scores["ce"] = scores["ce"] - 1.0
        np.savez(path, **scores)
    (copied.run / "decision.json").unlink()
    assert copied.give("session") == 0
    assert json.loads((copied.run / "decision.json").read_text())["verdict"] == "STOP"

    plan = oa.load_plan(copied.inputs)
    arms = extra.owed(copied.run, plan)
    with pytest.raises(SystemExit, match="was not set up from the banked weights"):
        _give(extra, "train", *copied.card, "--arm", arms[0])
    for arm in arms:
        assert copied.give("setup", "--arm", arm) == 0
    before = _files(copied.run)
    with monkeypatch.context() as patch:                            # the tool's own gate stands before it
        patch.setattr(oa.bn, "gate", lambda _device: sys.exit(8))
        with pytest.raises(SystemExit) as stop:
            _give(extra, "train", *copied.card, "--arm", arms[0])
        assert stop.value.code == 8
    (copied.run / "HOLD").write_text("")
    with pytest.raises(SystemExit) as stop:
        _give(extra, "train", *copied.card, "--arm", arms[0])
    assert stop.value.code == 9
    (copied.run / "HOLD").unlink()
    assert _files(copied.run) == before

    left = []
    for _ in arms:                                                  # one training at a time
        assert _give(extra, "run", *copied.card, "--arms", 1) == 0
        left.append(json.loads((copied.run / extra.REPORT).read_text())["not_run"])
    assert left == [list(arms[k:]) for k in range(1, len(arms) + 1)]
    report = json.loads((copied.run / extra.REPORT).read_text())
    assert (report["decides"], report["the_sessions_word"]) == ("nothing", "STOP")
    for arm in arms:
        assert report["aurora"][arm]["problems"] == []
        assert report["aurora"][arm]["against_the_best_nadamw"]["policy"]["lead"] < -0.5
        assert report["aurora"][arm]["ran"] == "after the session"
    after = _files(copied.run)
    grows = {f"{arm}/run/lineage_sha_cache.json" for arm in arms}                     # the trainer's own cache in the folders of these arms
    assert {k for k, v in before.items() if after.get(k) != v} <= grows               # not the decision, the scores, a seal or a window
    assert all(k.startswith((*(f"{arm}/" for arm in arms), *(f"scores/{arm}_" for arm in arms), extra.REPORT)) for k in after.keys() - before.keys())
    assert copied.read() == json.loads((copied.run / "decision.json").read_text())    # the tool's reading is the same
    with pytest.raises(SystemExit, match="is not due; the next step is read"):
        _give(extra, "train", *copied.card, "--arm", arms[0])


def test_the_record_names_the_scripts_that_lie_there(extra: Any) -> None:
    record = RECORD.read_text()
    for path in (TOOL, EXTRA):
        assert hashlib.sha256(path.read_bytes()).hexdigest() in record
    assert hashlib.sha256(TOOL.read_bytes()).hexdigest() == extra.TOOL_SHA256
