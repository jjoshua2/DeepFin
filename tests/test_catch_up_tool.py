"""Run CU's own tool and the amendment to its record (docs/experiments/2026-12-24-catch-up-larger-net.md). A tiny net goes through the whole tool on made-up
generations of two links, with the loop's own training phase; then one fault is planted for each check, in copies of that run. No game is played: the match's
files are written here in the runner's form."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from tests.test_catch_up_record import _load

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-catch-up-larger-net.md"
FOLDER = DOCS / "source/2026-12-24-catch-up-larger-net"
FILES = {"clocktest": DOCS / "source/2026-12-24-compiled-forward-clock/clocktest.py.txt", "costcell": FOLDER / "costcell.py.txt",
         "gr_tool": DOCS / "source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt", "bn_tool": DOCS / "source/2026-12-23-bigger-net-stage1/bn_tool.py.txt"}
ROOT = DOCS.parents[1]
HOLDOUT, ROWS, LAST = 0.25, 48, 8
SEARCH = {"shape": "training", "source": "x", "gumbel": {"c_scale": 1.0}, "vloss_weight": 1}
PANEL = {"draw_rule": "threefold", "max_plies": 600, "ours": {
    "search_shape": "training", "sims": 256, "temperature": 0.1, "eval_max_batch": 4096, "syzygy": "tb", "gumbel_add_noise": False, "search": SEARCH,
    "gumbel_spec": "c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold,q_spread_floor=2.0"}}


def _tool(patch: pytest.MonkeyPatch) -> Any:
    for name, path in FILES.items():        # as they lie beside the tool in a bank
        patch.setitem(sys.modules, name, _load(name, path))
    vars(sys.modules["gr_tool"])["BOOT"] = 500
    return _load("cu_tool", FOLDER / "cu_tool.py.txt")


@pytest.fixture
def cu(monkeypatch: pytest.MonkeyPatch) -> Any:
    return _tool(monkeypatch)


@pytest.fixture(scope="module")
def amend() -> Any:
    return _load("catch_up_amendment", FOLDER / "amend.py.txt")


def _give(cu: Any, *argv: object) -> int:
    old, sys.argv = sys.argv, ["cu_tool.py", *map(str, argv)]
    try:
        return cu.main()
    finally:
        sys.argv = old


def _edit(path: Path, change: Callable[[Any], object]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def _arch() -> dict[str, Any]:
    from tests.test_simple_rl_replay import _arch as tiny       # it needs the compiled extensions, the record's own tests do not

    return tiny()


# ---------------------------------------------------------------- a tiny line of two links, and the tool's whole way over it

def _held(game: int) -> bool:
    return int.from_bytes(hashlib.sha256(f"holdout:{game}".encode()).digest()[:8], "little") / 2**64 < HOLDOUT


def _generation(gen: Path, g: int, net: Path | None) -> None:
    """A sealed generation of the line. Generation 5 plays one game of generation 3 again."""
    from chess_anti_engine.simple_rl.common import sha256_tree
    from tests.test_simple_rl_learn import _write_generation

    _write_generation(gen.parent, g, ROWS)
    collect, train, meta = gen / "collect", gen / "train", gen / "collect/shards/shard_00000.meta.npz"
    ids = 1000 * g + np.arange(ROWS) // 4
    if g == 5:
        ids[:4] = 3000
        with np.load(meta) as z:
            small: dict[str, Any] = {k: z[k] for k in z.files}
        small["game_id"] = ids
        np.savez(meta, **small)
    (collect / "games.jsonl").write_text("".join(json.dumps({"game_id": int(i)}) + "\n" for i in np.unique(ids)))
    outputs = {n: {"path": str(collect / f), "sha256": sha256_tree(collect / f)} for n, f in (("shards", "shards"), ("games", "games.jsonl"))}
    (collect / "manifest.json").write_text(json.dumps({
        "schema": "SIMPLE_RL_STAGE_V1", "stage": "collect", "generation": g, "config": {"arch": _arch(), "settings": {"device": "cpu"}},
        "inputs": {"checkpoint": {"path": "actor.pt", "sha256": f"{g:064x}"}}, "outputs": outputs, "counts": {"rows": ROWS, "shards": 1, "games": ROWS // 4}, "stats": {}}))
    train.mkdir()
    sealed = {}
    if net is not None:
        shutil.copyfile(net, train / "model_avg.pt")
        sealed = {"model_avg": {"path": str(train / "model_avg.pt"), "sha256": sha256_tree(train / "model_avg.pt")}}
    held = sum(_held(int(i)) for i in ids)
    (train / "manifest.json").write_text(json.dumps({
        "schema": "SIMPLE_RL_STAGE_V1", "stage": "train", "generation": g, "config": {"settings": {"holdout_frac": HOLDOUT}}, "outputs": sealed,
        "summary": {"weight_average": {"heldout_average": {"rows": held, "policy_rows": held, "policy_ce": 2.5, "value_nll": 1.1}}}}))


def _line(root: Path) -> Path:
    from tests.simple_rl_helpers import save_tiny_checkpoint

    links, net = root / "links", save_tiny_checkpoint(root / "line.pt", seed=1)
    for link, first, last in (("AA-01-x", 1, 5), ("BB-01-y", 6, LAST)):
        for g in range(first, last + 1):
            _generation(links / link / "A/loop" / f"gen_{g:04d}", g, net if g == LAST else None)
    for g in range(1, 6):                   # the second link's copy of the first one's small files
        shutil.copytree(links / "AA-01-x/A/loop" / f"gen_{g:04d}", links / "BB-01-y/A/loop" / f"gen_{g:04d}", ignore=shutil.ignore_patterns("*.zarr"))
    (links / "AA-HOLD").write_text("")
    return links


def _book(path: Path, count: int) -> Path:
    draw, seen, lines = random.Random(1), set(), []
    while len(lines) < count:
        board = chess.Board()
        for _ in range(16):
            if not any(board.legal_moves):
                break
            board.push(draw.choice(sorted(board.legal_moves, key=str)))
        if len(board.move_stack) == 16 and board.epd() not in seen:
            seen.add(board.epd())
            lines.append(json.dumps({"line": f"{chess.STARTING_FEN} | {' '.join(m.uci() for m in board.move_stack)}"}))
    path.write_text("\n".join(lines) + "\n")
    return path


def _proof_plan(cu: Any) -> dict[str, Any]:
    flags = list(cu.REGISTERED["train_flags"])
    for flag, value in (("--batch-size", "8"), ("--warmup-steps", "6"), ("--holdout-frac", str(HOLDOUT))):
        flags[flags.index(flag) + 1] = value
    return {**cu.REGISTERED, "net": {"embed_dim": 48, "num_heads": 2, "num_layers": 2}, "windows": 6, "held_out": 3, "last_windows": 2, "lr": 0.003, "train_flags": flags,
            "look": {"window": 4, "mean_of": 2, "hopeless_above": 5.0}, "score_windows": [2, 4, 6], "match": {**cu.REGISTERED["match"], "first": 20, "pairs": 60}}


class Bank:
    """A bank with its inputs and its run."""

    def __init__(self, cu: Any, root: Path) -> None:
        self.cu, self.root, self.inputs, self.run = cu, root, root / "inputs", root / "run"
        self.on = ("--pin", ROOT, "--inputs", self.inputs, "--run", self.run, "--device", "cpu")

    def give(self, command: str, *more: object) -> int:
        return _give(self.cu, command, *self.on, *more)

    def plan(self, links: Path, last: int = LAST) -> int:
        (self.root / "core.json").write_text(json.dumps(_proof_plan(self.cu)))
        (self.root / "panel.json").write_text(json.dumps(PANEL))
        return _give(self.cu, "plan", "--pin", ROOT, "--inputs", self.inputs, "--links", links, "--names", "AA,BB", "--last", last, "--book", _book(self.root / "book.jsonl", 70),
                     "--skip", 10, "--panel", self.root / "panel.json", "--plan-core", self.root / "core.json")

    def due(self, reading: float = -500.0, *more: object) -> int:       # so early a generation has a threshold far below zero
        return _give(self.cu, "due", "--inputs", self.inputs, "--run", self.run, "--reading", reading, *(more or ("--no-costs",)))

    def read(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        assert _give(self.cu, "read", "--run", self.run, "--inputs", self.inputs, "--out", out) == 0
        return json.loads(out.read_text())

    def train_dir(self, window: int) -> Path:
        return self.run / f"large/run/gen_{window:04d}/train"

    def runner(self, part: str, wins: int, losses: int = 0) -> Callable[[list[str], Path, Path, str], int]:
        """In place of the match runner: what it leaves when the new net wins with white in the first ``wins`` pairs, and with black in all but the last ``losses``."""
        cu, plan = self.cu, self.cu.of_part(json.loads((self.inputs / "plan.json").read_text()), part)
        openings = [x.split("]")[-1] for x in (self.inputs / part / "openings.pgn").read_text().split("\n\n") if x.strip() and not x.startswith("[")]
        m = plan["match"]
        assert len(openings) == m["pairs"]

        def runner(cmd: list[str], d: Path, _pin: Path, _stage: str) -> int:
            assert cmd[cmd.index("--openings") + 1] == str(self.inputs / part / "openings.pgn")
            assert cmd[cmd.index("--candidate") + 1] == str(self.train_dir(6) / "model_avg.pt")
            assert cmd[cmd.index("--reference") + 1] == str(self.inputs / "line_avg.pt")
            assert (cmd[cmd.index("--games") + 1], cmd[cmd.index("--label") + 1]) == (str(2 * m["pairs"]), "catch-up")
            games, pgn = [], []
            for pair, moves in enumerate(openings):
                for white in (True, False):
                    won = pair < (wins if white else m["pairs"] - losses)
                    result = "1-0" if won is white else "0-1"
                    games.append({"kind": "game", "pair_id": pair, "a_is_white": white, "result": result, "score_candidate": float(won), "opening_uci": moves.split()})
                    names = ("large", "small") if white else ("small", "large")
                    pgn += [f'[White "{names[0]}"]', f'[Black "{names[1]}"]', f'[Result "{result}"]']
            (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
            (d / "match.pgn").write_text("\n".join(pgn) + "\n")
            (d / "match.rc").write_text("0\n")
            (d / "match.jsonl").write_text(json.dumps({
                "candidate_sha256": cu.sha(self.train_dir(6) / "model_avg.pt"), "reference_sha256": cu.sha(self.inputs / "line_avg.pt"),
                "openings_sha256": cu.sha(self.inputs / part / "openings.pgn"), "truncated": False, "resumed_pairs": 0, "game_log_agrees": True, "games": 2 * m["pairs"],
                "pairs": m["pairs"], "sims_candidate": 256, "sims_reference": 256, "seed": m["seed"], "draw_rule": "threefold", "temperature": 0.1, "gumbel_add_noise": False,
                "search_candidate": SEARCH, "search_reference": SEARCH, "max_plies": 600, "max_plies_unresolved": 0, "score": (wins + m["pairs"] - losses) / (2 * m["pairs"])}))
            return 0
        return runner

    def play(self, part: str, wins: int, losses: int = 0) -> None:
        self.cu.bn.play_match = self.runner(part, wins, losses)
        assert self.give("match", "--syzygy", "tb", "--part", part) == 0


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tool's own way from the links to the losses, once."""
    root = tmp_path_factory.mktemp("catch_up")
    links = _line(root)
    with pytest.MonkeyPatch.context() as patch:
        bank = Bank(_tool(patch), root / "bank")
        bank.root.mkdir()
        assert bank.plan(links) == 0
        assert bank.give("setup") == 0
        with pytest.raises(SystemExit, match="give `due` first"):
            bank.give("train")
        assert bank.due() == 0
        assert bank.give("train", "--stop-after", 2) == 9
        first = (bank.train_dir(2) / "manifest.json").read_bytes()
        assert bank.give("train") == 0                              # goes on at window 3
        assert (bank.train_dir(2) / "manifest.json").read_bytes() == first
        assert (bank.train_dir(4) / "manifest.json").exists()
        assert not bank.train_dir(5).exists()                       # the first start ends at the look
        with pytest.raises(SystemExit, match="not finished"):
            bank.give("score")
        assert bank.give("train") == 0
        assert bank.give("score") == 0
        assert bank.read()["word"] == "MATCH OWED"
    return bank.root


@pytest.fixture
def bank(cu: Any, trained: Path, tmp_path: Path) -> Bank:
    shutil.copytree(trained, tmp_path / "bank")
    return Bank(cu, tmp_path / "bank")


def test_the_plan_takes_each_generation_from_the_link_that_played_it(bank: Bank, trained: Path) -> None:
    plan, sources = json.loads((bank.inputs / "plan.json").read_text()), (bank.inputs / "sources.txt").read_text().splitlines()
    assert (plan["generations"], plan["deciding_generations"], plan["last"]) == ([3, 4, 5, 6, 7, 8], [6, 7, 8], 8)
    assert [Path(s).relative_to(trained.parent / "links").parts[0] for s in sources] == ["AA-01-x"] * 3 + ["BB-01-y"] * 3
    assert json.loads((bank.inputs / "shared_games.json").read_text()) == {"3000": [3, 5]}
    shape, line = json.loads((bank.inputs / "large.json").read_text()), json.loads(json.dumps(_arch()))
    assert {k: v for k, v in shape.items() if v != line[k]} == {"embed_dim": 48, "num_layers": 2}
    assert set(line) - set(shape) == {"_schema_version"}
    books = [(bank.inputs / part / "openings.pgn").read_text().count("[Result ") for part in ("first", "rest")]
    assert books == [20, 40]
    with pytest.raises(SystemExit, match="written once"):
        bank.plan(trained.parent / "links")


def test_the_plan_refuses_a_line_net_that_was_not_sealed(cu: Any, trained: Path, tmp_path: Path) -> None:
    links = tmp_path / "links"
    shutil.copytree(trained.parent / "links", links)
    for m in links.glob("*/A/loop/gen_*/collect/manifest.json"):
        m.write_text(m.read_text().replace(str(trained.parent), str(tmp_path)))
    with (links / "BB-01-y/A/loop" / f"gen_{LAST:04d}" / "train/model_avg.pt").open("ab") as f:
        f.write(b"x")
    bank = Bank(cu, tmp_path / "bank")
    bank.root.mkdir()
    with pytest.raises(SystemExit, match="is not the one that its manifest sealed"):
        bank.plan(links)
    assert not (bank.inputs / "plan.json").exists()


def test_the_setup_hides_the_card_before_anything_asks_for_it(cu: Any, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under WSL2 the plain question opens the card's device. A CPU build opens nothing, so here only what each question finds set is seen; the record names the trace."""
    import os

    import torch

    switches, asked = ("CUDA_VISIBLE_DEVICES", "PYTORCH_NVML_BASED_CUDA_CHECK"), []
    monkeypatch.setenv(switches[0], "0")
    monkeypatch.delenv(switches[1], raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(asked.append([os.environ.get(s) for s in switches])))
    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    assert bank.give("setup") == 0
    assert asked                                                    # it does ask, when it saves the new net
    assert all(a == ["", "1"] for a in asked)
    assert [os.environ.get(s) for s in switches] == ["0", None]     # as it was


def test_the_net_trained_as_planned(bank: Bank) -> None:
    """Each trainable row once, the game that two generations hold in both of them, the lower rate at the end, and never a held-out row."""
    arm = json.loads((bank.run / "large/arm.json").read_text())
    trainable = [sum(not _held(3000 if g == 5 and i < 4 else 1000 * g + i // 4) for i in range(ROWS)) for g in range(3, 9)]
    assert [w["train_rows"] for w in arm["windows"]] == trainable
    assert [w["lr"] for w in arm["windows"]] == [0.003] * 4 + [0.00025] * 2
    assert bank.cu.training_faults(bank.run, json.loads((bank.inputs / "plan.json").read_text()), 6) == []
    manifest = json.loads((bank.train_dir(6) / "manifest.json").read_text())
    assert manifest["summary"]["presentations"] == 1
    assert manifest["summary"]["realised_lr_param_groups"] == [0.00025] * len(manifest["summary"]["realised_lr_param_groups"])
    assert [k for k in range(1, 7) if (bank.train_dir(k) / "model_avg.pt").exists()] == [2, 4, 6]
    assert (bank.train_dir(6) / "model.pt").exists()                # a later record could go on from here


def test_a_training_that_breaks_off_again_and_again_ends_with_the_same_net(cu: Any, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As when another job takes the card's memory: the generation in progress is lost, the next start trains it again from the one before. The trainer must not go on
    with the next batch in place of the one that broke, as it may for rows that it draws at random."""
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    assert bank.give("setup") == 0
    assert bank.due() == 0
    updates = [w["updates"] for w in json.loads((bank.run / "large/arm.json").read_text())["windows"]]
    breaks = {1: "gradient", updates[0] + 1: "gradient", updates[0] + 5: "step", sum(updates[:3]) + 9: "gradient", sum(updates[:4]) + 14: "step"}      # by the count over all starts
    count, broken, backward = [0], [], torch.Tensor.backward

    def full(where: str) -> None:
        if breaks.get(count[0]) == where:
            broken.append(where)
            raise torch.OutOfMemoryError("CUDA out of memory (planted)")

    def gradient(*a: Any, **k: Any) -> None:
        count[0] += 1
        full("gradient")
        backward(*a, **k)
    monkeypatch.setattr(torch.Tensor, "backward", gradient)
    hook = register_optimizer_step_pre_hook(lambda *_: full("step"))
    starts = 0
    try:
        while not (bank.train_dir(6) / "manifest.json").exists():
            starts += 1
            with contextlib.suppress(RuntimeError):
                assert bank.give("train") == 0
    finally:
        hook.remove()
    assert (broken, starts) == (list(breaks.values()), len(breaks) + 2)             # every break ended the command; the look ended one more
    for k in (2, 4, 6):                                             # the nets that are scored, and what a later training would go on from
        mine, theirs = ([json.loads((r / f"run/large/run/gen_{k:04d}/train/manifest.json").read_text())["outputs"][n]["sha256"] for n in ("model", "model_avg", "presented")]
                        for r in (tmp_path, trained))
        assert mine == theirs
    assert cu.training_faults(bank.run, json.loads((bank.inputs / "plan.json").read_text()), 6) == []


def test_the_look_compares_the_two_nets_of_each_generation(bank: Bank) -> None:
    got = json.loads((bank.run / "look.json").read_text())
    each = [json.loads((bank.train_dir(k) / "manifest.json").read_text())["summary"]["weight_average"]["heldout_average"] for k in (3, 4)]
    assert got["by_window"] == pytest.approx([x["policy_ce"] - 2.5 for x in each])
    assert got["behind"] == pytest.approx(sum(x["policy_rows"] * (x["policy_ce"] - 2.5) for x in each) / sum(x["policy_rows"] for x in each))
    assert (got["window"], got["hopeless"]) == (4, False)
    _edit(bank.inputs / "line_heldout.json", lambda x: x["6"].update(rows=99))      # generation 6 is window 4
    with pytest.raises(SystemExit, match=r"do not match plan\.json"):
        bank.read()
    _edit(bank.inputs / "plan.json", lambda p: p["files"].update({"line_heldout.json": bank.cu.sha(bank.inputs / "line_heldout.json")}))
    with pytest.raises(SystemExit, match="same held-out rows"):
        bank.read()


def test_a_loss_that_is_no_number_does_not_pass_the_look(bank: Bank) -> None:
    for k in (5, 6):
        shutil.rmtree(bank.train_dir(k))
    _edit(bank.train_dir(4) / "manifest.json", lambda m: m["summary"]["weight_average"]["heldout_average"].update(policy_ce=math.nan))
    with pytest.raises(SystemExit, match="no number"):
        bank.give("train")
    assert not bank.train_dir(5).exists()


def test_a_hopeless_net_ends_at_the_look(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    for k in (5, 6):
        shutil.rmtree(bank.train_dir(k))
    behind = json.loads((bank.run / "look.json").read_text())["behind"]
    _edit(bank.inputs / "plan.json", lambda p: p["look"].update(hopeless_above=behind + 0.001))
    assert bank.read()["word"] == "INVALID"                         # not hopeless, and not finished
    _edit(bank.inputs / "plan.json", lambda p: p["look"].update(hopeless_above=behind - 0.001))
    assert bank.give("train") == 10
    assert not (bank.train_dir(5) / "manifest.json").exists()
    got = bank.read()
    assert (got["word"], got["ended"]) == ("NOT CAUGHT UP", "at the look after 4 of 6 generations")
    assert not {"losses", "match"} & set(got)
    assert bank.give("match", "--syzygy", "tb", "--part", "first") == 10
    assert "the part `first` is not owed" in capsys.readouterr().out


def test_not_due_trains_nothing(cu: Any, trained: Path, tmp_path: Path) -> None:
    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    _edit(bank.inputs / "plan.json", lambda p: p.update(last=975))
    assert bank.due(70.0) == 10
    assert bank.give("train") == 10
    assert not (bank.run / "large").exists()
    assert bank.read()["word"] == "NOT DUE"
    with pytest.raises(SystemExit, match="written once"):
        bank.due(69.9)
    (bank.run / "due.json").unlink()
    assert bank.due(69.9) == 0
    assert bank.due(69.9) == 0


@pytest.mark.parametrize(("cell", "line", "cost", "word"), [
    (None, 25.0, 1.16, "DUE"), ({"verdict": "READ", "cost_of_a_generation": {"384x8": 1.205, "384x12": 1.4}}, 35.0, 1.205, "DUE"), ({"verdict": "UNREAD", "problems": []}, 25.0, 1.16, "DUE"), ({"verdict": "READ", "cost_of_a_generation": {"384x8": 1.12, "384x12": 1.4}}, 20.0, 1.12, "DUE"),
    ({"verdict": "READ", "cost_of_a_generation": {"384x8": 1.21, "384x12": 1.4}}, 35.0, 1.21, "NOT WITHOUT AN AMENDMENT")])
def test_the_costs_set_the_line_before_anything_trains(cu: Any, trained: Path, tmp_path: Path, cell: dict[str, Any] | None, line: float, cost: float, word: str) -> None:
    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    _edit(bank.inputs / "plan.json", lambda p: p.update(last=975))
    if cell is not None:
        (tmp_path / "cell.json").write_text(json.dumps(cell))
    assert bank.due(50.0, *([] if cell is None else ["--costs", tmp_path / "cell.json"])) == (0 if word == "DUE" else 10)
    got = json.loads((bank.run / "due.json").read_text())
    assert (got["line_of_the_match"], got["cost"], got["threshold"], got["word"]) == (line, cost, 70.0, word)


def test_a_cost_that_gives_just_the_highest_line_is_allowed_and_no_cost_must_be_said(cu: Any, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    _edit(bank.inputs / "plan.json", lambda p: p.update(last=975))
    with pytest.raises(SystemExit) as ended:                        # neither the cell's costs nor a word that there are none
        _give(cu, "due", "--inputs", bank.inputs, "--run", bank.run, "--reading", 50)
    assert ended.value.code == 2
    assert not (bank.run / "due.json").exists()
    monkeypatch.setattr(cu.cc, "MOST", cu.cc.switch_line(cu.UPPER_BOUND))
    assert bank.due(50.0) == 0


# ---------------------------------------------------------------- the match and the words

@pytest.mark.parametrize(("first", "rest", "word"), [(0, None, "STOP"), (1, None, "MORE PAIRS OWED"), (8, 12, "SWITCH MAY BE REGISTERED"), (2, 0, "STOP"), (2, 2, "BELOW THE LINE")])
def test_the_words(bank: Bank, first: int, rest: int | None, word: str) -> None:
    bank.play("first", first)
    if rest is not None:
        assert bank.read()["word"] == "MORE PAIRS OWED"
        bank.play("rest", rest)
    d = bank.read()
    assert (d["word"], d["registered_plan"]) == (word, False)
    assert d["match"]["first"]["elo"] == pytest.approx(-400 * math.log10(40 / (first + 20) - 1))
    if rest is None:
        if word == "STOP":
            assert bank.give("match", "--syzygy", "tb", "--part", "rest") == 10
        return
    x = np.array([1.0] * (first + rest) + [0.5] * (60 - first - rest))
    p, se = x.mean(), x.std(ddof=1) / math.sqrt(60)
    assert d["whole"]["elo"] == pytest.approx(-400 * math.log10(1 / p - 1))
    assert d["whole"]["elo"] - d["whole"]["low"] == pytest.approx(1.96 * se * 400 / math.log(10) / (p * (1 - p)))
    assert bank.give("match", "--syzygy", "tb", "--part", "rest") == 0       # played is played


def test_the_first_part_is_judged_by_its_point(bank: Bank) -> None:
    bank.play("first", 1, 1)
    d = bank.read()
    assert (d["match"]["first"]["elo"], d["word"]) == (pytest.approx(0), "STOP")
    assert d["match"]["first"]["high"] > 10


def _behind(bank: Bank, nats: float) -> None:
    """Give the line's net losses that put the new one so far behind."""
    with np.load(bank.run / "scores/line.npz") as z:
        line: dict[str, Any] = {k: z[k] for k in z.files}
    with np.load(bank.run / "scores/large_w06.npz") as z:
        line["ce"] = np.full(line["ce"].size, float(z["ce"].mean()) - nats)
    np.savez(bank.run / "scores/line.npz", **line)


@pytest.mark.parametrize(("nats", "short"), [(0.0149, "STOP"), (0.0151, "NOT CAUGHT UP"), (0.5, "NOT CAUGHT UP")])
def test_the_loss_never_decides_whether_the_match_is_played(bank: Bank, nats: float, short: str) -> None:
    _behind(bank, nats)
    d = bank.read()
    assert (d["word"], round(d["losses"]["policy_behind"]["behind"], 4)) == ("MATCH OWED", nats)
    shutil.copytree(bank.root, bank.root.with_name("other"))
    bank.play("first", 0)                                           # below +10 the loss gives the end its name
    assert bank.read()["word"] == short
    assert bank.give("match", "--syzygy", "tb", "--part", "rest") == 10
    other = Bank(bank.cu, bank.root.with_name("other"))
    other.play("first", 8)                                          # from there on it plays no part
    assert other.read()["word"] == "MORE PAIRS OWED"
    other.play("rest", 12)
    assert other.read()["word"] == "SWITCH MAY BE REGISTERED"


def test_the_word_beside_the_rule_of_the_cost_cell(cu: Any) -> None:
    """Within the limit the two agree everywhere. Beyond it only a first part below +10 is called something else than STOP, and a missing number has no word."""
    seen = set()
    for first in (None, -30.0, 9.9, 10.0, 50.0):
        for whole in (None, (5.0, -4.0), (19.9, 8.0), (20.0, 9.0)) if first is not None and first >= 10 else (None,):
            seen.add(cu.cc.word(0.015, 20.0, first, whole))
            assert cu.word_of(0.015, 20.0, first, whole) == cu.cc.word(0.015, 20.0, first, whole)
            assert cu.word_of(0.0151, 20.0, first, whole) == ("NOT CAUGHT UP" if first in (-30.0, 9.9) else cu.cc.word(0.015, 20.0, first, whole))
    assert seen == {"MATCH OWED", "STOP", "MORE PAIRS OWED", "BELOW THE LINE", "SWITCH MAY BE REGISTERED"}
    for numbers in ((math.nan, 20.0), (math.inf, 20.0, 0.0), (0.0, 20.0, math.nan), (0.0, 20.0, 50.0, (20.0, math.nan))):
        with pytest.raises(ValueError, match="a number is missing"):
            cu.word_of(*numbers)


def test_the_match_refuses_another_line_net(bank: Bank) -> None:
    with (bank.inputs / "line_avg.pt").open("ab") as f:
        f.write(b"x")
    bank.cu.bn.play_match = lambda *_: pytest.fail("a game was played")
    with pytest.raises(SystemExit, match=r"line_avg\.pt does not match"):
        bank.give("match", "--syzygy", "tb", "--part", "first")
    assert not (bank.run / "match_first").exists()


def _summary(window: int, **change: Any) -> Callable[[Bank], None]:
    return lambda b: _edit(b.train_dir(window) / "manifest.json", lambda m: m["summary"].update(change))


def _row(part: str, **change: Any) -> Callable[[Bank], None]:
    return lambda b: _edit(b.run / f"match_{part}/try_1/match.jsonl", lambda m: m.update(change))


def _presented(change: Callable[[dict[str, np.ndarray]], object]) -> Callable[[Bank], None]:
    def plant(b: Bank) -> None:
        with np.load(b.train_dir(5) / "presented.npz") as z:
            x = {k: z[k].copy() for k in z.files}
        change(x)
        np.savez(b.train_dir(5) / "presented.npz", **x)
    return plant


def _same_opening(b: Bank) -> None:
    first, rest = (b.run / f"match_{p}/try_1/games.jsonl" for p in ("first", "rest"))
    moves = json.loads(first.read_text().splitlines()[0])["opening_uci"]
    games = [json.loads(x) for x in rest.read_text().splitlines()]
    for g in games[:2]:
        g["opening_uci"] = moves
    rest.write_text("".join(json.dumps(g) + "\n" for g in games))


FAULTS: dict[str, tuple[Callable[[Bank], object], str]] = {
    "updates": (_summary(2, updates=1), "planned updates"),
    "optimizer": (_summary(5, optimizer_continued=False), "carry the optimizer"),
    "rate not lowered": (_summary(6, realised_lr_param_groups=[0.003]), "ended at the rates"),
    "unsealed": (lambda b: (b.train_dir(5) / "manifest.json").unlink(), "not sealed"),
    "a row shown twice": (_presented(lambda x: x["row"].__setitem__(0, x["row"][1])), "rows once"),
    "rows of another generation": (_presented(lambda x: x["gen"].__setitem__(0, 4)), "rows once"),
    "held-out row": (lambda b: _edit(b.run / "large/run/presentation_ledger.json", lambda x: x["generations"]["3"].update(holdout_presented=1)), "held-out row"),
    "set up for fewer windows": (lambda b: _edit(b.run / "large/arm.json", lambda x: x["windows"].pop()), "other windows"),
    "scorer": (lambda b: _edit(b.run / "scores/checks.json", lambda c: c["large"].update(policy_ce=c["large"]["loop_policy_ce"] + 0.002)), "scorer"),
    "scorer of the value": (lambda b: _edit(b.run / "scores/checks.json", lambda c: c["large"].update(value_nll=c["large"]["loop_value_nll"] + 0.002)), "scorer"),
    "losses of another net": (lambda b: shutil.copy(b.run / "scores/large_w04.npz", b.run / "scores/line.npz"), "other nets"),
    "losses of an earlier window": (lambda b: shutil.copy(b.run / "scores/large_w04.npz", b.run / "scores/large_w06.npz"), "other nets"),
    "did not learn": (lambda b: shutil.copy(b.run / "scores/large_w06.npz", b.run / "scores/large_w02.npz"), "did not learn"),
    "line lowered after the start": (lambda b: _edit(b.run / "due.json", lambda x: x.update(line_of_the_match=10.0)), "does not follow"),
    "line of another cost, after the match": (lambda b: _edit(b.run / "due.json", lambda x: x.update(cost=1.10, line_of_the_match=20.0)), "before the first game"),
    "not due by its reading": (lambda b: _edit(b.run / "due.json", lambda x: x.update(reading=500.0)), "does not follow"),
    "seats": (_row("first", candidate_sha256="x"), "first: match: nets"),
    "searches of the rest": (_row("rest", sims_reference=128), "rest: match: searches"),
    "book of the first part": (_row("rest", openings_sha256="x"), "rest: match: openings"),
    "other search": (_row("rest", search_candidate={**SEARCH, "vloss_weight": 3}), "search_candidate"),
    "an opening twice": (_same_opening, "played again"),
    "two results": (lambda b: shutil.copytree(b.run / "match_first/try_1", b.run / "match_first/try_2"), "not one"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_every_check_makes_the_run_invalid(bank: Bank, name: str) -> None:
    bank.play("first", 8)
    bank.play("rest", 12)
    assert bank.read()["word"] == "SWITCH MAY BE REGISTERED"
    plant, why = FAULTS[name]
    plant(bank)
    d = bank.read()
    assert d["word"] == "INVALID"
    assert any(why in p for p in d["problems"]), d["problems"]
    assert not {"match", "whole"} & set(d)


def test_the_gate_uses_up_no_try_and_a_failed_match_is_played_once_more(bank: Bank) -> None:
    first = ("match", "--syzygy", "tb", "--part", "first")
    bank.cu.bn.play_match = lambda *_: 8
    assert [bank.give(*first), bank.give(*first)] == [8, 8]
    assert bank.cu.tries(bank.run, "first") == []
    bank.cu.bn.play_match = lambda *_: 1
    assert [bank.give(*first), bank.give(*first)] == [1, 1]
    with pytest.raises(SystemExit, match="two tries"):
        bank.give(*first)
    (bank.root / "STOP").write_text("")
    assert bank.give(*first) == 9


def test_a_try_that_another_job_broke_is_laid_aside_whole_and_uses_up_none(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    first, aside = ("match", "--syzygy", "tb", "--part", "first"), ("--inputs", bank.inputs, "--run", bank.run, "--part", "first", "--why")

    def broken(_cmd: list[str], d: Path, _pin: Path, _stage: str) -> int:
        lost = json.dumps({"kind": "game", "score_candidate": 0.0}) + "\n"             # nothing may read what these say
        (d / "games.jsonl").write_text('{"kind":"header"}\n' + 3 * lost + lost[:9])    # and the last line was cut
        return 1
    bank.cu.bn.play_match = broken
    for k in range(1, 5):
        assert bank.give(*first) == 1
        assert _give(bank.cu, "aside", *aside, f"broken {k}") == 0
        assert bank.cu.tries(bank.run, "first") == []
    assert _give(bank.cu, "aside", *aside, "nothing lies there") == 0
    assert (bank.run / "match_first/aside_4/games.jsonl").exists()                  # kept, for whoever wants to see that it was broken
    assert bank.read()["word"] == "MATCH OWED"
    assert bank.give(*first) == 1                                                   # a fault of our own: nobody lays it aside, so it counts
    bank.play("first", 8)
    for _ in range(2):
        assert _give(bank.cu, "aside", *aside, "the last one has a result") == 0
    assert [d.name for d in bank.cu.tries(bank.run, "first")] == ["try_1", "try_2"]  # neither the result nor the earlier fault can be laid aside
    d = bank.read()
    assert (d["word"], d["match"]["first"]["pairs"]) == ("MORE PAIRS OWED", 20)
    assert [(x["why"], x["finished_games"], x["games"]) for x in d["put_aside"]["first"]] == [(f"broken {k}", 3, 40) for k in range(1, 5)]
    assert "first: begun anew 4 times: broken 1 (3 of 40 games were finished); broken 2" in capsys.readouterr().out


def test_a_part_whose_games_are_all_finished_is_not_laid_aside(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    """The runner's log then shows the score, so a stop could depend on it."""
    whole = bank.runner("first", 0)

    def no_result(cmd: list[str], d: Path, pin: Path, stage: str) -> int:
        whole(cmd, d, pin, stage)
        (d / "match.jsonl").unlink()
        return 1
    bank.cu.bn.play_match = no_result
    give = ("aside", "--inputs", bank.inputs, "--run", bank.run, "--part", "first", "--why", "I did not like it")
    for k in (1, 2):
        assert bank.give("match", "--syzygy", "tb", "--part", "first") == 1
        assert _give(bank.cu, *give) == 1
        assert "all 40 games of this part are finished" in capsys.readouterr().out
        assert [d.name for d in bank.cu.tries(bank.run, "first")] == [f"try_{i}" for i in range(1, k + 1)]
    games = bank.run / "match_first/try_2/games.jsonl"
    games.write_text("\n".join(games.read_text().splitlines()[:-1]) + "\n")         # one game less: another job may have broken it
    assert _give(bank.cu, *give) == 0
    assert json.loads((bank.run / "match_first/aside_1/why.json").read_text())["finished_games"] == 39


def test_the_trial_plays_a_proofs_net_and_reads_its_match(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    give = ("trial", "--syzygy", "tb", "--tiny", bank.root)
    right = bank.runner("first", 8)

    def other_search(cmd: list[str], d: Path, pin: Path, stage: str) -> int:
        right(cmd, d, pin, stage)
        _edit(d / "match.jsonl", lambda m: m.update(sims_reference=128))
        return 0
    bank.cu.bn.play_match = lambda *_: 8
    assert bank.give(*give) == 8
    bank.cu.bn.play_match = other_search
    assert bank.give(*give) == 1
    assert "match: searches" in capsys.readouterr().out
    bank.cu.bn.play_match = right
    assert bank.give(*give) == 0
    assert json.loads((bank.run / "trial/trial.json").read_text()) == {"pairs": 20, "wins_draws_losses": [28, 0, 12]}
    bank.cu.bn.play_match = lambda *_: 1
    assert bank.give(*give) == 0                                    # done is done
    assert bank.read()["word"] == "MATCH OWED"                      # it is no part of the test's own match


# ---------------------------------------------------------------- the rows

def test_a_copied_generation_and_missing_rows_are_refused(cu: Any, trained: Path, tmp_path: Path) -> None:
    links = tmp_path / "links"
    shutil.copytree(trained.parent / "links", links)
    for m in links.glob("*/A/loop/gen_*/collect/manifest.json"):
        m.write_text(m.read_text().replace(str(trained.parent), str(tmp_path)))
    stores = [links / "AA-01-x/A/loop" / f"gen_{g:04d}" / "collect" for g in (3, 4, 5)]
    assert cu.shared_games([3, 4, 5], stores) == {"3000": [3, 5]}
    with pytest.raises(SystemExit, match=r"\(4, 5\) hold 12 games in common"):
        cu.shared_games([3, 4, 5], [stores[0], stores[1], stores[1]])
    assert cu.own_folder(links, ["AA", "BB"], 5) == links / "AA-01-x/A/loop/gen_0005"
    assert cu.own_folder(links, ["BB"], 5) is None                  # the copy has no rows
    shutil.copytree(stores[2] / "shards", links / "BB-01-y/A/loop/gen_0005/collect/shards", dirs_exist_ok=True)
    assert cu.own_folder(links, ["BB"], 5) is None                  # nor is it the sealed folder if it has them
    shutil.rmtree(links / "BB-01-y/A/loop/gen_0007/collect/shards/shard_00000.zarr")
    bank = Bank(cu, tmp_path / "bank")
    bank.root.mkdir()
    with pytest.raises(SystemExit, match="the rows of 1 generations are not here"):
        bank.plan(links)
    assert not (bank.inputs / "plan.json").exists()


def _moved(trained: Path, to: Path) -> Path:
    """The tiny line once more, in a place where a test may change it."""
    shutil.copytree(trained.parent / "links", to)
    for m in to.glob("*/A/loop/gen_*/collect/manifest.json"):
        m.write_text(m.read_text().replace(str(trained.parent / "links"), str(to)))
    return to


def _hash(cu: Any, links: Path, folder: Path, *more: object) -> int:
    return _give(cu, "hash", "--pin", ROOT, "--links", links, "--names", "AA,BB", "--first", 3, "--last", LAST + 1, "--hashed", folder, *more)


def test_rows_that_were_read_ahead_are_not_read_again_by_the_setup(cu: Any, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    from chess_anti_engine.simple_rl import common, replay

    links, folder = trained.parent / "links", tmp_path / "hashed"
    assert _hash(cu, links, folder, "--minutes", -1) == 9           # the time is up before the first one
    assert _hash(cu, links, folder) == 0                            # generation 9 is not sealed yet: no fault
    assert sorted(p.name for p in folder.iterdir()) == [f"gen_{g:04d}.json" for g in range(3, 9)]
    said = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (said["read_now"], said["read"], said["newest"], said["sealed_but_not_read"]) == (6, 6, 8, 0)
    bank = Bank(cu, tmp_path)
    shutil.copytree(trained / "inputs", bank.inputs)
    with monkeypatch.context() as patch:
        patch.setattr(replay, "verified_shard_refs", lambda *_: pytest.fail("a generation was read again"))
        patch.setattr(common, "_tree_files", lambda *_, **__: pytest.fail("a generation was read again"))
        assert _hash(cu, links, folder) == 0
        assert bank.give("setup", "--hashed", folder) == 0

    def sealed(root: Path) -> list[Any]:
        refs = [json.loads((root / f"run/large/run/gen_{k:04d}/collect/manifest.json").read_text()) for k in range(1, 7)]
        arm = json.loads((root / "run/large/arm.json").read_text())
        return [{k: r[k] for k in ("inputs", "outputs", "counts", "collect_reference", "off_policy_replay")} for r in refs] + [arm["windows"], arm["parameters"], arm["arch"]]
    assert sealed(tmp_path) == sealed(trained)                      # the same references as when setup read every row twice


def test_rows_that_were_changed_since_are_read_again_and_refused(cu: Any, trained: Path, tmp_path: Path) -> None:
    import os

    links, folder = _moved(trained, tmp_path / "links"), tmp_path / "hashed"
    assert _hash(cu, links, folder) == 0
    bank = Bank(cu, tmp_path / "bank")
    bank.root.mkdir()
    assert bank.plan(links) == 0
    row = max((links / "BB-01-y/A/loop/gen_0007/collect/shards/shard_00000.zarr").rglob("*"), key=lambda p: p.stat().st_size if p.is_file() else 0)
    whole, times = row.read_bytes(), (row.stat().st_atime_ns, row.stat().st_mtime_ns)
    row.write_bytes(bytes([whole[0] ^ 1]) + whole[1:])
    with pytest.raises(SystemExit, match="no longer matches the sha256 its manifest sealed"):
        bank.give("setup", "--hashed", folder)
    os.utime(row, ns=times)                                         # damage that leaves no trace in size, time and place
    assert bank.give("setup", "--hashed", folder) == 0
    assert bank.due() == 0
    assert bank.give("train") == 0                                  # up to the look, window 4
    with pytest.raises(SystemExit, match="no longer matches the sha256 its manifest sealed"):
        bank.give("train")                                          # it is found right before generation 7, window 5, trains
    assert [k for k in range(1, 7) if (bank.train_dir(k) / "manifest.json").exists()] == [1, 2, 3, 4]
    row.write_bytes(whole)                                          # the rows are brought back, and the training goes on
    os.utime(row, ns=times)
    assert bank.give("train") == 0
    folder = tmp_path / "again"
    row.write_bytes(whole[1:])
    with pytest.raises(ValueError, match="no longer matches"):      # damaged before it was ever read ahead
        _hash(cu, links, folder)
    assert not (folder / "gen_0007.json").exists()


def test_reading_ahead_keeps_to_its_rate(cu: Any, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock, start = [0.0], cu.time.monotonic
    monkeypatch.setattr(cu.time, "monotonic", lambda: clock[0])     # reading itself takes no time here, so every second is a wait
    monkeypatch.setattr(cu.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    assert _hash(cu, trained.parent / "links", tmp_path / "hashed", "--rate", 0.5, "--minutes", 1e9) == 0
    monkeypatch.setattr(cu.time, "monotonic", start)
    size = sum(p.stat().st_size for g in range(3, 9) for p in (trained.parent / "links" / ("AA-01-x" if g < 6 else "BB-01-y") / "A/loop" / f"gen_{g:04d}" / "collect/shards").rglob("*") if p.is_file())
    assert clock[0] == pytest.approx(size / 0.5e6)


def test_the_setup_still_refuses_a_shared_game_that_the_plan_does_not_name(cu: Any, trained: Path, tmp_path: Path) -> None:
    for name, shared, why in (("unnamed", {}, "held by more than one source"), ("half", {"3000": [3]}, "held by more than one source"),
                              ("wrong", {"3000": [3, 5], "77": [3, 4]}, "does not hold the games")):
        bank = Bank(cu, tmp_path / name)
        shutil.copytree(trained / "inputs", bank.inputs)
        (bank.inputs / "shared_games.json").write_text(json.dumps(shared))
        with pytest.raises(SystemExit, match=r"do not match plan\.json"):
            bank.give("setup")
        _edit(bank.inputs / "plan.json", lambda p, b=bank: p["files"].update({"shared_games.json": cu.sha(b.inputs / "shared_games.json")}))
        with pytest.raises(SystemExit, match=why):
            bank.give("setup")
        assert not (bank.run / "large/arm.json").exists()


def test_the_book_gives_only_new_and_different_openings(cu: Any, tmp_path: Path) -> None:
    plan, book = _proof_plan(cu), _book(tmp_path / "book.jsonl", 70)
    lines = book.read_text().splitlines()
    for case, change in (("too few", lines[:69]), ("one twice", [*lines[:69], lines[20]])):
        book.write_text("\n".join(change) + "\n")
        (tmp_path / case).mkdir()
        with pytest.raises(SystemExit, match="59 different openings after the first 10 lines"):
            cu.write_openings(book, 10, plan, tmp_path / case)
    book.write_text("\n".join([*lines[:69], json.dumps({"line": json.loads(lines[69])["line"].rsplit(" ", 1)[0]})]) + "\n")
    with pytest.raises(SystemExit, match="not a line of 16 plies"):
        cu.write_openings(book, 10, plan, tmp_path / "too few")


# ---------------------------------------------------------------- the registered plan and the amendment

def test_the_registered_plan_is_the_records(cu: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text, plan = RECORD.read_text(), cu.REGISTERED
    for name, digest in cu.TOOLS.items():
        assert hashlib.sha256(FILES[name].read_bytes()).hexdigest() == digest
    monkeypatch.delitem(sys.modules, "costcell")
    (tmp_path / "costcell.py").write_text("other bytes")
    monkeypatch.setitem(vars(cu), "__file__", str(tmp_path / "cu_tool.py"))
    with pytest.raises(SystemExit, match="not the one on main"):
        cu._load("costcell")
    assert "| Seeds | weights and order of the rows 2026122401, match 2026122402 |" in text
    assert (plan["seed"], plan["match"]["seed"]) == (2026122401, 2026122402)
    assert "1e-3 with 500 updates of warm-up, and 2.5e-4 for the last 100 generations" in text
    assert (plan["lr"], plan["lr_last"], plan["last_windows"], plan["windows"], plan["held_out"]) == (1e-3, 2.5e-4, 100, 400, 8)
    assert plan["train_flags"][:2] == ["--presentations", "1"]
    whole = {**plan, "generations": list(range(576, 976))}
    assert [cu.bn.rate(whole, k) for k in (1, 300, 301, 400)] == [1e-3, 1e-3, 2.5e-4, 2.5e-4]
    assert plan["net"] == {"embed_dim": 384, "num_heads": 12, "num_layers": 8}
    assert plan["score_windows"][-1] == plan["windows"]
    assert (plan["match"]["first"], plan["match"]["pairs"], plan["match"]["sims"]) == (400, 1600, 256)
    more = {"last": 975, "generations": [576], "deciding_generations": [975], "files": {}, "book": {}, "sources_sha256": "x"}      # what `plan` adds
    assert cu.bn.core(json.loads(json.dumps({**plan, **more}))) == plan
    parts = [cu.of_part({**plan, "files": {"first/openings.pgn": "a", "rest/openings.pgn": "b"}}, p) for p in cu.PARTS]
    assert [(p["match"]["pairs"], p["files"]["openings.pgn"]) for p in parts] == [(400, "a"), (1200, "b")]
    assert cu.bn.ARMS == ("large",)


def test_the_match_has_the_panels_settings(cu: Any) -> None:
    plan = {**cu.REGISTERED, "files": {"first/openings.pgn": "a", "rest/openings.pgn": "b"}}
    for part in cu.PARTS:
        cmd = cu.match_command(plan, Path("i"), Path("p"), Path("d"), Path("net"), "cuda", "tb", part)
        assert cu.bn.panel_differences(cmd, PANEL) == []
        assert cmd[cmd.index("--openings") + 1] == f"i/{part}/openings.pgn"
        assert (cmd[cmd.index("--candidate") + 1], cmd[cmd.index("--reference") + 1]) == ("net", "i/line_avg.pt")


AMENDMENT = "## Amendment of 2026-12-24"


def _amendment() -> str:
    return RECORD.read_text().split(AMENDMENT)[1].split("\n## ")[0]


def _table(first_header: str) -> list[list[str]]:
    rows = _amendment().split(f"| {first_header} |")[1].split("\n\n")[0].splitlines()[2:]
    return [[c.strip(" *") for c in r.strip("|").split("|")] for r in rows]


def test_the_amendments_line_of_the_match(cu: Any, amend: Any) -> None:
    text = _amendment()
    assert (cu.MIDDLE, cu.UPPER_BOUND, cu.cc.LAW) == (amend.MIDDLE, 1.16, amend.study().LAW)
    assert math.isclose(amend.SPAN, cu.cc.SPAN)
    for cost, low, middle, high, line in _table("Cost of 384 × 8"):
        c = float(cost.split(",")[0])
        assert [low, middle, high] == [f"{amend.twice_the_need(c, r):.0f}" for r in (40, 55, 70)]
        assert line == f"+{cu.line_of_the_match(c):.0f}"
        assert cu.cc.switch_line(c) <= cu.cc.MOST
    assert len(_table("Cost of 384 × 8")) == 5
    s = amend.study()
    for line, *cells in _table("True lead in direct matches"):
        assert cells == [f"{s.passes(t, float(line.removeprefix('line at +'))):.0%}" for t in (0, 10, 25, 40, 55, 70)]
    assert f"passes in {s.passes(26, 20):.0%} of cases instead of {s.passes(26, 40):.0%}" in text
    assert f"passes in {amend.worth(20, 13.0, 81)[0]:.0%} of cases instead of {amend.worth(40, 13.0, 81)[0]:.0%}" in text
    assert "from 1.204 to 1.206, it is +35" in text
    assert [cu.line_of_the_match(c) for c in (1.2035, 1.204, 1.206)] == [30.0, 35.0, 35.0]
    assert cu.cc.switch_line(1.206) <= cu.cc.MOST < cu.cc.switch_line(1.207)


def test_the_amendments_worth_of_the_line(amend: Any) -> None:
    for gain, *cells in _table("Gain expected of the net"):
        g = float(gain.split(",")[0])
        assert cells == [" / ".join(f"{amend.worth(x, g, slope)[1]:+.1f}".replace("-", "\N{MINUS SIGN}") for x in (20, 40)) for slope in (40, 81, 103, 160)]


def test_the_amendments_loss_limit(cu: Any, amend: Any) -> None:
    text, columns = _amendment(), (amend.HOME, amend.HOME + amend.HOME_ERROR, amend.HOME_EQUAL)
    assert cu.cc.TEST["behind"] == amend.LIMIT
    assert f"lies more than {amend.LIMIT} nats behind the line's plays no match" in text
    assert f"{amend.HOME} ± {amend.HOME_ERROR} nats further behind the line's net on the line's own rows" in text
    assert f"with it, and an advantage of {columns[0]} | of {columns[1]:.3f}, one error more | of {columns[2]:.3f} |" in text
    rows = _table("Direct Elo for a nat")
    assert len(rows) == len(amend.ELO_A_NAT) == 3
    for (name, without, *cells), rate in zip(rows, amend.ELO_A_NAT.values(), strict=True):
        assert without == f"{amend.worth(20, 13.0, 81)[0]:.0%}"
        assert cells == [f"{amend.under_the_limit(home, rate)[0]:.0%}" for home in columns]
        if "doubled" not in name:                                   # "BN: 38 for 0.0365"
            elo, nats = (float(x.split(",")[0]) for x in name.split(": ")[1].split(" for "))
            assert elo / nats == pytest.approx(rate)
    assert f"{amend.first_part_costs(81):.1f} Elo two weeks later" in text
    assert f"the whole {amend.worth(20, 13.0, 81)[1]:+.1f} that the test is worth" in text
    assert amend.under_the_limit(-1.0, math.inf) == amend.worth(20, 13.0, 81)      # a limit that never acts takes nothing away
    middle = [amend.reads(20, amend.HOME, rate) for rate in amend.ELO_A_NAT.values()]
    assert f"a net that leads by +20 reads {min(middle):.3f} to {max(middle):.3f} behind" in text
    assert "| " + " | ".join(f"{amend.near_enough(x):.0%}" for x in (0.06, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16)) + " |" in text
    assert amend.least_chance(20.0) < amend.near_enough(cu.REGISTERED["look"]["hopeless_above"]) < amend.least_chance(81.0)


def test_the_amendments_look(cu: Any, amend: Any) -> None:
    text, at = _amendment(), cu.REGISTERED["look"]
    assert f"after generation {at['window']} of the 400" in text
    assert f"more than **{at['hopeless_above']}** nats" in text
    assert f"over the last {at['mean_of']} generations" in text
    low, high = amend.expected_at_the_look()
    assert f"between {low:.2f} and {high:.2f}" in text
    assert "| " + " | ".join(f"{amend.catches_up(x):.0%}" for x in (0.06, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16)) + " |" in text
    assert cu.cc.TEST["behind"] == amend.LIMIT
    least = [amend.least_chance(x) for x in (20.0, 81.0)]
    assert f"a chance of {least[0]:.0%} (a line that hardly grows) to {least[1]:.0%}" in text
    assert least[0] < amend.catches_up(at["hopeless_above"]) < least[1]
    ratios = [r for net in amend.laws().values() for r in net["ratio"]]
    assert (min(ratios), max(ratios)) == pytest.approx(amend.RATIO, abs=0.012)
    assert f"{sum(amend.CUTS):.3f}" == "0.066"


def test_the_amendments_rows_showings_and_the_flat_net(cu: Any, amend: Any) -> None:
    text = _amendment()
    games, gone = amend.left_out()
    assert f"{amend.SHARED} times in generations {amend.SEEN[0]} to {amend.SEEN[1]}, with {amend.GAMES:,} different games" in text
    assert f"leave out {amend.left_out(239)[1]:.0f} of these 239 generations [M]" in text     # the rate gives back what was counted
    assert f"in 400 about {games:.0f} games come back, and about {gone:.0f} generations would go" in text
    assert f"more than {cu.SHARED} games in common" in text
    assert f"{amend.one_showing(1.10):.2f} to {amend.one_showing(1.16):.2f}" in text
    s = amend.study()
    for net, lead, untested, passes, *worth in _table("Net"):
        costs = amend.COSTS if net == "384 × 8" else (0.97, 1.01)
        d = float(lead)
        assert (untested, passes) == (f"{amend.untested(d / 2, 81, costs):+.1f}", f"{s.passes(d, 20.0):.0%}")
        assert worth == [f"{amend.worth(20, d / 2, x, costs, 3.5)[1]:+.1f}".replace("-", "\N{MINUS SIGN}") for x in (59, 81, 103, 160)]


def test_the_note_on_other_jobs_and_the_registered_cost(cu: Any) -> None:
    note, costs = (RECORD.read_text().split(f"\n## {x}")[1].split("\n## ")[0] for x in ("Note of 2026-12-25, before the reading at 975", "The costs, read"))
    assert "five breaks in the middle of generations left every net the same" in note       # test_a_training_that_breaks_off_again_and_again_ends_with_the_same_net
    assert "after two tries without a result" in note                                       # test_the_gate_uses_up_no_try_and_a_failed_match_is_played_once_more
    assert f"the cost is {cu.UPPER_BOUND} and the line of the match **+{cu.line_of_the_match(cu.UPPER_BOUND):.0f}**" in costs
    assert "about 69 GiB" in note
    assert round(400 * 176 / 1024) == 69                                                    # MiB a generation


def test_the_forecast_rests_on_bns_own_windows(amend: Any) -> None:
    rows = json.loads((FOLDER / "bn_behind.json").read_text())["windows"]
    plan = _load("bn_plan", FILES["bn_tool"]).REGISTERED if "gr_tool" in sys.modules else None
    gens = [g for a, b in ((421, 495),) for g in range(a, b + 1) if g not in (426, 430, 446, 471)]
    assert [r[:2] for r in rows] == [[k, g] for k, g in enumerate(gens, 1)]
    assert plan is None or plan["leave_out"] == [426, 430, 446, 471]
    late = np.array(rows, dtype=float)[-8:]
    behind = [float((late[:, 2] * late[:, c]).sum() / late[:, 2].sum()) for c in (3, 4)]
    assert behind == pytest.approx([1.3932 - 1.2501, 1.3567 - 1.2501], abs=0.025)       # BN's verdict, by the last nets on the same generations
    assert amend.laws()["small"]["at 200"][0] > amend.laws()["large"]["at 200"][0]
