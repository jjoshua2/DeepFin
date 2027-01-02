"""Run IP's own tool (docs/experiments/2027-01-01-rl-input-planes-join.md): 144 planes that join a net at zero weight. The planes are worked out a second time here, by another way;
a made-up line of random games, trained by the loop's own phase, goes the tool's whole way from the copy to the word; and then one fault is planted for each check."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import shutil
import sys
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from tests import test_fast_value_tool as fast
from tests.test_catch_up_record import _load
from tests.test_catch_up_tool import _edit

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT, SOURCE = DOCS.parents[1], DOCS / "source/2027-01-01-rl-input-planes-join"
FILES = {**fast.FILES, "fact_planes": SOURCE / "fact_planes.py.txt", "ip_tool": SOURCE / "ip_tool.py.txt"}
START, WINDOWS, UNSEEN, WARM = 2, 2, (5, 6), 10


def _tool(patch: pytest.MonkeyPatch, kit: Path) -> Any:
    kit.mkdir(exist_ok=True)
    for name, path in FILES.items():        # as they lie beside each other in the bank
        shutil.copyfile(path, kit / f"{name}.py")
        patch.delitem(sys.modules, name, raising=False)
    ip = _load("ip_tool", kit / "ip_tool.py")
    ip.gr.BOOT = 500
    return ip


def _forget() -> None:
    for name in FILES:
        sys.modules.pop(name, None)


@pytest.fixture
def ip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Any]:
    yield _tool(monkeypatch, tmp_path / "kit")
    _forget()


# ---------------------------------------------------------------- the planes, worked out again from python-chess's own attacks

COST = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 1000}
EIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
HOPS = ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2))


def _ray(square: int, step: tuple[int, int]) -> Iterator[int]:
    r, c = square // 8 + step[0], square % 8 + step[1]
    while 0 <= r < 8 and 0 <= c < 8:
        yield 8 * r + c
        r, c = r + step[0], c + step[1]


def _trade(b: chess.Board, square: int, side: bool, *, forced: bool) -> int:
    """What ``side`` wins by taking on ``square`` with its cheapest man, if the other may take back or stop, and so on. The first capture has to be made."""
    takers = [(COST[b.piece_type_at(q) or 0], q) for q in b.attackers(side, square)]
    if not takers:
        return 0
    _, q = min(takers)
    man, old = b.remove_piece_at(q), b.piece_at(square)
    assert man is not None
    assert old is not None
    b.set_piece_at(square, man)
    won = COST[old.piece_type] - _trade(b, square, not side, forced=False)
    b.set_piece_at(square, old)
    b.set_piece_at(q, man)
    return won if forced else max(0, won)


def _again(board: chess.Board) -> np.ndarray:
    """The 144 planes of one position, from the board alone. Nothing of the tool or of the repository's encoder is used."""
    b = (board if board.turn else board.mirror()).copy(stack=False)             # the side to move is White and goes up
    out, at = np.zeros((144, 64)), [b.piece_at(s) for s in range(64)]
    kind = [0 if m is None else m.piece_type + (0 if m.color else 6) for m in at]
    king = b.king(chess.WHITE)
    assert king is not None
    for s in range(64):
        for d, step in enumerate(EIGHT):
            met = next((kind[q] for q in _ray(s, step) if kind[q]), 0)
            if met:
                out[12 * d + met - 1, s] = 1
        for d, (dr, dc) in enumerate(HOPS):
            r, c = s // 8 + dr, s % 8 + dc
            if 0 <= r < 8 and 0 <= c < 8 and kind[8 * r + c] in (2, 8):
                out[96 + 2 * d + (kind[8 * r + c] == 8), s] = 1

    def safe(s: int) -> bool:
        """They could give check from here: not taken by us, and no man of their own in the way."""
        return not b.is_attacked_by(chess.WHITE, s) and not 7 <= kind[s] <= 12
    for s in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[king]):
        out[112, s] = safe(s)
    for d, step in enumerate(EIGHT):
        for s in _ray(king, step):
            if safe(s):
                out[113 if d > 3 else 114, s] = out[115, s] = 1
            if kind[s]:
                break
    for s, m in enumerate(at):
        if m is None:
            continue
        ours, t = m.color, m.piece_type
        if t in (chess.BISHOP, chess.ROOK, chess.QUEEN):                        # what it would see behind the first man
            for d, step in enumerate(EIGHT):
                if t == chess.QUEEN or (t == chess.BISHOP) == (d > 3):
                    seen = 0
                    for q in _ray(s, step):
                        out[116 + t - 3 + (0 if ours else 3), q] += seen == 1
                        seen += kind[q] > 0
                        if seen == 2:
                            break
        if b.is_attacked_by(not ours, s):
            won = np.clip(_trade(b, s, not ours, forced=True), -8, 8) / 8
            out[122 if ours else 123, s] = -won if ours else won
        if t == chess.PAWN:
            up, first = (1, 124) if ours else (-1, 128)
            ahead = list(_ray(s, (up, 0)))
            if not any(kind[q] == (7 if ours else 1) for side in (-1, 0, 1) for q in [s + side, *_ray(s + side, (up, 0))] if 0 <= s % 8 + side < 8 and q // 8 != s // 8):
                out[first, s] = (s // 8 if ours else 7 - s // 8) / 7
                if ahead:
                    out[first + 1, s] = kind[ahead[0]] == 0 and not b.is_attacked_by(not ours, ahead[0])
                    out[first + 2, s] = kind[ahead[0]] > 0
                    out[first + 3, s] = any(b.is_attacked_by(not ours, q) for q in ahead)
    out[116:122] = out[116:122] > 0
    for t, size in zip(range(1, 6), (8, 2, 2, 2, 1), strict=True):
        ours, theirs = (len(b.pieces(t, c)) for c in chess.COLORS)
        out[131 + t], out[136 + t] = (ours - theirs) / size, ours / size
    a, z = (list(b.pieces(chess.BISHOP, c)) for c in chess.COLORS)
    out[142] = len(a) == len(z) == 1 and bool(chess.BB_LIGHT_SQUARES >> a[0] & 1) != bool(chess.BB_LIGHT_SQUARES >> z[0] & 1)
    for s in b.attackers(chess.BLACK, king):
        out[143, s] = 1
    return out.reshape(144, 8, 8)


def _boards(count: int) -> list[chess.Board]:
    """Positions of random games, late ones too, with both sides to move."""
    draw, out = random.Random(7), []
    while len(out) < count:
        board = chess.Board()
        for ply in range(draw.randint(10, 160)):
            moves = sorted(board.legal_moves, key=str)
            if not moves:
                break
            taking = [m for m in moves if board.is_capture(m)]
            board.push(draw.choice(taking if taking and ply > 30 and draw.random() < 0.5 else moves))
        out.append(board)
    return out


def _encoded(boards: list[chess.Board]) -> np.ndarray:
    from chess_anti_engine.simple_rl.sibling import encode

    arch = fast._arch()
    return np.stack([encode(b, {k: arch[k] for k in ("input_history_encoding", "input_extra_features")}) for b in boards])


def _pair_of_bishops() -> list[chess.Board]:
    """What random games hardly give: bishops of different and of the same colour, a far passed pawn that is stopped or free, a check by each kind of man."""
    return [chess.Board(f) for f in ("4k3/8/2b5/8/8/5B2/8/4K3 w - - 0 1", "4k3/8/2b5/8/8/2B5/8/4K3 b - - 0 1", "4k3/P7/8/8/8/8/p7/1N2K3 w - - 0 1", "4k3/8/8/8/7q/8/8/4K3 w - - 0 1",
                                     "4k3/8/8/8/8/3n4/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/3p4/4K3 w - - 0 1", "4k3/4R3/8/8/8/8/8/4K3 b - - 0 1", "4k3/8/8/1B6/8/8/8/4K3 b - - 0 1")]


def test_the_planes_are_those_of_an_independent_calculation(ip: Any) -> None:
    boards = [*_boards(60), *_pair_of_bishops()]
    want, got = np.stack([_again(b) for b in boards]), ip.facts.planes(_encoded(boards))
    assert got.shape == (len(boards), 144, 8, 8)
    wrong = np.abs(got.astype(np.float64) - want) > 2e-3
    assert not wrong.any(), [(int(i), int(p)) for i, p in np.argwhere(wrong.any((2, 3)))[:10]]
    assert got.any((0, 2, 3)).sum() >= 140                                      # nearly every plane says something here: an empty comparison would prove nothing
    assert got[:, 143].any()
    assert got[:, 142].any()


def test_mirrored_planes_are_those_of_the_mirrored_board(ip: Any) -> None:
    boards = _boards(20)
    turned = [b.transform(chess.flip_horizontal) for b in boards]
    for b in turned:
        b.castling_rights = 0
    want = np.stack([_again(b) for b in turned])
    got = ip.facts.mirrored(ip.facts.planes(_encoded(boards))).astype(np.float64)
    assert np.abs(got - want).max() <= 2e-3
    assert not np.array_equal(got, ip.facts.planes(_encoded(boards))[:, :, :, ::-1])      # the files alone are not enough: the lines change places as well


def test_packed_planes_come_back_bit_for_bit(ip: Any) -> None:
    planes = ip.facts.planes(_encoded(_boards(12)))
    packed = ip.facts.Packed.of(planes)
    rows = np.array([5, 0, 5, 11])
    assert packed.take(rows).tobytes() == planes[rows].tobytes()
    assert packed.only(rows).take(np.arange(4)).tobytes() == planes[rows].tobytes()
    assert packed.nbytes == 12 * 1566
    for plane, value, says in ((3, 0.5, "another number than 0 and 1"), (135, 0.25, "from square to square")):
        bad = planes.copy()
        bad[2, plane, 4, 4] = value
        with pytest.raises(ValueError, match=says):
            ip.facts.Packed.of(bad)


# ---------------------------------------------------------------- the whole way over a made-up line

def _short_mate(collect: Path, g: int) -> int:
    """One game more, mated before any move of 100 searches: a result and no row. Its number is one that the choice takes, as it took two such games of the real line. -> that number."""
    from chess_anti_engine.simple_rl.common import sha256_tree

    path, starts = collect / "games.jsonl", collect / "starts.txt"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    at = len(lines)

    def place(number: int, i: int) -> bytes:
        return hashlib.sha256(f"unseen:{number}:{i}".encode()).digest()
    first = min(place(x["game_id"], i) for i, x in enumerate(lines))
    number = next(n for n in range(1000 * g + 100, 1000 * g + 900) if place(n, at) < first)
    path.write_text(path.read_text() + json.dumps({**lines[0], "game_id": number, "uci": ["f2f3", "e7e5", "g2g4", "d8h4"], "start_ply": 0, "total_plies": 4, "result": "0-1", "rows": 0, "dole_index": at}) + "\n")
    starts.write_text(starts.read_text() + f"{chess.STARTING_FEN} | \n")
    _edit(collect / "manifest.json", lambda m: m["outputs"]["games"].update(sha256=sha256_tree(path)))
    return number


def _line(root: Path) -> Path:
    """Generations 1 to 6 played and 1 to 4 learned by the loop's own phase, in link 2. Link 1 still has the small files of generation 2, as a thinned link does."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint

    loop, net = root / "links/AA-02-y/A/loop", save_tiny_checkpoint(root / "new.pt", seed=1)
    for g in range(1, max(UNSEEN) + 1):
        fast._generation(loop / f"gen_{g:04d}", g)
    settings = TrainSettings(device="cpu", use_amp=False, batch_size=16, holdout_frac=fast.HOLDOUT, presentations=2, seed=5, lr=0.001, warmup_steps=WARM, w_wdl=0.25, grad_clip="zclip",
                             mirror_rule="no_castling_rights", value_game_weighting="sqrt", value_head_lr_mult=0.5, weight_average="ema", weight_average_decay=0.9, trunk_grad_probe=True,
                             probe_rows=16, optimizer_state="continue", reapply_optimizer_hparams=True, snapshot_updates=(1,))
    for g in range(1, START + WINDOWS + 1):
        before = loop / f"gen_{g - 1:04d}/train/model.pt"
        train_generation(run_dir=loop, generation=g, init_checkpoint=before if g > 1 else net, prev_trainer_checkpoint=before if g > 1 else None, settings=settings)
    for g in UNSEEN:
        _short_mate(loop / f"gen_{g:04d}/collect", g)
        (loop / f"gen_{g:04d}/train").mkdir()
        shutil.copyfile(loop / f"gen_{START + 1:04d}/train/manifest.json", loop / f"gen_{g:04d}/train/manifest.json")
    shutil.copytree(loop / f"gen_{START:04d}", root / f"links/AA-01-x/A/loop/gen_{START:04d}", ignore=shutil.ignore_patterns("*.zarr", "*.pt"))
    return root / "links"


class Bank:
    def __init__(self, ip: Any, root: Path) -> None:
        self.ip, self.root, self.inputs, self.run, self.scratch = ip, root, root / "inputs", root / "run", root / "scratch"

    def give(self, command: str, *more: object) -> int:
        on = {"pin": ROOT, "inputs": self.inputs, "run": self.run, "scratch": self.scratch, "device": "cpu"}
        needs = {"copy": "pin inputs", "planes": "pin inputs scratch", "seal": "pin inputs", "read": "inputs run"}.get(command, "pin inputs run scratch device")
        old, sys.argv, path = sys.argv, ["ip_tool.py", command, *(str(x) for k in needs.split() for x in (f"--{k}", on[k])), *map(str, more)], list(sys.path)
        try:
            return self.ip.main()
        finally:
            sys.argv, sys.path[:] = old, path

    def read(self) -> dict[str, Any]:
        assert self.give("read", "--out", self.run / "decision.json") == 0
        return json.loads((self.run / "decision.json").read_text())

    def record(self, k: int, name: str) -> Path:
        return self.run / f"W/gen_{START + k:04d}/{name}.json"


def _core(ip: Any, links: Path) -> dict[str, Any]:
    settings = json.loads((links / f"AA-02-y/A/loop/gen_{START + 1:04d}/train/manifest.json").read_text())["config"]["settings"]
    return {**ip.REGISTERED, "start": START, "windows": WINDOWS, "settings_sha256": ip.digest(settings), "unseen": {"generations": list(UNSEEN), "games": 5}}      # four played ones and the short mate


def _prepared(ip: Any, root: Path) -> Bank:
    links, bank = _line(root), Bank(ip, root / "bank")
    bank.run.mkdir(parents=True)
    (root / "core.json").write_text(json.dumps(_core(ip, links)))
    own = ("--plan-core", root / "core.json")
    assert bank.give("copy", "--links", links, "--names", "AA", *own) == 0
    assert bank.give("planes", *own) == 0
    assert bank.give("seal", *own) == 0
    return bank


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tool's whole way, as the driver goes: whatever the reading asks for."""
    root = tmp_path_factory.mktemp("input_planes")
    with pytest.MonkeyPatch.context() as patch:
        bank, steps = _prepared(_tool(patch, root / "kit"), root), []
        while (now := bank.read())["word"] is None:
            steps.append(now["next"])
            assert bank.give(now["next"]) == 0
        assert steps == ["prove", "train", "score"]
        _forget()
    return root


@pytest.fixture
def bank(ip: Any, trained: Path, tmp_path: Path) -> Bank:
    shutil.copytree(trained / "bank", tmp_path / "bank", symlinks=True)
    return Bank(ip, tmp_path / "bank")


def test_from_the_copy_to_the_word(bank: Bank) -> None:
    got = bank.read()
    assert got["problems"] == []
    assert got["word"] in bank.ip.WORDS
    assert got["registered_plan"] is False
    assert (got["windows"], got["next"]) == (WINDOWS, None)
    with np.load(bank.run / "losses.npz") as z:
        x = {k: z[k] for k in z.files}
    assert got["gain"]["mean"] == pytest.approx(float((x["C_policy"] - x["W_policy"]).mean()))
    assert got["gain"]["rows"] == x["game"].size > 30
    assert not np.array_equal(x["W_policy"], x["W_other_policy"])
    quiet, loud = (got["reported_only"][k]["rows"] for k in ("2 the gain where nobody wins a man by taking", "2 the gain where somebody does"))
    assert quiet + loud == x["game"].size
    assert quiet > 0
    assert loud > 0


def test_the_window_without_planes_is_the_lines_own_next_net(bank: Bank) -> None:
    prove = json.loads((bank.run / "prove.json").read_text())
    assert prove["different"] == []
    assert prove["values"] > 50


def test_before_the_first_step_both_nets_are_one(bank: Bank) -> None:
    """The very first update, in the trainer itself, has the same losses to the last bit. After it the nets part."""
    prove, first = json.loads((bank.run / "prove.json").read_text()), json.loads(bank.record(1, "window").read_text())
    assert first["first_update"] == prove["first_update"]
    assert first["losses"] != prove["losses"]
    assert json.loads((bank.run / "same.json").read_text()) == {"connected": True, "full": True, "half": True, "rows": 16,
                                                                "first_layer": {"full": ["torch.float32"], "half": ["torch.bfloat16"]}}


def test_a_half_pass_in_full_numbers_does_not_count(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    """As it was at first: a context that does nothing on a processor, and two equal answers in full numbers that were taken for half ones."""
    import torch

    monkeypatch.setattr(torch, "autocast", lambda *_, **__: contextlib.nullcontext())
    got = bank.ip.same_answers(bank.inputs, "cpu")
    assert (got["full"], got["half"]) == (True, False)
    assert got["first_layer"]["half"] == ["torch.float32"]


def test_the_old_product_gets_its_numbers_laid_out_as_in_the_lines_net(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from tests.simple_rl_helpers import tiny_model

    given: list[tuple[Any, ...]] = []
    linear = torch.nn.functional.linear
    monkeypatch.setattr(torch.nn.functional, "linear", lambda x, w, *b: (given.append((w.shape[1], x.shape, x.stride())), linear(x, w, *b))[1])
    for net, planes in ((tiny_model(), 175), (bank.ip.widened(tiny_model()), 319)):
        with torch.no_grad():
            net(torch.rand(2, planes, 8, 8))
    line, wide = (x for x in given if x[0] == 175)
    assert line == wide
    assert wide[2][-2:] == (175, 1)


def test_the_new_columns_warm_up_by_themselves_through_both_windows(bank: Bank) -> None:
    one, two = (json.loads(bank.record(k, "done").read_text())["joined"] for k in (1, 2))
    n = one["updates_scaled"]
    assert 2 < n < WARM < n + two["updates_scaled"]
    assert one["shares"] == [pytest.approx(1 / WARM), pytest.approx(n / WARM)]
    assert two["shares"] == [pytest.approx((n + 1) / WARM), 1.0]
    assert two["updates_in_all"] == n + two["updates_scaled"]
    assert 0 < one["weight"] < two["weight"]


def test_the_start_is_the_lines_net_and_nothing_else(bank: Bank) -> None:
    import torch

    old, new = (torch.load(bank.inputs / x / "model.pt", map_location="cpu", weights_only=False) for x in ("start", "wide"))
    column = new["model"].pop(bank.ip.COLUMN)
    assert not column.any()
    assert all(torch.equal(v, new["model"][k]) for k, v in old["model"].items())
    assert len(new["model"]) == len(old["model"])

    def by_name(x: dict[str, Any]) -> dict[str, Any]:
        places = [i for g in x["opt"]["param_groups"] for i in g["params"]]
        assert places == list(range(len(x["opt_param_names"])))
        return {x["opt_param_names"][i]: x["opt"]["state"].get(i) for i in places}
    a, b = by_name(old), by_name(new)
    assert b.pop(bank.ip.COLUMN) is None                                        # so its own count begins at 0
    assert a.keys() == b.keys()
    for k, state in a.items():                                                  # a tensor that no loss of this line reaches has no state in either
        assert (state is None) == (b[k] is None), k
        assert all(torch.equal(torch.as_tensor(v), torch.as_tensor(b[k][f])) for f, v in (state or {}).items()), k
    assert sum(state is not None for state in a.values()) > 20


def test_warm_up_is_the_same_as_a_smaller_rate(ip: Any) -> None:
    import torch

    def steps(way: str) -> Any:
        torch.manual_seed(3)
        p = torch.nn.Parameter(torch.randn(6, 5, dtype=torch.float64))
        opt = torch.optim.NAdam([p], lr=0.01, betas=(0.9, 0.98), weight_decay=0.1, decoupled_weight_decay=True)
        warm = ip.WarmUp(opt, p, 8) if way == "hook" else None
        for t in range(1, 13):
            if warm is None:
                opt.param_groups[0]["lr"] = 0.01 * min(1.0, t / 8)
            p.grad = torch.sin(p.detach() * t) + 0.1
            opt.step()
        return p.detach()
    assert torch.allclose(steps("hook"), steps("rate"), rtol=0, atol=1e-12)


def _seen(bank: Bank, monkeypatch: pytest.MonkeyPatch, arm: str) -> list[np.ndarray]:
    """Everything that the net is asked while it learns one window with the planes of ``arm``."""
    import torch

    seen: list[np.ndarray] = []
    widened = bank.ip.widened

    def spied(net: Any) -> Any:
        net = widened(net)
        net.register_forward_pre_hook(lambda m, x: seen.append(x[0].detach().numpy().copy()) if m.training and torch.is_grad_enabled() else None)
        return net
    monkeypatch.setattr(bank.ip, "widened", spied)
    sys.path.insert(0, str(ROOT))
    plan = {**json.loads((bank.inputs / "plan.json").read_text())}
    assert bank.ip.learn(bank.run / "spied", bank.inputs, bank.scratch, bank.run, plan, arm, 1, "cpu") == 0
    sys.path.remove(str(ROOT))
    return seen


def test_every_batch_holds_the_planes_of_its_own_board_mirrored_or_not(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    """Worked out again from the 175 planes that the net really got, after the trainer's mirror."""
    from chess_anti_engine.replay import augment

    turned = []
    flip = augment._mirror_x_batch
    monkeypatch.setattr(augment, "_mirror_x_batch", lambda x, mask, **more: (turned.append(int(mask.sum())), flip(x, mask, **more))[1])
    seen = _seen(bank, monkeypatch, "W")
    assert len(seen) == json.loads((bank.run / f"spied/gen_{START + 1:04d}/window.json").read_text())["updates"]
    for x in seen:
        assert x.shape[1] == 319
        assert np.array_equal(bank.ip.facts.planes(x[:, :175].astype(np.float16)).astype(np.float32), x[:, 175:])
    assert sum(turned) >= 3


def test_arm_x_gets_the_planes_of_another_game(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = np.concatenate(_seen(bank, monkeypatch, "X"))
    own = bank.ip.facts.planes(seen[:, :175].astype(np.float16)).astype(np.float32)
    assert (own != seen[:, 175:]).any((1, 2, 3)).all()
    assert seen[:, 175:].any((1, 2, 3)).all()


def test_rows_of_another_game(ip: Any) -> None:
    game = np.repeat([1, 2, 3], [5, 2, 4])
    for rows in (np.arange(11), np.array([3, 9])):
        assert (game[ip.other_rows(game, rows)] != game[rows]).all()
    with pytest.raises(ValueError, match="only one game"):
        ip.other_rows(np.ones(4), np.arange(4))


def test_step_2_is_not_allowed(bank: Bank) -> None:
    with pytest.raises(SystemExit, match="the approval covers W alone"):
        bank.give("train", "--net", "X")


def test_nothing_of_the_repository_stays_changed(bank: Bank) -> None:
    from chess_anti_engine import model as nets
    from chess_anti_engine.replay import augment
    from chess_anti_engine.simple_rl import learn as step
    from chess_anti_engine.uci import model_loader

    def now() -> tuple[Any, ...]:
        return nets.build_model, model_loader.build_model, step.build_trainer, step.load_window, augment._mirror_x_batch
    def fails_inside() -> None:
        with bank.ip.joined(bank.inputs, "W"):
            assert all(a is not b for a, b in zip(before, now(), strict=True))
            raise KeyError("inside")
    before = now()
    with pytest.raises(KeyError, match="inside"):
        fails_inside()
    assert now() == before


# ---------------------------------------------------------------- one planted fault for each check

def test_the_limits(ip: Any) -> None:
    limits = ip.REGISTERED["limits"]
    assert [ip.word(x, limits) for x in (-0.02, 0.00499, 0.005, 0.01499, 0.015, 0.1)] == ["CLOSED", "CLOSED", "ENDS", "ENDS", "STEP 2", "STEP 2"]


@pytest.mark.parametrize(("gain", "word"), [(0.004, "CLOSED"), (0.010, "ENDS"), (0.016, "STEP 2")])
def test_the_word_follows_the_gain_of_the_unseen_games(bank: Bank, gain: float, word: str) -> None:
    with np.load(bank.run / "losses.npz") as z:
        x = {k: z[k] for k in z.files}
    np.savez(bank.run / "losses.npz", **{**x, "W_policy": x["C_policy"] - gain})
    _edit(bank.run / "scores.json", lambda s: s.update(losses_sha256=bank.ip.sha(bank.run / "losses.npz")))
    got = bank.read()
    assert got["word"] == word
    assert got["gain"]["mean"] == pytest.approx(gain)


def _chosen(bank: Bank, g: int) -> tuple[set[int], dict[int, int]]:
    """By the repository's own readers: (the chosen games of a generation, the stored rows of each of its games)."""
    from chess_anti_engine.simple_rl import game_weighting as gw

    collect = bank.ip.unpacked(bank.inputs, bank.root / "looked", g)
    keys, rows = np.unique(gw.collect_games(collect).key, return_counts=True)
    return set(bank.ip.chosen_games(collect, 5)), dict(zip(keys.tolist(), rows.tolist(), strict=True))


def _judged(bank: Bank, change: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]) -> dict[str, Any]:
    """What is read when the losses hold other rows, as if the run itself had written them so."""
    with np.load(bank.run / "losses.npz") as z:
        x = change({k: z[k] for k in z.files})
    np.savez(bank.run / "losses.npz", **x)  # pyright: ignore[reportArgumentType]
    _edit(bank.run / "scores.json", lambda s: s.update(losses_sha256=bank.ip.sha(bank.run / "losses.npz")))
    return bank.read()


def test_a_chosen_game_without_rows_is_no_fault(bank: Bank) -> None:
    """A short mate has a result but no stored row: the choice takes it, and no loss can name it. Until 2027-01-02 the reading called that INVALID."""
    sources = json.loads((bank.inputs / "sources.json").read_text())
    with np.load(bank.run / "losses.npz") as z:
        generation, game = z["generation"], z["game"]
    for g in UNSEEN:
        chosen, rows = _chosen(bank, g)
        assert (len(chosen), len(chosen & rows.keys())) == (5, 4)
        want = bank.ip.games_to_read(bank.inputs, g, 5, sources[str(g)])
        assert want == chosen & rows.keys() == set(game[generation == g].tolist())
    got = bank.read()
    assert got["problems"] == []
    assert got["word"] in bank.ip.WORDS


@pytest.mark.parametrize("games", [1, 3, 8, 11, 50])
def test_the_reading_chooses_as_the_judging_did(bank: Bank, games: int) -> None:
    """Also with the game whose number another one has, the one without a result and the one without rows among them."""
    from chess_anti_engine.simple_rl import game_weighting as gw

    sources, negative = json.loads((bank.inputs / "sources.json").read_text()), 0
    for g in UNSEEN:
        collect = bank.ip.unpacked(bank.inputs, bank.root / "looked", g)
        want = set(bank.ip.chosen_games(collect, games)) & set(gw.collect_games(collect).key.tolist())
        assert bank.ip.games_to_read(bank.inputs, g, games, sources[str(g)]) == want
        negative += sum(k < 0 for k in want)
    if games >= 11:                                                             # every game with a result
        assert negative == len(UNSEEN)


def test_a_game_that_was_not_read_makes_it_invalid(bank: Bank) -> None:
    got = _judged(bank, lambda x: {k: v[x["game"] != x["game"][0]] for k, v in x.items()})
    assert got["word"] == "INVALID"
    assert "gain" not in got
    assert got["problems"] == [f"generation {UNSEEN[0]}: 1 chosen games with stored rows were not read, and 0 games were read that should not be"]


def test_a_generation_of_which_nothing_was_read_makes_it_invalid(bank: Bank) -> None:
    got = _judged(bank, lambda x: {k: v[x["generation"] != UNSEEN[1]] for k, v in x.items()})
    assert got["word"] == "INVALID"
    assert "gain" not in got
    assert got["problems"] == [f"generation {UNSEEN[1]}: 4 chosen games with stored rows were not read, and 0 games were read that should not be"]


@pytest.mark.parametrize("whose", ["without rows", "not chosen"])
def test_a_game_too_many_makes_it_invalid(bank: Bank, whose: str) -> None:
    """One row more, of a game that was chosen but has no row, or of one that has rows but was not chosen."""
    chosen, rows = _chosen(bank, UNSEEN[1])
    (number, *_) = sorted(chosen - rows.keys() if whose == "without rows" else rows.keys() - chosen)
    got = _judged(bank, lambda x: {k: np.append(v, np.asarray(number if k == "game" else v[-1], dtype=v.dtype)) for k, v in x.items()})
    assert got["word"] == "INVALID"
    assert "gain" not in got
    assert got["problems"] == [f"generation {UNSEEN[1]}: 0 chosen games with stored rows were not read, and 1 games were read that should not be"]


def test_another_game_in_place_of_a_chosen_one_makes_it_invalid(bank: Bank) -> None:
    """The number of games is right."""
    chosen, rows = _chosen(bank, UNSEEN[0])
    other = min(rows.keys() - chosen)
    got = _judged(bank, lambda x: {**x, "game": np.where(x["game"] == x["game"][0], other, x["game"])})
    assert got["problems"] == [f"generation {UNSEEN[0]}: 1 chosen games with stored rows were not read, and 1 games were read that should not be"]


def test_games_of_another_generation_make_it_invalid(bank: Bank) -> None:
    """All the right games, but those of one generation under the other's name; and a row of a generation that is not judged at all."""
    got = _judged(bank, lambda x: {**x, "generation": np.where(x["generation"] == UNSEEN[0], UNSEEN[1], UNSEEN[0])})
    assert [p.partition(":")[0] for p in got["problems"]] == [f"generation {g}" for g in UNSEEN]
    got = _judged(bank, lambda x: {k: np.append(v, np.asarray(START if k == "generation" else v[-1], dtype=v.dtype)) for k, v in x.items()})
    assert f"rows of generations [{START}] were read" in got["problems"]


@pytest.mark.parametrize("name", ["games.jsonl", "manifest.json"])
def test_the_reading_refuses_a_list_of_games_that_is_not_the_sealed_one(bank: Bank, name: str) -> None:
    """A game with rows is said to have none: then its absence would be no fault."""
    path, seal = bank.inputs / f"rows/gen_{UNSEEN[0]:04d}.tar", hashlib.sha256
    with tarfile.open(path) as tar:
        files = {m.name: f.read() for m in tar if (f := tar.extractfile(m)) is not None}
    games = [json.loads(x) for x in files["games.jsonl"].decode().splitlines()]
    games[0]["rows"] = 0
    files["games.jsonl"] = "".join(json.dumps(x) + "\n" for x in games).encode()
    if name == "manifest.json":                                                 # and its seal in the manifest is made to fit
        manifest = json.loads(files[name])
        manifest["outputs"]["games"]["sha256"] = seal(files["games.jsonl"]).hexdigest()
        files[name] = json.dumps(manifest).encode()
    with tarfile.open(path, "w") as tar:
        for k, data in files.items():
            entry = tarfile.TarInfo(k)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    with pytest.raises(SystemExit, match=f"the games of generation {UNSEEN[0]} are not the sealed ones"):
        bank.read()


@pytest.mark.parametrize("where", ["net", "loader"])
def test_planes_that_are_ignored_only_in_judging_make_it_invalid(bank: Bank, monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """W has learned with its planes, but the net that is judged leaves them out, or is given empty ones. Without the check the word would be CLOSED, which is also the expected one."""
    import torch

    for name in ("scores.json", "losses.npz"):
        (bank.run / name).unlink()
    if where == "net":
        widened = bank.ip.widened

        def deaf(net: Any) -> Any:
            net = widened(net)
            net.embed.forward = lambda tokens: torch.nn.functional.linear(tokens[..., :175], net.embed.weight, net.embed.bias)
            return net
        monkeypatch.setattr(bank.ip, "widened", deaf)
    else:
        rows = bank.ip.joined_rows

        def empty(*a: Any, **k: Any) -> np.ndarray:
            out = rows(*a, **k)[:]
            out[:, 175:] = 0
            return out
        monkeypatch.setattr(bank.ip, "joined_rows", empty)
    assert bank.give("score") == 0
    got = bank.read()
    assert got["word"] == "INVALID"
    assert "gain" not in got
    assert "were ignored when it was judged" in got["problems"][0]


def test_a_relative_scratch_folder_works(bank: Bank, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    before = json.loads((bank.run / "prove.json").read_text())
    (bank.run / "prove.json").unlink()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    bank.scratch = Path("scratch")
    assert bank.give("prove") == 0
    assert (tmp_path / "elsewhere/scratch").is_dir()
    after = json.loads((bank.run / "prove.json").read_text())
    assert after["different"] == before["different"] == []


Fault = Callable[[dict[str, Any]], object]
FAULTS: dict[str, tuple[str, int, Fault, str]] = {
    "the line's net did not come out": ("prove", 0, lambda r: r.update(different=["model.pt/model/embed.weight"]), "are not the line's own, such as model.pt/model/embed.weight"),
    "other answers before the first step": ("same", 0, lambda r: r.update(half=False), "half failed"),
    "columns that are not connected": ("same", 0, lambda r: r.update(connected=False), "connected failed"),
    "another first loss": ("window", 1, lambda r: r["first_update"].update(policy_loss=r["first_update"]["policy_loss"] * (1 + 1e-7)), "before the first step both nets must be one"),
    "other coins": ("window", 1, lambda r: r.update(own_coins_sha256="0"), "before the first step both nets must be one"),
    "other updates": ("window", 2, lambda r: r.update(updates=r["updates"] + 1), "other updates than the line's"),
    "another order": ("window", 2, lambda r: r.update(own_order_sha256="0"), "another order"),
    "rows without a policy": ("window", 2, lambda r: r.update(policy_rows=r["policy_rows"] - 1), "do not count"),
    "a held-out row": ("window", 2, lambda r: r.update(holdout_presented=1), "held-out row was shown"),
    "a fresh optimizer": ("window", 2, lambda r: r.update(optimizer_continued=False), "was not carried"),
    "another net's window": ("done", 2, lambda r: r.update(arm="X"), "another net"),
    "another mirror": ("done", 2, lambda r: r["mirror"].update(eligible_rows=0), "another mirror"),
    "rows without planes": ("done", 2, lambda r: r["joined"].update(rows=1), "not every row had its planes"),
    "an update without warm-up": ("done", 2, lambda r: r["joined"].update(updates_scaled=1), "own count of updates"),
    "another warm-up": ("done", 2, lambda r: r["joined"].update(shares=[1.0, 1.0]), "the new columns' warm-up"),
    "columns that stayed zero": ("done", 2, lambda r: r["joined"].update(weight=0.0), "did not learn")}


@pytest.mark.parametrize("name", FAULTS)
def test_a_planted_fault_makes_it_invalid(bank: Bank, name: str) -> None:
    kind, k, fault, says = FAULTS[name]
    path = bank.record(k, kind) if k else bank.run / f"{kind}.json"
    _edit(path, fault)
    if kind == "window":                                        # as if the run itself had written it so
        _edit(bank.record(k, "done"), lambda r: r.update(window_sha256=bank.ip.sha(path)))
    got = bank.read()
    assert got["word"] == "INVALID"
    assert "gain" not in got
    assert says in " ".join(got["problems"])


def test_a_changed_record_or_loss_file_is_noticed(bank: Bank) -> None:
    before = bank.record(2, "window").read_text()
    _edit(bank.record(2, "window"), lambda r: r.update(extra_rows=1))
    assert "its record was changed" in bank.read()["problems"][0]
    bank.record(2, "window").write_text(before)
    with np.load(bank.run / "losses.npz") as z:
        np.savez(bank.run / "losses.npz", **{**{k: z[k] for k in z.files}, "W_policy": z["W_policy"] - 1})
    assert "not those of the two final nets" in bank.read()["problems"][0]


def test_planes_of_other_rows_are_refused(bank: Bank) -> None:
    """Two rows of a generation change places among its planes: the loader knows each row by the hash of its input."""
    path = bank.inputs / f"planes/gen_{START + 1:04d}.npz"
    with np.load(path) as z:
        x = {k: z[k] for k in z.files}
    x["x_hash"][[0, 1]] = x["x_hash"][[1, 0]]
    np.savez(path, **x)
    with pytest.raises(SystemExit, match="is not the sealed one"):
        bank.ip.read_planes(bank.inputs, START + 1)
    _edit(bank.inputs / "planes.json", lambda p: p[str(START + 1)].update(sha256=bank.ip.sha(path)))
    plan = json.loads((bank.inputs / "plan.json").read_text())
    with pytest.raises(RuntimeError, match="are not those of its rows"):
        bank.ip.learn(bank.run / "again", bank.inputs, bank.scratch, bank.run, plan, "W", 1, "cpu")


def test_a_batch_with_the_planes_of_another_row_is_refused(ip: Any) -> None:
    x = _encoded(_boards(8))
    planes = ip.facts.Packed.of(ip.facts.planes(x))
    assert ip.joined_rows(x, planes, np.arange(8), own=True)[:].shape == (8, 319, 8, 8)
    with pytest.raises(RuntimeError, match="are another row's"):
        ip.joined_rows(x, planes, np.roll(np.arange(8), 1), own=True)[:]


def test_the_copy_refuses_rows_that_are_not_the_sealed_ones(ip: Any, trained: Path, tmp_path: Path) -> None:
    gen = shutil.copytree(trained / f"links/AA-02-y/A/loop/gen_{START:04d}", tmp_path / f"links/AA-02-y/A/loop/gen_{START:04d}")
    chunk = next(p for p in sorted((gen / "collect/shards/shard_00000.zarr/wdl_target").iterdir()) if p.name[0] != ".")
    chunk.write_bytes(chunk.read_bytes()[:-1] + b"\x07")
    sys.path.insert(0, str(ROOT))
    with pytest.raises(SystemExit, match="are not those that the manifest sealed"):
        ip.pack_collect(gen / "collect", tmp_path / "x.tar")
    sys.path.remove(str(ROOT))
    assert not (tmp_path / "x.tar").exists()


def test_the_copy_takes_the_link_that_still_has_the_rows(ip: Any, trained: Path) -> None:
    sources = json.loads((trained / "bank/inputs/sources.json").read_text())
    assert {x["found_in"] for x in sources.values()} == {"AA-02-y"}
    with pytest.raises(SystemExit, match="holds all rows of generation 9"):
        ip.whole_folder(trained / "links", ["AA"], 9)


def test_long_jobs_end_their_turn_and_go_on_later(ip: Any, trained: Path, tmp_path: Path) -> None:
    bank, own = Bank(ip, tmp_path / "bank"), ("--plan-core", trained / "core.json")
    quiet = tmp_path / "QUIET"
    quiet.touch()
    copy = ("copy", "--links", trained / "links", "--names", "AA", *own)
    assert bank.give(*copy, "--quiet", quiet) == 9
    assert not (bank.inputs / "rows").exists()
    quiet.unlink()
    assert bank.give(*copy, "--quiet", quiet) == 0
    with pytest.raises(FileNotFoundError):
        bank.give("seal", *own)
    assert bank.give("planes", *own, "--quiet", quiet) == 0
    assert not list(bank.scratch.glob("gen_*"))
    first = (bank.inputs / "planes.json").read_text()
    assert bank.give("planes", *own) == 0                       # nothing is made twice
    assert (bank.inputs / "planes.json").read_text() == first


def test_hold_stops_it_before_a_window_and_it_goes_on(bank: Bank) -> None:
    for name in ("window", "done"):
        bank.record(2, name).unlink()
    for name in ("scores.json", "losses.npz"):
        (bank.run / name).unlink()
    assert bank.read()["next"] == "train"
    (bank.root / "HOLD").touch()
    assert bank.give("train") == 9
    assert not bank.record(2, "done").exists()
    (bank.root / "HOLD").unlink()


def test_the_registered_plan_is_the_verdicts(ip: Any) -> None:
    plan = ip.REGISTERED
    assert (plan["start"], plan["windows"], plan["limits"]) == (2895, 32, {"closed_below": 0.005, "step_2_from": 0.015})
    assert ip.learned(plan) == list(range(2896, 2928))
    assert plan["unseen"] == {"generations": list(range(2928, 2938)), "games": 1000}
    assert len(ip.copied(plan)) == 43
