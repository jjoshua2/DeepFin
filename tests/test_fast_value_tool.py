"""Run FV's own tool (docs/experiments/2026-12-26-fast-value.md): value-only rows from the fast moves. A made-up line of random games is trained by the loop's own phase; the tool
goes its whole way over it, from the plan to the word, and then one fault is planted for each check. No game is played for the matches: their files are written here in the
runner's form."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
import re
import shutil
import sys
import tarfile
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from tests.test_catch_up_record import _load
from tests.test_catch_up_tool import PANEL, SEARCH, _book, _edit, _held

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD, ROOT = DOCS / "2026-12-26-fast-value.md", DOCS.parents[1]
FILES = {"fv_tool": DOCS / "source/2026-12-26-fast-value/fv_tool.py.txt", "bn_tool": DOCS / "source/2026-12-23-bigger-net-stage1/bn_tool.py.txt",
         "gr_tool": DOCS / "source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt"}
START, WINDOWS, UNSEEN, HOLDOUT = 2, 3, (6, 7), 0.25
#: Its last ply has one legal answer only (the king stands in check from h4, and g2 to g3 is all there is): self-play plays it without a search.
ONE_ANSWER = ("f2f3 e7e5", "a2a3 d8h4 g2g3 h4h5")


def _tool(patch: pytest.MonkeyPatch, kit: Path) -> Any:
    kit.mkdir(exist_ok=True)
    for name, path in FILES.items():        # as they lie beside each other in the bank
        shutil.copyfile(path, kit / f"{name}.py")
        patch.delitem(sys.modules, name, raising=False)
    fv = _load("fv_tool", kit / "fv_tool.py")
    fv.gr.BOOT = 500
    return fv


@pytest.fixture
def fv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    yield _tool(monkeypatch, tmp_path / "kit")
    for name in ("bn_tool", "gr_tool"):
        sys.modules.pop(name, None)


# ---------------------------------------------------------------- a made-up line: random games, a quarter of their plies stored

def _arch() -> dict[str, Any]:
    from tests.test_simple_rl_replay import _arch as tiny

    return tiny()


def _game(draw: random.Random, first: bool) -> dict[str, Any]:
    if first:
        book, moves = (x.split() for x in ONE_ANSWER)
        return {"book": book, "uci": moves, "stored": {2, 5}, "result": "0-1"}
    while True:
        board, out = chess.Board(), []
        for _ in range(4 + draw.randint(16, 30)):
            if not any(board.legal_moves):
                break
            out.append(draw.choice(sorted(board.legal_moves, key=str)).uci())
            board.push_uci(out[-1])
        stored = {p for p in range(4, len(out)) if draw.random() < 0.3}
        if stored and len(out) > 16:
            return {"book": out[:4], "uci": out[4:], "stored": stored, "result": draw.choice(("1-0", "0-1", "1/2-1/2"))}


def _generation(gen: Path, g: int, games: int = 10) -> None:
    """A sealed collect in the loop's form. Its last game has the id of its second one, as when a line of the book is played again alike; the draw plays them differently here,
    so only the order of games.jsonl tells whose rows are whose."""
    from chess_anti_engine.moves.encode import legal_move_mask_for_encoding
    from chess_anti_engine.replay import shard as rs
    from chess_anti_engine.simple_rl.collect import x_hash
    from chess_anti_engine.simple_rl.common import sha256_tree
    from chess_anti_engine.simple_rl.openings import line_id
    from chess_anti_engine.simple_rl.sibling import encode

    draw, collect, arch = random.Random(g), gen / "collect", _arch()
    enc = {k: arch[k] for k in ("input_history_encoding", "input_extra_features")}
    lines, starts, x, mask, target, y, meta = [], [], [], [], [], [], {"game_id": [], "ply_index": [], "opening_id": [], "x_hash": []}
    values = np.random.default_rng(g)
    for i in range(games):
        game = _game(draw, first=i == 0)
        opening = f"{chess.STARTING_FEN} | {' '.join(game['book'])}"
        game_id = 1000 * g + (1 if i == games - 1 else i)
        starts.append(opening)
        lines.append({"game_id": game_id, "opening_id": line_id(opening), "uci": game["uci"], "start_ply": len(game["book"]), "total_plies": len(game["book"]) + len(game["uci"]),
                      "result": game["result"], "rows": len(game["stored"]), "dole_index": i})
        board = chess.Board()
        for ply, move in enumerate([*game["book"], *game["uci"]]):
            if ply in game["stored"]:
                x.append(encode(board, enc))
                legal = legal_move_mask_for_encoding(board)
                mask.append(legal.astype(np.uint8))
                p = np.zeros(legal.size)
                p[np.flatnonzero(legal)] = values.dirichlet(np.ones(int(legal.sum())))
                target.append(p.astype(np.float16))
                y.append(1 if game["result"] == "1/2-1/2" else 0 if (game["result"] == "1-0") == board.turn else 2)
                for k, v in (("game_id", game_id), ("ply_index", ply), ("opening_id", line_id(opening)), ("x_hash", x_hash(x[-1]))):
                    meta[k].append(v)
            board.push_uci(move)
        if i == games - 2:                                      # a game that was cut at the ply cap: no result, no rows
            lines.append({**lines[-1], "game_id": 1000 * g + 900, "result": "*", "rows": 0, "dole_index": games})
            starts.append(opening)
    n, shards = len(x), collect / "shards"
    ones = np.ones(n, dtype=np.uint8)
    shards.mkdir(parents=True)
    rs.save_local_shard_arrays(shards / "shard_00000.zarr", arrs={
        "x": np.stack(x), "legal_mask": np.stack(mask), "policy_target": np.stack(target), "wdl_target": np.asarray(y, dtype=np.int8), "priority": np.ones(n, dtype=np.float32),
        "has_policy": ones, "has_legal_mask": ones, "search_wdl": values.dirichlet(np.ones(3), size=n).astype(np.float16), "has_search_wdl": ones, "is_network_turn": ones,
        "has_is_network_turn": ones, "is_selfplay": ones, "has_is_selfplay": ones, rs.INPUT_HISTORY_ENCODING_ARRAY_KEY: np.asarray(enc["input_history_encoding"])})
    np.savez(shards / "shard_00000.meta.npz", game_id=np.asarray(meta["game_id"], dtype=np.int64), ply_index=np.asarray(meta["ply_index"], dtype=np.int32),
             opening_id=np.asarray(meta["opening_id"]), tb_policy_override=np.zeros(n, dtype=bool), x_hash=np.asarray(meta["x_hash"], dtype=np.uint64))
    (collect / "starts.txt").write_text("\n".join(starts) + "\n")
    (collect / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    outputs = {k: {"path": str(collect / f), "sha256": sha256_tree(collect / f)} for k, f in (("shards", "shards"), ("games", "games.jsonl"))}
    (collect / "manifest.json").write_text(json.dumps({
        "schema": "SIMPLE_RL_STAGE_V1", "stage": "collect", "generation": g, "config": {"arch": arch, "settings": {"device": "cpu"}}, "outputs": outputs,
        "inputs": {"checkpoint": {"path": "actor.pt", "sha256": f"{g:064x}"}}, "counts": {"rows": n, "shards": 1, "games": games}, "stats": {}}))


def _line(root: Path) -> Path:
    """The line: generations 1 to 7 played, 1 to 3 trained by the loop's own phase, which also takes a snapshot in the middle, as the real one does."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, train_generation
    from tests.simple_rl_helpers import save_tiny_checkpoint

    loop, net = root / "links/AA-01-x/A/loop", save_tiny_checkpoint(root / "new.pt", seed=1)
    for g in range(1, max(UNSEEN) + 1):
        _generation(loop / f"gen_{g:04d}", g)
    settings = TrainSettings(device="cpu", use_amp=False, batch_size=16, holdout_frac=HOLDOUT, presentations=2, seed=5, lr=0.001, warmup_steps=4, w_wdl=0.25, grad_clip="zclip",
                             mirror_rule="no_castling_rights", value_game_weighting="sqrt", value_head_lr_mult=0.5, weight_average="ema", weight_average_decay=0.9, trunk_grad_probe=True,
                             probe_rows=16, optimizer_state="continue", reapply_optimizer_hparams=True, snapshot_updates=(1,))
    for g in range(1, START + 2):
        before = loop / f"gen_{g - 1:04d}/train/model.pt"
        train_generation(run_dir=loop, generation=g, init_checkpoint=before if g > 1 else net, prev_trainer_checkpoint=before if g > 1 else None, settings=settings)
    for g in range(START + 2, START + WINDOWS + 1):
        (loop / f"gen_{g:04d}/train").mkdir()
        shutil.copyfile(loop / f"gen_{START + 1:04d}/train/manifest.json", loop / f"gen_{g:04d}/train/manifest.json")
    shutil.copytree(loop.parents[1], root / "links/BB-01-y", ignore=shutil.ignore_patterns("*.zarr"))      # a later link's copy of the small files
    (root / "archive/AA-01-x").mkdir(parents=True)
    for g in (START, START + 1):                                # the line has let go of these nets; they lie in the archive
        with tarfile.open(root / f"archive/AA-01-x/A-{g}.tar", "w") as tar:
            for name in ("model.pt", "model_avg.pt", "weight_average_state.pt"):
                tar.add(loop / f"gen_{g:04d}/train" / name, f"train/{name}")
                (loop / f"gen_{g:04d}/train" / name).unlink()
    return root / "links"


def _core(fv: Any, links: Path, book: Path) -> dict[str, Any]:
    line = json.loads((links / f"AA-01-x/A/loop/gen_{START + 1:04d}/train/manifest.json").read_text())["config"]["settings"]
    return {**fv.REGISTERED, "start": START, "windows": WINDOWS, "settings_sha256": fv.digest(line), "seeds": {"line": 5, "1": 11, "2": 12}, "keep": [1, 3],
            "unseen": {"generations": list(UNSEEN), "games": 6}, "book": fv.sha(book), "lines": {"1": [1, 20], "2": [31, 50]}, "match": {**fv.REGISTERED["match"], "pairs": 20}}


class Bank:
    """A bank with its inputs and its run."""

    def __init__(self, fv: Any, root: Path) -> None:
        self.fv, self.root, self.inputs, self.run = fv, root, root / "inputs", root / "run"
        self.kept: dict[str, Any] = {}

    def give(self, command: str, *more: object) -> int:
        on: dict[str, tuple[object, ...]] = {"pin": ("--pin", ROOT), "inputs": ("--inputs", self.inputs), "run": ("--run", self.run), "device": ("--device", "cpu")}
        needs = {"plan": "pin inputs", "store": "pin inputs", "rows": "pin inputs", "settings": "pin inputs", "clock": "inputs run", "read": "inputs run"}.get(command, "pin inputs run device")
        old, sys.argv = sys.argv, ["fv_tool.py", command, *(str(x) for k in needs.split() for x in on[k]), *map(str, more)]
        path = list(sys.path)
        try:
            return self.fv.main()
        finally:
            sys.argv, sys.path[:] = old, path

    def read(self) -> dict[str, Any]:
        assert self.give("read", "--out", self.run / "decision.json") == 0
        return json.loads((self.run / "decision.json").read_text())

    def window(self, net: str, k: int) -> Path:
        return self.run / "nets" / net / f"gen_{START + k:04d}/window.json"

    def plan(self) -> dict[str, Any]:
        return json.loads((self.inputs / "plan.json").read_text())

    def play(self, name: str, pairs_won: int, pairs_lost: int = 0, arm: str | None = None) -> None:
        """In place of the match runner: what it leaves when the candidate wins both games of some pairs, loses both of others and splits the rest."""
        fv, plan, nets = self.fv, self.plan(), self.fv.seats(name, arm)
        m, openings = plan["match"], self.inputs / f"seed{name[1]}/openings.pgn"
        moves = [x.split("]")[-1] for x in openings.read_text().split("\n\n") if x.strip() and not x.startswith("[")]
        assert len(moves) == m["pairs"]
        digests = [fv.sha(fv.final_net(self.run, plan, n)[0]) for n in nets]

        def runner(cmd: list[str], d: Path, _pin: Path, _stage: str) -> int:
            flag = dict(pairwise(cmd))
            assert flag["--openings"] == str(openings)
            assert [fv.sha(Path(flag[x])) for x in ("--candidate", "--reference")] == digests
            assert (flag["--games"], flag["--seed"], flag["--sims"]) == (str(2 * m["pairs"]), str(plan["match_seeds"][name]), "256")
            games, pgn = [], []
            for pair, line in enumerate(moves):
                for white in (True, False):
                    won = pair < pairs_won or (white and pair < m["pairs"] - pairs_lost)
                    result = "1-0" if won is white else "0-1"
                    games.append({"kind": "game", "pair_id": pair, "a_is_white": white, "result": result, "score_candidate": float(won), "opening_uci": line.split()})
                    pgn += [f'[White "{nets[0 if white else 1]}"]', f'[Black "{nets[1 if white else 0]}"]', f'[Result "{result}"]']
            (d / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in games))
            (d / "match.pgn").write_text("\n".join(pgn) + "\n")
            (d / "match.rc").write_text("0\n")
            (d / "match.jsonl").write_text(json.dumps({
                "candidate_sha256": digests[0], "reference_sha256": digests[1], "openings_sha256": fv.sha(openings), "truncated": False, "resumed_pairs": 0, "game_log_agrees": True,
                "games": 2 * m["pairs"], "pairs": m["pairs"], "sims_candidate": 256, "sims_reference": 256, "seed": plan["match_seeds"][name], "draw_rule": "threefold",
                "temperature": 0.1, "gumbel_add_noise": False, "search_candidate": SEARCH, "search_reference": SEARCH, "max_plies": 600, "max_plies_unresolved": 0,
                "score": sum(x["score_candidate"] for x in games) / len(games)}))
            return 0
        self.fv.bn.play_match = runner
        assert self.give("games", "--syzygy", "tb", "--name", name) == 0


def _all_the_way(fv: Any, root: Path) -> Bank:
    """From the links to the first two matches, as the driver goes: whatever the reading asks for."""
    links, bank = _line(root), Bank(fv, root / "bank")
    bank.run.mkdir(parents=True)
    (root / "core.json").write_text(json.dumps(_core(fv, links, _book(root / "book.jsonl", 50))))
    (root / "panel.json").write_text(json.dumps(PANEL))
    assert bank.give("plan", "--links", links, "--names", "AA,BB", "--book", root / "book.jsonl", "--panel", root / "panel.json", "--plan-core", root / "core.json", "--archive", root / "archive") == 0
    assert bank.give("store") == 0
    assert bank.give("rows") == 0
    steps = []
    while True:
        due = bank.read()["next"]
        steps.append(due)
        what, _, which = due.partition(" ")
        if what == "games":
            break
        more = {"cell": ("--cell", which), "train": ("--nets", which), "score": ("--seed", which), "clock": ()}[what]
        assert bank.give(what, *more) == 0
        if what == "cell":                                      # the seconds of this machine would ask for third cells now and then
            _edit(bank.run / f"cells/{which}.json", lambda r: r["seconds"].update(updates=40.0))
    assert steps == [*(f"cell {c}" for c in ("L", "C1a", "H1a", "A1a", "A1b", "H1b", "C1b")), "clock", "train C1,H1,A1", "score 1", "games H1"]
    return bank


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("fast_value")
    with pytest.MonkeyPatch.context() as patch:
        _all_the_way(_tool(patch, root / "kit"), root)
        for name in ("bn_tool", "gr_tool"):
            sys.modules.pop(name, None)
    return root


@pytest.fixture
def bank(fv: Any, trained: Path, tmp_path: Path) -> Bank:
    shutil.copytree(trained / "bank", tmp_path / "bank", symlinks=True)
    return Bank(fv, tmp_path / "bank")


def _collect(trained: Path, g: int) -> Path:
    return trained / f"links/AA-01-x/A/loop/gen_{g:04d}/collect"


# ---------------------------------------------------------------- the fast moves as rows

def _expected(trained: Path, g: int, held_too: bool = False) -> dict[tuple[int, int], dict[str, Any]]:
    """Every fast move of a generation, told from the games' lists alone: (place of the game, ply) -> what its row must say."""
    from chess_anti_engine.simple_rl.sibling import encode

    out, arch, at = {}, _arch(), 0
    starts = (_collect(trained, g) / "starts.txt").read_text().splitlines()
    with np.load(_collect(trained, g) / "shards/shard_00000.meta.npz") as z:
        plies = z["ply_index"]
    for i, line in enumerate(json.loads(x) for x in (_collect(trained, g) / "games.jsonl").read_text().splitlines()):
        stored, at = set(plies[at:at + line["rows"]].tolist()), at + line["rows"]
        if line["result"] == "*":                               # nobody knows what its positions are worth
            continue
        board = chess.Board()
        for ply, move in enumerate([*starts[i].split(" | ")[1].split(), *line["uci"]]):
            if ply >= line["start_ply"] and ply not in stored and board.legal_moves.count() > 1 and (held_too or not _held(line["game_id"])):
                white_won = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[line["result"]]
                out[i, ply] = {"game_id": line["game_id"], "stored": line["rows"], "wdl": 1 - white_won * (1 if board.turn else -1),
                               "x": encode(board, {k: arch[k] for k in ("input_history_encoding", "input_extra_features")}), "moves": board.legal_moves.count()}
            board.push_uci(move)
    return out


def test_every_fast_move_becomes_a_row_and_teaches_no_policy(bank: Bank, trained: Path) -> None:
    from chess_anti_engine.replay.shard import open_shard_arrays

    for g in range(START, START + WINDOWS + 1):
        want, folder = _expected(trained, g), bank.inputs / f"fast/gen_{g:04d}"
        ((shard, meta),) = bank.fv.metas_of(folder / "shards")
        record = json.loads((folder / "store.json").read_text())
        assert record["rows"] == len(want) == meta["key"].size
        assert record["one_move"] >= 1                          # the forced answer of the first game is no fast move
        assert record["stored"] + record["fast"] + record["one_move"] == record["plies"]
        assert record["left_out_held_rows"] == len(_expected(trained, g, held_too=True)) - len(want) > 0
        with open_shard_arrays(shard, lazy=True, validate=True) as (arrs, _):
            assert np.asarray(arrs["has_policy"]).tolist() == [0] * len(want)
            assert np.asarray(arrs["is_network_turn"]).all()
            for i, ((_, ply), row) in enumerate(want.items()):
                assert (int(meta["game_id"][i]), int(meta["ply_index"][i]), int(meta["stored_of_game"][i])) == (row["game_id"], ply, row["stored"])
                assert int(arrs["wdl_target"][i]) == row["wdl"]
                assert np.array_equal(arrs["x"][i], row["x"])
                assert int(np.asarray(arrs["legal_mask"][i]).sum()) == row["moves"]
        for key in np.unique(meta["key"]):
            of_game = meta["rank"][meta["key"] == key]
            assert sorted(of_game.tolist()) == list(range(of_game.size))


@pytest.mark.parametrize(("change", "says"), [
    ("result", "the rebuilt planes, hash, result and moves are the stored row's: (True, True, False, True)"), ("move", "are the stored row's: (False, False, "),
    ("rows", "do not follow the order of games.jsonl"), ("shards", "is not the sealed collect of the plan")])
def test_the_store_refuses_games_that_do_not_give_the_stored_rows(bank: Bank, trained: Path, tmp_path: Path, change: str, says: str) -> None:
    """Every stored row is compared: a wrong move, result, order or file is found, so a rebuilt fast move can be trusted as much as a stored one."""
    fv = bank.fv
    collect = shutil.copytree(_collect(trained, 4), tmp_path / "gen_0004/collect")
    games = [json.loads(x) for x in (collect / "games.jsonl").read_text().splitlines()]
    if change == "result":
        games[1]["result"] = next(r for r in ("1-0", "0-1") if r != games[1]["result"])
    elif change == "move":
        games[0]["uci"][0] = "b2b3"
    elif change == "rows":
        games[1]["rows"] += 1
    (collect / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in games))
    _edit(collect / "manifest.json", lambda m: m["outputs"]["shards"].update(path=str(collect / "shards")))
    source = {"collect": str(collect), "manifest_sha256": fv.sha(collect / "manifest.json"),
              "shards_sha256": "0" * 64 if change == "shards" else json.loads((collect / "manifest.json").read_text())["outputs"]["shards"]["sha256"]}
    with pytest.raises(SystemExit, match=re.escape(says)):
        fv.build_store(source, tmp_path / "store", holdout=HOLDOUT, games=None)
    assert not (tmp_path / "store/store.json").exists()


def test_each_net_shows_its_share_once_and_h_is_part_of_a(bank: Bank) -> None:
    shown: dict[str, set[tuple[int, int]]] = {}
    for net in ("H1", "A1"):
        rows: list[tuple[int, int]] = []
        for k in range(1, WINDOWS + 1):
            with np.load(bank.window(net, k).parent / "train/extra.npz") as z:
                rows += zip(z["gen"].tolist(), z["row"].tolist(), strict=True)
                assert set(z["gen"].tolist()) == {START + k - 1, START + k}
        assert len(rows) == len(set(rows))
        shown[net] = set(rows)
    assert shown["H1"] < shown["A1"]
    metas = {g: bank.fv.metas_of(bank.inputs / f"fast/gen_{g:04d}/shards")[0][1] for g in range(START, START + WINDOWS + 1)}
    for g in range(START + 1, START + WINDOWS):                 # generations whose both windows are in the test: all fast moves in A, one a stored row in H
        m = metas[g]
        assert sum(h == g for h, _ in shown["A1"]) == m["key"].size
        _, first = np.unique(m["key"], return_index=True)
        assert sum(h == g for h, _ in shown["H1"]) == np.minimum(m["stored_of_game"], m["fast_of_game"])[first].sum()
        for key in np.unique(m["key"]):
            of_game = [i for h, i in shown["H1"] if h == g and m["key"][i] == key]
            assert len(of_game) == min(m["stored_of_game"][m["key"] == key][0], m["fast_of_game"][m["key"] == key][0])


def test_the_reading_refuses_other_rows_than_planned(bank: Bank) -> None:
    fast = json.loads((bank.inputs / "fast.json").read_text())
    r: dict[str, Any]
    c: dict[str, Any]
    r, c = (json.loads(bank.window(n, 2).read_text()) for n in ("H1", "C1"))
    faults = bank.fv.record_faults(bank.plan(), fast, "H1", r, c, first=False)
    assert faults == []
    for change, says in (
            ({"extra_rows": r["extra_rows"] - 1, "value_rows": r["value_rows"] - 1}, "not the planned extra rows"), ({"extra_ids_sha256": "0"}, "not the planned extra rows"),
            ({"policy_rows": r["policy_rows"] + r["extra_rows"]}, "other policy rows"), ({"value_rows": r["own_rows"]}, "other value rows"), ({"updates": 1}, "other updates"),
            ({"own_order_sha256": "0"}, "other stored rows"), ({"own_coins_sha256": "0"}, "other mirror coins"), ({"holdout_presented": 1}, "a held-out row was shown"),
            ({"optimizer_continued": False}, "the optimizer was not carried"), ({"realised_w_wdl": 0.5}, "another value weight"),
            ({"code": {**r["code"], "sha": "0"}}, "another code")):
        found = bank.fv.record_faults(bank.plan(), fast, "H1", {**r, **change}, c, first=False)
        assert len(found) == 1
        assert says in found[0]
    r["code"] = c["code"] = {**r["code"], "dirty": True}
    assert bank.fv.record_faults(bank.plan(), fast, "H1", r, c, first=False) == []           # a proof run
    assert "the code had changes" in bank.fv.record_faults({**bank.plan(), **bank.fv.REGISTERED}, fast, "H1", r, c, first=False)[0]


# ---------------------------------------------------------------- the switch: what the extra rows do, and what they leave alone

def test_without_extra_rows_it_is_the_loops_own_phase_bit_for_bit(bank: Bank) -> None:
    line = json.loads((bank.inputs / "line_next.json").read_text())["values"]
    cell = json.loads((bank.run / "cells/L.json").read_text())
    assert len(line) > 100
    assert cell["values"] == line
    assert json.loads((bank.run / "cells/H1a.json").read_text())["values"] != json.loads((bank.run / "cells/C1a.json").read_text())["values"]


def test_policy_rows_updates_order_and_coins_are_the_controls(bank: Bank) -> None:
    for k in range(1, WINDOWS + 1):
        c, h, a = (json.loads(bank.window(n, k).read_text()) for n in ("C1", "H1", "A1"))
        assert c["extra_rows"] == 0 < h["extra_rows"] < a["extra_rows"]
        for r in (c, h, a):
            assert r["policy_rows"] == c["own_rows"]
            assert r["value_rows"] == c["own_rows"] + r["extra_rows"]
            assert (r["updates"], r["own_order_sha256"], r["own_coins_sha256"]) == (c["updates"], c["own_order_sha256"], c["own_coins_sha256"])
            assert r["holdout_presented"] == 0
        if k == 1:
            assert h["first_update"]["policy_loss"] == pytest.approx(c["first_update"]["policy_loss"], rel=1e-5)
            assert a["first_update"]["policy_loss"] == pytest.approx(c["first_update"]["policy_loss"], rel=1e-5)
            assert h["first_update"]["value_loss"] != pytest.approx(c["first_update"]["value_loss"], rel=1e-5)
            assert h["first_update"]["rows"] == sum(h["rows_an_update"]) > c["first_update"]["rows"]


def _one(bank: Bank, arm: str, folder: str, **settings: Any) -> dict[str, np.ndarray]:
    """The first window of a net, with other settings; its weights."""
    import torch

    fv, to = bank.fv, bank.root / folder
    old = fv.settings_of
    fv.settings_of = lambda *a: dataclasses.replace(old(*a), **settings)
    try:
        assert fv.learn(to, bank.inputs, bank.plan(), arm, 11, "cpu", 1, bank.run) == 0
    finally:
        fv.settings_of = old
    model = torch.load(to / f"gen_{START + 1:04d}/train/model.pt", map_location="cpu", weights_only=False)["model"]
    return {k: v.double().numpy() for k, v in model.items() if v.is_floating_point()}


def _apart(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    """The largest difference outside the value head."""
    return max(float(np.abs(a[k] - b[k]).max()) for k in a if not k.startswith("value_wdl"))


def test_the_extra_rows_reach_the_net_through_the_value_loss_alone(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    """With next to no weight on the value loss, the net with every fast move beside its rows learns what the control learns, in a short last batch too. With the plain batch
    size in place of RowsAStep it does not: that would multiply the policy's gradient by up to 3.5. With the line's weight it learns something else."""
    control, none = _one(bank, "C", "c0", w_wdl=1e-9), _one(bank, "C", "c1")
    same = _apart(_one(bank, "A", "a0", w_wdl=1e-9), control)
    taught = _apart(_one(bank, "A", "a1"), none)
    monkeypatch.setattr(bank.fv.RowsAStep, "__float__", lambda self: float(int(self)))
    plain = _apart(_one(bank, "A", "a2", w_wdl=1e-9), control)
    assert same < 1e-5
    assert min(taught, plain) > 20 * same
    assert min(taught, plain) > 1e-4


def test_a_games_rows_weigh_one_over_the_root_of_all_that_the_test_shows_of_it(bank: Bank, trained: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """1 / sqrt(stored and extra rows of the game), mean 1 over all value rows, on the very rows that the trainer gets."""
    from chess_anti_engine.replay.shard import open_shard_arrays
    from chess_anti_engine.train.trainer import Trainer

    seen: list[dict[str, np.ndarray]] = []
    real = Trainer.train_steps

    def watch(self: Any, buf: Any, **k: Any) -> Any:
        serve = buf.sample_batch_arrays
        buf.sample_batch_arrays = lambda n: seen.append(serve(n)) or seen[-1]
        try:
            return real(self, buf, **k)
        finally:
            del buf.sample_batch_arrays
    monkeypatch.setattr(Trainer, "train_steps", watch)
    _one(bank, "A", "weights")
    g = START + 1
    assert sum(b["x"].shape[0] for b in seen) == json.loads(bank.window("A1", 1).read_text())["value_rows"]
    rows = {f: np.concatenate([np.asarray(b[f]) for b in seen]) for f in ("x", "has_policy", "policy_target", "value_row_weight", "wdl_target")}
    want: dict[bytes, float] = {}
    for h in (g - 1, g):
        counts, at = {}, 0
        fast, lines = _expected(trained, h), [json.loads(x) for x in (_collect(trained, h) / "games.jsonl").read_text().splitlines()]
        for i, line in enumerate(lines):
            counts[i] = line["rows"] + sum(j == i for j, _ in fast)
        want.update({row["x"].tobytes(): 1 / math.sqrt(counts[i]) for (i, _), row in fast.items()})
        with open_shard_arrays(_collect(trained, h) / "shards/shard_00000.zarr", lazy=True) as (arrs, _):
            x = np.asarray(arrs["x"])
        for i, line in enumerate(lines):
            if not _held(line["game_id"]):                      # the first game of every generation has the same positions
                want.update({x[r].tobytes(): 1 / math.sqrt(counts[i]) for r in range(at, at + line["rows"])})
            at += line["rows"]
    raw = np.asarray([want[x.tobytes()] for x in rows["x"]])     # as they come from the sampler, before the coins fall
    scale = rows["value_row_weight"] / raw
    assert rows["value_row_weight"].mean() == pytest.approx(1.0, abs=1e-5)
    assert np.ptp(scale) < 1e-4 * scale.mean()
    fast = rows["has_policy"] == 0
    assert 0 < fast.sum() < fast.size
    assert not rows["policy_target"][fast].any()


@pytest.mark.parametrize(("fault", "says"), [("policy", "carries a policy"), ("not counted", "would not count for the value"), ("field", "has no \\['has_policy'\\]"),
                                             ("store", "is not the sealed store"), ("held", "fast moves of a held-out game"), ("fewer", "not those of fast.json")])
def test_a_fast_row_that_is_not_value_only_is_refused(bank: Bank, monkeypatch: pytest.MonkeyPatch, fault: str, says: str) -> None:
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.simple_rl import learn as step
    from chess_anti_engine.simple_rl.common import sha256_tree

    real, declare = collect.gather_rows, collect._shard_declaration

    def gather(groups: Any, **k: Any) -> Any:
        out = real(groups, **k)
        if "/fast/" in str(groups[0][0][0]) and fault in ("policy", "not counted"):
            out[0][{"policy": "has_policy", "not counted": "is_network_turn"}[fault]][-1] = fault != "not counted"
        return out

    def declared(shard: Path, keys: Any) -> Any:
        out = declare(shard, keys)
        if fault == "field" and "/fast/" in str(shard):
            del out["fields"]["has_policy"]
        return out
    monkeypatch.setattr(collect, "gather_rows", gather)
    monkeypatch.setattr(collect, "_shard_declaration", declared)
    shards = bank.inputs / f"fast/gen_{START + 1:04d}/shards"
    meta = shards / "shard_00000.meta.npz"
    if fault in ("store", "held", "fewer"):
        with np.load(meta) as z:
            small: dict[str, Any] = {k: z[k] for k in z.files}
        if fault == "held":
            small["game_id"][0] = next(i for i in range(10**6) if _held(i))
        else:
            small["rank"][:] += 2 * (fault == "fewer")
        small["more"] = np.ones(1)
        np.savez(meta, **small)
        if fault != "store":
            _edit(bank.inputs / "fast.json", lambda f: f["stores"].update({f"gen_{START + 1:04d}": sha256_tree(shards)}))
    assert step.holdout_mask({"game_id": np.asarray([next(i for i in range(10**6) if _held(i))])}, HOLDOUT).all()
    with pytest.raises(SystemExit, match=says):
        _one(bank, "A", "fault")
    assert not (bank.root / f"fault/gen_{START + 1:04d}/window.json").exists()


def test_a_training_that_breaks_off_goes_on_to_the_same_net(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    """Broken off after the last update of a window, before the net is written: the window is trained again, from the net before it, and everything comes out as before."""
    from chess_anti_engine.simple_rl import learn as step

    whole = {k: json.loads(bank.window("H1", k).read_text()) for k in range(1, WINDOWS + 1)}
    shutil.rmtree(bank.run / "nets/H1")
    real = step.seal_weight_average

    def full(*a: Any, **k: Any) -> Any:
        if k["generation"] == START + 2:
            raise OSError("no space left on the device")
        return real(*a, **k)
    monkeypatch.setattr(step, "seal_weight_average", full)
    with pytest.raises(OSError, match="no space left"):
        bank.give("net", "--net", "H1")
    assert bank.window("H1", 1).exists()
    assert not bank.window("H1", 2).exists()
    monkeypatch.setattr(step, "seal_weight_average", real)
    (bank.root / "STOP").touch()
    assert bank.give("net", "--net", "H1") == 9
    (bank.root / "STOP").unlink()
    assert bank.give("net", "--net", "H1") == 0
    for k, r in whole.items():
        now = json.loads(bank.window("H1", k).read_text())
        assert {x: v for x, v in now.items() if x != "seconds"} == {x: v for x, v in r.items() if x != "seconds"}
    left = sorted(str(p.relative_to(bank.run / "nets/H1")) for p in (bank.run / "nets/H1").glob("gen_*/train/model*.pt") if not p.parent.is_symlink())
    assert left == ["gen_0003/train/model_avg.pt", "gen_0005/train/model.pt", "gen_0005/train/model_avg.pt"]
    assert sorted(p.name for p in (bank.inputs / "start").iterdir()) == sorted(bank.fv.SOURCES)       # the start is only read


# ---------------------------------------------------------------- price, bars and memory

def _clock(bank: Bank, h: float, a: float) -> dict[str, Any]:
    """The bank with another clock: the updates of H and A take so many more seconds. What loading took in the cells must not count."""
    for arm, more in (("C", 0.0), ("H", h), ("A", a)):
        for x in "ab":
            _edit(bank.run / f"cells/{arm}1{x}.json", lambda r, more=more: r["seconds"].update(updates=40.0 + more, extra=1000.0 + 100 * more))
    (bank.run / "clock.json").unlink()
    assert bank.give("clock") == 0
    return json.loads((bank.run / "clock.json").read_text())


def test_price_and_bar_by_hand(bank: Bank) -> None:
    """A generation of 230 s that takes 9.2 s longer is a ratio of 1.04. At A-2175 the line has then played 1,200 / 1.04 generations in place of 1,200. Of the cells only the
    updates count; a row that is shown costs 57 microseconds to load, whatever else the store holds, and 0.11 ms / 6 to encode."""
    clock = _clock(bank, 9.2, 27.4)
    windows = json.loads((bank.inputs / "fast.json").read_text())["windows"]
    for arm, more in (("H", 9.2), ("A", 27.4)):
        x, rows = clock["arms"][arm], np.mean([w["rows"] for w in windows[arm].values()])
        assert rows > 0
        assert x["of_it_loading"] == pytest.approx(57e-6 * rows)
        assert x["of_it_making"] == pytest.approx(0.11e-3 / 6 * rows)
        assert x["extra_seconds"] == pytest.approx(more + (57e-6 + 0.11e-3 / 6) * rows)
    x = clock["arms"]["H"]
    ratio = 1 + x["extra_seconds"] / 230
    want = 2 * 189 * math.log(2175 / (975 + 1200 / ratio))
    assert x["price"] == pytest.approx(want)
    assert x["price"] == pytest.approx(8.1, abs=0.1)
    assert x["bar"] == pytest.approx(0.8 * (20 + want))
    assert bank.fv.price(1.0, bank.fv.REGISTERED["rule"]) == 0


def test_a_net_that_costs_nothing_measurable_still_pays_for_its_rows(bank: Bank) -> None:
    x = _clock(bank, -3.0, -3.0)["arms"]
    assert x["H"]["extra_seconds"] == x["H"]["of_it_making"] + x["H"]["of_it_loading"] > x["H"]["of_it_loading"] > 0
    assert x["A"]["bar"] > x["H"]["bar"] > 16


def test_twins_that_are_more_than_five_percent_apart_get_a_third_cell(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    """Up to 5 % the mean of the two counts. Beyond it that net alone gets one more cell, and the middle of the three counts, however far apart they are."""
    def seconds(cell: str, s: float) -> None:
        _edit(bank.run / f"cells/{cell}.json", lambda r: r["seconds"].update(updates=s))

    (bank.run / "clock.json").unlink()
    seconds("H1b", 41.9)
    assert bank.read()["next"] == "clock"
    assert bank.give("clock") == 0
    clock = json.loads((bank.run / "clock.json").read_text())
    assert (clock["updates_seconds_by_cell"]["H"], clock["updates_seconds"]["H"]) == ([40.0, 41.9], pytest.approx(40.95))
    capsys.readouterr()
    bank.read()
    assert "seconds of the updates, cell by cell: A 40.0, 40.0; C 40.0, 40.0; H 40.0, 41.9" in capsys.readouterr().out
    (bank.run / "clock.json").unlink()
    seconds("H1b", 42.1)
    assert bank.read()["next"] == "cell H1c"
    assert bank.give("cell", "--cell", "H1c") == 0
    seconds("H1c", 55.0)
    assert bank.read()["next"] == "clock"
    assert bank.give("clock") == 0
    clock = json.loads((bank.run / "clock.json").read_text())
    assert (clock["updates_seconds_by_cell"]["H"], clock["updates_seconds"]) == ([40.0, 42.1, 55.0], {"C": 40.0, "H": 42.1, "A": 40.0})
    assert clock["problems"] == []
    assert bank.read()["next"] == "games H1"


def test_a_training_that_is_through_is_not_begun_again(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bank.fv, "card_free", lambda: 20_000)
    monkeypatch.setattr(bank.fv.subprocess, "run", lambda *_, **__: pytest.fail("something was started"))
    assert bank.give("train", "--nets", "C1,H1,A1", "--device", "cuda") == 0


def test_a_game_without_a_result_gives_no_rows(bank: Bank) -> None:
    for g in range(START, START + WINDOWS + 1):
        store = bank.inputs / f"fast/gen_{g:04d}"
        assert json.loads((store / "store.json").read_text())["left_out_unresolved_games"] == 1
        ids = np.concatenate([m["game_id"] for _, m in bank.fv.metas_of(store / "shards")])
        assert 1000 * g + 900 not in ids
    with pytest.raises(SystemExit, match="teaches no value"):
        bank.fv.result_for_mover("*", True)


def test_which_nets_train_at_once(fv: Any) -> None:
    """5 % over what each was seen to take, 1,024 MiB of context for each trainer and 2,048 MiB for the desktop must fit. If they do not, the largest net trains by itself."""
    peaks = {"C1": 4000, "H1": 6000, "A1": 10_000}
    assert fv.groups(["C1", "H1", "A1"], peaks, 21_000 + 3 * 1024 + 2048) == [{"C1": 4200, "H1": 6300, "A1": 10_500}]
    apart = fv.groups(["C1", "H1", "A1"], peaks, 20_999 + 3 * 1024 + 2048)
    assert [list(x) for x in apart] == [["C1", "H1"], ["A1"]]
    assert apart[1] == {"A1": 15_000}                           # what room there is, up to one and a half times
    assert sum(apart[0].values()) + 2 * 1024 + 2048 <= 20_999 + 3 * 1024 + 2048
    assert [list(x) for x in fv.groups(["C1", "H1", "A1"], peaks, 13_600)] == [["C1"], ["H1"], ["A1"]]
    assert fv.groups(["C1", "H1", "A1"], peaks, None) == [{"C1": 6000, "H1": 9000, "A1": 15_000}]
    assert fv.groups(["A1"], peaks, 5) == [{"A1": 10_500}]


# ---------------------------------------------------------------- the words

def _second(bank: Bank, arm: str) -> None:
    """The second seed's nets under made-up names: the first seed's, with the seed's number in their records. What they learn is of no matter here."""
    for net in ("C", arm):
        to = shutil.copytree(bank.run / f"nets/{net}1", bank.run / f"nets/{net}2", symlinks=True)
        for f in to.glob("gen_*/window.json"):
            _edit(f, lambda r: r.update(seed=12))
    assert bank.give("score", "--seed", 2) == 0


@pytest.mark.parametrize(("h", "a", "arm", "second", "word"), [
    (4, 0, "H", 4, "PAYS"), (2, 0, "H", 0, "NO LARGE JUMP SEEN, RATE UNREAD"), (0, 6, "A", 4, "PAYS"), (0, 0, None, None, "NO LARGE JUMP SEEN, RATE UNREAD")])
def test_the_words(bank: Bank, h: int, a: int, arm: str | None, second: int | None, word: str) -> None:
    """Of 20 pairs, h won by H and a by A, the rest split: 2 pairs are +35 Elo, 4 are +70, 6 are +108. With these prices the bars are 22.5 and 34.4. The better arm against its bar, and
    only that one, gets the second seed, and the mean of its two leads decides."""
    bars = {k: x["bar"] for k, x in _clock(bank, 9.2, 27.4)["arms"].items()}
    assert bars == {"H": pytest.approx(22.6, abs=0.3), "A": pytest.approx(34.7, abs=0.5)}
    assert bank.read()["next"] == "games H1"
    bank.play("H1", h)
    assert bank.read()["next"] == "games A1"
    bank.play("A1", a)
    got = bank.read()
    if arm is None:
        assert (got["word"], got["next"]) == (word, None)
        return
    assert (got["word"], got["next"]) == (None, f"train C2,{arm}2")
    _second(bank, arm)
    assert bank.read()["next"] == f"games {arm}2"
    assert second is not None
    bank.play(f"{arm}2", second)
    got = bank.read()
    leads = [got["leads"][f"{arm}{s}"]["elo"] for s in "12"]
    assert got["mean_lead"]["elo"] == pytest.approx(sum(leads) / 2)
    assert (got["word"], got["next"]) == (word, None)
    assert (got["mean_lead"]["elo"] >= bars[arm]) == (word == "PAYS")


def test_the_second_seed_is_played_from_twelve_below_the_bar_on(bank: Bank, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _clock(bank, 9.2, 27.4)["arms"]
    bank.play("H1", 0)
    bank.play("A1", 0)
    real = bank.fv.recount
    for below, word in ((11.9, None), (12.1, "NO LARGE JUMP SEEN, RATE UNREAD")):
        def recount(run: Any, inputs: Any, plan: Any, name: str, *more: Any, below: float = below) -> Any:
            return {**real(run, inputs, plan, name, *more), "elo": clock[name[0]]["bar"] - (below if name == "H1" else 40)}
        monkeypatch.setattr(bank.fv, "recount", recount)
        assert bank.read()["word"] == word


def test_k_is_trained_only_when_asked_for_and_tells_new_positions_from_a_larger_batch(bank: Bank) -> None:
    _clock(bank, 9.2, 27.4)
    bank.play("H1", 5)
    bank.play("A1", 0)
    _second(bank, "H")
    bank.play("H2", 5)
    assert (bank.read()["word"], bank.read()["next"]) == ("PAYS", None)
    (bank.run / "K-ASKED").touch()
    assert bank.read()["next"] == "train K1"
    assert bank.give("train", "--nets", "K1") == 0
    c, h, k = (json.loads(bank.window(n, 2).read_text()) for n in ("C1", "H1", "K1"))
    assert k["policy_rows"] == c["own_rows"]
    assert k["value_rows"] == c["own_rows"] + k["extra_rows"]
    assert k["own_rows"] * 0.3 < k["extra_rows"] < k["own_rows"] * 0.7      # each stored row once more over its two windows
    assert h["extra_rows"] <= k["extra_rows"]
    with np.load(bank.window("K1", 2).parent / "train/extra.npz") as x, np.load(bank.window("K1", 2).parent / "train/presented.npz") as own:
        assert set(zip(x["gen"].tolist(), x["row"].tolist(), strict=True)) < set(zip(own["gen"].tolist(), own["row"].tolist(), strict=True))
    assert bank.read()["next"] == "games K1"
    shutil.copytree(bank.root, bank.root.with_name("other"), symlinks=True)
    bank.play("K1", 4, arm="H")
    assert (bank.read()["word"], bank.read()["k"]) == ("PAYS", "THE NEW POSITIONS")
    other = Bank(bank.fv, bank.root.with_name("other"))
    other.play("K1", 1, arm="H")
    assert (other.read()["word"], other.read()["k"]) == ("PAYS", "THE LARGER VALUE BATCH IS ENOUGH")


def test_k_says_nothing_about_a(bank: Bank) -> None:
    """K has H's number of extra rows. When A has paid, it is not trained, asked for or not."""
    _clock(bank, 9.2, 27.4)
    bank.play("H1", 0)
    bank.play("A1", 6)
    _second(bank, "A")
    bank.play("A2", 6)
    (bank.run / "K-ASKED").touch()
    got = bank.read()
    assert (got["word"], got["arm"], got["next"]) == ("PAYS", "A", None)
    assert "k" not in got


def _cell(name: str, **change: Any) -> Callable[[Bank], None]:
    return lambda b: _edit(b.run / f"cells/{name}.json", lambda r: r.update(change))


def _net(name: str, k: int, **change: Any) -> Callable[[Bank], None]:
    return lambda b: _edit(b.window(name, k), lambda r: r.update(change))


def _row(name: str, **change: Any) -> Callable[[Bank], None]:
    return lambda b: _edit(b.run / f"games/{name}/try_01/match.jsonl", lambda r: r.update(change))


def _other_third(b: Bank) -> None:
    _edit(b.run / "cells/H1b.json", lambda r: r["seconds"].update(updates=50.0))
    shutil.copyfile(b.run / "cells/H1a.json", b.run / "cells/H1c.json")
    _edit(b.run / "cells/H1c.json", lambda r: r.update(values={}))


def _again(b: Bank) -> None:
    (b.run / "clock.json").unlink()
    assert b.give("clock") == 0


FAULTS: dict[str, tuple[Callable[[Bank], None], bool, str]] = {        # planted where, the clock given anew, what the reading says
    "the line's own values do not come out": (_cell("L", values={}), True, "are not the line's own"),
    "a twin differs": (_cell("A1b", values={}), True, "cell A1b: another net than its twin"),
    "a third cell differs": (_other_third, True, "cell H1c: another net than its twin"),
    "a policy loss 0.2 % apart": (lambda b: _edit(b.run / "cells/H1a.json", lambda r: r["first_update"].update(policy_loss=1.002 * r["first_update"]["policy_loss"])), True,
                                  "rows without a policy count for it"),
    "an edited clock": (lambda b: _edit(b.run / "clock.json", lambda r: r["arms"]["H"].update(bar=1.0)), False, "clock.json does not follow"),
    "other rows after the clock": (lambda b: _edit(b.inputs / "fast.json", lambda r: r.update(more=1)), False, "clock.json does not follow"),
    "beside the others another net": (_net("A1", 1, values={}), False, "beside the others, the first window gave another net than alone"),
    "a policy row too many": (_net("A1", 3, policy_rows=1), False, "A1, generation 5: the trainer counted other policy rows"),
    "other mirror coins": (_net("H1", 2, own_coins_sha256="0"), False, "H1, generation 4: other mirror coins"),
    "another seed": (_net("H1", 2, seed=12), False, "H1: the window of generation 4 is another net's"),
    "another match seed": (_row("H1", seed=1), False, "the match H1: match: seed"),
    "a result without its games": (_row("H1", score=0.9), False, "the match H1: match: score"),
    "a match against another net": (_row("A1", reference_sha256="0"), False, "the match A1: match: nets"),
    "a price that came after the match": (lambda b: _edit(b.run / "games/A1/try_01/command.json", lambda r: r.update(clock_sha256="0")), False, "not those that were sealed before the match"),
    "two results": (lambda b: shutil.copytree(b.run / "games/H1/try_01", b.run / "games/H1/try_02") and None, False, "2 tries with a result"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_every_fault_makes_the_run_invalid(bank: Bank, name: str) -> None:
    plant, clock_again, says = FAULTS[name]
    bank.play("H1", 4)
    bank.play("A1", 4)
    assert bank.read()["problems"] == []
    plant(bank)
    if clock_again:
        _again(bank)
    got = bank.read()
    assert got["word"] == "INVALID"
    assert says in " ".join(got["problems"])
    assert "leads" not in got
    assert "clock" not in got


def test_tries_that_failed_count_and_those_laid_aside_do_not(bank: Bank, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("aside_01", "aside_02", "aside_03"):
        (bank.run / "games/H1" / name).mkdir(parents=True)
        (bank.run / "games/H1" / name / "why.json").write_text(json.dumps({"why": "beside another job"}))
    bank.fv.bn.play_match = lambda *_: 1                        # it ends by itself, and the tool alone has to remember that
    assert bank.give("games", "--syzygy", "tb", "--name", "H1") == 1
    assert (bank.run / "games/H1/try_04/failed.json").exists()
    got = bank.read()
    assert (got["next"], got["begun_anew"]) == ("games H1", ["beside another job"] * 3)
    bank.fv.bn.play_match = lambda *_: 8                        # the gate refuses before a game: no try
    assert bank.give("games", "--syzygy", "tb", "--name", "H1") == 8
    assert bank.read()["next"] == "games H1"
    bank.fv.bn.play_match = lambda *_: 0                        # an end without a result is a failure too
    assert bank.give("games", "--syzygy", "tb", "--name", "H1") == 1
    assert bank.read()["word"] == "INVALID"
    assert "2 failed by themselves" in capsys.readouterr().out


def test_no_match_out_of_turn_and_none_with_another_net(bank: Bank) -> None:
    with pytest.raises(SystemExit, match="the match A1 is not due, but: games H1"):
        bank.give("games", "--syzygy", "tb", "--name", "A1")
    net = bank.window("H1", WINDOWS).parent / "train/model_avg.pt"
    net.write_bytes(net.read_bytes() + b"x")
    with pytest.raises(SystemExit, match="is not the net that was sealed"):
        bank.give("games", "--syzygy", "tb", "--name", "H1")


# ---------------------------------------------------------------- plan, openings, settings, record

def test_the_plan_takes_the_lines_files_and_refuses_others(bank: Bank, trained: Path, tmp_path: Path) -> None:
    fv, plan = bank.fv, bank.plan()
    assert fv.core(plan) == json.loads((trained / "core.json").read_text())
    sources = json.loads((bank.inputs / "sources.json").read_text())
    assert {x["played_in"] for x in sources.values()} == {"AA-01-x"}                         # not the later link's copy of the small files
    assert all(Path(x["collect"]).is_relative_to(trained / "bank/inputs/line") for x in sources.values())       # copies: the line may let go of its rows
    assert sorted(map(int, sources)) == list(range(START, max(UNSEEN) + 1))
    book = [json.loads(x)["line"].split(" | ")[1] for x in (trained / "book.jsonl").read_text().splitlines()]
    for seed, first in (("1", 0), ("2", 30)):
        import chess.pgn

        with (bank.inputs / f"seed{seed}/openings.pgn").open() as f:
            games = [" ".join(m.uci() for m in g.mainline_moves()) for g in iter(lambda: chess.pgn.read_game(f), None)]
        assert games == book[first:first + 20]
    core = json.loads((trained / "core.json").read_text())
    (tmp_path / "core.json").write_text(json.dumps({**core, "settings_sha256": "0"}))
    other = Bank(fv, tmp_path / "other")
    other.root.mkdir()
    archive = shutil.copytree(trained / "archive", tmp_path / "archive")
    given = ("--links", trained / "links", "--names", "AA,BB", "--book", trained / "book.jsonl", "--panel", trained / "panel.json", "--archive", archive, "--plan-core")
    with pytest.raises(SystemExit, match="settings are not the registered ones"):
        other.give("plan", *given, tmp_path / "core.json")
    shutil.copyfile(archive / f"AA-01-x/A-{START + 1}.tar", archive / f"AA-01-x/A-{START}.tar")
    with pytest.raises(SystemExit, match=f"model.pt of generation {START} is not the file"):
        other.give("plan", *given, trained / "core.json")
    assert not other.inputs.exists()


def test_a_changed_input_is_refused(bank: Bank) -> None:
    (bank.inputs / "seed1/openings.pgn").write_text("")
    with pytest.raises(SystemExit, match="not the files of plan"):
        bank.give("net", "--net", "H1")


def test_the_match_command_has_the_panels_settings_and_our_names(bank: Bank) -> None:
    cmd = bank.fv.command(bank.plan(), bank.inputs, ROOT, Path("d"), "A2", ("A2", "C2"), (Path("a.pt"), Path("c.pt")), "cuda", "tb")
    flag = dict(pairwise(cmd))
    assert bank.fv.bn.panel_differences(cmd, PANEL) == []
    assert (flag["--candidate"], flag["--reference"], flag["--pgn-candidate-name"], flag["--pgn-reference-name"]) == ("a.pt", "c.pt", "A2", "C2")
    assert flag["--openings"] == str(bank.inputs / "seed2/openings.pgn")
    assert bank.give("settings", "--syzygy", "tb") == 0
    assert bank.give("settings", "--syzygy", "other") == 1


def test_the_losses_are_those_of_unseen_games_and_decide_nothing(bank: Bank) -> None:
    got = bank.read()["losses"]
    with np.load(bank.run / "scores/seed1/losses.npz") as z:
        x = {k: z[k] for k in z.files}
    assert set(x["generation"].tolist()) == set(UNSEEN)
    for g in UNSEEN:
        assert np.unique(x["game"][x["generation"] == g]).size == 6                          # negative keys: a game played again is a game of its own
        only = json.loads((bank.inputs / f"fast/unseen_{g:04d}/store.json").read_text())["only_games"]
        assert set(x["game"][x["generation"] == g].tolist()) == set(only)
    d = x["A1_value"] - x["C1_value"]
    assert got["A1"]["value, all moves"]["minus_control"] == pytest.approx(d.mean())
    assert got["A1"]["value, stored moves"]["rows"] == x["stored"].sum() < d.size
    assert (x["A1_policy"][~x["stored"]] == 0).all()


def test_the_record_says_what_the_tool_does(fv: Any) -> None:
    text = re.sub(r"\s+", " ", RECORD.read_text())
    plan, rule = fv.REGISTERED, fv.REGISTERED["rule"]
    assert "fv_tool.py read --inputs I --run R --out R/decision.json" in text
    for says in (f"generations {plan['start'] + 1} to {plan['start'] + plan['windows']}", f"seeds {plan['seeds']['1']} and {plan['seeds']['2']}", "lines 1 to 400", "lines 2,001 to 2,400",
                 "0.8 × (20 + P)", "at most 12 below", f"{plan['match']['pairs']} pairs", f"{plan['match']['sims']} searches", "PAYS", "NO LARGE JUMP SEEN, RATE UNREAD", "INVALID"):
        assert says in text, says
    assert (rule["smallest"], rule["shown"], rule["second_seed_within"], rule["generation_s"], rule["growth"]) == (20, 0.8, 12, 230, 189)
    assert plan["lines"] == {"1": [1, 400], "2": [2001, 2400]}
    assert (rule["loading_s"], rule["twins_within"]) == (57e-6, 1.05)
    for says in ("57 µs for each row shown", "up to 5% apart", "the middle one of the three counts", "after the fifth time"):
        assert says in text, says
    for name, seconds in (("H", 10.0), ("A", 30.0)):            # the record's table: its clock is the design's estimate
        p = fv.price(1 + seconds / rule["generation_s"], rule)
        assert f"| {name} | {seconds} s | {p:.1f} | {rule['shown'] * (rule['smallest'] + p):+.1f} |" in text
    assert hashlib.sha256(FILES["bn_tool"].read_bytes()).hexdigest() == fv.BN_SHA256
