"""Group T (docs/experiments/2026-12-23-taught-mistakes.md): which positions are taught, what their rows say, that every other row
loses its stored search value, the dose, and the rule with the meaning of every word."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.moves import legal_move_mask_for_encoding, move_to_index_for_encoding
from chess_anti_engine.replay.shard import load_shard_arrays, save_local_shard_arrays
from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
from chess_anti_engine.simple_rl.common import input_ref, is_holdout_game, write_manifest
from tests.test_hard_starts_extra_readings import _change, _seal
from tests.test_hard_starts_replay_record import OPENING, RECORDS, SEEDS, SLUG, WINDOWS, Run, _edit, _load, tool

__all__ = ["tool"]  # the fixture
NAME = "2026-12-23-taught-mistakes"
SOURCE = RECORDS / "source" / NAME


@pytest.fixture
def teach(tool: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    beside = RECORDS / "source" / SLUG / "hs_extra.py.txt"
    module, extra = _load("hs_teach", SOURCE / "hs_teach.py.txt"), _load("hs_extra", beside)
    assert hashlib.sha256(beside.read_bytes()).hexdigest() == module.HS_EXTRA_SHA256  # main still holds the file it borrows from
    monkeypatch.setitem(sys.modules, "hs_extra", extra)
    monkeypatch.setitem(sys.modules, "hs_tool", tool)
    return module


# --- the positions ---------------------------------------------------------------------------------------------------

def _pick(name: str, kind: str, game: int, first: str = "e2e4", played: str = "e7e5", better: str = "c7c5") -> dict[str, Any]:
    return {"id": name, "kind": kind, "line": f"{OPENING}{first} {better}", "game_id": game, "gen": 436, "ply": 1, "played": played, "better": better,
            "sf": 0.5, "loss": 0.2 if kind == "mistake" else 0.01}


def test_judging_games_and_positions_and_held_out_games_are_not_taught(teach: Any, tool: Any) -> None:
    free = [i for i in range(400) if not is_holdout_game(i, 0.05)]
    held = next(i for i in range(400) if is_holdout_game(i, 0.05))
    judges = [{"game": free[0], "line": f"{OPENING}d2d4", "better": "e7e6", "other": "g8f6"},
              {"game": 0, "line": f"{OPENING}g1f3 d7d5", "better": "d2d4", "other": "c2c4"}]
    picks = [*(_pick(f"m{i}", "mistake", i) for i in free[1:9]), *(_pick(f"s{i}", "sound", i) for i in free[9:30]),
             _pick("judging game", "mistake", free[0]), _pick("held out", "mistake", held), _pick("before", "mistake", free[31], first="d2d4"),
             _pick("after the move played", "mistake", free[32], first="d2d4 d7d5", played="g1f3", better="b1c3"),
             _pick("after the better move", "mistake", free[33], first="c2c4 d7d5", played="b1c3", better="g1f3")]
    chosen, facts = teach.choose(tool, chess, 436, [{"picks": picks}], {free[0]}, teach.barred_positions(tool, chess, judges), 0.05, teach.TEACH)
    assert {p["id"] for p in chosen if p["kind"] == "mistake"} == {f"m{i}" for i in free[1:9]}
    assert sum(p["kind"] == "sound" for p in chosen) == 3  # a quarter of eight, and one to spare
    assert (facts["judging games"], facts["held-out games"], facts["judging positions"]) == (1, 1, 3)
    assert (chosen[0]["line"], chosen[0]["sf_better"], chosen[0]["sf_played"]) == (f"{OPENING}e2e4", 0.5, 0.3)


# --- the four rows ---------------------------------------------------------------------------------------------------

def test_the_scale_is_symmetric_rises_and_is_the_records(teach: Any) -> None:
    for men in (32, 23, 22, 13, 12, 3):
        for value in (0.0006, 0.2, 0.5, 0.71, 0.9994):
            win, draw, loss = teach.result_scale(value, men)
            assert min(win, draw, loss) > 0
            assert win + draw + loss == pytest.approx(1)
            assert teach.result_scale(1 - value, men) == pytest.approx((loss, draw, win))
        assert (np.diff([teach.score(teach.result_scale(v, men)) for v in np.linspace(0.01, 0.99, 50)]) > 0).all()
    assert teach.result_scale(0.7, 23) != teach.result_scale(0.7, 22)
    assert teach.result_scale(0.7, 13) != teach.result_scale(0.7, 12)
    text = (RECORDS / f"{NAME}.md").read_text()
    for (_, a, c), row in zip(teach.SCALE, ("23 or more", "13 to 22", "12 or fewer"), strict=True):
        assert f"| {row} | {a:.3f} | {c:.3f} |" in text


def test_the_rows_give_both_moves_their_value_seen_from_the_side_to_move(teach: Any, tool: Any) -> None:
    p = {"line": f"{OPENING}e2e4", "better": "c7c5", "played": "f7f6", "reply": "d2d4", "sf_better": 0.48, "sf_played": 0.25}
    rows = teach.four_rows(tool, chess, p)
    better, played = (teach.score(teach.result_scale(v, 32)) for v in (0.48, 0.25))
    assert [teach.score(r["wdl"]) for r in rows] == pytest.approx([better, 1 - better, 1 - played, played])  # their sum is 2: no hint that the side to move is better
    assert [r["board"].turn for r in rows] == [chess.BLACK, chess.WHITE, chess.WHITE, chess.BLACK]
    assert [r["board"].peek().uci() for r in rows] == ["e2e4", "c7c5", "f7f6", "d2d4"]
    assert [r["move"] for r in rows] == ["c7c5", None, None, None]


def test_a_position_whose_reply_ends_the_game_or_reaches_a_judging_position_is_dropped(teach: Any, tool: Any) -> None:
    p = {"line": f"{OPENING}f2f3 e7e5", "better": "e2e4", "played": "g2g4", "sf_better": 0.4, "sf_played": 0.01}
    assert teach.lesson(tool, chess, p, {"pv": ["d8h4"]}, set()) is None  # mate
    four = teach.lesson(tool, chess, p, {"pv": ["b8c6", "e2e4"]}, set())
    assert four is not None
    assert teach.lesson(tool, chess, p, {"pv": ["b8c6", "e2e4"]}, {four[3]["board"].epd()}) is None


def test_a_board_is_taught_once_however_many_games_reach_it(teach: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = {"id": "a", "kind": "sound", "line": f"{OPENING}e2e4", "better": "c7c5", "played": "f7f6", "sf_better": 0.48, "sf_played": 0.47}
    found = [p, {**p, "id": "b", "kind": "mistake"}, {**p, "id": "c", "line": f"{OPENING}d2d4"}, {**p, "id": "d", "line": f"{OPENING}g1f3"},
             {**p, "id": "e", "kind": "mistake", "line": f"{OPENING}e2e4 f7f6 b1c3", "better": "b8c6", "played": "g8h6"},  # starts where b's fourth row stands
             {**p, "id": "f", "kind": "mistake", "line": f"{OPENING}a2a3"}]
    replies = {"a": "g1f3", "b": "b1c3", "c": "c2c4", "d": "e2e4", "e": "e4e5", "f": "h2h3"}
    (tmp_path / "lists").mkdir()
    (tmp_path / "lists" / "teach_436.jsonl").write_text("".join(json.dumps(q) + "\n" for q in found))
    monkeypatch.setattr(teach, "labels_of", lambda *_: {k: {"pv": [v]} for k, v in replies.items()})
    plan = {"teach": {**teach.TEACH, "mistakes_to_sound": 1}, "generations": [436], "positions": {"436": tool.sha(tmp_path / "lists" / "teach_436.jsonl")}}
    pool = teach.pool_of(tool, chess, tmp_path, plan, set())
    assert sorted(q["id"] for q in pool) == ["b", "c", "d", "f"]  # b is kept, not a, the sound move from the same position
    boards = [r["board"].epd() for q in pool for r in teach.four_rows(tool, chess, q)]
    assert len(set(boards)) == len(boards) == 16


# --- the dose --------------------------------------------------------------------------------------------------------

def test_every_position_lies_in_two_windows_five_or_six_apart_and_none_in_the_last(teach: Any) -> None:
    load = np.zeros(WINDOWS + 1, int)
    for i in range(11 * 7):
        at = teach.windows_of(i, WINDOWS, teach.TEACH)
        assert len(at) == teach.TEACH["copies"] == 2
        assert at[1] - at[0] in (5, 6)
        load[at] += 1
    assert set(load[1:WINDOWS].tolist()) == {14}
    assert load[WINDOWS] == 0


def test_presentations_are_counted_by_position_and_not_by_game_id(teach: Any) -> None:
    assert teach.refuse_overpresentation([["a", "b"], ["c"], ["a", "b", "c"], []], teach.MOST_PRESENTATIONS) == 4
    for stores, shown in (([["a"], ["a"], ["a"], []], "6"), ([["a", "b"], ["a"], []], "2, 4"), ([["a", "b"], ["a"], ["b"]], "3, 4")):  # the last generation counts once
        with pytest.raises(SystemExit, match=shown):
            teach.refuse_overpresentation(stores, teach.MOST_PRESENTATIONS)


def test_the_realised_count_adds_both_copies_of_a_row(teach: Any, tool: Any, tmp_path: Path) -> None:
    (tmp_path / "lists").mkdir()
    (tmp_path / "lists" / "pool.jsonl").write_text('{"id": "m1"}\n{"id": "s2"}\n')
    held = {1: ["book", "book", *["m1"] * 4, *["s2"] * 4], 2: ["book", *["s2"] * 4, *["m1"] * 4], 3: ["book"]}
    for k, names in held.items():
        shards = tmp_path / "mixed" / "T" / f"gen_{435 + k:04d}" / "collect" / "shards"
        shards.mkdir(parents=True)
        ply = [*range(names.count("book")), *range(len(names) - names.count("book"))]
        for part, sel in enumerate((slice(0, 3), slice(3, None))):
            np.savez(shards / f"shard_{part:05d}.meta.npz", opening_id=np.asarray(names[sel], dtype="<U13"), ply_index=np.asarray(ply[sel]))
    for r in SEEDS:
        for k, gens in ((1, (1,)), (2, (1, 2)), (3, (2, 3))):
            at = [(g, i) for g in gens for i in range(len(held[g])) if (r, k, g, i) != ("4", 2, 2, 8)]  # seed 4 misses one row once
            out = tmp_path / "run" / f"T_{r}" / "run" / f"gen_{k:04d}" / "train"
            out.mkdir(parents=True)
            np.savez(out / "presented.npz", gen=[g for g, _ in at], row=[i for _, i in at])
    got, without = teach.realised_presentations(tool, tmp_path, {"generations": [436, 437, 438]})
    assert {k: without["T_1", k] for k in (1, 2, 3)} == pytest.approx({1: 2 / 10, 2: 3 / 19, 3: 2 / 10})  # the "book" rows, which have no target
    assert without["T_4", 2] == pytest.approx(3 / 18)
    assert got == {f"T_{r}": {"4": 8} if r != "4" else {"3": 1, "4": 7} for r in SEEDS}


def test_the_share_that_the_loss_found_without_a_target_is_read_from_the_log(teach: Any) -> None:
    def warns(share: str) -> str:
        return f"value blend: {share} of the WDL target fell onto the RAW GAME OUTCOME this iteration (search_wdl_frac leaked {share}; effective label mass sf=0.0)."

    def closes(window: int) -> str:
        return json.dumps({"at": "now", "stage": "window", "arm": "T_2", "window": window, "updates": 6})

    log = "\n".join([warns("0.4709"), closes(1), warns("0.9999"), "stopped and started again", warns("0.4727"), closes(2), closes(3)])
    assert teach.logged_shares(log) == {("T_2", 1): 0.4709, ("T_2", 2): 0.4727}


def test_only_the_flags_that_carry_a_target_change(teach: Any, tool: Any) -> None:
    old, new = tool.REGISTERED["train_flags"], teach.taught_flags(tool.REGISTERED["train_flags"])

    def pairs(flags: list[str]) -> dict[str, str]:
        return {a: b for a, b in zip(flags, [*flags[1:], ""], strict=True) if a.startswith("--")}

    before, after = pairs(old), pairs(new)
    assert {k: v for k, v in after.items() if before.get(k) != v} == teach.FLAGS
    assert set(before) <= set(after)
    plan = {**tool.REGISTERED, "train_flags": new, "teach": teach.TEACH}
    assert teach.registered(tool, plan)
    assert not teach.registered(tool, {**plan, "train_flags": old})
    assert not teach.registered(tool, {**plan, "teach": {**teach.TEACH, "copies": 4}})


# --- the stores ------------------------------------------------------------------------------------------------------

def _shard(game: int, rows: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    legal = np.repeat(np.asarray(legal_move_mask_for_encoding(chess.Board(), policy_encoding="lc0_1858"))[None], rows, axis=0).astype(np.uint8)
    policy = np.zeros(legal.shape, np.float16)
    policy[:, int(np.flatnonzero(legal[0])[0])] = 1
    arrays = {"x": np.random.default_rng(game).integers(0, 2, (rows, 175, 8, 8)).astype(np.float16), "policy_target": policy,
              "wdl_target": (np.arange(rows) % 3).astype(np.int8), "priority": np.ones(rows, np.float32), "has_policy": np.ones(rows, np.uint8),
              "legal_mask": legal, "has_legal_mask": np.ones(rows, np.uint8), "search_wdl": np.full((rows, 3), (0.5, 0.25, 0.25), np.float16),
              "has_search_wdl": np.ones(rows, np.uint8), "is_network_turn": np.ones(rows, np.uint8), "has_is_network_turn": np.ones(rows, np.uint8),
              "_policy_encoding": np.asarray("lc0_1858")}
    sidecar = {"game_id": np.repeat([game, game + 1], [2, rows - 2]), "ply_index": np.arange(rows, dtype=np.int32), "opening_id": np.repeat(["o"], rows),
               "tb_policy_override": np.zeros(rows, bool), "x_hash": np.arange(rows, dtype=np.uint64)}
    return arrays, sidecar


def _collect(root: Path, generation: int = 436) -> Path:
    out = root / "source" / f"gen_{generation:04d}" / "collect"
    for k in range(2):
        arrays, sidecar = _shard(10 * (k + 1), 6)
        save_local_shard_arrays(out / "shards" / f"shard_{k:05d}.zarr", arrs=arrays, meta={"positions": 6})
        kept: dict[str, Any] = dict(sidecar)
        np.savez(out / "shards" / f"shard_{k:05d}.meta.npz", **kept)
    (out / "games.jsonl").write_text("".join(json.dumps({"game_id": g, "rows": n}) + "\n" for g, n in ((10, 2), (11, 4), (20, 2), (21, 4), (99, 0))))
    write_manifest(out, stage="collect", config={}, inputs={"checkpoint": {"sha256": "x"}}, counts={"rows": 12, "games": 5}, seeds={},
                   outputs={"shards": input_ref(out / "shards")}, extra={"generation": generation, "stats": {}})
    return out


@pytest.fixture
def collect(tmp_path: Path) -> Path:
    return _collect(tmp_path)


def _added(collect: Path, game: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """A new shard with the encoding marks of the store it joins, as the tool makes one."""
    arrays, sidecar = _shard(game, 6)
    like = load_shard_arrays(generation_shards(collect)[0], lazy=False, validate=True)[0]
    return {**arrays, **{k: v for k, v in like.items() if k.startswith("_")}}, sidecar, [{"game_id": game}, {"game_id": game + 1}]


def test_only_the_named_rows_keep_a_target_and_nothing_else_changes(teach: Any, collect: Path, tmp_path: Path) -> None:
    before = {p: p.read_bytes() for p in collect.rglob("*") if p.is_file()}
    new, side, lines = _added(collect, 70)
    targets = {(11, 3): (0.25, 0.25, 0.5), (70, 0): (1.0, 0.0, 0.0), (71, 5): (0.0, 0.5, 0.5)}
    final = tmp_path / "out" / "gen_0436" / "collect"
    m = teach.relabel(collect, final, targets, [(new, side, lines)])
    assert m["relabelled"] == {"rows_with_a_target": 3, "added_shards": 1}
    got = {}
    for k, (path, old) in enumerate(zip(generation_shards(final), [*generation_shards(collect), None], strict=True)):
        a, meta = load_shard_arrays(path, lazy=False, validate=True)[0], shard_row_meta(path)
        want, want_meta = (new, side) if old is None else (load_shard_arrays(old, lazy=False, validate=True)[0], shard_row_meta(old))
        assert all(np.array_equal(a[key], want[key]) for key in want if key not in teach.CHANGED)
        assert all(np.array_equal(meta[key], want_meta[key]) for key in want_meta)
        has = np.asarray(a.get("has_search_wdl", np.zeros(6)))
        got |= {(int(meta["game_id"][i]), int(meta["ply_index"][i])): tuple(np.asarray(a["search_wdl"])[i].tolist()) for i in np.flatnonzero(has)}
        assert ("has_search_wdl" in a) == (k != 1)  # a shard without a target stores neither field, and the trainer then reads zeros
    assert got == targets
    assert {(r["game_id"], r["rows"]) for r in map(json.loads, (final / "games.jsonl").read_text().splitlines())} == {
        (10, 2), (11, 4), (20, 2), (21, 4), (70, 2), (71, 4)}
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize(("targets", "game", "problem"), [
    ({(11, 3): (1.0, 0.0, 0.0), (11, 77): (1.0, 0.0, 0.0)}, 70, "1 rows carry a target, 2 were given"),
    ({}, 20, "game 20 has rows in two shards")])
def test_a_target_without_a_row_and_a_game_in_two_shards_are_refused(teach: Any, collect: Path, tmp_path: Path, targets: Any, game: int, problem: str) -> None:
    final = tmp_path / "out" / "gen_0436" / "collect"
    with pytest.raises(SystemExit, match=problem):
        teach.relabel(collect, final, targets, [_added(collect, game)])
    assert not (final / "manifest.json").exists()


GENERATIONS = [436, 437, 438]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_prepare_and_mix_keep_both_judging_sets_out_and_store_the_rows_as_described(teach: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two commands themselves, on three small generations. One mistake starts where the second set judges; Stockfish's reply to
    another one reaches such a position. Neither may be taught. The taught rows are read back from the finished stores."""
    import torch

    main, extra, bank = (tmp_path / n for n in ("hs", "extra", "teach"))
    free = [i for i in range(400) if not is_holdout_game(i, 0.05)]
    _jsonl(main / "inputs" / "deciding.jsonl", [{"game": free[0], "line": f"{OPENING}b2b3", "better": "d7d5", "other": "g8f6"}])
    _jsonl(extra / "inputs" / "match.jsonl", [{"game": 1, "line": f"{OPENING}g1f3 d7d5", "better": "d2d4", "other": "c2c4"}])
    torch.save({"arch": {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats", "history_rep_fix": True}}, main / "inputs" / "start.pt")
    for f in tool.FILES:
        if not (main / "inputs" / f).exists():
            (main / "inputs" / f).write_text(f)
    picks = {436: [_pick("judged position", "mistake", free[1], first="g1f3 d7d5", played="a2a3", better="b2b4"), _pick("m1", "mistake", free[2], played="f7f6"),
                   *(_pick(f"s{i}", "sound", free[3 + i], first=first, played="f7f6") for i, first in enumerate(("a2a3", "a2a4", "h2h3")))],
             437: [_pick("reply reaches it", "mistake", free[7], first="d2d4", played="d7d5", better="g8f6"), _pick("m2", "mistake", free[8], first="h2h4", played="f7f6")],
             438: [_pick(f"m{3 + i}", "mistake", free[9 + i], first=first, played="f7f6") for i, first in enumerate(("c2c4", "f2f4"))]}
    for g, of in picks.items():
        _jsonl(main / "found" / f"list_{g}.jsonl", [{"picks": of}])
        _jsonl(main / "lists" / f"starts_{g}.jsonl", [])
    plan = {**tool.REGISTERED, "generations": GENERATIONS, "holdout_frac": 0.05, "files": {f: tool.sha(main / "inputs" / f) for f in tool.FILES}}
    records = [tool.gr().source_record(_collect(tmp_path, g)) for g in GENERATIONS]
    for b in (main, extra):
        tool.write_json(b / "inputs" / "plan.json", plan)
    tool.write_json(extra / "mixed" / "O" / "sources.json", records)
    monkeypatch.setattr(sys.modules["hs_extra"], "decided", lambda *_: None)
    a = teach.argparse.Namespace(hs=str(main), extra=str(extra), bank=str(bank), pin=str(RECORDS.parents[1]), teach_core=None)
    assert teach.cmd_prepare(a) == 0
    replies = {"judged position": "a7a6", "reply reaches it": "g1f3"}
    listed = {p["id"] for g in GENERATIONS for p in tool.rows_of(bank / "lists" / f"teach_{g}.jsonl")}
    assert "judged position" not in listed      # the match set bars it, not only the deciding one
    assert "reply reaches it" in listed         # nothing but the reply shows that it leads there
    _jsonl(bank / "labels" / "part_0.jsonl", [{"id": i, "pv": [replies.get(i, "b1c3")]} for i in sorted(listed)])
    assert teach.cmd_mix(a) == 0
    pool = {p["id"]: p for p in tool.rows_of(bank / "lists" / "pool.jsonl")}
    assert {i for i in pool if i[0] == "m"} == {"m1", "m2", "m3", "m4"}
    assert len(pool) == 5  # and one sound move
    shown = dict.fromkeys(pool, 0)
    for record in json.loads((bank / "mixed" / "T" / "sources.json").read_text()):
        stores = generation_shards(Path(record["path"]))
        assert len(stores) - 2 == (record["generation"] != 438)      # nothing is taught in the last generation
        for path in stores[2:]:
            rows, side = load_shard_arrays(path, lazy=False, validate=True)[0], shard_row_meta(path)
            for k, name in enumerate(np.asarray(side["opening_id"]).tolist()):
                p, place, board = pool[name], k % 4, tool.replayed(chess, pool[name]["line"])
                assert rows["has_policy"][k] == (place == 0)
                if place == 0:
                    shown[name] += 1
                    assert np.flatnonzero(rows["policy_target"][k]).tolist() == [move_to_index_for_encoding(chess.Move.from_uci(p["better"]), board, policy_encoding="lc0_1858")]
                value = teach.score(tuple(np.asarray(rows["search_wdl"][k], np.float64).tolist()))
                assert value == pytest.approx([p["target_better"], 1 - p["target_better"], 1 - p["target_played"], p["target_played"]][place], abs=1e-3)
                assert p["target_better"] == pytest.approx(teach.score(teach.result_scale(0.5, 32)))
    assert set(shown.values()) == {2}


# --- the readings beside the rule ------------------------------------------------------------------------------------

def test_the_readings_beside_the_rule_have_their_signs_right(teach: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T rates the better move 0.20 above the other one at its own mistakes, O 0.05 below; each other reading has a number of its own."""
    bank, extra, n = tmp_path / "teach", tmp_path / "extra", 12
    deciding = [{"kind": kind, "game": i, "sf_better": 0.6, "sf_other": 0.4, "better": "b", "other": "o"} for i, kind in enumerate(["mistake"] * n + ["sound"] * n)]
    second = [{"game": i, "opening": i, "sf_better": 0.6, "sf_other": 0.3, "better": "b", "other": "o"} for i in range(n)]
    _jsonl(bank / "inputs" / "deciding.jsonl", deciding)
    _jsonl(bank / "inputs" / "match.jsonl", second)
    _jsonl(bank / "lists" / "pool.jsonl", [{"id": str(i), "kind": kind, "game_id": i, "target_better": 0.7, "target_played": 0.4 if kind == "mistake" else 0.69}
                                           for i, kind in enumerate(["mistake"] * n + ["sound"] * n)])
    known = {("deciding", i, m): v for i in range(2 * n) for m, v in (("b", 0.6), ("o", 0.4))} | {("match", i, m): v for i in range(n) for m, v in (("b", 0.6), ("o", 0.3))}
    monkeypatch.setattr(sys.modules["hs_extra"], "values", lambda *_: known)
    kinds = np.asarray(["mistake"] * n + ["sound"] * n)
    for net in (*(f"{g}_{r}" for g in "TO" for r in SEEDS), "start", "F447"):
        t, home = net[0] == "T", extra if net[0] in "OF" else bank
        margin = np.where(kinds == "mistake", 0.20 if t else -0.05, 0.02 if t else 0.01)
        (bank / "run" / "taught").mkdir(parents=True, exist_ok=True)
        np.savez(bank / "run" / "taught" / f"{net}.npz", better=0.5 + margin, other=np.full(2 * n, 0.5), policy_taught=np.full(2 * n, 1.5 if t else 1.0),
                 policy_deciding=np.full(2 * n, 0.7 if t else 0.4), policy_match=np.full(n, 0.2 if t else 0.4))
        (home / "run" / "scores").mkdir(parents=True, exist_ok=True)
        np.savez(home / "run" / "scores" / f"{net}_w12.npz", better=np.full(2 * n, 0.53 if t else 0.51), other=np.full(2 * n, 0.5), q=np.tile([-0.1, 0.1], n))
        moves = {"deciding": ["b" if t else "o"] * n + ["o" if t else "b"] * n, "match": ["b" if t else "o"] * n}
        for at in {home, bank, extra} if net == "start" else {home, bank} if net == "F447" else {home}:
            tool.write_json(at / "run" / "searched" / f"{net}.json", {"sets": {k: {"moves": {"256": v}, "better": [0.6 if t else 0.4] * n, "other": [0.5] * n} for k, v in moves.items()}})
    got = teach.beside(tool, extra, bank, {"score_windows": [12], "teach": {**teach.TEACH, "read_at": 4 * n}})
    at_own = got["margin_at_taught_mistakes"]
    assert (at_own["difference"], at_own["start"], at_own["target"]) == pytest.approx((0.25, -0.05, 0.30))
    assert teach.taken_in(at_own, 0.25)["share_of_the_way"] == pytest.approx(0.25 / 0.35)
    assert got["margin_at_taught_sounds"]["difference"] == pytest.approx(0.01)
    assert got["margin_on_one_scale"]["difference"] == pytest.approx(0.02)
    assert [got["policy_log_odds_of_the_better_move"][k]["difference"] for k in ("taught", "deciding", "match")] == pytest.approx([0.5, 0.3, -0.2])
    assert {k: v["difference"] for k, v in got["loss_of_the_chosen_move_at_256"].items()} == pytest.approx({"mistakes": -0.2, "sound moves": 0.2, "mistakes from matches": -0.3})
    assert (got["second_set_margin"]["difference"], got["second_set_order_right"]["difference"]) == pytest.approx((0.2, 1.0))


# --- the rule --------------------------------------------------------------------------------------------------------

class Pair:
    """This run's bank with five T runs, and the bank of the extra readings with the five O runs. T makes more updates."""

    def __init__(self, teach: Any, tool: Any, root: Path, gain: float, own: float = 0.10) -> None:
        self.teach, self.tool, self.bank, self.extra, self.own = teach, tool, root / "teach", root / "extra", own
        self.shown = {f"T_{r}": {"4": 8} for r in SEEDS}
        self.without = {(f"T_{r}", k): 0.71 for r in SEEDS for k in range(1, WINDOWS + 1)}
        self.runs = {"T": Run(tool, self.bank, {f"S_{r}": gain for r in SEEDS}), "O": Run(tool, self.extra, {f"P_{r}": 0.0 for r in SEEDS})}
        for (group, run), old in zip(self.runs.items(), "SP", strict=True):
            for r in SEEDS:
                (run.bank / "run" / f"{old}_{r}").rename(run.bank / "run" / f"{group}_{r}")
                for window in tool.REGISTERED["score_windows"]:
                    (run.scores / f"{old}_{r}_w{window:02d}.npz").rename(run.scores / f"{group}_{r}_w{window:02d}.npz")
            _seal(run.bank, group)
        for r in SEEDS:
            _edit(self.bank / "run" / f"T_{r}" / "arm.json", lambda a: a.update(windows=[{"updates": 400}] * WINDOWS))
            for k in range(1, WINDOWS + 1):
                self.summary(r, k, updates=400, realised_search_wdl_frac=1.0)
                _edit(self.manifest(r, k), lambda m: m.update(config={"settings": {"value_search_source": "stored_search_wdl"}}))
        group_o = {"plan_sha256": tool.sha(self.extra / "inputs" / "plan.json"), "sources_sha256": tool.sha(self.extra / "mixed" / "O" / "sources.json")}
        _edit(self.bank / "inputs" / "plan.json", lambda p: p.update(train_flags=teach.taught_flags(p["train_flags"]), teach=teach.TEACH, group_O=group_o))

        self.log()

    def log(self, **other: float) -> None:
        """The drive's log: the share of rows without a target that the loss found, for some windows another one than the rows have."""
        lines = [(f"search_wdl_frac leaked {other.get(f'{arm}_{k}', share):.4f};", json.dumps({"stage": "window", "arm": arm, "window": k})) for (arm, k), share in self.without.items()]
        (self.bank / "drive.log").write_text("\n".join(x for two in lines for x in two))

    def manifest(self, r: str, window: int) -> Path:
        return self.runs["T"].train(f"T_{r}", window) / "manifest.json"

    def summary(self, r: str, window: int, **values: Any) -> None:
        self.runs["T"].summary(f"T_{r}", window, **values)

    def score(self, **values: float) -> None:
        for r in SEEDS:
            self.runs["T"].score(f"T_{r}_w12", **values)
            _change(self.runs["T"].scores / f"T_{r}_w12.npz", net_sha256=np.asarray(f"T{r}12"))

    def serve_as_seed_one(self) -> None:
        for k in range(1, WINDOWS + 1):
            with np.load(self.runs["T"].train("T_1", k) / "presented.npz") as z:
                self.runs["T"].serve("T_2", k, z["row"])

    def read(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        at_own = {"difference": self.own, "low": self.own - 0.01, "high": self.own + 0.01, "target": 0.30, "start": -0.05, "by_run": {"P": [-0.05] * 5}}
        monkeypatch.setattr(self.teach, "beside", lambda *_: {"margin_at_taught_mistakes": at_own})
        monkeypatch.setattr(self.teach, "realised_presentations", lambda *_: (self.shown, self.without))
        self.teach.cmd_read(self.teach.argparse.Namespace(extra=str(self.extra), bank=str(self.bank)))
        return json.loads((self.bank / "run" / "decision.json").read_text())


@pytest.mark.parametrize(("gain", "own", "change", "word", "text"), [
    (0.030, 0.10, {}, "CARRIES OVER", "the registered match comes next"),
    (0.000, 0.10, {}, "DOES NOT", "No carry-over is shown, and it is smaller than the +0.010 asked for. Closed for this net size and this number of mistakes"),
    (0.006, 0.10, {}, "DOES NOT", "The margin did rise, but by less than the +0.010 asked for. Closed for this net size and this number of mistakes"),
    (0.000, 0.08, {}, "DOES NOT", "Closed at this dose only"),  # 23% of the way; the interval's upper end reaches 26%
    (0.000, 0.10, {"mistakes": 0.030, "loss": 0.008}, "HARM", "The margin alone would read CARRIES OVER"),
    (0.000, 0.10, {"mistakes": 0.030, "value": 0.008}, "HARM", "The margin alone would read CARRIES OVER"),
    (0.000, 0.10, {"mistakes": 0.000, "mean": -0.006}, "HARM", "The margin alone would read DOES NOT"),
    (0.000, 0.10, {"shrink": 0.1}, "CARRIES OVER", "Only a change of calibration"),
    (0.000, 0.10, {"mistakes": 0.030, "sound": 0.030}, "CARRIES OVER", "Only distrust of the net's own favourites"),  # every move of its own a little worse
    (0.000, 0.10, {"mistakes": 0.045, "sound": 0.015}, "CARRIES OVER", "the registered match comes next")])
def test_every_word_and_its_meaning(teach: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gain: float, own: float,
                                    change: dict[str, float], word: str, text: str) -> None:
    pair = Pair(teach, tool, tmp_path, gain, own)
    if change:
        pair.score(**change)
    got = pair.read(monkeypatch)
    assert (got["problems"], got["registered_plan"], got["verdict"]) == ([], True, word)
    assert text in got["meaning"]
    assert got["taught_rows_by_presentations"] == pair.shown
    assert got["lesson_at_its_own_positions"]["share_of_the_way"] == pytest.approx(own / 0.35)
    assert got["lesson_at_its_own_positions"]["took"] is (own >= 0.25 * 0.35)
    if not change:
        assert got["deciding"]["difference"] == pytest.approx(gain, abs=1e-9)
    if "shrink" not in change:
        assert got["by_window"]["12"]["beyond_sound_moves"]["difference"] == pytest.approx(change.get("mistakes", gain) - change.get("sound", 0.0), abs=1e-9)


def test_only_an_interval_above_zero_leads_to_the_match(teach: Any) -> None:
    shown, not_shown = {"difference": 0.004, "low": 0.001}, {"difference": 0.004, "low": -0.001}
    assert "match comes next" in teach.meaning("CARRIES OVER", shown, shown, shown, True, "")
    assert "calibration" in teach.meaning("CARRIES OVER", shown, not_shown, shown, True, "")
    assert "own favourites" in teach.meaning("CARRIES OVER", shown, shown, not_shown, True, "")
    assert teach.meaning("DOES NOT", shown, shown, shown, True, "").startswith("The margin did rise")
    assert teach.meaning("DOES NOT", not_shown, shown, shown, True, "").startswith("No carry-over is shown")


def test_the_rise_beyond_the_sound_moves_is_read_within_games(teach: Any, tool: Any, tmp_path: Path) -> None:
    """A game that lifts its mistake and its sound move alike says nothing about their difference, so it must not widen the interval."""
    n, rng = 200, np.random.default_rng(5)
    lift, own = rng.normal(0.02, 0.05, n), rng.normal(0.01, 0.004, n)
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "deciding.jsonl").write_text("".join(json.dumps({"kind": kind, "game": i}) + "\n" for kind in ("mistake", "sound") for i in range(n)))
    (tmp_path / "run" / "scores").mkdir(parents=True)
    for arm in tool.ARMS:
        gain = np.concatenate([lift + own, lift]) if arm.startswith("S") else np.zeros(2 * n)
        np.savez(tmp_path / "run" / "scores" / f"{arm}_w12.npz", better=0.5 + gain, other=np.full(2 * n, 0.5))
    got = teach.beyond_sound_moves(tool, tmp_path, {"score_windows": [12]})
    assert got["difference"] == pytest.approx(own.mean())
    assert got["half_width"] == pytest.approx(1.96 * own.std() / n**0.5, rel=0.1)


@pytest.mark.parametrize(("plant", "problem"), [
    (lambda p: (p.summary("2", 5, updates=399), _edit(p.bank / "run" / "T_2" / "arm.json", lambda a: a["windows"].__setitem__(4, {"updates": 399}))),
     "the runs of one group did not make equal updates"),
    (lambda p: p.summary("2", 5, updates=399), "T stands for S, O for P: S_2: window 5 made 399 updates, not the planned number"),
    (lambda p: p.summary("3", 7, realised_search_wdl_frac=0.0), "T_3: window 7 was not told to train on the rows' own value targets"),
    (lambda p: p.log(T_3_7=1.0), "T_3: window 7: the trainer's loss found 1.0 of the rows without a target, the rows say 0.7100"),
    (lambda p: (p.bank / "drive.log").write_text(""), "T_5: window 12: the trainer's loss found an unknown share of the rows without a target, the rows say 0.7100"),
    (lambda p: _edit(p.manifest("1", 2), lambda m: m["config"]["settings"].update(value_search_source="survivor_q")),
     "T_1: window 2 was not told to train on the rows' own value targets"),
    (lambda p: p.serve_as_seed_one(), "T stands for S, O for P: two seeds served the rows in one order"),
    (lambda p: p.shown.update(T_4={"4": 7, "6": 1}), "T_4: taught rows were presented ['4', '6'] times, not 4"),
    (lambda p: (p.extra / "mixed" / "O" / "sources.json").write_text("[]"), "group O is not the one that the plan names"),
    (lambda p: _change(p.runs["T"].scores / "start.npz", better=np.zeros(600)), "start: this scoring and run HS's differ")])
def test_a_failed_check_withholds_the_difference(teach: Any, tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 plant: Callable[[Pair], Any], problem: str) -> None:
    pair = Pair(teach, tool, tmp_path, 0.030)
    plant(pair)
    got = pair.read(monkeypatch)
    assert got["verdict"] == "INVALID"
    assert problem in got["problems"]
    assert not {"deciding", "by_window", "meaning"} & set(got)


def test_the_record_states_the_tools_constants(teach: Any, tool: Any) -> None:
    text = " ".join((RECORDS / f"{NAME}.md").read_text().split())
    t, point, guards = teach.TEACH, tool.REGISTERED["point"], tool.REGISTERED["guards"]
    assert (t["mistakes_to_sound"], 2 * t["copies"], teach.MOST_PRESENTATIONS, t["bundle"]) == (4, 4, 4, 5)
    assert guards["policy_loss"] == guards["value_loss"]
    for words in ("one for every four mistakes", "Four presentations of every taught row", "refuses more than four", "Five taught positions share a game number",
                  f"{t['nodes']:,} nodes each", f"at {t['read_at']} of the mistakes that T was taught (and at {t['read_at'] // 4} of its sound moves)",
                  f"at least {t['taken_in']:.0%} of the way", f"`{' '.join(f'{k} {v}' for k, v in teach.FLAGS.items())}`",
                  f"D is at least +{point:.3f} and its interval lies above zero", f"upper end is below +{point:.3f}",
                  f"moved by {guards['mean_value']:.3f} or more", f"larger by {guards['sound_distance']:.3f} or more",
                  *(f"**{word}:**" for word in ("INVALID", "HARM", "CARRIES OVER", "DOES NOT", "UNRESOLVED"))):
        assert words in text, words
    assert text.count(f"higher by {guards['policy_loss']:.4f} or more") == 2


# --- the verdict -----------------------------------------------------------------------------------------------------

def _shown(r: dict[str, Any], digits: int = 4, scale: int = 1) -> str:
    text = [f"{scale * r[k]:+.{digits}f}" for k in ("difference", "low", "high")]
    return f"{text[0]} [{text[1]}, {text[2]}]".replace("-", "\N{MINUS SIGN}")


def test_the_verdict_states_the_published_reading(teach: Any) -> None:
    before, text = (RECORDS / f"{NAME}.md").read_text().replace("**", "").split("## Verdict on 2026-12-23")
    raw = (SOURCE / "decision.json").read_bytes()
    got, files = json.loads(raw), json.loads((SOURCE / "identity.json").read_text())["files_sha256"]
    assert files["run/decision.json"] == hashlib.sha256(raw).hexdigest()
    assert files["scripts/hs_teach.py"] == hashlib.sha256((SOURCE / "hs_teach.py.txt").read_bytes()).hexdigest()
    assert (got["verdict"], sorted(got["guards_broken"]), got["problems"], got["registered_plan"]) == ("HARM", ["mean_value", "policy_loss"], [], True)
    assert text.lstrip().startswith("HARM.")
    assert before.split("\n\n")[1].startswith(f"{got['verdict']} (2026-12-23): no match, no arm.")
    index = next(line for line in (RECORDS / "README.md").read_text().splitlines() if f"({NAME}.md#verdict-on-2026-12-23)" in line)
    assert f"**{got['verdict']} (2026-12-23): no match, no arm.**" in index
    for name in ("policy loss", "value loss", "mean value"):
        row = next(line for line in text.splitlines() if line.startswith(f"| {name} |"))
        assert row.endswith("| broken |" if name.replace(" ", "_") in got["guards_broken"] else "| held |"), name
    assert all(n == {str(teach.MOST_PRESENTATIONS): 164880} for n in got["taught_rows_by_presentations"].values())
    last, beside = got["by_window"]["12"], got["reported_only"]
    for name, row in {"policy_loss": "policy loss", "value_loss": "value loss", "mean_value": "mean value", "margin": "D = T \N{MINUS SIGN} O",
                      "better_move": "value after the better move", "wrong_move": "value after the wrong move", "sound_margin": "margin at the sound moves",
                      "beyond_sound_moves": "rise at the mistakes beyond the rise at the sound moves"}.items():
        assert f"| {row} | {_shown(last[name])} |" in text, name
    assert f"{_shown(last['order_right'], 1, 100)} percentage points" in text
    assert f"| margin with all nets on one scale | {_shown(beside['margin_on_one_scale'])} |" in text
    assert _shown(beside["second_set_margin"]) in text
    assert _shown(beside["margin_at_taught_mistakes"]) in text
    for name in ("taught", "deciding", "match"):
        assert _shown(beside["policy_log_odds_of_the_better_move"][name], 2) in text, name
    searched = beside["loss_of_the_chosen_move_at_256"]
    assert _shown(searched["mistakes"]) in text
    assert _shown(searched["sound moves"]) in text
    assert _shown(searched["mistakes from matches"], 3) in text
    own = got["lesson_at_its_own_positions"]
    assert own["took"] is False
    assert f"the margin went {own['share_of_the_way']:.0%} [{own['low']:.0%}, {own['high']:.0%}] of the way" in text


# --- the exploratory reading of the policy loss ----------------------------------------------------------------------

@pytest.mark.parametrize(("factor", "bonus"), [(1.2, 0.0), (1.0, 0.4), (0.8, 0.4)])
def test_the_split_of_the_policy_loss_finds_a_planted_change(factor: float, bonus: float) -> None:
    policy, rng = _load("hs_policy", SOURCE / "hs_policy.py.txt"), np.random.default_rng(0)
    rows, width = 600, 12
    legal = np.arange(width) < rng.integers(1, width + 1, rows)[:, None]
    old = np.where(legal, 2 * rng.normal(size=(rows, width)), 0)
    best = np.zeros((rows, width))
    best[np.arange(rows), rng.integers(0, legal.sum(axis=1))] = 1
    target = np.where(legal, np.exp(policy.log_softmax(1.3 * old + rng.normal(size=(rows, width)), legal)), 0)
    got = policy.parts_of_the_rise(target, factor * old + bonus * best, old, best, legal)
    assert got["both"] == pytest.approx([factor, bonus], abs=1e-6)
    assert got["rise_both"] == pytest.approx(got["rise"], abs=1e-9)
    if not bonus:
        assert got["rise_factor"] == pytest.approx(got["rise"], abs=1e-9)
    if factor == 1:
        assert got["rise_bonus"] == pytest.approx(got["rise"], abs=1e-9)
        assert got["rise"].mean() > 10 * abs(got["rise_factor"].mean())


def test_the_record_states_the_exploratory_reading() -> None:
    text = (RECORDS / f"{NAME}.md").read_text().split("## Exploratory:")[1].replace("**", "")
    raw = (SOURCE / "policy_reading.json").read_bytes()
    got, files = json.loads(raw), json.loads((SOURCE / "identity.json").read_text())["files_sha256"]
    assert files["policy_reading/policy_reading.json"] == hashlib.sha256(raw).hexdigest()
    assert f"{got['rows']:,} of the 22,904 held-out rows" in text
    assert max(got["largest_loss_difference_to_the_gpu_scorer"].values()) < 1e-3
    for key in ("policy_loss", "policy_loss_own_factor", "entropy"):
        assert _shown(got["t_minus_o"][key]) in text, key
    for key in ("top_move_is_the_targets", "top_move_is_stockfishs"):
        assert f"{_shown(got['t_minus_o'][key], 1, 100)} percentage points" in text, key
    for key in ("rise_factor", "rise_bonus", "rise_both"):
        assert _shown(got["o_made_to_imitate_t"][key]) in text, key
    for r in got["policy_loss_where_the_target_and_stockfish"].values():
        assert _shown(r) in text
