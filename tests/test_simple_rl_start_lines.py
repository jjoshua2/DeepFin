"""Games from a list of starts beside the opening book (``simple_rl/start_lines.py``).

The claims: the seed and the generation choose the games that start from the list, nothing else moves them; every other
game and the book's cursor are the ones of a collect without a list; no row of the list is used twice; a killed collect
resumes to the same games; and with the options off nothing is written that was not written before.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.simple_rl import collect as collect_mod, sibling, start_lines, union
from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings, load_generation_rows, proc_openings
from chess_anti_engine.simple_rl.common import input_ref, read_manifest, sha256_file, write_manifest
from chess_anti_engine.simple_rl.reference import reference_collect
from scripts import rl_audit_score, simple_rl_loop
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

START = chess.STARTING_FEN


def _walk(seed: int, plies: int) -> str:
    """A line of ``plies`` random moves."""
    rng, board = np.random.default_rng(seed), chess.Board()
    for _ in range(plies):
        board.push(list(board.legal_moves)[int(rng.integers(board.legal_moves.count()))])
    return f"{START} | {' '.join(m.uci() for m in board.move_stack)}"


BOOK = [_walk(100 + i, 2) for i in range(12)]
# Four, six or eight plies: no list game starts where a book game does. ``why`` is a key the collector does not know.
LIST: list[dict[str, Any]] = [{"id": f"s{i}", "line": _walk(200 + i, 4 + 2 * (i % 3)), "why": {"ply": i}} for i in range(8)]
SETTINGS = CollectSettings(games=8, concurrency=3, sims=8, full_prob=0.5, fast_sims=4, max_plies=14, rows_per_shard=6,
                           book_mix=(1.0,), collect_procs=2, seed=77, short_value_horizons="8")


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _book(tmp: Path) -> Path:
    return _write(tmp / "train.jsonl", [{"id": f"o{i}", "book": 1, "line": ln} for i, ln in enumerate(BOOK)])


def _with_list(tmp: Path, share: float = 0.5, rows: list[dict[str, Any]] | None = None, **kw: Any) -> CollectSettings:
    path = _write(tmp / "list.jsonl", LIST if rows is None else rows)
    return replace(SETTINGS, start_lines=str(path), start_share=share, **kw)


def _dir(run: Path, generation: int) -> Path:
    return run / f"gen_{generation:04d}" / "collect"


def _collect(run: Path, settings: CollectSettings) -> Path:
    ckpt = run.parent / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    collect_mod.collect_generation(gen_dir=_dir(run, 1), generation=1, checkpoint=ckpt, train_jsonl=_book(run.parent),
                                   settings=settings)
    return _dir(run, 1)


def _games(collect: Path) -> list[dict[str, Any]]:
    return [json.loads(r) for r in (collect / "games.jsonl").read_text().splitlines()]


def _manifest(collect: Path) -> dict[str, Any]:
    manifest = read_manifest(collect)
    assert manifest is not None
    return manifest


@pytest.fixture(autouse=True)
def _engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)


# ---- the draw -------------------------------------------------------------------------------------------------------

def _changed(tmp: Path, settings: CollectSettings, generation: int = 1) -> dict[int, str]:
    """{index: opening id} of the games from the list; everything else must be the draw without one."""
    plain = draw_openings(_dir(tmp / "run", generation), generation, _book(tmp),
                          replace(settings, start_lines="", start_share=0.0))
    drawn = draw_openings(_dir(tmp / "run", generation), generation, _book(tmp), settings)
    assert drawn[1:] == plain[1:]  # the book's cursor, before and after
    changed = {i: row for i, row in enumerate(drawn[0]) if row != plain[0][i]}
    assert all(row["book"] == 0 for row in changed.values())
    assert all(row["book"] == 1 for i, row in enumerate(drawn[0]) if i not in changed)
    return {i: row["id"] for i, row in changed.items()}


def test_the_seed_and_the_generation_choose_the_games_and_the_file_order_the_rows(tmp_path: Path) -> None:
    half = _changed(tmp_path, _with_list(tmp_path))
    assert sorted(half.values()) == ["s0", "s1", "s2", "s3"]
    # A smaller share, a shorter list: some of the same games, with the same rows.
    quarter = _changed(tmp_path, _with_list(tmp_path, share=0.25))
    short = _changed(tmp_path, _with_list(tmp_path, rows=LIST[:3]))
    assert (len(quarter), len(short)) == (2, 3)
    assert quarter.items() <= short.items() <= half.items()
    assert list(_changed(tmp_path, _with_list(tmp_path, collect_procs=1, concurrency=8))) == list(half)
    assert _changed(tmp_path, _with_list(tmp_path, seed=78)).keys() != half.keys()
    assert _changed(tmp_path, _with_list(tmp_path, opening_sampling="independent")) == half
    assert _changed(tmp_path, _with_list(tmp_path, rows=[])) == {}


def _seal(tmp: Path, settings: CollectSettings, generation: int) -> dict[str, Any] | None:
    """What a sealed collect leaves for the next draw."""
    (_, _, cursor, _), record, _ = collect_mod._draw_starts(_dir(tmp / "run", generation), generation, _book(tmp), settings)
    out = _dir(tmp / "run", generation)
    out.mkdir(parents=True)
    write_manifest(out, stage="collect", config={"settings": settings.recorded_settings()}, inputs={}, outputs={},
                   counts={}, seeds={"base": settings.seed},
                   extra={"opening_cursor": cursor, **({} if record is None else {"start_lines": record})})
    return record


def test_a_list_goes_on_in_the_next_generation_and_ends(tmp_path: Path) -> None:
    settings = _with_list(tmp_path, share=0.4)  # 3 of 8 games, 8 rows
    used, records = [], []
    for g in (1, 2, 3, 4):
        used.append(_changed(tmp_path, settings, g))
        records.append(_seal(tmp_path, settings, g))
    assert [sorted(u.values()) for u in used] == [["s0", "s1", "s2"], ["s3", "s4", "s5"], ["s6", "s7"], []]
    assert used[0].keys() != used[1].keys()  # another generation, other games
    assert [(r["wanted"], r["taken"], r["cursor_before"], r["cursor_after"]) for r in records if r is not None] == [
        (3, 3, 0, 3), (3, 3, 3, 6), (3, 2, 6, 8), (3, 0, 8, 8)]
    other = _with_list(tmp_path, share=0.4, rows=LIST[::-1])  # another file: from its first row
    assert sorted(_changed(tmp_path, other, 5).values()) == ["s5", "s6", "s7"]


def test_a_list_keeps_its_place_over_generations_that_did_not_use_it(tmp_path: Path) -> None:
    listed = _with_list(tmp_path, share=0.25)
    other = replace(listed, start_lines=str(_write(tmp_path / "other.jsonl", LIST[::-1])))
    used = []
    for g, settings in enumerate((listed, listed, SETTINGS, listed, other, listed), 1):
        used.append(sorted(_changed(tmp_path, settings, g).values()) if settings.start_share else [])
        _seal(tmp_path, settings, g)
    assert used == [["s0", "s1"], ["s2", "s3"], [], ["s4", "s5"], ["s6", "s7"], ["s6", "s7"]]
    assert sorted(_changed(tmp_path, other, 7).values()) == ["s4", "s5"]
    # A fork holds the collects from its boundary on, and knows the places that those hold.
    for g in (1, 2, 3, 4, 5):
        (_dir(tmp_path / "run", g) / "manifest.json").unlink()
    assert _changed(tmp_path, listed, 7) == {}
    assert sorted(_changed(tmp_path, other, 7).values()) == ["s6", "s7"]


def test_a_hole_is_refused_also_above_a_collect_that_used_no_list(tmp_path: Path) -> None:
    listed = _with_list(tmp_path, share=0.25)
    for g, settings in enumerate((SETTINGS, listed, SETTINGS), 1):
        _seal(tmp_path, settings, g)
    assert sorted(_changed(tmp_path, listed, 4).values()) == ["s2", "s3"]
    (_dir(tmp_path / "run", 2) / "manifest.json").unlink()
    with pytest.raises(ValueError, match="gen_0002/collect is not sealed"):
        _changed(tmp_path, listed, 4)


@pytest.mark.parametrize(("generation", "state", "why"), [
    (4, "unsealed", "gen_0004/collect is not sealed.*Finish"), (4, "gone", "gen_0004/collect is missing.*Put"),
    (4, "damaged", "gen_0004/collect/manifest.json is damaged"),
    (2, "unsealed", "gen_0002/collect is not sealed.*Finish"), (2, "gone", "gen_0002/collect is missing.*Put"),
    (2, "damaged", "gen_0002/collect/manifest.json is damaged"),
])
def test_an_earlier_collect_that_does_not_tell_its_place_is_refused(tmp_path: Path, generation: int, state: str,
                                                                    why: str) -> None:
    """Generations 1 and 2 used the list, 3 and 4 did not, and 5 is drawn."""
    listed = _with_list(tmp_path, share=0.25, opening_sampling="independent")  # the book's draw asks for no cursor
    with pytest.raises(ValueError, match="gen_0001/collect is missing"):
        draw_openings(_dir(tmp_path / "run", 2), 2, _book(tmp_path), listed)
    for g, settings in enumerate((listed, listed, SETTINGS, SETTINGS), 1):
        _seal(tmp_path, settings, g)
    assert sorted(_changed(tmp_path, listed, 5).values()) == ["s4", "s5"]
    manifest = _dir(tmp_path / "run", generation) / "manifest.json"
    if state == "damaged":
        manifest.write_text(manifest.read_text()[:40])
    else:
        manifest.unlink()
    if state == "gone":
        manifest.parent.rmdir()
        manifest.parent.parent.rmdir()
    with pytest.raises(ValueError, match=why):
        draw_openings(_dir(tmp_path / "run", 5), 5, _book(tmp_path), listed)
    if generation == 2:  # a collect without a list, or with one that a newer generation used, does not ask
        draw_openings(_dir(tmp_path / "run", 5), 5, _book(tmp_path), SETTINGS)
        other = replace(listed, start_lines=str(_write(tmp_path / "other.jsonl", LIST[::-1])))
        (_dir(tmp_path / "run", 4) / "manifest.json").write_text(json.dumps(
            {**_manifest(_dir(tmp_path / "run", 4)), "start_lines": {
                "sha256": sha256_file(Path(other.start_lines)), "cursor_after": 2}}))
        assert sorted(_changed(tmp_path, other, 5).values()) == ["s4", "s5"]


def test_a_list_per_generation(tmp_path: Path) -> None:
    for g in (1, 2):
        _write(tmp_path / f"list_{g:04d}.jsonl", LIST[4 * g - 4:4 * g])
    settings = replace(SETTINGS, start_lines=str(tmp_path / "list_{generation}.jsonl"), start_share=0.5)
    assert sorted(_changed(tmp_path, settings, 1).values()) == ["s0", "s1", "s2", "s3"]
    record = _seal(tmp_path, settings, 1)
    assert record is not None
    assert record["path"] == str(tmp_path / "list_0001.jsonl")
    assert settings.recorded_settings()["start_lines"].endswith("list_{generation}.jsonl")  # the same every generation
    assert sorted(_changed(tmp_path, settings, 2).values()) == ["s4", "s5", "s6", "s7"]


# ---- refusals -------------------------------------------------------------------------------------------------------

GOOD = LIST[0]
MATED = f"{START} | e2e4 f7f5 e4f5 g7g5 d1h5"
FORCED = f"{START} | e2e4 e7e5 d1h5 b8c6 h5f7"  # the king must take the queen
DRAWN = f"{START} | {' '.join(['g1f3 g8f6 f3g1 f6g8'] * 2)}"  # the start position for the third time
CASTLED = f"{START} | e2e4 e7e5 g1f3 g8f6 f1c4 f8c5 e1h1"


@pytest.mark.parametrize(("rows", "why"), [
    ([{**GOOD, "id": 3}], "a text 'id' and a text 'line'"),
    ([{"line": GOOD["line"]}], "a text 'id' and a text 'line'"),
    ([GOOD, {**GOOD, "id": "t"}], "rows 1 and 2 hold the same"),
    ([GOOD, {**LIST[1], "id": "s0"}], "rows 1 and 2 hold the same 's0'"),
    ([{**GOOD, "line": START}], "it is not"),
    ([{**GOOD, "line": "4k3/8/8/8/8/8/8/4K2R w K - 0 1 | e1g1"}], "it is not"),
    ([{**GOOD, "line": f"{START} | e2e4 e2e4"}], "illegal move"),
    ([{**GOOD, "line": MATED}], "row 1 .id 's0'.: terminal position"),
    ([{**GOOD, "line": DRAWN}], "terminal position"),
    ([GOOD, {"id": "t", "line": FORCED}], "row 2 .id 't'.: forced"),
    ([{**GOOD, "line": CASTLED}], "canonical"),
    ([{**GOOD, "line": GOOD["line"].replace(" | ", " |  ")}], "canonical"),
    ([{**GOOD, "id": "o11"}], "also the id of a book line"),
])
def test_a_row_that_cannot_start_a_game_is_refused(tmp_path: Path, rows: list[dict[str, Any]], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        draw_openings(_dir(tmp_path / "run", 1), 1, _book(tmp_path), _with_list(tmp_path, rows=rows))


def test_a_missing_list_or_one_that_is_not_json_is_refused(tmp_path: Path) -> None:
    settings = _with_list(tmp_path)
    Path(settings.start_lines).write_text("not json\n")
    with pytest.raises(ValueError, match="row 1 is not JSON"):
        draw_openings(_dir(tmp_path / "run", 1), 1, _book(tmp_path), settings)
    Path(settings.start_lines).unlink()
    with pytest.raises(ValueError, match="does not read"):
        draw_openings(_dir(tmp_path / "run", 1), 1, _book(tmp_path), settings)


@pytest.mark.parametrize(("change", "why"), [
    ({"start_lines": "x"}, "need each other"), ({"start_share": 0.25}, "need each other"),
    ({"start_lines": "x", "start_share": 0.51}, "must be in"), ({"start_share": -0.1}, "must be in"),
    ({"start_lines": "x", "start_share": float("nan")}, "must be in"),
    ({"start_lines": "x", "start_share": 0.1}, "less than one game"),
    ({"start_lines": "x", "start_share": 0.5, "carry_games": True, "tree_reuse": False}, "carry-games"),
])
def test_settings_that_would_do_nothing_or_were_never_tested_are_refused(change: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        collect_mod.validate_settings(replace(SETTINGS, **change))


def test_stockfish_opponent_games_exclude_a_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_verify_opponent_binary", lambda _: None)
    mixed = replace(SETTINGS, sf_opponent_one_in=2, sf_opponent_regret=0.1, syzygy="tb", short_value_horizons="")
    collect_mod.validate_settings(mixed)
    with pytest.raises(ValueError, match="Stockfish opponent games"):
        collect_mod.validate_settings(replace(mixed, start_lines="x", start_share=0.5))


def test_the_flags_reach_the_settings_and_leave_no_trace_at_their_defaults(tmp_path: Path) -> None:
    common = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    off = simple_rl_loop.collect_settings(simple_rl_loop.parser().parse_args(common))
    assert not set(collect_mod.START_SETTINGS) & set(off.recorded_settings())
    on = simple_rl_loop.collect_settings(simple_rl_loop.parser().parse_args(
        [*common, "--start-lines", "a.jsonl", "--start-share", "0.25"]))
    assert {k: on.recorded_settings()[k] for k in collect_mod.START_SETTINGS} == {
        "start_lines": "a.jsonl", "start_share": 0.25}
    assert not set(collect_mod.START_SETTINGS) & simple_rl_loop.RUN_CONFIG_EXEMPT  # pinned


# ---- collects -------------------------------------------------------------------------------------------------------

HAIR = -1e-4  # a tiny net's values sit near 0: most games meet this resign threshold within a few plies


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Path]]:
    """The same generation without a list, and with half its games from one."""
    tmp = tmp_path_factory.mktemp("starts")
    resign: dict[str, Any] = {"resign_threshold": HAIR, "resign_playthrough": 0.5}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
        yield {"off": _collect(tmp / "off", SETTINGS), "list": _collect(tmp / "list", _with_list(tmp, **resign))}


def test_the_games_from_the_list_are_named_and_begin_after_their_line(runs: dict[str, Path]) -> None:
    games, manifest = _games(runs["list"]), _manifest(runs["list"])
    lines = {r["id"]: r["line"] for r in LIST}
    taken = [g for g in games if g["start_source"] == "list"]
    assert sorted(g["opening_id"] for g in taken) == ["s0", "s1", "s2", "s3"]
    rows, meta = load_generation_rows(runs["list"], keys=("x", "has_short_value"))
    first_row = {g: int(meta["ply_index"][meta["game_id"] == g].min()) for g in np.unique(meta["game_id"])}
    for g in games:
        listed = g["start_source"] == "list"
        assert g["start_source"] == ("list" if g["opening_id"] in lines else "book")
        assert g["book"] == (0 if listed else 1)
        assert g["start_ply"] == (len(lines[g["opening_id"]].partition("|")[2].split()) if listed else 2)
        assert len(g["uci"]) == len(g["moves"]) == g["total_plies"] - g["start_ply"]
        # The forced moves of the line give no row, and the 14-ply cap counts the played plies only.
        assert g["game_id"] not in first_row or first_row[g["game_id"]] >= g["start_ply"]
        assert len(g["moves"]) <= SETTINGS.max_plies
        assert g["resign"] is None or g["resign"]["ply"] - g["resign"]["plies_played"] == g["start_ply"]
    assert max(g["total_plies"] for g in taken) > SETTINGS.max_plies  # a longer line shortened no game
    assert rows["has_short_value"].all()
    record = manifest["start_lines"]
    assert (record["wanted"], record["taken"], record["rows_in_file"], record["cursor_after"]) == (4, 4, 8, 4)
    assert record["sha256"] == sha256_file(Path(record["path"]))
    assert record["share_of_games"] == 0.5
    for source in ("list", "book"):
        own, said = [g for g in games if g["start_source"] == source], record["sources"][source]
        met = [g["resign"] for g in own if g["resign"]]
        assert said["games"] == len(own) == 4
        assert said["rows"] == sum(g["rows"] for g in own) > 0
        assert said["results"] == {r: sum(g["result"] == r for g in own) for r in {g["result"] for g in own}}
        assert said["resigned"] == sum(not r["played_out"] for r in met)
        assert said["resign_played_out"] == sum(r["played_out"] for r in met)
        assert said["resigned_wrong"] == sum(r["wrong"] is True for r in met)
    assert sum(s["resigned"] + s["resign_played_out"] for s in record["sources"].values()) > 0
    share = record["sources"]["list"]["rows"] / manifest["counts"]["rows"]
    assert record["share_of_rows"] == pytest.approx(share)


def test_each_source_is_counted_on_its_own() -> None:
    def game(book: int, result: str, *, rows: int, met: str = "") -> dict[str, Any]:
        resign = {"played_out": met != "resigned", "wrong": None if met == "resigned" else met == "wrong"} if met else None
        return {"book": book, "result": result, "rows": rows, "start_ply": 10, "total_plies": 10 + 2 * rows, "moves": [1] * rows,
                "resolution": "resign" if met == "resigned" else "natural", "resign": resign}

    record = start_lines.realised([
        game(0, "1-0", rows=3, met="resigned"), game(0, "1/2-1/2", rows=1, met="wrong"), game(0, "0-1", rows=2, met="right"),
        game(1, "1-0", rows=5, met="resigned"), game(2, "1-0", rows=7, met="resigned"), game(1, "*", rows=0)])
    assert record["sources"] == {
        "list": {"games": 3, "rows": 6, "plies": 12, "results": {"0-1": 1, "1-0": 1, "1/2-1/2": 1}, "games_without_a_move": 0,
                 "resigned": 1, "resign_played_out": 2, "resigned_wrong": 1},
        "book": {"games": 3, "rows": 12, "plies": 24, "results": {"*": 1, "1-0": 2}, "games_without_a_move": 1,
                 "resigned": 2, "resign_played_out": 0, "resigned_wrong": 0}}
    assert record["share_of_games"] == 0.5
    assert record["share_of_rows"] == pytest.approx(1 / 3)


def test_the_used_rows_are_kept_unchanged_and_readers_find_their_lines(runs: dict[str, Path]) -> None:
    used = runs["list"] / "start_lines.jsonl"
    assert [json.loads(r) for r in used.read_text().splitlines()] == LIST[:4]
    assert _manifest(runs["list"])["outputs"]["start_lines"] == input_ref(used)
    view = sibling.open_collect(runs["list"])
    assert {view.lines[g["opening_id"]] for g in _games(runs["list"]) if g["book"] == 0} == {r["line"] for r in LIST[:4]}
    keys, gaps = rl_audit_score._collect_position_keys(runs["list"])
    assert keys
    assert gaps < _manifest(runs["list"])["counts"]["rows"]


def test_an_arm_takes_the_record_along_and_a_union_refuses_it(runs: dict[str, Path], tmp_path: Path) -> None:
    run = runs["list"].parent.parent
    ckpt = run.parent / "gen0.pt"
    gen0 = run / "gen_0000"
    gen0.mkdir()
    (gen0 / "model.pt").write_bytes(ckpt.read_bytes())
    write_manifest(gen0, stage="init", config={}, inputs={}, outputs={"model": input_ref(gen0 / "model.pt")}, counts={},
                   seeds={})
    played = _manifest(runs["list"])
    fields: dict[str, Any] = {**played["config"]["settings"], "book_mix": (1.0,)}
    arm = _dir(tmp_path / "arm", 1)
    reference_collect(collect_dir=arm, generation=1, source_run_dir=run, actor_checkpoint=ckpt, gen0_model=ckpt,
                      train_jsonl=run.parent / "train.jsonl", settings=CollectSettings(**fields))
    assert _manifest(arm)["start_lines"] == played["start_lines"]
    assert played["start_lines"]["cursor_after"] == 4
    with pytest.raises(ValueError, match="start lines"):
        union._check_source(run, 1)


def test_off_writes_nothing_new(runs: dict[str, Path]) -> None:
    manifest = _manifest(runs["off"])
    assert not set(collect_mod.START_SETTINGS) & set(manifest["config"]["settings"])
    assert "start_lines" not in manifest
    assert set(manifest["outputs"]) == {"shards", "games", "starts"}
    assert not (runs["off"] / "start_lines.jsonl").exists()
    assert "start_source" not in set().union(*_games(runs["off"]))


# ---- kills ----------------------------------------------------------------------------------------------------------

class Killed(BaseException):
    """A simulated SIGKILL."""


def _killed_then(tmp: Path, settings: CollectSettings) -> Path:
    """Kill a collect at its third finished game; its directory."""
    real, seen = collect_mod.append_jsonl, [0]

    def die(path: Any, value: Any) -> None:
        seen[0] += 1
        if seen[0] == 3:
            raise Killed
        real(path, value)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect_mod, "append_jsonl", die)
        with pytest.raises(Killed):
            _collect(tmp / "killed", settings)
    return _dir(tmp / "killed", 1)


def _by_index(collect: Path) -> list[dict[str, Any]]:
    return sorted(_games(collect), key=lambda g: g["dole_index"])


def test_a_killed_collect_resumes_to_the_same_games(tmp_path: Path) -> None:
    settings = _with_list(tmp_path, collect_procs=1, rows_per_shard=4)
    plain = _collect(tmp_path / "plain", settings)
    killed = _killed_then(tmp_path, settings)
    drawn = proc_openings(draw_openings(killed, 1, _book(tmp_path), settings)[0], 0, 1)
    # Another list under the same name: refused, and nothing is played or moved.
    listed = Path(settings.start_lines).read_text()
    _write(Path(settings.start_lines), [*LIST[:4], *LIST[:3:-1]])
    with pytest.raises(RuntimeError, match="its plan differs in start_lines"):
        _collect(tmp_path / "killed", settings)
    Path(settings.start_lines).write_text(listed)
    _collect(tmp_path / "killed", settings)
    assert _manifest(killed)["game_resumes"]
    assert _by_index(killed) == _by_index(plain)
    assert [g["opening_id"] for g in _by_index(killed)] == [row["id"] for row in drawn]
    assert _manifest(killed)["start_lines"] == _manifest(plain)["start_lines"]
