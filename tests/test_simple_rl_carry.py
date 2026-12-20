"""Games carried from one collect to the next (``selfplay/carry.py``, ``CollectSettings.carry_games``).

The claim to hold: with the same net, splitting one long call at generation boundaries changes no move and no stored
row (under the in-tree repetition rule, where no search reads another one's tree). With another net, only the plies after the boundary are the new net's. And no game is dropped anywhere.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel_c import RootSearchStats
from chess_anti_engine.replay.shard import samples_to_arrays
from chess_anti_engine.selfplay import play_batch
from chess_anti_engine.selfplay.carry import CarryOver, _encode, read_games, write_games
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs
from chess_anti_engine.simple_rl.common import input_ref, read_manifest
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import QuietStockfish, quiet_stockfish, save_tiny_checkpoint
from tests.test_simple_rl_short_value import _arch


def _lines(n: int) -> list[str]:
    """``n`` distinct two-ply openings in the book's format."""
    out: list[str] = []
    start = chess.Board()
    for a in start.legal_moves:
        board = chess.Board()
        board.push(a)
        out += [f"{chess.STARTING_FEN} | {a.uci()} {b.uci()}" for b in list(board.legal_moves)[:4]]
    return out[:n]


# ---- one play_batch against several -------------------------------------------------------------------------------

class RowwiseNet:
    """A net whose answer for a position depends on that position alone, whatever shares its batch. Its value follows
    the piece count (planes 0-5 the mover's, 6-11 the other side's), so that games are lost and resigned."""

    def __init__(self, name: str = "a") -> None:
        self.name = name

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        policy, wdl = np.zeros((len(x), 4672), np.float32), np.zeros((len(x), 3), np.float32)
        for i, row in enumerate(x):
            digest = hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=8, key=self.name.encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest, "little"))
            policy[i], wdl[i] = rng.standard_normal(4672), 0.1 * rng.standard_normal(3)
            wdl[i, 0] += row[:6].sum() - row[6:12].sum()
        return policy, wdl


BOARDS, FINISH, CALLS = 6, 5, 4
PLAY = CollectSettings(games=FINISH, concurrency=BOARDS, sims=8, full_prob=0.5, fast_sims=4, tree_reuse=False, max_plies=24,
                       repetition_draw="in_tree_twofold",
                       resign_threshold=-0.2, resign_consecutive=2, resign_playthrough=0.5, short_value_horizons="8", carry_games=True)


def _call(tmp_path: Path, net: RowwiseNet, indices: list[int], finish: int, taken: list[dict[str, Any]],
          **overrides: Any) -> tuple[list[tuple[int, Any, dict[str, Any]]], list[dict[str, Any]]]:
    """Finish ``finish`` games of the openings ``indices``; (index, audit, rows) of each in order, and what is left."""
    lines = _lines(40)
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(lines) + "\n")
    rows: list[Any] = []
    audits: list[Any] = []
    states: list[Any] = []
    carry = CarryOver(taken=taken)

    def on_game(audit: Any) -> None:  # the game's resign record, read from its slot as the collect reads it
        state = states[0]
        slot = [int(i) for i in state.slot_dole_index].index(indices[int(audit.start.start_ordinal)])
        trigger = state.resign.trigger[slot]
        audits.append((audit, None if trigger is None else trigger.to_json()))

    play_batch(None, device="cpu", rng=np.random.default_rng(len(indices)), stockfish=QuietStockfish([0.0, 1.0, 0.0]),
               evaluator=net, games=BOARDS, target_games=finish, fen_dole_queue=[lines[i] for i in indices],
               game_rng_base=77, doled_game_indices=indices, on_game_complete=lambda b: rows.append(b.samples),
               on_game_provenance=on_game, on_state_ready=states.append, retain_samples=False, carry=carry,
               **{**build_configs(PLAY, _arch(), starts), **overrides})
    by_game = {r[0].game_id: samples_to_arrays(list(r)) for r in rows if r}
    return [(indices[a.start.start_ordinal], (a, trigger), by_game.get(a.game_id, {})) for a, trigger in audits], carry.left


def _plain(games: list[tuple[int, Any, dict[str, Any]]]) -> list[Any]:
    return [(i, a.game_id, a.played_move_indices, a.result, a.resolution, a.records, a.start.net_color, a.final_fen,
             trigger, {k: (np.asarray(v).dtype.str, np.asarray(v).shape, np.asarray(v).tobytes()) for k, v in rows.items()})
            for i, (a, trigger), rows in games]


def _stored(games: list[dict[str, Any]]) -> tuple[str, list[bytes]]:
    arrays: list[np.ndarray] = []
    text = json.dumps(_encode(games, arrays))
    return text, [a.tobytes() for a in arrays]


def test_split_calls_play_the_games_of_one_call_bit_for_bit(tmp_path: Path) -> None:
    net = RowwiseNet()
    whole, whole_left = _call(tmp_path, net, list(range(CALLS * FINISH + BOARDS)), CALLS * FINISH, [])
    parts: list[Any] = []
    left: list[dict[str, Any]] = []
    dealt = boundary_done = boundary_records = 0
    resign: list[tuple[list[int], bool]] = []
    for _ in range(CALLS):
        new = FINISH + BOARDS - len(left)
        taken = left
        if taken:
            write_games(tmp_path / "carried.npz", taken)
            taken = read_games(tmp_path / "carried.npz")
            assert _stored(taken) == _stored(left)
        games, left = _call(tmp_path, net, [*(g["index"] for g in taken), *range(dealt, dealt + new)], FINISH, taken)
        dealt += new
        assert len(games) == FINISH
        assert len(left) == BOARDS
        boundary_done += sum(g["done"] for g in left)
        resign += [(g["resign"]["streak"], g["resign"]["trigger"] is not None) for g in left]
        boundary_records += sum(len(g["records"]) for g in left)
        parts += games
    assert dealt == CALLS * FINISH + BOARDS
    assert _plain(parts) == _plain(whole)
    assert _stored(left) == _stored(whole_left)
    # The boundaries were real ones, and the games of every kind.
    assert boundary_records > 100
    assert boundary_done > 0
    assert any(1 in streak for streak, _ in resign)     # one more bad value and this side resigns
    assert any(met for _, met in resign)                # it met the rule and was rolled to play on
    assert {a.resolution for _, (a, _), _ in parts} == {"resign", "natural", "sf_adjudication"}
    assert len({len(a.played_move_indices) for _, (a, _), _ in parts}) > 3
    assert any(t is not None and t["played_out"] for _, (_, t), _ in parts)


def test_another_net_changes_only_the_plies_after_the_boundary(tmp_path: Path) -> None:
    _, left = _call(tmp_path, RowwiseNet("a"), list(range(FINISH + BOARDS)), FINISH, [])
    indices = [*(g["index"] for g in left), *range(FINISH + BOARDS, 2 * FINISH + BOARDS)]
    same, _ = _call(tmp_path, RowwiseNet("a"), indices, FINISH, left)
    other, _ = _call(tmp_path, RowwiseNet("b"), indices, FINISH, left)
    before = {g["index"]: g["moves"] for g in left}
    seen = 0
    for games in (same, other):
        for i, (a, _), _ in games:
            if i in before:
                assert list(a.played_move_indices[:len(before[i])]) == before[i]
                seen += 1
    assert seen > 2
    assert _plain(same) != _plain(other)


def test_stored_games_keep_types_and_refuse_what_they_cannot_hold(tmp_path: Path) -> None:
    values: dict[str, Any] = {
        "legal": np.array([3, 9]), "log_prior": np.array([-0.1, -2.0]), "completed_q": np.array([0.25, np.nan]),
        "visits": np.array([5, 0]), "net_value": 0.1, "net_wdl": np.zeros(3, np.float32), "survivor": 3,
        "survivor_q": float("nan"), "node_q": -0.5, "start_visits": 0}
    root = RootSearchStats(**values)
    games = [{"moves": [1, 2], "a": np.float32(0.1), "b": 0.1, "c": (1, None, True), "d": {"x": 2**127 + 1}, "root": root,
              "e": np.zeros((0, 4), np.int8), "f": np.asfortranarray(np.arange(6.0).reshape(2, 3)), "g": np.bool_(True)}]
    write_games(tmp_path / "g.npz", games)
    back = read_games(tmp_path / "g.npz")
    assert _stored(back) == _stored(games)
    assert type(back[0]["a"]) is np.float32
    assert type(back[0]["c"]) is tuple
    assert back[0]["d"] == {"x": 2**127 + 1}
    assert isinstance(back[0]["root"], RootSearchStats)
    np.testing.assert_array_equal(back[0]["f"], games[0]["f"])
    with pytest.raises(TypeError, match="Fraction"):
        write_games(tmp_path / "h.npz", [{"new_field": Fraction(1, 3)}])


def test_calls_that_would_lose_part_of_a_game_are_refused(tmp_path: Path) -> None:
    _, left = _call(tmp_path, RowwiseNet(), list(range(FINISH + BOARDS)), FINISH, [])
    indices = [*(g["index"] for g in left), *range(20, 20 + FINISH)]
    search = build_configs(PLAY, _arch(), tmp_path / "starts.txt")["search"]
    with pytest.raises(ValueError, match="a search tree is not carried"):
        _call(tmp_path, RowwiseNet(), indices, FINISH, left, search=replace(search, gumbel_tree_reuse=True))
    with pytest.raises(ValueError, match="do not fit on 6 boards"):
        _call(tmp_path, RowwiseNet(), indices, FINISH, [*left, left[0]])
    with pytest.raises(ValueError, match="its carried game from"):
        _call(tmp_path, RowwiseNet(), [*reversed(indices[:BOARDS]), *indices[BOARDS:]], FINISH, left)
    game = build_configs(PLAY, _arch(), tmp_path / "starts.txt")["game"]
    with pytest.raises(ValueError, match="another resign rule"):
        _call(tmp_path, RowwiseNet(), indices, FINISH, left, game=replace(game, resign_threshold=-0.7))
    broken = [{**g, "moves": g["moves"][:-1]} for g in left]
    with pytest.raises(ValueError, match="the carried moves reach"):
        _call(tmp_path, RowwiseNet(), indices, FINISH, broken)


# ---- collects -------------------------------------------------------------------------------------------------------

SETTINGS = CollectSettings(games=6, concurrency=3, sims=8, max_plies=16, rows_per_shard=40, book_mix=(1.0,),
                           collect_procs=2, seed=77, tree_reuse=False, carry_games=True)


def _book() -> list[str]:
    """Games of every length under any net: in two of three the fifty-move rule is a few plies away."""
    lines = _lines(40)
    for i in range(40):
        if i % 3:
            lines[i] = f"r3k3/8/8/8/8/8/8/4K2R w - - {97 - i // 3 % 9} {60 + i} | e1{'e2' if i % 2 else 'd2'}"
    return lines


def _collect(root: Path, g: int, *, settings: CollectSettings = SETTINGS, net: int | None = None, **kw: Any) -> Path:
    """Collect generation ``g`` of the run ``root`` with net number ``net`` (default: its own)."""
    net = g if net is None else net
    ckpt = root.parent / f"net{net}.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt, seed=net)
    book = root.parent / "train.jsonl"
    book.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_book())))
    gen = root / f"gen_{g:04d}" / "collect"
    collect_mod.collect_generation(gen_dir=gen, generation=g, checkpoint=ckpt, train_jsonl=book, settings=settings, **kw)
    return gen


def _games(gen: Path) -> list[dict[str, Any]]:
    return [json.loads(r) for r in (gen / "games.jsonl").read_text().splitlines()]


def _manifest(gen: Path) -> dict[str, Any]:
    manifest = read_manifest(gen)
    assert manifest is not None
    return manifest


@pytest.fixture(autouse=True)
def _engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)


def test_every_opening_dealt_is_finished_once_or_still_carried(tmp_path: Path) -> None:
    gens = [_collect(tmp_path / "run", g) for g in (1, 2, 3)]
    boards = SETTINGS.collect_procs * SETTINGS.concurrency
    drawn = [(gen / "starts.txt").read_text().splitlines() for gen in gens]
    assert [len(d) for d in drawn] == [SETTINGS.games + boards, SETTINGS.games, SETTINGS.games]
    by_line = {ln: f"o{i}" for i, ln in enumerate(_book())}
    finished = Counter(g["opening_id"] for gen in gens for g in _games(gen))
    left = [i for c in _manifest(gens[-1])["carried_games"] for i in c["openings"]]
    assert finished + Counter(left) == Counter(by_line[ln] for d in drawn for ln in d)
    assert len(left) == boards
    began = [tuple(sorted(g["began"].items())) for gen in gens for g in _games(gen)]
    assert len(set(began)) == len(began) == 3 * SETTINGS.games
    two_nets = 0
    left_at: dict[int, dict[str, int]] = {}
    plies_left: dict[int, dict[str, int]] = {}
    for n, gen in enumerate(gens, 1):
        manifest, games = _manifest(gen), _games(gen)
        assert len(games) == SETTINGS.games
        assert manifest["counts"]["games"] == SETTINGS.games
        stats = manifest["stats"]["carried"]
        assert (stats["games_in"], stats["games_dealt"], stats["games_left"]) == (
            boards if n > 1 else 0, len(drawn[n - 1]), boards)
        assert sum(stats["rows_by_net"].values()) == manifest["stats"]["rows"]
        assert stats["first_after_empty_start"] is (n == 1)
        assert stats["plies_in"] == sum(plies_left[n - 1].values()) if n > 1 else stats["plies_in"] == 0
        assert manifest["outputs"]["carried_games"] == input_ref(gen / "carried")
        if n > 1:
            assert manifest["inputs"]["carried_games"] == input_ref(gens[n - 2] / "carried")
        for g in games:
            plies, nets = [p for p, _ in g["nets"]], [net for _, net in g["nets"]]
            assert plies[0] == g["start_ply"]
            assert plies == sorted(set(plies))
            assert nets[0] >= g["began"]["generation"]
            assert nets == sorted(set(nets))
            assert nets[-1] <= n
            two_nets += len(nets) > 1
            if g["began"]["generation"] < n and nets[-1] == n:  # the net changed where the parent's collect left it
                assert plies[-1] == left_at[n - 1][g["opening_id"]]
        left = [gm for p in sorted((gen / "carried").iterdir()) for gm in read_games(p)]
        left_at[n] = {gm["opening"]["id"]: gm["start_ply"] + len(gm["moves"]) for gm in left}
        plies_left[n] = {gm["opening"]["id"]: len(gm["moves"]) for gm in left}
        assert stats["plies_left"] == sum(plies_left[n].values())
    assert two_nets > 0


def test_a_collect_is_a_function_of_its_sealed_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """Played again from the same parent, or killed and started again, generation 2 is the same generation."""
    _collect(tmp_path / "a", 1)
    for fork in ("b", "c"):
        shutil.copytree(tmp_path / "a", tmp_path / fork)  # a fork carries its own copy of the games
    a = _collect(tmp_path / "a", 2)
    assert "carry_games under --repetition-draw any_twofold" in capsys.readouterr().out
    for fork in ("b", "c"):
        monkeypatch.setattr(collect_mod, "_merge_procs", lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            _collect(tmp_path / fork, 2)
        monkeypatch.undo()
        monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    procs = tmp_path / "b" / "gen_0002" / "collect" / "procs"
    (procs / "01" / "done.json").unlink()  # process 1 was killed while it played, process 0 had finished
    b = _collect(tmp_path / "b", 2)
    assert "killed while carrying games, so it is played again whole" in capsys.readouterr().out
    # A finished process whose saved games are gone is damaged too, and a --redo over the unchanged plan plays it.
    (tmp_path / "c" / "gen_0002" / "collect" / "procs" / "00" / collect_mod.CARRIED_GAMES).unlink()
    c = _collect(tmp_path / "c", 2, redo=True)
    assert f"{collect_mod.CARRIED_GAMES}: missing" in capsys.readouterr().out
    for other in (b, c):
        da, do = content_digest(a), content_digest(other)
        assert (da["content_sha256"], da["games_sha256"]) == (do["content_sha256"], do["games_sha256"])
        assert _manifest(a)["carried_games"] == _manifest(other)["carried_games"]
        assert list((other.parent).glob("collect.discarded_*"))  # moved aside, not deleted
    assert _manifest(b)["stats"]["procs_resumed"] == [0]
    assert _manifest(c)["stats"]["procs_resumed"] == [1]


def test_games_are_never_dropped_or_played_on_under_other_rules(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "run"
    gen = _collect(root, 1)
    for change, why in (({"carry_games": False}, "they would be dropped"), ({"max_plies": 20}, "max_plies changed"),
                        ({"concurrency": 2}, "more than --concurrency 2 boards"),
                        ({"collect_procs": 3}, "collect_procs changed")):
        with pytest.raises(ValueError, match=why):
            _collect(root, 2, settings=replace(SETTINGS, **change))
    real_arch = collect_mod._arch
    with pytest.MonkeyPatch.context() as mp:  # a net whose inputs are encoded otherwise
        mp.setattr(collect_mod, "_arch", lambda ck: {**real_arch(ck), "history_rep_fix": True})
        with pytest.raises(ValueError, match="arch history_rep_fix changed"):
            _collect(root, 2)
    with pytest.raises(ValueError, match="syzygy changed"):  # another tablebase route
        collect_mod.games_carried_in(root / "gen_0002" / "collect", 2, replace(SETTINGS, syzygy="/tables"))
    assert not (root / "gen_0002").exists()
    file = gen / "carried" / "01.npz"
    sealed = file.read_bytes()
    games = read_games(file)
    for tampered, why in ((games[::-1], "sha256 differs"), ([{**games[0], "label_escalations": 1}, *games[1:]], "sha256")):
        file.unlink()  # a hard link to the process's own copy: replace it, do not write through it
        write_games(file, tampered)
        with pytest.raises(RuntimeError, match="collect process") as caught:
            _collect(root, 2)
        # A spawned process's error is its traceback on stderr; the parent reports only its exit code.
        assert why in f"{caught.value.__cause__} {capfd.readouterr().err}"
    file.unlink()
    file.write_bytes(sealed)
    for bad in ({"tree_reuse": True}, {"games": 7}):
        with pytest.raises(ValueError, match="carry_games needs"):
            collect_mod.validate_settings(replace(SETTINGS, **bad))


def test_more_boards_take_over_the_games_of_fewer(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _collect(root, 1)
    gen = _collect(root, 2, settings=replace(SETTINGS, concurrency=5))
    stats = _manifest(gen)["stats"]["carried"]
    assert (stats["games_in"], stats["games_dealt"], stats["games_left"]) == (6, 6 + 10 - 6, 10)
    assert len(_games(gen)) == SETTINGS.games


def test_off_is_the_collect_it_always_was(tmp_path: Path) -> None:
    gen = _collect(tmp_path / "run", 1, settings=replace(SETTINGS, carry_games=False))
    manifest = _manifest(gen)
    assert "carry_games" not in manifest["config"]["settings"]
    assert not any(key in record for record in (manifest, manifest["stats"], manifest["inputs"], manifest["outputs"])
                   for key in ("carried", "carried_games"))
    assert not (gen / "carried").exists()
    assert all("nets" not in g and "began" not in g for g in _games(gen))


def test_a_run_trains_on_carried_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_simple_rl_resume import _argv, _setup

    openings, config = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    (openings / "train.jsonl").write_text("".join(
        json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_lines(40))))
    run = tmp_path / "run"
    argv = [*_argv(run, openings, config), "--carry-games", "--no-tree-reuse", "--collect-procs", "2", "--concurrency", "2"]
    assert simple_rl_loop.main(argv) == 0
    second = _manifest(run / "gen_0002" / "collect")
    assert second["stats"]["carried"]["games_in"] == 4
    ledger = json.loads((run / "presentation_ledger.json").read_text())["generations"]
    assert ledger["1"]["histogram"] == {"2": ledger["1"]["trainable_rows"]}
    with pytest.raises(SystemExit, match="carry_games"):
        simple_rl_loop.main([a for a in argv if a != "--carry-games"])
    # A training arm can reference a collect that carried games (its carried/ directory verified like the shards).
    gen0 = ["--init-checkpoint", str(run / "gen_0000" / "model.pt")]
    i = argv.index("--random-init")
    arm = ["collect", *argv[1:i], *gen0, *argv[i + 3:], "--generation", "1", "--collect-from", str(run)]
    j = arm.index("--generations")
    del arm[j:j + 2]
    arm[arm.index(str(run))] = str(tmp_path / "arm")
    assert simple_rl_loop.main(arm) == 0
    reference = _manifest(tmp_path / "arm" / "gen_0001" / "collect")
    assert reference["outputs"]["carried_games"] == _manifest(run / "gen_0001" / "collect")["outputs"]["carried_games"]
