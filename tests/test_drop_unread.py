"""``--drop-unread``: the work of play that no game and no row reads is left out, and the games and the rows are the same, byte for byte."""
from __future__ import annotations

import contextlib
import json
import random
from collections.abc import Iterator
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine import inference
from chess_anti_engine import tablebase as tb
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model import ModelConfig
from chess_anti_engine.selfplay import finalize, network_turn, resume, strict_tb
from chess_anti_engine.selfplay import state as state_module
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE
from chess_anti_engine.simple_rl.reference import settings_diff
from chess_anti_engine.tb import _tb_ext, label_tables
from chess_anti_engine.uci import tb_root
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import QuietStockfish, quiet_stockfish, save_tiny_checkpoint, tiny_model
from tests.test_collect_compiled_forward import START, _args

TABLES = Path(__file__).resolve().parent / "fixtures/syzygy_3man"
BOOK = [START + m for m in ("e2e4 e7e5", "d2d4 d7d5", "c2c4 e7e5", "g1f3 d7d5", "e2e4 c7c5", "b1c3 g8f6")]
# One capture from the three-man tables, which hold every position that these games can reach after it. At a clock above 0 a won one is no end of the game.
ENDINGS = [f"{fen} - - {clock} 60 |" for clock in (2, 30) for fen in (
    "8/8/4k3/8/3pK3/8/4P3/8 w", "8/8/4k3/3r4/3PK3/8/8/8 b", "4k3/8/8/8/8/2q5/3Q4/4K3 w", "8/5k2/8/4n3/3K4/8/4P3/8 w", "8/8/8/2k5/2p5/2K5/2R5/8 b", "8/8/2b5/3k4/8/3P4/3K4/8 w")]
COLD: dict[str, Any] = {"temp_start": 0.0, "temp_floor": 0.0}
CASES: dict[str, dict[str, Any]] = {
    "as in the line": {**COLD, "tree_reuse": False, "repetition_draw": "in_tree_twofold", "resign_threshold": -0.93, "resign_playthrough": 0.5, "short_value_horizons": "4,8", "sf_labels": False},
    "moves drawn from the policy": {},
    "a row of every ply": {**COLD, "fast_value_rows": True},
    "strict tables": {**COLD, "syzygy": str(TABLES), "max_plies": 60, "games": 12},
    "strict tables, moves drawn": {"syzygy": str(TABLES), "max_plies": 60, "games": 12}}


@pytest.fixture(autouse=True)
def _no_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


class _Strict(QuietStockfish):
    syzygy_path = str(TABLES)
    syzygy_50_move_rule = True
    syzygy_probe_limit = 6
    syzygy_ready_after_requests = True

    def search(self, fen: str, **kwargs: Any) -> Any:
        return super().search(fen, nodes=kwargs.get("nodes"))


def _three_men(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strict route on the three-man tables of the repository, in place of the six-man ones that it asks for."""
    monkeypatch.setattr(strict_tb, "STRICT_MAX_PIECES", 3)
    monkeypatch.setattr(strict_tb.StrictSelfplayTablebase, "__init__", _opens)
    real = tb.SyzygyProbe

    def probe(path: str, **kw: Any) -> Any:
        kw["max_pieces"] = 3
        return real(path, **kw)

    monkeypatch.setattr(state_module, "SyzygyProbe", probe)
    monkeypatch.setattr(collect, "_open_stockfish", lambda _: _Strict([0.0, 1.0, 0.0]))


def _opens(self: Any, path: str) -> None:
    self._closed, self.asset_inventory_sha256 = False, "a" * 64
    self.tablebase = tb.new_tablebase()
    self.tablebase.add_directory(path)
    self.c_tables = tb.get_c_label_tablebase(path)[0]
    assert self.c_tables is not None


def _settings(**changes: Any) -> collect.CollectSettings:
    values: dict[str, Any] = {"games": 6, "concurrency": 3, "sims": 8, "fast_sims": 3, "full_prob": 0.4, "max_plies": 40, "rows_per_shard": 25, "book_mix": (1.0,), "collect_procs": 1,
                              "seed": 5, "search_heads_only": True, **changes}
    return collect.CollectSettings(**values)


def _collects(at: Path, settings: collect.CollectSettings, lines: list[str]) -> SimpleNamespace:
    at.mkdir(exist_ok=True)
    openings, net, gen = at / "train.jsonl", at / "net.pt", at / f"run_{settings.drop_unread}/gen_0001/collect"
    openings.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": x}) + "\n" for i, x in enumerate(lines)))
    stats = collect.collect_generation(gen_dir=gen, generation=1, checkpoint=net if net.exists() else save_tiny_checkpoint(net, 1), train_jsonl=openings, settings=settings)
    return SimpleNamespace(stats=stats, gen=gen, games=[json.loads(x) for x in (gen / "games.jsonl").read_text().splitlines()], digest={k: x for k, x in content_digest(gen).items() if k != "collect_dir"})


def _both(at: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> tuple[SimpleNamespace, SimpleNamespace]:
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    change = CASES[case]
    if "syzygy" in change:
        _three_men(monkeypatch)
    off, on = (_collects(at, _settings(**change, drop_unread=x), ENDINGS if "syzygy" in change else BOOK) for x in (False, True))
    return off, on


#: What a clock gives, and what the setting itself changes in the record.
APART = {"wall_seconds", "active_seconds", "started_at", "games_per_hour", "rows_per_second", "slowest_process_wall_seconds", "slowest_process_active_seconds", "written_unix", "unread_dropped"}


def _steady(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _steady(v) for k, v in x.items() if k not in APART}
    return [_steady(v) for v in x] if isinstance(x, list) else x


@pytest.mark.parametrize("case", CASES)
def test_the_games_the_rows_and_the_statistics_are_the_same(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    off, on = _both(tmp_path, monkeypatch, case)
    assert on.digest == off.digest
    assert (on.gen / "games.jsonl").read_bytes() == (off.gen / "games.jsonl").read_bytes()
    assert _steady(on.stats) == _steady(off.stats)
    assert on.stats["rows"] > 20
    assert "unread_dropped" not in json.dumps(off.stats)
    left = on.stats["unread_dropped"]
    assert left == {k: sum(p["unread_dropped"][k] for p in on.stats["procs"]) for k in left}
    assert left["turns"] > 10
    if case == "a row of every ply":
        assert (left["plies"], left["policies"]) == (0, 0)
    elif "drawn" in case:  # of a temperature above 0: each move is drawn from its policy
        assert left["plies"] > 20
        assert left["policies"] == 0
    else:  # of each policy without a row about 0.4 is the target of the row two plies before
        assert 0.35 * left["plies"] < left["policies"] < 0.9 * left["plies"]


def test_the_strict_games_do_ask_the_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise the comparison above would say nothing of them: leaves without a DTZ, and best moves that nobody asks for any more. No row has the tables' move for its
    policy, with the setting or without: a game goes on in the tables only while its result there is open, and then ``policy_move`` abstains."""
    asked: dict[bool, dict[str, int]] = {}
    count: dict[str, int] = {}

    def counts(name: str, real: Any) -> Any:
        def ask(*a: Any, **kw: Any) -> Any:
            count[name] = count.get(name, 0) + 1
            return real(*a, **kw)
        return ask

    real = collect.collect_generation

    def one(**kw: Any) -> Any:
        count.clear()
        out = real(**kw)
        asked[kw["settings"].drop_unread] = dict(count)
        return out

    monkeypatch.setattr(collect, "collect_generation", one)
    monkeypatch.setattr(_tb_ext, "probe_wdl", counts("wdl", _tb_ext.probe_wdl))
    monkeypatch.setattr(_tb_ext, "probe_dtz", counts("dtz", _tb_ext.probe_dtz))
    monkeypatch.setattr(strict_tb.StrictSelfplayTablebase, "policy_move", counts("best", strict_tb.StrictSelfplayTablebase.policy_move))
    monkeypatch.setattr(state_module.SelfplayState, "replay_board", counts("replays", state_module.SelfplayState.replay_board))
    off, on = _both(tmp_path, monkeypatch, "strict tables")
    assert {g["tb_policy_rows"] for g in (*on.games, *off.games)} == {0}
    assert {g["resolution"] for g in off.games} >= {"tablebase_adjudication"}
    was, is_ = asked[False], asked[True]
    assert was["wdl"] == is_["wdl"] == was["dtz"] > 20
    assert 0 < is_["dtz"] < was["dtz"]
    assert 0 < is_["best"] < was["best"] / 2
    assert was["replays"] >= len(off.games) > 0 == is_.get("replays", 0)


# ---------------------------------------------------------------- what is read

def _state(plies: list[tuple[int, bool]], at: int, **game: Any) -> Any:
    return SimpleNamespace(game=SimpleNamespace(**{"record_fast_ply_value": False, **game}), cboards=[SimpleNamespace(ply=at)],
                           samples_per_game=[[SimpleNamespace(ply_index=p, has_policy=full) for p, full in plies]])


@pytest.mark.parametrize(("plies", "full", "temp", "want"), [
    ([], True, 0.0, (True, True)), ([], False, 0.0, (False, False)), ([], False, 0.1, (False, True)),
    ([(8, True), (9, False)], False, 0.0, (False, True)),  # the row at 8 trains on it
    ([(8, False), (9, True)], False, 0.0, (False, False)),
    ([(7, True), (8, True)], False, 0.0, (False, True)),  # the ply between had one legal move, and no record
    ([(6, True), (7, True)], False, 0.0, (False, False))])
def test_who_reads_a_ply(plies: list[tuple[int, bool]], full: bool, temp: float, want: tuple[bool, bool]) -> None:
    rows, policies = network_turn.what_is_read(_state(plies, 10), [0], [full], [temp])
    assert (rows, policies) == ([want[0]], [want[1]])
    assert network_turn.what_is_read(_state(plies, 10, record_fast_ply_value=True), [0], [full], [temp]) == ([True], [True])


def test_a_forgotten_reader_fails_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record of a ply that nobody reads holds nothing that could be taken for its planes or policy, and no file for a resume is made of it."""
    held: list[Any] = []
    real = finalize._build_replay_samples

    def builds(state: Any, i: int, records: Any, **kw: Any) -> Any:
        held.append(records)
        if state.game.drop_unread and any(r.x is None for r in records):
            with pytest.raises(resume.ResumeStateError, match="drop_unread"):
                resume._game_payload(state, i)
        return real(state, i, records, **kw)

    monkeypatch.setattr(finalize, "_build_replay_samples", builds)
    _both(tmp_path, monkeypatch, "as in the line")
    off, on = [r for x in held[:6] for r in x], [r for x in held[6:] for r in x]
    assert len(off) == len(on) > 100
    assert all(r.x is not None and r.policy_probs is not None and r.legal_mask is not None and r.root_stats is not None and r.gumbel_policy_diag for r in off if r.has_policy)
    bare = [r for r in on if r.x is None]
    assert len(bare) > 50
    assert not any(r.has_policy for r in bare)
    assert all(r.root_stats is None and r.prior_top1_index is None for r in bare)
    unread = [r for r in bare if r.policy_probs is None]
    assert len(bare) > len(unread) > 20
    assert all(r.legal_mask is None and r.priority_policy_kl is None and np.isnan(r.priority) for r in unread)
    assert not any(r.gumbel_policy_diag for r in on)


def test_the_runner_works_out_only_what_is_asked_for() -> None:
    from chess_anti_engine.mcts import GumbelConfig
    from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
    boards = [chess.Board(), chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"), chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")]
    arch = tiny_model()

    def searches(temperature: float = 0.0, **asked: Any) -> tuple[Any, list[Any]]:
        stats: list[Any] = []
        cfg = GumbelConfig(simulations=12, topk=8, temperature=temperature, input_history_encoding="lc0_root_legacy_meta", input_extra_features="v2_threats")
        return run_gumbel_root_many_c(arch, boards, device="cpu", rng=np.random.default_rng(3), cfg=cfg, root_stats_out=stats, **asked), stats

    (probs, moves, values, *_), stats = searches()
    (some, same, also, *_), few = searches(per_game_target=[True, False, True], per_game_root_stats=[False, False, True])
    assert (moves, values) == (same, also)
    assert some[1] is None
    assert [np.array_equal(probs[i], some[i]) for i in (0, 2)] == [True, True]
    assert few[:2] == [None, None]
    assert np.array_equal(few[2].completed_q, stats[2].completed_q)
    with pytest.raises(ValueError, match="per_game_target has 2 entries for 3 boards"):
        searches(per_game_target=[True, False])
    with pytest.raises(ValueError, match="per_game_root_stats has 1 entries"):
        searches(per_game_root_stats=[True])
    with pytest.raises(ValueError, match="at a temperature above 0"):
        searches(temperature=1.0, per_game_target=[True] * 3)


# ---------------------------------------------------------------- a leaf in the tables

def _leaves(n: int) -> list[CBoard]:
    rng, out = random.Random(4), []
    while len(out) < n:
        board = chess.Board(None)
        for square, piece in zip(rng.sample(range(64), 3), (chess.Piece(6, True), chess.Piece(6, False), chess.Piece(rng.choice([1, 2, 3, 4, 5]), rng.random() < 0.5)), strict=True):
            board.set_piece_at(square, piece)
        board.turn, board.halfmove_clock = rng.random() < 0.5, rng.choice([0, 0, 1, 2, 30, 60, 80, 90, 96, 97, 98, 99, 100])
        if board.is_valid():
            out.append(CBoard.from_board(board))
    return out


@pytest.mark.parametrize("rule", ["threefold", "claimable"])
def test_a_leaf_without_a_dtz_is_answered_as_with_one(monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    table, reads = tb.new_tablebase(), [0]
    table.add_directory(str(TABLES))
    make = partial(tb.SyzygyProbe, str(TABLES), max_pieces=3, rule50_aware=True, tablebase=table, draw_rule=rule, c_prober=True)
    every, needed, leaves = make(), make(dtz_where_needed=True), _leaves(4000)
    assert every.c_tables is not None
    real = _tb_ext.probe_dtz

    def dtz(board: Any) -> Any:
        reads[0] += 1
        return real(board)

    monkeypatch.setattr(_tb_ext, "probe_dtz", dtz)
    answers = []
    for probe in (every, needed):
        reads[0] = 0
        wdl, solved = np.full((len(leaves), 3), 7.0, dtype=np.float32), np.zeros(len(leaves), dtype=np.int8)
        hits = probe.apply(leaves, wdl, solved_out=solved)
        answers.append((hits, wdl.tobytes(), solved.tobytes(), reads[0]))
    assert answers[0][:3] == answers[1][:3]
    assert 0 < answers[1][3] < answers[0][3]
    assert len({*np.frombuffer(answers[0][2], dtype=np.int8).tolist()}) == 4  # won, lost, drawn and left open


def test_a_leaf_whose_dtz_is_needed_and_missing_is_asked_of_the_other_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = tb.get_c_label_tablebase(str(TABLES))[0]
    assert handle is not None
    won = CBoard.from_board(chess.Board("8/8/8/4k3/8/8/8/KQ6 w - - 9 60"))
    assert handle.probe_wdl_dtz_cboard(won) == handle.probe_wdl_dtz_cboard(won, wdl_decides=lambda _: False)
    assert handle.probe_wdl_dtz_cboard(won, wdl_decides=lambda wdl: wdl == 2) == (2, None)
    monkeypatch.setattr(label_tables._tb_ext, "probe_dtz", lambda _: None)
    assert handle.probe_wdl_dtz_cboard(won) is handle.probe_wdl_dtz_cboard(won, wdl_decides=lambda _: False) is None
    assert handle.probe_wdl_dtz_cboard(won, wdl_decides=lambda _: True) == (2, None)
    monkeypatch.setattr(label_tables._tb_ext, "probe_wdl", lambda _: None)
    assert handle.probe_wdl_dtz_cboard(won, wdl_decides=lambda _: True) is None
    with pytest.raises(ValueError, match="only by the C prober"):
        tb.SyzygyProbe(str(TABLES), dtz_where_needed=True)


# ---------------------------------------------------------------- the graphs' check

def _bound(every: int) -> tuple[Any, Any, list[int]]:
    """An evaluator with graphs, without a card: only what they are bound to is real."""
    net, checks = torch.nn.Linear(3, 2), [0]
    ev: Any = object.__new__(DirectGPUEvaluator)
    graphs: Any = object.__new__(inference._EagerForwardGraphs)
    ev.__dict__.update(model=net, _eager_graphs=graphs)
    graphs.__dict__.update(_owner=ev, _graphs={1: "a graph"}, _pool=None, _binding=None, recaptures=0, _tensors=[], _tensors_model=None, _tensors_generation=-1, _calls_since_walk=0, walks=0)
    real = graphs._binding_key

    def key() -> Any:
        checks[0] += 1
        return real()

    graphs._binding_key = key
    ev.check_graphs_every(every)
    return ev, graphs, checks


@pytest.mark.parametrize(("every", "looks"), [(1, 130), (64, 3)])
def test_how_often_the_graphs_are_checked(every: int, looks: int) -> None:
    ev, graphs, checks = _bound(every)
    for _ in range(130):
        graphs._check_binding()
    assert checks[0] == looks
    assert graphs.walks == 3  # every check walks through the whole net again when there are few of them
    assert ev.graphs_held()
    assert graphs._graphs
    graphs.check_next()
    graphs._check_binding()
    assert checks[0] == looks + 2  # graphs_held asks, too


def test_graphs_that_are_bound_to_nothing_yet_are_looked_at_whatever_was_counted() -> None:
    _, graphs, checks = _bound(64)
    graphs._unchecked = 0
    graphs._check_binding()
    assert checks[0] == 1
    assert graphs._binding is not None


@pytest.mark.parametrize("found", [False, True])
@pytest.mark.parametrize("moves", [
    lambda net: setattr(net, "weight", torch.nn.Parameter(net.weight.detach().clone())), lambda net: net._parameters.update(bias=torch.nn.Parameter(net.bias.detach().clone())),
    lambda net: setattr(net, "_inference_only", True), lambda net: setattr(net.weight, "data", net.weight.data.clone())],
    ids=["another parameter", "one that no hook sees", "another flag", "another place"])
def test_weights_that_moved_between_two_checks_are_found_at_the_end(monkeypatch: pytest.MonkeyPatch, moves: Any, found: bool) -> None:
    """Whether a later check has found it and captured again, or none came before the last game was over."""
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "a pool")
    ev, graphs, _ = _bound(64)
    graphs._check_binding()
    with torch.no_grad():
        ev.model.weight.add_(1.0)  # in place, as a net that takes new weights
    assert ev.graphs_held()
    moves(ev.model)
    for _ in range(64 if found else 3):
        graphs._check_binding()
    assert graphs.recaptures == found
    assert not ev.graphs_held()


def test_only_a_player_that_drops_checks_its_graphs_rarely(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []

    class Built:
        def __init__(self, *_: Any, **__: Any) -> None:
            asked.append(0)

        def check_graphs_every(self, n: int) -> None:
            asked.append(n)

    monkeypatch.setattr(inference, "DirectGPUEvaluator", Built)
    for drop in (False, True):
        collect._evaluator(None, _settings(device="cuda", drop_unread=drop))
    assert asked == [0, 0, collect.GRAPH_CHECK_EVERY]
    assert collect.GRAPH_CHECK_EVERY == 64


@pytest.mark.parametrize("drop", [False, True])
def test_a_player_whose_graphs_did_not_hold_ends_with_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop: bool) -> None:
    """Of one that looks at every forward that is no fault: it captured again."""
    net = tiny_model(1)
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    monkeypatch.setattr(collect, "_own_network", lambda *_, **__: (net, DirectGPUEvaluator(net, device="cpu", max_batch=2048, use_amp=False, legal_bf16=False), "cpu", None))
    monkeypatch.setattr(DirectGPUEvaluator, "graphs_held", lambda _: False)
    with pytest.raises(RuntimeError, match="the net's weights moved while it played") if drop else contextlib.nullcontext():
        _collects(tmp_path, _settings(games=2, concurrency=2, search_heads_only=False, drop_unread=drop), BOOK)


# ---------------------------------------------------------------- records and refusals

def test_off_leaves_every_record_as_it_was(tmp_path: Path) -> None:
    off, on, starts = _settings(), _settings(drop_unread=True), tmp_path / "x"
    starts.write_text("")
    assert collect.CollectSettings(games=2).drop_unread is GameConfig().drop_unread is False
    assert COLLECT_SETTINGS_ADDED_SINCE["drop_unread"] is simple_rl_loop.ADDED_SINCE_PINNING["drop_unread"] is False
    old, new = (collect._plan(s, 1, starts, [], None) for s in (off, on))
    assert "drop_unread" not in json.dumps(old)
    assert new["settings"] == {**old["settings"], "drop_unread": True}
    assert settings_diff({"config": old}, off) == settings_diff({"config": new}, on) == {}
    assert settings_diff({"config": old}, on) == {"drop_unread": {"source": False, "arm": True}}
    arch = asdict(ModelConfig())
    shown = [collect.recorded_dataclasses(collect.build_configs(s, arch, starts)) for s in (off, on)]
    assert "drop_unread" not in shown[0]["game"]
    assert shown[1] == {**shown[0], "game": {**shown[0]["game"], "drop_unread": True}}


@pytest.mark.parametrize(("change", "said"), [
    ({"drop_unread": 1}, "must be true or false"), ({"carry_games": True, "tree_reuse": False}, "with --carry-games is refused"),
    ({"collect_evaluator": "shared", "collect_procs": 2}, "only been tried with --collect-evaluator per-process")])
def test_what_it_does_not_go_with_is_refused(change: dict[str, Any], said: str) -> None:
    collect.validate_settings(_settings(drop_unread=True))
    with pytest.raises(ValueError, match=said):
        collect.validate_settings(_settings(**{"drop_unread": True, **change}))


def test_a_harvest_reads_every_record() -> None:
    with pytest.raises(ValueError, match="the harvest reads every ply's record"):
        GameConfig(drop_unread=True, blindspot_harvest_out_path="x")


def test_the_loop_has_an_option_for_it_and_pins_it(tmp_path: Path) -> None:
    without, asked = _args(), _args("--drop-unread")
    assert simple_rl_loop.collect_settings(without).drop_unread is False
    assert simple_rl_loop.collect_settings(asked).drop_unread is True
    path = tmp_path / simple_rl_loop.RUN_CONFIG
    simple_rl_loop.check_run_config(without, tmp_path)
    assert "drop_unread" not in json.loads(path.read_text())["settings"]
    with pytest.raises(SystemExit, match="drop_unread"):
        simple_rl_loop.check_run_config(asked, tmp_path)
    path.unlink()
    simple_rl_loop.check_run_config(asked, tmp_path)
    assert json.loads(path.read_text())["settings"]["drop_unread"] is True


def test_a_kept_process_that_ran_otherwise_is_played_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    settings = _settings(games=2, concurrency=2, drop_unread=True)

    def ends(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(collect, "_merge_procs", ends)  # every process is done, and nothing is sealed
    with pytest.raises(KeyboardInterrupt):
        _collects(tmp_path, settings, BOOK)
    gen = tmp_path / "run_True/gen_0001/collect"
    spec = collect.proc_specs(settings, gen_dir=gen, generation=1, checkpoint=tmp_path / "net.pt", openings=[])[0]
    assert collect._spec_state(spec)[1] is not None
    state, done, why = collect._spec_state(replace(spec, settings=replace(settings, drop_unread=False)))
    assert (state, done) == ("damaged", None)
    assert str(why).endswith("disagrees with --drop-unread")
