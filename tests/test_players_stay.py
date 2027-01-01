"""Collect processes that stay for several generations (simple_rl/players_ahead.py, ``Crew(stays=True)``): every generation is the one that fresh processes play, and a player that is
lost, hangs or is late ends the crew and nothing that is sealed. That a crew which does not stay is what it was: tests/test_players_ahead.py."""
from __future__ import annotations

import contextlib
import gc
import json
import os
import re
import shutil
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.connection import wait
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.simple_rl import collect, players_ahead
from chess_anti_engine.simple_rl import compiled_forward as cf
from chess_anti_engine.simple_rl.common import sha256_file, stage_done
from chess_anti_engine.simple_rl.players_ahead import Crew, Part
from scripts import run_block, run_checks
from scripts.simple_rl_collect_gates import content_digest
from scripts.tied_prepare import read
from tests.test_collect_compiled_forward import LINES, _checkpoint, _graphs, _net, _settings, _wrapped
from tests import test_players_ahead
from tests.test_players_ahead import _driver, _runs
from tests.test_players_ahead import seen as seen

sealed = test_players_ahead.before  # the fixture: a sealed first generation, and two nets
FIRST = 2  # the first generation after it
loaded_net = pytest.mark.parametrize("sealed", [cf.MODULE], indirect=True)  # for what does not go by how the network runs


@pytest.fixture(scope="module")
def before(sealed: SimpleNamespace) -> SimpleNamespace:
    """The sealed generation and what the later ones play by: with fast moves among the others, and a compiled net without compile helpers, as in the line."""
    line: dict[str, Any] = {"full_prob": 0.5, "fast_sims": 4, "forward_helpers": sealed.settings.forward_form == cf.MODULE}
    return SimpleNamespace(root=sealed.root, nets=sealed.nets, settings=replace(sealed.settings, **line))


# ---------------------------------------------------------------- the generations

def _nets(before: SimpleNamespace, at: Path) -> list[Path]:
    """Three nets that take turns."""
    return [*before.nets, at / "net3.pt" if (at / "net3.pt").exists() else _checkpoint(at / "net3.pt", 3)]


def _gen(at: Path, g: int) -> Path:
    return at / f"run/gen_{g:04d}/collect"


def _asks(before: SimpleNamespace, at: Path, g: int) -> dict[str, Any]:
    return {"gen_dir": _gen(at, g), "generation": g, "checkpoint": _nets(before, at)[g % 3], "train_jsonl": at / "train.jsonl", "settings": before.settings}


def _drawn(before: SimpleNamespace, at: Path, g: int) -> Part:
    """What generation ``g`` plays, in a folder that its job has made."""
    _gen(at, g).parent.mkdir(exist_ok=True)
    return Part.drawn(**_asks(before, at, g))


def _collects(before: SimpleNamespace, at: Path, g: int, crew: Crew | None = None, beside: bool = False) -> dict[str, Any]:
    """Generation ``g``, sealed; by a crew whose processes stay, also idle after it. ``beside``: it is sealed before they say so."""
    if not beside:
        return collect.collect_generation(**_asks(before, at, g), crew=crew)
    with collect.Leaving() as leaving:
        stats = collect.collect_generation(**_asks(before, at, g), crew=crew, leaving=leaving)
        assert stage_done(_gen(at, g))
        leaving.gone()
    return stats


def _copy(before: SimpleNamespace, to: Path) -> Path:
    shutil.copytree(before.root, to)
    return to


def _crew(before: SimpleNamespace, at: Path) -> Crew:
    return Crew.of(_gen(at, 1), 1, before.nets[0], before.settings, stays=True)


#: What a clock or the run's own path gives, or what holds the time at which a file was written; and what says how a generation came to its players.
APART = {"wall_seconds", "active_seconds", "started_at", "games_per_hour", "rows_per_second", "slowest_process_wall_seconds", "slowest_process_active_seconds", "start_s", "written_unix",
         "path", "opening_fen_list_path", "loaded_ahead", "played_ahead", "stays"}


def _sealed(gen: Path) -> dict[str, Any]:
    """All that a collect has left, but for ``APART``. The rows are compared by what they hold, because their files say when they were written."""
    def steady(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: steady(v) for k, v in x.items() if k not in APART}
        return [steady(v) for v in x] if isinstance(x, list) else x

    stats, manifest = read(gen / "stats.json"), read(gen / "manifest.json")
    del manifest["outputs"]["shards"]["sha256"]
    return {**{k: x for k, x in content_digest(gen).items() if k != "collect_dir"}, "files": sorted(p.name for p in gen.iterdir() if p.name != collect.PLAYERS_IDLE),
            "starts": (gen / "starts.txt").read_text(), "stats": json.dumps(steady(stats), sort_keys=True), "manifest": json.dumps(steady(manifest), sort_keys=True)}


def _plays(before: SimpleNamespace) -> range:
    """The generations of a test: more of them with the loaded net, which takes no time to compile."""
    return range(FIRST, FIRST + (8 if before.settings.forward_form == cf.MODULE else 5))


@pytest.fixture(scope="module")
def fresh(before: SimpleNamespace, tmp_path_factory: pytest.TempPathFactory) -> dict[int, dict[str, Any]]:
    """What processes make that start for each generation."""
    at = _copy(before, tmp_path_factory.mktemp("fresh") / "at")
    for g in _plays(before):
        stats = _collects(before, at, g)
        assert not any("stays" in x for x in (stats, *stats["procs"]))
        assert 0 < stats["rows"] < stats["games"] * stats["mean_plies_after_book"]  # the rest were fast moves
    made = {g: _sealed(_gen(at, g)) for g in _plays(before)}
    assert len({x["content_sha256"] for x in made.values()}) == len(made)  # a comparison that sees nothing would not tell them apart
    return made


@pytest.mark.parametrize("sealed", [*cf.FORMS, {"forward_form": cf.LEAN16_COMPILED, "packed_input": True}], indirect=True, ids=[*cf.FORMS, "packed rows"])
def test_every_generation_of_a_crew_that_stays_is_that_of_fresh_processes(before: SimpleNamespace, fresh: dict[int, dict[str, Any]], tmp_path: Path) -> None:
    """Begun before its collect is asked for or in its turn, sealed beside the players or after them: rows, games, openings, statistics and manifest, byte for byte but for the clocks."""
    at, nets, files, compiled = _copy(before, tmp_path / "at"), _nets(before, tmp_path), [], before.settings.forward_form != cf.MODULE
    held, due = before.nets[0], []
    with _crew(before, at) as crew:
        assert crew.unfit() is None
        pids = [c.pid for c in crew.children]
        if compiled:
            shutil.rmtree(at / "run" / cf.CACHE)  # a program that is not in a player already would have to be made anew
        for n, g in enumerate(_plays(before), 1):
            log, early, beside = tmp_path / f"{g}.log", n % 2 == 0, n % 3 != 0
            log.touch()
            if early:
                crew.begins(_drawn(before, at, g), str(log))
                crew.passes_on = lambda g=g: due.append((g, crew.at_rest))  # as a job that started ahead (rl_run_phase): what they said before its turn, into its log
            said = crew.says(str(log))
            stats = _collects(before, at, g, crew, beside)
            assert due == [(x, True) for x in _plays(before) if x <= g and (x - FIRST) % 2]  # once for each such generation, when all are idle
            theirs = _sealed(_gen(at, g))
            assert theirs.keys() == fresh[g].keys()
            assert [k for k in theirs if theirs[k] != fresh[g][k]] == [], g
            assert crew.unfit() is None
            # What the sealed record says of it.
            assert stats["stays"] == {"players": 2, "plays": n}
            assert ("played_ahead" in stats) is early
            if before.settings.packed_input:    # counted for this generation alone: ``_sealed`` has the fresh processes' numbers
                assert run_checks.packed_rows_sent("A", stats) > 100
            own = [p["stays"] for p in stats["procs"]]
            assert [p["plays"] for p in own] == [n, n]
            assert [set(p["compared"]) for p in own] == [{"file", "programs"} if compiled else {"file"}] * 2
            assert all(x > 20 for p in own for x in p["compared"].values())
            assert all(p["peak_rss_mib"] >= p["rss_mib"] > p["anon_mib"] > 0 for p in own)
            assert [p["loaded_ahead"]["net_sha256"] for p in stats["procs"]] == [sha256_file(held)] * 2  # the net that it had until then
            assert (said["players"], said["plays"], said["loading_seconds"] > 0) == (2, n, n == 1)
            held = nets[g % 3]
            # What says that they are idle.
            assert (_gen(at, g) / collect.PLAYERS_IDLE).exists() is beside
            assert not (_gen(at, g) / collect.PLAYERS_ENDED).exists()
            if beside:
                idle = read(_gen(at, g) / collect.PLAYERS_IDLE)["idle"]
                assert idle == {str(p): word for p, word in crew.idle.items()}
                assert {p: [w["generation"], w["plays"]] for p, w in idle.items()} == {"0": [g, n], "1": [g, n]}
            words = log.read_text()
            assert set(re.findall(r"stamp collect_net_ready generation=(\d+)", words)) == {str(g)}
            assert len(re.findall(rf"collect process [01]: idle after generation {g}, the {n}\. that it has played: .*'rss_mib': \d+.*'files': \d+", words)) == 2
            files.append([crew.idle[p]["files"] for p in (0, 1)])
        assert [c.pid for c in crew.children] == pids
        assert files[-1] == files[1]  # none is left open from one generation to the next
    assert not any(c.is_alive() for c in crew.children)


# ---------------------------------------------------------------- the leaf cache (mcts/leaf_cache.py)

ONCE = {"sims": 24, "tree_reuse": False, "repetition_draw": "in_tree_twofold", "drop_unread": True}  # as in the line, but for the number of searches: leaves that come again a ply or two later


def _row_by_row() -> None:
    """The net answers every row by itself. In a batch the answer goes by the batch's size, in the last bits, and a leaf that the cache answers makes the batch smaller."""
    from chess_anti_engine.model.transformer import ChessNet

    real = ChessNet.forward

    def forward(self: Any, x: Any, **more: Any) -> Any:
        assert not any(v is not None for v in more.values())
        rows = [real(self, x[i:i + 1]) for i in range(len(x))]
        return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}

    setattr(ChessNet, "forward", forward)


def _alone(spec: Any) -> None:
    _row_by_row()
    REAL_PROC_MAIN(spec)


def _alone_and_stays(spec: Any, *a: Any) -> None:
    _row_by_row()
    REAL_MAIN(spec, *a)


REAL_PROC_MAIN = collect._proc_main


def _forgets_nothing(spec: Any, *a: Any) -> None:
    """A player whose cache is not told of the new net in any of the three ways: it is not dropped, the change is not declared, and the token does not see it."""
    from chess_anti_engine.mcts import leaf_cache

    setattr(leaf_cache, "drop_all", leaf_cache.entries_held)
    setattr(cf, "weights_changed", lambda _: 0)
    setattr(leaf_cache, "network_token", lambda *_, **__: 7)
    REAL_MAIN(spec, *a)


def _of(before: SimpleNamespace, entries: int) -> SimpleNamespace:
    return SimpleNamespace(root=before.root, nets=before.nets, settings=replace(before.settings, **ONCE, gumbel_leaf_cache_entries=entries))


def _games(gen: Path) -> dict[str, Any]:
    return {**{k: x for k, x in content_digest(gen).items() if k != "collect_dir"}, "games": (gen / "games.jsonl").read_bytes()}


@pytest.mark.parametrize("sealed", cf.FORMS, indirect=True)
def test_players_that_stay_answer_from_their_cache_as_fresh_ones_do(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three nets in turn. Every generation is the one that fresh processes play with a cache of their own, whose counters are the same too. And of a net that gives each row the same
    answer in any batch it is the one that is played without a cache."""
    compiled, kept, none = before.settings.forward_form != cf.MODULE, _of(before, 4096), _of(before, 0)
    if not compiled:
        monkeypatch.setattr(collect, "_proc_main", _alone)
        monkeypatch.setattr(players_ahead, "_main", _alone_and_stays)
    at, fresh, off = (_copy(before, tmp_path / x) for x in ("at", "fresh", "off"))
    digests, held = set(), []
    with _crew(kept, at) as crew:
        assert crew.lost() is None
        for n, g in enumerate(range(FIRST, FIRST + 3), 1):
            log = tmp_path / f"{g}.log"
            log.touch()
            crew.says(str(log))
            stats = _collects(kept, at, g, crew, beside=True)
            _collects(kept, fresh, g)
            theirs, want = _sealed(_gen(at, g)), _sealed(_gen(fresh, g))
            assert [k for k in want if theirs[k] != want[k]] == [], g
            assert stats["leaf_cache"]["hits"] > 20
            assert (stats["leaf_cache"]["clears"], stats["leaf_cache_never_hit"], stats["stays"]["plays"]) == (0, [], n)
            assert all(p["leaf_cache"]["hits"] > 0 for p in stats["procs"])
            held.append([p["stays"]["leaf_cache"] for p in stats["procs"]])
            digests.add(want["content_sha256"])
            if not compiled:
                without = _collects(none, off, g)
                assert _games(_gen(at, g)) == _games(_gen(off, g))
                assert "leaf_cache" not in json.dumps(without["procs"][0].get("stays", {}))
                assert set(without["leaf_cache"].values()) == {0}
    assert len(digests) == 3
    assert [x["left"] for of in held for x in of] == [0] * 6
    # A loaded net goes with its generation, and its answers with it. A compiled one takes the next weights, so its answers have to be dropped.
    assert [[x["held"] > 0 for x in of] for of in held] == [[False] * 2, *[[compiled] * 2] * 2]


@pytest.mark.parametrize("sealed", [cf.LEAN16_COMPILED], indirect=True)
def test_a_cache_that_is_not_told_of_the_new_net_would_be_seen(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sensitivity of the comparison above, and of the audit. A player meets an answer of an earlier net where one of its openings comes again, which takes it a few generations."""
    monkeypatch.setattr(players_ahead, "_main", _forgets_nothing)
    kept = _of(before, 4096)
    at, fresh = (_copy(before, tmp_path / x) for x in ("at", "fresh"))
    same: list[bool] = []
    stats: dict[str, Any] = {}
    with _crew(kept, at) as crew:
        assert crew.lost() is None
        for g in range(FIRST, FIRST + 4):
            log = tmp_path / f"{g}.log"
            log.touch()
            crew.says(str(log))
            stats = _collects(kept, at, g, crew)
            _collects(kept, fresh, g)
            same.append(_games(_gen(at, g)) == _games(_gen(fresh, g)))
    assert same[0]
    assert not all(same[1:]), same
    phase = _phase(tmp_path, forward_form=cf.LEAN16_COMPILED, gumbel_leaf_cache_entries=4096)
    with pytest.raises(ValueError, match="kept in their leaf caches of the net before"):
        phase.players_stayed(stats)


def test_each_way_of_telling_the_cache_is_enough(seen: list[int]) -> None:
    """A running net that takes other weights: the caches are dropped, the change is declared, and the token sees the weights by itself."""
    from chess_anti_engine.mcts import leaf_cache
    from chess_anti_engine.weights_generation import generation

    def token() -> int:
        return leaf_cache.network_token(leaf_cache.network_identity(ev)[1], policy_temp=1.0, transport="dense")

    ev = DirectGPUEvaluator(_wrapped(FastForward(_net(5)), seen), device="cpu", max_batch=8, use_amp=False, legal_bf16=False, compiled_sizes=(4, 8))
    first, table = token(), leaf_cache.cache_for(ev.model, 64)
    assert token() == first
    assert leaf_cache.cache_for(ev.model, 64) is table
    was = generation(ev.model)
    cf.takes(ev, _net(6))
    assert generation(ev.model) == was + 1
    assert token() != first
    second = token()
    with torch.no_grad():
        next(iter(ev.model.parameters())).mul_(1.5)
    assert token() != second
    assert leaf_cache.drop_all() == leaf_cache.entries_held() == 0
    assert leaf_cache.cache_for(ev.model, 64) is not table


# ---------------------------------------------------------------- the weights and the counters

def test_a_net_is_compared_with_its_file_bit_by_bit(tmp_path: Path) -> None:
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    file = _checkpoint(tmp_path / "net.pt", 2)
    net = load_model_from_checkpoint(file)
    assert cf.as_in_the_file(net, file) == len(net.state_dict()) > 20
    with pytest.raises(RuntimeError, match="is not the one in"):
        cf.as_in_the_file(net, _checkpoint(tmp_path / "other.pt", 3))
    less = torch.load(file, weights_only=True)
    name = next(iter(less["model"]))
    del less["model"][name]
    torch.save(less, tmp_path / "less.pt")
    with pytest.raises(RuntimeError, match=re.escape(f"less.pt: {name}") + "$"):
        cf.as_in_the_file(net, tmp_path / "less.pt")
    for name, w in net.state_dict().items():
        if w.is_floating_point() and w.numel():
            was = w.reshape(-1)[-1].clone()
            with torch.no_grad():
                w.reshape(-1)[-1:].copy_(torch.nextafter(was, was + 1))
            with pytest.raises(RuntimeError, match=re.escape(f"not the one in {file}: {name}")):
                cf.as_in_the_file(net, file)
            with torch.no_grad():
                w.reshape(-1)[-1:].copy_(was)
    assert cf.as_in_the_file(net, file)


def test_the_same_bits() -> None:
    nan = torch.tensor(float("nan"))
    assert not cf._same_bits(nan, nan.clone())  # no weight is that: the same bits would let a bad file through
    assert not cf._same_bits(torch.zeros(2, 3), -torch.zeros(2, 3))
    assert not cf._same_bits(torch.zeros(2, dtype=torch.float16), torch.zeros(2))
    for kind in (torch.float16, torch.float32, torch.float64, torch.int64, torch.bool):
        x = torch.tensor([[0, 1, 1], [1, 0, 1]]).to(kind).t()
        assert cf._same_bits(x, x.contiguous())
        assert not cf._same_bits(x, 1 - x if kind != torch.bool else ~x)


@pytest.mark.parametrize("fault", [lambda t, new: t, lambda t, new: t.set_(new.nextafter(new + 1)), lambda t, new: t.set_(torch.where(new == 0, -new, new))],
                         ids=["not written", "the next number", "the other zero"])
def test_one_tensor_that_was_not_written_as_it_is_ends_the_player(seen: list[int], monkeypatch: pytest.MonkeyPatch, fault: Callable[[Any, Any], Any]) -> None:
    """Whichever it is. Nets that follow on each other are so near that the check of the answers would let them pass for each other."""
    def another() -> Any:
        net = _net(6)
        with torch.no_grad():
            for w in net.parameters():
                w.reshape(-1)[0] = 0.0
        return net

    running, real = DirectGPUEvaluator(_wrapped(FastForward(_net(5)), seen), device="cpu", max_batch=8, use_amp=False, legal_bf16=False, compiled_sizes=(4, 8)), torch.Tensor.copy_
    n, new = cf.takes(running, another()), FastForward(another())
    assert n == len([*new.parameters(), *new.buffers()]) > 20
    named = [k for k, w in (*new.named_parameters(), *new.named_buffers()) if w.is_floating_point() and bool((w == 0).any())]
    assert len(named) > 5
    for name in named:
        cf.takes(running, _net(5))
        model: Any = running.model
        t = dict(model._orig_mod.named_parameters())[name]
        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "copy_", lambda self, x, *a, t=t, **k: fault(self, x) if self is t else real(self, x, *a, **k))
            with pytest.raises(cf.NotCompiled, match=re.escape(f"did not take the new weights: {name}") + "$"):
                cf.takes(running, another())


@pytest.mark.parametrize("form", cf.FORMS)
def test_every_part_goes_the_whole_way_of_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    """In this process, up to the check of the answers: the seed is set, the loaded net compared with its file, and the running one takes it, counts anew and answers."""
    class Enough(Exception):
        pass

    did: list[Any] = []
    running: Any = SimpleNamespace(model=object())
    monkeypatch.setattr(cf, "as_in_the_file", lambda net, file: did.append(("file", net, file)) or 40)
    monkeypatch.setattr(cf, "takes", lambda ev, net: did.append(("takes", ev, net)) or 30)
    monkeypatch.setattr(cf, "counts_anew", lambda ev: did.append(("counts anew", ev)))

    def answers(*a: Any) -> Any:
        raise Enough(torch.initial_seed(), a[0])

    monkeypatch.setattr(cf, "start", answers)
    monkeypatch.setattr(collect, "_evaluator", answers)  # of the loaded net, which is built anew
    monkeypatch.setattr(cf, "exact_answers", lambda *_: None)
    net = _checkpoint(tmp_path / "net.pt", 2)
    for g, plays in ((2, 1), (3, 2), (4, 3)):
        spec = collect.proc_specs(_settings(forward_form=form, forward_helpers=form == cf.MODULE), gen_dir=tmp_path / f"run/gen_{g:04d}/collect", generation=g, checkpoint=net,
                                  openings=[{"line": x} for x in LINES])[1]
        torch.manual_seed(1)
        ahead = players_ahead.Loaded(None if form == cf.MODULE else running, {}, plays)
        with pytest.raises(Enough) as got:
            collect._play_proc(spec, checkpoint_sha256="0" * 64, ahead=ahead)
        (_, loaded, file), *more = did
        assert file == net
        assert got.value.args == (spec.seed & 0xFFFFFFFF, loaded if form == cf.MODULE else running)
        assert more == ([] if form == cf.MODULE else [("takes", running, loaded), ("counts anew", running)])
        assert ahead.compared == ({"file": 40} if form == cf.MODULE else {"file": 40, "programs": 30})
        did.clear()


def test_the_counters_of_an_evaluator_start_again_with_each_generation(seen: list[int]) -> None:
    """All that ``cuda_graph_stats`` counts, as in an evaluator that was built for it. The card's graphs are stood in for."""
    def built() -> Any:
        ev: Any = DirectGPUEvaluator(_wrapped(FastForward(_net(5)), seen), device="cpu", max_batch=20, use_amp=False, legal_bf16=False, compiled_sizes=(2, 4, 8))
        ev._eager_graphs = _graphs(ev, lambda x: (x[:, :1], x[:, :1]))
        return ev

    def plays(ev: Any, calls: int) -> dict[str, int]:
        for n in (2, 4, 8):  # as compiled_forward.start
            ev._eager_graphs.run(torch.zeros(n, 1))
        for _ in range(calls):
            ev._eager_graphs.run(torch.zeros(3, 1))
            ev._chunk_spans(20)
        return dict(ev.cuda_graph_stats)

    stays, first, second = built(), built(), built()
    assert plays(stays, 5) == plays(first, 5)
    for k in ("recaptures", "eager_over_max_rows", "eager_over_max_graphs"):
        setattr(stays._eager_graphs, k, 3)
    stays._eager_relations_forwards = 3
    cf.counts_anew(stays)
    want = plays(second, 2)
    assert plays(stays, 2) == want
    assert {k for k, x in want.items() if x} >= {"replays", "captures", "graphs", "chunked_forwards", "forward_chunks"}


# ---------------------------------------------------------------- a player that is lost, hangs or is late

@pytest.fixture
def soon(monkeypatch: pytest.MonkeyPatch) -> None:
    """A player that hangs is found, and one that does not answer a stop is killed, within a moment."""
    stops = collect._stop_children
    monkeypatch.setattr(collect, "_stop_children", lambda children, grace_s=0.5: stops(children, grace_s))
    monkeypatch.setattr(players_ahead, "SILENT_S", 4.0)
    monkeypatch.setattr(players_ahead, "LATE_S", 1.0)


@loaded_net
def test_whoever_gives_signs_of_life_is_no_hang(before: SimpleNamespace, tmp_path: Path) -> None:
    """However long it plays. The players are stopped here, and their journals written for them: twice the limit with a line at every look, and then none."""
    at, long = _copy(before, tmp_path / "at"), SimpleNamespace(nets=before.nets, settings=replace(before.settings, sims=400))
    with _crew(long, at) as crew:
        assert crew.lost() is None
        crew.begins(_drawn(long, at, FIRST))
        journals = [_gen(at, FIRST) / f"procs/0{p}/journal.jsonl" for p in (0, 1)]
        _until(lambda: all(j.exists() for j in journals))
        for c in crew.children:
            assert c.pid is not None
            os.kill(c.pid, signal.SIGSTOP)

        def look() -> str | None:
            crew._looked -= players_ahead.LOOK_S
            return crew.lost()

        looks = round(players_ahead.SILENT_S / players_ahead.LOOK_S)
        for _ in range(2 * looks):
            for j in journals:
                with j.open("a") as f:
                    f.write("\n")
            assert look() is None
        assert [look() for _ in range(looks)] == [None] * looks
        assert look() == "collect process 0 has written nothing for 305 s"


@loaded_net
def test_whoever_waits_for_players_hears_of_their_word(before: SimpleNamespace, tmp_path: Path) -> None:
    """At once: players that stay do not end, and nothing else would wake the one that waits."""
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        assert crew.lost() is None
        crew.begins(_drawn(before, at, FIRST))
        heard = wait(crew.at_play(), timeout=60)
        assert heard
        assert all(x in crew.links for x in heard)
        _until(lambda: crew.lost() or crew.at_rest)
        assert crew.at_play() == [c.sentinel for c in crew.children]


@loaded_net
@pytest.mark.usefixtures("soon")
def test_nobody_waits_for_a_player_that_does_not_read_its_part(before: SimpleNamespace, tmp_path: Path) -> None:
    """The part is larger than what a pipe holds."""
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        _collects(before, at, FIRST, crew)
        part = _drawn(before, at, FIRST + 1)
        large = replace(part, specs=[replace(s, pause_markers=tuple(f"/nowhere/{i:060d}" for i in range(4000))) for s in part.specs])
        child = crew.children[1]
        assert child.pid is not None
        os.kill(child.pid, signal.SIGSTOP)
        gives = threading.Thread(target=crew.begins, args=(large,), daemon=True)
        gives.start()
        gives.join(30)
        assert not gives.is_alive()
        _until(crew.lost)
        assert str(crew.lost()).startswith("collect process 1 has written nothing for ")
    assert not any(c.is_alive() for c in crew.children)


OVER = "over.json"  # beside the run's generations: what a player does between its last record and its word that it is idle, {number: "waits", until it says otherwise, or its exit code}


def _ends_otherwise(spec: Any, *a: Any) -> None:
    """A player that may never come to say that it is idle."""
    def says() -> Any:
        with contextlib.suppress(FileNotFoundError):
            return json.loads((Path(spec.run_dir) / OVER).read_text()).get(str(spec.proc))
        return None

    def over() -> None:
        while (does := says()) == "waits":
            time.sleep(0.01)
        if does is not None:
            os._exit(does)

    setattr(players_ahead, "gc", SimpleNamespace(collect=over))
    REAL_MAIN(spec, *a)


REAL_MAIN = players_ahead._main


def _does(at: Path, **does: Any) -> None:
    (at / "new").write_text(json.dumps({k.removeprefix("p"): x for k, x in does.items()}))
    (at / "new").replace(at / "run" / OVER)


def _until(true: Callable[[], Any], seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < deadline
        time.sleep(0.002)


def _still_sealed(before: SimpleNamespace, at: Path, crew: Crew, g: int, fresh: dict[int, dict[str, Any]]) -> None:
    """The crew that lost a player is over, all generations before ``g`` are sealed, and with nothing but them fresh processes make ``g``."""
    crew.end()
    assert not any(c.is_alive() for c in crew.children)
    assert all(_sealed(_gen(at, x)) == fresh[x] for x in range(FIRST, g))
    assert not stage_done(_gen(at, g))
    if _gen(at, g).exists():
        _gen(at, g).rename(at / "aside")
    _collects(before, at, g)
    assert _sealed(_gen(at, g)) == fresh[g]


@loaded_net
@pytest.mark.usefixtures("soon")
@pytest.mark.parametrize("sign", [signal.SIGKILL, signal.SIGSTOP], ids=["lost", "hangs"])
@pytest.mark.parametrize("stage", ["loading", "waiting", "playing", "idle"])
def test_a_player_that_is_lost_or_hangs_at_any_stage(before: SimpleNamespace, fresh: dict[int, dict[str, Any]], tmp_path: Path, stage: str, sign: signal.Signals) -> None:
    at, g = _copy(before, tmp_path / "at"), FIRST + (stage == "idle")
    with _crew(before, at) as crew:
        child = crew.children[1]
        assert child.pid is not None
        if stage != "loading":
            assert crew.lost() is None
        if stage == "idle":
            _collects(before, at, FIRST, crew)
            assert crew.at_rest
        if stage == "playing":
            crew.begins(_drawn(before, at, g))
            _until((_gen(at, g) / "procs/01/journal.jsonl").exists)
            assert crew.unfit() == f"generation {g} is still theirs"
        os.kill(child.pid, sign)
        if sign == signal.SIGKILL:
            child.join()
            doing = "ended while it loaded (exit code -9)" if stage == "loading" else f"ended while they {'played' if stage == 'playing' else 'waited'} (process, exit code): [(1, -9)]"
        else:  # one that waits, or is idle, is not missed before it is given its part
            doing = "has not loaded after 4 s" if stage == "loading" else "has written nothing for "
        with pytest.raises(RuntimeError, match=re.escape(doing)):
            _collects(before, at, g, crew)
        _still_sealed(before, at, crew, g, fresh)


@loaded_net
@pytest.mark.usefixtures("soon")
@pytest.mark.parametrize(("does", "why"), [(3, r"ended while they played \(process, exit code\): \[\(1, 3\)\]"), (0, r"ended while they played \(process, exit code\): \[\(1, 0\)\]"),
                                           ("waits", "collect process 1 has not said for [1-9] s after its last record that it is idle")], ids=["fails", "ends", "hangs"])
@pytest.mark.parametrize("beside", [False, True])
def test_a_player_that_never_says_that_it_is_idle(before: SimpleNamespace, fresh: dict[int, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, does: Any, why: str, beside: bool,
                                                  capfd: pytest.CaptureFixture[str]) -> None:
    """It has written its last record. With 0 too: processes that stay do not end. A seal that was made meanwhile is taken back."""
    monkeypatch.setattr(players_ahead, "_main", _ends_otherwise)
    at = _copy(before, tmp_path / "at")
    gen = _gen(at, FIRST + 1)

    def before_the_seal() -> None:
        _does(at, p1=does)
        _collects(before, at, FIRST + 1, crew)

    def after_the_seal() -> None:
        _does(at, p1="waits")
        with collect.Leaving() as leaving:
            collect.collect_generation(**_asks(before, at, FIRST + 1), crew=crew, leaving=leaving)
            assert stage_done(gen)
            crew._over.clear()  # nobody need have looked between its last record and the seal, which took that record's folder away
            _does(at, p1=does)
            if does != "waits":
                crew.children[1].join()
            leaving.gone()

    with _crew(before, at) as crew:
        _collects(before, at, FIRST, crew, beside)
        with pytest.raises(RuntimeError, match=why):
            (after_the_seal if beside else before_the_seal)()
        assert not any(c.is_alive() for c in crew.children)
        assert not stage_done(gen)
        assert (gen / collect.PLAYERS_FAILED).exists() is beside
        assert not (gen / collect.PLAYERS_IDLE).exists()
        assert f"[simple_rl] generation {FIRST + 1}: collect process" in capfd.readouterr().out  # said before anybody waits for the ends
        _still_sealed(before, at, crew, FIRST + 1, fresh)


@loaded_net
@pytest.mark.usefixtures("soon")
def test_whoever_forgets_to_wait_for_them_is_told_all_the_same(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At the end of the block, and by the look between."""
    monkeypatch.setattr(players_ahead, "_main", _ends_otherwise)
    at = _copy(before, tmp_path / "at")

    def job(looks: bool) -> None:
        _does(at, p0="waits", p1="waits")
        with _crew(before, at) as crew, collect.Leaving() as leaving:
            collect.collect_generation(**_asks(before, at, FIRST), crew=crew, leaving=leaving)
            leaving.looks()  # nothing to say yet
            assert stage_done(_gen(at, FIRST))
            _does(at, p0="waits", p1=3)
            crew.children[1].join()
            if looks:
                leaving.looks()
                pytest.fail("the look did not see it")

    for looks in (False, True):
        with pytest.raises(RuntimeError, match=re.escape("[(1, 3)], after the last record of all")):
            job(looks)
        assert not stage_done(_gen(at, FIRST))
        shutil.rmtree(_gen(at, FIRST))


@loaded_net
def test_a_pause_is_no_hang(before: SimpleNamespace, fresh: dict[int, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of the players, or of whoever waits for them."""
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        assert crew.lost() is None
        monkeypatch.setattr(players_ahead, "SILENT_S", 3.0)
        (at / "run/PAUSE").touch()
        crew.begins(_drawn(before, at, FIRST))
        _until(lambda: all((_gen(at, FIRST) / f"procs/0{p}" / collect.PAUSED_ACK).exists() for p in (0, 1)))
        until = time.monotonic() + 5
        while time.monotonic() < until:
            assert crew.lost() is None
            time.sleep(0.1)
        monkeypatch.setattr(players_ahead, "SILENT_S", 300.0)
        (at / "run/PAUSE").unlink()
        stats = _collects(before, at, FIRST, crew)
        assert min(p["paused_seconds"] for p in stats["procs"]) > 4
        assert _sealed(_gen(at, FIRST))["content_sha256"] == fresh[FIRST]["content_sha256"]
        crew.begins(_drawn(before, at, FIRST + 1))
        crew._looked -= 1000  # as if this process had been stopped for so long
        assert crew.lost() is None


@loaded_net
def test_a_stop_ends_a_generation_unsealed(before: SimpleNamespace, tmp_path: Path) -> None:
    """As without players that stay: no new game is dealt, and what was dealt is kept."""
    at, one = _copy(before, tmp_path / "at"), SimpleNamespace(nets=before.nets, settings=replace(before.settings, concurrency=1))
    for beside in (False, True):
        with _crew(one, at) as crew:
            assert crew.lost() is None
            (at / "run/STOP").touch()
            with pytest.raises(collect.CollectDrained, match="2 of 4 games dealt, every dealt game finished"):
                _collects(one, at, FIRST, crew, beside)
        assert not any(c.is_alive() for c in crew.children)
        assert not stage_done(_gen(at, FIRST))
        shutil.rmtree(_gen(at, FIRST))


# ---------------------------------------------------------------- what is refused

@loaded_net
def test_what_they_cannot_be_given(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, log, new = _copy(before, tmp_path / "at"), tmp_path / "log", tmp_path / "new"
    log.touch()
    new.touch()
    with pytest.raises(ValueError, match="carried games have none: they have to be off"):
        Crew.of(_gen(at, 1), 1, before.nets[0], replace(before.settings, carry_games=True, tree_reuse=False), stays=True)
    with _crew(before, at) as crew:
        assert crew.lost() is None
        crew.says(str(log))
        _collects(before, at, FIRST, crew)
        part = _drawn(before, at, FIRST + 1)
        with pytest.raises(ValueError, match=re.escape(f"they would go on writing into {log}")):
            crew.begins(part)
        with monkeypatch.context() as m:
            m.setattr(collect, "code_identity", lambda: {"git_sha": "another"})
            assert str(crew.unfit()).startswith("they have loaded other code than what is there now")
            with pytest.raises(RuntimeError, match="other code"):
                crew.begins(part, str(new))
            with pytest.raises(RuntimeError, match="other code"):
                crew.plays(part.specs)
        with pytest.raises(RuntimeError, match="loaded for other settings"):
            crew.begins(replace(part, specs=[replace(s, settings=replace(s.settings, sims=9)) for s in part.specs]), str(new))
        assert not _gen(at, FIRST + 1).exists()
        crew.begins(part, str(new))
        for again in (lambda: crew.begins(part, str(new)), lambda: crew.plays(part.specs)):
            with pytest.raises(RuntimeError, match=f"generation {FIRST + 1} is still theirs"):
                again()
        _until(lambda: crew.lost() is not None or crew.at_rest)
        assert crew.unfit() == f"generation {FIRST + 1} is still theirs"  # all of it is played, and nobody has collected it
        _collects(before, at, FIRST + 1, crew)
        assert crew.unfit() is None


@loaded_net
def test_the_log_of_a_generation_is_closed_after_it(before: SimpleNamespace, tmp_path: Path) -> None:
    """Whichever way the next part comes, and whatever the log is called."""
    at, words, log = _copy(before, tmp_path / "at"), tmp_path / "words", tmp_path / "2.log"
    for x in (words, log):
        x.touch()
    (tmp_path / "alias").symlink_to(log)
    closed = "they would go on writing into {}, the log of a generation that they have played"
    with _crew(before, at) as crew:
        assert crew.lost() is None
        crew.begins(_drawn(before, at, FIRST), str(words))
        crew.says(str(log))  # as a job that started ahead: at its turn it has a log of its own
        _collects(before, at, FIRST, crew)
        part, was = _drawn(before, at, FIRST + 1), [x.read_text() for x in (words, log)]
        assert was[0]
        for output, named in ((None, log), (log, log), (words, words), (tmp_path / "alias", tmp_path / "alias")):
            with pytest.raises(ValueError, match=re.escape(closed.format(named))):
                crew.begins(part, None if output is None else str(output))
        assert not _gen(at, FIRST + 1).exists()
        with pytest.raises(ValueError, match=re.escape(closed.format(log))):  # given at its turn
            _collects(before, at, FIRST + 1, crew)
        assert not any(c.is_alive() for c in crew.children)
        assert not stage_done(_gen(at, FIRST + 1))
        assert [x.read_text() for x in (words, log)] == was


@loaded_net
@pytest.mark.parametrize("what", ["net", "settings"])
def test_a_player_itself_refuses_a_later_part_that_is_not_its_own(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], what: str) -> None:
    """By the digest that came with the net, and by the settings that it has loaded for. Whoever gives the part compares the settings, too, and is made not to here."""
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        _collects(before, at, FIRST, crew)
        part = _drawn(before, at, FIRST + 1)
        if what == "settings":
            part = replace(part, specs=[replace(s, settings=replace(s.settings, sims=9)) for s in part.specs])
        monkeypatch.setattr(Crew, "fits", lambda self, _, sha256: setattr(self, "checkpoint_sha256", "0" * 64 if what == "net" else sha256))
        crew.begins(part)
        _until(lambda: crew.lost() or crew.at_rest)
        assert "ended while they played (process, exit code): [(" in str(crew.lost())
    assert {"net": "is not the net that collect process", "settings": "has loaded for other settings than those it is to play with"}[what] in capfd.readouterr().err


def _counts_its_nets(spec: Any, *a: Any) -> None:
    """A player that also says how many nets it has in memory when it is idle."""
    from chess_anti_engine.model.transformer import ChessNet

    holds = players_ahead.holds
    setattr(players_ahead, "holds", lambda: {**holds(), "nets": sum(type(x) is ChessNet for x in gc.get_objects())})
    REAL_MAIN(spec, *a)


@loaded_net
def test_no_net_is_kept_after_its_generation(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(players_ahead, "_main", _counts_its_nets)
    at, nets = _copy(before, tmp_path / "at"), []
    with _crew(before, at) as crew:
        for g in range(FIRST, FIRST + 3):
            _collects(before, at, g, crew)
            nets.append([crew.idle[p]["nets"] for p in (0, 1)])
    assert nets == [[0, 0]] * 3


def _says_it_twice(spec: Any, link: Any, *a: Any) -> None:
    """One player says twice that it is idle, once it may."""
    def send(word: Any) -> None:
        run = Path(spec.run_dir)
        while "plays" in word and not (run / "go").exists():
            time.sleep(0.01)
        link.send(word)
        if "plays" in word and spec.proc == 1:
            link.send(word)
            (run / "twice").touch()

    REAL_MAIN(spec, SimpleNamespace(send=send, recv=link.recv, close=link.close), *a)  # pyright: ignore[reportArgumentType]


@loaded_net
@pytest.mark.parametrize("looks", [False, True])
def test_a_word_out_of_its_turn_takes_the_seal_back(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, looks: bool) -> None:
    """It is read off the link only once, by whoever asks first. That is the look, which then lets ``gone`` ask again."""
    monkeypatch.setattr(players_ahead, "_main", _says_it_twice)
    at = _copy(before, tmp_path / "at")

    def job(crew: Crew) -> None:
        with collect.Leaving() as leaving:
            collect.collect_generation(**_asks(before, at, FIRST), crew=crew, leaving=leaving)
            assert stage_done(_gen(at, FIRST))
            (at / "run/go").touch()
            _until((at / "run/twice").exists)
            if looks:
                leaving.looks()
                pytest.fail("the look let it pass")

    with _crew(before, at) as crew:
        with pytest.raises(RuntimeError, match=re.escape("collect process 1 says that it is idle out of its turn: {'generation': 2, 'plays': 1")):
            job(crew)
        assert not any(c.is_alive() for c in crew.children)
        assert "out of its turn" in str(crew.lost())
        assert "out of its turn" in str(crew.unfit())
    assert (_gen(at, FIRST) / collect.PLAYERS_FAILED).exists()
    assert not stage_done(_gen(at, FIRST))
    assert not (_gen(at, FIRST) / collect.PLAYERS_IDLE).exists()


@loaded_net
def test_a_word_out_of_its_turn_ends_the_crew(before: SimpleNamespace, tmp_path: Path) -> None:
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        crew.begins(_drawn(before, at, FIRST))
        crew.turn += 1
        _until(lambda: crew.idle or "says that it is idle out of its turn: {'generation': 2, 'plays': 1" in str(crew.lost()))
        assert not crew.idle


@loaded_net
def test_idle_players_die_with_the_process_that_started_them(before: SimpleNamespace, tmp_path: Path) -> None:
    done = tmp_path / "played"
    at = _copy(before, tmp_path / "at")
    then = f"""gen = Path({str(at)!r}) / "run/gen_0002/collect"
    collect.collect_generation(gen_dir=gen, generation=2, checkpoint=Path({str(before.nets[1])!r}), train_jsonl=Path({str(at)!r}) / "train.jsonl", settings=crew.specs[0].settings, crew=crew)
    assert crew.at_rest
    Path({str(done)!r}).touch()
    time.sleep(600)"""
    with _driver(SimpleNamespace(root=at, nets=before.nets), tmp_path, True, then, stays=True) as (driver, pids):
        _until(lambda: done.exists() or driver.poll() is not None)
        assert done.exists()
        assert all(_runs(pid) for pid in pids)


# ---------------------------------------------------------------- the audit

def _phase(d: Path, stays: bool = True, **settings: Any) -> Any:
    phase: Any = object.__new__(run_checks.RunPhase)
    phase.start, phase.line, phase.g, phase.d, phase.PROCS = {"seal_beside_ends": True, "block": {"stays": "at_seal"} if stays else {}}, "A", 7, d, 2
    phase.collect = settings
    return phase


def test_the_audit_wants_the_word_of_every_player_that_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_checks.VpPhase, "train_check", lambda *_: {"passed": True})
    assert (run_block.PLAYERS_ENDED, run_block.PLAYERS_IDLE) == (collect.PLAYERS_ENDED, collect.PLAYERS_IDLE)
    for name in ("collect", "train"):
        (tmp_path / name).mkdir()
    (tmp_path / "train/metrics.json").write_text(json.dumps({"summary": {}}))  # the audit reads the trainer's own record after the players' words
    phase, idle = _phase(tmp_path), tmp_path / "collect" / collect.PLAYERS_IDLE

    def says(name: str, x: Any) -> None:
        (tmp_path / "collect" / name).write_text(json.dumps(x))

    def words(*of: tuple[int, int]) -> dict[str, Any]:
        return {"idle": {str(p): {"generation": g, "plays": n, "rss_mib": 1} for p, (g, n) in enumerate(of)}}

    says("stats.json", {"stays": {"players": 2, "plays": 3}})
    says(collect.PLAYERS_IDLE, words((7, 3), (7, 3)))
    assert phase.train_check({}) == {"passed": True}
    for bad in (words((7, 3)), words((7, 3), (6, 3)), words((7, 3), (7, 2)), words((7, 3), (7, 3), (7, 3))):
        says(collect.PLAYERS_IDLE, bad)
        with pytest.raises(ValueError, match="they were idle after"):
            phase.train_check({})
    idle.unlink()
    says(collect.PLAYERS_ENDED, {"exit_codes": {"0": 0, "1": 0}})  # that they have ended says nothing of players that stay, and the other way round
    with pytest.raises(ValueError, match=f"missing or linked .*{collect.PLAYERS_IDLE}"):
        phase.train_check({})
    says("stats.json", {})
    assert phase.train_check({}) == {"passed": True}
    (tmp_path / "collect" / collect.PLAYERS_ENDED).unlink()
    says(collect.PLAYERS_IDLE, words((7, 3), (7, 3)))
    with pytest.raises(ValueError, match=f"missing or linked .*{collect.PLAYERS_ENDED}"):
        phase.train_check({})


def test_the_audit_knows_the_players_that_stay(tmp_path: Path) -> None:
    def stats(*plays: int | None, said: Any = "as they do", compared: Any = None) -> dict[str, Any]:
        own = [{} if n is None else {"stays": {"plays": n, "compared": {"file": 40, "programs": 30} if compared is None else compared}} for n in plays]
        x = {"players": len([n for n in plays if n]), "plays": max((n or 0 for n in plays), default=0)} if said == "as they do" else said
        return {"procs": own, **({} if x is None else {"stays": x})}

    phase = _phase(tmp_path, forward_form=cf.LEAN16_COMPILED)
    assert [phase.players_stayed(x) for x in (stats(None, None, said=None), stats(1, 1), stats(2, 2), stats(9, 9))] == [False, False, True, True]
    for bad in (stats(2, None), stats(2, 1), stats(2, 2, 2), stats(2, 2, said={"players": 2, "plays": 3}), stats(2, 2, said=None),
                *(stats(2, 2, compared=x) for x in ({}, {"file": 40}, {"programs": 30}, {"file": 40, "programs": 0}))):
        with pytest.raises(ValueError, match="line A"):
            phase.players_stayed(bad)
    with pytest.raises(ValueError, match="which the run does not ask for"):
        _phase(tmp_path, stays=False, forward_form=cf.LEAN16_COMPILED).players_stayed(stats(1, 1))
    assert _phase(tmp_path).players_stayed(stats(2, 2, compared={"file": 40}))
    with pytest.raises(ValueError, match="are due"):
        _phase(tmp_path).players_stayed(stats(2, 2))
    # What is left in their leaf caches of the net before: nothing, and it is said wherever they have one.
    asks = _phase(tmp_path, forward_form=cf.LEAN16_COMPILED, gumbel_leaf_cache_entries=64)

    def keep(*of: Any) -> dict[str, Any]:
        out = stats(2, 2)
        for p, x in zip(out["procs"], of, strict=True):
            p["stays"].update({} if x is None else {"leaf_cache": x})
        return out

    good = {"held": 9, "left": 0}
    assert asks.players_stayed(keep(good, good))
    for bad in (keep(None, None), keep(good, None), keep(good, {"held": 9, "left": 1}), keep({"held": 9}, good)):
        with pytest.raises(ValueError, match="kept in their leaf caches"):
            asks.players_stayed(bad)
    with pytest.raises(ValueError, match="kept in their leaf caches"):
        phase.players_stayed(keep(good, None))
