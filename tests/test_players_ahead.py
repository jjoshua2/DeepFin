"""Collect processes that load while their net is still being made (simple_rl/players_ahead.py): they play what processes play that start with the net, refuse
what they have not loaded for, and leave nothing behind. A line with them, by the real supervisor, conductor and jobs: tests/test_run_block_line.py."""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Generator, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl import compiled_forward as cf
from chess_anti_engine.simple_rl.common import sha256_file
from chess_anti_engine.simple_rl.players_ahead import Crew, Loaded, Part
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_collect_compiled_forward import DESIGN, LINES, _checkpoint, _collect, _net, _planes, _settings, _wrapped

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- the weights of a running net

def _evaluator(net: Any, seen: list[int]) -> DirectGPUEvaluator:
    return DirectGPUEvaluator(_wrapped(FastForward(net), seen), device="cpu", max_batch=8, use_amp=False, legal_bf16=False, compiled_sizes=(4, 8))


@pytest.fixture
def seen() -> Iterator[list[int]]:
    torch._dynamo.reset()
    yield []
    torch._dynamo.reset()


def test_a_running_net_takes_the_weights_of_the_next_one_and_compiles_nothing(seen: list[int]) -> None:
    running, fresh = _evaluator(_net(5), seen), _evaluator(_net(6), seen)
    batches = [_planes(n, seed=n).numpy() for n in (3, 8)]

    def answers(ev: DirectGPUEvaluator) -> list[np.ndarray]:
        return [np.array(x) for rows in batches for x in ev.evaluate_encoded(rows)[:2]]

    old, want = answers(running), answers(fresh)
    assert not any(np.array_equal(a, b) for a, b in zip(old, want, strict=True))
    made, places = cf.programs(), [t.data_ptr() for t in running.model.parameters()]
    looks: list[int] = []
    running._eager_graphs = counted = SimpleNamespace(replays=9, check_next=lambda: looks.append(counted.replays))  # pyright: ignore[reportAttributeAccessIssue]
    cf.takes(running, _net(6))
    assert (counted.replays, looks) == (0, [0])  # as those of a net that has only just been built, whose first forward is looked at
    running._eager_graphs = None
    assert all(np.array_equal(a, b) for a, b in zip(answers(running), want, strict=True))
    assert cf.programs() == made
    assert [t.data_ptr() for t in running.model.parameters()] == places  # where the card's captured graphs read them


def test_a_net_that_the_programs_were_not_made_for_is_refused(seen: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    running = _evaluator(_net(5), seen)
    with pytest.raises(cf.NotCompiled, match="a net of another design"):
        cf.takes(running, _net(5, num_layers=1))
    with pytest.raises(cf.NotCompiled, match="does not run the compiled forward"):
        cf.takes(DirectGPUEvaluator(_net(5), device="cpu"), _net(6))
    cf.takes(running, _net(5))
    bad: Any = _net(6)
    with torch.no_grad():
        bad.policy_own.underpromo.bias[0] = float("nan")
    with pytest.raises(cf.NotCompiled, match=r"did not take the new weights: weights\.promo_b$"):
        cf.takes(running, bad)
    monkeypatch.setattr(torch.Tensor, "copy_", lambda self, *_a, **_k: self)
    with pytest.raises(cf.NotCompiled, match="did not take the new weights"):
        cf.takes(running, _net(6))


def test_what_was_loaded_ahead_is_what_plays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second network would give the same games: its programs are found in the process, so their number does not show it either. On the card it would pay for the
    captures once more, and only the clock would tell."""
    loaded: Any = SimpleNamespace(model=object())
    did: list[Any] = []
    monkeypatch.setattr(cf, "compiled", lambda *_: pytest.fail("a second network is built"))
    monkeypatch.setattr(cf, "takes", lambda running, net: did.append((running, net)))
    monkeypatch.setattr(cf, "start", lambda running, *_: did.append(running) or {"programs": 2})
    spec: Any = SimpleNamespace(settings=_settings(), checkpoint=str(_checkpoint(tmp_path / "net.pt", 2)), run_dir=str(tmp_path), openings=tuple({"line": x} for x in LINES))
    net, evaluator, _, record = collect._own_network(spec, SimpleNamespace(volatility_q_scale=0.0, volatility_fpu=0.0), loaded)
    (running, new), started = did
    assert net is loaded.model
    assert evaluator is running is started is loaded
    assert record == {"programs": 2}
    weights = torch.load(spec.checkpoint, map_location="cpu", weights_only=False)["model"]
    assert all(torch.equal(x, weights[k]) for k, x in new.state_dict().items())  # of the net that has come now


def test_a_player_that_has_loaded_is_seeded_when_its_part_comes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As one that starts then: what it has drawn while it loaded does not matter."""
    class Enough(Exception):
        pass

    def network(*_: Any) -> Any:
        raise Enough(torch.initial_seed())

    monkeypatch.setattr(collect, "_own_network", network)
    spec = collect.proc_specs(_settings(), gen_dir=tmp_path / "run/gen_0002/collect", generation=2, checkpoint=_checkpoint(tmp_path / "net.pt", 2), openings=[{"line": x} for x in LINES])[1]
    torch.manual_seed(1)
    with pytest.raises(Enough) as got:
        collect._play_proc(spec, checkpoint_sha256="0" * 64, ahead=Loaded(None, {}))
    assert got.value.args == (spec.seed & 0xFFFFFFFF,)


# ---------------------------------------------------------------- the processes

@pytest.fixture(scope="module")
def before(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[SimpleNamespace]:
    """A sealed first generation of two processes, whose networks ran in the form that is asked for. The next one is played with another net."""
    root = tmp_path_factory.mktemp("before")
    settings = _settings(**(request.param if isinstance(request.param, dict) else {"forward_form": request.param}), eval_chunk_rows=96)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(collect, "_open_stockfish", quiet_stockfish)
        if settings.packed_input:
            m.setitem(DESIGN, "input_history_encoding", "lc0_root_legacy_meta")     # the one input that is in packed rows
        _collect(root, settings, 1)
        yield SimpleNamespace(root=root, settings=settings, nets=[root / "net1.pt", _checkpoint(root / "net2.pt", 2)])


loaded_net = pytest.mark.parametrize("before", [cf.MODULE], indirect=True)  # for what does not go by how the network runs


def _copy(before: SimpleNamespace, to: Path) -> Path:
    """The run up to that generation, and the second net."""
    shutil.copytree(before.root, to)
    return to


def _crew(before: SimpleNamespace, at: Path) -> Crew:
    return Crew.of(at / "run/gen_0001/collect", 1, before.nets[0], before.settings)


def _next(before: SimpleNamespace, at: Path, net: int = 1, settings: Any = None, crew: Crew | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The second generation, by a crew or by processes that start now: its stats, and the digests of its rows and games."""
    gen = at / "run/gen_0002/collect"
    stats = collect.collect_generation(gen_dir=gen, generation=2, checkpoint=before.nets[net], train_jsonl=at / "train.jsonl", settings=settings or before.settings, crew=crew)
    made = content_digest(gen)
    return stats, {k: made[k] for k in ("content_sha256", "games_sha256", "rows")}


@pytest.mark.parametrize("before", cf.FORMS, indirect=True)
def test_they_play_what_processes_play_that_start_with_the_net(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asks: list[dict[str, Any]] = []
    monkeypatch.setattr(collect, "check_vram", lambda *_, **more: asks.append(more))
    stats, now = _next(before, _copy(before, tmp_path / "now"))
    assert not any("loaded_ahead" in x for x in (stats, *stats["procs"]))
    at, log = _copy(before, tmp_path / "ahead"), tmp_path / "log"
    log.write_text("what the job has said\n")
    with _crew(before, at) as crew:
        assert crew.lost() is None
        assert all("_mcts_tree" in Path(f"/proc/{c.pid}/maps").read_text() for c in crew.children)  # what they search with is in their memory while they wait
        if before.settings.forward_form != cf.MODULE:
            shutil.rmtree(at / "run" / cf.CACHE)  # from here on a program that is not in a player already would have to be made anew
        said = crew.says(str(log))
        with pytest.MonkeyPatch.context() as m:
            m.setattr(collect, "_fill_forward_cache", lambda _: pytest.fail("the programs' folder is emptied under players that have loaded from it"))
            stats, ahead = _next(before, at, crew=crew)
        assert not any(c.is_alive() for c in crew.children)
    assert ahead == now
    assert asks == [{}, {"loaded": True, "playing": False}]  # the card's memory: what these players hold is not asked for again
    assert said["players"] == stats["loaded_ahead"] == 2
    records = [p["loaded_ahead"] for p in stats["procs"]]
    assert [r["net_sha256"] for r in records] == [sha256_file(before.nets[0])] * 2
    assert said["loading_seconds"] == max(r["loading_seconds"] for r in records) > 0
    assert "forward_fill" not in stats
    assert not any("stays" in x for x in (stats, *stats["procs"], said))
    if before.settings.forward_form != cf.MODULE:
        assert [(p["compiled_forward"]["programs"], p["compiled_forward"]["from_disk"]) for p in stats["procs"]] == [(2, 2)] * 2  # all were found, while they still lay there
    words = log.read_text()
    assert words.startswith("what the job has said\n")
    assert words.count("stamp collect_net_ready generation=2") == 2
    _, other = _next(before, _copy(before, tmp_path / "old"), net=0)
    assert other != now  # the games tell the two nets apart


@loaded_net
def test_what_they_have_not_loaded_for_is_refused(before: SimpleNamespace, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew, pytest.raises(RuntimeError, match="loaded for other settings"):
        _next(before, at, settings=replace(before.settings, sims=9), crew=crew)
    assert not any(c.is_alive() for c in crew.children)
    assert not (at / "run/gen_0002/collect/manifest.json").exists()
    at = _copy(before, tmp_path / "net")
    with _crew(before, at) as crew, pytest.MonkeyPatch.context() as m:
        fits = Crew.fits
        m.setattr(Crew, "fits", lambda self, specs, sha: fits(self, specs, "0" * 64))  # as if the net had been written anew since it was read
        with pytest.raises(RuntimeError, match=re.escape("collect process(es) failed")):
            _next(before, at, crew=crew)
    assert "is not the net that collect process" in capfd.readouterr().err
    assert not list((at / "run/gen_0002").rglob("games.jsonl"))
    at = _copy(before, tmp_path / "link")
    with _crew(before, at) as crew, pytest.MonkeyPatch.context() as m:
        m.setattr(Crew, "plays", lambda self, _: [ours.close() for ours in self.links])
        with pytest.raises(RuntimeError, match=r"^collect process\(es\) failed \(proc, exit code\): \[\([01], 1\)"):  # whichever is seen first, it is not one that has played
            _next(before, at, crew=crew)


def _part(before: SimpleNamespace, at: Path, **more: Any) -> Part:
    """The second generation's, with the second net, in a folder that its job has made."""
    (at / "run/gen_0002").mkdir(exist_ok=True)
    return Part.drawn(gen_dir=at / "run/gen_0002/collect", generation=2, checkpoint=before.nets[1], train_jsonl=at / "train.jsonl", settings=replace(before.settings, **more))


@pytest.mark.parametrize("before", cf.FORMS, indirect=True)
def test_a_crew_that_begins_before_it_is_asked_plays_the_same(before: SimpleNamespace, tmp_path: Path) -> None:
    """All of its games are over by then, or some of them; the collect's clock has begun with the play. Every row names the net by the player's own reading."""
    from chess_anti_engine.replay.shard import open_shard_arrays

    _, now = _next(before, _copy(before, tmp_path / "now"))
    at, log, passed = _copy(before, tmp_path / "ahead"), tmp_path / "log", []
    log.touch()
    there = sorted(at.rglob("*"))
    part = _part(before, at)
    assert sorted(at.rglob("*")) == sorted([*there, at / "run/gen_0002"])  # what is drawn is only read
    with _crew(before, at) as crew:
        crew.begins(part)
        with pytest.raises(FileExistsError):
            crew.begins(part)
        assert crew.lost() is None
        if before.settings.forward_form == cf.MODULE:
            for c in crew.children:
                c.join(120)  # all of it is played before it is asked for
        said = crew.says(str(log))
        crew.passes_on = lambda: passed.append([c.is_alive() for c in crew.children])
        with pytest.MonkeyPatch.context() as m:
            for name in ("_unreplayable", "_seed_mismatch", "_spec_state", "_set_changed_network_aside"):
                m.setattr(collect, name, lambda *_, name=name: pytest.fail(f"{name} reads a folder in which players write"))
            stats, ahead = _next(before, at, crew=crew)
    assert ahead == now
    assert passed == [[False, False]]
    assert stats["played_ahead"] == {"seconds": said["played_seconds"]}
    assert 0 <= said["played_seconds"] <= stats["wall_seconds"]
    assert stats["loaded_ahead"] == 2
    nets = set()
    for shard in sorted((at / "run/gen_0002/collect/shards").glob("shard_*.zarr")):
        with open_shard_arrays(shard, lazy=True) as (_, meta):
            nets.add(meta["model_sha256"])
    assert nets == {sha256_file(before.nets[1])}


@loaded_net
@pytest.mark.parametrize(("change", "names"), [
    (lambda p: replace(p, plan={**p.plan, "opening_cursor_before": {"at": 3}}), "plan.opening_cursor_before"), (lambda p: replace(p, starts=p.starts + "\n"), "starts"),
    (lambda p: replace(p, specs=[replace(s, seed=s.seed + 1) for s in p.specs]), "process.seed")])
def test_what_was_begun_by_another_plan_is_never_sealed(before: SimpleNamespace, tmp_path: Path, change: Any, names: str) -> None:
    at = _copy(before, tmp_path / "at")
    part = _part(before, at)
    with _crew(before, at) as crew:
        crew.begins(change(part))
        assert crew.other(part.plan, part.starts, part.specs) == f"it was played by another plan than the one at its turn, which differs in {names}"
        with pytest.raises(RuntimeError, match=f"^generation 2: it was played by another plan than the one at its turn, which differs in {re.escape(names)}$"):
            _next(before, at, crew=crew)
    assert not any(c.is_alive() for c in crew.children)
    assert not (at / "run/gen_0002/collect/manifest.json").exists()


@loaded_net
def test_a_crew_that_loses_a_player_at_play_says_which(before: SimpleNamespace, tmp_path: Path) -> None:
    at = _copy(before, tmp_path / "at")
    part = _part(before, at)
    with _crew(before, at) as crew:
        assert crew.other(part.plan, part.starts, part.specs) == "they play nothing"
        crew.begins(part)
        assert len(crew.at_play()) == 2
        crew.children[1].kill()
        crew.children[1].join()
        assert crew.lost() == "collect process(es) ended while they played (process, exit code): [(1, -9)]"
        crew.children[0].join()
        assert (crew.children[0].exitcode, crew.at_play()) == (0, [])  # one that has played its part is not lost
        assert crew.lost() == "collect process(es) ended while they played (process, exit code): [(1, -9)]"
        with pytest.raises(RuntimeError, match="ended while they played"):
            _next(before, at, crew=crew)
    assert not (at / "run/gen_0002/collect/manifest.json").exists()


def test_only_games_from_the_book_against_itself_begin_early(tmp_path: Path) -> None:
    for more in ({"start_lines": "list.jsonl", "start_share": 0.5}, {"carry_games": True}, {"sf_opponent_one_in": 4}):
        with pytest.raises(ValueError, match="a crew plays before its collect is asked for only games that begin at the book"):
            Part.drawn(gen_dir=tmp_path / "collect", generation=2, checkpoint=tmp_path / "net.pt", train_jsonl=tmp_path / "train.jsonl", settings=replace(_settings(), **more))


@pytest.mark.parametrize("before", [cf.LEAN16_COMPILED], indirect=True)
def test_a_crew_that_misses_a_program_is_lost_and_its_collect_makes_all_of_them_anew(before: SimpleNamespace, tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """Without compile helpers. What the crew was to play is played in its turn by processes that start then, with the games of a crew that found everything."""
    alone = replace(before.settings, forward_helpers=False)
    whole, at = _copy(before, tmp_path / "whole"), _copy(before, tmp_path / "at")
    with Crew.of(whole / "run/gen_0001/collect", 1, before.nets[0], alone) as crew:
        assert crew.lost() is None  # a whole folder is not refused, and stays a filled one
        stats, due = _next(before, whole, settings=alone, crew=crew)
    assert stats["loaded_ahead"] == 2
    assert "forward_fill" not in stats
    folder = at / "run" / cf.CACHE
    shutil.rmtree(folder / "inductor")
    assert "are gone or not as they were made" in str(cf.why_fill(folder))  # then no crew begins (rl_run_phase.py)
    cf.mark_filled(folder, "a test", 1.0)  # as if the folder were whole and torch looked for other programs
    assert cf.why_fill(folder) is None
    capfd.readouterr()
    with Crew.of(at / "run/gen_0001/collect", 1, before.nets[0], alone) as crew:
        assert re.fullmatch(r"collect process \d ended while it loaded \(exit code 1\)", str(crew.lost()))
    assert not any(c.is_alive() for c in crew.children)  # nobody has the folder open when it is emptied
    assert "the program for 64 rows was not whole" in capfd.readouterr().err
    assert cf.why_fill(folder) == "the last fill did not finish, or a player missed a program"
    stats, made = _next(before, at, settings=alone)
    assert stats["forward_fill"]["why"] == "the last fill did not finish, or a player missed a program"
    assert [(p["compiled_forward"]["programs"], p["compiled_forward"]["from_disk"]) for p in stats["procs"]] == [(2, 2)] * 2
    assert "loaded_ahead" not in stats
    assert made == due


@loaded_net
@pytest.mark.parametrize("loaded", [False, True])
def test_a_crew_that_has_lost_a_process_says_which(before: SimpleNamespace, tmp_path: Path, loaded: bool) -> None:
    at = _copy(before, tmp_path / "at")
    with _crew(before, at) as crew:
        assert not loaded or crew.lost() is None
        crew.children[1].kill()
        crew.children[1].join()
        why = crew.lost()
        assert why == ("collect process(es) ended while they waited (process, exit code): [(1, -9)]" if loaded else "collect process 1 ended while it loaded (exit code -9)")
        with pytest.raises(RuntimeError, match="ended while"):
            _next(before, at, crew=crew)
    assert not any(c.is_alive() for c in crew.children)


def test_players_on_the_card_are_not_charged_a_second_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Six that were measured, on a card that holds them already: what is asked for is the margin on what they were measured at."""
    monkeypatch.setattr(collect, "compiled_players", lambda *_: True)
    settings, own = replace(_settings(forward_form="lean16_compiled"), device="cuda", collect_procs=6), 6 * 1064
    total, idle = 32607, 4608

    def asks(used: int, **kw: Any) -> dict[str, Any]:
        monkeypatch.setattr(collect, "_gpu_memory", lambda *_a, **_k: ((total - used) * 2**20, total * 2**20, "made up"))
        got = collect.check_vram(settings, tmp_path, **kw)
        assert got is not None
        return got

    cold, ahead = asks(idle), asks(idle + own, loaded=True)
    assert [round(x["need_gib"] * 1024) for x in (cold, ahead)] == [own * 3 // 2, own // 2]
    assert [x.get("loaded") for x in (cold, ahead)] == [None, True]
    assert cold["usable_gib"] - cold["need_gib"] == pytest.approx(ahead["usable_gib"] - ahead["need_gib"])  # the same room is left
    limit = int(0.83 * total) - own * 3 // 2
    monkeypatch.setattr(collect, "_gpu_memory", lambda *_a, **_k: pytest.fail("a card at work may answer only when these players have ended"))
    assert collect.check_vram(settings, tmp_path, loaded=True, playing=True) == {"loaded": True, "not_asked": "these players play already"}
    assert collect.check_vram(replace(settings, device="cpu"), tmp_path, loaded=True, playing=True) is None
    asks(limit + own, loaded=True)
    with pytest.raises(ValueError, match="GiB is usable"):
        asks(limit + own + 2, loaded=True)


def test_a_crew_is_only_for_processes_with_a_network_of_their_own() -> None:
    shared: Any = SimpleNamespace(settings=SimpleNamespace(collect_evaluator="shared", sf_opponent_one_in=0))
    for specs in ([], [shared]):
        with pytest.raises(ValueError, match="a network of its own"):
            Crew(specs)


DRIVER = """import sys, time
sys.path.insert(0, {repo!r})
from pathlib import Path
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl.players_ahead import Crew
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_collect_compiled_forward import _settings

if __name__ == "__main__":
    collect._open_stockfish = quiet_stockfish
    crew = Crew.of(Path({run!r}) / "gen_0001/collect", 1, Path({net!r}), _settings(forward_form="module", eval_chunk_rows=96), stays={stays!r})
    if {loaded!r}:
        assert crew.lost() is None
    print(*(c.pid for c in crew.children), flush=True)
    {then}
"""


@contextlib.contextmanager
def _driver(before: SimpleNamespace, tmp_path: Path, loaded: bool, then: str, stays: bool = False) -> Generator[tuple[subprocess.Popen[str], list[str]]]:
    """A process that has started a crew, and the pids of the crew's two."""
    program = tmp_path / "driver.py"
    program.write_text(DRIVER.format(repo=str(REPO), run=str(before.root / "run"), net=str(before.nets[0]), loaded=loaded, then=then, stays=stays))
    driver = subprocess.Popen([sys.executable, str(program)], stdout=subprocess.PIPE, text=True)
    try:
        assert driver.stdout is not None
        pids = driver.stdout.readline().split()
        assert len(pids) == 2
        yield driver, pids
    finally:
        driver.kill()
        driver.wait()
    deadline = time.monotonic() + 60
    while (left := [pid for pid in pids if _runs(pid)]) and time.monotonic() < deadline:
        time.sleep(0.05)
    for pid in left:  # none stays behind for the next test
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(pid), signal.SIGKILL)
    assert not left


@loaded_net
@pytest.mark.parametrize("loaded", [False, True])
def test_they_die_with_the_process_that_started_them(before: SimpleNamespace, tmp_path: Path, loaded: bool) -> None:
    with _driver(before, tmp_path, loaded, "time.sleep(600)") as (_, pids):
        assert all(_runs(pid) for pid in pids)
        for pid in pids if loaded else ():
            os.kill(int(pid), signal.SIGSTOP)  # one that is stopped does not find that its link is closed: the kernel must end it


@loaded_net
@pytest.mark.parametrize("loaded", [False, True])
def test_whoever_never_used_them_comes_to_its_end(before: SimpleNamespace, tmp_path: Path, loaded: bool) -> None:
    """By the exit of a job after its receipt, which joins its children as every exit does. One that stood there would hold the card."""
    leaves = "from chess_anti_engine.simple_rl.common import exit_after_durable_outputs as leaves; leaves(0)"
    with _driver(before, tmp_path, loaded, leaves) as (driver, _):
        assert driver.wait(60) == 0


def _runs(pid: str) -> bool:
    with contextlib.suppress(OSError):
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in "ZX"
    return False
