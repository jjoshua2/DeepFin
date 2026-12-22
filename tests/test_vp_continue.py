"""VP continued from its stopped first part (scripts/vp_continue.py). Once with the real phase code on the tiny net: a first
part whose learn step refuses a generation, and a second one at another revision that plays it again and goes on. Then the walk
over synthetic generations: every stop, cap, total and record across the seam, and the changes it must refuse."""

from __future__ import annotations

import fcntl
import gc
import json
import shutil
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import rl_vn_phase, vm_control, vn_control, vp_checks, vp_continue, vp_control, vp_operator
from scripts import vp_values as v
from scripts.tied_prepare import read, sha, tree
from tests import vp_tiny
from tests.test_vp import Synthetic

SECOND = "e" * 40  # the second part's revision
FAILED = vp_tiny.LOG + "Traceback (most recent call last):\nGameTableRefused: 1 game id(s) appear in more than one collect\n"


@contextmanager
def continues(first: Path, sealed: dict[str, int], failed: str) -> Generator[None]:
    """The registered continuation, of this stopped run."""
    value: dict[str, Any] = {"run": first.name, "start_sha256": sha(first / "start.json"), "sealed": sealed, "failed": failed,
                             "as": "VP-20261222"}
    with patch.object(v, "CONTINUES", value):
        value["records_sha256"] = tree(vp_continue.records(first))
        yield


@contextmanager
def registers(first: Path, name: str) -> Generator[None]:
    """The registered values of another continuation: of ``first`` as it stands now, under another name."""
    with patch.object(v, "CONTINUES", {**v.CONTINUES, "as": name, "records_sha256": tree(vp_continue.records(first))}):
        yield


def test_the_registered_seam_is_the_plans():
    """With the real table and values: 62 generations are done, 63 are left, and A-472 is next. It stands first in this file,
    because ``parts`` keeps the tiny run's values for as long as the module runs."""
    table = vp_checks.roster()
    si = {"table": table, "lines": list(table), "bases": dict.fromkeys(table, 447)}
    p = {"lines": {x: {"base": g} for x, g in v.CONTINUES["sealed"].items()}, "failed": {"label": v.CONTINUES["failed"]}}
    jobs = vp_control.plan_of(si)
    left = vp_continue.remaining(p, jobs)
    assert (len(jobs), len(left)) == (126, 64)
    assert [j["label"] for j in left[:4]] == ["I", "A-472", "B-472", "H-462"]
    assert vp_control.Run.planned({**si, "predecessor": p}) == left


# ── The real phase code ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def parts(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """Two generations a line; the first part stops in the learn step of A-4, the second goes on from there."""
    from chess_anti_engine.simple_rl.game_weighting import GameTableRefused

    def refuses(run: Path, line: str, g: int) -> tuple[int, str]:
        if (line, g) != ("A", 4):
            return vp_tiny.produce(run, line, g)
        with patch("chess_anti_engine.simple_rl.learn.train_generation", side_effect=GameTableRefused("one game twice")), \
                pytest.raises(GameTableRefused):
            vp_tiny.produce(run, line, g)
        return 1, FAILED

    root = tmp_path_factory.mktemp("vpc")
    with pytest.MonkeyPatch.context() as mp, vp_tiny.replaced({"A": 2, "B": 2, "H": 2}):
        loop, train_jsonl = vp_tiny.parent(root, mp)
        bound = vp_tiny.boundary(loop, train_jsonl)
        with vp_tiny.Walk(root / "walk", bound, child=refuses) as one:
            assert one.start() == vm_control.EXIT_PAUSED
            assert one.launched == ["I", "A-3", "B-3", "H-3", "A-4"]
        gc.collect()  # the refusal's traceback holds the first supervisor's lock file open: here both live in one process
        before = {str(q): sha(q) for q in sorted(one.run.rglob("*")) if q.is_file()}
        with continues(one.run, {"A": 3, "B": 3, "H": 3}, "A-4"), \
                patch("chess_anti_engine.simple_rl.common.git_identity", lambda: {"sha": SECOND, "dirty": False}):
            two = vp_tiny.Walk(one.run.parent, bound, first=one.run, name="VP-20261222", revision=SECOND)
            carried: list[str] = []
            real = rl_vn_phase.check_carried_diagnostics
            with two, patch.object(rl_vn_phase, "check_carried_diagnostics", lambda run, line: carried.append(line) or real(run, line)):
                code = two.start()
                assert code == 0, (two.run / "stopped.json").read_text() if (two.run / "stopped.json").exists() else code
                yield SimpleNamespace(one=one, two=two, bound=bound, end=read(two.run / "end.json"), recount=two.recount(), carried=carried,
                                      unchanged=before == {str(q): sha(q) for q in sorted(one.run.rglob("*")) if q.is_file()})


def test_the_second_part_goes_on_with_the_real_phase_code(parts):
    """The whole plan is sealed once, over two directories and two revisions, and recounts as one run."""
    assert parts.two.launched == ["I", "A-4", "B-4", "H-4"]
    assert {k: [r["generation"] for r in rows] for k, rows in parts.end["generations"].items()} == {
        "A": [3, 4], "B": [3, 4], "H": [3, 4]}
    for line in "ABH":
        for stage in ("collect", "train"):
            made = [read(run / line / f"loop/gen_{g:04d}/{stage}/manifest.json")["git"]["sha"]
                    for run, g in ((parts.one.run, 3), (parts.two.run, 3), (parts.two.run, 4))]
            assert made == [vp_tiny.REVISION["sha"], vp_tiny.REVISION["sha"], SECOND]
    jobs = parts.end["jobs"]
    assert [(r.get("run"), r["name"], r["code"]) for r in jobs] == [
        *(("VP-20261221", f"{x}_a00_0", int(x == "A-4")) for x in parts.one.launched),
        *((None, f"{x}_a00_0", 0) for x in parts.two.launched)]
    times = parts.recount["elapsed"]["lines"]
    assert {x: t["this_run"]["generations"] for x, t in times.items()} == dict.fromkeys("ABH", 2)
    failed = next(r["ns"] for r in jobs if r["code"] == 1)
    assert {x: t["this_run"]["lost_ns"] for x, t in times.items()} == {"A": failed, "B": 0, "H": 0}
    assert parts.unchanged  # the first part was read and not written
    assert parts.carried == ["A", "B", "H"]  # each line's first child checked the diagnostics that came with its copy
    assert parts.recount["first_part"]["sealed"] == {"A": 3, "B": 3, "H": 3}
    assert {k: x["generation"] for k, x in parts.recount["continue_from"].items()} == dict.fromkeys("ABH", 4)


def test_the_stopped_generation_is_played_again_and_not_drawn_again(parts):
    games = [sha(w.run / "A/loop/gen_0004/collect/games.jsonl") for w in (parts.one, parts.two)]
    assert games[0] == games[1]
    row = parts.end["generations"]["A"][1]
    assert row["lever"]["collect"]["replayed"] == {"games_sha256": games[0], "same_as": "VP-20261221"}
    assert all("replayed" not in parts.end["generations"][x][1]["lever"]["collect"] for x in "BH")


def test_the_second_part_trains_what_the_first_would_have(parts):
    """The same generation in the first part's own directory, without the refusal: the same nets, byte for byte."""
    gen = parts.one.run / "A/loop/gen_0004"
    held = parts.one.run.parent / "held"
    gen.rename(held)
    try:
        with parts.one, patch("chess_anti_engine.simple_rl.common.git_identity", lambda: dict(vp_tiny.REVISION)):
            code, said = vp_tiny.produce(parts.one.run, "A", 4)
        assert code == 0, said
        outputs = [read(run / "A/loop/gen_0004/train/manifest.json")["summary"] for run in (parts.one.run, parts.two.run)]
        assert outputs[0]["probe_vs_previous"] == outputs[1]["probe_vs_previous"]
        nets = [sha(run / "A/loop/gen_0004/train/model_avg.pt") for run in (parts.one.run, parts.two.run)]
        assert nets[0] == nets[1]
    finally:
        shutil.rmtree(gen, ignore_errors=True)
        held.rename(gen)
        for q in (parts.one.run / "A/loop").glob("*/through_gen_0004.*"):
            q.unlink()


def test_other_games_than_the_first_part_played_are_not_trained_on(parts):
    """The child rejects them between its collect and its learn step; for line A that ends the run."""
    games = parts.one.run / "A/loop/gen_0004/collect/games.jsonl"
    held = games.read_bytes()
    games.write_bytes(held.replace(b'"rows": ', b'"rows":  ', 1))
    try:
        with registers(parts.one.run, "VP-20261223"), \
                vp_tiny.Walk(parts.one.run.parent, parts.bound, first=parts.one.run, name="VP-20261223", revision=SECOND) as w:
            assert w.start() == vm_control.EXIT_STOPPED
            assert w.launched == ["I", "A-4"]
            why = read(w.run / "A/loop/gen_0004/invalid.json")
            assert why["stage"] == "collect"
            assert "A-4 played other games than the first part's" in why["reason"]
            assert not (w.run / "A/loop/gen_0004/train").exists()
    finally:
        games.write_bytes(held)


def test_a_copied_generation_is_not_audited_as_the_second_parts_own(parts):
    with pytest.raises(ValueError, match="made by the run's first part"):
        vp_checks.check_generation(parts.two.run, "A", 3)


@pytest.mark.parametrize("file", ["B/loop/gen_0003/phase.json", "H/loop/gen_0003/train/model.pt", "A/loop/gen_0001/collect/games.jsonl"])
def test_a_changed_copy_is_refused(parts, file):
    path = parts.two.run / file
    held = path.read_bytes()
    path.write_bytes(held[:-1] + b" ")
    try:
        with pytest.raises(ValueError, match=r"changed input|VTP"):
            vp_checks.verify_prepared(parts.two.run)
    finally:
        path.write_bytes(held)
    vp_checks.verify_prepared(parts.two.run)


def test_the_first_parts_own_copies_are_read_again(parts):
    """The recount takes the first part's preparation through the same check as the second's."""
    path = parts.one.run / "B/loop/gen_0001/collect/games.jsonl"
    held = path.read_bytes()
    path.write_bytes(held[:-1] + b" ")
    try:
        with pytest.raises(ValueError, match="changed input"):
            parts.two.recount()
    finally:
        path.write_bytes(held)


def test_the_operator_shows_the_second_parts_first_generations(parts, capsys):
    with patch("sys.argv", ["vp_operator.py", "first", "--run", str(parts.two.run)]):
        assert vp_operator.main() == 0
    assert [json.loads(x)["generation"] for x in capsys.readouterr().out.splitlines()] == ["A-4", "B-4", "H-4"]


# ── The walk across the seam ───────────────────────────────────────────────

ORDER = ["I", "A-3", "B-3", "A-4", "B-4", "H-3", "A-5", "B-5", "A-6", "B-6", "H-4", "A-7", "B-7", "H-5"]
SEALED = {"A": 5, "B": 5, "H": 3}
LEFT = ["I", *ORDER[8:]]


class Part(Synthetic):
    """A synthetic run that can fail after admission: ``fails`` names the generations whose learn step raises, each once."""

    def __init__(self, tmp: Path, fails: tuple[str, ...] = (), **more: Any) -> None:
        super().__init__(tmp, **more)
        self.fails = list(fails)
        self.patches.append(patch.object(vp_continue, "lineage_bytes", lambda p: dict.fromkeys(p["lines"], 1)))

    def generation(self, run: Path, line: str, g: int) -> tuple[int, str]:
        code, said = super().generation(run, line, g)
        d = run / line / f"loop/gen_{g:04d}"
        (d / "collect/manifest.json").write_text(json.dumps({"g": g}))
        if f"{line}-{g}" in self.fails:
            self.fails.remove(f"{line}-{g}")
            (d / "phase.json").unlink()
            return 1, FAILED
        (d / "train").mkdir()
        (d / "train/manifest.json").write_text(json.dumps({"outputs": {
            x: {"sha256": f"{line}{g}{x}"} for x in ("model", "model_avg", "weight_average_state")}}))
        return code, said


@pytest.fixture
def seam() -> Iterator[None]:
    with vp_tiny.replaced({"A": 5, "B": 5, "H": 3}):
        yield


@contextmanager
def first_part(tmp: Path, **more: Any) -> Generator[Path]:
    """The first part, paused at the failed A-6, under the names of another worktree; and it is the registered one."""
    old = Path("/old/pin/scripts") / vp_control.CONTROL.name
    phase = old.with_name(vp_control.PHASE.name)
    with patch.object(vp_control, "CONTROL", old), patch.object(vp_control.Run, "CONTROL", old), \
            patch.object(vp_control.Run, "PHASE", phase), Part(tmp, ("A-6",), wrong={"H": 1}, **more) as w:
        assert w.start() == vm_control.EXIT_PAUSED
        assert w.launched == ORDER[:9]
    with continues(w.run, SEALED, "A-6"):
        yield w.run


@pytest.fixture
def stopped(tmp_path, seam) -> Iterator[Path]:
    del seam
    with first_part(tmp_path) as run:
        yield run


def second(first: Path, fails: tuple[str, ...] = (), **more: Any) -> Part:
    return Part(first.parent, fails, first=first, name="VP-20261222", revision=SECOND, **{"wrong": {"H": 1}, **more})


def test_the_plan_goes_on_at_the_failed_job(stopped, capsys):
    actors: list[int] = []
    with second(stopped) as w, patch.object(vn_control.tc, "verify_actor", lambda _dest, g, *_: actors.append(g)):
        assert w.start() == 0
        assert w.launched == LEFT
        assert "continues VP-20261221: its 7 sealed generations hold, and ['A-6'] failed once" in capsys.readouterr().out
        assert actors == []  # the round trip of every net is the recount's, of both parts
        out = w.recount()
        assert sorted(actors) == [3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7]
        end, si = read(w.run / "end.json"), read(w.run / "start.json")
    assert {x: [r["generation"] for r in rows] for x, rows in end["generations"].items()} == {
        "A": [3, 4, 5, 6, 7], "B": [3, 4, 5, 6, 7], "H": [3, 4, 5]}
    first = read(stopped / "start.json")
    assert (si["deadline"], si["bases"], si["n"]) == (first["deadline"], {"A": 2, "B": 2, "H": 2}, {"A": 5, "B": 5, "H": 3})
    assert si["wall"] > first["wall"]
    assert si["predecessor"]["revision"] == first["revision"] != si["revision"] == SECOND
    own = {q.stem[:-6]: r["end"] - r["begin"] for run in (stopped, w.run) for q in (run / "jobs").glob("*.json")
           if (r := read(q))["code"] == 0}
    for line, rows in end["generations"].items():
        assert out["elapsed"]["lines"][line]["this_run"]["job_ns"] == sum(own[f"{line}-{r['generation']}"] for r in rows)
        assert [r["ns"] for r in rows] == [own[f"{line}-{r['generation']}"] for r in rows]
    assert out["replayed_jobs"] == ["A-6_a00_0"]
    # one name in both parts: the job list says whose job it was
    assert [(j.get("run"), j["name"], j["code"]) for j in end["jobs"] if j["name"].startswith("A-6")] == [
        ("VP-20261221", "A-6_a00_0", 1), (None, "A-6_a00_0", 0)]
    assert [r["value_drift"]["generation"] for r in end["generations"]["B"]] == [3, 4, 5, 6, 7]
    assert sorted(q.name for q in (w.run / "value_drift").iterdir()) == ["A-6.json", "A-7.json", "B-6.json", "B-7.json"]


def test_a_resume_of_the_second_part_goes_on_as_well(stopped):
    with second(stopped, lost=("H-4",)) as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        assert w.resume() == 0
        assert w.launched == ["I", "A-6", "B-6", "H-4", "H-4", "A-7", "B-7", "H-5"]
        assert [x["label"] for x in w.recount()["host_losses"]] == ["H-4"]
        assert sorted(q.name for q in (w.run / "A/loop").iterdir()) == [f"gen_{g:04d}" for g in range(8)]


def test_the_first_parts_failure_counts(stopped):
    """The same job once more is its second failure, and that is the cap; other jobs' failures add up to the run's."""
    with second(stopped, ("A-6",)) as w:
        assert w.start() == vm_control.EXIT_STOPPED
        assert "A-6: failure cap (2 for the job, 2 in the run)" in read(w.run / "stopped.json")["reason"]


def test_failures_of_both_parts_reach_the_runs_cap(stopped):
    with second(stopped, ("B-6", "A-7", "B-7")) as w:
        assert w.start() == w.resume() == vm_control.EXIT_PAUSED
        assert w.resume() == vm_control.EXIT_STOPPED
        assert "B-7: failure cap (1 for the job, 4 in the run)" in read(w.run / "stopped.json")["reason"]


def test_the_stops_count_from_the_fork(stopped):
    """H's wrong resignations of the first part count on, and B's first reading is against the first part's last net."""
    seen: list[list[int]] = []
    safety = vn_control.tc.safety

    def counts(rows: list[dict]) -> float:
        seen.append([r["generation"] for r in rows])
        return safety(rows)

    with second(stopped, moves={6: 0.41}) as w, patch.object(vn_control.tc, "safety", counts):
        assert w.start() == 0
        assert w.launched == [x for x in LEFT if x != "B-7"]
        assert w.recount()["stopped_lines"] == {"B": 6}
    assert [3, 4, 5, 6, 7] in seen
    assert [3, 4, 5] in seen


@pytest.mark.usefixtures("seam")
def test_the_first_reading_after_the_seam_is_against_the_net_before_it(tmp_path):
    """B's values climb by 0.2 a generation: no step is a stop, and measured from the fork the fourth would be one."""
    climb = {g: 0.1 + 0.2 * (g - 2) for g in range(3, 8)}
    with first_part(tmp_path, moves=climb) as run, second(run, moves=climb) as w:
        assert w.start() == 0
        assert w.launched == LEFT
        assert w.recount()["stopped_lines"] == {}


def test_the_claim_asks_for_what_is_left_and_says_what_it_continues(stopped, capsys):
    """The room for the copies and the jobs that are left, not for the whole plan; and the first claim's hours."""
    opened: list[dict] = []
    with second(stopped) as w, patch.object(vp_checks, "unused_draws", lambda *a: {}), \
            patch.object(vn_control, "open_run", lambda si, *_: opened.append(si) or 0), patch.object(v, "CLAIM_MIN_GIB", 0):
        assert vp_control.claim(w.a, []) == 0
    said = capsys.readouterr().out
    assert f"continues {stopped} after {SEALED}, whose A-6 failed; 96.0 of the 96 hours are left" in said
    assert "3 lineage copies of 0.00 GiB in all, 6 generation jobs, the identity collect and the 40 GiB floor" in said
    assert "claim needs 45.0 GiB free" in said
    assert opened[0]["deadline"] == read(stopped / "start.json")["deadline"]


def test_a_rejection_after_the_seam_is_in_a_late_round(stopped):
    """Round 4 of the plan, the second part's first: no pause for the restart rule of rounds 1 and 2."""
    with second(stopped, bad=("B-6",)) as w:
        assert w.start() == 0
        assert not (w.run / "PAUSE").exists()
        assert w.recount()["stopped_lines"] == {"B": 6}


def _job(run: Path, name: str, **edit: Any) -> None:
    path = run / f"jobs/{name}.json"
    path.write_text(json.dumps({**read(path), **edit}))


CHANGES: dict[str, tuple[Any, str]] = {
    "a job's time": (lambda r: _job(r, "B-4_a00_0", end=read(r / "jobs/B-4_a00_0.json")["begin"]), "job order"),
    "a job's result": (lambda r: _job(r, "A-6_a00_0", code=0, interrupted=None), "failed child|failed job"),
    "a log": (lambda r: (r / "jobs/A-4_a00_0.log").write_text(vp_tiny.LOG + "x"), "log changed"),
    "a reading": (lambda r: (r / "value_drift/A-4.json").write_text(json.dumps({**read(r / "value_drift/A-4.json"), "moved": 0.2})),
                  "value drift of A-4"),
    "a reading more": (lambda r: shutil.copy(r / "value_drift/A-4.json", r / "value_drift/A-9.json"), "rosters of the first part"),
    "a job more": (lambda r: shutil.copy(r / "jobs/A-4_a00_0.log", r / "jobs/B-6_a00_0.log"), "rosters of the first part"),
    "another attempt": (lambda r: (r / "attempts/01.json").write_text((r / "attempts/00.json").read_text()), "attempt record"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_changed_first_part_is_refused(stopped, change):
    """At the claim by its registered digest, whatever it is; and by the walk itself, had that digest been taken after the
    change."""
    edit, message = CHANGES[change]
    w = second(stopped)
    edit(stopped)
    with pytest.raises(ValueError, match="the first part's records changed"), w:
        pass
    for p in reversed(w.patches):
        p.stop()
    with registers(stopped, "VP-20261224"):
        late = Part(stopped.parent, first=stopped, name="VP-20261224", revision=SECOND, wrong={"H": 1})
        with late, pytest.raises(ValueError, match=message):
            late.start()
        assert late.launched == []


def test_the_first_part_is_continued_once_and_where_it_was_made(stopped, tmp_path):
    """A second failure of the replayed job ends the run: no third directory can go on from the first part with a new count.
    And a copy of the first part is not it, though every digest agrees: the walk would read the one and the lines the other."""
    with second(stopped, ("A-6",)) as w:
        assert w.start() == vm_control.EXIT_STOPPED
        assert vp_continue.registered(w.a)
        assert not vp_continue.registered({**w.a, "run": str(stopped.with_name("VP-20261223"))})
        assert not vp_continue.registered({**w.a, "run": str(tmp_path / "bank" / w.run.name)})
        start = {k: x for k, x in w.a.items() if k != "predecessor"}
        vp_continue.continued(start, vp_continue.permit_entry(stopped))
        with pytest.raises(ValueError, match="not the registered second part's directory"):
            vp_continue.continued({**start, "run": str(tmp_path / "bank" / w.run.name)}, vp_continue.permit_entry(stopped))
    third = Part(stopped.parent, first=stopped, name="VP-20261223", revision=SECOND, wrong={"H": 1})
    with pytest.raises(ValueError, match="not the registered second part's directory"), third:
        pass
    for p in reversed(third.patches):
        p.stop()
    copy = tmp_path / "elsewhere" / stopped.name
    shutil.copytree(stopped, copy)
    entry = vp_continue.permit_entry(copy)
    assert {**entry, "run": str(stopped)} == vp_continue.permit_entry(stopped)
    with pytest.raises(ValueError, match="made in another directory"):
        vp_continue.bind(entry)


def test_the_nets_that_are_copied_are_the_audited_ones(stopped):
    bound = vp_continue.bind(vp_continue.permit_entry(stopped))
    other = {**bound, "lines": {**bound["lines"], "B": {**bound["lines"]["B"], "seal": "0" * 64}}}
    with Part(stopped.parent / "other", wrong={"H": 1}):
        vp_control.Before(bound, False).walk()
        with pytest.raises(ValueError, match="the net of B that is copied is not the audited one"):
            vp_control.Before(other, False).walk()


@pytest.mark.parametrize("name", ["end.json", "stopped.json", "active.json", "lines_stopped"])
def test_a_first_part_that_ended_or_runs_is_not_continued(stopped, name):
    w = second(stopped)
    (stopped / name).write_text("{}")
    try:
        with pytest.raises(ValueError, match=f"the first part has {name}"), w:
            pass
    finally:
        for p in reversed(w.patches):
            p.stop()


def test_a_first_part_that_changes_later_fails_the_recount_and_the_resume(stopped):
    with second(stopped, lost=("A-7",)) as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        path = stopped / "A/loop/gen_0004/phase.json"
        held = path.read_bytes()
        path.write_bytes(held + b" ")
        with pytest.raises(ValueError, match="the first part's records changed"):
            vp_control.authorization(w.permit, sha(w.permit))
        path.write_bytes(held)
        assert w.resume() == 0
        w.recount()


def test_no_supervisor_can_hold_or_take_the_first_part(stopped):
    with (stopped / "supervisor.lock").open("r") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with second(stopped) as w, pytest.raises(ValueError, match="a supervisor holds the first part"):
            w.start()
    si = {"predecessor": vp_continue.bind(vp_continue.permit_entry(stopped))}
    with Part(stopped.parent / "other", wrong={"H": 1}):
        walk = vp_control.Before(si["predecessor"], True)
        with (stopped / "supervisor.lock").open("r") as again, pytest.raises(BlockingIOError):
            fcntl.flock(again, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert walk.held is not None
        walk.held.close()


@pytest.mark.parametrize(("key", "value"), [
    ("run", "VP-20261220"), ("as", "VP-20261223"), ("start_sha256", "0" * 64), ("records_sha256", "0" * 64), ("failed", "B-6"), ("sealed", {**SEALED, "A": 4}), ("sealed", {**SEALED, "H": 4})])
def test_only_the_registered_run_is_continued_at_the_registered_generations(stopped, key, value):
    entry = vp_continue.permit_entry(stopped)
    with second(stopped) as w:
        start = {k: x for k, x in w.a.items() if k != "predecessor"}
        assert vp_continue.registered(w.a)
        assert vp_continue.continued(start, entry)["predecessor"] == w.a["predecessor"]
        with patch.object(v, "CONTINUES", {**v.CONTINUES, key: value}):
            assert not vp_continue.registered(w.a)
            assert not vp_checks.registered(w.a)
            with pytest.raises((ValueError, OSError)):
                vp_continue.continued(start, entry)


@pytest.mark.parametrize(("bases", "failed"), [
    ({**SEALED, "H": SEALED["H"] - 1}, "A-6"), ({**SEALED, "B": SEALED["B"] + 1}, "A-6"), ({**SEALED, "A": SEALED["A"] - 1}, "A-6"),
    (SEALED, "B-6")])
def test_the_first_part_is_the_beginning_of_the_registered_order(stopped, bases, failed):
    """A line that is ahead of or behind its place in the interleaved order, or another job that failed, is no seam."""
    jobs = vp_control.plan_of(read(stopped / "start.json"))

    def left(sealed: dict[str, int], label: str) -> list[str]:
        p = {"lines": {x: {"base": g} for x, g in sealed.items()}, "failed": {"label": label}}
        return [j["label"] for j in vp_continue.remaining(p, jobs)]

    assert left(SEALED, "A-6") == ["I", *(x for x in LEFT if x != "I")]
    with pytest.raises(ValueError, match="not the beginning of the plan"):
        left(bases, failed)


def test_the_second_part_has_the_first_ones_settings(stopped):
    """Every start field but a run's own ones is the first part's: another limit, book, bank or interpreter is refused."""
    entry = vp_continue.permit_entry(stopped)
    first = read(stopped / "start.json")
    start = {**{k: x for k, x in first.items() if k not in vp_continue.OWN}, "run": str(stopped.parent / "VP-20261222")}
    with patch.object(vp_continue, "lineage_bytes", lambda p: dict.fromkeys(p["lines"], 1)):
        vp_continue.continued(start, entry)
        for key in sorted({*first} - vp_continue.OWN):
            with pytest.raises(ValueError, match=f"differs from the first part in {key}"):
                vp_continue.continued({**start, key: "other"}, entry)
        with pytest.raises(ValueError, match="differs from the first part in more"):
            vp_continue.continued({**start, "more": 1}, entry)
        with pytest.raises(ValueError, match="not the registered second part's directory"):
            vp_continue.continued({**start, "run": str(stopped / "VP-20261222")}, entry)


def test_the_operator_audits_the_first_part_before_the_permit(stopped, capsys):
    """``before-permit --continues``: the permit entry, and every generation of the first part, with nothing written."""
    before = tree({str(q): sha(q) for q in stopped.rglob("*") if q.is_file()})
    argv = ["vp_operator.py", "--continues", str(stopped), "before-permit"]
    for name in ("run", "bank", "gpu-python", "vsc", "parent", "decision", "end-sha256", "decision-sha256"):
        argv += [f"--{name}", "x"]

    def claim_checks(_a: Any, _checks: Any, _control: Any, more: dict) -> dict:
        return {"passed": True, "permit": more, "claim_gib": 0, "free_gib": 0}

    with second(stopped) as w:
        with patch("sys.argv", argv), patch.object(vp_operator.vo_operator, "before_permit", claim_checks):
            assert vp_operator.main() == 0
            said = json.loads(capsys.readouterr().out)
            assert said["permit"]["predecessor"] == vp_continue.permit_entry(stopped)
            assert said["first_part"]["sealed"] == {"A": [3, 4, 5], "B": [3, 4, 5], "H": [3]}
            assert said["first_part"]["failed"] == ["A-6"]
        assert w.launched == []
    assert before == tree({str(q): sha(q) for q in stopped.rglob("*") if q.is_file()})
