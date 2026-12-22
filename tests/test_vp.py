"""CPU-only VP checks. The three lines walk the real phase code on a tiny net (tests/vp_tiny.py) under VP's own supervisor,
through a lost supervisor and a resume, and every live proof is run on what they sealed, with the faults it must refuse. The
stops of an arm, the claim's refusals and the parent are read on synthetic files. No GPU child is started, nothing is signalled."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from scripts import (
    rl_vn_phase,
    rl_vp_phase,
    tied_phase_checks,
    vm_checks,
    vm_control,
    vn_checks,
    vn_control,
    vo_checks,
    vo_control,
    vo_operator,
    vo_search,
    vp_checks,
    vp_control,
    vp_operator,
    vp_proofs,
)
from scripts import vp_values as v
from scripts.tied_prepare import read, sha
from tests import test_vn as vnt
from tests import vp_tiny

GIB = 2**30


# ── The real phase code, every line ────────────────────────────────────────


@pytest.fixture(scope="module")
def sealed(tmp_path_factory) -> SimpleNamespace:
    """The whole tiny run: A and B two generations each, H one; the supervisor is lost at B's second and resumes."""
    root = tmp_path_factory.mktemp("vp")
    with pytest.MonkeyPatch.context() as mp, vp_tiny.replaced():
        loop, train_jsonl = vp_tiny.parent(root, mp)
        with vp_tiny.Walk(root / "walk", vp_tiny.boundary(loop, train_jsonl), lost=("B-4",)) as w:
            with pytest.raises(vp_tiny.SupervisorLost):
                w.start()
            code, end = w.resume(), w.run / "end.json"
            assert code == 0, (w.run / "stopped.json").read_text() if (w.run / "stopped.json").exists() else code
            return SimpleNamespace(run=w.run, launched=w.launched, end=read(end), recount=w.recount(), walk=w,
                                   gen=lambda line, g: w.run / line / f"loop/gen_{g:04d}", parent=loop)


@pytest.fixture
def tiny(sealed) -> Iterator[SimpleNamespace]:
    """The sealed tiny run, inside the replacements it was made under."""
    with vp_tiny.replaced(), sealed.walk:
        yield sealed


def test_every_line_walks_the_real_phase_code_on_a_tiny_net(tiny):
    """Real collects and learn steps of every line, from one parent, sealed and rechecked by the supervisor's own audit, with
    a lost supervisor in between; and each line's one change is in what it sealed."""
    assert tiny.launched == ["I", "A-3", "B-3", "A-4", "B-4", "B-4", "H-3"]
    assert {k: [r["generation"] for r in rows] for k, rows in tiny.end["generations"].items()} == {"A": [3, 4], "B": [3, 4], "H": [3]}
    assert (tiny.end["stopped"], tiny.end["rejected"]) == ({}, {})
    for line, searches, procs, mix in (("A", [100, 16], 1, 0.0), ("B", [100, 16], 1, 0.5), ("H", [200, 32], 4, 0.0)):
        for row in tiny.end["generations"][line]:
            c, t = (read(tiny.gen(line, row["generation"]) / x / "manifest.json") for x in ("collect", "train"))
            cs, ts = c["config"]["settings"], t["config"]["settings"]
            assert [cs["sims"], cs["fast_sims"], cs["collect_procs"]] == [*searches, procs]
            assert (cs["sf_labels"], cs["sf_nodes"], cs["resign_threshold"], cs["q_spread_floor"]) == (False, 1, -0.93, 2.0)
            assert c["stats"]["resign"]["threshold"] == -0.93  # what the games were played with, not the setting
            assert ts["value_search_weight"] == (1.0 if line == "B" else 0.0)
            assert t["summary"]["realised_search_wdl_frac"] == mix
            assert t["summary"].get("realised_search_wdl_effective_frac") == (1.0 if line == "B" else None)  # off: not recorded
            shown = row["lever"]
            assert shown["collect"]["search"]["visits"]["searches"] == shown["collect"]["search"]["visits"]["most"] == searches[0]
            assert shown["value_target"]["mix"] == mix
            assert not list(tiny.gen(line, row["generation"]).rglob("*resume*"))
    blended = tiny.end["generations"]["B"][1]["lever"]["value_target"]
    assert blended["rows"] > 100
    assert blended["apart_from_outcome"] > 0.5
    # A and B play the same first games from the same net; B changes only the training, so their second ones differ.
    games = {x: vn_control.games_digest(tiny.gen(x, 3) / "collect/games.jsonl") for x in "ABH"}
    assert games["A"] == games["B"] != games["H"]
    assert tiny.recount["first_generation_games"]["equal"] is True
    assert vn_control.games_digest(tiny.gen("A", 4) / "collect/games.jsonl") != vn_control.games_digest(
        tiny.gen("B", 4) / "collect/games.jsonl")
    assert [x["label"] for x in tiny.end["host_losses"]] == ["B-4"]
    assert {k: x["generation"] for k, x in tiny.recount["continue_from"].items()} == {"A": 4, "B": 4, "H": 3}


def test_every_jobs_log_gives_a_complete_phase_table(tiny, capsys):
    """The phase stamps of a real job of every line, against its job record's begin and end."""
    from chess_anti_engine.simple_rl import phase_stamps

    logs = [str(p) for p in sorted((tiny.run / "jobs").glob("*.log")) if not p.name.startswith("I_")]
    assert phase_stamps.main(logs) == 0
    said = capsys.readouterr().out
    assert [x.split(", ", 1)[1] for x in said.splitlines() if x.startswith("generation ")] == [
        f"job {label}, {4 if label == 'H-3' else 1} collect process(es)" for label in ("A-3", "A-4", "B-3", "B-4", "H-3")]
    assert "no table" not in said
    assert said.count("collect_started -> collect_net_ready") == said.count("post_train_readings -> receipt_written") == 5


def test_no_row_of_a_line_carries_a_stockfish_label(tiny):
    from chess_anti_engine.replay.shard import open_shard_arrays
    from chess_anti_engine.simple_rl.collect import SF_LABEL_FLAGS

    def labelled(collect: Path) -> set[str]:
        out: set[str] = set()
        for shard in vp_proofs._shards(collect):
            with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _):
                out |= {k for k in SF_LABEL_FLAGS if k in arrays and np.asarray(arrays[k]).any()}
        return out

    assert "has_sf_wdl" in labelled(tiny.parent / "gen_0002/collect")  # the parent's rows carry them
    for line, g in (("A", 3), ("B", 4), ("H", 3)):
        assert labelled(tiny.gen(line, g) / "collect") == set()


def test_the_drift_of_b_is_read_off_its_own_nets(tiny):
    """The banked readings: each from the net before, and the function of a real net that gives them."""
    folder = tiny.run / "value_drift"
    assert sorted(p.name for p in folder.iterdir()) == ["A-3.json", "A-4.json", "B-3.json", "B-4.json"]
    probe = tiny.gen("B", 3).parent / "probe.npz"
    nets = {g: vp_proofs.values(tiny.gen("B", g) / "train/model_avg.pt", probe) for g in (2, 3, 4)}
    assert nets[2].shape == (v.DRIFT_POSITIONS,)
    rows = [read(folder / f"B-{g}.json") for g in (3, 4)]
    for row, g in zip(rows, (3, 4), strict=True):
        assert row == {"generation": g, "net": sha(tiny.gen("B", g) / "train/model_avg.pt"), "moved": pytest.approx(
            np.mean(np.abs(nets[g] - nets[g - 1])), abs=1e-6), "signed": pytest.approx(np.mean(nets[g] - nets[g - 1]), abs=1e-6),
                       "mean_value": pytest.approx(np.mean(nets[g]), abs=1e-6)}
        assert 0 <= abs(row["signed"]) <= row["moved"] < 1
        assert row["moved"] > 0
    assert [x for x in tiny.recount["value_drift"] if x["net"] in {r["net"] for r in rows}] == rows
    with patch.object(v, "DRIFT_PROBE", "0" * 64), pytest.raises(ValueError, match="not the registered file"):
        vp_proofs.values(tiny.gen("B", 3) / "train/model_avg.pt", probe)


@pytest.mark.parametrize("change", [{"generation": 5}, {"more": 1}])
def test_the_supervisor_compares_the_childs_receipt_with_its_own(tiny, change):
    """The last check of a sealed generation: ``phase.json`` is what the supervisor makes of the same files."""
    path = tiny.gen("B", 4) / "phase.json"
    held = path.read_bytes()
    assert set(json.loads(held)) >= {"generation"}
    try:
        path.chmod(0o644)
        path.write_text(json.dumps({**json.loads(held), **change}))
        with pytest.raises(ValueError, match="phase receipt"):
            vp_checks.check_generation(tiny.run, "B", 4)
    finally:
        path.write_bytes(held)
    vp_checks.check_generation(tiny.run, "B", 4)


def _blend_not_passed_on() -> Any:
    from chess_anti_engine.simple_rl.learn import TrainSettings

    return patch.object(TrainSettings, "search_wdl_frac", lambda self: 0.0)


def _target_dropped_from_the_batches() -> Any:
    """The trainer is asked for a half and the summary says so; no batch it trains on holds the search's value."""
    from chess_anti_engine.simple_rl.learn import ScheduledSampler

    real = ScheduledSampler.sample_batch_arrays
    return patch.object(ScheduledSampler, "sample_batch_arrays", lambda self, n: {
        k: x for k, x in real(self, n).items() if k != "search_wdl"})


@pytest.mark.parametrize(("fault", "message"), [
    (_blend_not_passed_on, "proof of the value mix: the loss was called with 0.0"),
    (_target_dropped_from_the_batches, "proof of the value mix: by the loss's own count 0.0 of its rows")])
def test_a_child_whose_loss_does_not_use_the_blend_rejects_its_generation(tiny, fault, message):
    """The signature fault, in the real child: the settings hold the blend and record it, and the loss never uses it. The
    child exits 12, names the proof, and leaves no receipt; the same generation without the fault passes."""
    done, aside = tiny.gen("B", 4), tiny.run / "held"
    done.rename(aside)
    try:
        with fault():
            code, said = vp_tiny.produce(tiny.run, "B", 4)
        why = read(done / "invalid.json")
        assert code == 12
        assert (why["stage"], why["line"], why["generation"]) == ("train", "B", 4)
        assert message in why["reason"]
        assert "VP_INVALID train: " in said
        assert not (done / "phase.json").exists()
    finally:
        shutil.rmtree(done)
        aside.rename(done)
    vp_checks.check_generation(tiny.run, "B", 4)


def test_the_operator_shows_the_first_generations(tiny, capsys):
    with patch("sys.argv", ["vp_operator.py", "first", "--run", str(tiny.run)]):
        assert vp_operator.main() == 0
    rows = {r["generation"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert list(rows) == ["A-3", "B-3", "A-4", "B-4", "H-3"]
    assert all(r["passes"] and r["resign_threshold"] == -0.93 and r["seconds"] > 0 for r in rows.values())
    assert {r["target_batch"] for r in rows.values()} == {64}
    banked = {k: read(tiny.run / f"value_drift/{k}.json") for k in rows if k[0] != "H"}
    assert {k: r["value_drift"] for k, r in rows.items()} == {
        "H-3": None, **{k: {x: b[x] for x in ("moved", "signed", "mean_value")} for k, b in banked.items()}}
    assert rows["A-3"]["games_sha256"] == rows["B-3"]["games_sha256"] != rows["H-3"]["games_sha256"]
    assert [rows[x]["lever"]["value_target"]["mix"] for x in ("A-3", "B-3", "H-3")] == [0.0, 0.5, 0.0]
    with patch.object(vp_proofs, "visits_shown", side_effect=ValueError("no visits")), \
            patch("sys.argv", ["vp_operator.py", "first", "--run", str(tiny.run)]):
        assert vp_operator.main() == 1
    assert "no visits" in json.loads(capsys.readouterr().out.splitlines()[0])["refused"]


# ── Each proof on the real files, and the fault it refuses ─────────────────


def _mix(tiny, line: str, mix: float, edit: Any = None, collects: tuple[int, ...] = (3, 4)) -> dict:
    summary = read(tiny.gen(line, 4) / "train/manifest.json")["summary"]
    if edit is not None:
        edit(summary)
    return vp_proofs.value_mix_shown(line, mix, summary, [tiny.gen(line, g) / "collect" for g in collects], 0.25)


def test_the_value_mix_is_proven_from_the_loss_the_counts_and_the_rows(tiny):
    assert (_mix(tiny, "B", 0.5)["mix"], _mix(tiny, "B", 0.5)["effective"]) == (0.5, 1.0)
    assert _mix(tiny, "A", 0.0) == {"mix": 0.0}
    # a line that carries the other's target
    with pytest.raises(ValueError, match=r"proof of the value mix: the loss was called with 0\.0"):
        _mix(tiny, "A", 0.5)
    with pytest.raises(ValueError, match=r"proof of the value mix: the loss was called with 0\.5"):
        _mix(tiny, "B", 0.0)
    # a third (value_search_weight 0.5) is not a half
    with pytest.raises(ValueError, match="proof of the value mix"):
        _mix(tiny, "B", 0.5, lambda s: s.update(realised_search_wdl_frac=1 / 3))
    # the loss was asked for a half, and by its own count too few rows had anything to mix; or it kept no count
    for share in (0.0, 0.979, None):
        with pytest.raises(ValueError, match="proof of the value mix: by the loss's own count"):
            _mix(tiny, "B", 0.5, lambda s, x=share: s.update(realised_search_wdl_effective_frac=x))
    # the loss mixes nothing in A, yet a target was built from the search
    with pytest.raises(ValueError, match="a target built from the search"):
        _mix(tiny, "A", 0.0, lambda s: s["targets"].update(value_from_survivor_q=1))
    # the fraction alone, on a learn step that built no target
    with pytest.raises(ValueError, match="proof of the value target's sources"):
        _mix(tiny, "B", 0.5, lambda s: [s["targets"].pop(k) for k in vp_proofs.COUNTS])


def test_the_counts_are_recounted_from_both_generations_of_the_window(tiny):
    counted = read(tiny.gen("B", 4) / "train/manifest.json")["summary"]["targets"]
    rows = vp_proofs.training_rows([tiny.gen("B", g) / "collect" for g in (3, 4)], 0.25)
    counts, _, _ = vp_proofs.rebuilt_target(rows, 0.5)
    assert counts == {k: counted[k] for k in vp_proofs.COUNTS}
    assert len(rows["wdl_target"]) == counted["rows"]
    for window in ((4,), (3,), (2, 4)):  # half a window, or another one
        with pytest.raises(ValueError, match="proof of the value target's sources: the learn step counted"):
            _mix(tiny, "B", 0.5, collects=window)
    for k in ("rows", *vp_proofs.COUNTS):
        with pytest.raises(ValueError, match="proof of the value target's sources: the learn step counted"):
            _mix(tiny, "B", 0.5, lambda s, k=k: s["targets"].update({k: s["targets"][k] + 1}))


def test_the_rebuilt_target_is_the_learn_steps_own(tiny):
    """The proof's own rule against the target the learn step blends, on the same real rows."""
    from chess_anti_engine.replay.shard import open_shard_arrays
    from chess_anti_engine.simple_rl.learn import TrainSettings, prepare_targets

    parts = []
    for shard in vp_proofs._shards(tiny.gen("B", 3) / "collect"):
        with open_shard_arrays(shard, lazy=True, validate=False) as (arrays, _):
            parts.append({k: np.asarray(arrays[k]) for k in arrays if not k.startswith("_")})
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # a net sure of the draw where the survivor leads: its draw share is cut to what the survivor's Q leaves
    rows["root_net_wdl"][::3], rows["root_survivor_q"][::3] = (0.0, 1.0, 0.0), 0.6
    settings = TrainSettings(**read(tiny.gen("B", 3) / "train/manifest.json")["config"]["settings"])
    ready, _ = prepare_targets({k: x.copy() for k, x in rows.items()}, settings)
    _, target, outcome = vp_proofs.rebuilt_target(rows, 0.5)
    blended = 0.5 * np.asarray(outcome) + 0.5 * ready["search_wdl"].astype(np.float64)
    np.testing.assert_allclose(np.asarray(target), blended, atol=2e-3)  # stored as float16


def test_a_target_that_is_the_outcome_again_is_refused(tiny):
    """Counts and fraction in order, and the survivor's value says what the result said: nothing was changed."""
    real = vp_proofs.training_rows

    def echo(collects, frac):
        rows = real(collects, frac)
        won = 1.0 - rows["wdl_target"].astype(np.float64)
        return {**rows, "root_survivor_q": won, "root_net_wdl": np.eye(3)[rows["wdl_target"].astype(int)],
                "has_root_survivor_q": np.ones(len(won), bool), "has_root_net_wdl": np.ones(len(won), bool),
                "has_search_wdl": np.zeros(len(won), bool)}

    n = read(tiny.gen("B", 4) / "train/manifest.json")["summary"]["targets"]["rows"]
    with patch.object(vp_proofs, "training_rows", echo), pytest.raises(ValueError, match="proof that the target moved"):
        _mix(tiny, "B", 0.5, lambda s: s["targets"].update(dict.fromkeys(vp_proofs.COUNTS, 0), value_from_survivor_q=n))


def test_bs_first_value_loss_is_not_as(tiny):
    """The same games from the same net: an equal value loss is an equal target. Read once, at the fork."""
    first, second = (x["lever"]["value_target"] for x in tiny.end["generations"]["B"])
    losses = [read(tiny.gen(x, 3) / "train/manifest.json")["summary"]["losses"]["wdl_loss"] for x in "BA"]
    assert [first["value_loss"], first["control_value_loss"]] == losses
    assert "value_loss" not in second
    assert abs(losses[0] - losses[1]) > v.LOSS_APART
    with pytest.raises(ValueError, match=r"proof that the target moved: its value loss .*, on the same games"):
        vp_proofs.differs_from_control("B", tiny.gen("A", 3), tiny.gen("A", 3))
    with patch.object(v, "LOSS_APART", 10.0), pytest.raises(ValueError, match="proof that the target moved"):
        vp_checks.check_generation(tiny.run, "B", 3)  # and the audit asks for it
    other = vp_proofs.differs_from_control("B", tiny.gen("B", 4), tiny.gen("A", 4))  # other games: nothing to compare
    assert other == {"control_value_loss": "not compared: the two collects differ"}


@pytest.mark.parametrize(("change", "ok"), [
    ({}, True), ({"has_root_survivor_q": 2}, True), ({"has_root_survivor_q": 3}, False), ({"both": 1}, False),
    ({"proven": 2}, True), ({"proven": 3}, False)])
def test_the_sources_have_the_registered_bounds(change, ok):
    """Of 100 rows: 2 on the stored search value, or 2 proven draws, pass and 3 do not; not one may have no search value."""
    n = 100
    rows = {"search_wdl": np.tile([0.5, 0.3, 0.2], (n, 1)), "has_search_wdl": np.ones(n, bool), "root_survivor_q": np.full(n, 0.2),
            "has_root_survivor_q": np.ones(n, bool), "root_net_wdl": np.tile([0.3, 0.4, 0.3], (n, 1)),
            "has_root_net_wdl": np.ones(n, bool), "wdl_target": np.zeros(n, int)}
    if some := change.get("proven"):
        rows["search_wdl"][:some], rows["root_survivor_q"][:some] = (0, 1, 0), 0.0
    for k, some in ((k, x) for k, x in change.items() if k != "proven"):
        for name in (("has_root_survivor_q", "has_search_wdl") if k == "both" else (k,)):
            rows[name][:some] = False
    counts, _, _ = vp_proofs.rebuilt_target(rows, 0.5)
    summary = {"realised_search_wdl_frac": 0.5, "realised_search_wdl_effective_frac": 1.0, "targets": {"rows": n, **counts}}
    with patch.object(vp_proofs, "training_rows", lambda *a: rows):
        if ok:
            assert vp_proofs.value_mix_shown("B", 0.5, summary, [], 0.05)["survivor_share"] >= v.SURVIVOR_MIN
        else:
            with pytest.raises(ValueError, match="too few rows carry the survivor's value"):
                vp_proofs.value_mix_shown("B", 0.5, summary, [], 0.05)


def test_a_proven_draw_and_a_row_without_a_value_keep_what_they_have():
    rows = {"search_wdl": np.array([[0, 1, 0], [0.6, 0.2, 0.2], [0, 0, 0], [0.1, 0.1, 0.8]], float),
            "has_search_wdl": np.array([1, 1, 0, 1], bool), "root_survivor_q": np.array([0.0, 0.0, 0.0, 0.5]),
            "has_root_survivor_q": np.array([1, 0, 0, 1], bool), "root_net_wdl": np.tile([0.1, 0.8, 0.1], (4, 1)),
            "has_root_net_wdl": np.ones(4, bool), "wdl_target": np.array([0, 2, 1, 0])}
    counts, target, _ = vp_proofs.rebuilt_target(rows, 0.5)
    assert list(counts.values()) == [1, 1, 1, 1]
    np.testing.assert_allclose(np.asarray(target), [[0.5, 0.5, 0], [0.3, 0.1, 0.6], [0, 1, 0], [0.75, 0.25, 0]])


def test_the_visits_are_each_lines_own_count(tiny):
    """H's collect at A's budget, and A's at H's, are refused: a setting that is recorded and not searched."""
    assert vp_proofs.visits_shown("H", tiny.gen("H", 3) / "collect", 200)["exactly"] >= 0.95
    with pytest.raises(ValueError, match="proof of the visits, full searches of 200"):
        vp_proofs.visits_shown("H", tiny.gen("A", 3) / "collect", 200)
    with pytest.raises(ValueError, match="proof of the visits, full searches of 100"):
        vp_proofs.visits_shown("A", tiny.gen("H", 3) / "collect", 100)


@pytest.mark.parametrize(("ratio", "deeper", "ok"), [
    (1.0, False, True), (0.79, False, False), (1.26, False, False), (1.26, True, True), (1.25, True, False), (1.0, True, False)])
def test_the_calls_a_ply_tell_a_deeper_search_from_the_forks(ratio, deeper, ok):
    visits = {"searches": 200, "exactly": 0.99}
    with patch.object(vo_search, "calls_a_ply", lambda s: s["calls"]):
        if ok:
            assert vp_proofs.calls_shown("H", {"calls": ratio}, {"calls": 1.0}, visits, deeper=deeper)["ratio"] == ratio
        else:  # the refusal names its proof and keeps the visit totals
            with pytest.raises(ValueError, match=r"proof of the evaluator's calls a ply: .*visits passed: .*'searches': 200"):
                vp_proofs.calls_shown("H", {"calls": ratio}, {"calls": 1.0}, visits, deeper=deeper)


def test_the_cache_is_shown_in_every_process_or_in_none():
    def stats(*hits: int) -> dict:
        return {"procs": [{"leaf_cache": {"hits": h, "lookups": h}} for h in hits]}

    assert vp_proofs.cache_shown("A", stats(0, 0), 0) == {"entries": 0, "hits": [0, 0]}
    assert vp_proofs.cache_shown("A", stats(3, 9), 1024)["hits"] == [3, 9]
    for hits, entries in (((3, 0), 1024), ((0, 0), 1024), ((0, 1), 0)):
        with pytest.raises(ValueError, match="proof of the leaf cache"):
            vp_proofs.cache_shown("A", stats(*hits), entries)
    for bad in ({"procs": []}, {"procs": [{}]}):
        with pytest.raises(ValueError, match="no leaf cache counters"):
            vp_proofs.cache_shown("A", bad, 0)


# ── The resignation threshold of the oldest audit ──────────────────────────


def test_the_audits_threshold_is_the_runs_and_minus_point_nine_before_vp(tmp_path, monkeypatch):
    """One synthetic collect whose games resigned at -0.95, through the audit every run uses: accepted at the threshold its
    statistics name and at no other. VM, VN and VO keep -0.9."""
    assert {x.RESIGN_AT for x in (tied_phase_checks.Phase, vm_checks.VmPhase, vn_checks.VnPhase, vo_checks.VoPhase)} == {-0.9}
    monkeypatch.setattr(vn_checks.vk_checks, "N", 2)  # the synthetic VK parent of VN's tests
    for name in ("as_before", "stats_of_the_old"):
        (tmp_path / name).mkdir()
    vnt._collect_audit(tmp_path / "as_before", "M", 6, 100, 0)
    monkeypatch.setattr(vn_checks.VnPhase, "RESIGN_AT", -0.93)
    with pytest.raises(ValueError, match="threshold"):
        vnt._collect_audit(tmp_path / "stats_of_the_old", "M", 6, 100, 0)
    (d,) = {p.parent for p in (tmp_path / "as_before").rglob("collect/stats.json") if read(p).get("resign")}
    stats = read(d / "stats.json")
    stats["resign"]["threshold"] = -0.93
    from chess_anti_engine.simple_rl.common import is_holdout_game

    counts = tied_phase_checks.game_counts(d / "games.jsonl", stats, resign_at=-0.93)
    assert counts["resigned"] == 900
    # a short game played twice alike in one collect: one id at two places in the deal, still 3,840 games
    lines = [json.loads(x) for x in (d / "games.jsonl").read_text().splitlines()]
    a, b = [g for g in lines if not is_holdout_game(g["game_id"], 0.05)][:2]
    b["game_id"] = a["game_id"]
    (tmp_path / "twice.jsonl").write_text("".join(json.dumps(g) + "\n" for g in lines))
    assert a["dole_index"] != b["dole_index"]
    assert tied_phase_checks.game_counts(tmp_path / "twice.jsonl", stats, resign_at=-0.93) == counts
    stats["resign"]["threshold"] = -0.96  # the games' own -0.95 lies above it
    with pytest.raises(ValueError, match="resign"):
        tied_phase_checks.game_counts(d / "games.jsonl", stats, resign_at=-0.96)


# ── The supervisor: what ends an arm, and what ends the run ────────────────


def _bound(tmp: Path) -> dict:
    """A parent of which only the names exist: the copies and the audit are replaced below."""
    one = {"source": "F", "vk_source": "M", "base": 2, "loop": str(tmp / "VO/F/loop"), "seal": "0", "w_wdl": 0.25,
           "history_ns": [], "history_lost_ns": [], "history_unrecorded": []}
    return {"kind": "VO", "run": str(tmp / "VO"), "end_sha256": "e", "decision": {}, "main_line": "F", "unread_arms": [],
            "origin": 2, "revision": "c", "train_jsonl": "", "train_sha256": "", "syzygy": "",
            "lines": {line: dict(one) for line in vp_checks.TABLE}}


class Synthetic(vp_tiny.Walk):
    """The whole supervisor over synthetic generations. ``bad``: generations whose child rejects itself; ``moves``: the value
    of B's net by generation, 0.1 where not given; ``wrong``: a line's wrong resignations of 100; ``stop``: a stop that reaches
    the child of this job while it shuts down: (its reason, the child's exit code)."""

    def __init__(self, tmp: Path, bad: tuple[str, ...] = (), moves: dict[int, Any] | None = None,
                 wrong: dict[str, int] | None = None, lost: tuple[str, ...] = (), spoil: Any = None, refused: str = "",
                 stop: dict[str, tuple[str, int]] | None = None, **more: Any) -> None:
        self.spoil, self.stop = spoil, stop or {}
        super().__init__(tmp, _bound(tmp), lost, self.generation, **more)
        self.bad, self.read, moves = bad, [], moves or {}

        def prepare(run: Path, _ready: Any = None) -> dict:
            for line in vp_checks.TABLE:
                p, b = vn_checks.copied(read(run / "start.json"), line)
                for g in range(b + 1):
                    (run / line / f"loop/gen_{g:04d}/collect").mkdir(parents=True)
                    games = Path(p["loop"]) / f"gen_{g:04d}/collect/games.jsonl"
                    if games.exists():
                        shutil.copy(games, run / line / f"loop/gen_{g:04d}/collect/games.jsonl")
            (run / "prepared.json").write_text("{}")
            return {}

        def check_generation(_run: Path, line: str, g: int) -> dict:
            self.read.append(f"{line}-{g}")
            if f"{line}-{g}" == refused:
                raise ValueError("the supervisor's own check")
            return vnt._row(line, g, wrong=(wrong or {}).get(line, 0))

        def values(net: Path, *_: Any) -> Any:
            return np.zeros(4) + moves.get(int(net.parent.parent.name[4:]), 0.1)

        self.patches += [patch.object(vp_checks, "prepare", prepare), patch.object(vp_checks, "verify_prepared", lambda run, quick=False: {"ok": 1}),
                         patch.object(vp_checks, "lineage_bytes", lambda parent: dict.fromkeys(parent["lines"], 1)),
                         patch.object(vp_checks, "check_generation", check_generation),
                         patch.object(vp_proofs, "values", values),
                         patch.object(vp_control, "sha", lambda p: sha(p) if p.exists() else "0")]

    def generation(self, run: Path, line: str, g: int) -> tuple[int, str]:
        d = run / line / f"loop/gen_{g:04d}"
        (d / "collect").mkdir(parents=True)
        (d / "collect/games.jsonl").write_text(json.dumps({"g": g}) + "\n")
        if f"{line}-{g}" not in self.bad:
            (d / "phase.json").write_text(json.dumps({"line": line, "g": g}))
            return 0, ""
        why = {"stage": "train", "generation": g, "line": line, "reason": "ValueError: made up"}
        code, said = 12, "VP_INVALID train: made up\n"
        if self.spoil is not None:
            code, said = self.spoil(d, why) or (code, said)
        if not (d / "invalid.json").exists():
            (d / "invalid.json").write_text(json.dumps(why, sort_keys=True))
        return code, said

    def launch(self, si: dict, request: dict, log: Path, _reserve: int, _need: int) -> dict:
        rec = super().launch(si, request, log, _reserve, _need)
        if stop := self.stop.get(request["label"]):
            rec.update(interrupted=stop[0], code=stop[1])
            (self.run / "PAUSE").touch()  # whatever stopped it is still there at the next dispatch
        return rec


def _run(w: Synthetic, code: int | None = None) -> int:
    """Start (or go on after ``code``) to the end, the operator removing the pause of an early rejection each time."""
    code = w.start() if code is None else code
    while code == vm_control.EXIT_PAUSED and (w.run / "PAUSE").exists():
        (w.run / "PAUSE").unlink()
        code = w.resume()
    return code


@pytest.fixture
def table():
    with vp_tiny.replaced({"A": 5, "B": 5, "H": 3}):
        yield ["I", "A-3", "B-3", "A-4", "B-4", "H-3", "A-5", "B-5", "A-6", "B-6", "H-4", "A-7", "B-7", "H-5"]


def _without(order: list[str], line: str, after: int) -> list[str]:
    return [x for x in order if not (x.startswith(line) and int(x[2:]) > after)]


@pytest.mark.usefixtures("table")
def test_the_synthetic_walk_runs_every_job_in_order(tmp_path, table):
    with Synthetic(tmp_path) as w:
        assert w.start() == 0
        assert w.launched == table
        out = w.recount()
    assert out["stopped_lines"] == out["rejected"] == {}
    assert set(out["continue_from"]) == {"A", "B", "H"}


@pytest.mark.parametrize("bad", ["B-3", "B-5", "B-7", "H-3", "H-4", "H-5"])
def test_a_rejected_generation_ends_its_arm_and_nothing_else(tmp_path, table, capsys, bad):
    line, g = bad[0], int(bad[2:])
    with Synthetic(tmp_path, bad=(bad,)) as w:
        assert _run(w) == 0
        assert w.launched == _without(table, line, g)
        assert bad not in w.read  # never audited as a generation, so never sealed
        assert f"rejected {bad}: line {line} ends, the other lines go on" in capsys.readouterr().out
        assert not (w.run / "PAUSE").exists()
        out = w.recount()
    end = read(w.run / "end.json")
    assert end["stopped"] == {line: g}
    assert [r["generation"] for r in end["generations"][line]] == list(range(3, g))
    rejected = end["rejected"][line]
    assert (rejected["generation"], rejected["stage"], rejected["reason"]) == (g, "train", "ValueError: made up")
    assert read(w.run / f"lines_stopped/{line}.json") == {"generation": g, "invalid": rejected["invalid"]}
    assert set(out["continue_from"]) == {"A", "B", "H"} - {line}
    lost = out["elapsed"]["lines"][line]["this_run"]
    assert lost["generations"] == g - 3
    assert lost["lost_ns"] > 0  # its time counts as lost, in no total


def test_both_arms_can_end_and_a_goes_on(tmp_path, table):
    with Synthetic(tmp_path, bad=("B-3", "H-3")) as w:
        assert _run(w) == 0
        assert w.launched == _without(_without(table, "B", 3), "H", 3)
        assert w.recount()["stopped_lines"] == {"B": 3, "H": 3}


@pytest.mark.parametrize("bad", ["B-3", "B-4", "H-3"])
def test_an_early_rejection_pauses_the_run_before_its_next_job(tmp_path, table, bad):
    """Rounds 1 and 2, where the record's restart rule may answer it: exit 75 with nothing started after it. The marker
    keeps the run paused; without it a resume goes on without the line and does not pause for it again."""
    order = _without(table, bad[0], int(bad[2:]))
    done = order[:order.index(bad) + 1]
    with Synthetic(tmp_path, bad=(bad,)) as w:
        assert w.start() == vm_control.EXIT_PAUSED
        assert (w.launched, (w.run / "PAUSE").exists()) == (done, True)
        assert w.resume() == vm_control.EXIT_PAUSED
        assert w.launched == done
        (w.run / "PAUSE").unlink()
        assert w.resume() == 0
        assert w.launched == order


def test_only_a_rejection_of_the_first_two_rounds_pauses(tmp_path, table):
    """Not a later one (B-5 is round 3, H-4 round 4), and not a stop, which is no reason for a restart."""
    for name, kw in (("late", {"bad": ("B-5", "H-4")}), ("drift", {"moves": {4: 0.41}}), ("wrong", {"wrong": {"H": 60}})):
        with Synthetic(tmp_path / name, **kw) as w:  # pyright: ignore[reportArgumentType]
            assert w.start() == 0
    si = {"table": vp_checks.roster(), "lines": ["A", "B", "H"], "bases": dict.fromkeys("ABH", 2)}
    one = SimpleNamespace(si=si, planned=vp_control.Run.planned, CHECKS=vp_checks)
    rounds = {x: vp_control.Run.round_of(one, {"label": x}) for x in table[1:]}  # pyright: ignore[reportArgumentType]
    assert rounds == {"A-3": 1, "B-3": 1, "A-4": 2, "B-4": 2, "H-3": 2, "A-5": 3, "B-5": 3, "A-6": 4, "B-6": 4, "H-4": 4,
                      "A-7": 5, "B-7": 5, "H-5": 5}


@pytest.mark.parametrize("lost", ["A-5", "H-4", "A-7"])
def test_a_resume_after_a_rejection_skips_the_ended_arm(tmp_path, table, lost):
    """The supervisor dies later in the run; the resume rebuilds the same plan and does not start the arm again."""
    with Synthetic(tmp_path, bad=("B-4",), lost=(lost,)) as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            _run(w)
        assert w.resume() == 0
        order = _without(table, "B", 4)
        k = order.index(lost)
        assert w.launched == order[:k + 1] + order[k:]
        assert w.recount()["stopped_lines"] == {"B": 4}


def test_a_supervisor_lost_between_the_rejection_and_the_lines_marker(tmp_path, table):
    """The rejection's record is on the disk and the marker that ends the line is not: the resume writes it, and moves
    nothing of the rejected generation aside."""
    with Synthetic(tmp_path, bad=("B-4",)) as w:
        def dies(*_args: Any):
            raise vp_tiny.SupervisorLost

        with patch.object(vp_control.Run, "end_line", dies), pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        assert not (w.run / "lines_stopped").exists()
        (w.run / "PAUSE").unlink()
        assert w.resume() == vm_control.EXIT_PAUSED  # nobody can have read the first pause: it is set again
        assert _run(w, vm_control.EXIT_PAUSED) == 0
        assert w.launched == _without(table, "B", 4)
        assert (w.run / "B/loop/gen_0004/invalid.json").exists()
        assert w.recount()["rejected"]["B"]["generation"] == 4


@pytest.mark.parametrize("code", [12, -15])  # the child came to its own exit, or the stop's signal ended it
@pytest.mark.parametrize(("bad", "reason"), [("B-4", "marker"), ("B-5", "marker"), ("H-4", "signal"), ("H-3", "disk"), ("B-6", "clock")])
def test_a_stop_that_reaches_a_rejected_child_leaves_it_rejected(tmp_path, table, capsys, bad, reason, code):
    """The child has written its rejection and is shutting down when the stop comes. The run stops before its next job, and a
    resume goes on without the line, whichever round it is."""
    line, g = bad[0], int(bad[2:])
    order = _without(table, line, g)
    done = order[:order.index(bad) + 1]
    with Synthetic(tmp_path, bad=(bad,), stop={bad: (reason, code)}) as w:
        assert (w.start(), w.launched) == (vm_control.EXIT_PAUSED, done)
        assert f"rejected {bad}: line {line} ends" in capsys.readouterr().out  # said before the run leaves
        assert (w.run / f"lines_stopped/{line}.json").exists()
        assert (w.resume(), w.launched) == (vm_control.EXIT_PAUSED, done)
        (w.run / "PAUSE").unlink()
        assert (w.resume(), w.launched) == (0, order)
        assert bad not in w.read
        assert (w.run / f"{line}/loop/gen_{g:04d}/invalid.json").exists()  # not moved aside
        out = w.recount()
    end = read(w.run / "end.json")
    assert (end["stopped"], end["rejected"][line]["reason"]) == ({line: g}, "ValueError: made up")
    assert [(j["interrupted"], j["code"]) for j in end["jobs"] if j["name"].startswith(f"{bad}_")] == [(reason, code)]
    assert out["elapsed"]["lines"][line]["this_run"]["lost_ns"] > 0


def _cut_short(d: Path, _why: dict) -> None:
    (d / "invalid.json").write_text('{"generation": 5, "li')


@pytest.mark.usefixtures("table")
@pytest.mark.parametrize(("spoil", "code", "admitted"), [
    (_cut_short, -15, True), (lambda d, why: (12, ""), -15, True), (lambda d, why: why.update(line="A"), 12, True), (None, 1, True),
    (None, 12, False)])
def test_a_stopped_child_with_incomplete_evidence_is_not_taken_for_rejected(tmp_path, spoil, code, admitted):
    """A cut file, nothing said in the log, another line's name, an exit that is neither the rejection's nor a signal's, a log
    without the gate's admission."""
    real = vp_control.Run.admitted
    with Synthetic(tmp_path, bad=("B-5",), spoil=spoil, stop={"B-5": ("marker", code)}) as w, patch.object(
            vp_control.Run, "admitted", lambda run, text: (admitted or "VP_INVALID" not in text) and real(run, text)):
        assert w.start() == vm_control.EXIT_PAUSED
        assert "invalid" not in read(w.run / "jobs/B-5_a00_0.json")
        (w.run / "PAUSE").unlink()
        assert w.resume() == vm_control.EXIT_STOPPED
        assert w.launched[-1] == "B-5"
    assert "B-5: the child's own check rejected the generation" in read(w.run / "stopped.json")["reason"]


@pytest.mark.usefixtures("table")
def test_a_stop_softens_neither_as_rejection_nor_the_end_of_the_budget(tmp_path):
    with Synthetic(tmp_path / "a", bad=("A-5",), stop={"A-5": ("marker", 12)}) as w:
        assert w.start() == vm_control.EXIT_PAUSED
        assert "invalid" not in read(w.run / "jobs/A-5_a00_0.json")
        (w.run / "PAUSE").unlink()
        assert (w.resume(), w.launched[-1]) == (vm_control.EXIT_STOPPED, "A-5")
    with Synthetic(tmp_path / "b", bad=("B-5",), stop={"B-5": ("budget", 12)}) as w:
        assert w.start() == vm_control.EXIT_STOPPED
    assert read(w.run / "stopped.json")["reason"] == "budget"


REJECTED = """
import json, sys, time
from pathlib import Path
d, pause, how = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
d.mkdir(parents=True)
(d / "invalid.json").write_text(json.dumps({"stage": "train", "generation": 5, "line": "B", "reason": "ValueError: made up"}))
print("gpu_gate: rl_vp_phase: OK", "VP_ADMITTED", "VP_INVALID train: made up", sep=chr(10), flush=True)
pause.touch()
time.sleep(60 if how == "slow" else 0)
sys.exit(12)
"""


@pytest.mark.parametrize("how", ["slow", "at once"])
def test_a_pause_set_while_a_real_child_shuts_down(tmp_path, table, how):
    """The supervisor's own launch and stop on a real process that rejects its generation, and is then found by the marker
    while it still runs, or as it exits."""
    popen = subprocess.Popen

    def launch(run: Any, request: dict, *args: Any) -> dict:
        if request["label"] != "B-5":
            return w.launch(run.si, request, *args)
        w.launched.append("B-5")
        return vn_control.Run.launch(run, request, *args)

    def child(_argv: list[str], **kw: Any) -> Any:
        return popen([sys.executable, "-c", REJECTED, str(w.run / "B/loop/gen_0005"), str(w.run / "PAUSE"), how], **kw)

    with Synthetic(tmp_path) as w, patch.object(vp_control.Run, "launch", launch):
        with patch.object(vn_control.subprocess, "Popen", child):
            assert w.start() == vm_control.EXIT_PAUSED
        rec = read(w.run / "jobs/B-5_a00_0.json")
        assert (rec["interrupted"], rec["invalid"]) == ("marker", True)
        assert rec["code"] in ((-15,) if how == "slow" else (-15, 12))
        (w.run / "PAUSE").unlink()
        assert (w.resume(), w.launched) == (0, _without(table, "B", 5))
        assert w.recount()["stopped_lines"] == {"B": 5}


@pytest.mark.usefixtures("table")
def test_as_rejection_ends_the_run(tmp_path):
    with Synthetic(tmp_path, bad=("A-4",)) as w:
        assert w.start() == vm_control.EXIT_STOPPED
        assert w.launched == ["I", "A-3", "B-3", "A-4"]
    assert "A-4: the child's own check rejected the generation" in read(w.run / "stopped.json")["reason"]


def _with_receipt(d: Path, _why: dict) -> None:
    (d / "phase.json").write_text("{}")


def _holds(text: str) -> Any:
    """The child leaves this as its rejection; a list, a number or null is JSON and says nothing of a generation."""
    def spoil(d: Path, _why: dict) -> tuple[int, str]:
        d.mkdir(exist_ok=True)
        (d / "invalid.json").write_text(text)
        (d / "invalid.json").chmod(0o444)
        return 12, "VP_INVALID train: made up\n"
    return spoil


def _of_no_check(_d: Path, why: dict) -> tuple[int, str]:
    why.update(stage="receipt")  # said twice alike, and no check of the child's has this name
    return 12, "VP_INVALID receipt: made up\n"


@pytest.mark.usefixtures("table")
@pytest.mark.parametrize(("spoil", "message"), [
    (lambda d, why: why.update(line="A"), "rejection evidence"),
    (lambda d, why: why.update(generation=9), "rejection evidence"),
    (lambda d, why: why.update(stage="receipt"), "rejection evidence"),
    (lambda d, why: why.update(more=1), "rejection evidence"),
    (_of_no_check, "rejection evidence"),
    (_holds("null"), "invalid.json holds no object"), (_holds("12"), "invalid.json holds no object"),
    (_holds('["stage", "generation", "line", "reason"]'), "invalid.json holds no object"),
    (_with_receipt, "rejection evidence"),  # a sealed generation cannot be a rejected one
    (lambda d, why: (12, ""), "rejection evidence"),  # the child never said it
    (lambda d, why: (1, "VP_INVALID train: made up\n"), "rejection record"),  # it died of something else
    (lambda d, why: (-9, "VP_INVALID train: made up\n"), "rejection record")])  # or was killed, and not by a stop of this run
def test_a_rejection_that_is_not_the_childs_own_ends_the_run(tmp_path, spoil, message):
    with Synthetic(tmp_path, bad=("B-4",), spoil=spoil) as w:
        assert w.start() == vm_control.EXIT_STOPPED
        assert w.launched[-1] == "B-4"
    assert message in read(w.run / "stopped.json")["reason"]


@pytest.mark.usefixtures("table")
def test_the_supervisors_own_refusal_of_an_arm_ends_the_run(tmp_path):
    """The child passed the generation and the supervisor does not: the two disagree, and nothing is run on that."""
    with Synthetic(tmp_path, refused="B-4") as w:
        assert w.start() == vm_control.EXIT_STOPPED
    assert "B-4: the supervisor's own check" in read(w.run / "stopped.json")["reason"]


@pytest.mark.usefixtures("table")
def test_a_changed_rejection_or_marker_fails_the_recount(tmp_path):
    with Synthetic(tmp_path, bad=("B-4",)) as w:
        assert _run(w) == 0
        for path in (w.run / "B/loop/gen_0004/invalid.json", w.run / "lines_stopped/B.json"):
            held = path.read_bytes()
            path.chmod(0o644)
            path.write_text(json.dumps({**json.loads(held), "generation": 4, **({"reason": "x"} if path.name == "invalid.json" else {
                "invalid": "0"})}))
            with pytest.raises(ValueError, match=r"stopped-line record|inconsistent"):
                w.recount()
            path.write_bytes(held)
        w.recount()


def test_a_false_resignation_stop_ends_its_arm_with_its_generation_sealed(tmp_path, table):
    with Synthetic(tmp_path, wrong={"H": 60}) as w:
        assert w.start() == 0
        assert w.launched == _without(table, "H", 3)
        assert w.recount()["stopped_lines"] == {"H": 3}
    assert [r["generation"] for r in read(w.run / "end.json")["generations"]["H"]] == [3]


@pytest.mark.usefixtures("table")
def test_as_false_resignation_stop_ends_the_run(tmp_path):
    with Synthetic(tmp_path, wrong={"A": 60}) as w:
        assert w.start() == vm_control.EXIT_STOPPED
        assert w.launched == ["I", "A-3"]


# ── The drift stop ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(("moves", "ends"), [
    ({4: 0.41}, 4), ({4: -0.21}, 4), ({3: 0.45}, 3), ({3: 0.35, 4: 0.6, 5: 0.85, 6: 0.99, 7: 0.99}, None), ({4: 0.39}, None),
    ({4: np.array([0.5, -0.3, 0.5, -0.3])}, 4)])  # half up, half down: the mean value is the same and every position moved
def test_b_ends_when_its_values_move_by_more_than_the_limit(tmp_path, table, moves, ends):
    """From one generation to the next, in either direction, the first against the fork's net; a slow climb is no stop."""
    with Synthetic(tmp_path, moves=moves) as w:
        assert w.start() == 0
        assert w.launched == (table if ends is None else _without(table, "B", ends))
        out = w.recount()
    end = read(w.run / "end.json")
    assert end["stopped"] == ({} if ends is None else {"B": ends})
    assert end["rejected"] == {}
    last = 7 if ends is None else ends
    assert sorted(p.name for p in (w.run / "value_drift").iterdir()) == [
        *(f"A-{g}.json" for g in range(3, 8)), *(f"B-{g}.json" for g in range(3, last + 1))]
    assert len(out["value_drift"]) == 5 + last - 2
    assert [r["generation"] for r in end["generations"]["B"]] == list(range(3, last + 1))  # a stop's own generation is sealed


@pytest.mark.usefixtures("table")
def test_the_drift_is_recomputed_and_the_stop_is_judged_on_the_banked_reading(tmp_path):
    with Synthetic(tmp_path, moves={4: 0.4001}, lost=("A-5",)) as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        # another host's last digits: the same stop
        near = {4: 0.3999}
        with patch.object(vp_proofs, "values", lambda net, *_: np.zeros(4) + near.get(int(net.parent.parent.name[4:]), 0.1)):
            assert w.resume() == 0
            assert w.recount()["stopped_lines"] == {"B": 4}
        with patch.object(vp_proofs, "values", lambda *a: np.full(4, 0.2)), pytest.raises(ValueError, match="value drift of A-3"):
            w.recount()
        path = w.run / "value_drift/B-4.json"
        path.unlink()
        with pytest.raises(ValueError, match="no banked value drift of B-4"):
            w.recount()


@pytest.mark.usefixtures("table")
def test_a_stopped_rejection_is_judged_again_by_a_later_walk(tmp_path):
    """The record says that B-5 rejected its generation before the stop. A resume does not take its word: with the evidence changed
    since, it goes no further, and says that the evidence is the reason (the line's marker would not match either)."""
    with Synthetic(tmp_path, bad=("B-5",), stop={"B-5": ("marker", -15)}) as w:
        assert w.start() == vm_control.EXIT_PAUSED
        launched = list(w.launched)
        (w.run / "PAUSE").unlink()
        path = w.run / "B/loop/gen_0005/invalid.json"
        held = path.read_bytes()
        for changed in ({**json.loads(held), "line": "A"}, None):
            path.chmod(0o644)
            path.write_text(json.dumps(changed))
            with pytest.raises(ValueError, match=r"rejection evidence|holds no object"):
                w.resume()
        assert w.launched == launched
        path.write_bytes(held)
        assert w.resume() == 0


@pytest.mark.parametrize("kept", [12, None])
@pytest.mark.parametrize("why", [{"bad": ("B-5",)}, {"moves": {5: 0.41}}], ids=["rejection", "drift"])
def test_a_lines_stop_cut_short_by_a_lost_supervisor_is_written_again(tmp_path, table, why, kept):
    """The supervisor is lost inside the write of the marker that ends B, or before it gets its name. One resume writes it again."""
    def lost(path: Path, data: dict) -> None:
        if path.parent.name == "lines_stopped":
            path.write_text(json.dumps(data)[:kept])
            raise vp_tiny.SupervisorLost
        vn_checks.write(path, data)

    with Synthetic(tmp_path, **why) as w:
        with patch.object(vn_control, "write", lost), pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        assert [p.name for p in (w.run / "lines_stopped").iterdir()] == ["B.json.pending"]
        assert (w.resume(), w.launched) == (0, _without(table, "B", 5))
        assert read(w.run / "attempts/01.json")["aside"] == ["lines_stopped/B.json.pending"]
        assert read(w.run / "lines_stopped/B.json")["generation"] == 5
        assert w.recount()["stopped_lines"] == {"B": 5}


@pytest.mark.parametrize("kept", [30, None])
def test_a_reading_cut_short_by_a_lost_supervisor_is_made_again(tmp_path, table, kept):
    """The supervisor is lost inside the write of B-4's reading, or before it gets its name. It is never under that name, so
    nothing reads it; the resume moves it aside, reads the nets again and stops B."""
    def lost(path: Path, data: dict) -> None:
        if path.parent.name == "value_drift" and path.name.startswith("B-4"):
            path.write_text(json.dumps(data)[:kept])
            raise vp_tiny.SupervisorLost
        vn_checks.write(path, data)

    with Synthetic(tmp_path, moves={4: 0.41}) as w:
        with patch.object(vn_control, "write", lost), pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        folder = w.run / "value_drift"
        assert sorted(p.name for p in folder.iterdir()) == ["A-3.json", "A-4.json", "B-3.json", "B-4.json.pending"]
        assert vp_operator.drift(w.run, "B-4") is None
        assert (w.resume(), w.launched) == (0, _without(table, "B", 4))
        assert read(w.run / "attempts/01.json")["aside"] == ["value_drift/B-4.json.pending"]
        assert (w.run / "aside/01/value_drift/B-4.json.pending").exists()  # nothing is deleted
        assert read(folder / "B-4.json")["moved"] == pytest.approx(0.31)
        assert w.recount()["stopped_lines"] == {"B": 4}


def test_what_a_resume_moves_aside_unread(tmp_path):
    """Of the three folders of published records: a temporary name, whatever it holds, and a reading or a line's stop that does not
    parse. A whole one stays, also a changed one: the walk judges it."""
    for name, held in (("validated/B-4_a00.json", "{}"), ("validated/B-5_a00.json.pending", "{}"), ("value_drift/A-3.json", "{}"),
                       ("value_drift/B-3.json", ""), ("value_drift/B-4.json.pending", "{}"), ("lines_stopped/B.json", '{"gen'),
                       ("lines_stopped/H.json", "{}"), ("lines_stopped/H.json.pending", "{}")):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(held)
    assert [str(p.relative_to(tmp_path)) for p in vp_control.Run.unfinished(tmp_path)] == [
        "validated/B-5_a00.json.pending", "lines_stopped/B.json", "lines_stopped/H.json.pending", "value_drift/B-3.json",
        "value_drift/B-4.json.pending"]
    assert vp_control.Run.unfinished(tmp_path / "validated") == []  # a run without either folder


@pytest.mark.parametrize("left", [b"", b"\0" * 90, b'{"generation": 4, "mean_va'], ids=["empty", "zeros", "cut"])
def test_a_reading_that_does_not_parse_is_made_again_by_a_resume_and_refused_offline(tmp_path, table, left):
    order = _without(table, "B", 4)
    k = order.index("A-5")
    with Synthetic(tmp_path, moves={4: 0.41}, lost=("A-5",)) as w:
        with pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        path = w.run / "value_drift/B-4.json"
        whole = path.read_bytes()
        path.write_bytes(left)
        assert (w.resume(), w.launched) == (0, order[:k + 1] + order[k:])
        assert path.read_bytes() == whole
        assert "value_drift/B-4.json" in read(w.run / "attempts/01.json")["aside"]
        w.recount()
        path.write_bytes(left)
        with pytest.raises((json.JSONDecodeError, UnicodeDecodeError)):
            w.recount()


@pytest.mark.parametrize("kind", ["false resignation", "drift"])
@pytest.mark.parametrize("lost", ["before the reading", "before the marker", "at the next job", "marker removed"])
def test_a_resume_cannot_pass_a_stop(tmp_path, table, kind, lost):
    """The supervisor dies at any point after the stopping generation's seal, or its marker is gone: the resume judges the
    sealed generation again, ends the line, and starts none of its later generations."""
    line, g = ("H", 3) if kind == "false resignation" else ("B", 4)
    with Synthetic(tmp_path, wrong={"H": 60} if line == "H" else None, moves={4: 0.41} if line == "B" else None,
                   lost=() if lost.startswith("before") else ("A-5",)) as w:
        def dies(*args: Any) -> Any:
            if lost != "before the reading" or (args[1]["line"], args[1]["generation"]) == (line, g):
                raise vp_tiny.SupervisorLost
            return tally(*args)

        tally = vp_control.Run.tally
        where = {"before the reading": "tally", "before the marker": "end_line"}.get(lost)
        with patch.object(vp_control.Run, where, dies) if where else contextlib.nullcontext(), pytest.raises(vp_tiny.SupervisorLost):
            w.start()
        marker = w.run / f"lines_stopped/{line}.json"
        assert marker.exists() is (where is None)
        if lost == "marker removed":
            marker.unlink()
        assert w.resume() == 0
        launched = [x for i, x in enumerate(w.launched) if x not in w.launched[:i]]
        assert launched == _without(table, line, g)
        assert w.recount()["stopped_lines"] == {line: g}
        # a second start of a line whose stop is on the disk is refused by the recount as well
        marker.unlink()
        with pytest.raises(ValueError, match="stopped-line records"):
            w.recount()


@pytest.mark.usefixtures("table")
def test_a_resume_refuses_a_changed_reading_or_marker(tmp_path):
    for name, edit in (("value_drift/B-4.json", {"moved": 0.1}), ("lines_stopped/B.json", {"generation": 5})):
        with Synthetic(tmp_path / name[:5], moves={4: 0.41}, lost=("A-5",)) as w:
            with pytest.raises(vp_tiny.SupervisorLost):
                w.start()
            path = w.run / name
            path.chmod(0o644)
            path.write_text(json.dumps({**read(path), **edit}))
            assert w.resume() == vm_control.EXIT_STOPPED
            assert re.search("value drift of B-4|stopped-line record", read(w.run / "stopped.json")["reason"])


# ── Disk ───────────────────────────────────────────────────────────────────


def _att() -> dict:
    return {"k": 0, "mono": 0, "wall": 0, "boot": vm_control.boot_id()}


@pytest.mark.parametrize(("floor", "running", "dispatch"), [(None, 8, 10), (40 * GIB, 40, 40)])
def test_the_run_pauses_at_its_own_disk_floor(tmp_path, monkeypatch, floor, running, dispatch):
    """A start record without the field, every earlier run's, keeps the two old floors."""
    box = {"free": 0}
    monkeypatch.setattr(vn_control.shutil, "disk_usage", lambda p: SimpleNamespace(free=box["free"]))
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: 2**40)
    monkeypatch.setattr(vn_control, "boundary", lambda *a: None)
    monkeypatch.setattr(vn_control, "markers", lambda si: [])
    si = {"run": str(tmp_path), **({} if floor is None else {"disk_floor": floor})}
    assert (vm_control.CHILD_FLOOR // GIB, vm_control.RUN_FLOOR // GIB) == (8, 10)
    for free, inside, between in ((running * GIB, "disk", "disk"), (running * GIB + 1, None, "disk"),
                                  (dispatch * GIB + 6, None, "disk"), (dispatch * GIB + 7, None, None)):
        box["free"] = free
        assert vn_control.stop_reason(si, _att()) == inside
        assert vn_control.stop_reason(si, _att(), dispatch_bytes=7) == between


@pytest.mark.usefixtures("table")
def test_the_claim_needs_its_projection_above_the_floor_and_never_less_than_120(tmp_path, monkeypatch):
    opened, box = [], {"free": 0}
    monkeypatch.setattr(vn_control, "open_run", lambda si, argv, kind: opened.append(kind) or 0)
    with Synthetic(tmp_path) as w, patch.object(vp_checks, "unused_draws", lambda *a: {}), \
            patch.object(vp_control.shutil, "disk_usage", lambda p: SimpleNamespace(free=box["free"])):
        assert w.a["disk_floor"] == 40 * GIB
        jobs = vp_control.plan_of(w.a)
        assert vp_control.claim_need(w.a, jobs) == 120 * GIB
        big = {**w.a, "lineage_bytes": dict.fromkeys("ABH", 30 * GIB)}
        need = 90 * GIB + GIB + 13 * 640 * 2**20 + 300 * 2**20 + 40 * GIB
        assert vp_control.claim_need(big, jobs) == need
        for a, least in ((w.a, 120 * GIB), (big, need)):
            box["free"] = least - 1
            with pytest.raises(ValueError, match="GiB free"):
                vp_control.claim(a, [])
            assert opened == []
            box["free"] = least
            assert vp_control.claim(a, []) == 0
            assert opened.pop() is vp_control.Run
        for waived in (False, 1, None):
            with patch.object(v, "SMOKE_WAIVED", waived), pytest.raises(ValueError, match="no waiver is recorded"):
                vp_control.claim(w.a, [])
        assert opened == []


# ── The registration ───────────────────────────────────────────────────────


def test_the_registered_table_is_the_designs():
    table = vp_checks.roster()
    assert {k: (x["source"], x["n"], x["train"], x["collect"]) for k, x in table.items()} == {
        "A": ("F", 48, {}, {}),
        "B": ("F", 48, {"value_search_weight": 1.0, "value_search_source": "survivor_q", "value_draw_source": "net"}, {}),
        "H": ("F", 29, {}, {"sims": 200, "fast_sims": 32, "collect_procs": 4})}
    assert table["H"]["recorded"] == {"search": {"simulations": 200, "fast_simulations": 32}}
    order = vp_checks.schedule(table, dict.fromkeys(table, 447))
    assert len(order) == 125
    rounds, r = [], 0
    for line, _ in order:
        r += line == "A"
        rounds += [r] if line == "H" else []
    assert rounds == [2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24, 25, 27, 29, 30, 32, 34, 35, 37, 39, 40, 42, 44, 45, 47, 48]
    assert [x for x in order if x[0] != "H"] == [(x, g) for g in range(448, 496) for x in "AB"]


@pytest.mark.parametrize("edit", [
    lambda t: t.update(A={**t["A"], "n": 3}), lambda t: t["A"]["train"].update(lr=1e-4), lambda t: t["B"].update(source="M"),
    lambda t: t["B"].update(train={}),  # an arm without a change
    lambda t: t["B"]["train"].update(lr=1e-4), lambda t: t["B"]["train"].update(value_search_weight=0.0),
    lambda t: t["B"]["train"].update(value_search_source="stored"), lambda t: t["B"]["train"].update(value_draw_source="search"),
    lambda t: t["B"].update(collect=dict(t["H"]["collect"])), lambda t: t["H"]["collect"].update(topk=8),
    lambda t: t["H"]["collect"].update(collect_procs=7), lambda t: t["H"].update(recorded={}),
    lambda t: t["H"].update(n=49), lambda t: t.update(I=t.pop("H"))])
def test_a_table_the_proofs_do_not_cover_is_refused(edit):
    table = vp_checks.roster()
    assert vp_checks.admissible(table)
    edit(table)
    assert not vp_checks.admissible(table)
    with pytest.raises(ValueError, match="lines table"):
        vp_checks.schedule(table, dict.fromkeys(table, 447))


@pytest.mark.parametrize("edit", [
    {"gumbel_per_board_rounds": True}, {"sf_labels": True}, {"sf_nodes": 100}, {"resign_threshold": -1.0}, {"resign_threshold": 0.93},
    {"gumbel_leaf_cache_entries": -1}, {"q_spread_floor": 1e-8}, {"gumbel_target_batch": 0}, {"topk": 8}])
def test_run_level_settings_the_proofs_do_not_cover_are_refused(edit):
    vp_checks.admissible_run(v.RUN_COLLECT)
    vp_checks.admissible_run({**v.RUN_COLLECT, "gumbel_leaf_cache_entries": 1024})  # its proof is the counters
    with pytest.raises(ValueError, match=r"per-board rounds need|run-level collect settings"):
        vp_checks.admissible_run({**v.RUN_COLLECT, **edit})


def test_the_run_level_settings_reach_every_lines_settings_and_records(tmp_path):
    """The settings objects of this revision built from a line's settings record them unchanged and give the dataclasses this
    module writes out: for the registered values, and with the cache on."""
    from chess_anti_engine.simple_rl import collect

    base = collect.CollectSettings(games=12, sims=100, fast_sims=16, full_prob=0.25, book_mix=(1.0,), resign_threshold=-0.9)
    arch: dict = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}

    def dataclasses(settings: collect.CollectSettings) -> dict:
        return json.loads(json.dumps(collect.recorded_dataclasses(collect.build_configs(settings, arch, tmp_path / "s"))))

    held = json.loads(json.dumps(base.recorded_settings()))
    for entries in (0, 4096):
        with patch.dict(v.RUN_COLLECT, gumbel_leaf_cache_entries=entries):
            for line, row in vp_checks.roster().items():
                own, _ = vp_checks.line_settings(row, held, {})
                built = collect.CollectSettings(**own)
                assert json.loads(json.dumps(built.recorded_settings())) == own
                assert built.gumbel_leaf_cache_entries == entries
                assert (built.sims, built.sf_labels, built.resign_threshold) == (200 if line == "H" else 100, False, -0.93)
                assert dataclasses(built) == vp_checks.expected_dataclasses(row, dataclasses(base))
    assert "gumbel_leaf_cache_entries" not in vp_checks.line_settings(vp_checks.roster()["A"], held, {})[0]


@pytest.mark.usefixtures("table")
def test_a_start_record_off_the_registration_is_refused(tmp_path):
    with Synthetic(tmp_path) as w:
        assert vp_checks.registered(w.a)
        assert (w.a["skip_resume_files"], w.a["run_collect"]) == (True, v.RUN_COLLECT)
        for edit in ({"disk_floor": 5 * GIB}, {"run_collect": {**v.RUN_COLLECT, "resign_threshold": -0.9}}, {"n": {**w.a["n"], "H": 4}},
                     {"skip_resume_files": False}, {"carry_games": True}, {"bases": {**w.a["bases"], "B": 3}}, {"origin": 1},
                     {"lines": ["B", "A", "H"]}, {"lr": {**w.a["lr"], "B": 1e-4}}, {"table": {**w.a["table"], "B": w.a["table"]["A"]}}):
            assert not vp_checks.registered({**w.a, **edit}), edit
        with patch.object(vn_control, "OVERLAP_VALIDATION", True), pytest.raises(ValueError, match="overlapped validation stays off"):
            vp_control.registered_start({})


# ── The parent ─────────────────────────────────────────────────────────────


def _vo(tmp: Path, **decision: Any) -> tuple[dict, Path]:
    tmp = tmp.resolve()
    run, panel = tmp / "VO-20261220", tmp / "VO-20261220-panel/fixed"
    run.mkdir()
    panel.mkdir(parents=True)
    (run / "start.json").write_text(json.dumps({"revision": "c" * 40, "lines": ["M", "F"], "bases": {"F": 399}, "n": {"F": 48}}))
    (run / "prepared.json").write_text("{}")
    (run / "end.json").write_text(json.dumps({"start": sha(run / "start.json"), "prepared": sha(run / "prepared.json"), "stopped": {}}))
    (panel / "decision.json").write_text(json.dumps({"next_main_line": "F", "unread_arms": [], **decision}))
    return {"run": str(run), "end_sha256": sha(run / "end.json"),
            "decision": {"file": str(panel / "decision.json"), "sha256": sha(panel / "decision.json")}}, run


def _parent(p: dict, tmp: Path) -> dict:
    bound = {"base": 447, "train_jsonl": "t", "train_sha256": "s", "syzygy": "z"}
    with patch.object(vo_checks, "registered", lambda pst: pst["revision"] == "c" * 40), \
            patch.object(vp_checks, "line_boundary", lambda *a: dict(bound)):
        return vp_checks.parent_boundary(p, tmp, vp_checks.roster(), lambda run, bank, decision, end: read(decision))


def test_every_line_forks_the_last_generation_of_f(tmp_path):
    out = _parent(_vo(tmp_path)[0], tmp_path)
    assert (out["kind"], out["origin"], out["main_line"]) == ("VO", 447, "F")
    assert {k: x["base"] for k, x in out["lines"].items()} == {"A": 447, "B": 447, "H": 447}


def test_a_parent_that_does_not_name_f_or_is_not_a_sealed_vo_is_refused(tmp_path):
    for k, (decision, message) in enumerate([({"next_main_line": "M"}, "does not name F"), ({"next_main_line": None}, "does not name F")]):
        with pytest.raises(ValueError, match=message):
            _parent(_vo(tmp_path / f"d{k}" if (tmp_path / f"d{k}").mkdir() is None else tmp_path, **decision)[0], tmp_path)
    p, run = _vo(tmp_path)
    for edit, message in (({"end_sha256": "0" * 64}, "parent end seal"), ({"line": "F"}, "parent fields"),
                          ({"decision": {**p["decision"], "sha256": "0" * 64}}, "decision digest")):
        with pytest.raises(ValueError, match=message):
            _parent({**p, **edit}, tmp_path)
    with patch.object(vo_checks, "registered", lambda pst: False), pytest.raises(ValueError, match="not VO as registered"):
        vp_checks.parent_boundary(p, tmp_path, vp_checks.roster(), lambda *a: {})
    with patch.object(vp_checks, "admissible_run", side_effect=ValueError("run level")), pytest.raises(ValueError, match="run level"):
        _parent(p, tmp_path)
    (run / "stopped.json").write_text("{}")
    with pytest.raises(ValueError, match="stopped parent"):
        _parent(p, tmp_path)
    other = run.rename(run.with_name("VN-20261220"))
    with pytest.raises(ValueError, match="must be a sealed VO-kind run"):
        _parent({**p, "run": str(other)}, tmp_path)


def test_the_decision_is_recounted_from_the_deciding_panels_own_directory(tmp_path, monkeypatch):
    from scripts import vo_panel

    seen = []
    stored = {"next_main_line": "F", "pilot": {"100": {"chosen": "e2500"}, "256": {"chosen": "n1024"}}}
    monkeypatch.setattr(vo_panel, "decide", lambda run, bank, out, rungs, end: seen.append((run, bank, out, rungs, end)) or {**stored})
    for name in ("fixed", "stock"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "decision.json").write_text(json.dumps(stored))
    run, bank = Path("/r"), Path("/b")
    assert vp_checks.recount_decision(run, bank, tmp_path / "fixed/decision.json", "e") == stored
    assert seen == [(run, bank, tmp_path / "fixed", {"100": "e2500", "256": "n1024"}, "e")]
    with pytest.raises(ValueError, match="must be the fixed panel's own"):
        vp_checks.recount_decision(run, bank, tmp_path / "stock/decision.json", "e")
    (tmp_path / "fixed/decision.json").write_text(json.dumps({**stored, "next_main_line": "M"}))
    with pytest.raises(ValueError, match="does not recount"):
        vp_checks.recount_decision(run, bank, tmp_path / "fixed/decision.json", "e")


def test_the_boundary_is_audited_by_vos_own_check(tmp_path, monkeypatch):
    gen = tmp_path / "F/loop/gen_0447"
    for stage in ("collect", "train"):
        (gen / stage).mkdir(parents=True)
        (gen / stage / "manifest.json").write_text("{}")
    c = {"inputs": {"train_openings": {"path": "t", "sha256": "s"}}, "config": {"settings": {"syzygy": "z"}}}
    t = {"outputs": {k: {"sha256": k} for k in ("model", "model_avg", "weight_average_state")}}
    seen: list = []
    monkeypatch.setattr(vo_checks, "sealed_generations", lambda run, pst, end, *a: seen.append(a) or (c, t))
    monkeypatch.setattr(vo_checks, "check_generation", lambda run, line, g: seen.append((line, g)))
    pst = {"lines": ["M", "F"], "bases": {"F": 399}, "n": {"F": 48}, "w_wdl": {"F": 0.25}, "parent": {"lines": {"F": {"vk_source": "M"}}}}
    end = {"stopped": {}, "generations": {"F": [{"seal": "x"}]}}
    out = vp_checks.line_boundary(tmp_path, pst, end)
    assert seen == [("F", 399, 48), ("F", 447)]
    assert (out["base"], out["average"], out["seal"], out["history_ns"]) == (447, "model_avg", "x", [])
    with pytest.raises(ValueError, match="parent line F"):
        vp_checks.line_boundary(tmp_path, pst, {**end, "stopped": {"F": 440}})
    monkeypatch.setattr(vo_checks, "check_generation", lambda *a: (_ for _ in ()).throw(ValueError("changed")))
    with pytest.raises(ValueError, match="not live at the boundary"):
        vp_checks.line_boundary(tmp_path, pst, end)


# ── The commands and the child ─────────────────────────────────────────────


def test_the_supervisor_is_vos_with_its_own_names():
    run = vp_control.Run
    assert issubclass(run, vo_control.Run)
    assert (run.TOOL, run.TAG, run.PHASE.name, run.CONTROL.name) == ("rl_vp_phase", "VP", "rl_vp_phase.py", "vp_control.py")
    assert run.CHECKS is vp_checks
    assert {k for k in vars(run) if not k.startswith("__")} == {
        "CONTROL", "PHASE", "TOOL", "TAG", "CHECKS", "GATE_PASSES", "planned", "begun", "classify", "accept", "finish", "ends_line", "evidence",
        "reject", "post", "round_of", "report", "unfinished", "tally", "values", "read_drift", "memory_pauses", "argv"}
    # every earlier supervisor keeps a rejection terminal
    for other in (vn_control.Run, vo_control.Run):
        assert not other.ends_line(SimpleNamespace(), {"kind": "generation", "line": "F"})  # pyright: ignore[reportArgumentType]
    argv = vp_control.canonical("resume", "/p.json", "ab", "cd")
    assert argv == ["-IB", str(vp_control.CONTROL), "resume", "--permit", "/p.json", "--sha256", "ab", "--start-sha256", "cd"]
    names = [getattr(vp_control, x) for x in ("authorization", "canonical", "claim", "recount", "Run")]  # what the command takes
    assert all(x.__module__ == vp_control.__name__ for x in names)


def test_the_child_runs_this_runs_checks_audit_and_gate(monkeypatch, capsys):
    import runpy

    seen: list = []
    monkeypatch.setattr(rl_vn_phase, "main", lambda *a, **kw: seen.append((a, kw)) or 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(rl_vp_phase.__file__, run_name="__main__")
    assert exc.value.code == 0
    ((checks, phase, gate, _), kw), = seen
    assert (checks, phase, gate.__name__, kw) == (vp_checks, vp_checks.VpPhase, "gate", {"exit_after_receipt": True})

    asked: list = []
    monkeypatch.setattr(rl_vp_phase, "require_gpu_idle", lambda tool, **kw: asked.append((tool, kw))
                        or SimpleNamespace(status="OK", readings={"foreign": []}))
    for name in (rl_vp_phase.ENV_ALLOW, rl_vp_phase.ENV_PASSED, rl_vp_phase.ENV_TEST):
        monkeypatch.delenv(name, raising=False)
    with patch.dict("sys.modules"):
        sys.modules.pop("torch", None)
        rl_vp_phase.gate()
        assert (asked, capsys.readouterr().out) == ([("rl_vp_phase", {"device": "cuda", "shared_need_mib": 26_025})], 'VP_GPU {"foreign": [], "status": "OK"}\nVP_ADMITTED\n')
        monkeypatch.setenv(rl_vp_phase.ENV_ALLOW, "1")
        with pytest.raises(ValueError, match="fresh GPU check required"):
            rl_vp_phase.gate()
        monkeypatch.delenv(rl_vp_phase.ENV_ALLOW)
        monkeypatch.setattr(rl_vp_phase, "require_gpu_idle", lambda *a, **kw: (_ for _ in ()).throw(SystemExit(8)))
        with pytest.raises(SystemExit):
            rl_vp_phase.gate()
    assert capsys.readouterr().out == "VP_GATE_REFUSED\n"
    assert vn_control.admitted(vp_tiny.LOG, vp_control.TOOL, vp_control.TAG)
    assert not vn_control.admitted(vp_tiny.LOG, vo_control.TOOL, vo_control.TAG)


def test_the_child_starts_without_torch():
    """The gate must pass before torch is imported, so nothing the child imports at its top may bring it."""
    code = "import sys; from scripts import rl_vp_phase, vp_control, vp_panel; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=vp_control.ROOT, check=False).returncode == 0


def test_before_permit_runs_vps_own_claim_checks(monkeypatch, capsys):
    seen: list = []
    monkeypatch.setattr(vo_operator, "before_permit", lambda a, checks, control, more: seen.append((a.parent, checks, control, more)) or {
        "passed": False, "claim_gib": 138.1, "free_gib": 100.0})
    argv = ["vp_operator.py", "before-permit"]
    for name in ("run", "bank", "gpu-python", "vsc", "parent", "end-sha256", "decision", "decision-sha256"):
        argv += [f"--{name}", f"/{name}"]
    monkeypatch.setattr("sys.argv", argv)
    assert vp_operator.main() == 1
    assert seen == [(Path("/parent"), vp_checks, vp_control, {})]
    assert "the claim needs 138.1 GiB free" in capsys.readouterr().err


def test_the_module_texts_name_no_local_path():
    root = Path(vp_control.__file__).resolve().parents[1]
    for name in ("vp_values", "vp_proofs", "vp_checks", "vp_control", "vp_operator", "vp_panel", "vp_openings", "rl_vp_phase", "vp_continue"):
        assert not re.search(r"/home/|/mnt/", (root / f"scripts/{name}.py").read_text()), name
