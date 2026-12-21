"""CPU checks of the supervisor's side of carried games (simple_rl --carry-games, scripts/carry_checks.py): the
run-level switch and its claim checks, the generation audit of two carried generations after a closed fork and its
refusals, the plies a generation is charged, the stop rule, the calls-per-ply bands, the lineage copy of a boundary's
saved games, the claim's disk and the panel's record. The collects here are synthetic, as in tests/test_vo.py; the
last test reads three real carried collects with the same checks. No GPU child and no supervisor process is started.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts import (carry_checks, tied_control, vm_checks, vn_control, vo_checks, vo_control, vo_operator, vo_panel,
                     vo_search)
from scripts.tied_phase_checks import _seed, shards
from scripts.tied_prepare import read, sha, write
from tests import test_vm as vmt
from tests import test_vn as vnt
from tests import test_vo as vot

host = vot.host  # VO's synthetic host and small table (autouse fixtures of tests/test_vo.py)
l_off = vot.l_off
BANDS = ((0.7, 1.25), (0.7, 1.4), 1.3)


@pytest.fixture
def carry(monkeypatch):
    """A run with carried games. The synthetic settings record no tablebase route or game rules beyond these two,
    so the collect's rule check compares those (it has its own tests in tests/test_simple_rl_carry.py)."""
    from chess_anti_engine.simple_rl import collect

    monkeypatch.setattr(vo_checks, "CARRY_GAMES", True)
    monkeypatch.setattr(vo_search, "CARRY_BANDS", BANDS)
    monkeypatch.setattr(collect, "CARRY_RULES", ("collect_procs", "syzygy"))


@pytest.fixture
def proof(monkeypatch):
    """The synthetic collects have no readable rows or evaluator counters (tests/test_vo.py's search_proof)."""
    monkeypatch.setattr(vo_search, "scale_shown", lambda line, d, floor: {"floor": floor})
    monkeypatch.setattr(vo_search, "batch_shown", lambda line, stats, fork, batch, floor: {"batch": batch})


def _games_of(w: int, listed: list[dict], mine: int, per: int, g: int, first: int) -> list[dict]:
    """Process ``w``'s finished games: the first ``per`` of its list (carried ones first), as the collect records
    them; generation game ``first + k`` resigns under VN's synthetic pattern (900 resigned, 100 played out)."""
    out = []
    for i, o in enumerate(listed[:per]):
        j = first + i
        game: dict[str, Any] = {
            "game_id": g * 10**6 + w * 10**4 + i, "dole_index": i, "opening_id": o["id"], "book": o["book"], "rows": 1,
            "start_ply": 0, "total_plies": 4, "resign": None, "resolution": "mate", "result": "1-0",
            "began": {"generation": g - 1 if i < mine else g, "proc": w, "dole_index": i},
            "nets": [[0, g - 1], [2, g]] if i < mine else [[0, g]]}
        if j < 1000:
            game.update(resign={"side": "white", "played_out": j < 100, "wrong": False, "value": -0.95},
                        resolution="mate" if j < 100 else "resign", result="0-1")
        out.append(game)
    return out


def _carry_collect(phase, edit=lambda parts: None) -> None:
    """Write ``phase``'s collect as one with carried games seals it: the collect's own draw; per process its list (the
    games it carried in, then its slice of the draw), the first 640 finished and the rest left in ``carried/NN.npz``.
    ``edit`` receives the parts before they are written and sealed."""
    from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings, realised_eval_max_batch

    d, g, procs = phase.d / "collect", phase.g, phase.PROCS
    per, settings = 3840 // procs, CollectSettings(**phase.collect)
    openings, before, after, _ = draw_openings(d, g, Path(phase.start["train_jsonl"]), settings)
    taken = carry_checks.taken(phase.prev)
    games, left = [], []
    for w in range(procs):
        mine = [{"id": x, "book": 1} for x in (taken[w]["openings"] if taken else [])]
        listed = [*mine, *openings[w::procs]]
        games.append(_games_of(w, listed, len(mine), per, g, w * per))
        left.append([o["id"] for o in listed[per:]])
    plies_in = read(phase.prev / "collect/stats.json")["carried"]["plies_left"] if taken else 0
    carried_rows = sum(1 for block in games for x in block if x["began"]["generation"] < g)
    parts: dict[str, Any] = {
        "games": games, "left": left,
        "carried": {"games_in": sum(len(x["openings"]) for x in taken), "games_dealt": len(openings),
                    "games_left": sum(map(len, left)), "plies_in": plies_in, "plies_left": 2 * sum(map(len, left)),
                    "first_after_empty_start": not taken,
                    "rows_by_net": {k: v for k, v in ((str(g - 1), carried_rows), (str(g), 3840 - carried_rows)) if v}},
        "inputs": ({"carried_games": {"path": str(phase.prev / "collect/carried"),
                                      "sha256": read(phase.prev / "collect/manifest.json")["outputs"]["carried_games"]["sha256"]}}
                   if taken else {})}
    edit(parts)
    d.mkdir(parents=True)
    blocks = [b"".join((json.dumps(x) + "\n").encode() for x in block) for block in parts["games"]]
    (d / "games.jsonl").write_bytes(b"".join(blocks))
    (d / "starts.txt").write_text("".join(x["line"] + "\n" for x in openings))
    vmt._file(d / "shards/shard_000000.zarr/data", f"rows{g}")
    for w, ids in enumerate(parts["left"]):
        vmt._file(d / f"carried/{w:02d}.npz", json.dumps([g, w, ids]))
    seeds = [_seed("collect", g, "proc", i, "of", procs) for i in range(procs)]
    common = {"cuda_graphs": True, "evaluator_mode": "cuda_graphs", "buffer_full_flushes": 0,
              # the capacity the collector sizes for these settings (VO's audit derives it the same way)
              "eval_chunk_rows_realised": 512, "eval_max_batch_realised": realised_eval_max_batch(settings)}
    stats = {**common, "games": 3840, "rows": 3840, "policy_rows": 3840, "rows_by_search_budget": {"100": 3840},
             "mean_plies_after_book": 4.0, "wall_seconds": 250.0, "collect_procs": procs, "timing_independent": True,
             "procs_resumed": [], "procs_game_resumed": {}, "carried": parts["carried"],
             "resign": {"consecutive": 1, "false_max": 0.05, "min_ply": 0, "games": 3840, "triggered": 1000,
                        "played_out": 100, "played_out_wrong": 0, "resigned": 900, "threshold": -0.9, "playthrough": 0.1,
                        "counts_plies": "full_search_only"},
             "procs": [{**common, "proc": i, "games": per, "seed": seeds[i], "device": "cuda", "model_device": "cuda:0",
                        "games_sha256": sha_bytes(blocks[i]), "games_this_attempt": per, "resumes": [],
                        "search_heads_only_realised": True} for i in range(procs)]}
    write(d / "stats.json", stats)
    write(d / "manifest.json", {
        "generation": g, "stage": "collect", "schema": "SIMPLE_RL_STAGE_V1", "git": {"sha": vot.OWN_REV, "dirty": False},
        "config": {"arch": phase.arch, "settings": phase.collect, "dataclasses": phase.dataclasses},
        "stats": stats, "collect_procs": procs, "opening_cursor_before": before, "opening_cursor": after,
        "game_resumes": {},
        "inputs": {"checkpoint": {"path": str(phase.prev / "train/model_avg.pt"), "sha256": phase.parents["model_avg"]},
                   "train_openings": {"path": phase.start["train_jsonl"], "sha256": phase.start["train_sha256"]},
                   **parts["inputs"]},
        "outputs": {"games": {"path": str(d / "games.jsonl"), "sha256": sha(d / "games.jsonl")},
                    "starts": {"path": str(d / "starts.txt"), "sha256": sha(d / "starts.txt")},
                    "shards": {"path": str(d / "shards"), "sha256": shards(d / "shards")},
                    "carried_games": {"path": str(d / "carried"), "sha256": carry_checks.digest(d / "carried")}},
        "seeds": {"collect_procs": seeds, "openings": _seed("openings", g)},
        "carried_games": [{"openings": ids, "sha256": sha(d / f"carried/{w:02d}.npz")}
                          for w, ids in enumerate(parts["left"])]})
    tr = phase.d / "train"  # what the next generation's phase reads of this one
    outs = {k: {"path": str(tr / f), "sha256": vmt._file(tr / f, f"{k}{g}{phase.line}")}
            for k, f in (("model", "model.pt"), ("model_avg", "model_avg.pt"), ("weight_average_state", "weight_average_state.pt"))}
    write(tr / "manifest.json", {"generation": g, "stage": "train", "git": {"sha": vot.OWN_REV, "dirty": False},
                                 "outputs": outs, "config": {"arch": vmt.ARCH, "settings": phase.train}})


def sha_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _carry_run(tmp: Path) -> Path:
    run = vot._vo_run(tmp, vot._vn_parent(tmp))
    vo_checks.prepare(run)
    return run


# ── The switch and the claim ───────────────────────────────────────────────


@pytest.mark.usefixtures("carry")
def test_a_carry_run_records_the_switch_and_puts_it_in_every_lines_settings(tmp_path, monkeypatch):
    run = _carry_run(tmp_path)
    si = read(run / "start.json")
    assert si["carry_games"] is True
    assert vo_checks.registered(si)
    for line in si["lines"]:
        assert vo_checks.VoPhase(run, line, vot.FORKS[line] + 1).collect["carry_games"] is True
    assert not vo_checks.registered({k: v for k, v in si.items() if k != "carry_games"})  # a record without it
    monkeypatch.setattr(vo_checks, "CARRY_GAMES", False)  # another revision's switch
    assert not vo_checks.registered(si)
    row = vo_checks.row("M", 6)
    assert vo_checks.line_settings(row, {"a": 1, "carry_games": True}, {})[0] == {"a": 1}  # off drops a boundary's
    assert not vo_checks.admissible({"M": row, "F": vo_checks.row("M", 6, collect={"carry_games": True},
                                                                   recorded={"search": {}})})  # run level only


def test_off_leaves_the_start_record_and_settings_as_vo_registered(tmp_path):
    run = _carry_run(tmp_path)
    si = read(run / "start.json")
    assert "carry_games" not in si
    assert vo_checks.registered(si)
    assert "carry_games" not in vo_checks.VoPhase(run, "M", vot.FORKS["M"] + 1).collect


def test_the_claim_refuses_carried_games_it_cannot_audit(tmp_path, monkeypatch):
    p = vot._vn_parent(tmp_path)
    monkeypatch.setattr(vo_checks, "CARRY_GAMES", True)
    with pytest.raises(ValueError, match="CARRY_BANDS"):
        vot._authorized(tmp_path, p)
    parent, table = vot._boundary(p), vo_checks.roster()
    at = Path(parent["lines"]["M"]["loop"]) / f"gen_{parent['lines']['M']['base']:04d}/collect/manifest.json"
    vnt._rewrite(at, lambda c: c.update(carried_games=[{"openings": ["x"], "sha256": "0" * 64}]))
    vo_checks.boundary_carry(parent, table)  # M keeps the parent's search
    with pytest.raises(ValueError, match="changes the search"):
        vo_checks.boundary_carry(parent, {**table, "M": vo_checks.row("M", 6, **vo_checks.search_change(2.0, 0))})
    monkeypatch.setattr(vo_checks, "CARRY_GAMES", False)
    with pytest.raises(ValueError, match="would drop"):
        vo_checks.boundary_carry(parent, table)


def test_the_claim_charges_each_generation_its_saved_games():
    jobs = [{"kind": "identity"}] + [{"kind": "generation"}] * 10
    si = {"lineage_bytes": {"M": 5 * 2**30}}
    plain = vn_control.claim_bytes(jobs, si["lineage_bytes"])
    assert vo_control.claim_need(si, jobs) == plain
    assert vo_control.claim_need({**si, "carry_games": True}, jobs) == plain + 10 * vo_control.CARRY_JOB_BYTES


# ── The generation audit ───────────────────────────────────────────────────


@pytest.mark.usefixtures("carry", "proof")
def test_two_carried_generations_pass_the_audit_and_are_charged_the_plies_they_played(tmp_path):
    run = _carry_run(tmp_path)
    b = vot.FORKS["M"]
    first = vo_checks.VoPhase(run, "M", b + 1)
    _carry_collect(first)
    out = first.collect_check()
    boards = 6 * 32  # the synthetic settings' processes and the default boards a process
    assert (out["first_after_empty_start"], out["plies_played"]) == (True, 4 * 3840 + 2 * boards)
    assert out["sims"] == round((3840 * 100 + 3 * 3840 * 16) * out["plies_played"] / (4 * 3840))
    assert len((first.d / "collect/starts.txt").read_text().splitlines()) == 3840 + boards
    second = vo_checks.VoPhase(run, "M", b + 2)
    _carry_collect(second)
    out = second.collect_check()
    assert (out["first_after_empty_start"], out["plies_played"]) == (False, 4 * 3840)  # as many plies in as left
    assert len((second.d / "collect/starts.txt").read_text().splitlines()) == 3840
    assert carry_checks.plies_played(read(second.d / "collect/stats.json")) == 4 * 3840


def _swap_carried(parts):
    block = parts["games"][1]
    block[0]["opening_id"], block[1]["opening_id"] = block[1]["opening_id"], block[0]["opening_id"]


@pytest.mark.usefixtures("carry", "proof")
@pytest.mark.parametrize(("edit", "message"), [
    (_swap_carried, "unexpected opening_id"),
    (lambda p: p["left"][2].append(p["games"][2][0]["opening_id"]), "a board without its game left"),
    (lambda p: (p["left"][2].pop(), p["left"][2].append(p["games"][2][0]["opening_id"])), "games finished and left"),
    (lambda p: p["inputs"].clear(), "carried games input"),
    (lambda p: p["carried"].update(plies_in=p["carried"]["plies_in"] + 1), "unexpected plies_in"),
    (lambda p: p["carried"].update(games_dealt=3841), "unexpected games_dealt"),
    (lambda p: p["carried"]["rows_by_net"].update({"99": 1}), "rows by net"),
    (lambda p: p["games"][0][0]["began"].update(generation=99), "carried game's nets"),
    (lambda p: p["games"][0][-1].update(nets=[[0, 4]]), "unexpected nets"),
])
def test_the_audit_refuses_a_carried_generation_that_is_not_what_was_sealed(tmp_path, edit, message):
    run = _carry_run(tmp_path)
    b = vot.FORKS["M"]
    _carry_collect(vo_checks.VoPhase(run, "M", b + 1))
    second = vo_checks.VoPhase(run, "M", b + 2)
    _carry_collect(second, edit)
    with pytest.raises(ValueError, match=message):
        second.collect_check()


@pytest.mark.usefixtures("carry", "proof")
def test_the_audit_refuses_saved_games_changed_after_their_seal(tmp_path):
    run = _carry_run(tmp_path)
    b = vot.FORKS["M"]
    first = vo_checks.VoPhase(run, "M", b + 1)
    _carry_collect(first)
    second = vo_checks.VoPhase(run, "M", b + 2)
    _carry_collect(second)
    second.collect_check()
    (first.d / "collect/carried/03.npz").write_text("edited")
    with pytest.raises(ValueError, match="unexpected carried_games"):
        first.collect_check()
    with pytest.raises(ValueError, match="carried games of the previous generation"):
        second.collect_check()


# ── Stop rule, bands, lineage, panel ───────────────────────────────────────


def test_the_false_resignation_stop_leaves_out_the_first_generation_after_an_empty_start():
    bad = {"played_out": 20, "wrong": 10, "first_after_empty_start": True}  # half wrong: the stop, with any other
    good = {"played_out": 100, "wrong": 0, "first_after_empty_start": False}
    with pytest.raises(ValueError, match="false resignation stop"):
        tied_control.safety([bad, good])
    assert vn_control.resignation_rows([bad, good]) == [good]
    assert tied_control.safety(vn_control.resignation_rows([bad, good])) == tied_control.safety([good])
    assert vn_control.resignation_rows([bad]) == []  # its row reads None, nothing is stopped
    closed = [{"played_out": 20, "wrong": 5}]
    assert vn_control.resignation_rows(closed) == closed  # a closed collect's rows are all counted


def test_the_walk_goes_on_past_wrong_resignations_of_the_first_generation_after_an_empty_start(tmp_path):
    """The supervisor's own walk (tests/test_vo.py's): M's first generation alone would end the run on the stop."""
    first = ("M", vot.FORKS["M"] + 1)

    def row(_run, line, g):
        return {**vnt._row(line, g, wrong=60 if (line, g) == first else 0), "first_after_empty_start": (line, g) == first}

    with vot._Walk(tmp_path) as w, patch.object(vo_checks, "check_generation", row):
        assert w.execute() == 0
        assert w.launched == vot.WALK


def _stats(calls: int, carried: dict | None = None) -> dict:
    graphs = {"replays": calls, "eager_over_max_rows": 0, "eager_over_max_graphs": 0, "eager_relations": 0,
              "forward_chunks": 0, "chunked_forwards": 0}
    return {"games": 3840, "mean_plies_after_book": 100.0, "cuda_graph_stats": graphs,
            **({"carried": carried} if carried else {})}


def test_calls_a_ply_are_over_the_plies_played_and_a_carried_generation_needs_its_own_bands(monkeypatch):
    carried = {"plies_in": 40_000, "plies_left": 40_000 + 96_000}  # 384,000 finished, 480,000 played
    assert vo_search.calls_a_ply(_stats(48_000, carried)) == pytest.approx(0.1)
    closed = _stats(38_400)
    with pytest.raises(ValueError, match="CARRY_BANDS"):
        vo_search.batch_shown("M", _stats(48_000 * 3 // 4, carried), closed, 0, 1e-8)
    monkeypatch.setattr(vo_search, "CARRY_BANDS", BANDS)
    out = vo_search.batch_shown("M", _stats(48_000 * 3 // 4, carried), closed, 0, 1e-8)  # 0.75: below the closed band
    assert out["ratio"] == pytest.approx(0.75)
    assert out["bands"] == "carried games against a closed fork"
    with pytest.raises(ValueError, match="do not show a target batch"):
        vo_search.batch_shown("M", _stats(28_000), closed, 0, 1e-8)
    assert "bands" not in vo_search.batch_shown("M", _stats(48_000, carried), _stats(48_000, carried), 0, 1e-8)
    assert vo_operator._chunks_a_ply({**_stats(0, carried), "cuda_graph_stats": {"forward_chunks": 48_000}}) == 0.1


def test_a_boundarys_saved_games_are_part_of_the_lineage_copy(tmp_path):
    p = vmt._parent(tmp_path)
    src, b = p.run / "M" / "loop", p.end
    for g in (b - 1, b):
        kept = src / f"gen_{g:04d}/collect/carried"
        for w in range(2):
            vmt._file(kept / f"{w:02d}.npz", f"games {g} {w}")
        vnt._rewrite(src / f"gen_{g:04d}/collect/manifest.json", lambda c, k=kept: c["outputs"].update(
            carried_games={"path": str(k), "sha256": carry_checks.digest(k)}))
    items = vm_checks.inventory(src, b)
    assert {k for k in items if "/carried/" in k} == {f"gen_{b:04d}/collect/carried/{w:02d}.npz" for w in range(2)}
    (src / f"gen_{b:04d}/collect/carried/01.npz").write_text("edited")
    with pytest.raises(ValueError, match="seal differs"):
        vm_checks.inventory(src, b)


def test_the_panel_records_that_every_line_carried_games():
    start = {"elapsed": {}, "host_losses": [], "origin": 1}
    assert "carry_games" not in vo_panel.decision({}, {}, {}, start, "stock")["rule"]
    assert vo_panel.decision({}, {}, {}, {**start, "carry_games": True}, "stock")["rule"]["carry_games"] == vo_panel.CARRY_RULE


# ── Real settings objects and real collects (torch) ────────────────────────


def test_the_claim_and_the_child_build_real_settings_objects_with_carried_games(tmp_path, monkeypatch):
    """This revision's classes: the claim's round trip and the child's settings builder take a line with carried
    games, which changes no recorded dataclass; a boundary whose collect reused its trees is refused at the claim."""
    from types import SimpleNamespace

    from chess_anti_engine.simple_rl import collect, learn
    from scripts import rl_vn_phase

    monkeypatch.setattr(vo_checks, "CARRY_GAMES", True)
    arch = {"input_history_encoding": "none", "input_extra_features": "v2_threats"}
    ts = {**learn.recorded_settings(learn.TrainSettings(lr=vot.LR)), "trunk_grad_probe": True}

    def boundaries(tree_reuse: bool) -> dict:
        root, lines = tmp_path / f"reuse_{tree_reuse}", {}
        for line, v in vo_checks.roster().items():
            gen = root / v["source"] / f"gen_{vot.FORKS[line]:04d}"
            shape: dict[str, Any] = vnt.DEEP if v["source"] == "H" else vnt.SHALLOW
            cs = collect.CollectSettings(games=3840, full_prob=0.25, tree_reuse=tree_reuse, **shape)
            configs = collect.build_configs(cs, arch, gen / "collect/starts.txt")
            vot.put(gen / "collect/manifest.json", {"config": {
                "settings": cs.recorded_settings(), "dataclasses": json.loads(json.dumps(collect.recorded_dataclasses(configs)))}})
            vot.put(gen / "train/manifest.json", {"config": {"arch": arch, "settings": ts}})
            lines[line] = {"loop": str(root / v["source"]), "base": vot.FORKS[line], "source": v["source"], "vk_source": "M"}
        return {"lines": lines}

    vo_checks.settings_round_trip(boundaries(False), vo_checks.roster())
    with pytest.raises(ValueError, match="tree_reuse"):
        vo_checks.settings_round_trip(boundaries(True), vo_checks.roster())
    phase = vnt._collect_phase(tmp_path, "M")
    assert isinstance(phase, SimpleNamespace)
    own: dict[str, Any] = {**phase.collect, "tree_reuse": False}
    cs = collect.CollectSettings(**own)
    phase.dataclasses = json.loads(json.dumps(collect.recorded_dataclasses(
        collect.build_configs(cs, phase.arch, phase.d / "collect/starts.txt"))))
    phase.collect = vo_checks.line_settings(vo_checks.row("M", 6), cs.recorded_settings(), {})[0]
    c, _ = rl_vn_phase.settings(phase)  # pyright: ignore[reportArgumentType]
    assert c.carry_games is True


# ── Real collects ──────────────────────────────────────────────────────────


def test_three_real_carried_collects_pass_the_checks_the_audit_makes(tmp_path, monkeypatch):
    """The checks the generation audit makes of carried games, on collects that #2064's collect really played (its own
    tests' tiny settings: 6 games, 2 processes of 3 boards)."""
    from chess_anti_engine.simple_rl.collect import draw_openings
    from tests import test_simple_rl_carry as real

    monkeypatch.setattr(real.collect_mod, "_open_stockfish", real.quiet_stockfish)
    s, root = real.SETTINGS, tmp_path / "run"
    procs, boards, per = s.collect_procs, s.collect_procs * s.concurrency, s.games // s.collect_procs
    for g in (1, 2, 3):
        d, prev = real._collect(root, g), root / f"gen_{g - 1:04d}"
        c, st = read(d / "manifest.json"), read(d / "stats.json")
        carried_in = carry_checks.taken(prev) if g > 1 else []
        openings = draw_openings(d, g, tmp_path / "train.jsonl", s)[0]
        assert len(openings) == carry_checks.dealt(s.games, boards, carried_in)
        left = carry_checks.sealed(c, d, prev, carried_in, procs, boards)
        lines = (d / "games.jsonl").read_bytes().splitlines(keepends=True)
        for w in range(procs):
            carry_checks.check_block(openings, lines[per * w:per * (w + 1)], w, procs, carried_in, left, g)
        prev_stats = read(prev / "collect/stats.json") if g > 1 else {}
        assert carry_checks.check_stats(st, prev_stats, carried_in, left, len(openings), g)["first_after_empty_start"] is (g == 1)
        assert carry_checks.plies_played(st) == pytest.approx(
            sum(x["total_plies"] - x["start_ply"] for x in map(json.loads, lines))
            - st["carried"]["plies_in"] + st["carried"]["plies_left"])
