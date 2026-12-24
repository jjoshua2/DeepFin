"""The distance cell of the SL base (scripts/unit_link.py): its plan, the runner's arguments, the checks of a cell's files, and the
reading of made-up scores. No game is played."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import pytest

from scripts import tied_matches as tm
from scripts import unit_link as u
import itertools

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-24-unit-link.md"
IDS = [100 * c + i for c in u.CHUNKS for i in range(100)]


def _scores(p: float, ids: list[int] | None = None) -> dict[int, float]:
    """Won and lost openings in the share that gives exactly ``p`` a hundred."""
    return {i: float(i % 100 < round(100 * p)) for i in ids or IDS}


def _share(e: float) -> float:
    return 1 / (1 + 10 ** (-e / 400))


VP = {i: float(i % 100 < 62) for i in range(1600)}


def _sides(sl: float, new: float = 0.37, old: float = 0.32, **more: dict[int, float]) -> dict:
    got = {("SL", u.COMMON): _scores(sl), ("new", u.COMMON): _scores(new), ("old", u.COMMON): _scores(old)}
    return got | {("SL" if k == "upper" else "usual", u.UPPER if k in ("upper", "usual_upper") else u.COMMON): x for k, x in more.items()}


# ── The plan ───────────────────────────────────────────────────────────────


def test_twelve_main_cells_share_their_openings_and_a_stop_leaves_equal_sides():
    rows = u.main_rows()
    assert len({r["label"] for r in rows}) == len(rows) == 12
    assert {r["rung"] for r in rows} == {"n2048"}
    for k in range(0, 12, 3):
        assert {r["side"] for r in rows[k:k + 3]} == {"new", "SL", "old"}
        assert len({r["chunk"] for r in rows[k:k + 3]}) == 1
    # each old net meets the openings on which its own banked cell was played
    assert all(r["chunk"] in u.VP_BLOCKS[r["net"]] for r in rows if r["side"] == "old")
    assert {r["net"] for r in rows} == set(u.NETS)


def test_the_later_cells_follow_the_sl_bases_score():
    near, far = u.later_rows(False), u.later_rows(True)
    assert [(r["side"], r["rung"], r["chunk"]) for r in near] == [("SL", "n4096", 0), ("SL", "n4096", 2), ("usual", "n2048", 0), ("usual", "n2048", 2)]
    assert [(r["side"], r["rung"], r["chunk"]) for r in far] == [*(("SL", "n4096", c) for c in (0, 2, 4, 6)), ("usual", "n4096", 0), ("usual", "n4096", 2)]
    assert len(u.every_row()) == 12 + 2 + 2 + 2 + 2


# ── A cell's files ─────────────────────────────────────────────────────────


@pytest.fixture
def world(tmp_path, monkeypatch):
    """(inputs, bank, out) with made-up nets, book, opponent and reference; the registered digests are replaced by theirs."""
    inputs, bank, out = (tmp_path / x for x in ("inputs", "bank", "out"))
    (out / "cells").mkdir(parents=True)
    nets = {}
    for net in u.NETS:
        p = inputs / "nets" / f"{net}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(net)
        nets[net] = p
    monkeypatch.setattr(u, "NETS", {k: tm._sha(p) for k, p in nets.items()})
    search = {"source": f"yaml + CLI({tm.GUMBEL})", "vloss_weight": 1, "target_batch": 0, "tree_reuse": "cold",
              "gumbel": {"c_scale": 1.0, "c_visit": 50.0, "q_spread_floor": 1e-08}}
    for name, text in ((tm.SF, "fake"), (tm.REF, json.dumps({"search_candidate": search}) + "\n"),
                       (u.BOOK[0], "".join(json.dumps({"id": str(i), "line": "position w | a2a3 a7a6"}) + "\n" for i in range(1600)))):
        (bank / name).parent.mkdir(parents=True, exist_ok=True)
        (bank / name).write_text(text)
    monkeypatch.setattr(u, "BOOK", (u.BOOK[0], tm._sha(bank / u.BOOK[0])))
    monkeypatch.setattr(tm, "SF_SHA", tm._sha(bank / tm.SF))
    monkeypatch.setattr(tm, "REF_SHA", tm._sha(bank / tm.REF))
    (inputs / "start.json").write_text(json.dumps(
        {"revision": "a" * 40, "torch": "build", "syzygy": "/tb/a:/tb/b", "nets": {k: str(p) for k, p in nets.items()}}))
    return inputs, bank, out


def _play(world, cell: dict, wins: int = 50) -> None:
    """Writes the files of a cell as the runner does, from the arguments that it would be given."""
    inputs, bank, out = world
    a = u.argv(inputs, bank, out, cell)
    val = {k: v for k, v in itertools.pairwise(a) if k.startswith("--")}
    options = [v.split("=", 1) for k, v in itertools.pairwise(a) if k == "--engine-option"]
    nodes, lo, label = int(val["--lc0-nodes"]), int(val["--pair-offset"]), val["--label"]
    ref = json.loads((bank / tm.REF).read_text())["search_candidate"]
    knobs = dict(x.split("=") for x in val["--gumbel"].split(","))  # a later value replaces an earlier one, as in the runner's parser
    gumbel = {**ref["gumbel"], **{k: float(knobs[k]) for k in ref["gumbel"] if k in knobs}}
    ours = {"checkpoint": val["--checkpoint"], "sha256": val["--checkpoint-sha256"], "sims": int(val["--sims"]), "mode": "arena matched_sims side",
            "search_shape": "training", "gumbel_spec": val["--gumbel"], "gumbel": gumbel, "temperature": 0.1, "gumbel_add_noise": False,
            "search": {**ref, "source": f"yaml + CLI({val['--gumbel']})", "gumbel": gumbel}, "vloss_weight": 1, "target_batch": 0,
            "tree_reuse": "cold", "seed": tm.SEED, "rng": f"default_rng([{tm.SEED}, {lo}])", "eval_max_batch": 4096, "cuda_graphs": True,
            "device": "cuda", "syzygy": val["--syzygy"], "tb_max_pieces": 6}
    sf = str(bank / tm.SF)
    settings = {
        "label": label, "git_head": "a" * 40, "torch": "build", "draw_rule": "threefold", "max_plies": 600, "ours": ours,
        "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
        "openings": {"file": val["--openings"], "sha256": val["--openings-sha256"], "pair_offset": lo, "pairs": 100, "ids": [str(i) for i in range(lo, lo + 100)]},
        "lc0": {"binary": sf, "cmd": [sf], "binary_sha256": tm.SF_SHA, "weights": None, "weights_sha256": None, "name": val["--opponent-name"],
                "id": ["id name Stockfish dev-20260420-ed651aab"], "options_source": "--engine-option", "options": options, "procs": 8,
                "go": f"go nodes {nodes}", "per_move": "ucinewgame + position fen <root> moves <...>",
                "tb_lines": ["info string Found 510 WDL and 510 DTZ tablebase files (up to 6-man)."]}}
    games = []
    for i in range(lo, lo + 100):
        for half in (0, 1):
            won = i - lo < wins
            games.append({"label": label, "pair_id": i, "half": half, "we_are_white": half == 0, "opening_id": str(i), "opening_root_fen": "position w",
                          "opening_uci": ["a2a3", "a7a6"], "moves": ["d2d4", "d7d5"], "plies": 2, "result": "1-0" if won == (half == 0) else "0-1",
                          "our_score": float(won), "termination": "rules", "sims": 256, "lc0_nodes": nodes, "draw_rule": "threefold",
                          "lc0_reported_nodes": [nodes]})
    summary = {"label": label, "games": 200, "finished": 200, "unresolved_max_plies": 0, "score": wins / 100, "W": 2 * wins, "D": 0, "L": 200 - 2 * wins,
               "terminations": {"rules": 200}, "pair_offset": lo, "pairs": 100, "checkpoint_sha256": ours["sha256"], "wall_s": 9, "ours_search_s": 9, "lc0_wall_s": 9}
    d = Path(val["--out-dir"])
    d.mkdir(parents=True)
    (d / f"settings_{label}.json").write_text(json.dumps(settings))
    (d / f"games_{label}.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    (d / f"summary_{label}.json").write_text(json.dumps(summary))


def _spec(world, label: str) -> str:
    inputs, bank, out = world
    a = u.argv(inputs, bank, out, u.every_row()[label])
    return a[a.index("--gumbel") + 1]


def test_every_side_plays_the_panels_search_and_only_the_named_cells_the_usual_one(world):
    panel = tm.GUMBEL + ",q_spread_floor=2.0"
    assert {_spec(world, r["label"]) for r in (*u.main_rows(), *u.later_rows(True)) if r["side"] != "usual"} == {panel}
    assert _spec(world, "n2048_SL-usual_s256_c0") == tm.GUMBEL + ",c_scale=0.1"  # the parser takes the last value
    inputs, bank, out = world
    a = u.argv(inputs, bank, out, u.every_row()["n4096_SL_s256_c6"])
    assert (a[a.index("--lc0-nodes") + 1], a[a.index("--pair-offset") + 1], a[a.index("--sims") + 1]) == ("4096", "600", "256")
    assert a[-1] == "--share-gpu"
    assert "--allow-busy-gpu" not in a


def test_the_real_parser_gives_the_usual_search_of_the_sl_base():
    """The search the SL base's own matches recorded: c_scale 0.1 over the min-max scale (floor 1e-8)."""
    standard = pytest.importorskip("scripts.arena_standard")
    for change, want in ((u.USUAL, (0.1, 1e-08)), (u.PANEL, (1.0, 2.0))):
        side = standard.apply_search_overrides(standard.resolve_search_shape("training"), spec=tm._spec({"gumbel": change}))
        assert (side.gumbel["c_scale"], side.gumbel["q_spread_floor"]) == want


def test_another_net_or_an_unknown_cell_is_refused(world, capsys):
    inputs, bank, out = world
    (inputs / "nets/A-615.pt").write_text("other")
    with pytest.raises(ValueError, match="another net"):
        u.argv(inputs, bank, out, u.every_row()["n2048_A-615_s256_c6"])
    with pytest.raises(SystemExit):
        u.main(["argv", "--inputs", str(inputs), "--bank", str(bank), "--out", str(out), "--label", "n2048_A-615_s256_c0"])
    assert "no such cell" in capsys.readouterr().err


def _audit(world, cell: dict, *, commit: bool) -> dict[int, float]:
    inputs, bank, out = world
    return u.audit(inputs, bank, out, cell, commit=commit)


def _altered(world, cell: dict, name: str, change) -> None:
    p = world[2] / "cells" / cell["label"] / name.format(cell["label"])
    if name.endswith("l"):
        lines = [json.loads(x) for x in p.read_text().splitlines()]
        p.write_text("".join(json.dumps(x) + "\n" for x in change(lines)))
    else:
        data = json.loads(p.read_text())
        change(data)
        p.write_text(json.dumps(data))


@pytest.mark.parametrize(("name", "change", "why"), [
    ("settings_{}.json", lambda s: s.update(git_head="b" * 40), "match producer"),
    ("settings_{}.json", lambda s: s["ours"].update(sha256="0" * 64), "player or device"),
    ("settings_{}.json", lambda s: s["ours"]["search"]["gumbel"].update(q_spread_floor=1e-08), "search"),
    ("settings_{}.json", lambda s: s["ours"].update(sims=100), "player or device"),
    ("settings_{}.json", lambda s: s["lc0"].update(go="go nodes 1024"), "Stockfish"),
    ("settings_{}.json", lambda s: s["openings"].update(pair_offset=100), "opening schedule"),
    ("games_{}.jsonl", lambda g: g[:-1], "incomplete cell"),
    ("games_{}.jsonl", lambda g: [{**g[0], "our_score": 1 - g[0]["our_score"]}, *g[1:]], "wrong score"),
    ("games_{}.jsonl", lambda g: [{**x, "lc0_reported_nodes": [1024]} for x in g], "node budget")])
def test_a_cell_that_was_played_otherwise_is_not_sealed(world, name, change, why):
    cell = u.every_row()["n2048_SL_s256_c0"]
    _play(world, cell)
    _altered(world, cell, name, change)
    with pytest.raises(ValueError, match=why):
        _audit(world, cell, commit=True)
    assert not u.sealed(world[2], cell)


def test_a_sealed_cell_that_changes_afterwards_is_refused(world):
    cell = u.every_row()["n2048_SL-usual_s256_c0"]
    _play(world, cell, 61)
    assert sum(_audit(world, cell, commit=True).values()) == 61
    p = world[2] / "cells" / cell["label"] / f"summary_{cell['label']}.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="evidence changed"):
        _audit(world, cell, commit=False)


@pytest.mark.parametrize(("wins", "later"), [(80, 4), (86, 6)])
def test_the_commands_walk_through_the_plan_and_the_decision_recounts(world, monkeypatch, capsys, wins, later):
    inputs, bank, out = world
    monkeypatch.setattr(u, "banked", lambda *_: VP)
    where = ["--inputs", str(inputs), "--bank", str(bank), "--out", str(out)]
    played = []
    while True:
        assert u.main(["next", *where]) == 0
        label = capsys.readouterr().out.strip()
        if not label:
            break
        cell = u.every_row()[label]
        _play(world, cell, {"new": 37, "old": 32, "usual": 60, "SL": wins if cell["rung"] == "n2048" else 55}[cell["side"]])
        assert u.main(["seal", *where, "--label", label]) == 0
        assert "sealed, score" in capsys.readouterr().out
        played.append(label)
    assert len(played) == 12 + later
    assert u.main(["decide", *where]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["word"], data["missing"], data["read_at"]) == ("MONTHS", [], "n4096" if wins == 86 else "n2048")
    assert data["played_at"] == "a" * 40
    assert u.main(["check", *where]) == 0
    with pytest.raises(FileExistsError):
        u.main(["decide", *where])
    data["word"] = "WEEKS"
    (out / "decision.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not what the cells give"):
        u.main(["check", *where])


def test_a_stopped_run_says_what_is_missing_and_a_foreign_cell_stops_the_reading(world, monkeypatch):
    inputs, bank, out = world
    monkeypatch.setattr(u, "banked", lambda *_: VP)
    for r in u.main_rows()[:3]:
        _play(world, r)
        u.audit(inputs, bank, out, r, commit=True)
    data = u.compute(inputs, bank, out)
    assert (data["word"], data["why"], len(data["missing"])) == ("UNREAD", "a main cell is missing", 9)
    (out / "cells/n2048_A-496_s256_c0").mkdir()
    (out / "cells/n2048_A-496_s256_c0/DONE").write_text("{}")
    with pytest.raises(ValueError, match="outside the plan"):
        u.compute(inputs, bank, out)


def test_vps_cells_are_bound_by_the_registered_digest(world):
    inputs, bank, _ = world
    for net, chunks in u.VP_BLOCKS.items():
        for c in chunks:
            d = inputs / "vp" / f"n1024_{net}_s256_c{c}"
            d.mkdir(parents=True)
            (d / "DONE").write_text("{}")
    with pytest.raises(ValueError, match="VP's cells"):
        u.banked(inputs, bank)


# ── The reading ────────────────────────────────────────────────────────────


def test_the_distance_is_the_difference_of_the_two_logits_and_its_error_the_openings():
    r = u.read(_sides(0.80), VP)["distance"]
    assert r["point"] == pytest.approx(u.elo(0.80) - u.elo(0.37))
    # the made-up sides win the same openings, so 37 of 80 won openings cancel in part: the error is that of the paired difference
    a, b = 400 / math.log(10) / (0.80 * 0.20), 400 / math.log(10) / (0.37 * 0.63)
    var = (a * a * 0.16 + b * b * 0.2331 - 2 * a * b * (0.37 - 0.80 * 0.37)) / 400
    assert r["games_only_se"] == pytest.approx(math.sqrt(var))
    assert r["se"] == pytest.approx(math.sqrt(var + 25))
    assert r["interval"][1] - r["point"] == pytest.approx(1.96 * r["se"])


def test_openings_that_only_one_side_played_count_as_independent():
    a, b = _scores(0.6, IDS[:200]), _scores(0.5, IDS[200:])
    want = math.hypot(*(math.sqrt(sum(e * e for e in u.part(x)[1].values())) for x in (a, b)))
    assert u.difference(a, b)["se"] == pytest.approx(want)


@pytest.mark.parametrize(("d", "word"), [(-20, "WEEKS"), (300, "WEEKS"), (300.1, "MONTHS"), (600, "MONTHS"), (600.1, "NOT BY RUNNING ALONE")])
def test_the_three_zones(d, word):
    assert u.zone(d) == word


def test_the_words_of_whole_readings():
    assert u.read(_sides(0.60), VP)["word"] == "WEEKS"
    assert u.read(_sides(0.80), VP)["word"] == "MONTHS"
    far = u.read(_sides(0.90, upper=_scores(0.60)), VP)
    assert far["read_at"] == "n4096"
    assert far["distance"]["point"] == pytest.approx(204.3 + u.elo(0.60) - u.elo(0.37))
    assert far["distance"]["se"] == pytest.approx(math.sqrt(far["distance"]["games_only_se"] ** 2 + 25 + 14.2**2))
    assert "step_n2048_n4096" not in far["reported"]  # there the known step is used, not tested
    last = u.read(_sides(0.95, upper=_scores(0.86)), VP)
    assert last["word"] == "NOT BY RUNNING ALONE"
    assert last["distance"]["at_least_only"]
    assert last["inside_one_zone"]


def test_unread():
    assert u.read(_sides(0.90), VP)["word"] == "UNREAD"  # too strong for 2,048 nodes and nothing against 4,096
    assert u.read(_sides(0.90, upper=_scores(0.6, IDS[:300])), VP)["word"] == "UNREAD"
    assert u.read(_sides(0.60, new=0.14), VP)["why"] == "a score outside the band"
    assert u.read(_sides(0.14), VP)["why"] == "a score outside the band"
    short = _sides(0.60)
    short["old", u.COMMON] = _scores(0.3, IDS[:300])
    assert u.read(short, VP)["why"] == "a main cell is missing"


def test_a_reading_near_a_limit_says_so():
    near = u.read(_sides(0.76), VP)
    assert near["word"] == "WEEKS"
    assert near["distance"]["interval"][1] > 300
    assert not near["inside_one_zone"]


def test_what_is_reported_beside_the_word():
    r = u.read(_sides(0.80, upper=_scores(0.55, IDS[:200]), usual=_scores(0.90, IDS[:200])), VP)["reported"]
    assert r["step_n1024_n2048"]["point"] == pytest.approx(u.elo(0.62) - u.elo(0.32))
    assert r["step_n1024_n2048"]["agrees"]
    assert r["step_n2048_n4096"]["point"] == pytest.approx(u.elo(0.80) - u.elo(0.55))
    assert r["step_n2048_n4096"]["agrees"]
    assert r["new_minus_old"]["law"] == pytest.approx(158 * math.log(613.5 / 493.5))
    usual = r["usual_minus_panel_search"]
    assert usual["stronger"]
    assert usual["point"] == pytest.approx(u.elo(0.90) - u.elo(0.80))
    assert r["word_with_usual_search"] == "MONTHS"
    weak = u.read(_sides(0.80, usual=_scores(0.70, IDS[:200])), VP)["reported"]
    assert not weak["usual_minus_panel_search"]["stronger"]
    slight = u.read(_sides(0.80, usual=_scores(0.81, IDS[:200])), VP)["reported"]["usual_minus_panel_search"]
    assert slight["point"] > 0
    assert not slight["stronger"]  # ahead by its point only
    assert "word_with_usual_search" not in weak
    assert not u.step("n2048-n4096", {"point": 100.0, "se": 15.0})["agrees"]


def test_when_the_line_is_level():
    w = u.when(335, 20)
    assert w["generation"] == pytest.approx(613.5 * math.exp(335 / 158))
    assert w["days"] == pytest.approx((w["generation"] - 615) / 250)
    lo, hi = w["generation_interval"]
    assert lo < w["generation"] < hi
    assert lo * hi == pytest.approx(w["generation"] ** 2)
    assert w["if_the_rate_is_dying"] == "never"
    assert u.when(50, 20)["if_the_rate_is_dying"] == "it draws level"
    assert u.when(-30, 20)["days"] == 0
    # both errors count: the games' 20 of 158, and the law's 34 / 1.96 of 158, which grows with the distance
    assert math.log(hi / w["generation"]) == pytest.approx(1.96 * math.hypot(20 / 158, 335 / 158 * (34 / 1.96) / 158))


# ── The record ─────────────────────────────────────────────────────────────


def test_the_record_names_the_registered_values():
    text = RECORD.read_text(encoding="utf-8")
    for digest in (*u.NETS.values(), u.BOOK[1], u.VP_DIGEST):
        assert digest in text
    table = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", text, re.M))
    assert {k: json.loads(x) for k, x in table.items()} == json.loads(json.dumps(copy.deepcopy({
        "CHUNKS": u.CHUNKS, "COMMON": u.COMMON, "UPPER": u.UPPER, "PANEL": u.PANEL, "USUAL": u.USUAL, "BAND": u.BAND, "STEPS": u.STEPS,
        "NET_TERM": u.NET_TERM, "LAW": u.LAW, "LAW_SE": round(u.LAW_SE, 2), "PACE": u.PACE, "DYING_LEFT": u.DYING_LEFT,
        "ZONES": [z[0] for z in u.ZONES[:2]]})))
