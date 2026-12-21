"""Run SB (record 2026-12-20-gumbel-search-bench.md): every setting reaches one seat's search, and is read back.

* each variant's arguments, as the launcher passes them, reach the compiled search of the candidate seat and leave the
  reference seat's search at the stock values;
* the per-seat cost record counts what the evaluator was really handed, on the pipelined path a GPU match takes;
* the reader refuses a cell whose recorded seat is not the one asked for, and fixes the finalist and the rule as registered.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import fcntl
import json
import statistics
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import chess
import numpy as np
import pytest
import torch

import chess_anti_engine.selfplay.match as match_mod
import scripts.arena_standard as arena
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.utils.seat_tt_stats import SeatTTStats
from tests.test_arena_on_max_plies import _save
from tests.test_arena_standard import _tiny_model

# The run's program, not a record: a pull request that changes only .md records cannot break these tests, so they are not
# among scripts/validate.py's RECORD_TESTS.
SOURCE = (Path(__file__).resolve().parents[1] / "docs" / "experiments" / "source"
          / "2026-12-20-gumbel-search-bench" / "sb_read.py.txt")


def _reader() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("sb_read", str(SOURCE))
    spec = importlib.util.spec_from_loader("sb_read", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


sb = _reader()
CAND_SIMS, REF_SIMS = 24, 20


@pytest.mark.parametrize("variant", [v for v in sb.VARIANTS if v != "stock"])
def test_a_variant_acts_on_the_candidate_seat_only(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    o = tmp_path
    (o / "cells" / "x").mkdir(parents=True)
    (o / "cells" / "x" / "openings.txt").write_text("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n")
    _save(o / "net.pt", 0)
    args = sb.arguments(str(o), "x", sb.cell(variant, 100, 1, "a100"))
    for flag, value in (("--sims-candidate", CAND_SIMS), ("--sims-reference", REF_SIMS), ("--max-plies", 2)):
        args[args.index(flag) + 1] = str(value)
    at = args.index("--on-max-plies")       # applies only with tablebases, which this test has none of
    del args[at:at + 2]
    searched: list[tuple[GumbelConfig, int, int]] = []
    real = match_mod._run_gumbel_root_many_c

    def spy(*a: Any, **kw: Any) -> Any:
        searched.append((kw["cfg"], kw["vloss_weight"], kw["target_batch"]))
        return real(*a, **kw)

    monkeypatch.setattr(match_mod, "_run_gumbel_root_many_c", spy)
    monkeypatch.setattr(sys, "argv", ["match", *args, "--device", "cpu"])
    arena.main()

    by_seat = {n: [s for s in searched if s[0].simulations == n] for n in (CAND_SIMS, REF_SIMS)}
    assert all(by_seat.values())
    for n, seat in ((CAND_SIMS, variant), (REF_SIMS, "stock")):
        knobs, batch, interior = sb.setup(seat)
        for cfg, vloss, target_batch in by_seat[n]:
            assert {k: getattr(cfg, k) for k in knobs} == knobs
            assert (vloss, target_batch, cfg.temperature, cfg.add_noise) == (1, batch, 0.0, False)
            assert cfg.full_tree is (interior is None)
            if interior is not None:
                assert (cfg.c_puct, cfg.fpu_reduction) == interior
    row = json.loads((o / "cells" / "x" / "result.jsonl").read_text())
    assert sb.seat_faults(row["search_candidate"], variant) == []
    assert sb.seat_faults(row["search_reference"], "stock") == []
    assert sb.seat_faults(row["search_reference"], variant) != []
    cost = row["search_cost_per_seat"]
    rows = cost["candidate"]["rows"] / cost["candidate"]["searched_moves"]
    if variant == "FW":         # round 0 is evaluated on top of the budget: one row for each of at least 20 legal moves
        assert rows >= CAND_SIMS + 1 + 20
    else:
        assert CAND_SIMS / 2 < rows <= CAND_SIMS + 1
    assert cost["reference"]["rows"] / cost["reference"]["searched_moves"] <= REF_SIMS + 1


@pytest.mark.parametrize("spec", ["1.75", "0,0.33", "1.75,-1", "nan,0.33", "a,b"])
def test_a_bad_interior_is_refused(spec: str) -> None:
    with pytest.raises(SystemExit):
        arena.apply_search_overrides(arena.resolve_search_shape("play"), interior_puct=spec)


@pytest.mark.parametrize("n_boards", [4, 64], ids=["single tree", "pipelined"])
def test_the_cost_record_counts_the_evaluators_own_calls(n_boards: int) -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    seen: list[int] = []

    class Counting(DirectGPUEvaluator):
        def evaluate_inplace_async(self, bsz: int, **kw: Any) -> Any:
            seen.append(bsz)
            return super().evaluate_inplace_async(bsz, **kw)

    evaluator = Counting(model, device="cpu", max_batch=512, n_slots=2, legal_bf16=False)
    tally = SeatTTStats.from_native()
    cfg = GumbelConfig(simulations=8, topk=4, add_noise=False, temperature=0.0)
    tally.call("reference", gumbel_c.run_gumbel_root_many_c, model, [chess.Board() for _ in range(n_boards)],
               device="cpu", rng=np.random.default_rng(0), cfg=cfg, evaluator=evaluator, vloss_weight=1)
    cost = tally.cost_record()
    assert cost["reference"]["forwards"] == len(seen) > 1
    assert cost["reference"]["rows"] == n_boards * (1 + cfg.simulations) <= sum(seen)   # what is above is bucket padding
    assert cost["reference"]["search_seconds"] > 0
    assert cost["candidate"] == {"searched_moves": 0, "search_seconds": 0.0, "forwards": 0, "rows": 0}


def _cell(o: Path, name: str, score: list[tuple[float, float]], **changes: Any) -> None:
    """A finished cell's files, as the match writes them, with these pair results."""
    c = sb.find(str(o), name)
    d = o / "cells" / name
    d.mkdir(parents=True)
    lines = [f"opening {k}" for k in range(len(score))]
    (d / "openings.txt").write_text("\n".join(lines) + "\n")
    (d / "match.rc").write_text("0\n")

    def seat(variant: str) -> dict[str, Any]:
        knobs, batch, interior = sb.setup(variant)
        rec = {"gumbel": {**knobs, "full_tree": interior is None}, "vloss_weight": 1, "target_batch": batch, "tree_reuse": "cold"}
        return rec if interior is None else {**rec, "interior_puct": {"c_puct": interior[0], "fpu_reduction": interior[1]}}

    def cost(n: int) -> dict[str, float]:
        return {"searched_moves": 10, "search_seconds": n / 1000, "forwards": 100, "rows": 10 * n}

    row = {"mode": "matched_sims", "sims_candidate": sb.budget(c["candidate"], c["nodes"]), "sims_reference": c["reference_nodes"],
           "pairs": len(score), "truncated": False, "resumed_pairs": 0, "temperature": 0.0, "gumbel_add_noise": False,
           "max_plies": sb.MAX_PLIES, "max_concurrent_games": sb.POOL, "draw_rule": "threefold", "on_max_plies": "draw",
           "syzygy_max_pieces": 6, "compile": "off", "game_log_agrees": True, "buffer_full_flushes": 0,
           "candidate_sha256": sb.NET, "reference_sha256": sb.NET, "openings_sha256": sb.sha(str(d / "openings.txt")),
           "device": "cuda", "eval_cuda_graphs": True, "duration_s": 1.0, "score": round(float(np.mean([sum(p) / 2 for p in score])), 5),
           "search_candidate": seat(c["candidate"]), "search_reference": seat(c["reference"]),
           "search_cost_per_seat": {"candidate": cost(c["nodes"]), "reference": cost(c["reference_nodes"])}, **changes}
    (d / "result.jsonl").write_text(json.dumps(row) + "\n")
    games = [{"kind": "game", "pair_id": k, "half": h, "opening_fen": lines[k], "termination": "rules", "plies": 80,
              "score_candidate": s, "played_uci_sha256": f"{k}.{h}"} for k, p in enumerate(score) for h, s in enumerate(p)]
    (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in [{"kind": "header"}, *games]))


def _read(o: Path, name: str, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    with pytest.raises(SystemExit) as stop:
        sb.read(str(o), name)
    out = capsys.readouterr().out
    (o / "readings").mkdir(exist_ok=True)
    (o / "readings" / f"{name}.json").write_text(out)
    return int(stop.value.code or 0), json.loads(out)


def _scores(pairs: int, wins: int) -> list[tuple[float, float]]:
    """``wins`` pairs of two wins, the rest one win each."""
    return [(1.0, 1.0)] * wins + [(1.0, 0.0)] * (pairs - wins)


def test_the_reader_refuses_a_seat_that_is_not_the_one_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _cell(tmp_path, "FB_256", _scores(300, 50))
    code, out = _read(tmp_path, "FB_256", capsys)
    assert (code, out["verdict"], out["invalid"]) == (0, "BETTER", [])
    result = tmp_path / "cells" / "FB_256" / "result.jsonl"
    good = json.loads(result.read_text())
    for side, change in (("candidate", {"target_batch": 0}), ("reference", {"target_batch": 1}),
                         ("candidate", {"gumbel": {**good["search_candidate"]["gumbel"], "q_spread_floor": 1e-8}})):
        key = f"search_{side}"
        result.write_text(json.dumps({**good, key: {**good[key], **change}}) + "\n")
        code, out = _read(tmp_path, "FB_256", capsys)
        assert (code, out["verdict"]) == (1, "UNREAD")
        assert len(out["invalid"]) == 1
        assert out["invalid"][0].startswith(side)
        assert "elo" not in out


def test_the_plan_and_the_rule_are_the_registered_ones(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    o = str(tmp_path)
    (tmp_path / "readings").mkdir()
    for name, c in sb.CELLS.items():
        assert next(n for n in sb.schedule(o) if not (tmp_path / "readings" / f"{n}.json").exists()) == name
        wins = {"F": 40, "FB": 50, "C": -1}.get(c["candidate"], 0)
        score = _scores(c["pairs"], wins * c["pairs"] // 250) if wins >= 0 else [(0.0, 0.0)] * 60 + [(1.0, 0.0)] * (c["pairs"] - 60)
        _cell(tmp_path, name, score)
        assert _read(tmp_path, name, capsys)[0] == 0
    assert sb.finalist(o) == "FB"
    heads = [n for n in sb.schedule(o) if n.startswith("H_")]
    assert heads == ["H_256", "H_100"]
    assert sb.find(o, "H_256")["reference"] == "F"
    for name in heads:
        _cell(tmp_path, name, _scores(500, 60))
        assert _read(tmp_path, name, capsys)[0] == 0
    assert "T_256" not in sb.schedule(o)        # the two seats cost the same a node here, so there is no equal-time cell
    with pytest.raises(SystemExit) as stop:
        sb.decide(o)
    out = json.loads(capsys.readouterr().out)
    assert not stop.value.code
    assert (out["F"], out["FB"]) == ("HELPS", "HELPS")
    assert out["action"].endswith("collects with FB")
    assert out["cells"]["C_256"]["verdict"] == "WORSE"


def test_the_interior_cells_differ_by_the_option_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert list(sb.INTERIOR) == ["FBI_256", "FBI_100"]
    assert not set(sb.INTERIOR) & set(sb.schedule(str(tmp_path)))       # run SB's own plan is unchanged
    for name, c in sb.INTERIOR.items():
        (on, *rest), (off, *rest_off) = sb.setup(c["candidate"]), sb.setup(c["reference"])
        assert (on.pop("interior_raw_value"), off.pop("interior_raw_value")) == (True, False)
        assert (on, rest, c["nodes"], c["reference"]) == (off, rest_off, c["reference_nodes"], "FB")
        assert rest[0] == 1                                              # both seats with the batch target
        fb = sb.CELLS[f"FB_{c['nodes']}"]                                # FB's own cell: its openings come first
        assert (c["book"], c["pairs"], fb["book"], fb["pairs"]) == (f"a{c['nodes']}", 500, f"a{c['nodes']}", 300)
        _cell(tmp_path, name, _scores(500, 80))
        assert _read(tmp_path, name, capsys)[1]["verdict"] == "BETTER"
    result = tmp_path / "cells" / "FBI_256" / "result.jsonl"
    row = json.loads(result.read_text())
    row["search_reference"]["gumbel"]["interior_raw_value"] = True      # both seats with the option on
    result.write_text(json.dumps(row) + "\n")
    assert _read(tmp_path, "FBI_256", capsys)[1]["invalid"] == ["reference: interior_raw_value=True, asked False"]


def _without_the_option(result: Path) -> None:
    """The record a build from before interior_raw_value writes: no such key in either seat."""
    row = json.loads(result.read_text())
    for side in ("search_candidate", "search_reference"):
        del row[side]["gumbel"]["interior_raw_value"]
    result.write_text(json.dumps(row) + "\n")


def test_a_record_from_before_the_option_reads_as_it_was_banked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Run SB plays at a pin without the option, so its records lack the key: that is the option off, and its own cells
    still read as banked. An interior cell played on such a build is refused, because its candidate did not have it on."""
    for name in ("F_256", "FP_100", "smoke_FW"):
        _cell(tmp_path, name, _scores(2 if name.startswith("smoke") else sb.find(str(tmp_path), name)["pairs"], 1))
        _without_the_option(tmp_path / "cells" / name / "result.jsonl")
        code, out = _read(tmp_path, name, capsys)
        assert (code, out["invalid"]) == (0, [])
        assert out["verdict"] == ("SMOKE OK" if name.startswith("smoke") else "NOT RESOLVED")
    _cell(tmp_path, "FBI_100", _scores(500, 80))
    _without_the_option(tmp_path / "cells" / "FBI_100" / "result.jsonl")
    assert _read(tmp_path, "FBI_100", capsys)[1]["invalid"] == ["candidate: interior_raw_value=False, asked True"]


def test_the_round2_cells_differ_from_fb_by_their_change_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """SB2: the interior cells as registered, and F8B and FPB against FB on a book no earlier cell used, 100 nodes first."""
    assert list(sb.ROUND2) == ["FBI_100", "F8B_100", "FPB_100", "FBI_256", "F8B_256", "FPB_256"]
    assert "for name in " + " ".join(sb.ROUND2) + "; do" in (SOURCE.parent / "sb.sh.txt").read_text()
    assert {f"smoke_{v}" for v in ("FBI", "F8B", "FPB")} <= set(sb.SMOKES)
    fb_knobs, fb_batch, fb_interior = sb.setup("FB")
    change = {"FBI": ({"interior_raw_value": True}, None), "F8B": ({"topk": 8}, None), "FPB": ({}, sb.VARIANTS["FP"]["interior"])}
    for name, c in sb.ROUND2.items():
        assert (c["reference"], c["reference_nodes"]) == ("FB", c["nodes"])
        knobs, batch, interior = sb.setup(c["candidate"])
        assert ({k: v for k, v in knobs.items() if fb_knobs[k] != v}, interior) == change[c["candidate"]]
        assert (batch, fb_batch, fb_interior) == (1, 1, None)
        want = (sb.INTERIOR[name]["pairs"], sb.INTERIOR[name]["book"]) if c["candidate"] == "FBI" else (400, "b2")
        assert (c["pairs"], c["book"]) == want
    _cell(tmp_path, "FPB_100", _scores(400, 30))
    code, out = _read(tmp_path, "FPB_100", capsys)      # both seats recorded with the batch target, the candidate with PUCT below
    assert (code, out["verdict"], out["invalid"]) == (0, "BETTER", [])


def test_the_round2_book_holds_only_lines_no_one_played(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """b2: the rows 0 mod 8 that GP's first match did not reach and book_puct's lines after P_256's 100, 400 by digest; and the
    check against played games refuses a book that holds a played line, or a game whose opening cannot be told."""
    rows = [f"fen{i} w - - 0 1 | m{i}" for i in range(4000)]
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps({"line": x}) + "\n" for x in rows))
    monkeypatch.setattr(sys, "argv", ["sb_read.py", "books", str(tmp_path / "eval.jsonl"), str(tmp_path)])
    sb.main()
    book = (tmp_path / "book_b2.txt").read_text().splitlines()
    puct = (tmp_path / "book_puct.txt").read_text().splitlines()
    unplayed = {x for i, x in enumerate(rows) if i % 8 == 0 and i >= 8 * sb.S256_PLAYED} | set(puct[sb.P_PAIRS:])
    assert (len(unplayed), len(book), len(set(book))) == (565, 400, 400)
    assert set(book) <= unplayed
    assert book == sorted(book, key=sb.digest)
    assert set(book) == set(sorted(unplayed, key=sb.digest)[:400])
    others = set().union(*((tmp_path / f"book_{b}.txt").read_text().splitlines() for b in sb.BOOKS if b != "puct"))
    assert not set(book) & (others | set(puct[:sb.P_PAIRS]))
    assert (sb.ROUND2_PAIRS, sb.P_PAIRS) == (400, 100)                                   # the launcher's PUCT_PAIRS
    assert "PUCT_PAIRS=100\n" in (SOURCE.parent / "sb.sh.txt").read_text()

    run = tmp_path / "run" / "cells" / "x"
    run.mkdir(parents=True)

    def game(line: str) -> dict[str, Any]:
        fen, moves = line.split(" | ")
        return {"kind": "game", "opening_root_fen": fen, "opening_uci": moves.split()}

    log = run / "games.jsonl"
    log.write_text("".join(json.dumps(g) + "\n" for g in [{"kind": "header"}, game(puct[0]), game(rows[8])]))
    sb.fresh(str(tmp_path), str(tmp_path / "run"))                                       # played lines, none of them in b2
    for bad in (game(book[7]), {"kind": "game", "opening_fen": "fen"}):
        log.write_text(json.dumps(bad) + "\n")
        with pytest.raises(SystemExit, match="book_b2 was played"):
            sb.fresh(str(tmp_path), str(tmp_path / "run"))
    with pytest.raises(SystemExit, match="no game log"):
        sb.fresh(str(tmp_path), str(tmp_path / "eval.jsonl"))


@pytest.mark.parametrize(("rows", "winner", "flattered", "code"), [
    ({}, None, False, 0),
    ({"F8B": (("BETTER", 0.56), ("NOT RESOLVED", 0.52))}, "F8B", False, 0),
    ({"F8B": (("BETTER", 0.56), ("WORSE", 0.46))}, None, False, 0),
    ({"F8B": (("BETTER", 0.56), ("NOT RESOLVED", 0.52)), "FPB": (("BETTER", 0.55), ("BETTER", 0.55))}, "FPB", True, 0),
    ({"FBI": (("UNREAD", None), ("BETTER", 0.6))}, None, False, 1),
    ({"FBI": (("UNREAD", None), ("BETTER", 0.6)), "F8B": (("NOT RESOLVED", 0.51), ("BETTER", 0.54))}, "F8B", False, 0),
])
def test_the_round2_rule(
    rows: dict[str, tuple[tuple[str, float | None], ...]], winner: str | None, flattered: bool, code: int,
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "readings").mkdir()
    for v in ("FBI", "F8B", "FPB"):
        for n, (word, score) in zip((100, 256), rows.get(v, (("NOT RESOLVED", 0.5), ("NOT RESOLVED", 0.5)))):
            (tmp_path / "readings" / f"{v}_{n}.json").write_text(json.dumps({"verdict": word, "score": score}))
    with pytest.raises(SystemExit) as stop:
        sb.decide_round2(str(tmp_path))
    out = json.loads(capsys.readouterr().out)
    assert (out["winner"], out["flattered"], int(stop.value.code or 0)) == (winner, flattered, code)
    assert out["action"] == (f"{winner} beats FB" if winner else "FB stays")
    assert list(out["cells"]) == list(sb.ROUND2)


def test_equal_time_gives_the_stock_seat_the_variants_seconds(tmp_path: Path) -> None:
    (tmp_path / "readings").mkdir()

    def bank(name: str, own: float, stock: float) -> None:
        cost = {"candidate": {"seconds_per_move": own}, "reference": {"seconds_per_move": stock}}
        (tmp_path / "readings" / f"{name}.json").write_text(json.dumps({"verdict": "BETTER", "cost": cost}))

    bank("F_100", 0.005, 0.005)
    bank("F_256", 0.0102, 0.010)
    bank("F_v512", 0.010, 0.018)
    bank("FB_256", 0.014, 0.010)       # 1.4 times stock: 0.014 s is half way from 256 to 512 nodes
    assert sb.equal_time_nodes(str(tmp_path), "FB") == 384
    assert sb.equal_time_nodes(str(tmp_path), "F") == 256


HELPS, HARMS_ONCE, NEITHER, UNREAD = ("BETTER", "NOT RESOLVED"), ("WORSE", "BETTER"), ("NOT RESOLVED", "WORSE"), ("BETTER", "UNREAD")
REFUTED = "; the floor alone is refuted as the fix for play"


@pytest.mark.parametrize(("f", "fb", "chosen", "equal_time", "line", "note", "code"), [
    (HELPS, NEITHER, "F", None, "F", "", 0),
    (HELPS, UNREAD, "F", None, "F", "", 0),
    (HELPS, HELPS, "FB", "BETTER", "FB", "", 0),
    (HELPS, HELPS, "FB", "NOT RESOLVED", "FB", "", 0),
    (HELPS, HELPS, "FB", 256, "FB", "", 0),                 # equal nodes is equal time already
    (HELPS, HELPS, "FB", "WORSE", "F", "", 0),              # the extra time is not worth it
    (HELPS, HELPS, "FB", "UNREAD", "F", "", 0),
    (HELPS, HELPS, "FB", None, "F", "", 0),
    (HELPS, HELPS, "F", "BETTER", "F", "", 0),
    (NEITHER, HELPS, "FB", "WORSE", "FB", REFUTED, 0),      # FB qualifies alone, and its time is charged in VO
    (HARMS_ONCE, HELPS, "FB", "WORSE", "FB", "", 0),
    (UNREAD, HELPS, None, None, "FB", "", 0),
    (HARMS_ONCE, HARMS_ONCE, "F", None, None, "", 0),
    (NEITHER, NEITHER, "F", None, None, REFUTED, 0),
    (NEITHER, UNREAD, "F", None, None, REFUTED, 1),
    (UNREAD, NEITHER, None, None, None, "", 1),
    (UNREAD, UNREAD, None, None, None, "", 1),
])
def test_the_registered_consequence(
    f: tuple[str, str], fb: tuple[str, str], chosen: str | None, equal_time: str | int | None, line: str | None, note: str, code: int,
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _bank(tmp_path, {"F_256": f[0], "F_100": f[1], "FB_256": fb[0], "FB_100": fb[1]})
    if isinstance(equal_time, str):         # the stage 3 cell of this plan
        t = {"verdict": equal_time, "candidate": chosen, "reference_nodes": 300}
        (tmp_path / "readings" / "T_256.json").write_text(json.dumps(t))
    if chosen is not None:
        nodes = equal_time if isinstance(equal_time, int) else None if equal_time is None else 300
        (tmp_path / "plan.json").write_text(json.dumps({"finalist": chosen, "chosen": chosen, "equal_time_nodes": nodes}))
    with pytest.raises(SystemExit) as stop:
        sb.decide(str(tmp_path))
    out = json.loads(capsys.readouterr().out)
    want = f"VO's line H is replaced by a line that collects with {line}" if line else "VO goes ahead as registered"
    assert out["action"] == want + note
    assert int(stop.value.code or 0) == code


def _bank(o: Path, words: dict[str, str]) -> None:
    (o / "readings").mkdir(exist_ok=True)
    for name, word in words.items():
        (o / "readings" / f"{name}.json").write_text(json.dumps({"verdict": word, "score": 0.6 if name.startswith("FB") else 0.55}))


def _next(o: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setattr(sys, "argv", ["sb_read.py", "next", str(o)])
    sb.main()
    return capsys.readouterr().out.strip()


def test_an_unread_f_leaves_no_finalist_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _bank(tmp_path, {**dict.fromkeys(sb.CELLS, "BETTER"), "F_100": "UNREAD"})
    assert _next(tmp_path, monkeypatch, capsys) == ""
    assert not (tmp_path / "plan.json").exists()
    _bank(tmp_path, {"F_100": "BETTER"})                    # played again after its reading was moved away
    assert _next(tmp_path, monkeypatch, capsys) == "H_256"
    assert json.loads((tmp_path / "plan.json").read_text()) == {"finalist": "FB"}


def test_the_run_stops_only_when_f_and_fb_are_both_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _bank(tmp_path, {"F_256": "UNREAD", "F_100": "UNREAD"})
    assert _next(tmp_path, monkeypatch, capsys) == "FB_256"
    _bank(tmp_path, {"FB_256": "UNREAD"})
    with pytest.raises(SystemExit, match="both UNREAD"):
        _next(tmp_path, monkeypatch, capsys)


def test_a_fault_of_the_reader_is_an_unread_cell_with_its_reason(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _cell(tmp_path, "F_256", _scores(500, 50))
    result = tmp_path / "cells" / "F_256" / "result.jsonl"
    row = json.loads(result.read_text())
    del row["search_cost_per_seat"]
    result.write_text(json.dumps(row) + "\n")
    code, out = _read(tmp_path, "F_256", capsys)
    assert (code, out["verdict"]) == (1, "UNREAD")
    assert out["invalid"] == ["the reader failed: KeyError: 'search_cost_per_seat'"]


@pytest.mark.parametrize("pairs", [sb.SIDE_PAIRS, sb.TIME_PAIRS, sb.F_PAIRS])
def test_the_score_check_allows_the_rounding_of_the_banked_score(pairs: int) -> None:
    """The match banks its score rounded to five decimals. A mean pair score is k / (4 * pairs), k / 1200 at 300 pairs:
    every k must pass, also where the rounding meets a tie."""
    for k in range(4 * pairs + 1):
        whole, part = divmod(k, 4)
        score = [1.0] * whole + [part / 4] * (part > 0)
        mean = statistics.fmean(score + [0.0] * (pairs - len(score)))
        assert sb.same_score(mean, round(mean, 5)), (k, mean)
        assert sb.same_score(mean, round(k / (4 * pairs), 5)), (k, mean)
    assert not sb.same_score(0.5, 0.50001)
    assert not sb.same_score(0.5, 0.499993)


def test_a_stage_3_cell_of_another_plan_does_not_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _bank(tmp_path, dict.fromkeys(("F_256", "F_100", "FB_256", "FB_100"), "BETTER"))
    (tmp_path / "plan.json").write_text(json.dumps({"finalist": "FB", "chosen": "FB", "equal_time_nodes": 300}))
    for t, line in (("FB", 300), "FB"), (("FB", 340), "F"), (("F", 300), "F"):
        stage3 = {"verdict": "BETTER", "candidate": t[0], "reference_nodes": t[1]}
        (tmp_path / "readings" / "T_256.json").write_text(json.dumps(stage3))
        with pytest.raises(SystemExit):
            sb.decide(str(tmp_path))
        assert json.loads(capsys.readouterr().out)["action"].endswith(f"collects with {line}")


LINE = "VO's line H is replaced by a line that collects with "


@pytest.mark.parametrize(("fp_wins", "fb_wins", "finalist", "plan", "replay", "action"), [
    # FP's 0.666667, banked as 0.66667, makes it the finalist. F and FB both help, so the decision waits for the replay.
    (100, 52, "FB", {"finalist": "FP"}, ["stage 2", "stage 3"],
     "pending: F and FB both help, so the decision waits for the replay of stage 2 and stage 3"),
    (100, 0, "F", {"finalist": "FP"}, ["stage 2", "stage 3"], LINE + "F"),        # FB does not help: stages 2 and 3 cannot matter
    (0, 52, "FB", {"finalist": "FB", "chosen": "FB", "equal_time_nodes": 256}, [], LINE + "FB"),
])
def test_the_reread_derives_the_plan_again_and_keeps_the_runs_readings(
    fp_wins: int, fb_wins: int, finalist: str, plan: dict[str, Any], replay: list[str], action: str,
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    o = str(tmp_path)
    wins = {"F": 40, "FB": fb_wins, "FP": fp_wins}
    for name, c in sb.CELLS.items():
        _cell(tmp_path, name, _scores(c["pairs"], wins.get(c["candidate"], 0)))
        assert _read(tmp_path, name, capsys)[0] == 0
    for name in ("FP_256", "FP_100"):           # as the run's reader read them
        (tmp_path / "readings" / f"{name}.json").write_text(json.dumps({"cell": name, "verdict": "UNREAD"}))
    heads = [n for n in sb.schedule(o) if n.startswith("H_")]
    assert heads == ([] if finalist == "F" else ["H_256", "H_100"])     # against the run's finalist
    for name in heads:
        _cell(tmp_path, name, _scores(500, 60))
        assert _read(tmp_path, name, capsys)[0] == 0
    assert "T_256" not in sb.schedule(o)
    played = json.loads((tmp_path / "plan.json").read_text())
    assert played == {"finalist": finalist, "chosen": finalist, "equal_time_nodes": 256}

    lock = Path(f"{o}.lock")
    lock.touch()
    with pytest.raises(SystemExit, match=r"decision\.json is missing"):        # the lock is free, but the run has not ended
        sb.reread(o)
    (tmp_path / "decision.json").write_text(sb.quietly(sb.decide, o))
    with open(lock) as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="held"):
            sb.reread(o)
    assert not (tmp_path / sb.REREAD).exists()
    runs = {p.name: p.read_bytes() for p in [*(tmp_path / "readings").iterdir(), tmp_path / "plan.json", tmp_path / "decision.json"]}
    sb.reread(o)
    out = json.loads(capsys.readouterr().out)
    word = "BETTER" if fp_wins else "NOT RESOLVED"
    assert out["changed"] == {"FP_256": ["UNREAD", word], "FP_100": ["UNREAD", word]}
    assert (out["plan as played"], out["plan"], out["replay"]) == (played, plan, replay)
    assert out["action"] == action
    new = tmp_path / sb.REREAD
    assert sorted(p.stem for p in new.iterdir()) == sorted([*sb.CELLS, *heads, "plan", "decision"])
    assert json.loads((new / "plan.json").read_text()) == plan
    assert json.loads((new / "decision.json").read_text())["action"] == out["action"]
    assert {p.name: p.read_bytes() for p in [*(tmp_path / "readings").iterdir(), tmp_path / "plan.json", tmp_path / "decision.json"]} == runs
    assert (sb.READINGS, sb.PLAN) == ("readings", "plan.json")
    with pytest.raises(FileExistsError):
        sb.reread(o)


def test_the_stage3_replay_has_its_cell_and_a_book_no_one_played(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The replay: FB at 256 against stock at 380 with T_256's pairs, on the lines of GPF's two lists after the 200 it played."""
    (name, c), = sb.REPLAY3.items()
    assert (name, c) == ("T380_256", sb.cell("FB", 256, sb.TIME_PAIRS, "t2", ref_n=380))
    assert sb.find(str(tmp_path), name) == c
    rows = [f"fen{i} w - - 0 1 | m{i}" for i in range(4000)]
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps({"line": x}) + "\n" for x in rows))
    for command in ("books", "book-t2"):
        monkeypatch.setattr(sys, "argv", ["sb_read.py", command, str(tmp_path / "eval.jsonl"), str(tmp_path)])
        sb.main()
    book = (tmp_path / "book_t2.txt").read_text().splitlines()
    lists = [sorted((x for i, x in enumerate(rows) if i % 8 == r), key=sb.digest) for r in (3, 7)]
    unplayed = set(lists[0][sb.GPF_PLAYED:] + lists[1][sb.GPF_PLAYED:])
    assert (len(unplayed), len(book), sb.GPF_PLAYED) == (600, 400, 200)
    assert book == sorted(unplayed, key=sb.digest)[:400]
    others = set().union(*(p.read_text().splitlines() for p in tmp_path.glob("book_*.txt") if p.name != "book_t2.txt"))
    assert not set(book) & (others | set(lists[0][:200] + lists[1][:200]))
    launcher = (SOURCE.parent / "sb.sh.txt").read_text()
    assert 'fresh-t2 "$O" "$GP1" "$GPF" "$SB_O" "$SB2_O"' in launcher
    assert "cell T380_256" in launcher
    log = tmp_path / "run" / "games.jsonl"
    log.parent.mkdir()
    fen, moves = book[3].split(" | ")
    log.write_text(json.dumps({"kind": "game", "opening_root_fen": fen, "opening_uci": moves.split()}) + "\n")
    sb.fresh(str(tmp_path), str(tmp_path / "run"))                    # not a line of b2
    with pytest.raises(SystemExit, match="book_t2 was played"):
        sb.fresh(str(tmp_path), str(tmp_path / "run"), book_name="t2")


@pytest.mark.parametrize(("verdict", "line"), [("BETTER", "FB"), ("NOT RESOLVED", "FB"), ("WORSE", "F"), ("UNREAD", "F")])
def test_the_final_sb_decision_puts_the_replayed_cell_in_t256s_place(
    verdict: str, line: str, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    sb_o, o = tmp_path / "sb", tmp_path / "o"
    second = sb_o / sb.REREAD
    second.mkdir(parents=True)
    for name in ("F_256", "F_100", "FB_256", "FB_100"):
        (second / f"{name}.json").write_text(json.dumps({"verdict": "BETTER", "score": 0.6}))
    old = {"verdict": "BETTER", "candidate": "FB", "reference_nodes": 364}       # played at the run's nodes: not counted
    (second / "T_256.json").write_text(json.dumps(old))
    (second / "plan.json").write_text(json.dumps({"finalist": "FB", "chosen": "FB", "equal_time_nodes": 380}))
    (second / "decision.json").write_text(json.dumps({"action": "pending"}))
    (o / "readings").mkdir(parents=True)
    replayed = {"verdict": verdict, "candidate": "FB", "reference": "stock", "nodes": 256, "reference_nodes": 380}
    (o / "readings" / "T380_256.json").write_text(json.dumps(replayed))
    before = {p: p.read_bytes() for p in second.iterdir()}
    sb.final(str(o), str(sb_o))
    out = json.loads(capsys.readouterr().out)
    assert out["action"] == LINE + line
    assert json.loads((o / "final" / "decision.json").read_text()) == out
    assert json.loads((o / "final" / "T_256.json").read_text()) == replayed
    assert {p: p.read_bytes() for p in second.iterdir()} == before
    assert (sb.READINGS, sb.PLAN) == ("readings", "plan.json")
    with pytest.raises(FileExistsError):
        sb.final(str(o), str(sb_o))
    (second / "plan.json").write_text(json.dumps({"finalist": "FB", "chosen": "FB", "equal_time_nodes": 364}))
    with pytest.raises(SystemExit, match="not the one this replay was registered for"):
        sb.final(str(tmp_path / "o2"), str(sb_o))
