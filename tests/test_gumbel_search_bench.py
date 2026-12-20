"""Run SB (record 2026-12-20-gumbel-search-bench.md): every setting reaches one seat's search, and is read back.

* each variant's arguments, as the launcher passes them, reach the compiled search of the candidate seat and leave the
  reference seat's search at the stock values;
* the per-seat cost record counts what the evaluator was really handed, on the pipelined path a GPU match takes;
* the reader refuses a cell whose recorded seat is not the one asked for, and fixes the finalist and the rule as registered.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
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


@pytest.mark.parametrize("variant", sb.ORDER)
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
           "device": "cuda", "eval_cuda_graphs": True, "duration_s": 1.0, "score": float(np.mean([sum(p) / 2 for p in score])),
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


@pytest.mark.parametrize(("f", "fb", "chosen", "equal_time", "ending"), [
    (("BETTER", "NOT RESOLVED"), ("NOT RESOLVED", "NOT RESOLVED"), "F", None, "collects with F"),
    (("BETTER", "BETTER"), ("BETTER", "BETTER"), "FB", "BETTER", "collects with FB"),
    (("BETTER", "BETTER"), ("BETTER", "BETTER"), "FB", "WORSE", "collects with F"),     # its extra time is not worth it
    (("BETTER", "BETTER"), ("BETTER", "BETTER"), "F", None, "collects with F"),
    (("BETTER", "WORSE"), ("BETTER", "NOT RESOLVED"), "F", None, "collects with FB"),
    (("BETTER", "WORSE"), ("WORSE", "BETTER"), "F", None, "harms at the other: VO goes ahead as registered"),
    (("NOT RESOLVED", "WORSE"), ("BETTER", "BETTER"), "FB", None, "refuted for play: VO goes ahead as registered"),
    (("BETTER", "UNREAD"), ("BETTER", "BETTER"), "FB", None, "unread: VO goes ahead as registered"),
])
def test_the_registered_consequence(
    f: tuple[str, str], fb: tuple[str, str], chosen: str, equal_time: str | None, ending: str,
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "readings").mkdir()
    words = {"F_256": f[0], "F_100": f[1], "FB_256": fb[0], "FB_100": fb[1], "T_256": equal_time}
    for name, word in words.items():
        if word is not None:
            (tmp_path / "readings" / f"{name}.json").write_text(json.dumps({"verdict": word}))
    (tmp_path / "plan.json").write_text(json.dumps({"finalist": chosen, "chosen": chosen}))
    with pytest.raises(SystemExit) as stop:
        sb.decide(str(tmp_path))
    out = json.loads(capsys.readouterr().out)
    assert out["action"].endswith(ending)
    assert bool(stop.value.code) is (out["F"] == "UNREAD")
