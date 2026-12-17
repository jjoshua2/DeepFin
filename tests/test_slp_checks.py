"""SLP's flags, bench choice, stop rules and readout (scripts/slp_checks.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import slp_checks as s

def _flags(w_wdl: str = "0.25") -> list[str]:
    return s.loop_flags(sl_base="sl.pt", openings_dir="openings", syzygy="a:b", sf_path="sf", w_wdl=w_wdl,
                        procs=3, concurrency=128)


def _parsed(w_wdl: str = "0.25"):
    from scripts import simple_rl_loop as loop

    return loop.parser().parse_args(["run", "--run-dir", "r", "--generations", "8", *_flags(w_wdl)])


def test_flags_reach_the_loop_settings():
    t = _parsed()  # the namespace collect_settings / train_settings read
    assert (t.sims, t.fast_sims, t.full_prob, t.topk, t.c_scale, t.c_visit) == (100, 16, 0.25, 16, 1.0, 50.0)
    assert t.no_tree_reuse
    assert t.search_heads_only
    assert t.no_eval
    assert (t.temp_start, t.temp_floor, t.root_noise, t.root_noise_after) == (0.0, 0.0, 1.0, 1.0)
    assert (t.repetition_draw, t.draw_rule, t.max_plies) == ("in_tree_twofold", "threefold", 450)
    assert (t.resign_threshold, t.resign_playthrough) == (-0.9, 0.1)
    assert (t.optimizer, t.optimizer_hparams_source, t.lr, t.lr_schedule) == ("aurora", "init-checkpoint", 9e-6, "flat")
    assert (t.optimizer_state, t.init_optimizer_state, t.warmup_steps, t.grad_clip) == ("continue", "fresh", 0, "zclip")
    assert (t.presentations, t.batch_size, t.w_wdl, t.value_head_lr_mult) == (2, 512, 0.25, 0.5)
    assert (t.value_game_weighting, t.weight_average, t.weight_average_decay) == ("sqrt", "ema", 0.996)
    assert (t.mirror_rule, t.value_outcome_weight, t.value_search_weight) == ("no_castling_rights", 1.0, 0.0)
    assert (t.collect_procs, t.concurrency, t.games, t.init_checkpoint) == (3, 128, 3840, "sl.pt")
    assert _parsed(w_wdl="0.1").w_wdl == 0.1


def test_flags_build_valid_settings_objects(monkeypatch):
    from chess_anti_engine.simple_rl.collect import validate_settings
    from scripts import simple_rl_loop as loop

    a = _parsed()
    cs = loop.collect_settings(a)
    validate_settings(cs)
    assert cs.search_heads_only
    assert (cs.tree_reuse, cs.c_scale, cs.resign_threshold) == (False, 1.0, -0.9)
    # The init-checkpoint hparam fill reads the SL base (the CPU rehearsal covers it); everything else validates.
    monkeypatch.setattr(loop, "resolve_optimizer_hparams", lambda settings, _ckpt: settings)
    ts = loop.train_settings(a, Path("r"))
    assert (ts.lr, ts.lr_floor, ts.value_head_lr_mult, ts.value_game_weighting) == (9e-6, None, 0.5, "sqrt")
    assert (ts.weight_average, ts.weight_average_decay, ts.optimizer, ts.grad_clip) == ("ema", 0.996, "aurora", "zclip")


def test_w_wdl_is_one_of_two_values():
    with pytest.raises(ValueError, match="w_wdl must be one of"):
        _flags("0.5")


def _bench(procs, conc, gph, peak, rc=0):
    return {"procs": procs, "concurrency": conc, "rc": rc, "peak_mib": peak, "games_per_hour": gph}


def test_choose_shape_rule():
    r = [_bench(3, 128, 8000.0, 22000), _bench(4, 96, 8100.0, 25000), _bench(4, 128, 9000.0, 29500)]
    assert s.choose_shape(r)["shape"] == [3, 128]  # 4x128 over the ceiling; 4x96 within 3 % -> fewer procs
    r[1]["games_per_hour"] = 9000.0
    assert s.choose_shape(r)["shape"] == [4, 96]
    assert s.choose_shape([_bench(3, 128, 8000.0, None), _bench(4, 96, 9e3, 2e4, rc=1)])["shape"] is None
    assert s.choose_shape([_bench(3, 128, None, 20000)])["shape"] is None


def test_final_verdict_rule():
    assert s.final_verdict(20.0, 0.1, 40.0) == "WORKS"
    assert s.final_verdict(25.0, -0.1, 50.0) == "UNCLEAR"
    assert s.final_verdict(19.9, 5.0, 35.0) == "UNCLEAR"
    assert s.final_verdict(5.0, -5.0, 19.9) == "DROP"
    assert s.final_verdict(-10.0, -20.0, 0.0) == "DROP"


def test_wilson_matches_the_resign_module():
    from chess_anti_engine.selfplay.resign import wilson_interval

    for k, n in ((0, 0), (0, 10), (5, 304), (10, 10), (17, 900)):
        assert s.wilson_interval(k, n) == pytest.approx(wilson_interval(k, n))


def _rises(*vals):
    return [{"generation": i + 1, "rise": v} for i, v in enumerate(vals)]


def test_early_decision_rules():
    ok = {"hi": 5.0}
    fine = {"wilson95": [0.01, 0.04]}
    assert s.early_decision(ok, fine, _rises(0.01, 0.0, 0.03))["decision"] == "CONTINUE"
    assert s.early_decision({"hi": -0.1}, fine, _rises(0, 0, 0))["decision"] == "STOP"
    assert s.early_decision(ok, {"wilson95": [0.026, 0.05]}, _rises(0, 0, 0))["decision"] == "STOP"
    assert s.early_decision(ok, fine, _rises(0.051, 0, 0))["decision"] == "STOP"
    assert s.early_decision(ok, fine, _rises(0.021, 0, 0.021))["decision"] == "STOP"


def _write_gen(run: Path, g: int, *, wrong: int, played: int, before: float, after: float) -> None:
    c = run / f"gen_{g:04d}" / "collect"
    t = run / f"gen_{g:04d}" / "train"
    c.mkdir(parents=True)
    t.mkdir(parents=True)
    (c / "manifest.json").write_text(json.dumps({"stats": {"resign": {"played_out": played, "played_out_wrong": wrong}}}))
    (t / "manifest.json").write_text(json.dumps({"summary": {
        "heldout_before": {"value_nll": before, "rows": 100}, "heldout_after": {"value_nll": after, "rows": 100},
        "weight_average": {"sha256": f"ema{g}", "heldout_average": {"value_nll": after - 0.01}}}}))


def test_manifest_readers(tmp_path):
    for g in (1, 2, 3):
        _write_gen(tmp_path, g, wrong=g, played=100, before=0.7, after=0.7 + 0.01 * g)
    fr = s.false_resign(tmp_path, (1, 2, 3))
    assert (fr["wrong"], fr["played_out"]) == (6, 300)
    rises = s.value_rise(tmp_path, (1, 2, 3))
    assert [round(r["rise"], 6) for r in rises] == [0.01, 0.02, 0.03]
    assert s.ema_sha(tmp_path, 3) == "ema3"
    with pytest.raises(ValueError, match="is not sealed"):
        s.false_resign(tmp_path, (4,))


def test_openings_are_a_seeded_sample_not_the_first_rows(tmp_path):
    src = tmp_path / "eval.jsonl"
    rows = [{"line": f"startpos | m{i // 1000} x{i}"} for i in range(4000)]  # grouped by "first move"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = s.write_openings(src, tmp_path / "o")
    final = (tmp_path / "o" / "final.txt").read_text().splitlines()
    early = (tmp_path / "o" / "early.txt").read_text().splitlines()
    r64 = (tmp_path / "o" / "report64.txt").read_text().splitlines()
    assert (len(final), len(early), len(r64)) == (1000, 400, 400) == tuple(out["files"].values())
    assert not set(final) & set(early)
    assert r64 == final[:400]
    assert final != [r["line"] for r in rows[:1000]]
    assert len({line.split("|")[1].split()[0] for line in final}) == 4  # every first-move group is sampled
    again = s.write_openings(src, tmp_path / "o")  # idempotent
    assert again == out
    (tmp_path / "o" / "early.txt").write_text("x\n")
    with pytest.raises(ValueError, match="exists with other content"):
        s.write_openings(src, tmp_path / "o")


def _row(**kw):
    row = {"games": 800, "pairs": 400, "truncated": False, "candidate_sha256": "c", "reference_sha256": "r",
           "openings_sha256": "o", "sims_candidate": 64, "sims_reference": 64, "draw_rule": "threefold",
           "max_plies": 600, "on_max_plies": "draw", "max_plies_unresolved": 0, "syzygy_path": "a:b",
           "search_candidate": {"gumbel": {"c_scale": 0.1}}, "search_reference": {"gumbel": {"c_scale": 0.1}},
           "elo": 12.5, "elo_ci95": [-3.0, 28.0]}
    row.update(kw)
    return row


def test_match_result_checks_the_row(tmp_path):
    p = tmp_path / "results.jsonl"
    def read() -> dict:
        return s.match_result(p, games=800, candidate_sha="c", reference_sha="r", sims=64, openings_sha="o")

    p.write_text(json.dumps(_row()) + "\n")
    assert read()["lo"] == -3.0
    p.write_text(json.dumps(_row(max_plies_unresolved=8)) + "\n")  # 1 % of 800 games: scored draws, accepted
    assert read()["elo"] == 12.5
    for bad in ({"candidate_sha256": "x"}, {"games": 798}, {"truncated": True}, {"sims_reference": 256},
                {"search_reference": {"gumbel": {"c_scale": 1.0}}}, {"draw_rule": "claimable"},
                {"elo_ci95": [None, None]}, {"elo": None}, {"max_plies_unresolved": 9}, {"max_plies_unresolved": None}):
        p.write_text(json.dumps(_row(**bad)) + "\n")
        with pytest.raises(ValueError, match="not the registered match"):
            read()


def test_bench_collect_parses_the_same_flags():
    from scripts import simple_rl_loop as loop

    a = loop.parser().parse_args(["collect", "--run-dir", "b", "--generation", "1", *_flags()])
    assert (a.command, a.games, a.collect_procs, a.search_heads_only) == ("collect", 3840, 3, True)
