"""scripts/arena_seat_balanced_pool.py: seat-balanced pooling of two arena runs.

Synthetic arena rows and game logs, shaped like ``arena_standard.py``'s output,
check that a planted candidate-seat bonus cancels exactly, that a planted true
effect is recovered, and that every listed mismatch is refused. A last test
reproduces the banked same-net seat control when its files are present.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.eval.device_identity import identity_digest
from chess_anti_engine.eval.model_provenance import seat_files
from scripts import arena_seat_balanced_pool as pool_mod

CREATED = "2099-01-01T00:00:00"     # the runs "started" after the synthetic nets were written


def _nets(tmp: Path) -> tuple[str, str]:
    arm, base = tmp / "arm.pt", tmp / "base.pt"
    for f, data in ((arm, b"arm weights"), (base, b"base weights")):
        if not f.exists():
            f.write_bytes(data)
    return str(arm), str(base)
PENTA = dict(zip(pool_mod.PENTA_KEYS, pool_mod.PAIR_SCORE_BINS, strict=True))


def _search(tag: str) -> dict[str, Any]:
    return {"shape": "training", "gumbel": {"c_scale": 0.1, "tag": tag}}


def _settings(candidate: str, reference: str, pairs: int, over: dict[str, Any]) -> dict[str, Any]:
    """The game-log header settings (arena_standard.arena_game_log_settings)."""
    settings: dict[str, Any] = {
        "mode": "matched_sims", "candidate": candidate, "reference": reference, "games": 2 * pairs,
        "seed": 7, "openings": "eval.pgn", "openings_kind": "pgn", "opening_plies": 16,
        "sims_candidate": 64, "sims_reference": 64, "ms_per_move": None, "max_plies": 300,
        "temperature": 0.1, "gumbel_add_noise": False,
        "search_candidate": _search(candidate), "search_reference": _search(reference),
        "volatility_candidate": None, "uci_args": "", "syzygy": "tb", "syzygy_max_pieces": 6,
        "syzygy_protocol": "p1",
    }
    settings.update(over)
    return settings


def _row(label: str, *, pairs: int, scores: list[float], over: dict[str, Any]) -> dict[str, Any]:
    counts = Counter(scores)
    row: dict[str, Any] = {
        "label": label, "games": 2 * pairs, "pairs": pairs, "games_requested": 2 * pairs, "truncated": False,
        "game_log_fingerprint": f"fp_{label}", "game_log_agrees": True,
        "config_hash": "abc", "config_name": "pbt2_small.yaml", "git_sha": "deadbeef", "compile": "off",
        "eval_hoist": "4096", "eval_max_batch": 4096, "eval_max_batch_realised": 4096,
        "max_concurrent_games": 128, "arena_pool_size": 128, "eval_cuda_graphs": None, "device": "cuda",
        "eval_leaf_cap_bound": False, "buffer_full_flushes": 0,
        "pentanomial": {k: counts.get(b, 0) for k, b in PENTA.items()},
        "elo": None, "elo_ci95": [None, None],
    }
    row.update(over)
    return row


def _write_run(tmp: Path, label: str, *, candidate: str, reference: str, openings: list[str],
               game_scores: list[tuple[float, float]], row_over: dict[str, Any] | None = None,
               settings_over: dict[str, Any] | None = None, created: str = CREATED,
               drop_game: tuple[int, int] | None = None,
               game_over: dict[tuple[int, int], dict[str, Any]] | None = None) -> tuple[Path, Path]:
    """One arena run: game_scores[p] = the candidate's two game scores of pair p. Returns (games, results).
    A row with a ``device_identity`` tags every game with its digest, as the arena does; ``game_over``
    overrides fields of single games."""
    ident = (row_over or {}).get("device_identity")
    tag = {"device_identity_sha256": identity_digest(ident)} if isinstance(ident, dict) else {}
    log = tmp / f"{label}.games.jsonl"
    header = {"kind": "header", "fingerprint": f"fp_{label}", "created": created,
              "settings": _settings(candidate, reference, len(openings), settings_over or {})}
    lines = [json.dumps(header)]
    for p, (fen, (s0, s1)) in enumerate(zip(openings, game_scores, strict=True)):
        for half, s in ((0, s0), (1, s1)):
            if (p, half) == drop_game:
                continue
            lines.append(json.dumps({"kind": "game", "pair_id": p, "half": half, "opening_fen": fen,
                                     "opening_uci": ["e2e4"], "score_candidate": s, "a_is_white": half == 0,
                                     **tag, **(game_over or {}).get((p, half), {})}))
    log.write_text("\n".join(lines) + "\n")
    # What the current arena banks in every result row (arena_standard.arena_provenance).
    cand_files, ref_files = seat_files(candidate), seat_files(reference)
    banked = {"candidate_sha256": cand_files[0]["sha256"], "reference_sha256": ref_files[0]["sha256"],
              "candidate_files": cand_files, "reference_files": ref_files, "openings_sha256": "eval-sha",
              "game_log_provenance": "this_run"}
    row = _row(label, pairs=len(openings), scores=[a + b for a, b in game_scores],
               over={**banked, **(row_over or {})})
    res = tmp / f"{label}.results.jsonl"
    res.write_text(json.dumps({"label": "someone_else", "game_log_fingerprint": "fp_x"}) + "\n"
                   + json.dumps(row) + "\n")
    return log, res


def _split(excess: float) -> tuple[float, float]:
    """Two game scores whose pair excess over 0.5 is ``excess`` (a multiple of 0.25)."""
    total = 2 * (excess + 0.5)
    return {0.0: (0.0, 0.0), 0.5: (0.5, 0.0), 1.0: (0.5, 0.5), 1.5: (1.0, 0.5), 2.0: (1.0, 1.0)}[total]


def _pair(tmp: Path, a_excess: list[float], b_excess: list[float], *, openings: list[str] | None = None,
          b_openings: list[str] | None = None, b_over: dict[str, Any] | None = None,
          a_over: dict[str, Any] | None = None,
          b_settings: dict[str, Any] | None = None, drop_b: tuple[int, int] | None = None,
          a_settings: dict[str, Any] | None = None,
          rule: str | None = None, allow_legacy: bool = False, arm: str | None = None,
          created: str = CREATED) -> dict[str, Any]:
    """Run A (arm candidate) with per-pair candidate excess a_excess, run B (base candidate) with b_excess."""
    arm_path, base_path = _nets(tmp)
    openings = openings or [f"fen{i}" for i in range(len(a_excess))]
    a_log, a_res = _write_run(tmp, "A", candidate=arm_path, reference=base_path, openings=openings,
                              game_scores=[_split(x) for x in a_excess], row_over=a_over,
                              settings_over=a_settings, created=created)
    b_log, b_res = _write_run(tmp, "B", candidate=base_path, reference=arm_path, openings=b_openings or openings,
                              game_scores=[_split(x) for x in b_excess], row_over=b_over,
                              settings_over=b_settings, drop_game=drop_b, created=created)
    return pool_mod.run(a_log, b_log, a_res, b_res, arm=arm or arm_path, allow_legacy=allow_legacy, rule=rule)


def test_a_planted_seat_bonus_cancels_exactly(tmp_path: Path) -> None:
    rng = random.Random(3)
    effect = [rng.choice((-0.25, 0.0, 0.25)) for _ in range(60)]
    delta = 0.25
    # candidate excess = effect + delta (arm in A); = -effect + delta (base in B)
    with_bonus = _pair(tmp_path, [e + delta for e in effect], [-e + delta for e in effect])["result"]
    (tmp_path / "nobonus").mkdir()
    without = _pair(tmp_path / "nobonus", effect, [-e for e in effect])["result"]
    mean_effect = sum(effect) / len(effect)
    assert with_bonus["pooled"]["excess"] == pytest.approx(mean_effect, abs=1e-15)
    assert with_bonus["pooled"]["excess"] == without["pooled"]["excess"]
    assert with_bonus["pooled"]["se"] == without["pooled"]["se"]
    assert with_bonus["seat_offset"]["excess"] == pytest.approx(delta, abs=1e-15)
    assert with_bonus["seat_offset"]["interval_status"] == "unavailable_zero_empirical_variance"
    assert without["seat_offset"]["excess"] == pytest.approx(0.0, abs=1e-15)
    # each orientation alone carries the bonus
    assert with_bonus["arm_as_candidate"]["excess"] == pytest.approx(mean_effect + delta)
    assert with_bonus["arm_as_reference"]["excess"] == pytest.approx(mean_effect - delta)


def _sample_game(rng: random.Random, mean_excess: float) -> float:
    p_win = 0.3 + mean_excess                       # P(1) = 0.3 + mu, P(0.5) = 0.4, P(0) = 0.3 - mu
    u = rng.random()
    return 1.0 if u < p_win else (0.5 if u < p_win + 0.4 else 0.0)


def test_a_planted_true_effect_is_recovered(tmp_path: Path) -> None:
    rng = random.Random(11)
    eps, delta, n = 0.05, 0.03, 3000
    openings = [f"fen{i}" for i in range(n)]
    a_games = [(_sample_game(rng, eps + delta), _sample_game(rng, eps + delta)) for _ in range(n)]
    b_games = [(_sample_game(rng, -eps + delta), _sample_game(rng, -eps + delta)) for _ in range(n)]
    arm, base = _nets(tmp_path)
    a_log, a_res = _write_run(tmp_path, "A", candidate=arm, reference=base, openings=openings, game_scores=a_games)
    b_log, b_res = _write_run(tmp_path, "B", candidate=base, reference=arm, openings=openings, game_scores=b_games)
    r = pool_mod.run(a_log, b_log, a_res, b_res, arm=arm, rule="lb-gt-zero")
    pooled, seat = r["result"]["pooled"], r["result"]["seat_offset"]
    assert abs(pooled["excess"] - eps) < 3 * pooled["se"]
    assert abs(seat["excess"] - delta) < 3 * seat["se"]
    lo, hi = pooled["elo_ci95"]
    assert lo < pool_mod._elo(eps) < hi
    assert r["verdict"] == "success"
    assert r["result"]["n_clusters"] == n
    assert abs(r["result"]["ab_correlation"]) < 0.1     # independent synthetic runs
    # the interval is the arena convention: the ends of x +/- 1.96 SE through the Elo map
    assert lo == pytest.approx(pool_mod._elo(pooled["excess"] - 1.96 * pooled["se"]))


def test_verdict_reads_kill_and_unread() -> None:
    assert pool_mod.verdict({"excess_ci": [-0.04, -0.003]}, "lb-gt-zero") == "kill"
    assert pool_mod.verdict({"excess_ci": [-0.004, 0.013]}, "lb-gt-zero") == "unread"
    assert pool_mod.verdict({"excess_ci": [None, None]}, "lb-gt-zero") == "unread"
    assert pool_mod.verdict({"excess_ci": [0.001, 0.013]}, "lb-gt-zero") == "success"


def test_verdict_at_exact_zero_bounds_is_unread() -> None:
    """Strict inequalities: a bound exactly at 0 neither passes nor kills."""
    assert pool_mod.verdict({"excess_ci": [0.0, 0.02]}, "lb-gt-zero") == "unread"
    assert pool_mod.verdict({"excess_ci": [-0.02, 0.0]}, "lb-gt-zero") == "unread"
    assert pool_mod.verdict({"excess_ci": [1e-12, 0.02]}, "lb-gt-zero") == "success"
    assert pool_mod.verdict({"excess_ci": [-0.02, -1e-12]}, "lb-gt-zero") == "kill"


def test_verdict_is_decided_on_the_excess_scale_at_extreme_scores() -> None:
    """At an upper end past a score of 1 the Elo end is undefined; the result is still clear."""
    assert pool_mod.interval([0.45, 0.5, 0.5, 0.5])["elo_ci95"][1] is None
    assert pool_mod.verdict(pool_mod.interval([0.45, 0.5, 0.5, 0.5]), "lb-gt-zero") == "success"
    assert pool_mod.verdict(pool_mod.interval([-0.45, -0.5, -0.5, -0.5]), "lb-gt-zero") == "kill"


def test_repeated_openings_form_one_cluster(tmp_path: Path) -> None:
    openings = ["x", "x", "y", "z"]
    r = _pair(tmp_path, [0.25, -0.25, 0.25, 0.0], [0.0, 0.0, -0.25, 0.0], openings=openings)["result"]
    assert r["n_clusters"] == 3
    assert r["openings_repeated_within_run"] == 1
    # x: e_A = 0, e_B = 0 -> d 0; y: e_A .25, e_B .25 -> .25; z: 0
    assert r["pooled"]["excess"] == pytest.approx(0.25 / 3)


def test_different_openings_are_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25, 0.0]
    with pytest.raises(SystemExit, match="different openings"):
        _pair(tmp_path, ex, ex, b_openings=["fen0", "fen1", "fen2", "other"])


def test_the_same_openings_in_another_order_are_refused(tmp_path: Path) -> None:
    """The index -> opening maps must be identical, not merely the same set."""
    ex = [0.0, 0.25, -0.25, 0.0]
    with pytest.raises(SystemExit, match="index -> opening maps differ at 2 of 4"):
        _pair(tmp_path, ex, ex, b_openings=["fen1", "fen0", "fen2", "fen3"])


@pytest.mark.parametrize(("field", "value"), [("temperature", 0.5), ("seed", 8), ("max_plies", 450),
                                              ("syzygy", "other"), ("openings", "other.pgn")])
def test_mismatched_header_settings_are_refused(tmp_path: Path, field: str, value: Any) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match=f"not a seat-balanced pair.*settings.{field}"):
        _pair(tmp_path, ex, ex, b_settings={field: value})


def test_the_draw_rule_is_reported_and_mixed_rules_are_refused(tmp_path: Path) -> None:
    # #1604: a log/row without draw_rule predates it (claimable).
    ex = [0.0, 0.25, -0.25]
    assert _pair(tmp_path, ex, ex)["draw_rule"] == "claimable"
    new = {"draw_rule": "threefold"}
    (tmp_path / "t").mkdir()
    rep = _pair(tmp_path / "t", ex, ex, a_over=new, b_over=new, a_settings=new, b_settings=new)
    assert rep["draw_rule"] == "threefold"
    assert "draw rule: threefold" in pool_mod.summary_text(rep)
    (tmp_path / "h").mkdir()
    with pytest.raises(SystemExit, match=r"settings\.draw_rule"):        # headers differ
        _pair(tmp_path / "h", ex, ex, a_over=new, b_over=new, a_settings=new)
    (tmp_path / "r").mkdir()
    with pytest.raises(SystemExit, match="different draw rules"):     # a row disagrees with its log
        _pair(tmp_path / "r", ex, ex, a_over=new, a_settings=new, b_settings=new)


@pytest.mark.parametrize(("field", "value"), [("config_hash", "zzz"), ("eval_max_batch_realised", 2048),
                                              ("git_sha", "cafe"), ("max_concurrent_games", 64)])
def test_mismatched_row_fields_are_refused(tmp_path: Path, field: str, value: Any) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match=f"not a seat-balanced pair.*{field}"):
        _pair(tmp_path, ex, ex, b_over={field: value})


def test_a_seat_setting_that_does_not_follow_the_arm_is_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match=r"settings\.sims_candidate in A != settings\.sims_reference in B"):
        _pair(tmp_path, ex, ex, b_settings={"sims_reference": 128})


def test_unswapped_seats_are_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    arm, base = _nets(tmp_path)
    with pytest.raises(SystemExit, match="seats are not swapped"):
        _pair(tmp_path, ex, ex, b_settings={"candidate": arm, "reference": base})


def test_runs_in_the_wrong_order_are_refused_by_arm(tmp_path: Path) -> None:
    """Passing the base as --arm (or A and B swapped) must not report the base as the arm."""
    ex = [0.0, 0.25, -0.25]
    _, base = _nets(tmp_path)
    with pytest.raises(SystemExit, match="is not run A's candidate"):
        _pair(tmp_path, ex, ex, arm=base)


def test_provenance_records_input_and_net_sha256(tmp_path: Path) -> None:
    import hashlib
    r = _pair(tmp_path, [0.0, 0.25, -0.25], [0.0, 0.25, -0.25])
    arm = r["nets"]["arm"][0]
    assert arm["sha256"] == hashlib.sha256(b"arm weights").hexdigest()
    assert r["nets"]["base"][0]["sha256"] == hashlib.sha256(b"base weights").hexdigest()
    assert r["input_sha256"]["a_games"] == hashlib.sha256((tmp_path / "A.games.jsonl").read_bytes()).hexdigest()
    assert set(r["input_sha256"]) == {"a_games", "b_games", "a_result", "b_result"}
    assert r["net_check"] == "row_sha256"


def test_a_hybrid_spec_records_every_file_it_names(tmp_path: Path) -> None:
    arm, _ = _nets(tmp_path)
    value = tmp_path / "value.pt"
    value.write_bytes(b"value weights")
    spec = tmp_path / "arm.hybrid.json"
    spec.write_text(json.dumps({"policy": arm, "value": str(value), "mutate": None}))
    files = [f["path"] for f in pool_mod.pool_time_files("arm", str(spec))]
    assert files == [str(spec), arm, str(value)]


def test_row_sha256s_that_are_not_swapped_are_refused(tmp_path: Path) -> None:
    """B's row claims the ARM as its candidate: the seats were not actually swapped."""
    ex = [0.0, 0.25, -0.25]
    _nets(tmp_path)
    arm_sha = seat_files(str(tmp_path / "arm.pt"))[0]["sha256"]
    base_sha = seat_files(str(tmp_path / "base.pt"))[0]["sha256"]
    with pytest.raises(SystemExit, match="seat sha256s are not swapped"):
        _pair(tmp_path, ex, ex, b_over={"candidate_sha256": arm_sha, "reference_sha256": base_sha})


def test_a_net_rewritten_after_it_was_played_is_refused(tmp_path: Path) -> None:
    """Row sha256 != pool-time sha256: the file under the same path is no longer what was played."""
    ex = [0.0, 0.25, -0.25]
    _pair(tmp_path, ex, ex)
    (tmp_path / "arm.pt").write_bytes(b"arm weights, retrained")
    with pytest.raises(SystemExit, match="changed after it was played"):
        pool_mod.run(tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl", tmp_path / "A.results.jsonl",
                     tmp_path / "B.results.jsonl", arm=str(tmp_path / "arm.pt"))


def test_different_openings_sha256_are_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="openings_sha256"):
        _pair(tmp_path, ex, ex, b_over={"openings_sha256": "other-book"})


def test_with_row_sha256s_the_mtime_heuristic_is_not_used(tmp_path: Path) -> None:
    """A net touched after the run (mtime later than 'created') but byte-identical is fine."""
    ex = [0.0, 0.25, -0.25]
    r = _pair(tmp_path, ex, ex, created="2000-01-01T00:00:00")
    assert r["net_check"] == "row_sha256"


@pytest.mark.parametrize("prov", ["absent", None])
def test_a_row_whose_log_was_never_sha_checked_is_refused(tmp_path: Path, prov: str | None) -> None:
    """``absent`` = a pre-provenance log resumed; its earlier games were played under unchecked bytes."""
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="run B game_log_provenance is"):
        _pair(tmp_path, ex, ex, b_over={"game_log_provenance": prov})


def test_a_recorded_log_provenance_is_accepted(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    assert _pair(tmp_path, ex, ex, b_over={"game_log_provenance": "recorded"})["net_check"] == "row_sha256"


def test_a_null_openings_sha256_is_refused_even_when_both_are_null(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="run A openings_sha256 is null"):
        _pair(tmp_path, ex, ex, a_over={"openings_sha256": None}, b_over={"openings_sha256": None})


@pytest.mark.parametrize("allow_legacy", [False, True])
def test_a_mixed_pair_is_refused_even_under_the_legacy_waiver(tmp_path: Path, allow_legacy: bool) -> None:
    """One row with shas, one without: legacy mode is for two legacy rows, never a half-checked pair."""
    ex = [0.0, 0.25, -0.25]
    strip: dict[str, Any] = dict.fromkeys(("candidate_sha256", "reference_sha256"))
    with pytest.raises(SystemExit, match="mixed pair: run A banks seat sha256s and run B does not"):
        _pair(tmp_path, ex, ex, b_over=strip, allow_legacy=allow_legacy)


def test_legacy_rows_without_sha256_are_refused_without_the_waiver(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    strip: dict[str, Any] = dict.fromkeys(("candidate_sha256", "reference_sha256"))
    with pytest.raises(SystemExit, match="carry no candidate_sha256"):
        _pair(tmp_path, ex, ex, a_over=strip, b_over=strip)


def test_a_net_modified_after_the_runs_started_is_refused_on_legacy_rows(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    strip: dict[str, Any] = dict.fromkeys(("candidate_sha256", "reference_sha256"))
    with pytest.raises(SystemExit, match="modified after the earlier run started"):
        _pair(tmp_path, ex, ex, a_over=strip, b_over=strip, allow_legacy=True, created="2000-01-01T00:00:00")
    (tmp_path / "later").mkdir()
    r = _pair(tmp_path / "later", ex, ex, a_over=strip, b_over=strip, allow_legacy=True)
    assert r["net_check"] == "legacy_mtime"
    assert any("mtime heuristic" in n for n in r["notes"])


def test_run_start_parses_a_utc_suffix() -> None:
    assert pool_mod.run_start({"created": "2026-11-20T10:00:00Z"}, "A") == pytest.approx(
        pool_mod.run_start({"created": "2026-11-20T10:00:00+00:00"}, "A"))
    with pytest.raises(SystemExit, match="no parseable 'created'"):
        pool_mod.run_start({"created": "yesterday"}, "A")


def test_a_missing_net_is_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    _pair(tmp_path, ex, ex)
    (tmp_path / "base.pt").unlink()
    with pytest.raises(SystemExit, match="no checkpoint file"):
        pool_mod.run(tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl", tmp_path / "A.results.jsonl",
                     tmp_path / "B.results.jsonl", arm=str(tmp_path / "arm.pt"))


def test_a_resumed_runs_complete_row_is_chosen(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    _pair(tmp_path, ex, ex)
    res = tmp_path / "B.results.jsonl"
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    partial = {**rows[-1], "games": 2, "truncated": True}
    res.write_text("\n".join(json.dumps(r) for r in [partial, *rows]) + "\n")
    args = (tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl", tmp_path / "A.results.jsonl", res)
    r = pool_mod.run(*args, arm=str(tmp_path / "arm.pt"))
    assert r["result"]["n_clusters"] == 3
    res.write_text("\n".join(json.dumps(r) for r in [rows[-1], *rows]) + "\n")   # two complete rows
    with pytest.raises(SystemExit, match="found 2"):
        pool_mod.run(*args, arm=str(tmp_path / "arm.pt"))


def test_a_volatility_override_is_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="volatility_candidate"):
        _pair(tmp_path, ex, ex, b_settings={"volatility_candidate": {"anchor": 0.1}})


@pytest.mark.parametrize(("over", "match"), [
    ({"games": 4}, "games 4 != games_requested 6"),
    ({"truncated": True}, "truncated"),
    ({"game_log_agrees": False}, "game_log_agrees"),
    ({"buffer_full_flushes": 3}, "buffer_full_flushes 3"),
    ({"eval_max_batch_realised": None}, "eval_max_batch_realised is null"),
    ({"eval_leaf_cap_bound": True}, "eval_leaf_cap_bound"),
    ({"game_log_fingerprint": "other"}, "result row with game_log_fingerprint 'fp_B', found 0"),
    ({"pentanomial": {"WW": 3, "WD_DW": 0, "DD_WL": 0, "LD_DL": 0, "LL": 0}}, "pentanomial"),
])
def test_incomplete_or_unverifiable_runs_are_refused(tmp_path: Path, over: dict[str, Any], match: str) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match=match):
        _pair(tmp_path, ex, ex, b_over=over)


def test_a_header_game_count_that_differs_from_the_row_is_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="log header games 8 != games_requested 6"):
        _pair(tmp_path, ex, ex, b_settings={"games": 8})


def test_a_missing_game_is_refused(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    with pytest.raises(SystemExit, match="missing from the log"):
        _pair(tmp_path, ex, ex, drop_b=(1, 1))


def test_legacy_rows_need_the_explicit_waiver(tmp_path: Path) -> None:
    ex = [0.0, 0.25, -0.25]
    legacy_a, legacy_b = _legacy(tmp_path, ex)
    logs = (tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl")
    arm = str(tmp_path / "arm.pt")
    with pytest.raises(SystemExit, match="buffer_full_flushes absent"):
        pool_mod.run(*logs, legacy_a, legacy_b, arm=arm)
    r = pool_mod.run(*logs, legacy_a, legacy_b, arm=arm, allow_legacy=True)
    assert any("waived" in n for n in r["notes"])


def _legacy(tmp: Path, ex: list[float]) -> tuple[Path, Path]:
    _pair(tmp, ex, ex)
    out = []
    for label in ("A", "B"):
        res = tmp / f"{label}.results.jsonl"
        rows = [json.loads(line) for line in res.read_text().splitlines()]
        for r in rows:
            for k in ("buffer_full_flushes", "eval_max_batch_realised", "candidate_sha256", "reference_sha256",
                      "candidate_files", "reference_files", "openings_sha256", "game_log_provenance"):
                r.pop(k, None)
        res.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        out.append(res)
    return out[0], out[1]


def test_the_cli_writes_json_and_a_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _pair(tmp_path, [0.25] * 4 + [0.0], [0.25] * 4 + [0.0])
    out = tmp_path / "pooled.json"
    assert pool_mod.main(["--arm", str(tmp_path / "arm.pt"), "--a-games", str(tmp_path / "A.games.jsonl"),
                          "--b-games", str(tmp_path / "B.games.jsonl"),
                          "--a-result", str(tmp_path / "A.results.jsonl"),
                          "--b-result", str(tmp_path / "B.results.jsonl"),
                          "--verdict-rule", "lb-gt-zero", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["verdict"] in {"success", "kill", "unread"}
    for key in ("excess", "se", "elo", "elo_ci95", "n_clusters"):
        assert key in report["result"]["pooled"]
    assert "ab_correlation" in report["result"]
    assert "seat_offset" in report["result"]
    assert "VERDICT (lb-gt-zero)" in capsys.readouterr().out


def test_z_widens_the_interval_the_verdict_reads_and_is_recorded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """t = 2.12 on the pooled excess: a success at z 1.96, unread at the 97.5% z 2.2414."""
    effect = [0.25] * 3 + [0.0] * 4                    # mean / SE = 2.1213
    _pair(tmp_path, effect, [-e for e in effect])
    args = ["--arm", str(tmp_path / "arm.pt"), "--a-games", str(tmp_path / "A.games.jsonl"),
            "--b-games", str(tmp_path / "B.games.jsonl"), "--a-result", str(tmp_path / "A.results.jsonl"),
            "--b-result", str(tmp_path / "B.results.jsonl"), "--verdict-rule", "lb-gt-zero"]
    reports = {}
    for z in ("1.96", "2.2414"):
        out = tmp_path / f"z{z}.json"
        assert pool_mod.main([*args, "--z", z, "--out", str(out)]) == 0
        reports[z] = json.loads(out.read_text())
    default, wide = reports["1.96"], reports["2.2414"]
    assert default["verdict"] == "success"
    assert wide["verdict"] == "unread"
    assert wide["z"] == 2.2414
    assert wide["coverage"] == pytest.approx(0.975, abs=1e-4)
    pooled = wide["result"]["pooled"]
    m, se = pooled["excess"], pooled["se"]
    assert pooled["excess_ci"] == pytest.approx([m - 2.2414 * se, m + 2.2414 * se])
    assert pooled["excess_ci95"] == default["result"]["pooled"]["excess_ci95"], "the 95% interval stays at 1.96"
    assert "z 2.2414 = 97.50% two-sided" in capsys.readouterr().out


@pytest.mark.parametrize("z", [0.0, -1.0, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_z_is_refused(tmp_path: Path, z: float) -> None:
    effect = [0.25] * 3 + [0.0] * 4
    _pair(tmp_path, effect, [-e for e in effect])
    with pytest.raises(SystemExit, match="--z must be a finite positive number"):
        pool_mod.run(tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl", tmp_path / "A.results.jsonl",
                     tmp_path / "B.results.jsonl", arm=str(tmp_path / "arm.pt"), z=z)


# ---------------------------------------------------------------------------
# Reproduction on the banked same-net seat control (skipped where it is absent)
# ---------------------------------------------------------------------------

BANK = Path(os.environ.get("CAE_HEADSWAP_BANK",
                           Path.home() / "chess-artifacts" / "operations" / "rl-claude-20261119" / "headswap"))


@pytest.mark.skipif(not (BANK / "results" / "S_swap_bb_800.jsonl").is_file(), reason="banked seat control absent")
def test_banked_seat_control_reproduction(tmp_path: Path) -> None:
    """D_hybrid_bb_400 (hybrid base net as candidate) against S_swap_bb_800 (as reference), same seed.

    S played 400 pairs, D 200; S's pairs 0-199 are D's openings, so S is cut to those
    (a different openings set is refused, as it should be). Both seats hold the same
    net, so the pooled effect should be near 0 and the seat offset is D's and S's
    candidate-seat excess averaged over the 200 shared openings.
    """
    d_res, s_res = BANK / "results" / "D_hybrid_bb_400.jsonl", BANK / "results" / "S_swap_bb_800.jsonl"
    d_log = next((BANK / "arena_games").glob("D_hybrid_bb_400.*.games.jsonl"))
    s_log = next((BANK / "arena_games").glob("S_swap_bb_800.*.games.jsonl"))
    header_d, _ = pool_mod.load_games(d_log)
    arm = header_d["settings"]["candidate"]
    with pytest.raises(SystemExit, match="not a seat-balanced pair"):  # uncut: 400 vs 800 games
        pool_mod.run(d_log, s_log, d_res, s_res, arm=arm, allow_legacy=True)
    header, games = pool_mod.load_games(s_log)
    s_row = pool_mod.load_row(s_res, header["fingerprint"], None)
    keep = {k: v for k, v in games.items() if k[0] < 200}
    header = {**header, "settings": {**header["settings"], "games": 400}}
    cut_log = tmp_path / "S_cut.games.jsonl"
    cut_log.write_text("\n".join(json.dumps(x) for x in [header, *keep.values()]) + "\n")
    counts = Counter(keep[(p, 0)]["score_candidate"] + keep[(p, 1)]["score_candidate"] for p in range(200))
    s_row.update(games=400, pairs=200, games_requested=400,
                 pentanomial={k: counts.get(b, 0) for k, b in PENTA.items()})
    cut_res = tmp_path / "S_cut.results.jsonl"
    cut_res.write_text(json.dumps(s_row) + "\n")
    r = pool_mod.run(d_log, cut_log, d_res, cut_res, arm=arm, allow_legacy=True)
    res = r["result"]
    assert res["n_clusters"] == 200
    assert res["openings_repeated_within_run"] == 0
    assert res["arm_as_candidate"]["elo"] == pytest.approx(22.62, abs=0.01)   # D's own row elo
    assert res["pooled"]["excess"] == pytest.approx(PINNED_POOLED, abs=1e-9)
    assert res["seat_offset"]["excess"] == pytest.approx(PINNED_SEAT, abs=1e-9)
    # Same net in both seats: the pooled effect is noise around 0, and the seat offset
    # is the candidate seat's excess over these 200 openings (D +0.0325, S's first 200
    # pairs +0.0125), not the banked 998-pair pool across four samples (+6.4).
    assert res["pooled"]["elo_ci95"][0] < 0.0 < res["pooled"]["elo_ci95"][1]
    assert sum("waived" in n for n in r["notes"]) == 4
    assert [e["sha256"] for e in r["nets"]["base"]] == [A39_SHA256]     # the SL base banked as a39.pt
    assert [e["sha256"] for e in r["nets"]["arm"][1:]] == [A39_SHA256]  # the hybrid spec names a39 once


A39_SHA256 = "a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0"
PINNED_POOLED = 0.01      # (0.0325 + (-0.0125)) / 2: +6.9 Elo [-9.0, +23.0]
PINNED_SEAT = 0.0225      # (0.0325 - (-0.0125)) / 2: +15.6 Elo [-1.5, +32.9]


def _value_block(path: Path, recal: list[float] | None = None) -> dict[str, Any]:
    return {"value_from": {"path": str(path), "sha256": seat_files(str(path))[0]["sha256"], "files": []},
            "recal": recal}


def test_a_hybrid_arm_pools_only_as_the_same_hybrid_with_its_value_file_unchanged(tmp_path: Path) -> None:
    """Review of #1457: a hybrid seat's value-from file is re-hashed at pool time and the two runs'
    value blocks must match (A's candidate_value is B's reference_value)."""
    ex = [0.0, 0.25, -0.25]
    value = tmp_path / "value.pt"
    value.write_bytes(b"value weights")
    block = _value_block(value, [0.5, -0.5])
    r = _pair(tmp_path, ex, ex, a_over={"candidate_value": block}, b_over={"reference_value": block})
    assert r["nets"]["value_from"][0]["sha256"] == block["value_from"]["sha256"]
    with pytest.raises(SystemExit, match="value differs between runs"):     # B played the plain arm
        _pair(tmp_path, ex, ex, a_over={"candidate_value": block})
    with pytest.raises(SystemExit, match="value differs between runs"):     # another recalibration
        _pair(tmp_path, ex, ex, a_over={"candidate_value": block},
              b_over={"reference_value": _value_block(value, [0.5, -0.4])})
    _pair(tmp_path, ex, ex, a_over={"candidate_value": block}, b_over={"reference_value": block})
    value.write_bytes(b"value weights, retrained")                           # same path, other bytes
    with pytest.raises(SystemExit, match=r"value-from .* changed after it was played"):
        pool_mod.run(tmp_path / "A.games.jsonl", tmp_path / "B.games.jsonl", tmp_path / "A.results.jsonl",
                     tmp_path / "B.results.jsonl", arm=str(tmp_path / "arm.pt"))


# ---------------------------------------------------------------------------
# looks: a group-sequential match pooled across several A/B run pairs
# ---------------------------------------------------------------------------

def _look(tmp: Path, k: int, a_excess: list[float], b_excess: list[float], openings: list[str], *,
          seed: int | None = None, settings: dict[str, Any] | None = None,
          row: dict[str, Any] | None = None) -> tuple[Path, Path, Path, Path]:
    """One look: runs A and B, seat-balanced; ``settings`` / ``row`` change BOTH runs (a valid A/B pair)."""
    arm_path, base_path = _nets(tmp)
    s = {"seed": 100 + k if seed is None else seed, **(settings or {})}
    a_log, a_res = _write_run(tmp, f"L{k}A", candidate=arm_path, reference=base_path, openings=openings,
                              game_scores=[_split(x) for x in a_excess], settings_over=s, row_over=row)
    b_log, b_res = _write_run(tmp, f"L{k}B", candidate=base_path, reference=arm_path, openings=openings,
                              game_scores=[_split(x) for x in b_excess], settings_over=s, row_over=row)
    return a_log, b_log, a_res, b_res


def test_looks_pool_to_the_single_run_over_all_their_pairs(tmp_path: Path) -> None:
    rng = random.Random(11)
    a = [rng.choice((-0.25, 0.0, 0.25, 0.5)) for _ in range(30)]
    b = [rng.choice((-0.25, 0.0, 0.25)) for _ in range(30)]
    fens = [f"fen{i}" for i in range(30)]
    arm = str(tmp_path / "arm.pt")
    looks = [_look(tmp_path, 1, a[:10], b[:10], fens[:10]), _look(tmp_path, 2, a[10:], b[10:], fens[10:])]
    rep = pool_mod.run_looks(looks, arm=arm)
    (tmp_path / "one").mkdir()
    whole = _pair(tmp_path / "one", a, b, openings=fens)
    assert rep["result"]["pooled"]["excess"] == pytest.approx(whole["result"]["pooled"]["excess"], abs=1e-15)
    assert rep["result"]["pooled"]["se"] == pytest.approx(whole["result"]["pooled"]["se"], abs=1e-15)
    assert rep["result"]["n_clusters"] == 30
    assert rep["result"]["pairs_per_run"] == 30
    assert rep["result"]["looks"] == 2
    assert [lk["seed"] for lk in rep["looks"]] == [101, 102]
    assert rep["looks"][0]["result"]["n_clusters"] == 10


def test_an_opening_drawn_in_two_looks_is_one_cluster(tmp_path: Path) -> None:
    arm = str(tmp_path / "arm.pt")
    looks = [_look(tmp_path, 1, [0.25, 0.0, 0.5], [0.0, 0.25, 0.0], ["x", "y", "z"]),
             _look(tmp_path, 2, [0.5, -0.25], [0.25, 0.0], ["x", "w"])]
    r = pool_mod.run_looks(looks, arm=arm)["result"]
    assert r["n_clusters"] == 4          # x, y, z, w
    # x's cluster averages both looks' pairs: e_A = (0.25 + 0.5)/2, e_B = -(0.0 + 0.25)/2
    d = {"x": ((0.25 + 0.5) / 2 - (0.0 + 0.25) / 2) / 2, "y": (0.0 - 0.25) / 2,
         "z": (0.5 - 0.0) / 2, "w": (-0.25 - 0.0) / 2}
    assert r["pooled"]["excess"] == pytest.approx(sum(d.values()) / 4, abs=1e-15)


def test_looks_that_are_not_one_match_are_refused(tmp_path: Path) -> None:
    arm = str(tmp_path / "arm.pt")
    one = _look(tmp_path, 1, [0.25, 0.0], [0.0, 0.25], ["p", "q"])
    with pytest.raises(pool_mod.PoolError, match=r"repeats look 1's seed 101"):
        pool_mod.run_looks([one, _look(tmp_path, 2, [0.0, 0.0], [0.0, 0.0], ["r", "s"], seed=101)], arm=arm)
    # Each of these looks is a valid A/B pair on its own; only the cross-look check can refuse it.
    with pytest.raises(pool_mod.PoolError, match=r"look 2 run A: settings\.max_plies 600 != look 1's 300"):
        pool_mod.run_looks([one, _look(tmp_path, 3, [0.0, 0.0], [0.0, 0.0], ["r", "s"],
                                       settings={"max_plies": 600})], arm=arm)
    with pytest.raises(pool_mod.PoolError, match=r"look 2 run A: git_sha 'cafef00d' != look 1's"):
        pool_mod.run_looks([one, _look(tmp_path, 4, [0.0, 0.0], [0.0, 0.0], ["r", "s"],
                                       row={"git_sha": "cafef00d"})], arm=arm)
    with pytest.raises(pool_mod.PoolError, match=r"game log is also look 1's"):
        pool_mod.run_looks([one, one], arm=arm)
    # #1604: a threefold look after a pre-field (claimable) one is refused by rule, naming both
    with pytest.raises(pool_mod.PoolError, match=r"different draw rules \(claimable: look 1; threefold: look 2\)"):
        pool_mod.run_looks([one, _look(tmp_path, 6, [0.0, 0.0], [0.0, 0.0], ["r", "s"],
                                       settings={"draw_rule": "threefold"}, row={"draw_rule": "threefold"})],
                           arm=arm)
    # a different game count per look is allowed (the S extension pools an 800-game first read)
    ok = _look(tmp_path, 5, [0.0, 0.25, 0.0], [0.0, 0.0, 0.25], ["r", "s", "t"])
    assert pool_mod.run_looks([one, ok], arm=arm)["result"]["pairs_per_run"] == 5


def test_the_cli_pools_repeated_looks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    l1 = _look(tmp_path, 1, [0.25, 0.0, 0.5], [0.0, 0.25, 0.0], ["x", "y", "z"])
    l2 = _look(tmp_path, 2, [0.5, -0.25], [0.25, 0.0], ["v", "w"])
    argv = ["--arm", str(tmp_path / "arm.pt"), "--out", str(tmp_path / "p.json")]
    for a_log, b_log, a_res, b_res in (l1, l2):
        argv += ["--a-games", str(a_log), "--b-games", str(b_log), "--a-result", str(a_res),
                 "--b-result", str(b_res)]
    assert pool_mod.main(argv) == 0
    report = json.loads((tmp_path / "p.json").read_text())
    assert report["result"]["n_clusters"] == 5
    assert len(report["looks"]) == 2
    assert "2 looks pooled" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pool_mod.main([*argv, "--a-games", str(l1[0])])
def test_a_moved_net_pools_only_through_relocate_which_still_hashes_it(tmp_path: Path) -> None:
    """Review of #1459: a banked result whose net was moved is re-hashed at the new path, never skipped."""
    arm_path, base_path = _nets(tmp_path)
    fens = ["f0", "f1", "f2"]
    a_log, a_res = _write_run(tmp_path, "A", candidate=arm_path, reference=base_path, openings=fens,
                              game_scores=[_split(x) for x in (0.25, 0.0, 0.5)])
    b_log, b_res = _write_run(tmp_path, "B", candidate=base_path, reference=arm_path, openings=fens,
                              game_scores=[_split(x) for x in (0.0, 0.25, 0.0)])
    moved = tmp_path / "archive" / "arm.pt"
    moved.parent.mkdir()
    Path(arm_path).rename(moved)
    with pytest.raises(pool_mod.PoolError, match="arm net"):
        pool_mod.run(a_log, b_log, a_res, b_res, arm=arm_path)
    reloc = pool_mod.parse_relocate([f"{arm_path}={moved}"])
    rep = pool_mod.run(a_log, b_log, a_res, b_res, arm=arm_path, relocate=reloc)
    assert rep["relocated"] == {str(Path(arm_path).resolve()): str(moved)}
    assert rep["nets"]["arm"][0]["path"] == str(moved)
    assert rep["nets"]["arm"][0]["recorded_path"] == arm_path
    moved.write_bytes(b"other weights")         # a different file at the new path is still refused
    with pytest.raises(pool_mod.PoolError, match="the file changed after it was played"):
        pool_mod.run(a_log, b_log, a_res, b_res, arm=arm_path, relocate=reloc)
    with pytest.raises(pool_mod.PoolError, match="expected OLD=NEW"):
        pool_mod.parse_relocate(["no-equals-sign"])


def test_boundaries_choose_z_by_look_count_and_refuse_a_missing_or_reordered_look(tmp_path: Path) -> None:
    """Review of #1463: z must follow the look count, and only looks 1..k in order are accepted."""
    arm = str(tmp_path / "arm.pt")
    l1 = _look(tmp_path, 1, [0.25, 0.0, 0.5], [0.0, 0.25, 0.0], ["x", "y", "z"])
    l2 = _look(tmp_path, 2, [0.5, -0.25, 0.0], [0.25, 0.0, 0.0], ["v", "w", "u"])
    l3 = _look(tmp_path, 3, [0.0, 0.25], [0.0, 0.0], ["t", "s"])
    bounds, seeds = [3.471, 2.454, 2.004], [101, 102, 103]
    r1 = pool_mod.run_looks([l1], arm=arm, boundaries=bounds, look_seeds=seeds)
    assert (r1["z"], r1["look_index"]) == (3.471, 1)
    r2 = pool_mod.run_looks([l1, l2], arm=arm, boundaries=bounds, look_seeds=seeds, z=1.96)
    assert (r2["z"], r2["look_index"], r2["boundaries"], r2["look_seeds"]) == (2.454, 2, bounds, seeds)
    with pytest.raises(pool_mod.PoolError, match="missing, extra or out of order"):
        pool_mod.run_looks([l2], arm=arm, boundaries=bounds, look_seeds=seeds)            # look 2 alone
    with pytest.raises(pool_mod.PoolError, match="missing, extra or out of order"):
        pool_mod.run_looks([l1, l3], arm=arm, boundaries=bounds, look_seeds=seeds)        # looks 1 + 3
    with pytest.raises(pool_mod.PoolError, match="missing, extra or out of order"):
        pool_mod.run_looks([l2, l1], arm=arm, boundaries=bounds, look_seeds=seeds)        # reordered
    with pytest.raises(pool_mod.PoolError, match="needs --look-seeds"):
        pool_mod.run_looks([l1], arm=arm, boundaries=bounds)
    with pytest.raises(pool_mod.PoolError, match="only 2 boundaries"):
        pool_mod.run_looks([l1, l2, l3], arm=arm, boundaries=bounds[:2], look_seeds=seeds[:2])
    argv = ["--arm", arm, "--boundaries", "3.471,2.454,2.004", "--z", "1.96", "--look-seeds", "101,102,103"]
    for a_log, b_log, a_res, b_res in (l1,):
        argv += ["--a-games", str(a_log), "--b-games", str(b_log), "--a-result", str(a_res), "--b-result", str(b_res)]
    with pytest.raises(SystemExit):
        pool_mod.main(argv)                                  # --z with --boundaries is refused


def test_recurrence_fields_and_every_looks_inputs_are_reported(tmp_path: Path) -> None:
    """Review of #1463: within-run repeats keep their meaning; cross-look recurrence and every
    look's hashed inputs are reported at the top level."""
    arm = str(tmp_path / "arm.pt")
    l1 = _look(tmp_path, 1, [0.25, 0.0, 0.5], [0.0, 0.25, 0.0], ["x", "x", "y"])     # x repeated in-run
    l2 = _look(tmp_path, 2, [0.5, -0.25], [0.25, 0.0], ["y", "w"])                   # y recurs across looks
    rep = pool_mod.run_looks([l1, l2], arm=arm)
    assert rep["result"]["openings_repeated_within_run"] == 1
    assert rep["result"]["openings_recurring_across_looks"] == 1
    assert [li["look"] for li in rep["look_inputs"]] == [1, 2]
    assert rep["look_inputs"][1]["input_sha256"]["a_games"] == pool_mod.sha256_file(l2[0])
    assert rep["look_inputs"][1]["seed"] == 102


# --------------------------------------------------------------------------
# legs on different devices (one seat process per card)
# --------------------------------------------------------------------------

def _gpu(index: int, **over: Any) -> dict[str, Any]:
    """A device_identity as arena_standard records it for one card of a model."""
    ident: dict[str, Any] = {
        "type": "cuda", "torch": "2.10.0+cu128", "torch_cuda": "12.8", "index": index,
        "name": "NVIDIA GeForce RTX 5090", "capability": [12, 0], "total_memory_mib": 32607,
        "multi_processor_count": 170, "uuid": f"GPU-{index}", "cudnn": 91002, "driver_version": "581.57"}
    ident.update(over)
    return ident


def _on(index: int, **ident_over: Any) -> dict[str, Any]:
    return {"device": f"cuda:{index}", "device_identity": _gpu(index, **ident_over)}


EX_A, EX_B = [0.25, 0.0, -0.25, 0.5, 0.0], [0.0, -0.25, 0.0, 0.25, 0.25]


def test_one_device_string_pools_as_before_with_no_device_record(tmp_path: Path) -> None:
    rep = _pair(tmp_path, EX_A, EX_B, a_over=_on(0), b_over=_on(0))
    assert "device_check" not in rep    # one string, one identity: the single-device output, unchanged
    assert not any("device" in n for n in rep["notes"])
    assert "device" in rep["compared_row_fields"]
    (tmp_path / "old").mkdir()           # rows from before device_identity: equal strings pool as before
    old = _pair(tmp_path / "old", EX_A, EX_B, a_over={"device": "cuda:0"}, b_over={"device": "cuda:0"})
    assert "device_check" not in old
    assert old["result"] == rep["result"]


def test_cpu_runs_on_a_cpu_only_torch_pool_as_before(tmp_path: Path) -> None:
    """Codex on b068a1023: a CPU-only torch records torch_cuda=None for a CPU seat; that is a
    value, not an unknown, so one-string CPU reads still pool with no device record."""
    ident: dict[str, Any] = {"type": "cpu", "torch": "2.10.0+cpu", "torch_cuda": None, "cpu": "x"}
    cpu = {"device": "cpu", "device_identity": ident}
    rep = _pair(tmp_path, EX_A, EX_B, a_over=cpu, b_over=cpu)
    assert "device_check" not in rep
    with pytest.raises(pool_mod.PoolError, match="in torch_cuda"):        # still compared
        pool_mod.check_devices([("A", cpu), ("B", {"device": "cpu", "device_identity": {**ident, "torch_cuda": "12.8"}})])
    with pytest.raises(pool_mod.PoolError, match="unknown cpu"):          # other fields stay strict
        pool_mod.check_devices([("A", cpu), ("B", {"device": "cpu", "device_identity": {**ident, "cpu": None}})])


def test_one_device_string_on_two_card_models_is_refused(tmp_path: Path) -> None:
    """Review of #1590 at 1f85afd4e: cuda:0 as a 5090 and cuda:0 as a 4090 (two machines, or a
    card swap) must not pool on the string alone."""
    b_over = {**_on(0), "device_identity": _gpu(0, name="NVIDIA GeForce RTX 4090")}
    with pytest.raises(pool_mod.PoolError, match=r"look 1 run B \(cuda:0\) differs from look 1 run A .* in name"):
        _pair(tmp_path, EX_A, EX_B, a_over=_on(0), b_over=b_over)
    check = pool_mod.check_devices([("A", _on(0)), ("B", b_over)], "owner ok")
    assert check is not None
    assert check["mode"] == "override"
    assert check["devices"] == {"A": "cuda:0", "B": "cuda:0"}


def test_one_device_string_whose_games_played_on_another_identity_is_refused(tmp_path: Path) -> None:
    """Review of #1590 at 1f85afd4e: both rows a 5090, but a game carries a 4090's digest (a resume
    onto another machine's cuda:0)."""
    arm, base = _nets(tmp_path)
    fens = ["f0", "f1", "f2"]
    other = identity_digest(_gpu(0, name="NVIDIA GeForce RTX 4090"))
    a_log, a_res = _write_run(tmp_path, "A", candidate=arm, reference=base, openings=fens,
                              game_scores=[_split(x) for x in EX_A[:3]], row_over=_on(0))
    b_log, b_res = _write_run(tmp_path, "B", candidate=base, reference=arm, openings=fens,
                              game_scores=[_split(x) for x in EX_B[:3]], row_over=_on(0),
                              game_over={(1, 0): {"device_identity_sha256": other}})
    with pytest.raises(pool_mod.PoolError, match=r"look 1 run B: 1 game\(s\) were played on another device identity"):
        pool_mod.run(a_log, b_log, a_res, b_res, arm=arm)


def test_two_cards_of_one_model_pool_to_the_one_device_result(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    one = _pair(tmp_path / "one", EX_A, EX_B, a_over=_on(0), b_over=_on(0))
    two = _pair(tmp_path, EX_A, EX_B, a_over=_on(0), b_over=_on(1))
    assert two["result"] == one["result"]
    check = two["device_check"]
    assert check["mode"] == "same_identity"
    assert check["devices"] == {"look 1 run A": "cuda:0", "look 1 run B": "cuda:1"}
    assert check["identities"]["look 1 run B"]["index"] == 1     # both identities are recorded whole
    assert not {"index", "uuid"} & set(check["compared_identity_keys"])
    assert "name" in check["compared_identity_keys"]
    assert any("different devices" in n for n in two["notes"])


@pytest.mark.parametrize(("b_over", "match"), [
    (_on(1, name="NVIDIA GeForce RTX 4090"), "differs from look 1 run A .* in name"),
    (_on(1, driver_version="575.10"), "in driver_version"),
    (_on(1, torch="2.9.0"), "in torch"),
    (_on(1, driver_version=None), r"look 1 run B \(cuda:1\): unknown driver_version"),
    ({"device": "cuda:1"}, "no device_identity recorded for look 1 run B"),
    ({"device": "cpu", "device_identity": {"type": "cpu", "torch": "2.10.0+cu128", "torch_cuda": "12.8",
                                           "cpu": "x"}}, "differs from"),
])
def test_legs_on_devices_that_cannot_be_shown_comparable_are_refused(
        tmp_path: Path, b_over: dict[str, Any], match: str) -> None:
    with pytest.raises(pool_mod.PoolError, match=f"played on devices.*{match}"):
        _pair(tmp_path, EX_A, EX_B, a_over=_on(0), b_over=b_over)


def test_a_device_mismatch_pools_only_with_a_reason_which_is_recorded(tmp_path: Path) -> None:
    a_log, a_res = _write_run(tmp_path, "A", candidate=_nets(tmp_path)[0], reference=_nets(tmp_path)[1],
                              openings=["f0", "f1", "f2"], game_scores=[_split(x) for x in EX_A[:3]], row_over=_on(0))
    b_log, b_res = _write_run(tmp_path, "B", candidate=_nets(tmp_path)[1], reference=_nets(tmp_path)[0],
                              openings=["f0", "f1", "f2"], game_scores=[_split(x) for x in EX_B[:3]],
                              row_over=_on(1, name="NVIDIA GeForce RTX 4090"))
    arm = _nets(tmp_path)[0]
    with pytest.raises(pool_mod.PoolError, match="non-empty REASON"):
        pool_mod.run(a_log, b_log, a_res, b_res, arm=arm, allow_device_mismatch="  ")
    rep = pool_mod.run(a_log, b_log, a_res, b_res, arm=arm, allow_device_mismatch="4090 leg, owner ok")
    assert rep["device_check"]["mode"] == "override"
    assert rep["device_check"]["override_reason"] == "4090 leg, owner ok"
    assert any(n.startswith("DEVICE MISMATCH OVERRIDE") and "4090 leg, owner ok" in n for n in rep["notes"])
    out = tmp_path / "p.json"
    argv = ["--arm", arm, "--a-games", str(a_log), "--b-games", str(b_log), "--a-result", str(a_res),
            "--b-result", str(b_res), "--out", str(out)]
    with pytest.raises(pool_mod.PoolError):
        pool_mod.main(argv)
    assert pool_mod.main([*argv, "--allow-device-mismatch", "cli reason"]) == 0
    assert json.loads(out.read_text())["device_check"]["override_reason"] == "cli reason"


def test_a_look_played_on_another_card_of_the_model_pools_and_another_model_is_refused(tmp_path: Path) -> None:
    arm = str(tmp_path / "arm.pt")
    one = _look(tmp_path, 1, [0.25, 0.0], [0.0, 0.25], ["p", "q"], row=_on(0))
    two = _look(tmp_path, 2, [0.0, 0.5], [0.25, 0.0], ["r", "s"], row=_on(1))
    rep = pool_mod.run_looks([one, two], arm=arm)
    assert set(rep["device_check"]["devices"].values()) == {"cuda:0", "cuda:1"}
    bad = _look(tmp_path, 3, [0.0, 0.5], [0.25, 0.0], ["r", "s"], row=_on(1, capability=[8, 9]))
    with pytest.raises(pool_mod.PoolError, match=r"look 2 run A \(cuda:1\) differs .* in capability"):
        pool_mod.run_looks([one, bad], arm=arm)


@pytest.mark.parametrize(("game_over", "match"), [
    ({(1, 0): {"device_identity_sha256": "f" * 64}}, r"look 1 run B: 1 game\(s\) were played on another device identity"),
    ({(2, 1): {"device_identity_sha256": None}}, r"look 1 run B: 1 game\(s\) carry no device_identity_sha256"),
])
def test_a_run_whose_games_did_not_all_play_on_its_identity_is_refused(
        tmp_path: Path, game_over: dict[tuple[int, int], dict[str, Any]], match: str) -> None:
    """Codex on #1590: a seat resumed on another card must not be certified by its last invocation."""
    arm, base = _nets(tmp_path)
    fens = ["f0", "f1", "f2"]
    a_log, a_res = _write_run(tmp_path, "A", candidate=arm, reference=base, openings=fens,
                              game_scores=[_split(x) for x in EX_A[:3]], row_over=_on(0))
    b_log, b_res = _write_run(tmp_path, "B", candidate=base, reference=arm, openings=fens,
                              game_scores=[_split(x) for x in EX_B[:3]], row_over=_on(1), game_over=game_over)
    with pytest.raises(pool_mod.PoolError, match=f"played on devices.*{match}"):
        pool_mod.run(a_log, b_log, a_res, b_res, arm=arm)
