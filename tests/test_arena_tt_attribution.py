"""R2d's TT attribution reading over the arena's result rows (torch- and chess-free).

Rows are built in the shape ``run_arena`` writes: ``label``,
``game_log_fingerprint``, ``git_sha``, ``games``, ``resumed_pairs`` and
``tt_stats_per_seat`` (``chess_anti_engine.utils.seat_tt_stats``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.arena_tt_attribution import (
    AS_MERGED,
    TERMINAL_RULE,
    AttributionError,
    main,
    run,
)

PIN = "0123456789abcdef0123456789abcdef01234567"
GAMES = 8


def _seat(moves: int, *, reuse: int = 0, probe_hits: int | None = None, reject: int = 0,
          context_reject: int = 0, counters: bool = True) -> dict[str, Any]:
    hits = reuse + reject + context_reject if probe_hits is None else probe_hits
    return {"search_calls": moves, "searched_moves": moves,
            "counters": None if not counters else {"context_reject": context_reject, "probe_hits": hits,
                                                   "reject": reject, "reuse": reuse}}


def _row(label: str, fp: str, *, cand: dict[str, Any], ref: dict[str, Any], games: int = GAMES,
         resumed_pairs: int = 0, sha: str = PIN, ts: str = "t") -> dict[str, Any]:
    return {"label": label, "game_log_fingerprint": fp, "git_sha": sha, "games": games,
            "resumed_pairs": resumed_pairs, "ts": ts, "elo": 0.0,
            "tt_stats_per_seat": {"source": "x", "scope": "this process", "candidate": cand, "reference": ref}}


def _legs(tmp_path: Path, rows: list[dict[str, Any]], *,
          settings: Any = None) -> dict[str, tuple[Path, Path, str]]:
    results = tmp_path / "results.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {}
    for leg, fp in (("A", "fpA"), ("B", "fpB")):
        log = tmp_path / f"{leg}.games.jsonl"
        header = {"kind": "header", "settings": {"games": GAMES} if settings is None else settings,
                  "fingerprint": fp}
        log.write_text(json.dumps(header) + "\n" + json.dumps({"kind": "game", "pair_id": 0, "half": 0}) + "\n")
        out[leg] = (log, results, f"rd_{leg}")
    return out


def _argv(legs: dict[str, tuple[Path, Path, str]], out: Path, git_sha: str = PIN) -> list[str]:
    argv = ["--git-sha", git_sha, "--out", str(out)]
    for leg, (games, result, label) in legs.items():
        argv += [f"--{leg.lower()}-games", str(games), f"--{leg.lower()}-result", str(result),
                 f"--{leg.lower()}-label", label]
    return argv


def test_d_pools_both_legs_with_the_arm_on_its_own_seat_per_leg(tmp_path: Path) -> None:
    rows = [
        # Leg A: arm = candidate. Leg B: arm = reference.
        _row("rd_A", "fpA", cand=_seat(1000, reuse=0, context_reject=7), ref=_seat(1000, reuse=3)),
        _row("rd_B", "fpB", cand=_seat(3000, reuse=5), ref=_seat(1000, reuse=1, context_reject=2)),
    ]
    rep = run(git_sha=PIN[:12], legs=_legs(tmp_path, rows))
    assert rep["pooled"]["arm"] == {"searched_moves": 2000, "reuse": 1, "probe_hits": 10,
                                    "reject": 0, "context_reject": 9}
    assert rep["pooled"]["base"]["searched_moves"] == 4000
    assert rep["pooled"]["base"]["reuse"] == 8
    # Each arm's rate over its own searched moves: base 8/4000, arm 1/2000.
    assert rep["reuse_per_1000"] == {"arm": 0.5, "base": 2.0}
    assert rep["base_total_reuse_per_1000"] == 2.0
    assert rep["D"] == pytest.approx(1.5)
    assert rep["assessed"] is True
    assert rep["credited_to"] == AS_MERGED
    assert rep["reject_alarm"] is False
    assert rep["legs"]["A"]["missing_share"] == 0.0
    # Per leg, each role's rate over that leg's own searched moves and the leg's base minus arm.
    assert rep["legs"]["A"]["reuse_per_1000"] == {"arm": 0.0, "base": 3.0}
    assert rep["legs"]["A"]["base_minus_arm_reuse_per_1000"] == 3.0
    assert rep["legs"]["B"]["reuse_per_1000"] == pytest.approx({"arm": 1.0, "base": 5 / 3})
    assert rep["legs"]["B"]["base_minus_arm_reuse_per_1000"] == pytest.approx(5 / 3 - 1.0)
    # Each process's own counts, as its row banked them.
    assert [u["tt_stats_per_seat"] for u in rep["legs"]["B"]["rows_used"]] == [rows[1]["tt_stats_per_seat"]]


def test_d_below_the_threshold_credits_the_terminal_rule(tmp_path: Path) -> None:
    rows = [_row("rd_A", "fpA", cand=_seat(2000, reuse=1), ref=_seat(2000, reuse=2)),
            _row("rd_B", "fpB", cand=_seat(2000, reuse=2), ref=_seat(2000, reuse=1))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["D"] == pytest.approx(0.5)
    assert rep["credited_to"] == TERMINAL_RULE
    # "below 1": exactly 1 per 1,000 (base 3 / 2000, arm 1 / 2000) is not below.
    at_threshold = [_row("rd_A", "fpA", cand=_seat(1000, reuse=1), ref=_seat(1000, reuse=1)),
                    _row("rd_B", "fpB", cand=_seat(1000, reuse=2), ref=_seat(1000, reuse=0))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, at_threshold))
    assert rep["D"] == 1.0
    assert rep["credited_to"] == AS_MERGED


def test_counters_that_never_moved_are_not_assessed_and_credit_the_option(tmp_path: Path) -> None:
    rows = [_row("rd_A", "fpA", cand=_seat(500), ref=_seat(500)),
            _row("rd_B", "fpB", cand=_seat(500), ref=_seat(500))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    # D would be 0 < 1, the permissive branch; with no probe hit anywhere it is not read.
    assert rep["D"] is None
    assert rep["assessed"] is False
    assert rep["credited_to"] == AS_MERGED
    assert "probe_hits is 0" in rep["why"]


def test_probe_hits_without_reuse_is_assessed_and_credits_the_terminal_rule(tmp_path: Path) -> None:
    # The record's expected outcome: probe hits that are all context_reject (within-tree
    # transpositions reached by another history), reuse 0 in both arms. The counters are
    # live, so this is read: D = 0 < 1.
    rows = [_row("rd_A", "fpA", cand=_seat(1000, context_reject=6), ref=_seat(1000, context_reject=4)),
            _row("rd_B", "fpB", cand=_seat(1000, context_reject=5), ref=_seat(1000, context_reject=3))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["pooled"]["arm"]["probe_hits"] == 9
    assert rep["pooled"]["arm"]["reuse"] == rep["pooled"]["base"]["reuse"] == 0
    assert rep["assessed"] is True
    assert rep["D"] == 0.0
    assert rep["credited_to"] == TERMINAL_RULE
    # Liveness is read over both arms: probe hits on the arm's side alone (base 0) are live too.
    arm_only = [_row("rd_A", "fpA", cand=_seat(1000, context_reject=6), ref=_seat(1000)),
                _row("rd_B", "fpB", cand=_seat(1000), ref=_seat(1000, context_reject=3))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, arm_only))
    assert rep["pooled"]["base"]["probe_hits"] == 0
    assert rep["pooled"]["arm"]["probe_hits"] == 9
    assert rep["assessed"] is True
    assert rep["D"] == 0.0
    assert rep["credited_to"] == TERMINAL_RULE


def test_an_arm_with_no_searched_move_is_not_assessed(tmp_path: Path) -> None:
    # Either side with no observed searched move: no rate, no D, whatever the other side shows.
    for arm_moves, base_moves in ((0, 1000), (1000, 0)):
        rows = [_row("rd_A", "fpA", cand=_seat(arm_moves), ref=_seat(base_moves, context_reject=base_moves // 100)),
                _row("rd_B", "fpB", cand=_seat(base_moves, context_reject=base_moves // 100), ref=_seat(arm_moves))]
        rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
        assert rep["D"] is None
        assert rep["assessed"] is False
        assert rep["credited_to"] == AS_MERGED
        assert rep["why"] == "no observed searched move for an arm"
        assert rep["legs"]["A"]["base_minus_arm_reuse_per_1000"] is None


def test_a_killed_process_is_missing_and_quoted_not_imputed(tmp_path: Path) -> None:
    rows = [
        # Leg A: the first process was killed after 1 complete pair (no row); the
        # resumed process kept that pair and played the other 3.
        _row("rd_A", "fpA", cand=_seat(300, reuse=1), ref=_seat(300, reuse=2), resumed_pairs=1, ts="a2"),
        # Leg B: two processes, both with rows; the second found nothing left to play.
        _row("rd_B", "fpB", cand=_seat(400, reuse=2), ref=_seat(400, reuse=0), ts="b1"),
        _row("rd_B", "fpB", cand=_seat(0), ref=_seat(0), resumed_pairs=4, ts="b2"),
    ]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["observed_games"] == 6
    assert rep["legs"]["A"]["missing_share"] == pytest.approx(0.25)
    assert rep["legs"]["B"]["missing_share"] == 0.0
    assert rep["legs"]["B"]["rows_with_counts"] == 2
    assert rep["pooled"]["arm"]["searched_moves"] == 700
    assert rep["D"] == pytest.approx(1000 * (4 / 700 - 1 / 700))


def test_rows_are_the_legs_label_fingerprint_and_pinned_commit(tmp_path: Path) -> None:
    good_a = _row("rd_A", "fpA", cand=_seat(100, reuse=1), ref=_seat(100, reuse=1))
    rows = [
        good_a,
        _row("rd_A", "fpOther", cand=_seat(9999, reuse=999), ref=_seat(9999)),       # another log
        _row("rd_X", "fpA", cand=_seat(9999, reuse=999), ref=_seat(9999)),           # another label
        _row("rd_A", "fpA", cand=_seat(9999, reuse=999), ref=_seat(9999), sha="f" * 40, ts="old"),
        _row("rd_B", "fpB", cand=_seat(100, reuse=1), ref=_seat(100, reuse=1)),
    ]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["rows_used"] == [{"ts": "t", "games": GAMES, "resumed_pairs": 0,
                                              "tt_stats_per_seat": good_a["tt_stats_per_seat"]}]
    assert rep["legs"]["A"]["rows_at_another_commit"] == [{"ts": "old", "git_sha": "f" * 40}]
    assert rep["pooled"]["arm"]["searched_moves"] == 200


def test_a_row_set_that_overcounts_games_or_finds_no_leg_row_is_refused(tmp_path: Path) -> None:
    twice = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)), _row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)),
             _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))]
    with pytest.raises(AttributionError, match="row set is wrong"):
        run(git_sha=PIN, legs=_legs(tmp_path, twice))
    # The same check counts rows without counts: the row set is wrong whatever the counters banked.
    twice_one_uncounted = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)),
                           _row("rd_A", "fpA", cand=_seat(1, counters=False), ref=_seat(1)),
                           _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))]
    with pytest.raises(AttributionError, match="played 16 games"):
        run(git_sha=PIN, legs=_legs(tmp_path, twice_one_uncounted))
    no_b = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1))]
    with pytest.raises(AttributionError, match="'rd_B'"):
        run(git_sha=PIN, legs=_legs(tmp_path, no_b))
    with pytest.raises(AttributionError, match="hex digits"):
        run(git_sha="HEAD", legs=_legs(tmp_path, no_b))


def test_the_pin_is_at_least_7_lowercase_hex_digits(tmp_path: Path) -> None:
    legs = _legs(tmp_path, [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)),
                            _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))])
    for bad_form in (PIN[:6], PIN[:12].upper(), PIN + "0"):
        with pytest.raises(AttributionError, match="7 to 40 lowercase hex digits"):
            run(git_sha=bad_form, legs=legs)
    assert run(git_sha=PIN[:7], legs=legs)["legs"]["A"]["rows_with_counts"] == 1


def test_a_pin_that_matches_no_row_of_either_leg_is_refused(tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    other = "f" * 40
    rows = [_row("rd_A", "fpA", cand=_seat(100, reuse=1), ref=_seat(100, reuse=2), sha=other),
            _row("rd_B", "fpB", cand=_seat(100, reuse=2), ref=_seat(100, reuse=1), sha=other)]
    legs = _legs(tmp_path, rows)
    # A mistyped pin: well formed, but no row of either leg is at it.
    with pytest.raises(AttributionError, match=f"matches no result row of either leg .*{other}"):
        run(git_sha=PIN, legs=legs)
    assert main(_argv(legs, tmp_path / "r2d.json")) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "r2d.json").exists()
    # One leg with no row at the pin still reads: that leg's play is missing.
    rows[1] = _row("rd_B", "fpB", cand=_seat(100, reuse=2), ref=_seat(100, reuse=1))
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["missing_share"] == 1.0
    assert rep["legs"]["A"]["rows_at_another_commit"] == [{"ts": "t", "git_sha": other}]
    assert rep["legs"]["B"]["missing_share"] == 0.0
    assert rep["pooled"]["arm"]["searched_moves"] == 100
    # Rows at the pin whose counters are all null (a build without tt_stats(), or both seats
    # on the Python search) match the pin: they read "not assessed", not the refusal.
    null = [_row("rd_A", "fpA", cand=_seat(100, counters=False), ref=_seat(100, counters=False)),
            _row("rd_B", "fpB", cand=_seat(100, counters=False), ref=_seat(100, counters=False))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, null))
    assert rep["assessed"] is False
    assert rep["why"] == "no observed searched move for an arm"
    assert rep["credited_to"] == AS_MERGED
    assert len(rep["legs"]["A"]["rows_used"]) == len(rep["legs"]["B"]["rows_used"]) == 1
    assert rep["legs"]["A"]["rows_with_counts"] == rep["legs"]["B"]["rows_with_counts"] == 0


def test_counters_with_other_keys_are_refused_and_a_seat_with_no_call_reads_zero(tmp_path: Path) -> None:
    keys = {"context_reject": 0, "probe_hits": 1, "reject": 0, "reuse": 1}
    for counters in ({"probe_hits": 1, "reuse": 1}, {**keys, "new_counter": 0}):
        bad = {"search_calls": 1, "searched_moves": 1, "counters": counters}
        with pytest.raises(AttributionError, match="counter keys"):
            run(git_sha=PIN, legs=_legs(tmp_path, [_row("rd_A", "fpA", cand=bad, ref=_seat(1)),
                                                   _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))]))
    # SeatTTStats.as_record writes {} for a seat that made no search call (a resumed
    # process with nothing left to play): zeros, not a schema change.
    idle = {"search_calls": 0, "searched_moves": 0, "counters": {}}
    rows = [_row("rd_A", "fpA", cand=_seat(100, reuse=1), ref=_seat(100, reuse=1), games=4, ts="a1"),
            _row("rd_A", "fpA", cand=idle, ref=idle, games=4, resumed_pairs=2, ts="a2"),
            _row("rd_B", "fpB", cand=_seat(100, reuse=1), ref=_seat(100, reuse=1))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["rows_with_counts"] == 2
    assert rep["legs"]["A"]["arm"]["searched_moves"] == 100


def test_a_header_without_a_positive_games_count_is_refused(tmp_path: Path,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    rows = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)), _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))]
    for settings in ({}, {"games": 0}, {"games": True}, {"games": "8"}, "not a mapping"):
        legs = _legs(tmp_path, rows, settings=settings)
        with pytest.raises(AttributionError, match=r"settings\.games"):
            run(git_sha=PIN, legs=legs)
        assert main(_argv(legs, tmp_path / "r2d.json")) == 2
        assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "r2d.json").exists()


def test_a_row_without_counts_is_missing_and_a_reject_raises_the_alarm(tmp_path: Path) -> None:
    rows = [
        _row("rd_A", "fpA", cand=_seat(100, counters=False), ref=_seat(100, reuse=1)),   # Python-search seat
        _row("rd_B", "fpB", cand=_seat(100, reuse=1), ref=_seat(100, reuse=0, reject=1)),
    ]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["rows_without_counts"] == 1
    assert rep["legs"]["A"]["missing_share"] == 1.0
    assert rep["pooled"]["arm"]["searched_moves"] == 100
    # That reject is on the arm's side (leg B's reference) ...
    assert rep["pooled"]["arm"]["reject"] == 1
    assert rep["reject_alarm"] is True
    # ... and a reject on the base's side alone (leg A's reference) raises it too.
    base_only = [_row("rd_A", "fpA", cand=_seat(100, reuse=1), ref=_seat(100, reject=1)),
                 _row("rd_B", "fpB", cand=_seat(100, reuse=1), ref=_seat(100))]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, base_only))
    assert rep["pooled"]["arm"]["reject"] == 0
    assert rep["pooled"]["base"]["reject"] == 1
    assert rep["reject_alarm"] is True


def test_the_cli_writes_the_reading(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    legs = _legs(tmp_path, [_row("rd_A", "fpA", cand=_seat(1000), ref=_seat(1000, reuse=4)),
                            _row("rd_B", "fpB", cand=_seat(1000, reuse=4), ref=_seat(1000))])
    out = tmp_path / "r2d.json"
    argv = _argv(legs, out)
    assert main(argv) == 0
    rep = json.loads(out.read_text())
    assert rep["D"] == pytest.approx(4.0)
    assert rep["credited_to"] == AS_MERGED
    assert "credited to the option as merged" in capsys.readouterr().out
    assert main([*argv[:1], "nothex", *argv[2:]]) == 2
