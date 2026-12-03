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


def _legs(tmp_path: Path, rows: list[dict[str, Any]]) -> dict[str, tuple[Path, Path, str]]:
    results = tmp_path / "results.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = {}
    for leg, fp in (("A", "fpA"), ("B", "fpB")):
        log = tmp_path / f"{leg}.games.jsonl"
        log.write_text(json.dumps({"kind": "header", "settings": {"games": GAMES}, "fingerprint": fp}) + "\n"
                       + json.dumps({"kind": "game", "pair_id": 0, "half": 0}) + "\n")
        out[leg] = (log, results, f"rd_{leg}")
    return out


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
    assert rep["legs"]["A"]["rows_used"] == [{"ts": "t", "games": GAMES, "resumed_pairs": 0}]
    assert rep["legs"]["A"]["rows_at_another_commit"] == [{"ts": "old", "git_sha": "f" * 40}]
    assert rep["pooled"]["arm"]["searched_moves"] == 200


def test_a_row_set_that_overcounts_games_or_finds_no_leg_row_is_refused(tmp_path: Path) -> None:
    twice = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)), _row("rd_A", "fpA", cand=_seat(1), ref=_seat(1)),
             _row("rd_B", "fpB", cand=_seat(1), ref=_seat(1))]
    with pytest.raises(AttributionError, match="row set is wrong"):
        run(git_sha=PIN, legs=_legs(tmp_path, twice))
    no_b = [_row("rd_A", "fpA", cand=_seat(1), ref=_seat(1))]
    with pytest.raises(AttributionError, match="'rd_B'"):
        run(git_sha=PIN, legs=_legs(tmp_path, no_b))
    with pytest.raises(AttributionError, match="hex digits"):
        run(git_sha="HEAD", legs=_legs(tmp_path, no_b))


def test_a_row_without_counts_is_missing_and_a_reject_raises_the_alarm(tmp_path: Path) -> None:
    rows = [
        _row("rd_A", "fpA", cand=_seat(100, counters=False), ref=_seat(100, reuse=1)),   # Python-search seat
        _row("rd_B", "fpB", cand=_seat(100, reuse=1), ref=_seat(100, reuse=0, reject=1)),
    ]
    rep = run(git_sha=PIN, legs=_legs(tmp_path, rows))
    assert rep["legs"]["A"]["rows_without_counts"] == 1
    assert rep["legs"]["A"]["missing_share"] == 1.0
    assert rep["pooled"]["arm"]["searched_moves"] == 100
    assert rep["reject_alarm"] is True


def test_the_cli_writes_the_reading(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    legs = _legs(tmp_path, [_row("rd_A", "fpA", cand=_seat(1000), ref=_seat(1000, reuse=4)),
                            _row("rd_B", "fpB", cand=_seat(1000, reuse=4), ref=_seat(1000))])
    out = tmp_path / "r2d.json"
    argv = ["--git-sha", PIN, "--out", str(out)]
    for leg, (games, result, label) in legs.items():
        argv += [f"--{leg.lower()}-games", str(games), f"--{leg.lower()}-result", str(result),
                 f"--{leg.lower()}-label", label]
    assert main(argv) == 0
    rep = json.loads(out.read_text())
    assert rep["D"] == pytest.approx(4.0)
    assert rep["credited_to"] == AS_MERGED
    assert "credited to the option as merged" in capsys.readouterr().out
    assert main([*argv[:1], "nothex", *argv[2:]]) == 2
