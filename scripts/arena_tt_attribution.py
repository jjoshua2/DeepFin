#!/usr/bin/env python3
"""TT reuse per arm, and its attribution reading, from a seat-balanced arena's result rows.

Reading R2d of the #1581 repetition-draw strength record. The arena banks, in
each process's result row, ``tt_stats_per_seat``: per seat, the boards it passed
to ``pick_moves_for_boards`` (``searched_moves``) and the summed
``_mcts_tree.tt_stats()`` deltas of its own calls
(``chess_anti_engine/utils/seat_tt_stats.py``). This script pools them.

ROWS. A leg's rows are the result rows whose ``label`` is the leg's label, whose
``game_log_fingerprint`` is the fingerprint in the leg's game-log header, and
whose ``git_sha`` is the pinned commit (``--git-sha``, a prefix of at least 7
hex digits). That is how the seat-balanced pool finds a leg's row, plus the pin.
Every such row is one process: a leg relaunched with ``--resume`` adds a row per
process, each holding only that process's counts. Rows that match the label and
fingerprint at another commit are listed and not used. A leg with no row for
its label and fingerprint at any commit is refused as a wrong input, and so is a
pin that matches no row of either leg (a mistyped ``--git-sha``, or a run that
did not meet the launch gate); one leg with no row at the pin still reads, with
that leg's missing share 1.

ARMS. In leg A the arm is the ``candidate`` seat, in leg B the ``reference``
seat; the base is the other seat of each leg.

COUNTS. A row has counts when ``tt_stats_per_seat`` and both seats' ``counters``
are non-null. Over the rows with counts of both legs, each arm's four counters
and its searched moves are summed (both legs, every process), and

    D = 1000 x (base reuse / base searched moves - arm reuse / arm searched moves).

REPORTED. The pooled sums, both rates and D; per leg, the same sums, both rates
and the leg's base minus arm (reported only: the rule reads the pooled D); and
each row used, one per process, with its own ``tt_stats_per_seat``.

MISSING. A killed process writes no row; a row without counts has none. The
games a row's own process played are ``games - 2 x resumed_pairs``. Per leg the
missing share is 1 - (sum of that over the rows with counts) / the games the leg's
log header requested (``settings.games``; a header without a positive count is
refused). The same sum over every row of the leg at the pin, with counts or
without, above the requested games means the row set is wrong, and the script
refuses.

ATTRIBUTION (the record's rule; reported, never deciding):

* ``probe_hits`` 0 for both arms over every observed process, or no observed
  searched move: the counters are not shown live, so the reading is "not
  assessed" and the verdict is credited to the option as merged;
* otherwise D < 1 credits the verdict to the terminal rule alone, and D >= 1 to
  the option as merged, with D quoted.

``reject`` (the audit-W1 alarm) should be 0 for both arms; a nonzero total is
reported as an alarm. The base's total ``reuse`` per 1,000 searched moves is
reported too. Torch- and chess-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from chess_anti_engine.utils.atomic import atomic_write_text

COUNTER_KEYS = ("context_reject", "probe_hits", "reject", "reuse")
# The record's threshold: below 1 base-minus-arm reuse per 1,000 searched moves.
THRESHOLD_PER_1000 = 1.0
ARM_SEAT = {"A": "candidate", "B": "reference"}
OTHER_SEAT = {"candidate": "reference", "reference": "candidate"}
TERMINAL_RULE = "the terminal rule alone"
AS_MERGED = "the option as merged"


class AttributionError(RuntimeError):
    """The inputs cannot give a reading (wrong files, labels or row set)."""


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_header(games_path: Path) -> dict[str, Any]:
    for record in _jsonl(games_path):
        if record.get("kind") == "header":
            return record
    raise AttributionError(f"{games_path}: no header line")


def requested_games(header: dict[str, Any], games_path: Path) -> int:
    """The header's ``settings.games``: the denominator of the missing share."""
    settings = header.get("settings")
    games = settings.get("games") if isinstance(settings, dict) else None
    if isinstance(games, bool) or not isinstance(games, int) or games < 1:
        raise AttributionError(f"{games_path}: the header has no positive integer settings.games ({games!r})")
    return games


def select_rows(rows: Sequence[dict[str, Any]], *, label: str, fingerprint: str,
                git_sha: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(rows of this leg at the pinned commit, rows of this leg at another commit)."""
    leg = [r for r in rows if r.get("label") == label and r.get("game_log_fingerprint") == fingerprint]
    if not leg:
        raise AttributionError(f"no result row with label {label!r} and game_log_fingerprint {fingerprint!r}")
    at_pin = [str(r.get("git_sha", "")).startswith(git_sha) for r in leg]
    return ([r for r, ok in zip(leg, at_pin, strict=True) if ok],
            [r for r, ok in zip(leg, at_pin, strict=True) if not ok])


def _zero() -> dict[str, int]:
    return {"searched_moves": 0, **dict.fromkeys(COUNTER_KEYS, 0)}


def _seat_counts(row: dict[str, Any], seat: str) -> dict[str, int] | None:
    tt = row.get("tt_stats_per_seat")
    entry = None if tt is None else tt.get(seat)
    if entry is None or entry.get("counters") is None:
        return None
    counters = entry["counters"]
    if counters and set(counters) != set(COUNTER_KEYS):
        raise AttributionError(f"counter keys {sorted(counters)} are not {list(COUNTER_KEYS)}")
    return {"searched_moves": int(entry["searched_moves"]),
            **{k: int(counters.get(k, 0)) for k in COUNTER_KEYS}}


def _per_1000(count: int, moves: int) -> float | None:
    return None if moves == 0 else 1000.0 * count / moves


def leg_counts(leg: str, rows: Sequence[dict[str, Any]], games_requested: int) -> dict[str, Any]:
    """One leg's arm and base sums and rates over its rows with counts, and its missing share."""
    arm_seat = ARM_SEAT[leg]
    sums = {"arm": _zero(), "base": _zero()}
    observed_games = played_games = 0
    rows_with_counts = rows_without_counts = 0
    for row in rows:
        own_games = int(row["games"]) - 2 * int(row["resumed_pairs"])
        played_games += own_games
        arm = _seat_counts(row, arm_seat)
        base = _seat_counts(row, OTHER_SEAT[arm_seat])
        if arm is None or base is None:
            rows_without_counts += 1
            continue
        rows_with_counts += 1
        observed_games += own_games
        for role, counts in (("arm", arm), ("base", base)):
            for key, value in counts.items():
                sums[role][key] += value
    if played_games > games_requested:
        raise AttributionError(f"leg {leg}: its rows at the pin played {played_games} games, more than the "
                               f"{games_requested} requested; the row set is wrong")
    rates = {role: _per_1000(sums[role]["reuse"], sums[role]["searched_moves"]) for role in sums}
    base_rate, arm_rate = rates["base"], rates["arm"]
    return {"arm_seat": arm_seat, "arm": sums["arm"], "base": sums["base"],
            "reuse_per_1000": rates,
            "base_minus_arm_reuse_per_1000": None if base_rate is None or arm_rate is None else base_rate - arm_rate,
            "rows_with_counts": rows_with_counts, "rows_without_counts": rows_without_counts,
            "observed_games": observed_games, "played_games": played_games, "games_requested": games_requested,
            "missing_share": 1.0 - observed_games / games_requested}


def reading(legs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pool both legs and apply the record's attribution rule."""
    pooled = {role: _zero() for role in ("arm", "base")}
    for leg in legs.values():
        for role in pooled:
            for key, value in leg[role].items():
                pooled[role][key] += value
    arm, base = pooled["arm"], pooled["base"]
    rates = {role: _per_1000(pooled[role]["reuse"], pooled[role]["searched_moves"]) for role in pooled}
    out: dict[str, Any] = {
        "pooled": pooled,
        "reuse_per_1000": rates,
        "base_total_reuse_per_1000": rates["base"],
        "reject_alarm": arm["reject"] + base["reject"] > 0,
        "threshold_per_1000": THRESHOLD_PER_1000,
    }
    base_rate, arm_rate = rates["base"], rates["arm"]
    if base_rate is None or arm_rate is None:   # _per_1000 is None exactly when an arm has 0 searched moves
        return {**out, "D": None, "assessed": False, "credited_to": AS_MERGED,
                "why": "no observed searched move for an arm"}
    if arm["probe_hits"] + base["probe_hits"] == 0:
        return {**out, "D": None, "assessed": False, "credited_to": AS_MERGED,
                "why": "probe_hits is 0 for both arms: the counters are not shown live"}
    d = base_rate - arm_rate
    return {**out, "D": d, "assessed": True,
            "credited_to": TERMINAL_RULE if d < THRESHOLD_PER_1000 else AS_MERGED,
            "why": f"D {'<' if d < THRESHOLD_PER_1000 else '>='} {THRESHOLD_PER_1000:g} per 1,000 searched moves"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*, git_sha: str, legs: dict[str, tuple[Path, Path, str]]) -> dict[str, Any]:
    """``legs`` maps "A" / "B" to (game log, result JSONL, label)."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", git_sha):
        raise AttributionError(f"--git-sha {git_sha!r}: give the pinned commit, 7 to 40 lowercase hex digits")
    counts: dict[str, dict[str, Any]] = {}
    report_legs: dict[str, Any] = {}
    for leg, (games_path, result_path, label) in legs.items():
        header = read_header(games_path)
        fingerprint = str(header.get("fingerprint"))
        rows, other_commit = select_rows(_jsonl(result_path), label=label, fingerprint=fingerprint,
                                         git_sha=git_sha)
        counts[leg] = leg_counts(leg, rows, requested_games(header, games_path))
        report_legs[leg] = {
            **counts[leg], "label": label, "game_log_fingerprint": fingerprint,
            "rows_used": [{"ts": r.get("ts"), "games": r.get("games"), "resumed_pairs": r.get("resumed_pairs"),
                           "tt_stats_per_seat": r.get("tt_stats_per_seat")} for r in rows],
            "rows_at_another_commit": [{"ts": r.get("ts"), "git_sha": r.get("git_sha")} for r in other_commit],
            "input_sha256": {"games": _sha256(games_path), "result": _sha256(result_path)},
        }
    if not any(entry["rows_used"] for entry in report_legs.values()):
        seen = sorted({str(r["git_sha"]) for entry in report_legs.values() for r in entry["rows_at_another_commit"]})
        raise AttributionError(f"--git-sha {git_sha!r} matches no result row of either leg (their rows are at "
                               f"{', '.join(seen)}); give the commit the legs ran from")
    return {"git_sha": git_sha, "legs": report_legs, **reading(counts)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    p.add_argument("--git-sha", required=True, help="the pinned commit the legs ran from")
    for leg in ("a", "b"):
        p.add_argument(f"--{leg}-games", type=Path, required=True, help=f"leg {leg.upper()}'s --games-out log")
        p.add_argument(f"--{leg}-result", type=Path, required=True, help=f"leg {leg.upper()}'s --out JSONL")
        p.add_argument(f"--{leg}-label", required=True, help=f"leg {leg.upper()}'s --label")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        report = run(git_sha=a.git_sha, legs={"A": (a.a_games, a.a_result, a.a_label),
                                              "B": (a.b_games, a.b_result, a.b_label)})
    except AttributionError as exc:
        print(f"[tt-attribution] REFUSED: {exc}", file=sys.stderr)
        return 2
    atomic_write_text(a.out, json.dumps(report, indent=1, sort_keys=True) + "\n")
    d = report["D"]
    print(f"[tt-attribution] D = {'n/a' if d is None else f'{d:.4f}'} per 1,000 searched moves; "
          f"credited to {report['credited_to']} ({report['why']}); missing share "
          f"A {report['legs']['A']['missing_share']:.4f}, B {report['legs']['B']['missing_share']:.4f}"
          + ("; REJECT ALARM" if report["reject_alarm"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
