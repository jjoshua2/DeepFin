"""Loop-health invariant monitor over a trial's result.json (CPU-only).

Every check guards a failure mode the loop has actually had; a green run
prints one compact line per iteration and exits 0, so this is cron/CI safe.

ALERT (exit 1) — needs action:
  - replay_has_policy_frac < 0.9 (only on iters that actually ingested rows):
    value-only rows entering the window (record_fast_ply_value flipped on /
    live-yaml revert — the 2026-07-02 branch-checkout incident shipped exactly
    this silently). The frac is a per-ITERATION ingest metric, so this catches
    the inflow; rows already in the window persist ~a day after a revert.
  - replay_pmass_gap_share > 0: the KILLED #104 gap-priority sampling knob is
    live again.
  - pid_ema_winrate < 0.35: airbag territory / weak opponent (curriculum
    starvation misfire, 2026-07-05). The HIGH side is a NOTE, not an alert —
    a >0.75 spike is the benign post-restart transient.
  - FEN delivery flatline (only when the window shows FEN seeding is active):
    opening_fenlist_games == 0 for 3+ consecutive iters (total delivery
    stopped), or selfplay_fenlist_games == 0 for 3+ iters while total delivery
    continues (the SF-labelled value-injection sub-stream stopped). Dose 0.02
    => a burst of zeros is drift, a single zero is Poisson noise.
  - train_steps_used == 0 for 2+ consecutive iters: a written 0-step iteration.
    NOTE: the canonical no-games drought suppresses the result.json row
    entirely (the trainable short-circuits and writes nothing), so a row-scan
    cannot see it — use --max-age-min to alert on a stale newest row instead.
  - matching_games < 100: selfplay collapse (demoted to a NOTE on a benign
    post-restart iteration, which the stale_games marker identifies).
  - sf_multipv_checked_frac == 0.0 on an iteration that trained (and the same
    for test_sf_multipv_checked_frac when a holdout eval ran): the SF-desync
    detector is BLIND. `sf_labelled_no_multipv_frac` reads 0.0 both when the
    window is clean and when nothing was inspected, so its companion is the
    only thing that separates the two, and a blind instrument is never healthy.
    This is the alert `sf_rebuild_policy_frac` needed and did not have: it sat
    at a healthy-looking 0.0 through three desync episodes over 25 days because
    `rebuild_sf_targets` defaults False. NOT armed on the RATE yet — see the
    NOTE block below for why and what promotes it.
  - sf_eval_pv_checked_frac == 0.0 on an iteration that trained (and
    test_sf_eval_pv_checked_frac when a holdout eval ran): the same alert for
    the VALUE half of the SF label (`sf_wdl`, 0.45 of the value target), which
    had no detector at all before 2026-08-03. Same two-state ambiguity, same
    rule, and BOTH arms — the policy half has both, and a value column that
    ships into the ruler row but is read by nothing is the P2 asymmetry again.
  - --max-age-min M (opt-in): the newest row's timestamp is older than M
    minutes — result.json has stopped advancing (stall / no-games drought).
  - --bank-max-age-min M (opt-in): the rolling checkpoint bank's newest copy
    (--bank-dir, the daemon's BANK_DIR; default data/salvage/rolling under the
    cwd) is older than M minutes, or the bank holds none.
    bank_rolling_checkpoints.sh runs OUTSIDE the training process and exits for
    good on a failed pass, so its output going stale is the only sign; it once
    lay dead 16 days unnoticed (ledger, 2026-08-17).
  - the daily strength ratchet's newest day wrote no ratchet.csv row at all
    (read from data/ratchet/attempts.csv). The ratchet runs OUTSIDE the
    training process and now stops after a couple of failed attempts rather
    than retrying all day, so that day silently has no strength reading while
    every result.json row stays green.

NOTE (informational): pid_ema_winrate > 0.75 (benign restart spike / difficulty
miscalibration), distributed_stale_games > 0 (benign post-restart marker),
wdl_regret easing >40% in one step (airbag fired), iteration wall-time > 2x
the scanned-range median.

DELIBERATELY NOT AN ALERT YET — `sf_labelled_no_multipv_frac > 0` (the desync
RATE). Its healthy floor is exactly 0.000000, so "any non-zero is an incident"
is the eventual rule, but two known non-zero readings would make it fire on
arrival and get it muted:
  * the TRAIN row reads ~2e-4 while the sub-threshold tail of the quarantined
    window ages out of the ~34 h FIFO, and
  * the `test_` twin reads 0.101305 (194 no-PV rows of 1915 labelled, over the
    2000-row frozen holdout — identical in checkpoint_000474/476/478) and does
    NOT age out at all, because the holdout is frozen until the set is re-cut.
PROMOTION TRIGGER, SCOPED TO THE TRAIN ROW ONLY: arm the rate alert once a live
`progress.csv` row reads `sf_labelled_no_multipv_frac == 0.0` with
`sf_multipv_checked_frac ~ 0.99`. The `test_` twin CANNOT satisfy that trigger
on the current holdout and must not be included in it; re-cutting the holdout
from post-quarantine shards is what would clear it.

The VALUE-half rate (`sf_eval_pv_orphan_frac > 0`) is held back on the SAME
terms, and the decision is stated rather than deferred: its structural floor is
also exactly 0.000000, but the post-quarantine window still carries 34
burst-edge orphan rows over 640 policy-clean shards (3.0e-5), so arming it
today fires on arrival for the same aging-out reason. SAME PROMOTION TRIGGER,
train row only: arm it once a live row reads `sf_eval_pv_orphan_frac == 0.0`
with `sf_eval_pv_checked_frac` at its production level (~0.99 of batch rows;
the poisoned arm of `scripts/sf_no_multipv_probe.py` reads 0.733 because the
no-PV rows fall out of this denominator by construction).

Usage:
  PYTHONPATH=. python3 scripts/loop_health.py                    # newest trial, last 20 iters
  PYTHONPATH=. python3 scripts/loop_health.py --last 50 --no-expect-fenlist
  PYTHONPATH=. python3 scripts/loop_health.py --result-json PATH
  PYTHONPATH=. python3 scripts/loop_health.py --bank-dir BANK_DIR --bank-max-age-min 400  # + the banker
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

from chess_anti_engine.tune.result_keys import row_counter, row_counter_opt
from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults, load_yaml_file
from scripts.trial_paths import latest_result_path


def parse_outcome_stats(raw: str) -> dict[str, int]:
    """outcome_stats is a pipe-delimited 'key=value|key=value' string."""
    out: dict[str, int] = {}
    for pair in raw.split("|"):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            continue
    return out


def blind_desync_detector_alerts(row: dict) -> list[str]:
    """ALERT when the SF-desync detector inspected NOTHING on a row that ran.

    ``sf_labelled_no_multipv_frac`` reports 0.0 for two opposite states — a
    clean window, and a window it could not see (``has_sf_multipv_raw`` absent
    from the batch, or no SF-labelled rows in it at all). Only
    ``sf_multipv_checked_frac`` separates them, so reading the rate without it
    reproduces the exact defect the column was added to end: its predecessor
    ``sf_rebuild_policy_frac`` sat at a healthy-looking 0.0 through three
    desync episodes over 25 days because ``rebuild_sf_targets`` defaults False.
    A blind instrument is never healthy, and unlike the rate this has no
    false-alarm risk today, so it is armed now.

    Three guards, each closing a way this could fire on a non-incident:

    * an ABSENT column is silent. Every ``result.json`` row written before the
      column shipped lacks it, and "the key is not there" is a schema fact, not
      a blindness reading.
    * the train-side check requires ``train_steps_used > 0``. With no train
      phase the reporter publishes the dataclass DEFAULT 0.0, which is not a
      measurement; the zero-steps state has its own alert.
    * the holdout check requires ``test_size > 0``. A row with no eval carries
      NaN (never equal to 0.0) — but the eval is legitimately dark for the two
      iterations after every restart, so this is pinned on the row's own
      evidence that a pass ran rather than on NaN behaviour.

    Four checks, not two: the POLICY half and the VALUE half each get a train
    arm and a holdout arm, on identical terms.
    """
    out: list[str] = []

    def _f(key: str) -> float | None:
        v = row.get(key)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    steps = _f("train_steps_used")
    train_checked = _f("sf_multipv_checked_frac")
    if train_checked is not None and steps is not None and steps > 0 and train_checked == 0.0:
        out.append(
            "sf_multipv_checked_frac=0.0 on a trained iteration — the SF-desync "
            "detector inspected NOTHING (has_sf_multipv_raw missing from the "
            "batch, or no SF-labelled rows at all). sf_labelled_no_multipv_frac"
            f"={_f('sf_labelled_no_multipv_frac')} above it is UNMEASURED, not "
            "clean; on the production window checked_frac sits near 0.99"
        )

    test_size = _f("test_size")
    test_checked = _f("test_sf_multipv_checked_frac")
    if (
        test_checked is not None and test_size is not None
        and test_size > 0 and test_checked == 0.0
    ):
        out.append(
            "test_sf_multipv_checked_frac=0.0 on an iteration that scored "
            f"{int(test_size)} holdout rows — the ruler's own desync detector is "
            "blind, so test_sf_labelled_no_multipv_frac says nothing about "
            "whether the frozen set is contaminated"
        )

  # The VALUE half, armed on exactly the same terms and for the same reason.
  # `sf_eval_pv_orphan_frac` reads 0.0 both when the value labels are sound and
  # when the host never derived the flags (a batch path that skipped
  # `_prepare_host_arrays`, or a shard set without `sf_label_meta`), and only
  # `sf_eval_pv_checked_frac` separates those. Leaving the value column
  # unwatched while watching the policy one would recreate the P2 asymmetry
  # this instrument exists to end.
    value_checked = _f("sf_eval_pv_checked_frac")
    if value_checked is not None and steps is not None and steps > 0 and value_checked == 0.0:
        out.append(
            "sf_eval_pv_checked_frac=0.0 on a trained iteration — the VALUE-half "
            "desync detector inspected NOTHING (sf_label_meta absent, or the "
            "host flags were never derived). sf_eval_pv_orphan_frac"
            f"={_f('sf_eval_pv_orphan_frac')} above it is UNMEASURED, not clean, "
            "and sf_wdl is 0.45 of the trained value target"
        )

  # BOTH arms, matching the policy half. The columns already ship into
  # `_TEST_METRIC_KEYS`, so leaving the holdout arm unread would publish a
  # value-half number that nothing consumes — a small instance of the exact
  # asymmetry P2 exists to end, one layer up in the thing that reads the
  # columns. The holdout is the ruler, and the ruler's own value labels being
  # detached is the failure mode that made the frozen set 10.13% contaminated
  # on the POLICY half without anyone noticing until it was re-gated offline.
    test_value_checked = _f("test_sf_eval_pv_checked_frac")
    if (
        test_value_checked is not None and test_size is not None
        and test_size > 0 and test_value_checked == 0.0
    ):
        out.append(
            "test_sf_eval_pv_checked_frac=0.0 on an iteration that scored "
            f"{int(test_size)} holdout rows — the ruler's own VALUE-half desync "
            "detector is blind, so test_sf_eval_pv_orphan_frac says nothing "
            "about whether the frozen set's sf_wdl labels are detached"
        )
    return out


def check_row(
    row: dict,
    prev: dict | None,
    median_iter_s: float,
    *,
    fen_total_alert: bool,
    fen_selfplay_alert: bool,
    steps_zero_streak: int,
) -> tuple[list[str], list[str]]:
    """Pure invariant logic for one iteration -> (alerts, notes).

    FEN alerts are decided in main() (they need window-level state — whether
    seeding is active at all) and passed in as booleans, so this stays a pure,
    testable function of one row plus the caller's precomputed streak flags.
    """
    alerts: list[str] = []
    notes: list[str] = []

    stale = row.get("distributed_stale_games")
    stale_n = int(stale) if stale is not None else 0
    games = row_counter_opt(row, "matching_games")
    games_n = games if games is not None else 0
    # "Stale" used to be treated as PROOF of a restart, which is why a frozen
    # worker fleet hid here for days (2026-07-24): every iteration looked like
    # a restart and got the benign reading.
    #
    # A single iteration cannot tell the two apart — a real restart also strands
    # in-flight games under the previous sha while matching is still ramping.
    # What separates them is PERSISTENCE: a restart is one-off, whereas workers
    # pinned to an old model_sha keep outproducing the matching count every
    # iteration. So stale>matching twice running is the alert; once is a note.
    stale_outruns = stale_n > 0 and games_n > 0 and stale_n > games_n
    prev_stale = int(prev.get("distributed_stale_games") or 0) if prev else 0
    prev_games = row_counter(prev, "matching_games") if prev else 0
    prev_outruns = prev_stale > 0 and prev_games > 0 and prev_stale > prev_games
    workers_frozen = stale_outruns and prev_outruns
    is_restart_iter = stale_n > 0 and not workers_frozen

    # Value-only-row inflow. Guarded on actual ingest AND on a strictly-positive
    # frac: the producer emits exactly 0.0 both for an empty has_policy
    # denominator (shards missing the flag) and a genuine but total flood; a
    # real record_fast_ply_value flood is ~0.25 (has SOME full plies), so
    # `0 < frac < 0.9` catches the flood without the missing-field false alarm.
    ingested = row.get("replay_positions_ingested")
    if ingested is None:
        ingested = row_counter_opt(row, "matching_positions")
    hp = row.get("replay_has_policy_frac")
    if hp is not None and ingested is not None and int(ingested) > 0 and 0.0 < float(hp) < 0.9:
        alerts.append(f"has_policy_frac={float(hp):.3f} <0.9 on {int(ingested)} ingested rows — "
                      "value-only rows entering the window "
                      "(record_fast_ply_value on? live-yaml revert?)")
    gap = row.get("replay_pmass_gap_share")
    if gap is not None and float(gap) > 1e-3:
        alerts.append(f"replay_pmass_gap_share={float(gap):.4f} >0 — "
                      "KILLED #104 gap-priority sampling knob live again")
    if fen_total_alert:
        alerts.append("opening_fenlist_games=0 for 3+ consecutive iters — "
                      "FEN seeding stopped delivering entirely")
    if fen_selfplay_alert:
        alerts.append("selfplay_fenlist_games=0 for 3+ iters — "
                      "the SF-labelled value-injection sub-stream stopped")
    wr = row.get("pid_ema_winrate")
    # 0.0 is the reported fallback when the PID controller is inactive, not a
    # real winrate — require strictly positive so a PID-disabled run isn't red.
    if wr is not None and 0.0 < float(wr) < 0.35:
        alerts.append(f"pid_ema_winrate={float(wr):.3f} <0.35 — airbag territory / weak opponent")
    if steps_zero_streak >= 2:
        alerts.append(f"train_steps_used=0 for {steps_zero_streak} consecutive iters — ingest drought")
    alerts.extend(blind_desync_detector_alerts(row))
    if games is not None and games_n < 100:
        # Workers are still spinning up on the first post-restart iteration, so a
        # low count there is benign (the tool's own stale-games NOTE) — demote.
        if is_restart_iter:
            notes.append(f"matching_games={games_n} <100 on a restart iter — "
                         "benign (workers spinning up)")
        else:
            alerts.append(f"matching_games={games_n} <100 — selfplay collapse")

    if wr is not None and float(wr) > 0.75:
        notes.append(f"pid_ema_winrate={float(wr):.3f} >0.75 — likely benign "
                     "(post-restart spike / difficulty miscalibration), not airbag")
    if is_restart_iter:
        notes.append(f"stale_games={stale_n} — expect a benign winrate spike (restart artifact)")
    if workers_frozen:
        # NOT "discarded", and usually NOT frozen workers. `_process_shard` calls
        # `_ingest_train_arrays` UNCONDITIONALLY, *before* the
        # `model_sha in accepted_model_shas` check (distributed_runtime.py), so a
        # stale shard still lands in the replay buffer. stale/matching is an
        # accounting split for the wait-loop target, not a data-loss ratio.
        #
        # What a sustained high ratio actually means is that iterations are SLOW
        # relative to game production: the workers keep generating while the
        # trainer takes longer, so the surplus arrives under a sha that has aged
        # out. Measured 2026-07-26 (iters 34-37): 74-78% stale with all four
        # workers demonstrably switching shas normally, driven entirely by a
        # concurrent arena stretching iterations 578s -> 3114s.
        #
        # The old text asserted mass data loss and frozen workers. Both were
        # false, and it is exactly the kind of confident-but-wrong diagnosis that
        # sends a session chasing a phantom (see the dole-cap incident, method
        # rule 1). Report the ratio and the real question instead.
        alerts.append(
            f"stale_games={stale_n} > matching_games={games_n} for 2+ iters — "
            "iterations are slow relative to game production, so surplus games "
            "arrive under an aged-out sha. Data is NOT lost (stale shards are "
            "still ingested) and views-targeting rescales steps to compensate — "
            "check train_views_actual held near its target, then find what is "
            "stretching the iteration (concurrent GPU work? ingest stall?)"
        )
    elif stale_outruns:
        notes.append(
            f"stale_games={stale_n} > matching_games={games_n} — benign if this "
            "follows a restart; an alert if it repeats next iteration"
        )
    if prev is not None:
        r0, r1 = prev.get("wdl_regret"), row.get("wdl_regret")
        if r0 is not None and r1 is not None and float(r0) > 0.0 and float(r1) > 1.4 * float(r0):
            notes.append(f"wdl_regret eased {float(r0):.4f}->{float(r1):.4f} (>40% step) — airbag fired?")
    t = row.get("time_this_iter_s")
    if t is not None and median_iter_s > 0 and float(t) > 2.0 * median_iter_s:
        notes.append(f"iter took {float(t):.0f}s > 2x median {median_iter_s:.0f}s")
    return alerts, notes


def load_rows(path: Path, last: int) -> list[dict]:
    """Parse the last ``last`` rows of result.json, tolerating a torn tail line.

    Streams the file through a bounded deque so a long-running result.json is
    not materialized in full; a cron read can land while Ray is mid-append, so
    an unparseable line is skipped with a stderr note rather than crashing. A
    small buffer over ``last`` covers a torn/blank tail line without dropping a
    real row from the requested window.
    """
    from collections import deque

    with open(path, encoding="utf-8") as f:
        tail = deque(f, maxlen=last + 4)
    rows: list[dict] = []
    n = len(tail)
    for i, line in enumerate(tail):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == n - 1:
                print(f"[loop_health] skipped a torn trailing line in {path} "
                      "(live append in progress)", file=sys.stderr)
            else:
                print(f"[loop_health] skipped an unparseable line in {path}",
                      file=sys.stderr)
    return rows[-last:]


def _live_fen_dose(path: Path) -> tuple[int | None, float | None]:
    """Read the FEN-seeding dose from the live yaml, or ``(None, None)``.

    Returns ``None`` for anything it cannot read with confidence — a missing
    file, bad yaml, or an absent key. The caller only ever uses a confident
    ``0`` to SUPPRESS an alert, so every failure path here is safe by
    construction: worst case the auto-detect keeps deciding.
    """
    try:
        config = flatten_run_config_defaults(load_yaml_file(path))
    except Exception:
        return (None, None)
    # Use the same root/nested precedence as the training configuration. Both
    # values must be explicit evidence before a zero dose can silence alerts.
    dole = config.get("opening_fen_dole_per_iter")
    prob = config.get("opening_fen_prob")
    if dole is None or prob is None or isinstance(dole, bool) or isinstance(prob, bool):
        return (None, None)
    try:
        dose, probability = float(dole), float(prob)
    except (TypeError, ValueError, OverflowError):
        return (None, None)
    if (not math.isfinite(dose) or dose < 0 or not dose.is_integer()
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        return (None, None)
    return (int(dose), probability)


def ratchet_gap_alerts(path: Path) -> list[str]:
    """ALERT when the newest day in the ratchet's attempt ledger produced no row.

    ``scripts/daily_gate_ratchet.sh`` bounds a bad day to a few attempts and
    then stops (exit 5), which is what keeps a muted instrument from becoming an
    all-day GPU retry storm. The cost of stopping is that the day ends with NO
    strength measurement and nothing running says so: ``ratchet.csv`` simply has
    no row for that date, which is exactly "a dead instrument reading as a null
    result" one level out. The attempt ledger is the record that distinguishes
    them — this is the automated reader that makes it a control rather than a
    file nobody opens.

    A missing ledger is NOT an alert: the ratchet may legitimately never have
    run (fresh box, training down all day). Whether the ratchet fires at all is
    invariant L1's question, not this one.
    """
    import csv

    if not path.exists():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("date")]
    except (OSError, csv.Error):
        return []
    if not rows:
        return []
    newest = max(r["date"] for r in rows)
    today = list(filter(lambda r: r["date"] == newest, rows))

    def _int(row: dict, key: str) -> int:
        try:
            return int(str(row.get(key) or 0))
        except ValueError:
            return 0

    if any(_int(r, "rows") > 0 for r in today):
        return []
    last = today[-1]
    gave_up = str(last.get("rc") or "") == "5"
    return [
        f"the daily strength ratchet wrote NO row on {newest} after "
        f"{len(today)} attempt(s) "
        f"({'gave up: not retryable' if gave_up else 'last attempt still retryable'}; "
        f"reason {last.get('reason') or '?'}) — that day has no strength "
        f"measurement, and an absent row is not a null result. See {path}"
    ]


# What bank_rolling_checkpoints.py commits last into every copy it makes. Its mtime is when
# that copy was made: a trim and a restore rename it without touching it.
_BANK_PROVENANCE = ".bank-provenance.json"
# The daemon's default BANK_DIR, but resolved against THIS command's cwd (the daemon resolves it
# under its own checkout), so --bank-dir should name the daemon's BANK_DIR.
_DEFAULT_BANK_DIR = Path("data/salvage/rolling")


def bank_staleness_alerts(bank: Path, max_age_min: float, now: float | None = None) -> list[str]:
    """ALERT when the rolling checkpoint bank's newest copy is older than ``max_age_min``.

    ``scripts/bank_rolling_checkpoints.sh`` runs outside the training process and exits, for
    good, on every failed pass except a new checkpoint still being written (exit 75): an I/O
    error, a source that changed, and its two loud stops (no KEEP slot left to publish into, or
    new copies that no longer verify while entries over KEEP cannot be trimmed). Nothing
    restarts it and result.json stays green, so a bank that stops growing is the only sign. The
    frozen ledger's 2026-08-17 entry records it dead for 16 days, noticed by nobody, and asked
    for exactly this check.

    A daemon that is alive but retries every poll (exit 75: an eligible checkpoint dir that never
    got trainer.pt, after a crash mid-save, blocks every pass until it is pruned) shows the same
    way, with ``TEMPORARY SOURCE`` in its log instead of ``[bank] ERROR:``.

    Opt-in, so a bank that is missing, cannot be listed or holds no copy is an alert too. A copy
    is a ``bank_*`` dir with a committed provenance; its age is that file's mtime. A new bank,
    and a training run that stops checkpointing (a deliberate pause included), trip this as well
    until the next copy, as a stall trips ``--max-age-min``.
    """
    now = time.time() if now is None else now
    try:
        stamps = []
        for entry in bank.iterdir():
            if not entry.name.startswith("bank_"):
                continue
            try:
                stamps.append(((entry / _BANK_PROVENANCE).lstat().st_mtime, entry.name))
            except OSError:
                continue  # not a committed copy (mid-trim, legacy), or unreadable: not evidence of banking
    except OSError as exc:
        return [(f"the rolling checkpoint bank {bank} cannot be listed ({exc}): nothing shows that "
                 "bank_rolling_checkpoints.sh is banking")]
    if not stamps:
        return [(f"the rolling checkpoint bank {bank} holds no committed copy: nothing shows that "
                 "bank_rolling_checkpoints.sh is banking")]
    newest, name = max(stamps)
    age_min = (now - newest) / 60.0
    if age_min <= max_age_min:
        return []
    return [(f"the rolling checkpoint bank's newest copy ({name}) is {age_min:.0f} min old "
             f"(> {max_age_min:.0f}) — bank_rolling_checkpoints.sh has probably stopped (it exits on a "
             "failed pass and nothing restarts it: look for '[bank] ERROR:' in its stderr), or it "
             "retries every poll (exit 75: 'TEMPORARY SOURCE' in its log, e.g. a checkpoint dir that "
             "never got trainer.pt), or training stopped checkpointing. Recovery: docs/operations.md. "
             f"Bank: {bank}")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-json", type=Path, default=None,
                    help="trial result.json (default: newest under $TRAIN_WORK_DIR/tune)")
    ap.add_argument("--last", type=int, default=20, help="iterations to scan (default 20, min 1)")
    ap.add_argument("--expect-fenlist", action=argparse.BooleanOptionalAction, default=None,
                    help="force the FEN-delivery check on/off; default auto-detects from whether "
                         "the scanned window ever delivered a FEN game (so non-FEN trials are green)")
    ap.add_argument("--ratchet-attempts", type=Path,
                    default=Path("data/ratchet/attempts.csv"),
                    help="the daily ratchet's attempt ledger; alerts when its newest day "
                         "produced no CSV row at all (the day has no strength reading). "
                         "A missing file is silent — see ratchet_gap_alerts.")
    ap.add_argument("--max-age-min", type=float, default=None,
                    help="alert if the newest row's timestamp is older than this many minutes "
                         "(catches the no-games drought / stall, which writes no result row). "
                         "Off by default — set it to the expected iteration cadence x ~2.")
    ap.add_argument("--bank-max-age-min", type=float, default=None,
                    help="alert if the rolling checkpoint bank's newest copy is older than this many "
                         "minutes, or it holds none (bank_rolling_checkpoints.sh exits for good on a "
                         "failed pass). Off by default — set it to about twice the usual gap between "
                         "two copies (checkpoints whose index is a multiple of the daemon's EVERY), "
                         "and at least that gap plus the daemon's SLEEP (900 s by default).")
    ap.add_argument("--bank-dir", type=Path, default=None,
                    help="the bank --bank-max-age-min reads: pass the daemon's BANK_DIR. The default, "
                         f"{_DEFAULT_BANK_DIR}, is resolved against this command's cwd, the daemon's "
                         "under its own checkout. Refused without --bank-max-age-min, which alone "
                         "turns the check on.")
    ap.add_argument("--live-config", type=Path, default=Path("configs/pbt2_small.yaml"),
                    help="live yaml, consulted ONLY to downgrade the FEN-delivery alerts when "
                         "seeding is deliberately disabled there (dole 0 and prob 0). Never used "
                         "to raise an alert, so a missing or unreadable file just leaves the "
                         "auto-detect in charge. NOT params.json: that is the trial's LAUNCH "
                         "config and goes stale the moment a live reload lands (2026-07-26 it "
                         "still read dole=1/retire_307 while the live yaml was 0/retire_35).")
    args = ap.parse_args()
    if args.last < 1:
        sys.exit("--last must be >= 1")
    if args.bank_dir is not None and args.bank_max_age_min is None:
        # Accepted and ignored, it read as a watched bank: a 600-minute-stale bank printed green
        # (follow-up review r3 of #1652, m2).
        ap.error("--bank-dir does nothing without --bank-max-age-min, which turns the bank check on")

    path = args.result_json or latest_result_path(required=True)
    assert path is not None  # required=True raises rather than returning None
    rows = load_rows(path, args.last)
    if not rows:
        sys.exit(f"no iterations in {path}")

    per_iter_stats = [parse_outcome_stats(str(r.get("outcome_stats") or "")) for r in rows]

    # FEN check is armed only when seeding is actually active in this window
    # (--expect-fenlist forces it either way). A non-FEN trial never delivers,
    # so it stays green instead of false-alerting.
    # Both seed kinds count as delivery (plain + blame-backed decision-point
    # seeds emit their own per-source keys).
    def _fen_total(s: dict, prefix: str) -> int:
        return int(s.get(f"{prefix}_fenlist_games", 0)) + int(
            s.get(f"{prefix}_fenlist_backed_games", 0))

    seen_total_fen = any(_fen_total(s, "opening") > 0 for s in per_iter_stats)
    # --expect-fenlist forces the check on/off; otherwise auto-detect from
    # whether the window ever delivered. When forced on, the alerts must fire
    # even over a window that never delivered (that IS the outage the override
    # exists to catch), so fen_expected is the ONLY gate below — the seen_*
    # signals are not ANDed into the alert conditions.
    fen_expected = args.expect_fenlist if args.expect_fenlist is not None else seen_total_fen
    # An explicit --expect-fenlist always wins; otherwise, seeding that is
    # deliberately OFF in the live yaml is not an outage. Without this the tool
    # fires two ALERTs every iteration for an intended config, "ALERTS PRESENT"
    # latches on permanently, and a real alert becomes invisible — the failure
    # mode is not a missed message, it is a monitor nobody reads any more.
    fen_off_reason = ""
    if args.expect_fenlist is None and fen_expected:
        dole, prob = _live_fen_dose(args.live_config)
        if dole == 0 and prob == 0.0:
            fen_expected = False
            fen_off_reason = (f"seeding is OFF by config in {args.live_config} "
                              "(opening_fen_dole_per_iter 0, opening_fen_prob 0.0) — "
                              "FEN-delivery checks suppressed, not an outage")

    times = sorted(float(r["time_this_iter_s"]) for r in rows if r.get("time_this_iter_s"))
    median_iter_s = statistics.median(times) if times else 0.0

    any_alert = False
    total_fen_zero = 0
    selfplay_fen_zero = 0
    steps_zero_streak = 0
    prev: dict | None = None
    for row, stats in zip(rows, per_iter_stats, strict=True):
        total_fen = _fen_total(stats, "opening")
        selfplay_fen = _fen_total(stats, "selfplay")
        total_fen_zero = 0 if total_fen > 0 else total_fen_zero + 1
        # Count the selfplay-substream streak purely on selfplay delivery — do
        # NOT reset it on a total-zero iter, or a bursty total stream with
        # isolated zeros would forever re-arm the counter and mask a dead
        # substream (the substream is a subset of total, so a real total outage
        # trips this too, which is fine).
        selfplay_fen_zero = 0 if selfplay_fen > 0 else selfplay_fen_zero + 1
        sv = row.get("train_steps_used")
        steps_zero_streak = steps_zero_streak + 1 if (sv is not None and int(sv) == 0) else 0

        fen_total_alert = fen_expected and total_fen_zero >= 3
        fen_selfplay_alert = fen_expected and selfplay_fen_zero >= 3

        alerts, notes = check_row(
            row, prev, median_iter_s,
            fen_total_alert=fen_total_alert, fen_selfplay_alert=fen_selfplay_alert,
            steps_zero_streak=steps_zero_streak,
        )
        it = row.get("training_iteration", "?")
        print(f"iter {it}: wr_ema={float(row.get('pid_ema_winrate') or 0):.3f} "
              f"regret={float(row.get('wdl_regret') or 0):.4f} "
              f"games={row_counter(row, 'matching_games')} "
              f"fen={total_fen}(self {selfplay_fen}) "
              f"steps={int(row.get('train_steps_used') or 0)} "
              f"window={int(row.get('replay') or 0)} "
              f"t={float(row.get('time_this_iter_s') or 0):.0f}s")
        for a in alerts:
            any_alert = True
            print(f"  ALERT: {a}")
        for n in notes:
            print(f"  NOTE:  {n}")
        prev = row

    # Opt-in staleness: the no-games drought writes no new row, so it shows up
    # as the newest row's timestamp going stale rather than as a scanned value.
    if args.max_age_min is not None:
        ts = rows[-1].get("timestamp")
        if ts is not None:
            age_min = (time.time() - float(ts)) / 60.0
            if age_min > args.max_age_min:
                any_alert = True
                print(f"  ALERT: newest row is {age_min:.0f} min old "
                      f"(> {args.max_age_min:.0f}) — result.json not advancing "
                      "(stall / no-games drought)")

    # The strength ruler's own outage, which no result.json row can show: the
    # ratchet runs outside the training process, so a day it gave up on leaves
    # result.json perfectly green.
    for a in ratchet_gap_alerts(args.ratchet_attempts):
        any_alert = True
        print(f"  ALERT: {a}")

    # The checkpoint banker's outage, which no result.json row can show either.
    if args.bank_max_age_min is not None:
        for a in bank_staleness_alerts(args.bank_dir or _DEFAULT_BANK_DIR, args.bank_max_age_min):
            any_alert = True
            print(f"  ALERT: {a}")

    # Say WHY a check is off. A silently suppressed check is indistinguishable
    # from one that passed, which is how a real outage hides behind an intended
    # config.
    if fen_off_reason:
        print(f"\nSUPPRESSED: {fen_off_reason}")
    print(f"\n{'ALERTS PRESENT' if any_alert else 'all invariants green'} "
          f"({len(rows)} iters scanned, fen_check={'on' if fen_expected else 'off'}, {path})")
    sys.exit(1 if any_alert else 0)


if __name__ == "__main__":
    main()
