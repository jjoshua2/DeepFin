"""Every registered number of run VP, and nothing else. The record's block of registered values names each constant
(docs/experiments/2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md); tests/test_vp_record.py ties the two.

A change here is a change of the registration: it goes into a commit before the claim, with the record's row.
"""

from __future__ import annotations

from typing import Any

# ── The lines ──────────────────────────────────────────────────────────────

N = 48  # generations of A and B
N_H = 29  # H's: about the same time
# H's change of A's collect. Six processes are A's and B's.
H_COLLECT: dict[str, int] = {"sims": 200, "fast_sims": 32, "collect_procs": 4}
# B's train settings. The parent's outcome weight is 1.0, so a search weight of 1.0 is a half: B_MIX is what must be realised.
B_TRAIN: dict[str, Any] = {"value_search_weight": 1.0, "value_search_source": "survivor_q", "value_draw_source": "net"}
B_MIX = 0.5

# ── Run level: the same in every line, set at the fork ─────────────────────

# The cross-ply leaf cache is this one value. Per-board rounds need a target batch of 1 beside them and a band of their own
# for the evaluator's calls: until one is registered the claim refuses them (vp_checks.admissible_run).
RUN_COLLECT: dict[str, Any] = {
    "q_spread_floor": 2.0, "gumbel_target_batch": 64, "topk": 16, "sf_labels": False, "sf_nodes": 1,
    "resign_threshold": -0.93, "gumbel_leaf_cache_entries": 0, "gumbel_per_board_rounds": False}
SKIP_RESUME_FILES: bool = True
CARRY_GAMES: bool = False
# No pre-launch smoke is run. The coordinator waived it on the condition that every line walks the real phase code on a tiny
# net (tests/test_vp.py). The claim refuses when this is not True.
SMOKE_WAIVED: bool = True
CLAIM_MIN_GIB = 120  # the claim needs its whole projected use above the floor, and never less than this
DISK_FLOOR_GIB = 40  # below this the run pauses (exit 75), between two jobs or inside one

# The amendment of 2026-12-22: the one stopped run this table goes on from (scripts/vp_continue.py), its start record, all of
# its records, the last generation of each line it sealed, and the job whose failure stopped it; and the one run, in the same
# bank, that goes on from it.
CONTINUES: dict[str, Any] = {
    "run": "VP-20261221", "start_sha256": "b7251780b038a7612bd5007e54219a1ee331b73d4c18605387af218a360c2e11",
    "records_sha256": "95c99f730561cb27ecf6b79abaa445dd7f597c17bb5a3766f700e51c59e281e4",
    "sealed": {"A": 471, "B": 471, "H": 461}, "failed": "A-472", "as": "VP-20261222"}

# ── The live proofs ────────────────────────────────────────────────────────

SEARCH_SEEN_MIN = 0.98  # least share of the rows B's loss saw whose value target held the search's value, by its own count
# B's first value loss and A's, of the same games from the same net, differ by more than this. A phase repeated on the same
# rows from the same state gives the same weights, so a lost search value would give A's loss exactly.
LOSS_APART = 0.00001
SURVIVOR_MIN, FALLBACK_MAX = 0.98, 0.02  # shares of B's training rows
TARGET_APART, TARGET_APART_MIN = 0.05, 0.5  # the largest difference of one probability, and the least share of rows above it
FULL_VISITS_MIN = 0.95  # least share of a collect's full rows whose root visits are exactly the line's own count
CALLS_SAME, CALLS_MORE = (0.8, 1.25), 1.25  # evaluator calls a ply against F-447's: A and B within, H above

# ── Stops ──────────────────────────────────────────────────────────────────

# B's averaged net: the mean absolute change of P(win) - P(loss) from the generation before, on the first positions of the
# parent line's probe file.
DRIFT_MAX, DRIFT_POSITIONS = 0.3, 256
DRIFT_PROBE = "8a151e6cb216003d784a0804fdf233c41c4e07b21f08dab21570a8840be1cfae"

# ── The panel ──────────────────────────────────────────────────────────────

MIN_SEALED = {"B": 24, "H": 15}  # an arm that ended early is read only with at least this many sealed ones before the last
LADDER = ("n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096")  # at both depths
START_RUNG = {"100": "n768", "256": "n1024"}
PILOT_CHUNKS = (16, 17)
ON_POINT = ("B",)  # taken on the better point estimate too; H needs a CLEAR GAIN
BOTH_CLEAR = "B"  # leads when both arms read CLEAR GAIN, whatever their points: it costs nothing extra
# (path under the bank, sha256): built by scripts/vp_openings.py.
BOOK: tuple[str, str] = ("openings_vp/vp_2400.jsonl", "e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c")
# VN's own reading of its H against its M at 256 simulations, for the pooled reading (reported only).
VN_H: dict[str, Any] = {"point": 15.893482340443281, "se": 8.03300734291144,
                        "decision_sha256": "35f7a3fdf839a3616ee1a2920196d8da5bdec0b5aa3add7662b720864a284988"}
