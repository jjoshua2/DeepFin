# UCI engine GPU-window measurements (2026-12-03 to 12-04)

- **What this is.** An index of the UCI engine readings banked in nine GPU windows. They ran between fast-volume
  stages, one engine process at a time, with the SL base (`a39f900c…`) under default UCI options unless a line says
  otherwise.
- **What it is not.** These are engine correctness, latency and speed readings, not RL-loop measurements. The RL-loop
  evidence log covers RL work only by its header, so the readings are indexed here; Table 3 of that log carries one
  pointer row to this record.
- **Status.** Every line below is *diagnostic*: no pre-committed rule, and no claim about playing strength.
- **Source.** Every number is copied from the bank.
- **Pre-review heads.** Windows 6–8 measured the PR heads before review. #1730, #1733 and #1734 then took 1 / 3 / 4 more
  PR commits before merging, including a code change in #1733 (`fd39ffe46`). Window 9 re-ran only the #1727 / #1734,
  #1735 and #1732 / #1736 cells on main. **The merged #1730 and #1733 code has not been re-measured on the GPU:** that is
  an open GPU debt.

**Bank:** `~/chess-artifacts/operations/uci-gpu-window-20261203/`. Manifest `~/chess-artifacts/operations/uci-gpu-window-20261203/SHA256SUMS` [`763cec16`]
(456 files; it verifies). The plans, commands and readings are in `~/chess-artifacts/operations/uci-gpu-window-20261203/README.md` [`50c8b92a`].

**Instruments:**
- `evcall_probe.py` times every outermost device-evaluator call.
- `drive.py` banks every UCI line with a monotonic timestamp.
- `w5.py` and the `w*_check.py` scripts judge the frozen `goes.jsonl` / `uci.jsonl`.

## Windows 1–2 (12-03, 15:10–16:15 EST): main `b4af30742`

- **M1, device-call durations vs the fixed stall limits** (#1706), from `m1_summary.json` [`ae934056`]:
  - steady play, 357 goes of `go movetime 1000`: 15,562 calls, p50 / p99 / p99.9 / max 12.5 / 26.1 / 26.7 / 49.7 ms;
  - `ucinewgame` + first go: 44 calls, max 51.7 ms;
  - under 16 busy loops: 6,086 calls, max 31.5 ms, and nps about 6 % lower;
  - smallest margin: ×4.8 to the 0.25 s stop-stall floor;
  - on one device the pool / rpg / runner brackets timed 0 calls;
  - warm-cache cold start: 4 calls over 1 s per run, 13.0–16.6 s, all first calls at a new batch size.
- **M1c, empty compile cache:** first call per shape 103.4–130.5 s over 2 runs. Both runs were killed by the 470 s cap
  after 3–4 of about 15 shapes, so the whole cold start was not measured to the end. Issue #1721 was filed from this
  reading; its title quotes these numbers, but the bank README does not name it.
- **M2, `OMP_WAIT_POLICY=PASSIVE` vs default,** from `m2_summary.json` [`a43eea54`]:
  - nps ratio per pair 0.996 / 1.025 / 0.952;
  - CPU ratio 0.9975 / 0.9975 / 1.000;
  - default-arm nps 12,774–14,410 across processes;
  - 1.00 CPU-s per wall-s in both arms;
  - bank verdict: do not set PASSIVE.
- **M3, stop latency over 200 cycles** (`m3_summary.json` [`22ac42aa`]): stop→bestmove p50 / p99 / max
  15.9 / 44.8 / 134.3 ms; 200 / 200 non-null bestmoves.
- **M4, PR #1708's GPU command as written** (`m4/gaps.json` [`790cceb3`]):
  - pool: 4,078 calls, max 76.3 ms, 0 calls over 0.25 s or 1 s, frozen max 1.07 ms;
  - runner: 6 calls, max 77.4 ms.
- **M5, short movetime,** 12 goes each (`m5_summary.json` [`506d7405`]):

  | movetime | median nodes | median go→bestmove |
  |---|---|---|
  | 50 ms | 16 | 12.8 ms |
  | 100 ms | 366 | 65.1 ms |
  | 200 ms | 1,832 | 164.4 ms |

  So 74 % and 35 % of the movetime go unused at 50 and 100 ms, and 18 % at 200 ms. This reading led to #1722.

## Window 3 (16:24–17:57): main `b4af30742` + a local uncommitted slack patch (#1722)

- **Source:** `w3_summary.json` [`eebd9b8f`]; the patch is banked as `w3_local_patch.diff` and was reverted after the
  runs.
- **Movetime gos:** 7,200 at 50 / 100 / 200 / 500 ms, 0 overruns.
- **Fallbacks by option:**
  - A (deadline N − 30, today's behaviour): 0, idle and under load;
  - B (N − 16): 1 watchdog + 1 knock-on idle, 4 watchdog under load;
  - E (N − 8): 53 idle, 90 under load.
- **Clock control:** at 2 s + 20 ms, MoveOverheadMs 16 gives ×5 nodes with 0 fallbacks (idle only).
- **Posted on #1722.**

## Window 4 (16:58–17:58): main `b4af30742`, clean; MoveOverheadMs 30 / 16 / 10 on game-like clock sequences

- **Source:** `w4_summary.json` [`ac198850`].
- **Clock safety:** 22,443 clocked gos; 0 flag falls and 0 answers with < 10 ms left, in every cell.
- **Nodes p50 at overhead 30 / 16 / 10:**
  - 2 s + 20 ms: 34 / 74 / 126 idle, 16 / 45 / 74 busy;
  - 10 s + 100 ms: 2,737 / 3,298 / 3,249 idle;
  - no clear change at 60 s, 1 s + 0 or 0.5 s + 20 ms.
- **Fallbacks:**
  - one `first_legal` at 2 s busy, overhead 30: a go arrived 0.3 ms after the previous bestmove, which led to **#1726**;
  - one watchdog answer at 10 s busy, overhead 10.
- **Posted:** #1722 comment 7394985806.

## Window 5 (18:05–18:48): main `f22bcddd5`; GPU checks owed by the UCI PRs merged since 12-01

Judged by `w5_check.py`: `w5_check_mate.json` [`53890aa4`], `w5_check_lead.json` [`a5ea681b`], `w5_check_tiny.json` [`8bc61d1d`],
`w5_check_tb.json` [`6f688636`].

- **Mate hunt (#1694, #1713), 640 gos:**
  - The invariants held on every go that had a final block. A go that printed `score mate +k` answered with
    `score mate` ≤ k, and bestmove equalled the final pv[0].
  - MultiPV 3 carried lines 2–3 after a mate on 160 / 160 gos.
  - 11 watchdog answers, all on the repeated `go movetime 700` over a re-searched proven root (7 / 8 configurations on
    one root, 4 / 8 on another). Each one played the mating move. This led to **#1727**.
- **Lead consistency (#1705, #1710):** bestmove equalled the final multipv-1 pv[0] on 1,250 / 1,250 gos. Mate-in-one
  roots under MultiPV 3 printed only line 1 (6 gos), which led to **#1728**.
- **Tiny deadlines (#1711), 1,060 gos:**
  - every answer was legal;
  - mate-in-one roots answered the mate on 60 / 60;
  - `go wtime 1` on a re-sent same-FEN position answered `first_legal` on 117 / 200 roots evaluated two gos earlier,
    which led to **#1729**.
- **Tablebases (#1691):**
  - 5–6-man roots: 240 / 240 answered by the root shortcut, 0 outcome-worsening moves.
  - 7-man roots: median nps 1,077–1,284 with the production tables, against 15,152 without. This is not probe cost:
    the raw WDL probe takes 0.5–2.7 µs (`w5_tbprobe_bench.json` [`c8008686`]). Most of these roots are TB-proven within
    about 400 nodes, and `movetime` then idles on the solved root.
  - Syzygy50MoveRule on vs off: no measurable nps cost.
- **Stage timing (#1656), 14,667 nps wall,** share of each evaluator call:
  - GPU wait 11.84 ms (71.9 %);
  - between-calls work 3.29 ms (20.0 %);
  - call 1.33 ms (8.1 %).

  Forward counts on CUDA were equal (547 = 547).

## Window 6 (18:51–19:08): PR #1730 head `144ab050a` vs main `afa96faf2` (fixes #1726)

Source: `w6_summary.json` [`d2842ecf`]. #1726's cell: 2 s + 20 ms, 16 busy loops, 1,800 gos per head.

- **First-legal answers:** main 1, PR 0.
- **Waits:** the PR waited for a live search on 7 gos, max 3.33 ms, with 0 parked.
- **PR at short clocks:** 0.3 s + 0 (600 gos) and 0.1 s + 10 ms (594 gos), 0 flags. One `first_legal` at 0.3 s + 0 came
  from the at-once fresh eval timing out at its 10 ms share; that led to **#1732**.
- **Posted:** PR #1730 comment 7396419869.

## Window 7 (19:42–20:40): PR #1733 head `f9393107f` vs main `3b2430f69` (fixes #1729)

Source: `w7_summary.json` [`25a78f55`].

- **`go wtime 1` after a re-sent position, 200 roots:**
  - main: `first_legal` 117, `tree` 83;
  - PR: `root_policy` 114, `tree` 83, `first_legal` 3 (the 3 mate-in-one roots, each played the mate).
- **`root_policy` vs a fresh eval on a second instance:** 342 / 342 match.
- **Low clock:** 597 moves at 0.1 s + 10 ms, under load, on both heads: 0 `first_legal`, 0 flags.
- **Posted:** PR #1733 comment 7398107791.

## Window 8 (20:45–21:04): PR #1734 head `fc389d345` vs main `b1388932e` (fixes #1727)

Source: `w8_summary.json` [`dc5cdde9`].

- **Watchdog answers:**
  - walkers 1: main 6, PR 0;
  - walkers 2: 6 on both heads.
- **Repeated proven-root `movetime 700`, walkers 1, p50 / max:** main 660 / 698 ms, PR 11.9 / 92 ms.
- **Proven mates kept:** 622 / 622 on main, 627 / 627 on the PR.
- **`go infinite`:** 0 / 40 early bestmoves on both heads.
- **Posted:** PR #1734 comment 7398555894.

## Window 9 (12-04, 00:30–00:50): post-merge confirmation on main `800e3858f` (contains #1733–#1736)

Judged by `w9_check_a.json` [`4e8252c8`], `w9_check_b.json` [`15e302c6`], `w9_check_c.json` [`9c158c9e`], `w9_check_mate.json` [`7f182d24`].

- **(a) #1727** (comment 7402798937):
  - 0 / 320 watchdog answers on re-gos;
  - 632 / 632 mates kept and Stockfish-confirmed;
  - `go infinite` 0 / 40 early;
  - the reviewer's growing-root condition is **not** met: on `r1bk4`, all 4 two-walker re-gos answered at 10–15 ms
    instead of keeping their clock. Issue #1741 was filed for this; its title states it, but the bank README does not
    name it.
- **(b) #1735** (comment 7402808651): the kept-tree mate-in-one cases printed 3 lines (30 / 30 each), with 0 violations.
  Two new issues were opened:
  - a TB-root `go movetime 100 searchmoves` stalled to the watchdog in 2 / 2 sessions, which led to **#1740**;
  - a SIGSEGV after `quit` in 1 / 2 sessions led to **#1739**.
- **(c) #1732** (comment 7402820968):
  - 0 `first_legal` in 681 gos at 0.3 s + 0 and 600 gos at 0.1 s + 10 ms (95 % upper bounds 0.44 % / 0.50 %);
  - fresh-eval max 15.7 ms against the 20 ms deadline;
  - control (window 6, `144ab050a`): 1 / 600.
