# UCI engine GPU-window measurements (2026-12-03 to 12-04)

- **What this is.** An index of the UCI engine readings banked in ten GPU windows. They ran between fast-volume
  stages, one engine process at a time, with the SL base (`a39f900c…`) under default UCI options unless a line says
  otherwise.
- **What it is not.** These are engine correctness, latency and speed readings, not RL-loop measurements. The RL-loop
  evidence log covers RL work only by its header, so the readings are indexed here; Table 3 of that log carries one
  pointer row to this record.
- **Status.** Every line below is *diagnostic*: no pre-committed rule, and no claim about playing strength.
- **Source.** Every number is copied from the bank.
- **Pre-review heads.** Windows 6–8 measured the PR heads before review. #1730, #1733 and #1734 then took 1 / 3 / 4 more
  PR commits before merging, including a code change in #1733 (`fd39ffe46`). Window 9 re-ran only the #1727 / #1734,
  #1735 and #1732 / #1736 cells on main. Window 10 (B) re-measured the merged #1730 and #1733 code on main `793b63b88`,
  which closes that debt.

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

## Window 10 (12-04, 06:05–11:47): the #1739 crash A/B, merged #1730 / #1733 re-measured, #1740 / #1749 / #1748 fixes, and the #1755 reproducer

**Where the text lives.** Window 10's account is in `~/chess-artifacts/operations/uci-gpu-window-20261203/WINDOW10.md` [`553c440d`], with its own
manifest `~/chess-artifacts/operations/uci-gpu-window-20261203/SHA256SUMS.w10` [`3bb30ffe`] (936 files; it verifies). `README.md` and `SHA256SUMS`
still hold the bytes stamped above.
- **Why a separate file:** the coordinator first told the measurement agent to edit the stamped README. That edit was
  reverted, and both hashes are unchanged.
- **Cores:** kept outside the bank, in `uci-w10r-cores/` beside it under `operations/`, with their hashes listed below.
- **Counts:** every count below was recomputed from the per-session files and summaries cited, not copied from
  `WINDOW10.md`.

### A. #1739 / #1743: the fix did NOT prevent the SIGSEGV after `quit`
- **Arms.** The window-9 long kept-TB session (266 gos, MultiPV 3, production Syzygy pair), ended by `quit`, under
  `python -X faulthandler -m chess_anti_engine.uci`. One session at a time.
  - **Control:** `d489dde0e`, main just before #1743.
  - **Head:** `88f98f3ac`, which contains #1743. It also contains #1746 (the #1741 fix), so the two arms differ by two
    merges.
- **The registered rule** (PR #1743 review comment 7406697004):
  - run the control until ≥ 3 crashes or a 90-minute cap;
  - run the head for ≥ 3·n0 sessions if the control reached 3 crashes in n0 sessions, otherwise for as many sessions
    as the control ran;
  - the head needs 0 crashes.
- **Counts** (`w10_ctl/sessions.jsonl` [`4719ad2d`], `w10_head/sessions.jsonl` [`1326b593`]):

  | arm | commit | sessions | crashes (rc −11) |
  |---|---|---|---|
  | control | `d489dde0e` | 79 (90-minute cap) | 0 |
  | head | `88f98f3ac` | 68 of 79 planned | **1** (s031) |

  - The remaining 11 head sessions were dropped on the coordinator's instruction, because the head had already failed.
  - Every session ran 266 gos.
  - The control never reached 3 crashes, so there is no n0, and **the registered rate comparison is not decided**.
  - The head's 0-crash requirement is broken by s031.
- **Where s031 crashed** (`w10_head/s031/stderr.log` [`dde331e6`], faulthandler dump):
  - "Current thread" is main, inside `eng.close()` (`__main__.main:2249` → `engine.close` → `search.close` →
    `inference_dispatcher.close` → `wedge.join_unless_wedged` → `await_os_thread_exit`). Main was waiting for the
    CUDA owner thread's OS thread to exit.
  - That is **before the exit handler**: the engine never reached atexit, and #1743's change acts only after that
    point. So #1743 cannot prevent this crash.
  - This record never named #1743 as the fix. **The coordinator's earlier report of #1743 as the fix was wrong.**
- **Which thread "Current thread" names.** A CPU test on the same interpreter (venv Python 3.10.12):
  - when main faults, it is labelled "Current thread" (`w10_fh_label/out_main.txt` [`94cdff37`]);
  - a fault on a thread with no Python thread state labels no thread "Current thread" (`w10_fh_label/out_native.txt` [`4111d81b`],
    `w10_fh_label/out_ended.txt` [`fca4394f`]).

  So on this build, s031's faulting OS thread held main's thread state.

### B. Merged #1730 / #1733 re-measured on `793b63b88`: closes the pre-review-heads debt
Windows 6 and 7 measured the pre-review heads, yet the coordinator had reported #1730 / #1733 as GPU-confirmed. **That
report was wrong.** This item re-measures the merged code on main `793b63b88`, in the same cells, and so closes that debt.
- **#1730, window 6's cell** (`w10b_w6_summary.json` [`9e7c5d0b`]): 1,800 gos at 2 s + 20 ms under 16 busy loops.
  - **0 `first_legal`** in 1,800, 0 flags, 0 moves with < 10 ms left.
  - 11 gos found a live search; 0 parked, max wait 0.13 ms.
- **#1733, window 7's tiny cell** (`w10b_w7_summary.json` [`f0eff4c7`]): `go wtime 1` after the re-sent position on 200
  roots.
  - `root_policy` 114, `tree` 83, `mate_in_one` 3: **0 `first_legal` in 200**. On the pre-review head, the 3 mate-in-one
    roots were `first_legal`.
  - Kept vs fresh evaluation on a second instance: **342 / 342 match**.
  - 0 illegal moves; the mate played on 60 / 60 mate-in-one gos.

### C. #1740 / #1745: pass, with a caveat (issue closed)
Source: `w10c_summary.jsonl` [`5c764414`]. Head `793b63b88` (contains #1745), control `88f98f3ac`.
- **Head:**
  - the #1740 restricted go `go movetime 100 searchmoves e2b5 f6d4` printed a line on 20 / 20, kept its bestmove inside
    searchmoves on 20 / 20, with 0 watchdog answers and a max of 3.68 ms;
  - a KRvK restricted root answered `nodes 1 tbhits 1` on 20 / 20.
- **Control:** the stall recurred once, on the first restricted go after the full kept-TB pass (1 watchdog,
  `root_policy`, no line). That is 3 of 3 sessions across windows 9 and 10.
- **Caveat:**
  - The 20 in-session repeats after the pass did **not** stall on the control (0 / 20), so the repeats do not reproduce
    the stall.
  - On the head, the build go that created the kept searchmoves tree is itself answered from the table, so that tree
    no longer arises.
  - The pass therefore rests on the table answer, by construction, not on a reproduced stall that the fix removes.

### D. #1749 / #1753: pass, and the issue's command never takes the gate on the GPU (issue closed)
Per-go records in `w10d_{m2,a71}_{p1,p2,p3,gate}/`, e.g. `w10d_m2_p1/goes.jsonl` [`4cc3c3c4`]. Head `793b63b88`,
control `a714b7e2b` (before #1753).
- **Sizing:**
  - The measured GPU minimum chunk per process was 17.2 / 14.3 / 14.8 ms on the head and 16.3 / 14.0 / 16.4 ms on the
    control.
  - At 10 s + 0.1 s the gate fires only above about 570 ms (the bank's derivation from the gate rule).
  - So the issue's command took the gate on **0 of 18** gos (9 per commit). Every one answered `a4a5` from the search's
    own table shortcut (`nodes 1 tbhits 1`).
- **Mate-in-one root at `go wtime 10`:** c4f7 on 3 / 3 on both commits. The head used `source=mate_in_one`; the control
  used `source=first_legal`, where the first legal move happens to be the mate.
- **Exhausted-clock supplement** (`go wtime 10` on the #1740 root and a KRvK root, 3 each; `w10d_a71_gate/goes.jsonl` [`ad550c04`]):
  - on the #1740 root, the control answered `first_legal` **f6h8** (3 / 3) and the head answered the table move `a4a5`
    with `source=tablebase` (3 / 3);
  - on KRvK both commits played d2e3; the control reached it via `first_legal`.

### E. #1748 / #1754: reproduces on `a714b7e2b`, fixed on `793b63b88`
`go movetime 100` after `ucinewgame` on the issue's three KRvK histories, 3 processes per commit:
- **`a714b7e2b`:** a4a7 / d8e8 / c5c6 on 3 / 3 each. These are the issue's threefold-allowing moves.
- **`793b63b88`:** a4a6 / d8d6 / e8e7 on 3 / 3 each, `nodes 1 tbhits 1`.

### F. #1755: the evaluator-rebuild teardown reproducer (main `793b63b88`)
Each session toggles `EvalCacheEntries` (4096 / 8192) between `go nodes 64` searches. Each toggle tears down the CUDA
owner thread of the evaluator it replaces.
- **Arm 1 (registered stop rule: 3 crashes, or 450 teardowns with 0 crashes, or 75 min).**

  | session | toggles | wrappers | result |
  |---|---|---|---|
  | s01 | died at the 1st | the passive wrappers | rc −11 |
  | s02 | 200 | no | rc 0 |
  | s03 | 200 | no | rc 0 |
  | s04 | 48 | no | rc 0 |

  - Totals: 449 teardowns, 1 crash, recomputed from `w10r/s0*/session.json` and `uci.jsonl`.
  - The first teardown in each session closes the startup-built owner: **1 crash in 4**.
  - Later teardowns close toggle-built owners: **0 crashes in 445**. The 3 quits were clean.
- **Coordinator's amendment (~11:30 EST, after 1 crash in 401 teardowns):** arm 1 was stopped at about 450 instead of
  running out its 75 minutes.
  - **Reason:** both crashes seen so far (s031 and s01) closed a **startup-built** owner, and arm 1 has only one such
    teardown per session.
  - **What replaced it:** a gdb reading of the core, and a new exploratory arm 2.
- **The s01 core, read with gdb** (read-only, CPU; `w10r/s01/stderr.log` [`1e15ef00`], `w10r_core/gdb_pass1.txt` [`7b787e61`],
  `w10r_core/gdb_pass2.txt` [`95345dac`], `w10r_core/gdb_pass3.txt` [`a6a34807`]):
  - **The faulting thread is main** (LWP 3394801). The signal in the core is faulthandler's re-raise on that thread.
  - **The fault:** `PyObject_GetAttr+37` reading `tp_getattro` through an object whose type pointer is −1 (`rbx`
    0xffffffffffffffff). That is a freed or overwritten Python object.
  - **The old owner thread** (the one being joined) is not among the core's 25 threads: it had already exited.
  - **The cause of the corruption is NOT established.**
- **Arm 2 (exploratory):** short sessions with one toggle each, interleaved.

  | cell | sessions | crashes at the toggle |
  |---|---|---|
  | W, with the passive wrappers (they allocate in the join window) | 4 | **3** (W02–W04) |
  | U, without wrappers | 3 | 0 |

  - **Combined with arm 1**, the first teardown of a startup-built owner crashed in **4 of 5** sessions with the
    wrappers (s01, W01–W04) and in **0 of 6** without them (s02–s04, U01–U03).
  - Toggle-built owners: 0 of 445.
  - The cells are tiny: counts only, no inference.
- **Cores** from arms 1–3 (seven), kept outside the bank; sizes and sha256 recomputed:

  | core | bytes | sha256 |
  |---|---|---|
  | `s01/core.3394801` | 3,938,168,832 | `44426713b2a3bbd42172d5a61690b4bf10019b4ee010a2e609c4b2f3ddfeb422` |
  | `arm2/W02/core.3493111` | 3,926,745,088 | `f270d7985473ff3a47fdfcd85e34e46ee87cd821db11e03adb4c0c371bced506` |
  | `arm2/W03/core.3504292` | 3,929,821,184 | `a6cb1f0c2821badbb2e244c069c7c1b7ceac30ea85477345bd116890db0da444` |
  | `arm2/W04/core.3515617` | 3,950,821,376 | `a0f1d88b97980516a281e493ba7d675e2cd324fe6381407d10bf1cbd7d11cc3f` |
  | `arm3/D02/core.3544248` | 3,994,861,568 | `f9559c756d725fc8d7e2bc4fb3404b7b9558c33f5460b3cca1bb8e85bac8162e` |
  | `arm3/D03/core.3550701` | 3,991,461,888 | `86c32255b38d7c05f14a90a56051378e7b56d131777058eb7f1dc7b987c66c71` |
  | `arm3/D04/core.3556727` | 3,984,637,952 | `f375ae0fc31ee07e3cc0597f7066cf7d24452822b915626ae4ed60eb2b1ba156` |

- **W02's core, `info threads` only** (`w10r_core/gdb_W02_threads.txt` [`c23b4245`]): 25 threads. The old startup-built owner
  is not present (it had exited), as in s01.
- **Arm 3 (exploratory; a further coordinator amendment, ~11:45 EST).**
  - **Reason:** to catch the thread that frees the object, rather than only the victim. Under the debug hooks, a
    CPython allocator call made without the interpreter lock aborts on the calling thread.
  - **Design:** the same wrapped one-toggle sessions as arm 2, on `793b63b88`, with `PYTHONMALLOC=debug` in the
    engine's environment (`w10r3/D01/session.json` [`082d715c`]). Stop rule: 3 deaths.
  - **CPU pre-check:**
    - Engine startup and one toggle under the debug hooks completed, rc 0 (`w10r3_cpu_check/uci.jsonl` [`f5546732`]).
    - The positive control (an allocator call without the interpreter lock aborts under the hooks) was reported by
      the measurement agent. No output from it is banked.
  - **Counts:**

    | session | result |
    |---|---|
    | D01 | clean, rc 0 |
    | D02, D03, D04 | died at the toggle, rc −11 |

    That is 3 deaths in 4 sessions.
  - **The debug hooks reported nothing** in any of the three deaths: no "allocator called without holding the GIL"
    message, no bad-ID or freed-block report. Each was a plain `Fatal Python error: Segmentation fault`
    (`w10r3/D02/stderr.log` [`accf669a`]).
  - **Cell M was not run;** it was conditional on cell D having zero deaths.
- **Arm 3 cores, read with gdb** (read-only, CPU; `w10r_core/gdb_D02.txt` [`436403c2`], `w10r_core/gdb_D02_pass2.txt` [`c2445323`],
  `w10r_core/gdb_D03.txt` [`a994e630`], `w10r_core/gdb_D04.txt` [`88c92f5a`]):
  - **All three:** the faulting thread is main, at `PyObject_GetAttr+37`, with `rbx` = 0xdddddddddddddddd. The object
    read holds 0xdddddddddddddddf 0xdddddddddddddddd …, the debug allocator's fill for **freed** memory (0xDD).
  - **D02:** the old startup-built owner thread (LWP 3544892) is **alive** at OS-thread exit, in this native stack:
    `__call_tls_dtors` → torch `at::impl::ThreadLocalPythonObjects::~ThreadLocalPythonObjects` →
    `c10::SafePyObject` dispose → `ConcretePyInterpreterVTable::decref` → `pybind11::gil_scoped_acquire` →
    `PyEval_AcquireThread`. The thread is **blocked acquiring the interpreter lock**, which main holds, so that it can
    drop a reference from torch's thread-local destructor. It has not re-entered Python in that core.
  - **D03 and D04:** the old owner (LWP 3551175, LWP 3557193) is not in the core; it had already exited.
- **First teardowns of a startup-built owner, by cell:**

  | cell | sessions | crashes |
  |---|---|---|
  | production allocator, with wrappers (s01, W01–W04) | 5 | **4** |
  | debug allocator, with wrappers (D01–D04) | 4 | **3** |
  | no wrappers (s02–s04, U01–U03) | 6 | 0 |

  A fix's acceptance test must be compared against its own cell: production allocator, wrapped, 4 crashes in 5.

  The wrappers amplify a fault that also exists without them: #1739's s031 died in the same join chain with no
  wrappers (1 crash in 68 sessions).
- **What this establishes:**
  - main reads a freed Python object right after joining the startup-built owner;
  - on the exiting owner thread, torch's thread-local destructor is blocked acquiring the interpreter lock in that
    window, in order to drop a reference (seen in 1 of 3 cores, D02).
- **What it does NOT establish:**
  - which call frees the object that main is using;
  - why only the startup-built owner is affected.
- **Errata in the bank's own text.** `WINDOW10.md` (banked bytes, unchanged) goes further than its transcripts in two
  places. This record does not repeat either:
  - it says arm 3's signal info shows the faulthandler re-raise, but the arm-3 gdb transcripts contain no `$_siginfo`
    (it is shown for s01 only; arm 3's re-raise is visible only through the `raise` frames);
  - it says no thread in the s01 core is in the CUDA library, but two driver threads have libcuda frames there.
- **Follow-up:** the facts are posted on #1755 (comment 7418028545). A fix PR is being commissioned, with this
  reproducer as its acceptance test.

## Open issues and debts after window 10
- **#1739:** the SIGSEGV after `quit` is not fixed by #1743. PR #1757 ("a clean quit leaves before any device-owner
  thread is torn down") is open.
- **#1755:** evaluator rebuilds tear down a CUDA owner thread mid-session.
- **#1756:** the busy-worker fallback has no mate-in-one or tablebase tier.
- **#1750:** the first clocked chunk cannot be interrupted. PR #1763 is in review.
- **#1747:** a root proven through a tablebase-solved child spends its whole clock with 2 walkers. PR #1766 is in
  review; its rule does not fire in the one-walker setup.
- **#1764:** with stdout blocked, end of input on stdin leaves the engine alive.
- **#1765:** the two answer-at-once gates use two different prices for a minimal chunk.
- **Still open from earlier windows:** #1721 (cold start) and #1722 (short movetime).
- **Closed:** #1740, #1749 and #1748 (each GPU-confirmed on `793b63b88`, in items C, D and E). Issue states were checked
  through the API when this was written.
- **Closed by window 10's re-measurement:** the pre-review-heads debt for #1730 / #1733 (B).
