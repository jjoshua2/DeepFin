# The pure-Python search route (removed 2026-12-16)

Production has searched, recorded and encoded through the compiled C core for
months. The pure-Python equivalents stayed in the package as fallbacks and
readable references. On 2026-12-16 the owner decided to archive that route and
keep the C path as the only one. This page records where each piece lived and
what replaced it.

A follow-up the same day removed the rest: the Python per-ply recorder, the
remaining Python fallbacks behind `ext_check.refuse_fallback`, the opt-in that
unlocked them, and the test-only Python search oracle. The owner's direction:
the Python route was written as a reference by a weaker, older model, so it is
not an authority; trusted external libraries are, and they belong in tests,
not in the main code. **There are no in-tree Python oracles.** Tests check the
C path against python-chess (legal moves, game facts, repetition), Syzygy,
the production label functions (`cp_to_wdl`), or invariants, and tests that
had no such check left were dropped.

**Restore commit:** `1eb529ca7b66b33b9836263439d34e90c144082b` (`origin/main`
just before the first removal). Everything below is readable there, except
the interim test-only oracle `tests/_python_gumbel_reference.py`. That file
was the restore commit's `chess_anti_engine/mcts/gumbel.py` and `puct.py`
search code moved into tests without the volatility arm, so read those two
files at the restore commit instead. For example:

```bash
git show 1eb529ca:chess_anti_engine/mcts/gumbel.py
git show 1eb529ca:scripts/gumbel_scale_probe.py > scripts/gumbel_scale_probe.py
```

A restored file must be checked against the current package before use. No
git tag was created.

## What was removed, and where it lived

| Piece | Location at `1eb529ca` | Now |
|---|---|---|
| Pure-Python Gumbel root search: `run_gumbel_root_many`, `run_gumbel_root`, `_BoardSearchState`, `_init_board_search_state`, `_collect_forced_leaf(s_round)`, `_evaluate_and_backprop_leaves`, `_halve_remaining_for_board`, `_build_improved_policy_for_board`, `_masked_priors`, `_completed_q`, `_improved_policy_probs`, `search_terminal_value`, `assert_python_path_can_run` | `chess_anti_engine/mcts/gumbel.py` | Moved, minus the volatility arm, to the test-only oracle `tests/_python_gumbel_reference.py`; that file was deleted in the follow-up (see below) |
| Volatility-aware search (`volatility_q_scale`, `volatility_fpu`): `_volatility_sigma_factor`, `_volatility_fpu_penalty`, `_eval_with_optional_volatility`, `warn_volatility_python_path`, the `sigma_factor` / `fpu_penalty` arguments of `_completed_q_transform` | `mcts/gumbel.py` | Removed. Only the Python search implemented it |
| Tree primitives `Node`, `_expand_sparse`, `_backprop`, `_terminal_value` | `mcts/puct.py` | Moved to `tests/_python_gumbel_reference.py`, then deleted with it; `mcts/puct.py` keeps only `_value_scalar_from_wdl_logits` |
| Selfplay dispatch to the Python search (volatility arms, or a missing `gumbel_c` under the reference opt-in) | `selfplay/network_turn.py` `_run_mcts_group` | Removed; a missing runner raises `CCoreIncompleteError` |
| Arena dispatch to the Python search, and its tablebase / `vloss_weight` refusals | `selfplay/match.py` `pick_moves_for_boards` | Removed; always the C runner, which refuses non-zero volatility knobs |
| Python LC0 piece-plane and feature-plane stand-ins for a missing extension | `encoding/encode.py` (`_encode_lc0_planes`, `_extra_feature_planes`), `encoding/plane_decode.py` (`recompute_extra_planes`) | Removed; a missing symbol raises `CCoreIncompleteError`. `encoding.features.extra_feature_planes_fast` and `encoding.lc0.encode_lc0_full` stay (`tests/test_threat_planes.py`, `scripts/make_selfcheck_golden.py`; `encode_lc0_full` is also used by `onnx/load.py`) |
| One-ply AVI value backups | `mcts/one_ply.py` | Removed with its only callers below |
| `play_batch` throughput bench (Python search, its own selfplay loop) | `chess_anti_engine/bench/play_batch_timing.py` | Removed with `bench/` |
| Research scripts that needed the Python search or one-ply backups | `scripts/gumbel_scale_probe.py`, `scripts/lc0_adapter_probe.py` (and `docs/lc0_adapter_probe_run.md`), `scripts/profile_selfplay.py`, `scripts/avi_value_rewrite.py`, `scripts/avi_successor_sidecar.py` | Removed; listed in `scripts/README.md` |

## Removed in the follow-up (same day)

| Piece | Location at `1eb529ca` | Now |
|---|---|---|
| Python per-ply recorder `_append_records_via_python`, its KL twin `_policy_kl`, and every `has_c_ply=False` branch (`SelfplayState.has_c_ply`, the `boards[i]` pushes in `_apply_forced_moves` and `_push_curriculum_opponent_move`, the `opening_len` split in `finalize._rescore_with_syzygy` and `blindspot_harvest.run_harvest`) | `selfplay/network_turn.py`, `selfplay/state.py`, `selfplay/stockfish_turn.py`, `selfplay/finalize.py`, `selfplay/blindspot_harvest.py` | Removed. `_append_records_via_c` is the only recorder; `SelfplayState.boards[i]` stays at the opening and `replay_board` rebuilds the current position from it |
| Resume `has_c_ply` meta key | `selfplay/resume.py` | Still written, always `True`. A file without `has_c_ply: True` came from the Python recorder; it is refused as `ply_convention_mismatch` and discarded (no session can resume it), no longer preserved |
| Python twins of the `parametric_q` search-WDL curve: `parametric_draw_from_q`, `q_to_wdl_parametric` | `stockfish/wdl.py` | Removed (only the Python recorder called them). The derivation is in `docs/model_heads.md`; tests check the C recorder against the production `cp_to_wdl_array` curve |
| Fallbacks behind `refuse_fallback`: python-chess legal-move generation (`_legal_move_indices_py`), the per-board `encode_planes` + feature composition and `apply_lc0_root_legacy_meta_planes_cboard`, the Python per-child terminal scan, `tree.reset()` without `reset_compact` | `moves/encode.py`, `encoding/cboard_encode.py`, `mcts/root_tactics.py`, `selfplay/manager.py` | Removed; each site now only refuses |
| The opt-in `ext_check.python_reference_paths` / `python_reference_allowed` and the `python_reference_paths` test fixture | `ext_check.py`, `tests/conftest.py` | Removed; `refuse_fallback` always raises |
| `evaluate_encoded_with_volatility` (no production caller) | `inference.py` (`LocalModelEvaluator`, `DirectGPUEvaluator`) | Removed |
| Test-only Python Gumbel search | `tests/_python_gumbel_reference.py` (at `3724bcf9`) | Deleted. Its comparison tests were converted to python-chess / invariant checks or dropped; see below |

## Configuration keys

`volatility_q_scale`, `volatility_fpu` and `volatility_anchor` stay in every
schema (`SearchConfig`, `TrialConfig`, the YAML loader, `GumbelConfig`,
`pick_moves_for_boards`) so existing configs and snapshots still load. A
non-zero `volatility_q_scale` / `volatility_fpu` is refused loudly, never
ignored: by the YAML loader
(`config_yaml._check_volatility_search_unsupported`, class (a)), by the C
runner (`gumbel.assert_c_path_can_run`, which every search entry reaches), by
`scripts/arena_standard.py` (`--volatility-*`), and by
`scripts/audit_targets.py` (the volatility profile). The training keys
`w_volatility`, `w_sf_volatility` and `salvage_reinit_volatility_heads` are
unrelated (volatility *heads*) and unchanged.

## How the oracle tests were converted

Tests that compared the C path with a project Python reimplementation now
check against an independent source, or were dropped:

- `tests/test_mcts_uci_parity_gates.py`: root outputs on edge positions are
  checked against python-chess legal moves and the expected root value, and a
  parametrized test checks soundness (mask, probabilities, legal action) and
  bit-identical determinism under a real evaluator. The strict-xfail C27
  tie-order comparison was dropped.
- `tests/test_gumbel_root_many_edge_cases.py`: history and terminal-draw roots
  are checked against python-chess.
- `tests/test_repetition_draw_rule.py`: python-chess establishes each
  repetition premise; the C search assertions stay.
- `tests/test_q_spread_floor.py`: the full-search C-vs-Python test was dropped;
  the C root halving is still checked against the production
  `_completed_q_transform`.
- `tests/test_search_wdl_draw_mode.py`: the `parametric_q` curve is checked
  against the production `cp_to_wdl_array`, and the record-append path against
  each mode's definition.
- `tests/test_batch_process_ply.py`, `tests/test_diff_focus_norm.py`: the C
  recorder's columns are checked against python-chess game facts and the
  identities that define them (softmax, the support-restricted KL, priority,
  keep probability).
- Recorder parity tests (`test_prior_top1_capture.py`,
  `test_proven_draw_search_wdl.py`, `test_absolute_fen_ply_index.py`, the
  label-binding and resume suites) keep their C halves; the Python halves and
  the `has_c_ply=False` parametrizations were dropped.

Tests that exercised only the Python route were deleted (for example
`tests/test_gumbel_mcts_smoke.py`, `tests/test_gumbel_budget_usage.py`,
`tests/test_avi_one_ply.py`, `tests/test_avi_sidecar_rewrite.py`,
`tests/test_bench_result_labeling.py`, and the Python halves of paired
C/Python tests). Tests whose subject was the volatility arm became refusal
tests (`tests/test_volatility_search.py`).

## Not removed

- The remaining `ext_check.refuse_fallback` sites (in `gumbel_c`,
  `cboard_encode`, `moves/encode`, `root_tactics`, `selfplay/manager` and
  `selfplay/state`). They always raise.
- The Python slot classifier used when the C `classify_games` cannot express
  an SF-refute phase.
- Production Python encoders (`encoding.lc0.encode_lc0_full`,
  `encoding.encode.encode_position`) and the UCI self-check golden file they
  produce (`scripts/make_selfcheck_golden.py`).
- The python-chess parts of the live system (tablebase probing, strict TB,
  claimable outcomes, the arena game loop, openings, PGN writers,
  `stockfish/uci.py`).
