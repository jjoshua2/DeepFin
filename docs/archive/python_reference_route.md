# The pure-Python search route (removed 2026-12-16)

Production has searched, recorded and encoded through the compiled C core for
months. The pure-Python equivalents stayed in the package as fallbacks and
readable references. On 2026-12-16 the owner decided to archive that route and
keep the C path as the only one. This page records where each piece lived and
what replaced it.

**Restore commit:** `1eb529ca7b66b33b9836263439d34e90c144082b` (`origin/main`
just before the removal). Everything below is readable there; for example:

```bash
git show 1eb529ca:chess_anti_engine/mcts/gumbel.py
git show 1eb529ca:scripts/gumbel_scale_probe.py > scripts/gumbel_scale_probe.py
```

A restored file must be checked against the current package before use. No
git tag was created.

## What was removed, and where it lived

| Piece | Location at `1eb529ca` | Now |
|---|---|---|
| Pure-Python Gumbel root search: `run_gumbel_root_many`, `run_gumbel_root`, `_BoardSearchState`, `_init_board_search_state`, `_collect_forced_leaf(s_round)`, `_evaluate_and_backprop_leaves`, `_halve_remaining_for_board`, `_build_improved_policy_for_board`, `_masked_priors`, `_completed_q`, `_improved_policy_probs`, `search_terminal_value`, `assert_python_path_can_run` | `chess_anti_engine/mcts/gumbel.py` | Moved, minus the volatility arm, to the test-only oracle `tests/_python_gumbel_reference.py` (see below) |
| Volatility-aware search (`volatility_q_scale`, `volatility_fpu`): `_volatility_sigma_factor`, `_volatility_fpu_penalty`, `_eval_with_optional_volatility`, `warn_volatility_python_path`, the `sigma_factor` / `fpu_penalty` arguments of `_completed_q_transform` | `mcts/gumbel.py` | Removed. Only the Python search implemented it |
| Tree primitives `Node`, `_expand_sparse`, `_backprop`, `_terminal_value` | `mcts/puct.py` | Moved to `tests/_python_gumbel_reference.py`; `mcts/puct.py` keeps only `_value_scalar_from_wdl_logits` |
| Selfplay dispatch to the Python search (volatility arms, or a missing `gumbel_c` under the reference opt-in) | `selfplay/network_turn.py` `_run_mcts_group` | Removed; a missing runner raises `CCoreIncompleteError` |
| Arena dispatch to the Python search, and its tablebase / `vloss_weight` refusals | `selfplay/match.py` `pick_moves_for_boards` | Removed; always the C runner, which refuses non-zero volatility knobs |
| Python LC0 piece-plane and feature-plane stand-ins for a missing extension | `encoding/encode.py` (`_encode_lc0_planes`, `_extra_feature_planes`), `encoding/plane_decode.py` (`recompute_extra_planes`) | Removed; a missing symbol raises `CCoreIncompleteError` even under `python_reference_paths`. `encoding.features.extra_feature_planes_fast` and `encoding.lc0.encode_lc0_full` stay as oracles (`tests/test_threat_planes.py`, `scripts/make_selfcheck_golden.py`; `encode_lc0_full` is also used by `onnx/load.py`) |
| One-ply AVI value backups | `mcts/one_ply.py` | Removed with its only callers below |
| `play_batch` throughput bench (Python search, its own selfplay loop) | `chess_anti_engine/bench/play_batch_timing.py` | Removed with `bench/` |
| Research scripts that needed the Python search or one-ply backups | `scripts/gumbel_scale_probe.py`, `scripts/lc0_adapter_probe.py` (and `docs/lc0_adapter_probe_run.md`), `scripts/profile_selfplay.py`, `scripts/avi_value_rewrite.py`, `scripts/avi_successor_sidecar.py` | Removed; listed in `scripts/README.md` |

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

## Parity oracles kept in `tests/`

`tests/_python_gumbel_reference.py` is the old Python search without the
volatility arm. It is imported only by tests that compare it against the C
search:

- `tests/test_mcts_uci_parity_gates.py` (cross-implementation root outputs);
- `tests/test_q_spread_floor.py` (full search under the floor);
- `tests/test_repetition_draw_rule.py` (pre-root twofold and threefold);
- `tests/test_gumbel_root_many_edge_cases.py::test_gumbel_c_matches_python_on_history_and_terminal_draws`.

Tests that exercised only the Python route were deleted (for example
`tests/test_gumbel_mcts_smoke.py`, `tests/test_gumbel_budget_usage.py`,
`tests/test_avi_one_ply.py`, `tests/test_avi_sidecar_rewrite.py`,
`tests/test_bench_result_labeling.py`, and the Python halves of paired
C/Python tests). Tests whose subject was the volatility arm became refusal
tests (`tests/test_volatility_search.py`).

## Not removed

- The Python per-ply recorder (`selfplay/network_turn._append_records_via_python`)
  and the `state.has_c_ply=False` branches it needs. They still refuse outside
  `ext_check.python_reference_paths`, and several C-vs-Python recorder parity
  tests use them.
- The remaining `ext_check.refuse_fallback` sites (in `gumbel_c`,
  `cboard_encode`, `moves/encode`, `root_tactics`, `selfplay/manager` and
  `selfplay/state`). Most fall back to an older compiled entry point rather
  than to Python, and all still refuse outside the opt-in.
- The python-chess parts of the live system (tablebase probing, strict TB,
  claimable outcomes, the arena game loop, openings, PGN writers,
  `stockfish/uci.py`).
