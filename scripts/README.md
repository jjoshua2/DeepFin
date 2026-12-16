# scripts/

What belongs here:

- tools that run, build, lint, validate, evaluate or operate the package, such as
  `train.sh`, `lint.sh`, `validate.py`, `build_production_extensions.py`,
  `arena_standard.py`, and the watchdog, ratchet and recovery loops;
- the helpers those tools and the package's tests import;
- drivers for current experiments, meaning those cited by records dated
  2026-10-25 or later.

A one-off research driver that only an older experiment record or the frozen
`docs/experiment_ledger.md` cites does not belong here. When its experiment is
closed, archive it together with any test file that tests only that driver.

## Finite learning

- `core_generation_bank_stored_row_once.py`: one uniform pass over fixed accepted
  stored rows, with a real unpadded final partial batch, shared original/mirror
  quota and durable cursor/permutation/ledger continuation. See
  [the sampling contract](../docs/stored_row_once_sampling.md); publication does
  not select data, a recipe, runtime adoption or training.

## Archived drivers

Scripts removed under this rule, and their dedicated tests, are:

- archived on the project host under
  `~/chess-artifacts/repo-slim-20261113/scripts/` and `.../tests/`, with the same
  relative paths and listed in that directory's `MANIFEST.sha256`;
- kept in git history at tag `pre-slim-20261113`.

To bring one back:

```bash
git show pre-slim-20261113:scripts/<name> > scripts/<name>
git show pre-slim-20261113:tests/test_<name>.py > tests/test_<name>.py   # if it had a test
```

Then check that it still runs against the current package before relying on it.

A second batch was removed on 2026-12-16 under the same rule: one-off drivers whose
experiments closed in September–October 2026 and that no code, current doc or record
dated 2026-10-25 or later cites, with their dedicated tests and the package modules only
they used (`chess_anti_engine/policy_tail.py`, `eval/iopt_operator.py`,
`aot_benchmark_contexts.py`, `encoding/ceres_stored_feed.py`,
`replay/mixed_source_pack_identity.py` and the Ceres saved-game chain under `source/`).
They are in git history at commit `ef0b175abc879a440a91fb99838f65ed07941ecf`; restore
one the same way with that commit in place of the tag. Their names stay in
`chess_anti_engine/utils/gpu_entry_points.py`, so the GPU gate still counts an older
checkout's copy as GPU work.

A third set went the same day with the pure-Python search route
([archive note](../docs/archive/python_reference_route.md)): `gumbel_scale_probe.py`,
`lc0_adapter_probe.py`, `profile_selfplay.py`, `avi_value_rewrite.py` and
`avi_successor_sidecar.py`, which needed the Python Gumbel search or
`mcts/one_ply.py`, and are cited only by records dated before 2026-10-25 or the frozen
ledger; also `chess_anti_engine/bench/play_batch_timing.py`. They are at commit
`1eb529ca7b66b33b9836263439d34e90c144082b`; restore one the same way with that
commit. Those listed in `gpu_entry_points.py` stay listed there.
