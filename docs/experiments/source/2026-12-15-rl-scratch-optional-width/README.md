# Reproduce the optional width screen

Use the [registration](../../2026-12-15-rl-scratch-optional-width.md), this three-file appendix and the [seven shared modules](../2026-12-15-rl-scratch-tied-routing/README.md). No source installation, training-loop modifications or new search games are needed.

Use trusted source, native extensions, checkpoints and sealed data. A digest establishes identity only when the expected value comes from a trusted record. Work from scratch space outside both datasets. Keep inputs read-only. Use the [earlier CPU environment and build](../2026-12-15-rl-scratch-tied-routing/README.md#inputs), including the source export of `971afd3a4ee64c768b02a9e468fe832e20b97adc`, Python 3.13.15, torch 2.14.0+cpu, NumPy 2.2.6, Zarr 2.18.7 and numcodecs 0.15.1. The runner sets CPU thread counts to one. Use an isolated interpreter, authorized processors and low priority.

## Restore

Set absolute path variables as follows.

| Name | Purpose |
|---|---|
| `APP` | This appendix directory in the reviewed record |
| `SRC` | Fresh directory name for restored modules |
| `ARCHIVE`, `CPU_PY`, `CORES` | Clean build, isolated CPU interpreter and authorized processor list |
| `LOOP` | Read-only main VH loop containing `gen_0001` through `gen_0209` |
| `OLD` | Previous tied screen output inventory and its nine selection files |
| `OUT` | Fresh private output directory name outside the source bank, code and old study, with existing parent and no unrelated ancestor `params.json` |

Set `APP_SEAL` from the registration. Run this block in Bash. Keep logs outside the output directory.

```bash
set -eu
BASE="$APP/../2026-12-15-rl-scratch-tied-routing"
(
  cd "$BASE"
  printf '%s  SHA256SUMS\n' c32df36c1951ce70826ad8bc4d6a77901afdd2233f8f029795ec6c2d31f340c2 | sha256sum --check --strict -
  sha256sum --check --strict SHA256SUMS
)
(
  cd "$APP"
  printf '%s  SHA256SUMS\n' "$APP_SEAL" | sha256sum --check --strict -
  sha256sum --check --strict SHA256SUMS
)
mkdir -m 700 "$SRC"
for name in checks custody exits records replay statistics_cpu study
do
  cp -- "$BASE/$name.py.txt" "$SRC/$name.py"
  cmp "$BASE/$name.py.txt" "$SRC/$name.py"
done
for name in width branch fixtures
do
  cp -- "$APP/$name.py.txt" "$SRC/$name.py"
  cmp "$APP/$name.py.txt" "$SRC/$name.py"
done
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/width.py" check --archive "$ARCHIVE"
```

The check uses random inputs and a small eight-block model with a 384-unit optional branch. It verifies three updates, real subset execution, the equivalent concatenation, physical hooks, stage locks and sealed replay. Mutants cover stale shared modules, opening reuse, disguised dense work, incorrect scatter, missing branch, residual scaling, nonfinite tokens, mismatched masks, incorrect counts, changed decisions and broken seals. The metadata preflight below verifies VH197–198, all history hashes and the prior exclusion set. It counts VH198 openings before position filters. It performs no model inference.

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/width.py" metadata --archive "$ARCHIVE" --loop "$LOOP" --old "$OLD"
```

## Study and independent replay

Only after the registration is merged and VH209 has sealed, run the first command once. Record the printed output inventory digest separately as `SEAL`. Use it for the second command, which requires NumPy and the restored modules, with no data bank or model imports.

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/width.py" run --archive "$ARCHIVE" --loop "$LOOP" --old "$OLD" --out "$OUT"
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/width.py" verify --out "$OUT" --seal "$SEAL"
```

The entry point checks the original module digests before importing them. It sets the new history and panel constants inside the isolated process. It reuses the original lineage checks, row rules, legal losses, fit, threshold, paired estimator, opening draws and replay arithmetic. It invokes no earlier study driver or readout. Only opening IDs are consumed from the earlier selection files.

The output contains private actor and branch weights, source and historical inventories, opening exclusions, selections, tensors and ordered updates. The adaptation, fit, calibration and test inputs share the same per-generation selection order. In `pred*.npz`, `p,w` are short logits, `lp,lw` wide logits, `features` the 256 channel means and `routed` the test decisions. Calibration stores only features. See `fit.json`, `cut.json`, `audit.json`, `steps.json`, `cost.json` and `report.json` for diagnostics. Five stage locks are verified before publishing `SHA256SUMS`.

Replay checks the complete inventory, locks, actor, lineage, prior exclusions, board hashes and target flags. It verifies the permutation, step count, fits, cutoffs, routes, audit counts, tolerances, classification and report. Independent legal-coordinate log-add-exp and direct opening draws must reproduce all generation gains, their mean and both confidence endpoints within 1e−10. A source-level audit of eligibility or a physical rerun still requires the sealed original data or CPU build respectively. Keep all bulk outputs private.
