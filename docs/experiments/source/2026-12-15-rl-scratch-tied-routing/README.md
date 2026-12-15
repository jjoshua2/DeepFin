# Reproduce the tied routing screen

The [registration](../../2026-12-15-rl-scratch-tied-routing.md) sets the only decision rule. Run this offline from scratch space. These seven text files are an archive of the experiment, separate from the engine and training loop.

## Inputs

Use trusted code, extensions and stage artifacts. A matching hash establishes identity only if the expected digest comes from a trusted source. The conversion step reads optimizer checkpoints. Keep the original data read-only and keep both the code and all new files outside the data bank.

Use absolute paths in these variables.

| Variable | Meaning |
|---|---|
| `APP` | This source directory from the reviewed registration |
| `SRC` | New scratch directory for the seven restored modules |
| `ARCHIVE` | Clean source archive of `971afd3a4ee64c768b02a9e468fe832e20b97adc` with the matching CPU extensions |
| `CPU_PY` | Python in the isolated CPU environment |
| `CORES` | Authorized processor list for the low-priority job |
| `LOOP` | Read-only VH loop directory containing `gen_0001` through `gen_0196` |
| `OUT` | Fresh scratch directory name with existing parent, outside the code, archive and source bank |
| `SEAL` | SHA-256 of the output inventory recorded separately by the coordinator after a successful run |

The reference environment is Linux, Python 3.13.15, torch 2.14.0+cpu, NumPy 2.2.6, Zarr 2.18.7 and numcodecs 0.15.1. Use the repository CPU dependencies. On a clean source export of the pin with its build inputs, the normal extension build is `python setup.py build_ext --inplace` using that CPU interpreter in the scratch export. Alternatively use an existing trusted build of the same pin. The tool fingerprints all Python files below `scripts` and `chess_anti_engine`, checks the registered digest before importing them and records the native files and runtime versions. The build must supply the native search module used to reconstruct policy targets. Keep the output ancestry clear of unrelated `params.json` files. Direct temporary files and caches to scratch.

## Restore and verify

Run these commands in Bash with the variables above. Set `APP_SEAL` from the registration. Use the registered versions for exact numerical replay.

```bash
set -eu
(
  cd "$APP"
  printf '%s  SHA256SUMS\n' "$APP_SEAL" | sha256sum --check --strict -
  sha256sum --check --strict SHA256SUMS
)
mkdir -m 700 "$SRC"
for module in checks custody exits records replay statistics_cpu study
do
  cp -- "$APP/$module.py.txt" "$SRC/$module.py"
  cmp "$APP/$module.py.txt" "$SRC/$module.py"
done
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/study.py" check --archive "$ARCHIVE"
```

The synthetic check creates six miniature shards with 3,840 fake games. It exercises stored one-hot targets without root statistics, tablebase exclusion, row joins, repeated hashes, quotas and opening leakage. A random eight-block model with 16 channels exercises the public exits, two optimizer steps per arm, independent block copies, mixed routing and physical call counts. Mutants include shared storage, substituting first-visit blocks for the untied copies, reversed results, a NaN confined to WDL, a broadcastable shape mismatch and dense computation disguised as sparse selection. Synthetic manifests test extra generation inputs, optimizer and row count discrepancies, and corrupt presentation histograms. The numerical checks cover matched random counts, decision boundaries, tied calibration scores, repeated test clusters, tampering, missing or duplicate checksums and complete sealed replay. Temporary fixtures are disposable. No study inputs are required.

An optional metadata-only preflight uses no model forward or training. It verifies the VH187–188 seals and the historical input-hash inventory. It does not check availability of the later cohorts.

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/study.py" metadata --archive "$ARCHIVE" --loop "$LOOP"
```

## Registered run and readback

Wait for registration and all source generations to seal. Save stdout outside `OUT`. The first command is the entire experiment. Record its final printed inventory digest independently before using the second command.

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/study.py" run --archive "$ARCHIVE" --loop "$LOOP" --out "$OUT"
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/replay.py" --out "$OUT" --seal "$SEAL"
```

The scripts force one CPU thread. They have no polling, background jobs, GPU branch, fallback dataset, resume, overwrite or automatic promotion. An exception or a missing final seal means incomplete. Preserve the directory for diagnosis. Follow the registration's recovery rule.

### Evidence layout

- `provenance.json`, `sources.json` and `history.json` preserve the source, code, runtime and history pins. The converted bundle has a separate four-file inventory and conversion record.
- For each generation, `selection*.json` records ordered game, opening, ply, shard, row, encoded position hashes, resolution and controls. Shards use lexicographic zero-based index. `panel*.npz` stores the selected board tensors, targets and legal/root flags.
- `order.npy`, the three adapted `.pt` state dictionaries and their step logs record training. The state dictionaries belong to the scratch wrapper. Loading them into a production actor is unsupported.
- `tied*.npz` and `untied*.npz` store short policy and WDL logits as `p,w`, full logits as `lp,lw`, pre-suffix channel means as `features` and test decisions as `routed`. Calibration stores only features. The original and plain references each store a single pair of test logits. Row order always matches the generation's selection record.
- The fitted coefficients and calibration cutoffs are separate JSON files. `subset.json` records actual work and logit discrepancies on the checked batches. Five `lock-*.json` inventories bind successive stages. `cost.json` reports cumulative time, high-water RSS and output bytes through the pre-seal budget check.
- `report.json` holds the primary word, paired estimates and diagnostics. `SHA256SUMS` is created only after both arithmetic calculations agree and the locks and budget pass.

The replay entry point requires only NumPy and the restored modules. It verifies the externally pinned inventory, locks, source chain, board identities, labels, order, gate-active counts and subset records. It reruns the ridge fit, cutoff, decisions, metrics and interval from saved arrays. A second implementation computes legal-coordinate log-add-exp sums, expected random mixture loss minus realized routed loss, and whole-opening bootstrap draws by direct indexing. Both gains and interval endpoints must agree within 1e−10. Replay checks the banked observations. A separate source audit still needs the sealed original shards to verify row eligibility and historical exclusions.
