# Replaying the ladder calibration

Use a fresh CPU scratch directory outside all banks. These are archived sources. Only the **top-level**
`ladder4_rule.py.txt` is the fitted successor rule. The file in `input/rules` is the earlier template used
to generate it. Do not install the template. Leave every previous rule and VLR's schedule unchanged.

Copy this directory to scratch and remove only the final `.txt` suffix on each file, retaining the layout.
Reproduction requires the private raw observations and the pinned inputs below. No source tree, binary,
tablebase, game log or checkpoint from a running bank should be executed in place.

* Use the 24 settings, 24 game files and completion marker identified by `raw.sha256` as the data root
  `$OBS`. These files belong to `ladder-spacing-20261214`.
* Copy the nine older rule files into `input/rules`. Copy the pinned binary into `input/stockfish`, the
  opening book into `input/bankcopy` and the settings, games, summary and completion marker of VFE2 cell
  `e2500_VH151_s256_c14` into `input/cellcopy`. The two table directories specified in the original
  settings must still be available for read-only replay. `inputs.sha256` lists all required file digests.
* The producer snapshot in `input/rung_spacing.py` records the measurement procedure. Its `play` invocation
  used the pairings in `validate.MAIN` then `validate.SAT`, comma-joined, offset 0, 400 and 100 pairs
  respectively, four workers. The producer's fit command was superseded by `analyze.py`. No engine
  processes are required for the analysis.

With the CPU interpreter in `$PY` (Python 3.13.15, NumPy 2.2.6, chess 1.11.2) on a low-priority pinned CPU job,
run the following from the scratch copy. Output directories must be new.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c inputs.sha256
manifest=$PWD/raw.sha256
(cd "$OBS" && sha256sum -c "$manifest")
"$PY" -IB analyze.py "$OBS" smoke --smoke
"$PY" -IB controls.py "$OBS" smoke/validated.json > smoke/controls.log
cmp controls.log smoke/controls.log
"$PY" -IB analyze.py "$OBS" result
"$PY" -IB verify.py result > result/probes.log
cmp ladder4_rule.py result/ladder4_rule.py
(cd result && sha256sum -c ../SHA256SUMS)
```

The smoke test uses a subset of four completed panels plus synthetic controls. The full replay requires all
observations. The output manifest covers `evidence.md`, `fit.json`, `ladder4_rule.py`, `probes.log` and
`validated.json`. Floating-point output may depend on the numerical libraries. Check all results before use.
The rule probes edit opponent metadata on copies. Those tests cover settings validation. A real successor
still needs to check the search nodes and opponent identity in actual games.
