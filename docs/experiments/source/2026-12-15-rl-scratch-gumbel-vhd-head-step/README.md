# VHD source and verification

Files ending in `.txt` carry their underlying source bytes. Remove only that last suffix when making a disposable scratch copy. The six installer inputs are the driver, checker, preparation script, launcher, rule and the calibrated `ladder4_rule.py` supplied by the separate calibration record. Leave all installed predecessors unchanged. The rest of this directory is for CPU verification only. The fixture banks are external.

## Build and confirm identities

Use a clean writable scratch directory outside the bank. Unwrap the script copies here. Set an empty CUDA_VISIBLE_DEVICES, run at nice 19 on cores 24 and 25 and give all path variables absolute values. In these shell commands the caller is already pinned and niced.

- SEAL_PY is a standalone CPython 3.10 interpreter. Use `-IB` for the standard-library rules, fixtures and parent verification.
- CPU_PY is the CPU-only lint interpreter. PYTHONPATH points to a CPU-built archive of loop pin `4acb64300261f975c75b44ca8926d9194c442d0e`. Only the parser, gate classifier and optimizer probe need torch.
- BANK is a read-only reference. LADDER_RULE and FIT are the calibrated ladder script and fit.json supplied by the calibration record. RECORD_PR is the numeric record pull request or `__PR__` for a non-runnable preview.
- Production scripts resolve the registered layout from the operator's home directory. The verification commands below run only local scratch copies. The sealed data contain paths that must retain their original meanings.

```sh
set -euo pipefail
export SEAL_PY CPU_PY PYTHONPATH
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD"
"$SEAL_PY" -IB fill.py "$RECORD_PR" "$LADDER_RULE" . staged > staged.sha256
"$SEAL_PY" -IB fill.py "$RECORD_PR" "$LADDER_RULE" staged repeated > repeated.sha256
cmp staged.sha256 repeated.sha256
(cd staged && sha256sum -c ../staged.sha256)
"$SEAL_PY" -IB second_pass.py "$BANK" staged pins
```

Filling always uses a new directory and rewrites every variable digest in dependency order. A placeholder `__PR__` intentionally fails readiness. Check that the ladder digest agrees with the published calibration, then record the SHA256s of all final files. The final reviewed files must already contain the record PR number. Retain the build manifest with the record.

After VLR finishes, `"$SEAL_PY" -IB second_pass.py "$BANK" staged` copies only digest-checked rule modules into scratch, imports those copies, and rederives the VLR parent from banked data. Before the first start it checks whether there is enough time for a registered horizon. With a VHD start seal it uses the saved Unix second, compares the entire derivation with the saved object and leaves that object untouched. The live driver separately enforces deadlines for new work. No GPU, training, new evidence or bank writes. This is a verification step. Never use a live bank as a source directory for executing verification scripts.

## CPU fixtures

```sh
bash run_panel.sh "$BANK" staged rehearsal
"$CPU_PY" -B neutral.py > neutral.log
"$SEAL_PY" -IB mutations.py staged rehearsal/G "$FIT" > mutants.log
"$CPU_PY" -B head_probe.py "$BANK" > head.log 2>&1
if "$CPU_PY" -IB seal_probe.py rehearsal/imports "$BANK" > lint-seal.log
then
  grep 'exact replay differences 0 ' lint-seal.log
else
  test "$?" -eq 1
  grep 'exact replay differences [1-9]' lint-seal.log
fi
"$SEAL_PY" -IB evidence.py staged rehearsal > evidence.txt
```

The supplied source bank contributes original model specifications, openings, search records, generation manifests and game fields. The panel builds synthetic checkpoint contents and controlled scores from those templates. It creates a new tree in scratch with an explicit marker. It exercises the actual VLR parent decision and VHD fork, preflight scheduling, launcher flags, paired estimator, cell checking and interruption handling. Dry copies replace the readiness process, worktree pin check, GPU calls and clock. The synthetic clock advances with every attempt and survives a restart. Historical fixtures contain model and EMA files, shard metadata and small row stores. Paths represent every inherited prefix under the two scenarios. The intended entry names are checked with the frozen loop's gate classifier. No override is supported in the production driver. The synthetic games need not contain legal moves. They test score accounting. They are unusable as strength data.

The G scenario assigns VLR's win to Q. It injects a recoverable refusal after T's configuration change and then an intentional stop. A restart requesting a different initial clock retains the first clock and the sealed 16-generation horizon. The VH scenario assigns VLR's win to H and starts with enough time for 24 M generations. Synthetic times of 420 and 448 seconds produce an exact tie across T generations 22 and 23. K must be 22. The two pilots exercise a bracket and the four-rung cap. Both scenarios supply a known positive gap in the deciding games. `checks.py` independently recomputes both gaps and propagated paired errors from those rows and tests the clock, decision boundaries, wrong settings, broken seals and malformed cells. `argv_check.py` first checks every original launcher argument set against the real pinned parser, training settings and configuration checker with only the scratch path prefix normalized. It then mutates four actual flags and checks all combinations of the two architecture initializers, three scalar rates and three launch states. It never calls the loop.

`boundaries.py` tests disk and memory readings, the exact reserve cutoffs, then injects stop, resource and clock failures after the first and second outer waits of the neutral generation and cell attempts. The dummy attempt records a marker and returns 8. The tests confirm that both paths decline to start on a failed guard and keep the distinct exit codes. The generation and cell checks retain the actual before, timestamp, limit and retry logic. The entry-point subprocess, configuration handshake and host readings are simulated. A separate extract reads the current driver’s preparation block, preflight and final guard. A simulated two-second readiness delay leaves 1,799, 1,800 or 1,802 seconds. Only the last case can create the dummy fork. The same harness rejects newly insufficient disk, RAM and a STOP_ALL that arrived during readiness. These tests exercise refusal behavior without any device work.

The synthetic tests exclude actual GPU work, live GitHub readiness, tablebase availability and elapsed-time forecasting. The `sample.py` observations are the last four real VH and G continuation generations and two real VGR cells. `head_probe.py` performs one CPU step with synthetic gradients on a throwaway trainer for each combination of two real raw checkpoints, three rates and two multipliers. Varying the rate in that probe simulates VLR selection. It does not use trained H or Q checkpoints. No checkpoint is saved.

## Arithmetic and mutation checks

`seal_probe.py` re-derives VGR from the frozen data, compares every field with the sealed result and checks the VLR initializer. It returns 1 on a floating-point mismatch and refuses structural mismatches. The 3.10 run must agree exactly. The separate comparison with the CPU parser environment records a possible version effect. A mismatch there is diagnostic. Never replace a seal with that output or introduce an acceptance tolerance. Re-running the comparison on the same VGR data with 3.13.15 changed 30 floating-point fields.

`mutations.py` checks the upper order and the eight fitted triples rounded to four decimals against fit.json. It changes a calibration value, alters the ladder digest, removes each of the final preparation checks from a disposable copy and tries the wrong interpreter. It confirms the intended refusal in each case. `checks.py` reconstructs the first pilot plan for all eleven predecessor names and tests rejection of an unknown name and an altered start rung. The ladder module’s probes use a real deciding cell and altered opponent settings. A separate pass invokes the actual ladder command and constructs a neutral 200-game cell per upper rung. Each must pass the full successor validator, then fail with altered requested nodes, missing strength limiter setting or doubled reported node counts. The fitted ratings never enter the decision.

## Recorded evidence

Both full CPU scenarios used the reviewed calibration and the final preparation guard. Their predetermined scores test accounting only. The production rule reread both completed synthetic panels using relative paths and reproduced their seals. The parent second pass also ran after both panels finished. `evidence.py` collects the checks from these runs. The synthetic paths enter internal digests, so the portable report uses the exact agreement check within each fixture. Keep bulk data, local logs and paths out of the record. The final checks use the fitted ladder from #1981 and registration #1982.
