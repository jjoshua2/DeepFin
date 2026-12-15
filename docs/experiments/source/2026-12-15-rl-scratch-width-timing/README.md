# One bounded width measurement

Use [the registered study](../../2026-12-15-rl-scratch-width-timing.md) for eligibility and interpretation. No command here belongs in the live queue.

## Pin and verify

Start with a new clean worktree at the exact registration merge. Record its full commit as `PIN` and use its canonical directory as `ROOT`. Use a freshly built compatible native extension for that worktree. Use the same device interpreter and core allocation throughout the attempt. Record the interpreter digest, package versions, native build records and CPU affinity privately before authorizing. The host verifier and supervisor use the CPU environment. Keep the device visible to the supervisor's child. Export no permission, test or inherited gate markers. Both parent and child refuse nonempty `CAE_BATCH_TRACE`, `CAE_BUCKET_HIST`, `CAE_ARRIVAL_TRACE`, `CAE_NEURAL_WORK` and `CUDA_LAUNCH_BLOCKING` before the measurement.

Restore [width_supervisor.py.txt](width_supervisor.py.txt) as `width_supervisor.py` and [replay.py.txt](replay.py.txt) as `replay.py` outside the source tree. Verify byte identity with their Git blobs at `PIN`. Do not invoke the GPU entry points to test arguments or availability. Both names are visible to the ordinary GPU gate. The supervisor launches one foreground child directly. The child binds to its parent and requires a fresh OK before importing the tensor library. The existing gate's process, device, memory and utilization checks apply.

Use the sealed CPU directory as `STUDY`. Use a new `OUT` outside that directory, the source tree and the bank. Its parent must exist. Use canonical absolute paths in the private permit, preserving the device environment's interpreter path. Check these facts before signing off.

- The independent CPU verdict is NOMINATE_TIMING_ONLY. Both preceding RL verdicts are independently audited and VCP is audited or documented as ineligible.
- All bank drivers, waiters and other GPU workers have exited. Controls are clear. No queued job or earlier timing attempt exists. A full 20-minute slot remains before 22:00 EST on 2026-12-16.
- The reviewed merge, native build, input inventory and evidence files are verified. The runtime has no source overlays. Reserve adequate host memory and disk for the complete evidence.

## Permit and launch

Create the following private permit using `scripts.width_panel` from the clean worktree as `p`. The operator supplies each proof and verifies its meaning. The program validates files and hashes. Keep the approval digest externally before launch.

```python
permit = dict(
    root=str(root), revision=merge_commit, python=str(gpu_py), study=str(study),
    out=str(fresh_directory), stop_all=str(bank / "STOP_ALL"),
    pause=str(bank / "run_VH/loop/PAUSE"), study_sha256=p.SEAL, plan_sha=p.digest(),
    supervisor_sha256=p.file_sha(wrapper), approved=True, waiters_exited=True,
    evidence={k: dict(path=str(f), sha256=p.file_sha(f), status=word)
              for k, f, word in [
                  ("width", width_proof, "NOMINATE_TIMING_ONLY"),
                  ("VLR", vlr_proof, "AUDITED"), ("VHD", vhd_proof, "AUDITED"),
                  ("VCP", vcp_proof, vcp_word)]})
with auth.open("x") as stream:
    json.dump(permit, stream, sort_keys=True)
print(p.file_sha(auth))
```

Use AUDITED or INADMISSIBLE for VCP. Bind `AUTH` and `APPROVED_DIGEST` to this file and digest. For the single eligible slot use

```bash
"$CPU_PY" -IB "$SUPERVISOR" --permit "$AUTH" --sha256 "$APPROVED_DIGEST"
```

The supervisor writes an exclusive claim, captures the child's log and records exit status. It checks both clocks and both control markers while its child runs. The child stops normal work by start + 1,080 seconds. The supervisor enforces shutdown with 15 seconds reserved and acts only on its own child. Independently check final release. Any refusal or interruption consumes the attempt. Keep the partial files and report UNREAD without a timing word.

## Replay

Before reading timing results verify successful exit, child release and the budget. Externally record the SHA-256 digests of `$OUT/SHA256SUMS` and the sibling `$OUT.exit.json` as `OUT_SEAL` and `EXIT_SHA`. Keep all supervisor siblings, permit, prerequisites, log, archives and source intact. Use the restored replay program on CPU.

```bash
"$CPU_PY" -IB "$REPLAY" --root "$ROOT" --study "$STUDY" --out "$OUT" \
  --revision "$PIN" --inventory-sha256 "$OUT_SEAL" \
  --permit "$AUTH" --permit-sha256 "$APPROVED_DIGEST" \
  --supervisor "$SUPERVISOR" --exit-sha256 "$EXIT_SHA"
```

Require success and a non-author recount of every ratio, workload and guard. Use the sole score command in the registration. Validate that the same fraction is returned. Report the numerical tolerances, elapsed phase and whole-job times, memory peaks, graph statistics, coverage and spare capacity. Preserve the audit with the evidence.
