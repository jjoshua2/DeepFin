# Shorter clean handoffs for VLR and VHD

**Operational amendment before activation.** Applies only to the remaining [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) stages and the queued [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) after an orderly boundary stop. No other run changes.

Through Q204 the 51 successful VLR launches spent 2,069 seconds between the driver's generation start and the launcher's collect and train start. The median was 41 seconds, with two 20-second sleeps even on an idle card. In VGR the median gap before a match job was 42 seconds. A non-overlapping sequence can recover 38 seconds per clean handoff by shortening the outer sampling interval. This is a forecast for the sleep component. It excludes process startup, the inner gate and competing GPU activity.

## Scope and checks

The operator approved one second between the three outer samples on a clean handoff and a utilization refusal threshold of 40% to accommodate desktop activity and light games. This shortens the observed window from 40 seconds to two. In the registered chain only the active driver requests it, on the next scheduled launch within 30 seconds of a successful generation return or validated cell completion. Test the age when dispatching the launcher or calling the match gate. A new driver, a stale or negative age and every gate retry use 20 seconds between samples. A busy sample clears the streak and restores 20 seconds for the rest of that check. A failed or malformed device query refuses the attempt. Keep the 600-second sleep budget and all retry caps. Review the resulting cost against the pre-switch intervals.

Every attempt requires all three outer samples and the full [GPU launch gate](../operations.md#gpu-launch-gate). Both checks now require utilization **below 40%**. A sample at 40% refuses. A game or desktop application below that limit can still contend with the run. This is admission control, with no preemption of an active stage. The existing memory ceiling, process and open-device checks remain binding even for a small competing compute job.

Run the full gate once per attempt in a new, synchronous parent process built from the identical gate source at both pins. The only change to its probes is the utilization constant. Check the original gate, entry list and selected producer hashes. Reject inherited passes and overrides on entry. Require the five one-second utilization samples, memory check and process scan to return exactly `OK`. Only the gate library exports the pass. Start one unmodified child and wait for it. Its own gate validates the live parent through its process ancestry. Check both records in the log. Discard the parent on every return, including a refusal. Every retry starts over. This changes the admission policy for these two runs alone. No changes to the pinned sources, shared installation, baseline or default repository policy.

The new drivers reject inherited gate flags, check the parent and extra launcher hashes, require the amendment merged on main and call the original readiness check at every stage. The new drivers reject inherited gate flags, check the extra launcher hash, require the amendment merged on main and call the original readiness check at every stage.

Keep all generation and cell boundaries. VLR must also confirm the completion marker exists after writing it. A failed write exits 12 before a handoff. A larger pair count would change batching and could change the opening-specific experiment. Both original decisions, commands, registration thresholds, paired opening order, random seeds, resource limits and safety stops remain binding. VHD's time selector runs on its actual first start. Its equal-time accounting continues to use every original launch timestamp and excludes the outer wait as before. No credit for unplayed games, no estimated savings in the decision and no changes to earlier sealed data.

## Rebuild and activation

Use the [source appendix](source/2026-12-15-rl-scratch-handoff-spacing/) from an external scratch directory. Copy the two Python texts there without the final .txt. INPUT is a read-only directory containing the six original files named by PINS. PR is the merged amendment number, STAGE must be absent, and LOOP and MATCH are the registered source trees. Use absolute paths.

```sh
python3 -IB build.py "$INPUT" "$STAGE" "$PR" "$LOOP" "$MATCH" > rebuilt.sha256
cmp rebuilt.sha256 "$APPENDIX/staged.sha256.txt"
TESTS="$PWD/tests.py"
(cd "$LOOP" && python3 -IB "$TESTS" "$STAGE")
```

Verify all five new files byte for byte against the published manifest. Install the shell programs read-only and executable and the gate module read-only by no-clobber hard links from verified temporary files. Leave every original in place. Use the unchanged coordinator waiter with SHA256 `6bd8cb300747f5424f91c94e73b58896908e2b1c82e17554ddc1aa8f9d663561`.

1. At a healthy generation boundary use STOP_ALL to drain the original chain. Wait for the active generation, driver and **both** original waiters to exit. Require the expected stop, a valid seal, no unresolved failure, no live stage and no VHD start. If an attempt was refused before any GPU work, keep the original retry schedule. A clean stop at the next driver entry is eligible only after confirming the preceding seals, the gate refusal, and the absence of any new collect or train output. Preserve the operator's stop if any. Clear only the coordinator's own marker.
2. Chain arm VLR1 against the exited predecessor and VHD1 against that replacement VLR waiter. Use the amendment PR number and separate output logs. Never add a second active driver. VLR resumes the existing directories and revalidates through the last sealed generation. VHD still requires VLR's sealed decision. Keep the original log prefixes, pid files, rule and audit names. Retain both sets of digests and record the exact boundary.
3. At any inconsistent stop, failed check or invalid result, inspect the original logs and seals before choosing recovery. For rollback use the same boundary protocol and normal waiter with the original drivers. Never replace a file, repeat a sealed cell, roll back training or reset a retry budget to overcome contention.

## CPU evidence

The four staged shell programs passed syntax checks and 78 isolated cases. These include clean and stale dispatch, cold starts, threshold equality, reset after a busy third sample, malformed, failed and multiple-device probes, broken sleep, exhausted wait and retry limits, refusal of a changed launcher and a pending registration. The fixture uses simulated measurements and a virtual sleep log. It never launches a producer. Parent tests cover 39% throughout, exactly 40% at each of the five positions, unreadable utilization, excess memory, a named competing job and a device holder. Dispatch tests exercise stale flags, alternative pass statuses, the allowlist and child return status. Confirm the first clean training and match gaps from the operational logs after cutover.
