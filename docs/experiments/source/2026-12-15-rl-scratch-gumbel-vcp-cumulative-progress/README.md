# VCP apparatus

[Registration](../../2026-12-15-rl-scratch-gumbel-vcp-cumulative-progress.md) · [Build digests](staged.sha256.txt) · [CPU evidence](evidence.txt)

This is a measurement-only supplement to VHD. All registered parent code remains unchanged. No automatic scheduling. Production needs both a merged registration and a separate, immutable authorization after VHD. Preview number 999999 is disabled by the production entry point.

## Rebuild

Use an empty external scratch directory with a local copy of this source directory. Set SRC to that copy. Python below is isolated CPython 3.10. No dependency installation. The builder fills the registration number and home-relative locations, hashes the rule into its shell entry and emits a manifest. Use a new directory for each build.

```sh
python -IB "$SRC/build.py.txt" 1987 stage > rebuilt.sha256
cmp "$SRC/staged.sha256.txt" rebuilt.sha256
(cd stage && sha256sum -c VCP.sha256)
```

For verification, set DOCS to the experiment records directory and BANK to the read-only archival root. Keep this process outside the bank. Use low-priority cores assigned for the screen. The rehearsal requires the VHD and Ladder 4 publications and the registered VHD files, archived VGR analysis and VH187 source artifacts. It runs only private validated copies, inert fixtures and in-process doubles. It does not read VLR or VHD match outputs from the live bank.

```sh
nice -n 19 taskset -c 26,27 bash "$SRC/rehearse.sh.txt" "$DOCS" "$BANK" stage dry
```

The checks include a synthetic H winner at the VLR step and T winner at the VHD step. The VCP driver replays those complete decisions before a simulated outer refusal, again on resume, and at readout. It tests 34 enclosing jobs and 33 producer attempts, including a producer gate retry. Negative controls cover reversed VHD stamps and inconsistent or incomplete nested journals. The test supplies synthetic weights and aligned wall and monotonic clocks, substitutes operating system readiness and the process launcher and checks the full producer argument vectors. A separate exact-rung fixture supplies already selected parent metadata to exercise reuse and the sign of the diagnostic. Preserve the output and use a new scratch name for subsequent tests. No timing or strength inference from these fixtures.

## Prerequisites and operating sequence

1. Verify this registration on main, the exact VHD staged digest list and all transitive inputs. Use VHD's pinned loop and clean arena worktrees. Verify the native extensions and production interpreter. Rebuild against the actual registration number. Install the three stage files under their bare names only by verified no-clobber copy. Never replace a prior installation.
2. Wait until the actual VHD waiter has exited. No advance queue. If applicable, check each registered VLR1 or VHD1 supplemental driver, readiness and launcher hashes and its separately sealed operator audit before authorization. Retain the original VHD files. This program rechecks the originals. It does not authenticate a supplemental driver on its own. Check the three successful independent analyses, their input inventories and SHA256SUMS independently. VGR's fixed analysis digest is `555209e18e375e2317b200db77abaea1d9b696648085f175adf2e4fa4de0dd53`. The other two digests are supplied externally after review. The authorization binds those digests to this staged package, PR and exited waiter. The operator attests to the upstream reviews. The file records SHA256 commitments.
3. From external scratch generate a fresh read-only file. Supply the actual previous waiter PID and the independent SHA256SUMS hashes for VLR and VHD. Confirm the printed digest by a separate hash and install that exact file once, retaining mode 0444.

```sh
python -IB "$SRC/authorize.py.txt" stage "$VHD_WAITER" "$VLR_SHA" "$VHD_SHA" VCP.authorized.json
```

4. Only with the bank idle, use the installed `run_VCP.sh --plan` in the registered root for an audit and admission preview. The installed program checks the PR through the arena worktree's own remote. It refuses altered settings, unavailable resources, unverified ancestry, an active waiter, gate overrides or STOP_ALL. Its output is a count and timing estimate. Recheck eligibility on actual admission.
5. For zero missing jobs, `run_VCP.sh --reuse` performs the CPU-only recount with no queue. If an inherited failure prevents a meaningful result, record that outcome without spending. For a positive count, allow enough time for the waiter's settle interval, repeated parent checks and full scheduled reserve before authorizing a single waiter. Only the registered coordinator waiter with arguments `<exited VHD waiter PID> queue_next VCP 1987` can drive the match path. Keep a distinct attempt log. The waiter must be the immediate shell parent with the exact six arguments including the shell and script, the registered working directory and the pinned script hash. No new waiters while another is alive. The readiness check rejects any competing coordinator waiter, including VLR1 and VHD1. A closed successful exit with a full summary can recover the next missing marker before the terminal seal. A terminal rule permits only a read-only recount. Any later unmarked directory or unknown exit prevents another job. The 600 seconds of outer gate sleeps exclude command overhead. The independent deadline checks still apply.
6. Reproduce the deciding command from the registration after the driver exits. Preserve `start.json`, `jobs.jsonl` for admitted attempts, `attempts.jsonl` for nested producer attempts, `rule.json`, cell data, partial attempts, external authorization and all source inventories. Use a new sealed independent analysis for publication.

| Analysis directory | Required inventory |
|---|---|
| analysis_vgr_verdict_20261215 | inputs.sha256 |
| analysis_vlr_verdict_20261216 | inputs_sha256.txt |
| analysis_vhd_verdict_20261216 | Inputs.json |

All observations remain outside the repository. Check the exact program and input hashes when migrating. Runtime settings equality cannot verify every historical binary build or ensure deterministic handicap play. The CPU rehearsal does not exercise a live queue, remote service, GPU or authentic future audits.
