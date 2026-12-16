# Pull-request follow-ups

This is the list of gaps that should survive a merge. GitHub review comments
are not the record. When a pull request lands with a remaining hole, add a row
here in the same session. A missing proof or an incomplete check can land when
the core change is useful and the hole is written here. A change whose main
path crashes, or reports success after a failure, stays open until that path
is fixed.

## Landed with a remaining hole

| PR | What landed | What is still open |
| --- | --- | --- |
| #858 | The bounded NumPy huge-page screen and its negative result are banked; no production default changed. | `publication-manifest.json` pins `tests/test_benchmark_numpy_thp_hotload.py` at `7460b94c…`, the scratchpad tests that were executed. The committed tests hash to `a3361c97…` after a typing-only `Popen` seam change, so the sealed manifest does not describe the exact tests in the merged pull request. |
| #819 | Population and block-size laws. Merged as `a1979aa5a`. #820 is retargeted to main. | They do not read the index `Chess.bend` uses in `slide_mask` / `slide_offset`, so a wrong production lookup does not fail this suite. The same note is in that branch's layout README and experiment record. Later stack PRs, including #873, #875, and #877, take up actual lookup. |
| #852 | Verified-session open and the fallback guard. Squash-merged as `765f5e35d`. | `getattr(sess, "_enable_fallback", False)` treats a missing private flag as disabled. On ORT 1.17.3, this host's 1.23.2, and 1.29.0 the flag is present and is what `run` reads. |
| #868 | Publication re-runs the pinned verifier inside `inspect_bank`. Squash-merged as `e9c7e8084`. | `write_source` only re-hashes the audit file. A direct caller, and `isolate_source_adapter_from_strict_audit`, skips the replay. The publication test never calls `write_source`. |
| #842 | Host overlap. Squash-merged as `f9fcb4b4e`. The ON arm prepares the next host batch during the optimizer step, and a failed run stays `INCOMPLETE`. | The qualification receipt does not embed `runtime_files` or `cpu_producer_sha256`, so a dirty tree with the same HEAD is tied across CPU and GPU by `runtime_commit` plus each plan's inventory. `make_host_trainer` does not call `Trainer.__init__`. |
| #855 | Explicit `rule50_match_v1` on the BT4 root-policy stepper. Merge-committed as `d5238784d`. #857 is retargeted to main. | `board.outcome(claim_draw=True)` can still complete a fifty-move or threefold draw without probing when a zeroing move would win. Provenance stores the caller path and `len(wdl)` / `len(dtz)`, which double-counts python-chess mirrored keys. |
| #857 | Opt-in strict BT4 root-policy worker. Merge-committed as `f90690e66`. #859 is retargeted to main. | A later batch's probe error can leave earlier `games/game_*.npz` files marked completed, with no `summary.json` and no success line. `run_worker` does not prove the passed handle was opened from `spec.syzygy_path`. `onnx_feed_sha256` is not copied into row metadata. |
| #914 | Schema-2 policy and WDL overlays reach exact-epoch training. Squash-merged as `1acda74bc`. | Storage qualification still does not admit the recipe. The overlay keeps the base `.zattrs`, so `read_value_stamps` still sees the base derivation. The digest kind string inside `overlay_content_sha256` remains `immutable-policy-overlay-v1` for schema 2; the local byte hash includes the schema-2 manifest. |
| #871 | Opt-in cuDNN controls and the 128-game capacity profile. Squash-merged as `e9073ce85`. Default caps stay at 32 games, a 4096 ply product, and 8 GiB. | `summary.json` does not repeat the research flag, `max_plies`, or the cuDNN settings. Those are in `launch.json`, which `launch_sha256` binds. The qualification note still names the lock as `~/projects/chess/scratchpad/gpu0_experiment.lock`. From the live checkout that is the same file as the checkout-derived lock. |
| #831 | Fixed-batch inference boundary. Merge-committed as `6257b3c5d`. #832 is retargeted to main. | Ordinary CI does not compile `copy_batch_outputs`, `test_backend.c`, or `binding.test.js`, and `build_probe.sh` does not link the transport double, so the 20-config matrix is not reproduced by the committed build. A failed rerun leaves an older report file in place. |

## Open, not merged

| PR | Why it is still open |
| --- | --- |
| #786 | The factorial runners execute, a failed arm stays incomplete, and a changed audited-source manifest fails closed. Independent review approves `cd6e075bf`. #810 and #811 are based on it, so landing is a merge commit after the index conflict is cleared and the test job passes. `training/jobs.frozen.json` still says `FROZEN_REVIEWED_NOT_QUEUED` while `pipeline_adoption.json` says those stages were queued. `--allow-partial-corpus` is on the frozen command, and `run_arm.main` still requires 58,090,688 realized rows. |
| #820 | The eight laws check `Sliders.pext_index` and the imported recurrence. Rewriting that helper body to 0 fails `Correspondence.bend`. Nothing in the diff imports `Chess.bend`, `slide_mask`, or `slide_offset`. `verify.js` only admits `standalone/` and `bitboard_probe/Sliders.bend`, so replacing the production lookup leaves these laws green. The pull request text already says an actual `Chess.slide` read is not proved. #821 is based on it, so a later landing would be a merge commit. This stays open until a proof fails when that production lookup changes. |
